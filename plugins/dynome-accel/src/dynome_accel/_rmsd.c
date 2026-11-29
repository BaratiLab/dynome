/* Minimal RMSD after optimal superposition, for many frames against one reference.
 *
 * Per frame: centre in single precision into x/y/z scratch arrays, accumulate the 3x3
 * correlation matrix and the inner product with loops the compiler vectorises, then get the
 * largest eigenvalue of Horn's 4x4 matrix by Newton iteration on its characteristic
 * polynomial (Theobald's QCP method). Frames whose RMSD comes out very small, where single
 * precision cancels, are redone in double precision. Frames run in parallel with OpenMP.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <math.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* largest root of the QCP quartic; m is the 3x3 correlation matrix, e0 = (Ga + Gb) / 2 */
static double qcp_lambda(const double m[9], double e0)
{
    double Sxx = m[0], Sxy = m[1], Sxz = m[2], Syx = m[3], Syy = m[4], Syz = m[5],
           Szx = m[6], Szy = m[7], Szz = m[8];
    double Sxx2 = Sxx * Sxx, Syy2 = Syy * Syy, Szz2 = Szz * Szz;
    double Sxy2 = Sxy * Sxy, Syz2 = Syz * Syz, Sxz2 = Sxz * Sxz;
    double Syx2 = Syx * Syx, Szy2 = Szy * Szy, Szx2 = Szx * Szx;
    double SyzSzymSyySzz2 = 2.0 * (Syz * Szy - Syy * Szz);
    double Sxx2Syy2Szz2Syz2Szy2 = Syy2 + Szz2 - Sxx2 + Syz2 + Szy2;
    double C2 = -2.0 * (Sxx2 + Syy2 + Szz2 + Sxy2 + Syx2 + Sxz2 + Szx2 + Syz2 + Szy2);
    double C1 = 8.0 * (Sxx * Syz * Szy + Syy * Szx * Sxz + Szz * Sxy * Syx
                       - Sxx * Syy * Szz - Syz * Szx * Sxy - Szy * Syx * Sxz);
    double SxzpSzx = Sxz + Szx, SyzpSzy = Syz + Szy, SxypSyx = Sxy + Syx;
    double SyzmSzy = Syz - Szy, SxzmSzx = Sxz - Szx, SxymSyx = Sxy - Syx;
    double SxxpSyy = Sxx + Syy, SxxmSyy = Sxx - Syy;
    double Sxy2Sxz2Syx2Szx2 = Sxy2 + Sxz2 - Syx2 - Szx2;
    double C0 = Sxy2Sxz2Syx2Szx2 * Sxy2Sxz2Syx2Szx2
        + (Sxx2Syy2Szz2Syz2Szy2 + SyzSzymSyySzz2) * (Sxx2Syy2Szz2Syz2Szy2 - SyzSzymSyySzz2)
        + (-(SxzpSzx) * (SyzmSzy) + (SxymSyx) * (SxxmSyy - Szz)) * (-(SxzmSzx) * (SyzpSzy) + (SxymSyx) * (SxxmSyy + Szz))
        + (-(SxzpSzx) * (SyzpSzy) - (SxypSyx) * (SxxpSyy - Szz)) * (-(SxzmSzx) * (SyzmSzy) - (SxypSyx) * (SxxpSyy + Szz))
        + (+(SxypSyx) * (SyzpSzy) + (SxzpSzx) * (SxxmSyy + Szz)) * (-(SxymSyx) * (SyzmSzy) + (SxzpSzx) * (SxxpSyy + Szz))
        + (+(SxypSyx) * (SyzmSzy) + (SxzmSzx) * (SxxmSyy - Szz)) * (-(SxymSyx) * (SyzpSzy) + (SxzmSzx) * (SxxpSyy - Szz));
    double lam = e0;
    for (int it = 0; it < 50; it++) {
        double old = lam, x2 = lam * lam, b = (x2 + C2) * lam, a = b + C1;
        double den = 2.0 * x2 * lam + b + a;
        if (den == 0.0) break;
        lam -= (a * lam + C0) / den;
        if (fabs(lam - old) < fabs(1e-11 * lam)) break;
    }
    return lam;
}

/* exact double-precision mean squared deviation of one frame */
static double msd_double(const float *f, const double *ref, npy_intp n)
{
    double c[3] = {0, 0, 0}, m[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, ga = 0.0, gb = 0.0;
    for (npy_intp i = 0; i < n; i++) { c[0] += f[3 * i]; c[1] += f[3 * i + 1]; c[2] += f[3 * i + 2]; }
    c[0] /= n; c[1] /= n; c[2] /= n;
    for (npy_intp i = 0; i < n; i++) {
        double x = f[3 * i] - c[0], y = f[3 * i + 1] - c[1], z = f[3 * i + 2] - c[2];
        double rx = ref[3 * i], ry = ref[3 * i + 1], rz = ref[3 * i + 2];
        ga += x * x + y * y + z * z; gb += rx * rx + ry * ry + rz * rz;
        m[0] += x * rx; m[1] += x * ry; m[2] += x * rz;
        m[3] += y * rx; m[4] += y * ry; m[5] += y * rz;
        m[6] += z * rx; m[7] += z * ry; m[8] += z * rz;
    }
    double lam = qcp_lambda(m, 0.5 * (ga + gb));
    double msd = (ga + gb - 2.0 * lam) / n;
    return msd > 0.0 ? msd : 0.0;
}

static PyObject *rmsd_many(PyObject *self, PyObject *args)
{
    PyObject *xo, *ro;
    int threads = 0;
    if (!PyArg_ParseTuple(args, "OO|i", &xo, &ro, &threads)) return NULL;
    PyArrayObject *x = (PyArrayObject *)PyArray_FROM_OTF(xo, NPY_FLOAT32, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST);
    if (!x) return NULL;
    PyArrayObject *r = (PyArrayObject *)PyArray_FROM_OTF(ro, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST);
    if (!r) { Py_DECREF(x); return NULL; }
    if (PyArray_NDIM(x) != 3 || PyArray_DIM(x, 2) != 3 || PyArray_NDIM(r) != 2 || PyArray_DIM(r, 1) != 3
        || PyArray_DIM(r, 0) != PyArray_DIM(x, 1) || PyArray_DIM(x, 1) < 1) {
        Py_DECREF(x); Py_DECREF(r);
        PyErr_SetString(PyExc_ValueError, "expected xyz (frames, atoms, 3) and reference (atoms, 3) with the same atoms");
        return NULL;
    }
    npy_intp nf = PyArray_DIM(x, 0), n = PyArray_DIM(x, 1);
    npy_intp dims[1] = {nf};
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(1, dims, NPY_FLOAT32);
    if (!out) { Py_DECREF(x); Py_DECREF(r); return NULL; }
    const float *xd = (const float *)PyArray_DATA(x);
    const double *rd_in = (const double *)PyArray_DATA(r);
    float *od = (float *)PyArray_DATA(out);

    /* centred reference, in double (for the exact path) and as single-precision columns */
    double *rc = (double *)malloc(sizeof(double) * 3 * n);
    float *rx = (float *)malloc(sizeof(float) * 3 * n);
    int failed = (rc == NULL || rx == NULL);
    double gb = 0.0;
    if (!failed) {
        float *ry = rx + n, *rz = rx + 2 * n;
        double c[3] = {0, 0, 0};
        for (npy_intp i = 0; i < n; i++) { c[0] += rd_in[3 * i]; c[1] += rd_in[3 * i + 1]; c[2] += rd_in[3 * i + 2]; }
        c[0] /= n; c[1] /= n; c[2] /= n;
        for (npy_intp i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) rc[3 * i + k] = rd_in[3 * i + k] - c[k];
            rx[i] = (float)rc[3 * i]; ry[i] = (float)rc[3 * i + 1]; rz[i] = (float)rc[3 * i + 2];
            gb += rc[3 * i] * rc[3 * i] + rc[3 * i + 1] * rc[3 * i + 1] + rc[3 * i + 2] * rc[3 * i + 2];
        }
        Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
        if (threads <= 0) threads = omp_get_max_threads();
#endif
#pragma omp parallel num_threads(threads)
        {
            float *s = (float *)malloc(sizeof(float) * 3 * n);
            if (s == NULL) {
#pragma omp atomic write
                failed = 1;
            } else {
                float *sx = s, *sy = s + n, *sz = s + 2 * n;
                const float *ry2 = rx + n, *rz2 = rx + 2 * n;
#pragma omp for schedule(static)
                for (npy_intp f = 0; f < nf; f++) {
                    const float *p = xd + 3 * n * f;
                    double cx = 0.0, cy = 0.0, cz = 0.0;
                    for (npy_intp i = 0; i < n; i++) { cx += p[3 * i]; cy += p[3 * i + 1]; cz += p[3 * i + 2]; }
                    float fx = (float)(cx / n), fy = (float)(cy / n), fz = (float)(cz / n);
                    for (npy_intp i = 0; i < n; i++) { sx[i] = p[3 * i] - fx; sy[i] = p[3 * i + 1] - fy; sz[i] = p[3 * i + 2] - fz; }
                    float ga = 0, a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0, a8 = 0;
#pragma omp simd reduction(+:ga, a0, a1, a2, a3, a4, a5, a6, a7, a8)
                    for (npy_intp i = 0; i < n; i++) {
                        float X = sx[i], Y = sy[i], Z = sz[i];
                        ga += X * X + Y * Y + Z * Z;
                        a0 += X * rx[i]; a1 += X * ry2[i]; a2 += X * rz2[i];
                        a3 += Y * rx[i]; a4 += Y * ry2[i]; a5 += Y * rz2[i];
                        a6 += Z * rx[i]; a7 += Z * ry2[i]; a8 += Z * rz2[i];
                    }
                    double m[9] = {a0, a1, a2, a3, a4, a5, a6, a7, a8};
                    double e0 = 0.5 * ((double)ga + gb);
                    double msd = 2.0 * (e0 - qcp_lambda(m, e0)) / n;
                    /* single precision cancels for near-identical frames: redo those exactly */
                    if (!(msd > 1e-4 * (e0 / n) && msd > 0.0)) msd = msd_double(p, rc, n);
                    od[f] = (float)sqrt(msd);
                }
                free(s);
            }
        }
        Py_END_ALLOW_THREADS
    }
    free(rc); free(rx);
    Py_DECREF(x); Py_DECREF(r);
    if (failed) { Py_DECREF(out); return PyErr_NoMemory(); }
    return (PyObject *)out;
}

static PyObject *has_openmp(PyObject *self, PyObject *noargs)
{
#ifdef _OPENMP
    return PyLong_FromLong(omp_get_max_threads());
#else
    return PyLong_FromLong(0);
#endif
}

static PyMethodDef methods[] = {
    {"rmsd_many", rmsd_many, METH_VARARGS, "rmsd_many(xyz float32 (F,N,3), ref (N,3), threads=0) -> float32 (F,)"},
    {"openmp_threads", has_openmp, METH_NOARGS, "Threads OpenMP would use; 0 if built without OpenMP."},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef moddef = {PyModuleDef_HEAD_INIT, "_rmsd", NULL, -1, methods};
PyMODINIT_FUNC PyInit__rmsd(void) { import_array(); return PyModule_Create(&moddef); }
