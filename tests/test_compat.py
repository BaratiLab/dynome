import numpy as np
import pytest

import dynome as dn
import dynome.compat as dmd

mdtraj = pytest.importorskip("mdtraj")


def script(md, path):
    """A typical analysis script, written once and run under both libraries."""
    t = md.load(path, standard_names=False)
    top = t.topology
    ca = top.select("protein and name CA")
    heavy = top.select("not element H")
    t = t[::2]
    out = {
        "n": (t.n_frames, t.n_atoms, t.n_residues),
        "time": t.time,
        "rmsd": md.rmsd(t, t, 0, atom_indices=ca),
        "rg": md.compute_rg(t),
        "phi": md.compute_phi(t)[1],
        "psi": md.compute_psi(t)[1],
        "contacts": md.compute_contacts(t, scheme="closest-heavy")[0],
        "dist": md.compute_distances(t, top.select_pairs("name CA", "name CA")[:50]),
        "com": md.compute_center_of_mass(t),
        "sasa": md.shrake_rupley(t[0], mode="residue"),
    }
    sub = t.atom_slice(heavy)
    sub.superpose(sub, 0)
    out["heavy_xyz"] = sub.xyz
    out["joined"] = md.join([t[:2], t[2:5]]).xyz
    out["names"] = [str(r) for r in top.residues][:5]
    return out


def test_same_script_same_results(pdb_path):
    ours, theirs = script(dmd, pdb_path), script(mdtraj, pdb_path)
    assert ours["n"] == theirs["n"] and ours["names"] == theirs["names"]
    tol = {"sasa": 5e-3, "heavy_xyz": 2e-4, "phi": 2e-4, "psi": 2e-4}
    for key in theirs:
        if key in ("n", "names"):
            continue
        np.testing.assert_allclose(ours[key], theirs[key], atol=tol.get(key, 5e-5), err_msg=key)


def test_trajectory_always_has_time(ens):
    t = dmd.Trajectory(ens.xyz, ens.topology)
    np.testing.assert_array_equal(t.time, np.arange(20))
    assert isinstance(t[3:5], dmd.Trajectory) and isinstance(t, dn.Ensemble)
    assert t.timestep == 1.0 and isinstance(t.atom_slice([0, 1]), dmd.Trajectory)


def test_atom_slice_inplace(ens):
    t = dmd.Trajectory(ens.xyz, ens.topology)
    assert t.atom_slice([0, 1, 2], inplace=True) is t and t.n_atoms == 3


def test_load_helpers(pdb_path):
    assert dmd.load_frame(pdb_path, 4).n_frames == 1
    assert dmd.load_topology(pdb_path).n_atoms == 423
    assert dmd.load_pdb(pdb_path, stride=10).n_frames == 2
