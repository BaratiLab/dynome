import json
import os

import numpy as np
import pytest

import dynome as dn
import dynome_view as dv


def frame(page):
    return page.evaluate("window.dynomeView.state.frame")


# -- building pages (no browser needed) ----------------------------------------------------------
def test_page_is_self_contained(ens, tmp_path):
    v = dv.view(ens, title="A <test> & title")
    assert "<title>A &lt;test&gt; &amp; title</title>" in v.html
    import re
    assert "$3Dmol" in v.html and v.html.count("<script>") == 3
    assert not re.search(r"<(script|link|img|iframe)[^>]*(src|href)=", v.html)   # nothing fetched
    assert v.info == {"title": "A <test> & title", "frames_shown": 20, "frames_total": 20,
                      "atoms_shown": 423, "style": "cartoon", "color": "spectrum",
                      "has_plot": False}
    path = v.save(tmp_path / "v.html")
    assert os.path.getsize(path) == len(v.html.encode()) and 0.9e6 < len(v.html) < 2e6
    assert "20 of 20 frames" in repr(v)
    frame_html = v._repr_html_()
    assert frame_html.startswith("<iframe srcdoc=") and "&lt;script&gt;" in frame_html
    assert "<script>" not in frame_html                                   # fully escaped


def test_data_cannot_break_out_of_the_script(ens):
    v = dv.view(ens[:2], value_label="</script><b>x", values=[0.0, 1.0], title="</script>")
    body = v.html.split("const DATA = ")[1].split(";</script>")[0]
    data = json.loads(body.replace("<\\/", "</"))
    assert data["plot"]["ylabel"] == "</script><b>x" and "</script" not in body


def test_frames_are_thinned_to_a_budget(ens):
    long = ens.join([ens] * 24)                                         # 500 frames
    v = dv.view(long, max_frames=50)
    assert v.info["frames_shown"] == 50 and v.info["frames_total"] == 500
    assert dv.view(long).info["frames_shown"] == 200
    big_top = dn.Topology(["C"] * 20000, ["C"] * 20000, np.arange(20000) // 10, ["LIG"] * 2000,
                          np.arange(2000), [0] * 2000)
    big = dn.Ensemble(np.random.default_rng(0).normal(size=(40, 20000, 3)), big_top)
    assert dv.view(big, style="line", align=False).info["frames_shown"] == 15     # 300k / 20k
    with pytest.raises(dv.ViewError, match="too much for one page"):
        dv.view(big, frames=range(40), style="line")
    picked = dv.view(ens, frames=[3, -1, 3])
    assert picked.info["frames_shown"] == 3
    assert json.loads(picked.html.split("const DATA = ")[1].split(";</script>")[0].replace(
        "<\\/", "</"))["frameIndex"] == [3, 19, 3]


def test_selection_style_and_colour_choices(ens, small_molecule):
    ca = dv.view(ens, selection="name CA", style="sphere", color="chain")
    assert (ca.info["atoms_shown"], ca.info["style"], ca.info["color"]) == (28, "sphere", "chain")
    assert dv.view(small_molecule).info["style"] == "stick"
    assert dv.view(small_molecule).info["color"] == "element"
    annotated = dn.Ensemble(ens.xyz, ens.topology, annotations={"plddt": np.linspace(30, 95, 28)})
    v = dv.view(annotated, color="plddt")
    assert v.info["color"] == "values" and "<span>plddt</span><span>30</span>" in v.html
    assert "<span>95</span>" in v.html
    fixed = dv.view(ens, color=np.arange(423.0), color_range=(0, 1000))
    assert "<span>0</span>" in fixed.html and "<span>1e+03</span>" in fixed.html


def test_view_refuses_bad_requests(ens, small_molecule):
    cases = [
        (dict(style="ribbon"), "style must be one of"),
        (dict(selection="water"), "matches no atoms"),
        (dict(values=np.zeros(5)), r"must have shape \(20,\)"),
        (dict(values=np.full(20, np.nan)), "NaN"),
        (dict(scatter=np.zeros((20, 3))), r"must have shape \(20, 2\)"),
        (dict(values=np.zeros(20), scatter=np.zeros((20, 2))), "not both"),
        (dict(color="confidence"), "annotations: none"),
        (dict(color=np.zeros(7)), "per atom"),
        (dict(frames=[99]), "between 0 and 19"),
        (dict(frames=[]), "frames is empty"),
        (dict(max_frames=0), "at least 1"),
    ]
    for kwargs, message in cases:
        with pytest.raises(dv.ViewError, match=message):
            dv.view(ens, **kwargs)
    with pytest.raises(dv.ViewError, match="cartoon needs"):
        dv.view(small_molecule, style="cartoon")
    with pytest.raises(dv.ViewError, match="no frames"):
        dv.view(ens[0:0])


def test_view_does_not_change_the_ensemble(ens):
    before = ens.xyz.copy()
    dv.view(ens, values=np.arange(20.0))
    dv.view(ens[:1])
    np.testing.assert_array_equal(ens.xyz, before)


def test_stored_ensembles_can_be_viewed(ens, tmp_path):
    dn.save(ens, tmp_path / "s.dynome", chunk_frames=6)
    v = dv.view(dn.open_store(tmp_path / "s.dynome"), max_frames=5, values=np.arange(20.0))
    assert v.info["frames_shown"] == 5


# -- in a real browser -----------------------------------------------------------------------
def test_renders_offline_without_errors(ens, open_page):
    page = open_page(dv.view(ens, color=dn.rmsf(ens, ens, 0)))
    assert page.problems == []
    assert page.inner_text("#label") == "frame 1 of 20 · 0 ps"
    assert page.evaluate("window.dynomeView.viewer.getModel().selectedAtoms({}).length") == 423
    assert page.evaluate("window.dynomeView.viewer.getNumFrames()") == 20
    assert not page.is_visible("#plot") and page.is_visible("#legend")
    # the canvas is not blank: the molecule was actually drawn
    shot = page.locator("#viewer").screenshot()
    assert len(shot) > 12000


def test_colour_scale_runs_red_low_to_blue_high(ens, open_page):
    page = open_page(dv.view(ens, color=np.arange(28.0)))
    low, high = page.evaluate("""() => { const g = new $3Dmol.Gradient.ROYGB(0, 100);
        return [g.valueToHex(0), g.valueToHex(100)]; }""")
    assert (low >> 16) > 200 and (low & 255) < 60            # red at the low end
    assert (high & 255) > 200 and (high >> 16) < 60          # blue at the high end
    assert "#e03c31" in page.inner_html("#legend").split("#2f6fb5")[0]   # legend drawn the same way


def test_slider_keys_and_play(ens, open_page):
    page = open_page(dv.view(ens, frame_ms=40))
    page.locator("#slider").fill("7")
    assert frame(page) == 7 and page.inner_text("#label").startswith("frame 8 of 20")
    page.locator("h1").click()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowLeft")
    assert frame(page) == 8
    for _ in range(30):
        page.keyboard.press("ArrowRight")
    assert frame(page) == 19                                  # stops at the last frame
    page.click("#play")
    assert page.inner_text("#play") == "Pause"
    page.wait_for_timeout(500)
    assert page.evaluate("window.dynomeView.state.playing") is True
    page.click("#play")
    stopped = frame(page)
    page.wait_for_timeout(200)
    assert frame(page) == stopped and page.inner_text("#play") == "Play"
    assert page.problems == []


def test_clicking_the_series_plot_selects_that_frame(ens, open_page):
    ca = ens.topology.select("name CA")
    values = dn.rmsd(ens, ens, 0, atom_indices=ca)
    page = open_page(dv.view(ens, values=values, value_label="RMSD (nm)"))
    box = page.locator("#plot").bounding_box()
    left, right = box["x"] + 58, box["x"] + box["width"] - 14           # the plot's data area
    for target in (0, 5, 13, 19):
        page.mouse.click(left + (right - left) * target / 19, box["y"] + 60)
        assert frame(page) == target
        assert page.inner_text("#label") == (
            f"frame {target + 1} of 20 · {target} ps · RMSD (nm) "
            + page.evaluate(f"String(Math.round({float(values[target])} * 1000) / 1000)")
            if values[target] > 1e-6 else f"frame 1 of 20 · 0 ps · RMSD (nm) 0")
    assert page.problems == []


def test_clicking_the_scatter_map_selects_the_nearest_frame(ens, open_page):
    angle = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    xy = np.stack([np.cos(angle), np.sin(angle)], axis=1)               # frames on a circle
    page = open_page(dv.view(ens, scatter=xy, scatter_labels=("tIC 1", "tIC 2")))
    for target in (0, 4, 9, 16):
        px = page.evaluate(f"""() => {{ const d = window.dynomeView.data.plot;
            const c = document.getElementById('plot').getBoundingClientRect();
            const xs = d.x, ys = d.y, m = {{l: 58, r: 14, t: 12, b: 38}};
            let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
            const px = (x1 - x0) * 0.04, py = (y1 - y0) * 0.06; x0 -= px; x1 += px; y0 -= py; y1 += py;
            return [c.left + m.l + (xs[{target}] - x0) / (x1 - x0) * (c.width - m.l - m.r),
                    c.top + c.height - m.b - (ys[{target}] - y0) / (y1 - y0) * (c.height - m.t - m.b)]; }}""")
        page.mouse.click(px[0], px[1])
        assert frame(page) == target
    assert page.problems == []


def test_single_frame_and_small_molecule_pages(ens, small_molecule, open_page):
    one = open_page(dv.view(ens[4]))
    assert not one.is_visible("#play") and not one.is_visible("#slider")
    assert one.inner_text("#label") == "frame 1 of 1 · 4 ps" and one.problems == []
    mol = open_page(dv.view(small_molecule))
    assert mol.inner_text("#label") == "frame 1 of 6" and mol.problems == []
    assert mol.evaluate("window.dynomeView.viewer.getModel().selectedAtoms({}).length") == 4


def test_link_can_open_at_a_frame(ens, open_page):
    page = open_page(dv.view(ens), fragment="#frame=11")
    assert frame(page) == 11 and page.inner_text("#label").startswith("frame 12 of 20")
    assert frame(open_page(dv.view(ens), fragment="#frame=500")) == 19


def test_thinned_view_reports_original_frame_numbers(ens, open_page):
    long = ens.join([ens] * 4)                                          # 100 frames, 5 members
    page = open_page(dv.view(long, max_frames=10, values=np.arange(100.0)))
    page.locator("#slider").fill("9")
    assert page.inner_text("#label").startswith("frame 100 of 100")
    assert page.evaluate("window.dynomeView.data.plot.xlabel") == "frame shown"


# -- exports ------------------------------------------------------------------------------------
@pytest.mark.parametrize("program,ext,must_have", [
    ("pymol", ".pml", ["load out.pdb, out", "show cartoon, out", "spectrum b, red_yellow_blue", "mplay"]),
    ("vmd", ".tcl", ["mol new {out.pdb} type pdb waitfor all", "mol representation NewCartoon",
                     "mol color Beta", "mol scaleminmax top 0"]),
    ("chimerax", ".cxc", ["open out.pdb coordsets true", "show cartoons", "color bfactor range"]),
])
def test_exports(ens, tmp_path, program, ext, must_have):
    rmsf = dn.rmsf(ens, ens, 0) * 10
    out = dv.export(ens, tmp_path / "out", program, color=rmsf)
    assert out["script"].endswith("out" + ext) and out["n_frames"] == 20
    script = open(out["script"]).read()
    for text in must_have:
        assert text in script, text
    back = dn.load(out["structure"])
    assert back.n_frames == 20 and back.topology == ens.topology
    lines = [l for l in open(out["structure"]) if l.startswith("ATOM")][:423]
    np.testing.assert_allclose([float(l[60:66]) for l in lines], rmsf, atol=0.006)
    assert out["color_range"] == pytest.approx([rmsf.min(), rmsf.max()])
    np.testing.assert_allclose(dn.rmsd(back, back, 0), dn.rmsd(ens, ens, 0), atol=2e-4)


def test_export_variants_and_errors(ens, small_molecule, tmp_path):
    plain = dv.export(ens, tmp_path / "p", "pymol", frames=[0])
    assert plain["color_range"] is None and "spectrum count, rainbow" in open(plain["script"]).read()
    assert "zoom" in open(plain["script"]).read() and plain["n_frames"] == 1
    mol = open(dv.export(small_molecule, tmp_path / "my mol", "vmd")["script"]).read()
    assert "Licorice" in mol and "mol new {my mol.pdb}" in mol
    assert "open m.pdb coordsets true" in open(dv.export(small_molecule, tmp_path / "m", "chimerax")["script"]).read()
    with pytest.raises(dv.ViewError, match="program must be"):
        dv.export(ens, tmp_path / "x", "rasmol")
    with pytest.raises(dv.ViewError, match="rescale"):
        dv.export(ens, tmp_path / "x", "pymol", color=np.full(423, 5000.0))
    with pytest.raises(dv.ViewError, match="not an annotation"):
        dv.export(ens, tmp_path / "x", "pymol", color="plddt")
    assert not os.path.exists(tmp_path / "x.pdb")


# -- figures ------------------------------------------------------------------------------------
def test_figures(ens, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(-1, 0.3, 4000), rng.normal(1, 0.3, 1000)])
    y = rng.normal(0, 0.5, 5000)
    fig = dv.plot_free_energy(x, y, labels=("tIC 1", "tIC 2"))
    mesh = fig.axes[0].collections[0].get_array()
    f = np.asarray(mesh).reshape(60, 60)                    # rows are y bins
    assert np.nanmin(f) == 0.0 and fig.axes[0].get_xlabel() == "tIC 1"
    left, right = np.nanmin(f[:, :30]), np.nanmin(f[:, 30:])
    assert right - left == pytest.approx(2.494 * np.log(4), abs=0.8)     # 4:1 populations
    w = np.where(x < 0, 1.0, 4.0)                           # weights that even the two wells out
    f2 = np.asarray(dv.plot_free_energy(x, y, weights=w).axes[0].collections[0].get_array()).reshape(60, 60)
    assert abs(np.nanmin(f2[:, 30:]) - np.nanmin(f2[:, :30])) < 0.8
    rama = dv.plot_ramachandran(ens)
    assert rama.axes[0].get_xlabel() == "phi (degrees)" and rama.axes[0].get_title() == "26 residues"
    assert dv.plot_ramachandran(ens, residue=5).axes[0].get_title() == "GLY6"
    cmap = dv.plot_contact_map(ens)
    grid = np.ma.filled(cmap.axes[0].images[0].get_array(), np.nan)
    assert grid.shape == (28, 28) and np.nanmax(grid) <= 1 + 1e-9 and np.isnan(grid[0, 1])
    np.testing.assert_allclose(grid[0, 10], grid[10, 0])
    ts = dv.plot_timeseries(ens.join(ens), np.arange(40.0), "RMSD (nm)")
    assert len(ts.axes[0].lines) == 2 and ts.axes[0].get_ylabel() == "RMSD (nm)"
    for name, figure in (("fe", fig), ("rama", rama), ("contacts", cmap), ("ts", ts)):
        figure.savefig(tmp_path / f"{name}.png", dpi=80)
        assert os.path.getsize(tmp_path / f"{name}.png") > 3000
    for call, message in (
            (lambda: dv.plot_free_energy([1, 2], [1]), "same, non-zero length"),
            (lambda: dv.plot_free_energy([1, 2], [1, 2], weights=[1]), "one non-negative entry"),
            (lambda: dv.plot_ramachandran(ens, residue=0), "no phi/psi pair"),
            (lambda: dv.plot_timeseries(ens, np.zeros(3)), "one entry per frame")):
        with pytest.raises(dv.ViewError, match=message):
            call()


def test_implied_timescales_figure():
    dk = pytest.importorskip("dynome_kinetics")
    import matplotlib
    matplotlib.use("Agg")
    rng = np.random.default_rng(0)
    s = (np.cumsum(rng.random(6000) < 0.02) % 2)
    phi = np.where(s == 0, -1.0, 2.0) + rng.normal(0, 0.2, 6000)
    x = np.zeros((6000, 4, 3))
    x[:, 0], x[:, 2] = [-0.05, 0.14, 0.0], [0.15, 0.0, 0.0]
    x[:, 3] = np.stack([np.full(6000, 0.2), 0.14 * np.cos(phi), 0.14 * np.sin(phi)], axis=1)
    top = dn.Topology(["C"] * 4, ["C"] * 4, [0] * 4, ["LIG"], [1], [0])
    model = dk.build_msm(dn.Ensemble(x, top, time=np.arange(6000) * 2.0), lag=3,
                         features=[("dihedrals", [[0, 1, 2, 3]])], n_clusters=8)
    fig = dv.plot_implied_timescales(model, [1, 2, 4, 8], k=2)
    ax = fig.axes[0]
    assert len(ax.lines) == 2 and ax.get_yscale() == "log" and ax.get_xlabel() == "lag time (ps)"
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [2, 4, 8, 16])


def test_registered_with_dynome():
    assert {"view", "export.pymol", "export.vmd", "export.chimerax"} <= set(dn.plugins.available("sink"))
    assert dn.plugins.get("sink", "view") is dv.view and dn.plugins.discover() == {}
