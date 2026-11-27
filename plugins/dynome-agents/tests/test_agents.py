import json
import os
import subprocess
import sys

import anyio
import numpy as np
import pytest

import dynome as dn
from dynome_agents import ToolError, Workspace, validate
from dynome_agents.cli import main as cli

from conftest import toy_trajectories

BOTH = ["peptide.pdb", "peptide.dynome"]


def load(ws, info):
    return np.load(os.path.join(ws.root, info["saved_to"]))


# -- the workspace boundary ---------------------------------------------------------------------
def test_paths_cannot_leave_the_workspace(ws, reg, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "secret.pdb").write_text("x")
    os.symlink(outside, os.path.join(ws.root, "link"))
    for path in ("../x.pdb", "/etc/passwd", str(outside / "secret.pdb"), "link/secret.pdb",
                 "a/../../x", "~/x.pdb"):
        with pytest.raises(ToolError, match="outside the workspace"):
            reg.call(ws, "describe", {"path": path})
    with pytest.raises(ToolError, match="outside the workspace"):
        reg.call(ws, "convert", {"source": "peptide.pdb", "destination": "link/out.pdb"})
    with pytest.raises(ToolError, match="outside the workspace"):
        reg.call(ws, "list_files", {"directory": ".."})
    assert not (outside / "out.pdb").exists()
    for bad in ("", "   ", "a\x00b"):
        with pytest.raises(ToolError, match="non-empty string"):
            ws.resolve(bad)
    assert ws.resolve(os.path.join(ws.root, "peptide.pdb")).endswith("peptide.pdb")


def test_missing_and_unreadable_inputs(ws, reg):
    with pytest.raises(ToolError, match="does not exist in the workspace"):
        reg.call(ws, "describe", {"path": "nope.pdb"})
    os.makedirs(os.path.join(ws.root, "plain"))
    with pytest.raises(ToolError, match="not a dynome store"):
        reg.call(ws, "describe", {"path": "plain"})
    open(os.path.join(ws.root, "junk.pdb"), "w").write("not a pdb\n")
    with pytest.raises(ToolError, match="could not read"):
        reg.call(ws, "describe", {"path": "junk.pdb"})
    with pytest.raises(ToolError, match="workspace root"):
        Workspace(os.path.join(ws.root, "missing"))


# -- argument checking --------------------------------------------------------------------------
def test_validation_messages(ws, reg):
    cases = [
        ("describe", {}, r"needs \['path'\]"),
        ("describe", {"path": "peptide.pdb", "colour": 1}, "does not take"),
        ("describe", {"path": 5}, "must be of type string"),
        ("rmsd", {"path": "peptide.pdb", "frame": "0"}, "must be of type integer"),
        ("rmsd", {"path": "peptide.pdb", "frame": True}, "must be of type integer"),
        ("contacts", {"path": "peptide.pdb", "scheme": "magic"}, "must be one of"),
        ("contacts", {"path": "peptide.pdb", "cutoff_nm": 0}, "greater than 0"),
        ("surface_area", {"path": "peptide.pdb", "stride": 0}, "at least 1"),
        ("distances", {"path": "peptide.pdb", "pairs": []}, "at least 1 item"),
        ("nonsense", {}, "no tool named"),
    ]
    for tool, args, message in cases:
        with pytest.raises(ToolError, match=message):
            reg.call(ws, tool, args)
    assert validate({"path": "a", "top": None}, reg.get("describe").schema, "describe") == {"path": "a"}
    with pytest.raises(ToolError, match="must be an object"):
        validate([1], reg.get("describe").schema, "describe")


def test_every_schema_is_well_formed(reg):
    assert len(reg.names()) == 14
    for tool in reg.tools():
        s = tool.schema
        assert s["type"] == "object" and s["additionalProperties"] is False
        assert set(s["required"]) <= set(s["properties"])
        assert all("type" in p for p in s["properties"].values()), tool.name
        assert tool.description.endswith(".") and len(tool.description) > 30
        json.dumps(s)


# -- tools on files and on stores give the same answers --------------------------------------------
@pytest.mark.parametrize("path", BOTH)
def test_describe(ws, reg, path):
    d = reg.call(ws, "describe", {"path": path})
    assert (d["n_frames"], d["n_atoms"], d["n_residues"]) == (20, 423, 28)
    assert d["protein_sequence"] == "ENFSGGCVAGYMRTPDGRCKPTFYQLIT" and d["n_hydrogens"] == 206
    assert d["stored_on_disk"] == path.endswith(".dynome") and d["time_ps"]["step"] == 1.0
    json.dumps(d)


@pytest.mark.parametrize("path", BOTH)
def test_analysis_tools_match_the_library(ws, reg, path):
    ens = dn.load(os.path.join(ws.root, "peptide.pdb"))
    ca = ens.topology.select("name CA")
    r = reg.call(ws, "rmsd", {"path": path, "selection": "name CA", "frame": 3})
    np.testing.assert_allclose(load(ws, r["values"]), dn.rmsd(ens, ens, 3, atom_indices=ca), atol=1e-6)
    assert r["n_atoms_used"] == 28 and r["unit"] == "nm" and r["values"]["shape"] == [20]
    g = reg.call(ws, "radius_of_gyration", {"path": path, "selection": "name CA"})
    np.testing.assert_allclose(load(ws, g["values"]), dn.compute_rg(ens.atom_slice(ca)), rtol=1e-6)
    assert g["ensemble_average"] == pytest.approx(dn.compute_rg(ens.atom_slice(ca)).mean())
    f = reg.call(ws, "rmsf", {"path": path, "selection": "name CA"})
    np.testing.assert_allclose(load(ws, f["values"]), dn.rmsf(ens, ens, 0, atom_indices=ca), atol=1e-6)
    assert len(f["most_mobile_atoms"]) == 5 and f["most_mobile_atoms"][0]["atom"].endswith("-CA")
    d = reg.call(ws, "distances", {"path": path, "pairs": [[0, 100], [5, 400]]})
    np.testing.assert_allclose(load(ws, d["values"]), dn.compute_distances(ens, [[0, 100], [5, 400]]))
    assert d["pairs"][0]["atoms"] == ["GLU1-N", str(ens.topology.atom(100))]
    t = reg.call(ws, "backbone_torsions", {"path": path})
    np.testing.assert_allclose(load(ws, t["phi"]), dn.compute_phi(ens)[1], atol=1e-6)
    assert t["psi"]["residues"][0] == "GLU1" and t["phi"]["residues"][0] == "ASN2"
    c = reg.call(ws, "contacts", {"path": path, "scheme": "ca", "cutoff_nm": 0.8})
    dist, pairs = dn.compute_contacts(ens, scheme="ca")
    np.testing.assert_allclose(load(ws, c["distances"]), dist, atol=1e-6)
    assert c["n_residue_pairs"] == len(pairs) and 0 < c["most_frequent"][0]["fraction"] <= 1
    assert c["n_pairs_in_contact_over_half_the_time"] == int(((dist < 0.8).mean(0) > 0.5).sum())
    s = reg.call(ws, "surface_area", {"path": path, "stride": 10})
    np.testing.assert_allclose(load(ws, s["values"]), dn.shrake_rupley(ens[::10], mode="residue"))
    assert s["n_frames_used"] == 2
    for result in (r, g, f, d, t, c, s):
        assert len(json.dumps(result)) < 4000                # replies stay small


def test_select_and_empty_selection(ws, reg):
    s = reg.call(ws, "select", {"path": "peptide.pdb", "selection": "resid 0 and backbone"})
    assert s["n_atoms"] == 4 and s["first_atoms"] == ["GLU1-N", "GLU1-CA", "GLU1-C", "GLU1-O"]
    np.testing.assert_array_equal(load(ws, s["indices"]), [0, 1, 2, 3])
    assert reg.call(ws, "select", {"path": "peptide.pdb", "selection": "water"})["n_atoms"] == 0
    with pytest.raises(ToolError, match="matches no atoms"):
        reg.call(ws, "rmsd", {"path": "peptide.pdb", "selection": "water"})
    with pytest.raises(ToolError, match="select failed"):
        reg.call(ws, "select", {"path": "peptide.pdb", "selection": "bogus words"})


def test_rmsd_to_another_file_and_bad_frames(ws, reg):
    reg.call(ws, "convert", {"source": "peptide.pdb", "destination": "ca.pdb", "selection": "name CA"})
    r = reg.call(ws, "rmsd", {"path": "peptide.dynome", "reference": "ca.pdb", "selection": "name CA"})
    ens = dn.load(os.path.join(ws.root, "peptide.pdb"))
    np.testing.assert_allclose(load(ws, r["values"]),
                               dn.rmsd(ens, ens, 0, atom_indices=ens.topology.select("name CA")), atol=1e-4)
    with pytest.raises(ToolError, match="correspond one to one"):
        reg.call(ws, "rmsd", {"path": "peptide.pdb", "reference": "ca.pdb"})
    with pytest.raises(ToolError, match="out of range"):
        reg.call(ws, "rmsd", {"path": "peptide.pdb", "frame": 99})
    with pytest.raises(ToolError, match="between 0 and 422"):
        reg.call(ws, "distances", {"path": "peptide.pdb", "pairs": [[0, 999]]})
    with pytest.raises(ToolError, match="list of"):
        reg.call(ws, "distances", {"path": "peptide.pdb", "pairs": [[0, 1, 2]]})


def test_convert_and_overwrite_rules(ws, reg):
    out = reg.call(ws, "convert", {"source": "peptide.pdb", "destination": "sub/heavy.dynome",
                                   "selection": "not element H", "stride": 4})
    assert out == {"written": os.path.join("sub", "heavy.dynome"), "n_frames": 5, "n_atoms": 217}
    lazy = reg.call(ws, "convert", {"source": "peptide.dynome", "destination": "ca.dynome",
                                    "selection": "name CA", "stride": 2})
    assert (lazy["n_frames"], lazy["n_atoms"]) == (10, 28)
    np.testing.assert_array_equal(
        dn.open_store(os.path.join(ws.root, "ca.dynome")).load().xyz,
        dn.load(os.path.join(ws.root, "peptide.pdb")).xyz[::2][:, dn.load(
            os.path.join(ws.root, "peptide.pdb")).topology.select("name CA")])
    reg.call(ws, "convert", {"source": "peptide.dynome", "destination": "t.xtc", "stride": 5})
    back = reg.call(ws, "describe", {"path": "t.xtc", "top": "peptide.pdb"})
    assert back["n_frames"] == 4
    with pytest.raises(ToolError, match="pass 'top'"):
        reg.call(ws, "describe", {"path": "t.xtc"})
    before = open(os.path.join(ws.root, "peptide.pdb")).read()
    with pytest.raises(ToolError, match="already exists"):
        reg.call(ws, "convert", {"source": "ca.dynome", "destination": "peptide.pdb"})
    assert open(os.path.join(ws.root, "peptide.pdb")).read() == before
    os.makedirs(os.path.join(ws.root, "notes"))
    open(os.path.join(ws.root, "notes", "keep.txt"), "w").write("keep")
    for src in ("peptide.pdb", "peptide.dynome"):
        with pytest.raises(ToolError):
            reg.call(ws, "convert", {"source": src, "destination": "notes", "overwrite": True})
    assert open(os.path.join(ws.root, "notes", "keep.txt")).read() == "keep"
    again = reg.call(ws, "convert", {"source": "peptide.pdb", "destination": "ca.dynome",
                                     "overwrite": True})
    assert again["n_atoms"] == 423


def test_results_never_overwrite_each_other(ws, reg):
    a = reg.call(ws, "radius_of_gyration", {"path": "peptide.pdb"})["values"]["saved_to"]
    b = reg.call(ws, "radius_of_gyration", {"path": "peptide.pdb"})["values"]["saved_to"]
    assert a != b and a == os.path.join("results", "rg-001.npy")
    files = reg.call(ws, "list_files", {})["entries"]
    kinds = {e["path"]: e["kind"] for e in files}
    assert kinds["peptide.dynome"] == "dynome store" and kinds["results"] == "directory"
    assert kinds["peptide.pdb"] == "file"


# -- kinetics and simulation --------------------------------------------------------------------
def test_build_msm_tool(ws, reg):
    dn.save(toy_trajectories(), os.path.join(ws.root, "toy.dynome"))
    args = {"path": "toy.dynome", "lag": 5, "n_clusters": 20, "n_metastable": 3,
            "features": [{"kind": "dihedrals", "indices": [[0, 1, 2, 3]]}]}
    m = reg.call(ws, "build_msm", args)
    assert m["lag_time_ps"] == 10.0 and m["n_trajectories"] == 3 and m["n_states"] == 20
    assert 30 < m["slowest_timescales_ps"][0] < 80 and m["fraction_of_frames_in_model"] == 1.0
    assert sorted(m["metastable_populations"]) == pytest.approx([0.19, 0.32, 0.48], abs=0.08)
    assert m["chapman_kolmogorov_max_error"] < 0.06 and set(m["implied_timescales_ps"]) == {"2", "5", "10"}
    w = load(ws, m["frame_weights"])
    assert w.shape == (12000,) and w.sum() == pytest.approx(1.0)
    json.dumps(m)
    with pytest.raises(ToolError, match="no time axis"):
        e = toy_trajectories(1, 50)
        dn.save(dn.Ensemble(e.xyz, e.topology), os.path.join(ws.root, "samples.dyn.npz"))
        reg.call(ws, "build_msm", {**args, "path": "samples.dyn.npz"})
    with pytest.raises(ToolError, match="each feature is"):
        reg.call(ws, "build_msm", {**args, "features": [{"kind": "magic"}]})
    with pytest.raises(ToolError, match="no backbone torsions"):
        reg.call(ws, "build_msm", {"path": "toy.dynome", "lag": 5})
    with pytest.raises(ToolError, match="not shorter than the longest"):
        reg.call(ws, "build_msm", {**args, "lag": 100000})


def test_simulation_tools_and_step_cap(ws, reg):
    run = {"path": "peptide.pdb", "store": "run.dynome", "n_steps": 20, "report_interval": 10,
           "minimize": False, "seed": 1, "platform": "CPU"}
    s = reg.call(ws, "simulate", run)
    assert (s["n_frames"], s["n_atoms"], s["n_members"], s["platform"]) == (2, 423, 1, "CPU")
    assert s["simulated_time_ps_per_member"] == pytest.approx(0.04)
    again = reg.call(ws, "simulate", {**run, "path": "peptide.dynome", "frame": 5})
    assert (again["n_frames"], again["n_members"]) == (4, 2)            # appended as a new member
    d = reg.call(ws, "describe", {"path": "run.dynome"})
    assert d["provenance"]["source"] == "md" and d["time_ps"]["step"] == pytest.approx(0.02)

    small = Workspace(ws.root, max_steps=100)
    with pytest.raises(ToolError, match="allows at most 100"):
        reg.call(small, "simulate", {**run, "store": "big.dynome", "n_steps": 101})
    ad = {k: v for k, v in run.items() if k not in ("minimize", "seed")}
    with pytest.raises(ToolError, match="1,000 steps in total"):
        reg.call(small, "adaptive_sampling", {**ad, "store": "ad.dynome", "rounds": 5,
                                              "runs_per_round": 2, "n_steps": 100})
    assert not os.path.exists(os.path.join(ws.root, "ad.dynome"))
    assert not os.path.exists(os.path.join(ws.root, "big.dynome"))
    with pytest.raises(ToolError, match="not a dynome store"):
        reg.call(ws, "simulate", {**run, "store": "peptide.pdb"})
    with pytest.raises(ToolError, match="out of range"):
        reg.call(ws, "simulate", {**run, "store": "x.dynome", "frame": 50})
    with pytest.raises(ToolError, match="not available here"):
        reg.call(ws, "simulate", {**run, "store": "y.dynome", "platform": "Quantum"})

    a = reg.call(ws, "adaptive_sampling", {**ad, "store": "ad.dynome", "rounds": 2,
                                           "runs_per_round": 2, "frames": [0, 7],
                                           "features": ["ca_distances"]})
    assert (a["n_frames"], a["n_members"]) == (8, 4) and len(a["rounds"]) == 2
    assert a["rounds"][1]["started_from"] == "least populated clusters"
    json.dumps(a)
    with pytest.raises(ToolError, match="already exists"):
        reg.call(ws, "adaptive_sampling", {**ad, "store": "ad.dynome", "rounds": 1, "runs_per_round": 1})


# -- command line -------------------------------------------------------------------------------
def test_cli(ws, capsys):
    root = ["--root", ws.root]
    assert cli(root + ["tools"]) == 0
    listing = capsys.readouterr().out
    assert listing.count("\n") == 14 and "describe " in listing
    assert cli(root + ["tools", "--schemas"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 14
    assert cli(root + ["describe", "peptide.dynome"]) == 0
    assert json.loads(capsys.readouterr().out)["n_frames"] == 20
    assert cli(root + ["rmsd", "peptide.pdb", "--selection", "name CA", "--frame", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["n_atoms_used"] == 28
    assert cli(root + ["distances", "peptide.pdb", "--pairs", "[[0, 10]]"]) == 0
    assert json.loads(capsys.readouterr().out)["values"]["shape"] == [20, 1]
    assert cli(root + ["rmsf", "peptide.pdb", "--no-remove-rotation"]) == 0
    capsys.readouterr()
    assert cli(root + ["call", "select", "--json", '{"path": "peptide.pdb", "selection": "name CA"}']) == 0
    assert json.loads(capsys.readouterr().out)["n_atoms"] == 28
    assert cli(root + ["convert", "peptide.pdb", "out.xyz", "--stride", "10"]) == 0
    assert json.loads(capsys.readouterr().out)["n_frames"] == 2
    # failures: JSON on stderr, status 2, nothing on stdout
    for argv in (["describe", "nope.pdb"], ["call", "describe", "--json", "{oops"],
                 ["call", "nonsense"], ["convert", "peptide.pdb", "out.xyz"]):
        assert cli(root + argv) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and "error" in json.loads(captured.err)
    assert cli(["--root", os.path.join(ws.root, "missing"), "tools"]) == 2
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cli(root + ["contacts", "peptide.pdb", "--scheme", "magic"])
    capsys.readouterr()
    assert cli([]) == 0 and "dynome" in capsys.readouterr().out


# -- MCP ------------------------------------------------------------------------------------------
def test_mcp_server_in_process(ws, reg):
    from mcp import Client
    from dynome_agents.server import make_server

    async def session():
        async with Client(make_server(ws)) as client:
            tools = (await client.list_tools()).tools
            ok = await client.call_tool("describe", {"path": "peptide.dynome"})
            bad = await client.call_tool("describe", {"path": "../../etc/passwd"})
            wrong = await client.call_tool("rmsd", {"path": "peptide.pdb", "frame": "zero"})
            unknown = await client.call_tool("nonsense", {})
            return tools, ok, bad, wrong, unknown, client.instructions
    tools, ok, bad, wrong, unknown, instructions = anyio.run(session)
    assert sorted(t.name for t in tools) == reg.names()
    by_name = {t.name: t for t in tools}
    assert by_name["rmsd"].input_schema == reg.get("rmsd").schema
    assert by_name["rmsd"].annotations.read_only_hint is True
    assert by_name["simulate"].annotations.read_only_hint is False
    assert not ok.is_error and ok.structured_content["n_atoms"] == 423
    assert json.loads(ok.content[0].text)["protein_sequence"].startswith("ENFSGG")
    for result, message in ((bad, "outside the workspace"), (wrong, "must be of type integer"),
                            (unknown, "no tool named")):
        assert result.is_error and message in result.content[0].text
    assert "workspace" in instructions


def test_mcp_server_over_stdio(ws):
    from mcp import Client, StdioServerParameters
    params = StdioServerParameters(command=sys.executable, args=[
        "-m", "dynome_agents.cli", "--root", ws.root, "--max-steps", "50", "mcp"])

    async def session():
        async with Client(params) as client:
            names = [t.name for t in (await client.list_tools()).tools]
            rg = await client.call_tool("radius_of_gyration", {"path": "peptide.pdb"})
            capped = await client.call_tool("simulate", {
                "path": "peptide.pdb", "store": "r.dynome", "n_steps": 51, "report_interval": 10})
            return names, rg, capped
    names, rg, capped = anyio.run(session)
    assert "build_msm" in names and len(names) == 14
    assert rg.structured_content["unit"] == "nm"
    assert os.path.exists(os.path.join(ws.root, rg.structured_content["values"]["saved_to"]))
    assert capped.is_error and "allows at most 50" in capped.content[0].text


def test_command_is_installed():
    out = subprocess.run(["dynome", "tools"], capture_output=True, text=True)
    assert out.returncode == 0 and "describe" in out.stdout
