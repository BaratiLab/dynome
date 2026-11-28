import numpy as np
import pytest

import dynome as dn
import dynome_kinetics as dk
import dynome_sim as ds

from conftest import FEATURES, TOY_RUN


def wells(ens):
    phi = np.degrees(dn.compute_dihedrals(ens, [[0, 1, 2, 3]])[:, 0])
    return np.argmin(np.abs(((phi[:, None] - np.array([-60.0, 60.0, 180.0]) + 180) % 360) - 180), axis=1)


# -- the runner -----------------------------------------------------------------------------
def test_run_returns_frames_time_and_provenance(toy):
    system, start = toy
    out = ds.run(system, start, n_steps=2000, report_interval=100, seed=1, **TOY_RUN)
    assert out.n_frames == 20 and out.n_atoms == 4 and out.topology == system.topology
    long = ds.run(system, start, n_steps=2500, report_interval=10, seed=1, flush_frames=40, **TOY_RUN)
    assert long.n_frames == 250 and set(long.members) == {0}      # blocks stay one member
    np.testing.assert_allclose(out.time, np.arange(1, 21) * 0.1)          # 100 steps x 1 fs
    assert set(out.members) == {0}
    p = out.provenance
    assert (p["source"], p["temperature_K"], p["timestep_fs"], p["seed"], p["platform"]) == (
        "md", 400.0, 1.0, 1, "Reference")
    assert np.isfinite(out.xyz).all() and out.unitcell_lengths is None


def test_physics_is_sane(toy):
    system, start = toy
    out = ds.run(system, start, n_steps=200_000, report_interval=100, seed=3, **TOY_RUN)
    bonds = dn.compute_distances(out, [[0, 1], [1, 2], [2, 3]])
    assert abs(bonds.mean() - 0.153) < 0.003 and bonds.std() < 0.01
    angles = np.degrees(dn.compute_angles(out, [[0, 1, 2], [1, 2, 3]]))
    assert abs(angles.mean() - 111.0) < 3.0
    visited = np.bincount(wells(out), minlength=3) / out.n_frames
    assert (visited > 0.15).all()                 # three equal wells: each near one third


def test_same_seed_same_trajectory_different_seed_differs(toy):
    system, start = toy
    a = ds.run(system, start, 500, 50, seed=7, **TOY_RUN)
    b = ds.run(system, start, 500, 50, seed=7, **TOY_RUN)
    c = ds.run(system, start, 500, 50, seed=8, **TOY_RUN)
    np.testing.assert_array_equal(a.xyz, b.xyz)
    assert np.abs(a.xyz - c.xyz).max() > 1e-3


def test_store_output_matches_memory_and_can_be_extended(toy, tmp_path):
    system, start = toy
    memory = ds.run(system, start, 2500, 100, seed=4, **TOY_RUN)
    path = tmp_path / "run.dynome"
    stored = ds.run(system, start, 2500, 100, seed=4, store=path, flush_frames=7, **TOY_RUN)
    assert isinstance(stored, dn.StoredEnsemble) and stored.n_frames == 25
    reopened = dn.open_store(path)
    np.testing.assert_array_equal(reopened.load().xyz, memory.xyz)
    np.testing.assert_allclose(reopened.time, memory.time)
    assert reopened.provenance["source"] == "md" and reopened.provenance["seed"] == 4
    # continue the same run into the same store
    last = reopened[-1]
    ds.run(system, last, 500, 100, seed=5, store=path, member=0,
           start_time_ps=float(reopened.time[-1]), **TOY_RUN)
    longer = dn.open_store(path)
    assert longer.n_frames == 30 and set(longer.members) == {0}
    np.testing.assert_allclose(np.diff(longer.time), 0.1)


def test_minimize_and_equilibration_run_before_saving(toy):
    system, start = toy
    stretched = dn.Ensemble(start.xyz * 1.3, start.topology)
    out = ds.run(system, stretched, 100, 100, minimize=True, equilibration_steps=200, seed=1,
                 **{**TOY_RUN, "temperature": 5.0})
    assert out.n_frames == 1 and out.time[0] == pytest.approx(0.1)
    assert abs(dn.compute_distances(out, [[1, 2]])[0, 0] - 0.153) < 0.01


def test_run_many_makes_one_member_per_start(toy, tmp_path):
    system, start = toy
    starts = start.join([start, start])
    out = ds.run_many(system, starts, 300, 100, seed=10, **TOY_RUN)
    assert out.n_frames == 9 and list(out.members) == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert np.abs(out.xyz[2] - out.xyz[5]).max() > 1e-4            # different seeds per run
    stored = ds.run_many(system, starts, 300, 100, frames=[0, 2], seed=10,
                         store=tmp_path / "many.dynome", **TOY_RUN)
    assert stored.n_frames == 6 and list(stored.members) == [0, 0, 0, 1, 1, 1]
    more = ds.run_many(system, starts, 300, 100, frames=[1], store=stored.path, **TOY_RUN)
    assert list(more.members[-3:]) == [2, 2, 2]


def test_run_refuses_bad_input(toy, peptide, tmp_path):
    system, start = toy
    cases = [
        (dict(n_steps=50, report_interval=100), "no frame would be saved"),
        (dict(n_steps=0, report_interval=1), "positive whole number"),
        (dict(n_steps=100, report_interval=10, temperature=-1), "must be positive"),
        (dict(n_steps=100, report_interval=10, platform="Quantum"), "not available here"),
        (dict(n_steps=100, report_interval=10, pressure_bar=1.0), "periodic system"),
    ]
    for kwargs, message in cases:
        with pytest.raises(ds.SimulationError, match=message):
            ds.run(system, start, **{**TOY_RUN, **kwargs})
    with pytest.raises(ds.SimulationError, match="does not match the system"):
        ds.run(system, peptide, 100, 10)
    bad = dn.Ensemble(np.full((1, 4, 3), np.nan), start.topology)
    with pytest.raises(ds.SimulationError, match="NaN"):
        ds.run(system, bad, 100, 10, **TOY_RUN)
    dn.save(peptide[:1], tmp_path / "other.dynome")
    with pytest.raises(ds.SimulationError, match="different system"):
        ds.run(system, start, 100, 10, store=tmp_path / "other.dynome", **TOY_RUN)


def test_unstable_run_reports_and_keeps_frames(toy, tmp_path):
    system, start = toy
    with pytest.raises(ds.SimulationError, match="unstable"):
        ds.run(system, start, 4000, 100, store=tmp_path / "boom.dynome", seed=1,
               temperature=400.0, timestep_fs=60.0, platform="Reference")
    kept = dn.open_store(tmp_path / "boom.dynome")
    assert np.isfinite(kept.load().xyz).all()


# -- closing the loop with kinetics ---------------------------------------------------------
def test_simulation_output_feeds_an_msm(toy):
    system, start = toy
    data = ds.run_many(system, start.join([start] * 3), 150_000, 50, seed=20, **TOY_RUN)
    model = dk.build_msm(data, lag=4, features=FEATURES, n_clusters=12)
    pops = model.metastable(3)["populations"]
    np.testing.assert_allclose(np.sort(pops), 1 / 3, atol=0.08)     # three identical wells
    assert model.dt_ps == pytest.approx(0.05) and model.active_fraction == 1.0
    assert 0.5 < model.timescales(1)[0] < 50


def test_adaptive_sampling(toy, tmp_path):
    system, start = toy
    data, history = ds.adaptive_sampling(system, start, rounds=4, runs_per_round=3, n_steps=2000,
                                         report_interval=20, features=FEATURES, seed=2, **TOY_RUN)
    assert data.n_frames == 4 * 3 * 100 and len(np.unique(data.members)) == 12
    assert [h["round"] for h in history] == [1, 2, 3, 4]
    assert history[0]["started_from"] == "seeds" and history[0]["frames"] == [0, 0, 0]
    for h in history[1:]:
        assert len(h["frames"]) == 3 and max(h["frames"]) < h["total_frames"] - 300
        assert max(h["cluster_counts_chosen"]) <= h["median_cluster_count"]
    assert [h["total_frames"] for h in history] == [300, 600, 900, 1200]
    # each later run really starts where its chosen frame was
    firsts = [data.xyz[np.flatnonzero(data.members == m)[0]] for m in range(3, 6)]
    for first, origin in zip(firsts, history[1]["frames"]):
        assert np.abs(dn.compute_distances(dn.Ensemble(first, data.topology), [[0, 3]])
                      - dn.compute_distances(data[origin], [[0, 3]])).max() < 0.05
    stored, hist2 = ds.adaptive_sampling(system, start, 2, 2, 400, 20, FEATURES, seed=2,
                                         store=tmp_path / "ad.dynome", **TOY_RUN)
    assert stored.n_frames == 80 and list(np.unique(stored.members)) == [0, 1, 2, 3]
    assert stored.provenance["protocol"] == "adaptive" and len(hist2) == 2
    with pytest.raises(ds.SimulationError, match="positive whole number"):
        ds.adaptive_sampling(system, start, 0, 1, 100, 10, FEATURES)


# -- real force fields ------------------------------------------------------------------------
def test_prepare_implicit_and_run(peptide):
    system, start = ds.prepare(peptide, frames=0, solvent="implicit")
    assert system.n_atoms == 423 and start.n_frames == 1 and not system.periodic
    assert start.topology == system.topology and system.topology.n_bonds > 400
    assert system.description["solvent"] == "implicit"
    np.testing.assert_allclose(start.xyz[0], peptide.xyz[0], atol=1e-3)
    out = ds.run(system, start, 30, 10, minimize=25, seed=1, platform="CPU")
    assert out.n_frames == 3 and np.isfinite(out.xyz).all()
    np.testing.assert_allclose(out.time, [0.02, 0.04, 0.06])
    assert dn.rmsd(out, start, 0).max() < 0.3            # 60 fs: it has not gone anywhere


def test_prepare_rebuilds_hydrogens_for_several_seeds(peptide):
    heavy = peptide.atom_slice(peptide.topology.select("not element H"))
    assert not heavy.topology.is_hydrogen.any()
    system, starts = ds.prepare(heavy, frames=[0, 5, 9], solvent="vacuum")
    assert starts.n_frames == 3 and starts.topology.is_hydrogen.sum() > 150
    assert system.n_atoms == starts.n_atoms
    kept = starts.topology.select("not element H")
    np.testing.assert_allclose(starts.xyz[1][kept], heavy.xyz[5], atol=1e-3)


def test_prepare_explicit_solvent(peptide):
    system, start = ds.prepare(peptide, frames=0, solvent="explicit", padding_nm=0.8)
    assert system.periodic and system.n_atoms > 3000
    assert start.unitcell_lengths is not None and start.unitcell_lengths.min() > 2.0
    assert start.topology.select("water").size > 2500
    out = ds.run(system, start, 4, 2, minimize=False, seed=1, timestep_fs=0.5, platform="CPU",
                 pressure_bar=1.0)
    assert out.n_frames == 2 and out.unitcell_lengths.shape == (2, 3)
    assert out.provenance["pressure_bar"] == 1.0


def test_prepare_refuses_what_it_cannot_do(peptide):
    with pytest.raises(ds.SimulationError, match="one frame at a time"):
        ds.prepare(peptide, frames=[0, 1], solvent="explicit")
    with pytest.raises(ds.SimulationError, match="solvent must be"):
        ds.prepare(peptide, solvent="oil")
    with pytest.raises(ds.SimulationError, match="could not load force field"):
        ds.prepare(peptide, forcefield=("nonexistent.xml",))
    broken = peptide.atom_slice(np.delete(np.arange(peptide.n_atoms),
                                          peptide.topology.select("resid 3 and name CA")))
    with pytest.raises(ds.SimulationError, match="missing heavy atoms"):
        ds.prepare(broken, add_hydrogens=False)


def test_registered_with_dynome():
    assert {"sim.run", "sim.run_many", "sim.adaptive_sampling"} <= set(dn.plugins.available("source"))
    assert dn.plugins.discover() == {}


def test_available_platforms():
    names = ds.available_platforms()
    assert "Reference" in names and names[-1] == "Reference" and len(names) == len(set(names))


def test_prepare_completes_a_chain_without_terminal_oxygen(peptide):
    """Predicted structures have no OXT and no hydrogens; prepare must still parameterise them."""
    heavy = peptide.atom_slice(peptide.topology.select("not element H and not name OXT"))
    assert "OXT" not in [a.name for a in heavy.topology.atoms]
    system, start = ds.prepare(heavy, frames=[0, 1])
    names = [a.name for a in start.topology.atoms]
    assert names.count("OXT") == 1 and start.n_frames == 2
    c, o, oxt = (start.topology.select(f"resid {start.n_residues - 1} and name {n}")[0] for n in ("C", "O", "OXT"))
    d = np.linalg.norm(start.xyz[:, oxt] - start.xyz[:, c], axis=1)
    assert np.allclose(d, 0.125, atol=1e-3)
    assert (np.linalg.norm(start.xyz[:, oxt] - start.xyz[:, o], axis=1) > 0.2).all()
    out = ds.run(system, start, 200, 100, minimize=50, seed=1)
    assert np.isfinite(out.xyz).all()
    with pytest.raises(ds.SimulationError):
        ds.prepare(heavy, complete_termini=False)


def test_run_many_records_the_platform_in_the_store(peptide, tmp_path):
    system, start = ds.prepare(peptide, frames=[0, 1])
    store = ds.run_many(system, start, 200, 100, store=str(tmp_path / "s.dynome"), minimize=20)
    assert store.provenance["platform"] in ds.available_platforms()
    assert store.n_frames == 4 and sorted(set(store.members.tolist())) == [0, 1]
    more = ds.run_many(system, start, 200, 100, store=str(tmp_path / "s.dynome"), minimize=20)
    assert more.n_frames == 8 and sorted(set(more.members.tolist())) == [0, 1, 2, 3]
