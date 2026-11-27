import os

import numpy as np
import pytest

import dynome as dn
import dynome_kinetics as dk

from conftest import DT, FEATURES, make_topology, simulate, truth


# -- features ---------------------------------------------------------------------------------
def test_featurize_splits_by_member(toy):
    ens, _ = toy
    fs = dk.featurize(ens, FEATURES)
    assert fs.n_trajectories == 4 and [len(d) for d in fs.data] == [10000] * 4
    assert fs.labels == ["sin(dihedral 0-1-2-3)", "cos(dihedral 0-1-2-3)"]
    assert fs.dt_ps == pytest.approx(DT) and fs.n_frames == 40000
    np.testing.assert_array_equal(fs.frames[2], np.arange(20000, 30000))
    np.testing.assert_allclose((fs.data[0] ** 2).sum(1), 1.0, atol=1e-5)


def test_feature_kinds():
    here = os.path.dirname(__file__)
    pep = dn.load(os.path.join(here, "..", "..", "..", "tests", "data", "2EQQ.pdb"))
    fs = dk.featurize(pep)                                   # default: backbone torsions
    n_phi, n_psi = len(dn.compute_phi(pep)[0]), len(dn.compute_psi(pep)[0])
    assert fs.data[0].shape == (20, 2 * (n_phi + n_psi)) and fs.labels[0].startswith("sin(phi ")
    both = dk.featurize(pep, ["ca_distances", ("distances", [[0, 10]]), dn.compute_rg])
    n_ca = len(pep.topology.select("name CA"))
    assert both.n_features == sum(n_ca - k for k in range(3, n_ca)) + 1 + 1
    assert both.labels[-1] == "compute_rg[0]"
    assert dk.featurize(pep, "contacts").n_features == len(dn.compute_contacts(pep)[1])


def test_features_ignore_rigid_motion(toy):
    ens, states = toy
    phi = dn.compute_dihedrals(ens, [[0, 1, 2, 3]])[:, 0]
    well = np.argmin(np.abs(np.angle(np.exp(1j * (phi[:, None] - np.deg2rad([-60, 60, 180]))))), axis=1)
    assert (well == states).mean() > 0.99


# -- the model against known answers ----------------------------------------------------------
def test_timescales_match_ground_truth(model):
    _, want = truth()
    got = model.timescales(2)
    np.testing.assert_allclose(got, want, rtol=0.2)
    assert model.lag_time_ps == 10.0 and model.dt_ps == DT
    assert model.active_fraction == 1.0 and model.n_states == 30


def test_metastable_populations_match_ground_truth(model):
    pi, _ = truth()
    pops = model.metastable(3)["populations"]
    np.testing.assert_allclose(np.sort(pops), np.sort(pi), atol=0.03)
    coarse = model.metastable(3)["transition_matrix"]
    np.testing.assert_allclose(coarse.sum(1), 1.0, atol=1e-8)


def test_transition_matrix_is_stochastic_and_reversible(model):
    T, pi = model.transition_matrix, model.stationary_distribution
    np.testing.assert_allclose(T.sum(1), 1.0, atol=1e-10)
    np.testing.assert_allclose(pi @ T, pi, atol=1e-8)
    flux = pi[:, None] * T
    np.testing.assert_allclose(flux, flux.T, atol=1e-8)


def test_implied_timescales_level_off(model):
    _, want = truth()
    its = model.implied_timescales([2, 5, 10], k=2)
    assert its.shape == (3, 2)
    np.testing.assert_allclose(its, np.tile(want, (3, 1)), rtol=0.25)


def test_ck_test_passes_for_markovian_data(model):
    ck = model.ck_test(n_sets=3, multiples=(1, 2, 4))
    assert ck["max_error"] < 0.05
    np.testing.assert_allclose(ck["lags_ps"], [0, 10, 20, 40])


def test_frame_weights_correct_a_biased_start():
    # Short trajectories all started in the least populated well: raw counts are biased
    # toward it, equilibrium weights must undo that.
    pi, _ = truth()
    ens, states = simulate(n_traj=150, n_frames=120, seed=5, start=2)
    m = dk.build_msm(ens, lag=3, features=FEATURES, n_clusters=20)
    w = m.frame_weights()
    assert w.shape == (ens.n_frames,) and w.sum() == pytest.approx(1.0) and w.min() >= 0
    raw = np.bincount(states, minlength=3) / len(states)
    weighted = np.bincount(states, weights=w, minlength=3)
    assert abs(raw[2] - pi[2]) > 0.05                      # the bias is real
    assert np.abs(weighted - pi).max() < 0.06
    assert np.abs(weighted - pi).max() < np.abs(raw - pi).max() / 2
    out = m.reweight(ens)
    assert out is ens and out.effective_sample_size < ens.n_frames
    np.testing.assert_allclose(ens.weights, w)


def test_members_keep_trajectories_apart():
    # Wells 0, 2, 0 in three separate runs. Treated as one trajectory, the joins look like
    # transitions; treated as three, the wells are disconnected.
    rng = np.random.default_rng(1)

    def frames(state, n):
        phi = np.deg2rad([-60.0, 60.0, 180.0])[state] + rng.normal(0, 0.1, n)
        x = np.zeros((n, 4, 3))
        x[:, 0], x[:, 2] = [-0.05, 0.14, 0.0], [0.15, 0.0, 0.0]
        x[:, 3] = np.stack([np.full(n, 0.2), 0.14 * np.cos(phi), 0.14 * np.sin(phi)], axis=1)
        return x
    xyz = np.concatenate([frames(0, 300), frames(2, 300), frames(0, 300)])
    time = np.tile(np.arange(300) * DT, 3)
    apart = dn.Ensemble(xyz, make_topology(), time=time, members=np.repeat([0, 1, 2], 300))
    m = dk.build_msm(apart, lag=1, features=FEATURES, n_clusters=2)
    assert m.n_states == 1 and m.active_fraction == pytest.approx(2 / 3)
    w = m.frame_weights()
    assert w[300:600].sum() == 0 and w.sum() == pytest.approx(1.0)
    assert "none" in repr(m) and "single state" in m.summary() and len(m.timescales()) == 0
    glued = dn.Ensemble(xyz, make_topology(), time=np.arange(900) * DT)
    assert dk.build_msm(glued, lag=1, features=FEATURES, n_clusters=2).n_states == 2


def test_stored_ensemble_gives_the_same_model(toy, model, tmp_path):
    ens, _ = toy
    dn.save(ens, tmp_path / "toy.dynome", chunk_frames=3000)
    lazy = dn.open_store(tmp_path / "toy.dynome")
    again = dk.build_msm(lazy, lag=5, features=FEATURES, n_clusters=30)
    np.testing.assert_allclose(again.transition_matrix, model.transition_matrix, atol=1e-10)
    with pytest.raises(dk.KineticsError, match="frame_weights"):
        again.reweight(lazy)


def test_transform_and_assign_new_data(model):
    new, _ = simulate(n_traj=2, n_frames=500, seed=9)
    proj, labels = model.transform(new), model.assign(new)
    assert [p.shape[0] for p in proj] == [500, 500] and proj[0].shape[1] == model.tica.output_dimension
    assert all(l.min() >= 0 and l.max() < model.n_clusters for l in labels)
    other = dn.Ensemble(new.xyz[:, :3], dn.Topology(["C"] * 3, ["C"] * 3, [0] * 3, ["X"], [1], [0]),
                        time=new.time, members=new.members)
    with pytest.raises((dk.KineticsError, IndexError)):
        model.transform(other)


def test_same_seed_same_model(toy, model):
    again = dk.build_msm(toy[0], lag=5, features=FEATURES, n_clusters=30)
    np.testing.assert_array_equal(again.dtrajs[0], model.dtrajs[0])
    assert "Markov state model at lag 5 frames (10 ps)" in model.summary()
    assert "30 states" in repr(model)


# -- refusing data that cannot support kinetics ------------------------------------------------
def test_no_time_axis_is_refused(toy):
    ens, _ = toy
    samples = dn.Ensemble(ens.xyz[:100], ens.topology, provenance={"source": "emulator"})
    with pytest.raises(dk.KineticsError, match="no time axis"):
        dk.build_msm(samples, lag=1, features=FEATURES)


def test_bad_time_axes_are_refused(toy):
    ens, _ = toy
    uneven = dn.Ensemble(ens.xyz[:5], ens.topology, time=[0, 2, 4, 9, 11])
    with pytest.raises(dk.KineticsError, match="uneven"):
        dk.featurize(uneven, FEATURES)
    mixed = dn.Ensemble(ens.xyz[:6], ens.topology, time=[0, 2, 4, 0, 5, 10], members=[0, 0, 0, 1, 1, 1])
    with pytest.raises(dk.KineticsError, match="different frame spacings"):
        dk.featurize(mixed, FEATURES)
    backwards = dn.Ensemble(ens.xyz[:3], ens.topology, time=[4, 2, 0])
    with pytest.raises(dk.KineticsError, match="does not increase"):
        dk.featurize(backwards, FEATURES)
    singles = dn.Ensemble(ens.xyz[:3], ens.topology, time=[0, 0, 0], members=[0, 1, 2])
    with pytest.raises(dk.KineticsError, match="single frame"):
        dk.featurize(singles, FEATURES)


def test_bad_lags_and_settings_are_refused(toy):
    ens, _ = toy
    short = ens[:50]
    with pytest.raises(dk.KineticsError, match="not shorter than the longest trajectory"):
        dk.build_msm(short, lag=50, features=FEATURES)
    for lag in (0, -3, 2.5):
        with pytest.raises(dk.KineticsError, match="positive whole number"):
            dk.build_msm(short, lag=lag, features=FEATURES)
    with pytest.raises(dk.KineticsError, match="distinct frames"):
        dk.build_msm(short, lag=1, features=FEATURES, n_clusters=500)
    with pytest.raises(dk.KineticsError, match="unknown feature"):
        dk.featurize(short, "magic")
    with pytest.raises(dk.KineticsError, match="no backbone torsions"):
        dk.featurize(short)
    with pytest.raises(dk.KineticsError, match="NaN"):
        dk.featurize(short, lambda e: np.full((e.n_frames, 1), np.nan))
    with pytest.raises(dk.KineticsError, match="n_frames"):
        dk.featurize(short, lambda e: np.zeros((3, 1)))


def test_short_members_are_skipped_not_fatal(toy):
    ens, _ = toy
    members = np.zeros(2003, dtype=int)
    members[2000:] = 1                                   # a 3-frame stub after a long run
    e = dn.Ensemble(ens.xyz[:2003], ens.topology,
                    time=np.r_[np.arange(2000), np.arange(3)] * DT, members=members)
    m = dk.build_msm(e, lag=5, features=FEATURES, n_clusters=10)
    assert m.frame_weights().shape == (2003,)


def test_registered_with_dynome():
    assert {"kinetics.build_msm", "kinetics.featurize"} <= set(dn.plugins.available("analysis"))
    assert dn.plugins.get("analysis", "kinetics.build_msm") is dk.build_msm
    assert dn.plugins.discover() == {}
