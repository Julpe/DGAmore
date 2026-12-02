# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
"""Tests for DGAmore.autodetect_memory_settings (node-total budget wiring; the switches are autodetect-internal)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import dgamore.config as config
import dgamore.DGAmore as dgamore_main
from dgamore.memory_estimator import (
    MAX_CHUNK_BUDGET_BYTES,
    RANK_BASELINE_BYTES,
    SLICE_CHUNK_BYTES,
    BranchPeak,
    ChunkBudgets,
    column_sde_schedule,
    estimate_peaks,
    rank_tasks,
)
from tests.conftest import create_comm_mock

# the q-grid / box parameters the fake_system fixture installs, so tests can reproduce the driver's estimate
# niv_cut == min(niw_core + niv_full + 10, niv_dmft) == min(32, 50) == 32 with the fixture's niv_dmft below.
FIXTURE_PARAMS = dict(
    n_bands=1, nk_tot=256, nk_irr=40, niw_core=10, niv_core=10, niv_full=12, niv_cut=32, niv_dmft=50, niv_pp=5
)


@pytest.fixture
def fake_system(monkeypatch):
    """Sets up a minimal single-band config and a controllable psutil/MPI environment."""
    config.sys.n_bands = FIXTURE_PARAMS["n_bands"]
    config.box.niw_core = FIXTURE_PARAMS["niw_core"]
    config.box.niv_core = FIXTURE_PARAMS["niv_core"]
    config.box.niv_full = FIXTURE_PARAMS["niv_full"]
    config.box.niv_dmft = 50  # so niv_cut = min(niw_core + niv_full + 10, niv_dmft) = min(32, 50) = 32
    config.eliashberg.perform_eliashberg = False
    config.lattice.k_grid = SimpleNamespace(
        nk_tot=FIXTURE_PARAMS["nk_tot"],
        nk_irr=FIXTURE_PARAMS["nk_irr"],
        _auto_group=None,
        auto_point_group=lambda: None,
    )
    config.logger = MagicMock()

    monkeypatch.setattr(dgamore_main.MPI, "Get_processor_name", lambda: "node0", raising=False)

    def _set_available(num_bytes):
        monkeypatch.setattr(
            dgamore_main.psutil, "virtual_memory", lambda: SimpleNamespace(available=num_bytes), raising=False
        )

    return _set_available


def _mock_comm(size=1, allgather=None):
    """Single-process MagicMock comm with a working scalar allgather and the given size."""
    comm = create_comm_mock()
    comm.size = size
    comm.Get_size.return_value = size
    if allgather is not None:
        comm.allgather.side_effect = allgather
    return comm


def _node_total(branch, which, r, with_eliashberg=False):
    """Reproduces the driver's node total incl. the shared-giwk credit on rank 0's r-rank node of equal task counts."""
    peaks = estimate_peaks(**FIXTURE_PARAMS, n_ranks=r, with_eliashberg=with_eliashberg)
    bp = peaks[branch]
    distributed = bp.off_distributed if which == "off" else bp.on_distributed
    single = bp.off_single if which == "off" else bp.on_single
    total = r * (bp.baseline + distributed) + single
    total -= (r - 1) * bp.giwk_shareable
    return total


def _all_node_totals(which, r, with_eliashberg):
    peaks = estimate_peaks(**FIXTURE_PARAMS, n_ranks=r, with_eliashberg=with_eliashberg)
    return [_node_total(k, which, r, with_eliashberg) for k in peaks]


def _mock_branch(
    baseline=0.0,
    giwk_shareable=0.0,
    off_distributed=0.0,
    off_single=0.0,
    on_distributed=0.0,
    on_single=0.0,
    remote_single=None,
):
    return BranchPeak(baseline, giwk_shareable, off_distributed, off_single, on_distributed, on_single, remote_single)


def test_large_memory_passes_verification(fake_system):
    """A large memory budget on a tiny problem passes every verification; the chunked builds get whole blocks."""
    fake_system(64 * 1024**3)
    whole, floor = MAX_CHUNK_BUDGET_BYTES, SLICE_CHUNK_BYTES
    assert dgamore_main.autodetect_memory_settings(_mock_comm()) == ChunkBudgets(whole, floor, sde_node=False)  # no fq


def _linear_chunk_branches(**kw):
    """Synthetic chunked branches whose per-rank transient is three times their chunk budget."""
    budgets = kw["chunk_budgets"]
    return {key: _mock_branch(off_distributed=3 * getattr(budgets, key)) for key in ("sde", "fq")}


def test_chunk_budgets_are_the_largest_that_keep_each_branch_inside_its_line(fake_system, monkeypatch):
    """Both chunked builds fill the line of the available memory (their results do not depend on the chunking)."""
    avail = 3 * 1024**3
    fake_system(avail)
    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", _linear_chunk_branches)
    budgets = dgamore_main.autodetect_memory_settings(_mock_comm())
    line = avail * dgamore_main.NODE_MEMORY_FRACTION
    assert line / 3 - 2**20 <= budgets.fq <= line / 3
    assert line / 3 - 2**20 <= budgets.sde <= line / 3


@pytest.mark.parametrize("more_ranks_than_tasks", [False, True])
def test_a_nodes_ranks_share_the_sde_column_work_only_where_a_rank_would_have_no_task(
    fake_system, more_ranks_than_tasks
):
    """Each rank contracts its own column tasks unless some rank would have none; then the node's ranks share them."""
    fake_system(64 * 1024**3)
    tasks = int(column_sde_schedule(FIXTURE_PARAMS["niw_core"], FIXTURE_PARAMS["niv_core"], 1)[1][-1])
    size = tasks + 1 if more_ranks_than_tasks else tasks
    comm = _mock_comm(size, allgather=lambda obj: [obj] * size)
    assert dgamore_main.autodetect_memory_settings(comm).sde_node == more_ranks_than_tasks


def test_a_nodes_ranks_share_the_sde_column_work_where_each_rank_alone_does_not_fit(fake_system, monkeypatch):
    """Where every rank's own column work overflows the node even at one task per round, the node's ranks share it."""
    fake_system(1024**3)

    def branches(**kw):
        return {"sde": _mock_branch(off_distributed=1024 if kw["chunk_budgets"].sde_node else 2 * 1024**3)}

    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", branches)
    assert dgamore_main.autodetect_memory_settings(_mock_comm()).sde_node


def test_chunk_budgets_take_the_minimum_over_the_nodes(fake_system, monkeypatch):
    """With nodes of different memory the tightest node's headroom sizes every chunk budget."""
    fake_system(1)
    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", _linear_chunk_branches)
    big, small = 8 * 1024**3, 2 * 1024**3
    two_nodes = lambda obj: [(0, "node0", big), (1, "node1", small)]
    budgets = dgamore_main.autodetect_memory_settings(_mock_comm(size=2, allgather=two_nodes))
    tight = small * dgamore_main.NODE_MEMORY_FRACTION / 3
    assert tight - 2**20 <= budgets.sde <= tight


def test_chunk_budgets_floor_when_only_the_floor_fits(fake_system, monkeypatch):
    """A budget line just above the residents plus the floored transient yields the floor and still passes."""
    resident = 1024**3

    def heavy(**kw):
        return {"fq": _mock_branch(baseline=resident, off_distributed=3 * kw["chunk_budgets"].fq)}

    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", heavy)
    fake_system(int((resident + 3 * SLICE_CHUNK_BYTES + 2**20) / dgamore_main.NODE_MEMORY_FRACTION))
    budget = dgamore_main.autodetect_memory_settings(_mock_comm()).fq
    assert SLICE_CHUNK_BYTES <= budget < SLICE_CHUNK_BYTES + 2**20
    fake_system(int((resident + 3 * SLICE_CHUNK_BYTES - 2**20) / dgamore_main.NODE_MEMORY_FRACTION))
    with pytest.raises(MemoryError, match="Pairing-vertex construction"):
        dgamore_main.autodetect_memory_settings(_mock_comm())


def test_auxiliary_susceptibility_takes_no_budget_but_is_still_verified(fake_system, monkeypatch):
    """The per-slice aux-chi sum gets no chunk budget, yet its fixed footprint must fit or the run stops upfront."""
    resident = 1024**3
    monkeypatch.setattr(
        dgamore_main.memory_estimator, "estimate_peaks", lambda **kw: {"chiq_aux": _mock_branch(baseline=resident)}
    )
    fake_system(int(2 * resident / dgamore_main.NODE_MEMORY_FRACTION))
    assert dgamore_main.autodetect_memory_settings(_mock_comm()) == ChunkBudgets(sde_node=False)
    fake_system(int(resident / 2 / dgamore_main.NODE_MEMORY_FRACTION))
    with pytest.raises(MemoryError, match="Auxiliary susceptibility"):
        dgamore_main.autodetect_memory_settings(_mock_comm())


def test_heaviest_branch_overflow_raises_while_lighter_branches_fit(fake_system):
    """A budget between the second-heaviest and the heaviest branch's node total raises on the heaviest branch."""
    totals = sorted(_node_total(k, "off", r=1) for k in ("chi0q", "chiq_aux", "sde", "sigma_loop", "local"))
    assert totals[-2] < totals[-1]  # sanity: a budget strictly between the two exists
    fake_system(int(0.5 * (totals[-2] + totals[-1]) / dgamore_main.NODE_MEMORY_FRACTION))
    with pytest.raises(MemoryError):
        dgamore_main.autodetect_memory_settings(_mock_comm())


def test_more_ranks_per_node_raise_the_distributed_node_total(fake_system, monkeypatch):
    """A distributed branch's node total scales with ranks-per-node, overflowing only at 2 co-located ranks."""
    # the energy step's analytic tail (EPOT_NIV_ASYMPT frequencies) outgrows this small box's other branches; shrink
    # it so the branch under test stays the largest
    monkeypatch.setattr(dgamore_main.memory_estimator, "EPOT_NIV_ASYMPT", 1)
    one = _node_total("chiq_aux", "off", r=1)
    two = _node_total("chiq_aux", "off", r=2)
    assert two > one  # distributed block counted r times (minus the one-copy giwk credit)
    budget = max(0.5 * (one + two), 1.01 * _node_total("local", "off", r=1))  # fits at 1 rank, overflows at 2
    avail = int(budget / dgamore_main.NODE_MEMORY_FRACTION)

    fake_system(avail)
    dgamore_main.autodetect_memory_settings(_mock_comm(size=1))

    fake_system(avail)
    with pytest.raises(MemoryError):
        dgamore_main.autodetect_memory_settings(_mock_comm(size=2, allgather=lambda obj: [obj, obj]))


def test_overflow_raises(fake_system):
    """A budget too small for even the lean path raises MemoryError."""
    fake_system(1024)  # 1 KiB free -> even the lean path cannot fit on the node
    with pytest.raises(MemoryError):
        dgamore_main.autodetect_memory_settings(_mock_comm())


def test_eliashberg_branches_verified_when_enabled(fake_system):
    """With Eliashberg enabled and ample memory, the verify-only branch checks pass without raising."""
    config.eliashberg.perform_eliashberg = True
    fake_system(64 * 1024**3)
    dgamore_main.autodetect_memory_settings(_mock_comm())


def test_autodetect_forwards_eliashberg_flags(fake_system, monkeypatch):
    """The driver forwards save_pairing_vertex and n_eig into estimate_peaks."""
    config.eliashberg.perform_eliashberg = True
    monkeypatch.setattr(config.eliashberg, "save_pairing_vertex", True, raising=False)
    monkeypatch.setattr(config.eliashberg, "n_eig", 3, raising=False)
    fake_system(64 * 1024**3)

    captured = {}
    real = dgamore_main.memory_estimator.estimate_peaks

    def spy(**kwargs):
        captured.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", spy)
    dgamore_main.autodetect_memory_settings(_mock_comm())
    assert captured["save_pairing_vertex"] is True
    assert captured["n_eig"] == 3


def test_autodetect_forwards_the_dmft_spectrum_and_warm_start_flags(fake_system, monkeypatch):
    """The driver models the DMFT lattice Green's function under do_spectrum_dmft and a warm start whenever the run
    may start from a previous one (previous_sc_path set)."""
    fake_system(64 * 1024**3)
    captured = []
    real = dgamore_main.memory_estimator.estimate_peaks

    def spy(**kwargs):
        captured.append((kwargs["do_spectrum_dmft"], kwargs["warm_start"]))
        return real(**kwargs)

    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", spy)
    for spectrum, path in ((False, ""), (True, "/a/previous/run"), (False, "/a/previous/run")):
        monkeypatch.setattr(config.ana_cont, "do_spectrum_dmft", spectrum, raising=False)
        monkeypatch.setattr(config.self_consistency, "previous_sc_path", path, raising=False)
        captured.clear()
        dgamore_main.autodetect_memory_settings(_mock_comm())
        assert set(captured) == {(spectrum, bool(path))}


@pytest.mark.parametrize(
    "key, label",
    [("energies", "occupation and energy step"), ("occupation", "occupation at the start of the non-local routine")],
)
def test_occupation_and_energy_branches_stop_an_oversized_run_by_name(fake_system, monkeypatch, key, label):
    """Both verify-only branches of the occupation and energy steps refuse a run they do not fit, naming the step."""
    resident = 1024**3
    monkeypatch.setattr(
        dgamore_main.memory_estimator, "estimate_peaks", lambda **kw: {key: _mock_branch(resident, 0.0, resident)}
    )
    fake_system(int(1.5 * resident / dgamore_main.NODE_MEMORY_FRACTION))
    with pytest.raises(MemoryError, match=label):
        dgamore_main.autodetect_memory_settings(_mock_comm())


def test_autodetect_forwards_the_mixing_pairs_the_loop_reaches(fake_system, monkeypatch):
    """The driver models min(history + 1, max_iter) mixing pairs for Pulay or Anderson and none for linear mixing."""
    fake_system(64 * 1024**3)
    captured = []
    real = dgamore_main.memory_estimator.estimate_peaks

    def spy(**kwargs):
        captured.append(kwargs["mixing_pairs"])
        return real(**kwargs)

    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", spy)
    config.self_consistency.mixing_history_length = 3
    for strategy, max_iter, pairs in (("anderson", 50, 4), ("Pulay", 2, 2), ("linear", 50, 0)):
        config.self_consistency.mixing_strategy, config.self_consistency.max_iter = strategy, max_iter
        captured.clear()
        dgamore_main.autodetect_memory_settings(_mock_comm())
        assert set(captured) == {pairs}


def test_autodetect_forwards_the_interpolation_target_box_only_when_interpolating(fake_system, monkeypatch):
    """The driver models the final re-gridding at niv_target when the run interpolates and not at all otherwise."""
    fake_system(64 * 1024**3)
    captured = []
    real = dgamore_main.memory_estimator.estimate_peaks

    def spy(**kwargs):
        captured.append(kwargs["niv_interp"])
        return real(**kwargs)

    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", spy)
    config.self_energy_interpolation.niv_target = 17
    for interpolate, niv_interp in ((True, 17), (False, 0)):
        config.self_energy_interpolation.do_interpolation = interpolate
        captured.clear()
        dgamore_main.autodetect_memory_settings(_mock_comm())
        assert set(captured) == {niv_interp}


def test_shared_giwk_credits_the_bubble_branch_node_total(fake_system, monkeypatch):
    """The always-on node-shared giwk window credits the deduplicated giwk to the chi0q node total."""
    fake_system(1)
    r = 4
    giwk_half = 1024.0**2
    baseline = 2.0 * giwk_half
    big = 50.0 * baseline
    tiny = _mock_branch(baseline=baseline, giwk_shareable=giwk_half)
    peaks = {
        "chi0q": _mock_branch(baseline=baseline, giwk_shareable=giwk_half, off_single=big),
        "chiq_aux": tiny,
        "sde": tiny,
    }
    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", lambda **kw: peaks)

    uncredited = r * baseline + big  # r*(baseline+off_distributed) + off_single, off_distributed == 0
    budget = uncredited - 0.5 * (r - 1) * giwk_half
    ranks = lambda obj: [obj] * r

    monkeypatch.setattr(
        dgamore_main.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=int(budget / dgamore_main.NODE_MEMORY_FRACTION)),
    )
    # the verify-only bubble raises without the credit at this budget, so completing is the assertion
    dgamore_main.autodetect_memory_settings(_mock_comm(size=r, allgather=ranks))


def test_shared_giwk_credits_a_non_bubble_sde_branch(fake_system, monkeypatch):
    """The giwk credit applies to every SDE-section branch, so the heavy chiq_aux fast path fits with sharing."""
    fake_system(1)
    r = 4
    giwk_half = 1024.0**2
    baseline = 2.0 * giwk_half
    big = 50.0 * baseline
    tiny = _mock_branch(baseline=baseline, giwk_shareable=giwk_half)
    peaks = {
        "chi0q": tiny,
        "chiq_aux": _mock_branch(baseline=baseline, giwk_shareable=giwk_half, off_distributed=big),
        "sde": tiny,
    }
    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", lambda **kw: peaks)

    uncredited = r * (baseline + big)  # off_single == 0
    budget = uncredited - 0.5 * (r - 1) * giwk_half
    ranks = lambda obj: [obj] * r

    monkeypatch.setattr(
        dgamore_main.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=int(budget / dgamore_main.NODE_MEMORY_FRACTION)),
    )
    # the verify-only branch raises without the credit at this budget, so completing is the assertion
    dgamore_main.autodetect_memory_settings(_mock_comm(size=r, allgather=ranks))


def test_eliashberg_branch_baseline_gets_no_giwk_credit(fake_system, monkeypatch):
    """A branch with giwk_shareable == 0 (private per-rank giwk_dga) gets no credit, so its estimate is not lowered."""
    fake_system(1)
    r = 4
    baseline = 2.0 * 1024.0**2
    peaks = {
        "chi0q": _mock_branch(baseline=baseline, giwk_shareable=baseline / 2, off_single=baseline),
        "fq": _mock_branch(baseline=baseline, off_distributed=baseline),
    }
    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", lambda **kw: peaks)

    budget = 4.5 * baseline  # credited chi0q fast 3.5 b fits; the uncredited fq verify (8 b) must fail
    monkeypatch.setattr(
        dgamore_main.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=int(budget / dgamore_main.NODE_MEMORY_FRACTION)),
    )
    with pytest.raises(MemoryError):
        dgamore_main.autodetect_memory_settings(_mock_comm(size=r, allgather=lambda obj: [obj] * r))


def test_non_solver_on_slots_are_ignored_by_verification(fake_system, monkeypatch):
    """Only the Eliashberg solver consults its on slots; an oversized on slot elsewhere must not raise."""
    fake_system(1)
    small, big = 1024.0**2, 100 * 1024.0**2
    peaks = {"chiq_aux": _mock_branch(baseline=small, off_distributed=small, on_distributed=big)}
    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", lambda **kw: peaks)
    monkeypatch.setattr(dgamore_main.psutil, "virtual_memory", lambda: SimpleNamespace(available=int(10 * small)))
    dgamore_main.autodetect_memory_settings(_mock_comm())


def test_flagless_sde_step_is_verified_and_raises_on_overflow(fake_system, monkeypatch):
    """The switch-less SDE FFT contraction is budget-checked: silent when it fits, raises the step on overflow."""
    fake_system(1)
    small, big = 1024.0**2, 100 * 1024.0**2
    peaks = {"sde": _mock_branch(baseline=small, off_distributed=big, on_distributed=big)}
    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", lambda **kw: peaks)

    monkeypatch.setattr(dgamore_main.psutil, "virtual_memory", lambda: SimpleNamespace(available=int(10 * big)))
    dgamore_main.autodetect_memory_settings(_mock_comm())  # fits -> no raise, no flag to set

    monkeypatch.setattr(dgamore_main.psutil, "virtual_memory", lambda: SimpleNamespace(available=int(10 * small)))
    with pytest.raises(MemoryError, match="Schwinger-Dyson"):
        dgamore_main.autodetect_memory_settings(_mock_comm())


def test_self_consistency_sigma_step_is_verified_and_raises_on_overflow(fake_system, monkeypatch):
    """The loop's replicated self-energy step is budget-checked: silent when it fits, names the step on overflow."""
    fake_system(1)
    small, big = 1024.0**2, 100 * 1024.0**2
    peaks = {"sigma_loop": _mock_branch(off_distributed=big, off_single=small, on_distributed=big, on_single=small)}
    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", lambda **kw: peaks)

    monkeypatch.setattr(dgamore_main.psutil, "virtual_memory", lambda: SimpleNamespace(available=int(10 * big)))
    dgamore_main.autodetect_memory_settings(_mock_comm())

    monkeypatch.setattr(dgamore_main.psutil, "virtual_memory", lambda: SimpleNamespace(available=int(10 * small)))
    with pytest.raises(MemoryError, match="self-consistency"):
        dgamore_main.autodetect_memory_settings(_mock_comm())


def test_lanczos_multi_rank_gate_uses_the_team_formula_per_node(fake_system, monkeypatch):
    """On a multi-rank job the gate is the team solve's node formula and raises only when the node-distributed
    solve's node formula fails too."""
    fake_system(1)
    single = 10 * 1024.0**2
    budget = 1.5 * single  # holds one rank's team need per node, not two
    monkeypatch.setattr(dgamore_main.memory_estimator, "RANK_BASELINE_BYTES", 0)
    monkeypatch.setattr(dgamore_main.memory_estimator, "lanczos_team_bytes", lambda *args: args[7] * single)
    monkeypatch.setattr(dgamore_main.eliashberg_solver, "wedge_window_points", lambda grid: grid.nk_tot)
    monkeypatch.setattr(
        dgamore_main.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=int(budget / dgamore_main.NODE_MEMORY_FRACTION)),
    )
    peaks = {"lanczos": _mock_branch(off_single=single)}
    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", lambda **kw: peaks)

    monkeypatch.setattr(dgamore_main.memory_estimator, "lanczos_distributed_bytes", lambda *args: 2 * single)
    with pytest.raises(MemoryError):
        dgamore_main.autodetect_memory_settings(_mock_comm(size=2, allgather=lambda obj: [obj, obj]))

    monkeypatch.setattr(dgamore_main.memory_estimator, "lanczos_distributed_bytes", lambda *args: 0.1 * single)
    dgamore_main.autodetect_memory_settings(_mock_comm(size=2, allgather=lambda obj: [obj, obj]))

    two_nodes = lambda obj: [(0, "node0", obj[2]), (1, "node1", obj[2])]
    monkeypatch.setattr(dgamore_main.memory_estimator, "lanczos_distributed_bytes", lambda *args: 2 * single)
    dgamore_main.autodetect_memory_settings(_mock_comm(size=2, allgather=two_nodes))


def test_dgamore_excludes_osc_ucx_before_mpi_init():
    """DGAmore sets OMPI_MCA_osc to '^ucx' before importing mpi4py, muting the benign osc/ucx window warning."""
    src = open(dgamore_main.__file__, encoding="utf-8").read()
    assert 'os.environ.setdefault("OMPI_MCA_osc", "^ucx")' in src
    assert src.index('os.environ.setdefault("OMPI_MCA_osc", "^ucx")') < src.index("from mpi4py import MPI")


def test_local_step_overflow_raises_before_the_flag_loop(fake_system, monkeypatch):
    """A budget below the flag-less local single peak raises MemoryError naming the local Schwinger-Dyson step."""
    # the energy tail and the SDE unfold batch outgrow this small box's branches; shrink both
    monkeypatch.setattr(dgamore_main.memory_estimator, "EPOT_NIV_ASYMPT", 1)
    monkeypatch.setattr(dgamore_main.memory_estimator, "SDE_UNFOLD_BATCH_BYTES", 1)
    monkeypatch.setattr(config.box, "niv_core", 40)
    monkeypatch.setattr(config.box, "niv_full", 100)
    params = {**FIXTURE_PARAMS, "niv_core": 40, "niv_full": 100, "niv_cut": 50}  # niv_cut = min(10 + 100 + 10, 50)
    peaks = estimate_peaks(**params, n_ranks=1, with_eliashberg=False, chunk_budgets=ChunkBudgets(0, 0))
    # array totals at the chunk floors without the per-rank footprint every branch carries alike
    totals = {k: bp.baseline - RANK_BASELINE_BYTES + bp.off_distributed + bp.off_single for k, bp in peaks.items()}
    local = totals.pop("local")
    assert max(totals.values()) < 0.9 * local
    fake_system(int((RANK_BASELINE_BYTES + 0.95 * local) / dgamore_main.NODE_MEMORY_FRACTION))
    with pytest.raises(MemoryError, match="local Schwinger-Dyson"):
        dgamore_main.autodetect_memory_settings(_mock_comm())


def test_a_node_without_rank_0_holds_only_the_remote_share_of_a_single_rank_peak(fake_system, monkeypatch):
    """Rank 0's single-rank peak counts on its own node only; a branch without a remote share counts it everywhere."""
    fake_system(1)
    small, big = 1024.0**2, 100 * 1024.0**2
    two_nodes = lambda obj: [(0, "node0", int(10 * big)), (1, "node1", int(10 * small))]
    branch = dict(baseline=small, off_single=big, on_single=big)
    rank_zero_only = {"chiq_aux": _mock_branch(**branch, remote_single=0.0)}
    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", lambda **kw: rank_zero_only)
    dgamore_main.autodetect_memory_settings(_mock_comm(size=2, allgather=two_nodes))
    rank_zero_tight = lambda obj: [(0, "node0", int(10 * small)), (1, "node1", int(10 * big))]
    with pytest.raises(MemoryError, match="Auxiliary susceptibility"):
        dgamore_main.autodetect_memory_settings(_mock_comm(size=2, allgather=rank_zero_tight))
    anywhere = {"chiq_aux": _mock_branch(**branch)}
    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", lambda **kw: anywhere)
    with pytest.raises(MemoryError, match="Auxiliary susceptibility"):
        dgamore_main.autodetect_memory_settings(_mock_comm(size=2, allgather=two_nodes))


def test_each_node_sums_its_own_ranks_momentum_counts_and_every_rank_gets_the_same_budgets(fake_system, monkeypatch):
    """Cyclic nodes sum their ranks' spread counts (1, 2, 1, 2), rank 0's single on its node, on every rank."""
    fake_system(1)
    config.lattice.k_grid = SimpleNamespace(nk_tot=8, nk_irr=6, _auto_group=None, auto_point_group=lambda: None)
    unit, line = 1024.0**3, 6 * 1024.0**3

    def counted(**kw):
        count = rank_tasks(6, 4, kw["rank"], spread=True) if kw["rank"] is not None else 2
        distributed = count * unit + 3 * kw["chunk_budgets"].sde
        return {"sde": _mock_branch(off_distributed=distributed, off_single=unit, on_single=unit, remote_single=0.0)}

    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", counted)
    avail0, avail1 = int(line / dgamore_main.NODE_MEMORY_FRACTION), int(
        (line + 2 * unit) / dgamore_main.NODE_MEMORY_FRACTION
    )
    cyclic = lambda obj: [(0, "node0", avail0), (1, "node1", avail1), (0, "node0", avail0), (1, "node1", avail1)]
    budgets = []
    for rank in range(4):
        comm = _mock_comm(size=4, allgather=cyclic)
        comm.rank = comm.Get_rank.return_value = rank
        budgets.append(dgamore_main.autodetect_memory_settings(comm))
    assert all(b == budgets[0] for b in budgets)
    expected = (line - 3 * unit) / 6  # node 0 binds: counts 1 and 1, rank 0's single unit and six budgets
    assert expected - 2**20 <= budgets[0].sde <= expected


def test_ranks_of_equal_momentum_counts_without_column_tasks_get_an_estimate_of_their_own(fake_system, monkeypatch):
    """A rank without self-energy column tasks is estimated apart from ranks with tasks and equal momentum counts."""
    fake_system(1)
    config.lattice.k_grid = SimpleNamespace(nk_tot=16, nk_irr=8, _auto_group=None, auto_point_group=lambda: None)
    config.box.niw_core, config.box.niv_core = 0, 1  # one column task, the last rank's
    ranks = []

    def estimate(**kw):
        ranks.append(kw["rank"])
        return {"sde": _mock_branch(remote_single=0.0)}

    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", estimate)
    dgamore_main.autodetect_memory_settings(_mock_comm(size=4, allgather=lambda obj: [(0, "node0", 2**34)] * 4))
    assert set(ranks) == {0, 3}


def test_nodes_are_the_shared_memory_groups_not_the_hostnames(fake_system, monkeypatch):
    """Two shared-memory groups reporting one hostname stay two nodes; one group of both ranks is one node."""
    fake_system(1)
    unit = 1024.0**3
    bubble = {"chi0q": _mock_branch(off_distributed=unit, remote_single=0.0)}
    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", lambda **kw: bubble)
    avail = int(1.5 * unit / dgamore_main.NODE_MEMORY_FRACTION)  # one rank's bubble fits a node, two do not
    two_groups = lambda obj: [(0, "node0", avail), (1, "node0", avail)]
    dgamore_main.autodetect_memory_settings(_mock_comm(size=2, allgather=two_groups))
    assert "2 node(s): node0 with 1 rank(s)" in config.logger.info.call_args_list[0].args[0]
    with pytest.raises(MemoryError, match="Bare bubble needs 2.000 GB"):
        dgamore_main.autodetect_memory_settings(_mock_comm(size=2, allgather=lambda obj: [(0, "node0", avail)] * 2))


def test_an_exact_jacobian_that_fits_no_node_is_disabled_and_the_rest_checked_without_it(fake_system, monkeypatch):
    """The disabled exact Jacobian's widened residents never reach the re-check of the other branches."""
    fake_system(1)
    config.stabilization.use_jacobian_stabilization = True
    config.stabilization.use_exact_jacobian = True
    small, big = 1024.0**2, 100 * 1024.0**2
    calls = []

    def estimate(**kw):
        calls.append(kw["with_exact_jacobian"])
        peaks = {"chiq_aux": _mock_branch(baseline=big if kw["with_exact_jacobian"] else small, remote_single=0.0)}
        if kw["with_exact_jacobian"]:
            peaks["exact_jacobian"] = _mock_branch(off_single=big, on_single=big)
        return peaks

    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", estimate)
    two_nodes = lambda obj: [(0, "node0", int(10 * small)), (1, "node1", int(10 * small))]
    dgamore_main.autodetect_memory_settings(_mock_comm(size=2, allgather=two_nodes))
    assert config.stabilization.use_exact_jacobian is False and calls[-1] is False
    assert any("exact Jacobian" in str(call) for call in config.logger.warning.call_args_list)


def test_lanczos_team_gate_counts_rank_0s_interaction_on_its_node_only(fake_system, monkeypatch):
    """Rank 0's full-grid interaction joins the team solve's need on rank 0's node and on no other node."""
    fake_system(1)
    single = 10 * 1024.0**2
    monkeypatch.setattr(dgamore_main.memory_estimator, "RANK_BASELINE_BYTES", 0)
    monkeypatch.setattr(dgamore_main.memory_estimator, "lanczos_team_bytes", lambda *args: args[7] * single)
    monkeypatch.setattr(dgamore_main.memory_estimator, "interaction_bytes", lambda *args, **kwargs: 0.4 * single)
    monkeypatch.setattr(dgamore_main.eliashberg_solver, "wedge_window_points", lambda grid: grid.nk_tot)
    peaks = {"lanczos": _mock_branch(off_single=single, remote_single=0.0)}
    monkeypatch.setattr(dgamore_main.memory_estimator, "estimate_peaks", lambda **kw: peaks)
    monkeypatch.setattr(dgamore_main.memory_estimator, "lanczos_distributed_bytes", lambda *args: 10 * single)
    lines = lambda a, b: lambda obj: [
        (0, "node0", int(a / dgamore_main.NODE_MEMORY_FRACTION)),
        (1, "node1", int(b / dgamore_main.NODE_MEMORY_FRACTION)),
    ]
    dgamore_main.autodetect_memory_settings(_mock_comm(size=2, allgather=lines(1.5 * single, 1.05 * single)))
    with pytest.raises(MemoryError, match="Eliashberg solver needs 0.102 GB"):
        dgamore_main.autodetect_memory_settings(_mock_comm(size=2, allgather=lines(1.3 * single, 1.05 * single)))
