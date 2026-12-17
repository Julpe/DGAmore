# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems

import contextlib
import threading
from collections.abc import Callable
from copy import deepcopy
from unittest.mock import MagicMock, create_autospec

import numpy as np
import pytest

import dgamore.brillouin_zone as bz
import dgamore.n_point_base as n_point_base
import dgamore.mixing as mixing
import dgamore.nonlocal_sde as nonlocal_sde
from dgamore.jacobian_stabilization import JacobianTracker, to_mat, to_vec
from dgamore.self_energy import SelfEnergy
from dgamore.mixing import core_pair, apply_mixing_strategy
from dgamore.sigma_jacobian import tracker_sector_maps
from tests.conftest import run_parallel, traced_peak

BETA = 10.0
NB = 1
NK = (1, 1, 1)
NIV = 8
NIV_CORE = 4


def make_sigma(value: complex, nk: tuple[int, int, int] = NK, nb: int = NB, niv: int = NIV_CORE) -> SelfEnergy:
    """Creates a SelfEnergy with constant complex fill value."""
    mat = np.full((*nk, nb, nb, 2 * niv), value, dtype=np.complex64)
    return SelfEnergy(mat, nk, beta=BETA)


def make_sigma_mat(value: complex, nk: tuple[int, int, int] = NK, nb: int = NB, niv: int = NIV_CORE) -> np.ndarray:
    """Returns a raw numpy array with the given fill value in the expected shape."""
    return np.full((*nk, nb, nb, 2 * niv), value, dtype=np.complex64)


def make_pairs(
    values: list[tuple[complex, complex]], nk: tuple[int, int, int] = NK
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Builds a mixing history of (iterate, proposal) pairs from constant fill-value tuples, oldest first."""
    return [(make_sigma_mat(x, nk=nk), make_sigma_mat(f, nk=nk)) for x, f in values]


def sector_pairs(tracker: JacobianTracker, pairs: list) -> list[tuple[np.ndarray, np.ndarray]]:
    """Returns window pairs as the history entries of a tracker run, their real vectors in the tracker's coordinates."""
    return [tracker.record(x, f)[:2] for x, f in pairs]


def make_flip_basis() -> np.ndarray:
    """Returns a normalized single-column real basis of one direction of the vectorized core window."""
    direction = np.arange(2 * NIV_CORE, dtype=np.complex64).reshape(*NK, NB, NB, 2 * NIV_CORE) + 1.0j
    vec = to_vec(direction)
    return (vec / np.linalg.norm(vec))[:, None]


def plant_reflector(tracker: JacobianTracker, q: np.ndarray) -> None:
    """Installs the reflector of the single direction the column q spans, without a per-direction damping map."""
    tracker.q, tracker.w = q, q.T


def plant_nonuniform(tracker: JacobianTracker, q: np.ndarray, damping: float) -> None:
    """Installs a certified map of one direction with the given signed damping on the span of the single column q."""
    tracker._nonuniform = (q, q.T, np.array([[damping]]))


def reflect_by_hand(q: np.ndarray, iterate: np.ndarray, proposal: np.ndarray) -> np.ndarray:
    """Reflects the residual of a proposal on the subspace spanned by q, without going through the tracker."""
    x = to_vec(iterate)
    residual = to_vec(proposal) - x
    return to_mat(x + (residual - 2.0 * q @ (q.T @ residual)), proposal.shape).astype(proposal.dtype)


def random_windows() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Returns four random complex64 core iterates and four proposals, drawn in that order from seed 0."""
    shape = (*NK, NB, NB, 2 * NIV_CORE)
    rng = np.random.default_rng(0)
    mats = [(rng.standard_normal(shape) + 1.0j * rng.standard_normal(shape)).astype(np.complex64) for _ in range(8)]
    return mats[:4], mats[4:]


def sigma_of(window: np.ndarray) -> SelfEnergy:
    """Wraps a copy of a core window in a SelfEnergy of the default grid."""
    return SelfEnergy(window.copy(), NK, beta=BETA)


def make_config_mock(strategy: str = "linear", mixing: float = 0.5, n_hist: int = 3, niv_core: int = NIV_CORE):
    """Builds a mock config object for patching the config of dgamore.nonlocal_sde and dgamore.mixing."""
    cfg = MagicMock()
    cfg.self_consistency.mixing_strategy = strategy
    cfg.self_consistency.mixing = mixing
    cfg.self_consistency.mixing_history_length = n_hist
    cfg.box.niv_core = niv_core
    cfg.box.niv_sigma = niv_core  # the mixed window is the self-energy box of the SDE
    cfg.logger = MagicMock()
    return cfg


@contextlib.contextmanager
def patch_config(**kwargs):
    """Installs one mock config in dgamore.nonlocal_sde and dgamore.mixing for the duration of the block."""
    with pytest.MonkeyPatch.context() as mp:
        cfg = make_config_mock(**kwargs)
        mp.setattr("dgamore.nonlocal_sde.config", cfg)
        mp.setattr("dgamore.mixing.config", cfg)
        yield


def run_pulay(
    sigma_new: SelfEnergy,
    sigma_old: SelfEnergy,
    history_pairs: list,
    mixing: float = 0.5,
    n_hist: int = 3,
    niv_core: int = NIV_CORE,
    tracker: JacobianTracker | None = None,
) -> SelfEnergy:
    with patch_config(strategy="pulay", mixing=mixing, n_hist=n_hist, niv_core=niv_core):
        return apply_mixing_strategy(sigma_new, sigma_old, mixing_history=list(history_pairs), tracker=tracker)


def run_anderson(
    sigma_new: SelfEnergy,
    sigma_old: SelfEnergy,
    history_pairs: list,
    mixing: float = 0.5,
    n_hist: int = 3,
    niv_core: int = NIV_CORE,
    tracker: JacobianTracker | None = None,
) -> SelfEnergy:
    with patch_config(strategy="anderson", mixing=mixing, n_hist=n_hist, niv_core=niv_core):
        return apply_mixing_strategy(sigma_new, sigma_old, mixing_history=list(history_pairs), tracker=tracker)


def make_affine_history(j: float, fixed_point: complex, alpha: float, n_pairs: int, nk: tuple[int, int, int] = NK):
    """Simulates linear-mixing iterations of the affine map S(x) = fp + j*(x - fp) and returns pairs, x_n, S(x_n)."""
    s = lambda x: fixed_point + j * (x - fixed_point)
    x = 0.0 + 0.0j
    pairs = []
    for _ in range(n_pairs):
        pairs.append((x, s(x)))
        x = alpha * s(x) + (1 - alpha) * x
    return make_pairs(pairs, nk=nk), x, s(x)


def test_linear_mixing_basic():
    """x_mixed = alpha * x_new + (1 - alpha) * x_old"""
    sigma_new = make_sigma(2.0)
    sigma_old = make_sigma(0.0)

    with patch_config(strategy="linear", mixing=0.5):
        result = apply_mixing_strategy(sigma_new, sigma_old)

    assert np.allclose(result.mat, 1.0, atol=1e-5)


def test_linear_mixing_alpha_zero():
    """alpha=0 should return sigma_old unchanged."""
    sigma_new = make_sigma(5.0)
    sigma_old = make_sigma(1.0)

    with patch_config(strategy="linear", mixing=0.0):
        result = apply_mixing_strategy(sigma_new, sigma_old)

    assert np.allclose(result.mat, 1.0, atol=1e-5)


def test_linear_mixing_alpha_one():
    """alpha=1 should return sigma_new unchanged."""
    sigma_new = make_sigma(5.0)
    sigma_old = make_sigma(1.0)

    with patch_config(strategy="linear", mixing=1.0):
        result = apply_mixing_strategy(sigma_new, sigma_old)

    assert np.allclose(result.mat, 5.0, atol=1e-5)


def test_linear_mixing_complex():
    """Linear mixing should work correctly for complex-valued self-energies."""
    sigma_new = make_sigma(2.0 + 2.0j)
    sigma_old = make_sigma(0.0 + 0.0j)

    with patch_config(strategy="linear", mixing=0.5):
        result = apply_mixing_strategy(sigma_new, sigma_old)

    assert np.allclose(result.mat, 1.0 + 1.0j, atol=1e-5)


def test_linear_mixing_returns_self_energy_instance():
    """Linear mixing must return a SelfEnergy instance."""
    sigma_new = make_sigma(2.0)
    sigma_old = make_sigma(1.0)

    with patch_config(strategy="linear", mixing=0.5):
        result = apply_mixing_strategy(sigma_new, sigma_old)

    assert isinstance(result, SelfEnergy)


def test_pulay_falls_back_to_linear_when_history_too_short():
    """Pulay must fall back to linear while fewer than n_hist + 1 genuine pairs have accumulated."""
    sigma_new = make_sigma(2.0)
    sigma_old = make_sigma(0.0)

    with patch_config(strategy="pulay", mixing=0.5, n_hist=5):
        result = apply_mixing_strategy(sigma_new, sigma_old, mixing_history=make_pairs([(0.5, 0.8), (0.8, 1.0)]))

    assert np.allclose(result.mat, 1.0, atol=1e-5)


def test_pulay_falls_back_to_linear_without_history():
    """Pulay must fall back to linear when no mixing history list is given at all."""
    sigma_new = make_sigma(2.0)
    sigma_old = make_sigma(0.0)

    with patch_config(strategy="pulay", mixing=0.5, n_hist=3):
        result = apply_mixing_strategy(sigma_new, sigma_old, mixing_history=None)

    assert np.allclose(result.mat, 1.0, atol=1e-5)


def test_pulay_returns_self_energy_instance():
    """Pulay mixing must return a SelfEnergy instance."""
    sigma_new = make_sigma(2.0)
    sigma_old = make_sigma(1.0)
    pairs = make_pairs([(0.3, 0.5), (0.5, 0.8), (0.8, 1.0)])

    result = run_pulay(sigma_new, sigma_old, pairs)

    assert isinstance(result, SelfEnergy)


def test_pulay_converged_fixed_point():
    """If all iterates and proposals are identical, Pulay must return the same sigma in the core window."""
    value = 3.0 + 1.0j
    sigma_new = make_sigma(value)
    sigma_old = make_sigma(value)
    pairs = make_pairs([(value, value)] * 3)

    result = run_pulay(sigma_new, sigma_old, pairs)

    niv_dmft = sigma_new.mat.shape[-1] // 2
    assert np.allclose(
        result.mat[..., niv_dmft - NIV_CORE : niv_dmft + NIV_CORE],
        np.full_like(result.mat[..., niv_dmft - NIV_CORE : niv_dmft + NIV_CORE], value),
        atol=1e-4,
    )


def test_pulay_returns_same_object_as_sigma_new():
    """Pulay mixing writes into sigma_new directly and returns it."""
    sigma_new = make_sigma(2.0)
    sigma_old = make_sigma(1.0)
    pairs = make_pairs([(0.3, 0.5), (0.5, 0.8), (0.8, 1.0)])

    result = run_pulay(sigma_new, sigma_old, pairs)

    assert result is sigma_new


def test_pulay_does_not_mutate_sigma_old():
    """apply_mixing_strategy must not corrupt sigma_old.mat."""
    sigma_new = make_sigma(2.0)
    sigma_old = make_sigma(1.0)
    pairs = make_pairs([(0.3, 0.5), (0.5, 0.8), (0.8, 1.0)])

    original_mat = sigma_old.mat.copy()
    run_pulay(sigma_new, sigma_old, pairs)

    assert np.array_equal(sigma_old.mat, original_mat)


def test_pulay_tails_come_from_sigma_new():
    """Frequencies outside the core window must be taken from sigma_new, not sigma_old."""
    sigma_new = make_sigma(2.0, niv=NIV)
    sigma_old = make_sigma(99.0, niv=NIV)
    pairs = make_pairs([(2.0, 2.0)] * 3)

    result = run_pulay(sigma_new, sigma_old, pairs)

    niv_dmft = sigma_new.mat.shape[-1] // 2
    assert np.allclose(result.mat[..., : niv_dmft - NIV_CORE], 2.0, atol=1e-5)
    assert np.allclose(result.mat[..., niv_dmft + NIV_CORE :], 2.0, atol=1e-5)


def test_pulay_result_shape_matches_sigma_new():
    """The result must have the same shape as sigma_new.mat."""
    sigma_new = make_sigma(1.0)
    sigma_old = make_sigma(0.5)
    pairs = make_pairs([(0.2, 0.3), (0.3, 0.4), (0.4, 0.5)])

    result = run_pulay(sigma_new, sigma_old, pairs)

    assert result.mat.shape == sigma_new.mat.shape


def test_pulay_core_is_finite():
    """The core window of the Pulay result must contain only finite values."""
    sigma_new = make_sigma(1.5 + 0.5j)
    sigma_old = make_sigma(1.0 + 0.3j)
    pairs = make_pairs([(complex(0.4 + 0.1j * i), complex(0.5 + 0.1j * i)) for i in range(3)])

    result = run_pulay(sigma_new, sigma_old, pairs)

    niv_dmft = result.mat.shape[-1] // 2
    core = result.mat[..., niv_dmft - NIV_CORE : niv_dmft + NIV_CORE]
    assert np.all(np.isfinite(core))


def test_pulay_genuine_pairs_solve_affine_map_exactly():
    """With genuine (iterate, proposal) pairs of an affine map, the Pulay step lands on the fixed point."""
    fixed_point = 2.0 + 1.0j
    pairs, x_n, s_x_n = make_affine_history(j=0.5, fixed_point=fixed_point, alpha=0.2, n_pairs=3)
    sigma_new = make_sigma(s_x_n)
    sigma_old = make_sigma(x_n)

    result = run_pulay(sigma_new, sigma_old, pairs, mixing=0.2)

    niv_dmft = result.mat.shape[-1] // 2
    core = result.mat[..., niv_dmft - NIV_CORE : niv_dmft + NIV_CORE]
    assert np.allclose(core, fixed_point, atol=1e-4)


def test_anderson_falls_back_to_linear_when_history_too_short():
    """Anderson must fall back to linear while fewer than n_hist + 1 genuine pairs have accumulated."""
    sigma_new = make_sigma(2.0)
    sigma_old = make_sigma(0.0)

    with patch_config(strategy="anderson", mixing=0.5, n_hist=5):
        result = apply_mixing_strategy(sigma_new, sigma_old, mixing_history=make_pairs([(0.5, 0.8), (0.8, 1.0)]))

    assert np.allclose(result.mat, 1.0, atol=1e-5)


def test_anderson_returns_self_energy_instance():
    """Anderson mixing must return a SelfEnergy instance."""
    sigma_new = make_sigma(2.0)
    sigma_old = make_sigma(1.0)
    pairs = make_pairs([(0.3, 0.5), (0.5, 0.8), (0.8, 1.0)])

    result = run_anderson(sigma_new, sigma_old, pairs)

    assert isinstance(result, SelfEnergy)


def test_anderson_converged_fixed_point():
    """If all iterates and proposals are identical, Anderson must return the same sigma in the core window."""
    value = 3.0 + 1.0j
    sigma_new = make_sigma(value)
    sigma_old = make_sigma(value)
    pairs = make_pairs([(value, value)] * 3)

    result = run_anderson(sigma_new, sigma_old, pairs)

    niv_dmft = sigma_new.mat.shape[-1] // 2
    assert np.allclose(
        result.mat[..., niv_dmft - NIV_CORE : niv_dmft + NIV_CORE],
        np.full_like(result.mat[..., niv_dmft - NIV_CORE : niv_dmft + NIV_CORE], value),
        atol=1e-4,
    )


def test_anderson_returns_same_object_as_sigma_new():
    """Anderson mixing writes into sigma_new directly and returns it."""
    sigma_new = make_sigma(2.0)
    sigma_old = make_sigma(1.0)
    pairs = make_pairs([(0.3, 0.5), (0.5, 0.8), (0.8, 1.0)])

    result = run_anderson(sigma_new, sigma_old, pairs)

    assert result is sigma_new


def test_anderson_does_not_mutate_sigma_old():
    """Anderson must not corrupt sigma_old.mat."""
    sigma_new = make_sigma(2.0)
    sigma_old = make_sigma(1.0)
    pairs = make_pairs([(0.3, 0.5), (0.5, 0.8), (0.8, 1.0)])

    original_mat = sigma_old.mat.copy()
    run_anderson(sigma_new, sigma_old, pairs)

    assert np.array_equal(sigma_old.mat, original_mat)


def test_anderson_tails_come_from_sigma_new():
    """Frequencies outside the core window must be taken from sigma_new, not sigma_old."""
    sigma_new = make_sigma(2.0, niv=NIV)
    sigma_old = make_sigma(99.0, niv=NIV)
    pairs = make_pairs([(2.0, 2.0)] * 3)

    result = run_anderson(sigma_new, sigma_old, pairs)

    niv_dmft = sigma_new.mat.shape[-1] // 2
    assert np.allclose(result.mat[..., : niv_dmft - NIV_CORE], 2.0, atol=1e-5)
    assert np.allclose(result.mat[..., niv_dmft + NIV_CORE :], 2.0, atol=1e-5)


def test_anderson_result_shape_matches_sigma_new():
    """The result must have the same shape as sigma_new.mat."""
    sigma_new = make_sigma(1.0)
    sigma_old = make_sigma(0.5)
    pairs = make_pairs([(0.2, 0.3), (0.3, 0.4), (0.4, 0.5)])

    result = run_anderson(sigma_new, sigma_old, pairs)

    assert result.mat.shape == sigma_new.mat.shape


def test_anderson_core_is_finite():
    """The core window of the Anderson result must contain only finite values."""
    sigma_new = make_sigma(1.5 + 0.5j)
    sigma_old = make_sigma(1.0 + 0.3j)
    pairs = make_pairs([(complex(0.4 + 0.1j * i), complex(0.5 + 0.1j * i)) for i in range(3)])

    result = run_anderson(sigma_new, sigma_old, pairs)

    niv_dmft = result.mat.shape[-1] // 2
    core = result.mat[..., niv_dmft - NIV_CORE : niv_dmft + NIV_CORE]
    assert np.all(np.isfinite(core))


def test_anderson_core_differs_from_linear_with_nontrivial_history():
    """With a nontrivial history, Anderson's core window must differ from plain linear mixing."""
    sigma_new = make_sigma(2.0 + 0.5j)
    sigma_old = make_sigma(1.0 + 0.2j)
    pairs = make_pairs([(complex(v + 0.3j * v), complex(1.2 * v + 0.4j * v)) for v in [0.5, 1.0, 1.5]])

    result_anderson = run_anderson(deepcopy(sigma_new), sigma_old, pairs)

    linear_result = 0.5 * sigma_new.mat + 0.5 * sigma_old.mat
    niv_dmft = sigma_new.mat.shape[-1] // 2
    sl = slice(niv_dmft - NIV_CORE, niv_dmft + NIV_CORE)

    assert not np.allclose(
        result_anderson.mat[..., sl], linear_result[..., sl], atol=1e-6
    ), "Anderson with nontrivial history should differ from linear mixing in the core window"


def test_anderson_history_ordering_matters():
    """Passing history oldest-first vs newest-first must produce different Anderson results (ordering matters)."""
    sigma_new = make_sigma(2.0)
    sigma_old = make_sigma(1.0)
    pairs = make_pairs([(0.5, 0.9), (1.0, 1.3), (1.5, 1.6)])

    result_forward = run_anderson(deepcopy(sigma_new), sigma_old, pairs)
    result_reversed = run_anderson(deepcopy(sigma_new), sigma_old, list(reversed(pairs)))

    niv_dmft = sigma_new.mat.shape[-1] // 2
    sl = slice(niv_dmft - NIV_CORE, niv_dmft + NIV_CORE)

    assert not np.allclose(
        result_forward.mat[..., sl], result_reversed.mat[..., sl], atol=1e-6
    ), "reversed history should give a different Anderson result"


def test_anderson_genuine_pairs_step_toward_affine_fixed_point():
    """With genuine pairs of an affine map, the damped Anderson step is (1 - alpha)*x_n + alpha*fixed_point."""
    fixed_point = 2.0 + 1.0j
    alpha = 0.2
    pairs, x_n, s_x_n = make_affine_history(j=0.5, fixed_point=fixed_point, alpha=alpha, n_pairs=3)
    sigma_new = make_sigma(s_x_n)
    sigma_old = make_sigma(x_n)

    result = run_anderson(sigma_new, sigma_old, pairs, mixing=alpha)

    niv_dmft = result.mat.shape[-1] // 2
    core = result.mat[..., niv_dmft - NIV_CORE : niv_dmft + NIV_CORE]
    assert np.allclose(core, (1 - alpha) * x_n + alpha * fixed_point, atol=1e-4)


def test_accelerated_mixing_accepts_compressed_input():
    """Compressed sigma_new/sigma_old must give the same accelerated step as decompressed input."""
    fixed_point = 2.0 + 1.0j
    alpha = 0.2
    nk = (2, 2, 1)
    pairs, x_n, s_x_n = make_affine_history(j=0.5, fixed_point=fixed_point, alpha=alpha, n_pairs=3, nk=nk)
    sigma_new = make_sigma(s_x_n, nk=nk).compress_q_dimension()
    sigma_old = make_sigma(x_n, nk=nk).compress_q_dimension()

    result = run_anderson(sigma_new, sigma_old, pairs, mixing=alpha)

    niv_dmft = result.mat.shape[-1] // 2
    core = result.mat[..., niv_dmft - NIV_CORE : niv_dmft + NIV_CORE]
    assert np.allclose(core, (1 - alpha) * x_n + alpha * fixed_point, atol=1e-4)


def test_current_pair_is_recorded_and_history_trimmed():
    """apply_mixing_strategy appends the (sigma_old, sigma_new) core pair and trims the list to n_hist + 1."""
    sigma_new = make_sigma(2.0, niv=NIV)
    sigma_old = make_sigma(1.0, niv=NIV)
    history = make_pairs([(0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)])

    with patch_config(strategy="anderson", mixing=0.5, n_hist=3):
        apply_mixing_strategy(sigma_new, sigma_old, mixing_history=history)

    assert len(history) == 4
    assert np.allclose(history[-1][0], 1.0, atol=1e-6)
    assert np.allclose(history[-1][1], 2.0, atol=1e-6)


def test_recorded_proposal_is_unaffected_by_in_place_mixing():
    """The recorded proposal entry must be a copy, untouched by the in-place core update of sigma_new."""
    fixed_point = 2.0 + 1.0j
    pairs, x_n, s_x_n = make_affine_history(j=0.5, fixed_point=fixed_point, alpha=0.2, n_pairs=3)
    sigma_new = make_sigma(s_x_n)
    history = list(pairs)

    with patch_config(strategy="anderson", mixing=0.2, n_hist=3):
        apply_mixing_strategy(sigma_new, make_sigma(x_n), mixing_history=history)

    assert np.allclose(history[-1][1], s_x_n, atol=1e-6)


def test_fresh_run_local_first_iterate_is_broadcast_over_the_k_grid():
    """A momentum-local starting sigma must enter the history broadcast to the proposal's k-grid, not crash."""
    nk = (2, 2, 1)
    history = []
    sigma_old = make_sigma(1.0, nk=(1, 1, 1))
    with patch_config(strategy="anderson", mixing=0.5, n_hist=3):
        for value in (1.5, 1.8, 2.0, 2.1):
            sigma_old = apply_mixing_strategy(make_sigma(value, nk=nk), sigma_old, mixing_history=history)

    assert history[0][0].shape == history[-1][1].shape
    assert np.all(np.isfinite(sigma_old.mat))


def test_history_cap_partial_window_still_solves_affine_map():
    """With history_cap=2 Anderson runs on the last three pairs and still lands the damped affine step."""
    fixed_point = 2.0 + 1.0j
    alpha = 0.2
    pairs, x_n, s_x_n = make_affine_history(j=0.5, fixed_point=fixed_point, alpha=alpha, n_pairs=3)

    with patch_config(strategy="anderson", mixing=alpha, n_hist=3):
        result = apply_mixing_strategy(make_sigma(s_x_n), make_sigma(x_n), history_cap=2, mixing_history=list(pairs))

    niv_dmft = result.mat.shape[-1] // 2
    core = result.mat[..., niv_dmft - NIV_CORE : niv_dmft + NIV_CORE]
    assert np.allclose(core, (1 - alpha) * x_n + alpha * fixed_point, atol=1e-4)


def test_history_cap_zero_falls_back_to_linear():
    """With history_cap=0 (the reset after the restriction release) the accelerated schemes mix linearly."""
    pairs = make_pairs([(0.6, 0.7), (0.8, 0.9), (1.0, 1.1)])
    with patch_config(strategy="anderson", mixing=0.5, n_hist=3):
        capped = apply_mixing_strategy(
            make_sigma(2.0 + 1.0j), make_sigma(1.0), history_cap=0, mixing_history=list(pairs)
        )
    with patch_config(strategy="linear", mixing=0.5):
        expected = apply_mixing_strategy(make_sigma(2.0 + 1.0j), make_sigma(1.0))
    assert np.allclose(capped.mat, expected.mat, atol=1e-12)


def test_history_cap_zero_still_records_the_pair():
    """A capped iteration must still record its genuine pair, so the history re-arms after the reset."""
    history = make_pairs([(0.6, 0.7), (0.8, 0.9), (1.0, 1.1)])

    with patch_config(strategy="anderson", mixing=0.5, n_hist=3):
        apply_mixing_strategy(make_sigma(2.0), make_sigma(1.0), history_cap=0, mixing_history=history)

    assert len(history) == 4
    assert np.allclose(history[-1][0], 1.0, atol=1e-6)


def _svd_coefficients(columns: np.ndarray, rhs: np.ndarray, tikhonov: bool) -> tuple[np.ndarray, float]:
    """The least-squares coefficients of the thin SVD of the stacked columns, cut at 1e-5 of the largest value."""
    u, s, vh = np.linalg.svd(columns, full_matrices=False)
    cutoff = 1e-5 * s[0]
    mask = s > cutoff
    weights = s[mask] / (s[mask] ** 2 + cutoff**2) if tikhonov else 1.0 / s[mask]
    return vh[mask].T @ (weights * (u[:, mask].T @ rhs)), np.linalg.norm(rhs)


def _gram_coefficients(columns: np.ndarray, rhs: np.ndarray, tikhonov: bool) -> tuple[np.ndarray, float]:
    """The same coefficients from the eigendecomposition of the double-precision augmented Gram matrix."""
    block = np.column_stack((columns, rhs)).astype(np.float64)
    gram = np.zeros((block.shape[1],) * 2) + block.T @ block
    lam, v = np.linalg.eigh(gram[:-1, :-1])
    s = np.sqrt(np.clip(lam, 0.0, None))
    cutoff = 1e-5 * s.max()
    mask = s > cutoff
    coeffs = v[:, mask] @ ((v[:, mask].T @ gram[:-1, -1]) / (lam[mask] + cutoff**2 if tikhonov else lam[mask]))
    return coeffs, np.sqrt(gram[-1, -1])


def _norm(values: np.ndarray) -> float:
    """The norm of a vector, accumulated in double precision as the mixing's clamp does."""
    values = values.astype(np.complex128 if np.iscomplexobj(values) else np.float64).view(np.float64)
    return np.sqrt(np.dot(values, values))


def _anderson_step(pairs: list[tuple[np.ndarray, np.ndarray]], alpha: float, solve: Callable) -> np.ndarray:
    """Returns the Anderson core update of the plain column-stacked formulation with the given solver, flattened."""
    xs, fs = [x.reshape(-1) for x, _ in pairs], [f.reshape(-1) for _, f in pairs]
    m, n = len(pairs) - 1, xs[-1].size
    f_curr = fs[-1] - xs[-1]
    f_vec = np.concatenate([f_curr.real, f_curr.imag])
    diffs = [xs[-1 - i] - xs[-2 - i] for i in range(m)]
    dx = np.column_stack([np.concatenate([d.real, d.imag]) for d in diffs])
    diffs = [(fs[-1 - i] - xs[-1 - i]) - (fs[-2 - i] - xs[-2 - i]) for i in range(m)]
    df = np.column_stack([np.concatenate([d.real, d.imag]) for d in diffs])
    coeffs, norm_f = solve(df, f_vec, True)
    x_anderson = np.concatenate([xs[-1].real, xs[-1].imag]) + f_vec - (dx + df) @ coeffs.astype(df.dtype)
    candidate = (1 - alpha) * xs[-1] + alpha * (x_anderson[:n] + 1j * x_anderson[n:])
    update = candidate - xs[-1]
    norm_u = _norm(update)
    return xs[-1] + update * (3.0 * norm_f / norm_u) if norm_f > 0 and norm_u > 3.0 * norm_f else candidate


def _pulay_step(pairs: list[tuple[np.ndarray, np.ndarray]], alpha: float, solve: Callable) -> np.ndarray:
    """Returns the Pulay core update of the plain formulation with a stored R matrix and the given solver, flattened."""
    xs, fs = [x.flatten() for x, _ in pairs], [f.flatten() for _, f in pairs]
    m, n = len(pairs) - 1, xs[-1].size
    r, f = np.zeros((2 * n, m)), np.zeros((2 * n, m))
    for i in range(m):
        r[:n, i], r[n:, i] = (xs[-1 - i] - xs[-2 - i]).real, (xs[-1 - i] - xs[-2 - i]).imag
        f[:n, i], f[n:, i] = (fs[-1 - i] - fs[-2 - i]).real, (fs[-1 - i] - fs[-2 - i]).imag
        f[:, i] -= r[:, i]
    f_i = np.concatenate([(fs[-1] - xs[-1]).real, (fs[-1] - xs[-1]).imag]).astype(np.float64)
    coeffs, norm_f = solve(f, f_i, False)
    update = alpha * f_i - (r + alpha * f) @ coeffs
    norm_u = _norm(update)
    if norm_f > 0 and norm_u > 10.0 * norm_f:
        update *= 10.0 * norm_f / norm_u
    return xs[-1] + (update[:n] + 1j * update[n:])


def _accelerated_case(dtype) -> tuple:
    """A random three-pair history on a 3 x 3 x 2 grid with two bands and the new and old self-energies of the step."""
    rng = np.random.default_rng(7)
    nk, niv = (3, 3, 2), 8
    shape = (*nk, 2, 2)

    def random(n_freq):
        return (rng.standard_normal((*shape, n_freq)) + 1j * rng.standard_normal((*shape, n_freq))).astype(dtype)

    history = [(random(2 * NIV_CORE), random(2 * NIV_CORE)) for _ in range(3)]
    sigma_new = SelfEnergy(random(2 * niv), nk, calc_smom=False, beta=BETA)
    sigma_old = SelfEnergy(random(2 * niv), nk, calc_smom=False, beta=BETA)
    return history, sigma_new, sigma_old, niv


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("strategy, step", [("anderson", _anderson_step), ("pulay", _pulay_step)])
def test_accelerated_mixing_reproduces_the_plain_least_squares_formulas_bit_for_bit(monkeypatch, dtype, strategy, step):
    """Anderson and Pulay equal their plain column-stacked formulation with the Gram solve bit for bit."""
    monkeypatch.setattr(n_point_base, "DTYPE", dtype)
    history, sigma_new, sigma_old, niv = _accelerated_case(dtype)
    with patch_config(strategy=strategy, mixing=0.3, n_hist=3):
        result = apply_mixing_strategy(sigma_new, sigma_old, None, history)
    expected = step(history, 0.3, _gram_coefficients).astype(dtype)
    assert np.array_equal(result.mat[..., niv - NIV_CORE : niv + NIV_CORE].reshape(-1), expected)


@pytest.mark.parametrize("dtype, rtol", [(np.complex64, 1e-5), (np.complex128, 1e-12)])
@pytest.mark.parametrize("strategy, step", [("anderson", _anderson_step), ("pulay", _pulay_step)])
def test_the_gram_solve_gives_the_svd_step_to_the_rounding_of_the_storage(monkeypatch, dtype, rtol, strategy, step):
    """The Gram solve of the accelerated schemes takes the step of the SVD of the stacked rows to rounding."""
    monkeypatch.setattr(n_point_base, "DTYPE", dtype)
    history, sigma_new, sigma_old, niv = _accelerated_case(dtype)
    with patch_config(strategy=strategy, mixing=0.3, n_hist=3):
        result = apply_mixing_strategy(sigma_new, sigma_old, None, history)
    svd = step(history, 0.3, _svd_coefficients).astype(dtype)
    core = result.mat[..., niv - NIV_CORE : niv + NIV_CORE].reshape(-1)
    assert np.allclose(core, svd, rtol=0.0, atol=rtol * np.abs(svd).max())


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_gram_matrix_reads_each_chunk_through_one_double_precision_block(dtype):
    """The augmented Gram matrix of a chunk of rows is accumulated from one float64 copy of its columns and its
    right-hand side, whatever the precision of the columns."""
    m, n = 3, mixing.GRAM_ROWS
    columns, rhs = np.ones((n, m), dtype=dtype), np.ones(n, dtype=dtype)
    _, peak = traced_peak(lambda: mixing._least_squares_coefficients(columns, rhs, False, None))
    assert peak <= 1.25 * np.dtype(np.float64).itemsize * (m + 1) * n


def test_every_owner_takes_the_coefficients_of_the_first_owner(monkeypatch):
    """Owners whose eigensolvers disagree, as different BLAS builds may, all take the first owner's coefficients."""
    rng = np.random.default_rng(5)
    columns, rhs = rng.standard_normal((9, 3)), rng.standard_normal(9)
    blocks, eigh = (slice(0, 4), slice(4, 5), slice(5, 9)), np.linalg.eigh

    def disagreeing(matrix):
        lam, v = eigh(matrix)
        # every other owner would find no direction above the cutoff and fall back to linear mixing
        return (lam if threading.current_thread().name == "rank0" else 0.0 * lam), v

    monkeypatch.setattr(np.linalg, "eigh", disagreeing)
    solve = lambda comm, rank: mixing._least_squares_coefficients(columns[blocks[rank]], rhs[blocks[rank]], True, comm)
    results = run_parallel(3, solve)[1]
    assert results[0][0] is not None
    assert all(np.array_equal(coeffs, results[0][0]) and norm == results[0][1] for coeffs, norm in results)


def test_the_squared_norm_of_real_rows_copies_each_chunk_in_double_precision_only():
    """Real rows are summed from a float64 copy of each chunk, half the bytes of a complex128 one."""
    values = np.full(mixing.GRAM_ROWS, 2.0, dtype=np.float32)
    total, peak = traced_peak(lambda: mixing._squared_norm(values, None))
    assert total == 4.0 * values.size
    assert peak <= 1.25 * np.dtype(np.float64).itemsize * values.size


@pytest.mark.parametrize("strategy", ["linear", "anderson", "pulay"])
@pytest.mark.parametrize("case", ["plain", "clamped"])
def test_mixing_of_momentum_rows_split_over_ranks_equals_one_owner_of_every_row(strategy, case):
    """Rows split over three ranks mix as one owner of every row would: linear bit for bit."""
    rng = np.random.default_rng(3)
    shape = (9, 2, 2, 2 * NIV_CORE)

    def random():
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)

    iterates = [random() for _ in range(4)]
    proposals = [random() for _ in range(4)] if case == "plain" else [x + 1e-3 * random() for x in iterates]
    blocks = (slice(0, 4), slice(4, 5), slice(5, 9))

    def mix(rows, comm):
        history = [(x[rows].copy(), f[rows].copy()) for x, f in zip(iterates[:3], proposals[:3])]
        sigma = lambda mat: SelfEnergy(mat[rows].copy(), (len(mat[rows]), 1, 1), True, True, calc_smom=False, beta=BETA)
        return apply_mixing_strategy(sigma(proposals[3]), sigma(iterates[3]), None, history, comm=comm).mat

    with patch_config(strategy=strategy, mixing=0.3, n_hist=3):
        whole = mix(slice(0, 9), None)
        split = np.concatenate(run_parallel(3, lambda comm, rank: mix(blocks[rank], comm))[1])
        warned = [str(call.args[0]) for call in nonlocal_sde.config.logger.warning.call_args_list]
    assert split.shape == whole.shape
    if strategy == "linear":
        assert np.array_equal(split, whole)
    else:
        assert np.allclose(split, whole, rtol=0.0, atol=1e-5 * np.abs(whole).max())
        assert any("clamped" in line for line in warned) == (case == "clamped")


def test_linear_mixing_records_pair_when_history_given():
    """Linear mixing records its genuine pair too when it is handed a history."""
    history = []

    with patch_config(strategy="linear", mixing=0.5):
        apply_mixing_strategy(make_sigma(2.0), make_sigma(1.0), mixing_history=history)

    assert len(history) == 1
    assert np.allclose(history[0][0], 1.0, atol=1e-6)
    assert np.allclose(history[0][1], 2.0, atol=1e-6)


@pytest.mark.parametrize("with_history", [True, False], ids=["recorded", "without_history"])
def test_an_active_tracker_mixes_the_reflected_proposal_and_records_it_as_the_used_one(with_history):
    """An active tracker mixes the reflected proposal, with or without a history, and records it as the used one."""
    q = make_flip_basis()
    tracker = JacobianTracker(p_config=0.5)
    plant_reflector(tracker, q)
    history = [] if with_history else None

    with patch_config(strategy="linear", mixing=0.5):
        result = apply_mixing_strategy(make_sigma(2.0 + 1.0j), make_sigma(1.0), mixing_history=history, tracker=tracker)

    expected = reflect_by_hand(q, make_sigma_mat(1.0), make_sigma_mat(2.0 + 1.0j))
    if with_history:
        iterate, used = history[-1]
        assert np.array_equal(iterate, to_vec(make_sigma_mat(1.0))) and np.allclose(used, to_vec(expected), atol=1e-6)
    assert np.allclose(result.mat, tracker.p_eff * expected + (1 - tracker.p_eff) * make_sigma_mat(1.0), atol=1e-6)


def test_core_pair_is_the_pair_the_mixing_records_and_keeps_both_layouts():
    """core_pair gives bit for bit the pair the mixing records, and each self-energy keeps its momentum layout."""
    sigma_new, sigma_old = make_sigma(2.0 + 1.0j), make_sigma(1.0).compress_q_dimension()
    history = []
    with patch_config(strategy="linear", mixing=0.5):
        iterate, proposal = core_pair(sigma_new, sigma_old)
        assert not sigma_new.has_compressed_q_dimension and sigma_old.has_compressed_q_dimension
        apply_mixing_strategy(sigma_new, sigma_old, mixing_history=history)
    assert np.array_equal(history[-1][0], iterate) and np.array_equal(history[-1][1], proposal)


def test_the_mixing_copies_the_pair_only_for_a_window_history_and_keeps_the_damped_step_bit_for_bit(monkeypatch):
    """Only a history without a tracker copies the pair, and an active tracker's damped step equals one on copies."""
    tracker = JacobianTracker(p_config=0.5)
    plant_reflector(tracker, make_flip_basis())
    plant_nonuniform(tracker, make_flip_basis(), 0.25)
    rng = np.random.default_rng(3)
    shape = (*NK, NB, NB, 2 * NIV_CORE)
    new, old = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape) for _ in range(2))
    sigma_new, sigma_old = SelfEnergy(new, NK, beta=BETA), SelfEnergy(old, NK, beta=BETA)
    raw, iterate = sigma_new.mat.copy(), sigma_old.mat.copy()
    copies = []
    core_pair = mixing.core_pair
    monkeypatch.setattr(mixing, "core_pair", lambda *a, copy=True: copies.append(copy) or core_pair(*a, copy=copy))
    with patch_config(strategy="linear", mixing=0.5):
        result = apply_mixing_strategy(sigma_new, sigma_old, tracker=tracker)
        apply_mixing_strategy(make_sigma(2.0), make_sigma(1.0), mixing_history=[], tracker=tracker)
        apply_mixing_strategy(make_sigma(2.0), make_sigma(1.0), mixing_history=[])
    mixed = tracker.p_eff * tracker.reflect(raw, iterate) + (1 - tracker.p_eff) * iterate
    expected = tracker.stabilize_step(mixed, iterate, raw - iterate)
    assert copies == [False, False, True]
    assert np.array_equal(result.mat, expected)


@pytest.mark.parametrize("settled", [False, True], ids=["unsettled", "settled"])
@pytest.mark.parametrize("strategy", ["anderson", "pulay"])
def test_an_accelerated_step_against_the_flip_takes_the_damped_step_whole_or_on_a_settled_reflection_alone(
    monkeypatch, strategy, settled
):
    """An opposing accelerated step takes the stabilized damped step, only on the reflected axis once it is settled."""
    q = make_flip_basis()
    tracker = JacobianTracker(p_config=0.5)
    plant_reflector(tracker, q)
    plant_nonuniform(tracker, q, 0.25)
    monkeypatch.setattr(JacobianTracker, "reflection_is_settled", lambda self: settled)
    iterates, raws = random_windows()
    x = to_vec(iterates[3])
    with patch_config(strategy="linear", mixing=0.5):
        damped = apply_mixing_strategy(sigma_of(raws[3]), sigma_of(iterates[3]), tracker=tracker).mat
    results, warnings = [], []
    for opposes in (False, True):
        monkeypatch.setattr(JacobianTracker, "opposes_flip", lambda self, *a, opposes=opposes: opposes)
        history = sector_pairs(tracker, [(it, reflect_by_hand(q, it, raw)) for it, raw in zip(iterates, raws)][:3])
        with patch_config(strategy=strategy, mixing=0.5, n_hist=3):
            results.append(apply_mixing_strategy(sigma_of(raws[3]), sigma_of(iterates[3]), None, history, tracker).mat)
            warnings += [str(call.args[0]) for call in nonlocal_sde.config.logger.warning.call_args_list]
    (accelerated, taken), damped = (to_vec(mat) - x for mat in results), to_vec(damped) - x
    off_axis = lambda step: step - q @ (q.T @ step)
    assert not np.allclose(off_axis(accelerated), off_axis(damped), atol=1e-3)
    if settled:
        assert np.allclose(q.T @ taken, q.T @ damped, atol=1e-5)
        assert np.allclose(off_axis(taken), off_axis(accelerated), atol=1e-5)
    else:
        assert np.array_equal(taken, damped)
    opposing = [warning for warning in warnings if "opposes the flipped damped step" in warning]
    assert len(opposing) == 1 and opposing[0].endswith("there." if settled else "instead.")


def test_flat_certified_mode_advances_the_full_residual():
    """A certified mode damped at one advances its whole residual past the mixing, not the damped fraction."""
    q = make_flip_basis()
    tracker = JacobianTracker(p_config=0.5)
    plant_nonuniform(tracker, q, 1.0)

    with patch_config(strategy="linear", mixing=0.5):
        result = apply_mixing_strategy(make_sigma(2.0 + 1.0j), make_sigma(1.0), tracker=tracker)

    residual = to_vec(make_sigma_mat(2.0 + 1.0j)) - to_vec(make_sigma_mat(1.0))
    step = to_vec(result.mat) - to_vec(make_sigma_mat(1.0))
    assert np.allclose(q.T @ step, q.T @ residual, atol=1e-4)


def test_linear_mixing_with_a_stable_only_map_steps_each_certified_direction_on_its_own():
    """A stiff certified direction takes its own step, a flat one its whole residual, an uncertified one p_eff."""
    second = to_vec((np.arange(2 * NIV_CORE, dtype=np.complex64) ** 2 - 0.5j).reshape(*NK, NB, NB, 2 * NIV_CORE))
    span = np.linalg.qr(np.column_stack([make_flip_basis(), second]))[0]
    tracker = JacobianTracker(p_config=0.5)
    tracker.p_eff = 0.1
    tracker._nonuniform = (span, span.T, np.diag([0.025, 1.0]))

    with patch_config(strategy="linear", mixing=0.5):
        result = apply_mixing_strategy(make_sigma(2.0 + 1.0j), make_sigma(1.0), tracker=tracker)

    residual = to_vec(make_sigma_mat(2.0 + 1.0j)) - to_vec(make_sigma_mat(1.0))
    step = to_vec(result.mat) - to_vec(make_sigma_mat(1.0))
    assert np.isclose(span[:, 0] @ step, 0.025 * (span[:, 0] @ residual), atol=1e-4)
    assert np.isclose(span[:, 1] @ step, span[:, 1] @ residual, atol=1e-4)
    assert np.allclose(step - span @ (span.T @ step), 0.1 * (residual - span @ (span.T @ residual)), atol=1e-4)


@pytest.mark.parametrize("run", [run_anderson, run_pulay])
def test_an_accelerated_scheme_accelerates_reflected_map(monkeypatch, run):
    """An active tracker makes Anderson or Pulay accelerate the reflected map, as tracker-free on reflected input."""
    q = make_flip_basis()
    tracker = JacobianTracker(p_config=0.5)
    plant_reflector(tracker, q)
    monkeypatch.setattr(JacobianTracker, "opposes_flip", lambda self, *a: False)
    alpha = tracker.p_eff
    iterates, raws = random_windows()

    history = [(it, reflect_by_hand(q, it, raw)) for it, raw in zip(iterates[:3], raws[:3])]
    result = run(
        sigma_of(raws[3]), sigma_of(iterates[3]), sector_pairs(tracker, history), mixing=alpha, tracker=tracker
    )

    expected = run(sigma_of(reflect_by_hand(q, iterates[3], raws[3])), sigma_of(iterates[3]), history, mixing=alpha)
    assert np.allclose(result.mat, expected.mat, atol=1e-6)

    raw_history = list(zip(iterates[:3], raws[:3]))
    result_without_tracker = run(sigma_of(raws[3]), sigma_of(iterates[3]), raw_history, mixing=alpha)
    # discriminating check: the tracker's reflection must actually change the accelerated step
    assert not np.allclose(result.mat, result_without_tracker.mat, atol=1e-6)


def test_tracker_p_eff_overrides_configured_mixing():
    """The tracker's effective damping replaces the configured mixing parameter."""
    tracker = JacobianTracker(p_config=0.5)
    tracker.p_eff = 0.1

    with patch_config(strategy="linear", mixing=0.5):
        result = apply_mixing_strategy(make_sigma(2.0), make_sigma(1.0), tracker=tracker)

    assert np.allclose(result.mat, 1.1, atol=1e-6)


@pytest.mark.parametrize("run", [run_anderson, run_pulay])
def test_accelerated_step_keeps_the_configured_mixing_with_and_without_a_basis(monkeypatch, run):
    """An accelerated step keeps the configured mixing whether or not a basis is installed."""
    iterates, raws = random_windows()
    x_n, s_x_n = iterates[3], raws[3]
    pairs = list(zip(iterates[:3], raws[:3]))
    tracker = JacobianTracker(p_config=0.5)
    tracker.p_eff = 0.1
    monkeypatch.setattr(JacobianTracker, "opposes_flip", lambda self, *a: False)
    with_bound_ignored = run(sigma_of(s_x_n), sigma_of(x_n), sector_pairs(tracker, pairs), mixing=0.5, tracker=tracker)
    reference = run(sigma_of(s_x_n), sigma_of(x_n), pairs, mixing=0.5)
    assert np.allclose(with_bound_ignored.mat, reference.mat, atol=1e-6)
    plant_reflector(tracker, make_flip_basis())
    reflected_pairs = [(it, reflect_by_hand(tracker.q, it, raw)) for it, raw in pairs]
    with_basis = run(
        sigma_of(s_x_n), sigma_of(x_n), sector_pairs(tracker, reflected_pairs), mixing=0.5, tracker=tracker
    )
    expected = run(sigma_of(reflect_by_hand(tracker.q, x_n, s_x_n)), sigma_of(x_n), reflected_pairs, mixing=0.5)
    assert np.allclose(with_basis.mat, expected.mat, atol=1e-6)


@pytest.mark.parametrize("run", [run_anderson, run_pulay])
def test_the_stabilized_step_reaches_the_damped_step_and_not_the_accelerated_one(monkeypatch, run):
    """An accelerated step keeps the step it computed, while the warm-up step of the same scheme is stabilized."""
    tracker = JacobianTracker(p_config=0.5)
    plant_nonuniform(tracker, make_flip_basis(), 1.0)
    spy = create_autospec(JacobianTracker.stabilize_step, wraps=JacobianTracker.stabilize_step)
    monkeypatch.setattr(JacobianTracker, "stabilize_step", spy)
    pairs = make_pairs([(0.0, 1.0), (0.5, 1.5), (1.0, 2.0), (1.5, 2.5)])

    run(make_sigma(2.0 + 1.0j), make_sigma(1.0), sector_pairs(tracker, pairs), n_hist=3, tracker=tracker)
    assert not spy.called
    run(make_sigma(2.0 + 1.0j), make_sigma(1.0), sector_pairs(tracker, pairs[:1]), n_hist=3, tracker=tracker)
    assert spy.call_count == 1


def _d4_sector_maps() -> tuple[bz.KGrid, int, tuple[int, ...], Callable, Callable]:
    """The 4x4 square grid with two bands, its core-window shape and the tracker's sector maps on it."""
    grid, nb = bz.KGrid((4, 4, 1), symmetries=bz.two_dimensional_square_symmetries()), 2
    return grid, nb, (*grid.nk, nb, nb, 2 * NIV_CORE), *tracker_sector_maps(grid, NIV_CORE, nb, BETA)


@pytest.mark.parametrize("case", ["symmetric", "asymmetric", "clamped"])
@pytest.mark.parametrize("strategy", ["anderson", "pulay"])
def test_a_tracker_mixes_its_sector_vectors_as_the_window_mixing_mixes_the_symmetric_windows(
    monkeypatch, strategy, case
):
    """A sector history steps as the window mixing of the symmetric part, clamped alike, and the rest linearly."""
    monkeypatch.setattr(n_point_base, "DTYPE", np.complex128)
    grid, nb, shape, to_sector, from_sector = _d4_sector_maps()
    rng = np.random.default_rng(5)
    windows = [rng.standard_normal(shape) + 1j * rng.standard_normal(shape) for _ in range(6)]
    if case == "clamped":
        windows[3:] = [iterate + 1e-3 * residual for iterate, residual in zip(windows[:3], windows[3:])]
    projected = [np.reshape(from_sector(to_sector(window)), shape) for window in windows]
    windows = windows if case == "asymmetric" else projected
    sigma = lambda window: SelfEnergy(window.copy(), grid.nk, calc_smom=False, beta=BETA)
    tracker = JacobianTracker(0.5, to_sector=to_sector, from_sector=from_sector)
    sector_history, window_history = [], []
    with patch_config(strategy=strategy, mixing=0.5, n_hist=2):
        for k in range(3):
            stepped = apply_mixing_strategy(sigma(windows[k + 3]), sigma(windows[k]), None, sector_history, tracker)
            expected = apply_mixing_strategy(sigma(projected[k + 3]), sigma(projected[k]), None, window_history)
        logged = [str(call.args[0]) for call in nonlocal_sde.config.logger.info.call_args_list]
        warned = [str(call.args[0]) for call in nonlocal_sde.config.logger.warning.call_args_list]
    size = 2 * grid.nk_irr * nb**2 * NIV_CORE
    linear = lambda pairs: 0.5 * pairs[2] + 0.5 * pairs[5]
    assert sum("applied (m=2" in line for line in logged) == 2
    assert sum("step clamped" in line for line in warned) == (2 if case == "clamped" else 0)
    assert all(vector.shape == (size,) and vector.dtype == np.float64 for pair in sector_history for vector in pair)
    assert np.allclose(stepped.mat - expected.mat, linear(windows) - linear(projected), rtol=0.0, atol=1e-10)


@pytest.mark.parametrize("strategy", ["anderson", "pulay"])
def test_a_tracker_run_converges_to_a_fixed_point_that_breaks_the_lattice_symmetry(monkeypatch, strategy):
    """A tracker run mixing on its sector reaches the fixed point of an affine map that breaks the lattice symmetry."""
    monkeypatch.setattr(n_point_base, "DTYPE", np.complex128)
    grid, nb, shape, to_sector, from_sector = _d4_sector_maps()
    rng = np.random.default_rng(3)
    symmetric = np.reshape(from_sector(rng.standard_normal(2 * grid.nk_irr * nb**2 * NIV_CORE)), shape)
    fixed_point = symmetric + 1e-3 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    sigma = lambda window: SelfEnergy(window.copy(), grid.nk, calc_smom=False, beta=BETA)
    tracker = JacobianTracker(0.5, to_sector=to_sector, from_sector=from_sector)
    iterate, history = np.zeros(shape, dtype=np.complex128), []
    with patch_config(strategy=strategy, mixing=1.0, n_hist=2):
        for _ in range(10):
            proposal = fixed_point + 0.2 * (iterate - fixed_point)
            iterate = apply_mixing_strategy(sigma(proposal), sigma(iterate), None, history, tracker).mat.copy()
    assert np.allclose(iterate, fixed_point, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("strategy", ["anderson", "pulay"])
def test_the_guard_of_an_accelerated_tracker_step_reads_the_sector_update_and_the_raw_residual(monkeypatch, strategy):
    """A complex64 tracker run records float32 sector pairs; its step guard reads the sector update and raw residual."""
    tracker = JacobianTracker(p_config=0.5)
    plant_reflector(tracker, make_flip_basis())
    spy = create_autospec(JacobianTracker.opposes_flip, wraps=JacobianTracker.opposes_flip)
    monkeypatch.setattr(JacobianTracker, "opposes_flip", spy)
    iterates, raws = random_windows()
    history = sector_pairs(tracker, list(zip(iterates[:3], raws[:3])))
    with patch_config(strategy=strategy, mixing=0.5, n_hist=3):
        apply_mixing_strategy(sigma_of(raws[3]), sigma_of(iterates[3]), None, history, tracker)
    _, step, residual = spy.call_args.args
    assert all(vector.shape == step.shape == (4 * NIV_CORE,) and vector.dtype == np.float32 for vector in history[-1])
    assert np.isrealobj(step) and np.allclose(residual, raws[3] - iterates[3], rtol=0.0, atol=1e-6)
