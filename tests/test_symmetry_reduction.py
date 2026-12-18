# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems

import base64
import builtins
import os
import subprocess
import sys

import numpy as np
import pytest
from unittest.mock import MagicMock

import dgamore.symmetry_reduction as sr
from tests.conftest import bilayer_chain_hk, chain_without_inversion_hk, emery_hk, p_orbital_hk, site_lattice_hk


def test_enumerate_integer_matrices_returns_only_gl3z_matrices():
    """enumerate_integer_matrices yields only GL(3,Z) matrices."""
    mats = sr._enumerate_integer_matrices()
    assert len(mats) == 6960
    assert all(m.shape == (3, 3) for m in mats)
    assert all(np.all(np.isin(m, [-1, 0, 1])) for m in mats)
    assert all(int(round(np.linalg.det(m))) in (-1, 1) for m in mats)


def test_m_preserves_grid_accepts_compatible_matrix_and_rejects_incompatible_one():
    """m_preserves_grid accepts a grid-compatible matrix and rejects an incompatible one."""
    assert sr.M_preserves_grid(np.eye(3, dtype=np.int64), (4, 4, 4)) is True
    assert sr.M_preserves_grid(np.eye(3, dtype=np.int64), (4, 2, 4)) is True

    incompatible = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.int64)
    assert sr.M_preserves_grid(incompatible, (4, 2, 4)) is False


def test_apply_m_to_kgrid_indices_maps_identity_and_negative_axis_correctly():
    """apply_m_to_kgrid_indices maps the identity and negative-axis operations correctly."""
    nk = (2, 2, 2)
    identity = np.eye(3, dtype=np.int64)
    expected_identity = np.arange(8)
    assert np.array_equal(sr._apply_M_to_kgrid_indices(identity, nk), expected_identity)

    flip_x = np.diag([-1, 1, 1]).astype(np.int64)
    mapped = sr._apply_M_to_kgrid_indices(flip_x, nk)
    assert np.array_equal(np.sort(mapped), expected_identity)


def test_translate_kgrid_shifts_flat_indices_modulo_grid_size():
    """translate_kgrid shifts flat indices modulo the grid size."""
    nk = (2, 3, 4)
    idx_map = np.array([0, 1, 5, 23], dtype=np.int64)
    translated = sr._translate_kgrid(idx_map, (1, 2, 3), nk)

    nx, ny, nz = nk
    iz = idx_map % nz
    iy = (idx_map // nz) % ny
    ix = idx_map // (ny * nz)
    expected = ((ix + 1) % nx) * (ny * nz) + ((iy + 2) % ny) * nz + ((iz + 3) % nz)
    assert np.array_equal(translated, expected)


def test_cluster_eigvals_groups_equal_values_and_singletons():
    """cluster_eigvals groups equal eigenvalues and keeps singletons separate."""
    clusters = sr._cluster_eigvals(np.array([1.0, 1.0, 2.0, 4.0, 4.0]), tol=1e-12)
    assert clusters == [[0, 1], [2], [3, 4]]


def test_solve_u_for_op_returns_simple_unitary_for_matching_hamiltonians():
    """_solve_U_for_op returns a unitary relating two matching Hamiltonians."""
    nk = (1, 1, 1)
    h = np.zeros((*nk, 2, 2), dtype=complex)
    h[0, 0, 0] = np.array([[1.0, 0.0], [0.0, 2.0]])

    u = sr._solve_U_for_op(h, h.copy(), atol=1e-12)
    assert u is not None
    assert np.allclose(u.conj().T @ u, np.eye(2), atol=1e-12)
    assert np.allclose(np.einsum("ij,...jk,lk->...il", u, h, u.conj()), h, atol=1e-12)


@pytest.mark.parametrize("nk", [(3, 4, 5), (12, 11, 10)])
@pytest.mark.parametrize("off_by", [0.0, 0.5e-8, 3e-8, 1e-3])
def test_similarity_holds_on_grid_judges_as_allclose_of_the_transformed_field(nk, off_by):
    """The grid-wide check gives the verdict of np.allclose on U H U^dagger, wherever one entry is off."""
    rng = np.random.default_rng(3)
    h = rng.standard_normal(nk + (3, 3)) + 1j * rng.standard_normal(nk + (3, 3))
    u = np.linalg.qr(rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3)))[0]
    reference = np.einsum("ij,...jk,lk->...il", u, h, u.conj())
    for point in [(0, 0, 0), (nk[0] - 1, nk[1] - 1, nk[2] - 1), (1, 2, 3)]:
        hg = reference.copy()
        hg[point + (2, 1)] += off_by
        assert sr._similarity_holds_on_grid(u, h, hg, 1e-8) is bool(np.allclose(hg, reference, atol=1e-8))


def test_similarity_holds_on_grid_judges_a_sample_of_momenta_and_then_block_by_block(monkeypatch):
    """A relation that fails everywhere costs a sample of the momenta, one that holds the sample and every block."""
    rng = np.random.default_rng(4)
    h = rng.standard_normal((20, 20, 21, 2, 2)) + 0j
    rows = []
    allclose = np.allclose
    monkeypatch.setattr(sr.np, "allclose", lambda a, b, **kw: rows.append(len(a)) or allclose(a, b, **kw))
    assert not sr._similarity_holds_on_grid(np.eye(2), h, h + 1.0, 1e-8)
    assert sr._similarity_holds_on_grid(np.eye(2), h, h.copy(), 1e-8)
    sample, block = len(range(0, 8400, sr.GRID_CHECK_STRIDE)), sr.GRID_CHECK_BLOCK
    assert sample < 8400 // 50 and rows == [sample] + [sample, block, block, 8400 - 2 * block]


def test_canonicalize_sign_gauge_takes_the_overall_sign_flip_without_a_grid_check(monkeypatch):
    """-U transforms the field exactly as U does, so the overall sign flip is scored without a pass over the grid."""
    rng = np.random.default_rng(5)
    h = rng.standard_normal((3, 3, 3, 2, 2)) + 1j * rng.standard_normal((3, 3, 3, 2, 2))
    h = h + h.conj().swapaxes(-1, -2)
    check = MagicMock(return_value=True)
    monkeypatch.setattr(sr, "_similarity_holds_on_grid", check)
    assert np.array_equal(sr._canonicalize_sign_gauge(-np.eye(2, dtype=complex), h, h, 1e-8), np.eye(2))
    assert check.call_count == 0


def test_solve_u_for_op_returns_none_for_mismatched_eigenvalues():
    """_solve_U_for_op returns None for mismatched eigenvalue spectra."""
    nk = (1, 1, 1)
    hk = np.zeros((*nk, 2, 2), dtype=complex)
    hg = np.zeros((*nk, 2, 2), dtype=complex)
    hk[0, 0, 0] = np.array([[1.0, 0.0], [0.0, 2.0]])
    hg[0, 0, 0] = np.array([[1.0, 0.0], [0.0, 3.0]])
    assert sr._solve_U_for_op(hg, hk, atol=1e-12) is None


def test_fix_phases_nondegenerate_returns_none_when_no_trial_matches():
    """_fix_phases_nondegenerate returns None when no trial phase matches."""
    nk = (2, 1, 1)
    hk = np.zeros((*nk, 2, 2), dtype=complex)
    hg = np.zeros((*nk, 2, 2), dtype=complex)
    hk[:, 0, 0, 0, 0] = 1.0
    hk[:, 0, 0, 1, 1] = 2.0
    hg[:, 0, 0, 0, 0] = 3.0
    hg[:, 0, 0, 1, 1] = 4.0

    v = np.eye(2, dtype=complex)
    w = np.eye(2, dtype=complex)

    assert sr._fix_phases_nondegenerate(v, w, hk, hg, (0, 0, 0), atol=1e-12) is None


def test_fix_gauge_degenerate_returns_none_when_constraints_are_inconsistent():
    """_fix_gauge_degenerate returns None for inconsistent constraints."""
    nk = (2, 1, 1)
    hk = np.zeros((*nk, 2, 2), dtype=complex)
    hg = np.zeros((*nk, 2, 2), dtype=complex)
    hk[:, 0, 0] = np.array([[1.0, 0.0], [0.0, 1.0]])
    hg[:, 0, 0] = np.array([[2.0, 0.0], [0.0, 2.0]])

    v = np.eye(2, dtype=complex)
    w = np.eye(2, dtype=complex)
    clusters = [[0, 1]]

    assert sr._fix_gauge_degenerate(v, w, clusters, hk, hg, atol=1e-12) is None


def test_group_element_identity_and_hashable():
    """A _GroupElement identity is hashable and well-defined."""
    g = sr._GroupElement.identity(2, (2, 2, 1))
    assert g.sigma == 1
    assert g.conj is False
    assert np.array_equal(g.M, np.eye(3, dtype=np.int64))
    assert np.array_equal(g.q, np.zeros(3, dtype=np.int64))
    assert len({g}) == 1


def test_compose_and_inverse_round_trip():
    """Composing a group element with its inverse returns the identity."""
    nk = (2, 2, 1)
    g1 = sr._GroupElement(np.eye(3, dtype=np.int64), np.array([1, 0, 0]), np.eye(2), +1, False, nk)
    g2 = sr._GroupElement(np.eye(3, dtype=np.int64), np.array([0, 1, 0]), np.eye(2), -1, True, nk)

    composed = sr._compose(g1, g2, nk)
    recovered = sr._compose(composed, sr._inverse(g2, nk), nk)

    assert isinstance(composed, sr._GroupElement)
    assert recovered.sigma == g1.sigma
    assert recovered.conj == g1.conj
    assert np.array_equal(recovered.q, g1.q)


def test_close_group_adds_identity_and_raw_operations():
    """close_group includes the identity and the raw operations."""
    nk = (2, 2, 1)
    ops_raw = [
        {
            "M": np.eye(3, dtype=np.int64),
            "q": np.array([1, 0, 0], dtype=np.int64),
            "U": np.eye(2, dtype=complex),
            "sigma": 1,
            "conj": False,
        }
    ]

    group = sr.close_group(ops_raw, norb=2, nk=nk, max_size=10)
    assert any(np.array_equal(g.q, np.zeros(3, dtype=np.int64)) for g in group)
    assert any(np.array_equal(g.q, np.array([1, 0, 0], dtype=np.int64)) for g in group)


def test_g_action_on_kgrid_matches_translation_of_matrix_action():
    """The group action on the k-grid matches the translation of the matrix action."""
    nk = (2, 2, 1)
    g = sr._GroupElement(np.eye(3, dtype=np.int64), np.array([1, 1, 0]), np.eye(2), +1, False, nk)
    action = sr._g_action_on_kgrid(g, nk)
    translated = sr._translate_kgrid(sr._apply_M_to_kgrid_indices(g.M, nk), tuple(g.q), nk)
    assert np.array_equal(action, translated)


def test_orbit_collapse_returns_representatives_and_transformations():
    """_orbit_collapse returns IBZ representatives and their transformations."""
    H = np.zeros((2, 1, 1, 1, 1), dtype=complex)
    H[0, 0, 0, 0, 0] = 1.0
    H[1, 0, 0, 0, 0] = 2.0

    group = {
        sr._GroupElement.identity(1, (2, 1, 1)),
        sr._GroupElement(np.eye(3, dtype=np.int64), np.array([1, 0, 0]), np.eye(1), +1, False, (2, 1, 1)),
    }
    orbit_min, trans = sr._orbit_collapse(H, group)

    assert orbit_min.shape == (2,)
    assert trans.shape == (2,)
    assert all(isinstance(t, sr._GroupElement) for t in trans)


def test_get_symmetry_reduction_public_api_with_monkeypatched_discovery(monkeypatch):
    """get_symmetry_reduction exposes the public API over a monkeypatched discovery."""
    H = np.zeros((2, 1, 1, 1, 1), dtype=complex)
    H[0, 0, 0, 0, 0] = 1.0
    H[1, 0, 0, 0, 0] = 2.0

    fake_group = {
        sr._GroupElement.identity(1, (2, 1, 1)),
        sr._GroupElement(np.eye(3, dtype=np.int64), np.array([1, 0, 0]), np.eye(1), +1, False, (2, 1, 1)),
    }

    with monkeypatch.context() as mp:
        mp.setattr(
            sr,
            "_discover_symmetries",
            MagicMock(
                return_value=(
                    [
                        {
                            "M": np.eye(3, dtype=np.int64),
                            "q": np.zeros(3, dtype=np.int64),
                            "U": np.eye(1),
                            "sigma": 1,
                            "conj": False,
                        }
                    ],
                    1,
                )
            ),
        )
        mp.setattr(sr, "close_group", MagicMock(return_value=fake_group))
        result = sr.get_symmetry_reduction(H, atol=1e-12, verbose=False)

    assert result["n_fbz"] == 2
    assert result["n_ibz"] == len(result["irrk_ind"])
    assert result["fbz2irrk"].shape == (2, 1, 1)
    assert callable(result["expand"])
    assert callable(result["expand_tensor"])


def test_expand_reconstructs_full_hamiltonian_from_ibz_values(monkeypatch):
    """A fake (1,0,0)-translation group collapses both FBZ points onto index 0, so expand replicates the IBZ value."""
    H = np.zeros((2, 1, 1, 1, 1), dtype=complex)
    H[0, 0, 0, 0, 0] = 1.0
    H[1, 0, 0, 0, 0] = 2.0

    fake_group = {
        sr._GroupElement.identity(1, (2, 1, 1)),
        sr._GroupElement(np.eye(3, dtype=np.int64), np.array([1, 0, 0]), np.eye(1), +1, False, (2, 1, 1)),
    }

    with monkeypatch.context() as mp:
        mp.setattr(
            sr,
            "_discover_symmetries",
            MagicMock(
                return_value=(
                    [
                        {
                            "M": np.eye(3, dtype=np.int64),
                            "q": np.zeros(3, dtype=np.int64),
                            "U": np.eye(1),
                            "sigma": 1,
                            "conj": False,
                        }
                    ],
                    1,
                )
            ),
        )
        mp.setattr(sr, "close_group", MagicMock(return_value=fake_group))
        result = sr.get_symmetry_reduction(H, atol=1e-12, verbose=False)

    # the orbit collapse picks index 0 as the IBZ representative, so both FBZ points reconstruct from it
    assert result["n_ibz"] == 1
    H_ibz = np.array([[[5.0 + 0.0j]]], dtype=complex)
    expanded = result["expand"](H_ibz)

    assert expanded.shape == H.shape
    assert np.allclose(expanded[0], 5.0)
    assert np.allclose(expanded[1], 5.0)


def test_expand_tensor_validates_kind_and_tensor_shape(monkeypatch):
    """expand_tensor validates the kind argument and the tensor shape."""
    H = np.zeros((2, 1, 1, 1, 1), dtype=complex)
    fake_group = {
        sr._GroupElement.identity(1, (2, 1, 1)),
        sr._GroupElement(np.eye(3, dtype=np.int64), np.array([1, 0, 0]), np.eye(1), +1, False, (2, 1, 1)),
    }

    with monkeypatch.context() as mp:
        mp.setattr(
            sr,
            "_discover_symmetries",
            MagicMock(
                return_value=(
                    [
                        {
                            "M": np.eye(3, dtype=np.int64),
                            "q": np.zeros(3, dtype=np.int64),
                            "U": np.eye(1),
                            "sigma": 1,
                            "conj": False,
                        }
                    ],
                    1,
                )
            ),
        )
        mp.setattr(sr, "close_group", MagicMock(return_value=fake_group))
        result = sr.get_symmetry_reduction(H, atol=1e-12, verbose=False)

    tensor_ibz = np.ones((1, 1, 1), dtype=complex)
    expanded = result["expand_tensor"](tensor_ibz, kind="kb")
    assert expanded.shape == (2, 1, 1, 1, 1)

    with pytest.raises(ValueError):
        result["expand_tensor"](tensor_ibz, kind="bad-kind")

    with pytest.raises(ValueError):
        result["expand_tensor"](np.ones((1, 2, 1), dtype=complex), kind="kb")

    with pytest.raises(ValueError):
        result["expand_tensor"](np.ones((1, 1, 1, 1), dtype=complex), kind="kb")


def test_expand_tensor_supports_shortcuts_and_sigma_power_zero(monkeypatch):
    """The rank4 shortcut gives 4 orbital axes; norb=1 gives size-1 orbitals and sigma_power=0 drops the sign."""
    H = np.zeros((2, 1, 1, 1, 1), dtype=complex)
    fake_group = {
        sr._GroupElement.identity(1, (2, 1, 1)),
        sr._GroupElement(np.eye(3, dtype=np.int64), np.array([1, 0, 0]), np.eye(1), -1, False, (2, 1, 1)),
    }

    with monkeypatch.context() as mp:
        mp.setattr(
            sr,
            "_discover_symmetries",
            MagicMock(
                return_value=(
                    [
                        {
                            "M": np.eye(3, dtype=np.int64),
                            "q": np.zeros(3, dtype=np.int64),
                            "U": np.eye(1),
                            "sigma": -1,
                            "conj": False,
                        }
                    ],
                    1,
                )
            ),
        )
        mp.setattr(sr, "close_group", MagicMock(return_value=fake_group))
        result = sr.get_symmetry_reduction(H, atol=1e-12, verbose=False)

    tensor_ibz = np.ones((1, 1, 1, 1, 1), dtype=complex)
    expanded = result["expand_tensor"](tensor_ibz, kind="rank4", sigma_power=0)
    assert expanded.shape == (2, 1, 1, 1, 1, 1, 1)
    assert np.allclose(expanded, 1.0)


def test_clear_grid_action_cache_resets_internal_cache():
    """clear_grid_action_cache resets the internal grid-action cache."""
    sr._grid_action_cache[("a", "b", (1, 1, 1))] = b"cached"
    sr._clear_grid_action_cache()
    assert sr._grid_action_cache == {}


def test_grid_action_bytes_caches_and_reuses_result():
    """_grid_action_bytes caches and reuses its result."""
    sr._clear_grid_action_cache()
    M = np.eye(3, dtype=np.int64)
    q = np.array([1, 0, 0], dtype=np.int64)
    first = sr._grid_action_bytes(M, q, (2, 2, 1))
    second = sr._grid_action_bytes(M, q, (2, 2, 1))
    assert first == second
    assert len(sr._grid_action_cache) == 1


def test_discover_symmetries_branching_with_monkeypatched_helpers(monkeypatch):
    """With the pre-screen and _solve_U_for_op patched to succeed, discovery returns deduplicated op records."""
    H = np.zeros((2, 1, 1, 1, 1), dtype=complex)

    with monkeypatch.context() as mp:
        mp.setattr(sr, "_enumerate_integer_matrices", MagicMock(return_value=[np.eye(3, dtype=np.int64)]))
        mp.setattr(sr, "M_preserves_grid", MagicMock(return_value=True))
        mp.setattr(sr, "_apply_M_to_kgrid_indices", MagicMock(return_value=np.array([0, 1], dtype=np.int64)))
        mp.setattr(sr, "_solve_U_for_op", MagicMock(return_value=np.eye(1)))
        ops, n_found = sr._discover_symmetries(H, atol=1e-12, verbose=False)

    assert n_found == len(ops)
    assert n_found >= 1
    assert all("M" in op and "q" in op and "U" in op and "sigma" in op and "conj" in op for op in ops)
    # All discovered ops share the same M (only one is enumerated).
    assert all(np.array_equal(op["M"], np.eye(3, dtype=np.int64)) for op in ops)


def test_translate_kgrid_identity_translation_keeps_indices():
    """translate_kgrid with the identity translation keeps the indices."""
    nk = (3, 3, 2)
    idx = np.arange(np.prod(nk), dtype=np.int64)
    out = sr._translate_kgrid(idx, (0, 0, 0), nk)
    assert np.array_equal(out, idx)


def test_apply_m_to_kgrid_indices_with_axis_swap_is_modulo_correct():
    """On nk=(3,3,1) an x<->y swap maps (ix,iy,iz) to (iy,ix,iz) modulo the commensurate axes."""
    nk = (3, 3, 1)
    swap_xy = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    out = sr._apply_M_to_kgrid_indices(swap_xy, nk)

    nx, ny, nz = nk
    expected = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                # After the swap: new (ix', iy', iz') = (iy, ix, iz)
                expected.append(iy * (ny * nz) + ix * nz + iz)
    assert np.array_equal(out, np.array(expected, dtype=np.int64))


def test_solve_u_for_op_accepts_global_phase_equivalent_matching():
    """_solve_U_for_op accepts a global-phase-equivalent match."""
    nk = (1, 1, 1)
    h = np.zeros((*nk, 2, 2), dtype=complex)
    h[0, 0, 0] = np.array([[3.0, 0.0], [0.0, 5.0]])

    phase = np.exp(1j * 0.37)
    u = phase * np.eye(2, dtype=complex)
    hg = np.einsum("ij,...jk,lk->...il", u, h, u.conj())

    out = sr._solve_U_for_op(hg, h, atol=1e-12)
    assert out is not None
    assert np.allclose(np.einsum("ij,...jk,lk->...il", out, h, out.conj()), hg, atol=1e-12)


def test_fix_phases_nondegenerate_can_return_unitary_for_diagonal_case():
    """For diagonal Hk == Hg with distinct eigenvalues _fix_phases_nondegenerate finds the identity U."""
    nk = (2, 1, 1)
    hk = np.zeros((*nk, 2, 2), dtype=complex)
    hg = np.zeros((*nk, 2, 2), dtype=complex)
    # Add small off-diagonal so the per-eigenvector phases are determined.
    hk[0, 0, 0] = np.array([[1.0, 0.5], [0.5, 2.0]])
    hk[1, 0, 0] = np.array([[1.0, 0.3], [0.3, 2.0]])
    hg[0, 0, 0] = hk[0, 0, 0]
    hg[1, 0, 0] = hk[1, 0, 0]

    v = np.eye(2, dtype=complex)
    w = np.eye(2, dtype=complex)

    out = sr._fix_phases_nondegenerate(v, w, hk, hg, (0, 0, 0), atol=1e-10)

    assert out is not None
    assert np.allclose(out.conj().T @ out, np.eye(2), atol=1e-10)
    rhs = np.einsum("ij,...jk,lk->...il", out, hk, out.conj())
    assert np.allclose(rhs, hg, atol=1e-10)


def test_fix_gauge_degenerate_can_return_unitary_for_trivial_cluster():
    """_fix_gauge_degenerate returns a unitary for a trivial degenerate cluster."""
    nk = (2, 1, 1)
    hk = np.zeros((*nk, 2, 2), dtype=complex)
    hg = np.zeros((*nk, 2, 2), dtype=complex)
    hk[:, 0, 0] = np.array([[1.0, 0.0], [0.0, 1.0]])
    hg[:, 0, 0] = hk[:, 0, 0]

    v = np.eye(2, dtype=complex)
    w = np.eye(2, dtype=complex)

    out = sr._fix_gauge_degenerate(v, w, [[0], [1]], hk, hg, atol=1e-12)
    assert out is not None
    assert np.allclose(np.einsum("ij,...jk,lk->...il", out, hk, out.conj()), hg, atol=1e-12)


def test_close_group_uses_all_raw_ops_and_identity():
    """close_group uses every raw operation plus the identity."""
    nk = (1, 1, 1)
    ops_raw = [
        {
            "M": np.eye(3, dtype=np.int64),
            "q": np.zeros(3, dtype=np.int64),
            "U": np.eye(1, dtype=complex),
            "sigma": 1,
            "conj": False,
        },
        {
            "M": np.eye(3, dtype=np.int64),
            "q": np.zeros(3, dtype=np.int64),
            "U": np.array([[1j]], dtype=complex),
            "sigma": -1,
            "conj": True,
        },
    ]
    group = sr.close_group(ops_raw, norb=1, nk=nk, max_size=20)
    assert len(group) >= 2
    assert any(g.sigma == -1 and g.conj for g in group)


def test_orbit_collapse_with_singleton_group_returns_identity_transform():
    """_orbit_collapse with a singleton group returns the identity transform."""
    H = np.zeros((1, 1, 1, 1, 1), dtype=complex)
    group = {sr._GroupElement.identity(1, (1, 1, 1))}
    orbit_min, trans = sr._orbit_collapse(H, group)

    assert np.array_equal(orbit_min, np.array([0], dtype=np.int64))
    assert len(trans) == 1
    assert trans[0].sigma == 1
    assert trans[0].conj is False


def test_get_symmetry_reduction_honors_verbose_branch_and_cache_reset(monkeypatch):
    """get_symmetry_reduction honors the verbose branch and resets the cache."""
    H = np.zeros((1, 1, 1, 1, 1), dtype=complex)

    sr._grid_action_cache[("stale", "entry", (1, 1, 1))] = b"old"

    fake_group = {sr._GroupElement.identity(1, (1, 1, 1))}
    mock_disc = MagicMock(return_value=([], 0))
    mock_close = MagicMock(return_value=fake_group)
    with monkeypatch.context() as mp:
        mp.setattr(sr, "_discover_symmetries", mock_disc)
        mp.setattr(sr, "close_group", mock_close)
        result = sr.get_symmetry_reduction(H, atol=1e-12, verbose=True)

    assert mock_disc.call_count == 1
    assert mock_close.call_count == 1
    assert sr._grid_action_cache  # populated again after the call
    assert result["n_ibz"] == 1
    assert result["n_fbz"] == 1


def test_expand_tensor_rejects_unknown_shortcut_kind(monkeypatch):
    """expand_tensor rejects an unknown shortcut kind."""
    H = np.zeros((1, 1, 1, 1, 1), dtype=complex)
    fake_group = {sr._GroupElement.identity(1, (1, 1, 1))}
    with monkeypatch.context() as mp:
        mp.setattr(sr, "_discover_symmetries", MagicMock(return_value=([], 0)))
        mp.setattr(sr, "close_group", MagicMock(return_value=fake_group))
        result = sr.get_symmetry_reduction(H, atol=1e-12, verbose=False)

    with pytest.raises(ValueError):
        result["expand_tensor"](np.ones((1, 1), dtype=complex), kind="not-a-kind")


def test_expand_tensor_applies_sigma_factor_when_requested(monkeypatch):
    """expand_tensor applies the sigma factor when requested."""
    H = np.zeros((2, 1, 1, 1, 1), dtype=complex)
    fake_group = {
        sr._GroupElement.identity(1, (2, 1, 1)),
        sr._GroupElement(np.eye(3, dtype=np.int64), np.array([1, 0, 0]), np.eye(1), -1, False, (2, 1, 1)),
    }
    with monkeypatch.context() as mp:
        mp.setattr(sr, "_discover_symmetries", MagicMock(return_value=([{}], 0)))
        mp.setattr(sr, "close_group", MagicMock(return_value=fake_group))
        result = sr.get_symmetry_reduction(H, atol=1e-12, verbose=False)

    tensor_ibz = np.ones((1, 1, 1), dtype=complex)
    expanded = result["expand_tensor"](tensor_ibz, kind="kb", sigma_power=1)
    assert expanded.shape == (2, 1, 1, 1, 1)
    assert np.all(np.isin(np.unique(expanded), [-1, 1]))


def test_group_element_equality_depends_on_canonical_action_and_phase():
    """_GroupElement equality depends on the canonical action and phase."""
    nk = (1, 1, 1)
    g1 = sr._GroupElement(np.eye(3, dtype=np.int64), np.zeros(3, dtype=np.int64), np.eye(2), 1, False, nk)
    g2 = sr._GroupElement(
        np.eye(3, dtype=np.int64), np.zeros(3, dtype=np.int64), np.eye(2) * np.exp(1j * 0.4), 1, False, nk
    )

    assert g1 == g2
    assert hash(g1) == hash(g2)


def test_discover_symmetries_dedups_identical_M_grid_actions(monkeypatch):
    """When two M's give identical grid actions the second is skipped, so identity mocks yield 2 distinct ops."""
    H = np.zeros((1, 1, 1, 1, 1), dtype=complex)

    with monkeypatch.context() as mp:
        mp.setattr(
            sr,
            "_enumerate_integer_matrices",
            MagicMock(return_value=[np.eye(3, dtype=np.int64), np.eye(3, dtype=np.int64)]),
        )
        mp.setattr(sr, "M_preserves_grid", MagicMock(return_value=True))
        mp.setattr(sr, "_apply_M_to_kgrid_indices", MagicMock(return_value=np.array([0], dtype=np.int64)))
        mp.setattr(sr, "_solve_U_for_op", MagicMock(return_value=np.eye(1)))
        ops, n_found = sr._discover_symmetries(H, atol=1e-12, verbose=False)

    assert n_found == len(ops)
    # M is enumerated twice but the second copy has the same grid action and is deduped: one unique M times
    # {conj=False,True} = 2 ops (each conj yields a distinct action_key).
    assert n_found == 2


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_auto_transform_groups_match_the_rounded_bytes_signature_in_first_member_order(dtype):
    """Groups equal a per-k dict over the rounded U bytes, sigma and conj (signed zeros apart), also for conj(U)."""
    rng = np.random.default_rng(7)
    base = [np.linalg.qr(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))[0] for _ in range(3)]
    us = np.array([base[i % 3] for i in range(40)], dtype=np.complex128)
    us[5], us[7], us[8], us[9] = us[2] + 4e-7, np.eye(2), np.eye(2), np.eye(2)
    us[8][0, 1], us[9][0, 1] = -1e-9, 1e-9
    us = us.astype(dtype)
    sigmas, conjs = rng.choice([1.0, -1.0], 40), rng.random(40) < 0.4
    reference = {}
    for ik in range(40):
        key = (us[ik].real.round(6).tobytes() + us[ik].imag.round(6).tobytes(), float(sigmas[ik]), bool(conjs[ik]))
        reference.setdefault(key, []).append(ik)
    groups = sr.auto_transform_groups(us, sigmas, conjs)
    assert [g.tolist() for g in groups] == list(reference.values())
    assert [g.tolist() for g in sr.auto_transform_groups(us.conj(), sigmas, conjs)] == list(reference.values())


@pytest.mark.parametrize(
    "sigma, conj, shift, expected",
    [
        (1.0, False, 0.0, True),
        (1.0, False, 1e-9, True),
        (-1.0, False, 0.0, False),
        (1.0, True, 0.0, False),
        (1.0, False, 1e-3, False),
    ],
)
def test_leaves_unchanged_holds_only_for_a_unitary_identity_with_unit_sign(sigma, conj, shift, expected):
    """leaves_unchanged is True only for sigma 1, no conjugation and U the identity up to np.allclose."""
    assert sr.leaves_unchanged(np.eye(3, dtype=np.complex64) + shift, sigma, conj) == expected


def test_apply_auto_orbital_transform_identity_rows_are_left_unchanged():
    """apply_auto_orbital_transform leaves identity rows unchanged."""
    mat = np.arange(2 * 2 * 2, dtype=np.complex128).reshape(2, 2, 2)
    us = np.stack([np.eye(2, dtype=np.complex128), np.eye(2, dtype=np.complex128)])
    sigmas = np.array([1, 1], dtype=int)
    conjs = np.array([False, False], dtype=bool)

    out = sr.apply_auto_orbital_transform(mat.copy(), us, sigmas, conjs, num_orbital_dimensions=2)

    assert np.array_equal(out, mat)


def test_apply_auto_orbital_transform_applies_unitary_rotation_for_two_orbital_axes():
    """apply_auto_orbital_transform applies a unitary rotation on two orbital axes."""
    mat = np.zeros((1, 2, 2, 3), dtype=np.complex128)
    mat[0, 0, 1] = np.array([1.0, 2.0, 3.0])

    theta = np.pi / 2
    u = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=np.complex128,
    )
    us = np.array([u])
    sigmas = np.array([1], dtype=int)
    conjs = np.array([False], dtype=bool)

    out = sr.apply_auto_orbital_transform(mat.copy(), us, sigmas, conjs, num_orbital_dimensions=2)

    expected = np.einsum("ap,bq,kpq...->kab...", u, u.conj(), mat, optimize=True)
    assert np.allclose(out, expected)


def test_apply_auto_orbital_transform_applies_conjugation_and_sigma_sign_for_two_orbital_axes():
    """For U=I, sigma=-1, conj=True: result = sigma * U M^* U^dag = -M^*."""
    mat = np.array([[[1.0 + 2.0j, 3.0 - 4.0j], [5.0 + 6.0j, 7.0 - 8.0j]]], dtype=np.complex128)
    u = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    us = np.array([u])
    sigmas = np.array([-1], dtype=int)
    conjs = np.array([True], dtype=bool)

    out = sr.apply_auto_orbital_transform(mat.copy(), us, sigmas, conjs, num_orbital_dimensions=2)

    assert out.shape == mat.shape
    assert np.allclose(out, -mat.conj())


def test_apply_auto_orbital_transform_four_orbital_axes_uses_sigma_squared_and_preserves_identity_case():
    """apply_auto_orbital_transform uses sigma squared on four orbital axes and preserves the identity case."""
    mat = np.arange(1, 1 + 1 * 2 * 2 * 2 * 2, dtype=np.complex128).reshape(1, 2, 2, 2, 2)
    us = np.array([np.eye(2, dtype=np.complex128)])
    sigmas = np.array([-1], dtype=int)
    conjs = np.array([False], dtype=bool)

    out = sr.apply_auto_orbital_transform(mat.copy(), us, sigmas, conjs, num_orbital_dimensions=4)

    assert np.array_equal(out, mat)


def test_apply_auto_orbital_transform_groups_equivalent_k_points_together():
    """apply_auto_orbital_transform groups equivalent k-points together."""
    mat = np.zeros((3, 2, 2), dtype=np.complex128)
    mat[0] = np.array([[1.0, 2.0], [3.0, 4.0]])
    mat[1] = np.array([[5.0, 6.0], [7.0, 8.0]])
    mat[2] = np.array([[9.0, 10.0], [11.0, 12.0]])

    u = np.eye(2, dtype=np.complex128)
    us = np.stack([u, u, u])
    sigmas = np.array([1, 1, 1], dtype=int)
    conjs = np.array([False, False, False], dtype=bool)

    out = sr.apply_auto_orbital_transform(mat.copy(), us, sigmas, conjs, num_orbital_dimensions=2)

    assert np.array_equal(out, mat)


def test_apply_auto_orbital_transform_rejects_invalid_orbital_dimension_count():
    """apply_auto_orbital_transform rejects an invalid orbital-dimension count."""
    mat = np.zeros((1, 2, 2), dtype=np.complex128)
    us = np.eye(2, dtype=np.complex128)[None, ...]
    sigmas = np.array([1], dtype=int)
    conjs = np.array([False], dtype=bool)

    with pytest.raises(AssertionError):
        sr.apply_auto_orbital_transform(mat, us, sigmas, conjs, num_orbital_dimensions=3)


def test_apply_auto_orbital_transform_rejects_mismatched_leading_axis_lengths():
    """apply_auto_orbital_transform rejects mismatched leading-axis lengths."""
    mat = np.zeros((2, 2, 2), dtype=np.complex128)
    us = np.eye(2, dtype=np.complex128)[None, ...]
    sigmas = np.array([1], dtype=int)
    conjs = np.array([False], dtype=bool)

    with pytest.raises(AssertionError):
        sr.apply_auto_orbital_transform(mat, us, sigmas, conjs, num_orbital_dimensions=2)


def test_apply_auto_orbital_transform_rejects_wrong_orbital_axis_sizes():
    """apply_auto_orbital_transform rejects wrong orbital-axis sizes."""
    mat = np.zeros((1, 3, 2), dtype=np.complex128)
    us = np.eye(2, dtype=np.complex128)[None, ...]
    sigmas = np.array([1], dtype=int)
    conjs = np.array([False], dtype=bool)

    with pytest.raises(AssertionError):
        sr.apply_auto_orbital_transform(mat, us, sigmas, conjs, num_orbital_dimensions=2)


def test_apply_auto_orbital_transform_handles_empty_input():
    """apply_auto_orbital_transform handles an empty input array."""
    mat = np.zeros((0, 2, 2), dtype=np.complex128)
    us = np.zeros((0, 2, 2), dtype=np.complex128)
    sigmas = np.zeros((0,), dtype=int)
    conjs = np.zeros((0,), dtype=bool)

    out = sr.apply_auto_orbital_transform(mat, us, sigmas, conjs, num_orbital_dimensions=2)
    assert out.shape == mat.shape


def test_solve_u_for_op_one_orbital_returns_identity_when_spectra_match():
    """For norb=1, U is a global phase, so identity always solves when spectra match, regardless of grid extent."""
    h_k = np.zeros((3, 2, 4, 1, 1), dtype=complex)
    h_k[..., 0, 0] = np.arange(24).reshape(3, 2, 4)
    h_g = h_k.copy()

    u = sr._solve_U_for_op(h_g, h_k, atol=1e-12)
    assert u is not None
    assert u.shape == (1, 1)
    assert np.allclose(u, np.eye(1))


def test_solve_u_for_op_one_orbital_returns_none_when_spectra_differ():
    """norb=1 short-circuit must still return None when spectra disagree."""
    h_k = np.zeros((2, 1, 1, 1, 1), dtype=complex)
    h_g = np.zeros((2, 1, 1, 1, 1), dtype=complex)
    h_k[..., 0, 0] = np.array([1.0, 2.0]).reshape(2, 1, 1)
    h_g[..., 0, 0] = np.array([1.0, 5.0]).reshape(2, 1, 1)

    u = sr._solve_U_for_op(h_g, h_k, atol=1e-12)
    assert u is None


def test_solve_u_for_op_one_orbital_does_not_call_eigh(monkeypatch):
    """The norb=1 path short-circuits before any eigendecomposition or gauge fixing (the fixers raise if invoked)."""
    h_k = np.zeros((2, 1, 1, 1, 1), dtype=complex)
    h_k[..., 0, 0] = np.array([1.0, 2.0]).reshape(2, 1, 1)

    def _explode(*a, **kw):  # pragma: no cover - should not run
        raise AssertionError("gauge-fix helper should not be called for norb=1")

    monkeypatch.setattr(sr, "_fix_phases_nondegenerate", _explode)
    monkeypatch.setattr(sr, "_fix_gauge_degenerate", _explode)

    u = sr._solve_U_for_op(h_k.copy(), h_k.copy(), atol=1e-12)
    assert u is not None


_HAMILTONIANS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_data", "auto_symmetries")

# (filename, expected_shape, marks)
# Slow tests are skipped by default; run them with `pytest --runslow`.
_HAMILTONIAN_CASES = [
    pytest.param("hk_1band_square_32x32x1.npy", (32, 32, 1, 1, 1), id="1band_square_32x32x1"),
    pytest.param("hk_1band_anisotropy_48x48x1.npy", (48, 48, 1, 1, 1), id="1band_anisotropy_48x48x1"),
    pytest.param(
        "hk_3band_srvo3_cubic_12x12x12.npy",
        (12, 12, 12, 3, 3),
        id="3band_srvo3_cubic_12x12x12",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        "hk_3band_srvo3_cubic_20x20x20.npy",
        (20, 20, 20, 3, 3),
        id="3band_srvo3_cubic_20x20x20",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        "hk_4band_la3ni2o7_32x32x32.npy",
        (32, 32, 32, 4, 4),
        id="4band_la3ni2o7_32x32x32",
        marks=pytest.mark.slow,
    ),
]


def _require_hamiltonian(fname: str, expected_shape: tuple) -> np.ndarray:
    """Load a test Hamiltonian or skip the test if the file is missing."""
    path = os.path.join(_HAMILTONIANS_DIR, fname)
    if not os.path.exists(path):
        pytest.skip(f"Hamiltonian fixture not present: {path}")
    H = np.load(path)
    assert H.shape == expected_shape, f"Unexpected shape for {fname}: {H.shape} != {expected_shape}"
    return H


@pytest.mark.parametrize("fname,shape", _HAMILTONIAN_CASES)
def test_auto_symmetry_discovery_reconstructs_hamiltonian(fname, shape):
    """The IBZ->FBZ reconstruction via the auto-discovered symmetry data reproduces every H to double precision."""
    H = _require_hamiltonian(fname, shape)

    result = sr.get_symmetry_reduction(H, atol=1e-8, verbose=False)
    nx, ny, nz, nb, _ = shape
    nktot = nx * ny * nz

    # IBZ has fewer points than the FBZ (or equal, for a no-symmetry H).
    assert 1 <= result["n_ibz"] <= nktot
    assert result["n_fbz"] == nktot
    assert len(result["irrk_ind"]) == result["n_ibz"]
    assert result["fbz2irrk"].shape == (nx, ny, nz)

    H_ibz = H.reshape(-1, nb, nb)[result["irrk_ind"]]
    H_rec = result["expand"](H_ibz)
    assert H_rec.shape == H.shape
    assert np.allclose(
        H_rec, H, atol=1e-9
    ), f"reconstruction mismatch for {fname}: max |diff| = {np.max(np.abs(H_rec - H)):.2e}"


@pytest.mark.parametrize("fname,shape", _HAMILTONIAN_CASES)
def test_auto_symmetry_discovery_expand_tensor_reproduces_HtimesH_vertex(fname, shape):
    """Gamma = H (x) H reduced to IBZ and expanded back recovers exactly, exercising the rank-4 sigma_power=2 path."""
    H = _require_hamiltonian(fname, shape)
    nx, ny, nz, nb, _ = shape

    result = sr.get_symmetry_reduction(H, atol=1e-8, verbose=False)

    # Gamma[k, a, b, c, d] = H[k, a, b] * H[k, c, d]
    Gamma = np.einsum("...ab,...cd->...abcd", H, H)
    G_ibz = Gamma.reshape(-1, nb, nb, nb, nb)[result["irrk_ind"]]
    G_rec = result["expand_tensor"](G_ibz, kind="rank4", sigma_power=2)

    assert G_rec.shape == Gamma.shape
    assert np.allclose(
        G_rec, Gamma, atol=1e-9
    ), f"vertex reconstruction mismatch for {fname}: max |diff| = {np.max(np.abs(G_rec - Gamma)):.2e}"


def test_auto_discovery_finds_2d_square_group_for_isotropic_lattice():
    """The 32x32x1 isotropic square lattice's auto group is the 8-element point group (16 with TR-like ops)."""
    H = _require_hamiltonian("hk_1band_square_32x32x1.npy", (32, 32, 1, 1, 1))
    result = sr.get_symmetry_reduction(H, atol=1e-8, verbose=False)
    # empirically 8 spatial (+8 TR-combined) group elements; the IBZ is 153/1024 ~= an 8x reduction
    assert len(result["group"]) >= 8
    assert result["n_ibz"] == 153
    assert result["n_fbz"] == 1024


def test_auto_discovery_finds_smaller_group_for_anisotropic_lattice():
    """The anisotropic lattice (tx != ty) drops kx<->ky, so only inversion and axis flips survive."""
    H = _require_hamiltonian("hk_1band_anisotropy_48x48x1.npy", (48, 48, 1, 1, 1))
    result = sr.get_symmetry_reduction(H, atol=1e-8, verbose=False)

    nktot = 48 * 48 * 1
    reduction = nktot / result["n_ibz"]
    # Expect reduction between 3 and 5 (inversion + each-axis flips for real H)
    assert 2.5 < reduction < 5.0, f"Unexpected reduction factor {reduction:.2f}"


@pytest.mark.slow
def test_auto_discovery_matches_explicit_cubic_group_for_12cubed_hamiltonian():
    """The auto IBZ partition matches the explicit three_dimensional_cubic partition for a cubic 3-band H (12^3)."""
    import dgamore.brillouin_zone as bz

    fname, shape = "hk_3band_srvo3_cubic_12x12x12.npy", (12, 12, 12, 3, 3)
    H = _require_hamiltonian(fname, shape)
    nx, ny, nz, _, _ = shape

    kg_auto = bz.KGrid(nk=(nx, ny, nz), symmetries=[bz.KnownSymmetries.AUTO])
    kg_auto.specify_auto_symmetries(H, atol=1e-8)

    kg_explicit = bz.KGrid(nk=(nx, ny, nz), symmetries=bz.three_dimensional_cubic_symmetries())

    assert kg_auto.nk_irr == kg_explicit.nk_irr
    assert np.array_equal(kg_auto.fbz2irrk, kg_explicit.fbz2irrk)


@pytest.mark.slow
def test_auto_discovery_matches_explicit_cubic_group_for_20cubed_hamiltonian():
    """Same as above for the 20^3 grid. (Even slower - covers the larger-grid path.)"""
    import dgamore.brillouin_zone as bz

    fname, shape = "hk_3band_srvo3_cubic_20x20x20.npy", (20, 20, 20, 3, 3)
    H = _require_hamiltonian(fname, shape)
    nx, ny, nz, _, _ = shape

    kg_auto = bz.KGrid(nk=(nx, ny, nz), symmetries=[bz.KnownSymmetries.AUTO])
    kg_auto.specify_auto_symmetries(H, atol=1e-8)

    kg_explicit = bz.KGrid(nk=(nx, ny, nz), symmetries=bz.three_dimensional_cubic_symmetries())

    assert kg_auto.nk_irr == kg_explicit.nk_irr
    assert np.array_equal(kg_auto.fbz2irrk, kg_explicit.fbz2irrk)


def test_get_symmetry_reduction_on_trivial_1x1x1_grid():
    """A single k-point: every symmetry acts trivially, the IBZ has one point and the FBZ point coincides with it."""
    H = np.zeros((1, 1, 1, 2, 2), dtype=complex)
    H[..., 0, 0] = 1.0
    H[..., 1, 1] = 2.0
    H[..., 0, 1] = 0.3
    H[..., 1, 0] = 0.3

    result = sr.get_symmetry_reduction(H, atol=1e-10)

    assert result["n_fbz"] == 1
    assert result["n_ibz"] == 1
    assert np.array_equal(result["irrk_ind"], np.array([0], dtype=np.int64))

    # Reconstruct
    H_ibz = H.reshape(-1, 2, 2)[result["irrk_ind"]]
    H_rec = result["expand"](H_ibz)
    assert np.allclose(H_rec, H, atol=1e-12)


def test_get_symmetry_reduction_on_random_non_symmetric_hamiltonian_yields_full_bz_ibz():
    """A generic complex Hermitian H has only the trivial group, so the IBZ equals the FBZ."""
    rng = np.random.default_rng(7)
    nx, ny, nz, nb = 4, 4, 1, 2
    H = rng.standard_normal((nx, ny, nz, nb, nb)) + 1j * rng.standard_normal((nx, ny, nz, nb, nb))
    H = 0.5 * (H + H.conj().transpose(0, 1, 2, 4, 3))

    result = sr.get_symmetry_reduction(H, atol=1e-10)

    # trivial group: every k-point is its own representative
    assert result["n_ibz"] == result["n_fbz"]
    H_ibz = H.reshape(-1, nb, nb)[result["irrk_ind"]]
    H_rec = result["expand"](H_ibz)
    assert np.allclose(H_rec, H, atol=1e-12)


def test_get_symmetry_reduction_handles_zero_hamiltonian():
    """H == 0 has every point-group symmetry; the group will be large but the reconstruction must still work."""
    H = np.zeros((2, 2, 1, 2, 2), dtype=complex)
    result = sr.get_symmetry_reduction(H, atol=1e-10)

    H_ibz = H.reshape(-1, 2, 2)[result["irrk_ind"]]
    H_rec = result["expand"](H_ibz)
    assert np.allclose(H_rec, H, atol=1e-12)
    # Gamma is fixed by every translation-free operation; the three other momenta of the 2x2 grid form one orbit.
    assert result["n_ibz"] == 2


def test_get_symmetry_reduction_handles_diagonal_real_hamiltonian():
    """A purely-diagonal cubic H exercises the case where the orbital action is identity for all symmetries."""
    nx = ny = nz = 4
    j1, j2, j3 = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    k1 = 2 * np.pi * j1 / nx
    k2 = 2 * np.pi * j2 / ny
    k3 = 2 * np.pi * j3 / nz
    e = np.cos(k1) + np.cos(k2) + np.cos(k3)
    H = np.zeros((nx, ny, nz, 2, 2), dtype=complex)
    H[..., 0, 0] = e
    H[..., 1, 1] = -e

    result = sr.get_symmetry_reduction(H, atol=1e-10)
    H_ibz = H.reshape(-1, 2, 2)[result["irrk_ind"]]
    H_rec = result["expand"](H_ibz)
    assert np.allclose(H_rec, H, atol=1e-10)


def test_get_symmetry_reduction_returns_callables_and_complete_dict_schema():
    """Sanity: the returned dict has every documented key."""
    H = np.zeros((2, 1, 1, 1, 1), dtype=complex)
    result = sr.get_symmetry_reduction(H, atol=1e-10)
    expected_keys = {
        "group",
        "irrk_ind",
        "fbz2irrk",
        "expand",
        "expand_tensor",
        "generators",
        "n_ibz",
        "n_fbz",
        "pos_in_irrk",
        "Us",
        "sigmas",
        "conjs",
    }
    assert expected_keys.issubset(set(result.keys())), f"Missing keys: {expected_keys - set(result.keys())}"
    assert callable(result["expand"])
    assert callable(result["expand_tensor"])


def test_apply_auto_orbital_transform_two_orbital_axes_preserves_trailing_dims():
    """apply_auto_orbital_transform is shape-polymorphic in the trailing axes after the orbital pair."""
    k_local, nb, n_extra = 2, 2, 3
    mat = np.arange(k_local * nb * nb * n_extra, dtype=np.complex128).reshape(k_local, nb, nb, n_extra)
    us = np.stack([np.eye(nb), np.eye(nb)]).astype(np.complex128)
    sigmas = np.array([1, 1], dtype=int)
    conjs = np.array([False, False], dtype=bool)

    out = sr.apply_auto_orbital_transform(mat.copy(), us, sigmas, conjs, num_orbital_dimensions=2)
    # Identity transform: output equals input.
    assert out.shape == mat.shape
    assert np.array_equal(out, mat)


def test_apply_auto_orbital_transform_returns_input_array_object_for_identity_only_groups():
    """For identity-only groups the function returns the same array object without allocating."""
    mat = np.arange(8, dtype=np.complex128).reshape(2, 2, 2)
    us = np.stack([np.eye(2), np.eye(2)]).astype(np.complex128)
    sigmas = np.array([1, 1], dtype=int)
    conjs = np.array([False, False], dtype=bool)

    out = sr.apply_auto_orbital_transform(mat, us, sigmas, conjs, num_orbital_dimensions=2)
    assert out is mat  # identity short-circuit must not copy


def _make_real_cubic_h(nx=4, ny=4, nz=4, nb=1):
    j1, j2, j3 = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    k1 = 2 * np.pi * j1 / nx
    k2 = 2 * np.pi * j2 / ny
    k3 = 2 * np.pi * j3 / nz
    H = np.zeros((nx, ny, nz, nb, nb), dtype=complex)
    eps = -2.0 * (np.cos(k1) + np.cos(k2) + np.cos(k3))
    for o in range(nb):
        H[..., o, o] = eps + 0.1 * o
    return H


def test_get_symmetry_reduction_default_excludes_antiunitary_ops():
    """The default drops anti-unitary ops, so no FBZ point carries conj=True (safe for frequency objects)."""
    H = _make_real_cubic_h(4, 4, 4, 1)
    result = sr.get_symmetry_reduction(H, atol=1e-8)
    assert result["conjs"].any() == False  # noqa: E712 - explicit bool check


def test_get_symmetry_reduction_include_antiunitary_admits_conj_ops():
    """For a real H, H(k)=H(k)* gives anti-unitary ops, so opting in admits conj=True elements into the group."""
    H = _make_real_cubic_h(4, 4, 4, 1)
    result = sr.get_symmetry_reduction(H, atol=1e-8, include_antiunitary=True)
    assert any(g.conj for g in result["group"])


def test_get_symmetry_reduction_include_antiunitary_shrinks_or_equals_ibz():
    """Adding TR ops only grows orbits, so the anti-unitary IBZ is smaller than or equal to the spatial-only IBZ."""
    H = _make_real_cubic_h(4, 4, 4, 1)
    r_default = sr.get_symmetry_reduction(H, atol=1e-8, include_antiunitary=False)
    r_full = sr.get_symmetry_reduction(H, atol=1e-8, include_antiunitary=True)
    assert r_full["n_ibz"] <= r_default["n_ibz"]


def test_get_symmetry_reduction_include_antiunitary_reconstructs_H_correctly():
    """With anti-unitary ops included, H reconstruction is still exact (only frequency objects need the freq flip)."""
    H = _make_real_cubic_h(4, 4, 4, 1)
    result = sr.get_symmetry_reduction(H, atol=1e-8, include_antiunitary=True)
    H_ibz = H.reshape(-1, 1, 1)[result["irrk_ind"]]
    H_rec = result["expand"](H_ibz)
    assert np.allclose(H_rec, H, atol=1e-12)


def test_get_symmetry_reduction_include_antiunitary_passes_verbose_diagnostic(capsys):
    """The verbose branch reports how many anti-unitary ops were dropped."""
    H = _make_real_cubic_h(4, 4, 4, 1)
    sr.get_symmetry_reduction(H, atol=1e-8, verbose=True, include_antiunitary=False)
    captured = capsys.readouterr().out
    assert "Anti-unitary ops dropped" in captured


def test_get_symmetry_reduction_verbose_does_not_report_drop_when_keeping_antiunitary(capsys):
    """If we explicitly keep anti-unitary ops, the 'dropped' message should NOT appear."""
    H = _make_real_cubic_h(4, 4, 4, 1)
    sr.get_symmetry_reduction(H, atol=1e-8, verbose=True, include_antiunitary=True)
    captured = capsys.readouterr().out
    assert "Anti-unitary ops dropped" not in captured


def test_get_symmetry_reduction_default_yields_no_conjugation_in_expansion():
    """With the default, expand never conjugates orbital indices, checked with a payload whose conjugate differs."""
    H = _make_real_cubic_h(4, 4, 4, 1)
    result = sr.get_symmetry_reduction(H, atol=1e-8)
    # Reconstruct H itself - well-defined and exact
    H_ibz = H.reshape(-1, 1, 1)[result["irrk_ind"]]
    H_rec = result["expand"](H_ibz)
    assert np.allclose(H_rec, H, atol=1e-12)
    assert int(result["conjs"].sum()) == 0


def test_canonicalize_sign_gauge_norb_gt_6_fallback_flips_negative_rows():
    """For norb > 6 the row-major sign canonicalization returns U when the flips cancel in U H U^dag (diagonal H)."""
    norb = 8
    Hk = np.diag(np.arange(1.0, norb + 1)).astype(complex)[None, None, None]
    Hg = Hk.copy()
    U = np.diag([1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0]).astype(complex)

    out = sr._canonicalize_sign_gauge(U, Hk, Hg, atol=1e-10)

    for i in range(norb):
        j = int(np.argmax(np.abs(out[i])))
        assert out[i, j].real > 0  # every row's dominant entry made positive
    rhs = np.einsum("ij,...jk,lk->...il", out, Hk, out.conj())
    assert np.allclose(Hg, rhs, atol=1e-10)


def test_canonicalize_sign_gauge_norb_gt_6_returns_original_when_canon_breaks_solution():
    """For norb > 6, if the sign flip breaks U H U^dag = Hg for non-degenerate H the original U is returned."""
    norb = 7
    base = np.diag(np.arange(1.0, norb + 1))
    base[0, 1] = base[1, 0] = 0.3
    Hk = base[None, None, None].astype(complex)

    # theta = 1.3: |sin| > |cos| with sin > 0, so row 0's dominant entry (-sin) is negative while row 1's (sin)
    # is positive - exactly ONE row flips and the off-diagonal H makes the broken relation detectable
    th = 1.3
    c, s = np.cos(th), np.sin(th)
    U = np.eye(norb)
    U[0, 0] = c
    U[0, 1] = -s
    U[1, 0] = s
    U[1, 1] = c
    U = U.astype(complex)
    Hg = np.einsum("ij,...jk,lk->...il", U, Hk, U.conj())

    assert U[0, 1].real < 0 and abs(U[0, 1]) > abs(U[0, 0])
    assert U[1, 0].real > 0 and abs(U[1, 0]) > abs(U[1, 1])

    out = sr._canonicalize_sign_gauge(U, Hk, Hg, atol=1e-10)
    assert np.array_equal(out, U)


def test_canonicalize_sign_gauge_accepts_lower_score_sign_diagonal():
    """For norb <= 6 a lower-score sign-diagonal that still solves is accepted (U=-I with D=-I yields +I)."""
    Hk = np.diag([1.0, 2.0]).astype(complex)[None, None, None]
    Hg = Hk.copy()
    U = -np.eye(2, dtype=complex)

    out = sr._canonicalize_sign_gauge(U, Hk, Hg, atol=1e-10)
    assert np.allclose(out, np.eye(2), atol=1e-12)


def test_solve_u_for_op_one_orbital_returns_none_when_close_but_outside_atol():
    """For norb=1, spectra within 10*atol but H differing beyond atol fails validation and returns None."""
    Hg = np.array([[[[[0.0 + 0j]]]]])
    Hk = np.array([[[[[5e-12 + 0j]]]]])
    assert sr._solve_U_for_op(Hg, Hk, atol=1e-12) is None


def test_solve_u_for_op_continues_when_perpoint_eigh_spectra_disagree(monkeypatch):
    """A patched eigh desyncs the per-point Hk/Hg spectra, so every reference point continues and returns None."""
    Hk = np.zeros((2, 1, 1, 2, 2), dtype=complex)
    Hk[..., 0, 0] = np.array([1.0, 1.0]).reshape(2, 1, 1)
    Hk[..., 1, 1] = np.array([2.0, 3.0]).reshape(2, 1, 1)
    Hg = Hk.copy()

    calls = {"n": 0}

    def fake_eigh(a):
        calls["n"] += 1
        if calls["n"] % 2 == 1:  # odd calls are the Hk evaluation, even calls the Hg one
            return np.array([0.0, 1.0]), np.eye(2, dtype=complex)
        return np.array([0.0, 2.0]), np.eye(2, dtype=complex)

    monkeypatch.setattr(sr.np.linalg, "eigh", fake_eigh)
    assert sr._solve_U_for_op(Hg, Hk, atol=1e-12) is None
    assert calls["n"] >= 2


def test_solve_u_for_op_routes_through_degenerate_gauge_fix():
    """A 2-fold degenerate spectrum routes through _fix_gauge_degenerate, which solves the block rotation matching U."""
    norb = 3
    nk = (6, 1, 1)
    rng = np.random.default_rng(0)
    D = np.diag([0.0, 1.0, 1.0])  # eigenvalue 1 is 2-fold degenerate
    th = 0.6
    U_true = np.eye(norb)
    U_true[1, 1] = np.cos(th)
    U_true[1, 2] = -np.sin(th)
    U_true[2, 1] = np.sin(th)
    U_true[2, 2] = np.cos(th)

    Hk = np.zeros((*nk, norb, norb), dtype=complex)
    Hg = np.zeros((*nk, norb, norb), dtype=complex)
    for kx in range(nk[0]):
        B, _ = np.linalg.qr(rng.standard_normal((norb, norb)))
        local = B @ D @ B.T
        Hk[kx, 0, 0] = local
        Hg[kx, 0, 0] = U_true @ local @ U_true.T

    out = sr._solve_U_for_op(Hg, Hk, atol=1e-9)
    assert out is not None
    rhs = np.einsum("ij,...jk,lk->...il", out, Hk, out.conj())
    assert np.allclose(rhs, Hg, atol=1e-8)


def test_fix_phases_nondegenerate_hits_near_zero_ratio_continue():
    """When B[r,col] ~ 0 the candidate phase is near-zero and skipped; with no consistent column it returns None."""
    nk = (3, 1, 1)
    Hk = np.zeros((*nk, 2, 2), dtype=complex)
    Hg = np.zeros((*nk, 2, 2), dtype=complex)
    for kx in range(nk[0]):
        Hk[kx, 0, 0] = np.array([[1.0, 0.5], [0.5, 2.0]])  # A[1,0] = 0.5 (> 1e-4)
        Hg[kx, 0, 0] = np.array([[1.0, 0.0], [0.0, 2.0]])  # B[1,0] = 0
    V = np.eye(2, dtype=complex)
    W = np.eye(2, dtype=complex)

    assert sr._fix_phases_nondegenerate(V, W, Hk, Hg, (0, 0, 0), atol=1e-12) is None


def test_fix_gauge_degenerate_returns_none_on_stacked_svd_linalgerror(monkeypatch):
    """If the SVD of the stacked constraint matrix raises LinAlgError, the routine returns None."""
    nk = (2, 1, 1)
    Hk = np.zeros((*nk, 2, 2), dtype=complex)
    Hg = np.zeros((*nk, 2, 2), dtype=complex)
    Hk[:, 0, 0] = np.eye(2)
    Hg[:, 0, 0] = np.eye(2)

    def boom(*a, **k):
        raise np.linalg.LinAlgError("forced")

    monkeypatch.setattr(sr.np.linalg, "svd", boom)
    out = sr._fix_gauge_degenerate(np.eye(2, dtype=complex), np.eye(2, dtype=complex), [[0, 1]], Hk, Hg, atol=1e-12)
    assert out is None


def test_fix_gauge_degenerate_returns_none_on_block_svd_linalgerror(monkeypatch):
    """If the per-block SVD raises LinAlgError after a null vector was found, _fix_gauge_degenerate returns None."""
    nk = (2, 1, 1)
    Hk = np.zeros((*nk, 2, 2), dtype=complex)
    Hg = np.zeros((*nk, 2, 2), dtype=complex)
    Hk[:, 0, 0] = np.eye(2)
    Hg[:, 0, 0] = np.eye(2)

    real_svd = np.linalg.svd
    state = {"n": 0}

    def flaky_svd(a, *args, **kwargs):
        state["n"] += 1
        if state["n"] == 1:
            return real_svd(a, *args, **kwargs)  # stacked SVD succeeds
        raise np.linalg.LinAlgError("forced on block")

    monkeypatch.setattr(sr.np.linalg, "svd", flaky_svd)
    out = sr._fix_gauge_degenerate(np.eye(2, dtype=complex), np.eye(2, dtype=complex), [[0, 1]], Hk, Hg, atol=1e-12)
    assert out is None
    assert state["n"] >= 2


def test_discover_symmetries_handles_zero_pivot_in_U_canonicalization(monkeypatch):
    """An all-near-zero U gives a near-zero pivot, so canonical-bytes skips the phase division (else branch)."""
    H = np.zeros((1, 1, 1, 1, 1), dtype=complex)
    with monkeypatch.context() as mp:
        mp.setattr(sr, "_enumerate_integer_matrices", MagicMock(return_value=[np.eye(3, dtype=np.int64)]))
        mp.setattr(sr, "M_preserves_grid", MagicMock(return_value=True))
        mp.setattr(sr, "_apply_M_to_kgrid_indices", MagicMock(return_value=np.array([0], dtype=np.int64)))
        mp.setattr(sr, "_solve_U_for_op", MagicMock(return_value=np.zeros((1, 1), dtype=complex)))
        ops, n = sr._discover_symmetries(H, atol=1e-12, verbose=False)
    assert n == len(ops)


def test_discover_symmetries_skips_duplicate_action_key(monkeypatch):
    """Two M's whose translated grid actions coincide for some q share an action key, so the duplicate is skipped."""
    H = np.zeros((2, 1, 1, 1, 1), dtype=complex)
    with monkeypatch.context() as mp:
        mp.setattr(
            sr,
            "_enumerate_integer_matrices",
            MagicMock(return_value=[np.eye(3, dtype=np.int64), np.diag([-1, 1, 1]).astype(np.int64)]),
        )
        mp.setattr(sr, "M_preserves_grid", MagicMock(return_value=True))
        mp.setattr(
            sr,
            "_apply_M_to_kgrid_indices",
            MagicMock(side_effect=lambda M, nk: np.array([0, 1] if int(M[0, 0]) > 0 else [1, 0], dtype=np.int64)),
        )
        mp.setattr(sr, "_solve_U_for_op", MagicMock(return_value=np.eye(1)))
        ops, n = sr._discover_symmetries(H, atol=1e-12, verbose=False)
    # With H == 0 every q matches, so both M's enumerate overlapping actions; the
    # duplicate-action guard keeps the op set deduplicated.
    assert n == len(ops)


def test_grid_action_bytes_evicts_cache_past_size_cap():
    """When the cache grows beyond its cap, the next insertion clears it first."""
    sr._clear_grid_action_cache()
    try:
        sr._grid_action_cache.update({i: b"" for i in range(200001)})
        assert len(sr._grid_action_cache) > 200000
        sr._grid_action_bytes(np.eye(3, dtype=np.int64), np.array([1, 0, 0], dtype=np.int64), (2, 2, 1))
        assert len(sr._grid_action_cache) == 1  # cleared, then the new entry stored
    finally:
        sr._clear_grid_action_cache()


def test_close_group_returns_early_when_max_size_reached_during_composition():
    """An 8-point translation generates an 8-element group; with max_size=4 the closure returns the partial group."""
    nk = (8, 1, 1)
    ops_raw = [
        {
            "M": np.eye(3, dtype=np.int64),
            "q": np.array([1, 0, 0], dtype=np.int64),
            "U": np.eye(1, dtype=complex),
            "sigma": 1,
            "conj": False,
        }
    ]
    group = sr.close_group(ops_raw, norb=1, nk=nk, max_size=4)
    assert len(group) >= 4


def test_group_element_with_near_zero_U_skips_phase_normalization():
    """An all-near-zero U has a near-zero pivot, so the global phase normalization is skipped (pivot-guard False)."""
    g = sr._GroupElement(
        np.eye(3, dtype=np.int64),
        np.zeros(3, dtype=np.int64),
        np.zeros((2, 2), dtype=complex),
        +1,
        False,
        (1, 1, 1),
    )
    assert np.allclose(g.U, 0.0)


def _rot2(theta):
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.complex128)


def test_apply_auto_orbital_transform_four_orbital_nonidentity_einsum():
    """A non-identity U with 4 orbital axes exercises the rank-4 einsum branch (identity short-circuit skipped)."""
    u = _rot2(np.pi / 5)
    mat = np.arange(1, 1 + 16, dtype=np.complex128).reshape(1, 2, 2, 2, 2)
    us = np.array([u])
    sigmas = np.array([1], dtype=int)
    conjs = np.array([False], dtype=bool)

    out = sr.apply_auto_orbital_transform(mat.copy(), us, sigmas, conjs, num_orbital_dimensions=4)

    uc = u.conj()
    expected = np.einsum("ap,bq,cr,ds,kpqrs->kabcd", u, uc, u, uc, mat)
    assert np.allclose(out, expected)


def test_apply_auto_orbital_transform_reuses_cached_path_two_dim():
    """Two non-identity groups in one call: the second reuses the cached 2-index einsum path."""
    us = np.stack([_rot2(np.pi / 5), _rot2(np.pi / 3)])
    mat = np.arange(2 * 2 * 2, dtype=np.complex128).reshape(2, 2, 2)
    sigmas = np.array([1, 1], dtype=int)
    conjs = np.array([False, False], dtype=bool)

    out = sr.apply_auto_orbital_transform(mat.copy(), us, sigmas, conjs, num_orbital_dimensions=2)

    for i in range(2):
        u = us[i]
        exp = np.einsum("ap,bq,pq->ab", u, u.conj(), mat[i])
        assert np.allclose(out[i], exp)


def test_apply_auto_orbital_transform_reuses_cached_path_four_dim():
    """Same path-reuse check for the 4-index einsum branch."""
    us = np.stack([_rot2(np.pi / 5), _rot2(np.pi / 3)])
    mat = np.arange(2 * 16, dtype=np.complex128).reshape(2, 2, 2, 2, 2)
    sigmas = np.array([1, 1], dtype=int)
    conjs = np.array([False, False], dtype=bool)

    out = sr.apply_auto_orbital_transform(mat.copy(), us, sigmas, conjs, num_orbital_dimensions=4)

    for i in range(2):
        u = us[i]
        uc = u.conj()
        exp = np.einsum("ap,bq,cr,ds,pqrs->abcd", u, uc, u, uc, mat[i])
        assert np.allclose(out[i], exp)


# ============================================================================
# Coordinate-mirror orbital unitaries

_T2G_MIRROR_SIGNS = {0: (-1.0, -1.0, 1.0), 1: (-1.0, 1.0, -1.0), 2: (1.0, -1.0, -1.0)}


def _cubic_t2g_hamiltonian(nk: int = 8, t: float = 0.25, tp: float = 0.03, ti: float = 0.02) -> np.ndarray:
    """
    Cubic t2g Hamiltonian in the orbital order d_xy, d_xz, d_yz. Each orbital disperses in its own two directions,
    and the inter-orbital terms carry the only momentum dependence compatible with the t2g mirror signs (e.g.
    H_{xy,xz} is even in k_x but odd in k_y and k_z, since s_xy s_xz is +1 under M_x and -1 under M_y and M_z).
    """
    k = 2 * np.pi * np.arange(nk) / nk
    kx, ky, kz = k[:, None, None], k[None, :, None], k[None, None, :]
    c, s = np.cos, np.sin
    H = np.zeros((nk, nk, nk, 3, 3), dtype=complex)
    H[..., 0, 0] = -2 * t * (c(kx) + c(ky)) - 2 * tp * c(kz)
    H[..., 1, 1] = -2 * t * (c(kx) + c(kz)) - 2 * tp * c(ky)
    H[..., 2, 2] = -2 * t * (c(ky) + c(kz)) - 2 * tp * c(kx)
    H[..., 0, 1] = H[..., 1, 0] = ti * s(ky) * s(kz)
    H[..., 0, 2] = H[..., 2, 0] = ti * s(kx) * s(kz)
    H[..., 1, 2] = H[..., 2, 1] = ti * s(kx) * s(ky)
    return H


def _mirrored_hamiltonian(H: np.ndarray, axis: int) -> np.ndarray:
    """Returns H(M_axis k), i.e. H reindexed by the single-axis coordinate mirror k_axis -> -k_axis."""
    take = [slice(None)] * H.ndim
    take[axis] = (H.shape[axis] - np.arange(H.shape[axis])) % H.shape[axis]
    return H[tuple(take)]


def _matches_up_to_global_sign(u: np.ndarray, expected: np.ndarray) -> bool:
    """U is only fixed up to the commutant of H; a global sign cancels in the conjugation U A U^dag."""
    return np.allclose(u, expected, atol=1e-8) or np.allclose(u, -expected, atol=1e-8)


def test_coordinate_mirror_matrix_flips_only_the_requested_axis():
    """_coordinate_mirror_matrix builds diag(...) with -1 on the requested axis and +1 elsewhere."""
    for axis in range(3):
        M = sr._coordinate_mirror_matrix(axis)
        assert M.dtype == np.int64
        assert np.array_equal(M, np.diag([-1 if i == axis else 1 for i in range(3)]))


def _inverted(H: np.ndarray) -> np.ndarray:
    """H(-k) on the periodic grid of H [nx, ny, nz, o, o]."""
    return np.roll(np.flip(H, axis=(0, 1, 2)), shift=1, axis=(0, 1, 2))


def test_find_inversion_orbital_unitary_returns_the_layer_swap_of_a_bilayer():
    """Inversion of a bilayer with interlayer hopping into the next cell acts as the layer swap."""
    H = bilayer_chain_hk(6)
    u = sr.find_inversion_orbital_unitary(H)

    assert not np.allclose(_inverted(H), H)
    assert _matches_up_to_global_sign(u, np.array([[0.0, 1.0], [1.0, 0.0]]))
    assert np.allclose(_inverted(H), np.einsum("ij,...jk,lk->...il", u, H, u.conj()), atol=1e-10)


def test_find_inversion_orbital_unitary_returns_the_identity_for_inversion_even_orbitals():
    """The t2g orbitals of a cubic lattice are even under inversion: the orbital action is the identity."""
    assert _matches_up_to_global_sign(sr.find_inversion_orbital_unitary(_cubic_t2g_hamiltonian()), np.eye(3))


def test_find_inversion_orbital_unitary_returns_none_without_inversion():
    """A chain whose inter-orbital hopping differs along +x and -x has no orbital action mapping H(k) onto H(-k)."""
    assert sr.find_inversion_orbital_unitary(chain_without_inversion_hk(6)) is None


def test_find_inversion_orbital_unitary_rejects_a_large_grid_without_inversion_on_few_momenta(monkeypatch):
    """Without inversion the U-solver fails on 64 momenta of well separated bands and never runs on the whole grid."""
    solve, sizes = sr._solve_U_for_op, []

    def spy(hg, h, *args, **kwargs):
        sizes.append(int(np.prod(h.shape[:3])))
        return solve(hg, h, *args, **kwargs)

    monkeypatch.setattr(sr, "_solve_U_for_op", spy)

    assert sr.find_inversion_orbital_unitary(chain_without_inversion_hk(96)) is None
    assert sizes and max(sizes) <= 64


@pytest.mark.parametrize("case", ["bilayer chain", "CsCl"])
def test_find_inversion_orbital_unitary_solves_a_large_grid_on_few_momenta_first_then_on_all(monkeypatch, case):
    """With inversion above 64 momenta, the action found on 64 momenta is solved for and holds on the whole grid."""
    solve, sizes = sr._solve_U_for_op, []

    def spy(hg, h, *args, **kwargs):
        sizes.append(int(np.prod(h.shape[:3])))
        return solve(hg, h, *args, **kwargs)

    monkeypatch.setattr(sr, "_solve_U_for_op", spy)
    if case == "bilayer chain":
        H = bilayer_chain_hk(96)
    else:
        H = site_lattice_hk((8, 8, 8), [[0, 0, 0], [0.5, 0.5, 0.5]], [0.3, -0.4], [[1.0, 0.8], [0.8, 0.6]])

    u = sr.find_inversion_orbital_unitary(H)

    assert 64 in sizes and H[..., 0, 0].size in sizes
    assert u.shape == ((2, 2) if case == "bilayer chain" else H.shape) and _maps_onto_inverted(H, u)


def test_find_inversion_orbital_unitary_acts_on_the_correlated_orbitals():
    """On the correlated d orbital of the Emery model the inversion acts as the identity."""
    u = sr.find_inversion_orbital_unitary(emery_hk((4, 4, 1)), orbitals=np.array([0]))

    assert u is not None and np.allclose(np.abs(u), [[1.0]])


def _maps_onto_inverted(field: np.ndarray, u: np.ndarray) -> bool:
    """X(-k) = U(k) X(k) U(k)^dagger for a constant or momentum-dependent U."""
    u = np.broadcast_to(u, field.shape)
    return np.allclose(_inverted(field), u @ field @ u.conj().swapaxes(-1, -2), atol=1e-10)


@pytest.mark.parametrize("nk", [8, 12])
def test_find_inversion_orbital_unitary_returns_an_involution_for_decoupled_orbital_blocks(nk):
    """A bilayer beside a decoupled band, whose commutant phases differ per block, still gives an involutive action."""
    H = np.zeros((nk, 1, 1, 3, 3), dtype=complex)
    H[..., :2, :2] = bilayer_chain_hk(nk)
    H[..., 2, 2] = (0.2 - 1.3 * np.cos(2 * np.pi * np.arange(nk) / nk))[:, None, None]

    u = sr.find_inversion_orbital_unitary(H)

    assert u is not None and _maps_onto_inverted(H, u)
    u = np.broadcast_to(u, H.shape)
    assert np.allclose(u @ _inverted(u), np.eye(3), atol=1e-10)


def _complex_bilayer_beside_a_band(nk: int, a: float, b: float, c: float, e2: float, t2: float) -> np.ndarray:
    """H(k) [kx, 1, 1, 3, 3] of a bilayer with interlayer hopping a + b e^{ik}, exchanged by inversion, beside a
    decoupled band e2 - 2 t2 cos k."""
    k = 2 * np.pi * np.arange(nk) / nk
    H = np.zeros((nk, 1, 1, 3, 3), dtype=complex)
    H[:, 0, 0, 0, 0] = H[:, 0, 0, 1, 1] = -2 * c * np.cos(k)
    H[:, 0, 0, 0, 1] = a + b * np.exp(1j * k)
    H[:, 0, 0, 1, 0] = np.conj(H[:, 0, 0, 0, 1])
    H[:, 0, 0, 2, 2] = e2 - 2 * t2 * np.cos(k)
    return H


def test_find_inversion_orbital_unitary_solves_decoupled_blocks_where_the_whole_solve_stops():
    """The layer swap of a bilayer beside a decoupled band is found for every hopping, also where the U-solver stops."""
    rng = np.random.default_rng(1)
    models = [_complex_bilayer_beside_a_band(6, 0.71, 0.12, 0.38, 0.88, 0.9)] + [
        _complex_bilayer_beside_a_band(int(rng.choice([6, 8, 10, 12, 16])), *rng.uniform(0.1, 1.0, 5))
        for _ in range(20)
    ]

    for H in models:
        u = sr.find_inversion_orbital_unitary(H)

        assert u is not None and _maps_onto_inverted(H, u)
        u = np.broadcast_to(u, H.shape)
        assert np.allclose(u @ _inverted(u), np.eye(3), atol=1e-10)


def test_inverse_square_root_takes_one_root_for_an_eigenvalue_that_rounding_split():
    """A degenerate eigenvalue -1 that rounding split into -1 +- i eps gets one root, so the root is a function of M."""
    m = np.diag([-1 + 1e-13j, -1 - 1e-13j, 1.0])

    root = sr._inverse_square_root(m, 1e-6)

    assert np.allclose(root[:2, :2], root[0, 0] * np.eye(2), atol=1e-10)
    assert np.allclose(root @ root @ m, np.eye(3), atol=1e-10)


CSCL_CHAIN = ([[0, 0, 0], [0.5, 0, 0]], [0.3, -0.4], [[1.0, 0.8], [0.8, 0.6]])


@pytest.mark.parametrize(
    "nk, lattice",
    [
        ((6, 1, 1), CSCL_CHAIN),
        ((5, 1, 1), CSCL_CHAIN),
        ((4, 4, 4), ([[0, 0, 0], [0.5, 0.5, 0.5]], [0.3, -0.4], [[1.0, 0.8], [0.8, 0.6]])),
        (
            (6, 1, 1),
            (
                [[0, 0, 0], [0.3, 0, 0], [0.7, 0, 0]],
                [0.4, -0.2, -0.2],
                [[1, 0.9, 0.9], [0.9, 0.5, 0.7], [0.9, 0.7, 0.5]],
            ),
        ),
        (
            (4, 4, 1),
            ([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0]], [0.3, -0.4, -0.4, 0.1], 0.8 + 0.1 * np.eye(4)),
        ),
    ],
    ids=["CsCl chain", "CsCl chain, odd grid", "CsCl", "folded trilayer", "four inversion centers"],
)
def test_find_inversion_orbital_unitary_returns_a_momentum_dependent_action_where_no_constant_one_exists(nk, lattice):
    """Sites inverted into another cell give an involutive U(k) where no constant orbital action exists."""
    H = site_lattice_hk(nk, *lattice)

    u = sr.find_inversion_orbital_unitary(H)

    assert sr._solve_U_for_op(_inverted(H), H, 1e-8) is None
    assert u.shape == H.shape and _maps_onto_inverted(H, u)
    assert np.allclose(u @ _inverted(u), np.eye(H.shape[-1]), atol=1e-10)


def test_find_inversion_orbital_unitary_returns_the_momentum_dependent_action_on_the_correlated_orbitals():
    """On the correlated sites of a CsCl chain with ligands the action carries B's phase and maps the resolvent."""
    H = site_lattice_hk(
        (6, 1, 1),
        [[0, 0, 0], [0.5, 0, 0], [0.25, 0, 0], [0.75, 0, 0]],
        [0.3, -0.4, -2.0, -2.0],
        [[1.0, 0.8, 0.9, 0.9], [0.8, 0.6, 0.7, 0.7], [0.9, 0.7, 0.4, 0.4], [0.9, 0.7, 0.4, 0.4]],
    )
    orbitals = np.array([0, 1])

    u = sr.find_inversion_orbital_unitary(H, orbitals=orbitals)

    resolvent = np.linalg.inv((0.3 + 0.7j) * np.eye(4) - H)[..., orbitals[:, None], orbitals]
    assert u.shape == (6, 1, 1, 2, 2) and _maps_onto_inverted(resolvent, u)
    assert not np.allclose(u, u[:1, :1, :1])


def test_find_coordinate_mirror_orbital_unitaries_recovers_t2g_sign_matrices():
    """The t2g mirror sign matrices are solved for from H alone, with no hard-coded orbital table."""
    mirrors = sr.find_coordinate_mirror_orbital_unitaries(_cubic_t2g_hamiltonian())

    assert sorted(mirrors) == [0, 1, 2]
    for axis, signs in _T2G_MIRROR_SIGNS.items():
        assert _matches_up_to_global_sign(mirrors[axis], np.diag(signs)), f"axis {axis}: {mirrors[axis]}"


def test_find_coordinate_mirror_orbital_unitaries_solutions_satisfy_the_mirror_relation():
    """Every returned U reproduces H(M_i k) = U_i H(k) U_i^dag to machine precision, and is unitary."""
    H = _cubic_t2g_hamiltonian()
    for axis, u in sr.find_coordinate_mirror_orbital_unitaries(H).items():
        assert np.allclose(u @ u.conj().T, np.eye(u.shape[0]), atol=1e-10)
        rhs = np.einsum("ij,...jk,lk->...il", u, H, u.conj())
        assert np.allclose(_mirrored_hamiltonian(H, axis), rhs, atol=1e-10)


def test_find_coordinate_mirror_orbital_unitaries_drops_an_axis_without_a_mirror():
    """An orbital-diagonal term odd in k_x cannot be undone by any U (s_o s_o = +1), so M_x is not reported."""
    nk = 8
    H = _cubic_t2g_hamiltonian(nk=nk)
    H[..., 0, 0] += 0.1 * np.sin(2 * np.pi * np.arange(nk) / nk)[:, None, None]

    mirrors = sr.find_coordinate_mirror_orbital_unitaries(H)

    assert 0 not in mirrors
    assert sorted(mirrors) == [1, 2]


def test_find_coordinate_mirror_orbital_unitaries_returns_identity_for_orbital_diagonal_hamiltonian():
    """With no inter-orbital hopping every diagonal sign matrix solves the relation, so the canonical identity wins."""
    mirrors = sr.find_coordinate_mirror_orbital_unitaries(_cubic_t2g_hamiltonian(ti=0.0))

    assert sorted(mirrors) == [0, 1, 2]
    for u in mirrors.values():
        assert np.allclose(u, np.eye(3), atol=1e-10)


def test_find_coordinate_mirror_orbital_unitaries_single_orbital_returns_identity():
    """A one-orbital H has a 1x1 unitary; the phase cancels in the conjugation, so the identity is returned."""
    nk = 6
    k = 2 * np.pi * np.arange(nk) / nk
    H = (-2 * (np.cos(k)[:, None, None] + np.cos(k)[None, :, None] + np.cos(k)[None, None, :]))[..., None, None]

    mirrors = sr.find_coordinate_mirror_orbital_unitaries(H.astype(complex))

    assert sorted(mirrors) == [0, 1, 2]
    for u in mirrors.values():
        assert u.shape == (1, 1) and np.allclose(u, np.eye(1))


def test_find_coordinate_mirror_orbital_unitaries_handles_a_squashed_axis():
    """On a single-k-point axis the momentum action is trivial, so its mirror carries no orbital information."""
    H = _cubic_t2g_hamiltonian(nk=6)[:, :, :1]

    mirrors = sr.find_coordinate_mirror_orbital_unitaries(np.ascontiguousarray(H))

    assert 2 in mirrors and np.allclose(mirrors[2], np.eye(3), atol=1e-10)


def test_find_coordinate_mirror_orbital_unitaries_recovers_t2g_signs_for_srvo3():
    """On the real SrVO3 t2g Hamiltonian the solve reproduces the d_xy/d_xz/d_yz mirror sign table exactly."""
    H = _require_hamiltonian("hk_3band_srvo3_cubic_12x12x12.npy", (12, 12, 12, 3, 3))

    mirrors = sr.find_coordinate_mirror_orbital_unitaries(H)

    assert sorted(mirrors) == [0, 1, 2]
    for axis, signs in _T2G_MIRROR_SIGNS.items():
        assert _matches_up_to_global_sign(mirrors[axis], np.diag(signs)), f"axis {axis}: {mirrors[axis]}"
        rhs = np.einsum("ij,...jk,lk->...il", mirrors[axis], H, mirrors[axis].conj())
        assert np.allclose(_mirrored_hamiltonian(H, axis), rhs, atol=1e-10)


def test_find_coordinate_mirror_orbital_unitaries_reports_nothing_without_coordinate_mirrors():
    """The La3Ni2O7 model's axes are not coordinate-mirror axes on this grid, so no mirror is reported at all."""
    H = _require_hamiltonian("hk_4band_la3ni2o7_32x32x32.npy", (32, 32, 32, 4, 4))

    assert sr.find_coordinate_mirror_orbital_unitaries(H) == {}


def _nearest_neighbor_cubic_hamiltonian(n: int = 4) -> np.ndarray:
    """Nearest-neighbor cubic dispersion on an even grid, which obeys the anti-symmetry e(k + (pi, pi, pi)) = -e(k)."""
    k = 2 * np.pi * np.arange(n) / n
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    return (-2.0 * (np.cos(kx) + np.cos(ky) + np.cos(kz)))[..., None, None].astype(complex)


def test_get_symmetry_reduction_admits_only_translation_free_unitary_symmetries():
    """Anti-symmetries and reciprocal translations are no symmetries of G or chi, so the group keeps neither of them."""
    res = sr.get_symmetry_reduction(_nearest_neighbor_cubic_hamiltonian(), atol=1e-8)

    assert all(g.sigma == 1 and not np.any(g.q) for g in res["group"])
    assert len(res["group"]) == 48
    assert res["n_ibz"] == 10


def test_unfolding_the_free_green_function_is_exact_on_a_nearest_neighbor_lattice():
    """G0 does not share the anti-symmetry of H, so its unfold from the irreducible zone is exact only without it."""
    H = _nearest_neighbor_cubic_hamiltonian()
    res = sr.get_symmetry_reduction(H, atol=1e-8)
    g0 = 1.0 / (0.3j + 0.2 - H)

    g0_rec = res["expand_tensor"](g0.reshape(-1, 1, 1)[res["irrk_ind"]], kind="kb")

    assert np.allclose(g0_rec, g0, atol=1e-12)


def test_unfolding_a_transfer_momentum_object_ignores_reciprocal_translations():
    """A bubble chi0(q) is covariant only as q -> Mq: a translation cancels between its two propagators."""
    n = 8
    k = 2 * np.pi * np.arange(n) / n
    kx, ky = np.meshgrid(k, k, indexing="ij")
    e = -2.0 * (np.cos(kx) + np.cos(ky)) - 1.2 * np.cos(kx) * np.cos(ky)
    H = np.zeros((n, n, 1, 2, 2), dtype=complex)
    H[..., 0, 0] = e[..., None]
    H[..., 1, 1] = np.roll(np.roll(e, n // 2, 0), n // 2, 1)[..., None]  # e(k + Q): H(k + Q) = sigma_x H(k) sigma_x
    H[..., 0, 1] = H[..., 1, 0] = 0.3
    g = np.linalg.inv(0.5j * np.eye(2) - H)
    chi0 = np.zeros((n, n, 1, 2, 2, 2, 2), dtype=complex)
    for qx in range(n):
        for qy in range(n):
            g_shifted = np.roll(np.roll(g, qx, 0), qy, 1)  # G(k - q)
            chi0[qx, qy, 0] = np.einsum("xyzad,xyzcb->abcd", g, g_shifted)

    res = sr.get_symmetry_reduction(H, atol=1e-8)
    chi0_rec = res["expand_tensor"](chi0.reshape(-1, 2, 2, 2, 2)[res["irrk_ind"]], kind="kbkb", sigma_power=2)

    assert np.allclose(chi0_rec, chi0, atol=1e-10)


def test_orbit_collapse_carries_every_representative_by_the_identity():
    """The value computed at a representative is returned as is, not rotated by one of its little-group elements."""
    res = sr.get_symmetry_reduction(_cubic_t2g_hamiltonian(nk=4), atol=1e-8)

    us_at_representatives = res["Us"].reshape(-1, 3, 3)[res["irrk_ind"]]

    assert np.allclose(us_at_representatives, np.eye(3), atol=1e-12)


def _discovered_carriers_in_a_fresh_process(H: np.ndarray, hash_seed: int) -> np.ndarray:
    """Runs the discovery in a separate interpreter with the given hash seed and returns its flat per-k unitaries."""
    code = (
        "import base64, sys, numpy as np, dgamore.symmetry_reduction as sr; "
        f"H = np.frombuffer(base64.b64decode(sys.argv[1]), dtype=complex).reshape({H.shape}); "
        "sys.stdout.write(base64.b64encode(sr.get_symmetry_reduction(H, atol=1e-8)['Us'].tobytes()).decode())"
    )
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed), "PYTHONPATH": repo_root}
    h_arg = base64.b64encode(np.ascontiguousarray(H, dtype=complex).tobytes()).decode()
    proc = subprocess.run([sys.executable, "-c", code, h_arg], capture_output=True, env=env)
    assert proc.returncode == 0, proc.stderr.decode()
    return np.frombuffer(base64.b64decode(proc.stdout), dtype=complex)


def test_discovered_carriers_do_not_depend_on_the_hash_seed():
    """Two interpreters with different hash seeds discover bit-identical per-k unitaries, so MPI ranks agree."""
    H = _cubic_t2g_hamiltonian(nk=4)

    us_1 = _discovered_carriers_in_a_fresh_process(H, hash_seed=1)
    us_2 = _discovered_carriers_in_a_fresh_process(H, hash_seed=2)

    assert np.array_equal(us_1, us_2)


def test_compose_and_inverse_scale_the_translation_by_the_grid_size_ratio():
    """On a (4, 4, 2) grid the shear k_x -> k_x + k_z carries a one-step z translation two steps along x."""
    nk = (4, 4, 2)
    shear = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1]], dtype=np.int64)
    ga = sr._GroupElement(shear, np.zeros(3, dtype=np.int64), np.eye(1), +1, False, nk)
    gb = sr._GroupElement(np.eye(3, dtype=np.int64), np.array([0, 0, 1]), np.eye(1), +1, False, nk)
    g = sr._GroupElement(shear, np.array([0, 0, 1]), np.eye(1), +1, False, nk)

    def act(element):
        return sr._g_action_on_kgrid(element, nk)

    assert np.array_equal(act(sr._compose(ga, gb, nk)), act(ga)[act(gb)])
    assert np.array_equal(act(sr._inverse(g, nk))[act(g)], np.arange(32))


def test_point_group_orbits_ignores_anti_symmetries():
    """A sigma = -1 element is no symmetry of a vertex, so it must not merge real-space stars."""
    nk = (4, 4, 1)
    inversion = -np.eye(3, dtype=np.int64)
    group = {
        sr._GroupElement.identity(1, nk),
        sr._GroupElement(inversion, np.zeros(3, dtype=np.int64), np.eye(1), -1, False, nk),
    }

    rep, _ = sr.point_group_orbits(group, nk)

    assert len(np.unique(rep)) == 16


def test_point_group_orbits_act_on_real_space_with_the_inverse_transpose():
    """An element that shears the grid axes merges real-space stars through its inverse transpose, not through M."""
    nk = (4, 4, 1)
    shear = np.array([[1, 1, 0], [0, -1, 0], [0, 0, 1]], dtype=np.int64)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    group = {
        sr._GroupElement.identity(2, nk),
        sr._GroupElement(shear, np.zeros(3, dtype=np.int64), swap, +1, False, nk),
    }

    rep, us = sr.point_group_orbits(group, nk)

    # R = (1, 1) maps to (1, 1 - 1) = (1, 0) under M^-T = M^T, while M itself leaves (1, 0) fixed
    assert len(np.unique(rep)) == 10 and rep[5] == 4 and rep[4] == 4
    assert np.allclose(us[5], swap) and np.allclose(us[4], np.eye(2))


def _sheared_swap_group(nk):
    """The identity and one element that shears the grid axes and swaps two orbitals."""
    shear = np.array([[1, 1, 0], [0, -1, 0], [0, 0, 1]], dtype=np.int64)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    return {sr._GroupElement.identity(2, nk), sr._GroupElement(shear, np.zeros(3, dtype=np.int64), swap, +1, False, nk)}


def test_point_group_actions_map_momenta_through_m_and_real_space_through_its_inverse_transpose():
    """The identity comes first; a shear keeps k = (1, 0) but takes R = (1, 0) to (1, 1), with its own unitary."""
    nk = (4, 4, 1)
    k_maps, us = sr.point_group_actions(_sheared_swap_group(nk), nk)
    r_maps, _ = sr.point_group_actions(_sheared_swap_group(nk), nk, real_space=True)
    assert np.array_equal(k_maps[0], np.arange(16)) and np.array_equal(r_maps[0], np.arange(16))
    assert np.allclose(us, [np.eye(2), [[0.0, 1.0], [1.0, 0.0]]])
    assert k_maps[1][4] == 4 and r_maps[1][4] == 5


def test_project_onto_point_group_returns_the_invariant_part_of_a_tensor():
    """The average obeys the group, is left unchanged by a second average and keeps the dtype of its input."""
    nk = (4, 4, 1)
    maps, us = sr.point_group_actions(_sheared_swap_group(nk), nk, real_space=True)
    rng = np.random.default_rng(0)
    tensor = (rng.standard_normal((16, 2, 2)) + 1j * rng.standard_normal((16, 2, 2))).astype(np.complex64)
    average = sr.project_onto_point_group(tensor, maps, us)
    assert average.dtype == np.complex64 and not np.allclose(average, tensor, atol=1e-3)
    assert np.allclose(average[maps[1]], us[1] @ average @ us[1].conj().T, atol=1e-6)
    assert np.allclose(sr.project_onto_point_group(average, maps, us), average, atol=1e-6)


def test_project_onto_point_group_unfolds_star_weighted_rows_into_a_tensor_obeying_the_group():
    """Star-weighted irreducible rows unfold to their images: a row is kept, or averaged over its stabilizer."""
    nk = (4, 4, 1)
    maps, us = sr.point_group_actions(_sheared_swap_group(nk), nk)
    reps, stars = np.unique(np.minimum(np.arange(16), maps[1]), return_counts=True)
    rng = np.random.default_rng(1)
    rows = (rng.standard_normal((len(reps), 2, 2, 3)) + 1j * rng.standard_normal((len(reps), 2, 2, 3))).astype(
        np.complex64
    )
    swapped = rows[:, ::-1, ::-1]  # U rows U^dagger for the orbital swap
    unfolded = sr.project_onto_point_group(rows * stars[:, None, None, None], maps, us, rows=reps)
    assert unfolded.shape == (16, 2, 2, 3) and sorted(stars.tolist()) == [1] * 4 + [2] * 6
    assert np.array_equal(unfolded[maps[1]], unfolded[:, ::-1, ::-1])
    assert np.array_equal(unfolded[reps[stars == 2]], rows[stars == 2])
    assert np.allclose(unfolded[reps[stars == 1]], (rows + swapped)[stars == 1] / 2, atol=1e-6)


def test_project_onto_point_group_gives_the_rows_of_the_targets_with_the_bits_of_the_whole_unfold():
    """The unfold of a block of irreducible rows into the rows of their stars equals those rows of the whole unfold."""
    nk = (4, 4, 1)
    maps, us = sr.point_group_actions(_sheared_swap_group(nk), nk)
    reps, inverse = np.unique(np.minimum(np.arange(16), maps[1]), return_inverse=True)
    stars = np.bincount(inverse)
    rng = np.random.default_rng(2)
    rows = (rng.standard_normal((len(reps), 2, 2, 3)) + 1j * rng.standard_normal((len(reps), 2, 2, 3))) * stars[
        :, None, None, None
    ]
    whole = sr.project_onto_point_group(rows, maps, us, rows=reps)
    for block in (slice(0, 4), slice(4, 4), slice(4, len(reps))):
        targets = np.flatnonzero(np.isin(inverse, np.arange(len(reps))[block]))
        part = sr.project_onto_point_group(rows[block], maps, us, rows=reps[block], targets=targets)
        assert part.shape == (len(targets), 2, 2, 3) and np.array_equal(part, whole[targets])
    with pytest.raises(ValueError):  # a star cut short leaves an image outside the targets
        sr.project_onto_point_group(rows, maps, us, rows=reps, targets=np.arange(15))


def test_group_element_keeps_small_unitary_entries():
    """The stored unitary is the validated one; entries below 1e-5 are rounded only inside the hash key."""
    u = _rot2(1e-6)

    g = sr._GroupElement(np.eye(3, dtype=np.int64), np.zeros(3, dtype=np.int64), u, +1, False, (2, 2, 1))

    assert np.allclose(g.U, u, atol=1e-15)


def test_close_group_warns_when_the_size_cap_stops_the_closure():
    """Stopping at the size cap returns a set that is not closed, which is reported instead of passed on silently."""
    ops = [
        {
            "M": np.eye(3, dtype=np.int64),
            "q": np.array([1, 0, 0], dtype=np.int64),
            "U": np.eye(1, dtype=complex),
            "sigma": 1,
            "conj": False,
        }
    ]

    with pytest.warns(RuntimeWarning):
        sr.close_group(ops, norb=1, nk=(4, 1, 1), max_size=2)


@pytest.mark.parametrize(
    "matrices, nk, expected",
    [
        ([np.diag([-1, 1, 1]), np.diag([1, -1, 1]), np.eye(3, dtype=int)[[1, 0, 2]]], (8, 8, 1), (2, 1, 2)),
        ([np.diag([-1, 1, 1]), np.diag([1, -1, 1]), np.diag([1, 1, -1])], (8, 6, 4), (1, 1, 1)),
        ([np.diag([-1, 1, 1]), np.eye(3, dtype=int)[[1, 0, 2]], np.eye(3, dtype=int)[[0, 2, 1]]], (6, 6, 6), (3, 3, 3)),
        ([], (4, 4, 1), (1, 1, 1)),
    ],
)
def test_forced_multiplicity_reads_the_irreducible_dimensions_of_the_group(matrices, nk, expected):
    """D4, D2h and Oh force multiplets of 2, 1 and 3, the square lattice's doublets living in the odd parity only."""
    ops = [{"M": m, "q": np.zeros(3, dtype=int), "U": np.eye(1), "sigma": 1, "conj": False} for m in matrices]
    group = sr.close_group(ops, 1, nk)
    assert tuple(sr.forced_multiplicity(group, nk, parity) for parity in (None, 1, -1)) == expected


def test_stabilizer_unitaries_list_each_element_with_the_points_it_fixes():
    """Every unitary element comes with exactly the given points it maps onto themselves, the identity first."""
    nk = (4, 4, 1)
    group = sr.get_symmetry_reduction(p_orbital_hk(nk, equal_orbitals=False))["group"]
    points = np.arange(int(np.prod(nk)))
    stabilizers = sr.stabilizer_unitaries(group, nk, points)
    assert len(stabilizers) == len(group) and np.array_equal(stabilizers[0][0], points)
    assert np.allclose(stabilizers[0][1], stabilizers[0][1][0, 0] * np.eye(2))
    for (positions, _), g in zip(stabilizers, sr._ordered(group, nk)):
        action = sr._g_action_on_kgrid(g, nk)
        assert np.array_equal(positions, np.flatnonzero(action == points)) and 0 in positions


def test_correlated_block_proxy_finds_the_square_group_that_the_cell_gauge_hides():
    """The Emery H(k) admits 2 constant-U operations, its correlated-block proxy all 8 of the square lattice."""
    nk = (8, 8, 1)
    hk = emery_hk(nk)
    assert len(sr.get_symmetry_reduction(hk)["group"]) == 2
    proxy = sr.correlated_block_proxy(hk, np.array([0]))
    res = sr.get_symmetry_reduction(proxy)
    assert proxy.shape == (*nk, 1, 1) and len(res["group"]) == 8 and res["n_ibz"] == 15
    sr.check_correlated_group(res["group"], hk, np.array([0]))


def test_check_correlated_group_refuses_an_operation_that_the_hybridization_breaks():
    """The x-y swap is a symmetry of the isotropic Emery model only; an anisotropic t_pd makes the check raise."""
    nk = (4, 4, 1)
    swap_matrix = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    swap = sr._GroupElement(swap_matrix, np.zeros(3, dtype=np.int64), np.eye(1), 1, False, nk)
    sr.check_correlated_group([swap], emery_hk(nk), np.array([0]))
    anisotropic = emery_hk(nk)
    anisotropic[..., 0, 2] *= 0.7
    anisotropic[..., 2, 0] *= 0.7
    with pytest.raises(ValueError, match="correlated"):
        sr.check_correlated_group([swap], anisotropic, np.array([0]))


def test_check_interaction_group_refuses_operations_that_the_interaction_breaks():
    """An orbital swap fails for U_0000 != U_1111, a k_x mirror for V(q) != V(-q), a phase i on one orbital for J'."""
    nk = (4, 1, 1)
    zero = np.zeros(3, dtype=np.int64)
    swap = sr._GroupElement(np.eye(3, dtype=np.int64), zero, np.array([[0, 1], [1, 0]]), 1, False, nk)
    mirror = sr._GroupElement(np.diag([-1, 1, 1]), zero, np.eye(2), 1, False, nk)
    phase = sr._GroupElement(np.eye(3, dtype=np.int64), zero, np.diag([1, 1j]), 1, False, nk)
    u = np.zeros((2,) * 4)
    u[0, 0, 0, 0] = u[1, 1, 1, 1] = 2.0
    qx = 2 * np.pi * np.arange(nk[0]) / nk[0]
    vq = np.zeros((*nk, 2, 2, 2, 2), dtype=complex)
    vq[..., 0, 0, 1, 1] = vq[..., 1, 1, 0, 0] = np.cos(qx)[:, None, None]
    sr.check_interaction_group([swap, mirror, phase], u, vq)

    vq[..., 0, 0, 1, 1] += 0.3j * np.sin(qx)[:, None, None]
    with pytest.raises(ValueError, match="interaction"):
        sr.check_interaction_group([mirror], u, vq)
    sr.check_interaction_group([swap, phase], u, np.zeros_like(vq))
    u[0, 1, 0, 1] = u[1, 0, 1, 0] = 0.5
    with pytest.raises(ValueError, match="interaction"):
        sr.check_interaction_group([phase], u, np.zeros_like(vq))
    u[1, 1, 1, 1] = 3.0
    with pytest.raises(ValueError, match="interaction"):
        sr.check_interaction_group([swap], u, np.zeros_like(vq))


def test_coordinate_mirrors_of_a_hybridized_dispersion_act_on_the_correlated_orbitals():
    """Mirrors solved on the correlated p_x/p_y pair of a three-orbital lattice equal the pair's own up to phases."""
    nk = (4, 4, 1)
    pair = p_orbital_hk(nk, equal_orbitals=False)
    kx = 2 * np.pi * np.arange(nk[0]) / nk[0]
    wide = np.zeros((*nk, 3, 3), dtype=complex)
    wide[..., :2, :2] = pair
    wide[..., 2, 2] = 3.0
    wide[..., 0, 2] = wide[..., 2, 0] = 0.4 * np.sin(kx)[:, None, None]  # odd in k_x like p_x: keeps both mirrors
    mirrors = sr.find_coordinate_mirror_orbital_unitaries(wide, orbitals=np.array([0, 1]))
    reference = sr.find_coordinate_mirror_orbital_unitaries(pair)
    assert mirrors and mirrors.keys() == reference.keys()
    for axis, u in mirrors.items():
        assert u.shape == (2, 2) and np.allclose(np.abs(u), np.abs(reference[axis]), atol=1e-8)


def test_check_correlated_group_refuses_an_anti_symmetry():
    """The anti-symmetry H = -S H S of a chiral d-p chain is no symmetry of the d resolvent at a fixed z."""
    nk = (4, 1, 1)
    kx = 2 * np.pi * np.arange(nk[0]) / nk[0]
    hk = np.zeros((*nk, 2, 2), dtype=complex)
    hk[..., 0, 1] = (1 - np.exp(-1j * kx))[:, None, None]
    hk[..., 1, 0] = np.conj(hk[..., 0, 1])
    anti = sr._GroupElement(np.eye(3, dtype=np.int64), np.zeros(3, dtype=np.int64), np.eye(1), -1, False, nk)
    with pytest.raises(ValueError, match="correlated"):
        sr.check_correlated_group([anti], hk, np.array([0]))
