# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems

import os
import time
import tracemalloc
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import dgamore.config as config
import dgamore.mpi_utils as mu
import dgamore.n_point_base as n_point_base
from dgamore import eliashberg_solver as es
from dgamore import (
    gap_classification,
    memory_estimator,
    nonlocal_sde,
    output_files,
    pairing_vertex,
    symmetry_reduction,
    sde_kernels,
)
from dgamore.gap_classification import classify_gap_symmetry
from dgamore.dga_logger import DgaLogger
from dgamore.interaction import Interaction, LocalInteraction
from dgamore import brillouin_zone as bz
from dgamore.bubble_gen import BubbleGenerator
from dgamore.eliashberg_solver import (
    _apply_gamma_pp,
    _apply_gchi0_pp,
    _chi0_to_matmul_layout,
    _compute_once_per_node,
    _parity_sectors,
    _gap_orbital_mirrors,
    _mirror_acts_on_orbitals,
    _mirror_operator,
    _orient_cluster_by_mirrors,
    _sector_log_label,
    _validated_orbital_mirrors,
    gap_parity_diagnostics,
    _project_gap_to_sector,
    get_initial_gap_function,
    _gamma_to_matmul_layout,
    solve_eliashberg_lanczos,
    symmetrize_degenerate_gaps,
)
from dgamore.pairing_vertex import (
    create_local_f_ud_transformed_w0,
    create_local_gamma_ud_pp_w0,
    create_local_gamma_ud_pp_w0_per_ineq,
    transform_vertex_loc_frequencies_w0,
)
from dgamore.four_point import FourPoint
from dgamore.gap_function import GapFunction
from dgamore.greens_function import GreensFunction
from dgamore.local_four_point import LocalFourPoint
from dgamore.mpi_utils import MpiDistributor
from dgamore.n_point_base import FrequencyNotation, SpinChannel
from dgamore.self_energy import SelfEnergy
from tests import conftest
from tests.conftest import (
    FAKE_MPI,
    bilayer_chain_hk,
    chain_without_inversion_green,
    chain_without_inversion_hk,
    general_su2_u,
    graser_bubble,
    graser_spin_charge_u,
    real_chain_hk,
    run_parallel,
    site_lattice_hk,
)


def test_apply_gchi0_pp_matches_einsum():
    """_apply_gchi0_pp reproduces einsum('xyzabcdv,xyzcdv->xyzabv') (the chi0*gap multiplication in the matvec)."""
    rng = np.random.default_rng(0)
    nqx, nqy, nqz, o, v = 3, 4, 2, 3, 6
    chi0 = rng.standard_normal((nqx, nqy, nqz, o, o, o, o, v)) + 1j * rng.standard_normal(
        (nqx, nqy, nqz, o, o, o, o, v)
    )
    gap = rng.standard_normal((nqx, nqy, nqz, o, o, v)) + 1j * rng.standard_normal((nqx, nqy, nqz, o, o, v))
    ref = np.einsum("xyzabcdv,xyzcdv->xyzabv", chi0, gap, optimize=True)
    got = _apply_gchi0_pp(_chi0_to_matmul_layout(chi0), gap.ravel(), o)
    assert got.shape == ref.shape
    assert np.allclose(got, ref, atol=1e-10)


@pytest.mark.parametrize("nv", [6, 3])
def test_apply_gamma_pp_matches_einsum(nv):
    """_apply_gamma_pp reproduces einsum('xyzacbdvp,xyzcdp->xyzabv') for full (nv==np) and sliced (nv<np) v."""
    rng = np.random.default_rng(1)
    nqx, nqy, nqz, o, npp = 2, 3, 2, 3, 6
    shape = (nqx, nqy, nqz, o, o, o, o, nv, npp)
    gamma = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    gap_gg = rng.standard_normal((nqx, nqy, nqz, o, o, npp)) + 1j * rng.standard_normal((nqx, nqy, nqz, o, o, npp))
    ref = np.einsum("xyzacbdvp,xyzcdp->xyzabv", gamma, gap_gg, optimize=True)
    got = _apply_gamma_pp(_gamma_to_matmul_layout(gamma), gap_gg, o)
    assert got.shape == ref.shape
    assert np.allclose(got, ref, atol=1e-10)


@pytest.mark.parametrize("o", [1, 2])
def test_apply_gamma_pp_is_insensitive_to_flipped_rhs_contiguity(o):
    """Materializing the crossed term's flipped-gap RHS contiguously must not change _apply_gamma_pp vs the raw view."""
    rng = np.random.default_rng(7)
    nqx, nqy, nqz, npp = 3, 4, 2, 6
    shape = (nqx, nqy, nqz, o, o, o, o, npp, npp)
    gamma_mm = _gamma_to_matmul_layout(
        (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    )
    gap_gg = (
        rng.standard_normal((nqx, nqy, nqz, o, o, npp)) + 1j * rng.standard_normal((nqx, nqy, nqz, o, o, npp))
    ).astype(np.complex64)
    view = _apply_gamma_pp(gamma_mm, np.flip(gap_gg, axis=-1), o)
    contiguous = _apply_gamma_pp(gamma_mm, np.ascontiguousarray(np.flip(gap_gg, axis=-1)), o)
    assert np.allclose(view, contiguous, atol=1e-5)


def _make_pp_chi_and_bubble(
    o: int, niv_pp: int, beta: float, seed: int
) -> tuple[LocalFourPoint, LocalFourPoint, GreensFunction]:
    """Builds a random crossing-symmetric pp susceptibility (J chi J = chi) and its matching diagonal bare pp bubble."""
    rng = np.random.default_rng(seed)
    g_mat = rng.standard_normal((o, o, 2 * (niv_pp + 2))) + 1j * rng.standard_normal((o, o, 2 * (niv_pp + 2)))
    g_mat = 0.5 * (g_mat + g_mat.transpose(1, 0, 2)) + 2.0 * np.eye(o)[:, :, None]
    g = GreensFunction(g_mat[None, None, None, ...])
    chi0 = BubbleGenerator.create_generalized_chi0_pp_w0(g, niv_pp, beta).extend_vn_to_diagonal()
    shape = (o, o, o, o, 1, 2 * niv_pp, 2 * niv_pp)
    chi_mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    chi_mat = 0.5 * (chi_mat + _j_conjugate(chi_mat))
    # compound-identity shift: J-symmetric, keeps every inversion well-conditioned for any band count
    ident = np.einsum("ad,bc,vp->abcdvp", np.eye(o), np.eye(o), np.eye(2 * niv_pp))
    chi_mat += 4.0 * o * ident[:, :, :, :, None]
    chi = LocalFourPoint(chi_mat, SpinChannel.UD, 1, 2, True, True, FrequencyNotation.PP)
    return chi, chi0, g


def _j_conjugate(mat: np.ndarray) -> np.ndarray:
    """Conjugates a full-index pp tensor with the crossing operator J (swap both orbital pairs, flip both v)."""
    return np.einsum("abcdwvp->cdabwvp", mat)[..., ::-1, ::-1]


def test_full_vertex_first_term_restructure_matches_original_expression():
    """The eager-rebound first term of the full ladder vertex equals the original expression, bubble untouched."""
    rng = np.random.default_rng(31)
    o, nqi, nw, niv, beta = 2, 3, 2, 2, 12.5
    config.sys.beta = beta
    aux_shape = (nqi, o, o, o, o, nw, 2 * niv, 2 * niv)
    aux_mat = rng.standard_normal(aux_shape) + 1j * rng.standard_normal(aux_shape)
    chi_aux = FourPoint(aux_mat, SpinChannel.DENS, (nqi, 1, 1), 1, 2, False, True, True)
    chi0_shape = (nqi, o, o, o, o, nw, 2 * niv)
    chi0_mat = rng.standard_normal(chi0_shape) + 1j * rng.standard_normal(chi0_shape)
    gchi0_inv = FourPoint(chi0_mat, SpinChannel.NONE, (nqi, 1, 1), 1, 1, False, True, True)
    chi0_before = gchi0_inv.mat.copy()
    ref = (gchi0_inv - gchi0_inv @ chi_aux.copy() @ gchi0_inv).scale(beta**2)
    new = gchi0_inv @ chi_aux
    new = new @ gchi0_inv
    new = new.scale(-(beta**2)).add_on_vn_diagonal(gchi0_inv, factor=beta**2)
    assert np.allclose(new.mat, ref.mat, atol=0.05)
    assert np.array_equal(gchi0_inv.mat, chi0_before)


def test_local_gamma_ud_pp_w0_matches_b26_for_single_band():
    """For one band and crossing-symmetric chi the J-decorated BSE inversion equals the old flipped-bubble B.26 form."""
    beta, niv_pp = 12.5, 4
    chi, chi0, _ = _make_pp_chi_and_bubble(1, niv_pp, beta, seed=7)
    chi0_flipped = chi0.flip_frequency_axis(-1)
    gamma_old = ((chi - chi0_flipped).invert() + chi0_flipped.invert()).scale(beta**2)
    gamma_new = create_local_gamma_ud_pp_w0(chi, chi0, beta)
    assert gamma_new.mat.shape == gamma_old.mat.shape
    assert np.allclose(gamma_new.mat, gamma_old.mat, atol=1e-3)


@pytest.mark.parametrize("o", [2, 3, 4, 5])
def test_local_gamma_ud_pp_w0_multiorbital_preserves_crossing_symmetry(o):
    """For >1 band the J-decorated inversion keeps Gamma crossing-symmetric and differs from the old form."""
    beta, niv_pp = 10.0, 3
    chi, chi0, _ = _make_pp_chi_and_bubble(o, niv_pp, beta, seed=8)
    gamma_new = create_local_gamma_ud_pp_w0(chi, chi0, beta)
    assert gamma_new.mat.shape == (o, o, o, o, 1, 2 * niv_pp, 2 * niv_pp)
    assert np.allclose(gamma_new.mat, _j_conjugate(gamma_new.mat), atol=1e-3)
    chi0_flipped = chi0.flip_frequency_axis(-1)
    gamma_old = ((chi - chi0_flipped).invert() + chi0_flipped.invert()).scale(beta**2)
    assert not np.allclose(gamma_old.mat, gamma_new.mat, atol=1e-3)


@pytest.mark.parametrize("o", [2, 3, 4, 5])
def test_local_gamma_ud_pp_w0_satisfies_pp_bse(o):
    """create_local_gamma_ud_pp_w0 matches the float64 compound Gamma and satisfies the crossing-decoupled pp BSE."""
    beta, niv_pp = 10.0, 3
    chi_obj, chi0_obj, g = _make_pp_chi_and_bubble(o, niv_pp, beta, seed=11)
    n2 = 2 * niv_pp
    dim = o * o * n2

    def to_c(x):
        return np.transpose(x, (0, 2, 4, 3, 1, 5)).reshape(dim, dim)

    def to_t(m):
        return np.transpose(m.reshape(o, o, n2, o, o, n2), (0, 4, 1, 3, 2, 5))

    chi = chi_obj.mat[:, :, :, :, 0].astype(np.complex128)
    chi0 = chi0_obj.mat[:, :, :, :, 0].astype(np.complex128)
    gv = g.mat[0, 0, 0][:, :, 2:-2].astype(np.complex128)
    gm = gv[:, :, ::-1]
    chi0_j = np.einsum("abcdvp->adcbvp", chi0)[..., ::-1]
    assert np.allclose(chi0_j, -beta * np.einsum("abv,cdv,vp->abcdvp", gv, gm, np.eye(n2)[:, ::-1]), atol=1e-4)
    gamma_ref = to_t(beta**2 * np.linalg.inv(to_c(chi0_j) - to_c(chi0) @ np.linalg.inv(to_c(chi)) @ to_c(chi0)))
    gamma = create_local_gamma_ud_pp_w0(chi_obj, chi0_obj, beta)
    assert np.allclose(gamma.mat[:, :, :, :, 0], gamma_ref, atol=1e-3)
    f = to_t(-(beta**2) * np.linalg.inv(to_c(chi0)) @ to_c(chi) @ np.linalg.inv(to_c(chi0)))
    chi_back = -np.einsum("xav,ycv,abcdvp,dup,bzp->xzyuvp", gv, gm, f, gv, gm, optimize=True)
    assert np.allclose(chi_back, chi, atol=1e-4)
    # BSE: F^{vv'}_1234 = Gamma^{vv'}_1234 - (1/beta) sum_{v1,abcd} Gamma^{v v1}_{1a3b} G_bc(v1) G_ad(-v1) F^{(-v1)v'}_{d2c4}
    ladder = np.einsum("xfyevw,ehw,fgw,gzhuwp->xzyuvp", gamma_ref, gv, gm, f[..., ::-1, :], optimize=True)
    assert np.allclose(f, gamma_ref - ladder / beta, atol=1e-3)


@pytest.mark.parametrize("o", [5, 4, 3, 2, 1])
def test_local_gamma_ud_pp_w0_satisfies_decoupled_singlet_triplet_bse(o):
    """Gamma's J-even/odd blocks fulfill the decoupled singlet/triplet pp BSEs of thesis Eqs. (3.51)/(3.52)."""
    beta, niv_pp = 10.0, 3
    chi_obj, chi0_obj, _ = _make_pp_chi_and_bubble(o, niv_pp, beta, seed=23)
    n2 = 2 * niv_pp
    dim = o * o * n2

    def to_c(x):
        return np.transpose(x, (0, 2, 4, 3, 1, 5)).reshape(dim, dim)

    chi = to_c(chi_obj.mat[:, :, :, :, 0].astype(np.complex128))
    chi0 = to_c(chi0_obj.mat[:, :, :, :, 0].astype(np.complex128))
    chi0_j = to_c(np.einsum("abcdvp->adcbvp", chi0_obj.mat[:, :, :, :, 0].astype(np.complex128))[..., ::-1])
    j = to_c(np.einsum("ab,cd,vp->abcdvp", np.eye(o), np.eye(o), np.eye(n2)[:, ::-1]))
    # the crossing operator squares to one, realizes chi0*J and commutes with the (crossing-symmetric) inputs
    assert np.allclose(j @ j, np.eye(dim), atol=1e-12)
    assert np.allclose(chi0 @ j, chi0_j, atol=1e-12)
    assert np.allclose(j @ chi0, chi0 @ j, atol=1e-12)
    assert np.allclose(j @ chi, chi @ j, atol=1e-4)

    gamma_ref = beta**2 * np.linalg.inv(chi0_j - chi0 @ np.linalg.inv(chi) @ chi0)
    gamma_code = to_c(create_local_gamma_ud_pp_w0(chi_obj, chi0_obj, beta).mat[:, :, :, :, 0].astype(np.complex128))
    assert np.allclose(gamma_code, gamma_ref, atol=1e-3)

    f = -(beta**2) * np.linalg.inv(chi0) @ chi @ np.linalg.inv(chi0)
    p_plus = 0.5 * (np.eye(dim) + j)
    p_minus = 0.5 * (np.eye(dim) - j)
    f_s, gamma_s = 2 * f @ p_plus, 2 * gamma_ref @ p_plus
    f_t, gamma_t = 2 * f @ p_minus, 2 * gamma_ref @ p_minus
    assert np.allclose(f_s, gamma_s + gamma_s @ chi0 @ f_s / (2 * beta**2), atol=1e-3)
    assert np.allclose(f_t, gamma_t - gamma_t @ chi0 @ f_t / (2 * beta**2), atol=1e-3)


@pytest.mark.parametrize("o", [4, 3, 2, 1])
def test_local_gamma_ud_pp_w0_is_straight_up_down_bse_for_any_g(o):
    """Gamma is the up-down pp BSE in the up/down pair basis also for G_12 != G_21 and a non-crossing-symmetric chi."""
    beta, niv_pp = 10.0, 3
    n2, dim = 2 * niv_pp, o * o * 2 * niv_pp
    rng = np.random.default_rng(41)
    g_mat = rng.standard_normal((o, o, n2 + 4)) + 1j * rng.standard_normal((o, o, n2 + 4)) + 2.0 * np.eye(o)[..., None]
    chi = rng.standard_normal((o, o, o, o, n2, n2)) + 1j * rng.standard_normal((o, o, o, o, n2, n2))
    chi = (chi + 4.0 * o * np.einsum("ad,bc,vp->abcdvp", np.eye(o), np.eye(o), np.eye(n2))).astype(np.complex64)
    chi0 = BubbleGenerator.create_generalized_chi0_pp_w0(GreensFunction(g_mat[None, None, None]), niv_pp, beta)
    chi_obj = LocalFourPoint(chi[:, :, :, :, None], SpinChannel.UD, 1, 2, True, True, FrequencyNotation.PP)
    gamma = create_local_gamma_ud_pp_w0(chi_obj, chi0.extend_vn_to_diagonal(), beta).mat[:, :, :, :, 0]

    def pairs(x):
        return np.transpose(x[..., ::-1], (0, 2, 4, 1, 3, 5)).reshape(dim, dim).astype(np.complex128)

    # chi0*J = -beta G_12(v) G_34(-v) delta_{v,-v'}: minus the ph straight term mapped to pp notation
    gv = g_mat[:, :, 2:-2]
    chi0_j = -beta * np.einsum("abv,cdv,vp->abcdvp", gv, gv[:, :, ::-1], np.eye(n2)[:, ::-1])
    gamma_ref = beta**2 * (np.linalg.inv(pairs(chi - chi0_j)) - np.linalg.inv(pairs(-chi0_j)))
    assert np.allclose(pairs(gamma), gamma_ref, atol=1e-2)


@pytest.mark.parametrize("o", [5, 4, 3, 2, 1])
def test_transform_vertex_loc_frequencies_w0_is_crossed_slot_form(o):
    """transform_vertex_loc_frequencies_w0 returns the crossed slot -F_{1432} (the permute shows only for >1 band)."""
    rng = np.random.default_rng(6)
    niw, niv, niv_pp = 6, 5, 3
    config.box.niw_core = niw
    shape = (o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    mat = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    f_loc = LocalFourPoint(mat.copy(), SpinChannel.UD, 1, 2, True, True)
    got = transform_vertex_loc_frequencies_w0(f_loc, niv_pp)
    vn = np.arange(-niv_pp, niv_pp)
    expected = np.zeros((o, o, o, o, 2 * niv_pp, 2 * niv_pp), dtype=mat.dtype)
    for i, n in enumerate(vn):
        for j, m in enumerate(vn):
            # crossed slot: orbitals 1432 ('abcd->adcb'), bosonic index v-v', second fermionic frequency flipped
            expected[..., i, j] = -mat[:, :, :, :, niw + n - m, niv + n, niv - m - 1].transpose(0, 3, 2, 1)
    assert got.mat.shape == expected.shape
    assert got.frequency_notation == FrequencyNotation.PP
    assert np.allclose(got.mat, expected, atol=1e-6)


@pytest.mark.parametrize("o", [2, 1])
def test_pairing_vertex_contraction_reads_legs_3_1_as_the_output_pair(o):
    """The 'abcd->cdab' permute contracts legs 4, 2 with the gap and leaves 3, 1; the raw order agrees for one band."""
    rng = np.random.default_rng(3)
    nq, nv = (2, 2, 1), 4
    shape = (*nq, o, o, o, o, nv, nv)
    gamma = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    x = (rng.standard_normal((*nq, o, o, nv)) + 1j * rng.standard_normal((*nq, o, o, nv))).astype(np.complex64)
    ref = np.einsum("xyzbdacvp,xyzcdp->xyzabv", gamma, x, optimize=True)
    cdab = FourPoint(
        gamma.copy(), SpinChannel.SING, nq, 0, 2, True, True, False, FrequencyNotation.PP
    ).permute_orbitals("abcd->cdab")
    fixed = _apply_gamma_pp(_gamma_to_matmul_layout(cdab.mat), x, o)
    raw = _apply_gamma_pp(_gamma_to_matmul_layout(gamma), x, o)
    assert np.allclose(fixed, ref, atol=1e-4)
    assert (o == 1) == np.allclose(raw, ref, atol=1e-4)


def _graded_orbital_symmetrization(gamma: np.ndarray, generators: list[tuple[tuple[int, ...], int]]) -> np.ndarray:
    """Averages a rank-4 orbital tensor over the group generated by the given (permutation, character) pairs."""
    group = {(0, 1, 2, 3): 1.0}
    changed = True
    while changed:
        changed = False
        for p, s in list(group.items()):
            for q, sq in generators:
                composition = tuple(p[q[i]] for i in range(4))
                if composition not in group:
                    group[composition] = s * sq
                    changed = True
    return sum(s * np.transpose(gamma, p) for p, s in group.items()) / len(group)


def _matvec_direct_term_single_slice(
    gamma: np.ndarray, g_plus: np.ndarray, g_minus: np.ndarray, gap: np.ndarray, n_bands: int
) -> np.ndarray:
    """Applies the Eliashberg matvec direct term for one slice: pp bubble times gap, then the cdab-permuted vertex."""
    chi0 = np.einsum("ad,bc->abcd", g_plus, g_minus)[None, None, None, ..., None]
    gap_gg = _apply_gchi0_pp(_chi0_to_matmul_layout(chi0), gap[None, None, None, ..., None].ravel(), n_bands)
    vertex = FourPoint(
        gamma[None, None, None, ..., None, None].copy(),
        SpinChannel.SING,
        (1, 1, 1),
        0,
        2,
        True,
        True,
        False,
        FrequencyNotation.PP,
    ).permute_orbitals("abcd->cdab")
    return _apply_gamma_pp(_gamma_to_matmul_layout(vertex.mat), gap_gg, n_bands)[0, 0, 0, :, :, 0]


@pytest.mark.parametrize("channel", [SpinChannel.SING, SpinChannel.TRIP])
def test_matvec_direct_term_matches_thesis_eq_4_40_on_physical_sector(channel):
    """On the physical symmetry class the matvec direct term equals thesis Eq. (4.40); a generic vertex differs."""
    rng = np.random.default_rng(4)
    o = 3
    sign = 1 if channel == SpinChannel.SING else -1

    gamma = (rng.standard_normal((o,) * 4) + 1j * rng.standard_normal((o,) * 4)).astype(np.complex64)
    gamma_sym = _graded_orbital_symmetrization(gamma, [((0, 3, 2, 1), sign), ((2, 1, 0, 3), sign), ((3, 2, 1, 0), 1)])

    g_k = rng.standard_normal((o, o)) + 1j * rng.standard_normal((o, o))
    g_k = (0.5 * (g_k + g_k.T)).astype(np.complex64)

    for _ in range(4):
        gap = rng.standard_normal((o, o)) + 1j * rng.standard_normal((o, o))
        gap = (0.5 * (gap + sign * gap.T)).astype(np.complex64)

        got = _matvec_direct_term_single_slice(gamma_sym, g_k, g_k, gap, o)
        ref = np.einsum("xbya,ad,cb,dc->xy", gamma_sym, g_k, g_k, gap, optimize=True)
        assert np.allclose(got, ref, atol=1e-4)
        assert np.allclose(got, sign * got.T, atol=1e-4)

        got_generic = _matvec_direct_term_single_slice(gamma, g_k, g_k, gap, o)
        ref_generic = np.einsum("xbya,ad,cb,dc->xy", gamma, g_k, g_k, gap, optimize=True)
        assert not np.allclose(got_generic, ref_generic, atol=1e-4)


@pytest.mark.parametrize("o", [2, 1])
def test_cdab_permute_is_noop_for_swap_and_tr_symmetric_pairing_vertex(o):
    """For a swap- and TR-symmetric pairing vertex the cdab permute is a no-op, so the raw and the read order agree."""
    rng = np.random.default_rng(5)
    nq, nv = (1, 1, 1), 1

    gamma = (rng.standard_normal((o,) * 4) + 1j * rng.standard_normal((o,) * 4)).astype(np.complex64)
    gamma_sym = _graded_orbital_symmetrization(gamma, [((0, 3, 2, 1), 1), ((2, 1, 0, 3), 1), ((3, 2, 1, 0), 1)])
    x = (rng.standard_normal((*nq, o, o, nv)) + 1j * rng.standard_normal((*nq, o, o, nv))).astype(np.complex64)

    def contract(mat):
        padded = mat[None, None, None, ..., None, None].copy()
        return _apply_gamma_pp(_gamma_to_matmul_layout(padded), x, o)

    def cdab(mat):
        return (
            FourPoint(
                mat[None, None, None, ..., None, None].copy(),
                SpinChannel.SING,
                nq,
                0,
                2,
                True,
                True,
                False,
                FrequencyNotation.PP,
            )
            .permute_orbitals("abcd->cdab")
            .mat[0, 0, 0, :, :, :, :, 0, 0]
        )

    assert np.allclose(contract(cdab(gamma_sym)), contract(gamma_sym), atol=1e-4)
    assert (o == 1) == np.allclose(contract(cdab(gamma)), contract(gamma), atol=1e-4)


@pytest.mark.parametrize("channel", [SpinChannel.SING, SpinChannel.TRIP])
def test_kernel_spectrum_does_not_depend_on_a_complex_orbital_basis(monkeypatch, channel):
    """A complex orbital rotation (c -> V c on legs 1, 3, cdag on 2, 4) of a generic vertex keeps the spectrum."""
    nq, o, n2 = (1, 1, 1), 2, 4
    config.lattice.nk = nq
    config.lattice.k_grid = bz.KGrid(nq, symmetries=[])
    config.sys.beta = 10.0
    config.eliashberg.n_eig = 1
    config.eliashberg.epsilon = 1e-10
    config.eliashberg.symmetry = "random"
    config.eliashberg.resolve_parity_sectors = False
    config.logger = MagicMock()
    rng = np.random.default_rng(7)
    gamma = rng.standard_normal((1, o, o, o, o, n2, n2)) + 1j * rng.standard_normal((1, o, o, o, o, n2, n2))
    chi0 = rng.standard_normal((1, o, o, o, o, n2)) + 1j * rng.standard_normal((1, o, o, o, o, n2))
    v = np.linalg.qr(rng.standard_normal((o, o)) + 1j * rng.standard_normal((o, o)))[0]
    gamma_v = np.einsum("qabcdxy,ia,jb,kc,ld->qijklxy", gamma, v, v.conj(), v, v.conj())
    chi0_v = np.einsum("qabcdx,ia,jb,kc,ld->qijklx", chi0, v, v, v.conj(), v.conj())
    dense = []

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        n = op.shape[0]
        dense.append(np.column_stack([op.matvec(np.eye(n, dtype=np.complex128)[:, i]) for i in range(n)]))
        return np.ones(k), np.ones((n, k), dtype=np.complex128)

    monkeypatch.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
    for g, c in ((gamma, chi0), (gamma_v, chi0_v)):
        solve_eliashberg_lanczos(
            FourPoint(g, channel, nq, 0, 2, True, True, True, FrequencyNotation.PP),
            FourPoint(c, SpinChannel.NONE, nq, 0, 1, True, True, True, FrequencyNotation.PP),
            (0, 0),
        )
    ev, ev_v = (np.linalg.eigvals(m) for m in dense)

    # the matvec runs in complex64; the reading of legs 2, 4 as the output pair is off by 0.4 here
    assert np.abs(ev[:, None] - ev_v[None, :]).min(axis=1).max() < 1e-5 * np.abs(ev).max()


@pytest.mark.parametrize("o", [2, 3, 4, 5])
@pytest.mark.parametrize("channel", [SpinChannel.SING, SpinChannel.TRIP])
def test_degenerate_decoupled_bands_reproduce_single_band_kernel(monkeypatch, channel, o):
    """o decoupled degenerate bands give o single-band kernel copies with an o-fold spectrum."""
    nq, niv_pp, beta = (2, 2, 1), 2, 10.0
    nq_tot, n2 = int(np.prod(nq)), 2 * niv_pp
    config.lattice.nk = nq
    config.lattice.k_grid = bz.KGrid(nq, symmetries=[])
    config.sys.beta = beta
    config.eliashberg.n_eig = 2
    config.eliashberg.epsilon = 1e-10
    config.eliashberg.symmetry = "random"
    config.eliashberg.resolve_parity_sectors = False
    config.logger = MagicMock()

    rng = np.random.default_rng(21)
    shape_g1 = (nq_tot, 1, 1, 1, 1, n2, n2)
    gamma1 = rng.standard_normal(shape_g1) + 1j * rng.standard_normal(shape_g1)
    chi1 = rng.standard_normal(shape_g1[:-1]) + 1j * rng.standard_normal(shape_g1[:-1])

    gamma2 = np.zeros((nq_tot, o, o, o, o, n2, n2), dtype=complex)
    chi2 = np.zeros((nq_tot, o, o, o, o, n2), dtype=complex)
    for band in range(o):
        gamma2[:, band, band, band, band] = gamma1[:, 0, 0, 0, 0]
    for a in range(o):
        for c in range(o):
            chi2[:, a, c, c, a] = chi1[:, 0, 0, 0, 0]

    captured = []

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        n = op.shape[0]
        dense = np.column_stack([op.matvec(np.eye(n, dtype=np.complex64)[:, i]) for i in range(n)])
        captured.append(dense)
        lam, vec = np.linalg.eig(dense)
        order = np.argsort(lam.real)[::-1][:k]
        return lam.real[order], vec[:, order]

    with monkeypatch.context() as mp:
        mp.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
        solve_eliashberg_lanczos(
            FourPoint(gamma1.copy(), channel, nq, 0, 2, True, True, True, FrequencyNotation.PP),
            FourPoint(chi1.copy(), SpinChannel.NONE, nq, 0, 1, True, True, True, FrequencyNotation.PP),
            (0, 0),
        )
        solve_eliashberg_lanczos(
            FourPoint(gamma2, channel, nq, 0, 2, True, True, True, FrequencyNotation.PP),
            FourPoint(chi2, SpinChannel.NONE, nq, 0, 1, True, True, True, FrequencyNotation.PP),
            (0, 0),
        )
    m1, m2 = captured

    # gap flattening [k, a, b, v]: build the (a, b) sector masks of the multi-band gap space
    idx = np.arange(nq_tot * o * o * n2)
    a_idx = (idx // (o * n2)) % o
    b_idx = idx // n2 % o
    expected = np.zeros_like(m2)
    for band in range(o):
        sector = np.flatnonzero((a_idx == band) & (b_idx == band))
        expected[np.ix_(sector, sector)] = m1
    assert np.allclose(m2, expected, atol=1e-4)

    ev1 = np.linalg.eigvals(m1)
    ev2 = np.linalg.eigvals(m2)
    expected_ev = np.concatenate([np.tile(ev1, o), np.zeros(len(ev2) - o * len(ev1))])
    assert np.allclose(np.sort_complex(ev2), np.sort_complex(expected_ev), atol=1e-3)


def test_solver_thread_budget_derives_from_affinity(monkeypatch):
    """The solver thread budget is the affinity-mask size (at least 1) and falls back to 1 without the affinity API."""
    import os

    import dgamore.eliashberg_solver as es

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3}, raising=False)
    assert es._solver_thread_budget() == 4
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    assert es._solver_thread_budget() == 1


def test_apply_gamma_pp_momentum_parallel_path_is_bit_equal():
    """The momentum-parallel _apply_gamma_pp is bit-equal to serial, even when workers don't divide the batch."""
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(6)
    nqx, nqy, nqz, o, n2 = 3, 5, 1, 2, 4
    shape = (nqx, nqy, nqz, o, o, o, o, n2, n2)
    gamma_mm = _gamma_to_matmul_layout(
        (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    )
    gap_gg = (
        rng.standard_normal((nqx, nqy, nqz, o, o, n2)) + 1j * rng.standard_normal((nqx, nqy, nqz, o, o, n2))
    ).astype(np.complex64)
    serial = _apply_gamma_pp(gamma_mm, gap_gg, o)
    with ThreadPoolExecutor(max_workers=4) as executor:
        threaded = _apply_gamma_pp(gamma_mm, gap_gg, o, executor, 4)
    assert np.array_equal(threaded, serial)


def test_apply_gchi0_pp_momentum_parallel_path_is_bit_equal():
    """The momentum-parallel _apply_gchi0_pp is bit-equal to serial, even when workers don't divide the batch."""
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(7)
    nqx, nqy, nqz, o, v = 3, 5, 1, 2, 6
    chi0 = (
        rng.standard_normal((nqx, nqy, nqz, o, o, o, o, v)) + 1j * rng.standard_normal((nqx, nqy, nqz, o, o, o, o, v))
    ).astype(np.complex64)
    gap = (rng.standard_normal((nqx, nqy, nqz, o, o, v)) + 1j * rng.standard_normal((nqx, nqy, nqz, o, o, v))).astype(
        np.complex64
    )
    serial = _apply_gchi0_pp(_chi0_to_matmul_layout(chi0), gap.ravel(), o)
    with ThreadPoolExecutor(max_workers=4) as executor:
        threaded = _apply_gchi0_pp(_chi0_to_matmul_layout(chi0), gap.ravel(), o, executor, 4)
    assert np.array_equal(threaded, serial)


def test_openblas_thread_slot_cap_reads_back_compiled_maximum(monkeypatch):
    """The slot-cap probe reads an oversized clamped limit back as the smallest compiled OpenBLAS capacity."""
    import dgamore.eliashberg_solver as es

    selection = MagicMock(lib_controllers=[MagicMock(num_threads=64), MagicMock(num_threads=128)])
    monkeypatch.setattr(
        es, "ThreadpoolController", MagicMock(return_value=MagicMock(**{"select.return_value": selection}))
    )
    assert es._openblas_thread_slot_cap.__wrapped__() == 64
    assert selection.limit.call_args.kwargs["limits"] > 8192


def test_openblas_thread_slot_cap_is_none_without_openblas(monkeypatch):
    """The slot-cap probe returns None (no clamp) when no loaded library exposes the OpenBLAS API."""
    import dgamore.eliashberg_solver as es

    selection = MagicMock(lib_controllers=[])
    monkeypatch.setattr(
        es, "ThreadpoolController", MagicMock(return_value=MagicMock(**{"select.return_value": selection}))
    )
    assert es._openblas_thread_slot_cap.__wrapped__() is None
    assert selection.limit.call_count == 0
    monkeypatch.setattr(es, "_openblas_thread_slot_cap", MagicMock(return_value=None))
    assert es._clamp_to_openblas_slot_cap(96) == 96


def test_solver_thread_budgets_clamp_to_openblas_slot_cap(monkeypatch):
    """The solver thread budget is clamped to the compiled OpenBLAS thread capacity on wide affinity masks."""
    import dgamore.eliashberg_solver as es

    monkeypatch.setattr(es.os, "sched_getaffinity", lambda pid: set(range(256)), raising=False)
    monkeypatch.setattr(es, "_openblas_thread_slot_cap", MagicMock(return_value=64))
    assert es._solver_thread_budget() == 64


def test_solve_eliashberg_lanczos_runs_eigsh_inside_thread_budget(monkeypatch):
    """The in-memory solver pins the BLAS pool to one thread around eigsh so the executor doesn't nest BLAS."""
    import dgamore.eliashberg_solver as es

    nq, niv_pp = (2, 2, 1), 2
    nq_tot, n2 = int(np.prod(nq)), 2 * niv_pp
    config.lattice.nk = nq
    config.lattice.k_grid = bz.KGrid(nq, symmetries=[])
    config.sys.beta = 10.0
    config.eliashberg.n_eig = 1
    config.eliashberg.epsilon = 1e-10
    config.eliashberg.symmetry = "random"
    config.eliashberg.resolve_parity_sectors = False
    config.logger = MagicMock()

    rng = np.random.default_rng(4)
    shape = (nq_tot, 1, 1, 1, 1, n2, n2)
    gamma = FourPoint(
        (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)),
        SpinChannel.SING,
        nq,
        0,
        2,
        True,
        True,
        True,
        FrequencyNotation.PP,
    )
    chi0 = FourPoint(
        (rng.standard_normal(shape[:-1]) + 1j * rng.standard_normal(shape[:-1])),
        SpinChannel.NONE,
        nq,
        0,
        1,
        True,
        True,
        True,
        FrequencyNotation.PP,
    )

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        return np.ones(k), np.ones((op.shape[0], k), dtype=np.complex64)

    limits_seen = []
    from contextlib import contextmanager

    @contextmanager
    def fake_limits(limits):
        limits_seen.append(limits)
        yield

    with monkeypatch.context() as mp:
        mp.setattr(es, "_solver_thread_budget", MagicMock(return_value=3))
        mp.setattr(es, "threadpool_limits", fake_limits)
        mp.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
        solve_eliashberg_lanczos(gamma, chi0, (0, 0))
    assert limits_seen == [1]


def test_solve_eliashberg_lanczos_declares_the_dtype_and_logs_matvecs_thread_budget_and_resident_set(monkeypatch):
    """The operator carries the vertex dtype (no probe matvec) and the solve logs its matvecs, threads and RSS."""
    nq, niv_pp = (4, 2, 1), 2
    _grid_test_config(nq, niv_pp)
    config.eliashberg.resolve_parity_sectors = False
    gamma, chi0 = _random_pairing_vertex_and_bubble(nq, 1, niv_pp, 3)
    seen = []

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        seen.append(op.dtype)
        for _ in range(3):
            op.matvec(v0)
        return np.ones(k), np.ones((op.shape[0], k), dtype=np.complex64)

    with monkeypatch.context() as mp:
        mp.setattr(es, "_solver_thread_budget", MagicMock(return_value=1))
        mp.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
        solve_eliashberg_lanczos(gamma, chi0, (0, 0))
    messages = [call.args[0] for call in config.logger.info.call_args_list]
    assert seen == [np.dtype(np.complex64)]
    assert any("3 matvecs." in message for message in messages)
    assert any("thread budget" in message and ": 1 thread(s)" in message for message in messages)
    assert any("resident set" in message and "GB" in message for message in messages)


def test_solve_eliashberg_lanczos_gives_arpack_the_restarts_of_the_matvec_cap(monkeypatch):
    """ARPACK, which counts restarts, gets as many as keep one attempt within LANCZOS_MATVECS operator applications."""
    nq, niv_pp = (4, 2, 1), 2
    _grid_test_config(nq, niv_pp)
    config.eliashberg.resolve_parity_sectors = False
    gamma, chi0 = _random_pairing_vertex_and_bubble(nq, 1, niv_pp, 3)
    seen = []

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        seen.append((k, ncv, maxiter))
        return np.ones(k), np.ones((op.shape[0], k), dtype=np.complex64)

    with monkeypatch.context() as mp:
        mp.setattr(es, "_solver_thread_budget", MagicMock(return_value=1))
        mp.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
        solve_eliashberg_lanczos(gamma, chi0, (0, 0))
    assert seen and all(maxiter == (es.LANCZOS_MATVECS - ncv) // (ncv - k) + 1 for k, ncv, maxiter in seen)


def test_in_memory_matvec_threads_the_bubble_multiply(monkeypatch):
    """With a thread budget above one the in-memory matvec hands its executor to the bubble multiply as well."""
    from unittest.mock import create_autospec

    nq, niv_pp = (4, 2, 1), 2
    _grid_test_config(nq, niv_pp)
    config.eliashberg.resolve_parity_sectors = False
    gamma, chi0 = _random_pairing_vertex_and_bubble(nq, 1, niv_pp, 3)
    spy = create_autospec(es._apply_gchi0_pp, wraps=es._apply_gchi0_pp)

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        op.matvec(v0)
        return np.ones(k), np.ones((op.shape[0], k), dtype=np.complex64)

    with monkeypatch.context() as mp:
        mp.setattr(es, "_solver_thread_budget", MagicMock(return_value=3))
        mp.setattr(es, "_apply_gchi0_pp", spy)
        mp.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
        solve_eliashberg_lanczos(gamma, chi0, (0, 0))
    assert spy.call_count == 1 and spy.call_args.args[3] is not None and spy.call_args.args[4] == 3


def test_solve_eliashberg_lanczos_parities_subset_solves_only_requested(monkeypatch):
    """Passing an explicit parities subset restricts the solve (and eigsh calls) to just those sectors."""
    nq, niv_pp = (4, 4, 1), 2
    config.eliashberg.n_eig = 2
    config.eliashberg.epsilon = 1e-10
    config.eliashberg.symmetry = "random"
    config.eliashberg.resolve_parity_sectors = True
    gamma, chi0 = _single_band_pp_operands(nq, niv_pp, seed=13)

    calls = []

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        calls.append(1)
        n = op.shape[0]
        return np.arange(k, 0, -1).astype(float), np.ones((n, k), dtype=np.complex64)

    with monkeypatch.context() as mp:
        mp.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
        result = solve_eliashberg_lanczos(gamma, chi0, (0, 0), parities=["odd"])

    assert set(result) == {"odd"} and len(calls) == 1


def test_solve_eliashberg_lanczos_hands_eigsh_the_floored_basis_size(monkeypatch):
    """eigsh is called with ncv = max(2 n_eig + 1, 12), capped to the problem size."""
    nq, niv_pp = (4, 4, 1), 2
    config.eliashberg.n_eig = 2
    config.eliashberg.epsilon = 1e-10
    config.eliashberg.symmetry = "random"
    config.eliashberg.resolve_parity_sectors = False
    gamma, chi0 = _single_band_pp_operands(nq, niv_pp, seed=13)
    seen = []

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        seen.append(ncv)
        return np.arange(k, 0, -1).astype(float), np.ones((op.shape[0], k), dtype=np.complex64)

    with monkeypatch.context() as mp:
        mp.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
        solve_eliashberg_lanczos(gamma, chi0, (0, 0))

    assert seen == [12]


def test_solve_eliashberg_lanczos_keeps_the_converged_subset_when_arpack_does_not_converge(monkeypatch):
    """An ArpackNoConvergence keeps the eigenpairs that did converge, sized off what came back, with a warning."""
    nq, niv_pp = (4, 4, 1), 2
    config.eliashberg.n_eig = 3
    config.eliashberg.epsilon = 1e-10
    config.eliashberg.symmetry = "random"
    config.eliashberg.resolve_parity_sectors = False
    gamma, chi0 = _single_band_pp_operands(nq, niv_pp, seed=13)

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        n = op.shape[0]
        raise es.sp.sparse.linalg.ArpackNoConvergence("no", np.array([0.5]), np.ones((n, 1), dtype=np.complex64))

    with monkeypatch.context() as mp:
        mp.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
        result = solve_eliashberg_lanczos(gamma, chi0, (0, 0))

    lambdas, gaps = result["none"]
    assert np.array_equal(lambdas, [0.5]) and len(gaps) == 1
    assert any("did not converge" in call.args[0] for call in config.logger.warning.call_args_list)


def _team_plan(hostnames, available=10**15, niv_pp=2):
    """Plans the team solve for fake ranks on the given hosts; ``available`` is one figure or a per-host dict."""
    comm, node_comm = MagicMock(), MagicMock()
    free = available if isinstance(available, dict) else {host: available for host in hostnames}
    comm.allgather.side_effect = lambda payload: [(hostnames.index(host), host, free[host]) for host in hostnames]
    return es.plan_lanczos_teams(comm, node_comm, 0, niv_pp)


def test_plan_lanczos_teams_gives_every_sector_of_one_node_its_own_team():
    """One node with enough ranks and memory hosts both channels at once, one team of equal size per sector."""
    _grid_test_config((4, 2, 1), 2)
    (round_one,) = _team_plan(["n0"] * 12)
    assert [team.ranks for team in round_one] == [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11)]
    assert all(team.host == "n0" and team.node_root == 0 for team in round_one)
    assert [team.sectors for team in round_one] == [
        ((SpinChannel.SING, "even"),),
        ((SpinChannel.SING, "odd"),),
        ((SpinChannel.TRIP, "even"),),
        ((SpinChannel.TRIP, "odd"),),
    ]


def test_plan_lanczos_teams_places_the_channels_on_different_nodes():
    """With two nodes the singlet channel lives on the first and the triplet on the second, each split into teams."""
    _grid_test_config((4, 2, 1), 2)
    (round_one,) = _team_plan(["a"] * 4 + ["b"] * 4)
    assert [(team.host, team.node_root, team.ranks) for team in round_one] == [
        ("a", 0, (0, 1)),
        ("a", 0, (2, 3)),
        ("b", 4, (4, 5)),
        ("b", 4, (6, 7)),
    ]
    assert {channel for team in round_one[:2] for channel, _ in team.sectors} == {SpinChannel.SING}
    assert {channel for team in round_one[2:] for channel, _ in team.sectors} == {SpinChannel.TRIP}


def test_plan_lanczos_teams_solves_the_channels_one_after_another_when_both_windows_do_not_fit(monkeypatch):
    """A single node that cannot hold both vertex windows solves the channels in two rounds over all its ranks."""
    _grid_test_config((4, 2, 1), 2)
    monkeypatch.setattr(es, "lanczos_team_bytes", lambda *args: 1000 * args[5])
    rounds = _team_plan(["n0"] * 4, available=1500 / es.NODE_MEMORY_FRACTION)
    assert len(rounds) == 2
    assert [team.ranks for team in rounds[0]] == [(0, 1), (2, 3)]
    assert [team.sectors for team in rounds[0]] == [((SpinChannel.SING, "even"),), ((SpinChannel.SING, "odd"),)]
    assert [team.sectors for team in rounds[1]] == [((SpinChannel.TRIP, "even"),), ((SpinChannel.TRIP, "odd"),)]


def test_plan_lanczos_teams_spreads_the_sectors_evenly_over_the_nodes():
    """Three nodes host 2-1-1 sectors, four nodes one sector each with all of a node's ranks, and a fifth node idles."""
    _grid_test_config((4, 2, 1), 2)
    (round_one,) = _team_plan(["a", "a", "b", "b", "c", "c"])
    assert [(team.host, team.ranks, team.sectors) for team in round_one] == [
        ("a", (0,), ((SpinChannel.SING, "even"),)),
        ("a", (1,), ((SpinChannel.SING, "odd"),)),
        ("b", (2, 3), ((SpinChannel.TRIP, "even"),)),
        ("c", (4, 5), ((SpinChannel.TRIP, "odd"),)),
    ]
    (round_one,) = _team_plan(["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"])
    assert [(team.host, team.ranks) for team in round_one] == [
        ("a", (0, 1)),
        ("b", (2, 3)),
        ("c", (4, 5)),
        ("d", (6, 7)),
    ]
    assert [team.sectors for team in round_one] == [
        ((channel, parity),) for channel in (SpinChannel.SING, SpinChannel.TRIP) for parity in ("even", "odd")
    ]


def test_plan_lanczos_teams_spreads_each_channel_over_the_nodes_when_a_node_cannot_hold_its_share(monkeypatch):
    """Two nodes that cannot hold two sectors each solve the singlet then the triplet, one sector per node per round."""
    _grid_test_config((4, 2, 1), 2)
    monkeypatch.setattr(es, "lanczos_team_bytes", lambda *args: 1000 * args[6])
    rounds = _team_plan(["a", "a", "b", "b"], available=1500 / es.NODE_MEMORY_FRACTION)
    assert len(rounds) == 2
    assert [(team.host, team.ranks, team.sectors) for team in rounds[0]] == [
        ("a", (0, 1), ((SpinChannel.SING, "even"),)),
        ("b", (2, 3), ((SpinChannel.SING, "odd"),)),
    ]
    assert [(team.host, team.sectors) for team in rounds[1]] == [
        ("a", ((SpinChannel.TRIP, "even"),)),
        ("b", ((SpinChannel.TRIP, "odd"),)),
    ]


def test_plan_lanczos_teams_budgets_the_windows_with_their_real_point_count(monkeypatch):
    """The planner hands the byte model the number of points a window holds: the wedge's stars, else the grid."""
    _grid_test_config((4, 4, 1), 2)
    seen = []
    monkeypatch.setattr(es, "lanczos_team_bytes", lambda *args: seen.append(args) or 0)
    _team_plan(["n0"] * 4)
    assert seen[-1][8] == 16
    grid = bz.KGrid((4, 4, 1), symmetries=[bz.KnownSymmetries.X_INV, bz.KnownSymmetries.Y_INV])
    config.lattice.k_grid = grid
    _team_plan(["n0"] * 4)
    assert seen[-1][8] == len(es._wedge_orbits(grid)[0]) < 16


def test_plan_lanczos_teams_is_none_when_no_node_holds_one_channel(monkeypatch):
    """When even one channel's windows exceed a node's memory the plan is None and the distributed solve takes over."""
    _grid_test_config((4, 2, 1), 2)
    monkeypatch.setattr(es, "lanczos_team_bytes", lambda *args: 1000 * args[5])
    assert _team_plan(["n0"] * 4, available=900 / es.NODE_MEMORY_FRACTION) is None


def test_plan_lanczos_teams_checks_every_hosting_node_against_its_own_memory(monkeypatch):
    """A two-node plan fails on the triplet node's memory alone, although the singlet node has plenty."""
    _grid_test_config((4, 2, 1), 2)
    monkeypatch.setattr(es, "lanczos_team_bytes", lambda *args: 1000 * args[5])
    assert _team_plan(["a", "a", "b", "b"], available={"a": 10**9, "b": 900 / es.NODE_MEMORY_FRACTION}) is None
    (round_one,) = _team_plan(["a", "a", "b", "b"], available={"a": 10**9, "b": 1100 / es.NODE_MEMORY_FRACTION})
    assert [team.host for team in round_one] == ["a", "a", "b", "b"]


def test_plan_lanczos_teams_hands_a_short_node_several_sectors_per_team():
    """Fewer ranks than sectors on a node give every rank a team of one that solves its sectors in turn."""
    _grid_test_config((4, 2, 1), 2)
    (round_one,) = _team_plan(["n0"] * 3)
    assert [team.ranks for team in round_one] == [(0,), (1,), (2,)]
    assert round_one[0].sectors == ((SpinChannel.SING, "even"), (SpinChannel.TRIP, "odd"))
    assert round_one[1].sectors == ((SpinChannel.SING, "odd"),)
    assert round_one[2].sectors == ((SpinChannel.TRIP, "even"),)
    (lone,) = _team_plan(["n0"])
    assert lone[0].ranks == (0,) and len(lone[0].sectors) == 4


def _distributed_plan(hostnames, available=10**15, niv_pp=2):
    """Plans the node-distributed solve for fake ranks on the given hosts; ``available`` is one figure or per host."""
    comm, node_comm = MagicMock(), MagicMock()
    free = available if isinstance(available, dict) else {host: available for host in hostnames}
    comm.allgather.side_effect = lambda payload: [(hostnames.index(host), host, free[host]) for host in hostnames]
    return es.plan_distributed_solve(comm, node_comm, 0, niv_pp)


def test_plan_distributed_solve_gives_every_node_mirrored_frequency_pairs_and_a_momentum_range():
    """Three nodes own the frequency pairs (3, 4)+(2, 5), (1, 6) and (0, 7) of an 8-frequency box and 2-3-3 momenta."""
    _grid_test_config((4, 2, 1), 4)
    layout = _distributed_plan(["a", "a", "b", "b", "c", "c"], niv_pp=4)
    assert layout.nodes == ((0, 1), (2, 3), (4, 5)) and layout.stars is None
    assert [f.tolist() for f in layout.freqs] == [[2, 3, 4, 5], [1, 6], [0, 7]]
    assert [p.tolist() for p in layout.points] == [[0, 1], [2, 3, 4], [5, 6, 7]]


def test_plan_distributed_solve_leaves_the_nodes_beyond_the_frequency_pairs_without_frequencies():
    """With one frequency pair and three nodes the first node owns both frequencies, the others none but momenta."""
    _grid_test_config((4, 2, 1), 1)
    layout = _distributed_plan(["a", "b", "c"], niv_pp=1)
    assert [f.tolist() for f in layout.freqs] == [[0, 1], [], []]
    assert sum(len(p) for p in layout.points) == 8 and all(len(p) for p in layout.points)


def test_plan_distributed_solve_splits_the_wedge_by_whole_stars():
    """On a wedge grid every node owns a contiguous run of whole stars; together their members cover the grid once."""
    _grid_test_config((4, 4, 1), 2)
    grid = bz.KGrid((4, 4, 1), symmetries=[bz.KnownSymmetries.X_INV, bz.KnownSymmetries.Y_INV])
    config.lattice.k_grid = grid
    _, offsets, order, _ = es._wedge_orbits(grid)
    layout = _distributed_plan(["a", "b"])
    (s0, s1), (t0, t1) = layout.stars
    assert s0 == 0 and s1 == t0 and t1 == len(offsets) - 1
    assert sorted(np.concatenate(layout.points).tolist()) == list(range(16))
    assert layout.points[1].tolist() == order[offsets[t0] : offsets[t1]].tolist()


def test_plan_distributed_solve_takes_as_many_builders_as_every_node_holds(monkeypatch):
    """Rank 0's node holds three builders of 100 bytes beside its 50-byte extra in 400 bytes, the other node four."""
    _grid_test_config((4, 2, 1), 4)
    monkeypatch.setattr(es, "lanczos_distributed_bytes", lambda *args: 100 * args[9] + (50 if args[10] else 0))
    layout = _distributed_plan(["a"] * 4 + ["b"] * 4, available=400 / es.NODE_MEMORY_FRACTION, niv_pp=4)
    assert layout.builders == 3
    assert _distributed_plan(["a"] * 2 + ["b"] * 2, niv_pp=4).builders == 2


def test_plan_distributed_solve_raises_when_one_builder_per_node_does_not_fit(monkeypatch):
    """When even one builder per node exceeds a node's memory the solve stops with a MemoryError."""
    _grid_test_config((4, 2, 1), 2)
    monkeypatch.setattr(es, "lanczos_distributed_bytes", lambda *args: 1000)
    with pytest.raises(MemoryError, match="distributed Eliashberg solve"):
        _distributed_plan(["a", "b"], available=900 / es.NODE_MEMORY_FRACTION)


def _single_rank_matmul_layout(gamma, norm):
    """Prepares the pairing vertex the way the single-rank solve does and returns its scaled matmul layout."""
    k_grid = config.lattice.k_grid
    prepared = deepcopy(gamma).map_to_full_bz(k_grid, k_grid.nk).decompress_q_dimension().fft(False)
    prepared.permute_orbitals("abcd->cdab", False)
    layout = _gamma_to_matmul_layout(prepared.mat)
    layout *= norm
    return layout


def _auto_symmetry_vertex(nq, o, niv_pp, seed):
    """Installs an auto-symmetry cubic grid with antiunitary operations and draws a vertex on its irreducible BZ."""
    kx, ky, kz = np.meshgrid(*(2 * np.pi * np.arange(n) / n for n in nq), indexing="ij")
    h_k = np.zeros(nq + (o, o), dtype=complex)
    for band in range(o):
        h_k[..., band, band] = -2.0 * (np.cos(kx) + np.cos(ky) + np.cos(kz)) + 0.1 * band
    grid = bz.KGrid(nk=nq, symmetries=[bz.KnownSymmetries.AUTO])
    grid.specify_auto_symmetries(h_k, include_antiunitary=True)
    config.lattice.nk, config.lattice.k_grid = nq, grid
    rng = np.random.default_rng(seed)
    n2 = 2 * niv_pp
    mat = (rng.standard_normal((grid.nk_irr, o, o, o, o, n2, n2)) * 0.1 + 0.1j).astype(np.complex64)
    return FourPoint(mat, SpinChannel.SING, nq, 0, 2, False, True, True, FrequencyNotation.PP)


@pytest.mark.parametrize("chunk_bytes", [None, 2048])
@pytest.mark.parametrize("auto", [False, True])
def test_shared_vertex_window_matches_the_single_rank_layout_on_every_node_rank(monkeypatch, chunk_bytes, auto):
    """The node's ranks build the scaled matmul layout block-wise into one window equal to the single-rank one."""
    monkeypatch.setattr("dgamore.mpi_utils.MPI", conftest.FAKE_MPI)
    if chunk_bytes is not None:
        monkeypatch.setattr("dgamore.memory_estimator.TEAM_BUILD_CHUNK_BYTES", chunk_bytes)
    nq, o, niv_pp = (4, 2, 1), 2, 2
    _grid_test_config(nq, niv_pp)
    gamma = _auto_symmetry_vertex(nq, o, niv_pp, 3) if auto else _random_pairing_vertex_and_bubble(nq, o, niv_pp, 3)[0]
    assert config.lattice.k_grid.is_auto == auto
    norm = 0.5 / config.lattice.k_grid.nk_tot / config.sys.beta
    expected = _single_rank_matmul_layout(gamma, norm)

    def fn(comm, rank):
        node_comm = comm.Split_type(conftest.FAKE_MPI.COMM_TYPE_SHARED)
        source = deepcopy(gamma) if node_comm.Get_rank() == 0 else FourPoint(np.empty(0), SpinChannel.SING, nq)
        gamma_mm, win = es._build_shared_vertex_window(source, node_comm, norm)
        seen = np.array(gamma_mm)
        node_comm.Barrier()
        if win is not None:
            win.Free()
        return seen, source.mat is None

    _, res = conftest.run_parallel(3, fn, hostnames=["h", "h", "h"])
    assert all(np.array_equal(seen, expected) for seen, _ in res)
    assert res[0][1]


@pytest.mark.parametrize("phases", [(1, 1, 1), (1, -1, 1j)])
def test_orbital_permutation_is_gathered_to_the_values_its_einsum_sums(phases):
    """A constant orbital permutation with phases 1, -1, i, -i is gathered to the einsum's values, no other action."""
    rng = np.random.default_rng(2)
    g = (rng.standard_normal((3, 2, 1, 3, 3, 4)) + 1j * rng.standard_normal((3, 2, 1, 3, 3, 4))).astype(np.complex64)
    u = (np.eye(3)[[2, 0, 1]] * np.array(phases)[:, None]).astype(np.complex64)
    expected = np.einsum("ac,xyzcdv,bd->xyzabv", u, g, u)
    assert np.array_equal(es._permute_orbital_pair(g, u), expected)
    assert np.array_equal(es._rotate_orbital_pair(g, u), expected)
    assert np.array_equal(es._rotate_rows(g.reshape(6, 3, 3, 4), u, u), expected.reshape(6, 3, 3, 4))
    assert es._permute_orbital_pair(g, u + 1e-6) is None and es._permute_orbital_pair(g, np.ones_like(u)) is None


def test_inversion_action_takes_an_orbital_permutation_exact_and_keeps_any_other_action(monkeypatch):
    """A discovered action within 1e-8 of an orbital permutation with phases comes back exact, another one as found."""
    swap, rotation = np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0.6, 0.8], [0.8, -0.6]], dtype=complex)
    config.lattice.k_grid = bz.KGrid((2, 1, 1), symmetries=[])
    config.lattice.hamiltonian = MagicMock(get_local_u=MagicMock(return_value=LocalInteraction(np.zeros((2,) * 4))))
    monkeypatch.setattr(es, "find_inversion_orbital_unitary", lambda *args, **kwargs: swap + 1e-12)
    assert np.array_equal(es._inversion_action()[0], swap)
    monkeypatch.setattr(es, "find_inversion_orbital_unitary", lambda *args, **kwargs: rotation)
    assert es._inversion_action()[0] is rotation


@pytest.mark.parametrize("action", ["none", "swap", "momentum-dependent"])
def test_project_frequency_block_matches_the_block_of_the_full_projection(action):
    """A frequency block of the sector projector equals the full one, to rounding with a momentum-dependent action."""
    gap_shape = (4, 2, 1, 2, 2, 6)
    u = _orbital_actions(gap_shape[:3])[action]
    rng = np.random.default_rng(5)
    gap = (rng.standard_normal(gap_shape) + 1j * rng.standard_normal(gap_shape)).astype(np.complex64)
    for eps_t in (1, -1):
        for eps_p in (1, -1):
            full = es._project_gap_to_sector(gap.reshape(-1), gap_shape, eps_t, eps_p, u).reshape(gap_shape)
            for v0, v1 in ((0, 6), (0, 2), (2, 5), (5, 6)):
                block, expected = es._project_frequency_block(gap, v0, v1, eps_t, eps_p, u), full[..., v0:v1]
                exact = action != "momentum-dependent"
                assert np.array_equal(block, expected) if exact else np.allclose(block, expected, atol=1e-6)


def _matvec_references(monkeypatch, gamma, chi0, gap_shape, eps_list, u=None):
    """Captures the single-rank sector matvecs of both channels on random probes, keyed by (channel, eps_t)."""
    rng = np.random.default_rng(8)
    n = int(np.prod(gap_shape))
    probes = [(rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64) for _ in range(2)]
    references, captured = {}, []

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        captured.append(op)
        return np.ones(k), np.ones((op.shape[0], k), dtype=np.complex64)

    with monkeypatch.context() as mp:
        mp.setattr(es, "_solver_thread_budget", MagicMock(return_value=1))
        mp.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
        for channel in (SpinChannel.SING, SpinChannel.TRIP):
            source = deepcopy(gamma)
            source.channel = channel
            solve_eliashberg_lanczos(source, deepcopy(chi0), (0, 0), u=u)
            for eps_t, op in zip(eps_list, captured[-len(eps_list) :]):
                references[(channel, eps_t)] = [op.matvec(x) for x in probes]
    return probes, references


def _team_matvec_blocks(size, gamma, chi0, norm, gap_shape, o, probes, references, orbits, u=None):
    """Runs the team matvec on ``size`` fake ranks of one node and returns every rank's output blocks per sector."""
    nq = gap_shape[:3]

    def fn(comm, rank):
        node_comm = comm.Split_type(conftest.FAKE_MPI.COMM_TYPE_SHARED)
        chi0_shared, chi0_win = mu.build_node_shared_array(
            node_comm, lambda: deepcopy(chi0).decompress_q_dimension().mat
        )
        windows, wins = {}, [chi0_win]
        for channel in (SpinChannel.SING, SpinChannel.TRIP):
            source = deepcopy(gamma) if node_comm.Get_rank() == 0 else FourPoint(np.empty(0), channel, nq)
            source.channel = channel
            points = None if orbits is None else orbits[0]
            windows[channel], win = es._build_shared_vertex_window(source, node_comm, norm, wedge_points=points)
            wins.append(win)
        scratch = [mu.allocate_node_shared_array(comm, gap_shape, windows[SpinChannel.SING].dtype) for _ in range(4)]
        apply_block, (v0, v1) = es._team_matvec(
            comm, windows, _chi0_to_matmul_layout(chi0_shared), [a for a, _ in scratch], gap_shape, o, orbits, u
        )
        outputs = {}
        for channel, eps_t in references:
            eps_p = None if eps_t is None else (1 if channel == SpinChannel.SING else -1) * eps_t
            outputs[(channel, eps_t)] = [
                apply_block(channel, eps_t, eps_p, x.reshape(gap_shape)[..., v0:v1]) for x in probes
            ]
        comm.Barrier()
        for win in wins + [w for _, w in scratch]:
            if win is not None:
                win.Free()
        return outputs

    return conftest.run_parallel(size, fn, hostnames=["h"] * size)[1]


def _assemble_blocks(res, key, i):
    """Joins the ranks' frequency blocks of one matvec output back into the flattened gap vector."""
    return np.concatenate([r[key][i] for r in res], axis=-1).reshape(-1)


@pytest.mark.parametrize("size", [1, 2, 3, 5])
@pytest.mark.parametrize("o", [1, 2])
@pytest.mark.parametrize("projected", [False, True])
def test_team_matvec_matches_the_single_rank_matvec_bit_for_bit(monkeypatch, size, o, projected):
    """The team matvec over node-shared windows equals the single-rank sector matvec bit for bit, raw and projected."""
    nq, niv_pp = (4, 2, 1), 2
    _grid_test_config(nq, niv_pp)
    config.eliashberg.resolve_parity_sectors = projected
    gamma, chi0 = _random_pairing_vertex_and_bubble(nq, o, niv_pp, 3)
    gap_shape = nq + (o, o, 2 * niv_pp)
    probes, references = _matvec_references(monkeypatch, gamma, chi0, gap_shape, (1, -1) if projected else (None,))
    norm = 0.5 / config.lattice.k_grid.nk_tot / config.sys.beta
    monkeypatch.setattr("dgamore.mpi_utils.MPI", conftest.FAKE_MPI)
    res = _team_matvec_blocks(size, gamma, chi0, norm, gap_shape, o, probes, references, None)
    for key, expected in references.items():
        for i, ref in enumerate(expected):
            assert np.array_equal(_assemble_blocks(res, key, i), ref)


@pytest.mark.parametrize("size", [1, 3])
@pytest.mark.parametrize("action", ["swap", "momentum-dependent"])
def test_team_matvec_with_an_orbital_action_matches_the_single_rank_matvec_to_rounding(monkeypatch, size, action):
    """With an orbital action of the inversion the projected team matvec equals the single-rank one to rounding."""
    nq, niv_pp, o = (4, 2, 1), 2, 2
    _grid_test_config(nq, niv_pp)
    config.eliashberg.resolve_parity_sectors = True
    gamma, chi0 = _random_pairing_vertex_and_bubble(nq, o, niv_pp, 3)
    gap_shape = nq + (o, o, 2 * niv_pp)
    u = _orbital_actions(nq)[action]
    probes, references = _matvec_references(monkeypatch, gamma, chi0, gap_shape, (1, -1), u)
    norm = 0.5 / config.lattice.k_grid.nk_tot / config.sys.beta
    monkeypatch.setattr("dgamore.mpi_utils.MPI", conftest.FAKE_MPI)
    res = _team_matvec_blocks(size, gamma, chi0, norm, gap_shape, o, probes, references, None, u)
    for key, expected in references.items():
        for i, ref in enumerate(expected):
            assert np.max(np.abs(_assemble_blocks(res, key, i) - ref)) <= 1e-5 * np.max(np.abs(ref))


def _wedge_vertex(nq, o, niv_pp, seed, grid):
    """Installs ``grid`` as the config grid and draws a symmetric random pairing vertex on its irreducible wedge."""
    from dgamore import symmetry_reduction as sr

    config.lattice.nk, config.lattice.k_grid = nq, grid
    rng = np.random.default_rng(seed)
    nk, n2 = grid.nk_tot, 2 * niv_pp
    full = rng.standard_normal((nk, o, o, o, o, n2, n2)) * 0.1 + 0.1j
    if grid.is_auto:
        # average over the discovered group so the vertex carries every operation, little groups included
        elements = {tuple(sr._g_action_on_kgrid(g, nq)): g for g in grid._auto_group}
        symmetric = np.zeros_like(full)
        for action, g in elements.items():
            symmetric[list(action)] += np.einsum(
                "ap,bq,cr,ds,kpqrs...->kabcd...", g.U, g.U.conj(), g.U, g.U.conj(), full
            )
        full = symmetric / len(elements)
        us = grid._auto_us.reshape(nk, o, o)[grid.irrk_ind]
        wedge = np.stack(
            [
                np.einsum("ap,bq,cr,ds,pqrs...->abcd...", u.conj().T, u.T, u.conj().T, u.T, full[r])
                for r, u in zip(grid.irrk_ind, us)
            ]
        )
    else:
        wedge = full[grid.irrk_ind]
    return FourPoint(wedge.astype(np.complex64), SpinChannel.SING, nq, 0, 2, False, True, True, FrequencyNotation.PP)


def _rotating_auto_grid(nq, phase=0.0):
    """Builds an auto-symmetry grid of a two-orbital p_x/p_y model whose x-y mirror rotates the orbitals."""
    kx, ky, _ = np.meshgrid(*(2 * np.pi * np.arange(n) / n for n in nq), indexing="ij")
    h_k = np.zeros(nq + (2, 2), dtype=complex)
    h_k[..., 0, 0] = -2.0 * np.cos(kx) - 0.6 * np.cos(ky)
    h_k[..., 1, 1] = -2.0 * np.cos(ky) - 0.6 * np.cos(kx)
    h_k[..., 0, 1] = 0.3 * np.exp(1j * phase) * np.sin(kx) * np.sin(ky)
    h_k[..., 1, 0] = np.conj(h_k[..., 0, 1])
    grid = bz.KGrid(nk=nq, symmetries=[bz.KnownSymmetries.AUTO])
    grid.specify_auto_symmetries(h_k)
    return grid


def _sheared_auto_grid(nq):
    """Builds an auto-symmetry grid of a p_x/p_y model on the triangular lattice; its rotations shear the grid axes."""
    k1, k2, _ = np.meshgrid(*(2 * np.pi * np.arange(n) / n for n in nq), indexing="ij")
    h_k = np.zeros(nq + (2, 2), dtype=complex)
    for phase, angle in ((k1, 0.0), (k2, np.pi / 3), (k2 - k1, 2 * np.pi / 3)):
        d = np.array([np.cos(angle), np.sin(angle)])
        h_k += 2.0 * np.cos(phase)[..., None, None] * (0.3 * np.eye(2) + 0.7 * np.outer(d, d))
    grid = bz.KGrid(nk=nq, symmetries=[bz.KnownSymmetries.AUTO])
    grid.specify_auto_symmetries(h_k)
    return grid


def test_wedge_orbits_follow_the_operations_that_shear_the_grid_axes():
    """On the triangular lattice every operation of the group merges real-space stars: they are the irreducible zone."""
    grid = _sheared_auto_grid((6, 6, 1))
    points, _, _, us = es._wedge_orbits(grid)
    assert len(grid._auto_group) == 12 and len(points) == grid.nk_irr
    assert all(np.allclose(us[point], np.eye(2)) for point in points)


def test_wedge_window_points_shrink_only_under_point_like_operations():
    """Point-like operations shrink the window below the grid; a symmetry-free grid keeps every point."""
    nq = (4, 4, 1)
    assert es.wedge_window_points(bz.KGrid(nq, symmetries=[])) == 16
    assert es.wedge_window_points(bz.KGrid(nq, symmetries=[bz.KnownSymmetries.X_INV, bz.KnownSymmetries.Y_INV])) < 16
    assert es.wedge_window_points(_rotating_auto_grid(nq)) < 16


def test_wedge_orbits_partition_the_grid_by_star():
    """Every grid index appears once, grouped by star; on the auto grid the stars are its irreducible zone."""
    grid = bz.KGrid((4, 4, 1), symmetries=[bz.KnownSymmetries.X_INV, bz.KnownSymmetries.Y_INV])
    points, offsets, order, us = es._wedge_orbits(grid)
    assert sorted(order.tolist()) == list(range(grid.nk_tot)) and offsets[-1] == grid.nk_tot and us is None
    inv = grid.irrk_inv.ravel()
    for r in range(grid.nk_irr):
        assert set(inv[order[offsets[r] : offsets[r + 1]]]) == {r} and inv[points[r]] == r
    auto = _rotating_auto_grid((4, 4, 1))
    points, offsets, order, us = es._wedge_orbits(auto)
    assert auto.nk_irr == len(points) < auto.nk_tot and us.shape == (auto.nk_tot, 2, 2)
    assert all(np.allclose(us[point], np.eye(2)) for point in points)


def test_wedge_orbits_take_orbital_permutations_exact_and_keep_any_other_rotation(monkeypatch):
    """Star rotations within 1e-8 of orbital permutations with phases come back exact, any others as discovered."""
    grid = _rotating_auto_grid((4, 4, 1))
    rep, us = es.point_group_orbits(grid._auto_group, (4, 4, 1))
    exact = np.round(us)
    assert np.allclose(us, exact, atol=1e-8) and not np.allclose(exact, np.eye(2))
    for found, expected in ((exact + 1e-12, exact), (exact * np.exp(0.3j), None)):
        monkeypatch.setattr(es, "point_group_orbits", lambda *args: (rep, found))
        es._wedge_orbits.cache_clear()
        rotations = es._wedge_orbits(grid)[3]
        assert rotations is found if expected is None else np.array_equal(rotations, expected)
    es._wedge_orbits.cache_clear()


@pytest.mark.parametrize("rotation", ["none", "permutation", "unitary"])
def test_contract_stars_gives_every_star_the_product_it_takes_alone(rotation):
    """A batch of stars equals the stars contracted one by one: bit for bit without rotations or with permutations."""
    rng, n_stars, m, o, nv = np.random.default_rng(7), 5, 4, 2, 3
    oo, rows = o * o, o * o * nv

    def draw(*shape):
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)

    gamma, rhs, w = draw(n_stars, rows, rows), draw(n_stars * m, rows), None
    if rotation != "none":
        quarter_turn = np.where(rng.integers(0, 2, (n_stars * m, 1, 1)) == 1, np.array([[0, 1], [-1, 0]]), np.eye(2))
        u = np.linalg.qr(draw(n_stars * m, o, o))[0] if rotation == "unitary" else quarter_turn.astype(np.complex64)
        w = np.einsum("kab,kcd->kacbd", u.conj(), u.conj()).reshape(n_stars * m, oo, oo)

    def alone(star):
        cols, w_star = rhs[star * m : (star + 1) * m].T, None if w is None else w[star * m : (star + 1) * m]
        if w_star is not None:
            cols = np.einsum("jab,apj->bpj", w_star.conj(), cols.reshape(oo, nv, -1)).reshape(rows, -1)
        out = gamma[star] @ cols
        if w_star is not None:
            out = np.einsum("jab,bvj->avj", w_star, out.reshape(oo, nv, -1)).reshape(rows, -1)
        return out.T

    got, expected = es._contract_stars(gamma, rhs, w, nv), np.concatenate([alone(star) for star in range(n_stars)])
    assert np.allclose(got, expected, atol=1e-4) if rotation == "unitary" else np.array_equal(got, expected)


def test_star_batches_run_over_consecutive_stars_of_one_size_within_the_budget(monkeypatch):
    """A batch holds consecutive stars of one size up to the byte budget; a star above the budget runs alone."""
    monkeypatch.setattr(es, "STAR_BATCH_BYTES", 64)
    offsets = np.array([0, 1, 3, 5, 7, 9, 17, 25])  # star sizes 1, 2, 2, 2, 2, 8, 8 at 16 bytes per member
    assert es._star_batches(offsets, 0, 7, 16) == [(0, 1), (1, 3), (3, 5), (5, 6), (6, 7)]
    assert es._star_batches(offsets, 2, 4, 16) == [(2, 4)] and es._star_batches(offsets, 3, 3, 16) == []


@pytest.mark.parametrize("size", [1, 3])
@pytest.mark.parametrize("grid_kind", ["explicit", "auto", "auto-complex", "auto-sheared"])
def test_wedge_team_matvec_matches_the_single_rank_matvec_to_rounding(monkeypatch, size, grid_kind):
    """Star-grouped contractions on the real-space wedge reproduce the full-grid sector matvec to rounding."""
    nq, niv_pp, o = (4, 4, 1), 2, 2
    _grid_test_config(nq, niv_pp)
    if grid_kind == "explicit":
        symmetries = [bz.KnownSymmetries.X_INV, bz.KnownSymmetries.Y_INV, bz.KnownSymmetries.X_Y_SYM]
        grid = bz.KGrid(nq, symmetries=symmetries)
    elif grid_kind == "auto-sheared":
        grid = _sheared_auto_grid(nq)
        assert len(es._wedge_orbits(grid)[0]) == grid.nk_irr
    else:
        grid = _rotating_auto_grid(nq, phase=np.pi / 4 if grid_kind == "auto-complex" else 0.0)
        assert not np.allclose(grid._auto_us, np.eye(2))
        assert (np.max(np.abs(grid._auto_us.imag)) > 0.5) == (grid_kind == "auto-complex")
    gamma = _wedge_vertex(nq, o, niv_pp, 3, grid)
    _, chi0 = _random_pairing_vertex_and_bubble(nq, o, niv_pp, 5)
    gap_shape = nq + (o, o, 2 * niv_pp)
    probes, references = _matvec_references(monkeypatch, gamma, chi0, gap_shape, (1, -1))
    norm = 0.5 / grid.nk_tot / config.sys.beta
    monkeypatch.setattr("dgamore.mpi_utils.MPI", conftest.FAKE_MPI)
    res = _team_matvec_blocks(size, gamma, chi0, norm, gap_shape, o, probes, references, es._wedge_orbits(grid))
    for key, expected in references.items():
        for i, ref in enumerate(expected):
            got = _assemble_blocks(res, key, i)
            assert np.max(np.abs(got - ref)) <= 1e-5 * np.max(np.abs(ref))


def _distributed_shares(comm, niv_pp, builders=None):
    """The node communicator, the node-distributed layout (optionally with a fixed builder count) and the distributor
    of the irreducible momenta, for one fake rank."""
    node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
    layout = es.plan_distributed_solve(comm, node_comm, 10**15, niv_pp)
    if builders is not None:
        layout = es.DistributedLayout(layout.nodes, layout.freqs, layout.points, layout.stars, builders)
    return node_comm, layout, MpiDistributor(ntasks=config.lattice.k_grid.nk_irr, comm=comm)


@pytest.mark.parametrize("hostnames", [["a"], ["a", "a", "b", "b"], ["a", "b", "c"]])
@pytest.mark.parametrize("kind", ["full", "auto", "wedge", "wedge-auto-complex"])
@pytest.mark.parametrize("builders", [None, 1])
def test_distributed_window_holds_the_rows_of_the_single_rank_layout(monkeypatch, hostnames, kind, builders):
    """Every node's window holds its rows of the single-rank scaled matmul layout bit for bit; the vertex is used up."""
    monkeypatch.setattr("dgamore.mpi_utils.MPI", FAKE_MPI)
    monkeypatch.setattr(es, "MPI", FAKE_MPI)
    monkeypatch.setattr(mu, "socket", conftest.FAKE_SOCKET)
    monkeypatch.setattr("dgamore.memory_estimator.TEAM_BUILD_CHUNK_BYTES", 2048)
    nq, o, niv_pp = ((4, 2, 1) if kind in ("full", "auto") else (4, 4, 1)), 2, 2
    _grid_test_config(nq, niv_pp)
    if kind == "full":
        gamma = _random_pairing_vertex_and_bubble(nq, o, niv_pp, 3)[0]
    elif kind == "auto":
        gamma = _auto_symmetry_vertex(nq, o, niv_pp, 3)
    else:
        grid = (
            _rotating_auto_grid(nq, phase=np.pi / 4)
            if kind == "wedge-auto-complex"
            else bz.KGrid(nq, symmetries=[bz.KnownSymmetries.X_INV, bz.KnownSymmetries.Y_INV])
        )
        gamma = _wedge_vertex(nq, o, niv_pp, 3, grid)
    k_grid = config.lattice.k_grid
    norm = 0.5 / k_grid.nk_tot / config.sys.beta
    rows = o * o * 2 * niv_pp
    expected = _single_rank_matmul_layout(gamma, norm).reshape(k_grid.nk_tot, rows, rows)

    def fn(comm, rank):
        node_comm, layout, dist = _distributed_shares(comm, niv_pp, builders)
        share = FourPoint(
            gamma.mat[dist.my_slice].copy(), gamma.channel, nq, 0, 2, False, True, True, FrequencyNotation.PP
        )
        window, win = es._build_distributed_window(share, dist, node_comm, layout, norm)
        seen = np.array(window)
        node = es._node_index(layout, rank)
        points = (
            layout.points[node] if layout.stars is None else es._wedge_orbits(k_grid)[0][slice(*layout.stars[node])]
        )
        node_comm.Barrier()
        if win is not None:
            win.Free()
        return seen, points, share.mat is None

    _, res = run_parallel(len(hostnames), fn, hostnames=hostnames)
    assert all(np.array_equal(seen, expected[points]) and consumed for seen, points, consumed in res)


def _node_matvec_outputs(hostnames, gamma, chi0, gap_shape, o, references, probes, u=None):
    """Runs the node-distributed matvec of both channels on fake ranks of the given hosts and returns, per rank, its
    output blocks per sector with its momentum rows and frequencies."""
    nq, nv = gap_shape[:3], gap_shape[-1]
    nk = int(np.prod(nq))
    norm = 0.5 / config.lattice.k_grid.nk_tot / config.sys.beta

    def fn(comm, rank):
        node_comm, layout, dist = _distributed_shares(comm, nv // 2)
        freqs = layout.freqs[es._node_index(layout, rank)]
        chi0_share, chi0_win = mu.build_node_shared_array(
            node_comm, lambda: np.ascontiguousarray(deepcopy(chi0).decompress_q_dimension().mat[..., freqs])
        )
        arrays, wins = es._distributed_scratch(node_comm, layout, rank, gap_shape, np.complex64)
        outputs = {}
        for channel in (SpinChannel.SING, SpinChannel.TRIP):
            share = FourPoint(
                gamma.mat[dist.my_slice].copy(), channel, nq, 0, 2, False, True, True, FrequencyNotation.PP
            )
            window, win = es._build_distributed_window(share, dist, node_comm, layout, norm)
            apply_block, _, _, (k0, k1) = es._node_team_matvec(
                comm, node_comm, layout, window, chi0_share, arrays, gap_shape, o, u
            )
            for key in [key for key in references if key[0] == channel]:
                eps_t = key[1]
                eps_p = None if eps_t is None else (1 if channel == SpinChannel.SING else -1) * eps_t
                blocks = [x.reshape(nk, o, o, nv)[k0:k1][..., freqs].reshape(-1) for x in probes]
                outputs[key] = [apply_block(channel, eps_t, eps_p, block) for block in blocks]
            del apply_block, window
            mu.free_shared_window(win, node_comm)
        del arrays, chi0_share
        for win in wins + [chi0_win]:
            mu.free_shared_window(win, node_comm)
        return outputs, (k0, k1), freqs

    return run_parallel(len(hostnames), fn, hostnames=hostnames)[1]


def _assemble_node_blocks(res, key, i, gap_shape):
    """Joins every rank's momentum-and-frequency block of one node-matvec output into the flattened gap vector."""
    nk, o, nv = int(np.prod(gap_shape[:3])), gap_shape[3], gap_shape[-1]
    full = np.zeros((nk, o, o, nv), dtype=np.complex64)
    for outputs, (k0, k1), freqs in res:
        full[k0:k1, ..., freqs] = outputs[key][i].reshape(k1 - k0, o, o, len(freqs))
    return full.reshape(-1)


def _node_matvec_setup(monkeypatch, nq, o, niv_pp, projected):
    """Patches the fake MPI into the solver and installs the test config of the node-distributed matvec tests."""
    monkeypatch.setattr("dgamore.mpi_utils.MPI", FAKE_MPI)
    monkeypatch.setattr(es, "MPI", FAKE_MPI)
    monkeypatch.setattr(mu, "socket", conftest.FAKE_SOCKET)
    _grid_test_config(nq, niv_pp)
    config.eliashberg.resolve_parity_sectors = projected


@pytest.mark.parametrize("hostnames", [["a"], ["a", "a"], ["a", "b"], ["a", "a", "b"], ["a", "b", "c"]])
@pytest.mark.parametrize("o", [1, 2])
@pytest.mark.parametrize("projected", [False, True])
def test_node_team_matvec_matches_the_single_rank_matvec_bit_for_bit(monkeypatch, hostnames, o, projected):
    """Spread over nodes by momentum and frequency pairs, the matvec equals the single-rank one bit for bit."""
    nq, niv_pp = (4, 2, 1), 2
    gamma, chi0 = _random_pairing_vertex_and_bubble(nq, o, niv_pp, 3)
    gap_shape = nq + (o, o, 2 * niv_pp)
    _node_matvec_setup(monkeypatch, nq, o, niv_pp, projected)
    probes, references = _matvec_references(monkeypatch, gamma, chi0, gap_shape, (1, -1) if projected else (None,))
    res = _node_matvec_outputs(hostnames, gamma, chi0, gap_shape, o, references, probes)
    for key, expected in references.items():
        for i, ref in enumerate(expected):
            assert np.array_equal(_assemble_node_blocks(res, key, i, gap_shape), ref)


@pytest.mark.parametrize("hostnames", [["a", "b"], ["a", "a", "b"]])
@pytest.mark.parametrize("action", ["swap", "momentum-dependent"])
def test_node_team_matvec_with_an_orbital_action_matches_the_single_rank_matvec_to_rounding(
    monkeypatch, hostnames, action
):
    """With an orbital action of the inversion the projected node matvec equals the single-rank one to rounding."""
    nq, niv_pp, o = (4, 2, 1), 2, 2
    gamma, chi0 = _random_pairing_vertex_and_bubble(nq, o, niv_pp, 3)
    gap_shape = nq + (o, o, 2 * niv_pp)
    u = _orbital_actions(nq)[action]
    _node_matvec_setup(monkeypatch, nq, o, niv_pp, True)
    probes, references = _matvec_references(monkeypatch, gamma, chi0, gap_shape, (1, -1), u)
    res = _node_matvec_outputs(hostnames, gamma, chi0, gap_shape, o, references, probes, u)
    for key, expected in references.items():
        for i, ref in enumerate(expected):
            got = _assemble_node_blocks(res, key, i, gap_shape)
            assert np.max(np.abs(got - ref)) <= 1e-5 * np.max(np.abs(ref))


@pytest.mark.parametrize("hostnames", [["a", "b"], ["a", "a", "b", "b", "c"]])
@pytest.mark.parametrize("grid_kind", ["explicit", "auto", "auto-complex"])
def test_node_team_matvec_on_wedge_windows_matches_the_single_rank_matvec_to_rounding(
    monkeypatch, hostnames, grid_kind
):
    """With every node holding the wedge rows of its stars the matvec reproduces the full-grid one to rounding."""
    nq, niv_pp, o = (4, 4, 1), 2, 2
    _node_matvec_setup(monkeypatch, nq, o, niv_pp, True)
    if grid_kind == "explicit":
        symmetries = [bz.KnownSymmetries.X_INV, bz.KnownSymmetries.Y_INV, bz.KnownSymmetries.X_Y_SYM]
        grid = bz.KGrid(nq, symmetries=symmetries)
    else:
        grid = _rotating_auto_grid(nq, phase=np.pi / 4 if grid_kind == "auto-complex" else 0.0)
    gamma = _wedge_vertex(nq, o, niv_pp, 3, grid)
    _, chi0 = _random_pairing_vertex_and_bubble(nq, o, niv_pp, 5)
    gap_shape = nq + (o, o, 2 * niv_pp)
    probes, references = _matvec_references(monkeypatch, gamma, chi0, gap_shape, (1, -1))
    res = _node_matvec_outputs(hostnames, gamma, chi0, gap_shape, o, references, probes)
    for key, expected in references.items():
        for i, ref in enumerate(expected):
            got = _assemble_node_blocks(res, key, i, gap_shape)
            assert np.max(np.abs(got - ref)) <= 1e-5 * np.max(np.abs(ref))


@pytest.mark.parametrize("hostnames", [["a"], ["a", "a", "b"], ["a", "b", "c"]])
@pytest.mark.parametrize("symmetry", ["random", "d-wave"])
@pytest.mark.parametrize("n_block", [1, 2])
def test_node_seed_blocks_are_the_single_rank_seeds(monkeypatch, hostnames, symmetry, n_block):
    """Every rank's seed block is its share of the single-rank seeds, a collapsed d-wave projection included."""
    nq, niv_pp, o = (4, 2, 1), 2, 1
    _, chi0 = _random_pairing_vertex_and_bubble(nq, o, niv_pp, 3)
    gap_shape = nq + (o, o, 2 * niv_pp)
    nk, nv = 8, 2 * niv_pp
    _node_matvec_setup(monkeypatch, nq, o, niv_pp, True)
    config.eliashberg.symmetry = symmetry
    sectors = (
        (SpinChannel.SING, 1, 1),
        (SpinChannel.SING, -1, -1),
        (SpinChannel.TRIP, -1, 1),
        (SpinChannel.TRIP, None, None),
    )
    expected = [
        es._sector_seeds(get_initial_gap_function(gap_shape, ch).flatten(), gap_shape, et, ep, n_block)
        for ch, et, ep in sectors
    ]

    def fn(comm, rank):
        node_comm, layout, _ = _distributed_shares(comm, niv_pp)
        freqs = layout.freqs[es._node_index(layout, rank)]
        arrays, wins = es._distributed_scratch(node_comm, layout, rank, gap_shape, np.complex64)
        chi0_share = np.ascontiguousarray(deepcopy(chi0).decompress_q_dimension().mat[..., freqs])
        window = np.zeros((len(layout.points[es._node_index(layout, rank)]), nv * o * o, nv * o * o), np.complex64)
        _, seed_block, _, (k0, k1) = es._node_team_matvec(
            comm, node_comm, layout, window, chi0_share, arrays, gap_shape, o
        )
        blocks = [seed_block(ch, et, ep, n_block) for ch, et, ep in sectors]
        del arrays
        for win in wins:
            mu.free_shared_window(win, node_comm)
        return blocks, (k0, k1), freqs

    _, res = run_parallel(len(hostnames), fn, hostnames=hostnames)
    for i, seeds in enumerate(expected):
        for b in range(n_block):
            full = np.zeros((nk, o, o, nv), dtype=np.complex64)
            for blocks, (k0, k1), freqs in res:
                full[k0:k1, ..., freqs] = blocks[i][b]
            assert np.array_equal(full.reshape(-1), seeds[b])


@pytest.mark.parametrize("hostnames", [["a"], ["a", "a", "b"], ["a", "b", "c"]])
def test_node_collect_assembles_every_vector_on_rank_0_alone(monkeypatch, hostnames):
    """The node shares of a vector reach rank 0's destination in their places; no other rank receives anything."""
    nq, niv_pp, o = (4, 2, 1), 2, 2
    gap_shape = nq + (o, o, 2 * niv_pp)
    nk, nv = 8, 2 * niv_pp
    _node_matvec_setup(monkeypatch, nq, o, niv_pp, True)
    vector = (np.arange(nk * o * o * nv) + 1j).astype(np.complex64)

    def fn(comm, rank):
        node_comm, layout, _ = _distributed_shares(comm, niv_pp)
        node = es._node_index(layout, rank)
        freqs = layout.freqs[node]
        arrays, wins = es._distributed_scratch(node_comm, layout, rank, gap_shape, np.complex64)
        chi0_share = np.zeros(nq + (o,) * 4 + (len(freqs),), np.complex64)
        window = np.zeros((len(layout.points[node]), nv * o * o, nv * o * o), np.complex64)
        _, _, collect, (k0, k1) = es._node_team_matvec(
            comm, node_comm, layout, window, chi0_share, arrays, gap_shape, o
        )
        out = np.zeros((vector.size, 2), dtype=np.complex64)[:, 1] if rank == 0 else None
        collect(vector.reshape(nk, o, o, nv)[k0:k1][..., freqs].reshape(-1), out)
        del arrays
        for win in wins:
            mu.free_shared_window(win, node_comm)
        return out

    _, res = run_parallel(len(hostnames), fn, hostnames=hostnames)
    assert np.array_equal(res[0], vector) and all(out is None for out in res[1:])


def _power_loop_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
    """Deterministic stand-in for eigsh: a short power iteration over the real matvec."""
    vec = v0.astype(np.complex64)
    for _ in range(6):
        vec = op.matvec(vec)
        vec /= np.linalg.norm(vec)
    lam = np.vdot(vec, op.matvec(vec)).real
    return np.array([lam] * k), np.repeat(vec[:, None], k, axis=1)


def _power_loop_team_arnoldi(apply_block, seed, n_eig, ncv, tol, max_matvec, comm, n_block=1):
    """Deterministic stand-in for the team Krylov-Schur: the same short power iteration on distributed blocks."""
    vec = seed.reshape(n_block, -1)[0].astype(np.complex64)
    for _ in range(6):
        vec = apply_block(vec).reshape(-1)
        vec /= np.sqrt(comm.allreduce(float(np.vdot(vec, vec).real)))
    lam = comm.allreduce(float(np.vdot(vec, apply_block(vec).reshape(-1)).real))
    return np.array([lam] * n_eig), np.ones((1, n_eig)), vec[None], 7


def _sectors_match(res, expected, rank):
    """Asserts one rank's sector results match the reference eigenvalues and, on rank 0, the gaps."""
    assert set(res) == set(expected)
    for key, (lambdas, gaps) in expected.items():
        assert np.allclose(res[key][0], lambdas, atol=1e-5)
        assert len(res[key][1]) == (len(gaps) if rank == 0 else 0)
        for got, ref in zip(res[key][1], gaps):
            assert np.allclose(got.mat, ref.mat, atol=1e-4)


def _test_matrix(n, seed, hermitian):
    """Draws a random complex matrix with a real spectrum: Hermitian, or a non-normal similarity transform of one."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    h = (a + a.conj().T) / 2
    if hermitian:
        return h
    similarity = np.eye(n) + 0.3 * (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(n)
    return similarity @ h @ np.linalg.inv(similarity)


@pytest.mark.parametrize("size", [1, 3])
@pytest.mark.parametrize("hermitian", [True, False])
def test_team_arnoldi_finds_the_eigenpairs_of_largest_real_part_on_distributed_blocks(size, hermitian):
    """The team Krylov-Schur returns the eigenpairs of largest real part, identical on every rank, Hermitian or not."""
    n, n_eig = 60, 3
    h = _test_matrix(n, 1, hermitian)
    expected = np.sort(np.linalg.eigvals(h).real)[::-1][:n_eig]
    seed = np.random.default_rng(2).standard_normal(n) + 0j

    def fn(comm, rank):
        bounds = np.linspace(0, n, comm.Get_size() + 1).astype(int)
        s0, s1 = int(bounds[rank]), int(bounds[rank + 1])
        apply_block = lambda block: (h @ np.concatenate(comm.allgather(block)))[s0:s1]
        lambdas, ritz, basis, n_matvec = es._team_arnoldi(apply_block, seed[s0:s1], n_eig, 12, 1e-10, 300, comm)
        return lambdas, np.concatenate(comm.allgather(ritz.T @ basis), axis=1), n_matvec

    _, res = run_parallel(size, fn)
    for lambdas, vectors, n_matvec in res:
        assert np.allclose(lambdas, expected, atol=1e-7) and n_matvec < 4 * n
        for lam, vec in zip(lambdas, vectors):
            assert np.linalg.norm(h @ vec - lam * vec) <= 1e-6 * abs(lam) and abs(np.linalg.norm(vec) - 1) < 1e-8


def test_team_arnoldi_follows_the_lead_where_the_ranks_small_eigensolves_differ(monkeypatch):
    """The Ritz pairs come from the team lead, so a rank whose LAPACK rounds differently keeps the lead's iteration."""
    n, n_eig = 60, 3
    h = _test_matrix(n, 1, False)
    seed = np.random.default_rng(2).standard_normal(n) + 0j
    real_eig = np.linalg.eig

    def skewed_eig(a):
        theta, ritz = real_eig(a)
        return (theta, ritz * (1 + 1e-6)) if conftest._rank.get() == 1 else (theta, ritz)

    monkeypatch.setattr(np.linalg, "eig", skewed_eig)

    def fn(comm, rank):
        bounds = np.linspace(0, n, comm.Get_size() + 1).astype(int)
        s0, s1 = int(bounds[rank]), int(bounds[rank + 1])
        apply_block = lambda block: (h @ np.concatenate(comm.allgather(block)))[s0:s1]
        lambdas, ritz, _, n_matvec = es._team_arnoldi(apply_block, seed[s0:s1], n_eig, 12, 1e-10, 300, comm)
        return lambdas, ritz, n_matvec

    _, res = run_parallel(3, fn)
    for lambdas, ritz, n_matvec in res[1:]:
        assert np.array_equal(lambdas, res[0][0]) and np.array_equal(ritz, res[0][1]) and n_matvec == res[0][2]


@pytest.mark.parametrize("size", [1, 3])
def test_team_arnoldi_finds_the_spectrum_of_a_sector_smaller_than_its_basis(size):
    """On an operator of rank 4 the Krylov space closes after four steps; the wanted eigenpairs still come out exact."""
    n, n_eig = 60, 3
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4)))
    h = q @ (q.conj().T @ _test_matrix(n, 1, True) @ q + 5 * np.eye(4)) @ q.conj().T
    expected = np.sort(np.linalg.eigvals(h).real)[::-1][:n_eig]
    seed = rng.standard_normal(n) + 1j * rng.standard_normal(n)

    def fn(comm, rank):
        bounds = np.linspace(0, n, comm.Get_size() + 1).astype(int)
        s0, s1 = int(bounds[rank]), int(bounds[rank + 1])
        apply_block = lambda block: (h @ np.concatenate(comm.allgather(block)))[s0:s1]
        lambdas, ritz, basis, _ = es._team_arnoldi(apply_block, seed[s0:s1], n_eig, 12, 1e-10, 300, comm)
        return lambdas, np.concatenate(comm.allgather(ritz.T @ basis), axis=1)

    _, res = run_parallel(size, fn)
    for lambdas, vectors in res:
        assert np.allclose(lambdas, expected, atol=1e-8)
        for lam, vec in zip(lambdas, vectors):
            assert np.linalg.norm(h @ vec - lam * vec) <= 1e-7 * abs(lam) and abs(np.linalg.norm(vec) - 1) < 1e-8


def test_team_arnoldi_returns_the_converged_subset_at_the_restart_limit():
    """Without restarts only the Ritz pairs converged in the first basis return, each within its residual bound."""
    n, n_eig = 60, 3
    h = _test_matrix(n, 4, False)
    seed = np.random.default_rng(5).standard_normal(n) + 0j
    comm = conftest.run_parallel(1, lambda comm, rank: comm)[1][0]
    lambdas, ritz, basis, _ = es._team_arnoldi(lambda block: h @ block, seed, n_eig, 12, 1e-2, 0, comm)
    blocks = ritz.T @ basis
    assert 0 < len(lambdas) < n_eig and blocks.shape == (len(lambdas), n)
    for lam, vec in zip(lambdas, blocks):
        assert np.linalg.norm(h @ vec - lam * vec) <= 1e-1 * abs(lam)


@pytest.mark.parametrize("max_matvec", [0, 30, 57])
def test_team_arnoldi_stops_at_the_first_full_basis_past_its_matvec_cap(max_matvec):
    """A solve that never converges stops at the first full basis that reaches its matvec cap, short of the next."""
    h = _test_matrix(60, 4, False)
    seed = np.random.default_rng(5).standard_normal(60) + 0j
    n_matvec = es._team_arnoldi(lambda block: h @ block, seed, 3, 12, 0.0, max_matvec, None)[3]
    assert max(max_matvec, 12) <= n_matvec < max(max_matvec, 12) + 12 - 3


def _doublet_problem(m):
    """Two exact copies of a non-normal operator with a real spectrum, and two seeds, the first confined to one copy."""
    rng = np.random.default_rng(7)
    first = np.concatenate([rng.standard_normal(m), np.zeros(m)])
    return np.kron(np.eye(2), _test_matrix(m, 6, False)), np.stack([first, rng.standard_normal(2 * m)]) + 0j


@pytest.mark.parametrize("size", [1, 3])
def test_team_arnoldi_block_finds_both_partners_of_every_doublet(size):
    """A seed confined to one copy reaches one partner per doublet, while two seeds give the block iteration both."""
    m, n_eig = 30, 4
    h, seeds = _doublet_problem(m)
    expected = np.sort(np.linalg.eigvals(h).real)[::-1][:n_eig]

    def fn(comm, rank):
        bounds = np.linspace(0, 2 * m, comm.Get_size() + 1).astype(int)
        s0, s1 = int(bounds[rank]), int(bounds[rank + 1])
        apply_block = lambda block: (h @ np.concatenate(comm.allgather(block)))[s0:s1]
        plain = es._team_arnoldi(apply_block, seeds[0, s0:s1], n_eig, 12, 1e-10, 300, comm)[0]
        lambdas, ritz, basis, _ = es._team_arnoldi(apply_block, seeds[:, s0:s1], n_eig, 12, 1e-10, 300, comm, 2)
        return plain, lambdas, np.concatenate(comm.allgather(ritz.T @ basis), axis=1)

    _, res = run_parallel(size, fn)
    for plain, lambdas, vectors in res:
        assert not np.allclose(plain, expected, atol=1e-7) and np.allclose(lambdas, expected, atol=1e-7)
        for lam, vec in zip(lambdas, vectors):
            assert np.linalg.norm(h @ vec - lam * vec) <= 1e-6 * abs(lam)


@pytest.mark.parametrize("size", [1, 3])
@pytest.mark.parametrize("n_block", [1, 2])
@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_team_arnoldi_continues_from_a_fresh_direction_when_the_operator_annihilates_a_basis_vector(
    size, n_block, weight
):
    """A first seed in the null space of the operator, or an operator that is zero, still gives the exact eigenpairs."""
    m, n_eig = 30, 3
    copies, seeds = _doublet_problem(m)
    h = np.kron(np.diag([0.0, weight]), copies[:m, :m])
    expected = np.sort(np.linalg.eigvals(h).real)[::-1][:n_eig]

    def fn(comm, rank):
        bounds = np.linspace(0, 2 * m, comm.Get_size() + 1).astype(int)
        s0, s1 = int(bounds[rank]), int(bounds[rank + 1])
        apply_block = lambda block: (h @ np.concatenate(comm.allgather(block)))[s0:s1]
        lambdas, ritz, basis, _ = es._team_arnoldi(
            apply_block, seeds[:n_block, s0:s1], n_eig, 12, 1e-10, 300, comm, n_block
        )
        return lambdas, np.concatenate(comm.allgather(ritz.T @ basis), axis=1)

    _, res = run_parallel(size, fn)
    for lambdas, vectors in res:
        assert np.allclose(lambdas, expected, atol=1e-7)
        for lam, vec in zip(lambdas, vectors):
            assert np.linalg.norm(h @ vec - lam * vec) <= 1e-6 * abs(lam) and abs(np.linalg.norm(vec) - 1) < 1e-8


@pytest.mark.parametrize("ncv", [7, 9])
def test_team_arnoldi_restarts_from_a_fresh_direction_when_the_last_image_of_a_fill_vanishes(ncv):
    """A block restart after an image that vanished in the fill continues from a fresh direction to the leading pair."""
    p, m = 4, 10
    rng = np.random.default_rng(0)
    b = rng.standard_normal((m, m))
    # a nilpotent shift block: the chain of the first seed vanishes after p steps
    h = np.zeros((p + m, p + m), dtype=complex)
    h[:p, :p], h[p:, p:] = np.eye(p, k=-1), b + b.T + 10 * np.eye(m)
    seeds = np.zeros((2, p + m), dtype=complex)
    seeds[0, 0], seeds[1, p:] = 1.0, rng.standard_normal(m)
    lambdas, ritz, basis, _ = es._team_arnoldi(lambda x: h @ x, seeds, 1, ncv, 1e-10, 300, None, 2)
    vec = ritz[:, 0] @ basis
    assert np.allclose(lambdas, np.linalg.eigvalsh(b + b.T + 10 * np.eye(m))[-1:], atol=1e-7)
    assert np.linalg.norm(h @ vec - lambdas[0] * vec) <= 1e-6 * abs(lambdas[0])


@pytest.mark.parametrize(
    "symmetries, nk, expected",
    [
        (bz.two_dimensional_square_symmetries(), (8, 8, 1), (2, 1, 2)),
        (bz.quasi_two_dimensional_square_symmetries(), (8, 8, 4), (2, 2, 2)),
        (bz.three_dimensional_cubic_symmetries(), (6, 6, 6), (3, 3, 3)),
        (bz.two_dimensional_nematic_symmetries(), (8, 8, 1), (1, 1, 1)),
        ([], (8, 8, 1), (1, 1, 1)),
    ],
)
def test_block_size_is_the_largest_multiplicity_the_grid_symmetry_forces(symmetries, nk, expected):
    """The block size is the largest irreducible dimension of the grid's group, per inversion parity when asked."""
    config.eliashberg.resolve_degenerate_multiplets = True
    grid = bz.KGrid(nk, symmetries)
    assert tuple(es.block_size(grid, parity) for parity in (None, 1, -1)) == expected


def test_block_size_is_one_while_resolve_degenerate_multiplets_is_off():
    """Without the flag every sector keeps the single-vector solve, whatever the grid's symmetry."""
    assert es.block_size(bz.KGrid((6, 6, 6), bz.three_dimensional_cubic_symmetries()), -1) == 1


def test_block_size_reads_the_discovered_group_on_an_auto_grid():
    """On an auto grid of the square lattice the discovered group forces doublets in the momentum-odd sectors only."""
    from dgamore.hamiltonian import Hamiltonian

    config.eliashberg.resolve_degenerate_multiplets = True
    grid = bz.KGrid((8, 8, 1), [bz.KnownSymmetries.AUTO])
    grid.specify_auto_symmetries(Hamiltonian().kinetic_one_band_2d_t_tp_tpp(1.0, -0.25, 0.12).get_ek(grid))
    assert (es.block_size(grid), es.block_size(grid, 1), es.block_size(grid, -1)) == (2, 1, 2)


@pytest.mark.parametrize(
    "hostnames, budget, wedge",
    [
        (h, 10**15, False)
        for h in (["a", "a", "b", "b"], ["a"] * 4, ["a"] * 3, ["a", "b", "c", "d"], ["a", "a", "b", "b", "c"])
    ]
    + [(["a", "a", "b", "b"], 1500 / es.NODE_MEMORY_FRACTION, False), (["a", "a", "b", "b"], 10**15, True)],
)
def test_solve_sectors_in_teams_reproduces_the_single_rank_sectors_and_delivers_the_gaps_to_rank_0(
    monkeypatch, hostnames, budget, wedge
):
    """Every team-solved sector (two rounds, wedge windows included) matches the single-rank solve; gaps on rank 0."""
    # the ranks are threads here: concurrent per-rank BLAS pins would race and leave the whole process single-threaded
    monkeypatch.setattr(es, "threadpool_limits", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr("dgamore.mpi_utils.MPI", FAKE_MPI)
    monkeypatch.setattr(es, "MPI", FAKE_MPI)
    monkeypatch.setattr(mu, "socket", conftest.FAKE_SOCKET)
    monkeypatch.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", _power_loop_eigsh)
    monkeypatch.setattr(es, "_team_arnoldi", _power_loop_team_arnoldi)
    if budget < 10**15:
        monkeypatch.setattr(es, "lanczos_team_bytes", lambda *args: 1000 * args[6])
    nq, o, niv_pp = ((4, 4, 1) if wedge else (4, 2, 1)), 1, 2
    _grid_test_config(nq, niv_pp)
    if wedge:
        grid = bz.KGrid(nq, symmetries=[bz.KnownSymmetries.X_INV, bz.KnownSymmetries.Y_INV])
        gamma_sing, gamma_trip = _wedge_vertex(nq, o, niv_pp, 3, grid), _wedge_vertex(nq, o, niv_pp, 5, grid)
        _, chi0 = _random_pairing_vertex_and_bubble(nq, o, niv_pp, 7)
    else:
        gamma_sing, chi0 = _random_pairing_vertex_and_bubble(nq, o, niv_pp, 3)
        gamma_trip, _ = _random_pairing_vertex_and_bubble(nq, o, niv_pp, 5)
    gamma_trip.channel = SpinChannel.TRIP
    ntasks = config.lattice.k_grid.nk_irr
    monkeypatch.setattr(BubbleGenerator, "create_generalized_chi0_q_pp_w0", lambda giwk, niv, k_grid: deepcopy(chi0))

    expected = {}
    for gamma in (gamma_sing, gamma_trip):
        for parity, value in solve_eliashberg_lanczos(deepcopy(gamma), deepcopy(chi0), (0, 0)).items():
            expected[(gamma.channel, parity)] = value

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        dist = MpiDistributor(ntasks=ntasks, comm=comm)
        shares = [
            FourPoint(gamma.mat[dist.my_slice].copy(), gamma.channel, nq, 0, 2, False, True, True, FrequencyNotation.PP)
            for gamma in (gamma_sing, gamma_trip)
        ]
        giwk = GreensFunction(np.zeros(nq + (o, o, 10), dtype=np.complex64), nk=nq)
        rounds = es.plan_lanczos_teams(comm, node_comm, budget, niv_pp)
        assert len(rounds) == (2 if budget < 10**15 else 1)
        return es._solve_sectors_in_teams(dist, comm, node_comm, shares[0], shares[1], giwk, niv_pp, rounds)

    _, results = run_parallel(len(hostnames), fn, hostnames=hostnames)
    for rank, res in enumerate(results):
        _sectors_match(res, expected, rank)


def _distributed_solve_operands(nq, o, niv_pp, wedge):
    """The singlet and triplet pairing vertices and the pp bubble of the distributed-solve tests."""
    if wedge:
        grid = bz.KGrid(nq, symmetries=[bz.KnownSymmetries.X_INV, bz.KnownSymmetries.Y_INV])
        gamma_sing, gamma_trip = _wedge_vertex(nq, o, niv_pp, 3, grid), _wedge_vertex(nq, o, niv_pp, 5, grid)
        _, chi0 = _random_pairing_vertex_and_bubble(nq, o, niv_pp, 7)
    else:
        gamma_sing, chi0 = _random_pairing_vertex_and_bubble(nq, o, niv_pp, 3)
        gamma_trip, _ = _random_pairing_vertex_and_bubble(nq, o, niv_pp, 5)
    gamma_trip.channel = SpinChannel.TRIP
    return gamma_sing, gamma_trip, chi0


def _run_distributed_solve(hostnames, nq, o, niv_pp, gamma_sing, gamma_trip, chi0, u=None):
    """Runs the node-distributed sector solve on fake ranks of the given hosts and returns every rank's results."""
    ntasks = config.lattice.k_grid.nk_irr

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        dist = MpiDistributor(ntasks=ntasks, comm=comm)
        shares = [
            FourPoint(gamma.mat[dist.my_slice].copy(), gamma.channel, nq, 0, 2, False, True, True, FrequencyNotation.PP)
            for gamma in (gamma_sing, gamma_trip)
        ]
        giwk = GreensFunction(np.zeros(nq + (o, o, 10), dtype=np.complex64), nk=nq)
        layout = es.plan_distributed_solve(comm, node_comm, 10**15, niv_pp)
        return es._solve_sectors_distributed(dist, comm, node_comm, shares[0], shares[1], giwk, niv_pp, layout, u)

    return run_parallel(len(hostnames), fn, hostnames=hostnames)[1]


@pytest.mark.parametrize(
    "hostnames, wedge",
    [(h, False) for h in (["a"], ["a", "a", "b", "b"], ["a", "b", "c"], ["a", "a", "b"])] + [(["a", "b", "b"], True)],
)
def test_solve_sectors_distributed_reproduces_the_single_rank_sectors_and_delivers_the_gaps_to_rank_0(
    monkeypatch, hostnames, wedge
):
    """Every sector solved across the nodes matches the single-rank solve; the gaps land on rank 0 alone."""
    monkeypatch.setattr(es, "threadpool_limits", lambda *args, **kwargs: nullcontext())
    _node_matvec_setup(monkeypatch, (4, 4, 1) if wedge else (4, 2, 1), 1, 2, True)
    monkeypatch.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", _power_loop_eigsh)
    monkeypatch.setattr(es, "_team_arnoldi", _power_loop_team_arnoldi)
    nq, o, niv_pp = config.lattice.nk, 1, 2
    gamma_sing, gamma_trip, chi0 = _distributed_solve_operands(nq, o, niv_pp, wedge)
    monkeypatch.setattr(BubbleGenerator, "create_generalized_chi0_q_pp_w0", lambda giwk, niv, k_grid: deepcopy(chi0))
    expected = {}
    for gamma in (gamma_sing, gamma_trip):
        for parity, value in solve_eliashberg_lanczos(deepcopy(gamma), deepcopy(chi0), (0, 0)).items():
            expected[(gamma.channel, parity)] = value
    for rank, res in enumerate(_run_distributed_solve(hostnames, nq, o, niv_pp, gamma_sing, gamma_trip, chi0)):
        _sectors_match(res, expected, rank)


@pytest.mark.parametrize(
    "hostnames, action, n_block",
    [(["a", "b"], "none", 1), (["a", "a", "b", "c"], "swap", 1), (["a", "b", "b"], "none", 2)],
)
def test_distributed_solve_finds_the_single_rank_eigenvalues_within_the_solver_tolerance(
    monkeypatch, hostnames, action, n_block
):
    """With the real eigensolvers, the block iteration included, every sector's eigenvalues agree with the
    single-rank solve to its tolerance."""
    monkeypatch.setattr(es, "threadpool_limits", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(es, "block_size", lambda k_grid, parity=None: n_block)
    nq, niv_pp = (4, 2, 1), 2
    o = 1 if action == "none" else 2
    _node_matvec_setup(monkeypatch, nq, o, niv_pp, True)
    config.eliashberg.epsilon = 1e-8
    u = _orbital_actions(nq)[action]
    gamma_sing, gamma_trip, chi0 = _distributed_solve_operands(nq, o, niv_pp, False)
    monkeypatch.setattr(BubbleGenerator, "create_generalized_chi0_q_pp_w0", lambda giwk, niv, k_grid: deepcopy(chi0))
    expected = {}
    for gamma in (gamma_sing, gamma_trip):
        for parity, value in solve_eliashberg_lanczos(deepcopy(gamma), deepcopy(chi0), (0, 0), u=u).items():
            expected[(gamma.channel, parity)] = value[0]
    for res in _run_distributed_solve(hostnames, nq, o, niv_pp, gamma_sing, gamma_trip, chi0, u):
        assert set(res) == set(expected)
        for key, lambdas in expected.items():
            assert np.allclose(res[key][0], lambdas, rtol=1e-5, atol=1e-6)


def _make_p_wave_doublet(nk: int = 6, n2: int = 4) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Builds orthonormal p_x/p_y-like gap columns sin(k_x) g(v) and sin(k_y) g(v) on a small single-band grid."""
    gap_shape = (nk, nk, 1, 1, 1, n2)
    k = 2 * np.pi * np.arange(nk) / nk
    g_v = np.linspace(1.0, 0.5, n2)
    px = (np.sin(k)[:, None, None, None, None, None] * g_v * np.ones(gap_shape)).ravel()
    py = (np.sin(k)[None, :, None, None, None, None] * g_v * np.ones(gap_shape)).ravel()
    px = px / np.linalg.norm(px)
    py = py / np.linalg.norm(py)
    return px.astype(np.complex128), py, gap_shape


def _mirror_y_column(column: np.ndarray, gap_shape: tuple) -> np.ndarray:
    """Applies the mirror k_y -> -k_y to a flattened gap column."""
    idx = (gap_shape[1] - np.arange(gap_shape[1])) % gap_shape[1]
    return column.reshape(gap_shape)[:, idx].ravel()


def test_symmetrize_degenerate_gaps_recovers_mirror_partners():
    """An oblique degenerate doublet is orthonormalized and rotated back to mirror-adapted p_x/p_y partners."""
    px, py, gap_shape = _make_p_wave_doublet()
    rng = np.random.default_rng(24)
    extra = rng.standard_normal(px.size) + 1j * rng.standard_normal(px.size)
    extra /= np.linalg.norm(extra)
    mix = np.array([[1.0, 0.6 + 0.3j], [0.2 - 0.4j, 0.8]])
    doublet = np.stack([px, py], axis=1) @ mix
    gaps = np.concatenate([doublet, extra[:, None]], axis=1)
    fixed = symmetrize_degenerate_gaps(np.array([0.5, 0.5, 0.2]), gaps, gap_shape)
    overlap = fixed[:, :2].conj().T @ fixed[:, :2]
    assert np.allclose(overlap, np.eye(2), atol=1e-12)
    assert np.allclose(_mirror_y_column(fixed[:, 0], gap_shape), fixed[:, 0], atol=1e-12)
    assert np.allclose(_mirror_y_column(fixed[:, 1], gap_shape), -fixed[:, 1], atol=1e-12)
    assert abs(np.vdot(fixed[:, 0], px)) > 1 - 1e-12
    assert abs(np.vdot(fixed[:, 1], py)) > 1 - 1e-12
    assert abs(np.vdot(fixed[:, 2], extra)) > 1 - 1e-12


def test_symmetrize_degenerate_gaps_is_idempotent():
    """Applying the symmetrization twice gives the same result as applying it once (fixed point)."""
    px, py, gap_shape = _make_p_wave_doublet()
    mix = np.array([[1.0, 0.5 - 0.2j], [0.3 + 0.1j, 1.0]])
    gaps = np.stack([px, py], axis=1) @ mix
    once = symmetrize_degenerate_gaps(np.array([0.7, 0.7]), gaps, gap_shape)
    twice = symmetrize_degenerate_gaps(np.array([0.7, 0.7]), once, gap_shape)
    assert np.allclose(once, twice, atol=1e-12)


def test_symmetrize_degenerate_gaps_skips_dependent_vectors():
    """A cluster of (numerically) linearly dependent vectors is not orthonormalized or rotated, only normalized."""
    px, _, gap_shape = _make_p_wave_doublet()
    gaps = np.stack([px, px * (1 + 1e-15)], axis=1)
    fixed = symmetrize_degenerate_gaps(np.array([0.5, 0.5]), gaps, gap_shape)
    # each column is the input up to normalization and a global phase: no S^{-1/2} amplification, no mirror rotation
    for col in range(2):
        overlap = np.vdot(gaps[:, col], fixed[:, col])
        assert np.isclose(abs(overlap), np.linalg.norm(gaps[:, col]) * np.linalg.norm(fixed[:, col]), rtol=1e-12)


def test_symmetrize_degenerate_gaps_phase_fixes_dependent_vectors():
    """Even the linearly dependent cluster obeys the phase convention: largest-magnitude element real and positive."""
    px, _, gap_shape = _make_p_wave_doublet()
    gaps = np.stack([px, px * (1 + 1e-15)], axis=1) * np.exp(1j * 0.7)
    fixed = symmetrize_degenerate_gaps(np.array([0.5, 0.5]), gaps, gap_shape)
    for col in range(2):
        assert np.isclose(np.linalg.norm(fixed[:, col]), 1.0, atol=1e-12)
        leading = fixed[np.argmax(np.abs(fixed[:, col])), col]
        assert leading.real > 0 and np.isclose(leading.imag, 0.0, atol=1e-12)


def test_symmetrize_degenerate_gaps_phase_fix_keeps_the_sign_of_noisy_d_wave_gaps():
    """The opposite-sign maxima of a d-wave gap are resolved by position, never by single-precision solver noise."""
    nk, n2, draws = 4, 4, 20
    gap_shape = (nk, nk, 1, 1, 1, n2)
    k = 2 * np.pi * np.arange(nk) / nk
    d_wave = ((np.cos(k)[:, None] - np.cos(k)[None, :])[:, :, None, None, None, None] * np.ones(gap_shape)).ravel()
    d_wave /= np.linalg.norm(d_wave)
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((d_wave.size, draws)) + 1j * rng.standard_normal((d_wave.size, draws))
    gaps = (d_wave[:, None] + 1e-5 * np.abs(d_wave).max() * noise).astype(np.complex64)
    fixed = symmetrize_degenerate_gaps(np.linspace(1.0, 0.1, draws), gaps, gap_shape)
    assert np.all((d_wave @ fixed).real > 0)


def _make_p_wave_triplet(nk: int = 4, n2: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple]:
    """Builds orthonormal p_x/p_y/p_z-like gap columns sin(k_i) g(v) on a small three-dimensional single-band grid."""
    gap_shape = (nk, nk, nk, 1, 1, n2)
    k = 2 * np.pi * np.arange(nk) / nk
    g_v = np.linspace(1.0, 0.5, n2)
    px = np.sin(k)[:, None, None, None, None, None] * g_v * np.ones(gap_shape)
    py = np.sin(k)[None, :, None, None, None, None] * g_v * np.ones(gap_shape)
    pz = np.sin(k)[None, None, :, None, None, None] * g_v * np.ones(gap_shape)
    columns = [(c.ravel() / np.linalg.norm(c)).astype(np.complex128) for c in (px, py, pz)]
    return columns[0], columns[1], columns[2], gap_shape


def _mirror_axis_column(column: np.ndarray, gap_shape: tuple, axis: int) -> np.ndarray:
    """Applies the single-axis mirror k_axis -> -k_axis to a flattened gap column."""
    idx = (gap_shape[axis] - np.arange(gap_shape[axis])) % gap_shape[axis]
    take = [slice(None)] * len(gap_shape)
    take[axis] = idx
    return column.reshape(gap_shape)[tuple(take)].ravel()


def test_symmetrize_degenerate_gaps_recovers_triplet_partners():
    """An oblique degenerate triplet is rotated to p_x/p_y/p_z partners ordered by the axis each one is odd under."""
    px, py, pz, gap_shape = _make_p_wave_triplet()
    rng = np.random.default_rng(7)
    mix = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    gaps = np.stack([px, py, pz], axis=1) @ mix
    fixed = symmetrize_degenerate_gaps(np.array([0.5, 0.5, 0.5]), gaps, gap_shape)
    assert np.allclose(fixed.conj().T @ fixed, np.eye(3), atol=1e-10)
    for col, (parent, odd_axis) in enumerate(((px, 0), (py, 1), (pz, 2))):
        assert abs(np.vdot(fixed[:, col], parent)) > 1 - 1e-10
        for axis in range(3):
            sign = -1.0 if axis == odd_axis else 1.0
            assert np.allclose(_mirror_axis_column(fixed[:, col], gap_shape, axis), sign * fixed[:, col], atol=1e-10)


def test_symmetrize_degenerate_gaps_triplet_is_idempotent():
    """Applying the symmetrization twice to a degenerate triplet gives the same result as applying it once."""
    px, py, pz, gap_shape = _make_p_wave_triplet()
    rng = np.random.default_rng(11)
    gaps = np.stack([px, py, pz], axis=1) @ (rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3)))
    lambdas = np.array([0.6, 0.6, 0.6])
    once = symmetrize_degenerate_gaps(lambdas, gaps, gap_shape)
    twice = symmetrize_degenerate_gaps(lambdas, once, gap_shape)
    assert np.allclose(once, twice, atol=1e-10)


def _make_d_wave_triplet(nk: int = 4, n2: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple]:
    """Builds orthonormal d_xy/d_xz/d_yz-like gap columns sin(k_i) sin(k_j) g(v) on a small three-dimensional grid."""
    gap_shape = (nk, nk, nk, 1, 1, n2)
    s = np.sin(2 * np.pi * np.arange(nk) / nk)
    g_v = np.linspace(1.0, 0.5, n2)
    dxy = s[:, None, None, None, None, None] * s[None, :, None, None, None, None] * g_v * np.ones(gap_shape)
    dxz = s[:, None, None, None, None, None] * s[None, None, :, None, None, None] * g_v * np.ones(gap_shape)
    dyz = s[None, :, None, None, None, None] * s[None, None, :, None, None, None] * g_v * np.ones(gap_shape)
    columns = [(c.ravel() / np.linalg.norm(c)).astype(np.complex128) for c in (dxy, dxz, dyz)]
    return columns[0], columns[1], columns[2], gap_shape


def test_symmetrize_degenerate_gaps_orders_two_axis_gaps_by_odd_axis_pair():
    """A degenerate d_xy/d_xz/d_yz triplet is resolved and ordered by the pair of axes each partner is odd under."""
    dxy, dxz, dyz, gap_shape = _make_d_wave_triplet()
    rng = np.random.default_rng(7)
    mix = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    gaps = np.stack([dxy, dxz, dyz], axis=1) @ mix
    fixed = symmetrize_degenerate_gaps(np.array([0.5, 0.5, 0.5]), gaps, gap_shape)
    assert np.allclose(fixed.conj().T @ fixed, np.eye(3), atol=1e-10)
    for col, (parent, odd_axes) in enumerate(((dxy, {0, 1}), (dxz, {0, 2}), (dyz, {1, 2}))):
        assert abs(np.vdot(fixed[:, col], parent)) > 1 - 1e-10
        for axis in range(3):
            sign = -1.0 if axis in odd_axes else 1.0
            assert np.allclose(_mirror_axis_column(fixed[:, col], gap_shape, axis), sign * fixed[:, col], atol=1e-10)


def test_orient_cluster_by_mirrors_falls_back_for_non_mirror_cluster():
    """_orient_cluster_by_mirrors returns None when the cluster vectors are not clean +/-1 mirror eigenstates."""
    gap_shape = (4, 4, 4, 1, 1, 4)
    rng = np.random.default_rng(3)
    n = int(np.prod(gap_shape))
    block, _ = np.linalg.qr(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))
    assert _orient_cluster_by_mirrors(block, gap_shape) is None


def test_orient_cluster_by_mirrors_falls_back_without_resolved_axes():
    """_orient_cluster_by_mirrors returns None on a single-k-point grid where no momentum axis is reflected."""
    gap_shape = (1, 1, 1, 1, 1, 4)
    block, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((4, 3)) + 0j)
    assert _orient_cluster_by_mirrors(block, gap_shape) is None


def _make_local_orbital_triplet(nk: int = 4, nb: int = 3, n2: int = 4) -> tuple[np.ndarray, tuple]:
    """Builds an orthonormal momentum-independent triplet of antisymmetric orbital gap functions g(v) e_{o1 o2}."""
    gap_shape = (nk, nk, nk, nb, nb, n2)
    g_v = np.linspace(1.0, 0.5, n2)
    columns = []
    for o1, o2 in ((0, 1), (0, 2), (1, 2)):
        c = np.zeros(gap_shape, dtype=np.complex128)
        c[:, :, :, o1, o2] = g_v
        c[:, :, :, o2, o1] = -g_v
        columns.append(c.ravel() / np.linalg.norm(c))
    return np.stack(columns, axis=1), gap_shape


def test_orient_cluster_by_mirrors_falls_back_for_degenerate_local_cluster():
    """A momentum-independent triplet is even under every mirror, so the mirrors cannot resolve it."""
    block, gap_shape = _make_local_orbital_triplet()
    assert _orient_cluster_by_mirrors(block, gap_shape) is None


def test_orient_cluster_by_mirrors_falls_back_when_one_axis_cannot_separate_three_partners():
    """With a single resolved axis two of three partners must share a sign pattern, which stays unresolved."""
    gap_shape = (6, 1, 1, 1, 1, 4)
    k = 2 * np.pi * np.arange(gap_shape[0]) / gap_shape[0]
    g_v = np.linspace(1.0, 0.5, gap_shape[-1])
    even = np.ones(gap_shape) * g_v
    odd = np.sin(k)[:, None, None, None, None, None] * g_v * np.ones(gap_shape)
    even_2 = np.cos(k)[:, None, None, None, None, None] * g_v * np.ones(gap_shape)
    cols = [(c.ravel() / np.linalg.norm(c)).astype(np.complex128) for c in (even, odd, even_2)]
    block, _ = np.linalg.qr(np.stack(cols, axis=1))
    assert _orient_cluster_by_mirrors(block, gap_shape) is None


def test_symmetrize_degenerate_gaps_keeps_loewdin_basis_for_local_cluster():
    """An unresolvable momentum-independent triplet is kept as is instead of rotated arbitrarily within itself."""
    block, gap_shape = _make_local_orbital_triplet()
    fixed = symmetrize_degenerate_gaps(np.array([0.5, 0.5, 0.5]), block, gap_shape)
    assert np.allclose(fixed, block, atol=1e-12)


def test_symmetrize_degenerate_gaps_keeps_contaminated_local_cluster_unrotated():
    """The k-dependent noise a real solve leaves on a local triplet must not tip it into an arbitrary rotation."""
    block, gap_shape = _make_local_orbital_triplet()
    rng = np.random.default_rng(17)
    noise = rng.standard_normal(block.shape) + 1j * rng.standard_normal(block.shape)
    block = block + 1e-7 * noise / np.linalg.norm(noise, axis=0)
    eigs, u = np.linalg.eigh(block.conj().T @ block)
    block = block @ (u @ np.diag(eigs**-0.5) @ u.conj().T)  # the Loewdin basis the caller must keep
    fixed = symmetrize_degenerate_gaps(np.array([0.5, 0.5, 0.5]), block, gap_shape)
    for col in range(3):
        assert abs(np.vdot(fixed[:, col], block[:, col])) > 1 - 1e-12


def test_orient_cluster_by_mirrors_resolves_a_p_triplet_without_diagonal_mirrors():
    """On a non-square grid the coordinate mirrors alone (no diagonal family) still resolve a p_x/p_y/p_z triplet."""
    gap_shape = (4, 6, 5, 1, 1, 4)
    s = [np.sin(2 * np.pi * np.arange(n) / n) for n in gap_shape[:3]]
    g_v = np.linspace(1.0, 0.5, gap_shape[-1])
    px = s[0][:, None, None, None, None, None] * g_v * np.ones(gap_shape)
    py = s[1][None, :, None, None, None, None] * g_v * np.ones(gap_shape)
    pz = s[2][None, None, :, None, None, None] * g_v * np.ones(gap_shape)
    cols = [(c.ravel() / np.linalg.norm(c)).astype(np.complex128) for c in (px, py, pz)]
    rng = np.random.default_rng(2)
    block, _ = np.linalg.qr(np.stack(cols, axis=1) @ (rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))))
    fixed = _orient_cluster_by_mirrors(block, gap_shape)
    assert fixed is not None
    for col, odd_axis in enumerate((0, 1, 2)):
        for axis in range(3):
            sign = -1.0 if axis == odd_axis else 1.0
            assert np.allclose(_mirror_axis_column(fixed[:, col], gap_shape, axis), sign * fixed[:, col], atol=1e-10)


def test_symmetrize_degenerate_gaps_canonicalizes_diagonal_p_doublet_to_axis_basis():
    """An obliquely mixed p_{x+y}/p_{x-y} doublet is canonicalized to the coordinate p_x/p_y basis by the M_y mirror."""
    px, py, gap_shape = _make_p_wave_doublet()
    pxy = (px + py) / np.linalg.norm(px + py)
    pxmy = (px - py) / np.linalg.norm(px - py)
    rng = np.random.default_rng(9)
    gaps = np.stack([pxy, pxmy], axis=1) @ (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
    fixed = symmetrize_degenerate_gaps(np.array([0.5, 0.5]), gaps, gap_shape)
    assert abs(np.vdot(fixed[:, 0], px)) > 1 - 1e-10
    assert abs(np.vdot(fixed[:, 1], py)) > 1 - 1e-10


def _assemble_two_atom_system(niv_pp: int, beta: float) -> tuple:
    """Builds a two-atom (1+2 band) block-structured full chi and G plus the per-atom reference inputs."""
    chi_a, _, g_a = _make_pp_chi_and_bubble(1, niv_pp, beta, seed=31)
    chi_b, _, g_b = _make_pp_chi_and_bubble(2, niv_pp, beta, seed=32)
    n2, nvg = 2 * niv_pp, g_a.mat.shape[-1]
    chi_full = np.zeros((3, 3, 3, 3, 1, n2, n2), dtype=complex)
    chi_full[:1, :1, :1, :1] = chi_a.mat
    chi_full[1:, 1:, 1:, 1:] = chi_b.mat
    g_full = np.zeros((1, 1, 1, 3, 3, nvg), dtype=complex)
    g_full[..., :1, :1, :] = g_a.mat
    g_full[..., 1:, 1:, :] = g_b.mat
    chi_full_obj = LocalFourPoint(chi_full, SpinChannel.UD, 1, 2, True, True, FrequencyNotation.PP)
    return chi_full_obj, GreensFunction(g_full), (chi_a, g_a), (chi_b, g_b)


def test_local_gamma_ud_pp_w0_per_ineq_assembles_block_structure():
    """For two inequivalent atoms the per-ineq driver inverts each atom's block separately, cross-atom zero."""
    beta, niv_pp = 10.0, 3
    config.dmft.n_ineq = 2
    config.dmft.ineq_ordering = [1, 2]
    config.dmft.n_bands_per_ineq = [1, 2]
    chi_full_obj, g_full, (chi_a, g_a), (chi_b, g_b) = _assemble_two_atom_system(niv_pp, beta)
    chi0_full = BubbleGenerator.create_generalized_chi0_pp_w0(g_full, niv_pp, beta).extend_vn_to_diagonal()
    with pytest.raises(np.linalg.LinAlgError):
        create_local_gamma_ud_pp_w0(chi_full_obj, chi0_full, beta)
    gamma_full = create_local_gamma_ud_pp_w0_per_ineq(chi_full_obj, g_full, beta)
    chi0_a = BubbleGenerator.create_generalized_chi0_pp_w0(g_a, niv_pp, beta).extend_vn_to_diagonal()
    chi0_b = BubbleGenerator.create_generalized_chi0_pp_w0(g_b, niv_pp, beta).extend_vn_to_diagonal()
    assert np.allclose(gamma_full.mat[:1, :1, :1, :1], create_local_gamma_ud_pp_w0(chi_a, chi0_a, beta).mat, atol=1e-6)
    assert np.allclose(gamma_full.mat[1:, 1:, 1:, 1:], create_local_gamma_ud_pp_w0(chi_b, chi0_b, beta).mat, atol=1e-6)
    cross = gamma_full.mat.copy()
    cross[:1, :1, :1, :1] = 0.0
    cross[1:, 1:, 1:, 1:] = 0.0
    assert np.allclose(cross, 0.0, atol=1e-12)


def test_local_gamma_ud_pp_w0_per_ineq_reuses_repeated_atoms():
    """Repeated ineq_ordering entries are computed once and written identically into every position."""
    beta, niv_pp = 10.0, 3
    config.dmft.n_ineq = 1
    config.dmft.ineq_ordering = [1, 1]
    config.dmft.n_bands_per_ineq = [2]
    chi_a, _, g_a = _make_pp_chi_and_bubble(2, niv_pp, beta, seed=33)
    n2, nvg = 2 * niv_pp, g_a.mat.shape[-1]
    chi_full = np.zeros((4, 4, 4, 4, 1, n2, n2), dtype=complex)
    g_full = np.zeros((4, 4, nvg), dtype=complex)
    for sl in (slice(0, 2), slice(2, 4)):
        chi_full[sl, sl, sl, sl] = chi_a.mat
        g_full[sl, sl] = g_a.mat
    chi_full_obj = LocalFourPoint(chi_full, SpinChannel.UD, 1, 2, True, True, FrequencyNotation.PP)
    gamma_full = create_local_gamma_ud_pp_w0_per_ineq(chi_full_obj, GreensFunction(g_full), beta)
    assert np.allclose(gamma_full.mat[:2, :2, :2, :2], gamma_full.mat[2:, 2:, 2:, 2:], atol=1e-12)
    chi0_a = BubbleGenerator.create_generalized_chi0_pp_w0(g_a, niv_pp, beta).extend_vn_to_diagonal()
    assert np.allclose(gamma_full.mat[:2, :2, :2, :2], create_local_gamma_ud_pp_w0(chi_a, chi0_a, beta).mat, atol=1e-6)


# --- parity gap sectors (physical-gap projection) ---
def _flip_nu(g: np.ndarray) -> np.ndarray:
    """T involution on a [kx, ky, kz, o1, o2, v] gap array (nu -> -nu)."""
    return np.flip(g, axis=-1)


def _at_minus_k(g: np.ndarray) -> np.ndarray:
    """A [kx, ky, kz, ...] array read at -k on the periodic grid."""
    return np.roll(np.flip(g, axis=(0, 1, 2)), shift=1, axis=(0, 1, 2))


def _orbital_actions(nk: tuple) -> dict:
    """No action, the constant layer swap and a momentum-dependent action U(k) = diag(1, e^{i k_x}) (U(k) U(-k) = 1)
    for two orbitals on the grid nk."""
    phase = np.exp(2j * np.pi * np.arange(nk[0]) / nk[0])[:, None, None]
    field = np.zeros(nk + (2, 2), dtype=complex)
    field[..., 0, 0], field[..., 1, 1] = 1.0, np.broadcast_to(phase, nk)
    return {"none": None, "swap": np.array([[0.0, 1.0], [1.0, 0.0]]), "momentum-dependent": field}


def _rotated(g: np.ndarray, u) -> np.ndarray:
    """U(k) g(k) U(-k)^T of a [kx, ky, kz, o1, o2, v] array."""
    if u is None:
        return g
    u = np.broadcast_to(u, g.shape[:3] + u.shape[-2:])
    return np.einsum("xyzac,xyzcdv,xyzbd->xyzabv", u, g, _at_minus_k(u))


@pytest.mark.parametrize("resolve, expected", [(True, [("even", 1), ("odd", -1)]), (False, [("none", None)])])
def test_parity_sectors_maps_boolean(resolve, expected):
    """_parity_sectors returns the even and odd sectors when resolving parity, else the raw sector."""
    assert _parity_sectors(resolve) == expected


@pytest.mark.parametrize("action", ["none", "swap", "momentum-dependent"])
@pytest.mark.parametrize("eps_t, eps_p", [(1, 1), (1, -1), (-1, 1), (-1, -1)])
def test_project_gap_to_sector_is_idempotent_and_selects_parities(eps_t, eps_p, action):
    """The sector projector is idempotent and its image has parity eps_t under T O_U and eps_p under P_U."""
    shape = (3, 2, 1, 2, 2, 4)
    u = _orbital_actions(shape[:3])[action]
    rng = np.random.default_rng(7)
    vec = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).ravel()
    proj = _project_gap_to_sector(vec, shape, eps_t, eps_p, u)
    assert np.allclose(_project_gap_to_sector(proj, shape, eps_t, eps_p, u), proj, atol=1e-12)
    g = proj.reshape(shape)
    assert np.allclose(_rotated(_flip_nu(g).swapaxes(3, 4), u), eps_t * g, atol=1e-12)
    assert np.allclose(_rotated(_at_minus_k(g), u), eps_p * g, atol=1e-12)


@pytest.mark.parametrize("action", ["none", "swap", "momentum-dependent"])
def test_project_gap_to_sector_is_hermitian_and_partitions_identity(action):
    """The four sector projectors are Hermitian and sum to the identity."""
    shape = (3, 2, 1, 2, 2, 4)
    u = _orbital_actions(shape[:3])[action]
    n = int(np.prod(shape))
    basis = np.eye(n, dtype=np.complex128)
    total = np.zeros((n, n), dtype=np.complex128)
    for eps_t, eps_p in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        proj = np.column_stack([_project_gap_to_sector(basis[:, i], shape, eps_t, eps_p, u) for i in range(n)])
        assert np.allclose(proj, proj.conj().T, atol=1e-12)
        total += proj
    assert np.allclose(total, np.eye(n), atol=1e-12)


@pytest.mark.parametrize("action", ["none", "swap", "momentum-dependent"])
@pytest.mark.parametrize("eps_t, eps_p", [(1, -1), (-1, 1)])
def test_gap_parity_diagnostics_reports_projected_parities(eps_t, eps_p, action):
    """gap_parity_diagnostics returns the T O_U and P_U Rayleigh quotients of a gap projected into a known sector."""
    shape = (3, 2, 1, 2, 2, 4)
    u = _orbital_actions(shape[:3])[action]
    rng = np.random.default_rng(3)
    vec = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).ravel()
    diag = gap_parity_diagnostics(_project_gap_to_sector(vec, shape, eps_t, eps_p, u), shape, u)
    assert np.isclose(diag["TOU"], eps_t, atol=1e-10) and np.isclose(diag["PU"], eps_p, atol=1e-10)


def test_sector_residual_passes_an_eigenvector_of_a_complex_eigenvalue_and_warns_on_a_mixture():
    """The Rayleigh-quotient residual passes an eigenvector of a complex eigenvalue and warns on a mixture."""
    config.logger = MagicMock()
    rng = np.random.default_rng(2)
    kernel = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    _, vec = np.linalg.eig(kernel)

    es._log_sector_residual(vec[:, 0], kernel @ vec[:, 0], "the singlet/even sector", (0,))
    assert not config.logger.warning.called

    mixed = vec[:, 0] + 0.1 * vec[:, 1]
    es._log_sector_residual(mixed, kernel @ mixed, "the singlet/even sector", (0,))
    assert config.logger.warning.called


@pytest.mark.parametrize("epsilon, warns", [(1e-2, False), (1e-6, True)])
def test_sector_residual_warns_only_beyond_ten_times_the_eigensolver_tolerance(monkeypatch, epsilon, warns):
    """A relative residual of 1e-2 is within ten times a 1e-2 eigensolver tolerance, but warns at 1e-6."""
    config.logger = MagicMock()
    monkeypatch.setattr(config.eliashberg, "epsilon", epsilon)
    gap = np.array([1.0, 0.0, 0.0], dtype=complex)

    es._log_sector_residual(gap, np.array([2.0, 2e-2, 0.0], dtype=complex), "the singlet/even sector", (0,))

    assert config.logger.warning.called is warns


@pytest.mark.parametrize("raw, warns", [([1e-3, 1e-5, 0.0], False), ([0.5, 1e-2, 0.0], True)])
def test_sector_residual_measures_a_small_eigenvalue_against_the_instability(raw, warns):
    """Single-precision noise of 1e-5 next to an eigenvalue of 1e-3 passes; a leak of 1e-2 at 0.5 still warns."""
    config.logger = MagicMock()

    es._log_sector_residual(np.array([1.0, 0.0, 0.0], dtype=complex), np.array(raw, dtype=complex), "sector", (0,))

    assert config.logger.warning.called is warns


@pytest.mark.parametrize("converges_at, tols", [(5e-5, [1e-6, 1e-4]), (1.0, [1e-6, 1e-4, 1e-2])])
def test_solve_loosening_retries_an_unconverged_sector_at_looser_tolerances_with_a_warning(converges_at, tols):
    """A sector short of eigenpairs is retried at 100x looser tolerances, twice at most, with a warning each time."""
    config.logger = MagicMock()
    calls = []

    def solve(tol):
        calls.append(tol)
        return (np.ones(2 if tol >= converges_at else 1),)

    es._solve_loosening(solve, 1e-6, 2, "sector", (0,))

    assert np.allclose(calls, tols) and config.logger.warning.call_count == len(tols) - 1


def test_team_solve_logs_the_matvecs_of_every_attempt(monkeypatch):
    """A team sector that converges only on its looser retry logs the matvecs of both attempts."""
    nq, niv_pp = (4, 2, 1), 2
    _grid_test_config(nq, niv_pp)
    config.eliashberg.resolve_parity_sectors = False
    gap_shape = nq + (1, 1, 2 * niv_pp)
    vector = np.ones((1, int(np.prod(gap_shape))), dtype=np.complex64)

    def fake_arnoldi(apply_block, seed, n_eig, ncv, tol, max_matvec, comm, n_block=1):
        k = n_eig if tol > config.eliashberg.epsilon else 0
        return np.ones(k), np.ones((1, k)), vector, 7

    def fn(comm, rank):
        team = es.LanczosTeam("h", 0, (0,), ((SpinChannel.SING, "none"),))
        seed_block = lambda channel, eps_t, eps_p, n_block: vector[:n_block]
        return es._solve_team_sectors(comm, team, MagicMock(), seed_block, lambda block, out: None, gap_shape)

    monkeypatch.setattr(es, "_team_arnoldi", fake_arnoldi)
    run_parallel(1, fn)

    assert any("14 matvecs." in c.args[0] for c in config.logger.info.call_args_list)


def test_team_seed_block_is_built_on_the_lead_alone(monkeypatch):
    """Only the team lead draws and projects a sector's seeds; every rank receives its frequency block of them."""
    monkeypatch.setattr("dgamore.mpi_utils.MPI", FAKE_MPI)
    nq, niv_pp, size = (4, 2, 1), 2, 3
    _grid_test_config(nq, niv_pp)
    gap_shape = nq + (1, 1, 2 * niv_pp)
    sectors = ((SpinChannel.SING, 1, 1), (SpinChannel.SING, -1, -1), (SpinChannel.TRIP, 1, -1))
    expected = [
        es._sector_seeds(es.get_initial_gap_function(gap_shape, channel).flatten(), gap_shape, eps_t, eps_p, 1)
        for channel, eps_t, eps_p in sectors
    ]
    callers = []
    real_seeds = es._sector_seeds
    monkeypatch.setattr(
        es, "_sector_seeds", lambda *a, **k: callers.append(conftest._rank.get()) or real_seeds(*a, **k)
    )
    bounds = np.linspace(0, 2 * niv_pp, size + 1).astype(int)

    def fn(comm, rank):
        span = (bounds[rank], bounds[rank + 1])
        return [es._team_seed_block(comm, gap_shape, span, None, *sector, 1) for sector in sectors]

    _, res = run_parallel(size, fn, hostnames=["h"] * size)
    assert callers == [0] * len(sectors)
    for rank, blocks in enumerate(res):
        for got, seeds in zip(blocks, expected):
            assert np.array_equal(got, seeds.reshape((1,) + gap_shape)[..., bounds[rank] : bounds[rank + 1]])


def _inversion_symmetric_kernel(monkeypatch, channel, perm):
    """The densified kernel of a random pairing vertex and the pp bubble of a two-orbital chain, both symmetric under
    the inversion k -> -k that permutes the orbitals by perm (hybridized orbitals, so frequency parity mixes)."""
    nq, o, niv_pp, beta = (4, 1, 1), 2, 2, 10.0
    nk, n2 = nq[0], 2 * niv_pp
    phase = np.exp(2j * np.pi * np.arange(nk) / nk)
    if perm == [0, 1]:  # real symmetric hoppings: H(-k) = H(k)
        hk = np.array([[0.3, 0.2], [0.2, -0.1]]) + np.array([[-1.0, 0.4], [0.4, -0.7]]) * 2 * phase.real[:, None, None]
    else:  # two layers of one orbital, the interlayer hopping reaching into the next cell: H(-k) = S H(k) S
        hk = np.zeros((nk, 2, 2), dtype=complex)
        hk[:, 0, 0] = hk[:, 1, 1] = -2.0 * phase.real
        hk[:, 0, 1] = 0.5 + 0.3 * phase
        hk[:, 1, 0] = np.conj(hk[:, 0, 1])
    nu = (2 * np.arange(-niv_pp, niv_pp) + 1) * np.pi / beta
    g = np.linalg.inv((1j * nu[None, :, None, None] + 0.1) * np.eye(o) - hk[:, None])  # [k, v, o, o]
    minus = -np.arange(nk) % nk
    chi0 = np.einsum("kvad,kvbc->kabcdv", g, g[minus][:, ::-1])
    rng = np.random.default_rng(17)
    shape = (nk, o, o, o, o, n2, n2)
    gamma = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    gamma = 0.5 * (gamma + gamma[minus][:, perm][:, :, perm][:, :, :, perm][:, :, :, :, perm])
    return _densify_pairing_kernel(monkeypatch, gamma, chi0, nq, channel), (nk, 1, 1, o, o, n2)


def _assert_parity_sectors_split_the_kernel(kernel: np.ndarray, gap_shape: tuple, sign: int, u) -> None:
    """Both parity sectors of a channel are invariant subspaces of the kernel, K Pi = Pi K Pi, and the union of their
    spectra is the whole nonzero (Pauli-allowed) spectrum."""
    n = len(kernel)
    spectra = []
    for eps in (1, -1):
        basis = np.eye(n, dtype=np.complex128)
        proj = np.column_stack([_project_gap_to_sector(basis[:, i], gap_shape, eps, sign * eps, u) for i in range(n)])
        assert np.allclose(kernel @ proj, proj @ kernel @ proj, atol=1e-10 * np.abs(kernel).max())
        w, v = np.linalg.eigh(proj)
        sector = v[:, w > 0.5]
        spectra.append(np.linalg.eigvals(sector.conj().T @ kernel @ sector))
    full = np.linalg.eigvals(kernel)
    tol = 1e-8 * np.abs(full).max()
    remaining = list(full[np.abs(full) > 1e-9 * np.abs(full).max()])
    union = np.concatenate(spectra)
    for value in union[np.abs(union) > 1e-9 * np.abs(full).max()]:  # nearest match: conjugate pairs sort either way
        nearest = int(np.argmin(np.abs(np.asarray(remaining) - value)))
        assert abs(remaining.pop(nearest) - value) < tol
    assert not remaining


@pytest.mark.parametrize("perm", [[0, 1], [1, 0]])
@pytest.mark.parametrize("channel", [SpinChannel.SING, SpinChannel.TRIP])
def test_parity_sectors_are_invariant_subspaces_of_an_inversion_symmetric_kernel(monkeypatch, channel, perm):
    """The T O_U and P_U sectors of hybridized orbitals are invariant subspaces holding the whole spectrum."""
    monkeypatch.setattr(n_point_base, "DTYPE", np.complex128)
    kernel, gap_shape = _inversion_symmetric_kernel(monkeypatch, channel, perm)
    u = None if perm == [0, 1] else np.eye(2)[perm]

    _assert_parity_sectors_split_the_kernel(kernel, gap_shape, 1 if channel == SpinChannel.SING else -1, u)


def _rpa_kernel_of_site_lattice(monkeypatch, hk: np.ndarray, u_site: float, channel) -> tuple[np.ndarray, tuple]:
    """The densified pairing kernel of a lattice with one orbital per site and a Hubbard U on every site, from the
    code's own path: the RPA susceptibilities of the bubble of G(k), their pairing vertices in pp notation, and the
    pp bubble G(k) G(-k)."""
    monkeypatch.setattr(n_point_base, "DTYPE", np.complex128)
    nq, o = hk.shape[:3], hk.shape[-1]
    beta, niw, niv, niv_pp = 10.0, 4, 6, 2
    config.sys.beta, config.sys.n_bands = beta, o
    q_grid = config.lattice.k_grid = bz.KGrid(nq, symmetries=[])
    nu = (2 * np.arange(-(niv + niw), niv + niw) + 1) * np.pi / beta
    g = np.linalg.inv((1j * nu[:, None, None, None, None, None] + 0.2) * np.eye(o) - hk[None])  # [v, kx, ky, kz, o, o]
    giwk = GreensFunction(np.moveaxis(g, 0, -1).copy(), calc_filling=False, nk=nq, beta=beta)
    bubble = BubbleGenerator.create_generalized_chi0_q_loop(giwk, niw, niv, q_grid.get_irrq_list(), q_grid, beta)
    summed = bubble.sum_over_all_vn(beta).scale(1.0 / beta)
    u_mat = np.zeros((o,) * 4)
    u_mat[(np.arange(o),) * 4] = u_site
    u_loc = LocalInteraction(u_mat)
    v_q = Interaction(np.zeros((int(np.prod(nq)),) + (o,) * 4), SpinChannel.NONE, nq, True)
    f_pp = {}
    for ph in (SpinChannel.DENS, SpinChannel.MAGN):
        chi = sde_kernels.create_rpa_susceptibility(summed, u_loc, v_q, ph)
        chi.save(name=f"chi_phys_q_{ph.value}_rank_0", output_dir=config.output.eliashberg_path)
        f_pp[ph] = pairing_vertex._build_pairing_vertex_pp(
            u_loc, v_q, None, niv_pp, _make_single_rank_distributor(), channel=ph
        )
    gamma = 0.5 * f_pp[SpinChannel.DENS].mat - 1.5 * f_pp[SpinChannel.MAGN].mat
    gamma += u_loc.permute_orbitals("abcd->adcb").mat[None, ..., None, None]
    if channel == SpinChannel.TRIP:
        gamma += 2.0 * f_pp[SpinChannel.MAGN].mat
    g_pp = np.moveaxis(g[niv + niw - niv_pp : niv + niw + niv_pp], 0, 3).reshape(-1, 2 * niv_pp, o, o)  # [k, v, o, o]
    minus = np.roll(np.flip(np.arange(len(g_pp)).reshape(nq), axis=(0, 1, 2)), 1, axis=(0, 1, 2)).ravel()
    chi0 = np.einsum("kvad,kvbc->kabcdv", g_pp, g_pp[minus][:, ::-1])
    return _densify_pairing_kernel(monkeypatch, gamma, chi0, nq, channel), (*nq, o, o, 2 * niv_pp)


@pytest.mark.parametrize(
    "nk, lattice",
    [
        ((4, 1, 1), ([[0, 0, 0], [0.5, 0, 0]], [0.3, -0.4], [[1.0, 0.8], [0.8, 0.6]])),
        (
            (4, 1, 1),
            (
                [[0, 0, 0], [0.3, 0, 0], [0.7, 0, 0]],
                [0.4, -0.2, -0.2],
                [[1, 0.9, 0.9], [0.9, 0.5, 0.7], [0.9, 0.7, 0.5]],
            ),
        ),
        ((3, 3, 3), ([[0, 0, 0], [0.5, 0.5, 0.5]], [0.3, -0.4], [[1.0, 0.8], [0.8, 0.6]])),
    ],
    ids=["CsCl chain", "folded trilayer", "CsCl"],
)
@pytest.mark.parametrize("channel", [SpinChannel.SING, SpinChannel.TRIP])
def test_parity_sectors_of_a_momentum_dependent_inversion_split_the_rpa_kernel(
    setup, monkeypatch, channel, nk, lattice
):
    """The sectors of a momentum-dependent inversion action split the code's RPA kernel into invariant subspaces."""
    hk = site_lattice_hk(nk, *lattice)
    u = symmetry_reduction.find_inversion_orbital_unitary(hk)
    assert u.ndim == 5

    kernel, gap_shape = _rpa_kernel_of_site_lattice(monkeypatch, hk, 1.5, channel)

    _assert_parity_sectors_split_the_kernel(kernel, gap_shape, 1 if channel == SpinChannel.SING else -1, u)


@pytest.mark.parametrize(
    "case, kept",
    [
        ("bilayer", True),
        ("bilayer to 1e-6", True),
        ("no inversion", False),
        ("layer-dependent U", False),
        ("one band", True),
    ],
)
def test_check_parity_sectors_keeps_them_only_where_inversion_is_a_symmetry(case, kept):
    """The sectors stay for a bilayer, also one printed to 6 digits, and one band; else they are switched off."""
    config.eliashberg.perform_eliashberg = True
    config.eliashberg.resolve_parity_sectors = True
    config.sys.correlated_orbitals = None
    config.logger = MagicMock()
    u_mat = general_su2_u(2, 2.0, 1.3, 0.35, 0.25)
    if case == "layer-dependent U":
        u_mat[1, 1, 1, 1] = 2.5
    hk = chain_without_inversion_hk(6) if case == "no inversion" else bilayer_chain_hk(6)
    if case == "bilayer to 1e-6":
        # a wannier90 H(k) keeps inversion only to the precision of its print
        noise = 1e-6 * np.random.default_rng(3).standard_normal(hk.shape)
        hk = hk + noise + noise.swapaxes(-1, -2)
    if case == "one band":
        hk = hk[..., :1, :1]
        u_mat = u_mat[:1, :1, :1, :1]
    config.sys.n_bands = hk.shape[-1]
    config.lattice.k_grid = bz.KGrid((6, 1, 1), symmetries=[])
    config.lattice.hamiltonian = MagicMock(
        get_ek=MagicMock(return_value=hk), get_local_u=MagicMock(return_value=LocalInteraction(u_mat))
    )

    u = es.check_parity_sectors()

    assert config.eliashberg.resolve_parity_sectors is kept
    assert config.logger.warning.called is not kept
    assert (u is not None) is case.startswith("bilayer")


def _bilayer_with_inversion():
    """Sets up a bilayer chain with an interaction invariant under its layer swap, sectors switched on."""
    config.eliashberg.resolve_parity_sectors = True
    config.sys.correlated_orbitals = None
    config.sys.n_bands = 2
    config.logger = MagicMock()
    config.lattice.k_grid = bz.KGrid((6, 1, 1), symmetries=[])
    config.lattice.hamiltonian = MagicMock(
        get_ek=MagicMock(return_value=bilayer_chain_hk(6)),
        get_local_u=MagicMock(return_value=LocalInteraction(general_su2_u(2, 2.0, 1.3, 0.35, 0.25))),
    )


@pytest.mark.parametrize("log", [True, False])
def test_check_parity_sectors_logs_the_action_it_finds_only_when_asked(log):
    """The inversion action is returned either way and logged only with log=True."""
    _bilayer_with_inversion()

    u = es.check_parity_sectors(log=log)

    assert u is not None and config.logger.info.called is log


@pytest.mark.parametrize("ordering, shift, kept", [([1, 1], 0.0, True), ([1, 2], 0.0, True), ([1, 2], 1e-2, False)])
def test_check_parity_sectors_keeps_them_only_for_an_inversion_invariant_dmft_self_energy(
    monkeypatch, ordering, shift, kept
):
    """Layers with equal DMFT self-energies keep the sectors; self-energies 1e-2 apart switch them off."""
    _bilayer_with_inversion()
    monkeypatch.setattr(config.dmft, "ineq_ordering", ordering)
    nu = (2 * np.arange(-4, 4) + 1) * np.pi / 10.0
    sigma = 0.8 - 1.3j / nu
    sigma_per_ineq = [SelfEnergy(s[None, None, None, None, None], calc_smom=False) for s in (sigma, sigma + shift)]

    es.check_parity_sectors(sigma_dmft_per_ineq=sigma_per_ineq)

    assert config.eliashberg.resolve_parity_sectors is kept
    assert config.logger.warning.called is not kept


@pytest.mark.parametrize("unit", [1.0, 1000.0], ids=["eV", "meV"])
def test_inversion_check_finds_no_inversion_in_a_d_p_chain_without_it_in_any_energy_unit(unit):
    """A d-p chain whose correlated block has no inversion fails the H(k) test of the inversion, in eV as in meV."""
    config.sys.correlated_orbitals = np.array([0, 1])
    hk = np.zeros((6, 1, 1, 3, 3), dtype=complex)
    hk[..., :2, :2] = chain_without_inversion_hk(6)
    hk[..., 2, 2] = -2.5
    hk[..., 0, 2] = 0.9 * (1 + np.exp(2j * np.pi * np.arange(6) / 6))[:, None, None]
    hk[..., 2, 0] = hk[..., 0, 2].conj()
    config.sys.n_bands = 2
    config.lattice.k_grid = bz.KGrid((6, 1, 1), symmetries=[])
    config.lattice.hamiltonian = MagicMock(
        get_ek=MagicMock(return_value=unit * hk),
        get_local_u=MagicMock(return_value=LocalInteraction(unit * general_su2_u(2, 2.0, 1.3, 0.35, 0.25))),
    )

    u, reason = es._inversion_action()

    assert u is None and reason.startswith("inversion is no symmetry of H(k)")


def test_irreducible_distributors_share_the_spread_split(monkeypatch):
    """The loop writing the per-rank files and the Eliashberg step reading them build one spread irreducible split."""
    config.lattice.k_grid = SimpleNamespace(nk_irr=6)
    assert list(sde_kernels.irreducible_momentum_distributor(FAKE_MPI.Comm(4)).sizes) == [1, 2, 1, 2]
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    built = MagicMock(side_effect=RuntimeError("irreducible distributor built"))
    monkeypatch.setattr(sde_kernels, "irreducible_momentum_distributor", built)
    comm = conftest.create_comm_mock()
    # the stub stops each site where it builds its distributor
    with pytest.raises(RuntimeError, match="irreducible distributor built"):
        nonlocal_sde.calculate_self_energy_q(comm, None, None, None, None)
    with pytest.raises(RuntimeError, match="irreducible distributor built"):
        es.solve(None, None, None, None, comm)
    assert [call.args for call in built.call_args_list] == [(comm,), (comm,)]


@pytest.mark.parametrize("perform_eliashberg", [True, False])
def test_solve_projects_with_the_inversion_action_it_finds_itself(setup, monkeypatch, perform_eliashberg):
    """solve() finds a bilayer's layer swap itself, without the start-up check, also called directly as a library."""
    nk, no = 4, 2
    config.lattice.nk, config.lattice.k_grid = (nk, 1, 1), bz.KGrid((nk, 1, 1), symmetries=[])
    config.eliashberg.perform_eliashberg = perform_eliashberg
    config.eliashberg.resolve_parity_sectors = True
    config.sys.correlated_orbitals = None
    u_loc = LocalInteraction(general_su2_u(no, 2.0, 1.3, 0.35, 0.25))
    config.lattice.hamiltonian = MagicMock(
        get_ek=MagicMock(return_value=bilayer_chain_hk(nk)), get_local_u=MagicMock(return_value=u_loc)
    )
    zero = FourPoint(np.zeros((nk,) + (no,) * 4 + (N_W,)), SpinChannel.NONE, (nk, 1, 1), 1, 0, False, True, True)
    for channel in ("dens", "magn"):
        zero.save(name=f"chi_phys_q_{channel}_rank_0", output_dir=config.output.eliashberg_path)
    captured = {}
    monkeypatch.setattr(
        es, "_solve_sectors_in_memory", lambda *a: captured.update(parities=a[-2], inversion=a[-1]) or {}
    )
    config.misc.do_rpa = True
    config.sys.n_bands = no
    v_nonloc = Interaction(np.zeros((nk, 1, 1) + (no,) * 4), SpinChannel.NONE, (nk, 1, 1))

    _, inversion = es.solve(None, None, u_loc, v_nonloc, conftest.create_comm_mock())

    assert captured["parities"] == ["even", "odd"]
    assert inversion is captured["inversion"] and np.allclose(np.abs(inversion), [[0, 1], [1, 0]])


def test_frequency_parts_split_a_gap_into_its_even_and_odd_frequency_components():
    """The parts sum to the gap, are even and odd under the frequency flip, and their weights add up to one."""
    rng = np.random.default_rng(5)
    gap = rng.standard_normal((2, 2, 1, 2, 2, 6)) + 1j * rng.standard_normal((2, 2, 1, 2, 2, 6))

    even, odd = es.frequency_parts(gap)

    assert np.allclose(even + odd, gap)
    assert np.allclose(np.flip(even, axis=-1), even) and np.allclose(np.flip(odd, axis=-1), -odd)
    assert np.isclose(np.vdot(even, even).real + np.vdot(odd, odd).real, np.vdot(gap, gap).real)


def test_gap_parity_diagnostics_zero_gap_returns_zeros():
    """_gap_parity_diagnostics returns zero Rayleigh quotients (no division by zero) for an all-zero gap."""
    shape = (2, 2, 1, 1, 1, 4)
    diag = gap_parity_diagnostics(np.zeros(int(np.prod(shape)), dtype=np.complex128), shape)
    assert all(diag[key] == 0 for key in ("T", "P", "O", "PO"))


def _wave_gap(form: np.ndarray, parity: str, niv: int = 2) -> np.ndarray:
    """Builds a [kx, ky, 1, 1, 1, 2*niv] gap carrying the [kx, ky] momentum form with the given frequency parity."""
    gap = np.zeros(form.shape + (1, 1, 1, 2 * niv), dtype=np.complex128)
    positive = form[:, :, None, None, None, None]
    gap[..., niv:] = positive
    gap[..., :niv] = positive if parity == "even" else -positive
    return gap


_K4 = 2 * np.pi * np.arange(4) / 4
_S_FORM = np.cos(_K4)[:, None] + np.cos(_K4)[None, :]
_D_FORM = np.cos(_K4)[:, None] - np.cos(_K4)[None, :]
_P_FORM = np.broadcast_to(np.sin(_K4)[:, None], (4, 4)).astype(float).copy()


@pytest.mark.parametrize(
    "form, parity, expected",
    [
        (_S_FORM, "even", "s+"),
        (_D_FORM, "even", "d+"),
        (_D_FORM, "odd", "d-"),
        (_P_FORM, "odd", "p-"),
        (_P_FORM, "even", "p+"),
    ],
)
def test_classify_gap_symmetry_labels_wave_and_frequency_parity(form, parity, expected):
    """classify_gap_symmetry labels the spatial wave (s/d/p) and the frequency parity (+/-) of a gap."""
    assert classify_gap_symmetry(_wave_gap(form.astype(complex), parity)) == expected


_K8 = 2 * np.pi * np.arange(8) / 8
_DXY_FORM = np.sin(_K8)[:, None] * np.sin(_K8)[None, :]
_G_FORM = _DXY_FORM * (np.cos(_K8)[:, None] - np.cos(_K8)[None, :])


@pytest.mark.parametrize("form, expected", [(_DXY_FORM, "dxy+"), (_G_FORM, "g+")])
def test_classify_gap_symmetry_names_the_dxy_and_g_waves(form, expected):
    """A gap odd under k_x -> -k_x and k_y -> -k_y is d_xy when symmetric under k_x <-> k_y and g when antisymmetric."""
    assert classify_gap_symmetry(_wave_gap(form.astype(complex), "even")) == expected


def test_classify_gap_symmetry_names_the_plane_of_a_cubic_dxy_type_wave():
    """On a cubic grid sin k_x sin k_z is the d_xz wave."""
    k = 2 * np.pi * np.arange(6) / 6
    gap = _orbital_gap({(0, 0): np.sin(k)[:, None, None] * np.sin(k)[None, None, :] * np.ones((1, 6, 1))}, 1)
    assert classify_gap_symmetry(gap) == "dxz+"


@pytest.mark.parametrize(
    "pairing, expected",
    [
        ("interlayer", "s±+"),
        ("intralayer", "s+"),
        ("intralayer d", "d+"),
        ("intralayer d, weak interlayer s", "d+[00,11]|s+[01,10]"),
    ],
)
def test_classify_gap_symmetry_tells_s_pm_from_s_with_the_fermi_surface(pairing, expected):
    """With the bands, an s gap of opposite sign on the bonding and antibonding Fermi sheets of a bilayer is s±."""
    eps = -2.0 * (np.cos(_K8)[:, None] + np.cos(_K8)[None, :])
    hk = np.zeros((8, 8, 1, 2, 2), dtype=complex)
    hk[..., 0, 0] = hk[..., 1, 1] = eps[..., None]
    hk[..., 0, 1] = hk[..., 1, 0] = 0.6
    form = np.ones((8, 8)) if pairing in ("interlayer", "intralayer") else np.cos(_K8)[:, None] - np.cos(_K8)[None, :]
    pair = np.array([[0.0, 1.0], [1.0, 0.0]]) if pairing == "interlayer" else np.eye(2)
    gap = np.broadcast_to((form[:, :, None, None, None] * pair)[..., None], (8, 8, 1, 2, 2, 4)).astype(complex)
    if pairing.endswith("weak interlayer s"):
        gap = gap + 0.3 * np.array([[0.0, 1.0], [1.0, 0.0]])[None, None, None, :, :, None]

    assert classify_gap_symmetry(gap, bands=gap_classification.fermi_surface_bands(hk, 0.0)) == expected


def test_classify_gap_symmetry_reads_the_band_gap_of_the_transposed_gap():
    """The gap's first orbital sits at -k, so the band gap is psi^dagger Delta^T psi: s± on this complex bilayer."""
    nk = 64
    k = 2 * np.pi * np.arange(nk) / nk
    hk = np.zeros((nk, 1, 1, 2, 2), dtype=complex)
    hk[..., 0, 0] = hk[..., 1, 1] = -2.0 * np.cos(k)[:, None, None]
    hk[..., 0, 1] = (0.5 + 0.3 * np.exp(1j * k))[:, None, None]
    hk[..., 1, 0] = hk[..., 0, 1].conj()
    gap = np.full((nk, 1, 1, 2, 2, 4), -1.0, dtype=complex)
    gap[..., 0, 1, :] += 1j * np.sin(k)[:, None, None, None]
    gap[..., 1, 0, :] -= 1j * np.sin(k)[:, None, None, None]

    assert classify_gap_symmetry(gap, bands=gap_classification.fermi_surface_bands(hk, 0.3)) == "x+[01,10]|s±+[00,11]"


def test_classify_gap_symmetry_sees_no_s_pm_between_degenerate_bands():
    """Two identical decoupled orbitals share one Fermi surface, so a gap of opposite sign on them stays s."""
    eps = -2.0 * (np.cos(_K8)[:, None] + np.cos(_K8)[None, :])
    hk = np.zeros((8, 8, 1, 2, 2), dtype=complex)
    hk[..., 0, 0] = hk[..., 1, 1] = eps[..., None]
    gap = np.broadcast_to(np.diag([1.0, -1.0])[None, None, None, :, :, None], (8, 8, 1, 2, 2, 4)).astype(complex)

    assert classify_gap_symmetry(gap, bands=gap_classification.fermi_surface_bands(hk, 0.0)) == "s+"


@pytest.mark.parametrize(
    "split, third",
    [(1e-6, None), (0.0, (1.0, 0.5)), (0.0, (0.5, 0.15))],
    ids=["split pair", "pair and a band", "pair and a crossing band"],
)
def test_classify_gap_symmetry_merges_degenerate_bands_into_one_fermi_surface(split, third):
    """A pair split by 1e-6, or beside a third band crossing it or not, is one Fermi surface without s±."""
    eps = -2.0 * (np.cos(_K8)[:, None] + np.cos(_K8)[None, :])
    n = 2 if third is None else 3
    hk = np.zeros((8, 8, 1, n, n), dtype=complex)
    hk[..., 0, 0], hk[..., 1, 1] = eps[..., None], eps[..., None] + split
    if third is not None:
        hk[..., 2, 2] = third[0] * eps[..., None] + third[1]
    gap = np.broadcast_to(np.diag([1.0, -1.0, 1.0][:n])[None, None, None, :, :, None], (8, 8, 1, n, n, 4))

    assert classify_gap_symmetry(gap.astype(complex), bands=gap_classification.fermi_surface_bands(hk, 0.0)) == "s+"


def test_classify_gap_symmetry_returns_unknown_for_zero_gap():
    """classify_gap_symmetry returns 'unknown' when the positive-frequency momentum slice is identically zero."""
    assert classify_gap_symmetry(np.zeros((4, 4, 1, 1, 1, 4), dtype=complex)) == "unknown"


def _orbital_gap(blocks: dict, n_orb: int, nk: int = 6, niv: int = 2) -> np.ndarray:
    """Builds an even-in-nu [k,k,k,n_orb,n_orb,2*niv] gap from a {(o1, o2): [kx,ky,kz] form} mapping."""
    gap = np.zeros((nk, nk, nk, n_orb, n_orb, 2 * niv), dtype=complex)
    for (o1, o2), form in blocks.items():
        gap[:, :, :, o1, o2, niv:] = form[..., None]
    gap[..., :niv] = gap[..., niv:]
    return gap


def _cubic_forms(nk: int = 6) -> tuple:
    """Returns (cos kx, cos ky, cos kz) broadcast over a [nk, nk, nk] grid."""
    k = 2 * np.pi * np.arange(nk) / nk
    return np.cos(k)[:, None, None], np.cos(k)[None, :, None], np.cos(k)[None, None, :]


def test_classify_gap_symmetry_reads_every_orbital_block():
    """A gap living entirely in an orbital-off-diagonal block is classified, not written off as undetermined."""
    cx, cy, _ = _cubic_forms()
    gap = _orbital_gap({(0, 1): cx - cy, (1, 0): cx - cy}, n_orb=2)
    assert classify_gap_symmetry(gap) == "d+"


def test_classify_gap_symmetry_collapses_per_block_d_wave_partners():
    """The cubic t2g Eg gap carries a different d-wave in each orbital block; all are d, so the label collapses."""
    cx, cy, cz = _cubic_forms()
    gap = _orbital_gap({(0, 0): cx - cy, (1, 1): cz - cx, (2, 2): cy - cz}, n_orb=3)
    assert classify_gap_symmetry(gap) == "d+"


def test_classify_gap_symmetry_tolerates_small_admixture():
    """A gap that is 95 % extended s-wave is labeled s, where an element-wise comparison would reject it."""
    cx, cy, cz = _cubic_forms()
    gap = _orbital_gap({(0, 0): 1.0 + 0.05 * (cx + cy + cz)}, n_orb=1)
    assert classify_gap_symmetry(gap) == "s+"


def test_classify_gap_symmetry_lists_blocks_when_waves_disagree():
    """Blocks carrying genuinely different waves are reported separately, ordered by weight."""
    cx, cy, cz = _cubic_forms()
    gap = _orbital_gap({(0, 0): cx - cy, (1, 1): cx + cy + cz}, n_orb=2)
    label = classify_gap_symmetry(gap)
    assert "d+[00]" in label and "s+[11]" in label and "|" in label


def test_classify_gap_symmetry_ignores_negligible_blocks():
    """A block far below the weight floor carries no physical symmetry and must not enter the label."""
    cx, cy, cz = _cubic_forms()
    gap = _orbital_gap({(0, 0): cx - cy, (1, 1): 1e-6 * (cx + cy + cz)}, n_orb=2)
    assert classify_gap_symmetry(gap) == "d+"


@pytest.mark.parametrize("symmetry", ["random", "d-wave"])
def test_get_initial_gap_function_is_deterministic(symmetry):
    """The start vector is reproducible across calls, so a run (and the basis of a degenerate multiplet) repeats."""
    config.lattice.nk = (4, 4, 1)
    config.lattice.k_grid = bz.KGrid((4, 4, 1), symmetries=[])
    config.eliashberg.symmetry = symmetry
    shape = (4, 4, 1, 1, 1, 4)
    first = get_initial_gap_function(shape, SpinChannel.SING)
    second = get_initial_gap_function(shape, SpinChannel.SING)
    assert np.array_equal(first, second)


@pytest.mark.parametrize(
    "symmetry, channel, eps_t",
    [
        ("d-wave", SpinChannel.SING, 1),
        ("d-wave", SpinChannel.TRIP, -1),
        ("p-wave-x", SpinChannel.SING, -1),
        ("p-wave-x", SpinChannel.TRIP, 1),
    ],
)
def test_get_initial_gap_function_seeds_the_requested_frequency_parity(symmetry, channel, eps_t):
    """The seeded start vector is an eigenvector of the frequency flip T with the parity its channel requires."""
    config.lattice.nk = (4, 4, 1)
    config.lattice.k_grid = bz.KGrid((4, 4, 1), symmetries=[])
    config.eliashberg.symmetry = symmetry
    gap = get_initial_gap_function((4, 4, 1, 1, 1, 4), channel)
    assert np.allclose(np.flip(gap, axis=-1), eps_t * gap, atol=1e-12)


def _single_band_pp_operands(nq: tuple, niv_pp: int, seed: int) -> tuple[FourPoint, FourPoint]:
    """Builds a random single-band pp pairing vertex and bare pp bubble on the given momentum grid for solver tests."""
    config.lattice.nk = nq
    config.lattice.k_grid = bz.KGrid(nq, symmetries=[])
    config.sys.beta = 10.0
    config.logger = MagicMock()
    nq_tot, n2 = int(np.prod(nq)), 2 * niv_pp
    rng = np.random.default_rng(seed)
    gshape = (nq_tot, 1, 1, 1, 1, n2, n2)
    gamma = FourPoint(
        rng.standard_normal(gshape) + 1j * rng.standard_normal(gshape),
        SpinChannel.SING,
        nq,
        0,
        2,
        True,
        True,
        True,
        FrequencyNotation.PP,
    )
    chi0 = FourPoint(
        rng.standard_normal(gshape[:-1]) + 1j * rng.standard_normal(gshape[:-1]),
        SpinChannel.NONE,
        nq,
        0,
        1,
        True,
        True,
        True,
        FrequencyNotation.PP,
    )
    return gamma, chi0


def test_solve_eliashberg_lanczos_both_projects_matvec_and_v0_into_each_sector(monkeypatch):
    """With parity resolved the singlet solve returns even and odd sectors whose matvec and v0 carry the parities."""
    nq, niv_pp = (4, 4, 1), 2
    gap_shape = nq + (1, 1) + (2 * niv_pp,)
    config.eliashberg.n_eig = 2
    config.eliashberg.epsilon = 1e-10
    config.eliashberg.symmetry = "random"
    config.eliashberg.resolve_parity_sectors = True
    gamma, chi0 = _single_band_pp_operands(nq, niv_pp, seed=11)

    seen = []

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        n = op.shape[0]
        rng = np.random.default_rng(1)
        probe = op.matvec(rng.standard_normal(n) + 1j * rng.standard_normal(n))
        seen.append((v0.copy(), probe))
        return np.arange(k, 0, -1).astype(float), np.ones((n, k), dtype=np.complex64)

    with monkeypatch.context() as mp:
        mp.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
        result = solve_eliashberg_lanczos(gamma, chi0, (0, 0))

    assert set(result) == {"even", "odd"}
    for parity, (lambdas, gaps) in result.items():
        assert len(gaps) == config.eliashberg.n_eig and len(lambdas) == config.eliashberg.n_eig
    for (parity, eps_t, eps_p), (v0, probe) in zip([("even", 1, 1), ("odd", -1, -1)], seen):
        for vec in (v0, probe):
            g = vec.reshape(gap_shape)
            assert np.allclose(_flip_nu(g), eps_t * g, atol=1e-5)
            assert np.allclose(_at_minus_k(g), eps_p * g, atol=1e-5)


def _densify_pairing_kernel(
    monkeypatch, gamma_arr: np.ndarray, chi0_arr: np.ndarray, nq: tuple, channel, beta: float = 10.0
) -> np.ndarray:
    """Densifies the unprojected pairing-kernel matvec by intercepting eigsh and hitting every basis column."""
    config.lattice.nk = nq
    config.lattice.k_grid = bz.KGrid(nq, symmetries=[])
    config.sys.beta = beta
    config.eliashberg.n_eig = 1
    config.eliashberg.epsilon = 1e-10
    config.eliashberg.symmetry = "random"
    config.eliashberg.resolve_parity_sectors = False
    config.eliashberg.symmetrize_degenerate_gaps = False
    config.logger = MagicMock()
    dense = []

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        n = op.shape[0]
        dense.append(np.column_stack([op.matvec(np.eye(n, dtype=np.complex128)[:, i]) for i in range(n)]))
        return np.ones(k), np.ones((n, k), dtype=np.complex128)

    with monkeypatch.context() as mp:
        mp.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
        solve_eliashberg_lanczos(
            FourPoint(gamma_arr.copy(), channel, nq, 0, 2, True, True, True, FrequencyNotation.PP),
            FourPoint(chi0_arr.copy(), SpinChannel.NONE, nq, 0, 1, True, True, True, FrequencyNotation.PP),
            (0, 0),
        )
    return dense[0]


def _symmetrize_tr_inversion(arr: np.ndarray, nq: tuple, two_fermion: bool) -> np.ndarray:
    """Averages a compressed-q pp array with its Gamma(q,v,v')=Gamma(-q,-v,-v') (time-reversal-plus-inversion) image."""
    grid = arr.reshape(nq + arr.shape[1:])
    flipped = np.roll(np.flip(grid, axis=(0, 1, 2)), shift=1, axis=(0, 1, 2))
    flipped = np.flip(flipped, axis=(-1, -2)) if two_fermion else np.flip(flipped, axis=-1)
    return (0.5 * (grid + flipped)).reshape(arr.shape)


@pytest.mark.parametrize("channel", [SpinChannel.SING, SpinChannel.TRIP])
def test_kernel_conserves_frequency_parity_only_for_tr_inversion_symmetric_vertex(monkeypatch, channel):
    """The densified kernel commutes with nu -> -nu for a TR-plus-inversion-symmetric vertex, not for a generic one."""
    nq, o, niv_pp = (2, 2, 1), 2, 2
    nq_tot, n2 = int(np.prod(nq)), 2 * niv_pp
    rng = np.random.default_rng(0)
    gamma = rng.standard_normal((nq_tot, o, o, o, o, n2, n2)) + 1j * rng.standard_normal((nq_tot, o, o, o, o, n2, n2))
    chi0 = rng.standard_normal((nq_tot, o, o, o, o, n2)) + 1j * rng.standard_normal((nq_tot, o, o, o, o, n2))
    gap_shape = nq + (o, o) + (n2,)

    m_generic = _densify_pairing_kernel(monkeypatch, gamma, chi0, nq, channel)
    m_symm = _densify_pairing_kernel(
        monkeypatch,
        _symmetrize_tr_inversion(gamma, nq, two_fermion=True),
        _symmetrize_tr_inversion(chi0, nq, two_fermion=False),
        nq,
        channel,
    )
    n = m_generic.shape[0]
    t_mat = np.column_stack(
        [np.flip(np.eye(n, dtype=complex)[:, i].reshape(gap_shape), axis=-1).reshape(-1) for i in range(n)]
    )
    generic_commutator = np.abs(m_generic @ t_mat - t_mat @ m_generic).max() / np.abs(m_generic).max()
    symm_commutator = np.abs(m_symm @ t_mat - t_mat @ m_symm).max() / np.abs(m_symm).max()
    assert symm_commutator < 1e-5
    assert generic_commutator > 1e-1


@pytest.mark.parametrize("channel", [SpinChannel.SING, SpinChannel.TRIP])
def test_pairing_kernel_is_the_direct_term_plus_its_exchange_for_any_vertex(monkeypatch, channel):
    """Any vertex gives (1 + E) D: D_ab(k, v) = sum Gamma_bdac(v, v') Y_cd(v'), E X_ab(k, v) = sign X_ba(-k, -v)."""
    monkeypatch.setattr(n_point_base, "DTYPE", np.complex128)
    nq, o, niv_pp = (3, 2, 1), 2, 2
    nq_tot, n2 = int(np.prod(nq)), 2 * niv_pp
    sign = 1 if channel == SpinChannel.SING else -1
    rng = np.random.default_rng(3)
    gamma_shape, chi0_shape = (nq_tot,) + (o,) * 4 + (n2, n2), (nq_tot,) + (o,) * 4 + (n2,)
    gamma = rng.standard_normal(gamma_shape) + 1j * rng.standard_normal(gamma_shape)
    chi0 = rng.standard_normal(chi0_shape) + 1j * rng.standard_normal(chi0_shape)

    kernel = _densify_pairing_kernel(monkeypatch, gamma, chi0, nq, channel)

    k = np.array(np.unravel_index(np.arange(nq_tot), nq)).T
    flat = [np.ravel_multi_index(tuple(np.mod(kk, nq)), nq) for kk in k]
    minus = [np.ravel_multi_index(tuple(np.mod(-kk, nq)), nq) for kk in k]
    direct = np.zeros((nq_tot, o, o, n2, nq_tot, o, o, n2), complex)
    for ik, jk in np.ndindex(nq_tot, nq_tot):
        q = np.ravel_multi_index(tuple(np.mod(k[ik] - k[jk], nq)), nq)
        direct[ik, :, :, :, jk] = np.einsum("bdacvp,cdefp->abvefp", gamma[q], chi0[flat[jk]])
    direct = direct.reshape(kernel.shape) * 0.5 / (nq_tot * config.sys.beta)
    idx = np.arange(len(kernel)).reshape(nq_tot, o, o, n2)
    exchange = np.zeros(kernel.shape)
    exchange[idx.reshape(-1), idx[minus].swapaxes(1, 2)[..., ::-1].reshape(-1)] = sign
    expected = (np.eye(len(kernel)) + exchange) @ direct
    assert np.allclose(kernel, expected, atol=1e-10 * np.abs(expected).max())


def test_solve_eliashberg_lanczos_reseeds_when_symmetry_seed_orthogonal_to_sector(monkeypatch):
    """When the symmetry seed is orthogonal to the sector the solver reseeds so eigsh starts nonzero with parity."""
    nq, niv_pp = (4, 4, 1), 2
    gap_shape = nq + (1, 1) + (2 * niv_pp,)
    config.eliashberg.n_eig = 1
    config.eliashberg.epsilon = 1e-10
    config.eliashberg.symmetry = "d-wave"
    config.eliashberg.resolve_parity_sectors = True
    gamma, chi0 = _single_band_pp_operands(nq, niv_pp, seed=5)

    seeds = []

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        seeds.append(v0.copy())
        n = op.shape[0]
        return np.arange(k, 0, -1).astype(float), np.ones((n, k), dtype=np.complex64)

    with monkeypatch.context() as mp:
        mp.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
        result = solve_eliashberg_lanczos(gamma, chi0, (0, 0))

    assert set(result) == {"even", "odd"}
    v0_odd = seeds[1].reshape(gap_shape)
    assert np.linalg.norm(v0_odd) > 0
    assert np.allclose(_flip_nu(v0_odd), -v0_odd, atol=1e-6) and np.allclose(_at_minus_k(v0_odd), -v0_odd, atol=1e-6)


def test_solve_eliashberg_lanczos_seeds_empty_sector_with_nonzero_base(monkeypatch):
    """On a self-dual 2x2 grid the P-odd singlet sector is empty, so the solver seeds eigsh with the nonzero base."""
    nq, niv_pp = (2, 2, 1), 2
    config.eliashberg.n_eig = 1
    config.eliashberg.epsilon = 1e-10
    config.eliashberg.symmetry = "random"
    config.eliashberg.resolve_parity_sectors = True
    config.eliashberg.symmetrize_degenerate_gaps = False
    gamma, chi0 = _single_band_pp_operands(nq, niv_pp, seed=8)

    seeds = []

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        seeds.append(v0.copy())
        n = op.shape[0]
        return np.zeros(k), np.zeros((n, k), dtype=np.complex64)

    with monkeypatch.context() as mp:
        mp.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
        solve_eliashberg_lanczos(gamma, chi0, (0, 0))

    assert np.linalg.norm(seeds[1]) > 0


def test_solve_eliashberg_lanczos_none_returns_single_unprojected_sector(monkeypatch):
    """With parity resolution off the solve returns one 'none' sector whose matvec is the raw unprojected kernel."""
    nq, niv_pp = (2, 2, 1), 2
    config.eliashberg.n_eig = 2
    config.eliashberg.epsilon = 1e-10
    config.eliashberg.symmetry = "random"
    config.eliashberg.resolve_parity_sectors = False
    gamma, chi0 = _single_band_pp_operands(nq, niv_pp, seed=12)

    calls = []

    def fake_eigsh(op, k, tol, v0, which, maxiter, ncv=None):
        calls.append(op)
        n = op.shape[0]
        return np.arange(k, 0, -1).astype(float), np.ones((n, k), dtype=np.complex64)

    with monkeypatch.context() as mp:
        mp.setattr("dgamore.eliashberg_solver.sp.sparse.linalg.eigsh", fake_eigsh)
        result = solve_eliashberg_lanczos(gamma, chi0, (0, 0))

    assert set(result) == {"none"}
    assert len(calls) == 1 and len(result["none"][1]) == config.eliashberg.n_eig
    assert all(gap.mat.flags.c_contiguous for gap in result["none"][1])


def test_solve_sectors_in_memory_solves_both_channels_in_turn_on_the_single_rank(monkeypatch):
    """The single-rank path builds the bubble once and solves the singlet then the triplet sectors."""
    from dgamore.gap_function import GapFunction

    nq, o, niv_pp = (2, 2, 1), 1, 2
    n2 = 2 * niv_pp
    config.lattice.nk = nq
    config.lattice.k_grid = bz.KGrid(nq, symmetries=[])
    config.eliashberg.n_eig = 2
    config.logger = MagicMock()
    solved, built = [], []

    def fake_solver(gamma, gchi0, ranks, parities=None, u=None):
        solved.append((gamma.channel, ranks, tuple(parities)))
        marker = len(solved)
        gap = np.full(nq + (o, o, n2), marker, dtype=np.complex64)
        return {p: (np.full(2, marker, dtype=float), [GapFunction(gap[:, ::-1]) for _ in range(2)]) for p in parities}

    def fake_bubble(giwk, niv, k_grid):
        built.append(niv)
        return FourPoint(
            np.zeros((4, 1, 1, 1, 1, n2)), SpinChannel.NONE, nq, 0, 1, True, True, True, FrequencyNotation.PP
        )

    monkeypatch.setattr(es, "solve_eliashberg_lanczos", fake_solver)
    monkeypatch.setattr(BubbleGenerator, "create_generalized_chi0_q_pp_w0", fake_bubble)
    shape = (4, o, o, o, o, n2, n2)
    gsing = FourPoint(
        np.zeros(shape, dtype=np.complex64), SpinChannel.SING, nq, 0, 2, True, True, True, FrequencyNotation.PP
    )
    gtrip = FourPoint(
        np.zeros(shape, dtype=np.complex64), SpinChannel.TRIP, nq, 0, 2, True, True, True, FrequencyNotation.PP
    )
    giwk = GreensFunction(np.zeros(nq + (o, o, 10), dtype=np.complex64), nk=nq)
    results = es._solve_sectors_in_memory(gsing, gtrip, giwk, niv_pp, ["even", "odd"])

    assert built == [niv_pp]
    assert solved == [(SpinChannel.SING, (0,), ("even", "odd")), (SpinChannel.TRIP, (0,), ("even", "odd"))]
    assert set(results) == {(c, p) for c in (SpinChannel.SING, SpinChannel.TRIP) for p in ("even", "odd")}
    for (channel, _), (lambdas, gaps) in results.items():
        marker = 1 if channel == SpinChannel.SING else 2
        assert lambdas[0] == marker and len(gaps) == 2
        assert all(np.all(gap.mat == marker) for gap in gaps)


def test_compute_once_per_node_evaluates_the_builder_only_on_the_node_root():
    """_compute_once_per_node runs the builder once per node and hands that result to the node's other ranks."""
    from tests.conftest import FAKE_MPI, run_parallel

    def fn(comm, r):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        return _compute_once_per_node(node_comm, lambda: f"built-by-{r}")

    _, results = run_parallel(4, fn, hostnames=["a", "a", "b", "b"])
    assert results == ["built-by-0", "built-by-0", "built-by-2", "built-by-2"]


def test_compute_once_per_node_evaluates_the_builder_without_a_node_communicator():
    """_compute_once_per_node falls back to a plain local evaluation when no node communicator is given."""
    assert _compute_once_per_node(None, lambda: "built") == "built"


def test_create_local_f_ud_transformed_w0_is_the_w0_transform_of_the_half_difference(monkeypatch):
    """create_local_f_ud_transformed_w0 returns the pp-w0 transform of 0.5 (F_dens - F_magn) read from file."""
    rng = np.random.default_rng(3)
    shape = (5, 1, 1, 1, 1, 8, 8)
    f_dens = LocalFourPoint(rng.random(shape) + 1j * rng.random(shape), SpinChannel.DENS, 1, 2, False, True)
    f_magn = LocalFourPoint(rng.random(shape) + 1j * rng.random(shape), SpinChannel.MAGN, 1, 2, False, True)
    stored = {SpinChannel.DENS: f_dens, SpinChannel.MAGN: f_magn}
    monkeypatch.setattr(
        LocalFourPoint, "load", staticmethod(lambda filename, channel=SpinChannel.NONE: stored[channel].copy())
    )
    expected = transform_vertex_loc_frequencies_w0((f_dens - f_magn).set_channel(SpinChannel.UD).scale(0.5), 2)
    assert np.allclose(create_local_f_ud_transformed_w0(2).mat, expected.mat, atol=1e-6)


@pytest.mark.parametrize("o", [1, 2])
def test_local_vertex_pp_transforms_are_blind_to_a_nu_prime_restricted_vertex(o):
    """Both pp transforms of the local full vertex ignore the nu' columns outside the core box they cut to."""
    niw, niv_core, niv_full, niv_pp = 6, 8, 12, 3
    rng = np.random.default_rng(5)
    shape = (o, o, o, o, niw + 1, 2 * niv_full, 2 * niv_full)
    full = LocalFourPoint(
        (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64),
        SpinChannel.DENS,
        1,
        2,
        False,
        True,
    )
    cut = LocalFourPoint(
        full.mat[..., niv_full - niv_core : niv_full + niv_core].copy(), SpinChannel.DENS, 1, 2, False, True
    )

    assert cut.niv_first == niv_full and cut.niv_second == niv_core
    assert np.array_equal(
        transform_vertex_loc_frequencies_w0(full.copy(), niv_pp).mat,
        transform_vertex_loc_frequencies_w0(cut.copy(), niv_pp).mat,
    )
    assert np.array_equal(
        full.copy().cut_niv(niv_pp).change_frequency_notation_ph_to_pp_w0().mat,
        cut.copy().cut_niv(niv_pp).change_frequency_notation_ph_to_pp_w0().mat,
    )


@pytest.mark.parametrize(
    "resolve, parities, expected",
    [
        (False, None, "the singlet channel"),
        (True, None, "the singlet/even & odd sectors"),
        (True, ["odd"], "the singlet/odd sector"),
        (True, ["even"], "the singlet/even sector"),
    ],
)
def test_sector_log_label_names_the_sectors_a_call_covers(resolve, parities, expected):
    """The log label names the covered sectors, so concurrently solving ranks never emit identical lines."""
    config.eliashberg.resolve_parity_sectors = resolve
    assert _sector_log_label(SpinChannel.SING, parities) == expected


def test_sector_log_label_distinguishes_the_channels():
    """Both channels get their own label, so the four concurrent sector solves are told apart in the log."""
    config.eliashberg.resolve_parity_sectors = True
    labels = [_sector_log_label(c, [p]) for c in (SpinChannel.SING, SpinChannel.TRIP) for p in ("even", "odd")]
    assert len(set(labels)) == 4


# ============================================================================
# Combined momentum-plus-orbital mirrors

# orbital order d_xy, d_xz, d_yz; a mirror k_i -> -k_i flips the two orbitals that extend along k_i
_T2G_MIRROR_SIGNS = {0: (-1.0, -1.0, 1.0), 1: (-1.0, 1.0, -1.0), 2: (1.0, -1.0, -1.0)}


def _t2g_orbital_mirrors() -> dict:
    """The orbital part {axis: U} of the coordinate mirrors for three t2g orbitals."""
    return {axis: np.diag(signs).astype(np.complex128) for axis, signs in _T2G_MIRROR_SIGNS.items()}


def _combined_mirror_column(column: np.ndarray, gap_shape: tuple, axis: int, u: np.ndarray = None) -> np.ndarray:
    """Applies Delta(k) -> U Delta(M_axis k) U^dag to a flattened gap column (momentum only when ``u`` is None)."""
    idx = (gap_shape[axis] - np.arange(gap_shape[axis])) % gap_shape[axis]
    take = [slice(None)] * len(gap_shape)
    take[axis] = idx
    reflected = column.reshape(gap_shape)[tuple(take)]
    if u is None:
        return reflected.ravel()
    return np.einsum("ap,xyzpqv,bq->xyzabv", u, reflected, np.conj(u)).ravel()


def _mirror_signature(column: np.ndarray, gap_shape: tuple, mirrors: dict = None) -> np.ndarray:
    """The three mirror Rayleigh quotients <Delta|T_axis|Delta> of a normalized gap column."""
    mirrors = mirrors or {}
    return np.array(
        [
            float(np.vdot(column, _combined_mirror_column(column, gap_shape, axis, mirrors.get(axis))).real)
            for axis in range(3)
        ]
    )


def _make_t2g_mixed_triplet(nk: int = 4, n2: int = 4, off_weight: float = 0.8) -> tuple[np.ndarray, tuple]:
    """
    Builds an orthonormal t2g triplet of known mirror parity whose partners are exact +/-1 eigenstates of the
    combined momentum-plus-orbital mirrors but not of the momentum-only ones. Each partner carries an
    orbital-diagonal piece (s_o s_o = +1, so its sign comes from the momentum parity alone) plus an off-diagonal
    piece in one orbital pair (s_{o1} s_{o2} = -1 on two of the three axes), chosen so that both pieces end up with
    the same combined sign. The three partners have mirror signatures (+,-,-), (-,+,-) and (-,-,+).
    """
    gap_shape = (nk, nk, nk, 3, 3, n2)
    s = np.sin(2 * np.pi * np.arange(nk) / nk)
    g_v = np.linspace(1.0, 0.5, n2)
    sx, sy, sz = s[:, None, None, None], s[None, :, None, None], s[None, None, :, None]
    columns = []
    for diag_f, (o1, o2) in ((sy * sz, (0, 1)), (sx * sz, (0, 2)), (sx * sy, (1, 2))):
        c = np.zeros(gap_shape, dtype=np.complex128)
        c[:, :, :, 0, 0] = diag_f * g_v
        c[:, :, :, o1, o2] = off_weight * g_v
        c[:, :, :, o2, o1] = off_weight * g_v
        columns.append(c.ravel() / np.linalg.norm(c))
    return np.stack(columns, axis=1), gap_shape


def _make_eg_like_doublet(nk: int = 4, n2: int = 4) -> tuple[np.ndarray, tuple]:
    """
    Builds an orthonormal orbital-diagonal doublet that is even under every coordinate mirror - the E_g situation
    the coordinate mirrors provably cannot split, since an orbital-diagonal state picks up s_o s_o = +1 everywhere.
    """
    gap_shape = (nk, nk, nk, 2, 2, n2)
    c_k = np.cos(2 * np.pi * np.arange(nk) / nk)
    g_v = np.linspace(1.0, 0.5, n2)
    forms = (np.ones((nk, nk, nk, 1)), (c_k[:, None, None] * c_k[None, :, None])[..., None])
    columns = []
    for orbital, form in enumerate(forms):
        c = np.zeros(gap_shape, dtype=np.complex128)
        c[:, :, :, orbital, orbital] = form * g_v
        columns.append(c.ravel() / np.linalg.norm(c))
    return np.stack(columns, axis=1), gap_shape


def _cubic_t2g_hamiltonian(nk: int = 8, t: float = 0.25, tp: float = 0.03, ti: float = 0.02) -> np.ndarray:
    """
    Cubic t2g Hamiltonian in the orbital order d_xy, d_xz, d_yz (kept in sync with the copy in
    test_symmetry_reduction.py). The inter-orbital terms carry the only momentum dependence compatible with the t2g
    mirror signs, which is what lets the mirror solver pin the signs down.
    """
    k = 2 * np.pi * np.arange(nk) / nk
    kx, ky, kz = k[:, None, None], k[None, :, None], k[None, None, :]
    c, s = np.cos, np.sin
    h = np.zeros((nk, nk, nk, 3, 3), dtype=complex)
    h[..., 0, 0] = -2 * t * (c(kx) + c(ky)) - 2 * tp * c(kz)
    h[..., 1, 1] = -2 * t * (c(kx) + c(kz)) - 2 * tp * c(ky)
    h[..., 2, 2] = -2 * t * (c(ky) + c(kz)) - 2 * tp * c(kx)
    h[..., 0, 1] = h[..., 1, 0] = ti * s(ky) * s(kz)
    h[..., 0, 2] = h[..., 2, 0] = ti * s(kx) * s(kz)
    h[..., 1, 2] = h[..., 2, 1] = ti * s(kx) * s(ky)
    return h


def _mix(block: np.ndarray, seed: int) -> np.ndarray:
    """Scrambles a cluster into an oblique, non-orthogonal basis the way ARPACK may hand one back."""
    rng = np.random.default_rng(seed)
    n = block.shape[1]
    return block @ (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))


def _loewdin(block: np.ndarray) -> np.ndarray:
    """The Loewdin basis symmetrize_degenerate_gaps falls back to: column-normalize, then apply S^{-1/2}."""
    block = block / np.linalg.norm(block, axis=0)
    eigs, u = np.linalg.eigh(block.conj().T @ block)
    return block @ (u @ np.diag(eigs**-0.5) @ u.conj().T)


def test_mirror_acts_on_orbitals_only_for_non_scalar_matrices():
    """U D U^T (U^2 = 1) is the identity map exactly when U is a multiple of the identity."""
    assert not _mirror_acts_on_orbitals(None)
    assert not _mirror_acts_on_orbitals(np.eye(1, dtype=complex))
    assert not _mirror_acts_on_orbitals(np.eye(3, dtype=complex))
    assert not _mirror_acts_on_orbitals(-np.eye(3, dtype=complex))
    assert not _mirror_acts_on_orbitals(np.exp(0.7j) * np.eye(3))
    assert _mirror_acts_on_orbitals(np.diag([-1.0, -1.0, 1.0]).astype(complex))


def test_validated_orbital_mirrors_keeps_only_matching_orbital_dimensions():
    """Mirrors discovered for a different orbital count must never be applied silently."""
    gap_shape = (4, 4, 4, 3, 3, 4)
    mirrors = {0: np.eye(3), 1: np.eye(2), 2: None}

    validated = _validated_orbital_mirrors(gap_shape, mirrors)

    assert sorted(validated) == [0]
    assert validated[0].dtype == np.complex128
    assert _validated_orbital_mirrors(gap_shape, None) == {}


def test_mirror_operator_applies_the_orbital_signs_on_top_of_the_reflection():
    """The operator is Delta_{o1 o2}(k) -> s_{o1} s_{o2} Delta_{o1 o2}(M k) for a diagonal-sign orbital mirror."""
    gap_shape = (4, 4, 4, 3, 3, 2)
    rng = np.random.default_rng(4)
    column = (rng.standard_normal(gap_shape) + 1j * rng.standard_normal(gap_shape)).ravel()

    for axis, signs in _T2G_MIRROR_SIGNS.items():
        got = _mirror_operator(gap_shape, axis, np.diag(signs).astype(np.complex128))(column)
        reflected = _combined_mirror_column(column, gap_shape, axis).reshape(gap_shape)
        expected = (np.array(signs)[:, None] * np.array(signs)[None, :])[None, None, None, :, :, None] * reflected
        assert np.allclose(got, expected.ravel(), atol=1e-12)


def test_mirror_operator_is_an_involution_and_norm_preserving():
    """Applying the combined mirror twice is the identity, so its eigenvalues can only be +/-1."""
    gap_shape = (4, 4, 4, 3, 3, 2)
    rng = np.random.default_rng(6)
    column = (rng.standard_normal(gap_shape) + 1j * rng.standard_normal(gap_shape)).ravel()

    for axis, u in _t2g_orbital_mirrors().items():
        op = _mirror_operator(gap_shape, axis, u)
        assert np.allclose(op(op(column)), column, atol=1e-12)
        assert np.isclose(np.linalg.norm(op(column)), np.linalg.norm(column))


def test_mirror_operator_transforms_the_gap_as_a_pair_amplitude_for_a_complex_orbital_mirror():
    """With a complex orbital mirror U (any global phase) the gap goes to U D(M k) U^T, an involution."""
    gap_shape = (4, 3, 1, 2, 2, 4)
    rng = np.random.default_rng(3)
    v = np.linalg.qr(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))[0]
    u0 = v @ np.diag([1.0, -1.0]) @ v.conj().T
    gap = rng.standard_normal(gap_shape) + 1j * rng.standard_normal(gap_shape)
    op = _mirror_operator(gap_shape, 0, np.exp(0.7j) * u0)

    expected = np.einsum("ap,xyzpqv,bq->xyzabv", u0, gap[(-np.arange(4)) % 4], u0)
    assert np.allclose(op(gap.ravel()), expected.ravel(), atol=1e-12)
    assert np.allclose(op(op(gap.ravel())), gap.ravel(), atol=1e-12)


def test_mirror_operator_without_an_orbital_matrix_is_a_pure_momentum_reflection():
    """A missing or scalar orbital matrix leaves the historical momentum-only reflection untouched."""
    gap_shape = (4, 4, 4, 2, 2, 2)
    rng = np.random.default_rng(8)
    column = (rng.standard_normal(gap_shape) + 1j * rng.standard_normal(gap_shape)).ravel()

    for u in (None, np.eye(2, dtype=complex), np.exp(1.1j) * np.eye(2)):
        got = _mirror_operator(gap_shape, 1, u)(column)
        assert np.allclose(got, _combined_mirror_column(column, gap_shape, 1), atol=1e-12)


def test_momentum_only_mirror_measures_diagonal_minus_off_diagonal_weight():
    """Without the orbital factor the mirror quotient reads the diagonal-minus-off-diagonal weight, not +/-1."""
    block, gap_shape = _make_t2g_mixed_triplet()

    for col in range(3):
        column = block[:, col]
        weights = np.abs(column.reshape(gap_shape)) ** 2
        diagonal = float(np.einsum("xyzoov->", weights))
        difference = abs(diagonal - (1.0 - diagonal))
        signature = _mirror_signature(column, gap_shape)
        assert 0.1 < diagonal < 0.9  # substantial weight in both orbital sectors
        assert np.allclose(sorted(np.abs(signature)), sorted([1.0, difference, difference]), atol=1e-10), signature


def test_orient_cluster_by_mirrors_falls_back_without_orbital_mirrors_for_a_multi_orbital_multiplet():
    """Momentum-only mirrors are not a symmetry of a multi-orbital kernel, so the multiplet is left alone."""
    block, gap_shape = _make_t2g_mixed_triplet()

    assert _orient_cluster_by_mirrors(np.linalg.qr(_mix(block, 5))[0], gap_shape) is None


def test_orient_cluster_by_mirrors_resolves_a_multi_orbital_multiplet_with_orbital_mirrors():
    """With the orbital factor the partners are clean +/-1 eigenstates, ordered by the axes they are odd under."""
    block, gap_shape = _make_t2g_mixed_triplet()
    mirrors = _t2g_orbital_mirrors()

    fixed = _orient_cluster_by_mirrors(np.linalg.qr(_mix(block, 5))[0], gap_shape, orbital_mirrors=mirrors)

    assert fixed is not None
    assert np.allclose(fixed.conj().T @ fixed, np.eye(3), atol=1e-10)
    # sorted lexicographically by odd axes: (0,1), (0,2), (1,2) - i.e. the input triplet in reverse
    for col, (parent, expected) in enumerate(
        ((block[:, 2], (-1.0, -1.0, 1.0)), (block[:, 1], (-1.0, 1.0, -1.0)), (block[:, 0], (1.0, -1.0, -1.0)))
    ):
        signature = _mirror_signature(fixed[:, col], gap_shape, mirrors)
        assert np.allclose(signature, expected, atol=1e-10), signature
        for axis in range(3):
            mirrored = _combined_mirror_column(fixed[:, col], gap_shape, axis, mirrors[axis])
            assert np.allclose(mirrored, expected[axis] * fixed[:, col], atol=1e-10)
        assert abs(np.vdot(fixed[:, col], parent)) > 1 - 1e-10


def test_orient_cluster_by_mirrors_resolves_a_purely_local_triplet_with_orbital_mirrors():
    """A momentum-independent triplet is invisible to momentum-only mirrors but split by the orbital factor."""
    block, gap_shape = _make_local_orbital_triplet()
    mirrors = _t2g_orbital_mirrors()

    assert _orient_cluster_by_mirrors(block, gap_shape) is None  # momentum-only mirrors act as the identity here

    fixed = _orient_cluster_by_mirrors(block, gap_shape, orbital_mirrors=mirrors)

    assert fixed is not None
    for col, (parent, expected) in enumerate(
        ((block[:, 2], (-1.0, -1.0, 1.0)), (block[:, 1], (-1.0, 1.0, -1.0)), (block[:, 0], (1.0, -1.0, -1.0)))
    ):
        assert np.allclose(_mirror_signature(fixed[:, col], gap_shape, mirrors), expected, atol=1e-12)
        assert abs(np.vdot(fixed[:, col], parent)) > 1 - 1e-12


def test_symmetrize_degenerate_gaps_returns_clean_mirror_eigenstates_for_a_multi_orbital_triplet():
    """End to end: an oblique multi-orbital triplet comes back orthonormal and exactly +/-1 under every mirror."""
    block, gap_shape = _make_t2g_mixed_triplet()
    mirrors = _t2g_orbital_mirrors()

    fixed = symmetrize_degenerate_gaps(np.array([0.5, 0.5, 0.5]), _mix(block, 12), gap_shape, orbital_mirrors=mirrors)

    assert np.allclose(fixed.conj().T @ fixed, np.eye(3), atol=1e-10)
    for col in range(3):
        signature = _mirror_signature(fixed[:, col], gap_shape, mirrors)
        assert np.allclose(np.abs(signature), 1.0, atol=1e-10), signature
        for axis in range(3):
            mirrored = _combined_mirror_column(fixed[:, col], gap_shape, axis, mirrors[axis])
            assert np.allclose(mirrored, signature[axis] * fixed[:, col], atol=1e-10)
    patterns = {tuple(np.sign(_mirror_signature(fixed[:, c], gap_shape, mirrors))) for c in range(3)}
    assert len(patterns) == 3  # no two partners share a sign pattern


def test_symmetrize_degenerate_gaps_without_orbital_mirrors_keeps_the_loewdin_basis():
    """The same triplet, symmetrized with momentum-only mirrors, must be left in its Loewdin basis."""
    block, gap_shape = _make_t2g_mixed_triplet()
    oblique = _mix(block, 12)
    loewdin = _loewdin(oblique)

    fixed = symmetrize_degenerate_gaps(np.array([0.5, 0.5, 0.5]), oblique, gap_shape)

    for col in range(3):
        assert abs(np.vdot(fixed[:, col], loewdin[:, col])) > 1 - 1e-10


def test_symmetrize_degenerate_gaps_is_idempotent_for_a_multi_orbital_triplet():
    """Symmetrizing twice with the orbital mirrors reproduces the first result exactly."""
    block, gap_shape = _make_t2g_mixed_triplet()
    mirrors = _t2g_orbital_mirrors()
    lambdas = np.array([0.5, 0.5, 0.5])

    once = symmetrize_degenerate_gaps(lambdas, _mix(block, 3), gap_shape, orbital_mirrors=mirrors)
    twice = symmetrize_degenerate_gaps(lambdas, once, gap_shape, orbital_mirrors=mirrors)

    assert np.allclose(once, twice, atol=1e-10)


def test_symmetrize_degenerate_gaps_resolves_a_multi_orbital_doublet_with_orbital_mirrors():
    """The two-fold cluster path needs the orbital factor too: M_y splits the pair only once it is included."""
    block, gap_shape = _make_t2g_mixed_triplet()
    mirrors = _t2g_orbital_mirrors()
    pair = block[:, :2]  # partner 0 is odd and partner 1 even under M_y, so M_y alone resolves this pair

    fixed = symmetrize_degenerate_gaps(np.array([0.5, 0.5]), _mix(pair, 21), gap_shape, orbital_mirrors=mirrors)

    assert np.allclose(fixed.conj().T @ fixed, np.eye(2), atol=1e-10)
    for col, (parent, sign) in enumerate(((block[:, 1], 1.0), (block[:, 0], -1.0))):
        mirrored = _combined_mirror_column(fixed[:, col], gap_shape, 1, mirrors[1])
        assert np.allclose(mirrored, sign * fixed[:, col], atol=1e-10)
        assert abs(np.vdot(fixed[:, col], parent)) > 1 - 1e-10


def test_symmetrize_degenerate_gaps_leaves_a_multi_orbital_doublet_alone_without_orbital_mirrors():
    """Without the orbital factor M_y is not a symmetry of the pair, so the Loewdin basis is kept."""
    block, gap_shape = _make_t2g_mixed_triplet()
    oblique = _mix(block[:, :2], 21)
    loewdin = _loewdin(oblique)

    fixed = symmetrize_degenerate_gaps(np.array([0.5, 0.5]), oblique, gap_shape)

    for col in range(2):
        assert abs(np.vdot(fixed[:, col], loewdin[:, col])) > 1 - 1e-10


def test_symmetrize_degenerate_gaps_keeps_the_loewdin_basis_for_an_eg_like_doublet():
    """Coordinate mirrors cannot split an E_g doublet, so the pair keeps its Loewdin basis (not a noise rotation)."""
    block, gap_shape = _make_eg_like_doublet()
    mirrors = {axis: np.diag([1.0, -1.0]).astype(np.complex128) for axis in range(3)}
    for col in range(2):  # both partners are even under every mirror, with or without the orbital factor
        assert np.allclose(_mirror_signature(block[:, col], gap_shape, mirrors), 1.0, atol=1e-12)

    fixed = symmetrize_degenerate_gaps(np.array([0.5, 0.5]), block, gap_shape, orbital_mirrors=mirrors)

    assert np.allclose(np.abs(fixed.conj().T @ block), np.eye(2), atol=1e-10)


def test_symmetrize_degenerate_gaps_keeps_a_doublet_that_is_not_a_clean_mirror_eigenspace():
    """A doublet whose M_y projection is not +/-1 is kept as is instead of rotated into a meaningless basis."""
    gap_shape = (6, 6, 1, 2, 2, 4)
    rng = np.random.default_rng(19)
    n = int(np.prod(gap_shape))
    block, _ = np.linalg.qr(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))
    mirrors = {axis: np.diag([1.0, -1.0]).astype(np.complex128) for axis in range(3)}

    fixed = symmetrize_degenerate_gaps(np.array([0.5, 0.5]), block, gap_shape, orbital_mirrors=mirrors)

    assert np.allclose(np.abs(fixed.conj().T @ block), np.eye(2), atol=1e-10)


def test_symmetrize_degenerate_gaps_ignores_orbital_mirrors_of_the_wrong_orbital_size():
    """Mirrors whose orbital dimension does not match the gap are dropped, reducing to momentum-only reflections."""
    px, py, gap_shape = _make_p_wave_doublet()
    gaps = np.stack([px, py], axis=1) @ np.array([[1.0, 0.5 - 0.2j], [0.3 + 0.1j, 1.0]])
    lambdas = np.array([0.7, 0.7])

    with_bad = symmetrize_degenerate_gaps(lambdas, gaps, gap_shape, orbital_mirrors=_t2g_orbital_mirrors())

    assert np.allclose(with_bad, symmetrize_degenerate_gaps(lambdas, gaps, gap_shape), atol=1e-12)


def test_gap_orbital_mirrors_returns_nothing_for_a_single_orbital_gap():
    """A 1x1 orbital unitary is a phase and cancels in U Delta U^dag, so there is nothing to apply."""
    assert _gap_orbital_mirrors(1) == {}


def test_gap_orbital_mirrors_derives_the_t2g_signs_from_the_configured_hamiltonian():
    """The mirrors are read off the configured H(k) - nothing about the orbital set is hard-coded in the solver."""
    from dgamore.hamiltonian import Hamiltonian

    nk = 8
    config.lattice.nk = (nk, nk, nk)
    config.lattice.k_grid = bz.KGrid(config.lattice.nk, symmetries=[])
    config.lattice.hamiltonian = Hamiltonian().set_ek(_cubic_t2g_hamiltonian(nk=nk))

    mirrors = _gap_orbital_mirrors(3)

    assert sorted(mirrors) == [0, 1, 2]
    for axis, signs in _T2G_MIRROR_SIGNS.items():
        expected = np.diag(signs)
        assert np.allclose(mirrors[axis], expected, atol=1e-8) or np.allclose(mirrors[axis], -expected, atol=1e-8)


def test_gap_orbital_mirrors_returns_nothing_when_the_hamiltonian_is_unavailable():
    """A failing symmetry probe must degrade to momentum-only mirrors, never abort the solve."""
    from types import SimpleNamespace

    config.logger = MagicMock()
    config.lattice.hamiltonian = SimpleNamespace(get_ek=MagicMock(side_effect=RuntimeError("no hopping set")))

    assert _gap_orbital_mirrors(3) == {}


def test_solve_pairing_sectors_runs_the_block_iteration_where_the_symmetry_forces_multiplets(monkeypatch):
    """A sector with a forced block size is solved by the block iteration, which returns both partners of a doublet."""
    m, n_eig = 30, 4
    h, seeds = _doublet_problem(m)
    gap_shape = (2 * m, 1, 1, 1, 1, 1)
    monkeypatch.setattr(es, "block_size", lambda k_grid, parity=None: 2)
    config.eliashberg.n_eig = n_eig
    config.eliashberg.epsilon = 1e-10
    config.eliashberg.symmetrize_degenerate_gaps = False
    config.eliashberg.resolve_parity_sectors = None
    config.logger = MagicMock()

    res = es._solve_pairing_sectors(
        mv=lambda gap, eps_t, eps_p: h @ gap,
        gap_shape=gap_shape,
        sign=1,
        channel=SpinChannel.SING,
        nq=gap_shape[:3],
        executor=None,
        ranks=(0, 0),
        base_seed=seeds[0],
        dtype=np.complex128,
    )
    ((lambdas, gaps),) = res.values()
    assert np.allclose(lambdas, np.sort(np.linalg.eigvals(h).real)[::-1][:n_eig], atol=1e-7)
    for lam, gap in zip(lambdas, gaps):
        assert np.linalg.norm(h @ gap.mat.reshape(-1) - lam * gap.mat.reshape(-1)) <= 1e-5


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_solve_pairing_sectors_survives_a_kernel_that_annihilates_the_seed(monkeypatch, weight):
    """A seed in the kernel's null space, or a zero kernel, still gives the exact eigenpairs on one rank."""
    m, n_eig = 20, 3
    rng = np.random.default_rng(3)
    b = rng.standard_normal((m, m))
    h = np.kron(np.diag([0.0, weight]), b + b.T) + 0j
    gap_shape = (2 * m, 1, 1, 1, 1, 1)
    monkeypatch.setattr(es, "block_size", lambda k_grid, parity=None: 1)
    config.eliashberg.n_eig = n_eig
    config.eliashberg.epsilon = 1e-10
    config.eliashberg.symmetrize_degenerate_gaps = False
    config.eliashberg.resolve_parity_sectors = None
    config.logger = MagicMock()

    res = es._solve_pairing_sectors(
        mv=lambda gap, eps_t, eps_p: h @ gap,
        gap_shape=gap_shape,
        sign=1,
        channel=SpinChannel.SING,
        nq=gap_shape[:3],
        executor=None,
        ranks=(0, 0),
        base_seed=np.concatenate([rng.standard_normal(m), np.zeros(m)]) + 0j,
        dtype=np.complex128,
    )
    ((lambdas, gaps),) = res.values()
    assert np.allclose(lambdas, np.linalg.eigvalsh(h)[::-1][:n_eig], atol=1e-7)
    for lam, gap in zip(lambdas, gaps):
        assert np.linalg.norm(h @ gap.mat.reshape(-1) - lam * gap.mat.reshape(-1)) <= 1e-5


def test_solve_pairing_sectors_passes_the_orbital_mirrors_into_the_symmetrization(monkeypatch):
    """The solver hands the discovered mirrors to symmetrize_degenerate_gaps instead of leaving it momentum-only."""
    import dgamore.eliashberg_solver as es

    gap_shape = (2, 2, 1, 3, 3, 2)
    mirrors = _t2g_orbital_mirrors()
    seen = {}

    def fake_symmetrize(lambdas, gaps, shape, tol=1e-4, orbital_mirrors=None):
        seen["orbital_mirrors"] = orbital_mirrors
        return gaps

    n = int(np.prod(gap_shape))
    monkeypatch.setattr(es, "_gap_orbital_mirrors", lambda n_bands: mirrors)
    monkeypatch.setattr(es, "symmetrize_degenerate_gaps", fake_symmetrize)
    monkeypatch.setattr(es.sp.sparse.linalg, "eigsh", lambda *a, **kw: (np.array([0.3]), np.ones((n, 1))))
    config.eliashberg.n_eig = 1
    config.eliashberg.symmetrize_degenerate_gaps = True
    config.eliashberg.resolve_parity_sectors = None
    config.logger = MagicMock()

    es._solve_pairing_sectors(
        mv=lambda gap, eps_t, eps_p: gap,
        gap_shape=gap_shape,
        sign=1,
        channel=SpinChannel.SING,
        nq=gap_shape[:3],
        executor=None,
        ranks=(0, 0),
        base_seed=np.ones(n),
    )

    assert seen["orbital_mirrors"] is mirrors


# --- Slice-direct pairing-vertex construction and streaming save_fq ---

# captured before the autouse mock_numpy_save fixture patches np.save; the constructors load their intermediates
# from disk, so these tests need real file round trips
_real_np_save = np.save

N_Q, N_W, NIV = 2, 7, 4


def _make_single_rank_distributor():
    """Builds a minimal MpiDistributor stand-in on one rank: identity gather/scatter, no-op barrier."""
    dist = MagicMock(comm=SimpleNamespace(rank=0, size=1), my_rank=0, my_slice=slice(None))
    dist.gather.side_effect = lambda mat, root=0: mat
    dist.scatter.side_effect = lambda mat, root=0: mat
    return dist


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(np, "save", _real_np_save)  # restore real saving over the autouse mock

    comm_mock = conftest.create_comm_mock()
    config.logger = DgaLogger(comm_mock, "./")

    config.sys.beta = 7.3
    config.box.niw_core = N_W - 1
    config.box.niv_core = NIV
    config.lattice.k_grid = bz.KGrid((N_Q, 1, 1), symmetries=[])
    config.output.output_path = str(tmp_path)
    config.output.eliashberg_path = str(tmp_path)
    config.eliashberg.perform_eliashberg = True
    config.eliashberg.save_fq = False
    config.lambda_correction.perform_lambda_correction = False
    config.stabilization.use_chi_phys_restriction = False

    yield tmp_path


def _toy_arrays(no, rng, symmetric_bubble=True):
    """Builds a (reversal-symmetric) bubble, a v/v'-symmetric local vertex and a symmetric interaction."""
    beta = config.sys.beta
    chi0_mat = np.zeros((N_Q, no, no, no, no, N_W, 2 * NIV), complex)
    for iq in range(N_Q):
        for iw in range(N_W):
            for iv in range(2 * NIV):
                a = rng.standard_normal((no, no)) + 1j * rng.standard_normal((no, no))
                b = rng.standard_normal((no, no)) + 1j * rng.standard_normal((no, no))
                chi0_mat[iq, ..., iw, iv] = -beta * np.einsum("il,kj->ijkl", a, b)
                if symmetric_bubble:
                    chi0_mat[iq, ..., iw, iv] -= beta * np.einsum("il,kj->ijkl", a.T, b.T)

    gamma_mat = 0.3 * (
        rng.standard_normal((no, no, no, no, N_W, 2 * NIV, 2 * NIV))
        + 1j * rng.standard_normal((no, no, no, no, N_W, 2 * NIV, 2 * NIV))
    )

    u_mat = rng.standard_normal((no, no, no, no))
    u_mat = 0.5 * (u_mat + u_mat.transpose(1, 0, 3, 2))
    u_mat = 0.5 * (u_mat + u_mat.transpose(3, 2, 1, 0))
    return chi0_mat, gamma_mat, u_mat


def _write_intermediates(chi0_mat, gamma_mat, u_mat, no, save_fq=True):
    """
    Regenerates the per-rank SDE intermediates the vertex constructors consume, and returns their inputs. With
    ``save_fq`` the three-leg vertex is written on the whole core box, as the streamed full vertex reads it; without it
    on the pp box only.
    """
    gchi0_q = FourPoint(chi0_mat.copy(), SpinChannel.NONE, (N_Q, 1, 1), 1, 1, False, True, True)
    gchi0_q_inv = gchi0_q.invert()
    gchi0_q_inv.save(name="gchi0_q_inv_rank_0", output_dir=config.output.eliashberg_path)

    gamma_r = LocalFourPoint(gamma_mat.copy(), SpinChannel.DENS, 1, 2, full_niw_range=False).symmetrize_v_vp()
    u_loc = LocalInteraction(0.5 * u_mat)
    v_nonloc = Interaction(np.zeros((N_Q, no, no, no, no)), SpinChannel.NONE, (N_Q, 1, 1), True)
    zero_sum = FourPoint(np.zeros((N_Q, no, no, no, no, N_W)), SpinChannel.NONE, (N_Q, 1, 1), 1, 0, False, True, True)

    dist = _make_single_rank_distributor()
    previous, config.eliashberg.save_fq = config.eliashberg.save_fq, save_fq
    nonlocal_sde.calculate_sigma_kernel_r_q(
        gamma_r, gchi0_q_inv, zero_sum, zero_sum, u_loc, v_nonloc, dist, save_eliashberg=True
    )
    config.eliashberg.save_fq = previous
    return gamma_r, u_loc, v_nonloc, dist


@pytest.mark.parametrize("no", [1, 2])
def test_slice_constructor_reads_the_pp_box_three_leg_vertex_bit_for_bit(setup, no):
    """The three-leg vertex stored on the pp box only gives the same pairing vertex bits as the core-box one."""
    config.sys.n_bands = no
    niv_pp = min(config.box.niw_core // 2, config.box.niv_core // 2)
    chi0_mat, gamma_mat, u_mat = _toy_arrays(no, np.random.default_rng(3))

    gamma_r, u_loc, v_nonloc, dist = _write_intermediates(chi0_mat, gamma_mat, u_mat, no, save_fq=True)
    full_box = pairing_vertex.create_pairing_vertex_slice_q_r(u_loc, v_nonloc, gamma_r, niv_pp, dist)

    gamma_r, u_loc, v_nonloc, dist = _write_intermediates(chi0_mat, gamma_mat, u_mat, no, save_fq=False)
    assert np.load(os.path.join(config.output.eliashberg_path, "vrg_q_dens_rank_0.npy")).shape[-1] == 2 * niv_pp
    pp_box = pairing_vertex.create_pairing_vertex_slice_q_r(u_loc, v_nonloc, gamma_r, niv_pp, dist)

    assert np.array_equal(pp_box.mat, full_box.mat)


@pytest.mark.parametrize("symmetric_bubble", [True, False])
@pytest.mark.parametrize("no", [1, 2, 3])
def test_slice_constructor_matches_streaming_route_in_double_precision(setup, monkeypatch, no, symmetric_bubble):
    """The band solve of the slice constructor and the full inverse of the streaming route agree in complex128."""
    monkeypatch.setattr(n_point_base, "DTYPE", np.complex128)
    config.sys.n_bands = no
    niv_pp = min(config.box.niw_core // 2, config.box.niv_core // 2)
    chi0_mat, gamma_mat, u_mat = _toy_arrays(no, np.random.default_rng(0), symmetric_bubble)

    gamma_r, u_loc, v_nonloc, dist = _write_intermediates(chi0_mat, gamma_mat, u_mat, no)
    reference = pairing_vertex.create_pairing_vertex_streaming_fq(u_loc, v_nonloc, gamma_r, niv_pp, dist)

    gamma_r, u_loc, v_nonloc, dist = _write_intermediates(chi0_mat, gamma_mat, u_mat, no)
    result = pairing_vertex.create_pairing_vertex_slice_q_r(u_loc, v_nonloc, gamma_r, niv_pp, dist)

    assert result.mat.dtype == np.complex128
    assert np.allclose(result.mat, reference.mat, atol=1e-11 * np.max(np.abs(reference.mat)))


@pytest.mark.parametrize("no", [1, 2, 3])
def test_slice_constructor_matches_streaming_route(setup, no):
    """In complex64 the native band solve matches the double-precision streaming route to its rounding."""
    config.sys.n_bands = no
    niv_pp = min(config.box.niw_core // 2, config.box.niv_core // 2)
    chi0_mat, gamma_mat, u_mat = _toy_arrays(no, np.random.default_rng(0))

    gamma_r, u_loc, v_nonloc, dist = _write_intermediates(chi0_mat, gamma_mat, u_mat, no)
    reference = pairing_vertex.create_pairing_vertex_streaming_fq(u_loc, v_nonloc, gamma_r, niv_pp, dist)

    gamma_r, u_loc, v_nonloc, dist = _write_intermediates(chi0_mat, gamma_mat, u_mat, no)
    result = pairing_vertex.create_pairing_vertex_slice_q_r(u_loc, v_nonloc, gamma_r, niv_pp, dist)

    assert result.mat.shape == reference.mat.shape
    assert np.allclose(result.mat, reference.mat, atol=1e-4 * np.max(np.abs(reference.mat)))


def test_slice_constructor_is_bit_invariant_under_the_chunk_budget(setup, monkeypatch):
    """Single-w chunks, w-chunks, whole momenta and momentum groups all reproduce the single-chunk bits exactly."""
    no = 2
    config.sys.n_bands = no
    niv_pp = min(config.box.niw_core // 2, config.box.niv_core // 2)
    chi0_mat, gamma_mat, u_mat = _toy_arrays(no, np.random.default_rng(1))

    gamma_r, u_loc, v_nonloc, dist = _write_intermediates(chi0_mat, gamma_mat, u_mat, no)
    one_chunk = pairing_vertex.create_pairing_vertex_slice_q_r(u_loc, v_nonloc, gamma_r, niv_pp, dist)

    one_wn = no**4 * (2 * niv_pp) ** 2 * np.dtype(es.DTYPE).itemsize
    for budget in (1, 2 * one_wn, N_W * one_wn, 2 * N_W * one_wn):
        gamma_r, u_loc, v_nonloc, dist = _write_intermediates(chi0_mat, gamma_mat, u_mat, no)
        chunked = pairing_vertex.create_pairing_vertex_slice_q_r(
            u_loc, v_nonloc, gamma_r, niv_pp, dist, chunk_bytes=budget
        )
        assert np.array_equal(one_chunk.mat, chunked.mat)

    monkeypatch.setattr(pairing_vertex, "SLICE_CHUNK_BYTES", 1)
    gamma_r, u_loc, v_nonloc, dist = _write_intermediates(chi0_mat, gamma_mat, u_mat, no)
    per_w = pairing_vertex.create_pairing_vertex_slice_q_r(u_loc, v_nonloc, gamma_r, niv_pp, dist)
    assert np.array_equal(one_chunk.mat, per_w.mat)


def _assembled_band(chi0, gamma_r, u_r, scale, beta, niv_band, w_start, inactive_pairs=None):
    """The band solve of the Bethe-Salpeter window the kernel step's builder assembles (stands in for
    invert_with_local_kernel_on_anti_diagonal)."""
    gamma_w = gamma_r.take_wn_slice(w_start, w_start + chi0.current_shape[-2])
    matrix = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma_w, chi0, u_r)
    return matrix.invert_on_anti_diagonal(niv_band, w_start, beta, inactive_pairs)


def _assembled_inverse(chi0, gamma_r, u_r, scale, w_start=0):
    """FourPoint.invert of the Bethe-Salpeter window the kernel step's builder assembles (stands in for
    invert_with_local_kernel)."""
    gamma_w = gamma_r.take_wn_slice(w_start, w_start + chi0.current_shape[-2])
    return sde_kernels.create_inverse_auxiliary_chi_r_q(gamma_w, chi0, u_r).invert(False)


@pytest.mark.parametrize("save_fq", [False, True])
@pytest.mark.parametrize("symmetric_bubble", [True, False])
@pytest.mark.parametrize("no", [1, 3])
def test_pairing_vertex_build_gives_the_bits_of_the_assembled_bethe_salpeter_window(
    setup, monkeypatch, save_fq, symmetric_bubble, no
):
    """Building the slices one at a time gives the pairing vertex and the streamed vertex of the assembled window."""
    config.sys.n_bands, config.sys.beta = no, np.float64(7.3)  # a NumPy-float beta, as the DMFT file gives it
    config.eliashberg.save_fq = save_fq
    niv_pp = min(config.box.niw_core // 2, config.box.niv_core // 2)
    chi0_mat, gamma_mat, u_mat = _toy_arrays(no, np.random.default_rng(4), symmetric_bubble)
    build = (
        pairing_vertex.create_pairing_vertex_streaming_fq if save_fq else pairing_vertex.create_pairing_vertex_slice_q_r
    )
    file_path = f"{config.output.output_path}/f_irrq_dens.npy"

    gamma_r, u_loc, v_nonloc, dist = _write_intermediates(chi0_mat, gamma_mat, u_mat, no)
    per_slice = build(u_loc, v_nonloc, gamma_r, niv_pp, dist).mat
    streamed = np.load(file_path) if save_fq else None

    monkeypatch.setattr(FourPoint, "invert_with_local_kernel_on_anti_diagonal", _assembled_band)
    monkeypatch.setattr(FourPoint, "invert_with_local_kernel", _assembled_inverse)
    gamma_r, u_loc, v_nonloc, dist = _write_intermediates(chi0_mat, gamma_mat, u_mat, no)
    assembled = build(u_loc, v_nonloc, gamma_r, niv_pp, dist).mat

    assert per_slice.dtype == np.complex64 and np.array_equal(per_slice, assembled)
    assert not save_fq or np.array_equal(streamed, np.load(file_path))


@pytest.mark.parametrize("lam", [0.0, 0.2])
@pytest.mark.parametrize("no, blocks", [(1, False), (2, False), (2, True)])
def test_ladder_vertex_chunk_is_the_auxiliary_ladder_vertex_in_double_precision(monkeypatch, no, blocks, lam):
    """The Gamma-ladder chunk with its middle is F* + (gamma* U~ - gamma* U~ chi^ U~) * gamma~* of the auxiliary
    ladder (shift U_r), with V(q), shell sums and a lambda-shifted chi^, on the whole box; with ``blocks`` the
    inter-orbital pairs carry no vertex or interaction and the chunk drops them, as the pairing-vertex build does."""
    monkeypatch.setattr(n_point_base, "DTYPE", np.complex128)
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    config.sys.beta = beta = 7.3
    rng = np.random.default_rng(17)
    chi0_mat, gamma_mat, u_mat = _toy_arrays(no, rng)
    if blocks:
        eye = np.eye(no)
        gamma_mat = gamma_mat * np.einsum("ab,cd->abcd", eye, eye)[..., None, None, None]
        u_mat = u_mat * np.einsum("ab,bc,cd->abcd", eye, eye, eye)
    gamma_r = LocalFourPoint(gamma_mat, SpinChannel.DENS, 1, 2, full_niw_range=False).symmetrize_v_vp()
    u_loc = LocalInteraction(0.5 * u_mat)
    v_mat = rng.standard_normal((N_Q,) + (no,) * 4)
    v_nonloc = Interaction(0.05 * (v_mat + v_mat.transpose(0, 2, 1, 4, 3)), SpinChannel.NONE, (N_Q, 1, 1), True)
    meta = (SpinChannel.NONE, (N_Q, 1, 1), 1, 0, False, True, True)
    sums = [FourPoint(0.01 * rng.standard_normal((N_Q,) + (no,) * 4 + (N_W,)) + 0j, *meta) for _ in range(2)]
    gchi0_q_inv = FourPoint(chi0_mat, SpinChannel.NONE, (N_Q, 1, 1), 1, 1, False, True, True).invert()
    u_r_loc = u_loc.as_channel(SpinChannel.DENS)
    u_r = u_r_loc + v_nonloc.as_channel(SpinChannel.DENS)
    aux = sde_kernels.create_auxiliary_chi_r_q_sum(gamma_r, gchi0_q_inv, u_loc)
    chi = sde_kernels.create_generalized_chi_q_with_shell_correction(aux.sum_over_all_vn(beta), *sums, u_loc, v_nonloc)
    one = LocalInteraction(np.einsum("ad,bc->abcd", np.eye(no), np.eye(no)))
    chi_hat = (chi.invert() + one.scale(lam, copy=True)).invert()
    ladder = sde_kernels.create_auxiliary_chi_r_q_sum(gamma_r, gchi0_q_inv, u_loc, subtract_u=False)
    middle = sde_kernels.create_ladder_vertex_middle(ladder.sum_over_all_vn(beta), *sums, u_loc, v_nonloc, chi, chi_hat)
    vrg_g = sde_kernels.create_vrg_r_q(ladder, gchi0_q_inv)
    inactive = gamma_r.orbital_pairs_without_vertex(u_r_loc)
    assert inactive.tolist() == ([1, 2] if blocks else [])

    out = pairing_vertex._build_ladder_vertex_chunk(gamma_r, gchi0_q_inv, vrg_g, middle, 0, N_W, None, inactive)

    chi_aux = gchi0_q_inv.invert_with_local_kernel(gamma_r, u_r_loc, 1.0 / beta**2, 0)
    vrg_right = (chi_aux.sum_over_vn(beta, axis=(-2,)) @ gchi0_q_inv).scale(beta)
    ref = (gchi0_q_inv @ chi_aux @ gchi0_q_inv).scale(-(beta**2)).add_on_vn_diagonal(gchi0_q_inv, factor=beta**2)
    vrg = sde_kernels.create_vrg_r_q(aux, gchi0_q_inv)
    ref = ref.add((vrg @ u_r - vrg @ (u_r @ chi_hat @ u_r)) * vrg_right)
    assert np.allclose(out.mat, ref.mat, rtol=0.0, atol=1e-10 * np.abs(ref.mat).max())


def _write_random_intermediates(no: int, niv: int, niw: int, nq: int):
    """
    Writes random rank-0 pairing-vertex intermediates of the given box and returns (gamma_r, u_loc, v_nonloc). The
    three-leg vertex is written on the pp box unless the full vertex is streamed, as the kernel step writes it.
    """
    config.sys.n_bands, config.box.niv_core, config.box.niw_core = no, niv, niw
    config.lattice.k_grid = bz.KGrid((nq, 1, 1), symmetries=[])
    rng, vn, wp = np.random.default_rng(3), 2 * niv, niw + 1
    gamma = rng.standard_normal((no,) * 4 + (wp, vn, vn)) + 1j * rng.standard_normal((no,) * 4 + (wp, vn, vn))
    chi0_inv = rng.standard_normal((nq,) + (no,) * 4 + (wp, vn)) + 1j * rng.standard_normal(
        (nq,) + (no,) * 4 + (wp, vn)
    )
    for a, b in np.ndindex(no, no):
        chi0_inv[:, a, b, b, a] += 30.0
    path = config.output.eliashberg_path
    np.save(f"{path}/gchi0_q_inv_rank_0.npy", chi0_inv.astype(np.complex64))
    niv_vrg = niv if config.eliashberg.save_fq else min(niw // 2, niv // 2)
    vrg = (0.01 * chi0_inv + 1.0)[..., niv - niv_vrg : niv + niv_vrg]
    np.save(f"{path}/vrg_q_dens_rank_0.npy", vrg.astype(np.complex64))
    np.save(f"{path}/chi_phys_q_dens_rank_0.npy", (0.01 * chi0_inv[..., 0]).astype(np.complex64))
    np.save(f"{path}/vrg_middle_q_dens_rank_0.npy", (0.01 * chi0_inv[..., 0]).astype(np.complex64))
    u_loc = LocalInteraction(rng.standard_normal((no,) * 4))
    v_nonloc = Interaction(np.zeros((nq,) + (no,) * 4), SpinChannel.NONE, (nq, 1, 1), True)
    return LocalFourPoint(gamma, SpinChannel.DENS, 1, 2, False, True), u_loc, v_nonloc


@pytest.mark.parametrize(
    "bare_vertex, save_fq, no, niv, niw",
    [
        (False, False, 3, 12, 12),
        (False, False, 2, 20, 6),
        (False, True, 3, 12, 12),
        (True, False, 3, 16, 16),
        (True, True, 3, 16, 16),
    ],
)
@pytest.mark.parametrize("budget", [1, memory_estimator.MAX_CHUNK_BUDGET_BYTES])
def test_fq_estimate_bounds_the_traced_peak_of_the_pairing_vertex_build(
    setup, bare_vertex, save_fq, no, niv, niw, budget
):
    """The fq model covers the traced peak of both channels' ladder and RPA builds and of their combination."""
    config.eliashberg.save_fq = save_fq
    gamma_d, u_loc, v_nonloc = _write_random_intermediates(no, niv, niw, nq=2)
    path = config.output.eliashberg_path
    for stem in ("vrg_q", "chi_phys_q", "vrg_middle_q"):
        np.save(f"{path}/{stem}_magn_rank_0.npy", np.load(f"{path}/{stem}_dens_rank_0.npy"))
    gamma_m = LocalFourPoint(gamma_d.mat, SpinChannel.MAGN, 1, 2, False, True)
    gammas = (None, None) if bare_vertex else (gamma_d, gamma_m)
    niv_pp = min(niw // 2, niv // 2)
    build = (
        pairing_vertex.create_pairing_vertex_streaming_fq if save_fq else pairing_vertex.create_pairing_vertex_slice_q_r
    )
    dist = _make_single_rank_distributor()
    tracemalloc.start()
    try:
        f_dens = build(u_loc, v_nonloc, gammas[0], niv_pp, dist, budget, SpinChannel.DENS)
        f_magn = build(u_loc, v_nonloc, gammas[1], niv_pp, dist, budget, SpinChannel.MAGN)
        es.combine_pairing_vertices(f_dens, f_magn)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    modeled = memory_estimator.estimate_peaks(
        n_bands=no,
        nk_tot=2,
        nk_irr=2,
        niw_core=niw,
        niv_core=niv,
        niv_full=niv,
        niv_cut=niv + niw,
        niv_dmft=niv + niw,
        niv_pp=niv_pp,
        n_ranks=1,
        with_eliashberg=True,
        save_fq=save_fq,
        chunk_budgets=memory_estimator.ChunkBudgets(fq=budget),
        bare_vertex=bare_vertex,
    )["fq"].off_distributed
    assert 0.7 * modeled < peak <= modeled


def test_pp_band_reads_the_negative_bosonic_half_by_hermiticity():
    """The w < 0 pp band is -conj(F^{|w|}_{2341}(v', -v)), the same-momentum Hermitian partner of the ladder vertex."""
    no, niv_pp, nq = 2, 2, 3
    n2 = 2 * niv_pp
    shape = (nq,) + (no,) * 4 + (n2, n2, n2)
    rng = np.random.default_rng(8)
    f = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    _, omega = pairing_vertex._pp_w0_band(niv_pp, n2 - 1)
    out = np.zeros((nq,) + (no,) * 4 + (n2, n2), dtype=np.complex128)
    pairing_vertex._write_pp_band(
        out, FourPoint(f.copy(), SpinChannel.DENS, (nq, 1, 1), 1, 2, False, True, True), niv_pp, omega, 0
    )
    f_1432, f_2341 = np.einsum("qadcbwxy->qabcdwxy", f), np.einsum("qbcdawxy->qabcdwxy", f)
    ref = np.empty_like(out)
    for i, j in np.ndindex(n2, n2):
        w = omega[i, j]
        ref[..., i, j] = -f_1432[..., w, i, n2 - 1 - j] if w >= 0 else -np.conj(f_2341[..., -w, j, n2 - 1 - i])
    assert np.allclose(out, ref, atol=1e-5)


def test_streaming_fq_file_has_gather_layout_and_matches_pp_band(setup):
    """The streamed f_irrq file carries the historical layout and the w' = 0 band map at a spot-checked entry."""
    no = 2
    config.sys.n_bands = no
    config.eliashberg.save_fq = True
    niv_pp = min(config.box.niw_core // 2, config.box.niv_core // 2)
    chi0_mat, gamma_mat, u_mat = _toy_arrays(no, np.random.default_rng(2))

    gamma_r, u_loc, v_nonloc, dist = _write_intermediates(chi0_mat, gamma_mat, u_mat, no)
    result_pp = pairing_vertex.create_pairing_vertex_streaming_fq(u_loc, v_nonloc, gamma_r, niv_pp, dist)
    streamed = np.load(f"{config.output.output_path}/f_irrq_dens.npy")

    assert streamed.shape == (N_Q,) + (no,) * 4 + (config.box.niw_core + 1, 2 * NIV, 2 * NIV)
    assert streamed.dtype == np.complex64
    # F_pp[v, v'] = -F_ph[w = v - v'; v1 = v, v2 = -v']_1432 at v = 1, v' = 0: w = 1 reads the stored positive half
    expected = -streamed[:, :, :, :, :, 1, NIV + 1, NIV - 1].transpose(0, 1, 4, 3, 2)
    assert np.allclose(result_pp.mat[..., niv_pp + 1, niv_pp], expected, atol=1e-6)


@pytest.mark.parametrize("save_fq", [False, True])
def test_dispatch_selects_slice_or_streaming_construction_by_save_fq(setup, monkeypatch, save_fq):
    """dispatch_full_vertex_calculation routes to the slice constructor, or to the streaming one under save_fq."""
    config.eliashberg.save_fq = save_fq
    loader = MagicMock(return_value=(MagicMock(spec=LocalFourPoint), None))
    monkeypatch.setattr(sde_kernels, "load_node_shared_local_vertex", loader)
    slice_mock = MagicMock(return_value="slice")
    streaming_mock = MagicMock(return_value="streamed")
    monkeypatch.setattr(pairing_vertex, "create_pairing_vertex_slice_q_r", slice_mock)
    monkeypatch.setattr(pairing_vertex, "create_pairing_vertex_streaming_fq", streaming_mock)

    result = pairing_vertex.dispatch_full_vertex_calculation(
        SpinChannel.DENS, MagicMock(), MagicMock(), 2, _make_single_rank_distributor()
    )

    assert result == ("streamed" if save_fq else "slice")
    assert streaming_mock.call_count == (1 if save_fq else 0)
    assert slice_mock.call_count == (0 if save_fq else 1)


def test_dispatch_loads_the_vertex_node_shared_and_frees_its_window(setup, monkeypatch):
    """dispatch_full_vertex_calculation loads the local vertex through the node-shared loader and frees the window."""
    config.eliashberg.save_fq = False
    win = MagicMock()
    loader = MagicMock(return_value=(MagicMock(spec=LocalFourPoint), win))
    free_mock = MagicMock()
    monkeypatch.setattr(sde_kernels, "load_node_shared_local_vertex", loader)
    monkeypatch.setattr(mu, "free_shared_window", free_mock)
    monkeypatch.setattr(pairing_vertex, "create_pairing_vertex_slice_q_r", MagicMock(return_value="slice"))
    node_comm = MagicMock()

    result = pairing_vertex.dispatch_full_vertex_calculation(
        SpinChannel.DENS, MagicMock(), MagicMock(), 2, _make_single_rank_distributor(), node_comm=node_comm
    )

    assert result == "slice"
    assert loader.call_args.args[0] is node_comm
    free_mock.assert_called_once_with(win, node_comm)


@pytest.mark.parametrize("no", [1, 2])
def test_rpa_vertex_chunk_is_the_ladder_vertex_chunk_at_the_bare_local_vertex(monkeypatch, no):
    """With Gamma_r = U_r and unit three-leg vertices the ladder vertex is U^q_r - U^q_r chi U^q_r on the whole box."""
    monkeypatch.setattr(n_point_base, "DTYPE", np.complex128)
    config.sys.beta = 7.3
    channel = SpinChannel.DENS
    rng = np.random.default_rng(13)
    chi0_mat, _, u_mat = _toy_arrays(no, rng)
    u_loc = LocalInteraction(u_mat)
    v_mat = rng.standard_normal((N_Q,) + (no,) * 4)
    v_nonloc = Interaction(0.5 * (v_mat + v_mat.transpose(0, 2, 1, 4, 3)), SpinChannel.NONE, (N_Q, 1, 1), True)
    u_r = u_loc.as_channel(channel) + v_nonloc.as_channel(channel)
    box = (no,) * 4 + (N_W, 2 * NIV, 2 * NIV)
    u_r_mat = u_loc.as_channel(channel).mat[..., None, None, None]
    gamma_r = LocalFourPoint(np.broadcast_to(u_r_mat, box).copy(), channel, 1, 2, False, True)
    gchi0_q_inv = FourPoint(chi0_mat, SpinChannel.NONE, (N_Q, 1, 1), 1, 1, False, True, True).invert()
    chi_mat = rng.standard_normal((N_Q,) + (no,) * 4 + (N_W,)) + 1j * rng.standard_normal((N_Q,) + (no,) * 4 + (N_W,))
    chi = FourPoint(chi_mat, channel, (N_Q, 1, 1), 1, 0, False, True, True)
    # the ladder of Gamma_r alone and its middle for the shell-free susceptibility of the auxiliary ladder and chi
    zero_sum = FourPoint(np.zeros_like(chi_mat), SpinChannel.NONE, (N_Q, 1, 1), 1, 0, False, True, True)
    aux = sde_kernels.create_auxiliary_chi_r_q_sum(gamma_r, gchi0_q_inv, u_loc).sum_over_all_vn(config.sys.beta)
    chi_shell = sde_kernels.create_generalized_chi_q_with_shell_correction(aux, zero_sum, zero_sum, u_loc, v_nonloc)
    ladder_sum = sde_kernels.create_auxiliary_chi_r_q_sum(gamma_r, gchi0_q_inv, u_loc, subtract_u=False)
    x_g = ladder_sum.sum_over_all_vn(config.sys.beta)
    middle = sde_kernels.create_ladder_vertex_middle(x_g, zero_sum, zero_sum, u_loc, v_nonloc, chi_shell, chi)
    vrg = sde_kernels.create_vrg_r_q(ladder_sum, gchi0_q_inv)
    ladder = pairing_vertex._build_ladder_vertex_chunk(gamma_r, gchi0_q_inv, vrg, middle, 0, N_W, None)

    out = pairing_vertex._build_rpa_vertex_chunk(chi, u_r, 0, N_W, NIV)

    assert np.allclose(out.mat, ladder.mat, atol=1e-9 * np.abs(ladder.mat).max())


def _rpa_solve_capturing_vertices(
    monkeypatch, u_loc: LocalInteraction, no: int, mode: str, nk: tuple = (N_Q, 1, 1)
) -> tuple[np.ndarray, np.ndarray]:
    """Runs solve in a bare-vertex mode on the rank files in place and returns the singlet and triplet vertex the
    solver gets."""
    setattr(config.misc, mode, True)
    config.sys.n_bands = no
    config.eliashberg.resolve_parity_sectors = False  # the vertices do not depend on the sectors, which read H(k)
    captured = {}
    monkeypatch.setattr(
        es,
        "_solve_sectors_in_memory",
        lambda sing, trip, *a: captured.update(sing=sing.mat.copy(), trip=trip.mat.copy()) or {},
    )
    v_nonloc = Interaction(np.zeros(nk + (no,) * 4), SpinChannel.NONE, nk)
    es.solve(None, None, u_loc, v_nonloc, conftest.create_comm_mock())
    return captured["sing"], captured["trip"]


@pytest.mark.parametrize("mode", ["do_flex", "do_rpa"])
def test_rpa_pairing_vertices_of_one_band_are_the_spin_fluctuation_vertices(setup, monkeypatch, mode):
    """One band: singlet -(U + 3/2 U^2 chi_m - 1/2 U^2 chi_d), triplet U + 1/2 U^2 (chi_d + chi_m) at w = v - v'."""
    u, rank_path = 1.7, config.output.eliashberg_path
    u_loc = LocalInteraction(np.full((1, 1, 1, 1), u))
    chi0_mat, _, _ = _toy_arrays(1, np.random.default_rng(6))
    gchi0_q = FourPoint(chi0_mat, SpinChannel.NONE, (N_Q, 1, 1), 1, 1, False, True, True)
    summed = gchi0_q.sum_over_all_vn(config.sys.beta).scale(1.0 / config.sys.beta)
    v_q = Interaction(np.zeros((N_Q, 1, 1, 1, 1)), SpinChannel.NONE, (N_Q, 1, 1), True)
    chi = {}
    for channel in (SpinChannel.DENS, SpinChannel.MAGN):
        chi_q_r = sde_kernels.create_rpa_susceptibility(summed, u_loc, v_q, channel)
        nonlocal_sde._finish_physical_susceptibility(chi_q_r, _make_single_rank_distributor(), save_eliashberg=True)
        chi[channel] = np.load(os.path.join(rank_path, f"chi_phys_q_{channel.value}_rank_0.npy")).reshape(N_Q, N_W)

    sing, trip = _rpa_solve_capturing_vertices(monkeypatch, u_loc, 1, mode)

    niv_pp = min(config.box.niw_core // 2, config.box.niv_core // 2)
    w = np.arange(-niv_pp, niv_pp)[:, None] - np.arange(-niv_pp, niv_pp)[None, :]
    chi_d, chi_m = (np.where(w >= 0, c[:, abs(w)], np.conj(c[:, abs(w)])) for c in chi.values())
    sing_expected = -(u + 1.5 * u**2 * chi_m - 0.5 * u**2 * chi_d)
    trip_expected = u + 0.5 * u**2 * (chi_d + chi_m)
    assert np.allclose(sing.reshape(sing_expected.shape), sing_expected, atol=1e-5 * np.abs(sing_expected).max())
    assert np.allclose(trip.reshape(trip_expected.shape), trip_expected, atol=1e-5 * np.abs(trip_expected).max())


@pytest.mark.parametrize("mode", ["do_flex", "do_rpa"])
@pytest.mark.parametrize("save_fq", [False, True])
def test_rpa_pairing_vertices_without_susceptibility_are_the_bare_interaction(setup, monkeypatch, save_fq, mode):
    """With chi = 0 the RPA singlet and triplet vertices are -U_{1234} and +U_{1234}: the bare U counted once."""
    no = 2
    config.eliashberg.save_fq = save_fq
    _, _, u_mat = _toy_arrays(no, np.random.default_rng(9))
    zero = FourPoint(np.zeros((N_Q,) + (no,) * 4 + (N_W,)), SpinChannel.NONE, (N_Q, 1, 1), 1, 0, False, True, True)
    for channel in ("dens", "magn"):
        zero.save(name=f"chi_phys_q_{channel}_rank_0", output_dir=config.output.eliashberg_path)

    sing, trip = _rpa_solve_capturing_vertices(monkeypatch, LocalInteraction(u_mat), no, mode)

    bare = np.broadcast_to(u_mat[None, ..., None, None], sing.shape)
    assert np.allclose(sing, -bare, atol=1e-6)
    assert np.allclose(trip, bare, atol=1e-6)


@pytest.mark.parametrize("no", [1, 2])
def test_rpa_local_pairing_term_is_the_ladder_one_at_the_bare_local_vertex(monkeypatch, no):
    """The +U_{1432} that solve adds in RPA mode is the ladder's local term Phi_loc - F_loc at the RPA local vertices:
    no pp-reducible diagrams, and the bare vertex (F_d = U_d, F_m = U_m at every frequency) as local full vertex."""
    u_mat = np.random.default_rng(4).standard_normal((no,) * 4)
    u_mat = 0.5 * (u_mat + u_mat.transpose(1, 0, 3, 2))
    u_mat = 0.5 * (u_mat + u_mat.transpose(2, 3, 0, 1))  # reality (2143) and pair exchange (3412) of physical tensors
    u_loc = LocalInteraction(u_mat)
    box = (no,) * 4 + (5, 8, 8)
    stored = {}
    for channel in (SpinChannel.DENS, SpinChannel.MAGN):
        mat = np.broadcast_to(u_loc.as_channel(channel).mat[..., None, None, None], box).copy()
        stored[channel] = LocalFourPoint(mat, channel, 1, 2, False, True)
    monkeypatch.setattr(
        LocalFourPoint, "load", staticmethod(lambda filename, channel=SpinChannel.NONE: stored[channel].copy())
    )

    ladder_term = -create_local_f_ud_transformed_w0(2).mat

    rpa_term = np.broadcast_to(u_loc.permute_orbitals("abcd->adcb").mat[..., None, None], ladder_term.shape)
    assert np.allclose(ladder_term, rpa_term, atol=1e-6)


def _graser_gap_kernel(g: np.ndarray, niv: int, niv_pp: int, sign: int, u_s: np.ndarray, u_c: np.ndarray) -> np.ndarray:
    """Graser's linearized gap equation in Matsubara form on a chain, Delta'_st(k, nu) = -T/N sum Gamma^{pq}_{st}(k, nu;
    k', nu') G_pa(k', nu') G_qb(-k', -nu') Delta_ab(k', nu') (s at k), with Gamma^{pq}_{st} = M^{tq}_{ps} at the
    transfer (k' - k, nu - nu') exchange-symmetrized with sign (eq. 29): M is the bracket of eq. 25, 3/2 U^s chi_1 U^s -
    1/2 U^c chi_0 U^c + (U^s + U^c)/2, for the singlet and -1/2 U^s chi_1 U^s - 1/2 U^c chi_0 U^c + (U^s + U^c)/2
    (Takimoto et al., Phys. Rev. B 69, 104504 (2004)) for the triplet. Under time reversal, M^T(q, w) = M(-q, w), this
    equals the bracket read as M^{ps}_{tq} at the four-momentum transfer (k - k', nu - nu'). Returned in DGAmore's gap
    layout (a at -k)."""
    nk, no, n2 = g.shape[0], g.shape[3], 2 * niv_pp
    s, c = u_s.reshape(no * no, no * no), u_c.reshape(no * no, no * no)
    eye = np.eye(no * no)

    def bracket(q: int, w: int) -> np.ndarray:
        x = graser_bubble(g, (q % nk, 0, 0), w, niv).reshape(no * no, no * no)
        chi_1, chi_0 = x @ np.linalg.inv(eye - s @ x), x @ np.linalg.inv(eye + c @ x)
        spin = 1.5 * s @ chi_1 @ s if sign == 1 else -0.5 * s @ chi_1 @ s
        return (spin - 0.5 * c @ chi_0 @ c + 0.5 * (s + c)).reshape((no,) * 4)

    ng = g.shape[-1] // 2
    g_pp = g[:, 0, 0, ..., ng - niv_pp : ng + niv_pp]
    nus, norm = np.arange(-niv_pp, niv_pp), -1.0 / (config.sys.beta * nk)
    kernel = np.zeros((nk, no, no, n2, nk, no, no, n2), complex)
    for ik, jk, iv, jv in np.ndindex(nk, nk, n2, n2):
        direct = np.einsum("tqps->pqst", bracket(jk - ik, nus[iv] - nus[jv]))
        crossed = np.einsum("tpqs->pqst", bracket(-jk - ik, nus[iv] + nus[jv] + 1))
        gamma = 0.5 * (direct + sign * crossed)
        g_k, g_minus_k = g_pp[jk, ..., jv], g_pp[-jk % nk, ..., n2 - 1 - jv]
        kernel[ik, :, :, iv, jk, :, :, jv] = norm * np.einsum("pqst,pa,qb->stab", gamma, g_k, g_minus_k)
    perm = np.arange(nk * no * no * n2).reshape(nk, no, no, n2).transpose(0, 2, 1, 3).reshape(-1)
    return kernel.reshape(perm.size, perm.size)[np.ix_(perm, perm)]


@pytest.mark.parametrize("hk_builder", [chain_without_inversion_hk, real_chain_hk])
@pytest.mark.parametrize("channel", [SpinChannel.SING, SpinChannel.TRIP])
def test_rpa_pairing_vertices_of_kanamori_orbitals_give_the_graser_gap_equation(
    setup, monkeypatch, channel, hk_builder
):
    """On the Pauli-allowed gaps the solver's pairing-kernel matvec with the RPA vertex of a two-orbital chain is
    Graser's gap kernel (NJP 11, 025016, eq. 25), for a complex H(k) without inversion and for a real H(k) = H(-k) with
    inter-orbital hopping. The solver applies the exchange E after the vertex, (1 + E) D, Graser before it (eq. 29): the
    two agree on the allowed gaps P = (1 + E) / 2 and differ elsewhere by box truncation."""
    monkeypatch.setattr(n_point_base, "DTYPE", np.complex128)
    nk, no, niv, mu = 4, 2, 8, 0.15
    sign = 1 if channel == SpinChannel.SING else -1
    config.lattice.nk, config.lattice.k_grid = (nk, 1, 1), bz.KGrid((nk, 1, 1), symmetries=[])
    beta, niw = config.sys.beta, config.box.niw_core
    g = chain_without_inversion_green(nk, beta, mu, niv + niw, hk_builder)
    giwk = GreensFunction(g.copy(), calc_filling=False, nk=(nk, 1, 1), beta=beta)
    q_list = config.lattice.k_grid.get_irrq_list()
    bubble = BubbleGenerator.create_generalized_chi0_q_loop(giwk, niw, niv, q_list, config.lattice.k_grid, beta)
    summed = bubble.sum_over_all_vn(beta).scale(1.0 / beta)
    u_loc = LocalInteraction(general_su2_u(no, 2.0, 1.3, 0.35, 0.25))
    v_q = Interaction(np.zeros((nk,) + (no,) * 4), SpinChannel.NONE, (nk, 1, 1), True)
    for r in (SpinChannel.DENS, SpinChannel.MAGN):
        chi = sde_kernels.create_rpa_susceptibility(summed, u_loc, v_q, r)
        nonlocal_sde._finish_physical_susceptibility(chi, _make_single_rank_distributor(), save_eliashberg=True)
    sing, trip = _rpa_solve_capturing_vertices(monkeypatch, u_loc, no, "do_rpa", nk=(nk, 1, 1))
    niv_pp = min(niw // 2, config.box.niv_core // 2)
    n2 = 2 * niv_pp
    chi0_pp = BubbleGenerator.create_generalized_chi0_q_pp_w0(giwk, niv_pp, config.lattice.k_grid).mat

    gamma = (sing if sign == 1 else trip).reshape((nk,) + (no,) * 4 + (n2, n2))

    kernel = _densify_pairing_kernel(monkeypatch, gamma, chi0_pp, (nk, 1, 1), channel, beta=beta)
    graser = _graser_gap_kernel(g, niv, niv_pp, sign, *graser_spin_charge_u(no, 2.0, 1.3, 0.35, 0.25))
    idx = np.arange(len(kernel)).reshape(nk, no, no, n2)
    allowed = 0.5 * np.eye(len(kernel))
    allowed[idx.reshape(-1), idx[-np.arange(nk) % nk].swapaxes(1, 2)[..., ::-1].reshape(-1)] += 0.5 * sign
    expected = allowed @ graser @ allowed
    assert np.allclose(allowed @ kernel @ allowed, expected, atol=1e-10 * np.abs(expected).max())


def _random_pairing_vertex_and_bubble(nq, o, niv_pp, seed):
    """Builds a random compressed pairing vertex and diagonal pp bubble on a symmetry-free grid."""
    rng = np.random.default_rng(seed)
    nq_tot, n2 = int(np.prod(nq)), 2 * niv_pp
    gamma_mat = (rng.standard_normal((nq_tot, o, o, o, o, n2, n2)) * 0.1 + 0.1j).astype(np.complex64)
    chi0_mat = (rng.standard_normal((nq_tot, o, o, o, o, n2)) + 2.0 + 0.5j).astype(np.complex64)
    gamma = FourPoint(gamma_mat, SpinChannel.SING, nq, 0, 2, False, True, True, FrequencyNotation.PP)
    chi0 = FourPoint(chi0_mat, SpinChannel.NONE, nq, 0, 1, False, True, True, FrequencyNotation.PP)
    return gamma, chi0


def _grid_test_config(nq, niv_pp):
    config.lattice.nk = nq
    config.lattice.k_grid = bz.KGrid(nq, symmetries=[])
    config.sys.beta = 10.0
    config.eliashberg.n_eig = 2
    config.eliashberg.epsilon = 1e-10
    config.eliashberg.symmetry = "random"
    config.eliashberg.resolve_parity_sectors = True
    config.eliashberg.symmetrize_degenerate_gaps = False
    config.logger = MagicMock()


def test_streaming_fq_multi_rank_writes_disjoint_slabs_matching_single_rank(setup, monkeypatch):
    """Two fake-MPI ranks stream their q-shares into one memmap that equals the single-rank file exactly."""
    from copy import deepcopy

    from dgamore.mpi_utils import MpiDistributor

    monkeypatch.setattr(es, "MPI", conftest.FAKE_MPI)

    monkeypatch.setattr(pairing_vertex, "MPI", conftest.FAKE_MPI)
    no = 2
    config.sys.n_bands = no
    config.eliashberg.save_fq = True
    niv_pp = min(config.box.niw_core // 2, config.box.niv_core // 2)
    chi0_mat, gamma_mat, u_mat = _toy_arrays(no, np.random.default_rng(7))

    gamma_r, u_loc, v_nonloc, dist = _write_intermediates(chi0_mat, gamma_mat, u_mat, no)
    reference_pp = pairing_vertex.create_pairing_vertex_streaming_fq(u_loc, v_nonloc, deepcopy(gamma_r), niv_pp, dist)
    reference_file = np.load(f"{config.output.output_path}/f_irrq_dens.npy").copy()

    # split the regenerated single-rank intermediates into per-rank q-shares (the q axis leads in every file)
    gamma_r, u_loc, v_nonloc, _ = _write_intermediates(chi0_mat, gamma_mat, u_mat, no)
    for name in ("gchi0_q_inv", "vrg_q_dens", "vrg_middle_q_dens"):
        whole = np.load(f"{config.output.output_path}/{name}_rank_0.npy")
        np.save(f"{config.output.output_path}/{name}_rank_1.npy", whole[1:])
        np.save(f"{config.output.output_path}/{name}_rank_0.npy", whole[:1])

    results = [None, None]

    def worker(comm, rank):
        mpi_dist = MpiDistributor.create_distributor(ntasks=N_Q, comm=comm)
        local_v = Interaction(v_nonloc.mat[rank : rank + 1].copy(), SpinChannel.NONE, (1, 1, 1), True)
        results[rank] = pairing_vertex.create_pairing_vertex_streaming_fq(
            u_loc, local_v, deepcopy(gamma_r), niv_pp, mpi_dist
        )

    conftest.run_parallel(2, worker)
    streamed_file = np.load(f"{config.output.output_path}/f_irrq_dens.npy")

    assert np.allclose(streamed_file, reference_file, atol=1e-6 * np.max(np.abs(reference_file)))
    for rank in (0, 1):
        assert np.allclose(results[rank].mat, reference_pp.mat[rank : rank + 1], atol=1e-5)


def test_pairing_vertex_gather_scatter_round_trip_preserves_rank_shares(setup, monkeypatch):
    """The save_pairing_vertex gather assembles the constructor outputs in irreducible-q order and scatter restores them."""
    from copy import deepcopy

    from dgamore.mpi_utils import MpiDistributor

    monkeypatch.setattr(es, "MPI", conftest.FAKE_MPI)

    monkeypatch.setattr(pairing_vertex, "MPI", conftest.FAKE_MPI)
    monkeypatch.setattr(mu, "MPI", conftest.FAKE_MPI)
    no = 2
    config.sys.n_bands = no
    niv_pp = min(config.box.niw_core // 2, config.box.niv_core // 2)
    chi0_mat, gamma_mat, u_mat = _toy_arrays(no, np.random.default_rng(11))

    gamma_r, u_loc, v_nonloc, dist = _write_intermediates(chi0_mat, gamma_mat, u_mat, no)
    reference = pairing_vertex.create_pairing_vertex_slice_q_r(u_loc, v_nonloc, deepcopy(gamma_r), niv_pp, dist)

    gamma_r, u_loc, v_nonloc, _ = _write_intermediates(chi0_mat, gamma_mat, u_mat, no)
    for name in ("gchi0_q_inv", "vrg_q_dens", "vrg_middle_q_dens"):
        whole = np.load(f"{config.output.output_path}/{name}_rank_0.npy")
        np.save(f"{config.output.output_path}/{name}_rank_1.npy", whole[1:])
        np.save(f"{config.output.output_path}/{name}_rank_0.npy", whole[:1])

    def worker(comm, rank):
        mpi_dist = MpiDistributor.create_distributor(ntasks=N_Q, comm=comm)
        local_v = Interaction(v_nonloc.mat[rank : rank + 1].copy(), SpinChannel.NONE, (1, 1, 1), True)
        vertex = pairing_vertex.create_pairing_vertex_slice_q_r(u_loc, local_v, deepcopy(gamma_r), niv_pp, mpi_dist)
        own = vertex.mat.copy()
        gathered = mpi_dist.gather(vertex.mat)
        if comm.rank == 0:
            assert np.allclose(gathered, reference.mat, atol=1e-6)
        restored = mpi_dist.scatter(gathered)
        assert np.array_equal(restored, own)

    conftest.run_parallel(2, worker)


def _frequency_gap(parity: int, n_bands: int = 1) -> GapFunction:
    """A gap of definite frequency parity on a 2x2 grid with the given number of orbitals."""
    mat = np.random.default_rng(3).standard_normal((2, 2, 1, n_bands, n_bands, 4)).astype(complex)
    return GapFunction(0.5 * (mat + parity * np.flip(mat, axis=-1)), SpinChannel.SING, (2, 2, 1))


def test_even_sectors_degenerate_flags_equal_leading_even_eigenvalues():
    """Equal leading singlet-even and triplet-even eigenvalues are flagged, distinct or unprojected sectors are not."""

    def results(singlet: float, triplet: float) -> dict:
        """Solver output of one band with the two even sectors and one odd sector."""
        return {
            (SpinChannel.SING, "even"): (np.array([singlet, 0.1]), [_frequency_gap(1), _frequency_gap(1)]),
            (SpinChannel.SING, "odd"): (np.array([1.12]), [_frequency_gap(-1)]),
            (SpinChannel.TRIP, "even"): (np.array([triplet]), [_frequency_gap(1)]),
        }

    assert es.even_sectors_degenerate(results(0.617, 0.6170001))
    assert es.even_sectors_degenerate(results(0.436512, 0.435412))
    assert not es.even_sectors_degenerate(results(0.21, 0.011))
    unprojected = {
        (SpinChannel.SING, "none"): (np.array([0.5]), [_frequency_gap(1)]),
        (SpinChannel.TRIP, "none"): (np.array([0.5]), [_frequency_gap(1)]),
    }
    assert not es.even_sectors_degenerate(unprojected)


def test_even_sectors_degenerate_finds_the_even_frequency_triplet_in_either_sector():
    """Hybridized orbitals may put the even-frequency triplet in the odd sector; an odd-frequency gap never counts."""
    results = {
        (SpinChannel.SING, "even"): (np.array([0.5]), [_frequency_gap(1, 2)]),
        (SpinChannel.TRIP, "even"): (np.array([0.2]), [_frequency_gap(1, 2)]),
        (SpinChannel.TRIP, "odd"): (np.array([0.5000001]), [_frequency_gap(1, 2)]),
    }
    assert es.even_sectors_degenerate(results)
    results[(SpinChannel.TRIP, "odd")] = (np.array([0.5000001]), [_frequency_gap(-1, 2)])
    assert not es.even_sectors_degenerate(results)


def _set_hybridized_mirror_lattice(monkeypatch) -> None:
    """Configures the p_x/p_y pair as the correlated orbitals beside a third orbital that keeps both mirrors."""
    nk = (4, 4, 1)
    kx = 2 * np.pi * np.arange(nk[0]) / nk[0]
    wide = np.zeros((*nk, 3, 3), dtype=complex)
    wide[..., :2, :2] = conftest.p_orbital_hk(nk, equal_orbitals=False)
    wide[..., 2, 2] = 3.0
    wide[..., 0, 2] = wide[..., 2, 0] = 0.4 * np.sin(kx)[:, None, None]
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda k_grid=None: wide)
    config.sys.correlated_orbitals = np.array([0, 1])


def test_gap_orbital_mirrors_of_a_hybridized_dispersion_act_on_the_correlated_orbitals(monkeypatch):
    """With uncorrelated orbitals the gap mirrors are solved on the correlated block, sized like the gap."""
    _set_hybridized_mirror_lattice(monkeypatch)
    mirrors = es._gap_orbital_mirrors(2)
    assert mirrors and all(np.shape(u) == (2, 2) for u in mirrors.values())
    assert config.logger.warning.call_count == 0


def test_gap_orbital_mirrors_warn_about_a_mirror_the_correlated_check_drops(monkeypatch):
    """A proxy mirror that fails the exact check of the correlated block is dropped with a warning."""
    _set_hybridized_mirror_lattice(monkeypatch)
    monkeypatch.setattr(symmetry_reduction, "_maps_correlated_moments", lambda *args: False)
    mirrors = es._gap_orbital_mirrors(2)
    assert mirrors and all(u is None for u in mirrors.values())
    assert config.logger.warning.call_count == 1


def test_gap_orbital_mirrors_warn_when_the_correlated_probe_fails(monkeypatch):
    """With uncorrelated orbitals a failing mirror probe is logged as a warning, not at debug level."""
    _set_hybridized_mirror_lattice(monkeypatch)
    monkeypatch.setattr(es, "find_coordinate_mirror_orbital_unitaries", MagicMock(side_effect=ValueError("probe")))
    assert es._gap_orbital_mirrors(2) == {}
    assert config.logger.warning.call_count == 1 and config.logger.debug.call_count == 0


def test_delete_rank_files_deletes_every_rank_file_and_keeps_the_folder_and_other_files(monkeypatch, tmp_path):
    """Every rank file is deleted in place: the folder keeps its name, its other files and gains the abort marker."""
    monkeypatch.setattr(os, "remove", os.unlink)
    folder = tmp_path / "Eliashberg"
    folder.mkdir()
    config.output.eliashberg_path = str(folder)
    for name in ["gchi0_q_inv_rank_0.npy", "vrg_middle_q_magn_rank_11.npy", "chi_phys_q_dens_rank_2.npy"]:
        (folder / name).touch()
    (folder / "f_ud_loc_pp_w0.npy").touch()
    es.delete_rank_files()
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == [
        "Eliashberg",
        f"Eliashberg/{output_files.ABORT_MARKER}",
        "Eliashberg/f_ud_loc_pp_w0.npy",
    ]


def test_save_rank_file_writes_into_the_eliashberg_folder(tmp_path):
    """Without the abort marker a rank file is saved as <name>.npy in the Eliashberg folder."""
    config.output.eliashberg_path = str(tmp_path)
    obj = MagicMock()
    nonlocal_sde.save_rank_file(obj, "vrg_q_dens_rank_3")
    obj.save.assert_called_once_with(name="vrg_q_dens_rank_3", output_dir=str(tmp_path), niv_cut=None)


def test_save_rank_file_writes_nothing_after_the_cleanup_began(monkeypatch, tmp_path):
    """A rank still running after a failed rank's cleanup adds no rank file."""
    monkeypatch.setattr(os, "remove", os.unlink)
    config.output.eliashberg_path = str(tmp_path)
    es.delete_rank_files()
    obj = MagicMock()
    nonlocal_sde.save_rank_file(obj, "vrg_q_dens_rank_3")
    assert obj.save.call_count == 0


def test_save_rank_file_deletes_a_file_whose_save_overlapped_the_cleanup(monkeypatch, tmp_path):
    """A rank file whose save straddles the start of the cleanup is deleted again by its own rank."""
    monkeypatch.setattr(os, "remove", os.unlink)
    config.output.eliashberg_path = str(tmp_path)

    def save_while_cleanup_starts(name, output_dir, niv_cut):
        (tmp_path / f"{name}.npy").touch()
        (tmp_path / output_files.ABORT_MARKER).touch()

    nonlocal_sde.save_rank_file(MagicMock(save=save_while_cleanup_starts), "gchi0_q_inv_rank_5")
    assert [p.name for p in tmp_path.iterdir()] == [output_files.ABORT_MARKER]


def _watched_folder(monkeypatch, tmp_path):
    """Returns an Eliashberg folder holding two rank files and one result, with the watchdog's second pass immediate."""
    monkeypatch.setattr(es, "WATCHDOG_SECOND_PASS_SECONDS", 0)
    monkeypatch.setattr(es, "_watchdog", None)
    config.output.eliashberg_path = str(tmp_path)
    for name in ["vrg_q_dens_rank_0.npy", "gchi0_q_inv_rank_7.npy", "f_ud_loc_pp_w0.npy"]:
        (tmp_path / name).touch()
    return tmp_path


def test_rank_file_watchdog_deletes_the_rank_files_when_its_process_ends_unannounced(monkeypatch, tmp_path):
    """A process killed without stopping its watchdog (closed pipe, as after SIGKILL) gets its rank files deleted."""
    folder = _watched_folder(monkeypatch, tmp_path)
    watchdog = es.start_rank_file_watchdog()
    watchdog.stdin.close()
    assert watchdog.wait(timeout=10) == 0
    assert sorted(p.name for p in folder.iterdir()) == [output_files.ABORT_MARKER, "f_ud_loc_pp_w0.npy"]


def test_rank_file_watchdog_stopped_at_a_normal_end_deletes_nothing(monkeypatch, tmp_path):
    """A watchdog stopped at the end of a normal run exits and leaves the folder as it is."""
    folder = _watched_folder(monkeypatch, tmp_path)
    es.start_rank_file_watchdog()
    es.stop_rank_file_watchdog()
    assert sorted(p.name for p in folder.iterdir()) == [
        "f_ud_loc_pp_w0.npy",
        "gchi0_q_inv_rank_7.npy",
        "vrg_q_dens_rank_0.npy",
    ]


def test_rank_file_watchdog_ignores_the_termination_signal_of_the_job(monkeypatch, tmp_path):
    """The SIGTERM a scheduler sends to the whole job before killing it does not stop the watchdog's cleanup."""
    folder = _watched_folder(monkeypatch, tmp_path)
    watchdog = es.start_rank_file_watchdog()
    time.sleep(0.2)
    watchdog.terminate()
    watchdog.stdin.close()
    assert watchdog.wait(timeout=10) == 0
    assert sorted(p.name for p in folder.iterdir()) == [output_files.ABORT_MARKER, "f_ud_loc_pp_w0.npy"]


def test_delete_rank_files_removes_nothing_without_an_eliashberg_folder(monkeypatch, tmp_path):
    """A run that fails before its Eliashberg folder exists removes and creates nothing."""
    remove = MagicMock()
    monkeypatch.setattr(os, "remove", remove)
    config.output.eliashberg_path = str(tmp_path / "Eliashberg")
    es.delete_rank_files()
    assert remove.call_count == 0 and list(tmp_path.iterdir()) == []
