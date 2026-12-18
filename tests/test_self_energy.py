# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems

import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock

import mini_pole
import numpy as np
import pytest
from scipy.integrate import IntegrationWarning

from dgamore import brillouin_zone as bz
from dgamore import config
from dgamore import mpi_utils
from dgamore.matsubara_frequencies import MFHelper
from dgamore.self_energy import SelfEnergy
from dgamore.config import sys
from tests.conftest import FAKE_MPI
from tests.conftest import patch_mini_pole_with_exact_single_pole_fit
from tests.conftest import run_parallel
from tests.conftest import traced_peak

sys.beta = 1.0
nk = (4, 4, 1)
niv = 5
mat_decompressed = np.random.rand(*nk, 2, 2, 2 * niv)
mat_compressed = np.random.rand(16, 2, 2, 2 * niv)


def _se(mat, **kwargs):
    """Constructs a SelfEnergy with beta passed explicitly (the class no longer reads config.sys.beta), tests DRY."""
    kwargs.setdefault("beta", sys.beta)
    return SelfEnergy(mat, **kwargs)


def test_initializes_correctly_with_estimated_niv_core():
    """Constructing with estimate_niv_core=True sets a core size of at least the minimum."""
    self_energy = _se(mat_decompressed, estimate_niv_core=True)
    assert self_energy._niv_core >= self_energy._niv_core_min


@pytest.mark.parametrize("has_compressed_q_dimension", [True, False])
def test_n_bands_returns_correct_value(has_compressed_q_dimension):
    """n_bands is read correctly for compressed and decompressed layouts."""
    mat = mat_decompressed if not has_compressed_q_dimension else mat_compressed
    self_energy = _se(mat, nk=nk, has_compressed_q_dimension=has_compressed_q_dimension)
    assert self_energy.n_bands == 2


@pytest.mark.parametrize("has_compressed_q_dimension", [True, False])
def test_fit_smom_returns_correct_shape(has_compressed_q_dimension):
    """fit_smom returns smom0 and smom1 with orbital-matrix shape."""
    mat = mat_compressed if has_compressed_q_dimension else mat_decompressed
    self_energy = _se(mat, nk=nk, has_compressed_q_dimension=has_compressed_q_dimension)
    smom0, smom1 = self_energy.fit_smom()
    assert smom0.shape == (2, 2)
    assert smom1.shape == (2, 2)


@pytest.mark.parametrize(
    "has_compressed_q_dimension,custom_niv",
    [(True, 100), (True, 200), (True, 300), (False, 100), (False, 200), (False, 300)],
)
def test_fits_smom_algorithm_correctly_with_dummy_data(has_compressed_q_dimension, custom_niv):
    """fit_smom recovers the moments from analytic 1/iv tail data."""
    mat = (
        np.random.rand(*nk, 2, 2, 2 * custom_niv) + 1j * np.random.rand(*nk, 2, 2, 2 * custom_niv)
        if not has_compressed_q_dimension
        else np.random.rand(int(np.prod(nk)), 2, 2, 2 * custom_niv)
        + 1j * np.random.rand(int(np.prod(nk)), 2, 2, 2 * custom_niv)
    )
    self_energy = _se(mat, nk=nk, has_compressed_q_dimension=has_compressed_q_dimension, full_niv_range=True)
    dummy_smom0 = np.random.rand(2, 2)
    dummy_smom1 = np.random.rand(2, 2)
    dummy_smom0, dummy_smom1 = dummy_smom0 + dummy_smom0.T, dummy_smom1 + dummy_smom1.T  # moments are Hermitian
    vn = 1j * MFHelper.vn(custom_niv, sys.beta)
    dummy_data = (
        (dummy_smom0[..., None] - 1.0 / vn * dummy_smom1[..., None])[None, None, None, ...]
        * np.ones(nk)[..., None, None, None]
        if not has_compressed_q_dimension
        else (dummy_smom0[..., None] - 1.0 / vn * dummy_smom1[..., None])[None, ...]
        * np.ones((int(np.prod(nk)),))[..., None, None, None]
    )
    self_energy.mat = dummy_data  # Assign dummy data to the matrix
    smom0, smom1 = self_energy.fit_smom()
    assert np.allclose(smom0, dummy_smom0, atol=1e-2)
    assert np.allclose(smom1, dummy_smom1, atol=1e-2)


def test_fits_smom_correctly_with_edge_case_data():
    """fit_smom returns zero moments for a zero self-energy."""
    self_energy = _se(np.zeros_like(mat_decompressed), nk=nk, has_compressed_q_dimension=False)
    smom0, smom1 = self_energy.fit_smom()
    assert np.allclose(smom0, 0)
    assert np.allclose(smom1, 0)


@pytest.mark.parametrize(
    "custom_niv,n_min",
    [
        (10, None),
        (30, None),
        (50, None),
        (10, 0),
        (30, 0),
        (50, 0),
        (10, 10),
        (30, 10),
        (50, 10),
        (10, 20),
        (30, 20),
        (50, 20),
        (10, 50),
        (30, 50),
        (50, 50),
    ],
)
def test_returns_correct_asymptotic_self_energy(custom_niv, n_min):
    """_get_asympt builds the analytic 1/iv tail for various niv and n_min."""
    self_energy = _se(mat_decompressed + 1j * mat_decompressed, nk=nk, has_compressed_q_dimension=False)

    smom0, smom1 = self_energy.fit_smom()
    vn = 1j * MFHelper.vn(niv, sys.beta, shift=n_min if n_min is not None else niv)
    asympt_expected = (smom0[..., None] - 1.0 / vn * smom1[..., None])[None, None, None, ...] * np.ones(nk)[
        ..., None, None, None
    ]

    asympt = self_energy._get_asympt(niv=niv, n_min=n_min)
    assert np.allclose(asympt.mat, asympt_expected, atol=1e-2)


def test_asympt_returns_self_energy_unchanged_when_core_equals_niv():
    """create_with_asympt_up_to_core is a no-op when the core spans the whole box."""
    self_energy = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    self_energy._niv_core = self_energy.niv
    result = self_energy.create_with_asympt_up_to_core()
    assert np.allclose(result.mat, self_energy.mat)


def test_asympt_returns_self_energy_unchanged_when_asympt_niv_is_zero():
    """create_with_asympt_up_to_core leaves the data unchanged when the tail is zero."""
    self_energy = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    self_energy._get_asympt = lambda niv, n_min: _se(np.zeros_like(self_energy.mat), nk=nk)
    result = self_energy.create_with_asympt_up_to_core()
    assert np.allclose(result.mat, self_energy.mat)


def test_concatenates_core_and_asymptotic_tail_correctly():
    """create_with_asympt_up_to_core stitches the core between the asymptotic tails."""
    self_energy = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    self_energy._niv_core = 3
    asympt = self_energy._get_asympt(niv=self_energy.niv, n_min=0)
    result = self_energy.create_with_asympt_up_to_core()
    expected = np.concatenate(
        (
            asympt.mat[..., : asympt.niv - result.niv],
            self_energy.cut_niv(self_energy._niv_core).mat,
            asympt.mat[..., asympt.niv + result.niv :],
        ),
        axis=-1,
    )
    assert np.allclose(result.mat, expected)


def test_handles_tail_edge_case_with_zero_core_niv():
    """create_with_asympt_up_to_core preserves the box size for a zero-size core."""
    self_energy = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    self_energy._niv_core = 0
    result = self_energy.create_with_asympt_up_to_core()
    assert result.mat.shape[-1] == self_energy.mat.shape[-1]


def test_appends_asymptotic_tail_correctly_when_niv_is_greater_than_current():
    """append_asympt extends the box with the analytic tail on both sides."""
    self_energy = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    asympt = self_energy._get_asympt(niv=10, n_min=0)
    result = self_energy.append_asympt(niv=10)
    expected = np.concatenate(
        (
            asympt.mat[..., : asympt.niv - self_energy.niv],
            self_energy.mat,
            asympt.mat[..., asympt.niv + self_energy.niv :],
        ),
        axis=-1,
    )
    assert np.allclose(result.mat, expected)


def test_append_returns_self_energy_unchanged_when_niv_is_less_than_or_equal_to_current():
    """append_asympt is a no-op when the target niv does not exceed the current one."""
    self_energy = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    result = self_energy.append_asympt(niv=self_energy.niv)
    assert np.allclose(result.mat, self_energy.mat)


def test_appends_asymptotic_tail_correctly_with_large_niv():
    """append_asympt extends the box correctly for a large target niv."""
    self_energy = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    asympt = self_energy._get_asympt(niv=100, n_min=0)
    result = self_energy.append_asympt(niv=100)
    expected = np.concatenate(
        (
            asympt.mat[..., : asympt.niv - self_energy.niv],
            self_energy.mat,
            asympt.mat[..., asympt.niv + self_energy.niv :],
        ),
        axis=-1,
    )
    assert np.allclose(result.mat, expected)


def test_adds_two_self_energy_objects_correctly():
    """Adding two SelfEnergy objects adds their matrices."""
    self_energy1 = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    self_energy2 = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    result = self_energy1 + self_energy2
    assert np.allclose(result.mat, self_energy1.mat + self_energy2.mat)


def test_adds_self_energy_and_numpy_array_correctly():
    """Adding a numpy array to a SelfEnergy adds elementwise."""
    self_energy = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    array = np.random.rand(*mat_decompressed.shape)
    result = self_energy + array
    assert np.allclose(result.mat, self_energy.mat + array)


def test_subtracts_two_self_energy_objects_correctly():
    """Subtracting two SelfEnergy objects subtracts their matrices."""
    self_energy1 = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    self_energy2 = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    result = self_energy1 - self_energy2
    assert np.allclose(result.mat, self_energy1.mat - self_energy2.mat)


def test_subtracts_self_energy_and_numpy_array_correctly():
    """Subtracting a numpy array from a SelfEnergy subtracts elementwise."""
    self_energy = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    array = np.random.rand(*mat_decompressed.shape)
    result = self_energy - array
    assert np.allclose(result.mat, self_energy.mat - array)


@pytest.mark.parametrize("operand", ["complex64 array", "complex128 array", "self-energy of the other layout"])
def test_in_place_add_returns_self_holding_the_bits_of_the_out_of_place_sum(operand):
    """add(copy=False) sums into the complex64 array of self and returns self, with the bits of the copy branch."""
    rng = np.random.default_rng(3)
    shape = mat_compressed.shape
    start = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    self_energy = _se(start, nk=nk, has_compressed_q_dimension=True)
    other = {
        "complex64 array": (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64),
        "complex128 array": rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        "self-energy of the other layout": _se(
            rng.standard_normal((*nk, 2, 2, 2 * niv)) + 1j, nk=nk, has_compressed_q_dimension=False
        ),
    }[operand]
    expected = self_energy + other
    result = self_energy.add(other, copy=False)
    assert result is self_energy and result.mat is start and start.dtype == np.complex64
    assert np.array_equal(start, expected.mat)


def test_reducing_to_the_irreducible_list_and_unfolding_returns_the_symmetric_self_energy():
    """On a grid whose irreducible list is not in ascending flat order, reduce and unfold recover the self-energy."""
    grid = bz.KGrid((6, 6, 1), [bz.KnownSymmetries.X_INV, bz.KnownSymmetries.X_Y_SYM, bz.KnownSymmetries.Y_INV])
    kx, ky = np.meshgrid(2 * np.pi * np.arange(6) / 6, 2 * np.pi * np.arange(6) / 6, indexing="ij")
    symmetric = (np.cos(kx) + np.cos(ky) + 0.3 * np.cos(kx) * np.cos(ky))[..., None, None, None, None]
    sigma = SelfEnergy(np.broadcast_to(symmetric, (6, 6, 1, 1, 1, 4)).astype(np.complex64), (6, 6, 1), beta=10.0)
    assert np.any(np.diff(grid.irrk_ind) < 0)
    unfolded = sigma.reduce_q(grid.get_irrq_list()).map_to_full_bz(grid).decompress_q_dimension()
    assert np.array_equal(unfolded.mat, sigma.mat)


def test_interpolate_on_a_subset_of_momenta_gives_exactly_the_rows_of_the_full_interpolation():
    """Every momentum is re-gridded on its own, so interpolating a subset of rows reproduces those rows bit for bit."""
    rng = np.random.default_rng(21)
    mat = (rng.standard_normal((9, 2, 2, 16)) + 1j * rng.standard_normal((9, 2, 2, 16))).astype(np.complex64)
    full = SelfEnergy(mat, (3, 3, 1), has_compressed_q_dimension=True, calc_smom=False, beta=8.0)
    rows = np.array([1, 4, 8])
    subset = SelfEnergy(mat[rows], (3, 3, 1), has_compressed_q_dimension=True, calc_smom=False, beta=8.0)
    assert np.array_equal(subset.interpolate(11.0, 12).mat, full.interpolate(11.0, 12).mat[rows])


@pytest.mark.parametrize("size", [1, 2, 3, 7])
def test_interpolate_with_a_distributor_gathers_the_shares_into_the_interpolation_of_all_rows(size, monkeypatch):
    """Every rank re-grids its share of the momenta, and rank 0 holds the object the interpolation of all rows gives."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    rng = np.random.default_rng(5)
    rows, beta = rng.standard_normal((5, 2, 2, 24)) + 1j * rng.standard_normal((5, 2, 2, 24)), 10.0
    expected = SelfEnergy(rows, (3, 3, 1), True, True, beta=beta).interpolate(25.0, 30)

    def fn(comm, rank):
        dist = mpi_utils.MpiDistributor(5, comm)
        share = SelfEnergy(rows[dist.my_slice], (3, 3, 1), True, True, calc_smom=False, beta=beta)
        return share.interpolate(25.0, 30, dist=dist)

    result, *others = run_parallel(size, fn)[1]
    assert others == [None] * (size - 1)
    assert result.mat.dtype == expected.mat.dtype and np.array_equal(result.mat, expected.mat)
    assert np.array_equal(result.smom, expected.smom) and result._niv_core == expected._niv_core
    assert (result.nq, result.has_compressed_q_dimension, result._beta) == ((3, 3, 1), True, 25.0)


def test_interpolate_returns_same_values_when_beta_and_grid_are_unchanged():
    """interpolate returns the same values when beta and grid are unchanged."""
    beta = 1.0
    self_energy = _build_linear_self_energy(niv_value=4, beta_value=beta, has_compressed_q_dimension=False)

    result = self_energy.interpolate(beta_target=beta, niv_target=self_energy.niv)

    assert result.mat.shape == self_energy.mat.shape
    assert np.allclose(result.mat, self_energy.mat, atol=1e-6)


def test_interpolate_reproduces_linear_frequency_dependence_on_a_new_grid():
    """interpolate reproduces a linear frequency dependence on a new beta/grid."""
    beta_source = 2.0
    beta_target = 0.5
    source_niv = 3
    target_niv = 5

    self_energy = _build_linear_self_energy(source_niv, beta_source, False)
    result = self_energy.interpolate(
        beta_target=beta_target,
        niv_target=target_niv,
        niv_linear=10,
    )

    target_vn = MFHelper.vn(target_niv, beta_target)
    expected_signal = (2.5 + 0.125 * target_vn) + 1j * (-1.5 + 0.25 * target_vn)
    expected = np.broadcast_to(expected_signal, result.mat.shape).copy()

    assert result.mat.shape == expected.shape
    assert np.allclose(result.mat, expected, atol=1e-4)


@pytest.mark.parametrize("has_compressed_q_dimension", [True, False])
def test_interpolate_extrapolates_from_the_same_sign_branch_below_the_innermost_source_frequency(
    has_compressed_q_dimension,
):
    """interpolate extrapolates target frequencies below the innermost source frequency from the same-sign branch."""
    beta_source = 1.0
    beta_target = 2.0
    self_energy = _build_branch_self_energy(6, beta_source, -1.5, -0.25, has_compressed_q_dimension)

    result = self_energy.interpolate(beta_target=beta_target, niv_target=6)

    target_vn = MFHelper.vn(6, beta_target)
    expected = _branch_signal(target_vn, im_offset=-1.5, im_slope=-0.25)
    inner = np.abs(target_vn) < MFHelper.vn(6, beta_source)[6]
    assert inner.sum() == 2
    assert np.allclose(result.mat[..., inner], expected[inner], atol=1e-4)
    assert np.allclose(result.mat[..., ~inner], expected[~inner], atol=1e-4)


def test_interpolate_follows_the_branch_trend_through_zero_on_every_element():
    """interpolate follows the branch trend below the innermost source frequency even through a sign change of Im."""
    beta_source = 1.0
    beta_target = 4.0
    # Im = -0.01 at the innermost source frequency pi and steep above it, so the extrapolation to pi/4 crosses zero
    im_offset, im_slope = -0.01 + 2.0 * np.pi, -2.0
    self_energy = _build_branch_self_energy(niv_value=6, beta_value=beta_source, im_offset=im_offset, im_slope=im_slope)

    result = self_energy.interpolate(beta_target=beta_target, niv_target=6)

    target_vn = MFHelper.vn(6, beta_target)
    inner = np.abs(target_vn) < MFHelper.vn(6, beta_source)[6]
    expected = _branch_signal(target_vn, im_offset=im_offset, im_slope=im_slope)
    assert np.all(np.sign(expected[inner].imag) == np.sign(target_vn[inner]))
    assert np.allclose(result.mat[..., inner], expected[inner], atol=1e-4)


def test_fit_smom_is_independent_of_the_momentum_layout():
    """fit_smom returns the same moments for the compressed and the decompressed momentum layout."""
    decompressed = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    compressed = _se(mat_decompressed.reshape(-1, *mat_decompressed.shape[3:]), nk=nk, has_compressed_q_dimension=True)

    assert np.allclose(decompressed.fit_smom()[0], compressed.fit_smom()[0])
    assert np.allclose(decompressed.fit_smom()[1], compressed.fit_smom()[1])


def test_pole_fit_mask_flags_non_causal_and_pole_like_momenta():
    """pole_fit_mask flags only a non-causal diagonal element at nu_0, not an off-diagonal one or a pole-like shape."""
    vn = MFHelper.vn(4, 1.0)
    mat = np.zeros((3, 1, 1, 2, 2, vn.size), dtype=complex)
    mat[..., :] = -1j * np.sign(vn) * (0.1 + 0.2 * np.abs(vn))  # baseline; k=0 off-diag, k=1 diag, k=2 pole-like
    mat[0, 0, 0, 0, 1, 4] = 0.5j
    mat[1, 0, 0, 1, 1, 4] = 0.05j
    mat[2, 0, 0, 0, 0, 4:6] = [-0.8j, -0.4j]
    self_energy = _se(mat, nk=(3, 1, 1), has_compressed_q_dimension=False, beta=1.0)

    assert np.array_equal(self_energy.pole_fit_mask(), [False, True, False])


def test_pole_extrapolate_evaluates_the_fitted_poles_on_the_inner_target_frequencies(monkeypatch):
    """pole_extrapolate fits every orbital pair without Sigma_inf, restores it and mirrors the negative frequencies."""
    beta, x, hartree, niv = 10.0, -0.3, 1.5, 200
    weight = np.array([[1.0, 0.5], [0.5, 2.0]])
    vn = MFHelper.vn(niv, beta)
    mat = (hartree + weight[..., None] / (1j * vn - x))[None, None, None]
    self_energy = _se(mat, nk=(1, 1, 1), has_compressed_q_dimension=False, beta=beta)
    patch_mini_pole_with_exact_single_pole_fit(monkeypatch, x)

    reference = self_energy.interpolate(2.0 * beta, niv)
    values, accepted = self_energy.pole_extrapolate(2.0 * beta, niv, np.array([0]), reference)

    target_vn = MFHelper.vn(niv, 2.0 * beta)
    inner = np.abs(target_vn) < vn[niv]
    expected = hartree + weight[..., None] / (1j * target_vn[inner] - x)
    n_pos = inner.sum() // 2
    assert values.shape == (1, 2, 2, inner.sum())
    assert np.array_equal(accepted, [True])
    assert np.allclose(values[0], expected, atol=1e-6)
    assert np.allclose(values[0, ..., :n_pos], np.conj(np.swapaxes(values[0, ..., n_pos:], 0, 1))[..., ::-1])


def test_pole_extrapolate_removes_the_static_part_per_momentum(monkeypatch):
    """pole_extrapolate subtracts each momentum's own Sigma_inf, so a k-dependent static part leaves no residual."""
    beta, x, niv = 10.0, -0.3, 200
    hartree = np.array([1.5, 2.5])
    weight = np.array([[1.0, 0.5], [0.5, 2.0]])
    vn = MFHelper.vn(niv, beta)
    mat = hartree[:, None, None, None] + (weight[..., None] / (1j * vn - x))[None]
    self_energy = _se(mat, nk=(2, 1, 1), has_compressed_q_dimension=True, beta=beta)
    patch_mini_pole_with_exact_single_pole_fit(monkeypatch, x)

    reference = self_energy.interpolate(2.0 * beta, niv)
    values, accepted = self_energy.pole_extrapolate(2.0 * beta, niv, np.array([0, 1]), reference)

    target_vn = MFHelper.vn(niv, 2.0 * beta)
    inner = np.abs(target_vn) < vn[niv]
    expected = hartree[:, None, None, None] + (weight[..., None] / (1j * target_vn[inner] - x))[None]
    assert np.array_equal(accepted, [True, True])
    assert np.allclose(values, expected, atol=1e-6)


def test_pole_extrapolate_silences_the_warnings_of_the_mini_pole_fit(monkeypatch):
    """pole_extrapolate keeps MiniPole's quadrature warnings out of the output; its own checks screen the fit."""
    beta, x, niv = 10.0, -0.3, 200
    vn = MFHelper.vn(niv, beta)
    mat = (1.5 + 1.0 / (1j * vn - x))[None, None, None, None, None]
    self_energy = _se(mat, nk=(1, 1, 1), has_compressed_q_dimension=False, beta=beta)
    patch_mini_pole_with_exact_single_pole_fit(monkeypatch, x)
    exact_fit = mini_pole.MiniPole.side_effect

    def warning_fit(*args, **kwargs):
        warnings.warn("The occurrence of roundoff error is detected", IntegrationWarning)
        return exact_fit(*args, **kwargs)

    mini_pole.MiniPole.side_effect = warning_fit
    reference = self_energy.interpolate(2.0 * beta, niv)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, accepted = self_energy.pole_extrapolate(2.0 * beta, niv, np.array([0]), reference)

    assert caught == []
    assert np.array_equal(accepted, [True])


def test_pole_extrapolate_rejects_upper_half_plane_poles_failed_fits_and_implausible_values(monkeypatch):
    """pole_extrapolate rejects a momentum on an upper-half-plane pole, a failed fit or an implausible value."""
    self_energy = _build_linear_self_energy(niv_value=6, beta_value=1.0, has_compressed_q_dimension=False)
    fits = [
        SimpleNamespace(pole_location=np.array([-0.2 + 0.1j]), pole_weight=np.array([[[1.0]]])),
        Exception("Could not find controlled approximation!"),
        SimpleNamespace(pole_location=np.array([-0.2 + 0.0j]), pole_weight=np.array([[[50.0]]])),
    ]
    mock = MagicMock(side_effect=[fits[0]] * 4 + [fits[1]] * 4 + [fits[2]] * 4)
    mock.cal_G_vector = mini_pole.MiniPole.cal_G_vector
    monkeypatch.setattr(mini_pole, "MiniPole", mock)
    reference = self_energy.interpolate(2.0, 6)

    values, accepted = self_energy.pole_extrapolate(2.0, 6, np.array([0, 0, 0]), reference)

    assert np.array_equal(accepted, [False, False, False])
    assert np.allclose(values[:2], 0.0)
    assert not np.allclose(values[2], 0.0)


def test_pole_extrapolate_without_momenta_returns_empty_fits_without_calling_mini_pole(monkeypatch):
    """pole_extrapolate on no momenta, as on a rank without fits, returns empty values and flags and never fits."""
    beta, niv = 10.0, 200
    vn = MFHelper.vn(niv, beta)
    mat = (1.5 + np.array([[1.0, 0.5], [0.5, 2.0]])[..., None] / (1j * vn + 0.3))[None, None, None]
    self_energy = _se(mat, nk=(1, 1, 1), has_compressed_q_dimension=False, beta=beta)
    mock = MagicMock()
    monkeypatch.setattr(mini_pole, "MiniPole", mock)
    reference = self_energy.interpolate(2.0 * beta, niv)

    values, accepted = self_energy.pole_extrapolate(2.0 * beta, niv, np.arange(0), reference)

    n_inner = np.count_nonzero(np.abs(MFHelper.vn(niv, 2.0 * beta)) < vn[niv])
    assert mock.call_count == 0
    assert np.array_equal(values, np.zeros((0, 2, 2, n_inner))) and values.dtype == np.complex128
    assert np.array_equal(accepted, np.ones(0, dtype=bool)) and accepted.dtype == bool


def test_pole_extrapolate_accepts_a_noisy_non_causal_three_pole_self_energy_with_the_real_mini_pole():
    """pole_extrapolate with the real MiniPole accepts a noisy non-causal three-pole Sigma close to the exact value."""
    beta, niv = 20.0, 150
    poles = np.array([-0.392 - 0.19j, 1.983 - 0.365j, 17.783 - 37.723j])
    weights = np.array([0.119 + 0.183j, 2.517 - 0.529j, -0.43 + 0.977j])
    exact = lambda z: 1.3577 + np.sum(weights[:, None] / (np.atleast_1d(z)[None, :] - poles[:, None]), axis=0)
    vn = MFHelper.vn(niv, beta)
    rng = np.random.default_rng(1)
    positive = exact(1j * vn[niv:]) + 1e-3 * (rng.standard_normal(niv) + 1j * rng.standard_normal(niv))
    signal = np.concatenate((np.conj(positive[::-1]), positive))
    self_energy = _se(signal[None, None, None, None, None], nk=(1, 1, 1), has_compressed_q_dimension=False, beta=beta)
    reference = self_energy.interpolate(25.0, niv)

    values, accepted = self_energy.pole_extrapolate(25.0, niv, np.array([0]), reference)

    nu_target = MFHelper.vn(niv, 25.0)[niv]
    assert self_energy.pole_fit_mask()[0]
    assert np.array_equal(accepted, [True])
    assert abs(values[0, 0, 0, 1] - exact(1j * nu_target)[0]) < 3e-2
    assert np.allclose(values[0, 0, 0, 0], np.conj(values[0, 0, 0, 1]))


def test_replace_innermost_overwrites_only_the_central_frequencies_of_the_given_momenta():
    """replace_innermost writes the values into the innermost frequencies of the selected momenta and nothing else."""
    self_energy = _se(np.zeros((2, 2, 1, 2, 2, 8), dtype=complex), nk=(2, 2, 1), has_compressed_q_dimension=False)
    values = np.arange(1, 17, dtype=complex).reshape(1, 2, 2, 4)

    result = self_energy.replace_innermost(np.array([3]), values)

    assert result is self_energy
    assert np.array_equal(self_energy.mat[1, 1, 0, :, :, 2:6], values[0])
    assert np.count_nonzero(self_energy.mat) == 16


def _branch_signal(vn: np.ndarray, im_offset: float, im_slope: float) -> np.ndarray:
    """Even real part; Im = im_offset + im_slope * |nu| on the positive branch, mirrored (odd) below nu = 0."""
    return (2.5 + 0.125 * np.abs(vn)) + 1j * np.sign(vn) * (im_offset + im_slope * np.abs(vn))


def _build_branch_self_energy(
    niv_value: int, beta_value: float, im_offset: float, im_slope: float, has_compressed_q_dimension: bool = False
) -> SelfEnergy:
    signal = _branch_signal(MFHelper.vn(niv_value, beta_value), im_offset, im_slope)
    shape = (1, 2, 2, signal.size) if has_compressed_q_dimension else (1, 1, 1, 2, 2, signal.size)
    mat = np.broadcast_to(signal, shape).copy()
    return _se(mat, nk=(1, 1, 1), has_compressed_q_dimension=has_compressed_q_dimension, beta=beta_value)


def _build_linear_self_energy(niv_value: int, beta_value: float, has_compressed_q_dimension: bool) -> SelfEnergy:
    vn = MFHelper.vn(niv_value, beta_value)
    signal = (2.5 + 0.125 * vn) + 1j * (-1.5 + 0.25 * vn)

    if has_compressed_q_dimension:
        mat = np.broadcast_to(signal, (1, 2, 2, signal.size)).copy()
    else:
        mat = np.broadcast_to(signal, (1, 1, 1, 2, 2, signal.size)).copy()

    return _se(mat, nk=(1, 1, 1), has_compressed_q_dimension=has_compressed_q_dimension, beta=beta_value)


@pytest.mark.parametrize(
    "has_compressed_q_dimension_1,has_compressed_q_dimension_2",
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_adds_and_subtracts_two_self_energy_objects_correctly_with_different_compression(
    has_compressed_q_dimension_1, has_compressed_q_dimension_2
):
    """Add and subtract work across mixed q-compression layouts."""
    mat1 = mat_compressed if has_compressed_q_dimension_1 else mat_decompressed
    mat2 = mat_compressed if has_compressed_q_dimension_2 else mat_decompressed
    self_energy1 = _se(mat1, nk=nk, has_compressed_q_dimension=has_compressed_q_dimension_1)
    self_energy2 = _se(mat2, nk=nk, has_compressed_q_dimension=has_compressed_q_dimension_2)
    result1 = self_energy1 + self_energy2
    result2 = self_energy1 - self_energy2
    assert np.allclose(result1.mat, self_energy1.mat + self_energy2.mat)
    assert np.allclose(result2.mat, self_energy1.mat - self_energy2.mat)


def test_concatenates_self_energies_correctly_with_equal_niv():
    """concatenate_self_energies returns the core unchanged for equal niv."""
    self_energy1 = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    self_energy2 = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    result = self_energy1.concatenate_self_energies(self_energy2)
    assert np.allclose(result.mat, self_energy1.mat)


def test_raises_error_when_concatenating_with_smaller_niv():
    """concatenate_self_energies raises when the other self-energy has fewer frequencies."""
    self_energy1 = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    smaller_mat = np.random.rand(*nk, 2, 2, 2 * (niv - 1))
    self_energy2 = _se(smaller_mat, nk=nk, has_compressed_q_dimension=False)
    with pytest.raises(ValueError, match="Can not concatenate with a self-energy that has less frequencies."):
        self_energy1.concatenate_self_energies(self_energy2)


@pytest.mark.parametrize("niv_core, niv_shell", [(3, 12), (8, 10), (10, 10)])
def test_fit_smom_concatenated_is_bit_identical_to_the_full_concatenation_fit(niv_core, niv_shell):
    """fit_smom_concatenated equals the momentum-resolved concatenation's own moment fit bit-for-bit."""
    nk_odd = (3, 2, 1)
    rng = np.random.default_rng(7)
    core_mat = (rng.standard_normal((int(np.prod(nk_odd)), 2, 2, 2 * niv_core)) * 0.1 + 0.3j).astype(np.complex64)
    shell_mat = (rng.standard_normal((1, 1, 1, 2, 2, 2 * niv_shell)) * 0.1 + 0.2j).astype(np.complex64)
    core = _se(core_mat, nk=nk_odd, has_compressed_q_dimension=True)
    shell = _se(shell_mat, nk=(1, 1, 1))
    ref0, ref1 = core.copy().concatenate_self_energies(shell).smom
    mom0, mom1 = core.fit_smom_concatenated(shell)
    assert np.array_equal(mom0, ref0) and np.array_equal(mom1, ref1)


def _offset_setup(seed, niv_core=3, niv_shell=8, nk_odd=(3, 2, 1)):
    """Builds (core, shell, offset): a compressed core, a momentum-local shell donor and a [q, o1, o2] constant."""
    rng = np.random.default_rng(seed)
    nq = int(np.prod(nk_odd))
    core_mat = (rng.standard_normal((nq, 2, 2, 2 * niv_core)) * 0.1 + 0.3j).astype(np.complex64)
    shell_mat = (rng.standard_normal((1, 1, 1, 2, 2, 2 * niv_shell)) * 0.1 + 0.2j).astype(np.complex64)
    offset = rng.standard_normal((nq, 2, 2))
    return _se(core_mat, nk=nk_odd, has_compressed_q_dimension=True), _se(shell_mat, nk=(1, 1, 1)), offset


def test_concatenate_self_energies_adds_the_shell_offset_outside_the_core_only():
    """A [q, o1, o2] shell offset is added to the donor's shell frequencies and leaves the core untouched."""
    core, shell, offset = _offset_setup(8)
    plain = core.copy().concatenate_self_energies(shell)
    result = core.copy().concatenate_self_energies(shell, shell_offset=offset)
    niv_diff = shell.niv - core.niv
    expected = plain.mat.copy()
    expected[..., :niv_diff] += offset[..., None]
    expected[..., niv_diff + 2 * core.niv :] += offset[..., None]
    assert np.allclose(result.mat, expected, atol=1e-6)
    assert np.array_equal(result.mat[..., niv_diff : niv_diff + 2 * core.niv], core.mat)


@pytest.mark.parametrize("with_offset", [True, False])
@pytest.mark.parametrize("bounds", [(0, 16), (0, 3, 5, 11, 16), (0, 1, 2, 7, 7, 13, 16)])
def test_concatenate_self_energies_in_frequency_slabs_writes_the_bits_of_the_whole_concatenation(bounds, with_offset):
    """Concatenating contiguous frequency slabs into one array reproduces the whole concatenation bit for bit."""
    core, shell, offset = _offset_setup(12)
    offset = offset if with_offset else None
    whole = core.copy().concatenate_self_energies(shell, shell_offset=offset)
    out = np.full_like(whole.mat, np.nan)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        part = core.copy().concatenate_self_energies(shell, shell_offset=offset, out=out, frequencies=slice(lo, hi))
        assert part.mat is out
    assert np.array_equal(out, whole.mat)


def test_fit_smom_concatenated_with_shell_offset_is_bit_identical_to_the_offset_concatenation_fit():
    """fit_smom_concatenated with a shell offset equals the offset concatenation's own moment fit bit-for-bit."""
    core, shell, offset = _offset_setup(9)
    ref0, ref1 = core.copy().concatenate_self_energies(shell, shell_offset=offset).smom
    mom0, mom1 = core.fit_smom_concatenated(shell, shell_offset=offset)
    assert np.array_equal(mom0, ref0) and np.array_equal(mom1, ref1)


@pytest.mark.parametrize("compressed", [True, False])
def test_shell_offset_from_recovers_the_constant_carried_in_the_shell(compressed):
    """shell_offset_from reads the [q, o1, o2] constant of the outermost frequency back from either momentum layout."""
    core, shell, offset = _offset_setup(10)
    carrier = core.copy().concatenate_self_energies(shell, shell_offset=offset)
    big_mat = (np.random.default_rng(11).standard_normal((1, 1, 1, 2, 2, 2 * 12)) * 0.1).astype(np.complex64)
    big_mat[..., 12 - shell.niv : 12 + shell.niv] = shell.mat
    big = _se(big_mat, nk=(1, 1, 1))
    if not compressed:
        carrier = carrier.decompress_q_dimension()
    assert np.allclose(carrier.shell_offset_from(big), offset, atol=1e-6)
    assert np.allclose(shell.shell_offset_from(big), 0.0)


def test_fit_smom_concatenated_raises_for_smaller_shell():
    """fit_smom_concatenated raises when the shell donor has fewer frequencies than the core."""
    self_energy1 = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    smaller_mat = np.random.rand(*nk, 2, 2, 2 * (niv - 1))
    self_energy2 = _se(smaller_mat, nk=nk, has_compressed_q_dimension=False)
    with pytest.raises(ValueError, match="Can not concatenate with a self-energy that has less frequencies."):
        self_energy1.fit_smom_concatenated(self_energy2)


def test_concatenates_self_energies_correctly_with_larger_niv():
    """concatenate_self_energies wraps the core in the larger self-energy's tails."""
    self_energy1 = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    larger_mat = np.random.rand(*nk, 2, 2, 2 * (niv + 2))
    self_energy2 = _se(larger_mat, nk=nk, has_compressed_q_dimension=False)
    result = self_energy1.concatenate_self_energies(self_energy2)
    niv_diff = self_energy2.niv - self_energy1.niv
    expected = np.concatenate(
        (self_energy2.mat[..., :niv_diff], self_energy1.mat, self_energy2.mat[..., niv_diff + 2 * self_energy1.niv :]),
        axis=-1,
    )
    assert np.allclose(result.mat, expected)


@pytest.mark.parametrize("has_compressed_q_dimension", [True, False])
def test_concatenates_self_energies_correctly_with_compression(has_compressed_q_dimension):
    """concatenate_self_energies works for compressed and decompressed layouts."""
    mat1 = mat_compressed if has_compressed_q_dimension else mat_decompressed
    mat2 = mat_compressed if has_compressed_q_dimension else mat_decompressed
    self_energy1 = _se(mat1, nk=nk, has_compressed_q_dimension=has_compressed_q_dimension)
    self_energy2 = _se(mat2, nk=nk, has_compressed_q_dimension=has_compressed_q_dimension)
    result = self_energy1.concatenate_self_energies(self_energy2)
    assert np.allclose(result.mat, self_energy1.mat)


@pytest.mark.parametrize("has_compressed_q_dimension", [True, False])
def test_fits_polynomial_correctly_with_compression(has_compressed_q_dimension):
    """fit_polynomial returns a compressed-shape result for both layouts."""
    mat = np.random.rand(*nk, 2, 2, 100) if not has_compressed_q_dimension else np.random.rand(16, 2, 2, 100)
    self_energy = _se(mat, nk=nk, has_compressed_q_dimension=has_compressed_q_dimension)
    result = self_energy.fit_polynomial(n_fit=5, degree=2)
    assert result.mat.shape == self_energy.compress_q_dimension().mat.shape


def test_fits_polynomial_coefficients_correctly_with_default_parameters():
    """fit_polynomial recovers a quadratic-in-vn signal."""
    mat = np.random.rand(*nk, 2, 2, 100).astype(np.complex128)
    vn = MFHelper.vn(50, sys.beta)
    f_vn = np.random.rand() + np.random.rand() * vn + np.random.rand() * vn**2
    mat = np.full(mat.shape, f_vn + 1j * f_vn)  # Dummy data for testing
    self_energy = _se(mat, nk=nk, has_compressed_q_dimension=False)
    result = self_energy.fit_polynomial(n_fit=25, degree=2)
    assert np.allclose(result.mat[0, 0, 0], f_vn + 1j * f_vn, atol=1e6)


def test_create_with_asympt_up_to_core_does_not_mutate_self():
    """create_with_asympt_up_to_core leaves the original self-energy untouched (sources from a copy)."""
    self_energy = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    self_energy._niv_core = 3
    before = self_energy.mat.copy()
    result = self_energy.create_with_asympt_up_to_core()
    assert np.array_equal(self_energy.mat, before)
    assert result is not self_energy


def test_append_asympt_does_not_mutate_self_and_returns_independent_copy():
    """append_asympt extends the box without mutating the original and returns an independent copy."""
    self_energy = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    before = self_energy.mat.copy()
    result = self_energy.append_asympt(niv=10)
    assert np.array_equal(self_energy.mat, before)
    result.mat[...] = 0.0
    assert np.array_equal(self_energy.mat, before)


def test_fit_polynomial_does_not_mutate_self():
    """fit_polynomial leaves the original self-energy untouched (the shared-ref clone is only read)."""
    mat = np.random.rand(*nk, 2, 2, 100)
    self_energy = _se(mat, nk=nk, has_compressed_q_dimension=False)
    before = self_energy.mat.copy()
    result = self_energy.fit_polynomial(n_fit=5, degree=2)
    assert np.array_equal(self_energy.mat, before)
    assert result is not self_energy


@pytest.mark.parametrize("error_margin", [1e-5, 1e-3, 1e-1])
def test_estimates_niv_core_correctly_with_varying_error_margins(error_margin):
    """_estimate_niv_core respects the minimum core for varying error margins."""
    self_energy = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    niv_core = self_energy._estimate_niv_core(err=error_margin)
    assert niv_core >= self_energy._niv_core_min


def test_estimates_niv_core_correctly_with_minimum_core():
    """_estimate_niv_core returns the configured minimum core."""
    self_energy = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    self_energy._niv_core_min = 10
    niv_core = self_energy._estimate_niv_core()
    assert niv_core == 10


def test_estimates_niv_core_correctly_with_large_asymptotic_difference():
    """_estimate_niv_core falls back to the minimum core for a large asymptotic difference."""
    self_energy = _se(mat_decompressed * 10, nk=nk, has_compressed_q_dimension=False)
    niv_core = self_energy._estimate_niv_core()
    assert niv_core == self_energy._niv_core_min


def test_handles_edge_case_with_zero_matrix():
    """_estimate_niv_core returns the minimum core for a zero self-energy."""
    self_energy = _se(np.zeros_like(mat_decompressed), nk=nk, has_compressed_q_dimension=False)
    niv_core = self_energy._estimate_niv_core()
    assert niv_core == self_energy._niv_core_min


def test_handles_edge_case_with_identical_asymptotic_and_matrix():
    """_estimate_niv_core returns the full core when the asymptote matches the data."""
    self_energy = _se(mat_decompressed, nk=nk, has_compressed_q_dimension=False)
    self_energy._get_asympt = lambda niv, n_min, nq: _se(self_energy.mat, nk=nk)
    niv_core = self_energy._estimate_niv_core()
    assert niv_core == 20


def test_estimate_niv_core_holds_the_tail_of_one_momentum_instead_of_the_grid():
    """The tail has no momentum dependence, so the core estimate builds it once and not on the momentum grid."""
    grid, nb, niv = (8, 8, 8), 3, 40
    rng = np.random.default_rng(3)
    self_energy = _se(rng.standard_normal((*grid, nb, nb, 2 * niv)) + 0j, nk=grid)
    niv_core, peak = traced_peak(self_energy._estimate_niv_core)
    assert niv_core >= self_energy._niv_core_min and peak < 0.5 * self_energy.mat.nbytes


@pytest.fixture
def self_energy():
    mat = np.zeros((1, 1, 1, 2, 2, 20))
    config.sys.beta = 1.0
    self_energy = _se(mat, nk=(1, 1, 1), has_compressed_q_dimension=False)

    self_energy._symmetrize_orbitals = MagicMock()
    self_energy._is_orbitally_symmetrized = MagicMock()
    self_energy.fit_smom = MagicMock()

    return self_energy


def test_symmetrize_orbitals_returns_self_if_already_symmetrized(self_energy):
    """symmetrize_orbitals returns self without symmetrizing when already symmetrized."""
    orbitals = [1, 2]
    self_energy._is_orbitally_symmetrized.return_value = True

    result = self_energy.symmetrize_orbitals(orbitals)

    assert result is self_energy
    self_energy._is_orbitally_symmetrized.assert_called_once_with(orbitals, (3, 4))
    self_energy._symmetrize_orbitals.assert_not_called()


@pytest.mark.parametrize(
    "shape, expected_axes, compressed",
    [
        ((2, 2, 10), (0, 1), False),  # [o1,o2,v]
        ((3, 2, 2, 10), (1, 2), True),  # [k,o1,o2,v]
        ((2, 2, 2, 2, 2, 10), (3, 4), False),  # [kx,ky,kz,o1,o2,v]
    ],
)
def test_executes_symmetrization_if_not_already_symmetrized(shape, expected_axes, compressed, self_energy):
    """symmetrize_orbitals symmetrizes with the layout-correct axes when not yet symmetrized."""
    se = self_energy
    se.mat = np.zeros(shape)
    se._has_compressed_q_dimension = compressed

    orbitals = [1, 2]
    se._is_orbitally_symmetrized.return_value = False

    assert se._get_orbital_axes() == expected_axes
    _ = self_energy.symmetrize_orbitals(orbitals)

    se._is_orbitally_symmetrized.assert_called_once_with(orbitals, expected_axes)
    se._symmetrize_orbitals.assert_called_once_with(orbitals, expected_axes)


@pytest.mark.parametrize(
    "shape, expected_axes, compressed",
    [
        ((2, 2, 10), (0, 1), False),  # [o1,o2,v]
        ((3, 2, 2, 10), (1, 2), True),  # [k,o1,o2,v]
        ((2, 2, 2, 2, 2, 10), (3, 4), False),  # [kx,ky,kz,o1,o2,v]
    ],
)
def test_does_not_executes_symmetrization_if_already_symmetrized(shape, expected_axes, compressed, self_energy):
    """symmetrize_orbitals skips symmetrization when the object is already symmetrized."""
    se = self_energy
    se.mat = np.zeros(shape)
    se._has_compressed_q_dimension = compressed

    orbitals = [1, 2]
    se._is_orbitally_symmetrized.return_value = True

    _ = self_energy.symmetrize_orbitals(orbitals)
    assert se._get_orbital_axes() == expected_axes

    se._is_orbitally_symmetrized.assert_called_once_with(orbitals, expected_axes)
    se._symmetrize_orbitals.assert_not_called()


def test_beta_is_stored_and_used_not_config(monkeypatch):
    """SelfEnergy stores and uses the injected beta, never config.sys.beta."""
    monkeypatch.setattr(sys, "beta", 999.0)  # config.sys.beta is poisoned
    se = SelfEnergy(mat_decompressed, nk=nk, beta=2.0)
    assert se._beta == 2.0

    monkeypatch.setattr(sys, "beta", 0.001)
    se_ref = SelfEnergy(mat_decompressed, nk=nk, beta=2.0)
    assert np.allclose(se.smom[0], se_ref.smom[0])
    assert np.allclose(se.smom[1], se_ref.smom[1])


def test_asymptotic_self_energy_keeps_beta(monkeypatch):
    """The injected beta propagates to internally produced SelfEnergy objects."""
    monkeypatch.setattr(sys, "beta", 999.0)
    se = SelfEnergy(mat_decompressed, nk=nk, beta=2.0)
    appended = se.create_with_asympt_up_to_core()
    assert appended._beta == 2.0


@pytest.mark.parametrize("has_compressed_q_dimension", [True, False])
def test_to_full_niv_range_transposes_the_orbitals_of_a_complex_hopping_model(has_compressed_q_dimension):
    """to_full_niv_range rebuilds Sigma_12(-v) as conj(Sigma_21(v)) for a Hermitian but not symmetric two-band model."""
    beta, niv_model, nkx = 10.0, 20, 8
    kx = 2 * np.pi * np.arange(nkx) / nkx
    hk = np.zeros((nkx, 2, 2), dtype=complex)
    hk[:, 0, 0] = -2 * np.cos(kx)
    hk[:, 1, 1] = -2 * np.cos(kx) + 0.5
    hk[:, 0, 1] = 0.3 * (1 + 1j) * np.exp(1j * kx)  # complex off-diagonal hopping: Hermitian, not symmetric
    hk[:, 1, 0] = np.conj(hk[:, 0, 1])
    iv = 1j * MFHelper.vn(niv_model, beta)
    dyson = (iv + 0.2)[None, None, None, :] * np.eye(2)[None, :, :, None] - hk[..., None]  # [k, o1, o2, v]
    g_full = np.moveaxis(np.linalg.inv(np.moveaxis(dyson, -1, 1)), 1, -1)
    if not has_compressed_q_dimension:
        g_full = g_full.reshape(nkx, 1, 1, 2, 2, -1)

    half = _se(
        g_full[..., niv_model:].copy(),
        nk=(nkx, 1, 1),
        full_niv_range=False,
        has_compressed_q_dimension=has_compressed_q_dimension,
        calc_smom=False,
        beta=beta,
    )
    assert np.allclose(half.to_full_niv_range().mat, g_full, atol=1e-6)  # complex64 storage


def _hermitian_tail(mom0: np.ndarray, mom1: np.ndarray, niv_tail: int, beta: float) -> np.ndarray:
    """Builds the tail Sigma = mom0 - mom1 / (iv) on a local full-range grid, layout [1, 1, 1, o1, o2, v]."""
    iv = 1j * MFHelper.vn(niv_tail, beta)
    return (mom0[..., None] - mom1[..., None] / iv)[None, None, None]


def test_fit_smom_recovers_hermitian_moments_with_complex_off_diagonals():
    """fit_smom returns the Hermitian moments of a tail whose off-diagonal moments are complex."""
    beta = 10.0
    mom0 = np.array([[1.0, 0.3 + 0.2j], [0.3 - 0.2j, 1.5]])
    mom1 = np.array([[0.8, 0.1 - 0.15j], [0.1 + 0.15j, 0.6]])
    se = _se(_hermitian_tail(mom0, mom1, 200, beta), beta=beta)
    fit0, fit1 = se.fit_smom()
    assert np.allclose(fit0, mom0, atol=1e-5)  # complex64 storage
    assert np.allclose(fit1, mom1, atol=1e-5)


def test_fit_smom_reads_the_exact_moments_of_a_shell_shorter_than_its_window_from_one_frequency():
    """One frequency gives the exact moments of a tail shell shorter than the default window, which misses them."""
    beta, niv, n_shell = 10.0, 20, 2
    mom0 = np.array([[1.0, 0.3 + 0.2j], [0.3 - 0.2j, 1.5]])
    mom1 = np.array([[0.8, 0.1 - 0.15j], [0.1 + 0.15j, 0.6]])
    mat = _hermitian_tail(mom0, mom1, niv, beta)
    mat[..., niv : 2 * niv - n_shell] += 0.5 + 0.5j  # a core no tail of these moments describes
    se = _se(mat, beta=beta)

    fit0, fit1 = se.fit_smom(n_freq=1)

    assert np.allclose(fit0, mom0, atol=1e-5) and np.allclose(fit1, mom1, atol=1e-5)
    assert not np.allclose(se.fit_smom()[1], mom1, atol=1e-5)


def test_fit_smom_of_an_orbitally_symmetric_self_energy_equals_the_elementwise_fit():
    """For Sigma_12 = Sigma_21 the moments equal the elementwise real/imaginary-part fit exactly and stay real."""
    rng = np.random.default_rng(3)
    mat = rng.random((16, 2, 2, 2 * niv)) + 1j * rng.random((16, 2, 2, 2 * niv))
    mat[:, 1, 0] = mat[:, 0, 1]
    se = _se(mat, nk=nk, has_compressed_q_dimension=True)
    fitdata = np.mean(se.mat[..., niv:], axis=0)[..., niv - se._n_freq_fit(niv) :]
    vn = MFHelper.vn(niv, sys.beta, return_only_positive=True)[niv - se._n_freq_fit(niv) :]
    mom0, mom1 = se.fit_smom()
    assert mom0.dtype.kind == "f" and mom1.dtype.kind == "f"
    assert np.array_equal(mom0, np.mean(fitdata.real, axis=-1))
    assert np.array_equal(mom1, np.mean(fitdata.imag * vn, axis=-1))


def test_append_asympt_places_the_tail_at_the_frequencies_of_the_extended_box():
    """append_asympt of a self-energy that is its own tail reproduces that tail on every frequency of the larger box."""
    beta = 10.0
    mom0 = np.array([[1.0, 0.3 + 0.2j], [0.3 - 0.2j, 1.5]])
    mom1 = np.array([[0.8, 0.1 - 0.15j], [0.1 + 0.15j, 0.6]])
    se = _se(_hermitian_tail(mom0, mom1, 5, beta), beta=beta)
    assert np.allclose(se.append_asympt(niv=10).mat, _hermitian_tail(mom0, mom1, 10, beta), atol=1e-5)


def test_create_with_asympt_up_to_core_places_the_tail_at_the_shell_frequencies():
    """create_with_asympt_up_to_core of a self-energy that is its own tail leaves every frequency unchanged."""
    beta = 10.0
    mom0 = np.array([[1.0, 0.3 + 0.2j], [0.3 - 0.2j, 1.5]])
    mom1 = np.array([[0.8, 0.1 - 0.15j], [0.1 + 0.15j, 0.6]])
    se = _se(_hermitian_tail(mom0, mom1, 30, beta), beta=beta)
    se._niv_core = 10
    assert np.allclose(se.create_with_asympt_up_to_core().mat, _hermitian_tail(mom0, mom1, 30, beta), atol=1e-5)


def _time_reversed(mat: np.ndarray, grid: tuple) -> np.ndarray:
    """Returns Sigma(-k)^T of a compressed [k, o1, o2, v] array, built from per-axis momentum flips."""
    flipped = np.roll(np.flip(mat.reshape(*grid, *mat.shape[1:]), axis=(0, 1, 2)), 1, axis=(0, 1, 2))
    return np.swapaxes(flipped, 3, 4).reshape(mat.shape)


def test_symmetrize_time_reversal_averages_every_momentum_with_its_transposed_partner():
    """symmetrize_time_reversal sets Sigma(k) to (Sigma(k) + Sigma(-k)^T) / 2 and returns the removed asymmetry."""
    rng = np.random.default_rng(5)
    grid = (4, 3, 2)
    se = _se(
        rng.standard_normal((24, 3, 3, 4)) + 1j * rng.standard_normal((24, 3, 3, 4)),
        nk=grid,
        has_compressed_q_dimension=True,
    )
    old = se.mat.copy()
    expected = 0.5 * (old + _time_reversed(old, grid))
    removed = se.symmetrize_time_reversal()
    assert np.allclose(se.mat, expected, atol=1e-6)
    assert np.allclose(se.mat, _time_reversed(se.mat, grid), atol=1e-6)
    assert np.isclose(removed, np.abs(expected - old).max(), atol=1e-6)


def test_symmetrize_time_reversal_is_bit_invariant_under_the_chunk_size(monkeypatch):
    """The frequency-chunked averaging reproduces the single-pass result bit for bit."""
    rng = np.random.default_rng(6)
    mat = rng.standard_normal((16, 2, 2, 10)) + 1j * rng.standard_normal((16, 2, 2, 10))
    single = _se(mat.copy(), nk=(4, 4, 1), has_compressed_q_dimension=True)
    single.symmetrize_time_reversal()
    monkeypatch.setattr(SelfEnergy, "_TR_CHUNK_BYTES", 1)
    chunked = _se(mat.copy(), nk=(4, 4, 1), has_compressed_q_dimension=True)
    chunked.symmetrize_time_reversal()
    assert np.array_equal(chunked.mat, single.mat)


def test_symmetrize_time_reversal_in_frequency_slabs_reproduces_the_whole_average():
    """Averaging contiguous frequency slabs one by one gives the whole average's bits and its largest change."""
    rng = np.random.default_rng(7)
    mat = rng.standard_normal((16, 2, 2, 10)) + 1j * rng.standard_normal((16, 2, 2, 10))
    whole = _se(mat.copy(), nk=(4, 4, 1), has_compressed_q_dimension=True)
    removed = whole.symmetrize_time_reversal()
    slabs = _se(mat.copy(), nk=(4, 4, 1), has_compressed_q_dimension=True)
    parts = [slabs.symmetrize_time_reversal(frequencies=slice(lo, hi)) for lo, hi in ((0, 3), (3, 3), (3, 8), (8, 10))]
    assert np.array_equal(slabs.mat, whole.mat) and max(parts) == removed


def test_symmetrize_time_reversal_in_momentum_slices_reproduces_the_whole_average():
    """Averaging the pairs (k, -k) by the slice holding their smaller index gives the whole average's bits."""
    rng = np.random.default_rng(8)
    mat = (rng.standard_normal((24, 3, 3, 5)) + 1j * rng.standard_normal((24, 3, 3, 5))).astype(np.complex64)
    whole = _se(mat.copy(), nk=(4, 3, 2), has_compressed_q_dimension=True)
    removed = whole.symmetrize_time_reversal()
    slices = _se(mat.copy(), nk=(4, 3, 2), has_compressed_q_dimension=True)
    parts = [slices.symmetrize_time_reversal(momenta=slice(lo, hi)) for lo, hi in ((0, 5), (5, 5), (5, 17), (17, 24))]
    assert np.array_equal(slices.mat, whole.mat) and max(parts) == removed


def test_symmetrize_time_reversal_rejects_an_uncompressed_momentum_axis():
    """symmetrize_time_reversal needs the compressed momentum axis."""
    with pytest.raises(ValueError):
        _se(mat_decompressed.copy(), nk=nk, has_compressed_q_dimension=False).symmetrize_time_reversal()


def _rotated_grid(nk=(4, 4, 1)):
    """An auto grid of a p_x/p_y model whose mirrors swap and flip the orbitals, with its dispersion."""
    kx, ky, _ = np.meshgrid(*(2 * np.pi * np.arange(n) / n for n in nk), indexing="ij")
    hk = np.zeros(nk + (2, 2), dtype=complex)
    hk[..., 0, 0] = -2.0 * np.cos(kx) - 0.6 * np.cos(ky)
    hk[..., 1, 1] = -2.0 * np.cos(ky) - 0.6 * np.cos(kx)
    hk[..., 0, 1] = hk[..., 1, 0] = 0.3 * np.sin(kx) * np.sin(ky)
    grid = bz.KGrid(nk, [bz.KnownSymmetries.AUTO])
    grid.specify_auto_symmetries(hk)
    return grid, hk


def _rotate(mat, u):
    """U mat U^dagger on the orbital axes of [k, o1, o2, v]."""
    return np.einsum("ab,kbcv,dc->kadv", u, mat, u.conj())


def test_unfold_irreducible_momenta_overwrites_every_momentum_with_the_image_of_its_representative():
    """Every momentum becomes the rotated value of its representative, averaged over the representative's stabilizer."""
    grid, hk = _rotated_grid((6, 6, 1))
    maps, us = grid.auto_point_group()
    signed = np.round(us.real).astype(np.complex64)  # the rotations swap and flip the orbitals
    rng = np.random.default_rng(8)
    mat = (rng.standard_normal((36, 2, 2, 6)) + 1j * rng.standard_normal((36, 2, 2, 6))).astype(np.complex64)
    se = _se(mat.copy(), nk=(6, 6, 1), has_compressed_q_dimension=True)
    se.unfold_irreducible_momenta(grid)
    unfolded = se.mat.copy()
    free = grid.irrk_ind[grid.irrk_count == len(maps)]  # representatives no operation but the identity keeps
    assert 0 < len(free) < grid.nk_irr < 36 and np.allclose(us, signed, atol=1e-12)
    assert not np.allclose(unfolded, mat, atol=1e-3) and np.array_equal(unfolded[free], mat[free])
    assert all(np.array_equal(unfolded[idx], _rotate(unfolded, u)) for idx, u in zip(maps, signed))
    se.unfold_irreducible_momenta(grid)
    assert np.array_equal(se.mat, unfolded)
    obeying = ((hk @ hk).reshape(36, 2, 2)[..., None] / (1j * np.arange(1, 7))).astype(np.complex64)
    covariant = _se(obeying.copy(), nk=(6, 6, 1), has_compressed_q_dimension=True)
    covariant.unfold_irreducible_momenta(grid)
    assert np.allclose(covariant.mat, obeying, atol=1e-5)


def test_unfold_irreducible_momenta_in_frequency_slabs_and_chunks_reproduces_the_whole_unfold(monkeypatch):
    """Contiguous frequency slabs unfolded one by one, and one-frequency chunks, hold the bits of the whole unfold."""
    grid, _ = _rotated_grid()
    rng = np.random.default_rng(9)
    mat = (rng.standard_normal((16, 2, 2, 10)) + 1j * rng.standard_normal((16, 2, 2, 10))).astype(np.complex64)
    whole = _se(mat.copy(), nk=(4, 4, 1), has_compressed_q_dimension=True)
    whole.unfold_irreducible_momenta(grid)
    slabs = _se(mat.copy(), nk=(4, 4, 1), has_compressed_q_dimension=True)
    for lo, hi in ((0, 3), (3, 3), (3, 8), (8, 10)):
        slabs.unfold_irreducible_momenta(grid, frequencies=slice(lo, hi))
    monkeypatch.setattr(SelfEnergy, "_TR_CHUNK_BYTES", 1)
    chunked = _se(mat.copy(), nk=(4, 4, 1), has_compressed_q_dimension=True)
    chunked.unfold_irreducible_momenta(grid)
    assert np.array_equal(slabs.mat, whole.mat) and np.array_equal(chunked.mat, whole.mat)
    assert not np.array_equal(whole.mat, mat)


def _bilayer_rotated_grid(nk=(6, 6, 2)):
    """An auto grid of two coupled p_x/p_y layers (four orbitals) whose mirrors swap and flip the orbitals."""
    kx, ky, kz = np.meshgrid(*(2 * np.pi * np.arange(n) / n for n in nk), indexing="ij")
    hk = np.zeros(nk + (4, 4), dtype=complex)
    for o in (0, 2):
        hk[..., o, o] = -2.0 * np.cos(kx) - 0.6 * np.cos(ky) - 0.3 * np.cos(kz)
        hk[..., o + 1, o + 1] = -2.0 * np.cos(ky) - 0.6 * np.cos(kx) - 0.3 * np.cos(kz)
        hk[..., o, o + 1] = hk[..., o + 1, o] = 0.3 * np.sin(kx) * np.sin(ky)
    for o in (0, 1):
        hk[..., o, o + 2] = hk[..., o + 2, o] = -0.5
    grid = bz.KGrid(nk, [bz.KnownSymmetries.AUTO])
    grid.specify_auto_symmetries(hk)
    return grid


@pytest.mark.parametrize("bilayer", [False, True])
def test_unfold_irreducible_momenta_by_blocks_of_irreducible_momenta_reproduces_the_whole_unfold(bilayer):
    """Blocks of irreducible momenta, each overwriting the stars of its block, give the whole unfold's bits."""
    grid = _bilayer_rotated_grid() if bilayer else _rotated_grid((6, 6, 1))[0]
    nb, n_k, n_irr = (4, 72, grid.nk_irr) if bilayer else (2, 36, grid.nk_irr)
    rng = np.random.default_rng(10)
    mat = (rng.standard_normal((n_k, nb, nb, 7)) + 1j * rng.standard_normal((n_k, nb, nb, 7))).astype(np.complex64)
    whole = _se(mat.copy(), nk=grid.nk, has_compressed_q_dimension=True)
    whole.unfold_irreducible_momenta(grid, frequencies=slice(2, 6))
    blocks = _se(mat.copy(), nk=grid.nk, has_compressed_q_dimension=True)
    for lo, hi in ((0, 3), (3, 3), (3, n_irr - 1), (n_irr - 1, n_irr)):
        blocks.unfold_irreducible_momenta(grid, frequencies=slice(2, 6), irreducible=slice(lo, hi))
    assert 4 < n_irr < n_k and np.array_equal(blocks.mat, whole.mat)


def test_unfold_irreducible_momenta_rejects_an_uncompressed_momentum_axis():
    """unfold_irreducible_momenta needs the compressed momentum axis."""
    with pytest.raises(ValueError):
        _se(mat_decompressed.copy(), nk=nk, has_compressed_q_dimension=False).unfold_irreducible_momenta(
            _rotated_grid()[0]
        )
