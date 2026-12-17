# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems

import os
from unittest.mock import MagicMock

import numpy as np
import pytest

from dgamore.lambda_ops import LambdaCorrection, MultiOrbitalLambdaCorrection
from dgamore.dga_logger import DgaLogger
from dgamore.four_point import FourPoint
from dgamore.local_four_point import LocalFourPoint
from dgamore.n_point_base import SpinChannel
import dgamore.config as config
import dgamore.brillouin_zone as bz

from tests.conftest import FAKE_MPI, p_orbital_hk, run_parallel


@pytest.fixture(autouse=True)
def _mock_config_logger(monkeypatch):
    """Every test sees a mocked config logger, since the matrix solver logs its residual on convergence, and no DMFT
    occupations unless it sets them, since they switch on the tail constraint of the matrix correction."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    monkeypatch.setattr(config.sys, "occ_dmft_per_ineq", [])


def load_four_point(lc_type: str, filename: str, channel: SpinChannel) -> FourPoint:
    return FourPoint.load(
        f"{os.path.dirname(os.path.abspath(__file__))}/test_data/lambda_correction/"
        + lc_type
        + "/"
        + filename
        + ".npy",
        channel,
        num_vn_dimensions=0,
        has_compressed_q_dimension=True,
        nq=(4, 4, 1),
    )


def load_local_four_point(lc_type: str, filename: str, channel: SpinChannel) -> LocalFourPoint:
    return LocalFourPoint.load(
        f"{os.path.dirname(os.path.abspath(__file__))}/test_data/lambda_correction/"
        + lc_type
        + "/"
        + filename
        + ".npy",
        channel,
        num_vn_dimensions=0,
    )


def test_lambda_correction_spch():
    """spch single lambda correction reproduces reference chi and lambdas; dens stalls at the divergence bound."""
    config.lattice.k_grid = bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    config.sys.beta = 12.5
    config.logger = MagicMock()

    def perform_lc(channel: SpinChannel):
        chi_r_before_lambda = load_four_point("spch", f"chi_phys_q_{channel.value}_before_lambda", channel)
        chi_r_loc = load_local_four_point("spch", f"chi_{channel.value}_loc", channel).to_full_niw_range()
        chi_r_loc_sum = chi_r_loc.mat.sum() / config.sys.beta
        return LambdaCorrection.perform_single(chi_r_before_lambda, chi_r_loc_sum)

    corrected_chi_dens, lambda_dens = perform_lc(SpinChannel.DENS)
    corrected_chi_magn, lambda_magn = perform_lc(SpinChannel.MAGN)

    reference_chi_dens = load_four_point("spch", "chi_phys_q_dens", SpinChannel.DENS)
    reference_chi_magn = load_four_point("spch", "chi_phys_q_magn", SpinChannel.MAGN)

    assert np.allclose(corrected_chi_dens.mat, reference_chi_dens.mat)
    assert np.allclose(corrected_chi_magn.mat, reference_chi_magn.mat)

    assert np.allclose(lambda_dens, -37.450340)
    assert np.allclose(lambda_magn, 4.328781)


def test_lambda_correction_sp():
    """sp-type single lambda correction (magn only) reproduces reference chi and lambda."""
    config.lattice.k_grid = bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    config.sys.beta = 12.5

    chi_dens_q_before_lambda = load_four_point(
        "sp", f"chi_phys_q_dens_before_lambda", SpinChannel.DENS
    ).to_full_niw_range()
    chi_phys_q_dens = load_four_point("sp", f"chi_phys_q_dens", SpinChannel.DENS).to_full_niw_range()
    assert np.allclose(chi_dens_q_before_lambda.mat, chi_phys_q_dens.mat)

    chi_dens_loc_sum = load_local_four_point("sp", f"chi_dens_loc", SpinChannel.DENS).to_full_niw_range().mat.sum()
    chi_magn_loc_sum = load_local_four_point("sp", f"chi_magn_loc", SpinChannel.MAGN).to_full_niw_range().mat.sum()

    chi_loc_sum = (
        chi_dens_loc_sum
        + chi_magn_loc_sum
        - 1.0 / 16 * (config.lattice.k_grid.irrk_count[:, None, None, None, None, None] * chi_phys_q_dens.mat).sum()
    )

    chi_magn_q_before_lambda = load_four_point("sp", f"chi_phys_q_magn_before_lambda", SpinChannel.MAGN)
    corrected_chi_magn, lambda_magn = LambdaCorrection.perform_single(
        chi_magn_q_before_lambda, chi_loc_sum / config.sys.beta
    )

    reference_chi_magn = load_four_point("sp", "chi_phys_q_magn", SpinChannel.MAGN)

    assert np.allclose(corrected_chi_magn.mat, reference_chi_magn.mat)

    assert np.allclose(lambda_magn, 4.281153)


@pytest.mark.parametrize("lc_type", ["sp", "spch"])
def test_lambda_correction_in_sde_sp(monkeypatch, lc_type):
    """LambdaCorrection.perform reproduces reference chi for both sp and spch types."""
    config.lattice.k_grid = bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    config.sys.beta = 12.5
    config.lambda_correction.type = lc_type
    config.output.output_path = f"{os.path.dirname(os.path.abspath(__file__))}/test_data/lambda_correction/{lc_type}"

    comm_mock = MagicMock(wraps=FAKE_MPI.COMM_WORLD)
    with monkeypatch.context() as mp:
        mp.setattr("mpi4py.MPI.COMM_WORLD", comm_mock)
        config.logger = DgaLogger(comm_mock, "./")

        chi_dens_q_before_lambda = load_four_point(lc_type, f"chi_phys_q_dens_before_lambda", SpinChannel.DENS)
        chi_magn_q_before_lambda = load_four_point(lc_type, f"chi_phys_q_magn_before_lambda", SpinChannel.MAGN)

        chi_magn_corrected = LambdaCorrection.perform(chi_magn_q_before_lambda, quiet=True)
        chi_dens_corrected = LambdaCorrection.perform(chi_dens_q_before_lambda, quiet=True)

        reference_chi_dens = load_four_point(lc_type, "chi_phys_q_dens", SpinChannel.DENS)
        reference_chi_magn = load_four_point(lc_type, "chi_phys_q_magn", SpinChannel.MAGN)

        assert np.allclose(chi_dens_corrected.mat, reference_chi_dens.mat)
        assert np.allclose(chi_magn_corrected.mat, reference_chi_magn.mat)

        if lc_type == "sp":
            assert np.allclose(chi_dens_corrected.mat, chi_dens_q_before_lambda.mat)


def test_find_lambda_warns_on_non_convergence():
    """find_lambda warns and returns a finite value when the target is unreachable within maxiter."""
    config.lattice.k_grid = bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    config.sys.beta = 12.5
    config.logger = MagicMock()

    n_irrk = config.lattice.k_grid.irrk_count.shape[0]
    chi = np.full((n_irrk, 5), 0.5, dtype=np.complex64)  # [irrk, w], finite -> lambda_start finite
    result = LambdaCorrection.find_lambda(chi, 1e6 + 0j, maxiter=1)  # unreachable target in one iteration

    assert np.isfinite(result)
    assert config.logger.warning.called


def _synthetic_chi_inv_qw(n_bands: int, nq: int, nw: int, seed: int = 0) -> np.ndarray:
    """Physically-structured inverse compound susceptibility: real-symmetric SPD with omega^2 growth (unique root)."""
    rng = np.random.default_rng(seed)
    no2 = n_bands**2
    w0 = nw // 2
    out = np.empty((nq, nw, no2, no2), dtype=np.complex128)
    for q in range(nq):
        a = rng.standard_normal((no2, no2))
        base = 0.5 * (a + a.T) + (no2 + 3.0) * np.eye(no2)
        for w in range(nw):
            out[q, w] = base + (1.5 * (w - w0)) ** 2 * np.eye(no2)
    return out


def _synthetic_chi_qw(n_bands: int, nq: int, nw: int, seed: int = 0) -> np.ndarray:
    """The per-block inverse of _synthetic_chi_inv_qw (same seed): the chi the resolvent-form calibration consumes."""
    return np.linalg.inv(_synthetic_chi_inv_qw(n_bands, nq, nw, seed))


def _on_site_mask(atoms: list[int]) -> np.ndarray:
    """The compound entries (12),(43) whose four orbitals sit on one atom, as find_lambda_matrix restricts them."""
    a = np.asarray(atoms)
    pair_atom = np.where(a[:, None] == a[None, :], a[:, None], -1).reshape(-1)
    return (pair_atom[:, None] == pair_atom[None, :]) & (pair_atom[:, None] >= 0)


def _exchange_even(lam: np.ndarray) -> np.ndarray:
    """The exchange-symmetric part of a mass, the component the derived constraints allow."""
    return 0.5 * (lam + MultiOrbitalLambdaCorrection._exchange(lam))


def test_exchange_is_the_four_index_reversal_and_an_involution():
    """The exchange map sends Lambda_1234 to Lambda_3412, the reversal of all four compound axes, and is an
    involution."""
    rng = np.random.default_rng(0)
    lam = rng.standard_normal((9, 9)) + 1j * rng.standard_normal((9, 9))

    ex = MultiOrbitalLambdaCorrection._exchange(lam)

    assert np.array_equal(ex.reshape(3, 3, 3, 3), lam.reshape(3, 3, 3, 3).transpose(3, 2, 1, 0))
    assert np.array_equal(MultiOrbitalLambdaCorrection._exchange(ex), lam)


@pytest.mark.parametrize(
    "n_bands, atoms, transforms, dim",
    [
        (1, [0], (), 1),
        (2, [0, 0], (), 10),
        (2, [0, 0], (np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),), 6),
        (4, [0, 0, 1, 1], (), 20),
    ],
)
def test_allowed_basis_dimensions_and_constraints(n_bands, atoms, transforms, dim):
    """The allowed masses are Hermitian, exchange-symmetric, on-site and invariant under the transforms; the basis
    is orthonormal under the real Frobenius product and has the measured dimension."""
    no2 = n_bands**2
    on_site = _on_site_mask(atoms)

    basis = MultiOrbitalLambdaCorrection._allowed_basis(no2, on_site, transforms)

    assert basis.shape == (no2 * no2, dim)
    assert np.allclose((basis.conj().T @ basis).real, np.eye(dim))
    for column in basis.T:
        lam = column.reshape(no2, no2)
        assert np.allclose(lam, lam.conj().T)
        assert np.allclose(lam, MultiOrbitalLambdaCorrection._exchange(lam))
        assert np.all(lam[~on_site] == 0.0)
        assert all(np.allclose(MultiOrbitalLambdaCorrection._transform(lam, u), lam) for u in transforms)


def test_transform_matches_the_full_bz_expansion_of_one_slice():
    """The orbital action on a mass is exactly the one the full-BZ expansion applies to a susceptibility slice."""
    rng = np.random.default_rng(3)
    u = np.linalg.qr(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))[0]
    lam = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    grid = MagicMock(
        is_auto=True,
        irrk_inv=np.zeros(1, dtype=int),
        _auto_us=u[None, None, None],
        _auto_sigmas=np.ones((1, 1, 1)),
        _auto_conjs=np.zeros((1, 1, 1), dtype=bool),
    )

    expected = MultiOrbitalLambdaCorrection._expand_compound_slice_to_full_bz(lam[None], grid)[0]

    assert np.allclose(MultiOrbitalLambdaCorrection._transform(lam, u), expected)


def test_find_lambda_matrix_recovers_planted_lambda():
    """The matrix Newton solver recovers a planted real-symmetric mass from the sum-rule target it generates."""
    beta, nq, nw, n_bands = 5.0, 6, 5, 2
    chi_inv_qw = _synthetic_chi_inv_qw(n_bands, nq, nw)
    no2 = n_bands**2
    a = np.random.default_rng(1).standard_normal((no2, no2))
    lambda_star = _exchange_even(0.3 * 0.5 * (a + a.T))
    s_r = np.linalg.inv(chi_inv_qw + lambda_star).sum(axis=(0, 1)).real / (beta * nq)

    lambda_found = MultiOrbitalLambdaCorrection.find_lambda_matrix(_synthetic_chi_qw(n_bands, nq, nw), s_r, beta, nq)

    assert np.allclose(lambda_found, lambda_star, atol=1e-4)


def test_find_lambda_matrix_solution_is_symmetric_feasible_and_off_diagonal():
    """The converged mass is real symmetric, genuinely matrix-valued, feasible, and zeroes the sum-rule residual."""
    beta, nq, nw, n_bands = 8.0, 5, 5, 2
    chi_inv_qw = _synthetic_chi_inv_qw(n_bands, nq, nw, seed=3)
    no2 = n_bands**2
    a = np.random.default_rng(4).standard_normal((no2, no2))
    lambda_star = _exchange_even(0.2 * 0.5 * (a + a.T))
    s_r = np.linalg.inv(chi_inv_qw + lambda_star).sum(axis=(0, 1)).real / (beta * nq)
    chi_qw = _synthetic_chi_qw(n_bands, nq, nw, seed=3)

    lam = MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_qw, s_r, beta, nq)

    assert np.allclose(lam, lam.conj().T) and np.allclose(lam, MultiOrbitalLambdaCorrection._exchange(lam))
    assert not np.allclose(lam, np.diag(np.diag(lam)))
    assert np.linalg.norm(MultiOrbitalLambdaCorrection.residual_and_jacobian(chi_qw, lam, s_r, beta, nq)[0]) < 1e-6
    assert MultiOrbitalLambdaCorrection._static_spectrum(chi_inv_qw, lam).min() > 0.0


def test_matrix_jacobian_is_negative_definite_on_allowed_subspace():
    """The reduced Newton Jacobian is negative definite: the sum-rule map is strictly monotone (unique root)."""
    beta, nq, nw, n_bands = 8.0, 5, 5, 2
    chi_qw = _synthetic_chi_qw(n_bands, nq, nw, seed=5)
    no2 = n_bands**2
    _, jac = MultiOrbitalLambdaCorrection.residual_and_jacobian(
        chi_qw, 0.5 * np.eye(no2), np.zeros((no2, no2)), beta, nq
    )
    basis = MultiOrbitalLambdaCorrection._allowed_basis(no2, np.ones((no2, no2), dtype=bool))
    hess = (basis.conj().T @ jac.reshape(no2 * no2, no2 * no2) @ basis).real

    assert float(np.linalg.eigvalsh(0.5 * (hess + hess.T)).max()) < 0.0


def test_find_lambda_matrix_recovers_complex_hermitian_mass():
    """Without a real orbital basis the mass is complex Hermitian: a planted allowed mass with an imaginary part is
    recovered from the complex sum-rule target it generates."""
    beta, nq, nw, no2 = 5.0, 6, 5, 4
    rng = np.random.default_rng(21)
    w0 = nw // 2
    chi_inv_qw = np.empty((nq, nw, no2, no2), dtype=np.complex128)
    for q in range(nq):
        a = rng.standard_normal((no2, no2)) + 1j * rng.standard_normal((no2, no2))
        base = _exchange_even(0.5 * (a + a.conj().T)) + (no2 + 3.0) * np.eye(no2)
        for w in range(nw):
            chi_inv_qw[q, w] = base + (1.5 * (w - w0)) ** 2 * np.eye(no2)
    basis = MultiOrbitalLambdaCorrection._allowed_basis(no2, np.ones((no2, no2), dtype=bool))
    r = rng.standard_normal((no2, no2)) + 1j * rng.standard_normal((no2, no2))
    lambda_star = 0.2 * (basis @ (basis.conj().T @ (0.5 * (r + r.conj().T)).reshape(-1)).real).reshape(no2, no2)
    s_r = np.linalg.inv(chi_inv_qw + lambda_star).sum(axis=(0, 1)) / (beta * nq)

    lam = MultiOrbitalLambdaCorrection.find_lambda_matrix(np.linalg.inv(chi_inv_qw), s_r, beta, nq)

    assert np.allclose(lam, lambda_star, atol=1e-4)
    assert np.abs(lambda_star.imag).max() > 1e-2


def test_find_lambda_matrix_converges_when_the_target_breaks_exchange():
    """A target with an exchange-odd part (not reachable by any allowed mass) is matched on the allowed components:
    no warning, an exchange-symmetric mass, and the same mass as for the target without the odd part."""
    beta, nq, nw, n_bands = 5.0, 6, 5, 2
    chi_inv_qw = _synthetic_chi_inv_qw(n_bands, nq, nw)
    a = np.random.default_rng(1).standard_normal((4, 4))
    s_r = np.linalg.inv(chi_inv_qw + _exchange_even(0.3 * 0.5 * (a + a.T))).sum(axis=(0, 1)).real / (beta * nq)
    odd = np.random.default_rng(2).standard_normal((4, 4))
    odd = 0.5 * (odd + odd.T)
    s_r_broken = s_r + 1e-3 * (odd - MultiOrbitalLambdaCorrection._exchange(odd))
    chi_qw = _synthetic_chi_qw(n_bands, nq, nw)

    lam_broken = MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_qw, s_r_broken, beta, nq)

    assert not config.logger.warning.called
    assert np.allclose(lam_broken, MultiOrbitalLambdaCorrection._exchange(lam_broken))
    assert np.allclose(lam_broken, MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_qw, s_r, beta, nq), atol=1e-10)


@pytest.mark.parametrize("maxiter", [5, None], ids=["out_of_iterations", "pinned_to_the_feasibility_boundary"])
def test_find_lambda_matrix_raises_instead_of_returning_an_unconverged_mass(maxiter):
    """A target above every feasible susceptibility sum leaves the Newton solver without a root: it raises."""
    beta, nq, nw, n_bands = 5.0, 6, 5, 2
    chi_qw = _synthetic_chi_qw(n_bands, nq, nw)
    s_r = 1e6 * np.eye(n_bands**2)  # far above any achievable susceptibility sum

    with pytest.raises(RuntimeError, match="did not converge"):
        MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_qw, s_r, beta, nq, maxiter=maxiter)


def test_find_lambda_matrix_logs_the_feasibility_bound_and_the_static_negative_eigenvalue_range():
    """Before the Newton search the bound and the range of negative static on-site eigenvalues are logged."""
    beta, lambda_star = 5.0, 5.0
    chi_qw = np.array([2.0, 0.5, -0.25], dtype=np.complex128).reshape(3, 1, 1, 1)  # one static pole past its bound 4
    s_r = (1.0 / (1.0 / chi_qw + lambda_star)).sum(axis=(0, 1)) / (beta * 3)

    lam = MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_qw, s_r, beta, 3)

    messages = [call.args[0] for call in config.logger.info.call_args_list]
    assert np.allclose(lam, lambda_star, atol=1e-6)
    assert any("feasibility bound 4.000000" in m and "0 to 1 negative eigenvalues" in m for m in messages)


def test_find_lambda_matrix_falls_back_to_lstsq_on_singular_hessian(monkeypatch):
    """When the Newton solve reports a singular Hessian the step is recovered by least squares (same root)."""
    beta, nq, nw, n_bands = 5.0, 6, 5, 2
    chi_inv_qw = _synthetic_chi_inv_qw(n_bands, nq, nw)
    no2 = n_bands**2
    lambda_star = 0.1 * np.eye(no2)
    s_r = np.linalg.inv(chi_inv_qw + lambda_star).sum(axis=(0, 1)).real / (beta * nq)

    with monkeypatch.context() as mp:
        mp.setattr(np.linalg, "solve", MagicMock(side_effect=np.linalg.LinAlgError("singular")))
        lam = MultiOrbitalLambdaCorrection.find_lambda_matrix(_synthetic_chi_qw(n_bands, nq, nw), s_r, beta, nq)

    assert np.allclose(lam, lambda_star, atol=1e-4)


def test_find_lambda_matrix_on_two_atoms_fits_only_the_on_site_blocks():
    """Two two-orbital atoms with a single-site target (zero between atoms): the planted on-site mass is recovered,
    the mass is zero between the atoms and the inter-atom local sums keep their lattice values."""
    beta, nq, nw, n_bands = 5.0, 4, 5, 4
    chi_inv_qw = _synthetic_chi_inv_qw(n_bands, nq, nw, seed=11)
    on_a, on_b = [0, 1, 4, 5], [10, 11, 14, 15]  # compound pairs (12) with 1, 2 on atom a = {0, 1} or b = {2, 3}
    on_site = np.zeros((16, 16), dtype=bool)
    on_site[np.ix_(on_a, on_a)] = on_site[np.ix_(on_b, on_b)] = True
    rng = np.random.default_rng(12)
    lambda_star = np.zeros((16, 16))
    for block in (on_a, on_b):
        a = rng.standard_normal((4, 4))
        lambda_star[np.ix_(block, block)] = 0.2 * 0.5 * (a + a.T)
    lambda_star = _exchange_even(lambda_star)
    lattice_sum = np.linalg.inv(chi_inv_qw + lambda_star).sum(axis=(0, 1)).real / (beta * nq)
    s_r = np.where(on_site, lattice_sum, 0.0)

    # converged past the default tolerance: here the mass error is ~500 times the residual
    lam = MultiOrbitalLambdaCorrection.find_lambda_matrix(
        _synthetic_chi_qw(n_bands, nq, nw, seed=11), s_r, beta, nq, atoms=[0, 0, 1, 1], eps=1e-10
    )

    assert np.allclose(lam, lambda_star, atol=1e-4)
    assert np.all(lam[~on_site] == 0.0)
    corrected_sum = np.linalg.inv(chi_inv_qw + lam).sum(axis=(0, 1)).real / (beta * nq)
    assert np.abs(lattice_sum[~on_site]).max() > 1e-3
    assert np.allclose(corrected_sum[~on_site], lattice_sum[~on_site], atol=1e-6)


def test_find_lambda_matrix_on_one_atom_is_unchanged_by_the_atom_map():
    """All orbitals on one atom fit every component: the same mass, bit for bit, as without an atom map."""
    beta, nq, nw, n_bands = 5.0, 6, 5, 2
    chi_inv_qw = _synthetic_chi_inv_qw(n_bands, nq, nw)
    a = np.random.default_rng(1).standard_normal((4, 4))
    s_r = np.linalg.inv(chi_inv_qw + 0.3 * 0.5 * (a + a.T)).sum(axis=(0, 1)).real / (beta * nq)
    chi_qw = _synthetic_chi_qw(n_bands, nq, nw)

    lam_one_atom = MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_qw, s_r, beta, nq, atoms=[0, 0])

    assert np.array_equal(lam_one_atom, MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_qw, s_r, beta, nq))


def test_tail_coefficient_is_the_occupation_difference_for_a_diagonal_rho():
    """For a diagonal density matrix the tail coefficient is diagonal with n_2 - n_1 on the pair (12)."""
    c = MultiOrbitalLambdaCorrection._tail_coefficient(np.diag([0.6, 0.4]).astype(np.complex128))

    assert np.allclose(c, np.diag([0.0, -0.2, 0.2, 0.0]))


def test_tail_coefficient_merges_occupations_within_the_tolerance():
    """Occupations closer than the degeneracy tolerance count as equal, so no inter-orbital pair is polarized."""
    rho = np.diag([0.5, 0.5 + 5e-5]).astype(np.complex128)

    assert np.allclose(MultiOrbitalLambdaCorrection._tail_coefficient(rho), 0.0)


@pytest.mark.parametrize("split", [2.07e-4, 3e-3])
def test_tail_coefficient_treats_qmc_level_splits_as_degenerate(split):
    """Occupation splits at the QMC noise of DMFT data (a few 1e-4, here the two-band test fixture's 2.07e-4) do not
    switch the tail constraint on."""
    rho = np.diag([0.45, 0.45 + split]).astype(np.complex128)

    assert np.allclose(MultiOrbitalLambdaCorrection._tail_coefficient(rho), 0.0)


def test_tail_coefficient_is_covariant_under_the_site_transforms(monkeypatch):
    """For a complex site unitary, the tail coefficient built from the group-averaged density matrix is invariant under
    the orbital action on compound matrices, so the tail constraint is compatible with the site group."""
    angle = 2.0 * np.pi / 3.0
    generator = np.array([[0.0, 1.0 - 1.0j], [1.0 + 1.0j, 0.0]]) / np.sqrt(2.0)
    u = np.cos(angle) * np.eye(2) + 1j * np.sin(angle) * generator
    group = [np.eye(2, dtype=np.complex128), u, u @ u]
    monkeypatch.setattr(config.dmft, "ineq_ordering", [1])
    monkeypatch.setattr(config.sys, "occ_dmft_per_ineq", [np.array([[0.6, 0.1], [0.1, 0.4]])])

    tail = MultiOrbitalLambdaCorrection._tail_coefficient(MultiOrbitalLambdaCorrection._local_density_matrix(group))

    assert np.abs(tail).max() > 1e-2
    assert all(np.allclose(MultiOrbitalLambdaCorrection._transform(tail, g), tail) for g in group)


def test_allowed_basis_memory_stays_linear_in_the_constraint_rows():
    """The null space comes from a thin SVD: the peak allocation stays near the size of the constraint matrix instead
    of its square."""
    import tracemalloc

    u = np.linalg.qr(np.random.default_rng(5).standard_normal((3, 3)))[0].astype(np.complex128)
    tracemalloc.start()
    MultiOrbitalLambdaCorrection._allowed_basis(9, np.ones((9, 9), dtype=bool), [u] * 8)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    assert peak < 8e6  # constraint matrix 1620 x 81 doubles is 1 MB; the square of its rows would be 21 MB


def test_find_lambda_matrix_lifts_a_pole_that_couples_into_the_polarized_sector():
    """A static pole in a liftable pair that couples into the polarized sector needs a larger start than the fixed
    shift: the start is enlarged until feasible and the planted mass is recovered instead of raising."""
    chi_inv = np.diag([-1.0, 0.1, 0.1, 2.0]).astype(np.complex128)
    chi_inv[0, 1] = chi_inv[1, 0] = chi_inv[0, 2] = chi_inv[2, 0] = 0.5
    tail = MultiOrbitalLambdaCorrection._tail_coefficient(np.diag([0.6, 0.4]).astype(np.complex128))
    lambda_star = np.diag([10.0, 0.0, 0.0, 10.0]).astype(np.complex128)
    s_r = np.linalg.inv(chi_inv + lambda_star) / 5.0

    lam = MultiOrbitalLambdaCorrection.find_lambda_matrix(np.linalg.inv(chi_inv)[None, None], s_r, 5.0, 1, tail=tail)

    assert np.allclose(lam, lambda_star, atol=1e-4)


def test_allowed_basis_with_tail_has_no_polarized_entries():
    """With split occupations the masses linking two polarized pairs (01), (10) are excluded; with equal occupations
    they are allowed again."""
    on_site = np.ones((4, 4), dtype=bool)
    tail = MultiOrbitalLambdaCorrection._tail_coefficient(np.diag([0.6, 0.4]).astype(np.complex128))

    basis = MultiOrbitalLambdaCorrection._allowed_basis(4, on_site, tail=tail)

    assert basis.shape[1] == 7
    assert np.allclose(basis.reshape(4, 4, -1)[np.ix_([1, 2], [1, 2])], 0.0)
    degenerate = MultiOrbitalLambdaCorrection._tail_coefficient(np.diag([0.5, 0.5]).astype(np.complex128))
    assert MultiOrbitalLambdaCorrection._allowed_basis(4, on_site, tail=degenerate).shape[1] == 10


def test_find_lambda_matrix_with_tail_keeps_the_tail():
    """The converged mass leaves the 1/(iw)^2 moment unchanged (C Lambda C = 0) and recovers a planted mass of the
    constrained form."""
    beta, nq, nw, n_bands = 5.0, 6, 5, 2
    chi_inv_qw = _synthetic_chi_inv_qw(n_bands, nq, nw)
    tail = MultiOrbitalLambdaCorrection._tail_coefficient(np.diag([0.6, 0.4]).astype(np.complex128))
    basis = MultiOrbitalLambdaCorrection._allowed_basis(4, np.ones((4, 4), dtype=bool), tail=tail)
    a = np.random.default_rng(1).standard_normal((4, 4))
    lambda_star = 0.3 * (basis @ (basis.conj().T @ (0.5 * (a + a.T)).reshape(-1)).real).reshape(4, 4)
    s_r = np.linalg.inv(chi_inv_qw + lambda_star).sum(axis=(0, 1)) / (beta * nq)

    lam = MultiOrbitalLambdaCorrection.find_lambda_matrix(_synthetic_chi_qw(n_bands, nq, nw), s_r, beta, nq, tail=tail)

    assert np.allclose(tail @ lam @ tail, 0.0, atol=1e-12)
    assert np.allclose(lam, lambda_star, atol=1e-4)


def test_find_lambda_matrix_raises_when_the_polarized_sector_has_a_static_pole():
    """A static pole living only in the polarized pairs (01), (10) is out of reach once the tail is kept."""
    chi_inv = np.diag([2.0, -1.0, -1.0, 2.0]).astype(np.complex128)
    tail = MultiOrbitalLambdaCorrection._tail_coefficient(np.diag([0.6, 0.4]).astype(np.complex128))

    with pytest.raises(ValueError, match="polarized"):
        MultiOrbitalLambdaCorrection.find_lambda_matrix(
            np.linalg.inv(chi_inv)[None, None], np.zeros((4, 4)), 5.0, 1, tail=tail
        )


def test_local_density_matrix_stacks_the_ineq_blocks_along_the_ordering(monkeypatch):
    """The local density matrix is block diagonal along the ineq ordering; without occupations there is none."""
    monkeypatch.setattr(config.dmft, "ineq_ordering", [2, 1])
    monkeypatch.setattr(config.dmft, "n_bands_per_ineq", [2, 1])
    monkeypatch.setattr(config.sys, "occ_dmft_per_ineq", [np.diag([0.6, 0.4]), np.array([[0.9]])])

    rho = MultiOrbitalLambdaCorrection._local_density_matrix([])

    assert np.allclose(rho, np.diag([0.9, 0.6, 0.4]))
    monkeypatch.setattr(config.sys, "occ_dmft_per_ineq", [])
    assert MultiOrbitalLambdaCorrection._local_density_matrix([]) is None


def test_multiorbital_perform_single_keeps_the_tail_for_split_occupations(monkeypatch):
    """With split DMFT occupations the object path drops every mass entry between the polarized pairs."""
    monkeypatch.setattr(config.sys, "beta", 8.0)
    monkeypatch.setattr(config.sys, "n_bands", 2)
    monkeypatch.setattr(config.dmft, "ineq_ordering", [1])
    monkeypatch.setattr(config.dmft, "n_bands_per_ineq", [2])
    monkeypatch.setattr(config.sys, "occ_dmft_per_ineq", [np.diag([1.2, 0.8]).astype(np.complex128)])
    chi = _multiorbital_chi_fourpoint(2, (4, 4, 1), 3, seed=7)
    q_grid = config.lattice.k_grid
    chi_inv_qw = np.linalg.inv(chi.copy().map_to_full_bz(q_grid).to_compound_indices().mat.astype(np.complex128))
    s_r = np.linalg.inv(chi_inv_qw + 0.1 * np.eye(4)).sum(axis=(0, 1)) / (8.0 * q_grid.nk_tot)

    _, lam = MultiOrbitalLambdaCorrection.perform_single(chi.copy(), s_r)

    assert np.allclose(lam[np.ix_([1, 2], [1, 2])], 0.0, atol=1e-12)


def test_find_lambda_matrix_ignores_a_static_pole_between_the_atoms():
    """A soft mode on both atoms that leaks into the pairs between them makes the inter-atom block of chi^-1 negative,
    which no on-site mass changes; the feasibility is judged on the on-site pairs alone (all the interaction contracts),
    so the planted on-site mass is recovered instead of raising."""
    mode = np.array([1.0, 0.5, 0.5, 1.0])  # pairs (00), (01), (10), (11) of the atoms {0}, {1}
    chi = np.eye(4) + (-0.05 - 1.0) * np.outer(mode, mode) / (mode @ mode)  # static eigenvalue -0.05 along the mode
    on_site = [0, 3]
    assert np.linalg.eigvalsh(np.linalg.inv(chi)[np.ix_([1, 2], [1, 2])]).min() < -3.0
    lambda_star = np.diag([0.3, 0.0, 0.0, 0.7]).astype(np.complex128)
    corrected = np.linalg.inv(np.linalg.inv(chi[np.ix_(on_site, on_site)]) + lambda_star[np.ix_(on_site, on_site)])
    s_r = np.zeros((4, 4), dtype=np.complex128)
    s_r[np.ix_(on_site, on_site)] = np.diag(np.diag(corrected)) / 5.0

    lam = MultiOrbitalLambdaCorrection.find_lambda_matrix(
        chi.astype(np.complex128)[None, None], s_r, 5.0, 1, atoms=[0, 1]
    )

    assert np.allclose(lam, lambda_star, atol=1e-6)


def _fold_toy(target: float) -> tuple[np.ndarray, np.ndarray]:
    """One band, one momentum, w in (-1, 0, 1): a static susceptibility -1 (a crossed static pole) and a complex pair
    at w = +-1. Its corrected sum rises from zero mass to a maximum near 0.25 and decreases again towards the pole."""
    z = -0.48 + 0.98j
    return np.array([1 / np.conj(z), -1.0, 1 / z]).reshape(1, 3, 1, 1), np.array([[target]], dtype=np.complex128)


def _toy_sum(chi_qw: np.ndarray, lam: float) -> float:
    return float((1.0 / (1.0 / chi_qw[0, :, 0, 0] + lam)).sum().real)


def test_find_lambda_matrix_without_positivity_continues_past_a_fold():
    """Without positivity the solve starts at zero mass. The Newton direction there points to the side whose sum folds
    below the target, so only the continuation reaches the root behind the start, and the static eigenvalue keeps its
    negative sign."""
    chi_qw, s_r = _fold_toy(-1.77)
    slope = (_toy_sum(chi_qw, 1e-6) - _toy_sum(chi_qw, -1e-6)) / 2e-6
    assert slope * (-1.77 - _toy_sum(chi_qw, 0.0)) > 0.0  # Newton from zero heads for a positive mass
    assert max(_toy_sum(chi_qw, lam) for lam in np.linspace(0.0, 0.99, 1000)) < -1.77  # where no root is

    lam = MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_qw, s_r, 1.0, 1, positive=False)

    assert np.isclose(lam[0, 0].real, -0.27841, atol=1e-4) and abs(_toy_sum(chi_qw, lam[0, 0].real) + 1.77) < 1e-6
    assert -1.0 + lam[0, 0].real < 0.0
    with pytest.raises(RuntimeError, match="did not converge"):  # no root above the feasibility bound
        MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_qw, s_r, 1.0, 1)


def test_find_lambda_matrix_without_positivity_raises_when_no_root_keeps_the_inertia():
    """A target above every sum that keeps the static sign leaves both orientations of the continuation without a
    root: it raises and says how far the continuation got."""
    chi_qw, s_r = _fold_toy(5.0)

    with pytest.raises(RuntimeError, match="did not converge.*continuation from zero mass reached t = "):
        MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_qw, s_r, 1.0, 1, positive=False)


def test_find_lambda_matrix_without_positivity_finds_the_positive_root_of_a_positive_susceptibility():
    """For a positive definite static susceptibility the kept inertia is positivity: the continuation from zero mass
    recovers the planted mass the positive solve finds."""
    beta, nq, nw, n_bands = 5.0, 6, 5, 2
    chi_inv_qw = _synthetic_chi_inv_qw(n_bands, nq, nw)
    a = np.random.default_rng(1).standard_normal((n_bands**2, n_bands**2))
    lambda_star = _exchange_even(0.3 * 0.5 * (a + a.T))
    s_r = np.linalg.inv(chi_inv_qw + lambda_star).sum(axis=(0, 1)).real / (beta * nq)
    chi_qw = _synthetic_chi_qw(n_bands, nq, nw)

    lam = MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_qw, s_r, beta, nq, positive=False)

    assert np.allclose(lam, lambda_star, atol=1e-4)
    assert np.allclose(lam, MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_qw, s_r, beta, nq), atol=1e-4)


def test_residual_on_the_on_site_pairs_is_the_block_of_the_full_residual():
    """With the mass on the on-site pairs of two atoms, the residual and Jacobian of the susceptibility cut to those
    pairs (the pairs of both atoms together, the block between them kept), as find_lambda_matrix cuts it once per
    solve, are the on-site blocks of the uncut ones."""
    beta, nq, nw = 5.0, 6, 3
    chi_qw = _synthetic_chi_qw(4, nq, nw, seed=3)
    rng = np.random.default_rng(4)
    pair_atom = np.where(np.array([0, 0, 1, 1])[:, None] == np.array([0, 0, 1, 1])[None, :], [0, 0, 1, 1], -1).ravel()
    pairs = np.flatnonzero(pair_atom >= 0)
    on_site = (pair_atom[:, None] == pair_atom[None, :]) & (pair_atom[:, None] >= 0)
    a = rng.standard_normal((16, 16))
    lam = np.where(on_site, 0.2 * (a + a.T), 0.0).astype(np.complex128)
    s_r = rng.standard_normal((16, 16)) + 0j
    cut = np.ix_(pairs, pairs)

    g, jac = MultiOrbitalLambdaCorrection.residual_and_jacobian(chi_qw, lam, s_r, beta, nq)
    g_cut, jac_cut = MultiOrbitalLambdaCorrection.residual_and_jacobian(
        chi_qw[:, :, pairs[:, None], pairs[None, :]], lam[cut], s_r[cut], beta, nq
    )

    assert np.allclose(g_cut, g[cut], atol=1e-13)
    assert np.allclose(jac_cut, jac[np.ix_(pairs, pairs, pairs, pairs)], atol=1e-13)


def _evaluations() -> int:
    """The sum-rule evaluation count of the last converged matrix solve, from its log line."""
    message = [c.args[0] for c in config.logger.info.call_args_list if "converged after" in c.args[0]][-1]
    return int(message.split("converged after ")[1].split()[0])


@pytest.mark.parametrize("positive", [True, False])
def test_warm_start_lands_on_the_cold_root_of_a_positive_susceptibility(positive):
    """Where the kept inertia is positive definite the root is unique: the solve of a perturbed susceptibility from the
    previous mass finds the root of the cold start, in fewer evaluations, for either start."""
    beta, nq, nw, n_bands = 5.0, 6, 5, 2
    a = np.random.default_rng(1).standard_normal((n_bands**2, n_bands**2))
    lambda_star = _exchange_even(0.3 * 0.5 * (a + a.T))
    chi_inv_qw = _synthetic_chi_inv_qw(n_bands, nq, nw)
    s_r = np.linalg.inv(chi_inv_qw + lambda_star).sum(axis=(0, 1)).real / (beta * nq)
    warm = {}
    MultiOrbitalLambdaCorrection.find_lambda_matrix(
        np.linalg.inv(chi_inv_qw), s_r, beta, nq, positive=positive, warm=warm
    )
    chi_next = np.linalg.inv(chi_inv_qw + 0.02 * np.eye(n_bands**2))

    cold = MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_next, s_r, beta, nq, positive=positive)
    cold_evaluations = _evaluations()
    lam = MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_next, s_r, beta, nq, positive=positive, warm=warm)

    assert np.allclose(lam, cold, atol=1e-5)  # both within the residual tolerance of the one root
    assert _evaluations() < cold_evaluations
    assert "(Newton from the previous mass)" in config.logger.info.call_args_list[-1].args[0]
    assert np.array_equal(warm["mass"], lam)


def test_warm_start_with_indefinite_inertia_runs_the_cold_continuation():
    """Where the kept inertia is indefinite the roots are not unique, so a warm state changes nothing: the solve runs
    the continuation from zero mass and returns its root bit for bit."""
    chi_qw, s_r = _fold_toy(-1.77)
    cold = MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_qw, s_r, 1.0, 1, positive=False)
    warm = {"mass": -cold}  # an admissible wrong start

    lam = MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_qw, s_r, 1.0, 1, positive=False, warm=warm)

    assert np.array_equal(lam, cold)
    assert "(continuation)" in config.logger.info.call_args_list[-1].args[0]
    assert np.array_equal(warm["mass"], cold)


def test_multiorbital_perform_single_matches_single_band_for_magn():
    """For the cleanly-converging magnetic channel the No=1 matrix correction equals the scalar LambdaCorrection."""
    config.lattice.k_grid = bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    config.sys.beta = 12.5
    config.sys.n_bands = 1

    chi_before = load_four_point("spch", "chi_phys_q_magn_before_lambda", SpinChannel.MAGN)
    chi_loc = load_local_four_point("spch", "chi_magn_loc", SpinChannel.MAGN).to_full_niw_range()
    s_r = np.array([[chi_loc.mat.sum() / config.sys.beta]], dtype=np.complex128)

    corrected, lambda_mat = MultiOrbitalLambdaCorrection.perform_single(chi_before.copy(), s_r)
    ref_chi, _ = LambdaCorrection.perform_single(chi_before.copy(), chi_loc.mat.sum() / config.sys.beta)

    assert np.allclose(lambda_mat[0, 0], 4.328781, atol=1e-4)
    assert np.allclose(corrected.mat, ref_chi.mat, atol=1e-4)


@pytest.mark.parametrize("channel", [SpinChannel.DENS, SpinChannel.MAGN])
def test_multiorbital_perform_single_satisfies_sum_rule(channel):
    """The corrected chi's full-BZ sum matches the local target for both channels, including density (scalar stalls)."""
    config.lattice.k_grid = bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    config.sys.beta = 12.5
    config.sys.n_bands = 1

    chi_before = load_four_point("spch", f"chi_phys_q_{channel.value}_before_lambda", channel)
    chi_loc = load_local_four_point("spch", f"chi_{channel.value}_loc", channel).to_full_niw_range()
    s_r = np.array([[chi_loc.mat.sum() / config.sys.beta]], dtype=np.complex128)

    corrected, _ = MultiOrbitalLambdaCorrection.perform_single(chi_before.copy(), s_r)

    q_grid = config.lattice.k_grid
    lhs = corrected.to_full_niw_range().map_to_full_bz(q_grid).mat.sum() / (config.sys.beta * q_grid.nk_tot)
    assert np.allclose(lhs, s_r[0, 0], atol=1e-6)


def _multiorbital_chi_fourpoint(n_bands: int, nq_grid: tuple, nw_half: int, seed: int) -> FourPoint:
    """Physical two-index-per-leg chi^q on the IBZ: real-symmetric SPD compound inverse with omega^2 growth."""
    config.lattice.k_grid = bz.KGrid(nk=nq_grid, symmetries=bz.two_dimensional_square_symmetries())
    rng = np.random.default_rng(seed)
    n_irr = config.lattice.k_grid.irrk_count.shape[0]
    no2, nw = n_bands**2, 2 * nw_half + 1
    mat = np.empty((n_irr, n_bands, n_bands, n_bands, n_bands, nw), dtype=np.complex128)
    for q in range(n_irr):
        a = rng.standard_normal((no2, no2))
        base = 0.5 * (a + a.T) + (no2 + 3.0) * np.eye(no2)
        for w in range(nw):
            chi_comp = np.linalg.inv(base + (1.5 * (w - nw_half)) ** 2 * np.eye(no2))  # chi = (chi^-1)^-1
            mat[q, ..., w] = chi_comp.reshape(n_bands, n_bands, n_bands, n_bands).transpose(0, 1, 3, 2)
    return FourPoint(
        mat, SpinChannel.DENS, nq=nq_grid, num_wn_dimensions=1, num_vn_dimensions=0, has_compressed_q_dimension=True
    )


def test_multiorbital_perform_single_recovers_matrix_mass_and_sum_rule():
    """The two-band object path recovers a planted matrix mass and its corrected chi satisfies the full-BZ sum rule."""
    config.sys.beta = 8.0
    config.sys.n_bands = 2
    chi = _multiorbital_chi_fourpoint(2, (4, 4, 1), 3, seed=7)
    q_grid = config.lattice.k_grid
    no2 = 4
    a = np.random.default_rng(9).standard_normal((no2, no2))
    lambda_star = _exchange_even(0.2 * 0.5 * (a + a.T))
    chi_inv_qw = np.linalg.inv(chi.copy().map_to_full_bz(q_grid).to_compound_indices().mat.astype(np.complex128))
    s_r = np.linalg.inv(chi_inv_qw + lambda_star).sum(axis=(0, 1)).real / (config.sys.beta * q_grid.nk_tot)

    corrected, lambda_found = MultiOrbitalLambdaCorrection.perform_single(chi.copy(), s_r)

    assert np.allclose(lambda_found, lambda_star, atol=1e-4)
    lhs = corrected.to_full_niw_range().map_to_full_bz(q_grid).to_compound_indices().mat.astype(np.complex128).sum(
        axis=(0, 1)
    ) / (config.sys.beta * q_grid.nk_tot)
    assert np.allclose(lhs, s_r, atol=1e-5)


def test_multiorbital_perform_single_takes_the_atoms_from_the_ineq_ordering(monkeypatch):
    """Two one-orbital atoms of one inequivalent type: the planted on-site mass is recovered against a target that is
    zero between the atoms, and the pairs (01), (10) and the (00)-(11) entries carry no mass."""
    monkeypatch.setattr(MultiOrbitalLambdaCorrection, "_EPS", 1e-10)  # recovery past the default residual tolerance
    config.sys.beta = 8.0
    config.sys.n_bands = 2
    config.dmft.ineq_ordering, config.dmft.n_bands_per_ineq = [1, 1], [1]
    chi = _multiorbital_chi_fourpoint(2, (4, 4, 1), 3, seed=7)
    q_grid = config.lattice.k_grid
    lambda_star = np.diag([0.15, 0.0, 0.0, -0.1])
    chi_inv_qw = np.linalg.inv(chi.copy().map_to_full_bz(q_grid).to_compound_indices().mat.astype(np.complex128))
    lattice_sum = np.linalg.inv(chi_inv_qw + lambda_star).sum(axis=(0, 1)).real / (config.sys.beta * q_grid.nk_tot)
    s_r = np.zeros((4, 4))
    s_r[0, 0], s_r[3, 3] = lattice_sum[0, 0], lattice_sum[3, 3]

    _, lambda_found = MultiOrbitalLambdaCorrection.perform_single(chi.copy(), s_r)

    assert np.allclose(lambda_found, lambda_star, atol=1e-4)
    assert np.all(lambda_found[[1, 2]] == 0.0) and np.all(lambda_found[:, [1, 2]] == 0.0)
    assert lambda_found[0, 3] == 0.0 and lambda_found[3, 0] == 0.0


def test_multiorbital_perform_loads_target_writes_lambda_and_corrects(tmp_path):
    """perform loads the channel's local target, corrects chi and appends ||Lambda|| to the lambda file."""
    import shutil

    config.lattice.k_grid = bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    config.sys.beta = 12.5
    config.sys.n_bands = 1
    config.logger = MagicMock()
    src = f"{os.path.dirname(os.path.abspath(__file__))}/test_data/lambda_correction/spch"
    shutil.copy(f"{src}/chi_magn_loc.npy", tmp_path / "chi_magn_loc.npy")
    config.output.output_path = str(tmp_path)

    chi_before = load_four_point("spch", "chi_phys_q_magn_before_lambda", SpinChannel.MAGN)
    corrected, mass = MultiOrbitalLambdaCorrection.perform(chi_before, quiet=False)

    assert corrected.channel == SpinChannel.MAGN and mass.channel == SpinChannel.MAGN
    lambda_file = tmp_path / "lambda_trial.txt"
    assert lambda_file.exists()
    assert "lambda_magn_fro" in lambda_file.read_text()


def test_multiorbital_perform_type_sp_returns_the_density_channel_unchanged(monkeypatch):
    """With type 'sp' the density susceptibility passes through uncorrected, with nothing loaded for it."""
    config.lambda_correction.type = "sp"
    chi = _multiorbital_chi_fourpoint(2, (4, 4, 1), 2, seed=1)
    before = chi.mat.copy()
    load = MagicMock()

    with monkeypatch.context() as mp:
        mp.setattr(LocalFourPoint, "load", load)
        result, mass = MultiOrbitalLambdaCorrection.perform(chi)

    assert result is chi and np.array_equal(result.mat, before) and mass is None
    load.assert_not_called()


def test_multiorbital_perform_type_sp_matches_the_single_band_sp_reference():
    """For one band the 'sp' matrix correction reproduces the scalar 'sp' reference of the magnetic channel."""
    config.lattice.k_grid = bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    config.sys.beta = 12.5
    config.sys.n_bands = 1
    config.lambda_correction.type = "sp"
    config.output.output_path = f"{os.path.dirname(os.path.abspath(__file__))}/test_data/lambda_correction/sp"

    chi_before = load_four_point("sp", "chi_phys_q_magn_before_lambda", SpinChannel.MAGN)
    corrected, _ = MultiOrbitalLambdaCorrection.perform(chi_before, quiet=True)

    assert np.allclose(corrected.mat, load_four_point("sp", "chi_phys_q_magn", SpinChannel.MAGN).mat, atol=1e-4)


def _local_chi_with_sum(s_r: np.ndarray, channel: SpinChannel, beta: float) -> LocalFourPoint:
    """A static-only local susceptibility whose frequency sum over beta is the compound matrix s_r."""
    n_bands = int(round(np.sqrt(s_r.shape[0])))
    mat = (beta * s_r).reshape(n_bands, n_bands, n_bands, n_bands).transpose(0, 1, 3, 2)[..., None]
    return LocalFourPoint(mat.astype(np.complex128), channel, num_wn_dimensions=1, num_vn_dimensions=0)


def test_multiorbital_perform_type_sp_takes_up_the_sum_rule_residual_of_the_density_channel(monkeypatch):
    """With type 'sp' the magnetic target takes up the sum-rule residual of the uncorrected density susceptibility."""
    beta = config.sys.beta = 8.0
    config.sys.n_bands = 2
    config.lambda_correction.type = "sp"
    chi_dens = _multiorbital_chi_fourpoint(2, (4, 4, 1), 3, seed=8)
    chi_magn = _multiorbital_chi_fourpoint(2, (4, 4, 1), 3, seed=7).set_channel(SpinChannel.MAGN)
    q_grid = config.lattice.k_grid
    a = np.random.default_rng(9).standard_normal((4, 4))
    lambda_star, offset = _exchange_even(0.2 * 0.5 * (a + a.T)), _exchange_even(0.01 * (a @ a.T))

    def lattice_sum(chi: FourPoint, mass: np.ndarray) -> np.ndarray:
        chi_inv = np.linalg.inv(chi.copy().map_to_full_bz(q_grid).to_compound_indices().mat.astype(np.complex128))
        return np.linalg.inv(chi_inv + mass).sum(axis=(0, 1)) / (beta * q_grid.nk_tot)

    targets = {
        SpinChannel.DENS: lattice_sum(chi_dens, np.zeros((4, 4))) + offset,
        SpinChannel.MAGN: lattice_sum(chi_magn, lambda_star) - offset,
    }
    expected = np.linalg.inv(np.linalg.inv(chi_magn.copy().to_compound_indices().mat) + lambda_star)

    with monkeypatch.context() as mp:
        local = MagicMock(side_effect=lambda path, channel, **kw: _local_chi_with_sum(targets[channel], channel, beta))
        mp.setattr(LocalFourPoint, "load", local)
        mp.setattr(FourPoint, "load", MagicMock(return_value=chi_dens.copy()))
        corrected, mass = MultiOrbitalLambdaCorrection.perform(chi_magn, quiet=True)

    assert np.allclose(corrected.to_full_niw_range().to_compound_indices().mat, expected, atol=1e-5)
    # the mass in the layout of an interaction: compound rows (o1 o2), columns (o4 o3)
    assert np.allclose(mass.mat.transpose(0, 1, 3, 2).reshape(4, 4), lambda_star, atol=1e-4)


def test_multiorbital_perform_raises_on_unknown_type():
    """MultiOrbitalLambdaCorrection.perform rejects a lambda-correction type that is neither 'spch' nor 'sp'."""
    config.lambda_correction.type = "bogus"
    with pytest.raises(ValueError, match="'spch' or 'sp'"):
        MultiOrbitalLambdaCorrection.perform(_multiorbital_chi_fourpoint(2, (4, 4, 1), 2, seed=1))


def test_density_diagonal_sum_reduces_to_frequency_sum_for_q_constant_chi():
    """C_{r;a} = (1/(beta N_q)) sum_qw chi_aaaa reduces to (1/beta) sum_w chi_aaaa when chi is momentum-constant (real
    and even in omega, so chi(-w) = chi(w)^dagger as for a susceptibility)."""
    config.lattice.k_grid = bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    config.sys.beta = 5.0
    n_irr, nw, n_bands = config.lattice.k_grid.irrk_count.shape[0], 5, 2
    single_q = np.random.default_rng(3).standard_normal((n_bands, n_bands, n_bands, n_bands, nw)) + 0.5
    single_q = 0.5 * (single_q + single_q[..., ::-1])
    mat = np.broadcast_to(single_q, (n_irr, *single_q.shape)).astype(np.complex128).copy()
    chi = FourPoint(
        mat, SpinChannel.DENS, nq=(4, 4, 1), num_wn_dimensions=1, num_vn_dimensions=0, has_compressed_q_dimension=True
    )

    result = MultiOrbitalLambdaCorrection._density_diagonal_sum(chi)

    expected = np.array([single_q[a, a, a, a, :].sum() for a in range(n_bands)]) / config.sys.beta
    assert np.allclose(result, expected, atol=1e-5)


def test_log_pauli_diagnostic_logs_largest_diagonal_deviation(monkeypatch):
    """The Pauli diagnostic logs only the largest-magnitude diagonal deviation 1/2(C_d+C_m)_1 - n/2(1-n/2), one line."""
    config.sys.beta = 5.0
    config.sys.n_bands = 2
    config.dmft.ineq_ordering = [1]
    config.dmft.n_bands_per_ineq = [2]
    config.sys.occ_dmft_per_ineq = [np.diag([0.8, 1.2]).astype(np.complex128)]
    config.output.output_path = "/run/dir"
    config.logger = MagicMock()

    chi_magn = _multiorbital_chi_fourpoint(2, (4, 4, 1), 2, seed=1)
    chi_dens = _multiorbital_chi_fourpoint(2, (4, 4, 1), 2, seed=2)
    c_d = MultiOrbitalLambdaCorrection._density_diagonal_sum(chi_dens)
    c_m = MultiOrbitalLambdaCorrection._density_diagonal_sum(chi_magn)

    with monkeypatch.context() as mp:
        mp.setattr("dgamore.lambda_ops.os.path.exists", MagicMock(return_value=True))
        mp.setattr(FourPoint, "load", MagicMock(return_value=chi_dens))
        MultiOrbitalLambdaCorrection._log_pauli_diagnostic(chi_magn)

    deviations = [0.5 * (c_d[a] + c_m[a]) - 0.5 * occ * (1.0 - 0.5 * occ) for a, occ in enumerate((0.8, 1.2))]
    worst = max(deviations, key=abs)
    assert config.logger.info.call_count == 1
    assert f"{worst:+.6e}" in config.logger.info.call_args_list[0].args[0]


def test_log_pauli_diagnostic_skips_without_occupation_metadata():
    """The Pauli diagnostic is skipped (no logging) when the per-inequivalent occupation metadata is absent."""
    config.sys.occ_dmft_per_ineq = []
    config.output.output_path = "/run/dir"
    config.logger = MagicMock()

    chi_magn = _multiorbital_chi_fourpoint(2, (4, 4, 1), 2, seed=1)
    MultiOrbitalLambdaCorrection._log_pauli_diagnostic(chi_magn)

    assert config.logger.info.call_count == 0


def test_lambda_correction_perform_raises_on_unknown_type():
    """LambdaCorrection.perform rejects a lambda-correction type that is neither 'spch' nor 'sp'."""
    config.logger = MagicMock()
    config.lambda_correction.type = "bogus"
    with pytest.raises(ValueError):
        LambdaCorrection.perform(None)


def test_find_lambda_matrix_feasibility_binds_at_omega_zero_only():
    """Only the static (w=0) slice binds the feasibility bound: a mass violating the all-w bound is still recovered."""
    beta, nq, nw, n_bands = 5.0, 6, 5, 2
    chi_inv_qw = _synthetic_chi_inv_qw(n_bands, nq, nw)
    no2 = n_bands**2
    chi_inv_qw[:, -1] = -50.0 * np.eye(no2)
    a = np.random.default_rng(11).standard_normal((no2, no2))
    lambda_star = _exchange_even(0.3 * 0.5 * (a + a.T))
    s_r = np.linalg.inv(chi_inv_qw + lambda_star).sum(axis=(0, 1)).real / (beta * nq)

    lambda_found = MultiOrbitalLambdaCorrection.find_lambda_matrix(np.linalg.inv(chi_inv_qw), s_r, beta, nq)

    assert np.allclose(lambda_found, lambda_star, atol=1e-4)
    shifted = chi_inv_qw + lambda_star
    herm_all_w = 0.5 * (shifted + np.conj(np.swapaxes(shifted, -1, -2)))
    assert float(np.linalg.eigvalsh(herm_all_w).min()) < 0.0


def test_log_pauli_diagnostic_scans_multiple_inequivalent_atoms(monkeypatch):
    """With two single-band atoms the diagnostic reports the worst deviation, labeled with atom and orbital offset."""
    config.sys.beta = 5.0
    config.sys.n_bands = 2
    config.dmft.ineq_ordering = [1, 2]
    config.dmft.n_bands_per_ineq = [1, 1]
    config.sys.occ_dmft_per_ineq = [np.array([[0.8 + 0j]]), np.array([[1.6 + 0j]])]
    config.output.output_path = "/run/dir"
    config.logger = MagicMock()

    chi_magn = _multiorbital_chi_fourpoint(2, (4, 4, 1), 2, seed=1)
    chi_dens = _multiorbital_chi_fourpoint(2, (4, 4, 1), 2, seed=2)
    c_d = MultiOrbitalLambdaCorrection._density_diagonal_sum(chi_dens)
    c_m = MultiOrbitalLambdaCorrection._density_diagonal_sum(chi_magn)

    with monkeypatch.context() as mp:
        mp.setattr("dgamore.lambda_ops.os.path.exists", MagicMock(return_value=True))
        mp.setattr(FourPoint, "load", MagicMock(return_value=chi_dens))
        MultiOrbitalLambdaCorrection._log_pauli_diagnostic(chi_magn)

    deviations = [0.5 * (c_d[a] + c_m[a]) - 0.5 * occ * (1.0 - 0.5 * occ) for a, occ in enumerate((0.8, 1.6))]
    worst_orbital = int(np.argmax(np.abs(deviations)))
    assert config.logger.info.call_count == 1
    message = config.logger.info.call_args_list[0].args[0]
    assert f"{deviations[worst_orbital]:+.6e}" in message
    assert f"ineq {worst_orbital + 1}, orbital {worst_orbital}" in message


def test_multiorbital_perform_quiet_writes_nothing_and_skips_pauli(monkeypatch, tmp_path):
    """quiet=True evaluates the correction unchanged but writes no lambda file and skips the Pauli diagnostic."""
    import shutil

    config.lattice.k_grid = bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    config.sys.beta = 12.5
    config.sys.n_bands = 1
    config.logger = MagicMock()
    src = f"{os.path.dirname(os.path.abspath(__file__))}/test_data/lambda_correction/spch"
    shutil.copy(f"{src}/chi_magn_loc.npy", tmp_path / "chi_magn_loc.npy")
    config.output.output_path = str(tmp_path)

    chi_before = load_four_point("spch", "chi_phys_q_magn_before_lambda", SpinChannel.MAGN)
    pauli = MagicMock()
    with monkeypatch.context() as mp:
        mp.setattr(MultiOrbitalLambdaCorrection, "_log_pauli_diagnostic", pauli)
        corrected, _ = MultiOrbitalLambdaCorrection.perform(chi_before, quiet=True)

    assert corrected.channel == SpinChannel.MAGN
    assert not (tmp_path / "lambda_trial.txt").exists()
    pauli.assert_not_called()


def _synthetic_auto_grid(n_bands: int = 2):
    """A 2x2x1 KGrid with hand-built auto data whose star members carry antiunitary and sigma=-1 rotations."""
    grid = bz.KGrid(nk=(2, 2, 1), symmetries=[])
    fbz2irrk = np.array([0, 0, 2, 2])
    grid.fbz2irrk = fbz2irrk.reshape(2, 2, 1)
    _, grid.irrk_ind, grid.irrk_inv, grid.irrk_count = np.unique(
        fbz2irrk, return_index=True, return_inverse=True, return_counts=True
    )
    theta = 0.3
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.complex128)
    grid._auto_us = np.stack([np.eye(2), rot, np.eye(2), rot.conj().T]).reshape(2, 2, 1, n_bands, n_bands)
    grid._auto_sigmas = np.array([1.0, -1.0, 1.0, 1.0]).reshape(2, 2, 1)
    grid._auto_conjs = np.array([False, False, False, True]).reshape(2, 2, 1)
    grid._auto_mode = True
    return grid


def _chi_on_grid(grid, n_bands: int, nw_half: int, seed: int) -> FourPoint:
    """Physical chi^q on the grid's irreducible wedge: SPD real-symmetric compound inverse with omega^2 growth."""
    rng = np.random.default_rng(seed)
    n_irr = grid.irrk_count.shape[0]
    no2, nw = n_bands**2, 2 * nw_half + 1
    mat = np.empty((n_irr, n_bands, n_bands, n_bands, n_bands, nw), dtype=np.complex128)
    for q in range(n_irr):
        a = rng.standard_normal((no2, no2))
        base = 0.5 * (a + a.T) + (no2 + 3.0) * np.eye(no2)
        for w in range(nw):
            chi_comp = np.linalg.inv(base + (1.5 * (w - nw_half)) ** 2 * np.eye(no2))
            mat[q, ..., w] = chi_comp.reshape(n_bands, n_bands, n_bands, n_bands).transpose(0, 1, 3, 2)
    return FourPoint(
        mat, SpinChannel.DENS, nq=grid.nk, num_wn_dimensions=1, num_vn_dimensions=0, has_compressed_q_dimension=True
    )


def test_site_transforms_are_empty_on_a_named_grid():
    """Named symmetries act on momenta only, so they put no constraint on the orbital structure of the mass."""
    grid = bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())

    assert MultiOrbitalLambdaCorrection._site_transforms(grid) == []


def test_multiorbital_perform_single_mass_commutes_with_the_site_group_on_an_auto_grid(monkeypatch):
    """On an auto grid the mass is invariant under every orbital unitary fixing Gamma, a planted invariant mass is
    recovered, and the corrected chi mapped to the full BZ from the wedge satisfies the full-BZ sum rule."""
    grid = bz.KGrid(nk=(4, 4, 1), symmetries=[bz.KnownSymmetries.AUTO])
    grid.specify_auto_symmetries(p_orbital_hk((4, 4, 1)))
    monkeypatch.setattr(config.lattice, "k_grid", grid)
    monkeypatch.setattr(config.sys, "beta", 5.0)
    monkeypatch.setattr(config.sys, "n_bands", 2)
    monkeypatch.setattr(config.dmft, "ineq_ordering", [])
    monkeypatch.setattr(config.dmft, "n_bands_per_ineq", [])
    transforms = MultiOrbitalLambdaCorrection._site_transforms(grid)
    chi = _chi_on_grid(grid, 2, 2, seed=7)
    basis = MultiOrbitalLambdaCorrection._allowed_basis(4, np.ones((4, 4), dtype=bool), transforms)
    a = np.random.default_rng(8).standard_normal((4, 4))
    lambda_star = 0.2 * (basis @ (basis.conj().T @ (0.5 * (a + a.T)).reshape(-1)).real).reshape(4, 4)
    full_chi = chi.copy().map_to_full_bz(grid).to_compound_indices().mat.astype(np.complex128)
    s_r = np.linalg.inv(np.linalg.inv(full_chi) + lambda_star).sum(axis=(0, 1)) / (5.0 * grid.nk_tot)

    corrected, lam = MultiOrbitalLambdaCorrection.perform_single(chi.copy(), s_r)

    assert len(transforms) > 1
    assert all(np.allclose(MultiOrbitalLambdaCorrection._transform(lam, u), lam, atol=1e-10) for u in transforms)
    assert np.allclose(lam, lambda_star, atol=1e-4)
    lhs = corrected.to_full_niw_range().map_to_full_bz(grid).to_compound_indices().mat.astype(np.complex128).sum(
        axis=(0, 1)
    ) / (5.0 * grid.nk_tot)
    assert np.allclose(lhs, s_r, atol=1e-5)


def test_expand_compound_slice_is_exact_gather_without_auto_data():
    """Without auto data the FBZ expansion is the plain irrk_inv gather, matching map_to_full_bz per frequency."""
    grid = bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    config.lattice.k_grid = grid
    chi = _chi_on_grid(grid, 2, 2, seed=5)
    expected = chi.copy().map_to_full_bz(grid).to_compound_indices().mat
    irr = chi.copy().to_compound_indices().mat
    for w in range(irr.shape[1]):
        out = MultiOrbitalLambdaCorrection._expand_compound_slice_to_full_bz(irr[:, w], grid)
        assert np.array_equal(out, expected[:, w])


def test_expand_compound_slice_matches_object_map_and_commutes_with_inversion():
    """In auto mode the raw expansion reproduces map_to_full_bz and commutes with inversion, so it is exact."""
    grid = _synthetic_auto_grid()
    chi = _chi_on_grid(grid, 2, 1, seed=6)
    expected = chi.copy().map_to_full_bz(grid).to_compound_indices().mat
    irr = chi.copy().to_compound_indices().mat
    for w in range(irr.shape[1]):
        out = MultiOrbitalLambdaCorrection._expand_compound_slice_to_full_bz(irr[:, w], grid)
        assert np.allclose(out, expected[:, w], atol=1e-6)
    slice128 = irr[:, 0].astype(np.complex128)
    expanded_inverse = MultiOrbitalLambdaCorrection._expand_compound_slice_to_full_bz(np.linalg.inv(slice128), grid)
    inverse_expanded = np.linalg.inv(MultiOrbitalLambdaCorrection._expand_compound_slice_to_full_bz(slice128, grid))
    assert np.allclose(expanded_inverse, inverse_expanded, atol=1e-12)


@pytest.mark.parametrize("auto", [False, True])
def test_group_wise_sum_matches_the_expanded_full_bz_sum_for_any_mass(auto):
    """The group-wise momentum sum on the wedge gives the residual and Jacobian of the explicitly expanded full-BZ
    stack, also for a mass no group leaves invariant (rotated per group, antiunitary members conjugated)."""
    beta, n_bands = 5.0, 2
    grid = _synthetic_auto_grid() if auto else bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    irr = _chi_on_grid(grid, n_bands, 2, seed=9).to_compound_indices().mat.astype(np.complex128)
    full = np.stack(
        [MultiOrbitalLambdaCorrection._expand_compound_slice_to_full_bz(irr[:, w], grid) for w in range(irr.shape[1])],
        axis=1,
    )
    rng = np.random.default_rng(10)
    a = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    lam, s_r = 0.3 * (a + a.conj().T), np.zeros((4, 4), dtype=np.complex128)
    star = MultiOrbitalLambdaCorrection._momentum_star(grid, irr.shape[0])

    g, jac = MultiOrbitalLambdaCorrection.residual_and_jacobian(irr, lam, s_r, beta, grid.nk_tot, star)
    g_full, jac_full = MultiOrbitalLambdaCorrection.residual_and_jacobian(full, lam, s_r, beta, grid.nk_tot)

    assert len(star) == (3 if auto else 1)
    assert np.allclose(g, g_full, atol=1e-13)
    assert np.allclose(jac, jac_full, atol=1e-13)


def _completed_by_conjugation(half: np.ndarray) -> np.ndarray:
    """The full bosonic range [-niw, niw] of a compound stack holding w >= 0 (static first), the w < 0 half built as
    C(-w) = C(w)^dagger, as to_full_niw_range_by_conjugation builds it."""
    negative = np.conj(np.swapaxes(half[:, :0:-1], -1, -2))
    return np.concatenate([negative, half], axis=1)


@pytest.mark.parametrize("auto", [False, True])
def test_half_range_residual_and_jacobian_match_the_conjugation_completed_full_range(auto):
    """On the w >= 0 half the residual and Jacobian equal those of the full range completed by C(-w) = C(w)^dagger,
    for complex blocks, a non-Hermitian static slice and a group-wise sum with antiunitary members."""
    beta = 5.0
    grid = _synthetic_auto_grid() if auto else bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    rng = np.random.default_rng(12)
    n_irr = grid.irrk_count.shape[0]
    half = 0.1 * (rng.standard_normal((n_irr, 3, 4, 4)) + 1j * rng.standard_normal((n_irr, 3, 4, 4)))
    a = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    lam, s_r = 0.3 * (a + a.conj().T), rng.standard_normal((4, 4)) + 0j
    star = MultiOrbitalLambdaCorrection._momentum_star(grid, n_irr)

    g, jac = MultiOrbitalLambdaCorrection.residual_and_jacobian(
        half, lam, s_r, beta, grid.nk_tot, star, half_range=True
    )
    g_full, jac_full = MultiOrbitalLambdaCorrection.residual_and_jacobian(
        _completed_by_conjugation(half), lam, s_r, beta, grid.nk_tot, star
    )

    assert np.allclose(g, g_full, rtol=0.0, atol=1e-13)
    assert np.allclose(jac, jac_full, rtol=0.0, atol=1e-13)


def _complex_chi_inv_half(n_irr: int, nw_half: int, seed: int) -> np.ndarray:
    """A complex inverse susceptibility on w >= 0 whose conjugation completion is H + (1.5 w)^2 + i w K at every w,
    with H Hermitian positive definite and K Hermitian (a positive susceptibility with complex orbital structure)."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_irr, nw_half + 1, 4, 4), dtype=np.complex128)
    for q in range(n_irr):
        a, k = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)) for _ in range(2))
        h, k = 0.5 * (a + a.conj().T) + 7.0 * np.eye(4), 0.5 * (k + k.conj().T)
        for w in range(nw_half + 1):
            out[q, w] = h + (1.5 * w) ** 2 * np.eye(4) + 1j * w * k
    return out


@pytest.mark.parametrize("positive", [True, False])
def test_find_lambda_matrix_on_the_half_range_matches_the_full_range(positive):
    """The solve on the w >= 0 half finds the mass of the solve on the conjugation-completed full range, from either
    start, with the static slice taken from the start of the half."""
    beta, nq = 5.0, 6
    chi_half = np.linalg.inv(_complex_chi_inv_half(nq, 2, seed=13))
    chi_full = _completed_by_conjugation(chi_half)
    a = np.random.default_rng(14).standard_normal((4, 4))
    lambda_star = _exchange_even(0.2 * 0.5 * (a + a.T))
    s_r = np.linalg.inv(np.linalg.inv(chi_full) + lambda_star).sum(axis=(0, 1)) / (beta * nq)
    s_r = 0.5 * (s_r + s_r.conj().T)

    lam_full = MultiOrbitalLambdaCorrection.find_lambda_matrix(chi_full, s_r, beta, nq, positive=positive)
    lam_half = MultiOrbitalLambdaCorrection.find_lambda_matrix(
        chi_half, s_r, beta, nq, positive=positive, half_range=True
    )

    assert np.allclose(lam_half, lam_full, rtol=0.0, atol=1e-10)
    assert np.allclose(lam_half, lambda_star, atol=1e-5)


@pytest.mark.parametrize("auto", [False, True])
def test_find_lambda_matrix_ibz_resident_matches_full_bz_reference(auto):
    """The IBZ-resident calibration yields the same mass as the full-BZ-stack path (c64-noise level on auto grids)."""
    beta, n_bands = 5.0, 2
    grid = _synthetic_auto_grid() if auto else bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    config.lattice.k_grid = grid
    chi = _chi_on_grid(grid, n_bands, 2, seed=7)
    no2 = n_bands**2
    a = np.random.default_rng(8).standard_normal((no2, no2))
    lambda_star = _exchange_even(0.2 * 0.5 * (a + a.T))

    full_chi = chi.copy().map_to_full_bz(grid).to_compound_indices().mat.astype(np.complex128)
    s_r = np.linalg.inv(np.linalg.inv(full_chi) + lambda_star).sum(axis=(0, 1)).real / (beta * grid.nk_tot)
    lam_reference = MultiOrbitalLambdaCorrection.find_lambda_matrix(full_chi, s_r, beta, grid.nk_tot)

    irr_chi = chi.copy().to_compound_indices().mat.astype(np.complex128)
    lam_ibz = MultiOrbitalLambdaCorrection.find_lambda_matrix(irr_chi, s_r, beta, grid.nk_tot, q_grid=grid)

    assert np.allclose(lam_ibz, lam_reference, atol=1e-5 if auto else 1e-10)
    assert np.allclose(lam_ibz, lambda_star, atol=1e-4)


def _sum_rule_config(monkeypatch) -> MagicMock:
    """Configures the 4x4x1 irreducible wedge and the beta the sum-rule tests solve on, returning the mocked logger."""
    config.lattice.k_grid = bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    config.sys.beta = 12.5
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    return config.logger


def _spch_perform_config(monkeypatch) -> MagicMock:
    """Configures the spch environment of perform (wedge, beta, the folder with the saved local sum-rule targets)."""
    logger = _sum_rule_config(monkeypatch)
    config.lambda_correction.type = "spch"
    config.output.output_path = f"{os.path.dirname(os.path.abspath(__file__))}/test_data/lambda_correction/spch"
    return logger


def _healthy_chi_qw() -> np.ndarray:
    """An everywhere-positive susceptibility on the 4x4x1 wedge, peaked at w = 0, shape [q, w]."""
    return (np.linspace(0.13, 0.02, 6)[:, None] * np.array([0.2, 0.5, 1.0, 0.5, 0.2])[None, :]).astype(np.complex64)


def _sum_rule_value(chi_r_mat: np.ndarray, lambda_: float) -> complex:
    """The momentum- and frequency-summed corrected susceptibility, i.e. the left-hand side of the sum rule."""
    chi_lam = LambdaCorrection.apply_lambda(chi_r_mat.astype(np.complex128), lambda_)
    return (config.lattice.k_grid.irrk_count[:, None] * chi_lam).sum() / config.sys.beta / config.lattice.k_grid.nk_tot


def test_find_lambda_bounded_finds_the_same_root_as_find_lambda_on_a_healthy_susceptibility(monkeypatch):
    """On an everywhere-positive susceptibility the scanned search and the Newton search find the same lambda."""
    _sum_rule_config(monkeypatch)
    chi = _healthy_chi_qw()
    target = _sum_rule_value(chi, 2.0)

    lambda_bounded, _ = LambdaCorrection.find_lambda_bounded(chi, target)

    assert np.allclose(lambda_bounded, LambdaCorrection.find_lambda(chi, target), atol=1e-6)
    assert np.allclose(_sum_rule_value(chi, lambda_bounded), target, atol=1e-7)


def test_find_lambda_bounded_reproduces_the_newton_root_on_the_test_susceptibility(monkeypatch):
    """On the shipped susceptibility the first root above the static bound is the Newton root."""
    logger = _sum_rule_config(monkeypatch)
    chi = load_four_point("spch", "chi_phys_q_magn_before_lambda", SpinChannel.MAGN).to_full_niw_range()
    chi_mat = chi.compress_q_dimension().mat.squeeze()
    chi_loc = load_local_four_point("spch", "chi_magn_loc", SpinChannel.MAGN).to_full_niw_range()
    target = chi_loc.mat.sum() / config.sys.beta
    lambda_newton = LambdaCorrection.find_lambda(chi_mat, target)

    lambda_bounded, is_fallback = LambdaCorrection.find_lambda_bounded(chi_mat, target)

    assert np.allclose(lambda_bounded, lambda_newton, atol=1e-6) and np.allclose(lambda_bounded, 4.328781, atol=1e-6)
    assert np.allclose(_sum_rule_value(chi_mat, lambda_bounded), target, atol=1e-7)
    assert logger.warning.call_count == 0 and not is_fallback


def test_find_lambda_bounded_converges_with_a_negative_finite_frequency_entry(monkeypatch):
    """A negative chi at w1 places a pole above the static bound and the first root below it is the target's lambda."""
    _sum_rule_config(monkeypatch)
    chi = _healthy_chi_qw()
    chi[0, 1] = -3.25
    chi[1:, 0] = -1e-4
    target = _sum_rule_value(chi, 0.2)

    lambda_bounded, is_fallback = LambdaCorrection.find_lambda_bounded(chi, target)

    assert np.allclose(lambda_bounded, 0.2, atol=1e-6) and not is_fallback
    assert np.allclose(_sum_rule_value(chi, lambda_bounded), target, atol=1e-7)


def test_find_lambda_bounded_with_chi_at_w1_above_the_static_maximum_finds_the_newton_root_for_any_previous(
    monkeypatch,
):
    """chi(q, w1) above max_q chi(q, 0) adds a pole above the static bound; the first root below it is always taken."""
    _sum_rule_config(monkeypatch)
    chi = _healthy_chi_qw()
    chi[2, [1, 3]] = 0.2
    target = _sum_rule_value(chi, -2.0)
    lambda_newton = LambdaCorrection.find_lambda(chi, target)

    for previous in (None, -6.0, -1.0, 3.0):
        result, is_fallback = LambdaCorrection.find_lambda_bounded(chi, target, previous)
        assert np.allclose(result, lambda_newton, atol=1e-6) and not is_fallback
    assert np.allclose(lambda_newton, -6.991716, atol=1e-6)


def test_find_lambda_bounded_finds_the_root_below_the_real_part_bound_of_a_near_imaginary_entry(monkeypatch):
    """A near-imaginary chi(q, w1) whose -Re(1/chi) lies above the root places no pole there, so the root is found."""
    _sum_rule_config(monkeypatch)
    chi = _healthy_chi_qw()
    chi[2, [1, 3]] = 1e-7 + 3e-3j
    target = _sum_rule_value(chi, -5.0)

    lambda_bounded, is_fallback = LambdaCorrection.find_lambda_bounded(chi, target)

    assert -(1.0 / chi[2, 1].astype(np.complex128)).real > -5.0
    assert np.allclose(lambda_bounded, -5.0, atol=1e-6) and not is_fallback


def test_find_lambda_bounded_finds_the_root_above_the_real_part_pole_of_a_complex_negative_entry(monkeypatch):
    """A complex negative chi(q, w1) has its -1/Re(chi) below the root but no pole there, so the scan passes it."""
    _sum_rule_config(monkeypatch)
    chi = 40.0 * _healthy_chi_qw()
    chi[0, 1] = -4.0 - 1.5j
    target = _sum_rule_value(chi, 0.6)

    lambda_bounded, is_fallback = LambdaCorrection.find_lambda_bounded(chi, target)

    assert LambdaCorrection.get_lambda_start(chi) < -1.0 / chi[0, 1].real < 0.6
    assert np.allclose(lambda_bounded, 0.6, atol=1e-6) and not is_fallback


def test_find_lambda_bounded_on_the_shipped_density_chi_finds_the_first_root_above_the_static_bound(monkeypatch):
    """The shipped density chi, where the Newton search stalls at the static bound, gets its first root above it."""
    _sum_rule_config(monkeypatch)
    chi = load_four_point("spch", "chi_phys_q_dens_before_lambda", SpinChannel.DENS).to_full_niw_range()
    chi_mat = chi.compress_q_dimension().mat.squeeze()
    chi_loc = load_local_four_point("spch", "chi_dens_loc", SpinChannel.DENS).to_full_niw_range()
    target = chi_loc.mat.sum() / config.sys.beta

    lambda_bounded, is_fallback = LambdaCorrection.find_lambda_bounded(chi_mat, target)

    assert np.allclose(LambdaCorrection.get_lambda_start(chi_mat), -37.450339, atol=1e-5)
    assert np.allclose(lambda_bounded, -4.313829, atol=1e-6) and not is_fallback
    assert np.allclose(_sum_rule_value(chi_mat, lambda_bounded), target, atol=1e-7)
    assert config.logger.warning.call_count == 0


def test_find_lambda_bounded_returns_the_same_root_for_any_previous_lambda(monkeypatch):
    """A previous lambda only serves the no-root fallback and never moves the root found."""
    _sum_rule_config(monkeypatch)
    chi = _healthy_chi_qw()
    target = _sum_rule_value(chi, 2.0)
    root, _ = LambdaCorrection.find_lambda_bounded(chi, target)

    for previous in (root + 0.5, root - 0.5, -100.0):
        result, _ = LambdaCorrection.find_lambda_bounded(chi, target, previous)
        assert np.allclose(result, root, atol=1e-6)


@pytest.mark.parametrize(
    "previous, expected, message", [(None, 0.0, "zero (no correction)"), (0.5, 0.5, "previous iteration's lambda")]
)
def test_find_lambda_bounded_without_a_sign_change_keeps_a_genuine_previous_lambda_or_zero_above_the_static_bound(
    monkeypatch, previous, expected, message
):
    """An unreachable target falls back to a genuine previous lambda above the static bound, else to zero, and warns."""
    logger = _sum_rule_config(monkeypatch)
    chi = _healthy_chi_qw()

    result, is_fallback = LambdaCorrection.find_lambda_bounded(chi, 1e12 + 0j, previous)

    assert result == expected and is_fallback
    assert message in logger.warning.call_args_list[0].args[0]


def test_find_lambda_bounded_without_a_sign_change_and_no_previous_keeps_lower_end_plus_delta_above_zero(monkeypatch):
    """An unreachable target with the static bound above zero falls back to the bound plus delta."""
    logger = _sum_rule_config(monkeypatch)
    chi = _healthy_chi_qw()
    chi[0, 2] = -0.05

    result, is_fallback = LambdaCorrection.find_lambda_bounded(chi, 1e12 + 0j)

    lambda_lo = LambdaCorrection.get_lambda_start(chi)
    assert lambda_lo > 0.0 and np.isclose(result, lambda_lo + 0.1, atol=1e-6) and is_fallback
    assert "lower end plus delta" in logger.warning.call_args_list[0].args[0]


def test_find_lambda_bounded_without_a_sign_change_within_the_scan_keeps_zero(monkeypatch):
    """A residual that never turns negative within the scan's reach takes the no-root fallback with one warning."""
    logger = _sum_rule_config(monkeypatch)
    chi = _healthy_chi_qw()

    result, is_fallback = LambdaCorrection.find_lambda_bounded(chi, -1.0 + 0.0j)

    assert result == 0.0 and is_fallback
    assert logger.warning.call_count == 1 and "keeping zero (no correction)" in logger.warning.call_args.args[0]


def test_perform_single_never_stores_a_fallback_lambda_as_the_previous_one(monkeypatch):
    """A fallback value returned by the bounded finder is applied but never replaces the channel's stored lambda."""
    _spch_perform_config(monkeypatch)
    chi = load_four_point("spch", "chi_phys_q_magn_before_lambda", SpinChannel.MAGN)
    bounded = MagicMock(return_value=(2.0, True))
    lambda_previous = {"magn": 0.7}

    with monkeypatch.context() as mp:
        mp.setattr(LambdaCorrection, "find_lambda_bounded", bounded)
        _, lambda_r = LambdaCorrection.perform_single(chi, 0.1 + 0.0j, lambda_previous)

    assert lambda_r == 2.0 and bounded.call_args.args[2] == 0.7
    assert lambda_previous == {"magn": 0.7}


@pytest.mark.parametrize("per_iteration", [False, True], ids=["one_shot", "per_iteration"])
def test_perform_routes_the_one_shot_to_find_lambda_and_the_per_iteration_path_to_the_bounded_finder(
    monkeypatch, per_iteration
):
    """The one-shot correction keeps the Newton search; a previous-lambda dict routes it to the scanned search."""
    _spch_perform_config(monkeypatch)
    chi = load_four_point("spch", "chi_phys_q_magn_before_lambda", SpinChannel.MAGN)
    plain, bounded = MagicMock(return_value=1.0), MagicMock(return_value=(2.0, False) if per_iteration else 2.0)
    kwargs = {"lambda_previous": {}} if per_iteration else {}

    with monkeypatch.context() as mp:
        mp.setattr(LambdaCorrection, "find_lambda", plain)
        mp.setattr(LambdaCorrection, "find_lambda_bounded", bounded)
        LambdaCorrection.perform(chi, quiet=True, **kwargs)

    assert (plain.call_count, bounded.call_count) == ((0, 1) if per_iteration else (1, 0))
    if per_iteration:
        assert bounded.call_args.args[2] is None and kwargs["lambda_previous"] == {"magn": 2.0}


def _rows(n: int, size: int, rank: int) -> np.ndarray:
    """A contiguous run of the wedge momenta per rank, in rank order (as the q distributor hands them out)."""
    return np.array_split(np.arange(n), size)[rank]


@pytest.mark.parametrize("auto, positive", [(False, True), (True, True), (True, False)])
def test_find_lambda_matrix_on_ranks_matches_the_single_process_solve(auto, positive):
    """Spread over three ranks, each holding a contiguous run of the wedge momenta (one rank none on the auto grid),
    the solve returns the mass of the single-process solve on every rank, in the same number of evaluations."""
    beta = 5.0
    grid = _synthetic_auto_grid() if auto else bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    irr = _chi_on_grid(grid, 2, 2, seed=7).to_half_niw_range().to_compound_indices().mat.astype(np.complex128)
    star = MultiOrbitalLambdaCorrection._momentum_star(grid, irr.shape[0])
    a = np.random.default_rng(8).standard_normal((4, 4))
    lambda_star = _exchange_even(0.2 * 0.5 * (a + a.T))
    s_r = MultiOrbitalLambdaCorrection.residual_and_jacobian(
        irr, lambda_star, np.zeros((4, 4)), beta, grid.nk_tot, star, jacobian=False, half_range=True
    )[0]
    kwargs = dict(q_grid=grid, positive=positive, half_range=True)
    reference = MultiOrbitalLambdaCorrection.find_lambda_matrix(irr, s_r, beta, grid.nk_tot, **kwargs)
    evaluations = _evaluations()

    def rank(comm, r):
        rows = _rows(irr.shape[0], 3, r)
        return MultiOrbitalLambdaCorrection.find_lambda_matrix(irr[rows], s_r, beta, grid.nk_tot, comm=comm, **kwargs)

    _, masses = run_parallel(3, rank)

    assert all(np.array_equal(mass, masses[0]) for mass in masses)
    assert np.allclose(masses[0], reference, rtol=0.0, atol=1e-12)
    assert _evaluations() == evaluations


def test_a_failed_solve_on_ranks_raises_on_every_rank():
    """A solve that ends without a root raises rank 0's error on every rank, so no rank waits for the others."""
    beta, nq, nw = 5.0, 6, 5
    chi_qw = _synthetic_chi_qw(2, nq, nw)
    s_r = np.linalg.inv(_synthetic_chi_inv_qw(2, nq, nw) + 0.3 * np.eye(4)).sum(axis=(0, 1)).real / (beta * nq)
    half = chi_qw[:, nw // 2 :]

    def rank(comm, r):
        try:
            MultiOrbitalLambdaCorrection.find_lambda_matrix(
                half[_rows(nq, 3, r)], s_r, beta, nq, maxiter=1, half_range=True, comm=comm
            )
        except RuntimeError as error:
            return str(error)

    _, messages = run_parallel(3, rank)

    assert len(set(messages)) == 1 and "did not converge" in messages[0]


def test_density_diagonal_sum_is_the_full_bz_sum_also_on_ranks():
    """The density-diagonal sum is the full-BZ, full-frequency sum of the compound diagonal (the complex64 map to the
    full BZ as reference); spread over ranks rank 0 gets the same sum and the others nothing."""
    grid = _synthetic_auto_grid()
    config.lattice.k_grid, config.sys.beta = grid, 5.0
    chi = _chi_on_grid(grid, 2, 2, seed=9)
    full = chi.copy().map_to_full_bz(grid).to_compound_indices().mat.sum(axis=(0, 1)) / (5.0 * grid.nk_tot)
    expected = np.array([full[a * 2 + a, a * 2 + a].real for a in range(2)])

    def rank(comm, r):
        part = chi.copy()
        part.mat = chi.mat[_rows(chi.mat.shape[0], 3, r)]
        return MultiOrbitalLambdaCorrection._density_diagonal_sum(part, comm)

    _, sums = run_parallel(3, rank)

    single = MultiOrbitalLambdaCorrection._density_diagonal_sum(chi)
    assert np.allclose(single, expected, rtol=0.0, atol=1e-6)
    assert np.allclose(sums[0], single, rtol=0.0, atol=1e-13) and sums[1] is None and sums[2] is None


def test_multiorbital_perform_on_ranks_matches_the_single_process_correction(monkeypatch, tmp_path):
    """Spread over two ranks, every rank corrects its own momenta with the mass of the single-process correction,
    rank 0 alone reads the target and writes the lambda file."""
    beta = config.sys.beta = 8.0
    config.sys.n_bands = 2
    config.lambda_correction.type = "spch"
    config.output.output_path = str(tmp_path)
    chi = _multiorbital_chi_fourpoint(2, (4, 4, 1), 3, seed=7).set_channel(SpinChannel.MAGN)
    q_grid = config.lattice.k_grid
    a = np.random.default_rng(9).standard_normal((4, 4))
    lambda_star = _exchange_even(0.2 * 0.5 * (a + a.T))
    full = chi.copy().map_to_full_bz(q_grid).to_compound_indices().mat.astype(np.complex128)
    s_r = np.linalg.inv(np.linalg.inv(full) + lambda_star).sum(axis=(0, 1)) / (beta * q_grid.nk_tot)
    loads = []
    monkeypatch.setattr(
        LocalFourPoint,
        "load",
        lambda path, channel, **kw: loads.append(channel) or _local_chi_with_sum(s_r, channel, beta),
    )
    reference, reference_mass = MultiOrbitalLambdaCorrection.perform(chi.copy(), quiet=True)
    loads.clear()

    def rank(comm, r):
        part = chi.copy()
        part.mat = chi.mat[_rows(chi.mat.shape[0], 2, r)]
        return MultiOrbitalLambdaCorrection.perform(part, comm=comm)

    _, out = run_parallel(2, rank)

    corrected = np.concatenate([c.mat for c, _ in out])
    assert np.allclose(corrected, reference.mat, rtol=0.0, atol=1e-12)
    assert all(np.allclose(mass.mat, reference_mass.mat, rtol=0.0, atol=1e-12) for _, mass in out)
    assert loads == [SpinChannel.MAGN]
    assert (tmp_path / "lambda_trial.txt").read_text().count("lambda_magn_fro") == 1
