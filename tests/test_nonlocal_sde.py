# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems

import contextlib
import fnmatch
import gc
import os
import sys
import threading
import tracemalloc
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec

import numpy as np
import pytest
import scipy as sp

import dgamore.brillouin_zone as bz
import dgamore.config as config
import dgamore.four_point as four_point
import dgamore.memory_estimator as memory_estimator
import dgamore.mpi_utils as mpi_utils
import dgamore.mixing as mixing
import dgamore.nonlocal_sde as nonlocal_sde
import dgamore.sde_kernels as sde_kernels
import dgamore.output_files as output_files
import dgamore.sigma_jacobian as sigma_jacobian
from dgamore.four_point import FourPoint
from dgamore.greens_function import GreensFunction
from dgamore.hamiltonian import Hamiltonian
from dgamore.interaction import Interaction, LocalInteraction
from dgamore.jacobian_stabilization import JACOBIAN_FILE, JacobianTracker, load_spectrum, TRACKER_PAIRS, to_mat, to_vec
from dgamore.local_four_point import LocalFourPoint
from dgamore.local_sde import get_local_hartree_fock
from dgamore.n_point_base import DTYPE, SpinChannel
from tests import conftest
from tests.conftest import FAKE_MPI, emery_hk, run_parallel
from dgamore.nonlocal_sde import (
    _init_mu_history,
    perform_ornstein_zernike_fit,
)
from dgamore.sde_kernels import (
    build_giwk_full,
    cut_and_reshare_giwk,
    release_shared_giwk,
    get_hartree_fock,
)
from dgamore.matsubara_frequencies import MFHelper
from dgamore.self_energy import SelfEnergy
from dgamore.sigma_jacobian import tracker_sector_maps
from tests.conftest import (
    FAKE_MPI,
    chain_without_inversion_green,
    create_comm_mock,
    general_su2_u,
    graser_bubble,
    graser_spin_charge_u,
    patch_mini_pole_with_exact_single_pole_fit,
    run_parallel,
    ten_times_the_floor,
    traced_peak,
)
from tests.conftest import linear_pairs

LOCAL_SDE_DATA = f"{os.path.dirname(os.path.abspath(__file__))}/test_data/local_sde"


def test_init_mu_history_fresh_uses_current_mu():
    """A fresh run (no warm start) seeds the history with the current (DMFT) chemical potential and leaves it."""
    config.sys.mu = 0.7
    config.self_consistency.previous_sc_path = ""

    mu_history = _init_mu_history(False)

    assert mu_history == [0.7]
    assert config.sys.mu == 0.7  # unchanged on a fresh run


def test_init_mu_history_from_previous_syncs_global_mu(monkeypatch, tmp_path):
    """Resuming seeds the history with, and syncs the stale global config.sys.mu to, the previous last converged mu."""
    config.sys.mu = 0.3
    config.self_consistency.previous_sc_path = str(tmp_path)
    previous_mu = 1.5
    (tmp_path / "mu_history.npy").touch()
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: np.array([0.9, 1.2, previous_mu]))

    mu_history = _init_mu_history(True)

    assert mu_history == [previous_mu]
    assert config.sys.mu == previous_mu


def test_init_mu_history_without_previous_file_keeps_current_mu(monkeypatch, tmp_path):
    """A previous run killed before writing mu_history.npy seeds the history with the current mu, with a warning."""
    logger = MagicMock()
    monkeypatch.setattr(config, "logger", logger, raising=False)
    config.sys.mu = 0.3
    config.self_consistency.previous_sc_path = str(tmp_path)

    mu_history = _init_mu_history(True)

    assert mu_history == [0.3]
    assert config.sys.mu == 0.3
    assert "mu_history.npy" in logger.warning.call_args.args[0]


def _previous_run_folder(tmp_path, monkeypatch, names, beta=25.0):
    """Creates empty predecessor files and a np.load stub returning a constant self-energy tagged by the file name."""
    config.logger = MagicMock()
    config.sys.beta = beta
    config.box.niv_core = 2
    config.lattice.nk = (2, 2, 1)
    config.lattice.k_grid = bz.KGrid(config.lattice.nk, symmetries=bz.two_dimensional_square_symmetries())
    config.self_consistency.previous_sc_path = str(tmp_path)
    for name in names:
        (tmp_path / name).touch()
    loaded = []

    def fake_load(path, *args, **kwargs):
        loaded.append(os.path.basename(path))
        return np.full((2, 2, 1, 1, 1, 8), float(len(loaded)), dtype=complex)

    monkeypatch.setattr(np, "load", fake_load)
    return loaded


def test_get_starting_sigma_picks_the_interpolated_file_closest_in_beta_and_counts_the_raw_iterates(
    monkeypatch, tmp_path
):
    """With use_interpolated_sigma the interpolated file closest in beta is loaded and the iterate count is kept."""
    names = ("sigma_dga_iteration_2.npy", "sigma_dga_iteration_7.npy", "sigma_dga_interpolated_beta20.0_niv4.npy")
    loaded = _previous_run_folder(tmp_path, monkeypatch, names + ("sigma_dga_interpolated_beta25.0_niv4.npy",))
    config.self_consistency.use_interpolated_sigma = True

    sigma, starting_iter, _ = nonlocal_sde.get_starting_sigma(MagicMock())

    assert loaded == ["sigma_dga_interpolated_beta25.0_niv4.npy"]
    assert starting_iter == 7
    assert sigma.mat.shape == (2, 2, 1, 1, 1, 4)


def test_get_starting_sigma_without_interpolation_loads_the_highest_raw_iterate(monkeypatch, tmp_path):
    """Without use_interpolated_sigma the raw iterate with the highest number is loaded."""
    names = ("sigma_dga_iteration_2.npy", "sigma_dga_iteration_7.npy", "sigma_dga_interpolated_beta25.0_niv4.npy")
    loaded = _previous_run_folder(tmp_path, monkeypatch, names)
    config.self_consistency.use_interpolated_sigma = False

    _, starting_iter, _ = nonlocal_sde.get_starting_sigma(MagicMock())

    assert loaded == ["sigma_dga_iteration_7.npy"]
    assert starting_iter == 7


def test_get_starting_sigma_warns_when_use_interpolated_sigma_has_no_previous_path():
    """With use_interpolated_sigma but an empty previous_sc_path the default self-energy is returned with a warning."""
    config.logger = MagicMock()
    config.self_consistency.previous_sc_path = ""
    config.self_consistency.use_interpolated_sigma = True
    default = MagicMock()

    sigma, starting_iter, _ = nonlocal_sde.get_starting_sigma(default)

    assert sigma is default
    assert starting_iter == 0
    config.logger.warning.assert_called_once()


def test_get_starting_sigma_falls_back_to_the_default_and_warns_without_an_interpolated_file(monkeypatch, tmp_path):
    """With use_interpolated_sigma but no interpolated file the default self-energy is returned with a warning."""
    loaded = _previous_run_folder(tmp_path, monkeypatch, ("sigma_dga_iteration_3.npy",))
    config.self_consistency.use_interpolated_sigma = True
    default = MagicMock()

    sigma, starting_iter, _ = nonlocal_sde.get_starting_sigma(default)

    assert sigma is default
    assert starting_iter == 0
    assert loaded == []
    config.logger.warning.assert_called_once()


@pytest.mark.parametrize("interpolated", [False, True])
def test_get_starting_sigma_without_iterates_warm_starts_from_the_final_sigma_at_iteration_one(
    monkeypatch, tmp_path, interpolated
):
    """Without raw iterates the predecessor's final sigma_dga.npy (or its interpolated file) is a warm start whose
    loop counts its iterations from one, logged as the (not) interpolated sigma without a warning."""
    interpolated_name = "sigma_dga_interpolated_beta25.0_niv4.npy"
    loaded = _previous_run_folder(tmp_path, monkeypatch, ("sigma_dga.npy", interpolated_name))
    config.self_consistency.use_interpolated_sigma = interpolated

    sigma, starting_iter, warm_start = nonlocal_sde.get_starting_sigma(MagicMock())

    assert loaded == [interpolated_name if interpolated else "sigma_dga.npy"]
    assert (starting_iter, warm_start) == (0, True)
    assert sigma.mat.shape == (2, 2, 1, 1, 1, 4)
    config.logger.warning.assert_not_called()
    kind = "interpolated" if interpolated else "not interpolated"
    config.logger.info.assert_any_call(f"Starting the self-consistency from the {kind} sigma.")


def test_nonlocal_hartree_fock_matches_local_reference():
    """The non-local Hartree-Fock reduces to the local reference for V=0 and k-independent occupation."""
    nb = 2
    nk = (2, 2, 1)
    nq_tot = int(np.prod(nk))

    config.lattice.nk = nk
    config.sys.n_bands = nb

    occ = np.load(f"{LOCAL_SDE_DATA}/occ.npy", allow_pickle=False)
    config.sys.occ = occ
    config.sys.occ_k = np.broadcast_to(occ, nk + (nb, nb)).copy()

    u_loc = Hamiltonian().read_umatrix(f"{LOCAL_SDE_DATA}/u_matrix.dat").get_local_u()
    v_nonloc = Interaction(
        np.zeros((nq_tot, nb, nb, nb, nb), dtype=u_loc.mat.dtype),
        SpinChannel.NONE,
        nk,
        has_compressed_q_dimension=True,
    )
    hartree, fock = get_hartree_fock(u_loc, v_nonloc)
    hf_nonlocal = (hartree + fock)[..., 0]

    sigma_hf_ref = np.load(f"{LOCAL_SDE_DATA}/sigma_HF.npy", allow_pickle=False)
    assert hf_nonlocal.shape == (nq_tot, nb, nb)
    assert np.allclose(hf_nonlocal, sigma_hf_ref[None, ...])
    # the same reference is the local Hartree-Fock, so the two SDE paths agree
    assert np.allclose(hf_nonlocal, get_local_hartree_fock(u_loc, occ)[None, ...])


def test_nonlocal_fock_fft_matches_explicit_momentum_sum():
    """The FFT Fock term matches the explicit q-loop n^{k-q} sum for multi-band non-zero V and k-dependent occ."""
    nb, nk = 2, (3, 4, 2)
    nk_tot = int(np.prod(nk))
    config.lattice.nk = nk
    config.sys.n_bands = nb

    rng = np.random.default_rng(3)
    u_loc = LocalInteraction(rng.standard_normal((nb, nb, nb, nb)).astype(np.complex64), SpinChannel.NONE)
    v_mat = (rng.standard_normal((nk_tot, nb, nb, nb, nb)) + 1j * rng.standard_normal((nk_tot, nb, nb, nb, nb))).astype(
        np.complex64
    )
    v_nonloc = Interaction(v_mat, SpinChannel.NONE, nk, has_compressed_q_dimension=True)
    occ_k = (rng.standard_normal((*nk, nb, nb)) + 1j * rng.standard_normal((*nk, nb, nb))).astype(np.complex64)
    config.sys.occ_k = occ_k
    config.sys.occ = occ_k.mean(axis=(0, 1, 2))

    uq = (u_loc + v_nonloc).mat.reshape(nk_tot, nb, nb, nb, nb)
    q_list = np.array([np.unravel_index(i, nk) for i in range(nk_tot)])
    fock_ref = np.zeros((nk_tot, nb, nb), dtype=np.complex64)
    for d in range(nb):
        for c in range(nb):
            occ_qk = np.array([np.roll(occ_k[..., c, d], tuple(q), axis=(0, 1, 2)) for q in q_list]).reshape(
                nk_tot, nk_tot
            )
            # -sum_q (U + V^q)_{1ab2} n^{k-q}_{ab}: external orbitals on the outer slots of uq[q, o1, o2, o3, o4]
            fock_ref += np.einsum("qab,qk->kab", uq[:, :, c, d, :], occ_qk, optimize=True)
    fock_ref *= -1.0 / nk_tot

    _, fock = get_hartree_fock(u_loc, v_nonloc)
    assert np.allclose(fock[..., 0], fock_ref, atol=1e-4)


def test_nonlocal_hartree_fock_matches_the_local_one_for_a_generic_tensor():
    """For V = 0 and a generic (non-Kanamori) local tensor the non-local Hartree-Fock equals the local SDE's."""
    nb, nk = 2, (2, 2, 1)
    nk_tot = int(np.prod(nk))
    config.lattice.nk = nk
    config.sys.n_bands = nb
    rng = np.random.default_rng(5)
    occ = rng.standard_normal((nb, nb))
    occ = occ + occ.T
    config.sys.occ = occ
    config.sys.occ_k = np.broadcast_to(occ, nk + (nb, nb)).copy()
    u_loc = LocalInteraction(rng.standard_normal((nb, nb, nb, nb)), SpinChannel.NONE)
    v_zero = Interaction(np.zeros((nk_tot, nb, nb, nb, nb)), SpinChannel.NONE, nk, has_compressed_q_dimension=True)
    hartree, fock = get_hartree_fock(u_loc, v_zero)
    assert np.allclose((hartree + fock)[0, ..., 0], get_local_hartree_fock(u_loc, occ), atol=1e-6)


def test_hartree_fock_of_explicit_occupations_equals_the_config_path_and_is_linear():
    """Explicit occupations give the config-path term, and the term is linear in the occupations it is handed."""
    nb, nk = 2, (3, 2, 1)
    nk_tot = int(np.prod(nk))
    config.lattice.nk = nk
    config.sys.n_bands = nb
    rng = np.random.default_rng(6)
    u_loc = LocalInteraction(rng.standard_normal((nb, nb, nb, nb)), SpinChannel.NONE)
    v_nonloc = Interaction(rng.standard_normal((nk_tot, nb, nb, nb, nb)), SpinChannel.NONE, nk, True)
    occ_k_a, occ_k_b = rng.standard_normal((2, *nk, nb, nb)) + 1j * rng.standard_normal((2, *nk, nb, nb))
    config.sys.occ_k, config.sys.occ = occ_k_a, occ_k_a.mean(axis=(0, 1, 2))
    via_config = sum(get_hartree_fock(u_loc, v_nonloc))
    explicit = sum(get_hartree_fock(u_loc, v_nonloc, occ=occ_k_a.mean(axis=(0, 1, 2)), occ_k=occ_k_a))
    both = sum(get_hartree_fock(u_loc, v_nonloc, occ=(occ_k_a + occ_k_b).mean(axis=(0, 1, 2)), occ_k=occ_k_a + occ_k_b))
    only_b = sum(get_hartree_fock(u_loc, v_nonloc, occ=occ_k_b.mean(axis=(0, 1, 2)), occ_k=occ_k_b))
    assert np.array_equal(explicit, via_config)
    assert np.allclose(both, explicit + only_b, atol=1e-5)


def test_hartree_fock_with_the_held_real_space_interaction_keeps_the_bits_of_transforming_it_again():
    """The real-space interaction transformed once and handed in gives the Hartree-Fock terms of transforming it anew,
    also for the term of V^q alone, and leaves the interactions as they were."""
    nb, nk = 2, (3, 2, 1)
    config.lattice.nk = nk
    config.sys.n_bands = nb
    rng = np.random.default_rng(16)
    u_loc = LocalInteraction(rng.standard_normal((nb, nb, nb, nb)), SpinChannel.NONE)
    v_nonloc = Interaction(rng.standard_normal((6, nb, nb, nb, nb)), SpinChannel.NONE, nk, True)
    config.sys.occ_k = rng.standard_normal((*nk, nb, nb)) + 1j * rng.standard_normal((*nk, nb, nb))
    config.sys.occ = config.sys.occ_k.mean(axis=(0, 1, 2))
    v_before = v_nonloc.mat.copy()
    for u in (u_loc, LocalInteraction(np.zeros_like(u_loc.mat))):
        held = sde_kernels.real_space_interaction(u, v_nonloc)
        for _ in range(2):
            assert all(
                np.array_equal(a, b)
                for a, b in zip(get_hartree_fock(u, v_nonloc, w_r_mat=held), get_hartree_fock(u, v_nonloc))
            )
    assert np.array_equal(v_nonloc.mat, v_before)


def _constant_chi(mat: np.ndarray):
    """Builds a physical-susceptibility stand-in whose copy and BZ/frequency reductions are identities."""
    chi = MagicMock(mat=mat)
    for name in ("copy", "map_to_full_bz", "to_half_niw_range", "take_first_wn"):
        getattr(chi, name).return_value = chi
    return chi


def test_ornstein_zernike_fit_aggregates_nonconverged_warnings(monkeypatch):
    """All non-converging OZ fits collapse into a single aggregated warning instead of one log per orbital."""
    config.sys.n_bands = 2
    logger = MagicMock()
    monkeypatch.setattr(config, "logger", logger, raising=False)
    monkeypatch.setattr(nonlocal_sde.opt, "curve_fit", MagicMock(side_effect=RuntimeError("forced non-convergence")))

    perform_ornstein_zernike_fit(_constant_chi(np.ones((2, 2, 1, 2, 2, 2, 2), dtype=np.complex64)))

    logger.warning.assert_called_once()
    msg = logger.warning.call_args.args[0]
    assert "16 orbital combination(s)" in msg
    assert "(1, 1, 1, 1)" in msg and "(2, 2, 2, 2)" in msg  # 1-based orbital labels, not 0-based


def test_ornstein_zernike_fit_logs_no_warning_when_all_converge(monkeypatch):
    """A fully converging set of OZ fits emits no warning at all (the aggregation guard stays silent)."""
    config.sys.n_bands = 2
    logger = MagicMock()
    monkeypatch.setattr(config, "logger", logger, raising=False)
    monkeypatch.setattr(nonlocal_sde.opt, "curve_fit", MagicMock(return_value=(np.array([1.0, 2.0]), None)))

    perform_ornstein_zernike_fit(_constant_chi(np.ones((2, 2, 1, 2, 2, 2, 2), dtype=np.complex64)))

    logger.warning.assert_not_called()


def test_ornstein_zernike_fit_fits_the_static_slice_of_the_unfolded_susceptibility(monkeypatch, tmp_path):
    """Selecting the static slice before the unfold hands curve_fit the same data as unfolding every slice first."""
    config.sys.n_bands = 2
    config.output.output_path = str(tmp_path)
    config.lattice.k_grid = bz.KGrid((4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    rng = np.random.default_rng(5)
    shape = (config.lattice.k_grid.nk_irr, 2, 2, 2, 2, 3)
    chi = FourPoint(
        (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64),
        SpinChannel.MAGN,
        (4, 4, 1),
        1,
        0,
        full_niw_range=False,
        has_compressed_q_dimension=True,
    )
    fitted = []
    monkeypatch.setattr(
        nonlocal_sde.opt, "curve_fit", lambda f, x, y, p0: fitted.append(y.copy()) or (np.array([1.0, 2.0]), None)
    )

    perform_ornstein_zernike_fit(chi)

    ref = chi.copy().map_to_full_bz(config.lattice.k_grid).to_half_niw_range().take_first_wn().mat.real
    expected = [ref[..., idx[0], idx[1], idx[2], idx[3]].flatten() for idx in np.ndindex((2, 2, 2, 2))]
    assert len(fitted) == 16
    assert all(np.array_equal(f, e) for f, e in zip(fitted, expected))


def test_rpa_susceptibility_dresses_the_frequency_summed_bubble_with_the_channel_interaction(monkeypatch):
    """For one band the saved RPA susceptibility is chi0 / (1 + (U_r + V_r) chi0) of the frequency-summed bubble."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    saved = {}
    monkeypatch.setattr(FourPoint, "save", lambda self, name, output_dir: saved.__setitem__(name, self.mat.copy()))
    rng = np.random.default_rng(12)
    nq, nw = 3, 2
    chi0 = FourPoint(
        (0.2 + rng.random((nq, 1, 1, 1, 1, nw)) + 0.1j * rng.standard_normal((nq, 1, 1, 1, 1, nw))),
        SpinChannel.NONE,
        (nq, 1, 1),
        1,
        0,
        False,
        True,
        True,
    )
    u_loc = LocalInteraction(np.full((1, 1, 1, 1), 1.3), SpinChannel.NONE)
    v_nonloc = Interaction(0.2 * rng.standard_normal((nq, 1, 1, 1, 1)), SpinChannel.NONE, (nq, 1, 1), True)
    dist = mpi_utils.MpiDistributor(ntasks=nq, comm=create_comm_mock())
    nonlocal_sde.calculate_and_save_chi_q_r_rpa(chi0, u_loc, v_nonloc, dist)
    for channel in (SpinChannel.DENS, SpinChannel.MAGN):
        u = u_loc.as_channel(channel).mat.ravel()[0] + v_nonloc.as_channel(channel).mat.reshape(nq, 1)
        expected = chi0.mat.reshape(nq, nw) / (1.0 + u * chi0.mat.reshape(nq, nw))
        assert np.allclose(saved[f"chi_rpa_q_{channel.value}"].reshape(nq, nw), expected, atol=1e-6)


def test_rpa_susceptibility_vanishes_where_the_bubble_does_instead_of_inverting_it(monkeypatch):
    """A vanishing bubble block, as one band's whole frequency sum at q = 0 and w != 0, gives a vanishing RPA chi."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    saved = {}
    monkeypatch.setattr(FourPoint, "save", lambda self, name, output_dir: saved.__setitem__(name, self.mat.copy()))
    chi0_mat = np.full((2, 1, 1, 1, 1, 2), 0.4 + 0.0j)
    chi0_mat[0, ..., 1] = 0.0
    chi0 = FourPoint(chi0_mat, SpinChannel.NONE, (2, 1, 1), 1, 0, False, True, True)
    u_loc = LocalInteraction(np.full((1, 1, 1, 1), 1.3), SpinChannel.NONE)
    v_nonloc = Interaction(np.zeros((2, 1, 1, 1, 1)), SpinChannel.NONE, (2, 1, 1), True)
    dist = mpi_utils.MpiDistributor(ntasks=2, comm=create_comm_mock())

    nonlocal_sde.calculate_and_save_chi_q_r_rpa(chi0, u_loc, v_nonloc, dist)

    for channel in (SpinChannel.DENS, SpinChannel.MAGN):
        expected = chi0_mat.reshape(2, 2) / (1.0 + u_loc.as_channel(channel).mat.ravel()[0] * chi0_mat.reshape(2, 2))
        assert np.allclose(saved[f"chi_rpa_q_{channel.value}"].reshape(2, 2), expected, atol=1e-6)


def test_rpa_susceptibility_skips_a_channel_singular_at_a_stoner_pole_with_a_warning(monkeypatch):
    """With U = 2 and chi0 = 0.5, 1 + U_magn chi0 vanishes: the magnetic file is skipped, the density one written."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    saved = {}
    monkeypatch.setattr(FourPoint, "save", lambda self, name, output_dir: saved.__setitem__(name, self.mat.copy()))
    chi0 = FourPoint(np.full((2, 1, 1, 1, 1, 1), 0.5 + 0.0j), SpinChannel.NONE, (2, 1, 1), 1, 0, False, True, True)
    u_loc = LocalInteraction(np.full((1, 1, 1, 1), 2.0), SpinChannel.NONE)
    v_nonloc = Interaction(np.zeros((2, 1, 1, 1, 1)), SpinChannel.NONE, (2, 1, 1), True)
    dist = mpi_utils.MpiDistributor(ntasks=2, comm=create_comm_mock())

    nonlocal_sde.calculate_and_save_chi_q_r_rpa(chi0, u_loc, v_nonloc, dist)

    assert set(saved) == {"chi_rpa_q_dens"}
    assert np.allclose(saved["chi_rpa_q_dens"], 0.5 / (1.0 + 2.0 * 0.5))
    config.logger.warning.assert_called_once()
    assert "chi_rpa_q_magn is not written" in config.logger.warning.call_args.args[0]


def test_bubble_tail_completes_the_box_sum_of_a_band_at_the_chemical_potential(monkeypatch):
    """For G = 1/(i v) the box-summed bubble plus its tail is the whole sum: beta/4 at w = 0, zero at w != 0."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    beta, nk, no, niw, niv = 3.0, 2, 2, 4, 5
    g = np.eye(no)[..., None] / (1j * MFHelper.vn(niv + niw, beta))
    giwk = GreensFunction(np.broadcast_to(g, (nk, 1, 1) + g.shape).copy(), calc_filling=False, nk=(nk, 1, 1), beta=beta)
    dist = mpi_utils.MpiDistributor(ntasks=nk, comm=create_comm_mock())
    bubble = nonlocal_sde.BubbleGenerator.create_generalized_chi0_q_fft(
        dist, giwk, niw, niv, bz.KGrid((nk, 1, 1), symmetries=[]), beta
    )
    summed = bubble.sum_over_all_vn(beta).scale(1.0 / beta)

    summed.add(sde_kernels.create_bubble_tail(no, niw, niv, beta), copy=False)

    whole = np.einsum("ad,bc,w->abcdw", np.eye(no), np.eye(no), np.where(np.arange(niw + 1) == 0, beta / 4, 0.0))
    assert np.allclose(summed.mat, whole[None], atol=1e-12)


def test_rpa_susceptibilities_are_graser_spin_and_charge_rpa_without_inversion(monkeypatch):
    """The magnetic and density RPA susceptibilities are Graser's chi_1 and chi_0 (eqs. 19, 20) at reversed w."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    beta = config.sys.beta = 4.0
    nk, niw, niv = 4, 3, 6
    q_grid = bz.KGrid((nk, 1, 1), symmetries=[])
    q_list = q_grid.get_irrq_list()
    g = chain_without_inversion_green(nk, beta, 0.15, niv + niw)
    giwk = GreensFunction(g.copy(), calc_filling=False, nk=(nk, 1, 1), beta=beta)
    bubble = nonlocal_sde.BubbleGenerator.create_generalized_chi0_q_loop(giwk, niw, niv, q_list, q_grid, beta)
    summed = bubble.sum_over_all_vn(beta).scale(1.0 / beta)
    u_loc = LocalInteraction(general_su2_u(2, 2.0, 1.3, 0.35, 0.25))
    v_nonloc = Interaction(np.zeros((nk,) + (2,) * 4), SpinChannel.NONE, (nk, 1, 1), True)

    chi_d, chi_m = (
        sde_kernels.create_rpa_susceptibility(summed, u_loc, v_nonloc, channel).mat
        for channel in (SpinChannel.DENS, SpinChannel.MAGN)
    )

    u_s, u_c = (u.reshape(4, 4) for u in graser_spin_charge_u(2, 2.0, 1.3, 0.35, 0.25))
    for iq, q in enumerate(q_list):
        for w in range(niw + 1):
            x = graser_bubble(g, q, -w, niv).reshape(4, 4)
            chi_1 = (x @ np.linalg.inv(np.eye(4) - u_s @ x)).reshape((2,) * 4).transpose(0, 1, 3, 2)
            chi_0 = (x @ np.linalg.inv(np.eye(4) + u_c @ x)).reshape((2,) * 4).transpose(0, 1, 3, 2)
            assert np.allclose(chi_m[iq, ..., w], chi_1, atol=1e-12)
            assert np.allclose(chi_d[iq, ..., w], chi_0, atol=1e-12)


def test_static_stoner_factors_are_the_largest_eigenvalues_of_graser_u_s_chi0_and_minus_u_c_chi0(monkeypatch):
    """Magnetic and density Stoner factors are the largest eigenvalues of Graser's U^s chi0 and -U^c chi0 at w = 0."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    beta = config.sys.beta = 4.0
    nk, niw, niv = 4, 3, 6
    q_grid = bz.KGrid((nk, 1, 1), symmetries=[])
    q_list = q_grid.get_irrq_list()
    g = chain_without_inversion_green(nk, beta, 0.15, niv + niw)
    giwk = GreensFunction(g.copy(), calc_filling=False, nk=(nk, 1, 1), beta=beta)
    bubble = nonlocal_sde.BubbleGenerator.create_generalized_chi0_q_loop(giwk, niw, niv, q_list, q_grid, beta)
    summed = bubble.sum_over_all_vn(beta).scale(1.0 / beta)
    u_loc = LocalInteraction(general_su2_u(2, 2.0, 1.3, 0.35, 0.25))
    v_nonloc = Interaction(np.zeros((nk,) + (2,) * 4), SpinChannel.NONE, (nk, 1, 1), True)

    u_s, u_c = (u.reshape(4, 4) for u in graser_spin_charge_u(2, 2.0, 1.3, 0.35, 0.25))
    x = [graser_bubble(g, q, 0, niv).reshape(4, 4) for q in q_list]
    for channel, u in ((SpinChannel.MAGN, u_s), (SpinChannel.DENS, -u_c)):
        expected = max(np.linalg.eigvals(u @ x_q).real.max() for x_q in x)
        assert np.isclose(nonlocal_sde.static_stoner_factor(summed, u_loc, v_nonloc, channel), expected, atol=1e-12)


@pytest.mark.parametrize(
    "chi0_max, repair, warns",
    [(0.5, None, False), (0.9, None, True), (0.9, "lambda", False), (0.9, "annealer", False)],
)
def test_stoner_monitor_warns_past_the_pole_unless_a_correction_moves_it(monkeypatch, chi0_max, repair, warns):
    """A static Stoner factor of at least 1 warns, unless a lambda correction or the annealer moves the pole."""
    logger = MagicMock()
    monkeypatch.setattr(config, "logger", logger, raising=False)
    monkeypatch.setattr(config.lambda_correction, "perform_lambda_correction", repair == "lambda")
    monkeypatch.setattr(config.stabilization, "use_lambda_correction", False)
    monkeypatch.setattr(config.stabilization, "use_chi_phys_restriction", False)
    chi0_mat = np.zeros((2, 1, 1, 1, 1, 2), dtype=complex)
    chi0_mat[..., 0] = np.array([0.4, chi0_max])[:, None, None, None, None]
    chi0 = FourPoint(chi0_mat, SpinChannel.NONE, (2, 1, 1), 1, 0, False, True, True)
    u_loc = LocalInteraction(np.full((1, 1, 1, 1), 1.3), SpinChannel.NONE)
    v_nonloc = Interaction(np.zeros((2, 1, 1, 1, 1)), SpinChannel.NONE, (2, 1, 1), True)
    dist = mpi_utils.MpiDistributor(ntasks=2, comm=create_comm_mock())
    annealer = MagicMock() if repair == "annealer" else None

    # one band: the magnetic factor is U max chi0, 0.65 or 1.17
    nonlocal_sde._monitor_stoner_factor(chi0, u_loc, v_nonloc, SpinChannel.MAGN, dist, annealer)

    assert logger.warning.called == warns


def _tiny_sigma_and_ek(nb=1, niv=4):
    """Builds a minimal single-k self-energy and dispersion for the Dyson build."""
    sigma = SelfEnergy(np.zeros((1, 1, 1, nb, nb, 2 * niv), dtype=np.complex64), calc_smom=False, beta=10.0)
    ek = np.zeros((1, 1, 1, nb, nb), dtype=np.complex64)
    return sigma, ek


def test_build_giwk_full_shared_single_rank_matches_direct_dyson():
    """With node-sharing on but a single-rank node, the giwk is bit-parity with the direct Dyson build (no window)."""
    sigma, ek = _tiny_sigma_and_ek()
    comm = create_comm_mock()

    giwk, win, node_comm = build_giwk_full(comm, sigma, 0.3, ek, 10.0)

    assert win is None
    assert np.array_equal(giwk.mat, GreensFunction.get_g_full(sigma, 0.3, ek, 10.0).mat)
    release_shared_giwk(win, node_comm)  # must not raise on the single-rank / mock path


def test_build_giwk_full_keeps_no_self_energy_so_its_copies_never_duplicate_sigma():
    """The proposal's Green's function holds the dispersion but no self-energy, so a frequency cut copies no Sigma."""
    sigma, ek = _tiny_sigma_and_ek(niv=8)
    giwk, win, node_comm = build_giwk_full(create_comm_mock(), sigma, 0.3, ek, 10.0)
    cut = giwk.cut_niv(4)
    assert giwk._sigma is None and cut._sigma is None and np.array_equal(cut._ek, ek)
    release_shared_giwk(win, node_comm)


@pytest.mark.parametrize(
    "nk, local, compressed, orbitals",
    [
        ((3, 2, 2), False, True, None),
        ((3, 2, 2), False, False, [0, 2]),
        ((3, 2, 2), True, False, None),
        ((3, 1, 1), False, True, None),
    ],
)
@pytest.mark.parametrize("hostnames", [["n0", "n0", "n1"], ["n0"] * 4])
def test_build_giwk_full_node_ranks_fill_the_window_with_the_bits_of_the_single_rank_build(
    nk, local, compressed, orbitals, hostnames, monkeypatch
):
    """Every node rank inverts its share of the momenta into the window, which holds the bits of the one-rank build."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(config.sys, "correlated_orbitals", None if orbitals is None else np.array(orbitals))
    rng = np.random.default_rng(11)
    nb, n_orb, niv, beta = 2, 3 if orbitals else 2, 5, 10.0
    shape = ((1, 1, 1) if local else nk) + (nb, nb, 2 * niv)
    sigma_mat = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    ek = rng.standard_normal((*nk, n_orb, n_orb)) + 1j * rng.standard_normal((*nk, n_orb, n_orb))

    def make_sigma() -> SelfEnergy:
        sigma = SelfEnergy(sigma_mat.copy(), (1, 1, 1) if local else nk, calc_smom=False, beta=beta)
        return sigma.compress_q_dimension() if compressed else sigma

    expected = GreensFunction.get_g_full(make_sigma(), 0.3, ek, beta, orbitals=config.sys.correlated_orbitals).mat
    shares, dyson = [], GreensFunction.get_g_full
    monkeypatch.setattr(
        GreensFunction,
        "get_g_full",
        staticmethod(lambda s, m, e, *a, **kw: shares.append(e.shape[0]) or dyson(s, m, e, *a, **kw)),
    )

    def fn(comm, rank):
        giwk, win, node_comm = build_giwk_full(comm, make_sigma(), 0.3, ek, beta)
        result = giwk.mat.copy()
        giwk.mat = None
        release_shared_giwk(win, node_comm)
        return result

    _, results = run_parallel(len(hostnames), fn, hostnames=hostnames)
    assert all(np.array_equal(result, expected) for result in results)
    n, sizes = int(np.prod(nk)), [hostnames.count(host) for host in dict.fromkeys(hostnames)]
    expected_shares = [(r + 1) * n // s - r * n // s for s in sizes for r in range(s)]
    assert sorted(shares) == sorted(share for share in expected_shares if share)


def test_release_shared_giwk_without_sharing_is_noop():
    """Releasing a non-shared giwk (both handles None) is a safe no-op."""
    release_shared_giwk(None, None)


def test_release_shared_giwk_frees_window_and_communicator():
    """With a window allocated, _release barriers (so no rank still reads), frees the window, then the node comm."""
    win, node_comm = MagicMock(), MagicMock()
    release_shared_giwk(win, node_comm)
    node_comm.Barrier.assert_called_once()
    win.Free.assert_called_once()
    node_comm.Free.assert_called_once()


def test_cut_and_reshare_giwk_without_sharing_is_a_plain_cut():
    """Without a node communicator, cut_and_reshare_giwk is a plain per-rank cut and allocates no window."""
    sigma, ek = _tiny_sigma_and_ek(niv=8)
    giwk = GreensFunction.get_g_full(sigma, 0.3, ek, 10.0)
    cut, win = cut_and_reshare_giwk(giwk, None, None, 4)
    assert win is None
    assert cut.niv == 4
    assert np.array_equal(cut.mat, GreensFunction.get_g_full(sigma, 0.3, ek, 10.0).cut_niv(4).mat)


def test_cut_and_reshare_giwk_shared_single_rank_matches_plain_cut():
    """With a single-rank node communicator the cut giwk matches the plain cut and needs no window."""
    sigma, ek = _tiny_sigma_and_ek(niv=8)
    giwk = GreensFunction.get_g_full(sigma, 0.3, ek, 10.0)
    cut, win = cut_and_reshare_giwk(giwk, None, create_comm_mock(), 4)
    assert win is None
    assert cut.niv == 4
    assert np.array_equal(cut.mat, GreensFunction.get_g_full(sigma, 0.3, ek, 10.0).cut_niv(4).mat)


def _bse_assembly_inputs(rng, o=2, nqi=3, nw=3, niv=2, beta=12.5, channel=SpinChannel.DENS):
    """Builds (gamma [full niw], gchi0_q_inv [half niw, 1 vn], u_loc, v_nonloc) for the BSE-matrix assembly tests."""
    config.sys.beta = beta
    gamma_shape = (o, o, o, o, 2 * nw - 1, 2 * niv, 2 * niv)
    gamma_mat = rng.standard_normal(gamma_shape) + 1j * rng.standard_normal(gamma_shape)
    gamma = LocalFourPoint(gamma_mat, channel, 1, 2, True, True)
    chi0_shape = (nqi, o, o, o, o, nw, 2 * niv)
    chi0_mat = rng.standard_normal(chi0_shape) + 1j * rng.standard_normal(chi0_shape)
    gchi0_q_inv = FourPoint(chi0_mat, SpinChannel.NONE, (nqi, 1, 1), 1, 1, False, True, True)
    u_loc = LocalInteraction(rng.standard_normal((o,) * 4), SpinChannel.NONE)
    v_nonloc = Interaction(rng.standard_normal((nqi,) + (o,) * 4), SpinChannel.NONE, (nqi, 1, 1), True)
    return gamma, gchi0_q_inv, u_loc, v_nonloc


def _bse_assembly_reference(gamma, gchi0_q_inv, u_loc):
    """Evaluates the pre-fusion two-block expression (chi0^-1 + Gamma/beta^2) - U_r/beta^2 via the object API."""
    beta = config.sys.beta
    return (gchi0_q_inv.copy() + 1.0 / beta**2 * gamma.copy()) - 1.0 / beta**2 * u_loc.as_channel(gamma.channel)


def test_create_inverse_auxiliary_chi_r_q_matches_two_block_expression():
    """The fused single-block BSE assembly is bit-equal to the former add/extend/subtract chain, inputs untouched."""
    rng = np.random.default_rng(21)
    gamma, gchi0_q_inv, u_loc, v_nonloc = _bse_assembly_inputs(rng)
    gamma_before, chi0_before = gamma.mat.copy(), gchi0_q_inv.mat.copy()
    ref = _bse_assembly_reference(gamma, gchi0_q_inv, u_loc)
    u_r = u_loc.as_channel(gamma.channel)
    fused = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma, gchi0_q_inv, u_r)
    assert np.array_equal(fused.mat, ref.mat)
    assert fused.channel == SpinChannel.DENS
    assert not fused.full_niw_range and fused.num_vn_dimensions == 2
    assert np.array_equal(gamma.mat, gamma_before) and gamma.full_niw_range
    assert np.array_equal(gchi0_q_inv.mat, chi0_before) and gchi0_q_inv.num_vn_dimensions == 1


def test_create_inverse_auxiliary_chi_r_q_accepts_half_niw_gamma():
    """A gamma already in the half bosonic range assembles identically to its full-range twin."""
    rng = np.random.default_rng(22)
    gamma, gchi0_q_inv, u_loc, _ = _bse_assembly_inputs(rng)
    u_r = u_loc.as_channel(gamma.channel)
    full = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma, gchi0_q_inv, u_r)
    half = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma.copy().to_half_niw_range(), gchi0_q_inv, u_r)
    assert np.array_equal(full.mat, half.mat)


def test_create_auxiliary_chi_r_q_matches_explicit_reference():
    """The full-inversion variant reproduces the explicit two-block expression inverted in compound space."""
    rng = np.random.default_rng(24)
    gamma, gchi0_q_inv, u_loc, _ = _bse_assembly_inputs(rng)
    ref = _bse_assembly_reference(gamma, gchi0_q_inv, u_loc).invert(False)
    out = sde_kernels.create_auxiliary_chi_r_q(gamma, gchi0_q_inv, u_loc)
    assert np.allclose(out.mat, ref.mat, atol=1e-10)


def test_auxiliary_chi_r_q_chain_resums_to_the_ladder_with_the_nonlocal_rung():
    """[(sum chi*)^-1 + U_r + V_r]^-1 equals the summed BSE with Gamma^w_r + V^q_r (the rung enters via chi_phys)."""
    rng = np.random.default_rng(25)
    gamma, gchi0_q_inv, u_loc, v_nonloc = _bse_assembly_inputs(rng)
    beta, channel = config.sys.beta, gamma.channel
    chi_star_sum = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, gchi0_q_inv, u_loc).sum_over_all_vn(beta)
    # zero shell correction (same sum added and subtracted); direct = chi0^-1 + (Gamma^w + V_r)/beta^2 via -V_r
    chain = sde_kernels.create_generalized_chi_q_with_shell_correction(
        chi_star_sum, chi_star_sum, chi_star_sum, u_loc, v_nonloc
    )
    direct = (
        sde_kernels.create_inverse_auxiliary_chi_r_q(gamma, gchi0_q_inv, -v_nonloc.as_channel(channel))
        .invert(False)
        .sum_over_all_vn(beta)
    )
    assert np.allclose(chain.mat, direct.mat, atol=1e-8)


def _middle_inputs(o: int, q: int, nw: int, seed: int):
    """Random summed Gamma ladder X_G (density), bubble sums, U and V(q) for the ladder-vertex middle tests."""
    rng = np.random.default_rng(seed)
    c = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
    meta = ((q, 1, 1), 1, 0, False, True, True)
    x_g = FourPoint(0.3 * c(q, o, o, o, o, nw), SpinChannel.DENS, *meta)
    sums = [FourPoint(0.1 * c(q, o, o, o, o, nw), SpinChannel.NONE, *meta) for _ in range(2)]
    v_nonloc = Interaction(0.1 * rng.standard_normal((q,) + (o,) * 4), SpinChannel.NONE, (q, 1, 1), True)
    return x_g, sums, LocalInteraction(rng.standard_normal((o,) * 4)), v_nonloc


def _auxiliary_middle(x_g, u_loc, v_nonloc, chi_hat, mass=None):
    """The auxiliary form (1 - U X_G)^-1 (U~ - U~ chi^ U~)(1 - X_G U)^-1 - (1 - U X_G)^-1 U of the vertex middle, with
    U~ = U + V(q), plus the static mass when given."""
    u_r = u_loc.as_channel(x_g.channel)
    u_tot = u_r + v_nonloc.as_channel(x_g.channel)
    if mass is not None:
        u_tot = u_tot + mass
    one = LocalInteraction(np.einsum("ad,bc->abcd", np.eye(x_g.n_bands), np.eye(x_g.n_bands)))
    left = ((u_r @ x_g).scale(-1.0) + one).invert()
    right = ((x_g @ u_r).scale(-1.0) + one).invert()
    return left @ ((u_tot @ chi_hat @ u_tot).scale(-1.0) + u_tot) @ right - left @ u_r


@pytest.mark.parametrize("o", [1, 2])
@pytest.mark.parametrize("lam", [0.0, 0.3])
def test_ladder_vertex_middle_is_the_auxiliary_separable_part_of_the_vertex(monkeypatch, o, lam):
    """Y equals (1 - U X_G)^-1 (U~ - U~ chi^ U~)(1 - X_G U)^-1 - (1 - U X_G)^-1 U, the auxiliary form, with and
    without a lambda-corrected chi^."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    x_g, (full, core), u_loc, v_nonloc = _middle_inputs(o, 3, 4, 41)
    x_star = (x_g.invert() - u_loc.as_channel(SpinChannel.DENS)).invert()
    chi = sde_kernels.create_generalized_chi_q_with_shell_correction(x_star, full, core, u_loc, v_nonloc)
    one = LocalInteraction(np.einsum("ad,bc->abcd", np.eye(o), np.eye(o)))
    chi_hat = (chi.invert() + one.scale(lam, copy=True)).invert()

    middle = sde_kernels.create_ladder_vertex_middle(x_g, full, core, u_loc, v_nonloc, chi, chi_hat)

    ref = _auxiliary_middle(x_g, u_loc, v_nonloc, chi_hat)
    assert middle.channel == SpinChannel.DENS and middle.num_vn_dimensions == 0
    assert np.allclose(middle.mat, ref.mat, rtol=0.0, atol=1e-12 * np.abs(ref.mat).max())


def test_ladder_vertex_middle_stays_well_conditioned_at_a_zero_of_the_auxiliary_ladder(monkeypatch):
    """At 1 - U X_G = 1e-9, where the auxiliary ladder is singular, the complex64 middle matches the complex128 one,
    while the auxiliary form cannot even be formed in complex64, where U X_G rounds to one."""
    x_g, (full, core), _, _ = _middle_inputs(1, 1, 1, 42)
    x, u = 0.4, (1.0 - 1e-9) / 0.4
    out = {}
    for dtype in (np.complex64, np.complex128):
        monkeypatch.setattr("dgamore.n_point_base.DTYPE", dtype)
        x_g.mat, full.mat, core.mat = np.full((1,) * 6, x), np.full((1,) * 6, 0.05), np.zeros((1,) * 6)
        v_nonloc = Interaction(np.zeros((1,) * 5), SpinChannel.NONE, (1, 1, 1), True)
        u_loc = LocalInteraction(np.full((1,) * 4, u))
        chi = sde_kernels.create_generalized_chi_q_with_shell_correction(x_g, full, core, u_loc, v_nonloc)
        out[dtype] = sde_kernels.create_ladder_vertex_middle(x_g, full, core, u_loc, v_nonloc, chi, chi).mat
        if dtype is np.complex64:
            with pytest.raises(np.linalg.LinAlgError):
                _auxiliary_middle(x_g, u_loc, v_nonloc, chi)
    assert np.allclose(out[np.complex64], out[np.complex128], rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("o", [1, 2])
def test_gamma_ladder_chi_is_the_shell_corrected_auxiliary_chi(monkeypatch, o):
    """[X_G + S (1 - U X_G)] D^-1 equals the shell correction of the auxiliary sum X* = (X_G^-1 - U)^-1."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    x_g, (full, core), u_loc, v_nonloc = _middle_inputs(o, 3, 4, 43)
    x_star = (x_g.invert() - u_loc.as_channel(SpinChannel.DENS)).invert()
    ref = sde_kernels.create_generalized_chi_q_with_shell_correction(x_star, full, core, u_loc, v_nonloc)

    chi = sde_kernels.create_shell_corrected_chi_from_gamma_ladder(x_g, full, core, u_loc, v_nonloc)

    assert chi.channel == SpinChannel.DENS and chi.num_vn_dimensions == 0
    assert np.allclose(chi.mat, ref.mat, rtol=0.0, atol=1e-12 * np.abs(ref.mat).max())


def test_gamma_ladder_chi_stays_well_conditioned_at_a_zero_of_the_auxiliary_ladder(monkeypatch):
    """At 1 - U X_G = 1e-9, where the auxiliary ladder is singular, the complex64 chi matches the complex128 one,
    while the auxiliary sum X* = X_G (1 - U X_G)^-1 cannot even be formed in complex64, where U X_G rounds to one."""
    x_g, (full, core), _, _ = _middle_inputs(1, 1, 1, 42)
    out = {}
    for dtype in (np.complex64, np.complex128):
        monkeypatch.setattr("dgamore.n_point_base.DTYPE", dtype)
        x_g.mat, full.mat, core.mat = np.full((1,) * 6, 0.4), np.full((1,) * 6, 0.05), np.zeros((1,) * 6)
        v_nonloc = Interaction(np.zeros((1,) * 5), SpinChannel.NONE, (1, 1, 1), True)
        u_loc = LocalInteraction(np.full((1,) * 4, (1.0 - 1e-9) / 0.4))
        out[dtype] = sde_kernels.create_shell_corrected_chi_from_gamma_ladder(x_g, full, core, u_loc, v_nonloc).mat
        if dtype is np.complex64:
            one = LocalInteraction(np.ones((1,) * 4))
            with pytest.raises(np.linalg.LinAlgError):
                x_star = x_g @ ((u_loc.as_channel(SpinChannel.DENS) @ x_g).scale(-1.0) + one).invert()
                sde_kernels.create_generalized_chi_q_with_shell_correction(x_star, full, core, u_loc, v_nonloc)
    assert np.allclose(out[np.complex64], out[np.complex128], rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("o", [1, 2])
@pytest.mark.parametrize("lam", [0.0, 0.3])
def test_pole_free_kernel_is_the_auxiliary_kernel(monkeypatch, o, lam):
    """gamma_G Y_K in the kernel equals gamma* - gamma* U~ chi^ with gamma* = gamma_G (1 - U X_G)^-1, with and
    without a lambda-corrected chi^."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    x_g, (full, core), u_loc, v_nonloc = _middle_inputs(o, 3, 4, 44)
    u_r = u_loc.as_channel(SpinChannel.DENS)
    one = LocalInteraction(np.einsum("ad,bc->abcd", np.eye(o), np.eye(o)))
    x_star = (x_g.invert() - u_r).invert()
    chi = sde_kernels.create_generalized_chi_q_with_shell_correction(x_star, full, core, u_loc, v_nonloc)
    chi_hat = (chi.invert() + one.scale(lam, copy=True)).invert()
    rng = np.random.default_rng(45)
    vrg_mat = rng.standard_normal((3,) + (o,) * 4 + (4, 6)) + 0j
    vrg_g = FourPoint(vrg_mat, SpinChannel.DENS, (3, 1, 1), 1, 1, False, True, True)
    vrg_star = vrg_g @ ((u_r @ x_g).scale(-1.0) + one).invert()
    ref = sde_kernels.calculate_kernel_r_q(vrg_star, chi_hat, v_nonloc, u_loc)

    middle = sde_kernels.create_kernel_middle(x_g, full, core, u_loc, v_nonloc, chi, chi_hat)
    out = sde_kernels.calculate_pole_free_kernel_r_q(vrg_g, middle, v_nonloc, u_loc)

    assert np.allclose(out.mat, ref.mat, rtol=0.0, atol=1e-12 * np.abs(ref.mat).max())


def _mass_inputs(o: int, seed: int):
    """The middle-test inputs of _middle_inputs, the chi of the ladder of Gamma alone and a static mass in its channel."""
    x_g, (full, core), u_loc, v_nonloc = _middle_inputs(o, 3, 4, seed)
    chi = sde_kernels.create_shell_corrected_chi_from_gamma_ladder(x_g, full, core, u_loc, v_nonloc)
    mass = LocalInteraction(0.3 * np.random.default_rng(seed + 1).standard_normal((o,) * 4), SpinChannel.DENS)
    return x_g, full, core, u_loc, v_nonloc, chi, mass


@pytest.mark.parametrize("o", [1, 2])
def test_gamma_ladder_chi_with_a_mass_is_the_mass_corrected_chi(monkeypatch, o):
    """The ladder of Gamma + Lambda (the mass a frequency-constant shift of the irreducible vertex) has the
    susceptibility (chi^-1 + Lambda)^-1; a zero mass leaves the result bit-identical."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    x_g, full, core, u_loc, v_nonloc, chi, mass = _mass_inputs(o, 47)

    shifted = sde_kernels.create_shell_corrected_chi_from_gamma_ladder(x_g, full, core, u_loc, v_nonloc, mass)
    zero = mass.scale(0.0, copy=True)
    unshifted = sde_kernels.create_shell_corrected_chi_from_gamma_ladder(x_g, full, core, u_loc, v_nonloc, zero)

    ref = (chi.invert() + mass).invert()
    assert np.allclose(shifted.mat, ref.mat, rtol=0.0, atol=1e-12 * np.abs(ref.mat).max())
    assert np.array_equal(unshifted.mat, chi.mat)


@pytest.mark.parametrize("o", [1, 2])
def test_middles_with_a_mass_are_the_auxiliary_middles_of_the_shifted_vertex(monkeypatch, o):
    """With the mass in the irreducible vertex and the mass-corrected chi^ read as chi, the kernel bracket is
    gamma* - gamma* (U~ + Lambda) chi^ (the kernel still attaching the bare U~) and the vertex middle the auxiliary one
    with U~ + Lambda; a zero mass leaves both bit-identical."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    x_g, full, core, u_loc, v_nonloc, chi, mass = _mass_inputs(o, 48)
    chi_hat = (chi.invert() + mass).invert()
    u_r = u_loc.as_channel(SpinChannel.DENS)
    u_tot = u_r + v_nonloc.as_channel(SpinChannel.DENS)
    one = LocalInteraction(np.einsum("ad,bc->abcd", np.eye(o), np.eye(o)))
    vrg_mat = np.random.default_rng(49).standard_normal((3,) + (o,) * 4 + (4, 6)) + 0j
    vrg_g = FourPoint(vrg_mat, SpinChannel.DENS, (3, 1, 1), 1, 1, False, True, True)
    vrg_star = vrg_g @ ((u_r @ x_g).scale(-1.0) + one).invert()
    parts = (x_g, full, core, u_loc, v_nonloc, chi_hat, chi_hat)

    kernel_middle = sde_kernels.create_kernel_middle(*parts, mass=mass)
    vertex_middle = sde_kernels.create_ladder_vertex_middle(*parts, mass=mass)

    kernel = sde_kernels.calculate_pole_free_kernel_r_q(vrg_g, kernel_middle, v_nonloc, u_loc)
    ref = sde_kernels._kernel_from_bracket(vrg_star - vrg_star @ (u_tot + mass) @ chi_hat, u_tot)
    assert np.allclose(kernel.mat, ref.mat, rtol=0.0, atol=1e-12 * np.abs(ref.mat).max())
    ref = _auxiliary_middle(x_g, u_loc, v_nonloc, chi_hat, mass)
    assert np.allclose(vertex_middle.mat, ref.mat, rtol=0.0, atol=1e-12 * np.abs(ref.mat).max())
    zero, plain = mass.scale(0.0, copy=True), (x_g, full, core, u_loc, v_nonloc, chi, chi)
    for build in (sde_kernels.create_kernel_middle, sde_kernels.create_ladder_vertex_middle):
        assert np.array_equal(build(*plain, mass=zero).mat, build(*plain).mat)


@pytest.mark.parametrize("build", ["create_kernel_middle", "create_ladder_vertex_middle"])
def test_middles_form_the_auxiliary_pole_term_only_at_momenta_whose_chi_changed(monkeypatch, build):
    """A momentum with chi^ == chi gets no (1 - U X_G)^-1 term, also where 1 - U X_G is exactly singular; every other
    momentum gets the middle of its own momentum alone."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    x_g, (full, core), _, v_nonloc = _middle_inputs(1, 3, 2, 46)
    u_loc = LocalInteraction(np.full((1,) * 4, 2.0))
    v_nonloc.mat[...] = 0.0
    x_g.mat[1] = 0.5  # 1 - U_r X_G = 0 exactly at the middle momentum
    chi = sde_kernels.create_shell_corrected_chi_from_gamma_ladder(x_g, full, core, u_loc, v_nonloc)
    chi_hat = chi.copy()
    chi_hat.mat[[0, 2]] *= 1.1
    parts = (x_g, full, core, u_loc, v_nonloc, chi, chi_hat)

    middle = getattr(sde_kernels, build)(*parts)

    assert np.isfinite(middle.mat).all()
    for q in range(3):
        alone = [p if p is u_loc else p.take_q_index_slice(q, q + 1) for p in parts]
        ref = getattr(sde_kernels, build)(*alone)
        assert np.allclose(middle.mat[q], ref.mat[0], rtol=1e-14, atol=0.0)


def test_calculate_kernel_r_q_matches_rewired_reference():
    """The kernel equals [gamma(1 - U chi) - 1] right-multiplied by U_r, in the sigma-contraction layout.

    The reference realizes Sigma_{12} ~ sum_{ab} [K U_r]_{1ab2} G_{ab} == sum_{ab} K'_{a12b} G_{ab}, i.e. the
    interaction attaches to the chi*-side pair of the three-leg vertex (Worm's placement) and the stored layout
    is the "abcd->badc" permutation of [K U_r].
    """
    rng = np.random.default_rng(25)
    o, nqi, nw, niv, beta = 2, 3, 3, 2, 12.5
    config.sys.beta = beta
    vrg_shape = (nqi, o, o, o, o, nw, 2 * niv)
    chi_shape = (nqi, o, o, o, o, nw)
    for channel in (SpinChannel.MAGN, SpinChannel.DENS):
        vrg = FourPoint(
            rng.standard_normal(vrg_shape) + 1j * rng.standard_normal(vrg_shape),
            channel,
            (nqi, 1, 1),
            1,
            1,
            False,
            True,
            True,
        )
        chi = FourPoint(
            rng.standard_normal(chi_shape) + 1j * rng.standard_normal(chi_shape),
            channel,
            (nqi, 1, 1),
            1,
            0,
            False,
            True,
            True,
        )
        u_loc = nonlocal_sde.LocalInteraction(rng.standard_normal((o,) * 4), SpinChannel.NONE)
        v_nonloc = Interaction(rng.standard_normal((nqi,) + (o,) * 4), SpinChannel.NONE, (nqi, 1, 1), True)
        u_r = v_nonloc.as_channel(channel) + u_loc.as_channel(channel)
        inner = vrg.copy() - vrg.copy() @ u_r @ chi.copy()
        inner = inner - FourPoint.identity_like(inner)
        ref = inner @ u_r
        # "abcd->badc" on the orbital axes of [q, o1, o2, o3, o4, w, v]
        ref_mat = ref.mat.transpose(0, 2, 1, 4, 3, 5, 6)
        out = sde_kernels.calculate_kernel_r_q(vrg, chi, v_nonloc, u_loc)
        assert np.allclose(out.mat, ref_mat, atol=1e-10)


@pytest.mark.parametrize("channel", [SpinChannel.DENS, SpinChannel.MAGN])
def test_rpa_kernel_is_the_ladder_kernel_at_unit_three_leg_vertex(channel):
    """At gamma = 1 the ladder kernel is the RPA kernel -U^q_r chi U^q_r, the same at every fermionic frequency."""
    rng = np.random.default_rng(31)
    o, nqi, niw, niv = 2, 3, 2, 2
    shape = (nqi, o, o, o, o, niw + 1)
    chi = FourPoint(
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape), channel, (nqi, 1, 1), 1, 0, False, True, True
    )
    u_loc = LocalInteraction(rng.standard_normal((o,) * 4), SpinChannel.NONE)
    v_nonloc = Interaction(rng.standard_normal((nqi,) + (o,) * 4), SpinChannel.NONE, (nqi, 1, 1), True)
    unit = FourPoint.identity(o, niw, niv, nqi, (nqi, 1, 1), num_vn_dimensions=1).set_channel(channel)
    ladder = sde_kernels.calculate_kernel_r_q(unit, chi.copy(), v_nonloc, u_loc)

    out = sde_kernels.calculate_rpa_kernel_r_q(chi, v_nonloc, u_loc)

    assert out.num_vn_dimensions == 0
    assert np.allclose(ladder.mat, out.mat[..., None], atol=1e-5 * np.abs(ladder.mat).max())


def test_vrg_is_the_inverse_bubble_applied_to_the_last_frequency_sum_of_chi_aux():
    """The three-leg vertex equals the inverse bubble contracted with the last-frequency sum of chi*."""
    o, nqi, nw, n2, beta = 2, 3, 3, 4, 12.5
    config.sys.beta = beta
    rng = np.random.default_rng(11)
    shape = (nqi, o, o, o, o, nw, n2, n2)
    chi_star = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    chi0_inv = rng.standard_normal(shape[:-1]) + 1j * rng.standard_normal(shape[:-1])

    sum_last = FourPoint(chi_star.sum(axis=-1) / beta, SpinChannel.DENS, (nqi, 1, 1), 1, 1, False, True, True)
    chi0_inv_fp = FourPoint(chi0_inv.copy(), SpinChannel.NONE, (nqi, 1, 1), 1, 1, False, True, True)

    vrg_left = sde_kernels.create_vrg_r_q(sum_last.copy(), chi0_inv_fp)
    ref_left = np.einsum("qabefwv,qfecdwv->qabcdwv", chi0_inv, chi_star.sum(axis=-1), optimize=True)
    assert np.allclose(vrg_left.mat, ref_left, atol=1e-10)


def test_unused_qloop_sigma_variants_agree():
    """The two unused q-loop self-energy variants (plain and buffered) agree on synthetic data, locking them."""
    nk, o, niw, niv = (4, 4, 1), 2, 3, 4
    config.lattice.nk = nk
    config.lattice.k_grid = bz.KGrid(nk, symmetries=[])
    config.box.niw_core = niw
    config.box.niv_core = niv
    config.sys.n_bands = o
    config.sys.beta = 12.5
    config.logger = MagicMock()

    rng = np.random.default_rng(7)
    niv_g = niv + niw + 2
    g_shape = (*nk, o, o, 2 * niv_g)
    k_shape = (int(np.prod(nk)), o, o, o, o, niw + 1, 2 * niv)
    g_mat = (rng.standard_normal(g_shape) + 1j * rng.standard_normal(g_shape)).astype(np.complex64)
    kernel_mat = (rng.standard_normal(k_shape) + 1j * rng.standard_normal(k_shape)).astype(np.complex64)
    giwk = GreensFunction(g_mat, calc_filling=False, nk=nk, beta=config.sys.beta)
    q_list = config.lattice.k_grid.get_q_list()

    def make_kernel():
        return FourPoint(
            kernel_mat.copy(), SpinChannel.NONE, nk, 1, 1, full_niw_range=False, has_compressed_q_dimension=True
        )

    sigma_ref = sde_kernels.calculate_sigma_from_kernel(make_kernel(), giwk, q_list)
    sigma_loop = sde_kernels.calculate_sigma_from_kernel_loop(make_kernel(), giwk, q_list)

    assert np.allclose(sigma_loop.mat, sigma_ref.mat, atol=1e-6)


def _chi_from_compound(comp: np.ndarray, o: int):
    """Builds a 0-vn FourPoint [q, o, o, o, o, w] from a compound array [q, w, o^2, o^2] (rows (12), cols (43))."""
    nq, nw = comp.shape[:2]
    mat = np.transpose(comp.reshape(nq, nw, o, o, o, o), (0, 2, 3, 5, 4, 1))
    return FourPoint(mat.copy(), SpinChannel.DENS, (nq, 1, 1), 1, 0, False, True, True)


def _compound_of(chi, o: int) -> np.ndarray:
    """Extracts the compound array [q, w, o^2, o^2] from a 0-vn FourPoint in full-index layout."""
    return chi.mat.transpose(0, 5, 1, 2, 4, 3).reshape(chi.mat.shape[0], chi.mat.shape[-1], o * o, o * o)


def test_restrict_chi_phys_floors_negative_inverse_eigenvalues():
    """A static chi block with a negative eigenvalue gets its inverse eigenvalue floored, positive pairs kept."""
    rng = np.random.default_rng(4)
    o, nq, floor = 2, 2, 1e-4
    q_mat = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))[0]
    eigs_in = np.array([-5.0, 0.5, 1.0, 2.0])
    comp = np.tile((q_mat * eigs_in) @ q_mat.conj().T, (nq, 1, 1, 1))
    chi = _chi_from_compound(comp, o)
    out, n_floored = nonlocal_sde.restrict_chi_phys_to_positive_eigenvalues(chi, floor=floor)
    assert n_floored == nq
    out_comp = _compound_of(out, o).astype(np.complex128)
    ev = np.sort(np.linalg.eigvalsh(0.5 * (out_comp + np.conj(np.transpose(out_comp, (0, 1, 3, 2))))), axis=-1)
    expected = np.sort(np.array([1.0 / floor, 0.5, 1.0, 2.0]))
    assert np.allclose(ev / expected[None, None, :], 1.0, atol=1e-3)
    proj_pos = (q_mat[:, 1:] * eigs_in[1:]) @ q_mat[:, 1:].conj().T
    proj_out = out_comp[0, 0] - (out_comp[0, 0] @ q_mat[:, :1]) @ q_mat[:, :1].conj().T
    assert np.allclose(proj_out @ q_mat[:, 1:], proj_pos @ q_mat[:, 1:], atol=1e-3)


def test_restrict_chi_phys_leaves_a_healthy_input_bit_identical():
    """A positive-definite static chi and smaller finite-frequency blocks pass through bit for bit."""
    rng = np.random.default_rng(5)
    o, nq, nw = 2, 2, 3
    a = rng.standard_normal((nq, 1, 4, 4)) + 1j * rng.standard_normal((nq, 1, 4, 4))
    static = a @ np.conj(np.transpose(a, (0, 1, 3, 2))) + 0.1 * np.eye(4)
    comp = np.concatenate([static / (1.0 + w) for w in range(nw)], axis=1)
    comp[:, 2] -= 0.05 * np.eye(4) * np.linalg.eigvalsh(static[:, 0])[:, :1, None]
    assert (comp.real < 0).any()
    chi = _chi_from_compound(comp, o)
    out, n_restricted = nonlocal_sde.restrict_chi_phys_to_positive_eigenvalues(chi, floor=1e-4)
    assert n_restricted == 0
    assert np.array_equal(out.mat, chi.mat)


def test_restrict_chi_phys_matches_scalar_clamp_for_single_band():
    """For a single band the eigenvalue floor reproduces the elementwise clamp: negative chi -> 1/floor, else kept."""
    floor = 1e-4
    mat = np.array([-0.5, 0.3], dtype=complex).reshape(2, 1, 1, 1, 1, 1)
    chi = FourPoint(mat.copy(), SpinChannel.DENS, (2, 1, 1), 1, 0, False, True, True)
    out, n_floored = nonlocal_sde.restrict_chi_phys_to_positive_eigenvalues(chi, floor=floor)
    assert n_floored == 1
    assert np.allclose(out.mat.ravel() / np.array([1.0 / floor, 0.3]), 1.0, atol=1e-3)


def test_restrict_chi_phys_clips_a_first_frequency_pole_to_the_static_bound():
    """A finite-frequency chi outside [-chi(q, 0), chi(q, 0)] is clipped to it, real and imaginary part alike."""
    comp = np.array(
        [[[[0.10]], [[7.0 + 0.2j]], [[-0.005]]], [[[0.05]], [[-6.0 - 0.1j]], [[0.02]]]], dtype=np.complex128
    )
    chi = _chi_from_compound(comp, 1)
    out, n_restricted = nonlocal_sde.restrict_chi_phys_to_positive_eigenvalues(chi, floor=1e-4)
    expected = np.array([[0.10, 0.10 + 0.10j, -0.005], [0.05, -0.05 - 0.05j, 0.02]])
    assert n_restricted == 4
    assert np.allclose(_compound_of(out, 1)[..., 0, 0], expected, atol=1e-6)


def test_restrict_chi_phys_clips_finite_frequency_eigenvalues_on_their_eigenvectors():
    """Multi-orbital finite-frequency eigenvalues are clipped to the largest static one, eigenvectors unchanged."""
    rng = np.random.default_rng(7)
    q_mat = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))[0]
    static = np.diag([1.0, 0.6, 0.3, 0.2]).astype(np.complex128)
    finite = (q_mat * np.array([8.0, 0.3, -0.2, -9.0])) @ q_mat.conj().T
    chi = _chi_from_compound(np.stack([static, finite])[None], 2)
    out, n_restricted = nonlocal_sde.restrict_chi_phys_to_positive_eigenvalues(chi, floor=1e-4)
    expected = (q_mat * np.array([1.0, 0.3, -0.2, -1.0])) @ q_mat.conj().T
    assert n_restricted == 2
    assert np.allclose(_compound_of(out, 2)[0, 1], expected, atol=1e-5)
    assert np.allclose(_compound_of(out, 2)[0, 0], static, atol=1e-6)


def test_restrict_chi_phys_returns_the_half_range_of_a_full_range_input():
    """A full-range input is restricted on its non-negative frequencies and returned in the half range."""
    comp = np.array([[[[0.05]], [[7.0]], [[0.10]], [[7.0]], [[0.05]]]], dtype=np.complex128)
    chi = _chi_from_compound(comp, 1)
    chi._full_niw_range = True
    out, n_restricted = nonlocal_sde.restrict_chi_phys_to_positive_eigenvalues(chi, floor=1e-4)
    assert not out.full_niw_range and n_restricted == 1
    assert np.allclose(_compound_of(out, 1)[0, :, 0, 0], [0.10, 0.10, 0.05], atol=1e-6)


def test_restrict_chi_phys_pins_a_crossed_static_mode_at_twice_the_largest_healthy_one():
    """Without an explicit floor a crossed static mode is pinned at twice the channel's largest healthy value."""
    comp = np.array([[[[0.5]]], [[[0.2]]], [[[-0.3]]]], dtype=np.complex128)
    out, n_restricted = nonlocal_sde.restrict_chi_phys_to_positive_eigenvalues(_chi_from_compound(comp, 1))
    assert n_restricted == 1
    assert np.allclose(_compound_of(out, 1)[:, 0, 0, 0], [0.5, 0.2, 1.0], atol=1e-6)


def test_restrict_chi_phys_takes_the_largest_healthy_value_over_all_ranks():
    """The healthy maximum is reduced over the ranks, so every rank pins its crossed modes at the same value."""
    comm = MagicMock(size=2, **{"allreduce.return_value": 0.25})
    comp = np.array([[[[0.5]]], [[[-0.3]]]], dtype=np.complex128)
    out, _ = nonlocal_sde.restrict_chi_phys_to_positive_eigenvalues(_chi_from_compound(comp, 1), comm)
    assert np.allclose(comm.allreduce.call_args.args[0], 2.0, atol=1e-6)
    assert np.allclose(_compound_of(out, 1)[:, 0, 0, 0], [0.5, 8.0], atol=1e-5)


def test_restrict_chi_phys_falls_back_to_a_fixed_floor_without_a_healthy_block():
    """With every static block crossed the inverse is floored at the fallback, pinning chi at its inverse."""
    comp = np.array([[[[-0.5]]], [[[-0.3]]]], dtype=np.complex128)
    out, n_restricted = nonlocal_sde.restrict_chi_phys_to_positive_eigenvalues(_chi_from_compound(comp, 1))
    pinned = 1.0 / nonlocal_sde._RESTRICTION_FALLBACK_FLOOR
    assert n_restricted == 2
    assert np.allclose(_compound_of(out, 1)[:, 0, 0, 0], [pinned, pinned], atol=1e-3)


def test_min_static_compound_eigenvalue_reports_definiteness():
    """A positive-definite chi gives a positive minimum static eigenvalue, and a planted negative one is reported."""
    rng = np.random.default_rng(6)
    o, nq, nw = 2, 3, 4
    a = rng.standard_normal((nq, nw, 4, 4)) + 1j * rng.standard_normal((nq, nw, 4, 4))
    comp = a @ np.conj(np.transpose(a, (0, 1, 3, 2))) + 0.5 * np.eye(4)
    assert nonlocal_sde.min_static_compound_eigenvalue(_chi_from_compound(comp, o)) > 0.0
    q_vec = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))[0]
    comp[1, 0] = (q_vec * np.array([-3.0, 0.5, 1.0, 2.0])) @ q_vec.conj().T
    assert np.allclose(nonlocal_sde.min_static_compound_eigenvalue(_chi_from_compound(comp, o)), -3.0, atol=1e-3)


def test_effective_epsilon_is_relaxed_while_restriction_is_active():
    """The threshold is 10x epsilon while the susceptibility restriction is active, plain after release."""
    config.self_consistency.epsilon = 1e-5
    config.stabilization.use_chi_phys_restriction = True
    assert np.allclose(nonlocal_sde._effective_epsilon(), 1e-4, atol=1e-18)
    config.stabilization.use_chi_phys_restriction = False
    assert np.allclose(nonlocal_sde._effective_epsilon(), 1e-5, atol=1e-18)


def test_effective_epsilon_is_relaxed_while_lambda_correction_is_active():
    """The threshold is 10x epsilon while the per-iteration lambda correction is active, never by the one-shot."""
    config.self_consistency.epsilon = 1e-5
    config.stabilization.use_chi_phys_restriction = False
    config.stabilization.use_lambda_correction = True
    assert np.allclose(nonlocal_sde._effective_epsilon(), 1e-4, atol=1e-18)
    config.stabilization.use_lambda_correction = False
    config.lambda_correction.perform_lambda_correction = True
    assert np.allclose(nonlocal_sde._effective_epsilon(), 1e-5, atol=1e-18)


def test_load_node_shared_local_vertex_private_path_applies_transform(monkeypatch):
    """Without a node communicator the helper loads privately, applies the transform and returns win=None."""
    rng = np.random.default_rng(81)
    mat = (rng.standard_normal((2, 2, 2, 2, 3, 4, 4)) + 1j * rng.standard_normal((2, 2, 2, 2, 3, 4, 4))).astype(
        np.complex64
    )
    monkeypatch.setattr(np, "load", lambda *a, **k: mat.copy())
    ref = LocalFourPoint(mat.copy(), SpinChannel.NONE, 1, 2, False, True).permute_orbitals("abcd->cbad").scale(2.0)
    out, win = sde_kernels.load_node_shared_local_vertex(
        None,
        "unused.npy",
        SpinChannel.NONE,
        transform=lambda o: o.permute_orbitals("abcd->cbad", copy=False).scale(2.0),
    )
    assert win is None
    assert np.array_equal(out.mat, ref.mat)
    assert out.mat.flags["C_CONTIGUOUS"]


def test_load_node_shared_local_vertex_loads_once_per_node(monkeypatch):
    """With a node communicator the root maps the file once per node and every rank reads the same values."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    rng = np.random.default_rng(82)
    mat = (rng.standard_normal((2, 2, 2, 2, 3, 4, 4)) + 1j * rng.standard_normal((2, 2, 2, 2, 3, 4, 4))).astype(
        np.complex64
    )
    load_calls = []

    def fake_load(*a, **k):
        load_calls.append(k.get("mmap_mode"))
        return mat.copy()

    monkeypatch.setattr(np, "load", fake_load)

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        out, win = sde_kernels.load_node_shared_local_vertex(node_comm, "unused.npy", SpinChannel.DENS)
        res = out.mat.copy()
        out.mat = None
        mpi_utils.free_shared_window(win, node_comm)
        return res

    _, res = run_parallel(2, fn, hostnames=["n0", "n0"])
    assert load_calls == ["r"]  # one mapped read per node, not per rank
    assert np.array_equal(res[0], mat) and np.array_equal(res[1], mat)


def test_load_node_shared_local_vertex_exposes_the_requested_storage_order_as_a_view(monkeypatch):
    """With an axis order the private copy and the node window store that order and expose the logical layout."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    rng = np.random.default_rng(83)
    mat = (rng.standard_normal((2, 2, 2, 2, 3, 4, 4)) + 1j * rng.standard_normal((2, 2, 2, 2, 3, 4, 4))).astype(
        np.complex64
    )
    monkeypatch.setattr(np, "load", lambda *a, **k: mat.copy())
    axes = (4, 0, 1, 5, 2, 3, 6)

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        out, win = sde_kernels.load_node_shared_local_vertex(node_comm, "unused.npy", SpinChannel.DENS, axes=axes)
        res = (out.mat.copy(), out.mat.transpose(axes).flags["C_CONTIGUOUS"])
        out.mat = None
        mpi_utils.free_shared_window(win, node_comm)
        return res

    private, _ = sde_kernels.load_node_shared_local_vertex(None, "unused.npy", SpinChannel.DENS, axes=axes)
    assert np.array_equal(private.mat, mat) and private.mat.transpose(axes).flags["C_CONTIGUOUS"]
    _, res = run_parallel(2, fn, hostnames=["n0", "n0"])
    assert all(np.array_equal(r[0], mat) and r[1] for r in res)


@pytest.fixture
def stab_logger(monkeypatch):
    """Installs a MagicMock logger as config.logger for the duration of a test (stabilization glue tests)."""
    logger = MagicMock()
    monkeypatch.setattr(config, "logger", logger, raising=False)
    return logger


def test_mixing_history_cap_uses_most_recent_reset_event():
    """The history cap counts iterations since the latest of the release, the mass change and the tracker event."""
    assert mixing.mixing_history_cap(10, None, None) is None
    assert mixing.mixing_history_cap(10, 7, None) == 2
    assert mixing.mixing_history_cap(10, None, 8) == 1
    assert mixing.mixing_history_cap(10, 7, 9) == 0
    assert mixing.mixing_history_cap(9, 4, 9) == 0
    assert mixing.mixing_history_cap(10, None, None, 8) == 1
    assert mixing.mixing_history_cap(10, 7, None, 9) == 0
    assert mixing.mixing_history_cap(10, 9, 5, 6) == 0


def test_update_jacobian_tracker_windows_and_allow_flip():
    """The tracker sees the raw pairs since the last scaffold event and pauses flips while a scaffold is active."""
    tracker = create_autospec(JacobianTracker, instance=True)
    tracker.update_recorded.return_value = True
    window = [(np.full(2, float(i)), np.full(2, i + 0.5), 1e-6) for i in range(6)]

    def seen():
        return [float(entry[0][0]) for entry in tracker.update_recorded.call_args.args[0]]

    assert nonlocal_sde._update_jacobian_tracker(tracker, window, 10, None, None, None) is True
    assert seen() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert tracker.update_recorded.call_args.kwargs["allow_flip"] is True
    nonlocal_sde._update_jacobian_tracker(tracker, window, 10, 7, None, None)
    assert seen() == [3.0, 4.0, 5.0]
    config.stabilization.use_lambda_correction = True
    nonlocal_sde._update_jacobian_tracker(tracker, window, 10, None, None, None)
    assert tracker.update_recorded.call_args.kwargs["allow_flip"] is False
    config.stabilization.use_lambda_correction = False
    config.stabilization.use_chi_phys_restriction = True
    nonlocal_sde._update_jacobian_tracker(tracker, window, 10, None, None, None)
    assert tracker.update_recorded.call_args.kwargs["allow_flip"] is False
    config.stabilization.use_chi_phys_restriction = False
    nonlocal_sde._update_jacobian_tracker(tracker, window, 10, None, 8, None)
    assert seen() == [4.0, 5.0]
    tracker.update_recorded.return_value = False
    annealer = SimpleNamespace(mass_present=True)
    assert nonlocal_sde._update_jacobian_tracker(tracker, window, 10, None, None, annealer) is False
    assert tracker.update_recorded.call_args.kwargs["allow_flip"] is False


def _make_resid_sigma(mat):
    """Wraps a compressed-layout array into a SelfEnergy for the residual helper tests."""
    return SelfEnergy(mat, (mat.shape[0], 1, 1), has_compressed_q_dimension=True, calc_smom=False, beta=10.0)


def test_relative_sigma_residual_zero_for_identical_input():
    """Identical self-energies give a vanishing relative residual."""
    config.box.niv_core = 3
    rng = np.random.default_rng(0)
    mat = (rng.standard_normal((4, 1, 1, 10)) + 1j * rng.standard_normal((4, 1, 1, 10))).astype(np.complex64)
    assert mixing.relative_sigma_residual(_make_resid_sigma(mat), _make_resid_sigma(mat.copy())) == 0.0


def test_relative_sigma_residual_matches_explicit_core_window_formula():
    """The helper equals the larger of the Re and Im L2 quotients over the positive core frequencies."""
    config.box.niv_core = 3
    rng = np.random.default_rng(1)
    a = (rng.standard_normal((4, 1, 1, 10)) + 1j * rng.standard_normal((4, 1, 1, 10))).astype(np.complex64)
    b = (rng.standard_normal((4, 1, 1, 10)) + 1j * rng.standard_normal((4, 1, 1, 10))).astype(np.complex64)
    new_c, old_c = a[..., 5:8], b[..., 5:8]
    diff = (new_c - old_c).ravel()
    ref = max(
        np.linalg.norm(diff.real) / np.linalg.norm(old_c.real), np.linalg.norm(diff.imag) / np.linalg.norm(old_c.imag)
    )
    out = mixing.relative_sigma_residual(_make_resid_sigma(a), _make_resid_sigma(b))
    assert np.allclose(out, ref, atol=1e-12)


def test_relative_sigma_residual_measures_each_part_against_its_own_norm():
    """A change of the small real part shows at its own scale, not at the scale of the large imaginary part."""
    config.box.niv_core = 3
    old = np.full((4, 1, 1, 10), 1e-2 + 1.0j, dtype=np.complex128)
    new = old + 1e-4
    out = mixing.relative_sigma_residual(_make_resid_sigma(new), _make_resid_sigma(old))
    assert np.allclose(out, 1e-2, atol=1e-12)
    assert np.linalg.norm(new - old) / np.linalg.norm(old) < 0.02 * out


def test_relative_sigma_residual_against_a_zero_iterate_is_infinite_without_a_warning():
    """A zero previous iterate (the start of RPA mode) has no relative residual: inf, and no division warning."""
    config.box.niv_core = 3
    new = np.full((4, 1, 1, 10), 0.3 - 0.2j, dtype=np.complex128)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = mixing.relative_sigma_residual(_make_resid_sigma(new), _make_resid_sigma(np.zeros_like(new)))
    assert out == np.inf


def test_relative_sigma_residual_broadcasts_local_old_against_full_bz():
    """A local (nq=1) previous iterate is broadcast against a full-BZ proposal without shape errors."""
    config.box.niv_core = 3
    rng = np.random.default_rng(2)
    new = (rng.standard_normal((6, 1, 1, 10)) + 1j * rng.standard_normal((6, 1, 1, 10))).astype(np.complex64)
    old_local = new[:1].copy()
    out = mixing.relative_sigma_residual(_make_resid_sigma(new), _make_resid_sigma(old_local))
    assert np.isfinite(out) and out > 0.0
    assert mixing.relative_sigma_residual(_make_resid_sigma(new[:1].copy()), _make_resid_sigma(old_local)) == 0.0


def test_relative_sigma_residual_scales_with_mixing_step():
    """A linear-mixing step alpha*(S(x)-x) yields exactly alpha times the raw proposal residual."""
    config.box.niv_core = 3
    rng = np.random.default_rng(3)
    old = (rng.standard_normal((4, 1, 1, 10)) + 1j * rng.standard_normal((4, 1, 1, 10))).astype(np.complex128)
    prop = (rng.standard_normal((4, 1, 1, 10)) + 1j * rng.standard_normal((4, 1, 1, 10))).astype(np.complex128)
    alpha = 0.2
    mixed = alpha * prop + (1 - alpha) * old
    raw = mixing.relative_sigma_residual(_make_resid_sigma(prop), _make_resid_sigma(old))
    step = mixing.relative_sigma_residual(_make_resid_sigma(mixed), _make_resid_sigma(old))
    assert np.allclose(step, alpha * raw, atol=1e-12)


def _single_rank_dist():
    """Builds a minimal single-rank distributor stand-in for the annealing shift (only .comm.size is read)."""
    return SimpleNamespace(comm=SimpleNamespace(size=1))


def _seeded_annealer(mass=0.0, gaps=None, initialized=True):
    """Builds a LambdaAnnealer with a prescribed shared mass and per-channel gaps for the schedule tests."""
    annealer = nonlocal_sde.LambdaAnnealer()
    annealer._initialized = initialized
    annealer._mass = mass
    if gaps:
        annealer._gaps.update(gaps)
    return annealer


def test_annealer_apply_shifts_inverse_by_shared_mass(stab_logger):
    """With a nonzero shared mass the result equals 1/(1/chi + lambda) exactly and the static gap is stored."""
    rng = np.random.default_rng(11)
    o, nq, nw, lam = 2, 2, 3, 0.7
    q_mat = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))[0]
    comp_inv = np.tile((q_mat * np.array([-0.5, 0.5, 1.0, 2.0])) @ q_mat.conj().T, (nq, nw, 1, 1))
    chi = _chi_from_compound(np.linalg.inv(comp_inv), o)
    annealer = _seeded_annealer(mass=lam)
    out = annealer.apply(chi, _single_rank_dist())
    assert np.allclose(_compound_of(out, o), np.linalg.inv(comp_inv + lam * np.eye(4)), atol=1e-4)
    assert np.allclose(annealer._gaps["dens"], -0.5, atol=1e-5)


def test_annealer_apply_keeps_a_nearly_singular_single_precision_chi_accurate(stab_logger):
    """The mass shift of a nearly singular complex64 chi matches chi (1 + lambda chi)^-1 to single precision."""
    rng = np.random.default_rng(13)
    o, nq, nw, lam = 2, 2, 3, 0.7
    q_mat = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))[0]
    comp = np.tile((q_mat * np.array([1e-6, 1e-3, 0.5, 1.0])) @ q_mat.conj().T, (nq, nw, 1, 1))
    out = _seeded_annealer(mass=lam).apply(_chi_from_compound(comp.astype(np.complex64), o), _single_rank_dist())
    exact = comp @ np.linalg.inv(np.eye(4) + lam * comp)
    assert np.allclose(_compound_of(out, o), exact, rtol=0, atol=1e-5 * np.abs(exact).max())


def test_annealer_apply_measures_without_shift_at_zero_mass():
    """At zero shared mass the channel is measured (static gap) but returned unchanged."""
    rng = np.random.default_rng(12)
    o, nq, nw = 2, 2, 2
    q_mat = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))[0]
    comp_inv = np.tile((q_mat * np.array([0.3, 0.5, 1.0, 2.0])) @ q_mat.conj().T, (nq, nw, 1, 1))
    chi = _chi_from_compound(np.linalg.inv(comp_inv), o)
    ref = chi.mat.copy()
    annealer = _seeded_annealer(mass=0.0, initialized=False)
    out = annealer.apply(chi, _single_rank_dist())
    assert np.array_equal(out.mat, ref)
    assert np.allclose(annealer._gaps["dens"], 0.3, atol=1e-5)


def test_annealer_apply_measure_false_skips_measurement():
    """apply(measure=False) applies the current shared mass but never (re-)measures the gap."""
    rng = np.random.default_rng(14)
    o, nq, nw, lam = 2, 2, 2, 0.3
    q_mat = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))[0]
    comp_inv = np.tile((q_mat * np.array([0.4, 0.5, 1.0, 2.0])) @ q_mat.conj().T, (nq, nw, 1, 1))
    chi = _chi_from_compound(np.linalg.inv(comp_inv), o)
    annealer = _seeded_annealer(mass=lam, gaps={"dens": None})
    out = annealer.apply(chi, _single_rank_dist(), measure=False)
    assert annealer._gaps["dens"] is None
    assert np.allclose(_compound_of(out, o), np.linalg.inv(comp_inv + lam * np.eye(4)), atol=1e-4)


def test_annealer_init_damped_bump_from_worst_gap_and_inert_when_healthy(stab_logger):
    """Init ramps the shared mass a damped step (0.5) toward 1.5x the WORST gap; a healthy pair stays inert."""
    annealer = _seeded_annealer(gaps={"dens": -0.4, "magn": -0.1}, initialized=False)
    assert annealer.update(converged=False) is True and annealer._initialized is True
    assert np.allclose(annealer._mass, 0.5 * 1.5 * 0.4, atol=1e-12)  # 0.5 * target(worst gap -0.4)
    healthy = _seeded_annealer(gaps={"dens": 0.2, "magn": 0.1}, initialized=False)
    assert healthy.update(converged=False) is False and healthy._mass == 0.0


def test_annealer_bump_is_damped_toward_target(stab_logger):
    """A bump moves the shared mass halfway from its current value to 1.5x the worst violation, not all the way."""
    annealer = _seeded_annealer(mass=0.2, gaps={"dens": -0.3, "magn": -0.1})
    assert annealer.update(converged=False) is True
    assert np.allclose(annealer._mass, 0.2 + 0.5 * (1.5 * 0.3 - 0.2), atol=1e-12)  # worst gap -0.3


def test_annealer_converged_phase_halves_and_snaps_to_zero(stab_logger):
    """A converged phase with a healthy shifted gap halves the shared mass; below the floor it snaps to zero."""
    annealer = _seeded_annealer(mass=0.4, gaps={"dens": 0.01, "magn": 0.02})
    assert annealer.update(converged=True) is True
    assert np.allclose(annealer._mass, 0.2, atol=1e-12)
    annealer._mass = 1.5 * nonlocal_sde.LambdaAnnealer._LAMBDA_FLOOR
    assert annealer.update(converged=True) is True
    assert annealer._mass == 0.0


def test_annealer_bump_takes_precedence_over_halving_on_converged_phase(stab_logger):
    """A converged-but-still-violated shared gap is bumped, never halved: no tug-of-war in one iteration."""
    annealer = _seeded_annealer(mass=0.1, gaps={"dens": -0.3, "magn": 0.2})
    assert annealer.update(converged=True) is True
    assert np.allclose(annealer._mass, 0.1 + 0.5 * (1.5 * 0.3 - 0.1), atol=1e-12)


def test_annealer_rearms_when_pole_reopens_after_annealed_to_zero(stab_logger):
    """A scaffold annealed to zero bumps again if a static pole reopens (shared mass re-arms)."""
    annealer = _seeded_annealer(mass=0.0, gaps={"dens": -0.2, "magn": 0.01})
    assert annealer.update(converged=False) is True
    assert np.allclose(annealer._mass, 0.5 * 1.5 * 0.2, atol=1e-12)


def test_annealer_mass_capped_at_ceiling_with_warning(stab_logger):
    """The shared mass never exceeds the ceiling; hitting it emits a warning (warm-start advice)."""
    annealer = _seeded_annealer(mass=0.0, gaps={"dens": -1e6, "magn": 0.0})
    assert annealer.update(converged=False) is True
    assert annealer._mass == nonlocal_sde.LambdaAnnealer._MAX_LAMBDA
    assert stab_logger.warning.call_count == 1


def test_annealer_active_and_mass_present_flags():
    """active is True while uninitialized or a mass is present; mass_present tracks the shared mass only."""
    fresh = nonlocal_sde.LambdaAnnealer()
    assert fresh.active is True and fresh.mass_present is False
    healthy = _seeded_annealer(mass=0.0)
    assert healthy.active is False and healthy.mass_present is False
    massive = _seeded_annealer(mass=0.1)
    assert massive.active is True and massive.mass_present is True


def test_effective_epsilon_relaxed_while_annealing_active():
    """The convergence threshold is relaxed tenfold while a mass is present and full once annealed (or off)."""
    config.self_consistency.epsilon, config.stabilization.use_chi_phys_restriction = 1e-5, False
    assert np.allclose(nonlocal_sde._effective_epsilon(_seeded_annealer(mass=0.1)), 1e-4, atol=1e-15)
    assert np.allclose(nonlocal_sde._effective_epsilon(_seeded_annealer(mass=0.0)), 1e-5, atol=1e-15)
    assert np.allclose(nonlocal_sde._effective_epsilon(None), 1e-5, atol=1e-15)


def test_relative_sigma_residual_layout_mismatch_is_normalized():
    """A decompressed previous iterate against a compressed proposal compares matching momenta, not wrong ones."""
    config.box.niv_core = 3
    rng = np.random.default_rng(4)
    nk = (3, 2, 1)
    mat_dec = (rng.standard_normal((*nk, 1, 1, 10)) + 1j * rng.standard_normal((*nk, 1, 1, 10))).astype(np.complex64)
    sig_dec = SelfEnergy(mat_dec.copy(), nk, has_compressed_q_dimension=False, calc_smom=False, beta=10.0)
    sig_comp = SelfEnergy(
        mat_dec.reshape(6, 1, 1, 10).copy(), nk, has_compressed_q_dimension=True, calc_smom=False, beta=10.0
    )
    assert mixing.relative_sigma_residual(sig_comp, sig_dec) == 0.0
    assert mixing.relative_sigma_residual(sig_dec, sig_comp) == 0.0


def test_relative_sigma_residual_local_old_normalization_is_k_count_independent():
    """A constant offset between a local iterate and its full-BZ tiling gives the same residual for any nk."""
    config.box.niv_core = 3
    old_local = np.ones((1, 1, 1, 10), dtype=np.complex64)
    for nk_tot in (4, 16):
        new_full = 2.0 * np.ones((nk_tot, 1, 1, 10), dtype=np.complex64)
        out = mixing.relative_sigma_residual(_make_resid_sigma(new_full), _make_resid_sigma(old_local))
        assert np.allclose(out, 1.0, atol=1e-12)


def test_select_and_apply_lambda_correction_dispatch(monkeypatch):
    """The lambda selector dispatches by band count for both flags and returns chi unchanged when off."""
    sentinel, mass, chi = object(), object(), object()
    config.lambda_correction.perform_lambda_correction = False
    config.stabilization.use_lambda_correction = False
    assert nonlocal_sde._select_and_apply_lambda_correction(chi) == (chi, None)

    with monkeypatch.context() as mp:
        single = MagicMock(return_value=sentinel)
        mp.setattr(nonlocal_sde.LambdaCorrection, "perform", single)
        config.stabilization.use_lambda_correction = True
        config.sys.n_bands = 1
        assert nonlocal_sde._select_and_apply_lambda_correction(chi) == (sentinel, None)
        single.assert_called_once_with(chi, lambda_previous=None)

    with monkeypatch.context() as mp:
        multi = MagicMock(return_value=(sentinel, mass))
        mp.setattr(nonlocal_sde.MultiOrbitalLambdaCorrection, "perform", multi)
        config.sys.n_bands = 2
        assert nonlocal_sde._select_and_apply_lambda_correction(chi) == (sentinel, mass)
        multi.assert_called_once_with(chi, lambda_previous=None, comm=None)

    config.stabilization.use_lambda_correction = False
    config.lambda_correction.perform_lambda_correction = True
    with monkeypatch.context() as mp:
        single = MagicMock(return_value=sentinel)
        mp.setattr(nonlocal_sde.LambdaCorrection, "perform", single)
        config.sys.n_bands = 1
        assert nonlocal_sde._select_and_apply_lambda_correction(chi) == (sentinel, None)
        single.assert_called_once_with(chi, lambda_previous=None)
    with monkeypatch.context() as mp:
        multi = MagicMock(return_value=(sentinel, mass))
        mp.setattr(nonlocal_sde.MultiOrbitalLambdaCorrection, "perform", multi)
        config.sys.n_bands = 2
        assert nonlocal_sde._select_and_apply_lambda_correction(chi) == (sentinel, mass)
        multi.assert_called_once_with(chi, lambda_previous=None, comm=None)


@pytest.mark.parametrize("n_bands, rank", [(1, 0), (2, 0), (2, 1)])
def test_write_physical_susceptibility_corrects_the_ranks_momenta_before_the_gather_with_several_bands(
    monkeypatch, n_bands, rank
):
    """With several bands every rank corrects its own momenta with the communicator (the collective matrix solve)
    before the gather; with one band rank 0 corrects the gathered susceptibility (the scalar correction)."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    monkeypatch.setattr(config.sys, "n_bands", n_bands)
    monkeypatch.setattr(FourPoint, "save", lambda self, name, output_dir: steps.append("save"))
    steps, mass = [], object()

    def correct(chi, lambda_previous=None, comm=None):
        steps.append(("correct", chi.mat.shape[0], comm))
        return chi, mass

    monkeypatch.setattr(nonlocal_sde, "_select_and_apply_lambda_correction", correct)
    dist = MagicMock()
    dist.comm.size, dist.comm.rank = 2, rank
    gathered = np.zeros((5, 1, 1, 1, 1, 3), dtype=np.complex64)
    dist.gather.side_effect = lambda m: steps.append("gather") or (gathered if rank == 0 else None)
    chi = FourPoint(np.zeros((2, 1, 1, 1, 1, 3), np.complex64), SpinChannel.DENS, (5, 1, 1), 1, 0, True, True, True)

    out, got = nonlocal_sde._write_physical_susceptibility(chi, dist)

    if n_bands > 1:
        assert steps == [("correct", 2, dist.comm), "gather"] + (["save"] if rank == 0 else [])
        assert got is mass
    else:
        assert steps == ["gather", ("correct", 5, None), "save"]
        assert got is mass


@pytest.mark.parametrize("save", [False, True])
def test_kernel_step_writes_the_eliashberg_intermediates_only_when_asked(monkeypatch, save):
    """The per-rank Gamma-ladder vertex and its middle are written only with save_eliashberg, from the one Gamma
    ladder solved without the U shift; the physical susceptibility only to the run's output, as the ladder vertex
    does not read it."""
    config.eliashberg.perform_eliashberg = True  # the flag decides, not the config
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    vrg, chi, middle = MagicMock(), MagicMock(), MagicMock()
    vrg.channel.value = "dens"
    chi.channel = SpinChannel.DENS
    aux_kwargs = []
    monkeypatch.setattr(sde_kernels, "create_auxiliary_chi_r_q_sum", lambda *a, **k: aux_kwargs.append(k) or vrg)
    monkeypatch.setattr(sde_kernels, "create_vrg_r_q", lambda *a, **k: vrg)
    monkeypatch.setattr(sde_kernels, "create_shell_corrected_chi_from_gamma_ladder", lambda *a: chi)
    monkeypatch.setattr(sde_kernels, "create_ladder_vertex_middle", lambda *a, mass: middle)
    monkeypatch.setattr(nonlocal_sde, "_select_and_apply_lambda_correction", lambda c, lambda_previous=None: (c, None))
    monkeypatch.setattr(nonlocal_sde, "min_static_compound_eigenvalue", lambda c: 1.0)
    monkeypatch.setattr(nonlocal_sde.LambdaAnnealer, "_static_gap", staticmethod(lambda c, dist: 1.0))
    monkeypatch.setattr(nonlocal_sde, "max_compound_norm", lambda c, w_offset: 1.0)
    dist = MagicMock()
    dist.comm.size, dist.comm.rank = 1, 0
    dist.gather.side_effect = dist.scatter.side_effect = lambda m: m
    args = [MagicMock() for _ in range(6)]
    args[1].current_shape = (1,)

    involution, node = np.array([1, 0]), MagicMock()
    assert (
        nonlocal_sde.calculate_sigma_kernel_r_q(
            *args, dist, None, save_eliashberg=save, involution=involution, node_comm=node
        )
        is None
    )

    assert aux_kwargs == [{"involution": involution, "subtract_u": False, "node_comm": node}]
    assert [c.kwargs["name"] for c in vrg.save.call_args_list] == (["vrg_q_dens_rank_0"] if save else [])
    assert [c.kwargs["name"] for c in middle.save.call_args_list] == (["vrg_middle_q_dens_rank_0"] if save else [])
    names = [c.kwargs["name"] for c in chi.save.call_args_list]
    assert names == ["chi_phys_q_dens"]


@pytest.mark.parametrize("constant", [True, False])
def test_proposal_sums_the_outer_bubble_columns_only_for_a_vertex_constant_outside_the_core_box(
    monkeypatch, tmp_path, constant
):
    """With a shell the first proposal asks the double-counting vertex once; every proposal builds its bubble by it."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    config.output.output_path = config.output.eliashberg_path = str(tmp_path)
    config.sys.beta, config.box.niv_core, config.box.niv_full = 10.0, 2, 5
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: np.zeros((1, 1, 1, 1, 1)))
    cores, handed, asked, holder = [], [], [], []

    def bubble(*args, niv_core=None, release=None, **kwargs):
        cores.append(niv_core)
        release()
        return [] if niv_core is None else ([], ["outer sum"])

    def parts(blocks, f_dc, with_core, outer):
        handed.append(outer)
        return MagicMock(), None, MagicMock()

    vertex = MagicMock(first_frequency_is_constant_outside=lambda niv: asked.append(niv) or constant)
    monkeypatch.setattr(sde_kernels, "build_giwk_full", lambda *a, **k: (MagicMock(), None, MagicMock()))
    monkeypatch.setattr(nonlocal_sde.mpi_utils, "count_nodes", lambda *a: 1)
    monkeypatch.setattr(nonlocal_sde.BubbleGenerator, "create_generalized_chi0_q_fft", bubble)
    monkeypatch.setattr(sde_kernels, "bubble_box_parts", parts)
    monkeypatch.setattr(sde_kernels, "cut_and_reshare_giwk", lambda giwk, win, node_comm, niv: (giwk, None))
    monkeypatch.setattr(sde_kernels, "load_node_shared_local_vertex", lambda *a, **k: (vertex, None))
    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_kernel_r_q", lambda *a, **k: MagicMock())
    for _ in range(2):
        nonlocal_sde.calculate_sigma_proposal(
            MagicMock(),
            *[MagicMock() for _ in range(8)],
            create_comm_mock(),
            2,
            chunk_budgets=memory_estimator.ChunkBudgets(1, 1),
            eliashberg_only=True,
            outer_sum=holder,
        )
    assert asked == [2] and holder == [constant]
    assert cores == [2 if constant else None] * 2 and handed == [["outer sum"] if constant else None] * 2


@pytest.mark.parametrize("ek, involution", [(np.zeros((1, 1, 1, 1, 1)), None), (np.ones((1, 1, 1, 2, 2)), [1, 0])])
def test_eliashberg_only_proposal_writes_the_intermediates_and_stops_before_the_sde(
    monkeypatch, tmp_path, ek, involution
):
    """
    The post-loop pass hands on the involution and the node communicator, skips dc kernel and SDE, returns None, and
    saves its Green's function (rank 0) instead of the inverse bubble.
    """
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    config.output.output_path = str(tmp_path)
    config.output.eliashberg_path = str(tmp_path)
    config.sys.beta = 10.0
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: ek)
    core, bubble_kwargs, node, giwk = MagicMock(), [], MagicMock(), MagicMock()
    monkeypatch.setattr(sde_kernels, "build_giwk_full", lambda *a, **k: (giwk, None, node))
    monkeypatch.setattr(nonlocal_sde.mpi_utils, "count_nodes", lambda *a: 1)
    monkeypatch.setattr(
        nonlocal_sde.BubbleGenerator,
        "create_generalized_chi0_q_fft",
        lambda *a, **k: bubble_kwargs.append(k) or k["release"]() or [],
    )
    monkeypatch.setattr(
        sde_kernels, "bubble_box_parts", lambda blocks, f_dc, with_core, outer: (MagicMock(), None, core)
    )
    monkeypatch.setattr(sde_kernels, "cut_and_reshare_giwk", lambda giwk, win, node_comm, niv: (giwk, None))
    loaded, saves, involutions, nodes = [], [], [], []

    def load_vertex(node_comm, path, *a, **k):
        loaded.append(os.path.basename(path))
        return MagicMock(), None

    def forbidden(*a, **k):
        raise AssertionError("the Eliashberg-only pass must not reach the double-counting kernel or the SDE")

    def kernel_step(*a, save_eliashberg=False, involution=None, node_comm=None, **k):
        saves.append(save_eliashberg)
        involutions.append(None if involution is None else involution.tolist())
        nodes.append(node_comm)
        return MagicMock()

    monkeypatch.setattr(sde_kernels, "load_node_shared_local_vertex", load_vertex)
    monkeypatch.setattr(sde_kernels, "contract_dc_vertex", forbidden)
    monkeypatch.setattr(sde_kernels, "attach_dc_interaction", forbidden)
    monkeypatch.setattr(sde_kernels, "run_column_sde", forbidden)
    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_kernel_r_q", kernel_step)
    args = [MagicMock() for _ in range(8)]  # mu, u_loc, v_nonloc, v_nonloc_full, sigma_dmft, delta_sigma, q list, dist

    result = nonlocal_sde.calculate_sigma_proposal(
        MagicMock(),
        *args,
        create_comm_mock(),
        2,
        chunk_budgets=memory_estimator.ChunkBudgets(1, 1),
        save_eliashberg=True,
        eliashberg_only=True,
    )

    assert result is None
    assert loaded == ["gamma_dens_loc.npy", "gamma_magn_loc.npy"] and saves == [True, True]
    assert involutions == [involution, involution] and nodes == [node, node]
    for_bubble = bubble_kwargs[0]["involution"]
    assert (None if for_bubble is None else for_bubble.tolist()) == involution
    assert bubble_kwargs[0]["blocks"]
    assert giwk.save.call_args.kwargs["name"] == output_files.GIWK_FILE_STEM
    assert core.invert.return_value.save.call_count == 0


@pytest.mark.parametrize("mode", ["do_flex", "do_rpa"])
def test_bare_vertex_eliashberg_only_proposal_dumps_both_channels_without_a_local_vertex(monkeypatch, tmp_path, mode):
    """The bare-vertex post-loop pass loads no local vertex, writes no Green's function, dumps both channels."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    setattr(config.misc, mode, True)
    config.output.output_path = str(tmp_path)
    config.sys.beta = 10.0
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: np.zeros((1, 1, 1, 1, 1)))
    giwk = MagicMock()
    monkeypatch.setattr(sde_kernels, "build_giwk_full", lambda *a, **k: (giwk, None, None))
    monkeypatch.setattr(nonlocal_sde.mpi_utils, "count_nodes", lambda *a: 1)
    monkeypatch.setattr(
        nonlocal_sde.BubbleGenerator, "create_generalized_chi0_q_fft", lambda *a, **k: k["release"]() or []
    )
    cores = []
    monkeypatch.setattr(
        sde_kernels,
        "bubble_box_parts",
        lambda blocks, f_dc, with_core, outer: cores.append(with_core) or (MagicMock(), None, None),
    )
    monkeypatch.setattr(sde_kernels, "cut_and_reshare_giwk", lambda giwk, win, node_comm, niv: (giwk, None))
    steps = []

    def forbidden(*a, **k):
        raise AssertionError("the Eliashberg-only pass must not load a local vertex or reach a kernel or the SDE")

    for name in (
        "load_node_shared_local_vertex",
        "calculate_bare_dc_kernel",
        "calculate_rpa_kernel_r_q",
        "run_column_sde",
    ):
        monkeypatch.setattr(sde_kernels, name, forbidden)
    monkeypatch.setattr(sde_kernels, "create_bubble_tail", lambda *a: MagicMock())
    monkeypatch.setattr(nonlocal_sde, "_monitor_stoner_factor", lambda *a: None)
    monkeypatch.setattr(sde_kernels, "create_rpa_susceptibility", lambda *a: SimpleNamespace(channel=a[-1]))
    monkeypatch.setattr(
        nonlocal_sde,
        "_finish_physical_susceptibility",
        lambda chi, dist, annealer, save, lam, static_magn=None, last_chi=None: (
            steps.append((chi.channel, save)) or chi,
            None,
        ),
    )
    args = [MagicMock() for _ in range(8)]  # mu, u_loc, v_nonloc, v_nonloc_full, sigma_dmft, delta_sigma, q list, dist

    result = nonlocal_sde.calculate_sigma_proposal(
        MagicMock(),
        *args,
        create_comm_mock(),
        2,
        chunk_budgets=memory_estimator.ChunkBudgets(1, 1),
        save_eliashberg=True,
        eliashberg_only=True,
    )

    assert result is None
    assert steps == [(SpinChannel.DENS, True), (SpinChannel.MAGN, True)]
    assert cores == [False] and giwk.save.call_count == 0


def _finished_proposal(sigma: SelfEnergy, donor: SelfEnergy, comm) -> nonlocal_sde._Proposal | None:
    """The proposal the real map hands the loop for rank 0's full-box sigma: its core finished on rank 0's node."""
    node_comm = comm.Split_type(nonlocal_sde.MPI.COMM_TYPE_SHARED)
    if not node_comm.bcast(comm.rank == 0, root=0):
        return None
    core = offset = None
    if comm.rank == 0:
        # the SDE hands over every momentum, also for the momentum-local start of a fresh run
        n_k, mat = config.lattice.k_grid.nk_tot, sigma.compress_q_dimension().mat
        mat = np.broadcast_to(mat, (n_k, *mat.shape[1:])).copy()
        sigma = SelfEnergy(mat, config.lattice.k_grid.nk, sigma.full_niv_range, True, calc_smom=False, beta=10.0)
        core, offset = sigma.cut_niv(config.box.niv_core), sigma.shell_offset_from(donor)
    average = comm.rank == 0 and config.sys.n_bands > 1
    core, win, removed = nonlocal_sde._finish_proposal_on_node(core, [], average, node_comm)
    if comm.rank != 0:
        return nonlocal_sde._Proposal(core, win)
    return nonlocal_sde._Proposal(core, win, donor, offset, average, removed)


def _setup_self_energy_loop(monkeypatch, tmp_path, proposal_step, max_iter=10, epsilon=1e-3, v=0.0, n_bands=1):
    """Minimal single-k environment for calculate_self_energy_q: synthetic map, frozen mu, V^q = v, one band (or
    ``n_bands``, the DMFT self-energy then breaking time reversal off the diagonal)."""
    nb = n_bands
    config.lattice.k_grid = bz.KGrid((1, 1, 1), symmetries=[])
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: np.zeros((1, 1, 1, nb, nb)))
    config.box.niw_core, config.box.niv_core, config.box.niv_full, config.box.niv_dmft = 1, 2, 2, 8
    config.sys.beta, config.sys.mu, config.sys.n, config.sys.n_bands = 10.0, 0.5, 1.0, nb
    config.output.output_path = str(tmp_path)
    config.output.sigma_iterates_path = os.path.join(
        str(tmp_path), config.self_consistency.sigma_iterates_subfolder_name
    )
    config.self_consistency.previous_sc_path = ""
    config.self_consistency.mixing_strategy = "linear"
    config.self_consistency.mixing = 0.5
    config.self_consistency.epsilon = epsilon
    config.self_consistency.max_iter = max_iter
    config.self_energy_interpolation.do_interpolation = False
    logger = MagicMock()
    monkeypatch.setattr(config, "logger", logger, raising=False)
    monkeypatch.setattr(gc, "collect", lambda *args, **kwargs: 0)

    gf_stub = SimpleNamespace(
        get_fill_nonlocal=lambda: (1.0, np.eye(nb, dtype=np.complex128), np.zeros((1, 1, 1, nb, nb))),
        get_ekin=lambda: 0.0,
        get_epot=lambda: 0.0,
        save=lambda *a, **k: None,
        free=lambda: None,
    )
    monkeypatch.setattr(
        nonlocal_sde,
        "GreensFunction",
        SimpleNamespace(
            get_g_full=lambda *a, **k: gf_stub,
            get_occupation=lambda siw, mu, ek, *a, **k: (1.0, None, np.zeros((len(ek), 1, 1, nb, nb))),
        ),
    )
    monkeypatch.setattr(sde_kernels, "GreensFunction", nonlocal_sde.GreensFunction)
    monkeypatch.setattr(nonlocal_sde, "update_mu", lambda *a, **k: 0.5)
    monkeypatch.setattr(
        sde_kernels,
        "update_occ_and_energies_distributed",
        lambda *a: (1.0, np.zeros((nb, nb)), np.zeros((1, 1, 1, nb, nb)), 0.0, 0.0),
    )

    calls = []

    def fake_proposal(sigma_in, *args, annealer=None, **kwargs):
        calls.append(len(calls) + 1)
        proposal = proposal_step(sigma_in, len(calls), annealer)
        # like the real map: sigma_dmft is its sixth argument, comm precedes current_iter
        return None if kwargs.get("eliashberg_only") else _finished_proposal(proposal, args[4], args[-2])

    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_proposal", fake_proposal)

    mat = np.full((1, nb, nb, 16), 1.0 + 0.1j, dtype=np.complex64)
    if nb > 1:
        mat[:, 0, 1], mat[:, 1, 0] = 0.2 + 0.05j, 0.3 - 0.02j

    def run(comm=None, **kwargs):
        comm = create_comm_mock() if comm is None else comm
        # one DMFT sigma per fake rank, as every MPI rank holds its own: the transformations park their source's mat
        # at None while they clone it (_clone_without_mat), so ranks sharing one object race on it
        sigma_dmft = SelfEnergy(mat.copy(), (1, 1, 1), has_compressed_q_dimension=True, beta=10.0)
        nk, nb = config.lattice.k_grid.nk, config.sys.n_bands
        v_nonloc = Interaction(np.full(nk + (nb,) * 4, v), SpinChannel.NONE, nk) if comm.rank == 0 else None
        return nonlocal_sde.calculate_self_energy_q(comm, None, v_nonloc, sigma_dmft, sigma_dmft.copy(), **kwargs)

    return run, calls, logger


@pytest.mark.parametrize("mode", [None, "do_flex", "do_rpa"])
def test_loop_reads_the_first_frequency_local_vertex_only_for_the_ladder(monkeypatch, tmp_path, mode):
    """The first-frequency pole monitor of the density ladder reads the local vertex, the bare-vertex modes never do."""
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=1)
    if mode is not None:
        setattr(config.misc, mode, True)
    reads = []
    monkeypatch.setattr(nonlocal_sde, "first_frequency_local_vertex", lambda: reads.append(1))

    run()

    assert len(reads) == (1 if mode is None else 0)


@pytest.mark.parametrize("n_ranks", [1, 2])
def test_loop_rewrites_the_mu_history_on_rank0_every_iteration(monkeypatch, tmp_path, n_ranks):
    """Rank 0 alone writes the whole mu history after every iteration and once more after the loop."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(nonlocal_sde, "MPI", FAKE_MPI)
    monkeypatch.setattr(mixing, "MPI", FAKE_MPI)
    monkeypatch.setattr(sde_kernels, "MPI", FAKE_MPI)
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=3, epsilon=0.0)
    monkeypatch.setattr(nonlocal_sde, "update_mu", lambda mu0, *a, **k: mu0 + 0.1)
    writes = []
    monkeypatch.setattr(
        np, "save", lambda f, arr, **k: writes.append((f, list(arr))) if f.endswith("mu_history.npy") else None
    )

    if n_ranks == 1:
        run()
    else:
        run_parallel(2, lambda comm, rank: run(comm), hostnames=["n0", "n0"])

    assert {f for f, _ in writes} == {os.path.join(str(tmp_path), "mu_history.npy")}
    assert [len(mus) for _, mus in writes] == [2, 3, 4, 4]
    np.testing.assert_allclose(writes[-1][1], [0.5, 0.6, 0.7, 0.8])


def _run_loop_on_two_node_ranks(monkeypatch, tmp_path, spied_name, spied_owner):
    """Runs the loop on two fake ranks of one node, returning the thread names of the in-loop calls of the spy."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(nonlocal_sde, "MPI", FAKE_MPI)
    monkeypatch.setattr(mixing, "MPI", FAKE_MPI)
    monkeypatch.setattr(sde_kernels, "MPI", FAKE_MPI)
    run, calls, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=3, epsilon=0.0)
    original = getattr(spied_owner, spied_name)
    seen = []

    def spy(*args, **kwargs):
        if calls:  # the loop has started: everything before the first proposal is setup, not the iteration
            seen.append(threading.current_thread().name)
        return original(*args, **kwargs)

    monkeypatch.setattr(spied_owner, spied_name, spy)
    run_parallel(2, lambda comm, rank: run(comm), hostnames=["n0", "n0"])
    return seen


def test_loop_returns_sigma_on_rank0_only_after_interpolating_the_final_sigma_on_every_rank(monkeypatch, tmp_path):
    """Only rank 0 gets the loop's result back and writes mu_history.npy; every rank interpolates the final sigma."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(nonlocal_sde, "MPI", FAKE_MPI)
    monkeypatch.setattr(mixing, "MPI", FAKE_MPI)
    monkeypatch.setattr(sde_kernels, "MPI", FAKE_MPI)
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=2, epsilon=0.0)
    config.self_energy_interpolation.do_interpolation = True
    seen, writers = [], []

    def interpolate(sigma, beta_target, niv_target, comm):
        seen.append(sigma.mat.copy())
        return sigma.copy() if comm.rank == 0 else None

    def save(path, *a, **k):
        if "mu_history.npy" in str(path):
            writers.append(conftest._rank.get())

    monkeypatch.setattr(nonlocal_sde, "interpolate_sigma", interpolate)
    monkeypatch.setattr(np, "save", save)
    _, res = run_parallel(2, lambda comm, rank: run(comm), hostnames=["n0", "n0"])
    assert isinstance(res[0], SelfEnergy) and res[1] is None
    assert len(seen) == 2 and all(np.array_equal(m.reshape(-1), res[0].mat.reshape(-1)) for m in seen)
    assert writers and set(writers) == {0}


def test_loop_forwards_the_chunk_budgets_to_every_proposal(monkeypatch, tmp_path):
    """The chunk budgets handed to the loop reach every proposal evaluation; None is forwarded as None."""
    run, calls, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=2, epsilon=0.0)
    fake, seen = nonlocal_sde.calculate_sigma_proposal, []

    def spy(*args, **kwargs):
        seen.append(kwargs["chunk_budgets"])
        return fake(*args, **kwargs)

    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_proposal", spy)
    budgets = memory_estimator.ChunkBudgets(678, 9)
    run(chunk_budgets=budgets)
    run()
    assert seen == [budgets, budgets, None, None]


@pytest.mark.parametrize("start", [0, 3])  # a fresh run, and a warm start resuming after iteration 3
@pytest.mark.parametrize(
    "perform, epsilon, max_iter, expected",
    [
        # (iteration counted from the start, save_eliashberg, eliashberg_only) of every proposal call
        (True, 0.0, 3, [(1, False, False), (2, False, False), (3, True, False)]),  # ends at max_iter: last only
        (True, 1e-3, 2, [(1, False, False), (2, True, False)]),  # converges at the last iteration: no extra pass
        (True, 1e-3, 5, [(1, False, False), (2, False, False), (2, True, True)]),  # converges early: one pass
        (False, 1e-3, 5, [(1, False, False), (2, False, False)]),  # no Eliashberg step: never writes
    ],
)
def test_loop_writes_the_eliashberg_intermediates_once(
    monkeypatch, tmp_path, perform, epsilon, max_iter, expected, start
):
    """The loop writes the dumps in its last scheduled iteration only, or in one pass after converging earlier; a warm
    start counts its schedule from the resumed iteration."""
    step = lambda s, n, a: s.copy()  # a fixed point: converges at the first check unless epsilon is zero
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, step, max_iter=max_iter, epsilon=epsilon)
    config.eliashberg.perform_eliashberg = perform
    if start:
        mat = np.full((1, 1, 1, 16), 1.0 + 0.1j, dtype=np.complex64)
        resumed = SelfEnergy(mat, (1, 1, 1), has_compressed_q_dimension=True, beta=10.0)
        monkeypatch.setattr(nonlocal_sde, "get_starting_sigma", lambda default: (resumed, start, True))
        monkeypatch.setattr(nonlocal_sde, "_init_mu_history", lambda warm_start: [config.sys.mu])
    fake, seen = nonlocal_sde.calculate_sigma_proposal, []

    def spy(*args, **kwargs):
        seen.append((args[-1] - start, kwargs.get("save_eliashberg", False), kwargs.get("eliashberg_only", False)))
        return fake(*args, **kwargs)

    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_proposal", spy)
    run()
    assert seen == expected


def test_loop_writes_each_iterate_in_the_background_before_its_window_is_freed(monkeypatch, tmp_path):
    """Rank 0 writes every iterate off the main thread and awaits the write before the next mixing frees its window."""
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=3, epsilon=0.0)
    events, free = [], mpi_utils.free_shared_window

    def slow_save(sigma, name, current_iter):
        threading.Event().wait(0.05)  # a write that outlasts the rest of the iteration unless it is awaited
        events.append((name, current_iter, threading.current_thread() is threading.main_thread(), sigma.mat.copy()))

    monkeypatch.setattr(nonlocal_sde, "_save_sigma_iteration", slow_save)
    proposal, inside = nonlocal_sde.calculate_sigma_proposal, []

    def proposing(*args, **kwargs):
        inside.append(True)
        try:
            return proposal(*args, **kwargs)
        finally:
            inside.pop()

    def freeing(win, comm):
        if not inside:  # the windows of the iterate, the core rows and the shell offset, not the proposal's own
            events.append("free")
        free(win, comm)

    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_proposal", proposing)
    monkeypatch.setattr(mpi_utils, "free_shared_window", freeing)
    result = run()

    saves = [event for event in events if event != "free"]
    expected = ["free"] * 3 + [1] + ["free"] * 3 + [2] + ["free"] * 3 + [3]
    assert [event if event == "free" else event[1] for event in events] == expected
    assert all(name == "sigma_dga" and not on_main for name, _, on_main, _ in saves)
    assert np.array_equal(saves[-1][3].reshape(result.mat.shape), result.mat)


@pytest.mark.parametrize("tracker", [False, True])
def test_loop_lets_the_other_ranks_sleep_through_the_serial_steps_of_rank_0(monkeypatch, tmp_path, tracker):
    """Each iteration idles while rank 0's node finishes the proposal (its node in the finish, the others after it)
    and while the owners mix (rank 0 alone with the tracker), before the windows are freed, and the run idles at its
    end."""
    step = _affine_core_step(_STABLE_GAINS)
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, step, max_iter=2, epsilon=0.0)
    config.stabilization.use_jacobian_stabilization = tracker
    events, free, mix = [], mpi_utils.free_shared_window, mixing.apply_mixing_strategy
    monkeypatch.setattr(mpi_utils, "idle_barrier", lambda comm, *a, **k: events.append("idle"))
    monkeypatch.setattr(mpi_utils, "free_shared_window", lambda win, comm: events.append("free") or free(win, comm))
    monkeypatch.setattr(mixing, "apply_mixing_strategy", lambda *a, **k: events.append("mix") or mix(*a, **k))
    monkeypatch.setattr(nonlocal_sde, "update_mu", lambda *a, **k: events.append("mu") or 0.5)
    run()
    # the finish idles first (no terms to free here); the loop then idles, mixes, idles and frees three windows
    assert events == (["idle", "idle", "mix", "idle"] + ["free"] * 3 + ["mu"]) * 2 + ["idle"]


def test_loop_raises_the_error_of_a_background_iterate_write(monkeypatch, tmp_path):
    """A failed background write of an iterate surfaces as the loop's own error."""
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=2, epsilon=0.0)
    monkeypatch.setattr(nonlocal_sde, "_save_sigma_iteration", MagicMock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        run()


@pytest.mark.parametrize(
    "perform, epsilon, max_iter, fitted",
    [
        (False, 0.0, 3, 3),  # ends at max_iter: the third proposal's slice
        (False, 1e-3, 5, 2),  # converges early: the second proposal's slice
        (True, 1e-3, 5, 3),  # converges early with the Eliashberg step: the post-loop pass's slice
    ],
)
def test_loop_fits_the_ornstein_zernike_form_once_after_the_last_proposal(
    monkeypatch, tmp_path, perform, epsilon, max_iter, fitted
):
    """The loop fits the Ornstein-Zernike form once, at its end, to the static slice the last proposal kept."""
    step = lambda s, n, a: s.copy()  # a fixed point: converges at the first check unless epsilon is zero
    run, calls, _ = _setup_self_energy_loop(monkeypatch, tmp_path, step, max_iter=max_iter, epsilon=epsilon)
    config.eliashberg.perform_eliashberg = perform
    fake, fits = nonlocal_sde.calculate_sigma_proposal, []

    def keeping(*args, **kwargs):
        kwargs["static_magn"][:] = [len(calls) + 1]
        return fake(*args, **kwargs)

    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_proposal", keeping)
    monkeypatch.setattr(nonlocal_sde, "perform_ornstein_zernike_fit", fits.append)
    run()
    assert fits == [fitted]


def test_finish_keeps_the_static_magnetic_slice_for_the_loops_fit(monkeypatch):
    """Rank 0 replaces the held slice with the w = 0 magnetic susceptibility, skips the density one and fits nothing."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    monkeypatch.setattr(nonlocal_sde, "perform_ornstein_zernike_fit", MagicMock(side_effect=AssertionError))
    monkeypatch.setattr(nonlocal_sde, "_monitor_chi_phys", lambda chi, dist: None)
    mat = np.arange(10, dtype=np.complex64).reshape(2, 1, 1, 1, 1, 5)
    static = mat[..., 2:3].copy()
    dist = MagicMock()
    dist.comm.size, dist.comm.rank = 1, 0
    dist.gather.side_effect = dist.scatter.side_effect = lambda m: m
    kept = ["previous"]

    for channel in (SpinChannel.DENS, SpinChannel.MAGN):
        chi = FourPoint(mat.copy(), channel, (2, 1, 1), 1, 0, True, True, True)
        nonlocal_sde._finish_physical_susceptibility(chi, dist, static_magn=kept)
        assert kept == ["previous"] if channel == SpinChannel.DENS else len(kept) == 1

    assert not kept[0].full_niw_range and np.array_equal(kept[0].mat, static)


@pytest.mark.parametrize("lambda_on", [False, True])
def test_finish_without_a_lambda_correction_hands_the_momenta_to_the_loops_single_write(monkeypatch, lambda_on):
    """Without a lambda correction the holder takes a copy of the rank's momenta and nothing is gathered or written."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    monkeypatch.setattr(nonlocal_sde, "_monitor_chi_phys", lambda chi, dist: None)
    monkeypatch.setattr(nonlocal_sde, "_select_and_apply_lambda_correction", lambda chi, lam: (chi, None))
    monkeypatch.setattr(config.lambda_correction, "perform_lambda_correction", False)
    monkeypatch.setattr(config.stabilization, "use_lambda_correction", lambda_on)
    saved = []
    monkeypatch.setattr(FourPoint, "save", lambda self, name, output_dir: saved.append(name))
    mat = np.arange(10, dtype=np.complex64).reshape(2, 1, 1, 1, 1, 5)
    dist = MagicMock()
    dist.comm.size, dist.comm.rank = 1, 0
    dist.gather.side_effect = dist.scatter.side_effect = lambda m: m
    held = {}

    chi, mass = nonlocal_sde._finish_physical_susceptibility(
        FourPoint(mat.copy(), SpinChannel.DENS, (2, 1, 1), 1, 0, True, True, True), dist, last_chi=held
    )
    assert mass is None

    assert np.array_equal(chi.mat, mat)
    if lambda_on:
        assert dist.gather.called and dist.scatter.called and saved == ["chi_phys_q_dens"] and held == {}
    else:
        assert not dist.gather.called and not dist.scatter.called and not saved
        assert list(held) == [SpinChannel.DENS] and held[SpinChannel.DENS] is not chi
        assert np.array_equal(held[SpinChannel.DENS].mat, mat)


def test_loop_writes_the_held_susceptibilities_once_after_the_last_proposal(monkeypatch, tmp_path):
    """The loop writes the susceptibilities its proposals held once, after the last one, with the OZ slice holder."""
    run, calls, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=3, epsilon=0.0)
    fake, writes = nonlocal_sde.calculate_sigma_proposal, []

    def holding(*args, **kwargs):
        kwargs["last_chi"][SpinChannel.MAGN] = len(calls) + 1
        return fake(*args, **kwargs)

    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_proposal", holding)
    monkeypatch.setattr(
        nonlocal_sde, "_write_physical_susceptibility", lambda chi, dist, static_magn: writes.append((chi, static_magn))
    )
    run()
    assert writes == [(3, [])]


def test_early_converged_loop_builds_the_eliashberg_intermediates_from_the_final_sigma_and_mu(monkeypatch, tmp_path):
    """The post-loop pass starts from the returned self-energy and the last chemical potential, like a next iteration."""
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=5, epsilon=1e-3)
    config.eliashberg.perform_eliashberg = True
    mus = iter([0.51, 0.52])
    monkeypatch.setattr(nonlocal_sde, "update_mu", lambda *a, **k: next(mus))
    fake, passes = nonlocal_sde.calculate_sigma_proposal, []

    def spy(sigma_in, mu, *args, **kwargs):
        if kwargs.get("eliashberg_only"):
            passes.append((sigma_in.mat.copy(), mu, args[-1]))
        return fake(sigma_in, mu, *args, **kwargs)

    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_proposal", spy)
    result = run()
    assert len(passes) == 1
    sigma_mat, mu, current_iter = passes[0]
    assert np.array_equal(sigma_mat.reshape(-1), result.mat.reshape(-1))
    assert mu == 0.52 and current_iter == 2


def test_resumed_run_shares_the_starting_iterate_per_node_before_the_first_proposal(monkeypatch, tmp_path):
    """A resumed run reads its iterate on rank 0 only and hands it to the node-shared window before iteration one."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(nonlocal_sde, "MPI", FAKE_MPI)
    monkeypatch.setattr(mixing, "MPI", FAKE_MPI)
    monkeypatch.setattr(sde_kernels, "MPI", FAKE_MPI)
    run, calls, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=2, epsilon=0.0)
    monkeypatch.setattr(nonlocal_sde, "_init_mu_history", lambda warm_start: [config.sys.mu])
    original, before, loads, broadcasts = nonlocal_sde._share_sigma_per_node, [], [], []

    def spy(sigma, comm, node_comm, roots_comm):
        first = not calls  # read before the collective share: a rank past it may already run the first proposal
        shared, win = original(sigma, comm, node_comm, roots_comm)
        if first:
            before.append((threading.current_thread().name, complex(shared.mat.reshape(-1)[0])))
        return shared, win

    monkeypatch.setattr(nonlocal_sde, "_share_sigma_per_node", spy)
    monkeypatch.setattr(mpi_utils.MpiDistributor, "bcast_npoint", lambda self, obj, root=0: broadcasts.append(obj))

    mat = np.full((1, 1, 1, 16), 0.5 + 0.2j, dtype=np.complex64)

    def loaded(default):
        loads.append(threading.current_thread().name)
        return SelfEnergy(mat.copy(), (1, 1, 1), has_compressed_q_dimension=True, beta=10.0), 3, True

    monkeypatch.setattr(nonlocal_sde, "get_starting_sigma", loaded)
    run_parallel(2, lambda comm, rank: run(comm), hostnames=["n0", "n0"])
    assert loads == ["rank0"]
    value = complex(np.complex64(0.5 + 0.2j))
    assert sorted(before) == [("rank0", value), ("rank1", value)]
    assert broadcasts == []

    before.clear()
    calls.clear()
    monkeypatch.setattr(nonlocal_sde, "get_starting_sigma", lambda default: (default, 0, False))
    run_parallel(2, lambda comm, rank: run(comm), hostnames=["n0", "n0"])
    assert before == []


@pytest.mark.parametrize("start", [3, 0])  # resuming after iteration 3, and a warm start without raw iterates
def test_warm_start_holds_the_dmft_filling_and_resolves_mu(monkeypatch, tmp_path, start):
    """A resumed run holds the DMFT lattice filling, not its start's filling at the predecessor's mu, and re-solves
    the start's mu for it before the first proposal, which is iteration start + 1."""
    run, calls, logger = _setup_self_energy_loop(
        monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=1, epsilon=0.0
    )
    config.sys.mu_dmft = 0.5
    resumed = SelfEnergy(
        np.full((1, 1, 1, 16), 0.5 + 0.2j, dtype=np.complex64), (1, 1, 1), has_compressed_q_dimension=True, beta=10.0
    )
    monkeypatch.setattr(nonlocal_sde, "get_starting_sigma", lambda default: (resumed, start, True))
    monkeypatch.setattr(nonlocal_sde, "_init_mu_history", lambda warm_start: [0.7])  # the predecessor's mu

    built = []

    def g_full(siw, mu, ek, beta, real_dispersion=None, orbitals=None):
        n = 0.85 if np.isclose(siw.mat.reshape(-1)[0], 1.0 + 0.1j) and mu == 0.5 else 0.8621
        fill = (n, np.eye(1, dtype=np.complex128), np.full((1, 1, 1, 1, 1), n / 2))
        return SimpleNamespace(get_fill_nonlocal=lambda: fill, save=lambda *a, **k: None, free=lambda: None)

    monkeypatch.setattr(
        nonlocal_sde,
        "GreensFunction",
        SimpleNamespace(
            get_g_full=lambda *a, **k: built.append(a) or g_full(*a, **k),
            get_occupation=lambda *a, **k: g_full(*a, **k).get_fill_nonlocal(),
        ),
    )
    monkeypatch.setattr(sde_kernels, "GreensFunction", nonlocal_sde.GreensFunction)
    solves = []
    monkeypatch.setattr(nonlocal_sde, "update_mu", lambda mu0, n, *a, **k: solves.append((mu0, n)) or 0.42)
    fake, proposal_mus, iterations = nonlocal_sde.calculate_sigma_proposal, [], []

    def spy(sigma_in, mu, *args, **kwargs):
        proposal_mus.append(mu)
        iterations.append(args[-1])
        return fake(sigma_in, mu, *args, **kwargs)

    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_proposal", spy)
    run()
    assert solves[0] == (0.7, 0.85)  # the start's mu re-solved for the DMFT lattice filling
    assert proposal_mus[0] == 0.42 and config.sys.n == 0.85 and iterations[0] == start + 1
    assert all(n == 0.85 for _, n in solves)  # every later mu update holds the same filling
    infos = [str(c.args[0]) for c in logger.info.call_args_list]
    assert "Filling of the updated Green's function: 1.000000 (target 0.850000)." in infos  # the stub reports 1.0
    assert f"Using previous calculation and starting the self-consistency loop at iteration {start + 1}." in infos
    assert built == []  # without the DMFT spectrum no whole-box Green's function is built, only its occupation


def test_dmft_spectrum_builds_and_saves_the_lattice_green_function_once_next_to_a_warm_start(monkeypatch, tmp_path):
    """With the DMFT spectrum rank 0 builds and saves the DMFT lattice Green's function once, at the DMFT chemical
    potential; the warm start still takes its filling and its occupation from the occupation alone."""
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=1, epsilon=0.0)
    config.sys.mu_dmft = 0.5
    monkeypatch.setattr(config.ana_cont, "do_spectrum_dmft", True, raising=False)
    start = SelfEnergy(
        np.full((1, 1, 1, 16), 0.5 + 0.2j, dtype=np.complex64), (1, 1, 1), has_compressed_q_dimension=True, beta=10.0
    )
    monkeypatch.setattr(nonlocal_sde, "get_starting_sigma", lambda default: (start, 3, True))
    monkeypatch.setattr(nonlocal_sde, "_init_mu_history", lambda warm_start: [0.7])
    monkeypatch.setattr(nonlocal_sde, "update_mu", lambda *a, **k: 0.42)
    fill = (0.85, np.eye(1, dtype=np.complex128), np.zeros((1, 1, 1, 1, 1)))
    built, saved, occupations = [], [], []

    def g_full(siw, mu, ek, beta, orbitals=None):
        built.append(mu)
        return SimpleNamespace(save=lambda **k: saved.append(k["name"]), free=lambda: None)

    def occupation(siw, mu, ek, beta, real_dispersion=None, orbitals=None):
        occupations.append(mu)
        return fill

    monkeypatch.setattr(nonlocal_sde, "GreensFunction", SimpleNamespace(get_g_full=g_full, get_occupation=occupation))

    monkeypatch.setattr(sde_kernels, "GreensFunction", SimpleNamespace(get_g_full=g_full, get_occupation=occupation))
    run()
    assert built == [0.5] and saved == ["g_latt_dmft"]
    assert occupations == [0.5, 0.42]  # the DMFT filling, then the start's occupation at the re-solved mu


def test_fresh_start_occupies_a_real_reading_slice_of_a_complex_dispersion_as_complex(monkeypatch, tmp_path):
    """Every rank occupies its slice of a complex dispersion told the dispersion is complex, also the rank whose
    slice alone reads as real."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(nonlocal_sde, "MPI", FAKE_MPI)
    monkeypatch.setattr(mixing, "MPI", FAKE_MPI)
    monkeypatch.setattr(sde_kernels, "MPI", FAKE_MPI)
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=1, epsilon=0.0)
    config.lattice.k_grid = bz.KGrid((2, 1, 1), symmetries=[])
    ek = np.array([0.0, 0.3j]).reshape(2, 1, 1, 1, 1)  # the first momentum real alone, the whole dispersion complex
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: ek)
    occupied, fill = [], (1.0, np.eye(1, dtype=np.complex128), np.zeros((1, 1, 1, 1, 1)))
    greens = vars(nonlocal_sde.GreensFunction) | {
        "get_occupation": lambda *a, **k: occupied.append((threading.current_thread().name, *a[2:])) or fill
    }
    monkeypatch.setattr(nonlocal_sde, "GreensFunction", SimpleNamespace(**greens))
    monkeypatch.setattr(sde_kernels, "GreensFunction", SimpleNamespace(**greens))
    run_parallel(2, lambda comm, rank: run(comm), hostnames=["n0", "n0"])
    assert sorted((name, ek_my.ravel().tolist(), real) for name, ek_my, _, real in occupied) == [
        ("rank0", [0.0], False),
        ("rank1", [0.3j], False),
    ]


def test_warm_start_and_loop_solve_mu_on_every_rank_with_its_momenta(monkeypatch, tmp_path):
    """Both mu searches run on every rank on its own rows of the start and of the mixed iterate with one moment."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(nonlocal_sde, "MPI", FAKE_MPI)
    monkeypatch.setattr(mixing, "MPI", FAKE_MPI)
    monkeypatch.setattr(sde_kernels, "MPI", FAKE_MPI)
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=1, epsilon=0.0)
    config.lattice.k_grid = bz.KGrid((3, 1, 1), symmetries=[])
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: np.zeros((3, 1, 1, 1, 1)))
    mat = (np.arange(3.0)[:, None, None, None] + 0.1j + np.zeros((3, 1, 1, 16))).astype(np.complex64)
    start = SelfEnergy(mat, (3, 1, 1), has_compressed_q_dimension=True, beta=10.0)
    monkeypatch.setattr(nonlocal_sde, "get_starting_sigma", lambda default: (start, 3, True))
    monkeypatch.setattr(nonlocal_sde, "_init_mu_history", lambda warm_start: [0.7])
    build, mixed, seen = nonlocal_sde._build_iterate_window, [], []

    def building(*args):
        sigma, win, removed = build(*args)
        if threading.current_thread().name == "rank0":
            mixed.append(sigma.mat.reshape(3, 1, 1, -1).copy())
        return sigma, win, removed

    def solve(mu0, n, ek, sigma_mat, beta, smom0, logger=None, mpi_dist=None, orbitals=None, wedge=None):
        seen.append((threading.current_thread().name, mpi_dist, sigma_mat.copy(), smom0, wedge))
        return 0.42

    monkeypatch.setattr(nonlocal_sde, "_build_iterate_window", building)
    monkeypatch.setattr(nonlocal_sde, "update_mu", solve)
    run_parallel(2, lambda comm, rank: run(comm), hostnames=["n0", "n0"])
    calls = sorted(seen, key=lambda c: c[0])  # per rank: the warm-start search, then the loop's
    assert [(c[0], c[1].ntasks) for c in calls] == [("rank0", 3)] * 2 + [("rank1", 3)] * 2 and len(mixed) == 1
    assert calls[0][1].my_slice.stop == calls[2][1].my_slice.start > 0
    assert all(np.array_equal(c[2], (start.mat, mixed[0])[i % 2][c[1].my_slice]) for i, c in enumerate(calls))
    assert all(np.array_equal(c[3], calls[i % 2][3]) and c[4] is None for i, c in enumerate(calls))


def _momentum_dependent_sigma(rng, nk_tot, o, niv):
    """A complex64 self-energy array ``[k, o, o, 2 niv]``: a real symmetric part per momentum and a causal diagonal."""
    static = rng.standard_normal((nk_tot, o, o)) * 0.1
    sign = np.sign(np.arange(-niv, niv) + 0.5)
    mat = (static + static.swapaxes(1, 2))[..., None] - 0.3j * sign * np.eye(o)[None, :, :, None]
    return mat.astype(np.complex64)


def test_occupation_on_slices_equals_the_occupation_of_every_momentum_at_once(monkeypatch):
    """Every rank occupying its own momenta assembles the filling and occupations of the whole grid bit for bit."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, o, rng = (4, 3, 1), 2, np.random.default_rng(3)
    config.lattice.k_grid, config.sys.beta = bz.KGrid(nk, symmetries=[]), 10.0
    ek = rng.standard_normal(nk + (o, o))
    ek = ek + ek.swapaxes(-1, -2)
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: ek)
    mat = _momentum_dependent_sigma(rng, 12, o, 8)
    whole = SelfEnergy(mat.copy(), nk, has_compressed_q_dimension=True, beta=10.0)
    moments, ref = whole.smom, GreensFunction.get_occupation(whole, 0.4, ek, 10.0)

    def fn(comm, rank):
        dist = mpi_utils.MpiDistributor(ntasks=12, comm=comm)
        rows = mat[dist.my_slice].copy()
        sigma = SelfEnergy(rows, (len(rows), 1, 1), has_compressed_q_dimension=True, calc_smom=False, beta=10.0)
        sigma._smom0, sigma._smom1 = moments
        return nonlocal_sde._occupation_on_slices(sigma, 0.4, dist)

    _, res = run_parallel(5, fn)
    assert all(n == ref[0] and np.array_equal(occ, ref[1]) and np.array_equal(occ_k, ref[2]) for n, occ, occ_k in res)


@pytest.mark.parametrize("niv_start", [6, 24])  # a start inside the loop's box of 13, and one on the DMFT box
def test_warm_start_sums_both_fillings_on_every_rank_as_rank_0_would_on_the_whole_grid(
    monkeypatch, tmp_path, niv_start
):
    """A warm start's DMFT filling and its start's occupation, summed rank by rank, equal the whole-grid sums."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(nonlocal_sde, "MPI", FAKE_MPI)
    monkeypatch.setattr(mixing, "MPI", FAKE_MPI)
    monkeypatch.setattr(sde_kernels, "MPI", FAKE_MPI)
    _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=1, epsilon=0.0)
    nk, o, rng = (5, 1, 1), 2, np.random.default_rng(11)
    config.sys.n_bands, config.sys.mu_dmft, config.box.niv_dmft = o, 0.3, 24
    config.lattice.k_grid = bz.KGrid(nk, symmetries=[])
    ek = rng.standard_normal(nk + (o, o))
    ek = ek + ek.swapaxes(-1, -2)
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: ek)
    dmft_mat, start_mat = _momentum_dependent_sigma(rng, 1, o, 24), _momentum_dependent_sigma(rng, 5, o, niv_start)

    def sigma(mat, grid):
        return SelfEnergy(mat.copy(), grid, has_compressed_q_dimension=True, beta=10.0)

    whole = sigma(start_mat, nk).concatenate_self_energies(sigma(dmft_mat, (1, 1, 1)))
    n_ref = GreensFunction.get_occupation(sigma(dmft_mat, (1, 1, 1)), 0.3, ek, 10.0)[0]
    _, occ_ref, occ_k_ref = GreensFunction.get_occupation(whole, 0.5, ek, 10.0)
    monkeypatch.setattr(nonlocal_sde.GreensFunction, "get_occupation", GreensFunction.get_occupation)
    monkeypatch.setattr(nonlocal_sde, "get_starting_sigma", lambda default: (sigma(start_mat, nk), 3, True))
    monkeypatch.setattr(nonlocal_sde, "_init_mu_history", lambda warm_start: [0.7])
    fake, seen = nonlocal_sde.calculate_sigma_proposal, []

    def spy(*args, **kwargs):
        seen.append((config.sys.n, config.sys.occ.copy(), config.sys.occ_k.copy()))
        return fake(*args, **kwargs)

    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_proposal", spy)

    def fn(comm, rank):
        v_nonloc = Interaction(np.zeros(nk + (o,) * 4), SpinChannel.NONE, nk) if rank == 0 else None
        dmft = sigma(dmft_mat, (1, 1, 1))
        nonlocal_sde.calculate_self_energy_q(comm, None, v_nonloc, dmft, dmft.copy())

    run_parallel(3, fn, hostnames=["n0"] * 3)
    assert len(seen) == 3 and np.abs(occ_k_ref - occ_ref).max() > 1e-3
    assert all(
        n == n_ref and np.array_equal(occ, occ_ref) and np.array_equal(occ_k, occ_k_ref) for n, occ, occ_k in seen
    )


def test_loop_sums_mu_and_the_occupation_over_the_momenta_picked_for_its_mixed_iterate(monkeypatch, tmp_path):
    """The loop's mu search and occupation take the rows, distributor and star weights picked for the mixed iterate."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(nonlocal_sde, "MPI", FAKE_MPI)
    monkeypatch.setattr(mixing, "MPI", FAKE_MPI)
    monkeypatch.setattr(sde_kernels, "MPI", FAKE_MPI)
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=1, epsilon=0.0)
    config.lattice.k_grid = bz.KGrid((4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: np.zeros((4, 4, 1, 1, 1)))
    mat = np.full((16, 1, 1, 16), 1.0 + 0.1j, dtype=np.complex64)
    start = SelfEnergy(mat, (4, 4, 1), has_compressed_q_dimension=True, beta=10.0)
    monkeypatch.setattr(nonlocal_sde, "get_starting_sigma", lambda default: (start, 3, True))
    monkeypatch.setattr(nonlocal_sde, "_init_mu_history", lambda warm_start: [0.7])
    picked, solved, occupied = [], [], []

    def pick(sigma, donor, d_irr, d_full, comm):
        picked.append((type(sigma), donor.nq, d_irr.ntasks, d_full.ntasks))
        return "rows", d_irr, "wedge"

    def occupy(sigma, donor, d_full, mu, d_irr=None):
        occupied.append((mu, d_full.ntasks, None if d_irr is None else d_irr.ntasks))
        return 1.0, np.zeros((1, 1)), np.zeros((1, 1, 1, 1, 1)), 0.0, 0.0

    def solve(mu0, n, ek, sigma_mat, beta, smom0, logger=None, mpi_dist=None, orbitals=None, wedge=None):
        solved.append((sigma_mat, mpi_dist.ntasks, wedge))
        return 0.42

    monkeypatch.setattr(nonlocal_sde, "_lattice_sum_momenta", pick)
    monkeypatch.setattr(nonlocal_sde, "update_mu", solve)
    monkeypatch.setattr(sde_kernels, "update_occ_and_energies_distributed", occupy)
    run()
    assert picked == [(SelfEnergy, (1, 1, 1), 6, 16)] and occupied == [(0.42, 16, 6)]
    assert solved[1:] == [("rows", 6, "wedge")]  # after the warm start's search


def test_loop_pads_only_the_rows_of_each_ranks_share_of_its_node(monkeypatch, tmp_path):
    """No rank pads a whole self-energy with the DMFT tail: every rank of a node pads the rows of its share."""
    concatenate, rows = SelfEnergy.concatenate_self_energies, []

    def spy(self, *args, **kwargs):
        rows.append(len(self.mat))
        return concatenate(self, *args, **kwargs)

    monkeypatch.setattr(SelfEnergy, "concatenate_self_energies", spy)
    _loop_on_grid(monkeypatch, tmp_path, "linear", ["n0", "n0", "n1", "n1"])
    assert rows and max(rows) == 2  # the 4 x 1 x 1 grid over two ranks per node


def test_loop_measures_the_step_proposal_and_map_residuals_on_the_owners_of_rows(monkeypatch, tmp_path):
    """The owners of momentum rows, here rank 0 with the one momentum, measure the step and map residuals every
    iteration and the proposal's from the second on."""
    seen = _run_loop_on_two_node_ranks(monkeypatch, tmp_path, "relative_core_residual", mixing)
    assert seen == ["rank0"] * 8


_FIXED_POINT = 0.3 - 0.2j
_STABLE_GAINS = np.linspace(-0.4, -0.04, 8)
_UNSTABLE_GAINS = np.array([-0.40, -0.34, 1.30, -0.28, -0.22, -0.16, -0.10, -0.04])
_DEGENERATE_STABLE_GAINS = np.full(8, 0.5)


def _mirrored(window: np.ndarray) -> np.ndarray:
    """Sets the negative frequencies of a single-band window to the Hermitian mirror of the positive ones, in place."""
    niv = window.shape[-1] // 2
    window[..., :niv] = np.conj(window[..., niv:][..., ::-1])
    return window


def _affine_core_step(gains: np.ndarray):
    """A synthetic map S(x) = x* + A (x - x*) on the core window, A = diag(gains) in [Re; Im], Hermitian in nu."""

    def step(sigma_in, n_call, annealer):
        sigma_out = sigma_in.copy()
        niv_core = config.box.niv_core
        window = sigma_out.mat[..., sigma_out.niv - niv_core : sigma_out.niv + niv_core]
        target = to_vec(np.full(window.shape, _FIXED_POINT))
        window[...] = _mirrored(to_mat(target + gains * (to_vec(window) - target), window.shape))
        return sigma_out

    return step


def _distinct_rows_step(sigma_in, n_call, annealer):
    """A map whose momentum rows all differ: the core of every momentum contracts at its own rate to a k-dependent
    fixed point, and a k-dependent constant (with two bands Hermitian and odd under time reversal off the diagonal)
    shifts every frequency, so the shell offset of the proposal depends on the momentum as well."""
    n_k, nb, niv_core = config.lattice.k_grid.nk_tot, config.sys.n_bands, config.box.niv_core
    mat = sigma_in.compress_q_dimension().mat
    mat = np.broadcast_to(mat, (n_k, *mat.shape[1:])).copy()
    k = np.arange(n_k)[:, None, None, None]
    shift = (1 + k) * np.array([[0.1, 0.05j], [-0.05j, -0.1]])[:nb, :nb, None]
    niv = mat.shape[-1] // 2
    window = mat[..., niv - niv_core : niv + niv_core]
    target = _FIXED_POINT + 2.0 * shift
    window[...] = target - (0.2 + 0.1 * k) * (window - target)
    mat += shift
    return SelfEnergy(mat, config.lattice.k_grid.nk, True, True, calc_smom=False, beta=10.0)


def _core_distance(sigma):
    """Returns the relative L2 distance of a self-energy's core window from the synthetic map's fixed point."""
    window = sigma.mat[..., sigma.niv - config.box.niv_core : sigma.niv + config.box.niv_core]
    target = to_vec(_mirrored(np.full(window.shape, _FIXED_POINT)))
    return float(np.linalg.norm(to_vec(window) - target) / np.linalg.norm(target))


def _affine_loop(monkeypatch, tmp_path, gains, max_iter, epsilon, tracked=True):
    """Sets the loop up on the synthetic affine map of the given gains, with the Jacobian tracking on if tracked."""
    config.stabilization.use_jacobian_stabilization = tracked
    return _setup_self_energy_loop(monkeypatch, tmp_path, _affine_core_step(gains), max_iter=max_iter, epsilon=epsilon)


def test_loop_annealing_runs_pure_phase_after_mass_snaps_to_zero(monkeypatch, tmp_path):
    """When the annealing mass snaps to zero on a converged phase the loop runs one pure iteration before finishing."""
    seen = {}

    def step(sigma_in, n_call, annealer):
        seen["annealer"] = annealer
        annealer._gaps.update({"dens": -4e-2, "magn": 0.01} if n_call == 1 else {"dens": 0.01, "magn": 0.01})
        return sigma_in.copy()

    run, calls, _ = _setup_self_energy_loop(monkeypatch, tmp_path, step)
    config.stabilization.use_lambda_annealing = True
    run()

    assert len(calls) == 4
    assert seen["annealer"].mass_present is False


def test_loop_lambda_correction_release_runs_pure_phase_before_finishing(monkeypatch, tmp_path):
    """The lambda-correction scaffold releases on first relaxed convergence, then converges the pure map."""

    def step(sigma_in, n_call, annealer):
        return sigma_in.copy()

    run, calls, logger = _setup_self_energy_loop(monkeypatch, tmp_path, step)
    config.stabilization.use_lambda_correction = True
    run()

    assert len(calls) == 3
    assert config.stabilization.use_lambda_correction is False
    assert any(
        "Self-consistency with the lambda correction reached" in str(c.args[0]) for c in logger.info.call_args_list
    )


def test_loop_one_shot_lambda_correction_never_fires_release(monkeypatch, tmp_path):
    """The one-shot perform_lambda_correction never relaxes epsilon or fires the release; the flag stays enabled."""

    def step(sigma_in, n_call, annealer):
        return sigma_in.copy()

    run, calls, logger = _setup_self_energy_loop(monkeypatch, tmp_path, step)
    config.lambda_correction.perform_lambda_correction = True
    run()

    assert len(calls) == 2
    assert config.lambda_correction.perform_lambda_correction is True
    assert not any("lambda correction reached" in str(c.args[0]) for c in logger.info.call_args_list)


def test_loop_flag_off_never_builds_tracker_or_history(monkeypatch, tmp_path):
    """With the Jacobian flag off the loop mixes without a tracker and allocates no pair history for linear mixing."""
    run, calls, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy())
    spy = create_autospec(mixing.apply_mixing_strategy, wraps=mixing.apply_mixing_strategy)
    monkeypatch.setattr(mixing, "apply_mixing_strategy", spy)
    run()
    assert len(calls) == 2 and len(spy.call_args_list) == 2
    assert all(call.args[3] is None and call.args[4] is None for call in spy.call_args_list)


def test_loop_does_not_converge_while_the_map_residual_stays_above_epsilon(monkeypatch, tmp_path):
    """Steps that stop while the map residual stays put above epsilon never reach the verdict."""
    run, calls, logger = _affine_loop(monkeypatch, tmp_path, _STABLE_GAINS, max_iter=10, epsilon=1e-3, tracked=False)
    monkeypatch.setattr(mixing, "apply_mixing_strategy", lambda new, old, *a, **k: old.copy())
    run()
    assert len(calls) == 10
    assert not any("Self-consistency of sigma and mu reached" in str(c.args[0]) for c in logger.info.call_args_list)


@pytest.mark.parametrize("alternating, iterations", [(False, 2), (True, 10)], ids=["settled", "alternating"])
def test_loop_waits_for_the_proposal_to_settle(monkeypatch, tmp_path, alternating, iterations):
    """Proposals alternating around a fixed iterate block the verdict, though step and map residual lie below eps."""

    def step(sigma_in, n_call, annealer):
        proposal = sigma_in.copy()
        proposal.mat *= 1 + (-1) ** (n_call if alternating else 0) * 9e-4
        return proposal

    run, calls, _ = _setup_self_energy_loop(monkeypatch, tmp_path, step, max_iter=10, epsilon=1e-3)
    monkeypatch.setattr(mixing, "apply_mixing_strategy", lambda new, old, *a, **k: old.copy())
    run()
    assert len(calls) == iterations


@pytest.mark.parametrize("mixing, epsilon", [(0.08, 1e-3), (0.5, 5e-4)], ids=["slowly_damped", "contracting"])
def test_loop_converges_with_every_residual_below_epsilon(monkeypatch, tmp_path, mixing, epsilon):
    """A slowly damped map and a plainly contracting one converge with all three residuals below epsilon."""
    run, calls, logger = _affine_loop(
        monkeypatch, tmp_path, _STABLE_GAINS, max_iter=200, epsilon=epsilon, tracked=False
    )
    config.self_consistency.mixing = mixing
    run()
    verdict = [str(c.args[0]) for c in logger.info.call_args_list if "Self-energy convergence: True" in str(c.args[0])]
    assert len(calls) < 200 and len(verdict) == 1
    names = ("relative step residual", "proposal step residual", "map residual")
    assert max(float(verdict[0].split(f"{name}=")[1].split(",")[0]) for name in names) < epsilon


@pytest.mark.parametrize("use_exact_jacobian, max_iter, expected", [(True, 80, 1), (False, 80, 0), (True, 3, 0)])
def test_loop_evaluates_the_exact_jacobian_once_after_pure_convergence(
    monkeypatch, tmp_path, use_exact_jacobian, max_iter, expected
):
    """The exact spectrum is evaluated once, at the converged iterate, only with the flag on and pure convergence."""
    run, calls, _ = _affine_loop(monkeypatch, tmp_path, _STABLE_GAINS, max_iter=max_iter, epsilon=5e-4)
    config.stabilization.use_exact_jacobian = use_exact_jacobian
    seen = []
    monkeypatch.setattr(nonlocal_sde, "_install_exact_jacobian", lambda tracker, sigma, mu, *a: seen.append(sigma))
    result = run()
    assert len(seen) == expected
    if expected:
        assert len(calls) < max_iter and seen[0] is result


def test_loop_releases_the_trackers_loop_state_before_the_exact_jacobian(monkeypatch, tmp_path):
    """After pure convergence rank 0's tracker drops its loop state before the converged-point Jacobian is built."""
    run, _, _ = _affine_loop(monkeypatch, tmp_path, _STABLE_GAINS, max_iter=80, epsilon=5e-4)
    config.stabilization.use_exact_jacobian = True
    events, release = [], JacobianTracker.release_after_loop

    def release_after_loop(tracker):
        events.append("release")
        release(tracker)

    def install(tracker, *args):
        events.append(("exact", tracker.w is None and tracker._last_u is None))

    monkeypatch.setattr(JacobianTracker, "release_after_loop", release_after_loop)
    monkeypatch.setattr(nonlocal_sde, "_install_exact_jacobian", install)
    run()
    assert events == ["release", ("exact", True)]


@pytest.mark.parametrize(
    "v, tracked, exact, expected",
    [(0.3, True, True, [(0, True)]), (0.3, True, False, [(0, False)]), (0.0, True, True, []), (0.3, False, False, [])],
)
def test_loop_warns_once_before_iterating_that_the_tracker_misses_the_v_offset(
    monkeypatch, tmp_path, v, tracked, exact, expected
):
    """With the tracker and a non-zero V^q the loop warns once before its first proposal, naming the exact Jacobian."""
    run, calls, logger = _setup_self_energy_loop(
        monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=3, epsilon=0.0, v=v
    )
    config.stabilization.use_jacobian_stabilization = tracked
    config.stabilization.use_exact_jacobian = exact
    seen = []
    logger.warning.side_effect = lambda message, *a, **k: seen.append((len(calls), message))
    run()
    assert [(n, "exact Jacobian" in message) for n, message in seen if "V^q" in message] == expected


def test_install_exact_jacobian_frees_the_operator_and_installs_rank_0s_spectrum(monkeypatch, stab_logger):
    """The helper builds the operator, solves from rank 0's tracker directions, frees it, and installs on rank 0."""
    spectrum = (np.array([0.5 + 0.0j]), np.array([1e-10]), np.ones((4, 1), dtype=np.complex128))

    def solve_before_free(jac, comm, *starts, block):
        assert not jac.free.called and block is jac.block
        return spectrum

    operator, solve, tracker = MagicMock(), MagicMock(side_effect=solve_before_free), MagicMock()
    tracker.start_directions.return_value = ("least stable", "stiffest")
    monkeypatch.setattr(sigma_jacobian, "ExactJacobian", operator)
    monkeypatch.setattr(sigma_jacobian, "leading_eigenpairs", solve)
    args = ("sigma", 1.5, "u", "v", None, "dmft", "irr", "fbz")
    nonlocal_sde._install_exact_jacobian(tracker, *args, create_comm_mock())
    assert operator.call_args.args[1] == 1.5 and solve.call_args.args[0] is operator.return_value
    assert solve.call_args.args[2:] == ("least stable", "stiffest")
    assert operator.return_value.free.call_count == 1
    tracker.install_exact_spectrum.assert_called_once_with(*spectrum)
    operator.return_value.free.reset_mock()
    nonlocal_sde._install_exact_jacobian(tracker, *args, MagicMock(rank=1))
    assert operator.return_value.free.call_count == 1 and tracker.install_exact_spectrum.call_count == 1
    assert solve.call_args.args[2:] == (None, None) and tracker.start_directions.call_count == 1
    operator.return_value.free.reset_mock()
    solve.side_effect = RuntimeError("ARPACK")
    with pytest.raises(RuntimeError):
        nonlocal_sde._install_exact_jacobian(tracker, *args, create_comm_mock())
    assert operator.return_value.free.call_count == 0


def test_loop_tracker_stabilizes_unstable_synthetic_map(monkeypatch, tmp_path):
    """A map with one unstable direction runs away under plain mixing and reaches its fixed point with the flag on."""
    # the unstable gain sits on the real part of the first positive core frequency, the window the step residual reads
    run, calls, _ = _affine_loop(monkeypatch, tmp_path, _UNSTABLE_GAINS, max_iter=55, epsilon=1e-3, tracked=False)
    diverged = run()
    assert len(calls) == 55
    assert _core_distance(diverged) > 1e3
    run, calls, _ = _affine_loop(monkeypatch, tmp_path, _UNSTABLE_GAINS, max_iter=80, epsilon=5e-4)
    stabilized = run()
    assert len(calls) < 80
    assert _core_distance(stabilized) < 1e-2


def test_loop_tracker_stabilizes_map_with_degenerate_stable_gains(monkeypatch, tmp_path):
    """A map sharing one stable gain across all directions leaves a rank-deficient secant window but still converges."""
    run, calls, _ = _affine_loop(monkeypatch, tmp_path, _DEGENERATE_STABLE_GAINS, max_iter=80, epsilon=5e-4)
    stabilized = run()
    assert len(calls) < 80
    assert _core_distance(stabilized) < 1e-2


def test_loop_tracker_pauses_flips_while_scaffold_active(monkeypatch, tmp_path):
    """Flips stay paused while the lambda-correction scaffold is active and are allowed again after its release."""
    run, _, _ = _affine_loop(monkeypatch, tmp_path, _STABLE_GAINS, max_iter=30, epsilon=1e-3)
    config.stabilization.use_lambda_correction = True
    spy = create_autospec(JacobianTracker.update_recorded, wraps=JacobianTracker.update_recorded)
    monkeypatch.setattr(nonlocal_sde.JacobianTracker, "update_recorded", spy)
    run()
    flags = [call.kwargs["allow_flip"] for call in spy.call_args_list]
    assert flags.count(False) > 0 and flags.count(True) > 0
    assert flags.index(True) == flags.count(False)


def test_loop_tracker_keeps_its_vectors_on_the_weighted_sector_of_the_window(monkeypatch, tmp_path):
    """The loop's tracker records and estimates on the weighted sector, half the real window of one momentum."""
    run, _, _ = _affine_loop(monkeypatch, tmp_path, _UNSTABLE_GAINS, max_iter=15, epsilon=1e-3)
    spy = create_autospec(JacobianTracker.record, wraps=JacobianTracker.record)
    monkeypatch.setattr(nonlocal_sde.JacobianTracker, "record", spy)
    run()
    tracker, window = spy.call_args.args[0], spy.call_args.args[1]
    recorded = tracker.record(window, window)[0].size
    assert recorded == tracker._last_certified[4].shape[0] == 2 * config.box.niv_core == to_vec(window).size // 2
    norm = np.linalg.norm(window)
    assert np.allclose(np.linalg.norm(tracker._to_sector(_mirrored(window.copy()))), norm, atol=1e-6 * norm)


def test_loop_tracker_event_feeds_history_cap(monkeypatch, tmp_path):
    """A tracker event reaches the accelerated-mixing cap while the tracker's own raw window is never shortened."""
    run, _, _ = _affine_loop(monkeypatch, tmp_path, _UNSTABLE_GAINS, max_iter=15, epsilon=1e-3)
    cap_spy = create_autospec(mixing.mixing_history_cap, wraps=mixing.mixing_history_cap)
    update_spy = create_autospec(JacobianTracker.update_recorded, wraps=JacobianTracker.update_recorded)
    monkeypatch.setattr(mixing, "mixing_history_cap", cap_spy)
    monkeypatch.setattr(nonlocal_sde.JacobianTracker, "update_recorded", update_spy)
    run()
    events = [call.args[3] for call in cap_spy.call_args_list if len(call.args) == 4 and call.args[3] is not None]
    lengths = [len(call.args[1]) for call in update_spy.call_args_list]
    assert events and min(events) > 1
    assert lengths == sorted(lengths) and lengths[-1] == TRACKER_PAIRS


def test_loop_tracker_reflects_the_step_of_the_iteration_that_installs_the_reflector(monkeypatch, tmp_path):
    """The tracker updates before the step, so the iteration that installs a reflector already mixes its reflection."""
    order, step = [], _affine_core_step(_UNSTABLE_GAINS)

    def marked_step(sigma_in, n_call, annealer):
        order.append("proposal")
        return step(sigma_in, n_call, annealer)

    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, marked_step, max_iter=15, epsilon=1e-3)
    config.stabilization.use_jacobian_stabilization = True
    update, reflect = JacobianTracker.update_recorded, JacobianTracker.reflect

    def update_spy(self, *args, **kwargs):
        changed = update(self, *args, **kwargs)
        order.append("install" if changed and self.q is not None else "update")
        return changed

    def reflect_spy(self, proposal, iterate):
        order.append("reflect")
        return reflect(self, proposal, iterate)

    monkeypatch.setattr(nonlocal_sde.JacobianTracker, "update_recorded", update_spy)
    monkeypatch.setattr(nonlocal_sde.JacobianTracker, "reflect", reflect_spy)
    run()
    first = order.index("install")
    assert order[first - 1] == "proposal" and order[first + 1] == "reflect"


@pytest.mark.parametrize("exact", [False, True], ids=["tracker_update_switch", "exact_check_switch"])
def test_loop_tracker_switch_caps_the_history_of_the_same_iteration(monkeypatch, tmp_path, exact):
    """A tracker-update or exact-check switch caps its own iteration's history at zero and the next one at one."""
    run, _, _ = _affine_loop(monkeypatch, tmp_path, _STABLE_GAINS, max_iter=6, epsilon=0.0)
    config.stabilization.use_exact_jacobian = exact
    config.self_consistency.mixing_strategy = "anderson"
    updates, caps, requests = [], [], iter([None, None, None, np.ones((4, 1)), None, None])
    if exact:
        monkeypatch.setattr(nonlocal_sde, "_update_jacobian_tracker", lambda *a: False)
        monkeypatch.setattr(JacobianTracker, "exact_check_request", lambda self: next(requests))
        monkeypatch.setattr(nonlocal_sde, "_run_exact_check", lambda *a: True)
    else:
        monkeypatch.setattr(nonlocal_sde, "_update_jacobian_tracker", lambda *a: updates.append(1) or len(updates) == 4)
    mix = mixing.apply_mixing_strategy
    monkeypatch.setattr(mixing, "apply_mixing_strategy", lambda *a, **k: caps.append(a[2]) or mix(*a, **k))
    run()
    assert caps[:3] == [None] * 3 and caps[3] == 0 and caps[4] == 1


def test_loop_runs_a_requested_exact_check_on_every_rank_before_the_step(monkeypatch, tmp_path):
    """A request of the tracker brings both ranks into one exact check, after the proposal and before rank 0 mixes."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(nonlocal_sde, "MPI", FAKE_MPI)
    monkeypatch.setattr(mixing, "MPI", FAKE_MPI)
    monkeypatch.setattr(sde_kernels, "MPI", FAKE_MPI)
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=3, epsilon=0.0)
    config.stabilization.use_jacobian_stabilization = True
    config.stabilization.use_exact_jacobian = True
    requests = iter([None, np.ones((8, 1)), None])
    monkeypatch.setattr(JacobianTracker, "exact_check_request", lambda self: next(requests))
    events, mix = [], mixing.apply_mixing_strategy

    def record(what):
        events.append((threading.current_thread().name, what))

    monkeypatch.setattr(nonlocal_sde, "_run_exact_check", lambda *a: record("check") or False)
    monkeypatch.setattr(mixing, "apply_mixing_strategy", lambda *a, **k: record("mix") or mix(*a, **k))
    run_parallel(2, lambda comm, rank: run(comm), hostnames=["n0", "n0"])
    names = sorted({name for name, _ in events})
    by_rank = [[what for name, what in events if name == thread] for thread in names]
    assert sorted(by_rank, key=len) == [["check"], ["mix", "check", "mix", "mix"]]


def test_loop_never_asks_for_an_exact_check_with_the_flag_off(monkeypatch, tmp_path):
    """Without use_exact_jacobian the loop never asks the tracker for an exact check."""
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=3, epsilon=0.0)
    config.stabilization.use_jacobian_stabilization = True
    asked = MagicMock(return_value=None)
    monkeypatch.setattr(JacobianTracker, "exact_check_request", asked)
    run()
    assert asked.call_count == 0


def test_run_exact_check_frees_the_operator_and_installs_rank_0s_pairs(monkeypatch):
    """The helper builds the operator, checks, frees it unless the check raises, and installs on rank 0 only."""
    pairs = (np.array([-0.7 + 0.0j]), np.array([1e-6]), np.ones((4, 1), dtype=np.complex128), 5, np.array([1.3]))
    operator, check, tracker = MagicMock(), MagicMock(return_value=pairs), MagicMock()
    tracker.install_exact_check.return_value = True
    monkeypatch.setattr(sigma_jacobian, "ExactJacobian", operator)
    monkeypatch.setattr(sigma_jacobian, "certify_subspace", check)
    args = ("start", "sigma", 1.5, "u", "v", None, "dmft", "irr", "fbz")
    assert nonlocal_sde._run_exact_check(tracker, *args, create_comm_mock()) is True
    assert operator.call_args.args[:2] == ("sigma", 1.5)
    assert check.call_args.args[:2] == (operator.return_value, "start")
    assert operator.return_value.free.call_count == 1
    tracker.install_exact_check.assert_called_once_with(*pairs[:3], pairs[4])
    assert nonlocal_sde._run_exact_check(tracker, *args, MagicMock(rank=1)) is False
    assert operator.return_value.free.call_count == 2 and tracker.install_exact_check.call_count == 1
    check.side_effect = RuntimeError("check")
    with pytest.raises(RuntimeError):
        nonlocal_sde._run_exact_check(tracker, *args, create_comm_mock())
    assert operator.return_value.free.call_count == 2


def test_loop_tracker_runs_on_rank0_only_on_two_node_ranks(monkeypatch, tmp_path):
    """On one node only rank 0 tracks, saves and returns sigma; rank 1 reads rank 0's mixed iterate from one buffer."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(nonlocal_sde, "MPI", FAKE_MPI)
    monkeypatch.setattr(mixing, "MPI", FAKE_MPI)
    monkeypatch.setattr(sde_kernels, "MPI", FAKE_MPI)
    step, inputs, buffers = _affine_core_step(_STABLE_GAINS), {"rank0": [], "rank1": []}, {"rank0": [], "rank1": []}

    def recording_step(sigma_in, n, annealer):
        inputs[threading.current_thread().name].append(sigma_in.mat.reshape(-1).copy())
        buffers[threading.current_thread().name].append(sigma_in.mat.__array_interface__["data"][0])
        return step(sigma_in, n, annealer)

    run, calls, _ = _setup_self_energy_loop(monkeypatch, tmp_path, recording_step, max_iter=4, epsilon=0.0)
    config.stabilization.use_jacobian_stabilization = True
    update, save_iteration = JacobianTracker.update_recorded, nonlocal_sde._save_sigma_iteration
    updates, estimates, saves = [], [], []

    def update_spy(self, *args, **kwargs):
        updates.append(threading.current_thread().name)
        changed = update(self, *args, **kwargs)
        estimates.append(self.estimated)
        return changed

    def save_spy(sigma, base_name, current_iter):
        if base_name == "sigma_dga_proposal":
            saves.append(threading.current_thread().name)
        return save_iteration(sigma, base_name, current_iter)

    monkeypatch.setattr(nonlocal_sde.JacobianTracker, "update_recorded", update_spy)
    monkeypatch.setattr(nonlocal_sde, "_save_sigma_iteration", save_spy)
    monkeypatch.setattr(nonlocal_sde, "_save_jacobian_spectrum", lambda tracker, converged, *rows: None)
    mix, mixed = mixing.apply_mixing_strategy, []

    def mix_spy(*args, **kwargs):
        out = mix(*args, **kwargs)
        mixed.append(out.mat.reshape(-1).copy())  # copied here: sharing the window drops rank 0's own array
        return out

    monkeypatch.setattr(mixing, "apply_mixing_strategy", mix_spy)
    _, results = run_parallel(2, lambda comm, rank: run(comm), hostnames=["n0", "n0"])
    assert len(calls) == 8 and updates == ["rank0"] * 4 and saves == ["rank0"] * 4
    assert any(estimates)
    assert results[0] is not None and results[1] is None
    assert len(mixed) == 4 and len(inputs["rank0"]) == len(inputs["rank1"]) == 4
    assert all(np.array_equal(a, b) for a, b in zip(inputs["rank0"], inputs["rank1"]))
    core = slice(8 - config.box.niv_core, 8 + config.box.niv_core)  # the mixing's rows: the core of the 16 frequencies
    assert all(np.array_equal(m, x[core]) for m, x in zip(mixed[:-1], inputs["rank1"][1:]))
    assert buffers["rank0"][1:] == buffers["rank1"][1:]


def test_loop_tracker_logs_at_convergence(monkeypatch, tmp_path):
    """At convergence the loop logs the tracker's flipped-direction count, effective damping and predicted rate."""
    run, calls, logger = _affine_loop(monkeypatch, tmp_path, _STABLE_GAINS, max_iter=30, epsilon=1e-3)
    run()
    assert len(calls) < 30
    assert any(
        "Jacobian tracker at convergence" in str(c.args[0]) and "flipped" in str(c.args[0])
        for c in logger.info.call_args_list
    )


def test_loop_runs_to_max_iter_and_warns_when_the_minimum_iteration_count_exceeds_it(monkeypatch, tmp_path):
    """A minimum above max_iter keeps a converged run going to the last iteration, which converges with a warning."""
    run, calls, logger = _affine_loop(monkeypatch, tmp_path, _STABLE_GAINS, max_iter=30, epsilon=1e-3)
    monkeypatch.setattr(nonlocal_sde.JacobianTracker, "minimum_iterations", lambda self, outside_band=False: 999)
    run()
    assert len(calls) == 30
    assert any("below the minimum 999" in str(c.args[0]) for c in logger.warning.call_args_list)
    assert any("reached at iteration 30." in str(c.args[0]) for c in logger.info.call_args_list)


def test_loop_converges_on_time_and_warns_when_only_a_mode_inside_its_band_asks_for_more(monkeypatch, tmp_path):
    """A minimum set by modes inside their undecidable band alone does not hold the convergence back, it warns."""
    run, calls, logger = _affine_loop(monkeypatch, tmp_path, _STABLE_GAINS, max_iter=30, epsilon=1e-3)
    monkeypatch.setattr(
        nonlocal_sde.JacobianTracker, "minimum_iterations", lambda self, outside_band=False: 0 if outside_band else 999
    )
    run()
    assert len(calls) < 26
    assert not any("continuing, so that a flat direction" in str(c.args[0]) for c in logger.info.call_args_list)
    assert any("below the minimum 999" in str(c.args[0]) for c in logger.warning.call_args_list)


def test_loop_does_not_declare_convergence_before_the_minimum_iteration_count(monkeypatch, tmp_path):
    """A run converging before the certified minimum logs why it continues and stops once the minimum has passed."""
    run, calls, logger = _affine_loop(monkeypatch, tmp_path, _STABLE_GAINS, max_iter=30, epsilon=1e-3)
    run()
    natural = len(calls)
    calls.clear()
    monkeypatch.setattr(JacobianTracker, "minimum_iterations", lambda self, outside_band=False: natural + 4)
    run()
    assert natural < 26 and len(calls) == natural + 4
    assert any("continuing, so that a flat direction" in str(c.args[0]) for c in logger.info.call_args_list)
    assert not any("below the minimum" in str(c.args[0]) for c in logger.warning.call_args_list)


@pytest.mark.parametrize(
    "strategy, applied",
    [("linear", "linearly mixed"), ("pulay", "Pulay mixing applied"), ("anderson", "Anderson acceleration applied")],
)
def test_loop_stabilizes_the_damped_step_of_every_strategy(monkeypatch, tmp_path, strategy, applied):
    """Every strategy hands exactly its damped steps and its linear fallbacks to the stabilized step."""
    run, calls, logger = _affine_loop(monkeypatch, tmp_path, _UNSTABLE_GAINS, max_iter=8, epsilon=1e-3)
    config.self_consistency.mixing_strategy = strategy
    config.self_consistency.mixing_history_length = 2
    monkeypatch.setattr(nonlocal_sde.JacobianTracker, "active", property(lambda self: True))
    spy = create_autospec(JacobianTracker.stabilize_step, wraps=JacobianTracker.stabilize_step)
    monkeypatch.setattr(nonlocal_sde.JacobianTracker, "stabilize_step", spy)
    run()
    fallbacks = sum("falling back to linear mixing" in str(c.args[0]) for c in logger.warning.call_args_list)
    damped = sum("linearly mixed" in str(c.args[0]) for c in logger.info.call_args_list) + fallbacks
    assert len(calls) > 3 and 0 < damped <= len(calls) and len(spy.call_args_list) == damped
    assert any(applied in str(c.args[0]) for c in logger.info.call_args_list)


@pytest.mark.parametrize(
    "strategy, warned",
    [("pulay", "Pulay least-squares problem ill-conditioned"), ("anderson", "Anderson least-squares problem")],
)
def test_loop_stabilizes_the_mixed_step_of_an_ill_conditioned_accelerated_fallback(
    monkeypatch, tmp_path, strategy, warned
):
    """An accelerated step of either scheme falling back to linear mixing still hands its result to the step."""
    run, calls, logger = _affine_loop(monkeypatch, tmp_path, _UNSTABLE_GAINS, max_iter=8, epsilon=1e-3)
    config.self_consistency.mixing_strategy = strategy
    config.self_consistency.mixing_history_length = 2
    monkeypatch.setattr(nonlocal_sde.JacobianTracker, "active", property(lambda self: True))
    # no direction of the secant columns survives the cutoff
    monkeypatch.setattr(mixing, "_least_squares_coefficients", lambda columns, rhs, *a: (None, 1.0))
    spy = create_autospec(JacobianTracker.stabilize_step, wraps=JacobianTracker.stabilize_step)
    monkeypatch.setattr(nonlocal_sde.JacobianTracker, "stabilize_step", spy)
    run()
    assert len(spy.call_args_list) == len(calls)
    assert any(warned in str(c.args[0]) for c in logger.warning.call_args_list)


def test_annealer_update_without_measured_gaps_is_inert():
    """update is a no-op (and the scaffold stays uninitialized) while no channel gap has been measured yet."""
    annealer = nonlocal_sde.LambdaAnnealer()
    assert annealer.update(converged=True) is False
    assert annealer.active is True and annealer.mass_present is False


def test_annealer_steady_state_and_ceiling_pin_change_nothing(stab_logger):
    """A healthy unconverged phase keeps the mass untouched and a ceiling-pinned mass reports no change."""
    steady = _seeded_annealer(mass=0.2, gaps={"dens": 0.01, "magn": 0.3})
    assert steady.update(converged=False) is False and steady._mass == 0.2
    pinned = _seeded_annealer(mass=nonlocal_sde.LambdaAnnealer._MAX_LAMBDA, gaps={"dens": -1e6, "magn": 0.0})
    pinned._capped = True
    assert pinned.update(converged=False) is False
    assert pinned._mass == nonlocal_sde.LambdaAnnealer._MAX_LAMBDA


def test_annealer_static_gap_uses_omega_zero_slice_in_both_niw_ranges():
    """The static gap is read from the w=0 slice (niw full-range, 0 half-range) despite deeper non-static ones."""
    o, nq = 2, 2
    healthy = np.diag([0.7, 1.0, 2.0, 3.0]).astype(np.complex128)
    poled = np.diag([-5.0, 1.0, 2.0, 3.0]).astype(np.complex128)
    comp_full = np.tile(np.linalg.inv(np.stack([poled, healthy, poled])), (nq, 1, 1, 1))
    chi_full = _chi_from_compound(comp_full, o)
    chi_full._full_niw_range = True
    assert np.allclose(nonlocal_sde.LambdaAnnealer._static_gap(chi_full, _single_rank_dist()), 0.7, atol=1e-5)
    comp_half = np.tile(np.linalg.inv(np.stack([healthy, poled])), (nq, 1, 1, 1))
    chi_half = _chi_from_compound(comp_half, o)
    assert np.allclose(nonlocal_sde.LambdaAnnealer._static_gap(chi_half, _single_rank_dist()), 0.7, atol=1e-5)


def test_annealer_static_gap_reduces_min_across_ranks():
    """The measured static gap is the MPI.MIN of the per-rank q-slice minima, identical on every rank."""

    def fn(comm, rank):
        eigs = np.array([0.5, 1.0, 2.0, 3.0]) if rank == 0 else np.array([-0.7, 1.0, 2.0, 3.0])
        comp = np.tile(np.linalg.inv(np.diag(eigs).astype(np.complex128)), (2, 2, 1, 1))
        chi = _chi_from_compound(comp, 2)
        return nonlocal_sde.LambdaAnnealer._static_gap(chi, SimpleNamespace(comm=comm))

    _, results = run_parallel(2, fn)
    assert np.allclose(results[0], -0.7, atol=1e-5)
    assert np.allclose(results[1], -0.7, atol=1e-5)


def _dc_kernel_inputs(o, nq, niw, niv_core, niv_full, beta=8.0, seed=23):
    """Builds (f_dc_loc on the full nu x nu' box, gchi0_q, u_loc) for the double-counting kernel tests."""
    config.sys.beta = beta
    config.box.niw_core, config.box.niv_core = niw, niv_core
    config.box.niv_shell, config.box.niv_full = niv_full - niv_core, niv_full
    rng = np.random.default_rng(seed)
    f_shape = (o, o, o, o, niw + 1, 2 * niv_full, 2 * niv_full)
    f_dc_loc = LocalFourPoint(
        (rng.standard_normal(f_shape) + 1j * rng.standard_normal(f_shape)).astype(np.complex64),
        SpinChannel.MAGN,
        1,
        2,
        False,
        True,
    )
    b_shape = (nq, o, o, o, o, niw + 1, 2 * niv_full)
    gchi0_q = FourPoint(
        (rng.standard_normal(b_shape) + 1j * rng.standard_normal(b_shape)).astype(np.complex64),
        SpinChannel.NONE,
        nq=(nq, 1, 1),
        num_wn_dimensions=1,
        num_vn_dimensions=1,
        full_niw_range=False,
        has_compressed_q_dimension=True,
    )
    u_mat = rng.standard_normal((o,) * 4).astype(np.complex64)
    u_mat = 0.5 * (u_mat + u_mat.transpose(2, 3, 0, 1))  # pair-swap symmetry of physical tensors
    u_loc = LocalInteraction(u_mat, SpinChannel.NONE)
    return f_dc_loc, gchi0_q, u_loc


@pytest.mark.parametrize("o", [1, 2])
def test_sigma_dc_kernel_matches_explicit_reference(o):
    """The dc kernel equals -2/b^2 [sum_{nu'} F_magn chi0] @ U^{cbad} in the sigma-contraction layout.

    Only the local interaction enters (the V^q-attached local-vertex piece is not contained in DMFT and is kept).
    The reference reads the summed nu' off the stored first fermionic index via the compound symmetry
    F_{1dfe}(nu, nu') = F_{efd1}(nu', nu) of the symmetrized local vertex.
    """
    nq, niw, niv_core, niv_full = 3, 2, 2, 5
    f_dc_loc, gchi0_q, u_loc = _dc_kernel_inputs(o, nq, niw, niv_core, niv_full)
    beta = config.sys.beta

    out = sde_kernels.calculate_sigma_dc_kernel(f_dc_loc, gchi0_q.copy(), u_loc)

    window = slice(niv_full - niv_core, niv_full + niv_core)
    t = np.einsum("efgiwvp,qefdcwv->qigdcwp", f_dc_loc.mat, gchi0_q.mat, optimize=True)[..., window]
    u_perm = u_loc.mat.transpose(2, 1, 0, 3)  # "abcd->cbad": the transversal attachment U_{acb2}
    m = np.einsum("qigdcwp,cdaj->qigajwp", t, u_perm, optimize=True)
    ref = -2.0 / beta**2 * m.transpose(0, 2, 1, 4, 3, 5, 6)  # "abcd->badc" into the contraction layout
    assert out.niv == niv_core
    assert np.allclose(out.mat, ref, atol=1e-4)


def test_sigma_dc_kernel_sums_the_stored_first_fermionic_index_over_the_full_box():
    """The kernel contracts the vertex's stored first index (the summed nu') over the whole asymptotic box."""
    nq, niw, niv_core, niv_full = 2, 1, 2, 5
    f_dc_loc, gchi0_q, u_loc = _dc_kernel_inputs(1, nq, niw, niv_core, niv_full)
    f_shell_zeroed = f_dc_loc.copy()
    f_shell_zeroed.mat[..., : niv_full - niv_core, :] = 0.0

    full = sde_kernels.calculate_sigma_dc_kernel(f_dc_loc, gchi0_q.copy(), u_loc)
    zeroed = sde_kernels.calculate_sigma_dc_kernel(f_shell_zeroed, gchi0_q.copy(), u_loc)

    assert not np.allclose(zeroed.mat, full.mat, atol=1e-6)


@pytest.mark.parametrize("o", [1, 2])
def test_bare_dc_kernel_is_the_dc_kernel_of_the_constant_transversal_vertex(o):
    """The bare dc kernel is the dc kernel of 1/2 (U_d + 3 U_m) = U - 2 U_{1432} held constant on the local box."""
    nq, niw, niv_core, niv_full = 3, 2, 2, 5
    _, gchi0_q, _ = _dc_kernel_inputs(o, nq, niw, niv_core, niv_full)
    beta = config.sys.beta
    u_mat = np.random.default_rng(8).standard_normal((o,) * 4)
    u_mat = 0.5 * (u_mat + u_mat.transpose(1, 0, 3, 2))
    u_mat = 0.5 * (u_mat + u_mat.transpose(2, 3, 0, 1))  # reality (2143) and pair exchange (3412) of physical tensors
    u_loc = LocalInteraction(u_mat, SpinChannel.NONE)
    f_dc = u_mat - 2.0 * u_mat.transpose(0, 3, 2, 1)
    box = (o,) * 4 + (niw + 1, 2 * niv_full, 2 * niv_core)
    f_dc_loc = LocalFourPoint(np.broadcast_to(f_dc[..., None, None, None], box).copy(), SpinChannel.MAGN, 1, 2, False)
    reference = sde_kernels.calculate_sigma_dc_kernel(f_dc_loc, gchi0_q.copy(), u_loc)

    out = sde_kernels.calculate_bare_dc_kernel(gchi0_q.sum_over_all_vn(beta).scale(1.0 / beta), u_loc)

    assert out.num_vn_dimensions == 0
    assert np.allclose(reference.mat, out.mat[..., None], atol=1e-5 * np.abs(reference.mat).max())


def _summed_bubble(mat: np.ndarray, channel: SpinChannel = SpinChannel.NONE) -> FourPoint:
    """A frequency-summed bubble (or a susceptibility of channel) [q, o1, o2, o3, o4, w] without a fermionic axis."""
    return FourPoint(mat.copy(), channel, (mat.shape[0], 1, 1), 1, 0, False, True, True)


def _rpa_sde_kernel(chi0_sum: np.ndarray, u_loc: LocalInteraction, chi_r: dict) -> np.ndarray:
    """The SDE kernel of the bare-vertex modes as calculate_sigma_proposal sums it at V = 0: the bare dc kernel of the
    bubble plus 1x the density and 3x the magnetic RPA kernel of the susceptibilities chi_r."""
    nq = chi0_sum.shape[0]
    v_nonloc = Interaction(np.zeros((nq,) + u_loc.mat.shape), SpinChannel.NONE, (nq, 1, 1), True)
    kernel = sde_kernels.calculate_bare_dc_kernel(_summed_bubble(chi0_sum), u_loc)
    for channel, weight in ((SpinChannel.DENS, 1.0), (SpinChannel.MAGN, 3.0)):
        chi = _summed_bubble(chi_r[channel], channel)
        kernel.add(sde_kernels.calculate_rpa_kernel_r_q(chi, v_nonloc, u_loc).scale(weight), copy=False)
    return kernel.mat


def test_rpa_kernels_of_one_band_sum_to_the_flex_interaction():
    """One band, all orders: the kernels sum to -2 U^2 (chi_d / 2 + 3 chi_m / 2 - chi0), FLEX's interaction (-2 being
    the kernel's factor against the global -1/2), so the dc kernel takes out the second order both channels carry."""
    config.sys.beta = 8.0
    u = 2.0
    rng = np.random.default_rng(5)
    chi0 = 0.05 + 0.3 * rng.random((6, 1, 1, 1, 1, 4)) + 0.02j * rng.standard_normal((6, 1, 1, 1, 1, 4))
    u_loc = LocalInteraction(np.full((1, 1, 1, 1), u), SpinChannel.NONE)
    v_nonloc = Interaction(np.zeros((6, 1, 1, 1, 1)), SpinChannel.NONE, (6, 1, 1), True)
    chi_r = {
        channel: sde_kernels.create_rpa_susceptibility(_summed_bubble(chi0), u_loc, v_nonloc, channel).mat
        for channel in (SpinChannel.DENS, SpinChannel.MAGN)
    }

    kernel = _rpa_sde_kernel(chi0, u_loc, chi_r)

    chi_m, chi_d = chi0 / (1 - u * chi0), chi0 / (1 + u * chi0)
    flex = -2 * u**2 * (0.5 * chi_d + 1.5 * chi_m - chi0)
    assert np.allclose(kernel, flex, atol=1e-5 * np.abs(flex).max())


@pytest.mark.parametrize("o, u, u_prime, j", [(2, 2.0, 1.3, 0.4), (3, 5.0, 3.5, 0.75)])
def test_rpa_kernels_count_the_bare_vertex_once_at_second_order(o, u, u_prime, j):
    """Kanamori orbitals at second order (chi_r -> chi0): the kernels sum to -2 U_d chi0 U = -U_d chi0 (U_d - U_m), the
    second order of the density-form local equation, i.e. the exact one (P. Worm's PhD thesis, Eq. (3.63)): the dc
    kernel cancels the second copy of the bare vertex, inter-orbital terms included."""
    config.sys.beta = 8.0
    u_mat = np.zeros((o,) * 4)
    for a in range(o):
        for b in range(o):
            u_mat[a, a, b, b] = u if a == b else u_prime  # equation layout: U' on aabb, J on abba and abab
            if a != b:
                u_mat[a, b, b, a] = u_mat[a, b, a, b] = j
    u_loc = LocalInteraction(u_mat, SpinChannel.NONE)
    rng = np.random.default_rng(7)
    chi0 = rng.standard_normal((4,) + (o,) * 4 + (3,)) + 1j * rng.standard_normal((4,) + (o,) * 4 + (3,))

    kernel = _rpa_sde_kernel(chi0, u_loc, {SpinChannel.DENS: chi0, SpinChannel.MAGN: chi0})

    u_d, u_m = (u_loc.as_channel(channel) for channel in (SpinChannel.DENS, SpinChannel.MAGN))
    assert np.allclose(0.5 * (u_d.mat - u_m.mat), u_mat)
    second_order = (u_d @ _summed_bubble(chi0) @ u_m).mat - (u_d @ _summed_bubble(chi0) @ u_d).mat
    expected = second_order.transpose(0, 2, 1, 4, 3, 5)  # the contraction layout "abcd->badc"
    assert np.allclose(kernel, expected, atol=1e-5 * np.abs(expected).max())


def _atom_self_energy_orders(eps: np.ndarray, mu: float, u_mat: np.ndarray, beta: float, niv: int) -> tuple:
    """First- and second-order coefficients of the exact self-energy Sigma(i nu_n), n = 0 .. niv - 1, of an atom with
    levels eps and the interaction lam U (H = 1/2 sum U_1234 c^dag_1s c^dag_3s' c_4s' c_2s, the equation layout), from
    exact diagonalization at lam = +-h, +-2h and the polynomial in lam through them."""
    no = len(eps)
    dim = 4**no
    ann = {}
    for mode, (a, s) in enumerate((a, s) for a in range(no) for s in range(2)):
        op = np.zeros((dim, dim))
        for state in range(dim):
            if state >> mode & 1:
                op[state ^ (1 << mode), state] = (-1) ** bin(state & ((1 << mode) - 1)).count("1")
        ann[a, s] = op
    h_0 = sum(
        (eps[a, b] - mu * (a == b)) * ann[a, s].T @ ann[b, s] for a in range(no) for b in range(no) for s in range(2)
    )
    h_int = sum(
        0.5 * u_mat[a, b, c, d] * ann[a, s].T @ ann[c, t].T @ ann[d, t] @ ann[b, s]
        for a, b, c, d in zip(*np.nonzero(u_mat))
        for s in range(2)
        for t in range(2)
    )
    nu = (2 * np.arange(niv) + 1) * np.pi / beta
    g0_inv = 1j * nu[:, None, None] * np.eye(no) - (eps - mu * np.eye(no))
    lams = 2e-3 * np.array([-2.0, -1.0, 1.0, 2.0])
    sigmas = []
    for lam in lams:
        energy, vec = np.linalg.eigh(h_0 + lam * h_int)
        weight = np.exp(-beta * (energy - energy.min()))
        c_up = np.array([vec.conj().T @ ann[a, 0] @ vec for a in range(no)])  # <p| c_a |q>
        lehmann = (weight[:, None] + weight[None, :]) / (1j * nu[:, None, None] + energy[:, None] - energy[None, :])
        g = np.einsum("apq,bpq,vpq->vab", c_up, c_up.conj(), lehmann) / weight.sum()
        sigmas.append(g0_inv - np.linalg.inv(g))
    coefficients = np.linalg.solve(np.vander(lams, 5, increasing=True)[:, 1:], np.reshape(sigmas, (4, -1)))
    return coefficients[0].reshape(niv, no, no), coefficients[1].reshape(niv, no, no)


def test_hartree_fock_is_the_exact_first_order_self_energy_of_a_two_orbital_atom():
    """Exact diagonalization of a two-orbital atom confirms the Hartree-Fock term as the first-order self-energy."""
    beta, mu = 2.0, 0.25
    eps = np.array([[0.3, 0.4 + 0.25j], [0.4 - 0.25j, -0.2]])
    u_mat = general_su2_u(2, 2.0, 1.3, 0.35, 0.25)
    first, _ = _atom_self_energy_orders(eps, mu, u_mat, beta, 3)
    energy, phi = np.linalg.eigh(eps - mu * np.eye(2))
    occ = (phi / (np.exp(beta * energy) + 1.0)) @ phi.conj().T
    config.sys.n_bands, config.lattice.nk = 2, (1, 1, 1)
    v_nonloc = Interaction(np.zeros((1, 2, 2, 2, 2)), SpinChannel.NONE, (1, 1, 1), has_compressed_q_dimension=True)

    sigma_hf, sigma_hf_transposed = (
        sum(get_hartree_fock(LocalInteraction(u_mat), v_nonloc, n, n[None, None, None]))[0, ..., 0]
        for n in (occ, occ.T)
    )

    assert np.allclose(first, sigma_hf, atol=1e-7)
    assert not np.allclose(first, sigma_hf_transposed, atol=1e-3)


def test_rpa_kernels_give_the_exact_second_order_self_energy_of_a_two_orbital_atom(monkeypatch):
    """At chi_r = chi0 the bare-vertex kernels give the exact second-order self-energy of a two-orbital atom."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    beta, mu, nw = 2.0, 0.25, 1500
    config.sys.beta = beta
    eps = np.array([[0.3, 0.4], [0.4, -0.2]])
    u_mat = general_su2_u(2, 2.0, 1.3, 0.35, 0.25)
    _, second = _atom_self_energy_orders(eps, mu, u_mat, beta, 4)
    energy, phi = np.linalg.eigh(eps - mu * np.eye(2))
    fermi = 1.0 / (np.exp(beta * energy) + 1.0)
    # T sum_nu 1 / ((i nu - e_m)(i nu - i w - e_n)), its m = n, w = 0 term -beta f (1 - f); real levels: K(-w) = K(w)^*
    denominator = energy[:, None, None] - energy[None, :, None] - 2j * np.pi * np.arange(nw + 1) / beta
    pair = (fermi[:, None, None] - fermi[None, :, None]) / np.where(denominator == 0, 1.0, denominator)
    pair[[0, 1], [0, 1], 0] = -beta * fermi * (1 - fermi)
    chi0 = -np.einsum("am,dm,cn,bn,mnw->abcdw", phi, phi, phi, phi, pair)[None]

    kernel = _rpa_sde_kernel(chi0, LocalInteraction(u_mat), {SpinChannel.DENS: chi0, SpinChannel.MAGN: chi0})[0]

    kernel = np.concatenate((np.conj(kernel[..., :0:-1]), kernel), axis=-1)
    nu_minus_w = (2 * (np.arange(4)[:, None] - np.arange(-nw, nw + 1)[None, :]) + 1) * np.pi / beta
    g = np.linalg.inv(1j * nu_minus_w[..., None, None] * np.eye(2) - (eps - mu * np.eye(2)))
    sigma = -0.5 / beta * np.einsum("aijbw,nwab->nij", kernel, g)
    assert np.allclose(sigma - sigma[0], second - second[0], atol=1e-6)


def test_create_auxiliary_chi_r_q_sum_matches_full_inversion_reference():
    """The chunked auxiliary-susceptibility sum equals the full compound inversion summed over the last frequency."""
    rng = np.random.default_rng(31)
    gamma, gchi0_q_inv, u_loc, _ = _bse_assembly_inputs(rng)
    ref = sde_kernels.create_auxiliary_chi_r_q(gamma, gchi0_q_inv, u_loc).sum_over_vn(config.sys.beta)
    out = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, gchi0_q_inv, u_loc)
    assert np.allclose(out.mat, ref.mat, atol=1e-5)
    assert out.channel == gamma.channel and not out.full_niw_range and out.num_vn_dimensions == 1


@pytest.mark.parametrize("o", [1, 2, 3])
@pytest.mark.parametrize("channel", [SpinChannel.DENS, SpinChannel.MAGN])
def test_create_auxiliary_chi_r_q_sum_is_the_assembled_per_slice_solve_bit_for_bit(o, channel):
    """The sum equals the assembled BSE matrix summed slice by slice with v2, bit for bit, for full and half gamma."""
    gamma, gchi0_q_inv, u_loc, _ = _bse_assembly_inputs(np.random.default_rng(32), o=o, channel=channel)
    u_r = u_loc.as_channel(channel)
    ref = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma, gchi0_q_inv, u_r).invert_and_sum_over_last_vn_v2(
        config.sys.beta
    )
    out = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, gchi0_q_inv, u_loc)
    half = sde_kernels.create_auxiliary_chi_r_q_sum(gamma.copy().to_half_niw_range(), gchi0_q_inv, u_loc, 1)
    assert out.channel == channel and not out.full_niw_range and out.num_vn_dimensions == 1
    assert np.array_equal(out.mat, ref.mat) and np.array_equal(half.mat, ref.mat)


@pytest.mark.parametrize("o", [1, 2])
def test_create_auxiliary_chi_r_q_sum_without_the_u_shift_sums_the_gamma_ladder(o):
    """With subtract_u=False the sum is that of the assembled chi0^-1 + Gamma/beta^2, the ladder of Gamma alone."""
    gamma, gchi0_q_inv, u_loc, _ = _bse_assembly_inputs(np.random.default_rng(32), o=o)
    zero = u_loc.as_channel(gamma.channel).scale(0.0)
    ref = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma, gchi0_q_inv, zero).invert_and_sum_over_last_vn_v2(
        config.sys.beta
    )
    out = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, gchi0_q_inv, u_loc, subtract_u=False)
    shifted = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, gchi0_q_inv, u_loc)
    assert np.array_equal(out.mat, ref.mat) and not np.allclose(out.mat, shifted.mat)


def test_create_auxiliary_chi_r_q_sum_eliminates_the_pairs_without_vertex_of_a_two_atom_cell(monkeypatch):
    """For two atoms built atom by atom the free pairs are logged and eliminated; the sum matches the full inversion."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    gamma, gchi0_q_inv, u_loc, _ = _bse_assembly_inputs(np.random.default_rng(33), o=4, nqi=2, nw=2, niv=2)
    atom = np.array([0, 0, 1, 1])
    same = atom[:, None, None, None] == atom[None, :, None, None]
    per_atom = same & (same.transpose(0, 2, 1, 3)) & (same.transpose(0, 2, 3, 1))
    gamma.mat[~per_atom] = 0.0
    u_loc.mat[~per_atom] = 0.0
    out = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, gchi0_q_inv, u_loc)
    ref = sde_kernels.create_auxiliary_chi_r_q(gamma, gchi0_q_inv, u_loc).sum_over_vn(config.sys.beta)
    u_r = u_loc.as_channel(gamma.channel)
    assembled = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma, gchi0_q_inv, u_r)
    inactive = gamma.orbital_pairs_without_vertex(u_r)
    assert "8 of 16 orbital pairs" in config.logger.info.call_args.args[0]
    assert np.allclose(out.mat, ref.mat, atol=1e-5)
    assert np.array_equal(assembled.invert_and_sum_over_last_vn_v2(config.sys.beta, inactive).mat, out.mat)


def test_create_auxiliary_chi_r_q_sum_with_rhs_solves_the_bethe_salpeter_system(monkeypatch):
    """With a list of rhs every slice solves the Bethe-Salpeter system for each, chi* applied to that rhs."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    rng = np.random.default_rng(34)
    gamma, gchi0_q_inv, u_loc, _ = _bse_assembly_inputs(rng, o=2, nqi=3, nw=2, niv=2)
    shape = gchi0_q_inv.current_shape
    mats = [rng.standard_normal(shape) + 1j * rng.standard_normal(shape) for _ in range(2)]
    rhs = [FourPoint(mat, SpinChannel.NONE, gchi0_q_inv.nq, 1, 1, False, True, True) for mat in mats]
    chi_star = sde_kernels.create_auxiliary_chi_r_q(gamma, gchi0_q_inv, u_loc).to_half_niw_range().mat
    out = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, gchi0_q_inv, u_loc, rhs=rhs)
    assert len(out) == 2
    for solved, b in zip(out, rhs):
        assert np.allclose(solved.mat, np.einsum("qijabwvp,qbaklwp->qijklwv", chi_star, b.mat), atol=1e-10)


def test_create_auxiliary_chi_r_q_sum_takes_the_given_pairs_without_vertex_instead_of_scanning(monkeypatch):
    """Pairs without vertex handed in skip the vertex scan and its log line and give the scanning call's bits."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    gamma, gchi0_q_inv, u_loc, _ = _bse_assembly_inputs(np.random.default_rng(33), o=4, nqi=2, nw=2, niv=2)
    atom = np.array([0, 0, 1, 1])
    same = atom[:, None, None, None] == atom[None, :, None, None]
    per_atom = same & (same.transpose(0, 2, 1, 3)) & (same.transpose(0, 2, 3, 1))
    gamma.mat[~per_atom] = 0.0
    u_loc.mat[~per_atom] = 0.0
    scanned = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, gchi0_q_inv, u_loc)
    inactive = gamma.copy().to_half_niw_range().orbital_pairs_without_vertex(u_loc.as_channel(gamma.channel))
    config.logger.reset_mock()
    scan = create_autospec(
        LocalFourPoint.orbital_pairs_without_vertex, wraps=LocalFourPoint.orbital_pairs_without_vertex
    )
    monkeypatch.setattr(LocalFourPoint, "orbital_pairs_without_vertex", scan)
    given = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, gchi0_q_inv, u_loc, inactive=inactive)
    assert inactive.size == 8 and scan.call_count == 0 and not config.logger.info.called
    assert np.array_equal(given.mat, scanned.mat)


def test_share_slices_on_node_gate():
    """A node shares from a 3 % cut of its busiest rank's slices on; even counts, one rank or no momenta never share."""
    share = sde_kernels._share_slices_on_node
    assert share(np.array([2, 1, 2, 1]), 41) and share(np.array([52, 48]), 1) and not share(np.array([51, 49]), 1)
    assert not share(np.array([25] * 112), 41) and not share(np.array([3]), 41) and not share(np.array([0, 0]), 41)


_LAYER_SWAP = np.array([2, 3, 0, 1])


def _layer_swapped_cell(n_q: int, nw: int = 3, niv: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gamma, inverse-bubble rows and U of two atoms whose slices obey the layer swap but are not complex-symmetric."""
    rng, p, i = np.random.default_rng(87), _LAYER_SWAP, np.arange(4)
    c = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
    atom = i[:, None, None, None] // 2
    per_atom = (atom == i[:, None, None] // 2) & (atom == i[:, None] // 2) & (atom == i // 2)
    gamma = c(4, 4, 4, 4, nw, 2 * niv, 2 * niv)
    gamma = gamma + gamma.transpose(3, 2, 1, 0, 4, 6, 5)
    gamma = (gamma + gamma[np.ix_(p, p, p, p)]) * per_atom[..., None, None, None]
    chi0_inv = c(n_q, 4, 4, 4, 4, nw, 2 * niv)
    chi0_inv = chi0_inv + chi0_inv[np.ix_(np.arange(n_q), p, p, p, p)].transpose(0, 4, 3, 2, 1, 5, 6)
    chi0_inv[:, i[:, None], i, i, i[:, None]] += 30.0
    return gamma, chi0_inv, 0.7 * per_atom


def _node_test_setup(monkeypatch) -> list[str]:
    """Patches the fake MPI, a logger and the permuted-slice size in, sets beta; returns the hosts of node windows."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    monkeypatch.setattr(four_point, "_PERMUTED_ROWS_PER_PAIR", 0)
    config.sys.beta = np.float64(12.5)
    hosts, allocate = [], mpi_utils.allocate_node_shared_array
    monkeypatch.setattr(
        mpi_utils,
        "allocate_node_shared_array",
        lambda *a, **k: hosts.append(FAKE_MPI.Get_processor_name()) or allocate(*a, **k),
    )
    return hosts


def _node_and_rank_sums(counts: list[int], hostnames: list[str], extra=lambda inv: {}) -> list[tuple]:
    """Every rank's results on its rows of the layer-swapped cell, solved with its node communicator and alone."""
    gamma, chi0_inv, u = _layer_swapped_cell(sum(counts))
    bounds = np.cumsum([0, *counts])

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)

        def solve(node):
            """The rank's solve from its own copies of the inputs, the inverse bubble in Fortran order."""
            rows = np.asfortranarray(chi0_inv[bounds[rank] : bounds[rank + 1]])
            inv = FourPoint(rows, SpinChannel.NONE, (int(bounds[-1]), 1, 1), 1, 1, False, True, True)
            gamma_r = LocalFourPoint(gamma.copy(), SpinChannel.DENS, 1, 2, False, True)
            u_loc = LocalInteraction(u.copy(), SpinChannel.NONE)
            return sde_kernels.create_auxiliary_chi_r_q_sum(
                gamma_r, inv, u_loc, involution=_LAYER_SWAP, node_comm=node, **extra(inv)
            )

        return solve(node_comm), solve(None)

    return run_parallel(len(counts), fn, hostnames=hostnames)[1]


def _shared_slice_lines() -> set[str]:
    """The distinct log lines of slices shared on a node."""
    return {c.args[0] for c in config.logger.info.call_args_list if "shared by" in c.args[0]}


def _slices_per_rank(monkeypatch) -> dict[str, list[int]]:
    """Records, per fake rank, the slice count of every summed solve over runs, i.e. the rank's part of its node."""
    parts, solve = {}, FourPoint.invert_with_local_kernel_and_sum_over_last_vn

    def spy(self, *args, runs=None, **kwargs):
        """The summed solve, recording the slices of its runs first."""
        if runs is not None:
            parts.setdefault(threading.current_thread().name, []).append(sum(stop - start for _, start, stop in runs))
        return solve(self, *args, runs=runs, **kwargs)

    monkeypatch.setattr(FourPoint, "invert_with_local_kernel_and_sum_over_last_vn", spy)
    return parts


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_node_shared_sum_matches_per_rank_sum(monkeypatch, dtype):
    """Four ranks of a node solve 4, 5, 4, 5 of its 18 slices and get the bits and layout of their per-rank sums."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", dtype)
    monkeypatch.setattr(sde_kernels, "NODE_SHARED_SLICE_GAIN", -1.0)
    hosts, permuted, refined = _node_test_setup(monkeypatch), [], four_point._refined_solve
    monkeypatch.setattr(four_point, "_refined_solve", lambda *a: permuted.append(1) or refined(*a))
    parts = _slices_per_rank(monkeypatch)
    results = _node_and_rank_sums([2, 1, 2, 1], ["n0"] * 4)
    assert hosts == ["n0"] * 8 and len(permuted) == (36 if dtype == np.complex64 else 0)
    assert all(np.array_equal(s.mat, a.mat) and s.mat.strides == a.mat.strides for s, a in results)
    line = "Bethe-Salpeter slices (dens) shared by the 4 ranks of each node: at most 5 instead of 6 per rank."
    assert _shared_slice_lines() == {line}
    assert parts == {f"rank{r}": [n] for r, n in enumerate([4, 5, 4, 5])}


def test_node_shared_sum_with_a_rank_without_momenta(monkeypatch):
    """A rank without momenta solves 3 of its node's 9 slices like the others; it gets an empty sum, they their bits."""
    hosts = _node_test_setup(monkeypatch)
    parts = _slices_per_rank(monkeypatch)
    results = _node_and_rank_sums([0, 2, 1], ["n0"] * 3)
    assert hosts == ["n0"] * 6 and results[0][0].mat.shape[0] == 0
    assert all(np.array_equal(s.mat, a.mat) and s.mat.strides == a.mat.strides for s, a in results)
    line = "Bethe-Salpeter slices (dens) shared by the 3 ranks of each node: at most 3 instead of 6 per rank."
    assert _shared_slice_lines() == {line}
    assert parts == {f"rank{r}": [3] for r in range(3)}


def test_node_shared_sum_decides_per_node(monkeypatch):
    """Each node decides alone: the uneven node shares through its windows, the even one solves rank by rank."""
    hosts = _node_test_setup(monkeypatch)
    results = _node_and_rank_sums([2, 1, 1, 1], ["n0", "n0", "n1", "n1"])
    assert hosts == ["n0"] * 4
    assert all(np.array_equal(s.mat, a.mat) and s.mat.strides == a.mat.strides for s, a in results)
    line = "Bethe-Salpeter slices (dens) shared by the 2 ranks of each node: at most 5 instead of 6 per rank."
    assert _shared_slice_lines() == {line}


@pytest.mark.parametrize("given", ["rhs", "slice_rhs"])
def test_node_shared_sum_ignores_right_hand_sides(monkeypatch, given):
    """With right-hand sides, as the exact Jacobian passes them, every rank solves its own slices without a window."""
    monkeypatch.setattr(sde_kernels, "NODE_SHARED_SLICE_GAIN", -1.0)
    hosts = _node_test_setup(monkeypatch)
    extra = {"rhs": lambda inv: {"rhs": [inv.copy()]}, "slice_rhs": lambda inv: {"slice_rhs": lambda i, w, t: []}}
    results = _node_and_rank_sums([2, 1, 2, 1], ["n0"] * 4, extra[given])
    assert hosts == [] and not _shared_slice_lines()
    assert all(np.array_equal(s[0].mat, a[0].mat) for s, a in results)


@pytest.mark.parametrize("o, niv, nw", [(3, 60, 1), (6, 20, 2)])
def test_chiq_aux_transient_bounds_the_traced_peak_of_the_build(o, niv, nw):
    """The modeled transient covers the traced peak above the summed output, the next w's scan at six bands included."""
    config.sys.beta, vn, n = 9.0, 2 * niv, o * o * 2 * niv
    rng = np.random.default_rng(5)
    gamma = LocalFourPoint(rng.standard_normal((o,) * 4 + (nw, vn, vn)) + 0j, SpinChannel.DENS, 1, 2, False, True)
    chi0_inv = rng.standard_normal((1,) + (o,) * 4 + (nw, vn)) + 30.0
    gchi0_q_inv = FourPoint(chi0_inv, SpinChannel.NONE, (1, 1, 1), 1, 1, False, True, True)
    u_loc = LocalInteraction(np.ones((o,) * 4), SpinChannel.NONE)
    sde_kernels.create_auxiliary_chi_r_q_sum(gamma, gchi0_q_inv, u_loc)
    tracemalloc.start()
    out = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, gchi0_q_inv, u_loc)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    modeled = memory_estimator._chiq_aux_transient(n, o)
    assert 2 * n**2 * memory_estimator.DTYPE_BYTES < peak - out.mat.nbytes <= modeled


def _kernel_step_inputs(o: int, q: int, nw: int, vn: int) -> tuple:
    """Local vertex, inverse bubble (inverted in place, as the proposal does), bubble sums, U, V(q) and a kernel."""
    rng = np.random.default_rng(4)
    c = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
    meta = (SpinChannel.NONE, (q, 1, 1), 1)
    gamma = LocalFourPoint(0.3 * c(o, o, o, o, nw, vn, vn), SpinChannel.DENS, 1, 2, False, True)
    bubble = c(q, o, o, o, o, nw, vn) + 30.0 * np.eye(o * o).reshape(1, o, o, o, o, 1, 1)
    inv = FourPoint(bubble, *meta, 1, False, True, True).invert(copy=False)
    sums = [FourPoint(c(q, o, o, o, o, nw), *meta, 0, False, True, True) for _ in range(2)]
    v_nonloc = Interaction(0.1 * c(q, o, o, o, o).real, SpinChannel.NONE, (q, 1, 1), True)
    kernel = FourPoint(c(q, o, o, o, o, nw, vn), *meta, 1, False, True, True)
    return gamma, inv, sums, LocalInteraction(c(o, o, o, o).real), v_nonloc, kernel


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_kernel_step_in_momentum_groups_adds_the_bits_of_the_whole_rank_chain(monkeypatch, dtype):
    """The grouped in-place kernel step adds exactly the weighted kernel of the ungrouped products to K."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", dtype)
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    config.sys.beta, config.box.niv_core = 9.0, 4
    gamma, inv, sums, u_loc, v_nonloc, kernel = _kernel_step_inputs(2, 7, 3, 8)
    ladder = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, inv, u_loc, subtract_u=False)
    vrg, x_g = (inv @ ladder).scale(9.0), ladder.sum_over_all_vn(9.0)
    chi = sde_kernels.create_shell_corrected_chi_from_gamma_ladder(x_g, *sums, u_loc, v_nonloc)
    middle = sde_kernels.create_kernel_middle(x_g, *sums, u_loc, v_nonloc, chi, chi)
    expected = kernel.mat + sde_kernels.calculate_pole_free_kernel_r_q(vrg, middle, v_nonloc, u_loc).scale(3.0).mat
    dist = mpi_utils.MpiDistributor(ntasks=7, comm=create_comm_mock())

    out = nonlocal_sde.calculate_sigma_kernel_r_q(gamma, inv, *sums, u_loc, v_nonloc, dist, kernel=kernel, weight=3.0)

    assert out is kernel and kernel.mat.dtype == dtype
    assert np.array_equal(kernel.mat, expected)


def _drop_inter_orbital_pairs(gamma: LocalFourPoint, u_loc: LocalInteraction) -> None:
    """Zeroes, in place, every vertex entry with an inter-orbital pair and U off the orbital diagonal, so those pairs
    carry neither, as the inter-atom pairs of a cell built atom by atom."""
    eye = np.eye(gamma.n_bands)
    gamma.mat *= np.einsum("ab,cd->abcd", eye, eye)[..., None, None, None]
    u_loc.mat *= np.einsum("ab,bc,cd->abcd", eye, eye, eye)


@pytest.mark.parametrize("blocks", [False, True])
def test_kernel_step_with_a_boson_mass_adds_the_auxiliary_kernel_of_the_annealed_chi(monkeypatch, blocks):
    """With an annealer that shifts chi in place, the step adds the auxiliary kernel of the annealed chi (complex128),
    also when the inter-orbital pairs carry no vertex or interaction and the Bethe-Salpeter solves drop them."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    config.sys.beta, config.box.niv_core = 9.0, 4
    gamma, inv, sums, u_loc, v_nonloc, kernel = _kernel_step_inputs(2, 7, 3, 8)
    if blocks:
        _drop_inter_orbital_pairs(gamma, u_loc)
    assert gamma.orbital_pairs_without_vertex(u_loc.as_channel(SpinChannel.DENS)).tolist() == ([1, 2] if blocks else [])
    one = LocalInteraction(np.einsum("ad,bc->abcd", np.eye(2), np.eye(2)))
    shift = lambda chi: (chi.invert() + one.scale(0.3, copy=True)).invert()
    annealer = SimpleNamespace(apply=lambda chi, dist: setattr(chi, "mat", shift(chi).mat) or chi)
    aux = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, inv, u_loc)
    chi = sde_kernels.create_generalized_chi_q_with_shell_correction(aux.sum_over_all_vn(9.0), *sums, u_loc, v_nonloc)
    ref = sde_kernels.calculate_kernel_r_q((inv @ aux).scale(9.0), shift(chi), v_nonloc, u_loc).mat
    expected = kernel.mat + ref
    dist = mpi_utils.MpiDistributor(ntasks=7, comm=create_comm_mock())

    nonlocal_sde.calculate_sigma_kernel_r_q(gamma, inv, *sums, u_loc, v_nonloc, dist, annealer=annealer, kernel=kernel)

    assert np.allclose(kernel.mat, expected, rtol=0.0, atol=1e-10 * np.abs(ref).max())


def test_eliashberg_pass_saves_the_gamma_ladder_vertex_and_its_middle_and_keeps_the_kernel(monkeypatch, tmp_path):
    """
    With save_eliashberg the step writes the Gamma-ladder three-leg vertex on the pp box and its middle, the kernel
    unchanged.
    """
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    config.sys.beta, config.box.niv_core, config.box.niw_core = 9.0, 4, 2
    config.output.eliashberg_path = str(tmp_path)
    files = {}
    monkeypatch.setattr(np, "save", lambda path, arr, **k: files.__setitem__(os.path.basename(path), np.array(arr)))
    gamma, inv, sums, u_loc, v_nonloc, kernel = _kernel_step_inputs(2, 7, 3, 8)
    dist = mpi_utils.MpiDistributor(ntasks=7, comm=create_comm_mock())
    plain, saved = kernel.copy(), kernel.copy()

    nonlocal_sde.calculate_sigma_kernel_r_q(gamma, inv, *sums, u_loc, v_nonloc, dist, kernel=plain)
    nonlocal_sde.calculate_sigma_kernel_r_q(
        gamma, inv, *sums, u_loc, v_nonloc, dist, save_eliashberg=True, kernel=saved
    )

    ladder = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, inv, u_loc, subtract_u=False)
    x_g = ladder.sum_over_all_vn(9.0)
    chi = sde_kernels.create_shell_corrected_chi_from_gamma_ladder(x_g, *sums, u_loc, v_nonloc)
    middle = sde_kernels.create_ladder_vertex_middle(x_g, *sums, u_loc, v_nonloc, chi, chi)
    assert np.array_equal(saved.mat, plain.mat)
    niv_pp = min(config.box.niw_core // 2, config.box.niv_core // 2)
    assert files["vrg_q_dens_rank_0.npy"].shape[-1] == 2 * niv_pp
    assert np.array_equal(files["vrg_q_dens_rank_0.npy"], sde_kernels.create_vrg_r_q(ladder, inv).cut_niv(niv_pp).mat)
    assert np.array_equal(files["vrg_middle_q_dens_rank_0.npy"], middle.mat)


def test_kernel_step_holds_one_block_and_one_momentum_group_beside_its_inputs(monkeypatch):
    """Beyond the accumulator and the inverse bubble the kernel step holds the aux-sum or vertex block and one group."""
    nop = lambda *a, **k: None
    monkeypatch.setattr(config, "logger", SimpleNamespace(info=nop, warning=nop, log_memory_usage=nop), raising=False)
    config.sys.beta, config.box.niv_core = 9.0, 10
    o, q = 4, 16
    gamma, inv, sums, u_loc, v_nonloc, kernel = _kernel_step_inputs(o, q, 8, 20)
    dist = mpi_utils.MpiDistributor(ntasks=q, comm=create_comm_mock())
    core = inv.mat.nbytes
    group = core * memory_estimator.kernel_momentum_group(q) // q
    modeled = core + max(
        memory_estimator._chiq_aux_transient(o * o * 20, o), memory_estimator.KERNEL_GROUP_TRANSIENT * group
    )

    _, peak = traced_peak(
        lambda: nonlocal_sde.calculate_sigma_kernel_r_q(gamma, inv, *sums, u_loc, v_nonloc, dist, kernel=kernel)
    )

    assert core < peak <= modeled


def test_proposal_attaches_the_double_counting_interaction_once_the_full_box_bubble_is_freed(monkeypatch, tmp_path):
    """The double-counting interaction is attached once the full-box bubble is consumed block by block."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    config.output.output_path = str(tmp_path)
    config.sys.beta = 10.0
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: np.zeros((1, 1, 1, 1, 1)))
    events = []
    monkeypatch.setattr(sde_kernels, "build_giwk_full", lambda *a, **k: (MagicMock(), None, None))
    monkeypatch.setattr(nonlocal_sde.mpi_utils, "count_nodes", lambda *a: 1)
    monkeypatch.setattr(
        nonlocal_sde.BubbleGenerator,
        "create_generalized_chi0_q_fft",
        lambda *a, **k: k["release"]() or events.append("giwk cut") or ["blocks"],
    )
    monkeypatch.setattr(sde_kernels, "cut_and_reshare_giwk", lambda giwk, win, node_comm, niv: (giwk, None))
    monkeypatch.setattr(sde_kernels, "load_node_shared_local_vertex", lambda *a, **k: (MagicMock(), None))
    monkeypatch.setattr(
        sde_kernels,
        "bubble_box_parts",
        lambda blocks, f_dc, with_core, outer: events.append("bubble consumed")
        or (MagicMock(), MagicMock(), MagicMock()),
    )
    monkeypatch.setattr(sde_kernels, "attach_dc_interaction", lambda t, u: events.append("attached") or MagicMock())
    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_kernel_r_q", lambda *a, kernel=None, **k: kernel)
    monkeypatch.setattr(sde_kernels, "build_rspace_giwk_window", MagicMock(side_effect=RuntimeError("the SDE")))

    with pytest.raises(RuntimeError, match="the SDE"):
        nonlocal_sde.calculate_sigma_proposal(
            MagicMock(), *[MagicMock() for _ in range(8)], create_comm_mock(), 2, memory_estimator.ChunkBudgets(1, 1)
        )

    assert events == ["giwk cut", "bubble consumed", "attached"]


@pytest.mark.parametrize("sde_node", [True, False])
def test_proposal_hands_the_node_to_the_contraction_only_where_its_ranks_share_the_column_work(
    monkeypatch, tmp_path, sde_node
):
    """The self-energy contraction gets the node communicator where the budgets share its column work, else none."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    config.output.output_path = str(tmp_path)
    config.sys.beta = 10.0
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: np.zeros((1, 1, 1, 1, 1)))
    node, handed = MagicMock(), []
    monkeypatch.setattr(sde_kernels, "build_giwk_full", lambda *a, **k: (MagicMock(), None, node))
    monkeypatch.setattr(nonlocal_sde.mpi_utils, "count_nodes", lambda *a: 1)
    monkeypatch.setattr(
        nonlocal_sde.BubbleGenerator, "create_generalized_chi0_q_fft", lambda *a, **k: k["release"]() or ["blocks"]
    )
    monkeypatch.setattr(sde_kernels, "cut_and_reshare_giwk", lambda giwk, win, node_comm, niv: (giwk, None))
    monkeypatch.setattr(sde_kernels, "load_node_shared_local_vertex", lambda *a, **k: (MagicMock(), None))
    monkeypatch.setattr(sde_kernels, "bubble_box_parts", lambda *a: (MagicMock(), MagicMock(), MagicMock()))
    monkeypatch.setattr(sde_kernels, "attach_dc_interaction", lambda t, u: MagicMock())
    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_kernel_r_q", lambda *a, kernel=None, **k: kernel)
    monkeypatch.setattr(nonlocal_sde, "_has_point_group_covariance", lambda *a: True)
    monkeypatch.setattr(sde_kernels, "build_rspace_giwk_window", lambda *a: (MagicMock(), None))

    def contraction(*a):
        handed.append(a[-1])
        raise RuntimeError("the SDE")

    monkeypatch.setattr(sde_kernels, "run_column_sde", contraction)
    budgets = memory_estimator.ChunkBudgets(1, 1, sde_node=sde_node)
    with pytest.raises(RuntimeError, match="the SDE"):
        nonlocal_sde.calculate_sigma_proposal(
            MagicMock(), *[MagicMock() for _ in range(8)], create_comm_mock(), 2, chunk_budgets=budgets
        )

    assert handed == [node if sde_node else None]


@pytest.mark.parametrize("with_dc, with_core", [(True, True), (False, True), (False, False)])
def test_bubble_box_parts_from_bosonic_blocks_hold_the_bits_of_the_whole_bubble(with_dc, with_core):
    """Box sum, dc contraction and core cut taken block by block equal the whole bubble's and consume the blocks."""
    config.sys.beta, config.box.niv_core = 2.5, 2
    rng = np.random.default_rng(11)
    nq, o, nw, niv_full = 3, 2, 3, 4
    b_shape, f_shape = (nq, o, o, o, o, nw, 2 * niv_full), (o, o, o, o, nw, 2 * niv_full, 2 * 2)
    b_mat = (rng.standard_normal(b_shape) + 1j * rng.standard_normal(b_shape)).astype(np.complex64)
    f_mat = (rng.standard_normal(f_shape) + 1j * rng.standard_normal(f_shape)).astype(np.complex64)
    f_mat[1, 0, 0, 0, 1] = 0.0
    whole = FourPoint(b_mat, SpinChannel.NONE, (nq, 1, 1), 1, 1, False, True, has_compressed_q_dimension=True)
    f_dc = LocalFourPoint(f_mat, SpinChannel.MAGN, 1, 2, False, True) if with_dc else None
    blocks = [whole.take_wn_slice(w, w + 1) for w in range(nw)]
    kept = list(blocks)

    full_sum, dc, core = sde_kernels.bubble_box_parts(blocks, f_dc, with_core)

    assert np.array_equal(full_sum.mat, whole.sum_over_all_vn(2.5).scale(1 / 2.5).mat)
    assert (dc is None) != with_dc and (core is None) != with_core
    assert dc is None or np.array_equal(dc.mat, sde_kernels.contract_dc_vertex(f_dc, whole).mat)
    assert core is None or np.array_equal(core.mat, whole.cut_niv(2).mat)
    assert blocks == [] and all(block.mat is None for block in kept)


def _constant_outside(rng, o, nw, niv_full, niv_core):
    """A complex64 two-fermion vertex array ``[o, o, o, o, w, 2 niv_full, 2 niv_core]`` that takes one value at all
    first frequencies outside the core box, with one zero orbital component."""
    shape = (o, o, o, o, nw, 2 * niv_full, 2 * niv_core)
    mat = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    mat[..., : niv_full - niv_core, :] = mat[..., niv_full + niv_core :, :] = mat[..., :1, :]
    mat[1, 0, 0, 0] = 0.0
    return mat


@pytest.mark.parametrize("dense", [True, False])  # every orbital component or a zero one (stored: the loader's order)
@pytest.mark.parametrize("stored", [False, True])
def test_dc_contraction_of_the_core_bubble_and_its_outer_sum_equals_the_full_box_contraction(dense, stored):
    """A vertex constant outside the core box contracts the core columns plus the outer sum to the full contraction."""
    config.sys.beta, config.box.niv_core = 2.5, 2
    rng, nq, o, nw, niv_full = np.random.default_rng(21), 3, 2, 3, 5
    b_shape = (nq, o, o, o, o, nw, 2 * niv_full)
    b_mat = (rng.standard_normal(b_shape) + 1j * rng.standard_normal(b_shape)).astype(np.complex64)
    f_mat = _constant_outside(rng, o, nw, niv_full, 2)
    if dense:
        f_mat[1, 0, 0, 0] = f_mat[0, 1, 0, 0]
    if stored:
        axes = (4, 0, 1, 5, 2, 3, 6)
        f_mat = np.ascontiguousarray(f_mat.transpose(axes)).transpose(np.argsort(axes))
    f_dc = LocalFourPoint(f_mat, SpinChannel.MAGN, 1, 2, False, True)
    whole = FourPoint(b_mat, SpinChannel.NONE, (nq, 1, 1), 1, 1, False, True, has_compressed_q_dimension=True)
    core = whole.cut_niv(2)
    outer_mat = b_mat[..., : niv_full - 2].sum(axis=-1) + b_mat[..., niv_full + 2 :].sum(axis=-1)
    outer = FourPoint(outer_mat, SpinChannel.NONE, (nq, 1, 1), 1, 0, False, True, has_compressed_q_dimension=True)
    expected = sde_kernels.contract_dc_vertex(f_dc, whole).mat
    summed = sde_kernels.contract_dc_vertex(f_dc, core, outer_sum=outer).mat
    assert f_dc.first_frequency_is_constant_outside(2) and f_dc.nonzero_orbital_components().all() == dense
    assert np.allclose(summed, expected, atol=1e-5 * np.abs(expected).max())
    assert not np.allclose(sde_kernels.contract_dc_vertex(f_dc, core).mat, expected, atol=1e-2 * np.abs(expected).max())


def test_first_frequency_is_constant_outside_holds_for_equal_rows_only():
    """The vertex is constant outside a box when all its rows there carry the first row's bits, on either side."""
    rng = np.random.default_rng(22)
    f_dc = LocalFourPoint(_constant_outside(rng, 2, 2, 5, 2), SpinChannel.MAGN, 1, 2, False, True)
    assert f_dc.first_frequency_is_constant_outside(2) and f_dc.first_frequency_is_constant_outside(5)
    assert f_dc.first_frequency_is_constant_outside(7) and not f_dc.first_frequency_is_constant_outside(1)
    for row in (1, 8):
        changed = f_dc.copy()
        changed.mat[1, 1, 0, 1, 1, row, 3] += 1e-6
        assert not changed.first_frequency_is_constant_outside(2)


@pytest.mark.parametrize("with_dc, with_core", [(True, True), (False, True), (False, False)])
def test_bubble_box_parts_of_core_blocks_and_outer_sums_equal_those_of_the_full_box_bubble(with_dc, with_core):
    """Box sum, dc contraction and core box from core windows with their outer sums equal the full-box bubble's."""
    config.sys.beta, config.box.niv_core = 2.5, 2
    rng, nq, o, nw, niv_full = np.random.default_rng(23), 3, 2, 3, 4
    b_shape = (nq, o, o, o, o, nw, 2 * niv_full)
    b_mat = (rng.standard_normal(b_shape) + 1j * rng.standard_normal(b_shape)).astype(np.complex64)
    whole = FourPoint(b_mat, SpinChannel.NONE, (nq, 1, 1), 1, 1, False, True, has_compressed_q_dimension=True)
    f_dc = LocalFourPoint(_constant_outside(rng, o, nw, niv_full, 2), SpinChannel.MAGN, 1, 2, False, True)
    f_dc = f_dc if with_dc else None
    full_sum, dc, core = sde_kernels.bubble_box_parts([whole.take_wn_slice(w, w + 1) for w in range(nw)], f_dc, True)
    cut = whole.cut_niv(2)
    blocks = [cut.take_wn_slice(w, w + 1) for w in range(nw)]
    outer_mat = b_mat[..., : niv_full - 2].sum(axis=-1) + b_mat[..., niv_full + 2 :].sum(axis=-1)
    outer = FourPoint(outer_mat, SpinChannel.NONE, (nq, 1, 1), 1, 0, False, True, has_compressed_q_dimension=True)
    outers = [outer.take_wn_slice(w, w + 1) for w in range(nw)]
    kept = blocks + outers

    summed, dc_summed, core_summed = sde_kernels.bubble_box_parts(blocks, f_dc, with_core, outers)

    assert np.allclose(summed.mat, full_sum.mat, atol=1e-5 * np.abs(full_sum.mat).max())
    assert (dc_summed is None) != with_dc and (core_summed is None) != with_core
    assert dc is None or np.allclose(dc_summed.mat, dc.mat, atol=1e-5 * np.abs(dc.mat).max())
    assert core_summed is None or np.array_equal(core_summed.mat, core.mat)
    assert blocks == [] and outers == [] and all(block.mat is None for block in kept)


def test_bubble_box_parts_never_hold_the_whole_core_box_beside_the_whole_full_box_bubble():
    """Consuming the full-box bubble block by block peaks below the whole bubble held beside its two core boxes."""
    config.sys.beta, config.box.niv_core = 2.5, 20
    rng = np.random.default_rng(12)
    nq, o, nw, niv_full = 16, 2, 8, 40
    b_shape, f_shape = (nq, o, o, o, o, nw, 2 * niv_full), (o, o, o, o, nw, 2 * niv_full, 2 * 20)
    b_mat = (rng.standard_normal(b_shape) + 1j * rng.standard_normal(b_shape)).astype(np.complex64)
    f_mat = (rng.standard_normal(f_shape) + 1j * rng.standard_normal(f_shape)).astype(np.complex64)
    whole = FourPoint(b_mat, SpinChannel.NONE, (nq, 1, 1), 1, 1, False, True, has_compressed_q_dimension=True)
    axes = (4, 0, 1, 5, 2, 3, 6)  # the storage order the loader gives the vertex, read as a view
    stored = np.ascontiguousarray(f_mat.transpose(axes)).transpose(np.argsort(axes))
    f_dc = LocalFourPoint(stored, SpinChannel.MAGN, 1, 2, False, True)
    core = nq * o**4 * nw * 2 * 20 * 8

    def run():
        blocks = [whole.take_wn_slice(w, w + 1) for w in range(nw)]
        return sde_kernels.bubble_box_parts(blocks, f_dc, True)

    _, peak = traced_peak(run)

    assert peak < b_mat.nbytes + 1.5 * core


def test_update_occ_and_energies_distributed_matches_the_full_box_evaluation(monkeypatch):
    """The k-distributed occupation/energy evaluation matches the single-rank full-box reference with its offset."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, o, niv, niv_dmft, beta, mu = (4, 2, 1), 2, 3, 8, 9.0, 0.4
    nk_tot = int(np.prod(nk))
    rng = np.random.default_rng(9)
    config.sys.beta, config.sys.n_bands, config.sys.mu = beta, o, mu
    config.lattice.nk = nk
    config.lattice.k_grid = SimpleNamespace(nk_tot=nk_tot, nk=nk)
    ek = rng.standard_normal((*nk, o, o))
    ek = ek + ek.swapaxes(-1, -2)
    config.lattice.hamiltonian = MagicMock(get_ek=MagicMock(return_value=ek))
    sig_mat = (rng.standard_normal((nk_tot, o, o, 2 * niv)) * 0.1 + 0.3j).astype(np.complex64)
    dmft_mat = (rng.standard_normal((1, 1, 1, o, o, 2 * niv_dmft)) * 0.1 + 0.2j).astype(np.complex64)
    sigma_new = SelfEnergy(sig_mat.copy(), nk, has_compressed_q_dimension=True, beta=beta)
    sigma_dmft_full = SelfEnergy(dmft_mat.copy(), (1, 1, 1), beta=beta)

    sigma_ref = sigma_new.copy().concatenate_self_energies(
        sigma_dmft_full, shell_offset=sigma_new.shell_offset_from(sigma_dmft_full)
    )
    giwk_ref = GreensFunction.get_g_full(sigma_ref, mu, ek, beta)
    _, occ_ref, occ_k_ref = giwk_ref.get_fill_nonlocal()
    ekin_ref, epot_ref = giwk_ref.get_ekin(), giwk_ref.get_epot()

    # one pair of sigmas per fake rank, as every MPI rank holds its own: the update compresses the DMFT sigma in place
    # (flag check, then reshape), so ranks sharing one object race on it
    sigmas = [(sigma_new.copy(), sigma_dmft_full.copy()) for _ in range(2)]

    def fn(comm, rank):
        d_full = mpi_utils.MpiDistributor(ntasks=nk_tot, comm=comm)
        return sde_kernels.update_occ_and_energies_distributed(*sigmas[rank], d_full, mu)

    _, res = run_parallel(2, fn)
    # occupations reproduce the full-box reference bit-for-bit; only the energy scalars regroup their k-sums
    for _, occ, occ_k, ekin, epot in res:
        assert np.array_equal(occ, occ_ref) and np.array_equal(occ_k, occ_k_ref)
        assert np.allclose([ekin, epot], [ekin_ref, epot_ref], atol=1e-5)


@pytest.mark.parametrize("size", [1, 3])
def test_update_occ_and_energies_on_the_irreducible_momenta_match_those_of_the_whole_grid(size, monkeypatch):
    """With the irreducible distributor only those momenta are evaluated, and occupation and energies are unchanged."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    _point_group_sde_setup("square")
    grid, h_k = config.lattice.k_grid, config.lattice.hamiltonian.get_ek()
    niv, niv_dmft, mu, beta = 3, 8, 0.4, config.sys.beta
    config.sys.mu, config.sys.correlated_orbitals = mu, None
    iv, iv_dmft = (1j * np.pi / beta * (2 * np.arange(-n, n) + 1) for n in (niv, niv_dmft))
    # obeys the group: a function of H(k); the donor is a multiple of the identity
    sig_mat = 0.05 * (h_k @ h_k).reshape(grid.nk_tot, 2, 2)[..., None] / iv + 0.3 * np.eye(2)[..., None]
    dmft_mat = np.eye(2)[..., None] * (0.3 + 0.2 / iv_dmft)
    sigma_new = SelfEnergy(sig_mat, grid.nk, has_compressed_q_dimension=True, beta=beta)
    sigma_dmft_full = SelfEnergy(dmft_mat[None, None, None], (1, 1, 1), beta=beta)
    evaluate, rows = sde_kernels._slice_occupation_and_energies, []
    monkeypatch.setattr(
        sde_kernels, "_slice_occupation_and_energies", lambda s, *a: rows.append(s.mat.shape[0]) or evaluate(s, *a)
    )

    def run(on_wedge):
        sigmas = [(sigma_new.copy(), sigma_dmft_full.copy()) for _ in range(size)]

        def fn(comm, rank):
            d_full = mpi_utils.MpiDistributor(ntasks=grid.nk_tot, comm=comm)
            d_irr = mpi_utils.MpiDistributor(ntasks=grid.nk_irr, comm=comm) if on_wedge else None
            return sde_kernels.update_occ_and_energies_distributed(*sigmas[rank], d_full, mu, d_irr)

        return run_parallel(size, fn)[1]

    whole, n_whole = run(False), sum(rows)
    wedge, n_wedge = run(True), sum(rows) - n_whole
    assert (n_whole, n_wedge) == (grid.nk_tot, grid.nk_irr) and len(set(grid.irrk_count.tolist())) > 2
    for (n, occ, occ_k, ekin, epot), (n_w, occ_w, occ_k_w, ekin_w, epot_w) in zip(whole, wedge):
        assert np.allclose([n_w, ekin_w, epot_w], [n, ekin, epot], rtol=0.0, atol=1e-10)
        assert np.allclose(occ_w, occ, rtol=0.0, atol=1e-10) and np.allclose(occ_k_w, occ_k, rtol=0.0, atol=1e-10)
        assert occ_k_w.shape == occ_k.shape and np.abs(occ_k - occ).max() > 1e-3


def test_update_occ_and_energies_distributed_carries_the_shell_offset_of_the_mixed_sigma(monkeypatch):
    """A momentum-dependent constant in sigma's shell is carried into the DMFT-box extension on every rank."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, o, niv_core, niv, niv_dmft, beta, mu = (4, 2, 1), 2, 2, 4, 8, 9.0, 0.4
    nk_tot = int(np.prod(nk))
    rng = np.random.default_rng(13)
    config.sys.beta, config.sys.n_bands, config.sys.mu = beta, o, mu
    config.lattice.nk = nk
    config.lattice.k_grid = SimpleNamespace(nk_tot=nk_tot, nk=nk)
    ek = rng.standard_normal((*nk, o, o))
    config.lattice.hamiltonian = MagicMock(get_ek=MagicMock(return_value=ek + ek.swapaxes(-1, -2)))
    dmft_mat = (rng.standard_normal((1, 1, 1, o, o, 2 * niv_dmft)) * 0.1 + 0.2j).astype(np.complex64)
    offset = rng.standard_normal((nk_tot, o, o))
    # the mixed sigma: DMFT shell plus a k-dependent constant everywhere, a random core box inside
    sig_mat = np.broadcast_to(dmft_mat[0, 0, 0, ..., niv_dmft - niv : niv_dmft + niv], (nk_tot, o, o, 2 * niv)).copy()
    sig_mat += offset[..., None]
    sig_mat[..., niv - niv_core : niv + niv_core] = rng.standard_normal((nk_tot, o, o, 2 * niv_core)) * 0.1 + 0.3j
    sigma_new = SelfEnergy(sig_mat.astype(np.complex64), nk, has_compressed_q_dimension=True, beta=beta)
    sigma_dmft_full = SelfEnergy(dmft_mat.copy(), (1, 1, 1), beta=beta)

    sigma_ref = sigma_new.copy().concatenate_self_energies(sigma_dmft_full, shell_offset=offset)
    giwk_ref = GreensFunction.get_g_full(sigma_ref, mu, ek + ek.swapaxes(-1, -2), beta)
    _, occ_ref, occ_k_ref = giwk_ref.get_fill_nonlocal()
    ekin_ref, epot_ref = giwk_ref.get_ekin(), giwk_ref.get_epot()

    # one pair of sigmas per fake rank, as every MPI rank holds its own: the update compresses the DMFT sigma in place
    # (flag check, then reshape), so ranks sharing one object race on it
    sigmas = [(sigma_new.copy(), sigma_dmft_full.copy()) for _ in range(2)]

    def fn(comm, rank):
        d_full = mpi_utils.MpiDistributor(ntasks=nk_tot, comm=comm)
        return sde_kernels.update_occ_and_energies_distributed(*sigmas[rank], d_full, mu)

    _, res = run_parallel(2, fn)
    for _, occ, occ_k, ekin, epot in res:
        assert np.allclose(occ, occ_ref, atol=1e-6) and np.allclose(occ_k, occ_k_ref, atol=1e-6)
        assert np.allclose([ekin, epot], [ekin_ref, epot_ref], atol=1e-5)


@pytest.mark.parametrize("nb, n_orbitals", [(2, 2), (1, 3)])
def test_energies_estimate_bounds_the_traced_peak_of_the_occupation_and_energy_step(monkeypatch, nb, n_orbitals):
    """One rank's occupation and energy step holds its share's self-energy and Green's function on the DMFT box and the
    largest chunked transient, within the estimator's energies branch (chunk sizes shrunk alike in code and model)."""
    import dgamore.greens_function as gf_module

    for module, name, value in (
        (gf_module, "_MOMENTUM_CHUNK_ELEMENTS", 2**12),
        (memory_estimator, "GF_MOMENTUM_CHUNK_ELEMENTS", 2**12),
        (gf_module, "MODEL_EPOT_CHUNK_ELEMENTS", 2**17),
        (memory_estimator, "GF_FREQUENCY_CHUNK_ELEMENTS", 2**17),
    ):
        monkeypatch.setattr(module, name, value)
    n_k, niv_cut, niv_dmft, beta, mu = 64, 20, 300, 9.0, 0.4
    rng = np.random.default_rng(12)
    config.sys.beta, config.sys.n_bands, config.sys.mu = beta, nb, mu
    config.sys.correlated_orbitals = None if n_orbitals == nb else np.arange(nb)
    config.lattice.nk = (n_k, 1, 1)
    config.lattice.k_grid = SimpleNamespace(nk_tot=n_k, nk=(n_k, 1, 1))
    h = rng.standard_normal((n_k, n_orbitals, n_orbitals)) + 1j * rng.standard_normal((n_k, n_orbitals, n_orbitals))
    config.lattice.hamiltonian = MagicMock(get_ek=MagicMock(return_value=0.5 * (h + h.conj().swapaxes(-1, -2))))
    dmft = (rng.standard_normal((1, 1, 1, nb, nb, 2 * niv_dmft)) * 0.1 - 0.4j).astype(np.complex64)
    sigma_dmft_full = SelfEnergy(dmft, (1, 1, 1), beta=beta)
    sig = (rng.standard_normal((n_k, nb, nb, 2 * niv_cut)) * 0.1 + 0.3j).astype(np.complex64)
    sigma_new = SelfEnergy(sig, (n_k, 1, 1), has_compressed_q_dimension=True, beta=beta)
    dist = mpi_utils.MpiDistributor(ntasks=n_k, comm=create_comm_mock())
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    sde_kernels.update_occ_and_energies_distributed(sigma_new, sigma_dmft_full, dist, mu)
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    modeled = memory_estimator.estimate_peaks(
        n_bands=nb,
        nk_tot=n_k,
        nk_irr=n_k,
        niw_core=5,
        niv_core=5,
        niv_full=5,
        niv_cut=niv_cut,
        niv_dmft=niv_dmft,
        niv_pp=2,
        n_ranks=1,
        with_eliashberg=False,
        n_orbitals=n_orbitals,
    )["energies"].off_distributed
    # beyond the model: the energy tail's complex128 frequency grid (2 niv_asympt frequencies, alive through its sum;
    # negligible beside a rank's baseline), the momentum-sized arrays and the frequency grids on the bands. The tail
    # chunks dominate here, so one chunk more or less than modeled leaves the window on either side.
    grid = 16 * 2 * memory_estimator.EPOT_NIV_ASYMPT
    small = 8 * n_k * n_orbitals**2 * 16 + 4 * n_orbitals**2 * 2 * niv_dmft * 16
    # (5 % for numpy's casting buffers, which another numpy version may size differently)
    assert modeled < peak <= 1.05 * modeled + grid + small


def test_update_occ_and_energies_distributed_serves_a_rank_without_momenta(monkeypatch):
    """With more ranks than momenta the rank without any adds nothing and every rank gets the one-rank result."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, o, niv, niv_dmft, beta, mu = (2, 1, 1), 1, 2, 6, 9.0, 0.4
    rng = np.random.default_rng(3)
    config.sys.beta, config.sys.n_bands, config.sys.mu = beta, o, mu
    config.lattice.nk = nk
    config.lattice.k_grid = SimpleNamespace(nk_tot=2, nk=nk)
    config.lattice.hamiltonian = MagicMock(get_ek=MagicMock(return_value=rng.standard_normal((*nk, o, o))))
    mat = (rng.standard_normal((2, o, o, 2 * niv)) * 0.1 + 0.3j).astype(np.complex64)
    sigma_new = SelfEnergy(mat, nk, has_compressed_q_dimension=True, beta=beta)
    dmft = (rng.standard_normal((1, 1, 1, o, o, 2 * niv_dmft)) * 0.1 + 0.2j).astype(np.complex64)
    sigma_dmft_full = SelfEnergy(dmft, (1, 1, 1), beta=beta)

    def fn(comm, rank):
        d_full = mpi_utils.MpiDistributor(ntasks=2, comm=comm)
        return sde_kernels.update_occ_and_energies_distributed(sigma_new, sigma_dmft_full, d_full, mu)

    (_, one), (_, three) = run_parallel(1, fn), run_parallel(3, fn)
    for result in three:
        assert all(np.allclose(a, b, atol=1e-10) for a, b in zip(result, one[0]))


def test_update_occ_and_energies_distributed_pins_the_occupation_dtype_across_ranks(monkeypatch):
    """Ranks whose fill comes out float (all-real eigenvalues) and ranks with complex fill reduce to one complex128 occ_k."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, o, niv, niv_dmft, beta, mu = (4, 2, 1), 2, 3, 8, 9.0, 0.4
    nk_tot = int(np.prod(nk))
    rng = np.random.default_rng(11)
    config.sys.beta, config.sys.n_bands, config.sys.mu = beta, o, mu
    config.lattice.nk = nk
    config.lattice.k_grid = SimpleNamespace(nk_tot=nk_tot, nk=nk)
    ek = rng.standard_normal((*nk, o, o))
    config.lattice.hamiltonian = MagicMock(get_ek=MagicMock(return_value=ek + ek.swapaxes(-1, -2)))
    sigma_new = SelfEnergy(
        (rng.standard_normal((nk_tot, o, o, 2 * niv)) * 0.1 + 0.3j).astype(np.complex64),
        nk,
        has_compressed_q_dimension=True,
        beta=beta,
    )
    sigma_dmft_full = SelfEnergy(
        (rng.standard_normal((1, 1, 1, o, o, 2 * niv_dmft)) * 0.1 + 0.2j).astype(np.complex64), (1, 1, 1), beta=beta
    )

    def fake_get_g_full(sigma_occ, mu_in, ek_slice, beta_in, orbitals=None):
        # the first slice (rows starting at ek row 0) plays the all-real-eigenvalue rank and returns a float fill
        n_my = ek_slice.shape[0]
        is_first = np.allclose(ek_slice[0, 0, 0], config.lattice.hamiltonian.get_ek().reshape(nk_tot, o, o)[0])
        dtype, value = (np.float64, 0.25) if is_first else (np.complex128, 0.75 + 0.5j)
        g = MagicMock()
        g.get_fill_nonlocal.return_value = (0.0, None, np.full((n_my, 1, 1, o, o), value, dtype=dtype))
        g.get_ekin.return_value = 1.0
        g.get_epot.return_value = 2.0
        return g

    # one pair of sigmas per fake rank, as every MPI rank holds its own: the update compresses the DMFT sigma in place
    # (flag check, then reshape), so ranks sharing one object race on it
    sigmas = [(sigma_new.copy(), sigma_dmft_full.copy()) for _ in range(2)]

    def fn(comm, rank):
        d_full = mpi_utils.MpiDistributor(ntasks=nk_tot, comm=comm)
        return sde_kernels.update_occ_and_energies_distributed(*sigmas[rank], d_full, mu)

    with monkeypatch.context() as mp:
        mp.setattr(nonlocal_sde.GreensFunction, "get_g_full", fake_get_g_full)
        _, res = run_parallel(2, fn)
    for _, occ, occ_k, ekin, epot in res:
        assert occ_k.dtype == np.complex128
        assert np.allclose(occ_k.reshape(nk_tot, o, o)[0], 0.25) and np.allclose(
            occ_k.reshape(nk_tot, o, o)[-1], 0.75 + 0.5j
        )


def _dispersion_with_a_real_half(rng, nk: tuple, o: int) -> np.ndarray:
    """A Hermitian dispersion whose first half of the momenta is real and whose second half is complex."""
    h = rng.standard_normal((int(np.prod(nk)), o, o)) + 1j * rng.standard_normal((int(np.prod(nk)), o, o))
    h[: h.shape[0] // 2].imag = 0.0
    return (h + h.conj().swapaxes(-1, -2)).reshape(*nk, o, o)


def test_update_occ_and_energies_distributed_decides_the_arithmetic_on_the_whole_dispersion(monkeypatch):
    """A rank whose momenta all have a real H(k) keeps the complex occupation of a complex dispersion."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, o, niv, niv_dmft, beta, mu = (4, 1, 1), 2, 3, 8, 9.0, 0.4
    nk_tot = int(np.prod(nk))
    rng = np.random.default_rng(23)
    config.sys.beta, config.sys.n_bands, config.sys.mu = beta, o, mu
    config.lattice.nk = nk
    config.lattice.k_grid = SimpleNamespace(nk_tot=nk_tot, nk=nk)
    ek = _dispersion_with_a_real_half(rng, nk, o)
    config.lattice.hamiltonian = MagicMock(get_ek=MagicMock(return_value=ek))
    sig_mat = (rng.standard_normal((nk_tot, o, o, 2 * niv)) * 0.1 + 0.3j).astype(np.complex64)
    dmft_mat = (rng.standard_normal((1, 1, 1, o, o, 2 * niv_dmft)) * 0.1 + 0.2j).astype(np.complex64)
    sigma_new = SelfEnergy(sig_mat.copy(), nk, has_compressed_q_dimension=True, beta=beta)
    sigma_dmft_full = SelfEnergy(dmft_mat.copy(), (1, 1, 1), beta=beta)
    sigma_ref = sigma_new.copy().concatenate_self_energies(
        sigma_dmft_full, shell_offset=sigma_new.shell_offset_from(sigma_dmft_full)
    )
    _, occ_ref, occ_k_ref = GreensFunction.get_g_full(sigma_ref, mu, ek, beta).get_fill_nonlocal()
    sigmas = [(sigma_new.copy(), sigma_dmft_full.copy()) for _ in range(2)]

    def fn(comm, rank):
        d_full = mpi_utils.MpiDistributor(ntasks=nk_tot, comm=comm)
        return sde_kernels.update_occ_and_energies_distributed(*sigmas[rank], d_full, mu)

    _, res = run_parallel(2, fn)
    assert np.abs(occ_k_ref.reshape(nk_tot, o, o)[: nk_tot // 2].imag).max() > 1e-3
    assert all(np.array_equal(occ, occ_ref) and np.array_equal(occ_k, occ_k_ref) for _, occ, occ_k, _, _ in res)


def test_share_sigma_per_node_hands_rank0_sigma_with_its_metadata_to_every_rank_once_per_node(monkeypatch):
    """Rank 0's Sigma reaches every rank, metadata included, as a view of its node's single shared buffer."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    mixed = (np.arange(2 * 2 * 12).reshape(2, 2, 1, 1, 1, 12) + 1j).astype(np.complex64)

    def fn(comm, rank):
        sigma = SelfEnergy(mixed.copy(), (2, 2, 1), calc_smom=False, beta=10.0) if rank == 0 else None
        node_comm = comm.Split_type(0)
        roots_comm = comm.Split(0 if node_comm.rank == 0 else 1)
        shared, win = nonlocal_sde._share_sigma_per_node(sigma, comm, node_comm, roots_comm)
        meta = (shared.has_compressed_q_dimension, shared.nq, shared.niv, shared._beta)
        return shared.mat.copy(), shared.mat.__array_interface__["data"][0], win is not None, meta

    _, res = run_parallel(4, fn, hostnames=["n0", "n0", "n1", "n1"])
    assert all(np.array_equal(r[0], mixed.reshape(4, 1, 1, 12)) for r in res)
    assert len({r[1] for r in res}) == 2 and all(r[2] for r in res)
    assert all(r[3] == (True, (2, 2, 1), 6, 10.0) for r in res)


@pytest.mark.parametrize("hostnames", [["n0", "n0", "n1", "n1", "n1"], ["n0", "n1", "n2"], ["n0", "n0"]])
def test_share_sigma_per_node_receives_into_the_node_windows_without_a_private_copy(monkeypatch, hostnames):
    """The node roots receive rank 0's array straight into their node's buffer: no rank allocates a receive copy."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(mpi_utils, "bcast_rows", MagicMock(side_effect=AssertionError("private receive buffer")))
    mixed = (np.arange(2 * 2 * 12).reshape(2, 2, 1, 1, 1, 12) - 3j).astype(np.complex64)

    def fn(comm, rank):
        sigma = SelfEnergy(mixed.copy(), (2, 2, 1), calc_smom=False, beta=10.0) if rank == 0 else None
        node_comm = comm.Split_type(0)
        roots_comm = comm.Split(0 if node_comm.rank == 0 else 1)
        shared, win = nonlocal_sde._share_sigma_per_node(sigma, comm, node_comm, roots_comm)
        return shared.mat.copy(), shared.nq

    _, res = run_parallel(len(hostnames), fn, hostnames=hostnames)
    assert all(np.array_equal(mat, mixed.reshape(4, 1, 1, 12)) and nq == (2, 2, 1) for mat, nq in res)


def test_assemble_occupation_from_momentum_slices_matches_the_full_grid_filling(monkeypatch):
    """The slice-wise filling of a momentum-local sigma assembles to the full-grid filling bit for bit."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, o, niv, beta, mu = (4, 2, 1), 2, 6, 9.0, 0.4
    nk_tot = int(np.prod(nk))
    rng = np.random.default_rng(17)
    config.sys.beta, config.sys.n_bands = beta, o
    config.lattice.nk = nk
    config.lattice.k_grid = SimpleNamespace(nk_tot=nk_tot, nk=nk)
    ek = rng.standard_normal((*nk, o, o))
    ek = ek + ek.swapaxes(-1, -2)
    sigma = SelfEnergy((rng.standard_normal((1, 1, 1, o, o, 2 * niv)) * 0.1 + 0.3j).astype(np.complex64), beta=beta)
    n_ref, occ_ref, occ_k_ref = GreensFunction.get_g_full(sigma, mu, ek, beta).get_fill_nonlocal()

    def fn(comm, rank):
        d_full = mpi_utils.MpiDistributor(ntasks=nk_tot, comm=comm)
        n_my = d_full.my_size
        ek_my = ek.reshape(-1, o, o)[d_full.my_slice].reshape(n_my, 1, 1, o, o)
        occ_k_my = GreensFunction.get_g_full(sigma, mu, ek_my, beta).get_fill_nonlocal()[2]
        return sde_kernels.assemble_occupation(occ_k_my, d_full)

    _, res = run_parallel(3, fn)
    for n_el, occ, occ_k in res:
        assert n_el == n_ref and np.array_equal(occ, occ_ref) and np.array_equal(occ_k, occ_k_ref)


def test_fresh_start_occupation_decides_the_arithmetic_on_the_whole_dispersion(monkeypatch, tmp_path):
    """A fresh start whose rank holds only real-H(k) momenta assembles the whole-grid occupation of a complex H(k)."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(nonlocal_sde, "MPI", FAKE_MPI)
    monkeypatch.setattr(mixing, "MPI", FAKE_MPI)
    monkeypatch.setattr(sde_kernels, "MPI", FAKE_MPI)
    _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=1, epsilon=0.0)
    nk, o, rng = (4, 1, 1), 2, np.random.default_rng(29)
    config.sys.n_bands = o
    config.lattice.k_grid = bz.KGrid(nk, symmetries=[])
    ek = _dispersion_with_a_real_half(rng, nk, o)
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: ek)
    mat = (rng.standard_normal((1, o, o, 16)) * 0.1 + 0.3j).astype(np.complex64)
    ref = GreensFunction.get_occupation(
        SelfEnergy(mat.copy(), has_compressed_q_dimension=True, beta=10.0), 0.5, ek, 10.0
    )
    monkeypatch.setattr(nonlocal_sde.GreensFunction, "get_occupation", GreensFunction.get_occupation)
    assembled, assemble = [], sde_kernels.assemble_occupation
    monkeypatch.setattr(sde_kernels, "assemble_occupation", lambda *a: assembled.append(assemble(*a)) or assembled[-1])

    def fn(comm, rank):
        sigma_dmft = SelfEnergy(mat.copy(), (1, 1, 1), has_compressed_q_dimension=True, beta=10.0)
        v_nonloc = Interaction(np.zeros(nk + (o,) * 4), SpinChannel.NONE, nk) if rank == 0 else None
        nonlocal_sde.calculate_self_energy_q(comm, None, v_nonloc, sigma_dmft, sigma_dmft.copy())

    run_parallel(2, fn, hostnames=["n0", "n0"])
    assert len(assembled) == 2 and np.abs(ref[2].reshape(4, o, o)[:2].imag).max() > 1e-3
    assert all(
        n == ref[0] and np.array_equal(occ, ref[1]) and np.array_equal(occ_k, ref[2]) for n, occ, occ_k in assembled
    )


@pytest.mark.parametrize(
    "nk, symmetries, n_ranks",
    [
        ((4, 4, 1), bz.two_dimensional_square_symmetries(), 1),
        ((4, 4, 1), bz.two_dimensional_square_symmetries(), 4),
        ((4, 4, 1), bz.two_dimensional_square_symmetries(), 7),
        ((3, 2, 1), [], 5),
        ((6, 6, 1), [bz.KnownSymmetries.X_INV, bz.KnownSymmetries.X_Y_SYM, bz.KnownSymmetries.Y_INV], 5),
    ],
)
def test_scattered_interaction_is_each_ranks_reduction_of_the_full_grid_bit_for_bit(
    monkeypatch, nk, symmetries, n_ranks
):
    """Each rank receives V on its irreducible momenta in the distributor's order, as its own reduce_q gives it."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    config.lattice.k_grid = bz.KGrid(nk, symmetries=symmetries)
    rng, shape = np.random.default_rng(3), nk + (2,) * 4
    mat = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    irrq = config.lattice.k_grid.get_irrq_list()

    def fn(comm, rank):
        dist = mpi_utils.MpiDistributor.create_distributor(ntasks=config.lattice.k_grid.nk_irr, comm=comm)
        v_full = Interaction(mat.copy(), SpinChannel.NONE, nk)
        scattered = sde_kernels.scatter_irreducible_interaction(v_full if rank == 0 else None, dist)
        return scattered, v_full.reduce_q(irrq[dist.my_slice])

    _, results = run_parallel(n_ranks, fn)
    in_distributor_order = mat.reshape(-1, *shape[3:])[config.lattice.k_grid.irrk_ind]
    assert np.array_equal(np.concatenate([scattered.mat for scattered, _ in results]), in_distributor_order)
    for scattered, reduced in results:
        assert np.array_equal(scattered.mat, reduced.mat) and scattered.mat.dtype == reduced.mat.dtype
        metadata = lambda obj: {key: value for key, value in vars(obj).items() if key != "_mat"}
        assert metadata(scattered) == metadata(reduced)


def _column_sde_setup(auto: bool, nk=(4, 4, 2), o=2, niw=3, niv=2, seed=41):
    """Configures a small grid (optionally in auto mode with random complex unitaries) and returns kernel and G."""
    rng = np.random.default_rng(seed)
    grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    if auto:  # a real grid in auto mode with complex unitaries and anti-unitary members
        grid._auto_mode = True
        grid._auto_us = np.array(
            [
                np.linalg.qr(rng.standard_normal((o, o)) + 1j * rng.standard_normal((o, o)))[0]
                for _ in range(grid.nk_tot)
            ]
        ).reshape(*nk, o, o)
        grid._auto_sigmas = np.ones(nk)
        grid._auto_conjs = rng.random(nk) < 0.3
    config.lattice.nk, config.lattice.k_grid = nk, grid
    config.box.niw_core, config.box.niv_core = niw, niv
    config.sys.n_bands, config.sys.beta = o, 12.5
    config.logger = MagicMock()
    k_shape = (grid.nk_irr, o, o, o, o, niw + 1, 2 * niv)
    kernel = (rng.standard_normal(k_shape) + 1j * rng.standard_normal(k_shape)).astype(np.complex64)
    g_shape = (*nk, o, o, 2 * (niv + niw))
    g_mat = (rng.standard_normal(g_shape) + 1j * rng.standard_normal(g_shape)).astype(np.complex64)
    return kernel, GreensFunction(g_mat, calc_filling=False, nk=nk, beta=config.sys.beta)


def _run_column_sde_parallel(size, kernel, giwk, chunk_bytes=None, hostnames=None, symmetric=False, node=False):
    """Runs the column-distributed contraction on fake ranks (node=True: shared by a node's ranks), rank 0's result."""
    flags = {"symmetric": True} if symmetric else {}

    def fn(comm, rank):
        d_irr = mpi_utils.MpiDistributor(ntasks=config.lattice.k_grid.nk_irr, comm=comm)
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        g_r, win = sde_kernels.build_rspace_giwk_window(giwk, node_comm)
        kern = FourPoint(kernel[d_irr.my_slice].copy(), SpinChannel.NONE, config.lattice.nk, 1, 1, False, True, True)
        sigma = sde_kernels.run_column_sde(
            kern, d_irr, g_r, giwk.niv, chunk_bytes, node_comm=node_comm if node else None, **flags
        )
        g_r = None
        mpi_utils.free_shared_window(win, node_comm)
        return None if sigma is None else sigma.mat.copy()

    _, res = run_parallel(size, fn, hostnames=hostnames)
    assert all(r is None for r in res[1:])
    return res[0]


def _time_reversed_qloop_sigma(kernel, giwk):
    """Hand-rolled q-loop sigma over the full-BZ kernel, its w < 0 half read at -q by time reversal (conj, v -> -v)."""
    k_grid, nk = config.lattice.k_grid, config.lattice.nk
    niw, niv, o = config.box.niw_core, config.box.niv_core, config.sys.n_bands
    full = FourPoint(kernel.copy(), SpinChannel.NONE, nk, 1, 1, False, True, True).map_to_full_bz(k_grid).mat
    q_list = k_grid.get_q_list()
    minus_q = np.ravel_multi_index(tuple((-q_list % np.array(nk)).T), nk)
    kernel_w = np.concatenate((np.conj(full[minus_q][..., 1:, ::-1])[..., ::-1, :], full), axis=-2)
    mat = np.zeros((*nk, o, o, niv), dtype=np.complex128)
    for iq, q in enumerate(q_list):
        g_shift = np.roll(giwk.mat, tuple(q), axis=(0, 1, 2))
        for iw, w in enumerate(MFHelper.wn(niw)):
            g = g_shift[..., giwk.niv - w : giwk.niv + niv - w]
            mat += np.einsum("aijdv,xyzadv->xyzijv", kernel_w[iq, ..., iw, niv:], g)
    mat *= -0.5 / config.sys.beta / k_grid.nk_tot
    return SelfEnergy(mat, nk, False, beta=config.sys.beta).compress_q_dimension().to_full_niv_range()


def test_has_time_reversal_accepts_real_hoppings_and_rejects_a_complex_one():
    """Real hoppings obey eps(-k) = eps(k)^T up to hopping-file noise; a complex on-site hopping breaks it."""
    kx = 2 * np.pi * np.arange(4) / 4
    ek = np.zeros((4, 1, 1, 2, 2), dtype=np.complex128)
    ek[..., 0, 0] = -2 * np.cos(kx)[:, None, None]
    ek[..., 0, 1] = (0.3 + 0.7 * np.exp(1j * kx))[:, None, None]
    ek[..., 1, 0] = np.conj(ek[..., 0, 1])
    assert sde_kernels.has_time_reversal(ek)
    ek[..., 0, 1] += 1e-6j
    ek[..., 1, 0] -= 1e-6j
    assert sde_kernels.has_time_reversal(ek)
    ek[..., 0, 1] += 0.2j
    ek[..., 1, 0] -= 0.2j
    assert not sde_kernels.has_time_reversal(ek)


def test_orbital_involution_finds_the_layer_swap_that_transposes_a_bilayer_dispersion():
    """eps^T = P eps P for the layer swap P gives (2, 3, 0, 1) despite file noise; one band, ties or a break: None."""
    rng, pi = np.random.default_rng(3), np.array([2, 3, 0, 1])
    ek = rng.standard_normal((4, 2, 1, 4, 4)) + 1j * rng.standard_normal((4, 2, 1, 4, 4))
    ek = 0.5 * (ek + np.swapaxes(ek, -1, -2)[..., pi, :][..., pi])
    assert np.array_equal(sde_kernels.orbital_involution(ek), pi)
    assert np.array_equal(sde_kernels.orbital_involution(ek + 1e-6 * rng.standard_normal(ek.shape)), pi)
    broken = ek.copy()
    broken[..., 0, 1] += 0.1
    tied = ek.copy()
    tied[..., [0, 1, 2, 3], [0, 1, 2, 3]] = ek[..., :1, 0]
    for ek_none in (ek[..., :1, :1], np.real(ek[..., :2, :2]), broken, tied):
        assert sde_kernels.orbital_involution(ek_none) is None


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("size", [1, 3])
def test_column_sde_matches_the_qloop_reference(auto, size, monkeypatch):
    """The column-distributed contraction reproduces the q-loop sum, its w < 0 half read at -q by time reversal."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernel, giwk = _column_sde_setup(auto)
    ref = _time_reversed_qloop_sigma(kernel, giwk)

    mat = _run_column_sde_parallel(size, kernel, giwk, hostnames=["n0"] * size)
    sigma = SelfEnergy(mat, config.lattice.nk, False, True, calc_smom=False, beta=config.sys.beta)
    assert np.allclose(sigma.ifft().to_full_niv_range().mat, ref.mat, atol=1e-5)


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("size", [1, 3])
def test_sde_tail_moment_is_the_large_frequency_coefficient_of_the_column_contraction(auto, size, monkeypatch):
    """Contracting a kernel with G = delta_ab at every k and v gives -Sigma_1, its -1/iv coefficient at large v."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernel, giwk = _column_sde_setup(auto)
    kernel_w = kernel[..., 0]
    identity = np.broadcast_to(np.eye(config.sys.n_bands)[..., None], giwk.mat.shape).astype(np.complex64)
    delta = GreensFunction(identity.copy(), calc_filling=False, nk=config.lattice.nk, beta=config.sys.beta)
    mat = _run_column_sde_parallel(size, np.repeat(kernel_w[..., None], 2 * config.box.niv_core, axis=-1), delta)
    sigma = SelfEnergy(mat, config.lattice.nk, False, True, calc_smom=False, beta=config.sys.beta).ifft()

    def fn(comm, rank):
        d_irr = mpi_utils.MpiDistributor(ntasks=config.lattice.k_grid.nk_irr, comm=comm)
        kern = FourPoint(kernel_w[d_irr.my_slice].copy(), SpinChannel.NONE, config.lattice.nk, 1, 0, False, True, True)
        return nonlocal_sde._sde_tail_moment(kern, d_irr)

    _, moments = run_parallel(size, fn)
    assert all(m is None for m in moments[1:])
    assert np.allclose(sigma.mat, -moments[0][None, ..., None], atol=1e-5)


@pytest.mark.parametrize("auto", [False, True])
def test_column_sde_is_bit_invariant_under_the_round_budget_and_the_contraction_chunk(auto, monkeypatch):
    """With one-column unfold batches, single-task rounds, one-row chunks and the whole block give the same bits."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(memory_estimator, "SDE_UNFOLD_BATCH_BYTES", 1)
    kernel, giwk = _column_sde_setup(auto)
    whole = _run_column_sde_parallel(3, kernel, giwk, chunk_bytes=2**40, hostnames=["n0", "n0", "n1"])
    rounds = _run_column_sde_parallel(3, kernel, giwk, chunk_bytes=1)
    monkeypatch.setattr(memory_estimator, "SDE_CONTRACTION_CHUNK_BYTES", 1)
    rows = _run_column_sde_parallel(3, kernel, giwk, chunk_bytes=2**40)
    assert np.array_equal(rounds, whole) and np.array_equal(rows, whole)
    for size in (1, 2, 4):  # the rank count moves the fold's partial-sum boundaries, a rounding-level change
        assert np.allclose(_run_column_sde_parallel(size, kernel, giwk), whole, atol=1e-5)


@pytest.mark.parametrize("size", [1, 3])
def test_column_sde_with_monomial_rotations_keeps_the_bits_of_the_einsum_unfold(size, monkeypatch):
    """Signed permutations times powers of i take the gather unfold, which leaves every bit of the result unchanged."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernel, giwk = _column_sde_setup(True)
    grid, rng = config.lattice.k_grid, np.random.default_rng(7)
    shape = (grid.nk_tot, 2, 2)
    us = np.eye(2)[np.argsort(rng.random(shape[:2]), axis=1)] * np.array([1, 1j, -1, -1j])[rng.integers(0, 4, shape)]
    grid._auto_us, grid._auto_conjs = us.reshape(grid._auto_us.shape), np.zeros_like(grid._auto_conjs)
    assert grid.auto_monomial_map(np.complex64, 4) is not None
    gathered = _run_column_sde_parallel(size, kernel, giwk)
    with monkeypatch.context() as mp:
        mp.setattr(bz.KGrid, "auto_monomial_map", MagicMock(return_value=None))
        einsum = _run_column_sde_parallel(size, kernel, giwk)
    assert np.array_equal(gathered, einsum)


def _point_group_sde_setup(lattice, niw=2, niv=2, covariant=True, dtype=np.complex64):
    """Configures an auto grid of a p_x/p_y model (the triangular one's operations shear the axes); kernel and G."""
    nk = (4, 4, 1) if lattice == "square" else (6, 6, 1)
    k1, k2, _ = np.meshgrid(*(2 * np.pi * np.arange(n) / n for n in nk), indexing="ij")
    h_k = np.zeros(nk + (2, 2), dtype=complex)
    if lattice == "square":
        h_k[..., 0, 0] = -2.0 * np.cos(k1) - 0.6 * np.cos(k2)
        h_k[..., 1, 1] = -2.0 * np.cos(k2) - 0.6 * np.cos(k1)
        h_k[..., 0, 1] = h_k[..., 1, 0] = 0.3 * np.sin(k1) * np.sin(k2)
    else:
        for phase, angle in ((k1, 0.0), (k2, np.pi / 3), (k2 - k1, 2 * np.pi / 3)):
            d = np.array([np.cos(angle), np.sin(angle)])
            h_k += 2.0 * np.cos(phase)[..., None, None] * (0.3 * np.eye(2) + 0.7 * np.outer(d, d))
    grid = bz.KGrid(nk, [bz.KnownSymmetries.AUTO])
    grid.specify_auto_symmetries(h_k)
    config.lattice.nk, config.lattice.k_grid = nk, grid
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: h_k)
    config.box.niw_core, config.box.niv_core = niw, niv
    config.sys.n_bands, config.sys.beta = 2, 12.5
    config.logger = MagicMock()
    rng, n_v = np.random.default_rng(11), 2 * (niv + niw)
    k_shape, g_shape = (grid.nk_irr, 2, 2, 2, 2, niw + 1, 2 * niv), (*nk, 2, 2, n_v)
    if covariant:
        # G = (iv + mu - H)^-1, and per column K_{aijd}(q) = sum_k G_{ai}(k, v1) G_{jd}(k - q, v2)
        iv = 1j * np.pi / config.sys.beta * (2 * np.arange(-n_v // 2, n_v // 2) + 1)
        g_mat = np.moveaxis(np.linalg.inv((iv[:, None, None] + 0.4) * np.eye(2) - h_k[..., None, :, :]), 3, -1)
        g_r = np.fft.fftn(g_mat, axes=(0, 1, 2))
        g_rev = np.roll(np.flip(g_r, axis=(0, 1, 2)), 1, axis=(0, 1, 2))
        kernel = np.empty(k_shape, dtype=complex)
        for w, v in np.ndindex(niw + 1, 2 * niv):
            product = g_r[..., :, :, None, None, w + v] * g_rev[..., None, None, :, :, (2 * w + v + 1) % n_v]
            full = np.fft.ifftn(product, axes=(0, 1, 2)).reshape(grid.nk_tot, 2, 2, 2, 2)
            kernel[..., w, v] = full[grid.irrk_ind]
    else:
        kernel = rng.standard_normal(k_shape) + 1j * rng.standard_normal(k_shape)
        g_mat = rng.standard_normal(g_shape) + 1j * rng.standard_normal(g_shape)
    return kernel.astype(dtype), GreensFunction(g_mat.astype(dtype), calc_filling=False, nk=nk, beta=config.sys.beta)


def _point_group_average(mat):
    """The average of a full-BZ two-index array ``[k, o1, o2, v]`` over the configured grid's discovered group."""
    from dgamore import symmetry_reduction as sr

    group, nk = config.lattice.k_grid._auto_group, tuple(config.lattice.nk)
    average = np.zeros(mat.shape, dtype=complex)
    for g in group:
        average[sr._g_action_on_kgrid(g, nk)] += np.einsum("ab,kbcv,dc->kadv", g.U, mat, g.U.conj())
    return average / len(group)


@pytest.mark.parametrize("lattice", ["square", "triangular"])
@pytest.mark.parametrize("size", [1, 3])
def test_column_sde_projects_its_result_onto_the_point_group(lattice, size, monkeypatch):
    """On a multi-orbital auto grid the contraction of a random kernel is the group average of the q-loop sum."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernel, giwk = _point_group_sde_setup(lattice, covariant=False)
    ref = _point_group_average(_time_reversed_qloop_sigma(kernel, giwk).mat)

    mat = _run_column_sde_parallel(size, kernel, giwk, hostnames=["n0"] * size)
    sigma = SelfEnergy(mat, config.lattice.nk, False, True, calc_smom=False, beta=config.sys.beta)
    assert np.allclose(sigma.ifft().to_full_niv_range().mat, ref, atol=1e-5)


@pytest.mark.parametrize("lattice", ["square", "triangular"])
@pytest.mark.parametrize("size", [1, 3])
def test_column_sde_on_star_weighted_rows_matches_the_unfolded_contraction(lattice, size, monkeypatch):
    """With a covariant kernel and Green's function the star-weighted route never unfolds and agrees to rounding."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    kernel, giwk = _point_group_sde_setup(lattice, dtype=np.complex128)
    unfolded = _run_column_sde_parallel(size, kernel, giwk)
    unfolds, unfold = [], FourPoint.map_to_full_bz
    monkeypatch.setattr(FourPoint, "map_to_full_bz", lambda self, *a, **k: unfolds.append(1) or unfold(self, *a, **k))
    weighted = _run_column_sde_parallel(size, kernel, giwk, symmetric=True)
    assert not unfolds
    assert np.allclose(weighted, unfolded, atol=1e-11 * np.abs(unfolded).max())


@pytest.mark.parametrize("lattice", ["square", "triangular"])
def test_star_weighted_columns_are_transformed_inside_the_box_of_their_rows_with_the_whole_transforms_bits(
    lattice, monkeypatch
):
    """Scattered columns transformed inside the box of the irreducible rows carry the bits of the whole transform."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernel, giwk = _point_group_sde_setup(lattice)
    x, y = config.lattice.k_grid.irreducible_box()
    inside = _run_column_sde_parallel(1, kernel, giwk, symmetric=True)
    with monkeypatch.context() as mp:
        mp.setattr(bz.KGrid, "irreducible_box", lambda self: (slice(None), slice(None)))
        whole = _run_column_sde_parallel(1, kernel, giwk, symmetric=True)
    assert (x.stop - x.start) * (y.stop - y.start) < np.prod(config.lattice.nk[:2]) and np.array_equal(inside, whole)


def _transposed_shapes(monkeypatch):
    """Records the orbital shape of every column block the transpose hands to the contraction."""
    shapes, transpose = [], mpi_utils.transpose_columns

    def spy(*args, **kwargs):
        out = transpose(*args, **kwargs)
        shapes.append(out.shape[1:-1])
        return out

    monkeypatch.setattr(mpi_utils, "transpose_columns", spy)
    return shapes


@pytest.mark.parametrize("size", [1, 3])
def test_column_sde_carries_only_the_orbital_blocks_of_the_kernels_last_pair(size, monkeypatch):
    """A kernel whose last orbital pair stays inside orbital blocks is transposed and contracted on those blocks."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    dense, giwk = _point_group_sde_setup("square", dtype=np.complex128)
    kernel = dense * np.eye(2)[None, None, None, :, :, None, None]  # o3 = o4: two blocks of one orbital each
    shapes = _transposed_shapes(monkeypatch)
    unfolded = _run_column_sde_parallel(size, kernel, giwk)  # the unfold rotates the orbitals: every component
    assert shapes and all(shape == (2, 2, 2, 2) for shape in shapes)
    shapes.clear()
    weighted = _run_column_sde_parallel(size, kernel, giwk, symmetric=True)
    assert shapes and all(shape == (8,) for shape in shapes)  # 2 blocks of (2 x 1) x (2 x 1) of the 16 components
    assert np.allclose(weighted, unfolded, atol=1e-11 * np.abs(unfolded).max())
    shapes.clear()
    _run_column_sde_parallel(size, dense, giwk, symmetric=True)
    assert shapes and all(shape == (2, 2, 2, 2) for shape in shapes)


def test_column_sde_on_orbital_blocks_matches_the_qloop_without_orbital_rotations(monkeypatch):
    """Without orbital rotations the unfold carries the blocks of the last pair, with the q-loop's result."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernel, giwk = _column_sde_setup(auto=False, o=3)
    pairs = np.zeros((3, 3))
    pairs[np.ix_([0, 2], [0, 2])] = pairs[1, 1] = 1  # the blocks {0, 2} and {1}
    kernel = (kernel * pairs[None, None, None, :, :, None, None]).astype(np.complex64)
    ref = _time_reversed_qloop_sigma(kernel, giwk)
    shapes = _transposed_shapes(monkeypatch)
    mat = _run_column_sde_parallel(3, kernel, giwk)
    sigma = SelfEnergy(mat, config.lattice.nk, False, True, calc_smom=False, beta=config.sys.beta)
    assert shapes and all(shape == (3 * 2 * 3 * 2 + 3 * 1 * 3 * 1,) for shape in shapes)  # 45 of 81 components
    assert np.allclose(sigma.ifft().to_full_niv_range().mat, ref.mat, atol=1e-5)


@pytest.mark.parametrize("size", [1, 3])
def test_point_group_covariance_of_the_greens_function_decides_the_star_weighted_route(size, monkeypatch):
    """A covariant G passes on every rank; a random G, one changed momentum or a grid that does not project fail."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    _, covariant = _point_group_sde_setup("triangular")
    _, random = _point_group_sde_setup("triangular", covariant=False)
    changed = covariant.mat.copy()
    changed[5, 2, 0, 0, 1, 3] *= 1.001

    def check(mat, bound=None):
        return run_parallel(size, lambda comm, rank: nonlocal_sde._has_point_group_covariance(mat, comm, bound))[1]

    assert check(covariant.mat) == [True] * size and check(random.mat) == [False] * size
    assert check(changed) == [False] * size and check(changed, 1e-2) == [True] * size
    config.lattice.k_grid = bz.KGrid(config.lattice.nk, symmetries=[])
    assert check(covariant.mat) == [False] * size


def test_point_group_covariance_in_double_precision_holds_to_the_accuracy_of_the_rotations(monkeypatch):
    """In complex128 the bound is 1e-12 of the largest entry: a covariant array passes, one off by 1e-9 fails."""
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    _, covariant = _point_group_sde_setup("triangular", dtype=np.complex128)
    changed = covariant.mat.copy()
    changed[np.unravel_index(np.abs(changed).argmax(), changed.shape)] *= 1 + 1e-9
    assert covariant.mat.dtype == np.complex128 and nonlocal_sde._has_point_group_covariance(covariant.mat)
    assert not nonlocal_sde._has_point_group_covariance(changed)
    assert nonlocal_sde._has_point_group_covariance(changed.astype(np.complex64))


@pytest.mark.parametrize("lattice", ["triangular", "square"])
def test_point_group_generators_are_few_elements_whose_products_give_every_element(lattice):
    """The generators are a proper subset of the group, and their products reach every element's map and unitary."""
    _point_group_sde_setup(lattice)
    maps, us = config.lattice.k_grid.auto_point_group()
    generators = nonlocal_sde._point_group_generators(maps, us)
    first = lambda u: np.round(u, 6).ravel()[np.flatnonzero(np.round(u, 6))[0]]
    signless = lambda idx, u: (idx.tobytes(), (np.round(u, 6) * np.sign(first(u)) + 0.0).tobytes())
    reached, frontier = {signless(maps[0], us[0])}, [(maps[0], us[0])]
    while frontier:
        idx, u = frontier.pop()
        for product in [(maps[g][idx], us[g] @ u) for g in generators]:
            if signless(*product) not in reached:
                reached.add(signless(*product))
                frontier.append(product)
    assert 0 < len(generators) < len(maps) - 1 and 0 not in generators
    assert reached == {signless(idx, u) for idx, u in zip(maps, us)}


@pytest.mark.parametrize("size", [1, 3])
def test_lattice_sums_take_the_irreducible_momenta_where_every_input_obeys_the_point_group(size, monkeypatch):
    """Dispersion, self-energy and shell donor obeying the group give the star-weighted irreducible rows; else all."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    _, giwk = _point_group_sde_setup("square")
    grid, rng = config.lattice.k_grid, np.random.default_rng(3)
    h_k, n_v = config.lattice.hamiltonian.get_ek(), giwk.mat.shape[-1]
    shape = (grid.nk_tot, 2, 2, n_v)
    obeying = SelfEnergy(giwk.mat.reshape(shape).copy(), grid.nk, True, True, calc_smom=False, beta=config.sys.beta)
    random = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    random = SelfEnergy(random, grid.nk, True, True, calc_smom=False, beta=config.sys.beta)
    donors = [np.eye(2)[..., None] * np.arange(1.0, 9.0), np.diag([1.0, 2.0])[..., None] * np.arange(1.0, 9.0)]
    donors = [SelfEnergy(d[None, None, None], (1, 1, 1), calc_smom=False, beta=config.sys.beta) for d in donors]
    skewed = h_k.copy()
    skewed[1, 2, 0, 0, 0] += 1e-3

    def pick(sigma, donor):
        def fn(comm, rank):
            d_irr = mpi_utils.MpiDistributor(ntasks=grid.nk_irr, comm=comm)
            d_full = mpi_utils.MpiDistributor(ntasks=grid.nk_tot, comm=comm)
            rows, dist, wedge = nonlocal_sde._lattice_sum_momenta(sigma, donor, d_irr, d_full, comm)
            return rows.copy(), dist is d_irr, wedge

        return run_parallel(size, fn)[1]

    found = pick(obeying, donors[0])
    assert np.array_equal(np.concatenate([rows for rows, _, _ in found]), obeying.mat[grid.irrk_ind])
    assert all(on_wedge and np.array_equal(wedge[0], grid.irrk_ind) for _, on_wedge, wedge in found)
    assert all(np.array_equal(wedge[1], grid.irrk_count) for _, _, wedge in found)
    found = pick(random, donors[0])
    assert np.array_equal(np.concatenate([rows for rows, _, _ in found]), random.mat)
    assert all(not on_wedge and wedge is None for _, on_wedge, wedge in found)
    assert all(not on_wedge and wedge is None for _, on_wedge, wedge in pick(obeying, donors[1]))
    monkeypatch.setattr(config.lattice, "hamiltonian", SimpleNamespace(get_ek=lambda: skewed))
    assert all(not on_wedge and wedge is None for _, on_wedge, wedge in pick(obeying, donors[0]))
    monkeypatch.setattr(config.lattice, "hamiltonian", SimpleNamespace(get_ek=lambda: h_k))
    monkeypatch.setattr(config.sys, "correlated_orbitals", np.array([0, 1]), raising=False)
    assert all(not on_wedge and wedge is None for _, on_wedge, wedge in pick(obeying, donors[0]))


def test_column_sde_unfolds_batches_of_columns_into_one_buffer_with_the_values_of_one_column_batches(monkeypatch):
    """A rank unfolds its columns in budget-sized batches into one buffer, within 10x the floor of one-column ones."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernel, giwk = _column_sde_setup(True)
    n_r, nb, n_cols = (
        config.lattice.k_grid.nk_tot,
        config.sys.n_bands,
        config.box.niv_core * (2 * config.box.niw_core + 1),
    )
    monkeypatch.setattr(memory_estimator, "SDE_UNFOLD_BATCH_BYTES", 1)
    single = _run_column_sde_parallel(1, kernel, giwk)
    monkeypatch.setattr(memory_estimator, "SDE_UNFOLD_BATCH_BYTES", 3 * n_r * (nb**4 + nb**2) * kernel.itemsize)
    spy = create_autospec(FourPoint.map_to_full_bz, side_effect=FourPoint.map_to_full_bz)
    monkeypatch.setattr(FourPoint, "map_to_full_bz", spy)
    batched = _run_column_sde_parallel(1, kernel, giwk)
    buffers = [c.kwargs["out"] for c in spy.call_args_list]
    assert [b.shape[-1] for b in buffers] == [3] * (n_cols // 3) + [n_cols % 3] * (n_cols % 3 > 0)
    assert all(np.shares_memory(b, buffers[0]) for b in buffers)
    assert np.allclose(batched, single, rtol=0, atol=ten_times_the_floor(single))


def test_column_sde_single_rank_mock_path_equals_the_fake_mpi_run(monkeypatch):
    """The single-rank mock communicator (no messages, private window) gives the fake one-rank result exactly."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernel, giwk = _column_sde_setup(True)
    comm = create_comm_mock()
    d_irr = mpi_utils.MpiDistributor(ntasks=config.lattice.k_grid.nk_irr, comm=comm)
    g_r, win = sde_kernels.build_rspace_giwk_window(giwk, comm)
    kern = FourPoint(kernel.copy(), SpinChannel.NONE, config.lattice.nk, 1, 1, False, True, True)
    sigma = sde_kernels.run_column_sde(kern, d_irr, g_r, giwk.niv)
    assert win is None
    assert np.array_equal(sigma.mat, _run_column_sde_parallel(1, kernel, giwk))


@pytest.mark.parametrize("size", [5, 7])
def test_column_sde_with_more_ranks_than_tasks_matches_one_rank(size, monkeypatch):
    """Ranks without tasks or irreducible momenta join every exchange and leave the result at the one-rank value."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernel, giwk = _column_sde_setup(True, niw=1, niv=1)
    one = _run_column_sde_parallel(1, kernel, giwk)
    assert np.allclose(_run_column_sde_parallel(size, kernel, giwk), one, atol=1e-5)


@pytest.mark.parametrize("auto, symmetric", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize(
    "size, hostnames", [(3, ["n0", "n0", "n0"]), (4, ["n0", "n0", "n1", "n1"]), (5, ["n0", "n1", "n0", "n1", "n0"])]
)
def test_column_sde_shared_by_the_ranks_of_a_node_keeps_the_bits_of_the_per_rank_contraction(
    auto, symmetric, size, hostnames, monkeypatch
):
    """Node ranks sharing every column's unfold, transform and contraction by real-space rows give the per-rank bits."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernel, giwk = _column_sde_setup(auto)
    per_rank = _run_column_sde_parallel(size, kernel, giwk, hostnames=hostnames, symmetric=symmetric)
    shared = _run_column_sde_parallel(size, kernel, giwk, hostnames=hostnames, symmetric=symmetric, node=True)
    assert np.array_equal(shared, per_rank)


@pytest.mark.parametrize("chunk_bytes, batch_bytes", [(1, 1), (2**40, 2**40)])
def test_column_sde_shared_by_node_ranks_keeps_the_bits_in_single_task_rounds_and_wide_unfold_batches(
    chunk_bytes, batch_bytes, monkeypatch
):
    """The node-shared contraction keeps the per-rank bits with one-task rounds and with many-column unfold batches."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(memory_estimator, "SDE_UNFOLD_BATCH_BYTES", batch_bytes)
    kernel, giwk = _column_sde_setup(True)
    hosts = ["n0", "n0", "n1", "n1"]
    per_rank = _run_column_sde_parallel(4, kernel, giwk, chunk_bytes=chunk_bytes, hostnames=hosts)
    shared = _run_column_sde_parallel(4, kernel, giwk, chunk_bytes=chunk_bytes, hostnames=hosts, node=True)
    assert np.array_equal(shared, per_rank)


@pytest.mark.parametrize("symmetric", [False, True])
def test_column_sde_shared_by_node_ranks_on_the_last_pairs_orbital_blocks_keeps_the_per_rank_bits(
    symmetric, monkeypatch
):
    """A kernel carried on the orbital blocks of its last pair gives the per-rank bits when shared by node ranks."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    dense, giwk = _point_group_sde_setup("square")
    kernel = (dense * np.eye(2)[None, None, None, :, :, None, None]).astype(dense.dtype)
    hosts = ["n0", "n0", "n0"]
    per_rank = _run_column_sde_parallel(3, kernel, giwk, hostnames=hosts, symmetric=symmetric)
    shared = _run_column_sde_parallel(3, kernel, giwk, hostnames=hosts, symmetric=symmetric, node=True)
    assert np.array_equal(shared, per_rank)


def test_column_sde_shared_by_node_ranks_with_more_ranks_than_tasks_keeps_the_per_rank_bits(monkeypatch):
    """Node ranks without tasks of their own still share the columns of the node and keep the per-rank bits."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernel, giwk = _column_sde_setup(True, niw=1, niv=1)
    hosts = ["n0"] * 4 + ["n1"] * 3
    per_rank = _run_column_sde_parallel(7, kernel, giwk, hostnames=hosts)
    assert np.array_equal(_run_column_sde_parallel(7, kernel, giwk, hostnames=hosts, node=True), per_rank)


def test_column_sde_ranks_of_a_node_unfold_their_rows_into_one_shared_column_buffer(monkeypatch):
    """Every rank of a node unfolds its own rows of each column into the one buffer the node shares."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernel, giwk = _column_sde_setup(True)
    calls, unfold = [], FourPoint.map_to_full_bz
    monkeypatch.setattr(
        FourPoint,
        "map_to_full_bz",
        lambda self, *a, **k: calls.append((k["out"].__array_interface__["data"][0], k["rows"]))
        or unfold(self, *a, **k),
    )
    _run_column_sde_parallel(2, kernel, giwk, hostnames=["n0", "n0"], node=True)
    n_r = config.lattice.k_grid.nk_tot
    assert len({address for address, _ in calls}) == 1
    assert {rows for _, rows in calls} == {slice(0, n_r // 2), slice(n_r // 2, n_r)}


def test_build_rspace_giwk_window_is_the_frequency_first_transform_in_one_buffer_per_node(monkeypatch):
    """Every rank of a node maps one shared buffer holding the momentum FFT of G in frequency-first layout."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    _, giwk = _column_sde_setup(False)
    nb, n_r = config.sys.n_bands, config.lattice.k_grid.nk_tot
    expected = np.moveaxis(giwk.fft().mat.reshape(n_r, nb, nb, -1), -1, 0)

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        g_r, win = sde_kernels.build_rspace_giwk_window(giwk, node_comm)
        res = (g_r.copy(), g_r.__array_interface__["data"][0], g_r.flags["C_CONTIGUOUS"])
        g_r = None
        mpi_utils.free_shared_window(win, node_comm)
        return res

    _, res = run_parallel(2, fn, hostnames=["n0", "n0"])
    assert all(np.array_equal(r[0], expected) and r[2] for r in res)
    assert res[0][1] == res[1][1]


def _stream_setup(auto, nk=(4, 4, 2), o=2, niw=6, niv=2, dtype=np.complex64, symmetric=True):
    """Configures the grid and returns three kernels (K, dK_0, dK_1) and three Green's functions (G, dG_0, dG_1)."""
    _, giwk = _column_sde_setup(auto, nk=nk, o=o, niw=niw, niv=niv)
    if not symmetric:
        config.lattice.k_grid = bz.KGrid(nk, symmetries=[])
    rng = np.random.default_rng(5)
    shape = (config.lattice.k_grid.nk_irr, o, o, o, o, niw + 1, 2 * niv)
    kernels = [rng.standard_normal(shape) + 1j * rng.standard_normal(shape) for _ in range(3)]
    g_mats = [giwk.mat] + [rng.standard_normal(giwk.mat.shape) + 1j * rng.standard_normal(giwk.mat.shape) for _ in "ab"]
    return [k.astype(dtype) for k in kernels], [g.astype(dtype) for g in g_mats]


_STREAM_TERMS = [(0, 0, 1), (0, 1, 2), (1, 0, 0), (2, 1, 0)]


def _windows(width):
    """The stored bosonic windows of the given width over the configured box, the last one ragged."""
    niw = config.box.niw_core
    return [(w0, min(niw + 1, w0 + width)) for w0 in range(0, niw + 1, width)]


def _stream_parallel(size, kernels, g_mats, windows, terms=_STREAM_TERMS, chunk_bytes=None):
    """Returns rank 0's outputs of the grouped contraction of (kernel, output, Green's function) index terms."""
    nk, n_out = config.lattice.nk, 1 + max(t[1] for t in terms)

    def fn(comm, rank):
        d_irr = mpi_utils.MpiDistributor(ntasks=config.lattice.k_grid.nk_irr, comm=comm)
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        giwks = [GreensFunction(g.copy(), calc_filling=False, nk=nk, beta=config.sys.beta) for g in g_mats]
        g_rs = [sde_kernels.build_rspace_giwk_window(g, node_comm) for g in giwks]
        stream = sde_kernels.ColumnSdeStream(d_irr, n_out, kernels[0].dtype, chunk_bytes, by_frequency=True)
        for w0, w1 in windows:
            group = [
                FourPoint(k[d_irr.my_slice][..., w0:w1, :].copy(), SpinChannel.NONE, nk, 1, 1, False, True, True)
                for k in kernels
            ]
            stream.add_group((w0, w1), group, [(i, j, g_rs[g][0], giwks[g].niv) for i, j, g in terms])
        outs = [stream.finish(j) for j in range(n_out)]
        wins, g_rs = [win for _, win in g_rs], None
        for win in wins:
            mpi_utils.free_shared_window(win, node_comm)
        return None if rank else [out.mat.copy() for out in outs]

    _, res = run_parallel(size, fn, hostnames=["n0"] * size)
    assert all(r is None for r in res[1:])
    return res[0]


def _two_column_sde_sums(size, kernels, g_mats):
    """Two run_column_sde calls per output: the contraction of K with dG_j plus that of dK_j with G."""
    nk = config.lattice.nk
    giwks = [GreensFunction(g.copy(), calc_filling=False, nk=nk, beta=config.sys.beta) for g in g_mats]
    return [
        _run_column_sde_parallel(size, kernels[0], giwks[1 + j])
        + _run_column_sde_parallel(size, kernels[1 + j], giwks[0])
        for j in range(2)
    ]


def _hand_folded_column_sde(kernels, g_mats, terms, blocks):
    """One-rank fold: per block of every v its terms summed in w, kernel and term order, then the blocks in order."""
    k_grid, nk = config.lattice.k_grid, config.lattice.nk
    niv, nb, n_r = config.box.niv_core, config.sys.n_bands, k_grid.nk_tot
    giwks = [GreensFunction(g.copy(), calc_filling=False, nk=nk, beta=config.sys.beta) for g in g_mats]
    g_rs = [np.ascontiguousarray(np.moveaxis(g.fft().mat.reshape(n_r, nb, nb, -1), -1, 0)) for g in giwks]
    outs = np.zeros((1 + max(t[1] for t in terms), niv, n_r, nb, nb), dtype=kernels[0].dtype)
    for v in range(niv):
        for b, (negative, ws) in enumerate(blocks):
            partial = np.zeros((len(outs), n_r, nb, nb), dtype=outs.dtype)
            for w in ws:
                for i, kern in enumerate(kernels):
                    src = kern[..., w, niv - 1 - v if negative else niv + v][..., None].copy()
                    col = FourPoint(src, SpinChannel.NONE, nk, 1, 0, False, True, True)
                    col = col.map_to_full_bz(k_grid, out=np.empty((n_r, nb, nb, nb, nb, 1), outs.dtype))
                    col = col.fft(copy=False, axes=(2, 1, 0))
                    k_mat = (col.conj(copy=False) if negative else col).mat[..., 0]
                    for _, j, g in (t for t in terms if t[0] == i):
                        g_slab = g_rs[g][giwks[g].niv + (w if negative else -w) + v]
                        partial[j] += np.einsum("Rad,Raijd->Rij", g_slab, k_mat, optimize=["einsum_path", (0, 1)])
            partial *= -0.5 / config.sys.beta / n_r
            outs[:, v] = partial if b == 0 else outs[:, v] + partial
    return [np.moveaxis(out, 0, -1) for out in outs]


@pytest.mark.parametrize("by_frequency", [False, True])
@pytest.mark.parametrize("auto", [False, True])
def test_column_sde_fold_matches_the_hand_folded_blocks_of_its_schedule(by_frequency, auto, monkeypatch):
    """One rank folds every v's block sums in schedule order: the loop's blocks of four, the stream's single w."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(memory_estimator, "SDE_UNFOLD_BATCH_BYTES", 1)
    kernels, g_mats = _stream_setup(auto)
    blocks = memory_estimator.column_sde_schedule(config.box.niw_core, config.box.niv_core, 1, by_frequency)[0]
    if by_frequency:
        got = _stream_parallel(1, kernels, g_mats, _windows(2))
        ref = _hand_folded_column_sde(kernels, g_mats, _STREAM_TERMS, blocks)
        assert all(np.array_equal(a, b) for a, b in zip(got, ref))
    else:
        giwk = GreensFunction(g_mats[0].copy(), calc_filling=False, nk=config.lattice.nk, beta=config.sys.beta)
        ref = _hand_folded_column_sde(kernels[:1], g_mats[:1], [(0, 0, 0)], blocks)[0]
        assert np.array_equal(_run_column_sde_parallel(1, kernels[0], giwk), ref)


@pytest.mark.parametrize("o, symmetric", [(1, True), (2, True), (2, False)])
@pytest.mark.parametrize("size", [1, 2])
def test_column_sde_stream_is_bit_invariant_under_the_group_size_the_round_budget_and_the_output_count(
    size, o, symmetric, monkeypatch
):
    """With one-column unfold batches, groups of one, three or all w, one-task rounds and one output agree bitwise."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(memory_estimator, "SDE_UNFOLD_BATCH_BYTES", 1)
    kernels, g_mats = _stream_setup(auto=symmetric, o=o, symmetric=symmetric)
    whole = _stream_parallel(size, kernels, g_mats, _windows(config.box.niw_core + 1), chunk_bytes=2**40)
    for width, chunk_bytes in ((1, 1), (3, None), (1, 2**40)):
        got = _stream_parallel(size, kernels, g_mats, _windows(width), chunk_bytes=chunk_bytes)
        assert all(np.array_equal(a, b) for a, b in zip(got, whole))
    alone = _stream_parallel(size, kernels[:2], g_mats[:2], _windows(3), terms=[(0, 0, 1), (1, 0, 0)])
    assert np.array_equal(alone[0], whole[0])


@pytest.mark.parametrize("size", [1, 2])
def test_column_sde_stream_batches_agree_with_one_column_unfold_batches_within_ten_times_the_floor(size, monkeypatch):
    """The stream's batched unfold agrees with one-column batches to ten times the floating-point floor."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernels, g_mats = _stream_setup(True)
    batched = _stream_parallel(size, kernels, g_mats, _windows(3))
    monkeypatch.setattr(memory_estimator, "SDE_UNFOLD_BATCH_BYTES", 1)
    single = _stream_parallel(size, kernels, g_mats, _windows(3))
    assert all(np.allclose(a, b, rtol=0, atol=ten_times_the_floor(b)) for a, b in zip(batched, single))


@pytest.mark.parametrize("size", [1, 3])
def test_column_sde_stream_matches_two_column_sde_calls_within_ten_times_the_single_precision_error(size, monkeypatch):
    """The c64 stream differs from two run_column_sde contractions by at most 10x their own distance to c128."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernels, g_mats = _stream_setup(True)
    got = _stream_parallel(size, kernels, g_mats, _windows(2))
    today = _two_column_sde_sums(size, kernels, g_mats)
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    exact = _two_column_sde_sums(
        size, [k.astype(np.complex128) for k in kernels], [g.astype(np.complex128) for g in g_mats]
    )
    for a, b, c in zip(got, today, exact):
        assert np.allclose(a, b, rtol=0, atol=10 * np.abs(b - c).max())


@pytest.mark.parametrize("size", [1, 3])
def test_column_sde_stream_in_double_precision_matches_two_column_sde_calls_to_rounding(size, monkeypatch):
    """In c128 the stream agrees with two run_column_sde contractions to 1e-13 of the largest entry."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr("dgamore.n_point_base.DTYPE", np.complex128)
    kernels, g_mats = _stream_setup(True, dtype=np.complex128)
    got = _stream_parallel(size, kernels, g_mats, _windows(3))
    for a, b in zip(got, _two_column_sde_sums(size, kernels, g_mats)):
        assert np.allclose(a, b, rtol=0, atol=1e-13 * np.abs(b).max())


@pytest.mark.parametrize("size", [5, 7])
def test_column_sde_stream_with_more_ranks_than_tasks_matches_one_rank(size, monkeypatch):
    """Ranks without tasks or irreducible momenta join every group's transposes and the reduction."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernels, g_mats = _stream_setup(True, nk=(2, 2, 1), niw=1, niv=1)
    one = _stream_parallel(1, kernels, g_mats, _windows(1))
    got = _stream_parallel(size, kernels, g_mats, _windows(1))
    assert all(np.allclose(a, b, atol=1e-5) for a, b in zip(got, one))


def test_column_sde_stream_single_rank_mock_path_equals_the_fake_mpi_run(monkeypatch):
    """The single-rank mock communicator (no messages, private windows) gives the fake one-rank result exactly."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernels, g_mats = _stream_setup(False)
    nk, comm = config.lattice.nk, create_comm_mock()
    d_irr = mpi_utils.MpiDistributor(ntasks=config.lattice.k_grid.nk_irr, comm=comm)
    giwks = [GreensFunction(g.copy(), calc_filling=False, nk=nk, beta=config.sys.beta) for g in g_mats]
    g_rs = [sde_kernels.build_rspace_giwk_window(g, comm)[0] for g in giwks]
    stream = sde_kernels.ColumnSdeStream(d_irr, 2, kernels[0].dtype, by_frequency=True)
    for w0, w1 in _windows(2):
        group = [FourPoint(k[..., w0:w1, :].copy(), SpinChannel.NONE, nk, 1, 1, False, True, True) for k in kernels]
        stream.add_group((w0, w1), group, [(i, j, g_rs[g], giwks[g].niv) for i, j, g in _STREAM_TERMS])
    got = [stream.finish(j).mat for j in range(2)]
    assert all(np.array_equal(a, b) for a, b in zip(got, _stream_parallel(1, kernels, g_mats, _windows(2))))


def test_column_sde_stream_rejects_windows_out_of_order_past_the_range_or_unfinished(monkeypatch):
    """Skipped, empty or overlong windows, a wrong kernel width, part of the loop's range and an early finish raise."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernels, _ = _stream_setup(False, niw=3)
    nk, comm = config.lattice.nk, create_comm_mock()
    d_irr = mpi_utils.MpiDistributor(ntasks=config.lattice.k_grid.nk_irr, comm=comm)

    def group(w0, w1):
        """The kernel K of the window as a FourPoint."""
        return [FourPoint(kernels[0][..., w0:w1, :].copy(), SpinChannel.NONE, nk, 1, 1, False, True, True)]

    stream = sde_kernels.ColumnSdeStream(d_irr, 1, kernels[0].dtype, by_frequency=True)
    for window, kernel in (((1, 2), group(1, 2)), ((0, 0), group(0, 0)), ((0, 5), group(0, 4)), ((0, 2), group(0, 3))):
        with pytest.raises(ValueError):
            stream.add_group(window, kernel, [])
    with pytest.raises(ValueError):
        stream.finish(0)
    with pytest.raises(ValueError):
        sde_kernels.ColumnSdeStream(d_irr, 1, kernels[0].dtype).add_group((0, 2), group(0, 2), [])


def test_column_sde_stream_bytes_bound_the_traced_peak_of_a_one_rank_stream(monkeypatch):
    """The carried slabs and one group's modeled transient cover the traced peak of one-task rounds."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernels, g_mats = _stream_setup(False, nk=(24, 24, 4), niw=7, niv=2)
    grid, nk, nb = config.lattice.k_grid, config.lattice.nk, config.sys.n_bands
    groups = {
        w: [FourPoint(k[..., w[0] : w[1], :].copy(), SpinChannel.NONE, nk, 1, 1, False, True, True) for k in kernels]
        for w in _windows(3)
    }

    def fn(comm, rank):
        d_irr = mpi_utils.MpiDistributor(ntasks=grid.nk_irr, comm=comm)
        giwks = [GreensFunction(g.copy(), calc_filling=False, nk=nk, beta=config.sys.beta) for g in g_mats]
        g_rs = [sde_kernels.build_rspace_giwk_window(g, comm)[0] for g in giwks]
        terms = [(i, j, g_rs[g], giwks[g].niv) for i, j, g in _STREAM_TERMS]

        def stream():
            s = sde_kernels.ColumnSdeStream(d_irr, 2, kernels[0].dtype, chunk_bytes=1, by_frequency=True)
            for window, group in groups.items():
                s.add_group(window, group, terms)
            return s

        stream()  # loads the transform's plans and modules before the trace
        return traced_peak(stream)[1]

    _, (peak,) = run_parallel(1, fn)
    carried, transient = memory_estimator.column_sde_stream_bytes(
        grid.nk_irr, grid.nk_tot, nb, 7, 2, 1, grid.nk_irr, 3, 2, 1
    )
    assert carried + 2 * memory_estimator.DTYPE_BYTES * grid.nk_tot * nb**4 < peak <= carried + transient


def test_sde_chunk_budget_is_the_job_wide_minimum(monkeypatch):
    """Every rank gets the smallest node budget, so all ranks walk the same collective chunk schedule."""
    monkeypatch.setattr(mpi_utils, "job_memory_total", lambda: 2**40)
    node_sizes = (8, 64, 512)  # per-node budgets: capped at 4 GiB, 2 GiB, floored at 256 MiB

    def fn(comm, rank):
        return sde_kernels.sde_chunk_budget(comm, SimpleNamespace(size=node_sizes[rank]))

    _, budgets = run_parallel(3, fn)
    assert budgets == [memory_estimator.SLICE_CHUNK_BYTES] * 3


@pytest.mark.parametrize(
    "size, symmetries",
    [
        (2, bz.two_dimensional_square_symmetries()),
        (5, bz.two_dimensional_square_symmetries()),
        (2, [bz.KnownSymmetries.X_INV, bz.KnownSymmetries.X_Y_SYM, bz.KnownSymmetries.Y_INV]),
        (5, [bz.KnownSymmetries.X_INV, bz.KnownSymmetries.X_Y_SYM, bz.KnownSymmetries.Y_INV]),
    ],
)
def test_interpolate_sigma_unfolds_distributed_pole_fits_to_the_full_bz(monkeypatch, size, symmetries):
    """interpolate_sigma fits the flagged irreducible momenta across ranks and unfolds them to the full BZ on rank 0."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    config.logger = MagicMock()
    beta, x, hartree, niv = 10.0, -0.3, 1.5, 200
    config.lattice.nk = (4, 4, 1)
    config.lattice.k_grid = bz.KGrid(config.lattice.nk, symmetries=symmetries)
    kx, ky = np.meshgrid(2 * np.pi * np.arange(4) / 4, 2 * np.pi * np.arange(4) / 4, indexing="ij")
    # square-symmetric pole weight, negative (non-causal, hence flagged) around the M point only
    weight = (0.3 * (np.cos(kx) + np.cos(ky)) - 0.2)[..., None, None, None, None]
    vn = MFHelper.vn(niv, beta)
    sigma = SelfEnergy(hartree + weight / (1j * vn - x), nk=(4, 4, 1), has_compressed_q_dimension=False, beta=beta)
    patch_mini_pole_with_exact_single_pole_fit(monkeypatch, x)
    monkeypatch.setattr(contextlib, "redirect_stdout", lambda target: contextlib.nullcontext())

    def fn(comm, rank):
        out = nonlocal_sde.interpolate_sigma(sigma.copy(), beta_target=2.0 * beta, niv_target=niv, comm=comm)
        return None if out is None else out.mat

    _, results = run_parallel(size, fn)
    single = nonlocal_sde.interpolate_sigma(sigma, 2.0 * beta, niv, create_comm_mock()).mat

    target_vn = MFHelper.vn(niv, 2.0 * beta)
    inner = np.abs(target_vn) < vn[niv]
    flagged = sigma.pole_fit_mask().reshape(4, 4, 1)
    expected_inner = hartree + weight / (1j * target_vn[inner] - x)
    plain = sigma.interpolate(2.0 * beta, niv).mat
    assert 0 < flagged.sum() < flagged.size
    assert all(r is None for r in results[1:])
    assert np.array_equal(results[0], single)
    assert np.allclose(results[0][flagged][..., inner], expected_inner[flagged], atol=1e-5)
    assert np.allclose(results[0][~flagged][..., inner], plain[~flagged][..., inner])
    assert np.allclose(results[0][..., ~inner], plain[..., ~inner])


@pytest.mark.parametrize("size", [2, 3, 5])
def test_interpolate_sigma_spreads_the_regridding_over_the_ranks(monkeypatch, size):
    """Every rank re-grids its share of the irreducible zone, and rank 0 unfolds the bits of the one-rank result."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    config.lattice.nk = (4, 4, 1)
    config.lattice.k_grid = grid = bz.KGrid(config.lattice.nk, symmetries=bz.two_dimensional_square_symmetries())
    vn = MFHelper.vn(6, 1.0)
    signal = 1.0 - 1j * np.sign(vn) * (0.1 + 0.2 * np.abs(vn))
    weight = 1.0 + np.arange(16.0).reshape(4, 4, 1, 1, 1, 1)
    sigma = SelfEnergy(weight * signal, nk=(4, 4, 1), beta=1.0)
    irr = sigma.reduce_q(grid.get_irrq_list())
    expected = irr.interpolate(2.0, 6).map_to_full_bz(grid).decompress_q_dimension().mat
    regridded, regrid = [], SelfEnergy.interpolate
    monkeypatch.setattr(
        SelfEnergy, "interpolate", lambda self, *a, **kw: regridded.append(self.mat.shape[0]) or regrid(self, *a, **kw)
    )

    def fn(comm, rank):
        out = nonlocal_sde.interpolate_sigma(sigma.copy(), beta_target=2.0, niv_target=6, comm=comm)
        return None if out is None else out.mat

    full, *others = run_parallel(size, fn)[1]
    assert others == [None] * (size - 1) and np.array_equal(full, expected)
    assert len(regridded) == size and max(regridded) < grid.nk_irr and sum(regridded) == grid.nk_irr


def test_interpolate_sigma_without_flagged_momenta_equals_the_plain_interpolation():
    """interpolate_sigma returns the plain interpolation when no momentum needs a pole fit."""
    config.lattice.nk = (2, 2, 1)
    config.lattice.k_grid = bz.KGrid(config.lattice.nk, symmetries=bz.two_dimensional_square_symmetries())
    vn = MFHelper.vn(6, 1.0)
    signal = 1.0 - 1j * np.sign(vn) * (0.1 + 0.2 * np.abs(vn))
    sigma = SelfEnergy(np.broadcast_to(signal, (2, 2, 1, 1, 1, vn.size)).copy(), nk=(2, 2, 1), beta=1.0)

    result = nonlocal_sde.interpolate_sigma(sigma, beta_target=2.0, niv_target=6, comm=create_comm_mock())

    assert not sigma.pole_fit_mask().any()
    assert np.array_equal(result.mat, sigma.interpolate(2.0, 6).mat)


def _grid_config(nk=(2, 2, 1), niv_core=4, beta=10.0):
    """Sets the target grid the expander reads from the config."""
    config.lattice.k_grid = bz.KGrid(nk, symmetries=[])
    config.box.niv_core = niv_core
    config.sys.beta = beta
    config.sys.n_bands = 1


def _grid_state(shape, beta):
    """A carried spectrum's grid keys, for the grid the config holds."""
    grid = config.lattice.k_grid
    return dict(shape=np.array(shape), beta=np.float64(beta), irrk_ind=grid.irrk_ind, irrk_count=grid.irrk_count)


def test_jacobian_expander_is_the_identity_on_equal_grids():
    """Equal sector and temperature expand a stored column to the same real vector."""
    _grid_config()
    column = np.arange(2 * config.lattice.k_grid.nk_irr * 4, dtype=np.float32)
    out = nonlocal_sde._jacobian_expander(_grid_state([2, 2, 1, 1, 1, 8], 10.0))(column)
    assert out.dtype == np.float64 and np.array_equal(out, column)


def test_jacobian_expander_regrids_frequencies_and_zeroes_beyond_the_source_range():
    """A cooling step re-grids a linear column exactly onto the new frequencies and zeroes it above the source range."""
    _grid_config(nk=(1, 1, 1), niv_core=8, beta=20.0)
    vn_src, vn_tgt = MFHelper.vn(4, 10.0)[4:], MFHelper.vn(8, 20.0)[8:]
    weight = np.sqrt(2.0)
    column = to_vec((1.0 + 1j * vn_src) * weight).astype(np.float32)  # PCHIP reproduces a linear function exactly
    out = to_mat(nonlocal_sde._jacobian_expander(_grid_state([1, 1, 1, 1, 1, 8], 10.0))(column), (8,)) / weight
    inside = vn_tgt <= vn_src.max()
    assert np.allclose(out[inside], 1.0 + 1j * vn_tgt[inside], atol=1e-6)
    assert np.array_equal(out[~inside], np.zeros_like(out[~inside]))


def test_jacobian_expander_drops_the_vectors_of_another_sector(stab_logger):
    """Another grid or another symmetry reduction carries its eigenvalues without vectors."""
    _grid_config(nk=(4, 4, 1))
    reduced = bz.KGrid((4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    states = [
        _grid_state([2, 2, 1, 1, 1, 8], 10.0),
        {**_grid_state([4, 4, 1, 1, 1, 8], 10.0), "irrk_ind": reduced.irrk_ind, "irrk_count": reduced.irrk_count},
    ]
    for state in states:
        assert nonlocal_sde._jacobian_expander(state)(np.ones(16 * 8, dtype=np.complex64)).size == 0
    assert config.logger.warning.call_count == 2


def test_jacobian_expander_refuses_a_different_orbital_count(stab_logger):
    """A predecessor with another orbital count cannot be carried."""
    _grid_config()
    assert nonlocal_sde._jacobian_expander({"shape": np.array([2, 2, 1, 2, 2, 8]), "beta": np.float64(10.0)}) is None
    config.logger.warning.assert_called_once()


def test_carry_jacobian_spectrum_reads_the_predecessor_file(monkeypatch, tmp_path, stab_logger):
    """The predecessor's spectrum file is loaded, expanded and handed to the tracker with flips allowed."""
    config.self_consistency.previous_sc_path = str(tmp_path)
    state = {"converged": np.bool_(True), "lam_pi": np.zeros(0, dtype=np.complex128)}
    monkeypatch.setattr(nonlocal_sde.os.path, "isfile", lambda path: path.endswith(JACOBIAN_FILE))
    monkeypatch.setattr(nonlocal_sde, "load_spectrum", lambda path: state)
    monkeypatch.setattr(nonlocal_sde, "_jacobian_expander", lambda st: (lambda column: column))
    tracker = MagicMock()
    nonlocal_sde._carry_jacobian_spectrum(tracker, None)
    tracker.carry_in.assert_called_once()
    assert tracker.carry_in.call_args.kwargs["allow_flip"] is True
    assert tracker.carry_in.call_args.kwargs["beta"] == config.sys.beta
    config.logger.warning.assert_not_called()


def test_carry_jacobian_spectrum_warns_for_an_unconverged_predecessor_and_pauses_under_a_scaffold(
    monkeypatch, tmp_path, stab_logger
):
    """An unconverged predecessor is carried with a warning, and an active scaffold keeps the flip pending."""
    config.self_consistency.previous_sc_path = str(tmp_path)
    config.stabilization.use_chi_phys_restriction = True
    monkeypatch.setattr(nonlocal_sde.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(
        nonlocal_sde, "load_spectrum", lambda path: {"converged": np.bool_(False), "lam_pi": np.zeros(0, dtype=complex)}
    )
    monkeypatch.setattr(nonlocal_sde, "_jacobian_expander", lambda st: (lambda column: column))
    tracker = MagicMock()
    nonlocal_sde._carry_jacobian_spectrum(tracker, None)
    assert tracker.carry_in.call_args.kwargs["allow_flip"] is False
    config.logger.warning.assert_called_once()


def test_carry_jacobian_spectrum_skips_a_missing_file_and_a_refused_expansion(monkeypatch, tmp_path, stab_logger):
    """No file means nothing carried with an info line; a refused expander means nothing carried."""
    config.self_consistency.previous_sc_path = str(tmp_path)
    tracker = MagicMock()
    monkeypatch.setattr(nonlocal_sde.os.path, "isfile", lambda path: False)
    nonlocal_sde._carry_jacobian_spectrum(tracker, None)
    tracker.carry_in.assert_not_called()
    monkeypatch.setattr(nonlocal_sde.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(
        nonlocal_sde, "load_spectrum", lambda path: {"converged": np.bool_(True), "lam_pi": np.zeros(0, dtype=complex)}
    )
    monkeypatch.setattr(nonlocal_sde, "_jacobian_expander", lambda st: None)
    nonlocal_sde._carry_jacobian_spectrum(tracker, None)
    tracker.carry_in.assert_not_called()


def test_save_jacobian_spectrum_passes_the_window_shape_and_the_path(tmp_path):
    """The loop's writer hands the window shape, beta and the output path to the tracker's writer."""
    config.output.output_path = str(tmp_path)
    _grid_config(nk=(2, 2, 1), niv_core=3)
    tracker = MagicMock()
    width = TRACKER_PAIRS - 1
    rows = ([np.ones(width, dtype=np.complex128)], [np.zeros(width)], [0.4])
    nonlocal_sde._save_jacobian_spectrum(tracker, True, *rows)
    args, kwargs = tracker.save_spectrum.call_args
    traces = kwargs["traces"]
    assert args == (os.path.join(str(tmp_path), JACOBIAN_FILE), (2, 2, 1, 1, 1, 6), 10.0, True, DTYPE)
    assert set(traces) == {"eigenvalues", "eigenvalue_residuals", "damping", "irrk_ind", "irrk_count"}
    assert np.array_equal(traces["irrk_ind"], config.lattice.k_grid.irrk_ind)
    assert np.array_equal(traces["damping"], np.array([0.4]))
    assert traces["eigenvalues"].shape == (1, width) and traces["eigenvalue_residuals"].shape == (1, width)


def test_append_jacobian_eigenvalues_writes_nan_rows_without_an_estimate(monkeypatch, tmp_path):
    """The writer appends an all-nan row while the tracker produced no estimate, and the tracker's row otherwise."""
    config.output.output_path = str(tmp_path)
    rows_lam, rows_res, rows_damping = [], [], []
    tracker = MagicMock(estimated=False, p_eff=0.2)
    nonlocal_sde._append_jacobian_eigenvalues(tracker, rows_lam, rows_res, rows_damping)
    lam_known = np.array([2.0 + 1j, 1.5 - 0.5j, 0.5 + 0j, 0.2 + 0j, 0.1 - 0.1j, 0.1 + 0.1j])
    res_known = np.array([1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3])
    assert lam_known.size == TRACKER_PAIRS - 1
    tracker.estimated, tracker.p_eff = True, 0.1
    tracker.leading.return_value = (lam_known, res_known)
    nonlocal_sde._append_jacobian_eigenvalues(tracker, rows_lam, rows_res, rows_damping)
    saved = load_spectrum(os.path.join(config.output.output_path, JACOBIAN_FILE))
    lam_rows, res_rows = saved["eigenvalues"], saved["eigenvalue_residuals"]
    assert np.isnan(lam_rows[0]).all() and np.isnan(res_rows[0]).all()
    assert np.array_equal(lam_rows[1], lam_known) and np.array_equal(res_rows[1], res_known)
    assert np.array_equal(saved["damping"], np.array([0.2, 0.1]))
    assert set(saved) == {"eigenvalues", "eigenvalue_residuals", "damping"}
    assert os.listdir(tmp_path) == [JACOBIAN_FILE]


def test_append_jacobian_eigenvalues_keeps_the_previous_file_when_the_write_fails(monkeypatch, tmp_path):
    """A write that dies midway leaves the previous jacobian.npz readable, since the file is renamed into place."""
    config.output.output_path = str(tmp_path)
    tracker = MagicMock(estimated=False, p_eff=0.3)
    rows = ([], [], [])
    nonlocal_sde._append_jacobian_eigenvalues(tracker, *rows)

    def truncated_write(handle, **arrays):
        handle.write(b"PK")
        raise OSError("disk quota exceeded")

    monkeypatch.setattr(np, "savez", truncated_write)
    with pytest.raises(OSError):
        nonlocal_sde._append_jacobian_eigenvalues(tracker, *rows)
    assert np.array_equal(load_spectrum(str(tmp_path / JACOBIAN_FILE))["damping"], np.array([0.3]))


@pytest.mark.parametrize("content", [b"", b"PK\x03\x04 truncated"])
def test_carry_jacobian_spectrum_warns_and_carries_nothing_from_an_unreadable_file(tmp_path, stab_logger, content):
    """An empty or truncated jacobian.npz of the predecessor is warned about and carried as nothing."""
    config.self_consistency.previous_sc_path = str(tmp_path)
    (tmp_path / JACOBIAN_FILE).write_bytes(content)
    tracker = MagicMock()
    nonlocal_sde._carry_jacobian_spectrum(tracker, None)
    tracker.carry_in.assert_not_called()
    assert "could not be read" in config.logger.warning.call_args.args[0]


@pytest.mark.parametrize("epsilon, converged", [(0.0, False), (1e-3, True)], ids=["unconverged", "converged"])
def test_loop_writes_the_spectrum_file_at_the_end(monkeypatch, tmp_path, epsilon, converged):
    """With the flag on, the loop ends by saving the tracker's spectrum, flagged converged only if it converged."""
    config.stabilization.use_jacobian_stabilization = True
    saved = []
    # epsilon=0.0 forces non-convergence: a zero step residual is not below zero, so the identity map cannot converge
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=2, epsilon=epsilon)
    monkeypatch.setattr(
        nonlocal_sde, "_save_jacobian_spectrum", lambda tracker, converged, *rows: saved.append(converged)
    )
    run()
    assert saved == [converged]


def test_loop_writes_the_eigenvalue_rows_every_iteration(monkeypatch, tmp_path):
    """With the flag on, the loop calls the per-iteration eigenvalue writer once for every iteration."""
    config.stabilization.use_jacobian_stabilization = True
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=2)
    append = MagicMock()
    monkeypatch.setattr(nonlocal_sde, "_append_jacobian_eigenvalues", append)
    monkeypatch.setattr(nonlocal_sde, "_save_jacobian_spectrum", lambda tracker, converged, *rows: None)
    run()
    assert append.call_count == 2


def test_loop_marks_a_scaffolded_phase_exit_as_not_converged(monkeypatch, tmp_path):
    """A restriction released on the final iteration exits without the pure branch, so the saved flag is False."""
    config.stabilization.use_jacobian_stabilization = True
    config.stabilization.use_chi_phys_restriction = True
    saved = []
    # relaxed threshold (10x epsilon) plus a zero step residual converges the identity map on the last iteration
    run, _, logger = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=2)
    monkeypatch.setattr(
        nonlocal_sde, "_save_jacobian_spectrum", lambda tracker, converged, *rows: saved.append(converged)
    )
    run()
    assert any("no unrestricted iterations remain" in str(c.args[0]) for c in logger.warning.call_args_list)
    assert saved == [False]


@pytest.mark.parametrize("resumed", [False, True], ids=["fresh_start", "resumed"])
def test_loop_carries_the_spectrum_only_when_resuming(monkeypatch, tmp_path, resumed):
    """A run starting from a previous one asks for its spectrum before the first iteration, a fresh one never."""
    config.stabilization.use_jacobian_stabilization = True
    carried = []
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=1)
    if resumed:  # previous_sc_path stays empty: the warm-start flag is what triggers the carry-over
        monkeypatch.setattr(nonlocal_sde, "get_starting_sigma", lambda sigma: (sigma, 5, True))
        monkeypatch.setattr(nonlocal_sde, "_init_mu_history", lambda warm_start: [0.5])
    monkeypatch.setattr(nonlocal_sde, "_carry_jacobian_spectrum", lambda tracker, annealer: carried.append(tracker))
    monkeypatch.setattr(nonlocal_sde, "_save_jacobian_spectrum", lambda tracker, converged, *rows: None)
    run()
    assert len(carried) == int(resumed) and all(isinstance(t, nonlocal_sde.JacobianTracker) for t in carried)


def _fake_previous_run(monkeypatch, tmp_path, iterate_iters, niv=4, subfolder=True, run_folder_iters=()):
    """Fakes the raw per-iteration sigma files of a previous run through glob and np.load; returns a default sigma."""
    folder = os.path.join(str(tmp_path), config.self_consistency.sigma_iterates_subfolder_name if subfolder else "")
    files = {os.path.join(folder, f"sigma_dga_iteration_{it}.npy"): it for it in iterate_iters}
    files.update({os.path.join(str(tmp_path), f"sigma_dga_iteration_{it}.npy"): it for it in run_folder_iters})
    monkeypatch.setattr(nonlocal_sde.glob, "glob", lambda pattern: [f for f in files if fnmatch.fnmatch(f, pattern)])
    monkeypatch.setattr(np, "load", lambda f: np.full((1, 1, 1, 1, 1, 2 * niv), files[f], dtype=np.complex64))
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    config.self_consistency.previous_sc_path = str(tmp_path)
    config.self_consistency.use_interpolated_sigma = False
    config.self_consistency.mixing_history_length = 2
    config.box.niv_core = 2
    config.lattice.k_grid = bz.KGrid((1, 1, 1), symmetries=[])
    config.sys.beta = 10.0
    return SelfEnergy(np.zeros((1, 1, 1, 1, 1, 8), dtype=np.complex64), (1, 1, 1), beta=10.0)


def test_loop_saves_the_raw_proposal_only_with_jacobian_stabilization(monkeypatch, tmp_path):
    """The un-mixed proposal lands next to the mixed iterate in the iterates subfolder only with the tracking on."""
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=2)
    save = MagicMock()
    monkeypatch.setattr(SelfEnergy, "save", save)
    monkeypatch.setattr(nonlocal_sde, "_save_jacobian_spectrum", lambda tracker, converged, *rows: None)
    run()
    untracked = [call.kwargs["name"] for call in save.call_args_list]
    save.reset_mock()
    config.stabilization.use_jacobian_stabilization = True
    run()
    tracked = [call.kwargs["name"] for call in save.call_args_list]
    assert "sigma_dga_iteration_1" in untracked and "sigma_dga_proposal_iteration_1" not in untracked
    assert "sigma_dga_iteration_1" in tracked and "sigma_dga_proposal_iteration_1" in tracked
    iterates = [call for call in save.call_args_list if call.kwargs["name"] != "sigma_dga"]
    assert all(call.kwargs["output_dir"] == config.output.sigma_iterates_path for call in iterates)


@pytest.mark.parametrize("save_iterates", [True, False])
def test_loop_prunes_the_iterates_outside_the_mixing_history_without_save_sigma_iterates(
    monkeypatch, tmp_path, save_iterates
):
    """Without save_sigma_iterates the last mixing_history_length + 1 iterates stay during the loop, none after it."""
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=5, epsilon=0.0)
    config.self_consistency.mixing_history_length = 2
    config.self_consistency.save_sigma_iterates = save_iterates
    prune = MagicMock()
    monkeypatch.setattr(nonlocal_sde, "_prune_sigma_iterates", prune)
    monkeypatch.setattr(os, "replace", MagicMock())  # conftest stubs np.save out, so no iterate is there to move
    run()
    assert [call.args[0] for call in prune.call_args_list] == ([] if save_iterates else [-1, 0, 1, 2, 3, 6])


@pytest.mark.parametrize("save_iterates", [True, False])
def test_finished_loop_leaves_the_iterates_only_with_save_sigma_iterates(monkeypatch, tmp_path, save_iterates):
    """A finished run writes sigma_dga.npy, its last iterate, and keeps every iterate with save_sigma_iterates;
    without it no iterate and no Sigma_Iterates folder remain."""
    step = _affine_core_step(_STABLE_GAINS)
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, step, max_iter=4, epsilon=0.0)
    config.self_consistency.mixing_history_length = 2
    config.self_consistency.save_sigma_iterates = save_iterates
    monkeypatch.setattr(np, "save", lambda path, arr, **kwargs: _write_npy(path, arr))  # conftest stubs both out
    monkeypatch.setattr(os, "remove", os.unlink)
    folder = tmp_path / config.self_consistency.sigma_iterates_subfolder_name
    folder.mkdir()
    sigma = run()
    final = np.load(tmp_path / "sigma_dga.npy")
    assert np.array_equal(final.reshape(sigma.mat.shape), sigma.mat)
    if save_iterates:
        assert sorted(os.listdir(folder)) == [f"sigma_dga_iteration_{i}.npy" for i in range(1, 5)]
        assert np.array_equal(np.load(folder / "sigma_dga_iteration_4.npy"), final)
        assert not np.array_equal(np.load(folder / "sigma_dga_iteration_3.npy"), final)
    else:
        assert not folder.exists()


def test_finished_loop_moves_its_last_iterate_to_sigma_dga_without_save_sigma_iterates(monkeypatch, tmp_path):
    """Without save_sigma_iterates the file of the last iterate becomes sigma_dga.npy, which is not written again."""
    step = _affine_core_step(_STABLE_GAINS)
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, step, max_iter=3, epsilon=0.0)
    config.self_consistency.save_sigma_iterates = False
    written = []
    save = lambda path, arr, **kwargs: written.append(os.path.basename(path)) or _write_npy(path, arr)
    monkeypatch.setattr(np, "save", save)  # conftest stubs both out
    monkeypatch.setattr(os, "remove", os.unlink)
    (tmp_path / config.self_consistency.sigma_iterates_subfolder_name).mkdir()
    sigma = run()
    assert [name for name in written if "sigma_dga" in name] == [f"sigma_dga_iteration_{i}.npy" for i in (1, 2, 3)]
    assert np.array_equal(np.load(tmp_path / "sigma_dga.npy").reshape(sigma.mat.shape), sigma.mat)


def test_prune_sigma_iterates_deletes_the_iterates_and_proposals_before_the_kept_iteration(monkeypatch, tmp_path):
    """Every *_iteration_<i>.npy below keep_from goes; later iterations and other files stay."""
    monkeypatch.setattr(os, "remove", os.unlink)  # conftest stubs os.remove out
    config.output.sigma_iterates_path = str(tmp_path)
    names = [f"sigma_dga{p}_iteration_{i}.npy" for p in ("", "_proposal") for i in (1, 2, 10)] + ["sigma_dga.npy"]
    for name in names:
        (tmp_path / name).touch()
    nonlocal_sde._prune_sigma_iterates(2)
    assert sorted(os.listdir(tmp_path)) == sorted(n for n in names if "_iteration_1." not in n)


def test_loop_saves_the_core_window_of_the_proposal_as_the_map_returned_it(monkeypatch, tmp_path):
    """The saved proposal is the raw map output's core window, neither reflected nor mixed, unlike the next iterate."""
    run, _, _ = _affine_loop(monkeypatch, tmp_path, _STABLE_GAINS, max_iter=3, epsilon=0.0)
    proposal_map, mix = nonlocal_sde.calculate_sigma_proposal, mixing.apply_mixing_strategy
    save_iteration = nonlocal_sde._save_sigma_iteration
    produced, saved, mixed_in, mixed_out = [], [], [], []

    def proposal_spy(*args, **kwargs):
        proposal = proposal_map(*args, **kwargs)
        produced.append(proposal.core.mat.reshape(-1).copy())
        return proposal

    def save_spy(sigma, base_name, current_iter):
        if base_name == "sigma_dga_proposal":
            saved.append(sigma.mat.reshape(-1).copy())
        return save_iteration(sigma, base_name, current_iter)

    def mixing_spy(sigma_new, *args, **kwargs):
        mixed_in.append(sigma_new.mat.reshape(-1).copy())
        mixed = mix(sigma_new, *args, **kwargs)
        mixed_out.append(mixed.mat.reshape(-1).copy())
        return mixed

    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_proposal", proposal_spy)
    monkeypatch.setattr(nonlocal_sde, "_save_sigma_iteration", save_spy)
    monkeypatch.setattr(mixing, "apply_mixing_strategy", mixing_spy)
    reflect = MagicMock(side_effect=lambda proposal, iterate: np.zeros_like(proposal))
    monkeypatch.setattr(nonlocal_sde.JacobianTracker, "active", property(lambda self: True))
    monkeypatch.setattr(nonlocal_sde.JacobianTracker, "reflect", reflect)
    monkeypatch.setattr(nonlocal_sde, "_save_jacobian_spectrum", lambda tracker, converged, *rows: None)
    run()
    assert len(saved) == 3 and len(produced) == 3 and reflect.call_count == 3
    assert all(np.array_equal(s, p) for s, p in zip(saved, produced))
    assert all(np.array_equal(s, m) for s, m in zip(saved, mixed_in))
    assert not any(np.array_equal(s, m) for s, m in zip(saved, mixed_out))


def test_get_starting_sigma_reads_the_iterates_subfolder_before_the_run_folder(monkeypatch, tmp_path):
    """The highest iterate of the Sigma_Iterates subfolder is the primary read path; run-folder files never win."""
    default = _fake_previous_run(monkeypatch, tmp_path, [3, 9], run_folder_iters=(4, 12))
    sigma, starting_iter, _ = nonlocal_sde.get_starting_sigma(default)
    # the loaded array carries the iteration number of the file it came from
    assert starting_iter == 9
    assert np.array_equal(sigma.mat, np.full(sigma.mat.shape, 9.0, dtype=sigma.mat.dtype))


def test_get_starting_sigma_falls_back_to_files_in_the_run_folder(monkeypatch, tmp_path):
    """A run written before the Sigma_Iterates subfolder existed is still resumed from its run folder."""
    default = _fake_previous_run(monkeypatch, tmp_path, [2, 4], subfolder=False)
    assert nonlocal_sde.get_starting_sigma(default)[1] == 4


def test_get_starting_sigma_without_previous_run_returns_default(monkeypatch, tmp_path):
    """Without a usable previous run the DMFT self-energy starts the loop at iteration zero."""
    default = _fake_previous_run(monkeypatch, tmp_path, [])
    assert nonlocal_sde.get_starting_sigma(default) == (default, 0, False)


def test_loop_threads_one_persistent_lambda_dict_to_every_proposal(monkeypatch, tmp_path):
    """The per-iteration lambda correction gets one dict for the whole run, while the one-shot correction gets None."""
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=2, epsilon=0.0)
    fake, seen = nonlocal_sde.calculate_sigma_proposal, []

    def spy(*args, **kwargs):
        seen.append(kwargs["lambda_previous"])
        return fake(*args, **kwargs)

    monkeypatch.setattr(nonlocal_sde, "calculate_sigma_proposal", spy)
    config.stabilization.use_lambda_correction = True
    run()
    config.lambda_correction.perform_lambda_correction = True
    run()
    assert seen[0] == {} and seen[0] is seen[1]
    assert seen[2] is None and seen[3] is None


def _drifting_pairs(value: float, k: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Three (iterate, proposal) pairs of a (1, 1, 1, 1, 1, 2) window, lambda_Pi = value on the first coordinate."""
    pairs = linear_pairs(np.diag([1.0 - value, 0.5]), np.zeros(2), 0.07, 3, [4.0 * 0.7**k] * 2)
    return tuple([vector.reshape(1, 1, 1, 1, 1, 2) for vector in vectors] for vectors in pairs)


def _two_rung_state(lam_pi: complex) -> dict[str, np.ndarray]:
    """The beta = 20 spectrum file of one mode on the frequency-constant column, matched to 0.09 at beta = 15."""
    return {
        "lam_pi": np.array([lam_pi]),
        "res": np.zeros(1),
        "flip": np.zeros(1, dtype=bool),
        "predicted": np.zeros(1, dtype=bool),
        "stored": np.ones(1, dtype=bool),
        "lam_prev": np.array([0.09 + 0.0j]),
        "res_prev": np.zeros(1),
        "beta_prev": np.array([15.0]),
        "u_re": np.ones((8, 1), dtype=np.float32),
        "u_im": np.zeros((8, 1), dtype=np.float32),
        **_grid_state((1, 1, 1, 1, 1, 8), 20.0),
        "p_eff": np.float64(0.4),
        "converged": np.bool_(True),
        "exact": np.bool_(False),
    }


def test_a_carried_run_logs_the_cross_rung_pre_flip(tmp_path, stab_logger):
    """A predecessor file carrying two rungs of a falling mode makes the rung pre-flip it and log the prediction."""
    _grid_config(nk=(1, 1, 1), niv_core=4, beta=25.0)
    config.self_consistency.previous_sc_path = str(tmp_path)
    np.savez_compressed(str(tmp_path / JACOBIAN_FILE), **_two_rung_state(0.03 + 0.0j))
    tracker = JacobianTracker(0.4, logger=config.logger)
    nonlocal_sde._carry_jacobian_spectrum(tracker, None)
    assert tracker.q is not None and tracker.q.shape[1] == 1 and tracker._flip.tolist() == [True]
    assert any("cross-rung prediction" in str(c.args[0]) for c in config.logger.info.call_args_list)


@pytest.mark.parametrize("missing", ["exact", "lam_prev", "irrk_ind", "res", "converged", "stored", "u_re"])
def test_carry_jacobian_spectrum_leaves_the_tracker_untouched_by_a_file_without_a_key(tmp_path, stab_logger, missing):
    """A predecessor file lacking a key of the spectrum layout is warned about and changes nothing in the tracker."""
    _grid_config(nk=(1, 1, 1), niv_core=4, beta=25.0)
    config.self_consistency.previous_sc_path = str(tmp_path)
    state = _two_rung_state(0.03 + 0.5j)
    del state[missing]
    np.savez(str(tmp_path / JACOBIAN_FILE), **state)
    tracker = JacobianTracker(0.4, logger=config.logger)
    nonlocal_sde._carry_jacobian_spectrum(tracker, None)
    assert tracker.p_eff == 0.4 and tracker.last_lam_pi is None and not tracker.active
    assert f"lacks the key '{missing}'" in config.logger.warning.call_args.args[0]


def _constant_direction_pairs(value: float, k: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Three pairs of an eight-frequency window with lambda_Pi = value on the frequency-constant direction."""
    v = np.ones(8) / np.sqrt(8.0)
    gains = 0.5 * np.eye(8) + (0.5 - value) * np.outer(v, v)
    # symmetric in nu (frequency index 1 mirrors onto 6), as the windows the sector holds
    x = (4.0 * 0.7**k) * (v + 0.3 * (np.eye(8)[:, 1] + np.eye(8)[:, 6])).astype(np.complex128)
    pairs = linear_pairs(gains, np.zeros(8), 0.07, 3, x)
    return tuple([vector.reshape(1, 1, 1, 1, 1, 8) for vector in vectors] for vectors in pairs)


@pytest.mark.parametrize("sector, beta_second", [(False, 10.0), (True, 20.0)], ids=["same_grid", "cooling_rung"])
def test_the_predecessor_columns_reach_the_saved_spectrum_of_a_carried_run(tmp_path, stab_logger, sector, beta_second):
    """A carried run matches its vectors to the predecessor's columns, re-gridded on cooling, and writes lam_prev."""
    _grid_config(nk=(1, 1, 1), niv_core=4 if sector else 1, beta=10.0)
    pairs = _constant_direction_pairs if sector else _drifting_pairs
    maps = (lambda beta: tracker_sector_maps(config.lattice.k_grid, 4, 1, beta)) if sector else (lambda beta: ())
    config.self_consistency.previous_sc_path = str(tmp_path / "rung1")
    (tmp_path / "rung1").mkdir()
    (tmp_path / "rung2").mkdir()
    first = JacobianTracker(0.4, None, *maps(10.0))
    for k in range(2):
        first.update(*pairs(0.09, k))
    config.output.output_path = str(tmp_path / "rung1")
    nonlocal_sde._save_jacobian_spectrum(first, True, [], [], [])
    config.sys.beta = beta_second
    config.output.output_path = str(tmp_path / "rung2")
    second = JacobianTracker(0.4, config.logger, *maps(beta_second))
    nonlocal_sde._carry_jacobian_spectrum(second, None)
    for k in range(2):
        second.update(*pairs(0.03, k))
    nonlocal_sde._save_jacobian_spectrum(second, True, [], [], [])
    saved = load_spectrum(str(tmp_path / "rung2" / JACOBIAN_FILE))
    stored = saved["stored"]
    assert np.allclose(saved["lam_pi"][stored], [0.03], atol=1e-8)
    assert np.allclose(saved["lam_prev"][stored], [0.09], atol=1e-8) and saved["beta_prev"][stored][0] == 10.0
    if not sector:
        assert np.isnan(saved["lam_prev"][~stored]).all()


def test_carry_jacobian_spectrum_skips_an_unfinished_predecessor_file(tmp_path, stab_logger):
    """A jacobian.npz holding only the per-iteration traces, the mark of a run that never ended, carries nothing."""
    config.self_consistency.previous_sc_path = str(tmp_path)
    np.savez_compressed(
        str(tmp_path / JACOBIAN_FILE),
        eigenvalues=np.full((2, 3), np.nan, dtype=np.complex128),
        eigenvalue_residuals=np.full((2, 3), np.nan),
        damping=np.array([0.4, 0.4]),
    )
    tracker = MagicMock()
    nonlocal_sde._carry_jacobian_spectrum(tracker, None)
    tracker.carry_in.assert_not_called()
    assert any("no certified spectrum" in str(c.args[0]) for c in config.logger.info.call_args_list)


def test_carry_jacobian_spectrum_reads_only_the_jacobian_file(tmp_path, stab_logger):
    """A folder holding a spectrum file under any other name than jacobian.npz carries nothing."""
    config.self_consistency.previous_sc_path = str(tmp_path)
    np.savez_compressed(str(tmp_path / "jacobian_spectrum.npz"), lam_pi=np.array([-0.5 + 0j]), converged=np.bool_(True))
    tracker = MagicMock()
    nonlocal_sde._carry_jacobian_spectrum(tracker, None)
    tracker.carry_in.assert_not_called()
    assert any(f"No {JACOBIAN_FILE}" in str(c.args[0]) for c in config.logger.info.call_args_list)


def test_max_compound_norm_reads_the_requested_bosonic_frequency():
    """The largest compound spectral norm over momenta is read at the static and at the first bosonic frequency."""
    rng = np.random.default_rng(5)
    comp = rng.standard_normal((3, 2, 4, 4)) + 1j * rng.standard_normal((3, 2, 4, 4))
    chi = _chi_from_compound(comp, 2)
    for w in (0, 1):
        expected = np.linalg.norm(comp[:, w], ord=2, axis=(-2, -1)).max()
        assert np.allclose(nonlocal_sde.max_compound_norm(chi, w), expected, atol=1e-5)
    assert nonlocal_sde.max_compound_norm(chi, 2) == 0.0


def test_monitor_chi_phys_warns_when_the_first_frequency_exceeds_the_static_value(stab_logger):
    """A first-frequency susceptibility above twice the static one warns, a decreasing one does not."""
    healthy = _chi_from_compound(np.array([[[[0.10]], [[0.08]]], [[[0.05]], [[-0.07]]]], dtype=complex), 1)
    nonlocal_sde._monitor_chi_phys(healthy, _single_rank_dist())
    stab_logger.warning.assert_not_called()
    broken = _chi_from_compound(np.array([[[[0.10]], [[0.08]]], [[[0.05]], [[-5.3]]]], dtype=complex), 1)
    nonlocal_sde._monitor_chi_phys(broken, _single_rank_dist())
    assert "first bosonic frequency" in stab_logger.warning.call_args.args[0]


def test_monitor_chi_phys_logs_the_smallest_static_inverse_eigenvalue(stab_logger):
    """The smallest eigenvalue of the static inverse compound susceptibility over all momenta is logged."""
    chi = _chi_from_compound(np.array([[[[0.10]], [[0.08]]], [[[0.05]], [[0.01]]]], dtype=complex), 1)
    nonlocal_sde._monitor_chi_phys(chi, _single_rank_dist())
    lines = [str(call.args[0]) for call in stab_logger.info.call_args_list]
    assert any("static susceptibility (dens): 0.050000, and of its inverse: 10.000000." in line for line in lines)


def _single_band_sigma(nk, niv, beta, seed):
    """A decaying single-band self-energy on a k-grid (compressed momentum layout) and a dispersion for it."""
    rng = np.random.default_rng(seed)
    iv = 1j * MFHelper.vn(niv, beta)
    mat = 0.2 * rng.standard_normal((int(np.prod(nk)), 1, 1, 2 * niv)) + 0.3 + 1.0 / iv
    ek = rng.standard_normal((*nk, 1, 1))
    return SelfEnergy(mat.astype(np.complex128), nk=nk, has_compressed_q_dimension=True, beta=beta), ek


def test_first_frequency_local_vertex_reads_the_full_bosonic_range_and_needs_both_files(tmp_path):
    """On the full bosonic range w1 is index niw_core + 1, and without g_dmft.npy there is no vertex."""
    beta, niw, niv, niv_dmft = 12.5, 3, 4, 10
    config.sys.beta, config.box.niw_core, config.output.output_path = beta, niw, str(tmp_path)
    gchi = np.random.default_rng(4).standard_normal((1, 1, 1, 1, 2 * niw + 1, 2 * niv, 2 * niv)) + 0.5j
    _write_npy(tmp_path / "gchi_dens_loc.npy", gchi)
    assert nonlocal_sde.first_frequency_local_vertex() is None
    g = np.full((1, 1, 1, 1, 1, 2 * niv_dmft), 0.3 - 0.2j)
    _write_npy(tmp_path / "g_dmft.npy", g)
    expected = 1.0 / gchi[0, 0, 0, 0, niw + 1, niv, niv] - 1.0 / (-beta * g[..., niv_dmft] * g[..., niv_dmft - 1])
    assert np.isclose(nonlocal_sde.first_frequency_local_vertex(), expected.real.item(), atol=1e-12)


def test_first_frequency_pole_ratio_is_the_local_vertex_times_the_q0_bubble_element():
    """R = gamma_loc beta Re<G(k, pi T) G(k, -pi T)>_k, from the iterate's own nu = +-pi T values."""
    beta, mu, gamma_loc = 10.0, 0.4, 0.07
    sigma, ek = _single_band_sigma((4, 4, 1), 8, beta, seed=5)
    config.sys.beta, config.lattice.hamiltonian = beta, SimpleNamespace(get_ek=lambda: ek)
    nu0, s = np.pi / beta, sigma.mat[:, 0, 0]
    g_plus = 1.0 / (1j * nu0 + mu - ek.reshape(-1) - s[:, 8])
    g_minus = 1.0 / (-1j * nu0 + mu - ek.reshape(-1) - s[:, 7])
    expected = gamma_loc * beta * np.mean(g_plus * g_minus).real
    assert np.isclose(nonlocal_sde.first_frequency_pole_ratio(sigma, mu, gamma_loc), expected, atol=1e-12)
    # a momentum-local self-energy (the DMFT start) enters every momentum alike
    local = SelfEnergy(sigma.mat[:1].copy(), nk=(1, 1, 1), has_compressed_q_dimension=True, beta=beta)
    tiled = SelfEnergy(np.repeat(sigma.mat[:1], 16, axis=0), nk=(4, 4, 1), has_compressed_q_dimension=True, beta=beta)
    assert np.isclose(
        nonlocal_sde.first_frequency_pole_ratio(local, mu, gamma_loc),
        nonlocal_sde.first_frequency_pole_ratio(tiled, mu, gamma_loc),
        atol=1e-12,
    )


def _write_npy(path, arr):
    """Writes a real .npy file (the autouse fixture turns np.save into a no-op)."""
    with open(path, "wb") as f:
        np.lib.format.write_array(f, np.asarray(arr))


def test_first_frequency_local_vertex_reads_the_saved_local_files(tmp_path):
    """gamma_loc = 1/gchi_loc(w1; pi T, pi T) - 1/(-beta G(pi T) G(-pi T)) from the saved files, None for two bands."""
    beta, niw, niv, niv_dmft = 12.5, 3, 4, 10
    config.sys.beta, config.box.niw_core, config.output.output_path = beta, niw, str(tmp_path)
    rng = np.random.default_rng(2)
    shape = (1, 1, 1, 1, niw + 1, 2 * niv, 2 * niv)
    gchi = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    g = rng.standard_normal((1, 1, 1, 1, 1, 2 * niv_dmft)) + 1j * rng.standard_normal((1, 1, 1, 1, 1, 2 * niv_dmft))
    _write_npy(tmp_path / "gchi_dens_loc.npy", gchi)  # np.save is mocked in every test
    _write_npy(tmp_path / "g_dmft.npy", g)
    g0 = g[0, 0, 0, 0, 0]
    expected = 1.0 / gchi[0, 0, 0, 0, 1, niv, niv] - 1.0 / (-beta * g0[niv_dmft] * g0[niv_dmft - 1])
    assert np.isclose(nonlocal_sde.first_frequency_local_vertex(), expected.real, atol=1e-12)
    _write_npy(tmp_path / "gchi_dens_loc.npy", np.zeros((2, 2, 2, 2, niw + 1, 2 * niv, 2 * niv)))
    assert nonlocal_sde.first_frequency_local_vertex() is None


def test_loop_logs_the_first_frequency_pole_ratio_of_every_evaluated_iterate(monkeypatch, tmp_path):
    """Rank 0 logs R of the iterate each proposal evaluates and warns once R reaches 1."""
    run, calls, logger = _setup_self_energy_loop(
        monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=2, epsilon=0.0
    )
    monkeypatch.setattr(nonlocal_sde, "first_frequency_local_vertex", lambda: 0.07)
    ratios = iter([0.95, 1.02])
    seen = []

    def ratio(sigma, mu, gamma_loc):
        seen.append((mu, gamma_loc, len(calls)))
        return next(ratios)

    monkeypatch.setattr(nonlocal_sde, "first_frequency_pole_ratio", ratio)
    run()
    assert seen == [(0.5, 0.07, 0), (0.5, 0.07, 1)]  # measured before each proposal, at the iterate's mu
    infos = [str(c.args[0]) for c in logger.info.call_args_list]
    warnings = [str(c.args[0]) for c in logger.warning.call_args_list]
    assert any("First-frequency density pole ratio R = 0.9500" in line for line in infos)
    assert sum("R = 1.0200" in line and "pole ring" in line for line in warnings) == 1


def test_update_occ_and_energies_distributed_decides_the_complex_occupation_on_the_whole_dispersion(monkeypatch):
    """A rank whose slice of a complex dispersion is real keeps the imaginary occupation, as one rank does."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, o, niv, niv_dmft, beta, mu = (4, 4, 1), 2, 3, 8, 9.0, 0.4
    nk_tot = int(np.prod(nk))
    rng = np.random.default_rng(19)
    config.sys.beta, config.sys.n_bands, config.sys.mu = beta, o, mu
    config.lattice.nk = nk
    config.lattice.k_grid = SimpleNamespace(nk_tot=nk_tot, nk=nk)
    kx, ky = np.meshgrid(*(2 * np.pi * np.arange(n) / n for n in nk[:2]), indexing="ij")
    ek = np.zeros((*nk, o, o), dtype=np.complex128)
    # the inter-orbital hopping is real on the kx = 0 row, the slice of rank 0 of four
    ek[..., 0, 1] = (0.4 * (np.exp(1j * (kx + ky)) + np.exp(1j * (2 * kx - ky))))[..., None]
    ek[..., 1, 0] = np.conj(ek[..., 0, 1])
    ek[..., 0, 0], ek[..., 1, 1] = -0.3, 0.2
    config.lattice.hamiltonian = MagicMock(get_ek=MagicMock(return_value=ek))
    mat = (rng.standard_normal((nk_tot, o, o, 2 * niv)) * 0.1 + 0.3j).astype(np.complex64)
    sigma_new = SelfEnergy(mat, nk, has_compressed_q_dimension=True, beta=beta)
    dmft = (rng.standard_normal((1, 1, 1, o, o, 2 * niv_dmft)) * 0.1 + 0.2j).astype(np.complex64)
    sigma_dmft_full = SelfEnergy(dmft, (1, 1, 1), beta=beta)

    def fn(comm, rank):
        d_full = mpi_utils.MpiDistributor(ntasks=nk_tot, comm=comm)
        return sde_kernels.update_occ_and_energies_distributed(sigma_new, sigma_dmft_full, d_full, mu)

    (_, one), (_, four) = run_parallel(1, fn), run_parallel(4, fn)
    assert np.abs(one[0][2].reshape(nk_tot, o, o)[:4].imag).max() > 1e-6
    for result in four:
        assert np.array_equal(result[2], one[0][2]) and np.array_equal(result[1], one[0][1])


def test_warm_start_reads_the_dmft_filling_without_building_the_dmft_box_greens_function(monkeypatch, tmp_path):
    """Without the DMFT spectrum continuation a resumed run takes the DMFT filling from the Dyson sums alone."""
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=1, epsilon=0.0)
    config.sys.mu_dmft = 0.5
    start = SelfEnergy(
        np.full((1, 1, 1, 16), 0.5 + 0.2j, dtype=np.complex64), (1, 1, 1), has_compressed_q_dimension=True, beta=10.0
    )
    monkeypatch.setattr(nonlocal_sde, "get_starting_sigma", lambda default: (start, 3, True))
    monkeypatch.setattr(nonlocal_sde, "_init_mu_history", lambda warm_start: [0.7])
    built, fillings = [], []
    fill = (0.85, np.eye(1, dtype=np.complex128), np.zeros((1, 1, 1, 1, 1)))
    greens = SimpleNamespace(
        get_g_full=lambda *a, **k: built.append(a) or SimpleNamespace(save=lambda *a, **k: None, free=lambda: None),
        get_occupation=lambda *a, **k: fillings.append(a) or fill,
    )
    monkeypatch.setattr(nonlocal_sde, "GreensFunction", greens)
    monkeypatch.setattr(sde_kernels, "GreensFunction", greens)
    run()
    assert built == [] and fillings[0][1] == 0.5 and np.allclose(fillings[0][0].mat, 1.0 + 0.1j)
    config.ana_cont.do_spectrum_dmft = True
    run()
    assert len(built) == 1 and built[0][1] == 0.5


def test_loop_reads_a_damped_step_at_the_configured_mixing(monkeypatch, tmp_path):
    """A damped step at a lowered p_eff converges once its residual times p_config / p_eff is below epsilon."""
    run, calls, logger = _affine_loop(monkeypatch, tmp_path, _STABLE_GAINS, max_iter=150, epsilon=1e-3)
    monkeypatch.setattr(
        JacobianTracker, "update_recorded", lambda self, entries, allow_flip=True: setattr(self, "p_eff", 0.1)
    )
    run()
    verdicts = [str(c.args[0]) for c in logger.info.call_args_list if "Self-energy convergence: True" in str(c.args[0])]
    map_residual = float(verdicts[-1].split("map residual=")[1].split(",")[0])
    assert len(calls) < 150 and "at the configured mixing" in verdicts[-1]
    assert map_residual < 1e-3 / 0.5 * 1.01


@pytest.mark.parametrize("exact", [True, False])
def test_loop_builds_the_tracker_with_exact_checks_only_with_the_exact_jacobian(monkeypatch, tmp_path, exact):
    """The tracker forms exact-check requests, and keeps start columns, only when the loop runs exact checks."""
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, lambda s, n, a: s.copy(), max_iter=3, epsilon=0.0)
    config.stabilization.use_jacobian_stabilization = True
    config.stabilization.use_exact_jacobian = exact
    update, seen = JacobianTracker.update_recorded, []
    monkeypatch.setattr(
        JacobianTracker,
        "update_recorded",
        lambda self, *a, **k: seen.append(self._exact_checks) or update(self, *a, **k),
    )
    monkeypatch.setattr(nonlocal_sde, "_run_exact_check", lambda *a: False)
    run()
    assert seen == [exact] * 3


def test_loop_records_the_tracker_pairs_and_mixes_linearly_without_copying_the_core_windows(monkeypatch, tmp_path):
    """With linear mixing the tracker's record and the mixing read the core windows in place; no pair is copied."""
    run, calls, _ = _affine_loop(monkeypatch, tmp_path, _UNSTABLE_GAINS, max_iter=8, epsilon=1e-3)
    core_pair, copies = mixing.core_pair, []
    monkeypatch.setattr(mixing, "core_pair", lambda *a, copy=True: copies.append(copy) or core_pair(*a, copy=copy))
    run()
    assert len(copies) == 2 * len(calls) and not any(copies)


def test_monitor_chi_phys_reduces_its_monitors_over_the_ranks():
    """A negative static eigenvalue on one rank is reported by every rank, as information without a warning."""
    logger = MagicMock()

    def fn(comm, rank):
        static = 0.1 if rank == 0 else -0.2
        chi = _chi_from_compound(np.array([[[[static]], [[0.05]]]], dtype=complex), 1)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(config, "logger", logger, raising=False)
            nonlocal_sde._monitor_chi_phys(chi, SimpleNamespace(comm=comm))

    run_parallel(2, fn)
    infos = [str(call.args[0]) for call in logger.info.call_args_list]
    warnings = [str(call.args[0]) for call in logger.warning.call_args_list]
    assert sum("Lowest eigenvalue of the static susceptibility (dens): -0.200000" in line for line in infos) == 2
    assert not warnings


def test_min_static_compound_eigenvalue_of_a_rank_without_momenta_is_infinite():
    """A rank holding no momentum adds +inf to the minimum reduction instead of failing on an empty array."""
    empty = _chi_from_compound(np.zeros((0, 2, 4, 4), dtype=complex), 2)
    assert nonlocal_sde.min_static_compound_eigenvalue(empty) == np.inf


def test_monitor_chi_phys_serves_a_rank_without_momenta():
    """A rank holding no momentum joins every monitor reduction, and both ranks log the other rank's values."""
    logger = MagicMock()

    def fn(comm, rank):
        comp = np.array([[[[0.1]], [[0.05]]]], dtype=complex) if rank == 0 else np.zeros((0, 2, 1, 1), dtype=complex)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(config, "logger", logger, raising=False)
            nonlocal_sde._monitor_chi_phys(_chi_from_compound(comp, 1), SimpleNamespace(comm=comm))

    run_parallel(2, fn)
    infos = [str(call.args[0]) for call in logger.info.call_args_list]
    assert sum("(dens): 0.100000, and of its inverse: 10.000000." in line for line in infos) == 2


def test_sigma_kernel_pipeline_restricts_chi_phys_and_reports_the_count_of_every_rank(monkeypatch, stab_logger):
    """With the restriction on, the pipeline pins each rank's crossed static mode and logs the count over all ranks."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    config.stabilization.use_chi_phys_restriction = True
    config.sys.beta, config.sys.n_bands = 10.0, 1
    logger, kernels, shells, aux = stab_logger, {}, {}, MagicMock(channel=SpinChannel.DENS)
    monkeypatch.setattr(sde_kernels, "create_auxiliary_chi_r_q_sum", lambda *a, **k: aux)
    monkeypatch.setattr(sde_kernels, "create_vrg_r_q", lambda *a, **k: aux)
    monkeypatch.setattr(
        sde_kernels,
        "create_shell_corrected_chi_from_gamma_ladder",
        lambda *a: _chi_from_compound(
            np.array([[[[0.1]], [[0.05]]], [[[-0.2]], [[0.05]]]], dtype=complex), 1
        ).take_q_index_slice(*((0, 1) if threading.current_thread().name == "rank0" else (1, 2))),
    )
    monkeypatch.setattr(
        sde_kernels,
        "create_kernel_middle",
        lambda *a, mass: kernels.setdefault(threading.current_thread().name, a[-1])
        and shells.setdefault(threading.current_thread().name, a[-2]),
    )
    monkeypatch.setattr(sde_kernels, "calculate_pole_free_kernel_r_q", lambda *a: MagicMock())

    def fn(comm, rank):
        dist = mpi_utils.MpiDistributor(ntasks=2, comm=comm)
        inv = MagicMock(current_shape=(1,))
        nonlocal_sde.calculate_sigma_kernel_r_q(None, inv, None, None, None, MagicMock(), dist, kernel=MagicMock())

    run_parallel(2, fn)
    warnings = [str(call.args[0]) for call in logger.warning.call_args_list]
    assert sum("(dens): 1 eigenvalues restricted" in line for line in warnings) == 2
    assert np.allclose(_compound_of(kernels["rank1"], 1)[0, 0], 0.2, atol=1e-6)
    assert np.allclose(_compound_of(kernels["rank0"], 1)[0, 0], 0.1, atol=1e-6)
    assert np.allclose(_compound_of(shells["rank1"], 1)[0, 0], -0.2, atol=1e-6)  # the middle reads chi unrestricted


def _random_momentum_g(nk: tuple, nb: int, niv: int, seed: int) -> GreensFunction:
    """A random decompressed momentum Green's function on ``nk`` with ``2 niv`` frequencies, config.lattice aligned."""
    config.lattice.nk, config.lattice.k_grid = nk, bz.KGrid(nk, symmetries=[])
    rng = np.random.default_rng(seed)
    shape = (*nk, nb, nb, 2 * niv)
    return GreensFunction(rng.standard_normal(shape) + 1j * rng.standard_normal(shape), nk=nk, calc_filling=False)


@pytest.mark.parametrize("nb, compressed", [(1, False), (2, True), (3, False)])
def test_in_place_rspace_window_holds_the_bits_of_the_window_of_the_cut_green_function(nb, compressed):
    """A window of niv_window frequencies holds the bits of the frequency-first window of the cut Green's function."""
    niv_window = 5
    g = _random_momentum_g((4, 4, 2), nb, niv_window + 2, seed=48)
    ref = np.moveaxis(g.cut_niv(niv_window).fft().mat.reshape(32, nb, nb, -1), -1, 0)
    g = g.compress_q_dimension() if compressed else g
    g_r, win = sde_kernels.build_rspace_giwk_window(g, create_comm_mock(), niv_window=niv_window)
    assert win is None and np.array_equal(g_r, ref)


def _finish_inputs(nq: int, nb: int, n_core: int, seed: int) -> tuple:
    """Random core and Hartree, Fock and noise terms in the dtypes of the proposal step."""
    rng = np.random.default_rng(seed)

    def cmat(shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    terms = [cmat((1, nb, nb, 1)), cmat((nq, nb, nb, 1)), cmat((1, nb, nb, n_core)).astype(np.complex64)]
    return cmat((nq, nb, nb, n_core)).astype(np.complex64), terms


def _finished_whole(core_mat, terms, nk, average, unfold_grid=None) -> tuple:
    """The finished core of one rank: the terms added as self-energies, unfolded and averaged whole."""
    core = SelfEnergy(core_mat.copy(), nk, True, True, calc_smom=False, beta=10.0)
    core = core + terms[0] + terms[1]
    core += SelfEnergy(terms[2], (1, 1, 1), True, True, calc_smom=False, beta=10.0)
    if unfold_grid is not None:
        core.unfold_irreducible_momenta(unfold_grid)
    removed = core.symmetrize_time_reversal() if average else None
    return core.mat, removed


def _finish_on_node(hostnames, core_mat, terms, nk, average, unfold=False) -> list:
    """Runs the node finish on the ranks of rank 0's node and returns each one's core window and largest change."""

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        if not node_comm.bcast(rank == 0, root=0):
            return None
        core = SelfEnergy(core_mat.copy(), nk, True, True, calc_smom=False, beta=10.0) if rank == 0 else None
        args = (terms, average) if rank == 0 else (None, False)
        sigma, win, removed = nonlocal_sde._finish_proposal_on_node(core, *args, node_comm, unfold=unfold and rank == 0)
        mat = sigma.mat.copy()
        node_comm.Barrier()
        mpi_utils.free_shared_window(win, node_comm)
        return mat, sigma.nq, sigma.has_compressed_q_dimension, removed

    return run_parallel(len(hostnames), fn, hostnames=hostnames)[1]


@pytest.mark.parametrize("average", [True, False])
@pytest.mark.parametrize("hostnames", [["n0"], ["n0", "n0", "n0", "n1"], ["n0"] * 6, ["n0", "n1"]])
def test_finish_on_node_builds_the_core_with_the_bits_of_the_whole_proposal(monkeypatch, average, hostnames):
    """Rank 0's node adds the terms and averages the core by momentum rows with the bits of rank 0 building it whole."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, n_core = (4, 2, 1), 2, 2
    inputs = _finish_inputs(8, nb, n_core, seed=13)
    ref, ref_removed = _finished_whole(*inputs, nk, average)
    results = _finish_on_node(hostnames, *inputs, nk, average)
    on_node = [r for r in results if r is not None]
    assert len(on_node) == hostnames.count("n0") and all(r is None for r in results[len(on_node) :])
    for mat, nq, compressed, removed in on_node:
        assert np.array_equal(mat, ref) and nq == nk and compressed and removed == ref_removed


@pytest.mark.parametrize("hostnames", [["n0"], ["n0", "n0", "n0"]])
def test_finish_on_node_unfolds_the_core_from_its_irreducible_momenta_before_the_average(monkeypatch, hostnames):
    """A core obeying the group to rounding is unfolded from its irreducible momenta, then averaged; another is kept."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    _point_group_sde_setup("square")
    grid, rng = config.lattice.k_grid, np.random.default_rng(14)
    h_k = config.lattice.hamiltonian.get_ek().reshape(16, 2, 2)
    obeying = (h_k @ h_k)[..., None] / (1j * np.array([-1.0, 1.0])) + h_k[..., None]
    obeying = (obeying * (1 + 2e-7 * rng.standard_normal(obeying.shape))).astype(np.complex64)
    random = (rng.standard_normal((16, 2, 2, 2)) + 1j * rng.standard_normal((16, 2, 2, 2))).astype(np.complex64)
    zero = [np.zeros((1, 2, 2, 1)), np.zeros((16, 2, 2, 1)), np.zeros((1, 2, 2, 2), dtype=np.complex64)]

    def finish(core_mat, unfold):
        return _finish_on_node(hostnames, core_mat, zero, grid.nk, True, unfold)[0][0]

    ref, _ = _finished_whole(obeying, zero, grid.nk, True, unfold_grid=grid)
    assert np.array_equal(finish(obeying, True), ref) and not np.array_equal(finish(obeying, False), ref)
    assert np.array_equal(finish(random, True), finish(random, False))


@pytest.mark.parametrize("one_owner", [False, True])
@pytest.mark.parametrize(
    "hostnames", [["n0"], ["n0", "n0", "n1", "n1"], ["n0", "n1", "n0", "n1"], ["n0", "n1", "n1", "n0", "n1"]]
)
def test_row_layout_gives_every_node_a_contiguous_block_with_rank_0_first(monkeypatch, hostnames, one_owner):
    """Rows go node by node in contiguous blocks, rank 0 holding rows (all of them for one owner), owners split off."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED) if comm.size > 1 else None
        roots_comm = comm.Split(0 if node_comm.rank == 0 else 1) if node_comm is not None else None
        layout = nonlocal_sde._row_layout(comm, node_comm, roots_comm, 7, one_owner)
        owners = None if layout.owners is None else layout.owners.size
        return layout.rows, owners, layout.bounds.tolist(), layout.node

    results = run_parallel(len(hostnames), fn, hostnames=hostnames)[1]
    rows = [r[0] for r in results]
    bounds = results[0][2]
    assert all(r[2] == bounds for r in results) and bounds[0] == 0 and bounds[-1] == 7
    assert sorted(i for r in rows for i in range(r.start, r.stop)) == list(range(7))
    assert all(bounds[node] <= r.start <= r.stop <= bounds[node + 1] for r, _, _, node in results)
    first = 7 if one_owner else 7 // len(hostnames) + (7 % len(hostnames) > 0)
    assert results[0][3] == 0 and rows[0].start == 0 and rows[0].stop == first
    owners = [r for r in rows if r.stop > r.start]
    assert all(r[1] == len(owners) for r in results if r[0].stop > r[0].start)
    assert all(r[1] is None for r in results if r[0].stop == r[0].start)


@pytest.mark.parametrize("hostnames", [["n0", "n0", "n1", "n1"], ["n0", "n1", "n0", "n1"], ["n0", "n0", "n0"]])
def test_scatter_and_gather_of_the_core_rows_hand_every_node_every_mixed_row(monkeypatch, hostnames):
    """Every node receives its block of the proposal rows, and after the owners' writes every node holds every row."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    rng = np.random.default_rng(31)
    proposal = (rng.standard_normal((9, 2, 2, 4)) + 1j * rng.standard_normal((9, 2, 2, 4))).astype(np.complex64)

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        roots_comm = comm.Split(0 if node_comm.rank == 0 else 1)
        layout = nonlocal_sde._row_layout(comm, node_comm, roots_comm, 9, False)
        core, win = mpi_utils.allocate_node_shared_array(node_comm, proposal.shape, proposal.dtype)
        if layout.node == 0 and node_comm.rank == 0:
            core[...] = proposal
        node_comm.Barrier()
        nonlocal_sde._scatter_proposal_rows(core, layout)
        received = core[layout.rows].copy()
        core[layout.rows] *= 2.0  # the owner's mixed rows
        nonlocal_sde._gather_mixed_rows(core, layout)
        gathered = core.copy()
        mpi_utils.free_shared_window(win, node_comm)
        return layout.rows, received, gathered

    for rows, received, gathered in run_parallel(len(hostnames), fn, hostnames=hostnames)[1]:
        assert np.array_equal(received, proposal[rows]) and np.array_equal(gathered, 2.0 * proposal)


def _whole_iterate(core, sigma_old, donor, offset, average, donor_old, damped, alpha, nk) -> tuple:
    """The next iterate as rank 0 built it from the whole self-energies (the proposal padded and its shell averaged,
    the old iterate cut and padded again, mixed over every frequency after a damped step, the mixed core put in) and
    the largest change of the shell's average."""
    beta = 10.0
    proposal = SelfEnergy(core.copy(), nk, True, True, calc_smom=False, beta=beta)
    proposal = proposal.concatenate_self_energies(donor, shell_offset=offset)
    lo, hi = donor.niv - core.shape[-1] // 2, donor.niv + core.shape[-1] // 2
    shells = (slice(0, lo), slice(hi, 2 * donor.niv))
    removed = max(proposal.symmetrize_time_reversal(frequencies=f) for f in shells) if average else 0.0
    old = sigma_old.cut_niv(core.shape[-1] // 2).concatenate_self_energies(
        donor_old, shell_offset=sigma_old.shell_offset_from(donor_old)
    )
    mixed = alpha * proposal + (1 - alpha) * old if damped else proposal
    mixed.mat[..., lo:hi] = core
    return mixed.compress_q_dimension().mat, removed


@pytest.mark.parametrize("damped, average", [(False, True), (True, True), (True, False)])
@pytest.mark.parametrize("hostnames, local_old", [(["n0"], False), (["n0", "n0", "n0"], False), (["n0"] * 2, True)])
def test_build_iterate_window_pads_every_row_as_the_mixing_of_the_whole_self_energies(
    monkeypatch, damped, average, hostnames, local_old
):
    """Every node builds the next iterate with the bits of mixing the whole padded self-energies, shells included."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, n_core, niv = (4, 3, 1), 2, 4, 6
    config.lattice.k_grid = bz.KGrid(nk, symmetries=[])
    rng = np.random.default_rng(37)

    def cmat(*shape):
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)

    core = cmat(12, nb, nb, n_core)
    donor = SelfEnergy(cmat(1, nb, nb, 2 * niv), (1, 1, 1), True, True, calc_smom=False, beta=10.0)
    donor_old = SelfEnergy(cmat(1, nb, nb, 2 * niv), (1, 1, 1), True, True, calc_smom=False, beta=10.0)
    offset = rng.standard_normal((12, nb, nb)) + 1j * rng.standard_normal((12, nb, nb))
    old_mat = cmat(1 if local_old else 12, nb, nb, 2 * niv)

    def old():
        return SelfEnergy(old_mat.copy(), (1, 1, 1) if local_old else nk, True, True, calc_smom=False, beta=10.0)

    reference, ref_removed = _whole_iterate(core, old(), donor, offset, average, donor_old, damped, 0.3, nk)

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED) if comm.size > 1 else None
        shell = (donor, offset, average, donor_old, damped, 0.3)
        sigma, win, removed = nonlocal_sde._build_iterate_window(core, old(), shell, node_comm, 10.0)
        mat = sigma.mat.copy()
        mpi_utils.free_shared_window(win, node_comm)
        return mat, sigma.nq, sigma.has_compressed_q_dimension, removed

    for mat, nq, compressed, removed in run_parallel(len(hostnames), fn, hostnames=hostnames)[1]:
        assert np.array_equal(mat, reference) and nq == nk and compressed and removed == ref_removed


def _loop_on_grid(monkeypatch, tmp_path, strategy: str, hostnames: list, n_bands: int = 1) -> np.ndarray:
    """Runs four iterations of the loop on a 4 x 1 x 1 grid with a map whose rows all differ and returns rank 0's
    result."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(nonlocal_sde, "MPI", FAKE_MPI)
    monkeypatch.setattr(mixing, "MPI", FAKE_MPI)
    monkeypatch.setattr(sde_kernels, "MPI", FAKE_MPI)
    nb = n_bands
    run, _, _ = _setup_self_energy_loop(monkeypatch, tmp_path, _distinct_rows_step, 4, 0.0, n_bands=nb)
    config.lattice.k_grid = bz.KGrid((4, 1, 1), symmetries=[])
    config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: np.zeros((4, 1, 1, nb, nb)))
    config.self_consistency.mixing_strategy, config.self_consistency.mixing_history_length = strategy, 2
    occupy = lambda sigma, mu, ek, *a, **k: (1.0, np.eye(nb, dtype=np.complex128), np.zeros((*ek.shape[:3], nb, nb)))
    greens = SimpleNamespace(get_g_full=nonlocal_sde.GreensFunction.get_g_full, get_occupation=occupy)
    monkeypatch.setattr(nonlocal_sde, "GreensFunction", greens)
    monkeypatch.setattr(sde_kernels, "GreensFunction", greens)
    return run_parallel(len(hostnames), lambda comm, rank: run(comm), hostnames=hostnames)[1][0].mat.copy()


@pytest.mark.parametrize("n_bands", [1, 2])
@pytest.mark.parametrize("strategy", ["linear", "anderson", "pulay"])
@pytest.mark.parametrize("hostnames", [["n0", "n0", "n1", "n1"], ["n0", "n1", "n0", "n1"]])
def test_loop_on_two_nodes_returns_the_iterate_of_one_rank(monkeypatch, tmp_path, strategy, hostnames, n_bands):
    """Four ranks on two nodes, in any order, return one rank's self-energy for momentum rows that all differ (two
    bands: with the time-reversal average of the proposal and a momentum-dependent shell): linear mixing bit for bit,
    the accelerated schemes to the rounding of their sums over the owners."""
    one = _loop_on_grid(monkeypatch, tmp_path, strategy, ["n0"], n_bands)
    four = _loop_on_grid(monkeypatch, tmp_path, strategy, hostnames, n_bands)
    if strategy == "linear":
        assert np.array_equal(four, one)
    else:
        assert np.allclose(four, one, rtol=0.0, atol=1e-6 * np.abs(one).max())


def test_loop_logs_the_larger_time_reversal_change_of_the_core_and_the_shell_of_every_proposal(monkeypatch, tmp_path):
    """With several bands every iteration logs the larger of the largest changes of the proposal core's average (rank
    0's node) and of its shell's (every node)."""
    finish, build, changes = nonlocal_sde._finish_proposal_on_node, nonlocal_sde._build_iterate_window, []

    def finishing(*args, **kwargs):
        result = finish(*args, **kwargs)
        if threading.current_thread().name == "rank0":
            changes.append([result[2]])
        return result

    def building(*args):
        result = build(*args)
        if threading.current_thread().name == "rank0":
            changes[-1].append(result[2])
        return result

    monkeypatch.setattr(nonlocal_sde, "_finish_proposal_on_node", finishing)
    monkeypatch.setattr(nonlocal_sde, "_build_iterate_window", building)
    _loop_on_grid(monkeypatch, tmp_path, "linear", ["n0", "n0", "n1", "n1"], n_bands=2)
    logged = [c.args[0] for c in config.logger.info.call_args_list if "Time-reversal average" in c.args[0]]
    assert len(changes) == 4 and all(core > 0 and shell > 0 for core, shell in changes)
    assert logged == [
        f"Time-reversal average of the self-energy proposal: largest change {max(c):.3e}." for c in changes
    ]


def _holds_view(value, window: np.ndarray) -> bool:
    """Whether a local is, or holds as its mat or as an item, an array inside the memory of a shared window."""
    if isinstance(value, (list, tuple)):
        return any(_holds_view(item, window) for item in value)
    mat = value.mat if isinstance(value, SelfEnergy) else value
    return isinstance(mat, np.ndarray) and np.may_share_memory(mat, window)


def test_loop_drops_every_view_into_a_window_before_freeing_it(monkeypatch, tmp_path):
    """No local of the function that frees a shared window of the loop still views the window's memory."""
    allocate, build = mpi_utils.allocate_node_shared_array, mpi_utils.build_node_shared_array
    free, windows, held = mpi_utils.free_shared_window, {}, []

    def remembered(result):
        if result[1] is not None:
            windows[id(result[1])] = result[0]
        return result

    def checked_free(win, node_comm):
        if win is not None:
            frame = sys._getframe(1)
            names = sorted(name for name, value in frame.f_locals.items() if _holds_view(value, windows[id(win)]))
            held.extend((frame.f_code.co_name, name) for name in names)
        return free(win, node_comm)

    monkeypatch.setattr(mpi_utils, "allocate_node_shared_array", lambda *a, **k: remembered(allocate(*a, **k)))
    monkeypatch.setattr(mpi_utils, "build_node_shared_array", lambda *a, **k: remembered(build(*a, **k)))
    monkeypatch.setattr(mpi_utils, "free_shared_window", checked_free)
    _loop_on_grid(monkeypatch, tmp_path, "linear", ["n0", "n0", "n1", "n1"])
    assert sorted(set(held)) == []


def _recorded_splits(monkeypatch) -> tuple[threading.local, dict, dict]:
    """Records, per rank, the communicators Split hands out while the thread-local flag ``on`` is set and every
    communicator the rank frees."""
    split, inside, made, freed = FAKE_MPI.Comm.Split, threading.local(), {}, {}

    def recording(self, color, key=0):
        new = split(self, color, key)
        if getattr(inside, "on", False):
            made.setdefault(threading.current_thread().name, []).append(new)
        return new

    monkeypatch.setattr(FAKE_MPI.Comm, "Split", recording)
    monkeypatch.setattr(
        FAKE_MPI.Comm, "Free", lambda self: freed.setdefault(threading.current_thread().name, []).append(self)
    )
    return inside, made, freed


@pytest.mark.parametrize("hostnames", [["n0", "n0", "n1", "n1"], ["n0", "n1", "n1", "n0", "n1"]])
def test_row_layout_frees_every_communicator_it_does_not_hand_out(monkeypatch, hostnames):
    """Of the communicators the layout splits off, only an owner's communicator of the owners outlives it."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    inside, made, freed = _recorded_splits(monkeypatch)

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        roots_comm = comm.Split(0 if node_comm.rank == 0 else 1)
        inside.on = True
        layout = nonlocal_sde._row_layout(comm, node_comm, roots_comm, 3, False)
        inside.on = False
        return layout.owners

    for rank, owners in enumerate(run_parallel(len(hostnames), fn, hostnames=hostnames)[1]):
        name = f"rank{rank}"
        left = [c for c in made[name] if not any(c is f for f in freed.get(name, []))]
        assert len(left) == (owners is not None) and all(c is owners for c in left)


def test_loop_frees_the_communicator_of_the_owners_of_rows_at_its_end(monkeypatch, tmp_path):
    """Every owner of momentum rows frees the communicator of the owners once the loop is done."""
    _, _, freed = _recorded_splits(monkeypatch)
    layout_of, layouts = nonlocal_sde._row_layout, {}

    def recorded_layout(*args, **kwargs):
        layout = layout_of(*args, **kwargs)
        layouts[threading.current_thread().name] = layout
        return layout

    monkeypatch.setattr(nonlocal_sde, "_row_layout", recorded_layout)
    _loop_on_grid(monkeypatch, tmp_path, "linear", ["n0", "n0", "n1", "n1"])
    owners = {name: layout.owners for name, layout in layouts.items() if layout.owners is not None}
    assert len(owners) == 4 and all(any(c is comm for c in freed.get(name, [])) for name, comm in owners.items())


def _previous_iterate(tmp_path, monkeypatch, mat: np.ndarray) -> None:
    """Configures a predecessor run whose last raw iterate, iteration 3, np.load returns as ``mat``."""
    config.self_consistency.previous_sc_path = str(tmp_path)
    config.self_consistency.use_interpolated_sigma = False
    (tmp_path / "sigma_dga_iteration_3.npy").touch()
    monkeypatch.setattr(np, "load", lambda path, *args, **kwargs: mat.copy())


def _local_sigma(diagonal) -> SelfEnergy:
    """A momentum-local self-energy with the given orbital diagonal on four frequencies."""
    mat = np.diag(diagonal).astype(np.complex64)[None, None, None, :, :, None] * (1 - 0.5j) * np.ones(4)
    return SelfEnergy(mat, (1, 1, 1), calc_smom=False, beta=config.sys.beta)


@pytest.mark.parametrize("dmft_obeys", [True, False])
def test_get_starting_sigma_unfolds_a_regridded_start_only_where_the_dmft_self_energy_obeys_the_point_group(
    dmft_obeys, monkeypatch, tmp_path
):
    """A regridded start is unfolded where DMFT obeys the sheared group, else kept, then averaged over time reversal."""
    _point_group_sde_setup("triangular")  # 6 x 6 x 1, two orbitals, niv_core 2
    rng, shape = np.random.default_rng(23), (3, 3, 1, 2, 2, 8)
    source = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    _previous_iterate(tmp_path, monkeypatch, source)
    plain = SelfEnergy(source, (3, 3, 1), True, False, beta=config.sys.beta).cut_niv(2).interpolate_q_grid((6, 6, 1))
    plain.compress_q_dimension()
    unfolded = plain.copy()
    unfolded.unfold_irreducible_momenta(config.lattice.k_grid)
    expected = (unfolded if dmft_obeys else plain).copy()
    expected.symmetrize_time_reversal()

    start, iteration, warm_start = nonlocal_sde.get_starting_sigma(_local_sigma([1.0, 1.0 if dmft_obeys else 2.0]))

    assert (iteration, warm_start) == (3, True) and not start.has_compressed_q_dimension
    assert not nonlocal_sde._has_point_group_covariance(plain.mat)
    assert nonlocal_sde._has_point_group_covariance(unfolded.mat)
    assert np.array_equal(start.compress_q_dimension().mat, expected.mat)


@pytest.mark.parametrize("residue", [1e-30, 1e-7])
def test_get_starting_sigma_keeps_only_a_start_that_obeys_the_point_group_to_the_accuracy_of_the_rotations(
    residue, monkeypatch, tmp_path
):
    """A start off the group by 1e-30 keeps its bits, residue included; one off by 1e-7 (single precision) unfolds."""
    _point_group_sde_setup("square")  # 4 x 4 x 1, the rotations signed permutations
    grid, rng = config.lattice.k_grid, np.random.default_rng(29)
    orbits = rng.standard_normal((grid.nk_irr, 4)) + 1j * rng.standard_normal((grid.nk_irr, 4))
    source = orbits[grid.irrk_inv.ravel()][:, None, None, :] * np.eye(2)[None, :, :, None]
    source = source.reshape(4, 4, 1, 2, 2, 4).astype(np.complex64)
    source[1, 2, 0, 0, 1, 0] = residue  # where the group puts a zero; an unfold averages it away
    _previous_iterate(tmp_path, monkeypatch, source)
    unfolded = SelfEnergy(source.copy(), (4, 4, 1), True, False, beta=config.sys.beta).compress_q_dimension()
    unfolded.unfold_irreducible_momenta(grid)
    unfolded = unfolded.mat.reshape(source.shape)

    start = nonlocal_sde.get_starting_sigma(_local_sigma([1.0, 1.0]))[0]

    assert not np.array_equal(unfolded, source) and np.abs(source).max() > 1.0
    assert np.array_equal(start.mat, source if residue < 1e-12 else unfolded)


@pytest.mark.parametrize("case", ["real hoppings", "complex hopping", "one band"])
def test_get_starting_sigma_averages_a_start_over_time_reversal_only_where_the_loop_averages_its_proposals(
    case, monkeypatch, tmp_path
):
    """A start off time reversal is averaged, with a log line, only for several orbitals and real hoppings."""
    _point_group_sde_setup("square")
    if case == "complex hopping":
        h_k = config.lattice.hamiltonian.get_ek() + 0.2j * np.array([[0.0, 1.0], [-1.0, 0.0]])
        config.lattice.hamiltonian = SimpleNamespace(get_ek=lambda: h_k)
    nb, rng, minus = 1 if case == "one band" else 2, np.random.default_rng(31), (-np.arange(4)) % 4
    source = (rng.standard_normal((4, 4, 1, nb, nb, 4)) + 1j * rng.standard_normal((4, 4, 1, nb, nb, 4))).astype(
        np.complex64
    )
    _previous_iterate(tmp_path, monkeypatch, source)

    start = nonlocal_sde.get_starting_sigma(_local_sigma([1.0, 2.0]))[0]  # DMFT off the group: no unfold

    averaged = (source + source[minus][:, minus].swapaxes(3, 4)) * np.float32(0.5)
    logged = any("time reversal" in str(call) for call in config.logger.info.call_args_list)
    assert np.array_equal(start.mat, averaged if case == "real hoppings" else source)
    assert logged == (case == "real hoppings") and not np.array_equal(averaged, source)


@pytest.mark.parametrize("residue", [1e-30, 1e-7])
def test_get_starting_sigma_keeps_only_a_start_that_obeys_time_reversal_to_1e_12_of_its_largest_entry(
    residue, monkeypatch, tmp_path
):
    """A start off time reversal by 1e-30 keeps its bits, residue included; one off by 1e-7 is averaged."""
    _point_group_sde_setup("square")
    rng, minus = np.random.default_rng(37), (-np.arange(4)) % 4
    half = rng.standard_normal((4, 4, 1, 2, 2, 4)) + 1j * rng.standard_normal((4, 4, 1, 2, 2, 4))
    source = (half + half[minus][:, minus].swapaxes(3, 4)).astype(np.complex64)
    source[1, 2, 0, 0, 1, 0], source[3, 2, 0, 1, 0, 0] = residue, 0.0  # the pair (k, 12) and (-k, 21)
    _previous_iterate(tmp_path, monkeypatch, source)

    start = nonlocal_sde.get_starting_sigma(_local_sigma([1.0, 2.0]))[0]

    averaged = source.copy()
    averaged[1, 2, 0, 0, 1, 0] = averaged[3, 2, 0, 1, 0, 0] = source[1, 2, 0, 0, 1, 0] * np.float32(0.5)
    assert np.array_equal(start.mat, source if residue < 1e-12 else averaged)


def test_has_time_reversal_covariance_compares_every_block_of_momenta_with_its_partners():
    """A 6 x 6 x 3 self-energy obeying Sigma(-k) = Sigma(k)^T passes; 1e-9 off at k and -k in the second block fails."""
    nk, rng = (6, 6, 3), np.random.default_rng(41)
    config.lattice.k_grid = SimpleNamespace(nk=nk)
    mx, my, mz = ((-np.arange(n)) % n for n in nk)
    half = rng.standard_normal((*nk, 2, 2, 4)) + 1j * rng.standard_normal((*nk, 2, 2, 4))
    mat = (half + half[mx][:, my][:, :, mz].swapaxes(3, 4)).reshape(108, 2, 2, 4)
    assert nonlocal_sde._has_time_reversal_covariance(mat, 1e-12)
    mat[64, 0, 1, 2] += 1e-9  # k = (3, 3, 1), whose partner (3, 3, 2) is row 65
    assert not nonlocal_sde._has_time_reversal_covariance(mat, 1e-12)
    assert nonlocal_sde._has_time_reversal_covariance(mat, 1e-6)


@pytest.mark.parametrize(
    "hostnames, niv_window", [(["n0", "n0"], None), (["n0", "n0", "n0", "n1"], None), (["n0"] * 3, 1)]
)
def test_rspace_window_ranks_transform_their_own_frequencies_with_the_bits_of_the_object_fft(
    hostnames, niv_window, monkeypatch
):
    """Every node rank transforms its own share of the frequencies in place; the window holds the bits of fft()."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    g = _random_momentum_g((4, 4, 2), 2, 3, seed=51)
    niv = g.niv if niv_window is None else niv_window
    expected = np.moveaxis(g.cut_niv(niv).fft().mat.reshape(32, 2, 2, -1), -1, 0)
    shares, fftn = [], sp.fft.fftn
    monkeypatch.setattr(sp.fft, "fftn", lambda x, *a, **kw: shares.append(x.shape[0]) or fftn(x, *a, **kw))

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        g_r, win = sde_kernels.build_rspace_giwk_window(g, node_comm, niv_window=niv_window)
        result = g_r.copy()
        g_r = None
        mpi_utils.free_shared_window(win, node_comm)
        return result

    _, results = run_parallel(len(hostnames), fn, hostnames=hostnames)
    assert all(np.array_equal(result, expected) for result in results)
    n_v, sizes = 2 * niv, [hostnames.count(host) for host in dict.fromkeys(hostnames)]
    expected_shares = [(r + 1) * n_v // s - r * n_v // s for s in sizes for r in range(s)]
    assert sorted(shares) == sorted(share for share in expected_shares if share)


def test_in_place_rspace_window_refuses_more_frequencies_than_the_green_function_holds():
    """A window wider than the Green's function's frequency box raises instead of reading outside it."""
    g = _random_momentum_g((2, 2, 1), 1, 3, seed=49)
    with pytest.raises(ValueError):
        sde_kernels.build_rspace_giwk_window(g, create_comm_mock(), niv_window=4)


def test_in_place_rspace_window_is_shared_per_node_and_built_without_a_private_copy(monkeypatch):
    """Two ranks of one node map one window that the root fills and transforms in place, peaking at one window."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    niv_window = 20
    g = _random_momentum_g((8, 8, 1), 2, niv_window + 2, seed=50)
    ref, _ = sde_kernels.build_rspace_giwk_window(g.cut_niv(niv_window), create_comm_mock())

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        build = lambda: sde_kernels.build_rspace_giwk_window(g, node_comm, niv_window=niv_window)
        (g_r, win), peak = traced_peak(build) if rank == 0 else (build(), 0)
        result = (g_r.__array_interface__["data"][0], np.array_equal(g_r, ref), peak)
        g_r = None
        mpi_utils.free_shared_window(win, node_comm)
        return result

    results = run_parallel(2, fn, hostnames=["n0", "n0"])[1]
    assert results[0][0] == results[1][0] and all(equal for _, equal, _ in results)
    assert results[0][2] < 1.25 * ref.nbytes


def test_column_sde_on_a_wider_in_place_window_keeps_the_bits_of_the_cut_window(monkeypatch):
    """The contraction reading a wider in-place window at its own center keeps the bits of the cut window."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    kernel, giwk = _column_sde_setup(False)
    pad = np.random.default_rng(51).standard_normal((*giwk.mat.shape[:-1], 3))
    wide = GreensFunction(
        np.concatenate([pad, giwk.mat, pad], axis=-1), calc_filling=False, nk=config.lattice.nk, beta=config.sys.beta
    )

    def fn(comm, rank):
        d_irr = mpi_utils.MpiDistributor(ntasks=config.lattice.k_grid.nk_irr, comm=comm)
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        kern = FourPoint(kernel[d_irr.my_slice].copy(), SpinChannel.NONE, config.lattice.nk, 1, 1, False, True, True)
        sigmas = []
        for g, niv_window in ((giwk, None), (wide, wide.niv)):
            g_r, win = sde_kernels.build_rspace_giwk_window(g, node_comm, niv_window=niv_window)
            sigma = sde_kernels.run_column_sde(kern, d_irr, g_r, g.niv)
            sigmas.append(None if sigma is None else sigma.mat.copy())
            g_r = None
            mpi_utils.free_shared_window(win, node_comm)
        return sigmas

    cut, wide_sigma = run_parallel(2, fn, hostnames=["n0", "n0"])[1][0]
    assert np.array_equal(wide_sigma, cut)


@pytest.mark.parametrize("o", [1, 2])
def test_kernel_with_per_wn_products_gives_every_bosonic_window_its_window_of_the_whole_kernel(o):
    """calculate_kernel_r_q with per_wn gives each window its window of the whole kernel and matches the batched one."""
    rng = np.random.default_rng(6)
    c = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
    q, nw, vn = 3, 5, 8
    meta = (SpinChannel.DENS, (q, 1, 1), 1)
    vrg = FourPoint(c(q, o, o, o, o, nw, vn), *meta, 1, False, True, True)
    chi = FourPoint(c(q, o, o, o, o, nw), *meta, 0, False, True, True)
    v_nonloc = Interaction(0.1 * c(q, o, o, o, o), SpinChannel.NONE, (q, 1, 1), True)
    u_loc = LocalInteraction(c(o, o, o, o).real)

    def kernel(w0: int, w1: int, per_wn: bool) -> np.ndarray:
        """The kernel of the bosonic window [w0, w1)."""
        window = (vrg.take_wn_slice(w0, w1), chi.take_wn_slice(w0, w1), v_nonloc, u_loc, per_wn)
        return sde_kernels.calculate_kernel_r_q(*window).mat

    whole, batched = kernel(0, nw, True), kernel(0, nw, False)
    windows = [(kernel(w0, min(nw, w0 + 2), True), whole[..., w0 : w0 + 2, :]) for w0 in (0, 2, 4)]
    assert all(np.allclose(k, w, rtol=0, atol=ten_times_the_floor(whole)) for k, w in windows)
    assert np.allclose(whole, batched, atol=1e-5 * np.abs(batched).max())


@pytest.mark.parametrize("o", [1, 2])
def test_dc_attachment_per_wn_gives_every_bosonic_window_its_window_of_the_whole_attachment(o):
    """attach_dc_interaction with per_wn gives a window that window of its whole kernel and matches the batched one."""
    rng = np.random.default_rng(7)
    config.sys.beta = 9.0
    shape = (3, o, o, o, o, 5, 8)
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    contraction = FourPoint(mat, SpinChannel.NONE, (3, 1, 1), 1, 1, False, True, True)
    u_loc = LocalInteraction(rng.standard_normal((o,) * 4))

    whole = sde_kernels.attach_dc_interaction(contraction, u_loc, per_wn=True).mat
    windows = [
        sde_kernels.attach_dc_interaction(contraction.take_wn_slice(w0, w0 + 2), u_loc, per_wn=True).mat
        for w0 in (0, 2, 4)
    ]

    batched = sde_kernels.attach_dc_interaction(contraction, u_loc).mat
    atol = ten_times_the_floor(whole)
    assert all(np.allclose(p, whole[..., w0 : w0 + 2, :], rtol=0, atol=atol) for p, w0 in zip(windows, (0, 2, 4)))
    assert np.allclose(whole, batched, atol=1e-5 * np.abs(batched).max())


def test_load_node_shared_local_vertex_streams_only_its_bosonic_window_on_any_node(monkeypatch):
    """With a window one rank alone or two ranks of a node map the file once and hold that window in the axis order."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    rng = np.random.default_rng(84)
    shape = (2, 2, 2, 2, 5, 4, 4)
    mat = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    load_calls = []

    def fake_load(*a, **k):
        load_calls.append(k.get("mmap_mode"))
        return mat.copy()

    monkeypatch.setattr(np, "load", fake_load)
    axes = (4, 0, 1, 5, 2, 3, 6)

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        out, win = sde_kernels.load_node_shared_local_vertex(
            node_comm, "unused.npy", SpinChannel.MAGN, axes=axes, w_window=(1, 3)
        )
        res = (out.mat.copy(), out.mat.transpose(axes).flags["C_CONTIGUOUS"])
        out.mat = None
        mpi_utils.free_shared_window(win, node_comm)
        return res

    single, win = sde_kernels.load_node_shared_local_vertex(
        create_comm_mock(), "unused.npy", SpinChannel.MAGN, axes=axes, w_window=(1, 3)
    )
    _, res = run_parallel(2, fn, hostnames=["n0", "n0"])
    held = [(single.mat, single.mat.transpose(axes).flags["C_CONTIGUOUS"]), *res]
    assert load_calls == ["r", "r"] and win is None
    assert all(np.array_equal(window, mat[..., 1:3, :, :]) and contiguous for window, contiguous in held)


def test_auxiliary_sum_with_slice_rhs_returns_the_sum_and_the_solutions_of_its_right_hand_sides():
    """With a per-slice hook the auxiliary sum also returns the solutions of the right-hand sides the hook builds."""
    config.sys.beta = 9.0
    rng = np.random.default_rng(31)
    o, q, nw, vn = 2, 2, 3, 8
    gamma = LocalFourPoint(rng.standard_normal((o,) * 4 + (nw, vn, vn)) + 0j, SpinChannel.DENS, 1, 2, False, True)
    chi0_inv = rng.standard_normal((q,) + (o,) * 4 + (nw, vn)) + 30.0 + 0j
    gchi0_q_inv = FourPoint(chi0_inv, SpinChannel.NONE, (q, 1, 1), 1, 1, False, True, True)
    u_loc = LocalInteraction(rng.standard_normal((o,) * 4), SpinChannel.NONE)

    total = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, gchi0_q_inv, u_loc)
    (solved,) = sde_kernels.create_auxiliary_chi_r_q_sum(gamma, gchi0_q_inv, u_loc, rhs=[total.scale(3.0, copy=True)])
    fused, fused_solved = sde_kernels.create_auxiliary_chi_r_q_sum(
        gamma, gchi0_q_inv, u_loc, slice_rhs=lambda i, w, b: [b.scale(3.0, copy=True)]
    )

    assert np.array_equal(fused.mat, total.mat) and len(fused_solved) == 1
    assert np.array_equal(fused_solved[0].mat, solved.mat)


def test_assemble_occupation_traces_every_orbital_and_hands_on_the_correlated_block(monkeypatch):
    """The filling counts the uncorrelated orbitals; occ and occ_k for Hartree-Fock are the correlated block."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, beta, mu, o = (4, 2, 1), 9.0, 0.4, np.array([0])
    nk_tot = int(np.prod(nk))
    config.lattice.nk = nk
    config.lattice.k_grid = SimpleNamespace(nk_tot=nk_tot, nk=nk)
    ek = emery_hk(nk)
    sigma = SelfEnergy(np.full((1, 1, 1, 1, 1, 12), 0.3 - 0.2j, dtype=np.complex64), beta=beta)
    n_ref, occ_ref, occ_k_ref = GreensFunction.get_occupation(sigma, mu, ek, beta, orbitals=o)

    def fn(comm, rank):
        d_full = mpi_utils.MpiDistributor(ntasks=nk_tot, comm=comm)
        ek_my = ek.reshape(-1, 3, 3)[d_full.my_slice].reshape(d_full.my_size, 1, 1, 3, 3)
        occ_k_my = GreensFunction.get_occupation(sigma, mu, ek_my, beta, real_dispersion=False, orbitals=o)[2]
        return sde_kernels.assemble_occupation(occ_k_my, d_full, orbitals=o)

    _, res = run_parallel(3, fn)
    for n_el, occ, occ_k in res:
        assert np.isclose(n_el, n_ref, rtol=0, atol=1e-12)
        assert occ.shape == (1, 1) and np.allclose(occ, occ_ref[:1, :1], rtol=0, atol=1e-12)
        assert np.allclose(occ_k, occ_k_ref[..., :1, :1], rtol=0, atol=1e-12)


def test_first_frequency_pole_ratio_uses_the_correlated_block_of_the_hybridized_greens_function():
    """With uncorrelated orbitals G(k, +-pi T) is the d block of the full inverse, not 1/(iv + mu - e - s)."""
    beta, mu, gamma_loc = 10.0, 0.4, 0.07
    sigma, _ = _single_band_sigma((4, 4, 1), 8, beta, seed=5)
    ek = emery_hk((4, 4, 1))
    config.sys.beta, config.lattice.hamiltonian = beta, SimpleNamespace(get_ek=lambda: ek)
    config.sys.correlated_orbitals = np.array([0])
    nu0, s = np.pi / beta, sigma.mat[:, 0, 0]

    def g_dd(iv, s_v):
        dyson = (iv + mu) * np.eye(3) - ek.reshape(-1, 3, 3)
        dyson[:, 0, 0] -= s_v
        return np.linalg.inv(dyson)[:, 0, 0]

    expected = gamma_loc * beta * np.mean(g_dd(1j * nu0, s[:, 8]) * g_dd(-1j * nu0, s[:, 7])).real
    assert np.isclose(nonlocal_sde.first_frequency_pole_ratio(sigma, mu, gamma_loc), expected, atol=1e-12)


def test_orbital_involution_is_restricted_to_the_correlated_orbitals():
    """A swap of two correlated orbitals is kept in subspace indices; one that maps a d onto a p orbital is dropped."""
    rng, pi = np.random.default_rng(3), np.array([2, 3, 0, 1])
    ek = rng.standard_normal((4, 2, 1, 4, 4)) + 1j * rng.standard_normal((4, 2, 1, 4, 4))
    ek = 0.5 * (ek + np.swapaxes(ek, -1, -2)[..., pi, :][..., pi])
    assert np.array_equal(sde_kernels.orbital_involution(ek, orbitals=np.array([0, 2])), [1, 0])
    assert sde_kernels.orbital_involution(ek, orbitals=np.array([0, 1])) is None
