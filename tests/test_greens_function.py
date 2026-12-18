# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems

from unittest.mock import MagicMock

import numpy as np
import pytest

import dgamore.config as config
import dgamore.greens_function as gf_module
import dgamore.mpi_utils as mpi_utils
import dgamore.n_point_base as npb
from dgamore.greens_function import GreensFunction, get_total_fill, update_mu
from dgamore.matsubara_frequencies import MFHelper
from dgamore.mpi_utils import MpiDistributor
from dgamore.self_energy import SelfEnergy
from tests.conftest import FAKE_MPI
from tests.conftest import emery_hk
from tests.conftest import run_parallel
from tests.conftest import traced_peak


def test_symmetrize_orbitals_already_symmetrized():
    """symmetrize_orbitals returns self and skips the private call when already symmetrized."""
    obj = GreensFunction(np.zeros((2, 2, 10)))

    obj._get_orbital_axes = MagicMock(return_value=(0, 1))
    obj.is_orbitally_symmetrized = MagicMock(return_value=True)
    obj._symmetrize_orbitals = MagicMock()

    orbitals = [1, 2]

    result = obj.symmetrize_orbitals(orbitals)

    assert result is obj
    obj.is_orbitally_symmetrized.assert_called_once_with(orbitals)
    obj._symmetrize_orbitals.assert_not_called()


def test_symmetrize_orbitals_calls_private():
    """symmetrize_orbitals delegates to _symmetrize_orbitals when not yet symmetrized."""
    obj = GreensFunction(np.zeros((2, 2, 10)))

    obj._get_orbital_axes = MagicMock(return_value=(1, 2))
    obj.is_orbitally_symmetrized = MagicMock(return_value=False)
    obj._symmetrize_orbitals = MagicMock(return_value="symmetrized_obj")

    orbitals = [1, 3]

    result = obj.symmetrize_orbitals(orbitals)

    obj.is_orbitally_symmetrized.assert_called_once_with(orbitals)
    obj._symmetrize_orbitals.assert_called_once_with(orbitals, (1, 2))
    assert result == "symmetrized_obj"


def test_is_orbitally_symmetrized_delegates():
    """is_orbitally_symmetrized delegates to _is_orbitally_symmetrized with the resolved orbital axes."""
    obj = GreensFunction(np.zeros((2, 2, 10)))

    obj._get_orbital_axes = MagicMock(return_value=(3, 4))
    obj._is_orbitally_symmetrized = MagicMock(return_value=True)

    orbitals = np.array([1, 2, 3])

    result = obj.is_orbitally_symmetrized(orbitals)

    obj._is_orbitally_symmetrized.assert_called_once_with(orbitals, (3, 4))
    assert result is True


def test_symmetrize_orbitals_empty_list():
    """symmetrize_orbitals on an empty orbital list returns self without symmetrizing."""
    obj = GreensFunction(np.zeros((2, 2, 10)))

    obj._get_orbital_axes = MagicMock(return_value=(0, 1))
    obj.is_orbitally_symmetrized = MagicMock(return_value=True)
    obj._symmetrize_orbitals = MagicMock()

    orbitals = []

    result = obj.symmetrize_orbitals(orbitals)

    assert result is obj
    obj._symmetrize_orbitals.assert_not_called()


@pytest.fixture
def greens_function():
    mat = np.zeros((1, 1, 1, 2, 2, 20))
    greens_function = GreensFunction(mat)

    greens_function._symmetrize_orbitals = MagicMock()
    greens_function._is_orbitally_symmetrized = MagicMock()
    greens_function.fit_smom = MagicMock()

    return greens_function


@pytest.mark.parametrize(
    "shape, expected_axes, compressed",
    [
        ((2, 2, 10), (0, 1), False),  # [o1,o2,v]
        ((3, 2, 2, 10), (1, 2), True),  # [k,o1,o2,v]
        ((2, 2, 2, 2, 2, 10), (3, 4), False),  # [kx,ky,kz,o1,o2,v]
    ],
)
def test_executes_symmetrization_if_not_already_symmetrized(shape, expected_axes, compressed, greens_function):
    """symmetrize_orbitals runs symmetrization with the layout-correct orbital axes when not yet symmetrized."""
    gf = greens_function
    gf.mat = np.zeros(shape)
    gf._has_compressed_q_dimension = compressed

    orbitals = [1, 2]
    gf._is_orbitally_symmetrized.return_value = False

    assert gf._get_orbital_axes() == expected_axes
    _ = greens_function.symmetrize_orbitals(orbitals)

    gf._is_orbitally_symmetrized.assert_called_once_with(orbitals, expected_axes)
    gf._symmetrize_orbitals.assert_called_once_with(orbitals, expected_axes)


@pytest.mark.parametrize(
    "shape, expected_axes, compressed",
    [
        ((2, 2, 10), (0, 1), False),  # [o1,o2,v]
        ((3, 2, 2, 10), (1, 2), True),  # [k,o1,o2,v]
        ((2, 2, 2, 2, 2, 10), (3, 4), False),  # [kx,ky,kz,o1,o2,v]
    ],
)
def test_does_not_executes_symmetrization_if_already_symmetrized(shape, expected_axes, compressed, greens_function):
    """symmetrize_orbitals skips symmetrization when the object is already symmetrized."""
    gf = greens_function
    gf.mat = np.zeros(shape)
    gf._has_compressed_q_dimension = compressed

    orbitals = [1, 2]
    gf._is_orbitally_symmetrized.return_value = True

    _ = greens_function.symmetrize_orbitals(orbitals)
    assert gf._get_orbital_axes() == expected_axes

    gf._is_orbitally_symmetrized.assert_called_once_with(orbitals, expected_axes)
    gf._symmetrize_orbitals.assert_not_called()


def _toy_inputs():
    nk = (2, 2, 1)
    nbands, niv = 1, 8
    beta, mu = 5.0, 0.3
    ek = np.zeros((*nk, nbands, nbands))
    # SelfEnergy stored with a single compressed q axis [k, o1, o2, v], as the pipeline produces it.
    sig = SelfEnergy(
        np.zeros((int(np.prod(nk)), nbands, nbands, 2 * niv)), nk=nk, has_compressed_q_dimension=True, beta=beta
    )
    return nk, ek, sig, beta, mu


def test_get_g_full_stores_beta_mu_and_does_not_read_config(monkeypatch):
    """get_g_full stores the injected beta/mu instead of reading config.sys."""
    nk, ek, sig, beta, mu = _toy_inputs()
    monkeypatch.setattr(config.sys, "beta", 999.0)
    monkeypatch.setattr(config.sys, "mu", 999.0)
    g = GreensFunction.get_g_full(sig, mu, ek, beta)
    assert g._beta == beta
    assert g._mu == mu


@pytest.mark.parametrize("orbitals", [None, np.array([0, 2])])
def test_get_g_full_mirrors_the_negative_frequencies_from_the_positive_ones_bit_for_bit(orbitals):
    """G(k, -v) = G(k, v)^dagger bit for bit, with G(k, v) the inverse Dyson matrix of the positive frequencies, so a
    self-energy whose negative frequencies break its Hermiticity leaves G unchanged."""
    nk, nb, niv, beta, mu = (3, 2, 1), 3, 5, 5.0, 0.3
    rng = np.random.default_rng(7)
    ek = rng.standard_normal((*nk, nb, nb)) + 1j * rng.standard_normal((*nk, nb, nb))
    ek = 0.5 * (ek + np.conj(ek.swapaxes(-1, -2)))
    ns = nb if orbitals is None else len(orbitals)
    shape = (int(np.prod(nk)), ns, ns, 2 * niv)
    sig_mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    broken = sig_mat.copy()
    broken[..., :niv] += 1e-3

    def build(mat):
        sig = SelfEnergy(mat, nk=nk, has_compressed_q_dimension=True, beta=beta)
        return GreensFunction.get_g_full(sig, mu, ek, beta, orbitals=orbitals).mat

    g = build(sig_mat)
    assert np.array_equal(g[..., :niv], np.conj(g[..., niv:][..., ::-1].swapaxes(-3, -2)))
    assert np.array_equal(build(broken), g)
    dyson = (1j * MFHelper.vn(niv, beta)[niv:] * np.eye(nb)[..., None]) + (mu * np.eye(nb) - ek)[..., None]
    rows = (slice(None), slice(None)) if orbitals is None else (orbitals[:, None], orbitals)
    dyson[(..., *rows, slice(None))] -= sig_mat.reshape(*nk, ns, ns, 2 * niv)[..., niv:]
    inverse = GreensFunction._invert_last_orbital_block(dyson)[(..., *rows, slice(None))]
    assert np.allclose(g[..., niv:], inverse, rtol=0, atol=1e-6)


@pytest.mark.parametrize("size", [1, 2, 3, 7])
@pytest.mark.parametrize("orbitals", [None, np.array([0, 2])])
def test_get_g_full_on_root_gives_rank_0_the_bits_of_the_build_on_one_rank(size, orbitals, monkeypatch):
    """With every rank inverting its share of the momenta, rank 0 holds the Green's function of the one-rank build."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, beta, mu = (3, 2, 1), 3, 5, 5.0, 0.3
    rng = np.random.default_rng(7)
    ek = rng.standard_normal((*nk, nb, nb)) + 1j * rng.standard_normal((*nk, nb, nb))
    ns = nb if orbitals is None else len(orbitals)
    shape = (*nk, ns, ns, 2 * niv)
    sig_mat = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    sig = SelfEnergy(sig_mat, nk=nk, beta=beta)
    expected = GreensFunction.get_g_full(sig, mu, ek, beta, orbitals=orbitals)

    def fn(comm, rank):
        return GreensFunction.get_g_full_on_root(comm, sig if rank == 0 else None, mu, ek, beta, orbitals=orbitals)

    g, *others = run_parallel(size, fn)[1]
    assert others == [None] * (size - 1)
    assert g.mat.dtype == expected.mat.dtype and np.array_equal(g.mat, expected.mat)
    assert g._sigma is sig and g._ek is ek and (g.nq, g._beta, g._mu) == (nk, beta, mu)


def test_get_fill_nonlocal_caches_and_does_not_write_config(monkeypatch):
    """get_fill_nonlocal caches filling on the object and leaves config.sys untouched."""
    nk, ek, sig, beta, mu = _toy_inputs()
    sentinel = object()
    monkeypatch.setattr(config.sys, "n", sentinel)
    monkeypatch.setattr(config.sys, "occ", sentinel)
    monkeypatch.setattr(config.sys, "occ_k", sentinel)

    g = GreensFunction.get_g_full(sig, mu, ek, beta)
    n, occ, occ_k = g.get_fill_nonlocal()

    assert g.n is n
    assert g.occ is occ
    assert g.occ_k is occ_k

    # the global config must be untouched
    assert config.sys.n is sentinel
    assert config.sys.occ is sentinel
    assert config.sys.occ_k is sentinel


def test_energies_use_injected_state_not_config(monkeypatch):
    """Kinetic and potential energies are computed from injected state, not from config.sys."""
    nk, ek, sig, beta, mu = _toy_inputs()
    monkeypatch.setattr(config.sys, "beta", 999.0)
    monkeypatch.setattr(config.sys, "mu", 999.0)
    monkeypatch.setattr(config.sys, "occ_k", None)

    g = GreensFunction.get_g_full(sig, mu, ek, beta)
    g.get_fill_nonlocal()
    # zero dispersion -> zero kinetic energy, computed from the injected state despite the poisoned config
    assert g.get_ekin() == 0.0
    assert np.isfinite(g.get_epot())


def _make_complex_hopping_ek(nk: tuple) -> np.ndarray:
    """Builds a two-site dispersion whose inter-site hopping ``0.3 + 0.7 e^{ik_x}`` is complex, with H(-k) = H(k)^*."""
    kx = 2 * np.pi * np.arange(nk[0]) / nk[0]
    ek = np.zeros((*nk, 2, 2), dtype=np.complex128)
    ek[..., 0, 0] = -2 * np.cos(kx)[:, None, None]
    ek[..., 1, 1] = 0.5
    ek[..., 0, 1] = (0.3 + 0.7 * np.exp(1j * kx))[:, None, None]
    ek[..., 1, 0] = np.conj(ek[..., 0, 1])
    return ek


def test_get_fill_nonlocal_is_the_fermi_dirac_density_of_a_complex_hopping_dispersion():
    """Without a self-energy the k-resolved occupation is f(beta (H(k) - mu)) of the complex H(k), for any box."""
    nk, niv, beta, mu = (4, 1, 1), 8, 5.0, 0.2
    ek = _make_complex_hopping_ek(nk)
    sig = SelfEnergy(np.zeros((int(np.prod(nk)), 2, 2, 2 * niv)), nk=nk, has_compressed_q_dimension=True, beta=beta)
    _, _, occ_k = GreensFunction.get_g_full(sig, mu, ek, beta).get_fill_nonlocal()
    eps, vecs = np.linalg.eigh(beta * (ek - mu * np.eye(2)))
    exact = (vecs / (1 + np.exp(eps))[..., None, :]) @ np.conj(np.swapaxes(vecs, -1, -2))
    assert np.allclose(occ_k, exact, atol=1e-5)


def test_get_fill_nonlocal_keeps_the_real_arithmetic_for_a_real_dispersion():
    """A real dispersion is occupied with the real-part arithmetic f(Re h) + Re(G - G_model), bit for bit."""
    from dgamore.greens_function import fermi_dirac_density

    nk, nb, niv, beta, mu = (2, 2, 1), 2, 6, 5.0, 0.3
    rng = np.random.default_rng(3)
    ek = rng.standard_normal((*nk, nb, nb))
    ek = 0.5 * (ek + ek.swapaxes(-1, -2)) + 0j
    shape = (int(np.prod(nk)), nb, nb, 2 * niv)
    sig_mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    sig = SelfEnergy(sig_mat, nk=nk, has_compressed_q_dimension=True, beta=beta)
    g = GreensFunction.get_g_full(sig, mu, ek, beta)
    _, _, occ_k = g.get_fill_nonlocal()
    iv_bands, mu_bands = g._get_g_params_local()
    model = iv_bands[None, None, None] + mu_bands[None, None, None] - ek[..., None] - sig.smom[0][..., None]
    g_model = GreensFunction._invert_last_orbital_block(model)
    box = np.sum(g._get_gfull_mat().real - g_model.real, axis=-1) / beta
    ref = fermi_dirac_density(ek.real + sig.smom[0][None, None, None] - mu * np.eye(nb), beta) + box
    ref.real[np.abs(ref) < 1e-12] = 0.0
    assert np.array_equal(occ_k, ref)


def test_fermi_dirac_density_matches_diagonal_matmul_reference():
    """fermi_dirac_density (column-scaling) equals the explicit V diag(f) V^-1 construction, bit-for-bit."""
    from dgamore.greens_function import fermi_dirac_density

    rng = np.random.default_rng(0)
    a = rng.standard_normal((5, 3, 3))
    h = 0.5 * (a + a.swapaxes(-1, -2))
    beta = 7.0
    eigvals, eigvecs = np.linalg.eig(beta * h)
    d = np.empty_like(eigvals)
    m = eigvals > 0
    d[m] = np.exp(-eigvals[m]) / (1 + np.exp(-eigvals[m]))
    d[~m] = 1 / (1 + np.exp(eigvals[~m]))
    ref = eigvecs @ np.einsum("...i,ij->...ij", d, np.eye(3, dtype=d.dtype)) @ np.linalg.inv(eigvecs)
    assert np.array_equal(fermi_dirac_density(h, beta), ref)


def test_get_epot_e_corr_einsum_matches_transposed_product_reference():
    """get_epot's correlation term (fused einsum) matches the explicit transposed-product form (multi-band)."""
    nk = (2, 2, 1)
    nb, niv = 2, 6
    beta, mu = 5.0, 0.3
    rng = np.random.default_rng(1)
    ek = rng.standard_normal((*nk, nb, nb))
    ek = 0.5 * (ek + ek.swapaxes(-1, -2))
    sig_mat = rng.standard_normal((int(np.prod(nk)), nb, nb, 2 * niv)) + 1j * rng.standard_normal(
        (int(np.prod(nk)), nb, nb, 2 * niv)
    )
    sig = SelfEnergy(sig_mat, nk=nk, has_compressed_q_dimension=True, beta=beta)
    g = GreensFunction.get_g_full(sig, mu, ek, beta)
    g.get_fill_nonlocal()

    smom0 = sig.smom[0]
    dsigma = g._sigma.decompress_q_dimension().mat - smom0[..., None]
    e_corr_ref = (dsigma * g.decompress_q_dimension().transpose_orbitals().mat).sum().real / beta
    e_corr_new = np.einsum("...abv,...bav->...", dsigma, g.decompress_q_dimension().mat).sum().real / beta
    assert np.allclose(e_corr_new, e_corr_ref, atol=1e-5)
    assert np.isfinite(g.get_epot())


@pytest.mark.parametrize("complex_hopping", [False, True])
def test_non_interacting_mu_holds_the_filling_in_the_fermi_sum_of_the_bands(complex_hopping):
    """The non-interacting mu puts the Fermi sum 2 mean_k sum_b f(eps_b(k) - mu) of the band energies on the filling."""
    rng = np.random.default_rng(11)
    h = rng.standard_normal((4, 3, 1, 2, 2)) + (1j if complex_hopping else 0.0) * rng.standard_normal((4, 3, 1, 2, 2))
    ek = h + np.conj(np.swapaxes(h, -1, -2))
    beta, filling = 7.0, 1.3

    mu = gf_module.non_interacting_mu(ek, filling, beta)

    bands = np.linalg.eigvalsh(ek.reshape(-1, 2, 2))
    assert np.isclose(2 * np.mean(np.sum(1 / (1 + np.exp(beta * (bands - mu))), axis=-1)), filling, atol=1e-10)


def test_update_mu_without_logger_is_silent_on_failure():
    """update_mu with logger=None returns the input mu silently when root-finding fails."""
    nk, ek, sig, beta, mu = _toy_inputs()
    # an impossible target filling forces the RuntimeError branch; logger=None must not raise
    out = update_mu(mu, 1e9, ek, sig.mat, beta, sig.smom[0], logger=None)
    assert out == mu


def test_update_mu_with_logger_warns_on_failure():
    """update_mu logs a warning and returns the input mu when no root exists for the target filling."""
    nk, ek, sig, beta, mu = _toy_inputs()
    logger = MagicMock()
    out = update_mu(mu, 1e9, ek, sig.mat, beta, sig.smom[0], logger=logger)
    assert out == mu
    logger.warning.assert_called_once()


def test_update_mu_falls_back_to_bracketed_search_when_newton_fails(monkeypatch):
    """update_mu recovers the true root through the bracketed Brent search when the Newton solver fails."""
    from dgamore.greens_function import root_fun

    nk, ek, sig, beta, mu = _toy_inputs()
    target = root_fun(mu + 1.3, 0.0, ek, sig.mat, beta, sig.smom[0])
    with monkeypatch.context() as mp:
        mp.setattr("dgamore.greens_function.opt.newton", MagicMock(side_effect=RuntimeError))
        out = update_mu(mu, target, ek, sig.mat, beta, sig.smom[0])
    assert np.allclose(out, mu + 1.3, atol=1e-5)


def test_update_mu_rejects_a_false_newton_root_via_the_residual_check(monkeypatch):
    """update_mu discards a Newton result whose filling residual is large and finds the actual root instead."""
    from dgamore.greens_function import root_fun

    nk, ek, sig, beta, mu = _toy_inputs()
    target = root_fun(mu + 1.3, 0.0, ek, sig.mat, beta, sig.smom[0])
    with monkeypatch.context() as mp:
        mp.setattr("dgamore.greens_function.opt.newton", MagicMock(return_value=mu - 60.0))
        out = update_mu(mu, target, ek, sig.mat, beta, sig.smom[0])
    assert np.allclose(out, mu + 1.3, atol=1e-5)


def test_update_mu_logs_bracketed_fallback_at_info_level(monkeypatch):
    """update_mu logs the bracketed fallback at info level, not warning, when Newton fails but a root exists."""
    from dgamore.greens_function import root_fun

    nk, ek, sig, beta, mu = _toy_inputs()
    target = root_fun(mu + 1.3, 0.0, ek, sig.mat, beta, sig.smom[0])
    logger = MagicMock()
    with monkeypatch.context() as mp:
        mp.setattr("dgamore.greens_function.opt.newton", MagicMock(side_effect=RuntimeError))
        update_mu(mu, target, ek, sig.mat, beta, sig.smom[0], logger=logger)
    logger.info.assert_called_once()
    logger.warning.assert_not_called()


def test_find_mu_bracket_encloses_the_nearest_root(monkeypatch):
    """_find_mu_bracket returns an interval around the root closest to the start, excluding the farther one."""
    import dgamore.greens_function as gf_module
    from dgamore.greens_function import _find_mu_bracket

    mu = 0.3
    with monkeypatch.context() as mp:
        mp.setattr(gf_module, "root_fun", lambda x, *a: (x - (mu + 0.1)) * (x - (mu + 3.0)))
        lo, hi = _find_mu_bracket(mu, ())
    assert lo < mu + 0.1 < hi and hi < mu + 3.0


def test_find_mu_bracket_returns_none_without_sign_change():
    """_find_mu_bracket gives up with None when the filling residual never changes sign."""
    from dgamore.greens_function import _find_mu_bracket

    nk, ek, sig, beta, mu = _toy_inputs()
    assert _find_mu_bracket(mu, (1e9, ek, sig.mat, beta, sig.smom[0])) is None


def test_update_mu_forwards_newton_tolerance(monkeypatch):
    """update_mu passes its tol through to the Newton solver (default 1e-6, probes tighten to 1e-10)."""
    nk, ek, sig, beta, mu = _toy_inputs()
    newton = MagicMock(return_value=mu)
    with monkeypatch.context() as mp:
        mp.setattr("dgamore.greens_function.opt.newton", newton)
        update_mu(mu, 1.0, ek, sig.mat, beta, sig.smom[0])
        assert newton.call_args.kwargs["tol"] == 1e-6
        update_mu(mu, 1.0, ek, sig.mat, beta, sig.smom[0], tol=1e-10)
        assert newton.call_args.kwargs["tol"] == 1e-10


def _causal_mu_inputs(n_bands: int, nk: tuple) -> tuple:
    """Hermitian complex dispersion and a causal complex64 Sigma = s0 + a_k / (i v) with positive k-weights a_k."""
    rng = np.random.default_rng(n_bands)
    beta, n_k = 8.0, int(np.prod(nk))
    h = rng.standard_normal((*nk, n_bands, n_bands)) + 0.3j * rng.standard_normal((*nk, n_bands, n_bands))
    b = rng.standard_normal((n_k, n_bands, n_bands))
    s0 = np.diag(rng.uniform(0.5, 1.0, n_bands))
    sig = s0[..., None] + 0.2 * (b @ b.swapaxes(-1, -2))[..., None] / (1j * MFHelper.vn(24, beta))
    return 0.5 * (h + np.conj(h.swapaxes(-1, -2))), sig.astype(np.complex64), beta, s0


@pytest.mark.parametrize(
    "n_bands, nk, size", [(1, (3, 2, 2), 1), (1, (3, 2, 2), 2), (2, (3, 2, 2), 3), (3, (3, 2, 2), 7), (3, (2, 2, 1), 7)]
)
def test_distributed_mu_search_is_bit_identical_to_the_serial_search(monkeypatch, n_bands, nk, size):
    """Every rank's k-averaged G, filling and mu equal the serial evaluation bit for bit, empty ranks included."""
    ek, sig, beta, s0 = _causal_mu_inputs(n_bands, nk)
    invert, ordered_sum = GreensFunction._invert_last_orbital_block, MpiDistributor.ordered_sum
    inverses, g_locs = [], []
    with monkeypatch.context() as mp:
        spy_inverse = staticmethod(lambda m: inverses.append(invert(m)) or inverses[-1])
        mp.setattr(GreensFunction, "_invert_last_orbital_block", spy_inverse)
        fill = get_total_fill(0.4, ek, sig, beta, s0)
    mu = update_mu(0.1, fill, ek, sig, beta, s0)

    def spy(dist, rows):
        total = ordered_sum(dist, rows)
        g_locs.append((dist.my_rank, total / dist.ntasks))
        return total

    def fn(comm, rank):
        d = MpiDistributor(ntasks=sig.shape[0], comm=comm)
        fill_rank = get_total_fill(0.4, ek, sig[d.my_slice], beta, s0, d)
        return fill_rank, update_mu(0.1, fill, ek, sig[d.my_slice], beta, s0, mpi_dist=d)

    monkeypatch.setattr(MpiDistributor, "ordered_sum", spy)
    _, res = run_parallel(size, fn)
    first = dict(reversed(g_locs))  # each rank's first g_loc is the evaluation at mu = 0.4
    assert np.allclose(mu, 0.4, atol=1e-5) and np.array_equal(res, [(fill, mu)] * size)
    assert len(first) == size and all(np.array_equal(g, np.mean(inverses[1], axis=0)) for g in first.values())


@pytest.mark.parametrize("n_bands, nk, size", [(2, (3, 2, 2), 3), (3, (2, 2, 1), 7)])
def test_distributed_mu_fallback_search_is_bit_identical_to_the_serial_search(monkeypatch, n_bands, nk, size):
    """With Newton failing, the Brent search and the rootless return give the serial mu on every rank."""
    ek, sig, beta, s0 = _causal_mu_inputs(n_bands, nk)
    targets = (get_total_fill(0.4, ek, sig, beta, s0), 2.0 * n_bands + 1.0)

    def fn(comm, rank):
        d = MpiDistributor(ntasks=sig.shape[0], comm=comm)
        return [update_mu(0.1, t, ek, sig[d.my_slice], beta, s0, mpi_dist=d) for t in targets]

    with monkeypatch.context() as mp:
        mp.setattr("dgamore.greens_function.opt.newton", MagicMock(side_effect=RuntimeError))
        serial = [update_mu(0.1, t, ek, sig, beta, s0) for t in targets]
        _, res = run_parallel(size, fn)
    assert np.allclose(serial[0], 0.4, atol=1e-5) and serial[1] == 0.1 and np.array_equal(res, [serial] * size)


@pytest.mark.parametrize("size", [1, 3])
def test_mu_search_on_the_star_weighted_wedge_matches_the_search_on_the_whole_grid(monkeypatch, size):
    """For a dispersion and self-energy obeying the point group the irreducible momenta give the grid's filling, mu."""
    from dgamore import brillouin_zone as bz

    nk, beta = (4, 4, 1), 8.0
    kx, ky, _ = np.meshgrid(*(2 * np.pi * np.arange(n) / n for n in nk), indexing="ij")
    ek = np.zeros(nk + (2, 2), dtype=complex)
    ek[..., 0, 0] = -2.0 * np.cos(kx) - 0.6 * np.cos(ky)
    ek[..., 1, 1] = -2.0 * np.cos(ky) - 0.6 * np.cos(kx)
    ek[..., 0, 1] = ek[..., 1, 0] = 0.3 * np.sin(kx) * np.sin(ky)
    grid = bz.KGrid(nk, [bz.KnownSymmetries.AUTO])
    grid.specify_auto_symmetries(ek)
    s0 = 0.7 * np.eye(2)
    h = ek.reshape(-1, 2, 2)
    sig = (s0[..., None] + 0.2 * (h @ h)[..., None] / (1j * MFHelper.vn(24, beta))).astype(np.complex64)
    wedge = (grid.irrk_ind, grid.irrk_count)
    fill = get_total_fill(0.4, ek, sig, beta, s0)
    mu = update_mu(0.1, fill, ek, sig, beta, s0)
    inverted, invert = [], GreensFunction._invert_last_orbital_block
    monkeypatch.setattr(
        GreensFunction, "_invert_last_orbital_block", staticmethod(lambda m: inverted.append(m.shape[0]) or invert(m))
    )

    def fn(comm, rank):
        d = MpiDistributor(ntasks=grid.nk_irr, comm=comm)
        rows = sig[grid.irrk_ind[d.my_slice]]
        return get_total_fill(0.4, ek, rows, beta, s0, d, wedge=wedge), update_mu(
            0.1, fill, ek, rows, beta, s0, mpi_dist=d, wedge=wedge
        )

    _, res = run_parallel(size, fn)
    assert grid.nk_irr < grid.nk_tot and max(inverted) <= grid.nk_irr
    assert np.allclose([r[0] for r in res], fill, rtol=0, atol=1e-6) and np.allclose(
        [r[1] for r in res], mu, rtol=0, atol=1e-6
    )
    assert np.isclose(get_total_fill(0.4, ek, sig[grid.irrk_ind], beta, s0, wedge=wedge), fill, rtol=0, atol=1e-6)


def test_model_epot_chunked_matches_unchunked_reference(monkeypatch):
    """_model_epot with a tiny chunk budget equals the single-pass reference: bounding temporaries keeps the tail."""
    import dgamore.greens_function as gf_module
    from dgamore.matsubara_frequencies import MFHelper

    nk, nb, niv, beta, mu = (2, 2, 1), 2, 6, 5.0, 0.3
    rng = np.random.default_rng(2)
    ek = rng.standard_normal((*nk, nb, nb))
    ek = 0.5 * (ek + ek.swapaxes(-1, -2))
    sig_mat = rng.standard_normal((int(np.prod(nk)), nb, nb, 2 * niv)) + 1j * rng.standard_normal(
        (int(np.prod(nk)), nb, nb, 2 * niv)
    )
    sig = SelfEnergy(sig_mat, nk=nk, has_compressed_q_dimension=True, beta=beta)
    g = GreensFunction.get_g_full(sig, mu, ek, beta)
    smom0, smom1 = sig.smom

    h = (ek + smom0[None, None, None]).reshape(int(np.prod(nk)), nb, nb)
    lam, u = np.linalg.eig(h)
    smom1_rot = np.linalg.inv(u) @ smom1 @ u
    iv = 1j * MFHelper.vn(37, beta)
    g_diag = 1.0 / (iv[None, :] + mu - lam[:, :, None])
    ref = (-np.einsum("kii,kiv->kv", smom1_rot, g_diag) / iv[None, :]).sum().real / beta

    monkeypatch.setattr(gf_module, "MODEL_EPOT_CHUNK_ELEMENTS", 50)
    assert np.allclose(g._model_epot(smom0, smom1, 37, beta), ref, atol=1e-10)


def _chunking_inputs(complex_ek: bool, local_sigma: bool, nk=(3, 4, 2), nb=3, niv=9):
    """A complex64 self-energy (momentum-local or on every momentum) and a Hermitian dispersion, complex or real."""
    rng = np.random.default_rng(5 + 2 * complex_ek + local_sigma)
    shape = (1, 1, 1) if local_sigma else nk
    mat = (rng.standard_normal((*shape, nb, nb, 2 * niv)) * 0.2 - 0.6j).astype(np.complex64)
    sigma = SelfEnergy(0.5 * (mat + mat.swapaxes(-2, -3)), shape, beta=7.3)
    h = rng.standard_normal((*nk, nb, nb)) + (1j * rng.standard_normal((*nk, nb, nb)) if complex_ek else 0)
    return sigma, (0.5 * (h + h.conj().swapaxes(-1, -2))).astype(np.complex128)


def test_energies_with_momentum_weights_are_those_of_every_momentum_repeated_by_its_weight():
    """Kinetic and potential energy sums weighted per momentum equal the sums over the momenta repeated by weight."""
    sigma, ek = _chunking_inputs(complex_ek=True, local_sigma=False, nk=(4, 1, 1), nb=2)
    weights, mu, beta = np.array([1, 3, 2, 1]), 0.37, 7.3
    repeated = np.repeat(np.arange(4), weights)

    def energy_sums(rows, momentum_weights):
        part = SelfEnergy(sigma.mat[rows].copy(), (len(rows), 1, 1), beta=beta)
        part._smom0, part._smom1 = sigma.smom  # one pair of moments, as the ranks of a distributed evaluation share
        g = GreensFunction.get_g_full(part, mu, ek[rows], beta)
        g.get_fill_nonlocal()
        return np.array([g.get_ekin(momentum_weights), g.get_epot(200, momentum_weights)]) * len(rows)

    plain = energy_sums(np.arange(4), None)
    weighted = energy_sums(np.arange(4), weights)
    # to the rounding of the complex64 traces, which the weights promote to double precision
    assert np.allclose(weighted, energy_sums(repeated, None), rtol=1e-6, atol=0.0)
    assert not np.allclose(weighted, plain, rtol=1e-3, atol=0.0)
    assert np.allclose(energy_sums(np.arange(4), np.ones(4)), plain, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("complex_ek", [True, False])
@pytest.mark.parametrize("local_sigma", [True, False])
@pytest.mark.parametrize("nk", [(3, 4, 2), (13, 1, 1)])
def test_occupation_and_energies_do_not_depend_on_the_momentum_chunking(monkeypatch, complex_ek, local_sigma, nk):
    """Momentum chunks of one momentum up to all of them give the occupation, filling and energies bit for bit,
    also on a grid of single-momentum planes, where a lone momentum would change the energy trace's einsum."""
    import dgamore.greens_function as gf_module

    sigma, ek = _chunking_inputs(complex_ek, local_sigma, nk=nk)
    mu, beta = np.float64(0.37), np.float64(7.3)

    def evaluate(chunk):
        monkeypatch.setattr(gf_module, "_MOMENTUM_CHUNK_ELEMENTS", chunk)
        g = GreensFunction.get_g_full(sigma.copy(), mu, ek, beta)
        fill = g.get_fill_nonlocal()
        return (
            fill,
            (g.get_ekin(), g.get_epot(niv_asympt=200)),
            GreensFunction.get_occupation(sigma.copy(), mu, ek, beta),
        )

    ref_fill, ref_energies, _ = evaluate(10**9)
    for chunk in (1, 6 * 3 * 3 * 2 * 9):
        fill, energies, direct = evaluate(chunk)
        assert energies == ref_energies
        for got in (fill, direct):
            assert got[0] == ref_fill[0]
            assert all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(got[1:], ref_fill[1:]))


def test_get_occupation_is_get_fill_nonlocal_without_building_the_green_function(monkeypatch):
    """The direct occupation equals the one of get_g_full's Green's function, builds none and, like get_g_full,
    leaves the self-energy in its uncompressed momentum layout."""
    nk, nb, niv, beta, mu = (2, 3, 1), 2, 7, 6.0, 0.25
    rng = np.random.default_rng(8)
    shape = (int(np.prod(nk)), nb, nb, 2 * niv)
    sig = SelfEnergy(rng.standard_normal(shape) - 0.5j, nk=nk, has_compressed_q_dimension=True, beta=beta)
    ek = _make_complex_hopping_ek(nk)
    ref = GreensFunction.get_g_full(sig.copy(), mu, ek, beta).get_fill_nonlocal()
    monkeypatch.setattr(GreensFunction, "get_g_full", MagicMock(side_effect=AssertionError("G was built")))
    got = GreensFunction.get_occupation(sig, mu, ek, beta)
    assert got[0] == ref[0] and np.array_equal(got[1], ref[1]) and np.array_equal(got[2], ref[2])
    assert not sig.has_compressed_q_dimension


def test_occupation_of_a_real_slice_of_a_complex_dispersion_takes_the_given_arithmetic():
    """A real-H(k) momentum of a complex dispersion, told the dispersion is complex, gives its whole-grid occupation."""
    nb, niv, beta, mu = 2, 6, 7.0, 0.3
    rng = np.random.default_rng(12)
    sig = SelfEnergy((rng.standard_normal((1, 1, 1, nb, nb, 2 * niv)) * 0.2 - 0.6j).astype(np.complex64), beta=beta)
    ek = _make_complex_hopping_ek((4, 1, 1))
    whole = GreensFunction.get_occupation(sig.copy(), mu, ek, beta)[2]
    direct = GreensFunction.get_occupation(sig.copy(), mu, ek[:1], beta, real_dispersion=False)[2]
    filled = GreensFunction.get_g_full(sig.copy(), mu, ek[:1], beta).get_fill_nonlocal(real_dispersion=False)[2]
    assert np.abs(whole[:1].imag).max() > 1e-3
    assert np.array_equal(direct, whole[:1]) and np.array_equal(filled, whole[:1])


def test_get_occupation_refuses_a_self_energy_on_other_momenta():
    """A momentum-resolved self-energy must sit on the dispersion's momenta (a momentum-local one broadcasts)."""
    sigma, ek = _chunking_inputs(True, False, nk=(8, 1, 1))
    with pytest.raises(ValueError, match=r"momenta \(8, 1, 1\), the dispersion \(3, 1, 1\)"):
        GreensFunction.get_occupation(sigma, 0.3, ek[:3], 7.3)
    sigma, ek = _chunking_inputs(True, False, nk=(2, 3, 1))
    with pytest.raises(ValueError, match="the dispersion"):  # as many momenta, but on another grid
        GreensFunction.get_occupation(sigma, 0.3, ek.reshape(3, 2, 1, *ek.shape[3:]), 7.3)


@pytest.mark.parametrize("nb, n_orbitals", [(2, 2), (1, 3)])
def test_get_occupation_holds_the_modeled_momentum_chunks_not_the_whole_box(monkeypatch, nb, n_orbitals):
    """Beyond the momentum-sized arrays the occupation holds about three chunk-sized arrays, within the estimator's
    occupation transient, a small fraction of one Green's function on the whole box."""
    import tracemalloc

    import dgamore.greens_function as gf_module
    from dgamore import memory_estimator

    monkeypatch.setattr(gf_module, "_MOMENTUM_CHUNK_ELEMENTS", 2**12)
    monkeypatch.setattr(memory_estimator, "GF_MOMENTUM_CHUNK_ELEMENTS", 2**12)
    n_k, niv, beta = 64, 400, 9.0
    orbitals = None if n_orbitals == nb else np.arange(nb)
    rng = np.random.default_rng(4)
    mat = (rng.standard_normal((1, 1, 1, nb, nb, 2 * niv)) * 0.1 - 0.4j).astype(np.complex64)
    sigma = SelfEnergy(mat, (1, 1, 1), beta=beta)
    h = rng.standard_normal((n_k, n_orbitals, n_orbitals)) + 1j * rng.standard_normal((n_k, n_orbitals, n_orbitals))
    ek = (0.5 * (h + h.conj().swapaxes(-1, -2))).reshape(n_k, 1, 1, n_orbitals, n_orbitals)
    tracemalloc.start()
    GreensFunction.get_occupation(sigma, 0.4, ek, beta, orbitals=orbitals)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    whole_box = n_k * n_orbitals**2 * 2 * niv * 16
    # the momentum-sized arrays (density matrix, frequency sums, occupation) and the frequency grid on the bands
    small = 6 * n_k * n_orbitals**2 * 16 + 2 * n_orbitals**2 * 2 * niv * 16
    transient = memory_estimator._green_function_transients(n_k, n_orbitals, 2 * niv)[1]
    assert peak <= transient + small < 0.2 * whole_box


def test_chunk_constants_are_mirrored_by_the_memory_estimator():
    """The estimator models the chunk sizes and the tail frequency count this module runs with."""
    import inspect

    import dgamore.greens_function as gf_module
    from dgamore import memory_estimator

    assert memory_estimator.GF_MOMENTUM_CHUNK_ELEMENTS == gf_module._MOMENTUM_CHUNK_ELEMENTS
    assert memory_estimator.GF_FREQUENCY_CHUNK_ELEMENTS == gf_module.MODEL_EPOT_CHUNK_ELEMENTS
    niv_asympt = inspect.signature(GreensFunction.get_epot).parameters["niv_asympt"].default
    assert memory_estimator.EPOT_NIV_ASYMPT == niv_asympt


def _dense_inputs(nk=(4, 4, 1), nbands=2, niv=256, beta=10.0, mu=0.3, seed=0):
    """Random hermitian dispersion and a decaying self-energy on a k-grid large enough to make memory peaks visible."""
    rng = np.random.default_rng(seed)
    nk_tot = int(np.prod(nk))
    ek = rng.standard_normal((*nk, nbands, nbands))
    ek = ek + ek.swapaxes(-1, -2)
    iv = 1j * (2 * np.arange(-niv, niv) + 1) * np.pi / beta
    tail = 0.5 / iv
    sig_mat = 0.1 * rng.standard_normal((nk_tot, nbands, nbands, 2 * niv)) + 0.2 + tail[None, None, None, :]
    sig = SelfEnergy(sig_mat.astype(np.complex128), nk=nk, has_compressed_q_dimension=True, beta=beta)
    return nk, ek, sig, beta, mu


def _reference_fill_nonlocal(sig, mu, ek, beta):
    """Brute-force k-resolved occupation: full [k, o, o, v] G and model G, summed over the whole frequency box."""
    from dgamore.greens_function import fermi_dirac_density

    nb, niv = sig.n_bands, sig.niv
    iv = 1j * MFHelper.vn(niv, beta)
    eye = np.eye(nb)
    iv_bands = (iv[None, None, :] * eye[..., None])[None, None, None]
    mu_bands = (mu * eye)[None, None, None, :, :, None]
    smom0 = sig.smom[0]
    sig_mat = sig.copy().decompress_q_dimension().mat
    g = np.linalg.inv(np.moveaxis(iv_bands + mu_bands - ek[..., None] - sig_mat, -1, -3))
    g_model = np.linalg.inv(
        np.moveaxis(iv_bands + mu_bands - ek[..., None] - smom0[None, None, None, :, :, None], -1, -3)
    )
    g, g_model = np.moveaxis(g, -3, -1), np.moveaxis(g_model, -3, -1)
    rho_k = fermi_dirac_density(ek.real + smom0[None, None, None] - mu * eye[None, None, None], beta)
    occ_k = rho_k + np.sum(g.real - g_model.real, axis=-1) / beta
    occ = np.mean(occ_k, axis=(0, 1, 2))
    return 2.0 * np.trace(occ).real, occ, occ_k


def test_get_fill_nonlocal_matches_brute_force_reference():
    """The (chunked) k-resolved filling equals the single-pass full-box reference."""
    nk, ek, sig, beta, mu = _dense_inputs()
    n_ref, occ_ref, occ_k_ref = _reference_fill_nonlocal(sig, mu, ek, beta)

    n, occ, occ_k = GreensFunction.get_g_full(sig, mu, ek, beta).get_fill_nonlocal()

    assert np.isclose(n, n_ref, rtol=0, atol=1e-12)
    assert np.allclose(occ, occ_ref, rtol=0, atol=1e-12)
    assert np.allclose(occ_k, occ_k_ref, rtol=0, atol=1e-12)


def test_get_fill_nonlocal_stays_within_a_momentum_chunk(monkeypatch):
    """get_fill_nonlocal builds no full-box [k, o, o, v] Dyson or model array: the chunked peak stays below one."""
    nk, ek, sig, beta, mu = _dense_inputs()
    g = GreensFunction.get_g_full(sig, mu, ek, beta)
    full_box_bytes = g.nq_tot * g.n_bands**2 * 2 * g.niv * 16
    monkeypatch.setattr(gf_module, "_MOMENTUM_CHUNK_ELEMENTS", g.nq_tot * g.n_bands**2 * (2 * g.niv // 16))

    _, peak = traced_peak(g.get_fill_nonlocal)

    assert peak < 0.5 * full_box_bytes, f"peak {peak} B vs full box {full_box_bytes} B"


def test_get_occupation_matches_full_greens_function(monkeypatch):
    """The sigma-only entry point reports what building G^k first reports, without ever holding G^k."""
    nk, ek, sig, beta, mu = _dense_inputs()
    g = GreensFunction.get_g_full(sig, mu, ek, beta)
    n_ref, occ_ref, occ_k_ref = g.get_fill_nonlocal()
    full_box_bytes = g.nq_tot * g.n_bands**2 * 2 * g.niv * 16
    monkeypatch.setattr(gf_module, "_MOMENTUM_CHUNK_ELEMENTS", g.nq_tot * g.n_bands**2 * (2 * g.niv // 16))

    (n, occ, occ_k), peak = traced_peak(lambda: GreensFunction.get_occupation(sig, mu, ek, beta))

    assert np.isclose(n, n_ref, rtol=0, atol=1e-13)
    assert np.allclose(occ, occ_ref, rtol=0, atol=1e-13)
    assert np.allclose(occ_k, occ_k_ref, rtol=0, atol=1e-13)
    assert peak < 0.5 * full_box_bytes, f"peak {peak} B vs full box {full_box_bytes} B"


def test_get_fill_nonlocal_local_sigma_broadcasts_over_k():
    """A momentum-local self-energy ([1, 1, 1, o, o, v]) yields the same k-resolved occupation as its tiled copy."""
    nk, ek, sig, beta, mu = _dense_inputs()
    local_mat = sig.mat[:1]
    sig_local = SelfEnergy(local_mat.copy(), nk=(1, 1, 1), has_compressed_q_dimension=True, beta=beta)
    tiled = np.broadcast_to(local_mat, (int(np.prod(nk)), *local_mat.shape[1:])).copy()
    sig_tiled = SelfEnergy(tiled, nk=nk, has_compressed_q_dimension=True, beta=beta)

    n_loc, occ_loc, occ_k_loc = GreensFunction.get_occupation(sig_local, mu, ek, beta)
    n_til, occ_til, occ_k_til = GreensFunction.get_occupation(sig_tiled, mu, ek, beta)

    assert occ_k_loc.shape == (*nk, sig.n_bands, sig.n_bands)
    assert np.allclose(occ_k_loc, occ_k_til, rtol=0, atol=1e-13)
    assert np.isclose(n_loc, n_til, rtol=0, atol=1e-13)


def test_get_occupation_is_chunk_schedule_independent(monkeypatch):
    """occ_k is bit-identical across chunk budgets, and a momentum slice reports the full grid's rows."""
    nk, ek, sig, beta, mu = _dense_inputs(nk=(4, 2, 1), nbands=2, niv=8)
    nb, nk_tot = sig.n_bands, int(np.prod(nk))
    sig_local = SelfEnergy(sig.mat[:1].copy(), nk=(1, 1, 1), has_compressed_q_dimension=True, beta=beta)
    ek_flat = ek.reshape(nk_tot, 1, 1, nb, nb)
    monkeypatch.setattr(gf_module, "_MOMENTUM_CHUNK_ELEMENTS", 3 * nb**2 * 2 * sig.niv)

    occ_k = GreensFunction.get_occupation(sig_local, mu, ek, beta)[2]
    occ_k_slice = GreensFunction.get_occupation(sig_local, mu, ek_flat[2:7], beta)[2]
    monkeypatch.setattr(gf_module, "_MOMENTUM_CHUNK_ELEMENTS", 2**24)
    occ_k_one_chunk = GreensFunction.get_occupation(sig_local, mu, ek, beta)[2]

    # the budget splits the eight momenta into three chunks and the five-momentum slice into two
    assert np.array_equal(occ_k_slice.reshape(5, nb, nb), occ_k.reshape(nk_tot, nb, nb)[2:7])
    assert np.array_equal(occ_k, occ_k_one_chunk)


def test_get_fill_nonlocal_keeps_the_whole_dispersions_complex_decision_on_a_real_slice():
    """A slice of a complex dispersion that is real alone reports the full grid's complex rows when told so."""
    nk, ek, sig, beta, mu = _dense_inputs(nk=(4, 4, 1), nbands=2, niv=8)
    kx, ky, _ = np.meshgrid(*(2 * np.pi * np.arange(n) / n for n in nk), indexing="ij")
    ek = ek.astype(complex)
    ek[..., 0, 1] = 0.4 * (np.exp(1j * (kx + ky)) + np.exp(1j * (2 * kx - ky)))
    ek[..., 1, 0] = ek[..., 0, 1].conj()
    sig_local = SelfEnergy(sig.mat[:1].copy(), nk=(1, 1, 1), has_compressed_q_dimension=True, beta=beta)
    rows = ek.reshape(16, 1, 1, 2, 2)[:4]

    occ_k = GreensFunction.get_occupation(sig_local, mu, ek, beta)[2].reshape(16, 2, 2)
    occ_k_slice = GreensFunction.get_g_full(sig_local, mu, rows, beta).get_fill_nonlocal(real_dispersion=False)[2]

    assert np.array_equal(np.real_if_close(rows), rows.real) and np.abs(occ_k[:4].imag).max() > 1e-6
    assert np.array_equal(occ_k_slice.reshape(4, 2, 2), occ_k[:4])


def test_forced_complex_occupation_refuses_a_self_energy_on_other_momenta():
    """A real dispersion told it is complex still needs a momentum-local self-energy or one on its momenta."""
    sigma, ek = _chunking_inputs(False, False, nk=(8, 1, 1))
    with pytest.raises(ValueError, match=r"momenta \(8, 1, 1\), the dispersion \(3, 1, 1\)"):
        GreensFunction.get_occupation(sigma, 0.3, ek[:3], 7.3, real_dispersion=False)
    sigma, ek = _chunking_inputs(False, False, nk=(2, 3, 1))
    with pytest.raises(ValueError, match="the dispersion"):  # as many momenta, but on another grid
        GreensFunction.get_occupation(sigma, 0.3, ek.reshape(3, 2, 1, *ek.shape[3:]), 7.3, real_dispersion=False)


@pytest.mark.parametrize("n_ranks", [1, 2, 4])
def test_momentum_slices_given_the_complex_decision_assemble_the_full_grid(monkeypatch, n_ranks):
    """Momentum slices of a complex dispersion, some real alone, report the full grid's rows bit for bit with
    real_dispersion=False in any momentum chunking, also for a momentum-resolved self-energy."""
    nk, ek, sig, beta, mu = _dense_inputs(nk=(2, 4, 1), nbands=2, niv=8)
    kx, ky, _ = np.meshgrid(*(2 * np.pi * np.arange(n) / n for n in nk), indexing="ij")
    ek = ek.astype(complex)
    ek[..., 0, 1] = 0.4 * (np.exp(1j * (kx + ky)) + np.exp(1j * (2 * kx - ky)))
    ek[..., 1, 0] = ek[..., 0, 1].conj()
    rows = ek.reshape(8, 1, 1, 2, 2)

    occ_k = GreensFunction.get_occupation(sig.copy(), mu, ek, beta)[2].reshape(8, 2, 2)
    # the kx = 0 half of the grid is real alone
    assert np.array_equal(np.real_if_close(rows[:4]), rows[:4].real) and np.abs(occ_k[:4].imag).max() > 1e-6
    for chunk in (1, 2 * 2**2 * 2 * 8, 10**9):  # one momentum, two, all
        monkeypatch.setattr(gf_module, "_MOMENTUM_CHUNK_ELEMENTS", chunk)
        parts = []
        for idx in np.array_split(np.arange(8), n_ranks):
            sig_my = SelfEnergy(
                sig.mat[idx], nk=(idx.size, 1, 1), has_compressed_q_dimension=True, calc_smom=False, beta=beta
            )
            sig_my._smom0, sig_my._smom1 = sig.smom
            g_my = GreensFunction.get_g_full(sig_my, mu, rows[idx], beta)
            parts.append(g_my.get_fill_nonlocal(real_dispersion=False)[2])
        assert np.array_equal(np.concatenate(parts).reshape(8, 2, 2), occ_k)


def _correlated_inputs(orbitals=(0, 2), n_orbitals=4, nk=(3, 2, 1), niv=16, beta=6.0, mu=0.2, seed=5):
    """Real symmetric dispersion on n_orbitals orbitals and a causal self-energy on the correlated ones."""
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((*nk, n_orbitals, n_orbitals))
    ek = h + h.swapaxes(-1, -2)
    n_d = len(orbitals)
    b = rng.standard_normal((int(np.prod(nk)), n_d, n_d))
    s0 = np.diag(rng.uniform(0.5, 1.0, n_d))
    sig_mat = s0[..., None] + 0.2 * (b @ b.swapaxes(-1, -2))[..., None] / (1j * MFHelper.vn(niv, beta))
    sig = SelfEnergy(sig_mat.astype(np.complex128), nk=nk, has_compressed_q_dimension=True, beta=beta)
    return np.array(orbitals), ek, sig, beta, mu


def _embedded(sig: SelfEnergy, orbitals: np.ndarray, n_orbitals: int, beta: float) -> SelfEnergy:
    """The self-energy placed on the correlated rows and columns of an otherwise zero n_orbitals matrix."""
    src = sig.copy().compress_q_dimension().mat  # [k, o1, o2, v] whatever layout sig is in
    mat = np.moveaxis(gf_module.embed_orbitals(np.moveaxis(src, -1, 1), orbitals, n_orbitals), 1, -1)
    return SelfEnergy(mat, nk=sig.nq, has_compressed_q_dimension=True, beta=beta)


@pytest.fixture
def complex128(monkeypatch):
    """N-point arrays in complex128, so the comparisons below hold at 1e-12."""
    monkeypatch.setattr(npb, "DTYPE", np.complex128)


def test_correlated_greens_function_is_the_schur_complement_of_the_uncorrelated_orbitals(complex128):
    """G_dd = [iv + mu - H_dd - Sigma - H_dp (iv + mu - H_pp)^-1 H_pd]^-1 for d orbitals 0 and 2 of 4."""
    o, ek, sig, beta, mu = _correlated_inputs()
    p = np.setdiff1d(np.arange(ek.shape[-1]), o)
    z = (1j * MFHelper.vn(sig.niv, beta) + mu)[None, :, None, None]
    h = ek.reshape(-1, 1, *ek.shape[-2:])
    h_pp_inv = np.linalg.inv(z * np.eye(len(p)) - h[..., p[:, None], p])
    hybridization = h[..., o[:, None], p] @ h_pp_inv @ h[..., p[:, None], o]
    expected = np.linalg.inv(z * np.eye(len(o)) - h[..., o[:, None], o] - np.moveaxis(sig.mat, -1, 1) - hybridization)

    g = GreensFunction.get_g_full(sig, mu, ek, beta, orbitals=o)

    assert np.allclose(np.moveaxis(g.mat.reshape(-1, 2, 2, 2 * sig.niv), -1, 1), expected, rtol=0, atol=1e-12)


def test_filling_and_occupation_of_a_correlated_self_energy_count_every_orbital(complex128):
    """n, occ and occ_k equal those of the self-energy embedded with zeros on the uncorrelated orbitals."""
    o, ek, sig, beta, mu = _correlated_inputs()
    n_ref, occ_ref, occ_k_ref = _reference_fill_nonlocal(_embedded(sig, o, 4, beta), mu, ek, beta)

    n, occ, occ_k = GreensFunction.get_occupation(sig, mu, ek, beta, orbitals=o)

    assert occ.shape == (4, 4) and occ_k.shape == (*ek.shape[:3], 4, 4)
    assert np.isclose(n, n_ref, rtol=0, atol=1e-12)
    assert np.allclose(occ_k, occ_k_ref, rtol=0, atol=1e-12)


def test_mu_search_of_a_correlated_self_energy_matches_the_embedded_search(complex128):
    """get_total_fill and update_mu with orbitals equal the plain evaluation of the embedded self-energy."""
    o, ek, sig, beta, mu = _correlated_inputs()  # sig.mat is [k, o1, o2, v], as the mu search takes it
    full = _embedded(sig, o, 4, beta)
    smom0 = sig.smom[0]
    fill = get_total_fill(mu, ek, sig.mat, beta, smom0, orbitals=o)
    assert np.isclose(fill, get_total_fill(mu, ek, full.mat, beta, full.smom[0]), rtol=0, atol=1e-12)
    target = fill + 0.1
    mu_o = update_mu(mu, target, ek, sig.mat, beta, smom0, orbitals=o)
    assert np.isclose(mu_o, update_mu(mu, target, ek, full.mat, beta, full.smom[0]), rtol=0, atol=1e-9)


def test_energies_of_a_correlated_self_energy_match_the_embedded_ones(complex128):
    """E_kin traces every orbital, E_pot the correlated block; both equal the embedded evaluation."""
    o, ek, sig, beta, mu = _correlated_inputs()
    full = _embedded(sig, o, 4, beta)  # before get_g_full decompresses sig in place
    g = GreensFunction.get_g_full(sig, mu, ek, beta, orbitals=o)
    g.get_fill_nonlocal()
    g_ref = GreensFunction.get_g_full(full, mu, ek, beta)
    g_ref.get_fill_nonlocal()
    assert np.isclose(g.get_ekin(), g_ref.get_ekin(), rtol=0, atol=1e-10)
    assert np.isclose(g.get_epot(niv_asympt=2000), g_ref.get_epot(niv_asympt=2000), rtol=0, atol=1e-10)


def test_every_orbital_listed_is_the_plain_dyson_equation(complex128):
    """orbitals = arange(n) reproduces orbitals = None for the filling and the Green's function."""
    _, ek, sig, beta, mu = _correlated_inputs(orbitals=(0, 1, 2, 3))
    every = np.arange(4)
    assert np.isclose(
        get_total_fill(mu, ek, sig.mat, beta, sig.smom[0], orbitals=every),
        get_total_fill(mu, ek, sig.mat, beta, sig.smom[0]),
        rtol=0,
        atol=1e-14,
    )
    assert np.allclose(
        GreensFunction.get_g_full(sig.copy(), mu, ek, beta, orbitals=every).mat,
        GreensFunction.get_g_full(sig.copy(), mu, ek, beta).mat,
        rtol=0,
        atol=1e-14,
    )


def test_squared_block_is_the_correlated_block_of_the_squared_greens_function(complex128):
    """get_g_squared_block = ((G_full)^2)_dd on every momentum and frequency (Emery, n_d = 1)."""
    ek = emery_hk((4, 4, 1))
    o, beta, mu = np.array([0]), 8.0, 0.3
    values = 0.4 - 0.3j * np.sign(MFHelper.vn(10, beta))
    sig_mat = np.broadcast_to(values[None, None, None, :], (16, 1, 1, 20)).astype(np.complex128)
    sig = SelfEnergy(sig_mat, nk=(4, 4, 1), has_compressed_q_dimension=True, beta=beta)
    g_full = GreensFunction.get_g_full(_embedded(sig, o, 3, beta), mu, ek, beta).mat
    expected = np.einsum("...abv,...bcv->...acv", g_full, g_full)[..., :1, :1, :]
    assert np.allclose(GreensFunction.get_g_squared_block(sig, mu, ek, beta, o), expected, rtol=0, atol=1e-12)


def test_a_self_energy_on_fewer_orbitals_than_the_dispersion_needs_the_orbitals(complex128):
    """Without orbitals a one-orbital self-energy is refused by a three-orbital dispersion instead of broadcast."""
    _, ek, sig, beta, mu = _correlated_inputs(orbitals=(0,), n_orbitals=3)
    with pytest.raises(ValueError, match="orbitals"):
        get_total_fill(mu, ek, sig.mat, beta, sig.smom[0])
