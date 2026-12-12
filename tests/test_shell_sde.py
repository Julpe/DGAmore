import os

import numpy as np
import pytest

import dgamore.config as config
from dgamore import local_sde, memory_estimator, output_files
from dgamore.bubble_gen import BubbleGenerator
from dgamore.config_parser import ConfigParser
from dgamore.greens_function import GreensFunction
from dgamore.interaction import LocalInteraction
from dgamore.local_four_point import LocalFourPoint
from dgamore.n_point_base import SpinChannel
from tests import test_sigma_jacobian as tsj
from tests.conftest import traced_peak

pytestmark = pytest.mark.usefixtures("one_blas_thread")


def _random_local_problem(n_bands=3, niw=4, nvc=4, nvs=3, beta=2.0, seed=1):
    """A random local problem without orbital symmetry: a generic U tensor, a Green's function with off-diagonal
    orbital elements and a random irreducible vertex on the core box, so no symmetry hides a wrong orbital order."""
    rng = np.random.default_rng(seed)
    config.sys.beta = beta
    config.box.niw_core, config.box.niv_core, config.box.niv_shell = niw, nvc, nvs
    config.box.niv_full = nvc + nvs
    u_loc = LocalInteraction(rng.normal(size=(n_bands,) * 4) + 1j * rng.normal(size=(n_bands,) * 4))
    niv_g = nvc + nvs + niw + 2
    nu = (2 * np.arange(-niv_g, niv_g) + 1) * np.pi / beta
    h = rng.normal(size=(n_bands, n_bands)) + 1j * rng.normal(size=(n_bands, n_bands))
    eye = np.eye(n_bands)
    g = np.linalg.inv(1j * nu[:, None, None] * eye - h - 0.3j * np.sign(nu)[:, None, None] * eye)
    giw = GreensFunction(np.moveaxis(g, 0, -1)[None, None, None], calc_filling=False, beta=beta)
    gchi0 = BubbleGenerator.create_generalized_chi0(giw, niw, nvc + nvs, beta)
    shape = (n_bands,) * 4 + (niw + 1, 2 * nvc, 2 * nvc)
    gammas = {
        ch: LocalFourPoint(rng.normal(size=shape) + 1j * rng.normal(size=shape), ch, 1, 2, False, True)
        for ch in (SpinChannel.DENS, SpinChannel.MAGN)
    }
    return u_loc, gchi0, gammas


def test_shell_column_equals_column_of_dense_padded_full_vertex():
    u_loc, gchi0, gammas = _random_local_problem()
    beta, nvc, nvf = config.sys.beta, config.box.niv_core, config.box.niv_full
    gchi0_inv_core = gchi0.cut_niv(nvc).invert().take_vn_diagonal()
    gchi0_diag = gchi0.take_vn_diagonal()
    core = slice(nvf - nvc, nvf + nvc)
    for ch, gamma in gammas.items():
        u_r = u_loc.as_channel(ch)
        padded = np.empty(gamma.mat.shape[:5] + (2 * nvf, 2 * nvf), dtype=complex)
        padded[...] = u_r.mat[..., None, None, None]
        padded[..., core, core] = gamma.mat
        dense = local_sde._solve_full_vertex_dense(LocalFourPoint(padded, ch, 1, 2, False, True), gchi0_diag, beta)

        chi_aux = local_sde.create_auxiliary_chi(gamma, gchi0_inv_core, u_loc)
        vrg = local_sde.create_vrg(chi_aux, gchi0_inv_core)
        chi = local_sde.create_generalized_chi_with_shell_correction(chi_aux.sum_over_all_vn(beta), gchi0, u_loc)
        column = local_sde.create_shell_column(vrg, chi, u_loc)
        f_r = local_sde.create_full_vertex_from_gamma(gamma, gchi0_diag, u_loc, column)

        assert f_r.mat.shape[-1] == 2 * (nvc + 1)
        scale = np.abs(dense.mat).max()
        # complex64 arithmetic; the core columns stay those of the padded vertex, the appended ones equal every shell column
        assert np.abs(f_r.mat[..., 1:-1] - dense.mat[..., core]).max() < 1e-5 * scale
        for shell_column in (0, nvf - nvc - 1, nvf + nvc, 2 * nvf - 1):
            for appended in (0, -1):
                assert np.abs(f_r.mat[..., appended] - dense.mat[..., shell_column]).max() < 1e-5 * scale


def test_shell_column_does_not_require_a_second_full_vertex():
    """A wide shell makes the result dominate the per-frequency solve buffers."""
    u_loc, gchi0, gammas = _random_local_problem(n_bands=1, niw=16, nvc=10, nvs=300)
    gamma = gammas[SpinChannel.DENS]
    column = np.ones(gamma.mat.shape[:5] + (2 * config.box.niv_full, 1), dtype=gamma.mat.dtype)
    vertex, peak = traced_peak(lambda: local_sde.create_full_vertex_from_gamma(gamma, gchi0, u_loc, column))
    assert peak < 1.5 * vertex.mat.nbytes
    assert np.array_equal(vertex.mat[..., :1], column)
    assert np.array_equal(vertex.mat[..., -1:], column)


def _shell_loop_state(monkeypatch, tmp_path, bare_vertex=False):
    """The end_2_end fixture's loop state (see tests.test_sigma_jacobian._loop_state) with the shell Schwinger-Dyson
    equation switched on: the stored double-counting vertex gets its shell columns from the stored local three-leg
    vertices and susceptibilities, written with the irreducible vertices to ``tmp_path``."""
    state = tsj._loop_state(monkeypatch)
    folder = config.output.output_path
    load = lambda name: np.load(os.path.join(folder, f"{name}.npy"))
    f_dc = load(output_files.F_DC_LOC)
    columns = {}
    for ch in (SpinChannel.DENS, SpinChannel.MAGN):
        vrg = LocalFourPoint(load(output_files.local_name("vrg", ch)), ch, 1, 1, False, True)
        chi = LocalFourPoint(load(output_files.local_name("chi", ch)), ch, 1, 0, False, True)
        columns[ch] = local_sde.create_shell_column(vrg, chi, state.u_loc)
    column = 0.5 * (columns[SpinChannel.DENS] + 3 * columns[SpinChannel.MAGN])
    with open(tmp_path / f"{output_files.F_DC_LOC}.npy", "wb") as file:  # the autouse fixture mutes np.save
        np.lib.format.write_array(file, np.concatenate((column, f_dc, column), axis=-1))
    for ch in (SpinChannel.DENS, SpinChannel.MAGN):
        name = output_files.local_name("gamma", ch)
        os.symlink(os.path.join(folder, f"{name}.npy"), tmp_path / f"{name}.npy")
    config.output.output_path = str(tmp_path)
    monkeypatch.setattr(config.box, "use_shell_sde", True)
    monkeypatch.setattr(config.misc, "do_flex", bare_vertex)
    state.delta_sigma.mat = np.zeros(state.delta_sigma.mat.shape[:-1] + (2 * config.box.niv_sigma,), np.complex128)
    return state


def _proposal_window(state, niv):
    """The window ``|nu| < niv`` of the proposal of the DMFT start (compressed momentum axis)."""
    proposal = tsj._proposal(state, state.sigma_dmft, config.sys.mu)
    return proposal.mat[..., proposal.niv - niv : proposal.niv + niv]


@pytest.mark.parametrize("bare_vertex", [False, True])
def test_shell_sde_keeps_the_core_and_fills_the_shell(bare_vertex, monkeypatch, tmp_path):
    """With the switch the proposal is the SDE's on the full box: its core window is the one without the switch (the
    kernel's core columns do not change), and its shell differs from the DMFT self-energy the switch replaces."""
    state = _shell_loop_state(monkeypatch, tmp_path, bare_vertex)
    nvc, nvf = config.box.niv_core, config.box.niv_full
    assert config.box.niv_sigma == nvf > nvc
    on = _proposal_window(state, nvf)
    monkeypatch.setattr(config.box, "use_shell_sde", False)
    state.delta_sigma.mat = state.delta_sigma.mat[..., nvf - nvc : nvf + nvc]
    off = _proposal_window(state, nvf)

    core = slice(nvf - nvc, nvf + nvc)
    shell = np.r_[0 : nvf - nvc, nvf + nvc : 2 * nvf]
    assert np.allclose(on[..., core], off[..., core], rtol=0, atol=1e-10 * np.abs(off).max())
    assert np.abs(on[..., shell] - off[..., shell]).max() > 1e-4 * np.abs(off).max()


def test_shell_sde_of_the_bare_vertex_is_its_kernel_repeated_over_the_shell(monkeypatch, tmp_path):
    """In the bare-vertex mode the kernel carries no fermionic frequency, so the switch only widens the box of the
    same contraction: the proposal on the full box is the one of the kernel repeated over it, computed with the core
    box set to the full one."""
    state = _shell_loop_state(monkeypatch, tmp_path, bare_vertex=True)
    nvf = config.box.niv_full
    on = _proposal_window(state, nvf)
    monkeypatch.setattr(config.box, "use_shell_sde", False)
    monkeypatch.setattr(config.box, "niv_core", nvf)
    wide = _proposal_window(state, nvf)
    assert np.allclose(on, wide, rtol=0, atol=1e-10 * np.abs(wide).max())


@pytest.mark.parametrize("tracker, exact", [(True, False), (False, True), (True, True)])
def test_shell_sde_rejects_jacobian_options(tracker, exact, monkeypatch, mock_logger):
    monkeypatch.setattr(config, "logger", mock_logger, raising=False)
    options = {
        "box_sizes": {"use_shell_sde": True},
        "stabilization": {"use_jacobian_stabilization": tracker, "use_exact_jacobian": exact},
    }
    with pytest.raises(ValueError, match="use_shell_sde.*use_jacobian_stabilization.*use_exact_jacobian"):
        ConfigParser()._build_config_from_file(options)


def test_memory_estimate_of_the_shell_sde_grows_the_kernel_and_sde_branches_only_where_the_box_grows():
    """The core box as the self-energy box is the estimate without it; the full box grows the kernel section, the
    column contraction and leaves the bubble alone."""
    params = dict(
        n_bands=2, nk_tot=64, nk_irr=10, niw_core=6, niv_core=6, niv_full=10, niv_cut=26, niv_dmft=40, niv_pp=3
    )
    kwargs = dict(n_ranks=2, with_eliashberg=False)
    off = memory_estimator.estimate_peaks(**params, **kwargs)
    assert memory_estimator.estimate_peaks(**params, **kwargs, niv_sigma=params["niv_core"]) == off
    on = memory_estimator.estimate_peaks(**params, **kwargs, niv_sigma=params["niv_full"])
    for key in ("chiq_aux", "sde"):
        assert on[key].off_distributed + on[key].baseline > off[key].off_distributed + off[key].baseline, key
    assert on["chi0q"].off_distributed == off["chi0q"].off_distributed


@pytest.mark.parametrize("full_niw_range", [True, False])
def test_local_self_energy_with_the_shell_sde_takes_a_unit_vertex_on_the_shell(full_niw_range, monkeypatch):
    """With the switch the local self-energy spans the full box: its core is the one without the switch, and its shell
    is the one of a unit three-leg vertex, the vertex the shell Schwinger-Dyson equation takes there. An even niw_core
    + 1 bosonic rows on the half range, as in the local part, catches a unit vertex sized from a misread niw."""
    u_loc, gchi0, gammas = _random_local_problem(niw=5)
    nvc, nvf, beta = config.box.niv_core, config.box.niv_full, config.sys.beta
    monkeypatch.setattr(config.sys, "occ_dmft", np.eye(u_loc.n_bands) * 0.4)
    rng = np.random.default_rng(2)
    nu = (2 * np.arange(-nvf - config.box.niw_core - 2, nvf + config.box.niw_core + 2) + 1) * np.pi / beta
    g = GreensFunction(
        (1 / (1j * nu + 0.3j * np.sign(nu) - rng.normal()))[None, None, None, None, None]
        * np.eye(u_loc.n_bands)[..., None],
        calc_filling=False,
        beta=beta,
    )
    gchi0_inv_core = gchi0.cut_niv(nvc).invert().take_vn_diagonal()
    chi_aux = local_sde.create_auxiliary_chi(gammas[SpinChannel.DENS], gchi0_inv_core, u_loc)
    vrg = local_sde.create_vrg(chi_aux, gchi0_inv_core)
    vrg = vrg.to_full_niw_range() if full_niw_range else vrg.to_half_niw_range()  # the local part passes it halved
    chi = local_sde.create_generalized_chi_with_shell_correction(chi_aux.sum_over_all_vn(beta), gchi0, u_loc)

    off = local_sde.get_loc_self_energy_vrg(vrg, chi, g, u_loc).mat
    monkeypatch.setattr(config.box, "use_shell_sde", True)
    on = local_sde.get_loc_self_energy_vrg(vrg, chi, g, u_loc).mat
    unit = np.broadcast_to(LocalFourPoint.identity(u_loc.n_bands, 0, nvf, 1).mat, vrg.mat.shape[:-1] + (2 * nvf,))
    unit = LocalFourPoint(unit.copy(), vrg.channel, 1, 1, vrg.full_niw_range)
    unit_sigma = local_sde.get_loc_self_energy_vrg(unit, chi, g, u_loc).mat

    assert on.shape[-1] == 2 * nvf
    shell = np.r_[0 : nvf - nvc, nvf + nvc : 2 * nvf]
    scale = np.abs(on).max()
    assert np.abs(on[..., nvf - nvc : nvf + nvc] - off).max() < 1e-6 * scale
    assert np.abs(on[..., shell] - unit_sigma[..., shell]).max() < 1e-6 * scale
