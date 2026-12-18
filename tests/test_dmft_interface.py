# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems

import itertools as it
import sys
from unittest.mock import MagicMock

import h5py
import numpy as np
import pytest

import dgamore.config as config
import dgamore.symmetrize as sym
from dgamore import dmft_interface, mpi_utils
from dgamore.dmft_interface import TriqsInterface, W2dynInterface, replace_non_finite
from dgamore.matsubara_frequencies import MFHelper
from dgamore.n_point_base import SpinChannel
from tests.conftest import run_parallel, traced_peak

BETA, NB, NIV = 10.0, 2, 60
NIW_G2, NIV_G2 = 2, 3


def _write_w2dyn_files(folder, giw_nan: bool = False) -> dict:
    """
    Writes a w2dynamics 1-particle file and a symmetrized 2-particle file, one [v, v'] block per bosonic frequency
    and orbital component, with known content, and returns that content.
    """
    rng = np.random.default_rng(0)
    nu = MFHelper.vn(NIV, BETA)
    eps, spin = np.array([-0.5, 0.3]), np.array([0.0, 0.1])
    data = {
        "giw": 1 / (1j * nu - eps[:, None, None] - spin[None, :, None]),  # [band, spin, v]
        "siw": 0.5 * np.arange(1, NB + 1)[:, None, None] + (0.25 + spin[None, :, None]) / (1j * nu),
        "dc": np.array([[0.4, 0.6], [1.0, 1.2]]),  # [band, spin]
        "dc_latt": rng.standard_normal((NB, 2, NB, 2)),  # [band1, spin1, band2, spin2]
        "rho1": rng.standard_normal((NB, 2, NB, 2)),
    }
    if giw_nan:
        data["giw"][0, 0, 5] = np.nan
    shape = (NB,) * 4 + (2 * NIW_G2 + 1, 2 * NIV_G2, 2 * NIV_G2)
    for channel in ("dens", "magn"):
        data[channel] = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    with h5py.File(folder / "1p.hdf5", "w") as f:
        f.create_group(".config").attrs.update(
            {
                "general.beta": BETA,
                "general.totdens": 1.8,
                "atoms.1.nd": NB,
                "atoms.1.udd": 2.0,
                "atoms.1.jdd": 0.3,
                "atoms.1.vdd": 1.4,
            }
        )
        f["dmft-last/mu/value"] = 0.7
        f["dmft-last/dc-latt/value"] = data["dc_latt"]
        for key in ("giw", "siw", "dc", "rho1"):
            f[f"dmft-last/ineq-001/{key}/value"] = data[key]
    with h5py.File(folder / "2p.hdf5", "w") as f:
        for channel, wn, bands in it.product(("dens", "magn"), range(2 * NIW_G2 + 1), it.product(range(NB), repeat=4)):
            idx = sym.component2index_band(NB, 4, list(bands))
            f[f"ineq-001/{channel}/{wn:05}/{idx:05}/value"] = data[channel][(*bands, wn)]
    return data


@pytest.fixture
def w2dyn(tmp_path, monkeypatch):
    """Points the DMFT config at freshly written w2dynamics files and returns their content."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    config.dmft.input_path, config.dmft.fname_1p, config.dmft.fname_2p = str(tmp_path), "1p.hdf5", "2p.hdf5"
    config.sys.beta = BETA
    return _write_w2dyn_files(tmp_path)


def test_scalar_getters_read_the_w2dynamics_config(w2dyn):
    """beta, mu, filling and the interaction come from the config; absent p-orbital entries read as zero."""
    iface = W2dynInterface()
    assert (iface.get_beta(), iface.get_mu(), iface.get_totdens()) == (BETA, 0.7, 1.8)
    assert (iface.get_nd(), iface.get_np()) == (NB, 0)
    assert (iface.get_udd(), iface.get_jdd(), iface.get_vdd()) == (2.0, 0.3, 1.4)
    assert set(iface.get_p_interaction().values()) == {0.0}


def test_occupation_and_double_counting_are_spin_averaged(w2dyn):
    """The occupation is spin-summed, the lattice double counting spin-averaged, the local one read as stored."""
    iface = W2dynInterface()
    assert np.allclose(iface.get_occ(), 2 * w2dyn["rho1"].mean(axis=(1, 3)))
    dc = w2dyn["dc_latt"]
    assert np.allclose(iface.get_dc_lattice(), 0.5 * (dc[:, 0, :, 0] + dc[:, 1, :, 1]))
    assert np.array_equal(iface.get_dc(), w2dyn["dc"])


def test_green_function_and_self_energy_sit_spin_averaged_on_the_orbital_diagonal(w2dyn):
    """G and Sigma are averaged over spin and placed on the orbital diagonal; Sigma gets the spin-averaged dc."""
    iface = W2dynInterface()
    giw = iface.get_giw().mat.reshape(NB, NB, -1)
    siw = iface.get_siw().mat.reshape(NB, NB, -1)
    giw_ref, siw_ref = w2dyn["giw"].mean(axis=1), w2dyn["siw"].mean(axis=1) + w2dyn["dc"].mean(axis=1)[:, None]

    for b in range(NB):
        assert np.allclose(giw[b, b], giw_ref[b], rtol=1e-6)
        assert np.allclose(siw[b, b, : 2 * NIV], siw_ref[b], rtol=1e-6)
    assert not giw[0, 1].any() and not siw[0, 1].any()


@pytest.mark.parametrize("channel", [SpinChannel.DENS, SpinChannel.MAGN])
def test_get_g2iw_keeps_nu_on_the_first_and_nu_prime_on_the_second_axis(w2dyn, channel):
    """The read G2 is the stored [w, v, v'] array of every orbital component, not its v <-> v' transpose."""
    expected = w2dyn[channel.value]
    assert np.abs(expected - expected.swapaxes(-1, -2)).max() > 0.1  # the content tells v from v'

    g2 = W2dynInterface().get_g2iw(channel)

    assert g2.channel == channel and g2.mat.shape == expected.shape
    assert np.allclose(g2.mat, expected, atol=1e-6)


def test_get_g2iw_hands_out_the_bosonic_frequencies_in_small_ranges_to_at_most_g2_readers_ranks(w2dyn, monkeypatch):
    """The bosonic frequencies go to the slice map in ranges of G2_JOB_FREQUENCIES, capped at G2_READERS ranks."""
    jobs, caps = [], []
    map_slices = mpi_utils.map_slices
    monkeypatch.setattr(dmft_interface, "G2_JOB_FREQUENCIES", 2)
    monkeypatch.setattr(
        mpi_utils,
        "map_slices",
        lambda fn, args, ranks=None: caps.append(ranks) or map_slices(fn, [jobs.append(a) or a for a in args]),
    )
    W2dynInterface().get_g2iw(SpinChannel.MAGN)
    assert [list(job[-1]) for job in jobs] == [[0, 1], [2, 3], [4]] and {job[1] for job in jobs} == {"/ineq-001/magn"}
    assert caps == [dmft_interface.G2_READERS]


@pytest.mark.parametrize("size", [2, 3])
def test_get_g2iw_on_serving_ranks_gives_the_bits_of_the_read_on_one_rank(w2dyn, size):
    """Spread over the ranks one bosonic frequency each, the read G2 is the one a single rank reads."""

    def fn(comm, rank):
        if rank:
            return mpi_utils.serve_slices(comm)
        with mpi_utils.served_slices(comm):
            return W2dynInterface().get_g2iw(SpinChannel.DENS)

    assert np.array_equal(run_parallel(size, fn)[1][0].mat, W2dynInterface().get_g2iw(SpinChannel.DENS).mat)


def test_get_g2iw_holds_the_vertex_once_in_its_storage_precision(w2dyn, tmp_path, monkeypatch):
    """The read fills the stored array directly: its peak is the vertex and one job's frequencies, no second copy."""
    monkeypatch.setattr(sys.modules[__name__], "NIW_G2", 20)
    monkeypatch.setattr(sys.modules[__name__], "NIV_G2", 15)
    _write_w2dyn_files(tmp_path)
    g2, peak = traced_peak(lambda: W2dynInterface().get_g2iw(SpinChannel.DENS))
    assert peak < 1.5 * g2.mat.nbytes


def test_get_g2iw_refuses_a_pairing_channel(w2dyn):
    """Only the density and magnetic channels are stored in the two-particle file."""
    with pytest.raises(ValueError, match="density and magnetic"):
        W2dynInterface().get_g2iw(SpinChannel.SING)


def test_get_giw_zeroes_and_reports_a_non_finite_dmft_green_function(w2dyn, tmp_path):
    """A NaN in the DMFT Green's function is set to zero after the spin average and reported once."""
    _write_w2dyn_files(tmp_path, giw_nan=True)
    giw = W2dynInterface().get_giw().mat.reshape(NB, NB, -1)

    assert giw[0, 0, 5] == 0 and np.isfinite(giw).all()
    config.logger.warning.assert_called_once()
    assert "1 non-finite" in config.logger.warning.call_args.args[0]


def test_replace_non_finite_zeroes_and_counts_only_the_bad_entries(monkeypatch):
    """NaN and inf entries become zero with one warning; a finite array is left alone without one."""
    monkeypatch.setattr(config, "logger", MagicMock(), raising=False)
    mat = np.array([1.0, np.nan, np.inf, -np.inf, 2.0])
    replace_non_finite(mat, "x", 1)
    assert np.array_equal(mat, [1.0, 0.0, 0.0, 0.0, 2.0])
    assert "3 non-finite" in config.logger.warning.call_args.args[0]

    config.logger.warning.reset_mock()
    replace_non_finite(mat, "x", 1)
    config.logger.warning.assert_not_called()


def test_leaving_the_context_closes_both_files(w2dyn):
    """The context manager closes the 1- and 2-particle files on exit."""
    iface = W2dynInterface()
    with iface:
        assert iface.file_1p and iface.file_2p
    assert not iface.file_1p and not iface.file_2p


def test_entering_the_context_yields_the_interface_on_the_files_it_already_opened(w2dyn):
    """``with W2dynInterface() as iface`` binds the interface and keeps the handles ``__init__`` opened."""
    outer = W2dynInterface()
    file_1p, file_2p = outer.file_1p, outer.file_2p
    with outer as iface:
        assert iface is outer
        assert iface.file_1p is file_1p and iface.file_2p is file_2p
        assert iface.get_beta() == BETA


def test_re_entering_after_an_exit_reopens_the_files(w2dyn):
    """A second ``with`` on a closed interface reads again."""
    iface = W2dynInterface()
    with iface:
        pass
    with iface:
        assert iface.get_beta() == BETA


def test_triqs_interface_is_not_implemented():
    """The TRIQS interface is a placeholder."""
    with pytest.raises(NotImplementedError):
        TriqsInterface()
