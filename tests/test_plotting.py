# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from dgamore import plotting
from dgamore.local_four_point import LocalFourPoint
from dgamore.n_point_base import SpinChannel


def _plot_vertex(folder):
    mat = (np.arange(6 * 6 * 3) + 1j).reshape(1, 1, 1, 1, 3, 6, 6).astype(np.complex64)
    plotting.plot_nu_nup(LocalFourPoint(mat, SpinChannel.DENS), omega=1, name="G2", output_dir=folder)
    return "G2_w1.pdf"


def _plot_sigma(folder):
    siw = np.linspace(1, 2, 20) - 1j * np.linspace(2, 1, 20)
    plotting.sigma_loc_checks([siw, 2 * siw], ["a", "b"], 10.0, show=False, save=True, name="t", output_dir=folder)
    return "sde_t_check.pdf"


@pytest.mark.parametrize("plot", [_plot_vertex, _plot_sigma])
def test_plot_is_written_without_a_rendering_for_the_screen(monkeypatch, tmp_path, plot):
    """A plot function writes its file and renders no frame of the figure for display beside it."""
    frames = []
    monkeypatch.setattr(FigureCanvasAgg, "draw", lambda self: frames.append(self))
    name = plot(str(tmp_path))
    assert (tmp_path / name).stat().st_size > 0
    assert frames == []
