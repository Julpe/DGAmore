# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems
"""
All matplotlib plotting helpers. These functions produce the diagnostic and result figures of a run - local
self-energy / susceptibility checks, frequency-resolved four-point maps, momentum-space two-point maps (with
optional Fermi-surface markers), the superconducting gap function, and the analytically continued spectral
function along a high-symmetry path. Each routine saves and/or shows its figure. All plotting is gated behind
``config.output.do_plotting`` and ``comm.rank == 0`` by the callers.
"""

import os

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import ticker
from scipy.interpolate import RegularGridInterpolator

from dgamore.brillouin_zone import KGrid
from dgamore.gap_function import GapFunction
from dgamore.local_four_point import LocalFourPoint
from dgamore.local_n_point import LocalNPoint
from dgamore.matsubara_frequencies import MFHelper
from dgamore.n_point_base import IAmNonLocal


def add_afzb(ax=None, kx=None, ky=None, lw=1.0, marker=""):
    """
    Draws the antiferromagnetic zone-boundary lines (and the BZ axes) onto an existing axis, and sets its limits and
    labels.

    :param ax: The matplotlib axis to draw on.
    :param kx: The kx grid values.
    :param ky: The ky grid values.
    :param lw: Line width of the drawn lines.
    :param marker: Marker style for the drawn lines.
    :return: None.
    """
    if np.any(kx < 0):
        ax.plot(np.linspace(-np.pi, 0, 101), np.linspace(0, np.pi, 101), "--k", lw=lw, marker=marker)
        ax.plot(np.linspace(-np.pi, 0, 101), np.linspace(0, -np.pi, 101), "--k", lw=lw, marker=marker)
        ax.plot(np.linspace(0, np.pi, 101), np.linspace(-np.pi, 0, 101), "--k", lw=lw, marker=marker)
        ax.plot(np.linspace(0, np.pi, 101), np.linspace(np.pi, 0, 101), "--k", lw=lw, marker=marker)
        ax.plot(kx, 0 * kx, "-k", lw=lw, marker=marker)
        ax.plot(0 * ky, ky, "-k", lw=lw, marker=marker)
    else:
        ax.plot(np.linspace(0, np.pi, 101), np.linspace(np.pi, 2 * np.pi, 101), "--k", lw=lw, marker=marker)
        ax.plot(np.linspace(np.pi, 0, 101), np.linspace(0, np.pi, 101), "--k", lw=lw, marker=marker)
        ax.plot(np.linspace(np.pi, 2 * np.pi, 101), np.linspace(0, np.pi, 101), "--k", lw=lw, marker=marker)
        ax.plot(np.linspace(np.pi, 2 * np.pi, 101), np.linspace(np.pi * 2, np.pi, 101), "--k", lw=lw, marker=marker)
        ax.plot(kx, np.pi * np.ones_like(kx), "-k", lw=lw, marker=marker)
        ax.plot(np.pi * np.ones_like(ky), ky, "-k", lw=lw, marker=marker)

    ax.set_xlim(kx[0], kx[-1])
    ax.set_ylim(ky[0], ky[-1])
    ax.set_xlabel("$k_x$")
    ax.set_ylabel("$k_y$")


_K_TICKS = [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi]
_K_TICK_LABELS = [r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"]


def _kz0_plane(obj: IAmNonLocal, index: tuple, pi_shift: bool) -> np.ndarray:
    r"""
    Returns ``obj[kx, ky, kz = 0, *index]``, shifted by :math:`\pi` along :math:`k_x` and :math:`k_y` only (so a 3D
    grid keeps its :math:`k_z = 0` plane) and closed periodically along both, for the closed grids of
    :attr:`~dgamore.brillouin_zone.KGrid.kx_shift_closed`. Only the plane is copied.

    :param obj: The momentum-dependent object.
    :param index: The indices of the axes after the momenta.
    :param pi_shift: Whether to shift :math:`k_x` and :math:`k_y` by :math:`\pi`.
    :return: The plane of shape ``(nx + 1, ny + 1, ...)``.
    """
    mat = obj.mat.reshape(*obj.nq, *obj.mat.shape[1:]) if obj.has_compressed_q_dimension else obj.mat
    plane = mat[(slice(None), slice(None), 0, *index)]
    if pi_shift:
        plane = np.roll(plane, (plane.shape[0] // 2, plane.shape[1] // 2), axis=(0, 1))
    plane = np.concatenate([plane, plane[:1]], axis=0)
    return np.concatenate([plane, plane[:, :1]], axis=1)


def _format_k_axes(ax, kx: np.ndarray, ky: np.ndarray, zone_boundary: bool = True) -> None:
    r"""
    Sets the limits, labels and :math:`\pi` ticks of a :math:`(k_x, k_y)` panel, optionally with the
    antiferromagnetic zone boundary (see :func:`add_afzb`).

    :param ax: The matplotlib axis.
    :param kx: The kx grid values.
    :param ky: The ky grid values.
    :param zone_boundary: Whether to draw the zone boundary.
    :return: None.
    """
    if zone_boundary:
        add_afzb(ax=ax, kx=kx, ky=ky, lw=0.6)
    ax.set(xlim=(kx[0], kx[-1]), ylim=(ky[0], ky[-1]), xlabel=r"$k_x$", ylabel=r"$k_y$", aspect="equal")
    ax.set_xticks(_K_TICKS, _K_TICK_LABELS)
    ax.set_yticks(_K_TICKS, _K_TICK_LABELS)


def _colorbar(fig, ax, im):
    """
    Adds a colorbar with at most five round ticks next to one axis or a list of axes sharing the color scale.

    :param fig: The figure.
    :param ax: The axis, or the axes, the colorbar belongs to.
    :param im: The mappable.
    :return: The colorbar.
    """
    cb = fig.colorbar(im, ax=ax, shrink=0.85, aspect=25)
    cb.locator = ticker.MaxNLocator(nbins=5)
    cb.update_ticks()
    return cb


def find_zeros(mat: np.ndarray) -> np.ndarray:
    """
    Finds the zero crossings (zero contour) of a real 2D field via a matplotlib contour at level 0.

    :param mat: The 2D array whose zero contour is sought (the real part is used).
    :return: The integer index coordinates of the zero-contour vertices.
    """
    ind_x = np.arange(mat.shape[0])
    ind_y = np.arange(mat.shape[1])

    cs1 = plt.contour(ind_x, ind_y, mat.T.real, cmap="magma", levels=[0])
    paths = cs1.get_paths()
    plt.close()
    paths = np.atleast_1d(paths)
    vertices = []
    for path in paths:
        vertices.extend(path.vertices)
    return np.array(vertices, dtype=int)


def sigma_loc_checks(
    siw_arr: list[np.ndarray],
    labels: list[str],
    beta: float,
    output_dir: str = "./",
    show: bool = False,
    save: bool = True,
    name: str = "",
    xmax: float = 0,
) -> None:
    r"""
    Produces the routine local self-energy diagnostic plots (real/imaginary part, linear and log-log) for a set of
    self-energies.

    :param siw_arr: List of local self-energy arrays (one fermionic frequency axis each).
    :param labels: Plot labels, one per self-energy.
    :param beta: Inverse temperature :math:`\beta` (sets the default x-axis range).
    :param output_dir: Directory to save the figure to.
    :param show: Whether to display the figure.
    :param save: Whether to save the figure.
    :param name: Name tag used in the output filename.
    :param xmax: Largest Matsubara index :math:`n` on the x-axis (defaults to ``5 + 2*beta`` if 0).
    :return: None.
    """
    if xmax == 0:
        xmax = 5 + 2 * beta
    xmax = (2 * xmax + 1) * np.pi / beta
    fig, axes = plt.subplots(ncols=2, nrows=2, figsize=(8, 5))
    axes = axes.flatten()

    for i, siw in enumerate(siw_arr):
        vn = MFHelper.vn(np.size(siw) // 2, beta)
        axes[0].plot(vn, siw.real, label=labels[i])
        axes[1].plot(vn, siw.imag, label=labels[i])
        axes[2].loglog(vn, siw.real, label=labels[i])
        axes[3].loglog(vn, np.abs(siw.imag), label=labels[i])

    for i in range(4):
        axes[i].set_xlabel(r"$\nu_n$")

    axes[0].set_ylabel(r"$\Re \Sigma(i\nu_n)$")
    axes[1].set_ylabel(r"$\Im \Sigma(i\nu_n)$")
    axes[2].set_ylabel(r"$\Re \Sigma(i\nu_n)$")
    axes[3].set_ylabel(r"$|\Im \Sigma(i\nu_n)|$")

    axes[0].set_xlim(0, xmax)
    axes[1].set_xlim(0, xmax)
    axes[2].set_xlim(None, xmax)
    axes[3].set_xlim(None, xmax)
    plt.legend()
    axes[1].set_ylim(None, 0)
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(output_dir, f"sde_{name}_check.pdf"), bbox_inches="tight", pad_inches=0.05)
    if show:
        plt.show()
    else:
        plt.close()


def chi_checks(
    chi_dens_list: list[np.ndarray],
    chi_magn_list: list[np.ndarray],
    beta: float,
    labels: list[str],
    e_kin: float,
    output_dir: str = "./",
    orbs=[0, 0, 0, 0],
    show: bool = False,
    save: bool = True,
    name: str = "",
):
    r"""
    Produces the routine diagnostic plots for the density and magnetic susceptibilities (linear and log-log, with the
    :math:`1/\omega^2` kinetic-energy asymptote overlaid).

    :param chi_dens_list: List of density susceptibility arrays.
    :param chi_magn_list: List of magnetic susceptibility arrays.
    :param beta: Inverse temperature :math:`\beta`.
    :param labels: Plot labels, one per susceptibility.
    :param e_kin: Kinetic energy, used to draw the high-frequency asymptote.
    :param output_dir: Directory to save the figure to.
    :param orbs: The four orbital indices to plot.
    :param show: Whether to display the figure.
    :param save: Whether to save the figure.
    :param name: Name tag used in the output filename.
    :return: None.
    """
    fig, axes = plt.subplots(ncols=2, nrows=2, figsize=(8, 5), dpi=500)
    axes = axes.flatten()
    niw_chi_input = np.size(chi_dens_list[0][*orbs, :])

    for i, cd in enumerate(chi_dens_list):
        axes[0].plot(MFHelper.wn(len(cd[*orbs, :]) // 2), cd[*orbs, :].real, label=labels[i])
    axes[0].set_ylabel(r"$\Re \chi(i\omega_n)_{dens}$")
    axes[0].legend()

    for i, cd in enumerate(chi_magn_list):
        axes[1].plot(MFHelper.wn(len(cd[*orbs, :]) // 2), cd[*orbs, :].real, label=labels[i])
    axes[1].set_ylabel(r"$\Re \chi(i\omega_n)_{magn}$")
    axes[1].legend()

    for i, cd in enumerate(chi_dens_list):
        axes[2].loglog(MFHelper.wn(len(cd[*orbs, :]) // 2), cd[*orbs, :].real, label=labels[i], ms=0)
    axes[2].loglog(
        MFHelper.wn(niw_chi_input),
        np.real(1 / (1j * MFHelper.wn(niw_chi_input, beta) + 0.000001) ** 2 * e_kin) * 2,
        ls="--",
        label="Asympt",
        ms=0,
    )
    axes[2].set_ylabel(r"$\Re \chi(i\omega_n)_{dens}$")
    axes[2].legend()

    for i, cd in enumerate(chi_magn_list):
        axes[3].loglog(MFHelper.wn(len(cd[*orbs, :]) // 2), cd[*orbs, :].real, label=labels[i], ms=0)
    axes[3].loglog(
        MFHelper.wn(niw_chi_input),
        np.real(1 / (1j * MFHelper.wn(niw_chi_input, beta) + 0.000001) ** 2 * e_kin) * 2,
        "--",
        label="Asympt",
        ms=0,
    )
    axes[3].set_ylabel(r"$\Re \chi(i\omega_n)_{magn}$")
    axes[3].legend()
    axes[0].set_xlim(-1, 10)
    axes[1].set_xlim(-1, 10)
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(output_dir, f"chi_dens_magn_{name}.pdf"), bbox_inches="tight", pad_inches=0.05)
    if show:
        plt.show()
    else:
        plt.close()


def plot_nu_nup(
    obj: LocalFourPoint,
    orbs: np.ndarray | list | tuple = (0, 0, 0, 0),
    omega: int = 0,
    do_save: bool = True,
    output_dir: str = "./",
    name: str = "Name",
    colormap: str = "RdBu_r",
    show: bool = False,
) -> None:
    r"""
    Plots the real and imaginary parts of a local four-point object in the :math:`(\nu, \nu')` plane for fixed
    orbitals and bosonic frequency :math:`\omega`, frequencies in units of :math:`\pi/\beta` and each part on a color
    scale symmetric about zero.

    :param obj: The :class:`LocalFourPoint` to plot.
    :param orbs: The four orbital indices to select.
    :param omega: The bosonic frequency index :math:`m` to plot, :math:`\omega_m = 2 m \pi/\beta`.
    :param do_save: Whether to save the figure.
    :param output_dir: Directory to save the figure to.
    :param name: Figure title and output filename tag.
    :param colormap: The matplotlib colormap, a diverging one.
    :param show: Whether to display the figure.
    :return: None.
    :raises ValueError: If ``omega`` is out of range (negative for a half-range object) or ``orbs`` does not have
        four entries.
    """
    if np.abs(omega) > obj.niw or (omega < 0 and not obj.full_niw_range):
        raise ValueError(f"Omega {omega} out of range.")
    if len(orbs) != 4:
        raise ValueError("'orbs' needs to be of size 4.")

    mat = obj.mat[*orbs, omega + obj.niw if obj.full_niw_range else omega]
    nu = 2 * MFHelper.vn(obj.niv) + 1
    fig, axes = plt.subplots(ncols=2, figsize=(7.5, 3.3), layout="constrained")
    for ax, part, values in zip(axes, ("Re", "Im"), (mat.real, mat.imag)):
        vmax = np.abs(values).max() or 1.0
        im = ax.pcolormesh(nu, nu, values, cmap=colormap, vmin=-vmax, vmax=vmax, rasterized=True)
        ax.set_title(rf"$\mathrm{{{part}}}$")
        ax.set_xlabel(r"$\nu'\;[\pi/\beta]$")
        ax.set_aspect("equal")
        _colorbar(fig, ax, im)
    axes[0].set_ylabel(r"$\nu\;[\pi/\beta]$")
    w = "0" if omega == 0 else rf"{2 * omega}\pi/\beta"
    fig.suptitle(rf"{name}, orbitals {''.join(str(o) for o in orbs)}, $\omega = {w}$")
    if do_save:
        plt.savefig(os.path.join(output_dir, f"{name}_w{omega}.pdf"), bbox_inches="tight", pad_inches=0.05, dpi=300)
    if show:
        plt.show()
    else:
        plt.close()


def plot_two_point_kx_ky(
    obj: LocalNPoint | IAmNonLocal,
    kx: np.ndarray,
    ky: np.ndarray,
    pi_shift: bool = True,
    title: str = "",
    name: str = "",
    orbs: np.ndarray | list | tuple = (0, 0),
    output_dir="./",
    cmap="magma",
    scatter=None,
    save: bool = True,
    show: bool = False,
):
    r"""
    Plots the real and imaginary parts of a two-point function in the :math:`(k_x, k_y)` plane (at :math:`k_z = 0`
    and the first positive Matsubara frequency :math:`\nu = \pi/\beta`) for fixed orbitals, with the antiferromagnetic
    zone boundary and optional scatter points overlaid.

    :param obj: The two-point object to plot (a :class:`LocalNPoint` / :class:`IAmNonLocal`).
    :param kx: The kx grid values for the plot axes.
    :param ky: The ky grid values for the plot axes.
    :param pi_shift: Whether to shift :math:`k_x` and :math:`k_y` by :math:`\pi` before plotting.
    :param title: The symbol of the function in math mode, e.g. ``r"\Sigma"``; orbitals, momentum and frequency are
        appended.
    :param name: Output filename tag.
    :param orbs: The two orbital indices to select.
    :param output_dir: Directory to save the figure to.
    :param cmap: The matplotlib colormap.
    :param scatter: Optional ``[N, 2]`` array of points to scatter on the plot (e.g. Fermi-surface points).
    :param save: Whether to save the figure.
    :param show: Whether to display the figure.
    :return: None.
    :raises ValueError: If ``orbs`` does not have two entries.
    """
    if len(orbs) != 2:
        raise ValueError("'orbs' needs to be of size 2.")

    plane = _kz0_plane(obj, (*orbs, obj.mat.shape[-1] // 2), pi_shift)
    fig, axes = plt.subplots(ncols=2, figsize=(7.5, 3.3), layout="constrained")
    for ax, part, values in zip(axes, ("Re", "Im"), (plane.real, plane.imag)):
        im = ax.pcolormesh(kx, ky, values.T, cmap=cmap, rasterized=True)
        ax.set_title(rf"$\mathrm{{{part}}}$")
        _format_k_axes(ax, kx, ky)
        _colorbar(fig, ax, im)
        if scatter is not None:
            colors = plt.get_cmap(cmap)(np.linspace(0, 1, np.shape(scatter)[0]))
            ax.scatter(scatter[:, 0], scatter[:, 1], marker="o", c=colors)
    axes[1].set_ylabel("")
    axes[1].tick_params(labelleft=False)
    fig.suptitle(rf"${title}_{{{orbs[0]}{orbs[1]}}}(k_x, k_y, k_z = 0;\, \nu = \pi/\beta)$")
    if save:
        plt.savefig(os.path.join(output_dir, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.05, dpi=300)
    if show:
        plt.show()
    else:
        plt.close()


def plot_two_point_kx_ky_real_and_imag(
    obj: LocalNPoint | IAmNonLocal,
    kx: np.ndarray,
    ky: np.ndarray,
    pi_shift: bool = True,
    title: str = "",
    name: str = "",
    orbs: np.ndarray | list | tuple = (0, 0),
    output_dir="./",
    cmap="magma",
    save: bool = True,
    show: bool = False,
):
    r"""
    Plots a two-point function in the :math:`(k_x, k_y)` plane for fixed orbitals, writing the real and imaginary
    parts to two separate files.

    :param obj: The two-point object to plot (a :class:`LocalNPoint` / :class:`IAmNonLocal`).
    :param kx: The kx grid values for the plot axes.
    :param ky: The ky grid values for the plot axes.
    :param pi_shift: Whether to shift :math:`k_x` and :math:`k_y` by :math:`\pi` before plotting.
    :param title: The symbol of the function in math mode, e.g. ``r"\Sigma"``; orbitals, momentum and frequency
        (:math:`k_z = 0`, :math:`\nu = \pi/\beta`) are appended.
    :param name: Output filename tag (``_real``/``_imag`` is appended).
    :param orbs: The two orbital indices to select.
    :param output_dir: Directory to save the figures to.
    :param cmap: The matplotlib colormap.
    :param save: Whether to save the figures.
    :param show: Whether to display the figures.
    :return: None.
    :raises ValueError: If ``orbs`` does not have two entries.
    """
    cm = 1.0 / 2.54
    if len(orbs) != 2:
        raise ValueError("'orbs' needs to be of size 2.")

    plane = _kz0_plane(obj, (*orbs, obj.mat.shape[-1] // 2), pi_shift)
    label = rf"{title}_{{{orbs[0]}{orbs[1]}}}(k_x, k_y, k_z = 0;\, \nu = \pi/\beta)"
    for part, values in (("Re", plane.real), ("Im", plane.imag)):
        fig, ax = plt.subplots(figsize=(9 * cm, 8 * cm), layout="constrained")
        im = ax.pcolormesh(kx, ky, values.T, cmap=cmap, rasterized=True)
        ax.set_title(rf"$\mathrm{{{part}}}\, {label}$")
        _format_k_axes(ax, kx, ky, zone_boundary=False)
        _colorbar(fig, ax, im)
        if save:
            plt.savefig(
                os.path.join(output_dir, f"{name}_{"real" if part == "Re" else "imag"}.pdf"),
                bbox_inches="tight",
                pad_inches=0.05,
                dpi=300,
            )
        if show:
            plt.show()
        else:
            plt.close()


def plot_two_point_kx_ky_with_fs_points(
    obj: LocalNPoint | IAmNonLocal,
    k_grid: KGrid,
    kx: np.ndarray,
    ky: np.ndarray,
    pi_shift: bool = True,
    title: str = "",
    name: str = "",
    orbs: np.ndarray | list | tuple = (0, 0),
    output_dir="./",
    cmap="magma",
    do_save: bool = True,
    show: bool = False,
):
    r"""
    Plots a two-point function in the :math:`(k_x, k_y)` plane for fixed orbitals, with the Fermi-surface points
    (zero crossings of the quantity in the reduced BZ quadrant) scattered on top (see :func:`plot_two_point_kx_ky`).

    :param obj: The two-point object to plot (a :class:`LocalNPoint` / :class:`IAmNonLocal`).
    :param k_grid: The :class:`KGrid` providing the k-axis values for the Fermi-surface points.
    :param kx: The kx grid values for the plot axes.
    :param ky: The ky grid values for the plot axes.
    :param pi_shift: Whether to shift the momentum grid by :math:`\pi` before plotting.
    :param title: The symbol of the function in math mode (see :func:`plot_two_point_kx_ky`).
    :param name: Output filename tag.
    :param orbs: The two orbital indices to select.
    :param output_dir: Directory to save the figure to.
    :param cmap: The matplotlib colormap.
    :param do_save: Whether to save the figure.
    :param show: Whether to display the figure.
    :return: None.
    """
    mat = obj.mat[..., 0, orbs[0], orbs[1], obj.niv][: obj.nq[0] // 2, : obj.nq[1] // 2]
    fs_ind = find_zeros(mat)
    n_fs = np.shape(fs_ind)[0]
    fs_ind = fs_ind[: n_fs // 2]
    fs_points = np.stack((k_grid.kx[fs_ind[:, 0]], k_grid.ky[fs_ind[:, 1]]), axis=1)
    plot_two_point_kx_ky(obj, kx, ky, pi_shift, title, name, orbs, output_dir, cmap, fs_points, do_save, show)


def plot_gap_function(
    obj: GapFunction,
    kx: np.ndarray,
    ky: np.ndarray,
    name: str = "",
    orbs: np.ndarray | list | tuple = (0, 0),
    output_dir="./",
    cmap="RdBu_r",
    scatter=None,
    do_save: bool = True,
    show: bool = False,
):
    r"""
    Plots the real part of the gap function in the :math:`(k_x, k_y)` plane at :math:`k_z = 0` for fixed orbitals.
    Rather than the real/imaginary parts, it shows the values at :math:`\nu = -\pi/\beta` and :math:`+\pi/\beta` on
    one color scale symmetric about zero, so the sign structure and the frequency parity (equal or inverted colors) are
    visible.

    :param obj: The :class:`GapFunction` to plot.
    :param kx: The kx grid values for the plot axes.
    :param ky: The ky grid values for the plot axes.
    :param name: Output filename tag.
    :param orbs: The two orbital indices to select.
    :param output_dir: Directory to save the figure to.
    :param cmap: The matplotlib colormap, a diverging one.
    :param scatter: Optional ``[N, 2]`` array of points to scatter on the plot.
    :param do_save: Whether to save the figure.
    :param show: Whether to display the figure.
    :return: None.
    :raises ValueError: If ``orbs`` does not have two entries.
    """
    if len(orbs) != 2:
        raise ValueError("'orbs' needs to be of size 2.")

    niv_pp = obj.mat.shape[-1] // 2
    gap = _kz0_plane(obj, (*orbs, slice(niv_pp - 1, niv_pp + 1)), True).real
    vmax = np.abs(gap).max() or 1.0
    fig, axes = plt.subplots(ncols=2, figsize=(7.5, 3.3), layout="constrained")
    for ax, values, sign in zip(axes, np.moveaxis(gap, -1, 0), "-+"):
        im = ax.pcolormesh(kx, ky, values.T, cmap=cmap, vmin=-vmax, vmax=vmax, rasterized=True)
        ax.set_title(rf"$\nu = {sign}\pi/\beta$")
        _format_k_axes(ax, kx, ky)
        if scatter is not None:
            colors = plt.get_cmap(cmap)(np.linspace(0, 1, np.shape(scatter)[0]))
            ax.scatter(scatter[:, 0], scatter[:, 1], marker="o", c=colors)
    axes[1].set_ylabel("")
    axes[1].tick_params(labelleft=False)
    _colorbar(fig, axes, im)
    channel = {"sing": "singlet", "trip": "triplet"}.get(obj.channel.value, obj.channel.value)
    fig.suptitle(rf"{channel}: $\mathrm{{Re}}\,\Delta_{{{orbs[0]}{orbs[1]}}}(k_x, k_y, k_z = 0;\, \nu)$")
    if do_save:
        plt.savefig(os.path.join(output_dir, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.05, dpi=300)
    if show:
        plt.show()
    else:
        plt.close()


def plot_spectrum(
    a_w: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    kz: np.ndarray,
    high_sym_points: list[tuple[float, float, float, str]],
    energy_window: tuple[float, float],
    beta: float,
    title: str,
    fermi_energy: float = 0,
    output_dir="./",
    name: str = "",
    cmap="magma",
    do_save: bool = True,
    show: bool = False,
):
    r"""
    Plots the total (band-summed) spectral function :math:`A(\mathbf{k}, \omega)` along a high-symmetry k-path,
    interpolating the BZ-gridded data onto the path. The spectral function is expected in the band-diagonal basis.

    :param a_w: The spectral function of shape ``[kx, ky, kz, n_bands, w]``.
    :param kx: The kx grid values.
    :param ky: The ky grid values.
    :param kz: The kz grid values.
    :param high_sym_points: The path corner points as ``(kx, ky, kz, label)`` tuples (fractional coordinates).
    :param energy_window: The real-frequency window ``(w_min, w_max)`` for the y-axis.
    :param beta: Inverse temperature :math:`\beta` (sets the real-frequency axis mapping).
    :param title: The plot title.
    :param fermi_energy: Energy offset subtracted so the Fermi level sits at zero.
    :param output_dir: Directory to save the figure to.
    :param name: Output filename tag.
    :param cmap: The matplotlib colormap.
    :param do_save: Whether to save the figure.
    :param show: Whether to display the figure.
    :return: None.
    """
    n_per_seg = 200
    # Determine Grid Properties for wrapping
    k_axes = (kx, ky, kz)

    a_w = np.sum(a_w, axis=-2)  # sum over bands to get total spectral function

    periods = []
    for ax in k_axes:
        if len(ax) > 1:
            step = ax[1] - ax[0]
            periods.append(ax.max() - ax.min() + step)
        else:
            periods.append(2 * np.pi)
    periods = np.array(periods)

    k_mins = np.array([ax.min() for ax in k_axes])

    path_segments = []
    labels = [rf"$\Gamma$" if "gamma" in p[3].lower() else rf"${p[3]}$" for p in high_sym_points]
    points = np.array([p[:3] for p in high_sym_points])
    points *= periods

    for i in range(len(points) - 1):
        start, end = points[i], points[i + 1]
        # Linear interpolation between high-symmetry points
        seg = np.linspace(start, end, n_per_seg, endpoint=(i == len(points) - 2))
        path_segments.append(seg)
    full_path = np.vstack(path_segments)

    # Wrapping & Interpolation
    path_wrapped = k_mins + (full_path - k_mins) % periods

    nw = a_w.shape[-1]
    a_on_path = np.zeros((len(full_path), nw))

    # Create interpolator for each energy slice
    for i in range(nw):
        interp = RegularGridInterpolator(k_axes, a_w[..., i], bounds_error=False, fill_value=None)
        a_on_path[:, i] = interp(path_wrapped)

    a_on_path = np.nan_to_num(a_on_path)

    # Calculate X-axis (Arc Length)
    dists = np.sqrt(np.sum(np.diff(full_path, axis=0) ** 2, axis=1))
    arc = np.concatenate(([0], np.cumsum(dists)))
    tick_indices = [min(i * n_per_seg, len(arc) - 1) for i in range(len(labels))]
    tick_x = arc[tick_indices]

    # 5. Plotting
    fig, ax = plt.subplots(figsize=(8, 5))
    v_max = np.percentile(a_on_path, 98)

    w_axis = 5 * beta * np.tan(np.linspace(-np.pi / 2.1, np.pi / 2.1, num=nw, endpoint=True)) / np.tan(np.pi / 2.1)

    pm = ax.pcolormesh(
        arc, w_axis - fermi_energy, a_on_path.T, cmap=cmap, shading="gouraud", rasterized=True, vmin=0, vmax=v_max
    )

    # Formatting
    ax.set_xticks(tick_x)
    ax.set_xticklabels(labels)
    ax.set_xlim(arc[0], arc[-1])
    ax.set_ylim(*energy_window)
    ax.set_ylabel(r"$\omega - \varepsilon_{\mathrm{F}}$ [eV]")
    ax.set_title(title)

    # Guidelines
    for tx in tick_x:
        ax.axvline(tx, color="white", alpha=0.3, lw=0.8)
    ax.axhline(0, color="white", lw=1.2, ls="--", alpha=0.6)

    cbar = fig.colorbar(pm, pad=0.02)
    cbar.set_label(r"$A(\mathbf{k}, \omega)$")

    plt.tight_layout()
    if do_save:
        plt.savefig(os.path.join(output_dir, f"spectrum_{name}.png"), dpi=400)
    if show:
        plt.show()
