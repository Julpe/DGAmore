# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems
r"""
Single-particle self-energy. :class:`SelfEnergy` wraps the (possibly momentum-dependent) self-energy
:math:`\Sigma^{\mathrm{k}}_{12}` and provides its high-frequency moments (:math:`\Sigma_\infty` and the
:math:`1/\imath\nu` coefficient), tools to estimate the core frequency box, to append the analytic asymptotic tail
beyond the core, to polynomial-fit the tail, and to interpolate the self-energy between temperatures. The moments are
obtained by fitting the highest available Matsubara frequencies.
"""

import contextlib
import io
import itertools as it
import warnings

import numpy as np
from scipy.interpolate import PchipInterpolator, interp1d

from dgamore import symmetry_reduction
from dgamore.matsubara_frequencies import MFHelper
from dgamore.mpi_utils import MpiDistributor
from dgamore.two_point import TwoPoint


class SelfEnergy(TwoPoint):
    r"""
    The (possibly momentum-dependent) single-particle self-energy :math:`\Sigma^{\mathrm{k}}_{12}`. On top of the
    two-point orbital bookkeeping inherited from :class:`LocalTwoPoint` it provides the high-frequency moments
    (:math:`\Sigma_\infty` and the :math:`1/\imath\nu` coefficient), an estimate of the core frequency box, the
    construction/append of the analytic asymptotic tail beyond the core, a polynomial tail fit, and the
    temperature/frequency interpolation between grids. The moments are obtained by fitting the highest available
    Matsubara frequencies.
    """

    # Upper bound (in bytes) on the transient of symmetrize_time_reversal: the gathered partners and their average of
    # one fermionic chunk, so a full-BZ self-energy is never duplicated. Narrow chunks make the partner gather slow.
    _TR_CHUNK_BYTES = 1024**3

    def __init__(
        self,
        mat: np.ndarray,
        nk: tuple[int, int, int] = (1, 1, 1),
        full_niv_range: bool = True,
        has_compressed_q_dimension: bool = False,
        estimate_niv_core: bool = False,
        calc_smom: bool = True,
        beta: float = None,
    ):
        r"""
        Initializes the self-energy and, unless disabled, fits its high-frequency moments and estimates the core box.

        :param mat: Underlying self-energy array (two orbital axes and one fermionic frequency axis, optionally
            preceded by momentum axes).
        :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
        :param full_niv_range: Whether the object spans the full (signed) fermionic range or only :math:`\nu \geq 0`.
        :param has_compressed_q_dimension: Whether the momentum is stored as a single compressed axis ``[q, ...]``
            (True) or as three separate axes ``[kx, ky, kz, ...]`` (False).
        :param estimate_niv_core: If True, estimate the core frequency box from the deviation to the asymptotic tail;
            otherwise the core extends over the full stored box.
        :param calc_smom: If True, fit the high-frequency moments :math:`(\Sigma_\infty, \Sigma_1)` on construction.
        :param beta: Inverse temperature :math:`\beta` used for the Matsubara frequencies in the moment fit and the
            asymptotic tail.
        """
        TwoPoint.__init__(self, mat, nk, full_niv_range, has_compressed_q_dimension)
        # TODO: check if this is a reasonable value. I'd suggest it depends on the input data size.
        self._niv_core_min = 20
        self._beta = beta

        if calc_smom:
            self._smom0, self._smom1 = self.fit_smom()
        self._niv_core = self._estimate_niv_core() if estimate_niv_core else self.niv

    @property
    def smom(self) -> tuple[np.ndarray, np.ndarray]:
        r"""
        The fitted high-frequency moments of the self-energy.

        :return: The first two high-frequency moments :math:`(\Sigma_\infty, \Sigma_1)` of the self-energy, each of
            shape ``[o1, o2]``.
        """
        return self._smom0, self._smom1

    @staticmethod
    def _n_freq_fit(niv: int) -> int:
        """
        Returns the number of positive frequencies the moment fits use: the top fifth of ``niv``, at least four.

        :param niv: Number of positive fermionic frequencies.
        :return: The fit-window length.
        """
        return max(int(0.2 * niv), 4)

    def fit_smom(self, n_freq: int | None = None):
        r"""
        Fits the first two high-frequency moments of the (k-averaged) self-energy from the highest stored Matsubara
        frequencies: the constant Hartree shift :math:`\Sigma_\infty` and the :math:`1/\imath\nu` coefficient
        :math:`\Sigma_1`, see :meth:`_hermitian_moments`. At least four frequencies are used for the fit unless
        ``n_freq`` is given; one frequency gives the exact moments of a self-energy whose outermost frequency lies in
        a shell :math:`\Sigma_\infty - \Sigma_1/\imath\nu`, however short that shell is.

        :param n_freq: Number of the highest positive frequencies the moments are averaged over; ``None`` for the
            default window (see :meth:`_n_freq_fit`).
        :return: The tuple ``(mom0, mom1)`` of moments, each of shape ``[o1, o2]``.
        """
        # k-average over whatever momenta are stored (full or irreducible BZ, either momentum layout)
        mat_half_v = np.mean(self.mat[..., self.niv :].reshape(-1, self.n_bands, self.n_bands, self.niv), axis=0)
        iv = 1j * MFHelper.vn(self.niv, self._beta, return_only_positive=True)

        n_freq_fit = self._n_freq_fit(self.niv) if n_freq is None else n_freq

        iwfit = iv[self.niv - n_freq_fit :][None, None, :]  # * np.eye(self.n_bands)[:, :, None]
        fitdata = mat_half_v[..., self.niv - n_freq_fit :]

        return self._hermitian_moments(fitdata, iwfit)

    @staticmethod
    def _hermitian_moments(fitdata: np.ndarray, iwfit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Averages the two Hermitian tail moments over a fit window of the k-averaged self-energy
        :math:`\Sigma^{\nu}_{12} = \Sigma_{\infty;12} - \Sigma_{1;12}/\imath\nu`: the Hermitian part
        :math:`(\Sigma^{\nu} + \Sigma^{\nu\dagger})/2` gives :math:`\Sigma_\infty`, the anti-Hermitian part
        :math:`-\imath\nu (\Sigma^{\nu} - \Sigma^{\nu\dagger})/2` gives :math:`\Sigma_1`. For an orbitally
        symmetric self-energy (:math:`\Sigma_{12} = \Sigma_{21}`, e.g. a real Hamiltonian) this is the elementwise
        real-part / imaginary-part fit, and the moments are returned as real arrays; imaginary parts within 100
        machine epsilons of the storage precision count as zero.

        :param fitdata: The k-averaged self-energy over the fit window, shape ``[o1, o2, v]``.
        :param iwfit: The Matsubara frequencies :math:`\imath\nu` of the fit window, shape ``[1, 1, v]``.
        :return: The tuple ``(mom0, mom1)`` of moments, each of shape ``[o1, o2]``.
        """
        hermitian = 0.5 * (fitdata + np.conj(np.swapaxes(fitdata, 0, 1)))
        anti_hermitian = fitdata - hermitian
        vn = iwfit.imag
        # real and imaginary parts are averaged separately so the symmetric case reproduces the real-array sums exactly
        mom0 = np.mean(hermitian.real, axis=-1) + 1j * np.mean(hermitian.imag, axis=-1)
        mom1 = np.mean(anti_hermitian.imag * vn, axis=-1) - 1j * np.mean(anti_hermitian.real * vn, axis=-1)
        return np.real_if_close(mom0), np.real_if_close(mom1)

    def create_with_asympt_up_to_core(self) -> "SelfEnergy":
        """
        Returns a copy whose data inside the estimated core box is kept and whose shell (up to the full stored box) is
        replaced by the analytic asymptotic tail. A no-op (returns a copy) if the core already spans the full box or
        the tail is empty.

        :return: A copy of the self-energy with the asymptotic tail outside the core region.
        """
        # ``_get_asympt`` reads only the moments/grid (not ``mat``), and ``cut_niv`` already returns an independent
        # copy, so source from ``self`` directly and drop the wasteful initial ``deepcopy`` of the full array.
        asympt = self._get_asympt(niv=self.niv, n_min=0)

        if self._niv_core == self.niv:
            return self.copy()
        if asympt.niv == 0:
            return self.copy()

        copy = self.cut_niv(self._niv_core)
        if copy is self:
            # ``cut_niv`` was a no-op (``_niv_core >= self.niv``); deep-copy so the operation stays non-destructive.
            copy = self.copy()
        copy.mat = np.concatenate(
            (asympt.mat[..., : asympt.niv - copy.niv], copy.mat, asympt.mat[..., asympt.niv + copy.niv :]), axis=-1
        )
        return copy

    def append_asympt(self, niv: int):
        """
        Returns a copy with the analytic asymptotic tail appended on both ends so that the frequency box extends to
        ``niv``. A no-op (returns a copy) if ``niv <= self.niv``.

        :param niv: Target number of positive fermionic frequencies.
        :return: A copy of the self-energy extended to ``niv``.
        """
        asympt = self._get_asympt(niv, n_min=0)
        if niv <= self.niv:
            return self.copy()
        # ``np.concatenate`` allocates the result and only reads ``self.mat``, so clone the metadata without
        # duplicating the array first.
        copy = self._clone_without_mat()
        copy.mat = np.concatenate(
            (asympt.mat[..., : asympt.niv - self.niv], self.mat, asympt.mat[..., asympt.niv + self.niv :]), axis=-1
        )
        return copy

    def to_full_niv_range(self):
        r"""
        Extends the object to the full (signed) fermionic frequency range in place, using the Matsubara Hermiticity
        :math:`\Sigma^{\mathrm{k}}_{12}(-\nu) = [\Sigma^{\mathrm{k}}_{21}(\nu)]^*` (complex conjugate and orbital
        transpose). A no-op if there is no fermionic axis or the object is already full.

        :return: ``self`` in the full fermionic frequency range.
        """
        if self.num_vn_dimensions == 0 or self.full_niv_range:
            return self

        # the two orbital axes always sit directly in front of the fermionic axis, in every momentum layout
        negative_half = np.conj(np.flip(np.swapaxes(self.mat, -3, -2), axis=-1))
        self.mat = np.concatenate((negative_half, self.mat), axis=-1)
        self.update_original_shape()
        self._full_niv_range = True
        return self

    def __add__(self, other):
        """
        Operator form of :meth:`add` (``A + B``). See :meth:`add`.
        """
        return self.add(other)

    def __sub__(self, other):
        """
        Operator form of :meth:`sub` (``A - B``). See :meth:`sub`.
        """
        return self.sub(other)

    def add(self, other, copy: bool = True) -> "SelfEnergy":
        """
        Adds another :class:`SelfEnergy` (momentum dimensions are aligned first) or a numpy array; see :meth:`_add`.

        :param other: A :class:`SelfEnergy` or numpy array.
        :param copy: If True (default), return a new :class:`SelfEnergy`; if False, add ``other`` into ``self.mat`` in
            place (it must broadcast to that shape, and the sum is cast to its dtype) and return ``self``.
        :return: A new :class:`SelfEnergy` holding the sum (moments not recomputed), or ``self`` when ``copy=False``.
        """
        return self._add(other, copy=copy)

    def _add(self, other, subtract: bool = False, copy: bool = True) -> "SelfEnergy":
        """
        Adds another :class:`SelfEnergy` (momentum dimensions are aligned first) or a numpy array.

        :param other: A :class:`SelfEnergy` or numpy array.
        :param subtract: If True, subtract ``other`` instead of adding it (used by :meth:`sub` to avoid a negated copy).
        :param copy: If True (default), return a new :class:`SelfEnergy`; if False, accumulate into ``self.mat`` in
            place and return ``self``.
        :return: A new :class:`SelfEnergy` holding the sum (moments not recomputed), or ``self`` when ``copy=False``.
        :raises ValueError: If ``other`` is neither a :class:`SelfEnergy` nor a numpy array.
        """
        if not isinstance(other, (SelfEnergy, np.ndarray)):
            raise ValueError(f"Can not add {type(other)} to {type(self)}.")

        op = np.subtract if subtract else np.add
        other_mat = other if isinstance(other, np.ndarray) else self._align_q_dimensions_for_operations(other).mat
        if not copy:
            op(self.mat, other_mat, out=self.mat)
            return self
        return SelfEnergy(
            op(self.mat, other_mat),
            self.nq,
            self.full_niv_range,
            self.has_compressed_q_dimension,
            False,
            beta=self._beta,
        )

    def sub(self, other) -> "SelfEnergy":
        """
        Subtracts another :class:`SelfEnergy` or numpy array, implemented as ``self._add(other, subtract=True)`` (see
        :meth:`_add`).

        :param other: A :class:`SelfEnergy` or numpy array.
        :return: A new :class:`SelfEnergy` holding the difference.
        """
        return self._add(other, subtract=True)

    def concatenate_self_energies(
        self,
        other: "SelfEnergy",
        shell_offset: np.ndarray | None = None,
        out: np.ndarray | None = None,
        frequencies: slice | None = None,
    ) -> "SelfEnergy":
        """
        Builds a self-energy that keeps ``self`` inside its core box and uses ``other`` for the shell, up to
        ``other.niv``. An optional momentum-dependent constant is added to the shell frequencies only, e.g. the
        momentum-dependent part of the Hartree-Fock term that a momentum-local shell donor does not carry. Every
        frequency of the result is built on its own, so slabs of frequencies written one by one into ``out`` hold the
        bits of the whole concatenation.

        :param other: The self-energy supplying the shell frequencies; must have at least as many frequencies as ``self``.
        :param shell_offset: Constant added to every shell frequency, shape ``[q, o1, o2]`` in the compressed momentum
            layout (or broadcastable to it); ``None`` adds nothing.
        :param out: Array of the result's shape ``[q, o1, o2, 2 other.niv]`` the frequencies are written into (e.g. a
            shared-memory window), or ``None`` to allocate it.
        :param frequencies: The contiguous range of the result's frequency indices to build, or ``None`` for all;
            the other frequencies of ``out`` are left as they are.
        :return: A :class:`SelfEnergy` spanning ``other``'s frequency box, viewing ``out`` when given; its moments are
            fitted only when every frequency is built.
        :raises ValueError: If ``other`` has fewer frequencies than ``self``.
        """
        if self.niv > other.niv:
            raise ValueError("Can not concatenate with a self-energy that has less frequencies.")
        niv_diff = other.niv - self.niv

        self.compress_q_dimension()
        other = other.compress_q_dimension()

        # the shell donor's momentum axis broadcasts into the result, so a local tail is never tiled over the BZ
        n_v, core = 2 * other.niv, slice(niv_diff, niv_diff + 2 * self.niv)
        result_mat = np.empty(self.current_shape[:-1] + (n_v,), dtype=self.mat.dtype) if out is None else out
        lo, hi = (0, n_v) if frequencies is None else (frequencies.start, frequencies.stop)
        for start, stop in ((0, core.start), (core.start, core.stop), (core.stop, n_v)):
            first, last = max(start, lo), min(stop, hi)
            if first >= last:
                continue
            if start == core.start:
                result_mat[..., first:last] = self.mat[..., first - niv_diff : last - niv_diff]
                continue
            result_mat[..., first:last] = other.mat[..., first:last]
            if shell_offset is not None:
                result_mat[..., first:last] += np.asarray(shell_offset)[..., None]
        return SelfEnergy(
            result_mat,
            self.nq,
            self.full_niv_range,
            self.has_compressed_q_dimension,
            False,
            calc_smom=frequencies is None,
            beta=self._beta,
        )

    def symmetrize_time_reversal(self, frequencies: slice | None = None, momenta: slice | None = None) -> float:
        r"""
        Enforces the time-reversal relation of real hoppings, :math:`\Sigma^{(\mathbf{k},\nu)}_{12} =
        \Sigma^{(-\mathbf{k},\nu)}_{21}`, in place by averaging every momentum with its time-reversed partner,

        .. math:: \Sigma^{(\mathbf{k},\nu)}_{12} \to \tfrac{1}{2}\left(\Sigma^{(\mathbf{k},\nu)}_{12}
            + \Sigma^{(-\mathbf{k},\nu)}_{21}\right).

        The average keeps the Matsubara Hermiticity and the causality of the input. It runs over chunks of the
        fermionic axis whose transient (the gathered partners and their average) stays below ``_TR_CHUNK_BYTES``.
        Every frequency is averaged on its own, so contiguous ranges of ``frequencies`` averaged one by one hold the
        bits of the whole average. With ``momenta`` only the pairs :math:`(\mathbf{k}, -\mathbf{k})` whose smaller
        flat index lies in that range are averaged, both partners at once; the partner's average is the transpose of
        the other one with the bits of the whole average, so disjoint ranges covering the grid give its bits too.

        :param frequencies: The contiguous range of frequency indices to average, or ``None`` for all.
        :param momenta: The contiguous range of flat momentum indices whose pairs are averaged, or ``None`` for all.
        :return: The largest change of an element, i.e. half the largest time-reversal asymmetry of the input (of the
            averaged frequencies and pairs).
        :raises ValueError: If the momentum axis is not compressed.
        """
        if not self.has_compressed_q_dimension:
            raise ValueError("The time-reversal average needs a compressed momentum axis.")
        grid = np.array(self.nq)
        k = np.array(np.unravel_index(np.arange(grid.prod()), self.nq))
        minus = np.ravel_multi_index(tuple(-k % grid[:, None]), self.nq)
        if momenta is not None:
            ks = np.arange(*momenta.indices(len(minus)))
            ks = ks[ks <= minus[ks]]
            partners = minus[ks]

        mat = self.mat
        width = max(1, int(self._TR_CHUNK_BYTES // (2 * mat[..., :1].nbytes)))
        lo, hi = (0, mat.shape[-1]) if frequencies is None else (frequencies.start, frequencies.stop)
        removed = 0.0
        for start in range(lo, hi, width):
            block = mat[..., start : min(start + width, hi)]
            if momenta is None:
                average = block[minus].swapaxes(1, 2)
                average += block
                average *= 0.5
                removed = max(removed, float(np.abs(average - block).max()))
                block[...] = average
                continue
            average = block[partners].swapaxes(1, 2)
            average += block[ks]
            average *= 0.5
            change = max(
                np.abs(average - block[ks]).max(initial=0.0),
                np.abs(average.swapaxes(1, 2) - block[partners]).max(initial=0.0),
            )
            removed = max(removed, float(change))
            block[ks] = average
            block[partners] = average.swapaxes(1, 2)
        return removed

    def unfold_irreducible_momenta(
        self, k_grid: "KGrid", frequencies: slice | None = None, irreducible: slice | None = None
    ) -> None:
        r"""
        Enforces the point group of the grid (see :meth:`~dgamore.brillouin_zone.KGrid.auto_point_group`) in place by
        overwriting every momentum with the image of its irreducible representative, averaged over the elements that
        take the representative there (see :func:`~dgamore.symmetry_reduction.project_onto_point_group`), so the
        result obeys the group on every momentum, those an element maps to themselves included; a self-energy that
        already obeys it changes by rounding only. The average is taken in double precision, so rotations that only
        permute the orbitals and flip their signs leave no rounding behind. It runs over chunks of the fermionic axis
        whose transient (the irreducible rows and their unfold in double precision) stays below ``_TR_CHUNK_BYTES``.
        Every frequency is unfolded on its own, so contiguous ranges of ``frequencies`` unfolded one by one hold the
        bits of the whole unfold. With ``irreducible`` only the stars of those irreducible momenta are overwritten,
        each from its own representative, so disjoint ranges covering the irreducible momenta give the whole unfold's
        bits too.

        :param k_grid: The momentum grid carrying the irreducible momenta, their stars and the point group.
        :param frequencies: The contiguous range of frequency indices to unfold, or ``None`` for all.
        :param irreducible: The contiguous range of irreducible momenta (positions in the irreducible list) whose stars
            are overwritten, or ``None`` for all.
        :raises ValueError: If the momentum axis is not compressed.
        """
        if not self.has_compressed_q_dimension:
            raise ValueError("The unfold of the irreducible momenta needs a compressed momentum axis.")
        mat = self.mat
        maps, us = k_grid.auto_point_group()
        block_irr, targets = slice(None), None
        if irreducible is not None:
            block_irr = slice(*irreducible.indices(k_grid.nk_irr)[:2])
            inverse = k_grid.irrk_inv.reshape(-1)
            targets = np.flatnonzero((inverse >= block_irr.start) & (inverse < block_irr.stop))
        rows = k_grid.irrk_ind[block_irr]
        stars = k_grid.irrk_count[block_irr, None, None, None].astype(np.float64)
        width = max(1, int(self._TR_CHUNK_BYTES // (3 * mat[..., :1].nbytes)))
        lo, hi = (0, mat.shape[-1]) if frequencies is None else (frequencies.start, frequencies.stop)
        for start in range(lo, hi, width):
            block = mat[..., start : min(start + width, hi)]
            weighted = block[rows] * stars  # complex128
            unfolded = symmetry_reduction.project_onto_point_group(weighted, maps, us, rows=rows, targets=targets)
            if targets is None:
                block[...] = unfolded
            else:
                block[targets] = unfolded

    def fit_smom_concatenated(
        self, other: "SelfEnergy", shell_offset: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Fits the high-frequency moments that :meth:`fit_smom` would report for
        ``self.concatenate_self_energies(other, shell_offset)``, without building the momentum-resolved
        concatenation: only the fit window (the top fifth of ``other``'s positive frequencies) is assembled from the
        same column sources, so the moments are bit-identical to the full concatenation's fit.

        :param other: The self-energy supplying the shell frequencies; must have at least as many frequencies as ``self``.
        :param shell_offset: Constant added to every shell frequency, shape ``[q, o1, o2]`` in the compressed momentum
            layout (or broadcastable to it); ``None`` adds nothing.
        :return: The tuple ``(mom0, mom1)`` of moments, each of shape ``[o1, o2]``.
        :raises ValueError: If ``other`` has fewer frequencies than ``self``.
        """
        if self.niv > other.niv:
            raise ValueError("Can not concatenate with a self-energy that has less frequencies.")
        niv_res = other.niv
        niv_diff = niv_res - self.niv
        n_freq_fit = self._n_freq_fit(niv_res)

        self.compress_q_dimension()
        other = other.compress_q_dimension()

        # first absolute fit column and the core/shell boundary inside the window (the window never reaches the
        # negative shell, since it spans at most a fifth of the positive half)
        lo = 2 * niv_res - n_freq_fit
        split = min(max(niv_res + self.niv, lo), 2 * niv_res)

        mat_fit = np.empty(self.current_shape[:-1] + (n_freq_fit,), dtype=self.mat.dtype)
        mat_fit[..., : split - lo] = self.mat[..., lo - niv_diff : split - niv_diff]
        mat_fit[..., split - lo :] = other.mat[..., split:]
        if shell_offset is not None:
            mat_fit[..., split - lo :] += np.asarray(shell_offset)[..., None]

        fitdata = np.mean(mat_fit.reshape(*self.nq, self.n_bands, self.n_bands, n_freq_fit), axis=(0, 1, 2))
        iv = 1j * MFHelper.vn(niv_res, self._beta, return_only_positive=True)
        iwfit = iv[niv_res - n_freq_fit :][None, None, :]

        return self._hermitian_moments(fitdata, iwfit)

    def shell_offset_from(self, other: "SelfEnergy") -> np.ndarray:
        """
        Returns the momentum-dependent constant by which the outermost stored frequency of ``self`` deviates from
        ``other`` at the same frequency, i.e. the shell offset ``self`` carries on top of the momentum-local donor
        (see :meth:`concatenate_self_energies`). Since it is read from the last positive frequency, it is exact for
        any self-energy whose outermost frequency lies in the donor-padded shell, including linear mixtures of such
        self-energies, and it vanishes for a self-energy padded without an offset.

        :param other: The self-energy supplying the shell frequencies; must have at least as many frequencies as
            ``self``.
        :return: The offset of shape ``[q, o1, o2]`` in the compressed momentum layout.
        :raises ValueError: If ``other`` has fewer frequencies than ``self``.
        """
        if self.niv > other.niv:
            raise ValueError("Can not concatenate with a self-energy that has less frequencies.")
        nb = self.n_bands
        last = self.mat.reshape(-1, nb, nb, self.mat.shape[-1])[..., -1]
        donor = other.mat.reshape(-1, nb, nb, other.mat.shape[-1])[..., other.niv + self.niv - 1]
        return last - donor

    def fit_polynomial(self, n_fit: int = 4, degree: int = 3, niv_core: int = 0) -> "SelfEnergy":
        """
        Replaces the self-energy by a per-(momentum, orbital) polynomial fit of the positive-frequency data,
        evaluated on the full positive frequency grid, then mirrored to the full range. A no-op (returns a copy) if
        ``n_fit == 0``.

        :param n_fit: Number of positive frequencies used for the fit; if 0 the object is returned unchanged, and if
            larger than ``self.niv`` (or negative) it falls back to ``niv_core + 200``.
        :param degree: Degree of the fitted polynomial.
        :param niv_core: Core frequency count used for the fallback ``n_fit`` when ``n_fit`` is out of range.
        :return: A new :class:`SelfEnergy` holding the polynomial fit, in the full fermionic frequency range.
        """
        if n_fit == 0:
            return self.copy()

        if n_fit > self.niv or n_fit < 0:
            n_fit = niv_core + 200

        # Share ``self.mat`` into the metadata clone instead of deep-copying: ``compress_q_dimension`` is a view,
        # ``to_half_niv_range`` copies (breaking the share), and poly_mat/fit_mat are independent, so self.mat is safe.
        copy = self._clone_without_mat()
        copy.mat = self.mat
        copy = copy.compress_q_dimension().to_half_niv_range()
        vn_fit = MFHelper.vn(n_fit, return_only_positive=True)
        vn_full = MFHelper.vn(2 * copy.niv, return_only_positive=True)
        poly_mat = np.zeros_like(copy.mat)
        fit_mat = copy.cut_niv(n_fit).mat

        for k in range(copy.nq_tot):
            for o1 in range(copy.n_bands):
                for o2 in range(copy.n_bands):
                    poly = np.polyfit(vn_fit, fit_mat[k, o1, o2, ...], degree)
                    poly_mat[k, o1, o2, :] = np.polyval(poly, vn_full)

        return SelfEnergy(
            poly_mat, copy.nq, copy.full_niv_range, copy.has_compressed_q_dimension, False, beta=copy._beta
        ).to_full_niv_range()

    def interpolate(
        self, beta_target: float, niv_target: int, niv_linear: int = 4, dist: MpiDistributor | None = None
    ) -> "SelfEnergy | None":
        r"""
        Re-grids the self-energy from its own inverse temperature :math:`\beta` (``self._beta``) to ``beta_target``.
        Only the last (frequency) axis is interpolated.

        The innermost niv_linear source frequencies are interpolated linearly
        (no curvature assumption where the grid is sparsest); everything above is
        interpolated with shape-preserving (PCHIP) splines. Re/Im are handled
        separately on the full signed grid. All target frequencies are returned.

        Below the innermost source frequency the target values are extrapolated with PCHIP from the same-sign branch
        alone; interpolating across :math:`\nu = 0` would pull the odd imaginary part toward zero, although
        :math:`\mathrm{Im}\,\Sigma(i0^+) = -\Gamma(0)` is finite. Nothing is clipped, so a sign change of the
        imaginary part below the innermost frequency is followed.

        :param beta_target: Inverse temperature :math:`\beta` of the target grid.
        :param niv_target: Number of positive fermionic frequencies of the target grid.
        :param niv_linear: Number of innermost positive source frequencies interpolated linearly (PCHIP above).
        :param dist: Distributor of the momenta over the ranks, for an object that holds this rank's share of them on
            a compressed momentum axis: rank 0 gathers the re-gridded shares (collective). None for an object that
            holds every momentum.
        :return: A new :class:`SelfEnergy` on the target frequency grid (half niv range flag set to full on output);
            with ``dist`` the one of all momenta on rank 0 and ``None`` on the other ranks.
        """
        vn_in = MFHelper.vn(self.niv, float(self._beta))
        vn_out = MFHelper.vn(niv_target, float(beta_target))

        pchip_re = PchipInterpolator(vn_in, self.mat.real, axis=-1, extrapolate=True)
        pchip_im = PchipInterpolator(vn_in, self.mat.imag, axis=-1, extrapolate=True)
        lin_re = interp1d(
            vn_in,
            self.mat.real,
            kind="linear",
            axis=-1,
            bounds_error=False,
            fill_value="extrapolate",
            assume_sorted=True,
        )
        lin_im = interp1d(
            vn_in,
            self.mat.imag,
            kind="linear",
            axis=-1,
            bounds_error=False,
            fill_value="extrapolate",
            assume_sorted=True,
        )

        # linear for |nu| at or below the niv_linear-th positive source frequency, PCHIP above
        nu_cut = np.abs(vn_in[self.niv : self.niv + niv_linear]).max()
        use_lin = np.abs(vn_out) <= nu_cut

        re = np.where(use_lin, lin_re(vn_out), pchip_re(vn_out))
        im = np.where(use_lin, lin_im(vn_out), pchip_im(vn_out))
        sigma_out = re + 1j * im

        # below the innermost source frequency: same-sign branch extrapolation instead of the chord across nu = 0
        for mask, branch in (
            ((vn_out > 0) & (vn_out < vn_in[self.niv]), slice(self.niv, None)),
            ((vn_out < 0) & (vn_out > vn_in[self.niv - 1]), slice(None, self.niv)),
        ):
            re_b = PchipInterpolator(vn_in[branch], self.mat[..., branch].real, axis=-1, extrapolate=True)(vn_out[mask])
            im_b = PchipInterpolator(vn_in[branch], self.mat[..., branch].imag, axis=-1, extrapolate=True)(vn_out[mask])
            sigma_out[..., mask] = re_b + 1j * im_b

        if dist is not None:
            # gathered in the storage precision, which the result is cast to anyway
            sigma_out = dist.gather(sigma_out.astype(self.mat.dtype, copy=False))
            if sigma_out is None:
                return None
        return SelfEnergy(sigma_out, self.nq, False, self.has_compressed_q_dimension, True, beta=beta_target)

    def pole_fit_mask(self) -> np.ndarray:
        r"""
        Flags the momenta whose diagonal self-energy is non-causal at the innermost positive frequency,
        :math:`\mathrm{Im}\,\Sigma_{11}(i\nu_0) > 0`. There the pole extrapolation below :math:`\nu_0` beats the
        plain one. Pole-like shapes, with the scattering still growing toward :math:`\nu \to 0`, are not flagged; at
        the noise level of the self-energy their pole fits are not stable. Off-diagonal elements have no sign
        constraint and are ignored.

        :return: Boolean array over the flattened (row-major) momentum axis.
        """
        im = np.diagonal(self.mat[..., self.niv].imag, axis1=-2, axis2=-1)  # [..., o]
        return np.any(im > 0, axis=-1).reshape(-1)

    def pole_extrapolate(
        self, beta_target: float, niv_target: int, k_indices: np.ndarray, reference: "SelfEnergy"
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Extrapolates the self-energy below the innermost source frequency with a minimal pole representation
        (MiniPole). Every orbital pair of every given momentum is fitted on its own, on the positive branch, with the
        static part :math:`\Sigma_\infty` of that momentum (fitted over the same high-frequency window as
        :meth:`fit_smom`) removed and restored, so a momentum-dependent static part leaves no constant behind that a
        pole sum could not represent; the negative target frequencies follow from
        :math:`\Sigma_{12}(-i\nu) = [\Sigma_{21}(i\nu)]^*`. Three things reject a momentum, in which case the caller
        keeps ``reference``: the fit fails, it places a pole in the upper half plane where the target frequencies lie
        (such a fit is an artifact there), or its value departs from ``reference`` by more than the source step
        :math:`|\Sigma_{12}(i\nu_0) - \Sigma_{12}(i\nu_1)|` (a fit reproducing the grid points through canceling
        poles). Positive :math:`\mathrm{Im}\,\Sigma` in the data is no reason for rejection; poles in the lower half
        plane with negative weights represent it. MiniPole is imported only when there is a momentum to fit.

        :param beta_target: Inverse temperature :math:`\beta` of the target grid.
        :param niv_target: Number of positive fermionic frequencies of the target grid.
        :param k_indices: Flattened (row-major) momentum indices to fit.
        :param reference: The plainly re-gridded :class:`SelfEnergy` on the target grid (same momenta as ``self``);
            its values below the innermost source frequency are the fallback.
        :return: The tuple ``(values, accepted)``: ``values`` of shape ``[k, o1, o2, v]`` on the target frequencies
            below the innermost source frequency (ascending), ``accepted`` of shape ``[k]`` marking the momenta whose
            fits passed for every orbital pair.
        """
        vn_pos = MFHelper.vn(self.niv, float(self._beta), return_only_positive=True)
        vn_out = MFHelper.vn(niv_target, float(beta_target))
        z_pos = 1j * vn_out[(vn_out > 0) & (vn_out < vn_pos[0])]
        n_pos = z_pos.size
        if len(k_indices) == 0:  # a rank without fits: the empty result, without the MiniPole import
            return np.zeros((0, self.n_bands, self.n_bands, 2 * n_pos), dtype=np.complex128), np.ones(0, dtype=bool)
        # deferred: mini_pole loads matplotlib and scipy.signal through kneed
        from mini_pole import MiniPole

        mat = self.mat.reshape(-1, self.n_bands, self.n_bands, 2 * self.niv)[k_indices].astype(np.complex128)
        # the static part per momentum: the k-averaged moment would leave the k-dependent remainder in the fit input
        n_fit = self._n_freq_fit(self.niv)
        sinf = mat[..., 2 * self.niv - n_fit :].real.mean(axis=-1)
        values = np.zeros((len(k_indices), self.n_bands, self.n_bands, 2 * n_pos), dtype=np.complex128)
        accepted = np.ones(len(k_indices), dtype=bool)
        for k, o1, o2 in it.product(range(len(k_indices)), range(self.n_bands), range(self.n_bands)):
            try:
                # MiniPole prints its tolerance diagnostics and its quadratures warn of roundoff; the checks below
                # screen the fit instead
                with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter("ignore")
                    fit = MiniPole(mat[k, o1, o2, self.niv :] - sinf[k, o1, o2], vn_pos, n0=0, err=1e-6, err_type="rel")
            except Exception:
                accepted[k] = False
                continue
            if fit.pole_location.imag.max() > 0:
                accepted[k] = False
                continue
            weights = fit.pole_weight.reshape(fit.pole_location.size, -1)
            values[k, o1, o2, n_pos:] = MiniPole.cal_G_vector(z_pos, weights, fit.pole_location)[:, 0] + sinf[k, o1, o2]
        values[..., :n_pos] = np.conj(np.swapaxes(values[..., n_pos:], -3, -2))[..., ::-1]
        step = np.abs(mat[..., self.niv] - mat[..., self.niv + 1])[..., None]
        plain = reference.mat.reshape(-1, self.n_bands, self.n_bands, 2 * niv_target)[k_indices]
        plain = plain[..., niv_target - n_pos : niv_target + n_pos]
        accepted &= np.all(np.abs(values - plain) <= step, axis=(-3, -2, -1))
        return values, accepted

    def replace_innermost(self, k_indices: np.ndarray, values: np.ndarray) -> "SelfEnergy":
        r"""
        Overwrites the innermost frequencies of the given momenta, symmetric around :math:`\nu = 0`, with ``values``.

        :param k_indices: Flattened (row-major) momentum indices to overwrite.
        :param values: Replacement values of shape ``[k, o1, o2, v]``; ``v`` innermost frequencies are overwritten.
        :return: ``self`` with the values written in place.
        """
        n_inner = values.shape[-1]
        flat = self.mat.reshape(-1, self.n_bands, self.n_bands, 2 * self.niv)
        flat[k_indices, :, :, self.niv - n_inner // 2 : self.niv + n_inner // 2] = values
        return self

    def _estimate_niv_core(self, err: float = 1e-5):
        """
        Estimates the core frequency box as the smallest frequency beyond which the k-averaged self-energy (real and
        imaginary parts, over all orbital pairs) lies within ``err`` of its analytic asymptotic tail. The tail has no
        momentum dependence and is built for one momentum. The result is clamped from below by ``self._niv_core_min``.

        :param err: Absolute tolerance for the deviation between the self-energy and its asymptotic tail.
        :return: The estimated number of positive core frequencies.
        """
        asympt = self._get_asympt(niv=self.niv, n_min=0, nq=(1, 1, 1))

        max_ind_real = 0
        max_ind_imag = 0

        for i, j in it.product(range(self.n_bands), repeat=2):
            k_mean = np.mean(self.mat[..., i, j, :].reshape(-1, 2 * self.niv), axis=0)
            asympt_mean = np.mean(asympt.mat[..., i, j, :].reshape(-1, 2 * self.niv), axis=0)
            ind_real = np.argmax(np.abs(k_mean.real - asympt_mean.real) < err)
            ind_imag = np.argmax(np.abs(k_mean.imag - asympt_mean.imag) < err)

            max_ind_real = max(max_ind_real, ind_real)
            max_ind_imag = max(max_ind_imag, ind_imag)

        niv_core = max(max_ind_real, max_ind_imag)
        if niv_core < self._niv_core_min:
            return self._niv_core_min
        return niv_core

    def _get_asympt(self, niv: int, n_min: int = None, nq: tuple[int, int, int] | None = None) -> "SelfEnergy":
        r"""
        Builds the analytic high-frequency tail :math:`\Sigma_\infty - \Sigma_1/(\imath\nu)` from the fitted moments
        over the requested frequency range. Intended to be padded onto the self-energy as a shell, not used on its own.

        :param niv: Number of positive fermionic frequencies in the returned tail.
        :param n_min: Frequency-index offset (shift) of the first returned frequency; defaults to ``self.niv``.
        :param nq: Momentum grid the tail is repeated on; defaults to the grid of this object.
        :return: A :class:`SelfEnergy` containing only the asymptotic tail.
        """
        if n_min is None:
            n_min = self.niv
        nq = self.nq if nq is None else nq
        iv_asympt = 1j * MFHelper.vn(niv, self._beta, shift=n_min)[None, None, ...]
        asympt = (self._smom0[..., None] - 1.0 / iv_asympt * self._smom1[..., None])[None, None, None, ...] * np.ones(
            nq
        )[..., None, None, None]
        return SelfEnergy(asympt, nq, beta=self._beta)

    @staticmethod
    def load(
        filename: str,
        nk: tuple[int, int, int] = (1, 1, 1),
        full_niv_range: bool = True,
        has_compressed_q_dimension: bool = False,
        beta: float = None,
    ) -> "SelfEnergy":
        r"""
        Loads a :class:`SelfEnergy` from a ``.npy`` file. The default momentum layout is the decompressed one the
        two-point objects are written in; a purely local self-energy is stored as ``[o1, o2, v]`` and needs no grid.

        :param filename: Path to the ``.npy`` file (loaded with ``allow_pickle=False``).
        :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
        :param full_niv_range: Whether the object spans the full (signed) fermionic range or only :math:`\nu \geq 0`.
        :param has_compressed_q_dimension: Whether the momentum is stored as a single compressed axis ``[k, ...]``
            (True) or as three separate axes ``[kx, ky, kz, ...]`` (False).
        :param beta: Inverse temperature :math:`\beta` used for the Matsubara frequencies in the moment fit.
        :return: The loaded :class:`SelfEnergy`.
        """
        return SelfEnergy(
            np.load(filename, allow_pickle=False), nk, full_niv_range, has_compressed_q_dimension, beta=beta
        )
