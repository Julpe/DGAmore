# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems
"""
Base class for all local (momentum-independent) n-point quantities. :class:`LocalNPoint` adds the orbital and
frequency-axis bookkeeping (number of orbital/bosonic/fermionic axes, full vs. half frequency ranges) and the
shared frequency transformations (cut, diagonal extension, full/half range conversion, orbital symmetrization)
on top of :class:`IHaveMat`.
"""

import os

import numpy as np

from dgamore.n_point_base import IHaveMat


def flush_and_drop(path: str) -> None:
    """
    Forces a freshly written file to disk and drops its pages from the page cache. Without this a large dump lingers
    as dirty, not yet evictable memory until the kernel's writeback catches up (Linux keeps dirty pages up to
    ``vm.dirty_ratio``), memory that the budget of the following steps cannot see. ``posix_fadvise`` exists on
    Linux only; other platforms just sync.

    :param path: Path of the file just written.
    :return: None.
    """
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


# bytes of one block in which a non-contiguous array is written
SAVE_BLOCK_BYTES = 1 << 24


def save_strided(path: str, mat: np.ndarray) -> None:
    """
    Writes an array that is neither C- nor F-contiguous as the ``.npy`` file ``np.save`` gives for it, in contiguous
    blocks of :data:`SAVE_BLOCK_BYTES` (``np.save`` writes such an array to a file element by element).

    :param path: Path of the file.
    :param mat: The array.
    :return: None.
    """
    blocks = np.nditer(
        mat,
        flags=["external_loop", "buffered", "zerosize_ok"],
        buffersize=max(SAVE_BLOCK_BYTES // mat.itemsize, 1),
        order="C",
    )
    with open(path, "wb") as file:
        np.lib.format.write_array_header_1_0(file, np.lib.format.header_data_from_array_1_0(mat))
        for block in blocks:
            file.write(block)


class LocalNPoint(IHaveMat):
    """
    Base class for all (Local)NPoint objects, such as the (Full/Irreducible) Vertex functions, Susceptibilities,
    Fermi-Bose Vertices, Green's Function, Self-Energy and the like. Removes redundancy of a lot of methods to make
    the implementation more efficient.
    """

    def __init__(
        self,
        mat: np.ndarray,
        num_orbital_dimensions: int,
        num_wn_dimensions: int,
        num_vn_dimensions: int,
        full_niw_range: bool = True,
        full_niv_range: bool = True,
    ):
        r"""
        Stores the array together with its orbital- and frequency-axis bookkeeping.

        :param mat: The underlying numpy array laid out as ``[orbitals..., (w), (v), (v')]``.
        :param num_orbital_dimensions: Number of orbital axes; 2 (two-point) or 4 (three-/four-leg vertex).
        :param num_wn_dimensions: Number of bosonic frequency axes (0 or 1).
        :param num_vn_dimensions: Number of fermionic frequency axes (0, 1 or 2).
        :param full_niw_range: Whether the object spans the full (signed) bosonic range or only :math:`\omega \geq 0`.
        :param full_niv_range: Whether the object spans the full (signed) fermionic range or only :math:`\nu \geq 0`.
        """
        IHaveMat.__init__(self, mat)

        assert num_orbital_dimensions in (2, 4), "2 or 4 orbital dimensions are supported."
        self._num_orbital_dimensions = num_orbital_dimensions

        assert num_vn_dimensions in (0, 1, 2), "0 - 2 fermionic frequency dimensions are supported."
        self._num_vn_dimensions = num_vn_dimensions

        assert num_wn_dimensions in (0, 1), "0 or 1 bosonic frequency dimensions are supported."
        self._num_wn_dimensions = num_wn_dimensions

        self._full_niv_range = full_niv_range
        self._full_niw_range = full_niw_range

    @property
    def n_bands(self) -> int:
        """
        Returns the number of bands. Since these objects are momentum-independent, the orbital dimension is always
        in the first dimension.

        :return: The number of bands (orbitals).
        """
        return self.original_shape[0]

    @property
    def num_orbital_dimensions(self) -> int:
        """
        Returns the number of orbital dimensions; two (for a two-point object) or four
        (for a three-leg or four-leg vertex) are allowed.

        :return: The number of orbital axes (2 or 4).
        """
        return self._num_orbital_dimensions

    @property
    def num_wn_dimensions(self) -> int:
        """
        Returns the number of bosonic frequency dimensions; none or one are allowed.

        :return: The number of bosonic frequency axes (0 or 1).
        """
        return self._num_wn_dimensions

    @property
    def num_vn_dimensions(self) -> int:
        """
        Returns the number of fermionic frequency dimensions; none, one or two are allowed.

        :return: The number of fermionic frequency axes (0, 1 or 2).
        """
        return self._num_vn_dimensions

    @property
    def niw(self) -> int:
        """
        Returns the number of bosonic frequencies in the object.

        :return: The half-width of the bosonic frequency box (0 if there is no bosonic axis), also in the half range.
        """
        if self.num_wn_dimensions == 0:
            return 0
        axis = -(self.num_wn_dimensions + self.num_vn_dimensions)
        return self.original_shape[axis] // 2 if self.full_niw_range else self.original_shape[axis] - 1

    @property
    def niv(self) -> int:
        """
        Returns the number of fermionic frequencies in the object.

        :return: The half-width of the fermionic frequency box (0 if there is no fermionic axis).
        """
        if self.num_vn_dimensions == 0:
            return 0
        return self.original_shape[-1] // 2

    @property
    def niv_first(self) -> int:
        r"""
        Returns the number of fermionic frequencies of the first fermionic axis :math:`\nu`.

        Objects with two fermionic axes are usually stored on a symmetric :math:`\nu \times \nu'` box, where this
        equals :attr:`niv_second`. The two axes may however carry different widths, and every operation addressing
        them individually has to read each width separately.

        :return: The half-width of the first fermionic axis (0 if there is none, the only one if there is one).
        """
        if self.num_vn_dimensions == 0:
            return 0
        if self.num_vn_dimensions == 1:
            return self.niv
        return self.original_shape[-2] // 2

    @property
    def niv_second(self) -> int:
        r"""
        Returns the number of fermionic frequencies of the second fermionic axis :math:`\nu'`, the counterpart of
        :attr:`niv_first` (see there for the asymmetric case). Objects with a single fermionic axis report that
        axis, so this coincides with :attr:`niv`.

        :return: The half-width of the second fermionic axis (0 if there is none, the only one if there is one).
        """
        return self.niv

    @property
    def full_niw_range(self) -> bool:
        r"""
        Specifies whether the object is stored in the full bosonic frequency range or
        only a subset of it (only :math:`\omega \geq 0`). All vertices fulfill a certain symmetry against the sign change
        of :math:`\omega\to-\omega`, which can be taken advantage of. By exploiting this symmetry it allows us to almost
        half their memory usage.

        :return: True if the bosonic axis spans the full (signed) range.
        """
        return self._full_niw_range

    @property
    def full_niv_range(self) -> bool:
        r"""
        Specifies whether the object is stored in the full fermionic frequency range or
        only a subset of it (only :math:`\nu\geq0`). Same reasoning as for `full_niw_range`.

        :return: True if the fermionic axes span the full (signed) range.
        """
        return self._full_niv_range

    def vn_slice(self, niv_axis: int, niv_cut: int) -> slice:
        """
        Returns the slice keeping ``niv_cut`` fermionic frequencies of an axis that holds ``niv_axis`` of them.

        :param niv_axis: Number of fermionic frequencies (per sign) stored on the axis.
        :param niv_cut: Number of fermionic frequencies (per sign) to keep.
        :return: The slice to apply to that axis; a full slice only if the cutoff exceeds the axis.
        """
        if niv_cut > niv_axis:  # strict: on a half fermionic range an equal cutoff still truncates
            return slice(None)
        return slice(niv_axis - niv_cut, niv_axis + niv_cut) if self.full_niv_range else slice(0, niv_cut)

    def cut_niw(self, niw_cut: int, copy: bool = True):
        """
        Allows to place a cutoff on the number of bosonic frequencies of the object. Returns a copy if ``copy`` is
        True, otherwise modifies and returns ``self`` in place. If the requested cutoff is not smaller than the
        available range this is a no-op and returns ``self`` (not a copy) regardless of ``copy`` -- do not mutate the
        result expecting the original to be unaffected.

        :param niw_cut: Number of bosonic frequencies to keep (per sign).
        :param copy: If True, operate on and return a deep copy; if False, mutate and return ``self`` in place.
        :return: The cut object (a copy, ``self``, or ``self`` unchanged for the no-op case).
        :raises ValueError: If the object has no bosonic frequency dimension.
        """
        if self.num_wn_dimensions == 0:
            raise ValueError("Cannot cut bosonic frequencies if there are none.")

        if niw_cut > self.niw:
            return self

        if copy:
            obj = self._clone_without_mat()
            obj.mat = self.mat  # shared; the slice is copied below, so self.mat is left untouched
        else:
            obj = self

        niw_slice = slice(obj.niw - niw_cut, obj.niw + niw_cut + 1) if obj.full_niw_range else slice(0, niw_cut + 1)

        # ``.copy()`` so the trimmed parent array is actually released; a bare slice would keep it alive via the view.
        if obj.num_vn_dimensions == 2:
            obj.mat = obj.mat[..., niw_slice, :, :].copy()
        elif obj.num_vn_dimensions == 1:
            obj.mat = obj.mat[..., niw_slice, :].copy()
        else:  # obj.num_vn_dimensions == 0
            obj.mat = obj.mat[..., niw_slice].copy()

        obj.update_original_shape()
        return obj

    def cut_niv(self, niv_cut: int, copy: bool = True):
        """
        Allows to place a cutoff on the number of fermionic frequencies of the object. Returns a copy if ``copy`` is
        True, otherwise modifies and returns ``self`` in place. If the requested cutoff is not smaller than the
        available range this is a no-op and returns ``self`` (not a copy) regardless of ``copy`` -- do not mutate the
        result expecting the original to be unaffected.

        :param niv_cut: Number of fermionic frequencies to keep (per sign).
        :param copy: If True, operate on and return a deep copy; if False, mutate and return ``self`` in place.
        :return: The cut object (a copy, ``self``, or ``self`` unchanged for the no-op case).
        :raises ValueError: If the object has no fermionic frequency dimension.
        """
        window = self._vn_window(niv_cut)
        if niv_cut > self.niv_first and niv_cut > self.niv_second:
            return self

        if copy:
            obj = self._clone_without_mat()
            obj.mat = self.mat  # shared; the slice is copied below, so self.mat is left untouched
        else:
            obj = self

        # ``.copy()`` so the trimmed parent array is actually released; a bare slice would keep it alive via the view.
        obj.mat = obj.mat[window].copy()
        obj.update_original_shape()
        return obj

    def _vn_window(self, niv_cut: int) -> tuple:
        """
        Returns the index that keeps ``niv_cut`` fermionic frequencies on every fermionic axis of ``mat``, each axis
        sliced against its own width (see :meth:`vn_slice`), so a box with two fermionic axes of different widths is
        cut correctly.

        :param niv_cut: Number of fermionic frequencies to keep (per sign).
        :return: The index tuple to apply to ``mat``.
        :raises ValueError: If the object has no fermionic frequency dimension.
        """
        if self.num_vn_dimensions == 0:
            raise ValueError("Cannot cut fermionic frequencies if there are none.")
        if self.num_vn_dimensions == 2:
            return ..., self.vn_slice(self.niv_first, niv_cut), self.vn_slice(self.niv_second, niv_cut)
        return ..., self.vn_slice(self.niv_second, niv_cut)

    def cut_niw_and_niv(self, niw_cut: int, niv_cut: int, copy: bool = True):
        """
        Allows to place a cutoff on the number of bosonic and fermionic frequencies of the object. Returns a copy if
        ``copy`` is True, otherwise modifies and returns ``self`` in place. Fuses the bosonic and fermionic cut into a
        single slice (one allocation) instead of chaining :meth:`cut_niw` and :meth:`cut_niv` (which copies twice). As
        with those methods, a cutoff not smaller than the available range is a no-op for that axis, and if neither axis
        is cut ``self`` is returned unchanged (not a copy) regardless of ``copy``.

        :param niw_cut: Number of bosonic frequencies to keep (per sign).
        :param niv_cut: Number of fermionic frequencies to keep (per sign).
        :param copy: If True, operate on and return a deep copy; if False, mutate and return ``self`` in place.
        :return: The cut object; see :meth:`cut_niw` and :meth:`cut_niv`.
        :raises ValueError: If the object has no bosonic or no fermionic frequency dimension.
        """
        if self.num_wn_dimensions == 0:
            raise ValueError("Cannot cut bosonic frequencies if there are none.")
        if self.num_vn_dimensions == 0:
            raise ValueError("Cannot cut fermionic frequencies if there are none.")

        cut_w = niw_cut <= self.niw
        cut_v = niv_cut <= self.niv_first or niv_cut <= self.niv_second
        if not cut_w and not cut_v:
            return self

        if copy:
            obj = self._clone_without_mat()
            obj.mat = self.mat  # shared; the slice is copied below, so self.mat is left untouched
        else:
            obj = self

        idx = [slice(None)] * obj.mat.ndim
        if cut_w:
            idx[-(obj.num_vn_dimensions + 1)] = (
                slice(obj.niw - niw_cut, obj.niw + niw_cut + 1) if obj.full_niw_range else slice(0, niw_cut + 1)
            )
        if cut_v:
            idx[-1] = obj.vn_slice(obj.niv_second, niv_cut)
            if obj.num_vn_dimensions == 2:
                idx[-2] = obj.vn_slice(obj.niv_first, niv_cut)

        # single ``.copy()`` so the trimmed parent array is released (a bare slice would keep it alive via the view).
        obj.mat = obj.mat[tuple(idx)].copy()
        obj.update_original_shape()
        return obj

    def extend_vn_to_diagonal(self):
        """
        Extends an object [...,w,v] to [...,w,v,v] by making a diagonal from the last dimension if the number of fermionic
        frequency dimensions is one. Returns the original object.

        :return: ``self`` with two fermionic frequency axes (a no-op if it already has two).
        :raises ValueError: If the object has no fermionic frequency dimension.
        """
        if self.num_vn_dimensions == 0:
            raise ValueError("No fermionic frequency dimensions available for extension.")
        if self.num_vn_dimensions == 2:
            return self
        # build the [...,v,v] diagonal embedding directly: a zero-fill plus a diagonal write is cheaper than the
        # einsum-with-eye (which multiplies the whole [...,v,v] output by the identity) at identical peak memory.
        n = self.current_shape[-1]
        extended = np.zeros(self.mat.shape + (n,), dtype=self.mat.dtype)
        diag = np.arange(n)
        extended[..., diag, diag] = self.mat
        self.mat = extended
        self._num_vn_dimensions = 2
        self.update_original_shape()
        return self

    def take_vn_diagonal(self):
        """
        Compresses an object [...w,v,v] to [...,w,v] by taking the diagonal of the last two dimensions and returns the
        original object.

        :return: ``self`` with one fermionic frequency axis (a no-op if it already has one).
        :raises ValueError: If the object has no fermionic frequency dimension.
        """
        if self.num_vn_dimensions == 0:
            raise ValueError("No fermionic frequency dimensions available for compression.")
        if self.num_vn_dimensions == 1:
            return self
        # ``.copy()`` since ``diagonal`` returns a read-only view that also keeps the larger [...,v,v] parent alive.
        self.mat = self.mat.diagonal(axis1=-2, axis2=-1).copy()
        self._num_vn_dimensions = 1
        self.update_original_shape()
        return self

    def repeat_over_vn(self, niv: int, num_vn_dimensions: int):
        """
        Returns a copy of an object without fermionic frequency axes that holds it constant on ``num_vn_dimensions``
        appended full-range fermionic axes of ``2 niv`` frequencies each, i.e. [...,w] -> [...,w,v] or [...,w,v,v'].

        :param niv: Number of positive fermionic frequencies.
        :param num_vn_dimensions: Number of fermionic frequency axes (1 or 2).
        :return: The repeated copy (full niv range).
        :raises ValueError: If the object already has a fermionic frequency dimension.
        """
        if self.num_vn_dimensions != 0:
            raise ValueError("The object already has fermionic frequency dimensions.")
        copy = self._clone_without_mat()
        shape = self.mat.shape + (2 * niv,) * num_vn_dimensions
        copy.mat = np.broadcast_to(self.mat.reshape(self.mat.shape + (1,) * num_vn_dimensions), shape).copy()
        copy._num_vn_dimensions = num_vn_dimensions
        copy._full_niv_range = True
        copy.update_original_shape()
        return copy

    def to_full_niw_range(self):
        r"""
        Converts the object to the full bosonic frequency range and returns the original object. The
        :math:`\omega < 0` half is built from the stored :math:`\omega \geq 0` half via
        :math:`F^{(-\omega)(-\nu)(-\nu')}_{1234} = (F^{\omega\nu\nu'}_{1234})^{*}`, which holds under time reversal,
        i.e. for a Hamiltonian with real matrix elements. Complex conjugation alone also reverses the orbital indices
        and exchanges the fermionic frequencies,
        :math:`F^{\omega\nu\nu'}_{1234} = (F^{(-\omega)(-\nu')(-\nu)}_{4321})^{*}` (Eq. (2.39) of Georg Rohringer's PhD
        thesis).

        Time reversal also flips the momentum,
        :math:`F^{(\mathbf{q},-\omega)(-\nu)(-\nu')}_{1234} = (F^{(-\mathbf{q},\omega)\nu\nu'}_{1234})^{*}`, but a
        momentum-dependent object gets its :math:`\omega < 0` half at the same momentum. Per momentum this is exact only
        for :math:`H(\mathbf{k}) = H(-\mathbf{k})` (always true for one band); a plain sum over the full Brillouin zone,
        :math:`\sum_{\mathbf{q}} F(\mathbf{q})`, is exact in every case, but a sum with a further momentum-dependent
        factor, such as :math:`\sum_{\mathbf{q}} K(\mathbf{q}) G(\mathbf{k}-\mathbf{q})`, is not. A susceptibility or
        vertex is completed exactly at the same momentum by
        :meth:`~dgamore.local_four_point.LocalFourPoint.to_full_niw_range_by_conjugation`; for any other object on the
        full Brillouin zone, ``flip_momentum_axis().to_negative_niw_range()`` gives the exact :math:`\omega \leq 0`
        block.

        :return: ``self`` over the full (signed) bosonic range (a no-op if there is no bosonic axis or it is already full).
        """
        if self.num_wn_dimensions == 0 or self.full_niw_range:
            return self

        niw_axis = -(self.num_wn_dimensions + self.num_vn_dimensions)
        freq_axes = tuple(range(-(self.num_wn_dimensions + self.num_vn_dimensions), 0))
        n = self.mat.shape[niw_axis]

        out_shape = list(self.mat.shape)
        out_shape[niw_axis] = n * 2 - 1  # w=0 appears once, not twice

        full_mat = np.empty(out_shape, dtype=self.mat.dtype)

        neg_slice = [slice(None)] * self.mat.ndim
        neg_slice[niw_axis] = slice(None, n - 1)

        pos_slice = [slice(None)] * self.mat.ndim
        pos_slice[niw_axis] = slice(n - 1, None)

        src_slice = [slice(None)] * self.mat.ndim
        src_slice[niw_axis] = slice(1, None)

        np.copyto(full_mat[tuple(pos_slice)], self.mat)
        np.copyto(full_mat[tuple(neg_slice)], np.flip(self.mat[tuple(src_slice)], axis=freq_axes))
        np.conj(full_mat[tuple(neg_slice)], out=full_mat[tuple(neg_slice)])

        self.mat = full_mat
        self.update_original_shape()
        self._full_niw_range = True
        return self

    def to_half_niw_range(self):
        r"""
        Converts the object to the half bosonic frequency range by taking
        :math:`F^{\omega\nu\nu'}_{1234}\to F^{\omega\geq0;\nu\nu'}_{1234}`. Returns the original object.

        :return: ``self`` over the half bosonic range (a no-op if there is no bosonic axis or it is already half).
        """
        if self.num_wn_dimensions == 0 or not self.full_niw_range:
            return self

        axis = -(self.num_wn_dimensions + self.num_vn_dimensions)
        n = self.current_shape[axis]
        slicer = [slice(None)] * self.mat.ndim
        slicer[axis] = slice(n // 2, n)
        # ``.copy()`` so the discarded negative-w half is released (a bare slice would keep the parent alive via the
        # view); a basic slice is faster than ``np.take`` with an index array at identical memory.
        self.mat = self.mat[tuple(slicer)].copy()
        self.update_original_shape()
        self._full_niw_range = False
        return self

    def _half_niw_view(self):
        r"""
        Returns ``self`` if it holds only :math:`\omega \geq 0` or has no bosonic axis, else a new object whose array
        is a view of the :math:`\omega \geq 0` half of this object's array: nothing is copied and ``self`` is unchanged.

        :return: ``self`` or a half (positive) bosonic range view of it.
        """
        if self.num_wn_dimensions == 0 or not self.full_niw_range:
            return self
        axis = -(self.num_wn_dimensions + self.num_vn_dimensions)
        slicer = [slice(None)] * self.mat.ndim
        slicer[axis] = slice(self.current_shape[axis] // 2, None)
        view = self._clone_without_mat()
        view.mat = self.mat[tuple(slicer)]
        view._full_niw_range = False
        view.update_original_shape()
        return view

    def take_wn_slice(self, start: int, stop: int, copy: bool = True):
        r"""
        Returns a **new** object restricted to the bosonic index window ``[start, stop)`` of a half (positive)
        bosonic range object, i.e. to :math:`\omega = \mathrm{start}, \ldots, \mathrm{stop}-1`. Lets a caller walk the
        bosonic axis in bounded chunks instead of holding the whole box.

        **Only allowed for an object already in the half (positive) bosonic frequency range** (``full_niw_range`` must
        be ``False``), since index 0 of a full-range object is not :math:`\omega = 0`; ``self`` is left unchanged.

        :param start: First bosonic index of the window.
        :param stop: One past the last bosonic index of the window.
        :param copy: Whether the new object holds a copy (default, so it does not keep the parent array alive) or a
            view of the parent's array, for a caller that keeps the parent anyway.
        :return: A new object holding that bosonic window (orbital, fermionic and momentum layout unchanged).
        :raises ValueError: If the object has no bosonic frequency dimension, or is not in the half niw range.
        """
        if self.num_wn_dimensions == 0:
            raise ValueError("Cannot slice the bosonic frequency axis without a bosonic frequency dimension.")
        if self.full_niw_range:
            raise ValueError(
                "Slicing the bosonic frequency axis requires the object to be "
                "in the half (positive) bosonic frequency range."
            )

        axis = -(self.num_wn_dimensions + self.num_vn_dimensions)
        slicer = [slice(None)] * self.mat.ndim
        slicer[axis] = slice(start, stop)
        result = self._clone_without_mat()
        result.mat = self.mat[tuple(slicer)].copy() if copy else self.mat[tuple(slicer)]
        result.update_original_shape()
        return result

    @staticmethod
    def join_wn(parts: list):
        r"""
        Returns one half (positive) bosonic range object from ``parts``, objects of consecutive bosonic windows (see
        :meth:`take_wn_slice`), joined along the bosonic axis. ``parts`` is consumed: every part is popped, copied
        into the result and freed in turn, so the parts and the result are never held twice over.

        :param parts: The objects of the windows in bosonic order, alike in every other axis; emptied.
        :return: A new object holding every window of ``parts``.
        """
        first = parts[0]
        axis = first.mat.ndim - (first.num_wn_dimensions + first.num_vn_dimensions)
        shape = list(first.mat.shape)
        shape[axis] = sum(part.mat.shape[axis] for part in parts)
        result = first._clone_without_mat()
        result.mat = np.empty(shape, dtype=first.mat.dtype)
        start = 0
        while parts:
            part = parts.pop(0)
            window = (slice(None),) * axis + (slice(start, start + part.mat.shape[axis]),)
            result.mat[window] = part.mat
            start += part.mat.shape[axis]
            part.free()
        result.update_original_shape()
        return result

    def to_negative_niw_range(self):
        r"""
        Returns a **new** object holding the negative bosonic frequency block :math:`\omega = 0, -1, \ldots, -niw`
        (``niw + 1`` entries, :math:`\omega = 0` included for consistency with :meth:`to_half_niw_range`), derived from
        a half (positive) niw-range object via the time-reversal symmetry
        :math:`F^{-\omega,-\nu,-\nu'}_{1234} = (F^{\omega\nu\nu'}_{1234})^{*}`. The bosonic axis order is kept so that
        index ``i`` corresponds to :math:`\omega = -i` (index 0 is :math:`\omega = 0`); only the fermionic axes are
        flipped and the whole array is conjugated. This is the negative-frequency counterpart of
        :meth:`to_full_niw_range`, and it is its own inverse (applying it twice returns the original object). The
        momentum is kept, so a momentum-dependent object needs the conditions stated in :meth:`to_full_niw_range`;
        applied to ``flip_momentum_axis()`` of a full Brillouin zone object, the block is exact under time reversal.

        **Only allowed for an object already in the half (positive) bosonic frequency range** (``full_niw_range`` must
        be ``False`` and a bosonic frequency dimension must exist); ``self`` is left unchanged. Memory-lean: the
        result is a single freshly allocated array (``np.flip`` is a view, ``np.conj`` allocates only the output) plus
        the (array-less) metadata clone.

        :return: A new object holding the negative bosonic frequency block (``num_vn``/orbital/momentum layout unchanged).
        :raises ValueError: If the object has no bosonic frequency dimension, or is not in the half (positive) niw range.
        """
        if self.num_wn_dimensions == 0:
            raise ValueError("Cannot build the negative bosonic frequency range without a bosonic frequency dimension.")
        if self.full_niw_range:
            raise ValueError(
                "Flipping to negative niw range requires the object to be "
                "in the half (positive) bosonic frequency range."
            )

        result = self._clone_without_mat()
        if self.num_vn_dimensions == 0:
            result.mat = np.conj(self.mat)
        else:
            vn_axes = tuple(range(-self.num_vn_dimensions, 0))
            result.mat = np.conj(np.flip(self.mat, axis=vn_axes))
        result.update_original_shape()
        return result

    def to_half_niv_range(self):
        r"""
        Converts the object to the half fermionic frequency range by taking
        :math:`F^{\omega\nu\nu'}_{1234}\to F^{\omega;\nu\geq0,\nu'\geq0}_{1234}`. Returns the original object.

        :return: ``self`` over the half fermionic range (a no-op if there is no fermionic axis or it is already half).
        """
        if self.num_vn_dimensions == 0 or not self.full_niv_range:
            return self

        # ``.copy()`` so the discarded negative-frequency half is actually released; a bare slice would keep the full
        # parent array alive via the view.
        if self.num_vn_dimensions == 1:
            self.mat = self.mat[..., self.niv :].copy()
        if self.num_vn_dimensions == 2:
            self.mat = self.mat[..., self.niv :, self.niv :].copy()

        self.update_original_shape()
        self._full_niv_range = False
        return self

    def flip_frequency_axis(self, axis: tuple | int, copy: bool = True):
        """
        Flips the matrix along the specified frequency axis and returns a copy if specified.

        :param axis: The frequency axis or axes to flip (negative indices into the trailing frequency axes).
        :param copy: If True, operate on and return a deep copy; if False, mutate and return ``self`` in place.
        :return: The flipped object.
        :raises ValueError: If the object has no frequency axes, or ``axis`` is not a valid frequency axis.
        """
        if self.num_wn_dimensions + self.num_vn_dimensions == 0:
            raise ValueError("Cannot flip the matrix if there are no frequency dimensions.")

        if isinstance(axis, int):
            axis = (axis,)

        axis_possible = tuple(range(-self.num_wn_dimensions - self.num_vn_dimensions, 0))
        if not set(axis).issubset(axis_possible):
            raise ValueError(f"Invalid axis {axis}. Possible axes are {axis_possible}.")

        if copy:
            return self.copy().flip_frequency_axis(axis, copy=False)

        self.mat = np.flip(self.mat, axis=axis)
        return self

    def swap_fermionic_frequency_axes(self, copy: bool = True):
        """
        Swaps two frequency axes of the matrix and returns a copy if specified.

        :param copy: If True, operate on and return a deep copy; if False, mutate and return ``self`` in place.
        :return: The object with its two fermionic frequency axes swapped.
        :raises ValueError: If the object has fewer than two fermionic frequency dimensions.
        """
        if self.num_vn_dimensions < 2:
            raise ValueError("Cannot swap axes if there are less than two fermionic frequency dimensions.")

        if copy:
            return self.copy().swap_fermionic_frequency_axes(copy=False)

        self.mat = np.swapaxes(self.mat, -1, -2)
        return self

    def save(self, output_dir: str = "./", name: str = "please_give_me_a_name", niv_cut: int | None = None) -> None:
        """
        Saves the content of the matrix to a numpy file. Always saves the half (positive) niw range to save storage
        space, written from a view, so the object itself is left unchanged.
        With ``niv_cut`` only that many fermionic frequencies per sign are written, the file then holding what
        :meth:`cut_niv` would give; the window is written from a view, so no cut copy is made. A matrix that is not
        contiguous, such a window among them, is written in blocks (see :func:`save_strided`). The file is forced to
        disk and dropped from the page cache right away (see :func:`flush_and_drop`), so the dumps of a rank never
        accumulate as dirty page cache next to its arrays.

        :param output_dir: Directory to write the ``.npy`` file to.
        :param name: File name (without extension).
        :param niv_cut: Number of fermionic frequencies (per sign) to write, or ``None`` for all.
        :return: None.
        """
        path = os.path.join(output_dir, f"{name}.npy")
        mat = self._half_niw_view().mat
        mat = mat if niv_cut is None else mat[self._vn_window(niv_cut)]
        if mat.flags.c_contiguous or mat.flags.f_contiguous:
            np.save(path, mat, allow_pickle=False)
        else:
            save_strided(path, mat)
        flush_and_drop(path)

    def _symmetrize_orbitals(self, orbitals: list | np.ndarray, orbital_axes: tuple):
        """
        Enforce orbital degeneracy inside given groups along specified orbital_axes.

        Each pattern is averaged independently:
            1) [i,i,i,i]
            2) [i,i,j,j]
            3) [i,j,j,i]
            4) [i,j,i,j]
            5) 3-1 patterns [i,j,j,j], [j,i,j,j], [j,j,i,j] and [j,j,j,i], each position on its own

        :param orbitals: A group (list of 1-based orbital indices) or a list of such groups to make degenerate.
        :param orbital_axes: The axes of ``mat`` that carry the orbital indices (length 2 or 4).
        :return: ``self`` with the requested orbital groups averaged (in place).
        :raises ValueError: If an orbital index is out of range, a pattern length mismatches, or the number of
            orbital axes is neither 2 nor 4.
        """
        nb = self.current_shape[orbital_axes[0]]
        mat_orig = self.mat.copy()

        # Normalize input: single group -> list of lists
        if all(isinstance(x, int) for x in orbitals):
            orbitals = [orbitals]

        for group in orbitals:
            if len(group) <= 1:
                continue

            group = np.array(group)
            if np.any(group < 1) or np.any(group > nb):
                raise ValueError(f"Invalid orbitals {group}. Orbitals should be between 1 and {nb}.")

            group -= 1  # zero-based

            def average_patterns(patterns):
                """
                Averages the object over a set of equivalent orbital-index patterns and writes the average back to
                every member pattern (the in-place symmetrization step).

                :param patterns: List of orbital-index tuples (one entry per orbital axis) to average together.
                :return: None.
                :raises ValueError: If a pattern's length does not match the number of orbital axes.
                """
                if not patterns:
                    return

                indexers = []
                for pattern in patterns:
                    if len(pattern) != len(orbital_axes):
                        raise ValueError(
                            f"Pattern length {len(pattern)} does not match number of orbital axes {len(orbital_axes)}."
                        )
                    idx = [slice(None)] * mat_orig.ndim
                    for ax, val in zip(orbital_axes, pattern):
                        idx[ax] = val
                    indexers.append(tuple(idx))

                avg = sum(mat_orig[idx] for idx in indexers) / len(indexers)

                for idx in indexers:
                    self.mat[idx] = avg

            if len(orbital_axes) == 4:
                # 1) diagonals [i,i,i,i]
                patterns = [[i, i, i, i] for i in group]
                average_patterns(patterns)

                # 2) double-diagonal [i,i,j,j]
                patterns = [[i, i, j, j] for i in group for j in group if i != j]
                average_patterns(patterns)

                # 3) exchange pattern [i,j,j,i]
                patterns = [[i, j, j, i] for i in group for j in group if i != j]
                average_patterns(patterns)

                # 4) alternating pattern [i,j,i,j]
                patterns = [[i, j, i, j] for i in group for j in group if i != j]
                average_patterns(patterns)

                # 5) 3-1 patterns, one set per position of the odd orbital: no symmetry relates [i,j,j,j] and [j,i,j,j]
                for pos in range(4):
                    average_patterns(
                        [[i if ax == pos else j for ax in range(4)] for i in group for j in group if i != j]
                    )

            elif len(orbital_axes) == 2:
                # 1) diagonals [i,i]
                patterns = [[i, i] for i in group]
                average_patterns(patterns)

                # 2) exchange pattern [i,j]
                patterns = [[i, j] for i in group for j in group if i != j]
                average_patterns(patterns)
            else:
                raise ValueError("Invalid number of orbital axes. Only 2 or 4 are supported.")

        return self

    def _is_orbitally_symmetrized(self, orbitals: list | np.ndarray, orbital_axes: tuple) -> bool:
        """
        Check whether the tensor is orbitally symmetrized within given groups along specified orbital_axes.

        Verifies degeneracy of:

            1) [i,i,i,i]
            2) [i,i,j,j]
            3) [i,j,j,i]
            4) [i,j,i,j]
            5) 3-1 patterns [i,j,j,j], [j,i,j,j], [j,j,i,j] and [j,j,j,i], each position on its own

        :param orbitals: A group (list of 1-based orbital indices) or a list of such groups to check.
        :param orbital_axes: The axes of ``mat`` that carry the orbital indices (length 2 or 4).
        :return: True if all required orbital patterns are already degenerate.
        :raises ValueError: If an orbital index is out of range, a pattern length mismatches, or the number of
            orbital axes is neither 2 nor 4.
        """
        nb = self.current_shape[orbital_axes[0]]

        if all(isinstance(x, int) for x in orbitals):
            orbitals = [orbitals]

        for group in orbitals:
            if len(group) <= 1:
                continue

            group = np.array(group)
            if np.any(group < 1) or np.any(group > nb):
                raise ValueError(f"Invalid orbitals {group}. Orbitals should be between 1 and {nb}.")

            group -= 1  # zero-based

            def check_patterns(patterns):
                """
                Checks whether the object already has identical values across a set of equivalent orbital-index
                patterns (the test used to short-circuit symmetrization).

                :param patterns: List of orbital-index tuples (one entry per orbital axis) to compare.
                :return: True if all patterns hold equal values (or the list is empty).
                :raises ValueError: If a pattern's length does not match the number of orbital axes.
                """
                if not patterns:
                    return True

                values = []
                for pattern in patterns:
                    if len(pattern) != len(orbital_axes):
                        raise ValueError(
                            f"Pattern length {len(pattern)} does not match number of orbital axes {len(orbital_axes)}."
                        )
                    idx = [slice(None)] * self.mat.ndim
                    for ax, val in zip(orbital_axes, pattern):
                        idx[ax] = val
                    values.append(self.mat[tuple(idx)])

                ref = values[0]
                return all(np.array_equal(v, ref) for v in values)

            if len(orbital_axes) == 4:
                # 1) diagonals [i,i,i,i]
                patterns = [[i, i, i, i] for i in group]
                if not check_patterns(patterns):
                    return False

                # 2) double-diagonal [i,i,j,j]
                patterns = [[i, i, j, j] for i in group for j in group if i != j]
                if not check_patterns(patterns):
                    return False

                # 3) exchange pattern [i,j,j,i]
                patterns = [[i, j, j, i] for i in group for j in group if i != j]
                if not check_patterns(patterns):
                    return False

                # 4) alternating pattern [i,j,i,j]
                patterns = [[i, j, i, j] for i in group for j in group if i != j]
                if not check_patterns(patterns):
                    return False

                # 5) 3-1 patterns, one set per position of the odd orbital
                for pos in range(4):
                    patterns = [[i if ax == pos else j for ax in range(4)] for i in group for j in group if i != j]
                    if not check_patterns(patterns):
                        return False

            elif len(orbital_axes) == 2:
                # 1) diagonals [i,i]
                patterns = [[i, i] for i in group]
                if not check_patterns(patterns):
                    return False

                # 2) exchange pattern [i,j]
                patterns = [[i, j] for i in group for j in group if i != j]
                if not check_patterns(patterns):
                    return False
            else:
                raise ValueError("Invalid number of orbital axes. Only 2 or 4 are supported.")

        return True

    def _align_frequency_dimensions_for_operation(self, other: "LocalNPoint"):
        """
        Adapts the frequency dimensions of two (Local)NPoint objects to fit each other for addition or multiplication.

        :param other: The other object to align with ``self``.
        :return: A tuple ``(other, self_extended, other_extended)`` where the booleans record whether ``self`` or
            ``other`` had a fermionic axis diagonally extended (so the caller can revert it afterwards).
        """
        self_extended = False
        other_extended = False
        if self.num_vn_dimensions == 1 and other.num_vn_dimensions == 2:
            self.extend_vn_to_diagonal()
            self_extended = True
        if self.num_vn_dimensions == 2 and other.num_vn_dimensions == 1:
            other = other.extend_vn_to_diagonal()
            other_extended = True
        return other, self_extended, other_extended
