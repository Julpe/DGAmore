# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems
r"""
Momentum-dependent four-point objects. :class:`FourPoint` extends :class:`LocalFourPoint` with one momentum axis (see
:class:`IAmNonLocal`) to represent quantities such as the ladder susceptibility :math:`\chi^{\mathrm{q}\nu\nu'}_{1234}`
and vertex :math:`F^{\mathrm{q}}` over the (irreducible) BZ. The arithmetic and compound-index machinery mirrors
:class:`LocalFourPoint` but accounts for the extra momentum dimension; these operations are the performance and memory
bottleneck of the non-local ladder DGA step, so several variants are provided that trade speed for footprint. Notation
mirrors the thesis (Chapters 3 & 4).
"""

import contextlib
import ctypes
import gc
import platform
import sys
import warnings
from collections.abc import Callable, Iterator

import numpy as np
import scipy as sp
from scipy.linalg import LinAlgWarning
from scipy.sparse.csgraph import connected_components

from dgamore.brillouin_zone import KGrid
from dgamore.interaction import Interaction, LocalInteraction
from dgamore.local_four_point import LocalFourPoint
from dgamore.n_point_base import IAmNonLocal, SpinChannel, FrequencyNotation, DTYPE, deferred_collection

# the MXCSR bits that flush subnormal results to zero (FTZ) and read subnormal operands as zero (DAZ)
_FLUSH_SUBNORMALS = 0x8040
# glibc's libm on x86-64 Linux, whose fegetenv/fesetenv carry the MXCSR in the last 4 of their 32 bytes; else None
try:
    _LIBM = ctypes.CDLL("libm.so.6") if sys.platform.startswith("linux") and platform.machine() == "x86_64" else None
except OSError:
    _LIBM = None


@contextlib.contextmanager
def _subnormals_flushed():
    r"""
    Context manager, also a function decorator, that runs its block with subnormal floating-point numbers flushed to
    zero in the calling thread: a result below the normal range becomes zero and a subnormal operand counts as zero
    (the MXCSR bits FTZ and DAZ, set through glibc's ``fegetenv``/``fesetenv`` and restored when the block ends, also
    by an exception). An x86-64 processor handles every operation on a subnormal number by a microcode assist, so a
    factorization whose intermediate products underflow runs at less than half its speed: ``?sytrf`` on a
    complex-symmetric slice whose frequency-diagonal couplings sit at rounding level where the symmetry of its
    momentum forbids them. The flushed values lie below 1.2e-38 in single and 2.2e-308 in double precision. Off
    x86-64 Linux with glibc the block runs unchanged, and threads other than the calling one keep their own mode.

    :return: A context manager (no value is bound).
    """
    if _LIBM is None:
        yield
        return
    saved = (ctypes.c_ubyte * 32)()
    _LIBM.fegetenv(saved)
    flushed = (ctypes.c_ubyte * 32).from_buffer_copy(saved)
    flushed[28] |= _FLUSH_SUBNORMALS & 0xFF
    flushed[29] |= _FLUSH_SUBNORMALS >> 8
    _LIBM.fesetenv(flushed)
    try:
        yield
    finally:
        _LIBM.fesetenv(saved)


def _is_complex_symmetric(buf: np.ndarray) -> bool:
    """
    Tells whether a square compound slice is complex-symmetric, i.e. ``max|M - M^T|`` lies within 4 machine epsilons
    of its dtype times ``max|M|``. Both maxima come from 256-wide tiles (each upper tile against its mirror), so no
    slice-sized temporary is made, and the test stops at the first failing tile.

    :param buf: The square slice.
    :return: Whether the slice counts as complex-symmetric.
    """
    cols = [slice(a, a + 256) for a in range(0, buf.shape[0], 256)]
    bound = 4 * np.finfo(buf.dtype).eps * np.max([np.abs(buf[:, c]).max() for c in cols])
    return all(np.abs(buf[r, c] - buf[c, r].T).max() <= bound for t, r in enumerate(cols) for c in cols[t:])


def _abs_and_asymmetry_max(buf: np.ndarray) -> tuple[np.floating, np.floating]:
    """
    Returns ``max|M|`` and ``max|M - M^T|`` of a square slice from the same 256-wide tiles as
    :func:`_is_complex_symmetric` (each upper tile against its mirror), without stopping early; a NaN entry makes the
    maximum it enters NaN.

    :param buf: The square slice.
    :return: The tuple ``(max|M|, max|M - M^T|)``.
    """
    cols = [slice(a, a + 256) for a in range(0, buf.shape[0], 256)]
    asym = np.max([np.abs(buf[r, c] - buf[c, r].T).max() for t, r in enumerate(cols) for c in cols[t:]])
    return np.max([np.abs(buf[:, c]).max() for c in cols]), asym


def _factorize_and_solve(buf: np.ndarray, rhs: np.ndarray, symmetric: bool) -> np.ndarray:
    """
    Solves ``buf @ x = rhs`` in place of the Fortran-order ``buf``: with the complex-symmetric Bunch-Kaufman
    factorization (``?sytrf`` with the optimal ``lwork``, then ``?sytrs``; both read only the lower triangle) if
    ``symmetric``, else with an LU.

    :param buf: The square system matrix in Fortran order; overwritten by its factorization.
    :param rhs: The right-hand sides.
    :param symmetric: Whether ``buf`` is factorized as complex-symmetric.
    :return: The solution.
    """
    if symmetric:
        sytrf, sytrs, sytrf_lwork = sp.linalg.get_lapack_funcs(("sytrf", "sytrs", "sytrf_lwork"), dtype=buf.dtype)
        lwork = int(sytrf_lwork(buf.shape[0], lower=1)[0].real)
        ldu, ipiv, info = sytrf(buf, lower=1, lwork=lwork, overwrite_a=1)
        if info > 0:
            warnings.warn(f"Diagonal number {info} is exactly zero. Singular matrix.", LinAlgWarning)
        return sytrs(ldu, ipiv, rhs, lower=1)[0]
    lu_and_piv = sp.linalg.lu_factor(buf, overwrite_a=True, check_finite=False)
    return sp.linalg.lu_solve(lu_and_piv, rhs, check_finite=False)


def _factorization(buf: np.ndarray, symmetric: bool) -> Callable[[np.ndarray], np.ndarray]:
    """
    Factorizes the Fortran-order ``buf`` in place, with the complex-symmetric Bunch-Kaufman factorization (``?sytrf``
    with the optimal ``lwork``; it reads only the lower triangle) if ``symmetric``, else with an LU, and returns the
    solve ``rhs -> x`` of ``buf @ x = rhs`` against it (``?sytrs`` or the LU solve). A solve leaves the factorization
    as it is, so one factorization serves any number of solves.

    :param buf: The square system matrix in Fortran order; overwritten by its factorization.
    :param symmetric: Whether ``buf`` is factorized as complex-symmetric.
    :return: The solve.
    """
    if symmetric:
        sytrf, sytrs, sytrf_lwork = sp.linalg.get_lapack_funcs(("sytrf", "sytrs", "sytrf_lwork"), dtype=buf.dtype)
        lwork = int(sytrf_lwork(buf.shape[0], lower=1)[0].real)
        ldu, ipiv, info = sytrf(buf, lower=1, lwork=lwork, overwrite_a=1)
        if info > 0:
            warnings.warn(f"Diagonal number {info} is exactly zero. Singular matrix.", LinAlgWarning)
        return lambda rhs: sytrs(ldu, ipiv, rhs, lower=1)[0]
    lu_and_piv = sp.linalg.lu_factor(buf, overwrite_a=True, check_finite=False)
    return lambda rhs: sp.linalg.lu_solve(lu_and_piv, rhs, check_finite=False)


# corrections a permuted factorization's solve may take before its slice falls back to an LU (see _refined_solve)
_REFINEMENT_CORRECTIONS = 4
# compound rows per orbital pair from which ?sytrf on a permuted slice saves more than the refinement of its o^2
# right-hand sides costs (per slice, one BLAS thread: 0.87x at 40 rows per pair, 1.11x at 75, 1.31x at 150)
_PERMUTED_ROWS_PER_PAIR = 64
# compound rows per solved orbital pair from which the elimination over pair groups clearly beats the LU of the
# slice (per slice, one BLAS thread, groups of two pairs: 0.92x at 32 rows, 1.08x at 40, 1.24x at 48, 1.50x at 80)
_GROUPED_ROWS_PER_PAIR = 48
# modulus of the elimination's multipliers above which a slice is solved whole (see _amplifies_rounding): the
# complex64 error of the eliminated inverse grows with their square and reaches the whole-slice floor near 4
_ELIMINATION_MULTIPLIER_BOUND = 4.0


def _refined_solve(
    buf: np.ndarray, perm: np.ndarray, off: np.ndarray, blocks: np.ndarray, m_max: np.floating
) -> Callable[[np.ndarray], np.ndarray]:
    r"""
    Factorizes the Fortran-order ``buf``, which holds the lower triangle of :math:`B = M P`, in place with
    ``?sytrf`` and returns the solve ``rhs -> x`` of :math:`M x = b`. :math:`M` is a compound slice over
    ``perm.size`` orbital pairs (addressed as in :func:`_pair_view`), :math:`P` the permutation of its column pairs
    that puts its column pair ``perm[c]`` at ``c``, and :math:`B` is complex-symmetric up to a small asymmetry. A
    solve starts from :math:`x = P B^{-1} b` and adds the correction :math:`P B^{-1} r`, the residual :math:`r = b -
    M x` formed in complex128 from the part ``off`` of :math:`M` off its frequency diagonal and the
    frequency-diagonal ``blocks``, until every right-hand side's residual is at most the dtype's machine epsilon
    times ``m_max`` times its largest solution entry: a backward error below that of a stable solve in the storage
    precision. Only the residuals are complex128, built 32 columns of ``off`` at a time; the corrections and the
    solution stay in the storage precision. A solve that gets there in no more than
    ``_REFINEMENT_CORRECTIONS`` corrections keeps :math:`B`; otherwise ``buf`` is refilled with :math:`M` and that
    solve and every later one take an LU. ``off`` and ``blocks`` must stay unchanged while the solve is in use.

    :param buf: The square Fortran-order buffer holding the lower triangle of :math:`B`; overwritten by its
        factorization.
    :param perm: The column-pair permutation, its own inverse: column pair ``c`` of :math:`B` is column pair
        ``perm[c]`` of :math:`M`.
    :param off: :math:`M` off its frequency diagonal (zero on it), Fortran-order like ``buf``.
    :param blocks: The frequency-diagonal blocks ``[v, p, p']`` of :math:`M`.
    :param m_max: The largest absolute entry of :math:`M`.
    :return: The solve.
    """
    n_p, vn = perm.size, blocks.shape[0]
    rows = (perm[:, None] * vn + np.arange(vn)).reshape(-1)  # column j of B is column rows[j] of M
    tol, factor, lu = np.finfo(buf.dtype).eps * m_max, _factorization(buf, True), None
    gemm = sp.linalg.get_blas_funcs("gemm", dtype=np.complex128)

    def solve(rhs: np.ndarray) -> np.ndarray:
        """The refined solution of ``M x = rhs``, or the LU's once a refinement has failed."""
        nonlocal lu
        if lu is not None:
            return lu(rhs)
        x, r = np.zeros_like(rhs), np.array(rhs, dtype=np.complex128, order="F")
        for _ in range(_REFINEMENT_CORRECTIONS + 1):
            d = np.empty_like(rhs)
            d[rows] = factor(r.astype(rhs.dtype))
            x += d
            r -= np.einsum("vpq,qvk->pvk", blocks, d.reshape(n_p, vn, -1), dtype=np.complex128).reshape(r.shape)
            for a in range(0, off.shape[1], 32):  # r -= (M off its diagonal) d in place, 32 columns cast at a time
                r = gemm(-1.0, off[:, a : a + 32].astype(np.complex128), d[a : a + 32], beta=1.0, c=r, overwrite_c=1)
            if np.all(np.abs(r).max(axis=0) <= tol * np.abs(x).max(axis=0)):
                return x
        np.copyto(buf, off)
        _pair_view(buf, n_p)[:, np.arange(vn), :, np.arange(vn)] = blocks
        lu = _factorization(buf, False)
        return lu(rhs)

    return solve


def _pair_groups(coupled: np.ndarray) -> list[np.ndarray] | None:
    """
    Returns the groups of orbital pairs that a slice couples off its frequency diagonal: two pairs belong to one
    group if ``coupled`` links them directly or through other pairs.

    :param coupled: Whether the pair block ``[p, p']`` of the slice has a non-zero entry off the frequency diagonal.
    :return: The positions of the pairs of every group, the smallest group first (the one with the lowest pair first
        among equal sizes), or None if all pairs form a single group.
    """
    n_groups, labels = connected_components(coupled, directed=False)
    if n_groups == 1:
        return None
    return sorted((np.flatnonzero(labels == g) for g in range(n_groups)), key=lambda g: (g.size, g[0]))


def _leading_groups(groups: list[np.ndarray]) -> int:
    """
    Returns how many of the first ``groups`` together hold at most half of all their pairs: at least one group, and
    never all of them.

    :param groups: The pair groups, at least two.
    :return: The number of leading groups.
    """
    sizes = np.cumsum([g.size for g in groups])
    return int(np.clip(np.searchsorted(sizes, sizes[-1] // 2, side="right"), 1, len(groups) - 1))


def _grouped_solve(
    buf: np.ndarray, a_buf: np.ndarray, blocks: np.ndarray, groups: list[np.ndarray], m_max: np.floating
) -> Callable[[np.ndarray], np.ndarray]:
    r"""
    Returns the solve ``rhs -> x`` of :math:`M x = b` for the compound slice :math:`M = A + D` over the solved
    orbital pairs (addressed as in :func:`_pair_view`). :math:`A`, held in ``a_buf`` with a zero frequency diagonal,
    couples only pairs of the same group of ``groups`` (see :func:`_pair_groups`); :math:`D`, the frequency-diagonal
    ``blocks``, couples every pair at equal fermionic frequency. With :math:`F` the leading groups (see
    :func:`_leading_groups`) and :math:`R` the other ones, the slice is solved by block elimination,

    .. math:: S = M_{RR} - D_{RF} W D_{FR}, \qquad W = M_{FF}^{-1}, \qquad x_R = S^{-1} (b_R - D_{RF} W b_F), \qquad
        x_F = W (b_F - D_{FR} x_R),

    where :math:`W` comes from the same elimination among the groups of :math:`F`, down to the explicit inverse of
    the block of a single group, and :math:`S` is factorized with an LU. Every product with :math:`D` is a matrix
    product per fermionic frequency. The inverses, :math:`S` and every other array of the size of a matrix block
    are views of ``buf``, which serves as work space: beyond them the call holds arrays of the size of the
    right-hand sides, of ``blocks`` and of one pair block, and the workspace of LAPACK's inverse of one block.

    No pivot is taken between the groups, so every solve is checked and, where needed, corrected as in
    :func:`_refined_solve`: the residual :math:`r = b - M x` is formed in complex128, and the elimination's solution
    of :math:`M \delta = r` is added, until every right-hand side's residual is at most the dtype's machine epsilon
    times ``m_max`` times its largest solution entry. A solve that does not get there within
    ``_REFINEMENT_CORRECTIONS`` corrections fills ``buf`` with :math:`M`, and it and every later one take an LU.
    ``a_buf`` and ``blocks`` must stay unchanged and ``buf`` untouched while the solve is in use.

    :param buf: The square Fortran-order slice buffer; overwritten.
    :param a_buf: :math:`A`, Fortran-order like ``buf``, zero on its frequency diagonal.
    :param blocks: The frequency-diagonal blocks ``[v, p, p']`` of :math:`M`.
    :param groups: The pair groups of :math:`A`, at least two.
    :param m_max: The largest absolute entry of :math:`M`.
    :return: The solve.
    """
    vn, n_p, dtype = blocks.shape[0], blocks.shape[1], buf.dtype
    a_view, v, minus = _pair_view(a_buf, n_p), np.arange(vn), -blocks
    group_of = np.empty(n_p, dtype=int)
    for g, members in enumerate(groups):
        group_of[members] = g
    getrf, getri, getri_lwork = sp.linalg.get_lapack_funcs(("getrf", "getri", "getri_lwork"), dtype=dtype)
    # work matrices are C-ordered with rows and columns (v, pair), taken from the buffer's memory like from a stack
    arena, used = buf.T.reshape(-1), 0

    def take(rows: int, cols: int) -> np.ndarray:
        """The next ``rows * cols`` entries of the work space as a matrix."""
        nonlocal used
        used += rows * cols
        return arena[used - rows * cols : used].reshape(rows, cols)

    def coupling(d: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """The blocks ``d`` between the pairs ``rows`` and ``cols``, ``[v, row, col]``."""
        return np.ascontiguousarray(d[:, rows[:, None], cols])

    def scale_rows(d: np.ndarray, mat: np.ndarray, out: np.ndarray) -> None:
        """Writes ``D mat`` for the couplings ``d`` ``[v, x, y]`` and ``mat`` with rows ``(v, y)``."""
        np.matmul(d, mat.reshape(vn, d.shape[2], -1), out=out.reshape(vn, d.shape[1], -1))

    def scale_columns(mat: np.ndarray, d: np.ndarray, out: np.ndarray) -> None:
        """Writes ``mat D`` for ``mat`` with columns ``(v, x)`` and the couplings ``d`` ``[v, x, y]``."""
        stack, target = mat.reshape(-1, vn, d.shape[1]), out.reshape(-1, vn, d.shape[2])
        np.matmul(stack.transpose(1, 0, 2), d, out=target.transpose(1, 0, 2))

    def add_slice(out: np.ndarray, pairs: np.ndarray) -> None:
        """Adds :math:`M` over ``pairs`` to ``out``."""
        out4 = out.reshape(vn, pairs.size, vn, pairs.size)
        for i, p in enumerate(pairs):
            for j, q in enumerate(pairs):
                if group_of[p] == group_of[q]:
                    out4[:, i, :, j] += a_view[p, :, q, :]
        out4[v, :, v, :] += blocks[:, pairs[:, None], pairs]

    def invert(mat: np.ndarray) -> None:
        """Overwrites ``mat`` by its inverse; its transposed view is Fortran-contiguous, so LAPACK works in place."""
        lu, piv, _ = getrf(mat.T, overwrite_a=1)
        np.copyto(mat, getri(lu, piv, lwork=int(getri_lwork(mat.shape[0])[0].real), overwrite_lu=1)[0].T)

    def inverse(members: list[np.ndarray]) -> np.ndarray:
        """The inverse of :math:`M` over the pairs of the groups ``members``, in their order."""
        nonlocal used
        pairs = np.concatenate(members)
        out = take(pairs.size * vn, pairs.size * vn)
        if len(members) == 1:
            out[...] = 0
            add_slice(out, pairs)
            invert(out)
            return out
        mark, n_1 = used, _leading_groups(members)
        p_1, p_2 = np.concatenate(members[:n_1]), np.concatenate(members[n_1:])
        m_1, m_2 = p_1.size * vn, p_2.size * vn
        w_1 = inverse(members[:n_1])
        minus_x, minus_y, w_s = take(m_1, m_2), take(m_2, m_1), take(m_2, m_2)
        scale_columns(w_1, coupling(minus, p_1, p_2), minus_x)  # -W_1 D_12
        scale_rows(coupling(minus, p_2, p_1), w_1, minus_y)  # -D_21 W_1
        scale_rows(coupling(blocks, p_2, p_1), minus_x, w_s)  # -D_21 W_1 D_12
        add_slice(w_s, p_2)
        invert(w_s)  # the inverse of the second part's Schur complement
        w_12, w_21, w_11 = take(m_1, m_2), take(m_2, m_1), take(m_1, m_1)
        np.matmul(minus_x, w_s, out=w_12)
        np.matmul(w_s, minus_y, out=w_21)
        np.matmul(w_12, minus_y, out=w_11)
        w_11 += w_1
        out4 = out.reshape(vn, pairs.size, vn, pairs.size)
        for r0, c0, part in ((0, 0, w_11), (0, p_1.size, w_12), (p_1.size, 0, w_21), (p_1.size, p_1.size, w_s)):
            part4 = part.reshape(vn, part.shape[0] // vn, vn, part.shape[1] // vn)
            for i in range(part4.shape[1]):
                for j in range(part4.shape[3]):
                    out4[:, r0 + i, :, c0 + j] = part4[:, i, :, j]
        used = mark  # the parts are copied: their work space is free again
        return out

    n_f = _leading_groups(groups)
    p_f, p_r = np.concatenate(groups[:n_f]), np.sort(np.concatenate(groups[n_f:]))
    m_f, m_r = p_f.size * vn, p_r.size * vn
    w = inverse(groups[:n_f])
    lowered, schur = take(m_r, m_f), take(m_r, m_r)
    scale_rows(coupling(minus, p_r, p_f), w, lowered)  # -D_RF W
    scale_columns(lowered, coupling(blocks, p_f, p_r), schur)  # -D_RF W D_FR
    add_slice(schur, p_r)
    schur_lu = sp.linalg.lu_factor(schur.T, overwrite_a=True, check_finite=False)  # of S^T, in place
    d_rf, d_fr, blocks128 = coupling(minus, p_r, p_f), coupling(minus, p_f, p_r), blocks.astype(np.complex128)
    coupled = [(p, q) for members in groups for p in members for q in members]
    tol, lu = np.finfo(dtype).eps * m_max, None

    def scaled(d: np.ndarray, mat: np.ndarray) -> np.ndarray:
        """``D mat`` for the couplings ``d`` ``[v, x, y]`` and ``mat`` with rows ``(v, y)``."""
        return np.matmul(d, mat.reshape(vn, d.shape[2], -1)).reshape(vn * d.shape[1], -1)

    def eliminate(rhs: np.ndarray) -> np.ndarray:
        """The elimination's solution of ``M x = rhs`` in the storage precision."""
        b = rhs.reshape(n_p, vn, -1)
        b_f = np.ascontiguousarray(b[p_f].transpose(1, 0, 2)).reshape(m_f, -1)
        b_r = np.ascontiguousarray(b[p_r].transpose(1, 0, 2)).reshape(m_r, -1)
        b_r += scaled(d_rf, w @ b_f)
        x_r = sp.linalg.lu_solve(schur_lu, b_r, trans=1, check_finite=False)
        b_f += scaled(d_fr, x_r)
        x = np.empty(b.shape, dtype=dtype)
        x[p_f] = (w @ b_f).reshape(vn, p_f.size, -1).transpose(1, 0, 2)
        x[p_r] = x_r.reshape(vn, p_r.size, -1).transpose(1, 0, 2)
        return x.reshape(rhs.shape)

    def solve(rhs: np.ndarray) -> np.ndarray:
        """The corrected solution of ``M x = rhs``, or the LU's once the corrections have failed."""
        nonlocal lu
        if lu is not None:
            return lu(rhs)
        x, r = np.zeros_like(rhs), np.array(rhs, dtype=np.complex128)
        r3 = r.reshape(n_p, vn, -1)
        for _ in range(_REFINEMENT_CORRECTIONS + 1):
            step = eliminate(r.astype(dtype))
            x += step
            step3 = step.reshape(n_p, vn, -1)
            r3 -= np.matmul(blocks128, step3.transpose(1, 0, 2)).transpose(1, 0, 2)
            for p, q in coupled:  # r -= A step, one pair block cast at a time
                r3[p] -= a_view[p, :, q, :].astype(np.complex128) @ step3[q]
            if np.all(np.abs(r).max(axis=0) <= tol * np.abs(x).max(axis=0)):
                return x
        np.copyto(buf, a_buf)
        _pair_view(buf, n_p)[:, v, :, v] = blocks
        lu = _factorization(buf, False)
        return lu(rhs)

    return solve


def _amplifies_rounding(*multipliers: np.ndarray) -> bool:
    r"""
    Tells whether eliminating the orbital pairs without vertex would amplify the rounding of a slice beyond the
    floor of a whole-slice solve: whether a multiplier of the elimination, :math:`M_{ii}^{-1} M_{ia}` or
    :math:`(M_{ai} M_{ii}^{-1})^{T}` at some fermionic frequency, exceeds ``_ELIMINATION_MULTIPLIER_BOUND`` in modulus.
    Where :math:`M_{ii}` is near-singular although the slice is regular, these multipliers grow like its condition
    number, the reduced matrix :math:`S = M_{aa} - M_{ai} M_{ii}^{-1} M_{ia}` takes entries that large and the
    eliminated pairs' blocks of the inverse carry their product, so complex64 loses up to all digits there.

    :param multipliers: The multipliers ``[v, i, a]``, one array per side.
    :return: Whether any of them exceeds the bound.
    """
    return any(np.abs(m).max() > _ELIMINATION_MULTIPLIER_BOUND for m in multipliers)


def _split_pairs(o: int, inactive_pairs: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, bool, tuple]:
    """
    Splits the :math:`o^2` orbital pairs of a compound system into the solved ones and the inactive ones, which are
    eliminated one fermionic frequency at a time unless there are none or every pair is inactive (all pairs are
    solved then).

    :param o: Number of bands.
    :param inactive_pairs: Flat indices ``x * o + y`` of the orbital pairs that couple only at equal fermionic
        frequency, or None.
    :return: The tuple ``(pairs, inactive, eliminate, index)``: the flat indices of the solved and of the inactive
        pairs, whether the inactive pairs are eliminated, and the orbital indices ``(ax, ay, ix, iy)`` of both (see
        :func:`_pair_blocks`).
    """
    inactive = np.asarray([] if inactive_pairs is None else inactive_pairs, dtype=int)
    eliminate = 0 < inactive.size < o * o
    pairs = np.setdiff1d(np.arange(o * o), inactive) if eliminate else np.arange(o * o)
    return pairs, inactive, eliminate, (*np.divmod(pairs, o), *np.divmod(inactive, o))


def _pair_blocks(diag: np.ndarray, index: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns the couplings at equal fermionic frequency ``diag`` ``[o1, o2, o3, o4, v]`` of a slice as the blocks
    ``[v, p, p']`` between its inactive (i) and solved (a) orbital pairs; a pair ``x * o + y`` is the row pair
    ``(o1, o2) = (x, y)`` and the column pair ``(o4, o3) = (x, y)``.

    :param diag: The slice's couplings at equal fermionic frequency.
    :param index: The orbital indices ``(ax, ay, ix, iy)`` of the solved and the inactive pairs (see
        :func:`_split_pairs`).
    :return: The tuple ``(d_ii, d_ia, d_ai, d_aa)``.
    """
    ax, ay, ix, iy = index
    d_ii = diag[ix[:, None], iy[:, None], iy, ix].transpose(2, 0, 1)
    d_ia = diag[ix[:, None], iy[:, None], ay, ax].transpose(2, 0, 1)
    d_ai = diag[ax[:, None], ay[:, None], iy, ix].transpose(2, 0, 1)
    d_aa = diag[ax[:, None], ay[:, None], ay, ax].transpose(2, 0, 1)
    return d_ii, d_ia, d_ai, d_aa


def _diagonal_blocks(diag: np.ndarray) -> np.ndarray:
    """
    Returns the couplings at equal fermionic frequency ``diag`` ``[o1, o2, o3, o4, v]`` of a slice as the blocks
    ``[v, (o1, o2), (o4, o3)]`` over every orbital pair.

    :param diag: The slice's couplings at equal fermionic frequency.
    :return: The blocks.
    """
    o, vn = diag.shape[0], diag.shape[-1]
    return diag.transpose(4, 0, 1, 3, 2).reshape(vn, o * o, o * o)


def _pair_view(buf: np.ndarray, n_p: int) -> np.ndarray:
    """
    Returns the square Fortran-order slice buffer over ``n_p`` solved orbital pairs as the view ``[p, v, p', v']``,
    the pairs in the order of their flat indices ``x * o + y``: such a pair is the row pair ``(o1, o2) = (x, y)`` and
    the column pair ``(o4, o3) = (x, y)``.

    :param buf: The slice buffer.
    :param n_p: Number of solved orbital pairs.
    :return: The view.
    """
    vn = buf.shape[0] // n_p
    return buf.T.reshape(n_p, vn, n_p, vn).transpose(2, 3, 0, 1)


@_subnormals_flushed()
def _summed_slice_solver(
    slices: Callable[
        [np.ndarray, np.ndarray],
        Iterator[
            tuple[int, int, np.ndarray, Callable[[np.ndarray], tuple[bool, Callable[[np.ndarray], np.ndarray] | None]]]
        ],
    ],
    src: np.ndarray,
    outs: list[np.ndarray],
    rhs_mats: list[np.ndarray],
    inactive_pairs: np.ndarray | None,
    slice_rhs: Callable[[int, int], list[np.ndarray]] | None = None,
) -> None:
    r"""
    Solves the compound slices one at a time for the :math:`o^2` right-hand sides that select the sum over the last
    fermionic frequency grouped by :math:`(o_4, o_3)` and writes the solution of slice ``(i, w)`` into
    ``outs[0][i, :, :, :, :, w]``. ``slices(buf, pairs)`` yields ``(i, w, diag, fill)`` per slice (see
    :func:`_assembled_slices`) into one reused Fortran-order buffer ``buf`` over the solved orbital pairs ``pairs``
    (see :func:`_pair_view`): ``fill(blocks)`` fills it with the slice, writes ``blocks`` ``[v, p, p']`` onto its
    frequency diagonal and returns ``(symmetric, solve)``: whether it counts as complex-symmetric, which selects the
    factorization (see :func:`_factorize_and_solve`), and None, or the slice's solve when ``fill`` has factorized
    the slice itself (see :func:`_refined_solve` and :func:`_grouped_solve`), which then serves every right-hand
    side. When no pair is inactive (``inactive_pairs`` empty or None) or every pair is, all pairs are solved and
    ``blocks`` are the slice's own. Otherwise the inactive pairs, which couple only at equal :math:`\nu`, are
    eliminated one fermionic frequency at a time: ``blocks`` then carry the matrix over the active pairs
    :math:`S = M_{aa} - M_{ai} M_{ii}^{-1} M_{ia}` and the eliminated pairs follow by back-substitution. A slice whose
    multipliers :math:`M_{ii}^{-1} M_{ia}` would amplify its rounding (see :func:`_amplifies_rounding`) is solved
    whole instead: ``fill(blocks, into)`` writes it over every pair into a new buffer ``into`` with the slice's own
    frequency-diagonal blocks, and its factorization is taken from the returned decision. With
    right-hand-side arrays ``rhs_mats`` (see :func:`_slice_right_hand_sides`) they replace the frequency-sum
    selector, every member is solved against the slice's one factorization and member ``k`` goes to ``outs[k]``.
    With ``slice_rhs`` each slice is solved for the selector into ``outs[0]`` first; ``slice_rhs(i, w)``, called
    right after, returns the slice's own right-hand sides as arrays ``[1, o1, o2, o3, o4, 1, v]``, which are solved
    against the same factorization, member ``k`` into ``outs[k + 1]`` (appended at the first slice that returns
    members). The slices are built and solved, and ``slice_rhs`` is called, with subnormal numbers flushed to zero
    (see :func:`_subnormals_flushed`).

    :param slices: The slice generator, called once with ``(buf, pairs)``.
    :param src: The array the slices are built from, ``[q, o1, o2, o3, o4, w, v, ...]``; it fixes the band count,
        the fermionic frequencies of a slice and the dtype.
    :param outs: The result arrays ``[q, o1, o2, o3, o4, w, v]``, one per right-hand-side array (one without).
    :param rhs_mats: The right-hand-side arrays ``[q, o1, o2, o3, o4, w, v]``, one per system, or empty.
    :param inactive_pairs: Flat indices ``x * o + y`` of the orbital pairs that couple only at equal fermionic
        frequency, or None.
    :param slice_rhs: The callable ``(i, w) -> list`` of the per-slice right-hand sides, or None.
    """
    o, vn, dtype = src.shape[1], src.shape[6], src.dtype
    pairs, inactive, eliminate, index = _split_pairs(o, inactive_pairs)
    n_p, whole_size = pairs.size, o * o * vn
    buf = np.empty((n_p * vn, n_p * vn), dtype=dtype, order="F")
    idx = np.arange(whole_size)
    # every compound column (o4, o3, v') contributes its v' sum to the right-hand side of its pair (o4, o3)
    selector = np.zeros((whole_size, o * o), dtype=dtype)
    selector[idx, (idx // (o * vn)) * o + (idx // vn) % o] = 1.0
    if eliminate:
        rhs_act = np.zeros((n_p, vn, o * o), dtype=dtype)
        rhs_act[np.arange(n_p), :, pairs] = 1.0
        rhs_ina = np.zeros((vn, inactive.size, o * o), dtype=dtype)
        rhs_ina[:, np.arange(inactive.size), inactive] = 1.0

    if slice_rhs is not None:
        for i, w, diag, fill in slices(buf, pairs):
            whole = not eliminate
            if eliminate:
                d_ii, d_ia, d_ai, d_aa = _pair_blocks(diag, index)
                y_a = np.linalg.solve(d_ii, d_ia)
                whole = _amplifies_rounding(y_a)
            into = np.empty((whole_size, whole_size), dtype=dtype, order="F") if whole and eliminate else None
            symmetric, solve = fill(_diagonal_blocks(diag), into) if whole else fill(d_aa - d_ai @ y_a)
            if solve is None:
                solve = _factorization(buf if into is None else into, symmetric)

            def solve_into(b: np.ndarray | None, targets: list[np.ndarray]) -> None:
                """Solves for ``b`` (None: the selector) and writes member ``k`` of the solution to ``targets[k]``."""
                if whole:
                    solution = solve(selector if b is None else b)
                else:
                    if b is None:
                        b_act, b_ina = rhs_act, rhs_ina
                    else:
                        rows = b.reshape(o * o, vn, -1)
                        b_act, b_ina = rows[pairs], rows[inactive].transpose(1, 0, 2)
                    y_r = np.linalg.solve(d_ii, b_ina)
                    rhs = (b_act - (d_ai @ y_r).transpose(1, 0, 2)).reshape(n_p * vn, -1)
                    x_act = solve(rhs).reshape(n_p, vn, -1)
                    solution = np.empty((o * o, vn, x_act.shape[-1]), dtype=dtype)
                    solution[pairs] = x_act
                    solution[inactive] = (y_r - y_a @ x_act.transpose(1, 0, 2)).transpose(1, 0, 2)
                for out, part in zip(targets, np.moveaxis(solution.reshape(o, o, vn, len(targets), o, o), 3, 0)):
                    out[i, :, :, :, :, w] = part.transpose(0, 1, 4, 3, 2)

            solve_into(None, outs[:1])
            members = slice_rhs(i, w)
            if members:
                if len(outs) == 1:
                    outs += [np.empty_like(outs[0]) for _ in members]
                solve_into(_slice_right_hand_sides(members, 0, 0, dtype), outs[1:])
        return

    for i, w, diag, fill in slices(buf, pairs):
        b = _slice_right_hand_sides(rhs_mats, i, w, dtype)
        whole = not eliminate
        if eliminate:
            d_ii, d_ia, d_ai, d_aa = _pair_blocks(diag, index)
            y_a = np.linalg.solve(d_ii, d_ia)
            whole = _amplifies_rounding(y_a)
        if whole:
            into = np.empty((whole_size, whole_size), dtype=dtype, order="F") if eliminate else None
            symmetric, solve = fill(_diagonal_blocks(diag), into)
            rhs = selector if b is None else b
            target = buf if into is None else into
            solution = _factorize_and_solve(target, rhs, symmetric) if solve is None else solve(rhs)
        else:
            if b is None:
                b_act, b_ina = rhs_act, rhs_ina
            else:
                rows = b.reshape(o * o, vn, -1)
                b_act, b_ina = rows[pairs], rows[inactive].transpose(1, 0, 2)
            y_r = np.linalg.solve(d_ii, b_ina)
            symmetric, solve = fill(d_aa - d_ai @ y_a)
            rhs = (b_act - (d_ai @ y_r).transpose(1, 0, 2)).reshape(n_p * vn, -1)
            x_act = (_factorize_and_solve(buf, rhs, symmetric) if solve is None else solve(rhs)).reshape(n_p, vn, -1)
            solution = np.empty((o * o, vn, x_act.shape[-1]), dtype=dtype)
            solution[pairs] = x_act
            solution[inactive] = (y_r - y_a @ x_act.transpose(1, 0, 2)).transpose(1, 0, 2)
        solution = solution.reshape(o, o, vn, len(outs), o, o)
        for out, part in zip(outs, np.moveaxis(solution, 3, 0)):
            out[i, :, :, :, :, w] = part.transpose(0, 1, 4, 3, 2)


def _slice_right_hand_sides(mats: list[np.ndarray], i: int, w: int, dtype: np.dtype) -> np.ndarray | None:
    """
    Returns the right-hand sides of the compound slice ``(i, w)`` from one-fermion arrays ``[q, o1, o2, o3, o4, w, v]``
    as the matrix ``[(o1, o2, v), (member, o4, o3)]`` in the slice dtype, or None without arrays.

    :param mats: The right-hand-side arrays, one per system.
    :param i: The momentum index.
    :param w: The bosonic frequency index.
    :param dtype: Data type of the slices.
    :return: The right-hand-side matrix, or None.
    """
    if not mats:
        return None
    blocks = [mat[i][:, :, :, :, w, :].transpose(0, 1, 4, 3, 2).reshape(-1, mat.shape[1] ** 2) for mat in mats]
    return np.concatenate(blocks, axis=1).astype(dtype, copy=False)


def _assembled_slices(
    mat: np.ndarray, buf: np.ndarray, pairs: np.ndarray
) -> Iterator[
    tuple[int, int, np.ndarray, Callable[[np.ndarray], tuple[bool, Callable[[np.ndarray], np.ndarray] | None]]]
]:
    """
    Walks the compound slices of an assembled two-fermion matrix ``[q, o1, o2, o3, o4, w, v, v']`` (compressed
    momenta, half niw range), momentum outermost, and yields ``(i, w, diag, fill)`` per slice: ``diag``
    ``[o1, o2, o3, o4, v]`` holds the slice's couplings at equal fermionic frequency, and ``fill(blocks)`` copies the
    slice over the solved orbital pairs ``pairs`` into the Fortran-order ``buf`` (addressed as in
    :func:`_pair_view`), writes ``blocks`` ``[v, p, p']`` onto its frequency diagonal and returns
    :func:`_is_complex_symmetric` of the buffer and None (no solve of its own, see :func:`_summed_slice_solver`).
    With every pair solved the slice, its own frequency diagonal included, is one strided copy and ``blocks`` are
    not read. ``fill(blocks, into)`` with a square Fortran-order buffer ``into`` over every orbital pair copies the
    whole slice there instead, in the same way, and returns :func:`_is_complex_symmetric` of ``into``.

    :param mat: The assembled matrix.
    :param buf: The square Fortran-order slice buffer over the solved pairs.
    :param pairs: Flat indices ``x * o + y`` of the solved orbital pairs.
    :return: An iterator over ``(i, w, diag, fill)``.
    """
    o, vn = mat.shape[1], mat.shape[-1]
    x, y = np.divmod(pairs, o)
    v = np.arange(vn)
    view = _pair_view(buf, pairs.size)
    for i in range(mat.shape[0]):
        for w in range(mat.shape[5]):
            src = mat[i, :, :, :, :, w]  # [o1, o2, o3, o4, v, v']

            def fill(blocks: np.ndarray, into: np.ndarray | None = None) -> tuple[bool, None]:
                """Copies the slice's solved pair blocks into the buffer, ``blocks`` on the frequency diagonal."""
                if into is not None or pairs.size == o * o:
                    target = buf if into is None else into
                    # [(o1,o2,v), (o4,o3,v')] in the block's own index order: one strided copy, diagonal included
                    whole = target.T.reshape(o, o, vn, o, o, vn).transpose(3, 4, 5, 0, 1, 2)
                    np.copyto(whole, src.transpose(0, 1, 4, 3, 2, 5))
                    return _is_complex_symmetric(target), None
                for r in range(pairs.size):
                    for c in range(pairs.size):
                        view[r, :, c, :] = src[x[r], y[r], y[c], x[c]]
                view[:, v, :, v] = blocks
                return _is_complex_symmetric(buf), None

            yield i, w, np.diagonal(src, axis1=4, axis2=5), fill


def _local_kernel_slices(
    diagonal: np.ndarray,
    kernel: LocalFourPoint,
    shift: LocalInteraction,
    scale: float,
    w_start: int,
    buf: np.ndarray,
    pairs: np.ndarray,
    whole: bool = False,
    involution: np.ndarray | None = None,
    grouped: bool = False,
    runs: list[tuple[int, int, int]] | None = None,
) -> Iterator[
    tuple[int, int, np.ndarray, Callable[[np.ndarray], tuple[bool, Callable[[np.ndarray], np.ndarray] | None]]]
]:
    r"""
    Walks the compound slices of :math:`M = D\,\delta_{\nu\nu'} + s K - s C` for the frequency-diagonal part
    ``diagonal`` :math:`D` ``[q, o1, o2, o3, o4, w, v]`` (compressed momenta, half niw range), bosonic frequency
    outermost, and yields ``(i, w, diag, fill)`` per slice like :func:`_assembled_slices` on the assembled matrix,
    bit for bit, without assembling more than one slice. The construction from the per-frequency buffer, the symmetry
    decision ``fill`` returns and the lower-triangle fill of symmetric slices are those described in
    :meth:`FourPoint.invert_with_local_kernel_and_sum_over_last_vn`, and so is, with an ``involution``, the
    permuted factorization of a slice that is complex-symmetric only with its orbital pairs permuted: ``fill`` then
    returns the slice's solve (see :func:`_refined_solve`), valid until the next ``fill``, which overwrites the
    factorization it reads. With ``grouped`` the same holds for the elimination over the pair groups of a slice
    that is not complex-symmetric (see :func:`_grouped_solve`), which takes precedence over the permuted
    factorization. With ``runs`` it walks only the slices of those runs, run by run, and builds the per-frequency
    buffer once per run; each slice comes out as in the walk over all slices. Without ``whole``,
    ``fill(blocks, into)`` with a square Fortran-order buffer ``into`` over every orbital pair writes the whole slice
    there instead, :math:`A` on the solved pairs, zero on the others and ``blocks`` over every pair on the frequency
    diagonal, and returns the symmetry decision the walk over every pair takes for that slice and no solve.

    :param diagonal: The frequency-diagonal part :math:`D`.
    :param kernel: The momentum-independent kernel :math:`K` on the fermionic box of ``diagonal``, from
        :math:`\omega = 0` on (half bosonic range) or on the full range: slice ``w`` reads it at the bosonic index
        ``w_start + w`` of its half range.
    :param shift: The frequency-independent shift :math:`C`.
    :param scale: The scalar :math:`s` both :math:`K` and :math:`C` are multiplied by.
    :param w_start: Bosonic index of the first frequency of ``diagonal``.
    :param buf: The square Fortran-order slice buffer over the solved pairs (addressed as in :func:`_pair_view`).
    :param pairs: Flat indices ``x * o + y`` of the solved orbital pairs.
    :param whole: Whether the consumer reads the whole slice without overwriting ``buf``: ``A`` is then built in
        ``buf`` itself, only the frequency diagonal is written per slice and no symmetry decision is taken (``fill``
        returns ``(False, None)``).
    :param involution: The orbital permutation :math:`\pi` (an index array, its own inverse) whose orbital-pair
        permutation may make the slices complex-symmetric, or None; read only for complex64 slices of at least
        ``_PERMUTED_ROWS_PER_PAIR`` times :math:`o^2` rows and without ``whole``, and ignored if it maps a solved
        orbital pair onto an eliminated one.
    :param grouped: Whether the consumer takes the solve ``fill`` returns for a slice that is not complex-symmetric
        and whose solved orbital pairs fall into more than one group (see :func:`_pair_groups`, found once per
        bosonic frequency); read only for complex64 slices of at least ``_GROUPED_ROWS_PER_PAIR`` rows per solved
        pair and without ``whole``.
    :param runs: The runs ``(w, i_start, i_stop)`` of bosonic index and momentum range whose slices ``(i, w)``,
        ``i_start <= i < i_stop``, are walked, or None for every slice.
    :return: An iterator over ``(i, w, diag, fill)``.
    """
    o, vn = diagonal.shape[1], diagonal.shape[-1]
    k_mat = kernel.mat[..., kernel.mat.shape[-3] // 2 :, :, :] if kernel.full_niw_range else kernel.mat
    k_mat = k_mat[..., w_start:, :, :]
    # s C in C's own dtype, as IHaveMat.scale computes it: a NumPy-float s would promote a plain C * s
    shift_scaled = np.multiply(shift.mat, scale, out=np.empty_like(shift.mat))
    view = _pair_view(buf, pairs.size)
    # a whole slice is read but never overwritten by its consumer, so A(w) is built straight into buf there
    a_buf = buf if whole else np.empty_like(buf, order="F")
    a_view = _pair_view(a_buf, pairs.size)
    x, y = np.divmod(pairs, o)
    v = np.arange(vn)
    tol = 4 * np.finfo(buf.dtype).eps
    k_diag = np.empty((o, o, o, o, vn), dtype=buf.dtype)
    perm, min_rows = None, _PERMUTED_ROWS_PER_PAIR * o * o
    if involution is not None and not whole and buf.dtype == np.complex64 and buf.shape[0] >= min_rows:
        position = np.full(o * o, -1)
        position[pairs] = np.arange(pairs.size)
        perm = position[involution[x] * o + involution[y]]
        perm = perm if np.all(perm >= 0) else None
    grouped = grouped and not whole and buf.dtype == np.complex64 and vn >= _GROUPED_ROWS_PER_PAIR
    coupled, groups = None, None
    if runs is None:  # a rank without momenta builds no buffer
        runs = [(w, 0, diagonal.shape[0]) for w in range(diagonal.shape[-2])] if diagonal.shape[0] else []

    for w, i_start, i_stop in runs:
        k_w = k_mat[:, :, :, :, w]  # [o1, o2, o3, o4, v, v']
        for r in range(pairs.size):
            for c in range(pairs.size):
                a_block = a_view[r, :, c, :]
                np.multiply(k_w[x[r], y[r], y[c], x[c]], scale, out=a_block)
                np.subtract(a_block, shift_scaled[x[r], y[r], y[c], x[c]], out=a_block)
        a_view[:, v, :, v] = 0  # the frequency diagonal is written per slice
        if not whole:
            a_max, a_asym = _abs_and_asymmetry_max(a_buf)
        if grouped:
            pattern = np.empty((pairs.size, pairs.size), dtype=bool)
            for c in range(pairs.size):  # which pair blocks of A hold a non-zero entry, one column pair at a time
                pattern[:, c] = a_buf[:, c * vn : (c + 1) * vn].any(axis=1).reshape(-1, vn).any(axis=1)
            if coupled is None or not np.array_equal(pattern, coupled):
                coupled, groups = pattern, _pair_groups(pattern)
        if perm is not None:  # the asymmetry of A P, laid out in the factorization buffer
            for c in range(pairs.size):
                np.copyto(buf[:, c * vn : (c + 1) * vn], a_buf[:, perm[c] * vn : (perm[c] + 1) * vn])
            p_asym = _abs_and_asymmetry_max(buf)[1]
        np.multiply(np.diagonal(k_w, axis1=4, axis2=5), scale, out=k_diag)
        for i in range(i_start, i_stop):

            def fill(
                blocks: np.ndarray, into: np.ndarray | None = None
            ) -> tuple[bool, Callable[[np.ndarray], np.ndarray] | None]:
                """Writes A or A P (lower triangle where symmetric) and the blocks; returns the decision and solve."""
                symmetric = False
                if not whole:
                    m_max = np.maximum(a_max, np.abs(blocks).max())
                    bound = tol * m_max
                    symmetric = np.maximum(a_asym, np.abs(blocks - blocks.transpose(0, 2, 1)).max()) <= bound
                    if into is not None:  # A over every pair, zero on the pairs without vertex, and the blocks
                        into_view = _pair_view(into, o * o)
                        into.fill(0)
                        for r in range(pairs.size):
                            for c in range(pairs.size):
                                into_view[pairs[r], :, pairs[c], :] = a_view[r, :, c, :]
                        into_view[:, v, :, v] = blocks
                        return symmetric, None
                    if not symmetric and groups is not None:
                        return False, _grouped_solve(buf, a_buf, blocks, groups, m_max)
                    if not symmetric and perm is not None:
                        blocks_p = blocks[:, :, perm]
                        # up to 16 times the bound: the refinement against M absorbs an asymmetry this small
                        if np.maximum(p_asym, np.abs(blocks_p - blocks_p.transpose(0, 2, 1)).max()) <= 16 * bound:
                            for c in range(pairs.size):  # the lower triangle of A P, column pair by column pair
                                cols = slice(perm[c] * vn, (perm[c] + 1) * vn)
                                np.copyto(buf[c * vn :, c * vn : (c + 1) * vn], a_buf[c * vn :, cols])
                            view[:, v, :, v] = blocks_p
                            return True, _refined_solve(buf, perm, a_buf, blocks, m_max)
                    if symmetric:
                        for a in range(0, buf.shape[0], 256):
                            np.copyto(buf[a:, a : a + 256], a_buf[a:, a : a + 256])
                    else:
                        np.copyto(buf, a_buf)
                view[:, v, :, v] = blocks
                return symmetric, None

            yield i, w, np.subtract(k_diag + diagonal[i, :, :, :, :, w], shift_scaled[..., None]), fill


@_subnormals_flushed()
def _solve_on_anti_diagonal(
    slices: Callable[
        [np.ndarray, np.ndarray],
        Iterator[
            tuple[int, int, np.ndarray, Callable[[np.ndarray], tuple[bool, Callable[[np.ndarray], np.ndarray] | None]]]
        ],
    ],
    src: np.ndarray,
    niv_band: int,
    w_start: int,
    beta: float,
    inactive_pairs: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Inverts compound slices :math:`M` only on the anti-diagonal :math:`\nu + \nu' = \omega` of the centered box of
    ``niv_band`` positive fermionic frequencies and sums the inverse over its first fermionic frequency on that box
    (see :meth:`FourPoint.invert_on_anti_diagonal`). ``slices(buf, pairs)`` yields ``(i, w, diag, fill)`` per slice
    (see :func:`_assembled_slices`) into the reused Fortran-order buffer ``buf`` over the solved orbital pairs
    ``pairs``; ``fill`` returns whether the filled buffer counts as complex-symmetric, which selects ``?sysv`` for
    the band columns on one side of the anti-diagonal or the Schur reduction onto the box, and no solve of its own
    (no generator here gets an orbital involution). With inactive orbital pairs, ``fill`` receives the
    frequency-diagonal blocks of the active pairs after their elimination, unless the multipliers
    :math:`M_{ii}^{-1} M_{ia}` or :math:`(M_{ai} M_{ii}^{-1})^{T}` would amplify the slice's rounding (see
    :func:`_amplifies_rounding`): such a slice is written whole into a new buffer (``fill(blocks, into)``) and its
    band solved as without inactive pairs. The slices are built and solved with subnormal numbers flushed to zero
    (see :func:`_subnormals_flushed`).

    :param slices: The slice generator, called once with ``(buf, pairs)``.
    :param src: The array the slices are built from, ``[q, o1, o2, o3, o4, w, v, ...]`` (compressed momenta, half
        niw range); it fixes the momenta, the band count, the frequencies and the dtype.
    :param niv_band: Number of positive fermionic frequencies of the centered box the band lives on.
    :param w_start: Bosonic index of the first frequency.
    :param beta: Inverse temperature :math:`\beta`.
    :param inactive_pairs: Flat indices ``x * o + y`` of the orbital pairs that couple only at equal fermionic
        frequency, or None.
    :return: The tuple ``(band, first_sum)`` of arrays ``[q, o1, o2, o3, o4, w, v, v']`` (zero off the band) and
        ``[q, o1, o2, o3, o4, w, v]`` on the box.
    """
    n_q, o, w_dim, vn, dtype = src.shape[0], src.shape[1], src.shape[5], src.shape[6], src.dtype
    nb2 = 2 * niv_band
    off = vn // 2 - niv_band
    inner = np.arange(off, off + nb2)
    outer = np.setdiff1d(np.arange(vn), inner)
    band = np.zeros((n_q, o, o, o, o, w_dim, nb2, nb2), dtype=dtype)
    first_sum = np.empty((n_q, o, o, o, o, w_dim, nb2), dtype=dtype)

    pairs, inactive, eliminate, index = _split_pairs(o, inactive_pairs)
    buf = np.empty((pairs.size * vn,) * 2, dtype=dtype, order="F")
    # sums over the first frequency per orbital pair, in the positions (pair, v) of the system over every pair
    selector = np.zeros((o * o, vn, o * o), dtype=dtype)
    selector[np.arange(o * o), :, np.arange(o * o)] = 1.0
    sysv, sysv_lwork = sp.linalg.get_lapack_funcs(("sysv", "sysv_lwork"), dtype=dtype)
    layouts = {}  # per pair count of a system: its rows on the box and off it, and the ?sysv workspace
    for n in {pairs.size, o * o}:
        rows = np.arange(n)[:, None] * vn
        layouts[n] = (rows + inner).reshape(-1), (rows + outer).reshape(-1), int(sysv_lwork(n * vn, lower=1)[0].real)

    if eliminate:
        act_sum, ina_sum = selector[pairs], np.zeros((vn, inactive.size, o * o), dtype=dtype)
        ina_sum[:, np.arange(inactive.size), inactive] = 1.0

    def solve_band(
        buf: np.ndarray, symmetric: bool, w_abs: int, rhs_sum: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns the band blocks of ``buf^-1`` and ``buf^-T @ rhs_sum`` on the box; ``buf`` is overwritten."""
        size = buf.shape[0]
        n_p = size // vn
        i_p, i_q, lwork = layouts[n_p]
        v2 = np.arange(off + w_abs, off + nb2)
        v1 = vn - 1 + w_abs - v2
        if symmetric:
            keep = v2 >= v1
            cols = (np.arange(n_p)[None, :] * vn + v2[keep][:, None]).reshape(-1)
            rhs = np.zeros((size, cols.size + o * o), dtype=dtype, order="F")
            rhs[cols, np.arange(cols.size)] = 1.0
            rhs[:, cols.size :] = rhs_sum.reshape(size, o * o)
            _, _, x, info = sysv(buf, rhs, lwork=lwork, lower=1, overwrite_a=1, overwrite_b=1)
            if info > 0:
                warnings.warn(f"Diagonal number {info} is exactly zero. Singular matrix.", LinAlgWarning)
            n_keep = int(keep.sum())
            half = x[:, : cols.size].reshape(n_p, vn, n_keep, n_p)[:, v1[keep], np.arange(n_keep)]
            blocks = np.empty((v2.size, n_p, n_p), dtype=dtype)
            blocks[keep] = half.transpose(1, 0, 2)
            # the other side of the anti-diagonal follows from X = X^T: the mirror of (v1, v2) is row v1 - v2[0]
            blocks[~keep] = blocks[v1[~keep] - v2[0]].transpose(0, 2, 1)
            return blocks, v1, v2, x[:, cols.size :].reshape(n_p, vn, o * o)[:, inner]
        lu_qq = sp.linalg.lu_factor(np.asfortranarray(buf[np.ix_(i_q, i_q)]), overwrite_a=True, check_finite=False)
        w_qp = sp.linalg.lu_solve(lu_qq, buf[np.ix_(i_q, i_p)], check_finite=False)
        del lu_qq
        schur = np.asfortranarray(buf[np.ix_(i_p, i_p)] - buf[np.ix_(i_p, i_q)] @ w_qp)
        lu_s = sp.linalg.lu_factor(schur, overwrite_a=True, check_finite=False)
        cols = (np.arange(n_p)[None, :] * nb2 + (v2 - off)[:, None]).reshape(-1)
        rhs = np.zeros((n_p * nb2, cols.size), dtype=dtype, order="F")
        rhs[cols, np.arange(cols.size)] = 1.0
        x = sp.linalg.lu_solve(lu_s, rhs, check_finite=False).reshape(n_p, nb2, v2.size, n_p)
        blocks = x[:, v1 - off, np.arange(v2.size)].transpose(1, 0, 2)
        # (M^-T rhs)_P = S^-T (rhs_P - W^T rhs_Q) with W = M_QQ^-1 M_QP
        rhs_t = rhs_sum.reshape(size, o * o)
        rhs_t = rhs_t[i_p] - w_qp.T @ rhs_t[i_q]
        y_box = sp.linalg.lu_solve(lu_s, rhs_t, trans=1, check_finite=False).reshape(n_p, nb2, o * o)
        return blocks, v1, v2, y_box

    for i, w, diag, fill in slices(buf, pairs):
        whole = not eliminate
        if eliminate:
            d_ii, d_ia, d_ai, d_aa = _pair_blocks(diag, index)
            d_ii_t = d_ii.transpose(0, 2, 1)
            h_ia = np.linalg.solve(d_ii, d_ia)  # M_ii^-1 M_ia per v
            g_t = np.linalg.solve(d_ii_t, d_ai.transpose(0, 2, 1))  # (M_ai M_ii^-1)^T per v
            whole = _amplifies_rounding(h_ia, g_t)
        if whole:
            into = np.empty((o * o * vn,) * 2, dtype=dtype, order="F") if eliminate else None
            symmetric, _ = fill(_diagonal_blocks(diag), into)
            blocks, v1, v2, y_box = solve_band(buf if into is None else into, symmetric, w_start + w, selector)
        else:
            symmetric, _ = fill(d_aa - d_ai @ h_ia)
            # the first-frequency sums solve with M^T, whose blocks are M_aa^T, M_ia^T, M_ai^T and M_ii^T
            y_ina = np.linalg.solve(d_ii_t, ina_sum)
            rhs_sum = act_sum - (d_ia.transpose(0, 2, 1) @ y_ina).transpose(1, 0, 2)
            blocks_a, v1, v2, y_act = solve_band(buf, symmetric, w_start + w, rhs_sum)
            g_ai = g_t.transpose(0, 2, 1)
            j = np.arange(v2.size)[:, None, None]
            blocks = np.empty((v2.size, o * o, o * o), dtype=dtype)
            blocks[j, pairs[:, None], pairs] = blocks_a
            blocks[j, pairs[:, None], inactive] = -blocks_a @ g_ai[v2]
            blocks[j, inactive[:, None], pairs] = -h_ia[v1] @ blocks_a
            x_ii = h_ia[v1] @ blocks_a @ g_ai[v2]
            same = v1 == v2
            x_ii[same] += np.linalg.inv(d_ii[v1[same]])
            blocks[j, inactive[:, None], inactive] = x_ii
            y_box = np.empty((o * o, nb2, o * o), dtype=dtype)
            y_box[pairs] = y_act
            y_box[inactive] = (y_ina[inner] - g_t[inner] @ y_act.transpose(1, 0, 2)).transpose(1, 0, 2)
        # blocks [j, (o1 o2), (o4 o3)] -> band[o1, o2, o3, o4, v1_j - off, v2_j - off]
        band[i, :, :, :, :, w][..., v1 - off, v2 - off] = blocks.reshape(-1, o, o, o, o).transpose(1, 2, 4, 3, 0)
        # y_box [(b a), v, (1 2)] -> first_sum[1, 2, a, b, v]
        first_sum[i, :, :, :, :, w] = y_box.reshape(o, o, nb2, o, o).transpose(3, 4, 1, 0, 2)

    first_sum /= beta
    return band, first_sum


class FourPoint(IAmNonLocal, LocalFourPoint):
    """
    A non-local four-point object in a given channel, carrying one momentum dimension, four orbital dimensions and
    a variable number of bosonic and fermionic frequency dimensions. Calculations on these objects are the
    bottleneck of the DGA algorithm, so they have to stay fast and memory-lean.
    """

    def __init__(
        self,
        mat: np.ndarray,
        channel: SpinChannel = SpinChannel.NONE,
        nq: tuple[int, int, int] = (1, 1, 1),
        num_wn_dimensions: int = 1,
        num_vn_dimensions: int = 2,
        full_niw_range: bool = True,
        full_niv_range: bool = True,
        has_compressed_q_dimension: bool = False,
        frequency_notation: FrequencyNotation = FrequencyNotation.PH,
    ):
        r"""
        Initializes the momentum-dependent four-point object from an array and its channel/momentum/frequency metadata.

        :param mat: Underlying array with one momentum axis (compressed or not), four orbital axes, then frequency axes.
        :param channel: Spin channel of the object (see :class:`SpinChannel`).
        :param nq: Number of momenta per spatial direction ``(nx, ny, nz)``.
        :param num_wn_dimensions: Number of bosonic frequency axes (0 or 1).
        :param num_vn_dimensions: Number of fermionic frequency axes (0, 1 or 2).
        :param full_niw_range: Whether the object spans the full (signed) bosonic range or only :math:`\omega \geq 0`.
        :param full_niv_range: Whether the object spans the full (signed) fermionic range or only :math:`\nu \geq 0`.
        :param has_compressed_q_dimension: Whether the momentum is stored as a single compressed axis ``[q, ...]``
            (True) or as three separate axes ``[qx, qy, qz, ...]`` (False).
        :param frequency_notation: Frequency convention (see :class:`FrequencyNotation`).
        """
        LocalFourPoint.__init__(
            self,
            mat,
            channel,
            num_wn_dimensions,
            num_vn_dimensions,
            full_niw_range,
            full_niv_range,
            frequency_notation,
        )
        IAmNonLocal.__init__(self, mat, nq, has_compressed_q_dimension)

    def __add__(self, other) -> "FourPoint":
        """
        Operator form of :meth:`add` (``A + B``). See :meth:`add`.
        """
        return self.add(other)

    def __radd__(self, other) -> "FourPoint":
        """
        Reflected operator form of :meth:`add` (``B + A``). See :meth:`add`.
        """
        return self.add(other)

    def __sub__(self, other) -> "FourPoint":
        """
        Operator form of :meth:`sub` (``A - B``). See :meth:`sub`.
        """
        return self.sub(other)

    def __rsub__(self, other) -> "FourPoint":
        """
        Reflected operator form of :meth:`sub` (``B - A``), returning ``-(A - B)``. See :meth:`sub`.
        """
        return self.sub(other).scale(-1.0)

    def __mul__(self, other) -> "FourPoint":
        """
        Operator form of :meth:`mul` (``A * B``). See :meth:`mul` for the (element-wise, not matrix) semantics.
        """
        return self.mul(other)

    def __rmul__(self, other) -> "FourPoint":
        """
        Reflected operator form of :meth:`mul` (``B * A``). See :meth:`mul`.
        """
        return self.mul(other)

    def __matmul__(self, other) -> "FourPoint":
        """
        Operator form of :meth:`matmul` with ``self`` on the left (``A @ B``). See :meth:`matmul`.
        """
        return self.matmul(other, left_hand_side=True)

    def __rmatmul__(self, other) -> "FourPoint":
        """
        Operator form of :meth:`matmul` with ``self`` on the right (``B @ A``). See :meth:`matmul`.
        """
        return self.matmul(other, left_hand_side=False)

    def __invert__(self):
        """
        Operator form of :meth:`invert` (``~A``). See :meth:`invert`.
        """
        return self.invert()

    def __pow__(self, power, modulo=None) -> "FourPoint":
        """
        Operator form of :meth:`pow` (``A ** n``). See :meth:`pow`.
        """
        return self.pow(power)

    def sum_over_vn(self, beta: float, axis: tuple = (-1,), copy: bool = True) -> "FourPoint":
        r"""
        Sums over the given fermionic frequency axes and applies the Matsubara prefactor :math:`1/\beta^{n}` (with
        :math:`n` the number of summed axes). The in-place branch frees the old array before allocating the result to
        cap peak memory.

        :param beta: Inverse temperature :math:`\beta`.
        :param axis: Fermionic axes to sum over (negative indices into the frequency tail).
        :param copy: If True, operate on and return a deep copy; if False, mutate and return ``self`` in place.
        :return: A :class:`FourPoint` with the summed axes removed and ``num_vn_dimensions`` reduced accordingly.
        :raises ValueError: If more axes are requested than the object has fermionic frequency dimensions.
        """
        if len(axis) > self.num_vn_dimensions:
            raise ValueError(f"Cannot sum over more fermionic axes than available in {self.current_shape}.")

        if not copy:
            summed = np.sum(self.mat, axis=axis)
            summed *= 1.0 / beta ** len(axis)  # in-place scale avoids a second full-size temporary
            self.mat = None
            gc.collect()
            self.mat = summed
            self._num_vn_dimensions -= len(axis)
            self.update_original_shape()
            return self

        copy_mat = np.sum(self.mat, axis=axis)
        copy_mat *= 1.0 / beta ** len(axis)  # in-place scale avoids a second full-size temporary

        self.update_original_shape()
        return FourPoint(
            copy_mat,
            self.channel,
            self.nq,
            self.num_wn_dimensions,
            self.num_vn_dimensions - len(axis),
            self.full_niw_range,
            self.full_niv_range,
            self.has_compressed_q_dimension,
            self.frequency_notation,
        )

    def sum_over_orbitals(self, orbital_contraction: str = "abcd->ad") -> "FourPoint":
        """
        Sums over orbital indices according to an einsum-style contraction on the four orbital axes (the leading
        momentum axis and trailing frequency axes are preserved automatically). Mutates ``self`` in place.

        :param orbital_contraction: Contraction of the form ``"abcd->..."`` whose target side is a subset of ``abcd``.
        :return: ``self``, with the summed orbital axes removed.
        :raises ValueError: If the left side does not have four orbitals or the right side has more indices than the left.
        """
        split = orbital_contraction.split("->")
        if len(split[0]) != 4 or len(split[1]) > len(split[0]):
            raise ValueError("Invalid orbital contraction.")

        permutation = (
            f"i{split[0]}...->i{split[1]}..."
            if self.has_compressed_q_dimension
            else f"ijk{split[0]}...->ijk{split[1]}..."
        )

        self.mat = np.einsum(permutation, self.mat)
        diff = len(split[0]) - len(split[1])
        self.update_original_shape()
        self._num_orbital_dimensions -= diff
        return self

    def to_compound_indices(self) -> "FourPoint":
        r"""
        Converts the indices of the FourPoint object :math:`F^{\omega\nu\nu'}_{1234}` to compound indices :math:`F^{\omega}_{c_1, c_2}`
        by transposing the object to [q, w, o1, o2, v, o4, o3, v'] (if the object has any fermionic frequency dimension,
        otherwise the compound indices are built from orbital dimensions only) and grouping {o1, o2, v} and {o4, o3, v'}
        to the new compound index. Always returns the object with a compressed momentum dimension and in the same niw
        range as the original object.

        :return: ``self`` with shape ``[q, w, c1, c2]`` (compound indices, compressed momentum).
        :raises NotImplementedError: If the frequency notation is neither ph nor pp.
        """
        if self.frequency_notation == FrequencyNotation.PH:
            return self._to_compound_indices_ph()
        elif self.frequency_notation == FrequencyNotation.PP:
            return self._to_compound_indices_pp()
        else:
            raise NotImplementedError(
                f"Frequency notation {self.frequency_notation} not supported for transformation to "
                f"compound indices."
            )

    def _to_compound_indices_ph(self) -> "FourPoint":
        """
        Converts the indices of the FourPoint object in the ph notation to compound indices (see
        :meth:`to_compound_indices`).

        :return: ``self`` in compound-index layout with compressed momentum.
        :raises ValueError: If the object has no bosonic frequency dimension but not exactly two fermionic ones.
        """
        if len(self.current_shape) == 4:  # [q, w, x1, x2]
            return self

        if not self.has_compressed_q_dimension:
            self.compress_q_dimension()

        self.update_original_shape()

        if (
            self.num_wn_dimensions == 0  # [q, o1, o2, o3, o4, v, vp]
        ):  # special case for objects without any bosonic frequency dimension (such as the pairing vertex)
            if self.num_vn_dimensions != 2:
                raise ValueError(
                    "Object must have 2 fermionic frequency dimensions if it does not have any w dimension."
                )
            self.mat = self.mat.reshape(self.nq_tot, self.n_bands**2 * 2 * self.niv, self.n_bands**2 * 2 * self.niv)
            return self

        w_dim = self.current_shape[5]
        if self.num_vn_dimensions == 0:  # [q, o1, o2, o3, o4, w]
            self.mat = self.mat.transpose(0, 5, 1, 2, 4, 3).reshape(
                self.nq_tot, w_dim, self.n_bands**2, self.n_bands**2
            )  # reshaping to [q,w,o1,o2,o4,o3] and then collecting {o1,o2} and {o4,o3} into two indices
            return self

        if self.num_vn_dimensions == 1:  # [q, o1, o2, o3, o4, w, v]
            self.extend_vn_to_diagonal()

        # [q, o1, o2, o3, o4, w, v, vp]
        self.mat = self.mat.transpose(0, 5, 1, 2, 6, 4, 3, 7).reshape(
            self.nq_tot, w_dim, self.n_bands**2 * 2 * self.niv, self.n_bands**2 * 2 * self.niv
        )  # reshaping to [q,w,o1,o2,v,o4,o3,vp] and then collecting {o1,o2,v} and {o4,o3,vp} into two indices

        return self

    def _to_compound_indices_pp(self) -> "FourPoint":
        """
        Converts the indices of the FourPoint object in the pp notation to compound indices. The difference to the ph
        case is that the orbital indices are permuted first, since the ordering of pp quantities is not "1234" but
        rather "1324".

        :return: ``self`` in compound-index layout.
        """
        if len(self.current_shape) == 3 + self.num_wn_dimensions:  # [q, w, x1, x2] or [q, x1, x2]
            return self

        return self.permute_orbitals("abcd->acbd", copy=False)._to_compound_indices_ph()

    def to_full_indices(self, shape: tuple = None) -> "FourPoint":
        """
        Converts an object stored with compound indices to an object that has unraveled momentum,
        orbital and frequency axes. Always returns the object with a compressed momentum dimension. This is the inverse
        transformation of :meth:`to_compound_indices`. Will make use of the ``original_shape`` the object was
        created or last modified with. If the ``original_shape`` is not set or is hard to obtain, the ``shape``
        argument can be used to specify the original shape of the object.

        :param shape: Optional override for the stored ``original_shape`` used to unravel the compound axes.
        :return: ``self`` with unraveled orbital and frequency axes (compressed momentum).
        :raises NotImplementedError: If the frequency notation is neither ph nor pp.
        """
        if self.frequency_notation == FrequencyNotation.PH:
            return self._to_full_indices_ph(shape)
        elif self.frequency_notation == FrequencyNotation.PP:
            return self._to_full_indices_pp(shape)
        else:
            raise NotImplementedError(
                f"Frequency notation {self.frequency_notation} not supported for transformation to full indices."
            )

    def _to_full_indices_ph(self, shape: tuple = None) -> "FourPoint":
        """
        Converts the indices of the FourPoint object in the ph notation back to full indices (see
        :meth:`to_full_indices`).

        :param shape: Optional override for the stored ``original_shape``.
        :return: ``self`` with unraveled orbital and frequency axes.
        :raises ValueError: If the current shape is not a compound-index layout, or there is no bosonic frequency axis.
        """
        if (
            len(self.current_shape) == 1 + self.num_orbital_dimensions + self.num_wn_dimensions + self.num_vn_dimensions
            and self.has_compressed_q_dimension
        ):
            return self
        elif (
            len(self.current_shape) == 3 + self.num_orbital_dimensions + self.num_wn_dimensions + self.num_vn_dimensions
            and not self.has_compressed_q_dimension
        ):
            return self

        if (len(self.current_shape) != 4 and self.has_compressed_q_dimension) or (
            len(self.current_shape) != 6 and not self.has_compressed_q_dimension
        ):  # (q,w,x1,x2) or (qx,qy,qz,w,x1,x2)
            raise ValueError(f"Converting to full indices with shape {self.current_shape} not supported.")

        if self.num_wn_dimensions != 1:
            raise ValueError("Number of bosonic frequency dimensions must be 1.")

        self.original_shape = shape if shape is not None else self.original_shape
        w_dim = self.original_shape[5] if self.has_compressed_q_dimension else self.original_shape[7]

        if self.num_vn_dimensions == 0:  # original was [q,o1,o2,o4,o3,w]
            self.mat = self.mat.reshape(
                (self.nq_tot,) + (w_dim,) + (self.n_bands,) * self.num_orbital_dimensions
            ).transpose(0, 2, 3, 5, 4, 1)
            self._has_compressed_q_dimension = True
            return self

        compound_index_shape = (self.n_bands, self.n_bands, 2 * self.niv)

        # original was [q,o1,o2,o4,o3,w,v,v']
        self.mat = self.mat.reshape((self.nq_tot,) + (w_dim,) + compound_index_shape * 2).transpose(
            0, 2, 3, 6, 5, 1, 4, 7
        )

        if self.num_vn_dimensions == 1:  # original was [q,o1,o2,o4,o3,w,v]
            # ``.copy()`` since ``diagonal`` returns a read-only view that also keeps the larger parent alive.
            self.mat = self.mat.diagonal(axis1=-2, axis2=-1).copy()
        return self

    def _to_full_indices_pp(self, shape: tuple = None) -> "FourPoint":
        """
        Converts the indices of the FourPoint object in the pp notation back to full indices. The difference to the ph
        case is that the orbital indices are permuted back, since the ordering of pp quantities is not "1234" but
        rather "1324".

        :param shape: Optional override for the stored ``original_shape``.
        :return: ``self`` with unraveled orbital and frequency axes.
        """
        return self._to_full_indices_ph(shape).permute_orbitals("abcd->acbd", copy=False)

    def permute_orbitals(self, permutation: str = "abcd->abcd", copy: bool = True) -> "FourPoint":
        """
        Permutes the four orbital axes according to an einsum-style string (the momentum and frequency axes are kept
        fixed). Summing over orbitals is not allowed (both sides must list all four orbitals).

        :param permutation: A permutation of the form ``"abcd->..."`` using exactly the four orbital labels.
        :param copy: If True, operate on and return a deep copy; if False, mutate and return ``self`` in place.
        :return: The orbital-permuted :class:`FourPoint` (``self`` unchanged if the permutation is the identity).
        :raises ValueError: If the permutation is malformed or does not list all four orbitals on both sides.
        """
        split = permutation.split("->")
        if len(split) != 2 or len(split[0]) != 4 or len(split[1]) != 4:
            raise ValueError("Invalid permutation.")

        if split[0] == split[1]:
            return self

        if copy:
            return self.copy().permute_orbitals(permutation, copy=False)

        permutation = (
            f"i{split[0]}...->i{split[1]}..."
            if self.has_compressed_q_dimension
            else f"ijk{split[0]}...->ijk{split[1]}..."
        )
        self.mat = np.einsum(permutation, self.mat, optimize=True)
        return self

    def map_to_full_bz(self, k_grid: KGrid, nq: tuple = None, out: np.ndarray | None = None, rows: slice | None = None):
        """
        Unfolds the object from the irreducible BZ to the full BZ using the grid's symmetry index map (see
        :meth:`IAmNonLocal._map_to_full_bz`), with four orbital dimensions.

        :param k_grid: The :class:`KGrid` providing the irreducible-to-full BZ index mapping.
        :param nq: Optional number of momenta per direction for the unfolded grid; defaults to the object's ``nq``.
        :param out: Optional C-contiguous array of the unfolded shape and the object's dtype that receives the result
            instead of a fresh allocation; it must not overlap the object's array, and its content is overwritten.
        :param rows: A slice of the full-BZ momenta, the only rows of the result written; ``None`` for every row.
        :return: ``self`` defined on the full BZ.
        """
        return self._map_to_full_bz(k_grid, 4, nq, out, rows)

    def add(self, other, copy: bool = True) -> "FourPoint":
        """
        Adds ``other`` to this object (operator ``+``); see :meth:`_add` for the accepted operands and the niw-range
        handling.

        :param other: A :class:`FourPoint`, :class:`LocalFourPoint`, :class:`Interaction`, :class:`LocalInteraction`,
            numpy array, or number.
        :param copy: If True (default), return a new :class:`FourPoint`; if False, accumulate into ``self`` in place and
            return ``self`` (only supported when ``other`` is a conforming :class:`FourPoint`, see :meth:`_add`).
        :return: A new :class:`FourPoint` holding the sum (or ``self`` when ``copy=False``).
        """
        return self._add(other, copy=copy)

    def _add(self, other, subtract: bool = False, copy: bool = True) -> "FourPoint":
        """
        Adds a FourPoint, LocalFourPoint, Interaction or LocalInteraction object (or a numpy array, float, int or
        complex number) to this one. How the vertices are added depends on their frequency and momentum dimensions.
        Full-range operands are read through views of their half niw range and are left unchanged (``copy=False``
        converts ``self`` to the half niw range in place); the result stays in the half niw range to save memory.

        :param other: A :class:`FourPoint`, :class:`LocalFourPoint`, :class:`Interaction`, :class:`LocalInteraction`,
            numpy array, or number. Local operands are broadcast over the momentum axis, and an operand without
            fermionic frequency dimensions over the fermionic frequencies of the other.
        :param subtract: If True, subtract ``other`` instead of adding it (used by :meth:`sub` to avoid a negated copy).
        :param copy: If True (default), return a new :class:`FourPoint`; if False, accumulate the result into
            ``self.mat`` in place and return ``self`` (no out-of-place result block). The in-place branch is
            supported between two :class:`FourPoint` objects whose fermionic frequency dimensions already match (it
            refuses to diagonally extend ``self``) - the self-energy-kernel accumulation case in
            :mod:`dgamore.nonlocal_sde` - and for (:class:`LocalInteraction`/:class:`Interaction`) operands, which
            broadcast-accumulate without a full-size result block (e.g. a shift subtracted from an assembled matrix).
        :return: A new :class:`FourPoint` (in the half niw range for the vertex-vertex case), or ``self`` when
            ``copy=False``.
        :raises ValueError: If ``other`` has an unsupported type, or ``copy=False`` would have to diagonally extend
            ``self`` or broadcast an operand without fermionic frequency dimensions.
        :raises NotImplementedError: If ``copy=False`` and ``other`` is not a :class:`FourPoint`.
        """
        if not isinstance(
            other, (FourPoint, LocalFourPoint, Interaction, LocalInteraction, np.ndarray, float, int, complex)
        ):
            raise ValueError(f"Operations '+/-' for {type(self)} and {type(other)} not supported.")

        op = np.subtract if subtract else np.add

        if not copy and not isinstance(other, (FourPoint, LocalFourPoint, Interaction, LocalInteraction)):
            raise NotImplementedError(
                "In-place addition/subtraction (copy=False) is only supported for (Local)FourPoint or "
                "(Local)Interaction operands."
            )

        if isinstance(other, (np.ndarray, float, int, complex)):
            return FourPoint(
                op(self.mat, other),
                self.channel,
                self.nq,
                self.num_wn_dimensions,
                self.num_vn_dimensions,
                self.full_niw_range,
                self.full_niv_range,
                self.has_compressed_q_dimension,
                self.frequency_notation,
            )

        channel = self.channel if self.channel != SpinChannel.NONE else other.channel

        if isinstance(other, (Interaction, LocalInteraction)):
            self.compress_q_dimension()

            other_mat = other.mat[None, ...] if not isinstance(other, Interaction) else other.compress_q_dimension().mat
            other_mat = other_mat.reshape(other.mat.shape + (1,) * (self.num_wn_dimensions + self.num_vn_dimensions))
            if not copy:
                # broadcast-accumulate the (small) interaction into self in place: no full-size result block
                op(self.mat, other_mat, out=self.mat)
                self.channel = channel
                return self
            return FourPoint(
                op(self.mat, other_mat),
                channel,
                self.nq,
                self.num_wn_dimensions,
                self.num_vn_dimensions,
                self.full_niw_range,
                self.full_niv_range,
                self.has_compressed_q_dimension,
                self.frequency_notation,
            )

        num_vn = max(self.num_vn_dimensions, other.num_vn_dimensions)
        vn_broadcast = num_vn > 0 and 0 in (self.num_vn_dimensions, other.num_vn_dimensions)
        if vn_broadcast and not copy:
            raise ValueError(
                "In-place addition/subtraction (copy=False) is not supported when a fermionic axis has to be "
                "broadcast (an operand without fermionic frequency dimensions)."
            )

        # full-range operands are read through views of their w >= 0 halves, so they are neither changed nor rebuilt
        half = self._half_niw_view()
        if copy and half is not self:
            return half._add(other, subtract)
        self.to_half_niw_range()
        other = other._half_niw_view()

        if vn_broadcast:
            if isinstance(other, FourPoint):
                other = self._align_q_dimensions_for_operations(other)
                other_mat = other.mat
            else:
                other_mat = (
                    other.mat[None, ...] if self.has_compressed_q_dimension else other.mat[None, None, None, ...]
                )
            # the operand without fermionic axes is added at every fermionic frequency of the other one
            vn_axes = tuple(range(-num_vn, 0))
            self_mat = np.expand_dims(self.mat, vn_axes) if self.num_vn_dimensions == 0 else self.mat
            other_mat = np.expand_dims(other_mat, vn_axes) if other.num_vn_dimensions == 0 else other_mat
            return FourPoint(
                op(self_mat, other_mat),
                channel,
                self.nq,
                self.num_wn_dimensions,
                num_vn,
                False,
                (other if self.num_vn_dimensions == 0 else self).full_niv_range,
                self.has_compressed_q_dimension,
                self.frequency_notation,
            )

        if not isinstance(other, FourPoint):
            # if other is LocalFourPoint
            other, self_extended, other_extended = self._align_frequency_dimensions_for_operation(other)
            other_mat = other.mat[None, ...] if self.has_compressed_q_dimension else other.mat[None, None, None, ...]

            if not copy:
                if self_extended:
                    raise ValueError(
                        "In-place addition/subtraction (copy=False) cannot diagonally extend 'self'; both operands "
                        "must have the same number of fermionic frequency dimensions."
                    )
                # broadcast-accumulate the momentum-independent operand into self in place
                op(self.mat, other_mat, out=self.mat)
                self.channel = channel
                self._full_niw_range = False
                self.update_original_shape()
                self._revert_frequency_dimensions_after_operation(other, other_extended, False)
                return self

            result = FourPoint(
                op(self.mat, other_mat),
                channel,
                self.nq,
                self.num_wn_dimensions,
                max(self.num_vn_dimensions, other.num_vn_dimensions),
                False,
                self.full_niv_range,
                self.has_compressed_q_dimension,
                self.frequency_notation,
            )

            other = self._revert_frequency_dimensions_after_operation(other, other_extended, self_extended)
            return result

        other = self._align_q_dimensions_for_operations(other)
        other, self_extended, other_extended = self._align_frequency_dimensions_for_operation(other)

        if not copy:
            if self_extended:
                raise ValueError(
                    "In-place addition/subtraction (copy=False) cannot diagonally extend 'self'; both operands "
                    "must have the same number of fermionic frequency dimensions."
                )
            # accumulate into self in place: no out-of-place result block (and the caller folds any scalar prefactor
            # via FourPoint.scale, so no negated/scaled copy of ``other`` either).
            op(self.mat, other.mat, out=self.mat)
            self.channel = channel
            self._full_niw_range = False
            self.update_original_shape()
            self._revert_frequency_dimensions_after_operation(other, other_extended, False)
            return self

        result = FourPoint(
            op(self.mat, other.mat),
            channel,
            self.nq,
            self.num_wn_dimensions,
            self.num_vn_dimensions,
            False,
            self.full_niv_range,
            self.has_compressed_q_dimension,
            self.frequency_notation,
        )

        other = self._revert_frequency_dimensions_after_operation(other, other_extended, self_extended)
        return result

    def sub(self, other, copy: bool = True) -> "FourPoint":
        """
        Subtracts a FourPoint, LocalFourPoint, Interaction or LocalInteraction object (or a numpy array, float, int
        or complex number) from this one. How the vertices are subtracted depends on their frequency and momentum
        dimensions. Full-range operands are read through views of their half niw range and are left unchanged
        (``copy=False`` converts ``self`` to the half niw range in place); the result stays in the half niw range to
        save memory.

        :param other: A :class:`FourPoint`, :class:`LocalFourPoint`, :class:`Interaction`, :class:`LocalInteraction`,
            numpy array, or number.
        :param copy: If True (default), return a new :class:`FourPoint`; if False, subtract into ``self`` in place
            and return ``self`` (only supported when ``other`` is a conforming :class:`FourPoint`, see :meth:`_add`).
        :return: The difference, implemented as ``self._add(other, subtract=True)`` (see :meth:`_add`), or ``self``
            when ``copy=False``.
        :raises ValueError: Propagated from :meth:`_add` for unsupported operands.
        """
        return self._add(other, subtract=True, copy=copy)

    def mul(self, other) -> "FourPoint":
        r"""
        Multiplies the object by a scalar/array (element-wise) or by another :class:`FourPoint`. Note this is **not**
        a matrix product (see :meth:`matmul`): for two four-point operands, each with a single fermionic frequency,
        it forms :math:`\sum_{ab} A^{\mathrm{q}\nu}_{12ab} \, B^{\mathrm{q}\nu'}_{ba34} =
        C^{\mathrm{q}\nu\nu'}_{1234}`, contracting the inner orbitals while keeping both fermionic frequencies as
        separate axes. This product builds the full vertex, see Eq. (3.139) in my thesis. Returns the object in the
        half niw range; full-range operands are read through views of their half niw range and are left unchanged.

        :param other: A number, numpy array, or :class:`FourPoint`.
        :return: A new :class:`FourPoint` (in the half niw range for the four-point case).
        :raises ValueError: If ``other`` has an unsupported type, or either four-point operand does not have exactly
            one fermionic frequency dimension.
        """
        if not isinstance(other, (int, float, complex, np.ndarray, FourPoint)):
            raise ValueError("Multiplication only supported with numbers, numpy arrays or FourPoint objects.")

        if not isinstance(other, FourPoint):
            copy = self.copy()
            copy.mat *= other
            return copy

        if self.num_vn_dimensions != 1 or other.num_vn_dimensions != 1:
            raise ValueError("Both objects must have only one fermionic frequency dimension.")

        # full-range operands are read through views of their w >= 0 halves, so they are neither changed nor rebuilt
        result_mat = self._half_niw_view().times("qabcdwv,qdcefwp->qabefwvp", other._half_niw_view())
        return FourPoint(result_mat, self.channel, self.nq, 1, 2, False, True, True, self.frequency_notation)

    def matmul(self, other, left_hand_side: bool = True, copy: bool = True, per_wn: bool = False) -> "FourPoint":
        """
        Matrix-multiplies this object with a FourPoint, LocalFourPoint, Interaction or LocalInteraction operand. How
        the product is wired depends on the frequency and momentum dimensions of the two operands. einsum is
        essential for memory here: a plain matrix multiplication in compound index space would build large
        intermediates whenever one of the operands has fewer than two fermionic frequency dimensions. The result
        comes back in half its niw range to save memory. Full-range operands are read through views of their half niw
        range and are left unchanged (``copy=False`` converts ``self`` to the half niw range in place).

        :param other: A :class:`FourPoint`, :class:`LocalFourPoint`, :class:`Interaction`, or :class:`LocalInteraction`.
            Local operands are broadcast over the momentum axis.
        :param left_hand_side: If True, compute ``self @ other``; if False, compute ``other @ self``.
        :param copy: If True, return the product as a new object; if False, write it into this object's array in place
            and return ``self`` (only for an interaction or an operand with fewer than two fermionic frequency axes
            whose product has this object's shape).
        :param per_wn: Whether a product with an interaction operand takes the bosonic frequency as a batch index,
            the interaction broadcast over it: each frequency's product then is its own matrix product and does not
            depend on the other frequencies the object holds (one band multiplies elementwise and needs no batch
            index). Products with the other operand types treat the bosonic frequency as a batch index already and
            ignore it.
        :return: A new :class:`FourPoint` (or ``self``) in the half bosonic frequency range, carrying the non-NONE
            channel and the :attr:`~dgamore.n_point_base.IHaveChannel.frequency_notation` of ``self``. All branches
            contract in the compound space of that notation (ph: rows {1,2,v}, cols {4,3,v'}; pp: rows {1,3,v}, cols
            {4,2,v'}; see :meth:`to_compound_indices`).
        :raises ValueError: If ``other`` has an unsupported type, if the operands' frequency notations differ, or if
            ``copy=False`` asks for a product of another shape than this object's.
        """
        if not isinstance(other, (FourPoint, LocalFourPoint, Interaction, LocalInteraction)):
            raise ValueError(f"Multiplication {type(self)} @ {type(other)} not supported.")

        if isinstance(other, LocalFourPoint) and other.frequency_notation != self.frequency_notation:
            raise ValueError("Cannot multiply two objects with different frequency notations.")

        channel = self.channel if self.channel != SpinChannel.NONE else other.channel

        if isinstance(other, (LocalInteraction, Interaction)):
            is_local = not isinstance(other, Interaction)
            q_prefix = "" if is_local else "q"

            self.compress_q_dimension()

            left_orbs, right_orbs, final_orbs = (
                ("abij", "jief", "abef")
                if self.frequency_notation == FrequencyNotation.PH
                else ("afce", "ebfd", "abcd")
            )
            suffix = {0: "w", 1: "wv", 2: "wvp"}.get(self.num_vn_dimensions, "")
            # one band multiplies elementwise, so its frequencies keep their bits without the batch index
            batch_w = "w" if per_wn and self.num_wn_dimensions == 1 and self.n_bands > 1 else ""
            einsum_str = (
                f"q{left_orbs}{suffix},{q_prefix}{right_orbs}{batch_w}->q{final_orbs}{suffix}"
                if left_hand_side
                else f"{q_prefix}{left_orbs}{batch_w},q{right_orbs}{suffix}->q{final_orbs}{suffix}"
            )
            u = other.mat
            if batch_w:
                u = np.broadcast_to(u[..., None], u.shape + (self.mat.shape[-1 - self.num_vn_dimensions],))
            operands = (self.mat, u) if left_hand_side else (u, self.mat)
            if not copy:
                np.einsum(einsum_str, *operands, out=self.mat, optimize=True)
                self.channel = channel
                return self
            return FourPoint(
                np.einsum(einsum_str, *operands, optimize=True),
                channel,
                self.nq,
                self.num_wn_dimensions,
                self.num_vn_dimensions,
                self.full_niw_range,
                self.full_niv_range,
                self.has_compressed_q_dimension,
                self.frequency_notation,
            )

        is_local = not isinstance(other, FourPoint)

        # full-range operands are read through views of their w >= 0 halves, so they are neither changed nor rebuilt
        half = self._half_niw_view()
        if copy and half is not self:
            return half.matmul(other, left_hand_side, copy, per_wn)
        other = other._half_niw_view()

        if self.num_vn_dimensions in (0, 1) or other.num_vn_dimensions in (0, 1):
            # special case if either object lacks two fermionic frequency dimensions: straightforward contraction saves
            # memory (no need to add fermionic dimensions to artificially create compound indices)
            q_prefix = "" if is_local else "q"

            self.compress_q_dimension()
            if not is_local:
                other = other.compress_q_dimension()

            self.to_half_niw_range()

            suffix_other, suffix_result, suffix_self = self._get_frequency_suffixes_for_matmul(other, left_hand_side)

            left_orbs, right_orbs, final_orbs = (
                ("abcd", "dcef", "abef")
                if self.frequency_notation == FrequencyNotation.PH
                else ("afce", "ebfd", "abcd")
            )
            einsum_str = (
                f"q{left_orbs}{suffix_self},{q_prefix}{right_orbs}{suffix_other}->q{final_orbs}{suffix_result}"
                if left_hand_side
                else f"{q_prefix}{left_orbs}{suffix_other},q{right_orbs}{suffix_self}->q{final_orbs}{suffix_result}"
            )

            operands = (self.mat, other.mat) if left_hand_side else (other.mat, self.mat)
            if not copy:
                if suffix_result != suffix_self:
                    raise ValueError(
                        "An in-place product (copy=False) must have the shape of the object it is written to."
                    )
                np.einsum(einsum_str, *operands, out=self.mat, optimize=True)
                self.channel = channel
                return self
            return FourPoint(
                np.einsum(einsum_str, *operands, optimize=True),
                channel,
                self.nq,
                self.num_wn_dimensions,
                max(self.num_vn_dimensions, other.num_vn_dimensions),
                self.full_niw_range,
                self.full_niv_range,
                self.has_compressed_q_dimension,
                self.frequency_notation,
            )

        if not copy:
            raise ValueError("An in-place product (copy=False) must have the shape of the object it is written to.")

        self.to_compound_indices()
        other = other.to_compound_indices()
        # for __matmul__ self needs to be the LHS object, for __rmatmul__ self needs to be the RHS object
        new_mat = (
            np.matmul(self.mat, other.mat[None, ...] if is_local else other.mat)
            if left_hand_side
            else np.matmul(other.mat[None, ...] if is_local else other.mat, self.mat)
        )

        self.to_full_indices()
        other = other.to_full_indices()

        return FourPoint(
            new_mat,
            channel,
            self.nq,
            self.num_wn_dimensions,
            2,
            False,
            self.full_niv_range,
            self.has_compressed_q_dimension,
            self.frequency_notation,
        ).to_full_indices(self.original_shape)

    def invert(self, copy: bool = True):
        r"""
        Inverts the object in compound-index (matrix) space, per momentum. The single-fermionic-frequency case is
        handled by a dedicated block-diagonal reshape; otherwise each momentum slice is inverted in a loop to keep
        intermediate arrays small. The result is always returned in the half bosonic frequency range.

        :param copy: If True, operate on and return a deep copy; if False, mutate and return ``self`` in place.
        :return: The inverted :class:`FourPoint` in the half niw range.
        """

        if copy:
            return self.copy().invert(copy=False)

        self.to_half_niw_range()
        if self.num_vn_dimensions == 1:
            w_dim = self.original_shape[5] if self.has_compressed_q_dimension else self.original_shape[7]
            self.compress_q_dimension()
            self.mat = self.mat.transpose(0, 5, 6, 1, 2, 4, 3).reshape(
                (self.current_shape[0], w_dim, 2 * self.niv, self.n_bands**2, self.n_bands**2)
            )  # transpose to [q,w,v,o1,o2,o4,o3] and collecting [q,w,v,x1,x2]
            # invert in [x1,x2] per q (still batched over [w,v]); writing each q-slice in place caps the peak at the
            # input size instead of allocating the full batched-inverse output (~one extra full array).
            for i in range(self.current_shape[0]):
                self.mat[i] = np.linalg.inv(self.mat[i])
            # reshape to [q,w,v,o1,o2,o4,o3] and transpose to [q,o1,o2,o3,o4,w,v]
            self.mat = self.mat.reshape(
                (self.current_shape[0], w_dim, 2 * self.niv, self.n_bands, self.n_bands, self.n_bands, self.n_bands)
            ).transpose(0, 3, 4, 6, 5, 1, 2)
            return self

        self.compress_q_dimension()
        # full-index layout check: one (compressed) momentum axis + four orbital axes + the frequency axes
        full_index_ndim = 1 + 4 + self.num_wn_dimensions + self.num_vn_dimensions
        if self.num_wn_dimensions == 1 and self.num_vn_dimensions == 2 and len(self.current_shape) == full_index_ndim:
            # per-q compound round trip for the full-index two-fermion layout: the global to_compound/to_full pair
            # materialized a second full-size copy; here only one [w, x1, x2] workspace per q-slice is live
            if self.frequency_notation == FrequencyNotation.PP:
                self.permute_orbitals("abcd->acbd", copy=False)  # pure permutation, returns a view

            n = self.n_bands
            w_dim = self.current_shape[-3]
            size = n * n * 2 * self.niv
            for i in range(self.current_shape[0]):
                compound = self.mat[i].transpose(4, 0, 1, 5, 3, 2, 6).reshape(w_dim, size, size)
                self.mat[i] = (
                    np.linalg.inv(compound)
                    .reshape(w_dim, n, n, 2 * self.niv, n, n, 2 * self.niv)
                    .transpose(1, 2, 5, 4, 0, 3, 6)
                )

            if self.frequency_notation == FrequencyNotation.PP:
                self.permute_orbitals("abcd->acbd", copy=False)  # the pp pairing permute is self-inverse
            return self

        self.to_compound_indices()
        for i in range(self.current_shape[0]):
            self.mat[i] = np.linalg.inv(self.mat[i])
        return self.to_full_indices()

    def invert_and_sum_over_last_vn(self, beta: float):
        r"""
        Inverts the object in compound-index space per momentum and bosonic frequency, then sums over the last
        fermionic frequency axis (with the :math:`1/\beta` prefactor). This computes the auxiliary susceptibility
        used in the ladder construction in a single fused pass. Mutates ``self`` in place.

        :param beta: Inverse temperature :math:`\beta`.
        :return: ``self`` with the last fermionic axis summed out (``num_vn_dimensions`` reduced to 1).
        :raises NotImplementedError: If the object does not have exactly two fermionic frequency dimensions.
        """
        if self.num_vn_dimensions != 2:
            raise NotImplementedError("Method only implemented for objects with two fermionic frequency dimensions.")

        compound_index_shape = (self.n_bands, self.n_bands, 2 * self.niv)
        size = np.prod(compound_index_shape)

        self.to_half_niw_range().compress_q_dimension()
        w_dim = self.original_shape[5] if self.has_compressed_q_dimension else self.original_shape[7]

        new_arr = np.empty(self.original_shape[:-1], dtype=self.mat.dtype)
        for i in range(self.current_shape[0]):
            compound_arr = self.mat[i].transpose(4, 0, 1, 5, 3, 2, 6).reshape(w_dim, size, size)
            new_arr[i] = (
                np.linalg.inv(compound_arr).reshape((w_dim,) + compound_index_shape * 2).transpose(1, 2, 5, 4, 0, 3, 6)
            ).sum(axis=-1)
        new_arr /= beta  # in-place scale: new_arr is freshly allocated and unaliased, so no full-size temporary
        self.mat = new_arr
        self._num_vn_dimensions = 1
        self.update_original_shape()
        return self

    def nonzero_orbital_components(self) -> np.ndarray:
        r"""
        Returns which orbital components :math:`(o_1, o_2, o_3, o_4)` hold a non-zero entry at any stored momentum.
        Any non-zero entry counts, and the object is scanned one orbital component at a time, so no temporary of its
        size is made.

        :return: The boolean array ``[o1, o2, o3, o4]``.
        """
        o = self.n_bands
        momenta = (slice(None),) * (1 if self.has_compressed_q_dimension else 3)
        nonzero = [bool(self.mat[momenta + idx].any()) for idx in np.ndindex(o, o, o, o)]
        return np.array(nonzero).reshape(o, o, o, o)

    def contract_first_pair_with_local_vertex(
        self,
        f_loc: LocalFourPoint,
        niv_out: int,
        components: np.ndarray | None = None,
        outer_sum: "FourPoint | None" = None,
    ) -> "FourPoint":
        r"""
        Contracts the first orbital pair and the fermionic frequency of this one-fermion bubble with the first
        orbital pair and the first fermionic frequency of a local two-fermion vertex,

        .. math:: T^{\mathrm{q}\nu'}_{1234} = \sum_{ab\nu} F^{\omega\nu\nu'}_{ab21}\,\chi^{\mathrm{q}\nu}_{0;ab34},

        and keeps only the window ``|nu'| < niv_out`` of the vertex's second frequency. A vertex whose orbital
        components all hold a non-zero entry takes one matrix product per momentum, ``[w, (34), (ab nu)] @
        [w, (ab nu), (21 nu')]``; its operand is a view when the vertex array is stored in the axis order
        ``(4, 0, 1, 5, 2, 3, 6)``, i.e. ``[w, o1, o2, nu, o3, o4, nu']``, and a single copy otherwise. A vertex with
        zero components (see :meth:`LocalFourPoint.nonzero_orbital_components`), e.g. one built atom by atom, takes
        one product per momentum and non-zero component instead, ``[w, (34), nu] @ [w, nu, nu']`` on the kept window,
        both operands views in either storage order: the zero components are never multiplied, and the bubble of a
        first pair :math:`(a, b)` no component holds is never read. Neither path materializes the vertex again. A
        bosonic window of the bubble contracted with the same window of the vertex and the whole vertex's
        ``components`` holds the bits of that window of the whole contraction (one product per bosonic frequency).

        With ``outer_sum`` this bubble holds only the frequencies of a core box inside the vertex's first-frequency
        box, and the sum over the frequencies outside it is taken with the bubble's sum over them: the vertex must
        take one value at all of them (see :meth:`LocalFourPoint.first_frequency_is_constant_outside`), which is read
        at its first stored frequency, so the contraction is the one of the whole bubble to rounding.

        :param f_loc: The local two-fermion vertex ``[o1, o2, o3, o4, w, nu, nu']`` (half niw range) whose stored
            first frequency is summed.
        :param niv_out: Number of positive fermionic frequencies kept of the vertex's second frequency.
        :param components: The vertex's non-zero orbital components (see
            :meth:`LocalFourPoint.nonzero_orbital_components`), or ``None`` to find them in ``f_loc``.
        :param outer_sum: The bubble summed over the fermionic frequencies outside this object's box,
            :math:`\sum_{\nu} \chi^{\mathrm{q}\nu}_{0}` without a prefactor (no fermionic axis, the momenta and
            bosonic frequencies of this object), or ``None`` for a bubble on the vertex's whole first-frequency box.
        :return: The contraction as a new one-fermion :class:`FourPoint` (half niw range, compressed momentum axis,
            channel ``NONE``).
        """
        nq, nb, n_w = self.current_shape[0], self.n_bands, self.mat.shape[-2]
        window = f_loc.vn_slice(f_loc.niv_second, niv_out)
        shape = (nq, nb, nb, nb, nb, n_w, 2 * niv_out)
        # the vertex rows this bubble's frequencies meet: all of them without the sum of the outer ones
        core = f_loc.vn_slice(f_loc.mat.shape[-2] // 2, self.mat.shape[-1] // 2)
        if components is None:
            components = f_loc.nonzero_orbital_components() if nq else np.ones((nb,) * 4, dtype=bool)
        if components.all():
            f_rows = f_loc.mat.transpose(4, 0, 1, 5, 2, 3, 6)  # [w, a, b, nu, 2, 1, nu']
            f_pair = f_rows[:, :, :, core].reshape(n_w, nb * nb * (core.stop - core.start), -1)
            if outer_sum is not None:
                f_outer = f_rows[:, :, :, 0].reshape(n_w, nb * nb, -1)
            out = np.empty(shape, dtype=self.mat.dtype)
            for q in range(nq):
                bubble = self.mat[q].transpose(4, 2, 3, 0, 1, 5).reshape(n_w, nb * nb, -1)
                product = bubble @ f_pair
                if outer_sum is not None:
                    product += outer_sum.mat[q].transpose(4, 2, 3, 0, 1).reshape(n_w, nb * nb, -1) @ f_outer
                out[q] = product.reshape(n_w, nb, nb, nb, nb, -1).transpose(4, 3, 1, 2, 0, 5)[..., window]
        else:
            # component (a, b, 2, 1) of the vertex takes the bubble's first pair (a, b) to the output pair (1, 2)
            terms = [
                (a, b, c, d, f_loc.mat[a, b, c, d][:, core, window], f_loc.mat[a, b, c, d][:, 0, window])
                for a, b, c, d in np.argwhere(components)
            ]
            out = np.zeros(shape, dtype=self.mat.dtype)
            for q in range(nq):
                pairs = self.mat[q].reshape(nb, nb, nb * nb, n_w, -1)  # [a, b, (34), w, nu]
                if outer_sum is not None:
                    outer = outer_sum.mat[q].reshape(nb, nb, nb * nb, n_w)  # [a, b, (34), w]
                for a, b, c, d, f_block, f_row in terms:
                    product = pairs[a, b].transpose(1, 0, 2) @ f_block  # [w, (34), nu']
                    if outer_sum is not None:
                        product += outer[a, b].T[:, :, None] * f_row[:, None, :]
                    out[q, d, c] += product.transpose(1, 0, 2).reshape(nb, nb, n_w, -1)
        return FourPoint(
            out, SpinChannel.NONE, self.nq, 1, 1, self.full_niw_range, True, has_compressed_q_dimension=True
        )

    def invert_and_sum_over_last_vn_v2(
        self, beta: float, inactive_pairs: np.ndarray | None = None, rhs: "list[FourPoint] | None" = None
    ):
        r"""
        Computes the sum over the auxiliary susceptibility with a very small memory footprint. Rather than inverting
        the full compound matrix, each momentum and bosonic frequency slice is copied once (strided) into a reused
        Fortran-order buffer, factorized in place and only the :math:`o^2` right-hand sides that select the
        last-fermionic-frequency sum grouped by :math:`(o_4, o_3)` are back-substituted. The single compound slice
        held live per iteration keeps the peak footprint far below the full inverse, which matters most for a large
        number of orbital degrees of freedom, where the compound-index matrix becomes very large.

        A slice whose compound matrix is complex-symmetric, :math:`M_{1234}^{\nu\nu'} = M_{4321}^{\nu'\nu}` (as a
        time-reversal symmetric system gives it), is factorized with the complex-symmetric Bunch-Kaufman routine
        (``?sytrf``/``?sytrs``, half the flops of an LU); the decision is taken per slice from its own data. Any other
        slice takes the LU (``scipy.linalg.lu_factor``/``lu_solve``). Both agree with
        :meth:`invert_and_sum_over_last_vn` up to numerical precision. A matrix that is a frequency-diagonal part plus
        a momentum-independent kernel need not be assembled: :meth:`invert_with_local_kernel_and_sum_over_last_vn`
        gives this method's bits on it from its parts. While the slices are solved, subnormal floating-point numbers
        are flushed to zero in the calling thread (on x86-64 Linux): couplings at rounding level would otherwise send
        ``?sytrf`` into subnormal products, at less than half its speed.

        Orbital pairs without vertex (``inactive_pairs``, see :meth:`LocalFourPoint.orbital_pairs_without_vertex`)
        label compound rows and columns that couple only at equal :math:`\nu`, through the inverse bubble. They are
        eliminated one fermionic frequency at a time: the matrix over the other pairs, :math:`S = M_{aa} - M_{ai}
        M_{ii}^{-1} M_{ia}` with the correction on its frequency diagonal, is assembled and factorized as above, and
        the eliminated pairs follow by back-substitution. With half of the pairs eliminated the factorization costs an
        eighth. With no pair, or every pair, eliminated the full slice is solved as before, and so is a slice whose
        block :math:`M_{ii}` is near-singular at some :math:`\nu` while the slice is regular: there the multipliers
        :math:`M_{ii}^{-1} M_{ia}` exceed ``_ELIMINATION_MULTIPLIER_BOUND`` in modulus, and the elimination would
        amplify the rounding of complex64 up to the loss of every digit.

        With ``rhs`` the same factorization solves the compound system for those right-hand sides instead of the
        :math:`\nu'`-sum selector, :math:`x = M^{-1} b` per slice, without the :math:`1/\beta` of the sum: the
        right-hand sides of every member of the list are solved together against the one factorization of each slice,
        so a list costs one factorization pass however long it is.

        :param beta: Inverse temperature :math:`\beta`.
        :param inactive_pairs: Flat indices ``x * n_bands + y`` of the orbital pairs without vertex, or None.
        :param rhs: Right-hand sides in the layout of the result, ``[q, o1, o2, o3, o4, w, v]`` (compressed
            momenta, the bosonic range of the result), one object per system, or None for the sum over the last
            fermionic frequency.
        :return: ``self`` with the last fermionic axis summed out (``num_vn_dimensions`` reduced to 1), or with
            ``rhs`` the solutions in the same layout, one new object per member, ``self`` keeping its matrix.
        """
        self.to_half_niw_range().compress_q_dimension()

        rhs_mats = [] if rhs is None else [b.to_half_niw_range().compress_q_dimension().mat for b in rhs]
        new_arrs = [np.empty(self.original_shape[:-1], dtype=self.mat.dtype) for _ in range(max(len(rhs_mats), 1))]
        _summed_slice_solver(
            lambda buf, pairs: _assembled_slices(self.mat, buf, pairs), self.mat, new_arrs, rhs_mats, inactive_pairs
        )

        if rhs is not None:
            solutions = []
            for new_arr in new_arrs:
                out = self._clone_without_mat()
                out.mat = new_arr
                out._num_vn_dimensions = 1
                out.update_original_shape()
                solutions.append(out)
            return solutions

        new_arr = new_arrs[0]
        new_arr /= beta  # in-place scale: new_arr is freshly allocated and unaliased, so no full-size temporary
        self.mat = new_arr
        self._num_vn_dimensions = 1
        self.update_original_shape()
        return self

    def invert_with_local_kernel_and_sum_over_last_vn(
        self,
        kernel: LocalFourPoint,
        shift: LocalInteraction,
        scale: float,
        beta: float,
        inactive_pairs: np.ndarray | None = None,
        rhs: "list[FourPoint] | None" = None,
        slice_rhs: "Callable[[int, int, FourPoint], list[FourPoint]] | None" = None,
        orbital_involution: np.ndarray | None = None,
        runs: list[tuple[int, int, int]] | None = None,
        out: np.ndarray | None = None,
    ) -> "FourPoint | list[FourPoint] | tuple[FourPoint, list[FourPoint]]":
        r"""
        Returns the sum over the last fermionic frequency of the inverse of the matrix with this object on the
        fermionic frequency diagonal plus a momentum-independent kernel,

        .. math:: \frac{1}{\beta} \sum_{\nu'} (M^{-1})^{\mathrm{q}\nu\nu'}_{1234}, \qquad
            M^{\mathrm{q}\nu\nu'}_{1234} = D^{\mathrm{q}\nu}_{1234}\delta_{\nu\nu'} + s K^{\omega\nu\nu'}_{1234}
            - s C_{1234},

        with :math:`D` this one-fermion object, :math:`K` the two-fermion ``kernel``, :math:`C` the
        frequency-independent ``shift`` and :math:`s` the ``scale``, bit for bit what
        :meth:`invert_and_sum_over_last_vn_v2` gives on the assembled matrix, without assembling more than one slice.
        Off the frequency diagonal every slice equals the momentum-independent :math:`A^{\omega\nu\nu'}_{1234} = s
        K^{\omega\nu\nu'}_{1234} - s C_{1234}`, built once per bosonic frequency into a Fortran-order buffer; per
        momentum that buffer is copied into the factorized one and the frequency-diagonal pair blocks :math:`(s
        K^{\omega\nu\nu}_{1234} + D^{\mathrm{q}\nu}_{1234}) - s C_{1234}` are written over it, the floating-point
        operations of the assembled matrix in the same order.

        The complex-symmetry decision (4 machine epsilons, as in :meth:`invert_and_sum_over_last_vn_v2`) takes the
        maxima of :math:`|M|` and :math:`|M - M^{T}|` from those of :math:`A^{\omega\nu\nu'}` at
        :math:`\nu \neq \nu'`, found once per bosonic frequency, and those of the slice's frequency-diagonal blocks:
        transposition maps both entry sets onto themselves, so these are exactly the slice's maxima and the decision
        is the same, NaN and inf included. A symmetric slice copies only the lower triangle, the only part
        ``?sytrf``/``?sytrs`` read. Inactive orbital pairs, on which :math:`K` and :math:`C` vanish, are eliminated as
        in :meth:`invert_and_sum_over_last_vn_v2`, and both buffers then span only the other pairs; a slice solved
        whole there is built in a third buffer over every pair, with the decision the walk over every pair takes for
        it, and factorized as decided (no elimination over pair groups, no permuted factorization). Beyond the result
        the call holds two compound slices.

        A complex64 slice of at least ``_GROUPED_ROWS_PER_PAIR`` rows per solved orbital pair that is not
        complex-symmetric, and whose solved pairs fall into groups that :math:`A^{\omega}` does not couple (the
        orbital pairs of two atoms, or the pairs :math:`(a, a)` and :math:`(a, b \neq a)` of a vertex of the Kanamori
        form), is solved by block elimination over those groups instead of an LU of the whole slice. Only the
        frequency-diagonal blocks couple the groups, so the leading groups are inverted block by block and the
        Schur complement on the other groups takes the one remaining LU (see :func:`_grouped_solve`): with four
        groups of :math:`m` rows each about :math:`15 m^3` instead of :math:`43 m^3` flops. The elimination works
        inside the factorized buffer. Every solve is checked against :math:`M` with residuals formed in complex128
        and corrected where needed, to the backward error stated for the permuted factorization below; a slice that
        does not get there is refilled and solved with an LU. Such a slice is not solved with the LU's bits, and
        every other slice keeps its bits. Only the sum takes this route: with ``rhs`` or ``slice_rhs`` every slice
        keeps its factorization.

        An ``orbital_involution`` :math:`\pi` (an orbital permutation that is its own inverse) with
        :math:`M^{\mathrm{q}\nu\nu'}_{1234} = M^{\mathrm{q}\nu'\nu}_{\pi(4)\pi(3)\pi(2)\pi(1)}` makes :math:`B = M P`
        complex-symmetric, :math:`P` the permutation it induces on the orbital pairs, where :math:`M` is not. A
        complex64 slice of at least ``_PERMUTED_ROWS_PER_PAIR`` times :math:`o^2` rows that fails the test above and
        does not take the elimination over pair groups is tested as :math:`B`, with its maxima split the same way
        (those of :math:`A^{\omega} P` found once per bosonic frequency) against 16 times the bound, which leaves
        room for slices that obey the relation only to complex64 precision. A slice that passes has the lower
        triangle of :math:`B` factorized with ``?sytrf``, and every solve is refined against :math:`M` itself, with
        residuals formed in complex128, until its backward error is below that of a stable complex64 solve, usually
        after one correction; a slice that does not get there within a few corrections is refilled and solved with
        an LU (see :func:`_refined_solve`). Such a slice is solved more accurately than by the LU, not with its
        bits, and every other slice keeps its bits. On smaller slices the refinement of the :math:`o^2` right-hand
        sides costs more than ``?sytrf`` saves.

        With ``rhs`` every slice solves the system for those right-hand sides instead, :math:`x = M^{-1} b` without
        the :math:`1/\beta` of the sum, all members against the slice's one factorization, bit for bit what
        :meth:`invert_and_sum_over_last_vn_v2` gives for them on the assembled matrix.

        With ``slice_rhs`` (``rhs`` None) one factorization per slice serves both: the slice is solved for the sum
        first, which ``slice_rhs(i, w, total)`` then receives as a one-momentum, one-frequency :class:`FourPoint`
        (``i`` and ``w`` the momentum and bosonic index of the slice in this object), and the right-hand sides it
        returns, one-momentum, one-frequency objects in the layout of ``total``, are solved as with ``rhs``. The sum
        and the solutions have the bits of a call without ``slice_rhs`` and of one with the same right-hand sides as
        ``rhs``. ``total`` views the result, so ``slice_rhs`` must not write to it. Beyond those of the summed solve
        only one slice's right-hand sides and solutions are alive at a time, and the objects ``slice_rhs`` creates
        are released without a garbage-collector sweep per slice (see
        :func:`~dgamore.n_point_base.deferred_collection`).

        With ``runs``, the runs ``(w, i_start, i_stop)`` of bosonic index and momentum range, only their slices
        ``(i, w)``, ``i_start <= i < i_stop``, are solved, :math:`A^{\omega\nu\nu'}` built once per run, and their sums
        are written into ``out`` and divided by :math:`\beta` there. Nothing else of ``out`` is touched, so calls with
        disjoint runs fill one array together, every slice with the bits of the call without ``runs``.

        :param kernel: The momentum-independent two-fermion kernel :math:`K` on the fermionic box of this object (full
            or half bosonic range; read via a half-range view).
        :param shift: The frequency-independent shift :math:`C`.
        :param scale: The scalar :math:`s` both :math:`K` and :math:`C` are multiplied by.
        :param beta: Inverse temperature :math:`\beta` of the frequency sum.
        :param inactive_pairs: Flat indices ``x * n_bands + y`` of the orbital pairs on which ``kernel`` and ``shift``
            vanish, or None.
        :param rhs: Right-hand sides in the layout of the result, ``[q, o1, o2, o3, o4, w, v]`` (compressed
            momenta, half niw range), one object per system, or None for the sum over the last fermionic frequency.
        :param slice_rhs: The callable ``(i, w, total) -> list[FourPoint]`` that returns the right-hand sides of
            slice ``(i, w)`` from its sum ``total``, or None.
        :param orbital_involution: The orbital permutation :math:`\pi` as an index array, or None. It is ignored for
            complex128 slices, slices of fewer rows than above and if it maps a solved orbital pair onto an eliminated
            one.
        :param runs: The runs ``(w, i_start, i_stop)`` of bosonic index and momentum range whose slices are solved,
            or None for every slice.
        :param out: The array ``[q, o1, o2, o3, o4, w, v]`` of this object's shape that the slices of ``runs`` are
            solved into, or None.
        :return: The sum as a new one-fermion :class:`FourPoint` in the channel of ``kernel`` (half niw range,
            compressed momenta, stored in the memory layout of this object's array), with ``rhs`` the solutions as
            a list of such objects, one per member, or with ``slice_rhs`` the tuple ``(sum, solutions)``; ``self`` is
            brought to the half niw range and compressed momenta in place. With ``runs`` the sum's array is ``out``.
        :raises ValueError: If ``runs`` and ``out`` do not come together, or ``runs`` comes with ``rhs`` or
            ``slice_rhs``.
        """
        if (runs is None) != (out is None) or (runs is not None and (rhs is not None or slice_rhs is not None)):
            raise ValueError("runs and out come together, and only for the sum (without rhs or slice_rhs).")
        diagonal = self.to_half_niw_range().compress_q_dimension().mat  # [q, o1, o2, o3, o4, w, v]
        rhs_mats = [] if rhs is None else [b.to_half_niw_range().compress_q_dimension().mat for b in rhs]
        # this object's memory layout, which fixes the bits of later frequency sums
        outs = [out] if runs is not None else [np.empty_like(diagonal) for _ in range(max(len(rhs_mats), 1))]
        summed = rhs is None and slice_rhs is None  # only the sum may take the elimination over pair groups

        def hook(i: int, w: int) -> list[np.ndarray]:
            """Scales the slice's selector solution into its sum and returns the arrays of its right-hand sides."""
            total = outs[0][i : i + 1, :, :, :, :, w : w + 1]
            total /= beta
            obj = FourPoint(total, kernel.channel, (1, 1, 1), 1, 1, False, has_compressed_q_dimension=True)
            return [b.mat for b in slice_rhs(i, w, obj)]

        with deferred_collection() if slice_rhs else contextlib.nullcontext():
            _summed_slice_solver(
                lambda buf, pairs: _local_kernel_slices(
                    diagonal,
                    kernel,
                    shift,
                    scale,
                    0,
                    buf,
                    pairs,
                    involution=orbital_involution,
                    grouped=summed,
                    runs=runs,
                ),
                diagonal,
                outs,
                rhs_mats,
                inactive_pairs,
                None if slice_rhs is None else hook,
            )

        if runs is not None:  # only the solved slices: the rest of out may hold the sums of other calls
            for w, i_start, i_stop in runs:
                out[i_start:i_stop, :, :, :, :, w] /= beta
        elif rhs is None and slice_rhs is None:
            outs[0] /= beta
        results = [
            FourPoint(out, kernel.channel, self.nq, 1, 1, False, has_compressed_q_dimension=True) for out in outs
        ]
        if slice_rhs is not None:
            return results[0], results[1:]
        return results[0] if rhs is None else results

    def invert_on_anti_diagonal(
        self, niv_band: int, w_start: int, beta: float, inactive_pairs: np.ndarray | None = None
    ) -> tuple["FourPoint", "FourPoint"]:
        r"""
        Inverts the compound matrix :math:`M` per momentum and bosonic frequency, but returns the inverse
        :math:`X = M^{-1}` only on the anti-diagonal :math:`\nu + \nu' = \omega` of the centered box of ``niv_band``
        positive fermionic frequencies (zero everywhere else), together with the sum over its FIRST fermionic
        frequency on that box,

        .. math:: R^{\omega\nu}_{12ab} = \frac{1}{\beta} \sum_{\nu'} X^{\omega\nu'\nu}_{12ab},

        where :math:`\nu'` runs over the whole box of the object. :math:`R` comes from a solve with :math:`M^{T}`, so
        it is exact also where :math:`M` is not complex-symmetric (the lattice bubble is symmetric only where
        :math:`G^{\mathrm{k}} = (G^{\mathrm{k}})^{T}`, which complex hoppings or a lattice without inversion
        break); on a complex-symmetric slice it equals the orbital-reversed sum over the last frequency.

        Per slice the compound matrix is copied once into a reused Fortran-order buffer in the storage precision. A
        complex-symmetric slice, :math:`M_{1234}^{\nu\nu'} = M_{4321}^{\nu'\nu}` within 4 machine epsilons, is solved
        with ``?sysv`` (Bunch-Kaufman with a level-3 solve) for only the band columns on one side of the
        anti-diagonal; the other side follows from :math:`X = X^{T}`. Any other slice is reduced to the box by the
        Schur complement :math:`S = M_{PP} - M_{PQ} M_{QQ}^{-1} M_{QP}`, with :math:`P` the box and :math:`Q` the
        remaining frequencies, and :math:`(M^{-1})_{PP} = S^{-1}` is solved with an LU for the band columns. Orbital
        pairs without vertex (``inactive_pairs``, see :meth:`LocalFourPoint.orbital_pairs_without_vertex`) couple only
        at equal :math:`\nu`: they are eliminated one fermionic frequency at a time as in
        :meth:`invert_and_sum_over_last_vn_v2`, the band of the reduced matrix is solved as above, and the blocks of
        the eliminated pairs follow from the equal-frequency couplings. A slice whose multipliers
        :math:`M_{ii}^{-1} M_{ia}` or :math:`(M_{ai} M_{ii}^{-1})^{T}` exceed ``_ELIMINATION_MULTIPLIER_BOUND`` in
        modulus, where :math:`M_{ii}` is near-singular although the slice is regular, is solved whole as without
        inactive pairs: the elimination would amplify its rounding with their product. Subnormal numbers are flushed
        to zero while the slices are solved, as in :meth:`invert_and_sum_over_last_vn_v2`.

        :param niv_band: Number of positive fermionic frequencies of the centered box the band lives on.
        :param w_start: Bosonic index of the object's first frequency (the object holds ``w >= 0``).
        :param beta: Inverse temperature :math:`\beta`.
        :param inactive_pairs: Flat indices ``x * n_bands + y`` of the orbital pairs without vertex, or None.
        :return: The tuple ``(band, first_sum)``: :math:`X` on the anti-diagonal of the box as a two-fermion
            :class:`FourPoint` and :math:`R` on the box as a one-fermion :class:`FourPoint` (half niw range,
            compressed momenta).
        """
        self.to_half_niw_range().compress_q_dimension()
        band, first_sum = _solve_on_anti_diagonal(
            lambda buf, pairs: _assembled_slices(self.mat, buf, pairs),
            self.mat,
            niv_band,
            w_start,
            beta,
            inactive_pairs,
        )
        meta = (self.channel, self.nq, 1)
        band_obj = FourPoint(band, *meta, 2, False, True, True, self.frequency_notation)
        return band_obj, FourPoint(first_sum, *meta, 1, False, True, True, self.frequency_notation)

    def invert_with_local_kernel_on_anti_diagonal(
        self,
        kernel: LocalFourPoint,
        shift: LocalInteraction,
        scale: float,
        beta: float,
        niv_band: int,
        w_start: int,
        inactive_pairs: np.ndarray | None = None,
    ) -> tuple["FourPoint", "FourPoint"]:
        r"""
        Returns the inverse :math:`X = M^{-1}` of the matrix with this object on the fermionic frequency diagonal
        plus a momentum-independent kernel (see :meth:`invert_with_local_kernel_and_sum_over_last_vn`) on the
        anti-diagonal :math:`\nu + \nu' = \omega` of the centered box of ``niv_band`` positive fermionic frequencies,
        together with its sum over the first fermionic frequency on that box, bit for bit what
        :meth:`invert_on_anti_diagonal` gives on the assembled matrix, without assembling more than one slice. Each
        slice is built from the momentum-independent :math:`A^{\omega\nu\nu'}` of its bosonic frequency and its own
        frequency-diagonal blocks, with the symmetry decision and the lower-triangle fill of
        :meth:`invert_with_local_kernel_and_sum_over_last_vn`; with inactive orbital pairs the decision is taken on
        the active-pair matrix after their elimination, the buffer :meth:`invert_on_anti_diagonal` solves. Beyond the
        result the call holds two compound slices and the temporaries of one slice's solve.

        :param kernel: The momentum-independent two-fermion kernel :math:`K` on the fermionic box of this object,
            from :math:`\omega = 0` on (half bosonic range) or on the full range; slice ``w`` of this object reads it
            at the bosonic index ``w_start + w`` of its half range.
        :param shift: The frequency-independent shift :math:`C`.
        :param scale: The scalar :math:`s` both :math:`K` and :math:`C` are multiplied by.
        :param beta: Inverse temperature :math:`\beta` of the frequency sum.
        :param niv_band: Number of positive fermionic frequencies of the centered box the band lives on.
        :param w_start: Bosonic index of the object's first frequency (the object holds ``w >= 0``).
        :param inactive_pairs: Flat indices ``x * n_bands + y`` of the orbital pairs on which ``kernel`` and ``shift``
            vanish, or None.
        :return: The tuple ``(band, first_sum)`` as in :meth:`invert_on_anti_diagonal`, in the channel of
            ``kernel``; ``self`` is brought to the half niw range and compressed momenta in place.
        """
        diagonal = self.to_half_niw_range().compress_q_dimension().mat
        band, first_sum = _solve_on_anti_diagonal(
            lambda buf, pairs: _local_kernel_slices(diagonal, kernel, shift, scale, w_start, buf, pairs),
            diagonal,
            niv_band,
            w_start,
            beta,
            inactive_pairs,
        )
        meta = (kernel.channel, self.nq, 1)
        return FourPoint(band, *meta, 2, False, True, True), FourPoint(first_sum, *meta, 1, False, True, True)

    def invert_with_local_kernel(
        self, kernel: LocalFourPoint, shift: LocalInteraction, scale: float, w_start: int = 0
    ) -> "FourPoint":
        r"""
        Returns the inverse :math:`M^{-1}` of the matrix with this object on the fermionic frequency diagonal plus
        a momentum-independent kernel (see :meth:`invert_with_local_kernel_and_sum_over_last_vn`) on the whole
        fermionic box, bit for bit what :meth:`invert` gives on the assembled matrix, without assembling more than one
        slice. Each slice is built from the momentum-independent :math:`A^{\omega\nu\nu'}` of its bosonic frequency
        and its own frequency-diagonal blocks and inverted alone by ``numpy.linalg.inv``, which solves every matrix of
        a stack on its own, so a single slice gets the stacked call's bits. Beyond the result the call holds one
        compound slice, which :math:`A^{\omega\nu\nu'}` is built in, and the inverse's temporaries for one slice.

        :param kernel: The momentum-independent two-fermion kernel :math:`K` on the fermionic box of this object,
            from :math:`\omega = 0` on (half bosonic range) or on the full range; slice ``w`` of this object reads it
            at the bosonic index ``w_start + w`` of its half range.
        :param shift: The frequency-independent shift :math:`C`.
        :param scale: The scalar :math:`s` both :math:`K` and :math:`C` are multiplied by.
        :param w_start: Bosonic index of the object's first frequency (the object holds ``w >= 0``).
        :return: The inverse as a new two-fermion :class:`FourPoint` in the channel of ``kernel`` (half niw range,
            compressed momenta, C-ordered like the assembled matrix); ``self`` is brought to the half niw range and
            compressed momenta in place.
        """
        o, vn = self.n_bands, 2 * self.niv
        diagonal = self.to_half_niw_range().compress_q_dimension().mat
        out = np.empty(diagonal.shape + (vn,), dtype=diagonal.dtype)
        buf = np.empty((o * o * vn, o * o * vn), dtype=diagonal.dtype, order="F")
        slices = _local_kernel_slices(diagonal, kernel, shift, scale, w_start, buf, np.arange(o * o), True)
        for i, w, diag, fill in slices:
            fill(_diagonal_blocks(diag))
            out[i, :, :, :, :, w] = np.linalg.inv(buf).reshape(o, o, vn, o, o, vn).transpose(0, 1, 4, 3, 2, 5)
        return FourPoint(out, kernel.channel, self.nq, 1, 2, False, self.full_niv_range, True)

    @staticmethod
    def load(
        filename: str,
        channel: SpinChannel = SpinChannel.NONE,
        nq: tuple[int, int, int] = (1, 1, 1),
        num_wn_dimensions: int = 1,
        num_vn_dimensions: int = 2,
        full_niw_range: bool = False,
        full_niv_range: bool = True,
        has_compressed_q_dimension: bool = True,
        frequency_notation: FrequencyNotation = FrequencyNotation.PH,
    ) -> "FourPoint":
        r"""
        Loads a :class:`FourPoint` from a ``.npy`` file.

        :param filename: Path to the ``.npy`` file (loaded with ``allow_pickle=False``).
        :param channel: Spin channel of the object (see :class:`SpinChannel`).
        :param nq: Number of momenta per spatial direction ``(nx, ny, nz)``.
        :param num_wn_dimensions: Number of bosonic frequency axes (0 or 1).
        :param num_vn_dimensions: Number of fermionic frequency axes (0, 1 or 2).
        :param full_niw_range: Whether the object spans the full (signed) bosonic range or only :math:`\omega \geq 0`.
        :param full_niv_range: Whether the object spans the full (signed) fermionic range or only :math:`\nu \geq 0`.
        :param has_compressed_q_dimension: Whether the momentum is stored as a single compressed axis ``[q, ...]``
            (True) or as three separate axes ``[qx, qy, qz, ...]`` (False).
        :param frequency_notation: Frequency convention (see :class:`FrequencyNotation`).
        :return: The loaded :class:`FourPoint`.
        """
        return FourPoint(
            np.load(filename, allow_pickle=False),
            channel,
            nq,
            num_wn_dimensions,
            num_vn_dimensions,
            full_niw_range,
            full_niv_range,
            has_compressed_q_dimension,
            frequency_notation,
        )

    @staticmethod
    def identity(
        n_bands: int,
        niw: int,
        niv: int,
        nq_tot: int = 1,
        nq: tuple[int, int, int] = (1, 1, 1),
        num_vn_dimensions: int = 2,
        frequency_notation: FrequencyNotation = FrequencyNotation.PH,
    ) -> "FourPoint":
        r"""
        Creates a :class:`FourPoint` that is the identity in compound-index (matrix) space at each momentum, returned
        in the half bosonic frequency range.

        :param n_bands: Number of orbitals/bands per orbital axis.
        :param niw: Number of positive bosonic frequencies.
        :param niv: Number of positive fermionic frequencies.
        :param nq_tot: Total number of momenta (product over directions).
        :param nq: Number of momenta per spatial direction ``(nx, ny, nz)``.
        :param num_vn_dimensions: Number of fermionic frequency axes (1 or 2).
        :param frequency_notation: Frequency convention (see :class:`FrequencyNotation`).
        :return: The identity :class:`FourPoint` (compressed momentum, half niw range).
        :raises ValueError: If ``num_vn_dimensions`` is not 1 or 2.
        """
        if num_vn_dimensions not in (1, 2):
            raise ValueError("Invalid number of fermionic frequency dimensions.")

        full_shape = (nq_tot,) + (n_bands,) * 4 + (2 * niw + 1,) + (2 * niv,) * num_vn_dimensions

        if num_vn_dimensions == 1:
            mat = (
                np.tile(np.eye(n_bands**2, dtype=DTYPE)[None, ..., None, None], (nq_tot, 1, 1, 2 * niw + 1, 2 * niv))
                .reshape(full_shape)
                .swapaxes(3, 4)
            )
            # swapping the last two orbital axes to get [q,o1,o2,o4,o3,w,v] since the matrix is unity in
            # [o1,o2,o4,o3] (remember last two orbital indices are swapped in the compound index notation)
            return FourPoint(
                mat,
                nq=nq,
                num_vn_dimensions=num_vn_dimensions,
                has_compressed_q_dimension=True,
                frequency_notation=frequency_notation,
            ).to_half_niw_range()

        compound_index_size = 2 * niv * n_bands**2
        mat = np.tile(np.eye(compound_index_size, dtype=DTYPE)[None, None, ...], (nq_tot, 2 * niw + 1, 1, 1))

        return (
            FourPoint(
                mat,
                nq=nq,
                num_vn_dimensions=num_vn_dimensions,
                has_compressed_q_dimension=True,
                frequency_notation=frequency_notation,
            )
            .to_full_indices(full_shape)
            .to_half_niw_range()
        )

    @staticmethod
    def identity_like(other: "FourPoint") -> "FourPoint":
        """
        Creates a compound-index identity matching the bands, frequency box, momenta, fermionic-axis count and
        frequency notation of ``other`` (see :meth:`identity`).

        :param other: The :class:`FourPoint` whose shape/attributes the identity should match.
        :return: The matching identity :class:`FourPoint`.
        """
        return FourPoint.identity(
            other.n_bands,
            other.niw,
            other.niv,
            other.nq_tot,
            other.nq,
            other.num_vn_dimensions,
            other.frequency_notation,
        )
