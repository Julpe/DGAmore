# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems

"""
Automatic symmetry reduction of a k-space Hamiltonian H[kx,ky,kz,o1,o2] to the
irreducible Brillouin zone (IBZ), with an inverse map back to the full BZ.

Convention
----------
H is indexed on a uniform grid (j_1, j_2, j_3) with j_i in {0, ..., N_i - 1},
corresponding to k = (j_1/N_1) b_1 + (j_2/N_2) b_2 + (j_3/N_3) b_3, where
b_1, b_2, b_3 are the primitive reciprocal-lattice vectors. Gamma is at
(0,0,0). In this lattice basis, every crystallographic point group is a
finite subgroup of GL(3, Z), and its generators have entries in {-1, 0, +1}.

Symmetries searched
-------------------
Operations (M, U, conj) such that for every k in the grid,
    H((M k) mod N) = U @ H(k)^{[*]} @ U^dagger
where:
  * M is a 3x3 integer matrix with entries in {-1, 0, +1} and det = +/- 1.
    Enumerated exhaustively (6960 matrices), filtered to those compatible
    with the grid shape.
  * U is an arbitrary unitary in orbital space, found by simultaneous
    diagonalization with per-eigenspace gauge fixing. NOT enumerated:
    works for any number of orbitals and any U (not just signed perms).
  * conj covers anti-unitary symmetries (time-reversal-like), kept only on
    request.

Reciprocal translations (k -> M k + q) and anti-symmetries
(H(M k) = -U H(k) U^dagger) are symmetries of H alone: a translation cancels
between the two propagators of a transfer-momentum object and an
anti-symmetry relates G or chi only together with a particle-hole and
Matsubara-frequency flip, so neither is searched. The group algebra
(_GroupElement, _compose, _inverse) still carries q and sigma for generality.

Algorithm
---------
1. Enumerate {-1,0,+1}-matrix candidates M (grid-compatible).
2. Keep the M whose grid action reproduces the sorted eigenvalues of H at
   a few generic k-points (cheap necessary condition), then on the whole grid.
3. For each surviving M and conj in {False, True}, solve for U.
4. Close the discovered operations under composition.
5. Orbit-collapse the k-grid using the closed group; canonical representative
   = smallest flat index in each orbit.
6. expand / expand_tensor: vectorized reconstruction of arbitrary-rank
   tensors T[k, o_1, ..., o_r] from their IBZ values.

Reference
---------
The integer-matrix enumeration covers all crystallographic point groups, but
discovery requires that H be expressed in the *primitive* reciprocal basis
(not Cartesian). For models given in Cartesian coordinates of a non-cubic
lattice (e.g. hexagonal kx, ky, kz axes), the rotations are not integer
matrices and will not be detected. Re-grid H onto the lattice basis first.
"""

import numpy as np
import itertools
import string
import warnings
from functools import lru_cache

from scipy.sparse.csgraph import connected_components

# ============================================================================
# Spatial ops on a discrete reciprocal grid


@lru_cache(maxsize=1)
def _enumerate_integer_matrices():
    """
    Enumerates all 3x3 integer matrices with entries in ``{-1, 0, +1}`` and determinant ``+/-1`` (6960 of them), a
    standard generating set for the finite subgroups of GL(3, Z). The result is grid-independent, so it is cached
    (the determinant is a direct 3x3 formula on the integer entries, avoiding a LAPACK call per candidate).

    :return: A list of the candidate 3x3 integer matrices.
    """
    mats = []
    for e in itertools.product((-1, 0, 1), repeat=9):
        d = e[0] * (e[4] * e[8] - e[5] * e[7]) - e[1] * (e[3] * e[8] - e[5] * e[6]) + e[2] * (e[3] * e[7] - e[4] * e[6])
        if d in (-1, 1):
            mats.append(np.array(e, dtype=np.int64).reshape(3, 3))
    return mats


def M_preserves_grid(M, nk):
    """
    Checks whether the integer matrix ``M`` is compatible with the (possibly non-cubic) grid: ``M[i,j] != 0`` is
    allowed only if ``N_j`` divides ``N_i``, so the k-index action ``k_i -> sum_j M[i,j] k_j`` is well-defined modulo
    ``N_i``.

    :param M: The candidate 3x3 integer matrix.
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :return: True if ``M`` preserves the grid.
    """
    Ns = list(nk)
    for i in range(3):
        for j in range(3):
            if M[i, j] != 0 and (Ns[i] % Ns[j] != 0):
                return False
    return True


@lru_cache(maxsize=8)
def _grid_index_stack(nk):
    """
    Returns the read-only ``(nx, ny, nz, 3)`` stack of k-grid integer coordinates. Cached per grid size so the
    per-M k-index maps do not rebuild the meshgrid (called thousands of times during symmetry discovery).

    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :return: The integer coordinate stack (shared, not to be mutated by callers).
    """
    nx, ny, nz = nk
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    stack = np.stack([ix, iy, iz], axis=-1).astype(np.int64)
    stack.setflags(write=False)
    return stack


def _apply_M_to_kgrid_indices(M, nk):
    """
    Builds the flat-index map ``idx[k_flat] = (M @ k) mod N`` for the action of ``M`` on the k-grid (with grid-size
    scaling for non-cubic grids).

    :param M: The 3x3 integer matrix acting on k-indices.
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :return: The flat-index permutation array of length ``nx*ny*nz``.
    """
    nx, ny, nz = nk
    Ns = np.array([nx, ny, nz], dtype=np.int64)
    j = _grid_index_stack(nk)  # cached, read-only
    out = np.empty((nx, ny, nz, 3), dtype=np.int64)
    for i in range(3):
        s = np.zeros((nx, ny, nz), dtype=np.int64)
        for jj in range(3):
            if M[i, jj] != 0:
                s += (M[i, jj] * (Ns[i] // Ns[jj])) * j[..., jj]
        out[..., i] = s % Ns[i]
    return (out[..., 0] * (ny * nz) + out[..., 1] * nz + out[..., 2]).ravel()


def _apply_M_to_points(M, coords, nk):
    """
    Applies the k-grid action of ``M`` to a small set of integer grid coordinates, returning their flat indices
    ``(M @ coord) mod N`` (with the same grid-size scaling as :func:`_apply_M_to_kgrid_indices`). Used for the cheap
    O(K) signature pre-filter of the symmetry prune.

    :param M: The 3x3 integer matrix acting on k-indices.
    :param coords: Integer grid coordinates of shape ``(K, 3)``.
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :return: The flat indices of the mapped coordinates, shape ``(K,)``.
    """
    nx, ny, nz = nk
    Ns = np.array([nx, ny, nz], dtype=np.int64)
    out = np.empty_like(coords)
    for i in range(3):
        s = np.zeros(len(coords), dtype=np.int64)
        for jj in range(3):
            if M[i, jj] != 0:
                s += (M[i, jj] * (Ns[i] // Ns[jj])) * coords[:, jj]
        out[:, i] = s % Ns[i]
    return out[:, 0] * (ny * nz) + out[:, 1] * nz + out[:, 2]


def _translate_kgrid(idx_map, q, nk):
    """
    Composes a flat-index map with an integer grid translation ``q``.

    :param idx_map: An existing flat-index map over the k-grid.
    :param q: The integer translation vector ``(qx, qy, qz)``.
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :return: The translated flat-index map.
    """
    nx, ny, nz = nk
    qx, qy, qz = q
    iz = idx_map % nz
    iy = (idx_map // nz) % ny
    ix = idx_map // (ny * nz)
    ix = (ix + qx) % nx
    iy = (iy + qy) % ny
    iz = (iz + qz) % nz
    return ix * (ny * nz) + iy * nz + iz


# ============================================================================
# Solving for U


def _cluster_eigvals(d, tol):
    """
    Groups consecutive (sorted) eigenvalues that lie within ``tol`` of each other into degenerate clusters.

    :param d: The sorted eigenvalues.
    :param tol: The degeneracy tolerance.
    :return: A list of index lists, one per (near-)degenerate cluster.
    """
    clusters = []
    cur = [0]
    for i in range(1, len(d)):
        if abs(d[i] - d[i - 1]) < tol:
            cur.append(i)
        else:
            clusters.append(cur)
            cur = [i]
    clusters.append(cur)
    return clusters


# a grid-wide check judges every GRID_CHECK_STRIDE-th momentum first, then blocks whose temporaries stay in the cache
GRID_CHECK_STRIDE = 61
GRID_CHECK_BLOCK = 4096


def _similarity_holds_on_grid(U, Hk_eff, Hg, atol):
    r"""
    Returns whether :math:`H_g(\mathbf{k}) = U H(\mathbf{k}) U^\dagger` holds at every momentum, with the verdict
    of ``np.allclose(Hg, U Hk_eff U^dagger, atol=atol)``. The transform is one matrix product of the field, flattened
    over its orbital pair, with :math:`U \otimes U^*`. Every :data:`GRID_CHECK_STRIDE`-th momentum is judged
    first, then the grid in blocks of :data:`GRID_CHECK_BLOCK` momenta; the first part that fails ends the check.

    :param U: The orbital matrix of shape ``(norb, norb)``.
    :param Hk_eff: The (effective) source Hamiltonian field of shape ``(nx, ny, nz, norb, norb)``.
    :param Hg: The target Hamiltonian field of the same shape.
    :param atol: Absolute tolerance of the comparison.
    :return: Whether the relation holds.
    """
    norb = U.shape[0]
    pair = np.kron(U, U.conj()).T
    source, target = Hk_eff.reshape(-1, norb * norb), Hg.reshape(-1, norb * norb)
    parts = [slice(None, None, GRID_CHECK_STRIDE)]
    parts += [slice(start, start + GRID_CHECK_BLOCK) for start in range(0, len(source), GRID_CHECK_BLOCK)]
    return all(np.allclose(target[part], source[part] @ pair, atol=atol) for part in parts)


def _canonicalize_sign_gauge(U, Hk_eff, Hg, atol):
    """
    Apply a left sign-diagonal `D` (entries +/-1) to `U` to produce `D U` with as few
    negative-entry signs as possible, subject to the constraint that `D U` still
    satisfies `(D U) Hk_eff (D U)^dag == Hg`. This is a clean gauge-fix that selects
    among centralizer-equivalent solutions, removing arbitrary global-sign choices
    made by the upstream solver.

    The valid sign-diagonals D are exactly those in the centralizer of Hk_eff:
    `D Hk_eff D = Hk_eff`. For generic Hermitian Hk_eff the centralizer is just
    `{+I, -I}`, but for block-diagonal or special H it can be larger (up to
    `{±1}^norb`). We try all `2^norb` sign-diagonals and pick the one minimizing
    the count of negative entries in `D U` (ties broken by preferring fewer changes
    from the identity diagonal). For norb up to ~6 this is cheap; beyond that we
    fall back to a row-major canonicalization.

    This change is purely a basis convention. It does not affect the validity of
    the symmetry: any D in the centralizer of Hk_eff yields a valid solution and
    gives identical results when applied to two-point quantities transforming as
    `M -> U M U^dag`. For four-point objects with the same lattice symmetry,
    GLOBAL sign flips (D = +/- I) also cancel (four U-factors), so this canonical
    form does not change four-point results either. It primarily makes the stored
    Us match the conventional unsigned-permutation form whenever that is consistent
    with the H equation, which is the form users expect for cubic-style symmetries
    in the t2g/eg basis.

    :param U: The candidate unitary to canonicalize.
    :param Hk_eff: The (effective) source Hamiltonian field the unitary acts on.
    :param Hg: The target Hamiltonian field the relation must reproduce.
    :param atol: Absolute tolerance for validating the sign-fixed unitary.
    :return: The canonicalized unitary ``D U`` (or ``U`` unchanged if no valid improvement is found).
    """
    norb = U.shape[0]
    if norb > 6:
        # Fall back to row canonicalization: scale each row by sign of its largest entry.
        out = U.copy()
        for i in range(norb):
            mags = np.abs(out[i])
            j = int(np.argmax(mags))
            if mags[j] > 1e-12 and out[i, j].real < 0:
                out[i] = -out[i]
        # Verify the result still solves (only the global-sign case is guaranteed safe).
        if _similarity_holds_on_grid(out, Hk_eff, Hg, atol):
            return out
        return U

    # Since U already solves the relation, (D U) Hk_eff (D U)^dag = D (U Hk_eff U^dag) D = D Hg D, so a sign-diagonal
    # D is valid iff D Hg D == Hg, i.e. signs[a]*signs[b] == 1 wherever Hg is nonzero. This cheap pattern check
    # pre-filters the 2^norb masks so the confirming full-grid check runs only for the few D in Hg's centralizer.
    hg_nonzero = np.abs(Hg).max(axis=(0, 1, 2)) > atol  # [norb, norb] nonzero orbital pattern
    best_U = U
    best_score = (int((U.real < -0.5).sum()), 0)  # (neg_count, dist_from_identity)
    for mask in range(1, 1 << norb):
        signs = np.array([(1 if not (mask >> i) & 1 else -1) for i in range(norb)], dtype=complex)
        if np.any(((signs[:, None] * signs[None, :]).real < 0) & hg_nonzero):
            continue  # D Hg D != Hg -> D not in the centralizer, skip without the full-grid check
        U_try = (signs[:, None]) * U
        # -U transforms the field exactly as U does, so the overall sign flip needs no check
        if mask != (1 << norb) - 1 and not _similarity_holds_on_grid(U_try, Hk_eff, Hg, atol):
            continue
        neg_count = int((U_try.real < -0.5).sum())
        dist = int((signs.real < 0).sum())  # number of rows we flipped
        score = (neg_count, dist)
        if score < best_score:
            best_score = score
            best_U = U_try
    return best_U


def _solve_U_for_op(Hg, Hk_eff, atol, ev_k=None, ev_g=None):
    """Find a unitary U such that Hg(k) = U @ Hk_eff(k) @ U^dag for every k.
    Returns U or None.

    When a solution exists, the returned U is canonicalized: among all
    centralizer-equivalent solutions (i.e. ``D U`` for ``D`` a sign-diagonal in
    the centralizer of ``Hk_eff``), the one with the fewest negative entries is
    returned. This makes the output independent of any global-sign choice the
    inner gauge-fixing routine happens to make and matches the conventional
    unsigned-permutation form whenever it is consistent with the H equation.

    :param Hg: The target Hamiltonian field of shape ``(nx, ny, nz, norb, norb)``.
    :param Hk_eff: The (effective) source Hamiltonian field of the same shape.
    :param atol: Absolute tolerance for validating the relation.
    :param ev_k: Optional precomputed ``eigvalsh(Hk_eff)`` (the caller knows it is ``+/- ev`` of ``H``).
    :param ev_g: Optional precomputed ``eigvalsh(Hg)`` (the caller knows it is ``ev`` reindexed by the grid action).
    :return: A canonicalized unitary ``U`` solving the relation, or None if none exists.
    """
    norb = Hg.shape[-1]
    if ev_k is None:
        ev_k = np.linalg.eigvalsh(Hk_eff)
    if ev_g is None:
        ev_g = np.linalg.eigvalsh(Hg)
    if not np.allclose(ev_k, ev_g, atol=10 * atol):
        return None

    # Single-orbital short-circuit: U is a 1x1 unitary (a phase). For Hermitian Hg/Hk_eff with matching spectra,
    # U = [[1]] always works (any U(1) phase satisfies it; pick the canonical one), and avoids np.diff on an empty axis.
    if norb == 1:
        U_simple = np.eye(1, dtype=complex)
        if _similarity_holds_on_grid(U_simple, Hk_eff, Hg, atol):
            return U_simple
        return None

    nx, ny, nz = ev_k.shape[:3]
    gaps = np.diff(ev_k, axis=-1).min(axis=-1)
    order = np.argsort(gaps.ravel())[::-1]

    for flat in order[:8]:
        i0, j0, k0 = np.unravel_index(flat, (nx, ny, nz))
        d_k, V = np.linalg.eigh(Hk_eff[i0, j0, k0])
        d_g, W = np.linalg.eigh(Hg[i0, j0, k0])
        if not np.allclose(d_k, d_g, atol=10 * atol):
            continue
        clusters = _cluster_eigvals(d_k, tol=max(100 * atol, 1e-7))

        # Always try the simple choice first
        U_simple = W @ V.conj().T
        if _similarity_holds_on_grid(U_simple, Hk_eff, Hg, atol):
            return _canonicalize_sign_gauge(U_simple, Hk_eff, Hg, atol)

        # Gauge fix (non-degenerate or block-diagonal)
        if all(len(c) == 1 for c in clusters):
            U_cand = _fix_phases_nondegenerate(V, W, Hk_eff, Hg, (i0, j0, k0), atol)
        else:
            U_cand = _fix_gauge_degenerate(V, W, clusters, Hk_eff, Hg, atol)
        if U_cand is not None:
            if _similarity_holds_on_grid(U_cand, Hk_eff, Hg, atol):
                return _canonicalize_sign_gauge(U_cand, Hk_eff, Hg, atol)
    return None


def _fix_phases_nondegenerate(V, W, Hk_eff, Hg, k0, atol):
    r"""
    Determines the eigenvector phases :math:`\phi` so that :math:`U = W \mathrm{diag}(\phi) V^\dagger` solves the
    symmetry relation globally, for the non-degenerate-spectrum case (constraint at any ``k1``:
    :math:`\mathrm{diag}(\phi) A \mathrm{diag}(\phi^*) = B` with ``A = V^dag Hk_eff[k1] V``, ``B = W^dag Hg[k1] W``).

    :param V: Eigenvectors of ``Hk_eff`` at the reference point.
    :param W: Eigenvectors of ``Hg`` at the reference point.
    :param Hk_eff: The (effective) source Hamiltonian field.
    :param Hg: The target Hamiltonian field.
    :param k0: The reference k-point index triplet (excluded when sampling test points).
    :param atol: Absolute tolerance for validating the relation.
    :return: The solving unitary ``U``, or None if no consistent phase set is found.
    """
    norb = V.shape[0]
    nx, ny, nz = Hk_eff.shape[:3]
    rng = np.random.default_rng(42)
    for trial in range(64):
        i1, j1, k1 = (rng.integers(nx), rng.integers(ny), rng.integers(nz))
        if (i1, j1, k1) == k0:
            continue
        A = V.conj().T @ Hk_eff[i1, j1, k1] @ V
        B = W.conj().T @ Hg[i1, j1, k1] @ W
        phi = np.ones(norb, dtype=complex)
        ok = True
        for r in range(1, norb):
            found = False
            for col in range(norb):
                if col == r:
                    continue
                if abs(A[r, col]) > 1e-4 and abs(phi[col]) > 1e-8:
                    val = B[r, col] / A[r, col] * phi[col]
                    m = abs(val)
                    if m < 1e-8:
                        continue
                    phi[r] = val / m
                    found = True
                    break
            if not found:
                ok = False
                break
        if not ok:
            continue
        U_try = W @ np.diag(phi) @ V.conj().T
        if _similarity_holds_on_grid(U_try, Hk_eff, Hg, atol):
            return U_try
    return None


def _fix_gauge_degenerate(V, W, clusters, Hk_eff, Hg, atol):
    r"""
    Solves for the block-diagonal unitary ``R`` (one block per degenerate cluster) such that
    :math:`U = W R V^\dagger` solves the symmetry relation, by assembling linear constraints ``A R = R B`` at several
    sampled k-points and taking the null-space solution.

    :param V: Eigenvectors of ``Hk_eff`` at the reference point.
    :param W: Eigenvectors of ``Hg`` at the reference point.
    :param clusters: The degenerate-eigenvalue clusters (see :func:`_cluster_eigvals`).
    :param Hk_eff: The (effective) source Hamiltonian field.
    :param Hg: The target Hamiltonian field.
    :param atol: Absolute tolerance (unused directly; kept for signature consistency).
    :return: The solving unitary ``U``, or None if the constraints have no consistent solution.
    """
    norb = V.shape[0]
    nx, ny, nz = Hk_eff.shape[:3]
    rng = np.random.default_rng(123)
    n_kpts = 8
    k_pts = [(rng.integers(nx), rng.integers(ny), rng.integers(nz)) for _ in range(n_kpts)]
    # Block-diagonal entries' positions in vec(R) (column-major):
    cols = []
    for c in clusters:
        for ji in c:
            for ii in c:
                cols.append(ji * norb + ii)
    cols = np.array(cols, dtype=int)
    rows = []
    I = np.eye(norb)
    for kp in k_pts:
        A = V.conj().T @ Hk_eff[kp] @ V
        B = W.conj().T @ Hg[kp] @ W
        M_ab = np.kron(I, A) - np.kron(B.T, I)
        rows.append(M_ab[:, cols])
    stacked = np.vstack(rows)
    try:
        _, S, Vh = np.linalg.svd(stacked, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if len(S) == 0 or S[-1] > 1e-4:
        return None
    rvec = Vh[-1].conj()
    R = np.zeros((norb, norb), dtype=complex)
    idx = 0
    for c in clusters:
        b = len(c)
        block = rvec[idx : idx + b * b].reshape(b, b, order="F")
        try:
            u_, _, v_ = np.linalg.svd(block)
        except np.linalg.LinAlgError:
            return None
        block_u = u_ @ v_
        for jj, j_orig in enumerate(c):
            for ii, i_orig in enumerate(c):
                R[i_orig, j_orig] = block_u[ii, jj]
        idx += b * b
    return W @ R @ V.conj().T


# ============================================================================
# Symmetry discovery


def _canon_U_bytes(U):
    """
    Produces a canonical (global-phase-fixed, rounded) byte representation of a unitary for deduplication.

    :param U: The unitary matrix to canonicalize.
    :return: The canonical byte string identifying ``U`` up to a global phase.
    """
    flat = U.ravel()
    mags = np.abs(flat)
    i_pivot = np.where(mags > mags.max() - 1e-4)[0][0]
    Uc = U / (flat[i_pivot] / mags[i_pivot]) if mags[i_pivot] > 1e-12 else U.copy()
    Uc[np.abs(Uc) < 1e-5] = 0
    return (np.round(Uc.real, 4) + 1j * np.round(Uc.imag, 4)).tobytes()


def _discover_symmetries(H, atol, verbose=False):
    """
    Discovers the translation-free unitary and anti-unitary symmetries ``(M, U, conj)`` of the Hamiltonian ``H``,
    i.e. every ``H(M k) = U H(k)^{[*]} U^dagger``, deduplicated by their action (grid index map + conj + U up to a
    phase). Every grid-compatible integer matrix first has to reproduce the sorted eigenvalues of ``H`` at a few
    generic k-points (a cheap necessary condition) before the U-solver runs on the whole grid.

    :param H: The Hamiltonian field of shape ``(nx, ny, nz, norb, norb)``.
    :param atol: Absolute tolerance for symmetry validation.
    :param verbose: If True, print discovery diagnostics.
    :return: A tuple ``(ops, n_ops)`` of the list of discovered operation dicts and their count.
    """
    nx, ny, nz, norb, _ = H.shape
    nk = (nx, ny, nz)
    M_candidates = [M for M in _enumerate_integer_matrices() if M_preserves_grid(M, nk)]

    ev = np.linalg.eigvalsh(H)
    ev_flat = ev.reshape(-1, norb)
    H_flat = H.reshape(-1, norb, norb)
    probe = np.random.default_rng(0).choice(ev_flat.shape[0], size=min(8, ev_flat.shape[0]), replace=False)
    probe_coords = _grid_index_stack(nk).reshape(-1, 3)[probe]

    ops = []
    seen_actions = set()
    for M in M_candidates:
        if not np.allclose(ev_flat[_apply_M_to_points(M, probe_coords, nk)], ev_flat[probe], atol=10 * atol):
            continue
        idx_map = _apply_M_to_kgrid_indices(M, nk)
        Hg = H_flat[idx_map].reshape(H.shape)
        ev_g = ev_flat[idx_map].reshape(ev.shape)  # eigvalsh(Hg) = ev reindexed by the grid action
        for conj in (False, True):
            U = _solve_U_for_op(Hg, H.conj() if conj else H, atol, ev_k=ev, ev_g=ev_g)
            if U is None:
                continue
            action_key = (idx_map.tobytes(), conj, _canon_U_bytes(U))
            if action_key in seen_actions:
                continue
            seen_actions.add(action_key)
            ops.append({"M": M.copy(), "q": np.zeros(3, dtype=np.int64), "U": U, "sigma": 1, "conj": conj})
    if verbose:
        print(f"  Integer matrices: {len(M_candidates)} grid-compatible; validated operations: {len(ops)}")
    return ops, len(ops)


# ============================================================================
# Group elements

_grid_action_cache = {}


def _grid_action_bytes(M, q, nk):
    """
    Returns canonical bytes encoding the combined action of ``(M, q)`` on the k-grid, cached by ``(M, q, nk)``.

    :param M: The 3x3 integer matrix.
    :param q: The integer translation vector.
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :return: The byte string encoding the resulting flat-index map.
    """
    key = (M.tobytes(), q.tobytes(), tuple(nk))
    cached = _grid_action_cache.get(key)
    if cached is not None:
        return cached
    idx = _apply_M_to_kgrid_indices(M, nk)
    idx = _translate_kgrid(idx, tuple(q), nk)
    out = idx.tobytes()
    # Bound the cache size to avoid unbounded growth across runs.
    if len(_grid_action_cache) > 200000:
        _grid_action_cache.clear()
    _grid_action_cache[key] = out
    return out


def _clear_grid_action_cache():
    """
    Clears the module-level grid-action byte cache.

    :return: None.
    """
    _grid_action_cache.clear()


class _GroupElement:
    """
    A single discovered symmetry operation ``(M, q, U, sigma, conj)`` acting on the k-grid and orbital space, with
    hashing/equality based on its canonical grid action and (phase-fixed) orbital unitary so that operations with the
    same effect compare equal.
    """

    __slots__ = ("M", "q", "U", "sigma", "conj", "nk", "_key")

    def __init__(self, M, q, U, sigma, conj, nk):
        """
        Stores the operation and precomputes its canonical action key for hashing/equality.

        :param M: The 3x3 integer matrix acting on k-indices.
        :param q: The integer translation vector.
        :param U: The orbital-space unitary (canonicalized up to a global phase).
        :param sigma: The antisymmetry sign (``+1`` or ``-1``).
        :param conj: Whether the operation is anti-unitary (complex conjugation).
        :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
        """
        self.M = np.asarray(M, dtype=np.int64)
        self.q = np.asarray(q, dtype=np.int64)
        self.nk = tuple(int(x) for x in nk)
        # Canonicalize U up to global phase.
        U = np.asarray(U, dtype=complex)
        flat = U.ravel()
        mags = np.abs(flat)
        max_mag = mags.max()
        candidates = np.where(mags > max_mag - 1e-4)[0]
        idx_pivot = candidates[0]
        if abs(flat[idx_pivot]) > 1e-12:
            phase = flat[idx_pivot] / abs(flat[idx_pivot])
            U = U / phase
        self.U = U
        self.sigma = int(sigma)
        self.conj = bool(conj)
        # Key: the GRID ACTION, sigma, conj, and U rounded to 4 decimals (+0 maps -0.0 to 0.0). Using the grid action
        # (not raw M, q) merges operations with different (M, q) but identical effect on the discrete grid.
        Ur = np.round(self.U, 4) + (0.0 + 0.0j)
        grid_key = _grid_action_bytes(self.M, self.q, self.nk)
        self._key = (grid_key, self.sigma, self.conj, Ur.tobytes())

    def __eq__(self, other):
        """
        Equality based on the canonical action key (grid action, sigma, conj, phase-fixed U). See :meth:`__init__`.
        """
        return isinstance(other, _GroupElement) and self._key == other._key

    def __hash__(self):
        """
        Hash of the canonical action key (consistent with :meth:`__eq__`).
        """
        return hash(self._key)

    @staticmethod
    def identity(norb, nk):
        """
        Builds the identity group element (identity matrix, zero translation, identity unitary, ``sigma=+1``).

        :param norb: Number of orbitals.
        :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
        :return: The identity :class:`_GroupElement`.
        """
        return _GroupElement(
            np.eye(3, dtype=np.int64), np.zeros(3, dtype=np.int64), np.eye(norb, dtype=complex), +1, False, nk
        )


def _compose(ga, gb, nk):
    """
    Composes two group elements, ``g = ga . gb`` (apply ``gb`` first, then ``ga``).

    :param ga: The outer group element.
    :param gb: The inner group element.
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :return: The composed :class:`_GroupElement`.
    """
    Ns = np.array(nk, dtype=np.int64)
    M = ga.M @ gb.M
    q = ((ga.M * (Ns[:, None] // Ns[None, :])) @ gb.q + ga.q) % Ns  # M[i, j] acts on the grid with N_i / N_j
    sigma = ga.sigma * gb.sigma
    conj = ga.conj ^ gb.conj
    Ub = gb.U if not ga.conj else gb.U.conj()
    U = ga.U @ Ub
    return _GroupElement(M, q, U, sigma, conj, nk)


def _inverse(g, nk):
    """
    Computes the inverse of a group element.

    :param g: The group element to invert.
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :return: The inverse :class:`_GroupElement`.
    """
    Ns = np.array(nk, dtype=np.int64)
    M_inv = np.linalg.inv(g.M.astype(float))
    M_inv = np.round(M_inv).astype(np.int64)
    q_inv = (-(M_inv * (Ns[:, None] // Ns[None, :])) @ g.q) % Ns
    U_inv = g.U.conj().T if not g.conj else g.U.T
    return _GroupElement(M_inv, q_inv, U_inv, g.sigma, g.conj, nk)


def close_group(ops_raw, norb, nk, max_size=10000):
    """
    Closes the discovered raw operations under composition (including the identity) to form the full symmetry group,
    up to a maximum size safeguard.

    :param ops_raw: The list of discovered operation dicts.
    :param norb: Number of orbitals.
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :param max_size: Maximum allowed group size before bailing out with a ``RuntimeWarning`` (the set is then not
        closed).
    :return: The closed set of :class:`_GroupElement`.
    """
    group = {_GroupElement.identity(norb, nk)}
    for o in ops_raw:
        group.add(_GroupElement(o["M"], o["q"], o["U"], o["sigma"], o["conj"], nk))

    def done():
        if len(group) >= max_size:
            message = f"Symmetry group closure stopped at {len(group)} elements, the set is not closed."
            warnings.warn(message, RuntimeWarning)
        return group

    changed = True
    while changed and len(group) < max_size:
        changed = False
        gl = list(group)
        for a in gl:
            for b in gl:
                p = _compose(a, b, nk)
                if p not in group:
                    group.add(p)
                    changed = True
                    if len(group) >= max_size:
                        return done()
    return done()


# ============================================================================
# Orbit collapse and reconstruction


def _ordered(group, nk):
    """
    Lists a group deterministically: the identity first, the rest sorted by their canonical keys. Set iteration order
    depends on the process's hash seed, so an argmin over this list picks the same carrier in every process.

    :param group: The group elements (iterable of :class:`_GroupElement`, containing the identity).
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :return: The elements as a list, identity first.
    """
    identity = _GroupElement.identity(next(iter(group)).U.shape[0], nk)
    return [identity] + sorted((g for g in group if g != identity), key=lambda g: g._key)


def _g_action_on_kgrid(g, nk):
    """
    Returns the flat-index map of a group element's combined ``(M, q)`` action on the k-grid.

    :param g: The group element.
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :return: The flat-index permutation array.
    """
    idx = _apply_M_to_kgrid_indices(g.M, nk)
    return _translate_kgrid(idx, tuple(g.q), nk)


def _point_like_elements(group, nk: tuple) -> list:
    r"""
    Lists the point-like elements of a closed symmetry group, the identity first (see :func:`_ordered`): the
    unitary, sign-free (``sigma = +1``) elements without translation whose integer matrix :math:`M` is unimodular on
    the axes with more than one point.

    :param group: The closed symmetry group (iterable of group elements).
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :return: The point-like elements.
    """
    active = [axis for axis in range(3) if nk[axis] > 1]

    def point_like(g) -> bool:
        translation_free = all(int(g.q[axis]) % nk[axis] == 0 for axis in active)
        unimodular = abs(round(np.linalg.det(g.M[np.ix_(active, active)]))) == 1
        return not g.conj and g.sigma == 1 and translation_free and unimodular

    return _ordered([g for g in group if point_like(g)], nk)


def _real_space_action(g, nk: tuple) -> np.ndarray:
    r"""
    Returns the flat-index map of a point-like element on the real-space grid, :math:`\mathbf{R} \to
    M^{-T}\mathbf{R}` on the axes with more than one point: the action under which the Fourier transform of a tensor
    the element leaves invariant transforms with the element's orbital unitary. It is the element's momentum action
    only for a signed permutation of the axes.

    :param g: The group element.
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :return: The flat index of the image of every flat grid index.
    """
    active = [axis for axis in range(3) if nk[axis] > 1]
    block = np.ix_(active, active)
    m_inv = np.eye(3, dtype=np.int64)
    m_inv[block] = np.rint(np.linalg.inv(g.M[block])).astype(np.int64)
    return np.ravel_multi_index(tuple((_grid_index_stack(nk).reshape(-1, 3) @ m_inv % nk).T), nk)


def point_group_actions(group, nk: tuple, real_space: bool = False) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Returns the actions of the point-like elements of a closed symmetry group (see :func:`_point_like_elements`),
    the identity first: per element the flat index its action takes every flat grid index to, on the momentum grid
    (:math:`\mathbf{k} \to M\mathbf{k}`) or, with ``real_space``, on the real-space grid (see
    :func:`_real_space_action`), and its orbital unitary. A two-index tensor the group leaves invariant obeys
    :math:`T(g\,\mathbf{x}) = U_g T(\mathbf{x}) U_g^\dagger` under either action.

    :param group: The closed symmetry group (iterable of group elements).
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :param real_space: Whether the maps act on the real-space grid instead of the momentum grid.
    :return: ``(maps, us)`` of shapes ``(n_g, nktot)`` and ``(n_g, nb, nb)``.
    """
    elements = _point_like_elements(group, nk)
    action = _real_space_action if real_space else _g_action_on_kgrid
    return np.stack([action(g, nk) for g in elements]), np.stack([g.U for g in elements])


def project_onto_point_group(
    mat: np.ndarray,
    maps: np.ndarray,
    us: np.ndarray,
    rows: np.ndarray | None = None,
    targets: np.ndarray | None = None,
) -> np.ndarray:
    r"""
    Returns the average of a two-index tensor over the actions of a point group (see :func:`point_group_actions`),
    :math:`\frac{1}{n_g} \sum_g U_g T(g^{-1}\mathbf{x}) U_g^\dagger`: the part of the tensor that obeys
    :math:`T(g\,\mathbf{x}) = U_g T(\mathbf{x}) U_g^\dagger`, which an invariant tensor equals.

    With ``rows`` the tensor is zero outside those grid points and ``mat`` holds them alone. Irreducible points
    weighted by the sizes of their stars then give the unfold of an invariant tensor: every point of a star holds the
    image of its irreducible point, averaged over the elements that take the irreducible point there (its stabilizer).
    With ``targets`` only those grid points of the average are returned; they must hold every image of ``rows`` (the
    stars of irreducible points), and each holds the bits of the same point of the whole average.

    :param mat: The tensor ``[x, o1, o2, ...]`` over the flat grid, or over ``rows``.
    :param maps: The flat-index maps of the elements, shape ``(n_g, nktot)``.
    :param us: The orbital unitaries of the elements, shape ``(n_g, nb, nb)``.
    :param rows: The flat grid indices of the points ``mat`` holds, or ``None`` for the whole grid.
    :param targets: The flat grid indices of the points to return, or ``None`` for the whole grid.
    :return: The average over the whole grid (over ``targets``, in their order), a new array of the dtype of ``mat``.
    :raises ValueError: If an image of ``rows`` lies outside ``targets``.
    """
    position = None
    if targets is not None:
        position = np.full(maps.shape[1], -1)
        position[targets] = np.arange(len(targets))
    out = np.zeros((maps.shape[1] if targets is None else len(targets), *mat.shape[1:]), dtype=mat.dtype)
    # the orbital axes last, so that the rotations broadcast over any trailing axes
    source, target = np.moveaxis(mat, (1, 2), (-2, -1)), np.moveaxis(out, (1, 2), (-2, -1))
    for idx, u in zip(maps, us.astype(mat.dtype)):
        images = idx if rows is None else idx[rows]
        if position is not None:
            images = position[images]
            if np.any(images < 0):
                raise ValueError("An image of the rows lies outside the targets.")
        target[images] += u @ source @ u.conj().T
    out /= len(maps)
    return out


def point_group_orbits(group, nk: tuple) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Collapses the real-space grid into the orbits of the point-like part of a closed symmetry group (see
    :func:`_point_like_elements`), each element acting as in :func:`_real_space_action`. Returns, per flat grid
    index, the smallest flat index of its orbit and the orbital unitary of the element carrying that representative
    onto the index, so that :math:`T(\mathbf{R}) = U_{\mathbf{R}} T(\mathbf{R}_{\mathrm{rep}})
    U^\dagger_{\mathbf{R}}` for a two-index tensor (four-index tensors transform with the same unitary on every leg
    pair).

    :param group: The closed symmetry group (iterable of group elements).
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :return: ``(rep, us)`` of shapes ``(nktot,)`` and ``(nktot, nb, nb)``.
    """
    elements = _point_like_elements(group, nk)
    idx_maps = np.stack([_real_space_action(g, nk) for g in elements])
    carriers = [_inverse(g, nk).U for g in elements]
    us = np.asarray(carriers)[idx_maps.argmin(axis=0)]
    return idx_maps.min(axis=0), us


def stabilizer_unitaries(group, nk: tuple, points: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    r"""
    Returns, for every unitary, sign-free element of a closed symmetry group, the positions among ``points`` that the
    element leaves fixed on the grid, together with its orbital unitary. Averaging :math:`U T U^\dagger` over the
    elements that fix a momentum projects a two-index tensor there onto the ones the group leaves invariant.

    :param group: The closed symmetry group (iterable of group elements).
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :param points: Flat grid indices, e.g. the irreducible representatives.
    :return: One ``(positions, U)`` pair per element, the identity first.
    """
    points = np.asarray(points)
    return [
        (np.flatnonzero(_g_action_on_kgrid(g, nk)[points] == points), g.U)
        for g in _ordered(group, nk)
        if not g.conj and g.sigma == 1
    ]


def forced_multiplicity(group, nk: tuple, parity: int | None = None) -> int:
    r"""
    Returns the largest dimension of the irreducible representations of a closed symmetry group, i.e. the largest
    eigenvalue multiplicity the group forces on any operator commuting with it. With ``parity`` only the
    representations in which the momentum inversion :math:`\mathbf{k} \to -\mathbf{k}` acts as ``parity`` count, when
    the group contains the inversion. The dimensions are read off the regular representation: a random symmetric
    matrix averaged over the left action of the group has one eigenvalue per irreducible representation and copy,
    each as often as the representation's dimension.

    :param group: The closed symmetry group (iterable of :class:`_GroupElement`, containing the identity).
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :param parity: The inversion eigenvalue (+1 or -1) the representations must carry, or ``None`` for all of them.
    :return: The largest forced multiplicity (1 for an abelian group).
    """
    elements = _ordered(group, nk)
    index = {g._key: i for i, g in enumerate(elements)}
    left = np.zeros((len(elements),) * 3)
    for a, ga in enumerate(elements):
        for b, gb in enumerate(elements):
            left[a, index[_compose(ga, gb, nk)._key], b] = 1.0
    x = np.random.default_rng(0).standard_normal(left.shape[1:])
    averaged = np.einsum("aij,jk,alk->il", left, x + x.T, left)
    inversion_key = (_grid_action_bytes(-np.eye(3, dtype=np.int64), np.zeros(3, dtype=np.int64), nk),)
    inversion = index.get(inversion_key + elements[0]._key[1:])
    if parity is not None and inversion is not None:
        values, vectors = np.linalg.eigh(left[inversion])
        vectors = vectors[:, np.isclose(values, parity)]
        averaged = vectors.T @ averaged @ vectors
    values = np.linalg.eigvalsh(averaged)
    if values.size == 0:
        return 1
    breaks = np.flatnonzero(np.diff(values) > 1e-8 * max(np.abs(values).max(), 1.0)) + 1
    return int(np.diff(np.concatenate(([0], breaks, [values.size]))).max())


def _orbit_collapse(H, group):
    """
    Collapses the k-grid into symmetry orbits under the closed group, choosing the smallest flat index as each
    orbit's representative, and records the group element mapping each k back to its representative.

    :param H: The Hamiltonian field of shape ``(nx, ny, nz, norb, norb)``.
    :param group: The closed symmetry group (iterable of :class:`_GroupElement`).
    :return: A tuple ``(orbit_min, trans)`` of the per-k representative flat-index field and the per-k inverse
        transformation elements.
    """
    nx, ny, nz, norb, _ = H.shape
    nk = (nx, ny, nz)
    nktot = nx * ny * nz
    g_list = _ordered(group, nk)
    idx_maps = np.stack([_g_action_on_kgrid(g, nk) for g in g_list], axis=0)
    orbit_min = idx_maps.min(axis=0)
    g_to_rep = np.argmin(idx_maps, axis=0)
    inv_cache = [_inverse(g, nk) for g in g_list]
    trans = np.array([inv_cache[g_to_rep[k]] for k in range(nktot)], dtype=object)
    return orbit_min, trans


# ============================================================================
# Public API


def get_symmetry_reduction(H, atol=1e-8, verbose=False, include_antiunitary=False):
    r"""
    Discovers the symmetries of ``H[kx, ky, kz, o1, o2]`` (on the primitive reciprocal-lattice grid) and produces an
    irreducible-BZ reduction together with reconstruction callables.

    :param H: Hamiltonian of shape ``(nx, ny, nz, norb, norb)`` in the primitive reciprocal-lattice basis.
    :param atol: Absolute tolerance for symmetry validation.
    :param verbose: If True, print diagnostics about discovery and group closure.
    :param include_antiunitary: If False (default), anti-unitary symmetries (``conj=True``, e.g. time-reversal-like
        :math:`H(\mathbf{k}) = H(\mathbf{k})^*`) are discarded after discovery. They are valid symmetries of H, but for
        frequency-dependent objects they additionally require a Matsubara-frequency flip :math:`\imath\omega \to
        -\imath\omega` that the FBZ-mapping path does not perform; keep the default unless reducing a strictly static
        quantity (such as H itself or a band structure). Anti-symmetries (``sigma = -1``) and operations with a
        reciprocal translation (``q != 0``) are discarded in any case: neither is a symmetry of the correlation
        functions the zone is used for.
    :return: A dict with keys ``'group'`` (the discovered :class:`_GroupElement` list), ``'irrk_ind'`` (flat IBZ
        representative indices), ``'fbz2irrk'`` (per-k representative field), ``'expand'`` (callable mapping IBZ
        Hamiltonian values to the full BZ), ``'expand_tensor'`` (callable for arbitrary-rank tensors with per-axis
        ket/bra character), ``'generators'`` (raw discovered ops), ``'n_ibz'``, ``'n_fbz'``, and the per-k transform
        data ``'pos_in_irrk'``, ``'Us'``, ``'sigmas'``, ``'conjs'``.
    """
    # Reset the grid-action cache (in case nk changes between calls).
    _clear_grid_action_cache()
    nx, ny, nz, norb, _ = H.shape
    nk = (nx, ny, nz)
    nktot = nx * ny * nz

    if verbose:
        print(f"H shape: {H.shape}, grid {nk}, {norb} orbitals")

    ops_raw, n_found = _discover_symmetries(H, atol, verbose=verbose)
    if verbose:
        print(f"  Validated operations: {n_found}")

    if not include_antiunitary:
        n_pre = len(ops_raw)
        ops_raw = [op for op in ops_raw if not op.get("conj", False)]
        if verbose:
            print(f"  Anti-unitary ops dropped: {n_pre - len(ops_raw)}; kept {len(ops_raw)}")

    group = close_group(ops_raw, norb, nk)
    if verbose:
        print(f"  Closed group size: {len(group)}")

    parent, trans = _orbit_collapse(H, group)
    irrk_set = sorted(set(int(p) for p in parent))
    irrk_ind = np.array(irrk_set, dtype=np.int64)
    rep_to_pos = {r: i for i, r in enumerate(irrk_set)}
    pos_in_irrk = np.array([rep_to_pos[int(p)] for p in parent], dtype=np.int64)

    sigmas = np.array([t.sigma for t in trans], dtype=float).reshape(nx, ny, nz)
    conjs = np.array([t.conj for t in trans], dtype=bool).reshape(nx, ny, nz)
    Us = np.stack([t.U for t in trans]).reshape(nx, ny, nz, norb, norb)

    def expand(H_ibz):
        """
        Reconstructs the full-BZ Hamiltonian from its IBZ values by applying the per-k transformation
        ``(sigma_k, U_k, conj_k)``.

        :param H_ibz: IBZ Hamiltonian values of shape ``(n_ibz, norb, norb)``, ordered to match ``irrk_ind``.
        :return: The full-BZ Hamiltonian of shape ``(nx, ny, nz, norb, norb)``.
        """
        H_parents = H_ibz[pos_in_irrk].reshape(nx, ny, nz, norb, norb)
        H_eff = np.where(conjs[..., None, None], H_parents.conj(), H_parents)
        Udag = Us.conj().transpose(0, 1, 2, 4, 3)
        out = np.einsum("...ij,...jk,...kl->...il", Us, H_eff, Udag)
        out *= sigmas[..., None, None]
        return out

    def expand_tensor(T_ibz, kind="kb", sigma_power=1):
        r"""T_ibz: shape (n_ibz, norb, ..., norb) with len(kind) orbital axes.
        kind: string of 'k' (ket: U-contracted) and 'b' (bra: U^dag-contracted)
              per orbital axis. Shortcuts:
                'ket-bra' = 'kb'  (Hamiltonian / Green's function)
                'vertex'  = 'rank4' = 'kkbb'
        sigma_power: power of sigma multiplying the result. For H itself: 1.
                     For quantities built from 2 H's or 2 G's: effectively 0
                     (since sigma^2 = 1).

        Per-axis contraction:
            'k' (ket):  T_new[out, ...] = U[out, in]    * T[in, ...]
            'b' (bra):  T_new[out, ...] = U^dag[in, out] * T[in, ...]
                                        = conj(U[out, in]) * T[in, ...]
        i.e. both branches contract U (or U.conj()) with the SAME index pattern
        (out_letter, in_letter). The only difference is the U vs U.conj() choice.

        Shortcut conventions (alphabetical orbital index order a, b, c, d):
            'ket-bra' / 'kb'     :  1-particle propagator G_ab (a annihilation, b creation)
            'vertex'  / 'rank4'  :  2-particle Green's function G_abcd with operator
                                    ordering :math:`\langle c_a c^\dagger_b c_c c^\dagger_d\rangle` ->
                                    alternating annihilation/creation -> 'kbkb'.

        :param T_ibz: IBZ tensor values of shape ``(n_ibz, norb, ..., norb)`` with ``len(kind)`` orbital axes.
        :param kind: Per-axis character string of ``'k'`` (ket) / ``'b'`` (bra), or a shortcut (``"ket-bra"``,
            ``"vertex"``, ``"rank4"``).
        :param sigma_power: Power of ``sigma`` multiplying the result (1 for H itself, effectively 0 for quantities
            built from two H's/G's).
        :return: The full-BZ tensor with leading momentum axes ``(nx, ny, nz)`` followed by the transformed orbitals.
        :raises ValueError: If ``kind`` is invalid or ``T_ibz``'s rank/orbital sizes do not match it.
        """
        shortcuts = {"ket-bra": "kb", "vertex": "kbkb", "rank4": "kbkb"}
        if isinstance(kind, str) and kind in shortcuts:
            kind = shortcuts[kind]
        if not isinstance(kind, str) or not all(c in "kb" for c in kind):
            raise ValueError(f"kind must be 'k'/'b' chars or a shortcut; got {kind!r}")
        n_oax = len(kind)
        if T_ibz.ndim != 1 + n_oax:
            raise ValueError(f"T_ibz has {T_ibz.ndim} axes, expected 1+{n_oax}")
        for ax in range(n_oax):
            if T_ibz.shape[1 + ax] != norb:
                raise ValueError(f"T_ibz orb axis {ax} has size {T_ibz.shape[1+ax]}, expected {norb}")
        T_parents = T_ibz[pos_in_irrk].reshape((nx, ny, nz) + (norb,) * n_oax)
        bcast = (slice(None),) * 3 + (None,) * n_oax
        T_eff = np.where(conjs[bcast], T_parents.conj(), T_parents)
        in_letters = list(string.ascii_lowercase[:n_oax])
        out_letters = list(string.ascii_lowercase[n_oax : 2 * n_oax])
        operand_str = "KLM" + "".join(in_letters)
        operands = [T_eff]
        # For both 'k' and 'b' the index pattern is (out, in); the only difference is
        # that 'b' uses U.conj() (since U^dag[in, out] = conj(U[out, in])).
        for ax, c in enumerate(kind):
            if c == "k":
                operands.append(Us)
            else:
                operands.append(Us.conj())
            operand_str += f",KLM{out_letters[ax]}{in_letters[ax]}"
        out_str = "KLM" + "".join(out_letters)
        T_full = np.einsum(operand_str + "->" + out_str, *operands, optimize=True)
        if sigma_power != 0:
            T_full = T_full * (sigmas**sigma_power)[bcast]
        return T_full

    return {
        "group": list(group),
        "irrk_ind": irrk_ind,
        "fbz2irrk": parent.reshape(nx, ny, nz),
        "expand": expand,
        "expand_tensor": expand_tensor,
        "generators": ops_raw,
        "n_ibz": len(irrk_ind),
        "n_fbz": nktot,
        # Per-k transformation data, so callers can map other tensors without expand_tensor. For every FBZ point k:
        #   T_full(k) = sigma_k * U_k T(rep(k))^[*conj_k] U_k^dagger, rep(k) = pos_in_irrk[k_flat] -> irrk_ind position.
        "pos_in_irrk": pos_in_irrk,  # shape (nktot,), int - irrk_inv equivalent
        "Us": Us,  # shape (nx, ny, nz, norb, norb), complex
        "sigmas": sigmas,  # shape (nx, ny, nz), float (+/-1)
        "conjs": conjs,  # shape (nx, ny, nz), bool
    }


def _coordinate_mirror_matrix(axis: int) -> np.ndarray:
    """
    Builds the integer matrix of the single-axis coordinate mirror ``k_axis -> -k_axis`` (the identity on the other
    two axes), in the same lattice-basis convention as the discovery enumeration.

    :param axis: The reflected momentum axis (0, 1 or 2).
    :return: The 3x3 integer mirror matrix.
    """
    M = np.eye(3, dtype=np.int64)
    M[axis, axis] = -1
    return M


def _correlated_moments(H, orbitals: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    r"""
    Returns the correlated blocks :math:`[h(\mathbf{k})^n]_{oo}`, :math:`n = 1, \dots, N`, of the powers of the
    normalized Hamiltonian :math:`h = H / \max|H|` (:math:`N` the number of orbitals of ``H``), and the spectrum of
    :math:`h`. By the Cayley-Hamilton theorem the blocks with :math:`n < N` and the spectrum fix the correlated block
    of the resolvent :math:`[(z - H(\mathbf{k}))^{-1}]_{oo}` at every :math:`z`.

    :param H: The Hamiltonian field of shape ``(nx, ny, nz, norb, norb)``.
    :param orbitals: Indices of the correlated orbitals.
    :return: The tuple ``(blocks, spectrum)`` of the ``N`` blocks ``(nx, ny, nz, o, o)`` and the eigenvalues
        ``(nx * ny * nz, norb)``.
    """
    # ponytail: max|H| scaling keeps h^n within the 1e-8 checks up to about 15 orbitals; scale by the spectral radius
    # and take Chebyshev blocks T_n(h) (same span) for larger cells
    h = np.asarray(H, dtype=complex) / max(np.abs(H).max(), np.finfo(float).tiny)
    blocks, power = [], h
    for _ in range(h.shape[-1]):
        blocks.append(power[..., orbitals[:, None], orbitals])
        power = power @ h
    return blocks, np.linalg.eigvalsh(h).reshape(-1, h.shape[-1])


def correlated_block_proxy(H, orbitals: np.ndarray) -> np.ndarray:
    r"""
    Returns a Hermitian field on the correlated orbitals with the symmetries of the correlated block of the resolvent
    :math:`[(z - H(\mathbf{k}))^{-1}]_{oo}`: a fixed generic combination :math:`\sum_n a_n [h(\mathbf{k})^n]_{oo}` of
    the blocks of :func:`_correlated_moments`. Every symmetry of :math:`H` that maps the correlated orbitals onto
    themselves leaves it covariant, also one whose action on the other orbitals depends on the momentum (an orbital
    off the unit-cell origin), so the discovery run on it finds the operations of the correlated Green's function.

    :param H: The Hamiltonian field of shape ``(nx, ny, nz, norb, norb)``.
    :param orbitals: Indices of the correlated orbitals.
    :return: The proxy field of shape ``(nx, ny, nz, o, o)``.
    """
    blocks, _ = _correlated_moments(H, orbitals)
    weights = np.random.default_rng(0).uniform(0.5, 1.5, len(blocks))
    return sum(w * block for w, block in zip(weights, blocks))


def _maps_correlated_moments(g, blocks: list[np.ndarray], spectrum: np.ndarray, atol: float) -> bool:
    r"""
    Whether a group element maps every block covariantly, :math:`X(g\mathbf{k}) = U X(\mathbf{k})^{(*)} U^\dagger`,
    and carries the spectrum of :math:`h(\mathbf{k})` onto that of :math:`h(g\mathbf{k})`. An anti-symmetry
    (``sigma = -1``) is no symmetry of the resolvent at a fixed :math:`z` and fails.

    :param g: The group element.
    :param blocks: The correlated blocks of :func:`_correlated_moments` to check.
    :param spectrum: The spectrum of :func:`_correlated_moments`.
    :param atol: Absolute tolerance of the comparisons.
    :return: True if the element passes every comparison.
    """
    if g.sigma != 1:
        return False
    idx = _g_action_on_kgrid(g, g.nk)
    for block in blocks:
        flat = block.reshape(-1, *block.shape[-2:])
        rotated = g.U @ (flat.conj() if g.conj else flat) @ g.U.conj().T
        if not np.allclose(flat[idx], rotated, rtol=0.0, atol=atol):
            return False
    return np.allclose(spectrum, spectrum[idx], rtol=0.0, atol=atol)


def check_correlated_group(group, H, orbitals: np.ndarray, atol: float = 1e-8) -> None:
    r"""
    Checks that every element of a group discovered on :func:`correlated_block_proxy` is a symmetry of the correlated
    block of the resolvent of ``H``: it maps the blocks :math:`[h^n]_{oo}` with :math:`n` below the number of orbitals
    covariantly and keeps the spectrum of :math:`h(\mathbf{k})` (see :func:`_correlated_moments`).

    :param group: The group elements.
    :param H: The Hamiltonian field of shape ``(nx, ny, nz, norb, norb)``.
    :param orbitals: Indices of the correlated orbitals.
    :param atol: Absolute tolerance of the comparisons.
    :return: None.
    :raises ValueError: If an element is not a symmetry of the correlated block.
    """
    blocks, spectrum = _correlated_moments(H, orbitals)
    for g in group:
        if not _maps_correlated_moments(g, blocks[:-1], spectrum, atol):
            raise ValueError(
                f"The operation M = {g.M.tolist()}, q = {g.q.tolist()} found on the correlated-block proxy is not a "
                f"symmetry of the correlated block of the resolvent; use explicit lattice symmetries."
            )


def preserves_interaction(g, u_loc: np.ndarray, vq: np.ndarray, atol: float = 1e-8) -> bool:
    r"""
    Whether a group element, found from :math:`H(\mathbf{k})` alone, is a symmetry of the interaction too: the local
    :math:`U_{1234}` and the non-local :math:`V_{1234}(\mathbf{q})` transform like every other two-particle object
    (legs 1, 3 with :math:`U`, legs 2, 4 with :math:`U^\dagger`, see
    :meth:`~dgamore.n_point_base.IAmNonLocal.map_to_full_bz`),
    :math:`X_{1234}(g\mathbf{q}) = U_{1a} U^*_{2b} U_{3c} U^*_{4d}\, X_{abcd}(\mathbf{q})^{(*)}`.

    :param g: The group element.
    :param u_loc: The local interaction of shape ``(nb, nb, nb, nb)``.
    :param vq: The non-local interaction of shape ``(nx, ny, nz, nb, nb, nb, nb)`` on the group's grid.
    :param atol: Absolute tolerance, relative to the largest interaction element.
    :return: True if the element maps both interactions onto themselves.
    """
    u = g.U

    def rotate(x):
        return np.einsum("ae,bf,cg,dh,...efgh->...abcd", u, u.conj(), u, u.conj(), x.conj() if g.conj else x)

    flat = vq.reshape(-1, *u_loc.shape)
    tol = atol * max(1.0, np.abs(u_loc).max(), np.abs(flat).max())
    if not np.allclose(rotate(u_loc), u_loc, rtol=0.0, atol=tol):
        return False
    if not flat.any():  # no non-local interaction, the common case: nothing to rotate on the grid
        return True
    idx = _g_action_on_kgrid(g, g.nk)
    rows = max(1, 2**22 // u_loc.size)  # bounds the rotated transient to 64 MiB of complex128
    return all(
        np.allclose(flat[idx[s : s + rows]], rotate(flat[s : s + rows]), rtol=0.0, atol=tol)
        for s in range(0, len(flat), rows)
    )


def check_interaction_group(group, u_loc: np.ndarray, vq: np.ndarray, atol: float = 1e-8) -> None:
    """
    Checks that every element of a group found from the Hamiltonian is a symmetry of the interaction as well (see
    :func:`preserves_interaction`).

    :param group: The group elements.
    :param u_loc: The local interaction of shape ``(nb, nb, nb, nb)``.
    :param vq: The non-local interaction of shape ``(nx, ny, nz, nb, nb, nb, nb)`` on the group's grid.
    :param atol: Absolute tolerance, relative to the largest interaction element.
    :return: None.
    :raises ValueError: If an element is not a symmetry of the interaction.
    """
    for g in group:
        if not preserves_interaction(g, u_loc, vq, atol):
            raise ValueError(
                f"The operation M = {g.M.tolist()}, U = {np.round(g.U, 3).tolist()} found from H(k) is not a symmetry "
                f"of the interaction; use explicit lattice symmetries."
            )


def find_coordinate_mirror_orbital_unitaries(H, atol=1e-8, orbitals: np.ndarray | None = None) -> dict:
    r"""
    Solves for the orbital part of the single-axis coordinate mirrors of ``H``, i.e. for each axis :math:`i` a
    unitary :math:`U_i` with

    .. math:: H(M_i \mathbf{k}) = U_i\, H(\mathbf{k})\, U_i^\dagger, \qquad M_i: k_i \to -k_i .

    This is the same relation and the same U-solver (:func:`_solve_U_for_op`) the full symmetry discovery uses,
    restricted to the three mirrors and to a zero translation, so it costs a handful of small eigen-solves instead of
    a scan over the 6960 candidate matrices. A point-group mirror acts on the orbital indices as well as on the
    momenta; for :math:`t_{2g}` orbitals :math:`U_i` comes out as the diagonal sign matrix of the mirror
    (:math:`\mathrm{diag}(-1,-1,+1)` for :math:`M_x` in the order :math:`d_{xy}, d_{xz}, d_{yz}`), but nothing here
    assumes a particular orbital set, so :math:`e_g`-based and other Wannier bases work the same way.

    :math:`U_i` is fixed only up to the commutant of :math:`H`; a global phase is harmless for the gap, which fixes
    it by :math:`U_i^2 = 1` (see :func:`~dgamore.eliashberg_solver._mirror_operator`), but the commutant does limit
    what can be recovered:
    for an :math:`H` that is exactly orbital-diagonal every diagonal sign matrix solves the relation and the
    canonical identity comes back, and on an axis with two or fewer k-points the momentum action is trivial, so
    there is no orbital information to recover there either. In both cases the mirror degenerates to the
    momentum-only reflection, which is what ``H`` alone justifies.

    With ``orbitals`` the mirrors are solved on :func:`correlated_block_proxy` and checked like
    :func:`check_correlated_group`, so they act on the correlated orbitals alone; a mirror that fails the check maps
    to ``None``.

    :param H: The Hamiltonian field of shape ``(nx, ny, nz, norb, norb)`` in the primitive reciprocal-lattice basis.
    :param atol: Absolute tolerance for validating the mirror relation.
    :param orbitals: Indices of the correlated orbitals; None solves on every orbital of ``H``.
    :return: A dict ``{axis: U}`` holding one orbital unitary per axis whose mirror is a symmetry of ``H`` (of its
        correlated block with ``orbitals``, ``None`` where the proxy's mirror fails the check).
    """
    if orbitals is not None:
        mirrors = find_coordinate_mirror_orbital_unitaries(correlated_block_proxy(H, orbitals), atol)
        blocks, spectrum = _correlated_moments(H, orbitals)
        zero = np.zeros(3, dtype=np.int64)
        return {
            axis: (
                u
                if _maps_correlated_moments(
                    _GroupElement(_coordinate_mirror_matrix(axis), zero, u, 1, False, H.shape[:3]),
                    blocks[:-1],
                    spectrum,
                    atol,
                )
                else None
            )
            for axis, u in mirrors.items()
        }
    nx, ny, nz, norb, _ = H.shape
    nk = (nx, ny, nz)
    H = np.asarray(H, dtype=complex)
    H_flat = H.reshape(-1, norb, norb)
    ev = np.linalg.eigvalsh(H)
    ev_flat = ev.reshape(-1, norb)

    mirrors = {}
    for axis in range(3):
        idx = _apply_M_to_kgrid_indices(_coordinate_mirror_matrix(axis), nk)
        Hg = H_flat[idx].reshape(nx, ny, nz, norb, norb)
        ev_g = ev_flat[idx].reshape(nx, ny, nz, norb)  # eigvalsh(Hg) = ev reindexed by the mirror
        U = _solve_U_for_op(Hg, H, atol, ev_k=ev, ev_g=ev_g)
        if U is not None:
            mirrors[axis] = U
    return mirrors


def _cell_shift_phases(shifts: np.ndarray, nk: tuple) -> np.ndarray:
    r"""
    Returns the Bloch phases :math:`e^{i\mathbf{k}\cdot\mathbf{s}_a}` of orbitals whose images lie
    :math:`\mathbf{s}_a` cells away, on the k-grid (momenta :math:`2\pi m_i / n_i` along the reciprocal basis).

    :param shifts: The integer cell shifts of shape ``(norb, 3)``.
    :param nk: Number of k-points per spatial direction ``(nx, ny, nz)``.
    :return: The phases of shape ``(nx, ny, nz, norb)``.
    """
    return np.exp(2j * np.pi * (_grid_index_stack(tuple(nk)) / np.asarray(nk)) @ np.asarray(shifts).T)


def _inversion_shift_candidates(H: np.ndarray, Hg: np.ndarray, atol: float, max_candidates: int = 64):
    r"""
    Yields candidate cell shifts of an inversion that acts as a signed orbital permutation :math:`\pi` times momentum
    phases, :math:`H(-\mathbf{k})_{\pi(a)\pi(b)} = d_a d_b^* e^{i\mathbf{k}\cdot(\mathbf{s}_a - \mathbf{s}_b)}
    H_{ab}(\mathbf{k})`: the action of sites that inversion maps into another unit cell (an orbital off every
    inversion center the cell-periodic gauge can put at its origin). The phases cancel on the diagonal, so
    :math:`\pi(a)` carries the diagonal of :math:`a`; for every such involution the shift difference of two coupled
    orbitals is the peak of the Fourier transform of :math:`H(-\mathbf{k})_{\pi(a)\pi(b)} H_{ab}(\mathbf{k})^*`,
    the autocorrelation of the hopping :math:`H_{ab}` displaced by :math:`\mathbf{s}_a - \mathbf{s}_b`, and the
    shifts follow along the couplings from zero on one orbital of each connected block.

    :param H: The Hamiltonian field of shape ``(nx, ny, nz, norb, norb)``.
    :param Hg: Its inverse image :math:`H(-\mathbf{k})` on the same grid.
    :param atol: Absolute tolerance of the diagonal comparison and of a coupling.
    :param max_candidates: Number of involutions tried at most.
    :return: A generator of integer shift arrays of shape ``(norb, 3)``.
    """
    nk, norb = H.shape[:3], H.shape[-1]
    diag = np.diagonal(H, axis1=-2, axis2=-1).reshape(-1, norb)
    diag_g = np.diagonal(Hg, axis1=-2, axis2=-1).reshape(-1, norb)
    partners = [
        [b for b in range(norb) if np.allclose(diag_g[:, b], diag[:, a], rtol=0.0, atol=atol)] for a in range(norb)
    ]
    coupled = np.abs(H).max(axis=(0, 1, 2)) > atol

    def involutions(pi: list, a: int):
        if a == norb:
            yield list(pi)
            return
        if pi[a] is not None:
            yield from involutions(pi, a + 1)
            return
        for b in partners[a]:
            if b >= a and pi[b] is None:
                pi[a], pi[b] = b, a
                yield from involutions(pi, a + 1)
                pi[a] = pi[b] = None

    # ponytail: at most max_candidates involutions; a cell with many orbitals of equal diagonal could need more
    for pi in itertools.islice(involutions([None] * norb, 0), max_candidates):
        shifts, placed = np.zeros((norb, 3), dtype=np.int64), np.zeros(norb, dtype=bool)
        for root in range(norb):
            if placed[root]:
                continue
            placed[root], stack = True, [root]
            while stack:
                a = stack.pop()
                for b in np.flatnonzero(coupled[a] & ~placed):
                    lag = np.fft.fftn(Hg[..., pi[a], pi[b]] * H[..., a, b].conj(), axes=(0, 1, 2))
                    shifts[b] = shifts[a] - np.array(np.unravel_index(np.argmax(np.abs(lag)), nk))
                    placed[b] = True
                    stack.append(b)
        yield shifts % np.asarray(nk)


def _solve_on_generic_momenta_first(Hg, Hk_eff, atol, ev_k, ev_g, generic) -> np.ndarray | None:
    r"""
    Runs :func:`_solve_U_for_op` on the momenta ``generic`` first and on the whole grid only where they admit a
    unitary: a unitary relating the two fields on the grid relates them on any subset of it, and the solver fails
    slowly on a large grid without one, while a few momenta with well separated bands decide quickly.

    :param Hg: The target Hamiltonian field of shape ``(nx, ny, nz, norb, norb)``.
    :param Hk_eff: The (effective) source Hamiltonian field of the same shape.
    :param atol: Absolute tolerance for validating the relation.
    :param ev_k: ``eigvalsh(Hk_eff)``.
    :param ev_g: ``eigvalsh(Hg)``.
    :param generic: Flat momentum indices to try first; ``None`` solves on the whole grid at once.
    :return: The solver's unitary on the whole grid, or None.
    """
    if generic is not None:

        def few(a: np.ndarray) -> np.ndarray:
            return a.reshape((-1,) + a.shape[3:])[generic].reshape((len(generic), 1, 1) + a.shape[3:])

        if _solve_U_for_op(few(Hg), few(Hk_eff), atol, ev_k=few(ev_k), ev_g=few(ev_g)) is None:
            return None
    return _solve_U_for_op(Hg, Hk_eff, atol, ev_k=ev_k, ev_g=ev_g)


def find_inversion_orbital_unitary(H, rtol=1e-8, orbitals: np.ndarray | None = None) -> np.ndarray | None:
    r"""
    Solves for the orbital part of the inversion :math:`\mathbf{k} \to -\mathbf{k}` of ``H``, a unitary
    :math:`U(\mathbf{k})` with :math:`H(-\mathbf{k}) = U(\mathbf{k}) H(\mathbf{k}) U(\mathbf{k})^\dagger`, normalized
    to an involution, :math:`U(\mathbf{k}) U(-\mathbf{k}) = 1`, by :math:`U M^{-1/2}` with the constant square
    :math:`M = U(\mathbf{k}) U(-\mathbf{k})`. A constant :math:`U` is tried first, with the
    U-solver of the symmetry discovery (:func:`_solve_U_for_op`) as :func:`find_coordinate_mirror_orbital_unitaries`
    does for the mirrors: orbitals even under inversion give the identity, orbitals on two sites the inversion
    exchanges (the two layers of a bilayer) the permutation of the sites. Where inversion maps a site into another
    unit cell relative to the others (sites on inversion centers of different kind, as in CsCl or the B sites of a
    distorted perovskite, or the outer layers of a trilayer stored one cell apart) no constant :math:`U` exists, and
    the action is :math:`U(\mathbf{k}) = U_0\, \mathrm{diag}(e^{i\mathbf{k}\cdot\mathbf{s}_a})` with the cell shifts
    of :func:`_inversion_shift_candidates` (a signed permutation :math:`U_0` assumed only to find them). Where the
    U-solver stops at an orbital without couplings, the decoupled orbital blocks are solved one by one
    (:func:`_blockwise_inversion`). :math:`U` is fixed up to the commutant of :math:`H`. Each solve runs on the 64
    momenta of the most widely separated bands first, and on the whole grid only where they admit a unitary.

    With ``orbitals`` the inversion is solved on :func:`correlated_block_proxy` and checked like
    :func:`check_correlated_group`, so it acts on the correlated orbitals alone, also where its action on the other
    orbitals depends on the momentum (an orbital off the unit-cell origin).

    :param H: The Hamiltonian field of shape ``(nx, ny, nz, norb, norb)``.
    :param rtol: Tolerance for validating the relation, relative to the largest element of ``H``; the correlated
        moments, normalized by it, and the checks of the unitary take it as it is.
    :param orbitals: Indices of the correlated orbitals; None solves on every orbital of ``H``.
    :return: The constant orbital unitary of shape ``(norb, norb)``, else the momentum-dependent one of the shape of
        ``H``, or None when the inversion is no symmetry of ``H`` (of its correlated block).
    """
    nk = H.shape[:3]
    idx = _apply_M_to_kgrid_indices(-np.eye(3, dtype=np.int64), nk)
    if orbitals is not None:
        u = find_inversion_orbital_unitary(correlated_block_proxy(H, orbitals), rtol)
        if u is None:
            return None
        blocks, spectrum = _correlated_moments(H, orbitals)
        u_flat = np.broadcast_to(u, blocks[0].shape).reshape(-1, len(orbitals), len(orbitals))
        for block in blocks[:-1]:
            flat = block.reshape(u_flat.shape)
            if not np.allclose(flat[idx], u_flat @ flat @ u_flat.conj().swapaxes(-1, -2), rtol=0.0, atol=rtol):
                return None
        return u if np.allclose(spectrum, spectrum[idx], rtol=0.0, atol=rtol) else None
    norb = H.shape[-1]
    H = np.asarray(H, dtype=complex)
    atol = rtol * np.abs(H).max()
    ev = np.linalg.eigvalsh(H)
    Hg = H.reshape(-1, norb, norb)[idx].reshape(H.shape)
    ev_g = ev.reshape(-1, norb)[idx].reshape(ev.shape)
    # the momenta whose bands lie farthest apart, where the solver tells an inversion from none quickly
    spacing = np.diff(ev.reshape(-1, norb), axis=-1).min(axis=-1, initial=np.inf)
    generic = np.argsort(spacing)[-64:] if spacing.size > 64 else None
    u = _solve_on_generic_momenta_first(Hg, H, atol, ev, ev_g, generic)
    if u is None and np.allclose(ev, ev_g, atol=10 * atol):
        for shifts in _inversion_shift_candidates(H, Hg, atol):
            phases = _cell_shift_phases(shifts, nk)
            u = _solve_on_generic_momenta_first(
                Hg, phases[..., :, None] * H * phases[..., None, :].conj(), atol, ev, ev_g, generic
            )
            if u is not None:
                u = u * phases[..., None, :]
                break
    if u is None:
        # the U-solver stops at an orbital without couplings, so decoupled orbital blocks are solved one by one
        u = _blockwise_inversion(H, rtol, atol)
    if u is None:
        return None

    def square(v: np.ndarray) -> np.ndarray:
        return v @ v if v.ndim == 2 else v @ v.reshape(-1, norb, norb)[idx].reshape(v.shape)

    # a constant square M = U(k) U(-k) commutes with H and U, so U M^{-1/2} is an involution with the same action: it
    # removes the commutant phases, which differ between decoupled orbital blocks
    m = square(u)
    m0 = m.reshape(-1, norb, norb)[0]
    if not np.allclose(m, m0, atol=10 * rtol):
        return None
    u = u @ _inverse_square_root(m0, 10 * rtol)
    unitary = np.allclose(u @ u.conj().swapaxes(-1, -2), np.eye(norb), atol=10 * rtol)
    return u if unitary and np.allclose(square(u), np.eye(norb), atol=10 * rtol) else None


def _blockwise_inversion(H: np.ndarray, rtol: float, atol: float) -> np.ndarray | None:
    r"""
    Returns the orbital action of the inversion of ``H`` assembled from those of its decoupled orbital blocks, the
    connected components of the couplings above ``atol``, each solved by :func:`find_inversion_orbital_unitary`.

    :param H: The Hamiltonian field of shape ``(nx, ny, nz, norb, norb)``.
    :param rtol: Tolerance of the solve of every block, relative to its largest element.
    :param atol: Absolute tolerance above which two orbitals count as coupled.
    :return: The block-diagonal action, constant ``(norb, norb)`` or momentum-dependent of the shape of ``H``, or
        None when ``H`` is one block or a block has no inversion of its own (as two blocks the inversion exchanges).
    """
    _, labels = connected_components(np.abs(H).max(axis=(0, 1, 2)) > atol, directed=False)
    blocks = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    if len(blocks) < 2:
        return None
    parts = [find_inversion_orbital_unitary(H[..., block[:, None], block], rtol) for block in blocks]
    if any(part is None for part in parts):
        return None
    u = np.zeros(H.shape if any(part.ndim > 2 for part in parts) else H.shape[-2:], dtype=complex)
    for block, part in zip(blocks, parts):
        u[..., block[:, None], block] = part
    return u


def _inverse_square_root(m: np.ndarray, tol: float) -> np.ndarray:
    r"""
    Returns :math:`M^{-1/2}` of a diagonalizable matrix, with one principal root per group of eigenvalues closer than
    ``tol``: rounding splits a degenerate eigenvalue :math:`-1` into :math:`-1 \pm \imath\epsilon` on either side of
    the branch cut, and a root per eigenvalue would then be no function of :math:`M`.

    :param m: The matrix.
    :param tol: Distance below which two eigenvalues count as one.
    :return: The inverse square root.
    """
    values, vectors = np.linalg.eig(m.astype(complex))
    first = np.argmax(np.abs(values[:, None] - values) < tol, axis=1)
    return (vectors * values[first] ** -0.5) @ np.linalg.inv(vectors)


def auto_transform_groups(us: np.ndarray, sigmas: np.ndarray, conjs: np.ndarray) -> list[np.ndarray]:
    r"""
    Returns the k-point groups that share one orbital-transformation signature ``(U_k, sigma_k, conj_k)``: ``U_k``
    compared bit for bit after rounding its real and imaginary parts to six decimals, ``sigma_k`` by value. Each group
    lists its k-points in ascending order and the groups come in the order of their first k-point, so the first
    k-point of a group is the one whose ``U_k`` the group is transformed with. The conjugate unitaries ``U_k^*`` give
    the same groups.

    :param us: Per-k unitary matrices of shape ``(k_local, nb, nb)``.
    :param sigmas: Per-k signs of shape ``(k_local,)``.
    :param conjs: Per-k anti-unitary flags of shape ``(k_local,)``.
    :return: The k-point index arrays of the groups.
    """
    k_local = us.shape[0]
    rounded = [np.ascontiguousarray(part.round(6)).reshape(k_local, -1) for part in (us.real, us.imag)]
    _, sigma_codes = np.unique(np.asarray(sigmas, dtype=float), return_inverse=True)
    keys = np.column_stack(
        [part.view(f"u{part.itemsize}").astype(np.uint64) for part in rounded]
        + [sigma_codes.reshape(-1).astype(np.uint64), np.asarray(conjs).reshape(-1).astype(np.uint64)]
    )
    _, first, labels = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    labels = labels.reshape(-1)
    members = np.split(np.argsort(labels, kind="stable"), np.cumsum(np.bincount(labels, minlength=first.size))[:-1])
    return [members[g] for g in np.argsort(first)]


def leaves_unchanged(u: np.ndarray, sigma: float, conj: bool) -> bool:
    """
    Tests whether the orbital transformation ``(U, sigma, conj)`` acts as the identity: ``sigma`` is 1, the
    transformation is unitary and ``U`` is the identity up to :func:`numpy.allclose` in the dtype of ``U``.

    :param u: The orbital unitary of shape ``(nb, nb)``.
    :param sigma: The sign of the transformation.
    :param conj: Whether the transformation is anti-unitary.
    :return: True if the transformation leaves every tensor unchanged.
    """
    return sigma == 1.0 and not conj and np.allclose(u, np.eye(u.shape[0], dtype=u.dtype))


def apply_auto_orbital_transform(
    mat: np.ndarray,
    us: np.ndarray,
    sigmas: np.ndarray,
    conjs: np.ndarray,
    num_orbital_dimensions: int,
    groups: list[np.ndarray] | None = None,
) -> np.ndarray:
    r"""
    Applies the auto-discovered per-k orbital transformation ``(sigma_k, U_k, conj_k)`` to a tensor whose leading
    axis enumerates k-points (or a contiguous slice thereof).

    The transformation follows the operator ordering
    :math:`G_{1234} := \langle T[c_1 c^\dagger_2 c_3 c^\dagger_4]\rangle`, with annihilation indices (positions 1, 3)
    transforming with :math:`U` and creation indices (positions 2, 4) with :math:`U^\dagger`, combined with
    :math:`\sigma` and conjugation:

    .. math::

        M_{12}(\mathbf{k})   &= \sigma_{\mathbf{k}}\, U_{1a} [M_{ab}(\mathbf{k}_{\mathrm{rep}})]^{[*\mathrm{conj}_k]}
                                U^\dagger_{b2} \\
        M_{1234}(\mathbf{k}) &= \sigma_{\mathbf{k}}^2\, U_{1a} [M_{abcd}(\mathbf{k}_{\mathrm{rep}})]^{[*\mathrm{conj}_k]}
                                U^\dagger_{b2} U_{3c} U^\dagger_{d4}

    Since :math:`\sigma_{\mathbf{k}} = \pm 1`, :math:`\sigma_{\mathbf{k}}^2 = 1`, so the 4-index case carries no sign
    factor (the group a grid discovers has :math:`\sigma_{\mathbf{k}} = +1` throughout in any case).

    :param mat: Input tensor of shape ``(k_local, nb, [nb, nb,] nb, ...)``. The leading axis may be the full FBZ or a
        contiguous slice of it; ``us``, ``sigmas`` and ``conjs`` must be sliced consistently.
    :param us: Per-k unitary matrices of shape ``(k_local, nb, nb)``, complex.
    :param sigmas: Per-k antisymmetry signs of shape ``(k_local,)``, values in ``{+1, -1}``.
    :param conjs: Per-k anti-unitary flags of shape ``(k_local,)``, dtype bool.
    :param num_orbital_dimensions: 2 (single-particle, e.g. H, G) or 4 (two-particle vertex); determines both the
        einsum pattern and the effective power of ``sigma_k``.
    :param groups: The k-point groups of :func:`auto_transform_groups` for ``us`` in the dtype of ``mat`` (e.g. the
        cached :meth:`dgamore.brillouin_zone.KGrid.auto_orbital_groups`); computed here when None.
    :return: The transformed tensor with the same shape as ``mat`` (the same backing array, with identity rows left
        untouched).
    """
    assert num_orbital_dimensions in (2, 4), "num_orbital_dimensions must be 2 or 4."
    k_local = mat.shape[0]
    assert us.shape[0] == k_local and sigmas.shape[0] == k_local and conjs.shape[0] == k_local, (
        f"apply_auto_orbital_transform: per-k arrays must match leading axis "
        f"({us.shape[0]}, {sigmas.shape[0]}, {conjs.shape[0]} vs mat[0]={k_local})."
    )
    if k_local == 0:
        return mat

    nb = us.shape[1]
    for axis_idx in range(1, num_orbital_dimensions + 1):
        assert mat.shape[axis_idx] == nb, (
            f"apply_auto_orbital_transform: orbital axis {axis_idx} has size " f"{mat.shape[axis_idx]}, expected {nb}."
        )

    # Promote U to the matrix dtype to keep einsum in one dtype.
    us = us.astype(mat.dtype, copy=False)

    # sigma_power = number of (U, U^dag) pairs = num_orbital_dimensions // 2.
    # For 4-index this gives sigma^2 = 1, so the sign factor effectively drops.
    sigma_power = num_orbital_dimensions // 2
    effective_sigmas = sigmas if sigma_power == 1 else (sigmas**sigma_power)

    # Group local k-points by their (U, sigma, conj) signature so each equivalence
    # class can be transformed in one batched einsum.
    path_2 = path_4 = None
    for idx in auto_transform_groups(us, effective_sigmas, conjs) if groups is None else groups:
        u_ref = us[idx[0]]
        sigma = float(effective_sigmas[idx[0]])
        conj = bool(conjs[idx[0]])

        # Identity-like rows: skip entirely.
        if leaves_unchanged(u_ref, sigma, conj):
            continue

        block = mat[idx]

        if conj:
            block = block.conj()

        uc_ref = u_ref.conj()
        if num_orbital_dimensions == 2:
            if path_2 is None:
                path_2 = np.einsum_path("ap,bq,kpq...->kab...", u_ref, uc_ref, block, optimize="optimal")[0]
            out = np.einsum("ap,bq,kpq...->kab...", u_ref, uc_ref, block, optimize=path_2)
        else:  # 4
            if path_4 is None:
                path_4 = np.einsum_path(
                    "ap,bq,cr,ds,kpqrs...->kabcd...", u_ref, uc_ref, u_ref, uc_ref, block, optimize="optimal"
                )[0]
            out = np.einsum("ap,bq,cr,ds,kpqrs...->kabcd...", u_ref, uc_ref, u_ref, uc_ref, block, optimize=path_4)

        if sigma != 1.0:
            out = out * mat.dtype.type(sigma)

        mat[idx] = out

    return mat
