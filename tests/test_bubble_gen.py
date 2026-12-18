# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems
"""
Parity tests for :class:`dgamore.bubble_gen.BubbleGenerator`. Each test compares the produced bubble against an
independent, explicit hand-rolled reference of the documented formula (small random Green's function + small grid),
which both validates correctness and locks the behavior of the memory-optimized methods.
"""

import threading
import types
from unittest.mock import MagicMock

import numpy as np
import pytest
import scipy as sp

import dgamore.config as config
import dgamore.mpi_utils as mpi_utils
import dgamore.n_point_base as n_point_base
from dgamore import brillouin_zone as bz
from dgamore import bubble_gen, sde_kernels
from dgamore.bubble_gen import BubbleGenerator
from dgamore.greens_function import GreensFunction
from dgamore.matsubara_frequencies import MFHelper
from dgamore.mpi_utils import MpiDistributor
from dgamore.n_point_base import FrequencyNotation
from tests.conftest import FAKE_MPI, create_comm_mock, run_parallel, traced_peak


def _make_local_g(nb: int, niv: int, seed: int = 0) -> GreensFunction:
    """Builds a local Green's function ``[1, 1, 1, o1, o2, 2*niv]`` with reproducible random data."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((nb, nb, 2 * niv)) + 1j * rng.standard_normal((nb, nb, 2 * niv))
    return GreensFunction(mat[None, None, None, ...])


def _make_momentum_g(nk: tuple, nb: int, niv: int, seed: int = 0) -> GreensFunction:
    """Builds a decompressed momentum Green's function ``[kx, ky, kz, o1, o2, 2*niv]`` and aligns ``config.lattice``."""
    config.lattice.nk = nk
    rng = np.random.default_rng(seed)
    shape = (*nk, nb, nb, 2 * niv)
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return GreensFunction(mat, has_compressed_q_dimension=False, nk=nk)


def _make_hermitian_g(nk: tuple, nb: int, niv: int, seed: int = 0) -> GreensFunction:
    """Builds a momentum Green's function obeying G(k, -v) = G(k, v)^dagger exactly, from random data at v >= 0."""
    g = _make_momentum_g(nk, nb, niv, seed)
    g.mat[..., :niv] = np.conj(g.mat[..., niv:][..., ::-1].swapaxes(-2, -3))
    return g


def _make_crossing_g(nk: tuple, nb: int, niv: int, seed: int = 0, hermitian: bool = True) -> GreensFunction:
    """Builds a momentum Green's function obeying G(-k, v) = G(k, v)^T and G(k, -v) = G(k, v)^dagger exactly."""
    g = _make_momentum_g(nk, nb, niv, seed)
    flipped = np.roll(np.flip(g.mat, axis=(0, 1, 2)), 1, axis=(0, 1, 2)).swapaxes(-2, -3)
    g.mat[...] = (g.mat + flipped) / 2  # commutative sum: the -k partner gets the same bits
    if hermitian:
        g.mat[..., :niv] = np.conj(g.mat[..., niv:][..., ::-1].swapaxes(-2, -3))
    return g


def test_create_generalized_chi0_matches_reference():
    """create_generalized_chi0 matches an explicit hand-rolled reference of the documented formula."""
    nb, niv, niw, beta = 2, 1, 1, 2.0
    g = _make_local_g(nb, niv + niw + 1, seed=1)
    gm = g.mat[0, 0, 0]
    nivd = g.niv

    res = BubbleGenerator.create_generalized_chi0(g, niw, niv, beta)

    wn = MFHelper.wn(niw)
    niv_range = np.arange(-niv, niv)
    ref = np.zeros((nb, nb, nb, nb, len(wn), 2 * niv), dtype=np.complex128)
    for a in range(nb):
        for b in range(nb):
            for c in range(nb):
                for d in range(nb):
                    for iw in range(len(wn)):
                        for iv, v in enumerate(niv_range):
                            gl = gm[a, d, nivd + v]
                            gr = gm[c, b, nivd + v - wn[iw]]  # transpose_orbitals -> g[c,b]
                            ref[a, b, c, d, iw, iv] = -beta * gl * gr

    assert res.mat.shape == ref.shape
    assert np.allclose(res.mat, ref, atol=1e-4)


def test_create_generalized_chi0_q_loop_matches_reference():
    """create_generalized_chi0_q_loop matches an explicit per-q reference and stays q-compressed."""
    nk, nb, niv, niw, beta = (2, 2, 1), 2, 1, 1, 2.0
    g = _make_momentum_g(nk, nb, niv + niw + 1, seed=2)
    q_grid = bz.KGrid(nk, symmetries=[])
    q_list = q_grid.get_q_list()

    res = BubbleGenerator.create_generalized_chi0_q_loop(g, niw, niv, q_list, q_grid, beta)

    gcut = g.cut_niv(niv + niw).mat  # [kx,ky,kz,o,o,2*(niv+niw)]
    niv_g = gcut.shape[-1] // 2
    gl = gcut[..., niv_g - niv : niv_g + niv]
    wn = MFHelper.wn(niw, return_only_positive=True)

    ref = np.zeros((len(q_list), nb, nb, nb, nb, len(wn), 2 * niv), dtype=np.complex128)
    for iq, q in enumerate(q_list):
        gr = np.roll(gcut, (q[0], q[1], q[2]), axis=(0, 1, 2))
        for iw, wn_i in enumerate(wn):
            s, e = niv_g - niv - wn_i, niv_g + niv - wn_i
            for a in range(nb):
                for b in range(nb):
                    for c in range(nb):
                        for d in range(nb):
                            ref[iq, a, b, c, d, iw, :] = (gl[..., a, d, :] * gr[..., c, b, s:e]).sum(axis=(0, 1, 2))
    ref *= -beta / q_grid.nk_tot

    assert res.mat.shape == ref.shape
    assert res.has_compressed_q_dimension is True
    assert np.allclose(res.mat, ref, atol=1e-4)


def test_create_generalized_chi0_q_loop_no_copy_of_full_green_function():
    """create_generalized_chi0_q_loop does not mutate its input Green's function."""
    nk, nb, niv, niw, beta = (2, 2, 1), 2, 1, 1, 2.0
    g = _make_momentum_g(nk, nb, niv + niw + 1, seed=3)
    g_before = g.mat.copy()
    q_grid = bz.KGrid(nk, symmetries=[])

    BubbleGenerator.create_generalized_chi0_q_loop(g, niw, niv, q_grid.get_q_list(), q_grid, beta)

    assert np.array_equal(g.mat, g_before)  # input untouched


def test_create_generalized_chi0_pp_w0_matches_reference():
    """create_generalized_chi0_pp_w0 matches an explicit reference and carries PP notation."""
    nb, niv_pp, beta = 2, 2, 2.0
    g = _make_local_g(nb, niv_pp + 1, seed=4)
    gm = g.cut_niv(niv_pp).mat[0, 0, 0]
    n = 2 * niv_pp

    res = BubbleGenerator.create_generalized_chi0_pp_w0(g, niv_pp, beta)

    ref = np.zeros((nb, nb, nb, nb, 1, n), dtype=np.complex128)
    for a in range(nb):
        for b in range(nb):
            for c in range(nb):
                for d in range(nb):
                    for v in range(n):
                        # transpose_orbitals -> g[c,b]; flip last freq axis -> index n-1-v
                        ref[a, b, c, d, 0, v] = -beta * gm[a, d, v] * gm[c, b, n - 1 - v]

    assert res.mat.shape == ref.shape
    assert res.frequency_notation == FrequencyNotation.PP
    assert np.allclose(res.mat, ref, atol=1e-4)


def test_create_generalized_chi0_pp_w0_does_not_mutate_input():
    """create_generalized_chi0_pp_w0 flips only a private copy and leaves its input untouched."""
    nb, niv_pp, beta = 2, 2, 2.0
    g = _make_local_g(nb, niv_pp + 1, seed=5)
    g_before = g.mat.copy()
    BubbleGenerator.create_generalized_chi0_pp_w0(g, niv_pp, beta)
    assert np.array_equal(g.mat, g_before)


def test_create_generalized_chi0_q_pp_w0_matches_reference():
    """create_generalized_chi0_q_pp_w0 matches an explicit reference and carries PP notation."""
    nk, nb, niv_pp = (2, 2, 1), 2, 2
    g = _make_momentum_g(nk, nb, niv_pp + 1, seed=6)
    q_grid = bz.KGrid(nk, symmetries=[])

    res = BubbleGenerator.create_generalized_chi0_q_pp_w0(g, niv_pp, q_grid)

    gm = g.cut_niv(niv_pp).compress_q_dimension().mat
    nkt, n = gm.shape[0], 2 * niv_pp
    minus_k = [np.ravel_multi_index(tuple(-np.array(np.unravel_index(k, nk)) % nk), nk) for k in range(nkt)]
    ref = np.zeros((nkt, nb, nb, nb, nb, n), dtype=np.complex128)
    for k in range(nkt):
        for a in range(nb):
            for b in range(nb):
                for c in range(nb):
                    for d in range(nb):
                        # G_14^{k,v} * G_23^{-k,-v}
                        ref[k, a, b, c, d, :] = gm[k, a, d, :] * gm[minus_k[k], b, c, ::-1]

    assert res.mat.shape == ref.shape
    assert res.frequency_notation == FrequencyNotation.PP
    assert np.allclose(res.mat, ref, atol=1e-4)


def test_momentum_pp_bubble_transforms_like_a_four_point_object_under_a_unit_cell_relabeling():
    """Relabeling one orbital's cell (G -> D G D^+, D(-k) = D(k)^*) rephases the pp bubble by D_1 D_2^* D_3 D_4^*."""
    nk, nb, niv_pp = (4, 1, 1), 2, 3
    q_grid = bz.KGrid(nk, symmetries=[])
    g = _make_momentum_g(nk, nb, niv_pp, seed=12)
    d = np.ones((*nk, nb), dtype=np.complex128)
    d[..., 1] = np.exp(2j * np.pi * np.arange(nk[0]) / nk[0])[:, None, None]
    mat = d[..., :, None, None] * g.mat * d[..., None, :, None].conj()
    shifted = GreensFunction(mat, has_compressed_q_dimension=False, nk=nk)
    bubble, bubble_shifted = (
        BubbleGenerator.create_generalized_chi0_q_pp_w0(x, niv_pp, q_grid).decompress_q_dimension().mat
        for x in (g, shifted)
    )
    dc = d.conj()
    phase = d[..., :, None, None, None] * dc[..., None, :, None, None] * d[..., None, None, :, None]
    assert np.allclose(bubble_shifted, (phase * dc[..., None, None, None, :])[..., None] * bubble, atol=1e-5)


def test_create_generalized_chi0_q_pp_w0_does_not_mutate_input():
    """create_generalized_chi0_q_pp_w0 flips only a private copy and leaves its input untouched."""
    nk, nb, niv_pp = (2, 2, 1), 2, 2
    g = _make_momentum_g(nk, nb, niv_pp + 1, seed=7)
    g_before = g.mat.copy()
    BubbleGenerator.create_generalized_chi0_q_pp_w0(g, niv_pp, bz.KGrid(nk, symmetries=[]))
    assert np.array_equal(g.mat, g_before)


def test_momentum_pp_bubble_is_local_pp_bubble_in_acbd_layout():
    """Momentum pp bubble equals the local pp bubble permuted 'abcd->acbd' (up to the -beta the momentum form omits)."""
    nb, niv_pp, beta = 2, 3, 2.0
    nk = (2, 2, 1)
    config.lattice.nk = nk
    q_grid = bz.KGrid(nk, symmetries=[])
    rng = np.random.default_rng(11)
    nvg = niv_pp + 2
    # asymmetric G_ij != G_ji obeying the physical conjugation symmetry G_ij(-nu) = conj(G_ji(nu))
    half = rng.standard_normal((nb, nb, nvg)) + 1j * rng.standard_normal((nb, nb, nvg))
    gloc = np.empty((nb, nb, 2 * nvg), dtype=np.complex64)
    gloc[:, :, nvg:] = half
    gloc[:, :, :nvg] = np.conj(np.swapaxes(half, 0, 1))[:, :, ::-1]
    g_loc = GreensFunction(gloc[None, None, None, ...])
    g_mom = GreensFunction(
        np.broadcast_to(gloc, (*nk, nb, nb, 2 * nvg)).copy(), has_compressed_q_dimension=False, nk=nk
    )
    local_acbd = BubbleGenerator.create_generalized_chi0_pp_w0(g_loc, niv_pp, beta).permute_orbitals("abcd->acbd")
    momentum = BubbleGenerator.create_generalized_chi0_q_pp_w0(g_mom, niv_pp, q_grid).decompress_q_dimension()
    assert np.allclose(momentum.mat, local_acbd.mat[..., 0, :][None, None, None] / (-beta), atol=1e-4)


def _transform_spy(monkeypatch, record) -> None:
    """Calls ``record`` with every array a bubble transforms, whole or inside the box of its irreducible rows."""
    ifftn, boxed = sp.fft.ifftn, BubbleGenerator._inverse_transform_rows
    monkeypatch.setattr(sp.fft, "ifftn", lambda x, **kwargs: record(x) or ifftn(x, **kwargs))
    monkeypatch.setattr(
        BubbleGenerator, "_inverse_transform_rows", staticmethod(lambda out, *args: record(out) or boxed(out, *args))
    )


def _fft_bubble_reference(g, niw, niv, q_grid, beta):
    """Computes the single-rank rank-0 FFT bubble (the mock-comm path) as the distributed-path reference."""
    from dgamore.mpi_utils import MpiDistributor
    from tests.conftest import create_comm_mock

    dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=create_comm_mock())
    return BubbleGenerator.create_generalized_chi0_q_fft(dist, g, niw, niv, q_grid, beta)


def test_fft_bubble_matches_direct_einsum_bubble():
    """The FFT bubble (scipy c64 ifft) matches the direct einsum bubble on the irr wedge and stays complex64."""
    nk, nb, niv, niw, beta = (4, 4, 1), 2, 2, 2, 2.5
    g = _make_momentum_g(nk, nb, niv + niw + 2, seed=7)
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    fft_bubble = _fft_bubble_reference(g, niw, niv, q_grid, beta)
    direct = BubbleGenerator.create_generalized_chi0_q_loop(g, niw, niv, np.array(q_grid.get_irrq_list()), q_grid, beta)
    assert fft_bubble.mat.dtype == np.complex64
    assert fft_bubble.mat.shape == direct.mat.shape
    assert np.allclose(fft_bubble.mat, direct.mat, atol=1e-4)


def test_fft_bubble_distributed_matches_single_rank(monkeypatch):
    """The R-scattered multi-rank FFT bubble reproduces the single-rank rank-0 path on a non-trivial wedge."""
    import dgamore.mpi_utils as mpi_utils
    from dgamore.mpi_utils import MpiDistributor
    from tests.conftest import FAKE_MPI, run_parallel

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, niw, beta = (4, 4, 1), 2, 2, 2, 2.5
    g = _make_momentum_g(nk, nb, niv + niw + 2, seed=11)
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    ref = _fft_bubble_reference(g, niw, niv, q_grid, beta)

    # one Green's function per fake rank, as every MPI rank holds its own: cut_niv parks its source's mat at None
    # while it clones it (_clone_without_mat), so ranks sharing one object race on it
    g_ranks = [g.copy() for _ in range(3)]

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        return BubbleGenerator.create_generalized_chi0_q_fft(dist, g_ranks[rank], niw, niv, q_grid, beta).mat

    _, res = run_parallel(3, fn)
    assembled = np.concatenate(res, axis=0)
    assert assembled.shape == ref.mat.shape
    assert np.allclose(assembled, ref.mat, atol=1e-5)


@pytest.mark.parametrize("budget_components", [1, 3, None])
@pytest.mark.parametrize(
    "nb, ranks, hostnames, compressed", [(1, 2, None, False), (2, 3, ["n0", "n0", "n1"], True), (3, 2, None, False)]
)
def test_fft_bubble_distributed_transforms_component_groups_within_the_round_buffer_and_keeps_the_rank0_bits(
    nb, ranks, hostnames, compressed, budget_components, monkeypatch
):
    """Each column is transformed in groups of orbital components within the byte budget and keeps the rank-0 bits."""
    import scipy as sp

    import dgamore.bubble_gen as bubble_gen
    import dgamore.mpi_utils as mpi_utils
    from dgamore.mpi_utils import MpiDistributor
    from tests.conftest import FAKE_MPI, run_parallel

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, niv, niw, beta = (4, 4, 1), 4, 3, 2.5
    if budget_components:
        monkeypatch.setattr(bubble_gen, "ROUND_BUFFER_BYTES", int(np.prod(nk)) * budget_components * 8)
    g = _make_momentum_g(nk, nb, niv + niw + 2, seed=20 + nb)
    g = g.compress_q_dimension() if compressed else g
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    ref = _fft_bubble_reference(g, niw, niv, q_grid, beta)
    shapes = []
    _transform_spy(monkeypatch, lambda x: shapes.append(x.shape))

    # one Green's function per fake rank, as every MPI rank holds its own: cut_niv parks its source's mat at None
    # while it clones it (_clone_without_mat), so ranks sharing one object race on it
    g_ranks = [g.copy() for _ in range(ranks)]

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED) if hostnames else None
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        return BubbleGenerator.create_generalized_chi0_q_fft(
            dist, g_ranks[rank], niw, niv, q_grid, beta, node_comm=node_comm
        ).mat

    _, res = run_parallel(ranks, fn, hostnames=hostnames)
    assert np.array_equal(np.concatenate(res, axis=0), ref.mat)
    group = nb**4 if budget_components is None else min(budget_components, nb**4)
    assert all(len(s) == 4 for s in shapes) and max(s[-1] for s in shapes) == group
    assert sum(s[-1] for s in shapes) == (niw + 1) * 2 * niv * nb**4


def test_distributed_bubble_shares_one_real_space_window_per_node_and_no_reversed_copy(monkeypatch):
    """The node's ranks build one frequency-first R-space window in place, with no transformed copy of G on any rank."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, niw, beta = (4, 4, 1), 2, 2, 2, 2.5
    g = _make_momentum_g(nk, nb, niv + niw + 2, seed=13)
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    ref = _fft_bubble_reference(g, niw, niv, q_grid, beta)
    g_ranks = [g.copy() for _ in range(2)]
    shapes, allocate = [], mpi_utils.allocate_node_shared_array
    spy = lambda comm, shape, *args: shapes.append(shape) or allocate(comm, shape, *args)
    monkeypatch.setattr(mpi_utils, "allocate_node_shared_array", spy)

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        return BubbleGenerator.create_generalized_chi0_q_fft(
            dist, g_ranks[rank], niw, niv, q_grid, beta, node_comm=node_comm
        ).mat

    transforms = MagicMock(wraps=GreensFunction.fft)
    monkeypatch.setattr(GreensFunction, "fft", lambda self, *args, **kwargs: transforms(self, *args, **kwargs))
    _, res = run_parallel(2, fn, hostnames=["n0", "n0"])
    assert np.array_equal(np.concatenate(res, axis=0), ref.mat)
    assert shapes == [(2 * (niv + niw), 16, nb, nb)] * 2 and not transforms.called


@pytest.mark.parametrize("ranks, kind", [(1, "plain"), (2, "plain"), (3, "crossing"), (2, "transposed")])
def test_fft_bubble_in_bosonic_blocks_holds_the_bits_of_the_whole_bubble(ranks, kind, monkeypatch):
    """With blocks the bubble comes as consecutive bosonic windows, one per frequency on several ranks, bit for bit."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, niw, beta = (4, 4, 1), 2, 3, 2, 2.5
    make = {"plain": _make_momentum_g, "crossing": _make_crossing_g}.get(kind)
    g = make(nk, nb, niv + niw + 2, seed=95) if make else _make_transposed_g(nk, niv + niw + 2, [1, 0], seed=95)
    q_grid = bz.KGrid(nk, symmetries=[])
    g_ranks = [g.copy() for _ in range(2 * ranks)]

    def fn(comm, rank, blocks=False):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        g_rank = g_ranks[rank + (ranks if blocks else 0)]
        return BubbleGenerator.create_generalized_chi0_q_fft(
            dist, g_rank, niw, niv, q_grid, beta, involution=np.array([1, 0]), blocks=blocks
        )

    whole = [fn(create_comm_mock(), 0).mat] if ranks == 1 else [b.mat for b in run_parallel(ranks, fn)[1]]
    blocks = [fn(create_comm_mock(), 0, True)] if ranks == 1 else run_parallel(ranks, lambda c, r: fn(c, r, True))[1]
    assert all(not block.full_niw_range for rank_blocks in blocks for block in rank_blocks)
    assert all(len(rank_blocks) == (1 if ranks == 1 else niw + 1) for rank_blocks in blocks)
    joined = [np.concatenate([block.mat for block in rank_blocks], axis=-2) for rank_blocks in blocks]
    assert all(np.array_equal(a, b) for a, b in zip(joined, whole))


def _core_and_outer_sum(ranks, g, niw, niv, niv_core, q_grid, beta, involution=None):
    """The core columns ``[q, o1, o2, o3, o4, w, v]`` and the sum of the outer ones ``[q, o1, o2, o3, o4, w]`` of the
    bubble built with ``niv_core`` on ``ranks`` ranks, the ranks' momenta joined in order."""
    g_ranks = [g.copy() for _ in range(ranks)]

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        cores, sums = BubbleGenerator.create_generalized_chi0_q_fft(
            dist, g_ranks[rank], niw, niv, q_grid, beta, involution=involution, blocks=True, niv_core=niv_core
        )
        assert all(block.num_vn_dimensions == 0 and not block.full_niw_range for block in sums)
        return np.concatenate([b.mat for b in cores], axis=-2), np.concatenate([b.mat for b in sums], axis=-1)

    parts = _on_ranks(ranks, fn)
    return np.concatenate([core for core, _ in parts]), np.concatenate([outer for _, outer in parts])


@pytest.mark.parametrize("summed_columns", [2, 6])  # three pieces, the middle one on both sides of the core; one piece
@pytest.mark.parametrize(
    "ranks, kind", [(1, "plain"), (3, "plain"), (1, "crossing"), (2, "crossing"), (2, "transposed")]
)
def test_bubble_with_a_core_box_keeps_its_core_columns_and_sums_the_outer_ones(
    ranks, kind, summed_columns, monkeypatch
):
    """With niv_core the bubble holds the core columns, bit for bit where none is derived, and the outer ones' sum."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(bubble_gen, "SUMMED_COLUMNS", summed_columns)
    nk, nb, niv, niv_core, niw, beta = (4, 2, 1), 2, 5, 2, 2, 2.5
    make = {"plain": _make_momentum_g, "crossing": _make_crossing_g}.get(kind)
    g = make(nk, nb, niv + niw + 2, seed=41) if make else _make_transposed_g(nk, niv + niw + 2, [1, 0], seed=41)
    q_grid, involution = bz.KGrid(nk, symmetries=[]), np.array([1, 0])
    dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=create_comm_mock())
    whole = BubbleGenerator.create_generalized_chi0_q_fft(dist, g.copy(), niw, niv, q_grid, beta, involution=involution)
    core, outer = _core_and_outer_sum(ranks, g, niw, niv, niv_core, q_grid, beta, involution)
    kept = slice(niv - niv_core, niv + niv_core)
    expected = whole.mat[..., : kept.start].sum(axis=-1) + whole.mat[..., kept.stop :].sum(axis=-1)
    bound = 1e-5 * np.abs(whole.mat).max()
    assert (
        np.array_equal(core, whole.mat[..., kept])
        if kind == "plain"
        else np.allclose(core, whole.mat[..., kept], atol=bound)
    )
    assert np.allclose(outer, expected, atol=bound) and np.abs(expected).max() > 1e3 * bound


@pytest.mark.parametrize("kind", ["plain", "crossing", "transposed"])
def test_bubble_with_a_core_box_has_the_same_bits_on_one_rank_and_on_several(kind, monkeypatch):
    """The core columns and the sum of the outer ones do not depend on the rank count or on the column schedule."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(bubble_gen, "SUMMED_COLUMNS", 2)
    nk, nb, niv, niv_core, niw, beta = (4, 2, 1), 2, 5, 2, 2, 2.5
    make = {"plain": _make_momentum_g, "crossing": _make_crossing_g}.get(kind)
    g = make(nk, nb, niv + niw + 2, seed=43) if make else _make_transposed_g(nk, niv + niw + 2, [1, 0], seed=43)
    q_grid, involution = bz.KGrid(nk, symmetries=[]), np.array([1, 0])
    one = _core_and_outer_sum(1, g, niw, niv, niv_core, q_grid, beta, involution)
    for ranks, budget in ((2, bubble_gen.ROUND_BUFFER_BYTES), (3, 1), (5, 1)):
        with monkeypatch.context() as mp:
            mp.setattr(bubble_gen, "ROUND_BUFFER_BYTES", budget)  # a budget of one byte: one component, one column
            several = _core_and_outer_sum(ranks, g, niw, niv, niv_core, q_grid, beta, involution)
        assert np.array_equal(several[0], one[0]) and np.array_equal(several[1], one[1])


@pytest.mark.parametrize("ranks", [1, 3])
def test_bubble_with_a_core_box_transforms_one_column_per_piece_and_no_outer_column(ranks, monkeypatch):
    """The outer columns are transformed as their pieces: per bosonic frequency the core columns and one per piece."""
    import scipy as sp

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(bubble_gen, "SUMMED_COLUMNS", 4)
    nk, nb, niv, niv_core, niw, beta = (4, 2, 1), 2, 6, 2, 2, 2.5
    g, q_grid = _make_momentum_g(nk, nb, niv + niw + 2, seed=44), bz.KGrid(nk, symmetries=[])
    shapes = []
    _transform_spy(monkeypatch, lambda x: shapes.append(x.shape))
    _core_and_outer_sum(ranks, g, niw, niv, niv_core, q_grid, beta)
    pieces = BubbleGenerator._summed_pieces(niv, niv_core)
    assert [piece.tolist() for piece in pieces] == [[0, 1, 2, 3], [8, 9, 10, 11]]
    assert sum(int(np.prod(shape[3:])) for shape in shapes) == (niw + 1) * (2 * niv_core + len(pieces)) * nb**4


@pytest.mark.parametrize("serial", [True, False])
def test_bubble_with_a_core_box_peaks_the_same_however_many_pieces_it_sums(serial, monkeypatch):
    """Every transformed piece of outer columns is added to its frequency's sum as it comes, so the peak does not
    grow with the number of pieces."""
    nk, nb, niv, niv_core, niw = (32, 32, 1), 2, 40, 2, 2
    config.lattice.nk = nk
    rng = np.random.default_rng(4)
    shape = (*nk, nb, nb, 2 * (niv + niw + 2))
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=create_comm_mock())
    build = BubbleGenerator._create_generalized_chi0_q_fft_distributed
    if serial:
        build = BubbleGenerator.create_generalized_chi0_q_fft
    peaks = []
    # 10 pieces per bosonic frequency, then 76: at least as many as the kept columns, so the rounds stay the same
    for summed_columns in (8, 1):
        monkeypatch.setattr(bubble_gen, "SUMMED_COLUMNS", summed_columns)
        g = GreensFunction(mat.copy(), nk=nk)
        peaks.append(traced_peak(lambda: build(dist, g, niw, niv, q_grid, 2.5, blocks=True, niv_core=niv_core))[1])
    pieces = np.dtype(n_point_base.DTYPE).itemsize * q_grid.nk_irr * nb**4 * (niw + 1) * (76 - 10)
    assert abs(peaks[1] - peaks[0]) < pieces / 10


def test_sum_column_products_adds_the_products_of_the_columns_over_both_runs_of_frequencies():
    """The stacked product of a block of momenta gives the columns' elementwise products summed over the columns."""
    rng, nk, nb, n_v = np.random.default_rng(45), (3, 2, 2), 2, 9
    window = rng.standard_normal((12, nb * nb, n_v)) + 1j * rng.standard_normal((12, nb * nb, n_v))
    rev, columns, shift = BubbleGenerator._reversed_momenta(nk), np.array([3, 4, 7, 8]), 2
    components = np.array([0, 5, 6, 11, 15])
    out = np.empty((12, len(components)), dtype=window.dtype)
    BubbleGenerator._sum_column_products(
        out, window, rev, columns, shift, BubbleGenerator._pair_products(nb, components)
    )
    o1, o2, o3, o4 = np.unravel_index(components, (nb,) * 4)
    left, partner = window[:, o1 * nb + o4][..., columns], window[rev][:, o3 * nb + o2][..., columns - shift]
    assert np.allclose(out, (left * partner).sum(axis=-1), atol=1e-12)


@pytest.mark.parametrize("blocks, niv_core", [(False, 2), (True, 0), (True, 3), (True, 4)])
def test_bubble_refuses_a_core_box_without_blocks_or_not_inside_its_box(blocks, niv_core):
    """The outer columns are summed only for a bubble in bosonic blocks and a core box of 1 to niv - 1 frequencies."""
    nk, niv, niw = (2, 1, 1), 3, 1
    g, q_grid = _make_momentum_g(nk, 1, niv + niw + 1, seed=46), bz.KGrid(nk, symmetries=[])
    dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=create_comm_mock())
    with pytest.raises(ValueError, match="outer columns"):
        BubbleGenerator.create_generalized_chi0_q_fft(dist, g, niw, niv, q_grid, 2.0, blocks=blocks, niv_core=niv_core)


@pytest.mark.parametrize("ranks", [1, 2])
def test_bubble_calls_release_once_after_reading_the_greens_function_and_before_any_column(ranks, monkeypatch):
    """The caller's release runs once per rank, after every read of the Green's function, before the first transform."""
    import scipy as sp

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, niw, beta = (4, 4, 1), 2, 2, 2, 2.5
    g = _make_momentum_g(nk, nb, niv + niw + 2, seed=14)
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    ref = _fft_bubble_reference(g, niw, niv, q_grid, beta)
    g_ranks = [g.copy() for _ in range(ranks)]
    events, me = [], threading.get_ident
    _transform_spy(monkeypatch, lambda x: events.append(("transform", me())))

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)

        def release():
            events.append(("release", me()))
            g_ranks[rank].mat = None  # the caller frees the Green's function here

        return BubbleGenerator.create_generalized_chi0_q_fft(
            dist, g_ranks[rank], niw, niv, q_grid, beta, release=release
        ).mat

    res = [fn(create_comm_mock(), 0)] if ranks == 1 else run_parallel(ranks, fn)[1]
    assert np.array_equal(np.concatenate(res, axis=0), ref.mat)
    threads = {thread for _, thread in events}
    assert len(threads) == ranks and all(
        [e for e, t in events if t == thread][0] == "release"
        and [e for e, t in events if t == thread].count("release") == 1
        for thread in threads
    )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("symmetric", [True, False])
def test_column_transform_runs_inside_the_box_of_the_irreducible_rows_with_the_whole_transforms_bits(symmetric, dtype):
    """The irreducible rows carry the bits of the whole inverse transform; lines outside their box stay unfinished."""
    nk = (6, 6, 4)
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries() if symmetric else [])
    rng = np.random.default_rng(8)
    out = (rng.standard_normal((*nk, 3)) + 1j * rng.standard_normal((*nk, 3))).astype(dtype)
    whole = sp.fft.ifftn(out.copy(), axes=(0, 1, 2))
    rows = BubbleGenerator._inverse_transform_rows(out, q_grid, q_grid.irreducible_box())
    assert rows.dtype == dtype and np.array_equal(rows, whole.reshape(q_grid.nk_tot, -1)[q_grid.irrk_ind])
    assert np.array_equal(out, whole) == (not symmetric)


def test_column_pass_holds_one_component_group_of_a_column_not_the_whole_column():
    """With a one-component group a column pass peaks at its irreducible rows and one component, not at a column."""
    nk, nb = (64, 64, 1), 2
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=create_comm_mock())
    fill = lambda out, part, iw, iv, comps: out.fill(1.0)

    def run():
        BubbleGenerator._run_columns(
            dist, q_grid, 1, 1, 1, (nb,) * 4, np.complex64, fill, lambda where, b: None, group=1
        )

    assert traced_peak(run)[1] < q_grid.nk_tot * nb**4 * 8 / 2


def test_fft_bubble_distributed_with_node_shared_greens_function(monkeypatch):
    """The distributed bubble builds the R-space Green's function once per node in a shared window and matches."""
    import dgamore.mpi_utils as mpi_utils
    from dgamore.mpi_utils import MpiDistributor
    from tests.conftest import FAKE_MPI, run_parallel

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, niw, beta = (2, 2, 1), 2, 1, 1, 2.0
    g = _make_momentum_g(nk, nb, niv + niw + 1, seed=12)
    q_grid = bz.KGrid(nk, symmetries=[])
    ref = _fft_bubble_reference(g, niw, niv, q_grid, beta)

    # one Green's function per fake rank, as every MPI rank holds its own: cut_niv parks its source's mat at None
    # while it clones it (_clone_without_mat), so ranks sharing one object race on it
    g_ranks = [g.copy() for _ in range(4)]

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        return BubbleGenerator.create_generalized_chi0_q_fft(
            dist, g_ranks[rank], niw, niv, q_grid, beta, node_comm=node_comm
        ).mat

    _, res = run_parallel(4, fn, hostnames=["n0", "n0", "n1", "n1"])
    assembled = np.concatenate(res, axis=0)
    assert np.allclose(assembled, ref.mat, atol=1e-5)


@pytest.mark.parametrize("crossing", [False, True])
@pytest.mark.parametrize("nk, ranks", [((5, 1, 1), 5), ((2, 1, 1), 3)])
def test_fft_bubble_distributed_with_fewer_columns_than_ranks(nk, ranks, crossing, monkeypatch):
    """With fewer (w,v) columns or momenta than ranks the idle ranks still take part and the bubble matches."""
    import dgamore.mpi_utils as mpi_utils
    from dgamore.mpi_utils import MpiDistributor
    from tests.conftest import FAKE_MPI, run_parallel

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nb, niv, niw, beta = 1, 1, 0, 2.0
    g = (_make_crossing_g if crossing else _make_momentum_g)(nk, nb, niv + niw + 1, seed=13)
    q_grid = bz.KGrid(nk, symmetries=[])
    ref = _fft_bubble_reference(g, niw, niv, q_grid, beta)

    # one Green's function per fake rank, as every MPI rank holds its own: cut_niv parks its source's mat at None
    # while it clones it (_clone_without_mat), so ranks sharing one object race on it
    g_ranks = [g.copy() for _ in range(ranks)]

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        return BubbleGenerator.create_generalized_chi0_q_fft(dist, g_ranks[rank], niw, niv, q_grid, beta).mat

    _, res = run_parallel(ranks, fn)
    assembled = np.concatenate(res, axis=0)
    assert np.array_equal(assembled, ref.mat)


def test_crossing_bubble_matches_the_direct_bubble_and_derives_its_partners_from_their_own_momentum_bit_for_bit():
    """The derived column (w, w - v) is the conjugate of the computed (w, v) at the same q with orbitals 3412."""
    nk, nb, niv, niw, beta = (4, 3, 1), 2, 3, 3, 2.5
    n = niv + niw + 2
    g = _make_crossing_g(nk, nb, n, seed=75)
    # time reversal off by 1e-7, inside the guard
    g.mat[..., n:] += 1e-7 * _make_momentum_g(nk, nb, n, seed=76).mat[..., n:]
    g.mat[..., :n] = np.conj(g.mat[..., n:][..., ::-1].swapaxes(-2, -3))
    assert BubbleGenerator._has_crossing_symmetries(g, niv + niw)
    q_grid = bz.KGrid(nk, symmetries=[])
    bubble = _fft_bubble_reference(g, niw, niv, q_grid, beta).mat
    q_list = np.array(q_grid.get_irrq_list())
    direct = BubbleGenerator.create_generalized_chi0_q_loop(g, niw, niv, q_list, q_grid, beta).mat
    assert np.allclose(bubble, direct, atol=1e-4)
    columns, partners = BubbleGenerator._crossing_columns(MFHelper.wn(niw, return_only_positive=True), niv)
    for column, partner in zip(columns[partners >= 0], partners[partners >= 0]):
        (iw, iv), ip = divmod(column, 2 * niv), partner % (2 * niv)
        assert np.array_equal(bubble[..., iw, ip], np.conj(bubble[..., iw, iv].transpose(0, 3, 4, 1, 2)))


@pytest.mark.parametrize(
    "nb, ranks, hostnames, compressed, one_column_budget",
    [
        (2, 2, None, True, True),
        (2, 3, ["n0", "n0", "n1"], False, False),
        (3, 3, None, False, True),
        (1, 4, ["n0", "n0", "n1", "n1"], True, False),
    ],
)
def test_crossing_bubble_of_a_crossing_g_transforms_only_the_computed_columns_and_keeps_the_rank0_bits(
    nb, ranks, hostnames, compressed, one_column_budget, monkeypatch
):
    """On a symmetric G only the crossing's computed columns are transformed, with the rank-0 bits at any rank count."""
    import scipy as sp

    import dgamore.bubble_gen as bubble_gen

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, niv, niw, beta = (4, 4, 1), 4, 3, 2.5
    if one_column_budget:
        monkeypatch.setattr(bubble_gen, "ROUND_BUFFER_BYTES", int(np.prod(nk)) * nb**4 * 8)
    g = _make_crossing_g(nk, nb, niv + niw + 2, seed=70 + nb)
    g = g.compress_q_dimension() if compressed else g
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    n_computed = len(BubbleGenerator._crossing_columns(MFHelper.wn(niw, return_only_positive=True), niv)[0])
    shapes = []
    _transform_spy(monkeypatch, lambda x: shapes.append(x.shape))
    ref = _fft_bubble_reference(g, niw, niv, q_grid, beta).mat
    assert sum(s[-1] for s in shapes) == n_computed < (niw + 1) * 2 * niv
    shapes.clear()

    # one Green's function per fake rank, as every MPI rank holds its own: cut_niv parks its source's mat at None
    # while it clones it (_clone_without_mat), so ranks sharing one object race on it
    g_ranks = [g.copy() for _ in range(ranks)]

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED) if hostnames else None
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        return BubbleGenerator.create_generalized_chi0_q_fft(
            dist, g_ranks[rank], niw, niv, q_grid, beta, node_comm=node_comm
        ).mat

    _, res = run_parallel(ranks, fn, hostnames=hostnames)
    assert np.array_equal(np.concatenate(res, axis=0), ref)
    assert sum(s[-1] for s in shapes) == n_computed * nb**4


def test_crossing_bubble_exchanges_only_the_computed_columns(monkeypatch):
    """Every rank derives the partners of its own momenta, so only the computed columns are sent."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, niw, beta, ranks = (4, 4, 1), 2, 4, 3, 2.5, 3
    g = _make_crossing_g(nk, nb, niv + niw + 2, seed=81)
    q_grid = bz.KGrid(nk, symmetries=[])
    n_computed = len(BubbleGenerator._crossing_columns(MFHelper.wn(niw, return_only_positive=True), niv)[0])
    sent, isend = [], mpi_utils.isend_rows
    monkeypatch.setattr(
        mpi_utils,
        "isend_rows",
        lambda comm, arr, *args, **kwargs: sent.append(arr.shape[-1]) or isend(comm, arr, *args, **kwargs),
    )
    g_ranks = [g.copy() for _ in range(ranks)]

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        return BubbleGenerator.create_generalized_chi0_q_fft(dist, g_ranks[rank], niw, niv, q_grid, beta).mat

    run_parallel(ranks, fn)
    assert sum(sent) == n_computed * (ranks - 1)


@pytest.mark.parametrize("ranks", [1, 3])
def test_bubble_of_a_hermitian_g_without_time_reversal_transforms_every_column(ranks, monkeypatch):
    """A Hermitian G without time reversal skips the crossing: every column is transformed, with the plain bits."""
    import scipy as sp

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, niw, beta = (4, 4, 1), 2, 4, 3, 2.5
    g = _make_hermitian_g(nk, nb, niv + niw + 2, seed=80)
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    g_ranks = [g.copy() for _ in range(2 * ranks)]

    def bubble(first: int) -> np.ndarray:
        if ranks == 1:
            return _fft_bubble_reference(g_ranks[first], niw, niv, q_grid, beta).mat

        def fn(comm, rank):
            dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
            return BubbleGenerator.create_generalized_chi0_q_fft(
                dist, g_ranks[first + rank], niw, niv, q_grid, beta
            ).mat

        return np.concatenate(run_parallel(ranks, fn)[1], axis=0)

    shapes = []
    _transform_spy(monkeypatch, lambda x: shapes.append(x.shape))
    result = bubble(0)
    assert sum(int(np.prod(s[3:])) for s in shapes) == (niw + 1) * 2 * niv * nb**4
    monkeypatch.setattr(BubbleGenerator, "_has_crossing_symmetries", staticmethod(lambda *args: False))
    assert np.array_equal(result, bubble(ranks))


def _make_transposed_g(nk: tuple, niv: int, pi: list, seed: int = 0) -> GreensFunction:
    """Builds a crossing Green's function that also obeys G(k)_12 = G(k)_{pi(2) pi(1)} bit for bit at every k."""
    g = _make_crossing_g(nk, len(pi), niv, seed, hermitian=False)
    g.mat[...] = (g.mat + g.mat.swapaxes(-2, -3)[..., pi, :, :][..., :, pi, :]) / 2  # commutative: same bits
    g.mat[..., :niv] = np.conj(g.mat[..., niv:][..., ::-1].swapaxes(-2, -3))
    return g


@pytest.mark.parametrize("pi, ranks", [([0, 1], 1), ([0, 1], 3), ([1, 0], 3), ([2, 3, 0, 1], 1), ([2, 3, 0, 1], 2)])
def test_bubble_of_a_transposed_g_transforms_only_its_independent_orbital_components(pi, ranks, monkeypatch):
    """With G_12 = G_pi(2)pi(1) one of each pair of components (1234), (pi4 pi3 pi2 pi1) is transformed and copied."""
    import scipy as sp

    from tests.conftest import create_comm_mock

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, niw, beta, p = (4, 2, 1), len(pi), 3, 2, 2.5, np.array(pi)
    g = _make_transposed_g(nk, niv + niw + 2, pi, seed=90 + nb)
    q_grid = bz.KGrid(nk, symmetries=[])
    involution = None if pi == sorted(pi) else p
    o = np.indices((nb,) * 4).reshape(4, -1)
    flat, partner = np.ravel_multi_index(o, (nb,) * 4), np.ravel_multi_index(
        (p[o[3]], p[o[2]], p[o[1]], p[o[0]]), (nb,) * 4
    )
    n_independent = np.count_nonzero(flat <= partner)
    g_ranks = [g.copy() for _ in range(ranks)]

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        return BubbleGenerator.create_generalized_chi0_q_fft(
            dist, g_ranks[rank], niw, niv, q_grid, beta, involution=involution
        ).mat

    def bubble():
        return np.concatenate(run_parallel(ranks, fn)[1], axis=0) if ranks > 1 else fn(create_comm_mock(), 0)

    with monkeypatch.context() as mp:
        mp.setattr(BubbleGenerator, "_orbital_transpose_permutation", staticmethod(lambda *args, **kwargs: None))
        every = bubble()
    shapes = []
    _transform_spy(monkeypatch, lambda x: shapes.append(x.shape))
    independent = bubble()
    wn = MFHelper.wn(niw, return_only_positive=True)
    crossing = BubbleGenerator._has_crossing_symmetries(g, niv + niw)
    n_columns = len(BubbleGenerator._crossing_columns(wn, niv)[0]) if crossing else len(wn) * 2 * niv
    assert sum(int(np.prod(s[3:])) for s in shapes) == n_columns * n_independent and n_independent < nb**4
    assert np.allclose(independent, every, atol=1e-6 * np.abs(every).max())
    assert np.array_equal(
        independent, independent.transpose(0, 4, 3, 2, 1, 5, 6)[:, p][:, :, p][:, :, :, p][:, :, :, :, p]
    )


@pytest.mark.parametrize("ranks", [1, 3])
def test_orbital_transpose_permutation_is_the_identity_or_the_involution_the_g_obeys(ranks, monkeypatch):
    """A symmetric G gives the identity, a G transposed by a swap that swap; a random, broken or one-band G None."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, n, swap = (4, 2, 1), 5, np.array([1, 0])
    broken = _make_transposed_g(nk, n, [0, 1], seed=3)
    broken.mat[1, 0, 0, 0, 1, 2] += 1e-4 * np.abs(broken.mat).max()
    cases = [
        (_make_transposed_g(nk, n, [0, 1], seed=3), swap, [0, 1]),
        (_make_transposed_g(nk, n, [1, 0], seed=4), swap, [1, 0]),
        (_make_transposed_g(nk, n, [1, 0], seed=4), None, None),
        (_make_crossing_g(nk, 2, n, seed=5), swap, None),
        (_make_crossing_g(nk, 1, n, seed=6), None, None),
        (broken, swap, None),
    ]
    for g, involution, expected in cases:
        found = run_parallel(
            ranks, lambda comm, rank: BubbleGenerator._orbital_transpose_permutation(g, n, involution, comm)
        )[1]
        assert all((f is None) if expected is None else np.array_equal(f, expected) for f in found)


@pytest.mark.parametrize("crossing", [False, True])
@pytest.mark.parametrize("size", [1, 2])
def test_fft_bubble_subtracted_in_place_has_the_bits_of_the_difference_of_both_bubbles(size, crossing, monkeypatch):
    """A bubble subtracted from another as its blocks arrive equals a.sub(b) of the two built bubbles bit for bit."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, niw, beta = (4, 4, 1), 2, 2, 2, 2.5
    make = _make_crossing_g if crossing else _make_momentum_g
    greens = [make(nk, nb, niv + niw + 2, seed=seed) for seed in (14, 15)]
    for g in greens:
        g.mat[..., 1, 0, :] *= 1e-7  # bubble entries below the filter threshold
        g.mat[..., 0, 1, :] *= 1e-7  # and the transposed partners, so both symmetries survive
    assert all(BubbleGenerator._has_crossing_symmetries(g, niv + niw) == crossing for g in greens)
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        a, b, target = (
            BubbleGenerator.create_generalized_chi0_q_fft(dist, g, niw, niv, q_grid, beta) for g in (*greens, greens[0])
        )
        out = BubbleGenerator.create_generalized_chi0_q_fft(dist, greens[1], niw, niv, q_grid, beta, subtract_from=a)
        return out is a, a.mat, target.sub(b, copy=False).mat

    _, results = run_parallel(size, fn)
    assert all(same and np.array_equal(out, ref) for same, out, ref in results)
    assert np.any(np.concatenate([ref for *_, ref in results]) == 0)


def test_distributed_fft_bubble_subtracted_in_place_never_allocates_its_own_array():
    """The column path subtracting into a bubble peaks below the bubble it would otherwise build, on one rank."""
    nk, nb, niv, niw, beta = (4, 4, 1), 2, 6, 6, 2.5
    g = _make_momentum_g(nk, nb, niv + niw + 2, seed=16)
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=create_comm_mock())
    peaks = []
    for subtract in (False, True):
        target = BubbleGenerator._create_generalized_chi0_q_fft_distributed(dist, g, niw, niv, q_grid, beta)
        _, peak = traced_peak(
            lambda: BubbleGenerator._create_generalized_chi0_q_fft_distributed(
                dist, g, niw, niv, q_grid, beta, subtract_from=target if subtract else None
            )
        )
        peaks.append(peak)
    assert peaks[0] - peaks[1] >= 0.95 * target.mat.nbytes


def test_distributed_fft_bubble_subtracts_received_blocks_in_the_precision_they_were_sent_in(monkeypatch):
    """On 2 ranks a complex64 bubble subtracted into a complex128 target keeps its own rounding in every block."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, niw, beta = (4, 4, 1), 2, 2, 2, 2.5
    greens = [_make_momentum_g(nk, nb, niv + niw + 2, seed=seed) for seed in (17, 18)]
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        a, b = (BubbleGenerator.create_generalized_chi0_q_fft(dist, g, niw, niv, q_grid, beta) for g in greens)
        target = types.SimpleNamespace(mat=a.mat.astype(np.complex128))
        BubbleGenerator.create_generalized_chi0_q_fft(dist, greens[1], niw, niv, q_grid, beta, subtract_from=target)
        return b.mat.dtype, target.mat, a.mat.astype(np.complex128) - b.mat

    _, results = run_parallel(2, fn)
    assert all(dtype == np.complex64 and np.array_equal(out, ref) for dtype, out, ref in results)


@pytest.mark.parametrize("niw, niv", [(0, 3), (3, 2), (2, 4), (5, 1), (40, 140)])
def test_crossing_columns_split_every_frequency_into_computed_columns_and_their_partners(niw, niv):
    """Every column is computed or the v' = w - v partner of exactly one computed column, which lies above it."""
    wn = MFHelper.wn(niw, return_only_positive=True)
    n_v = 2 * niv
    columns, partners = BubbleGenerator._crossing_columns(wn, niv)
    derived = partners[partners >= 0]
    assert np.array_equal(np.sort(np.concatenate([columns, derived])), np.arange(len(wn) * n_v))
    iw, iv = np.divmod(columns[partners >= 0], n_v)
    assert np.array_equal(derived // n_v, iw) and np.array_equal(derived % n_v, 2 * niv + wn[iw] - 1 - iv)
    assert np.all(derived % n_v > iv)
    assert np.sum(columns < n_v) == niv  # w = 0 pairs every v with -v
    if (niw, niv) == (40, 140):
        assert len(columns) == 6160


@pytest.mark.parametrize("compressed", [False, True])
def test_crossing_guard_holds_for_a_hermitian_time_reversal_g_and_fails_without_either(compressed, monkeypatch):
    """The guard agrees over the ranks, sees a perturbation in one rank's share and ignores one outside the window."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, niv_window = (4, 3, 1), 2, 5, 3
    g = _make_crossing_g(nk, nb, niv, seed=50)
    inside, outside = g.copy(), g.copy()
    inside.mat[3, 2, 0, 0, 1, niv - niv_window] += 1e-3  # flat k 11 is rank 2's share, its -k row 4 rank 1's
    outside.mat[3, 2, 0, 0, 1, niv - niv_window - 1] += 1e-3
    hermitian_only = _make_hermitian_g(nk, nb, niv, seed=51)
    time_reversal_only = _make_crossing_g(nk, nb, niv, seed=52, hermitian=False)
    greens = [g, inside, outside, hermitian_only, time_reversal_only]
    greens = [x.compress_q_dimension() if compressed else x for x in greens]

    def fn(comm, rank):
        return [BubbleGenerator._has_crossing_symmetries(x, niv_window, comm) for x in greens]

    expected = [True, False, True, False, False]
    assert run_parallel(3, fn)[1] == [expected] * 3
    assert [BubbleGenerator._has_crossing_symmetries(x, niv_window) for x in greens] == expected


@pytest.mark.parametrize("dtype, holds", [(np.complex64, True), (np.complex128, False)])
def test_crossing_guard_demands_the_storage_precision_below_one_in_a_million(dtype, holds, monkeypatch):
    """A 1e-7 break of time reversal or Hermiticity passes in complex64 and fails in complex128 (64 ulps)."""
    monkeypatch.setattr(n_point_base, "DTYPE", dtype)
    nk, nb, niv = (4, 3, 1), 2, 5
    exact = _make_crossing_g(nk, nb, niv, seed=53)
    noise = 1e-7 * np.abs(exact.mat).max()
    time_reversal, hermiticity = exact.copy(), exact.copy()
    time_reversal.mat[..., niv:] += noise * _make_momentum_g(nk, nb, niv, seed=54).mat[..., niv:] / 5
    time_reversal.mat[..., :niv] = np.conj(time_reversal.mat[..., niv:][..., ::-1].swapaxes(-2, -3))
    hermiticity.mat[1, 2, 0, 0, 1, 0] += noise
    assert exact.mat.dtype == dtype and BubbleGenerator._has_crossing_symmetries(exact, niv)
    assert [BubbleGenerator._has_crossing_symmetries(g, niv) for g in (time_reversal, hermiticity)] == [holds] * 2


def test_column_pass_peak_does_not_grow_with_the_number_of_rounds():
    """A rank drops a round's irreducible rows before it builds the next round, so four rounds peak as one does."""
    nk, nb, n_v = (16, 16, 1), 2, 8
    q_grid = bz.KGrid(nk, symmetries=[])
    dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=create_comm_mock())

    def peak(n_w: int) -> int:
        def run():
            fill = lambda out, part, iw, iv, comps: out.fill(1.0)
            BubbleGenerator._run_columns(
                dist, q_grid, n_w, n_v, 1, (nb,) * 4, np.complex64, fill, lambda where, b: None
            )

        return traced_peak(run)[1]

    # under coverage's sysmon core the first call reads low: traced_peak subtracts the tables coverage allocates after
    # the peak for code it sees first
    peak(1)
    one_round = peak(1)
    assert peak(4) <= 1.05 * one_round


@pytest.mark.parametrize("n_parts", [1, 2])
def test_column_ring_hands_the_columns_of_consecutive_sources_to_one_deliver_call(n_parts, monkeypatch):
    """With one column per round a rank gets every column once, part by part, several sources per deliver call."""
    import scipy as sp

    import dgamore.bubble_gen as bubble_gen

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, comp, n_w, n_v, ranks = (4, 4, 2), (3,), 3, 10, 5
    q_grid = bz.KGrid(nk, symmetries=[])
    monkeypatch.setattr(bubble_gen, "ROUND_BUFFER_BYTES", q_grid.nk_tot * comp[0] * 8)
    rng = np.random.default_rng(5)
    pattern = (rng.standard_normal((n_parts, n_w * n_v, *nk, *comp)) + 0j).astype(np.complex64)
    ref = np.empty((q_grid.nk_irr, *comp, n_parts, n_w * n_v), dtype=np.complex64)
    for part in range(n_parts):
        for c in range(n_w * n_v):
            column = sp.fft.ifftn(pattern[part, c][..., None].copy(), axes=(0, 1, 2), overwrite_x=True)
            ref[..., part, c] = column.reshape(q_grid.nk_tot, *comp, 1)[q_grid.irrk_ind][..., 0]

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        got, calls = np.zeros((dist.my_size, *comp, n_parts, n_w * n_v), dtype=np.complex64), []

        def fill(out, part, iw, iv, comps):
            out[...] = pattern[part, iw * n_v + iv][..., comps]

        def deliver(where, block):
            calls.append(where)
            got[..., where] = block

        BubbleGenerator._run_columns(dist, q_grid, n_w, n_v, n_parts, comp, np.complex64, fill, deliver)
        return np.array_equal(got, ref[dist.my_slice]), len(calls)

    results = run_parallel(ranks, fn)[1]
    assert all(same for same, _ in results) and all(n_calls < n_w * n_v for _, n_calls in results)


@pytest.mark.parametrize("subtract", [False, True])
def test_bubble_of_a_transposed_crossing_g_in_one_column_rounds_keeps_the_one_rank_bits(subtract, monkeypatch):
    """Batched blocks with orbital components and crossing partners give the one-rank bubble bit for bit."""
    import dgamore.bubble_gen as bubble_gen

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, niv, niw, beta, ranks, pi = (4, 2, 1), 3, 2, 2.5, 4, np.array([1, 0])
    greens = [_make_transposed_g(nk, niv + niw + 2, list(pi), seed=seed) for seed in (95, 96)]
    assert all(BubbleGenerator._has_crossing_symmetries(g, niv + niw) for g in greens)
    assert np.array_equal(BubbleGenerator._orbital_transpose_permutation(greens[0], niv + niw, pi), pi)
    q_grid = bz.KGrid(nk, symmetries=[])
    one_rank = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=create_comm_mock())
    a, b = (
        BubbleGenerator.create_generalized_chi0_q_fft(one_rank, g.copy(), niw, niv, q_grid, beta, None, None, pi)
        for g in greens
    )
    ref = a.sub(b, copy=False).mat if subtract else b.mat
    monkeypatch.setattr(bubble_gen, "ROUND_BUFFER_BYTES", q_grid.nk_tot * 2**4 * 8)
    g_ranks = [[g.copy() for g in greens] for _ in range(ranks)]

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        target = None
        if subtract:
            target = BubbleGenerator.create_generalized_chi0_q_fft(
                dist, g_ranks[rank][0], niw, niv, q_grid, beta, None, None, pi
            )
        return BubbleGenerator.create_generalized_chi0_q_fft(
            dist, g_ranks[rank][1], niw, niv, q_grid, beta, None, target, pi
        ).mat

    assert np.array_equal(np.concatenate(run_parallel(ranks, fn)[1], axis=0), ref)


def test_column_ring_of_a_round_runs_behind_the_next_rounds_columns(monkeypatch):
    """On a slow link round 1's blocks may arrive after round 2 is filled, so their delivery waits for every fill."""
    import threading

    import dgamore.bubble_gen as bubble_gen

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(bubble_gen, "BEHIND_STEP_SECONDS", -1.0)
    nk, comp, n_w, ranks = (4, 2, 1), (2,), 3, 3
    q_grid = bz.KGrid(nk, symmetries=[])
    monkeypatch.setattr(bubble_gen, "ROUND_BUFFER_BYTES", q_grid.nk_tot * comp[0] * 8)
    filled, lock, every_rank_filled = set(), threading.Lock(), threading.Event()

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)

        def fill(out, part, iw, iv, comps):
            out.fill(1.0)
            with lock:
                filled.add((rank, iw))
                if sum(w == 2 for _, w in filled) == ranks:
                    every_rank_filled.set()

        def deliver(where, block):
            cols = np.arange(n_w * ranks)[where]
            if np.any((cols // ranks == 1) & (cols != ranks + rank)) and not every_rank_filled.wait(timeout=5):
                raise TimeoutError("round 1 arrived before every rank filled round 2")

        BubbleGenerator._run_columns(dist, q_grid, n_w, ranks, 1, comp, np.complex64, fill, deliver)

    run_parallel(ranks, fn)


@pytest.mark.parametrize("thread_level, behind_step", [(1, -1.0), (3, float("inf"))])
def test_column_ring_stays_on_the_calling_thread_below_serialized_mpi_or_on_a_fast_link(
    thread_level, behind_step, monkeypatch
):
    """Below THREAD_SERIALIZED, or with ring steps that wait less than BEHIND_STEP_SECONDS, no round runs behind."""
    import threading

    import dgamore.bubble_gen as bubble_gen

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(FAKE_MPI, "Query_thread", lambda: thread_level)
    monkeypatch.setattr(bubble_gen, "BEHIND_STEP_SECONDS", behind_step)
    nk, comp, n_w, ranks = (4, 2, 1), (2,), 3, 3
    q_grid = bz.KGrid(nk, symmetries=[])
    monkeypatch.setattr(bubble_gen, "ROUND_BUFFER_BYTES", q_grid.nk_tot * comp[0] * 8)

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        caller, threads = threading.current_thread(), []
        deliver = lambda where, block: threads.append(threading.current_thread())
        fill = lambda out, part, iw, iv, comps: out.fill(1.0)
        BubbleGenerator._run_columns(dist, q_grid, n_w, ranks, 1, comp, np.complex64, fill, deliver)
        return len(threads) > 0 and all(t is caller for t in threads)

    assert all(run_parallel(ranks, fn)[1])


def test_column_ring_stays_on_the_calling_thread_when_one_late_rank_holds_up_one_step_of_the_others(monkeypatch):
    """A rank late to round 0 makes every other rank wait in one ring step only, which leaves the exchanges in front."""
    import threading
    import time

    import dgamore.bubble_gen as bubble_gen

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, comp, n_w, ranks = (4, 2, 1), (2,), 3, 5
    q_grid = bz.KGrid(nk, symmetries=[])
    monkeypatch.setattr(bubble_gen, "ROUND_BUFFER_BYTES", q_grid.nk_tot * comp[0] * 8)

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        caller, threads = threading.current_thread(), []
        deliver = lambda where, block: threads.append(threading.current_thread())
        fill = lambda out, part, iw, iv, comps: (time.sleep(0.2) if (rank, iw) == (0, 0) else None, out.fill(1.0))
        BubbleGenerator._run_columns(dist, q_grid, n_w, ranks, 1, comp, np.complex64, fill, deliver)
        return all(t is caller for t in threads)

    assert all(run_parallel(ranks, fn)[1])


def _step_clock(waits_ms: list) -> types.SimpleNamespace:
    """A ``time`` stand-in whose ``perf_counter`` pairs on each thread lie ``waits_ms`` apart, then stand still."""
    import itertools
    import threading

    state = threading.local()
    stamps = list(itertools.accumulate(w / 1e3 for ms in waits_ms for w in (ms, 0.0)))

    def perf_counter():
        if not hasattr(state, "ticks"):
            state.ticks = itertools.chain([0.0], stamps, itertools.repeat(stamps[-1]))
        return next(state.ticks)

    return types.SimpleNamespace(perf_counter=perf_counter)


@pytest.mark.parametrize(
    "waits_ms, behind", [([18.0, 6.0, 3.0, 2.5, 0.02, 0.02, 0.0], False), ([9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0], True)]
)
def test_column_ring_moves_behind_the_columns_only_when_most_steps_of_round_0_waited(waits_ms, behind, monkeypatch):
    """Few long round-0 waits keep the exchanges in front, long waits throughout move them behind."""
    import threading

    import dgamore.bubble_gen as bubble_gen

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(bubble_gen, "time", _step_clock(waits_ms))
    nk, comp, n_w, ranks = (4, 2, 1), (2,), 3, len(waits_ms) + 1
    q_grid = bz.KGrid(nk, symmetries=[])
    monkeypatch.setattr(bubble_gen, "ROUND_BUFFER_BYTES", q_grid.nk_tot * comp[0] * 8)

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        caller, threads = threading.current_thread(), []
        deliver = lambda where, block: threads.append(threading.current_thread())
        fill = lambda out, part, iw, iv, comps: out.fill(1.0)
        BubbleGenerator._run_columns(dist, q_grid, n_w, ranks, 1, comp, np.complex64, fill, deliver)
        return any(t is not caller for t in threads)

    assert run_parallel(ranks, fn)[1] == [behind] * ranks


def test_column_ring_raises_an_error_of_the_exchange_behind_the_columns(monkeypatch):
    """An exception raised while a round's blocks arrive behind the next round's columns reaches the caller."""
    import dgamore.bubble_gen as bubble_gen

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(bubble_gen, "BEHIND_STEP_SECONDS", -1.0)
    nk, comp, n_w, ranks = (4, 2, 1), (2,), 3, 2
    q_grid = bz.KGrid(nk, symmetries=[])
    monkeypatch.setattr(bubble_gen, "ROUND_BUFFER_BYTES", q_grid.nk_tot * comp[0] * 8)

    def fn(comm, rank):
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)

        def deliver(where, block):
            cols = np.arange(n_w * ranks)[where]
            if np.any((cols // ranks == 1) & (cols != ranks + rank)):
                raise ValueError("lost block")

        fill = lambda out, part, iw, iv, comps: out.fill(1.0)
        BubbleGenerator._run_columns(dist, q_grid, n_w, ranks, 1, comp, np.complex64, fill, deliver)

    with pytest.raises(AssertionError, match="lost block"):
        run_parallel(ranks, fn)


def _on_ranks(ranks: int, fn, hostnames=None) -> list:
    """Runs fn(comm, rank) on the single-rank mock communicator for one rank, else on threaded fake ranks."""
    return [fn(create_comm_mock(), 0)] if ranks == 1 else run_parallel(ranks, fn, hostnames=hostnames)[1]


def _window_bubbles(comm, greens, niv, niw, q_grid, beta, bounds) -> list:
    """Builds the windows of G and the changes, runs the window bubble per bosonic window and frees the windows."""
    node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
    dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
    built = [sde_kernels.build_rspace_giwk_window(g, node_comm, niv_window=niv + niw) for g in greens]
    groups = [
        BubbleGenerator.create_generalized_chi0_q_fft_window(
            dist, built[0][0], niv, q_grid, beta, (w0, w1), [g_r for g_r, _ in built[1:]]
        )
        for w0, w1 in zip(bounds[:-1], bounds[1:])
    ]
    wins = [win for _, win in built]
    built = None
    for win in wins:
        mpi_utils.free_shared_window(win, node_comm)
    return [np.concatenate([group[i].mat for group in groups], axis=-2) for i in range(len(greens))]


@pytest.mark.parametrize("bounds", [(0, 4), (0, 3, 4), (0, 1, 2, 3, 4)])
@pytest.mark.parametrize(
    "nb, ranks, hostnames, compressed",
    [(1, 1, None, False), (2, 1, None, True), (2, 3, ["n0", "n0", "n1"], True), (3, 2, None, False)],
)
def test_window_bubble_columns_have_the_bits_of_the_whole_bubble(bounds, nb, ranks, hostnames, compressed, monkeypatch):
    """Every bosonic window of the window bubble holds the bits of the rank-0 bubble's columns at any rank count."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, niv, niw, beta = (4, 4, 1), 3, 3, 2.5
    g = _make_momentum_g(nk, nb, niv + niw + 2, seed=30 + nb)
    g = g.compress_q_dimension() if compressed else g
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    ref = _fft_bubble_reference(g, niw, niv, q_grid, beta).mat

    def fn(comm, rank):
        return _window_bubbles(comm, [g], niv, niw, q_grid, beta, bounds)[0]

    assert np.array_equal(np.concatenate(_on_ranks(ranks, fn, hostnames), axis=0), ref)


@pytest.mark.parametrize("one_column_budget", [False, True])
@pytest.mark.parametrize("nb, ranks, hostnames", [(1, 1, None), (2, 1, None), (2, 3, ["n0", "n0", "n1"])])
def test_window_bubble_responses_are_window_invariant_and_match_the_polarization_pair(
    nb, ranks, hostnames, one_column_budget, monkeypatch
):
    """Each change's bilinear bubble keeps its bits in any bosonic window and equals the c128 polarization pair."""
    import dgamore.bubble_gen as bubble_gen

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    monkeypatch.setattr(n_point_base, "DTYPE", np.complex128)
    nk, niv, niw, beta = (4, 4, 1), 3, 3, 2.5
    if one_column_budget:
        monkeypatch.setattr(bubble_gen, "ROUND_BUFFER_BYTES", int(np.prod(nk)) * nb**4 * 16)
    g, *dgs = (_make_momentum_g(nk, nb, niv + niw + 2, seed=seed) for seed in (40, 41, 42))
    for x in (g, *dgs):
        x.mat[..., nb - 1, 0, :] *= 1e-7 if nb > 1 else 1.0  # entries of the shifted bubbles below the filter threshold
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    polarizations = []
    for dg in dgs:
        s = float(np.linalg.norm(g.mat) / np.linalg.norm(dg.mat))
        shifted = (
            GreensFunction(g.mat + sign * s * dg.mat, has_compressed_q_dimension=False, nk=nk) for sign in (1, -1)
        )
        plus, minus = (_fft_bubble_reference(x, niw, niv, q_grid, beta).mat for x in shifted)
        polarizations.append((plus - minus) * (0.5 / s))

    def fn(comm, rank):
        whole = _window_bubbles(comm, [g, *dgs], niv, niw, q_grid, beta, (0, niw + 1))
        return whole, _window_bubbles(comm, [g, *dgs], niv, niw, q_grid, beta, (0, 1, 3, 4))

    results = _on_ranks(ranks, fn, hostnames)
    assert all(np.array_equal(w, s) for whole, split in results for w, s in zip(whole, split))
    for i, polarization in enumerate(polarizations):
        assert np.allclose(np.concatenate([whole[i + 1] for whole, _ in results]), polarization, rtol=0, atol=1e-12)


def test_window_bubble_response_in_complex64_stays_within_ten_times_the_floor_of_the_polarization_pair(monkeypatch):
    """The c64 bilinear bubble differs from the c64 polarization pair by at most 10x that pair's distance to c128."""
    nk, nb, niv, niw, beta = (4, 4, 1), 2, 3, 3, 2.5
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    results = {}
    for dtype in (np.complex128, np.complex64):
        monkeypatch.setattr(n_point_base, "DTYPE", dtype)
        g, dg = (_make_momentum_g(nk, nb, niv + niw + 2, seed=seed) for seed in (52, 53))
        s = float(np.linalg.norm(g.mat) / np.linalg.norm(dg.mat))
        shifted = (
            GreensFunction(g.mat + sign * s * dg.mat, has_compressed_q_dimension=False, nk=nk) for sign in (1, -1)
        )
        plus, minus = (_fft_bubble_reference(x, niw, niv, q_grid, beta).mat for x in shifted)
        response = _window_bubbles(create_comm_mock(), [g, dg], niv, niw, q_grid, beta, (0, 2, niw + 1))[1]
        results[dtype] = ((plus - minus) * (0.5 / s), response)
    (polarization128, _), (polarization64, response64) = results[np.complex128], results[np.complex64]
    floor = np.abs(polarization64 - polarization128).max()
    assert np.allclose(response64, polarization64, rtol=0, atol=10 * floor)


def test_window_bubble_gives_a_rank_without_momenta_empty_bubbles(monkeypatch):
    """With more ranks than irreducible momenta the empty rank gets empty bubbles and the others the rank-0 bits."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, niw, beta = (2, 2, 1), 2, 2, 1, 2.0
    g, dg = (_make_momentum_g(nk, nb, niv + niw + 1, seed=seed) for seed in (43, 44))
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    ref = _fft_bubble_reference(g, niw, niv, q_grid, beta).mat

    def fn(comm, rank):
        forward, response = _window_bubbles(comm, [g, dg], niv, niw, q_grid, beta, (0, 1, 2))
        return forward, response.shape

    results = run_parallel(4, fn)[1]
    assert results[0][0].shape == (0, nb, nb, nb, nb, niw + 1, 2 * niv) == results[0][1]
    assert np.array_equal(np.concatenate([forward for forward, _ in results], axis=0), ref)


@pytest.mark.parametrize("w_window", [(0, 3), (1, 1)])
def test_window_bubble_refuses_an_empty_window_or_one_beyond_the_rspace_frequencies(w_window):
    """A bosonic window that is empty or whose shifts leave the real-space window raises instead of wrapping around."""
    nk, nb, niv, niw, beta = (2, 2, 1), 1, 2, 1, 2.0
    g = _make_momentum_g(nk, nb, niv + niw + 1, seed=45)
    q_grid = bz.KGrid(nk, symmetries=[])
    dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=create_comm_mock())
    g_r, _ = sde_kernels.build_rspace_giwk_window(g, create_comm_mock(), niv_window=niv + niw)
    with pytest.raises(ValueError):
        BubbleGenerator.create_generalized_chi0_q_fft_window(dist, g_r, niv, q_grid, beta, w_window)


def test_window_bubble_peaks_at_its_bubbles_and_one_column_round_without_copying_a_window():
    """On one rank the window bubble peaks at its bubbles and one round of columns, far below a window."""
    nk, nb, niv, niw, beta = (8, 8, 1), 2, 4, 3, 2.5
    g, dg = (_make_momentum_g(nk, nb, 402, seed=seed) for seed in (46, 47))
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=create_comm_mock())
    g_r, dg_r = (sde_kernels.build_rspace_giwk_window(x, create_comm_mock(), niv_window=400)[0] for x in (g, dg))

    def run():
        return BubbleGenerator.create_generalized_chi0_q_fft_window(dist, g_r, niv, q_grid, beta, (0, niw + 1), [dg_r])

    run()
    bubbles, peak = traced_peak(run)
    column, ufunc_buffers = q_grid.nk_tot * nb**4 * g_r.itemsize, 3 * np.getbufsize() * g_r.itemsize
    model = sum(bubble.mat.nbytes for bubble in bubbles) + 2 * niv * column * (1 + 4 * q_grid.nk_irr / q_grid.nk_tot)
    assert peak <= model + ufunc_buffers + 4 * q_grid.nk_tot * nb**2 * g_r.itemsize < g_r.nbytes / 2


@pytest.mark.parametrize("ranks, hostnames", [(1, None), (3, ["n0", "n0", "n1"])])
def test_window_bubble_without_the_bubble_of_g_returns_the_bits_of_its_responses(ranks, hostnames, monkeypatch):
    """Without the bubble of G the pass returns only the bilinear bubbles, with the bits they have beside it."""
    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, niw, beta = (4, 4, 1), 2, 3, 3, 2.5
    greens = [_make_momentum_g(nk, nb, niv + niw + 2, seed=seed) for seed in (60, 61, 62)]
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())

    def fn(comm, rank):
        node_comm = comm.Split_type(FAKE_MPI.COMM_TYPE_SHARED)
        dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=comm)
        built = [sde_kernels.build_rspace_giwk_window(g, node_comm, niv_window=niv + niw) for g in greens]
        g_r, dg_rs = built[0][0], [g for g, _ in built[1:]]
        window = BubbleGenerator.create_generalized_chi0_q_fft_window
        both = [b.mat.copy() for b in window(dist, g_r, niv, q_grid, beta, (1, 4), dg_rs)[1:]]
        alone = [b.mat.copy() for b in window(dist, g_r, niv, q_grid, beta, (1, 4), dg_rs, with_forward=False)]
        wins = [win for _, win in built]
        built = g_r = dg_rs = None
        for win in wins:
            mpi_utils.free_shared_window(win, node_comm)
        return both, alone

    results = _on_ranks(ranks, fn, hostnames)
    assert all(len(alone) == 2 and all(np.array_equal(a, b) for a, b in zip(both, alone)) for both, alone in results)


@pytest.mark.parametrize("ranks", [1, 2])
def test_window_bubble_adds_the_second_product_of_a_change_in_blocks_of_momenta_with_the_same_bits(ranks, monkeypatch):
    """The bilinear bubble written in blocks of a few momenta has the bits of the bubble written in one block."""
    import dgamore.bubble_gen as bubble_gen

    monkeypatch.setattr(mpi_utils, "MPI", FAKE_MPI)
    nk, nb, niv, niw, beta = (4, 4, 1), 2, 3, 3, 2.5
    greens = [_make_momentum_g(nk, nb, niv + niw + 2, seed=seed) for seed in (63, 64)]
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())

    def fn(comm, rank):
        return _window_bubbles(comm, greens, niv, niw, q_grid, beta, (0, niw + 1))[1]

    whole = _on_ranks(ranks, fn)
    monkeypatch.setattr(bubble_gen, "ROUND_BUFFER_BYTES", 3 * nb**4 * np.dtype(n_point_base.DTYPE).itemsize)
    assert all(np.array_equal(a, b) for a, b in zip(_on_ranks(ranks, fn), whole))


def test_window_bubble_on_one_rank_transforms_all_fermionic_columns_of_a_frequency_at_once(monkeypatch):
    """A single rank skips the column pass and runs one transform per bosonic frequency and bubble."""
    import scipy as sp

    nk, nb, niv, niw, beta = (4, 4, 1), 2, 3, 3, 2.5
    g, dg = (_make_momentum_g(nk, nb, niv + niw + 2, seed=seed) for seed in (65, 66))
    q_grid = bz.KGrid(nk, bz.two_dimensional_square_symmetries())
    dist = MpiDistributor.create_distributor(ntasks=q_grid.nk_irr, comm=create_comm_mock())
    g_r, dg_r = (sde_kernels.build_rspace_giwk_window(x, create_comm_mock(), niv_window=niv + niw)[0] for x in (g, dg))
    shapes, real = [], sp.fft.ifftn

    def column_pass(*args):
        raise AssertionError("the column pass runs on one rank")

    monkeypatch.setattr(BubbleGenerator, "_run_columns", staticmethod(column_pass))
    monkeypatch.setattr(sp.fft, "ifftn", lambda x, **kwargs: shapes.append(x.shape) or real(x, **kwargs))
    BubbleGenerator.create_generalized_chi0_q_fft_window(dist, g_r, niv, q_grid, beta, (0, niw + 1), [dg_r])
    assert shapes == [(*nk, nb, nb, nb, nb, 2 * niv)] * 2 * (niw + 1)
