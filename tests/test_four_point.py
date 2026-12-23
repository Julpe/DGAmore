# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems

import ctypes
import itertools
import platform
import sys
import tracemalloc
from copy import deepcopy
from unittest.mock import MagicMock

import numpy as np
import pytest
import scipy as sp

import dgamore.config as config
import dgamore.four_point as four_point
import dgamore.memory_estimator as memory_estimator
import dgamore.n_point_base as npb
from dgamore import brillouin_zone as bz
from dgamore import sde_kernels
from dgamore.four_point import FourPoint, _is_complex_symmetric
from dgamore.interaction import LocalInteraction, Interaction
from dgamore.local_four_point import LocalFourPoint
from dgamore.n_point_base import SpinChannel, FrequencyNotation, IAmNonLocal, deferred_collection
from tests.conftest import ten_times_the_floor


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.fixture
def small_fourpoint(rng):
    nq = (4, 4, 1)
    o = 2
    niw = 3
    niv = 3
    shape = (*nq, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    fp = FourPoint(
        mat=mat,
        channel=SpinChannel.DENS,
        nq=nq,
        num_wn_dimensions=1,
        num_vn_dimensions=2,
        full_niw_range=True,
        full_niv_range=True,
        has_compressed_q_dimension=False,
        frequency_notation=FrequencyNotation.PH,
    )
    return fp


@pytest.fixture
def small_fourpoint_compressed(rng):
    nq = (4, 4, 1)
    qtot = int(np.prod(nq))
    o = 2
    niw = 3
    niv = 3
    shape = (qtot, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    fp = FourPoint(
        mat=mat,
        channel=SpinChannel.MAGN,
        nq=nq,
        num_wn_dimensions=1,
        num_vn_dimensions=2,
        full_niw_range=True,
        full_niv_range=True,
        has_compressed_q_dimension=True,
        frequency_notation=FrequencyNotation.PH,
    )
    return fp


def test_basic_init_and_properties(small_fourpoint):
    """A FourPoint exposes its momentum grid, dimension counts and band count."""
    fp = small_fourpoint
    assert isinstance(fp, IAmNonLocal)
    assert fp.nq == (4, 4, 1)
    assert fp.nq_tot == 16
    assert fp.num_wn_dimensions == 1
    assert fp.num_vn_dimensions == 2
    assert fp.n_bands == 2


def test_add_scalar_and_numpy(small_fourpoint):
    """Adding a scalar or a numpy array adds elementwise to the FourPoint matrix."""
    fp = small_fourpoint
    val = 2.5
    res = fp + val
    assert isinstance(res, FourPoint)
    assert np.allclose(res.mat, fp.mat + val)

    arr = np.ones_like(fp.mat)
    res2 = fp + arr
    assert np.allclose(res2.mat, fp.mat + arr)


def test_sub_operator(small_fourpoint):
    """Subtraction works in both fp - scalar and scalar - fp orders."""
    fp = small_fourpoint
    res = fp - 1.0
    assert np.allclose(res.mat, fp.mat - 1.0)

    res2 = 1.0 - fp
    assert np.allclose(res2.mat, 1.0 - fp.mat)


def test_sub_fourpoint_equals_add_of_negated(rng):
    """a - b (direct subtract via _add, no negated copy) bit-equals the reference a + (-b) for two vertices."""
    nq = (4, 4, 1)
    o, niw, niv = 2, 3, 3
    shape = (*nq, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)

    def _fp():
        mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        return FourPoint(mat, SpinChannel.DENS, nq, 1, 2, True, True, False, FrequencyNotation.PH)

    a, b = _fp(), _fp()
    res_ref = deepcopy(a) + (-deepcopy(b))
    res_sub = a - b
    assert np.array_equal(res_sub.mat, res_ref.mat)


def test_mul_with_scalar_and_array(small_fourpoint):
    """Multiplying by a scalar or array scales the FourPoint matrix elementwise."""
    fp = small_fourpoint
    res = fp * 3.0
    assert np.allclose(res.mat, fp.mat * 3.0)

    arr = np.full_like(fp.mat, 2.0)
    res2 = 2.0 * fp
    assert np.allclose(res2.mat, fp.mat * 2.0)


def test_scale_in_place_multiplies_and_returns_self(small_fourpoint):
    """scale(factor) multiplies mat in place (copy=False default), returns self, and stays complex64."""
    fp = small_fourpoint
    before = fp.mat.copy()
    out = fp.scale(3.0)
    assert out is fp
    assert np.array_equal(fp.mat, (before * 3.0).astype(np.complex64))
    assert fp.mat.dtype == np.complex64


def test_scale_copy_true_leaves_original_untouched(small_fourpoint):
    """scale(factor, copy=True) returns a new scaled object and leaves self unchanged."""
    fp = small_fourpoint
    before = fp.mat.copy()
    out = fp.scale(-2.0, copy=True)
    assert out is not fp
    assert np.array_equal(out.mat, (before * -2.0).astype(np.complex64))
    assert np.array_equal(fp.mat, before)


def test_scale_rejects_non_scalar(small_fourpoint):
    """scale only accepts numbers (mirrors __mul__)."""
    with pytest.raises(ValueError):
        small_fourpoint.scale(np.ones(3))


def test_copy_returns_independent_deep_copy(small_fourpoint):
    """copy() returns a new, independent deep copy whose mutation does not affect the original."""
    fp = small_fourpoint
    c = fp.copy()
    assert c is not fp
    assert c.mat is not fp.mat
    assert np.array_equal(c.mat, fp.mat)
    before = fp.mat.copy()
    c.mat[...] = 0.0
    assert np.array_equal(fp.mat, before)


def _kernel_block(rng, channel, num_vn=1):
    """Builds a half-niw, compressed-q FourPoint matching the self-energy-kernel layout (num_vn 1 or 2)."""
    nq = (4, 4, 1)
    qtot, o, niw, niv = 16, 2, 3, 3
    shape = (qtot, o, o, o, o, niw + 1) + (2 * niv,) * num_vn
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return FourPoint(mat, channel, nq, 1, num_vn, False, True, True, FrequencyNotation.PH)


def test_add_inplace_equals_out_of_place_and_returns_self(rng):
    """add(other, copy=False) accumulates into self in place, returns self, bit-equal to self + other."""
    a, b = _kernel_block(rng, SpinChannel.NONE), _kernel_block(rng, SpinChannel.DENS)
    ref = deepcopy(a) + deepcopy(b)
    out = a.add(b, copy=False)
    assert out is a
    assert np.array_equal(a.mat, ref.mat)
    assert a.channel == ref.channel == SpinChannel.DENS


def test_sub_inplace_equals_out_of_place_and_returns_self(rng):
    """sub(other, copy=False) subtracts into self in place, returns self, bit-equal to self - other."""
    a, b = _kernel_block(rng, SpinChannel.DENS), _kernel_block(rng, SpinChannel.MAGN)
    ref = deepcopy(a) - deepcopy(b)
    out = a.sub(b, copy=False)
    assert out is a
    assert np.array_equal(a.mat, ref.mat)


def test_add_inplace_with_scaled_other_matches_reference(rng):
    """The kernel-accumulation idiom k.add(other.scale(3), copy=False) equals k + 3 * other."""
    a, b = _kernel_block(rng, SpinChannel.NONE), _kernel_block(rng, SpinChannel.MAGN)
    ref = deepcopy(a) + 3 * deepcopy(b)
    a.add(b.scale(3.0), copy=False)
    assert np.array_equal(a.mat, ref.mat)


def test_add_copy_true_is_nondestructive(rng):
    """add(other) (copy=True default) returns a new object and leaves self unchanged (unchanged behavior)."""
    a, b = _kernel_block(rng, SpinChannel.DENS), _kernel_block(rng, SpinChannel.DENS)
    before = a.mat.copy()
    out = a.add(b)
    assert out is not a
    assert np.array_equal(a.mat, before)


def test_add_inplace_rejects_non_fourpoint(rng):
    """copy=False is only defined for FourPoint and (Local)Interaction operands; a scalar operand raises."""
    a = _kernel_block(rng, SpinChannel.DENS)
    with pytest.raises(NotImplementedError):
        a.add(2.0, copy=False)


def test_add_inplace_rejects_vn_extension(rng):
    """copy=False refuses to diagonally extend self (num_vn=1 += num_vn=2), which would allocate a larger array."""
    a, b = _kernel_block(rng, SpinChannel.NONE, num_vn=1), _kernel_block(rng, SpinChannel.DENS, num_vn=2)
    with pytest.raises(ValueError):
        a.add(b, copy=False)


def _full_niw_block(rng, num_vn, local=False):
    """Builds a full-niw (Local)FourPoint whose random w < 0 half is not the conjugate of its w >= 0 half."""
    nq, qtot, o, niw, niv = (4, 4, 1), 16, 2, 3, 3
    shape = ((o,) * 4 if local else (qtot,) + (o,) * 4) + (2 * niw + 1,) + (2 * niv,) * num_vn
    mat = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    if local:
        return LocalFourPoint(mat, SpinChannel.MAGN, 1, num_vn, True, True, FrequencyNotation.PH)
    return FourPoint(mat, SpinChannel.MAGN, nq, 1, num_vn, True, True, True, FrequencyNotation.PH)


def test_add_inplace_leaves_a_full_niw_other_unchanged(rng):
    """copy=False reads a full-niw other through its w >= 0 half and leaves other's array untouched."""
    a, b = _kernel_block(rng, SpinChannel.DENS), _full_niw_block(rng, 1)
    b_mat = b.mat.copy()
    ref = deepcopy(a) + deepcopy(b)
    a.add(b, copy=False)
    assert np.array_equal(a.mat, ref.mat)
    assert np.array_equal(b.mat, b_mat) and b.full_niw_range


@pytest.mark.parametrize(
    "operation, num_vn_a, num_vn_b, local_b",
    [
        (lambda a, b: a + b, 2, 2, False),
        (lambda a, b: a - b, 1, 2, True),
        (lambda a, b: a + b, 1, 0, False),
        (lambda a, b: a * b, 1, 1, False),
        (lambda a, b: a @ b, 2, 2, False),
        (lambda a, b: a @ b, 2, 1, True),
    ],
    ids=["add", "sub_local", "add_vn_broadcast", "mul", "matmul_compound", "matmul_einsum_local"],
)
def test_operations_leave_full_niw_operands_unchanged(rng, operation, num_vn_a, num_vn_b, local_b):
    """Arithmetic reads full-niw operands through their w >= 0 halves: neither is changed or rebuilt."""
    a, b = _full_niw_block(rng, num_vn_a), _full_niw_block(rng, num_vn_b, local=local_b)
    a_mat, b_mat = a.mat.copy(), b.mat.copy()
    ref = operation(a.copy().to_half_niw_range(), b.copy().to_half_niw_range())
    result = operation(a, b)
    assert np.array_equal(a.mat, a_mat) and a.full_niw_range
    assert np.array_equal(b.mat, b_mat) and b.full_niw_range
    assert np.allclose(result.mat, ref.mat, rtol=1e-6, atol=0) and not result.full_niw_range


def _rice_mele_ladder_objects(nk=8, niw=3, niv=6, beta=5.0, mu=0.3):
    """Returns the summed bubble [q, o1, o2, o3, o4, w], the bubble [..., w, v] and the ladder susceptibility
    (chi0^-1 + U)^-1 [..., w, v, v'] of a two-orbital chain with real hoppings and no inversion (signed w range)."""
    k = 2 * np.pi * np.arange(nk) / nk
    ek = np.zeros((nk, 2, 2), dtype=complex)
    ek[:, 0, 0], ek[:, 1, 1] = 0.4, -0.4
    ek[:, 0, 1] = 1.0 + 0.6 * np.exp(-1j * k)
    ek[:, 1, 0] = np.conj(ek[:, 0, 1])
    n_big = niv + niw
    nu = (2 * np.arange(-n_big, n_big) + 1) * np.pi / beta
    g = np.linalg.inv((1j * nu[None, :, None, None] + mu) * np.eye(2) - ek[:, None])  # [k, v, o1, o2]
    w, v = np.arange(-niw, niw + 1), np.arange(-niv, niv)
    g_kq = np.stack([np.roll(g, iq, axis=0) for iq in range(nk)])[:, :, v[None, :] - w[:, None] + n_big]  # G(k-q, v-w)
    chi0 = -beta / nk * np.einsum("kvad,qkwvcb->qabcdwv", g[:, v + n_big], g_kq)
    u = np.random.default_rng(3).standard_normal((2,) * 4)
    u = (u + u.transpose(1, 0, 3, 2)) / 2
    u = (u + u.transpose(2, 3, 0, 1)) / 2  # real, u_1234 = u_2143 = u_3412
    shape = (nk, 2 * niw + 1, 4 * 2 * niv, 4 * 2 * niv)
    x0 = (chi0[..., None] * np.eye(2 * niv)).transpose(0, 5, 1, 2, 6, 4, 3, 7).reshape(shape)
    u_c = np.broadcast_to(u.transpose(0, 1, 3, 2)[:, :, None, :, :, None], (2, 2, 2 * niv) * 2).reshape(shape[2:])
    chi = np.linalg.inv(np.linalg.inv(x0) + u_c / beta**2)
    chi = chi.reshape(nk, 2 * niw + 1, 2, 2, 2 * niv, 2, 2, 2 * niv).transpose(0, 2, 3, 6, 5, 1, 4, 7)
    return chi0.sum(axis=-1), chi0, chi


@pytest.mark.parametrize("num_vn", [0, 1, 2])
def test_to_full_niw_range_by_conjugation_is_exact_per_momentum_without_inversion(num_vn):
    """Conjugation at the same q rebuilds w < 0 of a two-sided object without inversion; time reversal at the same q
    does not."""
    full = _rice_mele_ladder_objects()[num_vn].astype(np.complex64)
    niw = full.shape[5] // 2
    half = FourPoint(full[:, :, :, :, :, niw:].copy(), SpinChannel.DENS, (8, 1, 1), 1, num_vn, False, True, True)
    atol = 1e-5 * np.abs(full).max()
    rebuilt = half.copy().to_full_niw_range_by_conjugation()
    assert rebuilt.full_niw_range and np.allclose(rebuilt.mat, full, rtol=0, atol=atol)
    assert not np.allclose(half.to_full_niw_range().mat, full, rtol=0, atol=atol)


@pytest.mark.parametrize(
    "shape, num_vn, full_niv_range, notation",
    [
        ((16, 2, 2, 2, 2, 4, 6, 6), 2, True, FrequencyNotation.PP),
        ((16, 2, 2, 2, 2, 4, 6), 1, False, FrequencyNotation.PH),
        ((16, 2, 2, 2, 2, 4, 6, 8), 2, True, FrequencyNotation.PH),
    ],
    ids=["pp_notation", "half_niv_range", "unequal_fermionic_axes"],
)
def test_to_full_niw_range_by_conjugation_rejects_objects_without_a_partner(
    rng, shape, num_vn, full_niv_range, notation
):
    """pp notation, a half fermionic range and fermionic axes of different lengths cannot be completed and raise."""
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    obj = FourPoint(mat, SpinChannel.DENS, (4, 4, 1), 1, num_vn, False, full_niv_range, True, notation)
    with pytest.raises(ValueError):
        obj.to_full_niw_range_by_conjugation()


def _channel_interactions(rng, o=2, qtot=16, nq=(4, 4, 1)):
    """Builds a random LocalInteraction [o, o, o, o] and Interaction [q, o, o, o, o] pair (compressed q)."""
    u_mat = rng.standard_normal((o,) * 4)
    v_mat = rng.standard_normal((qtot,) + (o,) * 4)
    return LocalInteraction(u_mat, SpinChannel.DENS), Interaction(v_mat, SpinChannel.DENS, nq, True)


def test_sub_inplace_with_local_interaction_matches_copy(rng):
    """sub(u_loc, copy=False) broadcast-subtracts the local interaction in place, bit-equal to the copy branch."""
    a, ref = _kernel_block(rng, SpinChannel.DENS, num_vn=2), None
    u_loc, _ = _channel_interactions(rng)
    ref = deepcopy(a).sub(u_loc)
    out = a.sub(u_loc, copy=False)
    assert out is a
    assert np.array_equal(a.mat, ref.mat)


def test_add_inplace_with_nonlocal_interaction_matches_copy(rng):
    """add(v_nonloc, copy=False) broadcast-adds the q-dependent interaction in place, bit-equal to the copy branch."""
    a = _kernel_block(rng, SpinChannel.DENS, num_vn=2)
    _, v_nonloc = _channel_interactions(rng)
    ref = deepcopy(a).add(v_nonloc)
    out = a.add(v_nonloc, copy=False)
    assert out is a
    assert np.array_equal(a.mat, ref.mat)


@pytest.mark.parametrize("nonlocal_u", [False, True])
@pytest.mark.parametrize("operation", ["add", "sub", "matmul"])
@pytest.mark.parametrize("copy", [True, False])
def test_channel_less_vertex_takes_the_interaction_channel(rng, nonlocal_u, operation, copy):
    """A channel-less FourPoint plus, minus or times a density (Local)Interaction is density, like two vertices."""
    a = _kernel_block(rng, SpinChannel.NONE, num_vn=2)
    u = _channel_interactions(rng)[nonlocal_u]
    assert getattr(a, operation)(u, copy=copy).channel == SpinChannel.DENS


def _broadcast_operand(rng, num_vn, local, o=2, n=4):
    """Builds a half-niw (Local)FourPoint [(q,) o, o, o, o, n, (n,) * num_vn] with equal bosonic and fermionic sizes."""
    shape = (o, o, o, o) + (n,) * (1 + num_vn)
    if local:
        return LocalFourPoint(rng.standard_normal(shape), SpinChannel.DENS, 1, num_vn, False, True)
    return FourPoint(rng.standard_normal((4,) + shape), SpinChannel.DENS, (2, 2, 1), 1, num_vn, False, True, True)


@pytest.mark.parametrize("self_vn, other_vn", [(1, 0), (2, 0), (0, 1), (0, 2)])
@pytest.mark.parametrize("local_self, local_other", [(False, True), (False, False), (True, False)])
@pytest.mark.parametrize("subtract", [False, True])
def test_add_broadcasts_an_operand_without_fermionic_axes(rng, self_vn, other_vn, local_self, local_other, subtract):
    """An operand without fermionic axes is added at every fermionic frequency of the other, in either order."""
    a, b = _broadcast_operand(rng, self_vn, local_self), _broadcast_operand(rng, other_vn, local_other)
    vn = max(self_vn, other_vn)
    a_pad, b_pad = (
        (x.mat if isinstance(x, FourPoint) else x.mat[None])[(...,) + (None,) * (vn - x.num_vn_dimensions)]
        for x in (a, b)
    )
    result = a - b if subtract else a + b
    assert isinstance(result, FourPoint) and result.num_vn_dimensions == vn
    assert np.allclose(result.mat, a_pad - b_pad if subtract else a_pad + b_pad, atol=1e-12)


def test_add_inplace_rejects_an_operand_without_fermionic_axes(rng):
    """copy=False cannot broadcast a fermionic axis in place and raises, as for LocalFourPoint."""
    a, b = _kernel_block(rng, SpinChannel.DENS, num_vn=1), _local_block(rng, num_vn=0)
    with pytest.raises(ValueError, match="fermionic axis has to be broadcast"):
        a.add(b, copy=False)


def _local_block(rng, num_vn=2, o=2, niw=3, niv=3):
    """Builds a half-niw LocalFourPoint [o, o, o, o, niw + 1, (2*niv,) * num_vn] with random complex entries."""
    from dgamore.local_four_point import LocalFourPoint

    shape = (o, o, o, o, niw + 1) + (2 * niv,) * num_vn
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return LocalFourPoint(mat, SpinChannel.NONE, 1, num_vn, False, True, FrequencyNotation.PH)


def test_add_inplace_with_local_fourpoint_matches_copy(rng):
    """add(local_other, copy=False) accumulates a momentum-independent operand in place, bit-equal to the copy."""
    a, b = _kernel_block(rng, SpinChannel.DENS, num_vn=2), _local_block(rng, num_vn=2)
    b_before = b.mat.copy()
    ref = deepcopy(a).add(deepcopy(b))
    out = a.add(b, copy=False)
    assert out is a
    assert np.array_equal(a.mat, ref.mat)
    assert np.array_equal(b.mat, b_before)


def test_sub_inplace_with_local_fourpoint_rejects_vn_extension(rng):
    """copy=False with a 2-vn local operand refuses to diagonally extend a 1-vn self."""
    a, b = _kernel_block(rng, SpinChannel.DENS, num_vn=1), _local_block(rng, num_vn=2)
    with pytest.raises(ValueError):
        a.sub(b, copy=False)


def test_add_on_vn_diagonal_matches_extend_and_add(rng):
    """add_on_vn_diagonal(other, factor) equals extending the 1-vn other to the diagonal and adding, no block."""
    a = _kernel_block(rng, SpinChannel.DENS, num_vn=2)
    b = _kernel_block(rng, SpinChannel.NONE, num_vn=1)
    ref = deepcopy(a).add(deepcopy(b).scale(2.5).extend_vn_to_diagonal())
    out = a.add_on_vn_diagonal(b, factor=2.5)
    assert out is a
    assert np.allclose(a.mat, ref.mat, atol=1e-6)
    assert b.num_vn_dimensions == 1


def test_add_on_vn_diagonal_with_local_other_broadcasts_over_q(rng):
    """A momentum-independent 1-vn LocalFourPoint other is broadcast over the momentum axis of self."""
    from dgamore.local_four_point import LocalFourPoint

    a = _kernel_block(rng, SpinChannel.DENS, num_vn=2)
    o, niw, niv = 2, 3, 3
    b_shape = (o, o, o, o, niw + 1, 2 * niv)
    b_mat = rng.standard_normal(b_shape) + 1j * rng.standard_normal(b_shape)
    b = LocalFourPoint(b_mat, SpinChannel.NONE, 1, 1, False, True, FrequencyNotation.PH)
    ref = deepcopy(a).add(deepcopy(b).extend_vn_to_diagonal())
    out = a.add_on_vn_diagonal(b)
    assert out is a
    assert np.allclose(a.mat, ref.mat, atol=1e-6)


def test_add_on_vn_diagonal_rejects_mismatched_operands(rng):
    """Mismatched vn counts, niw ranges or fermionic box sizes raise instead of silently mis-adding."""
    a2, b1 = _kernel_block(rng, SpinChannel.DENS, num_vn=2), _kernel_block(rng, SpinChannel.NONE, num_vn=1)
    with pytest.raises(ValueError):
        b1.add_on_vn_diagonal(b1)
    with pytest.raises(ValueError):
        a2.add_on_vn_diagonal(a2)
    with pytest.raises(ValueError):
        a2.add_on_vn_diagonal(deepcopy(b1).to_full_niw_range())


def test_add_with_localinteraction_and_interaction(rng):
    """A FourPoint adds a LocalInteraction and a momentum-dependent Interaction, preserving its shape."""
    nq = (4, 4, 1)
    qtot = 4
    o = 2
    niw = 2
    niv = 2
    shape_fp = (qtot, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    fp = FourPoint(
        rng.standard_normal(shape_fp) + 1j * rng.standard_normal(shape_fp),
        nq=nq,
        num_wn_dimensions=1,
        num_vn_dimensions=2,
        has_compressed_q_dimension=True,
    )

    u_loc = rng.standard_normal((o, o, o, o)) + 1j * rng.standard_normal((o, o, o, o))
    u_loc = LocalInteraction(u_loc)
    res1 = fp + u_loc
    assert res1.current_shape == fp.current_shape

    u_q = rng.standard_normal((qtot, o, o, o, o)) + 1j * rng.standard_normal((qtot, o, o, o, o))
    u_q = Interaction(u_q, nq=nq, has_compressed_q_dimension=True)
    res2 = fp + u_q
    assert res2.current_shape == fp.current_shape


def test_add_two_fourpoints_same_shape_and_ranges(rng):
    """Adding two FourPoints of equal shape and range adds their matrices."""
    nq = (2, 2, 1)
    qtot = 4
    o = 2
    niw = 2
    niv = 2
    shape = (qtot, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    mat1 = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    mat2 = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    fp1 = FourPoint(mat1, nq=nq, num_vn_dimensions=2, has_compressed_q_dimension=True, full_niw_range=False)
    fp2 = FourPoint(mat2, nq=nq, num_vn_dimensions=2, has_compressed_q_dimension=True, full_niw_range=False)

    res = fp1 + fp2
    assert np.allclose(res.mat, mat1 + mat2, atol=1e-6)
    assert isinstance(res, FourPoint)
    assert res.current_shape == fp1.current_shape


def test_add_two_fourpoints_different_full_half_ranges(rng):
    """Adding a full-niw and a half-niw FourPoint yields a half-niw result."""
    nq = (2, 2, 1)
    qtot = 4
    o = 2
    niw = 2
    niv = 2
    shape_full = (qtot, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    mat1 = rng.standard_normal(shape_full) + 1j * rng.standard_normal(shape_full)
    mat2 = rng.standard_normal(shape_full) + 1j * rng.standard_normal(shape_full)
    fp1 = FourPoint(mat1, nq=nq, num_vn_dimensions=2, full_niw_range=True, has_compressed_q_dimension=True)
    fp2 = FourPoint(
        mat2[:, :, :, :, :, niw:, :, :],
        nq=nq,
        num_vn_dimensions=2,
        full_niw_range=False,
        has_compressed_q_dimension=True,
    )

    res = fp1 + fp2
    assert res.full_niw_range is False
    assert res.current_shape[5] == niw + 1


def test_add_two_fourpoints_mismatched_vn_dims_promotes_correctly(rng):
    """Adding FourPoints with 1 and 2 fermionic-frequency dimensions promotes to 2."""
    nq = (1, 1, 1)
    o = 2
    niw = 2
    niv = 2
    shape1 = (1, o, o, o, o, 2 * niw + 1, 2 * niv)
    shape2 = (1, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    mat1 = rng.standard_normal(shape1) + 1j * rng.standard_normal(shape1)
    mat2 = rng.standard_normal(shape2) + 1j * rng.standard_normal(shape2)
    fp1 = FourPoint(mat1, nq=nq, num_vn_dimensions=1, has_compressed_q_dimension=True)
    fp2 = FourPoint(mat2, nq=nq, num_vn_dimensions=2, has_compressed_q_dimension=True)

    res = fp1 + fp2
    assert res.num_vn_dimensions == 2
    assert res.current_shape[0] == 1


def test_add_two_fourpoints_different_q_compression(rng):
    """Adding a compressed and a decompressed FourPoint compresses and adds correctly."""
    nq = (2, 2, 1)
    o = 2
    niw = 2
    niv = 2
    shape_compr = (np.prod(nq), o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    shape_decomp = (*nq, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)

    mat1 = rng.standard_normal(shape_compr) + 1j * rng.standard_normal(shape_compr)
    mat2 = rng.standard_normal(shape_decomp) + 1j * rng.standard_normal(shape_decomp)

    fp1 = FourPoint(mat1, nq=nq, num_vn_dimensions=2, has_compressed_q_dimension=True, full_niw_range=False)
    fp2 = FourPoint(mat2, nq=nq, num_vn_dimensions=2, has_compressed_q_dimension=False, full_niw_range=False)

    res = fp1 + fp2
    assert res.has_compressed_q_dimension
    assert res.current_shape[0] == np.prod(nq)
    assert np.allclose(res.mat, fp1.mat + fp2.compress_q_dimension().mat, atol=1e-6)


def test_sum_over_vn_reduces_dims(small_fourpoint):
    """sum_over_vn reduces a fermionic-frequency dimension with the 1/beta factor."""
    fp = small_fourpoint.to_half_niw_range()
    beta = 10.0
    out = fp.sum_over_vn(beta=beta, axis=(-1,))
    assert isinstance(out, FourPoint)
    assert out.num_vn_dimensions == 1

    sl = fp.mat[0, 0, 0, 0, 0, 0, :, :, :]
    expect = (1 / beta) * np.sum(sl, axis=-1)
    got = out.mat[0, 0, 0, 0, 0, 0, :, :]
    assert np.allclose(got, expect, atol=1e-6)


def test_sum_over_vn_raises_on_too_many_axes(small_fourpoint):
    """sum_over_vn raises when asked to sum over more axes than exist."""
    with pytest.raises(ValueError):
        _ = small_fourpoint.sum_over_vn(beta=1.0, axis=(-1, -2, -3))


def test_sum_over_orbitals_valid_and_invalid(small_fourpoint):
    """sum_over_orbitals contracts a valid orbital string and rejects malformed ones."""
    fp = small_fourpoint.to_half_niw_range()
    out = fp.sum_over_orbitals("abcd->ad")
    assert out._num_orbital_dimensions == 2

    with pytest.raises(ValueError):
        _ = small_fourpoint.sum_over_orbitals("abc->a")
    with pytest.raises(ValueError):
        _ = small_fourpoint.sum_over_orbitals("abcd->abcde")


def test_permute_orbitals_noop_and_swap(small_fourpoint):
    """permute_orbitals short-circuits the identity and applies an orbital swap."""
    fp = small_fourpoint
    out = fp.permute_orbitals("abcd->abcd")
    assert out is fp
    assert np.allclose(out.mat, fp.mat)

    out2 = fp.permute_orbitals("abcd->badc")
    idx_src = (0, 0, 0, 1, 0, 1, 0, slice(None), slice(None), slice(None))
    idx_dst = (0, 0, 0, 0, 1, 0, 1, slice(None), slice(None), slice(None))
    assert np.allclose(out2.mat[idx_dst], fp.mat[idx_src])


def test_permute_orbitals_invalid_strings_raise(small_fourpoint):
    """permute_orbitals rejects malformed permutation strings."""
    with pytest.raises(ValueError):
        _ = small_fourpoint.permute_orbitals("abc->abc")
    with pytest.raises(ValueError):
        _ = small_fourpoint.permute_orbitals("abcd->abc")


def test_to_compound_indices_and_back_with_two_vn_dims(small_fourpoint_compressed):
    """to_compound_indices / to_full_indices round-trip a two-vn FourPoint."""
    fp = small_fourpoint_compressed
    fp_half = fp.to_half_niw_range()
    fp_ci = fp_half.to_compound_indices()
    assert fp_ci.has_compressed_q_dimension
    assert len(fp_ci.current_shape) == 4
    back = fp_ci.to_full_indices(fp.original_shape)
    assert back.has_compressed_q_dimension is True
    assert back.current_shape == fp.original_shape


def test_to_compound_indices_vn2_vs_vn1_vs_vn0(rng):
    """to_compound_indices handles 0, 1 and 2 fermionic-frequency dimensions."""
    nq = (1, 1, 1)
    qtot = 1
    o = 2
    niw = 2
    niv = 2

    shape2 = (qtot, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    mat2 = rng.standard_normal(shape2) + 1j * rng.standard_normal(shape2)
    fp2 = FourPoint(mat2, nq=nq, num_vn_dimensions=2, has_compressed_q_dimension=True)
    fp2_ci = fp2.to_compound_indices()
    assert len(fp2_ci.current_shape) == 4
    assert fp2_ci.current_shape[2] == fp2_ci.current_shape[3]

    shape1 = (qtot, o, o, o, o, 2 * niw + 1, 2 * niv)
    mat1 = rng.standard_normal(shape1) + 1j * rng.standard_normal(shape1)
    fp1 = FourPoint(mat1, nq=nq, num_vn_dimensions=1, has_compressed_q_dimension=True)
    fp1_ci = fp1.to_compound_indices()
    assert len(fp1_ci.current_shape) == 4
    assert fp1_ci.num_vn_dimensions == 2

    shape0 = (qtot, o, o, o, o, 2 * niw + 1)
    mat0 = rng.standard_normal(shape0) + 1j * rng.standard_normal(shape0)
    fp0 = FourPoint(mat0, nq=nq, num_vn_dimensions=0, has_compressed_q_dimension=True)
    fp0_ci = fp0.to_compound_indices()
    assert len(fp0_ci.current_shape) == 4
    assert fp0_ci.num_vn_dimensions == 0


def test_to_compound_indices_decompressed_vs_compressed(rng):
    """to_compound_indices compresses the q dimension of a decompressed FourPoint."""
    nq = (2, 2, 1)
    o = 2
    niw = 2
    niv = 2
    shape_decomp = (*nq, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    mat = rng.standard_normal(shape_decomp) + 1j * rng.standard_normal(shape_decomp)

    fp = FourPoint(mat, nq=nq, num_vn_dimensions=2, has_compressed_q_dimension=False)
    fp_ci = fp.to_half_niw_range().to_compound_indices()
    assert fp_ci.has_compressed_q_dimension
    assert fp_ci.current_shape[2] == fp_ci.current_shape[3]


def test_to_compound_indices_no_wn_dim_raises_if_vn_not_2(rng):
    """to_compound_indices with no bosonic dimension requires exactly two fermionic ones."""
    nq = (1, 1, 1)
    o = 2
    niv = 2
    mat = rng.standard_normal((1, o, o, o, o, 2 * niv)) + 1j * rng.standard_normal((1, o, o, o, o, 2 * niv))
    fp = FourPoint(
        mat=mat,
        channel=SpinChannel.DENS,
        nq=nq,
        num_wn_dimensions=0,
        num_vn_dimensions=1,
        full_niw_range=True,
        full_niv_range=True,
        has_compressed_q_dimension=True,
        frequency_notation=FrequencyNotation.PH,
    )
    with pytest.raises(ValueError):
        _ = fp.to_compound_indices()


def test_to_full_indices_round_trip_with_explicit_shape(rng):
    """to_full_indices restores the original shape from an explicit shape argument."""
    nq = (2, 2, 1)
    qtot = 4
    o = 2
    niw = 2
    niv = 2
    shape = (qtot, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    fp = FourPoint(mat, nq=nq, num_vn_dimensions=2, has_compressed_q_dimension=True)
    fp_ci = fp.to_half_niw_range().to_compound_indices()
    shape = fp_ci.original_shape
    fp_full = fp_ci.to_full_indices(shape)
    assert fp_full.current_shape == shape


def test_to_full_indices_with_incorrect_shape_argument(rng):
    """to_full_indices raises for an incorrect explicit shape argument."""
    nq = (2, 2, 1)
    qtot = 4
    o = 2
    niw = 2
    niv = 2
    shape = (qtot, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    fp = FourPoint(mat, nq=nq, num_vn_dimensions=2, has_compressed_q_dimension=True)
    fp_ci = fp.to_half_niw_range().to_compound_indices()
    wrong_shape = shape[:-1]
    with pytest.raises(ValueError):
        fp_ci.to_full_indices(wrong_shape)


def test_to_full_indices_invalid_shape_raises(small_fourpoint_compressed):
    """to_full_indices raises when the q-compression flag is inconsistent."""
    fp = small_fourpoint_compressed.to_compound_indices()
    fp._has_compressed_q_dimension = False
    with pytest.raises(ValueError):
        _ = fp.to_full_indices()


def test_to_full_indices_requires_one_wn_dim(small_fourpoint_compressed):
    """to_full_indices requires exactly one bosonic-frequency dimension."""
    fp = small_fourpoint_compressed.to_half_niw_range().to_compound_indices()
    fp._num_wn_dimensions = 0
    with pytest.raises(ValueError):
        _ = fp.to_full_indices()


def test_to_full_indices_sets_real_compression_flag_no_vn():
    """to_full_indices sets the real q-compression flag when num_vn_dimensions == 0."""
    nb, niw = 1, 1
    mat = np.ones((2, 2, 1, nb, nb, nb, nb, 2 * niw + 1))
    fp = FourPoint(mat, SpinChannel.DENS, (2, 2, 1), num_wn_dimensions=1, num_vn_dimensions=0)
    fp.to_compound_indices().to_full_indices()
    assert fp.has_compressed_q_dimension is True
    assert not hasattr(fp, "_has_compressed_momentum_dimension")  # typo attribute must not exist


def test_matmul_with_localinteraction_left_and_right(rng):
    """A FourPoint matrix-multiplies a LocalInteraction from the left and the right."""
    nq = (2, 2, 1)
    qtot = 4
    o = 2
    niw = 2
    niv = 2
    shape_fp = (qtot, o, o, o, o, 2 * niw + 1, 2 * niv)
    fp_mat = rng.standard_normal(shape_fp) + 1j * rng.standard_normal(shape_fp)
    fp = FourPoint(
        fp_mat,
        channel=SpinChannel.DENS,
        nq=nq,
        num_wn_dimensions=1,
        num_vn_dimensions=1,
        has_compressed_q_dimension=True,
    )

    u = rng.standard_normal((o, o, o, o)) + 1j * rng.standard_normal((o, o, o, o))
    u_loc = LocalInteraction(u)

    out1 = fp @ u_loc
    assert isinstance(out1, FourPoint)
    assert out1.current_shape[:1] == (qtot,)
    out2 = u_loc @ fp
    assert isinstance(out2, FourPoint)
    assert out2.current_shape[:1] == (qtot,)


def test_matmul_fourpoint_vs_fourpoint_mixed_vn_dims(rng):
    """Matrix-multiplying FourPoints with mixed fermionic dimensions yields a two-vn result."""
    nq = (2, 2, 1)
    qtot = 4
    o = 2
    niw = 2
    niv = 2
    shape_left = (qtot, o, o, o, o, 2 * niw + 1, 2 * niv)
    shape_right = (qtot, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    lhs = FourPoint(
        rng.standard_normal(shape_left) + 1j * rng.standard_normal(shape_left),
        nq=nq,
        num_wn_dimensions=1,
        num_vn_dimensions=1,
        has_compressed_q_dimension=True,
    )
    rhs = FourPoint(
        rng.standard_normal(shape_right) + 1j * rng.standard_normal(shape_right),
        nq=nq,
        num_wn_dimensions=1,
        num_vn_dimensions=2,
        has_compressed_q_dimension=True,
    )
    out = lhs @ rhs
    assert out.num_vn_dimensions == 2
    assert out.current_shape[0] == qtot
    assert len(out.current_shape) == 1 + 4 + 1 + 2


@pytest.mark.parametrize("left_hand_side", [True, False])
@pytest.mark.parametrize("right_vn", [1, 0, None])
def test_matmul_in_place_writes_the_bits_of_the_copying_product_into_self(rng, right_vn, left_hand_side):
    """copy=False writes exactly the copying product into this object's array and returns the object."""
    c = lambda *s: (rng.standard_normal(s) + 1j * rng.standard_normal(s)).astype(np.complex64)
    meta = (SpinChannel.DENS, (3, 1, 1), 1)
    target = FourPoint(c(3, 2, 2, 2, 2, 4, 6), *meta, 1, False, True, True)
    if right_vn is None:
        other = Interaction(c(3, 2, 2, 2, 2), SpinChannel.DENS, (3, 1, 1), True)
    else:
        other = FourPoint(c(3, 2, 2, 2, 2, 4, *[6] * right_vn), *meta, right_vn, False, True, True)
    expected = deepcopy(target).matmul(other, left_hand_side).mat
    buffer = target.mat

    out = target.matmul(other, left_hand_side, copy=False)

    assert out is target and np.shares_memory(out.mat, buffer)
    assert np.array_equal(out.mat, expected)


def test_matmul_in_place_refuses_a_product_of_another_shape(rng):
    """copy=False raises for a product with more fermionic axes than the object and for the compound branch."""
    c = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
    meta = (SpinChannel.DENS, (2, 1, 1), 1)
    no_fermion = FourPoint(c(2, 2, 2, 2, 2, 3), *meta, 0, False, True, True)
    one_fermion = FourPoint(c(2, 2, 2, 2, 2, 3, 4), *meta, 1, False, True, True)
    two_fermion = FourPoint(c(2, 2, 2, 2, 2, 3, 4, 4), *meta, 2, False, True, True)

    with pytest.raises(ValueError, match="in-place product"):
        no_fermion.matmul(one_fermion, copy=False)
    with pytest.raises(ValueError, match="in-place product"):
        two_fermion.matmul(deepcopy(two_fermion), copy=False)


def test_repeat_over_vn_keeps_the_momentum_layout_and_holds_every_momentum(rng):
    """A FourPoint repeated over a fermionic axis keeps its class, channel and compressed momentum axis."""
    shape = (3, 2, 2, 2, 2, 4)
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    fp = FourPoint(mat, SpinChannel.MAGN, (3, 1, 1), 1, 0, False, True, True)

    out = fp.repeat_over_vn(5, 1)

    assert isinstance(out, FourPoint) and out.channel == SpinChannel.MAGN
    assert out.nq == (3, 1, 1) and out.has_compressed_q_dimension and out.current_shape == shape + (10,)
    assert np.array_equal(out.mat, np.repeat(fp.mat[..., None], 10, axis=-1))


def test_identity_shapes_and_like(rng):
    """identity and identity_like build a FourPoint matching the requested or target metadata."""
    n_bands = 2
    niw = 2
    niv = 2
    nq = (4, 4, 1)
    qtot = 4
    I = FourPoint.identity(n_bands=n_bands, niw=niw, niv=niv, nq_tot=qtot, nq=nq, num_vn_dimensions=2)
    assert isinstance(I, FourPoint)
    assert I.current_shape[1 + 4] == niw + 1

    shape = (qtot, n_bands, n_bands, n_bands, n_bands, 2 * niw + 1, 2 * niv, 2 * niv)
    target = FourPoint(
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        nq=nq,
        num_vn_dimensions=2,
        has_compressed_q_dimension=True,
    )
    I2 = FourPoint.identity_like(target)
    assert I2.n_bands == target.n_bands
    assert I2.nq_tot == target.nq_tot
    assert I2.num_vn_dimensions == target.num_vn_dimensions


@pytest.mark.parametrize("niw", [2, 3])
def test_identity_like_matches_a_half_range_target(niw):
    """identity_like of a half bosonic range FourPoint has its shape, for an even and an odd niw."""
    target = FourPoint.identity(n_bands=2, niw=niw, niv=2, nq_tot=2, nq=(2, 1, 1), num_vn_dimensions=2)
    assert not target.full_niw_range and target.niw == niw
    assert FourPoint.identity_like(target).current_shape == target.current_shape


def test_four_point_identity_is_valid_and_complex64():
    """FourPoint.identity is built directly in the complex64 storage dtype."""
    ident = FourPoint.identity(1, 1, 2, nq_tot=1, nq=(1, 1, 1), num_vn_dimensions=2)
    assert ident.mat.dtype == np.complex64


def test_flip_axes_helpers_from_base_do_not_break(small_fourpoint_compressed):
    """The base shift_k_by_pi and flip_momentum_axis helpers preserve the shape."""
    fp = small_fourpoint_compressed
    out = fp.shift_k_by_pi()
    assert out.current_shape == fp.current_shape
    out2 = fp.flip_momentum_axis()
    assert out2.current_shape == fp.current_shape


def test_invert_num_vn1_per_q_matches_batched_reference(rng):
    """The per-q num_vn==1 invert matches a single batched np.linalg.inv reference."""
    nq = (3, 2, 1)
    qtot = int(np.prod(nq))
    o, niw, niv = 2, 2, 2
    shape = (qtot, o, o, o, o, 2 * niw + 1, 2 * niv)
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    fp = FourPoint(
        mat,
        nq=nq,
        num_wn_dimensions=1,
        num_vn_dimensions=1,
        has_compressed_q_dimension=True,
        full_niw_range=True,
    )

    result = deepcopy(fp).invert(copy=True)

    # Reference: replicate the production compound transform but with a single batched np.linalg.inv.
    ref = deepcopy(fp).to_half_niw_range()
    w_dim = ref.original_shape[5]
    ref.compress_q_dimension()
    comp = ref.mat.transpose(0, 5, 6, 1, 2, 4, 3).reshape((ref.current_shape[0], w_dim, 2 * ref.niv, o**2, o**2))
    comp = np.linalg.inv(comp)
    ref_mat = comp.reshape((ref.current_shape[0], w_dim, 2 * ref.niv, o, o, o, o)).transpose(0, 3, 4, 6, 5, 1, 2)

    assert result.num_vn_dimensions == 1
    assert not result.full_niw_range
    assert result.mat.dtype == np.complex64
    assert np.allclose(result.mat, ref_mat)


def test_invert_num_vn2_per_q_matches_batched_compound_reference(rng):
    """The num_vn==2 invert matches a batched np.linalg.inv on the compound layout for both notations, round-trips."""
    nq = (3, 2, 1)
    qtot, o, niw, niv = 6, 2, 2, 2
    size = o * o * 2 * niv
    for notation in (FrequencyNotation.PH, FrequencyNotation.PP):
        shape = (qtot, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
        mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        fp = FourPoint(mat, SpinChannel.DENS, nq, 1, 2, True, True, True, notation)

        ref = fp.copy().to_half_niw_range()
        ref_mat = ref.mat if notation == FrequencyNotation.PH else np.einsum("qabcdwvp->qacbdwvp", ref.mat)
        comp = np.linalg.inv(ref_mat.transpose(0, 5, 1, 2, 6, 4, 3, 7).reshape(qtot, niw + 1, size, size))
        ref_mat = comp.reshape(qtot, niw + 1, o, o, 2 * niv, o, o, 2 * niv).transpose(0, 2, 3, 6, 5, 1, 4, 7)
        if notation == FrequencyNotation.PP:
            ref_mat = np.einsum("qacbdwvp->qabcdwvp", ref_mat)

        result = fp.copy().invert(copy=True)
        assert not result.full_niw_range and result.mat.dtype == np.complex64
        assert np.allclose(result.mat, ref_mat, atol=1e-3)

        roundtrip = result.invert(copy=True)
        assert np.allclose(roundtrip.mat, fp.copy().to_half_niw_range().mat, atol=1e-3)


def test_invert_and_sum_methods_agree_on_decompressed_fp(small_fourpoint):
    """Both invert_and_sum_over_last_vn variants agree on a decompressed FourPoint."""
    fp = deepcopy(small_fourpoint)
    beta = 7.0

    out1 = fp.invert_and_sum_over_last_vn(beta)
    fp2 = deepcopy(small_fourpoint)
    out2 = fp2.invert_and_sum_over_last_vn_v2(beta)

    assert out1._num_vn_dimensions == 1
    assert out2._num_vn_dimensions == 1
    assert out1.current_shape == out2.current_shape
    assert np.allclose(out1.mat, out2.mat, atol=1e-6)


def test_invert_and_sum_methods_agree_on_compressed_fp(small_fourpoint_compressed):
    """Both invert_and_sum_over_last_vn variants agree on a compressed FourPoint."""
    fp = deepcopy(small_fourpoint_compressed)
    beta = 11.0

    out1 = fp.invert_and_sum_over_last_vn(beta)
    fp2 = deepcopy(small_fourpoint_compressed)
    out2 = fp2.invert_and_sum_over_last_vn_v2(beta)

    assert out1._num_vn_dimensions == 1
    assert out2._num_vn_dimensions == 1
    assert out1.current_shape == out2.current_shape
    assert np.allclose(out1.mat, out2.mat, atol=1e-6)


@pytest.mark.parametrize("o", [1, 2, 3])
def test_invert_and_sum_v2_matches_full_inverse_across_band_counts(rng, o):
    """The per-slice LU invert_and_sum_over_last_vn_v2 reproduces the full-inverse variant for one to three bands."""
    nq_tot, niw, niv = 3, 2, 3
    shape = (nq_tot, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    mat = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    eye = 10.0 * np.eye(2 * niv)
    for a in range(o):  # boost the compound diagonal so the complex64 per-slice inverse stays well-conditioned
        for b in range(o):
            mat[:, a, b, b, a] += eye
    fp = FourPoint(
        mat,
        nq=(nq_tot, 1, 1),
        num_wn_dimensions=1,
        num_vn_dimensions=2,
        has_compressed_q_dimension=True,
        full_niw_range=True,
    )
    beta = 8.0
    out_v1 = deepcopy(fp).invert_and_sum_over_last_vn(beta)
    out_v2 = deepcopy(fp).invert_and_sum_over_last_vn_v2(beta)
    assert out_v2.mat.dtype == np.complex64
    assert out_v1.current_shape == out_v2.current_shape
    assert np.allclose(out_v1.mat, out_v2.mat, atol=1e-4)


def test_invert_and_sum_scales_with_beta(small_fourpoint_compressed):
    """invert_and_sum_over_last_vn_v2 scales as 1/beta."""
    fp = deepcopy(small_fourpoint_compressed)

    beta1 = 1.0
    beta2 = 5.0

    out_beta1 = deepcopy(fp).invert_and_sum_over_last_vn_v2(beta1)
    out_beta2 = deepcopy(fp).invert_and_sum_over_last_vn_v2(beta2)

    scale = beta1 / beta2
    assert np.allclose(out_beta2.mat, out_beta1.mat * scale, atol=1e-8)


def test_invert_and_sum_v1_scales_with_beta(small_fourpoint_compressed):
    """invert_and_sum_over_last_vn keeps the exact 1/beta scaling."""
    fp = small_fourpoint_compressed
    out_beta1 = deepcopy(fp).invert_and_sum_over_last_vn(1.0)
    out_beta2 = deepcopy(fp).invert_and_sum_over_last_vn(2.0)
    assert np.allclose(out_beta1.mat, 2.0 * out_beta2.mat)


def test_invert_and_sum_matches_manual_small_case():
    """invert_and_sum variants match a manual invert-then-sum on a small case."""
    rng_local = np.random.default_rng(42)
    nq_tot = 1
    o = 2
    niw = 1
    niv = 1
    shape = (nq_tot, o, o, o, o, 2 * niw + 1, 2 * niv, 2 * niv)
    mat = rng_local.standard_normal(shape) + 1j * rng_local.standard_normal(shape)

    fp = FourPoint(
        mat,
        nq=(1, 1, 1),
        num_wn_dimensions=1,
        num_vn_dimensions=2,
        has_compressed_q_dimension=True,
        full_niw_range=True,
    )

    beta = 3.0

    computed = deepcopy(fp).invert(False).sum_over_vn(beta, axis=(-1,))
    computed_v1 = deepcopy(fp).invert_and_sum_over_last_vn(beta)
    computed_v2 = deepcopy(fp).invert_and_sum_over_last_vn_v2(beta)
    assert np.allclose(computed.mat, computed_v1.mat)
    assert np.allclose(computed.mat, computed_v2.mat)
    assert computed._num_vn_dimensions == 1


def test_invert_and_sum_and_invert_preserve_complex64(small_fourpoint_compressed):
    """invert and invert_and_sum variants preserve the complex64 dtype."""
    fp = small_fourpoint_compressed
    assert deepcopy(fp).invert_and_sum_over_last_vn(2.0).mat.dtype == np.complex64
    assert deepcopy(fp).invert_and_sum_over_last_vn_v2(2.0).mat.dtype == np.complex64
    assert deepcopy(fp).invert().mat.dtype == np.complex64


def _lu_invert_and_sum_reference(fp: FourPoint, beta: float) -> np.ndarray:
    """Per-slice LU solve with a reshape copy and a Fortran copy per slice, the sum over the last frequency."""
    fp = deepcopy(fp).to_half_niw_range().compress_q_dimension()
    o, vn = fp.n_bands, 2 * fp.niv
    n = o * o * vn
    idx = np.arange(n)
    rhs = np.zeros((n, o * o), dtype=fp.mat.dtype)
    rhs[idx, (idx // (o * vn)) * o + (idx // vn) % o] = 1.0
    out = np.empty(fp.original_shape[:-1], dtype=fp.mat.dtype)
    for i in range(fp.current_shape[0]):
        for w in range(fp.original_shape[5]):
            compound = np.asfortranarray(fp.mat[i][:, :, :, :, w].transpose(0, 1, 4, 3, 2, 5).reshape(n, n))
            lu_and_piv = sp.linalg.lu_factor(compound, overwrite_a=True, check_finite=False)
            solution = sp.linalg.lu_solve(lu_and_piv, rhs, check_finite=False)
            out[i][:, :, :, :, w, :] = solution.reshape((o, o, vn, o, o)).transpose(0, 1, 4, 3, 2)
    return out / beta


def _random_compound_fourpoint(rng, o: int, symmetric: bool, niv: int = 3, nq_tot: int = 3, niw: int = 2) -> FourPoint:
    """A well-conditioned random two-fermion FourPoint, optionally complex-symmetric in the compound layout."""
    vn = 2 * niv
    shape = (nq_tot, o, o, o, o, 2 * niw + 1, vn, vn)
    mat = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    if symmetric:
        for q in range(nq_tot):
            for w in range(2 * niw + 1):
                c = mat[q, :, :, :, :, w].transpose(0, 1, 4, 3, 2, 5).reshape(o * o * vn, o * o * vn)
                c = (c + c.T) / 2
                mat[q, :, :, :, :, w] = c.reshape(o, o, vn, o, o, vn).transpose(0, 1, 4, 3, 2, 5)
    eye = 10.0 * np.eye(vn)
    for a in range(o):
        for b in range(o):
            mat[:, a, b, b, a] += eye
    return FourPoint(mat, nq=(nq_tot, 1, 1), num_vn_dimensions=2, has_compressed_q_dimension=True, full_niw_range=True)


@pytest.mark.parametrize("o", [1, 2, 3])
def test_invert_and_sum_v2_asymmetric_slices_take_the_lu_bit_for_bit(rng, o):
    """A slice without the compound transpose symmetry is LU-solved exactly like the two-copy per-slice loop."""
    fp = _random_compound_fourpoint(rng, o, symmetric=False)
    assert np.array_equal(deepcopy(fp).invert_and_sum_over_last_vn_v2(8.0).mat, _lu_invert_and_sum_reference(fp, 8.0))


@pytest.mark.parametrize("o", [1, 2, 3])
def test_invert_and_sum_v2_symmetric_slices_use_the_symmetric_factorization(rng, o, monkeypatch):
    """A complex-symmetric compound slice is factorized without any LU call and agrees with the full inverse."""
    fp = _random_compound_fourpoint(rng, o, symmetric=True)
    monkeypatch.setattr(sp.linalg, "lu_factor", MagicMock(side_effect=AssertionError("LU must not run")))
    out = deepcopy(fp).invert_and_sum_over_last_vn_v2(8.0)
    monkeypatch.undo()
    ref = deepcopy(fp).invert_and_sum_over_last_vn(8.0)
    assert out.mat.dtype == np.complex64 and out.current_shape == ref.current_shape
    assert np.allclose(out.mat, ref.mat, atol=1e-4)


@pytest.mark.parametrize("o", [1, 2, 3])
def test_contract_first_pair_with_local_vertex_matches_the_einsum(rng, o):
    """The per-momentum matmul equals the explicit contraction over the first pair and the stored first frequency."""
    nq, nw, niv_full, niv_core = 3, 2, 4, 2
    f_shape, b_shape = (o, o, o, o, nw, 2 * niv_full, 2 * niv_full), (nq, o, o, o, o, nw, 2 * niv_full)
    f_mat = (rng.standard_normal(f_shape) + 1j * rng.standard_normal(f_shape)).astype(np.complex64)
    b_mat = (rng.standard_normal(b_shape) + 1j * rng.standard_normal(b_shape)).astype(np.complex64)
    f_loc = LocalFourPoint(f_mat, SpinChannel.MAGN, 1, 2, False, True)
    bubble = FourPoint(b_mat, SpinChannel.NONE, (nq, 1, 1), 1, 1, False, True, has_compressed_q_dimension=True)
    axes = (4, 0, 1, 5, 2, 3, 6)
    stored = np.ascontiguousarray(f_mat.transpose(axes)).transpose(np.argsort(axes))
    f_view = LocalFourPoint(stored, SpinChannel.MAGN, 1, 2, False, True)

    out = bubble.contract_first_pair_with_local_vertex(f_loc, niv_core)
    out_view = bubble.contract_first_pair_with_local_vertex(f_view, niv_core)

    window = slice(niv_full - niv_core, niv_full + niv_core)
    ref = np.einsum("efgiwvp,qefdcwv->qigdcwp", f_mat, b_mat, optimize=True)[..., window]
    assert out.mat.shape == (nq, o, o, o, o, nw, 2 * niv_core) and out.mat.dtype == np.complex64
    assert out.num_vn_dimensions == 1 and not out.full_niw_range and out.has_compressed_q_dimension
    assert np.allclose(out.mat, ref, atol=1e-5)
    assert np.array_equal(out_view.mat, out.mat)


@pytest.mark.parametrize("sparse", [False, True])
def test_contract_first_pair_with_local_vertex_per_bosonic_window_keeps_the_bits_of_the_whole(rng, sparse):
    """Windows of the bubble contracted with the vertex's windows and its whole component map keep the whole's bits."""
    o, nq, nw, niv_full, niv_core = 2, 3, 3, 4, 2
    f_shape, b_shape = (o, o, o, o, nw, 2 * niv_full, 2 * niv_full), (nq, o, o, o, o, nw, 2 * niv_full)
    f_mat = (rng.standard_normal(f_shape) + 1j * rng.standard_normal(f_shape)).astype(np.complex64)
    f_mat[0, 1] = 0.0 if sparse else f_mat[0, 1]
    f_mat[1, 0, 0, 0, 1] = 0.0  # zero in one window only: the window's own map would take the other path
    b_mat = (rng.standard_normal(b_shape) + 1j * rng.standard_normal(b_shape)).astype(np.complex64)
    f_loc = LocalFourPoint(f_mat, SpinChannel.MAGN, 1, 2, False, True)
    bubble = FourPoint(b_mat, SpinChannel.NONE, (nq, 1, 1), 1, 1, False, True, has_compressed_q_dimension=True)
    whole = bubble.contract_first_pair_with_local_vertex(f_loc, niv_core)
    components = f_loc.nonzero_orbital_components()

    parts = [
        bubble.take_wn_slice(w, w + 1).contract_first_pair_with_local_vertex(
            f_loc.take_wn_slice(w, w + 1, copy=False), niv_core, components
        )
        for w in range(nw)
    ]

    assert np.array_equal(np.concatenate([part.mat for part in parts], axis=-2), whole.mat)


@pytest.mark.parametrize("compressed", [True, False])
def test_nonzero_orbital_components_of_a_momentum_dependent_object_scan_every_momentum(compressed):
    """A non-zero entry at any momentum marks its orbital component, in either momentum layout."""
    nq = (2, 3, 1)
    mat = np.zeros((6, 2, 2, 2, 2, 3, 4), dtype=np.complex64)
    mat[5, 0, 1, 1, 0, 2, 3] = 1e-30
    mat[0, 1, 1, 0, 0] = 1.0
    mat = mat if compressed else mat.reshape(*nq, *mat.shape[1:])
    marked = FourPoint(mat, SpinChannel.NONE, nq, 1, 1, False, True, compressed).nonzero_orbital_components()
    assert marked.shape == (2, 2, 2, 2) and marked.dtype == bool
    assert np.argwhere(marked).tolist() == [[0, 1, 1, 0], [1, 1, 0, 0]]


@pytest.mark.parametrize("stored_as_view", [False, True])
def test_contract_first_pair_with_local_vertex_never_reads_the_pairs_without_vertex(rng, stored_as_view):
    """Non-finite bubble entries of first pairs an atom-by-atom vertex does not couple leave the contraction exact."""
    o, nq, nw, niv_full, niv_core = 4, 3, 2, 4, 2
    f_shape, b_shape = (o, o, o, o, nw, 2 * niv_full, 2 * niv_full), (nq, o, o, o, o, nw, 2 * niv_full)
    f_mat = np.zeros(f_shape, dtype=np.complex64)
    for x, y in ((0, 1), (1, 0), (2, 3), (3, 2)):  # the density-density, exchange and pair-hopping components per atom
        for component in ((x, x, x, x), (x, x, y, y), (x, y, x, y), (x, y, y, x)):
            f_mat[component] = rng.standard_normal(f_shape[4:]) + 1j * rng.standard_normal(f_shape[4:])
    b_mat = (rng.standard_normal(b_shape) + 1j * rng.standard_normal(b_shape)).astype(np.complex64)
    finite = b_mat.copy()
    inter_atom = np.arange(o)[:, None] // 2 != np.arange(o)[None, :] // 2
    b_mat[:, inter_atom] = np.inf
    finite[:, inter_atom] = 0.0
    axes = (4, 0, 1, 5, 2, 3, 6)
    stored = np.ascontiguousarray(f_mat.transpose(axes)).transpose(np.argsort(axes)) if stored_as_view else f_mat
    f_loc = LocalFourPoint(stored, SpinChannel.MAGN, 1, 2, False, True)
    bubble = FourPoint(b_mat, SpinChannel.NONE, (nq, 1, 1), 1, 1, False, True, has_compressed_q_dimension=True)

    out = bubble.contract_first_pair_with_local_vertex(f_loc, niv_core)

    window = slice(niv_full - niv_core, niv_full + niv_core)
    ref = np.einsum("efgiwvp,qefdcwv->qigdcwp", f_mat, finite, optimize=True)[..., window]
    assert np.isfinite(out.mat).all()
    assert np.allclose(out.mat, ref, atol=1e-5)


def test_invert_and_sum_v2_symmetry_decision_is_taken_per_slice(rng, monkeypatch):
    """Mixed input: symmetric slices skip the LU and asymmetric ones use it, each judged from its own data."""
    fp = _random_compound_fourpoint(rng, 2, symmetric=True)
    fp.mat[1, 0, 1, 0, 1, 2, 0, 1] += 1.0  # break the symmetry of one (q, w) slice only
    lu_calls = []
    real_lu_factor = sp.linalg.lu_factor
    monkeypatch.setattr(sp.linalg, "lu_factor", lambda *a, **k: lu_calls.append(1) or real_lu_factor(*a, **k))
    out = deepcopy(fp).invert_and_sum_over_last_vn_v2(8.0)
    assert len(lu_calls) == 1
    assert np.allclose(out.mat, deepcopy(fp).invert_and_sum_over_last_vn(8.0).mat, atol=1e-4)


def test_invert_and_sum_v2_symmetry_test_pairs_mirrored_ragged_tiles(rng, monkeypatch):
    """Across ragged 256-wide tiles one broken cross-tile pair sends exactly its own slice to the LU."""
    fp = _random_compound_fourpoint(rng, 2, symmetric=True, niv=40)
    fp.mat[1, 1, 1, 0, 0, 2, 70, 5] += 1.0  # compound row 310 (second tile) against column 5 (first tile)
    lu_calls = []
    real_lu_factor = sp.linalg.lu_factor
    monkeypatch.setattr(sp.linalg, "lu_factor", lambda *a, **k: lu_calls.append(1) or real_lu_factor(*a, **k))
    deepcopy(fp).invert_and_sum_over_last_vn_v2(8.0)
    assert len(lu_calls) == 1


def test_invert_and_sum_v2_symmetry_test_holds_no_slice_sized_temporary(rng):
    """The per-slice symmetry test adds tile-sized temporaries only, so the call peaks near one compound slice."""
    fp = _random_compound_fourpoint(rng, 2, symmetric=True, niv=128, nq_tot=1, niw=0).to_half_niw_range()
    slice_bytes = (2 * 2 * 256) ** 2 * np.dtype(np.complex64).itemsize
    tracemalloc.start()
    fp.invert_and_sum_over_last_vn_v2(8.0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1.3 * slice_bytes


def _two_atom_compound_fourpoint(rng, symmetric: bool) -> tuple[FourPoint, np.ndarray]:
    """Two atoms of two orbitals: v-dense couplings only between intra-atom pairs, equal-v couplings between all."""
    o, nq_tot, niw, vn = 4, 2, 1, 6
    atom = np.array([0, 0, 1, 1])
    intra = atom[:, None] == atom[None, :]
    shape = (nq_tot, o, o, o, o, 2 * niw + 1, vn, vn)
    mat = np.zeros(shape, dtype=complex)
    vertex = intra[:, :, None, None] & intra[None, None, :, :]
    mat[:, vertex] = rng.standard_normal((nq_tot, int(vertex.sum()), 2 * niw + 1, vn, vn))
    v = np.arange(vn)
    mat[..., v, v] += rng.standard_normal(shape[:-1]) + 1j * rng.standard_normal(shape[:-1])
    for a in range(o):
        for b in range(o):
            mat[:, a, b, b, a, :, v, v] += 10.0
    if symmetric:
        n = o * o * vn
        for q in range(nq_tot):
            for w in range(2 * niw + 1):
                c = mat[q, :, :, :, :, w].transpose(0, 1, 4, 3, 2, 5).reshape(n, n)
                mat[q, :, :, :, :, w] = ((c + c.T) / 2).reshape(o, o, vn, o, o, vn).transpose(0, 1, 4, 3, 2, 5)
    fp = FourPoint(mat, nq=(nq_tot, 1, 1), num_vn_dimensions=2, has_compressed_q_dimension=True, full_niw_range=True)
    return fp, np.flatnonzero(~intra.ravel())


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("dtype, atol", [(np.complex64, 1e-5), (np.complex128, 1e-12)])
def test_invert_and_sum_v2_eliminating_the_pairs_without_vertex_matches_the_full_solve(
    rng, monkeypatch, symmetric, dtype, atol
):
    """Eliminating the inter-atom pairs frequency by frequency reproduces the full slice solve up to rounding."""
    monkeypatch.setattr(npb, "DTYPE", dtype)
    fp, inactive = _two_atom_compound_fourpoint(rng, symmetric)
    full = deepcopy(fp).invert_and_sum_over_last_vn_v2(8.0)
    schur = deepcopy(fp).invert_and_sum_over_last_vn_v2(8.0, inactive)
    assert schur.mat.dtype == dtype and schur.current_shape == full.current_shape
    assert np.allclose(schur.mat, full.mat, atol=atol)


def test_invert_and_sum_v2_elimination_factorizes_only_the_pairs_with_vertex(rng, monkeypatch):
    """With half of the pairs eliminated every factorized matrix spans the other half of the compound space."""
    fp, inactive = _two_atom_compound_fourpoint(rng, symmetric=False)
    sizes = []
    real_lu_factor = sp.linalg.lu_factor
    monkeypatch.setattr(sp.linalg, "lu_factor", lambda a, **k: sizes.append(a.shape) or real_lu_factor(a, **k))
    deepcopy(fp).invert_and_sum_over_last_vn_v2(8.0, inactive)
    assert sizes and set(sizes) == {(8 * 6, 8 * 6)}


def _dense_solve_reference(fp: FourPoint, rhs: np.ndarray) -> np.ndarray:
    """Dense solve of every half-range compound slice for the one-fermion right-hand sides ``rhs``."""
    half = deepcopy(fp).to_half_niw_range().compress_q_dimension()
    o, vn = half.n_bands, 2 * half.niv
    n = o * o * vn
    out = np.empty_like(rhs)
    for i in range(half.current_shape[0]):
        for w in range(half.current_shape[-3]):
            compound = half.mat[i][:, :, :, :, w].transpose(0, 1, 4, 3, 2, 5).reshape(n, n)
            b = rhs[i][:, :, :, :, w].transpose(0, 1, 4, 3, 2).reshape(n, o * o)
            out[i][:, :, :, :, w] = np.linalg.solve(compound, b).reshape(o, o, vn, o, o).transpose(0, 1, 4, 3, 2)
    return out


def _one_fermion_rhs(fp: FourPoint, rng) -> FourPoint:
    """A random right-hand side in the layout of the one-fermion result of ``fp``'s half-range slices."""
    half = deepcopy(fp).to_half_niw_range()
    shape = half.current_shape[:-1]
    return FourPoint(
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        nq=half.nq,
        num_vn_dimensions=1,
        has_compressed_q_dimension=True,
        full_niw_range=False,
    )


@pytest.mark.parametrize("eliminated", [False, True])
def test_invert_and_sum_v2_solves_every_right_hand_side_of_a_list(rng, monkeypatch, eliminated):
    """With a list of rhs the per-slice solve returns each compound solution, without 1/beta, one factorization each."""
    monkeypatch.setattr(npb, "DTYPE", np.complex128)
    if eliminated:
        fp, inactive = _two_atom_compound_fourpoint(rng, symmetric=False)
    else:
        fp, inactive = _random_compound_fourpoint(rng, 2, symmetric=False), None
    rhs = [_one_fermion_rhs(fp, rng) for _ in range(3)]
    factor = MagicMock(side_effect=sp.linalg.lu_factor)
    monkeypatch.setattr(sp.linalg, "lu_factor", factor)
    solved = deepcopy(fp).invert_and_sum_over_last_vn_v2(8.0, inactive, rhs=rhs)
    half = deepcopy(fp).to_half_niw_range()
    assert len(solved) == 3 and factor.call_count == half.current_shape[0] * half.current_shape[-3]
    for out, b in zip(solved, rhs):
        assert out.num_vn_dimensions == 1 and np.allclose(out.mat, _dense_solve_reference(fp, b.mat), atol=1e-10)


def test_invert_and_sum_v2_with_no_or_every_pair_inactive_takes_the_full_solve(rng):
    """An empty or a complete inactive set leaves the whole-slice solve in place, bit for bit."""
    fp = _random_compound_fourpoint(rng, 2, symmetric=False)
    full = deepcopy(fp).invert_and_sum_over_last_vn_v2(8.0).mat
    assert np.array_equal(deepcopy(fp).invert_and_sum_over_last_vn_v2(8.0, np.array([], dtype=int)).mat, full)
    assert np.array_equal(deepcopy(fp).invert_and_sum_over_last_vn_v2(8.0, np.arange(4)).mat, full)


def _kernel_inputs(rng, o, niv=3, nq=3, nw=3, full=False, two_atoms=False, broken=True):
    """(kernel, frequency-diagonal part, shift, inactive pairs) whose slices are symmetric except at odd q + w
    (o = 1: w = 1)."""
    vn, nw_gamma = 2 * niv, 2 * nw - 1 if full else nw
    g_shape, c_shape = (o,) * 4 + (nw_gamma, vn, vn), (nq,) + (o,) * 4 + (nw, vn)
    gamma = rng.standard_normal(g_shape) + 1j * rng.standard_normal(g_shape)
    gamma = 0.5 * (gamma + gamma.transpose(3, 2, 1, 0, 4, 6, 5))
    chi0_inv = rng.standard_normal(c_shape) + 1j * rng.standard_normal(c_shape)
    chi0_inv = 0.5 * (chi0_inv + chi0_inv.transpose(0, 4, 3, 2, 1, 5, 6))
    for a in range(o):
        for b in range(o):
            chi0_inv[:, a, b, b, a] += 30.0
    u = rng.standard_normal((o,) * 4)
    u = sum(u.transpose(p) for p in itertools.permutations(range(4))) / 24
    if two_atoms:
        atom = np.arange(o) // 2
        same = atom[:, None, None, None] == atom[None, :, None, None]
        per_atom = same & same.transpose(0, 2, 1, 3) & same.transpose(0, 2, 3, 1)
        gamma[~per_atom], u[~per_atom] = 0.0, 0.0
    if broken and o > 1:
        chi0_inv[:, 0, 1, 0, 0][(np.arange(nq)[:, None] + np.arange(nw)) % 2 == 1] += 0.37
    elif broken:
        gamma[0, 0, 0, 0, nw_gamma - nw + 1, 0, 1] += 0.5
    gamma_r = LocalFourPoint(gamma, SpinChannel.DENS, 1, 2, full, True)
    u_r = LocalInteraction(u, SpinChannel.DENS)
    chi0 = FourPoint(chi0_inv, SpinChannel.NONE, (nq, 1, 1), 1, 1, False, True, True)
    return gamma_r, chi0, u_r, gamma_r.orbital_pairs_without_vertex(u_r)


def _spy_factorizations(monkeypatch) -> list[bool]:
    """Records the symmetry decision of every factorized slice, in call order."""
    flags, real = [], four_point._factorize_and_solve
    monkeypatch.setattr(
        four_point, "_factorize_and_solve", lambda buf, rhs, sym: flags.append(bool(sym)) or real(buf, rhs, sym)
    )
    return flags


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("o, two_atoms", [(1, False), (2, False), (3, False), (4, True)])
@pytest.mark.parametrize("full", [False, True])
def test_invert_with_local_kernel_and_sum_is_the_assembled_v2_solve_bit_for_bit(
    rng, monkeypatch, dtype, o, two_atoms, full
):
    """Each slice built from the per-w buffer solves to exactly the bits of the assembled matrix summed by v2."""
    monkeypatch.setattr(npb, "DTYPE", dtype)
    beta = config.sys.beta = np.float64(8.0)  # a NumPy float, as the DMFT file gives it: no operand may be promoted
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, o, full=full, two_atoms=two_atoms)
    ref = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma, chi0, u_r).invert_and_sum_over_last_vn_v2(beta, inactive)
    flags = _spy_factorizations(monkeypatch)
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / beta**2, beta, inactive)
    assert set(flags) == {True, False} and (inactive.size > 0) == two_atoms
    assert out.mat.dtype == dtype and out.channel == gamma.channel and not out.full_niw_range
    assert out.num_vn_dimensions == 1 and np.array_equal(out.mat, ref.mat)


_SYMMETRY_CASES = (
    [("none", None, 0)]
    + [("eps", "off", k) for k in (1, 3, 4, 5, 8)]
    + [("eps", "diag", k) for k in (2, 4, 6)]
    + [(value, where, 0) for value in ("nan", "inf") for where in ("off", "diag")]
    + [("inf", "pair", 0)]
)


@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
@pytest.mark.parametrize("o, niv", [(1, 3), (1, 129), (2, 33)])
def test_invert_with_local_kernel_and_sum_decides_symmetry_like_the_whole_slice_test(rng, monkeypatch, o, niv):
    """Per slice the split maxima give _is_complex_symmetric's decision on the assembled slice, NaN and inf included."""
    config.sys.beta, n, decisions = 8.0, o * o * 2 * niv, set()
    flags = _spy_factorizations(monkeypatch)
    with deferred_collection():
        for kind, where, size in _SYMMETRY_CASES:
            gamma, chi0, u_r, _ = _kernel_inputs(rng, o, niv=niv, nq=2, nw=2, broken=False)
            scale = np.finfo(np.complex64).eps * np.abs(chi0.mat).max()
            value = {"eps": size * scale, "nan": np.nan, "inf": np.inf}.get(kind, 0.0)
            # off: v != v' at w = 0, every q; diag: v = v' at q = 1, w = 1 (off-pair at o = 2, only max|M| at o = 1)
            if where in ("off", "pair"):
                gamma.mat[0, 0, 0, 0, 0, 0, 1] += value * config.sys.beta**2 if kind == "eps" else value
            if where == "pair":
                gamma.mat[0, 0, 0, 0, 0, 1, 0] = value
            if where == "diag":
                chi0.mat[1, 0, o - 1, 0, 0, 1, 0] += value
            assembled = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma, chi0, u_r)
            slices = assembled.mat.transpose(0, 5, 1, 2, 6, 4, 3, 7).reshape(2, 2, n, n)
            expected = [_is_complex_symmetric(np.asfortranarray(slices[q, w])) for w in range(2) for q in range(2)]
            ref = assembled.invert_and_sum_over_last_vn_v2(8.0)
            flags.clear()
            out = chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / 8.0**2, 8.0)
            assert flags == expected, (kind, where, size)
            assert np.array_equal(out.mat, ref.mat, equal_nan=True), (kind, where, size)
            decisions.update(expected)
    assert decisions == {True, False}


def _nan_above_diagonal(buf: np.ndarray) -> np.ndarray:
    """Writes NaN into the strict upper triangle of a square buffer in place and returns it."""
    buf[np.triu_indices(buf.shape[0], 1)] = np.nan
    return buf


@pytest.mark.parametrize("o, two_atoms, niv", [(2, False, 33), (4, True, 17)])
def test_invert_with_local_kernel_and_sum_symmetric_slices_need_only_the_lower_triangle(
    rng, monkeypatch, o, two_atoms, niv
):
    """NaN written above the diagonal of every symmetric slice's buffer leaves the result bit-identical."""
    config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, o, niv=niv, two_atoms=two_atoms)
    ref = chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / 8.0**2, 8.0, inactive)
    real = four_point._factorize_and_solve

    def poisoned(buf, rhs, symmetric):
        return real(_nan_above_diagonal(buf) if symmetric else buf, rhs, symmetric)

    monkeypatch.setattr(four_point, "_factorize_and_solve", poisoned)
    assert np.array_equal(
        chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / 8.0**2, 8.0, inactive).mat, ref.mat
    )


@pytest.mark.parametrize("o, two_atoms", [(1, False), (2, False), (3, False), (4, True)])
def test_invert_with_local_kernel_and_rhs_gives_the_assembled_v2_solutions_bit_for_bit(rng, monkeypatch, o, two_atoms):
    """With a list of rhs each slice solves every member against one factorization, with v2's bits on the assembly."""
    beta = config.sys.beta = np.float64(8.0)
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, o, two_atoms=two_atoms)
    shape = chi0.current_shape
    rhs = [
        FourPoint(
            rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
            nq=chi0.nq,
            num_vn_dimensions=1,
            has_compressed_q_dimension=True,
            full_niw_range=False,
        )
        for _ in range(2)
    ]
    assembled = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma, chi0, u_r)
    ref = assembled.invert_and_sum_over_last_vn_v2(beta, inactive, rhs=[b.copy() for b in rhs])
    flags = _spy_factorizations(monkeypatch)
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / beta**2, beta, inactive, rhs=rhs)
    assert len(out) == 2 and len(flags) == shape[0] * shape[-2] and set(flags) == {True, False}
    assert all(s.channel == gamma.channel and np.array_equal(s.mat, r.mat) for s, r in zip(out, ref))


def test_invert_with_local_kernel_and_sum_without_momenta_solves_nothing(rng, monkeypatch):
    """A rank without momenta factorizes no slice and returns the empty one-fermion sum."""
    config.sys.beta = 8.0
    gamma, chi0, u_r, _ = _kernel_inputs(rng, 2, nq=0)
    flags = _spy_factorizations(monkeypatch)
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / 8.0**2, 8.0)
    assert flags == [] and out.mat.shape == (0, 2, 2, 2, 2, 3, 6)


def test_invert_with_local_kernel_and_sum_keeps_the_memory_layout_of_the_inverse_bubble(rng):
    """The sum keeps the inverse bubble's memory layout (FourPoint.invert's), on which later sums' bits depend."""
    config.sys.beta = 8.0
    gamma, chi0, u_r, _ = _kernel_inputs(rng, 2)
    chi0 = chi0.invert()
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / 8.0**2, 8.0)
    assert not chi0.mat.flags.c_contiguous and out.mat.strides == chi0.mat.strides


def test_invert_with_local_kernel_and_sum_holds_two_compound_slices_beyond_its_output(rng):
    """Beyond its output the call holds the per-w buffer and the factorized copy, about two compound slices."""
    config.sys.beta = 8.0
    gamma, chi0, u_r, _ = _kernel_inputs(rng, 2, niv=128, nq=1, nw=1)
    slice_bytes = (2 * 2 * 256) ** 2 * np.dtype(np.complex64).itemsize
    tracemalloc.start()
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / 8.0**2, 8.0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert 2 * slice_bytes < peak - out.mat.nbytes < 2.5 * slice_bytes


_LAYER_SWAP = np.array([2, 3, 0, 1])


def _layer_swap_inputs(rng, niv, two_atoms=True, noise=0.0, nq=2, nw=2):
    """(kernel, frequency-diagonal part, shift, inactive pairs) of two layers of two bands, whose slices obey the layer
    swap M_1234^vv' = M_pi4pi3pi2pi1^v'v but are not complex-symmetric; noise times eps32 breaks the swap."""
    o, vn = 4, 2 * niv

    def swap(a, axes):
        """``a`` with its orbital axes ``axes`` relabeled by the layer swap."""
        for ax in axes:
            a = np.take(a, _LAYER_SWAP, axis=ax)
        return a

    gamma = rng.standard_normal((o,) * 4 + (nw, vn, vn)) + 1j * rng.standard_normal((o,) * 4 + (nw, vn, vn))
    gamma = 0.5 * (gamma + gamma.transpose(3, 2, 1, 0, 4, 6, 5))
    gamma = 0.5 * (gamma + swap(gamma, range(4)))
    chi0_inv = rng.standard_normal((nq,) + (o,) * 4 + (nw, vn)) + 1j * rng.standard_normal((nq,) + (o,) * 4 + (nw, vn))
    chi0_inv = 0.5 * (chi0_inv + swap(chi0_inv, range(1, 5)).transpose(0, 4, 3, 2, 1, 5, 6))
    for a in range(o):
        for b in range(o):
            chi0_inv[:, a, b, b, a] += 30.0
    u = rng.standard_normal((o,) * 4)
    u = sum(u.transpose(p) for p in itertools.permutations(range(4))) / 24
    u = 0.5 * (u + swap(u, range(4)))
    if two_atoms:
        atom = np.arange(o) // 2
        same = atom[:, None, None, None] == atom[None, :, None, None]
        per_atom = same & same.transpose(0, 2, 1, 3) & same.transpose(0, 2, 3, 1)
        gamma[~per_atom], u[~per_atom] = 0.0, 0.0
    chi0_inv *= 1.0 + noise * np.finfo(np.float32).eps * rng.standard_normal(chi0_inv.shape)
    gamma_r = LocalFourPoint(gamma, SpinChannel.DENS, 1, 2, False, True)
    u_r = LocalInteraction(u, SpinChannel.DENS)
    chi0 = FourPoint(chi0_inv, SpinChannel.NONE, (nq, 1, 1), 1, 1, False, True, True)
    return gamma_r, chi0, u_r, gamma_r.orbital_pairs_without_vertex(u_r)


def _spy_refined_solves(monkeypatch) -> list[int]:
    """Records every slice that takes the permuted factorization."""
    calls, real = [], four_point._refined_solve
    monkeypatch.setattr(four_point, "_refined_solve", lambda *a: calls.append(1) or real(*a))
    return calls


@pytest.mark.parametrize("noise", [0.0, 8.0])
def test_invert_with_local_kernel_and_sum_solves_layer_swapped_slices_with_the_permuted_factorization(
    rng, monkeypatch, noise
):
    """Slices symmetric only up to the layer swap (or eps32 noise) take ?sytrf on M P and solve to the c64 floor."""
    monkeypatch.setattr(four_point, "_PERMUTED_ROWS_PER_PAIR", 0)
    beta = config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _layer_swap_inputs(rng, 4, noise=noise)
    flags, permuted = _spy_factorizations(monkeypatch), _spy_refined_solves(monkeypatch)
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(
        gamma, u_r, 1.0 / beta**2, beta, inactive, orbital_involution=_LAYER_SWAP
    )
    taken = (len(permuted), len(flags))
    assembled = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma, chi0, u_r)
    monkeypatch.setattr(npb, "DTYPE", np.complex128)
    assembled.mat = assembled.mat  # the same complex64 slices, solved in complex128
    ref = assembled.invert_and_sum_over_last_vn_v2(beta, inactive).mat
    assert inactive.size == 8 and taken == (4, 0) and out.mat.dtype == np.complex64
    assert np.allclose(out.mat, ref, rtol=0, atol=ten_times_the_floor(ref, np.complex64))


def test_invert_with_local_kernel_and_sum_falls_back_to_the_lu_bits_when_a_refinement_does_not_converge(
    rng, monkeypatch
):
    """A permuted slice whose refinement stops short is refilled and solved with the LU, bit for bit."""
    monkeypatch.setattr(four_point, "_PERMUTED_ROWS_PER_PAIR", 0)
    monkeypatch.setattr(four_point, "_REFINEMENT_CORRECTIONS", 0)
    config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _layer_swap_inputs(rng, 4, noise=8.0)
    ref = chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / 64.0, 8.0, inactive)
    permuted = _spy_refined_solves(monkeypatch)
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(
        gamma, u_r, 1.0 / 64.0, 8.0, inactive, orbital_involution=_LAYER_SWAP
    )
    assert len(permuted) == 4 and np.array_equal(out.mat, ref.mat)


@pytest.mark.parametrize("o, two_atoms", [(2, False), (4, True)])
def test_invert_with_local_kernel_and_sum_keeps_the_bits_of_slices_an_involution_does_not_make_symmetric(
    rng, monkeypatch, o, two_atoms
):
    """Symmetric slices keep ?sytrf on M and slices far from the swapped symmetry the LU, both bit for bit."""
    monkeypatch.setattr(four_point, "_PERMUTED_ROWS_PER_PAIR", 0)
    config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, o, two_atoms=two_atoms)
    ref = chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / 64.0, 8.0, inactive)
    flags, permuted = _spy_factorizations(monkeypatch), _spy_refined_solves(monkeypatch)
    involution = _LAYER_SWAP if o == 4 else np.array([1, 0])
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(
        gamma, u_r, 1.0 / 64.0, 8.0, inactive, orbital_involution=involution
    )
    assert set(flags) == {True, False} and permuted == [] and np.array_equal(out.mat, ref.mat)


@pytest.mark.parametrize("case", ["small", "complex128", "eliminated"])
def test_invert_with_local_kernel_and_sum_ignores_the_involution_on_small_complex128_or_pair_mixing_slices(
    rng, monkeypatch, case
):
    """Below the size gate, in complex128, or mapping a solved pair onto an eliminated one, no bit changes."""
    if case != "small":
        monkeypatch.setattr(four_point, "_PERMUTED_ROWS_PER_PAIR", 0)
    if case == "complex128":
        monkeypatch.setattr(npb, "DTYPE", np.complex128)
    config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _layer_swap_inputs(rng, 4)
    involution = np.array([2, 1, 0, 3]) if case == "eliminated" else _LAYER_SWAP
    ref = chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / 64.0, 8.0, inactive)
    permuted = _spy_refined_solves(monkeypatch)
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(
        gamma, u_r, 1.0 / 64.0, 8.0, inactive, orbital_involution=involution
    )
    assert permuted == [] and np.array_equal(out.mat, ref.mat)


def test_refined_solve_reaches_a_stable_backward_error_the_permuted_factorization_alone_misses(rng, monkeypatch):
    """One complex128 residual brings the solve of M P to a stable c64 backward error; a stalled one takes the LU."""
    n_p, vn, perm = 4, 8, np.array([1, 0, 3, 2])
    n, v, rows = n_p * vn, np.arange(vn), (perm[:, None] * vn + np.arange(vn)).reshape(-1)
    b0 = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    m = np.empty_like(b0)
    m[:, rows] = b0 + b0.T + 8 * n * np.eye(n)  # M P is complex-symmetric
    m = np.asfortranarray(m + 1e-5 * np.abs(m).max() * rng.standard_normal((n, n)), dtype=np.complex64)
    blocks = four_point._pair_view(m, n_p)[:, v, :, v]
    off = m.copy(order="F")
    four_point._pair_view(off, n_p)[:, v, :, v] = 0
    rhs = (rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3))).astype(np.complex64)

    def backward_error(x: np.ndarray) -> np.ndarray:
        """Per right-hand side, the complex128 residual over eps32 times the row-sum norm of M and max|x|."""
        r = rhs - m.astype(np.complex128) @ x.astype(np.complex128)
        scale = np.finfo(np.float32).eps * np.abs(m).sum(axis=1).max() * np.abs(x).max(axis=0)
        return np.abs(r).max(axis=0) / scale

    x = four_point._refined_solve(np.asfortranarray(m[:, rows]), perm, off, blocks, np.abs(m).max())(rhs)
    sytrf, sytrs = sp.linalg.get_lapack_funcs(("sytrf", "sytrs"), dtype=np.complex64)
    ldu, ipiv, _ = sytrf(np.asfortranarray(m[:, rows]), lower=1)
    x0 = np.empty_like(rhs)
    x0[rows] = sytrs(ldu, ipiv, rhs, lower=1)[0]
    monkeypatch.setattr(four_point, "_REFINEMENT_CORRECTIONS", 0)
    stalled = four_point._refined_solve(np.asfortranarray(m[:, rows]), perm, off, blocks, np.abs(m).max())
    lu = sp.linalg.lu_solve(sp.linalg.lu_factor(m), rhs)
    assert np.all(backward_error(x) <= 2.0) and np.any(backward_error(x0) > 2.0)
    assert np.array_equal(stalled(rhs), lu) and np.array_equal(stalled(rhs), lu)


def test_invert_with_local_kernel_and_sum_permuted_solve_stays_within_the_modeled_transient(rng, monkeypatch):
    """With every pair solved, the refinement of a permuted slice stays inside the estimator's aux-sum transient."""
    monkeypatch.setattr(four_point, "_PERMUTED_ROWS_PER_PAIR", 0)
    config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _layer_swap_inputs(rng, 32, two_atoms=False, nq=1, nw=1)
    permuted = _spy_refined_solves(monkeypatch)
    tracemalloc.start()
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(
        gamma, u_r, 1.0 / 64.0, 8.0, inactive, orbital_involution=_LAYER_SWAP
    )
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert inactive.size == 0 and permuted == [1]
    assert peak - out.mat.nbytes <= memory_estimator._chiq_aux_transient(16 * 64, 4)


def test_pair_groups_are_the_coupled_sets_of_pairs_smallest_first():
    """Pairs coupled directly or through others form one group; groups come smallest first, a single one as None."""
    coupled = np.zeros((6, 6), dtype=bool)
    coupled[[0, 4, 4, 1], [5, 2, 3, 1]] = True
    assert [g.tolist() for g in four_point._pair_groups(coupled)] == [[1], [0, 5], [2, 3, 4]]
    coupled[[1, 5], [0, 2]] = True
    assert four_point._pair_groups(coupled) is None


def _grouped_slice(rng, sizes, vn, first=1.0):
    """(A, frequency-diagonal blocks, groups, M) of a complex64 slice whose pairs, in random order, form groups of
    ``sizes``; ``first`` scales the block of the group that is eliminated first."""
    n_p = sum(sizes)
    order, v = rng.permutation(n_p), np.arange(vn)
    a_buf = np.zeros((n_p * vn, n_p * vn), dtype=np.complex64, order="F")
    a_view = four_point._pair_view(a_buf, n_p)
    for pairs in (order[a - s : a] for a, s in zip(np.cumsum(sizes), sizes)):
        shape = (pairs.size, pairs.size, vn, vn)
        a_view[pairs[:, None], :, pairs, :] = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    a_view[:, v, :, v] = 0
    blocks = (rng.standard_normal((vn, n_p, n_p)) + 1j * rng.standard_normal((vn, n_p, n_p))).astype(np.complex64)
    blocks[:, np.arange(n_p), np.arange(n_p)] += 4 * n_p * vn
    every = range(n_p)
    groups = four_point._pair_groups(np.array([[bool(a_view[r, :, c, :].any()) for c in every] for r in every]))
    a_view[groups[0][:, None], :, groups[0], :] *= first
    blocks[:, groups[0][:, None], groups[0]] *= first
    m = a_buf.copy(order="F")
    four_point._pair_view(m, n_p)[:, v, :, v] = blocks
    return a_buf, blocks, groups, m


def _backward_error(m: np.ndarray, x: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Per right-hand side, the complex128 residual over eps32 times the largest entries of M and of the solution."""
    r = rhs - m.astype(np.complex128) @ x.astype(np.complex128)
    return np.abs(r).max(axis=0) / (np.finfo(np.float32).eps * np.abs(m).max() * np.abs(x).max(axis=0))


@pytest.mark.parametrize("sizes", [(1, 1), (2, 2), (2, 2, 2, 2), (1, 2, 3), (2, 2, 2, 2, 2, 3)])
def test_grouped_solve_eliminates_over_any_number_of_pair_groups(rng, monkeypatch, sizes):
    """The elimination over the pair groups solves the slice to a stable backward error without any LU of it."""
    a_buf, blocks, groups, m = _grouped_slice(rng, sizes, 6)
    rhs = (rng.standard_normal((m.shape[0], 3)) + 1j * rng.standard_normal((m.shape[0], 3))).astype(np.complex64)
    monkeypatch.setattr(four_point, "_factorization", MagicMock(side_effect=AssertionError("no LU of the slice")))
    solve = four_point._grouped_solve(np.empty_like(m, order="F"), a_buf, blocks, groups, np.abs(m).max())
    x, ref = solve(rhs), np.linalg.solve(m.astype(np.complex128), rhs)
    assert sorted(g.size for g in groups) == sorted(sizes) and x.dtype == np.complex64
    assert np.all(_backward_error(m, x, rhs) <= 1.0)
    assert np.allclose(x, ref, rtol=0, atol=ten_times_the_floor(ref, np.complex64))
    assert np.all(_backward_error(m, solve(2 * rhs[:, :1]), 2 * rhs[:, :1]) <= 1.0)


def test_grouped_solve_corrects_the_growth_of_a_small_group_or_takes_the_lu(rng, monkeypatch):
    """A first group 1e-8 of the others needs complex128 residual corrections; without them the slice takes the LU."""
    a_buf, blocks, groups, m = _grouped_slice(rng, (2, 2), 6, first=1e-8)
    rhs = (rng.standard_normal((m.shape[0], 3)) + 1j * rng.standard_normal((m.shape[0], 3))).astype(np.complex64)
    factorizations = _spy_factorizations_of_slices(monkeypatch)
    x = four_point._grouped_solve(np.empty_like(m, order="F"), a_buf, blocks, groups, np.abs(m).max())(rhs)
    corrected = list(factorizations)
    monkeypatch.setattr(four_point, "_REFINEMENT_CORRECTIONS", 0)
    stalled = four_point._grouped_solve(np.empty_like(m, order="F"), a_buf, blocks, groups, np.abs(m).max())
    lu = sp.linalg.lu_solve(sp.linalg.lu_factor(m), rhs)
    assert corrected == [] and np.all(_backward_error(m, x, rhs) <= 1.0)
    assert np.array_equal(stalled(rhs), lu) and np.array_equal(stalled(rhs), lu) and factorizations == [False]


def _split_pair_groups(gamma: LocalFourPoint, u_r: LocalInteraction) -> None:
    """Zeroes vertex and U between the orbital pairs (a, a) and (a, b != a) in place: two pair groups per atom."""
    same = np.eye(gamma.n_bands, dtype=bool)
    keep = same[:, :, None, None] == same[None, None, :, :]
    gamma.mat[~keep], u_r.mat[~keep] = 0.0, 0.0


def _spy_grouped_solves(monkeypatch) -> list[int]:
    """Records the number of pair groups of every slice that takes the elimination over them."""
    calls, real = [], four_point._grouped_solve
    monkeypatch.setattr(four_point, "_grouped_solve", lambda *a: calls.append(len(a[3])) or real(*a))
    return calls


def _complex128_sum_reference(gamma, chi0, u_r, inactive, beta, monkeypatch) -> np.ndarray:
    """The summed solve of the same complex64 slices in complex128."""
    assembled = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma, chi0, u_r)
    monkeypatch.setattr(npb, "DTYPE", np.complex128)
    assembled.mat = assembled.mat
    return assembled.invert_and_sum_over_last_vn_v2(beta, inactive).mat


@pytest.mark.parametrize("two_atoms", [False, True])
def test_invert_with_local_kernel_and_sum_eliminates_over_pair_groups_where_a_slice_is_not_symmetric(
    rng, monkeypatch, two_atoms
):
    """Asymmetric slices of a vertex with pair groups take the elimination; symmetric ones keep ?sytrf and its bits."""
    beta = config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, 4 if two_atoms else 2, niv=4, two_atoms=two_atoms)
    _split_pair_groups(gamma, u_r)
    kernel = (gamma, u_r, 1.0 / beta**2, beta, inactive)
    dense = chi0.invert_with_local_kernel_and_sum_over_last_vn(*kernel)
    monkeypatch.setattr(four_point, "_GROUPED_ROWS_PER_PAIR", 0)
    flags, grouped = _spy_factorizations(monkeypatch), _spy_grouped_solves(monkeypatch)
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(*kernel)
    taken = (list(grouped), list(flags))
    ref = _complex128_sum_reference(gamma, chi0, u_r, inactive, beta, monkeypatch)
    symmetric = (np.arange(3)[:, None] + np.arange(3)) % 2 == 0  # [q, w]
    assert taken == ([4 if two_atoms else 2] * 4, [True] * 5) and out.mat.dtype == np.complex64
    assert np.array_equal(np.moveaxis(out.mat, 5, 1)[symmetric], np.moveaxis(dense.mat, 5, 1)[symmetric])
    assert not np.array_equal(out.mat, dense.mat)
    assert np.allclose(out.mat, ref, rtol=0, atol=ten_times_the_floor(ref, np.complex64))


def test_invert_with_local_kernel_and_sum_finds_the_pair_groups_of_every_bosonic_frequency(rng, monkeypatch):
    """A coupling between two groups at one bosonic frequency merges them for that frequency's slices only."""
    monkeypatch.setattr(four_point, "_GROUPED_ROWS_PER_PAIR", 0)
    beta = config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, 4, niv=4, two_atoms=True)
    _split_pair_groups(gamma, u_r)
    gamma.mat[0, 0, 0, 1, 1] = rng.standard_normal((8, 8))  # pairs (0, 0) and (1, 0) at w = 1: no slice symmetric
    grouped = _spy_grouped_solves(monkeypatch)
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / beta**2, beta, inactive)
    taken = list(grouped)
    ref = _complex128_sum_reference(gamma, chi0, u_r, inactive, beta, monkeypatch)
    assert taken == [4, 3, 3, 3, 4] and np.allclose(out.mat, ref, rtol=0, atol=ten_times_the_floor(ref, np.complex64))


@pytest.mark.parametrize("niv, groups", [(20, []), (24, [4])])
def test_invert_with_local_kernel_and_sum_eliminates_over_pair_groups_from_48_rows_per_pair(
    rng, monkeypatch, niv, groups
):
    """A box of 20 fermionic frequencies keeps the LU of its asymmetric slice, one of 24 takes the elimination."""
    config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, 4, niv=niv, nq=2, nw=1, two_atoms=True)
    _split_pair_groups(gamma, u_r)
    grouped = _spy_grouped_solves(monkeypatch)
    chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / 64.0, 8.0, inactive)
    assert grouped == groups


@pytest.mark.parametrize("case", ["small", "complex128", "one group"])
def test_invert_with_local_kernel_and_sum_keeps_the_bits_below_the_group_gate_in_complex128_and_for_one_group(
    rng, monkeypatch, case
):
    """Below the size gate, in complex128, or with every pair in one group, no slice takes the elimination."""
    if case == "complex128":
        monkeypatch.setattr(npb, "DTYPE", np.complex128)
    beta = config.sys.beta = np.float64(8.0)
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, 2, niv=4)
    if case != "one group":
        _split_pair_groups(gamma, u_r)
    ref = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma, chi0, u_r).invert_and_sum_over_last_vn_v2(beta, inactive)
    if case != "small":
        monkeypatch.setattr(four_point, "_GROUPED_ROWS_PER_PAIR", 0)
    grouped = _spy_grouped_solves(monkeypatch)
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / beta**2, beta, inactive)
    assert grouped == [] and np.array_equal(out.mat, ref.mat)


def test_invert_with_local_kernel_and_sum_prefers_the_pair_groups_to_the_permuted_factorization(rng, monkeypatch):
    """A layer-swapped slice whose pairs form groups takes the elimination over them, not ?sytrf on M P."""
    monkeypatch.setattr(four_point, "_PERMUTED_ROWS_PER_PAIR", 0)
    monkeypatch.setattr(four_point, "_GROUPED_ROWS_PER_PAIR", 0)
    beta = config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _layer_swap_inputs(rng, 4)
    permuted, grouped = _spy_refined_solves(monkeypatch), _spy_grouped_solves(monkeypatch)
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(
        gamma, u_r, 1.0 / beta**2, beta, inactive, orbital_involution=_LAYER_SWAP
    )
    taken = (list(permuted), list(grouped))
    ref = _complex128_sum_reference(gamma, chi0, u_r, inactive, beta, monkeypatch)
    assert taken == ([], [2] * 4) and np.allclose(out.mat, ref, rtol=0, atol=ten_times_the_floor(ref, np.complex64))


@pytest.mark.parametrize("mode", ["rhs", "slice_rhs"])
def test_invert_with_local_kernel_with_right_hand_sides_never_eliminates_over_pair_groups(rng, monkeypatch, mode):
    """With given or per-slice right-hand sides every slice keeps the dense solve and its bits."""
    beta = config.sys.beta = np.float64(8.0)
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, 4, niv=4, two_atoms=True)
    _split_pair_groups(gamma, u_r)
    shape, meta = chi0.current_shape, (SpinChannel.NONE, (3, 1, 1), 1, 1, False, True, True)
    mixer = FourPoint(rng.standard_normal(shape) + 1j * rng.standard_normal(shape), *meta)
    kernel = (gamma, u_r, 1.0 / beta**2, beta, inactive)
    total = chi0.invert_with_local_kernel_and_sum_over_last_vn(*kernel)

    def slice_rhs(i: int, w: int, slice_total: FourPoint) -> list[FourPoint]:
        """The member mixer @ total, from the slice's sum."""
        return [mixer.take_q_index_slice(i, i + 1, copy=False).take_wn_slice(w, w + 1, copy=False) @ slice_total]

    def solutions() -> list[FourPoint]:
        """The solutions for the right-hand side mixer @ total, in one pass or fused with the sum."""
        if mode == "rhs":
            return chi0.invert_with_local_kernel_and_sum_over_last_vn(*kernel, rhs=[mixer @ total])
        return chi0.invert_with_local_kernel_and_sum_over_last_vn(*kernel, slice_rhs=slice_rhs)[1]

    dense = solutions()
    monkeypatch.setattr(four_point, "_GROUPED_ROWS_PER_PAIR", 0)
    grouped = _spy_grouped_solves(monkeypatch)
    out = solutions()
    assert grouped == [] and len(out) == 1 and np.array_equal(out[0].mat, dense[0].mat)


def test_invert_with_local_kernel_band_and_whole_box_solves_never_eliminate_over_pair_groups(rng, monkeypatch):
    """The band solve and the whole-box inverse read the filled buffer: none of their slices takes the elimination."""
    monkeypatch.setattr(four_point, "_GROUPED_ROWS_PER_PAIR", 0)
    config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, 4, niv=4, two_atoms=True)
    _split_pair_groups(gamma, u_r)
    grouped = _spy_grouped_solves(monkeypatch)
    chi0.invert_with_local_kernel_on_anti_diagonal(gamma, u_r, 1.0 / 64.0, 8.0, 2, 0, inactive)
    chi0.invert_with_local_kernel(gamma, u_r, 1.0 / 64.0)
    assert grouped == []


def test_invert_with_local_kernel_and_sum_eliminates_over_pair_groups_inside_the_factorization_buffer(rng, monkeypatch):
    """With every pair solved, the elimination holds no more than the two compound slices of the dense solve."""
    config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, 2, niv=64, nq=2, nw=1)
    _split_pair_groups(gamma, u_r)
    grouped = _spy_grouped_solves(monkeypatch)
    slice_bytes = (2 * 2 * 128) ** 2 * np.dtype(np.complex64).itemsize
    tracemalloc.start()
    out = chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / 8.0**2, 8.0, inactive)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert inactive.size == 0 and grouped == [2]
    assert 2 * slice_bytes < peak - out.mat.nbytes < 2.5 * slice_bytes
    assert peak - out.mat.nbytes <= memory_estimator._chiq_aux_transient(2 * 2 * 128, 2)


_RUN_SETS = ([(0, 1, 3), (1, 0, 2)], [], [(0, 0, 1), (1, 2, 3), (2, 0, 3)])


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("case", ["one band", "inactive pairs", "grouped", "permuted"])
def test_summed_solve_over_runs_matches_whole_solve(rng, monkeypatch, dtype, case):
    """Three disjoint run sets solved into one array touch only their slices and give the whole solve's bits."""
    monkeypatch.setattr(npb, "DTYPE", dtype)
    monkeypatch.setattr(four_point, "_PERMUTED_ROWS_PER_PAIR", 0)
    beta = config.sys.beta = np.float64(8.0)
    if case == "permuted":
        gamma, chi0, u_r, inactive = _layer_swap_inputs(rng, 4, nq=3, nw=3)
    else:
        o = 1 if case == "one band" else 4
        gamma, chi0, u_r, inactive = _kernel_inputs(rng, o, niv=24 if case == "grouped" else 3, two_atoms=o == 4)
    if case == "grouped":
        _split_pair_groups(gamma, u_r)
    kernel, involution = (gamma, u_r, 1.0 / beta**2, beta, inactive), _LAYER_SWAP if case == "permuted" else None
    whole = chi0.invert_with_local_kernel_and_sum_over_last_vn(*kernel, orbital_involution=involution)
    grouped, permuted = _spy_grouped_solves(monkeypatch), _spy_refined_solves(monkeypatch)
    out, untouched = np.full_like(whole.mat, np.nan), []
    for runs in _RUN_SETS:
        chi0.invert_with_local_kernel_and_sum_over_last_vn(*kernel, orbital_involution=involution, runs=runs, out=out)
        untouched.append(int(np.isnan(out[:, 0, 0, 0, 0, :, 0]).sum()))
    paths = {"grouped": (4, 0), "permuted": (0, 9)}.get(case, (0, 0)) if dtype == np.complex64 else (0, 0)
    assert untouched == [5, 5, 0] and (len(grouped), len(permuted)) == paths
    assert np.array_equal(out, whole.mat)


@pytest.mark.parametrize("given", ["rhs", "slice_rhs", "runs alone", "out alone"])
def test_summed_solve_rejects_runs_with_right_hand_sides(rng, given):
    """Runs with rhs or slice_rhs, and runs or out without the other, raise a ValueError."""
    config.sys.beta = 8.0
    gamma, chi0, u_r, _ = _kernel_inputs(rng, 1)
    runs, out = [(0, 0, 3)], np.empty_like(chi0.mat)
    options = {
        "rhs": {"runs": runs, "out": out, "rhs": [chi0]},
        "slice_rhs": {"runs": runs, "out": out, "slice_rhs": lambda i, w, total: []},
        "runs alone": {"runs": runs},
        "out alone": {"out": out},
    }[given]
    with pytest.raises(ValueError):
        chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / 64.0, 8.0, **options)


def _band_and_first_sum_reference(fp: FourPoint, niv_band: int, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """The full inverse of every half-range slice, kept on the anti-diagonal of the box, and its first-frequency sum."""
    half = deepcopy(fp).to_half_niw_range()
    o, vn, nb2 = half.n_bands, 2 * half.niv, 2 * niv_band
    off = half.niv - niv_band
    n_q, n_w = half.current_shape[0], half.current_shape[-3]
    band = np.zeros((n_q, o, o, o, o, n_w, nb2, nb2), dtype=complex)
    first = np.zeros((n_q, o, o, o, o, n_w, nb2), dtype=complex)
    for q in range(n_q):
        for w in range(n_w):
            c = half.mat[q, :, :, :, :, w].transpose(0, 1, 4, 3, 2, 5).reshape(o * o * vn, o * o * vn)
            x = np.linalg.inv(c.astype(np.complex128)).reshape(o, o, vn, o, o, vn).transpose(0, 1, 4, 3, 2, 5)
            p2 = np.arange(w, nb2)
            band[q, :, :, :, :, w][..., nb2 - 1 + w - p2, p2] = x[..., off + nb2 - 1 + w - p2, off + p2]
            first[q, :, :, :, :, w] = x.sum(axis=-2)[..., off : off + nb2] / beta
    return band, first


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("o", [1, 2, 3])
def test_invert_on_anti_diagonal_matches_the_full_inverse_on_the_band(rng, monkeypatch, o, symmetric):
    """The band of the inverse and its first-frequency sum equal those of the full inverse, zero off the band."""
    monkeypatch.setattr(npb, "DTYPE", np.complex128)
    fp = _random_compound_fourpoint(rng, o, symmetric, niv=4, nq_tot=2, niw=3)
    band, first = deepcopy(fp).invert_on_anti_diagonal(2, 0, 8.0)
    ref_band, ref_first = _band_and_first_sum_reference(fp, 2, 8.0)
    assert band.mat.shape == ref_band.shape and first.mat.shape == ref_first.shape
    assert np.allclose(band.mat, ref_band, atol=1e-12) and np.allclose(first.mat, ref_first, atol=1e-12)


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("dtype, atol", [(np.complex64, 1e-5), (np.complex128, 1e-12)])
def test_invert_on_anti_diagonal_eliminating_the_pairs_without_vertex_matches_the_full_inverse(
    rng, monkeypatch, symmetric, dtype, atol
):
    """Eliminating the inter-atom pairs reproduces the band and the first-frequency sum of the full inverse."""
    monkeypatch.setattr(npb, "DTYPE", dtype)
    fp, inactive = _two_atom_compound_fourpoint(rng, symmetric)
    band, first = deepcopy(fp).invert_on_anti_diagonal(2, 0, 8.0, inactive)
    ref_band, ref_first = _band_and_first_sum_reference(fp, 2, 8.0)
    assert np.allclose(band.mat, ref_band, atol=atol) and np.allclose(first.mat, ref_first, atol=atol)


def _near_singular_eliminated_block(chi0: FourPoint, inactive: np.ndarray, q: int, w: int) -> None:
    """Shrinks a singular value of slice (q, w)'s eliminated block at one frequency by 1e-6; the slice stays regular."""
    o, v = chi0.n_bands, chi0.niv
    active = np.setdiff1d(np.arange(o * o), inactive)
    block = chi0.mat[q, :, :, :, :, w, v].transpose(0, 1, 3, 2).reshape(o * o, o * o).astype(complex)
    block[active, inactive] += 20.0
    block[inactive, active] += 20.0
    left, s, right = np.linalg.svd(block[np.ix_(inactive, inactive)])
    block[np.ix_(inactive, inactive)] -= (1 - 1e-6) * s[-1] * np.outer(left[:, -1], right[-1])
    chi0.mat[q, :, :, :, :, w, v] = block.reshape(o, o, o, o).transpose(0, 1, 3, 2)


@pytest.mark.parametrize("assembled", [False, True])
def test_band_solve_with_a_near_singular_eliminated_block_matches_complex128(rng, assembled):
    """A complex64 slice that is regular while its eliminated block is near-singular gets the complex128 band."""
    beta = config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, 4, two_atoms=True)
    _near_singular_eliminated_block(chi0, inactive, 1, 1)
    matrix = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma, chi0, u_r)
    ref_band, ref_first = _band_and_first_sum_reference(matrix, 2, beta)
    if assembled:
        band, first = matrix.invert_on_anti_diagonal(2, 0, beta, inactive)
    else:
        band, first = chi0.invert_with_local_kernel_on_anti_diagonal(gamma, u_r, 1.0 / beta**2, beta, 2, 0, inactive)
    assert band.mat.dtype == np.complex64 and inactive.size == 8
    assert np.allclose(band.mat, ref_band, rtol=0, atol=ten_times_the_floor(ref_band, np.complex64))
    assert np.allclose(first.mat, ref_first, rtol=0, atol=ten_times_the_floor(ref_first, np.complex64))


@pytest.mark.parametrize("assembled", [False, True])
def test_summed_solve_with_a_near_singular_eliminated_block_matches_complex128(rng, monkeypatch, assembled):
    """A complex64 slice that is regular while its eliminated block is near-singular gets the complex128 sum."""
    beta = config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, 4, two_atoms=True)
    _near_singular_eliminated_block(chi0, inactive, 1, 1)
    if assembled:
        matrix = sde_kernels.create_inverse_auxiliary_chi_r_q(gamma, chi0, u_r)
        out = matrix.invert_and_sum_over_last_vn_v2(beta, inactive)
    else:
        out = chi0.invert_with_local_kernel_and_sum_over_last_vn(gamma, u_r, 1.0 / beta**2, beta, inactive)
    ref = _complex128_sum_reference(gamma, chi0, u_r, None, beta, monkeypatch)
    assert out.mat.dtype == np.complex64 and inactive.size == 8
    assert np.allclose(out.mat, ref, rtol=0, atol=ten_times_the_floor(ref, np.complex64))


@pytest.mark.parametrize("mode", ["band", "sum", "rhs", "slice_rhs", "runs"])
def test_only_a_slice_with_a_near_singular_eliminated_block_is_solved_without_the_elimination(rng, mode):
    """The slice with the near-singular eliminated block has the bits of the whole-slice solve, the others keep theirs."""
    beta = config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, 4, two_atoms=True)
    b = FourPoint(rng.standard_normal(chi0.current_shape) + 0.5j, SpinChannel.NONE, (3, 1, 1), 1, 1, False, True, True)

    def solve(pairs: np.ndarray | None) -> list[np.ndarray]:
        """The results of the mode's solve with the orbital pairs ``pairs`` eliminated, slices leading."""
        kernel = (gamma, u_r, 1.0 / beta**2, beta)
        if mode == "band":
            results = chi0.invert_with_local_kernel_on_anti_diagonal(*kernel, 2, 0, pairs)
        elif mode == "runs":
            results = [FourPoint(np.empty_like(chi0.mat), SpinChannel.NONE, (3, 1, 1), 1, 1, False, True, True)]
            runs = [(1, 0, 3), (0, 0, 3), (2, 0, 3)]
            chi0.invert_with_local_kernel_and_sum_over_last_vn(*kernel, pairs, runs=runs, out=results[0].mat)
        else:
            options = {"sum": {}, "rhs": {"rhs": [b]}, "slice_rhs": {"slice_rhs": lambda i, w, total: [total]}}[mode]
            results = chi0.invert_with_local_kernel_and_sum_over_last_vn(*kernel, pairs, **options)
            results = [results] if mode == "sum" else [results[0]] + results[1] if mode == "slice_rhs" else results
        return [np.moveaxis(result.mat, 5, 1) for result in results]

    eliminated = solve(inactive)
    _near_singular_eliminated_block(chi0, inactive, 1, 1)
    whole, out = solve(None), solve(inactive)
    hit = np.zeros((3, 3), dtype=bool)
    hit[1, 1] = True
    assert len(out) == {"band": 2, "slice_rhs": 2}.get(mode, 1) and not np.array_equal(out[0][~hit], whole[0][~hit])
    assert all(np.array_equal(x[hit], ref[hit]) for x, ref in zip(out, whole))
    assert all(np.array_equal(x[~hit], ref[~hit]) for x, ref in zip(out, eliminated))


def test_invert_on_anti_diagonal_takes_no_lu_on_symmetric_and_half_size_ones_on_other_slices(rng, monkeypatch):
    """Symmetric slices need no LU at all; the others factorize only the two halves of the Schur reduction."""
    sizes = []
    real_lu = sp.linalg.lu_factor
    monkeypatch.setattr(sp.linalg, "lu_factor", lambda a, **kw: sizes.append(a.shape[0]) or real_lu(a, **kw))
    deepcopy(_random_compound_fourpoint(rng, 2, symmetric=True, niv=4)).invert_on_anti_diagonal(2, 1, 8.0)
    assert sizes == []
    deepcopy(_random_compound_fourpoint(rng, 2, symmetric=False, niv=4)).invert_on_anti_diagonal(2, 1, 8.0)
    assert sizes and max(sizes) == 2 * 2 * 4


def _mxcsr() -> int:
    """The MXCSR register of the calling thread, read through glibc on x86-64 Linux."""
    env = (ctypes.c_ubyte * 32)()
    ctypes.CDLL("libm.so.6").fegetenv(env)
    return int.from_bytes(bytes(env[28:32]), "little")


_ON_X86_64_LINUX = sys.platform.startswith("linux") and platform.machine() == "x86_64"
_FLUSH_BITS = 0x8040


@pytest.mark.skipif(not _ON_X86_64_LINUX, reason="the MXCSR register exists on x86-64 only")
def test_subnormals_flushed_zeroes_subnormal_products_inside_the_block_only():
    """Inside the block a float32 product below the normal range is exactly zero; outside it is subnormal."""
    tiny = np.full(8, 1e-20, dtype=np.float32)
    before = tiny * tiny
    with four_point._subnormals_flushed():
        inside, mode = tiny * tiny, _mxcsr()
    assert np.all(before > 0) and np.all(inside == 0) and np.array_equal(tiny * tiny, before)
    assert mode & _FLUSH_BITS == _FLUSH_BITS and _mxcsr() & _FLUSH_BITS == 0


@pytest.mark.skipif(not _ON_X86_64_LINUX, reason="the MXCSR register exists on x86-64 only")
def test_subnormals_flushed_restores_the_mode_when_the_block_raises():
    """An exception inside the block leaves the calling thread with its own floating-point mode."""
    with pytest.raises(ValueError):
        with four_point._subnormals_flushed():
            raise ValueError
    assert _mxcsr() & _FLUSH_BITS == 0


def test_subnormals_flushed_runs_the_block_unchanged_where_the_mode_cannot_be_set(monkeypatch):
    """Without glibc on x86-64 the block still runs, with its subnormal results as they are."""
    monkeypatch.setattr(four_point, "_LIBM", None)
    tiny = np.full(8, 1e-20, dtype=np.float32)
    with four_point._subnormals_flushed():
        inside = tiny * tiny
    assert np.all(inside > 0)


def _spy_modes(monkeypatch) -> list[int]:
    """Records the MXCSR register at the start of every slice solve (where the solvers split the orbital pairs)."""
    modes, real = [], four_point._split_pairs
    monkeypatch.setattr(four_point, "_split_pairs", lambda *a: modes.append(_mxcsr()) or real(*a))
    return modes


@pytest.mark.skipif(not _ON_X86_64_LINUX, reason="the MXCSR register exists on x86-64 only")
@pytest.mark.parametrize("symmetric", [True, False])
def test_slice_solvers_run_with_subnormals_flushed(rng, monkeypatch, symmetric):
    """The summed solve and the band solve flush subnormal numbers while they run, and only then."""
    fp = _random_compound_fourpoint(rng, 2, symmetric=symmetric, niv=4)
    modes = _spy_modes(monkeypatch)
    deepcopy(fp).invert_and_sum_over_last_vn_v2(8.0)
    deepcopy(fp).invert_on_anti_diagonal(2, 1, 8.0)
    assert len(modes) == 2 and all(mode & _FLUSH_BITS == _FLUSH_BITS for mode in modes)
    assert _mxcsr() & _FLUSH_BITS == 0


def _weakly_coupled_fourpoint(rng, coupling: float) -> FourPoint:
    """A complex-symmetric two-band FourPoint whose pairs (a, a) and (a, b != a) only ``coupling`` connects."""
    fp = _random_compound_fourpoint(rng, 2, symmetric=True, niv=8)
    same = np.eye(2, dtype=bool)
    fp.mat[:, same[:, :, None, None] != same[None, None, :, :]] *= coupling
    return fp


def test_invert_and_sum_v2_keeps_the_bits_of_symmetric_slices_whose_products_underflow(rng, monkeypatch):
    """Couplings of 1e-20 send ?sytrf into subnormal products; flushing them leaves the sum bit for bit."""
    fp = _weakly_coupled_fourpoint(rng, 1e-20)
    flushed = deepcopy(fp).invert_and_sum_over_last_vn_v2(8.0).mat
    monkeypatch.setattr(four_point, "_LIBM", None)
    assert np.array_equal(deepcopy(fp).invert_and_sum_over_last_vn_v2(8.0).mat, flushed)


def _assembled_window(gamma: LocalFourPoint, chi0: FourPoint, u_r: LocalInteraction, w_start: int) -> FourPoint:
    """The matrix of chi0's bosonic window [w_start, ...) assembled by the kernel step's builder."""
    half = gamma.copy().to_half_niw_range() if gamma.full_niw_range else gamma
    return sde_kernels.create_inverse_auxiliary_chi_r_q(half.take_wn_slice(w_start, half.current_shape[-3]), chi0, u_r)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("o, two_atoms", [(1, False), (2, False), (3, False), (4, True)])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("w_start", [0, 1])
def test_invert_with_local_kernel_on_anti_diagonal_is_the_assembled_band_solve_bit_for_bit(
    rng, monkeypatch, dtype, o, two_atoms, full, w_start
):
    """Each slice built from the per-w buffer gives invert_on_anti_diagonal's bits and decisions on the assembly."""
    monkeypatch.setattr(npb, "DTYPE", dtype)
    beta = config.sys.beta = np.float64(8.0)  # a NumPy float, as the DMFT file gives it: no operand may be promoted
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, o, niv=4, nw=4, full=full, two_atoms=two_atoms)
    chi0 = chi0.take_wn_slice(w_start, 4)
    lu_calls = MagicMock(side_effect=sp.linalg.lu_factor)
    monkeypatch.setattr(sp.linalg, "lu_factor", lu_calls)
    ref_band, ref_first = _assembled_window(gamma, chi0, u_r, w_start).invert_on_anti_diagonal(
        2, w_start, beta, inactive
    )
    ref_calls = lu_calls.call_count
    lu_calls.reset_mock()
    band, first = chi0.invert_with_local_kernel_on_anti_diagonal(gamma, u_r, 1.0 / beta**2, beta, 2, w_start, inactive)
    assert lu_calls.call_count == ref_calls and 0 < ref_calls < 2 * chi0.current_shape[0] * chi0.current_shape[-2]
    assert (
        band.mat.dtype == dtype and band.channel == first.channel == gamma.channel and (inactive.size > 0) == two_atoms
    )
    assert np.array_equal(band.mat, ref_band.mat) and np.array_equal(first.mat, ref_first.mat)


@pytest.mark.parametrize("o, two_atoms, niv", [(2, False, 33), (4, True, 17)])
def test_invert_with_local_kernel_on_anti_diagonal_symmetric_slices_need_only_the_lower_triangle(
    rng, monkeypatch, o, two_atoms, niv
):
    """NaN written above the diagonal of every buffer handed to ?sysv leaves the band and its sum bit-identical."""
    config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, o, niv=niv, nw=2, two_atoms=two_atoms)
    ref = chi0.invert_with_local_kernel_on_anti_diagonal(gamma, u_r, 1.0 / 8.0**2, 8.0, niv // 2, 0, inactive)
    real = sp.linalg.get_lapack_funcs

    def poisoned_sysv(names, dtype):
        sysv, lwork = real(names, dtype=dtype)
        return lambda a, *args, **kw: sysv(_nan_above_diagonal(a), *args, **kw), lwork

    monkeypatch.setattr(sp.linalg, "get_lapack_funcs", poisoned_sysv)
    out = chi0.invert_with_local_kernel_on_anti_diagonal(gamma, u_r, 1.0 / 8.0**2, 8.0, niv // 2, 0, inactive)
    assert all(np.array_equal(a.mat, b.mat) for a, b in zip(out, ref))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("o", [1, 2, 3])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("w_start", [0, 1])
def test_invert_with_local_kernel_is_the_assembled_whole_box_inverse_bit_for_bit(
    rng, monkeypatch, dtype, o, full, w_start
):
    """Each slice built from the per-w buffer and inverted alone gives FourPoint.invert's bits and layout."""
    monkeypatch.setattr(npb, "DTYPE", dtype)
    beta = config.sys.beta = np.float64(8.0)
    gamma, chi0, u_r, _ = _kernel_inputs(rng, o, niv=4, nw=4, full=full)
    chi0 = chi0.take_wn_slice(w_start, 4)
    ref = _assembled_window(gamma, chi0, u_r, w_start).invert(False)
    out = chi0.invert_with_local_kernel(gamma, u_r, 1.0 / beta**2, w_start)
    assert out.channel == gamma.channel and out.num_vn_dimensions == 2 and not out.full_niw_range
    assert out.mat.strides == ref.mat.strides and np.array_equal(out.mat, ref.mat)


def _compound_product_reference_q(mat1: np.ndarray, mat2: np.ndarray, notation: FrequencyNotation) -> np.ndarray:
    """Per-momentum compound-space matrix product of two full-index tensors in the given frequency notation."""
    nq_tot, o, n2 = mat1.shape[0], mat1.shape[1], mat1.shape[-1]
    dim = o * o * n2
    order = (0, 1, 4, 3, 2, 5) if notation == FrequencyNotation.PH else (0, 2, 4, 3, 1, 5)
    order_q = (0,) + tuple(i + 1 for i in order)
    compound_shape = (nq_tot,) + tuple(np.array(mat1.shape[1:])[list(order)])
    prod = np.transpose(mat1, order_q).reshape(nq_tot, dim, dim) @ np.transpose(mat2, order_q).reshape(nq_tot, dim, dim)
    return np.transpose(prod.reshape(compound_shape), np.argsort(order_q))


@pytest.mark.parametrize("notation", [FrequencyNotation.PH, FrequencyNotation.PP])
def test_matmul_propagates_frequency_notation_and_compound_pairing(notation):
    """Matmul contracts in the operands' compound notation and keeps self's notation (pp unravels via acbd)."""
    rng = np.random.default_rng(13)
    nq, o, niv = (2, 2, 1), 2, 3
    nq_tot = int(np.prod(nq))
    shape = (nq_tot, o, o, o, o, 1, 2 * niv, 2 * niv)
    mat1 = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    mat2 = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    x = FourPoint(mat1.copy(), SpinChannel.DENS, nq, 1, 2, True, True, True, notation)
    y = FourPoint(mat2.copy(), SpinChannel.DENS, nq, 1, 2, True, True, True, notation)
    z = x @ y
    ref = _compound_product_reference_q(
        mat1[:, :, :, :, :, 0].astype(np.complex64), mat2[:, :, :, :, :, 0].astype(np.complex64), notation
    )
    assert z.frequency_notation == notation
    assert np.allclose(z.mat[:, :, :, :, :, 0], ref, atol=1e-4)


@pytest.mark.parametrize("notation", [FrequencyNotation.PH, FrequencyNotation.PP])
def test_matmul_mixed_vn_respects_frequency_notation(notation):
    """The 2vn @ 1vn matmul contracts with the notation's pairing (1vn nu-diagonal) and keeps self's notation."""
    rng = np.random.default_rng(16)
    nq, o, niv = (2, 2, 1), 2, 3
    nq_tot = int(np.prod(nq))
    shape2 = (nq_tot, o, o, o, o, 1, 2 * niv, 2 * niv)
    shape1 = (nq_tot, o, o, o, o, 1, 2 * niv)
    mat2v = rng.standard_normal(shape2) + 1j * rng.standard_normal(shape2)
    mat1v = rng.standard_normal(shape1) + 1j * rng.standard_normal(shape1)
    x = FourPoint(mat2v.copy(), SpinChannel.DENS, nq, 1, 2, True, True, True, notation)
    y = FourPoint(mat1v.copy(), SpinChannel.DENS, nq, 1, 1, True, True, True, notation)
    z = x @ y
    y_diag = np.zeros(shape2, dtype=np.complex64)
    idx = np.arange(2 * niv)
    y_diag[..., idx, idx] = mat1v
    ref = _compound_product_reference_q(
        mat2v[:, :, :, :, :, 0].astype(np.complex64), y_diag[:, :, :, :, :, 0], notation
    )
    assert z.frequency_notation == notation
    assert z.num_vn_dimensions == 2
    assert np.allclose(z.mat[:, :, :, :, :, 0], ref, atol=1e-4)


@pytest.mark.parametrize("notation", [FrequencyNotation.PH, FrequencyNotation.PP])
def test_matmul_with_local_interaction_respects_frequency_notation(notation):
    """FourPoint @ LocalInteraction contracts the bare interaction with the notation's pairing, keeps 4pt notation."""
    rng = np.random.default_rng(17)
    nq, o, niv = (2, 2, 1), 2, 3
    nq_tot = int(np.prod(nq))
    shape = (nq_tot, o, o, o, o, 1, 2 * niv, 2 * niv)
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    umat = rng.standard_normal((o, o, o, o)) + 1j * rng.standard_normal((o, o, o, o))
    x = FourPoint(mat.copy(), SpinChannel.DENS, nq, 1, 2, True, True, True, notation)
    u = LocalInteraction(umat.copy())
    u_diag = np.zeros(shape, dtype=np.complex64)
    idx = np.arange(2 * niv)
    u_diag[..., idx, idx] = umat[None, :, :, :, :, None, None].astype(np.complex64)
    z = x @ u
    ref = _compound_product_reference_q(mat[:, :, :, :, :, 0].astype(np.complex64), u_diag[:, :, :, :, :, 0], notation)
    assert z.frequency_notation == notation
    assert np.allclose(z.mat[:, :, :, :, :, 0], ref, atol=1e-4)


def test_pow_pp_squares_in_pp_compound_space_without_explicit_identity():
    """fp ** 2 on a pp object squares in pp compound space and keeps PP notation (identity via identity_like)."""
    rng = np.random.default_rng(20)
    nq, o, niv = (2, 2, 1), 2, 3
    nq_tot = int(np.prod(nq))
    shape = (nq_tot, o, o, o, o, 1, 2 * niv, 2 * niv)
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    fp = FourPoint(mat.copy(), SpinChannel.DENS, nq, 1, 2, True, True, True, FrequencyNotation.PP)
    result = fp**2
    mat64 = mat[:, :, :, :, :, 0].astype(np.complex64)
    ref = _compound_product_reference_q(mat64, mat64, FrequencyNotation.PP)
    assert result.frequency_notation == FrequencyNotation.PP
    assert np.allclose(result.mat[:, :, :, :, :, 0], ref, atol=1e-4)


def test_map_to_full_bz_unfolds_into_the_given_buffer(rng):
    """map_to_full_bz forwards out=, so the unfolded vertex lives in the caller's buffer."""
    grid = bz.KGrid(nk=(4, 4, 1), symmetries=bz.two_dimensional_square_symmetries())
    shape = (grid.nk_irr, 2, 2, 2, 2, 3)
    mat = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    out = np.empty((grid.nk_tot, *shape[1:]), dtype=np.complex64)
    unfolded = FourPoint(mat, SpinChannel.NONE, grid.nk, 1, 0, False, True, True).map_to_full_bz(grid, out=out)
    assert np.shares_memory(unfolded.mat, out) and np.array_equal(out, mat[grid.irrk_inv.ravel()])


def test_take_wn_slice_view_adds_in_place_into_the_bosonic_window_of_the_parent():
    """A bosonic window view of a compressed FourPoint, taken without a copy, accumulates in place into its parent."""
    nq, nb, n_w, niv = 3, 2, 4, 2
    part = np.random.default_rng(5).standard_normal((nq, nb, nb, nb, nb, 2, 2 * niv)).astype(np.complex64)
    parent = FourPoint(
        np.zeros((nq, nb, nb, nb, nb, n_w, 2 * niv), dtype=np.complex64),
        SpinChannel.NONE,
        (nq, 1, 1),
        1,
        1,
        full_niw_range=False,
        has_compressed_q_dimension=True,
    )
    other = FourPoint(part, SpinChannel.NONE, (nq, 1, 1), 1, 1, full_niw_range=False, has_compressed_q_dimension=True)

    parent.take_wn_slice(1, 3, copy=False).add(other, copy=False)

    assert np.array_equal(parent.mat[..., 1:3, :], part)
    assert not np.any(parent.mat[..., [0, 3], :])


@pytest.mark.parametrize("copy", [True, False])
@pytest.mark.parametrize("left", [True, False])
@pytest.mark.parametrize("num_vn", [0, 1])
@pytest.mark.parametrize("local", [True, False])
def test_matmul_per_wn_gives_every_bosonic_window_its_window_of_the_whole_product(local, num_vn, left, copy):
    """With per_wn an interaction product of a bosonic window is that window of the whole product, in place too."""
    rng = np.random.default_rng(5)
    nq, o, n_w = 3, 2, 7
    shape = (nq, o, o, o, o, n_w) + (12,) * num_vn
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    u_shape = (o,) * 4 if local else (nq,) + (o,) * 4
    u_mat = rng.standard_normal(u_shape) + 1j * rng.standard_normal(u_shape)
    u = LocalInteraction(u_mat) if local else Interaction(u_mat, SpinChannel.NONE, (nq, 1, 1), True)

    def product(w0: int, w1: int, per_wn: bool) -> np.ndarray:
        """The product of a fresh object holding the bosonic window [w0, w1), written over it unless copy."""
        window = np.take(mat, np.arange(w0, w1), axis=5)
        x = FourPoint(window, SpinChannel.DENS, (nq, 1, 1), 1, num_vn, False, True, True)
        return x.matmul(u, left, copy, per_wn=per_wn).mat

    whole = product(0, n_w, True)
    bounds = [(w0, min(n_w, w0 + width)) for width in (1, 3) for w0 in range(0, n_w, width)]
    windows = [(product(w0, w1, True), np.take(whole, np.arange(w0, w1), axis=5)) for w0, w1 in bounds]
    assert all(np.allclose(p, w, rtol=0, atol=ten_times_the_floor(whole)) for p, w in windows)
    assert np.allclose(whole, product(0, n_w, False), atol=1e-5 * np.abs(whole).max())


@pytest.mark.parametrize("left", [True, False])
@pytest.mark.parametrize("num_vn", [0, 1])
def test_matmul_per_wn_with_a_momentum_dependent_interaction_gives_every_momentum_its_row_of_the_whole(num_vn, left):
    """With per_wn and a momentum-dependent interaction one momentum's product is that row of the whole product."""
    rng = np.random.default_rng(6)
    nq, o, n_w = 3, 2, 4
    shape = (nq, o, o, o, o, n_w) + (12,) * num_vn
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    x = FourPoint(mat, SpinChannel.DENS, (nq, 1, 1), 1, num_vn, False, True, True)
    u_mat = rng.standard_normal((nq,) + (o,) * 4) + 1j * rng.standard_normal((nq,) + (o,) * 4)
    u = Interaction(u_mat, SpinChannel.NONE, (nq, 1, 1), True)

    whole = x.matmul(u, left_hand_side=left, per_wn=True).mat
    rows = [
        x.take_q_index_slice(q, q + 1).matmul(u.take_q_index_slice(q, q + 1), left_hand_side=left, per_wn=True).mat
        for q in range(nq)
    ]

    atol = ten_times_the_floor(whole)
    assert all(np.allclose(row, whole[q : q + 1], rtol=0, atol=atol) for q, row in enumerate(rows))


def _spy_factorizations_of_slices(monkeypatch) -> list[bool]:
    """Records the symmetry decision of every factorization, solved once or several times, in call order."""
    flags, real = [], four_point._factorization
    monkeypatch.setattr(four_point, "_factorization", lambda buf, sym: flags.append(bool(sym)) or real(buf, sym))
    return flags


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("o, two_atoms", [(1, False), (2, False), (4, True)])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("nq, members", [(1, 2), (3, 1), (3, 0)])
def test_invert_with_local_kernel_and_slice_rhs_matches_a_sum_and_an_rhs_pass(
    rng, monkeypatch, dtype, o, two_atoms, full, nq, members
):
    """Per-slice right-hand sides built from the slice's sum solve against its one factorization as two passes do."""
    monkeypatch.setattr(npb, "DTYPE", dtype)
    beta = config.sys.beta = np.float64(8.0)
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, o, nq=nq, full=full, two_atoms=two_atoms)
    shape, meta = chi0.current_shape, (SpinChannel.NONE, (nq, 1, 1), 1, 1, False, True, True)
    mixer = FourPoint(rng.standard_normal(shape) + 1j * rng.standard_normal(shape), *meta)
    kernel, calls = (gamma, u_r, 1.0 / beta**2, beta, inactive), []

    def slice_rhs(i: int, w: int, total: FourPoint) -> list[FourPoint]:
        """The members mixer @ total and its double, from the slice's sum."""
        calls.append((i, w, total.current_shape))
        b = mixer.take_q_index_slice(i, i + 1, copy=False).take_wn_slice(w, w + 1, copy=False) @ total
        return [b, b.scale(2.0, copy=True)][:members]

    total = chi0.invert_with_local_kernel_and_sum_over_last_vn(*kernel)
    rhs = [mixer @ total, (mixer @ total).scale(2.0)][:members]
    two_pass = chi0.invert_with_local_kernel_and_sum_over_last_vn(*kernel, rhs=rhs) if rhs else []
    flags = _spy_factorizations_of_slices(monkeypatch)
    fused, solved = chi0.invert_with_local_kernel_and_sum_over_last_vn(*kernel, slice_rhs=slice_rhs)

    assert calls == [(i, w, (1, o, o, o, o, 1, 6)) for w in range(3) for i in range(nq)] and len(flags) == 3 * nq
    assert fused.mat.dtype == dtype and fused.channel == gamma.channel
    assert np.allclose(fused.mat, total.mat, rtol=0, atol=ten_times_the_floor(total.mat))
    assert len(solved) == members
    assert all(np.allclose(s.mat, r.mat, rtol=0, atol=ten_times_the_floor(r.mat)) for s, r in zip(solved, two_pass))


def test_invert_with_local_kernel_and_slice_rhs_without_momenta_calls_nothing(rng):
    """A rank without momenta factorizes no slice, never calls the hook and returns the empty sum and no solutions."""
    config.sys.beta = 8.0
    gamma, chi0, u_r, _ = _kernel_inputs(rng, 2, nq=0)
    total, solved = chi0.invert_with_local_kernel_and_sum_over_last_vn(
        gamma, u_r, 1.0 / 8.0**2, 8.0, slice_rhs=MagicMock(side_effect=AssertionError)
    )
    assert total.mat.shape == (0, 2, 2, 2, 2, 3, 6) and solved == []


def test_invert_with_local_kernel_and_slice_rhs_sweeps_the_heap_once_per_call(rng, monkeypatch):
    """The per-slice objects of the hook are released without a garbage-collector sweep each: one sweep per call."""
    config.sys.beta = 8.0
    gamma, chi0, u_r, _ = _kernel_inputs(rng, 2)
    sweeps = []
    monkeypatch.setattr(npb.gc, "collect", lambda *args: sweeps.append(1) or 0)
    result = chi0.invert_with_local_kernel_and_sum_over_last_vn(
        gamma, u_r, 1.0 / 8.0**2, 8.0, slice_rhs=lambda i, w, total: [total.scale(2.0, copy=True)]
    )
    assert len(sweeps) == 1 and len(result[1]) == 1


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("copy", [True, False])
@pytest.mark.parametrize("left", [True, False])
@pytest.mark.parametrize("o, num_vn, local", [(2, 0, False), (2, 1, True), (2, 1, False), (2, 2, True), (1, 1, False)])
def test_matmul_per_wn_is_every_bosonic_frequency_multiplied_on_its_own(
    monkeypatch, dtype, copy, left, o, num_vn, local
):
    """With per_wn every frequency of an interaction product has the bits of its own single-frequency product."""
    monkeypatch.setattr(npb, "DTYPE", dtype)
    rng = np.random.default_rng(8)
    nq, n_w = 3, 5
    shape = (nq, o, o, o, o, n_w) + (6,) * num_vn
    mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    u_mat = rng.standard_normal((o,) * 4 if local else (nq,) + (o,) * 4) + 0.5j
    u = LocalInteraction(u_mat) if local else Interaction(u_mat, SpinChannel.NONE, (nq, 1, 1), True)

    def product(w: np.ndarray, per_wn: bool) -> np.ndarray:
        """The product of the frequencies ``w`` of ``mat``."""
        x = FourPoint(np.take(mat, w, axis=5), SpinChannel.DENS, (nq, 1, 1), 1, num_vn, False, True, True)
        return x.matmul(u, left, copy, per_wn=per_wn).mat

    whole = product(np.arange(n_w), True)
    assert whole.dtype == dtype
    assert all(np.array_equal(np.take(whole, [w], axis=5), product(np.array([w]), False)) for w in range(n_w))


@pytest.mark.parametrize("two_atoms", [False, True])
def test_invert_with_local_kernel_without_slice_rhs_solves_each_slice_in_one_call(rng, two_atoms, monkeypatch):
    """Without a per-slice hook every slice is factorized and solved in one call; the hook's factorization is unused."""
    config.sys.beta = 8.0
    gamma, chi0, u_r, inactive = _kernel_inputs(rng, 4 if two_atoms else 2, two_atoms=two_atoms)
    rhs = FourPoint(rng.standard_normal(chi0.current_shape) + 0j, SpinChannel.NONE, (3, 1, 1), 1, 1, False, True, True)

    def factorization(buf, symmetric):
        raise AssertionError("the hook's factorization runs without a hook")

    monkeypatch.setattr(four_point, "_factorization", factorization)
    kernel = (gamma, u_r, 1.0 / 8.0**2, 8.0, inactive)
    summed = chi0.invert_with_local_kernel_and_sum_over_last_vn(*kernel)
    (solved,) = chi0.invert_with_local_kernel_and_sum_over_last_vn(*kernel, [rhs])
    assert summed.mat.shape == solved.mat.shape == chi0.current_shape
