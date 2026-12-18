# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems

import itertools
import os
from unittest.mock import MagicMock

import numpy as np
import pytest

import dgamore.local_n_point as local_n_point
from dgamore.local_n_point import LocalNPoint
from tests.conftest import traced_peak

# captured at import time, before the autouse fixtures replace them with no-ops
_real_np_save, _real_flush_and_drop = np.save, local_n_point.flush_and_drop
_real_save_strided = local_n_point.save_strided


def test_initializes_with_valid_parameters():
    """LocalNPoint initializes with valid dimension parameters and full ranges."""
    mat = np.zeros((4, 4))
    obj = LocalNPoint(mat, 2, 1, 1)
    assert obj.num_orbital_dimensions == 2
    assert obj.num_wn_dimensions == 1
    assert obj.num_vn_dimensions == 1
    assert obj.full_niw_range is True
    assert obj.full_niv_range is True


def test_raises_error_for_invalid_orbital_dimensions():
    """LocalNPoint rejects an invalid number of orbital dimensions."""
    mat = np.zeros((4, 4))
    with pytest.raises(AssertionError):
        LocalNPoint(mat, 3, 1, 1)


def test_raises_error_for_invalid_fermionic_dimensions():
    """LocalNPoint rejects an invalid number of fermionic dimensions."""
    mat = np.zeros((4, 4))
    with pytest.raises(AssertionError):
        LocalNPoint(mat, 2, 1, 3)


def test_raises_error_for_invalid_bosonic_dimensions():
    """LocalNPoint rejects an invalid number of bosonic dimensions."""
    mat = np.zeros((4, 4))
    with pytest.raises(AssertionError):
        LocalNPoint(mat, 2, 2, 1)


def test_initializes_with_partial_frequency_ranges():
    """LocalNPoint initializes with half bosonic and fermionic ranges."""
    mat = np.zeros((4, 4))
    obj = LocalNPoint(mat, 4, 0, 2, full_niw_range=False, full_niv_range=False)
    assert obj.full_niw_range is False
    assert obj.full_niv_range is False


def test_returns_correct_number_of_bands_for_higher_dimensional_matrix():
    """n_bands is read from the orbital axes of a higher-dimensional matrix."""
    mat = np.zeros((4, 4, 9, 10, 10))
    obj = LocalNPoint(mat, 2, 1, 2)
    assert obj.n_bands == 4


def test_returns_zero_bosonic_frequencies_when_no_wn_dimensions():
    """niw is zero when there are no bosonic-frequency dimensions."""
    mat = np.zeros((4, 4))
    obj = LocalNPoint(mat, 2, 0, 1)
    assert obj.niw == 0


def test_calculates_correct_bosonic_frequencies_with_full_range():
    """niw is computed correctly for a full bosonic range."""
    mat = np.zeros((4, 5, 10))
    obj = LocalNPoint(mat, 2, 1, 1, full_niw_range=True)
    assert obj.niw == 2


def test_calculates_correct_bosonic_frequencies_with_half_range():
    """niw is computed correctly for a half bosonic range: four slices hold w = 0, ..., 3."""
    mat = np.zeros((4, 4, 10))
    obj = LocalNPoint(mat, 2, 1, 1, full_niw_range=False)
    assert obj.niw == 3


def test_returns_zero_fermionic_frequencies_when_no_vn_dimensions():
    """niv is zero when there are no fermionic-frequency dimensions."""
    mat = np.zeros((4, 4))
    obj = LocalNPoint(mat, 2, 1, 0)
    assert obj.niv == 0


def test_calculates_correct_fermionic_frequencies_with_full_range():
    """niv is computed correctly for a full fermionic range."""
    mat = np.zeros((4, 4, 10))
    obj = LocalNPoint(mat, 2, 1, 1, full_niv_range=True)
    assert obj.niv == 5


def test_calculates_correct_fermionic_frequencies_with_half_range():
    """niv is computed correctly for a half fermionic range."""
    mat = np.zeros((4, 4, 10))
    obj = LocalNPoint(mat, 2, 1, 1, full_niv_range=False)
    assert obj.niv == 5


def test_raises_error_when_cutting_bosonic_frequencies_with_no_wn_dimensions():
    """cut_niw raises when there are no bosonic-frequency dimensions."""
    mat = np.zeros((4, 4))
    obj = LocalNPoint(mat, 2, 0, 1)
    with pytest.raises(ValueError):
        obj.cut_niw(1)


def test_does_not_raise_error_when_cutting_more_bosonic_frequencies_than_available():
    """cut_niw is a no-op when asked to cut more bosonic frequencies than available."""
    mat = np.zeros((4, 4, 10, 10))
    obj = LocalNPoint(mat, 2, 1, 1)
    res = obj.cut_niw(6)
    assert res is obj


def test_cuts_bosonic_frequencies_correctly_with_full_range():
    """cut_niw trims the bosonic axis for a full range."""
    mat = np.zeros((4, 4, 10))
    obj = LocalNPoint(mat, 2, 1, 1, full_niw_range=True)
    result = obj.cut_niw(2)
    assert result.mat.shape[-3] == 4


def test_cuts_bosonic_frequencies_correctly_with_half_range():
    """cut_niw trims the bosonic axis for a half range."""
    mat = np.zeros((4, 4, 10))
    obj = LocalNPoint(mat, 2, 1, 1, full_niw_range=False)
    result = obj.cut_niw(2)
    assert result.mat.shape[-3] == 4


def test_preserves_matrix_shape_when_cutting_with_no_vn_dimensions():
    """cut_niw preserves the shape when there are no fermionic dimensions."""
    mat = np.zeros((4, 4, 10))
    obj = LocalNPoint(mat, 2, 1, 0)
    result = obj.cut_niw(2)
    assert result.mat.shape == (4, 4, 5)


def test_raises_error_when_cutting_fermionic_frequencies_with_no_vn_dimensions():
    """cut_niv raises when there are no fermionic-frequency dimensions."""
    mat = np.zeros((4, 4))
    obj = LocalNPoint(mat, 2, 1, 0)
    with pytest.raises(ValueError):
        obj.cut_niv(1)


def test_does_not_raise_error_when_cutting_more_fermionic_frequencies_than_available():
    """cut_niv is a no-op when asked to cut more fermionic frequencies than available."""
    mat = np.zeros((4, 4, 10, 10))
    obj = LocalNPoint(mat, 2, 1, 1)
    res = obj.cut_niv(6)
    assert res is obj


def test_cuts_fermionic_frequencies_correctly_with_full_range():
    """cut_niv trims both fermionic axes for a full range."""
    mat = np.zeros((4, 4, 10, 10))
    obj = LocalNPoint(mat, 2, 1, 2, full_niv_range=True)
    result = obj.cut_niv(3)
    assert result.mat.shape[-1] == 6
    assert result.mat.shape[-2] == 6


def test_cuts_fermionic_frequencies_correctly_with_half_range():
    """cut_niv trims the fermionic axis for a half range."""
    mat = np.zeros((4, 4, 10))
    obj = LocalNPoint(mat, 2, 1, 1, full_niv_range=False)
    result = obj.cut_niv(3)
    assert result.mat.shape[-1] == 3


def test_preserves_matrix_shape_when_cutting_with_no_wn_dimensions():
    """cut_niv preserves the shape when there are no bosonic dimensions."""
    mat = np.zeros((4, 4, 10))
    obj = LocalNPoint(mat, 2, 0, 1)
    result = obj.cut_niv(2)
    assert result.mat.shape == (4, 4, 4)


def test_does_not_raise_error_when_cutting_both_frequencies_with_invalid_bosonic_cut():
    """cut_niw_and_niv ignores an over-large bosonic cut but applies the fermionic one."""
    mat = np.zeros((4, 4, 10, 10))
    obj = LocalNPoint(mat, 2, 1, 1)
    res = obj.cut_niw_and_niv(6, 3)
    assert res.niv == 3
    assert res.niw == 5


def test_does_not_raise_error_when_cutting_both_frequencies_with_invalid_fermionic_cut():
    """cut_niw_and_niv ignores an over-large fermionic cut but applies the bosonic one."""
    mat = np.zeros((4, 4, 10, 10))
    obj = LocalNPoint(mat, 2, 1, 1)
    res = obj.cut_niw_and_niv(3, 6)
    assert res.niw == 3
    assert res.niv == 5


def test_cuts_both_frequencies_correctly_with_full_ranges():
    """cut_niw_and_niv trims both bosonic and fermionic axes for full ranges."""
    mat = np.zeros((4, 4, 10, 10))
    obj = LocalNPoint(mat, 2, 1, 2, full_niw_range=True, full_niv_range=True)
    result = obj.cut_niw_and_niv(2, 3)
    assert result.mat.shape[-3] == 4
    assert result.mat.shape[-1] == 6
    assert result.mat.shape[-2] == 6


def test_cuts_both_frequencies_correctly_with_half_ranges():
    """cut_niw_and_niv trims both axes for half ranges."""
    mat = np.zeros((1, 1, 1, 1, 5, 10, 10))
    obj = LocalNPoint(mat, 2, 1, 2, full_niw_range=False, full_niv_range=False)
    result = obj.cut_niw_and_niv(2, 3)
    assert result.mat.shape[-3] == 3
    assert result.mat.shape[-1] == 3
    assert result.mat.shape[-2] == 3


def test_raises_error_when_extending_with_no_fermionic_dimensions():
    """extend_vn_to_diagonal raises with no fermionic dimensions."""
    mat = np.zeros((4, 4))
    obj = LocalNPoint(mat, 2, 1, 0)
    with pytest.raises(ValueError):
        obj.extend_vn_to_diagonal()


def test_returns_self_when_extending_with_two_fermionic_dimensions():
    """extend_vn_to_diagonal returns self when already at two fermionic dimensions."""
    mat = np.zeros((4, 4, 4, 4, 4))
    obj = LocalNPoint(mat, 2, 1, 2)
    result = obj.extend_vn_to_diagonal()
    assert result is obj
    assert result.mat.shape == (4, 4, 4, 4, 4)


def test_extends_correctly_with_one_fermionic_dimension():
    """extend_vn_to_diagonal places the single fermionic axis on the diagonal of a new one."""
    mat = np.zeros((4, 4, 4, 4))
    obj = LocalNPoint(mat, 2, 1, 1)
    result = obj.extend_vn_to_diagonal()
    assert result is obj
    assert result.mat.shape == (4, 4, 4, 4, 4)
    assert np.allclose(result.mat[..., 0, 0], mat[..., 0], atol=1e-2)
    assert np.allclose(result.mat[..., 0, 1], 0, atol=1e-2)
    assert np.allclose(result.mat[..., 1, 0], 0, atol=1e-2)
    assert np.allclose(result.mat[..., 1, 1], mat[..., 1], atol=1e-2)
    assert np.allclose(result.mat[..., 2, 0], 0, atol=1e-2)
    assert np.allclose(result.mat[..., 0, 2], 0, atol=1e-2)
    assert np.allclose(result.mat[..., 2, 1], 0, atol=1e-2)
    assert np.allclose(result.mat[..., 1, 2], 0, atol=1e-2)
    assert np.allclose(result.mat[..., 2, 2], mat[..., 2], atol=1e-2)


def test_raises_error_when_taking_diagonal_with_no_fermionic_dimensions():
    """take_vn_diagonal raises with no fermionic dimensions."""
    mat = np.zeros((4, 4))
    obj = LocalNPoint(mat, 2, 1, 0)
    with pytest.raises(ValueError):
        obj.take_vn_diagonal()


def test_returns_self_when_taking_diagonal_with_one_fermionic_dimension():
    """take_vn_diagonal returns self when already at one fermionic dimension."""
    mat = np.zeros((4, 4, 4, 4))
    obj = LocalNPoint(mat, 2, 1, 1)
    result = obj.take_vn_diagonal()
    assert result is obj
    assert result.mat.shape == (4, 4, 4, 4)


def test_compresses_correctly_with_two_fermionic_dimensions():
    """take_vn_diagonal collapses two fermionic axes to their diagonal."""
    mat = np.zeros((4, 4, 4, 4, 4))
    for i in range(4):
        mat[..., i, i] = i + 1
    obj = LocalNPoint(mat, 2, 1, 2)
    result = obj.take_vn_diagonal()
    assert result is obj
    assert result.mat.shape == (4, 4, 4, 4)
    assert np.allclose(result.mat[..., 0], 1, atol=1e-2)
    assert np.allclose(result.mat[..., 1], 2, atol=1e-2)
    assert np.allclose(result.mat[..., 2], 3, atol=1e-2)
    assert np.allclose(result.mat[..., 3], 4, atol=1e-2)


def test_flips_matrix_along_valid_single_axis():
    """flip_frequency_axis flips a single valid axis."""
    mat = np.zeros((4, 4, 9, 10))
    obj = LocalNPoint(mat, 2, 1, 1)
    result = obj.flip_frequency_axis(axis=(-1,))
    assert np.allclose(result.mat, np.flip(mat, axis=-1), atol=1e-2)


def test_flips_matrix_along_valid_multiple_axes():
    """flip_frequency_axis flips multiple valid axes."""
    mat = np.zeros((4, 4, 9, 10))
    obj = LocalNPoint(mat, 2, 1, 1)
    result = obj.flip_frequency_axis(axis=(-2, -1))
    assert np.allclose(result.mat, np.flip(mat, axis=(-2, -1)), atol=1e-2)


def test_raises_error_when_flipping_with_no_frequency_dimensions():
    """flip_frequency_axis raises with no frequency dimensions."""
    mat = np.zeros((4, 4))
    obj = LocalNPoint(mat, 2, 0, 0)
    with pytest.raises(ValueError):
        obj.flip_frequency_axis(axis=(-1,))
        obj.flip_frequency_axis(axis=-1)


def test_raises_error_for_invalid_axis_outside_possible_range():
    """flip_frequency_axis raises for an axis outside the frequency range."""
    mat = np.zeros((4, 4, 9, 10))
    obj = LocalNPoint(mat, 2, 1, 1)
    with pytest.raises(ValueError):
        obj.flip_frequency_axis(axis=(-3,))
        obj.flip_frequency_axis(axis=-3)
        obj.flip_frequency_axis(axis=(-3, -2))


def test_handles_single_axis_as_integer():
    """flip_frequency_axis accepts a single axis given as an integer."""
    mat = np.zeros((4, 4, 9, 10))
    obj = LocalNPoint(mat, 2, 1, 1)
    result = obj.flip_frequency_axis(axis=-1)
    assert np.allclose(result.mat, np.flip(mat, axis=-1), atol=1e-2)


def test_aligns_frequency_dimensions_correctly_when_self_has_one_and_other_has_two_fermionic_dimensions():
    """_align_frequency_dimensions_for_operation extends self when it has fewer fermionic dimensions."""
    mat_self = np.zeros((4, 4, 4, 4))
    mat_other = np.zeros((4, 4, 4, 4, 4))
    obj_self = LocalNPoint(mat_self, 2, 1, 1)
    obj_other = LocalNPoint(mat_other, 2, 1, 2)
    result_other, self_extended, other_extended = obj_self._align_frequency_dimensions_for_operation(obj_other)
    assert self_extended is True
    assert other_extended is False
    assert obj_self.mat.shape == (4, 4, 4, 4, 4)
    assert obj_other.mat.shape == (4, 4, 4, 4, 4)
    assert result_other is obj_other


def test_aligns_frequency_dimensions_correctly_when_self_has_two_and_other_has_one_fermionic_dimensions():
    """_align_frequency_dimensions_for_operation extends the other when it has fewer fermionic dimensions."""
    mat_self = np.zeros((4, 4, 4, 4, 4))
    mat_other = np.zeros((4, 4, 4, 4))
    obj_self = LocalNPoint(mat_self, 2, 1, 2)
    obj_other = LocalNPoint(mat_other, 2, 1, 1)
    result_other, self_extended, other_extended = obj_self._align_frequency_dimensions_for_operation(obj_other)
    assert self_extended is False
    assert other_extended is True
    assert obj_self.mat.shape == (4, 4, 4, 4, 4)
    assert obj_other.mat.shape == (4, 4, 4, 4, 4)
    assert result_other.mat.shape == (4, 4, 4, 4, 4)


def test_does_not_extend_frequency_dimensions_when_both_have_two_fermionic_dimensions():
    """_align_frequency_dimensions_for_operation extends nothing when both have two fermionic dimensions."""
    mat_self = np.zeros((4, 4, 4, 4, 4))
    mat_other = np.zeros((4, 4, 4, 4, 4))
    obj_self = LocalNPoint(mat_self, 2, 1, 2)
    obj_other = LocalNPoint(mat_other, 2, 1, 2)
    result_other, self_extended, other_extended = obj_self._align_frequency_dimensions_for_operation(obj_other)
    assert self_extended is False
    assert other_extended is False
    assert obj_self.mat.shape == (4, 4, 4, 4, 4)
    assert result_other.mat.shape == (4, 4, 4, 4, 4)


def test_does_not_extend_frequency_dimensions_when_both_have_one_fermionic_dimension():
    """_align_frequency_dimensions_for_operation extends nothing when both have one fermionic dimension."""
    mat_self = np.zeros((4, 4, 4, 4))
    mat_other = np.zeros((4, 4, 4, 4))
    obj_self = LocalNPoint(mat_self, 2, 1, 1)
    obj_other = LocalNPoint(mat_other, 2, 1, 1)
    result_other, self_extended, other_extended = obj_self._align_frequency_dimensions_for_operation(obj_other)
    assert self_extended is False
    assert other_extended is False
    assert obj_self.mat.shape == (4, 4, 4, 4)
    assert result_other.mat.shape == (4, 4, 4, 4)


def test_returns_self_when_already_in_full_bosonic_range():
    """to_full_niw_range returns self when already in the full bosonic range."""
    mat = np.zeros((4, 4, 10))
    obj = LocalNPoint(mat, 2, 1, 1, full_niw_range=True)
    result = obj.to_full_niw_range()
    assert result is obj
    assert result.mat.shape == mat.shape


def test_converts_to_half_bosonic_range_correctly():
    """to_half_niw_range keeps the positive bosonic half."""
    mat = np.random.rand(4, 4, 21, 20) + 1j * np.random.rand(4, 4, 21, 20)
    obj = LocalNPoint(mat, 2, 1, 1, full_niw_range=True)
    result = obj.to_half_niw_range()
    assert result is obj
    assert result.mat.shape == (4, 4, 11, 20)
    assert np.allclose(result.mat, np.take(mat, np.arange(10, 21), axis=-2), atol=1e-2)


def test_returns_self_when_already_in_half_bosonic_range():
    """to_half_niw_range returns self when already in the half bosonic range."""
    mat = np.random.rand(4, 4, 11, 10)
    obj = LocalNPoint(mat, 2, 1, 1, full_niw_range=False)
    result = obj.to_half_niw_range()
    assert result is obj
    assert result.mat.shape == mat.shape


def test_swaps_two_fermionic_frequency_axes_correctly():
    """swap_fermionic_frequency_axes exchanges the two fermionic axes."""
    mat = np.zeros((2, 2, 2, 2, 5, 4, 4))
    random_1 = np.random.rand()
    random_2 = np.random.rand()
    mat[..., 0, 1] = random_1
    mat[..., 1, 0] = random_2
    obj = LocalNPoint(mat, 4, 1, 2)
    result = obj.swap_fermionic_frequency_axes()
    assert np.allclose(result.mat[..., 0, 1], random_2)
    assert np.allclose(result.mat[..., 1, 0], random_1)


@pytest.mark.parametrize("num_vn_dimensions", [0, 1])
def test_raises_error_when_swapping_with_less_than_two_fermionic_dimensions(num_vn_dimensions):
    """swap_fermionic_frequency_axes raises with fewer than two fermionic dimensions."""
    shape = (4, 4, 4, 4, 1) + (4,) * num_vn_dimensions
    mat = np.zeros(shape)
    obj = LocalNPoint(mat, 4, 1, num_vn_dimensions)
    with pytest.raises(ValueError):
        obj.swap_fermionic_frequency_axes()


def test_save_writes_the_file_then_syncs_it_and_drops_it_from_the_page_cache(monkeypatch, tmp_path):
    """save writes the half-range matrix, fsyncs the written file and advises the kernel to drop its pages."""
    monkeypatch.setattr(np, "save", _real_np_save)
    monkeypatch.setattr(local_n_point, "flush_and_drop", _real_flush_and_drop)
    synced, advised, real_fsync = [], [], os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real_fsync(fd)))
    monkeypatch.setattr(
        os,
        "posix_fadvise",
        lambda fd, offset, length, advice: advised.append((fd, offset, length, advice)),
        raising=False,
    )
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)

    mat = (np.arange(4 * 4 * 5 * 6) + 1j).reshape(4, 4, 5, 6).astype(np.complex64)
    LocalNPoint(mat, 2, 1, 1, full_niw_range=False).save(output_dir=str(tmp_path), name="dump")

    assert np.array_equal(np.load(tmp_path / "dump.npy"), mat)
    assert len(synced) == 1 and isinstance(synced[0], int)
    assert advised == [(synced[0], 0, 0, 4)]


@pytest.mark.parametrize("num_vn_dimensions, full_niv_range", [(1, True), (1, False), (2, True)])
def test_save_with_a_fermionic_cutoff_writes_the_cut_object(monkeypatch, tmp_path, num_vn_dimensions, full_niv_range):
    """save with niv_cut writes exactly the matrix of cut_niv and leaves the object itself uncut."""
    monkeypatch.setattr(np, "save", _real_np_save)
    shape = (2, 2, 3) + (8,) * num_vn_dimensions
    mat = (np.arange(np.prod(shape)) + 1j).reshape(shape).astype(np.complex64)
    obj = LocalNPoint(mat.copy(), 2, 1, num_vn_dimensions, full_niw_range=False, full_niv_range=full_niv_range)
    obj.save(output_dir=str(tmp_path), name="dump", niv_cut=2)
    assert np.array_equal(np.load(tmp_path / "dump.npy"), obj.cut_niv(2).mat)
    assert np.array_equal(obj.mat, mat)


@pytest.mark.parametrize("full_niw_range", [True, False])
def test_save_writes_the_positive_half_and_leaves_the_object_unchanged(monkeypatch, tmp_path, full_niw_range):
    """save writes the w >= 0 half and leaves the object as it was (a full-range w < 0 half is not rebuilt)."""
    monkeypatch.setattr(np, "save", _real_np_save)
    mat = (np.arange(4 * 4 * 5 * 6) + 1j).reshape(4, 4, 5, 6).astype(np.complex64)
    obj = LocalNPoint(mat.copy(), 2, 1, 1, full_niw_range=full_niw_range)
    obj.save(output_dir=str(tmp_path), name="dump")
    assert np.array_equal(np.load(tmp_path / "dump.npy"), mat[:, :, 2:] if full_niw_range else mat)
    assert np.array_equal(obj.mat, mat) and obj.full_niw_range == full_niw_range


@pytest.mark.parametrize("niv_cut", [None, 2])
def test_save_writes_a_non_contiguous_matrix_in_blocks_to_the_bytes_of_np_save(monkeypatch, tmp_path, niv_cut):
    """save writes a matrix that is neither C- nor F-contiguous in blocks, to the very file np.save gives for it."""
    handed = MagicMock(side_effect=_real_np_save)
    monkeypatch.setattr(np, "save", handed)
    monkeypatch.setattr(local_n_point, "save_strided", _real_save_strided)
    monkeypatch.setattr(local_n_point, "SAVE_BLOCK_BYTES", 256)  # the matrix takes several blocks
    stored = (np.arange(2 * 2 * 3 * 8 * 8) + 1j).astype(np.complex64).reshape(8, 2, 3, 8, 2)
    obj = LocalNPoint(stored.transpose(1, 4, 2, 0, 3), 2, 1, 2, full_niw_range=False)
    assert not obj.mat.flags.c_contiguous and not obj.mat.flags.f_contiguous
    obj.save(output_dir=str(tmp_path), name="dump", niv_cut=niv_cut)
    handed.assert_not_called()
    _real_np_save(tmp_path / "reference.npy", np.ascontiguousarray(obj.mat if niv_cut is None else obj.cut_niv(2).mat))
    assert (tmp_path / "dump.npy").read_bytes() == (tmp_path / "reference.npy").read_bytes()


@pytest.mark.parametrize("order", ["C", "F"])
def test_save_leaves_a_contiguous_matrix_to_np_save(monkeypatch, tmp_path, order):
    """save hands a C- or F-contiguous matrix to np.save as it is."""
    handed = MagicMock()
    monkeypatch.setattr(np, "save", handed)
    monkeypatch.setattr(local_n_point, "save_strided", MagicMock(side_effect=AssertionError))
    mat = np.asarray((np.arange(2 * 2 * 3 * 4) + 1j).reshape(2, 2, 3, 4), dtype=np.complex64, order=order)
    LocalNPoint(mat, 2, 1, 1, full_niw_range=False).save(output_dir=str(tmp_path), name="dump")
    assert handed.call_args.args[1] is mat


def test_save_holds_one_block_beside_a_non_contiguous_matrix(monkeypatch, tmp_path):
    """save of a non-contiguous matrix allocates its blocks, never a copy of the matrix."""
    monkeypatch.setattr(local_n_point, "save_strided", _real_save_strided)
    monkeypatch.setattr(local_n_point, "SAVE_BLOCK_BYTES", 1 << 18)
    stored = np.ones((64, 2, 64, 2, 64), dtype=np.complex64)  # 8 MB
    obj = LocalNPoint(stored.transpose(1, 3, 4, 0, 2), 2, 1, 2, full_niw_range=False)
    _, peak = traced_peak(lambda: obj.save(output_dir=str(tmp_path), name="dump"))
    assert os.path.getsize(tmp_path / "dump.npy") > stored.nbytes
    assert peak < stored.nbytes // 4


@pytest.mark.parametrize("niw", [3, 4])
def test_niw_counts_the_positive_bosonic_frequencies_in_the_half_range_as_well(niw):
    """niw is the same in the full and the half bosonic range, so cut_niw on the half range keeps niw_cut + 1 slices."""
    full = LocalNPoint(np.random.rand(2, 2, 2 * niw + 1, 4), 2, 1, 1)
    half = full.copy().to_half_niw_range()

    assert full.niw == half.niw == niw
    assert half.cut_niw(niw - 1).current_shape[2] == niw


def test_symmetrizes_orbitals_correctly():
    """_symmetrize_orbitals averages the requested orbitals and leaves the rest untouched."""
    mat = np.random.rand(4, 4, 4, 4)
    obj = LocalNPoint(mat, 4, 0, 0)
    orbitals = [1, 2]
    orbital_axes = (0, 1, 2, 3)
    symmetrized_obj = obj._symmetrize_orbitals(orbitals, orbital_axes)

    assert np.allclose(0.5 * (obj[0, 0, 0, 0] + obj[1, 1, 1, 1]), symmetrized_obj[0, 0, 0, 0])
    assert np.allclose(symmetrized_obj[0, 0, 0, 0], symmetrized_obj[1, 1, 1, 1])
    assert np.allclose(symmetrized_obj[1, 1, 0, 0], symmetrized_obj[0, 0, 1, 1])
    assert np.allclose(symmetrized_obj[1, 0, 0, 0], symmetrized_obj[0, 1, 1, 1])

    assert not np.allclose(symmetrized_obj[2, 2, 2, 2], symmetrized_obj[3, 3, 3, 3])
    assert not np.allclose(symmetrized_obj[2, 2, 0, 0], symmetrized_obj[3, 3, 1, 1])
    assert not np.allclose(symmetrized_obj[2, 0, 0, 0], symmetrized_obj[3, 1, 1, 1])


def test_symmetrize_orbitals_keeps_a_tensor_invariant_under_the_orbital_swap():
    """_symmetrize_orbitals leaves a two-orbital tensor unchanged that is already invariant under swapping 1 and 2."""
    mat = np.random.rand(2, 2, 2, 2)
    mat = mat + mat[::-1, ::-1, ::-1, ::-1]
    obj = LocalNPoint(mat.copy(), 4, 0, 0)

    assert obj._is_orbitally_symmetrized([1, 2], (0, 1, 2, 3))
    assert np.allclose(obj._symmetrize_orbitals([1, 2], (0, 1, 2, 3)).mat, mat)


def test_detects_a_broken_three_one_pattern_when_every_other_pattern_holds():
    """_is_orbitally_symmetrized reports False when only a 3-1 component, here [1,2,2,2], breaks the orbital swap."""
    mat = np.random.rand(2, 2, 2, 2)
    mat = mat + mat[::-1, ::-1, ::-1, ::-1]
    mat[0, 1, 1, 1] += 1.0
    obj = LocalNPoint(mat, 4, 0, 0)

    assert obj._is_orbitally_symmetrized([1, 2], (0, 1, 2, 3)) is False


def test_raises_error_for_invalid_orbitals():
    """_symmetrize_orbitals raises for out-of-range orbital indices."""
    mat = np.random.rand(4, 4, 4, 4)
    obj = LocalNPoint(mat, 4, 0, 0)
    orbital_axes = (0, 1, 2, 3)

    with pytest.raises(ValueError):
        obj._symmetrize_orbitals([0, 5], orbital_axes)


def test_returns_self_for_single_orbital():
    """_symmetrize_orbitals returns self for a single orbital."""
    mat = np.random.rand(4, 4, 4, 4)
    obj = LocalNPoint(mat, 4, 0, 0)
    orbital_axes = (0, 1, 2, 3)
    result = obj._symmetrize_orbitals([1], orbital_axes)
    assert result is obj


def test_checks_if_orbitals_are_symmetrized():
    """_is_orbitally_symmetrized reports True after symmetrization."""
    mat = np.random.rand(4, 4, 4, 4)
    obj = LocalNPoint(mat, 4, 0, 0)
    orbitals = [1, 3]
    orbital_axes = (0, 1, 2, 3)
    obj._symmetrize_orbitals(orbitals, orbital_axes)
    assert obj._is_orbitally_symmetrized(orbitals, orbital_axes) is True


def test_detects_unsymmetrized_orbitals():
    """_is_orbitally_symmetrized reports False for unsymmetrized orbitals."""
    mat = np.random.rand(4, 4, 4, 4)
    obj = LocalNPoint(mat, 4, 0, 0)
    orbitals = [1, 3]
    orbital_axes = (0, 1, 2, 3)
    assert obj._is_orbitally_symmetrized(orbitals, orbital_axes) is False


def test_symmetrize_single_orbital_is_noop_and_returns_self():
    """_symmetrize_orbitals on a single orbital is a no-op returning self."""
    mat = np.random.rand(4, 4, 4, 4)
    original = mat.copy()
    obj = LocalNPoint(mat, 4, 0, 0)
    result = obj._symmetrize_orbitals([1], (0, 1, 2, 3))
    assert result is obj
    assert np.allclose(result.mat, original)


@pytest.mark.parametrize("orbitals", [[1], [1, 2], [1, 3], [1, 2, 3], [1, 2, 3, 4]])
def test_symmetrize_multiple_orbital_sets(orbitals):
    """_symmetrize_orbitals collapses the diagonal, pair and 3-1 patterns of a four-axis tensor to single values."""
    nb = 4
    mat = np.random.rand(nb, nb, nb, nb)

    obj = LocalNPoint(mat.copy(), 4, 0, 0)
    orbital_axes = (0, 1, 2, 3)

    sym_obj = obj._symmetrize_orbitals(orbitals, orbital_axes)
    sym_mat = sym_obj.mat

    orbitals_idx = np.array(orbitals) - 1

    if len(orbitals_idx) <= 1:
        return

    ref = sym_mat[orbitals_idx[0], orbitals_idx[0], orbitals_idx[0], orbitals_idx[0]]

    for o in orbitals_idx[1:]:
        assert np.allclose(sym_mat[o, o, o, o], ref)

    vals = []
    for i in orbitals_idx:
        for j in orbitals_idx:
            if i != j:
                vals.append(sym_mat[i, i, j, j])

    ref = vals[0]
    for v in vals:
        assert np.allclose(v, ref)

    vals = []
    for i in orbitals_idx:
        for j in orbitals_idx:
            if i != j:
                vals.append(sym_mat[i, j, j, i])

    if vals:
        ref = vals[0]
        for v in vals:
            assert np.allclose(v, ref)

    vals = []
    for i in orbitals_idx:
        for j in orbitals_idx:
            if i != j:
                vals.append(sym_mat[i, j, i, j])

    if vals:
        ref = vals[0]
        for v in vals:
            assert np.allclose(v, ref)

    for pos in range(4):
        vals = [
            sym_mat[tuple(i if ax == pos else j for ax in range(4))]
            for i in orbitals_idx
            for j in orbitals_idx
            if i != j
        ]
        assert all(np.allclose(v, vals[0]) for v in vals)


@pytest.mark.parametrize(
    "orbital_groups", [[[1, 2], [3, 4]], [[1, 2, 3], [4]], [[1, 3], [2, 4]], [[1, 2, 3, 4]], [[1], [2], [3], [4]]]
)
def test_symmetrize_multiple_groups(orbital_groups):
    """_symmetrize_orbitals collapses each group's patterns onto single values without forcing distinct groups equal."""
    nb = 4
    mat = np.random.rand(nb, nb, nb, nb)

    obj = LocalNPoint(mat.copy(), 4, 0, 0)
    orbital_axes = (0, 1, 2, 3)

    sym_obj = obj._symmetrize_orbitals(orbital_groups, orbital_axes)
    sym_mat = sym_obj.mat

    for group in orbital_groups:
        group_idx = np.array(group) - 1

        if len(group_idx) <= 1:
            continue

        ref = sym_mat[group_idx[0], group_idx[0], group_idx[0], group_idx[0]]

        for o in group_idx[1:]:
            assert np.allclose(sym_mat[o, o, o, o], ref)

            vals = []
        for i in group_idx:
            for j in group_idx:
                if i != j:
                    vals.append(sym_mat[i, i, j, j])

        ref = vals[0]
        for v in vals:
            assert np.allclose(v, ref)

            vals = []
        for i in group_idx:
            for j in group_idx:
                if i != j:
                    vals.append(sym_mat[i, j, j, i])

        if vals:
            ref = vals[0]
            for v in vals:
                assert np.allclose(v, ref)

            vals = []
        for i in group_idx:
            for j in group_idx:
                if i != j:
                    vals.append(sym_mat[i, j, i, j])

        if vals:
            ref = vals[0]
            for v in vals:
                assert np.allclose(v, ref)

        for pos in range(4):
            vals = [
                sym_mat[tuple(i if ax == pos else j for ax in range(4))] for i in group_idx for j in group_idx if i != j
            ]
            assert all(np.allclose(v, vals[0]) for v in vals)

    nontrivial_groups = [g for g in orbital_groups if len(g) > 1]

    if len(nontrivial_groups) >= 2:
        g1 = nontrivial_groups[0][0] - 1
        g2 = nontrivial_groups[1][0] - 1

        assert not np.array_equal(
            sym_mat[g1, g1, g1, g1],
            sym_mat[g2, g2, g2, g2],
        )


def test_orbital_symmetrization_patterns():
    """_symmetrize_orbitals equalizes the diagonal and the [i,i,j,j] and [i,j,j,i] pair patterns over the set."""
    mat = np.random.rand(3, 3, 3, 3)
    obj = LocalNPoint(mat.copy(), 4, 0, 0)

    orbitals = [[1, 2, 3]]
    obj._symmetrize_orbitals(orbitals, orbital_axes=(0, 1, 2, 3))

    assert obj.mat[0, 0, 0, 0] == obj.mat[1, 1, 1, 1] == obj.mat[2, 2, 2, 2]

    orbitals = [0, 1, 2]
    vals_iijj = [obj.mat[i, i, j, j] for i in orbitals for j in orbitals if i != j]
    ref_iijj = vals_iijj[0]
    for v in vals_iijj:
        assert np.allclose(v, ref_iijj)

    vals_ijji = [obj.mat[i, j, j, i] for i in orbitals for j in orbitals if i != j]
    ref_ijji = vals_ijji[0]
    for v in vals_ijji:
        assert np.allclose(v, ref_ijji)


def test_symmetrize_raises_for_orbitals_out_of_range_negative_and_large():
    """_symmetrize_orbitals raises for negative or too-large orbital indices."""
    mat = np.random.rand(4, 4, 4, 4)
    obj = LocalNPoint(mat, 4, 0, 0)
    with pytest.raises(ValueError):
        obj._symmetrize_orbitals([0, 2], (0, 1, 2, 3))
    with pytest.raises(ValueError):
        obj._symmetrize_orbitals([1, 10], (0, 1, 2, 3))


@pytest.mark.parametrize("orbitals", [[1], [1, 2], [1, 3], [1, 2, 3], [1, 2, 3, 4]])
def test_symmetrize_two_orbital_axes_single_set(orbitals):
    """_symmetrize_orbitals collapses the diagonal and off-diagonal elements of a two-axis tensor to single values."""
    nb = 4
    mat = np.random.rand(nb, nb)

    obj = LocalNPoint(mat.copy(), 2, 0, 0)
    orbital_axes = (0, 1)

    sym_obj = obj._symmetrize_orbitals(orbitals, orbital_axes)
    sym_mat = sym_obj.mat

    orbitals_idx = np.array(orbitals) - 1

    if len(orbitals_idx) <= 1:
        return

    ref = sym_mat[orbitals_idx[0], orbitals_idx[0]]

    for o in orbitals_idx[1:]:
        assert np.allclose(sym_mat[o, o], ref)

    vals = []
    for i in orbitals_idx:
        for j in orbitals_idx:
            if i != j:
                vals.append(sym_mat[i, j])

    if vals:
        ref = vals[0]
        for v in vals:
            assert np.allclose(v, ref)


@pytest.mark.parametrize(
    "orbital_groups", [[[1, 2], [3, 4]], [[1, 2, 3], [4]], [[1, 3], [2, 4]], [[1, 2, 3, 4]], [[1], [2], [3], [4]]]
)
def test_symmetrize_two_orbital_axes_multiple_groups(orbital_groups):
    """_symmetrize_orbitals holds each group's two-axis degeneracies without forcing distinct groups equal."""
    nb = 4
    mat = np.random.rand(nb, nb)

    obj = LocalNPoint(mat.copy(), 2, 0, 0)
    orbital_axes = (0, 1)

    sym_obj = obj._symmetrize_orbitals(orbital_groups, orbital_axes)
    sym_mat = sym_obj.mat

    for group in orbital_groups:
        group_idx = np.array(group) - 1

        if len(group_idx) <= 1:
            continue

        ref = sym_mat[group_idx[0], group_idx[0]]

        for o in group_idx[1:]:
            assert np.allclose(sym_mat[o, o], ref)

        vals = []
        for i in group_idx:
            for j in group_idx:
                if i != j:
                    vals.append(sym_mat[i, j])

        if vals:
            ref = vals[0]
            for v in vals:
                assert np.allclose(v, ref)

    nontrivial_groups = [g for g in orbital_groups if len(g) > 1]

    if len(nontrivial_groups) >= 2:
        g1 = nontrivial_groups[0][0] - 1
        g2 = nontrivial_groups[1][0] - 1

        assert not np.array_equal(
            sym_mat[g1, g1],
            sym_mat[g2, g2],
        )


def test_extend_vn_to_diagonal_stays_native_dtype_without_c128_temporary(monkeypatch):
    """extend_vn_to_diagonal stays in the native dtype with no complex128 temporary."""
    seen = {"c128": False}
    real_einsum = np.einsum

    def spy_einsum(subscripts, *operands, **kwargs):
        out = real_einsum(subscripts, *operands, **kwargs)
        if hasattr(out, "dtype") and out.dtype == np.complex128:
            seen["c128"] = True
        return out

    monkeypatch.setattr(np, "einsum", spy_einsum)
    obj = LocalNPoint(np.ones((1, 1, 3, 4), dtype=np.complex64), 2, 1, 1)  # [o1, o2, w, v]
    obj.extend_vn_to_diagonal()
    assert obj.num_vn_dimensions == 2
    assert seen["c128"] is False


def test_repeat_over_vn_holds_the_object_constant_on_new_full_range_fermionic_axes():
    """repeat_over_vn appends two constant full-range fermionic axes of 2 niv frequencies and keeps the source."""
    mat = (np.arange(12).reshape(2, 2, 3) * (1 - 2j)).astype(np.complex64)  # [o1, o2, w]
    obj = LocalNPoint(mat.copy(), 2, 1, 0, full_niw_range=False, full_niv_range=False)

    out = obj.repeat_over_vn(2, 2)

    assert out.num_vn_dimensions == 2 and out.full_niv_range and out.current_shape == (2, 2, 3, 4, 4)
    assert all(np.array_equal(out.mat[..., i, j], mat) for i, j in itertools.product(range(4), repeat=2))
    assert obj.num_vn_dimensions == 0 and np.array_equal(obj.mat, mat)


def test_repeat_over_vn_rejects_an_object_with_fermionic_axes():
    """repeat_over_vn refuses an object that already carries a fermionic frequency axis."""
    obj = LocalNPoint(np.ones((1, 1, 3, 4)), 2, 1, 1)
    with pytest.raises(ValueError):
        obj.repeat_over_vn(2, 1)


def test_cut_niv_copy_false_mutates_self_in_place():
    """cut_niv(copy=False) mutates and returns self."""
    obj = LocalNPoint(np.arange(2 * 2 * 4).reshape(2, 2, 4).astype(complex), 2, 0, 1)  # [o1,o2,v], niv=2
    returned = obj.cut_niv(1, copy=False)
    assert returned is obj
    assert obj.niv == 1


def test_cut_niv_copy_true_leaves_original_untouched():
    """cut_niv(copy=True) returns a new object and leaves the original untouched."""
    obj = LocalNPoint(np.arange(2 * 2 * 4).reshape(2, 2, 4).astype(complex), 2, 0, 1)
    cut = obj.cut_niv(1, copy=True)
    assert cut is not obj
    assert obj.niv == 2
    assert cut.niv == 1


def test_cut_niw_copy_false_mutates_self_in_place():
    """cut_niw(copy=False) mutates and returns self."""
    obj = LocalNPoint(np.arange(2 * 2 * 5).reshape(2, 2, 5).astype(complex), 2, 1, 0)  # [o1,o2,w], niw=2
    returned = obj.cut_niw(1, copy=False)
    assert returned is obj
    assert obj.niw == 1


def test_cut_niw_releases_parent_array():
    """cut_niw releases the trimmed parent array instead of keeping a view."""
    obj = LocalNPoint(np.arange(2 * 2 * 10).reshape(2, 2, 10).astype(complex), 2, 1, 0, full_niw_range=True)
    result = obj.cut_niw(2)
    # A bare slice would keep the full pre-cut array alive via ``mat.base``; the copy releases it.
    assert result.mat.base is None
    assert result.mat.shape[-1] == 5


def test_cut_niv_releases_parent_array_and_preserves_values():
    """cut_niv releases the parent array and keeps the central frequency block."""
    mat = np.arange(2 * 2 * 8 * 8).reshape(2, 2, 8, 8).astype(complex)
    obj = LocalNPoint(mat.copy(), 2, 0, 2, full_niv_range=True)
    result = obj.cut_niv(2)
    assert result.mat.base is None
    # niv goes 4 -> 2, keeping the central [2:6, 2:6] block; the original stays untouched (copy=True default)
    assert np.array_equal(result.mat, mat[..., 2:6, 2:6])
    assert obj.niv == 4


def test_cut_niv_copy_false_releases_parent_array():
    """cut_niv(copy=False) releases the parent array."""
    obj = LocalNPoint(np.arange(2 * 2 * 8 * 8).reshape(2, 2, 8, 8).astype(complex), 2, 0, 2)
    result = obj.cut_niv(2, copy=False)
    assert result is obj
    assert result.mat.base is None


def test_cut_niw_and_niv_matches_separate_cuts_and_releases_parent():
    """cut_niw_and_niv yields the same result as chaining cut_niw and cut_niv, in a single freed-parent copy."""
    mat = np.arange(2 * 2 * 11 * 8 * 8).reshape(2, 2, 11, 8, 8).astype(complex)
    obj = LocalNPoint(mat.copy(), 2, 1, 2, full_niw_range=True, full_niv_range=True)
    result = obj.cut_niw_and_niv(2, 3)
    expected = LocalNPoint(mat.copy(), 2, 1, 2, full_niw_range=True, full_niv_range=True).cut_niw(2).cut_niv(3)
    assert np.array_equal(result.mat, expected.mat)
    assert result.mat.base is None


def test_cut_niw_and_niv_copy_false_mutates_self_in_place():
    """cut_niw_and_niv(copy=False) mutates and returns self."""
    obj = LocalNPoint(np.arange(2 * 2 * 11 * 8 * 8).reshape(2, 2, 11, 8, 8).astype(complex), 2, 1, 2)
    result = obj.cut_niw_and_niv(2, 3, copy=False)
    assert result is obj
    assert obj.niw == 2 and obj.niv == 3


def test_cut_niw_and_niv_copy_true_leaves_original_untouched():
    """cut_niw_and_niv(copy=True) does not modify the original object."""
    obj = LocalNPoint(np.arange(2 * 2 * 11 * 8 * 8).reshape(2, 2, 11, 8, 8).astype(complex), 2, 1, 2)
    _ = obj.cut_niw_and_niv(2, 3)
    assert obj.niw == 5 and obj.niv == 4


def test_cut_niw_and_niv_no_op_returns_self_unchanged():
    """cut_niw_and_niv with both cutoffs not smaller than the range returns self unchanged."""
    obj = LocalNPoint(np.arange(2 * 2 * 11 * 8 * 8).reshape(2, 2, 11, 8, 8).astype(complex), 2, 1, 2)
    assert obj.cut_niw_and_niv(10, 10) is obj


def test_cut_niw_and_niv_raises_without_bosonic_dimension():
    """cut_niw_and_niv raises when there is no bosonic frequency dimension."""
    obj = LocalNPoint(np.zeros((2, 2, 8, 8)), 2, 0, 2)
    with pytest.raises(ValueError):
        obj.cut_niw_and_niv(2, 3)


def test_cut_niw_and_niv_raises_without_fermionic_dimension():
    """cut_niw_and_niv raises when there is no fermionic frequency dimension."""
    obj = LocalNPoint(np.zeros((2, 2, 11)), 2, 1, 0)
    with pytest.raises(ValueError):
        obj.cut_niw_and_niv(2, 3)


def test_to_half_niv_range_releases_parent_and_keeps_positive_half():
    """to_half_niv_range releases the parent and keeps the positive fermionic half."""
    mat = np.arange(2 * 2 * 8).reshape(2, 2, 8).astype(complex)
    obj = LocalNPoint(mat.copy(), 2, 0, 1, full_niv_range=True)  # niv=4
    result = obj.to_half_niv_range()
    assert result.mat.base is None
    assert result.full_niv_range is False
    assert np.array_equal(result.mat, mat[..., 4:])


def test_take_vn_diagonal_is_writeable_and_releases_parent():
    """take_vn_diagonal returns a writeable array that releases the parent."""
    mat = np.arange(2 * 2 * 3 * 4 * 4).reshape(2, 2, 3, 4, 4).astype(complex)
    obj = LocalNPoint(mat.copy(), 2, 1, 2)
    result = obj.take_vn_diagonal()
    assert result.num_vn_dimensions == 1
    assert result.mat.flags.writeable  # diagonal() alone would yield a read-only view
    assert result.mat.base is None
    assert np.array_equal(result.mat, np.diagonal(mat, axis1=-2, axis2=-1))
    result.mat[0, 0, 0, 0] = 123.0
    assert result.mat[0, 0, 0, 0] == 123.0


@pytest.mark.parametrize("num_vn", [0, 1, 2])
def test_to_negative_niw_range_twice_returns_original(num_vn):
    """to_negative_niw_range is its own inverse, returns a new object, keeps the niw+1 half-range entries."""
    nb, niw, niv = 2, 3, 2
    shape = (nb, nb, niw + 1) + (2 * niv,) * num_vn
    mat = np.random.rand(*shape) + 1j * np.random.rand(*shape)
    obj = LocalNPoint(mat.copy(), 2, 1, num_vn, full_niw_range=False)

    once = obj.to_negative_niw_range()
    twice = once.to_negative_niw_range()

    assert twice is not obj
    assert once.mat.shape == obj.mat.shape
    assert np.allclose(twice.mat, obj.mat)
    assert np.allclose(obj.mat, mat)


def test_to_negative_niw_range_raises_when_in_full_bosonic_range():
    """to_negative_niw_range raises when in the full bosonic range."""
    mat = np.random.rand(2, 2, 7, 4) + 1j * np.random.rand(2, 2, 7, 4)
    obj = LocalNPoint(mat, 2, 1, 1, full_niw_range=True)
    with pytest.raises(ValueError):
        obj.to_negative_niw_range()


def test_to_negative_niw_range_raises_without_bosonic_dimension():
    """to_negative_niw_range raises without a bosonic-frequency dimension."""
    mat = np.random.rand(2, 2, 4) + 1j * np.random.rand(2, 2, 4)
    obj = LocalNPoint(mat, 2, 0, 1, full_niw_range=False)  # no bosonic frequency dimension
    with pytest.raises(ValueError):
        obj.to_negative_niw_range()


@pytest.mark.parametrize("num_vn", [0, 1])
def test_to_negative_niw_range_matches_full_niw_range_negative_block(num_vn):
    """to_negative_niw_range index k (w=-k) equals the full-range object's slot niw-k for k = 1..niw."""
    nb, niw, niv = 2, 3, 2
    shape = (nb, nb, niw + 1) + (2 * niv,) * num_vn
    mat = np.random.rand(*shape) + 1j * np.random.rand(*shape)

    full = LocalNPoint(mat.copy(), 2, 1, num_vn, full_niw_range=False).to_full_niw_range()
    neg = LocalNPoint(mat.copy(), 2, 1, num_vn, full_niw_range=False).to_negative_niw_range()

    w_axis = -(1 + num_vn)
    for k in range(1, niw + 1):
        neg_slice = np.take(neg.mat, k, axis=w_axis)
        full_slice = np.take(full.mat, niw - k, axis=w_axis)
        assert np.allclose(neg_slice, full_slice)


@pytest.mark.parametrize("num_vn", [0, 1, 2])
def test_niv_first_and_niv_second_agree_on_a_symmetric_box(num_vn):
    """Both fermionic-axis accessors coincide with niv whenever the box is symmetric or has at most one axis."""
    nb, niw, niv = 2, 2, 3
    shape = (nb, nb, 2 * niw + 1) + (2 * niv,) * num_vn
    obj = LocalNPoint(np.zeros(shape, dtype=np.complex64), 2, 1, num_vn)
    assert obj.niv_first == obj.niv_second == obj.niv == (niv if num_vn else 0)


@pytest.mark.parametrize("full_niv_range", [True, False])
def test_niv_first_and_niv_second_report_their_own_axis_of_an_asymmetric_box(full_niv_range):
    """On an asymmetric nu x nu' box each accessor reports its own axis, with niv_second aliasing niv."""
    nb, niw, niv_first, niv_second = 2, 2, 5, 2
    shape = (nb, nb, 2 * niw + 1, 2 * niv_first, 2 * niv_second)
    obj = LocalNPoint(np.zeros(shape, dtype=np.complex64), 2, 1, 2, full_niv_range=full_niv_range)
    assert obj.niv_first == niv_first and obj.niv_second == niv_second == obj.niv


def test_cut_niv_cuts_each_fermionic_axis_against_its_own_width():
    """cut_niv slices an asymmetric nu x nu' box per axis instead of reusing the last axis width."""
    nb, niw, niv_first, niv, niv_cut = 2, 1, 5, 3, 2
    shape = (nb, nb, 2 * niw + 1, 2 * niv_first, 2 * niv)
    mat = np.random.rand(*shape) + 1j * np.random.rand(*shape)
    obj = LocalNPoint(mat.copy(), 2, 1, 2)

    out = obj.cut_niv(niv_cut)

    expected = mat[..., niv_first - niv_cut : niv_first + niv_cut, niv - niv_cut : niv + niv_cut]
    assert out.mat.shape == (nb, nb, 2 * niw + 1, 2 * niv_cut, 2 * niv_cut)
    assert np.allclose(out.mat, expected, atol=1e-12)


def test_cut_niv_still_trims_the_first_axis_when_only_it_is_wider():
    """A cutoff between nu' and nu leaves nu' untouched and trims nu down to the cutoff."""
    nb, niw, niv_first, niv, niv_cut = 2, 1, 6, 2, 3
    shape = (nb, nb, 2 * niw + 1, 2 * niv_first, 2 * niv)
    mat = np.random.rand(*shape) + 1j * np.random.rand(*shape)

    out = LocalNPoint(mat.copy(), 2, 1, 2).cut_niv(niv_cut)

    assert out.mat.shape == (nb, nb, 2 * niw + 1, 2 * niv_cut, 2 * niv)
    assert np.allclose(out.mat, mat[..., niv_first - niv_cut : niv_first + niv_cut, :], atol=1e-12)


def test_cut_niw_and_niv_cuts_each_fermionic_axis_against_its_own_width():
    """The fused bosonic/fermionic cut slices an asymmetric nu x nu' box per axis."""
    nb, niw, niv_first, niv, niw_cut, niv_cut = 2, 3, 5, 3, 1, 2
    shape = (nb, nb, 2 * niw + 1, 2 * niv_first, 2 * niv)
    mat = np.random.rand(*shape) + 1j * np.random.rand(*shape)

    out = LocalNPoint(mat.copy(), 2, 1, 2).cut_niw_and_niv(niw_cut, niv_cut)

    expected = mat[
        ...,
        niw - niw_cut : niw + niw_cut + 1,
        niv_first - niv_cut : niv_first + niv_cut,
        niv - niv_cut : niv + niv_cut,
    ]
    assert out.mat.shape == (nb, nb, 2 * niw_cut + 1, 2 * niv_cut, 2 * niv_cut)
    assert np.allclose(out.mat, expected, atol=1e-12)


@pytest.mark.parametrize("num_vn", [1, 2])
def test_cut_niv_on_a_half_fermionic_range_truncates_at_an_equal_cutoff(num_vn):
    """On a half fermionic range a cutoff equal to niv still truncates the axis rather than keeping it whole."""
    nb, niw, niv = 2, 1, 3
    shape = (nb, nb, 2 * niw + 1) + (2 * niv,) * num_vn
    mat = np.random.rand(*shape) + 1j * np.random.rand(*shape)
    obj = LocalNPoint(mat.copy(), 2, 1, num_vn, full_niv_range=False)

    out = obj.cut_niv(obj.niv)

    assert out.current_shape == (nb, nb, 2 * niw + 1) + (niv,) * num_vn
    assert np.allclose(out.mat, mat[(...,) + (slice(0, niv),) * num_vn], atol=1e-12)


@pytest.mark.parametrize("num_vn", [1, 2])
def test_take_wn_slice_restricts_a_half_range_object_to_a_bosonic_window(num_vn):
    """take_wn_slice returns an independent copy holding only the requested bosonic index window."""
    nb, n_w, niv = 2, 5, 3
    shape = (nb, nb, n_w) + (2 * niv,) * num_vn
    mat = (np.random.rand(*shape) + 1j * np.random.rand(*shape)).astype(np.complex64)
    obj = LocalNPoint(mat.copy(), 2, 1, num_vn, full_niw_range=False)

    out = obj.take_wn_slice(1, 3)

    assert out.current_shape == (nb, nb, 2) + (2 * niv,) * num_vn
    assert np.array_equal(out.mat, mat[(..., slice(1, 3)) + (slice(None),) * num_vn])
    assert np.array_equal(obj.mat, mat)


@pytest.mark.parametrize("num_vn", [0, 1, 2])
def test_take_wn_slice_without_copy_views_the_bosonic_window_of_the_parent(num_vn):
    """take_wn_slice(copy=False) returns an object whose array is a view of the parent's bosonic window."""
    nb, n_w, niv = 2, 5, 3
    shape = (nb, nb, n_w) + (2 * niv,) * num_vn
    mat = (np.random.rand(*shape) + 1j * np.random.rand(*shape)).astype(np.complex64)
    obj = LocalNPoint(mat.copy(), 2, 1, num_vn, full_niw_range=False)

    out = obj.take_wn_slice(1, 3, copy=False)

    assert out.current_shape == (nb, nb, 2) + (2 * niv,) * num_vn
    assert np.shares_memory(out.mat, obj.mat)
    assert np.array_equal(out.mat, mat[(..., slice(1, 3)) + (slice(None),) * num_vn])


@pytest.mark.parametrize("num_vn", [0, 1, 2])
def test_join_wn_joins_consecutive_bosonic_windows_and_consumes_the_parts(num_vn):
    """join_wn rebuilds the object from its consecutive bosonic windows and frees every part it copied."""
    nb, n_w, niv = 2, 5, 3
    shape = (nb, nb, n_w) + (2 * niv,) * num_vn
    mat = (np.random.rand(*shape) + 1j * np.random.rand(*shape)).astype(np.complex64)
    obj = LocalNPoint(mat.copy(), 2, 1, num_vn, full_niw_range=False)
    parts = [obj.take_wn_slice(w0, w1) for w0, w1 in ((0, 2), (2, 3), (3, 5))]
    kept = list(parts)

    out = LocalNPoint.join_wn(parts)

    assert out.current_shape == shape and np.array_equal(out.mat, mat) and not out.full_niw_range
    assert parts == [] and all(part.mat is None for part in kept)


def test_take_wn_slice_rejects_a_full_bosonic_range_object():
    """take_wn_slice refuses a full-range object, whose bosonic index 0 is not omega = 0."""
    obj = LocalNPoint(np.zeros((2, 2, 5, 6)), 2, 1, 1, full_niw_range=True)
    with pytest.raises(ValueError):
        obj.take_wn_slice(1, 3)
