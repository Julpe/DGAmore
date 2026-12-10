# SPDX-FileCopyrightText: 2025-2026 Julian Peil <julian.peil@tuwien.ac.at>
# SPDX-License-Identifier: MIT
#
# DGAmore - Multi-Orbital Ladder Dynamical Vertex Approximation (LDGA) &
#           Eliashberg Equation Solver for Strongly Correlated Electron Systems

import builtins
import itertools as it

import h5py
import numpy as np
import pytest

from dgamore.symmetrize import *

# spin patterns of the six SU(2) components extract_g2_general returns, in its return order
SPINS = {
    "uuuu": [1, 1, 1, 1],
    "dddd": [0, 0, 0, 0],
    "dduu": [0, 0, 1, 1],
    "uudd": [1, 1, 0, 0],
    "uddu": [1, 0, 0, 1],
    "duud": [0, 1, 1, 0],
}
GROUP = "worm-last/ineq-001/g4iw-worm"


def _write_raw_vertex(path, convention: int = 1, nb: int = 2, niw: int = 1, niv: int = 2) -> dict:
    """
    Writes a w2dynamics worm vertex file, every component stored as [v, v', w], with random content, and returns the
    content by (bands, spins).
    """
    rng = np.random.default_rng(1)
    raw = {}
    with h5py.File(path, "w") as f:
        f.create_group(".config").attrs.update({"qmc.wormphconvention": convention, "atoms.1.nd": nb})
        for bands in it.product(range(nb), repeat=4):
            for spins in SPINS.values():
                value = rng.standard_normal((2 * niv, 2 * niv, 2 * niw + 1)) * (1 + 1j)
                raw[bands, tuple(spins)] = value
                f[f"{GROUP}/{component2index_general(nb, 4, list(bands), spins):05}/value"] = value
    return raw


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_index2component_general_and_back(num_bands):
    """index2component_general and component2index_general_4dims round-trip every valid index."""
    for ind in range(1, 16 * num_bands**4 + 1):
        bandspin, band, spin = index2component_general(num_bands, 4, ind)
        ind_back = component2index_general_4dims(num_bands, list(band), list(spin))
        assert ind_back == ind


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_index2component_general_and_back_raises_if_index_too_large_or_too_small(num_bands):
    """index2component_general raises ValueError for an out-of-range index."""
    with pytest.raises(ValueError):
        bandspin, band, spin = index2component_general(num_bands, 4, 16 * num_bands**4 + 1)
        _ = component2index_general_4dims(num_bands, list(band), list(spin))

    with pytest.raises(ValueError):
        bandspin, band, spin = index2component_general(num_bands, 4, 0)
        _ = component2index_general_4dims(num_bands, list(band), list(spin))


def test_component2index_general_invalid_num_bands():
    """component2index_general_4dims asserts a positive band count."""
    with pytest.raises(AssertionError):
        component2index_general_4dims(0, [0], [0])


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_component2index_general_2_returns_int(num_bands):
    """component2index_general_2dims returns an integer index."""
    result = component2index_general_2dims(num_bands, [0, 0], [0, 0])
    assert isinstance(result, (int, np.integer))


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_component2index_general_2_index_within_range(num_bands):
    """component2index_general_2dims indices stay within [1, (2*num_bands)**2]."""
    max_index = (2 * num_bands) ** 2
    for b0 in range(num_bands):
        for b1 in range(num_bands):
            for s0, s1 in it.product([0, 1], repeat=2):
                idx = component2index_general_2dims(num_bands, [b0, b1], [s0, s1])
                assert 1 <= idx <= max_index


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_component2index_general_2_all_indices_unique(num_bands):
    """component2index_general_2dims assigns a unique index to every band/spin combination."""
    indices = [
        component2index_general_2dims(num_bands, [b0, b1], [s0, s1])
        for b0 in range(num_bands)
        for b1 in range(num_bands)
        for s0, s1 in it.product([0, 1], repeat=2)
    ]
    assert len(indices) == len(set(indices))


def test_component2index_general_2_invalid_num_bands_raises():
    """component2index_general_2dims asserts a positive band count."""
    with pytest.raises(AssertionError):
        component2index_general_2dims(0, [0, 0], [0, 0])


def test_component2index_general_2_single_band_covers_all_four_indices():
    """component2index_general_2dims covers indices 1-4 for a single band."""
    results = {component2index_general_2dims(1, [0, 0], [s0, s1]) for s0, s1 in it.product([0, 1], repeat=2)}
    assert results == {1, 2, 3, 4}


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_index2component_band_and_back(num_bands):
    """component2index_band and index2component_band round-trip every orbital tuple."""
    orbs = list(it.product(range(num_bands), repeat=4))

    for orb in orbs:
        ind = component2index_band(num_bands, 4, list(orb))
        indices_back = index2component_band(num_bands, 4, ind)
        assert indices_back == list(orb)


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_component2index_band_4_roundtrip(num_bands):
    """component2index_band and index2component_band round-trip all 4-orbital tuples."""
    for orb in it.product(range(num_bands), repeat=4):
        idx = component2index_band(num_bands, 4, list(orb))
        assert index2component_band(num_bands, 4, idx) == list(orb)


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_component2index_band_4_all_indices_unique(num_bands):
    """component2index_band assigns a unique index to every 4-orbital tuple."""
    indices = [component2index_band(num_bands, 4, list(orb)) for orb in it.product(range(num_bands), repeat=4)]
    assert len(indices) == len(set(indices))


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_component2index_band_4_index_range(num_bands):
    """component2index_band indices span 1..num_bands**4."""
    indices = [component2index_band(num_bands, 4, list(orb)) for orb in it.product(range(num_bands), repeat=4)]
    assert min(indices) == 1
    assert max(indices) == num_bands**4


def test_component2index_band_4_single_band():
    """component2index_band and index2component_band map the single-band tuple to index 1."""
    assert component2index_band(1, 4, [0, 0, 0, 0]) == 1
    assert index2component_band(1, 4, 1) == [0, 0, 0, 0]


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_get_worm_components(num_bands):
    """get_worm_components_all_4dims returns 6*num_bands**4 components (the known set for one band)."""
    result = get_worm_components_all_4dims(num_bands)
    if num_bands == 1:
        assert result == [1, 4, 7, 10, 13, 16]
    assert len(result) == 6 * num_bands**4


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_get_worm_components_2_is_sorted(num_bands):
    """get_worm_components_all_2dims returns a sorted list."""
    result = get_worm_components_all_2dims(num_bands)
    assert result == sorted(result)


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_get_worm_components_2_length(num_bands):
    """get_worm_components_all_2dims has length 2*num_bands**2."""
    assert len(get_worm_components_all_2dims(num_bands)) == 2 * num_bands**2


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_get_worm_components_2_no_duplicates(num_bands):
    """get_worm_components_all_2dims contains no duplicates."""
    result = get_worm_components_all_2dims(num_bands)
    assert len(result) == len(set(result))


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_get_worm_components_2_all_indices_positive(num_bands):
    """get_worm_components_all_2dims indices are all >= 1."""
    assert all(idx >= 1 for idx in get_worm_components_all_2dims(num_bands))


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_get_worm_components_partial_2_is_sorted(num_bands):
    """get_worm_components_partial_2dims returns a sorted list."""
    result = get_worm_components_partial_2dims(num_bands)
    assert result == sorted(result)


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_get_worm_components_partial_2_length(num_bands):
    """get_worm_components_partial_2dims has length 2*num_bands."""
    assert len(get_worm_components_partial_2dims(num_bands)) == 2 * num_bands


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_get_worm_components_partial_2_no_duplicates(num_bands):
    """get_worm_components_partial_2dims contains no duplicates."""
    result = get_worm_components_partial_2dims(num_bands)
    assert len(result) == len(set(result))


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_get_worm_components_partial_2_is_subset_of_full(num_bands):
    """get_worm_components_partial_2dims is a subset of the full 2dims set."""
    assert set(get_worm_components_partial_2dims(num_bands)).issubset(set(get_worm_components_all_2dims(num_bands)))


def test_get_worm_components_partial_2_single_band_matches_full():
    """get_worm_components_partial_2dims equals the full set for a single band."""
    assert get_worm_components_partial_2dims(1) == get_worm_components_all_2dims(1)


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_get_worm_components_partial_4_is_sorted(num_bands):
    """get_worm_components_partial_4dims returns a sorted list."""
    result = get_worm_components_partial_4dims(num_bands)
    assert result == sorted(result)


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_get_worm_components_partial_4_no_duplicates(num_bands):
    """get_worm_components_partial_4dims contains no duplicates."""
    result = get_worm_components_partial_4dims(num_bands)
    assert len(result) == len(set(result))


@pytest.mark.parametrize("num_bands", [1, 2, 3, 4])
def test_get_worm_components_partial_4_is_subset_of_full(num_bands):
    """get_worm_components_partial_4dims is a subset of the full 4dims set."""
    assert set(get_worm_components_partial_4dims(num_bands)).issubset(set(get_worm_components_all_4dims(num_bands)))


def test_get_worm_components_partial_4_single_band_matches_full():
    """get_worm_components_partial_4dims equals the full set for a single band."""
    assert get_worm_components_partial_4dims(1) == get_worm_components_all_4dims(1)


@pytest.mark.parametrize("num_bands", [2, 3, 4])
def test_get_worm_components_partial_4_excludes_ijjj_type_orbitals(num_bands):
    """get_worm_components_partial_4dims excludes i-j-j-j type orbital components."""
    partial_indices = set(get_worm_components_partial_4dims(num_bands))
    spins = [[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0], [1, 0, 0, 1], [0, 1, 1, 0]]
    for i, j in it.permutations(range(num_bands), 2):
        for excluded_orb in [[i, j, j, j], [j, i, j, j], [j, j, i, j], [j, j, j, i]]:
            for s in spins:
                idx = int(component2index_general_4dims(num_bands, excluded_orb, s))
                assert idx not in partial_indices


@pytest.mark.parametrize("num_bands", [2, 3, 4])
def test_get_worm_components_partial_4_strictly_smaller_than_full(num_bands):
    """get_worm_components_partial_4dims is strictly smaller than the full 4dims set for multiple bands."""
    assert len(get_worm_components_partial_4dims(num_bands)) < len(get_worm_components_all_4dims(num_bands))


@pytest.mark.parametrize("num_bands", [1, 2, 3])
def test_both_indexing_schemes_produce_correct_number_of_unique_indices(num_bands):
    """The band and general indexing schemes both produce num_bands**4 unique indices."""
    band_indices = {component2index_band(num_bands, 4, list(orb)) for orb in it.product(range(num_bands), repeat=4)}
    spin_indices = {
        component2index_general_4dims(num_bands, list(orb), [0, 0, 0, 0])
        for orb in it.product(range(num_bands), repeat=4)
    }
    assert len(band_indices) == num_bands**4
    assert len(spin_indices) == num_bands**4


def test_extract_g2_general_puts_the_bosonic_axis_first_and_keeps_nu_before_nu_prime(tmp_path):
    """Every component comes out as [w, v, v'] from the stored [v, v', w], at its orbitals and spin pattern."""
    raw = _write_raw_vertex(tmp_path / "Vertex.hdf5")
    with h5py.File(tmp_path / "Vertex.hdf5", "r") as f:
        indices = list(f[GROUP].keys())
        assert get_niw_niv(f, GROUP, indices) == (1, 2)
        components = extract_g2_general(GROUP, indices, f, 2, 1, 2)

    for g2, spins in zip(components, SPINS.values()):
        for bands in it.product(range(2), repeat=4):
            assert np.array_equal(g2[bands], raw[bands, tuple(spins)].transpose(2, 0, 1))


def test_extract_g2_general_zeroes_and_reports_a_non_finite_component(tmp_path, capsys):
    """A NaN in a stored component is set to zero with a printed warning naming the component."""
    _write_raw_vertex(tmp_path / "Vertex.hdf5", nb=1)
    with h5py.File(tmp_path / "Vertex.hdf5", "r+") as f:
        key = list(f[GROUP].keys())[0]
        f[f"{GROUP}/{key}/value"][0, 1, 2] = np.nan
        components = extract_g2_general(GROUP, list(f[GROUP].keys()), f, 1, 1, 2)

    assert all(np.isfinite(g2).all() for g2 in components)
    assert f"1 non-finite entries (NaN or inf) of component {key}" in capsys.readouterr().out


def test_get_niw_niv_refuses_an_odd_number_of_fermionic_frequencies(tmp_path):
    """The fermionic axis of a stored component must hold an even number of frequencies."""
    with h5py.File(tmp_path / "Vertex.hdf5", "w") as f:
        f[f"{GROUP}/00001/value"] = np.zeros((3, 3, 1))
        with pytest.raises(AssertionError, match="fermionic"):
            get_niw_niv(f, GROUP, ["00001"])


def test_main_writes_dens_and_magn_as_v_v_prime_blocks_and_refuses_other_ph_conventions(tmp_path, monkeypatch):
    """
    main writes each (w, orbitals) block of G2_dens and G2_magn with v on its first axis, the layout
    :meth:`~dgamore.dmft_interface.W2dynInterface.get_g2iw` reads, and refuses a vertex file with another
    WormPHConvention.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtins, "input", lambda prompt: "")  # the default file names
    raw = _write_raw_vertex(tmp_path / "Vertex.hdf5")
    with pytest.raises(SystemExit):
        main()

    with h5py.File(tmp_path / "g4iw_sym.hdf5", "r") as f:
        for bands in it.product(range(2), repeat=4):
            r = {name: raw[bands, tuple(spins)] for name, spins in SPINS.items()}
            expected = {
                "dens": 0.5 * (r["uuuu"] + r["dddd"] + r["uudd"] + r["dduu"]),
                "magn": 0.25 * (r["uddu"] + r["duud"] + r["uuuu"] + r["dddd"] - r["uudd"] - r["dduu"]),
            }
            idx = component2index_band(2, 4, list(bands))
            for channel, g2 in expected.items():
                for wn in range(3):
                    assert np.allclose(f[f"ineq-001/{channel}/{wn:05}/{idx:05}/value"][()], g2[..., wn])

    _write_raw_vertex(tmp_path / "Vertex.hdf5", convention=0)
    with pytest.raises(ValueError, match="WormPHConvention"):
        main()


def test_complete_lists_matching_paths_and_marks_directories(tmp_path):
    """The tab completion returns the matching paths one by one, directories with a trailing slash."""
    (tmp_path / "Vertex.hdf5").touch()
    (tmp_path / "Vdir").mkdir()
    matches = {complete(str(tmp_path / "V"), state) for state in range(2)}
    assert matches == {str(tmp_path / "Vertex.hdf5"), str(tmp_path / "Vdir") + "/"}
    assert complete(str(tmp_path / "V"), 2) is None
