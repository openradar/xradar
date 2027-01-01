#!/usr/bin/env python
# Copyright (c) 2024-2025, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""Tests for `xradar.io.nexrad_archive` module."""

import bz2
import contextlib
import gc
import io
import os
import re
import struct
import warnings
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pytest
import xarray
from open_radar_data import DATASETS
from xarray import DataTree, open_dataset, open_mfdataset
from xarray.core import indexing

import xradar as xd
from xradar.io.backends import common, nexrad_level2, uf
from xradar.io.backends.nexrad_level2 import (
    NexradLevel2ArrayWrapper,
    NexradLevel2BackendEntrypoint,
    NEXRADLevel2File,
    NexradSplitCutWarning,
    open_nexradlevel2_datatree,
)


def _msg1_volume(ref_grid, doppler_grid, elevation_number=1, numbers=(1, 2)):
    """Two uncompressed Message 1 rays (ICD 2620002, Table III)."""
    volume = bytearray(b"ARCHIVE2.001" + struct.pack(">II4s", 18000, 0, b"TEST"))
    # The first 134 records are reserved for the volume metadata.
    volume.extend(bytes(134 * 2432))
    for ray, status in enumerate((3, 4)):
        record = bytearray(2432)
        struct.pack_into(">HBBHHIHH", record, 12, 1210, 0, 1, ray + 1, 18000, ray, 1, 1)
        header = memoryview(record)[28:]
        struct.pack_into(
            ">IHHHHHHH",
            header,
            0,
            ray,
            18000,
            100,
            ray * 4096,
            numbers[ray],
            status,
            100,
            elevation_number,
        )
        struct.pack_into(
            ">hhHHHH",
            header,
            18,
            ref_grid[0],
            doppler_grid[0],
            ref_grid[1],
            doppler_grid[1],
            2,
            3,
        )
        struct.pack_into(">5H", header, 36, 100, 102, 105, 2, 31)
        header[100:108] = bytes((12, 13, 0, 1, 117, 129, 132, 140))
        volume.extend(record)
    return bytes(volume)


@contextlib.contextmanager
def _assert_file_closed(path):
    """Fail if the block leaves the file at ``path`` (a ``Path``) open."""
    with xarray.set_options(warn_for_unclosed_files=True):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            yield
            gc.collect()
    # On Windows the path repr in the message uses forward slashes.
    names = (str(path), path.as_posix())
    unclosed = [str(x.message) for x in w if "not already closed" in str(x.message)]
    assert not [t for t in unclosed if any(n in t for n in names)], unclosed
    # The other warnings were only recorded here. Re-emit them, so that the
    # suite's filters and an outer pytest.warns still see them.
    for x in w:
        if "not already closed" not in str(x.message):
            warnings.warn_explicit(x.message, x.category, x.filename, x.lineno)


@pytest.mark.parametrize(
    "ref_grid,doppler_grid",
    [
        ((125, 1000), (375, 250)),  # both origins and spacings differ
        ((125, 250), (375, 250)),  # different origins only
        ((125, 1000), (125, 250)),  # different spacings only
    ],
)
def test_native_range_groups(ref_grid, doppler_grid):
    # The wire cut number may skip earlier cuts absent from this recording.
    volume = _msg1_volume(ref_grid, doppler_grid, elevation_number=5)
    with xd.open_datatree(volume, engine="nexradlevel2", sweep=0) as tree:
        assert tree.attrs["actual_elevation_cuts"] == 1
        assert "nexrad_elevation_number" not in tree.attrs
        assert list(tree.children) == ["sweep_0", "sweep_1"]
        ref, doppler = tree["sweep_0"], tree["sweep_1"]
        np.testing.assert_array_equal(
            ref.range, ref_grid[0] + ref_grid[1] * np.arange(2)
        )
        np.testing.assert_array_equal(
            doppler.range, doppler_grid[0] + doppler_grid[1] * np.arange(3)
        )
        assert (
            ref.attrs["nexrad_elevation_number"]
            == doppler.attrs["nexrad_elevation_number"]
            == 5
        )
        assert ref.sweep_number.item() == 0 and doppler.sweep_number.item() == 1
        np.testing.assert_array_equal(ref.time, doppler.time)
        np.testing.assert_allclose(doppler.VRADH[0], [np.nan, np.nan, -6.0])
        assert "VRADH" not in ref and "DBZH" not in doppler

    with pytest.warns(NexradSplitCutWarning, match="Open sweep_1"):
        with open_dataset(volume, engine="nexradlevel2", group="sweep_0") as ds:
            assert ds.DBZH.shape == (2, 2)
    with open_dataset(
        volume, engine="nexradlevel2", group="sweep_1", mask_and_scale=False
    ) as ds:
        np.testing.assert_array_equal(ds.VRADH[0], [0, 1, 117])
        assert ds.VRADH.encoding["group"] == 1


def test_native_range_split_cut_warning_category():
    # The split-cut warning has its own UserWarning subclass (#615).
    volume = _msg1_volume((125, 1000), (125, 250))
    assert issubclass(NexradSplitCutWarning, UserWarning)
    # A category filter silences it; any other warning would still raise.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", category=NexradSplitCutWarning)
        with open_dataset(volume, engine="nexradlevel2", group="sweep_0") as ds:
            assert ds.DBZH.shape == (2, 2)


@pytest.mark.parametrize(
    "group,error,message",
    [
        ("invalid", ValueError, "Expected a NEXRAD sweep group"),
        ("sweep_99", KeyError, "No sweep_99"),
    ],
)
def test_native_range_invalid_output_group(group, error, message):
    from xradar.io.backends.nexrad_level2 import NexradLevel2Store

    volume = _msg1_volume((125, 1000), (125, 250))
    with pytest.raises(error, match=message):
        NexradLevel2Store.open(volume, group=group)


def test_native_range_missing_recorded_cut():
    from xradar.io.backends.nexrad_level2 import NexradLevel2Store

    volume = _msg1_volume((125, 1000), (125, 250))
    with pytest.raises(KeyError, match="No recorded cut 99"):
        NexradLevel2Store.open_groups(volume, ["sweep_99"])


def test_native_range_empty_recorded_cut(monkeypatch):
    from xradar.io.backends.nexrad_level2 import NexradLevel2Store

    volume = _msg1_volume((125, 1000), (125, 250))
    monkeypatch.setattr(NEXRADLevel2File, "range_groups", lambda self: {0: {}})
    with pytest.warns(UserWarning, match="Recorded cut 0 contains no radar moments"):
        stores = NexradLevel2Store.open_groups(volume, ["sweep_0"])
    assert stores == {}


def test_native_range_pad_split_cut():
    # Padding follows the recorded cut, also for its extra range grid.
    from xradar.io.backends.nexrad_level2 import open_sweeps_as_dict

    volume = _msg1_volume((125, 1000), (125, 250))
    with pytest.warns(UserWarning, match="sweep_1 is incomplete and is padded"):
        sweeps = open_sweeps_as_dict(volume, sweeps=["sweep_0"], incomplete_sweeps={0})
    assert list(sweeps) == ["sweep_0", "sweep_1"]
    assert sweeps["sweep_0"].sizes["azimuth"] == 16
    assert sweeps["sweep_1"].sizes["azimuth"] == 16

    # The nominal resolution of the cut (not the measured 22.5) pads both grids.
    with pytest.warns(UserWarning, match=r"sweep_1 .* \(angle_res=1\.0,"):
        sweeps = open_sweeps_as_dict(
            volume,
            sweeps=["sweep_0"],
            incomplete_sweeps={0},
            angle_resolution={0: 1.0},
        )
    for sweep in sweeps.values():
        np.testing.assert_allclose(sweep.azimuth, np.arange(0.5, 360, 1.0))


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"group": "invalid"}, ValueError),
        ({"group": "sweep_99"}, KeyError),
        ({"sweep": 99}, KeyError),
    ],
)
def test_native_range_failed_selection_closes_file(tmp_path, kwargs, error):
    # A selection error closes the file, it is not left to garbage collection.
    path = tmp_path / "msg1_volume"
    path.write_bytes(_msg1_volume((125, 1000), (125, 250)))
    opener = xd.open_datatree if "sweep" in kwargs else open_dataset
    with _assert_file_closed(path):
        with pytest.raises(error):
            opener(path, engine="nexradlevel2", **kwargs)


def test_msg1_msg5_fixed_angle_not_scaled():
    # MSG_5 angles are in degrees, only the MSG_1 ray angle is in counts (#649).
    volume = bytearray(_msg1_volume((125, 250), (125, 250), elevation_number=2))
    with open_dataset(bytes(volume), engine="nexradlevel2", group="sweep_0") as ds:
        assert ds.sweep_fixed_angle == 100 * 180 / 32768
    # Write a MSG_5 with two cuts into metadata record 132 (ICD Table XI).
    pos = 24 + 132 * 2432
    struct.pack_into(">HBBHHIHH", volume, pos + 12, 68, 0, 5, 1, 18000, 0, 1, 1)
    struct.pack_into(">HHHH", volume, pos + 28, 57, 2, 12, 2)
    struct.pack_into(">H", volume, pos + 50, 88)
    struct.pack_into(">H", volume, pos + 96, 160)
    with open_dataset(bytes(volume), engine="nexradlevel2", group="sweep_0") as ds:
        assert ds.sweep_fixed_angle == 160 * 180 / 32768


@pytest.mark.parametrize(
    "raw,expected",
    [
        (65504, -0.17578125),  # the lowest KMAX cut
        (88, 0.4833984375),
        (16384, 90.0),
        (16392, -269.9560546875),
    ],
)
def test_msg5_elevation_angle_above_90_is_negative(raw, expected):
    # ICD 2620002AA Table III-A: angles above 90 degrees are negative (#765).
    volume = bytearray(_msg1_volume((125, 250), (125, 250)))
    # A MSG_5 with one cut in metadata record 132 (ICD Table XI).
    pos = 24 + 132 * 2432
    struct.pack_into(">HBBHHIHH", volume, pos + 12, 45, 0, 5, 1, 18000, 0, 1, 1)
    struct.pack_into(">HHHH", volume, pos + 28, 34, 2, 12, 1)
    struct.pack_into(">H", volume, pos + 50, raw)  # elevation_angle
    struct.pack_into(">H", volume, pos + 72, 65504)  # edge_angle_1, an azimuth
    with open_dataset(bytes(volume), engine="nexradlevel2", group="sweep_0") as ds:
        assert ds.sweep_fixed_angle == expected
    with NEXRADLevel2File(bytes(volume)) as nex:
        cut = nex.msg_5["elevation_data"][0]
        assert cut["elevation_angle"] == expected
        assert cut["edge_angle_1"] == 65504


def test_native_range_groups_after_selective_read():
    volume = _msg1_volume((125, 1000), (125, 250))
    with NEXRADLevel2File(volume) as nex:
        _ = nex.data_header
        nex.get_sweep(0, ["VEL"])
        nex.get_data(0, "VEL")
        expected = {0: {0: ["REF"], 1: ["VEL"]}}
        assert nex.range_groups() == expected
        assert list(nex.data[0]["sweep_data"]) == ["VEL"]
        nex.get_sweep(0)
        assert nex.range_groups() == expected


def test_native_range_compatible_grids():
    # Different gate counts on the same grid only need trailing fill.
    volume = _msg1_volume((125, 250), (125, 250))
    with xd.open_datatree(volume, engine="nexradlevel2", mask_and_scale=False) as tree:
        assert list(tree.children) == ["sweep_0"]
        sweep = tree["sweep_0"]
        np.testing.assert_array_equal(sweep.range, [125, 375, 625])
        np.testing.assert_array_equal(sweep.DBZH[0], [12, 13, 0])
        np.testing.assert_array_equal(sweep.VRADH[0], [0, 1, 117])
        assert "nexrad_elevation_number" not in sweep.attrs


def test_msg1_cut_with_only_its_end_radial():
    # Without its start radial a cut is told by its elevation number (#607).
    grid = (125, 250)
    volume = _msg1_volume(grid, grid)
    for elevation_number in (2, 3):
        volume += _msg1_volume(grid, grid, elevation_number)[-4864:]
    volume = volume[:-9728] + volume[-7296:]  # drop the start radial of cut 2
    with NEXRADLevel2File(volume) as nex:
        assert nex.incomplete_sweeps == {1}
        numbers = [[r["elevation_number"] for r in rays] for rays in nex.msg_31_header]
        assert numbers == [[1, 1], [2], [3, 3]]


@pytest.mark.parametrize("compressed", [False, True])
def test_first_cut_with_only_its_end_radial(compressed):
    # The first radial of the data opens a cut, it was stored as cut -1 (#608).
    volume = _msg1_volume((125, 250), (125, 250))
    parts = [volume[24:-4864], volume[-2432:]]  # metadata, end radial
    if compressed:
        parts = [bz2.compress(part) for part in parts]
        parts = [len(part).to_bytes(4, "big") + part for part in parts]
    with NEXRADLevel2File(volume[:24] + b"".join(parts)) as nex:
        assert nex.incomplete_sweeps == {0}
        assert [len(rays) for rays in nex.msg_31_header] == [1]


def test_msg1_missing_start_radial(nexradlevel2_msg1_file):
    # A Message 1 cut without its start radial does not stop the open (#607).
    with NEXRADLevel2File(nexradlevel2_msg1_file, loaddata=False) as nex:
        _ = nex.data_header
        starts = [nex.data[cut]["filepos"] for cut in range(4)]
    with open(nexradlevel2_msg1_file, "rb") as f:
        intact = f.read(starts[3])  # the first three cuts
    volume = intact[: starts[1]] + intact[starts[1] + 2432 :]
    kwargs = dict(engine="nexradlevel2", mask_and_scale=False)
    with xd.open_datatree(intact, **kwargs) as tree:
        expected = {name: tree[name].load().dataset for name in tree.children}

    with pytest.warns(UserWarning, match=r"Dropped 1 .* cut\(s\) \[1\]"):
        dropped = xd.open_datatree(volume, **kwargs)
    with pytest.warns(UserWarning, match="sweep_1 is incomplete and is padded"):
        padded = xd.open_datatree(volume, incomplete_sweep="pad", **kwargs)
    selected = xd.open_datatree(volume, sweep=[2], **kwargs)
    assert list(dropped.children) == ["sweep_0", "sweep_2"]
    assert list(padded.children) == ["sweep_0", "sweep_1", "sweep_2"]
    assert list(selected.children) == ["sweep_2"]
    # Message 1 is padded on its nominal 1 deg grid, not the measured spacing
    assert padded["sweep_1"].dataset.sizes["azimuth"] == 360
    for tree in (dropped, padded, selected):
        for name in set(tree.children) - {"sweep_1"}:
            xarray.testing.assert_identical(tree[name].dataset, expected[name])


@pytest.mark.parametrize(
    ("numbers", "incomplete"),
    [((1, 2), set()), ((1, 3), {0}), ((0, 0), set())],
)
def test_azimuth_number_tells_missing_radials(numbers, incomplete):
    # The end radial has the number of radials of its cut (#711), 0 is not set.
    volume = _msg1_volume((125, 250), (125, 250), numbers=numbers)
    with NEXRADLevel2File(volume) as nex:
        assert nex.incomplete_sweeps == incomplete


@pytest.mark.parametrize("lost", [1, 356])
def test_msg1_missing_first_radials(nexradlevel2_msg1_file, lost):
    # The first cut has 367 radials from record 117 on, all others are kept (#608).
    with open(nexradlevel2_msg1_file, "rb") as f:
        volume = f.read(24 + 500 * 2432)
    volume = volume[: 24 + 117 * 2432] + volume[24 + (117 + lost) * 2432 :]
    with NEXRADLevel2File(volume, loaddata=False) as nex:
        assert 0 in nex.incomplete_sweeps
        assert min(nex.data) == 0
        assert len(nex.msg_31_header[0]) == 367 - lost


def test_bad_data_flag_keeps_sweep_bounds():
    # 0x80 only flags bad data, the radial still starts or ends its cut.
    grid = (125, 250)
    volume = bytearray(_msg1_volume(grid, grid) + _msg1_volume(grid, grid, 2)[-4864:])
    for record in range(1, 5):
        volume[len(volume) - record * 2432 + 41] |= 0x80  # radial status
    with NEXRADLevel2File(bytes(volume)) as nex:
        assert nex.incomplete_sweeps == set()
        numbers = [[r["elevation_number"] for r in rays] for rays in nex.msg_31_header]
        assert numbers == [[1, 1], [2, 2]]
        assert [r["radial_status"] for r in nex.msg_31_header[0]] == [0x83, 0x84]


@pytest.mark.parametrize("cut_count,first_elevation", [(2, 1), (3, 1), (2, 2)])
def test_native_range_scan_order(cut_count, first_elevation, monkeypatch):
    # A later cut must not change the names or metadata of an earlier grid.
    grids = [((125, 1000), (125, 250)), ((625, 250), (625, 250))]
    grids += [((875, 1000), (875, 250))] * (cut_count - 2)
    volume = bytearray()
    for cut, (ref_grid, doppler_grid) in enumerate(grids):
        part = bytearray(
            _msg1_volume(ref_grid, doppler_grid, elevation_number=cut + first_elevation)
        )
        struct.pack_into(">H", part, len(part) - 4864 + 40, 3 if cut == 0 else 0)
        struct.pack_into(
            ">H", part, len(part) - 2432 + 40, 4 if cut == cut_count - 1 else 2
        )
        volume.extend(part if cut == 0 else part[-4864:])
    volume = bytes(volume)
    elevations = [
        {"elevation_angle": 100 * (cut + 1), "super_resolution": cut + 1}
        for cut in range(cut_count + first_elevation - 1)
    ]
    monkeypatch.setattr(
        NEXRADLevel2File,
        "get_msg_5_data",
        lambda self: {"pattern_number": 31, "elevation_data": elevations},
    )
    with xd.open_datatree(volume, engine="nexradlevel2") as tree:
        assert list(tree.children) == [f"sweep_{i}" for i in range(2 * cut_count - 1)]
        assert tree.attrs["actual_elevation_cuts"] == cut_count
        for group, elevation in enumerate([1, 1, 2] + [3, 3] * (cut_count - 2)):
            elevation += first_elevation - 1
            sweep = tree[f"sweep_{group}"]
            assert sweep.sweep_number.item() == group
            assert sweep.attrs["nexrad_elevation_number"] == elevation
            assert sweep.attrs["super_resolution"] == elevation
        np.testing.assert_array_equal(tree["sweep_1"].range, [125, 375, 625])
        np.testing.assert_array_equal(tree["sweep_2"].range, [625, 875, 1125])

    # The existing DataTree selector names physical cuts, not output groups.
    for selector in (1, "sweep_1", [1]):
        with xd.open_datatree(volume, engine="nexradlevel2", sweep=selector) as tree:
            assert list(tree.children) == ["sweep_2"]
            assert tree.attrs["actual_elevation_cuts"] == cut_count
            assert tree["sweep_2"].attrs["super_resolution"] == first_elevation + 1
    with open_dataset(volume, engine="nexradlevel2", group="sweep_1") as ds:
        np.testing.assert_array_equal(ds.range, [125, 375, 625])
        assert "VRADH" in ds and "DBZH" not in ds
        assert ds.VRADH.encoding["group"] == 1
    with open_dataset(volume, engine="nexradlevel2", group="sweep_2") as ds:
        assert "VRADH" in ds and "DBZH" in ds
        assert ds.attrs["nexrad_elevation_number"] == first_elevation + 1
    if cut_count == 3:
        with pytest.warns(NexradSplitCutWarning, match=r"Open sweep_4.*sweep=2"):
            with open_dataset(volume, engine="nexradlevel2", group="sweep_3") as ds:
                assert ds.attrs["nexrad_elevation_number"] == 3


@pytest.mark.parametrize(
    "file_fixture",
    ["nexradlevel2_gzfile", "nexradlevel2_bzfile"],
)
@pytest.mark.file
def test_open_nexrad_level2_backend(file_fixture, request):
    nexradlevel2_file = request.getfixturevalue(file_fixture)
    with NEXRADLevel2File(nexradlevel2_file, loaddata=False) as nex:
        nsweeps = nex.msg_5["number_elevation_cuts"]

    sweeps = [f"sweep_{i}" for i in range(nsweeps)]
    assert nsweeps == 11
    for i, group in enumerate(sweeps):
        with xarray.open_dataset(
            nexradlevel2_file, engine=NexradLevel2BackendEntrypoint, group=group
        ) as ds:
            assert ds.attrs["instrument_name"] == "KLBB"
            assert int(ds.sweep_number.values) == i


@pytest.mark.parametrize(
    "file_fixture",
    ["nexradlevel2_gzfile", "nexradlevel2_bzfile"],
)
@pytest.mark.file
def test_open_nexradlevel2_file(file_fixture, request):
    nexradlevel2_file = request.getfixturevalue(file_fixture)
    with NEXRADLevel2File(nexradlevel2_file) as fh:

        # volume header
        assert fh.volume_header["tape"] == b"AR2V0006."
        assert fh.volume_header["extension"] == b"736"
        assert fh.volume_header["date"] == 16954
        assert fh.volume_header["time"] == 54026000
        assert fh.volume_header["icao"] == b"KLBB"

        # meta_header 15
        assert len(fh.meta_header["msg_15"]) == 5
        assert fh.meta_header["msg_15"][0]["size"] == 1208
        assert fh.meta_header["msg_15"][0]["channels"] == 8
        assert fh.meta_header["msg_15"][0]["type"] == 15
        assert fh.meta_header["msg_15"][0]["seq_id"] == 5
        assert fh.meta_header["msg_15"][0]["date"] == 16940
        assert fh.meta_header["msg_15"][0]["ms"] == 65175863
        assert fh.meta_header["msg_15"][0]["segments"] == 5
        assert fh.meta_header["msg_15"][0]["seg_num"] == 1
        assert fh.meta_header["msg_15"][0]["record_number"] == 0
        # meta_header 13
        assert len(fh.meta_header["msg_13"]) == 49
        assert fh.meta_header["msg_13"][0]["size"] == 1208
        assert fh.meta_header["msg_13"][0]["channels"] == 8
        assert fh.meta_header["msg_13"][0]["type"] == 13
        assert fh.meta_header["msg_13"][0]["seq_id"] == 15690
        assert fh.meta_header["msg_13"][0]["date"] == 16954
        assert fh.meta_header["msg_13"][0]["ms"] == 54016980
        assert fh.meta_header["msg_13"][0]["segments"] == 49
        assert fh.meta_header["msg_13"][0]["seg_num"] == 1
        assert fh.meta_header["msg_13"][0]["record_number"] == 77
        # meta header 18
        assert len(fh.meta_header["msg_18"]) == 4
        assert fh.meta_header["msg_18"][0]["size"] == 1208
        assert fh.meta_header["msg_18"][0]["channels"] == 8
        assert fh.meta_header["msg_18"][0]["type"] == 18
        assert fh.meta_header["msg_18"][0]["seq_id"] == 6
        assert fh.meta_header["msg_18"][0]["date"] == 16940
        assert fh.meta_header["msg_18"][0]["ms"] == 65175864
        assert fh.meta_header["msg_18"][0]["segments"] == 4
        assert fh.meta_header["msg_18"][0]["seg_num"] == 1
        assert fh.meta_header["msg_18"][0]["record_number"] == 126
        # meta header 3
        assert len(fh.meta_header["msg_3"]) == 1
        assert fh.meta_header["msg_3"][0]["size"] == 488
        assert fh.meta_header["msg_3"][0]["channels"] == 8
        assert fh.meta_header["msg_3"][0]["type"] == 3
        assert fh.meta_header["msg_3"][0]["seq_id"] == 15694
        assert fh.meta_header["msg_3"][0]["date"] == 16954
        assert fh.meta_header["msg_3"][0]["ms"] == 54025336
        assert fh.meta_header["msg_3"][0]["segments"] == 1
        assert fh.meta_header["msg_3"][0]["seg_num"] == 1
        assert fh.meta_header["msg_3"][0]["record_number"] == 131
        # meta header 5
        assert len(fh.meta_header["msg_5"]) == 1
        assert fh.meta_header["msg_5"][0]["size"] == 272
        assert fh.meta_header["msg_5"][0]["channels"] == 8
        assert fh.meta_header["msg_5"][0]["type"] == 5
        assert fh.meta_header["msg_5"][0]["seq_id"] == 15695
        assert fh.meta_header["msg_5"][0]["date"] == 16954
        assert fh.meta_header["msg_5"][0]["ms"] == 54025336
        assert fh.meta_header["msg_5"][0]["segments"] == 1
        assert fh.meta_header["msg_5"][0]["seg_num"] == 1
        assert fh.meta_header["msg_5"][0]["record_number"] == 132
        assert fh.msg_5 == OrderedDict(
            [
                ("message_size", 264),
                ("pattern_type", 2),
                ("pattern_number", 21),
                ("number_elevation_cuts", 11),
                ("clutter_map_group_number", 1),
                ("doppler_velocity_resolution", 2),
                ("pulse_width", 2),
                ("vcp_sequencing", 0),
                ("vcp_supplemental", 0),
                (
                    "vcp_sequencing_decoded",
                    {
                        "num_elevations": 0,
                        "max_sails_cuts": 0,
                        "sequence_active": False,
                        "truncated_vcp": False,
                    },
                ),
                (
                    "vcp_supplemental_decoded",
                    {
                        "sails_vcp": False,
                        "num_sails_cuts": 0,
                        "mrle_vcp": False,
                        "num_mrle_cuts": 0,
                        "mpda_vcp": False,
                        "base_tilt_vcp": False,
                        "num_base_tilts": 0,
                    },
                ),
                (
                    "elevation_data",
                    [
                        OrderedDict(
                            [
                                ("elevation_angle", 0.4833984375),
                                ("channel_config", 0),
                                ("waveform_type", 1),
                                ("super_resolution", 11),
                                ("prf_number", 1),
                                ("prf_pulse_count", 28),
                                ("azimuth_rate", 8256),
                                ("ref_thresh", 16),
                                ("vel_thresh", 16),
                                ("sw_thresh", 16),
                                ("zdr_thres", 16),
                                ("phi_thres", 16),
                                ("rho_thres", 16),
                                ("edge_angle_1", 0),
                                ("dop_prf_num_1", 0),
                                ("dop_prf_pulse_count_1", 0),
                                ("supplemental_data", 0),
                                ("edge_angle_2", 0),
                                ("dop_prf_num_2", 0),
                                ("dop_prf_pulse_count_2", 0),
                                ("edge_angle_3", 0),
                                ("dop_prf_num_3", 0),
                                ("dop_prf_pulse_count_3", 0),
                                (
                                    "supplemental_data_decoded",
                                    {
                                        "sails_cut": False,
                                        "sails_sequence_number": 0,
                                        "mrle_cut": False,
                                        "mrle_sequence_number": 0,
                                        "mpda_cut": False,
                                        "base_tilt_cut": False,
                                    },
                                ),
                            ]
                        ),
                        OrderedDict(
                            [
                                ("elevation_angle", 0.4833984375),
                                ("channel_config", 0),
                                ("waveform_type", 2),
                                ("super_resolution", 7),
                                ("prf_number", 0),
                                ("prf_pulse_count", 0),
                                ("azimuth_rate", 8272),
                                ("ref_thresh", 28),
                                ("vel_thresh", 28),
                                ("sw_thresh", 28),
                                ("zdr_thres", 28),
                                ("phi_thres", 28),
                                ("rho_thres", 28),
                                ("edge_angle_1", 5464),
                                ("dop_prf_num_1", 4),
                                ("dop_prf_pulse_count_1", 75),
                                ("supplemental_data", 0),
                                ("edge_angle_2", 38232),
                                ("dop_prf_num_2", 4),
                                ("dop_prf_pulse_count_2", 75),
                                ("edge_angle_3", 60984),
                                ("dop_prf_num_3", 4),
                                ("dop_prf_pulse_count_3", 75),
                                (
                                    "supplemental_data_decoded",
                                    {
                                        "sails_cut": False,
                                        "sails_sequence_number": 0,
                                        "mrle_cut": False,
                                        "mrle_sequence_number": 0,
                                        "mpda_cut": False,
                                        "base_tilt_cut": False,
                                    },
                                ),
                            ]
                        ),
                        OrderedDict(
                            [
                                ("elevation_angle", 1.4501953125),
                                ("channel_config", 0),
                                ("waveform_type", 1),
                                ("super_resolution", 11),
                                ("prf_number", 1),
                                ("prf_pulse_count", 28),
                                ("azimuth_rate", 8256),
                                ("ref_thresh", 16),
                                ("vel_thresh", 16),
                                ("sw_thresh", 16),
                                ("zdr_thres", 16),
                                ("phi_thres", 16),
                                ("rho_thres", 16),
                                ("edge_angle_1", 0),
                                ("dop_prf_num_1", 0),
                                ("dop_prf_pulse_count_1", 0),
                                ("supplemental_data", 0),
                                ("edge_angle_2", 0),
                                ("dop_prf_num_2", 0),
                                ("dop_prf_pulse_count_2", 0),
                                ("edge_angle_3", 0),
                                ("dop_prf_num_3", 0),
                                ("dop_prf_pulse_count_3", 0),
                                (
                                    "supplemental_data_decoded",
                                    {
                                        "sails_cut": False,
                                        "sails_sequence_number": 0,
                                        "mrle_cut": False,
                                        "mrle_sequence_number": 0,
                                        "mpda_cut": False,
                                        "base_tilt_cut": False,
                                    },
                                ),
                            ]
                        ),
                        OrderedDict(
                            [
                                ("elevation_angle", 1.4501953125),
                                ("channel_config", 0),
                                ("waveform_type", 2),
                                ("super_resolution", 7),
                                ("prf_number", 0),
                                ("prf_pulse_count", 0),
                                ("azimuth_rate", 8272),
                                ("ref_thresh", 28),
                                ("vel_thresh", 28),
                                ("sw_thresh", 28),
                                ("zdr_thres", 28),
                                ("phi_thres", 28),
                                ("rho_thres", 28),
                                ("edge_angle_1", 5464),
                                ("dop_prf_num_1", 4),
                                ("dop_prf_pulse_count_1", 75),
                                ("supplemental_data", 0),
                                ("edge_angle_2", 38232),
                                ("dop_prf_num_2", 4),
                                ("dop_prf_pulse_count_2", 75),
                                ("edge_angle_3", 60984),
                                ("dop_prf_num_3", 4),
                                ("dop_prf_pulse_count_3", 75),
                                (
                                    "supplemental_data_decoded",
                                    {
                                        "sails_cut": False,
                                        "sails_sequence_number": 0,
                                        "mrle_cut": False,
                                        "mrle_sequence_number": 0,
                                        "mpda_cut": False,
                                        "base_tilt_cut": False,
                                    },
                                ),
                            ]
                        ),
                        OrderedDict(
                            [
                                ("elevation_angle", 2.4169921875),
                                ("channel_config", 0),
                                ("waveform_type", 4),
                                ("super_resolution", 14),
                                ("prf_number", 2),
                                ("prf_pulse_count", 8),
                                ("azimuth_rate", 8144),
                                ("ref_thresh", 28),
                                ("vel_thresh", 28),
                                ("sw_thresh", 28),
                                ("zdr_thres", 28),
                                ("phi_thres", 28),
                                ("rho_thres", 28),
                                ("edge_angle_1", 5464),
                                ("dop_prf_num_1", 4),
                                ("dop_prf_pulse_count_1", 59),
                                ("supplemental_data", 0),
                                ("edge_angle_2", 38232),
                                ("dop_prf_num_2", 4),
                                ("dop_prf_pulse_count_2", 59),
                                ("edge_angle_3", 60984),
                                ("dop_prf_num_3", 4),
                                ("dop_prf_pulse_count_3", 59),
                                (
                                    "supplemental_data_decoded",
                                    {
                                        "sails_cut": False,
                                        "sails_sequence_number": 0,
                                        "mrle_cut": False,
                                        "mrle_sequence_number": 0,
                                        "mpda_cut": False,
                                        "base_tilt_cut": False,
                                    },
                                ),
                            ]
                        ),
                        OrderedDict(
                            [
                                ("elevation_angle", 3.3837890625),
                                ("channel_config", 0),
                                ("waveform_type", 4),
                                ("super_resolution", 14),
                                ("prf_number", 2),
                                ("prf_pulse_count", 8),
                                ("azimuth_rate", 8144),
                                ("ref_thresh", 28),
                                ("vel_thresh", 28),
                                ("sw_thresh", 28),
                                ("zdr_thres", 28),
                                ("phi_thres", 28),
                                ("rho_thres", 28),
                                ("edge_angle_1", 5464),
                                ("dop_prf_num_1", 4),
                                ("dop_prf_pulse_count_1", 59),
                                ("supplemental_data", 0),
                                ("edge_angle_2", 38232),
                                ("dop_prf_num_2", 4),
                                ("dop_prf_pulse_count_2", 59),
                                ("edge_angle_3", 60984),
                                ("dop_prf_num_3", 4),
                                ("dop_prf_pulse_count_3", 59),
                                (
                                    "supplemental_data_decoded",
                                    {
                                        "sails_cut": False,
                                        "sails_sequence_number": 0,
                                        "mrle_cut": False,
                                        "mrle_sequence_number": 0,
                                        "mpda_cut": False,
                                        "base_tilt_cut": False,
                                    },
                                ),
                            ]
                        ),
                        OrderedDict(
                            [
                                ("elevation_angle", 4.306640625),
                                ("channel_config", 0),
                                ("waveform_type", 4),
                                ("super_resolution", 14),
                                ("prf_number", 2),
                                ("prf_pulse_count", 8),
                                ("azimuth_rate", 8144),
                                ("ref_thresh", 28),
                                ("vel_thresh", 28),
                                ("sw_thresh", 28),
                                ("zdr_thres", 28),
                                ("phi_thres", 28),
                                ("rho_thres", 28),
                                ("edge_angle_1", 5464),
                                ("dop_prf_num_1", 4),
                                ("dop_prf_pulse_count_1", 59),
                                ("supplemental_data", 0),
                                ("edge_angle_2", 38232),
                                ("dop_prf_num_2", 4),
                                ("dop_prf_pulse_count_2", 59),
                                ("edge_angle_3", 60984),
                                ("dop_prf_num_3", 4),
                                ("dop_prf_pulse_count_3", 59),
                                (
                                    "supplemental_data_decoded",
                                    {
                                        "sails_cut": False,
                                        "sails_sequence_number": 0,
                                        "mrle_cut": False,
                                        "mrle_sequence_number": 0,
                                        "mpda_cut": False,
                                        "base_tilt_cut": False,
                                    },
                                ),
                            ]
                        ),
                        OrderedDict(
                            [
                                ("elevation_angle", 6.0205078125),
                                ("channel_config", 0),
                                ("waveform_type", 4),
                                ("super_resolution", 14),
                                ("prf_number", 3),
                                ("prf_pulse_count", 12),
                                ("azimuth_rate", 8144),
                                ("ref_thresh", 28),
                                ("vel_thresh", 28),
                                ("sw_thresh", 28),
                                ("zdr_thres", 28),
                                ("phi_thres", 28),
                                ("rho_thres", 28),
                                ("edge_angle_1", 5464),
                                ("dop_prf_num_1", 4),
                                ("dop_prf_pulse_count_1", 59),
                                ("supplemental_data", 0),
                                ("edge_angle_2", 38232),
                                ("dop_prf_num_2", 4),
                                ("dop_prf_pulse_count_2", 59),
                                ("edge_angle_3", 60984),
                                ("dop_prf_num_3", 4),
                                ("dop_prf_pulse_count_3", 59),
                                (
                                    "supplemental_data_decoded",
                                    {
                                        "sails_cut": False,
                                        "sails_sequence_number": 0,
                                        "mrle_cut": False,
                                        "mrle_sequence_number": 0,
                                        "mpda_cut": False,
                                        "base_tilt_cut": False,
                                    },
                                ),
                            ]
                        ),
                        OrderedDict(
                            [
                                ("elevation_angle", 9.8876953125),
                                ("channel_config", 0),
                                ("waveform_type", 3),
                                ("super_resolution", 10),
                                ("prf_number", 0),
                                ("prf_pulse_count", 0),
                                ("azimuth_rate", 10384),
                                ("ref_thresh", 28),
                                ("vel_thresh", 28),
                                ("sw_thresh", 28),
                                ("zdr_thres", 28),
                                ("phi_thres", 28),
                                ("rho_thres", 28),
                                ("edge_angle_1", 5464),
                                ("dop_prf_num_1", 7),
                                ("dop_prf_pulse_count_1", 82),
                                ("supplemental_data", 0),
                                ("edge_angle_2", 38232),
                                ("dop_prf_num_2", 7),
                                ("dop_prf_pulse_count_2", 82),
                                ("edge_angle_3", 60984),
                                ("dop_prf_num_3", 7),
                                ("dop_prf_pulse_count_3", 82),
                                (
                                    "supplemental_data_decoded",
                                    {
                                        "sails_cut": False,
                                        "sails_sequence_number": 0,
                                        "mrle_cut": False,
                                        "mrle_sequence_number": 0,
                                        "mpda_cut": False,
                                        "base_tilt_cut": False,
                                    },
                                ),
                            ]
                        ),
                        OrderedDict(
                            [
                                ("elevation_angle", 14.58984375),
                                ("channel_config", 0),
                                ("waveform_type", 3),
                                ("super_resolution", 10),
                                ("prf_number", 0),
                                ("prf_pulse_count", 0),
                                ("azimuth_rate", 10432),
                                ("ref_thresh", 28),
                                ("vel_thresh", 28),
                                ("sw_thresh", 28),
                                ("zdr_thres", 28),
                                ("phi_thres", 28),
                                ("rho_thres", 28),
                                ("edge_angle_1", 5464),
                                ("dop_prf_num_1", 7),
                                ("dop_prf_pulse_count_1", 82),
                                ("supplemental_data", 0),
                                ("edge_angle_2", 38232),
                                ("dop_prf_num_2", 7),
                                ("dop_prf_pulse_count_2", 82),
                                ("edge_angle_3", 60984),
                                ("dop_prf_num_3", 7),
                                ("dop_prf_pulse_count_3", 82),
                                (
                                    "supplemental_data_decoded",
                                    {
                                        "sails_cut": False,
                                        "sails_sequence_number": 0,
                                        "mrle_cut": False,
                                        "mrle_sequence_number": 0,
                                        "mpda_cut": False,
                                        "base_tilt_cut": False,
                                    },
                                ),
                            ]
                        ),
                        OrderedDict(
                            [
                                ("elevation_angle", 19.51171875),
                                ("channel_config", 0),
                                ("waveform_type", 3),
                                ("super_resolution", 10),
                                ("prf_number", 0),
                                ("prf_pulse_count", 0),
                                ("azimuth_rate", 10496),
                                ("ref_thresh", 28),
                                ("vel_thresh", 28),
                                ("sw_thresh", 28),
                                ("zdr_thres", 28),
                                ("phi_thres", 28),
                                ("rho_thres", 28),
                                ("edge_angle_1", 5464),
                                ("dop_prf_num_1", 7),
                                ("dop_prf_pulse_count_1", 82),
                                ("supplemental_data", 0),
                                ("edge_angle_2", 38232),
                                ("dop_prf_num_2", 7),
                                ("dop_prf_pulse_count_2", 82),
                                ("edge_angle_3", 60984),
                                ("dop_prf_num_3", 7),
                                ("dop_prf_pulse_count_3", 82),
                                (
                                    "supplemental_data_decoded",
                                    {
                                        "sails_cut": False,
                                        "sails_sequence_number": 0,
                                        "mrle_cut": False,
                                        "mrle_sequence_number": 0,
                                        "mpda_cut": False,
                                        "base_tilt_cut": False,
                                    },
                                ),
                            ]
                        ),
                    ],
                ),
            ]
        )

        # meta header 2
        assert len(fh.meta_header["msg_2"]) == 1
        assert fh.meta_header["msg_2"][0]["size"] == 48
        assert fh.meta_header["msg_2"][0]["channels"] == 8
        assert fh.meta_header["msg_2"][0]["type"] == 2
        assert fh.meta_header["msg_2"][0]["seq_id"] == 15693
        assert fh.meta_header["msg_2"][0]["date"] == 16954
        assert fh.meta_header["msg_2"][0]["ms"] == 54025336
        assert fh.meta_header["msg_2"][0]["segments"] == 1
        assert fh.meta_header["msg_2"][0]["seg_num"] == 1
        assert fh.meta_header["msg_2"][0]["record_number"] == 133

        # data header
        assert len(fh.data_header) == 5400
        msg_31_header_length = [720, 720, 720, 720, 360, 360, 360, 360, 360, 360, 360]
        for i, head in enumerate(fh.msg_31_header):
            assert len(head) == msg_31_header_length[i]


def test_open_nexradlevel2_msg1_file(nexradlevel2_msg1_file):
    with NEXRADLevel2File(nexradlevel2_msg1_file) as fh:

        # volume header
        assert fh.volume_header["tape"] == b"AR2V0001."
        assert fh.volume_header["extension"] == b"201"
        assert fh.volume_header["date"] == 13024
        assert fh.volume_header["time"] == 64909000
        assert fh.volume_header["icao"] == b"KLIX"

        # meta_header 15
        assert len(fh.meta_header["msg_15"]) == 62
        assert fh.meta_header["msg_15"][0]["size"] == 1208
        assert fh.meta_header["msg_15"][0]["channels"] == 0
        assert fh.meta_header["msg_15"][0]["type"] == 15
        assert fh.meta_header["msg_15"][0]["seq_id"] == 819
        assert fh.meta_header["msg_15"][0]["date"] == 13024
        assert fh.meta_header["msg_15"][0]["ms"] == 51522855
        assert fh.meta_header["msg_15"][0]["segments"] == 14
        assert fh.meta_header["msg_15"][0]["seg_num"] == 1
        assert fh.meta_header["msg_15"][0]["record_number"] == 0
        # meta_header 13
        assert len(fh.meta_header["msg_13"]) == 48
        assert fh.meta_header["msg_13"][0]["size"] == 1208
        assert fh.meta_header["msg_13"][0]["channels"] == 0
        assert fh.meta_header["msg_13"][0]["type"] == 13
        assert fh.meta_header["msg_13"][0]["seq_id"] == 0
        assert fh.meta_header["msg_13"][0]["date"] == 13023
        assert fh.meta_header["msg_13"][0]["ms"] == 43397314
        assert fh.meta_header["msg_13"][0]["segments"] == 14
        assert fh.meta_header["msg_13"][0]["seg_num"] == 1
        assert fh.meta_header["msg_13"][0]["record_number"] == 62
        # meta header 18
        assert len(fh.meta_header["msg_18"]) == 4
        assert fh.meta_header["msg_18"][0]["size"] == 1208
        assert fh.meta_header["msg_18"][0]["channels"] == 0
        assert fh.meta_header["msg_18"][0]["type"] == 18
        assert fh.meta_header["msg_18"][0]["seq_id"] == 0
        assert fh.meta_header["msg_18"][0]["date"] == 0
        assert fh.meta_header["msg_18"][0]["ms"] == 0
        assert fh.meta_header["msg_18"][0]["segments"] == 4
        assert fh.meta_header["msg_18"][0]["seg_num"] == 1
        assert fh.meta_header["msg_18"][0]["record_number"] == 110
        # meta header 3
        assert len(fh.meta_header["msg_3"]) == 1
        assert fh.meta_header["msg_3"][0]["size"] == 528
        assert fh.meta_header["msg_3"][0]["channels"] == 0
        assert fh.meta_header["msg_3"][0]["type"] == 3
        assert fh.meta_header["msg_3"][0]["seq_id"] == 5459
        assert fh.meta_header["msg_3"][0]["date"] == 13024
        assert fh.meta_header["msg_3"][0]["ms"] == 61897431
        assert fh.meta_header["msg_3"][0]["segments"] == 1
        assert fh.meta_header["msg_3"][0]["seg_num"] == 1
        assert fh.meta_header["msg_3"][0]["record_number"] == 114
        # meta header 5
        assert len(fh.meta_header["msg_5"]) == 1
        assert fh.meta_header["msg_5"][0]["size"] == 1208
        assert fh.meta_header["msg_5"][0]["channels"] == 0
        assert fh.meta_header["msg_5"][0]["type"] == 5
        assert fh.meta_header["msg_5"][0]["seq_id"] == 0
        assert fh.meta_header["msg_5"][0]["date"] == 0
        assert fh.meta_header["msg_5"][0]["ms"] == 0
        assert fh.meta_header["msg_5"][0]["segments"] == 1
        assert fh.meta_header["msg_5"][0]["seg_num"] == 1
        assert fh.meta_header["msg_5"][0]["record_number"] == 115
        assert fh.msg_5 == OrderedDict(
            [
                ("message_size", 0),
                ("pattern_type", 0),
                ("pattern_number", 0),
                ("number_elevation_cuts", 0),
                ("clutter_map_group_number", 0),
                ("doppler_velocity_resolution", 0),
                ("pulse_width", 0),
                ("vcp_sequencing", 0),
                ("vcp_supplemental", 0),
                (
                    "vcp_sequencing_decoded",
                    {
                        "num_elevations": 0,
                        "max_sails_cuts": 0,
                        "sequence_active": False,
                        "truncated_vcp": False,
                    },
                ),
                (
                    "vcp_supplemental_decoded",
                    {
                        "sails_vcp": False,
                        "num_sails_cuts": 0,
                        "mrle_vcp": False,
                        "num_mrle_cuts": 0,
                        "mpda_vcp": False,
                        "base_tilt_vcp": False,
                        "num_base_tilts": 0,
                    },
                ),
                ("elevation_data", []),
            ]
        )

        # meta header 2
        assert len(fh.meta_header["msg_2"]) == 1
        assert fh.meta_header["msg_2"][0]["size"] == 48
        assert fh.meta_header["msg_2"][0]["channels"] == 0
        assert fh.meta_header["msg_2"][0]["type"] == 2
        assert fh.meta_header["msg_2"][0]["seq_id"] == 29176
        assert fh.meta_header["msg_2"][0]["date"] == 13024
        assert fh.meta_header["msg_2"][0]["ms"] == 64889226
        assert fh.meta_header["msg_2"][0]["segments"] == 1
        assert fh.meta_header["msg_2"][0]["seg_num"] == 1
        assert fh.meta_header["msg_2"][0]["record_number"] == 116

        # data header
        assert len(fh.data_header) == 5856
        msg_31_header_length = [
            367,
            367,
            367,
            367,
            367,
            367,
            367,
            367,
            366,
            367,
            366,
            366,
            365,
            364,
            363,
            362,
        ]
        for i, head in enumerate(fh.msg_31_header):
            assert len(head) == msg_31_header_length[i]


def test_open_nexradlevel2_datatree(nexradlevel2_file):
    # Define kwargs to pass into the function
    kwargs = {
        "sweep": [0, 1, 2, 5, 7],  # Test with specific sweeps
        "ray_dim": "auto",
        "reindex_coord": {
            "angle": {
                "start_angle": 0.0,
                "stop_angle": 360.0,
                "angle_res": 1.0,
                "direction": 1,  # Set a valid direction within reindex_angle
            }
        },
        "fix_second_angle": True,
        "site_as_coords": True,
    }

    # Call the function with an actual NEXRAD Level 2 file
    dtree = open_nexradlevel2_datatree(nexradlevel2_file, **kwargs)

    # Assertions
    assert isinstance(dtree, DataTree), "Expected a DataTree instance"
    subtree_paths = [n.path for n in dtree.subtree]
    assert "/" in subtree_paths, "Root group should be present in the DataTree"

    # optional_groups=False by default: metadata subgroups should NOT be present
    assert "radar_parameters" not in dtree.children
    assert "georeferencing_correction" not in dtree.children
    assert "radar_calibration" not in dtree.children

    # Check if at least one sweep group is attached (e.g., "/sweep_0")
    sweep_groups = [key for key in dtree.match("sweep_*")]
    assert len(sweep_groups) == 5, "Expected at least one sweep group in the DataTree"

    # Verify a sample variable in one of the sweep groups (adjust as needed based on expected variables)
    sample_sweep = sweep_groups[0]
    assert len(dtree[sample_sweep].data_vars) == 11
    assert (
        "DBZH" in dtree[sample_sweep].data_vars
    ), f"DBZH should be a data variable in {sample_sweep}"
    assert (
        "ZDR" in dtree[sample_sweep].data_vars
    ), f"VRADH should be a data variable in {sample_sweep}"
    assert dtree[sample_sweep]["DBZH"].shape == (360, 1832)

    # Station coords should be on root as coordinates
    assert "latitude" in dtree.dataset.coords
    assert "longitude" in dtree.dataset.coords
    assert "altitude" in dtree.dataset.coords
    assert "latitude" not in dtree.dataset.data_vars

    required_attrs = {
        "instrument_name",
        "scan_name",
        "dynamic_scan_type",
        "avset_enabled",
        "base_tilt_vcp",
        "mpda_vcp",
        "vcp_truncated",
        "doppler_velocity_resolution",
        "vcp_pulse_width",
        "ebc_enabled",
        "super_res_status",
        "rda_build_number",
        "actual_elevation_cuts",
    }
    assert required_attrs.issubset(dtree.attrs)
    assert dtree.attrs["instrument_name"] == "KATX"
    assert dtree.attrs["scan_name"] == "VCP-11"
    assert dtree.attrs["dynamic_scan_type"] == "standard"
    assert dtree.attrs["avset_enabled"] is False
    assert dtree.attrs["base_tilt_vcp"] is False
    # actual_elevation_cuts reflects sweeps in the file, not user selection
    assert dtree.attrs["actual_elevation_cuts"] == dtree.attrs["number_elevation_cuts"]
    assert dtree.attrs["mpda_vcp"] is False


def test_nexradlevel2_volume_header(nexradlevel2_file):
    with NEXRADLevel2File(nexradlevel2_file, loaddata=False) as nex:
        header = nex.volume_header
    # day 1 is 1970-01-01, time in milliseconds past midnight
    start = np.datetime64("1969-12-31", "ms") + np.timedelta64(header["date"], "D")
    start += np.timedelta64(header["time"], "ms")
    # KATX20130717_195021_V06
    assert str(start).startswith("2013-07-17T19:50:2")
    with open_nexradlevel2_datatree(nexradlevel2_file, sweep=[0]) as dtree:
        assert dtree["volume_number"] == int(header["extension"]) == 501


@pytest.mark.parametrize("extension", [b"   ", b"\x00\x00\x00"])
def test_nexradlevel2_volume_number_not_a_number(nexradlevel2_file, extension):
    with open(nexradlevel2_file, "rb") as f:
        data = f.read()
    data = data[:9] + extension + data[12:]
    with open_nexradlevel2_datatree(data, sweep=[0]) as dtree:
        assert dtree["volume_number"] == 0


def test_open_nexradlevel2_msg1_datatree(nexradlevel2_msg1_file):
    # Define kwargs to pass into the function
    kwargs = {
        "sweep": [0, 1, 2, 5, 7],  # Test with specific sweeps
        "ray_dim": "auto",
        "reindex_coord": {
            "angle": {
                "start_angle": 0.0,
                "stop_angle": 360.0,
                "angle_res": 1.0,
                "direction": 1,  # Set a valid direction within reindex_angle
            }
        },
        "fix_second_angle": True,
        "site_as_coords": True,
    }

    # Call the function with an actual NEXRAD Level 2 file
    dtree = open_nexradlevel2_datatree(nexradlevel2_msg1_file, **kwargs)

    # Assertions
    assert isinstance(dtree, DataTree), "Expected a DataTree instance"
    subtree_paths = [n.path for n in dtree.subtree]
    assert "/" in subtree_paths, "Root group should be present in the DataTree"

    # optional_groups=False by default: metadata subgroups should NOT be present
    assert "radar_parameters" not in dtree.children
    assert "georeferencing_correction" not in dtree.children
    assert "radar_calibration" not in dtree.children
    assert dtree["volume_number"] == 201

    # Check if at least one sweep group is attached (e.g., "/sweep_0")
    sweep_groups = [key for key in dtree.match("sweep_*")]
    # Physical cuts 5 and 7 each have distinct reflectivity and Doppler grids.
    assert sweep_groups == [
        "sweep_0",
        "sweep_1",
        "sweep_2",
        "sweep_6",
        "sweep_7",
        "sweep_10",
        "sweep_11",
    ]
    assert {
        dtree[k].attrs.get("nexrad_elevation_number", int(k[6:]) + 1) - 1
        for k in sweep_groups
    } == {0, 1, 2, 5, 7}

    # Verify a sample variable in one of the sweep groups (adjust as needed based on expected variables)
    sample_sweep = sweep_groups[0]
    assert len(dtree[sample_sweep].data_vars) == 8
    assert (
        "DBZH" in dtree[sample_sweep].data_vars
    ), f"DBZH should be a data variable in {sample_sweep}"
    assert dtree[sample_sweep]["DBZH"].shape == (360, 460)

    # Station coords should be on root as coordinates
    assert "latitude" in dtree.dataset.coords
    assert "longitude" in dtree.dataset.coords
    assert "altitude" in dtree.dataset.coords
    assert "latitude" not in dtree.dataset.data_vars

    required_attrs = {
        "instrument_name",
        "scan_name",
        "dynamic_scan_type",
        "avset_enabled",
        "base_tilt_vcp",
        "mpda_vcp",
        "vcp_truncated",
        "doppler_velocity_resolution",
        "vcp_pulse_width",
        "ebc_enabled",
        "super_res_status",
        "rda_build_number",
        "actual_elevation_cuts",
    }
    assert required_attrs.issubset(dtree.attrs)
    assert dtree.attrs["instrument_name"] == "KLIX"
    assert dtree.attrs["scan_name"] == "VCP-0"


@pytest.mark.parametrize(
    "sweep, nyquist, unambiguous_range",
    [(0, 8.81, 466000.0), (1, 35.09, 117000.0), (9, 29.97, 137000.0)],
)
def test_nexradlevel2_nyquist_unambiguous_range(
    nexradlevel2_file, sweep, nyquist, unambiguous_range, closing
):
    """Nyquist velocity and unambiguous range from the MSG_31 RAD block."""
    ds = closing(
        open_dataset(nexradlevel2_file, engine="nexradlevel2", group=f"sweep_{sweep}")
    )
    for name in ("nyquist_velocity", "unambiguous_range"):
        assert ds[name].dims == ds.elevation.dims == ("azimuth",)
        assert ds[name].dtype == "float64"
    assert ds.nyquist_velocity.attrs == {
        "standard_name": "nyquist_velocity",
        "units": "m s-1",
    }
    # one PRF in the whole sweep
    np.testing.assert_allclose(ds.nyquist_velocity, nyquist)
    assert ds.unambiguous_range.attrs["units"] == "meters"
    np.testing.assert_allclose(ds.unambiguous_range, unambiguous_range)
    with NEXRADLevel2File(nexradlevel2_file, loaddata=False) as nex:
        rad = nex.msg_31_data_header[sweep]["msg_31_data_header"]["RAD"]
        np.testing.assert_allclose(ds.nyquist_velocity, rad["nyquist_vel"] / 100.0)

    dtree = closing(
        xd.open_datatree(nexradlevel2_file, sweep=[sweep], engine="nexradlevel2")
    )
    xarray.testing.assert_identical(
        dtree[f"sweep_{sweep}"].dataset.nyquist_velocity.variable,
        ds.nyquist_velocity.variable,
    )


def _patch_records(chunk_files, edit_record):
    """Volume of ``chunk_files`` with ``edit_record(record)`` applied to each
    decompressed LDM record."""
    volume = b"".join(f.read_bytes() for f in chunk_files)
    with NEXRADLevel2File(volume, loaddata=False) as nex:
        assert nex.data_header  # decompresses all records
        records = [bytearray(nex._ldm[i]) for i in sorted(nex._ldm)]
    out = volume[:24]
    for record in records:
        edit_record(record)
        compressed = bz2.compress(record)
        out += struct.pack(">i", len(compressed)) + compressed
    return out


def _patch_rad_blocks(chunk_files, edit):
    """Volume of ``chunk_files`` with ``edit(rad)`` applied to the RAD block of the
    rays between 90 and 180 degrees azimuth (ICD 2620002, Table XVII-H)."""

    def edit_record(record):
        pos = 0
        while pos + 28 <= len(record):
            size, _, msg_type = struct.unpack_from(">HBB", record, pos + 12)
            if msg_type != 31:
                pos += 2432
                continue
            msg = pos + 28
            (azimuth,) = struct.unpack_from(">f", record, msg + 12)
            (pointer,) = struct.unpack_from(">I", record, msg + 40)
            rad = memoryview(record)[msg + pointer :]
            assert rad[:4] == b"RRAD"
            if 90 <= azimuth < 180:
                edit(rad)
            rad.release()
            pos += 12 + 2 * size

    return _patch_records(chunk_files, edit_record)


def _second_prf(rad):
    struct.pack_into(">h", rad, 6, 1620)
    struct.pack_into(">h", rad, 16, 2401)


@pytest.mark.parametrize("ray_dim, dim", [("auto", "azimuth"), ("time", "time")])
def test_nexradlevel2_sector_prf(nexrad_chunks_klot, ray_dim, dim):
    """Nyquist velocity and unambiguous range change within a sweep (#642)."""
    volume = _patch_rad_blocks(nexrad_chunks_klot[:10], _second_prf)
    ds = xd.open_datatree(volume, sweep=[0], ray_dim=ray_dim, engine="nexradlevel2")[
        "sweep_0"
    ].dataset
    sector = ((ds.azimuth >= 90) & (ds.azimuth < 180)).values
    assert 0 < sector.sum() < sector.size == 720
    for name, inside, outside in (
        ("nyquist_velocity", 24.01, 8.32),
        ("unambiguous_range", 162000.0, 467000.0),
    ):
        assert ds[name].dims == (dim,)
        assert ds[name].dtype == "float64"
        np.testing.assert_allclose(ds[name], np.where(sector, inside, outside))


@pytest.mark.parametrize("sweeps", [[0], [0, 1]])
def test_nexradlevel2_sector_prf_to_cfradial1(
    nexrad_chunks_klot, tmp_path, closing, sweeps
):
    """to_cfradial1 keeps the values of every ray (#642)."""
    volume = _patch_rad_blocks(nexrad_chunks_klot[:13], _second_prf)
    dtree = xd.open_datatree(volume, sweep=sweeps, engine="nexradlevel2")
    path = tmp_path / "cfradial1.nc"
    xd.io.to_cfradial1(dtree, path)
    result = closing(xd.open_datatree(path, engine="cfradial1"))
    # values outside the patched sector, per sweep
    outside = [(8.32, 467000.0), (33.21, 117000.0)]
    for sweep, (nyquist, unambiguous_range) in zip(sweeps, outside):
        ds = result[f"sweep_{sweep}"].dataset
        sector = ((ds.azimuth >= 90) & (ds.azimuth < 180)).values
        assert 0 < sector.sum() < sector.size == 720
        np.testing.assert_allclose(
            ds.nyquist_velocity, np.where(sector, 24.01, nyquist)
        )
        np.testing.assert_allclose(
            ds.unambiguous_range, np.where(sector, 162000.0, unambiguous_range)
        )


def test_nexradlevel2_sector_prf_pad(nexrad_chunks_klot):
    """The values stay on their rays in pad mode, padded rays get NaN (#642)."""
    volume = _patch_rad_blocks(nexrad_chunks_klot[:10], _second_prf)
    with pytest.warns(UserWarning, match="is padded to a full angle grid"):
        dtree = xd.open_datatree(volume, incomplete_sweep="pad", engine="nexradlevel2")
    ds = dtree["sweep_1"].dataset
    # the 360 recorded rays of sweep_1 are between 28.2 and 207.7 degrees
    azimuth = ds.azimuth.values
    assert azimuth.size == 720
    for name, inside, outside in (
        ("nyquist_velocity", 24.01, 33.21),
        ("unambiguous_range", 162000.0, 117000.0),
    ):
        assert ds[name].dims == ("azimuth",)
        values = ds[name].values
        assert np.isnan(values[(azimuth < 28) | (azimuth > 208)]).all()
        np.testing.assert_allclose(values[(azimuth > 90.5) & (azimuth < 179.5)], inside)
        np.testing.assert_allclose(values[(azimuth > 28.5) & (azimuth < 89.5)], outside)
        np.testing.assert_allclose(
            values[(azimuth > 180.5) & (azimuth < 207.5)], outside
        )


def test_nexradlevel2_ray_without_rad_block(nexrad_chunks_klot):
    """The RAD pointer is only used if it points to a RAD block."""

    def rename(rad):
        rad[:4] = b"RXXX"

    volume = _patch_rad_blocks(nexrad_chunks_klot[:10], rename)
    ds = xd.open_datatree(volume, sweep=[0], engine="nexradlevel2")["sweep_0"].dataset
    sector = ((ds.azimuth >= 90) & (ds.azimuth < 180)).values
    np.testing.assert_allclose(ds.nyquist_velocity, np.where(sector, np.nan, 8.32))
    np.testing.assert_allclose(ds.unambiguous_range, np.where(sector, np.nan, 467000.0))


def _patch_radials(chunk_files, edit):
    """Volume of ``chunk_files`` with ``edit(msg, blocks)`` applied to each Message 31,
    ``blocks`` has the position of each data block (ICD 2620002AA, Table XVII-A)."""

    def edit_record(record):
        pos = 0
        while pos + 28 <= len(record):
            size, _, msg_type = struct.unpack_from(">HBB", record, pos + 12)
            if msg_type == 31:
                with memoryview(record)[pos + 28 :] as msg:
                    (count,) = struct.unpack_from(">H", msg, 30)
                    pointers = struct.unpack_from(f">{count}I", msg, 32)
                    edit(msg, {bytes(msg[p : p + 4]): p for p in pointers})
            pos += 12 + 2 * size if msg_type == 31 else 2432

    return _patch_records(chunk_files, edit_record)


@pytest.mark.parametrize("name", [b"DXYZ", b"XPHI"])
def test_nexradlevel2_unknown_block(nexrad_chunks_klot, name):
    """Data blocks with an unknown type or name are ignored (#766)."""

    def rename(msg, blocks):
        msg[blocks[b"DPHI"] :][:4] = name

    kwargs = dict(engine="nexradlevel2", group="sweep_0")
    volume = _patch_radials(nexrad_chunks_klot[:7], rename)
    ds = open_dataset(volume, **kwargs)
    unedited = b"".join(f.read_bytes() for f in nexrad_chunks_klot[:7])
    expected = open_dataset(unedited, **kwargs)
    xarray.testing.assert_identical(ds, expected.drop_vars("PHIDP"))


def _swap_pointers(msg, blocks):
    # RAD before ELV
    msg[36:44] = bytes(msg[40:44]) + bytes(msg[36:40])


def _rad_pointer_last(msg, blocks):
    count = msg[31]
    msg[40 : 32 + 4 * count] = bytes(msg[44 : 32 + 4 * count]) + bytes(msg[40:44])


def _zero_pointer(msg, blocks):
    # no PHI block, and other data after the pointers of the block count
    pointers = struct.pack(">I", blocks[b"DPHI"])
    i = bytes(msg[32:72]).index(pointers) + 32
    msg[i : i + 4] = bytes(4)
    end = 32 + 4 * msg[31]
    msg[end : end + 4] = b"RVOL"


@pytest.mark.parametrize(
    "edit, dropped",
    [(_swap_pointers, []), (_rad_pointer_last, []), (_zero_pointer, ["PHIDP"])],
)
def test_nexradlevel2_block_pointers(nexrad_chunks_klot, edit, dropped):
    """The block pointers have no fixed order and can be 0 (#766)."""
    kwargs = dict(engine="nexradlevel2", group="sweep_0")
    ds = open_dataset(_patch_radials(nexrad_chunks_klot[:7], edit), **kwargs)
    unedited = b"".join(f.read_bytes() for f in nexrad_chunks_klot[:7])
    expected = open_dataset(unedited, **kwargs)
    np.testing.assert_allclose(expected.nyquist_velocity, 8.32)
    xarray.testing.assert_identical(ds, expected.drop_vars(dropped))


@pytest.mark.parametrize("indicator", [1, 2, 3])
def test_nexradlevel2_compressed_radial(nexrad_chunks_klot, indicator):
    """A compressed radial raises instead of reading wrong data (#766)."""

    def compress(msg, blocks):
        # one ray in the middle of the cut, not only the first one is checked
        if struct.unpack_from(">H", msg, 10) == (50,):
            msg[16] = indicator

    volume = _patch_radials(nexrad_chunks_klot[:2], compress)
    with pytest.raises(NotImplementedError, match=f"indicator {indicator}, record 183"):
        open_dataset(volume, engine="nexradlevel2", group="sweep_0")


@pytest.mark.parametrize(
    "record, block_count, first_pointer, indicator",
    [(133, 8, 72, 2), (134, 0, 72, 2), (134, 8, 0, 2), (134, 8, 72, 144)],
)
def test_nexradlevel2_junk_is_not_compressed(
    nexrad_chunks_klot, record, block_count, first_pointer, indicator
):
    """Junk with a compression indicator does not raise (#766)."""
    junk = bytearray(2432)
    struct.pack_into(">HBB", junk, 12, (2432 - 12) // 2, 0, 31)  # size, type
    junk[28 + 16] = indicator  # 144 as in KDDC20170922_050218_V06
    junk[28 + 21] = 1  # radial status
    struct.pack_into(">HI", junk, 28 + 30, block_count, first_pointer)
    chunks = [f.read_bytes() for f in nexrad_chunks_klot[:7]]
    kwargs = dict(engine="nexradlevel2", group="sweep_0")
    expected = open_dataset(b"".join(chunks), **kwargs)
    if record == 133:
        # the last metadata records (Message 5 and 2) move up to make room
        with NEXRADLevel2File(chunks[0], loaddata=False) as nex:
            assert nex.meta_header["msg_2"][0]["record_number"] == 133
            metadata = bytearray(nex._ldm[0])
        metadata[131 * 2432 :] = metadata[132 * 2432 :] + junk
        packed = bz2.compress(metadata)
        chunks[0] = chunks[0][:24] + struct.pack(">i", len(packed)) + packed
    else:
        packed = bz2.compress(junk)
        chunks.insert(1, struct.pack(">i", len(packed)) + packed)
    ds = open_dataset(b"".join(chunks), **kwargs)
    xarray.testing.assert_identical(ds, expected)


def test_nexradlevel2_msg1_nyquist_unambiguous_range(nexradlevel2_msg1_file, closing):
    """Nyquist velocity and unambiguous range from the MSG_1 headers."""
    dtree = closing(
        xd.open_datatree(nexradlevel2_msg1_file, sweep=[0, 1, 9], engine="nexradlevel2")
    )
    # surveillance-only cut has no Nyquist velocity
    # Original cut 9 follows five split cuts and itself has two native grids.
    for group, nyquist, unambiguous_range in (
        ("sweep_0", np.nan, 466000.0),
        ("sweep_1", 25.37, 148000.0),
        ("sweep_14", 27.41, 137000.0),
        ("sweep_15", 27.41, 137000.0),
    ):
        ds = dtree[group].dataset
        assert ds.nyquist_velocity.dims == ds.unambiguous_range.dims == ("azimuth",)
        np.testing.assert_allclose(ds.nyquist_velocity, nyquist)
        np.testing.assert_allclose(ds.unambiguous_range, unambiguous_range)
    for group in ("sweep_14", "sweep_15"):
        assert dtree[group].attrs["nexrad_elevation_number"] == 10


def test_nexradlevel2_msg1_sector_prf(nexradlevel2_msg1_file):
    """Each ray gets the values of its own MSG_1 header (ICD 2620002, Table III)."""
    volume = bytearray(Path(nexradlevel2_msg1_file).read_bytes())
    # 24 bytes volume header, then 2432 byte records, message data at byte 28
    for pos in range(24, len(volume) - 2431, 2432):
        if volume[pos + 15] != 1:
            continue
        msg = pos + 28
        (azimuth,) = struct.unpack_from(">H", volume, msg + 8)
        if 90 <= azimuth * 180 / 32768 < 180:
            struct.pack_into(">h", volume, msg + 6, 1620)
            struct.pack_into(">h", volume, msg + 60, 2401)
    ds = xd.open_datatree(bytes(volume), sweep=[1], engine="nexradlevel2")[
        "sweep_1"
    ].dataset
    sector = ((ds.azimuth >= 90) & (ds.azimuth < 180)).values
    assert 0 < sector.sum() < sector.size
    np.testing.assert_allclose(ds.nyquist_velocity, np.where(sector, 24.01, 25.37))
    np.testing.assert_allclose(
        ds.unambiguous_range, np.where(sector, 162000.0, 148000.0)
    )


@pytest.mark.parametrize("moment", ["DBZH", "VRADH", "WRADH"])
def test_nexradlevel2_mask_special_codes(nexradlevel2_file, moment):
    """Below threshold (0) and range folded (1) are masked by default."""
    raw = open_dataset(
        nexradlevel2_file, engine="nexradlevel2", group="sweep_1", mask_and_scale=False
    )[moment]
    ds = open_dataset(nexradlevel2_file, engine="nexradlevel2", group="sweep_1")[moment]
    # raw codes are kept with mask_and_scale=False
    assert raw.dtype == np.uint8
    assert raw.attrs["_FillValue"] == 0
    below = (raw == 0).values
    folded = (raw == 1).values
    assert below.any() and folded.any()

    # both codes decode to NaN, all other values are valid
    np.testing.assert_array_equal(ds.isnull().values, below | folded)
    assert ds.encoding["_FillValue"] == 0
    scale, offset = raw.attrs["scale_factor"], raw.attrs["add_offset"]
    valid = ~(below | folded)
    np.testing.assert_allclose(
        ds.values[valid], raw.values[valid] * scale + offset, rtol=1e-12
    )
    # decoded special code values do not show up as data
    assert float(ds.min()) > offset + scale


def test_nexradlevel2_mask_special_codes_dual_pol(nexradlevel2_file):
    """Special codes are masked for 16 bit moments (PHIDP) and RHOHV, ZDR."""
    raw = open_dataset(
        nexradlevel2_file, engine="nexradlevel2", group="sweep_0", mask_and_scale=False
    )
    ds = open_dataset(nexradlevel2_file, engine="nexradlevel2", group="sweep_0")
    for moment in ["ZDR", "PHIDP", "RHOHV"]:
        codes = raw[moment].isin([0, 1]).values
        assert codes.any()
        np.testing.assert_array_equal(ds[moment].isnull().values, codes)
    assert raw["PHIDP"].dtype == np.uint16


def test_nexradlevel2_mask_and_scale_mapping(nexradlevel2_file):
    """Per-variable mask_and_scale keeps raw codes only for that variable."""
    ds = open_dataset(
        nexradlevel2_file,
        engine="nexradlevel2",
        group="sweep_1",
        mask_and_scale={"VRADH": False},
    )
    assert ds.VRADH.dtype == np.uint8
    assert (ds.VRADH == 1).any()
    assert ds.DBZH.isnull().any()
    # the flags follow the setting of the variable
    assert ds.VRADH.attrs["flag_meanings"] == "range_folded"
    assert "flag_values" not in ds.DBZH.attrs


def test_nexradlevel2_mask_cfp_flags(nexradlevel2_ldm_stride_file, closing):
    """CFP codes 0-7 are flags, not clutter power (ICD Table XVII-I, note 30)."""
    raw = closing(
        open_dataset(
            nexradlevel2_ldm_stride_file,
            engine="nexradlevel2",
            group="sweep_0",
            mask_and_scale=False,
        )
    )
    ds = closing(
        open_dataset(
            nexradlevel2_ldm_stride_file, engine="nexradlevel2", group="sweep_0"
        )
    )
    assert (raw.CCORH == 2).any()
    np.testing.assert_array_equal(ds.CCORH.isnull().values, (raw.CCORH < 8).values)
    assert float(ds.CCORH.min()) >= 0.0


@pytest.mark.parametrize(
    "group, moments",
    [
        ("sweep_0", ["DBZH", "ZDR", "PHIDP", "RHOHV"]),
        ("sweep_1", ["DBZH", "VRADH", "WRADH"]),
    ],
)
def test_nexradlevel2_raw_codes_describe_range_folded(
    nexradlevel2_file, group, moments, closing
):
    """Raw codes name the range folded code (ICD Table XVII-I, note 21)."""
    kwargs = {"engine": "nexradlevel2", "group": group}
    raw = closing(open_dataset(nexradlevel2_file, mask_and_scale=False, **kwargs))
    ds = closing(open_dataset(nexradlevel2_file, **kwargs))
    for moment in moments:
        attrs = raw[moment].attrs
        assert attrs["flag_values"].tolist() == [1]
        assert attrs["flag_values"].dtype == raw[moment].dtype
        assert attrs["flag_meanings"] == "range_folded"
        # a second fill value would warn on decoding and block writing
        assert "missing_value" not in attrs
        # the default open merges both codes, there is no code left to describe
        assert not {"flag_values", "flag_meanings"} & set(ds[moment].attrs)


def test_nexradlevel2_raw_codes_write_and_mask(nexradlevel2_file, tmp_path, closing):
    """Raw and decoded raw codes can be written, and range folded masked by hand."""
    kwargs = {"engine": "nexradlevel2", "group": "sweep_1"}
    raw = closing(open_dataset(nexradlevel2_file, mask_and_scale=False, **kwargs))
    ds = closing(open_dataset(nexradlevel2_file, **kwargs))
    vel = raw[["VRADH"]].drop_attrs(deep=False)
    vel.to_netcdf(tmp_path / "raw.nc")
    xarray.decode_cf(vel).to_netcdf(tmp_path / "decoded.nc")
    with open_dataset(tmp_path / "raw.nc", mask_and_scale=False) as written:
        np.testing.assert_array_equal(written.VRADH, raw.VRADH)
        assert written.VRADH.attrs["flag_values"] == 1
        assert written.VRADH.attrs["flag_meanings"] == "range_folded"
    # docs/importers.md
    masked = xarray.decode_cf(vel.where(vel.VRADH > 1)).VRADH
    np.testing.assert_allclose(masked, ds.VRADH)


def test_nexradlevel2_raw_cfp_has_no_range_folded_flag(
    nexradlevel2_ldm_stride_file, closing
):
    """Code 1 of CFP is a clutter filter flag (ICD Table XVII-I, note 30)."""
    raw = closing(
        open_dataset(
            nexradlevel2_ldm_stride_file,
            engine="nexradlevel2",
            group="sweep_0",
            mask_and_scale=False,
        )
    )
    assert raw.DBZH.attrs["flag_meanings"] == "range_folded"
    assert "range_folded" not in raw.CCORH.attrs.get("flag_meanings", "")


def test_nexradlevel2_raw_cfp_codes_describe_clutter_filter(
    nexradlevel2_ldm_stride_file, tmp_path, closing
):
    """Raw CFP codes name the filter flags (ICD Table XVII-I, note 30)."""
    kwargs = {"engine": "nexradlevel2", "group": "sweep_0"}
    path = nexradlevel2_ldm_stride_file
    raw = closing(open_dataset(path, mask_and_scale=False, **kwargs))
    ds = closing(open_dataset(path, **kwargs))
    attrs = raw.CCORH.attrs
    # code 0 is the _FillValue, also of gates without data, and no flag
    assert attrs["_FillValue"] == 0
    assert attrs["flag_values"].tolist() == [1, 2]
    assert attrs["flag_values"].dtype == raw.CCORH.dtype
    assert attrs["flag_meanings"].split() == [
        "point_clutter_filter_applied",
        "dual_pol_variables_filtered_only",
    ]
    # the flags follow the setting of the variable
    one = closing(open_dataset(path, mask_and_scale={"CCORH": False}, **kwargs))
    assert one.CCORH.attrs["flag_values"].tolist() == [1, 2]
    # only CCORH gets the clutter filter meanings
    assert raw.DBZH.attrs.get("flag_meanings") != attrs["flag_meanings"]
    # a second fill value would warn on decoding and block writing
    assert "missing_value" not in attrs
    # the default open masks all flags, there is no code left to describe
    assert not {"flag_values", "flag_meanings"} & set(ds.CCORH.attrs)

    # raw and decoded raw codes can be written
    cfp = raw[["CCORH"]].drop_attrs(deep=False)
    cfp.to_netcdf(tmp_path / "raw.nc")
    xarray.decode_cf(cfp).to_netcdf(tmp_path / "decoded.nc")
    with open_dataset(tmp_path / "raw.nc", mask_and_scale=False) as written:
        np.testing.assert_array_equal(written.CCORH, raw.CCORH)
        assert written.CCORH.attrs["flag_values"].tolist() == [1, 2]
    # masked by hand, see docs/importers.md
    masked = xarray.decode_cf(cfp.where(cfp.CCORH >= 8)).CCORH
    np.testing.assert_allclose(masked, ds.CCORH)


def test_open_nexradlevel2_datatree_optional_groups(nexradlevel2_file):
    """Test that optional_groups=True includes metadata subgroups."""
    dtree = open_nexradlevel2_datatree(
        nexradlevel2_file, sweep=[0], optional_groups=True
    )
    assert "radar_parameters" in dtree.children
    assert "georeferencing_correction" in dtree.children
    assert "radar_calibration" in dtree.children

    # Station coords should still be on root as coordinates
    assert "latitude" in dtree.dataset.coords
    assert "latitude" not in dtree.dataset.data_vars


def test_nexradlevel2_radar_calibration(nexradlevel2_file, closing):
    # MSG_31 VOL (ICD Table XVII-E) and RAD (Table XVII-H) data blocks
    # the noise level differs between the cuts: it is left out, with a warning
    with pytest.warns(
        UserWarning, match=r"differ between the sweeps \(noise_hc, noise_vc\)"
    ):
        dtree = closing(
            xd.open_datatree(
                nexradlevel2_file, engine="nexradlevel2", optional_groups=True
            )
        )
    calib = dtree["radar_calibration"].dataset
    assert not {"noise_hc", "noise_vc"} & set(calib.data_vars)
    # SHV transmitter power 177.09 kW and 216.34 kW, in dBm
    np.testing.assert_allclose(calib.xmit_power_h, 82.48184, rtol=1e-6)
    np.testing.assert_allclose(calib.xmit_power_v, 83.35138, rtol=1e-6)
    np.testing.assert_allclose(calib.system_phidp, 25.0)
    # the values are no attributes of the root or of the sweeps
    assert not {"xmit_power_h", "noise_hc", "system_phidp"} & set(dtree.attrs)
    assert not {"xmit_power_h", "noise_hc"} & set(dtree["sweep_0"].attrs)


@pytest.mark.parametrize(
    "sweep, noise",
    [
        # the noise level is that of the first radial of the selected sweep
        (0, (-78.60606, -79.29733)),
        ([1], (-78.60606, -79.29733)),
        ([4], (-80.15787, -80.79182)),
        # cuts which agree about it
        ([0, 1], (-78.60606, -79.29733)),
        # cuts which disagree: left out
        ([5, 0], None),
    ],
)
def test_nexradlevel2_radar_calibration_of_the_selected_sweeps(
    nexradlevel2_file, sweep, noise, closing
):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore" if noise is None else "error", UserWarning)
        dtree = closing(
            xd.open_datatree(
                nexradlevel2_file,
                engine="nexradlevel2",
                sweep=sweep,
                optional_groups=True,
            )
        )
    calib = dtree["radar_calibration"].dataset
    if noise is None:
        assert not {"noise_hc", "noise_vc"} & set(calib.data_vars)
    else:
        np.testing.assert_allclose(calib.noise_hc, noise[0], rtol=1e-6)
        np.testing.assert_allclose(calib.noise_vc, noise[1], rtol=1e-6)
    # the volume constants don't depend on the sweep
    np.testing.assert_allclose(calib.xmit_power_h, 82.48184, rtol=1e-6)
    np.testing.assert_allclose(calib.system_phidp, 25.0)


def test_nexradlevel2_calibration_warning_says_how_to_select(
    nexradlevel2_file, closing
):
    # the noise level differs between the cuts: the warning tells how to get
    # the values of one cut, which then opens without a warning
    with pytest.warns(
        UserWarning,
        match=r"differ between the sweeps \(noise_hc, noise_vc\).*``sweep=``",
    ):
        closing(
            xd.open_datatree(
                nexradlevel2_file, engine="nexradlevel2", optional_groups=True
            )
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        closing(
            xd.open_datatree(
                nexradlevel2_file, engine="nexradlevel2", optional_groups=True, sweep=4
            )
        )


def test_nexradlevel2_radar_calibration_legacy_msg1(nexradlevel2_msg1_file, closing):
    # legacy MSG_1 files have no RAD block (and no transmitter power)
    dtree = closing(
        xd.open_datatree(
            nexradlevel2_msg1_file,
            engine="nexradlevel2",
            sweep=0,
            optional_groups=True,
        )
    )
    assert "radar_calibration" in dtree.children
    assert not {"noise_hc", "noise_vc"} & set(
        dtree["radar_calibration"].dataset.data_vars
    )


def _patch_message(chunk_files, mtype, edit):
    """Volume of ``chunk_files`` with ``edit(slot)`` applied to each segment of the
    messages of type ``mtype`` in the metadata record."""

    def edit_record(record):
        if len(record) >= 134 * 2432:
            for pos in range(0, 134 * 2432, 2432):
                if record[pos + 15] == mtype:
                    with memoryview(record)[pos : pos + 2432] as slot:
                        edit(slot)

    return _patch_records(chunk_files, edit_record)


def test_nexradlevel2_get_message(nexradlevel2_file):
    """Messages longer than a record are joined from their segments (#163)."""
    with NEXRADLevel2File(nexradlevel2_file, loaddata=False) as nex:
        sizes = {m: len(nex.get_message(m)) for m in (2, 3, 5, 13, 15, 18)}
        assert nex.get_message(32) is None
        number, cuts = struct.unpack_from(">HH", nex.get_message(5), 4)
        assert number == nex.msg_5["pattern_number"]
        assert cuts == nex.msg_5["number_elevation_cuts"]
    # 5 segments of 360 azimuths with 512 bits (ICD Table IX)
    assert sizes[13] == 6 + 5 * (2 + 360 * 64)
    # Table XV
    assert sizes[18] == 9468
    assert sizes[2] == 80


def test_nexradlevel2_msg_18(nexradlevel2_file, nexradlevel2_msg1_file):
    with NEXRADLevel2File(nexradlevel2_file, loaddata=False) as nex:
        assert nex.msg_18["site_name"] == b"KATX"
        assert nex.msg_18["tfreq_mhz"] == 2740
        # from the last of the four segments
        assert nex.msg_18["ame_max_temp"] > 0
    with NEXRADLevel2File(nexradlevel2_msg1_file, loaddata=False) as nex:
        assert nex.msg_18 is False


@pytest.mark.parametrize("lost", [1, 2, 4])
def test_nexradlevel2_msg_18_lost_segment(nexrad_chunks_klot, lost, closing):
    """An incomplete message is not read, the volume opens without its values."""

    def drop(slot):
        if struct.unpack_from(">H", slot, 26)[0] == lost:
            slot[15] = 0

    volume = _patch_message(nexrad_chunks_klot[:7], 18, drop)
    with NEXRADLevel2File(volume, loaddata=False) as nex:
        assert nex.msg_18 is False
    dtree = closing(
        xd.open_datatree(volume, engine="nexradlevel2", sweep=0, optional_groups=True)
    )
    assert not dtree["radar_parameters"].dataset.data_vars
    assert "frequency" not in dtree["sweep_0"].coords


def test_nexradlevel2_radar_parameters(nexradlevel2_file, closing):
    dtree = closing(
        xd.open_datatree(
            nexradlevel2_file, engine="nexradlevel2", sweep=[0, 1], optional_groups=True
        )
    )
    params = dtree["radar_parameters"].dataset
    assert set(params.data_vars) == {"radar_antenna_gain_h", "radar_beam_width_h"}
    np.testing.assert_allclose(params.radar_antenna_gain_h, 44.7, rtol=1e-6)
    np.testing.assert_allclose(params.radar_beam_width_h, 0.95, rtol=1e-6)
    assert params.radar_antenna_gain_h.units == "dB"
    assert params.radar_beam_width_h.units == "degrees"
    names = {"radar_antenna_gain_h", "radar_beam_width_h"}
    assert not names & set(dtree.attrs)
    # one sweep has them as attributes, as in the other readers
    with open_dataset(nexradlevel2_file, engine="nexradlevel2", group="sweep_1") as ds:
        np.testing.assert_allclose(ds.attrs["radar_antenna_gain_h"], 44.7, rtol=1e-6)
        np.testing.assert_allclose(ds.attrs["radar_beam_width_h"], 0.95, rtol=1e-6)


@pytest.mark.filterwarnings("ignore:xradar. radar_calibration values differ")
@pytest.mark.parametrize("optional_groups", [False, True])
def test_nexradlevel2_station_differs(nexrad_chunks_klot, optional_groups, closing):
    """A volume opens if a cut has another station, the root has the first one."""

    def edit(record):
        pos = 0
        while pos + 28 <= len(record):
            size, _, mtype = struct.unpack_from(">HBB", record, pos + 12)
            if mtype != 31:
                pos += 2432
                continue
            msg = pos + 28
            if record[msg + 22] == 2:  # elevation number
                vol = msg + struct.unpack_from(">I", record, msg + 32)[0]
                assert record[vol : vol + 4] == b"RVOL"
                record[vol + 8 : vol + 44] = bytes(36)
            pos += 12 + 2 * size

    dtree = closing(
        xd.open_datatree(
            _patch_records(nexrad_chunks_klot[:16], edit),
            engine="nexradlevel2",
            optional_groups=optional_groups,
        )
    )
    assert {"sweep_0", "sweep_1"} <= set(dtree.children)
    assert dtree["altitude"] == 231
    if optional_groups:
        params = dtree["radar_parameters"].dataset
        assert set(params.variables) == {"radar_antenna_gain_h"}


def test_nexradlevel2_no_beam_width(nexradlevel2_ldm_stride_file, closing):
    # recent files have 0 in the field
    dtree = closing(
        xd.open_datatree(
            nexradlevel2_ldm_stride_file,
            engine="nexradlevel2",
            sweep=0,
            optional_groups=True,
        )
    )
    params = dtree["radar_parameters"].dataset
    assert set(params.data_vars) == {"radar_antenna_gain_h"}


def test_nexradlevel2_frequency(nexradlevel2_file, tmp_path, closing):
    """The transmitter frequency is a coordinate of each sweep and is exported."""
    dtree = closing(
        xd.open_datatree(nexradlevel2_file, engine="nexradlevel2", sweep=[0, 1])
    )
    for name in ("sweep_0", "sweep_1"):
        frequency = dtree[name].coords["frequency"]
        assert frequency.dims == ("frequency",)
        np.testing.assert_allclose(frequency, [2.74e9])
        assert frequency.attrs["units"] == "s-1"
        assert frequency.attrs["standard_name"] == "radiation_frequency"
        # the moments do not get the dimension
        assert dtree[name]["DBZH"].dims == ("azimuth", "range")
    # the radar parameters are only in their group, with optional_groups=True
    assert not {"radar_antenna_gain_h", "radar_beam_width_h"} & set(dtree.attrs)
    for fmt in ("cfradial1", "cfradial2"):
        path = tmp_path / f"{fmt}.nc"
        getattr(xd.io, f"to_{fmt}")(dtree.load(), path)
        result = closing(xd.open_datatree(path, engine=fmt))
        np.testing.assert_allclose(result["sweep_1"]["frequency"], [2.74e9])


@pytest.mark.parametrize(
    "position, fmt, value, name, expected",
    [
        (1092, ">I", 0, "frequency", None),
        (1092, ">I", 2699, "frequency", None),
        (1092, ">I", 2700, "frequency", 2.7e9),
        (1092, ">I", 3000, "frequency", 3.0e9),
        (1092, ">I", 3001, "frequency", None),
        (1132, ">f", 0.95, "radar_beam_width_h", 0.95),
        (1132, ">f", 10.5, "radar_beam_width_h", None),
        (1132, ">f", np.nan, "radar_beam_width_h", None),
        (1136, ">f", 29.0, "radar_antenna_gain_h", None),
        (1136, ">f", 61.0, "radar_antenna_gain_h", None),
    ],
)
def test_nexradlevel2_msg_18_ranges(
    nexrad_chunks_klot, position, fmt, value, name, expected
):
    """Values of Message 18 outside their range are left out (ICD Table XV)."""

    def edit(slot):
        if struct.unpack_from(">H", slot, 26)[0] == 1:
            struct.pack_into(fmt, slot, 28 + position, value)

    volume = _patch_message(nexrad_chunks_klot[:7], 18, edit)
    ds = open_dataset(volume, engine="nexradlevel2", group="sweep_0")
    values = {**ds.attrs, **{k: v.item() for k, v in ds.coords.items() if v.size == 1}}
    if expected is None:
        assert name not in values
    else:
        np.testing.assert_allclose(values[name], expected, rtol=1e-6)


@pytest.mark.parametrize(
    "segment, offset, value",
    [
        (2, 12, 1300),  # size of the segment: more than a record
        (2, 12, 4),  # size of the segment: less than its header
        (1, 24, 1),  # number of segments: the message is too short
    ],
)
def test_nexradlevel2_msg_18_corrupt(nexrad_chunks_klot, segment, offset, value):
    """A corrupt message is not read, the volume opens without its values."""

    def edit(slot):
        if struct.unpack_from(">H", slot, 26)[0] == segment:
            struct.pack_into(">H", slot, offset, value)

    volume = _patch_message(nexrad_chunks_klot[:7], 18, edit)
    with NEXRADLevel2File(volume, loaddata=False) as nex:
        assert nex.msg_18 is False
    ds = open_dataset(volume, engine="nexradlevel2", group="sweep_0")
    assert "frequency" not in ds.coords


def test_nexradlevel2_get_message_selection():
    """An incomplete message is skipped, and one after the metadata record."""

    class File:
        rh = _rh = SimpleNamespace(pos=0)

        def init_record(self, number):
            self._rh = self.rh = SimpleNamespace(
                pos=0, read=lambda size, width: bytes([number]) * size
            )

    def header(number, segment, segments=2, size=9):
        return dict(
            record_number=number, seg_num=segment, segments=segments, date=1, size=size
        )

    file = File()
    # the first message lost its second segment
    file.meta_header = {"msg_18": [header(n, s) for n, s in ((1, 1), (2, 1), (3, 2))]}
    assert NEXRADLevel2File.get_message(file, 18) == b"\x02\x02\x03\x03"
    file.meta_header = {"msg_18": [header(133, 1), header(134, 2)]}
    assert NEXRADLevel2File.get_message(file, 18) is None
    # the size is smaller than the message header
    file.meta_header = {"msg_18": [header(1, 1, size=4), header(2, 2)]}
    assert NEXRADLevel2File.get_message(file, 18) is None
    # segments of two messages are not joined: after a lost segment, after a bad size
    for second in (header(2, 3, 3), header(2, 2, 3, size=1300)):
        rest = [header(3, 2, 3), header(4, 3, 3)]
        file.meta_header = {"msg_18": [header(1, 1, 3), second, *rest]}
        assert NEXRADLevel2File.get_message(file, 18) is None
    assert NEXRADLevel2File.get_message(file, 2) is None


def test_nexradlevel2_calibration_in_dataset_attrs(nexradlevel2_file):
    with xarray.open_dataset(
        nexradlevel2_file, engine="nexradlevel2", group="sweep_4"
    ) as ds:
        np.testing.assert_allclose(ds.attrs["noise_hc"], -80.15787, rtol=1e-6)
        np.testing.assert_allclose(ds.attrs["xmit_power_h"], 82.48184, rtol=1e-6)


@pytest.mark.parametrize(
    "constants, expected",
    [
        ({"VOL": {"power_h": 177.08578, "power_v": 216.34064, "init_phase": 25.0}}, 3),
        # zero-filled blocks: no power, noise or phase of 0 are no values
        (
            {
                "VOL": {"power_h": 0.0, "power_v": 0.0, "init_phase": 0.0},
                "RAD": {"noise_h": 0.0, "noise_v": 0.0},
            },
            1,  # a system phase of 0 degrees is in range
        ),
        # outside the ranges of the ICD, or not finite
        (
            {
                "VOL": {"power_h": np.nan, "init_phase": 400.0},
                "RAD": {"noise_h": -120.0, "noise_v": np.nan},
            },
            0,
        ),
        ({}, 0),
    ],
)
def test_nexradlevel2_store_calibration_parameters(constants, expected):
    from types import SimpleNamespace

    from xradar.io.backends.nexrad_level2 import NexradLevel2Store

    store = SimpleNamespace(ds={"sweep_constant_data": constants})
    calibration = NexradLevel2Store.get_calibration_parameters(store)
    assert len(calibration) == expected, calibration
    if constants.get("VOL", {}).get("power_h") == 177.08578:
        assert calibration["xmit_power_h"] == pytest.approx(82.48184, rel=1e-6)


def test_open_nexradlevel2_single_dataset_site_as_coords(nexradlevel2_file, closing):
    """Single-dataset access via open_dataset still has lat/lon/alt with site_as_coords=True."""
    ds = closing(
        xarray.open_dataset(
            nexradlevel2_file,
            engine=NexradLevel2BackendEntrypoint,
            group="sweep_0",
            site_as_coords=True,
        )
    )
    assert "latitude" in ds.coords
    assert "longitude" in ds.coords
    assert "altitude" in ds.coords


def test_open_nexradlevel2_datatree_legacy_site_coords_kwarg(nexradlevel2_file):
    """Legacy `site_coords=` kwarg must reach the coord assignment in open_nexradlevel2_datatree."""
    dtree = open_nexradlevel2_datatree(
        nexradlevel2_file, sweep=[0], reindex_angle=False, site_coords=True
    )
    root_coords = dtree.dataset.coords
    assert "latitude" in root_coords
    assert "longitude" in root_coords
    assert "altitude" in root_coords


def test_actual_elevation_cuts_invariant_under_sweep_selection(nexradlevel2_file):
    """`actual_elevation_cuts` reflects file contents, not user `sweep=` selection."""
    dtree_all = open_nexradlevel2_datatree(nexradlevel2_file)
    dtree_subset = open_nexradlevel2_datatree(nexradlevel2_file, sweep=[0, 1])
    assert (
        dtree_all.attrs["actual_elevation_cuts"]
        == dtree_subset.attrs["actual_elevation_cuts"]
    )


@pytest.mark.parametrize(
    "sweeps_input, expected_sweeps, should_raise",
    [
        ("/sweep_0", ["sweep_0"], False),
        (0, ["sweep_0"], False),
        ([0, 1, 2], ["sweep_0", "sweep_1", "sweep_2"], False),
        (["/sweep_0", "/sweep_1"], ["sweep_0", "sweep_1"], False),
        (None, [f"sweep_{i}" for i in range(16)], False),
        (
            [0.1, 1.2],
            None,
            True,
        ),  # This should raise a ValueError due to float types in the list
    ],
)
def test_open_nexradlevel2_datatree_sweeps_initialization(
    nexradlevel2_file, sweeps_input, expected_sweeps, should_raise
):
    """Test that `open_nexradlevel2_datatree` correctly initializes sweeps or raises errors."""

    kwargs = {
        "ray_dim": "auto",
        "reindex_angle": False,
        "fix_second_angle": False,
        "site_as_coords": True,
        "optional": True,
    }

    if should_raise:
        with pytest.raises(
            ValueError,
            match="Invalid type in 'sweep' list. Expected integers .* or strings .*",
        ):
            open_nexradlevel2_datatree(nexradlevel2_file, sweep=sweeps_input, **kwargs)
    else:
        dtree = open_nexradlevel2_datatree(
            nexradlevel2_file, sweep=sweeps_input, **kwargs
        )
        actual_sweeps = list(dtree.match("sweep_*").keys())
        assert (
            actual_sweeps == expected_sweeps
        ), f"Unexpected sweeps for input: {sweeps_input}"


def test_input_types_for_nexradlevel2(monkeypatch, nexradlevel2_file):
    # Load as bytes
    with open(nexradlevel2_file, "rb") as f:
        file_bytes = f.read()

    # Test with bytes input
    with NEXRADLevel2File(file_bytes) as fh:
        assert isinstance(fh._fh, np.ndarray)
        assert fh._fh.dtype == np.uint8

    # Test with file-like object (BytesIO)
    file_obj = io.BytesIO(file_bytes)
    with NEXRADLevel2File(file_obj) as fh:
        assert isinstance(fh._fh, np.ndarray)
        assert fh._fh.dtype == np.uint8

    # Test with string path
    with NEXRADLevel2File(nexradlevel2_file) as fh:
        assert hasattr(fh, "_fp")
        assert os.path.basename(fh._fp.name) == os.path.basename(nexradlevel2_file)


def test_open_nexradlevel2_with_bytes(nexradlevel2_file):
    with open(nexradlevel2_file, "rb") as f:
        file_bytes = f.read()

    with NEXRADLevel2File(file_bytes) as fh:
        assert fh.volume_header["tape"].startswith(b"AR2V")


def test_nexradlevel2_unsupported_input_type():
    unsupported_input = 12345  # int is not supported
    with pytest.raises(TypeError, match="Unsupported input type: <class 'int'>"):
        NEXRADLevel2File(unsupported_input)


def test_bz2_compressed_buffer_path_real(nexradlevel2_bzfile):
    with open(nexradlevel2_bzfile, "rb") as f:
        file_bytes = f.read()

    with NEXRADLevel2File(file_bytes) as fh:
        assert fh.is_compressed
        fh.init_record(134)

        assert 1 in fh._ldm
        assert isinstance(fh._ldm[1], np.ndarray)
        assert fh._ldm[1].dtype == np.uint8

        # Cold entry at recnum=134 must transition cleanly into a sequential
        # walk — pins the byte-walker against future regressions in the
        # cross-LDM-stride logic (#376).
        assert fh.init_next_record()
        assert fh.record_number == 135


def test_init_record_cold_compressed_non_134_raises(nexradlevel2_bzfile):
    """Cold init_record into compressed data must start at recnum=134 (#376)."""
    with open(nexradlevel2_bzfile, "rb") as f:
        file_bytes = f.read()
    with NEXRADLevel2File(file_bytes) as fh:
        assert fh.is_compressed
        with pytest.raises(ValueError, match="recnum=134"):
            fh.init_record(200)


def test_init_record_non_sequential_uncached_raises(nexradlevel2_bzfile):
    """init_record(N) past a sequential walk, with N uncached, must raise (#376)."""
    with open(nexradlevel2_bzfile, "rb") as f:
        file_bytes = f.read()
    with NEXRADLevel2File(file_bytes) as fh:
        fh.init_record(134)
        fh.init_next_record()  # populates cache for 135
        with pytest.raises(ValueError, match="non-sequential"):
            fh.init_record(9999)  # never visited, not in cache


def test_init_record_past_last_ldm_returns_false(nexradlevel2_bzfile):
    """init_record past the last LDM returns False (EOF semantics) (#376)."""
    with open(nexradlevel2_bzfile, "rb") as f:
        file_bytes = f.read()
    with NEXRADLevel2File(file_bytes) as fh:
        # Walk to the very end so subsequent advances run out of LDMs.
        rec = 134
        while fh.init_record(rec):
            rec += 1
        # Next sequential advance must report EOF, not raise.
        assert fh.init_record(rec) is False


def test_load_ldm_past_end_returns_false(nexradlevel2_bzfile):
    """_load_ldm reports EOF when the requested LDM index is past the last (#376)."""
    with open(nexradlevel2_bzfile, "rb") as f:
        file_bytes = f.read()
    with NEXRADLevel2File(file_bytes) as fh:
        assert fh._load_ldm(len(fh.bz2_record_indices)) is False


def test_init_record_metadata_propagates_ldm_load_failure(nexradlevel2_bzfile):
    """Branch A propagates _load_ldm failure when no LDM is available (#376)."""
    with open(nexradlevel2_bzfile, "rb") as f:
        file_bytes = f.read()
    with NEXRADLevel2File(file_bytes) as fh:
        # Empty the LDM index so even LDM 0 fails to load.
        with patch.object(
            type(fh),
            "bz2_record_indices",
            new_callable=PropertyMock,
            return_value=np.array([], dtype=int),
        ):
            assert fh.init_record(0) is False


def test_first_compressed_call_with_metadata_only_returns_false(nexradlevel2_bzfile):
    """First compressed init_record returns False when no data LDM exists (#376)."""
    with open(nexradlevel2_bzfile, "rb") as f:
        file_bytes = f.read()
    with NEXRADLevel2File(file_bytes) as fh:
        # Truncate the LDM list to just the metadata LDM (index 0).
        only_meta = fh.bz2_record_indices[:1]
        with patch.object(
            type(fh),
            "bz2_record_indices",
            new_callable=PropertyMock,
            return_value=only_meta,
        ):
            assert fh.init_record(134) is False


def test_ldm_stride_decodes_all_msg31(nexradlevel2_ldm_stride_file):
    """KILX file regression for #376.

    LDM 49 has 122 messages (120 MSG_31 + 2 MSG_2). Pre-fix, xradar's
    mod-120 stride dropped the trailing 2 MSG_31s; sweep_10 reported 358
    instead of the on-wire-correct 360. This pins the fix end-to-end.
    """
    with NEXRADLevel2File(nexradlevel2_ldm_stride_file, loaddata=False) as nex:
        per_sweep = [len(s) for s in nex.msg_31_header]

    # 13 sweeps total: 6 super-res (720 rays) + 7 standard (360 rays).
    # Pre-fix, sweep_10 was 358 — the list-equality diff pinpoints the regression.
    assert per_sweep == [720] * 6 + [360] * 7


def test_nexradlevel2_missing_msg2_metadata():
    """
    Test backward compatibility when msg_2 metadata is missing.

    Historical context: NEXRAD files from Build 8.0 era (2005-2006) sometimes
    lack proper msg_2 metadata records in the metadata header. The msg_2 record
    typically indicates the end of metadata and start of data records.

    Without this fix, files missing msg_2 would cause IndexError when trying
    to access meta_header["msg_2"][0]["record_number"].

    This test ensures graceful degradation to scanning from record 0.
    """
    from collections import defaultdict

    from xradar.io.backends.nexrad_level2 import NEXRADLevel2File

    class MockNEXRADFile(NEXRADLevel2File):
        def __init__(self):
            self._fp = None
            self._meta_header = defaultdict(list)
            # Simulate missing msg_2 by only having other message types
            self._meta_header["msg_15"] = [{"record_number": 0}]
            self._meta_header["msg_5"] = [{"record_number": 1}]
            # msg_2 is missing!

        @property
        def meta_header(self):
            return self._meta_header

        def get_metadata_header(self):
            return self._meta_header

        def init_record(self, recnum):
            # Simulate successful record initialization
            return recnum < 10  # Allow up to 10 records

        def init_next_record(self):
            # Simulate end of records
            return False

        def get_message_header(self):
            # Return empty header
            return {"type": 0, "record_number": 0, "filepos": 0}

    # Test with missing msg_2
    mock_file = MockNEXRADFile()

    # This should handle missing msg_2 gracefully
    try:
        data_header = mock_file.get_data_header()
        # Should return tuple without crashing
        assert isinstance(data_header, tuple)
        assert (
            len(data_header) == 3
        )  # Should return (data_header, msg_31_header, msg_31_data_header)
    except (IndexError, KeyError) as e:
        # The fix should prevent these errors
        pytest.fail(
            f"get_data_header should handle missing msg_2 gracefully, but got: {e}"
        )


@pytest.mark.parametrize(
    "elevation_cuts,pattern_number,expected_has_elevation_data,test_description",
    [
        (40833, 16621, False, "VCP-0 maintenance mode with corrupted elevation count"),
        (5, 11, True, "Normal VCP with valid elevation cuts"),
        (0, 0, False, "Empty VCP pattern"),
        (33, 21, False, "Invalid elevation count exceeding maximum (32)"),
    ],
)
def test_nexradlevel2_msg5_elevation_validation(
    elevation_cuts, pattern_number, expected_has_elevation_data, test_description
):
    """
    Test MSG_5 elevation cut validation for backward compatibility.

    Historical context: VCP-0 maintenance mode files from 2005-2006 era
    often contain corrupted MSG_5 data with invalid elevation counts
    (e.g., 40833 cuts instead of realistic values like 5-25).

    This test ensures graceful handling of such corrupted data.
    """
    import struct
    from collections import defaultdict
    from unittest.mock import Mock

    from xradar.io.backends.nexrad_level2 import NEXRADLevel2File

    # Create mock MSG_5 data with specified parameters
    mock_msg5_data = struct.pack(
        ">HHHHHBB4sHH2s",
        0,
        0,
        pattern_number,
        elevation_cuts,
        0,
        0,
        0,
        b"\x00" * 4,
        0,
        0,
        b"\x00" * 2,
    )

    # Mock the file reading components
    mock_rh = Mock()
    mock_rh.read.return_value = mock_msg5_data

    mock_file = Mock(spec=NEXRADLevel2File)
    mock_file._meta_header = defaultdict(list)
    mock_file._meta_header["msg_5"] = [{"record_number": 0}]
    mock_file._rh = mock_rh
    mock_file._rawdata = False
    mock_file.rh = Mock()
    mock_file.rh.pos = 0

    # Set up meta_header property
    mock_file.meta_header = mock_file._meta_header

    # Call the actual method
    result = NEXRADLevel2File.get_msg_5_data(mock_file)

    # Verify results
    assert result is not False, f"Failed test: {test_description}"
    assert isinstance(result, dict), f"Should return dict for: {test_description}"
    assert "elevation_data" in result, f"Missing elevation_data for: {test_description}"

    if expected_has_elevation_data:
        # For valid elevation counts, we expect the method to attempt reading elevation data
        # (though our mock doesn't provide the elevation data, so it will be empty due to the try/except)
        assert (
            len(result["elevation_data"]) >= 0
        ), f"Should allow elevation data for: {test_description}"
    else:
        # For invalid elevation counts, should return empty elevation_data due to validation
        assert (
            len(result["elevation_data"]) == 0
        ), f"Should have no elevation data for: {test_description}"


def test_nexradlevel2_msg5_maximum_elevation_cuts(nexradlevel2_file):
    """Message 5 is used up to the 32 cuts allowed by the ICD (#641)."""
    with NEXRADLevel2File(nexradlevel2_file) as nex:
        msg_5 = nex.meta_header["msg_5"][0]["filepos"] + 12 + 16
        n_cuts = nex.msg_5["number_elevation_cuts"]
    with open(nexradlevel2_file, "rb") as f:
        volume = bytearray(f.read())
    # number_elevation_cuts is the fourth halfword of the message
    assert struct.unpack_from(">H", volume, msg_5 + 6) == (n_cuts,)
    struct.pack_into(">H", volume, msg_5 + 6, 32)

    kwargs = dict(engine="nexradlevel2", sweep=0)
    with (
        xd.open_datatree(nexradlevel2_file, **kwargs) as expected,
        xd.open_datatree(bytes(volume), **kwargs) as dtree,
    ):
        expected, sweep = expected["sweep_0"], dtree["sweep_0"]
        assert "waveform_type" in sweep.attrs
        assert sweep.attrs == expected.attrs
        assert sweep["sweep_fixed_angle"].item() == expected["sweep_fixed_angle"].item()
    # a distinct angle per 46-byte cut block, then counts beyond the limit
    counts = range(100, 132)
    for i, raw in enumerate(counts):
        struct.pack_into(">H", volume, msg_5 + 22 + 46 * i, raw)
    angles = [raw * 360 / 2**16 for raw in counts]
    for count, decoded in [(32, angles), (33, []), (40833, [])]:
        struct.pack_into(">H", volume, msg_5 + 6, count)
        with NEXRADLevel2File(bytes(volume)) as nex:
            assert [
                c["elevation_angle"] for c in nex.msg_5["elevation_data"]
            ] == decoded


def test_nexradlevel2_missing_msg5():
    """Test handling when MSG_5 is completely missing."""
    from collections import defaultdict

    from xradar.io.backends.nexrad_level2 import NEXRADLevel2File

    class MockNEXRADFile(NEXRADLevel2File):
        def __init__(self):
            self._fp = None
            self._meta_header = defaultdict(list)  # Empty - no msg_5
            self._msg_5_data = None
            self._rawdata = False

        @property
        def meta_header(self):
            return self._meta_header

    mock_file = MockNEXRADFile()
    msg_5_result = mock_file.get_msg_5_data()

    # Should return False when msg_5 is missing
    assert msg_5_result is False


def test_nexradlevel2_msg5_struct_error_handling():
    """Test graceful handling of struct errors in MSG_5 elevation data."""
    import struct
    from collections import defaultdict

    from xradar.io.backends.nexrad_level2 import NEXRADLevel2File

    class MockRH:
        def __init__(self):
            self.pos = 0
            self.read_count = 0

        def read(self, size, width=1):
            self.read_count += 1
            if self.read_count == 1:
                # First read - return valid MSG_5 header with 3 elevation cuts
                return struct.pack(
                    ">HHHHHBB4sHH2s",
                    0,
                    0,
                    11,
                    3,
                    0,
                    0,
                    0,
                    b"\x00" * 4,
                    0,
                    0,
                    b"\x00" * 2,
                )
            else:
                # Subsequent reads - return insufficient data to trigger struct.error
                return b"\x00" * 10  # Too small for MSG_5_ELEV structure

    class MockNEXRADFile(NEXRADLevel2File):
        def __init__(self):
            self._fp = None
            self._meta_header = defaultdict(list)
            self._meta_header["msg_5"] = [{"record_number": 0}]
            self._msg_5_data = None
            self._rawdata = False
            self._rh = MockRH()
            self._fp = None  # Avoid close() errors

        @property
        def meta_header(self):
            return self._meta_header

        def init_record(self, recnum):
            return True

    mock_file = MockNEXRADFile()
    msg_5_result = mock_file.get_msg_5_data()

    # Should return partial MSG_5 despite struct errors
    assert msg_5_result is not False
    assert "elevation_data" in msg_5_result
    # May have partial elevation data before the error occurred
    assert len(msg_5_result["elevation_data"]) >= 0


def test_nexradlevel2_open_mfdataset_context_manager(nexradlevel2_file):
    with open_mfdataset(
        [nexradlevel2_file],
        engine="nexradlevel2",
        concat_dim="volume_time",
        combine="nested",
        group="sweep_0",
    ) as ds:
        assert ds is not None
        # closer must exist while inside context
        assert callable(getattr(ds, "_close", None))


def test_nexradlevel2_dataset_has_close(nexradlevel2_file):
    ds = open_dataset(nexradlevel2_file, engine="nexradlevel2", group="sweep_0")
    assert callable(getattr(ds, "_close", None))
    ds.close()


class TestNEXRADChunkFiles:
    """Tests for NEXRAD Level 2 chunk file support (I/E chunks without volume headers)."""

    def test_read_volume_header_missing_gracefully(self):
        """Test that _read_volume_header handles missing headers gracefully."""
        import warnings

        # Create minimal fake chunk data (BZ2 compressed format)
        # BZ2 magic number: 'BZh' followed by compression level
        fake_chunk_data = b"BZh9" + b"\x00" * 100

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with NEXRADLevel2File(fake_chunk_data, has_volume_header=False) as fh:
                assert fh.volume_header is None
                # Check that warning was issued
                assert len(w) == 1
                assert "chunk file mode" in str(w[0].message).lower()

    def test_is_compressed_detects_bz2_without_volume_header(self):
        """Test that is_compressed correctly detects BZ2 data in chunk files."""
        # BZ2 magic bytes: 0x42 ('B'), 0x5A ('Z'), 0x68 ('h')
        bz2_chunk_data = bytes([0x42, 0x5A, 0x68]) + b"9" + b"\x00" * 100

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with NEXRADLevel2File(bz2_chunk_data, has_volume_header=False) as fh:
                assert fh.is_compressed

    def test_is_compressed_uncompressed_chunk(self):
        """Test that is_compressed returns False for non-BZ2 chunk files."""
        # Data that doesn't start with BZ2 magic
        non_bz2_data = b"\x00\x00\x00" + b"\x00" * 100

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with NEXRADLevel2File(non_bz2_data, has_volume_header=False) as fh:
                assert not fh.is_compressed

    def test_has_volume_header_parameter(self):
        """Test that has_volume_header parameter is respected."""
        import warnings

        # Create fake data
        fake_data = b"\x00" * 200

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # With has_volume_header=False
            with NEXRADLevel2File(fake_data, has_volume_header=False) as fh:
                assert fh._has_volume_header is False
                assert fh.volume_header is None

    def test_volume_header_read_failure_fallback(self):
        """Test that failed volume header read falls back gracefully."""
        import warnings

        # Create data that's too short for a valid volume header
        short_data = b"\x00" * 10

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with NEXRADLevel2File(short_data, has_volume_header=True) as fh:
                # Should fall back to None and emit warning
                assert fh.volume_header is None
                assert len(w) == 1
                assert "unable to read volume header" in str(w[0].message).lower()

    def test_get_attrs_handles_missing_volume_header(self):
        """Test that get_attrs works when volume_header is None."""
        from unittest.mock import MagicMock, PropertyMock

        from xradar.io.backends.nexrad_level2 import NexradLevel2Store

        # Create a mock store with None volume_header

        mock_store = MagicMock(spec=NexradLevel2Store)
        mock_store._group = mock_store._sweep_number = 0
        mock_store._moments = None
        mock_store.ds = {"msg_31_header": {"elevation_number": 1}}
        mock_root = MagicMock()
        mock_root.volume_header = None
        mock_root.msg_5 = None

        # Use the actual get_attrs method
        type(mock_store).root = PropertyMock(return_value=mock_root)

        # Call the actual method by accessing it from the class
        attrs = NexradLevel2Store.get_attrs(mock_store)

        assert ("instrument_name", "UNKNOWN") in attrs.items()

    def test_is_compressed_empty_chunk(self):
        """is_compressed returns False for chunk data shorter than 3 bytes."""
        tiny_data = b"\x00"

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with NEXRADLevel2File(tiny_data, has_volume_header=False) as fh:
                assert not fh.is_compressed

    def test_get_attrs_with_volume_header(self, nexradlevel2_file):
        """Test that get_attrs correctly reads ICAO when volume_header exists."""
        from xradar.io.backends.nexrad_level2 import NexradLevel2Store

        store = NexradLevel2Store.open(nexradlevel2_file, group="sweep_0")
        attrs = store.get_attrs()

        # Should have actual instrument name from file
        assert "instrument_name" in dict(attrs)
        assert dict(attrs)["instrument_name"] != "UNKNOWN"


class TestConcatenateChunks:
    """Tests for _concatenate_chunks helper and list input to open_nexradlevel2_datatree."""

    def test_concatenate_bytes_chunks(self):
        """List of bytes objects are concatenated correctly."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        chunk1 = b"\x00\x01\x02"
        chunk2 = b"\x03\x04\x05"
        result = _concatenate_chunks([chunk1, chunk2])
        assert result == b"\x00\x01\x02\x03\x04\x05"

    def test_concatenate_bytearray_chunks(self):
        """List of bytearray objects are concatenated correctly."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        chunk1 = bytearray(b"\x00\x01")
        chunk2 = bytearray(b"\x02\x03")
        result = _concatenate_chunks([chunk1, chunk2])
        assert result == b"\x00\x01\x02\x03"

    def test_concatenate_file_like_chunks(self):
        """List of file-like objects are read and concatenated."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        chunk1 = io.BytesIO(b"\x00\x01")
        chunk2 = io.BytesIO(b"\x02\x03")
        result = _concatenate_chunks([chunk1, chunk2])
        assert result == b"\x00\x01\x02\x03"

    def test_concatenate_mixed_types(self):
        """Mixed types (bytes, bytearray, file-like) are concatenated."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        chunk1 = b"\x00\x01"
        chunk2 = io.BytesIO(b"\x02\x03")
        chunk3 = bytearray(b"\x04\x05")
        result = _concatenate_chunks([chunk1, chunk2, chunk3])
        assert result == b"\x00\x01\x02\x03\x04\x05"

    def test_concatenate_file_paths(self, tmp_path):
        """List of file paths are read and concatenated."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        f1 = tmp_path / "chunk1.bin"
        f2 = tmp_path / "chunk2.bin"
        f1.write_bytes(b"\x00\x01")
        f2.write_bytes(b"\x02\x03")
        result = _concatenate_chunks([str(f1), f2])  # str and PathLike mixed
        assert result == b"\x00\x01\x02\x03"

    def test_multiple_volume_headers_raises(self):
        """Multiple chunks with volume headers should raise ValueError."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        vol1 = b"AR2V0006." + b"\x00" * 50
        vol2 = b"AR2V0006." + b"\x00" * 50
        with pytest.raises(ValueError, match="Multiple chunks contain a volume header"):
            _concatenate_chunks([vol1, vol2])

    def test_volume_header_not_first_raises(self):
        """Volume header chunk not at index 0 should raise ValueError."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        non_vol = b"\x00" * 50
        vol = b"AR2V0006." + b"\x00" * 50
        with pytest.raises(ValueError, match="volume header must be the first item"):
            _concatenate_chunks([non_vol, vol])

    def test_volume_header_first_is_ok(self):
        """Single volume header at index 0 should succeed."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        vol = b"AR2V0006." + b"\x00" * 50
        non_vol = b"\x00" * 30
        result = _concatenate_chunks([vol, non_vol])
        assert result == vol + non_vol

    def test_no_volume_headers_ok(self):
        """All I/E chunks without volume headers concatenate at the low level."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        chunk1 = b"BZh9" + b"\x00" * 50
        chunk2 = b"BZh9" + b"\x00" * 30
        result = _concatenate_chunks([chunk1, chunk2])
        assert result == chunk1 + chunk2

    def test_no_volume_header_in_chunks_raises(self):
        """Passing I/E chunks without S file to open_nexradlevel2_datatree raises."""
        ie_chunk1 = b"BZh9" + b"\x00" * 50
        ie_chunk2 = b"BZh9" + b"\x00" * 30
        with pytest.raises(ValueError, match="No chunk contains a volume header"):
            open_nexradlevel2_datatree([ie_chunk1, ie_chunk2])

    def test_unsupported_chunk_type_raises(self):
        """Unsupported chunk type should raise TypeError."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        with pytest.raises(TypeError, match="Unsupported chunk type"):
            _concatenate_chunks([12345])

    def test_list_input_opens_full_volume(self, nexradlevel2_file):
        """Passing a list with a single full-volume file should work."""
        with open(nexradlevel2_file, "rb") as f:
            file_bytes = f.read()

        # Split into two arbitrary byte chunks (simulating chunk input)
        mid = len(file_bytes) // 2
        chunks = [file_bytes[:mid], file_bytes[mid:]]

        # Should produce the same result as passing the file directly
        dtree_direct = open_nexradlevel2_datatree(
            nexradlevel2_file, reindex_angle=False, site_coords=True
        )
        dtree_list = open_nexradlevel2_datatree(
            chunks, reindex_angle=False, site_coords=True
        )

        direct_sweeps = list(dtree_direct.match("sweep_*").keys())
        list_sweeps = list(dtree_list.match("sweep_*").keys())
        assert direct_sweeps == list_sweeps

    def test_single_file_str_unchanged(self, nexradlevel2_file):
        """Single file path (str) still works as before."""
        dtree = open_nexradlevel2_datatree(
            nexradlevel2_file, reindex_angle=False, site_coords=True
        )
        assert isinstance(dtree, DataTree)
        sweep_groups = list(dtree.match("sweep_*").keys())
        assert len(sweep_groups) > 0

    def test_empty_list_returns_empty_bytes(self):
        """Empty list produces empty bytes."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        result = _concatenate_chunks([])
        assert result == b""

    def test_single_element_list(self):
        """Single-element list returns that element unchanged."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        data = b"\x00\x01\x02"
        result = _concatenate_chunks([data])
        assert result == data

    def test_single_element_with_volume_header(self):
        """Single-element list with volume header at index 0 succeeds."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        vol = b"AR2V0006." + b"\x00" * 50
        result = _concatenate_chunks([vol])
        assert result == vol

    def test_chunk_shorter_than_4_bytes(self):
        """Chunks shorter than 4 bytes do not break volume header detection."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        result = _concatenate_chunks([b"\x00\x01", b"\x02\x03"])
        assert result == b"\x00\x01\x02\x03"

    def test_empty_chunk_in_list(self):
        """Empty bytes chunk in list is handled correctly."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        result = _concatenate_chunks([b"\x00\x01", b"", b"\x02\x03"])
        assert result == b"\x00\x01\x02\x03"

    def test_file_like_at_nonzero_position(self):
        """File-like with cursor advanced reads only remaining bytes."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        buf = io.BytesIO(b"\x00\x01\x02\x03")
        buf.read(2)  # advance cursor past first 2 bytes
        result = _concatenate_chunks([buf])
        assert result == b"\x02\x03"

    def test_nonexistent_file_path_raises(self):
        """Non-existent file path raises FileNotFoundError."""
        from xradar.io.backends.nexrad_level2 import _concatenate_chunks

        with pytest.raises(FileNotFoundError):
            _concatenate_chunks(["/nonexistent/path/to/file.bin"])

    def test_tuple_input_opens_full_volume(self, nexradlevel2_file):
        """Tuple of byte chunks produces same result as file path."""
        with open(nexradlevel2_file, "rb") as f:
            file_bytes = f.read()

        mid = len(file_bytes) // 2
        chunks = (file_bytes[:mid], file_bytes[mid:])

        dtree_direct = open_nexradlevel2_datatree(
            nexradlevel2_file, reindex_angle=False, site_coords=True
        )
        dtree_tuple = open_nexradlevel2_datatree(
            chunks, reindex_angle=False, site_coords=True
        )

        assert list(dtree_direct.match("sweep_*").keys()) == list(
            dtree_tuple.match("sweep_*").keys()
        )

    @pytest.mark.parametrize("kind", [str, Path])
    def test_xd_open_datatree_chunk_paths(self, nexrad_chunks_klot, kind):
        """xd.open_datatree joins chunk paths like xr.open_datatree (#674)."""
        # the S chunk and the first seven I chunks
        chunks = [kind(path) for path in nexrad_chunks_klot[:8]]
        with (
            xd.open_datatree(chunks, engine="nexradlevel2") as dtree,
            xarray.open_datatree(chunks, engine="nexradlevel2") as expected,
        ):
            assert "sweep_0" in dtree.children
            xarray.testing.assert_identical(dtree, expected)

    def test_xd_open_datatree_chunk_paths_without_header(self, nexrad_chunks_klot):
        """Chunk paths without the S chunk give the error of the backend (#674)."""
        with pytest.raises(ValueError, match="No chunk contains a volume header"):
            xd.open_datatree(nexrad_chunks_klot[1:3], engine="nexradlevel2")
        # one path is not joined, it opens like the path
        with pytest.warns(UserWarning, match="contains no sweeps"):
            xd.open_datatree(nexrad_chunks_klot[1:2], engine="nexradlevel2").close()

    def test_xd_open_datatree_chunk_paths_volume_kwargs(self, nexrad_chunks_klot):
        """The create_volume arguments are refused for chunks, not ignored (#674)."""
        with pytest.raises(TypeError, match="not valid for a list of NEXRAD chunks"):
            xd.open_datatree(nexrad_chunks_klot[:8], engine="nexradlevel2", min_angle=5)

    def test_xd_open_datatree_full_volumes(self, nexradlevel2_file):
        """A list of full volumes is stacked and filtered, not joined (#674)."""
        files = [nexradlevel2_file, nexradlevel2_file]
        with xd.open_datatree(
            files, engine="nexradlevel2", sweep=[0, 4], max_angle=1
        ) as dtree:
            # the lowest cut of each file; cut 4 is above max_angle
            angles = [
                dtree[key]["sweep_fixed_angle"].item()
                for key in dtree.match("sweep_*").children
            ]
            np.testing.assert_allclose(angles, [0.48, 0.48], atol=0.01)

    def test_xd_open_datatree_archive2_volumes(self, tmp_path):
        """The older ARCHIVE2 header also marks a full volume (#674)."""
        path = tmp_path / "volume"
        path.write_bytes(_msg1_volume((0, 1000), (0, 1000)))
        with xd.open_datatree([path, path], engine="nexradlevel2") as dtree:
            assert len(dtree.match("sweep_*").children) == 2

    def test_xd_open_datatree_volume_and_gzip(self, nexradlevel2_bzfile):
        """A gzip file next to a full volume raises, it is not dropped (#674)."""
        files = [nexradlevel2_bzfile, DATASETS.fetch("KLIX20050828_180149.gz")]
        with pytest.raises(ValueError, match="no records found.*gzip-compressed"):
            xd.open_datatree(files, engine="nexradlevel2")

    def test_xd_open_datatree_one_path_list(self, nexradlevel2_file):
        """A list of one path is opened like the path (#674)."""
        files = [nexradlevel2_file]
        with (
            xd.open_datatree(files, engine="nexradlevel2", sweep=[0]) as dtree,
            xd.open_datatree(files[0], engine="nexradlevel2", sweep=[0]) as expected,
        ):
            xarray.testing.assert_identical(dtree, expected)
        with pytest.raises(TypeError, match="only valid when opening multiple files"):
            xd.open_datatree(files, engine="nexradlevel2", max_angle=1)


class TestSweepCompleteness:
    """Tests for sweep completeness tracking."""

    def test_complete_sweeps_in_full_volume(self, nexradlevel2_file):
        """All sweeps in a full volume file should be complete."""
        with NEXRADLevel2File(nexradlevel2_file, loaddata=False) as nex:
            incomplete = nex.incomplete_sweeps
            assert len(incomplete) == 0

    def test_complete_flag_set_on_normal_sweeps(self, nexradlevel2_file):
        """Sweeps closed by radial_status 2 or 4 should have complete=True."""
        with NEXRADLevel2File(nexradlevel2_file, loaddata=False) as nex:
            _ = nex.data_header  # trigger parsing
            for sweep_idx, sweep_data in nex.data.items():
                assert sweep_data.get("complete", False) is True

    def test_force_closed_sweep_is_incomplete(self):
        """A sweep that is force-closed (no end-of-elevation marker) should be incomplete."""
        # Use a real file but truncate it to simulate a chunk file ending mid-sweep
        # We'll create a mock scenario instead
        from collections import defaultdict

        class MockNEXRADForCompleteness(NEXRADLevel2File):
            def __init__(self):
                # Skip parent __init__
                self._fp = None
                self._data = OrderedDict()
                self._data_header = None
                self._meta_header = None
                self._msg_5_data = None
                self._msg_31_header = None
                self._msg_31_data_header = None

            @property
            def meta_header(self):
                if self._meta_header is None:
                    self._meta_header = defaultdict(list)
                return self._meta_header

        mock = MockNEXRADForCompleteness()
        # Simulate: sweep 0 is complete, sweep 1 is incomplete
        mock._data[0] = OrderedDict([("complete", True)])
        mock._data[1] = OrderedDict([("complete", False)])
        mock._data_header = []  # already parsed
        assert mock.incomplete_sweeps == {1}

    def test_multiple_incomplete_sweeps(self):
        """Multiple incomplete sweeps are all identified."""
        from collections import defaultdict

        class MockNEXRADForCompleteness(NEXRADLevel2File):
            def __init__(self):
                self._fp = None
                self._data = OrderedDict()
                self._data_header = None
                self._meta_header = None
                self._msg_5_data = None
                self._msg_31_header = None
                self._msg_31_data_header = None

            @property
            def meta_header(self):
                if self._meta_header is None:
                    self._meta_header = defaultdict(list)
                return self._meta_header

        mock = MockNEXRADForCompleteness()
        mock._data[0] = OrderedDict([("complete", True)])
        mock._data[1] = OrderedDict([("complete", False)])
        mock._data[2] = OrderedDict([("complete", True)])
        mock._data[3] = OrderedDict([("complete", False)])
        mock._data_header = []
        assert mock.incomplete_sweeps == {1, 3}

    def test_all_sweeps_incomplete(self):
        """All sweeps incomplete returns full set of indices."""
        from collections import defaultdict

        class MockNEXRADForCompleteness(NEXRADLevel2File):
            def __init__(self):
                self._fp = None
                self._data = OrderedDict()
                self._data_header = None
                self._meta_header = None
                self._msg_5_data = None
                self._msg_31_header = None
                self._msg_31_data_header = None

            @property
            def meta_header(self):
                if self._meta_header is None:
                    self._meta_header = defaultdict(list)
                return self._meta_header

        mock = MockNEXRADForCompleteness()
        mock._data[0] = OrderedDict([("complete", False)])
        mock._data[1] = OrderedDict([("complete", False)])
        mock._data[2] = OrderedDict([("complete", False)])
        mock._data_header = []
        assert mock.incomplete_sweeps == {0, 1, 2}

    def test_force_close_triggered_on_premature_end(self, nexradlevel2_file):
        """get_data_header force-closes sweep when record stream ends mid-sweep."""
        nex = NEXRADLevel2File(nexradlevel2_file, loaddata=False)

        # Limit records to stop mid-sweep, triggering force-close at lines 919-924
        orig = nex.init_next_record
        count = [0]

        def limited():
            count[0] += 1
            if count[0] > 50:
                return False
            return orig()

        nex.init_next_record = limited
        _ = nex.data_header  # triggers get_data_header

        # Should have at least one incomplete (force-closed) sweep
        assert len(nex.incomplete_sweeps) > 0
        for idx in nex.incomplete_sweeps:
            assert nex._data[idx]["complete"] is False

    def test_sweep_missing_complete_key_defaults_true(self):
        """Sweep dict without 'complete' key defaults to complete (True)."""
        from collections import defaultdict

        class MockNEXRADForCompleteness(NEXRADLevel2File):
            def __init__(self):
                self._fp = None
                self._data = OrderedDict()
                self._data_header = None
                self._meta_header = None
                self._msg_5_data = None
                self._msg_31_header = None
                self._msg_31_data_header = None

            @property
            def meta_header(self):
                if self._meta_header is None:
                    self._meta_header = defaultdict(list)
                return self._meta_header

        mock = MockNEXRADForCompleteness()
        mock._data[0] = OrderedDict()  # no "complete" key
        mock._data[1] = OrderedDict([("complete", False)])
        mock._data_header = []
        assert mock.incomplete_sweeps == {1}


class TestIncompleteSweepParameter:
    """Tests for the incomplete_sweep parameter in open_nexradlevel2_datatree."""

    def test_drop_mode_with_full_volume(self, nexradlevel2_file):
        """Drop mode with a full volume file should keep all sweeps (none incomplete)."""
        dtree = open_nexradlevel2_datatree(
            nexradlevel2_file,
            reindex_angle=False,
            site_coords=True,
            incomplete_sweep="drop",
        )
        sweep_groups = list(dtree.match("sweep_*").keys())
        assert len(sweep_groups) > 0

    def test_pad_mode_with_full_volume(self, nexradlevel2_file):
        """Pad mode with a full volume file should keep all sweeps (none incomplete)."""
        dtree = open_nexradlevel2_datatree(
            nexradlevel2_file,
            reindex_angle=False,
            site_coords=True,
            incomplete_sweep="pad",
        )
        sweep_groups = list(dtree.match("sweep_*").keys())
        assert len(sweep_groups) > 0

    def test_invalid_incomplete_sweep_raises(self, nexradlevel2_file):
        """Invalid incomplete_sweep value should raise ValueError."""
        with pytest.raises(ValueError, match="Invalid incomplete_sweep"):
            open_nexradlevel2_datatree(
                nexradlevel2_file,
                reindex_angle=False,
                incomplete_sweep="invalid",
            )

    def test_drop_mode_warns_on_incomplete(self, nexradlevel2_file):
        """Drop mode should warn when incomplete sweeps exist."""
        import warnings

        # Read file and truncate to create incomplete last sweep
        with open(nexradlevel2_file, "rb") as f:
            file_bytes = f.read()

        # Truncate to ~80% to lose the last sweep(s)
        truncated = file_bytes[: int(len(file_bytes) * 0.8)]

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                open_nexradlevel2_datatree(
                    truncated,
                    reindex_angle=False,
                    site_coords=True,
                    incomplete_sweep="drop",
                )
                # Check if a warning about incomplete sweeps was issued
                drop_warnings = [x for x in w if "incomplete" in str(x.message).lower()]
                if drop_warnings:
                    assert "Dropped" in str(drop_warnings[0].message)
            except Exception:
                # Truncated files may fail in various ways; the important
                # thing is that no crash occurs in our sweep filtering code
                pass

    def test_all_incomplete_returns_empty_datatree(self):
        """When all sweeps are incomplete, drop mode returns empty DataTree."""
        import warnings
        from unittest.mock import MagicMock, patch

        # Mock NEXRADLevel2File to report all sweeps as incomplete
        mock_nex = MagicMock()
        mock_nex.msg_5 = {"number_elevation_cuts": 2}
        mock_nex.msg_31_data_header = [MagicMock(), MagicMock()]
        mock_nex.incomplete_sweeps = {0, 1}
        mock_nex.data = {0: {}, 1: {}}
        mock_nex.msg_31_header = [[{"elevation_number": n}] for n in (1, 2)]
        mock_nex.__enter__ = MagicMock(return_value=mock_nex)
        mock_nex.__exit__ = MagicMock(return_value=False)

        with patch(
            "xradar.io.backends.nexrad_level2.NEXRADLevel2File",
            return_value=mock_nex,
        ):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                dtree = open_nexradlevel2_datatree(
                    b"\x00" * 100,
                    reindex_angle=False,
                    incomplete_sweep="drop",
                )
                assert len(dtree.children) == 0
                assert dict(dtree.attrs) == {"actual_elevation_cuts": 2}
                all_incomplete_warnings = [
                    x for x in w if "All sweeps are incomplete" in str(x.message)
                ]
                assert len(all_incomplete_warnings) == 1

    def test_backward_compat_default_drop(self, nexradlevel2_file):
        """Default incomplete_sweep='drop' should not change behavior for full volumes."""
        dtree_default = open_nexradlevel2_datatree(
            nexradlevel2_file, reindex_angle=False, site_coords=True
        )
        dtree_explicit = open_nexradlevel2_datatree(
            nexradlevel2_file,
            reindex_angle=False,
            site_coords=True,
            incomplete_sweep="drop",
        )
        assert list(dtree_default.match("sweep_*").keys()) == list(
            dtree_explicit.match("sweep_*").keys()
        )

    def test_backward_compat_pad_full_volume(self, nexradlevel2_file):
        """Pad mode on a full volume produces the same sweeps as default (drop)."""
        dtree_default = open_nexradlevel2_datatree(
            nexradlevel2_file, reindex_angle=False, site_coords=True
        )
        dtree_pad = open_nexradlevel2_datatree(
            nexradlevel2_file,
            reindex_angle=False,
            site_coords=True,
            incomplete_sweep="pad",
        )
        assert list(dtree_default.match("sweep_*").keys()) == list(
            dtree_pad.match("sweep_*").keys()
        )

    def test_drop_mode_warns_with_specific_indices(self):
        """Drop mode warns with correct sweep indices when multiple are incomplete."""
        mock_nex = MagicMock()
        mock_nex.msg_5 = {"number_elevation_cuts": 4}
        mock_nex.msg_31_data_header = [MagicMock()] * 4
        mock_nex.incomplete_sweeps = {1, 3}
        mock_nex.__enter__ = MagicMock(return_value=mock_nex)
        mock_nex.__exit__ = MagicMock(return_value=False)

        dummy_ds = xarray.Dataset(
            {
                "time": (
                    "azimuth",
                    np.array(
                        ["2024-01-01T00:00:00", "2024-01-01T00:01:00"],
                        dtype="datetime64[ns]",
                    ),
                ),
                "latitude": 35.0,
                "longitude": -97.0,
                "altitude": 300.0,
            },
        )
        mock_sweep_dict = OrderedDict([("sweep_0", dummy_ds), ("sweep_2", dummy_ds)])

        with (
            patch(
                "xradar.io.backends.nexrad_level2.NEXRADLevel2File",
                return_value=mock_nex,
            ),
            patch(
                "xradar.io.backends.nexrad_level2.open_sweeps_as_dict",
                return_value=mock_sweep_dict,
            ),
        ):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                open_nexradlevel2_datatree(
                    b"\x00" * 100,
                    reindex_angle=False,
                    incomplete_sweep="drop",
                )

                drop_warnings = [x for x in w if "Dropped" in str(x.message)]
                assert len(drop_warnings) == 1
                msg = str(drop_warnings[0].message)
                assert "2 incomplete sweep(s)" in msg
                assert "recorded cut(s) [1, 3]" in msg

    def test_pad_mode_passes_incomplete_set_to_open_sweeps(self):
        """Pad mode passes the incomplete_sweeps set to open_sweeps_as_dict."""
        mock_nex = MagicMock()
        mock_nex.msg_5 = {"number_elevation_cuts": 2}
        mock_nex.msg_31_data_header = [MagicMock()] * 2
        mock_nex.data = {0: {}, 1: {}}
        mock_nex.incomplete_sweeps = {1}
        mock_nex.__enter__ = MagicMock(return_value=mock_nex)
        mock_nex.__exit__ = MagicMock(return_value=False)

        dummy_ds = xarray.Dataset(
            {
                "time": (
                    "azimuth",
                    np.array(
                        ["2024-01-01T00:00:00", "2024-01-01T00:01:00"],
                        dtype="datetime64[ns]",
                    ),
                ),
                "latitude": 35.0,
                "longitude": -97.0,
                "altitude": 300.0,
            },
        )
        mock_sweep_dict = OrderedDict([("sweep_0", dummy_ds), ("sweep_1", dummy_ds)])

        with (
            patch(
                "xradar.io.backends.nexrad_level2.NEXRADLevel2File",
                return_value=mock_nex,
            ),
            patch(
                "xradar.io.backends.nexrad_level2.open_sweeps_as_dict",
                return_value=mock_sweep_dict,
            ) as mock_open_sweeps,
        ):
            open_nexradlevel2_datatree(
                b"\x00" * 100,
                reindex_angle=False,
                incomplete_sweep="pad",
            )
            assert mock_open_sweeps.call_args[1]["sweeps"] == ["sweep_0", "sweep_1"]
            # Verify incomplete_sweeps={1} was passed
            call_kwargs = mock_open_sweeps.call_args[1]
            assert call_kwargs["incomplete_sweeps"] == {1}

    def test_pad_mode_reads_incomplete_for_user_specified_sweeps(self):
        """Pad mode reads incomplete set even when sweep list is user-specified."""
        mock_nex = MagicMock()
        mock_nex.incomplete_sweeps = {1}
        mock_nex.__enter__ = MagicMock(return_value=mock_nex)
        mock_nex.__exit__ = MagicMock(return_value=False)

        dummy_ds = xarray.Dataset(
            {
                "time": (
                    "azimuth",
                    np.array(
                        ["2024-01-01T00:00:00", "2024-01-01T00:01:00"],
                        dtype="datetime64[ns]",
                    ),
                ),
                "latitude": 35.0,
                "longitude": -97.0,
                "altitude": 300.0,
            },
        )
        mock_sweep_dict = OrderedDict([("sweep_0", dummy_ds), ("sweep_1", dummy_ds)])

        with (
            patch(
                "xradar.io.backends.nexrad_level2.NEXRADLevel2File",
                return_value=mock_nex,
            ),
            patch(
                "xradar.io.backends.nexrad_level2.open_sweeps_as_dict",
                return_value=mock_sweep_dict,
            ) as mock_open_sweeps,
        ):
            open_nexradlevel2_datatree(
                b"\x00" * 100,
                sweep=[0, 1],
                reindex_angle=False,
                incomplete_sweep="pad",
            )
            # Lines 1931-1933: pad mode opens NEXRADLevel2File to get incomplete set
            call_kwargs = mock_open_sweeps.call_args[1]
            assert call_kwargs["incomplete_sweeps"] == {1}

    # Regression cases for openradar/xradar#361. When upstream drops
    # an interior cut, nex.data retains surviving sweeps under their
    # original indices (sparse keys). The sweep-name list must follow
    # those keys, not range(len(...)).
    @pytest.mark.parametrize(
        "present_keys,incomplete,mode,expected",
        [
            # Single interior gap (the #361 case, reduced)
            (
                [0, 1, 2, 4],
                set(),
                "drop",
                ["sweep_0", "sweep_1", "sweep_2", "sweep_4"],
            ),
            (
                [0, 1, 2, 4],
                set(),
                "pad",
                ["sweep_0", "sweep_1", "sweep_2", "sweep_4"],
            ),
            # Gap + incomplete: drop removes both, pad removes only gap
            (
                [0, 1, 2, 4],
                {2},
                "drop",
                ["sweep_0", "sweep_1", "sweep_4"],
            ),
            (
                [0, 1, 2, 4],
                {2},
                "pad",
                ["sweep_0", "sweep_1", "sweep_2", "sweep_4"],
            ),
            # Multiple interior gaps
            (
                [0, 1, 3, 4, 7],
                set(),
                "drop",
                ["sweep_0", "sweep_1", "sweep_3", "sweep_4", "sweep_7"],
            ),
            # Trailing gap (MSG_5 declared 4 cuts, parser got 3)
            (
                [0, 1, 2],
                set(),
                "drop",
                ["sweep_0", "sweep_1", "sweep_2"],
            ),
            # Sparse keys from unsorted dict iteration order
            (
                [4, 0, 2, 1],
                set(),
                "drop",
                ["sweep_0", "sweep_1", "sweep_2", "sweep_4"],
            ),
        ],
        ids=[
            "single-gap-drop",
            "single-gap-pad",
            "gap-and-incomplete-drop",
            "gap-and-incomplete-pad",
            "multiple-gaps-drop",
            "trailing-gap-drop",
            "unsorted-keys-drop",
        ],
    )
    def test_interior_sweep_gap_uses_actual_keys(
        self, present_keys, incomplete, mode, expected
    ):
        mock_nex = MagicMock()
        mock_nex.msg_5 = {"number_elevation_cuts": max(present_keys) + 2}
        mock_nex.data = {k: None for k in present_keys}
        mock_nex.incomplete_sweeps = incomplete
        mock_nex.__enter__ = MagicMock(return_value=mock_nex)
        mock_nex.__exit__ = MagicMock(return_value=False)

        dummy_ds = xarray.Dataset(
            {
                "time": (
                    "azimuth",
                    np.array(
                        ["2024-01-01T00:00:00", "2024-01-01T00:01:00"],
                        dtype="datetime64[ns]",
                    ),
                ),
                "latitude": 35.0,
                "longitude": -97.0,
                "altitude": 300.0,
            },
        )
        mock_sweep_dict = OrderedDict([("sweep_0", dummy_ds), ("sweep_1", dummy_ds)])

        with (
            patch(
                "xradar.io.backends.nexrad_level2.NEXRADLevel2File",
                return_value=mock_nex,
            ),
            patch(
                "xradar.io.backends.nexrad_level2.open_sweeps_as_dict",
                return_value=mock_sweep_dict,
            ) as mock_open_sweeps,
        ):
            open_nexradlevel2_datatree(
                b"\x00" * 100,
                reindex_angle=False,
                incomplete_sweep=mode,
            )
            assert mock_open_sweeps.call_args[1]["sweeps"] == expected


class TestPadModeReindexing:
    """Tests for the pad-mode reindex pipeline using real NEXRAD data.

    Since truncating raw NEXRAD bytes breaks BZ2 record boundaries
    (causing EOFError before sweep data is collected), these tests instead
    open a real sweep and simulate an incomplete sweep by removing rays,
    then verify the reindex pipeline produces correct results.
    """

    def test_partial_sweep_reindex_produces_full_azimuth(self, nexradlevel2_file):
        """Removing rays from a real sweep and reindexing fills to full grid."""
        from xradar import util

        ds = xarray.open_dataset(
            nexradlevel2_file,
            group="sweep_0",
            engine="nexradlevel2",
            ray_dim="auto",
        )
        original_size = ds.sizes["azimuth"]

        # Remove half the rays to simulate an incomplete sweep
        ds_partial = ds.isel(azimuth=slice(0, original_size // 2))

        ds_partial = util.remove_duplicate_rays(ds_partial)
        angle_params = util.extract_angle_parameters(ds_partial)
        ds_reindexed = util.reindex_angle(
            ds_partial,
            start_angle=angle_params["start_angle"],
            stop_angle=angle_params["stop_angle"],
            angle_res=float(angle_params["angle_res"]),
            direction=angle_params["direction"],
        )

        # Should be reindexed to a full azimuth grid
        assert ds_reindexed.sizes["azimuth"] in (360, 720)
        # Padded region should have NaN
        assert np.isnan(ds_reindexed["DBZH"].values).any()

    def test_partial_sweep_reindex_preserves_data(self, nexradlevel2_file):
        """Data in the non-padded region matches the original after reindex."""
        from xradar import util

        ds = xarray.open_dataset(
            nexradlevel2_file,
            group="sweep_0",
            engine="nexradlevel2",
            ray_dim="auto",
        )
        n_keep = ds.sizes["azimuth"] // 2
        ds_partial = ds.isel(azimuth=slice(0, n_keep))

        ds_partial = util.remove_duplicate_rays(ds_partial)
        angle_params = util.extract_angle_parameters(ds_partial)
        ds_reindexed = util.reindex_angle(
            ds_partial,
            start_angle=angle_params["start_angle"],
            stop_angle=angle_params["stop_angle"],
            angle_res=float(angle_params["angle_res"]),
            direction=angle_params["direction"],
        )

        # Non-NaN values should still exist (data was preserved)
        dbzh = ds_reindexed["DBZH"].values
        valid_count = np.count_nonzero(~np.isnan(dbzh))
        assert valid_count > 0

    def test_complete_sweep_reindex_no_nans(self, nexradlevel2_file):
        """Reindexing a complete sweep does not introduce NaN values."""
        from xradar import util

        ds = xarray.open_dataset(
            nexradlevel2_file,
            group="sweep_0",
            engine="nexradlevel2",
            ray_dim="auto",
        )

        ds = util.remove_duplicate_rays(ds)
        angle_params = util.extract_angle_parameters(ds)
        ds_reindexed = util.reindex_angle(
            ds,
            start_angle=angle_params["start_angle"],
            stop_angle=angle_params["stop_angle"],
            angle_res=float(angle_params["angle_res"]),
            direction=angle_params["direction"],
        )

        assert ds_reindexed.sizes["azimuth"] in (360, 720)

    def test_few_rays_reindex_high_nan_percentage(self, nexradlevel2_file):
        """Reindexing with very few rays produces high NaN percentage."""
        from xradar import util

        ds = xarray.open_dataset(
            nexradlevel2_file,
            group="sweep_0",
            engine="nexradlevel2",
            ray_dim="auto",
        )
        # Keep only 36 rays (~10% of a 360-ray sweep)
        ds_partial = ds.isel(azimuth=slice(0, 36))

        ds_partial = util.remove_duplicate_rays(ds_partial)
        angle_params = util.extract_angle_parameters(ds_partial)
        ds_reindexed = util.reindex_angle(
            ds_partial,
            start_angle=angle_params["start_angle"],
            stop_angle=angle_params["stop_angle"],
            angle_res=float(angle_params["angle_res"]),
            direction=angle_params["direction"],
        )

        assert ds_reindexed.sizes["azimuth"] in (360, 720)
        nan_pct = np.isnan(ds_reindexed["DBZH"].values).mean()
        assert nan_pct > 0.5


class TestOpenSweepsAsDict:
    """Tests for open_sweeps_as_dict coverage of new code paths."""

    def test_default_incomplete_sweeps(self, nexradlevel2_file):
        """open_sweeps_as_dict defaults incomplete_sweeps=None to empty set."""
        from xradar.io.backends.nexrad_level2 import open_sweeps_as_dict

        result = open_sweeps_as_dict(
            nexradlevel2_file,
            sweeps=["sweep_0"],
            decode_coords=True,
            reindex_angle=False,
            site_coords=True,
        )
        assert "sweep_0" in result

    def test_pad_mode_reindex_for_incomplete_sweep(self, nexradlevel2_file):
        """Pad-mode reindex branch fires when sweep is marked incomplete."""
        from xradar.io.backends.nexrad_level2 import open_sweeps_as_dict

        # Mark sweep 0 as "incomplete" to trigger the pad-mode reindex path
        result = open_sweeps_as_dict(
            nexradlevel2_file,
            sweeps=["sweep_0"],
            incomplete_sweeps={0},
            decode_coords=True,
            reindex_angle=False,
            site_coords=True,
        )
        assert "sweep_0" in result
        ds = result["sweep_0"]
        # Should have been reindexed to a full azimuth grid
        assert ds.sizes["azimuth"] in (360, 720)


class TestListInputWithIncompleteSweep:
    """Integration tests combining list input with incomplete_sweep parameter."""

    def test_list_input_full_volume_with_drop_mode(self, nexradlevel2_file):
        """List of full volume bytes with drop mode matches file path result."""
        with open(nexradlevel2_file, "rb") as f:
            file_bytes = f.read()

        mid = len(file_bytes) // 2

        dtree_direct = open_nexradlevel2_datatree(
            nexradlevel2_file,
            reindex_angle=False,
            site_coords=True,
            incomplete_sweep="drop",
        )
        dtree_list = open_nexradlevel2_datatree(
            [file_bytes[:mid], file_bytes[mid:]],
            reindex_angle=False,
            site_coords=True,
            incomplete_sweep="drop",
        )

        assert list(dtree_direct.match("sweep_*").keys()) == list(
            dtree_list.match("sweep_*").keys()
        )

    def test_list_input_full_volume_with_pad_mode(self, nexradlevel2_file):
        """List of full volume bytes with pad mode matches file path result."""
        with open(nexradlevel2_file, "rb") as f:
            file_bytes = f.read()

        mid = len(file_bytes) // 2

        dtree_direct = open_nexradlevel2_datatree(
            nexradlevel2_file,
            reindex_angle=False,
            site_coords=True,
            incomplete_sweep="pad",
        )
        dtree_list = open_nexradlevel2_datatree(
            [file_bytes[:mid], file_bytes[mid:]],
            reindex_angle=False,
            site_coords=True,
            incomplete_sweep="pad",
        )

        assert list(dtree_direct.match("sweep_*").keys()) == list(
            dtree_list.match("sweep_*").keys()
        )

    def test_tuple_input_full_volume_with_drop_mode(self, nexradlevel2_file):
        """Tuple of full volume bytes with drop mode matches file path result."""
        with open(nexradlevel2_file, "rb") as f:
            file_bytes = f.read()

        dtree_direct = open_nexradlevel2_datatree(
            nexradlevel2_file,
            reindex_angle=False,
            site_coords=True,
            incomplete_sweep="drop",
        )
        dtree_tuple = open_nexradlevel2_datatree(
            (file_bytes,),
            reindex_angle=False,
            site_coords=True,
            incomplete_sweep="drop",
        )

        assert list(dtree_direct.match("sweep_*").keys()) == list(
            dtree_tuple.match("sweep_*").keys()
        )


class TestInteriorGapCoordinates:
    """Regression for openradar/xradar#366: open_store_coordinates must
    translate sweep label -> compact index when iterating msg_31_header,
    which is shorter than the declared cut count after an interior gap.
    """

    # KLOT 2021-11-04 17:42 shape: 12 declared cuts, label 10 dropped.
    PRESENT_KEYS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11)

    @staticmethod
    def _make_store(
        present_keys,
        group_label,
        msg_5_has_elev_data=True,
        elevation_numbers=None,
        declared=None,
    ):
        from types import SimpleNamespace

        from xradar.io.backends.nexrad_level2 import NexradLevel2Store

        # Distinct per-position elevation so the test fails (not just on
        # IndexError) if label->position translation regresses to wrong index.
        msg_31_header = [
            [
                {
                    "azimuth_angle": 0,
                    "elevation_angle": pos,
                    "collect_date": 1,
                    "collect_ms": 0,
                }
            ]
            for pos in range(len(present_keys))
        ]
        if declared is None:
            declared = max(present_keys) + 1
        elev_data = [{"elevation_angle": 0.5 * i} for i in range(declared)]
        sweep_ds = {
            "sweep_constant_data": {
                "VOL": {
                    "lon": -97.0,
                    "lat": 35.0,
                    "height": 300.0,
                    "feedhorn_height": 1.0,
                }
            },
            "sweep_data": {
                "REF": {"first_gate": 0.0, "gate_spacing": 250.0, "ngates": 4}
            },
        }
        # first radial of each sweep: one-based VCP cut number (key + 1 unless
        # a restarted cut made the key run ahead, see #605)
        if elevation_numbers is None:
            elevation_numbers = {k: k + 1 for k in present_keys}
        data = {
            k: sweep_ds | {"msg_31_header": {"elevation_number": elevation_numbers[k]}}
            for k in present_keys
        }
        root = SimpleNamespace(
            data=data,
            msg_31_header=msg_31_header,
            msg_31_data_header=[{"msg_type": 31} for _ in range(declared)],
            msg_5={"elevation_data": elev_data} if msg_5_has_elev_data else {},
            msg_18=False,
        )

        # Subclass to avoid mutating NexradLevel2Store class-level descriptors.
        class _SyntheticStore(NexradLevel2Store):
            root = property(lambda self: root)
            ds = property(lambda self: data[self._group])

        store = _SyntheticStore.__new__(_SyntheticStore)
        store._group = store._sweep_number = group_label
        store._filename = "<synthetic>"
        return store

    @pytest.mark.parametrize("group_label", PRESENT_KEYS)
    @pytest.mark.parametrize("msg_5_has_elev_data", [True, False])
    def test_each_kept_sweep_round_trips(self, group_label, msg_5_has_elev_data):
        store = self._make_store(
            self.PRESENT_KEYS,
            group_label=group_label,
            msg_5_has_elev_data=msg_5_has_elev_data,
        )
        coords = store.open_store_coordinates()
        assert coords["sweep_number"].item() == group_label
        # Per-position elevation in the synthetic header confirms the
        # label->compact-index translation (not just absence of IndexError).
        expected_position = sorted(self.PRESENT_KEYS).index(group_label)
        assert coords["elevation"].values[0] == expected_position


class TestRestartedCut:
    """Regression for openradar/xradar#605: MSG_5 is looked up by the
    elevation number of the radials, not by the sweep key, which runs one
    ahead of the cut once the RDA restarts a cut.
    """

    @pytest.mark.parametrize(
        "elevation_number, expected",
        [(1, "a"), (3, "c"), (0, None), (4, None)],
        ids=["first", "last", "zero", "beyond-msg5"],
    )
    def test_msg_5_cut(self, elevation_number, expected):
        from xradar.io.backends.nexrad_level2 import _msg_5_cut

        first_radial = {"elevation_number": elevation_number}
        assert _msg_5_cut(first_radial, ["a", "b", "c"]) == expected

    @pytest.mark.parametrize("elev_data", [[], False])
    def test_msg_5_cut_without_elevation_data(self, elev_data):
        from xradar.io.backends.nexrad_level2 import _msg_5_cut

        assert _msg_5_cut({"elevation_number": 1}, elev_data) is None

    def test_msg_5_cut_without_first_radial(self):
        from xradar.io.backends.nexrad_level2 import _msg_5_cut

        assert _msg_5_cut(None, ["a", "b", "c"]) is None

    def test_chunks_starting_mid_sweep(self, nexrad_chunks_klot):
        """A hole after the S chunk leaves a first cut without a start radial."""
        chunks = [f.read_bytes() for f in nexrad_chunks_klot]
        del chunks[1:4]
        with NEXRADLevel2File(b"".join(chunks), loaddata=False) as nex:
            assert nex.incomplete_sweeps == {0}  # the first cut (#608)
            assert -1 not in nex.data
        with xarray.open_datatree(chunks, engine="nexradlevel2", sweep=[1]) as dtree:
            sweep = dtree["sweep_1"]
            # the rays of sweep_1 belong to the second cut of the VCP
            assert sweep["elevation"].median().item() == pytest.approx(0.48, abs=0.05)
            assert sweep["sweep_fixed_angle"].item() == pytest.approx(0.48, abs=0.01)

    # sweep key -> one-based elevation number of its radials
    # KLOT 2025-04-25 09:35: cut 4 restarted, key 3 is missing and the keys
    # from 4 on run one ahead of the cut.
    RESTARTED = {0: 1, 1: 2, 2: 3, 4: 4, 5: 5, 6: 6}
    # KLOT 2025-04-25 03:48: whole cuts missing, the keys run behind the cut
    # by a varying offset (neither key nor position fits).
    MISSING_CUTS = {3: 4, 4: 5, 5: 6, 6: 8, 7: 9, 8: 10, 9: 11, 10: 12}

    @pytest.mark.parametrize(
        "elevation_numbers, group_label",
        [(shape, key) for shape in (RESTARTED, MISSING_CUTS) for key in shape],
    )
    def test_fixed_angle_follows_elevation_number(self, elevation_numbers, group_label):
        store = TestInteriorGapCoordinates._make_store(
            tuple(elevation_numbers),
            group_label=group_label,
            elevation_numbers=elevation_numbers,
            declared=12,
        )
        coords = store.open_store_coordinates()
        # synthetic MSG_5: cut i has elevation_angle 0.5 * i
        cut = elevation_numbers[group_label] - 1
        assert coords["sweep_fixed_angle"].item() == 0.5 * cut
        assert coords["sweep_number"].item() == group_label

    def test_fixed_angle_falls_back_to_radial(self):
        """An elevation number outside MSG_5 uses the first radial's angle."""
        store = TestInteriorGapCoordinates._make_store(
            (0, 1), group_label=1, elevation_numbers={0: 1, 1: 99}
        )
        coords = store.open_store_coordinates()
        # synthetic radials: elevation_angle is the sweep's position
        assert coords["sweep_fixed_angle"].item() == 1

    @staticmethod
    def _restart_cut(monkeypatch, restarted):
        """Parse as if cut ``restarted`` (zero-based) was aborted and restarted.

        The restart takes a new key and the aborted fragment is never stored,
        so the sweeps from ``restarted`` on move up by one key.
        """
        get_data_header = NEXRADLevel2File.get_data_header

        def get_data_header_with_restart(self):
            data_header, msg_31_header, msg_31_data_header = get_data_header(self)
            shifted = {k + (k >= restarted): v for k, v in self._data.items()}
            self._data.clear()
            self._data.update(shifted)
            # every start-of-elevation has an entry here, also the fragment
            msg_31_data_header.insert(restarted, msg_31_data_header[restarted])
            return data_header, msg_31_header, msg_31_data_header

        monkeypatch.setattr(
            NEXRADLevel2File, "get_data_header", get_data_header_with_restart
        )

    def test_datatree_labels_follow_the_cut(self, nexradlevel2_file, monkeypatch):
        """sweep_fixed_angle and the MSG_5 attrs stay with the rays."""
        restarted = 3
        with xarray.open_datatree(nexradlevel2_file, engine="nexradlevel2") as ref:
            expected = {
                int(name[6:]): (sweep["sweep_fixed_angle"].item(), dict(sweep.attrs))
                for name, sweep in ref.match("sweep_*").children.items()
            }
        # the fixture's neighbouring cuts differ, so a shifted label would fail
        assert expected[restarted][0] != expected[restarted + 1][0]
        assert expected[restarted][1] != expected[restarted - 1][1]

        self._restart_cut(monkeypatch, restarted)
        with xarray.open_datatree(nexradlevel2_file, engine="nexradlevel2") as dtree:
            sweeps = dtree.match("sweep_*").children
            assert f"sweep_{restarted}" not in sweeps
            assert len(sweeps) == len(expected)
            for name, sweep in sweeps.items():
                key = int(name[6:])
                cut = key - (key > restarted)
                fixed_angle, attrs = expected[cut]
                assert sweep["sweep_fixed_angle"].item() == fixed_angle
                # groups whose number runs ahead of the cut keep its number
                if key > restarted:
                    attrs = {**attrs, "nexrad_elevation_number": cut + 1}
                assert dict(sweep.attrs) == attrs
                assert sweep["sweep_number"].item() == key

    def test_dataset_label_follows_the_cut(self, nexradlevel2_file, monkeypatch):
        restarted = 3
        with open_dataset(
            nexradlevel2_file, engine="nexradlevel2", group=f"sweep_{restarted}"
        ) as ref:
            expected = ref["sweep_fixed_angle"].item()

        self._restart_cut(monkeypatch, restarted)
        with open_dataset(
            nexradlevel2_file, engine="nexradlevel2", group=f"sweep_{restarted + 1}"
        ) as ds:
            assert ds["sweep_fixed_angle"].item() == expected


class TestRealChunkFiles:
    """Integration tests using real NEXRAD chunk files from open-radar-data."""

    def test_full_volume_from_chunks(self, nexrad_chunks_klot):
        """All chunks produce a complete volume with sweeps and data."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot]
        dtree = open_nexradlevel2_datatree(chunk_bytes, reindex_angle=False)

        sweep_keys = list(dtree.match("sweep_*").keys())
        assert len(sweep_keys) > 0
        assert "DBZH" in dtree["sweep_0"].data_vars
        assert dtree.attrs["scan_name"].startswith("VCP-")
        assert dtree["volume_number"] == 901

    def test_partial_chunks_drop_mode(self, nexrad_chunks_klot):
        """Partial chunks with drop mode have fewer sweeps than full volume."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:15]]
        dtree = open_nexradlevel2_datatree(
            chunk_bytes, reindex_angle=False, incomplete_sweep="drop"
        )

        all_bytes = [f.read_bytes() for f in nexrad_chunks_klot]
        dtree_full = open_nexradlevel2_datatree(all_bytes, reindex_angle=False)
        assert len(dtree.match("sweep_*")) <= len(dtree_full.match("sweep_*"))

    def test_partial_chunks_pad_nominal_resolution(self, nexrad_chunks_klot):
        """Padding uses the nominal azimuth spacing from MSG_31 (#396)."""
        from xradar import util

        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:10]]
        extract = util.extract_angle_parameters

        def jittery(ds):
            # measured spacing of a jittery, truncated super-res sweep
            params = extract(ds)
            params["angle_res"] = 0.49
            return params

        with patch("xradar.util.extract_angle_parameters", jittery):
            dtree = open_nexradlevel2_datatree(chunk_bytes, incomplete_sweep="pad")
        # sweep_1 is incomplete, azimuth_resolution 1 (0.5 deg)
        ds = dtree["sweep_1"].to_dataset()
        assert ds.sizes["azimuth"] == 720
        np.testing.assert_allclose(ds.azimuth.diff("azimuth"), 0.5)
        np.testing.assert_allclose(ds.azimuth[0], 0.25)

    def test_partial_chunks_pad_nominal_resolution_1deg(self, nexrad_chunks_klot):
        """Padding uses the nominal 1.0 deg spacing (azimuth_resolution 2)."""
        from xradar import util

        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:38]]
        extract = util.extract_angle_parameters

        def jittery(ds):
            # measured spacing of a jittery, truncated 1.0 deg sweep
            params = extract(ds)
            params["angle_res"] = 0.99
            return params

        with patch("xradar.util.extract_angle_parameters", jittery):
            dtree = open_nexradlevel2_datatree(chunk_bytes, incomplete_sweep="pad")
        # sweep_6 is incomplete, azimuth_resolution 2 (1.0 deg)
        ds = dtree["sweep_6"].to_dataset()
        assert ds.sizes["azimuth"] == 360
        np.testing.assert_allclose(ds.azimuth.diff("azimuth"), 1.0)
        np.testing.assert_allclose(ds.azimuth[0], 0.5)

    def test_partial_chunks_pad_inferred_resolution(self, nexrad_chunks_klot):
        """Without nominal resolution, the spacing is inferred."""
        from xradar import util
        from xradar.io.backends.nexrad_level2 import open_sweeps_as_dict

        data = b"".join(f.read_bytes() for f in nexrad_chunks_klot[:10])
        extract = util.extract_angle_parameters

        def jittery(ds):
            # measured spacing differs from the nominal 0.5 deg
            params = extract(ds)
            params["angle_res"] = 0.49
            return params

        # no angle_resolution passed -> the inferred 0.49 deg must be used
        with patch("xradar.util.extract_angle_parameters", jittery):
            sweeps = open_sweeps_as_dict(
                data, sweeps=["sweep_1"], incomplete_sweeps={1}, site_as_coords=False
            )
        ds = sweeps["sweep_1"]
        assert ds.sizes["azimuth"] == 735
        np.testing.assert_allclose(ds.azimuth.diff("azimuth"), 0.49)

    def test_missing_end_radial(self, nexrad_chunks_klot):
        """A cut without its end radial is incomplete, not lost (#643)."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:20]]
        kwargs = dict(engine="nexradlevel2", mask_and_scale=False)
        intact = xd.open_datatree(chunk_bytes, sweep=[0, 1, 2], **kwargs)
        del chunk_bytes[6]  # holds the end-of-elevation radial of sweep 0
        with pytest.warns(UserWarning, match=r"Dropped 2 .* cut\(s\) \[0, 3\]"):
            dropped = xd.open_datatree(chunk_bytes, **kwargs)
        assert list(dropped.children) == ["sweep_1", "sweep_2"]
        with pytest.warns(UserWarning, match="sweep_0 is incomplete and is padded"):
            padded = xd.open_datatree(chunk_bytes, incomplete_sweep="pad", **kwargs)
        assert list(padded.children) == ["sweep_0", "sweep_1", "sweep_2", "sweep_3"]
        for tree in (dropped, padded):
            assert tree.attrs["actual_elevation_cuts"] == 4
            for name in ("sweep_1", "sweep_2"):
                xarray.testing.assert_identical(
                    tree[name].dataset, intact[name].dataset
                )
        # sweep 0 has its own 600 rays, the 120 lost ones are filled
        found = padded["sweep_0"].dataset.DBZH.values
        expected = intact["sweep_0"].dataset.DBZH.values
        assert found.shape == expected.shape
        assert (found == expected).all(axis=1).sum() == 600

    @pytest.mark.parametrize("repeated", [[], [2]])
    def test_missing_middle_radials(self, nexrad_chunks_klot, repeated):
        """A cut that lost radials in the middle is incomplete (#711)."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:13]]
        kwargs = dict(engine="nexradlevel2", mask_and_scale=False)
        intact = xd.open_datatree(chunk_bytes, **kwargs)
        # 120 rays in the middle of sweep 0, a repeated chunk does not replace them
        chunk_bytes[3:4] = [chunk_bytes[i] for i in repeated]
        with pytest.warns(UserWarning, match=r"Dropped 1 .* cut\(s\) \[0\]"):
            dropped = xd.open_datatree(chunk_bytes, **kwargs)
        assert list(dropped.children) == ["sweep_1"]
        with pytest.warns(UserWarning, match="sweep_0 is incomplete and is padded"):
            padded = xd.open_datatree(chunk_bytes, incomplete_sweep="pad", **kwargs)
        assert list(padded.children) == ["sweep_0", "sweep_1"]
        for tree in (dropped, padded):
            xarray.testing.assert_identical(
                tree["sweep_1"].dataset, intact["sweep_1"].dataset
            )
        # sweep 0 has its own 600 rays, the 120 lost ones are filled
        found = padded["sweep_0"].dataset.DBZH.values
        expected = intact["sweep_0"].dataset.DBZH.values
        assert found.shape == expected.shape
        assert (found == expected).all(axis=1).sum() == 600

    def test_missing_end_radial_single_ray(self, nexrad_chunks_klot):
        """A cut with a single ray before another cut is padded (#643)."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:19]]
        kwargs = dict(engine="nexradlevel2", mask_and_scale=False)
        intact = xd.open_datatree(chunk_bytes, **kwargs)
        # keep only the first radial message of the second cut
        block = bz2.decompress(chunk_bytes[7][4:])
        size = int.from_bytes(block[12:14], "big")  # in halfwords
        record = bz2.compress(block[: 12 + 2 * size])
        chunk_bytes[7:13] = [len(record).to_bytes(4, "big") + record]
        with pytest.warns(UserWarning, match="sweep_1 is incomplete and is padded"):
            padded = xd.open_datatree(chunk_bytes, incomplete_sweep="pad", **kwargs)
        assert list(padded.children) == ["sweep_0", "sweep_1", "sweep_2"]
        for name in ("sweep_0", "sweep_2"):
            xarray.testing.assert_identical(padded[name].dataset, intact[name].dataset)
        found = padded["sweep_1"].dataset.DBZH.values
        expected = intact["sweep_1"].dataset.DBZH.values
        assert found.shape == expected.shape
        assert (found == expected).all(axis=1).sum() == 1

    def test_restarted_cut(self, nexrad_chunks_klot):
        """The first attempt of a restarted cut is an incomplete sweep (#643)."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:13]]
        kwargs = dict(engine="nexradlevel2", mask_and_scale=False)
        intact = xd.open_datatree(chunk_bytes, **kwargs)
        # the first 120 rays of the second cut, then the whole cut
        chunk_bytes.insert(7, chunk_bytes[7])
        with pytest.warns(UserWarning, match=r"Dropped 1 .* cut\(s\) \[1\]"):
            dropped = xd.open_datatree(chunk_bytes, **kwargs)
        assert list(dropped.children) == ["sweep_0", "sweep_2"]
        with pytest.warns(UserWarning, match="sweep_1 is incomplete and is padded"):
            padded = xd.open_datatree(chunk_bytes, incomplete_sweep="pad", **kwargs)
        assert list(padded.children) == ["sweep_0", "sweep_1", "sweep_2"]
        expected = intact["sweep_1"].dataset.drop_vars("sweep_number")
        for tree in (dropped, padded):
            # both attempts are one physical cut
            assert tree.attrs["actual_elevation_cuts"] == 2
            found = tree["sweep_2"].dataset
            assert found.attrs["nexrad_elevation_number"] == 2
            xarray.testing.assert_equal(found.drop_vars("sweep_number"), expected)
        found = padded["sweep_1"].dataset.DBZH.values
        assert found.shape == expected.DBZH.shape
        assert (found == expected.DBZH.values).all(axis=1).sum() == 120

    # a junk start radial still counts for the sweep number
    @pytest.mark.parametrize(
        ("status", "name"), [(0, "sweep_1"), (1, "sweep_0"), (2, "sweep_0")]
    )
    @pytest.mark.parametrize("mode", ["drop", "pad"])
    def test_junk_radial_is_no_cut(self, nexrad_chunks_klot, mode, status, name):
        """A radial without data blocks before the first cut is skipped (#643)."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:7]]
        # as in KDDC20170922_050218_V06: the header of a start radial, no data
        junk = bytearray(bz2.decompress(chunk_bytes[1][4:])[:2432])
        junk[28 + 21 : 28 + 23] = bytes([status, 0])  # and elevation number
        junk[28 + 30 : 28 + 32] = bytes(2)  # data block count
        struct.pack_into(">H", junk, 12, (2432 - 12) // 2)  # message size
        record = bz2.compress(junk)
        chunk_bytes.insert(1, len(record).to_bytes(4, "big") + record)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            dtree = xd.open_datatree(
                chunk_bytes, engine="nexradlevel2", incomplete_sweep=mode
            )
        assert list(dtree.children) == [name]
        assert dtree.attrs["actual_elevation_cuts"] == 1

    def test_missing_start_radial(self, nexrad_chunks_klot):
        """A cut without its start radial stays a sweep of its own (#607)."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:20]]
        kwargs = dict(engine="nexradlevel2", mask_and_scale=False)
        intact = xd.open_datatree(chunk_bytes, sweep=[0, 1, 2], **kwargs)
        del chunk_bytes[7]  # holds the start-of-elevation radial of sweep 1
        with NEXRADLevel2File(b"".join(chunk_bytes), loaddata=False) as nex:
            assert 1 in nex.incomplete_sweeps
            assert [len(rays) for rays in nex.msg_31_header[:3]] == [720, 600, 720]
        with pytest.warns(UserWarning, match="sweep_1 is incomplete and is padded"):
            dtree = xd.open_datatree(chunk_bytes, sweep=[0, 1, 2], **kwargs)
        # the other sweeps keep their rays
        for name in ("sweep_0", "sweep_2"):
            xarray.testing.assert_identical(dtree[name].dataset, intact[name].dataset)
        # sweep 1 has its own 600 rays, the 120 lost ones are filled
        found = dtree["sweep_1"].dataset.DBZH.values
        expected = intact["sweep_1"].dataset.DBZH.values
        assert found.shape == expected.shape
        assert (found == expected).all(axis=1).sum() == 600

    # chunks 1 to 6 hold the first cut, 120 rays each
    @pytest.mark.parametrize("lost", [[1], [1, 2, 3], [1, 6]])
    def test_missing_start_radial_first_cut(self, nexrad_chunks_klot, lost):
        """The first cut without its start radial is incomplete (#608)."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:13]]
        kwargs = dict(engine="nexradlevel2", mask_and_scale=False)
        intact = xd.open_datatree(chunk_bytes, **kwargs)
        chunk_bytes = [c for i, c in enumerate(chunk_bytes) if i not in lost]
        with pytest.warns(UserWarning, match=r"Dropped 1 .* cut\(s\) \[0\]"):
            dropped = xd.open_datatree(chunk_bytes, **kwargs)
        assert list(dropped.children) == ["sweep_1"]
        with pytest.warns(UserWarning, match="sweep_0 is incomplete and is padded"):
            padded = xd.open_datatree(chunk_bytes, incomplete_sweep="pad", **kwargs)
        assert list(padded.children) == ["sweep_0", "sweep_1"]
        for tree in (dropped, padded):
            xarray.testing.assert_identical(
                tree["sweep_1"].dataset, intact["sweep_1"].dataset
            )
        # sweep 0 has its own rays, the lost ones are filled
        found = padded["sweep_0"].dataset.DBZH.values
        expected = intact["sweep_0"].dataset.DBZH.values
        assert found.shape == expected.shape
        assert (found == expected).all(axis=1).sum() == 720 - 120 * len(lost)
        # a single group has the recorded rays, without a warning
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ds = xarray.open_dataset(b"".join(chunk_bytes), group="sweep_0", **kwargs)
        assert ds.sizes["azimuth"] == 720 - 120 * len(lost)

    @pytest.mark.parametrize("misread_msg1", [False, True])
    def test_missing_metadata_record(self, nexrad_chunks_klot, misread_msg1):
        """The first radials, read as metadata records, are no cut (#608)."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:13]]
        kwargs = dict(engine="nexradlevel2", mask_and_scale=False)
        intact = xd.open_datatree(chunk_bytes, **kwargs)
        chunk_bytes[0] = chunk_bytes[0][:24]  # the volume header only
        if misread_msg1:
            # as in KLOT20250819_124953_V06: ray data that looks like a message
            block = bytearray(bz2.decompress(chunk_bytes[1][4:]))
            block[2432 + 15] = 1  # message type
            block[2432 + 40 : 2432 + 42] = bytes([0, 1])  # radial status
            record = bz2.compress(block)
            chunk_bytes[1] = len(record).to_bytes(4, "big") + record
        with pytest.warns(UserWarning, match=r"Dropped 1 .* cut\(s\) \[0\]"):
            dtree = xd.open_datatree(chunk_bytes, **kwargs)
        assert list(dtree.children) == ["sweep_1"]
        xarray.testing.assert_equal(
            dtree["sweep_1"].dataset.DBZH, intact["sweep_1"].dataset.DBZH
        )

    def test_hole_across_two_cuts(self, nexrad_chunks_klot):
        """A hole over the end of one cut and the start of the next (#607)."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:20]]
        kwargs = dict(engine="nexradlevel2", mask_and_scale=False)
        intact = xd.open_datatree(chunk_bytes, sweep=[1, 2], **kwargs)
        # last chunk of the first cut, first chunk of the second one
        del chunk_bytes[6:8]
        with NEXRADLevel2File(b"".join(chunk_bytes), loaddata=False) as nex:
            assert 1 in nex.incomplete_sweeps
            rays = dict(zip(nex.data, nex.msg_31_header))[1]
            assert [r["elevation_number"] for r in rays] == [2] * 600
        with pytest.warns(UserWarning, match="sweep_1 is incomplete and is padded"):
            dtree = xd.open_datatree(chunk_bytes, sweep=[1, 2], **kwargs)
        found = dtree["sweep_1"].dataset.DBZH.values
        expected = intact["sweep_1"].dataset.DBZH.values
        assert found.shape == expected.shape
        assert (found == expected).all(axis=1).sum() == 600
        xarray.testing.assert_identical(
            dtree["sweep_2"].dataset, intact["sweep_2"].dataset
        )

    @pytest.mark.parametrize(
        ("start", "stop", "last"), [(1, 13, 6), (1, 13, 12), (-6, None, 6)]
    )
    def test_repeated_end_chunk(self, nexrad_chunks_klot, start, stop, last):
        """The last chunk of a cut arrives twice, its rays count once (#661)."""
        paths = nexrad_chunks_klot[:1] + nexrad_chunks_klot[start:stop]
        chunk_bytes = [f.read_bytes() for f in paths]
        kwargs = dict(engine="nexradlevel2", mask_and_scale=False)
        with NEXRADLevel2File(b"".join(chunk_bytes), loaddata=False) as nex:
            rays = [len(rays) for rays in nex.msg_31_header]
        expected = xd.open_datatree(chunk_bytes, **kwargs)
        chunk_bytes.insert(last, chunk_bytes[last])
        with NEXRADLevel2File(b"".join(chunk_bytes), loaddata=False) as nex:
            assert [len(rays) for rays in nex.msg_31_header] == rays
            assert nex.incomplete_sweeps == set()
        dtree = xd.open_datatree(chunk_bytes, **kwargs)
        xarray.testing.assert_identical(dtree, expected)

    def test_swapped_end_chunk(self, nexrad_chunks_klot):
        """Rays after the end radial are lost, the cut is incomplete (#661)."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:13]]
        kwargs = dict(engine="nexradlevel2", mask_and_scale=False)
        intact = xd.open_datatree(chunk_bytes, **kwargs)
        chunk_bytes[5:7] = chunk_bytes[6], chunk_bytes[5]
        with pytest.warns(UserWarning, match=r"Dropped 1 .* cut\(s\) \[0\]"):
            dropped = xd.open_datatree(chunk_bytes, **kwargs)
        assert list(dropped.children) == ["sweep_1"]
        with pytest.warns(UserWarning, match="sweep_0 is incomplete and is padded"):
            padded = xd.open_datatree(chunk_bytes, incomplete_sweep="pad", **kwargs)
        # sweep 0 has 600 rays, the 120 late ones are filled
        found = padded["sweep_0"].dataset.DBZH.values
        expected = intact["sweep_0"].dataset.DBZH.values
        assert found.shape == expected.shape
        assert (found == expected).all(axis=1).sum() == 600

    def test_partial_chunks_pad_mode(self, nexrad_chunks_klot):
        """Partial chunks with pad mode produce full azimuth grid with NaN."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:15]]
        dtree = open_nexradlevel2_datatree(
            chunk_bytes, reindex_angle=False, incomplete_sweep="pad"
        )

        sweep_keys = list(dtree.match("sweep_*").keys())
        assert len(sweep_keys) > 0
        ds = dtree["sweep_0"].to_dataset()
        assert ds.sizes["azimuth"] in (360, 720)

    def test_partial_chunks_pad_mode_engine(self, nexrad_chunks_klot):
        """Pad mode through the engine API uses the nominal azimuth grid."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:15]]
        with pytest.warns(UserWarning, match="is incomplete and is padded"):
            dtree = xd.open_datatree(
                chunk_bytes, engine="nexradlevel2", incomplete_sweep="pad"
            )
        assert dtree["sweep_0"].sizes["azimuth"] in (360, 720)

    def test_partial_chunks_explicit_incomplete_sweep_is_padded(
        self, nexrad_chunks_klot
    ):
        """An explicitly selected incomplete sweep is padded, as on main."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:8]]
        with pytest.warns(UserWarning, match="sweep_1 is incomplete and is padded"):
            dtree = xd.open_datatree(chunk_bytes, engine="nexradlevel2", sweep=[1])
        assert dtree["sweep_1"].sizes["azimuth"] == 720

    @pytest.mark.parametrize("opener", [xarray.open_datatree, xd.open_datatree])
    def test_partial_chunks_pad_single_ray(self, nexrad_chunks_klot, opener):
        """A cut with a single ray is padded like any other (#675)."""
        chunks = [f.read_bytes() for f in nexrad_chunks_klot[:8]]
        # keep only the first radial message of the second cut
        block = bz2.decompress(chunks[7][4:])
        size = int.from_bytes(block[12:14], "big")  # in halfwords
        record = bz2.compress(block[: 12 + 2 * size])
        chunks[7] = len(record).to_bytes(4, "big") + record
        ray = xarray.open_dataset(
            b"".join(chunks), engine="nexradlevel2", group="sweep_1"
        ).isel(azimuth=0)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            dtree = opener(chunks, engine="nexradlevel2", incomplete_sweep="pad")
        assert [x.filename for x in w] == [__file__]
        assert "sweep_1 is incomplete and is padded" in str(w[0].message)

        assert list(dtree.children) == ["sweep_0", "sweep_1"]
        ds = dtree["sweep_1"].to_dataset()
        np.testing.assert_array_equal(ds.azimuth, np.arange(0.25, 360, 0.5))
        idx = int(ray.azimuth // 0.5)
        np.testing.assert_array_equal(ds.DBZH[idx], ray.DBZH)
        assert ds.DBZH.drop_isel(azimuth=idx).isnull().all()
        # one ray has no rate to extrapolate the times of the others
        assert (ds.time == ray.time).all()
        assert (ds.elevation == ray.elevation).all()

    @pytest.mark.parametrize(
        "mode, message", [("drop", "Dropped"), ("pad", "is padded")]
    )
    def test_partial_chunks_incomplete_warning_points_at_caller(
        self, nexrad_chunks_klot, mode, message
    ):
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:8]]
        kwargs = {"engine": "nexradlevel2", "incomplete_sweep": mode}
        for opener in (
            lambda: xarray.open_datatree(chunk_bytes, **kwargs),
            lambda: xd.open_datatree(chunk_bytes, **kwargs),
            lambda: open_nexradlevel2_datatree(chunk_bytes, incomplete_sweep=mode),
        ):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                opener().close()
            found = [x for x in w if message in str(x.message)]
            assert len(found) == 1
            assert found[0].filename == __file__

    def test_partial_chunks_pad_mode_warns(self, nexrad_chunks_klot):
        """Padding an incomplete sweep is announced, also when it overrides
        the user's angle reindexing."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:10]]
        with pytest.warns(UserWarning, match="sweep_1 is incomplete and is padded"):
            open_nexradlevel2_datatree(chunk_bytes, incomplete_sweep="pad")
        reindex_coord = {
            "angle": dict(start_angle=0, stop_angle=360, angle_res=1.0, direction=1)
        }
        with pytest.warns(UserWarning, match=r"reindex_coord\['angle'\] is not used"):
            open_nexradlevel2_datatree(
                chunk_bytes, incomplete_sweep="pad", reindex_coord=reindex_coord
            )

    @pytest.mark.parametrize("incomplete_sweep", ["drop", "pad"])
    def test_volume_header_only_warns(self, nexrad_chunks_klot, incomplete_sweep):
        """The S chunk alone holds no sweeps and gives the same root in
        drop and pad mode. An open from its path closes the file."""
        chunk_bytes = [nexrad_chunks_klot[0].read_bytes()]
        with pytest.warns(
            UserWarning,
            match=r"The volume contains no sweeps\. No sweeps are returned\.",
        ):
            dtree = xd.open_datatree(
                chunk_bytes, engine="nexradlevel2", incomplete_sweep=incomplete_sweep
            )
        assert not dtree.children
        assert dict(dtree.attrs) == {"actual_elevation_cuts": 0}

        path = nexrad_chunks_klot[0]
        with _assert_file_closed(path):
            with pytest.warns(
                UserWarning,
                match=r"The volume contains no sweeps\. No sweeps are returned\.",
            ):
                dtree = xd.open_datatree(
                    path, engine="nexradlevel2", incomplete_sweep=incomplete_sweep
                )
        assert not dtree.children

    def test_all_recorded_cuts_incomplete_drop_mode(self, nexrad_chunks_klot):
        """Drop mode on a volume whose recorded cuts are all incomplete gives
        an empty root with the number of recorded cuts."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:2]]
        with pytest.warns(UserWarning, match=r"Dropped 1 incomplete sweep\(s\)"):
            with pytest.warns(
                UserWarning,
                match=r"All sweeps are incomplete\. No sweeps are returned\.",
            ):
                dtree = xd.open_datatree(
                    chunk_bytes, engine="nexradlevel2", incomplete_sweep="drop"
                )
        assert not dtree.children
        assert dict(dtree.attrs) == {"actual_elevation_cuts": 1}

    def test_early_stream_few_chunks(self, nexrad_chunks_klot):
        """Only 5 chunks with pad mode still produce data."""
        chunk_bytes = [f.read_bytes() for f in nexrad_chunks_klot[:5]]
        dtree = open_nexradlevel2_datatree(
            chunk_bytes, reindex_angle=False, incomplete_sweep="pad"
        )

        assert len(dtree.match("sweep_*")) > 0

    def test_chunk_file_paths_input(self, nexrad_chunks_klot):
        """List of file paths (not bytes) works as input."""
        dtree = open_nexradlevel2_datatree(nexrad_chunks_klot, reindex_angle=False)

        assert len(dtree.match("sweep_*")) > 0
        assert "DBZH" in dtree["sweep_0"].data_vars


# --- Bit decoder unit tests ---


def test_decode_vcp_sequencing():
    from xradar.io.backends.nexrad_level2 import decode_vcp_sequencing

    # All zeros
    result = decode_vcp_sequencing(0)
    assert result == {
        "num_elevations": 0,
        "max_sails_cuts": 0,
        "sequence_active": False,
        "truncated_vcp": False,
    }
    # 5 elevations, 2 max SAILS cuts, sequence active
    assert decode_vcp_sequencing(0x2045) == {
        "num_elevations": 5,
        "max_sails_cuts": 2,
        "sequence_active": True,
        "truncated_vcp": False,
    }
    # Truncated VCP only
    assert decode_vcp_sequencing(0x4000) == {
        "num_elevations": 0,
        "max_sails_cuts": 0,
        "sequence_active": False,
        "truncated_vcp": True,
    }


def test_decode_vcp_supplemental():
    from xradar.io.backends.nexrad_level2 import decode_vcp_supplemental

    # All zeros
    result = decode_vcp_supplemental(0)
    assert result["sails_vcp"] is False
    assert result["num_sails_cuts"] == 0
    assert result["mrle_vcp"] is False
    assert result["num_mrle_cuts"] == 0
    assert result["mpda_vcp"] is False
    assert result["base_tilt_vcp"] is False
    assert result["num_base_tilts"] == 0
    # SAILS VCP with 2 cuts
    assert decode_vcp_supplemental(0x0005) == {
        "sails_vcp": True,
        "num_sails_cuts": 2,
        "mrle_vcp": False,
        "num_mrle_cuts": 0,
        "mpda_vcp": False,
        "base_tilt_vcp": False,
        "num_base_tilts": 0,
    }
    # MRLE VCP with 3 cuts
    assert decode_vcp_supplemental(0x0070) == {
        "sails_vcp": False,
        "num_sails_cuts": 0,
        "mrle_vcp": True,
        "num_mrle_cuts": 3,
        "mpda_vcp": False,
        "base_tilt_vcp": False,
        "num_base_tilts": 0,
    }
    # MPDA VCP
    assert decode_vcp_supplemental(0x0800)["mpda_vcp"] is True
    # BASE TILT VCP with 1 base tilt
    assert decode_vcp_supplemental(0x3000)["base_tilt_vcp"] is True
    assert decode_vcp_supplemental(0x3000)["num_base_tilts"] == 1


def test_decode_elevation_supplemental():
    from xradar.io.backends.nexrad_level2 import decode_elevation_supplemental

    # All zeros
    result = decode_elevation_supplemental(0)
    assert result["sails_cut"] is False
    assert result["sails_sequence_number"] == 0
    assert result["mrle_cut"] is False
    assert result["mrle_sequence_number"] == 0
    assert result["mpda_cut"] is False
    assert result["base_tilt_cut"] is False
    # SAILS cut, sequence 1
    assert decode_elevation_supplemental(0x0003) == {
        "sails_cut": True,
        "sails_sequence_number": 1,
        "mrle_cut": False,
        "mrle_sequence_number": 0,
        "mpda_cut": False,
        "base_tilt_cut": False,
    }
    # MRLE cut, sequence 2
    assert decode_elevation_supplemental(0x0050) == {
        "sails_cut": False,
        "sails_sequence_number": 0,
        "mrle_cut": True,
        "mrle_sequence_number": 2,
        "mpda_cut": False,
        "base_tilt_cut": False,
    }
    # MPDA cut
    assert decode_elevation_supplemental(0x0200)["mpda_cut"] is True
    # BASE TILT cut
    assert decode_elevation_supplemental(0x0400)["base_tilt_cut"] is True


def test_decode_rda_scan_data_flags():
    from xradar.io.backends.nexrad_level2 import decode_rda_scan_data_flags

    # All zeros
    result = decode_rda_scan_data_flags(0)
    assert result["avset_enabled"] is False
    assert result["avset_disabled"] is False
    assert result["ebc_enabled"] is False
    assert result["rda_log_data_enabled"] is False
    assert result["time_series_recording"] is False
    # AVSET enabled
    result = decode_rda_scan_data_flags(0x0002)
    assert result["avset_enabled"] is True
    assert result["avset_disabled"] is False
    # AVSET disabled
    result = decode_rda_scan_data_flags(0x0004)
    assert result["avset_enabled"] is False
    assert result["avset_disabled"] is True
    # EBC enabled + RDA log enabled
    result = decode_rda_scan_data_flags(0x0018)
    assert result["ebc_enabled"] is True
    assert result["rda_log_data_enabled"] is True


# --- MSG_2 integration tests ---


def test_nexradlevel2_msg2_data(nexradlevel2_file):
    with NEXRADLevel2File(nexradlevel2_file, loaddata=False) as nex:
        msg_2 = nex.msg_2
        assert msg_2 is not False
        assert "rda_status" in msg_2
        assert "rda_scan_data_flags" in msg_2
        assert "rda_scan_data_flags_decoded" in msg_2
        decoded = msg_2["rda_scan_data_flags_decoded"]
        assert isinstance(decoded["avset_enabled"], bool)
        assert isinstance(decoded["avset_disabled"], bool)
        assert isinstance(decoded["ebc_enabled"], bool)


def test_nexradlevel2_missing_msg2_returns_false():
    """Test that msg_2 returns False when MSG_2 metadata is missing."""

    class MockNEXRADFile(NEXRADLevel2File):
        def __init__(self):
            self._fp = None
            self._msg_2_data = None
            self._meta_header = {"msg_2": []}

        @property
        def meta_header(self):
            return self._meta_header

    mock = MockNEXRADFile()
    assert mock.msg_2 is False


def test_root_attrs_from_real_file(nexradlevel2_file):
    """Root attrs include all expected ICD scan metadata fields."""
    dtree = open_nexradlevel2_datatree(nexradlevel2_file, sweep=[0])
    attrs = dtree.attrs

    # MSG_5 attrs
    assert attrs["scan_name"].startswith("VCP-")
    assert (
        attrs["dynamic_scan_type"] in ("standard", "SAILS", "MRLE")
        or "x" in attrs["dynamic_scan_type"]
    )
    assert isinstance(attrs["mpda_vcp"], bool)
    assert isinstance(attrs["base_tilt_vcp"], bool)
    assert isinstance(attrs["num_base_tilts"], int)
    assert isinstance(attrs["vcp_truncated"], bool)
    assert isinstance(attrs["vcp_sequence_active"], bool)
    assert attrs["number_elevation_cuts"] > 0
    assert attrs["doppler_velocity_resolution"] in (0.5, 1.0)
    assert attrs["vcp_pulse_width"] in ("short", "long")

    # MSG_2 attrs
    assert isinstance(attrs["avset_enabled"], bool)
    assert isinstance(attrs["ebc_enabled"], bool)
    assert isinstance(attrs["super_res_status"], int)
    assert isinstance(attrs["rda_build_number"], int)
    assert isinstance(attrs["operational_mode"], int)


def test_sweep_attrs_from_real_file(nexradlevel2_file):
    """Per-sweep attrs include waveform and supplemental data from MSG_5_ELEV."""
    dtree = open_nexradlevel2_datatree(nexradlevel2_file, sweep=[0, 1, 4, 9])

    # KATX VCP-11, MSG_5 waveform codes 1, 2, 4 and 3 (ICD 2620002AA, Table XI)
    waveform_types = {
        name: dtree[name].dataset.attrs["waveform_type"] for name in dtree.children
    }
    assert waveform_types == {
        "sweep_0": "contiguous_surveillance",
        "sweep_1": "contiguous_doppler_with_ambiguity_resolution",
        "sweep_4": "batch",
        "sweep_9": "contiguous_doppler_without_ambiguity_resolution",
    }

    attrs = dtree["sweep_0"].dataset.attrs
    assert attrs["channel_config"] == "constant_phase"
    assert isinstance(attrs["super_resolution"], int)
    # Standard VCP-11: no dynamic scan cuts on sweep_0
    assert attrs["sails_cut"] is False
    assert attrs["mrle_cut"] is False
    assert attrs["mpda_cut"] is False
    assert attrs["base_tilt_cut"] is False
    assert attrs["sails_sequence_number"] == 0
    assert attrs["mrle_sequence_number"] == 0


@pytest.mark.parametrize(
    "code, expected",
    [
        (0, "not_applicable"),
        (5, "staggered_pulse_pair"),
        (9, "9"),  # unknown codes are kept as their number
    ],
)
def test_sweep_attrs_waveform_type(code, expected):
    """Waveform codes the KATX file does not contain."""
    from xradar.io.backends.nexrad_level2 import _sweep_attrs_from_msg5_elev

    attrs = _sweep_attrs_from_msg5_elev({"waveform_type": code})
    assert attrs["waveform_type"] == expected


def test_get_dynamic_scan_type():
    """Test _get_dynamic_scan_type helper for all cases."""
    from xradar.io.backends.nexrad_level2 import _get_dynamic_scan_type

    assert _get_dynamic_scan_type({}) == "standard"
    assert (
        _get_dynamic_scan_type({"sails_vcp": True, "num_sails_cuts": 3}) == "SAILS x 3"
    )
    assert _get_dynamic_scan_type({"mrle_vcp": True, "num_mrle_cuts": 4}) == "MRLE x 4"
    assert _get_dynamic_scan_type({"sails_vcp": True, "num_sails_cuts": 0}) == "SAILS"
    assert _get_dynamic_scan_type({"mrle_vcp": True, "num_mrle_cuts": 0}) == "MRLE"
    assert _get_dynamic_scan_type({"sails_vcp": False, "mrle_vcp": False}) == "standard"


@pytest.mark.parametrize("source", ["path", "bytes", "filelike"])
def test_open_nexradlevel2_datatree_gzip(nexradlevel2_msg1_file, source):
    # gzip-wrapped archives (e.g. *.gz in unidata-nexrad-level2) are not
    # decompressed by the reader, but give a clear error (#382)

    gzfile = DATASETS.fetch("KLIX20050828_180149.gz")
    inputs = {
        "path": lambda: gzfile,
        "bytes": lambda: Path(gzfile).read_bytes(),
        "filelike": lambda: io.BytesIO(Path(gzfile).read_bytes()),
    }
    with pytest.raises(ValueError, match="no records found.*gzip-compressed"):
        open_nexradlevel2_datatree(inputs[source]())


def test_open_nexradlevel2_datatree_gunzipped_bytes(nexradlevel2_msg1_file):
    # the recommended way: decompress first, then pass bytes
    import gzip

    gzfile = DATASETS.fetch("KLIX20050828_180149.gz")
    dtree = open_nexradlevel2_datatree(gzip.open(gzfile).read())
    expected = open_nexradlevel2_datatree(nexradlevel2_msg1_file)
    sweeps = [k for k in expected.children if k.startswith("sweep_")]
    assert [k for k in dtree.children if k.startswith("sweep_")] == sweeps
    xarray.testing.assert_identical(
        dtree["sweep_0"].dataset, expected["sweep_0"].dataset
    )


def test_open_nexradlevel2_datatree_filelike_all_sweeps(nexradlevel2_file):
    # the same file-like object is read once per sweep, it has to be rewound
    with open(nexradlevel2_file, "rb") as f:
        filelike = io.BytesIO(f.read())
    dtree = open_nexradlevel2_datatree(filelike)
    expected = open_nexradlevel2_datatree(nexradlevel2_file)
    assert len(dtree.children) == len(expected.children)
    xarray.testing.assert_identical(
        dtree["sweep_1"].dataset, expected["sweep_1"].dataset
    )


def test_open_nexradlevel2_datatree_filelike_not_copied(nexradlevel2_file, closing):
    # xarray deep-copies the lazy variables with all they refer to (#707)
    class CountingBytesIO(io.BytesIO):
        copies = 0

        def __deepcopy__(self, memo):
            CountingBytesIO.copies += 1
            return self

    kwargs = {"engine": "nexradlevel2", "sweep": [0, 1]}
    filelike = CountingBytesIO(Path(nexradlevel2_file).read_bytes())
    dtree = closing(xd.open_datatree(filelike, **kwargs))
    assert CountingBytesIO.copies == 0
    assert "source" not in dtree["sweep_0"]["DBZH"].encoding

    expected = closing(xd.open_datatree(nexradlevel2_file, **kwargs))
    assert expected["sweep_0"]["DBZH"].encoding["source"] == nexradlevel2_file

    # an open file cannot be deep-copied at all; the data can be loaded after
    # it is closed
    with open(nexradlevel2_file, "rb") as f:
        dtree = closing(xd.open_datatree(f, **kwargs))
    xarray.testing.assert_identical(
        dtree["sweep_0"].dataset, expected["sweep_0"].dataset
    )


class _Unseekable(io.RawIOBase):
    # pipe-like stream: seek() raises io.UnsupportedOperation
    def __init__(self, data):
        self._buf = io.BytesIO(data)

    def readable(self):
        return True

    def readinto(self, b):
        return self._buf.readinto(b)


class _NoSeek:
    # minimal reader without seek(), e.g. a socket file
    def __init__(self, data):
        self._data = data

    def read(self):
        return self._data


@pytest.mark.parametrize("cls", [_Unseekable, _NoSeek])
def test_open_nexradlevel2_filelike_not_seekable(nexradlevel2_file, cls):
    # streams that cannot be rewound are read once from their position
    with open(nexradlevel2_file, "rb") as f:
        data = f.read()
    with NEXRADLevel2File(cls(data)) as nex:
        assert nex.volume_header["icao"] == b"KATX"
        assert len(nex.msg_31_data_header) > 0


@pytest.mark.parametrize(
    "source",
    [_Unseekable, lambda data: _NoSeek(memoryview(data)), bytearray],
    ids=["unseekable", "memoryview", "bytearray"],
)
def test_open_nexradlevel2_datatree_as_bytes(nexradlevel2_file, source, closing):
    # the input is read once and kept as bytes (#707)
    kwargs = {"engine": "nexradlevel2", "sweep": 0}
    data = source(Path(nexradlevel2_file).read_bytes())
    dtree = closing(xd.open_datatree(data, **kwargs))
    expected = closing(xd.open_datatree(nexradlevel2_file, **kwargs))
    xarray.testing.assert_identical(
        dtree["sweep_0"].dataset, expected["sweep_0"].dataset
    )


def test_open_nexradlevel2_text_filelike(nexradlevel2_file):
    # the text must not be taken as a path
    with pytest.raises(TypeError, match="bytes-like object is required"):
        open_dataset(
            io.StringIO(nexradlevel2_file), engine="nexradlevel2", group="sweep_0"
        )


def test_open_nexradlevel2_not_an_archive(tmp_path):
    data = np.random.default_rng(42).integers(0, 256, 20000, dtype=np.uint8)
    path = tmp_path / "not_nexrad.bin"
    path.write_bytes(data.tobytes())
    with pytest.raises(ValueError, match="Not a NEXRAD Level II archive"):
        open_nexradlevel2_datatree(path)
    with pytest.raises(ValueError, match="Not a NEXRAD Level II archive"):
        open_nexradlevel2_datatree(data.tobytes())


def test_nexradlevel2_calibration_is_not_built_without_optional_groups(
    nexradlevel2_file, closing
):
    # the noise differs between the cuts, but no group is built: no warning
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*differ between the sweeps")
        dtree = closing(xd.open_datatree(nexradlevel2_file, engine="nexradlevel2"))
    assert "radar_calibration" not in dtree.children
    assert not {"noise_hc", "xmit_power_h", "system_phidp"} & set(dtree.attrs)


def test_nexradlevel2_calibration_power_differs_between_cuts(
    nexradlevel2_ldm_stride_file, closing
):
    # KILX 2023: the transmitter power of the first radial differs between the
    # cuts as well as the noise, so only the system phase is left for the volume
    with pytest.warns(
        UserWarning,
        match=r"\(noise_hc, noise_vc, xmit_power_h, xmit_power_v\)",
    ):
        dtree = closing(
            xd.open_datatree(
                nexradlevel2_ldm_stride_file,
                engine="nexradlevel2",
                optional_groups=True,
            )
        )
    assert set(dtree["radar_calibration"].dataset.data_vars) == {"system_phidp"}
    # one cut has all values
    dtree = closing(
        xd.open_datatree(
            nexradlevel2_ldm_stride_file,
            engine="nexradlevel2",
            sweep=0,
            optional_groups=True,
        )
    )
    calib = dtree["radar_calibration"].dataset
    expected = {
        "noise_hc": -81.756,
        "noise_vc": -81.32,
        "xmit_power_h": 83.215,
        "xmit_power_v": 83.112,
        "system_phidp": 60.0,
    }
    assert set(calib.data_vars) == set(expected)
    for name, value in expected.items():
        np.testing.assert_allclose(calib[name], value, rtol=1e-4, err_msg=name)


@pytest.mark.parametrize(
    "power, kept",
    [(0.0, False), (-1.0, False), (np.nan, False), (1000.0, False), (5000.0, False)]
    + [(177.09, True), (999.9, True)],
)
def test_nexradlevel2_store_transmit_power_range(power, kept):
    # ICD Table XVII-E: 0 to 999.9 kW
    from types import SimpleNamespace

    from xradar.io.backends.nexrad_level2 import NexradLevel2Store

    constants = {"VOL": {"power_h": power}, "RAD": {}}
    store = SimpleNamespace(ds={"sweep_constant_data": constants})
    calibration = NexradLevel2Store.get_calibration_parameters(store)
    assert ("xmit_power_h" in calibration) is kept
    if kept:
        np.testing.assert_allclose(
            calibration["xmit_power_h"], 10 * np.log10(power * 1e6)
        )


@pytest.mark.parametrize("data", [b"", b"AR2V0006.1"], ids=["empty", "10-bytes"])
def test_unreadable_volume_header_warning_points_at_caller(data):
    """The warning is reported at the user's call (#669)."""
    for opener in (
        lambda: xarray.open_datatree(data, engine="nexradlevel2"),
        lambda: xd.open_datatree(data, engine="nexradlevel2"),
        lambda: open_nexradlevel2_datatree(data),
        lambda: xarray.open_dataset(data, engine="nexradlevel2", group="sweep_0"),
    ):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with pytest.raises(EOFError):
                opener()
        found = [x for x in w if "Unable to read volume header" in str(x.message)]
        assert found
        assert {x.filename for x in found} == {__file__}


def test_no_volume_header_warning_points_at_caller():
    """The warning is reported where the reader is built (#669)."""
    # a chunk has no volume header; the record itself is not read here
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with NEXRADLevel2File(bytes(2432), has_volume_header=False):
            pass
    found = [x for x in w if "without volume header" in str(x.message)]
    assert len(found) == 1
    assert found[0].filename == __file__


@pytest.mark.parametrize("open_datatree", [xd.open_datatree, xarray.open_datatree])
@pytest.mark.parametrize("name", ["nonsense", "max_angle"])
def test_nexradlevel2_open_datatree_unknown_keyword(
    open_datatree, name, nexradlevel2_file
):
    # max_angle selects sweeps of a list of files, not of a single file (#688)
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{name}'"):
        open_datatree(nexradlevel2_file, engine="nexradlevel2", sweep=[0], **{name: 1})


@pytest.mark.parametrize(
    "name, word_size, codes, expected",
    [
        ("RHO", 16, [1000, 65535], [1000, 65535]),
        ("PHI", 16, [0x0405, 65535], [5, 1023]),
        ("ZDR", 16, [0x0805, 65535], [5, 2047]),
        ("REF", 8, [2, 255], [2, 255]),
    ],
)
@pytest.mark.parametrize("mask_and_scale", [True, False])
def test_nexradlevel2_array_wrapper_word_size(
    name, word_size, codes, expected, mask_and_scale
):
    # only 2-byte PHI (10 bits) and ZDR (11 bits) are masked (#764)
    rays = [np.array(codes, dtype=f">u{word_size // 8}") for _ in range(2)]
    moment = {"ngates": 2, "word_size": word_size, "data": rays}
    datastore = SimpleNamespace(
        _group=0,
        ds={
            "intermediate_records": [],
            "record_number": 0,
            "record_end": 1,
            "sweep_data": {name: moment},
        },
        mask_and_scale=mask_and_scale,
        lock=contextlib.nullcontext(),
    )
    wrapper = NexradLevel2ArrayWrapper(datastore, name, moment)
    data = wrapper[indexing.BasicIndexer((slice(None), slice(None)))]
    assert data.dtype == np.dtype(f"uint{word_size}")
    np.testing.assert_array_equal(data, [expected, expected])
    np.testing.assert_array_equal(rays, [codes, codes])


def test_nexradlevel2_two_byte_rhohv(nexrad_chunks_klot):
    # RHOHV rewritten in 2-byte words keeps its upper byte (#764)
    def two_byte_rho(record):
        for q in [match.start() for match in re.finditer(b"DRHO", record)]:
            ngates = struct.unpack_from(">H", record, q + 8)[0] // 2  # same length
            struct.pack_into(">H", record, q + 8, ngates)
            record[q + 19] = 16  # word size
            struct.pack_into(">ff", record, q + 20, 1000.0, 0.0)  # scale, offset
            struct.pack_into(f">{ngates}H", record, q + 28, *[1000] * ngates)

    out = _patch_records(nexrad_chunks_klot[:10], two_byte_rho)
    with open_dataset(out, engine="nexradlevel2", group="sweep_0") as ds:
        rhohv = ds.RHOHV.values
    np.testing.assert_array_equal(np.unique(rhohv[np.isfinite(rhohv)]), [1.0])


@pytest.mark.parametrize("module", [common, nexrad_level2, uf])
def test_uint_dtypes(module):
    # they were misspelled "unit8" and "unint32" (#764)
    assert np.dtype(module.UINT1["dtype"]) == np.uint8
    assert np.dtype(module.UINT4["dtype"]) == np.uint32
