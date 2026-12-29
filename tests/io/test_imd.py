#!/usr/bin/env python
# Copyright (c) 2024-2026, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""Tests for `io.backends.imd` module."""

import os
import warnings
from datetime import datetime
from functools import partial

import numpy as np
import pytest
import xarray as xr
from xarray import DataTree, open_dataset

from xradar.io.backends import group_imd_files, imd, open_imd_datatree, open_imd_volumes
from xradar.io.backends.imd import _conform_imd_sweep, imd_mapping


def test_imd_mapping_is_cfradial2():
    # Base single-pol moments
    assert imd_mapping["T"] == "DBTH"
    assert imd_mapping["Z"] == "DBZH"
    assert imd_mapping["V"] == "VRADH"
    assert imd_mapping["W"] == "WRADH"
    # Dual-pol moments IMD actually ships (on sites like Jaipur S-band).
    # RHOHV/PHIDP/KDP are *not* distributed by IMD and are intentionally
    # absent from the mapping.
    assert imd_mapping["ZDR"] == "ZDR"
    assert imd_mapping["HCLASS"] == "HCLASS"


def test_open_dataset_imd(imd_file, closing):
    ds = closing(open_dataset(imd_file, engine="imd"))
    # CfRadial2 sweep-level scalars are present
    assert "sweep_number" in ds.variables
    assert "sweep_mode" in ds.variables
    assert "scan_type" in ds.variables
    assert str(ds["scan_type"].values) in {
        "ppi",
        "rhi",
        "ppi_sector",
        "rhi_sector",
        "unknown",
    }
    assert "sweep_fixed_angle" in ds.variables
    # at least one moment renamed to CfRadial2
    assert set(ds.data_vars) & {"DBZH", "VRADH", "DBTH", "WRADH"}
    # range built from firstGateRange/gateSize
    assert "range" in ds.coords
    assert ds["range"].attrs.get("units") == "meters"
    # station coords promoted
    assert "latitude" in ds.coords
    assert "longitude" in ds.coords
    assert "altitude" in ds.coords
    # close callable present for resource cleanup
    assert callable(getattr(ds, "_close", None))
    ds.close()


def test_open_dataset_imd_ray_dim_time(imd_file, closing):
    ds = closing(open_dataset(imd_file, engine="imd", ray_dim="time"))
    assert "time" in ds.dims


def test_open_imd_datatree_single_file(imd_file, closing):
    dtree = closing(open_imd_datatree(imd_file))
    assert isinstance(dtree, DataTree)
    assert "/" in [n.path for n in dtree.subtree]
    assert "sweep_0" in dtree.children
    # station coords on root, not on sweep
    assert "latitude" in dtree.dataset.coords
    assert "longitude" in dtree.dataset.coords
    assert "altitude" in dtree.dataset.coords
    # sweep_group_name and sweep_fixed_angle on root
    assert "sweep_group_name" in dtree.dataset.variables
    assert "sweep_fixed_angle" in dtree.dataset.variables
    # moment present on sweep
    sw0 = dtree["sweep_0"].dataset
    assert set(sw0.data_vars) & {"DBZH", "VRADH", "DBTH", "WRADH"}


def test_open_imd_datatree_volume(imd_volume_files, closing):
    dtree = closing(open_imd_datatree(imd_volume_files))
    assert isinstance(dtree, DataTree)
    sweep_groups = [k for k in dtree.match("sweep_*")]
    assert len(sweep_groups) == len(imd_volume_files)
    # sweeps sorted by fixed angle ascending
    angles = dtree.dataset["sweep_fixed_angle"].values
    assert np.all(np.diff(angles) >= 0)
    # sweep_number matches position
    for i, sw in enumerate(sweep_groups):
        assert int(dtree[sw].dataset["sweep_number"].values) == i


def test_xr_open_datatree_imd_engine(imd_file, closing):
    """End-to-end: `xr.open_datatree(file, engine="imd")` returns a DataTree."""
    import xarray as xr

    dtree = closing(xr.open_datatree(imd_file, engine="imd"))
    assert isinstance(dtree, DataTree)
    assert "sweep_0" in dtree.children


def test_xd_open_datatree_imd_engine(imd_file, closing):
    """End-to-end: `xd.open_datatree(file, engine="imd")` returns a DataTree."""
    import xradar as xd

    dtree = closing(xd.open_datatree(imd_file, engine="imd"))
    assert isinstance(dtree, DataTree)
    assert "sweep_0" in dtree.children


def test_open_imd_datatree_no_futurewarning(imd_volume_files, closing):
    """The multi-file `open_imd_datatree` carve-out must not emit FutureWarning."""
    import warnings

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        closing(open_imd_datatree(imd_volume_files))
    future = [
        w
        for w in captured
        if issubclass(w.category, FutureWarning)
        and "open_imd_datatree" in str(w.message)
    ]
    assert future == [], f"open_imd_datatree must not warn: {future}"


def test_open_imd_datatree_angle_filter(imd_volume_files, closing):
    """min_angle/max_angle forwarded to util.create_volume."""
    # Load first to learn the actual angles, then filter to just the lowest.
    dtree = closing(open_imd_datatree(imd_volume_files))
    angles = sorted(float(a) for a in dtree.dataset["sweep_fixed_angle"].values)
    cutoff = (angles[0] + angles[1]) / 2  # keep only the first sweep

    filtered = closing(open_imd_datatree(imd_volume_files, max_angle=cutoff))
    filtered_angles = [float(a) for a in filtered.dataset["sweep_fixed_angle"].values]
    assert len(filtered_angles) == 1
    assert filtered_angles[0] <= cutoff


def test_open_imd_datatree_single_file_kwargs_reject_cv_kwargs(imd_file):
    """create_volume kwargs are only valid for multi-file input."""
    with pytest.raises(TypeError):
        open_imd_datatree(imd_file, min_angle=0.0)


def test_open_imd_volumes_single_volume(imd_volume_files):
    """Passing one volume's worth of files yields a single vcp_NN child."""
    tree = open_imd_volumes(imd_volume_files)
    assert list(tree.children) == ["vcp_00"]
    assert "sweep_0" in tree["vcp_00"].children
    assert len(tree["vcp_00"].children) == len(imd_volume_files)
    # parent root has IMD metadata
    assert tree.attrs.get("institution") == "India Meteorological Department"


def test_open_imd_volumes_multi_volume(imd_volume_files, tmp_path):
    """Two volumes with different stems -> vcp_00 and vcp_01."""
    import shutil

    # Fake a second volume by copying the fixture files under a new stem
    vol2 = []
    for src in imd_volume_files:
        base = os.path.basename(src)
        new_base = base.replace("JPR220822135253", "JPR220822145253")
        dst = tmp_path / new_base
        shutil.copyfile(src, dst)
        vol2.append(str(dst))

    tree = open_imd_volumes(imd_volume_files + vol2)
    assert list(tree.children) == ["vcp_00", "vcp_01"]
    for vcp in ("vcp_00", "vcp_01"):
        assert "sweep_0" in tree[vcp].children


def test_open_imd_volumes_empty_raises(tmp_path):
    with pytest.raises(ValueError, match="No IMD files"):
        open_imd_volumes(str(tmp_path))


def test_group_imd_files_from_list(tmp_path):
    # two volumes mixed: A has 3 sweeps, B has 2 sweeps
    names = [
        "GOA210515003646-IMD-C.nc",
        "GOA210515003646-IMD-C.nc.1",
        "GOA210515003646-IMD-C.nc.2",
        "GOA210515012233-IMD-C.nc",
        "GOA210515012233-IMD-C.nc.1",
        "unrelated.txt",  # should be skipped
    ]
    paths = [tmp_path / n for n in names]
    for p in paths:
        p.touch()

    groups = group_imd_files([str(p) for p in paths])
    assert len(groups) == 2
    # lexical stem order: 003646 before 012233
    assert [os.path.basename(p) for p in groups[0]] == [
        "GOA210515003646-IMD-C.nc",
        "GOA210515003646-IMD-C.nc.1",
        "GOA210515003646-IMD-C.nc.2",
    ]
    assert [os.path.basename(p) for p in groups[1]] == [
        "GOA210515012233-IMD-C.nc",
        "GOA210515012233-IMD-C.nc.1",
    ]


def test_group_imd_files_from_directory(tmp_path):
    for name in [
        "GOA210515003646-IMD-C.nc",
        "GOA210515003646-IMD-C.nc.1",
        "GOA210515003646-IMD-C.nc.2",
        "README.md",
    ]:
        (tmp_path / name).touch()

    groups = group_imd_files(str(tmp_path))
    assert len(groups) == 1
    assert len(groups[0]) == 3


def test_group_imd_files_from_glob(tmp_path):
    names = [
        "GOA210515003646-IMD-C.nc",
        "GOA210515003646-IMD-C.nc.1",
        "unrelated.txt",
    ]
    for n in names:
        (tmp_path / n).touch()

    groups = group_imd_files(str(tmp_path / "GOA*"))
    assert len(groups) == 1
    assert len(groups[0]) == 2


def test_open_imd_datatree_optional_groups(imd_file, closing):
    dtree = closing(open_imd_datatree(imd_file, optional_groups=True))
    assert "radar_parameters" in dtree.children
    assert "georeferencing_correction" in dtree.children
    assert "radar_calibration" in dtree.children

    # radar_parameters must carry IMD's mapped beam widths / bandwidth
    rp = dtree["radar_parameters"].dataset
    assert "radar_beam_width_h" in rp.variables
    assert "radar_beam_width_v" in rp.variables
    assert "radar_receiver_bandwidth" in rp.variables
    # sanity: beam width is a small positive angle, not NaN
    bw_h = float(rp["radar_beam_width_h"].values)
    assert 0 < bw_h < 10

    # georeferencing_correction is legitimately empty -- IMD has no corrections
    assert not dtree["georeferencing_correction"].dataset.data_vars

    # radar_calibration carries IMD-named cal scalars (not canonical CfRadial2).
    # pulse_width now lives on the sweep per FM 301 Table 8a, not in cal.
    rc = dtree["radar_calibration"].dataset
    expected_cal = {"calibConst", "radarConst", "calNoise"}
    assert expected_cal.issubset(
        rc.data_vars
    ), f"expected {expected_cal} in /radar_calibration, got {set(rc.data_vars)}"


OPTIONAL_GROUPS = ["radar_parameters", "georeferencing_correction", "radar_calibration"]


def test_open_imd_datatree_volume_optional_groups(imd_volume_files, closing):
    # create_volume only copies the sweeps, the optional groups of a volume
    # from several files were dropped (#468)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # the files of a volume agree
        dtree = closing(open_imd_datatree(imd_volume_files, optional_groups=True))
    single = closing(open_imd_datatree(imd_volume_files[0], optional_groups=True))
    assert len(dtree.match("sweep_*")) == len(imd_volume_files)
    for name in OPTIONAL_GROUPS:
        xr.testing.assert_identical(
            dtree[name].to_dataset(inherit=False),
            single[name].to_dataset(inherit=False),
        )
    assert float(dtree["radar_parameters"].dataset["radar_beam_width_h"]) > 0
    assert {"calibConst", "radarConst", "calNoise"}.issubset(
        dtree["radar_calibration"].dataset.data_vars
    )
    # still usable
    assert "x" in dtree.xradar.georeference()["sweep_0"].dataset
    # not added by default
    plain = closing(open_imd_datatree(imd_volume_files))
    assert not set(OPTIONAL_GROUPS) & set(plain.children)


def test_open_imd_volumes_optional_groups(imd_volume_files, closing):
    tree = closing(open_imd_volumes(imd_volume_files, optional_groups=True))
    assert set(OPTIONAL_GROUPS).issubset(tree["vcp_00"].children)


def test_open_imd_datatree_volume_optional_groups_differ(
    imd_volume_files, monkeypatch, closing
):
    # a single set of values can't describe files that differ: they are left out
    open_single = imd._open_single_imd_datatree
    calls = []

    def patched(filename, **kwargs):
        tree = open_single(filename, **kwargs)
        calls.append(filename)
        if len(calls) == 2:
            calib = tree["radar_calibration"].to_dataset(inherit=False)
            tree["radar_calibration"] = DataTree(
                calib.assign(radarConst=calib["radarConst"] + 1.0)
            )
        return tree

    monkeypatch.setattr(imd, "_open_single_imd_datatree", patched)
    with pytest.warns(UserWarning, match=r"differ between the files \(radarConst\)"):
        dtree = closing(open_imd_datatree(imd_volume_files, optional_groups=True))
    first = closing(open_single(imd_volume_files[0], optional_groups=True))
    calib = dtree["radar_calibration"].dataset
    assert "radarConst" not in calib
    assert set(calib.data_vars) == set(first["radar_calibration"].dataset.data_vars) - {
        "radarConst"
    }


def test_open_dataset_imd_reindex_angle(imd_file, closing):
    """reindex_angle should produce a 360-bin azimuth grid spanning 0-360°."""
    ds = closing(
        open_dataset(
            imd_file,
            engine="imd",
            reindex_coord={
                "angle": {
                    "start_angle": 0.0,
                    "stop_angle": 360.0,
                    "angle_res": 1.0,
                    "direction": 1,
                }
            },
        )
    )
    assert ds.sizes["azimuth"] == 360
    az = ds["azimuth"].values
    assert az[0] >= 0.0
    assert az[-1] < 360.0
    assert np.all(np.diff(az) > 0)
    ds.close()


def test_open_imd_datatree_has_cfradial2_required_vars(imd_file, closing):
    """FM 301 Table 7a: prt_mode and follow_mode are required on each sweep."""
    dtree = closing(open_imd_datatree(imd_file))
    sw = dtree["sweep_0"].dataset
    assert "prt_mode" in sw.variables
    assert "follow_mode" in sw.variables
    assert str(sw["prt_mode"].values) in {"fixed", "staggered", "not_set"}
    assert str(sw["follow_mode"].values) == "not_set"


def test_open_dataset_imd_fm301_sweep_metadata(imd_file, closing):
    """FM 301 Tables 7b and 8a: PRT, scan_rate, n_samples on (time,) dim."""
    ds = closing(open_dataset(imd_file, engine="imd"))
    # azimuth/elevation coord attrs match Table 7b
    assert ds["azimuth"].attrs["standard_name"] == "sensor_to_target_azimuth_angle"
    assert ds["azimuth"].attrs["axis"] == "radial_azimuth_coordinate"
    assert ds["elevation"].attrs["standard_name"] == "sensor_to_target_elevation_angle"
    assert ds["elevation"].attrs["axis"] == "radial_elevation_coordinate"

    # range coord attrs match Table 6b
    assert ds["range"].attrs["standard_name"] == "projection_range_coordinate"
    assert ds["range"].attrs["axis"] == "radial_range_coordinate"

    # Each moment carries the FM 301 Table 9.iv coordinates attribute
    for m in ("DBZH", "VRADH", "WRADH", "DBTH"):
        if m in ds.data_vars:
            assert ds[m].attrs.get("coordinates") == "elevation azimuth range"

    # PRF-derived time-dim metadata (Table 8a)
    n_rays = ds.sizes.get("time") or ds.sizes.get("azimuth")
    for v in ("prt", "scan_rate", "n_samples", "pulse_width"):
        if v in ds.variables:
            assert ds[v].ndim == 1
            assert ds[v].shape[0] == n_rays

    # frequency coord (Table 6a) in Hz
    if "frequency" in ds.coords:
        f = float(ds["frequency"].values[0])
        # C-band ~4-8 GHz, S-band ~2-4 GHz, X-band ~8-12 GHz
        assert 1e9 < f < 2e10
        assert ds["frequency"].attrs.get("units") == "s-1"
    ds.close()


def test_open_imd_datatree_fm301_root_attrs(imd_file, closing):
    """FM 301 Table 2: mandatory global attributes."""
    dtree = closing(open_imd_datatree(imd_file))
    assert dtree.attrs["Conventions"] == "CF-1.8, WMO CF-1.0, ACDD-1.3"
    assert dtree.attrs["wmo__cf_profile"] == "FM 301-XX"
    assert dtree.attrs["platform_is_mobile"] == "false"
    assert dtree.attrs["institution"] == "India Meteorological Department"


def test_open_dataset_imd_moment_attrs(imd_file, closing):
    """Moments should carry canonical CfRadial2 standard_name/long_name/units."""
    ds = closing(open_dataset(imd_file, engine="imd"))
    for mname in ("DBTH", "DBZH", "VRADH", "WRADH"):
        if mname not in ds.data_vars:
            continue
        attrs = ds[mname].attrs
        assert "standard_name" in attrs, f"{mname} missing standard_name"
        assert "long_name" in attrs, f"{mname} missing long_name"
        assert "units" in attrs, f"{mname} missing units"
        # stale packed-int8 attrs must not leak through after mask_and_scale
        assert "valid_range" not in attrs
        assert "below_threshold" not in attrs
    if "DBZH" in ds.data_vars:
        assert ds["DBZH"].attrs["units"] == "dBZ"
        assert "reflectivity" in ds["DBZH"].attrs["standard_name"]
    ds.close()


def test_open_dataset_imd_keeps_fill_value_when_raw(imd_file, closing):
    """With ``mask_and_scale=False`` the moments keep ``_FillValue`` (#755)."""
    raw = closing(open_dataset(imd_file, engine="imd", mask_and_scale=False))
    decoded = closing(open_dataset(imd_file, engine="imd"))
    for mname in ("DBTH", "DBZH", "VRADH", "WRADH"):
        if mname not in raw.data_vars:
            continue
        assert "_FillValue" in raw[mname].attrs
        # decoded: the code is in the encoding, not in the attributes
        assert "_FillValue" not in decoded[mname].attrs
        assert decoded[mname].encoding["_FillValue"] == raw[mname].attrs["_FillValue"]


def _write_tiny_imd(path, elevation, times):
    """One local IMD-shaped NetCDF file. No download."""
    xr.Dataset(
        {
            "radialAzim": ("radial", np.asarray([10.0, 20.0], dtype="float32")),
            "elevationAngle": np.float32(elevation),
            "radialTime": ("radial", np.asarray(times, dtype="datetime64[ns]")),
            "Z": (("radial", "bin"), np.zeros((2, 2), dtype="float32")),
            "scanType": np.int32(4),
            "firstGateRange": np.float32(0.0),
            "gateSize": np.float32(250.0),
        }
    ).to_netcdf(path)
    return path


def test_open_imd_datatree_sweep_not_passed_to_netcdf(tmp_path, closing):
    """``sweep`` is accepted as ``engine="imd"`` does, and netCDF4 never sees it."""
    import xradar as xd

    first = _write_tiny_imd(
        tmp_path / "sweep_a.nc",
        0.5,
        ["2022-08-22T13:52:53", "2022-08-22T13:52:54"],
    )
    second = _write_tiny_imd(
        tmp_path / "sweep_b.nc",
        1.5,
        ["2022-08-22T13:53:53", "2022-08-22T13:53:54"],
    )

    plain = closing(open_imd_datatree(first))
    assert "sweep_0" in plain.children

    single = closing(open_imd_datatree(first, sweep=0))
    assert list(single.children) == ["sweep_0"]

    named = closing(open_imd_datatree(first, sweep="sweep_0"))
    assert "sweep_0" in named.children

    listed = closing(open_imd_datatree(first, sweep=[0]))
    assert "sweep_0" in listed.children

    one_list = closing(open_imd_datatree([first], sweep=0))
    assert "sweep_0" in one_list.children

    via_open = closing(xd.open_datatree([str(first)], engine="imd", sweep=0))
    assert list(via_open.children) == ["sweep_0"]

    # with a list, sweep is an index into the volume, which is sorted by time
    volume = closing(open_imd_datatree([second, first], sweep=0))
    assert list(volume.children) == ["sweep_0"]
    assert volume["sweep_fixed_angle"].values.tolist() == [0.5]

    with pytest.raises(ValueError, match="single sweep"):
        open_imd_datatree(first, sweep=1)
    with pytest.raises(ValueError, match="not found in volume"):
        xd.open_datatree([first, second], engine="imd", sweep=2)


@pytest.fixture(params=["open_imd_datatree", "xd.open_datatree"])
def open_imd_list(request):
    """The two ways to open a list of IMD files."""
    import xradar as xd

    if request.param == "open_imd_datatree":
        return open_imd_datatree
    return partial(xd.open_datatree, engine="imd")


@pytest.mark.parametrize(
    "sweep, expected",
    [
        (0, [0]),
        (np.int64(2), [2]),
        ("sweep_1", [1]),
        ("/sweep_1", [1]),
        ([0, 2], [0, 2]),
        # stays in time order
        ((2, "sweep_0"), [0, 2]),
    ],
)
def test_imd_volume_sweep(imd_volume_files, open_imd_list, sweep, expected, closing):
    files = imd_volume_files[:4][::-1]
    full = closing(open_imd_list(files))
    part = closing(open_imd_list(files, sweep=sweep))

    names = [f"sweep_{i}" for i in range(len(expected))]
    assert list(part.children) == names
    assert part["sweep_group_name"].values.tolist() == names
    np.testing.assert_array_equal(
        part["sweep_fixed_angle"], full["sweep_fixed_angle"][expected]
    )
    for name, number in zip(names, expected):
        # also compares sweep_number, the index in the volume
        xr.testing.assert_identical(
            part[name].to_dataset(inherit=False),
            full[f"sweep_{number}"].to_dataset(inherit=False),
        )
    # the root describes the selected sweeps
    start = part["sweep_0"]["time"].values.min().astype("datetime64[s]")
    assert part["time_coverage_start"].item() == f"{start}Z"


@pytest.mark.parametrize(
    "sweep, error, match",
    [
        (2, ValueError, r"\['sweep_2'\] not found in volume"),
        ([0, 9], ValueError, r"\['sweep_9'\] not found in volume"),
        ([], ValueError, "sweep list is empty"),
        (-1, TypeError, "Unsupported sweep -1"),
        (True, TypeError, "Unsupported sweep True"),
    ],
)
def test_imd_volume_sweep_raises(imd_volume_files, open_imd_list, sweep, error, match):
    with pytest.raises(error, match=match):
        open_imd_list(imd_volume_files[:2], sweep=sweep)


@pytest.mark.parametrize("name", ["min_angle", "time_coverage_start"])
def test_imd_volume_sweep_after_filter(imd_volume_files, name, closing):
    """``sweep`` and ``sweep_number`` count the sweeps which the filters keep."""
    files = imd_volume_files[:4]
    full = closing(open_imd_datatree(files))
    # both filters drop the first sweep
    value = {
        "min_angle": full["sweep_fixed_angle"].values[1],
        "time_coverage_start": full["sweep_1"]["time"]
        .values.min()
        .astype("datetime64[s]")
        .item(),
    }[name]
    kept = closing(open_imd_datatree(files, **{name: value}))
    part = closing(open_imd_datatree(files, sweep=1, **{name: value}))
    assert int(part["sweep_0"]["sweep_number"]) == 1
    np.testing.assert_array_equal(
        part["sweep_fixed_angle"], full["sweep_fixed_angle"][[2]]
    )
    xr.testing.assert_identical(
        part["sweep_0"].to_dataset(inherit=False),
        kept["sweep_1"].to_dataset(inherit=False),
    )


@pytest.mark.parametrize("sweep", [0, "sweep_0", [0], ["sweep_0"]])
def test_imd_single_file_sweep(imd_file, sweep, closing):
    expected = closing(open_imd_datatree(imd_file))
    for source in (imd_file, [imd_file]):
        dtree = closing(open_imd_datatree(source, sweep=sweep))
        xr.testing.assert_identical(dtree, expected)


@pytest.mark.parametrize("sweep", [1, "sweep_1", [0, 1]])
def test_imd_single_file_other_sweep_raises(imd_file, sweep):
    # a bare path: the message says how to open a volume
    match = "single sweep.*`sweep` selects the sweeps of the volume"
    with pytest.raises(ValueError, match=match):
        open_imd_datatree(imd_file, sweep=sweep)
    with pytest.raises(ValueError, match=match):
        xr.open_datatree(imd_file, engine="imd", sweep=sweep)
    # a list was given already: no such hint
    for opener in (open_imd_datatree, open_imd_volumes):
        with pytest.raises(ValueError, match="volume has only 1 sweep") as excinfo:
            opener([imd_file], sweep=sweep)
        assert "open_imd_datatree" not in str(excinfo.value)


def test_imd_volumes_short_volume_raises(imd_volume_files):
    with pytest.raises(ValueError, match=r"volume, which has only 2 sweep\(s\)"):
        open_imd_volumes(imd_volume_files[:2], sweep=2)


def test_imd_volume_backend_kwargs(imd_volume_files, open_imd_list, closing):
    dtree = closing(
        open_imd_list(
            imd_volume_files[:2], backend_kwargs={"sweep": 1, "optional_groups": True}
        )
    )
    assert int(dtree["sweep_0"]["sweep_number"]) == 1
    assert "radar_parameters" in dtree.children


def test_open_imd_datatree_empty_list_raises():
    with pytest.raises(ValueError, match="requires at least one file"):
        open_imd_datatree([])


def test_open_imd_datatree_single_element_list(imd_file, closing):
    dtree = closing(open_imd_datatree([imd_file]))
    assert isinstance(dtree, DataTree)
    assert "sweep_0" in dtree.children


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_angle": 99},
        {"max_angle": 0},
        {"time_coverage_start": datetime(2030, 1, 1)},
        {"time_coverage_end": datetime(2000, 1, 1)},
    ],
)
@pytest.mark.parametrize("opener", [open_imd_datatree, open_imd_volumes])
def test_imd_one_file_list_filter_raises(imd_file, opener, kwargs):
    with pytest.raises(ValueError, match="No sweeps remain after filtering"):
        opener([imd_file], **kwargs)


def test_open_imd_datatree_one_file_list_volume_args(imd_file, closing):
    start, end = datetime(2000, 1, 1), datetime(2030, 1, 1)
    dtree = closing(
        open_imd_datatree(
            [imd_file],
            min_angle=0,
            max_angle=99,
            time_coverage_start=start,
            time_coverage_end=end,
            volume_number=7,
        )
    )
    assert list(dtree.children) == ["sweep_0"]
    assert dtree.attrs["volume_number"] == 7
    assert dtree["time_coverage_start"].item() == "2000-01-01T00:00:00Z"
    assert dtree["time_coverage_end"].item() == "2030-01-01T00:00:00Z"
    # each argument counts on its own
    dtree = closing(open_imd_datatree([imd_file], volume_number=7))
    assert dtree.attrs["volume_number"] == 7


def test_open_imd_datatree_one_file_list_unfiltered(imd_file, closing):
    single = closing(open_imd_datatree(imd_file))
    # None means "not set"
    for kwargs in ({}, {"min_angle": None, "volume_number": None}):
        dtree = closing(open_imd_datatree([imd_file], **kwargs))
        xr.testing.assert_identical(dtree, single)
        assert "volume_number" not in dtree.attrs


def test_read_imd_sweep_reindex_angle(imd_file):
    from xradar.io.backends.imd import _read_imd_sweep

    ds = _read_imd_sweep(
        imd_file,
        reindex_coord={
            "angle": {
                "start_angle": 0.0,
                "stop_angle": 360.0,
                "angle_res": 1.0,
                "direction": 1,
            }
        },
    )
    assert ds.sizes["azimuth"] == 360
    az = ds["azimuth"].values
    assert az[0] >= 0.0
    assert az[-1] < 360.0
    assert np.all(np.diff(az) > 0)


def test_conform_imd_sweep_prt_mode_fixed(imd_file, closing):
    """When highPRF == lowPRF, prt_mode should be 'fixed'."""
    import xarray as xr

    raw = closing(xr.open_dataset(imd_file, engine="netcdf4", decode_timedelta=False))
    if "lowPRF" in raw.variables:
        raw["lowPRF"] = raw["highPRF"]
    ds = _conform_imd_sweep(raw, ray_dim="auto", site_as_coords=True)
    assert str(ds["prt_mode"].values) == "fixed"
    raw.close()


def test_conform_imd_sweep_prt_mode_not_set(imd_file, closing):
    """When highPRF is missing or zero, prt_mode should be 'not_set'."""
    import xarray as xr

    raw = closing(xr.open_dataset(imd_file, engine="netcdf4", decode_timedelta=False))
    raw = raw.drop_vars([v for v in ("highPRF", "lowPRF") if v in raw.variables])
    ds = _conform_imd_sweep(raw, ray_dim="auto", site_as_coords=True)
    assert str(ds["prt_mode"].values) == "not_set"
    raw.close()


def test_conform_imd_sweep_directly(imd_file, closing):
    """_conform_imd_sweep should accept a raw IMD Dataset and produce CfRadial2 layout."""
    import xarray as xr

    raw = closing(xr.open_dataset(imd_file, engine="netcdf4", decode_timedelta=False))
    ds = _conform_imd_sweep(raw, ray_dim="auto", site_as_coords=True)
    assert "sweep_mode" in ds.variables
    assert "sweep_number" in ds.variables
    assert "sweep_fixed_angle" in ds.variables
    raw.close()
