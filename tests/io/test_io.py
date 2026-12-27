#!/usr/bin/env python
# Copyright (c) 2022-2025, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""Tests for `io` module."""

import fsspec
import h5py
import numpy as np
import pytest
import xarray as xr

import xradar.io
from tests import skip_import
from xradar.io import (
    open_cfradial1_datatree,
    open_datamet_datatree,
    open_gamic_datatree,
    open_iris_datatree,
    open_nexradlevel2_datatree,
    open_odim_datatree,
    open_rainbow_datatree,
    open_uf_datatree,
)
from xradar.model import (
    non_standard_sweep_dataset_vars,
    required_sweep_metadata_vars,
    sweep_dataset_vars,
)


def test_open_cfradial1_datatree(cfradial1_file, closing):
    dtree = closing(
        open_cfradial1_datatree(cfradial1_file, ray_dim="time", site_as_coords=False)
    )
    attrs = dtree.attrs

    # root_attrs
    assert (
        attrs["Conventions"]
        == "CF/Radial instrument_parameters radar_parameters radar_calibration geometry_correction"
    )
    assert attrs["version"] == "1.2"
    assert attrs["title"] == "TIMREX"
    assert attrs["instrument_name"] == "SPOLRVP8"
    assert attrs["platform_is_mobile"] == "false"

    # root vars
    rvars = dtree.data_vars
    assert rvars["volume_number"] == 36
    assert rvars["platform_type"] == "fixed"
    assert rvars["instrument_type"] == "radar"
    assert rvars["time_coverage_start"] == "2008-06-04T00:15:03Z"
    assert rvars["time_coverage_end"] == "2008-06-04T00:22:17Z"
    # station coords are now coordinates on root, not data_vars
    rcoords = dtree.dataset.coords
    np.testing.assert_almost_equal(rcoords["latitude"].values, np.array(22.526699))
    np.testing.assert_almost_equal(rcoords["longitude"].values, np.array(120.4335022))
    np.testing.assert_almost_equal(rcoords["altitude"].values, np.array(45.0000018))

    # iterate over subgroups and check some values
    moments = ["DBZ", "VR"]
    elevations = [0.5, 1.1, 1.8, 2.6, 3.6, 4.7, 6.5, 9.1, 12.8]
    azimuths = [483, 483, 482, 483, 481, 482, 482, 484, 483]
    ranges = [996, 996, 996, 996, 996, 996, 996, 996, 996]
    for grp in dtree.groups:
        # only iterate sweep groups
        if "sweep" not in grp:
            continue
        ds = dtree[grp].dataset
        i = ds.sweep_number.values
        assert i == int(grp[7:])
        assert dict(ds.sizes) == {"time": azimuths[i], "range": ranges[i]}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == set(moments)
        assert set(ds.data_vars) & (required_sweep_metadata_vars) == set(
            required_sweep_metadata_vars ^ {"azimuth", "elevation"}
        )
        assert set(ds.coords) == {
            "azimuth",
            "elevation",
            "time",
            "range",
        }
        assert np.round(ds.sweep_fixed_angle.values.item(), 1) == elevations[i]
        assert ds.sweep_mode == "azimuth_surveillance"


def test_open_cfradial1_dataset(cfradial1_file):
    # open first sweep group
    with xr.open_dataset(cfradial1_file, group="sweep_0", engine="cfradial1") as ds:
        assert list(ds.dims) == ["azimuth", "range"]
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {"DBZ", "VR"}
        assert ds.sweep_number == 0

    # open last sweep group
    with xr.open_dataset(cfradial1_file, group="sweep_8", engine="cfradial1") as ds:
        assert list(ds.dims) == ["azimuth", "range"]
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {"DBZ", "VR"}
        assert ds.sweep_number == 8


@pytest.mark.parametrize("sweep", ["sweep_0", 0, [0, 1], ["sweep_0", "sweep_1"]])
def test_open_odim_datatree_sweep(odim_file, sweep, closing):
    dtree = closing(open_odim_datatree(odim_file, sweep=sweep))
    if isinstance(sweep, (str, int)):
        lswp = len([sweep])
    else:
        lswp = len(sweep)
    assert len(dtree.match("sweep_*")) == lswp


def test_open_odim_datatree(odim_file, closing):
    dtree = closing(open_odim_datatree(odim_file))
    # root_attrs
    attrs = dtree.attrs
    assert attrs["Conventions"] == "ODIM_H5/V2_2"

    # root vars
    rvars = dtree.data_vars
    assert rvars["volume_number"] == 0
    assert rvars["platform_type"] == "fixed"
    assert rvars["instrument_type"] == "radar"
    assert rvars["time_coverage_start"] == "2018-12-20T06:06:28Z"
    assert rvars["time_coverage_end"] == "2018-12-20T06:10:42Z"
    # station coords are now coordinates on root, not data_vars
    rcoords = dtree.dataset.coords
    np.testing.assert_almost_equal(rcoords["latitude"].values, np.array(-33.7008018))
    np.testing.assert_almost_equal(rcoords["longitude"].values, np.array(151.2089996))
    np.testing.assert_almost_equal(rcoords["altitude"].values, np.array(195.0))

    # iterate over subgroups and check some values
    moments = ["PHIDP", "VRADH", "DBZH", "DBTH", "ZDR", "RHOHV", "WRADH", "KDP"]
    elevations = [
        0.5,
        0.9,
        1.3,
        1.8,
        2.4,
        3.1,
        4.2,
        5.6,
        7.4,
        10.0,
        13.3,
        17.9,
        23.9,
        32.0,
    ]
    azimuths = [360] * 14
    ranges = [
        1200,
        1200,
        1200,
        1200,
        1200,
        1180,
        1100,
        1100,
        590,
        480,
        360,
        280,
        200,
        200,
    ]
    for i, grp in enumerate(dtree.match("sweep_*")):
        ds = dtree[grp].dataset
        assert dict(ds.sizes) == {"azimuth": azimuths[i], "range": ranges[i]}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == set(moments)
        assert set(ds.data_vars) & (required_sweep_metadata_vars) == set(
            required_sweep_metadata_vars ^ {"azimuth", "elevation"}
        )
        assert set(ds.coords) == {
            "azimuth",
            "elevation",
            "time",
            "range",
        }
        assert np.round(ds.elevation.mean().values.item(), 1) == elevations[i]
        assert ds.sweep_number.values == int(grp[6:])


@pytest.mark.parametrize("ray_dim", ["auto", "time"])
@pytest.mark.parametrize("fix_second_angle", [False, True])
def test_open_odim_dataset(odim_file, ray_dim, fix_second_angle):
    # open first sweep group
    with xr.open_dataset(
        odim_file,
        group="sweep_0",
        engine="odim",
        ray_dim=ray_dim,
        fix_second_angle=fix_second_angle,
    ) as ds:
        dim0 = "time" if ray_dim == "time" else "azimuth"
        assert dict(ds.sizes) == {dim0: 360, "range": 1200}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {"WRADH", "VRADH", "PHIDP", "DBZH", "RHOHV", "KDP", "DBTH", "ZDR"}
        assert ds.sweep_number == 0

    # open last sweep group
    with xr.open_dataset(
        odim_file,
        group="sweep_11",
        engine="odim",
        ray_dim=ray_dim,
        fix_second_angle=fix_second_angle,
    ) as ds:
        assert dict(ds.sizes) == {dim0: 360, "range": 280}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {"VRADH", "KDP", "WRADH", "DBTH", "RHOHV", "PHIDP", "ZDR", "DBZH"}
        assert ds.sweep_number == 11


def test_open_odim_dataset_stream(odim_file):
    with open(odim_file, mode="rb") as fhandle:
        with xr.open_dataset(fhandle, group="sweep_0", engine="odim") as ds:
            assert isinstance(ds, xr.Dataset)


def test_open_odim_dataset_fsspec(odim_file):
    with fsspec.open(odim_file, mode="rb") as fhandle:
        with xr.open_dataset(fhandle, group="sweep_0", engine="odim") as ds:
            assert isinstance(ds, xr.Dataset)


def test_open_odim_store(odim_file):
    store = xradar.io.backends.odim.OdimStore.open(odim_file, group="sweep_0")
    assert store.substore[0].root.a1gate == 86
    assert store.substore[0].root.site_coords == (
        151.20899963378906,
        -33.700801849365234,
        195.0,
    )
    assert store.substore[0].root._get_site_coords() == (
        151.20899963378906,
        -33.700801849365234,
        195.0,
    )
    assert store.substore[0].root.sweep_fixed_angle == 0.5
    assert store.substore[0].root._get_time() == np.datetime64(
        "2018-12-20T06:06:28", "s"
    )


@pytest.mark.parametrize("sweep", ["sweep_0", 0, [0, 1], ["sweep_0", "sweep_1"]])
def test_open_gamic_datatree_sweep(gamic_file, sweep, closing):
    dtree = closing(open_gamic_datatree(gamic_file, sweep=sweep))
    if isinstance(sweep, (str, int)):
        lswp = len([sweep])
    else:
        lswp = len(sweep)
    assert len(dtree.match("sweep_*")) == lswp


def test_open_gamic_datatree(gamic_file, closing):
    dtree = closing(open_gamic_datatree(gamic_file))

    # root_attrs
    attrs = dtree.attrs
    assert attrs["Conventions"] == "None"

    # root vars
    rvars = dtree.data_vars
    assert rvars["volume_number"] == 0
    assert rvars["platform_type"] == "fixed"
    assert rvars["instrument_type"] == "radar"
    assert rvars["time_coverage_start"] == "2018-06-01T05:40:47Z"
    assert rvars["time_coverage_end"] == "2018-06-01T05:44:16Z"
    # station coords are now coordinates on root, not data_vars
    rcoords = dtree.dataset.coords
    np.testing.assert_almost_equal(rcoords["latitude"].values, np.array(50.9287272))
    np.testing.assert_almost_equal(rcoords["longitude"].values, np.array(6.4569489))
    np.testing.assert_almost_equal(rcoords["altitude"].values, np.array(310.0))

    # iterate over subgroups and check some values
    moments = [
        "WRADH",
        "WRADV",
        "VRADH",
        "VRADV",
        "PHIDP",
        "DBTH",
        "DBTV",
        "DBZH",
        "DBZV",
        "RHOHV",
        "KDP",
        "ZDR",
    ]
    elevations = [
        28.0,
        18.0,
        14.0,
        11.0,
        8.2,
        6.0,
        4.5,
        3.1,
        1.7,
        0.6,
    ]
    azimuths = [361, 361, 361, 360, 361, 360, 360, 361, 360, 360]
    ranges = [
        360,
        500,
        620,
        800,
        1050,
        1400,
        1000,
        1000,
        1000,
        1000,
    ]
    for i, grp in enumerate(dtree.match("sweep_*")):
        ds = dtree[grp].dataset
        assert dict(ds.sizes) == {"azimuth": azimuths[i], "range": ranges[i]}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == set(moments)
        assert set(ds.data_vars) & (required_sweep_metadata_vars) == set(
            required_sweep_metadata_vars ^ {"azimuth", "elevation"}
        )
        assert set(ds.coords) == {
            "azimuth",
            "elevation",
            "time",
            "range",
        }
        assert np.round(ds.elevation.mean().values.item(), 1) == elevations[i]
        assert ds.sweep_number == i


@pytest.mark.parametrize("ray_dim", ["auto", "time"])
@pytest.mark.parametrize("fix_second_angle", [False, True])
def test_open_gamic_dataset(gamic_file, ray_dim, fix_second_angle):
    # open first sweep group
    with xr.open_dataset(
        gamic_file,
        group="sweep_0",
        engine="gamic",
        ray_dim=ray_dim,
        fix_second_angle=fix_second_angle,
    ) as ds:
        dim0 = "time" if ray_dim == "time" else "azimuth"
        assert dict(ds.sizes) == {dim0: 361, "range": 360}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {
            "WRADH",
            "WRADV",
            "VRADH",
            "VRADV",
            "PHIDP",
            "DBTH",
            "DBTV",
            "DBZH",
            "DBZV",
            "RHOHV",
            "KDP",
            "ZDR",
        }
        assert ds.sweep_number == 0

    # open last sweep group
    with xr.open_dataset(
        gamic_file,
        group="sweep_9",
        engine="gamic",
        ray_dim=ray_dim,
        fix_second_angle=fix_second_angle,
    ) as ds:
        assert dict(ds.sizes) == {dim0: 360, "range": 1000}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {
            "WRADH",
            "WRADV",
            "VRADH",
            "VRADV",
            "PHIDP",
            "DBTH",
            "DBTV",
            "DBZH",
            "DBZV",
            "RHOHV",
            "KDP",
            "ZDR",
        }
        assert ds.sweep_number == 9


def test_open_gamic_dataset_stream(gamic_file):
    with open(gamic_file, mode="rb") as fhandle:
        with xr.open_dataset(fhandle, group="sweep_9", engine="gamic") as ds:
            assert isinstance(ds, xr.Dataset)
            print(ds)


def test_open_gamic_dataset_fsspec(gamic_file):
    with fsspec.open(gamic_file, mode="rb") as fhandle:
        with xr.open_dataset(fhandle, group="sweep_9", engine="gamic") as ds:
            assert isinstance(ds, xr.Dataset)
            print(ds)


def test_open_gamic_store(gamic_file):
    store = xradar.io.backends.gamic.GamicStore.open(gamic_file, group="sweep_0")
    assert store.root.site_coords == (6.4569489, 50.9287272, 310.0)
    assert store.root._get_site_coords() == (6.4569489, 50.9287272, 310.0)
    assert store.root.sweep_fixed_angle == 28.0
    assert store.root._get_time() == np.datetime64("2018-06-01T05:40:47.041000", "us")


def test_open_gamic_dataset_reindex(gamic_file):
    # open first sweep group
    reindex_angle = dict(start_angle=0, stop_angle=360, angle_res=1.0, direction=1)
    with xr.open_dataset(
        gamic_file,
        group="sweep_0",
        engine="gamic",
        reindex_coord={"angle": reindex_angle},
    ) as ds:
        assert dict(ds.sizes) == {"azimuth": 360, "range": 360}


def test_open_furuno_scn_dataset(furuno_scn_file):
    # open sweep group
    with xr.open_dataset(furuno_scn_file, ray_dim="time", engine="furuno") as ds:
        assert dict(ds.sizes) == {"time": 1376, "range": 602}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {"KDP", "VRADH", "ZDR", "DBZH", "WRADH", "RHOHV", "PHIDP"}
        for key, value in ds.data_vars.items():
            if key in [
                "RATE",
                "KDP",
                "VRADH",
                "ZDR",
                "DBZH",
                "WRADH",
                "RHOHV",
                "PHIDP",
            ]:
                assert value.encoding["_FillValue"] == 0.0
            elif key in ["azimuth", "elevation"]:
                assert value.encoding["_FillValue"] == np.ma.minimum_fill_value(
                    value.encoding["dtype"]
                )
            else:
                assert value.encoding.get("_FillValue", None) is None
        assert ds.sweep_number == 0

    # open sweep group, auto
    with xr.open_dataset(
        furuno_scn_file,
        engine="furuno",
    ) as ds:
        assert dict(ds.sizes) == {"azimuth": 1376, "range": 602}
        assert ds.sweep_number == 0


def test_open_furuno_scnx_dataset(furuno_scnx_file):
    # open sweep group
    with xr.open_dataset(furuno_scnx_file, ray_dim="time", engine="furuno") as ds:
        assert dict(ds.sizes) == {"time": 722, "range": 936}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {"KDP", "VRADH", "ZDR", "DBZH", "WRADH", "RHOHV", "PHIDP"}

        for key, value in ds.data_vars.items():
            if key in [
                "RATE",
                "KDP",
                "VRADH",
                "ZDR",
                "DBZH",
                "WRADH",
                "RHOHV",
                "PHIDP",
            ]:
                assert value.encoding["_FillValue"] == 0.0
            elif key in ["azimuth", "elevation"]:
                assert value.encoding["_FillValue"] == np.ma.minimum_fill_value(
                    value.encoding["dtype"]
                )
            else:
                assert value.encoding.get("_FillValue", None) is None
        assert ds.sweep_number == 0

    # open sweep group, auto
    with xr.open_dataset(
        furuno_scnx_file,
        engine="furuno",
    ) as ds:
        assert dict(ds.sizes) == {"azimuth": 722, "range": 936}
        assert ds.sweep_number == 0


def test_open_rainbow_datatree(rainbow_file):
    dtree = open_rainbow_datatree(rainbow_file)

    # root_attrs
    attrs = dtree.attrs
    assert attrs["Conventions"] == "None"

    # root vars
    rvars = dtree.data_vars
    assert rvars["volume_number"] == 0
    assert rvars["platform_type"] == "fixed"
    assert rvars["instrument_type"] == "radar"
    assert rvars["time_coverage_start"] == "2013-05-10T00:00:06Z"
    assert rvars["time_coverage_end"] == "2013-05-10T00:03:14Z"
    # station coords are now coordinates on root, not data_vars
    rcoords = dtree.dataset.coords
    np.testing.assert_almost_equal(rcoords["latitude"].values, np.array(50.856633))
    np.testing.assert_almost_equal(rcoords["longitude"].values, np.array(6.379967))
    np.testing.assert_almost_equal(rcoords["altitude"].values, np.array(116.7))

    # iterate over subgroups and check some values
    moments = [
        "DBZH",
    ]
    elevations = [
        0.6,
        1.4,
        2.4,
        3.5,
        4.8,
        6.3,
        8.0,
        9.9,
        12.2,
        14.8,
        17.9,
        21.3,
        25.4,
        30.0,
    ]
    azimuths = [361] * 14
    ranges = [400] * 14
    for i, grp in enumerate(dtree.match("sweep_*")):
        ds = dtree[grp].dataset
        assert dict(ds.sizes) == {"azimuth": azimuths[i], "range": ranges[i]}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == set(moments)
        assert set(ds.data_vars) & (required_sweep_metadata_vars) == set(
            required_sweep_metadata_vars ^ {"azimuth", "elevation"}
        )
        assert set(ds.coords) == {
            "azimuth",
            "elevation",
            "time",
            "range",
        }
        assert np.round(ds.elevation.mean().values.item(), 1) == elevations[i]
        assert ds.sweep_number == i


def test_open_rainbow_dataset(rainbow_file):
    # open first sweep group
    with xr.open_dataset(rainbow_file, group="sweep_0", engine="rainbow") as ds:
        assert dict(ds.sizes) == {"azimuth": 361, "range": 400}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {
            "DBZH",
        }
        assert ds.sweep_number == 0

    # open last sweep group
    with xr.open_dataset(rainbow_file, group="sweep_13", engine="rainbow") as ds:
        assert dict(ds.sizes) == {"azimuth": 361, "range": 400}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {
            "DBZH",
        }
        assert ds.sweep_number == 13

    # open last sweep group, auto
    with xr.open_dataset(
        rainbow_file,
        group="sweep_13",
        engine="rainbow",
        backend_kwargs=dict(ray_dim="time"),
    ) as ds:
        assert dict(ds.sizes) == {"time": 361, "range": 400}
        assert ds.sweep_number == 13


def test_open_iris_datatree(iris0_file):
    dtree = open_iris_datatree(iris0_file)

    # root_attrs
    attrs = dtree.attrs
    assert attrs["Conventions"] == "None"

    # root vars
    rvars = dtree.data_vars
    assert rvars["volume_number"] == 0
    assert rvars["platform_type"] == "fixed"
    assert rvars["instrument_type"] == "radar"
    assert rvars["time_coverage_start"] == "2013-11-25T10:55:04Z"
    assert rvars["time_coverage_end"] == "2013-11-25T10:59:24Z"
    # station coords are now coordinates on root, not data_vars
    rcoords = dtree.dataset.coords
    np.testing.assert_almost_equal(rcoords["latitude"].values, np.array(9.331))
    np.testing.assert_almost_equal(rcoords["longitude"].values, np.array(-75.2829999))
    np.testing.assert_almost_equal(rcoords["altitude"].values, np.array(143.0))

    # iterate over subgroups and check some values
    moments = [
        "ZDR",
        "RHOHV",
        "DBZH",
        "PHIDP",
        "KDP",
        "VRADH",
    ]
    elevations = [
        0.5,
        1.0,
        2.0,
        3.0,
        5.0,
        7.0,
        10.0,
        15.0,
        20.0,
        30.0,
    ]
    azimuths = [360] * 10
    ranges = [664] * 10
    i = 0
    for grp in dtree.match("sweep_*"):
        ds = dtree[grp].dataset
        assert dict(ds.sizes) == {"azimuth": azimuths[i], "range": ranges[i]}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == set(moments)
        assert set(ds.data_vars) & (required_sweep_metadata_vars) == set(
            required_sweep_metadata_vars ^ {"azimuth", "elevation"}
        )
        assert set(ds.coords) == {
            "azimuth",
            "elevation",
            "time",
            "range",
        }
        assert np.round(ds.elevation.mean().values.item(), 1) == elevations[i]
        assert ds.sweep_number == i
        i += 1


def test_open_iris0_dataset(iris0_file):
    # open first sweep group
    with xr.open_dataset(iris0_file, group="sweep_0", engine="iris") as ds:
        assert dict(ds.sizes) == {"azimuth": 360, "range": 664}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {
            "DBZH",
            "VRADH",
            "KDP",
            "RHOHV",
            "PHIDP",
            "ZDR",
        }
        assert ds.sweep_number == 0

    # open last sweep group
    with xr.open_dataset(iris0_file, group="sweep_9", engine="iris") as ds:
        assert dict(ds.sizes) == {"azimuth": 360, "range": 664}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {
            "DBZH",
            "VRADH",
            "KDP",
            "RHOHV",
            "PHIDP",
            "ZDR",
        }
        assert ds.sweep_number == 9

    # open last sweep group, auto
    with xr.open_dataset(
        iris0_file,
        group="sweep_9",
        engine="iris",
        backend_kwargs=dict(ray_dim="time"),
    ) as ds:
        assert dict(ds.sizes) == {"time": 360, "range": 664}
        assert ds.sweep_number == 9


def test_open_iris1_dataset(iris1_file):
    # open first and only sweep group
    with xr.open_dataset(iris1_file, group="sweep_0", engine="iris") as ds:
        assert dict(ds.sizes) == {"azimuth": 359, "range": 833}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {
            "DBZH",
            "KDP",
            "DBTH",
            "PHIDP",
            "ZDR",
            "RHOHV",
            "VRADH",
            "WRADH",
        }
        assert ds.sweep_number == 0

    # open first and only sweep group
    with xr.open_dataset(
        iris1_file,
        group="sweep_0",
        engine="iris",
        backend_kwargs=dict(ray_dim="time"),
    ) as ds:
        assert dict(ds.sizes) == {"time": 359, "range": 833}
        assert ds.sweep_number == 0


@pytest.mark.parametrize(
    "compression, compression_opts", [("gzip", 0), ("gzip", 6), ("gzip", 9)]
)
def test_odim_roundtrip(odim_file2, temp_file, compression, compression_opts, closing):
    dtree = closing(open_odim_datatree(odim_file2))
    xradar.io.to_odim(
        dtree,
        temp_file,
        source="WMO:01104,NOD:norst",
        compression=compression,
        compression_opts=compression_opts,
    )
    dtree2 = closing(open_odim_datatree(temp_file, reindex_angle=False))
    for d0, d1 in zip(dtree.groups, dtree2.groups):
        xr.testing.assert_equal(dtree[d0].dataset, dtree2[d1].dataset)


def _odim_nodata_undetect(filename):
    """Return (nodata, undetect) of the first sweep, by quantity."""
    with h5py.File(filename) as h5:
        data = [g["what"].attrs for g in h5["dataset1"].values() if "data" in g]
        return {w["quantity"]: (w["nodata"], w["undetect"]) for w in data}


def test_write_odim_keeps_undetect(odim_file, odim_file3, temp_file, closing):
    # odim_file: undetect == nodata, and CLASS with gain 1 and offset 0 (#693)
    for filename, mask_and_scale in [
        (odim_file, True),
        (odim_file3, True),
        (odim_file3, False),
    ]:
        dtree = closing(
            open_odim_datatree(filename, sweep=[0], mask_and_scale=mask_and_scale)
        )
        xradar.io.to_odim(dtree, temp_file, source="NOD:xxxxx")
        assert _odim_nodata_undetect(temp_file) == _odim_nodata_undetect(filename)


def test_write_odim_changed_moment_drops_undetect(odim_file3, temp_file, closing):
    # the raw undetect of the source has no meaning in another packing (#693)
    dtree = closing(open_odim_datatree(odim_file3, sweep=[0]))
    ds = dtree["sweep_0"].to_dataset()
    packing = {"dtype": np.dtype("int16"), "scale_factor": 0.01, "_FillValue": -9999}
    ds["DBZH"] = ds["DBZH"] + 1
    ds["DBZH"].encoding = packing
    ds["VRADH"].encoding = packing
    dtree["sweep_0"] = xr.DataTree(ds)
    xradar.io.to_odim(dtree, temp_file, source="NOD:xxxxx")
    what = _odim_nodata_undetect(temp_file)
    assert what[b"DBZH"] == what[b"VRADH"] == (-9999, -9999)


@pytest.mark.parametrize(
    "file_fixture, open_datatree, moments",
    [
        ("nexradlevel2_file", open_nexradlevel2_datatree, ["ZDR", "RHOHV"]),
        ("cfradial1_file", open_cfradial1_datatree, ["VR"]),
    ],
)
def test_write_odim_undetect_is_no_measured_code(
    file_fixture, open_datatree, moments, request, temp_file, closing
):
    # sources without ``_Undetect``, their moments use the dtype maximum (#727)
    filename = request.getfixturevalue(file_fixture)
    dtree = closing(open_datatree(filename, sweep=[0]))
    xradar.io.to_odim(dtree, temp_file, source="NOD:xxxxx")
    sweep = dtree["sweep_0"].to_dataset().sortby("azimuth")
    with h5py.File(temp_file) as h5:
        data = [g for g in h5["dataset1"].values() if "data" in g]
        data = {g["what"].attrs["quantity"].decode(): g for g in data}
        for name in moments:
            codes = data[name]["data"][()]
            assert codes.max() == np.iinfo(codes.dtype).max
            undetect = codes == data[name]["what"].attrs["undetect"]
            np.testing.assert_array_equal(undetect, np.isnan(sweep[name]))


def test_write_odim_gamic_undetect(gamic_file, temp_file, closing):
    # raw 0 is nodata and undetect, 255 and 65535 are measured values
    dtree = closing(open_gamic_datatree(gamic_file, sweep=[9]))
    xradar.io.to_odim(dtree, temp_file, source="NOD:xxxxx")
    assert set(_odim_nodata_undetect(temp_file).values()) == {(0, 0)}


@pytest.mark.parametrize(
    "file_fixture, open_datatree",
    [
        ("odim_file3", open_odim_datatree),
        ("gamic_file", open_gamic_datatree),
        ("nexradlevel2_file", open_nexradlevel2_datatree),
    ],
)
def test_write_odim_raw_tree(file_fixture, open_datatree, request, temp_file, closing):
    # with mask_and_scale=False the scaling is in the attributes (#696)
    filename = request.getfixturevalue(file_fixture)
    raw = closing(open_datatree(filename, sweep=[0], mask_and_scale=False))
    xradar.io.to_odim(raw, temp_file, source="NOD:xxxxx")
    expected = closing(open_datatree(filename, sweep=[0]))["sweep_0"]
    actual = closing(open_odim_datatree(temp_file, reindex_angle=False))["sweep_0"]
    for name, var in expected.data_vars.items():
        if "range" in var.dims:
            # float32 scaling of GAMIC against the float64 of ODIM
            np.testing.assert_allclose(
                actual[name].sortby("azimuth"), var.sortby("azimuth"), atol=1e-5
            )


def test_write_odim_raw_tree_angles(furuno_scn_file, tmp_path, closing):
    # Furuno stores the angles packed, how has degrees (#726)
    how = {}
    for mask_and_scale in [True, False]:
        dtree = closing(
            xr.open_datatree(
                furuno_scn_file, engine="furuno", mask_and_scale=mask_and_scale
            )
        )
        path = tmp_path / f"{mask_and_scale}.h5"
        xradar.io.to_odim(dtree, path, source="NOD:xxxxx", optional_how=True)
        with h5py.File(path) as h5:
            how[mask_and_scale] = dict(h5["dataset1/how"].attrs)
    assert how[True].keys() == how[False].keys()
    for name, expected in how[True].items():
        np.testing.assert_array_equal(how[False][name], expected, err_msg=name)


@pytest.mark.parametrize("dim0", ["azimuth", "elevation"])
def test_write_odim_packed_angles(tmp_path, dim0):
    # raw counts of 0.01 degrees in both angles (#726)
    kwargs = dict(elevation=1.0)
    if dim0 == "elevation":
        kwargs = dict(azimuth=1.0, sweep="RHI")
    ds = xradar.model.create_sweep_dataset(shape=(90, 10), **kwargs)
    ds = ds.swap_dims(time=dim0).sortby(dim0)
    ds = ds.assign(DBZH=ds[dim0] * ds.range, sweep_number=0, sweep_fixed_angle=1.0)
    angles = {name: ds[name].values for name in ["azimuth", "elevation"]}
    packed = {
        name: (dim0, np.rint(val * 100).astype("uint16"), {"scale_factor": 0.01})
        for name, val in angles.items()
    }
    root = ds[["longitude", "latitude", "altitude"]].assign(
        time_coverage_start="2022-08-27T10:00:00Z"
    )
    dtree = xr.DataTree.from_dict({"/": root, "sweep_0": ds.assign_coords(packed)})
    path = tmp_path / "packed.h5"
    # the ray angles of an RHI are always written
    optional_how = dim0 == "azimuth"
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx", optional_how=optional_how)
    with h5py.File(path) as h5:
        how = dict(h5["dataset1/how"].attrs)
    for key, name in [("azA", "azimuth"), ("elA", "elevation")]:
        mid = (how[f"start{key}"] + how[f"stop{key}"]) / 2
        np.testing.assert_allclose(mid, angles[name], rtol=0, atol=0.006)


def test_write_odim_raw_tree_stored_values(odim_file3, temp_file, closing):
    # same integers and scaling as in the source file, not only same values (#696)
    raw = closing(open_odim_datatree(odim_file3, sweep=[0], mask_and_scale=False))
    xradar.io.to_odim(raw, temp_file, source="NOD:xxxxx")
    with h5py.File(odim_file3) as src, h5py.File(temp_file) as out:
        for name in ["data1", "data2", "data3"]:
            expected = src[f"dataset1/{name}"]
            actual = out[f"dataset1/{name}"]
            assert actual["data"].dtype == expected["data"].dtype
            np.testing.assert_array_equal(actual["data"], expected["data"])
            for key in ["quantity", "gain", "offset", "nodata", "undetect"]:
                assert actual["what"].attrs[key] == expected["what"].attrs[key]


def test_write_odim_manual_decode_cf(odim_file3, temp_file, closing):
    # decode_cf moves the CF attributes to the encoding (#696)
    raw = closing(open_odim_datatree(odim_file3, sweep=[0], mask_and_scale=False))
    raw["sweep_0"] = xr.DataTree(xr.decode_cf(raw["sweep_0"].to_dataset()))
    xradar.io.to_odim(raw, temp_file, source="NOD:xxxxx")
    expected = closing(open_odim_datatree(odim_file3, sweep=[0]))["sweep_0"]
    actual = closing(open_odim_datatree(temp_file, reindex_angle=False))["sweep_0"]
    for name in ["DBZH", "DBTH", "VRADH"]:
        np.testing.assert_allclose(
            actual[name].sortby("azimuth"), expected[name].sortby("azimuth")
        )


def test_write_odim_decoded_ignores_attrs(odim_file3, temp_file, closing):
    # the encoding of a decoded moment wins over scaling attributes (#696)
    dtree = closing(open_odim_datatree(odim_file3, sweep=[0]))
    dtree["sweep_0"]["DBZH"].attrs.update(scale_factor=2.0, add_offset=1.0)
    xradar.io.to_odim(dtree, temp_file, source="NOD:xxxxx")
    with h5py.File(temp_file) as h5:
        what = h5["dataset1/data1/what"].attrs
        assert (what["gain"], what["offset"]) == (0.5, -40.0)


def test_write_odim_integer_moment(file_store, temp_file, closing):
    # int64 ``gate_id`` without ``_Undetect``, its default must fit the dtype
    filename = file_store.fetch("gucxprecipradarcmacppiS2.c1.20220314.021559.nc")
    dtree = closing(xradar.io.open_cfradial1_datatree(filename, sweep=[0]))
    u64 = dtree["sweep_0"]["gate_id"].astype("uint64").drop_encoding()
    dtree["sweep_0"]["gate_id_u64"] = u64
    xradar.io.to_odim(dtree, temp_file, source="NOD:xxxxx")
    dtree2 = closing(open_odim_datatree(temp_file, reindex_angle=False))
    np.testing.assert_array_equal(
        dtree2["sweep_0"]["gate_id"].sortby("azimuth"),
        dtree["sweep_0"]["gate_id"].sortby("azimuth"),
    )
    with h5py.File(temp_file) as h5:
        data = [g["what"].attrs for g in h5["dataset1"].values() if "data" in g]
        what = {w["quantity"]: (w["nodata"], w["undetect"]) for w in data}
    for name, bits in [(b"gate_id", 63), (b"gate_id_u64", 64)]:
        largest = np.nextafter(2.0**bits, 0)
        assert what[name] == (largest, largest)


def test_write_odim_string_dtype(odim_file, temp_file, closing):
    dtree = closing(open_odim_datatree(odim_file, sweep=[0]))
    dtree["sweep_0"]["DBZH"].encoding.update(dtype="uint8", _Undetect=0)
    xradar.io.to_odim(dtree, temp_file, source="NOD:xxxxx")
    dtree2 = closing(open_odim_datatree(temp_file, reindex_angle=False))
    assert dtree2["sweep_0"]["DBZH"].attrs["_Undetect"] == 0


def test_odim_optional_how(odim_file2, make_temp_file, closing):
    temp_file = make_temp_file()
    dtree = closing(open_odim_datatree(odim_file2))
    xradar.io.to_odim(
        dtree,
        temp_file,
        source="WMO:01104,NOD:norst",
        optional_how=True,
    )
    ds = h5py.File(temp_file)

    for i in range(1, 6):
        ds_how = ds[f"dataset{i}"]["how"].attrs
        assert "scan_index" in ds_how
        assert "scan_count" in ds_how
        assert "startazA" in ds_how
        assert "stopazA" in ds_how
        assert "startazT" in ds_how
        assert "startazT" in ds_how
        assert "startelA" in ds_how
        assert "stopelA" in ds_how

    temp_file = make_temp_file()
    xradar.io.to_odim(
        dtree,
        temp_file,
        source="WMO:01104,NOD:norst",
        optional_how=False,
    )
    ds = h5py.File(temp_file)

    for i in range(1, 6):
        ds_how = ds[f"dataset{i}"]["how"].attrs
        assert "scan_index" not in ds_how
        assert "scan_count" not in ds_how
        assert "startazA" not in ds_how
        assert "stopazA" not in ds_how
        assert "startazT" not in ds_how
        assert "startazT" not in ds_how
        assert "startelA" not in ds_how
        assert "stopelA" not in ds_how


def test_write_odim_what_date_time(odim_file2, temp_file, closing):
    # nominal date and time are one instant, the start of the volume (#672)
    dtree = closing(open_odim_datatree(odim_file2))
    # a volume crossing midnight, so that date is pinned as well as time
    dtree["time_coverage_start"] = "2017-04-21T23:58:00Z"
    dtree["time_coverage_end"] = "2017-04-22T00:02:00Z"

    xradar.io.to_odim(dtree, temp_file)

    with h5py.File(temp_file) as f:
        assert f["what"].attrs["date"].decode() == "20170421"
        assert f["what"].attrs["time"].decode() == "235800"


def test_write_odim_source_from_attrs(odim_file, odim_file2, make_temp_file, closing):
    # identifiers stored by the ODIM reader are written back (#98)
    dtree = closing(open_odim_datatree(odim_file2))
    temp_file = make_temp_file()
    xradar.io.to_odim(dtree, temp_file)
    with h5py.File(temp_file) as f:
        assert f["what"].attrs["source"].decode() == "WMO:01104,NOD:norst"
    dtree2 = closing(open_odim_datatree(temp_file))
    assert dtree2.attrs["wmo__id"] == "01104"
    assert dtree2.attrs["node"] == "norst"

    # an explicit source wins
    temp_file = make_temp_file()
    xradar.io.to_odim(dtree, temp_file, source="NOD:xxxxx")
    with h5py.File(temp_file) as f:
        assert f["what"].attrs["source"].decode() == "NOD:xxxxx"

    # only PLC is stored, no mandatory identifier
    dtree = closing(open_odim_datatree(odim_file))
    with pytest.raises(ValueError, match="got 'PLC:T/Hills'"):
        xradar.io.to_odim(dtree, make_temp_file())


def test_write_odim_source_all_identifiers(odim_file4, make_temp_file, closing):
    dtree = closing(open_odim_datatree(odim_file4))
    temp_file = make_temp_file()
    xradar.io.to_odim(dtree, temp_file)
    with h5py.File(temp_file) as f:
        assert f["what"].attrs["source"].decode() == (
            "WMO:02954,PLC:Anjalankoski,NOD:fianj,WIGOS:0-246-0-101234"
        )


@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        ({"node": "norst", "wmo__id": "01104"}, "WMO:01104,NOD:norst"),
        ({"node": "", "site_name": "Somewhere"}, "PLC:Somewhere"),
        ({"instrument_name": "radar"}, None),
    ],
)
def test_get_odim_source(attrs, expected):
    from xradar.io.export.odim import _get_odim_source

    assert _get_odim_source(attrs) == expected


def test_odim_total_power_names(odim_file, tmp_path):
    # ODIM TH/TV are logged (dBZ, ODIM_H5 2.4 Table 16), which is DBTH/DBTV in
    # FM301 (Table 301-9), where TH/TV are linear (#109)
    import shutil

    with xr.open_dataset(odim_file, group="sweep_0", engine="odim") as ds:
        assert "TH" not in ds
        assert ds.DBTH.attrs["units"] == "dBZ"
        assert (
            ds.DBTH.attrs["standard_name"] == "radar_equivalent_reflectivity_factor_h"
        )
        with h5py.File(odim_file) as f:
            quantities = {
                f[f"dataset1/{k}/what"].attrs["quantity"].decode(): k
                for k in f["dataset1"]
                if k.startswith("data")
            }
            gain = f[f"dataset1/{quantities['TH']}/what"].attrs["gain"]
        # same values as in the file (dBZ, not converted)
        assert ds.DBTH.encoding["scale_factor"] == gain

    path = tmp_path / "odim_tv.h5"
    shutil.copy(odim_file, path)
    with h5py.File(path, "a") as f:
        f[f"dataset1/{quantities['TH']}/what"].attrs["quantity"] = np.bytes_("TV")
    with xr.open_dataset(path, group="sweep_0", engine="odim") as ds:
        assert "DBTV" in ds and "DBTH" not in ds
        assert ds.DBTV.attrs["units"] == "dBZ"


def test_odim_total_power_roundtrip(odim_file, tmp_path):
    # DBTH is written as ODIM TH again
    dtree = open_odim_datatree(odim_file, sweep=[0])
    path = tmp_path / "odim_th.h5"
    xradar.io.to_odim(dtree, path, source="RAD:AU71")
    with h5py.File(path) as f:
        quantities = [
            f[f"dataset1/{k}/what"].attrs["quantity"].decode()
            for k in f["dataset1"]
            if k.startswith("data")
        ]
    assert "TH" in quantities and "DBTH" not in quantities
    dtree2 = open_odim_datatree(path)
    xr.testing.assert_equal(
        dtree2["sweep_0"].dataset.DBTH, dtree["sweep_0"].dataset.DBTH
    )


def test_write_odim_time_microseconds(uf_file_2, tmp_path, closing):
    # UF gives time in datetime64[us], to_odim assumed nanoseconds (#658)
    dtree = closing(xr.open_datatree(uf_file_2, engine="uf"))
    time = dtree["sweep_0"].dataset.time
    assert time.dtype == "datetime64[us]"
    path = tmp_path / "uf.h5"
    # optional_how also writes the ray times (startazT, stopazT)
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx", optional_how=True)
    dtree2 = closing(xr.open_datatree(path, engine="odim"))
    time2 = dtree2["sweep_0"].dataset.time
    diff = (time2.values - time.values) / np.timedelta64(1, "s")
    np.testing.assert_allclose(diff, 0, atol=1e-3)


def test_write_odim_undecoded_time(odim_file, tmp_path, closing):
    # numbers must not be read as nanoseconds since 1970
    dtree = closing(xr.open_datatree(odim_file, engine="odim", decode_times=False))
    path = tmp_path / "odim.h5"
    with pytest.raises(TypeError, match="sweep_0: to_odim needs decoded times"):
        xradar.io.to_odim(dtree, path, source="NOD:xxxxx")
    assert not path.exists()


def test_write_odim_nat_times(odim_file, tmp_path, closing):
    # rays without time, e.g. filled in by a reindex (#671)
    dtree = closing(open_odim_datatree(odim_file, sweep=[0]))
    ds = dtree["sweep_0"].to_dataset().isel(azimuth=slice(0, 350))
    ds = xradar.util.reindex_angle(
        ds, start_angle=0, stop_angle=360, angle_res=1.0, direction=1
    )
    nat = np.isnat(ds.time.values)
    assert nat.sum() == 10
    dtree["sweep_0"] = xr.DataTree(ds)
    path = tmp_path / "nat.h5"
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx", optional_how=True)
    with h5py.File(path) as h5:
        how = h5["dataset1/how"].attrs
        np.testing.assert_array_equal(np.isnan(how["startazT"]), nat)
        np.testing.assert_array_equal(np.isnan(how["stopazT"]), nat)
        assert (how["stopazT"] > how["startazT"])[~nat].all()
    dtree2 = closing(open_odim_datatree(path, reindex_angle=False))
    time2 = dtree2["sweep_0"].time.values
    np.testing.assert_array_equal(np.isnat(time2), nat)
    diff = (time2[~nat] - ds.time.values[~nat]) / np.timedelta64(1, "s")
    np.testing.assert_allclose(diff, 0, atol=1e-3)
    # the root time coverage skips NaT, so the file can be written again
    start = str(ds.time.values[~nat].min())[:19]
    assert dtree2["time_coverage_start"] == f"{start}Z"
    end = str(ds.time.values[~nat].max())[:19]
    assert dtree2["time_coverage_end"] == f"{end}Z"
    path2 = tmp_path / "again.h5"
    xradar.io.to_odim(dtree2, path2, source="NOD:xxxxx")
    with h5py.File(path2) as h5:
        what = h5["what"].attrs
        date_time = what["date"].decode() + what["time"].decode()
    assert date_time == start.replace("-", "").replace("T", "").replace(":", "")


@pytest.mark.parametrize(
    "missing",
    [[(100, 160), (290, 310)], [(180, 360)]],  # positions in scan order
    ids=["middle", "end"],
)
def test_write_odim_nat_repeated_times(odim_file, tmp_path, closing, missing):
    # with NaT rays the 1 s times are written as they are (#671)
    dtree = closing(open_odim_datatree(odim_file, sweep=[0]))
    ds = dtree["sweep_0"].to_dataset().sortby("azimuth")
    pos = (np.arange(360) - int(ds.time.values.argmin())) % 360
    time = ds.time.dt.floor("s").values.copy()
    for start, stop in missing:
        time[(pos >= start) & (pos < stop)] = np.datetime64("NaT", "ns")
    dtree["sweep_0"] = xr.DataTree(ds.assign_coords(time=("azimuth", time)))
    path = tmp_path / "gaps.h5"
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx", optional_how=True)
    nat = np.isnat(time)
    with h5py.File(path) as h5:
        how = h5["dataset1/how"].attrs
        start, stop = how["startazT"], how["stopazT"]
    np.testing.assert_array_equal(np.isnan(start), nat)
    np.testing.assert_array_equal(np.isnan(stop), nat)
    # tied rays may get an empty interval, never a negative one
    assert (stop >= start)[~nat].all()
    true = (time - np.datetime64(0, "ns")) / np.timedelta64(1, "s")
    mid = (start + stop) / 2
    np.testing.assert_allclose(mid[~nat], true[~nat], rtol=0, atol=1e-3)


def test_write_odim_repeated_times_spread(odim_file, tmp_path, closing):
    # without NaT, 1 s times are spread over the rays in scan order
    dtree = closing(open_odim_datatree(odim_file, sweep=[0]))
    ds = dtree["sweep_0"].to_dataset().sortby("azimuth")
    first = int(ds.time.values.argmin())
    time = ds.time.dt.floor("s").values.copy()
    dtree["sweep_0"] = xr.DataTree(ds.assign_coords(time=("azimuth", time)))
    path = tmp_path / "spread.h5"
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx", optional_how=True)
    with h5py.File(path) as h5:
        how = h5["dataset1/how"].attrs
        mid = (how["startazT"] + how["stopazT"]) / 2
    assert (np.diff(np.roll(mid, -first)) > 0).all()


@pytest.mark.parametrize("direction", [1, -1], ids=["up", "down"])
@pytest.mark.parametrize(
    "dim0, a1gate",
    # 1 and 358: first rays across north
    [("azimuth", 1), ("azimuth", 200), ("azimuth", 358), ("elevation", 0)],
)
def test_write_odim_repeated_first_time(tmp_path, dim0, a1gate, direction):
    # the first four rays share the first time (#710)
    if dim0 == "azimuth":
        kwargs = dict(elevation=1.0, direction=direction, a1gate=a1gate)
    else:
        kwargs = dict(azimuth=1.0, sweep="RHI")
    ds = xradar.model.create_sweep_dataset(shape=(360, 10), **kwargs)
    if dim0 == "elevation":
        ds["elevation"] = ("time", ds.elevation.values[::direction])
    ds = ds.swap_dims(time=dim0).sortby(dim0)
    ds = ds.assign(DBZH=ds[dim0] * ds.range, sweep_number=0, sweep_fixed_angle=1.0)
    first = ds.time.values.argmin()
    true = (ds.time.values - np.datetime64(0, "ns")) / np.timedelta64(1, "s")
    root = ds[["longitude", "latitude", "altitude"]].assign(
        time_coverage_start="2022-08-27T10:00:00Z"
    )
    sweep = ds.assign_coords(time=ds.time.dt.floor("s"))
    dtree = xr.DataTree.from_dict({"/": root, "sweep_0": sweep})
    path = tmp_path / "first.h5"
    # the ray times of an RHI are always written
    optional_how = dim0 == "azimuth"
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx", optional_how=optional_how)
    with h5py.File(path) as h5:
        assert h5["dataset1/where"].attrs["a1gate"] == first
        how = h5["dataset1/how"].attrs
        mid = (how["startazT"] + how["stopazT"]) / 2
    np.testing.assert_allclose(mid, true, rtol=0, atol=1)
    # spread over the rays in scan order
    assert (np.diff(mid[np.argsort(true)]) > 0).all()


@pytest.mark.parametrize("nat", [False, True], ids=["all", "nat"])
@pytest.mark.parametrize("direction", [1, -1], ids=["up", "down"])
@pytest.mark.parametrize("dim0", ["azimuth", "elevation"])
def test_write_odim_irregular_times(tmp_path, dim0, direction, nat):
    # each ray gets its own time step (#705)
    if dim0 == "azimuth":
        kwargs = dict(elevation=1.0, direction=direction, a1gate=86)
    else:
        kwargs = dict(azimuth=1.0, sweep="RHI")
    ds = xradar.model.create_sweep_dataset(shape=(360, 10), **kwargs)
    if dim0 == "elevation":
        ds["elevation"] = ("time", ds.elevation.values[::direction])
    # in scan order: all steps differ, 10 rays are missing or have no time
    seconds = np.linspace(0.1, 1, 360).cumsum()
    time = ds.time.values[0] + (seconds * 1e9).astype("timedelta64[ns]")
    keep = (np.arange(360) < 100) | (np.arange(360) >= 110)
    time[~keep] = np.datetime64("NaT", "ns")
    true = (time - np.datetime64(0, "ns")) / np.timedelta64(1, "s")
    half = np.full(360, np.nan)
    half[keep] = np.diff(true[keep], prepend=np.nan) / 2
    half[0] = half[1]
    ds = ds.assign_coords(time=time)
    ds = ds.assign(start=("time", true - half), stop=("time", true + half))
    ds = ds.swap_dims(time=dim0)
    if not nat:
        ds = ds.isel({dim0: keep})
    ds = ds.sortby(dim0)
    ds = ds.assign(DBZH=ds[dim0] * ds.range, sweep_number=0, sweep_fixed_angle=1.0)
    root = ds[["longitude", "latitude", "altitude"]].assign(
        time_coverage_start="2022-08-27T10:00:00Z"
    )
    dtree = xr.DataTree.from_dict({"/": root, "sweep_0": ds})
    path = tmp_path / "irregular.h5"
    # the ray times of an RHI are always written
    optional_how = dim0 == "azimuth"
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx", optional_how=optional_how)
    with h5py.File(path) as h5:
        how = dict(h5["dataset1/how"].attrs)
    for name in ["azT", "elT"] if dim0 == "elevation" else ["azT"]:
        for key in ["start", "stop"]:
            np.testing.assert_allclose(how[key + name], ds[key], rtol=0, atol=1e-5)


def test_write_odim_one_ray_time(odim_file, tmp_path, closing):
    dtree = closing(open_odim_datatree(odim_file, sweep=[0]))
    ds = dtree["sweep_0"].to_dataset()
    time = ds.time.where(ds.azimuth == ds.azimuth[0])
    dtree["sweep_0"] = xr.DataTree(ds.assign_coords(time=time))
    path = tmp_path / "one.h5"
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx", optional_how=True)
    true = (ds.time.values[0] - np.datetime64(0, "ns")) / np.timedelta64(1, "s")
    with h5py.File(path) as h5:
        for name in ["startazT", "stopazT"]:
            value = h5["dataset1/how"].attrs[name]
            np.testing.assert_allclose(
                value[np.isfinite(value)], [true], rtol=0, atol=1e-3
            )


def test_write_odim_nat_times_two_sweeps(odim_file, tmp_path, closing):
    dtree = closing(open_odim_datatree(odim_file, sweep=[0, 1]))
    ds0 = dtree["sweep_0"].to_dataset()
    ds1 = dtree["sweep_1"].to_dataset()
    ds0 = ds0.assign_coords(time=ds0.time.where(ds0.azimuth < 180))
    dtree["sweep_0"] = xr.DataTree(ds0)
    dtree["sweep_1"] = xr.DataTree(ds1.assign_coords(time=ds1.time.where(False)))
    path = tmp_path / "two.h5"
    with pytest.raises(ValueError, match="sweep_1: to_odim needs ray times"):
        xradar.io.to_odim(dtree, path, source="NOD:xxxxx")
    assert not path.exists()

    dtree["sweep_1"] = xr.DataTree(ds1)
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx", optional_how=True)
    dtree2 = closing(open_odim_datatree(path))
    # the root time coverage spans both sweeps
    times = np.hstack([ds0.time.values, ds1.time.values])
    times = times[~np.isnat(times)]
    assert dtree2["time_coverage_start"] == f"{str(times.min())[:19]}Z"
    assert dtree2["time_coverage_end"] == f"{str(times.max())[:19]}Z"


def test_write_odim_all_nat_times(odim_file, tmp_path, closing):
    dtree = closing(open_odim_datatree(odim_file, sweep=[0]))
    ds = dtree["sweep_0"].to_dataset()
    ds = ds.assign_coords(time=ds.time.where(False))
    dtree["sweep_0"] = xr.DataTree(ds)
    path = tmp_path / "nat.h5"
    with pytest.raises(ValueError, match="sweep_0: to_odim needs ray times"):
        xradar.io.to_odim(dtree, path, source="NOD:xxxxx")
    assert not path.exists()


def test_write_odim_no_moments(metek_pro_gz_file, tmp_path, closing):
    # Metek moments are (time, range), ODIM needs (azimuth, range)
    dtree = closing(xr.open_datatree(metek_pro_gz_file, engine="metek"))
    path = tmp_path / "metek.h5"
    with pytest.raises(ValueError, match="no sweep has one"):
        xradar.io.to_odim(dtree, path, source="NOD:xxxxx")
    assert not path.exists()


def _odim_moments(path):
    """Number of moments in each sweep of an ODIM file."""
    with h5py.File(path) as h5:
        n = sum(key.startswith("dataset") for key in h5)
        return [
            sum(key.startswith("data") for key in h5[f"dataset{i + 1}"])
            for i in range(n)
        ]


def test_write_odim_sweeps_without_moments(odim_file, tmp_path, closing):
    # sweeps can lack moments, e.g. NEXRAD split cuts opened with drop_variables
    source = closing(xr.open_datatree(odim_file, engine="odim"))
    names = ["sweep_0", "sweep_1", "sweep_2"]
    tree = {"/": source.to_dataset()}
    tree |= {name: source[name].to_dataset() for name in names}
    for name in ["sweep_0", "sweep_2"]:
        moments = [k for k, v in tree[name].items() if "range" in v.dims]
        tree[name] = tree[name].drop_vars(moments)

    path = tmp_path / "mixed.h5"
    xradar.io.to_odim(xr.DataTree.from_dict(tree), path, source="NOD:xxxxx")
    assert _odim_moments(path) == [0, 12, 0]
    dtree = closing(xr.open_datatree(path, engine="odim"))
    xr.testing.assert_equal(dtree["sweep_1"].DBZH, source["sweep_1"].DBZH)

    # refused only when no sweep has a moment
    del tree["sweep_1"]
    path = tmp_path / "empty.h5"
    with pytest.raises(ValueError, match="no sweep has one"):
        xradar.io.to_odim(xr.DataTree.from_dict(tree), path, source="NOD:xxxxx")
    assert not path.exists()


def test_write_odim_cfradial2_ray_dim(cfradial2_file, tmp_path, closing):
    # rays are on time by default, the error names the way out
    path = tmp_path / "cfradial2.h5"
    dtree = closing(xr.open_datatree(cfradial2_file, engine="cfradial2"))
    with pytest.raises(ValueError, match="ray_dim='auto'"):
        xradar.io.to_odim(dtree, path, source="NOD:xxxxx")
    dtree = closing(
        xr.open_datatree(cfradial2_file, engine="cfradial2", ray_dim="auto")
    )
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx")
    assert _odim_moments(path) == [2] * 9


def _assert_odim_rhi(actual, source):
    """The sweep read from ODIM is the RHI sweep ``source``."""
    assert actual.sweep_mode == "rhi"
    assert actual.sweep_fixed_angle == source.sweep_fixed_angle
    assert actual.elevation.dims == ("elevation",)
    np.testing.assert_allclose(actual.range, source.range, atol=0.1)  # float32 m
    for name in ["azimuth", "elevation"]:
        np.testing.assert_allclose(actual[name], source[name], atol=1e-4)
    diff = (actual.time.values - source.time.values) / np.timedelta64(1, "s")
    np.testing.assert_allclose(diff, 0, atol=1e-3)
    names = [k for k, v in source.items() if set(v.dims) == {"elevation", "range"}]
    assert names
    for name in names:
        np.testing.assert_allclose(actual[name], source[name], rtol=1e-6, atol=1e-6)


def _open_dow8_rhi(file_store, closing):
    filename = file_store.fetch(
        "cfrad.20211011_223602.712_to_20211011_223612.091_DOW8_RHI.nc"
    )
    dtree = closing(xr.open_datatree(filename, engine="cfradial1"))
    # the file has one site position per ray, ODIM has one per file
    root = dtree.to_dataset(inherit=False)
    site = {k: root[k].values[0] for k in ["longitude", "latitude", "altitude"]}
    dtree.dataset = root.assign_coords(site)
    return dtree


@pytest.mark.parametrize("optional_how", [False, True])
@pytest.mark.parametrize("mode", ["rhi", "manual_rhi", "elevation_surveillance"])
def test_write_odim_rhi(file_store, tmp_path, closing, mode, optional_how):
    # an RHI was written as a SCAN and read back as a PPI (#659)
    dtree = _open_dow8_rhi(file_store, closing)
    source = dtree["sweep_0"].to_dataset().assign(sweep_mode=mode)
    dtree["sweep_0"] = xr.DataTree(source)
    path = tmp_path / "rhi.h5"
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx", optional_how=optional_how)
    with h5py.File(path) as h5:
        assert h5["what"].attrs["object"] == b"ELEV"
        assert h5["dataset1/what"].attrs["product"] == b"RHI"
        where = h5["dataset1/where"].attrs
        assert where["az_angle"] == source.sweep_fixed_angle
        assert "elangle" not in where
        how = h5["dataset1/how"].attrs
        time = (how["startelT"] + how["stopelT"]) / 2
    expected = (source.time.values - np.datetime64(0, "ns")) / np.timedelta64(1, "s")
    np.testing.assert_allclose(time, expected, rtol=0, atol=1e-3)
    actual = closing(open_odim_datatree(path))["sweep_0"].to_dataset()
    _assert_odim_rhi(actual, source)


def test_write_odim_site_per_ray(odim_file, tmp_path, closing):
    # ODIM_H5 has one site position, an array could not be read back (#724)
    dtree = closing(open_odim_datatree(odim_file, sweep=[0]))
    root = dtree.to_dataset()
    names = ["longitude", "latitude", "altitude"]
    # the same position for all rays, one without position
    same = {k: ("time", [np.nan] + [root[k].item()] * 3) for k in names}
    dtree.dataset = root.assign_coords(same)
    path = tmp_path / "same.h5"
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx")
    actual = closing(open_odim_datatree(path))
    for name in names:
        assert actual[name].shape == ()
        assert actual[name] == root[name]

    # any difference is refused, also GPS jitter
    path = tmp_path / "jitter.h5"
    for name in names:
        v = root[name].item()
        jitter = same | {name: ("time", [np.nan, v, v + 4e-6, v])}
        dtree.dataset = root.assign_coords(jitter)
        with pytest.raises(ValueError, match=f"{name} differs between the rays"):
            xradar.io.to_odim(dtree, path, source="NOD:xxxxx")
        assert not path.exists()

    # the way out in the docstring, also with dask
    dtree.dataset = dtree.to_dataset().chunk()
    ds = dtree.to_dataset()
    site = {name: ds[name].load().median() for name in names}
    dtree.dataset = ds.assign_coords(site)
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx")
    actual = closing(open_odim_datatree(path))
    for name in names:
        assert actual[name] == root[name]


def test_write_odim_hpl_rhi(hpl_file1, tmp_path, closing):
    dtree = closing(xr.open_datatree(hpl_file1, engine="hpl"))
    path = tmp_path / "rhi.h5"
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx")
    actual = closing(xr.open_datatree(path, engine="odim"))["sweep_0"].to_dataset()
    _assert_odim_rhi(actual, dtree["sweep_0"].to_dataset())


def test_write_odim_two_rhis(file_store, tmp_path, closing):
    dtree = _open_dow8_rhi(file_store, closing)
    source = dtree["sweep_0"].to_dataset()
    dtree["sweep_1"] = xr.DataTree(source.assign(sweep_number=1))
    path = tmp_path / "rhis.h5"
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx")
    with h5py.File(path) as h5:
        assert h5["what"].attrs["object"] == b"ELEV"
        assert h5["dataset1/what"].attrs["product"] == b"RHI"
        assert h5["dataset2/what"].attrs["product"] == b"RHI"
    dtree2 = closing(open_odim_datatree(path))
    for name in ["sweep_0", "sweep_1"]:
        _assert_odim_rhi(dtree2[name].to_dataset(), source)


@pytest.mark.parametrize("mode", ["rhi", b"rhi", "manual_rhi"])
def test_write_odim_rhi_on_azimuth(file_store, tmp_path, closing, mode):
    # would be written as a SCAN with the fixed azimuth as elangle
    dtree = _open_dow8_rhi(file_store, closing)
    source = dtree["sweep_0"].to_dataset().assign(sweep_mode=mode)
    ds = source.swap_dims(elevation="azimuth")
    dtree["sweep_0"] = xr.DataTree(ds)
    path = tmp_path / "rhi.h5"
    with pytest.raises(ValueError, match="sweep_0: to_odim needs the rays of an RHI"):
        xradar.io.to_odim(dtree, path, source="NOD:xxxxx")
    assert not path.exists()
    # the way out named in the error
    dtree["sweep_0"] = xr.DataTree(ds.swap_dims(azimuth="elevation"))
    xradar.io.to_odim(dtree, path, source="NOD:xxxxx")
    actual = closing(open_odim_datatree(path))["sweep_0"].to_dataset()
    _assert_odim_rhi(actual, source)


@pytest.mark.parametrize("mode", ["manual_rhi", "elevation_surveillance"])
def test_write_odim_cfradial1_rhi_mode(file_store, tmp_path, closing, mode):
    # the CfRadial1 reader puts only the rays of mode "rhi" on elevation
    filename = file_store.fetch(
        "cfrad.20211011_223602.712_to_20211011_223612.091_DOW8_RHI.nc"
    )
    source = tmp_path / "source.nc"
    with xr.open_dataset(filename, engine="netcdf4", decode_times=False) as ds:
        ds["sweep_mode"] = ("sweep", np.array([mode.encode()]), ds.sweep_mode.attrs)
        ds.to_netcdf(source)
    dtree = closing(xr.open_datatree(source, engine="cfradial1"))
    assert dtree["sweep_0"].sweep_mode == mode
    path = tmp_path / "rhi.h5"
    with pytest.raises(ValueError, match="sweep_0: to_odim needs the rays of an RHI"):
        xradar.io.to_odim(dtree, path, source="NOD:xxxxx")
    assert not path.exists()


def test_write_odim_ppi_and_rhi(odim_file, file_store, tmp_path, closing):
    dtree = closing(open_odim_datatree(odim_file, sweep=[0]))
    rhi = _open_dow8_rhi(file_store, closing)["sweep_0"].to_dataset()
    ppi = dtree["sweep_0"].to_dataset()
    tree = {"/": dtree.to_dataset(), "sweep_0": ppi, "sweep_1": rhi}
    path = tmp_path / "mixed.h5"
    xradar.io.to_odim(xr.DataTree.from_dict(tree), path, source="NOD:xxxxx")
    with h5py.File(path) as h5:
        assert h5["what"].attrs["object"] == b"PVOL"
        assert h5["dataset1/what"].attrs["product"] == b"SCAN"
        assert h5["dataset2/what"].attrs["product"] == b"RHI"
        assert list(h5["dataset1/how"].attrs) == []
    dtree2 = closing(open_odim_datatree(path))
    assert dtree2["sweep_0"].sweep_mode == "azimuth_surveillance"
    xr.testing.assert_equal(dtree2["sweep_0"].DBZH, ppi.DBZH)
    _assert_odim_rhi(dtree2["sweep_1"].to_dataset(), rhi)


def test_write_odim_source(rainbow_file2, temp_file):
    dtree = open_rainbow_datatree(rainbow_file2)
    with pytest.raises(ValueError):
        xradar.io.to_odim(
            dtree,
            temp_file,
            source="PLC:Wideumont",
        )
    # no identifiers in the attributes either
    with pytest.raises(ValueError, match="got None"):
        xradar.io.to_odim(dtree, temp_file)

    xradar.io.to_odim(
        dtree,
        temp_file,
        source="NOD:bewid,WMO:06477",
    )
    ds = h5py.File(temp_file)
    assert ds["what"].attrs["source"].decode("utf-8") == "NOD:bewid,WMO:06477"


def test_open_datamet_dataset(datamet_file):
    # open first sweep group
    with xr.open_dataset(
        datamet_file,
        group="sweep_0",
        engine="datamet",
    ) as ds:
        assert dict(ds.sizes) == {"azimuth": 360, "range": 493}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {"DBTH", "DBZH", "KDP", "PHIDP", "RHOHV", "VRADH", "WRADH", "ZDR"}
        assert ds.sweep_number == 0

    # open last sweep group
    with xr.open_dataset(
        datamet_file,
        group="sweep_10",
        engine="datamet",
    ) as ds:
        assert dict(ds.sizes) == {"azimuth": 360, "range": 1332}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == {"DBTH", "DBZH", "KDP", "PHIDP", "RHOHV", "VRADH", "WRADH", "ZDR"}
        assert ds.sweep_number == 10


def test_open_datamet_dataset_reindex(datamet_file):
    # open first sweep group
    reindex_angle = dict(start_angle=0, stop_angle=360, angle_res=2.0, direction=1)
    with xr.open_dataset(
        datamet_file,
        group="sweep_10",
        engine="datamet",
        decode_coords=True,
        reindex_coord={"angle": reindex_angle},
    ) as ds:
        assert dict(ds.sizes) == {"azimuth": 180, "range": 1332}


def test_open_datamet_datatree(datamet_file):
    dtree = open_datamet_datatree(datamet_file)

    # root_attrs
    attrs = dtree.attrs
    assert attrs["Conventions"] == "None"

    # root vars
    rvars = dtree.data_vars
    assert rvars["volume_number"] == 0
    assert rvars["platform_type"] == "fixed"
    assert rvars["instrument_type"] == "radar"
    assert rvars["time_coverage_start"] == "2019-07-10T07:00:00Z"
    assert rvars["time_coverage_end"] == "2019-07-10T07:00:00Z"
    # station coords are now coordinates on root, not data_vars
    rcoords = dtree.dataset.coords
    np.testing.assert_almost_equal(rcoords["latitude"].values, np.array(41.9394))
    np.testing.assert_almost_equal(rcoords["longitude"].values, np.array(14.6208))
    np.testing.assert_almost_equal(rcoords["altitude"].values, np.array(710))

    # iterate over subgroups and check some values
    moments = ["DBTH", "DBZH", "KDP", "PHIDP", "RHOHV", "VRADH", "WRADH", "ZDR"]
    elevations = [16.0, 13.9, 11.0, 9.0, 7.0, 5.5, 4.5, 3.5, 2.5, 1.5, 0.5]
    azimuths = [360] * 11
    ranges = [493, 493, 493, 664, 832, 832, 1000, 1000, 1332, 1332, 1332]
    i = 0
    for grp in dtree.match("sweep_*"):
        ds = dtree[grp].dataset
        assert dict(ds.sizes) == {"azimuth": azimuths[i], "range": ranges[i]}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == set(moments)
        assert set(ds.data_vars) & (required_sweep_metadata_vars) == set(
            required_sweep_metadata_vars ^ {"azimuth", "elevation"}
        )
        assert set(ds.coords) == {
            "azimuth",
            "elevation",
            "time",
            "range",
        }
        assert np.isclose(ds.elevation.mean().values.item(), elevations[i], atol=0.05)
        assert ds.sweep_number == i
        i += 1

    # Try to reed single sweep
    dtree = open_datamet_datatree(datamet_file, sweep=1)
    assert len(dtree.groups) == 2

    # Try to read list of sweeps
    dtree = open_datamet_datatree(datamet_file, sweep=[1, 2])
    assert len(dtree.groups) == 3


@pytest.mark.parametrize("ray_dim", ["time", "auto"])
def test_cfradfial2_roundtrip(cfradial1_file, make_temp_file, ray_dim, closing):
    dtree0 = closing(open_cfradial1_datatree(cfradial1_file, ray_dim=ray_dim))
    # first write to cfradial2
    outfile = make_temp_file()
    xradar.io.to_cfradial2(dtree0.copy(), outfile)
    # then open cfradial2 file
    with xr.open_datatree(outfile) as dtree1:
        # and write again
        outfile1 = make_temp_file()
        xradar.io.to_cfradial2(dtree1.copy(), outfile1)
        # and open second cfradial2
        with xr.open_datatree(outfile1) as dtree2:
            # check equality
            for d0, d1, d2 in zip(dtree0.groups, dtree1.groups, dtree2.groups):
                if "sweep" in d0:
                    if ray_dim == "auto":
                        ray_dim = "azimuth"
                    assert ray_dim in dtree0[d0].dims
                    assert "time" in dtree1[d1].dims
                    assert "time" in dtree2[d2].dims
                xr.testing.assert_equal(dtree1[d1].dataset, dtree2[d2].dataset)


def test_cfradial_n_points_file(cfradial1n_file, closing):
    dtree = closing(
        open_cfradial1_datatree(cfradial1n_file, ray_dim="auto", site_as_coords=False)
    )
    attrs = dtree.attrs

    # root_attrs
    assert attrs["Conventions"] == "CF-1.7"
    assert attrs["version"] == "CF-Radial-1.4"
    assert attrs["title"] == "VOL_A"
    assert attrs["instrument_name"] == "Desio_Radar"
    assert attrs["platform_is_mobile"] == "false"

    # root vars
    rvars = dtree.data_vars
    assert rvars["volume_number"] == 1
    assert rvars["platform_type"] == "fixed"
    assert rvars["instrument_type"] == "radar"
    assert rvars["time_coverage_start"] == "2024-05-22T16:00:47Z"
    assert rvars["time_coverage_end"] == "2024-05-22T16:03:20Z"
    # station coords are now coordinates on root, not data_vars
    rcoords = dtree.dataset.coords
    np.testing.assert_almost_equal(rcoords["latitude"].values, np.array(45.6272661))
    np.testing.assert_almost_equal(rcoords["longitude"].values, np.array(9.1963181))
    np.testing.assert_almost_equal(rcoords["altitude"].values, np.array(241.0))

    # iterate over subgroups and check some values
    moments = ["ZDR", "RHOHV", "KDP", "DBZ", "VEL", "PHIDP"]
    elevations = [0.7, 1.3, 3.0, 5.0, 7.0, 10.0, 15.0, 25.0]
    azimuths = [360] * 8
    ranges = [416] * 5 + [383, 257, 157]
    for grp in dtree.groups:
        # only iterate sweep groups
        if "sweep" not in grp:
            continue
        ds = dtree[grp].dataset
        i = int(ds.sweep_number.values)
        assert i == int(grp[7:])
        assert dict(ds.sizes) == {
            "azimuth": azimuths[i],
            "range": ranges[i],
            "frequency": 1,
        }
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == set(moments)
        assert set(ds.data_vars) & (required_sweep_metadata_vars) == set(
            required_sweep_metadata_vars ^ {"azimuth", "elevation"}
        )
        assert set(ds.coords) == {
            "azimuth",
            "elevation",
            "time",
            "range",
            "frequency",
        }
        assert np.round(ds.sweep_fixed_angle.values.item(), 1) == elevations[i]
        assert ds.sweep_mode == "azimuth_surveillance"


@pytest.mark.parametrize("sweep", ["sweep_0", 0, [0, 1], ["sweep_0", "sweep_1"]])
@pytest.mark.parametrize(
    "file_fixture",
    ["nexradlevel2_gzfile", "nexradlevel2_bzfile"],
)
def test_open_nexradlevel2_datatree_sweep(file_fixture, request, sweep):
    nexradlevel2_file = request.getfixturevalue(file_fixture)
    dtree = open_nexradlevel2_datatree(nexradlevel2_file, sweep=sweep)
    if isinstance(sweep, (str, int)):
        lswp = len([sweep])
    else:
        lswp = len(sweep)
    assert len(dtree.match("sweep*")) == lswp


@pytest.mark.parametrize(
    "file_fixture",
    ["nexradlevel2_gzfile", "nexradlevel2_bzfile"],
)
@pytest.mark.file
def test_open_nexradlevel2_datatree(file_fixture, request):
    nexradlevel2_file = request.getfixturevalue(file_fixture)
    dtree = open_nexradlevel2_datatree(nexradlevel2_file)
    # root_attrs
    attrs = dtree.attrs
    assert attrs["Conventions"] == "None"
    assert attrs["instrument_name"] == "KLBB"

    # root vars
    rvars = dtree.data_vars
    assert rvars["volume_number"] == 736
    assert rvars["platform_type"] == "fixed"
    assert rvars["instrument_type"] == "radar"
    assert rvars["time_coverage_start"] == "2016-06-01T15:00:25Z"
    assert rvars["time_coverage_end"] == "2016-06-01T15:06:06Z"
    # station coords are now coordinates on root, not data_vars
    rcoords = dtree.dataset.coords
    np.testing.assert_almost_equal(rcoords["latitude"].values, np.array(33.65414047))
    np.testing.assert_almost_equal(rcoords["longitude"].values, np.array(-101.81416321))
    np.testing.assert_almost_equal(rcoords["altitude"].values, np.array(1029))

    # iterate over subgroups and check some values
    moments = [
        ["DBZH", "PHIDP", "RHOHV", "ZDR"],
        ["DBZH", "WRADH", "VRADH"],
        ["DBZH", "PHIDP", "RHOHV", "ZDR"],
        ["DBZH", "WRADH", "VRADH"],
        ["DBZH", "PHIDP", "RHOHV", "VRADH", "WRADH", "ZDR"],
        ["DBZH", "PHIDP", "RHOHV", "VRADH", "WRADH", "ZDR"],
        ["DBZH", "PHIDP", "RHOHV", "VRADH", "WRADH", "ZDR"],
        ["DBZH", "PHIDP", "RHOHV", "VRADH", "WRADH", "ZDR"],
        ["DBZH", "PHIDP", "RHOHV", "VRADH", "WRADH", "ZDR"],
        ["DBZH", "PHIDP", "RHOHV", "VRADH", "WRADH", "ZDR"],
        ["DBZH", "PHIDP", "RHOHV", "VRADH", "WRADH", "ZDR"],
    ]
    elevations = [
        0.5,
        0.5,
        1.5,
        1.5,
        2.4,
        3.4,
        4.3,
        6.0,
        9.9,
        14.6,
        19.5,
    ]
    azimuths = [
        720,
        720,
        720,
        720,
        360,
        360,
        360,
        360,
        360,
        360,
        360,
    ]
    ranges = [
        1832,
        1192,
        1632,
        1192,
        1312,
        1076,
        908,
        696,
        448,
        308,
        232,
    ]
    assert len(dtree.groups[1:]) == 11
    for i, grp in enumerate(dtree.match("sweep_*")):
        print(i)
        ds = dtree[grp].dataset
        assert dict(ds.sizes) == {"azimuth": azimuths[i], "range": ranges[i]}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == set(moments[i])
        assert set(ds.data_vars) & (required_sweep_metadata_vars) == set(
            required_sweep_metadata_vars ^ {"azimuth", "elevation"}
        )
        assert set(ds.coords) == {
            "azimuth",
            "elevation",
            "time",
            "range",
        }
        assert np.round(ds.elevation.mean().values.item(), 1) == elevations[i]
        assert ds.sweep_number.values == int(grp[6:])


@skip_import("dask")
@pytest.mark.parametrize(
    "file_fixture",
    ["nexradlevel2_gzfile", "nexradlevel2_bzfile"],
)
@pytest.mark.file
def test_nexradlevel2_dask_load(file_fixture, request):
    nexradlevel2_file = request.getfixturevalue(file_fixture)
    ds = xr.open_dataset(nexradlevel2_file, group="sweep_0", engine="nexradlevel2")
    dsc = ds.chunk()
    dsc.load()


@skip_import("dask")
def test_iris_dask_load(iris0_file):
    ds = xr.open_dataset(iris0_file, group="sweep_0", engine="iris")
    dsc = ds.chunk()
    dsc.load()


@pytest.mark.parametrize("sweep", ["sweep_0", 0, [0, 1], ["sweep_0", "sweep_1"]])
@pytest.mark.parametrize(
    "file_fixture",
    ["uf_file_1", "uf_file_2", "uf_file_3"],
)
def test_open_uf_datatree_sweep(file_fixture, request, sweep):
    uf_file = request.getfixturevalue(file_fixture)
    dtree = open_uf_datatree(uf_file, sweep=sweep)
    if isinstance(sweep, (str, int)):
        lswp = len([sweep])
    else:
        lswp = len(sweep)
    assert len(dtree.match("sweep*")) == lswp


def test_open_uf_datatree(uf_file_1):
    dtree = open_uf_datatree(uf_file_1)
    # root_attrs
    attrs = dtree.attrs
    assert attrs["Conventions"] == "None"
    assert attrs["instrument_name"] == "rvp8-rel"

    # root vars
    rvars = dtree.data_vars
    assert rvars["volume_number"] == 0
    assert rvars["platform_type"] == "fixed"
    assert rvars["instrument_type"] == "radar"
    assert rvars["time_coverage_start"] == "2011-04-27T16:42:32Z"
    assert rvars["time_coverage_end"] == "2011-04-27T16:46:50Z"
    # station coords are now coordinates on root, not data_vars
    rcoords = dtree.dataset.coords
    np.testing.assert_almost_equal(rcoords["latitude"].values, np.array(34.9318099))
    np.testing.assert_almost_equal(rcoords["longitude"].values, np.array(-86.4658203))
    np.testing.assert_almost_equal(rcoords["altitude"].values, np.array(226))

    # iterate over subgroups and check some values
    moments = [
        ["DBZH", "DBTH", "VRADH", "RHOHV", "ZDR", "KDP", "WRADH"],
        ["DBZH", "DBTH", "VRADH", "RHOHV", "ZDR", "KDP", "WRADH"],
        ["DBZH", "DBTH", "VRADH", "RHOHV", "ZDR", "KDP", "WRADH"],
        ["DBZH", "DBTH", "VRADH", "RHOHV", "ZDR", "KDP", "WRADH"],
        ["DBZH", "DBTH", "VRADH", "RHOHV", "ZDR", "KDP", "WRADH"],
        ["DBZH", "DBTH", "VRADH", "RHOHV", "ZDR", "KDP", "WRADH"],
        ["DBZH", "DBTH", "VRADH", "RHOHV", "ZDR", "KDP", "WRADH"],
        ["DBZH", "DBTH", "VRADH", "RHOHV", "ZDR", "KDP", "WRADH"],
        ["DBZH", "DBTH", "VRADH", "RHOHV", "ZDR", "KDP", "WRADH"],
        ["DBZH", "DBTH", "VRADH", "RHOHV", "ZDR", "KDP", "WRADH"],
        ["DBZH", "DBTH", "VRADH", "RHOHV", "ZDR", "KDP", "WRADH"],
        ["DBZH", "DBTH", "VRADH", "RHOHV", "ZDR", "KDP", "WRADH"],
        ["DBZH", "DBTH", "VRADH", "RHOHV", "ZDR", "KDP", "WRADH"],
        ["DBZH", "DBTH", "VRADH", "RHOHV", "ZDR", "KDP", "WRADH"],
    ]
    elevations = [
        0.5,
        1.1,
        1.8,
        2.6,
        3.6,
        4.9,
        6.3,
        7.8,
        9.8,
        11.8,
        13.8,
        15.8,
        19.5,
        21.9,
    ]
    azimuths = [
        318,
        319,
        319,
        318,
        318,
        318,
        318,
        318,
        329,
        351,
        360,
        360,
        360,
        360,
    ]
    ranges = [
        997,
        997,
        997,
        997,
        997,
        997,
        997,
        997,
        919,
        766,
        658,
        577,
        476,
        422,
    ]
    assert len(dtree.groups[1:]) == 14
    for i, grp in enumerate(dtree.match("sweep_*")):
        print(i)
        ds = dtree[grp].dataset
        assert dict(ds.sizes) == {"azimuth": azimuths[i], "range": ranges[i]}
        assert set(ds.data_vars) & (
            sweep_dataset_vars | non_standard_sweep_dataset_vars
        ) == set(moments[i])
        assert set(ds.data_vars) & (required_sweep_metadata_vars) == set(
            required_sweep_metadata_vars ^ {"azimuth", "elevation"}
        )
        assert set(ds.coords) == {
            "azimuth",
            "elevation",
            "time",
            "range",
        }
        assert np.round(ds.elevation.mean().values.item(), 1) == elevations[i]
        assert ds.sweep_number.values == int(grp[6:])


@skip_import("dask")
@pytest.mark.parametrize(
    "file_fixture",
    ["uf_file_1", "uf_file_2", "uf_file_3"],
)
@pytest.mark.file
def test_uf_dask_load(file_fixture, request):
    uf_file = request.getfixturevalue(file_fixture)
    ds = xr.open_dataset(uf_file, group="sweep_0", engine="uf", chunks={})
    ds.load()


STATION_VARS = {"latitude", "longitude", "altitude"}


class TestStationCoordsOnRoot:
    """Verify station coords are on root and not on sweep nodes in DataTree."""

    def test_odim_station_coords_on_root(self, odim_file, closing):
        dtree = closing(open_odim_datatree(odim_file))
        assert STATION_VARS <= set(dtree.dataset.coords)
        for name in [k for k in dtree.children if k.startswith("sweep_")]:
            sweep_ds = dtree[name].dataset
            assert not (STATION_VARS & set(sweep_ds.coords))
            assert not (STATION_VARS & set(sweep_ds.data_vars))

    def test_nexrad_station_coords_on_root(self, nexradlevel2_file):
        dtree = open_nexradlevel2_datatree(nexradlevel2_file)
        assert STATION_VARS <= set(dtree.dataset.coords)
        for name in [k for k in dtree.children if k.startswith("sweep_")]:
            sweep_ds = dtree[name].dataset
            assert not (STATION_VARS & set(sweep_ds.coords))
            assert not (STATION_VARS & set(sweep_ds.data_vars))

    def test_gamic_station_coords_on_root(self, gamic_file, closing):
        dtree = closing(open_gamic_datatree(gamic_file))
        assert STATION_VARS <= set(dtree.dataset.coords)
        for name in [k for k in dtree.children if k.startswith("sweep_")]:
            sweep_ds = dtree[name].dataset
            assert not (STATION_VARS & set(sweep_ds.coords))
            assert not (STATION_VARS & set(sweep_ds.data_vars))

    def test_cfradial1_station_coords_on_root(self, cfradial1_file, closing):
        dtree = closing(open_cfradial1_datatree(cfradial1_file))
        assert STATION_VARS <= set(dtree.dataset.coords)
        for name in [k for k in dtree.children if k.startswith("sweep_")]:
            sweep_ds = dtree[name].dataset
            assert not (STATION_VARS & set(sweep_ds.coords))
            assert not (STATION_VARS & set(sweep_ds.data_vars))


@pytest.mark.parametrize(
    "file_fixture, opener",
    [
        ("odim_file", "open_odim_datatree"),
        ("rainbow_file", "open_rainbow_datatree"),
        ("hpl_file1", "open_hpl_datatree"),
    ],
)
def test_sweep_list_matches_sweep_int(request, file_fixture, opener, closing):
    # sweep=[0] must select the same sweep as sweep=0 and "sweep_0" (#412)
    filename = request.getfixturevalue(file_fixture)
    open_datatree = getattr(xradar.io, opener)
    expected = closing(open_datatree(filename, sweep=0))["sweep_0"].dataset
    for sweep in ([0], ["sweep_0"]):
        dtree = closing(open_datatree(filename, sweep=sweep))
        xr.testing.assert_identical(dtree["sweep_0"].dataset, expected)


@pytest.mark.parametrize(
    ("engine", "file_fixture_name"),
    [
        ("odim", "odim_file"),
        ("gamic", "gamic_file"),
        ("iris", "iris0_file"),
        ("nexradlevel2", "nexradlevel2_file"),
        ("cfradial1", "cfradial1_file"),
        ("cfradial2", "cfradial2_file"),
        ("furuno", "furuno_scn_file"),
        ("rainbow", "rainbow_file"),
        ("datamet", "datamet_file"),
        ("metek", "metek_pro_gz_file"),
        ("imd", "imd_file"),
        ("hpl", "hpl_file1"),
        ("uf", "uf_file_1"),
    ],
)
@pytest.mark.file
def test_deprecation_first_dim(engine, file_fixture_name, request):
    if engine not in xr.backends.list_engines():
        pytest.skip(f"xarray engine {engine!r} is not registered")

    # normal kwargs
    kwargs = {"first_dim": "auto"}
    if engine != "imd":
        kwargs["group"] = "sweep_0"
    file_path = request.getfixturevalue(file_fixture_name)
    with pytest.warns(FutureWarning, match="use of 'first_dim' is deprecated"):
        xr.open_dataset(file_path, engine=engine, **kwargs)

    kwargs["ray_dim"] = "auto"
    with pytest.warns(
        FutureWarning,
        match="use of 'first_dim' is deprecated",
    ):
        with pytest.raises(TypeError, match="Pass only 'ray_dim'"):
            xr.open_dataset(file_path, engine=engine, **kwargs)

    # via backend-kwargs
    kwargs = {"backend_kwargs": {"first_dim": "auto"}}
    if engine != "imd":
        kwargs["group"] = "sweep_0"
    file_path = request.getfixturevalue(file_fixture_name)
    with pytest.warns(FutureWarning, match="use of 'first_dim' is deprecated"):
        xr.open_dataset(file_path, engine=engine, **kwargs)

    kwargs["backend_kwargs"].update({"ray_dim": "auto"})
    with pytest.warns(
        FutureWarning,
        match="use of 'first_dim' is deprecated",
    ):
        with pytest.raises(TypeError, match="Pass only 'ray_dim'"):
            xr.open_dataset(file_path, engine=engine, **kwargs)


@pytest.mark.parametrize(
    ("engine", "file_fixture_name"),
    [
        ("odim", "odim_file"),
        ("gamic", "gamic_file"),
        ("iris", "iris0_file"),
        ("nexradlevel2", "nexradlevel2_file"),
        ("cfradial1", "cfradial1_file"),
        ("cfradial2", "cfradial2_file"),
        ("furuno", "furuno_scn_file"),
        ("rainbow", "rainbow_file"),
        ("datamet", "datamet_file"),
        ("metek", "metek_pro_gz_file"),
        ("imd", "imd_file"),
        ("hpl", "hpl_file1"),
        ("uf", "uf_file_1"),
    ],
)
@pytest.mark.file
def test_open_dataset_validate_ray_dim(engine, file_fixture_name, request):
    if engine not in xr.backends.list_engines():
        pytest.skip(f"xarray engine {engine!r} is not registered")

    kwargs = {"ray_dim": "broken"}
    if engine != "imd":
        kwargs["group"] = "sweep_0"
    file_path = request.getfixturevalue(file_fixture_name)
    with pytest.raises(
        ValueError, match="Expected None, 'time', or 'auto'; got 'broken'"
    ):
        xr.open_dataset(file_path, engine=engine, **kwargs)
