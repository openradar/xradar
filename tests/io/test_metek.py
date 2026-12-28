#!/usr/bin/env python
# Copyright (c) 2024, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""
Tests for the MRR2 backend for xradar
"""

import numpy as np
import pytest
import xarray as xr
from xarray import DataTree, open_dataset, open_mfdataset

import xradar
from xradar.io.backends import metek, open_metek_datatree

test_arr_ave = np.array(
    [
        25.4,
        24.87,
        24.63,
        25.12,
        25.39,
        26.09,
        27.21,
        28.34,
        29.41,
        31.21,
        32.29,
        28.85,
        21.96,
        19.27,
        20.19,
        21.32,
        21.49,
        20.58,
        19.43,
        18.07,
        16.79,
        15.9,
        14.59,
        14.35,
        13.41,
        11.71,
        10.63,
        10.48,
        7.84,
        4.25,
        4.23,
    ]
)

test_arr = np.array(
    [
        24.46,
        25.31,
        26.33,
        26.31,
        26.85,
        27.93,
        29.12,
        30.17,
        30.99,
        32.58,
        33.13,
        28.84,
        22.16,
        19.81,
        21.26,
        21.33,
        20.33,
        18.93,
        17.92,
        18.04,
        16.86,
        14.46,
        13.17,
        13.13,
        11.75,
        10.53,
        9.3,
        5.92,
        -4.77,
        np.nan,
        6.74,
    ]
)

test_raw = np.array(
    [
        1.090e03,
        6.330e02,
        1.250e02,
        1.000e01,
        2.000e00,
        2.000e00,
        2.000e00,
        2.000e00,
        3.000e00,
        3.000e00,
        3.000e00,
        4.000e00,
        6.000e00,
        8.000e00,
        1.100e01,
        1.600e01,
        2.700e01,
        6.200e01,
        1.370e02,
        2.130e02,
        2.560e02,
        3.550e02,
        5.880e02,
        1.087e03,
        1.554e03,
        1.767e03,
        1.910e03,
        1.977e03,
        2.002e03,
        2.039e03,
        1.926e03,
        1.837e03,
        1.893e03,
        1.837e03,
        1.926e03,
        2.039e03,
        2.002e03,
        1.977e03,
        1.910e03,
        1.767e03,
        1.554e03,
        1.087e03,
        5.880e02,
        3.550e02,
        2.560e02,
        2.130e02,
        1.370e02,
        6.200e01,
        2.700e01,
        1.600e01,
        1.100e01,
        8.000e00,
        6.000e00,
        4.000e00,
        3.000e00,
        3.000e00,
        3.000e00,
        2.000e00,
        2.000e00,
        2.000e00,
        2.000e00,
        1.000e01,
        1.250e02,
        6.330e02,
    ]
)


def test_open_average(metek_ave_gz_file):
    with metek.MRR2File(metek_ave_gz_file) as file:
        assert "corrected_reflectivity" in file._data
        assert "velocity" in file._data
        rainfall = np.cumsum(file._data["rainfall_rate"][:, 0]) / 60.0
        np.testing.assert_allclose(rainfall[-1], 0.938)
        np.testing.assert_allclose(file._data["reflectivity"][0], test_arr_ave)


def test_open_processed(metek_pro_gz_file):
    with metek.MRR2File(metek_pro_gz_file) as file:
        assert "corrected_reflectivity" in file._data
        assert "velocity" in file._data
        rainfall = np.cumsum(file._data["rainfall_rate"][:, 0]) / 360.0
        np.testing.assert_allclose(rainfall[-1], 0.93)
        np.testing.assert_allclose(file._data["reflectivity"][0], test_arr)


def test_open_raw(metek_raw_gz_file):
    with metek.MRR2File(metek_raw_gz_file) as file:
        assert "raw_spectra_counts" in file._data
        np.testing.assert_allclose(file._data["raw_spectra_counts"][0], test_raw)


def test_angles_are_float(metek_ave_gz_file, metek_pro_gz_file, metek_raw_gz_file):
    for filename in (metek_ave_gz_file, metek_pro_gz_file, metek_raw_gz_file):
        with xr.open_dataset(filename, engine="metek") as ds:
            assert ds["azimuth"].values.dtype == np.float64
            assert ds["elevation"].values.dtype == np.float64
            np.testing.assert_array_equal(ds["azimuth"].values, 0.0)
            np.testing.assert_array_equal(ds["elevation"].values, 90.0)


def test_open_average_dataset(metek_ave_gz_file):
    with xr.open_dataset(metek_ave_gz_file, engine="metek") as ds:
        assert "corrected_reflectivity" in ds.variables.keys()
        assert "velocity" in ds.variables.keys()
        rainfall = ds["rainfall_rate"].isel(range=0).cumsum() / 60.0
        np.testing.assert_allclose(rainfall.values[-1], 0.938)
        np.testing.assert_allclose(ds["reflectivity"].values[0], test_arr_ave)


def test_open_average_datatree(metek_ave_gz_file):
    ds = metek.open_metek_datatree(metek_ave_gz_file)
    assert "corrected_reflectivity" in ds["sweep_0"].variables.keys()
    assert "velocity" in ds["sweep_0"].variables.keys()
    rainfall = ds["sweep_0"]["rainfall_rate"].isel(range=0).cumsum() / 60.0
    np.testing.assert_allclose(rainfall.values[-1], 0.938)
    ds.close()


def test_open_processed_dataset(metek_pro_gz_file):
    with xr.open_dataset(metek_pro_gz_file, engine="metek") as ds:
        assert "corrected_reflectivity" in ds.variables.keys()
        assert "velocity" in ds.variables.keys()
        rainfall = ds["rainfall_rate"].isel(range=0).cumsum() / 360.0
        np.testing.assert_allclose(rainfall.values[-1], 0.93)
        np.testing.assert_allclose(ds["reflectivity"].values[0], test_arr)


def test_open_processed_datatree(metek_pro_gz_file):
    ds = metek.open_metek_datatree(metek_pro_gz_file)
    assert "corrected_reflectivity" in ds["sweep_0"].variables.keys()
    assert "velocity" in ds["sweep_0"].variables.keys()
    rainfall = ds["sweep_0"]["rainfall_rate"].isel(range=0).cumsum() / 360.0
    np.testing.assert_allclose(rainfall.values[-1], 0.93)
    np.testing.assert_allclose(ds["sweep_0"]["reflectivity"].values[0], test_arr)
    ds.close()


def test_open_raw_dataset(metek_raw_gz_file):
    with xr.open_dataset(metek_raw_gz_file, engine="metek") as ds:
        assert "raw_spectra_counts" in ds.variables.keys()
        np.testing.assert_allclose(ds["raw_spectra_counts"].values[0], test_raw)


def test_open_raw_datatree(metek_raw_gz_file):
    ds = metek.open_metek_datatree(metek_raw_gz_file)
    assert "raw_spectra_counts" in ds["sweep_0"].variables.keys()
    np.testing.assert_allclose(ds["sweep_0"]["raw_spectra_counts"].values[0], test_raw)
    ds.close()


test_arr = np.array(
    [
        24.46,
        25.31,
        26.33,
        26.31,
        26.85,
        27.93,
        29.12,
        30.17,
        30.99,
        32.58,
        33.13,
        28.84,
        22.16,
        19.81,
        21.26,
        21.33,
        20.33,
        18.93,
        17.92,
        18.04,
        16.86,
        14.46,
        13.17,
        13.13,
        11.75,
        10.53,
        9.3,
        5.92,
        -4.77,
        np.nan,
        6.74,
    ]
)


def test_metek_open_mfdataset_context_manager(metek_pro_gz_file):
    with open_mfdataset(
        [metek_pro_gz_file],
        engine="metek",
        concat_dim="volume_time",
        combine="nested",
        group="sweep_0",
    ) as ds:
        assert ds is not None
        # closer must exist while inside context
        assert callable(getattr(ds, "_close", None))


def test_metek_dataset_has_close(metek_pro_gz_file):
    ds = open_dataset(metek_pro_gz_file, engine="metek", group="sweep_0")
    assert callable(getattr(ds, "_close", None))
    ds.close()


def test_open_metek_datatree(metek_pro_gz_file):
    # Define the kwargs to pass into the function
    kwargs = {
        "sweep": [0],  # Test with specific sweep
        "ray_dim": "auto",
        "site_as_coords": True,
    }

    # Call the function with an actual Metek file
    dtree = open_metek_datatree(metek_pro_gz_file, **kwargs)

    # Assertions
    assert isinstance(dtree, DataTree), "Expected a DataTree instance"
    subtree_paths = [n.path for n in dtree.subtree]
    assert "/" in subtree_paths, "Root group should be present in the DataTree"
    # optional_groups=False by default: metadata subgroups should NOT be present
    assert "radar_parameters" not in dtree.children
    assert "georeferencing_correction" not in dtree.children
    assert "radar_calibration" not in dtree.children

    # Verify that sweep group is attached correctly (e.g., "/sweep_0")
    sweep_groups = [key for key in dtree.match("sweep_*")]
    assert len(sweep_groups) == 1, "Expected one sweep group in the DataTree"
    sample_sweep = sweep_groups[0]

    # Check data variables in the sweep group
    assert (
        "corrected_reflectivity" in dtree[sample_sweep].variables.keys()
    ), "Expected 'corrected_reflectivity' variable in the sweep group"
    assert (
        "velocity" in dtree[sample_sweep].variables.keys()
    ), "Expected 'velocity' variable in the sweep group"
    np.testing.assert_allclose(dtree[sample_sweep]["reflectivity"].values[0], test_arr)

    # Station coords should be on root as coordinates, NOT on sweeps
    assert "latitude" in dtree.dataset.coords
    assert "longitude" in dtree.dataset.coords
    assert "altitude" in dtree.dataset.coords
    assert "latitude" not in dtree.dataset.data_vars

    # Validate attributes
    assert len(dtree.attrs) == 9


def test_open_metek_datatree_optional_groups(metek_pro_gz_file):
    """Test that optional_groups=True includes metadata subgroups."""
    dtree = open_metek_datatree(metek_pro_gz_file, optional_groups=True)
    assert "radar_parameters" in dtree.children
    assert "georeferencing_correction" in dtree.children
    assert "radar_calibration" in dtree.children


@pytest.mark.parametrize(
    "file_fixture", ["metek_ave_gz_file", "metek_pro_gz_file", "metek_raw_gz_file"]
)
def test_metek_sweep_metadata(file_fixture, request):
    # the single vertically pointing sweep carries the mandatory sweep
    # metadata (FM301 Table 301-7a), follow_mode and prt_mode are "not_set",
    # as for the other readers (#451)
    fname = request.getfixturevalue(file_fixture)
    with xr.open_dataset(fname, engine="metek") as ds:
        # lazily opened variables report the stored dtype
        # sweep_mode is str, not bytes (#660)
        assert ds["sweep_mode"].dtype.kind == "U"
        assert ds["sweep_number"].dtype.kind == "i"
        assert xradar.model.required_sweep_metadata_vars.issubset(ds.variables)
        assert ds["sweep_mode"].item() == "vertical_pointing"
        assert ds["sweep_number"].values == 0
        assert ds["sweep_fixed_angle"].values == 90.0
        assert ds["follow_mode"].values == "not_set"
        assert ds["prt_mode"].values == "not_set"


@pytest.mark.parametrize(
    "file_fixture, counts",
    [
        ("metek_ave_gz_file", ["percentage_valid_spectra"]),
        ("metek_pro_gz_file", ["percentage_valid_spectra"]),
        ("metek_raw_gz_file", ["number_valid_spectra", "total_number_spectra"]),
    ],
)
def test_metek_declared_dtypes(file_fixture, counts, request):
    # the integer variables were declared as float64 (#679)
    fname = request.getfixturevalue(file_fixture)
    with xr.open_dataset(fname, engine="metek") as ds:
        for name in ["spectrum_index", *counts]:
            assert ds[name].dtype == "int64", name
        # object arrays in the reader, declared as float64
        for name in ["azimuth", "elevation"]:
            assert ds[name].dtype == "float64", name
        for name in ds.variables:
            # azimuth/elevation are #673, sweep_mode is #660
            if name in ("azimuth", "elevation", "sweep_mode"):
                continue
            declared = ds[name].dtype
            assert ds[name].values.dtype == declared, name


@pytest.mark.parametrize("file_fixture", ["metek_ave_gz_file", "metek_pro_gz_file"])
def test_metek_percentage_valid_spectra(file_fixture, request):
    # the header's MDQ value, not the calibration constant before it (#689)
    fname = request.getfixturevalue(file_fixture)
    with xr.open_dataset(fname, engine="metek") as ds:
        np.testing.assert_array_equal(ds["percentage_valid_spectra"], 100)
    with metek.MRR2File(fname) as file:
        assert set(file.calibration_constant) == {1265000}


def test_metek_time_encoding(metek_pro_gz_file, tmp_path):
    # the units are the epoch, not derived from the first measurement (#464)
    dtree = metek.open_metek_datatree(metek_pro_gz_file)
    enc = dtree["sweep_0"]["time"].encoding
    assert enc["units"] == "seconds since 1970-01-01T00:00:00Z"
    assert enc["calendar"] == "proleptic_gregorian"
    path = tmp_path / "metek.nc"
    dtree.to_netcdf(path)
    with xr.open_datatree(path, decode_times=False) as raw:
        time = raw["sweep_0"]["time"]
        # xarray writes the zone as +00:00
        assert time.attrs["units"].startswith("seconds since 1970-01-01T00:00:00")
        assert time.attrs["calendar"] == "proleptic_gregorian"
        assert time.values[0] > 1e9


def test_metek_to_netcdf_roundtrip(metek_pro_gz_file, tmp_path):
    # time must not carry a "units" attribute, which blocks encoding (#453)
    dtree = metek.open_metek_datatree(metek_pro_gz_file)
    assert "units" not in dtree["sweep_0"]["time"].attrs
    path = tmp_path / "metek.nc"
    dtree.to_netcdf(path)
    with xr.open_datatree(path) as back:
        xr.testing.assert_equal(back["sweep_0"]["time"], dtree["sweep_0"]["time"])
        np.testing.assert_allclose(
            back["sweep_0"]["reflectivity"].values,
            dtree["sweep_0"]["reflectivity"].values,
        )
