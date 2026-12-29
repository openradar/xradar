#!/usr/bin/env python
# Copyright (c) 2022-2024, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""Tests for `xradar` util package."""

import datetime as dt
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
import xarray as xr

import xradar as xd
from xradar import io, model, util
from xradar.io.backends import common
from xradar.io.backends.common import (
    _build_groups_dict,
    _collect_attrs,
    _get_radar_calibration,
    _get_required_root_dataset,
    _get_subgroup,
    _same_value,
)


@pytest.fixture(
    params=[("PPI", "azimuth", "elevation"), ("RHI", "elevation", "azimuth")]
)
def sweep(request):
    return request.param


def test_get_primary_angle(sweep):
    ds = model.create_sweep_dataset(sweep=sweep[0])
    with pytest.raises(ValueError):
        util.get_primary_angle(ds)
    ds = ds.swap_dims({"time": sweep[1]})
    assert util.get_primary_angle(ds) == sweep[1]


def test_get_primary_angle_ignores_other_dimensions(sweep):
    # a dimension with a coordinate which is no angle, e.g. frequency, must not
    # be returned (#581)
    ds = model.create_sweep_dataset(sweep=sweep[0]).swap_dims({"time": sweep[1]})
    ds = ds.assign_coords(frequency=("frequency", [5.6e9]))
    assert "frequency" in ds.dims
    assert util.get_primary_angle(ds) == sweep[1]


@pytest.mark.parametrize("seed", ["0", "1", "2", "3", "4"])
def test_get_primary_angle_does_not_depend_on_the_hash_seed(seed):
    # the first of a set was returned: the order of strings follows the seed
    code = (
        "import numpy as np, xarray as xr\n"
        "from xradar import util\n"
        "ds = xr.Dataset(coords={'azimuth': ('azimuth', np.arange(0.5, 360.0)),"
        " 'range': ('range', np.arange(3.0)),"
        " 'frequency': ('frequency', [5.6e9])})\n"
        "print(util.get_primary_angle(ds))\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = seed
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "azimuth"


def test_get_primary_angle_errors():
    rng = ("range", np.arange(3.0))
    # no angle dimension
    with pytest.raises(ValueError, match="dimension"):
        util.get_primary_angle(xr.Dataset(coords={"range": rng}))
    # both angles
    both = xr.Dataset(
        coords={
            "range": rng,
            "azimuth": ("azimuth", np.arange(3.0)),
            "elevation": ("elevation", np.arange(2.0)),
        }
    )
    with pytest.raises(ValueError, match="both"):
        util.get_primary_angle(both)
    # no range dimension, not a sweep
    with pytest.raises(ValueError, match="range"):
        util.get_primary_angle(xr.Dataset(coords={"azimuth": ("azimuth", [1.0, 2.0])}))
    # an angle dimension without a coordinate
    no_coord = xr.Dataset({"DBZH": (("azimuth", "range"), np.zeros((3, 3)))})
    no_coord = no_coord.assign_coords(range=rng)
    with pytest.raises(ValueError, match="without a coordinate") as err:
        util.get_primary_angle(no_coord)
    # the message names the dimensions of the dataset
    assert "'azimuth': 3" in str(err.value)
    assert "'range': 3" in str(err.value)


def test_get_secondary_angle(sweep):
    ds = model.create_sweep_dataset(sweep=sweep[0])
    ds = ds.swap_dims({"time": sweep[1]})
    assert util.get_secondary_angle(ds) == sweep[2]


@pytest.mark.parametrize(
    "old, new",
    [
        ("get_first_angle", "get_primary_angle"),
        ("get_second_angle", "get_secondary_angle"),
    ],
)
def test_deprecated_angle_names(old, new):
    ds = model.create_sweep_dataset(sweep="PPI").swap_dims({"time": "azimuth"})
    with pytest.warns(FutureWarning, match=new) as record:
        assert getattr(util, old)(ds) == getattr(util, new)(ds)
    # the warning points at the caller
    assert record[0].filename == __file__


@pytest.mark.parametrize(
    "mode, angle",
    [
        ("azimuth_surveillance", "azimuth"),
        ("rhi", "elevation"),
        (b"manual_rhi", "elevation"),
    ],
)
@pytest.mark.parametrize("func", ["get_primary_angle", "get_secondary_angle"])
def test_angle_names_time_first(func, mode, angle):
    ds = model.create_sweep_dataset(sweep="PPI").assign(sweep_mode=mode)
    with pytest.raises(ValueError, match=f'"time": "{angle}"'):
        getattr(util, func)(ds)
    # without sweep_mode both swaps are named
    with pytest.raises(ValueError, match="for an RHI"):
        getattr(util, func)(ds.drop_vars("sweep_mode"))


def test_get_secondary_angle_missing():
    ds = model.create_sweep_dataset(sweep="PPI").swap_dims({"time": "azimuth"})
    with pytest.raises(ValueError, match="no ``elevation``"):
        util.get_secondary_angle(ds.drop_vars("elevation"))


def test_remove_duplicate_rays(gamic_file, closing):
    ds = closing(
        xr.open_dataset(gamic_file, group="sweep_7", engine="gamic", ray_dim="auto")
    )
    ds_out = util.remove_duplicate_rays(ds)
    assert ds.sizes["azimuth"] == 361
    assert ds_out.sizes["azimuth"] == 360


def test_reindex_angle(gamic_file, closing):
    ds = closing(
        xr.open_dataset(gamic_file, group="sweep_7", engine="gamic", ray_dim="auto")
    )
    ds_out = util.reindex_angle(
        ds, start_angle=0, stop_angle=360, angle_res=1.0, direction=1
    )
    assert ds_out.sizes["azimuth"] == 360
    np.testing.assert_array_equal(ds_out.azimuth.values, np.arange(0.5, 360, 1.0))


def _range_sweep(start, res, ngates):
    # range dtype follows the given start/res
    dtype = np.result_type(start, res)
    rng = (start + np.arange(ngates, dtype=dtype) * res).astype(dtype)
    data = np.arange(4 * ngates, dtype="float32").reshape(4, ngates)
    return xr.Dataset(
        {"DBZH": (("azimuth", "range"), data, {"_FillValue": np.float32(np.nan)})},
        coords={
            "azimuth": [45.0, 135.0, 225.0, 315.0],
            "range": ("range", rng, {"units": "meters"}),
        },
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reindex_range(dtype):
    # range coordinates of two sweeps differ by floating point jitter
    ds0 = _range_sweep(dtype(306.8817), dtype(59.9414), 10)
    ds1 = _range_sweep(dtype(306.9028), dtype(59.9414), 10)
    assert ds0.range.dtype == dtype
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(ds0.range, ds1.range)

    start, stop = ds0.range[0].item(), ds0.range[-1].item()
    res = ds0.range.diff("range").median().item()
    out0 = util.reindex_range(ds0, start, stop, res)
    out1 = util.reindex_range(ds1, start, stop, res)

    xr.testing.assert_equal(out0.range, out1.range)
    assert out0.sizes["range"] == 10
    assert out0.range.dtype == ds0.range.dtype
    assert out0.range.attrs["units"] == "meters"
    assert out0.range.attrs["spacing_is_constant"] == "true"
    np.testing.assert_array_equal(out0.DBZH.values, ds0.DBZH.values)
    np.testing.assert_array_equal(out1.DBZH.values, ds1.DBZH.values)

    # concatenation no longer creates an outer join along range
    combined = xr.concat([out0, out1], dim="volume_time")
    assert combined.sizes["range"] == 10
    assert not np.isnan(combined.DBZH).any()


def _full_sweep():
    """Full 360 degree PPI sweep: 600 azimuth samples 0.6 degrees apart,
    11 gates of 200 m starting at 100 m."""
    azimuth = np.arange(600) * 0.6 + 0.3
    rng = 100.0 + np.arange(11) * 200.0
    dbzh = np.arange(11, dtype="float32") * 10.0  # 0, 10, ..., 100 dBZ
    ds = xr.Dataset(
        {
            "DBZH": (
                ("azimuth", "range"),
                np.tile(dbzh, (600, 1)),
                {"units": "dBZ", "long_name": "Reflectivity"},
            )
        },
        coords={
            "azimuth": azimuth,
            "range": ("range", rng, {"units": "meters"}),
        },
    )
    ds["sweep_number"] = xr.DataArray(0)
    ds["sweep_mode"] = xr.DataArray("azimuth_surveillance")
    ds["sweep_fixed_angle"] = xr.DataArray(0.6)
    return ds


def _expected_dbzh(range_out, rng, lin, block_gates):
    """Average *lin* over blocks and interpolate like resample_coord does."""
    used = (lin.size // block_gates) * block_gates
    blocks = np.array(
        [lin[i : i + block_gates].mean() for i in range(0, used, block_gates)]
    )
    centers = rng[:used].reshape(-1, block_gates).mean(axis=1)
    values = np.interp(range_out, centers, blocks)  # clamped at both ends
    # np.interp clamps, resample_coord extrapolates along the end blocks
    slope_lo = (blocks[1] - blocks[0]) / (centers[1] - centers[0])
    slope_hi = (blocks[-1] - blocks[-2]) / (centers[-1] - centers[-2])
    values = np.where(
        range_out < centers[0],
        blocks[0] + (range_out - centers[0]) * slope_lo,
        values,
    )
    values = np.where(
        range_out > centers[-1],
        blocks[-1] + (range_out - centers[-1]) * slope_hi,
        values,
    )
    # clip to the measured block values
    values = np.clip(values, blocks.min(), blocks.max())
    return 10 * np.log10(values)


def test_resample_coord(tmp_path):
    # float32 coordinates as in the readers
    ds = _full_sweep()
    ds = ds.assign_coords(
        azimuth=ds.azimuth.astype("float32"), range=ds.range.astype("float32")
    )
    before = ds.DBZH.values.copy()
    # exact multiples: 1.2/0.6 = 2 rays, 1000/200 = 5 gates
    out = util.resample_coord(ds, 1.2, 1000.0)

    # 600 rays in blocks of 2, 11 gates in blocks of 5 (last gate trimmed)
    assert dict(out.sizes) == {"azimuth": 300, "range": 2}
    np.testing.assert_array_equal(out.range.values, [500.0, 1500.0])
    np.testing.assert_allclose(
        out.azimuth.values, ds.azimuth.values.reshape(-1, 2).mean(axis=1)
    )

    # DBZH averaged in linear space, block centres at the target gates
    lin = 10 ** (before[0].astype("float64") / 10)
    expected = _expected_dbzh(out.range.values, ds.range.values, lin, 5)
    np.testing.assert_allclose(out.DBZH.values, np.tile(expected, (300, 1)), rtol=1e-5)
    assert np.isfinite(out.DBZH.values).all()

    # attributes, dtype and metadata variables are kept
    assert out.DBZH.attrs == ds.DBZH.attrs
    assert out.DBZH.dtype == ds.DBZH.dtype
    for var in util.get_sweep_metadata_vars(ds):
        xr.testing.assert_identical(out[var], ds[var])

    # no exact multiples: 2 rays and 4 gates, grid from the first block
    # centre, the last target past the last block centre
    out = util.resample_coord(ds, 1.0, 700.0)
    assert dict(out.sizes) == {"azimuth": 360, "range": 3}
    np.testing.assert_array_equal(out.range.values, [400.0, 1100.0, 1800.0])
    np.testing.assert_allclose(out.azimuth.values, np.arange(0.6, 360, 1.0))

    # block centres 400, 1200 m interpolated and extrapolated onto 400,
    # 1100, 1800 m, clipped to the measured values
    lin = 10 ** (ds.DBZH.values[0].astype("float64") / 10)
    expected = _expected_dbzh(out.range.values, ds.range.values, lin, 4)
    np.testing.assert_allclose(out.DBZH.values, np.tile(expected, (360, 1)), rtol=1e-5)
    assert np.isfinite(out.DBZH.values).all()
    assert out.DBZH.values.min() >= ds.DBZH.values.min()
    assert out.DBZH.values.max() <= ds.DBZH.values.max()

    # no arguments and the current resolutions leave the sweep unchanged
    assert util.resample_coord(ds) is ds
    assert util.resample_coord(ds, 0.6, 200.0) is ds

    # one coordinate can be kept
    out = util.resample_coord(ds, range_res=1000.0)
    assert dict(out.sizes) == {"azimuth": 600, "range": 2}
    np.testing.assert_array_equal(out.azimuth.values, ds.azimuth.values)

    # non-positive resolutions are refused
    with pytest.raises(ValueError, match="must be positive"):
        util.resample_coord(ds, 0.0, 1000.0)

    # moments other than reflectivity are refused
    with pytest.raises(ValueError, match="DBZH_CLEAN"):
        util.resample_coord(ds.rename({"DBZH": "DBZH_CLEAN"}), 1.2, 1000.0)

    # a sweep with time as ray dimension is refused
    timed = ds.assign_coords(time=("azimuth", np.arange(600))).swap_dims(azimuth="time")
    with pytest.raises(ValueError, match="dimension is ``time``"):
        util.resample_coord(timed, 1.2, 1000.0)

    # the input sweep is unchanged
    np.testing.assert_array_equal(ds.DBZH.values, before)

    # keep_start=False on a nominal 1 degree scan starting at -0.5 puts
    # the grid on the origin pattern 1, 3, ... with interpolation
    start = _full_sweep().isel(azimuth=slice(0, 361))
    start = start.assign_coords(azimuth=np.arange(361) * 1.0 - 0.5)
    start.DBZH.values[:2] += 10.0  # rays -0.5 and 0.5 fill one 2 degree gate

    out = util.resample_coord(start, angle_res=2.0, keep_start=False)
    np.testing.assert_array_equal(out.azimuth.values, np.arange(180) * 2.0 + 1.0)
    expected = 10 * np.log10(
        (10 ** (start.DBZH.values[0, 0] / 10) + 10 ** (start.DBZH.values[2, 0] / 10))
        / 2
    )
    np.testing.assert_allclose(out.DBZH.values[0, 0], expected, rtol=1e-5)

    # the packing of the input is kept
    pack = _full_sweep()
    pack.DBZH.values[:, 6:8] = np.nan  # one block without echo
    pack.DBZH.encoding.update(
        {"dtype": "uint8", "scale_factor": 1.0, "add_offset": 0.0, "_FillValue": 255}
    )
    out = util.resample_coord(pack, 1.2, 400.0)
    assert out.DBZH.dtype == np.float32
    # the round trip has to cover echoed and missing gates
    assert np.isfinite(out.DBZH.values).any()
    assert np.isnan(out.DBZH.values).any()

    path = tmp_path / "resampled.nc"
    out.to_netcdf(path)
    raw = xr.open_dataset(path, decode_cf=False)
    assert raw.DBZH.dtype == np.uint8  # the packing of the input is used
    values = raw.DBZH.values
    assert values[values != 255].max() <= 254  # nothing left the packable range
    back = xr.open_dataset(path)
    assert np.array_equal(np.isnan(back.DBZH.values), np.isnan(out.DBZH.values))
    err = np.abs(back.DBZH.values - out.DBZH.values)
    assert np.nanmax(err) <= 0.5  # scale / 2


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_reindex_range_defaults_and_fill(dtype):
    ds = _range_sweep(dtype(250), dtype(500), 6)
    assert ds.range.dtype == dtype
    xr.testing.assert_equal(util.reindex_range(ds), ds)

    # extend grid beyond data: missing gates are filled with _FillValue
    out = util.reindex_range(ds, stop_range=250.0 + 7 * 500.0)
    assert out.sizes["range"] == 8
    assert out.range.dtype == dtype
    np.testing.assert_array_equal(out.DBZH.values[:, :6], ds.DBZH.values)
    assert np.isnan(out.DBZH.values[:, 6:]).all()


def test_extract_angle_parameters(gamic_file, closing):
    ds = closing(
        xr.open_dataset(gamic_file, group="sweep_7", engine="gamic", ray_dim="auto")
    )
    # the ray at 243.52 degrees is stored twice, it is not an excess ray
    angle_dict = util.extract_angle_parameters(ds)
    expected_dict = {
        "a1gate_idx": np.array(243),
        "a1gate_val": np.array(243.52020263671875),
        "angle_res": np.array(1.0),
        "angles_are_unique": False,
        "ascending": np.array(True),
        "direction": 1,
        "excess_rays": np.array(False),
        "expected_angle_span": 360,
        "expected_number_rays": 360,
        "primary_angle": "azimuth",
        "first_angle": "azimuth",
        "max_angle": np.array(359.5111083984375),
        "max_time": np.datetime64("2018-06-01T05:43:08.042000000"),
        "min_angle": np.array(0.52459716796875),
        "min_time": np.datetime64("2018-06-01T05:42:44.042000000"),
        "missing_rays": np.array(False),
        "secondary_angle": "elevation",
        "second_angle": "elevation",
        "start_angle": 0,
        "stop_angle": 360,
        "times_are_unique": True,
        "uniform_angle_spacing": False,
    }
    assert angle_dict == expected_dict

    # the time range and first ray don't depend on which duplicate comes first
    flipped = util.extract_angle_parameters(ds.sortby("azimuth", ascending=False))
    for key in ["min_time", "max_time", "a1gate_val", "excess_rays"]:
        assert flipped[key] == angle_dict[key], key


def _ppi(direction=1, **kwargs):
    ds = model.create_sweep_dataset(a1gate=0, direction=direction, **kwargs)
    ds = ds.swap_dims({"time": "azimuth"})
    return ds.assign_coords(sweep_mode="azimuth_surveillance")


@pytest.mark.parametrize("direction", [1, -1])
def test_extract_angle_parameters_direction(direction):
    # rays in time order, counter-clockwise azimuth falls from 359.5 to 0.5
    ds = _ppi(direction=direction)
    angle_dict = util.extract_angle_parameters(ds)
    assert angle_dict["direction"] == direction
    assert angle_dict["angle_res"] == 1.0
    assert angle_dict["expected_number_rays"] == 360
    assert not angle_dict["missing_rays"]
    assert not angle_dict["excess_rays"]

    out = util.reindex_angle(
        ds,
        angle_dict["start_angle"],
        angle_dict["stop_angle"],
        angle_dict["angle_res"],
        angle_dict["direction"],
    )
    np.testing.assert_array_equal(out.azimuth.values, ds.azimuth.values)


def test_extract_angle_parameters_descending_rhi():
    elevation = np.arange(0.5, 90, 1.0)
    rhi = model.create_sweep_dataset(sweep="RHI", elevation=elevation[::-1])
    rhi = rhi.swap_dims({"time": "elevation"}).assign_coords(sweep_mode="rhi")
    angle_dict = util.extract_angle_parameters(rhi)
    assert angle_dict["direction"] == -1
    assert angle_dict["angle_res"] == 1.0
    assert angle_dict["expected_number_rays"] == 90
    assert not angle_dict["missing_rays"]
    assert not angle_dict["excess_rays"]

    out = util.reindex_angle(
        rhi,
        angle_dict["start_angle"],
        angle_dict["stop_angle"],
        angle_dict["angle_res"],
        angle_dict["direction"],
    )
    np.testing.assert_array_equal(out.elevation.values, rhi.elevation.values)


def test_extract_angle_parameters_reversed_real_sweep(gamic_file, closing):
    # the GAMIC sweep turns clockwise, reversed it is a counter-clockwise sweep
    ds = closing(
        xr.open_dataset(gamic_file, group="sweep_7", engine="gamic", ray_dim="auto")
    )
    cw = util.remove_duplicate_rays(ds)
    ccw = cw.isel(azimuth=slice(None, None, -1))
    cw_dict = util.extract_angle_parameters(cw)
    ccw_dict = util.extract_angle_parameters(ccw)
    assert ccw_dict["direction"] == -1
    for key in [
        "angle_res",
        "expected_angle_span",
        "expected_number_rays",
        "missing_rays",
        "excess_rays",
    ]:
        assert ccw_dict[key] == cw_dict[key], key

    def reindex(sweep, p):
        return util.reindex_angle(
            sweep, p["start_angle"], p["stop_angle"], p["angle_res"], p["direction"]
        )

    cw_out = reindex(cw, cw_dict)
    ccw_out = reindex(ccw, ccw_dict)
    assert ccw_out.sizes["azimuth"] == 360
    xr.testing.assert_identical(ccw_out.isel(azimuth=slice(None, None, -1)), cw_out)


def test_reindex_angle_ignores_sign_of_angle_res():
    ds = _ppi(direction=-1)
    kwargs = dict(start_angle=360, stop_angle=0, direction=-1)
    neg = util.reindex_angle(ds, angle_res=-1.0, **kwargs)
    pos = util.reindex_angle(ds, angle_res=1.0, **kwargs)
    xr.testing.assert_identical(neg, pos)
    assert neg.sizes["azimuth"] == 360


def test_extract_angle_parameters_compares_ray_counts():
    # 514 rays of 0.7 degrees span 359.8 degrees: a full sweep, nothing missing
    ds = _ppi(azimuth=np.arange(0.35, 360, 0.7))
    angle_dict = util.extract_angle_parameters(ds)
    assert angle_dict["expected_number_rays"] == ds.sizes["azimuth"] == 514
    assert not angle_dict["missing_rays"]
    assert not angle_dict["excess_rays"]

    one_less = util.extract_angle_parameters(ds.isel(azimuth=slice(1, None)))
    assert one_less["missing_rays"]
    assert not one_less["excess_rays"]


def _with_duplicate_ray(ds, idx=100):
    dim = util.get_primary_angle(ds)
    return xr.concat(
        [ds.isel({dim: slice(None, idx + 1)}), ds.isel({dim: slice(idx, None)})], dim
    )


@pytest.mark.parametrize("direction", [1, -1])
def test_remove_duplicate_rays_keeps_ray_order(direction):
    # start 90 rays in, so the rays are not stored in angle order
    ds = _ppi(direction=direction).roll(azimuth=90, roll_coords=True)
    out = util.remove_duplicate_rays(_with_duplicate_ray(ds))
    xr.testing.assert_identical(out, ds)
    assert util.extract_angle_parameters(out)["direction"] == direction


@pytest.mark.parametrize("direction", [1, -1])
def test_extract_angle_parameters_removes_duplicate_rays(direction):
    ds = _ppi(direction=direction)
    angle_dict = util.extract_angle_parameters(_with_duplicate_ray(ds))
    expected = util.extract_angle_parameters(ds)
    # the copy has the same angle and time
    for key in ["angles_are_unique", "times_are_unique"]:
        assert expected.pop(key)
        assert not angle_dict.pop(key)
    assert angle_dict == expected


def test_extract_angle_parameters_counts_unique_rays():
    # one ray dropped and another stored twice: 360 rays, one missing
    ds = _with_duplicate_ray(_ppi().drop_isel(azimuth=50))
    assert ds.sizes["azimuth"] == 360
    angle_dict = util.extract_angle_parameters(ds)
    assert angle_dict["missing_rays"]
    assert not angle_dict["excess_rays"]


@pytest.mark.parametrize(
    "nan_rays",
    [
        pytest.param([10], id="one-nan-baseline"),
        pytest.param([10, 20], id="two-nan"),
        pytest.param([10, 20, 30], id="three-nan"),
    ],
)
def test_nan_angles_are_not_duplicate_rays(nan_rays):
    ds = _ppi()
    azimuth = ds.azimuth.values.copy()
    azimuth[nan_rays] = np.nan
    ds = ds.assign_coords(azimuth=azimuth)
    assert util.remove_duplicate_rays(ds).sizes["azimuth"] == 360
    angle_dict = util.extract_angle_parameters(ds)
    assert angle_dict["angles_are_unique"]
    assert not angle_dict["missing_rays"]
    assert not angle_dict["excess_rays"]


@pytest.mark.parametrize("direction", [1, -1])
def test_reindex_angle_removes_duplicate_rays(gamic_file, closing, direction):
    # sweep_7 holds 361 rays, the ray at 243.52 degrees is stored twice
    ds = closing(
        xr.open_dataset(gamic_file, group="sweep_7", engine="gamic", ray_dim="auto")
    )
    ds = ds.isel(azimuth=slice(None, None, direction))
    assert ds.sizes["azimuth"] == 361
    angle_dict = util.extract_angle_parameters(ds)
    kwargs = {
        k: angle_dict[k]
        for k in ["start_angle", "stop_angle", "angle_res", "direction"]
    }
    out = util.reindex_angle(ds, **kwargs)
    assert out.sizes["azimuth"] == 360
    # the first of the two rays is kept
    first = np.flatnonzero(np.isclose(ds.azimuth.values, 243.52))[0]
    xr.testing.assert_equal(
        out.DBZH.sel(azimuth=243.5).drop_vars(["azimuth", "time"]),
        ds.DBZH.isel(azimuth=first).drop_vars(["azimuth", "time"]),
    )


def _sector(azimuth, mode="sector"):
    # rays in time order as given
    ds = _ppi(azimuth=np.asarray(azimuth, dtype="float64"))
    return ds.assign_coords(sweep_mode=mode)


def _limits(angle_dict):
    keys = ["start_angle", "stop_angle", "angle_res", "direction"]
    return [angle_dict[k] for k in keys]


@pytest.mark.parametrize("mode", ["sector", "manual_ppi"])
@pytest.mark.parametrize("direction", [1, -1])
def test_extract_angle_parameters_sector(mode, direction):
    # 90 rays from 30 to 120 degrees
    ds = _sector(np.arange(30.5, 120, 1.0)[::direction], mode)
    angle_dict = util.extract_angle_parameters(ds)
    assert angle_dict["direction"] == direction
    assert angle_dict["angle_res"] == 1.0
    assert [angle_dict["start_angle"], angle_dict["stop_angle"]] == [30, 120][
        ::direction
    ]
    assert angle_dict["expected_number_rays"] == 90
    assert not angle_dict["missing_rays"]
    assert not angle_dict["excess_rays"]

    out = util.reindex_angle(ds, *_limits(angle_dict))
    np.testing.assert_array_equal(out.azimuth.values, ds.azimuth.values)
    np.testing.assert_array_equal(out.time.values, ds.time.values)


@pytest.mark.parametrize("stored", ["reversed", "rolled", "sorted"])
def test_extract_angle_parameters_sector_follows_time(stored):
    # counter-clockwise in time, whatever the order of the rays in the dataset
    ds = _sector(np.arange(119.5, 30, -1.0))
    other = {
        "reversed": ds.isel(azimuth=slice(None, None, -1)),
        "rolled": ds.roll(azimuth=40, roll_coords=True),
        "sorted": ds.sortby("azimuth"),
    }[stored]
    expected = util.extract_angle_parameters(ds)
    assert _limits(expected) == [120, 30, 1.0, -1]
    assert _limits(util.extract_angle_parameters(other)) == _limits(expected)


def test_extract_angle_parameters_sector_antenna_turns_around():
    # the antenna moves back from 60 to 30 degrees, then scans the sector to 120
    azimuth = np.r_[np.arange(59.5, 30, -1.0), np.arange(30.5, 120, 1.0)]
    angle_dict = util.extract_angle_parameters(_sector(azimuth))
    assert _limits(angle_dict) == [30, 120, 1.0, 1]
    assert angle_dict["ascending"]
    assert angle_dict["expected_number_rays"] == 90


def test_extract_angle_parameters_sector_leaves_out_antenna_transition():
    # the antenna moves from 200 down to 30 degrees, then scans the sector to 60,
    # stored first, the transition rays are kept as duplicates of the scan rays
    azimuth = np.r_[np.arange(199.5, 30, -1.0), np.arange(30.5, 60, 1.0)]
    ds = _sector(azimuth)
    transition = (np.arange(azimuth.size) < 170).astype("int8")
    ds = ds.assign(antenna_transition=("azimuth", transition))
    angle_dict = util.extract_angle_parameters(ds)
    assert _limits(angle_dict) == [30, 60, 1.0, 1]
    assert angle_dict["expected_number_rays"] == 30


@pytest.mark.parametrize("dropped", [None, 100, 0])
def test_extract_angle_parameters_full_circle_sector(dropped):
    # the antenna starts at 180 degrees, ray 0 is the first measured one
    ds = _ppi(azimuth=np.r_[np.arange(180.5, 360), np.arange(0.5, 180)])
    if dropped is not None:
        ds = ds.drop_isel(azimuth=dropped)
    sector = util.extract_angle_parameters(ds.assign_coords(sweep_mode="sector"))
    assert sector == util.extract_angle_parameters(ds)
    assert _limits(sector) == [0, 360, 1.0, 1]
    assert sector["missing_rays"] == (dropped is not None)


def test_extract_angle_parameters_sector_edges():
    # rays on multiples of angle_res
    angle_dict = util.extract_angle_parameters(_sector(np.arange(7, 107) / 10))
    assert _limits(angle_dict) == [0.7, 10.7, 0.1, 1]
    assert angle_dict["expected_number_rays"] == 100


@pytest.mark.parametrize(
    "timed",
    [np.arange(300) > 0, np.arange(300) < 2, np.arange(300) < 100],
    ids=["first-untimed", "two-timed", "first-100-timed"],
)
def test_extract_angle_parameters_sector_leaves_out_rays_without_time(timed):
    ds = _sector(np.arange(0.5, 300, 1.0))
    ds = ds.assign_coords(time=ds.time.where(timed))
    angle_dict = util.extract_angle_parameters(ds)
    edges = np.flatnonzero(timed)[[0, -1]]
    assert _limits(angle_dict) == [float(edges[0]), float(edges[1] + 1), 1.0, 1]


@pytest.mark.parametrize("stop", [330, 360])
def test_extract_angle_parameters_sector_after_reindex_angle(stop):
    # the cells reindex_angle adds have no time and don't move the limits, also
    # when they fill the circle
    ds = _sector(np.arange(30.5, 300, 1.0))
    out = util.reindex_angle(ds, 0, stop, 1.0, 1)
    assert out.time.isnull().sum() == stop - 270
    assert _limits(util.extract_angle_parameters(out)) == [30, 300, 1.0, 1]


def test_extract_angle_parameters_sector_needs_two_measured_rays():
    ds = _sector(np.arange(30.5, 120, 1.0))
    ds = ds.assign_coords(time=ds.time.where(np.arange(90) == 0))
    with pytest.raises(ValueError, match="two measured rays"):
        util.extract_angle_parameters(ds)


def test_extract_angle_parameters_manual_rhi():
    elevation = np.arange(2.25, 20, 0.5)
    rhi = model.create_sweep_dataset(sweep="RHI", elevation=elevation)
    rhi = rhi.swap_dims({"time": "elevation"}).assign_coords(sweep_mode="manual_rhi")
    angle_dict = util.extract_angle_parameters(rhi)
    assert _limits(angle_dict) == [2.0, 20.0, 0.5, 1]
    assert angle_dict["expected_number_rays"] == 36

    with pytest.raises(ValueError, match="swap_dims"):
        util.extract_angle_parameters(_sector(elevation, mode="manual_rhi"))


@pytest.mark.parametrize(
    "azimuth, match",
    [
        (np.r_[np.arange(330.5, 360), np.arange(0.5, 30)], "across north"),
        (np.arange(-169.5, -100), "outside 0 to 360"),
        (np.full(10, 45.0), "two measured rays"),
    ],
    ids=["across-north", "negative", "one-angle"],
)
def test_extract_angle_parameters_sector_raises(azimuth, match):
    with pytest.raises(ValueError, match=match):
        util.extract_angle_parameters(_sector(azimuth))


@pytest.mark.parametrize("mode", ["vertical_pointing", b"azimuth_surveillance"])
def test_extract_angle_parameters_unknown_sweep_mode(mode):
    # bytes are not decoded (#554)
    ds = _ppi().assign_coords(sweep_mode=mode)
    with pytest.raises(ValueError, match="sweep_mode"):
        util.extract_angle_parameters(ds)


@pytest.mark.parametrize(
    "name, start, stop",
    [
        ("cfrad.20211011_201557.188_to_20211011_201617.720_DOW8_PPI.nc", 34.0, 326.5),
        ("cfrad.20211011_201711.345_to_20211011_201732.860_DOW8_PPI.nc", 33.5, 326.5),
        ("cfrad.20211011_202304.515_to_20211011_202326.412_DOW8_PPI.nc", 33.5, 326.5),
    ],
    ids=["across-north-transition", "turning-transition", "elevation-transition"],
)
def test_extract_angle_parameters_real_sector(file_store, closing, name, start, stop):
    # DOW8 sector scans from 34 to 326 degrees, clockwise; the antenna_transition
    # rays before them move across north, back from 146 degrees, or down from 62
    # degrees elevation
    ds = closing(
        xr.open_dataset(file_store.fetch(name), engine="cfradial1", group="sweep_0")
    )
    assert ds.sweep_mode == "sector"
    angle_dict = util.extract_angle_parameters(ds)
    assert _limits(angle_dict) == [start, stop, 0.5, 1]
    expected = round((stop - start) / 0.5)
    assert angle_dict["expected_number_rays"] == expected

    out = util.reindex_angle(ds, *_limits(angle_dict))
    assert out.sizes["azimuth"] == expected
    assert out.time.notnull().all()

    # the first scan ray comes first in all modes (#592)
    flagged = ds.antenna_transition.values == 1
    full = util.extract_angle_parameters(
        ds.assign_coords(sweep_mode="azimuth_surveillance")
    )
    for params in [angle_dict, full]:
        assert params["a1gate_idx"] == 0
        assert params["min_time"] == ds.time.values[~flagged].min()

    # no cell holds a transition ray, also where the scan has no rays
    out = util.reindex_angle(ds, 0, 360, 0.5, 1)
    assert not np.isin(out.time.values, ds.time.values[flagged]).any()
    np.testing.assert_allclose(out.elevation, ds.sweep_fixed_angle, atol=0.2)


def test_reindex_angle_real_rhi_leaves_out_antenna_transition(file_store, closing):
    # DOW8 RHI from 2 to 70 degrees, the transition rays before it start at 0
    name = "cfrad.20211011_223602.712_to_20211011_223612.091_DOW8_RHI.nc"
    ds = closing(
        xr.open_dataset(file_store.fetch(name), engine="cfradial1", group="sweep_0")
    )
    angle_dict = util.extract_angle_parameters(ds)
    assert _limits(angle_dict) == [2, 70, 0.5, 1]
    assert [angle_dict["min_angle"], angle_dict["a1gate_val"]] == [2.5, 2.5]
    assert angle_dict["angles_are_unique"]
    out = util.reindex_angle(ds, 0, 70, 0.5, 1)
    flagged = ds.time.values[ds.antenna_transition.values == 1]
    assert not np.isin(out.time.values, flagged).any()
    np.testing.assert_allclose(out.azimuth, ds.sweep_fixed_angle, atol=0.2)


def test_reindex_angle_hpl_rhi_keeps_rays(hpl_file1, closing):
    # every ray of an RHI changes elevation, none is a transition ray (#594)
    ds = closing(xr.open_dataset(hpl_file1, engine="hpl", group="sweep_0"))
    assert ds.sweep_mode == "rhi" and "elevation" in ds.dims
    out = util.reindex_angle(ds, *_limits(util.extract_angle_parameters(ds)))
    assert out.sizes["elevation"] == 360
    assert out.time.notnull().all()


@pytest.mark.parametrize("stacked", [False, True], ids=["all-flagged", "stacked"])
def test_antenna_transition_not_used(stacked):
    # all rays flagged, or a flag per volume of a stack: same as without the flag
    ds = _ppi(azimuth=np.r_[np.arange(0.5, 360), 10.5])
    flag = xr.DataArray(np.ones(361, dtype="int8"), dims="azimuth")
    if stacked:
        flag = xr.concat([flag, flag * 0], "volume_time")
    flagged = ds.assign(antenna_transition=flag)
    assert util.extract_angle_parameters(flagged) == util.extract_angle_parameters(ds)
    grid = dict(start_angle=0, stop_angle=360, angle_res=1.0, direction=1)
    for func in [
        util.remove_duplicate_rays,
        lambda x: util.reindex_angle(x, **grid),
        lambda x: x.xradar.reindex_angle(**grid),
    ]:
        out = func(flagged).drop_vars("antenna_transition")
        xr.testing.assert_identical(out, func(ds))


def test_remove_duplicate_rays_keeps_scan_ray():
    # stored first, the transition rays pass 10.5 to 19.5 degrees, where the scan
    # has rays too, and 200.75 degrees, where it has none
    azimuth = np.r_[np.arange(10.5, 20), 200.75, np.arange(0.5, 360)]
    flagged = np.arange(azimuth.size) < 11
    ds = _ppi(azimuth=azimuth).assign(antenna_transition=("azimuth", flagged))
    out = util.remove_duplicate_rays(ds)
    xr.testing.assert_identical(out, ds.isel(azimuth=slice(10, None)))


@pytest.mark.parametrize("low", [-0.25, -0.1, 0])
@pytest.mark.parametrize("high", [0.25, 0.1, 0])
def test_extract_angle_parameters2(low, high):
    seed = 12345
    rng = np.random.default_rng(seed)
    noise = rng.uniform(low=low, high=high, size=360)
    azimuth = np.arange(0.5, 360.0, 1.0) + noise
    ds = model.create_sweep_dataset(a1gate=0, direction=1, azimuth=azimuth)
    ds = ds.swap_dims({"time": "azimuth"})
    ds = ds.sortby("azimuth")
    ds = ds.assign_coords(sweep_mode="azimuth_surveillance")

    # remove block of rays
    ds_in = xr.concat(
        [
            ds.isel(azimuth=slice(None, 100)),
            ds.isel(azimuth=slice(110, None)),
        ],
        "azimuth",
        data_vars="minimal",
    )
    angle_dict = util.extract_angle_parameters(ds_in)
    expected_dict = {
        "primary_angle": "azimuth",
        "first_angle": "azimuth",
        "secondary_angle": "elevation",
        "second_angle": "elevation",
        "min_angle": np.array(0.36366801123358483),
        "max_angle": np.array(359.6511639563352),
        "min_time": np.datetime64("2022-08-27T10:00:00.000000000"),
        "max_time": np.datetime64("2022-08-27T10:01:29.750000000"),
        "angles_are_unique": True,
        "times_are_unique": True,
        "a1gate_idx": np.array(0),
        "a1gate_val": np.array(0.36366801123358483),
        "uniform_angle_spacing": False,
        "ascending": np.array(True),
        "direction": 1,
        "angle_res": np.array(1.0),
        "start_angle": 0,
        "stop_angle": 360,
        "expected_angle_span": 360,
        "missing_rays": True,
        "excess_rays": False,
        "expected_number_rays": 360,
    }
    expected = {
        (0.25, -0.25): {
            "min_angle": np.array(0.36366801123358483),
            "max_angle": np.array(359.6511639563352),
            "a1gate_val": np.array(0.36366801123358483),
        },
        (0.25, -0.1): {
            "min_angle": np.array(0.4795676078635094),
            "max_angle": np.array(359.6808147694347),
            "a1gate_val": np.array(0.4795676078635094),
        },
        (0.25, 0.0): {
            "min_angle": np.array(0.5568340056167924),
            "max_angle": np.array(359.70058197816763),
            "a1gate_val": np.array(0.5568340056167924),
        },
        (0.1, -0.25): {
            "min_angle": np.array(0.32956760786350936),
            "max_angle": np.array(359.53081476943464),
            "a1gate_val": np.array(0.32956760786350936),
        },
        (0.1, -0.1): {
            "min_angle": np.array(0.4454672044934339),
            "max_angle": np.array(359.5604655825341),
            "a1gate_val": np.array(0.4454672044934339),
        },
        (0.1, 0.0): {
            "min_angle": np.array(0.5227336022467169),
            "max_angle": np.array(359.58023279126706),
            "a1gate_val": np.array(0.5227336022467169),
        },
        (0.0, -0.25): {
            "min_angle": np.array(0.3068340056167924),
            "max_angle": np.array(359.45058197816763),
            "a1gate_val": np.array(0.3068340056167924),
        },
        (0.0, -0.1): {
            "min_angle": np.array(0.42273360224671697),
            "max_angle": np.array(359.48023279126704),
            "a1gate_val": np.array(0.42273360224671697),
        },
        (0.0, 0.0): {
            "min_angle": np.array(0.5),
            "max_angle": np.array(359.5),
            "a1gate_val": np.array(0.5),
        },
    }
    for k in angle_dict:
        if k in ["min_angle", "max_angle", "a1gate_val"]:
            assert angle_dict[k] == expected[(high, low)][k]
            continue
        assert angle_dict[k] == expected_dict[k]


def test_ipol_time(gamic_file, closing):
    ds = closing(
        xr.open_dataset(gamic_file, group="sweep_7", engine="gamic", ray_dim="auto")
    )

    # remove block of rays (100-150)
    ds_in = xr.concat(
        [
            ds.isel(azimuth=slice(None, 100)),
            ds.isel(azimuth=slice(150, None)),
        ],
        "azimuth",
        data_vars="minimal",
    )

    # fix sweep and interpolate times
    ds_out = util.remove_duplicate_rays(ds_in)
    ds_out = util.reindex_angle(
        ds_out, start_angle=0, stop_angle=360, angle_res=1.0, direction=1
    )
    ds_out = util.ipol_time(ds_out)

    # extract times and compare
    time_in = util.remove_duplicate_rays(ds).time.astype(int)
    time_out = ds_out.time.astype(int)
    xr.testing.assert_allclose(
        time_out.drop_vars(time_out.coords), time_in.drop_vars(time_in.coords)
    )


@pytest.mark.parametrize("missing", [0, 1, 2, 10, 50])
@pytest.mark.parametrize("a1gate", [0, 1, 2, 179, 180, 181, 357, 358, 359])
@pytest.mark.parametrize("rot", ["cw", "ccw"])
def test_ipol_time2(missing, a1gate, rot):
    # prepare Dataset with one NaT in between
    if rot == "cw":
        start_ang, stop_ang = 0, 360
        direction = 1
    else:
        start_ang, stop_ang = 360, 0
        direction = -1

    ds = model.create_sweep_dataset(
        a1gate=a1gate, direction=direction, start_ang=start_ang, stop_ang=stop_ang
    )
    ds = ds.swap_dims({"time": "azimuth"})
    ds = ds.sortby("azimuth")
    ds_in = xr.concat(
        [
            ds.isel(azimuth=slice(missing, 180 - missing)),
            ds.isel(azimuth=slice(180 + missing, 360 - missing)),
        ],
        "azimuth",
        data_vars="minimal",
    )

    ds_out = util.remove_duplicate_rays(ds_in)
    ds_out = util.reindex_angle(
        ds_out,
        start_angle=start_ang,
        stop_angle=stop_ang,
        angle_res=1.0,
        direction=direction,
        method="nearest",
    )
    dsx = ds_out.copy(deep=True)
    dsy = dsx.pipe(util.ipol_time, a1gate_idx=a1gate, direction=direction)
    # see if all time values were reconstructed
    xr.testing.assert_equal(ds, dsy)

    # check emit warning
    if a1gate in [179, 180, 181] and missing and direction == 1:
        with pytest.warns(
            UserWarning, match="Rays might miss on beginning and/or end of sweep."
        ):
            dsx.pipe(util.ipol_time, direction=direction)


@pytest.mark.parametrize("a1gate", [None, 5])
def test_ipol_time_single_time(a1gate):
    # one time has no rate to interpolate with, all rays get it (#675)
    ds = model.create_sweep_dataset().swap_dims({"time": "azimuth"})
    time = ds.time[5].values
    ds["time"] = ds.time.where(ds.time == time)
    out = util.ipol_time(ds, a1gate_idx=a1gate)
    assert out.time.dtype == ds.time.dtype
    assert (out.time == time).all()
    # two times still give a rate: the rays in between are interpolated
    ds = model.create_sweep_dataset().swap_dims({"time": "azimuth"})
    ds["time"] = ds.time.where(ds.azimuth.isin(ds.azimuth[[5, 6]]))
    out = util.ipol_time(ds, a1gate_idx=a1gate)
    assert not out.time.isnull().any()
    assert len(np.unique(out.time)) > 2


def test_get_sweep_keys(cfradial1_sgp_file, closing):
    # Test finding sweep keys
    dtree = closing(io.open_cfradial1_datatree(cfradial1_sgp_file))
    # set a fake group
    dtree["sneep_1"] = dtree["sweep_1"]
    keys = util.get_sweep_keys(dtree)
    assert keys == [
        "sweep_0",
        "sweep_1",
        "sweep_2",
        "sweep_3",
        "sweep_4",
        "sweep_5",
    ]


def test_apply_to_sweeps(cfradial1_sgp_file, closing):
    # Open the radar file into a DataTree object
    dtree = closing(io.open_cfradial1_datatree(cfradial1_sgp_file))

    # Define a simple function to test with apply_to_sweeps
    def dummy_function(ds):
        """A dummy function that adds a constant field to the dataset."""
        ds["dummy_field"] = (
            ds["reflectivity_horizontal"] * 0
        )  # Adding a field with all zeros
        ds["dummy_field"].attrs = {"units": "dBZ", "long_name": "Dummy Field"}
        return ds

    # Apply the dummy function to all sweeps using apply_to_sweeps
    modified_dtree = util.apply_to_sweeps(dtree, dummy_function)

    # Verify that the dummy field has been added to each sweep
    sweep_keys = util.get_sweep_keys(modified_dtree)
    for key in sweep_keys:
        assert (
            "dummy_field" in modified_dtree[key].data_vars
        ), f"dummy_field not found in {key}"
        assert modified_dtree[key]["dummy_field"].attrs["units"] == "dBZ"
        assert modified_dtree[key]["dummy_field"].attrs["long_name"] == "Dummy Field"

    # Check that the original data has not been modified
    assert (
        "dummy_field" not in dtree["/"].data_vars
    ), "dummy_field should not be in the root node"

    # Test that an exception is raised when a function that causes an error is applied
    with pytest.raises(ValueError, match="This is an intentional error"):

        def error_function(ds):
            raise ValueError("This is an intentional error")

        util.apply_to_sweeps(dtree, error_function)


def test_apply_to_sweeps_inherit_false(cfradial1_sgp_file, closing):
    """inherit=False prevents root coords from leaking onto sweeps."""
    dtree = closing(io.open_cfradial1_datatree(cfradial1_sgp_file))
    root_coords = {"latitude", "longitude", "altitude"}

    def identity(ds):
        return ds

    # Default (inherit="all_coords"): root coords appear on sweeps
    result_default = util.apply_to_sweeps(dtree, identity)
    sweep_ds = result_default["sweep_0"].to_dataset(inherit=False)
    inherited = root_coords & set(sweep_ds.coords)
    assert inherited, "Default should inherit root coords"

    # inherit=False: root coords stay on root only
    result_no_inherit = util.apply_to_sweeps(dtree, identity, inherit=False)
    sweep_ds = result_no_inherit["sweep_0"].to_dataset(inherit=False)
    leaked = root_coords & (set(sweep_ds.coords) | set(sweep_ds.data_vars))
    assert not leaked, f"inherit=False should not leak root coords: {leaked}"


def test_apply_to_sweeps_inherit_via_map_over_sweeps(cfradial1_sgp_file, closing):
    """inherit parameter works through map_over_sweeps accessor."""
    dtree = closing(io.open_cfradial1_datatree(cfradial1_sgp_file))
    root_coords = {"latitude", "longitude", "altitude"}

    result = dtree.xradar.map_over_sweeps(lambda ds: ds, inherit=False)
    sweep_ds = result["sweep_0"].to_dataset(inherit=False)
    leaked = root_coords & (set(sweep_ds.coords) | set(sweep_ds.data_vars))
    assert not leaked, f"inherit=False via accessor should not leak: {leaked}"


def test_apply_to_volume(cfradial1_sgp_file, closing):
    # Open the radar file into a DataTree object
    dtree = closing(io.open_cfradial1_datatree(cfradial1_sgp_file))

    # Define a simple function to test with apply_to_volume
    def dummy_function(ds):
        """A dummy function that adds a constant field to the dataset."""
        ds["dummy_field"] = (
            ds["reflectivity_horizontal"] * 0
        )  # Adding a field with all zeros
        ds["dummy_field"].attrs = {"units": "dBZ", "long_name": "Dummy Field"}
        return ds

    # Apply the dummy function to all sweeps using apply_to_volume
    modified_dtree = util.apply_to_volume(dtree, dummy_function)

    # Verify that the modified_dtree is an instance of DataTree
    assert isinstance(
        modified_dtree, xr.DataTree
    ), "The result should be a DataTree instance."

    # Verify that the dummy field has been added to each sweep
    sweep_keys = util.get_sweep_keys(modified_dtree)
    for key in sweep_keys:
        assert (
            "dummy_field" in modified_dtree[key].data_vars
        ), f"dummy_field not found in {key}"
        assert modified_dtree[key]["dummy_field"].attrs["units"] == "dBZ"
        assert modified_dtree[key]["dummy_field"].attrs["long_name"] == "Dummy Field"

    # Check that the original DataTree (dtree) has not been modified
    original_sweep_keys = util.get_sweep_keys(dtree)
    for key in original_sweep_keys:
        assert (
            "dummy_field" not in dtree[key].data_vars
        ), f"dummy_field should not be in the original DataTree at {key}"

    # Test edge case: Apply a function that modifies only certain sweeps
    def selective_function(ds):
        """Only modifies sweeps with a specific condition."""
        if "reflectivity_horizontal" in ds:
            ds["selective_field"] = ds["reflectivity_horizontal"] * 1
        return ds

    # Apply the selective function to all sweeps using apply_to_volume
    selectively_modified_dtree = util.apply_to_volume(dtree, selective_function)

    # Verify that the selective field was added only where the condition was met
    for key in sweep_keys:
        if "reflectivity_horizontal" in modified_dtree[key].data_vars:
            assert (
                "selective_field" in selectively_modified_dtree[key].data_vars
            ), f"selective_field not found in {key} where it should have been added."
        else:
            assert (
                "selective_field" not in selectively_modified_dtree[key].data_vars
            ), f"selective_field should not be present in {key}"

    # Test that an exception is raised when a function that causes an error is applied
    with pytest.raises(ValueError, match="This is an intentional error"):

        def error_function(ds):
            raise ValueError("This is an intentional error")

        util.apply_to_volume(dtree, error_function)


def test_map_over_sweeps_decorator_dummy_function(cfradial1_sgp_file, closing):
    """
    Test applying a dummy function to all sweep nodes using the map_over_sweeps decorator.
    """
    # Open the radar file into a DataTree object
    dtree = closing(xd.io.open_cfradial1_datatree(cfradial1_sgp_file))

    # Use the decorator on the dummy function
    @xd.map_over_sweeps
    def dummy_function(ds, refl="none"):
        ds = ds.assign(
            dummy_field=ds["reflectivity_horizontal"] * 0
        )  # Field with zeros
        ds["dummy_field"].attrs = {
            "unit": "dBZ",
            "long_name": "Dummy Field",
            "test": refl,
        }
        return ds

    # Apply using pipe and decorator
    dtree_modified = dtree.pipe(dummy_function, refl="test")

    # Check that the new field exists in sweep_0 and has the correct attributes
    sweep_0 = dtree_modified["sweep_0"]
    assert "dummy_field" in sweep_0.data_vars
    assert sweep_0.dummy_field.attrs["unit"] == "dBZ"
    assert sweep_0.dummy_field.attrs["long_name"] == "Dummy Field"
    assert sweep_0.dummy_field.attrs["test"] == "test"

    # Ensure all non-NaN values are 0 (accounting for -0.0 and NaN values)
    non_nan_values = np.nan_to_num(
        sweep_0.dummy_field.values
    )  # Convert NaNs to zero for comparison
    assert np.all(np.isclose(non_nan_values, 0))


def test_get_required_root_dataset(file_store):

    filename = file_store.fetch("cor-main131125105503.RAW2049")
    sweeps = [f"sweep_{i}" for i in range(10)]
    ls_ds = [xr.open_dataset(filename, engine="iris", group=sweep) for sweep in sweeps]
    root = _get_required_root_dataset(ls_ds, optional=True)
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
    assert len(root.variables) == 10
    assert root.variables["time_coverage_start"] == "2013-11-25T10:55:04Z"
    assert root.variables["time_coverage_end"] == "2013-11-25T10:59:24Z"
    np.testing.assert_equal(
        root.variables["sweep_fixed_angle"].values, np.array(elevations)
    )
    assert len(list(root.attrs.keys())) == 10
    assert root.attrs["instrument_name"] == "Corozal, Radar"
    assert root.attrs["scan_name"] == "SURV_HV_300"
    assert root.attrs["comment"] == "AEROCIVIL OPERATIONAL DUAL POLE SCAN"


def test_get_radar_calibration(file_store, closing):
    filename = file_store.fetch("DWD-Vol-2_99999_20180601054047_00.h5")
    sweeps = [f"sweep_{i}" for i in range(10)]
    ls_ds = [
        closing(xr.open_dataset(filename, engine="gamic", group=sweep))
        for sweep in sweeps
    ]
    # the noise power of the last scan differs from the others: it is left out
    with pytest.warns(UserWarning, match=r"differ between the sweeps \(noise_power_h"):
        subgroup = _get_radar_calibration(ls_ds, model.radar_calibration_subgroup)
    assert len(subgroup.variables) == 4
    assert "noise_power_h" not in subgroup
    # (the GAMIC reader gives strings or numbers, under the GAMIC or the model names)
    assert float(subgroup["rx_loss_h"]) == 3.0
    assert {float(v) for k, v in subgroup.items() if "gain" in k} == {43.0}
    # the sweeps before the last one agree
    subgroup = _get_radar_calibration(ls_ds[:9], model.radar_calibration_subgroup)
    assert float(subgroup["noise_power_h"]) == -3.8298


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        (43.0, 43.0, True),
        (43.0, 44.0, False),
        (np.nan, np.nan, True),
        (np.array([1.0, np.nan]), np.array([1.0, np.nan]), True),
        (np.array([1.0, 2.0]), np.array([1.0, 3.0]), False),
        ("GAMIC", "GAMIC", True),
        ("GAMIC", "other", False),
        (b"a", b"a", True),
        # np.array_equal(..., equal_nan=True) raises for strings, and a == b of
        # arrays is elementwise
        (np.array(["a", "b"]), np.array(["a", "b"]), True),
        (np.array(["a", "b"]), np.array(["a", "c"]), False),
    ],
)
def test_same_value(a, b, same):
    assert _same_value(a, b) is same


def test_collect_attrs():
    names = {"a": None, "b": None, "c": None}
    first = xr.Dataset(attrs={"a": 1.0, "other": 5.0})
    second = xr.Dataset(attrs={"a": 2.0, "b": 3.0, "c": 4.0})
    third = xr.Dataset(attrs={"b": 3.0, "c": 5.0})
    values, differing = _collect_attrs([first, second, third], names)
    # the first sweep which has a name gives the value (b, c are not in the
    # first), names of other attributes are not collected
    assert values == {"a": 1.0, "b": 3.0, "c": 4.0}
    # the sweeps disagree about a and c, not about b
    assert differing == ["a", "c"]
    assert _collect_attrs([], names) == ({}, [])


def test_get_radar_calibration_of_sweeps_with_different_names():
    names = model.radar_calibration_subgroup
    first = xr.Dataset(attrs={"antenna_gain_h": 43.0})
    second = xr.Dataset(attrs={"antenna_gain_h": 43.0, "radar_constant_h": 70.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        calib = _get_radar_calibration([first, second], names)
    assert calib.antenna_gain_h == 43.0
    assert calib.radar_constant_h == 70.0
    assert not _get_radar_calibration([xr.Dataset()], names).data_vars
    assert not _get_radar_calibration([], names).data_vars


def test_get_radar_calibration_leaves_out_differing_values():
    names = model.radar_calibration_subgroup
    first = xr.Dataset(attrs={"antenna_gain_h": 43.0, "noise_hc": -80.0})
    second = xr.Dataset(attrs={"antenna_gain_h": 44.0, "noise_hc": -80.0})
    with pytest.warns(
        UserWarning,
        match=r"radar_calibration values differ between the sweeps "
        r"\(antenna_gain_h\) and are left out.*``sweep=``",
    ):
        calib = _get_radar_calibration([first, second], names)
    # the value the sweeps disagree about is not in the group, nothing else is
    assert "antenna_gain_h" not in calib
    assert calib.noise_hc == -80.0
    # a single sweep has all its values
    calib = _get_radar_calibration([first], names)
    assert calib.antenna_gain_h == 43.0


def test_get_subgroup_with_attrs():
    names = {"beamw": None, "gain": "antenna_gain"}
    first = xr.Dataset({"beamw": 1.0}, attrs={"gain": 43.0})
    second = xr.Dataset({"beamw": 1.0}, attrs={"beamw": 9.0, "gain": 43.0})
    subgroup = _get_subgroup([first, second], names, attrs=True)
    # variables win over attributes, attribute names are renamed
    assert subgroup.beamw == 1.0
    assert subgroup.antenna_gain == 43.0
    # without attrs=True the attributes are not used
    assert "antenna_gain" not in _get_subgroup([first, second], names)


def test_get_subgroup_warning_names_the_group():
    names = {"gain": None}
    sweeps = [xr.Dataset(attrs={"gain": 43.0}), xr.Dataset(attrs={"gain": 44.0})]
    with pytest.warns(UserWarning, match="radar_parameters values differ"):
        subgroup = _get_subgroup(sweeps, names, attrs=True)
    assert "gain" not in subgroup
    with pytest.warns(UserWarning, match="georeferencing_correction values differ"):
        _get_subgroup(sweeps, names, attrs=True, name="georeferencing_correction")


def test_get_subgroup_differing_attribute_does_not_hide_a_variable():
    # variables win over attributes, also if the attributes differ
    names = {"gain": None}
    sweeps = [
        xr.Dataset({"gain": 1.0}, attrs={"gain": 43.0}),
        xr.Dataset({"gain": 1.0}, attrs={"gain": 44.0}),
    ]
    with pytest.warns(UserWarning, match="differ"):
        subgroup = _get_subgroup(sweeps, names, attrs=True)
    assert subgroup.gain == 1.0


def test_metadata_values_get_units():
    names = {"beamw": None, "gain": "antenna_gain", "other": None}
    sweeps = [xr.Dataset(attrs={"beamw": 1.0, "gain": 43.0, "other": 5.0})]
    units = {"beamw": "degrees", "antenna_gain": "dB"}
    # units are given by the name in the group, only for names which have one
    subgroup = _get_subgroup(sweeps, names, attrs=True, units=units)
    assert subgroup.beamw.attrs == {"units": "degrees"}
    assert subgroup.antenna_gain.attrs == {"units": "dB"}
    assert subgroup.other.attrs == {}
    calib = _get_radar_calibration(
        [xr.Dataset(attrs={"antenna_gain_h": 43.0, "radar_constant_h": 70.0})],
        model.radar_calibration_subgroup,
        units={"antenna_gain_h": "dB"},
    )
    assert calib.antenna_gain_h.attrs == {"units": "dB"}
    assert calib.radar_constant_h.attrs == {}
    # no units are made up without a table
    assert _get_subgroup(sweeps, names, attrs=True).beamw.attrs == {}


def test_build_groups_dict_metadata_from_sweep_attributes(monkeypatch):
    # the root is not what this is about
    monkeypatch.setattr(
        common, "_get_required_root_dataset", lambda ls_ds, optional=True: xr.Dataset()
    )

    def sweep(angle):
        return xr.Dataset(
            {"DBZH": ("azimuth", np.zeros(2))},
            coords={"azimuth": [0.0, 1.0]},
            attrs={
                "radar_beam_width_h": 1.0,
                "antenna_gain_h": 43.0,
                "noise_hc": -80.0 - angle,
            },
        )

    sweeps = [sweep(0.5), sweep(1.5)]
    units = {"radar_beam_width_h": "degrees", "antenna_gain_h": "dB"}
    with pytest.warns(UserWarning, match=r"radar_calibration .*\(noise_hc\)"):
        groups = _build_groups_dict(sweeps, optional_groups=True, units=units)
    params, calib = groups["/radar_parameters"], groups["/radar_calibration"]
    assert params.radar_beam_width_h.attrs == {"units": "degrees"}
    assert calib.antenna_gain_h.attrs == {"units": "dB"}
    # the noise differs between the sweeps: it is left out, the others are not
    assert "noise_hc" not in calib
    assert not groups["/sweep_0"].attrs


def _metadata_groups(tree):
    return sorted(k for k in tree.children if not k.startswith("sweep_"))


@pytest.mark.file
@pytest.mark.parametrize(
    "engine, name",
    [("iris", "cor-main131125105503.RAW2049"), ("odim", "71_20181220_060628.pvol.h5")],
)
def test_create_volume_keeps_metadata_groups(file_store, closing, engine, name):
    # a list of files lost the groups of optional_groups=True (#549)
    filename = file_store.fetch(name)
    single = closing(xd.open_datatree(filename, engine=engine, optional_groups=True))
    volume = closing(
        xd.open_datatree([filename, filename], engine=engine, optional_groups=True)
    )
    assert _metadata_groups(volume) == _metadata_groups(single) != []
    for group in _metadata_groups(single):
        xr.testing.assert_identical(volume[group].dataset, single[group].dataset)
    # without the groups, there are none
    plain = closing(xd.open_datatree([filename, filename], engine=engine))
    assert _metadata_groups(plain) == []


@pytest.mark.file
def test_create_volume_metadata_groups_differ_or_missing(file_store, closing):
    filename = file_store.fetch("cor-main131125105503.RAW2049")
    kwargs = dict(engine="iris", optional_groups=True, sweep=[0, 1])
    tree1 = closing(xd.open_datatree(filename, **kwargs))
    tree2 = closing(xd.open_datatree(filename, **kwargs))
    calib = tree2["radar_calibration"].dataset
    changed = next(iter(calib.data_vars))
    tree2["radar_calibration"] = xr.DataTree(
        calib.assign({changed: calib[changed] + 1})
    )
    with pytest.warns(UserWarning, match=f"values differ.*{changed}"):
        volume = util.create_volume([tree1, tree2])
    assert changed not in volume["radar_calibration"].dataset
    assert set(calib.data_vars) - {changed} <= set(volume["radar_calibration"].dataset)

    # a group which one tree does not have is left out
    tree2["radar_calibration"] = xr.DataTree(calib)
    del tree2["radar_parameters"]
    with pytest.warns(UserWarning, match="radar_parameters is missing in 1 of 2"):
        volume = util.create_volume([tree1, tree2])
    assert "radar_parameters" not in volume.children


_PLUS2 = dt.timezone(dt.timedelta(hours=2))


@pytest.mark.parametrize(
    "kind",
    [
        str,
        np.datetime64,
        dt.datetime.fromisoformat,
        lambda t: f"{t}Z",
        lambda t: f"{t}+00:00",
        lambda t: dt.datetime.fromisoformat(f"{t}+00:00").astimezone(_PLUS2),
    ],
    ids=["str", "dt64", "dt", "str-Z", "str-offset", "dt-aware"],
)
def test_create_volume_time_bounds(file_store, closing, kind):
    filename = file_store.fetch("cor-main131125105503.RAW2049")
    tree = closing(xd.open_datatree(filename, engine="iris", sweep=[0, 1, 2]))

    # sub-second bounds select sweeps exactly, the labels are truncated:
    # sweep_0 starts before the start bound, sweep_2 ends after the end bound
    volume = util.create_volume(
        [tree],
        time_coverage_start=kind("2013-11-25T10:55:04.900000"),
        time_coverage_end=kind("2013-11-25T10:56:19.500000"),
    )

    assert volume["time_coverage_start"].item() == "2013-11-25T10:55:04Z"
    assert volume["time_coverage_end"].item() == "2013-11-25T10:56:19Z"
    assert len(volume.children) == 1


def test_same_values():
    assert util._same_values(np.array([1.0, np.nan]), np.array([1.0, np.nan]))
    assert not util._same_values(np.array([1.0]), np.array([2.0]))
    # strings: isnan is not defined
    assert util._same_values(np.array("a"), np.array("a"))
    assert not util._same_values(np.array("a"), np.array("b"))


def test_volume_metadata_groups_variable_in_one_tree_only():
    def tree(**variables):
        sweep = xr.Dataset({"x": ("time", [1.0])})
        return xr.DataTree.from_dict(
            {
                "/": xr.Dataset(),
                "/sweep_0": sweep,
                "/radar_parameters": xr.Dataset(variables),
            }
        )

    trees = [tree(a=1.0, b="p"), tree(a=1.0, b="q", c=2.0)]
    with pytest.warns(UserWarning, match=r"differ between the trees \(b, c\)"):
        groups = util._volume_metadata_groups(trees)
    assert list(groups["radar_parameters"].data_vars) == ["a"]
