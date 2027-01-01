#!/usr/bin/env python
# Copyright (c) 2026, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""Tests for the Vaisala WindCube backend.

The files are synthetic but follow the layout of WindCube NetCDF-4 files, see
``tests/windcube_data.py``.
"""

import io
import os
import warnings
from pathlib import Path

import h5netcdf
import h5py
import numpy as np
import pytest
import xarray as xr
from open_radar_data import DATASETS

import xradar as xd
from tests.windcube_data import (
    DBS_AZ,
    DBS_EL,
    DBS_RNG,
    GATES,
    PPI_AZ,
    write_default_file,
    write_root,
    write_sweep,
    write_windcube,
)
from xradar.io.backends.windcube import (
    WindCubeBackendEntrypoint,
    _cfradial_sweep_mode,
    _gate_geometries,
    _unfold_rhi,
)

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None


def _sweeps(dtree):
    return [k for k in dtree.children if k.startswith("sweep_")]


def _open_handles(path):
    """Number of file descriptors of this process which point at ``path``."""
    target = os.path.realpath(path)
    proc = Path("/proc/self/fd")
    if proc.is_dir():
        paths = []
        for fd in proc.iterdir():
            try:
                paths.append(fd.readlink())
            except OSError:
                continue
    elif fcntl is not None and hasattr(fcntl, "F_GETPATH"):  # macOS
        paths = []
        for fd in range(1024):
            try:
                raw = fcntl.fcntl(fd, fcntl.F_GETPATH, b"\0" * 1024)
            except OSError:
                continue
            paths.append(raw.split(b"\0")[0].decode())
    else:
        pytest.skip("cannot list the open files of this process")
    return sum(os.path.realpath(p) == target for p in paths)


def test_open_windcube_datatree(windcube_file):
    with xd.open_datatree(windcube_file, engine="windcube") as dtree:
        sweeps = _sweeps(dtree)
        # RHI, DBS split into inclined and vertical beams, PPI
        assert len(sweeps) == 4
        np.testing.assert_allclose(
            dtree.to_dataset().sweep_fixed_angle.values, [90.0, 75.0, 90.0, 20.0]
        )
        modes = [str(dtree[s].to_dataset().sweep_mode.values) for s in sweeps]
        assert modes == [
            "rhi",
            "doppler_beam_swinging",
            "doppler_beam_swinging",
            "azimuth_surveillance",
        ]
        for i, s in enumerate(sweeps):
            for var in ("sweep_number", "sweep_fixed_angle", "follow_mode", "prt_mode"):
                assert var in dtree[s].to_dataset()
            assert int(dtree[s].to_dataset().sweep_number) == i
            # the group of the file and the vendor mode are kept
            attrs = dtree[s].to_dataset().sweep_mode.attrs
            assert attrs["windcube_group_name"] == (
                ["Sweep_7-1", "Sweep_7-2", "Sweep_7-2", "Sweep_7-3"][i]
            )
        assert str(dtree["sweep_0"].to_dataset().prt_mode.values) == "fixed"


def test_open_windcube_rhi(windcube_file):
    with xd.open_datatree(windcube_file, engine="windcube") as dtree:
        ds = dtree["sweep_0"].to_dataset()
        # invalid first ray dropped, over-the-top RHI unfolded to 0..180 degrees
        assert ds.sizes["elevation"] == 13
        np.testing.assert_allclose(ds.elevation.values, np.arange(0, 181, 15.0))
        assert float(ds.sweep_fixed_angle) == 90.0
        assert ds.sweep_mode.attrs["windcube_sweep_mode"] == "rhi"
        rws = ds.radial_wind_speed
        assert rws.attrs["ancillary_variables"] == (
            "radial_wind_speed_ci,radial_wind_speed_status"
        )
        assert "ancilliary_variables" not in rws.attrs
        assert rws.attrs["long_name"] == "radial_wind_speed"


def test_open_windcube_rhi_unfolded_direction(windcube_file):
    # (az 270, el 45) and (az 90, el 135) are the same direction: the unfolded
    # rays are in the plane of the fixed angle, so x goes from + through 0 to -
    with xd.open_datatree(windcube_file, engine="windcube") as dtree:
        ds = dtree["sweep_0"].to_dataset()
        np.testing.assert_allclose(ds.azimuth.values, 90.0)
        x = np.cos(np.deg2rad(ds.elevation.values)) * np.sin(
            np.deg2rad(ds.azimuth.values)
        )
        np.testing.assert_allclose(x, np.cos(np.deg2rad(ds.elevation.values)))
        assert x[0] > 0 > x[-1]
        assert np.all(np.diff(x) < 0)


def test_windcube_unfold_rhi_keeps_direction():
    ds = xr.Dataset(
        {
            "azimuth": ("time", np.array([90.0, 270.0])),
            "elevation": ("time", np.array([45.0, 45.0])),
        }
    )
    out = _unfold_rhi(ds, 90.0)
    np.testing.assert_allclose(out.azimuth, [90.0, 90.0])
    np.testing.assert_allclose(out.elevation, [45.0, 135.0])


def test_windcube_unfold_rhi_off_nominal_azimuth():
    # the fixed angle of the real sample is 320, the opposite rays are off 140
    ds = xr.Dataset(
        {
            "azimuth": ("time", np.array([320.0, 139.6, 320.0, 140.2])),
            "elevation": ("time", np.array([30.0, 30.0, 120.0 - 90.0, 100.0])),
        }
    )
    out = _unfold_rhi(ds, 320.0)
    # same direction as measured, in the plane of the fixed angle (not 360 - az)
    np.testing.assert_allclose(out.azimuth, [320.0, 319.6, 320.0, 320.2])
    np.testing.assert_allclose(out.elevation, [30.0, 150.0, 30.0, 80.0])


def test_open_windcube_instrument_type_is_lidar(windcube_file):
    with xd.open_datatree(windcube_file, engine="windcube") as dtree:
        assert str(dtree.to_dataset().instrument_type.values) == "lidar"


def test_open_windcube_open_dataset_mask_and_scale(tmp_path):
    path = write_default_file(tmp_path / "fill.nc")
    with h5netcdf.File(path, "a") as f:
        rws = f["Sweep_7-3"]["radial_wind_speed"]
        rws.attrs["_FillValue"] = np.float64(-999.0)
        rws[0, 0] = -999.0
    kwargs = dict(engine="windcube", group="sweep_3")
    with xr.open_dataset(path, **kwargs) as ds:
        assert np.isnan(ds.radial_wind_speed.values).any()
    with xr.open_dataset(path, mask_and_scale=False, **kwargs) as ds:
        assert not np.isnan(ds.radial_wind_speed.values).any()
        assert (ds.radial_wind_speed.values == -999.0).any()


@pytest.mark.parametrize("drop", ["latitude", ["latitude", "longitude", "altitude"]])
def test_open_windcube_drop_site_variables(windcube_file, drop):
    names = {drop} if isinstance(drop, str) else set(drop)
    kwargs = dict(engine="windcube", group="sweep_0", drop_variables=drop)
    with xr.open_dataset(windcube_file, **kwargs) as ds:
        assert not names & set(ds.variables)
        assert {"latitude", "longitude", "altitude"} - names <= set(ds.variables)


def test_open_windcube_mask_and_scale(tmp_path):
    path = write_default_file(tmp_path / "fill.nc")
    with h5netcdf.File(path, "a") as f:
        rws = f["Sweep_7-3"]["radial_wind_speed"]
        rws.attrs["_FillValue"] = np.float64(-999.0)
        rws[0, 0] = -999.0
    with xd.open_datatree(path, engine="windcube") as dtree:
        assert np.isnan(dtree["sweep_3"].to_dataset().radial_wind_speed.values).any()
    with xd.open_datatree(path, engine="windcube", mask_and_scale=False) as dtree:
        values = dtree["sweep_3"].to_dataset().radial_wind_speed.values
        assert not np.isnan(values).any()
        assert (values == -999.0).any()


def test_open_windcube_ray_dim_time(windcube_file):
    with xd.open_datatree(windcube_file, engine="windcube", ray_dim="time") as dtree:
        ds = dtree["sweep_0"].to_dataset()
        assert "time" in ds.dims and "elevation" not in ds.dims
        # the elevations are unfolded in any case
        assert float(ds.elevation.max()) == 180.0
        assert "time" in dtree["sweep_3"].to_dataset().dims


def test_open_windcube_dbs(windcube_file):
    with xd.open_datatree(windcube_file, engine="windcube") as dtree:
        # the beams come in the order they were measured
        inclined, vertical = (
            dtree["sweep_1"].to_dataset(),
            dtree["sweep_2"].to_dataset(),
        )
        assert inclined.sizes["time"] == 4
        assert vertical.sizes["time"] == 1
        np.testing.assert_allclose(vertical.range.values, GATES)
        np.testing.assert_allclose(inclined.range.values, DBS_RNG[0])
        assert float(vertical.sweep_fixed_angle) == 90.0
        assert float(inclined.sweep_fixed_angle) == 75.0
        assert vertical.sweep_mode.attrs["windcube_sweep_mode"] == "dbs"


def test_open_windcube_engine(windcube_file):
    with xr.open_dataset(windcube_file, engine="windcube", group="sweep_3") as ds:
        assert ds.sizes["azimuth"] == 12
        assert ds.encoding["engine"] == "windcube"
        assert "latitude" in ds.coords
        assert int(ds.sweep_number) == 3
    with xr.open_dataset(
        windcube_file, engine="windcube", group="sweep_3", drop_variables="cnr"
    ) as ds:
        assert "cnr" not in ds
        assert "radial_wind_speed" in ds
    with xr.open_dataset(windcube_file, engine="windcube", group="/sweep_1") as ds:
        assert str(ds.sweep_mode.values) == "doppler_beam_swinging"
    with xr.open_dataset(windcube_file, engine="windcube", group=None) as ds:
        assert str(ds.sweep_mode.values) == "rhi"


@pytest.mark.parametrize("group", ["sweep_9", "sweep_-1", "Sweep_7-1", "sweep_x"])
def test_open_windcube_engine_missing_group(windcube_file, group):
    with pytest.raises(ValueError, match="missing"):
        xr.open_dataset(windcube_file, engine="windcube", group=group)


@pytest.mark.parametrize(
    "sweep",
    ["sweep_1", ["sweep_1"], 1, np.int64(1), [np.int64(1)], "/sweep_1"],
)
def test_open_windcube_sweep_selection_forms(windcube_file, sweep):
    with xd.open_datatree(windcube_file, engine="windcube", sweep=sweep) as dtree:
        assert _sweeps(dtree) == ["sweep_0"]
        ds = dtree["sweep_0"].to_dataset()
        assert str(ds.sweep_mode.values) == "doppler_beam_swinging"
        assert float(ds.sweep_fixed_angle) == 75.0
        # the sweep is numbered like its group
        assert int(ds.sweep_number) == 0


def test_open_windcube_sweep_selection(windcube_file):
    with xd.open_datatree(windcube_file, engine="windcube", sweep=[0, 3]) as dtree:
        assert _sweeps(dtree) == ["sweep_0", "sweep_1"]
        assert (
            str(dtree["sweep_1"].to_dataset().sweep_mode.values)
            == "azimuth_surveillance"
        )
        assert int(dtree["sweep_1"].to_dataset().sweep_number) == 1


@pytest.mark.parametrize("sweep", [9, [0, 9], "sweep_9", "other"])
def test_open_windcube_sweep_selection_missing(windcube_file, sweep):
    with pytest.raises(ValueError, match="missing"):
        xd.open_datatree(windcube_file, engine="windcube", sweep=sweep)


def test_open_windcube_sweep_selection_negative(windcube_file):
    # rejected like in the other engines, not the last sweep
    with pytest.raises(TypeError, match="Unsupported sweep -1"):
        xd.open_datatree(windcube_file, engine="windcube", sweep=-1)


def _is_lazy(variable):
    """True if the data is not loaded: the innermost array is not an ndarray.

    ``variable._data`` is never an ndarray itself, xarray wraps it, so unwrap
    down to the backend array.
    """
    data = variable.variable._data
    while hasattr(data, "array"):
        data = data.array
    return not isinstance(data, np.ndarray)


def test_is_lazy_helper_sees_loaded_data(windcube_file):
    with xr.open_dataset(windcube_file, engine="windcube", group="sweep_3") as ds:
        assert _is_lazy(ds.radial_wind_speed)
        assert not _is_lazy(ds.radial_wind_speed.load())


def test_open_windcube_is_lazy(windcube_file):
    with xr.open_dataset(windcube_file, engine="windcube", group="sweep_3") as ds:
        for name in ("radial_wind_speed", "cnr"):
            assert _is_lazy(ds[name]), name
    with xd.open_datatree(windcube_file, engine="windcube") as dtree:
        for sweep in _sweeps(dtree):
            assert _is_lazy(dtree[sweep].to_dataset().radial_wind_speed), sweep
        # values are right once loaded: the second DBS part has the last ray
        np.testing.assert_array_equal(
            dtree["sweep_2"].to_dataset().radial_wind_speed.values,
            (np.arange(50, dtype="f8").reshape(5, 10)[[4]]),
        )


def test_open_windcube_close_releases_file(windcube_file, tmp_path):
    path = tmp_path / "private" / windcube_file.name
    path.parent.mkdir()
    path.write_bytes(windcube_file.read_bytes())
    assert _open_handles(path) == 0
    dtree = xd.open_datatree(path, engine="windcube")
    assert _open_handles(path) >= 1
    dtree.close()
    assert _open_handles(path) == 0
    ds = xr.open_dataset(path, engine="windcube", group="sweep_2")
    assert _open_handles(path) >= 1
    ds.close()
    assert _open_handles(path) == 0
    # nothing stays open if opening fails
    with pytest.raises(ValueError, match="missing"):
        xd.open_datatree(path, engine="windcube", sweep=9)
    assert _open_handles(path) == 0


def test_open_windcube_filelike(windcube_file):
    data = windcube_file.read_bytes()
    with (
        xd.open_datatree(windcube_file, engine="windcube") as expected,
        xd.open_datatree(io.BytesIO(data), engine="windcube") as actual,
    ):
        xr.testing.assert_equal(actual, expected)


def test_open_windcube_site_coords(windcube_file):
    with xd.open_datatree(windcube_file, engine="windcube", site_coords=False) as dt:
        assert "latitude" not in dt["sweep_0"].to_dataset().coords
    with xd.open_datatree(windcube_file, engine="windcube") as dt:
        assert float(dt.to_dataset().latitude) == pytest.approx(28.6)


def test_windcube_unfold_rhi_one_sided():
    # RHI that doesn't go over the top keeps its elevations
    ds = xr.Dataset(
        {
            "azimuth": ("time", np.full(4, 90.0)),
            "elevation": ("time", np.array([0.0, 30.0, 60.0, 90.0])),
        }
    )
    xr.testing.assert_identical(_unfold_rhi(ds, 90.0), ds)


@pytest.mark.parametrize(
    ("mode", "azimuth", "elevation", "expected"),
    [
        ("volume", np.arange(0, 360, 10.0), 20.0, "azimuth_surveillance"),
        ("ppi", np.arange(0, 90, 10.0), 20.0, "sector"),
        # a VAD of 8 beams over three turns repeats its azimuths
        ("vad", np.tile(np.arange(0, 360, 45.0), 3), 60.0, "azimuth_surveillance"),
        # with the jitter of the readout (89.999 / 90.0) and steps above 30 degrees
        (
            "vad",
            np.concatenate(
                [np.arange(0, 360, 45.0) + 0.001 * turn for turn in range(3)]
            ),
            60.0,
            "azimuth_surveillance",
        ),
        # and across north (359.9996 is 0.0)
        (
            "vad",
            np.concatenate(
                [(np.arange(0, 360, 45.0) - 0.0004 * turn) % 360 for turn in range(3)]
            ),
            60.0,
            "azimuth_surveillance",
        ),
        # full circle with a few dropped rays is no sector
        (
            "volume",
            np.delete(np.arange(1.5, 360, 3.0), [10, 11]),
            20.0,
            "azimuth_surveillance",
        ),
        ("fixed", [180.0], 90.0, "vertical_pointing"),
        ("fixed", [180.0], 45.0, "pointing"),
        ("segment", [0.0], 10.0, "complex_trajectory"),
        ("rhi", [90.0], 10.0, "rhi"),
        ("manual_rhi", [90.0], 10.0, "rhi"),
        ("manual_ppi", [90.0], 10.0, "manual_ppi"),
        ("dbs", [90.0], 75.0, "doppler_beam_swinging"),
        # upper case spelling
        ("PPI", np.arange(0, 360, 10.0), 20.0, "azimuth_surveillance"),
        ("RHI", [90.0], 10.0, "rhi"),
    ],
)
def test_windcube_sweep_mode_mapping(mode, azimuth, elevation, expected):
    elevation = np.full(len(azimuth), elevation)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _cfradial_sweep_mode(mode, np.asarray(azimuth), elevation) == expected


def test_windcube_unknown_sweep_mode_warns():
    azimuth = np.arange(0, 360, 10.0)
    with pytest.warns(UserWarning, match="unknown WindCube sweep mode 'stare_xyz'"):
        mode = _cfradial_sweep_mode("stare_xyz", azimuth, np.full(azimuth.size, 20.0))
    assert mode == "azimuth_surveillance"


def test_open_windcube_unknown_sweep_mode(tmp_path):
    path = write_windcube(
        tmp_path / "unknown.nc",
        [("stare_xyz", 20.0, PPI_AZ, np.full(12, 20.0), GATES, False)],
    )
    with pytest.warns(UserWarning, match="unknown WindCube sweep mode"):
        with xd.open_datatree(path, engine="windcube") as dtree:
            ds = dtree["sweep_0"].to_dataset()
    # not a vendor name in sweep_mode, the vendor name is kept in the attribute
    assert str(ds.sweep_mode.values) == "azimuth_surveillance"
    assert ds.sweep_mode.attrs["windcube_sweep_mode"] == "stare_xyz"


def test_windcube_gate_geometries_order_and_masked_gates():
    short = np.arange(50, 300, 50.0)
    long = short * 1.5
    # a ray with a masked last gate stays with its geometry; the beams are
    # returned in the order of their first ray, not in the order of the ranges
    rng = np.array([long, short, long, short, long])
    rng[2, -1] = np.nan
    rng[3, 0] = np.nan
    geometries = _gate_geometries(rng)
    assert [list(rays) for rays, _ in geometries] == [[0, 2, 4], [1, 3]]
    np.testing.assert_allclose(geometries[0][1], long)
    np.testing.assert_allclose(geometries[1][1], short)

    # a gate which is masked in every ray is filled by extrapolation
    rng = np.array([long, long])
    rng[:, -1] = np.nan
    ((rays, row),) = _gate_geometries(rng)
    np.testing.assert_allclose(row, long)


def test_open_windcube_dbs_with_masked_gate(tmp_path):
    # masked last gate in every ray: still one geometry, not one per ray
    rng = np.array([GATES / np.sin(np.deg2rad(75))] * 3)
    rng[:, -1] = np.nan
    path = write_windcube(
        tmp_path / "masked.nc",
        [("dbs", 75.0, DBS_AZ[:3], DBS_EL[:3], rng, True)],
    )
    with xd.open_datatree(path, engine="windcube") as dtree:
        assert _sweeps(dtree) == ["sweep_0"]
        ds = dtree["sweep_0"].to_dataset()
        assert ds.sizes["time"] == 3
        assert np.isfinite(ds.range.values).all()
        assert float(ds.sweep_fixed_angle) == 75.0


def test_open_windcube_rhi_with_two_geometries(tmp_path):
    # an RHI keeps its azimuth as fixed angle, also if the gates are split
    el = np.array([10.0, 20.0, 30.0, 40.0])
    rng = np.array([GATES, GATES, GATES * 2, GATES * 2.0])
    path = write_windcube(
        tmp_path / "rhi2.nc",
        [("rhi", 135.0, np.full(4, 135.0), el, rng, True)],
    )
    with xd.open_datatree(path, engine="windcube") as dtree:
        assert _sweeps(dtree) == ["sweep_0", "sweep_1"]
        for sweep in ("sweep_0", "sweep_1"):
            ds = dtree[sweep].to_dataset()
            assert float(ds.sweep_fixed_angle) == 135.0
            assert str(ds.sweep_mode.values) == "rhi"
        # no elevation was unfolded
        np.testing.assert_allclose(
            dtree["sweep_1"].to_dataset().elevation.values, [30.0, 40.0]
        )


def test_open_windcube_all_angles_invalid(tmp_path):
    nan = np.full(4, np.nan)
    path = write_windcube(
        tmp_path / "nan_angles.nc",
        [
            ("ppi", 20.0, nan, nan, GATES, False),
            ("ppi", 20.0, PPI_AZ, np.full(12, 20.0), GATES, False),
        ],
    )
    # the group without valid angles is left out
    with xd.open_datatree(path, engine="windcube") as dtree:
        assert _sweeps(dtree) == ["sweep_0"]
        assert dtree["sweep_0"].to_dataset().sizes["azimuth"] == 12
    only = write_windcube(
        tmp_path / "only_nan.nc", [("fixed", 90.0, nan, nan, GATES, False)]
    )
    with pytest.raises(ValueError, match="No WindCube sweeps"):
        xd.open_datatree(only, engine="windcube")


def test_open_windcube_no_sweeps(tmp_path):
    path = tmp_path / "empty.nc"
    with h5netcdf.File(path, "w") as f:
        write_root(f, ["Sweep_1-1", "Sweep_1-2"], [0.0, 0.0], title="WindCube data")
        # interrupted scan: group present, but without rays;
        # Sweep_1-2 is listed, but missing
        grp = f.create_group("Sweep_1-1")
        grp.dimensions["time"] = 0
        grp.create_variable("time", ("time",), dtype="f8")
    with pytest.warns(UserWarning, match=r"missing: \['Sweep_1-2'\]"):
        with pytest.raises(ValueError, match="No WindCube sweeps"):
            xd.open_datatree(path, engine="windcube")


def test_open_windcube_missing_group_warns(tmp_path):
    path = tmp_path / "missing_group.nc"
    with h5netcdf.File(path, "w") as f:
        write_root(f, ["Sweep_1-1", "Sweep_1-2"], [20.0, 20.0])
        write_sweep(
            f.create_group("Sweep_1-1"),
            "ppi",
            PPI_AZ,
            np.full(12, 20.0),
            GATES,
        )
    with pytest.warns(UserWarning, match=r"missing: \['Sweep_1-2'\]"):
        with xd.open_datatree(path, engine="windcube") as dtree:
            assert _sweeps(dtree) == ["sweep_0"]


def test_open_windcube_fixed_angles_length(tmp_path):
    # two listed groups, one fixed angle
    path = tmp_path / "short_angles.nc"
    with h5netcdf.File(path, "w") as f:
        f.attrs["title"] = "WindCube data"
        f.dimensions["sweep"] = 2
        f.dimensions["angle"] = 1
        f.create_variable(
            "sweep_group_name",
            ("sweep",),
            data=np.array(["Sweep_1-1", "Sweep_1-2"], dtype=object),
            dtype=h5py.string_dtype(),
        )
        f.create_variable("sweep_fixed_angle", ("angle",), data=[20.0])
        for name in ("Sweep_1-1", "Sweep_1-2"):
            write_sweep(f.create_group(name), "ppi", PPI_AZ, np.full(12, 20.0), GATES)
    with pytest.raises(ValueError, match="differ in length"):
        xd.open_datatree(path, engine="windcube")


def test_open_windcube_without_site(tmp_path):
    path = write_windcube(
        tmp_path / "no_site.nc",
        [("ppi", 20.0, PPI_AZ, np.full(12, 20.0), GATES, False)],
        site=None,
    )
    with pytest.warns(UserWarning, match="site coordinates are NaN"):
        with xd.open_datatree(path, engine="windcube") as dtree:
            for name in ("latitude", "longitude", "altitude"):
                assert np.isnan(float(dtree.to_dataset()[name]))


@pytest.fixture
def windcube_file_old(tmp_path):
    # layout of older files (e.g. WindCube Lidar server 3.3.3, WLS200s): time
    # in seconds since a ``time_reference`` variable, a root ``sweep``
    # coordinate and the title "Leosphere Windcube data"
    path = tmp_path / "WLS200s-218_2022-10-07_00-51-38_dbs_1823_75m.nc"
    with h5netcdf.File(path, "w") as f:
        write_root(
            f,
            ["Sweep_62961"],
            [75.0],
            site=(("latitude", 51.97), ("longitude", 4.93), ("altitude", 0)),
            title="Leosphere Windcube data",
        )
        f.create_variable("sweep", ("sweep",), data=np.array([1], "i4"))
        grp = f.create_group("Sweep_62961")
        write_sweep(grp, "dbs", DBS_AZ, DBS_EL, DBS_RNG, two_d_range=True)
        grp.variables["time"].attrs["units"] = "seconds since time_reference"
        grp.create_variable(
            "time_reference",
            data=np.array("1970-01-01T00:00:00Z", dtype=object),
            dtype=h5py.string_dtype(),
        )
    return path


def test_open_windcube_time_reference(windcube_file_old):
    with xd.open_datatree(windcube_file_old, engine="windcube") as dtree:
        sweeps = _sweeps(dtree)
        # inclined and vertical DBS beams, no inherited root "sweep" dimension
        assert len(sweeps) == 2
        for s in sweeps:
            assert "sweep" not in dtree[s].to_dataset().dims
        # seconds since the epoch given in ``time_reference``
        expected = np.datetime64(int(1.7442e9 * 1000), "ms")
        assert dtree["sweep_0"].to_dataset().time.values[0] == expected


def test_windcube_guess_can_open(windcube_file, windcube_file_old, tmp_path):
    entrypoint = WindCubeBackendEntrypoint()
    assert entrypoint.guess_can_open(windcube_file)
    # the title of older files is "Leosphere Windcube data"
    assert entrypoint.guess_can_open(windcube_file_old)
    with open(windcube_file, "rb") as fh:
        assert entrypoint.guess_can_open(fh)
        assert fh.tell() == 0
    assert xd.io.discover_engine(windcube_file) == "windcube"

    # other NetCDF-4/HDF5, text and unreadable input are not claimed
    other = tmp_path / "other.nc"
    xr.Dataset({"a": 1}).to_netcdf(other, engine="h5netcdf")
    text = tmp_path / "other.txt"
    text.write_text("no netcdf")
    truncated = tmp_path / "truncated.nc"
    truncated.write_bytes(windcube_file.read_bytes()[:2000])
    for filename in (other, text, truncated, tmp_path / "missing.nc", 12345):
        assert not entrypoint.guess_can_open(filename)


#: real files of open-radar-data: sweep mode, then the sizes and fixed angle of
#: each sweep
REAL = {
    "WLS200s-218_2022-10-07_00-51-38_dbs_1823_75m.nc": (
        "doppler_beam_swinging",
        [({"time": 40, "range": 188}, 75.0), ({"time": 10, "range": 188}, 90.0)],
    ),
    "WLS400s-118_2025-02-06_22-26-47_ppi_50_150m.nc": (
        "sector",
        [({"azimuth": 70, "range": 141}, 2.5)],
    ),
    "WLS400s-118_2025-02-20_02-46-06_rhi_45_150m.nc": (
        "rhi",
        [({"elevation": 30, "range": 141}, 320.0)],
    ),
}


@pytest.mark.parametrize("name", REAL)
@pytest.mark.file
def test_open_windcube_real_file(name, closing):
    mode, sweeps = REAL[name]
    path = DATASETS.fetch(name)
    assert xd.io.discover_engine(path) == "windcube"
    dtree = closing(xr.open_datatree(path, engine="windcube"))
    assert dtree.to_dataset().sweep_fixed_angle.values.tolist() == [
        angle for _, angle in sweeps
    ]
    for i, (sizes, angle) in enumerate(sweeps):
        ds = dtree[f"sweep_{i}"].to_dataset()
        assert dict(ds.radial_wind_speed.sizes) == sizes
        assert ds.sweep_mode.item() == mode
        assert ds.sweep_fixed_angle.item() == angle
        assert _is_lazy(ds.radial_wind_speed)
        assert ds.time.dtype.kind == "M"
