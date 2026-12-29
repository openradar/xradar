#!/usr/bin/env python
# Copyright (c) 2024, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.


import io

import numpy as np
import pytest
import xarray as xr
from xarray import DataTree, open_dataset, open_mfdataset

import xradar as xd


def test_open_datatree_hpl(hpl_file2):
    dtree = xd.io.open_hpl_datatree(
        hpl_file2,
        sweep=[0, 1, 2, 3, 4, 5, 6, 7, 8],
        backend_kwargs=dict(latitude=41.24276244459537, longitude=-70.1070364814594),
    )
    assert "/sweep_0" in list(dtree.groups)
    assert dtree["sweep_0"]["mean_doppler_velocity"].dims == ("azimuth", "range")
    assert dtree["sweep_0"]["mean_doppler_velocity"].max() == 19.5306

    # regression test for https://github.com/openradar/xradar/issues/296
    assert dtree["sweep_0"]["sweep_mode"].dtype.kind == "U"
    assert dtree["sweep_0"]["sweep_number"].dtype.kind == "i"
    assert "units" not in dtree["sweep_0"]["time"].attrs

    # every ray of these PPI sweeps is at the fixed elevation (#593)
    for sweep in [k for k in dtree.children if k.startswith("sweep_")]:
        ds = dtree[sweep].to_dataset()
        assert (ds.elevation == ds.sweep_fixed_angle).all()
        assert not ds.antenna_transition.any()


def test_open_dataset_hpl(hpl_file2):
    with xr.open_dataset(
        hpl_file2,
        engine="hpl",
        backend_kwargs=dict(latitude=40, longitude=-70),
    ) as ds:

        assert ds["mean_doppler_velocity"].dims == ("azimuth", "range")
        assert ds["mean_doppler_velocity"].max() == 19.5306


def test_open_dataset_hpl_iobase(hpl_file2):
    with open(hpl_file2) as fi:  # noqa
        ds = xr.open_dataset(
            fi, engine="hpl", backend_kwargs=dict(latitude=40, longitude=-70)
        )

        assert ds["mean_doppler_velocity"].dims == ("azimuth", "range")
        assert ds["mean_doppler_velocity"].max() == 19.5306


def test_open_rhi(hpl_file1):
    with xr.open_dataset(
        hpl_file1,
        engine="hpl",
        backend_kwargs=dict(latitude=41.24276244459537, longitude=-70.1070364814594),
    ) as ds:

        assert ds["mean_doppler_velocity"].dims == ("elevation", "range")
        assert ds["mean_doppler_velocity"].max() == 19.5306
        # sweep_mode is str, so the RHI gets elevation as ray dimension (#651)
        assert ds.sweep_mode.item() == "rhi"
        xd.util.extract_angle_parameters(ds)
        # the elevation of an RHI changes from ray to ray, the azimuth stays and
        # no ray is a transition (#593)
        assert (ds.azimuth == ds.sweep_fixed_angle).all()
        assert not ds.antenna_transition.any()


def test_hpl_rhi_to_cfradial2(hpl_file1, tmp_path):
    # the export of an RHI raised while sweep_mode was bytes (#651)
    path = tmp_path / "rhi.nc"
    with xd.open_datatree(hpl_file1, engine="hpl") as dtree:
        xd.io.to_cfradial2(dtree, path)
    with xd.open_datatree(path, engine="cfradial2", ray_dim="auto") as dtree:
        ds = dtree["sweep_0"].dataset
        assert ds.sweep_mode.item() == "rhi"
        assert ds.mean_doppler_velocity.dims == ("elevation", "range")


def test_hpl_open_mfdataset_context_manager(hpl_file1):
    with open_mfdataset(
        [hpl_file1],
        engine="hpl",
        concat_dim="volume_time",
        combine="nested",
        group="sweep_0",
    ) as ds:
        assert ds is not None
        # closer must exist while inside context
        assert callable(getattr(ds, "_close", None))


def test_hpl_dataset_has_close(hpl_file1):
    ds = open_dataset(hpl_file1, engine="hpl", group="sweep_0")
    assert callable(getattr(ds, "_close", None))
    ds.close()


def test_open_hpl_datatree(hpl_file2):
    # Define the kwargs to pass into the function
    kwargs = {
        "sweep": [0, 1, 2, 3, 4, 5, 6, 7, 8],
        "ray_dim": "auto",
        "site_as_coords": True,
        "backend_kwargs": {
            "latitude": 41.24276244459537,
            "longitude": -70.1070364814594,
        },
    }

    # Call the function with an actual HPL file
    dtree = xd.io.open_hpl_datatree(hpl_file2, **kwargs)

    # Assertions
    assert isinstance(dtree, DataTree), "Expected a DataTree instance"
    subtree_paths = [n.path for n in dtree.subtree]
    assert "/" in subtree_paths, "Root group should be present in the DataTree"
    # optional_groups=False by default: metadata subgroups should NOT be present
    assert "radar_parameters" not in dtree.children
    assert "georeferencing_correction" not in dtree.children
    assert "radar_calibration" not in dtree.children

    # Verify that each sweep group is attached correctly (e.g., "/sweep_0")
    sweep_groups = [key for key in dtree.match("sweep_*")]
    assert len(sweep_groups) == 9, "Expected nine sweep groups in the DataTree"

    # Verify a sample variable in one of the sweep groups
    sample_sweep = sweep_groups[0]
    assert (
        len(dtree[sample_sweep].data_vars) == 13
    ), f"Expected data variables in {sample_sweep}"
    assert (
        "mean_doppler_velocity" in dtree[sample_sweep].data_vars
    ), f"mean_doppler_velocity should be a data variable in {sample_sweep}"
    assert dtree[sample_sweep]["mean_doppler_velocity"].dims == ("azimuth", "range")
    assert dtree[sample_sweep]["mean_doppler_velocity"].max() == pytest.approx(
        19.5306, rel=1e-3
    )
    # all 20 rays of the first sweep (#430)
    assert dtree[sample_sweep]["mean_doppler_velocity"].shape == (20, 400)
    # Station coords should be on root as coordinates, NOT on sweeps
    assert "latitude" in dtree.dataset.coords
    assert "longitude" in dtree.dataset.coords
    assert "altitude" in dtree.dataset.coords
    assert "latitude" not in dtree.dataset.data_vars

    # Validate attributes
    assert len(dtree.attrs) == 9


def test_open_hpl_datatree_optional_groups(hpl_file2):
    """Test that optional_groups=True includes metadata subgroups."""
    dtree = xd.io.open_hpl_datatree(hpl_file2, optional_groups=True)
    assert "radar_parameters" in dtree.children
    assert "georeferencing_correction" in dtree.children
    assert "radar_calibration" in dtree.children


@pytest.fixture
def hpl_fname(request):
    return request.getfixturevalue(request.param)


@pytest.mark.parametrize(
    "file_fixture",
    ["hpl_file2", "hpl_file1"],
)
def test_hpl_sweep_metadata(file_fixture, request):
    # mandatory sweep metadata (FM301 Table 301-7a), follow_mode and prt_mode
    # are not in the file and are "not_set", as for the other readers (#451)
    filename = request.getfixturevalue(file_fixture)
    dtree = xd.io.open_hpl_datatree(filename)
    ds = dtree["sweep_0"].to_dataset()
    assert xd.model.required_sweep_metadata_vars.issubset(ds.variables)
    assert ds["follow_mode"].values == "not_set"
    assert ds["prt_mode"].values == "not_set"
    # str as for the other readers, not bytes
    assert ds["follow_mode"].dtype.kind == ds["prt_mode"].dtype.kind == "U"


def test_open_hpl_datatree_sweeps(hpl_file1):
    # RHI with 361 rays, the last ray of the sweep is kept (#430)
    dtree = xd.io.open_hpl_datatree(hpl_file1)
    ds = dtree["sweep_0"].dataset
    assert ds.mean_doppler_velocity.shape == (361, 833)
    assert int(ds.sweep_number) == 0

    dtree = xd.io.open_hpl_datatree(hpl_file1)
    sweeps = [k for k in dtree.children if k.startswith("sweep_")]
    assert [int(dtree[k].dataset.sweep_number) for k in sweeps] == list(
        range(len(sweeps))
    )
    assert list(dtree.dataset.sweep_group_name.values) == sweeps


def _modified_hpl(src, dst, extra_header=False, drop_last_line=False):
    with open(src) as f:
        lines = f.readlines()
    if extra_header:
        lines.insert(11, "Some new header line:\tvalue\n")
    if drop_last_line:
        lines = lines[:-1]
    with open(dst, "w") as f:
        f.writelines(lines)
    return dst


def test_hpl_header_length(hpl_file1, tmp_path):
    # header length is taken from the "****" separator
    path = _modified_hpl(hpl_file1, tmp_path / "extra.hpl", extra_header=True)
    ds = xr.open_dataset(path, engine="hpl")
    assert ds.mean_doppler_velocity.shape == (361, 833)
    xr.testing.assert_equal(
        ds.mean_doppler_velocity,
        xr.open_dataset(hpl_file1, engine="hpl").mean_doppler_velocity,
    )


def test_hpl_line_count_mismatch(hpl_file1, tmp_path):
    path = _modified_hpl(hpl_file1, tmp_path / "broken.hpl", drop_last_line=True)
    with pytest.raises(ValueError, match="does not match the expected format"):
        xr.open_dataset(path, engine="hpl")


def test_open_dataset_hpl_binary_iobase(hpl_file1):
    with open(hpl_file1, "rb") as fh:
        buf = io.BytesIO(fh.read())
    ds = xr.open_dataset(buf, engine="hpl")
    assert ds.mean_doppler_velocity.shape == (361, 833)


def test_hpl_unsupported_input():
    from xradar.io.backends.hpl import HplFile

    with pytest.raises(TypeError, match="Unsupported input type"):
        HplFile(12345)


def _write_hpl(path, rays, ngates=2):
    """Write a minimal Halo .hpl file, rays as (azimuth, elevation)."""
    header = [
        f"Filename:\t{path.name}",
        "System ID:\t1",
        f"Number of gates:\t{ngates}",
        "Range gate length (m):\t30.0",
        "Gate length (pts):\t10",
        "Pulses/ray:\t1000",
        "No. of waypoints in file:\t3",
        "Scan type:\tUser file 1 - csm",
        "Focus range:\t65535",
        "Start time:\t20231003 14:01:31.40",
        "Resolution (m/s):\t0.0760",
        "Range of measurement (center of gate) = (range gate + 0.5) * Gate length",
        "Data line 1: Decimal time (hours)  Azimuth (degrees)  Elevation (degrees) "
        "Pitch (degrees) Roll (degrees)",
        "f9.6,1x,f6.2,1x,f6.2",
        "Data line 2: Range Gate  Doppler (m/s)  Intensity (SNR + 1)  "
        "Beta (m-1 sr-1)",
        "i3,1x,f6.4,1x,f8.6,1x,e12.6 - repeat for no. gates",
        "****",
    ]
    lines = []
    for i, (az, el) in enumerate(rays):
        lines.append(f"{14.03 + i * 0.001:.8f} {az:6.2f} {el:6.2f} 0.00 0.00")
        for gate in range(ngates):
            lines.append(f"{gate:3d} 1.0000 1.050000  1.000000E-6")
    path.write_text("\n".join(header + lines) + "\n")
    return path


def test_open_hpl_datatree_single_ray_sweeps(tmp_path):
    # custom scan: RHI up, azimuth move at constant elevation, RHI down.
    # It is split into sweeps of a single ray, which were empty and made
    # opening fail (#303)
    up = [(255.0, el) for el in np.arange(0, 40.01, 0.55)]
    move = [(az, 40.0) for az in np.arange(255.5, 265.0, 0.55)]
    down = [(265.0, el) for el in np.arange(40, -0.01, -0.55)]
    path = _write_hpl(tmp_path / "csm.hpl", up + move + down)
    dtree = xd.io.open_hpl_datatree(str(path))
    sweeps = [k for k in dtree.children if k.startswith("sweep_")]
    nrays = [dtree[k].dataset.mean_doppler_velocity.shape[0] for k in sweeps]
    assert min(nrays) >= 1
    assert [int(dtree[k].dataset.sweep_number) for k in sweeps] == list(
        range(len(sweeps))
    )


def _rhi(azimuth, off):
    # RHI from 0 to 18 degrees elevation, the ray at 10 degrees at another azimuth
    rays = [(azimuth, el) for el in range(0, 20, 2)]
    rays[5] = (off, 10)
    return rays


@pytest.mark.parametrize(
    "rays, kwargs, fixed, coord, flagged",
    [
        pytest.param(
            [(az, 2.5 if az == 40 else 2.0) for az in range(0, 100, 10)]
            + [(az, 4.0) for az in range(10)],
            {},
            2.0,
            "elevation",
            [2.5],
            id="ppi-off-the-fixed-elevation",
        ),
        pytest.param(_rhi(90.0, 95.0), {}, 90.0, "azimuth", [95.0], id="rhi-off"),
        pytest.param(
            _rhi(90.0, 90.5),
            {"transition_threshold_azi": 0.4},
            90.0,
            "azimuth",
            [90.5],
            id="rhi-off-by-more-than-the-threshold",
        ),
        pytest.param(
            _rhi(90.0, 90.5),
            {"transition_threshold_azi": 1.0},
            90.0,
            "azimuth",
            [],
            id="rhi-off-within-the-threshold",
        ),
        pytest.param(
            _rhi(0.0, 359.9),
            {"transition_threshold_azi": 0.5},
            0.0,
            "azimuth",
            [],
            id="rhi-north-within-the-threshold",
        ),
    ],
)
def test_hpl_antenna_transition(tmp_path, rays, kwargs, fixed, coord, flagged):
    # a ray is flagged when it is off the fixed angle of its sweep (#593)
    path = _write_hpl(tmp_path / "scan.hpl", rays)
    with xd.open_datatree(path, engine="hpl", **kwargs) as dtree:
        ds = dtree["sweep_0"].to_dataset()
        assert float(ds.sweep_fixed_angle) == fixed
        # by angle: the sweep comes sorted along its first dimension
        np.testing.assert_array_equal(
            ds.antenna_transition.values, np.isin(ds[coord].values, flagged)
        )


def _sweeps(path, **kwargs):
    with xd.open_datatree(path, engine="hpl", **kwargs) as dtree:
        names = [k for k in dtree.children if k.startswith("sweep_")]
        return [
            (
                float(dtree[k].sweep_fixed_angle),
                dtree[k].to_dataset().elevation.values.tolist(),
                dtree[k].to_dataset().azimuth.values.tolist(),
            )
            for k in names
        ]


def test_hpl_antenna_moves_down(tmp_path):
    # the elevations passed on the way down are no sweeps (#595)
    ppi = lambda el, az0: [(az, el) for az in range(az0, az0 + 50, 10)]  # noqa: E731
    down = ppi(4.0, 0) + [(50.0, 3.4), (55.0, 2.7)] + ppi(2.0, 60)
    up = ppi(2.0, 0) + [(50.0, 2.7), (55.0, 3.4)] + ppi(4.0, 60)
    for name, rays, fixed in [("down", down, [4.0, 2.0]), ("up", up, [2.0, 4.0])]:
        sweeps = _sweeps(_write_hpl(tmp_path / f"{name}.hpl", rays))
        assert [s[0] for s in sweeps] == fixed
        assert [len(s[1]) for s in sweeps] == [5, 5]


def test_hpl_antenna_comes_back_to_an_elevation(tmp_path):
    # 2, 4 and 2 degrees again are three sweeps, no ray is in two of them (#596)
    rays = [(az, el) for el in (2.0, 4.0, 2.0) for az in range(0, 50, 10)]
    sweeps = _sweeps(_write_hpl(tmp_path / "back.hpl", rays))
    assert [s[0] for s in sweeps] == [2.0, 4.0, 2.0]
    assert [s[1] for s in sweeps] == [[el] * 5 for el in (2.0, 4.0, 2.0)]
    assert [s[2] for s in sweeps] == [[0.0, 10.0, 20.0, 30.0, 40.0]] * 3


def test_hpl_wobble_does_not_split_a_sweep(tmp_path):
    # a ray off the elevation which is no fixed angle stays in its sweep (#596)
    rays = [(az, 2.5 if az == 40 else 2.0) for az in range(0, 100, 10)]
    sweeps = _sweeps(_write_hpl(tmp_path / "wobble.hpl", rays + [(0.0, 4.0)] * 2))
    assert [s[0] for s in sweeps] == [2.0, 4.0]
    assert len(sweeps[0][1]) == 10


def test_hpl_two_rhis_at_different_azimuths(tmp_path):
    # both RHIs are opened (#597)
    rays = [(90.0, el) for el in range(0, 50, 10)] + [
        (180.0, el) for el in range(0, 50, 10)
    ]
    path = _write_hpl(tmp_path / "rhi2.hpl", rays)
    with xd.open_datatree(path, engine="hpl") as dtree:
        names = [k for k in dtree.children if k.startswith("sweep_")]
        assert names == ["sweep_0", "sweep_1"]
        for name, azimuth in zip(names, (90.0, 180.0)):
            ds = dtree[name].to_dataset()
            assert float(ds.sweep_fixed_angle) == azimuth
            assert int(ds.sweep_number) == int(name[-1])
            np.testing.assert_array_equal(ds.elevation.values, np.arange(0, 50, 10))
    # one engine call per group reads them as well
    with xr.open_dataset(path, engine="hpl", group="sweep_1") as ds:
        assert float(ds.sweep_fixed_angle) == 180.0


def test_hpl_comes_back_through_slew_rays(tmp_path):
    # rays on the way between 2 and 4 degrees belong to no sweep (#596)
    ppi = lambda el: [(az, el) for az in range(0, 50, 10)]  # noqa: E731
    slew = lambda *els: [(0.0, el) for el in els]  # noqa: E731
    rays = ppi(2.0) + slew(2.7, 3.4) + ppi(4.0) + slew(3.4, 2.7) + ppi(2.0)
    sweeps = _sweeps(_write_hpl(tmp_path / "slew.hpl", rays))
    assert [s[0] for s in sweeps] == [2.0, 4.0, 2.0]
    assert [len(s[1]) for s in sweeps] == [5, 5, 5]
    assert all(set(s[1]) == {s[0]} for s in sweeps)


def test_hpl_jitter_does_not_split_a_ppi(tmp_path):
    # a steady antenna near a rounding edge flips between two rounded values
    el = [2.04, 2.06, 2.06, 2.04, 2.06, 2.06, 2.04, 2.04, 2.06, 2.06]
    rays = [(10.0 * i, e) for i, e in enumerate(el)]
    rays += [(10.0 * i, e + 2.0) for i, e in enumerate(el)]
    sweeps = _sweeps(_write_hpl(tmp_path / "jitter.hpl", rays))
    assert [len(s[1]) for s in sweeps] == [10, 10]


def test_hpl_jitter_does_not_split_an_rhi(tmp_path):
    rays = [(90.0, 0.0), (90.0, 10.0), (90.1, 20.0), (90.1, 30.0), (90.0, 40.0)]
    sweeps = _sweeps(_write_hpl(tmp_path / "rhi_jitter.hpl", rays))
    assert [s[0] for s in sweeps] == [90.0]
    assert [len(s[1]) for s in sweeps] == [5]
    # north: 0.0 and 359.9 are the same azimuth
    rays = [(0.0, 0.0), (0.0, 10.0), (359.9, 20.0), (359.9, 30.0), (0.0, 40.0)]
    sweeps = _sweeps(_write_hpl(tmp_path / "rhi_north.hpl", rays))
    assert [len(s[1]) for s in sweeps] == [5]


def test_hpl_larger_threshold_keeps_all_rays(tmp_path):
    # the thresholds find the sweeps of the group names as well
    el = [2.0, 2.3, 2.3, 2.0, 2.3, 2.3, 2.0, 2.0, 2.3, 2.3]
    rays = [(10.0 * i, e) for i, e in enumerate(el)]
    path = _write_hpl(tmp_path / "threshold.hpl", rays)
    for kwargs in ({}, {"transition_threshold_el": 0.5}):
        with xd.open_datatree(path, engine="hpl", **kwargs) as dtree:
            names = [k for k in dtree.children if k.startswith("sweep_")]
            total = sum(dtree[k].to_dataset().sizes["azimuth"] for k in names)
            assert total == 10, kwargs
    with xd.open_datatree(
        path, engine="hpl", transition_threshold_el=0.5, sweep=[0]
    ) as dtree:
        assert dtree["sweep_0"].to_dataset().sizes["azimuth"] == 10
