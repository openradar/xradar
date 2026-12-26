#!/usr/bin/env python
# Copyright (c) 2026, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

from importlib.metadata import version

import h5py
import numpy as np
import pytest
import xarray as xr

import xradar as xd
from xradar import model
from xradar.io.backends import cfradial2 as cf2
from xradar.io.export import cfradial2 as export_cf2


def _write_institutional_cfradial2(outfile):
    root = xr.Dataset(
        data_vars={
            "sweep_group_name": ("nsweep", np.array(["sweep_0000"], dtype=str)),
        },
        attrs={
            "Conventions": "CF-1.7, Cf/Radial",
            "version": "2.0",
            "title": "Radar CfRadial2 Dataset",
            "history": "created for test",
            "RadarName": "test-radar",
            "Latitude": 50.0,
            "Longitude": 8.0,
            "Height": 100.0,
        },
    )

    sweep = xr.Dataset(
        data_vars={
            "time_us": (
                "ntime",
                np.array(
                    ["2025-05-01T00:00:00", "2025-05-01T00:00:01"],
                    dtype="datetime64[ns]",
                ),
            ),
            "range_m": ("nrange", np.array([50.0, 150.0], dtype="float32")),
            "azimuth_deg": ("ntime", np.array([0.0, 1.0], dtype="float32")),
            "elevation_deg": ("ntime", np.array([2.0, 2.0], dtype="float32")),
            "DBZ": (
                ("ntime", "nrange"),
                np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32"),
            ),
            "carrier_frequency_hz": (
                "ntime",
                np.array([2.8e9, 2.8e9], dtype="float64"),
            ),
        },
        attrs={"ScanType": 2},
    )

    tree = xr.DataTree.from_dict({"/": root, "sweep_0000": sweep})
    tree.to_netcdf(outfile, engine="netcdf4")


def _make_selection_tree():
    return xr.DataTree.from_dict(
        {
            "/": xr.Dataset(),
            "sweep_0": xr.Dataset(),
            "sweep_0002": xr.Dataset(),
            "sweep_10": xr.Dataset(),
        }
    )


@pytest.fixture
def minimal_dtree():
    # Minimal root-level history is needed because cfradial2 export appends to it.
    return xr.DataTree.from_dict(
        {"/": xr.Dataset(attrs={"history": "created for test"})}
    )


def test_open_cfradial2_roundtrip(cfradial1_file, temp_file, closing):
    outfile = temp_file.with_suffix(".nc")
    with xd.io.open_cfradial1_datatree(cfradial1_file, ray_dim="time") as dtree:
        xd.io.to_cfradial2(dtree.copy(), outfile, engine="netcdf4")
        expected = (
            dtree["sweep_0"]
            .dataset["DBZ"]
            .drop_vars(["latitude", "longitude", "altitude"], errors="ignore")
            .load()
        )

    dtree2 = closing(xd.io.open_cfradial2_datatree(outfile, engine="netcdf4"))

    assert isinstance(dtree2, xr.DataTree)
    assert "sweep_0" in dtree2.children
    assert "DBZ" in dtree2["sweep_0"].data_vars
    # cfradial1 attaches station coords to each sweep; cfradial2 places them
    # at root only, so ``expected`` drops them for the DBZ comparison.
    xr.testing.assert_equal(expected, dtree2["sweep_0"].dataset["DBZ"])
    assert "latitude" in dtree2.dataset.coords
    assert dtree2.dataset["latitude"].attrs["standard_name"] == "latitude"
    assert (
        dtree2["sweep_0"].dataset["range"].attrs["standard_name"]
        == "projection_range_coordinate"
    )
    assert "coordinates" in dtree2["sweep_0"].dataset["DBZ"].attrs
    dtree2.close()


def test_open_cfradial2_sweep_selection_and_ray_dim(cfradial1_file, temp_file, closing):
    outfile = temp_file.with_suffix(".nc")
    with xd.io.open_cfradial1_datatree(cfradial1_file, ray_dim="time") as dtree:
        xd.io.to_cfradial2(dtree.copy(), outfile, engine="netcdf4")

    dtree2 = closing(
        xd.io.open_cfradial2_datatree(
            outfile, engine="netcdf4", sweep=1, ray_dim="auto"
        )
    )

    assert list(dtree2.children) == ["sweep_0"]
    assert "time" not in dtree2["sweep_0"].dims
    assert ("azimuth" in dtree2["sweep_0"].dims) or (
        "elevation" in dtree2["sweep_0"].dims
    )
    assert dtree2.dataset["sweep_group_name"].item() == "sweep_0"
    dtree2.close()


def test_open_cfradial2_normalizes_common_aliases(temp_file, closing):
    outfile = temp_file.with_suffix(".nc")
    _write_institutional_cfradial2(outfile)

    with pytest.warns(
        UserWarning, match="renumbered into sequential `sweep_<n>` order"
    ):
        dtree = closing(xd.io.open_cfradial2_datatree(outfile, engine="netcdf4"))

    sweep = dtree["sweep_0"].dataset
    assert "time" in sweep.coords
    assert "range" in sweep.coords
    assert "azimuth" in sweep.coords
    assert "elevation" in sweep.coords
    assert "frequency" in sweep.coords
    dtree.close()
    assert sweep["sweep_number"].item() == 0
    assert sweep["sweep_mode"].item() == "azimuth_surveillance"
    assert sweep["follow_mode"].item() == "none"
    assert sweep["prt_mode"].item() == "fixed"
    assert dtree.dataset["sweep_group_name"].item() == "sweep_0"
    assert dtree.dataset.coords["latitude"].item() == 50.0
    assert dtree.attrs["instrument_name"] == "test-radar"
    assert sweep["time"].attrs["standard_name"] == "time"
    assert sweep["azimuth"].attrs["axis"] == "radial_azimuth_coordinate"
    assert sweep["DBZ"].attrs["coordinates"] == "elevation azimuth range"
    dtree.close()


def test_open_cfradial2_invalid_path():
    with pytest.raises(FileNotFoundError):
        xd.io.open_cfradial2_datatree("missing-cfradial2-file.nc")


def test_open_dataset_sweep_group(cfradial2_file):
    """`xr.open_dataset(engine="cfradial2", group="sweep_0")` returns a normalized sweep."""
    with xr.open_dataset(cfradial2_file, engine="cfradial2", group="sweep_0") as ds:
        assert "azimuth" in ds.coords
        assert "range" in ds.coords


def test_open_dataset_missing_group_raises(cfradial2_file):
    """`xr.open_dataset(engine="cfradial2", group="sweep_99")` raises ValueError."""
    with pytest.raises(ValueError, match="missing from file"):
        xr.open_dataset(cfradial2_file, engine="cfradial2", group="sweep_99")


def test_xr_open_datatree_cfradial2_engine(cfradial2_file):
    """End-to-end: `xr.open_datatree(file, engine="cfradial2")` returns a DataTree."""
    with xr.open_datatree(cfradial2_file, engine="cfradial2") as dtree:
        assert isinstance(dtree, xr.DataTree)
        assert any(name.startswith("sweep_") for name in dtree.children)


def test_xd_open_datatree_cfradial2_engine(cfradial2_file):
    """End-to-end: `xd.open_datatree(file, engine="cfradial2")` returns a DataTree."""
    with xd.open_datatree(cfradial2_file, engine="cfradial2") as dtree:
        assert isinstance(dtree, xr.DataTree)
        assert any(name.startswith("sweep_") for name in dtree.children)


@pytest.mark.parametrize(
    ("available", "expected_engine"),
    [
        ("netCDF4", "netcdf4"),
        ("h5netcdf", "h5netcdf"),
    ],
)
def test_to_cfradial2_selects_default_engine(
    monkeypatch, tmp_path, available, expected_engine, minimal_dtree
):
    # monkeypatch has_import to simulate different available engines, and ensure that the expected one is selected when engine=None
    monkeypatch.setattr(export_cf2, "has_import", lambda name: name == available)

    # monkeypatch DataTree.to_netcdf to avoid writing a real file and let the test intercept the `engine` argument
    seen = {}

    def _capture_to_netcdf(self, filename, engine=None, **kwargs):
        seen["engine"] = engine

    monkeypatch.setattr(xr.DataTree, "to_netcdf", _capture_to_netcdf, raising=True)

    # call to_cfradial2 with engine=None, which should trigger the default engine selection logic
    export_cf2.to_cfradial2(minimal_dtree.copy(), tmp_path / "out.nc", engine=None)

    # does the intercepted call to to_netcdf have the expected engine ?
    assert seen["engine"] == expected_engine


def test_to_cfradial2_global_attrs(temp_file, minimal_dtree):
    # Export a minimal DataTree to a CfRadial2 file
    outfile = temp_file.with_suffix(".nc")
    export_cf2.to_cfradial2(minimal_dtree.copy(), outfile, engine="netcdf4")

    # Open the exported file with xarray and extract global attributes
    with xr.open_dataset(outfile, group="/", engine="netcdf4") as exported_root:
        exported_global_attrs = exported_root.attrs

    # Get the xradar version for comparison
    xradar_version = version("xradar")

    # Assert the global attributes are as expected
    assert exported_global_attrs["Conventions"] == "Cf/Radial"
    assert exported_global_attrs["version"] == "2.0"
    assert (
        exported_global_attrs["history"]
        == f"created for test: xradar v{xradar_version} CfRadial2 export"
    )


@pytest.mark.parametrize("deepcopy", [False, True])
def test_to_cfradial2_global_attrs_override(temp_file, minimal_dtree, deepcopy):
    # global_attrs should overwrite attrs set by to_cfradial2 itself (Conventions)
    # as well as add attrs not present at all beforehand (title)
    global_attrs = {
        "Conventions": "CF-1.8, WMO CF-1.0, ACDD-1.3",
        "title": "Python xradar test cfradial2 file.",
    }

    outfile = temp_file.with_suffix(".nc")
    export_cf2.to_cfradial2(
        minimal_dtree.copy(), outfile, engine="netcdf4", global_attrs=global_attrs
    )

    with xr.open_dataset(outfile, group="/", engine="netcdf4") as exported_root:
        exported_global_attrs = exported_root.attrs

    assert exported_global_attrs["Conventions"] == global_attrs["Conventions"]
    assert exported_global_attrs["title"] == global_attrs["title"]
    # version and history should still be set as usual, unaffected by global_attrs
    assert exported_global_attrs["version"] == "2.0"
    assert "CfRadial2 export" in exported_global_attrs["history"]


@pytest.mark.parametrize("deepcopy", [False, True])
def test_to_cfradial2_preserves_input_dtree(odim_file, temp_file, deepcopy):
    with xd.io.open_odim_datatree(odim_file) as dtree:
        dtree_original = dtree.copy(deep=True)

        outfile = temp_file.with_suffix(".nc")
        export_cf2.to_cfradial2(dtree, outfile, engine="netcdf4", deepcopy=deepcopy)

        xr.testing.assert_identical(dtree, dtree_original)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("sweep_0002", "sweep_2"),
        ("sweep_x", "sweep_x"),
        ("root", "root"),
    ],
)
def test_cfradial2_helper_normalize_sweep_name(name, expected):
    assert cf2._normalize_sweep_name(name) == expected


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        (None, ["sweep_0", "sweep_2", "sweep_10"]),
        ("sweep_0002", ["sweep_2"]),
        (10, ["sweep_10"]),
        ([0, "sweep_0002"], ["sweep_0", "sweep_2"]),
    ],
)
def test_cfradial2_helper_selection(selection, expected):
    tree = _make_selection_tree()
    assert cf2._iter_selected_sweeps(tree, selection) == expected


def test_cfradial2_helper_selection_error():
    tree = _make_selection_tree()

    with pytest.raises(TypeError):
        cf2._iter_selected_sweeps(tree, 1.5)


def test_cfradial2_helper_sweep_group_name_missing_group():
    root = xr.Dataset(
        {"sweep_group_name": ("sweep", np.array(["Sweep_7-1", "Sweep_7-2"]))}
    )
    tree = xr.DataTree.from_dict({"/": root, "Sweep_7-1": xr.Dataset()})

    with pytest.warns(UserWarning, match=r"missing: \['Sweep_7-2'\]"):
        available = cf2._available_sweeps(tree)
    assert list(available.values()) == ["Sweep_7-1"]


def test_cfradial2_helper_root_and_subgroup_normalization():
    root = xr.Dataset(
        data_vars={
            "status_xml": ((), "ok"),
            "sweep_group_name": ("sweep", np.array(["legacy"], dtype=str)),
        },
        coords={
            "sweep_fixed_angle": ("sweep", np.array([0.5], dtype="float32")),
        },
        attrs={
            "RadarName": "root-radar",
            "Latitude": 1.0,
            "Longitude": 2.0,
            "Height": 3.0,
            "comment": "keep",
            "foo": "drop",
        },
    )
    sweep = xr.Dataset(
        data_vars={
            "fixed_angle": ((), 1.5),
            "time": ("time", np.array(["2025-01-01"], dtype="datetime64[ns]")),
        }
    )

    out = cf2._normalize_root_dataset(root, ["sweep_0"], [sweep], optional=False)

    assert out.attrs["instrument_name"] == "root-radar"
    assert "foo" not in out.attrs
    assert "status_xml" not in out.data_vars
    assert out["sweep_group_name"].item() == "sweep_0"
    assert out["sweep_fixed_angle"].item() == pytest.approx(1.5)
    assert "latitude" in out.coords

    sub = xr.DataTree(
        xr.Dataset(
            data_vars={"radar_rx_bandwidth": ((), 42.0), "other": ((), 1.0)},
            attrs={"drop": "me"},
        ),
        name="radar_parameters",
    )
    normalized_sub = cf2._normalize_subgroup(sub, cf2._SUBGROUPS["radar_parameters"])
    assert "radar_receiver_bandwidth" in normalized_sub.data_vars
    assert normalized_sub.attrs == {}


def test_cfradial2_helper_root_fixed_angle_precedence_warning():
    root = xr.Dataset()
    sweep = xr.Dataset(
        data_vars={
            "sweep_fixed_angle": ((), 1.0),
            "fixed_angle": ((), 2.0),
            "elevation": ("time", np.array([3.0], dtype="float32")),
            "azimuth": ("time", np.array([4.0], dtype="float32")),
            "time": ("time", np.array(["2025-01-01"], dtype="datetime64[ns]")),
        }
    )

    with pytest.warns(UserWarning, match="multiple fixed-angle candidates"):
        out = cf2._normalize_root_dataset(root, ["sweep_0"], [sweep], optional=True)

    assert out["sweep_fixed_angle"].item() == pytest.approx(1.0)


def test_cfradial2_helper_sweep_normalization_branches():
    ds = xr.Dataset(
        data_vars={
            "azimuth": ("azimuth", np.array([0.0, 1.0], dtype="float32")),
            "elevation": ("azimuth", np.array([2.0, 2.0], dtype="float32")),
            "fixed_angle": ((), 2.0),
            "DBZ": (("azimuth", "range"), np.ones((2, 2), dtype="float32")),
            "scalar_junk": ((), 99),
        },
        coords={"range": ("range", np.array([100.0, 200.0], dtype="float32"))},
        attrs={"sweep_mode": "rhi"},
    )

    out = cf2._normalize_sweep_dataset(ds, "sweep_3", ray_dim="time", optional=False)
    assert "time" in out.dims
    assert out["sweep_mode"].item() == "rhi"
    assert out["sweep_fixed_angle"].item() == pytest.approx(2.0)
    assert "frequency" in out.coords
    assert "scalar_junk" not in out.data_vars

    no_range = xr.Dataset({"foo": ("x", np.array([1, 2]))})
    assert cf2._derive_range_attrs(no_range).identical(no_range)

    assert (
        cf2._infer_sweep_mode(xr.Dataset(attrs={"sweep_mode": "manual_ppi"}))
        == "manual_ppi"
    )
    assert cf2._infer_sweep_mode(xr.Dataset(attrs={"ScanType": 1})) == "rhi"


def test_open_cfradial2_optional_groups_and_missing_root_warning(temp_file, closing):
    outfile = temp_file.with_suffix(".nc")

    root = xr.Dataset(attrs={"RadarName": "warn-radar"})
    sweep = xr.Dataset(
        data_vars={
            "time_us": (
                "ntime",
                np.array(
                    ["2025-05-01T00:00:00", "2025-05-01T00:00:01"],
                    dtype="datetime64[ns]",
                ),
            ),
            "range_m": ("nrange", np.array([50.0, 150.0], dtype="float32")),
            "azimuth_deg": ("ntime", np.array([0.0, 1.0], dtype="float32")),
            "elevation_deg": ("ntime", np.array([2.0, 2.0], dtype="float32")),
            "DBZ": (("ntime", "nrange"), np.ones((2, 2), dtype="float32")),
        }
    )
    radar_parameters = xr.Dataset(data_vars={"radar_rx_bandwidth": ((), 7.0)})
    tree = xr.DataTree.from_dict(
        {"/": root, "sweep_0": sweep, "radar_parameters": radar_parameters}
    )
    tree.to_netcdf(outfile, engine="netcdf4")

    with pytest.warns(
        UserWarning, match="could not fully normalize FM301 root variables"
    ):
        dtree = closing(
            xd.io.open_cfradial2_datatree(
                outfile, engine="netcdf4", optional_groups=True
            )
        )

    assert "radar_parameters" in dtree.children
    assert "radar_receiver_bandwidth" in dtree["radar_parameters"].data_vars
    dtree.close()

    with pytest.raises(ValueError, match="missing from file"):
        xd.io.open_cfradial2_datatree(outfile, engine="netcdf4", sweep="sweep_9")


@pytest.mark.parametrize("sweep", [{0}, range(1), (i for i in [0])])
def test_cfradial2_non_sequence_sweep_deprecated(cfradial2_file, sweep, closing):
    with pytest.warns(FutureWarning, match="pass a list or tuple") as record:
        dtree = closing(
            xd.open_datatree(cfradial2_file, engine="cfradial2", sweep=sweep)
        )
    assert list(dtree.match("sweep_*")) == ["sweep_0"]
    deprecation_warnings = [
        x
        for x in record
        if issubclass(x.category, FutureWarning)
        and "pass a list or tuple" in str(x.message)
    ]
    assert len(deprecation_warnings) == 1
    assert deprecation_warnings[0].filename == __file__
    dtree.close()


def test_cfradial2_non_sequence_sweep_warning_points_at_caller(cfradial2_file, closing):
    # same through xarray's entry point, which is one call deeper
    with pytest.warns(FutureWarning, match="pass a list or tuple") as record:
        dtree = closing(xr.open_datatree(cfradial2_file, engine="cfradial2", sweep={0}))
    deprecation_warnings = [
        x
        for x in record
        if issubclass(x.category, FutureWarning)
        and "pass a list or tuple" in str(x.message)
    ]
    assert len(deprecation_warnings) == 1
    assert deprecation_warnings[0].filename == __file__
    dtree.close()


def _assert_same_tree(first, second):
    # the export appends to the history of the root on every write
    assert list(first.subtree_with_keys) and [
        p for p, _ in first.subtree_with_keys
    ] == [p for p, _ in second.subtree_with_keys]
    for (path, node1), (_, node2) in zip(
        first.subtree_with_keys, second.subtree_with_keys
    ):
        ds1 = node1.to_dataset(inherit=False).load()
        ds2 = node2.to_dataset(inherit=False).load()
        for ds in (ds1, ds2):
            ds.attrs.pop("history", None)
        xr.testing.assert_identical(ds1, ds2)


@pytest.mark.parametrize(
    "engine, file_fixture",
    [
        ("cfradial1", "cfradial1_file"),
        ("odim", "odim_file"),
        ("nexradlevel2", "nexradlevel2_file"),
        ("uf", "uf_file_1"),
    ],
)
def test_cfradial2_repeated_roundtrip_is_stable(
    engine, file_fixture, request, tmp_path
):
    # read -> write -> read must not change the datasets, however often it is
    # repeated; this includes data read back from a CfRadial2 file, which
    # keeps CF settings in the encoding (attributes and encoding must not clash)
    filename = request.getfixturevalue(file_fixture)
    trees = []
    with xd.open_datatree(filename, engine=engine) as source:
        current = source
        for i in range(3):
            outfile = tmp_path / f"roundtrip_{i}.nc"
            xd.io.to_cfradial2(current, outfile)
            current = xd.open_datatree(outfile, engine="cfradial2")
            trees.append(current)
    try:
        _assert_same_tree(trees[0], trees[1])
        _assert_same_tree(trees[1], trees[2])
    finally:
        for tree in trees:
            tree.close()


@pytest.mark.parametrize("ray_dim", ["time", "auto"])
@pytest.mark.parametrize(
    "engine, file_fixture, names",
    [
        (
            "cfradial1",
            "cfradial1_file",
            {
                "antenna_transition",
                "n_samples",
                "nyquist_velocity",
                "prt",
                "prt_ratio",
                "pulse_width",
                "scan_rate",
                "unambiguous_range",
            },
        ),
        ("odim", "odim_file", {"nyquist_velocity"}),
        ("gamic", "gamic_file", {"nyquist_velocity"}),
        (
            "nexradlevel2",
            "nexradlevel2_file",
            {"nyquist_velocity", "unambiguous_range"},
        ),
        ("hpl", "hpl_file2", {"antenna_transition"}),
        pytest.param(
            "imd",
            "imd_file",
            {
                "n_samples",
                "nyquist_velocity",
                "prt",
                "prt_ratio",
                "pulse_width",
                "rays_angle_resolution",
                "scan_rate",
                "unambiguous_range",
            },
            # get_azimuth_attrs warns for the azimuths of this file
            marks=pytest.mark.filterwarnings(
                "ignore:Mean of empty slice:RuntimeWarning"
            ),
        ),
    ],
)
def test_to_cfradial2_keeps_optional_sweep_metadata(
    engine, file_fixture, names, ray_dim, request, tmp_path, closing
):
    # CfRadial2 has them per ray, one value per sweep is written to every ray (#676)
    filename = request.getfixturevalue(file_fixture)
    source = closing(xd.open_datatree(filename, engine=engine))
    outfile = tmp_path / "out.nc"
    xd.io.to_cfradial2(source, outfile)
    result = closing(xd.open_datatree(outfile, engine="cfradial2", ray_dim=ray_dim))

    assert list(result.match("sweep_*")) == list(source.match("sweep_*"))
    for sweep in source.match("sweep_*"):
        expected = source[sweep].to_dataset().sortby("time")
        actual = result[sweep].to_dataset().sortby("time")
        assert names == set(expected) & xd.model.optional_sweep_metadata_vars
        assert names == set(actual) & xd.model.optional_sweep_metadata_vars
        for name in names:
            # the only one here that CfRadial2 defines per sweep
            dims = () if name == "rays_angle_resolution" else actual["time"].dims
            assert actual[name].dims == dims
            assert actual[name].dtype == expected[name].dtype
            assert actual[name].attrs == expected[name].attrs
            np.testing.assert_array_equal(
                actual[name], np.broadcast_to(expected[name], actual[name].shape)
            )
        # not CfRadial2 sweep variables
        assert not {"r_calib_index", "measured_transmit_power_h"} & set(actual)


def test_to_cfradial2_metadata_name_is_dimension(odim_file, tmp_path, closing):
    # prt(time) next to prt_sequence(time, prt): prt must not end up in time (#676)
    source = closing(xd.open_datatree(odim_file, engine="odim", sweep=[0]))
    sweep = source["sweep_0"].to_dataset()
    nrays = sweep.sizes["azimuth"]
    source["sweep_0"].dataset = sweep.assign(
        prt=("azimuth", np.linspace(2e-3, 1e-3, nrays)),
        prt_sequence=(("azimuth", "prt"), np.ones((nrays, 2))),
    )
    outfile = tmp_path / "out.nc"
    xd.io.to_cfradial2(source, outfile)
    result = closing(xd.open_datatree(outfile, engine="cfradial2"))["sweep_0"]

    expected = sweep.sortby("time")
    np.testing.assert_array_equal(result["time"], expected["time"])
    np.testing.assert_array_equal(result["azimuth"], expected["azimuth"])
    assert result["prt_sequence"].dims == ("time", "prt")


def test_to_cfradial2_per_ray_nyquist_velocity(nexradlevel2_file, tmp_path, closing):
    # the values stay on their rays, the export sorts the rays by time (#676)
    source = closing(
        xd.open_datatree(nexradlevel2_file, engine="nexradlevel2", sweep=[0])
    )
    sweep = source["sweep_0"].to_dataset()
    nyquist = np.where(sweep.azimuth < 90, 24.01, 8.81)
    source["sweep_0"].dataset = sweep.assign(nyquist_velocity=("azimuth", nyquist))
    outfile = tmp_path / "out.nc"
    xd.io.to_cfradial2(source, outfile)
    result = closing(xd.open_datatree(outfile, engine="cfradial2"))["sweep_0"]

    assert result["nyquist_velocity"].dims == ("time",)
    np.testing.assert_array_equal(
        result["nyquist_velocity"], np.where(result["azimuth"] < 90, 24.01, 8.81)
    )


def test_cfradial2_export_writes_sweep_group_names(odim_file, tmp_path):
    # some readers fill sweep_group_name with the sweep numbers, the file must
    # list the names of the sweep groups
    with xd.open_datatree(odim_file, engine="odim") as dtree:
        assert dtree.dataset["sweep_group_name"].dtype.kind not in "USO"
        numbers = dtree.dataset["sweep_group_name"].values.copy()
        outfile = tmp_path / "names.nc"
        xd.io.to_cfradial2(dtree, outfile)
        # the input is left alone
        np.testing.assert_array_equal(dtree.dataset["sweep_group_name"].values, numbers)
    with xr.open_datatree(outfile) as written:
        names = [str(n) for n in written.dataset["sweep_group_name"].values]
        assert names == [f"sweep_{i}" for i in range(len(numbers))]
        assert names == [k for k in written.children if k.startswith("sweep_")]


def test_cfradial2_resolve_attrs_encoding():
    times = np.array(["2026-01-01T00:00:00", "2026-01-01T00:00:01"], "datetime64[ns]")
    ds = xr.Dataset(
        {"DBZH": (("time", "range"), np.zeros((2, 3)))},
        coords={"time": times, "range": np.arange(3.0)},
    )
    # decoded times keep their units in the encoding, an attribute would make
    # the writer fail
    ds["time"].attrs["units"] = "seconds since 2026-01-01T00:00:00Z"
    ds["range"].attrs["units"] = "meters"
    original = ds["time"].attrs.copy()

    out = export_cf2._resolve_attrs_encoding(ds)

    assert "units" not in out["time"].attrs
    assert out["time"].encoding["units"] == "seconds since 2026-01-01T00:00:00Z"
    assert out["range"].attrs["units"] == "meters"
    # the input is not modified
    assert ds["time"].attrs == original

    # units already in the encoding win over the attribute
    ds = ds.copy()
    ds["time"].encoding["units"] = "seconds since 2000-01-01"
    out = export_cf2._resolve_attrs_encoding(ds)
    assert "units" not in out["time"].attrs
    assert out["time"].encoding["units"] == "seconds since 2000-01-01"


def test_cfradial2_reader_string_time_coverage_has_no_units(cfradial2_file):
    # time_coverage_* are ISO strings, a "units" attribute would make xarray
    # try to decode them as numbers when the written file is read again
    with xd.open_datatree(cfradial2_file, engine="cfradial2") as dtree:
        for name in ("time_coverage_start", "time_coverage_end"):
            if dtree.dataset[name].dtype.kind in "USO":
                assert "units" not in dtree.dataset[name].attrs


def test_cfradial2_reader_time_units(file_store, tmp_path):
    filename = file_store.fetch("cfrad2.20080604_002217_000_SPOL_v36_SUR.nc")
    # decoded time keeps "units" in the encoding only, else it can't be written
    with xd.open_datatree(filename, engine="cfradial2") as dtree:
        assert "units" not in dtree["sweep_0"]["time"].attrs
        dtree.to_netcdf(tmp_path / "out.nc")
    # undecoded time keeps the units of the file
    with xd.open_datatree(filename, engine="cfradial2", decode_times=False) as dtree:
        units = dtree["sweep_0"]["time"].attrs["units"]
        assert units == "seconds since 2008-06-04T00:15:03+00:00"


def test_cfradial2_reader_numeric_time_coverage_units(tmp_path):
    units = "seconds since 2026-01-01T00:00:00+00:00"
    time = np.datetime64("2026-01-01T00:00:00", "ns") + np.arange(2) * np.timedelta64(
        1, "s"
    )
    root = xr.Dataset(
        {"time_coverage_start": time[0], "time_coverage_end": time[-1]},
        coords={"latitude": 10.0, "longitude": 10.0, "altitude": 10.0},
    )
    sweep = xr.Dataset(
        {"DBZH": (("time", "range"), np.zeros((2, 3)))},
        coords={
            "time": time,
            "range": np.arange(3.0),
            "azimuth": ("time", np.arange(2.0)),
            "elevation": ("time", np.ones(2)),
        },
    )
    for var in (root["time_coverage_start"], root["time_coverage_end"], sweep["time"]):
        var.encoding["units"] = units
    path = tmp_path / "numeric_coverage.nc"
    xr.DataTree.from_dict({"/": root, "sweep_0": sweep}).to_netcdf(path)

    # decoded coverage keeps "units" in the encoding only, else it can't be written
    with xd.open_datatree(path, engine="cfradial2") as dtree:
        assert "units" not in dtree.dataset["time_coverage_start"].attrs
        dtree.to_netcdf(tmp_path / "out.nc")
    # undecoded coverage and time keep the units of the file
    with xd.open_datatree(path, engine="cfradial2", decode_times=False) as dtree:
        assert dtree.dataset["time_coverage_start"].attrs["units"] == units
        assert dtree["sweep_0"]["time"].attrs["units"] == units


def test_cfradial2_root_attrs_only_time_coverage_gets_string_time_attrs():
    # string typed variables other than time_coverage_* keep their own attributes
    ds = xr.Dataset(
        {
            "longitude": ((), "8.5"),
            "latitude": ((), 50.0),
            "time_coverage_start": ((), "2026-01-01T00:00:00Z"),
        }
    )
    out = cf2._normalize_root_attrs(ds)
    assert out["time_coverage_start"].attrs == {"standard_name": "time"}
    assert out["longitude"].attrs.get("standard_name") == "longitude"
    assert out["longitude"].attrs.get("units") == "degrees_east"
    assert out["latitude"].attrs.get("standard_name") == "latitude"


def test_cfradial2_export_bool_global_attrs(nexradlevel2_file, tmp_path):
    # netCDF attributes can't be bool (NEXRAD carries several)
    import netCDF4

    with xd.open_datatree(nexradlevel2_file, engine="nexradlevel2") as dtree:
        bools = [k for k, v in dtree.attrs.items() if isinstance(v, (bool, np.bool_))]
        assert bools
        outfile = tmp_path / "bools.nc"
        xd.io.to_cfradial2(dtree, outfile)
    with netCDF4.Dataset(outfile) as nc:
        for name in bools:
            assert nc.getncattr(name) in ("true", "false")


def _write_vendor_cfradial2(cfradial1_file, path, sweep_mode="rhi"):
    # CfRadial2 file with group names from `sweep_group_name` that are not
    # `sweep_<n>` (e.g. Vaisala WindCube "Sweep_<id>-<n>"), sweep_mode as
    # variable and fixed angles only in the root group
    import h5py

    dtree = xd.io.open_cfradial1_datatree(cfradial1_file)
    xd.io.to_cfradial2(dtree, path, engine="h5netcdf")
    nsweeps = len([k for k in dtree.children if k.startswith("sweep_")])
    names = [f"Sweep_7-{i + 1}" for i in range(nsweeps)]
    with h5py.File(path, "a") as f:
        for i, name in enumerate(names):
            f.move(f"sweep_{i}", name)
            grp = f[name]
            for var in ("sweep_fixed_angle", "fixed_angle"):
                if var in grp:
                    del grp[var]
            if "sweep_mode" in grp:
                del grp["sweep_mode"]
            grp.attrs.pop("sweep_mode", None)
            grp.create_dataset("sweep_mode", data=np.bytes_(sweep_mode))
        del f["sweep_group_name"]
        f.create_dataset(
            "sweep_group_name",
            data=np.array(names, dtype="S"),
        )
        f["sweep_group_name"].dims[0].attach_scale(f["sweep"])
    return names


def test_open_cfradial2_sweep_group_name(cfradial1_file, tmp_path):
    # sweeps are found via the root `sweep_group_name` (CfRadial 2.1)
    path = tmp_path / "vendor_cf2.nc"
    _write_vendor_cfradial2(cfradial1_file, path)
    root_fixed = xr.open_dataset(path, engine="h5netcdf").sweep_fixed_angle.values

    with pytest.warns(UserWarning, match="renumbered"):
        dtree = xd.io.open_cfradial2_datatree(path, engine="h5netcdf", ray_dim="auto")
    sweeps = [k for k in dtree.children if k.startswith("sweep_")]
    assert sweeps == [f"sweep_{i}" for i in range(len(root_fixed))]
    for i, sweep in enumerate(sweeps):
        ds = dtree[sweep].dataset
        # sweep_mode read from the variable -> elevation is the first dimension
        assert "elevation" in ds.dims
        assert str(ds.sweep_mode.values) == "rhi"
        # fixed angle taken from the root group
        assert float(ds.sweep_fixed_angle) == pytest.approx(root_fixed[i])

    # integer selection by position for non `sweep_<n>` group names
    with pytest.warns(UserWarning, match="renumbered"):
        one = xd.io.open_cfradial2_datatree(path, engine="h5netcdf", sweep=1)
    assert float(one["sweep_0"].dataset.sweep_fixed_angle) == pytest.approx(
        root_fixed[1]
    )


def test_open_cfradial2_no_sweeps(tmp_path):
    path = tmp_path / "no_sweeps.nc"
    xr.Dataset({"latitude": 1.0}).to_netcdf(path, engine="h5netcdf")
    with pytest.raises(ValueError, match="No sweep groups found"):
        xd.io.open_cfradial2_datatree(path, engine="h5netcdf")


def test_open_cfradial2_sweep_group_name_with_numbers(tmp_path):
    # some readers fill the root sweep_group_name with the sweep numbers, so
    # files written from their data hold no group names; the sweep_* groups
    # are used then
    nsweeps = 3
    root = xr.Dataset(
        {"sweep_group_name": ("sweep", np.arange(nsweeps))},
        coords={
            "latitude": 10.0,
            "longitude": 10.0,
            "altitude": 10.0,
        },
    )
    sweeps = {
        f"sweep_{i}": xr.Dataset(
            {"DBZH": (("time", "range"), np.zeros((4, 5)))},
            coords={
                "time": np.datetime64("2026-01-01T00:00:00", "ns")
                + np.arange(4) * np.timedelta64(1, "s"),
                "range": np.arange(5.0),
                "azimuth": ("time", np.arange(4.0)),
                "elevation": ("time", np.full(4, float(i))),
            },
        )
        for i in range(nsweeps)
    }
    path = tmp_path / "numbered.nc"
    xr.DataTree.from_dict({"/": root, **sweeps}).to_netcdf(path)

    with xd.open_datatree(path, engine="cfradial2") as dtree:
        assert list(dtree.match("sweep_*")) == [f"sweep_{i}" for i in range(nsweeps)]


def test_cfradial2_string_variables_are_decoded(file_store):
    # the char arrays of the file came back as bytes (#680)
    path = file_store.fetch("cfrad2.20080604_002217_000_SPOL_v36_SUR.nc")
    with xd.open_datatree(path, engine="cfradial2", optional_groups=True) as tree:
        for node in tree.subtree:
            for name, var in node.to_dataset(inherit=False).variables.items():
                assert var.dtype.kind != "S", (node.path, name)
        assert tree["time_coverage_start"].item() == "2008-06-04T00:15:03Z"
        assert tree["platform_type"].item() == "fixed"
        assert tree["sweep_0"]["prt_mode"].item() == "not_set"
    with xr.open_dataset(path, engine="cfradial2", group="sweep_0") as ds:
        assert ds["prt_mode"].item() == "not_set"
    with xr.open_dataset(path, engine="cfradial2", group="/") as ds:
        assert ds["platform_type"].item() == "fixed"
    # without concatenation the char arrays stay as they are in the file
    kwargs = dict(engine="cfradial2", concat_characters=False)
    with xd.open_datatree(path, **kwargs) as tree:
        assert tree["sweep_0"]["prt_mode"].dtype == "S1"
    with xr.open_dataset(path, group="sweep_0", **kwargs) as ds:
        assert ds["prt_mode"].dtype == "S1"


def test_cfradial2_to_odim_date(file_store, tmp_path):
    # the root what/date was built from the bytes of time_coverage_start (#680)
    path = file_store.fetch("cfrad2.20080604_002217_000_SPOL_v36_SUR.nc")
    outfile = tmp_path / "odim.h5"
    with xd.open_datatree(path, engine="cfradial2", ray_dim="auto") as tree:
        xd.io.to_odim(tree, outfile, source="NOD:spol")
    with h5py.File(outfile) as h5:
        assert h5["what"].attrs["date"] == b"20080604"


@pytest.mark.parametrize("mode", ["rhi", "manual_rhi", "elevation_surveillance"])
def test_cfradial2_elevation_modes_have_elevation_ray_dim(
    file_store, tmp_path, closing, mode
):
    # the ray dimension of ray_dim="auto" follows the mode like in CfRadial1 (#723)
    filename = file_store.fetch(
        "cfrad.20211011_223602.712_to_20211011_223612.091_DOW8_RHI.nc"
    )
    source = closing(xd.open_datatree(filename, engine="cfradial1"))
    source["sweep_0"]["sweep_mode"] = xr.DataArray(mode)
    path = tmp_path / "rhi.nc"
    xd.io.to_cfradial2(source, path)
    dtree = closing(xd.open_datatree(path, engine="cfradial2", ray_dim="auto"))
    ds = dtree["sweep_0"].to_dataset()
    assert ds.sweep_mode == mode
    assert "elevation" in ds.dims
    assert "azimuth" not in ds.dims


@pytest.mark.parametrize("mode", ["rhi", "manual_rhi", "elevation_surveillance"])
def test_cfradial2_ppi_and_elevation_sweeps_ray_dims(
    file_store, tmp_path, closing, mode
):
    # ray_dim="auto" gives each sweep the dimension of its mode (#723)
    filename = file_store.fetch(
        "cfrad.20211011_223602.712_to_20211011_223612.091_DOW8_RHI.nc"
    )
    source = closing(xd.open_datatree(filename, engine="cfradial1"))
    rhi = source["sweep_0"].to_dataset().assign(sweep_mode=mode)
    ppi = rhi.swap_dims(elevation="azimuth").assign(
        sweep_mode="azimuth_surveillance", sweep_number=1
    )
    source["sweep_0"] = xr.DataTree(rhi)
    source["sweep_1"] = xr.DataTree(ppi)
    path = tmp_path / "mixed.nc"
    xd.io.to_cfradial2(source, path)
    dtree = closing(xd.open_datatree(path, engine="cfradial2", ray_dim="auto"))
    assert "elevation" in dtree["sweep_0"].dims
    assert "azimuth" not in dtree["sweep_0"].dims
    assert "azimuth" in dtree["sweep_1"].dims
    assert "elevation" not in dtree["sweep_1"].dims


def test_conform_cfradial2_sweep_group_old_ray_dimension():
    # a manual_rhi sweep on azimuth, as saved by an earlier release, was a bare
    # AssertionError
    ds = model.create_sweep_dataset().swap_dims({"time": "azimuth"})
    ds["sweep_mode"] = xr.DataArray("manual_rhi")
    assert "azimuth" in ds.dims and "elevation" not in ds.dims
    out = model.conform_cfradial2_sweep_group(ds, optional=False)
    assert out.sweep_mode == "manual_rhi"
    assert out.sizes["time"] == ds.sizes["azimuth"]
