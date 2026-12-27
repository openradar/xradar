#!/usr/bin/env python
# Copyright (c) 2024, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""Tests for `io.backends.odim` module.

ported from wradlib
"""

import io
import shutil
import warnings
from contextlib import nullcontext

import h5netcdf
import h5py
import numpy as np
import pytest
from xarray import DataTree, open_dataset, open_mfdataset

import xradar as xd
from xradar.io.backends import odim, open_odim_datatree
from xradar.io.backends.common import _maybe_recover_surrogate


def create_startazA(nrays=360):
    arr = np.linspace(0, 360, 360, endpoint=False, dtype=np.float32)
    if nrays == 361:
        arr = np.insert(arr, 10, (arr[10] + arr[9]) / 2, axis=0)
    return arr


def create_stopazA(nrays=360):
    arr = np.linspace(1, 361, 360, endpoint=False, dtype=np.float32)
    # arr = np.arange(1, 361, 1, dtype=np.float32)
    arr[arr >= 360] -= 360
    if nrays == 361:
        arr = np.insert(arr, 10, (arr[10] + arr[9]) / 2, axis=0)
    return arr


def create_how(nrays=360, stopaz=False):
    how = dict(startazA=create_startazA(nrays))
    if stopaz:
        how.update(stopazA=create_stopazA(nrays))
    return how


@pytest.mark.parametrize("stopaz", [False, True])
def test_get_azimuth_how(stopaz):
    how = create_how(stopaz=stopaz)
    actual = odim._get_azimuth_how(how)
    wanted = np.arange(0.5, 360, 1.0)
    np.testing.assert_equal(actual, wanted)


@pytest.mark.parametrize("nrays", [180, 240, 360, 720])
def test_get_azimuth_where(nrays):
    where = dict(nrays=nrays)
    actual = odim._get_azimuth_where(where)
    udiff = np.unique(np.diff(actual))
    assert len(actual) == nrays
    assert len(udiff) == 1
    assert udiff[0] == 360.0 / nrays


@pytest.mark.parametrize(
    "ang",
    [("az_angle", "elevation"), ("az_angle", "elevation"), ("elangle", "azimuth")],
)
def test_get_fixed_dim_and_angle(ang):
    where = {ang[0]: 1.0}
    dim, angle = odim._get_fixed_dim_and_angle(where)
    assert dim == ang[1]
    assert angle == 1.0


def create_el_how(rhi):
    if rhi:
        return dict(startelA=1.0, stopelA=2.0)
    else:
        return dict(elangles=1.5)


@pytest.mark.parametrize("rhi", [True, False])
def test_get_elevation_how(rhi):
    how = create_el_how(rhi)
    el = odim._get_elevation_how(how)
    assert el == 1.5


def test_get_elevation_where():
    where = dict(nrays=360, elangle=0.5)
    actual = odim._get_elevation_where(where)
    udiff = np.unique(actual)
    assert len(actual) == 360
    assert len(udiff) == 1
    assert udiff[0] == 0.5
    assert actual.dtype == np.float32


def test_get_time_how():
    how = dict(startazT=np.array([10, 20, 30]), stopazT=np.array([20, 30, 40]))
    time = odim._get_time_how(how)
    np.testing.assert_array_equal(time, np.array([15.0, 25.0, 35.0]))


@pytest.mark.parametrize("a1gate", [(0, 946684800.0416666), (10, 946684829.2083472)])
@pytest.mark.parametrize("enddate", [True, False])
def test_get_time_what(a1gate, enddate):
    what = dict(
        startdate="20000101",
        starttime="000000",
    )
    if enddate:
        what.update(enddate="20000101", endtime="000030")
        a1g = a1gate[1]
    else:
        a1g = 946684800.0
    where = dict(nrays=360, a1gate=a1gate[0])
    if not enddate:
        check = pytest.warns(
            UserWarning, match="Equal ODIM `starttime` and `endtime` values"
        )
    else:
        check = nullcontext()
    with check:
        time = odim._get_time_what(what, where)
    assert time[0] == a1g
    assert len(time) == 360


@pytest.mark.parametrize("rscale", [100, 150, 300, 1000])
def test_get_range(rscale):
    where = dict(nbins=10, rstart=0, rscale=rscale)
    rng, cent_first, bin_range = odim._get_range(where)
    assert np.unique(np.diff(rng))[0] == rscale
    assert cent_first == rscale / 2
    assert bin_range == rscale


@pytest.mark.parametrize(
    "point",
    [
        ("start", np.datetime64("2000-01-01T00:00:00", "s")),
        ("end", np.datetime64("2000-01-01T00:00:30", "s")),
    ],
)
def test_get_time(point):
    what = dict(
        startdate="20000101", starttime="000000", enddate="20000101", endtime="000030"
    )
    time = odim._get_time(what, point=point[0])
    assert time == point[1]


def test_get_a1gate():
    where = dict(a1gate=20)
    assert odim._get_a1gate(where) == 20


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (None, {}),
        ("", {}),
        ("WMO:26232", {"WMO": "26232"}),
        (
            " WIGOS:0-233-2-26232 , WMO:26232 , NOD:eesur ",
            {"WIGOS": "0-233-2-26232", "WMO": "26232", "NOD": "eesur"},
        ),
        (
            "wmo:26232,plc:Surgavere",
            {"WMO": "26232", "PLC": "Surgavere"},
        ),
        (
            b"WIGOS:0-233-2-26232,WMO:26232,NOD:eesur",
            {"WIGOS": "0-233-2-26232", "WMO": "26232", "NOD": "eesur"},
        ),
        (
            "RAD:EE41:SUBSYSTEM",
            {"RAD": "EE41:SUBSYSTEM"},
        ),
        (
            "WMO:26232,invalid,missing_colon,PLC:Surgavere",
            {"WMO": "26232", "PLC": "Surgavere"},
        ),
        (
            "WMO:26232,PLC:,NOD:eesur, :ignored",
            {"WMO": "26232", "NOD": "eesur"},
        ),
        (
            "WMO:11111,WMO:26232",
            {"WMO": "26232"},
        ),
        (
            "WIGOS:0-233-2-26232,WMO:26232,RAD:EE41,PLC:S\udcc3\udcbcrgavere,NOD:eesur",
            {
                "WIGOS": "0-233-2-26232",
                "WMO": "26232",
                "RAD": "EE41",
                "PLC": "Sürgavere",
                "NOD": "eesur",
            },
        ),
    ],
)
def test_parse_odim_source_extensive(source, expected):
    assert odim._parse_odim_source(source) == expected


def test_parse_odim_source_handles_non_string_input():
    class DummySource:
        def __str__(self):
            return "WMO:26232,NOD:eesur"

    parsed = odim._parse_odim_source(DummySource())
    assert parsed == {"WMO": "26232", "NOD": "eesur"}


def test_parse_odim_source_surrogate_repair_unicodeerror_fallback():
    # U+DC80 maps to raw byte 0x80 with surrogateescape, which is invalid
    # as standalone UTF-8 and forces the repair decode to raise UnicodeError.
    source = "PLC:\udc80_station,WMO:26232"

    parsed = odim._parse_odim_source(source)

    # Parser should not crash and should keep original value when repair fails.
    assert parsed["PLC"] == "\udc80_station"
    assert parsed["WMO"] == "26232"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Surgavere", "Surgavere"),
        ("S\udcc3\udcbcrgavere", "Sürgavere"),
        ("\udc80_station", "\udc80_station"),
        (123, 123),
    ],
)
def test_maybe_recover_surrogate(value, expected):
    assert _maybe_recover_surrogate(value) == expected


def test_OdimH5NetCDFMetadata(odim_file):
    store = odim.OdimStore.open(odim_file, group="sweep_0")
    assert store.substore[0].root.dim0 == "azimuth"


def test_odim_open_mfdataset_context_manager(odim_file):
    with open_mfdataset(
        [odim_file],
        engine="odim",
        concat_dim="volume_time",
        combine="nested",
        group="sweep_0",
    ) as ds:
        assert ds is not None
        # closer must exist while inside context
        assert callable(getattr(ds, "_close", None))


def test_odim_dataset_has_close(odim_file):
    ds = open_dataset(odim_file, engine="odim", group="sweep_0")
    assert callable(getattr(ds, "_close", None))
    ds.close()


@pytest.mark.parametrize(
    "file_fixture",
    ["odim_file", "odim_file2", "odim_file3", "odim_file4", "odim_file5"],
)
def test_odim_source_global_attributes(request, file_fixture):
    filename = request.getfixturevalue(file_fixture)
    print(f"Testing file: {filename}")

    # Build expected global attrs from raw /what/source.
    expected = {}
    with h5netcdf.File(filename, mode="r") as root:
        if "what" in root:
            source = root["what"].attrs.get("source", None)
            print(f"Raw ODIM source attribute: {source!r}")
            parsed = odim._parse_odim_source(source)
            for odim_key, global_attr in odim._ODIM_SOURCE_TO_GLOBAL_ATTRS.items():
                value = parsed.get(odim_key)
                if value is not None:
                    expected[global_attr] = value
            print(f"Parsed ODIM source attributes: {expected!r}")

    with open_dataset(filename, engine="odim", group="sweep_0") as ds:
        print(f"Dataset global attributes: {ds.attrs}")
        for global_attr, value in expected.items():
            assert ds.attrs.get(global_attr) == value


def test_open_odim_datatree(odim_file, closing):
    # Define kwargs to pass into the function
    kwargs = {
        "sweep": [0, 1, 2],  # Specify sweeps to extract
        "ray_dim": "auto",
        "reindex_angle": False,
        "fix_second_angle": False,
        "site_as_coords": True,
    }

    # Call the function with an ODIM file
    dtree = closing(open_odim_datatree(odim_file, **kwargs))

    # Assertions to check DataTree structure
    assert isinstance(dtree, DataTree), "Expected a DataTree instance"
    subtree_paths = [n.path for n in dtree.subtree]
    assert "/" in subtree_paths, "Root group should be present in the DataTree"
    # optional_groups=False by default: metadata subgroups should NOT be present
    assert "radar_parameters" not in dtree.children
    assert "georeferencing_correction" not in dtree.children
    assert "radar_calibration" not in dtree.children

    # Check if the correct sweep groups are attached
    sweep_groups = [key for key in dtree.match("sweep_*")]
    assert len(sweep_groups) == 3, "Expected three sweep groups in the DataTree"
    sample_sweep = sweep_groups[0]

    # Check data variables in the sweep group
    assert (
        "DBZH" in dtree[sample_sweep].variables.keys()
    ), "Expected 'DBZH' variable in the sweep group"
    assert (
        "ZDR" in dtree[sample_sweep].variables.keys()
    ), "Expected 'ZDR' variable in the sweep group"
    assert dtree[sample_sweep]["DBZH"].shape == (
        360,
        1200,
    ), "Shape mismatch for 'DBZH' variable"
    # Station coords should be on root as coordinates, NOT on sweeps
    assert "latitude" in dtree.dataset.coords
    assert "longitude" in dtree.dataset.coords
    assert "altitude" in dtree.dataset.coords
    assert "latitude" not in dtree.dataset.data_vars

    # Validate attributes
    assert len(dtree.attrs) == 10
    assert (
        dtree.attrs["Conventions"] == "ODIM_H5/V2_2"
    ), "Instrument name should match expected value"


def test_open_odim_datatree_optional_groups(odim_file, closing):
    """Test that optional_groups=True includes metadata subgroups."""
    dtree = closing(open_odim_datatree(odim_file, optional_groups=True))
    assert "radar_parameters" in dtree.children
    assert "georeferencing_correction" in dtree.children
    assert "radar_calibration" in dtree.children


@pytest.mark.parametrize(
    "file_fixture, expected",
    [
        # ODIM_H5 2.2: beamwH/beamwV in /how
        ("odim_file", (0.896, 0.896)),
        # ODIM_H5 2.2/2.3: a single beamwidth for both
        ("odim_file2", (0.95, 0.95)),
    ],
)
def test_odim_how_beam_width(file_fixture, expected, request):
    filename = request.getfixturevalue(file_fixture)
    with xd.open_datatree(filename, engine="odim", optional_groups=True) as dtree:
        params = dtree["radar_parameters"].dataset
        np.testing.assert_allclose(params.radar_beam_width_h, expected[0])
        np.testing.assert_allclose(params.radar_beam_width_v, expected[1])


@pytest.fixture
def odim_how_file(odim_file, tmp_path):
    """Copy of ``odim_file`` with antenna and calibration values in ``how``."""
    path = tmp_path / "odim_how.h5"
    shutil.copy(odim_file, path)
    with h5py.File(path, "a") as f:
        f["how"].attrs.update(
            dict(
                antgainH=45.8,
                antgainV=45.6,
                radconstH=68.3,
                radconstV=68.5,
                NEZH=-44.0,
                NEZV=-44.2,
                radomelossH=0.2,
                radomelossV=0.25,
                pulsewidth=2.0,
            )
        )
        # dataset-level how takes precedence for that dataset
        f["dataset1/how"].attrs["radconstH"] = 70.0
        f["dataset2/how"].attrs["radconstH"] = 71.0
    return path


def test_odim_how_metadata(odim_how_file):
    # the radar constant H differs between the datasets (70, 71, and the top-level
    # 68.3 for the others): it is left out, with a warning
    with pytest.warns(
        UserWarning, match=r"differ between the sweeps \(radar_constant_h\)"
    ):
        dtree = xd.open_datatree(odim_how_file, engine="odim", optional_groups=True)
    with dtree:
        params = dtree["radar_parameters"].dataset
        np.testing.assert_allclose(params.radar_antenna_gain_h, 45.8)
        np.testing.assert_allclose(params.radar_antenna_gain_v, 45.6)
        calib = dtree["radar_calibration"].dataset
        assert "radar_constant_h" not in calib
        np.testing.assert_allclose(calib.radar_constant_v, 68.5)
        np.testing.assert_allclose(calib.base_1km_hc, -44.0)
        np.testing.assert_allclose(calib.base_1km_vc, -44.2)
        # one-way radome loss in ODIM, two-way in CfRadial
        np.testing.assert_allclose(calib.two_way_radome_loss_h, 0.4)
        np.testing.assert_allclose(calib.two_way_radome_loss_v, 0.5)
        # units differ between ODIM versions, not mapped
        assert "pulse_width" not in calib
        # the values are not left in the sweep attributes or the root
        assert "radar_constant_h" not in dtree.attrs
        assert "radar_constant_h" not in dtree["sweep_0"].attrs


@pytest.mark.parametrize(
    "sweep, expected",
    [
        (0, 70.0),  # dataset1/how
        ([1], 71.0),  # dataset2/how
        ([2], 68.3),  # the top-level how
        ([2, 3], 68.3),  # sweeps which agree
        ([2, 0], None),  # sweeps which disagree: left out
    ],
)
def test_odim_how_calibration_of_the_selected_sweeps(odim_how_file, sweep, expected):
    with warnings.catch_warnings():
        if expected is None:
            warnings.simplefilter("ignore", UserWarning)
        else:
            warnings.simplefilter("error", UserWarning)
        dtree = xd.open_datatree(
            odim_how_file, engine="odim", optional_groups=True, sweep=sweep
        )
    with dtree:
        calib = dtree["radar_calibration"].dataset
        if expected is None:
            assert "radar_constant_h" not in calib
        else:
            np.testing.assert_allclose(calib.radar_constant_h, expected)


def test_odim_how_metadata_not_without_optional_groups(odim_how_file):
    with xd.open_datatree(odim_how_file, engine="odim", sweep=0) as dtree:
        assert "radar_calibration" not in dtree.children
        assert "radar_parameters" not in dtree.children


@pytest.mark.parametrize("kind", ["path", "str", "filelike", "bytesio"])
def test_odim_how_metadata_inputs(odim_how_file, kind):
    if kind == "path":
        source, close = odim_how_file, None
    elif kind == "str":
        source, close = str(odim_how_file), None
    elif kind == "filelike":
        source = close = open(odim_how_file, "rb")
    else:
        source = io.BytesIO(odim_how_file.read_bytes())
        close = None
    try:
        with xd.open_datatree(
            source, engine="odim", optional_groups=True, sweep=0
        ) as dtree:
            calib = dtree["radar_calibration"].dataset
            np.testing.assert_allclose(calib.radar_constant_h, 70.0)
            np.testing.assert_allclose(calib.radar_constant_v, 68.5)
    finally:
        if close is not None:
            close.close()


def test_odim_how_attribute_no_number_is_skipped(odim_how_file):
    with h5py.File(odim_how_file, "a") as f:
        f["how"].attrs["antgainH"] = b"n/a"
    with pytest.warns(UserWarning, match=r"antgainH=.*is no number"):
        with xd.open_datatree(
            odim_how_file, engine="odim", optional_groups=True, sweep=0
        ) as dtree:
            params = dtree["radar_parameters"].dataset
            assert "radar_antenna_gain_h" not in params
            # the other values are still there
            np.testing.assert_allclose(params.radar_antenna_gain_v, 45.6)
            np.testing.assert_allclose(
                dtree["radar_calibration"].dataset.radar_constant_v, 68.5
            )


def test_odim_how_zero_antenna_gain_is_a_placeholder(odim_how_file):
    with h5py.File(odim_how_file, "a") as f:
        f["how"].attrs.update(dict(antgainH=0.0, antgainV=0.0))
    with xd.open_datatree(
        odim_how_file, engine="odim", optional_groups=True, sweep=0
    ) as dtree:
        params = dtree["radar_parameters"].dataset
        assert "radar_antenna_gain_h" not in params
        assert "radar_antenna_gain_v" not in params
        # a 0 dB radome loss or radar constant is a value
        np.testing.assert_allclose(
            dtree["radar_calibration"].dataset.radar_constant_h, 70.0
        )


def test_odim_how_beamwidth_of_the_dataset_wins(odim_file, tmp_path):
    # the deprecated `beamwidth` is expanded in its own group: the dataset-level
    # one wins over a top-level beamwH/beamwV
    path = tmp_path / "beamwidth.h5"
    shutil.copy(odim_file, path)
    with h5py.File(path, "a") as f:
        f["how"].attrs.update(dict(beamwH=1.0, beamwV=1.0))
        f["dataset1/how"].attrs["beamwidth"] = 0.95
    with xd.open_datatree(path, engine="odim", optional_groups=True, sweep=0) as dtree:
        params = dtree["radar_parameters"].dataset
        np.testing.assert_allclose(params.radar_beam_width_h, 0.95)
        np.testing.assert_allclose(params.radar_beam_width_v, 0.95)
    with xd.open_datatree(path, engine="odim", optional_groups=True, sweep=1) as dtree:
        np.testing.assert_allclose(
            dtree["radar_parameters"].dataset.radar_beam_width_h, 1.0
        )


def test_get_odim_how_metadata():
    top = {"beamwH": 0.9, "beamwV": 1.0, "radomelossH": 0.2, "other": 1}
    dataset = {"beamwidth": 0.95, "radconstV": np.float64(68.0)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metadata = odim._get_odim_how_metadata(top, dataset)
    assert metadata == {
        # `beamwidth` of the dataset applies to both, over the top-level values
        "radar_beam_width_h": 0.95,
        "radar_beam_width_v": 0.95,
        "two_way_radome_loss_h": 0.4,
        "radar_constant_v": 68.0,
    }
    assert odim._get_odim_how_metadata() == {}


@pytest.mark.parametrize("layout", ["fmi", "odim"])
def test_open_odim_quality_legend(odim_file, tmp_path, layout, closing):
    # quality groups with compound-dtype legend tables must not be merged as
    # ray data (#395). "odim": ODIM_H5 2.3/2.4 Section 6.2
    # {char[64] key; char[32] value}, "fmi": {int64 code; string class}
    import shutil

    import h5py

    path = tmp_path / "odim_quality_legend.h5"
    shutil.copy(odim_file, path)
    entries = [(60, "NONMET.BIOL.INSECT"), (72, "NONMET.CLUTTER.CCOR"), (246, "NOISE")]
    if layout == "fmi":
        legend_dtype = np.dtype([("code", ">i8"), ("class", h5py.string_dtype())])
        legend = np.array(entries, dtype=legend_dtype)
    else:
        legend_dtype = np.dtype([("key", "S64"), ("value", "S32")])
        legend = np.array(
            [(name.encode(), str(code).encode()) for code, name in entries],
            dtype=legend_dtype,
        )
    with h5py.File(path, "a") as f:
        shape = f["dataset1/data1/data"].shape
        n = 1
        while f"quality{n}" in f["dataset1"]:
            n += 1
        qual = f.create_group(f"dataset1/quality{n}")
        what = qual.create_group("what")
        what.attrs.update(
            quantity=np.bytes_("ECHO_CLASS"),
            gain=1.0,
            offset=0.0,
            nodata=255.0,
            undetect=0.0,
            legend=np.bytes_("72:NONMET.CLUTTER.CCOR,60:NONMET.BIOL.INSECT,246:NOISE"),
        )
        qual.create_dataset("data", data=np.full(shape, 72, dtype="uint8"))
        qual.create_dataset("legend", data=legend)

    dtree = closing(open_odim_datatree(path, sweep=0))
    ds = dtree["sweep_0"].dataset
    assert "legend" not in ds.variables
    assert ds.ECHO_CLASS.dims == ds.DBZH.dims
    flag_values = ds.ECHO_CLASS.attrs["flag_values"]
    np.testing.assert_array_equal(flag_values, [60, 72, 246])
    assert flag_values.dtype == np.dtype("int64")
    assert ds.ECHO_CLASS.attrs["flag_meanings"] == (
        "NONMET.BIOL.INSECT NONMET.CLUTTER.CCOR NOISE"
    )
    # the producer's what/legend string is kept as is
    assert ds.ECHO_CLASS.attrs["legend"] == (
        "72:NONMET.CLUTTER.CCOR,60:NONMET.BIOL.INSECT,246:NOISE"
    )
    assert "flag_values" not in ds.DBZH.attrs
    assert "flag_values" not in ds.CLASS.attrs


def test_odim_how_value_missing_in_one_dataset(odim_how_file, closing):
    # a value which is no number in one dataset is left out there; the open must
    # not fail because the other datasets have it (it did with a KeyError)
    with h5py.File(odim_how_file, "a") as f:
        f["dataset1/how"].attrs["radconstV"] = b"n/a"
    with pytest.warns(UserWarning) as record:
        dtree = closing(
            xd.open_datatree(
                odim_how_file, engine="odim", optional_groups=True, sweep=[0, 1]
            )
        )
    messages = " ".join(str(w.message) for w in record)
    assert "is no number" in messages
    calib = dtree["radar_calibration"].dataset
    # the value of dataset1 is left out, dataset2 takes the top-level value
    np.testing.assert_allclose(calib.radar_constant_v, 68.5)
    # the radar constant H differs between the datasets: left out
    assert "radar_constant_h" not in calib
    assert "radar_constant_h" in messages


def _write_odim_rhi(path, how=None, where=None):
    """Write an RHI as in ODIM_H5 2.2 Section 7.4, plus the given attributes.

    ``None`` leaves an attribute out.
    """
    nrays, nbins = 6, 4
    elevation = np.arange(nrays) + 0.5
    attrs = {
        "what": dict(object=b"ELEV", version=b"H5rad 2.2", source=b"NOD:xxxxx"),
        "where": dict(lon=10.0, lat=50.0, height=100.0),
        "dataset1/what": dict(
            product=b"RHI",
            startdate=b"20231114",
            starttime=b"221320",
            enddate=b"20231114",
            endtime=b"221326",
        ),
        "dataset1/where": dict(
            az_angle=123.0, nrays=nrays, nbins=nbins, rstart=0.0, rscale=100.0
        ),
        "dataset1/how": dict(startelA=elevation - 0.5, stopelA=elevation + 0.5),
        "dataset1/data1/what": dict(
            quantity=b"DBZH", gain=0.5, offset=-32.0, nodata=255.0, undetect=0.0
        ),
    }
    attrs["dataset1/where"].update(where or {})
    attrs["dataset1/how"].update(how or {})
    with h5py.File(path, "w") as f:
        f.attrs["Conventions"] = np.bytes_("ODIM_H5/V2_2")
        for name, values in attrs.items():
            values = {k: v for k, v in values.items() if v is not None}
            f.require_group(name).attrs.update(values)
        f["dataset1/data1/data"] = np.full((nrays, nbins), 100, "uint8")


def _seconds(ds):
    """Ray times in seconds after the start of the dataset."""
    return (ds.time.values - np.datetime64("2023-11-14T22:13:20")) / np.timedelta64(
        1, "s"
    )


def test_open_odim_rhi(tmp_path, closing):
    # no where/a1gate: failed with a KeyError (#725)
    path = tmp_path / "rhi.h5"
    _write_odim_rhi(path)
    ds = closing(xd.open_datatree(path, engine="odim"))["sweep_0"].to_dataset()
    assert ds.sweep_mode == "rhi"
    assert ds.sweep_fixed_angle == 123.0
    assert ds.DBZH.dims == ("elevation", "range")
    np.testing.assert_allclose(ds.DBZH, 18.0)
    np.testing.assert_array_equal(ds.elevation, np.arange(6) + 0.5)
    # without ray times in how: evenly spaced from start to end
    np.testing.assert_allclose(_seconds(ds), np.arange(6) + 0.5)


@pytest.mark.parametrize("ray_azimuth", [False, True])
def test_open_odim_rhi_azimuth(tmp_path, closing, ray_azimuth):
    # was spread over 0 to 360 degrees without how/startazA (#725)
    path = tmp_path / "rhi.h5"
    expected = np.full(6, 123.0)
    how = {}
    if ray_azimuth:
        # the measured azimuths win over the nominal where/az_angle
        expected = 123.0 + np.arange(6) / 100
        how = dict(startazA=expected, stopazA=expected)
    _write_odim_rhi(path, how=how, where=dict(a1gate=0))
    ds = closing(xd.open_datatree(path, engine="odim"))["sweep_0"].to_dataset()
    assert ds.azimuth.dims == ("elevation",)
    assert ds.azimuth.dtype == np.float64
    np.testing.assert_allclose(ds.azimuth, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("names", ["el", "az", "both"])
def test_open_odim_rhi_ray_times(tmp_path, closing, names):
    # startelT and stopelT were not read (#725)
    path = tmp_path / "rhi.h5"
    start = 1700000000.0 + 2 + 0.5 * np.arange(6)  # 2 s after the dataset start
    how = {}
    if names in ["az", "both"]:
        shift = 1 if names == "both" else 0  # the elevation times win
        how.update(startazT=start + shift, stopazT=start + shift + 0.5)
    if names in ["el", "both"]:
        how.update(startelT=start, stopelT=start + 0.5)
    _write_odim_rhi(path, how=how, where=dict(a1gate=0))
    ds = closing(xd.open_datatree(path, engine="odim"))["sweep_0"].to_dataset()
    np.testing.assert_allclose(_seconds(ds), 2.25 + 0.5 * np.arange(6), atol=1e-6)


@pytest.mark.parametrize("deprecated", [False, True])
@pytest.mark.parametrize("mode", ["rhi", "azimuth_surveillance"])
def test_open_odim_start_stop_times(tmp_path, closing, mode, deprecated):
    # startT and stopT (ODIM_H5 2.3) were not read (#743)
    path = tmp_path / "times.h5"
    start = 1700000000.0 + 2 + 0.5 * np.arange(6)  # 2 s after the dataset start
    how, where = dict(startT=start, stopT=start + 0.5), dict(a1gate=0)
    if mode == "azimuth_surveillance":
        where.update(az_angle=None, elangle=1.0)
    if deprecated:
        # startT and stopT win over the names they replace
        how.update({f"start{ang}T": start + 1 for ang in ["az", "el"]})
        how.update({f"stop{ang}T": start + 1.5 for ang in ["az", "el"]})
    _write_odim_rhi(path, how=how, where=where)
    ds = closing(xd.open_datatree(path, engine="odim"))["sweep_0"].to_dataset()
    assert ds.sweep_mode == mode
    np.testing.assert_allclose(_seconds(ds), 2.25 + 0.5 * np.arange(6), atol=1e-6)


@pytest.mark.parametrize("old_names", [True, False])
@pytest.mark.parametrize("new", ["only startT", "only stopT", "short"])
def test_open_odim_unusable_start_stop_times(tmp_path, closing, new, old_names):
    # without one startT and stopT per ray: the older names, else evenly spaced
    path = tmp_path / "times.h5"
    start = 1700000000.0 + 2 + 0.5 * np.arange(6)
    how = dict(startT=start + 1, stopT=start + 1.5)
    if new == "short":
        how = {name: times[:5] for name, times in how.items()}
    else:
        how = {new.split()[1]: how[new.split()[1]]}
    expected = np.arange(6) + 0.5
    if old_names:
        how.update(startazT=start, stopazT=start + 0.5)
        expected = 2.25 + 0.5 * np.arange(6)
    _write_odim_rhi(path, how=how, where=dict(a1gate=0))
    ds = closing(xd.open_datatree(path, engine="odim"))["sweep_0"].to_dataset()
    np.testing.assert_allclose(_seconds(ds), expected, atol=1e-6)


def test_get_time_how_one_ray():
    # h5netcdf returns an attribute of size 1 as a scalar
    how = dict(startT=np.float64(10), stopT=np.float64(20))
    assert odim._get_time_how(how, nrays=1).tolist() == [15.0]


@pytest.mark.parametrize("mode", ["rhi", "azimuth_surveillance"])
def test_open_odim_a1gate(tmp_path, closing, mode):
    # where/a1gate rotates the times made from the start and end of the dataset
    path = tmp_path / "a1gate.h5"
    how, where = {}, dict(a1gate=2)
    if mode == "azimuth_surveillance":
        where.update(az_angle=None, elangle=1.0)
        # the ray times of an RHI are not used for a PPI
        how = dict(startelT=np.full(6, 1.7e9), stopelT=np.full(6, 1.7e9))
    _write_odim_rhi(path, how=how, where=where)
    ds = closing(xd.open_datatree(path, engine="odim"))["sweep_0"].to_dataset()
    assert ds.sweep_mode == mode
    np.testing.assert_allclose(_seconds(ds), [4.5, 5.5, 0.5, 1.5, 2.5, 3.5])


def test_open_odim_ppi_needs_a1gate(tmp_path):
    # only an RHI may come without where/a1gate
    path = tmp_path / "ppi.h5"
    _write_odim_rhi(path, where=dict(az_angle=None, elangle=1.0))
    with pytest.raises(KeyError, match="a1gate"):
        xd.open_datatree(path, engine="odim")


def test_open_odim_without_ni(odim_file2, closing):
    # the file has no how/NI: no nyquist_velocity instead of an object None
    dtree = closing(xd.open_datatree(odim_file2, engine="odim", sweep=[0]))
    assert "nyquist_velocity" not in dtree["sweep_0"].dataset


def test_open_odim_nyquist_velocity(odim_file, closing):
    with h5py.File(odim_file) as f:
        expected = f["dataset1/how"].attrs["NI"]
    dtree = closing(xd.open_datatree(odim_file, engine="odim", sweep=[0]))
    nyquist = dtree["sweep_0"].dataset.nyquist_velocity
    assert nyquist.dtype == float
    np.testing.assert_allclose(nyquist, expected)


def test_open_odim_root_ni(odim_file3, closing):
    # this file has how/NI only at the root (#717)
    with h5py.File(odim_file3) as f:
        expected = f["how"].attrs["NI"]
    dtree = closing(xd.open_datatree(odim_file3, engine="odim", sweep=[0]))
    np.testing.assert_allclose(dtree["sweep_0"]["nyquist_velocity"], expected)


def test_open_odim_root_how(tmp_path, closing):
    # how of the file applies to all datasets, how of a dataset wins (#717)
    path = tmp_path / "root_how.h5"
    rays = np.arange(4.0)
    times = 1700000010.0 + rays  # 10 s after the start of the datasets
    with h5py.File(path, "w") as f:
        f.attrs["Conventions"] = np.bytes_("ODIM_H5/V2_2")
        f.create_group("where").attrs.update(dict(lon=10.0, lat=50.0, height=100.0))
        f.create_group("how").attrs.update(
            dict(NI=30.0, startelA=rays, stopelA=rays + 1)
            | dict(startazA=90 * rays + 10, stopazA=90 * rays + 12)
            | dict(startazT=times, stopazT=times + 0.5)
        )
        for i, nrays in enumerate([4, 4, 5], 1):
            dataset = f.create_group(f"dataset{i}")
            dataset.create_group("what").attrs.update(
                dict(startdate=b"20231114", starttime=b"221320", enddate=b"20231114")
                | dict(endtime=b"221325")
            )
            dataset.create_group("where").attrs.update(
                dict(elangle=1.0, nrays=nrays, nbins=3, a1gate=0)
                | dict(rstart=0.0, rscale=100.0)
            )
            dataset.create_group("data1/what").attrs["quantity"] = b"DBZH"
            dataset["data1/data"] = np.ones((nrays, 3), "uint8")
        f.create_group("dataset2/how").attrs.update(dict(NI=20.0, elangles=rays + 5))

    dtree = closing(xd.open_datatree(path, engine="odim"))
    first, second, third = (dtree[f"sweep_{i}"] for i in range(3))
    assert first["nyquist_velocity"] == 30.0
    np.testing.assert_array_equal(first["elevation"], rays + 0.5)
    np.testing.assert_array_equal(first["azimuth"], 90 * rays + 11)
    seconds = (first["time"] - np.datetime64("2023-11-14T22:13:20")).values
    np.testing.assert_allclose(seconds / np.timedelta64(1, "s"), 10.25 + rays)
    # its own values, also if the file has the same angles under another name
    assert second["nyquist_velocity"] == 20.0
    np.testing.assert_array_equal(second["elevation"], rays + 5)
    # the arrays of the file do not fit 5 rays
    np.testing.assert_array_equal(third["elevation"], np.ones(5))
    np.testing.assert_array_equal(third["azimuth"], 72 * np.arange(5) + 36)
