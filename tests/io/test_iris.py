#!/usr/bin/env python
# Copyright (c) 2023-2025, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""Tests for `io.backends.iris` module.

Ported from wradlib.
"""

import copy
import gc
import io
import struct
import warnings
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
from xarray import DataTree, open_dataset, open_mfdataset
from xarray.testing import assert_identical

import xradar as xd
from xradar.io.backends import iris, open_iris_datatree
from xradar.util import _get_data_file


def test_open_iris(iris0_file, file_or_filelike):
    with _get_data_file(iris0_file, file_or_filelike) as sigmetfile:
        data = iris.IrisRawFile(sigmetfile, loaddata=False)
    assert isinstance(data.rh, iris.IrisRecord)
    assert isinstance(data.fh, (np.memmap, np.ndarray))
    with _get_data_file(iris0_file, file_or_filelike) as sigmetfile:
        data = iris.IrisRawFile(sigmetfile, loaddata=True)
    assert data._record_number == 511
    assert data.filepos == 3139584


def test_IrisRecord(iris0_file, file_or_filelike):
    with _get_data_file(iris0_file, file_or_filelike) as sigmetfile:
        data = iris.IrisRecordFile(sigmetfile, loaddata=False)
    # reset record after init
    data.init_record(1)
    assert isinstance(data.rh, iris.IrisRecord)
    assert data.rh.pos == 0
    assert data.rh.recpos == 0
    assert data.rh.recnum == 1
    rlist = [23, 0, 4, 0, 20, 19, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    np.testing.assert_array_equal(data.rh.read(10, 2), rlist)
    assert data.rh.pos == 20
    assert data.rh.recpos == 10
    data.rh.pos -= 20
    np.testing.assert_array_equal(data.rh.read(20, 1), rlist)
    data.rh.recpos -= 10
    np.testing.assert_array_equal(data.rh.read(5, 4), rlist)


def test_decode_bin_angle():
    assert iris.decode_bin_angle(20000, 2) == 109.86328125
    assert iris.decode_bin_angle(2000000000, 4) == 167.63806343078613


@pytest.mark.parametrize(
    "start, stop, center",
    [
        pytest.param(10.0, 11.0, 10.5, id="cw"),
        pytest.param(359.56, 0.51, 0.035, id="cw-across-north"),
        pytest.param(11.0, 10.0, 10.5, id="ccw"),
        pytest.param(0.51, 359.56, 0.035, id="ccw-across-north"),
        pytest.param(0.1, 359.0, 359.55, id="ccw-across-north-west"),
        pytest.param(20.0, 10.0, 15.0, id="ccw-wide-ray"),
        pytest.param(0.0, 0.0, 0.0, id="on-north"),
    ],
)
def test_azimuth_centers(start, stop, center):
    # the beam center does not depend on the rotation direction (#526)
    az = iris._azimuth_centers(np.array([start]), np.array([stop]))
    np.testing.assert_allclose(az, [center], atol=1e-9)
    assert 0 <= az[0] < 360


@pytest.mark.parametrize("stop", [360 - 2e-13, np.nextafter(360, 0)])
def test_azimuth_centers_stay_below_360(stop):
    # a center just below 0 must not wrap to exactly 360
    az = iris._azimuth_centers(np.array([0.0]), np.array([stop]))
    assert 0 <= az[0] < 360


def test_counter_clockwise_sweep_keeps_beam_centers(iris1_file, monkeypatch):
    # sector sweeps alternate in direction; turning the antenna the other way
    # (start and stop azimuth swapped) must leave every beam center in place,
    # also for the ray across north (#526)
    def azimuths():
        with iris.IrisRawFile(iris1_file, loaddata=False) as raw:
            raw.get_moment(1, raw.data_types[0])
            sweep = raw.data[1]["sweep_data"]
            return sweep["azi_start"].copy(), sweep["azimuth"].copy()

    start, clockwise = azimuths()
    # the fixture's first ray straddles north, which is the case that broke
    assert (start > 359).any() and (clockwise < 1).any()
    decode = iris.IrisRawFile.decode_data

    def counter_clockwise(self, data, prod):
        out = decode(self, data, prod)
        if prod is iris.BIN2 and out.ndim == 2 and out.shape[1] == 4:
            out = out[:, [2, 1, 0, 3]]
        return out

    monkeypatch.setattr(iris.IrisRawFile, "decode_data", counter_clockwise)
    swapped, counter = azimuths()
    assert not np.array_equal(swapped, start)  # the antenna really turned
    np.testing.assert_allclose(counter, clockwise, atol=1e-9)


@pytest.mark.parametrize(
    "file_fixture, scan_name",
    [("iris0_file", "SURV_HV_300"), ("iris1_file", "PPI1_H")],
)
def test_scan_name_is_stripped(file_fixture, scan_name, request):
    # the task name is a fixed-width field padded with blanks (#575)
    path = request.getfixturevalue(file_fixture)
    with xd.open_datatree(path, engine="iris") as dtree:
        assert dtree.attrs["scan_name"] == scan_name


@pytest.mark.parametrize(
    "scan_mode, sweep_mode",
    [
        pytest.param(1, "sector", id="ppi-sector"),
        pytest.param(2, "rhi", id="rhi"),
        pytest.param(4, "azimuth_surveillance", id="ppi-full"),
    ],
)
def test_sweep_mode(scan_mode, sweep_mode):
    assert iris._sweep_mode(scan_mode) == sweep_mode


def test_sector_task_sweep_mode(iris1_file, monkeypatch):
    # no fixture holds a sector task (#574): report the header value of one
    monkeypatch.setattr(iris.IrisRawFile, "scan_mode", 1)
    with xd.open_datatree(iris1_file, engine="iris") as dtree:
        assert dtree["sweep_0"]["sweep_mode"].item() == "sector"


def test_decode_array():
    data = np.arange(0, 11)
    np.testing.assert_array_equal(
        iris.decode_array(data),
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    )
    np.testing.assert_array_equal(
        iris.decode_array(data, offset=1.0),
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
    )
    np.testing.assert_array_equal(
        iris.decode_array(data, scale=0.5),
        [0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
    )
    np.testing.assert_array_equal(
        iris.decode_array(data, offset=1.0, scale=0.5),
        [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0],
    )
    np.testing.assert_array_equal(
        iris.decode_array(data, offset=1.0, scale=0.5, offset2=-2.0),
        [0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
    )
    data = np.array(
        [0, 1, 255, 1000, 9096, 22634, 34922, 50000, 65534], dtype=np.uint16
    )
    decoded = iris.decode_array(data, scale=1000, tofloat=True)
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(
        decoded,
        [0.0, 0.001, 0.255, 1.0, 10.0, 100.0, 800.0, 10125.312, 134184.96],
        rtol=1e-7,
    )


@pytest.mark.parametrize("file_fixture", ["iris0_file", "iris1_file"])
def test_decoded_data_keeps_declared_dtype(file_fixture, request):
    # decoders computed float64 behind a float32 declaration (#585)
    path = request.getfixturevalue(file_fixture)
    with open_dataset(path, engine="iris", group="sweep_0") as ds:
        declared = {name: var.dtype for name, var in ds.variables.items()}
        loaded = ds.load()
    for name, dtype in declared.items():
        assert loaded[name].dtype == dtype, name
    assert loaded["DBZH"].dtype == loaded["elevation"].dtype == np.float32


@pytest.mark.parametrize(
    "decoder, kwargs",
    [
        (iris.decode_array, {"scale": 2.0, "offset": -64.0, "mask": 0.0}),
        (iris.decode_vel, {"scale": 127.0, "offset": -128.0, "nyquist": 26.7}),
        (iris.decode_width, {"scale": 256.0, "offset": 0.0, "nyquist": 26.7}),
        (iris.decode_phidp, {"scale": 254.0, "offset": -1.0}),
        (iris.decode_phidp2, {"scale": 65534.0, "offset": -1.0}),
        (iris.decode_sqi, {"scale": 253.0, "offset": -1.0}),
        (iris.decode_kdp, {"wavelength": 10.0}),
    ],
    ids=["array", "vel", "width", "phidp", "phidp2", "sqi", "kdp"],
)
def test_moment_decoders_return_float32(decoder, kwargs):
    # the moments are declared float32 (#585); raw 0 is no data
    raw = np.arange(1, 256, dtype="uint8")
    if decoder is iris.decode_kdp:
        raw = raw.astype("int8")
    assert decoder(raw, **kwargs).dtype == np.float32


def test_decode_velc():
    """4.4.42: raw 128 is zero velocity, one step of 75 / 127 m/s on both
    sides, raw 0 is no data (#477)."""
    decoded = _decode_raw(_ENTRIES["DB_VELC"], [0, 1, 2, 128, 129, 254, 255])
    np.testing.assert_allclose(
        decoded.filled(),
        [np.nan, -75.0, -74.409449, 0.0, 0.590551, 74.409449, 75.0],
        atol=1e-6,
    )
    assert decoded[3] == 0.0  # exactly zero, not just within atol


def test_decode_kdp():
    # raw values as int8: -128 is 128, -1 is 255 as uint8
    raw = np.array([0, 1, 2, 127, -128, -127, -126, -2, -1], dtype="int8")
    decoded = iris.decode_kdp(raw, wavelength=10.0)
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(
        decoded,
        [np.nan, -15.0, -14.257469, -0.025, 0.0, 0.025, 0.026302, 14.257469, np.nan],
        rtol=1e-6,
    )


def test_decode_phidp():
    np.testing.assert_array_almost_equal(
        iris.decode_phidp(np.arange(0, 10, dtype="uint8"), scale=254.0, offset=-1),
        [
            -0.70866142,
            0.0,
            0.70866142,
            1.41732283,
            2.12598425,
            2.83464567,
            3.54330709,
            4.2519685,
            4.96062992,
            5.66929134,
        ],
    )


def test_decode_phidp2():
    np.testing.assert_array_almost_equal(
        iris.decode_phidp2(np.arange(0, 10, dtype="uint16"), scale=65534.0, offset=-1),
        [
            -0.00549333,
            0.0,
            0.00549333,
            0.01098666,
            0.01648,
            0.02197333,
            0.02746666,
            0.03295999,
            0.03845332,
            0.04394665,
        ],
    )


def test_decode_sqi():
    np.testing.assert_array_almost_equal(
        iris.decode_sqi(np.arange(0, 10, dtype="uint8"), scale=253.0, offset=-1),
        [
            np.nan,
            0.0,
            0.06286946,
            0.08891084,
            0.1088931,
            0.12573892,
            0.14058039,
            0.1539981,
            0.16633696,
            0.17782169,
        ],
    )


def test_decode_rainrate2():
    vals = np.array(
        [0, 1, 2, 255, 1000, 9096, 22634, 34922, 50000, 65534, 65535],
        dtype="uint16",
    )
    prod = iris.SIGMET_DATA_TYPES[13]
    # raw 0 is no data
    np.testing.assert_allclose(
        iris.decode_array(vals.copy(), **prod["fkw"]).filled(np.nan),
        [
            np.nan,
            0.00000000e00,
            1.00000000e-04,
            2.54000000e-02,
            9.99000000e-02,
            9.99900000e-01,
            9.99990000e00,
            7.99999000e01,
            1.01253110e03,
            1.34184959e04,
            1.34201343e04,
        ],
        rtol=1e-7,
    )


def test_decode_time():
    timestring = b"\xd1\x9a\x00\x000\t\xdd\x07\x0b\x00\x19\x00"
    assert (
        iris.decode_time(timestring).isoformat() == "2013-11-25T11:00:33.304000+00:00"
    )


def test_decode_string():
    assert iris.decode_string(b"EEST\x00\x00\x00\x00") == "EEST"


def test__get_fmt_string():
    fmt = "<12sHHi12s12s12s6s12s12sHiiiiiiiiii2sH12sHB1shhiihh80s16s12s48s"
    assert iris._get_fmt_string(iris.PRODUCT_CONFIGURATION) == fmt


def test_read_from_record(iris0_file, file_or_filelike):
    """Test reading a specified number of words from a record."""
    with _get_data_file(iris0_file, file_or_filelike) as sigmetfile:
        data = iris.IrisRecordFile(sigmetfile, loaddata=True)
        data.init_record(0)  # Start from the first record
        record_data = data.read_from_record(10, dtype="int16")
        assert len(record_data) == 10
        assert isinstance(record_data, np.ndarray)


def test_decode_data(iris0_file, file_or_filelike):
    """Test decoding of data with provided product function."""

    # Sample data to decode
    data = np.array([0, 2, 3, 128, 255], dtype="int16")
    # Sample product dict with decoding function and parameters
    prod = {
        "func": iris.decode_vel,
        "dtype": "int16",
        "fkw": {"scale": 0.5, "offset": -1},
    }

    # Open the file as per the testing framework
    with _get_data_file(iris0_file, file_or_filelike) as sigmetfile:
        iris_file = iris.IrisRawFile(sigmetfile, loaddata=False)

        # Decode data using the provided product function
        decoded_data = iris_file.decode_data(data, prod)

    # Check that the decoded data is as expected
    assert isinstance(decoded_data, np.ndarray), "Decoded data should be a numpy array"
    assert decoded_data.dtype == np.float32

    # Expected decoded values
    expected_data = [-13.325, 13.325, 26.65, 1692.275, 3384.55]
    np.testing.assert_array_almost_equal(decoded_data, expected_data, decimal=2)


def test_get_sweep(iris0_file, file_or_filelike):
    """Test retrieval of sweep data for specified moments."""

    # Select the sweep number and moments to retrieve
    sweep_number = 1
    moments = ["DB_DBZ", "DB_VEL"]

    # Open the file and load data
    with _get_data_file(iris0_file, file_or_filelike) as sigmetfile:
        iris_file = iris.IrisRawFile(sigmetfile, loaddata=True)

        # Use get_sweep to retrieve data for the selected sweep and moments
        iris_file.get_sweep(sweep_number, moments)
        sweep_data = iris_file.data[sweep_number]["sweep_data"]

    # Verify that sweep_data structure is populated with the selected moments
    for moment in moments:
        assert moment in sweep_data, f"{moment} should be in sweep_data"
        moment_data = sweep_data[moment]
        assert moment_data.shape == (360, 664), f"{moment} data shape mismatch"

        # raw 0 is "no data" for both moments: masked, never -32 dBZ (#465)
        assert isinstance(
            moment_data, np.ma.MaskedArray
        ), f"{moment} should be a masked array"
        assert moment_data.mask.sum() > 0, f"{moment} should have masked values"


def test_array_from_file(iris0_file, file_or_filelike):
    """Test retrieving an array from a file."""
    with _get_data_file(iris0_file, file_or_filelike) as sigmetfile:
        data = iris.IrisRawFile(sigmetfile, loaddata=True)
        array_data = data.read_from_file(5)  # Adjusted to read_from_file

        # Assertions for the read array
        assert len(array_data) == 5
        assert isinstance(array_data, np.ndarray)


def test_iris_open_mfdataset_context_manager(iris0_file):
    with open_mfdataset(
        [iris0_file],
        engine="iris",
        concat_dim="volume_time",
        combine="nested",
        group="sweep_0",
    ) as ds:
        assert ds is not None
        # closer must exist while inside context
        assert callable(getattr(ds, "_close", None))


def test_iris_dataset_has_close(iris0_file):
    ds = open_dataset(iris0_file, engine="iris", group="sweep_0")
    assert callable(getattr(ds, "_close", None))
    ds.close()


def test_open_iris_datatree(iris0_file):
    # Define kwargs to pass into the function
    kwargs = {
        "sweep": [0, 1, 2, 4],  # Test with specific sweeps
        "ray_dim": "auto",
        "reindex_coord": {
            "angle": {
                "start_angle": 0.0,
                "stop_angle": 360.0,
                "angle_res": 1.0,
                "direction": 1,
            }
        },
        "fix_second_angle": True,
        "site_as_coords": True,
    }

    # Call the function with an actual Iris/Sigmet file
    dtree = open_iris_datatree(iris0_file, **kwargs)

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
    assert len(sweep_groups) == 4, "Expected four sweep groups in the DataTree"

    # Verify a sample variable in one of the sweep groups (adjust based on expected variables)
    sample_sweep = sweep_groups[0]
    assert (
        len(dtree[sample_sweep].data_vars) == 12
    ), f"Expected data variables in {sample_sweep}"
    assert dtree[sample_sweep]["DBZH"].shape == (360, 664)
    assert (
        "DBZH" in dtree[sample_sweep].data_vars
    ), f"DBZH should be a data variable in {sample_sweep}"
    assert (
        "VRADH" in dtree[sample_sweep].data_vars
    ), f"VRADH should be a data variable in {sample_sweep}"

    # Station coords should be on root as coordinates, NOT on sweeps
    assert "latitude" in dtree.dataset.coords
    assert "longitude" in dtree.dataset.coords
    assert "altitude" in dtree.dataset.coords
    assert "latitude" not in dtree.dataset.data_vars

    # Validate attributes
    assert len(dtree.attrs) == 10
    assert (
        dtree.attrs["instrument_name"] == "Corozal, Radar"
    ), "Instrument name should match expected value"
    assert dtree.attrs["source"] == "Sigmet", "Source should match expected value"


def test_open_iris_datatree_optional_groups(iris0_file):
    """Test that optional_groups=True includes metadata subgroups."""
    dtree = open_iris_datatree(iris0_file, optional_groups=True)
    assert "radar_parameters" in dtree.children
    assert "georeferencing_correction" in dtree.children
    assert "radar_calibration" in dtree.children


# IRIS Programming Guide 4.3.50 (task_calib_info), 4.3.52 (task_dsp_info) and
# 4.3.57 (task_misc_info)
_TASK_METADATA = [
    # fixture, beam width, receiver bandwidth (Hz), radar constant H/V (dB),
    # noise at calibration H/V (dBm), pulse width (s)
    ("iris0_file", (0.95, 0.95), 1.048e6, (67.1, 70.1), (-81.4, -81.78), 1e-6),
    ("iris1_file", (0.95, 0.95), 559e3, (63.2, 66.2), (-82.39, -83.09), 2e-6),
    ("iris_arouca_file", (0.95, 0.95), 601e3, (62.9, 66.2), (-110.35, -110.25), 2e-6),
    # unset receiver bandwidth (0 kHz) is left out
    ("iris_raw_na_file", (1.1, 1.1), None, (68.58, 71.58), (-74.61, -75.33), 0.8e-6),
]


@pytest.mark.parametrize("kind", ["path", "bytesio"])
@pytest.mark.parametrize(
    "file_fixture, beam, bandwidth, constant, noise, pulse_width",
    _TASK_METADATA,
    ids=["cor-main", "SUR", "arouca", "RAW_NA"],
)
def test_iris_task_metadata(
    file_fixture, beam, bandwidth, constant, noise, pulse_width, kind, request, closing
):
    filename = request.getfixturevalue(file_fixture)
    if kind == "bytesio":
        with open(filename, "rb") as fh:
            filename = io.BytesIO(fh.read())
    dtree = closing(
        xd.open_datatree(filename, engine="iris", sweep=0, optional_groups=True)
    )
    params = dtree["radar_parameters"].dataset
    np.testing.assert_allclose(params.radar_beam_width_h, beam[0], rtol=1e-6)
    np.testing.assert_allclose(params.radar_beam_width_v, beam[1], rtol=1e-6)
    if bandwidth is None:
        assert "radar_receiver_bandwidth" not in params
    else:
        np.testing.assert_allclose(params.radar_receiver_bandwidth, bandwidth)
    calib = dtree["radar_calibration"].dataset
    np.testing.assert_allclose(calib.radar_constant_h, constant[0])
    np.testing.assert_allclose(calib.radar_constant_v, constant[1])
    np.testing.assert_allclose(calib.noise_hc, noise[0])
    np.testing.assert_allclose(calib.noise_vc, noise[1])
    # the pulse width the radar constant and the noise belong to
    np.testing.assert_allclose(calib.pulse_width, pulse_width)
    # the I0 cal values are not noise levels, they are not mapped
    assert not {"i0_dbm_hc", "i0_dbm_vc"} & set(calib.data_vars)
    units = {
        "radar_beam_width_h": "degrees",
        "radar_beam_width_v": "degrees",
        "radar_receiver_bandwidth": "s-1",
        "radar_constant_h": "dB",
        "radar_constant_v": "dB",
        "noise_hc": "dBm",
        "noise_vc": "dBm",
        "pulse_width": "s",
    }
    for group in (params, calib):
        assert {k: v.attrs["units"] for k, v in group.data_vars.items()} == {
            k: units[k] for k in group.data_vars
        }
    # the values are no attributes of the root or of the sweeps
    names = {"radar_constant_h", "noise_hc", "radar_beam_width_h"}
    assert not names & set(dtree.attrs)
    assert not names & set(dtree["sweep_0"].attrs)


def test_iris_task_metadata_of_a_selected_sweep(iris0_file, closing):
    # the values come from the task configuration: any sweep selection has them
    dtree = closing(
        xd.open_datatree(iris0_file, engine="iris", sweep=[1], optional_groups=True)
    )
    np.testing.assert_allclose(
        dtree["radar_calibration"].dataset.radar_constant_h, 67.1
    )


class _TaskStore(iris.IrisStore):
    """Store on a given task configuration, without a file."""

    def __init__(self, misc, calib):
        task = {"task_misc_info": misc, "task_calib_info": calib}
        self._root = SimpleNamespace(ingest_header={"task_configuration": task})

    @property
    def root(self):
        return self._root


def test_iris_store_task_metadata_skips_unset_values():
    # 0 is an unset configuration (and a missing field is left out)
    store = _TaskStore(
        {}, {"horizontal_radar_constant": 0, "vertical_radar_constant": 6710}
    )
    assert dict(store.get_calibration_parameters()) == {"radar_constant_v": 67.1}
    store = _TaskStore(
        {"horizontal_beam_width": 0.95, "vertical_beam_width": 0},
        {"receiver_bandwidth": 0},
    )
    assert dict(store.get_radar_parameters()) == {"radar_beam_width_h": 0.95}
    store = _TaskStore({}, {"receiver_bandwidth": 1048})
    assert dict(store.get_radar_parameters()) == {"radar_receiver_bandwidth": 1.048e6}


@pytest.mark.parametrize(("raw", "expected"), [(7010, 70.1), (-10899, -108.99)])
def test_iris_store_hundredths_have_no_float_noise(raw, expected):
    # raw * 0.01 gives 70.10000000000001 and -108.99000000000001
    store = _TaskStore(
        {}, {"vertical_radar_constant": raw, "horizontal_noise_calibration": raw}
    )
    assert dict(store.get_calibration_parameters()) == {
        "radar_constant_v": expected,
        "noise_hc": expected,
    }


def test_iris_i0_cal_values_are_not_mapped():
    store = _TaskStore(
        {}, {"horizontal_io_cal_value": -10866, "vertical_io_cal_value": -10899}
    )
    assert dict(store.get_calibration_parameters()) == {}


def test_receiver_bandwidth_is_decoded_unsigned():
    # 4.3.50 byte 60: a bandwidth above 32767 kHz is not negative
    calib = iris.TASK_CALIB_INFO
    prefix = OrderedDict(list(calib.items())[: list(calib).index("receiver_bandwidth")])
    offset = struct.calcsize(iris._get_fmt_string(prefix))
    buffer = bytearray(struct.calcsize(iris._get_fmt_string(calib)))
    struct.pack_into("<H", buffer, offset, 40000)
    assert (
        iris._unpack_dictionary(bytes(buffer), calib, False)["receiver_bandwidth"]
        == 40000
    )


def test_receiver_bandwidth_is_unsigned():
    # 4.3.50 byte 60 is UINT2, as in product_end (4.3.25); SINT2 turned values
    # above 32767 kHz negative
    assert dict(iris.TASK_CALIB_INFO)["receiver_bandwidth"] is iris.UINT2
    assert dict(iris.PRODUCT_END)["receiver_bandwidth"] is iris.UINT2


def test_first_loaded_moment_aligned_with_others(iris0_file):
    """Regression for openradar/xradar#357.

    The first moment loaded in a sweep takes the on-the-fly path in
    ``IrisRawFile._get_ray_record_offsets_and_data``. An off-by-one in
    that path (``j = -1``) caused its first matching ray to be written
    to ``raw_data[-1]`` (the last row), rotating the whole moment by 1
    ray. Subsequent moments use a separate cache-hit path and were fine.

    ``iris0_file`` (cor-main) has DB_DBZ as ``data_types[0]`` and no
    DB_XHDR, so DBZH is the first-loaded user-visible moment. Per-row
    correlation between DBZH and other moments derived from the same
    dwell must peak at k=0 (no offset).
    """
    dtree = open_iris_datatree(iris0_file)
    sw = dtree["sweep_0"].to_dataset()

    def best_shift(a, b):
        m = ~(np.isnan(a) | np.isnan(b))
        a = np.where(m, a, 0.0)
        b = np.where(m, b, 0.0)
        a = a - a.mean()
        b = b - b.mean()
        scores = [(((a * np.roll(b, k, axis=0)).sum()), k) for k in range(-3, 4)]
        return max(scores)[1]

    # Moments physically related to DBZH (reflectivity-like statistics).
    # VRADH is excluded — velocity correlates poorly with reflectivity and
    # the noise-driven peak is not informative for alignment.
    related = [m for m in ("ZDR", "KDP", "PHIDP", "RHOHV") if m in sw.data_vars]
    assert related, "test fixture must expose at least one DBZH-related moment"

    for moment in related:
        assert (
            best_shift(sw["DBZH"].values, sw[moment].values) == 0
        ), f"DBZH is row-rotated relative to {moment}"


@pytest.mark.parametrize("file_fixture", ["iris0_file", "iris1_file"])
def test_range_attrs_match_range(file_fixture, request):
    # the header range fields are in cm, the attrs are in m (#525)
    path = request.getfixturevalue(file_fixture)
    with xd.open_datatree(path, engine="iris") as dtree:
        rng = dtree["sweep_0"].dataset["range"]
        # also what the CfRadial1 export writes
        exported = xd.transform.to_cfradial1(dtree)["range"].attrs
        for attrs in (rng.attrs, exported):
            np.testing.assert_allclose(
                attrs["meters_between_gates"], np.diff(rng.values)[0]
            )
            np.testing.assert_allclose(
                attrs["meters_to_center_of_first_gate"], rng.values[0]
            )
            assert attrs["spacing_is_constant"] == "true"


def _patch_range_info(monkeypatch, **fields):
    """Serve a deep copy of the ingest header with ``task_range_info`` updated."""

    def header(self):
        hdr = copy.deepcopy(self._ingest_header)
        hdr["task_configuration"]["task_range_info"].update(fields)
        return hdr

    monkeypatch.setattr(iris.IrisIngestHeader, "ingest_header", property(header))


@pytest.mark.parametrize(
    "first_bin, step, spacing, first_centre",
    [
        # an odd centimetre step gives the exact header metres (125.01 m);
        # float32 range values misread such steps beyond about 168 km
        (12345, 12501, 125.01, 123.45),
        # a first bin of 0 means the first gate is centred at half a step
        (0, 30000, 300.0, 150.0),
    ],
)
def test_range_attrs_follow_the_header_exactly(
    iris0_file, monkeypatch, first_bin, step, spacing, first_centre
):
    _patch_range_info(monkeypatch, range_first_bin=first_bin, step_output_bins=step)
    with open_dataset(iris0_file, engine="iris", group="sweep_0") as ds:
        attrs = ds["range"].attrs
        first = ds["range"].values[0]
    assert attrs["meters_between_gates"] == spacing
    assert attrs["meters_to_center_of_first_gate"] == first_centre
    assert attrs["spacing_is_constant"] == "true"
    np.testing.assert_allclose(first, first_centre, rtol=1e-6)


def test_range_attrs_variable_spacing_flag(iris0_file, monkeypatch):
    # with variable bin spacing in the header there is no single gate spacing
    _patch_range_info(monkeypatch, variable_range_bin_spacing_flag=1)
    with open_dataset(iris0_file, engine="iris", group="sweep_0") as ds:
        attrs = ds["range"].attrs
        first = ds["range"].values[0]
    assert attrs["spacing_is_constant"] == "false"
    assert "meters_between_gates" not in attrs
    np.testing.assert_allclose(attrs["meters_to_center_of_first_gate"], first)


def _task_range_info(first, step, n, variable=0):
    # range_last_bin as the IRIS headers give it: the last bin for a non-zero
    # first bin, the end of the last gate for a first bin of 0 (SUR fixture)
    return {
        "range_first_bin": first,
        "range_last_bin": first + step * (n - 1) if first else step * n - 1,
        "step_output_bins": step,
        "number_output_bins": n,
        "variable_range_bin_spacing_flag": variable,
    }


@pytest.mark.parametrize(
    "first, step, n",
    [
        # the #525 case: float32 centimetres were off beyond 2**24 cm
        pytest.param(12345, 12501, 2400, id="odd-cm-step-to-300km"),
        # SUR and IDEAM-like headers
        pytest.param(0, 30000, 833, id="first-bin-zero-sur-header"),
        pytest.param(100000, 30000, 994, id="ideam-like"),
        pytest.param(0, 30000, 1, id="one-gate"),
        pytest.param(0, 30000, 0, id="no-gates"),
    ],
)
def test_range_centers_round_once(first, step, n):
    # every gate is the float32 nearest the exact header distance (#525)
    rng = iris._range_centers(_task_range_info(first, step, n))
    start = first if first else step / 2
    exact = (start + step * np.arange(n, dtype="int64")) / 1e2
    assert rng.dtype == np.float32 and rng.size == n
    np.testing.assert_array_equal(rng, exact.astype("float32"))


def test_range_centers_far_gates():
    # hard-coded far gates of the odd-cm case; float32 centimetres gave
    # 167886.88 m for gate 1342 before (#525)
    rng = iris._range_centers(_task_range_info(12345, 12501, 2400))
    assert rng[1342] == np.float32(167886.87)
    assert rng[-1] == np.float32(300022.44)


def test_range_centers_of_the_sur_header():
    # the SUR fixture's task_range_info, with hard-coded gate centers
    task = {
        "range_first_bin": 0,
        "range_last_bin": 24989999,
        "step_output_bins": 30000,
        "number_output_bins": 833,
    }
    rng = iris._range_centers(task)
    assert rng.size == 833
    assert (rng[0], rng[1], rng[-1]) == (150.0, 450.0, 249750.0)


def test_range_centers_reject_a_zero_step():
    # a corrupt header must not open with a made-up range
    with pytest.raises(ZeroDivisionError):
        iris._range_centers(_task_range_info(100000, 0, 994))


@pytest.mark.parametrize(
    "lon, lat, expected",
    [
        (10.5, 52.3, (10.5, 52.3)),
        (288.5, 4.6, (-71.5, 4.6)),
        (151.2, 326.1, (151.2, -33.9)),
        (300.0, 340.0, (-60.0, -20.0)),
    ],
)
def test_site_coords_fold(lon, lat, expected):
    # BIN4 angles are decoded to [0, 360), southern latitudes must fold
    # by latitude, not longitude (#391)
    obj = SimpleNamespace(
        rawdata=False,
        ingest_header={
            "ingest_configuration": {
                "longitude_radar": lon,
                "latitude_radar": lat,
                "altitude_radar": 12300,
            }
        },
    )
    lon_out, lat_out, alt = iris.IrisRawFile.site_coords.fget(obj)
    np.testing.assert_allclose((lon_out, lat_out), expected)
    assert alt == 123.0


def test_iris_8bit_without_decoding(iris0_file):
    # DB_HCLASS (type 55) holds two 8-bit classes per 16-bit word, which were
    # returned as packed int16 words (#390)
    with open_dataset(iris0_file, engine="iris", group="sweep_0", ray_dim="time") as ds:
        hclass = ds.DB_HCLASS
        assert hclass.dtype == np.uint8
        assert hclass.shape == ds.DBZH.shape
        values = hclass.values

    raw = iris.IrisRawFile(iris0_file, rawdata=True)
    expected = _raw_words(raw, 1, "DB_HCLASS", values.shape[1])
    np.testing.assert_array_equal(
        np.sort(values, axis=None), np.sort(expected, axis=None)
    )
    # classes, no packed words
    assert values.max() < 256
    assert {0, 9, 17}.issubset(np.unique(values))


@pytest.mark.parametrize("nbins", [5, 6])
@pytest.mark.parametrize(
    "name",
    # DB_XHDR is a structure, DB_HCLASS is tested on a file above; pin the #628 types
    sorted(
        {
            e["name"]
            for e in iris.SIGMET_DATA_TYPES.values()
            if e["func"] is None
            and e["name"] not in ("DB_XHDR", "DB_HCLASS")
            and iris.get_dtype_size(e.get("dtype", "int16")) == 1
        }
        | {"DB_USER", "DB_OTHER"}
    ),
)
def test_iris_8bit_types_without_decoding(name, nbins):
    # 1-byte types without decoding function, DB_USER and DB_OTHER were
    # returned as packed int16 words (#628)
    values = np.array(
        [[1, 2, 0x7F, 0x80, 0xFF, 3], [0xFE, 0x81, 0, 4, 5, 0x90]], dtype="uint8"
    )[:, :nbins]
    # a ray holds one word per range bin, the bytes fill the first words
    words = np.zeros((2, nbins), dtype="int16")
    words.view("uint8")[:, :nbins] = values
    stub = SimpleNamespace(_rawdata=False)
    data = iris.IrisRawFile.decode_data(stub, words, _ENTRIES[name])
    assert data.dtype == np.uint8
    assert data.shape == (2, nbins)
    np.testing.assert_array_equal(data, values)
    # the lazy array declares the dtype it loads
    root = SimpleNamespace(
        product_hdr={"product_end": {"number_bins": nbins}},
        data_types_dict=[_ENTRIES[name]],
    )
    var = {"sweep_number": 1, "number_rays_file_written": 2}
    wrapper = iris.IrisArrayWrapper(SimpleNamespace(_group=1, root=root), name, var)
    assert wrapper.dtype == data.dtype
    assert wrapper.shape == data.shape


@pytest.mark.parametrize(
    "file_fixture, sweep, ray, start, stop",
    [
        # sweep 5 is at 5.0 deg
        ("iris0_file", 5, 0, 911, 911),
        # start != stop
        ("iris_raw_na_file", 11, 126, 2000, 1995),
        # the sweep dips below 0 deg
        ("iris_arouca_file", 1, 178, -19, -19),
    ],
)
def test_rawdata_elevation_is_the_bin2_count(
    file_fixture, sweep, ray, start, stop, request
):
    """With ``rawdata=True`` the elevations are the BIN2 counts as stored
    (int16 words), degrees = 360 * count / 2**16, cast first (IRIS Programming Guide
    M212927EN-B, 4.2), not shifted by 360 like decoded degrees above 180
    (#635). The decoded elevations, negative ones included, are unchanged.
    The pinned counts are the ray-header words of the file."""
    path = request.getfixturevalue(file_fixture)
    with (
        iris.IrisRawFile(path, loaddata=False, rawdata=True) as raw,
        iris.IrisRawFile(path, loaddata=False) as decoded,
    ):
        for num, sweep_info in raw.data.items():
            # any type reads the ray headers
            name = next(iter(sweep_info["ingest_data_hdrs"]))
            raw.get_moment(num, name)
            decoded.get_moment(num, name)
            r = raw.data[num]["sweep_data"]
            d = decoded.data[num]["sweep_data"]
            for key in ["ele_start", "ele_stop"]:
                expected = np.round(d[key] * 2**16 / 360)
                np.testing.assert_array_equal(r[key], expected, err_msg=f"{num} {key}")
            np.testing.assert_allclose(
                r["elevation"] * 360 / 2**16, d["elevation"], rtol=1e-12, atol=1e-12
            )
        r = raw.data[sweep]["sweep_data"]
        assert (r["ele_start"][ray], r["ele_stop"][ray]) == (start, stop)
        assert r["ele_start"].dtype == r["ele_stop"].dtype == np.int16
        assert r["elevation"].dtype == np.float64
        assert r["elevation"][ray] == (start + stop) / 2
        d = decoded.data[sweep]["sweep_data"]
        assert d["ele_start"][ray] == start * 360 / 2**16


def test_rawdata_elevation_mean_past_zenith(iris0_file, monkeypatch):
    """With ``rawdata=True`` the mean ``elevation`` of two int16 BIN2 counts
    does not wrap from count 16384 (90 deg) up (#635)."""
    decode = iris.IrisRawFile.decode_data

    def zenith(self, data, prod):
        out = decode(self, data, prod)
        if prod is iris.BIN2 and out.ndim == 2 and out.shape[1] == 4:
            # ele_start and ele_stop of the first two rays: 90.0 and 91.7 deg
            out = out.copy()
            out[:2, 1] = [16384, 16700]
            out[:2, 3] = [16384, 16701]
        return out

    monkeypatch.setattr(iris.IrisRawFile, "decode_data", zenith)
    with iris.IrisRawFile(iris0_file, loaddata=False, rawdata=True) as raw:
        raw.get_moment(1, "DB_DBZ")
        elevation = raw.data[1]["sweep_data"]["elevation"][:2]
    np.testing.assert_array_equal(elevation, [16384.0, 16700.5])


@pytest.mark.parametrize(
    "file_fixture, sweep, ray, start, stop, azimuth",
    [
        ("iris0_file", 5, 200, -29191, -29035, -29113.0),
        # across north (count 0)
        ("iris0_file", 5, 0, -56, 91, 17.5),
        # across the int16 wrap (180 deg)
        ("iris0_file", 5, 180, 32706, -32674, -32752.0),
        # counter-clockwise
        ("iris1_file", 1, 82, 15047, 14949, 14998.0),
    ],
)
def test_rawdata_azimuth_is_the_bin2_mean(
    file_fixture, sweep, ray, start, stop, azimuth, request
):
    """With ``rawdata=True`` the mean ``azimuth`` is in BIN2 counts, signed
    like ``azi_start`` and ``azi_stop``, and takes the wrap at 2**16 counts
    the shorter way round: ``360 * azimuth / 2**16`` is the decoded azimuth
    (#639). The pinned counts are the ray-header words of the file."""
    path = request.getfixturevalue(file_fixture)
    with (
        iris.IrisRawFile(path, loaddata=False, rawdata=True) as raw,
        iris.IrisRawFile(path, loaddata=False) as decoded,
    ):
        for num, sweep_info in raw.data.items():
            name = next(iter(sweep_info["ingest_data_hdrs"]))
            raw.get_moment(num, name)
            decoded.get_moment(num, name)
            az = raw.data[num]["sweep_data"]["azimuth"]
            assert az.dtype == np.float64
            assert np.all((az >= -(2**15)) & (az < 2**15))
            diff = (az * 360 / 2**16 - decoded.data[num]["sweep_data"]["azimuth"]) % 360
            np.testing.assert_allclose(np.minimum(diff, 360 - diff), 0, atol=1e-9)
        r = raw.data[sweep]["sweep_data"]
        assert (r["azi_start"][ray], r["azi_stop"][ray]) == (start, stop)
        assert r["azimuth"][ray] == azimuth


@pytest.mark.parametrize(
    "file_fixture, lon, lat",
    [
        ("iris0_file", 3396806122, 111323166),
        ("iris1_file", 304449474, 697721136),
        ("iris_arouca_file", 4196186362, 487300070),
    ],
)
def test_rawdata_site_coords_are_the_bin4_counts(file_fixture, lon, lat, request):
    """With ``rawdata=True`` longitude and latitude are the BIN4 counts as
    stored, not shifted by 360 like decoded degrees above 180 (#639)."""
    path = request.getfixturevalue(file_fixture)
    # ingest_header is record 2: 12-byte structure_header, then
    # ingest_configuration with latitude and longitude at 168 (4.3.14)
    with open(path, "rb") as fh:
        fh.seek(6144 + 12 + 168)
        assert struct.unpack("<II", fh.read(8)) == (lat, lon)
    with (
        iris.IrisRawFile(path, loaddata=False, rawdata=True) as raw,
        iris.IrisRawFile(path, loaddata=False) as decoded,
    ):
        assert raw.site_coords[:2] == (lon, lat)
        lon_deg, lat_deg, _ = decoded.site_coords
    folded = [(360 * c / 2**32 + 180) % 360 - 180 for c in (lon, lat)]
    np.testing.assert_allclose((lon_deg, lat_deg), folded)


@pytest.mark.parametrize(
    "file_fixture, dtime_ms",
    [
        ("iris1_file", [3672, 3730, 3790]),
        ("iris_arouca_file", [14624, 14664, 14706]),
    ],
)
def test_rawdata_opens_extended_header(file_fixture, dtime_ms, request):
    """With ``rawdata=True`` files with ``DB_XHDR`` open (#639): the moment
    keeps the stored words, ``dtime_ms`` (SINT4, 4.3.8) is read from them.
    The pinned times are the extended-header words of the file."""
    path = request.getfixturevalue(file_fixture)
    with (
        iris.IrisRawFile(path, rawdata=True) as raw,
        iris.IrisRawFile(path) as decoded,
    ):
        r = raw.data[1]["sweep_data"]
        d = decoded.data[1]["sweep_data"]
        assert r.keys() == d.keys()
        xhdr = r["DB_XHDR"]
        assert xhdr.dtype == np.int16
        assert xhdr.shape == (d["DB_XHDR"].shape[0], raw.nbins)
        np.testing.assert_array_equal(r["dtime_ms"], d["dtime_ms"])
        np.testing.assert_array_equal(r["dtime_ms"][:3], dtime_ms)
        # the first stored word is the low word of dtime_ms
        np.testing.assert_array_equal(xhdr[:3, 0], dtime_ms)


@pytest.mark.parametrize(
    "identifiers, nbytes, n_flags, last",
    [
        ([1, 2, 3, 0, 0, 0], 1, 17, ("cell_convection", 192, 64)),
        ([2, 0, 0, 0, 0, 0], 1, 8, ("precip_heavy_precipitation", 7, 7)),
        ([3, 1, 0, 0, 0, 0], 1, 9, ("meteo_hail", 56, 48)),
        ([0, 0, 0, 1, 0, 0], 2, 7, ("meteo_hail", 7 << 8, 6 << 8)),
        # classes beyond the 2-bit segment are not representable
        ([0, 0, 2, 0, 0, 0], 1, 4, ("precip_precipitation", 192, 192)),
        ([0, 0, 0, 0, 0, 0], 1, 0, None),
        ([9, 255, 0, 0, 0, 0], 1, 0, None),
    ],
)
def test_hclass_flag_attrs(identifiers, nbytes, n_flags, last):
    # HydroClass bit segments, IRIS Programming Guide 4.4.14, Tables 10-12
    attrs = iris.hclass_flag_attrs(identifiers, nbytes=nbytes)
    if last is None:
        assert attrs == {}
        return
    meanings = attrs["flag_meanings"].split()
    assert len(meanings) == len(attrs["flag_masks"]) == len(attrs["flag_values"])
    assert len(meanings) == n_flags
    assert (meanings[-1], attrs["flag_masks"][-1], attrs["flag_values"][-1]) == last
    assert attrs["flag_masks"].dtype == (np.uint8 if nbytes == 1 else np.uint16)
    # values lie within their masks
    assert np.all(attrs["flag_values"] & ~attrs["flag_masks"] == 0)


def test_iris_hclass_flag_attrs(iris0_file, monkeypatch):
    # the sample stores no classifier identifiers, so there are no flags
    with open_dataset(iris0_file, engine="iris", group="sweep_0") as ds:
        assert "flag_meanings" not in ds.DB_HCLASS.attrs

    init = iris.IrisRawFile.__init__

    def init_with_identifiers(self, *args, **kwargs):
        init(self, *args, **kwargs)
        task_end_info = self.ingest_header["task_configuration"]["task_end_info"]
        task_end_info["echo_class_identifiers"] = bytes([1, 2, 3, 0, 0, 0])

    monkeypatch.setattr(iris.IrisRawFile, "__init__", init_with_identifiers)
    with open_dataset(iris0_file, engine="iris", group="sweep_0") as ds:
        hclass = ds.DB_HCLASS
        attrs = hclass.attrs
        assert hclass.dtype == np.uint8
        value = 106  # 0b01_101_010
        assert value in np.unique(hclass.values)
        meanings = [
            meaning
            for meaning, mask, flag in zip(
                attrs["flag_meanings"].split(),
                attrs["flag_masks"],
                attrs["flag_values"],
                strict=True,
            )
            if value & mask == flag
        ]
        assert meanings == [
            "meteo_rain",
            "precip_light_precipitation",
            "cell_convection",
        ]
    # the IRIS names are kept with the classes
    assert iris.HCLASS_CLASSIFIERS[1][2][2] == ("MET_CLASS_RAIN", "rain")


# -- helpers shared with the virtual reader ---------------------------------


def test_range_centers(iris0_file):
    from xradar.io.backends.iris import IrisRawFile, _range_centers

    tri = IrisRawFile(iris0_file, loaddata=False).ingest_header["task_configuration"][
        "task_range_info"
    ]
    rng = _range_centers(tri)
    assert rng.dtype == np.float32
    assert rng.size == tri["number_output_bins"]
    np.testing.assert_allclose(np.diff(rng), tri["step_output_bins"] / 100)
    assert rng[0] == tri["range_first_bin"] / 100
    # range_first_bin 0 means "centers start half a step out"
    zero = dict(tri, range_first_bin=0)
    rng0 = _range_centers(zero)
    assert rng0[0] == tri["step_output_bins"] / 2 / 100
    assert rng0.size == tri["number_output_bins"]


def test_root_attrs_carry_the_rhi_limits(iris0_file):
    """RHI tasks report their elevation limits in the root attrs."""
    from xradar.io.backends.iris import IrisRawFile, _root_attrs

    raw = IrisRawFile(iris0_file, loaddata=False)
    ingest = raw.ingest_header
    scan_info = dict(ingest["task_configuration"]["task_scan_info"])
    scan_info["antenna_scan_mode"] = 2
    scan_info["task_type_scan_info"] = {
        "lower_elevation_limit": 0.5,
        "upper_elevation_limit": 45.0,
    }
    rhi = {
        **ingest,
        "task_configuration": {
            **ingest["task_configuration"],
            "task_scan_info": scan_info,
        },
    }
    attrs = _root_attrs(raw.product_hdr, rhi)
    assert attrs["elevation_lower_limit"] == 0.5
    assert attrs["elevation_upper_limit"] == 45.0
    assert "elevation_lower_limit" not in _root_attrs(raw.product_hdr, ingest)


def test_root_attrs_are_stripped(iris0_file):
    from xradar.io.backends.iris import IrisRawFile, _root_attrs

    raw = IrisRawFile(iris0_file, loaddata=False)
    attrs = _root_attrs(raw.product_hdr, raw.ingest_header)
    assert attrs["scan_name"] == "SURV_HV_300"
    assert attrs["source"] == "Sigmet"
    assert attrs["comment"] == "AEROCIVIL OPERATIONAL DUAL POLE SCAN"


def test_raw_product_bhdrs_contract(iris0_file):
    """The virtual parser builds its sweep index from
    ``IrisRawFile(loaddata=False).raw_product_bhdrs``: one record header per
    record after the two volume headers, each with its sweep number."""
    from pathlib import Path

    from xradar.io.backends.iris import RECORD_BYTES, IrisRawFile

    raw = IrisRawFile(iris0_file, loaddata=False)
    nrecords = Path(iris0_file).stat().st_size // RECORD_BYTES
    assert len(raw.raw_product_bhdrs) == nrecords - 2
    numbers = [bhdr["sweep_number"] for bhdr in raw.raw_product_bhdrs]
    assert numbers[0] == 1 and sorted(numbers) == numbers


# HydroClass flags for classifier identifiers (1, 2, 3) = (meteo, precip,
# cell) in the bit segments 0-2, 3-5 and 6-7 of each word, written out by
# hand so the test does not reuse the code it checks.
HCLASS_MEANINGS = (
    "meteo_no_data meteo_non_meteorological meteo_rain meteo_wet_snow "
    "meteo_snow meteo_graupel meteo_hail "
    "precip_no_data precip_ground_clutter_anomalous_propagation "
    "precip_bio_scatter precip_precipitation precip_large_drops "
    "precip_light_precipitation precip_moderate_precipitation "
    "precip_heavy_precipitation "
    "cell_stratiform cell_convection"
)
HCLASS_MASKS = [0b111] * 7 + [0b111_000] * 8 + [0b11_000_000] * 2
HCLASS_VALUES = (
    list(range(7))  # meteo classes 0-6 in bits 0-2
    + [cls << 3 for cls in range(8)]  # precip classes 0-7 in bits 3-5
    + [cls << 6 for cls in range(2)]  # cell classes 0-1 in bits 6-7
)


@pytest.mark.parametrize(
    "type_name, dtype", [("DB_HCLASS", np.uint8), ("DB_HCLASS2", np.uint16)]
)
def test_moment_cf_attrs_hclass_flags(type_name, dtype):
    """The shared moment-attrs helper returns exactly the CF flag attrs of
    the file's classifiers, typed like the data words."""
    from xradar.io.backends.iris import _moment_cf_attrs

    attrs = _moment_cf_attrs(type_name, bytes([1, 2, 3, 0, 0, 0]))
    assert set(attrs) == {"flag_masks", "flag_values", "flag_meanings"}
    assert attrs["flag_meanings"] == HCLASS_MEANINGS
    for key, expected in (
        ("flag_masks", HCLASS_MASKS),
        ("flag_values", HCLASS_VALUES),
    ):
        assert attrs[key].dtype == dtype
        assert attrs[key].tolist() == expected


def test_moment_cf_attrs_without_flags():
    """No classifier identifiers: no flag attrs. Other types get the CF
    attrs of their mapped moment, also when kept under the Sigmet name."""
    from xradar.io.backends.iris import _moment_cf_attrs

    assert _moment_cf_attrs("DB_HCLASS", bytes(6)) == {}
    assert _moment_cf_attrs("DB_DBZ2", b"") == {
        "units": "dBZ",
        "standard_name": "radar_equivalent_reflectivity_factor_h",
        "long_name": "Equivalent reflectivity factor H",
    }


def test_iris_velocity_no_data_is_nan(iris0_file):
    # DB_VEL raw 0 is "velocity data not available" (IRIS Programming Guide
    # 4.4.44), raw 128 is zero velocity; no-data bins must be NaN, not 0 (#462)
    with open_dataset(iris0_file, engine="iris", group="sweep_0", ray_dim="time") as ds:
        vel = ds.VRADH.values
    raw = iris.IrisRawFile(iris0_file, loaddata=False, rawdata=True)
    words = _raw_words(raw, 1, "DB_VEL", vel.shape[1])
    # rays are sorted in the Dataset, so compare counts
    assert np.isnan(vel).sum() == (words == 0).sum() > 0
    # true zero velocities stay zero
    assert (vel == 0).sum() == (words == 128).sum() > 0


def test_nyquist_matches_the_programming_guide_example():
    """Guide 5.1.2 productx example: 10.63 cm, 840/560 Hz, 2:3 dual PRF gives
    Nyquist 22.32 m/s for width and 44.65 m/s for velocity."""
    nyquist = iris._nyquist(1063, 840)
    one = np.array([1], dtype="uint16")
    kw = {"scale": 1.0, "nyquist": nyquist, "multi_prf_mode_flag": 1}
    assert iris.decode_width(one, **kw)[0] == pytest.approx(22.32, abs=0.005)
    assert iris.decode_vel(one, **kw)[0] == pytest.approx(44.65, abs=0.005)


@pytest.mark.parametrize("multi_prf_mode_flag", [0, 1, 2, 3])
def test_dual_prf_scales_velocity_not_width(multi_prf_mode_flag):
    """Dual-PRF modes 1:1, 2:3, 3:4, 4:5 (task_dsp_info byte 144; the 4.4.44
    text calls the third "4:3") multiply the velocity Nyquist by 1-4; the
    width keeps the single-PRF one (4.4.48)."""
    data = np.array([2, 3], dtype="uint16")
    kw = {"scale": 1.0, "nyquist": 10.0, "multi_prf_mode_flag": multi_prf_mode_flag}
    vel = iris.decode_vel(data, **kw)
    np.testing.assert_allclose(vel, data * 10.0 * (multi_prf_mode_flag + 1))
    np.testing.assert_allclose(iris.decode_width(data, **kw), data * 10.0)


def _header_stub():
    """The headers ``decode_data`` reads for the Nyquist, with a different
    wavelength and PRF in ``product_end`` than in the task configuration
    (dual-PRF flag 1 in both cases)."""
    dsp_info = {"prf": 7777, "multi_prf_mode_flag": 1}
    return SimpleNamespace(
        _rawdata=False,
        product_hdr={"product_end": {"wavelength": 533, "prf": 1000}},
        ingest_header={
            "task_configuration": {
                "task_dsp_info": dsp_info,
                "task_misc_info": {"wavelength": 999},
            }
        },
    )


def test_moment_names_keep_colliding_types():
    # the later, finer flavor keeps the CfRadial name (#527)
    assert iris._moment_names(["DB_DBZ", "DB_VEL", "DB_DBZ2"]) == [
        "DB_DBZ",
        "VRADH",
        "DBZH",
    ]
    assert iris._moment_names(("DB_DBZ", "DB_VEL")) == ["DBZH", "VRADH"]
    with pytest.raises(ValueError, match="appears twice"):
        iris._moment_names(["DB_DBZ", "DB_DBZ2", "DB_DBZ2"])


def test_moment_names_give_the_name_to_the_2_byte_flavor():
    codes = {v["name"]: k for k, v in iris.SIGMET_DATA_TYPES.items()}
    pairs = {}
    for type_name, name in iris.iris_mapping.items():
        pairs.setdefault(name, []).append(type_name)
    pairs = {name: types for name, types in pairs.items() if len(types) > 1}
    assert pairs

    for name, types in pairs.items():
        types = sorted(types, key=codes.get)  # ascending, as in the file
        assert iris._moment_names(types) == [types[0], name]
        sizes = [
            np.dtype(iris.SIGMET_DATA_TYPES[codes[t]]["dtype"]).itemsize for t in types
        ]
        assert sizes == [1, 2]


def test_moment_names_never_lose_a_moment(monkeypatch):
    monkeypatch.setitem(iris.iris_mapping, "TYPE_A", "TYPE_B")
    with pytest.raises(ValueError, match="appears twice"):
        iris._moment_names(["TYPE_B", "TYPE_A"])


def test_data_types_come_in_ascending_order():
    # the 2-byte flavor is the later one: DB_DBZ, DB_DBZ2 and, in the next
    # mask words, DB_SNR8, DB_SNR16
    mask = [1 << 2 | 1 << 9, 0, 1 << 1 | 1 << 2, 0]
    assert iris._data_types_from_dsp_mask(mask) == [2, 9, 65, 66]


def test_eager_reader_keeps_both_colliding_moments(iris0_file, monkeypatch):
    """Two types mapping to one CfRadial name are both kept: the later one
    takes the name, the earlier one keeps its Sigmet name. (The collision is
    staged by mapping DB_VEL onto DBZH: no fixture has DB_DBZ next to
    DB_DBZ2.)"""
    with open_dataset(iris0_file, engine="iris", group="sweep_0") as before:
        dbzh, vradh = before.DBZH.values, before.VRADH.values
    monkeypatch.setitem(iris.iris_mapping, "DB_VEL", "DBZH")
    with open_dataset(iris0_file, engine="iris", group="sweep_0") as ds:
        assert {"DBZH", "DB_DBZ"} <= set(ds.data_vars)
        np.testing.assert_array_equal(ds.DBZH.values, vradh)
        np.testing.assert_array_equal(ds.DB_DBZ.values, dbzh)
        # CF attrs follow the mapped name, also under the Sigmet name
        assert ds.DB_DBZ.attrs["units"] == ds.DBZH.attrs["units"]


#: each decode path with the wavelength and PRF it reads from ``_header_stub``
_DECODE_PATHS = pytest.mark.parametrize(
    "cls, wavelength_prf",
    [(iris.IrisRawFile, (533, 1000)), (iris.IrisIngestDataFile, (999, 7777))],
)


@_DECODE_PATHS
def test_decode_paths_read_their_own_headers(cls, wavelength_prf):
    """RAW products take wavelength and PRF from ``product_end``, ingest
    data files from the task configuration. (2-byte words, viewed the same
    in both paths; the ingest path's 1-byte view has no file test, no
    ingest data file fixture exists.)"""
    data = np.array([2, 3], dtype="uint16")
    nyquist = iris._nyquist(*wavelength_prf)
    for func, factor in ((iris.decode_vel, 2), (iris.decode_width, 1)):
        prod = {"func": func, "dtype": "uint16", "fkw": {"scale": 1.0}}
        decoded = cls.decode_data(_header_stub(), data, prod)
        np.testing.assert_allclose(decoded, data * nyquist * factor, err_msg=func)


@_DECODE_PATHS
@pytest.mark.parametrize("flag", [4, 65535])
def test_undefined_multi_prf_flag_warns_and_uses_single_prf(cls, wavelength_prf, flag):
    """task_dsp_info defines flags 0-3 only; any other value must not scale
    the velocity (#480). The width ignores the flag, so it does not warn."""
    stub = _header_stub()
    stub.ingest_header["task_configuration"]["task_dsp_info"][
        "multi_prf_mode_flag"
    ] = flag
    data = np.array([2, 3], dtype="uint16")
    nyquist = iris._nyquist(*wavelength_prf)
    vel = {"func": iris.decode_vel, "dtype": "uint16", "fkw": {"scale": 1.0}}
    with pytest.warns(UserWarning, match=f"multi_prf_mode_flag={flag} is not defined"):
        decoded = cls.decode_data(stub, data, vel)
    np.testing.assert_allclose(decoded, data * nyquist)
    width = {**vel, "func": iris.decode_width}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        decoded = cls.decode_data(stub, data, width)
    np.testing.assert_allclose(decoded, data * nyquist)


@pytest.mark.parametrize("cls", [iris.IrisRawFile, iris.IrisIngestDataFile])
def test_kdp_needs_no_prf(cls):
    """``DB_KDP`` returns before the PRF lookup: it only needs the
    wavelength."""
    stub = _header_stub()
    del stub.ingest_header["task_configuration"]["task_dsp_info"]["prf"]
    del stub.product_hdr["product_end"]["prf"]
    words = np.zeros((1, 2), dtype="int16")  # one ray of raw words (KDP 0: no data)
    kdp = iris.SIGMET_DATA_TYPES[14]
    assert kdp["name"] == "DB_KDP"
    assert np.isnan(cls.decode_data(stub, words, kdp)).all()


#: Data types whose raw word 0 is "no data" (IRIS Programming Guide
#: M212927EN-B, 4.4). The corrected and V/E reflectivity types have no section
#: there and follow their base types (#467).
MANUAL_ZERO_IS_NO_DATA = frozenset(
    {
        # reflectivity, 4.4.31-32
        "DB_DBT", "DB_DBZ", "DB_DBT2", "DB_DBZ2", "DB_DBZC", "DB_DBZC2",
        "DB_DBTV8", "DB_DBTV16", "DB_DBZV8", "DB_DBZV16",
        "DB_DBTE8", "DB_DBTE16", "DB_DBZE8", "DB_DBZE16",
        # velocity and width, 4.4.42-45, 4.4.48-49
        "DB_VEL", "DB_VEL2", "DB_VELC", "DB_VELC2", "DB_WIDTH", "DB_WIDTH2",
        # ZDR, 4.4.53-54
        "DB_ZDR", "DB_ZDR2", "DB_ZDRC", "DB_ZDRC2",
        # phase, 4.4.24-27
        "DB_PHIDP", "DB_PHIDP2", "DB_PHIH", "DB_PHIV", "DB_PHIH2", "DB_PHIV2",
        # correlation and quality, 4.4.28-29, 4.4.33-36, 4.4.39-40, 4.4.51-52
        "DB_RHOHV", "DB_RHOHV2", "DB_RHOH", "DB_RHOV", "DB_RHOH2", "DB_RHOV2",
        "DB_SQI", "DB_SQI2", "DB_PMI8", "DB_PMI16", "DB_CCOR8", "DB_CCOR16",
        # KDP and LDR, 4.4.19-21
        "DB_KDP2", "DB_LDRH", "DB_LDRV", "DB_LDRH2", "DB_LDRV2",
        # derived, 4.4.11, 4.4.30, 4.4.41, 4.4.47, 4.4.50
        "DB_HEIGHT", "DB_VIL2", "DB_RAINRATE2", "DB_TIME2", "DB_SHEAR",
        # SNR family, below the -31.5 dB floor of 4.4.37 (#475)
        "DB_SNR8", "DB_SNR16", "DB_LOG8", "DB_LOG16", "DB_CSP8", "DB_CSP16",
        "DB_AH8", "DB_AH16", "DB_AV8", "DB_AV16", "DB_AZDR8", "DB_AZDR16",
    }
)  # fmt: skip

#: Raw 0 is a real value (4.4.2, 4.4.9, 4.4.10, 4.4.12, 4.4.13, 4.4.46): no
#: mask, raw 0 decodes to 0.
MANUAL_ZERO_IS_DATA = frozenset(
    {"DB_AXDIL2", "DB_DEFORM2", "DB_DIVERGE2", "DB_FLIQUID2", "DB_HDIR2", "DB_VVEL2"}
)

#: The guide gives raw 0 no meaning (DB_HVEL2 has no section): no mask,
#: nothing pinned.
MANUAL_ZERO_UNDEFINED = frozenset({"DB_HVEL2"})

#: ``decode_kdp`` NaNs raw 0 (and 255) itself
NAN_AT_ZERO = MANUAL_ZERO_IS_NO_DATA | {"DB_KDP"}

#: Sigmet type name -> its SIGMET_DATA_TYPES entry
_ENTRIES = {e["name"]: e for e in iris.SIGMET_DATA_TYPES.values()}


def _decode_raw(entry, words):
    """Decode raw words through a table entry, with the per-file arguments
    ``IrisRawFile.decode_data`` would add."""
    kwargs = dict(entry.get("fkw") or {})
    if entry["func"] in (iris.decode_vel, iris.decode_width):
        kwargs["nyquist"] = 10.0
    if entry["func"] is iris.decode_kdp:
        kwargs["wavelength"] = 5.33
    return entry["func"](np.asarray(words).astype(entry["dtype"]), **kwargs)


def _raw_words(raw, sweep, name, nbins):
    """One raw word per range bin of ``name`` from an ``IrisRawFile`` opened
    with ``rawdata=True``."""
    raw.get_moment(sweep, name)
    words = raw.data[sweep]["sweep_data"][name]
    one_byte = iris.get_dtype_size(_ENTRIES[name]["dtype"]) == 1
    words = words.view("(2,)uint8" if one_byte else "uint16")
    return words.reshape(words.shape[0], -1)[:, :nbins]


def test_hvel2_decodes_like_vvel2():
    """The guide has no DB_HVEL2 section: signed 0.01 m/s like DB_VVEL2
    (4.4.46) (#479); the sign is checked here, raw 0 by the generic test."""
    hvel2 = {k: v for k, v in _ENTRIES["DB_HVEL2"].items() if k != "name"}
    vvel2 = {k: v for k, v in _ENTRIES["DB_VVEL2"].items() if k != "name"}
    assert hvel2 == vvel2
    np.testing.assert_allclose(
        _decode_raw(_ENTRIES["DB_HVEL2"], [-100, 0, 100]), [-1.0, 0.0, 1.0]
    )


def test_no_data_masks_follow_the_manual():
    """The table masks raw 0 for exactly the no-data types above, and every
    type with a decoder is classified once."""
    masked = {n for n, e in _ENTRIES.items() if "mask" in (e.get("fkw") or {})}
    assert masked == MANUAL_ZERO_IS_NO_DATA
    assert all(_ENTRIES[n]["fkw"]["mask"] == 0 for n in masked)
    decoded = {n for n, e in _ENTRIES.items() if e["func"] is not None}
    groups = (MANUAL_ZERO_IS_NO_DATA, MANUAL_ZERO_IS_DATA, MANUAL_ZERO_UNDEFINED)
    assert decoded == set().union(*groups) | {"DB_KDP"}
    assert sum(map(len, groups)) == len(set().union(*groups))


def test_every_type_declares_a_dtype():
    """Without a dtype the reader takes int16 words: DB_USER and DB_OTHER
    (1 byte) were returned as packed words (#628)."""
    assert [n for n, e in _ENTRIES.items() if "dtype" not in e] == []


@pytest.mark.parametrize(
    "entry",
    [e for e in _ENTRIES.values() if e["func"] is not None],
    ids=lambda e: e["name"],
)
def test_raw_zero_decodes_as_the_manual_says(entry):
    with np.errstate(invalid="raise"):  # no sqrt of a negative "no data"
        out = _decode_raw(entry, [0, 2])
    if entry["name"] in MANUAL_ZERO_IS_NO_DATA:  # masked, NaN under the mask
        assert isinstance(out, np.ma.MaskedArray)
        assert out.mask.tolist() == [True, False]
        assert np.isnan(out.fill_value)
    decoded = np.asarray(out, dtype="float64")  # NaN shows without filled()
    assert np.isnan(decoded[0]) == (entry["name"] in NAN_AT_ZERO)
    if entry["name"] in MANUAL_ZERO_IS_DATA:
        assert decoded[0] == 0.0
    assert np.isfinite(decoded[1])  # a data word is never masked


@pytest.mark.parametrize("name", ["DB_PHIH", "DB_PHIV"])
def test_phih_phiv_decode_like_phidp(name):
    """4.4.24: same format as DB_PHIDP (#474)."""
    assert _ENTRIES[name]["fkw"] == _ENTRIES["DB_PHIDP"]["fkw"]
    np.testing.assert_allclose(
        _decode_raw(_ENTRIES[name], [1, 128, 254]),
        [0.0, 90.0, 179.2913],
        atol=1e-4,
    )


@pytest.mark.parametrize(
    "name", ["DB_SQI2", "DB_RHOHV2", "DB_RHOH2", "DB_RHOV2", "DB_PMI16", "DB_CCOR16"]
)
def test_sqi2_format_scale(name):
    """4.4.40: (N - 1) / 65533, 65534 = 1.00000 (#478)."""
    decoded = _decode_raw(_ENTRIES[name], [1, 128, 65533, 65534])
    np.testing.assert_allclose(decoded, [0.0, 0.00194, 0.99998, 1.0], atol=5e-6)
    assert decoded[-1] == 1.0  # exactly one, not just within atol


@pytest.mark.filterwarnings("error::RuntimeWarning")  # RHOHV no-data before sqrt
@pytest.mark.parametrize("file_fixture", ["iris0_file", "iris1_file"])
def test_no_data_bins_are_nan(file_fixture, request):
    """The decoded NaNs are exactly the no-data words (#465): in the table
    decoders and in ``IrisRawFile`` (masked arrays with NaN under the mask,
    #467), and as counts in the Dataset (rays reordered)."""
    path = request.getfixturevalue(file_fixture)
    raw = iris.IrisRawFile(path, loaddata=False, rawdata=True)
    decoded = iris.IrisRawFile(path, loaddata=False)
    sweep = 1  # IRIS numbers sweeps from 1: the file's first sweep is sweep_0
    names = [n for n in raw.data[sweep]["ingest_data_hdrs"] if n in NAN_AT_ZERO]
    with open_dataset(path, engine="iris", group="sweep_0") as ds:
        for name in names:
            # (iris_mapping holds for these files: no two types share a name)
            values = ds[iris.iris_mapping.get(name, name)].values
            words = _raw_words(raw, sweep, name, values.shape[1])
            no_data = np.isin(words, (0, 255) if name == "DB_KDP" else (0,))
            nan = np.isnan(np.asarray(_decode_raw(_ENTRIES[name], words)))
            np.testing.assert_array_equal(nan, no_data, err_msg=name)
            assert np.isnan(values).sum() == no_data.sum(), name
            decoded.get_moment(sweep, name)
            moment = decoded.data[sweep]["sweep_data"][name][:, : values.shape[1]]
            np.testing.assert_array_equal(np.isnan(np.asarray(moment)), no_data, name)
            if name in MANUAL_ZERO_IS_NO_DATA:  # (DB_KDP is a plain array)
                np.testing.assert_array_equal(moment.mask, no_data, err_msg=name)
                np.testing.assert_array_equal(
                    np.isnan(moment.filled()), no_data, err_msg=name
                )
    assert len(names) >= 6


def test_ingest_data_no_data_reads_as_nan():
    """The ingest-data decode path gives the same NaN-under-mask arrays."""
    stub = SimpleNamespace(_rawdata=False)
    decoded = iris.IrisIngestDataFile.decode_data(
        stub, np.array([[0, 2, 128]], dtype="uint8"), _ENTRIES["DB_DBZ"]
    )
    assert isinstance(decoded, np.ma.MaskedArray)
    np.testing.assert_array_equal(np.asarray(decoded), [[np.nan, -31.0, 32.0]])
    np.testing.assert_array_equal(decoded.mask, [[True, False, False]])


def test_shear_is_unsigned():
    """4.4.50: subtract 128 and multiply by 0.2; 1 = -25.4, 254 = +25.2
    (#476)."""
    np.testing.assert_allclose(
        _decode_raw(_ENTRIES["DB_SHEAR"], [1, 128, 200, 254]), [-25.4, 0.0, 14.4, 25.2]
    )


@pytest.mark.parametrize(
    "name, raw, expected",
    [
        # M212927EN-B, 4.4.9: signed 16 bit scaled to 10**-7
        ("DB_DEFORM2", [0, 1, 32766], [0.0, 0.001e-4, 32.766e-4]),
        # M212927EN-B, 4.4.10: as 4.4.9, negative is convergence
        ("DB_DIVERGE2", [-32768, 0, 1, 32766], [-32.768e-4, 0.0, 0.001e-4, 32.766e-4]),
    ],
)
def test_deform2_diverge2_scale(name, raw, expected):
    """Raw 1 is 1e-7, not 1e6 (#633)."""
    np.testing.assert_allclose(_decode_raw(_ENTRIES[name], raw), expected, rtol=1e-6)


def test_decoders_keep_a_caller_mask_and_take_scalars():
    """A mask the caller passes in is merged with the no-data words, and a
    single raw word decodes too."""
    dbz = _ENTRIES["DB_DBZ"]
    words = np.ma.MaskedArray([0, 2, 128], mask=[False, True, False], dtype="uint8")
    out = dbz["func"](words, **dbz["fkw"])
    assert out.mask.tolist() == [True, True, False]
    assert np.isnan(np.asarray(out)[:2]).all() and np.asarray(out)[2] == 32.0
    assert np.isnan(np.asarray(dbz["func"](np.uint8(0), **dbz["fkw"])))
    assert dbz["func"](np.uint8(128), **dbz["fkw"]) == 32.0


def _decode_entry(name, words):
    """``_decode_raw`` by type name, as plain floats (NaN at masked bins)."""
    return np.asarray(_decode_raw(_ENTRIES[name], words), dtype="float64")


@pytest.mark.parametrize("family", ["SNR", "LOG", "CSP", "AH", "AV", "AZDR"])
def test_snr_family_scaling(family):
    """1-byte: -31.5 ... +95.5 dB in 0.5 dB steps (4.4.37); 2-byte:
    (N - 32768) / 100 like the other 2-byte dB types (#475)."""
    np.testing.assert_allclose(
        _decode_entry(f"DB_{family}8", [1, 64, 255]), [-31.5, 0.0, 95.5]
    )
    np.testing.assert_allclose(
        _decode_entry(f"DB_{family}16", [27133, 32768, 39853]), [-56.35, 0.0, 70.85]
    )


def test_snr16_on_the_test_file(iris1_file):
    """SUR's SNRH was -31.5 ... 19895 dB with the 1-byte scaling; it now
    gives -56 ... +71 dB, and raw 0 is masked where DBZH has no data
    (#475)."""
    with open_dataset(iris1_file, engine="iris", group="sweep_0") as ds:
        snr, dbz = ds.SNRH.values, ds.DBZH.values
        assert ds.SNRH.attrs["units"] == "dB"
    assert -60 < np.nanmin(snr) < np.nanmax(snr) < 75
    assert np.isnan(snr).any()
    assert not (np.isnan(snr) & ~np.isnan(dbz)).any()


def test_snr8_matches_reflectivity_on_arouca(iris_arouca_file):
    """IRIS computes DBZ = C + SNR + 20 log10(r) + gas * r, so the 1-byte
    SNR scale (N - 64) / 2 must close that equation to within the rounding
    of two 0.5 dB values for almost all bins (#475)."""
    with iris.IrisRawFile(iris_arouca_file, loaddata=False) as raw:
        task = raw.ingest_header["task_configuration"]
    cal = task["task_calib_info"]["calibration_reflectivity"] / 16
    gas = task["task_dsp_info"]["gas_attenuation"] / 1e5  # dB/km
    with open_dataset(iris_arouca_file, engine="iris", group="sweep_0") as ds:
        snr, dbz = ds.SNRH.values, ds.DBZH.values
        r = ds.range.values / 1000.0
    ok = ~np.isnan(snr) & ~np.isnan(dbz)
    resid = (dbz - snr - 20 * np.log10(r) - gas * r - cal)[ok]
    # 7882 bins, median -0.01, 97 % within 0.5 dB; main's (N - 63) / 2
    # gives median -0.51 and 46 %
    assert resid.size > 5000
    assert np.abs(np.median(resid)) < 0.05
    assert np.mean(np.abs(resid) <= 0.5) > 0.95


@pytest.mark.parametrize("engine", ["iris", None], ids=["engine", "discovered"])
def test_open_datatree_does_not_leave_the_file_open(iris0_file, engine):
    # the sweeps are listed (and the engine guessed) by reading the header,
    # which must not leave a file object behind (#548)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always", ResourceWarning)
        xd.open_datatree(iris0_file, engine=engine).close()
        gc.collect()
    assert not [w for w in record if w.category is ResourceWarning]


@pytest.mark.parametrize("name", ["DB_HCLASS2", "DB_TEMPERATURE16", "DB_USER2"])
def test_undecoded_16bit_types_are_unsigned(name):
    # these words came back as int16, negative from 0x8000 on (#599)
    prod = next(v for v in iris.SIGMET_DATA_TYPES.values() if v["name"] == name)
    words = np.array([[0, 1, 0x7FFF, 0x8000, 0xFFFF]], dtype="uint16")
    # only the raw data switch of the file is used for these types
    raw_file = SimpleNamespace(_rawdata=False)
    data = iris.IrisRawFile.decode_data(raw_file, words.view("int16"), prod)
    assert data.dtype == np.uint16
    np.testing.assert_array_equal(data, words)


def test_open_iris_datatree_filelike_not_copied(iris0_file, closing):
    # xarray deep-copies the lazy variables with all they refer to (#720)
    class CountingBytesIO(io.BytesIO):
        copies = 0

        def __deepcopy__(self, memo):
            CountingBytesIO.copies += 1
            return self

    kwargs = {"engine": "iris", "sweep": [0, 1]}
    with open(iris0_file, "rb") as f:
        filelike = CountingBytesIO(f.read())
    dtree = closing(xd.open_datatree(filelike, **kwargs))
    assert CountingBytesIO.copies == 0
    assert "source" not in dtree["sweep_1"]["DBZH"].encoding

    expected = closing(xd.open_datatree(iris0_file, **kwargs))
    assert expected["sweep_1"]["DBZH"].encoding["source"] == iris0_file

    # an open file raised before; the data can be loaded after it is closed
    with open(iris0_file, "rb") as f:
        dtree = closing(xd.open_datatree(f, **kwargs))
    assert_identical(dtree["sweep_1"].to_dataset(), expected["sweep_1"].to_dataset())
