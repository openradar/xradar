#!/usr/bin/env python
# Copyright (c) 2026, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""Backends accept path-like and rewound file-like inputs."""

import gzip
import io
from pathlib import Path

import numpy as np
import py
import pytest
import xarray as xr

import xradar as xd


def test_uf_datatree_from_file_like(uf_file_1):
    # sweep discovery reads the object first; the reader rewinds it
    data = Path(uf_file_1).read_bytes()
    with (
        xd.open_datatree(uf_file_1, engine="uf", sweep=[0, 1]) as expected,
        xd.open_datatree(io.BytesIO(data), engine="uf", sweep=[0, 1]) as actual,
    ):
        xr.testing.assert_equal(actual, expected)


@pytest.mark.parametrize(
    "engine,file_fixture",
    [
        ("datamet", "datamet_file"),
        ("furuno", "furuno_scn_file"),
        ("iris", "iris0_file"),
        ("metek", "metek_ave_gz_file"),
    ],
)
def test_open_dataset_accepts_pathlike(engine, file_fixture, request):
    filename = request.getfixturevalue(file_fixture)
    kwargs = dict(engine=engine, group="sweep_0")
    with (
        xr.open_dataset(str(filename), **kwargs) as expected,
        xr.open_dataset(Path(filename), **kwargs) as actual,
    ):
        xr.testing.assert_equal(actual, expected)


def test_iris_datatree_accepts_pathlike(iris0_file):
    with (
        xd.open_datatree(str(iris0_file), engine="iris", sweep=[0]) as expected,
        xd.open_datatree(Path(iris0_file), engine="iris", sweep=[0]) as actual,
    ):
        xr.testing.assert_equal(actual, expected)


def test_cfradial1_fix_second_angle(cfradial1_file):
    kwargs = dict(engine="cfradial1", group="sweep_0", ray_dim="auto")
    with (
        xr.open_dataset(cfradial1_file, **kwargs) as raw,
        xr.open_dataset(cfradial1_file, fix_second_angle=True, **kwargs) as fixed,
    ):
        # the secondary angle (elevation on a PPI) collapses onto its median
        assert np.unique(fixed.elevation.values).size == 1
        median = float(raw.elevation.median())
        assert fixed.elevation.values[0] == pytest.approx(median)
        expected = raw.DBZ.assign_coords(elevation=fixed.elevation)
        xr.testing.assert_equal(fixed.DBZ, expected)


def test_cfradial1_fix_second_angle_root_group(cfradial1_file):
    # the root group holds no sweep, the fix must not apply there
    with (
        xr.open_dataset(cfradial1_file, engine="cfradial1") as expected,
        xr.open_dataset(
            cfradial1_file, engine="cfradial1", fix_second_angle=True
        ) as actual,
    ):
        xr.testing.assert_equal(actual, expected)


def test_cfradial1_fix_second_angle_datatree(cfradial1_file):
    # open_datatree applies the fix like open_dataset does
    kwargs = dict(engine="cfradial1", sweep=0, ray_dim="auto")
    with (
        xd.open_datatree(cfradial1_file, **kwargs) as raw,
        xd.open_datatree(cfradial1_file, fix_second_angle=True, **kwargs) as fixed,
    ):
        assert np.unique(fixed["sweep_0"].elevation.values).size == 1
        assert np.unique(raw["sweep_0"].elevation.values).size > 1


class _CountingBytesIO(io.BytesIO):
    copies = 0

    def __deepcopy__(self, memo):
        self.copies += 1
        return self


class _Unseekable(io.BytesIO):
    def seek(self, *args):
        raise io.UnsupportedOperation("seek")


#: readers which read a file-like object into bytes (#720)
_READ_ONCE = pytest.mark.parametrize(
    "engine,file_fixture,moment",
    [
        ("furuno", "furuno_scnx_file", "DBZH"),
        ("iris", "iris0_file", "DBZH"),
        ("uf", "uf_file_2", "DBTH"),
    ],
)


def _plain_file(filename, tmp_path):
    """``filename`` as an uncompressed file."""
    if not filename.endswith(".gz"):
        return Path(filename)
    path = tmp_path / Path(filename).stem
    with gzip.open(filename) as f:
        path.write_bytes(f.read())
    return path


@_READ_ONCE
def test_filelike_not_copied(engine, file_fixture, moment, request, tmp_path, closing):
    # xarray deep-copies the lazy variables with all they refer to (#720)
    path = _plain_file(request.getfixturevalue(file_fixture), tmp_path)

    filelike = _CountingBytesIO(path.read_bytes())
    dtree = closing(xd.open_datatree(filelike, engine=engine, sweep=[0]))
    assert filelike.copies == 0
    assert "source" not in dtree["sweep_0"][moment].encoding

    filelike = _CountingBytesIO(path.read_bytes())
    ds = closing(xr.open_dataset(filelike, engine=engine, group="sweep_0"))
    assert filelike.copies == 0
    assert "source" not in ds[moment].encoding

    ds = closing(xr.open_dataset(str(path), engine=engine, group="sweep_0"))
    assert ds[moment].encoding["source"] == str(path)


@pytest.mark.parametrize(
    "kind", ["bytearray", "unseekable", "open", "already_read", "py_path"]
)
@_READ_ONCE
def test_datatree_input_kinds(
    engine, file_fixture, moment, kind, request, tmp_path, closing
):
    path = _plain_file(request.getfixturevalue(file_fixture), tmp_path)
    if kind == "bytearray":
        source = bytearray(path.read_bytes())
    elif kind == "unseekable":
        source = _Unseekable(path.read_bytes())
    elif kind == "open":
        source = closing(path.open("rb"))
    elif kind == "already_read":
        source = io.BytesIO(path.read_bytes())
        source.read()
    else:
        # a path with a read() method in text mode
        source = py.path.local(str(path))

    # all sweeps: the names are read first, then the sweeps
    actual = closing(xd.open_datatree(source, engine=engine))
    if kind == "open":
        # the data can be loaded after the file is closed
        source.close()
    expected = closing(xd.open_datatree(path, engine=engine))
    xr.testing.assert_identical(
        actual["sweep_0"].to_dataset(), expected["sweep_0"].to_dataset()
    )
    if kind == "py_path":
        assert actual["sweep_0"][moment].encoding["source"] == str(path)
