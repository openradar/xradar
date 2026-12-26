#!/usr/bin/env python
# Copyright (c) 2026, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""Tests for the ``group`` keyword of ``xarray.open_dataset`` (#623)."""

import pytest
import xarray as xr

pytestmark = pytest.mark.file

ENGINES = [
    ("iris", "iris0_file"),
    ("nexradlevel2", "nexradlevel2_file"),
    ("rainbow", "rainbow_file"),
    ("datamet", "datamet_file"),
    ("uf", "uf_file_1"),
    ("gamic", "gamic_file"),
    ("odim", "odim_file"),
]


@pytest.mark.parametrize("engine, fixture", ENGINES)
def test_open_dataset_default_group_is_first_sweep(engine, fixture, request, closing):
    # no group raised a TypeError in several backends
    filename = request.getfixturevalue(fixture)
    default = closing(xr.open_dataset(filename, engine=engine))
    first = closing(xr.open_dataset(filename, engine=engine, group="sweep_0"))
    xr.testing.assert_identical(default, first)
    assert default.sweep_number == 0


@pytest.mark.parametrize("engine, fixture", ENGINES)
@pytest.mark.parametrize("group", ["scan0", "sweep", "sweep_x", 0])
def test_open_dataset_invalid_group_names_the_argument(engine, fixture, group, request):
    filename = request.getfixturevalue(fixture)
    with pytest.raises(ValueError, match="like 'sweep_0'"):
        xr.open_dataset(filename, engine=engine, group=group)


@pytest.mark.parametrize(
    "engine, fixture",
    [e for e in ENGINES if e[0] != "nexradlevel2"],
)
def test_open_dataset_group_none_is_informative(engine, fixture, request):
    filename = request.getfixturevalue(fixture)
    with pytest.raises(ValueError, match="got None"):
        xr.open_dataset(filename, engine=engine, group=None)
