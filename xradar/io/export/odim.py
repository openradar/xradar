#!/usr/bin/env python
# Copyright (c) 2022-2024, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""

ODIM_H5 output
==============

This sub-module contains the writer for export of ODIM_H5-based radar
data.

Code ported from wradlib.

Example::

    import xradar as xd
    dtree = xd.io.to_odim(dtree, filename)

.. autosummary::
   :nosignatures:
   :toctree: generated/

   {}

"""

__all__ = [
    "to_odim",
]

__doc__ = __doc__.format("\n   ".join(__all__))

import datetime as dt
import sys

import h5py
import numpy as np
import xarray as xr

from ..backends.common import _maybe_decode
from ..backends.odim import _ODIM_SOURCE_TO_GLOBAL_ATTRS, ODIM_TO_FM301_NAMES

FM301_TO_ODIM_NAMES = {v: k for k, v in ODIM_TO_FM301_NAMES.items()}

_RHI_MODES = {"rhi", "manual_rhi", "elevation_surveillance"}


def _write_odim(source, destination):
    """Writes ODIM_H5 Attributes.

    Parameters
    ----------
    source : dict
        Attributes to write
    destination : handle
        h5py-group handle
    """
    for key, value in source.items():
        if key in destination.attrs:
            continue
        if isinstance(value, str):
            tid = h5py.h5t.C_S1.copy()
            tid.set_size(len(value) + 1)
            H5T_C_S1_NEW = h5py.Datatype(tid)
            destination.attrs.create(key, value, dtype=H5T_C_S1_NEW)
        else:
            destination.attrs[key] = value


def _decode_packed(da):
    """Decode a variable of a tree opened with ``mask_and_scale=False``."""
    # undecoded: the scaling is still in the attributes
    cf_keys = {"scale_factor", "add_offset", "_FillValue"}
    if cf_keys & da.attrs.keys() and not cf_keys & da.encoding.keys():
        # a coordinate needs another name in the dataset
        da = xr.decode_cf(da.to_dataset(name="packed"))["packed"].rename(da.name)
    return da


def _write_odim_dataspace(source, destination, compression, compression_opts):
    """Write ODIM_H5 Dataspaces.

    Parameters
    ----------
    source : dict
        Moments to write
    destination : handle
        h5py-group handle
    compression : str
        Compression filter name
    compression_opts : compression strategy
        options as needed by above filter
    """
    # todo: check bottom-up/top-down rhi
    dim0 = "elevation" if "elevation" in source.dims else "azimuth"

    # only assume as radar moments when dimensions fit
    keys = [key for key, val in source.items() if {dim0, "range"} == set(val.dims)]

    data_list = [f"data{i + 1}" for i in range(len(keys))]
    data_idx = np.argsort(data_list)
    for idx in data_idx:
        value = _decode_packed(source[keys[idx]])
        h5_data = destination.create_group(data_list[idx])
        enc = value.encoding
        dtype = np.dtype(enc.get("dtype", value.dtype))

        # p. 21 ff
        h5_what = h5_data.create_group("what")
        # get maximum value for dtype for nodata if not available
        max_value = np.ma.minimum_fill_value(dtype)
        if float(max_value) > max_value:  # int64 maxima round up as doubles
            max_value = np.nextafter(float(max_value), 0)

        # set some defaults, if not available
        scale_factor = float(enc.get("scale_factor", 1.0))
        add_offset = float(enc.get("add_offset", 0.0))
        _fillvalue = float(enc.get("_FillValue", max_value))
        # without an undetect code use nodata, no measured gate has it if _FillValue is set
        undetect = float(enc.get("_Undetect", _fillvalue))
        what = {
            "quantity": FM301_TO_ODIM_NAMES.get(value.name, value.name),
            "gain": scale_factor,
            "offset": add_offset,
            "nodata": _fillvalue,
            "undetect": undetect,
        }
        _write_odim(what, h5_what)

        # moments handling
        val = value.sortby(dim0).values
        if val.dtype.kind == "f":  # integer arrays have no NaN to fill
            val[np.isnan(val)] = _fillvalue * scale_factor + add_offset
        val = (val - add_offset) / scale_factor
        if np.issubdtype(dtype, np.integer):
            val = np.rint(val).astype(dtype)
        ds = h5_data.create_dataset(
            "data",
            data=val,
            compression=compression,
            compression_opts=compression_opts,
            fillvalue=_fillvalue,
            dtype=dtype,
        )
        if dtype == "uint8":
            image = "IMAGE"
            version = "1.2"
            tid1 = h5py.h5t.C_S1.copy()
            tid1.set_size(len(image) + 1)
            H5T_C_S1_IMG = h5py.Datatype(tid1)
            tid2 = h5py.h5t.C_S1.copy()
            tid2.set_size(len(version) + 1)
            H5T_C_S1_VER = h5py.Datatype(tid2)
            ds.attrs.create("CLASS", image, dtype=H5T_C_S1_IMG)
            ds.attrs.create("IMAGE_VERSION", version, dtype=H5T_C_S1_VER)


def _get_odim_source(attrs):
    """Build the ODIM ``what/source`` string from global attributes.

    Reverse of the mapping used by the ODIM reader
    (:data:`xradar.io.backends.odim._ODIM_SOURCE_TO_GLOBAL_ATTRS`).
    """
    pairs = [
        f"{key}:{attrs[name]}"
        for key, name in _ODIM_SOURCE_TO_GLOBAL_ATTRS.items()
        if attrs.get(name) not in (None, "")
    ]
    return ",".join(pairs) or None


def to_odim(
    dtree,
    filename,
    source=None,
    optional_how=False,
    compression="gzip",
    compression_opts=6,
):
    """Save DataTree to ODIM_H5/V2_2 compliant file.

    Parameters
    ----------
    dtree : xarray.DataTree
    filename : str
        output filename

    Keyword Arguments
    -----------------
    source : str, optional
        Radar identifiers for ``what/source`` (see ODIM documentation), at least
        one of NOD, RAD or WMO. Defaults to the identifiers stored in the global
        attributes by the ODIM reader (``wmo__id``, ``node``, ``site_name``,
        ``wmo__originating_centre``, ``wmo__wsi``).
    optional_how : boolean
        True to include optional how attributes, defaults to False. They are
        always written for an RHI, its ray angles are stored nowhere else.
    compression : str
        Compression filter name, defaults to "gzip".
    compression_opts : compression strategy
        options as needed by above filter, defaults to 6

    Notes
    -----
    ``what/undetect`` is ``_Undetect`` from the encoding (set by the ODIM and GAMIC
    readers), otherwise it is equal to ``what/nodata``.

    A variable with ``scale_factor``, ``add_offset`` or ``_FillValue`` in its
    attributes (and none of them in its encoding) is taken as packed, as xarray
    does on writing. After decoding by hand, remove these attributes or decode
    with :func:`xarray.decode_cf` instead.

    ODIM_H5 has one ``where/lon``, ``lat`` and ``height`` per file. Site positions
    per ray are written as one value if all rays agree, a ``ValueError`` is raised
    if they differ. For a radar that did not move (e.g. GPS jitter) set one position
    first::

        ds = dtree.to_dataset()
        names = ["longitude", "latitude", "altitude"]
        site = {name: ds[name].load().median() for name in names}
        dtree.dataset = ds.assign_coords(site)

    The check and this median use all rays of the file, also if only some sweeps
    were opened.
    """
    root = dtree["/"]

    if source is None:
        source = _get_odim_source(root.attrs)
    has_identifier = False
    if source is not None:
        has_identifier = any(key in source for key in ["NOD", "WMO", "RAD"])
    if not has_identifier:
        raise ValueError(
            "Please provide the source parameter with at least one "
            "of the mandatory radar identifiers (NOD, RAD, WMO), "
            f"got {source!r}."
        )

    grps = list(dtree.match("sweep_*"))

    # check all sweeps before the file is created
    has_moments = False
    for grp in grps:
        ds = dtree[grp].to_dataset(inherit="all_coords")
        if not np.issubdtype(ds.time.dtype, np.datetime64):
            raise TypeError(
                f"{grp}: to_odim needs decoded times (datetime64), got "
                f"{ds.time.dtype}. Open the file with decode_times=True."
            )
        if np.isnat(ds.time.values).all():
            raise ValueError(
                f"{grp}: to_odim needs ray times, but all are NaT. "
                "Set the time coordinate or drop the sweep."
            )
        dim0 = "elevation" if "elevation" in ds.dims else "azimuth"
        mode = _maybe_decode(np.asarray(ds.get("sweep_mode", "")).item())
        if mode in _RHI_MODES and "azimuth" in ds.dims:
            raise ValueError(
                f"{grp}: to_odim needs the rays of an RHI (sweep_mode {mode!r}) on "
                "elevation, but they are on azimuth. Swap the dimension first: "
                'ds.swap_dims(azimuth="elevation").'
            )
        has_moments |= any({dim0, "range"} == set(var.dims) for var in ds.values())
    if not has_moments:
        raise ValueError(
            "to_odim writes variables on (azimuth, range) or (elevation, range), "
            "but no sweep has one; open a CfRadial2 file with ray_dim='auto'."
        )

    # where group, lon, lat, height, mandatory, one value each
    where = {}
    for key, name in [
        ("lon", "longitude"),
        ("lat", "latitude"),
        ("height", "altitude"),
    ]:
        where[key] = root[name].min().values
        if where[key] < root[name].max():
            raise ValueError(
                f"to_odim needs one site position, but {name} differs between the "
                "rays and ODIM_H5 cannot store a moving radar. If the radar did not "
                "move, set one position first, see the notes in the to_odim docstring."
            )

    h5 = h5py.File(filename, "w")

    # root group, only Conventions for ODIM_H5
    _write_odim({"Conventions": "ODIM_H5/V2_2"}, h5)

    # how group
    how = {}
    how.update({"_modification_program": "xradar"})

    h5_how = h5.create_group("how")
    _write_odim(how, h5_how)

    # what group, object, version, date, time, source, mandatory
    # p. 10 f
    what = {}
    if all("elevation" in dtree[grp].dims for grp in grps):
        what["object"] = "ELEV"  # only for files with nothing but RHI sweeps
    elif len(grps) > 1:
        what["object"] = "PVOL"
    else:
        what["object"] = "SCAN"
    # todo: parameterize version
    what["version"] = "H5rad 2.2"
    start = str(root["time_coverage_start"].values)
    what["date"] = start[:10].replace("-", "")
    what["time"] = start[11:19].replace(":", "")

    what["source"] = source

    h5_what = h5.create_group("what")
    _write_odim(what, h5_what)

    h5_where = h5.create_group("where")
    _write_odim(where, h5_where)

    # datasets
    ds_list = [f"dataset{i + 1}" for i in range(len(grps))]
    for idx in range(len(ds_list)):
        ds = dtree[grps[idx]].to_dataset(inherit="all_coords")
        dim0 = "elevation" if "elevation" in ds.dims else "azimuth"
        # astype("O") below only gives int for nanoseconds (#658)
        ds = ds.assign_coords(time=ds.time.astype("datetime64[ns]"))

        # datasetN group
        h5_dataset = h5.create_group(ds_list[idx])

        # what group p. 21 ff.
        h5_ds_what = h5_dataset.create_group("what")
        ds_what = {}
        # skip NaT values
        valid_times = ~np.isnat(ds.time.values)
        t = sorted(ds.time.values[valid_times])
        if sys.version_info.major == 3 and sys.version_info.minor <= 10:
            start = dt.datetime.utcfromtimestamp(np.rint(t[0].astype("O") / 1e9))
            end = dt.datetime.utcfromtimestamp(np.rint(t[-1].astype("O") / 1e9))
        else:
            start = dt.datetime.fromtimestamp(np.rint(t[0].astype("O") / 1e9), dt.UTC)
            end = dt.datetime.fromtimestamp(np.rint(t[-1].astype("O") / 1e9), dt.UTC)
        ds_what["product"] = "RHI" if dim0 == "elevation" else "SCAN"
        ds_what["startdate"] = start.strftime("%Y%m%d")
        ds_what["starttime"] = start.strftime("%H%M%S")
        ds_what["enddate"] = end.strftime("%Y%m%d")
        ds_what["endtime"] = end.strftime("%H%M%S")
        _write_odim(ds_what, h5_ds_what)

        # where group, p. 11 ff. mandatory
        h5_ds_where = h5_dataset.create_group("where")
        rscale = ds.range.values[1] / 1.0 - ds.range.values[0]
        rstart = (ds.range.values[0] - rscale / 2.0) / 1000.0
        # first ray in scan order: several rays can share the first time, take the
        # one after the largest gap between them, seen in scan direction (#710);
        # the direction is that of most time steps along the angle
        time = ds.sortby(dim0).time.values
        clockwise = np.sum(time[1:] > time[:-1]) >= np.sum(time[1:] < time[:-1])
        first = np.flatnonzero(time == t[0])
        gap = np.argmax(np.diff(first, prepend=first[-1] - len(time)))
        a1gate = first[gap] if clockwise else first[gap - 1]
        fixed_angle = "az_angle" if dim0 == "elevation" else "elangle"
        ds_where = {
            fixed_angle: ds["sweep_fixed_angle"].values,
            "nbins": ds.range.shape[0],
            "rstart": rstart,
            "rscale": rscale,
            "nrays": ds.azimuth.shape[0],
            "a1gate": a1gate,
        }
        _write_odim(ds_where, h5_ds_where)

        # how group, p. 14 ff.
        h5_ds_how = h5_dataset.create_group("how")
        # seconds since 1970, NaN for rays without time (#671)
        tout = ds.sortby(dim0).time.values - np.datetime64(0, "ns")
        tout = tout / np.timedelta64(1, "s")
        valid = ~np.isnan(tout)
        tout_sorted = np.sort(tout[valid])

        # handle non-uniform times (eg. only second-resolution); not with NaT rays,
        # the spreading needs the first ray and a complete scan
        if valid.all() and np.count_nonzero(np.diff(tout_sorted)) < (
            len(tout_sorted) - 1
        ):
            position = (np.arange(len(tout)) - a1gate) * (1 if clockwise else -1)
            tout = np.linspace(tout_sorted[0], tout_sorted[-1], len(tout))
            tout = tout[position % len(tout)]
            tout_sorted = np.sort(tout)

        halft = np.diff(tout_sorted) / 2.0
        difft = np.zeros(len(tout))
        # the half steps are in time order, the rays in angle order (#705)
        order = np.argsort(tout, kind="stable")[: len(tout_sorted)]  # NaN is last
        difft[order] = np.insert(halft, 0, halft[0] if halft.size else 0.0)
        azout = _decode_packed(ds.sortby(dim0).azimuth)
        diffa = np.diff(azout) / 2.0
        diffa = np.insert(diffa, 0, diffa[0])
        if dim0 == "elevation":
            diffa = 0.0  # the azimuth is fixed: no ray width from its jitter
        elout = _decode_packed(ds.sortby(dim0).elevation)
        diffe = np.diff(elout) / 2.0
        diffe = np.insert(diffe, 0, diffe[0])

        # ODIM_H5 datasetN numbers are 1-based
        sweep_number = ds.sweep_number + 1

        ds_how = {}
        # the ray angles of an RHI are only in the how group, so always write it
        if optional_how or dim0 == "elevation":
            optional = {
                "scan_index": sweep_number,
                "scan_count": len(grps),
                "startazT": tout - difft,
                "stopazT": tout + difft,
                "startazA": azout - diffa,
                "stopazA": azout + diffa,
                "startelA": elout - diffe,
                "stopelA": elout + diffe,
            }
            ds_how.update(optional)
        if dim0 == "elevation":
            # names of the ray times of an RHI, readers often only know the above
            ds_how.update(startelT=tout - difft, stopelT=tout + difft)
        _write_odim(ds_how, h5_ds_how)

        # write moments
        _write_odim_dataspace(ds, h5_dataset, compression, compression_opts)

    h5.close()
