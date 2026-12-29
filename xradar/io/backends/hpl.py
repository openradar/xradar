#!/usr/bin/env python
# Copyright (c) 2024, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""

StreamLine HPL
==============

This sub-module contains the StreamLine HPL xarray backend for reading StreamLine-based lidar
data into Xarray structures.

Import of StreamLine .hpl (txt) files and save locally in directory. Therefore
the data is converted into matrices with dimension "number of range gates" x "time stamp/rays".
In newer versions of the StreamLine software, the spectral width can be
stored as additional parameter in the .hpl files.

.. autosummary::
   :nosignatures:
   :toctree: generated/

   {}

"""

__all__ = [
    "HPLBackendEntrypoint",
    "open_hpl_datatree",
]

__doc__ = __doc__.format("\n   ".join(__all__))

import io
from collections import OrderedDict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import xarray as xr
from xarray.backends.common import (
    AbstractDataStore,
    BackendArray,
    BackendEntrypoint,
    datatree_from_dict_with_io_cleanup,
)
from xarray.backends.file_manager import CachingFileManager
from xarray.backends.store import StoreBackendEntrypoint
from xarray.core import indexing
from xarray.core.utils import FrozenDict

from ...model import (
    get_altitude_attrs,
    get_azimuth_attrs,
    get_elevation_attrs,
    get_latitude_attrs,
    get_longitude_attrs,
)
from .common import (
    HDF5_PARAMS_DOC,
    REINDEX_COORD_DOC,
    SITE_COORDS_PARAM_DOC,
    _apply_reindex_coord,
    _apply_site_as_coords,
    _build_groups_dict,
    _compose_docstring,
    _deprecate_first_dim,
    _deprecation_warning,
    _fspath,
    _get_reindex_coord,
    _input_kind,
    _ManagedStoreMixin,
    _open_legacy_datatree,
    _open_sweeps,
    _read_head,
    _resolve_sweeps,
    _validate_ray_dim,
)

variable_attr_dict = {}
variable_attr_dict["intensity"] = {
    "long_name": "Backscatter intensity",
    "standard_name": "intensity",
    "units": "SNR+1",
    "dims": ("time", "range"),
}

variable_attr_dict["backscatter"] = {
    "long_name": "Attenuated backscatter",
    "standard_name": "backscatter",
    "units": "m-1 sr-1",
    "dims": ("time", "range"),
}

variable_attr_dict["mean_doppler_velocity"] = {
    "long_name": "Mean Doppler velocity",
    "standard_name": "doppler_velocity",
    "units": "m s-1",
    "dims": ("time", "range"),
}

variable_attr_dict["spectral_width"] = {
    "long_name": "Spectral width",
    "standard_name": "spectral_width",
    "units": "m s-1",
    "dims": ("time", "range"),
}

variable_attr_dict["azimuth"] = {
    "long_name": "Azimuth angle",
    "standard_name": "azimuth",
    "units": "degrees",
    "dims": ("time",),
}
variable_attr_dict["elevation"] = {
    "long_name": "Elevation angle",
    "standard_name": "elevation",
    "units": "degrees",
    "dims": ("time",),
}
variable_attr_dict["antenna_transition"] = {
    "long_name": "Antenna transition flag",
    "standard_name": "antenna_transition",
    "units": "1 = transition 0 = sweep",
    "dims": ("time",),
}
variable_attr_dict["pitch"] = {
    "long_name": "Lidar Pitch angle",
    "standard_name": "pitch",
    "units": "degrees",
    "dims": ("time",),
}

variable_attr_dict["roll"] = {
    "long_name": "Lidar Roll angle",
    "standard_name": "roll",
    "units": "degrees",
    "dims": ("time",),
}

variable_attr_dict["range"] = {
    "long_name": "Range from lidar",
    "standard_name": "range",
    "units": "m",
    "dims": ("range",),
}


variable_attr_dict["sweep_mode"] = {"dims": ()}
variable_attr_dict["sweep_fixed_angle"] = {"dims": ()}
variable_attr_dict["sweep_group_name"] = {"dims": ()}
variable_attr_dict["sweep_number"] = {"dims": ()}
variable_attr_dict["follow_mode"] = {"dims": ()}
variable_attr_dict["prt_mode"] = {"dims": ()}
variable_attr_dict["time"] = dict(standard_name="time")
variable_attr_dict["time"]["dims"] = ("time",)
variable_attr_dict["azimuth"] = get_azimuth_attrs()
variable_attr_dict["azimuth"]["dims"] = ("time",)
variable_attr_dict["elevation"] = get_elevation_attrs()
variable_attr_dict["elevation"]["dims"] = ("time",)
variable_attr_dict["latitude"] = get_latitude_attrs()
variable_attr_dict["latitude"]["dims"] = ()
variable_attr_dict["longitude"] = get_longitude_attrs()
variable_attr_dict["longitude"]["dims"] = ()
variable_attr_dict["altitude"] = get_altitude_attrs()
variable_attr_dict["altitude"]["dims"] = ()

HALO_DEFAULT_MOMENTS = [
    "intensity",
    "mean_doppler_velocity",
    "spectral_width",
    "backscatter",
]
HALO_CONSTANT_PARAMETERS = [
    k for k in variable_attr_dict if k not in HALO_DEFAULT_MOMENTS
]


def _convert_to_hours_minutes_seconds(decimal_hour, initial_time):
    delta = timedelta(hours=decimal_hour)
    return datetime(initial_time.year, initial_time.month, initial_time.day) + delta


def _hpl2dict(file_buf):
    # import hpl files into intercal storage
    # todo: all rays are read and parsed into memory here; make the data
    # reading lazy (index the ray lines, parse on access) if performance
    # becomes an issue for large files
    # binary file-like objects return bytes
    lines = [
        line.decode() if isinstance(line, bytes) else line
        for line in file_buf.readlines()
    ]

    # write lines into Dictionary
    data_temp = dict()

    # the header ends with a "****" line, 17 lines in the files seen so far
    header_n = next(
        (i + 1 for i, line in enumerate(lines[:50]) if line.startswith("****")), 17
    )
    data_temp["filename"] = lines[0].split()[-1]
    data_temp["system_id"] = int(lines[1].split()[-1])
    data_temp["number_of_gates"] = int(lines[2].split()[-1])
    data_temp["range_gate_length_m"] = float(lines[3].split()[-1])
    data_temp["gate_length_pts"] = int(lines[4].split()[-1])
    data_temp["pulses_per_ray"] = int(lines[5].split()[-1])
    data_temp["number_of_waypoints_in_file"] = int(lines[6].split()[-1])
    rays_n = (len(lines) - header_n) / (data_temp["number_of_gates"] + 1)

    """
    number of lines does not match expected format if the number of range gates
    was changed in the measuring period of the data file (especially possible for stare data)
    """
    if not rays_n.is_integer():
        raise ValueError(
            f"Number of lines ({len(lines)}) does not match the expected format: "
            f"{header_n} header lines plus rays of 1 + "
            f"{data_temp['number_of_gates']} lines. The number of range gates "
            "might have changed within the file."
        )

    data_temp["no_of_rays_in_file"] = int(rays_n)
    data_temp["scan_type"] = " ".join(lines[7].split()[2:])
    data_temp["focus_range"] = lines[8].split()[-1]
    data_temp["start_time"] = pd.to_datetime(" ".join(lines[9].split()[-2:]))
    data_temp["resolution"] = lines[10].split()[-1] + " m s-1"
    data_temp["range_gates"] = np.arange(0, data_temp["number_of_gates"])
    data_temp["center_of_gates"] = (data_temp["range_gates"] + 0.5) * data_temp[
        "range_gate_length_m"
    ]

    # dimensions of data set
    gates_n = data_temp["number_of_gates"]
    rays_n = data_temp["no_of_rays_in_file"]

    # item of measurement variables are predefined as symetric numpy arrays filled with NaN values
    data_temp["radial_velocity"] = np.full([gates_n, rays_n], np.nan)  # m s-1
    data_temp["intensity"] = np.full([gates_n, rays_n], np.nan)  # SNR+1
    data_temp["beta"] = np.full([gates_n, rays_n], np.nan)  # m-1 sr-1
    data_temp["spectral_width"] = np.full([gates_n, rays_n], np.nan)
    data_temp["elevation"] = np.full(rays_n, np.nan)  # degrees
    data_temp["azimuth"] = np.full(rays_n, np.nan)  # degrees
    data_temp["decimal_time"] = np.full(rays_n, np.nan)  # hours
    data_temp["pitch"] = np.full(rays_n, np.nan)  # degrees
    data_temp["roll"] = np.full(rays_n, np.nan)  # degrees

    for ri in range(0, rays_n):  # loop rays
        lines_temp = lines[
            header_n
            + (ri * gates_n)
            + ri
            + 1 : header_n
            + (ri * gates_n)
            + gates_n
            + ri
            + 1
        ]
        header_temp = np.asarray(
            lines[header_n + (ri * gates_n) + ri].split(), dtype=float
        )
        data_temp["decimal_time"][ri] = header_temp[0]
        data_temp["azimuth"][ri] = header_temp[1]
        data_temp["elevation"][ri] = header_temp[2]
        data_temp["pitch"][ri] = header_temp[3]
        data_temp["roll"][ri] = header_temp[4]
        for gi in range(0, gates_n):  # loop range gates
            line_temp = np.asarray(lines_temp[gi].split(), dtype=float)
            data_temp["radial_velocity"][gi, ri] = line_temp[1]
            data_temp["intensity"][gi, ri] = line_temp[2]
            data_temp["beta"][gi, ri] = line_temp[3]
            if line_temp.size > 4:
                data_temp["spectral_width"][gi, ri] = line_temp[4]

    return data_temp


def _cluster_angles(fixed_angles, angle, tolerance, circular=False):
    """Group the sorted fixed angles which are at most ``tolerance`` apart.

    ``circular`` takes 0 and 360 degrees as the same angle (the azimuth of an RHI).
    """
    values = np.sort(np.asarray(fixed_angles))
    if values.size == 0:
        return []
    clusters = [[values[0]]]
    for value in values[1:]:
        if value - clusters[-1][-1] <= tolerance:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    if circular and len(clusters) > 1:
        if clusters[0][0] + 360.0 - clusters[-1][-1] <= tolerance:
            clusters[0] = clusters.pop() + clusters[0]
    return [np.array(c) for c in clusters]


class HplFile:
    def __init__(self, filename, **kwargs):
        """
        Opens a Halo Photonics .hpl file
        """

        transition_threshold_azi = kwargs.pop("transition_threshold_azi", 0.01)
        transition_threshold_el = kwargs.pop("transition_threshold_el", 0.005)
        round_azi = kwargs.pop("round_azi", 1)
        round_el = kwargs.pop("round_el", 1)
        latitude = kwargs.pop("latitude", 0)
        longitude = kwargs.pop("longitude", 0)
        altitude = kwargs.pop("altitude", 0)
        self._fp = None
        # close only a file opened here, never the caller's file object
        self._owns_fp = False
        filename = _fspath(filename)
        if isinstance(filename, str):
            self._fp = open(filename)
            self._owns_fp = True
            self._filename = filename
        elif isinstance(filename, io.IOBase):
            filename.seek(0)
            self._fp = filename
            self._filename = None
        else:
            raise TypeError(
                f"Unsupported input type {type(filename).__name__!r}, "
                "expected a path or a file-like object."
            )
        data_temp = _hpl2dict(self._fp)
        initial_time = pd.to_datetime(data_temp["start_time"])

        time = pd.to_datetime(
            [
                _convert_to_hours_minutes_seconds(x, initial_time)
                for x in data_temp["decimal_time"]
            ]
        )
        data_unsorted = {}
        data_unsorted["time"] = time
        data_unsorted["intensity"] = data_temp["intensity"].T
        data_unsorted["mean_doppler_velocity"] = data_temp["radial_velocity"].T
        data_unsorted["backscatter"] = data_temp["beta"].T
        data_unsorted["spectral_width"] = data_temp["spectral_width"].T
        data_unsorted["range"] = data_temp["center_of_gates"]
        data_unsorted["pitch"] = data_temp["pitch"]
        data_unsorted["roll"] = data_temp["roll"]
        data_unsorted["azimuth"] = np.round(data_temp["azimuth"], round_azi)
        data_unsorted["elevation"] = np.round(data_temp["elevation"], round_el)
        data_unsorted["azimuth"] = np.where(
            data_unsorted["azimuth"] >= 360.0,
            data_unsorted["azimuth"] - 360.0,
            data_unsorted["azimuth"],
        )
        diff_azimuth = np.diff(data_unsorted["azimuth"], axis=0)
        diff_elevation = np.pad(
            np.diff(data_unsorted["elevation"], axis=0), pad_width=(1, 0)
        )
        # a ray holds still when the elevation did not change, up or down (#595)
        where_unique = np.argwhere(np.abs(diff_elevation) <= transition_threshold_el)
        unique_elevations = np.unique(data_unsorted["elevation"][where_unique])
        unique_elevations = unique_elevations[np.isfinite(unique_elevations)]

        if np.sum(np.abs(diff_azimuth) > transition_threshold_azi) <= 2 and not np.all(
            data_unsorted["elevation"] == 90.0
        ):
            data_unsorted["sweep_mode"] = "rhi"
        elif np.all(data_unsorted["elevation"] == 90.0):
            data_unsorted["sweep_mode"] = "vertical_pointing"
        else:
            # We will filter out the transitions between sweeps
            data_unsorted["sweep_mode"] = "azimuth_surveillance"

        # the fixed angle of a sweep: the azimuth of an RHI, the elevation otherwise
        is_rhi = data_unsorted["sweep_mode"] == "rhi"
        angle = data_unsorted["azimuth" if is_rhi else "elevation"]
        threshold = transition_threshold_azi if is_rhi else transition_threshold_el
        if is_rhi:
            non_transitions = (
                np.argwhere(np.abs(diff_azimuth) <= transition_threshold_azi) + 1
            )
            unique_elevations = np.unique(
                data_unsorted["azimuth"][np.squeeze(non_transitions)]
            )
            data_unsorted["fixed_angle"] = unique_elevations
        elif (
            data_unsorted["sweep_mode"] == "azimuth_surveillance"
            or data_unsorted["sweep_mode"] == "vertical_pointing"
        ):
            data_unsorted["fixed_angle"] = np.array(unique_elevations)
        # the sweeps are found below
        data_unsorted["sweep_number"] = None

        # These are not provided in the .hpl file, so user must specify
        data_unsorted["latitude"] = np.array(latitude)
        data_unsorted["longitude"] = np.array(longitude)
        data_unsorted["altitude"] = np.array(altitude)
        data_unsorted["sweep_mode"] = np.array(data_unsorted["sweep_mode"])
        # not in the .hpl file, "not_set" as for the other readers
        data_unsorted["follow_mode"] = np.array("not_set")
        data_unsorted["prt_mode"] = np.array("not_set")
        # a sweep is the span of a fixed angle; it ends where the antenna leaves
        # the angle for another fixed angle and starts again when it comes back
        # (#596), in the order of the measurement
        # fixed angles within a rounding step (or the threshold) of each other are
        # the same angle: the antenna jitters between two rounded values
        digits = round_azi if is_rhi else round_el
        clusters = _cluster_angles(
            data_unsorted["fixed_angle"],
            angle,
            max(1.5 * 10.0**-digits, threshold),
            circular=is_rhi,
        )
        segments = []
        for i, members in enumerate(clusters):
            t = members[np.argmax([np.sum(angle == m) for m in members])]
            where = np.flatnonzero(np.isin(angle, members))
            others = [m for j, c in enumerate(clusters) if j != i for m in c]
            elsewhere = np.isin(angle, others)
            start = where[0]
            for last, following in zip(where[:-1], where[1:]):
                if elsewhere[last + 1 : following].any():
                    segments.append((t, start, last))
                    start = following
            segments.append((t, start, where[-1]))
        segments.sort(key=lambda segment: segment[1])
        data_unsorted["fixed_angle"] = np.array([t for t, _, _ in segments])
        data_unsorted["sweep_number"] = np.arange(len(segments))
        data_unsorted["sweep_start_ray_index"] = np.array(
            [int(start) for _, start, _ in segments]
        )
        data_unsorted["sweep_end_ray_index"] = np.array(
            [int(end) for _, _, end in segments]
        )
        self._data = OrderedDict()
        for i in range(len(data_unsorted["fixed_angle"])):
            sweep_dict = OrderedDict()
            # sweep_end_ray_index is the index of the last ray of the sweep
            time_inds = slice(
                data_unsorted["sweep_start_ray_index"][i],
                data_unsorted["sweep_end_ray_index"][i] + 1,
            )
            for k in data_unsorted.keys():
                if k == "sweep_start_ray_index" or k == "sweep_end_ray_index":
                    continue
                if k == "fixed_angle":
                    sweep_dict["sweep_fixed_angle"] = data_unsorted["fixed_angle"][i]
                elif k == "sweep_number":
                    sweep_dict["sweep_group_name"] = np.array(f"sweep_{i}")
                    sweep_dict["sweep_number"] = np.array(i)
                elif len(variable_attr_dict[k]["dims"]) == 0:
                    sweep_dict[k] = data_unsorted[k]
                elif variable_attr_dict[k]["dims"][0] == "time":
                    sweep_dict[k] = data_unsorted[k][time_inds]
                else:
                    sweep_dict[k] = data_unsorted[k]
            # a ray of the sweep is a transition when it is off the fixed angle,
            # measured the shorter way round (an RHI may point north)
            off = (angle[time_inds] - data_unsorted["fixed_angle"][i] + 180) % 360
            sweep_dict["antenna_transition"] = np.abs(off - 180) > threshold
            self._data[f"sweep_{i}"] = sweep_dict
        self._data["sweep_number"] = data_unsorted["sweep_number"]
        self._data["fixed_angle"] = data_unsorted["fixed_angle"]

    def get_sweep(self, sweep_number, moments=None):
        if moments is None:
            moments = HALO_DEFAULT_MOMENTS
        self.data["sweep_data"] = OrderedDict()
        for m in moments:
            self.data["sweep_data"][m] = self._data[sweep_number][m]
        for k in HALO_CONSTANT_PARAMETERS:
            self.data["sweep_data"][k] = self._data[sweep_number][k]

    def close(self):
        if self._fp is not None and self._owns_fp:
            self._fp.close()

    __del__ = close

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.close()

    @property
    def data(self):
        return self._data

    @property
    def filename(self):
        return self._filename


class HplArrayWrapper(BackendArray):
    def __init__(self, data, name):
        self.data = data
        self.shape = data.shape
        self.name = name
        # ToDo: check if we want all floats as float32!
        # if not float, keep data dtype
        # see https://github.com/openradar/xradar/issues/296
        self.dtype = np.dtype("float32") if data.dtype.kind in "f" else data.dtype

    def __getitem__(self, key: tuple):
        return indexing.explicit_indexing_adapter(
            key,
            self.shape,
            indexing.IndexingSupport.OUTER_1VECTOR,
            self._raw_indexing_method,
        )

    def _raw_indexing_method(self, key: tuple):
        return self.data[key]


class HplStore(_ManagedStoreMixin, AbstractDataStore):
    """Store for reading Furuno sweeps via wradlib."""

    def __init__(self, manager, group=None):
        self._manager = manager
        self._group = group
        self._filename = self.filename

    @classmethod
    def open(cls, filename, mode="r", group=None, **kwargs):
        manager = CachingFileManager(HplFile, filename, mode=mode, kwargs=kwargs)
        return cls(manager, group=group)

    @property
    def filename(self):
        with self._manager.acquire_context(False) as root:
            return root.filename

    @property
    def root(self):
        with self._manager.acquire_context(False) as root:
            return root

    def _acquire(self, needs_lock=True):
        with self._manager.acquire_context(needs_lock) as root:
            root.get_sweep(self._group)
            ds = root.data[self._group]
        return ds

    @property
    def ds(self):
        return self._acquire()

    def open_store_variable(self, name, var):
        data = indexing.LazilyOuterIndexedArray(HplArrayWrapper(var, name))
        encoding = {"group": self._group, "source": self._filename}
        attrs = variable_attr_dict[name].copy()
        dims = attrs["dims"]
        del attrs["dims"]
        return xr.Variable(dims, data, attrs, encoding)

    def open_store_coordinates(self):
        coord_keys = ["time", "azimuth", "range"]
        coords = {}
        for k in coord_keys:
            attrs = variable_attr_dict[k].copy()
            dims = attrs["dims"]
            del attrs["dims"]
            coords[k] = xr.Variable(dims, self.ds[k], attrs=attrs)

        return coords

    def get_variables(self):
        return FrozenDict(
            (k1, v1)
            for k1, v1 in {
                **{k: self.open_store_variable(k, v) for k, v in self.ds.items()},
                **self.open_store_coordinates(),
            }.items()
        )

    def get_attrs(self):
        return FrozenDict()


class HPLBackendEntrypoint(BackendEntrypoint):
    """Xarray BackendEntrypoint for Halo Photonics Doppler processed lidar data.

    Keyword Arguments
    -----------------
    ray_dim : str
        Can be ``time`` or ``auto`` ray dimension. If set to ``auto``,
        ray dimension will be either ``azimuth`` or ``elevation`` depending on
        type of sweep. Defaults to ``auto``.
    site_as_coords : bool
        Attach radar site-coordinates to Dataset, defaults to ``True``.
    kwargs : dict
        Additional kwargs are fed to :py:func:`xarray.open_dataset`.
    """

    description = "Backend for reading Halo Photonics Doppler lidar processed data"
    url = "https://xradar.rtfd.io/en/latest/io.html#metek"
    supports_groups = True

    def guess_can_open(self, filename_or_obj):
        """Halo Photonics ``.hpl`` (text header starting with ``Filename:``)."""
        if _input_kind(filename_or_obj) not in ("path", "text"):
            return False
        head = _read_head(filename_or_obj, 64)
        return head is not None and head.startswith(b"Filename:")

    def open_dataset(
        self,
        filename_or_obj,
        *,
        mask_and_scale=True,
        decode_times=True,
        concat_characters=True,
        decode_coords=True,
        drop_variables=None,
        use_cftime=None,
        decode_timedelta=None,
        format=None,
        group="sweep_0",
        invalid_netcdf=None,
        phony_dims="access",
        decode_vlen_strings=True,
        ray_dim=None,
        first_dim=None,
        reindex_coord=None,
        reindex_angle=False,
        site_as_coords=True,
        optional=True,
        latitude=0,
        longitude=0,
        altitude=0,
        transition_threshold_azi=0.01,
        transition_threshold_el=0.005,
    ):
        ray_dim = _deprecate_first_dim(first_dim, ray_dim)
        ray_dim = _validate_ray_dim(ray_dim)

        store_entrypoint = StoreBackendEntrypoint()

        store = HplStore.open(
            filename_or_obj,
            format=format,
            group=group,
            invalid_netcdf=invalid_netcdf,
            phony_dims=phony_dims,
            decode_vlen_strings=decode_vlen_strings,
            latitude=latitude,
            longitude=longitude,
            altitude=altitude,
            transition_threshold_azi=transition_threshold_azi,
            transition_threshold_el=transition_threshold_el,
        )

        ds = store_entrypoint.open_dataset(
            store,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
        )
        # reassign azimuth/elevation/time coordinates
        ds = ds.assign_coords({"azimuth": ds.azimuth})
        ds = ds.assign_coords({"elevation": ds.elevation})
        ds = ds.assign_coords({"time": ds.time})
        ds = _apply_site_as_coords(ds, site_as_coords)

        ds.encoding["engine"] = "hpl"
        dim0 = "elevation" if ds.sweep_mode.load() == "rhi" else "azimuth"
        # angle reindexing needs the angle as dimension
        reindex_coord = _get_reindex_coord(reindex_coord, reindex_angle)
        if decode_coords and reindex_coord:
            if "time" in ds.dims:
                ds = ds.swap_dims({"time": dim0})
            ds = _apply_reindex_coord(ds, reindex_coord)
        # handling first dimension
        if ray_dim == "auto":
            if "time" in ds.dims:
                ds = ds.swap_dims({"time": dim0})
            ds = ds.sortby(dim0)
        else:
            if "time" not in ds.dims:
                ds = ds.swap_dims({dim0: "time"})
            ds = ds.sortby("time")

        # ensure close works
        ds._close = store.close

        return ds

    def open_groups_as_dict(
        self,
        filename_or_obj,
        *,
        mask_and_scale=True,
        decode_times=True,
        concat_characters=True,
        decode_coords=True,
        drop_variables=None,
        use_cftime=None,
        decode_timedelta=None,
        format=None,
        invalid_netcdf=None,
        phony_dims="access",
        decode_vlen_strings=True,
        ray_dim=None,
        first_dim=None,
        reindex_coord=None,
        reindex_angle=False,
        site_coords=True,
        sweep=None,
        optional=True,
        optional_groups=False,
        latitude=0,
        longitude=0,
        altitude=0,
        transition_threshold_azi=0.01,
        transition_threshold_el=0.005,
    ):
        ray_dim = _deprecate_first_dim(first_dim, ray_dim)
        ray_dim = _validate_ray_dim(ray_dim)

        # the sweeps depend on the thresholds
        sweeps = _resolve_sweeps(
            sweep,
            lambda: _get_hpl_group_names(
                filename_or_obj,
                transition_threshold_azi=transition_threshold_azi,
                transition_threshold_el=transition_threshold_el,
            ),
        )

        ds_kwargs = dict(
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
            format=format,
            invalid_netcdf=invalid_netcdf,
            phony_dims=phony_dims,
            decode_vlen_strings=decode_vlen_strings,
            ray_dim=ray_dim,
            reindex_coord=_get_reindex_coord(reindex_coord, reindex_angle),
            site_as_coords=site_coords,
            latitude=latitude,
            longitude=longitude,
            altitude=altitude,
            transition_threshold_azi=transition_threshold_azi,
            transition_threshold_el=transition_threshold_el,
        )

        ls_ds = _open_sweeps(
            lambda swp: self.open_dataset(filename_or_obj, group=swp, **ds_kwargs),
            sweeps,
        )
        groups_dict = _build_groups_dict(
            ls_ds, optional=optional, optional_groups=optional_groups
        )
        # HPL root uses "fixed_angle" instead of "sweep_fixed_angle"
        root = groups_dict["/"]
        if "sweep_fixed_angle" in root:
            groups_dict["/"] = root.rename({"sweep_fixed_angle": "fixed_angle"})
        return groups_dict

    def open_datatree(self, filename_or_obj, **kwargs):
        groups_dict = self.open_groups_as_dict(filename_or_obj, **kwargs)
        return datatree_from_dict_with_io_cleanup(groups_dict)


_HPL_PARAMS_DOC = """
latitude : float, optional
    Override the site latitude (HPL files often lack geolocation).
longitude : float, optional
    Override the site longitude.
altitude : float, optional
    Override the site altitude above sea level (meters).
transition_threshold_azi : float, optional
    Azimuth change (deg) between rays above which the antenna counts as moving,
    defaults to 0.01. A file with at most two such changes is an RHI. An RHI ray
    further than this off the fixed azimuth is flagged in ``antenna_transition``.
transition_threshold_el : float, optional
    Elevation change (deg) between rays up to which the antenna counts as holding
    its elevation, which gives the fixed elevations, defaults to 0.005. A ray
    further than this off the fixed elevation is flagged in
    ``antenna_transition``. Angles are rounded to 0.1 degrees first, so the
    defaults flag any ray off the fixed angle.
"""

HPLBackendEntrypoint.open_groups_as_dict.__doc__ = _compose_docstring(
    "Open a Halo Photonics Stream Line (.hpl) lidar file as a\n"
    "    CfRadial2-shaped dict of group datasets.",
    HDF5_PARAMS_DOC,
    REINDEX_COORD_DOC,
    SITE_COORDS_PARAM_DOC,
    _HPL_PARAMS_DOC,
)
HPLBackendEntrypoint.open_datatree.__doc__ = (
    "Open a Halo Photonics .hpl file as :py:class:`xarray.DataTree`. "
    "See :meth:`open_groups_as_dict` for keyword arguments.\n"
)


def _get_hpl_group_names(filename_or_obj, **kwargs):
    store = HplStore.open(filename_or_obj, **kwargs)
    return [f"sweep_{i}" for i in store.root.data["sweep_number"]]


def open_hpl_datatree(filename_or_obj, **kwargs):
    """Open Halo Photonics processed Doppler lidar dataset as :py:class:`xarray.DataTree`.

    .. deprecated::
        Use ``xd.open_datatree(file, engine="hpl")`` instead.
    """
    _deprecation_warning("open_hpl_datatree", "hpl")

    return _open_legacy_datatree(HPLBackendEntrypoint, filename_or_obj, kwargs)
