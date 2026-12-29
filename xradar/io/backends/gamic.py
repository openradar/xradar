#!/usr/bin/env python
# Copyright (c) 2022-2024, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""

GAMIC HDF5
==========

This sub-module contains the GAMIC HDF5 xarray backend for reading GAMIC HDF5-based radar
data into Xarray structures as well as a reader to create a complete datatree.Datatree.

Code ported from wradlib.

Example::

    import xradar as xd
    dtree = xd.io.open_gamic_datatree(filename)

.. autosummary::
   :nosignatures:
   :toctree: generated/

   {}

"""

__all__ = [
    "GamicBackendEntrypoint",
    "open_gamic_datatree",
]

__doc__ = __doc__.format("\n   ".join(__all__))

import datetime as dt
import io
import math

import dateutil
import h5netcdf
import numpy as np
from xarray.backends.common import (
    AbstractDataStore,
    BackendEntrypoint,
    datatree_from_dict_with_io_cleanup,
    find_root_and_group,
)
from xarray.backends.file_manager import CachingFileManager, DummyFileManager
from xarray.backends.locks import SerializableLock, ensure_lock
from xarray.backends.store import StoreBackendEntrypoint
from xarray.core import indexing
from xarray.core.utils import FrozenDict, is_remote_uri
from xarray.core.variable import Variable

from ... import util
from ...model import (
    get_azimuth_attrs,
    get_elevation_attrs,
    get_time_attrs,
    moment_attrs,
    optional_root_attrs,
    radar_calibration_subgroup,
    required_global_attrs,
    sweep_vars_mapping,
)
from .common import (
    HDF5_PARAMS_DOC,
    REINDEX_PARAMS_DOC,
    SITE_COORDS_PARAM_DOC,
    _apply_reindex_coord,
    _apply_site_as_coords,
    _build_groups_dict,
    _compose_docstring,
    _deprecate_first_dim,
    _deprecation_warning,
    _fix_angle,
    _get_h5group_names,
    _get_reindex_coord,
    _input_kind,
    _ManagedStoreMixin,
    _maybe_decode,
    _open_legacy_datatree,
    _open_sweeps,
    _prepare_backend_ds,
    _read_nc_header,
    _resolve_sweeps,
    _sweep_index,
    _validate_ray_dim,
)
from .odim import H5NetCDFArrayWrapper, _get_h5netcdf_encoding, _H5NetCDFMetadata

HDF5_LOCK = SerializableLock()

gamic_mapping = {
    "zh": "DBZH",
    "zv": "DBZV",
    "uh": "DBTH",
    "uzh": "DBTH",
    "uv": "DBTV",
    "uzv": "DBTV",
    "vh": "VRADH",
    "vv": "VRADV",
    "wh": "WRADH",
    "uwh": "UWRADH",
    "wv": "WRADV",
    "uwv": "UWRADV",
    "zdr": "ZDR",
    "uzdr": "UZDR",
    "ldr": "LDR",
    "phidp": "PHIDP",
    "uphidp": "UPHIDP",
    "kdp": "KDP",
    "rhohv": "RHOHV",
    "urhohv": "URHOHV",
    "cmap": "CMAP",
}


def _get_gamic_variable_name_and_attrs(attrs, dtype):
    name = attrs.pop("moment").lower()
    try:
        name = gamic_mapping[name]
        mapping = sweep_vars_mapping[name]
    except KeyError:
        # ds = ds.drop_vars(mom)
        pass
    else:
        attrs.update({key: mapping[key] for key in moment_attrs})

    dmax = np.iinfo(dtype).max
    dmin = np.iinfo(dtype).min
    minval = attrs.pop("dyn_range_min")
    maxval = attrs.pop("dyn_range_max")
    dtype = minval.dtype
    dyn_range = maxval - minval
    if maxval != minval:
        gain = dyn_range / (dmax - 1)
        minval -= gain
    else:
        gain = (dmax - dmin) / dmax
        minval = dmin
    # ensure numpy type
    gain = np.array([gain])[0].astype(dtype)
    minval = np.array([minval])[0].astype(dtype)
    undetect = np.array([dmin])[0].astype(dtype)
    attrs["scale_factor"] = gain
    attrs["add_offset"] = minval
    attrs["_FillValue"] = undetect
    attrs["_Undetect"] = undetect

    attrs["coordinates"] = "elevation azimuth range latitude longitude altitude time"

    return name, attrs


def _get_range(how):
    ngates = how["bin_count"]
    bin_range = how["range_step"] * how["range_samples"]
    cent_first = bin_range / 2.0
    range_data = np.arange(
        cent_first,
        bin_range * ngates,
        bin_range,
        dtype="float32",
    )
    return range_data, cent_first, bin_range


def _get_fixed_dim_and_angle(how):
    dims = {0: "elevation", 1: "azimuth"}
    try:
        dim = 1
        angle = np.round(how[dims[0]], decimals=1)
    except KeyError:
        dim = 0
        angle = np.round(how[dims[1]], decimals=1)

    return dims[dim], angle


def _get_azimuth(ray_header):
    azstart = ray_header["azimuth_start"]
    azstop = ray_header["azimuth_stop"]
    # thresholding prevents erroneous folding
    # for little differences in RHI
    threshold = np.median(np.diff(azstart)) / 10
    zero_index = np.where(azstart - azstop > threshold)
    azstop[zero_index[0]] += 360
    return (azstart + azstop) / 2.0


def _get_elevation(ray_header):
    elstart = ray_header["elevation_start"]
    elstop = ray_header["elevation_stop"]
    return (elstart + elstop) / 2.0


def _get_time(ray_header):
    return ray_header["timestamp"]


class _GamicH5NetCDFMetadata(_H5NetCDFMetadata):
    """Wrapper around OdimH5 data fileobj for easy access of metadata.

    Parameters
    ----------
    fileobj : file-like
        h5netcdf filehandle.
    group : str
        odim group to acquire

    Returns
    -------
    object : metadata object
    """

    def coordinates(self, dimensions, data, encoding):
        self._get_ray_header_data(dimensions, data, encoding)
        return super().coordinates

    def _get_ray_header_data(self, dimensions, data, encoding):
        ray_header = Variable(dimensions, data, {}, encoding)
        self._azimuth = Variable(
            (self.dim0,),
            _get_azimuth(ray_header.values),
            get_azimuth_attrs(),
        )

        self._elevation = Variable(
            (self.dim0,),
            _get_elevation(ray_header.values),
            get_elevation_attrs(),
        )

        # keep microsecond resolution
        self._time = Variable(
            (self.dim0,),
            _get_time(ray_header.values),
            get_time_attrs("1970-01-01T00:00:00Z", "microseconds"),
        )

    @property
    def grp(self):
        return self._root[self._group]

    @property
    def root_how(self):
        """Attributes of the top-level ``how`` group, empty if there is none."""
        return self._root["how"].attrs if "how" in self._root else {}

    def _get_fixed_dim_and_angle(self):
        return _get_fixed_dim_and_angle(self.how)

    def _get_range(self):
        return _get_range(self.how)

    def _get_time(self):
        timestamp = dateutil.parser.parse(self.how["timestamp"])

        if timestamp.tzinfo is None:
            # Input without an offset is interpreted as UTC.
            timestamp = timestamp.replace(tzinfo=dt.timezone.utc)
        else:
            timestamp = timestamp.astimezone(dt.timezone.utc)

        timestamp = timestamp.replace(tzinfo=None)
        return np.array(np.datetime64(timestamp, "us"))

    @property
    def _sweep_number(self):
        """Return sweep number."""
        return int(self._group.split("/")[0][4:])

    @property
    def _nyquist_velocity(self):
        """Return nyquist velocity."""
        try:
            return float(self.how["nyquist_velocity"])
        except (AttributeError, KeyError, TypeError):
            return None


#: units of the values which are in ``radar_parameters`` and ``radar_calibration``
#: ("dB" is what the scan ``how`` of GAMIC files gives in ``<name>__unit``)
_GAMIC_UNITS = {
    "radar_beam_width_h": "degrees",
    "radar_beam_width_v": "degrees",
    "antenna_gain_h": "dB",
    "antenna_gain_v": "dB",
    "noise_power_h": "dB",
    "noise_power_v": "dB",
    "rx_loss_h": "dB",
    "rx_loss_v": "dB",
}


def _to_float(value):
    """GAMIC stores most values as strings (units in ``<name>__unit``); ``None``
    if the value is no finite number."""
    try:
        value = float(_maybe_decode(value))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


class GamicStore(_ManagedStoreMixin, AbstractDataStore):
    """Store for reading ODIM dataset groups via h5netcdf."""

    def __init__(self, manager, group=None, lock=False):
        if isinstance(manager, (h5netcdf.File, h5netcdf.Group)):
            if group is None:
                root, group = find_root_and_group(manager)
            else:
                if type(manager) is not h5netcdf.File:
                    raise ValueError(
                        "must supply a h5netcdf.File if the group "
                        "argument is provided"
                    )
                root = manager
            manager = DummyFileManager(root)

        self._manager = manager
        self._group = f"scan{_sweep_index(group)}"
        self._filename = self.filename
        self.is_remote = is_remote_uri(self._filename)
        self.lock = ensure_lock(lock)
        self._need_time_recalc = False

    @classmethod
    def open(
        cls,
        filename,
        mode="r",
        format=None,
        group=None,
        lock=None,
        invalid_netcdf=None,
        phony_dims=None,
        decode_vlen_strings=True,
    ):
        if isinstance(filename, bytes):
            raise ValueError(
                "can't open netCDF4/HDF5 as bytes "
                "try passing a path or file-like object"
            )

        if format not in [None, "NETCDF4"]:
            raise ValueError("invalid format for h5netcdf backend")

        kwargs = {"invalid_netcdf": invalid_netcdf}

        if phony_dims is not None:
            kwargs["phony_dims"] = phony_dims

        kwargs["decode_vlen_strings"] = decode_vlen_strings

        if lock is None:
            if util.has_import("dask"):
                lock = HDF5_LOCK
            else:
                lock = False

        manager = CachingFileManager(h5netcdf.File, filename, mode=mode, kwargs=kwargs)
        return cls(manager, group=group, lock=lock)

    @property
    def filename(self):
        with self._manager.acquire_context(False) as root:
            return root.filename

    @property
    def root(self):
        with self._manager.acquire_context(False) as root:
            return _GamicH5NetCDFMetadata(root, self._group.lstrip("/"))

    def _acquire(self, needs_lock=True):
        with self._manager.acquire_context(needs_lock) as root:
            ds = root[self._group.lstrip("/")]
        return ds

    @property
    def ds(self):
        return self._acquire()

    def open_store_variable(self, name, var):
        dimensions = self.root.get_variable_dimensions(var.dimensions)
        data = indexing.LazilyOuterIndexedArray(H5NetCDFArrayWrapper(name, self))
        encoding = _get_h5netcdf_encoding(self, var)
        encoding["group"] = self._group
        # cheat attributes
        if "moment" in name:
            name, attrs = _get_gamic_variable_name_and_attrs({**var.attrs}, var.dtype)
            # for ``to_odim``, as in the ODIM reader
            encoding["_Undetect"] = attrs["_Undetect"]
        elif "ray_header" in name:
            return self.root.coordinates(dimensions, data, encoding)
        else:
            return {}
        return {name: Variable(dimensions, data, attrs, encoding)}

    def get_variables(self):
        return FrozenDict(
            (k1, v1)
            for k, v in self.ds.variables.items()
            for k1, v1 in {
                **self.open_store_variable(k, v),
            }.items()
        )

    def get_attrs(self):
        _attributes = {
            attrs: self.root.grp.attrs[attrs]
            for attrs in (dict(self.root.grp.attrs))
            if attrs in required_global_attrs | optional_root_attrs
        }
        _attributes.update(
            {
                attrs: self.root.what.attrs[attrs]
                for attrs in (dict(self.root.what))
                if attrs in required_global_attrs | optional_root_attrs
            }
        )
        _attributes["source"] = "gamic"
        return FrozenDict(_attributes)

    def get_calibration_parameters(self):
        """Calibration values of the scan ``how``, as numbers with their xradar
        names; values which are no numbers are left out."""
        how = self.root.how
        calibration = {}
        for var in radar_calibration_subgroup:
            if var not in how:
                continue
            value = _to_float(how[var])
            if value is not None:
                calibration[radar_calibration_subgroup[var] or var] = value
        return FrozenDict(calibration)

    def get_radar_parameters(self):
        """Beam widths of the top-level ``how`` in degrees, as ``radar_parameters``
        names: ``azimuth_beam`` is the horizontal and ``elevation_beam`` the vertical
        width of the antenna pattern; values which are no numbers are left out."""
        how = self.root.root_how
        parameters = {}
        for name, key in (
            ("radar_beam_width_h", "azimuth_beam"),
            ("radar_beam_width_v", "elevation_beam"),
        ):
            value = _to_float(how.get(key))
            if value is not None:
                parameters[name] = value
        return FrozenDict(parameters)


class GamicBackendEntrypoint(BackendEntrypoint):
    """Xarray BackendEntrypoint for GAMIC data.

    Keyword Arguments
    -----------------
    ray_dim : str
        Can be ``time`` or ``auto`` ray dimension. If set to ``auto``,
        ray dimension will be either ``azimuth`` or ``elevation`` depending on
        type of sweep. Defaults to ``auto``.
    reindex_coord : dict, optional
        Defaults to None, no reindexing. Nested dict with optional keys
        ``angle`` and ``range`` holding the kwargs for
        :func:`xradar.util.reindex_angle` and :func:`xradar.util.reindex_range`,
        e.g. ``dict(angle=dict(start_angle=0, stop_angle=360, angle_res=1.0,
        direction=1))``. Only invoked if ``decode_coords=True``.
    reindex_angle : dict, optional
        Deprecated, use ``reindex_coord=dict(angle=...)`` instead.
    fix_second_angle : bool
        For PPI only. If True, fixes erroneous second angle data. Defaults to ``False``.
    site_as_coords : bool
        Attach radar site-coordinates to Dataset, defaults to ``True``.
    kwargs : dict
        Additional kwargs are fed to :py:func:`xarray.open_dataset`.
    """

    description = "Open GAMIC HDF5 (.h5, .hdf5, .mvol) using h5netcdf in Xarray"
    url = "https://xradar.rtfd.io/en/latest/io.html#gamic-hdf5"
    supports_groups = True

    def guess_can_open(self, filename_or_obj):
        """GAMIC HDF5 file (``what`` and ``scan0`` groups)."""
        if _input_kind(filename_or_obj) not in ("path", "file"):
            return False
        header = _read_nc_header(filename_or_obj)
        if header is None:
            return False
        return {"what", "scan0"}.issubset(header[2])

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
        fix_second_angle=False,
        site_as_coords=True,
    ):
        ray_dim = _deprecate_first_dim(first_dim, ray_dim)
        ray_dim = _validate_ray_dim(ray_dim)

        if isinstance(filename_or_obj, io.IOBase):
            filename_or_obj.seek(0)

        store = GamicStore.open(
            filename_or_obj,
            format=format,
            group=group,
            invalid_netcdf=invalid_netcdf,
            phony_dims=phony_dims,
            decode_vlen_strings=decode_vlen_strings,
        )

        store_entrypoint = StoreBackendEntrypoint()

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

        ds = _prepare_backend_ds(ds)

        # reassign azimuth/elevation/time coordinates
        ds = ds.assign_coords({"azimuth": ds.azimuth})
        ds = ds.assign_coords({"elevation": ds.elevation})
        ds = ds.assign_coords({"time": ds.time})

        ds.encoding["engine"] = "gamic"

        # handle duplicates and reindex
        reindex_coord = _get_reindex_coord(reindex_coord, reindex_angle)
        if decode_coords and reindex_coord:
            ds = _apply_reindex_coord(ds, reindex_coord)

        # handling first dimension
        dim0 = "elevation" if ds.sweep_mode.load() == "rhi" else "azimuth"

        if ray_dim == "auto":
            if "time" in ds.dims:
                ds = ds.swap_dims({"time": dim0})
            ds = ds.sortby(dim0)
        else:
            if "time" not in ds.dims:
                ds = ds.swap_dims({dim0: "time"})
            ds = ds.sortby("time")

        # fix second angle
        if fix_second_angle and ray_dim == "auto":
            dim1 = {"azimuth": "elevation", "elevation": "azimuth"}[dim0]
            ds = ds.assign_coords({dim1: ds[dim1].pipe(_fix_angle)})

        # assign geo-coords
        ds = _apply_site_as_coords(ds, site_as_coords)
        ds.attrs.update(store.get_calibration_parameters())
        ds.attrs.update(store.get_radar_parameters())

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
        fix_second_angle=False,
        site_coords=True,
        sweep=None,
        optional=True,
        optional_groups=False,
    ):
        ray_dim = _deprecate_first_dim(first_dim, ray_dim)
        ray_dim = _validate_ray_dim(ray_dim)

        sweeps = _resolve_sweeps(
            sweep, lambda: _get_h5group_names(filename_or_obj, "gamic")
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
            fix_second_angle=fix_second_angle,
            site_as_coords=site_coords,
        )

        ls_ds = _open_sweeps(
            lambda swp: self.open_dataset(filename_or_obj, group=swp, **ds_kwargs),
            sweeps,
        )
        return _build_groups_dict(
            ls_ds,
            optional=optional,
            optional_groups=optional_groups,
            units=_GAMIC_UNITS,
        )

    def open_datatree(self, filename_or_obj, **kwargs):
        groups_dict = self.open_groups_as_dict(filename_or_obj, **kwargs)
        return datatree_from_dict_with_io_cleanup(groups_dict)


GamicBackendEntrypoint.open_groups_as_dict.__doc__ = _compose_docstring(
    "Open a GAMIC HDF5 file as a CfRadial2-shaped dict of group datasets.",
    HDF5_PARAMS_DOC,
    REINDEX_PARAMS_DOC,
    SITE_COORDS_PARAM_DOC,
)
GamicBackendEntrypoint.open_datatree.__doc__ = (
    "Open a GAMIC HDF5 file as :py:class:`xarray.DataTree`. "
    "See :meth:`open_groups_as_dict` for keyword arguments.\n"
)


def open_gamic_datatree(filename_or_obj, **kwargs):
    """Open GAMIC HDF5 dataset as :py:class:`xarray.DataTree`.

    .. deprecated::
        Use ``xd.open_datatree(file, engine="gamic")`` instead.
    """
    _deprecation_warning("open_gamic_datatree", "gamic")

    return _open_legacy_datatree(GamicBackendEntrypoint, filename_or_obj, kwargs)
