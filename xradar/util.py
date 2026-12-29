#!/usr/bin/env python
# Copyright (c) 2022-2024, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""
XRadar Util
===========

.. autosummary::
   :nosignatures:
   :toctree: generated/

   {}
"""

__all__ = [
    "has_import",
    "get_primary_angle",
    "get_secondary_angle",
    "get_first_angle",
    "get_second_angle",
    "remove_duplicate_rays",
    "reindex_angle",
    "reindex_range",
    "resample_coord",
    "extract_angle_parameters",
    "ipol_time",
    "rolling_dim",
    "get_sweep_keys",
    "get_ray_dim",
    "is_sweep",
    "apply_to_sweeps",
    "apply_to_volume",
    "map_over_sweeps",
    "get_sweep_dataset_vars",
    "get_sweep_metadata_vars",
    "select_sweep_dataset_vars",
    "create_volume",
]

__doc__ = __doc__.format("\n   ".join(__all__))

import contextlib
import functools
import gzip
import importlib.util
import io
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from scipy import interpolate

from .model import required_sweep_metadata_vars, sweep_dataset_vars


def has_import(pkg_name):
    return importlib.util.find_spec(pkg_name)


def _time_swap_hint(ds):
    """Tell how to put the angle of a ``time``-first sweep first."""
    if "sweep_mode" not in ds.variables:
        return (
            'swap it first: ds.swap_dims({"time": "azimuth"}) for a PPI, '
            'ds.swap_dims({"time": "elevation"}) for an RHI'
        )
    mode = ds["sweep_mode"].values.item()
    if isinstance(mode, bytes):
        mode = mode.decode()
    angle = "elevation" if mode in ["rhi", "manual_rhi"] else "azimuth"
    return f'swap it first: ds.swap_dims({{"time": "{angle}"}})'


def get_primary_angle(ds):
    """Return name of the primary angle dimension from given dataset.

    The primary angle is the one the antenna moves along: ``azimuth`` for a PPI
    and ``elevation`` for an RHI.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to get the primary angle name from.

    Returns
    -------
    primary_angle : str
        Name of the primary angle dimension, ``azimuth`` or ``elevation``.

    Raises
    ------
    ValueError
        If the dataset has no ``range`` dimension, none or both of ``azimuth``
        and ``elevation`` as dimension, ``time`` as ray dimension (swap it for
        the angle first), or the angle has no coordinate.
    """
    # the ray dimension is picked from the angles in a fixed order, other
    # dimensions (e.g. ``frequency``) are never a candidate
    ray_dim = get_ray_dim(ds)
    dims = dict(ds.sizes)
    if ray_dim is None:
        raise ValueError(
            f"no ``range`` dimension, not a radar sweep (dimensions: {dims})"
        )
    if ray_dim == "time":
        raise ValueError(
            "first dimension is ``time``, but needed ``azimuth`` or ``elevation`` "
            f"(dimensions: {dims}); {_time_swap_hint(ds)}"
        )
    if ray_dim not in ds.coords:
        raise ValueError(
            f"``{ray_dim}`` is a dimension without a coordinate (dimensions: {dims})"
        )
    return ray_dim


def get_secondary_angle(ds):
    """Return the name of the secondary angular coordinate for the scan type.

    Returns ``"elevation"`` for a PPI scan and ``"azimuth"`` for an RHI scan.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to get the secondary angle name from.

    Returns
    -------
    secondary_angle : str
        Name of the secondary angle coordinate.

    Raises
    ------
    ValueError
        As :py:func:`get_primary_angle`, or if the dataset has no secondary
        angle.
    """
    primary = get_primary_angle(ds)
    secondary = "elevation" if primary == "azimuth" else "azimuth"
    if secondary not in ds.variables:
        raise ValueError(f"no ``{secondary}`` coordinate in the dataset")
    return secondary


def _renamed_warning(old_name, new_name):
    warnings.warn(
        f"`{old_name}` is deprecated and will be removed in a future release. "
        f"Use `{new_name}` instead.",
        FutureWarning,
        # user code -> deprecated function -> _renamed_warning -> warn
        stacklevel=3,
    )


def get_first_angle(ds):
    """Deprecated, use :py:func:`get_primary_angle`."""
    _renamed_warning("get_first_angle", "get_primary_angle")
    return get_primary_angle(ds)


def get_second_angle(ds):
    """Deprecated, use :py:func:`get_secondary_angle`."""
    _renamed_warning("get_second_angle", "get_secondary_angle")
    return get_secondary_angle(ds)


def _scan_rays(ds):
    """Return ``ds`` without the rays flagged in ``antenna_transition``.

    All rays are kept if none would be left, or if the flag has more dimensions than
    the rays (sweeps stacked along ``volume_time``).
    """
    first_angle = get_primary_angle(ds)
    flag = ds.variables.get("antenna_transition")
    if flag is None or flag.dims != (first_angle,) or (flag.values == 1).all():
        return ds
    return ds.isel({first_angle: flag.values != 1})


def remove_duplicate_rays(ds):
    """Remove duplicate rays.

    Parameters
    ----------
    ds : xarray.Dataset
        Dateset to remove duplicate rays.

    Returns
    -------
    ds : xarray.Dataset
        Dataset with duplicate rays removed. The first ray of each angle is kept,
        a ray flagged in ``antenna_transition`` only if there is no other, and
        the rays stay in their order. Rays with a NaN angle are kept.
    """
    first_angle = get_primary_angle(ds)
    order = np.arange(ds.sizes[first_angle])
    flag = ds.variables.get("antenna_transition")
    if flag is not None and flag.dims == (first_angle,):
        # flagged rays last, np.unique returns the first ray of each angle
        order = np.argsort(flag.values == 1, kind="stable")

    # np.unique counts all NaN angles as one value by default (equal_nan=True),
    # which would drop every ray with a NaN angle but the first; keep them all
    _, idx = np.unique(
        ds[first_angle].values[order], return_index=True, equal_nan=False
    )
    if len(idx) < len(ds[first_angle]):
        # todo:
        # if times have been calculated with wrong number of rays
        # (ODIM_H5, we would need to recalculate the times
        # how should we find out?
        ds = ds.isel({first_angle: np.sort(order[idx])})

    return ds


def _reindex_angle(ds, array, tolerance, method="nearest"):
    """Reindex first angle.

    Missing values will be filled by variable's _FillValue.

    Parameters
    ----------
    ds : xarray.Dataset
        Dateset to reindex first angle.
    array : array-like
        Array with angle values which the Dataset should reindex to.
    tolerance : float
        Angle tolerance up to which angles should be considered for used method.

    Keyword Arguments
    -----------------
    method : str
        Reindexing method, defaults to "nearest". See :py:meth:`xarray.Dataset.reindex`.

    Returns
    -------
    ds : xarray.Dataset
        Reindexed dataset
    """
    return _reindex_dim(ds, get_primary_angle(ds), array, tolerance, method=method)


def _reindex_dim(ds, dim, array, tolerance, method="nearest"):
    """Reindex dimension, filling missing values by variable's _FillValue."""
    # handle fill value
    fill_value = {
        k: np.asarray(v._FillValue).astype(v.dtype)
        for k, v in ds.items()
        if hasattr(v, "_FillValue")
    }

    # reindex
    ds = ds.reindex(
        {dim: array},
        method=method,
        tolerance=tolerance,
        fill_value=fill_value,
    )
    return ds


def _angle_span(start_angle, stop_angle):
    """Return the angle span of a sweep from its start and stop angle."""
    return abs(stop_angle - start_angle)


def reindex_angle(
    ds,
    start_angle=None,
    stop_angle=None,
    angle_res=None,
    direction=None,
    method="nearest",
    tolerance=None,
):
    """Reindex along first angle.

    Rays flagged in ``antenna_transition`` are not part of the scan and are left out,
    unless all rays are flagged or the flag has a further dimension (stacked sweeps).
    Duplicate rays are removed first, see :py:func:`remove_duplicate_rays`.
    Missing values will be filled by variable's ``_FillValue``.

    Parameters
    ----------
    ds : xarray.Dataset
        Dateset to reindex first angle.

    Keyword Arguments
    -----------------
    start_angle : float
        Start angle of dataset.
    stop_angle : float
        Stop angle of dataset.
    angle_res : float
        Angle resolution of the dataset, positive. The sign is ignored, the
        sweep direction comes from ``direction``.
    direction : int
        Sweep direction, -1 -> CCW, 1 -> CW.
    method : str
        Reindexing method, defaults to "nearest". See :py:meth:`xarray.Dataset.reindex`.
    tolerance : float
        Angle tolerance up to which angles should be considered for used method.
        Defaults to angle_res / 2.

    Returns
    -------
    ds : xarray.Dataset
        Reindexed dataset
    """
    angle_res = abs(angle_res)
    if tolerance is None:
        tolerance = angle_res / 2.0

    # handle angle order, angle dimension
    first_angle = get_primary_angle(ds)
    second_angle = get_secondary_angle(ds)

    expected_angle_span = _angle_span(start_angle, stop_angle)
    expected_number_rays = int(np.round(expected_angle_span / angle_res, decimals=0))

    # create reindexing angle
    ang = start_angle + direction * np.arange(
        angle_res / 2.0,
        expected_number_rays * angle_res,
        angle_res,
        dtype=ds[first_angle].dtype,
    )

    ds = remove_duplicate_rays(_scan_rays(ds)).sortby(first_angle)
    ds = _reindex_angle(ds, ang, tolerance, method=method)

    # check secondary angle coordinate (no nan)
    # set nan values to reasonable median
    sang = ds[second_angle]
    if np.count_nonzero(np.isnan(sang)):
        ds[second_angle] = sang.fillna(sang.median(skipna=True))

    return ds


def reindex_range(
    ds,
    start_range=None,
    stop_range=None,
    range_res=None,
    method="nearest",
    tolerance=None,
):
    """Reindex along range onto a regular grid.

    Useful to align sweeps whose range coordinates differ slightly (e.g. by
    floating point jitter of the first gate) before combining them.

    Missing values will be filled by variable's ``_FillValue``.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to reindex range.

    Keyword Arguments
    -----------------
    start_range : float
        Range of the first gate center. Defaults to the first range value.
    stop_range : float
        Range of the last gate center (inclusive). Defaults to the last range value.
    range_res : float
        Gate spacing. Defaults to the median range spacing.
    method : str
        Reindexing method, defaults to "nearest". See :py:meth:`xarray.Dataset.reindex`.
    tolerance : float
        Range tolerance up to which gates should be considered for used method.
        Defaults to range_res / 2.

    Returns
    -------
    ds : xarray.Dataset
        Reindexed dataset
    """
    # reindexing needs an index along range
    if "range" not in ds.xindexes:
        ds = ds.set_xindex("range")
    rng = ds["range"]
    if range_res is None:
        range_res = rng.diff("range").median().item()
    if start_range is None:
        start_range = rng[0].item()
    if stop_range is None:
        stop_range = rng[-1].item()
    if tolerance is None:
        tolerance = range_res / 2.0

    number_gates = int(np.round((stop_range - start_range) / range_res)) + 1
    new_range = xr.DataArray(
        start_range + np.arange(number_gates) * range_res,
        dims="range",
        attrs=rng.attrs,
    ).astype(rng.dtype)
    new_range.attrs.update(
        meters_to_center_of_first_gate=new_range[0].item(),
        meters_between_gates=range_res,
        spacing_is_constant="true",
    )

    ds = _reindex_dim(ds, "range", new_range.values, tolerance, method=method)
    return ds.assign_coords(range=new_range)


def _sector_limits(ds, first_angle, angle_res):
    """Return the edges and the direction of a sector from its rays in time order.

    The edges hold every measured ray and are multiples of ``angle_res``. A sector
    that covers the full circle (a ray at either end may miss) goes from 0 to 360.
    The direction is the net travel from the first to the last measured ray, so
    the antenna may turn around within the sweep. Rays without time are not part
    of the scan and are left out.
    """
    measured = ds.time.notnull().values & np.isfinite(ds[first_angle].values)
    order = np.argsort(ds.time.values[measured], kind="stable")
    path = ds[first_angle].values[measured][order].astype("float64")
    if first_angle == "azimuth":
        # rays more than 180 degrees apart are taken as crossing north
        path = np.unwrap(path, period=360)
    if path.size < 2 or path.min() == path.max() or not angle_res > 0:
        raise ValueError(
            "Can't get start and stop angle of a sector: it needs at least two "
            "measured rays at different angles, not flagged in antenna_transition."
        )
    direction = 1 if path[-1] >= path[0] else -1
    if first_angle == "azimuth":
        if path.max() - path.min() + 2 * angle_res >= 360:
            return 0, 360, direction
        if path.min() < 0 or path.max() >= 360:
            raise ValueError(
                "Can't get start and stop angle of a sector across north or "
                "outside 0 to 360 degrees: not supported yet."
            )
    # rounded first, so that a ray on a multiple of angle_res stays in its cell
    low = np.floor(np.round(path.min() / angle_res, 6)) * angle_res
    high = (np.floor(np.round(path.max() / angle_res, 6)) + 1) * angle_res
    return round(float(low), 6), round(float(high), 6), direction


def extract_angle_parameters(ds):
    """Extract sweep angle parameters from dataset.

    Parameters
    ----------
    ds : xarray.Dataset
        Dateset to reindex first angle.

    Returns
    -------
    angle_dict : dict
        Dictionary with parameters. Rays flagged in ``antenna_transition`` are not
        part of the scan and are left out of all of them, unless all rays are
        flagged; ``a1gate_idx`` counts the remaining rays. The angle and time
        ranges, ``a1gate`` and the ``*_are_unique`` checks describe all scan
        rays. The angle parameters from ``uniform_angle_spacing`` on are
        estimated without duplicate rays,
        see :py:func:`remove_duplicate_rays`. ``angle_res`` is always positive,
        the sweep direction is ``direction`` (1 for clockwise or ascending, -1
        for counter-clockwise or descending). ``missing_rays`` and
        ``excess_rays`` compare the number of rays without duplicates with
        ``expected_number_rays``. For ``sector``, ``manual_ppi`` and
        ``manual_rhi`` sweeps the start and stop angle hold every measured ray
        and ``direction`` is the net travel of the rays in time order, rays
        without time left out.

    Raises
    ------
    ValueError
        If ``sweep_mode`` has no start and stop angle, a sector has fewer than
        two measured rays (with time, not flagged in ``antenna_transition``)
        at different angles or crosses north, or a ``manual_rhi`` sweep has
        azimuth as its first dimension.
    """
    angle_dict = {}
    ds = _scan_rays(ds)

    # 1. get primary and secondary angle (az/el)
    first_angle = get_primary_angle(ds)
    second_angle = get_secondary_angle(ds)
    # ``first_angle`` and ``second_angle`` are the old names of the keys
    angle_dict.update(
        primary_angle=first_angle,
        secondary_angle=second_angle,
        first_angle=first_angle,
        second_angle=second_angle,
    )

    # 2. keep min/max angle and time
    min_angle = ds[first_angle].min(skipna=True)
    max_angle = ds[first_angle].max(skipna=True)
    min_time = ds.time.min(skipna=True)
    max_time = ds.time.max(skipna=True)
    angle_dict.update(
        min_angle=min_angle.values,
        max_angle=max_angle.values,
        min_time=min_time.values,
        max_time=max_time.values,
    )

    # 3. get unique angles
    # as in remove_duplicate_rays, rays with a NaN angle are not duplicates
    # (np.unique counts all NaN as one value unless equal_nan=False)
    unique_angles = np.unique(ds[first_angle], equal_nan=False)

    # check if azimuth can be sorted
    # check if time can be sorted
    angles_are_unique = len(unique_angles) == ds[first_angle].size
    times_are_unique = len(np.unique(ds.time)) == ds.time.size
    angle_dict.update(
        angles_are_unique=angles_are_unique, times_are_unique=times_are_unique
    )

    # 4. get index and value of first measured angle, aka a1gate
    a1gate_idx = ds.time.argmin(first_angle).values
    a1gate_val = ds.time.idxmin(first_angle).values
    angle_dict.update(a1gate_idx=a1gate_idx, a1gate_val=a1gate_val)

    # duplicate rays would skew the angle parameters below; sector edges take all
    # rays
    rays = ds
    if not angles_are_unique:
        ds = remove_duplicate_rays(ds)

    # 5. angle differences
    fdim = ds[first_angle]
    diff = fdim.diff(first_angle)

    # this captures different angle spacing
    # catches also missing rays
    # and other erroneous ray alignments which result in different first_angle values

    # 6. this finds the median of those diff-values which are over some quantile
    # in fact this removes angle differences which are too small
    # calculate std/median
    # see GH112, if we get further issues, we might add a warning here in the future
    std = diff.std(skipna=True)
    median = diff.median(skipna=True)
    # remove values above and below std (centered around median), calculate median
    median_diff = diff.where(
        (diff >= (median - std)) & (diff <= (median + std))
    ).median(skipna=True)

    # unique differences
    diffset = set(diff.values)
    # if there are more than 1 unique angle differences that means
    # non-uniform angle spacing
    uniform_angle_spacing = len(diffset) == 1
    angle_dict.update(uniform_angle_spacing=uniform_angle_spacing)

    # 7. ascending/descending/direction
    # PPI ascending CW, descending CCW
    ascending = median_diff > 0
    direction = 1 if ascending else -1
    angle_dict.update(ascending=ascending.values, direction=direction)

    # 8. calculate angle resolution from median_diff and rounding
    # always positive, the sweep direction is in ``direction``
    angle_res = np.round(abs(median_diff), decimals=2)
    angle_dict.update(angle_res=angle_res.values)

    # 9. start/stop angle
    # so for PPI we assume 0 to 360, for RHI range we try to guess it from the values
    # unfortunately this doesn't work if rays are missing at start or end of the sweep
    # so we need to have the possibility to override
    # also accounts for direction of sweep (CW/CCW, up/down)
    # a plain value, so that it can be compared and named in the error below
    mode = np.asarray(ds.sweep_mode).item()
    if mode == "azimuth_surveillance":
        start_ang = 0
        stop_ang = 360
    elif mode == "rhi":
        # start/stop angle, round to nearest multiple of angle_res
        start_ang = int(np.round(min_angle / angle_res) * angle_res)
        stop_ang = int(np.round(max_angle / angle_res) * angle_res)
    elif mode in ("sector", "manual_ppi", "manual_rhi"):
        if mode == "manual_rhi" and first_angle == "azimuth":
            raise ValueError(
                "Can't get start and stop angle of a 'manual_rhi' sweep with "
                "azimuth as its first dimension: use "
                "`ds.swap_dims(azimuth='elevation')`."
            )
        start_ang, stop_ang, direction = _sector_limits(
            rays, first_angle, float(angle_res)
        )
        angle_dict.update(ascending=np.asarray(direction > 0), direction=direction)
    else:
        raise ValueError(
            f"Can't get start and stop angle for sweep_mode {mode!r}: expected "
            "azimuth_surveillance, rhi, sector, manual_ppi or manual_rhi."
        )

    start_ang, stop_ang = (start_ang, stop_ang)[::direction]
    angle_dict.update(start_angle=start_ang, stop_angle=stop_ang)

    # 10. expected angle span
    expected_angle_span = _angle_span(start_ang, stop_ang)
    angle_dict.update(expected_angle_span=expected_angle_span)

    # 11. expected number of rays
    expected_number_rays = int(np.round(expected_angle_span / angle_res, decimals=0))
    angle_dict.update(expected_number_rays=expected_number_rays)

    # 12. incomplete sweep, compare ray counts
    missing_rays = np.asarray(fdim.size < expected_number_rays)
    excess_rays = np.asarray(fdim.size > expected_number_rays)
    angle_dict.update(missing_rays=missing_rays, excess_rays=excess_rays)

    return angle_dict


def _trailing_zeros(da, digits=16, dim=0):
    """Calculate number of trailing zeros for input cast to int."""
    for i in range(digits):
        x = da.dropna(da.dims[dim]).astype(int).values % np.power(10, i)
        if not x.any():
            continue
        else:
            break
    return i - 1


def _ipol_time(da, dim0, a1gate=0, direction=1):
    """Interpolate/extrapolate missing time steps (NaT).

    Parameters
    ----------
    da : xarray.DataArray
        DataArray to interpolate/extrapolate missing timesteps.

    Returns
    -------
    da : xarray.DataArray
        DataArray with interpolated/extrapolated timesteps.
    """
    dtype = da.dtype
    idx = slice(None, None)

    # extract wanted section
    da_sel = da.isel({dim0: idx})

    # get sorting indices along first dimension
    sidx = da_sel[dim0].argsort()

    # special handling for wrap-around angles
    angles = da_sel[dim0].values.copy()
    # a1gate should normally only be set for PPI,
    if a1gate > 0:
        # create a boolean mask for the last a1gate indices
        mask = xr.DataArray(np.arange(angles.size) >= angles.size - a1gate, dims=dim0)
        # lazily add 360 to only the masked entries
        angles = angles + 360 * mask
    da_sel = da_sel.assign_coords({dim0: angles})

    # prepare azimuth array for interpolation
    angles = da_sel[dim0].diff(dim0).cumsum(dim0).pad({dim0: (1, 0)}, constant_values=0)
    da_sel = da_sel.assign_coords({dim0: angles * direction})

    # apply original order for interpolation, get angles
    angles = da_sel.sortby([sidx])[dim0]

    # drop NaT from selection for creation of interpolator
    da_sel = da_sel.dropna(dim0)

    # one time has no rate to interpolate with, it is used for all rays
    if da_sel.size == 1:
        return da.fillna(da_sel.values[0])

    # setup interpolator
    ipol = interpolate.interp1d(
        da_sel[dim0].values,
        da_sel.astype(int),
        fill_value="extrapolate",
        assume_sorted=False,
    )

    # floating point interpolation might introduce spurious digits
    # get least significant digit
    sig = np.power(10, _trailing_zeros(da_sel.time))

    # interpolate and round to the least significant digit
    data = np.rint(ipol(angles) / sig).astype(int) * sig

    # apply interpolated times into original DataArray without copying
    interpolated = xr.DataArray(data.astype(dtype), dims=da.dims, coords=da.coords)
    return da.where(da.notnull(), interpolated)


def ipol_time(ds, *, a1gate_idx=None, direction=None, **kwargs):
    """Interpolate/extrapolate missing time steps (NaT).

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to interpolate/extrapolate missing timesteps.

    Keyword Arguments
    -----------------
    a1gate_idx : int | None
        First measured gate. 0 assumed, if None.
    direction : int | None
        1: CW, -1: CCW, Clockwise assumed, if None.

    Returns
    -------
    ds : xarray.Dataset
        Dataset with interpolated/extrapolated timesteps. If only one ray has a
        time, all rays get that time.
    """
    # get first dim and sort to get common state
    dim0 = get_primary_angle(ds)
    ds = ds.sortby(dim0)

    # return early, if nothing to do
    if not np.isnan(ds.time).any():
        return ds

    if direction is None:
        # set clockwise, rotating in positive direction
        direction = 1

    time = ds.time.astype(int)
    # skip NaT (-9223372036854775808) for amin/amax calculation
    amin = time.where(time > -9223372036854775808).argmin(dim0, skipna=True).values
    amax = time.where(time > -9223372036854775808).argmax(dim0, skipna=True).values
    time = ds.time

    if a1gate_idx is None:
        # if times are not sorted ascending
        if amin > amax:
            # check if we have missing times between amax and amin
            # todo: align with start or end per keyword argument
            if (amin - amax) > 1:
                warnings.warn(
                    "Rays might miss on beginning and/or end of sweep. "
                    "`a1gate` information is needed to fully recover. "
                    "We'll assume sweep start at first valid ray."
                )
            # set a1gate to amin
            a1gate_idx = amin
        else:
            a1gate_idx = 0

    if a1gate_idx > 0:
        # roll first ray to 0-index, interpolate, roll-back
        time = time.roll({dim0: -a1gate_idx}, roll_coords=True)
        time = time.pipe(_ipol_time, dim0, a1gate=a1gate_idx, direction=direction)
        time = time.roll({dim0: a1gate_idx}, roll_coords=True)
    else:
        time = time.pipe(_ipol_time, dim0, direction=direction)

    ds_out = ds.assign({"time": ([dim0], time.values)})
    return ds_out.sortby(dim0)


@contextlib.contextmanager
def _get_data_file(file, file_or_filelike):
    if file_or_filelike == "filelike":
        _open = open
        if file[-3:] == ".gz":
            _open = gzip.open
        with _open(file, mode="r+b") as f:
            yield io.BytesIO(f.read())
    else:
        yield file


def rolling_dim(data, window):
    """Return array with rolling dimension of window-length added at the end."""
    shape = data.shape[:-1] + (data.shape[-1] - window + 1, window)
    strides = data.strides + (data.strides[-1],)
    return np.lib.stride_tricks.as_strided(data, shape=shape, strides=strides)


def get_ray_dim(obj):
    """Return the ray dimension (azimuth/elevation/time) of a radar object.

    Adapted from :func:`wradlib.util.dim0`.

    Parameters
    ----------
    obj : :class:`xarray:xarray.Dataset` or :class:`xarray:xarray.DataArray`

    Returns
    -------
    ray_dim : str or None
        ``azimuth`` or ``elevation`` if present, else ``time``. None if
        ``obj`` has no ``range`` dimension.

    Raises
    ------
    ValueError
        If ``obj`` has a ``range`` dimension, but no ray dimension, or both
        ``azimuth`` and ``elevation`` dimensions.
    """
    if "range" not in obj.dims:
        return None
    # fixed order, a set would make the result depend on string hashing
    ray_dims = [dim for dim in ["azimuth", "elevation"] if dim in obj.dims]
    if len(ray_dims) > 1:
        raise ValueError(
            f"Ambiguous ray dimension in {obj.dims!r}: "
            "both 'azimuth' and 'elevation' are present."
        )
    if ray_dims:
        return ray_dims[0]
    if "time" in obj.dims:
        return "time"
    raise ValueError(
        f"No CfRadial2/FM301 compliant dimension found in {obj.dims!r}. "
        "Expected one of 'azimuth', 'elevation' or 'time'."
    )


def is_sweep(obj, strict=False):
    """Check whether a Dataset holds a radar sweep.

    The check is based on the structure, not on names:

    - a ``range`` dimension and one ray dimension (``time``, ``azimuth`` or
      ``elevation``),
    - ``azimuth`` and ``elevation`` variables along the ray dimension,
    - at least one data variable with dimensions (ray, ``range``).

    With ``strict=True`` the mandatory sweep metadata variables are required,
    too (``sweep_number``, ``sweep_mode``, ``follow_mode``, ``prt_mode``,
    ``sweep_fixed_angle``, see FM301 Table 301-7a).
    Not all backends fill these yet (e.g. HPL and Metek), so their sweeps
    are only recognized with ``strict=False``.

    Parameters
    ----------
    obj : :class:`xarray:xarray.Dataset` or :class:`xarray:xarray.DataTree`
        Dataset or DataTree node to check.
    strict : bool, optional
        Also require the mandatory sweep metadata variables. Defaults to False.

    Returns
    -------
    sweep : bool
        True if ``obj`` holds a radar sweep.
    """
    if isinstance(obj, xr.DataTree):
        obj = obj.to_dataset()
    if not isinstance(obj, xr.Dataset) or "range" not in obj.dims:
        return False
    try:
        ray_dim = get_ray_dim(obj)
    except ValueError:
        return False
    for angle in ["azimuth", "elevation"]:
        if angle not in obj.variables or obj[angle].dims != (ray_dim,):
            return False
    if not any(set(var.dims) == {ray_dim, "range"} for var in obj.data_vars.values()):
        return False
    if strict:
        return required_sweep_metadata_vars.issubset(obj.variables)
    return True


def get_sweep_keys(dtree):
    """Return which nodes in the datatree contain sweep variables

    Parameters
    ----------
    dtree : xarray.DataTree
        Datatree to check for sweep_n keys

    Returns
    -------
    keys : list
        List of associated keys with sweep_n
    """

    sweep_group_keys = []
    for key in list(dtree.children):
        parts = key.split("_")
        try:
            # Try to set the second part of the tree key to an int
            int(parts[1])
            # Check for "sweep" in the first part of the key
            assert "sweep" in parts[0]
            sweep_group_keys.append(key)

        # This would fail with strings - ex. sweep_group_attrs
        except ValueError:
            pass

        # This would fail if "sweep" not in key - ex. radar_parameters
        except AssertionError:
            pass

    return sweep_group_keys


def apply_to_sweeps(dtree, func, *args, **kwargs):
    """
    Applies a given function to all sweep nodes in the radar volume.

    Parameters
    ----------
    dtree : xarray.DataTree
        The DataTree object representing the radar volume.
    func : function
        The function to apply to each sweep.
    *args : tuple
        Additional positional arguments to pass to the function.
    **kwargs : dict
        Additional keyword arguments to pass to the function.
        The ``inherit`` key, if present, is popped and forwarded to
        :py:meth:`xarray.DataTree.to_dataset` instead of *func*.
        Accepted values (see xarray docs for details):

        - ``True`` or ``"indexes"``: inherit only indexed coordinates.
        - ``"all_coords"``: inherit all coordinates, including
          non-index coordinates.
        - ``False``: only include coordinates defined at the sweep node.

        Defaults to ``"all_coords"`` for backward compatibility.

    Returns
    -------
    xarray.DataTree
        A new DataTree object with the function applied to all sweeps.
    """
    inherit = kwargs.pop("inherit", "all_coords")

    # Create a new tree dictionary
    tree = {"/": dtree.dataset}  # Start with the root Dataset

    # Add all nodes except the root
    tree.update({node.path: node.dataset for node in dtree.subtree if node.path != "/"})

    # Apply the function to all sweep nodes and update the tree dictionary
    tree.update(
        {
            node.path: func(
                dtree[node.path].to_dataset(inherit=inherit), *args, **kwargs
            )
            for node in dtree.match("sweep*").subtree
            if node.path.startswith("/sweep")
        }
    )

    # Return a new DataTree constructed from the modified tree dictionary
    return xr.DataTree.from_dict(tree)


def apply_to_volume(dtree, func, *args, **kwargs):
    """
    Alias for apply_to_sweeps.
    Applies a given function to all sweep nodes in the radar volume.

    Parameters
    ----------
    dtree : xarray.DataTree
        The DataTree object representing the radar volume.
    func : function
        The function to apply to each sweep.
    *args : tuple
        Additional positional arguments to pass to the function.
    **kwargs : dict
        Additional keyword arguments to pass to the function.

    Returns
    -------
    xarray.DataTree
        A new DataTree object with the function applied to all sweeps.
    """
    return apply_to_sweeps(dtree, func, *args, **kwargs)


def map_over_sweeps(func):
    """
    Decorator to apply a function only to sweep nodes in a DataTree.

    The function is applied to the sweep nodes (``sweep_*``), all other nodes are
    left unchanged.

    Parameters
    ----------
    func : callable
        A function that operates on an xarray Dataset. The function must accept a Dataset as its
        first argument and return a modified Dataset.

    Returns
    -------
    callable
        A function that can be applied to all sweep nodes in a DataTree.

    Examples
    --------
    >>> @map_over_sweeps
    >>> def calculate_rain_rate(ds, ref_field='DBZH'):
    >>>     # Function logic to calculate rain rate
    >>>     return ds
    """

    @functools.wraps(func)
    def _map_over_sweeps(*args, **kwargs):
        """Apply *func* to every sweep node, inheriting root coordinates."""
        dtree = args[0]
        extra_args = args[1:]
        return apply_to_sweeps(dtree, func, *extra_args, **kwargs)

    return _map_over_sweeps


def get_sweep_dataset_vars(sweep, non_standard=False):
    """
    Get the sweep dataset variables,
    i.e. variables with (time, range) dimensions.

    Parameters
    ----------
    sweep : xarray.Dataset
        radar sweep dataset following WMO conventions
    non_standard : boolean
        true to return also non-standard dataset variables

    Returns
    -------
    dataset_vars : list of strings
        dataset variables
    """

    dataset_vars = [x for x in sweep.data_vars if sweep[x].ndim == 2]

    if non_standard is False:
        dataset_vars = [x for x in dataset_vars if x in sweep_dataset_vars]

    return dataset_vars


def get_sweep_metadata_vars(sweep, optional=False):
    """Get the sweep metadata variables,
    i.e. variables without (time, range) dimensions.

    Parameters
    ----------
    sweep : xarray.Dataset
        radar sweep dataset following WMO conventions
    optional : boolean
        true to return also optional metadata

    Returns
    -------
    metadata_vars : dict
        Dictionary of DataArray objects corresponding to metadata variables
    """

    metadata_vars = [x for x in sweep.data_vars if sweep[x].ndim == 0]

    if optional is False:
        metadata_vars = [x for x in metadata_vars if x in required_sweep_metadata_vars]

    return metadata_vars


def select_sweep_dataset_vars(sweep, select, ancillary=False, optional_metadata=False):
    """Select sweep dataset variables while keeping metadata variables.

    Parameters
    ----------
    sweep : xarray.Dataset
        radar sweep dataset following WMO conventions
    select : list of strings
        dataset variables to be selected
    ancillary : boolean
        true to keep ancillary variables associated with dataset variables
    optional_metadata : boolean
        true to return optional metadata

    Returns
    -------
    sweep_out : str
        sweep with selected dataset variables
    """

    select = select.copy()
    if ancillary:
        add = []
        for v in select:
            if "ancillary_variables" in sweep[v].attrs:
                add.extend(sweep[v].attrs["ancillary_variables"])
        select.extend(add)

    metadata = get_sweep_metadata_vars(sweep, optional=optional_metadata)
    select = select + metadata

    sweep_out = sweep[select]

    return sweep_out


def _range_res(sweep):
    """Current gate spacing of *sweep*."""
    return float(sweep.range.values[1] - sweep.range.values[0])


def _angle_res(sweep):
    """Current angle resolution of *sweep*."""
    values = sweep[get_primary_angle(sweep)].values
    return float(abs(values[1] - values[0]))


#: tolerance for float32 coordinates: ~8x their 1.2e-7 relative error
_F32_TOL = 1e-6


def _same(a, b):
    """True when *a* matches *b* within float32 rounding."""
    return np.shape(a) == np.shape(b) and np.allclose(
        a, b, rtol=_F32_TOL, atol=_F32_TOL
    )


def _resample_factors(values, scale, step, keep_start=True):
    """Integer factor to average over and target grid for *values*.

    At most half of *values* is averaged; the grid starts at the first
    block centre (keep_start) or at ``scale/2, 3*scale/2, ...``.
    """
    if scale is None:
        return None, None
    if not scale > 0:
        raise ValueError(f"target resolution must be positive, got {scale}")
    values = np.asarray(values, dtype="float64")  # input may be float32
    factor = max(round(scale / step), 1)  # nearest integer, at least one
    factor = min(factor, max(values.size // 2, 1))  # keep two blocks
    lo, hi = values.min(), values.max()
    if keep_start:
        first = lo + (factor - 1) * step / 2  # first block centre
    else:
        # first centre at or after the first value, snapping within _F32_TOL
        x = (lo - scale / 2) / scale
        first = np.ceil(x - _F32_TOL * (1.0 + abs(x))) * scale + scale / 2
    # the arange stop is exclusive: 1e-9 of a step keeps a centre at hi
    grid = np.arange(min(first, hi), hi + scale * 1e-9, scale)
    return factor, grid


#: reflectivity moments, block-averaged in linear space
_db_vars = frozenset({"DBZH", "DBZV", "DBTH", "DBTV", "DBZ"})

#: reflectivity moments accepted by resample_coord
_refl_vars = _db_vars | frozenset({"ZH", "ZV", "TH", "TV"})


def resample_coord(sweep, angle_res=None, range_res=None, keep_start=True):
    """Resample the angle and range coordinates of a reflectivity sweep
    onto a coarser grid.

    Range is resampled first, then azimuth/elevation; both dimensions are
    averaged over an integer number of gates or samples and interpolated
    onto the target grid, the dB forms in linear space. The input sweep is
    left unchanged and the packing of the input is kept.

    Parameters
    ----------
    sweep : xarray.Dataset
        Radar sweep dataset following WMO conventions
        (nominal angles and gate spacing are expected),
        with at least two gates and two azimuth/elevation samples
        and reflectivity moments only.

    angle_res : float, optional
        Target azimuth (PPI) or elevation (RHI) resolution in degrees,
        positive, rounded to the nearest multiple of the current resolution
        when averaging.

    range_res : float, optional
        Target gate spacing in meters, positive, rounded to the nearest
        multiple of the current gate spacing when averaging.

    keep_start : bool
        Target grid from the first block centre of the sweep, otherwise
        from the origin.

    Returns
    -------
    sweep_out : xarray.Dataset
        Resampled sweep with the metadata variables of *sweep* unchanged.

    Raises
    ------
    ValueError
        If a resolution is not positive or if the sweep holds a moment
        other than reflectivity.

    Notes
    -----
    Incomplete last blocks are dropped (``boundary="trim"``) and the
    extrapolated ends are clipped to the measured values. Coordinates which
    already match the target grid are kept as they are.
    """
    moments = get_sweep_dataset_vars(sweep, non_standard=True)
    extra = set(moments) - _refl_vars
    if extra:
        raise ValueError(
            "only standard reflectivity variables are supported "
            f"({sorted(_refl_vars)}), got {sorted(extra)}; select one with "
            "select_sweep_dataset_vars(sweep, ['DBZH'])"
        )

    ray_dim = get_primary_angle(sweep)
    angle_step = _angle_res(sweep)
    range_step = _range_res(sweep)
    # an unchanged resolution counts as None
    if angle_res is not None and _same(angle_res, angle_step):
        angle_res = None
    if range_res is not None and _same(range_res, range_step):
        range_res = None

    nrange, target_range = _resample_factors(
        sweep.range.values, range_res, range_step, keep_start
    )
    nray, target_ray = _resample_factors(
        sweep[ray_dim].values, angle_res, angle_step, keep_start
    )
    if nrange is None and nray is None:
        return sweep

    sweep_new = []
    for var in moments:
        sweep_var_ds = sweep[[var]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if var in _db_vars:
                sweep_var_ds[var] = 10 ** (sweep_var_ds[var] / 10)

            # range first, then azimuth/elevation
            if nrange is not None and nrange > 1:
                sweep_var_ds = sweep_var_ds.coarsen(
                    {"range": nrange}, boundary="trim"
                ).mean()
            limits = float(sweep_var_ds[var].min()), float(sweep_var_ds[var].max())
            if nrange is not None and not _same(
                target_range, sweep_var_ds.range.values
            ):
                sweep_var_ds = sweep_var_ds.interp(
                    range=target_range,
                    method="linear",
                    kwargs={"fill_value": "extrapolate"},
                )
            if nray is not None and nray > 1:
                sweep_var_ds = sweep_var_ds.coarsen(
                    {ray_dim: nray}, boundary="trim"
                ).mean()
            if nray is not None and not _same(target_ray, sweep_var_ds[ray_dim].values):
                sweep_var_ds = sweep_var_ds.interp(
                    {ray_dim: target_ray},
                    method="linear",
                    kwargs={"fill_value": "extrapolate"},
                )
            # clip to the measured values
            sweep_var_ds[var] = sweep_var_ds[var].clip(*limits)
            if var in _db_vars:
                sweep_var_ds[var] = 10 * np.log10(sweep_var_ds[var])
        # keep the input dtype
        if np.issubdtype(sweep[var].dtype, np.floating):
            sweep_var_ds[var] = sweep_var_ds[var].astype(sweep[var].dtype)
        sweep_var_ds[var].attrs = sweep[var].attrs
        # keep the packing of the input, drop the keys of the old grid
        enc = dict(sweep[var].encoding)
        for key in (
            "chunksizes",
            "preferred_chunks",
            "original_shape",
            "source",
            "group",
        ):
            enc.pop(key, None)
        sweep_var_ds[var].encoding = enc
        sweep_new.append(sweep_var_ds)

    sweep_new = xr.merge(sweep_new, compat="override")

    for var in get_sweep_metadata_vars(sweep, optional=True):
        sweep_new[var] = sweep[var]

    return sweep_new


def round_datetime64_to_second(dt):
    """
    Round numpy.datetime64 to nearest second (ties go up).
    """
    # Convert to integer nanoseconds since epoch
    ns = dt.astype("datetime64[ns]").astype("int64")
    one_sec = 1_000_000_000
    # Add half a second, then floor-divide to get true rounding
    ns_rounded = ((ns + one_sec // 2) // one_sec) * one_sec
    # Construct back from epoch + timedelta
    return np.datetime64(0, "ns") + np.timedelta64(ns_rounded, "ns")


def format_zulu(dt):
    """
    Round to nearest second and format as ISO 8601 with 'Z' (UTC).
    """
    rounded = round_datetime64_to_second(dt).astype("datetime64[s]")
    return str(rounded) + "Z"


def _time_bound(bound):
    """Time bound of create_volume as naive UTC."""
    ts = pd.to_datetime(bound)
    return ts.tz_convert(None) if ts.tzinfo else ts


_METADATA_GROUPS = (
    "radar_parameters",
    "radar_calibration",
    "georeferencing_correction",
)


def _volume_metadata_groups(trees):
    """Metadata groups of ``trees`` for a volume of their sweeps (#549).

    A group is kept if every tree has it. A value which differs between the trees
    is left out of the group with a warning, like the readers do for the sweeps of
    one file; a group which is missing in some trees is left out with a warning.
    """
    groups = {}
    for name in _METADATA_GROUPS:
        found = [dt[name].dataset for dt in trees if name in dt.children]
        if not found:
            continue
        if len(found) < len(trees):
            warnings.warn(
                f"xradar: {name} is missing in {len(trees) - len(found)} of "
                f"{len(trees)} trees and is left out of the volume.",
                UserWarning,
                stacklevel=3,
            )
            continue
        names = list(dict.fromkeys(v for ds in found for v in ds.variables))
        keep, differing = {}, []
        for var in names:
            values = [ds[var] for ds in found if var in ds.variables]
            first = values[0]
            same = len(values) == len(found) and all(
                v.dims == first.dims
                and v.shape == first.shape
                and _same_values(v.values, first.values)
                for v in values[1:]
            )
            if same:
                keep[var] = first
            else:
                differing.append(var)
        if differing:
            warnings.warn(
                f"xradar: {name} values differ between the trees "
                f"({', '.join(differing)}) and are left out of the volume.",
                UserWarning,
                stacklevel=3,
            )
        groups[name] = xr.Dataset(keep, attrs=found[0].attrs)
    return groups


def _same_values(a, b):
    try:
        return bool(np.array_equal(a, b, equal_nan=True))
    except TypeError:  # strings: isnan is not defined
        return bool(np.array_equal(a, b))


def create_volume(
    sweeps,
    time_coverage_start=None,
    time_coverage_end=None,
    min_angle=None,
    max_angle=None,
    volume_number=0,
):
    """
    Combine sweeps into a single stacked radar volume with optional time and angle filtering.

    Parameters
    ----------
    sweeps : list of xarray.DataTree
        Trees whose ``sweep_N`` groups are combined, the root metadata is
        taken from the first one.
    time_coverage_start : str, numpy.datetime64 or datetime.datetime, optional
        Keep sweeps which start at or after this time. Naive values are UTC,
        aware values are converted to UTC, str is ISO 8601.
    time_coverage_end : str, numpy.datetime64 or datetime.datetime, optional
        Keep sweeps which end at or before this time, as ``time_coverage_start``.
    min_angle : float, optional
        Keep sweeps with a fixed angle of at least this value in degrees.
    max_angle : float, optional
        Keep sweeps with a fixed angle of at most this value in degrees.
    volume_number : int, optional
        Stored as ``volume_number`` attribute of the root, defaults to 0.

    Returns
    -------
    volume : xarray.DataTree
        Root and the kept sweeps as ``sweep_0``, ``sweep_1``, ... sorted by
        start time. The metadata groups ``radar_parameters``,
        ``radar_calibration`` and ``georeferencing_correction`` are kept if all
        trees have them, with the values they agree about; the others are
        left out with a warning.
    """

    # Step 1: Extract (ds, time, angle) tuples
    sweep_entries = []
    for dt in sweeps:
        for key in get_sweep_keys(dt):
            ds = xr.decode_cf(dt[key].dataset)
            time = ds["time"].values.astype("datetime64[ns]")
            mask = time != np.datetime64("NaT", "ns")
            time = time[mask]
            t0 = time.min()
            t1 = time.max()
            angle = float(ds["sweep_fixed_angle"].item())
            sweep_entries.append((ds, t0, t1, angle))

    # Step 2: Filter by time
    if time_coverage_start is not None:
        t_start = _time_bound(time_coverage_start)
        sweep_entries = [e for e in sweep_entries if e[1] >= t_start.to_datetime64()]
    if time_coverage_end is not None:
        t_end = _time_bound(time_coverage_end)
        sweep_entries = [e for e in sweep_entries if e[2] <= t_end.to_datetime64()]

    # Step 3: Filter by angle
    if min_angle is not None:
        sweep_entries = [entry for entry in sweep_entries if entry[3] >= min_angle]
    if max_angle is not None:
        sweep_entries = [entry for entry in sweep_entries if entry[3] <= max_angle]

    if not sweep_entries:
        raise ValueError("No sweeps remain after filtering.")

    # Step 4: Sort by time
    sweep_entries.sort(key=lambda x: x[1])

    # Step 5: Prepare root metadata
    root_ds = sweeps[0].dataset.copy()
    root_ds = root_ds.drop_vars(
        ["sweep_group_name", "sweep_fixed_angle"], errors="ignore"
    )

    root_ds["sweep_group_name"] = xr.DataArray(
        np.array([f"sweep_{i}" for i in range(len(sweep_entries))]),
        dims="sweep",
    )
    root_ds["sweep_fixed_angle"] = xr.DataArray(
        [angle for _, _, _, angle in sweep_entries], dims="sweep"
    )

    # Step 6: Assign time coverage
    if time_coverage_start is None:
        root_ds["time_coverage_start"] = format_zulu(sweep_entries[0][1])
    else:
        root_ds["time_coverage_start"] = t_start.strftime("%Y-%m-%dT%H:%M:%SZ")
    if time_coverage_end is None:
        root_ds["time_coverage_end"] = format_zulu(sweep_entries[-1][2])
    else:
        root_ds["time_coverage_end"] = t_end.strftime("%Y-%m-%dT%H:%M:%SZ")

    root_ds.attrs["volume_number"] = volume_number

    # Step 7: Assemble final tree
    volume = xr.DataTree(root_ds, name="root")
    for i, (ds, _, _, _) in enumerate(sweep_entries):
        volume[f"sweep_{i}"] = xr.DataTree(ds.copy())
    for name, group in _volume_metadata_groups(sweeps).items():
        volume[name] = xr.DataTree(group)

    return volume
