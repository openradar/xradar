#!/usr/bin/env python
# Copyright (c) 2023-2024, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""
CfRadial1 Output
================

This sub-module contains the writer for export of CfRadial1-based radar
data.

Example::

    import xradar as xd
    xd.io.to_cfradial1(dtree, filename, calibs=True)

.. autosummary::
   :nosignatures:
   :toctree: generated/

   {}
"""

__all__ = [
    "to_cfradial1",
]

__doc__ = __doc__.format("\n   ".join(__all__))

import warnings
from importlib.metadata import version

import numpy as np
import xarray as xr

from ...model import (
    ELEVATION_SWEEP_MODES,
    georeferencing_correction_subgroup,
    radar_calibration_subgroup,
    radar_parameters_subgroup,
)

#: Per-sweep metadata variables that CfRadial1 stores as scalars (one value
#: per sweep) rather than along a ray dimension.
SWEEP_METADATA_VARS = (
    "sweep_number",
    "sweep_mode",
    "polarization_mode",
    "prt_mode",
    "follow_mode",
    "sweep_fixed_angle",
    "sweep_start_ray_index",
    "sweep_end_ray_index",
)

#: Subset of :data:`SWEEP_METADATA_VARS` gathered into the ``sweep``-indexed
#: info dataset; the ray-index variables are computed separately.
SWEEP_INFO_VARS = (
    "sweep_number",
    "sweep_mode",
    "polarization_mode",
    "prt_mode",
    "follow_mode",
    "sweep_fixed_angle",
)


#: variables of the ragged ``n_points`` layout, not valid in the padded export
RAGGED_LAYOUT_VARS = ["ray_n_gates", "ray_start_index"]


def _first_valid_scalar(data_array):
    """Collapse a metadata variable to its first non-missing scalar value."""
    if data_array.ndim == 0:
        if data_array.notnull().item():
            return data_array.to_numpy()[()]
        return np.nan

    flat = data_array.stack(_flat=data_array.dims)
    valid = flat.where(flat.notnull(), drop=True)
    if valid.size:
        return valid.isel(_flat=0).to_numpy()[()]
    return np.nan


def _normalize_sweep_metadata(sweep_ds):
    """Restore sweep metadata variables to scalar form before CfRadial1 export."""
    sweep_ds = sweep_ds.copy()
    for name in SWEEP_METADATA_VARS:
        if name not in sweep_ds:
            continue
        if sweep_ds[name].ndim == 0:
            continue
        sweep_ds[name] = xr.DataArray(
            _first_valid_scalar(sweep_ds[name]),
            attrs=sweep_ds[name].attrs,
        )

    return sweep_ds


def _is_none_placeholder(value):
    """Return True for the ``"None"`` placeholders some readers fill in."""
    return value is None or (isinstance(value, str) and value == "None")


def _encode_string_variables(ds):
    """Encode unicode/object string variables as fixed-width bytes (char arrays)."""
    for name, var in ds.variables.items():
        if var.dtype.kind == "U" or (
            var.dtype.kind == "O"
            and all(isinstance(v, str) for v in np.ravel(var.values))
        ):
            # explicit bytes: xarray's S1 encoding of unicode adds
            # _Encoding, which Py-ART cannot read
            ds[name] = ds[name].str.encode("utf-8")
            ds[name].encoding.pop("dtype", None)
    return ds


def _encode_bool_attrs(ds):
    """Replace boolean attributes (global and per variable) by "true"/"false"."""

    def _encode(attrs):
        return {
            k: (str(bool(v)).lower() if isinstance(v, (bool, np.bool_)) else v)
            for k, v in attrs.items()
        }

    ds.attrs = _encode(ds.attrs)
    for var in ds.variables.values():
        var.attrs = _encode(var.attrs)
    return ds


def _sweep_group_names(dtree):
    """Return the names of the sweep groups in a radar ``DataTree``."""
    return [name for name in dtree.groups if "sweep" in name]


#: calibration values of GAMIC files which are no CfRadial 2.1 names: the noise
#: power is in dB (not the dBm noise source power) and ``rx_loss_h``/``rx_loss_v``
#: are the receiver loss path of the horizontal/vertical plane in dB (GAMIC
#: documentation). They are written without the ``r_calib_`` prefix, which
#: would make them look like CfRadial names (#555)
VENDOR_CALIBRATION_NAMES = {"noise_power_h", "noise_power_v", "rx_loss_h", "rx_loss_v"}

#: CfRadial2.1 calibration names, as read by xradar (the ones that get the
#: ``r_calib_`` prefix on export, other names are written back unchanged)
CALIBRATION_NAMES = {
    v or k for k, v in radar_calibration_subgroup.items()
} - VENDOR_CALIBRATION_NAMES

#: CfRadial version written by the exporter (#388)
CFRADIAL1_VERSION = "1.4"

#: instrument_parameters sub-convention variables (CfRadial 1.4, Section 5.1)
INSTRUMENT_PARAMETERS = {
    "frequency",
    "follow_mode",
    "pulse_width",
    "prt_mode",
    "prt",
    "prt_ratio",
    "polarization_mode",
    "nyquist_velocity",
    "unambiguous_range",
    "n_samples",
    "rx_range_resolution",
    "prt_sequence",
    "polarization_sequence",
    "radar_measured_sky_noise",
    "radar_measured_cold_noise",
    "radar_measured_hot_noise",
}

#: radar_parameters sub-convention variables (CfRadial 1.4, Section 5.2),
#: including the CfRadial1 aliases xradar reads
RADAR_PARAMETERS = set(radar_parameters_subgroup) | {
    "radar_measured_transmit_power_h",
    "radar_measured_transmit_power_v",
}

#: geometry_correction sub-convention variables (CfRadial 1.4, Section 5.7),
#: including the CfRadial2.1 names xradar uses internally
GEOMETRY_CORRECTION = set(georeferencing_correction_subgroup)

#: sub-conventions (CfRadial 1.4, Section 3), in the order they are listed in
#: ``Conventions``
SUB_CONVENTIONS = [
    "instrument_parameters",
    "radar_parameters",
    "lidar_parameters",
    "radar_calibration",
    "lidar_calibration",
    "platform_velocity",
    "geometry_correction",
]


def _meta_group(name):
    """Return the CfRadial1 sub-convention (``meta_group``) of a variable."""
    if name in INSTRUMENT_PARAMETERS:
        return "instrument_parameters"
    if name in GEOMETRY_CORRECTION:
        return "geometry_correction"
    if name.startswith("r_calib_"):
        return "radar_calibration"
    if name in RADAR_PARAMETERS:
        return "radar_parameters"
    return None


def _add_meta_groups(ds):
    """Tag sub-convention variables with ``meta_group``, return the groups used."""
    groups = set()
    # coordinates too, e.g. frequency
    for name, var in ds.variables.items():
        # the specification decides for known variables, otherwise keep a
        # meta_group from the source (e.g. Radx) if it names a sub-convention
        group = _meta_group(name) or var.attrs.get("meta_group")
        # radar_calibration needs the r_calib dimension (Section 5.4.1), so
        # r_calib_index alone does not make a radar_calibration sub-convention
        if group == "radar_calibration" and "r_calib" not in ds.dims:
            var.attrs.pop("meta_group", None)
            continue
        if group in SUB_CONVENTIONS:
            var.attrs["meta_group"] = group
            groups.add(group)
    return [group for group in SUB_CONVENTIONS if group in groups]


def _map_radar_calibration(calib_ds):
    """
    Map calibration parameters to the CfRadial1 ``r_calib_*`` layout.

    Parameters
    ----------
    calib_ds: xarray.Dataset
        Calibration parameters dataset.

    Returns
    -------
    xarray.Dataset
        New dataset with each variable renamed to ``r_calib_<var>`` and a
        leading ``r_calib`` dimension.
    """
    renamed_vars = {}
    for name in calib_ds.data_vars:
        data_array = calib_ds[name]
        # unknown names were kept as they are on read, write them back unchanged
        if name in CALIBRATION_NAMES:
            cf1_name = "r_calib_" + name
        else:
            cf1_name = name
        renamed_vars[cf1_name] = xr.DataArray(
            data=data_array.data[np.newaxis, ...],
            dims=["r_calib"] + list(data_array.dims),
            coords={"r_calib": [0]},
            attrs=data_array.attrs,
        )
    radar_calib = xr.Dataset(renamed_vars)
    return radar_calib.drop_vars("r_calib", errors="ignore")


def _extract_root_dataset(dtree):
    """
    Extract the root (volume-level) dataset from a radar ``DataTree``.

    Parameters
    ----------
    dtree: xarray.DataTree
        Radar xarray.DataTree.

    Returns
    -------
    xarray.Dataset
        The root dataset with ``sweep_group_name`` dropped and
        ``sweep_fixed_angle`` renamed to ``fixed_angle`` if present.
    """
    root_ds = dtree.root.to_dataset()
    root_ds = root_ds.drop_vars("sweep_group_name", errors="ignore")

    if "sweep_fixed_angle" in root_ds:
        root_ds = root_ds.rename({"sweep_fixed_angle": "fixed_angle"})

    return root_ds


RANGE_GEOMETRIES = ("common", "per_sweep")


def _check_range_geometry_option(range_geometry):
    if range_geometry not in RANGE_GEOMETRIES:
        raise ValueError(
            f"`range_geometry` must be one of {RANGE_GEOMETRIES}, "
            f"got {range_geometry!r}."
        )


def _per_sweep_range(ranges, attrs):
    """Make the 2-D ``range(sweep, range)`` of CfRadial 1.4 (Section 2.5).

    Every sweep keeps its own gate geometry. Sweeps with fewer gates than the
    longest one continue their regular grid, so ``range`` increases in all
    gates (the measurements of those gates are NaN). The first gate and the gate
    spacing of each sweep are in the attributes ``meters_to_center_of_first_gate``
    and ``meters_between_gates``.
    """
    ngates = max(rng.size for rng in ranges)
    dtype = np.result_type(*ranges)
    first = np.array([rng[0] for rng in ranges], dtype=dtype)
    spacing = np.array(
        [np.median(np.diff(rng)) if rng.size > 1 else np.nan for rng in ranges],
        dtype=dtype,
    )
    values = np.empty((len(ranges), ngates), dtype=dtype)
    for i, rng in enumerate(ranges):
        values[i, : rng.size] = rng
        values[i, rng.size :] = rng[-1] + spacing[i] * np.arange(
            1, ngates - rng.size + 1
        )
    attrs = {
        **attrs,
        "meters_to_center_of_first_gate": first,
        "meters_between_gates": spacing,
    }
    return xr.DataArray(values, dims=("sweep", "range"), attrs=attrs)


def _combine_sweeps(dtree, dim0=None, range_geometry="common"):
    """
    Combine all sweep groups into a single ray-indexed CfRadial1 dataset.

    Parameters
    ----------
    dtree: xarray.DataTree
        Radar xarray.DataTree.
    dim0: str, optional
        Either ``azimuth`` or ``elevation``. Inferred per sweep from the
        sweep mode when not provided.
    range_geometry: {"common", "per_sweep"}, optional
        ``"common"`` (default) needs the same first gate and gate spacing in all
        sweeps, ``"per_sweep"`` keeps different geometries in a 2-D
        ``range(sweep, range)``.

    Returns
    -------
    xarray.Dataset
        Dataset with all sweeps concatenated along ``time``, merged with the
        per-sweep and volume-level metadata.
    """
    sweep_info = _collect_sweep_metadata(dtree)
    root_ds = _extract_root_dataset(dtree)
    if "fixed_angle" in root_ds:
        root_ds = root_ds.drop_vars("fixed_angle")

    sweep_datasets = []
    for group_name in _sweep_group_names(dtree):
        sweep_ds = _normalize_sweep_metadata(
            dtree[group_name].to_dataset(inherit="all_coords")
        )

        # handling first dimension, per sweep: PPI and RHI sweeps can be mixed
        ray_dim = dim0
        if ray_dim is None:
            ray_dim = (
                "elevation"
                if str(sweep_ds.sweep_mode.load().values) in ELEVATION_SWEEP_MODES
                else "azimuth"
            )
            if ray_dim not in sweep_ds.dims:
                # e.g. a tree saved before manual_rhi had elevation as ray dimension
                other = "azimuth" if ray_dim == "elevation" else "elevation"
                ray_dim = other if other in sweep_ds.dims else "time"
                assert ray_dim in sweep_ds.dims

        # swap dims, if needed
        if ray_dim != "time" and ray_dim in sweep_ds.dims:
            sweep_ds = sweep_ds.swap_dims({ray_dim: "time"})

        # sort in any case
        sweep_ds = sweep_ds.sortby("time")

        sweep_ds = sweep_ds.drop_vars(["x", "y", "z"], errors="ignore")

        # Strip per-sweep attrs that may vary across sweeps (e.g.
        # NEXRAD ICD waveform_type, super_resolution) to avoid
        # merge conflicts in xr.concat below.
        sweep_ds.attrs = {}

        sweep_datasets.append(sweep_ds)

    # CfRadial1 holds one range coordinate for the whole volume, so all sweeps
    # must share the gate geometry (they may differ in number of gates), unless
    # the range is written per sweep
    _check_range_geometry_option(range_geometry)
    longest = max((ds.range.values for ds in sweep_datasets), key=len)
    differs = any(
        not np.allclose(ds.range.values, longest[: ds.sizes["range"]])
        for ds in sweep_datasets
    )
    per_sweep_ranges = None
    if differs and range_geometry == "per_sweep":
        # gates are joined by position, the 2-D range is made below
        per_sweep_ranges = [ds.range.values for ds in sweep_datasets]
        range_attrs = dict(sweep_datasets[0].range.attrs)
        sweep_datasets = [
            ds.assign_coords(range=("range", np.arange(ds.sizes["range"])))
            for ds in sweep_datasets
        ]
    elif differs:
        raise xr.MergeError(
            "CfRadial1 export requires the same range gate geometry "
            "(first gate and gate spacing) in all sweeps. Use "
            '`range_geometry="per_sweep"` to write the range of every sweep '
            "(CfRadial 1.4 Section 2.5; not every reader supports it), or reindex "
            "the sweeps onto one range with `xradar.util.reindex_range` (or "
            "`reindex_coord=dict(range=dict(...))` when opening), but that takes "
            "the nearest gate without averaging: gates are dropped or repeated, "
            "and gates farther than half a gate spacing from the new grid are "
            "filled with NaN."
        )
    else:
        # snap onto one range coordinate, the outer join below is exact
        sweep_datasets = [
            ds.assign_coords(range=ds.range.copy(data=longest[: ds.sizes["range"]]))
            for ds in sweep_datasets
        ]

    # concatenate positionally along time in sweep order (matching
    # sweep_start/end_ray_index), rays with identical timestamps must not be
    # merged by aligning on time values (#415); range is outer-joined
    # (a single sweep stays as it is: concat would broadcast its scalars).
    # Attributes that differ between sweeps (e.g. a1gate of the azimuth, the
    # time units) are dropped.
    if len(sweep_datasets) == 1:
        combined = sweep_datasets[0]
    else:
        combined = xr.concat(
            sweep_datasets,
            dim="time",
            data_vars="all",
            coords="minimal",
            compat="no_conflicts",
            join="outer",
            combine_attrs="drop_conflicts",
        )

    # concat keeps the encoding of the first sweep. Packing (integer dtype with
    # scale_factor/add_offset) is only valid for the data it was made for:
    # - sweeps packed differently (e.g. ODIM, scale and offset per sweep) would
    #   be clipped or shifted with the packing of the first sweep
    # - packed moments without a _FillValue would write the NaN padding of
    #   shorter sweeps as valid data
    packing = ("dtype", "scale_factor", "add_offset", "_FillValue")
    padded = any(ds.sizes["range"] < longest.size for ds in sweep_datasets)
    for name, var in combined.variables.items():
        encodings = {
            tuple(str(ds.variables[name].encoding.get(key)) for key in packing)
            for ds in sweep_datasets
            if name in ds.variables
        }
        differs = len(encodings) > 1
        unfilled = padded and "range" in var.dims and "_FillValue" not in var.encoding
        if differs or unfilled:
            for key in packing[:3] + (("_FillValue",) if differs else ()):
                var.encoding.pop(key, None)

    # These are re-added from ``sweep_info`` below with a ``sweep`` dimension.
    # (sweep_group_name is no CfRadial1 variable, e.g. the HPL reader has it in
    # every sweep and the written file could not be read again)
    combined = combined.drop_vars(
        [*SWEEP_INFO_VARS, "sweep_group_name"], errors="ignore"
    )

    georef_coords = ["latitude", "longitude", "altitude", "spatial_ref", "crs_wkt"]
    combined = combined.drop_vars(georef_coords, errors="ignore")

    combined.update(sweep_info)
    if per_sweep_ranges is not None:
        combined = combined.drop_vars("range")
        combined["range"] = _per_sweep_range(per_sweep_ranges, range_attrs)
    combined.update(calculate_sweep_indices(dtree, combined))
    combined = combined.reset_coords(["elevation", "azimuth"])
    combined.update(root_ds)
    return combined


def _collect_sweep_metadata(dtree):
    """
    Collect per-sweep metadata variables into a ``sweep``-indexed dataset.

    Parameters
    ----------
    dtree: xarray.DataTree
        Radar xarray.DataTree.

    Returns
    -------
    xarray.Dataset
        Dataset with one value per sweep for each metadata variable.
    """
    sweep_info = xr.Dataset()
    sweep_groups = _sweep_group_names(dtree)

    for var_name in SWEEP_INFO_VARS:
        values = [
            (
                np.asarray([_first_valid_scalar(dtree[group][var_name])])
                if var_name in dtree[group]
                else np.array([np.nan])
            )
            for group in sweep_groups
        ]

        merged_attrs = {}
        for group in sweep_groups:
            if var_name in dtree[group]:
                merged_attrs.update(dtree[group][var_name].attrs)

        var_data = np.concatenate(values) if values else np.array([np.nan])
        sweep_info[var_name] = xr.DataArray(
            var_data, dims=("sweep",), attrs=merged_attrs
        )

    return sweep_info.rename({"sweep_fixed_angle": "fixed_angle"})


def calculate_sweep_indices(dtree, dataset=None):
    """
    Calculate sweep start and end ray indices for elevation
    values in a radar dataset.

    Parameters
    ----------
    dtree: xarray.DataTree
        Radar xarray.DataTree containing elevation values for different sweep groups.
    dataset: xarray.Dataset, optional
        An optional dataset to which the calculated indices will be added.
        If None, a new dataset will be created.

    Returns:
    xarray.Dataset
        Dataset with sweep start and end ray indices.
    """
    if dataset is None:
        dataset = xr.Dataset()

    sweep_start_ray_index = []
    sweep_end_ray_index = []
    cumulative_size = 0

    for group_name in _sweep_group_names(dtree):
        try:
            ele_size = dtree[group_name].elevation.size
        except AttributeError:
            warnings.warn(
                f"Sweep group '{group_name}' has no 'elevation' coordinate; "
                "skipping its ray-index calculation.",
                stacklevel=2,
            )
            continue
        sweep_start_ray_index.append(cumulative_size)
        sweep_end_ray_index.append(cumulative_size + ele_size - 1)
        cumulative_size += ele_size

    dataset["sweep_start_ray_index"] = xr.DataArray(
        sweep_start_ray_index,
        dims=("sweep",),
        attrs={"standard_name": "index_of_first_ray_in_sweep"},
    )

    dataset["sweep_end_ray_index"] = xr.DataArray(
        sweep_end_ray_index,
        dims=("sweep",),
        attrs={"standard_name": "index_of_last_ray_in_sweep"},
    )

    return dataset


def _build_cfradial1_dataset(dtree, calibs=True, range_geometry="common"):
    """
    Build a single CfRadial1 ``Dataset`` from a radar ``DataTree``.

    This assembles the sweep variables, calibration, radar parameters and
    georeferencing correction, and sets the CfRadial1 global attributes.
    It is shared by :func:`to_cfradial1` (which writes to a file) and by
    :func:`xradar.transform.to_cfradial1` (which returns the dataset).

    Parameters
    ----------
    dtree: xarray.DataTree
        Radar xarray.DataTree object.
    calibs: bool, optional
        Whether to include calibration parameters.
    range_geometry: {"common", "per_sweep"}, optional
        See :func:`to_cfradial1`.

    Returns
    -------
    xarray.Dataset
        The assembled CfRadial1 dataset.
    """
    if dtree is None:
        raise ValueError("`dtree` must be a radar xarray.DataTree, not None.")

    cfradial1_ds = _combine_sweeps(dtree, range_geometry=range_geometry)

    # Sweeps are written padded to (time, range). Index variables of the
    # ragged n_points layout would contradict that and make readers try to
    # unpack n_points, which isn't written (#416).
    cfradial1_ds = cfradial1_ds.drop_vars(RAGGED_LAYOUT_VARS, errors="ignore")

    # The optional groups of data read from a file hold copies of latitude,
    # longitude and altitude (own or inherited from the root). They are in the
    # dataset from the root already, merging them raised a MergeError for data
    # read with ``optional_groups=True`` from a written CfRadial1 file.
    station = ["latitude", "longitude", "altitude"]

    # Handle calibration parameters
    if calibs and "radar_calibration" in dtree:
        calib_ds = _map_radar_calibration(
            dtree["radar_calibration"].to_dataset(inherit=False)
        )
        cfradial1_ds.update(calib_ds.drop_vars(station, errors="ignore"))

    # Add additional parameters if they exist in dtree
    if "radar_parameters" in dtree:
        radar_params = dtree["radar_parameters"].to_dataset(inherit=False)
        cfradial1_ds.update(
            radar_params.drop_vars(station, errors="ignore").reset_coords()
        )

    if "georeferencing_correction" in dtree:
        radar_georef = dtree["georeferencing_correction"].to_dataset(inherit=False)
        cfradial1_ds.update(
            radar_georef.drop_vars(station, errors="ignore").reset_coords()
        )

    # CfRadial1 stores strings as char arrays; unicode/object strings would be
    # written as NC_STRING, which e.g. Py-ART can't read (#417)
    cfradial1_ds = _encode_string_variables(cfradial1_ds)

    # Update global attributes, skipping "None" placeholders
    cfradial1_ds.attrs = {
        k: v for k, v in dtree.attrs.items() if not _is_none_placeholder(v)
    }
    # netCDF attributes can't be bool, CfRadial uses "true"/"false" (#418)
    cfradial1_ds = _encode_bool_attrs(cfradial1_ds)
    # CfRadial 1.4 (Section 4.1): "Cf/Radial" plus the sub-conventions used,
    # whose variables carry a ``meta_group`` attribute (Section 5) (#388)
    sub_conventions = _add_meta_groups(cfradial1_ds)
    cfradial1_ds.attrs["Conventions"] = " ".join(["Cf/Radial", *sub_conventions])
    cfradial1_ds.attrs["version"] = CFRADIAL1_VERSION
    if "n_gates_vary" in cfradial1_ds.attrs:
        cfradial1_ds.attrs["n_gates_vary"] = "false"
    xradar_version = version("xradar")
    export_note = f"xradar v{xradar_version} CfRadial1 export"
    history = cfradial1_ds.attrs.get("history", "")
    cfradial1_ds.attrs["history"] = (
        f"{history}: {export_note}" if history else export_note
    )

    return cfradial1_ds


def to_cfradial1(dtree=None, filename=None, calibs=True, range_geometry="common"):
    """
    Convert a radar xarray.DataTree to the CfRadial1 format
    and save it to a file. Ensure that the resulting dataset
    is well-formed and does not include specified extraneous variables.

    Parameters
    ----------
    dtree: xarray.DataTree
        Radar xarray.DataTree object.
    filename: str, optional
        The name of the output netCDF file. When omitted, a name is derived
        from the instrument name and first timestamp.
    calibs: bool, optional
        Whether to include calibration parameters.
    range_geometry: {"common", "per_sweep"}, optional
        CfRadial1 has one ``range(range)`` for all rays. ``"common"`` (default)
        needs the same first gate and gate spacing in all sweeps (the number of
        gates may differ) and raises an error otherwise. ``"per_sweep"`` writes
        sweeps with different geometries as they are, in a 2-D
        ``range(sweep, range)`` with the attributes
        ``meters_to_center_of_first_gate`` and ``meters_between_gates`` per sweep
        (CfRadial 1.4 Section 2.5). Sweeps with fewer gates continue their grid
        and have NaN measurements in the remaining gates. If all sweeps share the
        geometry, the usual 1-D ``range`` is written. xradar reads such files,
        other readers may not (e.g. Py-ART, ARM-DOE/pyart#1900).
    """
    cfradial1_ds = _build_cfradial1_dataset(
        dtree, calibs=calibs, range_geometry=range_geometry
    )

    if filename is None:
        time = str(cfradial1_ds.time[0].dt.strftime("%Y%m%d_%H%M%S").values)
        filename = f"cfrad1_{cfradial1_ds.instrument_name}_{time}.nc"

    cfradial1_ds.to_netcdf(filename, format="netcdf4")
