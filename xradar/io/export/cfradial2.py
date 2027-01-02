#!/usr/bin/env python
# Copyright (c) 2022-2024, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""

CfRadial2 output
================

This sub-module contains the writer for export of CfRadial2-based radar
data.

Code ported from wradlib.

Example::

    import xradar as xd
    dtree = xd.io.to_cfradial2(dtree, filename)

.. autosummary::
   :nosignatures:
   :toctree: generated/

   {}

"""

__all__ = [
    "to_cfradial2",
]

__doc__ = __doc__.format("\n   ".join(__all__))

from importlib.metadata import version

import numpy as np
import xarray as xr

from ...model import (
    conform_cfradial2_sweep_group,
    optional_sweep_metadata_vars,
    validate_global_attrs,
)
from ...util import has_import
from .cfradial1 import _encode_bool_attrs

#: optional sweep metadata with one value per ray, ``(time)`` in CfRadial 2.0
#: Section 5.3 and in the sweep variables of FM301
_PER_RAY_METADATA_VARS = {
    "scan_rate",
    "antenna_transition",
    "pulse_width",
    "calib_index",
    "rx_range_resolution",
    "prt",
    "prt_ratio",
    "nyquist_velocity",
    "unambiguous_range",
    "n_samples",
}


def _resolve_attrs_encoding(ds):
    """Make the time ``units`` and ``calendar`` consistent so the netCDF writer
    accepts them.

    Data read back from a CfRadial2 file keeps the ``units`` of decoded times in
    the encoding, while xradar's own metadata may also set them as attributes
    (and some readers, e.g. UF, only set them as attributes on decoded times).
    xarray refuses to write both, so a second export of data read back from a
    file would fail. The encoding wins, as it describes how the stored values
    are decoded.

    Note
    ----
    This works around backends that don't follow the internal standard (units in
    the encoding of decoded times). It can go once all backends conform.
    """
    ds = ds.copy()
    for var in ds.variables.values():
        for key in ("units", "calendar"):
            if key in var.attrs and var.dtype.kind in "mM":
                # decoded times: the writer wants the units in the encoding
                var.encoding.setdefault(key, var.attrs[key])
            if key in var.attrs and key in var.encoding:
                del var.attrs[key]
    return ds


def to_cfradial2(
    dtree,
    filename,
    engine=None,
    timestep=None,
    deepcopy=False,
    *,
    global_attrs: dict[str, object] | None = None,
):
    """Save DataTree to CfRadial2 compliant file.

    The input DataTree is never modified. All sweep rewrites and root
    attribute edits are applied to a copy, which is shallow by default.

    Parameters
    ----------
    dtree : xarray.DataTree
        DataTree with CfRadial2 groups.
    filename : str
        output filename

    Keyword Arguments
    -----------------
    timestep : int
        timestep of wanted volume, currently not used
    engine : str
        Either `netcdf4` or `h5netcdf`.
    deepcopy : bool
        If True, work on a deep copy of ``dtree`` (the data is duplicated in
        memory). If False (default), work on a shallow copy, which shares the
        underlying data arrays with ``dtree`` but not its structure and
        attributes.
    global_attrs : dict
        Dictionary of root-group global attributes to set manually, e.g. those
        which cannot be deduced from the DataTree or should be overwritten.
        These are applied last and take precedence over any attributes
        derived from the DataTree.
    """
    if engine is None:
        if has_import("netCDF4"):
            engine = "netcdf4"
        elif has_import("h5netcdf"):
            engine = "h5netcdf"
        else:
            raise ImportError(
                "xradar: ``netCDF4`` or ``h5netcdf`` needed to perform this operation."
            )

    # Work on a copy so the caller's DataTree is not modified in-place.
    # A shallow copy is sufficient, since only the tree structure and the
    # attributes are changed while the data arrays are only read. Use
    # ``deepcopy=True`` to also decouple the data from the input.
    dtree = dtree.copy(deep=deepcopy)
    if global_attrs is not None:
        validate_global_attrs(global_attrs)

    # iterate over DataTree and make subgroups cfradial2 compliant
    for grp in dtree.groups:
        if "sweep" in grp:
            ds = conform_cfradial2_sweep_group(
                dtree[grp].to_dataset(inherit="all_coords"),
                optional=False,
                keep=optional_sweep_metadata_vars,
            )
            # one value per sweep: the standard has it on every ray
            per_ray = {
                name: ds[name].variable.set_dims(ds["time"].sizes)
                for name in _PER_RAY_METADATA_VARS & set(ds.variables)
                if ds[name].ndim == 0
            }
            dtree[grp] = xr.DataTree(ds.assign(per_ray))

    # netCDF attributes can't be bool, and attributes must not clash with the
    # encoding of the variables (data read back from a CfRadial2 file)
    for node in dtree.subtree:
        node.dataset = _encode_bool_attrs(
            _resolve_attrs_encoding(node.to_dataset(inherit=False))
        )

    root = dtree["/"]
    # CfRadial2 lists the names of the sweep groups in sweep_group_name, some
    # readers fill it with the sweep numbers
    sweep_names = [name for name in dtree.children if name.startswith("sweep_")]
    sweep_names.sort(key=lambda x: int(x.split("_", 1)[1]) if x[6:].isdigit() else 0)
    if (
        "sweep_group_name" in root.dataset
        and root.dataset["sweep_group_name"].dtype.kind not in "USO"
    ):
        group_names = root.dataset["sweep_group_name"]
        if group_names.size == len(sweep_names):
            root.dataset = root.dataset.assign(
                sweep_group_name=xr.DataArray(
                    np.array(sweep_names, dtype=str),
                    dims=group_names.dims,
                    attrs=group_names.attrs,
                )
            )
    # fix Conventions
    root.attrs["Conventions"] = "Cf/Radial"
    root.attrs["version"] = "2.0"

    # apply user-supplied global attributes last, so they take precedence
    if global_attrs is not None:
        root.attrs.update(global_attrs)

    # add xradar version to history
    xradar_version = version("xradar")
    export_note = f"xradar v{xradar_version} CfRadial2 export"
    history = root.attrs.get("history", "")
    root.attrs["history"] = f"{history}: {export_note}" if history else export_note

    # write DataTree
    dtree.to_netcdf(filename, engine=engine)
