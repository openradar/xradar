#!/usr/bin/env python
# Copyright (c) 2024-2025, openradar developers.
# Distributed under the MIT License. See LICENSE for more info.

"""
NEXRAD Level2 Data I/O
^^^^^^^^^^^^^^^^^^^^^^

Reads data from NEXRAD Level2 data format

See https://www.roc.noaa.gov/WSR88D/BuildInfo/Files.aspx

Documents:
 - ICD 2620002 M ICD FOR RDA/RPG - Build RDA 11.5/RPG 13.0 (PDF)
 - ICD 2620010 E ICD FOR ARCHIVE II/USER - Build 12.0 (PDF)

To read from NEXRAD Level2 files :class:`numpy:numpy.memmap` is used for
uncompressed files (pre 2016-06-01) and :class:`bz2:BZ2Decompressor` for BZ2
compressed data. The NEXRAD header (`VOLUME_HEADER`, `MSG_HEADER`) are read in
any case into dedicated OrderedDict's. Reading sweep data can be skipped by
setting `loaddata=False`. By default, the data is decoded on the fly.
Using `rawdata=True` the data will be kept undecoded.

Code adapted from Py-ART.

.. autosummary::
   :nosignatures:
   :toctree: generated/

   {}
"""

__all__ = [
    "NexradLevel2BackendEntrypoint",
    "NexradSplitCutWarning",
    "open_nexradlevel2_datatree",
]
__doc__ = __doc__.format("\n   ".join(__all__))

import bz2
import os
import re
import struct
import warnings
from collections import OrderedDict, defaultdict
from collections.abc import Mapping

import numpy as np
import xarray as xr
from xarray.backends.common import (
    AbstractDataStore,
    BackendArray,
    BackendEntrypoint,
    datatree_from_dict_with_io_cleanup,
)
from xarray.backends.file_manager import CachingFileManager
from xarray.backends.locks import SerializableLock, ensure_lock
from xarray.backends.store import StoreBackendEntrypoint
from xarray.core import indexing
from xarray.core.utils import FrozenDict, close_on_error
from xarray.core.variable import Variable

from xradar import util
from xradar.io.backends.common import (
    _STATION_VARS,
    LOCK_PARAM_DOC,
    REINDEX_PARAMS_DOC,
    SITE_COORDS_PARAM_DOC,
    _apply_reindex_coord,
    _apply_site_as_coords,
    _as_bytes,
    _assign_root,
    _compose_docstring,
    _deprecate_first_dim,
    _deprecation_warning,
    _external_stacklevel,
    _get_radar_calibration,
    _get_reindex_coord,
    _get_subgroup,
    _input_kind,
    _keep_close,
    _ManagedStoreMixin,
    _open_legacy_datatree,
    _read_head,
    _resolve_sweeps,
    _validate_ray_dim,
)
from xradar.model import (
    georeferencing_correction_subgroup,
    get_altitude_attrs,
    get_azimuth_attrs,
    get_elevation_attrs,
    get_frequency_attrs,
    get_latitude_attrs,
    get_longitude_attrs,
    get_nyquist_velocity_attrs,
    get_range_attrs,
    get_time_attrs,
    get_unambiguous_range_attrs,
    moment_attrs,
    radar_calibration_subgroup,
    radar_parameters_subgroup,
    sweep_vars_mapping,
)

from .iris import (
    BIN2,
    IrisRecord,
    _get_fmt_string,
    _unpack_dictionary,
    decode_bin_angle,
    string_dict,
)

NEXRADL2_LOCK = SerializableLock()


class NexradSplitCutWarning(UserWarning):
    """Warning for opening one range grid of a split NEXRAD cut.

    Issued when ``xr.open_dataset(..., group="sweep_N")`` opens the first
    group of a recorded cut whose moments are on different range grids.
    Silence it with
    ``warnings.filterwarnings("ignore", category=NexradSplitCutWarning)``.
    """


#: NEXRAD volume header magic prefix
_VOLUME_HEADER_PREFIX = b"AR2V"
#: first bytes of a file which starts with a volume header, also of older archives
_VOLUME_HEADER_PREFIXES = (_VOLUME_HEADER_PREFIX, b"ARCHIVE2")
#: gzip magic number, only used for a hint when the input is not readable
_GZIP_MAGIC = b"\x1f\x8b"


def _is_chunk_path_list(files):
    """Several paths, of which those without a volume header (at least one) are chunks."""
    heads = []
    for file in files:
        with open(file, "rb") as fh:
            heads.append(fh.read(8))
    rest = [head for head in heads if not head.startswith(_VOLUME_HEADER_PREFIXES)]
    # a real-time chunk is an LDM record: a 4-byte size, then bz2 data
    return len(files) > 1 and bool(rest) and all(h[4:7] == b"BZh" for h in rest)


def _concatenate_chunks(file_list):
    """Concatenate a list of NEXRAD Level 2 chunk files into a single bytes object.

    Each item in the list can be:
    - ``bytes`` or ``bytearray``: raw chunk data
    - A file-like object with a ``.read()`` method
    - A ``str`` or ``os.PathLike`` path to a local file

    .. warning::

       Chunks **must** be passed in chronological order (S file first,
       then I/E chunks in sequence: ``.001``, ``.002``, …).
       Out-of-order chunks will produce **silently corrupted data** for
       uncompressed files or **BZ2 decompression errors** for compressed
       files.  This function does not reorder chunks.

    Validation
    ----------
    - If more than one chunk starts with a volume header (``AR2V`` prefix),
      a ``ValueError`` is raised (multiple full volumes).
    - If exactly one chunk has a volume header it must be the first item.

    Parameters
    ----------
    file_list : list
        Ordered list of chunk sources.  The S file (volume header) must be
        first, followed by I/E chunks in their natural sequence order.

    Returns
    -------
    data : bytes
        Concatenated raw bytes.
    """
    chunks: list[bytes] = []
    for item in file_list:
        if isinstance(item, (bytes, bytearray)):
            chunks.append(bytes(item))
        elif hasattr(item, "read"):
            chunks.append(item.read())
        elif isinstance(item, (str, os.PathLike)):
            with open(item, "rb") as f:
                chunks.append(f.read())
        else:
            raise TypeError(f"Unsupported chunk type: {type(item)}")

    # Validate volume headers
    vol_header_indices = [
        i for i, c in enumerate(chunks) if c[:4].startswith(_VOLUME_HEADER_PREFIX)
    ]

    if len(vol_header_indices) > 1:
        raise ValueError(
            f"Multiple chunks contain a volume header (indices {vol_header_indices}). "
            "Pass chunks from a single volume only."
        )

    if len(vol_header_indices) == 1 and vol_header_indices[0] != 0:
        raise ValueError(
            "The chunk with a volume header must be the first item in the list "
            f"(found at index {vol_header_indices[0]})."
        )

    return b"".join(chunks)


#: mapping from NEXRAD names to CfRadial2/ODIM
nexrad_mapping = {
    "REF": "DBZH",
    "VEL": "VRADH",
    "SW ": "WRADH",
    "ZDR": "ZDR",
    "PHI": "PHIDP",
    "RHO": "RHOHV",
    "CFP": "CCORH",
}

#: special moment codes, ICD 2620002, Table XVII-I (Data Moment
#: Characteristics and Conversion for Data Names), note 21; also for
#: Message Type 1 data
BELOW_THRESHOLD = 0
RANGE_FOLDED = 1
#: CFP codes 0-7 are flags (filter not applied, point filter, dual pol
#: only, reserved), its data start at 8 (Table XVII-I, note 30)
CFP_FIRST_DATA = 8
# code 0 (clutter filter not applied) is the _FillValue and fills gates without
# data, so it is no flag
CFP_FLAGS = {
    1: "point_clutter_filter_applied",
    2: "dual_pol_variables_filtered_only",
}

# NEXRAD Level II file structures and sizes
# The deails on these structures are documented in:
# "Interface Control Document for the Achive II/User" RPG Build 12.0
# Document Number 2620010E
# and
# "Interface Control Document for the RDA/RPG" Open Build 13.0
# Document Number 2620002M
# Tables and page number refer to those in the second document unless
# otherwise noted.
RECORD_BYTES = 2432
# records reserved for the volume metadata
METADATA_RECORDS = 134
COMPRESSION_RECORD_SIZE = 12
CONTROL_WORD_SIZE = 4

# format of structure elements
# section 3.2.1, page 3-2
UINT1 = {"fmt": "B", "dtype": "uint8"}
UINT2 = {"fmt": "H", "dtype": "uint16"}
UINT4 = {"fmt": "I", "dtype": "uint32"}
SINT1 = {"fmt": "b", "dtype": "int8"}
SINT2 = {"fmt": "h", "dtype": "int16"}
SINT4 = {"fmt": "i", "dtype": "int32"}
FLT4 = {"fmt": "f", "dtype": "float32"}
CODE1 = {"fmt": "B"}
CODE2 = {"fmt": "H"}


def _decode_elevation_angle(angle):
    """Message 5 elevation: above 90 degrees is negative (ICD 2620002AA Table III-A)."""
    angle = decode_bin_angle(angle, mode=2)
    return angle - 360 if angle > 90 else angle


ELEVATION_BIN2 = {**BIN2, "func": _decode_elevation_angle, "fkw": {}}


class NEXRADFile:
    """
    Class for accessing data in a NEXRAD (WSR-88D) Level II file.

    NEXRAD Level II files [1]_, also know as NEXRAD Archive Level II or
    WSR-88D Archive level 2, are available from the NOAA National Climate Data
    Center [2]_ as well as on the UCAR THREDDS Data Server [3]_. Files with
    uncompressed messages and compressed messages are supported. This class
    supports reading both "message 31" and "message 1" type files.

    Parameters
    ----------
    filename : str, os.PathLike, bytes, bytearray or file-like
        Archive II file to read: a path, the raw (uncompressed) bytes, or a
        file-like object. File-like objects are rewound if seekable.
        gzip-compressed archives have to be decompressed first.
    mode : str, optional
        Mode for :py:class:`numpy.memmap` when reading from a path.
        Defaults to ``"r"``.
    loaddata : bool, optional
        Load all data on initialization. Defaults to ``False``.
    has_volume_header : bool, optional
        Whether the input starts with the 24-byte volume header (``AR2V``).
        Set to ``False`` for I/E chunk files. Defaults to ``True``.

    References
    ----------
    .. [1] http://www.roc.noaa.gov/WSR88D/Level_II/Level2Info.aspx
    .. [2] http://www.ncdc.noaa.gov/
    .. [3] http://thredds.ucar.edu/thredds/catalog.html

    """

    def __init__(self, filename, mode="r", loaddata=False, has_volume_header=True):
        """initalize the object."""
        self._fp = None
        self._filename = filename
        self._filepos = 0
        self._rawdata = False
        self._loaddata = loaddata
        self._bz2_indices = None
        self._has_volume_header = has_volume_header

        if isinstance(filename, (bytes, bytearray)):
            self._fh = np.frombuffer(filename, dtype=np.uint8)
        elif hasattr(filename, "read"):  # file-like object
            self._fh = np.frombuffer(_as_bytes(filename), dtype=np.uint8)
        elif isinstance(filename, (str, os.PathLike)):
            self._fp = open(filename, "rb")
            self._fh = np.memmap(self._fp.name, mode=mode)
        else:
            raise TypeError(f"Unsupported input type: {type(filename)}")
        self.volume_header = self._read_volume_header()
        return

    def _read_volume_header(self):
        """Read volume header, handling missing headers for chunk files."""
        if not self._has_volume_header:
            warnings.warn(
                "Reading file without volume header (chunk file mode).",
                UserWarning,
                stacklevel=_external_stacklevel(),
            )
            return None

        try:
            return self.get_header(VOLUME_HEADER)
        except (struct.error, ValueError, OSError) as e:
            warnings.warn(
                f"Unable to read volume header: {e}. Reading as chunk file.",
                UserWarning,
                stacklevel=_external_stacklevel(),
            )
            self._filepos = 0  # Reset file position
            return None

    @property
    def filename(self):
        return self._filename

    @property
    def fh(self):
        return self._fh

    @property
    def filepos(self):
        return self._filepos

    @filepos.setter
    def filepos(self, pos):
        self._filepos = pos

    def read_from_file(self, size):
        """Read from file.

        Parameters
        ----------
        size : int
            Number of data words to read.

        Returns
        -------
        data : array-like
            numpy array of data
        """
        start = self._filepos
        self._filepos += size
        return self._fh[start : self._filepos]

    def get_header(self, header):
        len = struct.calcsize(_get_fmt_string(header))
        head = _unpack_dictionary(
            self.read_from_file(len), header, self._rawdata, byte_order=">"
        )
        return head

    @property
    def bz2_record_indices(self):
        """Get file offsets of bz2 records."""
        if self._bz2_indices is None:
            # magic number inside BZ2
            # BZhX1AY&SY (where X is any number between 0..9)
            seq = np.array([66, 90, 104, 0, 49, 65, 89, 38, 83, 89], dtype=np.uint8)
            rd = util.rolling_dim(self._fh, len(seq))
            self._bz2_indices = np.nonzero((rd == seq).sum(1) >= 9)[0] - 4
        return self._bz2_indices

    @property
    def is_compressed(self):
        """File contains bz2 compressed data."""
        if self.volume_header is None:
            # For chunk files without volume header, check for BZ2 magic number
            if len(self._fh) >= 3:
                return (
                    self._fh[0] == 0x42 and self._fh[1] == 0x5A and self._fh[2] == 0x68
                )
            return False
        size = self._fh[24:28].view(dtype=">u4")[0]
        return size > 0

    def close(self):
        if self._fp is not None:
            self._fp.close()

    __del__ = close

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.close()


class NEXRADRecordFile(NEXRADFile):
    """NEXRADRecordFile Record File class"""

    def __init__(self, filename, **kwargs):
        super().__init__(filename=filename, **kwargs)
        self._rh = None
        self._rc = None
        self._ldm = dict()
        self._record_number = None
        # Compressed-data byte-walker state (ICD 2620010J §7.3.4).
        # An LDM block holds 120 MSG_31 + 0..N MSG_2 messages — variable count,
        # not a fixed 120 stride. Track the active LDM and a recnum->position
        # cache so sequential walks advance by message size and non-sequential
        # jumps (e.g. per-moment replay in get_data) restore from cache.
        self._current_ldm = None
        self._recnum_pos_cache = {}

    @property
    def rh(self):
        """Returns current record object."""
        return self._rh

    @rh.setter
    def rh(self, value):
        """Sets current record object."""
        self._rh = value

    @property
    def record_number(self):
        """Returns current record number."""
        return self._record_number

    @record_number.setter
    def record_number(self, value):
        """Sets current record number."""
        self._record_number = value

    @property
    def record_size(self):
        """Returns current record number."""
        return self._record_size

    @record_size.setter
    def record_size(self, value):
        """Sets current record number."""
        self._record_size = value

    def _check_record(self):
        """Checks record for correct size.

        Need to be implemented in the derived classes
        """
        return True

    def get_end(self, buf):
        if len(buf) < 16:
            return 0
        header = _unpack_dictionary(buf, MSG_HEADER, self._rawdata, byte_order=">")
        size = header["size"] * 2 + 12
        if header["type"] != 31:
            size = size if size >= RECORD_BYTES else RECORD_BYTES
        return size

    def _load_ldm(self, ldm_idx):
        """Decompress LDM `ldm_idx` into ``self._ldm`` if not already loaded.

        Returns ``True`` on success, ``False`` if ``ldm_idx`` is past the last LDM.
        """
        if ldm_idx >= len(self.bz2_record_indices):
            return False
        if self._ldm.get(ldm_idx) is not None:
            return True
        start = self.bz2_record_indices[ldm_idx]
        size = int(self._fh[start : start + 4].view(dtype=">u4")[0])
        if self._fp is not None:
            self._fp.seek(start + 4)
            compressed = self._fp.read(size)
        else:
            compressed = self._fh[start + 4 : start + 4 + size].tobytes()
        dec = bz2.BZ2Decompressor()
        self._ldm[ldm_idx] = np.frombuffer(dec.decompress(compressed), dtype=np.uint8)
        return True

    def init_record(self, recnum):
        """Initialize record using given number.

        Per ICD 2620010J §7.3.4, an LDM Compressed Record contains a variable
        number of messages (120 MSG_31 + 0..N MSG_2 RDA Status). Cross-LDM
        boundaries are detected by reaching the end of the decompressed buffer,
        not by a fixed message-count stride.
        """
        # Branch A: metadata records (always in LDM 0, fixed RECORD_BYTES stride)
        if recnum < METADATA_RECORDS:
            if self.is_compressed and not self._load_ldm(0):
                return False
            start = recnum * RECORD_BYTES
            if not self.is_compressed and self.volume_header is not None:
                start += 24
            stop = start + RECORD_BYTES
            ldm = 0

        # Branch B: uncompressed data records (sequential advance)
        elif not self.is_compressed:
            start = self.record_size + self.filepos
            buf = self.fh[start + 12 : start + 12 + LEN_MSG_HEADER]
            size = self.get_end(buf)
            if not size:
                return False
            stop = start + size

        # Branch C: compressed data records (byte-walk with recnum-position cache)
        else:
            ldm, start = self._resolve_compressed_data_position(recnum)
            if ldm is None:
                return False
            buf = self._ldm[ldm][start + 12 : start + 12 + LEN_MSG_HEADER]
            size = self.get_end(buf)
            if not size:
                return False
            stop = start + size
            self._current_ldm = ldm
            self._recnum_pos_cache[recnum] = (ldm, start)

        self.record_number = recnum
        self.record_size = stop - start
        if self.is_compressed:
            self.rh = IrisRecord(self._ldm[ldm][start:stop], recnum)
        else:
            self.rh = IrisRecord(self.fh[start:stop], recnum)
        self.filepos = start
        return self._check_record()

    def _resolve_compressed_data_position(self, recnum):
        """Return ``(ldm_idx, byte_offset)`` for compressed-data ``recnum >= 134``.

        Returns ``(None, None)`` past the last LDM. Raises if ``recnum`` is
        non-sequential and not in the cache (current callers don't trigger this).
        """
        # Cache hit: non-sequential jump (e.g. get_data per-moment replay).
        # The cache is only populated after a successful _load_ldm, and the
        # backend never evicts from self._ldm, so the LDM is already resident.
        if recnum in self._recnum_pos_cache:
            return self._recnum_pos_cache[recnum]

        # First compressed call: either cold entry at recnum=134 or sequential
        # transition from metadata. Either way, start at LDM 1 byte 0.
        if self._current_ldm is None:
            if recnum != 134:
                raise ValueError(
                    f"first compressed init_record must be recnum=134, got {recnum}"
                )
            if not self._load_ldm(1):
                return (None, None)
            return (1, 0)

        # Otherwise must be a sequential advance from the prior record.
        if recnum != self._record_number + 1:
            raise ValueError(
                f"non-sequential init_record({recnum}) into uncached recnum"
            )

        # Continue from the previous in-LDM byte position; advance to next
        # LDM if the current buffer can no longer hold a message header.
        ldm = self._current_ldm
        start = self.filepos + self.record_size
        while ldm < len(self.bz2_record_indices):
            if not self._load_ldm(ldm):
                return (None, None)
            if start + 12 + LEN_MSG_HEADER <= len(self._ldm[ldm]):
                return (ldm, start)
            ldm += 1
            start = 0
        return (None, None)

    def init_record_by_filepos(self, recnum, filepos):
        """Initialize record using given record number and position."""
        start = filepos
        buf = self.fh[start + 12 : start + 12 + LEN_MSG_HEADER]
        size = self.get_end(buf)
        if not size:
            return False
        stop = start + size
        self.record_number = recnum
        self.record_size = stop - start
        self.rh = IrisRecord(self.fh[start:stop], recnum)
        self.filepos = start
        return self._check_record()

    def init_next_record(self):
        """Get next record from file.

        This increases record_number count and initialises a new IrisRecord
        with the calculated start and stop file offsets.

        Returns
        -------
        chk : bool
            True, if record is truncated.
        """
        if self.record_number is None:
            source = (
                f" in {os.fspath(self.filename)!r}"
                if isinstance(self.filename, (str, os.PathLike))
                else ""
            )
            hint = ""
            if self._fh[:2].tobytes() == _GZIP_MAGIC:
                hint = (
                    " The input is gzip-compressed (e.g. *.gz files in "
                    "unidata-nexrad-level2), decompress it first, e.g. with "
                    "`gzip.open(filename).read()`."
                )
            raise ValueError(
                f"Not a NEXRAD Level II archive: no records found{source}.{hint}"
            )
        return self.init_record(self.record_number + 1)

    def array_from_record(self, words, width, dtype):
        """Retrieve array from current record.

        Parameters
        ----------
        words : int
            Number of data words to read.
        width : int
            Size of the data word to read in bytes.
        dtype : str
            dtype string specifying data format.

        Returns
        -------
        data : array-like
            numpy array of data
        """
        return self.rh.read(words, width=width).view(dtype=dtype)

    def bytes_from_record(self, words, width):
        """Retrieve bytes from current record.

        Parameters
        ----------
        words : int
            Number of data words to read.
        width : int
            Size of the data word to read in bytes.

        Returns
        -------
        data : array-like
            numpy array of data
        """
        return self.rh.read(words, width=width)


class NEXRADLevel2File(NEXRADRecordFile):
    def __init__(self, filename, **kwargs):
        super().__init__(filename, **kwargs)

        # check compression

        self._data_header = None
        # get all metadata headers
        # message 15, 13, 18, 3, 5 and 2
        self._meta_header = None

        # message 15
        # RDA Clutter Map Data
        # message 13
        # RDA Clutter Filter Bypass Map
        # message 18
        # RDA Adaptable Parameters
        # message 3
        # RDA Performance/Maintenance Data
        # message 5
        # RDA Volume Coverage Data
        self._msg_5_data = None
        # message 2
        # RDA Status Data
        self._msg_2_data = None
        self._msg_18_data = None

        # message 31 headers
        # Digital Radar Data Generic Format
        self._data_header = None
        self._msg_31_header = None
        self._msg_31_data_header = None
        self._data = OrderedDict()

    @property
    def data_header(self):
        """Retrieve data header."""
        if self._data_header is None:
            (
                self._data_header,
                self._msg_31_header,
                self._msg_31_data_header,
            ) = self.get_data_header()
        return self._data_header

    @property
    def msg_31_header(self):
        """Retrieve MSG31 Header."""
        if self._msg_31_header is None:
            (
                self._data_header,
                self._msg_31_header,
                self._msg_31_data_header,
            ) = self.get_data_header()
        return self._msg_31_header

    @property
    def msg_31_data_header(self):
        """Retrieve MSG31 data header."""
        if self._msg_31_data_header is None:
            (
                self._data_header,
                self._msg_31_header,
                self._msg_31_data_header,
            ) = self.get_data_header()
        return self._msg_31_data_header

    @property
    def meta_header(self):
        """Retrieve metadat header."""
        if self._meta_header is None:
            self._meta_header = self.get_metadata_header()
        return self._meta_header

    @property
    def msg_5(self):
        """Retrieve MSG5 data."""
        if self._msg_5_data is None:
            self._msg_5_data = self.get_msg_5_data()
        return self._msg_5_data

    @property
    def msg_2(self):
        """Retrieve MSG2 (RDA Status) data."""
        if self._msg_2_data is None:
            self._msg_2_data = self.get_msg_2_data()
        return self._msg_2_data

    @property
    def msg_18(self):
        """Retrieve MSG18 (RDA Adaptation Data)."""
        if self._msg_18_data is None:
            self._msg_18_data = self.get_msg_18_data()
        return self._msg_18_data

    @property
    def data(self):
        """Retrieve data."""
        return self._data

    @property
    def incomplete_sweeps(self):
        """Return set of sweep indices that are incomplete.

        A sweep is incomplete when it was force-closed because the data
        ended mid-sweep (e.g. chunk files that don't cover a full VCP), or when
        its start-of-elevation or end-of-elevation radial or radials in between
        are missing.
        """
        # Trigger data_header parsing so self._data is populated
        _ = self.data_header
        return {k for k, v in self._data.items() if not v.get("complete", True)}

    def get_sweep(self, sweep_number, moments=None):
        """Retrieve sweep according sweep_number."""
        if moments is None:
            moments = self.msg_31_data_header[sweep_number]["msg_31_data_header"].keys()
        # get selected coordinate type names
        selected = [k for k in DATA_BLOCK_CONSTANT_IDENTIFIERS.keys() if k in moments]
        for moment in selected:
            self.get_moment(sweep_number, moment, "sweep_constant_data")

        # get selected data type names
        selected = [k for k in DATA_BLOCK_VARIABLE_IDENTIFIERS.keys() if k in moments]
        for moment in selected:
            self.get_moment(sweep_number, moment, "sweep_data")

    def range_groups(self):
        """Map each physical cut to its sweep groups using moment headers only."""
        _ = self.data_header
        # Insert extra grids beside their physical cut, shifting later groups.
        # Preserve existing cut labels when no earlier cut has been split.
        extra_groups = 0
        groups = {}
        for cut in sorted(self.data):
            sweep = self.data[cut]
            # get_sweep moves selected headers into sweep_data. Use the same
            # moment order regardless of which headers have already moved.
            headers = {
                **sweep.get("msg_31_data_header", {}),
                **sweep.get("sweep_data", {}),
            }
            grids = defaultdict(list)
            for name in DATA_BLOCK_VARIABLE_IDENTIFIERS:
                if name in headers:
                    moment = headers[name]
                    grids[moment["first_gate"], moment["gate_spacing"]].append(name)
            groups[cut] = {}
            for i, moments in enumerate(grids.values()):
                if i:
                    extra_groups += 1
                groups[cut][cut + extra_groups] = moments
        return groups

    def get_moment(self, sweep_number, moment, mtype):
        """Retrieve Moment according sweep_number and moment."""
        sweep = self.data[sweep_number]
        # create new sweep_data OrderedDict
        if not sweep.get(mtype, False):
            sweep[mtype] = OrderedDict()
        # check if moment exist and return early
        data = sweep[mtype].get(moment, False)
        if data is not False:
            return

        data = OrderedDict()
        data[moment] = self.msg_31_data_header[sweep_number]["msg_31_data_header"].pop(
            moment
        )
        sweep.update(self.msg_31_data_header[sweep_number])
        sweep[mtype].update(data)

    def get_metadata_header(self):
        """Get metadaata header"""
        # data offsets
        # ICD 2620010J
        # 7.3.5 Metadata Record
        # the above document will evolve over time
        # please revisit and adopt accordingly
        meta_headers = defaultdict(list)
        rec = 0
        # iterate over alle messages until type outside [2, 3, 5, 13, 15, 18, 32]

        while self.init_record(rec):
            rec += 1
            filepos = self.filepos
            message_header = self.get_message_header()
            # do not read zero blocks of data
            if (mtype := message_header["type"]) == 0:
                continue
            # stop if first non meta header is found
            if mtype not in [2, 3, 5, 13, 15, 18, 32]:
                break
            message_header["record_number"] = self.record_number
            message_header["filepos"] = filepos
            meta_headers[f"msg_{mtype}"].append(message_header)
        return meta_headers

    def get_msg_5_data(self):
        """Get MSG5 data."""
        # get the record number from the meta header
        # return False, if no msg_5 data is available
        if self.meta_header["msg_5"]:
            recnum = self.meta_header["msg_5"][0]["record_number"]
        else:
            return False
        self.init_record(recnum)
        # skip header
        self.rh.pos += LEN_MSG_HEADER + 12
        # unpack msg header
        msg_5 = _unpack_dictionary(
            self._rh.read(LEN_MSG_5, width=1),
            MSG_5,
            self._rawdata,
            byte_order=">",
        )
        msg_5["vcp_sequencing_decoded"] = decode_vcp_sequencing(
            msg_5.get("vcp_sequencing", 0)
        )
        msg_5["vcp_supplemental_decoded"] = decode_vcp_supplemental(
            msg_5.get("vcp_supplemental", 0)
        )
        msg_5["elevation_data"] = []

        # Validate number_elevation_cuts is reasonable
        # VCP patterns have at most 32 elevation cuts (ICD 2620002AA, Table XI)
        # VCP-0 (maintenance mode) may have invalid data
        num_cuts = msg_5.get("number_elevation_cuts", 0)
        if num_cuts < 0 or num_cuts > 32:
            # Invalid elevation cut count, likely corrupted MSG_5 (e.g. VCP-0)
            # Return partial MSG_5 without elevation data
            return msg_5

        try:
            for i in range(num_cuts):
                msg_5_elev = _unpack_dictionary(
                    self._rh.read(LEN_MSG_5_ELEV, width=1),
                    MSG_5_ELEV,
                    self._rawdata,
                    byte_order=">",
                )
                msg_5_elev["supplemental_data_decoded"] = decode_elevation_supplemental(
                    msg_5_elev.get("supplemental_data", 0)
                )
                msg_5["elevation_data"].append(msg_5_elev)
        except (struct.error, EOFError):
            pass

        return msg_5

    def get_msg_2_data(self):
        """Get MSG2 (RDA Status) data."""
        if self.meta_header["msg_2"]:
            recnum = self.meta_header["msg_2"][0]["record_number"]
        else:
            return False
        self.init_record(recnum)
        self.rh.pos += LEN_MSG_HEADER + 12
        msg_2 = _unpack_dictionary(
            self._rh.read(LEN_MSG_2, width=1),
            MSG_2,
            self._rawdata,
            byte_order=">",
        )
        msg_2["rda_scan_data_flags_decoded"] = decode_rda_scan_data_flags(
            msg_2.get("rda_scan_data_flags", 0)
        )
        return msg_2

    def get_message(self, mtype):
        """Bytes of the first complete message of a type in the metadata record.

        A message longer than a record is sent in segments (ICD 2620002AA, Table II),
        which are joined.

        Parameters
        ----------
        mtype : int
            message type, one of 2, 3, 5, 13, 15, 18 and 32

        Returns
        -------
        message : bytes or None
            the message without its header, None if the file has no complete one
        """
        parts = []
        for header in self.meta_header.get(f"msg_{mtype}", []):
            # archives of 2005 have empty messages, without a date; a message after
            # the metadata record cannot be addressed by its record number
            if header["date"] == 0 or header["record_number"] >= METADATA_RECORDS:
                continue
            if header["seg_num"] == 1:
                parts = []
            if header["seg_num"] != len(parts) + 1:
                # a segment is missing, wait for the next message
                parts = []
                continue
            # the size is in halfwords and includes the message header
            size = 2 * header["size"] - LEN_MSG_HEADER
            if not 0 <= size <= RECORD_BYTES - LEN_MSG_HEADER - 12:
                parts = []
                continue
            self.init_record(header["record_number"])
            self.rh.pos += LEN_MSG_HEADER + 12
            parts.append(bytes(self._rh.read(size, width=1)))
            if len(parts) == max(header["segments"], 1):
                return b"".join(parts)
        return None

    def get_msg_18_data(self):
        """Get MSG18 (RDA Adaptation Data), False if the file has none."""
        message = self.get_message(18)
        if message is None or len(message) < LEN_MSG_18:
            return False
        return _unpack_dictionary(
            message[:LEN_MSG_18], MSG_18, self._rawdata, byte_order=">"
        )

    def get_message_header(self):
        """Read and unpack message header."""
        self._rh.pos += 12
        return _unpack_dictionary(
            self._rh.read(LEN_MSG_HEADER, width=1),
            MSG_HEADER,
            self._rawdata,
            byte_order=">",
        )

    def get_data(self, sweep_number, moment=None):
        """Load sweep data from file."""
        sweep = self.data[sweep_number]
        start = sweep["record_number"]
        stop = sweep["record_end"]
        intermediate_records = [
            rec["record_number"] for rec in sweep["intermediate_records"]
        ]
        filepos = sweep["filepos"]
        moments = sweep["sweep_data"]
        if moment is None:
            moment = moments
        elif isinstance(moment, str):
            moment = [moment]
        for name in moment:
            if self.is_compressed:
                self.init_record(start)
            else:
                self.init_record_by_filepos(start, filepos)
            ngates = moments[name]["ngates"]
            word_size = moments[name]["word_size"]
            data_offset = moments[name]["data_offset"]
            width = {8: 1, 16: 2}[word_size]
            data = []
            self.rh.pos += data_offset
            data.append(self._rh.read(ngates, width=width).view(f">u{width}"))
            while self.init_next_record() and self.record_number <= stop:
                if self.record_number in intermediate_records:
                    continue
                self.rh.pos += data_offset
                data.append(self._rh.read(ngates, width=width).view(f">u{width}"))
            moments[name].update(data=data)

    def get_data_header(self):
        """Load all data header from file."""
        # get the record number from the meta header
        # message 2 is the last meta header, after which the
        # data records are located
        if self.meta_header and self.meta_header.get("msg_2"):
            recnum = self.meta_header["msg_2"][0]["record_number"]
        else:
            # iterate over all records to retrieve data
            recnum = 0
        self.init_record(recnum)
        current_sweep = -1
        current_header = -1
        sweep_msg_31_header = []
        sweep_intermediate_records = []
        sweep = OrderedDict()

        data_header = []
        _msg_31_header = []
        _msg_31_data_header = []

        def close_incomplete_sweep():
            # Store the open sweep if it never saw an end-of-elevation radial.
            # A radial without data blocks is junk, not the start of a cut.
            if (
                current_sweep >= 0
                and current_sweep not in self._data
                and sweep["msg_31_data_header"]
            ):
                sweep["record_end"] = sweep_msg_31_header[-1]["record_number"]
                sweep["intermediate_records"] = sweep_intermediate_records
                sweep["complete"] = False
                self._data[current_sweep] = sweep
                _msg_31_header.append(sweep_msg_31_header)

        def has_known_block(pointers):
            for pointer in pointers:
                self.rh.pos = pointer + 12 + LEN_MSG_HEADER
                name = self._rh.read(4, width=1).tobytes().decode("latin-1")
                if name[1:].strip() in DATA_BLOCK_TYPE_IDENTIFIER.get(name[:1], {}):
                    return True
            return False

        while self.init_next_record():
            current_header += 1
            # get message headers
            msg_header = self.get_message_header()
            # append to data headers list
            msg_header["record_number"] = self.record_number
            msg_header["filepos"] = self.filepos

            # keep all data headers
            data_header.append(msg_header)
            # check which message type we have (1 or 31)
            if (msg_type := msg_header["type"]) in [1, 31]:
                msg_len, msg = {1: (LEN_MSG_1, MSG_1), 31: (LEN_MSG_31, MSG_31)}[
                    msg_type
                ]
                # get msg_31_header
                msg_31_header = _unpack_dictionary(
                    self._rh.read(msg_len, width=1),
                    msg,
                    self._rawdata,
                    byte_order=">",
                )
                # add record_number/filepos
                msg_31_header["record_number"] = self.record_number
                msg_31_header["filepos"] = self.filepos
                if msg_type == 31:
                    # only the first block_count fields are pointers, a pointer of 0
                    # has no block (ICD 2620002AA, Table XVII-A, note 11)
                    block_pointers = [
                        msg_31_header[name]
                        for name in BLOCK_POINTERS[: msg_31_header["block_count"]]
                        if msg_31_header[name]
                    ]
                    # junk is no compressed radial: it has no data blocks, or lies
                    # in the metadata records (0-133) or has an impossible indicator
                    if (
                        msg_31_header["compress_flag"] in (1, 2, 3)
                        and block_pointers
                        and self.record_number >= METADATA_RECORDS
                    ):
                        raise NotImplementedError(
                            "Compressed Message 31 radials are not supported "
                            f"(compression indicator {msg_31_header['compress_flag']}, "
                            f"record {self.record_number})."
                        )
                # retrieve data/const headers from msg 31
                # check if this is a new sweep
                # the high bit only flags bad data (ICD 2620002AA, Table III-C)
                status = msg_31_header["radial_status"] & 0x7F
                # 1 - intermediate radial
                # 0 - start of new elevation
                # 3 - start of new volume
                # 5 - start of new elevation, last elevation in VCP
                has_start = status in [0, 3, 5]
                # inside the metadata only an uncompressed MSG_1 is read at its
                # position, a MSG_31 without a known data block is junk
                readable = (msg_type == 1 and not self.is_compressed) or (
                    self.record_number >= METADATA_RECORDS
                    and (msg_type == 1 or has_known_block(block_pointers))
                )
                # the start radial can be missing, then the first radial or a new
                # elevation number tells that a new cut has begun
                new_cut = (
                    readable
                    if current_sweep < 0
                    else msg_31_header["elevation_number"]
                    != sweep_msg_31_header[-1]["elevation_number"]
                )
                if has_start or new_cut:
                    # the end radial is missing, or the radar restarted the cut
                    close_incomplete_sweep()
                    current_sweep += 1
                    # create new sweep object
                    sweep = OrderedDict()
                    sweep_msg_31_header = []
                    sweep_intermediate_records = []
                    sweep["record_number"] = self.rh.recnum
                    sweep["filepos"] = self.filepos
                    sweep["msg_31_header"] = msg_31_header
                    # a cut without its start radial has lost rays
                    sweep["complete"] = has_start
                    # add msg_type for later reconstruction
                    sweep["msg_type"] = msg_type
                    # new message 31 data
                    if msg_type == 31:
                        block_header = {}
                        for block_pointer in block_pointers:
                            self.rh.pos = block_pointer + 12 + LEN_MSG_HEADER
                            buf = self._rh.read(4, width=1)
                            dheader = _unpack_dictionary(
                                buf,
                                DATA_BLOCK_HEADER,
                                self._rawdata,
                                byte_order=">",
                            )
                            block = DATA_BLOCK_TYPE_IDENTIFIER.get(
                                dheader["block_type"], {}
                            ).get(dheader["data_name"])
                            # ignore unknown blocks (ICD 2620002AA, Table XVII-A,
                            # note 9)
                            if block is None:
                                continue
                            LEN_BLOCK = struct.calcsize(
                                _get_fmt_string(block, byte_order=">")
                            )
                            block_header[dheader["data_name"]] = _unpack_dictionary(
                                self._rh.read(LEN_BLOCK, width=1),
                                block,
                                self._rawdata,
                                byte_order=">",
                            )
                            if dheader["block_type"] == "D":
                                block_header[dheader["data_name"]][
                                    "data_offset"
                                ] = self.rh.pos

                        sweep["msg_31_data_header"] = block_header
                        _msg_31_data_header.append(sweep)
                    # former message 1 data
                    elif msg_type == 1:
                        # creating block_pointers
                        # data_offset is from start of message so need to
                        # add LEN_MSG_HEADER + 12
                        block_pointers = {
                            "REF": dict(
                                ngates=msg_31_header["sur_nbins"],
                                gate_spacing=msg_31_header["sur_range_step"],
                                first_gate=msg_31_header["sur_range_first"],
                                word_size=8,
                                scale=2.0,
                                offset=66.0,
                                data_offset=(
                                    msg_31_header["sur_pointer"] + LEN_MSG_HEADER + 12
                                ),
                            ),
                            "VEL": dict(
                                ngates=msg_31_header["doppler_nbins"],
                                gate_spacing=msg_31_header["doppler_range_step"],
                                first_gate=msg_31_header["doppler_range_first"],
                                word_size=8,
                                scale={2: 2.0, 4: 1.0, 0: 0.0}[
                                    msg_31_header["doppler_resolution"]
                                ],
                                offset=129.0,
                                data_offset=(
                                    msg_31_header["vel_pointer"] + LEN_MSG_HEADER + 12
                                ),
                            ),
                            "SW": dict(
                                ngates=msg_31_header["doppler_nbins"],
                                gate_spacing=msg_31_header["doppler_range_step"],
                                first_gate=msg_31_header["doppler_range_first"],
                                word_size=8,
                                scale=2.0,
                                offset=192.0,
                                data_offset=(
                                    msg_31_header["width_pointer"] + LEN_MSG_HEADER + 12
                                ),
                            ),
                        }
                        block_header = {}
                        block_header["VOL"] = dict(
                            lat=0,
                            lon=0,
                            height=0,
                            feedhorn_height=0,
                            vcp=msg_31_header.pop("vcp"),
                        )
                        for k, v in block_pointers.items():
                            if v["ngates"]:
                                block_header[k] = v
                        sweep["msg_31_data_header"] = block_header
                        _msg_31_data_header.append(sweep)
                elif current_sweep in self._data:
                    # the cut has ended already: skip repeated rays, any other ray
                    # came too late and is lost
                    if msg_31_header["azimuth_number"] not in (
                        ray["azimuth_number"] for ray in sweep_msg_31_header
                    ):
                        sweep["complete"] = False
                    continue
                # unambiguous range and nyquist velocity can change within a sweep
                # (sector PRFs): MSG_1 has them in its header, MSG_31 in the RAD
                # block of each ray
                if msg_type == 31:
                    # normally the third block, but the pointers have no fixed order
                    # (ICD 2620002AA, Table XVII-A, note 10)
                    for block_pointer in (
                        block_pointers[2:3] + block_pointers[:2] + block_pointers[3:]
                    ):
                        self.rh.pos = block_pointer + 12 + LEN_MSG_HEADER
                        buf = self._rh.read(RAD_PER_RAY.size, width=1)
                        if (
                            buf[:4].tobytes() == b"RRAD"
                            and len(buf) == RAD_PER_RAY.size
                        ):
                            (
                                msg_31_header["unambig_range"],
                                msg_31_header["nyquist_vel"],
                            ) = RAD_PER_RAY.unpack(buf)
                            break
                sweep_msg_31_header.append(msg_31_header)
                if status in [2, 4] and current_sweep >= 0:
                    # 2 - end of elevation
                    # 4 - end of volume
                    # azimuth_number counts the radials of a cut from 1 (ICD
                    # 2620002AA, Table XVII-A), fewer radials: some are lost
                    numbers = {ray["azimuth_number"] for ray in sweep_msg_31_header}
                    if len(numbers) < msg_31_header["azimuth_number"]:
                        sweep["complete"] = False
                    sweep["record_end"] = self.rh.recnum
                    sweep["intermediate_records"] = sweep_intermediate_records
                    self._data[current_sweep] = sweep
                    _msg_31_header.append(sweep_msg_31_header)
            else:
                sweep_intermediate_records.append(msg_header)

        # chunk files can end mid-sweep
        close_incomplete_sweep()

        return data_header, _msg_31_header, _msg_31_data_header

    def _check_record(self):
        """Checks record for correct size.

        Returns
        -------
        chk : bool
            False, if record is truncated.
        """
        chk = self._rh.record.shape[0] == self.record_size
        if not chk:
            raise EOFError(f"Unexpected file end detected at record {self.rh.recnum}")
        return chk


# Figure 1 in Interface Control Document for the Archive II/User
# page 7-2
VOLUME_HEADER = OrderedDict(
    [
        ("tape", {"fmt": "9s"}),
        ("extension", {"fmt": "3s"}),
        ("date", UINT4),
        ("time", UINT4),
        ("icao", {"fmt": "4s"}),
    ]
)

# Table II Message Header Data
# page 3-7
MSG_HEADER = OrderedDict(
    [
        ("size", UINT2),  # size of data, no including header
        ("channels", UINT1),
        ("type", UINT1),
        ("seq_id", UINT2),
        ("date", UINT2),
        ("ms", UINT4),
        ("segments", UINT2),
        ("seg_num", UINT2),
    ]
)
LEN_MSG_HEADER = struct.calcsize(_get_fmt_string(MSG_HEADER, byte_order=">"))

# Table XVII Digital Radar Generic Format Blocks (Message Type 31)
# pages 3-87 to 3-89
MSG_31 = OrderedDict(
    [
        ("id", {"fmt": "4s"}),  # 0-3
        ("collect_ms", UINT4),  # 4-7
        ("collect_date", UINT2),  # 8-9
        ("azimuth_number", UINT2),  # 10-11
        ("azimuth_angle", FLT4),  # 12-15
        ("compress_flag", CODE1),  # 16
        ("spare_0", UINT1),  # 17
        ("radial_length", UINT2),  # 18-19
        ("azimuth_resolution", CODE1),  # 20
        ("radial_status", CODE1),  # 21
        ("elevation_number", UINT1),  # 22
        ("cut_sector", UINT1),  # 23
        ("elevation_angle", FLT4),  # 24-27
        ("radial_blanking", CODE1),  # 28
        ("azimuth_mode", SINT1),  # 29
        ("block_count", UINT2),  # 30-31
        ("block_pointer_1", UINT4),  # 32-35  Volume Data Constant XVII-E
        ("block_pointer_2", UINT4),  # 36-39  Elevation Data Constant XVII-F
        ("block_pointer_3", UINT4),  # 40-43  Radial Data Constant XVII-H
        ("block_pointer_4", UINT4),  # 44-47  Moment "REF" XVII-{B/I}
        ("block_pointer_5", UINT4),  # 48-51  Moment "VEL"
        ("block_pointer_6", UINT4),  # 52-55  Moment "SW"
        ("block_pointer_7", UINT4),  # 56-59  Moment "ZDR"
        ("block_pointer_8", UINT4),  # 60-63  Moment "PHI"
        ("block_pointer_9", UINT4),  # 64-67  Moment "RHO"
        ("block_pointer_10", UINT4),  # Moment "CFP"
    ]
)
LEN_MSG_31 = struct.calcsize(_get_fmt_string(MSG_31, byte_order=">"))
BLOCK_POINTERS = tuple(name for name in MSG_31 if name.startswith("block_pointer"))


# Table III Digital Radar Data (Message Type 1)
# pages 3-7 to
MSG_1 = OrderedDict(
    [
        ("collect_ms", UINT4),  # 0-3
        ("collect_date", UINT2),  # 4-5
        ("unambig_range", SINT2),  # 6-7
        ("azimuth_angle", CODE2),  # 8-9
        ("azimuth_number", UINT2),  # 10-11
        ("radial_status", CODE2),  # 12-13
        ("elevation_angle", UINT2),  # 14-15
        ("elevation_number", UINT2),  # 16-17
        ("sur_range_first", CODE2),  # 18-19
        ("doppler_range_first", CODE2),  # 20-21
        ("sur_range_step", CODE2),  # 22-23
        ("doppler_range_step", CODE2),  # 24-25
        ("sur_nbins", UINT2),  # 26-27
        ("doppler_nbins", UINT2),  # 28-29
        ("cut_sector_num", UINT2),  # 30-31
        ("calib_const", FLT4),  # 32-35
        ("sur_pointer", UINT2),  # 36-37
        ("vel_pointer", UINT2),  # 38-39
        ("width_pointer", UINT2),  # 40-41
        ("doppler_resolution", CODE2),  # 42-43
        ("vcp", UINT2),  # 44-45
        ("spare_1", {"fmt": "8s"}),  # 46-53
        ("spare_2", {"fmt": "2s"}),  # 54-55
        ("spare_3", {"fmt": "2s"}),  # 56-57
        ("spare_4", {"fmt": "2s"}),  # 58-59
        ("nyquist_vel", SINT2),  # 60-61
        ("atmos_attenuation", SINT2),  # 62-63
        ("threshold", SINT2),  # 64-65
        ("spot_blank_status", UINT2),  # 66-67
        ("spare_5", {"fmt": "32s"}),  # 68-99
        # 100+  reflectivity, velocity and/or spectral width data, CODE1
    ]
)
LEN_MSG_1 = struct.calcsize(_get_fmt_string(MSG_1, byte_order=">"))

# Table XI Volume Coverage Pattern Data (Message Type 5 & 7)
# pages 3-51 to 3-54
MSG_5 = OrderedDict(
    [
        ("message_size", UINT2),
        ("pattern_type", CODE2),
        ("pattern_number", UINT2),
        ("number_elevation_cuts", UINT2),
        ("clutter_map_group_number", UINT2),
        ("doppler_velocity_resolution", CODE1),  # 2: 0.5 degrees, 4: 1.0 degrees
        ("pulse_width", CODE1),  # 2: short, 4: long
        ("spare_7_8", {"fmt": "4s"}),  # HW 7-8: Reserved
        ("vcp_sequencing", CODE2),  # HW 9: VCP sequencing values (ICD Note 15)
        ("vcp_supplemental", CODE2),  # HW 10: SAILS/MRLE/MPDA flags (ICD Note 16)
        ("spare_11", {"fmt": "2s"}),  # HW 11: Reserved
    ]
)
LEN_MSG_5 = struct.calcsize(_get_fmt_string(MSG_5, byte_order=">"))

MSG_5_ELEV = OrderedDict(
    [
        # scaled by 360/65536 for value in degrees.
        ("elevation_angle", ELEVATION_BIN2),
        ("channel_config", CODE1),
        ("waveform_type", CODE1),
        ("super_resolution", CODE1),
        ("prf_number", UINT1),
        ("prf_pulse_count", UINT2),
        ("azimuth_rate", CODE2),
        ("ref_thresh", SINT2),
        ("vel_thresh", SINT2),
        ("sw_thresh", SINT2),
        ("zdr_thres", SINT2),
        ("phi_thres", SINT2),
        ("rho_thres", SINT2),
        ("edge_angle_1", CODE2),
        ("dop_prf_num_1", UINT2),
        ("dop_prf_pulse_count_1", UINT2),
        ("supplemental_data", CODE2),  # E15: SAILS/MRLE/MPDA per-cut flags
        ("edge_angle_2", CODE2),
        ("dop_prf_num_2", UINT2),
        ("dop_prf_pulse_count_2", UINT2),
        ("spare_2", {"fmt": "2s"}),
        ("edge_angle_3", CODE2),
        ("dop_prf_num_3", UINT2),
        ("dop_prf_pulse_count_3", UINT2),
        ("spare_3", {"fmt": "2s"}),
    ]
)
LEN_MSG_5_ELEV = struct.calcsize(_get_fmt_string(MSG_5_ELEV, byte_order=">"))


# MSG_5 elevation cut waveform type (ICD 2620002AA, Table XI)
_WAVEFORM_TYPES = {
    0: "not_applicable",
    1: "contiguous_surveillance",
    2: "contiguous_doppler_with_ambiguity_resolution",
    3: "contiguous_doppler_without_ambiguity_resolution",
    4: "batch",
    5: "staggered_pulse_pair",
}

_CHANNEL_CONFIGS = {
    0: "constant_phase",
    1: "random_phase",
    2: "sz2_phase_coding",
}


def _sweep_attrs_from_msg5_elev(elev):
    """Build the per-sweep attrs dict from one MSG_5_ELEV entry (ICD Table XI)."""
    wf = elev.get("waveform_type", 0)
    ch = elev.get("channel_config", 0)
    sup = elev.get("supplemental_data_decoded", {})
    return {
        "waveform_type": _WAVEFORM_TYPES.get(wf, str(wf)),
        "channel_config": _CHANNEL_CONFIGS.get(ch, str(ch)),
        "super_resolution": elev.get("super_resolution", 0),
        "sails_cut": sup.get("sails_cut", False),
        "sails_sequence_number": sup.get("sails_sequence_number", 0),
        "mrle_cut": sup.get("mrle_cut", False),
        "mrle_sequence_number": sup.get("mrle_sequence_number", 0),
        "mpda_cut": sup.get("mpda_cut", False),
        "base_tilt_cut": sup.get("base_tilt_cut", False),
    }


# MSG_31 azimuth_resolution code -> degrees (ICD 2620002, Table XVII-A)
_AZIMUTH_RESOLUTION = {1: 0.5, 2: 1.0}


def _msg_5_cut(first_radial, elev_data):
    """Return the MSG_5 elevation cut a sweep belongs to, or None.

    The radials carry the one-based number of their VCP cut
    (``elevation_number``, ICD 2620002 Table XVII-A) and MSG_5 lists the cuts
    in that order (Table XI). The sweep key cannot be used instead: it counts
    the cuts found in the file, so it runs ahead of the cut once the RDA
    restarts one (#605). ``first_radial`` is None if the sweep has no
    radial header.
    """
    if not elev_data or first_radial is None:
        return None
    elevation_number = first_radial["elevation_number"]
    if not 0 < elevation_number <= len(elev_data):
        return None
    return elev_data[elevation_number - 1]


def _get_dynamic_scan_type(supplemental):
    """Derive dynamic scan type string from VCP supplemental decoded dict.

    SAILS and MRLE are mutually exclusive per ICD Note 16.
    """
    if supplemental.get("sails_vcp"):
        n = supplemental.get("num_sails_cuts", 0)
        return f"SAILS x {n}" if n else "SAILS"
    elif supplemental.get("mrle_vcp"):
        n = supplemental.get("num_mrle_cuts", 0)
        return f"MRLE x {n}" if n else "MRLE"
    return "standard"


def decode_vcp_sequencing(value):
    """Decode VCP Sequencing Values (MSG_5 HW 9, ICD 2620002AA Note 15)."""
    return {
        "num_elevations": value & 0x1F,  # Bits 0-4
        "max_sails_cuts": (value >> 5) & 0x03,  # Bits 5-6
        "sequence_active": bool(value & 0x2000),  # Bit 13
        "truncated_vcp": bool(value & 0x4000),  # Bit 14
    }


def decode_vcp_supplemental(value):
    """Decode VCP Supplemental Data (MSG_5 HW 10, ICD 2620002AA Note 16)."""
    return {
        "sails_vcp": bool(value & 0x0001),  # Bit 0
        "num_sails_cuts": (value >> 1) & 0x07,  # Bits 1-3
        "mrle_vcp": bool(value & 0x0010),  # Bit 4
        "num_mrle_cuts": (value >> 5) & 0x07,  # Bits 5-7
        # Bits 8-10: Spares per ICD
        "mpda_vcp": bool(value & 0x0800),  # Bit 11
        "base_tilt_vcp": bool(value & 0x1000),  # Bit 12
        "num_base_tilts": (value >> 13) & 0x07,  # Bits 13-15
    }


def decode_elevation_supplemental(value):
    """Decode per-elevation supplemental data (MSG_5_ELEV E15, ICD Note 17)."""
    return {
        "sails_cut": bool(value & 0x0001),  # Bit 0
        "sails_sequence_number": (value >> 1) & 0x07,  # Bits 1-3
        "mrle_cut": bool(value & 0x0010),  # Bit 4
        "mrle_sequence_number": (value >> 5) & 0x07,  # Bits 5-7
        # Bit 8: Spare
        "mpda_cut": bool(value & 0x0200),  # Bit 9
        "base_tilt_cut": bool(value & 0x0400),  # Bit 10
    }


def decode_rda_scan_data_flags(value):
    """Decode RDA Scan and Data Flags (MSG_2 HW 14, ICD 2620002AA Note 10).

    Bits 1 and 2 are mutually exclusive and represent AVSET status.
    """
    return {
        "avset_enabled": bool(value & 0x0002),  # Bit 1
        "avset_disabled": bool(value & 0x0004),  # Bit 2
        "ebc_enabled": bool(value & 0x0008),  # Bit 3
        "rda_log_data_enabled": bool(value & 0x0010),  # Bit 4
        "time_series_recording": bool(value & 0x0020),  # Bit 5
    }


# Table IV RDA Status Data (Message Type 2)
# pages 3-12 to 3-16
MSG_2 = OrderedDict(
    [
        ("rda_status", CODE2),  # HW 1
        ("operability_status", CODE2),  # HW 2
        ("control_status", CODE2),  # HW 3
        ("aux_power_gen_state", CODE2),  # HW 4
        ("avg_xmtr_power", UINT2),  # HW 5
        ("horiz_ref_calib_corr", SINT2),  # HW 6
        ("data_xmission_enabled", CODE2),  # HW 7
        ("vcp_number", SINT2),  # HW 8
        ("rda_control_auth", CODE2),  # HW 9
        ("rda_build_number", UINT2),  # HW 10
        ("operational_mode", CODE2),  # HW 11
        ("super_res_status", CODE2),  # HW 12
        ("cmd_status", CODE2),  # HW 13
        ("rda_scan_data_flags", CODE2),  # HW 14: AVSET/EBC bits
    ]
)
LEN_MSG_2 = struct.calcsize(_get_fmt_string(MSG_2, byte_order=">"))

MSG_18 = OrderedDict(
    [
        ("adap_file_name", {"fmt": "12s"}),
        ("adap_format", {"fmt": "4s"}),
        ("adap_revision", {"fmt": "4s"}),
        ("adap_date", {"fmt": "12s"}),
        ("adap_time", {"fmt": "12s"}),
        ("k1", FLT4),
        ("az_lat", FLT4),
        ("k3", FLT4),
        ("el_lat", FLT4),
        ("park_az", FLT4),
        ("park_el", FLT4),
        ("a_fuel_conv0", FLT4),
        ("a_fuel_conv1", FLT4),
        ("a_fuel_conv2", FLT4),
        ("a_fuel_conv3", FLT4),
        ("a_fuel_conv4", FLT4),
        ("a_fuel_conv5", FLT4),
        ("a_fuel_conv6", FLT4),
        ("a_fuel_conv7", FLT4),
        ("a_fuel_conv8", FLT4),
        ("a_fuel_conv9", FLT4),
        ("a_fuel_conv10", FLT4),
        ("a_min_shelter_temp", FLT4),
        ("a_max_shelter_temp", FLT4),
        ("a_min_shelter_ac_temp_diff", FLT4),
        ("a_max_xmtr_air_temp", FLT4),
        ("a_max_rad_temp", FLT4),
        ("a_max_rad_temp_rise", FLT4),
        ("ped_28v_reg_lim", FLT4),
        ("ped_5v_reg_lim", FLT4),
        ("ped_15v_reg_lim", FLT4),
        ("a_min_gen_room_temp", FLT4),
        ("a_max_gen_room_temp", FLT4),
        ("dau_5v_reg_lim", FLT4),
        ("dau_15v_reg_lim", FLT4),
        ("dau_28v_reg_lim", FLT4),
        ("en_5v_reg_lim", FLT4),
        ("en_5v_nom_volts", FLT4),
        ("rpg_co_located", {"fmt": "4s"}),
        ("spec_filter_installed", {"fmt": "4s"}),
        ("tps_installed", {"fmt": "4s"}),
        ("rms_installed", {"fmt": "4s"}),
        ("a_hvdl_tst_int", UINT4),
        ("a_rpg_lt_int", UINT4),
        ("a_min_stab_util_pwr_time", UINT4),
        ("a_gen_auto_exer_interval", UINT4),
        ("a_util_pwr_sw_req_interval", UINT4),
        ("a_low_fuel_level", FLT4),
        ("config_chan_number", UINT4),
        ("a_rpg_link_type", UINT4),
        ("redundant_chan_config", UINT4),
    ]
)
for i in np.arange(104):
    MSG_18[f"atten_table_{i:03d}"] = FLT4
MSG_18.update(
    [
        ("spare_01", {"fmt": "24s"}),
        ("path_losses_07", FLT4),
        ("spare_02", {"fmt": "12s"}),
        ("path_losses_11", FLT4),
        ("spare_03", {"fmt": "4s"}),
        ("path_losses_13", FLT4),
        ("path_losses_14", FLT4),
        ("spare_04", {"fmt": "16s"}),
        ("path_losses_19", FLT4),
        ("spare_05", {"fmt": "32s"}),
    ]
)
for i in np.arange(28, 48):
    MSG_18[f"path_losses_{i:02d}"] = FLT4
MSG_18.update(
    [
        ("h_coupler_cw_loss", FLT4),
        ("v_coupler_xmt_loss", FLT4),
        ("path_losses_50", FLT4),
        ("spare_06", {"fmt": "4s"}),
        ("path_losses_52", FLT4),
        ("v_coupler_cw_loss", FLT4),
        ("path_losses_54", FLT4),
        ("spare_07", {"fmt": "12s"}),
        ("path_losses_58", FLT4),
        ("path_losses_59", FLT4),
        ("path_losses_60", FLT4),
        ("path_losses_61", FLT4),
        ("spare_08", {"fmt": "4s"}),
        ("path_losses_63", FLT4),
        ("path_losses_64", FLT4),
        ("path_losses_65", FLT4),
        ("path_losses_66", FLT4),
        ("path_losses_67", FLT4),
        ("path_losses_68", FLT4),
        ("path_losses_69", FLT4),
        ("chan_cal_diff", FLT4),
        ("spare_09", {"fmt": "4s"}),
        ("log_amp_factor_1", FLT4),
        ("log_amp_factor_2", FLT4),
        ("v_ts_cw", FLT4),
    ]
)
for i in np.arange(13):
    MSG_18[f"rnscale_{i:02d}"] = FLT4
for i in np.arange(13):
    MSG_18[f"atmos_{i:02d}"] = FLT4
for i in np.arange(12):
    MSG_18[f"el_index_{i:02d}"] = FLT4
MSG_18.update(
    [
        ("tfreq_mhz", UINT4),
        ("base_data_tcn", FLT4),
        ("refl_data_tover", FLT4),
        ("tar_h_dbz0_lp", FLT4),
        ("tar_v_dbz0_lp", FLT4),
        ("init_phi_dp", UINT4),
        ("norm_init_phi_dp", UINT4),
        ("lx_lp", FLT4),
        ("lx_sp", FLT4),
        ("meteor_param", FLT4),
        ("beamwidth", FLT4),
        ("antenna_gain", FLT4),
        ("spare_10", {"fmt": "4s"}),
        ("vel_maint_limit", FLT4),
        ("wth_maint_limit", FLT4),
        ("vel_degrad_limit", FLT4),
        ("wth_degrad_limit", FLT4),
        ("h_noisetemp_degrad_limit", FLT4),
        ("h_noisetemp_maint_limit", FLT4),
        ("v_noisetemp_degrad_limit", FLT4),
        ("v_noisetemp_maint_limit", FLT4),
        ("kly_degrade_limit", FLT4),
        ("ts_coho", FLT4),
        ("h_ts_cw", FLT4),
        ("ts_rf_sp", FLT4),
        ("ts_rf_lp", FLT4),
        ("ts_stalo", FLT4),
        ("ame_h_noise_enr", FLT4),
        ("xmtr_peak_pwr_high_limit", FLT4),
        ("xmtr_peak_pwr_low_limit", FLT4),
        ("h_dbz0_delta_limit", FLT4),
        ("threshold1", FLT4),
        ("threshold2", FLT4),
        ("clut_supp_dgrad_lim", FLT4),
        ("clut_supp_maint_lim", FLT4),
        ("range0_value", FLT4),
        ("xmtr_pwr_mtr_scale", FLT4),
        ("v_dbz0_delta_limit", FLT4),
        ("tar_h_dbz0_sp", FLT4),
        ("tar_v_dbz0_sp", FLT4),
        ("deltaprf", UINT4),
        ("spare_11", {"fmt": "8s"}),
        ("tau_sp", UINT4),
        ("tau_lp", UINT4),
        ("nc_dead_value", UINT4),
        ("tau_rf_sp", UINT4),
        ("tau_rf_lp", UINT4),
        ("seg1lim", FLT4),
        ("slatsec", FLT4),
        ("slonsec", FLT4),
        ("spare_12", {"fmt": "4s"}),
        ("slatdeg", UINT4),
        ("slatmin", UINT4),
        ("slondeg", UINT4),
        ("slonmin", UINT4),
        ("slatdir", {"fmt": "4s"}),
        ("slondir", {"fmt": "4s"}),
        ("spare_13", {"fmt": "4s"}),
        ("vcpat_11", {"fmt": "1172s"}),
        ("vcpat_21", {"fmt": "1172s"}),
        ("vcpat_31", {"fmt": "1172s"}),
        ("vcpat_32", {"fmt": "1172s"}),
        ("vcpat_300", {"fmt": "1172s"}),
        ("vcpat_301", {"fmt": "1172s"}),
        ("az_correction_factor", FLT4),
        ("el_correction_factor", FLT4),
        ("site_name", {"fmt": "4s"}),
        ("ant_manual_setup_ielmin", SINT4),
        ("ant_manual_setup_ielmax", SINT4),
        ("ant_manual_setup_fazvelmax", SINT4),
        ("ant_manual_setup_felvelmax", SINT4),
        ("ant_manual_setup_ignd_hgt", SINT4),
        ("ant_manual_setup_irad_hgt", SINT4),
        ("spare_14", {"fmt": "300s"}),
        ("rvp8nv_iwaveguide_lenght", UINT4),
        ("spare_15", {"fmt": "44s"}),
        ("vel_data_tover", FLT4),
        ("width_data_tover", FLT4),
        ("spare_16", {"fmt": "12s"}),
        ("doppler_range_start", FLT4),
        ("max_el_index", UINT4),
        ("seg2lim", FLT4),
        ("seg3lim", FLT4),
        ("seg4lim", FLT4),
        ("nbr_el_segments", UINT4),
        ("h_noise_long", FLT4),
        ("ant_noise_temp", FLT4),
        ("h_noise_short", FLT4),
        ("h_noise_tolerance", FLT4),
        ("min_h_dyn_range", FLT4),
        ("gen_installed", {"fmt": "4s"}),
        ("gen_exercise", {"fmt": "4s"}),
        ("v_noise_tolerance", FLT4),
        ("min_v_dyn_range", FLT4),
        ("zdr_bias_dgrad_lim", FLT4),
        ("spare_17", {"fmt": "16s"}),
        ("v_noise_long", FLT4),
        ("v_noise_short", FLT4),
        ("zdr_data_tover", FLT4),
        ("phi_data_tover", FLT4),
        ("rho_data_tover", FLT4),
        ("stalo_power_dgrad_limit", FLT4),
        ("stalo_power_maint_limit", FLT4),
        ("min_h_pwr_sense", FLT4),
        ("min_v_pwr_sense", FLT4),
        ("h_pwr_sense_offset", FLT4),
        ("v_pwr_sense_offset", FLT4),
        ("ps_gain_ref", FLT4),
        ("rf_pallet_broad_loss", FLT4),
        ("zdr_check_threshold", FLT4),
        ("phi_check_threshold", FLT4),
        ("rho_check_threshold", FLT4),
        ("spare_18", {"fmt": "52s"}),
        ("ame_ps_tolerance", FLT4),
        ("ame_max_temp", FLT4),
        ("ame_min_temp", FLT4),
        ("rcvr_mod_max_temp", FLT4),
        ("rcvr_mod_min_temp", FLT4),
        ("bite_mod_max_temp", FLT4),
        ("bite_mod_min_temp", FLT4),
        ("default_polarization", UINT4),
        ("tr_limit_dgrad_limit", FLT4),
        ("tr_limit_fail_limit", FLT4),
        ("spare_19", {"fmt": "8s"}),
        ("ame_current_tolerance", FLT4),
        ("h_only_polarization", UINT4),
        ("v_only_polarization", UINT4),
        ("spare_20", {"fmt": "8s"}),
        ("reflector_bias", FLT4),
        ("a_min_shelter_temp_warn", FLT4),
        ("spare_21", {"fmt": "432s"}),
    ]
)
LEN_MSG_18 = struct.calcsize(_get_fmt_string(MSG_18, byte_order=">"))

DATA_BLOCK_HEADER = OrderedDict(
    [("block_type", string_dict(1)), ("data_name", string_dict(3))]
)
LEN_DATA_BLOCK_HEADER = struct.calcsize(
    _get_fmt_string(DATA_BLOCK_HEADER, byte_order=">")
)


# Table XVII-B Data Block (Descriptor of Generic Data Moment Type)
# pages 3-90 and 3-91
GENERIC_DATA_BLOCK = OrderedDict(
    [
        ("reserved", UINT4),
        ("ngates", UINT2),
        ("first_gate", SINT2),
        ("gate_spacing", SINT2),
        ("thresh", SINT2),
        ("snr_thres", SINT2),
        ("flags", CODE1),
        ("word_size", UINT1),
        ("scale", FLT4),
        ("offset", FLT4),
        # then data
    ]
)
LEN_GENERIC_DATA_BLOCK = struct.calcsize(
    _get_fmt_string(GENERIC_DATA_BLOCK, byte_order=">")
)

# Table XVII-E Data Block (Volume Data Constant Type)
# page 3-92
VOLUME_DATA_BLOCK = OrderedDict(
    [
        ("lrtup", UINT2),
        ("version_major", UINT1),
        ("version_minor", UINT1),
        ("lat", FLT4),
        ("lon", FLT4),
        ("height", SINT2),
        ("feedhorn_height", UINT2),
        ("refl_calib", FLT4),
        ("power_h", FLT4),
        ("power_v", FLT4),
        ("diff_refl_calib", FLT4),
        ("init_phase", FLT4),
        ("vcp", UINT2),
        ("spare", {"fmt": "2s"}),
    ]
)
LEN_VOLUME_DATA_BLOCK = struct.calcsize(
    _get_fmt_string(VOLUME_DATA_BLOCK, byte_order=">")
)

# Table XVII-F Data Block (Elevation Data Constant Type)
# page 3-93
ELEVATION_DATA_BLOCK = OrderedDict(
    [
        ("lrtup", UINT2),
        ("atmos", SINT2),
        ("refl_calib", FLT4),
    ]
)
LEN_ELEVATION_DATA_BLOCK = struct.calcsize(
    _get_fmt_string(ELEVATION_DATA_BLOCK, byte_order=">")
)

# Table XVII-H Data Block (Radial Data Constant Type)
# pages 3-93
RADIAL_DATA_BLOCK = OrderedDict(
    [
        ("lrtup", UINT2),
        ("unambig_range", SINT2),
        ("noise_h", FLT4),
        ("noise_v", FLT4),
        ("nyquist_vel", SINT2),
        ("spare", {"fmt": "2s"}),
    ]
)
LEN_RADIAL_DATA_BLOCK = struct.calcsize(
    _get_fmt_string(RADIAL_DATA_BLOCK, byte_order=">")
)
# only unambig_range (6-7) and nyquist_vel (16-17), read for every ray
RAD_PER_RAY = struct.Struct(">6xh8xh")

DATA_BLOCK_CONSTANT_IDENTIFIERS = OrderedDict(
    [
        ("VOL", VOLUME_DATA_BLOCK),
        ("ELV", ELEVATION_DATA_BLOCK),
        ("RAD", RADIAL_DATA_BLOCK),
    ]
)

DATA_BLOCK_VARIABLE_IDENTIFIERS = OrderedDict(
    [
        ("REF", GENERIC_DATA_BLOCK),
        ("VEL", GENERIC_DATA_BLOCK),
        ("SW ", GENERIC_DATA_BLOCK),
        ("ZDR", GENERIC_DATA_BLOCK),
        ("PHI", GENERIC_DATA_BLOCK),
        ("RHO", GENERIC_DATA_BLOCK),
        ("CFP", GENERIC_DATA_BLOCK),
    ]
)

DATA_BLOCK_TYPE_IDENTIFIER = OrderedDict(
    [
        ("R", DATA_BLOCK_CONSTANT_IDENTIFIERS),
        ("D", DATA_BLOCK_VARIABLE_IDENTIFIERS),
    ]
)


#: ``units`` of the values of ``/radar_parameters``
_RADAR_PARAMETERS_UNITS = {
    "radar_antenna_gain_h": "dB",
    "radar_beam_width_h": "degrees",
}


def _msg_18_value(msg_18, name, low, high):
    """Value of the adaptation data, None outside the range from low to high.

    The ICD changed the message several times, and some files have zeros in it.
    """
    value = msg_18[name] if msg_18 else None
    return value if value is not None and low <= value <= high else None


class NexradLevel2ArrayWrapper(BackendArray):
    """Wraps array of NexradLevel2 data."""

    def __init__(self, datastore, name, var):
        self.datastore = datastore
        self.group = datastore._group
        self.name = name
        # get rays and bins
        # retrieve number of intermediate records between record_number and record_end
        intermediate = [
            0
            for irec in datastore.ds["intermediate_records"]
            if irec["record_number"] <= datastore.ds["record_end"]
        ]
        nrays = (
            datastore.ds["record_end"]
            - datastore.ds["record_number"]
            + 1
            - len(intermediate)
        )
        nbins = max([v["ngates"] for k, v in datastore.ds["sweep_data"].items()])
        word_size = datastore.ds["sweep_data"][name]["word_size"]
        width = {8: 1, 16: 2}[word_size]
        self.dtype = np.dtype(f">u{width}")
        self.shape = (nrays, nbins)
        mask_and_scale = datastore.mask_and_scale
        if isinstance(mask_and_scale, Mapping):
            mask_and_scale = mask_and_scale.get(nexrad_mapping.get(name, name), True)
        # range folded is merged into below threshold (``_FillValue``) when
        # masking, so both special codes decode to NaN
        self.mask_range_folded = mask_and_scale is None or bool(mask_and_scale)

    def _getitem(self, key):
        with self.datastore.lock:
            # read the data if not available
            try:
                data = self.datastore.ds["sweep_data"][self.name]["data"]
            except KeyError:
                self.datastore.root.get_data(self.group, self.name)
                data = self.datastore.ds["sweep_data"][self.name]["data"]
            # see 3.2.4.17.6 Table XVII-I Data Moment Characteristics and Conversion for Data Names
            word_size = self.datastore.ds["sweep_data"][self.name]["word_size"]
            data = np.vstack(data)
            # only 2-byte PHI (10 bits) and ZDR (11 bits) use part of the word
            masks = {"PHI": 0x3FF, "ZDR": 0x7FF}
            if word_size == 16 and self.name in masks:
                data &= np.uint16(masks[self.name])
            if self.mask_range_folded:
                first_data = CFP_FIRST_DATA if self.name == "CFP" else RANGE_FOLDED + 1
                data[data < first_data] = BELOW_THRESHOLD
            if data.shape[1] < self.shape[1]:
                data = np.pad(
                    data,
                    ((0, 0), (0, self.shape[1] - data.shape[1])),
                    mode="constant",
                    constant_values=BELOW_THRESHOLD,
                )
            return data[key]

    def __getitem__(self, key):
        return indexing.explicit_indexing_adapter(
            key,
            self.shape,
            indexing.IndexingSupport.BASIC,
            self._getitem,
        )


class NexradLevel2Store(_ManagedStoreMixin, AbstractDataStore):
    def __init__(self, manager, cut, group, moments, lock, mask_and_scale):
        self._manager = manager
        self._group = cut
        self._sweep_number = group
        self._moments = moments
        self._filename = self.filename
        self.lock = ensure_lock(lock)
        self.mask_and_scale = mask_and_scale

    @classmethod
    def open(
        cls, filename, mode="r", group=None, lock=None, mask_and_scale=True, **kwargs
    ):
        stores = cls.open_groups(
            filename, [group], mode, lock, mask_and_scale, single=True, **kwargs
        )
        return next(iter(stores.values()))

    @classmethod
    def open_groups(
        cls,
        filename,
        groups,
        mode="r",
        lock=None,
        mask_and_scale=True,
        *,
        single=False,
        **kwargs,
    ):
        if lock is None:
            lock = NEXRADL2_LOCK
        # xarray deep-copies the lazy arrays with everything they refer to:
        # this copies a file-like object every time, but never bytes
        filename = _as_bytes(filename)
        manager = CachingFileManager(
            NEXRADLevel2File, filename, mode=mode, kwargs=kwargs
        )
        with manager.acquire_context() as root:
            by_cut = root.range_groups()
            lookup = {
                group: (cut, moments if len(parts) > 1 else None)
                for cut, parts in by_cut.items()
                for group, moments in parts.items()
            }
            stores = {}
            for path in groups:
                match = (
                    re.fullmatch(r"/?sweep_([0-9]+)", path)
                    if isinstance(path, str)
                    else None
                )
                if not match:
                    raise ValueError(
                        f"Expected a NEXRAD sweep group like 'sweep_0', got {path!r}"
                    )
                number = int(match[1])
                if single:
                    if number not in lookup:
                        raise KeyError(f"No sweep_{number} in this NEXRAD volume")
                    cut, _ = lookup[number]
                    siblings = [n for n in by_cut[cut] if n != number]
                    if siblings and number == next(iter(by_cut[cut])):
                        names = ", ".join(f"sweep_{n}" for n in siblings)
                        warnings.warn(
                            f"The recorded cut for {path} contains moments "
                            "on different range grids. "
                            f"Open {names} for the other moments, or use "
                            f"open_datatree(..., sweep={cut}) for the whole cut.",
                            NexradSplitCutWarning,
                            stacklevel=_external_stacklevel(),
                        )
                    selected = [number]
                else:
                    if number not in by_cut:
                        raise KeyError(
                            f"No recorded cut {number} in this NEXRAD volume"
                        )
                    selected = by_cut[number]
                    if not selected:
                        warnings.warn(
                            f"Recorded cut {number} contains no radar moments",
                            UserWarning,
                            stacklevel=_external_stacklevel(),
                        )
                        continue
                for group in selected:
                    cut, moments = lookup[group]
                    stores[f"sweep_{group}"] = cls(
                        manager, cut, group, moments, lock, mask_and_scale
                    )
        if not stores:
            manager.close()
        return stores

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
            if self._moments is not None:
                ds = dict(
                    ds, sweep_data={k: ds["sweep_data"][k] for k in self._moments}
                )
        return ds

    @property
    def ds(self):
        return self._acquire()

    def open_store_variable(self, name, var):
        dim = "azimuth"

        array = NexradLevel2ArrayWrapper(self, name, var)
        data = indexing.LazilyOuterIndexedArray(array)
        encoding = {"group": self._sweep_number}
        # paths only, like xarray: not the content of the file
        if isinstance(self._filename, (str, os.PathLike)):
            encoding["source"] = self._filename

        mname = nexrad_mapping.get(name, name)
        mapping = sweep_vars_mapping.get(mname, {})
        attrs = {key: mapping[key] for key in moment_attrs if key in mapping}
        attrs["scale_factor"] = 1.0 / var["scale"]
        attrs["add_offset"] = -var["offset"] / var["scale"]
        # below threshold (and range folded, see NexradLevel2ArrayWrapper)
        attrs["_FillValue"] = BELOW_THRESHOLD
        # the raw codes keep range folded: describe the code (note 21; the low
        # CFP codes have other meanings)
        if name != "CFP" and not array.mask_range_folded:
            attrs["flag_values"] = np.array([RANGE_FOLDED], dtype=array.dtype.type)
            attrs["flag_meanings"] = "range_folded"
        # the raw codes keep the clutter filter flags: describe them (note 30)
        if name == "CFP" and not array.mask_range_folded:
            attrs["flag_values"] = np.array(list(CFP_FLAGS), dtype=array.dtype.type)
            attrs["flag_meanings"] = " ".join(CFP_FLAGS.values())
        attrs["coordinates"] = (
            "elevation azimuth range latitude longitude altitude time"
        )
        return mname, Variable((dim, "range"), data, attrs, encoding)

    def open_store_coordinates(self):
        # msg_31_header is compacted past interior gaps; translate label -> position.
        header_idx = sorted(self.root.data).index(self._group)
        msg_31_header = self.root.msg_31_header[header_idx]
        msg_31_data_header = self.root.msg_31_data_header[self._group]
        # check message type
        msg_type = msg_31_data_header["msg_type"]
        if msg_type == 1:
            angle_scale = 180 / (4096 * 8.0)
        else:
            angle_scale = 1.0
        # azimuth/elevation
        azimuth = np.array([ms["azimuth_angle"] for ms in msg_31_header]) * angle_scale
        elevation = (
            np.array([ms["elevation_angle"] for ms in msg_31_header]) * angle_scale
        )

        # time
        # date is 1-based (1 -> 1970-01-01T00:00:00), so we need to subtract 1
        date = (np.array([ms["collect_date"] for ms in msg_31_header]) - 1) * 86400e3
        milliseconds = np.array([ms["collect_ms"] for ms in msg_31_header])
        rtime = date + milliseconds
        time_prefix = "milli"
        rtime_attrs = get_time_attrs(date_unit=f"{time_prefix}seconds")

        # site coords
        vol = self.ds["sweep_constant_data"]["VOL"]
        lon, lat, alt = vol["lon"], vol["lat"], vol["height"] + vol["feedhorn_height"]

        # All moments in this output group share the same native gate centers.
        sweep_data = next(iter(self.ds["sweep_data"].values()))
        first_gate = sweep_data["first_gate"]
        gate_spacing = sweep_data["gate_spacing"]
        ngates = max([v["ngates"] for k, v in self.ds["sweep_data"].items()])
        rng = first_gate + gate_spacing * np.arange(ngates, dtype="float32")
        # Even a one-gate moment has a declared spacing in the header.
        range_attrs = get_range_attrs(
            first_gate + gate_spacing * np.arange(2, dtype="float32")
        )

        encoding = {"group": self._sweep_number}
        dim = "azimuth"
        sweep_mode = "azimuth_surveillance"
        sweep_number = self._sweep_number
        prt_mode = "not_set"
        follow_mode = "not_set"

        if self.root.msg_5:
            elev_data = self.root.msg_5["elevation_data"]
        else:
            elev_data = False
        # in some cases msg_5 doesn't contain meaningful data
        # we extract the needed values from the data header instead
        cut = _msg_5_cut(self.ds.get("msg_31_header"), elev_data)
        if cut is not None:
            fixed_angle = cut["elevation_angle"]
        else:
            fixed_angle = elevation[0]

        # nyquist velocity and unambiguous range of each ray (see get_data_header),
        # scaled by 0.01 m s-1 and 0.1 km
        nyquist = np.array([ms.get("nyquist_vel", 0) for ms in msg_31_header]) / 100.0
        unambiguous_range = (
            np.array([ms.get("unambig_range", 0) for ms in msg_31_header]) * 100.0
        )
        # surveillance-only MSG_1 cuts carry zero values
        nyquist[nyquist <= 0] = np.nan
        unambiguous_range[unambiguous_range <= 0] = np.nan

        coords = {
            "azimuth": Variable((dim,), azimuth, get_azimuth_attrs(), encoding),
            "elevation": Variable((dim,), elevation, get_elevation_attrs(), encoding),
            "time": Variable((dim,), rtime, rtime_attrs, encoding),
            "range": Variable(("range",), rng, range_attrs),
            "longitude": Variable((), lon, get_longitude_attrs()),
            "latitude": Variable((), lat, get_latitude_attrs()),
            "altitude": Variable((), alt, get_altitude_attrs()),
            "sweep_mode": Variable((), sweep_mode),
            "sweep_number": Variable((), sweep_number),
            "prt_mode": Variable((), prt_mode),
            "follow_mode": Variable((), follow_mode),
            "sweep_fixed_angle": Variable((), fixed_angle),
            "nyquist_velocity": Variable((dim,), nyquist, get_nyquist_velocity_attrs()),
            "unambiguous_range": Variable(
                (dim,), unambiguous_range, get_unambiguous_range_attrs()
            ),
        }

        # transmitter frequency of the volume, 2.7 to 3.0 GHz (ICD Table XV)
        frequency = _msg_18_value(self.root.msg_18, "tfreq_mhz", 2700, 3000)
        if frequency is not None:
            coords["frequency"] = Variable(
                ("frequency",),
                np.array([frequency * 1e6], dtype="float32"),
                get_frequency_attrs(),
            )

        return coords

    def get_variables(self):
        return FrozenDict(
            (k1, v1)
            for k1, v1 in {
                **dict(
                    self.open_store_variable(k, v)
                    for k, v in self.ds["sweep_data"].items()
                ),
                **self.open_store_coordinates(),
            }.items()
        )

    def get_radar_parameters(self):
        """Antenna gain (dB) and beam width (degrees) of the adaptation data (Message
        18, ICD 2620002AA Table XV), with their xradar names.

        The message has one value of each for the antenna, they are given for the
        horizontal channel. Values outside a plausible range are left out: the field
        of the beam width is a spare in the current ICD, with 0 in recent files.
        """
        parameters = {}
        for name, field, low, high in (
            ("radar_antenna_gain_h", "antenna_gain", 30.0, 60.0),
            ("radar_beam_width_h", "beamwidth", 0.1, 10.0),
        ):
            value = _msg_18_value(self.root.msg_18, field, low, high)
            if value is not None:
                parameters[name] = float(value)
        return FrozenDict(parameters)

    def get_calibration_parameters(self):
        """Radar calibration values of the sweep, with CfRadial 2.1 names (Section 7.3).

        From the MSG_31 VOL (volume) and RAD (radial) data blocks, ICD 2620002
        Table XVII-E and XVII-H:

        - ``xmit_power_h/v``: SHV transmitter power in kW, as dBm, of the first
          radial of the sweep (it varies between cuts and within a cut),
        - ``noise_hc/vc``: measured noise level in dBm of the first radial of
          the sweep (it varies between cuts, it is no system constant),
        - ``system_phidp``: initial system differential phase in degrees.

        Blocks which are missing (legacy MSG_1 files have no RAD block) and
        values outside the ranges of the ICD (e.g. from zero-filled blocks) are
        left out.
        """
        constants = self.ds["sweep_constant_data"]
        vol = constants.get("VOL", {})
        rad = constants.get("RAD", {})

        def valid(value, low, high):
            return value is not None and np.isfinite(value) and low <= value <= high

        calibration = {}
        for pol in ("h", "v"):
            power = vol.get(f"power_{pol}")
            if valid(power, 0.0, 999.9) and power > 0:
                # kW -> dBm
                calibration[f"xmit_power_{pol}"] = float(10 * np.log10(power * 1e6))
            noise = rad.get(f"noise_{pol}")
            if valid(noise, -100.0, -50.0):
                calibration[f"noise_{pol}c"] = float(noise)
        phase = vol.get("init_phase")
        if valid(phase, 0.0, 360.0):
            calibration["system_phidp"] = float(phase)
        return FrozenDict(calibration)

    def get_attrs(self):
        attrs = {}

        vh = self.root.volume_header
        attrs["instrument_name"] = vh["icao"].decode() if vh else "UNKNOWN"

        if self.root.msg_5:
            attrs.update(self._attrs_from_msg_5(self.root.msg_5))

        msg_2 = self.root.msg_2
        if msg_2:
            attrs.update(self._attrs_from_msg_2(msg_2))

        # Preserve the wire elevation number on split grids and whenever
        # skipped or split cuts make it differ from the output group number.
        elevation_number = self.ds["msg_31_header"]["elevation_number"]
        if (
            self._moments is not None
            or self._sweep_number != self._group
            or elevation_number != self._group + 1
        ):
            attrs["nexrad_elevation_number"] = elevation_number
        return FrozenDict(attrs)

    @staticmethod
    def _attrs_from_msg_5(msg_5):
        """Extract root attributes from MSG_5 (VCP definition)."""
        supplemental = msg_5.get("vcp_supplemental_decoded", {})
        sequencing = msg_5.get("vcp_sequencing_decoded", {})
        vel_res = msg_5.get("doppler_velocity_resolution", 0)
        pw = msg_5.get("pulse_width", 0)
        return {
            "scan_name": f"VCP-{msg_5['pattern_number']}",
            "dynamic_scan_type": _get_dynamic_scan_type(supplemental),
            "mpda_vcp": supplemental.get("mpda_vcp", False),
            "base_tilt_vcp": supplemental.get("base_tilt_vcp", False),
            "num_base_tilts": supplemental.get("num_base_tilts", 0),
            "vcp_truncated": sequencing.get("truncated_vcp", False),
            "vcp_sequence_active": sequencing.get("sequence_active", False),
            "number_elevation_cuts": msg_5.get("number_elevation_cuts", 0),
            "doppler_velocity_resolution": 0.5 if vel_res == 2 else 1.0,
            # ICD MSG_5 HW6: 2=short, 4=long
            "vcp_pulse_width": "short" if pw == 2 else "long" if pw == 4 else str(pw),
        }

    @staticmethod
    def _attrs_from_msg_2(msg_2):
        """Extract root attributes from MSG_2 (RDA Status)."""
        flags = msg_2.get("rda_scan_data_flags_decoded", {})
        return {
            "avset_enabled": flags.get("avset_enabled", False),
            "ebc_enabled": flags.get("ebc_enabled", False),
            "super_res_status": msg_2.get("super_res_status", 0),
            "rda_build_number": msg_2.get("rda_build_number", 0),
            "operational_mode": msg_2.get("operational_mode", 0),
        }


class NexradLevel2BackendEntrypoint(BackendEntrypoint):
    """
    Xarray BackendEntrypoint for NEXRAD Level2 Data
    """

    description = "Open NEXRAD Level2 files in Xarray"
    url = "tbd"
    supports_groups = True

    def guess_can_open(self, filename_or_obj):
        """NEXRAD Level II archive (``AR2V`` / ``ARCHIVE2`` volume header)."""
        if _input_kind(filename_or_obj) not in ("path", "bytes", "chunks"):
            return False
        head = _read_head(filename_or_obj, 8)
        return head is not None and head.startswith(_VOLUME_HEADER_PREFIXES)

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
        group=None,
        lock=None,
        ray_dim=None,
        first_dim=None,
        reindex_coord=None,
        reindex_angle=False,
        fix_second_angle=False,
        site_as_coords=True,
        optional=True,
    ):
        """Open one sweep group of a NEXRAD Level II file as :py:class:`xarray.Dataset`.

        The other keyword arguments are documented in
        :meth:`open_groups_as_dict`, with two differences: the site keyword
        here is ``site_as_coords``, and ``sweep``, ``optional_groups`` and
        ``incomplete_sweep`` are not accepted.

        Parameters
        ----------
        group : str
            Output group to open, ``"sweep_N"`` or ``"/sweep_N"`` (required),
            named as in the DataTree. Output groups are numbered one per range
            grid, while ``sweep`` of :meth:`open_groups_as_dict` counts
            recorded cuts; see there.
        """
        ray_dim = _deprecate_first_dim(first_dim, ray_dim)
        ray_dim = _validate_ray_dim(ray_dim)

        store = NexradLevel2Store.open(
            filename_or_obj,
            group=group,
            lock=lock,
            mask_and_scale=mask_and_scale,
            loaddata=False,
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

        # reassign azimuth/elevation/time coordinates
        ds = ds.assign_coords({"azimuth": ds.azimuth})
        ds = ds.assign_coords({"elevation": ds.elevation})
        ds = ds.assign_coords({"time": ds.time})

        ds.encoding["engine"] = "nexradlevel2"

        # handle duplicates and reindex
        reindex_coord = _get_reindex_coord(reindex_coord, reindex_angle)
        if decode_coords and reindex_coord:
            ds = _apply_reindex_coord(ds, reindex_coord)

        # handling first dimension
        dim0 = "elevation" if ds.sweep_mode.load() == "rhi" else "azimuth"

        # todo: could be optimized
        if ray_dim == "time":
            ds = ds.swap_dims({dim0: "time"})
            ds = ds.sortby("time")
        else:
            ds = ds.sortby(dim0)

        # assign geo-coords
        ds = _apply_site_as_coords(ds, site_as_coords)
        ds.attrs.update(store.get_radar_parameters())
        ds.attrs.update(store.get_calibration_parameters())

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
        sweep=None,
        ray_dim=None,
        first_dim=None,
        reindex_coord=None,
        reindex_angle=False,
        fix_second_angle=False,
        site_coords=True,
        optional=True,
        optional_groups=False,
        incomplete_sweep="drop",
        lock=None,
    ):
        ray_dim = _deprecate_first_dim(first_dim, ray_dim)
        ray_dim = _validate_ray_dim(ray_dim)

        # Handle list/tuple of chunk files or bytes
        if isinstance(filename_or_obj, (list, tuple)):
            filename_or_obj = _concatenate_chunks(filename_or_obj)
            if not filename_or_obj[:4].startswith(_VOLUME_HEADER_PREFIX):
                raise ValueError(
                    "No chunk contains a volume header (AR2V prefix). "
                    "The first chunk must be the S file (volume scan start) "
                    "which contains the volume header and metadata."
                )
        else:
            # read a stream once, for the metadata and for the sweeps
            filename_or_obj = _as_bytes(filename_or_obj)

        # Single metadata read. Reading incomplete_sweeps triggers
        # data_header parsing and populates nex.data — needed for
        # present_keys below.
        with NEXRADLevel2File(filename_or_obj, loaddata=False) as nex:
            incomplete = nex.incomplete_sweeps
            # 001 to 999, rolled over; 0 if the volume header field is not a number
            extension = nex.volume_header["extension"]
            volume_number = int(extension) if extension.isdigit() else 0
            # Use sparse sweep keys: upstream-dropped interior cuts leave
            # gaps like [0..9, 11] that range(act_sweeps) would mis-index.
            # See #361.
            present_keys = sorted(nex.data)
            # a restarted cut is recorded twice with one elevation number
            act_sweeps = len(
                {rays[0]["elevation_number"] for rays in nex.msg_31_header}
            )
            elev_data = nex.msg_5.get("elevation_data", []) if nex.msg_5 else []
            # nominal azimuth spacing of the incomplete sweeps, used for
            # padding; msg_31_header is compacted past interior gaps:
            # label -> position
            # Message 1 radials have no such field, they are 1 deg (code 2)
            angle_resolution = {
                sw: _AZIMUTH_RESOLUTION.get(
                    nex.msg_31_header[pos][0].get("azimuth_resolution", 2)
                )
                for pos, sw in enumerate(present_keys)
                if sw in incomplete and nex.msg_31_header[pos]
            }

        if sweep is not None:
            sweeps = _resolve_sweeps(
                sweep,
                lambda: [f"sweep_{i}" for i in present_keys],
            )
        else:
            if incomplete_sweep == "drop":
                sweeps = [f"sweep_{i}" for i in present_keys if i not in incomplete]
                if incomplete:
                    warnings.warn(
                        f"Dropped {len(incomplete)} incomplete sweep(s): "
                        f"recorded cut(s) {sorted(incomplete)}. "
                        "Use incomplete_sweep='pad' to include them with "
                        "NaN-filled rays.",
                        UserWarning,
                        stacklevel=_external_stacklevel(),
                    )
            elif incomplete_sweep == "pad":
                sweeps = [f"sweep_{i}" for i in present_keys]
            else:
                raise ValueError(
                    f"Invalid incomplete_sweep={incomplete_sweep!r}. "
                    "Expected 'drop' or 'pad'."
                )
            if not sweeps:
                reason = (
                    "All sweeps are incomplete"
                    if present_keys
                    else "The volume contains no sweeps"
                )
                warnings.warn(
                    f"{reason}. No sweeps are returned.",
                    UserWarning,
                    stacklevel=_external_stacklevel(),
                )

        sweep_dict = open_sweeps_as_dict(
            filename_or_obj=filename_or_obj,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
            sweeps=sweeps,
            ray_dim=ray_dim,
            reindex_coord=_get_reindex_coord(reindex_coord, reindex_angle),
            fix_second_angle=fix_second_angle,
            site_as_coords=site_coords,
            optional=optional,
            # incomplete sweeps that are still selected (pad mode, or an
            # explicit `sweep=`) are padded to their nominal azimuth grid
            incomplete_sweeps=incomplete,
            angle_resolution=angle_resolution,
            lock=lock,
        )

        if not sweep_dict:
            return {"/": xr.Dataset(attrs={"actual_elevation_cuts": act_sweeps})}

        ls_ds = list(sweep_dict.values())
        # the radar parameters and calibration values come as attributes of the
        # sweeps; the root takes all attributes of the first sweep, so they are
        # taken out first (the groups are only built, with their warnings, for
        # optional_groups)
        if optional_groups:
            # without the station, which can differ between the sweeps
            radar_parameters = _get_subgroup(
                [ds.drop_vars(_STATION_VARS, errors="ignore") for ds in ls_ds],
                radar_parameters_subgroup,
                attrs=True,
                units=_RADAR_PARAMETERS_UNITS,
            )
            calibration = _get_radar_calibration(ls_ds, radar_calibration_subgroup)
        for ds in ls_ds:
            for name in [*radar_parameters_subgroup, *radar_calibration_subgroup]:
                ds.attrs.pop(name, None)
        ls_ds_with_root = [xr.Dataset()] + list(ls_ds)
        root, ls_ds_with_root = _assign_root(ls_ds_with_root)
        # Per ICD, total cuts actually recorded in the file (MSG_31 headers),
        # not user selection. Used downstream to detect AVSET truncation.
        root.attrs.pop("nexrad_elevation_number", None)
        root.attrs["actual_elevation_cuts"] = act_sweeps
        root["volume_number"] = volume_number
        groups_dict = {
            "/": root,
        }
        if optional_groups:
            groups_dict["/radar_parameters"] = radar_parameters
            groups_dict["/georeferencing_correction"] = _get_subgroup(
                ls_ds_with_root, georeferencing_correction_subgroup
            )
            groups_dict["/radar_calibration"] = calibration
        # Inject per-sweep attrs from the sweep's MSG_5_ELEV cut (ICD Table XI).
        # The elevation number is kept on groups whose number differs from it,
        # since group numbers shift after a cut with several range grids.
        for sweep_path, ds in sweep_dict.items():
            sw = ds.drop_vars(_STATION_VARS, errors="ignore").drop_attrs(deep=False)
            number = ds.attrs.get("nexrad_elevation_number")
            if number is None:
                number = int(sweep_path.split("_")[-1]) + 1
            else:
                sw.attrs["nexrad_elevation_number"] = number
            cut = _msg_5_cut({"elevation_number": number}, elev_data)
            if cut is not None:
                sw.attrs.update(_sweep_attrs_from_msg5_elev(cut))
            groups_dict[f"/{sweep_path}"] = _keep_close(sw, ds)
        return groups_dict

    def open_datatree(
        self,
        filename_or_obj,
        **kwargs,
    ):
        groups_dict = self.open_groups_as_dict(filename_or_obj, **kwargs)
        return datatree_from_dict_with_io_cleanup(groups_dict)


_NEXRAD_PARAMS_DOC = """
incomplete_sweep : {"drop", "pad"}, optional
    How to handle incomplete sweeps: the data ended mid-sweep, the
    start-of-elevation or end-of-elevation radial or radials in between are
    missing, or the radar restarted the cut (its first attempt is incomplete).
    ``"drop"`` (default) excludes them with a UserWarning; ``"pad"``
    keeps them with NaN-filled rays so the reindexed azimuth grid is
    complete.
"""

_NEXRAD_SWEEP_DOC = """
sweep : int, str, or list of int/str, optional
    Recorded cuts to select, counted from 0 in scan order. ``None``
    (default) selects all cuts. Every range grid of a selected cut is
    returned, one output group per grid, numbered in scan order. The
    string ``"sweep_N"`` names recorded cut ``N``, not the output group
    ``sweep_N``. After a cut with two range grids the two numbers differ,
    so ``sweep="sweep_N"`` and ``xr.open_dataset(..., group="sweep_N")``
    open different sweeps. The ``nexrad_elevation_number`` attribute is
    the one-based elevation number of the cut in the radial headers. It
    is set on the groups of cuts with several range grids, on the groups
    that follow such a cut, and wherever the elevation number is not the
    recorded cut number plus one (for example after a skipped cut).
"""

NexradLevel2BackendEntrypoint.open_groups_as_dict.__doc__ = _compose_docstring(
    "Open a NEXRAD Level II file as a CfRadial2-shaped dict of group datasets.\n"
    "    Accepts a single file path, a bytes buffer, or a list/tuple of LDM\n"
    "    chunk paths (the first chunk must hold the AR2V volume header).\n"
    "    For NEXRAD, ``sweep`` selects recorded cuts, not output groups.",
    REINDEX_PARAMS_DOC,
    SITE_COORDS_PARAM_DOC,
    _NEXRAD_PARAMS_DOC,
    LOCK_PARAM_DOC,
    sweep_doc=_NEXRAD_SWEEP_DOC,
)
NexradLevel2BackendEntrypoint.open_datatree.__doc__ = (
    "Open a NEXRAD Level II file as :py:class:`xarray.DataTree`. "
    "See :meth:`open_groups_as_dict` for keyword arguments; ``sweep`` selects "
    "recorded cuts, not output groups.\n"
)


def open_nexradlevel2_datatree(
    filename_or_obj,
    mask_and_scale=True,
    decode_times=True,
    concat_characters=True,
    decode_coords=True,
    drop_variables=None,
    use_cftime=None,
    decode_timedelta=None,
    sweep=None,
    ray_dim=None,
    first_dim=None,
    reindex_coord=None,
    reindex_angle=False,
    fix_second_angle=False,
    site_as_coords=True,
    optional=True,
    optional_groups=False,
    incomplete_sweep="drop",
    lock=None,
    **kwargs,
):
    """Open a NEXRAD Level2 dataset as :py:class:`xarray.DataTree`.

    This function loads NEXRAD Level2 radar data into a DataTree structure, which
    organizes radar sweeps as separate nodes. Provides options for decoding time
    and applying various transformations to the data.

    Parameters
    ----------
    filename_or_obj : str, Path, file-like, bytes, list, or DataStore
        The path or file-like object representing the radar file.
        Path-like objects are interpreted as local or remote paths.
        A list or tuple of chunk sources (bytes, file-like, or paths)
        will be concatenated before reading.  When passing chunks, the
        S file (volume header) **must** be the first element and I/E
        chunks **must** follow in sequence order (``.001``, ``.002``, …).
        Out-of-order chunks produce corrupted data or decompression errors.

    mask_and_scale : bool, optional
        If True, replaces values in the dataset that match `_FillValue` with NaN
        and applies scale and offset adjustments. Default is True.
        The special moment codes below threshold (0) and range folded (1) are
        both decoded to NaN. Use ``mask_and_scale=False`` to get the raw codes,
        e.g. to keep range folded gates distinguishable.

    decode_times : bool, optional
        If True, decodes time variables according to CF conventions. Default is True.

    concat_characters : bool, optional
        If True, concatenates character arrays along the last dimension, forming
        string arrays. Default is True.

    decode_coords : bool, optional
        If True, decodes the "coordinates" attribute to identify coordinates in the
        resulting dataset. Default is True.

    drop_variables : str or list of str, optional
        Specifies variables to exclude from the dataset. Useful for removing problematic
        or inconsistent variables. Default is None.

    use_cftime : bool, optional
        If True, uses cftime objects to represent time variables; if False, uses
        `np.datetime64` objects. If None, chooses the best format automatically.
        Default is None.

    decode_timedelta : bool, optional
        If True, decodes variables with units of time (e.g., seconds, minutes) into
        timedelta objects. If False, leaves them as numeric values. Default is None.

    sweep : int, str, or list of int/str, optional
        Recorded cuts to select, counted from 0 in scan order, with every range
        grid of each cut. ``"sweep_N"`` names recorded cut ``N``, not the output
        group ``sweep_N``; see
        :meth:`NexradLevel2BackendEntrypoint.open_groups_as_dict`. Default is
        None (all cuts).

    ray_dim : {"time", "auto"}, optional
        Defines the ray dimension for each sweep. If "time," uses time as the
        ray dimension. If "auto," determines the ray dimension based on the sweep
        type (azimuth or elevation). Default is "auto."

    reindex_coord : dict, optional
        Nested dict with optional keys ``angle`` and ``range`` holding the kwargs for
        :func:`xradar.util.reindex_angle` and :func:`xradar.util.reindex_range`.
        Only used if `decode_coords=True`. Default is None (no reindexing).
    reindex_angle : dict, optional
        Deprecated, use ``reindex_coord=dict(angle=...)`` instead.

    fix_second_angle : bool, optional
        If True, corrects errors in the second angle data, such as misaligned
        elevation or azimuth values. Default is False.

    site_as_coords : bool, optional
        Attaches radar site coordinates to the dataset if True. Default is True.

    optional : bool, optional
        If True, suppresses errors for optional dataset attributes, making them
        optional instead of required. Default is True.

    optional_groups : bool, optional
        If True, includes ``/radar_parameters``, ``/georeferencing_correction``
        and ``/radar_calibration`` metadata subgroups in the DataTree. These
        groups are often empty or sparsely populated. Default is False.

    incomplete_sweep : {"drop", "pad"}, optional
        How to handle incomplete sweeps (sweeps that were force-closed because
        the data ended mid-sweep, e.g. chunk files). A sweep that lost its
        start-of-elevation or end-of-elevation radial or radials in between is
        incomplete too, and so is the first attempt of a cut that the radar
        restarted.
        ``"drop"`` (default) excludes incomplete sweeps and emits a warning.
        ``"pad"`` includes them, reindexing to a full azimuth grid with
        NaN-filled rays for missing positions.

    kwargs : dict
        Additional keyword arguments passed to `xarray.open_dataset`.

    Returns
    -------
    dtree : xarray.DataTree
        An `xarray.DataTree` representing the radar data organized by sweeps.
    """
    _deprecation_warning("open_nexradlevel2_datatree", "nexradlevel2")

    ray_dim = _deprecate_first_dim(first_dim, ray_dim, kwargs)
    ray_dim = _validate_ray_dim(ray_dim)

    kwargs.update(
        mask_and_scale=mask_and_scale,
        decode_times=decode_times,
        concat_characters=concat_characters,
        decode_coords=decode_coords,
        drop_variables=drop_variables,
        use_cftime=use_cftime,
        decode_timedelta=decode_timedelta,
        sweep=sweep,
        ray_dim=ray_dim,
        reindex_coord=_get_reindex_coord(reindex_coord, reindex_angle),
        fix_second_angle=fix_second_angle,
        # legacy callers may pass the new `site_coords` spelling via kwargs
        site_coords=kwargs.pop("site_coords", site_as_coords),
        optional=optional,
        optional_groups=optional_groups,
        incomplete_sweep=incomplete_sweep,
        lock=lock,
    )
    return _open_legacy_datatree(NexradLevel2BackendEntrypoint, filename_or_obj, kwargs)


def open_sweeps_as_dict(
    filename_or_obj,
    mask_and_scale=True,
    decode_times=True,
    concat_characters=True,
    decode_coords=True,
    drop_variables=None,
    use_cftime=None,
    decode_timedelta=None,
    sweeps=None,
    ray_dim="auto",
    reindex_coord=None,
    reindex_angle=False,
    fix_second_angle=False,
    site_as_coords=True,
    optional=True,
    incomplete_sweeps=None,
    angle_resolution=None,
    lock=None,
    **kwargs,
):
    if incomplete_sweeps is None:
        incomplete_sweeps = set()
    if angle_resolution is None:
        angle_resolution = {}

    reindex_coord = _get_reindex_coord(reindex_coord, reindex_angle)

    stores = NexradLevel2Store.open_groups(
        filename=filename_or_obj,
        lock=lock,
        groups=sweeps,
        mask_and_scale=mask_and_scale,
    )
    groups_dict = {}
    for path_group, store in stores.items():
        # Completion and angular resolution belong to the physical cut.
        sweep_idx = store._group

        store_entrypoint = StoreBackendEntrypoint()
        with close_on_error(store):
            group_ds = store_entrypoint.open_dataset(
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
            group_ds = group_ds.assign_coords({"azimuth": group_ds.azimuth})
            group_ds = group_ds.assign_coords({"elevation": group_ds.elevation})
            group_ds = group_ds.assign_coords({"time": group_ds.time})

            group_ds.encoding["engine"] = "nexradlevel2"

            # handle duplicates and reindex
            # Incomplete sweeps are padded to the full circle, also without
            # reindex_coord["angle"]
            if decode_coords and sweep_idx in incomplete_sweeps:
                # use the nominal azimuth spacing of the sweep (MSG_31
                # azimuth_resolution), the measured one is jittery (#396) and
                # a single ray has none (#675)
                angle_res = angle_resolution.get(sweep_idx)
                if angle_res is None:
                    angle_params = util.extract_angle_parameters(group_ds)
                    angle_res = float(angle_params["angle_res"])
                reindex_kwargs = {
                    "start_angle": 0,
                    "stop_angle": 360,
                    "angle_res": angle_res,
                    "direction": 1,
                }
                ignored = (
                    " The given reindex_coord['angle'] is not used for this sweep."
                    if reindex_coord and "angle" in reindex_coord
                    else ""
                )
                warnings.warn(
                    f"{path_group} is incomplete and is padded to a full angle "
                    f"grid (angle_res={reindex_kwargs['angle_res']}, "
                    f"start_angle={reindex_kwargs['start_angle']}, "
                    f"stop_angle={reindex_kwargs['stop_angle']}) with NaN-filled "
                    f"rays.{ignored}",
                    UserWarning,
                    stacklevel=_external_stacklevel(),
                )
                group_ds = group_ds.pipe(util.reindex_angle, **reindex_kwargs)
                group_ds = group_ds.pipe(util.ipol_time, **reindex_kwargs)
                if reindex_coord and "range" in reindex_coord:
                    group_ds = _apply_reindex_coord(
                        group_ds, {"range": reindex_coord["range"]}
                    )
            elif decode_coords and reindex_coord:
                group_ds = _apply_reindex_coord(group_ds, reindex_coord)

            # handling first dimension
            dim0 = "elevation" if group_ds.sweep_mode.load() == "rhi" else "azimuth"

            # todo: could be optimized
            if ray_dim == "time":
                group_ds = group_ds.swap_dims({dim0: "time"})
                group_ds = group_ds.sortby("time")
            else:
                group_ds = group_ds.sortby(dim0)

            # assign geo-coords
            group_ds = _apply_site_as_coords(group_ds, site_as_coords)
            group_ds.attrs.update(store.get_radar_parameters())
            group_ds.attrs.update(store.get_calibration_parameters())

            # ensure close works: the steps above build new datasets, and
            # xarray 2026.9.0 drops the close in some of them (#471, #502)
            group_ds.set_close(store.close)
            groups_dict[path_group] = group_ds
    return groups_dict
