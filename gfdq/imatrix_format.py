"""Importance-matrix file formats.

Two containers are supported:

* the *legacy* ``.dat`` binary format written by ``llama-imatrix
  --output-format dat`` (this is the format used by virtually every public
  ``.imatrix`` file published on Hugging Face);
* the newer GGUF-based container written by ``llama-imatrix
  --output-format gguf`` (default on recent llama.cpp builds).  Because the
  exact GGUF schema is still evolving across llama.cpp versions, the GGUF
  reader is *schema agnostic*: it self-detects whether per-tensor entries are
  stored as GGUF tensors or as KV fields and extracts them generically.

Binary layout of the legacy format (little-endian, verified against
``tools/imatrix/imatrix.cpp`` in llama.cpp)::

    int32  n_entries
    repeat n_entries times:
        int32  len(name)          # name length in bytes
        char   name[len]          # e.g. "blk.12.attn_k.weight"
        int32  ncall              # chunk count for this entry
        int32  nval               # number of float values
        float  values[nval]       # (sum(x^2)/count) * ncall per column
    int32  total_chunks            # -1 when unknown
    int32  len(dataset)
    char   dataset[len]         # calibration dataset path (may be empty)

Note the stored values are **not** raw sums: they are sums divided by the
per-row collection count and multiplied back by ``ncall``.  Merging two
files therefore has to un-scale by ``ncall`` first (see
:mod:`gfdq.imatrix_merge`).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

@dataclass
class ImatrixEntry:
    """Importance data for a single GGUF tensor."""

    name: str
    values: np.ndarray  # float32, shape [nval] (may encode nmat rows * ne0)
    ncall: int = 0  # chunk count used to scale `values`

    @property
    def nval(self) -> int:
        return int(self.values.size)


@dataclass
class Imatrix:
    """A loaded importance matrix with provenance metadata."""

    entries: Dict[str, ImatrixEntry] = field(default_factory=dict)
    n_chunks: int = -1
    dataset: str = ""
    source: str = ""
    fmt: str = "dat"  # "dat" or "gguf"

    def names(self) -> List[str]:
        return sorted(self.entries)


# ---------------------------------------------------------------------------
# legacy .dat format
# ---------------------------------------------------------------------------


def read_dat(path: str) -> Imatrix:
    """Parse a legacy ``imatrix.dat`` style file."""
    with open(path, "rb") as f:
        data = f.read()
    return parse_dat_bytes(data, source=path)


def parse_dat_bytes(data: bytes, source: str = "<memory>") -> Imatrix:
    off = 0

    def take(fmt: str) -> Tuple:
        nonlocal off
        size = struct.calcsize(fmt)
        if off + size > len(data):
            raise ValueError(
                f"truncated imatrix file {source!r}: needed {size} bytes at "
                f"offset {off}, only {len(data) - off} left"
            )
        vals = struct.unpack_from(fmt, data, off)
        off += size
        return vals

    (n_entries,) = take("<i")
    if n_entries <= 0:
        raise ValueError(
            f"{source!r} does not look like a legacy imatrix .dat file "
            f"(n_entries={n_entries}); if it is a GGUF container, use "
            "read_gguf() instead"
        )

    entries: Dict[str, ImatrixEntry] = {}
    for _ in range(n_entries):
        (nlen,) = take("<i")
        if nlen <= 0 or nlen > 4096:
            raise ValueError(f"corrupt tensor-name length {nlen} in {source!r}")
        name = data[off : off + nlen].decode("utf-8", errors="replace")
        off += nlen
        (ncall, nval) = take("<ii")
        if nval < 0 or off + 4 * nval > len(data):
            raise ValueError(f"corrupt value block for {name!r} in {source!r}")
        values = np.frombuffer(data, dtype="<f4", count=nval, offset=off).copy()
        off += 4 * nval
        entries[name] = ImatrixEntry(name=name, values=values, ncall=ncall)

    n_chunks = -1
    dataset = ""
    if off + 4 <= len(data):
        (n_chunks,) = take("<i")
        if off + 4 <= len(data):
            (dlen,) = take("<i")
            if 0 <= dlen <= len(data) - off:
                dataset = data[off : off + dlen].decode("utf-8", errors="replace")
                off += dlen

    if off != len(data):
        # Newer builds can append a statistics block; keep it but warn.
        leftover = len(data) - off
        if leftover > 0:
            import sys

            print(
                f"[gfdq] note: {leftover} trailing bytes (stats block?) ignored "
                f"in {source!r}",
                file=sys.stderr,
            )

    return Imatrix(
        entries=entries, n_chunks=n_chunks, dataset=dataset, source=source, fmt="dat"
    )


def write_dat(imatrix: Imatrix, path: str) -> None:
    """Write an :class:`Imatrix` in the legacy .dat format."""
    names = imatrix.names()
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(names)))
        for name in names:
            e = imatrix.entries[name]
            encoded = name.encode("utf-8")
            nval = e.values.size
            f.write(struct.pack("<i", len(encoded)))
            f.write(encoded)
            f.write(struct.pack("<ii", int(e.ncall), nval))
            f.write(np.ascontiguousarray(e.values, dtype="<f4").tobytes())
        f.write(struct.pack("<i", int(imatrix.n_chunks)))
        ds = imatrix.dataset.encode("utf-8")
        f.write(struct.pack("<i", len(ds)))
        f.write(ds)


def load_any(path: str) -> Imatrix:
    """Load an imatrix file of either supported container type."""
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic == b"GGUF":
        from .imatrix_gguf import read_gguf

        return read_gguf(path)
    return read_dat(path)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def unscaled_mean(entry: ImatrixEntry) -> np.ndarray:
    """Per-chunk mean of the stored values (``values / ncall``).

    Legacy files store ``mean * ncall``; dividing recovers the true mean that
    can be compared (and merged) across files with different chunk counts.
    """
    if entry.ncall and entry.ncall > 0:
        return entry.values.astype(np.float64) / float(entry.ncall)
    return entry.values.astype(np.float64)


def rescale(values: np.ndarray, ncall: int) -> np.ndarray:
    """Convert per-chunk means back to the stored ``mean * ncall`` scale."""
    if ncall > 0:
        return (values * float(ncall)).astype(np.float32)
    return values.astype(np.float32)
