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

import os
import struct
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

LEGACY_MAGIC_HINT = "lmgguf"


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


# ---------------------------------------------------------------------------
# GGUF container (schema agnostic)
# ---------------------------------------------------------------------------


def read_gguf(path: str) -> Imatrix:
    """Read an imatrix stored in a GGUF container (``--output-format gguf``).

    Recent llama.cpp versions persist the imatrix inside a GGUF file.  The
    public schema has churned between builds, so this reader is
    intentionally generic:

    * any GGUF *tensor* whose name is not a reserved container key is treated
      as an imatrix entry (values dequantised to float32);
    * KV fields are scanned for per-entry groups such as
      ``<tensor>.values`` / ``<tensor>.sums`` / ``<tensor>.counts``.

    If both strategies find data, tensors win.  When neither matches, a
    :class:`ValueError` is raised so callers can fall back to generating a
    fresh imatrix with ``llama-imatrix --output-format dat``.
    """
    try:
        from gguf import GGUFReader
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "the 'gguf' package is required to read GGUF imatrix containers: "
            "pip install gguf"
        ) from exc

    reader = GGUFReader(path)

    reserved = {
        "general.architecture",
        "general.name",
        "imatrix.chunk_count",
        "imatrix.dataset",
    }

    entries: Dict[str, ImatrixEntry] = {}

    # Strategy 1: entries stored as GGUF tensors named after the quant target.
    for t in reader.tensors:
        name = t.name
        if name in reserved or name.startswith("imatrix."):
            continue
        arr = np.asarray(t.data, dtype=np.float32).reshape(-1)
        entries[name] = ImatrixEntry(name=name, values=arr, ncall=0)

    # Strategy 2: entries stored as KV field groups.
    if not entries:
        groups: Dict[str, Dict[str, np.ndarray]] = {}
        for key, fld in getattr(reader, "fields", {}).items():
            if key in reserved or key.startswith("general."):
                continue
            for suffix in ("values", "sums", "activations", "counts"):
                if key.endswith("." + suffix):
                    base = key[: -(len(suffix) + 1)]
                    try:
                        arr = np.concatenate(
                            [np.asarray(p, dtype=np.float32).reshape(-1) for p in fld.parts]
                        )
                    except Exception:
                        continue
                    groups.setdefault(base, {})[suffix] = arr
                    break
        for base, parts in groups.items():
            values = parts.get("values", parts.get("sums"))
            if values is None:
                continue
            entries[base] = ImatrixEntry(name=base, values=values, ncall=0)

    if not entries:
        raise ValueError(
            f"no imatrix entries recognised in GGUF container {path!r}; "
            "regenerate it with: llama-imatrix -m model.gguf -f data.txt "
            "--output-format dat -o out.imatrix"
        )

    n_chunks = -1
    dataset = ""
    fields = getattr(reader, "fields", {})
    for key in ("imatrix.chunk_count", "imatrix.chunks_count"):
        if key in fields:
            try:
                n_chunks = int(np.asarray(fields[key].parts[-1]).reshape(-1)[0])
            except Exception:
                pass
            break
    for key in ("imatrix.dataset", "imatrix.file"):
        if key in fields:
            try:
                raw = np.asarray(fields[key].parts[-1]).reshape(-1)
                dataset = bytes(raw.astype(np.uint8)).decode("utf-8", errors="replace")
            except Exception:
                pass
            break

    return Imatrix(
        entries=entries, n_chunks=n_chunks, dataset=dataset, source=path, fmt="gguf"
    )


def load_any(path: str) -> Imatrix:
    """Load an imatrix file of either supported container type."""
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic == b"GGUF":
        return read_gguf(path)
    return read_dat(path)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def coverage_report(imatrix: Imatrix) -> Iterable[Tuple[str, int, int]]:
    """Yield ``(name, ncall, nval)`` for every entry."""
    for name in imatrix.names():
        e = imatrix.entries[name]
        yield name, int(e.ncall), int(e.nval)


def has_tensor(imatrix: Imatrix, name: str) -> bool:
    return name in imatrix.entries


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
