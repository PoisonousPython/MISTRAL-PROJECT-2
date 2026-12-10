"""Reader for imatrix data stored in a GGUF container.

Split out of :mod:`gfdq.imatrix_format` to keep modules focused (see
docs/adr/0004-imatrix-interchange-format.md).
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from .imatrix_format import Imatrix, ImatrixEntry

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
