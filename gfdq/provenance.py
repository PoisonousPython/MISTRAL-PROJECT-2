"""Provenance manifests for merged imatrices.

The .dat interchange format has no room for integrity metadata, so each
merged imatrix is accompanied by a sidecar ``.json`` manifest recording the
SHA-256 of every input file, its effective weight and its chunk count.
This closes the highest-rated gap of the security design review: without
it, an artifact swapped upstream (or locally) between download and merge is
invisible in the released quant's audit trail.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from . import __version__

MANIFEST_SUFFIX = ".manifest.json"


@dataclass
class InputDigest:
    path: str
    sha256: str
    bytes: int
    weight: float
    n_chunks: int


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, streamed (inputs can be multiple GB)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def write_manifest(
    output_path: str,
    inputs: List[InputDigest],
    n_entries: int,
    n_chunks: int,
    extra: Optional[Dict[str, str]] = None,
) -> str:
    """Write ``<output>.manifest.json`` next to the merged imatrix."""
    manifest = {
        "gfdq_version": __version__,
        "output": os.path.basename(output_path),
        "n_entries": n_entries,
        "n_chunks": n_chunks,
        "inputs": [
            {
                "path": i.path,
                "sha256": i.sha256,
                "bytes": i.bytes,
                "weight": i.weight,
                "n_chunks": i.n_chunks,
            }
            for i in inputs
        ],
    }
    if extra:
        manifest.update(extra)
    path = output_path + MANIFEST_SUFFIX
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return path


def read_manifest(output_path: str) -> Optional[dict]:
    """Load the sidecar manifest for a merged imatrix, if present."""
    path = output_path + MANIFEST_SUFFIX
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def verify_inputs(manifest: dict, base_dir: str = "") -> Dict[str, str]:
    """Re-hash each manifest input; return ``{path: status}``.

    Status is ``"ok"`` or a human-readable mismatch description. Missing
    files are reported, not raised, so partial verification is possible.
    """
    out: Dict[str, str] = {}
    for entry in manifest.get("inputs", []):
        path = entry["path"]
        if base_dir and not os.path.isabs(path):
            path = os.path.join(base_dir, path)
        if not os.path.exists(path):
            out[entry["path"]] = "missing"
            continue
        digest = sha256_file(path)
        out[entry["path"]] = "ok" if digest == entry["sha256"] else f"mismatch ({digest})"
    return out
