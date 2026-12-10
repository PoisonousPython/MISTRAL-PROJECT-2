"""Discover and download publicly available imatrix files from Hugging Face.

``gfdq imatrix discover`` searches model repos whose names match a query
(e.g. ``GLM-5.3-Flash GGUF``) and lists files that look like importance
matrices: ``*.imatrix``, ``imatrix*.dat``, or GGUF files whose name carries
``imatrix``.  Public imatrices can then be downloaded and merged - the
cheapest way to improve low-bit quant accuracy.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

IMATRIX_FILE_RE = re.compile(
    r"(imatrix|importance)", re.IGNORECASE
)
IMATRIX_EXT_RE = re.compile(r"\.(imatrix|dat|gguf)$", re.IGNORECASE)


@dataclass
class ImatrixCandidate:
    repo_id: str
    filename: str
    size_bytes: int

    @property
    def size_gib(self) -> float:
        return self.size_bytes / (1024**3)


def discover_repos(query: str, limit: int = 20) -> List[str]:
    """Return HF model repo ids matching ``query`` (sorted by downloads)."""
    from huggingface_hub import HfApi

    api = HfApi()
    models = api.list_models(search=query, limit=limit, sort="downloads")
    return [m.id for m in models]


def find_imatrix_files(repo_id: str) -> List[ImatrixCandidate]:
    """List imatrix-looking files inside a HF repo."""
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.model_info(repo_id, files_metadata=True)
    out: List[ImatrixCandidate] = []
    for s in (info.siblings or []):
        fname = s.rfilename
        if not IMATRIX_EXT_RE.search(fname):
            continue
        if not IMATRIX_FILE_RE.search(fname):
            continue
        out.append(
            ImatrixCandidate(
                repo_id=repo_id,
                filename=fname,
                size_bytes=int(s.size or 0),
            )
        )
    return out


def download_imatrix(
    repo_id: str,
    filename: str,
    dest_dir: str = "imatrices",
    token: Optional[str] = None,
    revision: Optional[str] = None,
) -> str:
    """Download one imatrix file into ``dest_dir`` and return its local path.

    Pass ``revision`` (a commit SHA) to pin the download against silent
    upstream changes; pinned revisions are recommended for anything that
    feeds a released quant.
    """
    from huggingface_hub import hf_hub_download

    os.makedirs(dest_dir, exist_ok=True)
    local = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="model",
        local_dir=dest_dir,
        token=token or os.environ.get("HF_TOKEN"),
        revision=revision,
    )
    return local


def download_all(
    repo_id: str,
    dest_dir: str = "imatrices",
    token: Optional[str] = None,
    revision: Optional[str] = None,
) -> List[str]:
    paths = []
    for cand in find_imatrix_files(repo_id):
        paths.append(
            download_imatrix(repo_id, cand.filename, dest_dir, token, revision)
        )
    return paths


def gguf_imatrix_provenance(path: str) -> dict:
    """Read ``quantize.imatrix.*`` KV provenance from a quantized GGUF."""
    try:
        from gguf import GGUFReader
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pip install gguf") from exc

    reader = GGUFReader(path)
    out = {}
    fields = getattr(reader, "fields", {})
    for key in (
        "quantize.imatrix.file",
        "quantize.imatrix.dataset",
        "quantize.imatrix.entries_count",
        "quantize.imatrix.chunks_count",
    ):
        fld = fields.get(key)
        if fld is None or not fld.parts:
            continue
        try:
            from gguf import GGUFValueType

            value = bytes(fld.parts[-1])
            if fld.types and fld.types[-1] == GGUFValueType.STRING:
                out[key] = value.decode("utf-8", errors="replace")
            else:
                out[key] = int(np.frombuffer(value, dtype="<u4")[0])
        except (IndexError, TypeError, UnicodeDecodeError, ValueError):
            continue
    return out
