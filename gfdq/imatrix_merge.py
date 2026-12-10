"""Merging importance matrices.

Why merge public imatrices?
---------------------------
An imatrix is an *average* of squared activations collected over a
calibration dataset.  Public imatrices for GLM-5.3-Flash were each built
from a single calibration mix; merging several of them (each re-weighted
by its chunk count) yields an importance matrix that covers a broader
distribution - the cheap, CPU-only way to make low-bit quants more robust
without re-running calibration on the full 328 GB checkpoint.

Math
----
Legacy files store, per tensor column::

    stored = (sum(x^2) / count) * ncall

so the true per-chunk mean is ``stored / ncall``.  Given files
``i = 1..N`` with weights ``w_i`` (default ``w_i = ncall_i``), the merged
per-chunk mean is::

    mean = sum_i(w_i * stored_i / ncall_i) / sum_i(w_i)

and the merged file is written with ``ncall = sum_i ncall_i`` so that
``llama-quantize`` sees values on the same scale it expects.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .imatrix_format import Imatrix, ImatrixEntry, rescale, unscaled_mean


@dataclass
class MergeWarning:
    entry: str
    message: str


def apply_renames(name: str, rules: Sequence[Tuple[str, str]]) -> str:
    """Apply ``pattern=replacement`` regex rules to a tensor name."""
    for pattern, repl in rules:
        try:
            name = re.sub(pattern, repl, name)
        except re.error as exc:
            raise ValueError(f"invalid rename regex {pattern!r}: {exc}") from exc
    return name


def merge_imatrices(
    imatrices: Sequence[Tuple[Imatrix, float]],
    renames: Optional[Sequence[Tuple[str, str]]] = None,
    include: Optional[str] = None,
    exclude: Optional[str] = None,
    min_ncall: int = 0,
    on_mismatch: str = "skip",
) -> Tuple[Imatrix, List[MergeWarning]]:
    """Merge multiple imatrices into one.

    Parameters
    ----------
    imatrices:
        ``(imatrix, user_weight)`` pairs.  The effective weight of each file
        is ``user_weight * max(ncall, 1)`` so chunk-rich files dominate by
        default; pass ``user_weight=0`` with explicit weights via
        ``--weight-file-name`` if you want pure manual control.
    renames:
        optional ``(regex, replacement)`` rules applied to tensor names
        before merging - useful when different quantisers renamed tensors.
    include / exclude:
        optional regex filters on the (renamed) tensor name.
    min_ncall:
        drop entries whose per-file ncall is below this before merging.
    on_mismatch:
        ``"skip"`` (default) or ``"truncate"`` when the value-vector lengths
        differ between files for the same tensor.
    """
    renames = list(renames or [])
    inc = re.compile(include) if include else None
    exc = re.compile(exclude) if exclude else None

    warnings: List[MergeWarning] = []
    acc: Dict[str, Dict[str, Tuple[np.ndarray, float]]] = {}
    ncall_total = 0
    datasets: List[str] = []

    for im, user_w in imatrices:
        w = float(user_w) * float(max(im.n_chunks, 1))
        if im.dataset and im.dataset not in datasets:
            datasets.append(im.dataset)
        if im.n_chunks > 0:
            ncall_total += int(im.n_chunks)
        for name in im.names():
            entry = im.entries[name]
            rname = apply_renames(name, renames)
            if inc and not inc.search(rname):
                continue
            if exc and exc.search(rname):
                continue
            if entry.ncall < min_ncall:
                continue
            mean = unscaled_mean(entry)
            slot = acc.setdefault(rname, {})
            slot[im.source] = (mean, w)

    merged = Imatrix(n_chunks=ncall_total, dataset=" + ".join(datasets), fmt="dat")
    for rname, parts in acc.items():
        first_len = next(iter(parts.values()))[0].size
        use_parts: List[Tuple[np.ndarray, float]] = []
        for src, (mean, w) in parts.items():
            if mean.size != first_len:
                msg = (
                    f"size mismatch for {rname!r}: {src} has {mean.size} values, "
                    f"expected {first_len}"
                )
                if on_mismatch == "truncate":
                    warnings.append(MergeWarning(rname, msg + " (truncated)"))
                    continue
                warnings.append(MergeWarning(rname, msg + " (skipped)"))
                continue
            use_parts.append((mean, w))
        if not use_parts:
            continue
        total_w = sum(w for _, w in use_parts)
        if total_w <= 0:
            continue
        combined = np.zeros(first_len, dtype=np.float64)
        for mean, w in use_parts:
            combined += mean * (w / total_w)
        ncall_out = max(1, ncall_total)
        merged.entries[rname] = ImatrixEntry(
            name=rname,
            values=rescale(combined, ncall_out),
            ncall=ncall_out,
        )

    return merged, warnings
