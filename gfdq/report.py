"""Markdown reporting for plans and merges."""

from __future__ import annotations

import datetime
from typing import Optional

from .imatrix_format import Imatrix
from .tensor_map import Plan


def _gib(n: float) -> str:
    return f"{n / 1024**3:,.2f} GiB"


def imatrix_summary(im: Imatrix) -> str:
    total = len(im.entries)
    poor = sum(1 for e in im.entries.values() if 0 < e.ncall < 32)
    zero = sum(1 for e in im.entries.values() if e.ncall == 0)
    lines = [
        f"- entries: **{total}**",
        f"- chunks: **{im.n_chunks}**",
        f"- dataset: `{im.dataset or 'unknown'}`",
        f"- container: {im.fmt}",
        f"- poor coverage (<32 chunks): {poor}",
        f"- unobserved entries (ncall=0): {zero}",
    ]
    return "\n".join(lines)


def plan_report(
    plan: Plan,
    source: str,
    imatrix: Optional[Imatrix] = None,
    output_name: str = "",
) -> str:
    src_gib = plan.total_src_bytes
    out_gib = plan.total_out_bytes
    by_class: dict = {}
    for a in plan.assignments:
        c = by_class.setdefault(a.tensor_class, {"n": 0, "w": 0, "bytes": 0})
        c["n"] += 1
        c["w"] += a.n_weights
        c["bytes"] += a.out_bytes
    bumped = [a for a in plan.assignments if a.bumped]

    lines = [
        f"# GFDQ quantization plan - {plan.preset_name}",
        "",
        f"- generated: {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}",
        f"- source: `{source}`",
        f"- output: `{output_name or plan.preset_name + '.gguf'}`",
        "",
        "## Size",
        "",
        "| metric | value |",
        "|---|---|",
        f"| source (weights) | {_gib(src_gib)} |",
        f"| planned output | {_gib(out_gib)} |",
        f"| weighted bpw | {plan.weighted_bpw():.3f} |",
        f"| compression ratio | {plan.compression_ratio():.2f}x |",
        "",
        "## Per-class breakdown",
        "",
        "| class | tensors | weights | output |",
        "|---|---|---|---|",
    ]
    for cls, c in sorted(by_class.items(), key=lambda kv: -kv[1]["bytes"]):
        lines.append(
            f"| {cls} | {c['n']} | {c['w']:,} | {_gib(c['bytes'])} |"
        )
    lines += ["", "## Largest tensors", ""]
    from .tensor_map import format_plan_table

    lines.append(format_plan_table(plan, max_rows=25))
    if bumped:
        lines += [
            "",
            "## Bumped tensors (coverage/sensitivity)",
            "",
            "| tensor | type | reason |",
            "|---|---|---|",
        ]
        for a in bumped[:50]:
            lines.append(f"| `{a.info.name}` | {a.quant_type} | {a.bumped} |")
    if imatrix is not None:
        lines += ["", "## Imatrix", "", imatrix_summary(imatrix)]
    return "\n".join(lines) + "\n"
