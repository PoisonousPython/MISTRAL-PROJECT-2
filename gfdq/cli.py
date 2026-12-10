"""GFDQ command line interface.

Subcommands
-----------
``imatrix discover``   find public imatrix files on Hugging Face
``imatrix download``   download them locally
``imatrix inspect``    summarize a local imatrix
``imatrix merge``      merge several imatrices (weighted by chunk count)
``plan``               build the per-tensor dynamic bit map + size forecast
``quantize``           run llama-quantize with the plan's type file
``report``             regenerate REPORT.md from a plan
``kl-refine``          experimental GPU-based KL sensitivity scoring
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from . import __version__


def _add_common_imatrix_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--token", default=None, help="Hugging Face token (or HF_TOKEN env)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="gfdq",
        description="GLM Flash Dynamic Quant - dynamic mixed-precision GGUF pipeline",
    )
    ap.add_argument("--version", action="version", version=f"gfdq {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # ---- imatrix --------------------------------------------------------
    imx = sub.add_parser("imatrix", help="imatrix discovery / merge utilities")
    imx_sub = imx.add_subparsers(dest="imx_cmd", required=True)

    d = imx_sub.add_parser("discover", help="find public imatrix files on HF")
    d.add_argument("--query", default="GLM-5.3-Flash GGUF")
    d.add_argument("--limit", type=int, default=20)
    _add_common_imatrix_args(d)

    dl = imx_sub.add_parser("download", help="download imatrix files from a HF repo")
    dl.add_argument("--repo", required=True)
    dl.add_argument("--dest", default="imatrices")
    _add_common_imatrix_args(dl)

    ins = imx_sub.add_parser("inspect", help="summarize one or more imatrix files")
    ins.add_argument("files", nargs="+")

    mg = imx_sub.add_parser("merge", help="merge imatrix files into one")
    mg.add_argument("files", nargs="+", help="imatrix files to merge")
    mg.add_argument("-o", "--output", required=True)
    mg.add_argument(
        "--weight",
        action="append",
        default=[],
        metavar="FILE=FLOAT",
        help="manual weight for a file (default: weighted by its chunk count)",
    )
    mg.add_argument("--rename", action="append", default=[], metavar="REGEX=REPL")
    mg.add_argument("--include", default=None, help="regex: keep only matching tensors")
    mg.add_argument("--exclude", default=None, help="regex: drop matching tensors")
    mg.add_argument("--on-mismatch", choices=["skip", "truncate"], default="skip")

    # ---- plan -----------------------------------------------------------
    pl = sub.add_parser("plan", help="build the dynamic per-tensor bit map")
    pl.add_argument("--source", required=True, help="source GGUF (local path or HF repo id)")
    pl.add_argument("--preset", default="GFD-Q4_K_XL")
    pl.add_argument("--imatrix", default=None, help="merged imatrix (enables coverage bump)")
    pl.add_argument("--min-coverage-chunks", type=int, default=32)
    pl.add_argument("--sensitivity", default=None, help="JSON file from kl-refine")
    pl.add_argument("--sensitivity-threshold", type=float, default=0.02)
    pl.add_argument("--out", default=None, help="where to write the tensor-type file")
    pl.add_argument("--report", default=None, help="where to write REPORT.md")
    pl.add_argument("--table-rows", type=int, default=25)
    _add_common_imatrix_args(pl)

    # ---- quantize -------------------------------------------------------
    qz = sub.add_parser("quantize", help="run llama-quantize with the plan")
    qz.add_argument("--source", required=True)
    qz.add_argument("--output", required=True)
    qz.add_argument("--plan-dir", default=".", help="dir containing tensor-types.txt (from plan)")
    qz.add_argument("--imatrix", default=None)
    qz.add_argument("--binary", default=None, help="path to llama-quantize")
    qz.add_argument("--dry-run", action="store_true")
    qz.add_argument(
        "--allow-requantize",
        action="store_true",
        help="pass --allow-requantize to llama-quantize (quality hazard)",
    )
    qz.add_argument("--extra-args", nargs="*", default=[])

    # ---- kl-refine ------------------------------------------------------
    kr = sub.add_parser("kl-refine", help="experimental KL sensitivity scoring (GPU)")
    kr.add_argument("--model", default="zai-org/GLM-5.3-Flash-BF16")
    kr.add_argument("--dataset", required=True, help="text file with calibration prompts")
    kr.add_argument("--out", required=True, help="output JSON of per-tensor KL scores")
    kr.add_argument("--bits", type=int, default=3)
    kr.add_argument("--group-size", type=int, default=64)
    kr.add_argument("--max-batches", type=int, default=8)
    kr.add_argument("--max-samples", type=int, default=64)

    return ap


# ---------------------------------------------------------------------------
# command implementations
# ---------------------------------------------------------------------------


def cmd_imatrix(args) -> int:
    from .imatrix_format import load_any
    from .imatrix_hub import (
        discover_repos,
        download_imatrix,
        find_imatrix_files,
    )
    from .imatrix_merge import merge_imatrices

    if args.imx_cmd == "discover":
        repos = discover_repos(args.query, args.limit)
        found = []
        for repo in repos:
            try:
                found.extend(find_imatrix_files(repo))
            except Exception:
                continue
        if not found:
            print("no imatrix-looking files found; try another --query")
            return 1
        for c in found:
            print(f"{c.repo_id:60s} {c.filename:50s} {c.size_gib:8.2f} GiB")
        return 0

    if args.imx_cmd == "download":
        cands = find_imatrix_files(args.repo)
        if not cands:
            print(f"no imatrix files in {args.repo}")
            return 1
        for c in cands:
            path = download_imatrix(args.repo, c.filename, args.dest, args.token)
            print(f"downloaded {c.filename} -> {path}")
        return 0

    if args.imx_cmd == "inspect":
        for path in args.files:
            im = load_any(path)
            print(f"== {path}")
            print(f"   entries={len(im.entries)} chunks={im.n_chunks} fmt={im.fmt}")
            print(f"   dataset={im.dataset!r}")
            poor = [n for n, e in im.entries.items() if 0 < e.ncall < 32]
            if poor:
                print(f"   poor coverage: {len(poor)} entries, e.g. {poor[:3]}")
        return 0

    if args.imx_cmd == "merge":
        weights: dict = {}
        for spec in args.weight:
            if "=" not in spec:
                print(f"bad --weight {spec!r}; expected FILE=FLOAT")
                return 2
            f, w = spec.rsplit("=", 1)
            weights[f] = float(w)
        renames = []
        for spec in args.rename:
            if "=" not in spec:
                print(f"bad --rename {spec!r}; expected REGEX=REPL")
                return 2
            pat, repl = spec.split("=", 1)
            renames.append((pat, repl))

        imatrices = [(load_any(f), weights.get(f, 1.0)) for f in args.files]
        merged, warnings = merge_imatrices(
            imatrices,
            renames=renames,
            include=args.include,
            exclude=args.exclude,
            on_mismatch=args.on_mismatch,
        )
        for w in warnings:
            print(f"[gfdq] merge warning: {w.message}", file=sys.stderr)
        merged.source = args.output
        from .imatrix_format import write_dat

        write_dat(merged, args.output)
        print(
            f"merged {len(args.files)} imatrices -> {args.output} "
            f"({len(merged.entries)} entries, {merged.n_chunks} chunks)"
        )
        return 0

    return 2


def cmd_plan(args) -> int:
    from .gguf_header import read_tensor_list
    from .imatrix_format import load_any
    from .presets import get_preset
    from .report import plan_report
    from .tensor_map import build_plan

    tensors = read_tensor_list(args.source, token=args.token)
    preset = get_preset(args.preset)
    imatrix = load_any(args.imatrix) if args.imatrix else None
    sensitivity = None
    if args.sensitivity:
        with open(args.sensitivity) as f:
            sensitivity = json.load(f)

    plan = build_plan(
        tensors,
        preset,
        imatrix=imatrix,
        min_coverage_chunks=args.min_coverage_chunks,
        sensitivity=sensitivity,
        sensitivity_threshold=args.sensitivity_threshold,
    )

    out_file = args.out or "tensor-types.txt"
    with open(out_file, "w") as f:
        f.write("\n".join(plan.tensor_type_file_lines()) + "\n")

    report = args.report or f"REPORT.{args.preset}.md"
    with open(report, "w") as f:
        f.write(plan_report(plan, args.source, imatrix, output_name=out_file))

    from .tensor_map import format_plan_table

    print(format_plan_table(plan, max_rows=args.table_rows))
    print()
    print(f"planned size : {plan.total_out_bytes / 1024**3:,.2f} GiB "
          f"({plan.weighted_bpw():.3f} bpw weighted, "
          f"{plan.compression_ratio():.2f}x vs source)")
    print(f"type file    : {out_file} ({len(plan.tensor_type_file_lines())} tensors)")
    print(f"report       : {report}")
    return 0


def cmd_quantize(args) -> int:
    from .quantize import QuantizeCommand, run_quantize

    ttf = None
    for cand in (
        os.path.join(args.plan_dir, "tensor-types.txt"),
        args.plan_dir if args.plan_dir.endswith(".txt") else None,
    ):
        if cand and os.path.exists(cand):
            ttf = cand
            break
    if ttf is None:
        print(
            f"no tensor type file found in {args.plan_dir!r}; run `gfdq plan` first"
        )
        return 2

    cmd = QuantizeCommand(
        source=args.source,
        output=args.output,
        imatrix=args.imatrix,
        tensor_type_file=ttf,
        extra_args=(["--allow-requantize"] if args.allow_requantize else [])
        + args.extra_args,
    )
    run_quantize(cmd, dry_run=args.dry_run, binary=args.binary,
                 allow_requantize=args.allow_requantize)
    print(f"[gfdq] done: {args.output}")
    return 0


def cmd_kl_refine(args) -> int:
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        print(f"kl-refine needs torch + transformers ({exc}); pip install torch transformers")
        return 2

    from .kl_refine import compute_sensitivity

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", device_map="auto"
    )
    model.eval()

    with open(args.dataset) as f:
        texts = [ln.strip() for ln in f if ln.strip()][: args.max_samples]
    if not texts:
        print(f"no calibration text found in {args.dataset}")
        return 2

    batches = []
    step = max(1, len(texts) // args.max_batches)
    for i in range(0, len(texts), step):
        enc = tok(texts[i : i + step], return_tensors="pt", padding=True).to(model.device)
        batches.append(enc)

    scores = compute_sensitivity(
        model, batches, bits=args.bits, group_size=args.group_size,
        max_batches=args.max_batches,
    )
    with open(args.out, "w") as f:
        json.dump(scores, f, indent=2, sort_keys=True)
    print(f"wrote {len(scores)} KL scores -> {args.out}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "imatrix":
        return cmd_imatrix(args)
    if args.cmd == "plan":
        return cmd_plan(args)
    if args.cmd == "quantize":
        return cmd_quantize(args)
    if args.cmd == "kl-refine":
        return cmd_kl_refine(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
