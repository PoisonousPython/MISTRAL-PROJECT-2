"""Handlers for the ``gfdq imatrix`` subcommands (discover/download/inspect/merge)."""

from __future__ import annotations

import os
import sys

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
            path = download_imatrix(
                args.repo, c.filename, args.dest, args.token,
                revision=getattr(args, "revision", None),
            )
            print(f"downloaded {c.filename} -> {path}")
        return 0

    if args.imx_cmd == "inspect":
        for path in args.files:
            try:
                im = load_any(path)
            except (OSError, ValueError) as exc:
                print(f"error: cannot load {path!r}: {exc}", file=sys.stderr)
                return 2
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

        imatrices = []
        digests = []
        for f in args.files:
            try:
                imatrices.append((load_any(f), weights.get(f, 1.0)))
                from .provenance import InputDigest, sha256_file

                digests.append(
                    InputDigest(
                        path=f,
                        sha256=sha256_file(f),
                        bytes=os.path.getsize(f),
                        weight=weights.get(f, 1.0),
                        n_chunks=imatrices[-1][0].n_chunks,
                    )
                )
            except (OSError, ValueError) as exc:
                print(f"error: cannot load {f!r}: {exc}", file=sys.stderr)
                return 2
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
        from .provenance import write_manifest

        write_dat(merged, args.output)
        manifest_path = write_manifest(
            args.output,
            digests,
            n_entries=len(merged.entries),
            n_chunks=merged.n_chunks,
        )
        print(
            f"merged {len(args.files)} imatrices -> {args.output} "
            f"({len(merged.entries)} entries, {merged.n_chunks} chunks)"
        )
        print(f"provenance manifest -> {manifest_path}")
        return 0

    return 2
