"""Driver for ``llama-quantize`` with an explicit per-tensor type file."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import List, Optional

from .gguf_header import QUANTABLE
from .tensor_map import Plan


class QuantizeError(RuntimeError):
    pass


@dataclass
class QuantizeCommand:
    binary: str = "llama-quantize"
    source: str = ""
    output: str = ""
    base_type: str = "Q4_K"
    imatrix: Optional[str] = None
    tensor_type_file: Optional[str] = None
    token_embedding_type: Optional[str] = None
    output_tensor_type: Optional[str] = None
    extra_args: List[str] = field(default_factory=list)

    def argv(self) -> List[str]:
        argv = [self.binary]
        if self.imatrix:
            argv += ["--imatrix", self.imatrix]
        if self.tensor_type_file:
            argv += ["--tensor-type-file", self.tensor_type_file]
        if self.token_embedding_type:
            argv += ["--token-embedding-type", self.token_embedding_type]
        if self.output_tensor_type:
            argv += ["--output-tensor-type", self.output_tensor_type]
        argv += self.extra_args
        argv += [self.source, self.output, self.base_type]
        return argv

    def shell(self) -> str:
        return " ".join(shlex.quote(a) for a in self.argv())


def find_binary(explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    for name in ("llama-quantize", "quantize"):
        path = shutil.which(name)
        if path:
            return path
    raise QuantizeError(
        "llama-quantize not found on PATH. Build llama.cpp "
        "(cmake -B build && cmake --build build -j) and pass --binary "
        "build/bin/llama-quantize"
    )


def warn_if_requantize(source: str) -> List[str]:
    """Warn when the source GGUF is already quantized (quality hazard)."""
    warnings = []
    try:
        from gguf import GGUFReader
    except ImportError:
        return warnings
    reader = GGUFReader(source)
    for t in reader.tensors:
        tname = str(getattr(t.tensor_type, "name", t.tensor_type))
        if tname in QUANTABLE:
            warnings.append(
                f"source {source!r} already contains quantized tensor "
                f"{t.name} ({tname}); requantizing degrades quality - "
                "quantize from a BF16/F16 GGUF instead (pass --allow-requantize "
                "explicitly if you really want this)"
            )
            break
    return warnings


def run_quantize(
    cmd: QuantizeCommand,
    dry_run: bool = False,
    binary: Optional[str] = None,
    allow_requantize: bool = False,
    verbose: bool = True,
) -> subprocess.CompletedProcess:
    binary_path = find_binary(binary or cmd.binary)
    cmd.binary = binary_path
    if not allow_requantize and cmd.source and os.path.exists(cmd.source):
        for w in warn_if_requantize(cmd.source):
            print(f"[gfdq] WARNING: {w}")
    if verbose:
        print("[gfdq] " + cmd.shell())
    if dry_run:
        return subprocess.CompletedProcess(cmd.argv(), 0, "", "(dry run)")
    proc = subprocess.run(cmd.argv())
    if proc.returncode != 0:
        raise QuantizeError(
            f"llama-quantize exited with code {proc.returncode}; command:\n  "
            + cmd.shell()
        )
    return proc


def command_from_plan(
    plan: Plan,
    source: str,
    output: str,
    imatrix: Optional[str] = None,
    tensor_type_file: Optional[str] = None,
    extra_args: Optional[List[str]] = None,
) -> QuantizeCommand:
    emb = next((a.quant_type for a in plan.assignments if a.tensor_class == "emb"), None)
    out_t = next((a.quant_type for a in plan.assignments if a.tensor_class == "out"), None)
    return QuantizeCommand(
        source=source,
        output=output,
        base_type=next(
            (a.quant_type for a in plan.assignments if a.tensor_class == "experts"),
            "Q4_K",
        ),
        imatrix=imatrix,
        tensor_type_file=tensor_type_file,
        token_embedding_type=emb if emb in QUANTABLE else None,
        output_tensor_type=out_t if out_t in QUANTABLE else None,
        extra_args=list(extra_args or []),
    )
