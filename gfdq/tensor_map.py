"""Heuristic dynamic bit assignment for GLM-5.3-Flash-class GGUF models.

The pipeline classifies every tensor by name (llama.cpp GGUF naming) and
assigns a quant type from the active :class:`gfdq.presets.Preset` - this is
the CPU-only, zero-GPU "dynamic" baseline.  Two refinements are applied on
top when an imatrix is available:

* **coverage bump** - tensors whose imatrix entry has poor calibration
  coverage (few chunks) are bumped one rung up the quality ladder, because
  an imatrix computed from too little data tends to *underestimate*
  importance and cause silent flips;
* **sensitivity bump** - optional per-tensor scores from
  :mod:`gfdq.kl_refine` override the heuristic.

Tensor classes (llama.cpp names for a GLM-5.3-Flash-style model):
``token_embd``, ``output``, ``blk.<i>.attn_*`` (dense + KDA/MLA projections),
``blk.<i>.mhc*`` (hyper-connection params), ``blk.<i>.ffn_gate_inp``
(router), ``blk.<i>.ffn_*_exps`` (routed experts), other ``ffn_*``
(shared experts), ``nextn.*`` / MTP layers, norms and biases (kept F32).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .gguf_header import BPW, QUANTABLE, TensorInfo
from .imatrix_format import Imatrix
from .presets import Preset

# Quality ladder used for coverage/sensitivity bumps: low -> high bpw.
LADDER = [
    "TQ1_0", "IQ1_S", "IQ1_M", "TQ2_0", "IQ2_XXS", "IQ2_XS", "IQ2_S",
    "Q2_K", "IQ2_M", "IQ3_XXS", "IQ3_XS", "Q3_K", "IQ3_S", "IQ3_M",
    "IQ4_XS", "Q4_K", "IQ4_NL", "Q5_K", "Q6_K", "Q8_0", "F16",
]

_NORM_RE = re.compile(r"(\.norm|_norm|\.exp_probs_b|\.bias|position_embd|\.rope)", re.I)
_ROUTER_RE = re.compile(r"ffn_gate_inp|router", re.I)
_EXPS_RE = re.compile(r"_exps(\.|$)|\.exps", re.I)
_ATTN_RE = re.compile(r"attn_|kda|mla|linear_attn", re.I)
_MHC_RE = re.compile(r"mhc|hyper_conn", re.I)
_NEXTN_RE = re.compile(r"nextn|mtp", re.I)
_EMBD_RE = re.compile(r"token_embd|per_layer_embd", re.I)
_OUT_RE = re.compile(r"^output\.weight|output_raw", re.I)

# Tensors with poor imatrix coverage (fewer than this many chunks) get bumped.
DEFAULT_MIN_COVERAGE_CHUNKS = 32


def classify(name: str) -> str:
    """Return the tensor class for a GGUF tensor name."""
    if _NORM_RE.search(name):
        return "norm"
    if _EMBD_RE.search(name):
        return "emb"
    if _OUT_RE.search(name):
        return "out"
    if _ROUTER_RE.search(name):
        return "router"
    if _MHC_RE.search(name):
        return "mhc"
    if _NEXTN_RE.search(name):
        return "nextn"
    if _EXPS_RE.search(name):
        return "experts"
    if _ATTN_RE.search(name):
        return "attn"
    if ".ffn_" in name or "ffn" in name:
        return "shared"
    if name.startswith("blk."):
        return "attn"  # unknown block tensor: err on the safe side
    return "other"


def bump_type(quant_type: str, rungs: int = 1) -> str:
    """Move ``quant_type`` up the quality ladder by ``rungs`` rungs."""
    if quant_type not in LADDER:
        return quant_type
    idx = min(len(LADDER) - 1, LADDER.index(quant_type) + rungs)
    return LADDER[idx]


@dataclass
class TensorAssignment:
    info: TensorInfo
    tensor_class: str
    quant_type: str
    bumped: str = ""  # reason for bump, if any

    @property
    def n_weights(self) -> int:
        return self.info.n_weights

    @property
    def out_bytes(self) -> int:
        return int(self.info.n_weights * BPW[self.quant_type] / 8)

    @property
    def src_bytes(self) -> int:
        return self.info.bytes_


@dataclass
class Plan:
    preset_name: str
    assignments: List[TensorAssignment] = field(default_factory=list)
    unassigned_types: Dict[str, int] = field(default_factory=dict)

    @property
    def total_out_bytes(self) -> int:
        return sum(a.out_bytes for a in self.assignments)

    @property
    def total_src_bytes(self) -> int:
        return sum(a.src_bytes for a in self.assignments)

    @property
    def total_weights(self) -> int:
        return sum(a.n_weights for a in self.assignments)

    def weighted_bpw(self) -> float:
        if not self.total_weights:
            return 0.0
        return self.total_out_bytes * 8.0 / self.total_weights

    def compression_ratio(self) -> float:
        if not self.total_src_bytes:
            return 0.0
        return self.total_src_bytes / self.total_out_bytes

    def tensor_type_file_lines(self) -> List[str]:
        """Lines for ``llama-quantize --tensor-type-file``.

        Only quantized types are listed; F32/F16 keepers are omitted so
        llama-quantize handles them with its defaults.
        """
        lines = []
        for a in self.assignments:
            if a.quant_type in QUANTABLE:
                lines.append(f"{a.info.name}={a.quant_type}")
        return lines

    def compact_patterns(self) -> Dict[str, str]:
        """Class-suffix -> type map (compact alternative to the full file)."""
        out: Dict[str, str] = {}
        for a in self.assignments:
            if a.quant_type not in QUANTABLE:
                continue
            suffix = class_pattern(a.info.name, a.tensor_class)
            if suffix:
                out.setdefault(suffix, a.quant_type)
        return out


def class_pattern(name: str, tensor_class: str) -> str:
    """A substring pattern that matches this tensor in llama-quantize."""
    if tensor_class in ("emb", "out", "router"):
        return name  # unique global tensors
    if tensor_class == "norm":
        return ""
    m = re.search(r"blk\.\d+\.(.+)", name)
    if m:
        return m.group(1)
    return name


def _apply_bumps(
    qtype: str,
    info: TensorInfo,
    imatrix: Optional[Imatrix],
    min_coverage_chunks: int,
    sens: Dict[str, float],
    sensitivity_threshold: float,
) -> tuple[str, str]:
    """Raise precision when calibration or KL evidence says the tensor is fragile.

    Returns ``(quant_type, bump_reason)``; reason is empty when no bump applied.
    """
    bumped = ""
    if imatrix is not None:
        entry = imatrix.entries.get(info.name)
        if entry is not None and 0 < entry.ncall < min_coverage_chunks:
            qtype = bump_type(qtype, 1)
            bumped = f"coverage(ncall={entry.ncall})"
    frag_score = max(
        (s for frag, s in sens.items() if frag in info.name), default=0.0
    )
    if frag_score > sensitivity_threshold:
        qtype = bump_type(qtype, 1)
        bumped = (bumped + "|" if bumped else "") + f"kl={frag_score:.3f}"
    return qtype, bumped


def build_plan(
    tensors: Sequence[TensorInfo],
    preset: Preset,
    imatrix: Optional[Imatrix] = None,
    min_coverage_chunks: int = DEFAULT_MIN_COVERAGE_CHUNKS,
    sensitivity: Optional[Dict[str, float]] = None,
    sensitivity_threshold: float = 0.02,
    keep_f32: Sequence[str] = (".norm", "exp_probs_b", "position_embd"),
) -> Plan:
    """Assign a quant type to every tensor.

    Parameters
    ----------
    sensitivity:
        optional mapping tensor-name-fragment -> KL score in [0, 1]; tensors
        scoring above ``sensitivity_threshold`` are bumped one rung.
    """
    plan = Plan(preset_name=preset.name)
    types = preset.as_dict()
    sens = sensitivity or {}

    for info in tensors:
        cls = classify(info.name)
        if cls == "norm" or any(k in info.name for k in keep_f32):
            # norms/biases are tiny and numerically fragile: keep full precision
            qtype = info.ggml_type if info.ggml_type in ("F32", "F16", "BF16") else "F32"
            plan.assignments.append(
                TensorAssignment(info=info, tensor_class="norm", quant_type=qtype)
            )
            continue
        if cls == "other":
            # metadata-like tensors outside the quantizable graph: keep source type
            plan.assignments.append(
                TensorAssignment(info=info, tensor_class=cls, quant_type=info.ggml_type)
            )
            plan.unassigned_types[info.ggml_type] = (
                plan.unassigned_types.get(info.ggml_type, 0) + 1
            )
            continue

        qtype = types.get(cls, preset.experts)
        if qtype not in BPW:
            qtype = preset.experts
        qtype, bumped = _apply_bumps(
            qtype, info, imatrix, min_coverage_chunks, sens, sensitivity_threshold
        )
        plan.assignments.append(
            TensorAssignment(info=info, tensor_class=cls, quant_type=qtype, bumped=bumped)
        )
    return plan


def format_plan_table(plan: Plan, max_rows: int = 40) -> str:
    rows = sorted(
        plan.assignments, key=lambda a: -a.n_weights
    )
    lines = [
        "| tensor | class | type | weights | out MiB |",
        "|---|---|---|---|---|",
    ]
    for a in rows[:max_rows]:
        mib = a.out_bytes / (1024 * 1024)
        lines.append(
            f"| `{a.info.name}` | {a.tensor_class} | {a.quant_type} "
            f"| {a.n_weights:,} | {mib:,.1f} |"
        )
    if len(rows) > max_rows:
        lines.append(f"| ... ({len(rows) - max_rows} more) | | | | |")
    return "\n".join(lines)
