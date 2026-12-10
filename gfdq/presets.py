"""Presets: named mixed-precision recipes ("GFD" = GLM Flash Dynamic).

A preset assigns a quant type per *tensor class*:

``experts``
    MoE expert FFN tensors (``ffn_gate_exps`` / ``ffn_down_exps`` /
    ``ffn_up_exps``) - the bulk of the parameters, most tolerant to low bits.
``shared``
    dense/shared-expert FFN tensors (``ffn_*`` without ``exps``).
``attn``
    attention projections (``attn_q/k/v/output``, KDA / MLA projection
    tensors) - fragile, get high bits.
``router``
    the tiny MoE router (``ffn_gate_inp``) - effectively free at high bits.
``emb`` / ``out``
    token embedding and language-model head.
``nextn``
    MTP / nextn prediction layers.

Sizes are theoretical bpw; real output size also includes KV metadata,
norms (kept F32) and biases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass(frozen=True)
class Preset:
    name: str
    experts: str
    shared: str
    attn: str
    router: str
    emb: str
    out: str
    nextn: str = ""  # empty -> same as attn
    description: str = ""
    tags: tuple = field(default_factory=tuple)

    def as_dict(self) -> Dict[str, str]:
        return {
            "experts": self.experts,
            "shared": self.shared,
            "attn": self.nextn or self.attn,
            "router": self.router,
            "emb": self.emb,
            "out": self.out,
            "nextn": self.nextn or self.attn,
        }


PRESETS: Dict[str, Preset] = {
    "GFD-Q4_K_XL": Preset(
        name="GFD-Q4_K_XL",
        experts="Q4_K",
        shared="Q5_K",
        attn="Q6_K",
        router="Q8_0",
        emb="Q8_0",
        out="Q6_K",
        nextn="Q6_K",
        description="~4.x bpw sweet spot; closest analogue of community 'UD-Q4_K_XL'.",
        tags=("balanced", "recommended"),
    ),
    "GFD-Q3_K_XL": Preset(
        name="GFD-Q3_K_XL",
        experts="Q3_K",
        shared="Q4_K",
        attn="Q6_K",
        router="Q8_0",
        emb="Q8_0",
        out="Q6_K",
        nextn="Q5_K",
        description="~3.x bpw; attention kept at 6-bit to protect long-context recall.",
        tags=("small",),
    ),
    "GFD-Q2_K_XL": Preset(
        name="GFD-Q2_K_XL",
        experts="Q2_K",
        shared="Q3_K",
        attn="Q5_K",
        router="Q8_0",
        emb="Q6_K",
        out="Q5_K",
        nextn="Q4_K",
        description="~2.x bpw; minimum sensible dynamic quant for a 320B MoE.",
        tags=("tiny",),
    ),
    "GFD-IQ2_M": Preset(
        name="GFD-IQ2_M",
        experts="IQ2_M",
        shared="IQ3_XXS",
        attn="Q4_K",
        router="Q8_0",
        emb="Q6_K",
        out="Q5_K",
        nextn="Q3_K",
        description="i-quant variant; needs imatrix, best quality-per-byte under 3 bpw.",
        tags=("tiny", "i-quant"),
    ),
    "GFD-TQ1_0": Preset(
        name="GFD-TQ1_0",
        experts="TQ1_0",
        shared="IQ2_XXS",
        attn="IQ3_XXS",
        router="Q8_0",
        emb="Q5_K",
        out="Q5_K",
        nextn="IQ2_XS",
        description="Extreme ternary-expert experiment; verify quality before shipping.",
        tags=("experimental",),
    ),
}


def get_preset(name: str) -> Preset:
    try:
        return PRESETS[name]
    except KeyError:
        known = ", ".join(sorted(PRESETS))
        raise KeyError(f"unknown preset {name!r}; available: {known}") from None
