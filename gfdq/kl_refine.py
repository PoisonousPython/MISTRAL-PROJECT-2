"""Experimental: KL-divergence based per-tensor sensitivity refinement.

**Status: experimental, needs a GPU and the BF16 checkpoint.**  The
heuristic plan in :mod:`gfdq.tensor_map` is the default; this module can
refine it the way Unsloth Dynamic 2.x does - measure how much each tensor's
*output distribution* changes when the tensor is pushed down to a low-bit
type, and bump the fragile ones.

Method
------
1. Load the BF16 reference model (``zai-org/GLM-5.3-Flash-BF16``) with
   transformers on one or more GPUs.
2. Run a small calibration set (a few hundred sequences is enough) and
   capture the *input* activations of every Linear module that maps to a
   GGUF tensor (``model.layers.<i>.self_attn.q_proj`` -> ``blk.<i>.attn_q``,
   MoE expert tensors map to the ``experts`` submodules, ...).
3. For each captured (tensor, inputs) pair, compute the reference projection
   output and the output after simulating group-wise quantization of the
   weight, then take the symmetric KL divergence between binned output
   distributions.
4. Normalize scores per tensor class so the threshold in
   :func:`gfdq.tensor_map.build_plan` behaves uniformly.

The simulation here uses asymmetric integer group quantization (group size
``group_size``, ``bits``) as a proxy for the real GGUF K-quant behaviour -
correlated well enough for *ranking* tensors, not for exact perplexity
prediction.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np

DEFAULT_GROUP_SIZE = 64


# ---------------------------------------------------------------------------
# quantization simulation (pure numpy, no torch needed for unit tests)
# ---------------------------------------------------------------------------


def group_quantize_sim(w: np.ndarray, bits: int, group_size: int = DEFAULT_GROUP_SIZE) -> np.ndarray:
    """Asymmetric group-quantization round-trip of ``w`` (last axis grouped)."""
    orig_shape = w.shape
    flat = w.reshape(-1, group_size) if w.size % group_size == 0 else w.reshape(-1, w.shape[-1])
    qmax = 2**bits - 1
    out = np.empty_like(flat)
    for g in range(flat.shape[0]):
        row = flat[g]
        mn, mx = float(row.min()), float(row.max())
        scale = (mx - mn) / qmax if mx > mn else 1.0
        q = np.clip(np.round((row - mn) / scale), 0, qmax)
        out[g] = q * scale + mn
    return out.reshape(orig_shape)


def sym_kl(p: np.ndarray, q: np.ndarray, bins: int = 128) -> float:
    """Symmetric KL divergence between binned distributions of two arrays."""
    lo = min(p.min(), q.min())
    hi = max(p.max(), q.max())
    if hi <= lo:
        return 0.0
    p_hist, _ = np.histogram(p, bins=bins, range=(lo, hi), density=False)
    q_hist, _ = np.histogram(q, bins=bins, range=(lo, hi), density=False)
    p_hist = p_hist.astype(np.float64) / max(p_hist.sum(), 1)
    q_hist = q_hist.astype(np.float64) / max(q_hist.sum(), 1)
    eps = 1e-12
    p_hist = np.clip(p_hist, eps, None)
    q_hist = np.clip(q_hist, eps, None)
    return float(
        0.5 * np.sum(p_hist * np.log(p_hist / q_hist))
        + 0.5 * np.sum(q_hist * np.log(q_hist / p_hist))
    )


def tensor_kl_score(
    weight: np.ndarray,
    inputs: np.ndarray,
    bits: int = 3,
    group_size: int = DEFAULT_GROUP_SIZE,
    max_inputs: int = 4096,
) -> float:
    """SymKL between reference and simulated-quant outputs of one tensor."""
    w = weight.astype(np.float64).reshape(weight.shape[0], -1)
    x = inputs.astype(np.float64).reshape(-1, w.shape[1])
    if x.shape[0] > max_inputs:
        sel = np.linspace(0, x.shape[0] - 1, max_inputs).astype(int)
        x = x[sel]
    ref = x @ w.T
    wq = group_quantize_sim(weight.astype(np.float64), bits, group_size).reshape(
        weight.shape[0], -1
    )
    qua = x @ wq.T
    return sym_kl(ref, qua)


# ---------------------------------------------------------------------------
# activation capture + scoring (torch required)
# ---------------------------------------------------------------------------

HF_TO_GGUF_PATTERNS = [
    (r"model\.layers\.(\d+)\.self_attn\.q_proj", r"blk.\1.attn_q"),
    (r"model\.layers\.(\d+)\.self_attn\.k_proj", r"blk.\1.attn_k"),
    (r"model\.layers\.(\d+)\.self_attn\.v_proj", r"blk.\1.attn_v"),
    (r"model\.layers\.(\d+)\.self_attn\.o_proj", r"blk.\1.attn_output"),
    (r"model\.layers\.(\d+)\.mlp\.gate_proj", r"blk.\1.ffn_gate"),
    (r"model\.layers\.(\d+)\.mlp\.up_proj", r"blk.\1.ffn_up"),
    (r"model\.layers\.(\d+)\.mlp\.down_proj", r"blk.\1.ffn_down"),
]


def compute_sensitivity(
    model,
    calibration_inputs: List["object"],  # list of torch.Tensor batches
    target_bits: int = 3,
    group_size: int = DEFAULT_GROUP_SIZE,
    max_batches: int = 8,
    log: Callable[[str], None] = print,
) -> Dict[str, float]:
    """Compute normalized per-GGUF-tensor KL scores for all Linear modules.

    ``model`` is a loaded (transformers) BF16 model on GPU; ``calibration_inputs``
    is a list of tokenized input batches ready for ``model(**batch)``.
    Returns a mapping GGUF-tensor-name -> mean symKL (normalised per class by
    the caller / build_plan threshold).
    """
    import re as _re
    import torch

    linear_mods = {
        name: mod
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    }

    def gguf_name(hf_name: str) -> Optional[str]:
        for pat, repl in HF_TO_GGUF_PATTERNS:
            out = _re.sub(pat, repl, hf_name)
            if out != hf_name:
                return out
        return None

    captured: Dict[str, List[np.ndarray]] = {}
    hooks = []

    def make_hook(hf_name):
        def hook(_mod, _inp, out):
            x = _inp[0]
            if isinstance(x, torch.Tensor) and x.dim() >= 2:
                captured.setdefault(hf_name, []).append(
                    x.detach().float().reshape(-1, x.shape[-1]).cpu().numpy()
                )
        return hook

    for hf_name, mod in linear_mods.items():
        gname = gguf_name(hf_name)
        if gname:
            hooks.append(mod.register_forward_hook(make_hook(gname)))

    try:
        with torch.no_grad():
            for batch in calibration_inputs[:max_batches]:
                model(**batch)
    finally:
        for h in hooks:
            h.remove()

    scores: Dict[str, float] = {}
    weights = dict(model.named_parameters())
    for gname, chunks in captured.items():
        x = np.concatenate(chunks, axis=0)
        w = None
        for pname, p in weights.items():
            if pname.startswith(_guess_param_prefix(gname)) and p.dim() == 2:
                w = p.detach().float().cpu().numpy()
                break
        if w is None:
            continue
        try:
            scores[gname] = tensor_kl_score(w, x, bits=target_bits, group_size=group_size)
        except Exception as exc:  # pragma: no cover
            log(f"[gfdq] kl_refine: skipping {gname}: {exc}")
    return scores


def _guess_param_prefix(gguf_name: str) -> str:
    """Best-effort reverse mapping gguf tensor -> HF parameter prefix."""
    import re as _re

    m = _re.match(r"blk\.(\d+)\.(.*)", gguf_name)
    if not m:
        return gguf_name
    layer, rest = m.groups()
    reverse = [
        (r"attn_q", "self_attn.q_proj"),
        (r"attn_k", "self_attn.k_proj"),
        (r"attn_v", "self_attn.v_proj"),
        (r"attn_output", "self_attn.o_proj"),
        (r"ffn_gate", "mlp.gate_proj"),
        (r"ffn_up", "mlp.up_proj"),
        (r"ffn_down", "mlp.down_proj"),
    ]
    for pat, hf in reverse:
        if _re.search(pat, rest):
            return f"model.layers.{layer}.{hf}"
    return f"model.layers.{layer}.{rest}"
