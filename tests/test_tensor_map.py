import numpy as np
import pytest

from gfdq.gguf_header import BPW, TensorInfo
from gfdq.presets import get_preset
from gfdq.tensor_map import build_plan, bump_type, classify, format_plan_table


def t(name, dims=(4096, 4096), ggml_type="BF16"):
    return TensorInfo(name=name, dims=list(dims), ggml_type=ggml_type)


def sample_tensors():
    out = [
        t("token_embd.weight", (151936, 4096)),
        t("output.weight", (4096, 151936)),
        t("output_norm.weight", (4096,)),
    ]
    for i in (0, 1, 44):
        out += [
            t(f"blk.{i}.attn_q.weight"),
            t(f"blk.{i}.attn_k.weight"),
            t(f"blk.{i}.attn_v.weight"),
            t(f"blk.{i}.attn_output.weight"),
            t(f"blk.{i}.attn_norm.weight", (4096,)),
            t(f"blk.{i}.ffn_gate_inp.weight", (4096, 288)),
            t(f"blk.{i}.ffn_gate_exps.weight", (4096, 1024, 288)),
            t(f"blk.{i}.ffn_down_exps.weight", (1024, 4096, 288)),
            t(f"blk.{i}.ffn_up_exps.weight", (4096, 1024, 288)),
            t(f"blk.{i}.ffn_norm.weight", (4096,)),
            t(f"blk.{i}.mhc_gate.weight", (4096, 4)),
        ]
    out.append(t("nextn.layers.0.attn_q.weight"))
    return out


def test_classify():
    assert classify("token_embd.weight") == "emb"
    assert classify("output.weight") == "out"
    assert classify("output_norm.weight") == "norm"
    assert classify("blk.5.attn_k.weight") == "attn"
    assert classify("blk.5.ffn_gate_inp.weight") == "router"
    assert classify("blk.5.ffn_gate_exps.weight") == "experts"
    assert classify("blk.5.ffn_down_exps.weight") == "experts"
    assert classify("blk.5.mhc_gate.weight") == "mhc"
    assert classify("nextn.layers.0.attn_q.weight") == "nextn"
    assert classify("blk.5.ffn_norm.weight") == "norm"


def test_bump_type_ordering():
    assert bump_type("Q2_K") == "IQ2_M"
    assert bump_type("Q4_K") == "IQ4_NL"
    assert bump_type("Q8_0") == "F16"
    assert bump_type("Q4_K", 2) == "Q5_K"
    assert bump_type("F16") == "F16"
    assert bump_type("NOT_A_TYPE") == "NOT_A_TYPE"


def test_plan_sizes_and_types():
    preset = get_preset("GFD-Q4_K_XL")
    plan = build_plan(sample_tensors(), preset)
    by_name = {a.info.name: a for a in plan.assignments}
    assert by_name["token_embd.weight"].quant_type == "Q8_0"
    assert by_name["output.weight"].quant_type == "Q6_K"
    assert by_name["blk.1.attn_k.weight"].quant_type == "Q6_K"
    assert by_name["blk.1.ffn_down_exps.weight"].quant_type == "Q4_K"
    assert by_name["blk.1.ffn_gate_inp.weight"].quant_type == "Q8_0"
    assert by_name["blk.1.attn_norm.weight"].quant_type in ("F32", "BF16")
    assert by_name["output_norm.weight"].quant_type in ("F32", "BF16")
    assert by_name["nextn.layers.0.attn_q.weight"].quant_type == "Q6_K"

    # size math: experts tensor is 4096*1024*288 weights at 4.5 bpw
    exp = by_name["blk.1.ffn_down_exps.weight"]
    assert exp.n_weights == 1024 * 4096 * 288
    assert exp.out_bytes == int(exp.n_weights * BPW["Q4_K"] / 8)
    assert plan.total_out_bytes > 0
    assert plan.weighted_bpw() > 3.5
    assert plan.compression_ratio() > 2.5  # vs BF16 source


def test_plan_coverage_bump_with_imatrix():
    from gfdq.imatrix_format import Imatrix, ImatrixEntry

    preset = get_preset("GFD-Q4_K_XL")
    im = Imatrix(
        entries={
            # well-covered expert tensor
            "blk.1.ffn_down_exps.weight": ImatrixEntry(
                "blk.1.ffn_down_exps.weight", np.ones(4, np.float32), ncall=512
            ),
            # poorly covered attention tensor -> must be bumped
            "blk.1.attn_k.weight": ImatrixEntry(
                "blk.1.attn_k.weight", np.ones(4, np.float32), ncall=4
            ),
        },
        n_chunks=512,
        fmt="dat",
    )
    plan = build_plan(sample_tensors(), preset, imatrix=im)
    by_name = {a.info.name: a for a in plan.assignments}
    assert by_name["blk.1.ffn_down_exps.weight"].quant_type == "Q4_K"
    assert by_name["blk.1.ffn_down_exps.weight"].bumped == ""
    # bumping Q6_K one rung up the ladder lands on Q8_0 (the next tier)
    assert by_name["blk.1.attn_k.weight"].quant_type == "Q8_0"
    assert "coverage" in by_name["blk.1.attn_k.weight"].bumped


def test_plan_sensitivity_bump():
    preset = get_preset("GFD-Q4_K_XL")
    sens = {"blk.44.attn_q": 0.5}  # fragment matches blk.44.attn_q.weight
    plan = build_plan(sample_tensors(), preset, sensitivity=sens, sensitivity_threshold=0.02)
    by_name = {a.info.name: a for a in plan.assignments}
    assert by_name["blk.44.attn_q.weight"].quant_type == "Q8_0"
    assert by_name["blk.1.attn_q.weight"].quant_type == "Q6_K"  # unaffected


def test_tensor_type_file_and_patterns():
    preset = get_preset("GFD-Q4_K_XL")
    plan = build_plan(sample_tensors(), preset)
    lines = plan.tensor_type_file_lines()
    assert any(l.startswith("token_embd.weight=") for l in lines)
    assert not any(".norm" in l for l in lines)  # F32 keepers excluded
    pats = plan.compact_patterns()
    assert pats.get("attn_k.weight") == "Q6_K"
    assert pats.get("ffn_down_exps.weight") == "Q4_K"


def test_format_plan_table_runs():
    plan = build_plan(sample_tensors(), get_preset("GFD-Q2_K_XL"))
    table = format_plan_table(plan, max_rows=5)
    assert "| tensor |" in table and "..." in table
