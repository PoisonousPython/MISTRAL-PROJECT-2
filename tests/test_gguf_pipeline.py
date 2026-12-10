"""End-to-end-ish check: build a tiny real GGUF with gguf-py, then verify the
header parser + full plan pipeline against it."""

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")


def write_tiny_gguf(path):
    w = gguf.GGUFWriter(path, "glm5")
    w.add_tensor("blk.0.attn_k.weight", np.zeros((16, 16), np.float16))
    w.add_tensor("blk.0.ffn_down_exps.weight", np.zeros((8, 16, 4), np.float16))
    w.add_tensor("token_embd.weight", np.zeros((32, 16), np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_plan_against_real_gguf(tmp_path):
    from gfdq.gguf_header import read_tensor_list
    from gfdq.presets import get_preset
    from gfdq.tensor_map import build_plan

    path = write_tiny_gguf(str(tmp_path / "tiny.gguf"))
    tensors = read_tensor_list(path)
    names = {t.name for t in tensors}
    assert names == {"blk.0.attn_k.weight", "blk.0.ffn_down_exps.weight", "token_embd.weight"}
    assert all(t.ggml_type in ("F16", "BF16") for t in tensors)

    plan = build_plan(tensors, get_preset("GFD-Q4_K_XL"))
    by_name = {a.info.name: a for a in plan.assignments}
    assert by_name["token_embd.weight"].quant_type == "Q8_0"
    assert by_name["blk.0.attn_k.weight"].quant_type == "Q6_K"
    assert by_name["blk.0.ffn_down_exps.weight"].quant_type == "Q4_K"

    lines = plan.tensor_type_file_lines()
    assert "token_embd.weight=Q8_0" in lines
    assert "blk.0.ffn_down_exps.weight=Q4_K" in lines
