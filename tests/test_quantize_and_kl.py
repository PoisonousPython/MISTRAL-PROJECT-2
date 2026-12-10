"""Tests for the quantize driver contract and the experimental KL math."""

import numpy as np
import pytest

from gfdq.gguf_header import BPW, TensorInfo
from gfdq.kl_refine import group_quantize_sim, sym_kl, tensor_kl_score
from gfdq.presets import get_preset
from gfdq.quantize import QuantizeCommand, command_from_plan, warn_if_requantize
from gfdq.tensor_map import build_plan


# ---------------------------------------------------------------------------
# QuantizeCommand contract
# ---------------------------------------------------------------------------


def test_argv_order_matches_llama_quantize_cli():
    cmd = QuantizeCommand(
        source="src.gguf",
        output="out.gguf",
        base_type="Q4_K",
        imatrix="merged.imatrix",
        tensor_type_file="tensor-types.txt",
        token_embedding_type="Q8_0",
        output_tensor_type="Q6_K",
        extra_args=["--allow-requantize"],
    )
    argv = cmd.argv()
    assert argv[:2] == ["llama-quantize", "--imatrix"]
    assert "--tensor-type-file" in argv
    assert "--token-embedding-type" in argv
    assert "--output-tensor-type" in argv
    # positional args must come last: source, output, base type
    assert argv[-3:] == ["src.gguf", "out.gguf", "Q4_K"]
    assert argv.index("--allow-requantize") < argv.index("src.gguf")


def test_command_from_plan_uses_class_types(tmp_path):
    from tests.test_tensor_map import sample_tensors

    plan = build_plan(sample_tensors(), get_preset("GFD-Q4_K_XL"))
    cmd = command_from_plan(plan, "src.gguf", "out.gguf")
    assert cmd.base_type == "Q4_K"  # experts type
    assert cmd.token_embedding_type == "Q8_0"
    assert cmd.output_tensor_type == "Q6_K"


def test_warn_if_requantize_detects_quantized_source(tmp_path):
    gguf = pytest.importorskip("gguf")
    path = str(tmp_path / "q4.gguf")
    w = gguf.GGUFWriter(path, "glm5")
    # raw Q8_0 payload: rows must be a multiple of the 34-byte block size
    w.add_tensor(
        "blk.0.attn_k.weight",
        np.zeros((32, 68), np.uint8),
        raw_dtype=gguf.GGMLQuantizationType.Q8_0,
    )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    warnings = warn_if_requantize(path)
    assert warnings and "Q8_0" in warnings[0]


# ---------------------------------------------------------------------------
# KL refinement math (pure numpy)
# ---------------------------------------------------------------------------


def test_sym_kl_identical_distributions_is_zero():
    x = np.random.default_rng(0).normal(size=10_000)
    assert sym_kl(x, x) == 0.0


def test_sym_kl_increases_with_distortion():
    rng = np.random.default_rng(1)
    x = rng.normal(size=10_000)
    scores = [sym_kl(x, x + s * rng.normal(size=10_000)) for s in (0.05, 0.2, 1.0)]
    assert scores[0] < scores[1] < scores[2]
    assert all(s > 0 for s in scores)


def test_group_quantize_sim_is_bounded_and_close():
    rng = np.random.default_rng(2)
    w = rng.normal(size=(64, 256))
    q = group_quantize_sim(w, bits=4, group_size=64)
    assert q.shape == w.shape
    # reconstruction error must be small relative to weight range
    err = np.abs(q - w).max()
    span = w.max() - w.min()
    assert err < span / (2**4)


def test_tensor_kl_score_ordering_by_bits():
    rng = np.random.default_rng(3)
    w = rng.normal(size=(32, 64))
    x = rng.normal(size=(512, 64))
    kl_2bit = tensor_kl_score(w, x, bits=2)
    kl_6bit = tensor_kl_score(w, x, bits=6)
    assert kl_2bit > kl_6bit >= 0


# ---------------------------------------------------------------------------
# coverage bump boundary (test-design partition: min/off-by-one)
# ---------------------------------------------------------------------------


def test_coverage_bump_boundary_at_min_chunks():
    from gfdq.imatrix_format import Imatrix, ImatrixEntry

    preset = get_preset("GFD-Q4_K_XL")

    def im_with(ncall):
        return Imatrix(
            entries={
                "blk.1.attn_k.weight": ImatrixEntry(
                    "blk.1.attn_k.weight", np.ones(4, np.float32), ncall=ncall
                )
            },
            n_chunks=max(ncall, 1),
            fmt="dat",
        )

    tensors = [TensorInfo("blk.1.attn_k.weight", [64, 64], "BF16")]
    # ncall == threshold-1 -> bumped (Q6_K -> Q8_0)
    plan = build_plan(tensors, preset, imatrix=im_with(31), min_coverage_chunks=32)
    assert plan.assignments[0].quant_type == "Q8_0"
    # ncall == threshold -> NOT bumped (boundary)
    plan = build_plan(tensors, preset, imatrix=im_with(32), min_coverage_chunks=32)
    assert plan.assignments[0].quant_type == "Q6_K"
    assert plan.assignments[0].bumped == ""


def test_bpw_table_is_complete_for_ladder():
    from gfdq.tensor_map import LADDER

    for t in LADDER:
        assert t in BPW, f"ladder type {t} missing from BPW table"


# ---------------------------------------------------------------------------
# guardrail self-audit additions
# ---------------------------------------------------------------------------


def test_run_quantize_dry_run_uses_explicit_binary(tmp_path):
    import subprocess as sp

    from gfdq.quantize import QuantizeCommand, run_quantize

    cmd = QuantizeCommand(
        source="src.gguf", output="out.gguf", base_type="Q4_K", binary="/bin/true"
    )
    proc = run_quantize(cmd, dry_run=True, binary="/bin/true")
    assert isinstance(proc, sp.CompletedProcess)
    assert proc.returncode == 0


def test_find_binary_raises_without_path(monkeypatch):
    import pytest

    from gfdq.quantize import QuantizeError, find_binary

    monkeypatch.setenv("PATH", "/nonexistent-bin-dir")
    with pytest.raises(QuantizeError, match="llama-quantize not found"):
        find_binary()


def test_plan_report_contains_sections(tmp_path):
    from gfdq.report import plan_report
    from tests.test_tensor_map import sample_tensors

    plan = build_plan(sample_tensors(), get_preset("GFD-Q4_K_XL"))
    report = plan_report(plan, "src.gguf", output_name="out.gguf")
    assert "# GFDQ quantization plan - GFD-Q4_K_XL" in report
    assert "## Size" in report
    assert "weighted bpw" in report
    assert "## Per-class breakdown" in report
    assert "experts" in report


def test_gguf_imatrix_provenance_reads_kvs(tmp_path):
    gguf = pytest.importorskip("gguf")

    from gfdq.imatrix_hub import gguf_imatrix_provenance

    path = str(tmp_path / "q.gguf")
    w = gguf.GGUFWriter(path, "glm5")
    w.add_string("quantize.imatrix.file", "merged.imatrix")
    w.add_string("quantize.imatrix.dataset", "calib.txt")
    w.add_uint32("quantize.imatrix.entries_count", 42)
    w.add_uint32("quantize.imatrix.chunks_count", 128)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    prov = gguf_imatrix_provenance(path)
    assert prov["quantize.imatrix.file"] == "merged.imatrix"
    assert prov["quantize.imatrix.dataset"] == "calib.txt"
    assert prov["quantize.imatrix.entries_count"] == 42
    assert prov["quantize.imatrix.chunks_count"] == 128
