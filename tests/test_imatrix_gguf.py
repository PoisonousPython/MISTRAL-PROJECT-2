"""Tests for the schema-agnostic GGUF imatrix container reader."""

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from gfdq.imatrix_format import load_any  # noqa: E402
from gfdq.imatrix_gguf import read_gguf  # noqa: E402


def write_imatrix_gguf(path, with_kv_metadata=True):
    """Simulate an imatrix GGUF container: entries stored as F32 tensors."""
    w = gguf.GGUFWriter(path, "imatrix")
    if with_kv_metadata:
        w.add_string("imatrix.dataset", "calib.txt")
    w.add_tensor(
        "blk.0.attn_k.weight",
        np.arange(8, dtype=np.float32) + 1.0,
    )
    w.add_tensor(
        "blk.0.ffn_down_exps.weight",
        np.full(16, 2.5, dtype=np.float32),
    )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_read_gguf_tensor_strategy(tmp_path):
    path = write_imatrix_gguf(str(tmp_path / "im.gguf"))
    im = read_gguf(path)
    assert im.fmt == "gguf"
    assert set(im.entries) == {"blk.0.attn_k.weight", "blk.0.ffn_down_exps.weight"}
    np.testing.assert_allclose(
        im.entries["blk.0.attn_k.weight"].values, np.arange(8) + 1.0
    )


def test_load_any_dispatches_on_magic(tmp_path):
    path = write_imatrix_gguf(str(tmp_path / "im.gguf"))
    im = load_any(path)
    assert im.fmt == "gguf"


def test_read_gguf_empty_container_raises(tmp_path):
    path = str(tmp_path / "empty.gguf")
    w = gguf.GGUFWriter(path, "glm5")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with pytest.raises(ValueError, match="no imatrix entries"):
        read_gguf(path)
