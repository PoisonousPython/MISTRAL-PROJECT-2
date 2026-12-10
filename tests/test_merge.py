import numpy as np

from gfdq.imatrix_format import Imatrix, ImatrixEntry
from gfdq.imatrix_merge import merge_imatrices


def make(name, n_chunks, base):
    return Imatrix(
        entries={
            "blk.0.attn_k.weight": ImatrixEntry(
                name="blk.0.attn_k.weight",
                values=np.full(8, base * n_chunks, dtype=np.float32),
                ncall=n_chunks,
            )
        },
        n_chunks=n_chunks,
        dataset=name,
        fmt="dat",
        source=name,
    )


def test_merge_weighted_by_chunks():
    # file A: mean 1.0 over 100 chunks, file B: mean 3.0 over 100 chunks
    merged, warns = merge_imatrices([(make("A", 100, 1.0), 1.0), (make("B", 100, 3.0), 1.0)])
    assert not warns
    assert merged.n_chunks == 200
    entry = merged.entries["blk.0.attn_k.weight"]
    # expected merged mean = (1*100 + 3*100) / 200 = 2.0; stored = mean * ncall
    expected = 2.0 * 200
    np.testing.assert_allclose(entry.values, expected, rtol=1e-5)
    assert entry.ncall == 200


def test_merge_manual_weights_override_chunk_weighting():
    merged, _ = merge_imatrices(
        [(make("A", 100, 1.0), 9.0), (make("B", 100, 3.0), 1.0)]
    )
    # effective weights: A=9*100, B=1*100 -> mean = (9*1 + 1*3)/10 = 1.2
    expected = 1.2 * 200
    np.testing.assert_allclose(
        merged.entries["blk.0.attn_k.weight"].values, expected, rtol=1e-5
    )


def test_merge_size_mismatch_skips():
    a = make("A", 10, 1.0)
    b = make("B", 10, 2.0)
    b.entries["blk.0.attn_k.weight"].values = np.zeros(4, dtype=np.float32)
    merged, warns = merge_imatrices([(a, 1.0), (b, 1.0)])
    assert warns and "size mismatch" in warns[0].message
    # still contains the entry from A
    np.testing.assert_allclose(
        merged.entries["blk.0.attn_k.weight"].values,
        1.0 * 20,
        rtol=1e-5,
    )


def test_merge_rename_aligns_tensor_names():
    a = make("A", 10, 1.0)
    b = make("B", 10, 2.0)
    b.entries = {
        "model.layers.0.self_attn.k_proj.weight": b.entries.pop("blk.0.attn_k.weight")
    }
    merged, warns = merge_imatrices(
        [(a, 1.0), (b, 1.0)],
        renames=[(r"model\.layers\.(\d+)\.self_attn\.k_proj", r"blk.\1.attn_k")],
    )
    assert not warns
    assert list(merged.entries) == ["blk.0.attn_k.weight"]


def test_merge_include_exclude():
    im = Imatrix(
        entries={
            "blk.0.attn_k.weight": ImatrixEntry("blk.0.attn_k.weight", np.ones(4, np.float32), 10),
            "blk.0.ffn_down_exps.weight": ImatrixEntry("blk.0.ffn_down_exps.weight", np.ones(4, np.float32), 10),
        },
        n_chunks=10,
        source="x",
        fmt="dat",
    )
    merged, _ = merge_imatrices([(im, 1.0)], include=r"attn")
    assert list(merged.entries) == ["blk.0.attn_k.weight"]
    merged2, _ = merge_imatrices([(im, 1.0)], exclude=r"exps")
    assert list(merged2.entries) == ["blk.0.attn_k.weight"]
