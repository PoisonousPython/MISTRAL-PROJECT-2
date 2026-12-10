import struct

import numpy as np
import pytest

from gfdq.imatrix_format import Imatrix, ImatrixEntry, load_any, read_dat, write_dat


def make_imatrix(n_chunks=48, n_entries=4, nval=16):
    rng = np.random.default_rng(42)
    entries = {}
    for i in range(n_entries):
        entries[f"blk.{i}.attn_k.weight"] = ImatrixEntry(
            name=f"blk.{i}.attn_k.weight",
            values=(rng.random(nval).astype(np.float32) + 0.5) * n_chunks,
            ncall=n_chunks,
        )
    return Imatrix(
        entries=entries, n_chunks=n_chunks, dataset="calib.txt", fmt="dat"
    )


def test_dat_roundtrip(tmp_path):
    im = make_imatrix()
    path = str(tmp_path / "test.imatrix")
    write_dat(im, path)
    back = read_dat(path)
    assert back.fmt == "dat"
    assert back.n_chunks == 48
    assert back.dataset == "calib.txt"
    assert set(back.entries) == set(im.entries)
    for name, entry in im.entries.items():
        np.testing.assert_allclose(back.entries[name].values, entry.values, rtol=1e-6)
        assert back.entries[name].ncall == entry.ncall


def test_dat_layout_matches_llama_cpp_spec(tmp_path):
    """Byte-level check against the format in llama.cpp imatrix.cpp."""
    im = make_imatrix(n_chunks=7, n_entries=1, nval=3)
    im.entries["blk.0.attn_k.weight"].values[:] = [1.0, 2.0, 3.5]
    path = str(tmp_path / "spec.imatrix")
    write_dat(im, path)
    raw = open(path, "rb").read()
    off = 0
    (n_entries,) = struct.unpack_from("<i", raw, off); off += 4
    assert n_entries == 1
    (nlen,) = struct.unpack_from("<i", raw, off); off += 4
    name = raw[off : off + nlen].decode(); off += nlen
    assert name == "blk.0.attn_k.weight"
    ncall, nval = struct.unpack_from("<ii", raw, off); off += 8
    assert (ncall, nval) == (7, 3)
    vals = np.frombuffer(raw, "<f4", 3, off); off += 12
    np.testing.assert_allclose(vals, [1.0, 2.0, 3.5])
    chunks, dlen = struct.unpack_from("<ii", raw, off); off += 8
    assert chunks == 7 and dlen == len(b"calib.txt")
    assert raw[off:] == b"calib.txt"


def test_load_any_dispatch(tmp_path):
    im = make_imatrix()
    p = str(tmp_path / "a.imatrix")
    write_dat(im, p)
    assert load_any(p).n_chunks == 48


def test_read_dat_rejects_garbage(tmp_path):
    p = tmp_path / "bad.bin"
    p.write_bytes(struct.pack("<i", -5))
    with pytest.raises(ValueError):
        read_dat(str(p))
