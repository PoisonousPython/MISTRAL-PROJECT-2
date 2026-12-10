"""Tests for provenance manifests and parser hardening (security design review)."""

import hashlib
import json
import struct

import numpy as np
import pytest

from gfdq.imatrix_format import Imatrix, ImatrixEntry, read_dat, write_dat
from gfdq.provenance import (
    InputDigest,
    read_manifest,
    sha256_file,
    verify_inputs,
    write_manifest,
)


# ---------------------------------------------------------------------------
# provenance manifest
# ---------------------------------------------------------------------------


def _imatrix_file(tmp_path, name="a.imatrix", n_chunks=10):
    im = Imatrix(
        entries={
            "blk.0.attn_k.weight": ImatrixEntry(
                "blk.0.attn_k.weight", np.ones(4, np.float32), ncall=n_chunks
            )
        },
        n_chunks=n_chunks,
        dataset="calib.txt",
        fmt="dat",
    )
    path = str(tmp_path / name)
    write_dat(im, path)
    return path


def test_sha256_matches_hashlib(tmp_path):
    path = _imatrix_file(tmp_path)
    assert sha256_file(path) == hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_manifest_roundtrip_and_verify(tmp_path):
    path = _imatrix_file(tmp_path)
    manifest_path = write_manifest(
        path,
        [InputDigest(path=path, sha256=sha256_file(path), bytes=1, weight=1.0, n_chunks=10)],
        n_entries=1,
        n_chunks=10,
    )
    assert manifest_path.endswith(".manifest.json")
    loaded = read_manifest(path)
    assert loaded is not None
    assert loaded["n_entries"] == 1
    assert loaded["inputs"][0]["sha256"] == sha256_file(path)

    status = verify_inputs(loaded)
    assert status == {path: "ok"}

    # tamper with the artifact -> verification must fail loudly
    with open(path, "ab") as f:
        f.write(b"x")
    status = verify_inputs(loaded)
    assert status[path].startswith("mismatch")


def test_verify_inputs_reports_missing_file(tmp_path):
    ghost = str(tmp_path / "gone.imatrix")
    manifest = {
        "inputs": [{"path": ghost, "sha256": "0" * 64}]
    }
    status = verify_inputs(manifest)
    assert status[ghost] == "missing"


def test_manifest_is_json_and_records_gfdq_version(tmp_path):
    path = _imatrix_file(tmp_path)
    manifest_path = write_manifest(path, [], n_entries=0, n_chunks=5)
    raw = json.load(open(manifest_path))
    assert raw["gfdq_version"]
    assert manifest_path.endswith(".manifest.json")


# ---------------------------------------------------------------------------
# parser hardening: hostile inputs must not blow up memory or crash badly
# ---------------------------------------------------------------------------


def test_parse_dat_rejects_oversize_value_block(tmp_path):
    # claims 2**31 values but only carries a few bytes
    raw = struct.pack("<i", 1)  # n_entries
    raw += struct.pack("<i", 4) + b"blk."  # name
    raw += struct.pack("<ii", 1, 2**31 - 1)  # ncall, nval (max int32)
    p = tmp_path / "evil.imatrix"
    p.write_bytes(raw)
    with pytest.raises(ValueError, match="corrupt value block"):
        read_dat(str(p))


def test_parse_dat_rejects_oversize_name_length(tmp_path):
    raw = struct.pack("<i", 1)
    raw += struct.pack("<i", 2**30)
    p = tmp_path / "evil2.imatrix"
    p.write_bytes(raw)
    with pytest.raises(ValueError, match="corrupt tensor-name length"):
        read_dat(str(p))
