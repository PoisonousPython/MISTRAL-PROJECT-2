"""Read the tensor list of a GGUF file - locally or straight from Hugging Face.

Planning a mixed-precision quant needs every tensor's name, shape and source
type in order to predict the output size before spending hours of
``llama-quantize`` wall time.  GGUF headers are tiny compared to the data, so
for a remote repo we only fetch the header + tensor-info section of each
shard with HTTP ``Range`` requests instead of downloading ~328 GB.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Optional

GGUF_MAGIC = b"GGUF"

# ggml types that carry weights and their approximate bits-per-weight
# (theoretical bytes-per-weight * 8, including scale/min overhead).
BPW: Dict[str, float] = {
    "F32": 32.0,
    "F16": 16.0,
    "BF16": 16.0,
    "Q8_0": 8.5,
    "Q6_K": 6.5625,
    "Q5_K": 5.5,
    "Q5_1": 6.0,
    "Q5_0": 5.5,
    "Q4_K": 4.5,
    "Q4_1": 5.0,
    "Q4_0": 4.5,
    "IQ4_NL": 4.5,
    "IQ4_XS": 4.25,
    "MXFP4": 4.25,
    "Q3_K": 3.4375,
    "Q3_K_S": 3.4375,
    "Q3_K_M": 3.4375,
    "Q3_K_L": 3.4375,
    "IQ3_M": 3.66,
    "IQ3_S": 3.4375,
    "IQ3_XS": 3.3,
    "IQ3_XXS": 3.0625,
    "Q2_K": 2.625,
    "Q2_K_S": 2.625,
    "IQ2_M": 2.7,
    "IQ2_S": 2.5625,
    "IQ2_XS": 2.3125,
    "IQ2_XXS": 2.0625,
    "TQ2_0": 2.0625,
    "IQ1_M": 1.75,
    "IQ1_S": 1.5625,
    "TQ1_0": 1.6875,
}

QUANTABLE = set(BPW) - {"F32", "F16", "BF16"}


@dataclass
class TensorInfo:
    name: str
    dims: List[int]
    ggml_type: str

    @property
    def n_weights(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def bpw(self) -> float:
        return BPW.get(self.ggml_type, 32.0)

    @property
    def bytes_(self) -> int:
        return int(self.n_weights * self.bpw / 8)


def n_weights_of(dims: List[int]) -> int:
    n = 1
    for d in dims:
        n *= d
    return n


# ---------------------------------------------------------------------------
# raw GGUF header parsing (works on a file object; used for HTTP range reads)
# ---------------------------------------------------------------------------

_GGUF_KV_TYPES = {
    0: ("<B", 1),  # u8
    1: ("<b", 1),  # i8
    2: ("<H", 2),  # u16
    3: ("<h", 2),  # i16
    4: ("<I", 4),  # u32
    5: ("<i", 4),  # i32
    6: ("<f", 4),  # f32
    7: ("<?", 1),  # bool
    8: (None, 0),  # string
    9: (None, 0),  # array
    10: ("<Q", 8),  # u64
    11: ("<q", 8),  # i64
    12: ("<d", 8),  # f64
}


def _read_exact(f, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            raise EOFError("unexpected end of GGUF header")
        buf += chunk
    return buf


def _read_str(f) -> str:
    (n,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, n).decode("utf-8", errors="replace")


def _skip_kv(f) -> None:
    _read_str(f)  # key
    (vtype,) = struct.unpack("<I", _read_exact(f, 4))
    if vtype == 8:
        _read_str(f)
    elif vtype == 9:
        (etype,) = struct.unpack("<I", _read_exact(f, 4))
        (count,) = struct.unpack("<Q", _read_exact(f, 8))
        if etype == 8:
            for _ in range(count):
                _read_str(f)
        elif etype == 9:
            raise ValueError("nested arrays in GGUF KV are not supported")
        else:
            fmt, size = _GGUF_KV_TYPES[etype]
            f.seek(size * count, 1)
    else:
        fmt, size = _GGUF_KV_TYPES[vtype]
        f.seek(size, 1)


def parse_gguf_stream(f) -> List[TensorInfo]:
    """Parse magic/version/KVs/tensor-infos from an opened GGUF stream."""
    magic = _read_exact(f, 4)
    if magic != GGUF_MAGIC:
        raise ValueError("not a GGUF file")
    (version,) = struct.unpack("<I", _read_exact(f, 4))
    if version < 2:
        raise ValueError(f"unsupported GGUF version {version}")
    (n_tensors, n_kv) = struct.unpack("<QQ", _read_exact(f, 16))
    for _ in range(n_kv):
        _skip_kv(f)
    tensors: List[TensorInfo] = []
    for _ in range(n_tensors):
        name = _read_str(f)
        (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
        dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims)))
        (ttype,) = struct.unpack("<I", _read_exact(f, 4))
        f.seek(8, 1)  # offset (absolute, not needed for planning)
        tensors.append(TensorInfo(name=name, dims=dims, ggml_type=str(ttype)))
    return tensors


# GGUF type enum -> name.  Prefers the maintained enum from the `gguf`
# package (gguf.constants.GGMLQuantizationType); the table below is the
# fallback for ggml type ids if that import is unavailable.
_GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L",
    14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
    19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
    23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
    28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
    34: "TQ1_0", 35: "TQ2_0", 38: "MXFP4",
}


def _friendly_type(ttype: str) -> str:
    if not ttype.isdigit():
        return ttype
    idx = int(ttype)
    try:
        from gguf.constants import GGMLQuantizationType

        try:
            return GGMLQuantizationType(idx).name
        except ValueError:
            pass
    except ImportError:
        pass
    return _GGML_TYPE_NAMES.get(idx, f"type{idx}")


def read_tensor_list_local(path: str) -> List[TensorInfo]:
    """Read the tensor list of a local GGUF (header only, memory-cheap)."""
    with open(path, "rb") as f:
        infos = parse_gguf_stream(f)
    for t in infos:
        t.ggml_type = _friendly_type(t.ggml_type)
    return infos


def read_tensor_list_hf(repo_id: str, token: Optional[str] = None) -> List[TensorInfo]:
    """Read the tensor lists of all shards of a HF GGUF repo via HTTP ranges."""
    from huggingface_hub import HfApi, hf_hub_url
    import urllib.request

    api = HfApi(token=token)
    info = api.model_info(repo_id, files_metadata=True)
    shards = sorted(
        s.rfilename
        for s in (info.siblings or [])
        if s.rfilename.endswith(".gguf")
    )
    if not shards:
        raise ValueError(f"no GGUF shards found in {repo_id!r}")

    headers = {}
    tok = token or __import__("os").environ.get("HF_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    tensors: List[TensorInfo] = []
    for shard in shards:
        url = hf_hub_url(repo_id, shard)
        # GGUF headers are a few MB at most for big models; 64 MiB is safe.
        req = urllib.request.Request(url, headers={"Range": "bytes=0-67108863", **headers})
        with urllib.request.urlopen(req) as resp:  # noqa: S310
            import io

            body = resp.read()
        try:
            tensors.extend(parse_gguf_stream(io.BytesIO(body)))
        except EOFError:
            # Very large KV section; retry with a bigger window.
            req = urllib.request.Request(
                url, headers={"Range": "bytes=0-268435455", **headers}
            )
            with urllib.request.urlopen(req) as resp:  # noqa: S310
                body = resp.read()
            tensors.extend(parse_gguf_stream(io.BytesIO(body)))
    for t in tensors:
        t.ggml_type = _friendly_type(t.ggml_type)
    return tensors


def read_tensor_list(source: str, token: Optional[str] = None) -> List[TensorInfo]:
    """Local path or HF ``repo_id`` -> tensor list."""
    import os

    if os.path.exists(source):
        return read_tensor_list_local(source)
    return read_tensor_list_hf(source, token=token)
