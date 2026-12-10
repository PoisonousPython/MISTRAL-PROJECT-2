# ADR-0003: Plan from GGUF headers via HTTP range requests

## Status

Accepted

## Context

The planner must know every tensor's name, shape and source type to
forecast output size and emit the `--tensor-type-file`. Tensor metadata
lives in GGUF headers, which are kilobytes-to-megabytes, while the weights
are hundreds of gigabytes. Requiring a local checkpoint before *planning*
would force users to download the model twice (once to plan, once to
quantize) or plan blind.

## Decision

We will read only the header + tensor-info section of each GGUF shard —
from a local file handle, or over HTTP `Range` requests against Hugging
Face URLs when given a repo id — and treat the header as the single source
of truth for planning.

## Consequences

### Positive

- `gfdq plan` completes in seconds against a remote repo with no
  multi-hundred-GB download.
- The same parser serves local files (used by tests to verify against real
  GGUFs produced by gguf-py) and remote repos with no duplicated logic.

### Negative

- The parser re-implements part of the GGUF spec (KV skipping, tensor
  infos); a GGUF format revision can break it independently of the `gguf`
  package we otherwise depend on.
- Type-id → name mapping drifts as llama.cpp adds quant types; we prefer
  the `gguf` package's enum at runtime and fall back to a table, but a new
  type in a remote header can surface as `typeNN` until both are updated.

### Neutral

- Planning against a remote repo only tells the truth about that repo's
  shard layout; quantization still requires the local BF16 file, and size
  forecasts remain theoretical (metadata + F32 keepers excluded).

## Alternatives considered

- **Status quo (require the local GGUF for planning)**: zero extra parser
  code, but the plan-then-quantize workflow needs a full download first;
  rejected as user-hostile.
- **Reconstruct shapes from `config.json`**: avoids the parser but couples
  the planner to each architecture's parameter-shape math and breaks on
  hybrid architectures like GLM-5.3-Flash (KDA + sparse MLA + mHC);
  rejected.
- **Use `gguf.GGUFReader` for remote repos**: it requires a seekable file
  object and would download whole shards; rejected.
