# ADR-0004: Legacy `.dat` as the canonical imatrix interchange format

## Status

Accepted

## Context

llama.cpp currently writes imatrices in two containers: the legacy binary
`.dat` format and a newer GGUF-based container (default on recent builds).
Public imatrix files distributed on Hugging Face (Unsloth, Bartowski,
community quantizers) overwhelmingly ship the legacy `.dat` layout, whose
byte format is stable and verifiable against `tools/imatrix/imatrix.cpp`.
The GGUF container's entry schema has changed between llama.cpp versions,
and its normative definition could not be retrieved while developing this
pipeline, so the reader had to be written schema-agnostically.

## Decision

We will use the legacy `.dat` format as the canonical interchange and
output format for all imatrix operations (merge, extend, quantize input),
while still *reading* GGUF-container imatrices through a best-effort,
self-detecting parser.

## Consequences

### Positive

- The merge/extend/quantize path depends on a stable, byte-level-tested
  format (see `tests/test_imatrix_format.py::test_dat_layout_matches_llama_cpp_spec`).
- Every public imatrix the pipeline is likely to consume is already in this
  format, or trivially converted.

### Negative

- `llama-imatrix` must be invoked with `--output-format dat` when extending
  a merged imatrix with fresh calibration; forgetting the flag produces a
  container our writer cannot emit.
- The GGUF reader may silently mis-parse a future schema revision; it
  raises loudly only when it finds no recognizable entries at all.

### Neutral

- Stats blocks appended by newer builds after the dataset field are
  tolerated and ignored with a warning on stderr.

## Alternatives considered

- **Status quo (GGUF container everywhere)**: matches upstream's default
  direction, but the schema churn plus unverifiable layout made it a poor
  interchange target today; revisit when the GGUF imatrix schema is stable
  and documented.
- **Invent a new gfdq-native format**: maximally controlled but adds a
  conversion step for every public file and every llama.cpp tool; rejected.
