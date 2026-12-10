# ADR-0001: Reuse and merge public importance matrices instead of recomputing calibration

## Status

Accepted

## Context

Quantizing GLM-5.3-Flash (320B parameters, ~328 GB in native FP8, ~700 GB as
BF16) with imatrix-guided methods requires an importance matrix, which in
turn requires running calibration inference through the full model — a
multi-GPU, hours-long job per calibration dataset. Multiple public imatrix
files for this model already exist (community quantizers publish them
alongside their GGUFs), each computed from a different calibration mix.
Building a custom quant without reusing them wastes the most expensive
input of the pipeline. The pipeline must also stay runnable on CPU-only
machines for everything that is not the final quantization pass.

## Decision

We will discover, download, and weighted-merge existing public imatrix
files — weighting each by its calibration chunk count — instead of
recomputing an importance matrix, and expose fresh calibration only as an
optional extension path.

## Consequences

### Positive

- The entire imatrix stage runs on CPU in minutes instead of GPU-hours.
- A merged imatrix covers a broader input distribution than any single
  public one, which is the known failure mode of low-bit quants.
- Users get better-than-stock low-bit quants with zero calibration cost.

### Negative

- We inherit whatever biases and dataset gaps the public imatrices contain;
  a merged imatrix cannot include distributions none of its sources saw.
- Tensor names in public files may not match current llama.cpp naming, so
  merges can silently drop entries (mitigated by rename rules and explicit
  mismatch warnings).
- Provenance of public files is unverifiable; a corrupted upstream imatrix
  propagates into our output.

### Neutral

- Coverage information (per-entry chunk counts) is preserved and used by the
  planner to bump poorly-calibrated tensors, which bounds some of the risk.

## Alternatives considered

- **Status quo (always recompute calibration with llama-imatrix)**: highest
  fidelity, but requires GPU access to a ~700 GB model and excludes most
  users from the imatrix stage entirely; rejected as the default, kept as
  the optional extension path.
- **Synthesize an imatrix from weight statistics only** (no calibration
  data): CPU-cheap, but importance matrices exist precisely because weight
  statistics do not predict activation sensitivity; rejected.
- **Fine-tune-aware approaches (QAT, GPTQ-style Hessian descent)**: far
  beyond the scope of a quantization pipeline and need training
  infrastructure; rejected.
