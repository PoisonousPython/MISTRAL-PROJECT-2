# ADR-0002: Data-driven heuristic bit map with a quality ladder, not Strategy classes

## Status

Accepted

## Context

Dynamic quantization assigns one of ~20 GGML quant types to each of ~600
tensors. The assignment depends on three independent inputs: a tensor-class
rule table (attention vs MoE experts vs router...), a quality ladder
(`TQ1_0 → ... → F16`) used for bumps, and optional per-tensor KL
sensitivity scores. The tensor classes are stable (they follow llama.cpp
GGUF naming), while the rules themselves are expected to be tuned per
preset and per model family.

## Decision

We will keep the bit assignment data-driven — regex class rules, a flat
`LADDER` list, preset dictionaries and two pure bump functions — rather
than introducing Strategy/registry abstractions over tensor classes.

## Consequences

### Positive

- Adding a preset is a data change (one `Preset` entry); adding a tensor
  class is one regex plus one dict key. Review diffs stay small.
- The whole planner is pure and unit-testable without I/O; boundary
  behaviour (e.g. the coverage threshold) is directly testable.

### Negative

- Quant types are plain strings, so an invalid type string is only caught
  against the `BPW` table at plan time, not at type-check time.
- Regex rules encode architecture assumptions that can silently miss an
  unknown tensor naming scheme; unknown block tensors therefore default to
  the conservative attention class rather than the cheap one.

### Neutral

- If a third independent bump source appears, revisit: three similar bump
  sites would justify extracting a small bump-pipeline abstraction.

## Alternatives considered

- **Status quo (uniform quantization type from llama-quantize defaults)**:
  simplest possible pipeline, but wastes bits on resilient MoE expert
  tensors and starves fragile attention tensors; this is precisely what
  dynamic assignment exists to fix.
- **Strategy pattern with one class per tensor class**: adds six classes of
  boilerplate to encode what is currently a 10-row table, with no
  additional variation axis; rejected per the design-pattern review.
- **Chain of Responsibility for bumps**: hides the ladder ordering that is
  the actual invariant; the explicit `LADDER` list plus `bump_type()` keeps
  it visible and testable; rejected.
