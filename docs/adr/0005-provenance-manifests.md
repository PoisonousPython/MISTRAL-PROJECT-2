# ADR-0005: Sidecar SHA-256 provenance manifests for merged imatrices

## Status

Accepted

## Context

The security design review identified the pipeline's principal trust
boundary as "Hugging Face downloads → merge → released quant": gfdq
consumes imatrix files from arbitrary public repos, and the legacy `.dat`
interchange format (ADR-0004) has no room for integrity metadata. Without
an audit trail, an artifact substituted upstream between download and merge
- or a stale file silently re-used from cache - is invisible in the final
quant, and a released artifact cannot be tied to its inputs.

## Decision

We will write a JSON sidecar manifest (`<output>.manifest.json`) next to
every merged imatrix, recording the streamed SHA-256, byte size, effective
weight and chunk count of each input file plus the gfdq version, and we
will support pinned Hugging Face revisions on download.

## Consequences

### Positive

- Released quants become auditable: the manifest answers "exactly which
  calibration artifacts, at which content, produced this file".
- Tampering, cache staleness and partial re-downloads are detectable with
  `verify_inputs()`; downloads can be pinned with `--revision`.
- No format change to `.dat` is required - the manifest is additive.

### Negative

- The sidecar can be lost or separated from the `.dat` file (it is not
  embedded, because the interchange format has no extension point); a
  manifest without its file verifies nothing.
- SHA-256 proves *integrity against the manifest*, not authenticity of the
  original upload - a malicious repo owner can re-upload and re-hash;
  pinning to a commit SHA mitigates but requires operator discipline.
- One extra file per merge to manage (gitignored by default, which can
  surprise users who want it versioned).

### Neutral

- Hashing multi-GB imatrix inputs is streamed and adds seconds at most.

## Alternatives considered

- **Status quo (no integrity metadata)**: zero friction, but the
  highest-severity finding of the security review; rejected.
- **Embed digests in the `.dat` dataset field**: keeps one file, but
  overloads a free-form string that llama.cpp treats as the dataset path
  and would surface garbage in GGUF metadata; rejected.
- **Sign manifests (GPG/cosign)**: real authenticity, but adds key
  management to a local quantization tool; deferred until there is a
  distribution channel that needs it.
