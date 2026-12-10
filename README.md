# gfdq — GLM Flash Dynamic Quant

A reproducible pipeline for building **dynamic mixed-precision GGUF quants**
of large MoE models — built and tested against **[zai-org/GLM-5.3-Flash]**
(320B-total / 18B-active, 45 layers, 288 experts, hybrid KDA + sparse MLA
attention, native FP8, MIT license), but architecture-agnostic in its
tensor-name rules.

The same technique that made "Unsloth Dynamic" quants the de-facto standard
for MoE compression — *give fragile tensors more bits, resilient tensors
fewer bits* — implemented as an open, inspectable pipeline:

1. **Reuse public importance matrices.** Find and download imatrix files
   other quantizers already published, instead of re-running calibration on
   a ~328 GB checkpoint.
2. **Merge & extend imatrices.** Weighted-merge several public imatrices
   (by calibration chunk count) into one broader-coverage imatrix — the
   cheapest quality lever for low-bit quants. Optionally extend with your
   own calibration chunks via `llama-imatrix`.
3. **Plan the bit map.** Classify every tensor (attention / MoE experts /
   router / embeddings / norms / MTP) and assign quant types from a named
   preset, with two dynamic refinements:
   - *coverage bump* — tensors whose imatrix entry has too few calibration
     chunks get one rung more precision (a poor imatrix underestimates
     importance and causes silent answer flips);
   - *sensitivity bump* — optional per-tensor KL-divergence scores from the
     experimental GPU refiner override the heuristic.
4. **Quantize.** Drive `llama-quantize` with an explicit `--tensor-type-file`
   and the merged `--imatrix`.
5. **Report.** Emit `REPORT.md`: per-class sizes, weighted bpw, compression
   ratio vs the source checkpoint, bumped tensors and imatrix provenance.

[zai-org/GLM-5.3-Flash]: https://huggingface.co/zai-org/GLM-5.3-Flash

## Install

```bash
pip install -e .            # library + `gfdq` CLI (needs numpy, gguf, huggingface_hub)
# plus a llama.cpp build for the quantization step itself:
# cmake -B build && cmake --build build -j --target llama-quantize llama-imatrix
```

Python 3.10+ recommended. `kl-refine` additionally needs `torch` +
`transformers` and a GPU (it is optional and experimental).

## Quick start

```bash
# 1. find public imatrices for GLM-5.3-Flash GGUF repos
gfdq imatrix discover --query "GLM-5.3-Flash GGUF"

# 2. download the ones you want to reuse
gfdq imatrix download --repo <owner>/<model>-GGUF --dest imatrices/

# 3. merge them into one broader-coverage imatrix
gfdq imatrix merge imatrices/a.imatrix imatrices/b.imatrix -o merged.imatrix

# 4. plan the per-tensor bit map and forecast the output size
#    (--source accepts a local BF16 GGUF *or* an HF repo id: the tensor list
#     is read from GGUF headers over HTTP range requests, no 328 GB download)
gfdq plan --source <owner>/GLM-5.3-Flash-BF16-GGUF --preset GFD-Q4_K_XL \
          --imatrix merged.imatrix

# 5. quantize with llama.cpp
gfdq quantize --source GLM-5.3-Flash-BF16.gguf --output GLM-5.3-Flash-GFD-Q4_K_XL.gguf \
              --imatrix merged.imatrix --binary build/bin/llama-quantize
```

`gfdq plan` writes `tensor-types.txt` + `REPORT.md`; `gfdq quantize` consumes
both. See `examples/pipeline_glm53flash.sh` for the full chain.

## Presets

| preset | experts | attn | emb/out | target | note |
|---|---|---|---|---|---|
| `GFD-Q4_K_XL` | Q4_K | Q6_K | Q8_0 / Q6_K | ~4.x bpw | balanced, recommended |
| `GFD-Q3_K_XL` | Q3_K | Q6_K | Q8_0 / Q6_K | ~3.x bpw | long-context protection |
| `GFD-Q2_K_XL` | Q2_K | Q5_K | Q6_K / Q5_K | ~2.x bpw | smallest sensible |
| `GFD-IQ2_M` | IQ2_M | Q4_K | Q6_K / Q5_K | <3 bpw | i-quant, needs imatrix |
| `GFD-TQ1_0` | TQ1_0 | IQ3_XXS | Q5_K / Q5_K | ~1.7 bpw | experimental ternary |

Sizes are theoretical (weights only). Real files add GGUF metadata, F32
norms/biases and MTP layers.

## Why merging imatrices works

Legacy imatrix files store, per tensor column, `sum(x²)/count × ncall`.
Dividing by `ncall` recovers the true per-chunk mean, so files with
different chunk counts can be combined:

```
mean_merged = Σ wᵢ · (storedᵢ / ncallᵢ) / Σ wᵢ        (wᵢ defaults to ncallᵢ)
```

The merged file is written back on the same scale with
`ncall = Σ ncallᵢ`, which is exactly what `llama-quantize` expects. Merging
N imatrices ≈ calibrating on the union of their datasets — without paying
for the calibration run.

## Trust model & artifact integrity

gfdq downloads **untrusted** imatrix files from arbitrary Hugging Face
repos and feeds them to llama.cpp. The design controls for this:

- Every `gfdq imatrix merge` writes a sidecar `<output>.manifest.json`
  recording the SHA-256, size, weight and chunk count of each input. Verify
  before releasing with `verify_inputs()` or by re-running the merge.
- Pin downloads to a commit SHA (`gfdq imatrix download --repo ... --revision <sha>`)
  so upstream content cannot change silently between your planning and
  release runs.
- The `.dat` parser bounds-checks every length field against the actual
  file size before allocating, so hostile files fail with a `ValueError`,
  not an OOM.
- An imatrix can only influence *quantization scale selection* — it cannot
  inject code into the resulting GGUF. The remaining trust question is the
  GGUF you quantize *from* and the runtime you load it with; verify those
  against upstream checksums yourself.

The HF token is read from the environment (`HF_TOKEN`) or `--token` and is
never written to logs, reports or manifests.

## Starting checkpoint warning

`gfdq quantize` refuses (with a warning) to requantize an already-quantized
GGUF. Quantize from a **BF16 or F16** GGUF conversion — e.g.
`zai-org/GLM-5.3-Flash-BF16` — otherwise quality degrades severely.

## Repo layout

```
gfdq/
  imatrix_format.py   .dat parser/writer (llama.cpp binary spec) + format dispatcher
  imatrix_gguf.py     schema-agnostic reader for GGUF-container imatrices
  imatrix_merge.py    weighted merge, rename/include/exclude rules
  imatrix_hub.py      HF discovery + download of public imatrices
  gguf_header.py      GGUF tensor-list reader (local file or HTTP range requests)
  presets.py          named mixed-precision recipes
  tensor_map.py       heuristic dynamic bit assignment + coverage/sensitivity bumps
  kl_refine.py        experimental per-tensor KL sensitivity (GPU)
  quantize.py         llama-quantize driver
  report.py           Markdown reporting
  cli.py / cli_imatrix.py   gfdq command-line interface
  provenance.py       SHA-256 sidecar manifests for merged imatrices
docs/adr/            architecture decision records (Nygard format)
tests/                39 tests incl. byte-level .dat spec check and real-GGUF round-trip
```

Key design decisions and their trade-offs are documented in
[docs/adr/](docs/adr/).

## Roadmap (v0.2+, additive-only)

- `gfdq imatrix inspect --json` machine-readable output
- extend imatrix with fresh calibration chunks via the bundled
  `llama-imatrix` binary (`--output-format dat`)
- GLM-5.3-Flash-specific verified layer-name map for `kl-refine`

## License

AGPL-3.0 (inherited from this repository).
