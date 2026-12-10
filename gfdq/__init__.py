"""GFDQ - GLM Flash Dynamic Quant.

A reproducible pipeline for building Unsloth-Dynamic-style mixed-precision
GGUF quants of MoE models such as zai-org/GLM-5.3-Flash:

1. reuse + merge publicly available importance matrices (imatrix),
2. optionally extend them with fresh calibration chunks,
3. assign per-tensor bit-widths with heuristic rules (default) or optional
   KL-divergence refinement,
4. drive ``llama-quantize`` with an explicit per-tensor type file,
5. emit a size/coverage report for reproducibility.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
