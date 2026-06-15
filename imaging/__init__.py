"""Imaging layer for OsteoRisk — preprocessing, segmentation, biomarker extraction.

The deep model (``build_unet``) is imported lazily (PEP 562) so the torch-free
classical pipeline works without PyTorch installed.
"""

from __future__ import annotations

from imaging.biomarkers import extract_biomarkers
from imaging.preprocessing import preprocess_study
from imaging.segmentation import ClassicalSegmenter, dice_score


def __getattr__(name: str):
    if name == "build_unet":
        from imaging.segmentation import build_unet

        return build_unet
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["preprocess_study", "ClassicalSegmenter", "dice_score", "extract_biomarkers", "build_unet"]
