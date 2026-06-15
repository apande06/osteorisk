"""Bone / marrow / edema segmentation — classical baseline + 3-D U-Net.

Clinical purpose:
    Segmenting cortical bone, marrow, and the edema lesion is the first step of
    reading a bone stress injury: the edema mask gives the injury burden, the
    cortex mask gives bone geometry (strength), and their relationship gives the
    Fredericson grade. We ship two segmenters: a transparent classical baseline
    (intensity + morphology) and a 3-D U-Net that a research team would train to
    match radiologist gold-standard masks.

Technical purpose:
    ``ClassicalSegmenter`` runs anywhere (NumPy/scikit-image) and is the runnable
    baseline + benchmark reference. ``UNet3D`` / ``UNetSegmenter`` is the deep
    model (MONAI if available, else a compact pure-PyTorch U-Net), exported for
    training where a GPU/PyTorch is available.

Reference: Ronneberger et al., "U-Net", MICCAI 2015; Çiçek et al., "3D U-Net",
MICCAI 2016.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage as ndi

import constants as C

logger = logging.getLogger("osteorisk.segmentation")

# Intensity decision thresholds derived from the nominal bands in constants
# (no magic numbers): midpoints between the relevant tissue classes.
_I = C.INTENSITY
EDEMA_STIR_THR: float = (_I["STIR"]["soft_tissue"] + _I["STIR"]["edema"]) / 2.0
MARROW_T1_THR: float = (_I["T1"]["soft_tissue"] + _I["T1"]["marrow"]) / 2.0
CORTEX_T1_THR: float = (_I["T1"]["cortical_bone"] + _I["T1"]["soft_tissue"]) / 2.0
CORTEX_STIR_THR: float = (_I["STIR"]["cortical_bone"] + _I["STIR"]["marrow"]) / 2.0


class ClassicalSegmenter:
    """Transparent intensity + morphology segmenter (the runnable baseline)."""

    def __init__(self, min_component_vox: int = 12) -> None:
        self.min_component_vox = min_component_vox

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Segment a raw (X, Y, Z, 2) study into the OsteoRisk label map.

        Args:
            image: Raw MRI volume, channels (T1, STIR).

        Returns:
            Integer label volume (X, Y, Z) using :data:`constants.LABELS`.
        """
        t1, stir = image[..., 0], image[..., 1]
        mask = np.zeros(t1.shape, dtype=np.uint8)

        # Priority: marrow -> cortex -> edema (edema overrides; it sits in bone).
        marrow = t1 > MARROW_T1_THR
        cortex = (t1 < CORTEX_T1_THR) & (stir < CORTEX_STIR_THR)
        edema = stir > EDEMA_STIR_THR

        mask[marrow] = C.MARROW_LABEL
        mask[cortex] = C.CORTEX_LABEL
        mask[edema] = C.EDEMA_LABEL

        return self._clean(mask)

    def _clean(self, mask: np.ndarray) -> np.ndarray:
        """Remove tiny speckle components per foreground class."""
        out = mask.copy()
        for lbl in C.FOREGROUND_CLASSES:
            binary = mask == lbl
            labelled, n = ndi.label(binary)
            if n == 0:
                continue
            sizes = ndi.sum(binary, labelled, index=range(1, n + 1))
            for comp_id, size in enumerate(sizes, start=1):
                if size < self.min_component_vox:
                    out[labelled == comp_id] = C.LABELS["background"]
        return out


def dice_score(pred: np.ndarray, gt: np.ndarray, label: int) -> float:
    """Dice overlap for a single label. Returns 1.0 if the class is absent in both."""
    p, g = pred == label, gt == label
    denom = p.sum() + g.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(p, g).sum() / denom)


# ---------------------------------------------------------------------------
# Deep model — 3-D U-Net (PyTorch / MONAI). Code-complete; trains where torch is
# available (see ml/evaluation.py and run.sh).
# ---------------------------------------------------------------------------
def build_unet():  # pragma: no cover - requires torch/monai
    """Build a 3-D U-Net: MONAI's if installed, else a compact PyTorch fallback."""
    import torch.nn as nn

    try:
        from monai.networks.nets import UNet

        return UNet(
            spatial_dims=3,
            in_channels=C.N_CHANNELS,
            out_channels=C.N_CLASSES,
            channels=C.UNET_FEATURES,
            strides=C.UNET_STRIDES,
            num_res_units=2,
        )
    except Exception:
        logger.info("MONAI unavailable — using built-in PyTorch 3-D U-Net")

    import torch

    class _Block(nn.Module):
        def __init__(self, cin: int, cout: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv3d(cin, cout, 3, padding=1), nn.InstanceNorm3d(cout), nn.LeakyReLU(inplace=True),
                nn.Conv3d(cout, cout, 3, padding=1), nn.InstanceNorm3d(cout), nn.LeakyReLU(inplace=True),
            )

        def forward(self, x):
            return self.net(x)

    class UNet3D(nn.Module):
        """Minimal 3-D U-Net (encoder/decoder with skip connections)."""

        def __init__(self, cin=C.N_CHANNELS, cout=C.N_CLASSES, feats=C.UNET_FEATURES) -> None:
            super().__init__()
            self.enc = nn.ModuleList()
            self.pool = nn.MaxPool3d(2)
            prev = cin
            for f in feats:
                self.enc.append(_Block(prev, f))
                prev = f
            self.dec = nn.ModuleList()
            self.up = nn.ModuleList()
            for f in reversed(feats[:-1]):
                self.up.append(nn.ConvTranspose3d(prev, f, 2, stride=2))
                self.dec.append(_Block(prev, f))
                prev = f
            self.head = nn.Conv3d(prev, cout, 1)

        def forward(self, x):
            skips = []
            for i, block in enumerate(self.enc):
                x = block(x)
                if i < len(self.enc) - 1:
                    skips.append(x)
                    x = self.pool(x)
            for up, block, skip in zip(self.up, self.dec, reversed(skips)):
                x = up(x)
                x = block(torch.cat([x, skip], dim=1))
            return self.head(x)

    return UNet3D()


__all__ = ["ClassicalSegmenter", "dice_score", "build_unet"]
