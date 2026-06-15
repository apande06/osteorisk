# OsteoRisk — MRI Segmentation Labeling Protocol (3D Slicer / ITK-SNAP)

This protocol mirrors the gold-standard, radiologist-supervised labeling workflow
used to build the OsteoRisk dataset. The synthetic cohort ships with programmatic
masks; for **real** musculoskeletal MRI, segment by hand following the steps below
and export NIfTI masks that drop straight into `datasets/<name>/labels/`.

## Sequences
- **T1** — anatomy; marrow is bright (fat), cortical bone and fracture lines are
  dark.
- **STIR / T2 fat-saturated** — fluid-sensitive; bone-marrow edema is hyperintense.
  This is the sequence that reveals a stress injury.

## Label map (must match `constants.LABELS`)
| Value | Structure | How to identify |
|------:|-----------|-----------------|
| 0 | background / soft tissue | everything outside bone |
| 1 | cortical bone | dark rim on **both** T1 and STIR |
| 2 | marrow | bright on T1, intermediate on STIR |
| 3 | edema lesion | **hyperintense on STIR**; periosteal (grade 1) or marrow (grade ≥ 2) |

## Steps (3D Slicer)
1. Load the T1 and STIR volumes; verify they are co-registered (same geometry).
2. Open **Segment Editor**; create one segment per label above.
3. **Threshold + Paint** the cortical rim (1) and marrow (2) on T1.
4. On STIR, **Paint/Grow-from-seeds** the hyperintense edema (3). Edema overrides
   marrow/cortex where they overlap.
5. Use **Islands → Remove small islands** to clean speckle (mirrors the pipeline's
   `min_component_vox`).
6. **Export** the segmentation to a NIfTI label volume (`.nii.gz`), integer-valued.

## Fredericson grade (record alongside the mask)
- **0** normal · **1** periosteal edema only · **2** marrow edema on STIR only ·
  **3** marrow edema on T1 **and** STIR · **4** intracortical signal / fracture line.
- The pipeline re-derives this grade from the mask + intensities
  (`imaging/biomarkers.py`); your recorded grade is the ground-truth for QA.

## Quality checks (automated by `data/dataset.py`)
- Image/label geometry (shape + affine) match.
- Label values ∈ {0,1,2,3}.
- Edema voxels present **iff** grade ≥ 1.
