# Which side is which? Code for the side label audit of IOP-Compass

Code for the short communication "Which side is which? An explainable machine learning audit of side labels in multi-view intraoral photographs" (Journal of Dentistry, submitted). The audit checks whether each lateral intraoral photograph shows the side its label says, by matching its teeth to the same patient's frontal photograph.

No images, scans, reports, model weights or derived data are included. The scripts expect the public datasets below, laid out as described under "Folder layout".

## Authors

- David Selvaraj, Case Western Reserve University School of Dental Medicine (dms256@case.edu, ORCID 0000-0003-4055-9493)
- Claude (Anthropic), AI coding assistant

## Data

- IOP-Compass version 2, five intraoral photographs per patient with FDI tooth masks (CC BY-NC-SA 4.0). https://ditto.ing.unimore.it/iop-compass/
- Bite2Text, the collection IOP-Compass was built from, with upper and lower 3D intraoral scans and clinicians' reports (CC BY-NC-SA 4.0). https://ditto.ing.unimore.it/bite2text

## Where each part of the paper comes from

| Folder | Paper section | What it does |
| --- | --- | --- |
| `01_first_pass_audit` | Methods, Machine learning audit (first pass) | Builds tooth crops from the IOP-Compass masks, embeds them with DINOv2 (crop plus mirror), adds within-photo CIELAB shade, scores each lateral photo against the frontal photo, negative control and cross-fitted calibration. `audit_v3.py` gives the patient-level first-pass strengths. |
| `02_true_labels_3d` | Methods, True side labels | Links IOP-Compass photos to Bite2Text cases (`link_photos.py`), segments the scans into numbered teeth (`seg_all2.py`, needs ToothGroupNetwork, see below), fits a camera from each side of the scan to each lateral photo (`pnp_match5.py`, `pnp_retry.py`), parses per-side molar and canine class from the reports (`reports.py`, `report_sides.py`), combines the evidence (`combine.py`, `recalib.py`, `presence_cue.py`) and writes the per-photo labels (`labels.py`). `learned_matcher.py` writes the patient split used for training, validation and test. |
| `03_fine_tuned_audit` | Methods, Machine learning audit; Results, Accuracy | Crop store (`crops.py`), fine-tuning of the last two DINOv2 blocks on the true labels (`finetune.py`), evaluation (`evaluate_ft.py`), tooth-group channel (`group_test.py`, `group_variants.py`), relabelling (`relabel.py`) and the review rules (`variants.py`). |
| `04_paper_results` | Results, Figure 1, Supplementary Table S1 | Numbers for the 885-patient study sample and the 136 held-out patients (`scan_sample.py`, `scan_sample_test_table.py`, `variants_scan.py`, `ft_stats.py`, `scan_only_test.py`), probability calibration (`calib_ft.py`), occlusion-sensitivity anatomy maps (`occl_ft.py`) and the figure (`fig_ft.py`, which reuses drawing helpers in `fig2.py` and `fig3.py`). |
| `05_view_classifier` | Discussion | ResNet-18 view classifier trained on released and on corrected labels, showing that per-photo evaluation cannot detect side errors. |
| `06_robustness` | Not in the paper | Second-round fine-tuning and variants run as checks. |

## Folder layout expected by the scripts

Scripts are run from a working folder that contains

- `iop_v2/out/full/` the IOP-Compass v2 photographs, and `iop_v2/shadow/IOP-Compass/Patient_<n>/` their mask JSON files (made by `01_first_pass_audit/build_v2_shadow.py`)
- `Bite2Text.zip` (path set in the scripts or the `B2T` environment variable)
- `study/<step>/` output folders, matching the folder names used inside each script

Paths inside the scripts are relative to this working folder and still carry the original step folder names (for example `study/v17_ft/`). They will be tidied into a single configuration before public release.

## ToothGroupNetwork

Scan segmentation uses ToothGroupNetwork (Lim et al., winner of the 3DTeethSeg'22 challenge), https://github.com/limhoyeon/ToothGroupNetwork, commit d7e16a4b. `02_true_labels_3d/toothgroupnetwork_cpu/` holds a small runner (`run_tgn.py`) and a patch that replaces the CUDA point operations with plain PyTorch so it runs on a CPU or Apple silicon. The ToothGroupNetwork repository has no licence, so its code and weights are not redistributed here, and publication of results that depend on it awaits its authors' permission.

## Environment

Python 3.10 or later with numpy, scipy, scikit-learn, opencv-python, pillow, torch, torchvision and timm (DINOv2 ViT-B/14, `vit_base_patch14_dinov2.lvd142m`). The view classifier uses the torchvision ResNet-18 ImageNet weights.

## Licence

To be decided before public release. The datasets are CC BY-NC-SA 4.0.
