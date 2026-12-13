# Run3 (v3) results — YOLO26s @800, extra public Roboflow data + hard negatives

All numbers from executed Colab cells (metrics_v3.json) and local eval (negatives_v1_vs_v3.json).

## Test set (same 51 images / 292 boxes as run1)
| Model | P | R | F1 | mAP50 | mAP50-95 | AP50-95 blight | blast | bug | roller |
|---|---|---|---|---|---|---|---|---|---|
| v1 (run1) yolo26n @640 | 0.844 | 0.689 | 0.759 | **0.772** | **0.526** | **0.267** | 0.236 | **0.826** | **0.773** |
| v3 yolo26s, eval @640 | 0.817 | **0.701** | 0.754 | 0.747 | 0.497 | 0.205 | **0.300** | 0.816 | 0.666 |
| v3 yolo26s, eval @800 | 0.774 | 0.702 | 0.736 | 0.737 | 0.497 | 0.215 | 0.322 | 0.815 | 0.635 |

## False positives on 160 held-out field-video frames without pests (conf 0.4)
| Model | FP boxes | FP / frame | classes |
|---|---|---|---|
| v1 | 25 | 0.156 | all "rice-leaf roller" |
| v3 | 4 | 0.025 | 2 blast, 2 blight |

## Decision
v3 cuts field-video false positives ~6x (and removes the leaf-roller hallucination) but is lower on test mAP (0.747 vs 0.772 mAP50). Per the pre-set rule (switch only if better on BOTH), `models/current` stays v1; v3 is kept in `models/v3` as the field-video candidate.

## Caveats
- v3 trained 118 epochs (early stop, best epoch 88), 1439 train images (217 original + 126 hard negatives + extra Roboflow subsets, train only; test unchanged, hash-checked).
- Extra-dataset licences: API returned null; all verified CC BY 4.0 on the Universe pages on 2026-12-08 (see DATASETS.md). plant-detection-he7em/rice-plant-object-detection has no versions and was not used. yolo-rqava v2 images are grayscale (305 of 1,096 extra images).
- Hard negatives were uploaded to Colab resized to 512x288 (10 MB upload limit); the local FP comparison used the 640x360 originals of the same held-out frames.
- v2 (yolo26s + mixup/copy_paste) was abandoned: runtime lost on network drop at epoch 109 (val mAP50-95 0.442 < v1 0.518), restart cancelled to run v3 (Colab allows one GPU session).

## Data attribution (CC BY 4.0)
- label-knoos, "rice-disease-and-pest" (original), https://universe.roboflow.com/label-knoos/rice-disease-and-pest
- rayya, "rice-leaf-disease-01lpc" v1, https://universe.roboflow.com/rayya/rice-leaf-disease-01lpc
- rikofebrian, "v3_rice_leaf_diseases" v1, https://universe.roboflow.com/rikofebrian/v3_rice_leaf_diseases
- yolo-rqava, "rice-diseases-and-insect-damage" v2, https://universe.roboflow.com/yolo-rqava/rice-diseases-and-insect-damage
Subsets were remapped to our 4 classes; images were filtered and de-duplicated (changes made).
