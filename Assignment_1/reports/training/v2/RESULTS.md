# Training run2 (v2) — status: NOT TRAINED YET

No v2 training has been run, so this report contains no v2 metrics. The notebook and the hard-negative set are prepared.
The Colab step was blocked: the only Chrome extension connected was a macOS browser ("Browser 1"), not the local Linux
browser (88a3ac7a-...), so neither the notebook nor the zip could be uploaded from this machine.

## Prepared artifacts
- `training/build_notebook_v2.py` -> `training/AgriVision_YOLO26_Training_v2.ipynb` (33 cells). It reuses v1 sections 0-4 (same seed-42 grouped split) and checks the test-list hash against run1 (`6936024f...`, 51 images). It adds hard negatives to TRAIN only, trains yolo26s (plus yolo26m if VRAM >= 20 GB) with no freeze, 150 epochs, patience 30, cos_lr and stronger augmentation. It evaluates test metrics, FP per held-out negative frame, and a confidence sweep (threshold chosen on VAL). It exports ONNX without nms/end2end (asserts [N, 8, 8400]) and writes a manifest, metrics_v2.json and a bundle zip.
- `training/hard_negatives_v2.zip`: 126 train background frames and 160 held-out negative frames, all 640x360 JPEG. Upload it to `/content/hard_negatives.zip` in Colab.

## Hard-negative time ranges (contact sheets reviewed; pest segments avoided)
| video | TRAIN (background) | HELD-OUT (FP metric) |
|---|---|---|
| AV1 av1_rice_bug.mp4 | 1:48-2:02, 2:28-2:38, 2:53-3:18, 4:08-4:18, 5:13-5:43, 5:48-6:03, 6:13-6:33 at 0.5 fps (7 panicle/hand close-ups removed) -> 56 | 6:43-6:53, 7:05-7:28, 7:45-8:02, 8:08-8:20 at 1 fps (3 hand-on-panicle frames removed) -> 59 |
| AV2 av2_leaf_roller.mp4 | 0:53-1:30 at 1 fps (presenter, products, wide spraying) -> 37 | 0:04-0:22, 1:31-1:58 at 1 fps (3 leaf close-ups ~0:07-0:09 removed) -> 42 |
| AV3 av3_rice_disease.mp4 | 0:20-1:14 at 0.7 fps (5 frames with a blast-lesion inset removed) -> 33 | 0:00-0:11, 1:27-2:15 at 1 fps -> 59 |

Excluded pest segments: AV1 0:00-0:20, 2:05-2:25 and 3:20-4:05 close-ups; AV2 0:06-0:52 and 2:00+; AV3 0:12-0:19 and 1:15-1:26.
The train and held-out sets do not share any time range, but they come from the same three videos, so the FP metric measures in-domain performance and does not show generalisation to new footage.
