# Run3 (v3): extra public Roboflow Universe datasets

Researched 2026-12-08. **Roboflow Universe pages returned HTTP 403 to automated fetch**, so all facts below come from web-search result snippets only.
Version numbers, image counts and image domain could not be read; the notebook picks the least-augmented version (else the latest) at run time and logs version, API classes, licence field and per-source counts (`EXTRA_INFO` in the manifest).
Before running, open each URL and confirm the licence. Set `enabled=False` in the notebook's `EXTRA` list for any dataset that is not permissive.

| # | Dataset (workspace/project) | Classes relevant to us (from search snippet) | Licence (snippet) | Version / #images / domain | Verified on 2026-12-08 via Universe page |
|---|---|---|---|---|---|
| 1 | [plant-detection-he7em/rice-plant-object-detection](https://universe.roboflow.com/plant-detection-he7em/rice-plant-object-detection) | bacterial_leaf_blight, leaf_blast (+ brown spot, healthy, leaf scald, narrow brown spot, which are dropped) | CC BY 4.0 (snippet) | UNVERIFIED | VERIFIED: CC BY 4.0. 1,060 images, **0 dataset versions**, so nothing downloaded (this is the cause of the IndexError in metrics_v3.json). Not used. |
| 2 | [rayya/rice-leaf-disease-01lpc](https://universe.roboflow.com/rayya/rice-leaf-disease-01lpc) | Bacterial Blight, Blast (+ Brownspot, Tungro, which are dropped) | CC BY 4.0 (snippet) | UNVERIFIED | VERIFIED: CC BY 4.0. Used v1 (2025-05-17): 309 images (129 source images x3 augmentation). 39 images kept. |
| 3 | [rikofebrian/v3_rice_leaf_diseases](https://universe.roboflow.com/rikofebrian/v3_rice_leaf_diseases) | Bacterial Blight, Blast (+ Healthy, dropped) | CC BY 4.0 (snippet) | UNVERIFIED | VERIFIED: CC BY 4.0. Used v1 (2026-06-10): 4,000 images, no augmentation. v2 has 10,400 images. 752 images kept. |
| 4 | [yolo-rqava/rice-diseases-and-insect-damage](https://universe.roboflow.com/yolo-rqava/rice-diseases-and-insect-damage) | leaf folder (no rice bug) | CC BY 4.0 (snippet) | UNVERIFIED | VERIFIED: CC BY 4.0. Used v2 (2024-07-06): 659 images. Preprocessing is grayscale and a 640 stretch, no augmentation. 305 images kept. |
| 5 | [laktharu/rice-pests-ztbeq](https://universe.roboflow.com/laktharu/rice-pests-ztbeq) | rice-bug, leaf-folder (+ brown-planthopper, green-leafhopper, stem-borer, whorl-maggot, which are dropped) | **UNVERIFIED** | UNVERIFIED | VERIFIED: CC BY 4.0. 5,229 images, 1 version. Disabled in run3, so not used. |
| 6 | [tip-j9zco/rice-insects](https://universe.roboflow.com/tip-j9zco/rice-insects) | rice bug and leaf folder, adult + larva | **UNVERIFIED** | UNVERIFIED | VERIFIED: CC BY 4.0. 2,307 images, 6 versions. Disabled in run3, so not used. |

All six are listed as "Object Detection" projects, so bounding-box labels are expected (UNVERIFIED). The notebook keeps only 5-field YOLO bbox rows and skips polygon rows.

Candidates I looked at but did not choose:
- `braintumor-wbf71/rice_dataset-grgzj`: 7,352 images per the snippet, but licence unknown, and it may be a classification-style set.
- `nrn-space/rlddv2` and `aiworkspace-roxgm/rlddv2-o74oh`: CC BY 4.0, but pre-augmented to 5,421 images, and they contain blast only.
- `rice-pest-detection/philippine-rice-pests-q66fy`: has rice bug and leaf folder, but the licence is unknown.
- `elediko/rice-pest-main`: licence unknown.

Original dataset [label-knoos/rice-disease-and-pest](https://universe.roboflow.com/label-knoos/rice-disease-and-pest): **VERIFIED on 2026-12-08 via the Universe page: CC BY 4.0**, 313 images, 4 versions, classes blight / rice blast / rice bug / rice-leaf roller.

Attribution: CC BY 4.0 requires crediting each source (author and URL) in the report and slides. All three used sources returned `api_license: null`, so the Universe page is what confirms their licence.

## Merge plan (implemented in notebook section 4c)
- **Class mapping.** Names are normalised, then mapped as follows:
  - `*blast*` → `rice blast`
  - `*blight*` → `blight`. Sheath, panicle, neck, streak and brown-spot classes are excluded.
  - `rice bug` / `leptocorisa` → `rice bug`
  - `leaf folder` / `leaf roller` → `rice-leaf roller`
  - Every other class is dropped. Images that contain only dropped classes are dropped. In mixed images, the unrelated boxes are removed and the image is kept.
- **Open question (UNVERIFIED):** our `blight` class may or may not be bacterial leaf blight. It also isn't known whether our `rice-leaf roller` labels show the larva, the adult or the leaf damage. Adult and larva labels are both mapped for now.
- **Cap.** At most 450 extra images per target class (seeded shuffle, seed 42).
- **Dedupe.** 64-bit pHash, Hamming distance ≤ 6. An extra image is removed if it is near the original val/test set, near the original train set, or near another extra image. A final check counts test images that have a near-duplicate in TRAIN.
- **Splits.** Extra data goes to TRAIN only. VAL and TEST stay the original images (test = 51, hash-checked against run1).
- **Licence gate.** If the API returns a licence string that is not permissive, the dataset is skipped. If it returns none, the dataset is kept, so manual verification is still required.

Bundle: `agrivision_v3_bundle.zip`, manifest name `v3` (run label agrivision-yolo26s-2026-12-08-v4-run3), local import dir `models/v3`.
