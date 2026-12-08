"""Builds training/AgriVision_YOLO26_Training.ipynb from the cell sources below.

Run: uv run python training/build_notebook.py
The notebook is then uploaded/opened in Google Colab (T4 GPU) and executed there.
"""
import json
from pathlib import Path

CELLS: list[tuple[str, str]] = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


md("""
# AgriVision AI — YOLO26 fine-tuning on Rice Disease and Pest (Assignment 1, items A1.3 / A1.4)

* Dataset: Roboflow Universe `label-knoos/rice-disease-and-pest` — https://universe.roboflow.com/label-knoos/rice-disease-and-pest (license to be verified from API/version metadata; expected CC BY 4.0). No peer-reviewed paper for this dataset has been verified.
* Base weights: official Ultralytics `yolo26n.pt` (COCO pretrained). Transfer learning with the first 10 modules frozen (`freeze=10`).
* Outputs are persisted to `MyDrive/AgriVision_AI/` (after Drive authorization) and exported as a model bundle (`best.pt`, `last.pt`, `best.onnx`, `manifest.json`, `data.yaml`) for the local inference system.
* Secrets: `ROBOFLOW_API_KEY` is read from **Colab Secrets** (`google.colab.userdata`) and never printed.
* All numbers below are produced by the executed cells — nothing is typed in by hand.
""")

md("## 0. Runtime and versions")
code("""
!nvidia-smi
import sys, platform
print(sys.version); print(platform.platform())
""")
code("""
%pip install -q -U ultralytics roboflow pycocotools onnx onnxruntime-gpu onnxslim opencv-python-headless pandas matplotlib imagehash
""")
code("""
import torch, ultralytics, onnx, onnxruntime as ort, cv2, numpy as np, pandas as pd, matplotlib
VERSIONS = {
    "python": sys.version.split()[0], "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
    "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "ultralytics": ultralytics.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
    "ort_providers": ort.get_available_providers(), "opencv": cv2.__version__, "numpy": np.__version__,
}
VERSIONS
""")

md("## 1. Persistent storage (Google Drive) and paths")
code("""
import os, json, hashlib, shutil, time, random, datetime as dt
from pathlib import Path
USE_DRIVE = True
try:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT = Path('/content/drive/MyDrive/AgriVision_AI')
except Exception as e:  # Drive not authorized -> local only (must download before runtime ends!)
    print('Drive not mounted:', e); USE_DRIVE = False
    OUT = Path('/content/AgriVision_AI')
OUT.mkdir(parents=True, exist_ok=True)
WORK = Path('/content/work'); WORK.mkdir(exist_ok=True)
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print('OUT =', OUT, '| drive =', USE_DRIVE)
""")

md("## 2. Dataset download (official Roboflow API, COCO JSON export)")
code("""
from google.colab import userdata
from roboflow import Roboflow
rf = Roboflow(api_key=userdata.get('ROBOFLOW_API_KEY'))   # key never printed
project = rf.workspace('label-knoos').project('rice-disease-and-pest')
versions = project.versions()
VERSION_INFO = []
for v in versions:
    VERSION_INFO.append({"version": v.version, "name": getattr(v, 'name', None), "images": getattr(v, 'images', None),
                         "splits": getattr(v, 'splits', None), "augmentation": getattr(v, 'augmentation', None),
                         "preprocessing": getattr(v, 'preprocessing', None)})
PROJECT_INFO = {"workspace": "label-knoos", "project": "rice-disease-and-pest",
                "url": "https://universe.roboflow.com/label-knoos/rice-disease-and-pest",
                "type": getattr(project, 'type', None), "classes": getattr(project, 'classes', None),
                "license": getattr(project, 'license', None) if hasattr(project, 'license') else None,
                "accessed_at": dt.datetime.utcnow().isoformat() + 'Z'}
print(json.dumps(PROJECT_INFO, indent=1, default=str))
for vi in VERSION_INFO: print(json.dumps(vi, default=str)[:600])
""")
md("Select the **least pre-augmented** viable version (augmentation multiplies training images and can leak variants of one photo across splits). The cell below picks the version whose `augmentation` is empty, otherwise the latest; override `CHOSEN_VERSION` manually if needed and document why.")
code("""
def n_aug(vi):
    a = vi.get('augmentation') or {}
    return len(a) if isinstance(a, dict) else (0 if not a else 1)
CHOSEN_VERSION = sorted(VERSION_INFO, key=lambda vi: (n_aug(vi), -int(vi['version'])))[0]['version']
print('CHOSEN_VERSION =', CHOSEN_VERSION)
ds = project.version(CHOSEN_VERSION).download('coco', location=str(WORK / f'rice_v{CHOSEN_VERSION}_coco'), overwrite=True)
DS_DIR = Path(ds.location); print(DS_DIR); print(sorted(p.name for p in DS_DIR.iterdir()))
""")

md("## 3. Data validation: class mapping, bbox validity, corrupt/missing images, duplicates, distribution")
code("""
from PIL import Image
import imagehash
splits = [s for s in ['train', 'valid', 'test'] if (DS_DIR / s / '_annotations.coco.json').exists()]
coco = {s: json.load(open(DS_DIR / s / '_annotations.coco.json')) for s in splits}
cats = coco[splits[0]]['categories']
print('categories:', cats)
# Roboflow COCO exports often contain a super-category id 0 (e.g. the project name) that has no boxes.
used_cat_ids = sorted({a['category_id'] for s in splits for a in coco[s]['annotations']})
CAT_ID_TO_NAME = {c['id']: c['name'] for c in cats}
CLASS_NAMES = [CAT_ID_TO_NAME[i] for i in used_cat_ids]       # exact source spelling, index == YOLO class id
CAT_TO_YOLO = {cid: i for i, cid in enumerate(used_cat_ids)}
print('CLASS_NAMES =', CLASS_NAMES)

rows, problems, hashes = [], [], {}
for s in splits:
    imgs = {im['id']: im for im in coco[s]['images']}
    anns_by_img = {}
    for a in coco[s]['annotations']: anns_by_img.setdefault(a['image_id'], []).append(a)
    for iid, im in imgs.items():
        p = DS_DIR / s / im['file_name']
        if not p.exists(): problems.append((s, im['file_name'], 'missing')); continue
        try:
            with Image.open(p) as pil: pil.verify()
            with Image.open(p) as pil: w, h = pil.size; ph = str(imagehash.phash(pil.convert('RGB')))
        except Exception as e: problems.append((s, im['file_name'], f'corrupt {e}')); continue
        if (w, h) != (im['width'], im['height']): problems.append((s, im['file_name'], f'size mismatch {(w,h)} vs json'))
        hashes.setdefault(ph, []).append((s, im['file_name']))
        for a in anns_by_img.get(iid, []):
            x, y, bw, bh = a['bbox']
            ok = bw > 1 and bh > 1 and x >= -1 and y >= -1 and x + bw <= w + 1 and y + bh <= h + 1
            if not ok: problems.append((s, im['file_name'], f'bad bbox {a["bbox"]}'))
            rows.append({'split': s, 'file': im['file_name'], 'class': CAT_ID_TO_NAME[a['category_id']], 'w': w, 'h': h, 'bw': bw, 'bh': bh})
        if not anns_by_img.get(iid): rows.append({'split': s, 'file': im['file_name'], 'class': None, 'w': w, 'h': h, 'bw': 0, 'bh': 0})
ann = pd.DataFrame(rows)
dups = {k: v for k, v in hashes.items() if len(v) > 1}
cross_split_dups = {k: v for k, v in dups.items() if len({s for s, _ in v}) > 1}
SUMMARY = {
    'images_per_split': {s: len(coco[s]['images']) for s in splits},
    'boxes_per_split': {s: len(coco[s]['annotations']) for s in splits},
    'images_without_boxes': int(ann[ann['class'].isna()]['file'].nunique()),
    'problems': len(problems), 'phash_duplicate_groups': len(dups), 'cross_split_duplicate_groups': len(cross_split_dups),
}
print(json.dumps(SUMMARY, indent=1)); print(problems[:20])
pd.crosstab(ann['class'].fillna('<no box>'), ann['split'])
""")
code("""
fig, ax = plt_ax = __import__('matplotlib.pyplot', fromlist=['x']).subplots(1, 2, figsize=(12, 4))
import matplotlib.pyplot as plt
pd.crosstab(ann['class'], ann['split']).plot.bar(ax=ax[0], title='Boxes per class and split'); ax[0].tick_params(axis='x', rotation=20)
ann[ann['bw'] > 0].assign(rel_area=lambda d: d.bw * d.bh / (d.w * d.h))['rel_area'].plot.hist(bins=40, ax=ax[1], title='Relative box area')
plt.tight_layout(); plt.savefig(OUT / 'class_distribution.png', dpi=120); plt.show()
""")
code("""
def draw_coco(split, im, anns, ax):
    img = cv2.cvtColor(cv2.imread(str(DS_DIR / split / im['file_name'])), cv2.COLOR_BGR2RGB)
    ax.imshow(img); ax.axis('off'); ax.set_title(f"{split}/{im['file_name'][:18]}", fontsize=7)
    for a in anns:
        x, y, w, h = a['bbox']
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, color='lime', lw=1.5))
        ax.text(x, y, CAT_ID_TO_NAME[a['category_id']], color='yellow', fontsize=7, backgroundcolor='black')
rng = random.Random(SEED); s0 = splits[0]
anns_by = {}
for a in coco[s0]['annotations']: anns_by.setdefault(a['image_id'], []).append(a)
sample = rng.sample([im for im in coco[s0]['images'] if im['id'] in anns_by], k=min(12, len(anns_by)))
fig, axs = plt.subplots(3, 4, figsize=(16, 11))
for im, ax in zip(sample, axs.ravel()): draw_coco(s0, im, anns_by[im['id']], ax)
plt.tight_layout(); plt.savefig(OUT / 'annotated_samples.png', dpi=110); plt.show()
""")

md("""## 4. Split policy and COCO → YOLO conversion (own implementation)
If the export has a valid train/valid/test split it is preserved. Otherwise a ~70/15/15 split (seed 42) is created **grouped by perceptual-hash near-duplicate groups and Roboflow original-image stem** so augmented variants of one photo stay in the same split. Residual leakage risk is reported.""")
code("""
import re
def stem_group(fname):  # Roboflow names look like <orig>_jpg.rf.<hash>.jpg
    return re.split(r'\\.rf\\.', fname)[0]
have_split = all(s in splits for s in ['train', 'valid', 'test']) and all(len(coco[s]['images']) > 0 for s in ['train', 'valid', 'test'])
stem_cross = {}
for s in splits:
    for im in coco[s]['images']: stem_cross.setdefault(stem_group(im['file_name']), set()).add(s)
SPLIT_POLICY = {'preserved_source_split': have_split,
                'source_stems_in_multiple_splits': sum(1 for v in stem_cross.values() if len(v) > 1),
                'phash_cross_split_groups': len(cross_split_dups)}
records = []  # (split, image dict, anns, source split dir)
if have_split:
    for s in splits:
        by = {}
        for a in coco[s]['annotations']: by.setdefault(a['image_id'], []).append(a)
        for im in coco[s]['images']: records.append(({'valid': 'val'}.get(s, s), im, by.get(im['id'], []), s))
else:
    allr = []
    for s in splits:
        by = {}
        for a in coco[s]['annotations']: by.setdefault(a['image_id'], []).append(a)
        for im in coco[s]['images']: allr.append((im, by.get(im['id'], []), s))
    groups = {}
    for r in allr: groups.setdefault(stem_group(r[0]['file_name']), []).append(r)
    keys = sorted(groups); random.Random(SEED).shuffle(keys)
    n = len(keys); cut1, cut2 = int(.70 * n), int(.85 * n)
    for i, k in enumerate(keys):
        sp = 'train' if i < cut1 else ('val' if i < cut2 else 'test')
        for im, an, s in groups[k]: records.append((sp, im, an, s))
print(SPLIT_POLICY)

YOLO = WORK / 'rice_yolo'
if YOLO.exists(): shutil.rmtree(YOLO)
for sp in ['train', 'val', 'test']:
    (YOLO / 'images' / sp).mkdir(parents=True); (YOLO / 'labels' / sp).mkdir(parents=True)
manifest_rows = []
for sp, im, an, s in records:
    src = DS_DIR / s / im['file_name']; dst = YOLO / 'images' / sp / im['file_name']
    shutil.copy2(src, dst)   # original pixels untouched
    W, H = im['width'], im['height']; lines = []
    for a in an:
        x, y, w, h = a['bbox']
        x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x2 - x1 <= 1 or y2 - y1 <= 1: continue
        lines.append(f"{CAT_TO_YOLO[a['category_id']]} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
    (YOLO / 'labels' / sp / (Path(im['file_name']).stem + '.txt')).write_text('\\n'.join(lines))
    manifest_rows.append({'split': sp, 'file': im['file_name'], 'source_split': s, 'boxes': len(lines),
                          'sha256': hashlib.sha256(src.read_bytes()).hexdigest()})
DATA_MANIFEST = pd.DataFrame(manifest_rows)
DATA_MANIFEST.to_csv(OUT / 'data_manifest.csv', index=False)
data_yaml = YOLO / 'data.yaml'
data_yaml.write_text(f"path: {YOLO}\\ntrain: images/train\\nval: images/val\\ntest: images/test\\nnames:\\n" + ''.join(f"  {i}: '{n}'\\n" for i, n in enumerate(CLASS_NAMES)))
shutil.copy2(data_yaml, OUT / 'data.yaml')
print(data_yaml.read_text()); DATA_MANIFEST.groupby('split').agg(images=('file', 'count'), boxes=('boxes', 'sum'))
""")
code("""
# Round-trip check of the conversion: YOLO labels -> pixel boxes must match COCO boxes
errs = 0
for sp, im, an, s in records[:200]:
    lab = (YOLO / 'labels' / sp / (Path(im['file_name']).stem + '.txt')).read_text().split('\\n')
    lab = [l for l in lab if l]
    W, H = im['width'], im['height']
    for l, a in zip(lab, [a for a in an if a['bbox'][2] > 1 and a['bbox'][3] > 1]):
        c, cx, cy, w, h = map(float, l.split())
        x1 = (cx - w/2) * W
        errs += abs(x1 - max(0, a['bbox'][0])) > 1.0
print('conversion round-trip errors (first 200 images):', errs)
cls_cov = DATA_MANIFEST.merge(ann[['file','class']], on='file').groupby(['split','class']).size().unstack(fill_value=0)
cls_cov
""")

md("## 5. Model: official YOLO26n, frozen vs trainable parameters")
code("""
from ultralytics import YOLO as _UY
_Both = type('_Both', (), {'__call__': lambda s, *a, **k: _UY(*a, **k), '__truediv__': lambda s, o: YDIR / o})
YDIR = YOLO          # dataset directory (Path) created above
YOLO = _Both()       # FIX: keeps `YOLO / 'images'` (dataset path) and `YOLO('x.pt')` (model) both working
base = YOLO('yolo26n.pt')
FREEZE = 10
tot = sum(p.numel() for p in base.model.parameters())
frozen = sum(p.numel() for n, p in base.model.named_parameters() if any(n.startswith(f'model.{i}.') for i in range(FREEZE)))
PARAMS = {'total': tot, 'frozen_first_10_modules': frozen, 'trainable': tot - frozen}
print(PARAMS)
""")

md("## 6. Smoke test (2 epochs)")
code("""
smoke = YOLO('yolo26n.pt').train(data=str(data_yaml), epochs=2, imgsz=640, batch=16, freeze=FREEZE, seed=SEED,
                                  device=0, project=str(WORK / 'runs'), name='smoke', exist_ok=True, plots=False, workers=2)
print('smoke OK')
""")

md("## 7. Full fine-tuning (fresh run): epochs=50, imgsz=640, batch=16, freeze=10, patience=10, seed=42")
code("""
RUN_DIR = OUT / 'runs'
model = YOLO('yolo26n.pt')
t0 = time.time()
results = model.train(data=str(data_yaml), epochs=50, imgsz=640, batch=16, freeze=FREEZE, patience=10, seed=SEED,
                      deterministic=True, device=0, project=str(RUN_DIR), name='yolo26n_freeze10', exist_ok=True,
                      plots=True, save_period=5, workers=2)
TRAIN_SECONDS = time.time() - t0
TRAIN_DIR = Path(results.save_dir); print(TRAIN_DIR, f'{TRAIN_SECONDS/60:.1f} min')
""")
md("If the runtime disconnects: re-run cells 0–4, then resume with `YOLO(RUN_DIR/'yolo26n_freeze10/weights/last.pt').train(resume=True)`.")
code("""
hist = pd.read_csv(TRAIN_DIR / 'results.csv'); hist.columns = [c.strip() for c in hist.columns]
TRAINING = {'epochs_requested': 50, 'epochs_completed': int(len(hist)), 'early_stopped': bool(len(hist) < 50),
            'best_epoch_by_fitness': int(hist.assign(f=0.1*hist['metrics/mAP50(B)'] + 0.9*hist['metrics/mAP50-95(B)'])['f'].idxmax() + 1),
            'freeze': FREEZE, 'imgsz': 640, 'batch': 16, 'patience': 10, 'seed': SEED, 'train_seconds': round(TRAIN_SECONDS, 1)}
print(TRAINING); hist.tail()
""")

md("## 8. Evaluation on the untouched test split")
code("""
best = YOLO(TRAIN_DIR / 'weights' / 'best.pt')
tm = best.val(data=str(data_yaml), split='test', imgsz=640, batch=16, device=0, plots=True,
              project=str(RUN_DIR), name='test_eval', exist_ok=True)
P, R = float(tm.box.mp), float(tm.box.mr)
METRICS_TEST = {'precision': P, 'recall': R, 'f1': 2*P*R/(P+R+1e-9), 'mAP50': float(tm.box.map50), 'mAP50_95': float(tm.box.map),
                'per_class_AP50_95': {CLASS_NAMES[c]: float(tm.box.maps[c]) for c in range(len(CLASS_NAMES))},
                'per_class_AP50': {CLASS_NAMES[int(c)]: float(v) for c, v in zip(tm.box.ap_class_index, tm.box.ap50)},
                'definition': 'P/R are mean over classes at the confidence that maximises mean F1 (Ultralytics), IoU=0.5; F1 = 2PR/(P+R) of those means',
                'test_images': int((DATA_MANIFEST.split == 'test').sum()), 'test_boxes': int(DATA_MANIFEST[DATA_MANIFEST.split == 'test'].boxes.sum())}
json.dump(METRICS_TEST, open(OUT / 'metrics_test.json', 'w'), indent=1); METRICS_TEST
""")
code("""
from IPython.display import Image as IPImage, display
for f in ['results.png', 'confusion_matrix.png', 'BoxPR_curve.png', 'BoxF1_curve.png']:
    for d in [TRAIN_DIR, RUN_DIR / 'test_eval']:
        if (d / f).exists(): print(d.name, f); display(IPImage(str(d / f), width=900)); break
""")
code("""
# Ground truth (green) vs prediction (red) on test images
test_imgs = sorted((YOLO / 'images' / 'test').iterdir())[:12]
fig, axs = plt.subplots(3, 4, figsize=(18, 12))
preds = best.predict([str(p) for p in test_imgs], imgsz=640, conf=0.25, device=0, verbose=False)
for p, r, ax in zip(test_imgs, preds, axs.ravel()):
    img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB); H, W = img.shape[:2]; ax.imshow(img); ax.axis('off')
    for l in filter(None, (YOLO / 'labels' / 'test' / (p.stem + '.txt')).read_text().split('\\n')):
        c, cx, cy, w, h = map(float, l.split())
        ax.add_patch(plt.Rectangle(((cx-w/2)*W, (cy-h/2)*H), w*W, h*H, fill=False, color='lime', lw=2))
    for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        ax.add_patch(plt.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, color='red', lw=1.5, ls='--'))
        ax.text(b[0], b[3], f'{CLASS_NAMES[int(c)]} {s:.2f}', color='white', fontsize=7, backgroundcolor='red')
    ax.set_title(p.name[:22], fontsize=7)
plt.suptitle('Test split: green = ground truth, red dashed = prediction (conf>=0.25)'); plt.tight_layout()
plt.savefig(OUT / 'test_predictions.png', dpi=100); plt.show()
""")
code("""
# False positives / false negatives per image at conf 0.25, IoU 0.5 (simple greedy matching)
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)
err_rows = []
all_test = sorted((YOLO / 'images' / 'test').iterdir())
for p, r in zip(all_test, best.predict([str(x) for x in all_test], imgsz=640, conf=0.25, device=0, verbose=False, stream=True)):
    H, W = r.orig_shape; gts = []
    for l in filter(None, (YOLO / 'labels' / 'test' / (p.stem + '.txt')).read_text().split('\\n')):
        c, cx, cy, w, h = map(float, l.split()); gts.append((int(c), [(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H]))
    pr = [(int(c), b.tolist(), float(s)) for b, c, s in zip(r.boxes.xyxy.cpu(), r.boxes.cls.cpu(), r.boxes.conf.cpu())]
    used = set(); tp = 0
    for c, b, s in sorted(pr, key=lambda t: -t[2]):
        m = [i for i, (gc, gb) in enumerate(gts) if i not in used and gc == c and iou(b, gb) >= .5]
        if m: used.add(m[0]); tp += 1
    err_rows.append({'file': p.name, 'gt': len(gts), 'pred': len(pr), 'tp': tp, 'fp': len(pr) - tp, 'fn': len(gts) - tp})
ERR = pd.DataFrame(err_rows); ERR.to_csv(OUT / 'test_errors_per_image.csv', index=False)
print(ERR[['gt','pred','tp','fp','fn']].sum().to_dict()); ERR.sort_values(['fn','fp'], ascending=False).head(10)
""")

md("## 9. Size, latency and throughput (Colab T4 — model timing only, not end-to-end)")
code("""
def bench(m, bs, n=30, half=False):
    imgs = [cv2.imread(str(p)) for p in all_test[:bs]] * (bs // max(1, len(all_test[:bs])) + 1)
    imgs = imgs[:bs]
    for _ in range(5): m.predict(imgs, imgsz=640, device=0, half=half, verbose=False)
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); m.predict(imgs, imgsz=640, device=0, half=half, verbose=False); torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts); return {'batch': bs, 'half': half, 'p50_ms': float(np.percentile(ts, 50)), 'p95_ms': float(np.percentile(ts, 95)), 'imgs_per_s': float(bs * 1000 / ts.mean())}
BENCH = pd.DataFrame([bench(best, b, half=h) for b in (1, 5) for h in (False, True)])
BENCH['device'] = VERSIONS['gpu']; BENCH.to_csv(OUT / 'colab_benchmark.csv', index=False)
SIZES = {f: (TRAIN_DIR / 'weights' / f).stat().st_size for f in ['best.pt', 'last.pt']}
print(SIZES); BENCH
""")

md("## 10. Export ONNX (dynamic batch), inspect output layout, verify parity")
code("""
onnx_path = Path(best.export(format='onnx', dynamic=True, imgsz=640, simplify=True, batch=5, nms=False))
sess = ort.InferenceSession(str(onnx_path), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
ONNX_IO = {'inputs': [(i.name, i.shape, i.type) for i in sess.get_inputs()], 'outputs': [(o.name, o.shape, o.type) for o in sess.get_outputs()],
           'metadata': onnx.load(str(onnx_path)).metadata_props and {p.key: p.value for p in onnx.load(str(onnx_path)).metadata_props}}
print(json.dumps(ONNX_IO, indent=1, default=str))
""")
code("""
# Parity: Ultralytics runs the ONNX file with its own pre/post-processing; compare to best.pt on test images
onnx_model = YOLO(str(onnx_path), task='detect')
par = []
for p in all_test[:30]:
    a = best.predict(str(p), imgsz=640, conf=0.25, verbose=False)[0].boxes
    b = onnx_model.predict(str(p), imgsz=640, conf=0.25, verbose=False)[0].boxes
    ok = len(a) == len(b)
    md_ = float(np.abs(np.sort(a.xyxy.cpu().numpy(), 0) - np.sort(b.xyxy.cpu().numpy(), 0)).max()) if ok and len(a) else 0.0
    par.append({'file': p.name, 'n_pt': len(a), 'n_onnx': len(b), 'same_count': ok, 'max_box_diff_px': md_})
PARITY = pd.DataFrame(par); print('same box count:', PARITY.same_count.mean(), '| max box diff px:', PARITY.max_box_diff_px.max())
# raw batch shape check with batch 5
x = np.random.rand(5, 3, 640, 640).astype(np.float32)
print('raw output shapes batch=5:', [o.shape for o in sess.run(None, {sess.get_inputs()[0].name: x})])
""")

md("## 11. Model bundle + manifest → Drive, and zip for local download")
code("""
BUNDLE = OUT / 'model_bundle'; BUNDLE.mkdir(exist_ok=True)
for f in ['best.pt', 'last.pt']: shutil.copy2(TRAIN_DIR / 'weights' / f, BUNDLE / f)
shutil.copy2(onnx_path, BUNDLE / 'best.onnx'); shutil.copy2(data_yaml, BUNDLE / 'data.yaml')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
files = {k: {'path': n, 'sha256': sha(BUNDLE / n), 'bytes': (BUNDLE / n).stat().st_size}
         for k, n in [('best_pt', 'best.pt'), ('last_pt', 'last.pt'), ('best_onnx', 'best.onnx'), ('data_yaml', 'data.yaml')]}
MANIFEST = {
    'model_id': 'agrivision-yolo26n', 'model_version': dt.datetime.utcnow().strftime('%Y-%m-%d') + f'-v{CHOSEN_VERSION}-run1',
    'architecture': 'yolo26n', 'base_weights': 'yolo26n.pt (Ultralytics official, COCO pretrained)',
    'class_names': CLASS_NAMES, 'input_size': 640, 'stride': int(best.model.stride.max()),
    'preprocessing': {'letterbox': True, 'pad_value': 114, 'color': 'RGB', 'normalize': '/255', 'layout': 'NCHW', 'dtype': 'float32'},
    'output_format': {'onnx_io': ONNX_IO, 'note': 'inspect outputs above; YOLO26 exports end-to-end (NMS-free) by default -> verify layout [N, max_det, 6] = x1,y1,x2,y2,score,class in letterboxed input pixels'},
    'files': files, 'training': TRAINING, 'params': PARAMS, 'metrics_test': METRICS_TEST,
    'colab_benchmark': BENCH.to_dict('records'), 'onnx_parity': {'same_count_rate': float(PARITY.same_count.mean()), 'max_box_diff_px': float(PARITY.max_box_diff_px.max())},
    'versions': VERSIONS,
    'dataset': {**PROJECT_INFO, 'version': CHOSEN_VERSION, 'versions_available': VERSION_INFO, 'summary': SUMMARY, 'split_policy': SPLIT_POLICY,
                'split_counts': DATA_MANIFEST.groupby('split').size().to_dict()},
}
json.dump(MANIFEST, open(BUNDLE / 'manifest.json', 'w'), indent=1, default=str)
# small test subset for local parity/benchmark checks
TEST_SUB = BUNDLE / 'test_subset'; (TEST_SUB / 'images').mkdir(parents=True, exist_ok=True); (TEST_SUB / 'labels').mkdir(exist_ok=True)
for p in all_test:
    shutil.copy2(p, TEST_SUB / 'images' / p.name); shutil.copy2(YOLO / 'labels' / 'test' / (p.stem + '.txt'), TEST_SUB / 'labels')
shutil.make_archive(str(OUT / 'agrivision_model_bundle'), 'zip', BUNDLE)
print(json.dumps(files, indent=1)); print('zip:', OUT / 'agrivision_model_bundle.zip', (OUT / 'agrivision_model_bundle.zip').stat().st_size)
""")
code("""
# Download the bundle to the local machine (browser download). Drive copy remains in MyDrive/AgriVision_AI/.
from google.colab import files as colab_files
colab_files.download(str(OUT / 'agrivision_model_bundle.zip'))
""")
md("Finally: *File → Save a copy in Drive* / *Download .ipynb* so the executed notebook with outputs is kept in `MyDrive/AgriVision_AI/` and `Assignment_1/training/`.")

nb = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
    "cells": [
        {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
         **({"execution_count": None, "outputs": []} if t == "code" else {})}
        for t, s in CELLS
    ],
}
out = Path(__file__).with_name("AgriVision_YOLO26_Training.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(CELLS), "cells")
