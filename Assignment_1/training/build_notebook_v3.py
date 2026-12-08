"""Builds training/AgriVision_YOLO26_Training_v3.ipynb (run3: original data + extra public Roboflow Universe data in TRAIN).

Run: uv run python training/build_notebook_v3.py
Reuses v1 sections 0-4 (same seed-42 grouped split, test = original 51 images, hash-checked vs run1), then:
  * downloads extra public Roboflow Universe datasets (see reports/training/v3/DATASETS.md), remaps their classes
    into our 4 classes, caps images per class, removes perceptual near-duplicates of val/test (no leakage), adds to TRAIN only
  * hard negatives from /content/hard_negatives.zip (same as v2)
  * gentler recipe: yolo26s, freeze=10, no mixup/copy_paste, imgsz 800, 120 epochs, patience 30, cos_lr, seed 42
  * test metrics at 800 and 640, FP per held-out negative frame, conf sweep on VAL, comparison vs run1 / run2
  * ONNX one2many export at 640 (no nms/end2end), asserts [N, 8, 8400]; manifest agrivision-yolo26s-2026-12-08-v4-run3
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
CELLS: list[tuple[str, str]] = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


# ---- sections 0-4 from v1 (identical data pipeline / split) ----
v1_src = (HERE / "build_notebook.py").read_text().split('md("## 5.')[0]
v1_src = v1_src.split("CELLS: list[tuple[str, str]] = []", 1)[1].split("def code(s):", 1)[1]
v1_src = v1_src.split("\n", 2)[2]
exec(v1_src, {"md": md, "code": code})
CELLS.pop(0)
CELLS[:] = [(t, s.replace("drive.mount('/content/drive')", "raise RuntimeError('v3 run: Drive disabled, outputs kept in /content and downloaded')")
             .replace("Path('/content/AgriVision_AI')", "Path('/content/AgriVision_AI_v3')")) for t, s in CELLS]

intro = """
# AgriVision AI — YOLO26 run3 (v3): original data + extra public Roboflow Universe datasets

* Original dataset / split unchanged (`label-knoos/rice-disease-and-pest` v4); **TEST = the same 51 images** (hash-checked vs run1) so results are comparable.
* Extra public Roboflow Universe datasets (list + licence status in `reports/training/v3/DATASETS.md`) are remapped to our 4 classes, capped per class, de-duplicated with perceptual hashes against VAL/TEST (near-duplicates removed) and added to **TRAIN only**. A dataset that fails to download is skipped and logged.
* Hard negatives `/content/hard_negatives.zip` as in v2.
* Gentler recipe: `yolo26s`, freeze=10, no mixup / copy_paste, moderate aug, close_mosaic=15, imgsz 800, 120 epochs, patience 30, cos_lr, seed 42.
* Metrics reported at imgsz 800 (training size) **and 640** (server size). ONNX exported at 640 without `nms`/`end2end` -> one2many `[N, 8, 8400]`.
* Secrets: `ROBOFLOW_API_KEY` from Colab Secrets, never printed. All numbers come from executed cells.
"""
CELLS.insert(0, ("markdown", intro.strip("\n")))

md("## 4b. Check split identity with run1")
code("""
RUN1_TEST_LIST_SHA = '6936024fca5287bc833ed7f9593d7bf67e3b7d114791dae34da79a9913a609d8'
test_list = ''.join(n + '\\n' for n in sorted(p.name for p in (YOLO / 'images' / 'test').iterdir()))
SAME_TEST_SPLIT = hashlib.sha256(test_list.encode()).hexdigest() == RUN1_TEST_LIST_SHA
N_TEST = len(list((YOLO / 'images' / 'test').iterdir()))
print('test images:', N_TEST, '| same test split as run1:', SAME_TEST_SPLIT)
assert N_TEST == 51, 'test split must stay the original 51 images'
""")

md("""## 4c. Extra public datasets -> remap -> cap -> dedupe -> TRAIN only
Licences / counts in `reports/training/v3/DATASETS.md` were **not all verifiable** from the build machine (Roboflow pages returned 403). Set `enabled=False` for any dataset whose licence you have not confirmed on its Universe page. The cell logs the licence field the API returns (if any).""")
code("""
import re, imagehash
from PIL import Image
EXTRA = [  # (workspace, project, enabled)  -- version: least-augmented, else latest (same rule as v1)
    dict(ws='plant-detection-he7em', proj='rice-plant-object-detection', enabled=True),
    dict(ws='rayya',                 proj='rice-leaf-disease-01lpc',     enabled=True),
    dict(ws='rikofebrian',           proj='v3_rice_leaf_diseases',       enabled=True),
    dict(ws='yolo-rqava',            proj='rice-diseases-and-insect-damage', enabled=True),
    dict(ws='laktharu',              proj='rice-pests-ztbeq',            enabled=False),   # licence UNVERIFIED
    dict(ws='tip-j9zco',             proj='rice-insects',                enabled=False),   # licence UNVERIFIED
]
CAP_PER_CLASS = 450          # max extra images contributing each target class
PHASH_MAX_DIST = 6           # hamming distance on 64-bit pHash considered near-duplicate
PERMISSIVE = ('cc by', 'cc0', 'public domain', 'mit', 'apache', 'odbl')

def map_class(name):
    n = re.sub(r'[^a-z]+', ' ', str(name).lower()).strip()
    if any(k in n for k in ('sheath', 'panicle', 'neck', 'brown spot', 'streak')): return None
    if 'blast' in n: return 'rice blast'
    if 'blight' in n: return 'blight'
    if 'rice bug' in n or 'ricebug' in n or 'leptocorisa' in n: return 'rice bug'
    if re.search(r'leaf ?(folder|roller)|leaffolder|leafroller', n): return 'rice-leaf roller'
    return None

def n_aug_v(v):
    a = getattr(v, 'augmentation', None) or {}
    return len(a) if isinstance(a, dict) else (0 if not a else 1)

EXTRA_LOG = []
EXTRA_ROOT = WORK / 'extra'; shutil.rmtree(EXTRA_ROOT, ignore_errors=True); EXTRA_ROOT.mkdir()
for d in EXTRA:
    rec = {'workspace': d['ws'], 'project': d['proj'], 'url': f"https://universe.roboflow.com/{d['ws']}/{d['proj']}"}
    if not d['enabled']: rec['status'] = 'disabled'; EXTRA_LOG.append(rec); continue
    try:
        p = rf.workspace(d['ws']).project(d['proj'])
        vs = p.versions()
        v = sorted(vs, key=lambda v: (n_aug_v(v), -int(v.version)))[0]
        rec.update(version=int(v.version), type=getattr(p, 'type', None), api_classes=getattr(p, 'classes', None),
                   api_license=getattr(p, 'license', None), augmentation=getattr(v, 'augmentation', None))
        loc = EXTRA_ROOT / f"{d['ws']}__{d['proj']}"
        v.download('yolov8', location=str(loc), overwrite=True)
        rec['dir'] = str(loc); rec['status'] = 'ok'
        lic = str(rec['api_license'] or '').lower()
        if lic and not any(k in lic for k in PERMISSIVE): rec['status'] = 'skipped_non_permissive_license'
    except Exception as e:
        rec['status'] = f'failed: {type(e).__name__}: {str(e)[:200]}'
    print({k: v_ for k, v_ in rec.items() if k not in ('augmentation', 'api_classes')}, '| classes:', rec.get('api_classes'))
    EXTRA_LOG.append(rec)
""")
code("""
import yaml
TGT = {n: i for i, n in enumerate(CLASS_NAMES)}
assert set(TGT) == {'blight', 'rice blast', 'rice bug', 'rice-leaf roller'}, CLASS_NAMES
def phash(p):
    with Image.open(p) as im: return imagehash.phash(im.convert('RGB'))
PROTECT = {}  # pHash of original val + test (must not leak into train)
for sp in ['val', 'test']:
    for q in (YOLO / 'images' / sp).iterdir(): PROTECT[q] = phash(q)
PROTECT_H = list(PROTECT.values())
TRAIN_H = [phash(q) for q in (YOLO / 'images' / 'train').iterdir()]

cands = []   # (src_name, img_path, [(tgt, cx, cy, w, h)], classes_present)
for rec in EXTRA_LOG:
    if rec.get('status') != 'ok': continue
    loc = Path(rec['dir']); names = yaml.safe_load((loc / 'data.yaml').read_text())['names']
    names = names if isinstance(names, list) else [names[k] for k in sorted(names)]
    rec['class_mapping'] = {n: map_class(n) for n in names}
    n_only_unrelated = 0
    for lab in loc.rglob('labels/*.txt'):
        imgs = [q for q in lab.parent.parent.joinpath('images').glob(lab.stem + '.*')]
        if not imgs: continue
        boxes = []
        for l in filter(None, lab.read_text().split('\\n')):
            f = l.split()
            if len(f) != 5: continue   # polygon/segmentation rows skipped (bbox only)
            t = map_class(names[int(f[0])])
            if t is not None: boxes.append((TGT[t], *map(float, f[1:])))
        if not boxes: n_only_unrelated += 1; continue   # images with only unrelated classes dropped
        cands.append((loc.name, imgs[0], boxes, {b[0] for b in boxes}))
    rec['images_only_unrelated_dropped'] = n_only_unrelated
print('candidate extra images:', len(cands))

rng = random.Random(SEED); rng.shuffle(cands)
count = {i: 0 for i in TGT.values()}; kept, seen_h = [], []
DEDUPE = {'near_dup_of_val_test': 0, 'near_dup_of_train': 0, 'near_dup_within_extra': 0, 'over_cap': 0, 'unreadable': 0}
for src, img, boxes, cl in cands:
    if all(count[c] >= CAP_PER_CLASS for c in cl): DEDUPE['over_cap'] += 1; continue
    try: h = phash(img)
    except Exception: DEDUPE['unreadable'] += 1; continue
    if any(h - x <= PHASH_MAX_DIST for x in PROTECT_H): DEDUPE['near_dup_of_val_test'] += 1; continue
    if any(h - x <= PHASH_MAX_DIST for x in TRAIN_H): DEDUPE['near_dup_of_train'] += 1; continue
    if any(h - x <= PHASH_MAX_DIST for x in seen_h): DEDUPE['near_dup_within_extra'] += 1; continue
    seen_h.append(h); kept.append((src, img, boxes))
    for c in cl: count[c] += 1
for k, (src, img, boxes) in enumerate(kept):
    stem = f'ext_{k:05d}'
    shutil.copy2(img, YOLO / 'images' / 'train' / (stem + img.suffix.lower()))
    (YOLO / 'labels' / 'train' / (stem + '.txt')).write_text('\\n'.join(f'{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}' for c, cx, cy, w, h in boxes))
EXTRA_INFO = {'datasets': [{k: v for k, v in r.items() if k != 'dir'} for r in EXTRA_LOG], 'cap_per_class': CAP_PER_CLASS,
              'phash_max_dist': PHASH_MAX_DIST, 'dedupe': DEDUPE, 'kept_images': len(kept),
              'kept_images_per_class': {CLASS_NAMES[c]: n for c, n in count.items()},
              'kept_per_source': pd.Series([s for s, _, _ in kept]).value_counts().to_dict() if kept else {},
              'boxes_per_class': pd.Series([CLASS_NAMES[b[0]] for _, _, bs in kept for b in bs]).value_counts().to_dict() if kept else {}}
print(json.dumps(EXTRA_INFO, indent=1, default=str)[:4000])
# leakage re-check: no train image may be a near-duplicate of a test image
train_h_all = [phash(q) for q in (YOLO / 'images' / 'train').iterdir()]
leak = sum(any(h - x <= PHASH_MAX_DIST for x in train_h_all) for q, h in PROTECT.items() if q.parent.name == 'test')
print('test images with a near-duplicate in TRAIN:', leak)
EXTRA_INFO['test_images_with_near_dup_in_train'] = int(leak)
""")

md("Upload `hard_negatives.zip` (same file as v2) to `/content`, then run the next cell (waits up to 10 min).")
code("""
import zipfile
ZIP = Path('/content/hard_negatives.zip')
for _ in range(120):
    if ZIP.exists() and zipfile.is_zipfile(ZIP): break
    time.sleep(5)
assert ZIP.exists(), 'upload /content/hard_negatives.zip first'
NEG = WORK / 'neg'; shutil.rmtree(NEG, ignore_errors=True); zipfile.ZipFile(ZIP).extractall(NEG)
NEG_TRAIN = sorted((NEG / 'hard_negatives' / 'train').glob('*.jpg')); NEG_HELD = sorted((NEG / 'hard_negatives' / 'heldout').glob('*.jpg'))
for p in NEG_TRAIN:
    shutil.copy2(p, YOLO / 'images' / 'train' / ('neg_' + p.name))
    (YOLO / 'labels' / 'train' / ('neg_' + p.stem + '.txt')).write_text('')
NEG_INFO = {'train_background_images': len(NEG_TRAIN), 'heldout_negative_frames': len(NEG_HELD),
            'zip_sha256': hashlib.sha256(ZIP.read_bytes()).hexdigest()}
print(NEG_INFO, '| train images now:', len(list((YOLO / 'images' / 'train').iterdir())))
for c in (YOLO / 'labels').rglob('*.cache'): c.unlink()
""")

md("## 5. Train yolo26s (gentle recipe, imgsz 800)")
code("""
from ultralytics import YOLO as UY
DATA = str(YOLO / 'data.yaml'); ARCH = 'yolo26s'; IMGSZ = 800
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
AUG = dict(mosaic=1.0, close_mosaic=15, mixup=0.0, copy_paste=0.0, hsv_h=0.015, hsv_s=0.5, hsv_v=0.3,
           degrees=0.0, translate=0.1, scale=0.4, fliplr=0.5, flipud=0.0)
HP = dict(epochs=120, patience=30, imgsz=IMGSZ, freeze=10, cos_lr=True, seed=SEED, deterministic=True,
          optimizer='auto', workers=4, device=0, plots=True, **AUG)
BATCH_TRY = [16, 12, 8] if VRAM_GB < 20 else [32, 24, 16]   # T4 16 GB: 16 at 800 may OOM -> fall back
print('GPU', VERSIONS['gpu'], f'{VRAM_GB:.1f} GB')
RUN_DIR = OUT / 'runs'
""")
code("""
t0 = time.time(); r = None
# Ultralytics writes weights/last.pt + best.pt + results.csv every epoch (save_period=1 also keeps epochN.pt).
# If the runtime disconnects but /content survives, run the RESUME cell below instead of this one.
HP['save_period'] = 1
for BATCH in BATCH_TRY:
    try:
        r = UY(f'{ARCH}.pt').train(data=DATA, project=str(RUN_DIR), name=ARCH, exist_ok=True, batch=BATCH, **HP); break
    except torch.cuda.OutOfMemoryError:
        print('OOM at batch', BATCH); torch.cuda.empty_cache()
assert r is not None, 'all batch sizes OOM'
TRAIN_DIR = Path(r.save_dir); TRAIN_SECONDS = round(time.time() - t0, 1)
print('trained with batch', BATCH, f'in {TRAIN_SECONDS/60:.1f} min')
""")

md("### 5b. RESUME after a disconnect (skip on a normal run). Re-run cells 0-4c + hard negatives first (same data, idempotent), then this cell.")
code("""
LAST = OUT / 'runs' / 'yolo26s' / 'weights' / 'last.pt'
if LAST.exists() and 'TRAIN_DIR' not in globals():
    t0 = time.time(); r = UY(str(LAST)).train(resume=True)
    TRAIN_DIR = Path(r.save_dir); TRAIN_SECONDS = round(time.time() - t0, 1)
    BATCH = int(__import__('yaml').safe_load(open(TRAIN_DIR / 'args.yaml'))['batch']); print('resumed ->', TRAIN_DIR)
else: print('nothing to resume (no last.pt) or training already finished in this session')
""")

md("## 6. Evaluation: test (original 51) at 800 and 640, FP per negative frame, conf sweep on VAL")
code("""
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)
def gts_of(split, p, W, H):
    out = []
    for l in filter(None, (YOLO / 'labels' / split / (p.stem + '.txt')).read_text().split('\\n')):
        c, cx, cy, w, h = map(float, l.split()); out.append((int(c), [(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H]))
    return out
def raw_preds(m, paths, imgsz):
    res = []
    for r in m.predict([str(p) for p in paths], imgsz=imgsz, conf=0.01, device=0, verbose=False, stream=True):
        res.append((r.orig_shape, [(int(c), b.tolist(), float(s)) for b, c, s in zip(r.boxes.xyxy.cpu(), r.boxes.cls.cpu(), r.boxes.conf.cpu())]))
    return res
def sweep(split, preds, paths, confs):
    rows = []
    for t in confs:
        TP = FP = FN = 0
        for p, (shape, pr) in zip(paths, preds):
            H, W = shape; g = gts_of(split, p, W, H); used = set()
            for c, b, s in sorted([x for x in pr if x[2] >= t], key=lambda x: -x[2]):
                m_ = [i for i, (gc, gb) in enumerate(g) if i not in used and gc == c and iou(b, gb) >= .5]
                if m_: used.add(m_[0]); TP += 1
                else: FP += 1
            FN += len(g) - len(used)
        P = TP / (TP + FP + 1e-9); R = TP / (TP + FN + 1e-9)
        rows.append({'conf': t, 'TP': TP, 'FP': FP, 'FN': FN, 'P_micro': P, 'R_micro': R, 'F1_micro': 2*P*R/(P+R+1e-9)})
    return pd.DataFrame(rows)
def neg_fp(preds, confs):
    return pd.DataFrame([{'conf': t, 'fp_boxes': sum(sum(s >= t for _, _, s in pr) for _, pr in preds),
                          'frames_with_fp': sum(any(s >= t for _, _, s in pr) for _, pr in preds),
                          'fp_per_frame': sum(sum(s >= t for _, _, s in pr) for _, pr in preds) / max(1, len(preds)),
                          'by_class': pd.Series([CLASS_NAMES[c] for _, pr in preds for c, _, s in pr if s >= t], dtype=str).value_counts().to_dict()} for t in confs])
def test_metrics(m, imgsz):
    tm = m.val(data=DATA, split='test', imgsz=imgsz, batch=16, device=0, plots=True, project=str(RUN_DIR), name=f'{ARCH}_test_{imgsz}', exist_ok=True)
    P, R = float(tm.box.mp), float(tm.box.mr)
    return {'imgsz': imgsz, 'precision': P, 'recall': R, 'f1': 2*P*R/(P+R+1e-9), 'mAP50': float(tm.box.map50), 'mAP50_95': float(tm.box.map),
            'per_class_AP50_95': {CLASS_NAMES[c]: float(tm.box.maps[c]) for c in range(len(CLASS_NAMES))},
            'per_class_AP50': {CLASS_NAMES[int(c)]: float(v) for c, v in zip(tm.box.ap_class_index, tm.box.ap50)},
            'per_class_P': {CLASS_NAMES[int(c)]: float(v) for c, v in zip(tm.box.ap_class_index, tm.box.p)},
            'per_class_R': {CLASS_NAMES[int(c)]: float(v) for c, v in zip(tm.box.ap_class_index, tm.box.r)}}
CONFS = [round(x, 2) for x in np.arange(0.05, 0.91, 0.05)]
test_paths = sorted((YOLO / 'images' / 'test').iterdir()); val_paths = sorted((YOLO / 'images' / 'val').iterdir())
""")
code("""
best = UY(TRAIN_DIR / 'weights' / 'best.pt'); EVAL = {}
for sz in [IMGSZ, 640]:
    met = test_metrics(best, sz)
    sv = sweep('val', raw_preds(best, val_paths, sz), val_paths, CONFS)
    st = sweep('test', raw_preds(best, test_paths, sz), test_paths, CONFS)
    nf = neg_fp(raw_preds(best, NEG_HELD, sz), CONFS)
    thr = float(sv.loc[sv.F1_micro.idxmax(), 'conf'])   # threshold chosen on VAL
    EVAL[sz] = {'metrics_test': met, 'sweep_val': sv, 'sweep_test': st, 'neg_fp': nf, 'conf_thr_val_f1': thr}
    print(f'imgsz {sz}:', json.dumps({k: round(v, 4) for k, v in met.items() if isinstance(v, float)}),
          '| per-class AP50-95', {k: round(v, 3) for k, v in met['per_class_AP50_95'].items()}, '| thr(val F1) =', thr)
    print(' test@thr:', st[st.conf == thr].round(3).to_dict('records'), '\\n neg@thr:', nf[nf.conf == thr].to_dict('records'))
""")
code("""
KEYS = ['precision', 'recall', 'f1', 'mAP50', 'mAP50_95']
RUN1 = {'precision': 0.8441, 'recall': 0.6888, 'f1': 0.7586, 'mAP50': 0.7721, 'mAP50_95': 0.5256,
        'AP50_95_blight': 0.267, 'AP50_95_rice blast': 0.236, 'AP50_95_rice bug': 0.826, 'AP50_95_rice-leaf roller': 0.773}
row = lambda name, m: {'model': name, **{k: m[k] for k in KEYS}, **{f'AP50_95_{c}': m['per_class_AP50_95'][c] for c in CLASS_NAMES}}
rows = [{'model': 'run1 yolo26n freeze10 @640', **RUN1}]
RUN2_JSON = next((p for p in [Path('/content/metrics_v2.json'), OUT.parent / 'AgriVision_AI_v2' / 'model_bundle' / 'reports' / 'metrics_v2.json'] if p.exists()), None)
if RUN2_JSON:   # upload run2's reports/metrics_v2.json to /content to include it
    r2 = json.load(open(RUN2_JSON)); a2 = r2['best_arch']; rows.append(row(f'run2 {a2} @640', r2['eval'][a2]['metrics_test']))
else: print('run2 metrics_v2.json not found -> run2 not compared')
rows += [row(f'run3 {ARCH} @{sz}', EVAL[sz]['metrics_test']) for sz in EVAL]
COMPARE = pd.DataFrame(rows); print(COMPARE.round(4).to_string(index=False))
for sz in EVAL: print(sz, '\\n', EVAL[sz]['sweep_test'].round(3).to_string(index=False), '\\n', EVAL[sz]['neg_fp'][['conf','fp_boxes','frames_with_fp','fp_per_frame']].round(3).to_string(index=False))
""")

md("## 7. Export: best.pt, ONNX one2many at 640 (no nms/end2end args), verify [N, 8, 8400]")
code("""
onnx_path = Path(best.export(format='onnx', dynamic=True, imgsz=640, simplify=True, batch=5))   # NO nms/end2end -> one2many
sess = ort.InferenceSession(str(onnx_path), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
meta = {p.key: p.value for p in onnx.load(str(onnx_path)).metadata_props}
ONNX_IO = {'inputs': [(i.name, i.shape, i.type) for i in sess.get_inputs()], 'outputs': [(o.name, o.shape, o.type) for o in sess.get_outputs()], 'metadata': meta}
raw_shape = sess.run(None, {sess.get_inputs()[0].name: np.random.rand(5, 3, 640, 640).astype(np.float32)})[0].shape
print('raw output shape batch=5:', raw_shape, '| end2end meta:', meta.get('end2end'))
assert raw_shape[1] == 4 + len(CLASS_NAMES) == 8 and raw_shape[2] == 8400, raw_shape
""")
code("""
hist = pd.read_csv(TRAIN_DIR / 'results.csv'); hist.columns = [c.strip() for c in hist.columns]
TRAINING = {'epochs_requested': HP['epochs'], 'epochs_completed': int(len(hist)), 'early_stopped': bool(len(hist) < HP['epochs']),
            'best_epoch_by_fitness': int(hist.assign(f=0.1*hist['metrics/mAP50(B)'] + 0.9*hist['metrics/mAP50-95(B)'])['f'].idxmax() + 1),
            'freeze': 10, 'imgsz_train': IMGSZ, 'batch': BATCH, 'patience': HP['patience'], 'seed': SEED, 'cos_lr': True, 'augmentation': AUG,
            'train_seconds': TRAIN_SECONDS, 'hard_negatives': NEG_INFO, 'extra_data': EXTRA_INFO}
tot = sum(p.numel() for p in best.model.parameters())
E = EVAL[640]; thr = E['conf_thr_val_f1']
MET = {**E['metrics_test'], 'metrics_at_train_imgsz': EVAL[IMGSZ]['metrics_test'],
       'definition': 'P/R mean over classes at conf maximising mean F1 (Ultralytics), IoU=0.5; primary numbers at imgsz 640 (server size)',
       'test_images': len(test_paths), 'test_boxes': int(DATA_MANIFEST[DATA_MANIFEST.split == 'test'].boxes.sum()), 'same_test_split_as_run1': SAME_TEST_SPLIT,
       'operating_conf_threshold_from_val': thr, 'test_at_operating_threshold': E['sweep_test'][E['sweep_test'].conf == thr].to_dict('records')[0],
       'heldout_negatives_at_operating_threshold': E['neg_fp'][E['neg_fp'].conf == thr].to_dict('records')[0],
       'heldout_negatives_at_0.25': E['neg_fp'][E['neg_fp'].conf == 0.25].to_dict('records')[0]}
BUNDLE = OUT / 'model_bundle'; shutil.rmtree(BUNDLE, ignore_errors=True); BUNDLE.mkdir()
for f in ['best.pt', 'last.pt']: shutil.copy2(TRAIN_DIR / 'weights' / f, BUNDLE / f)
shutil.copy2(onnx_path, BUNDLE / 'best.onnx'); shutil.copy2(YOLO / 'data.yaml', BUNDLE / 'data.yaml')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
files = {k: {'path': n, 'sha256': sha(BUNDLE / n), 'bytes': (BUNDLE / n).stat().st_size}
         for k, n in [('best_pt', 'best.pt'), ('last_pt', 'last.pt'), ('best_onnx', 'best.onnx'), ('data_yaml', 'data.yaml')]}
MANIFEST = {'model_id': 'agrivision-yolo26s', 'model_version': 'v3', 'name': 'v3', 'run_label': 'agrivision-yolo26s-2026-12-08-v4-run3', 'local_import_dir': 'models/v3',
    'architecture': ARCH, 'base_weights': f'{ARCH}.pt (Ultralytics official, COCO pretrained)',
    'class_names': CLASS_NAMES, 'input_size': 640, 'stride': int(best.model.stride.max()),
    'preprocessing': {'letterbox': True, 'pad_value': 114, 'color': 'RGB', 'normalize': '/255', 'layout': 'NCHW', 'dtype': 'float32'},
    'output_format': {'onnx_io': ONNX_IO, 'raw_output_shape_batch5': list(raw_shape),
                      'note': 'one2many raw head (exported without nms/end2end): [N, 4+nc, anchors] = cx,cy,w,h + class scores in letterboxed pixels; class-aware NMS on the server'},
    'files': files, 'training': TRAINING, 'params': {'total': tot}, 'metrics_test': MET, 'versions': VERSIONS,
    'dataset': {**PROJECT_INFO, 'version': CHOSEN_VERSION, 'split_policy': SPLIT_POLICY,
                'split_counts_original': DATA_MANIFEST.groupby('split').size().to_dict(),
                'train_images_total': len(list((YOLO / 'images' / 'train').iterdir())), 'extra_data': EXTRA_INFO, 'hard_negatives': NEG_INFO}}
json.dump(MANIFEST, open(BUNDLE / 'manifest.json', 'w'), indent=1, default=str)
REP = BUNDLE / 'reports'; REP.mkdir()
json.dump({'compare': COMPARE.to_dict('records'), 'extra_data': EXTRA_INFO,
           'eval': {sz: {'metrics_test': EVAL[sz]['metrics_test'], 'conf_thr_val_f1': EVAL[sz]['conf_thr_val_f1'],
                         'sweep_val': EVAL[sz]['sweep_val'].to_dict('records'), 'sweep_test': EVAL[sz]['sweep_test'].to_dict('records'),
                         'neg_fp': EVAL[sz]['neg_fp'].to_dict('records')} for sz in EVAL}}, open(REP / 'metrics_v3.json', 'w'), indent=1, default=str)
for d in [TRAIN_DIR] + [RUN_DIR / f'{ARCH}_test_{sz}' for sz in EVAL]:
    for f in list(d.glob('*.png')) + list(d.glob('*.csv')): shutil.copy2(f, REP / f'{d.name}__{f.name}')
shutil.make_archive(str(OUT / 'agrivision_v3_bundle'), 'zip', BUNDLE)
print(json.dumps(MET, indent=1, default=str)[:3000])
""")
code("""
from google.colab import files as colab_files
colab_files.download(str(OUT / 'agrivision_v3_bundle.zip'))
""")

nb = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
    "cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
               **({"execution_count": None, "outputs": []} if t == "code" else {})} for t, s in CELLS],
}
out = HERE / "AgriVision_YOLO26_Training_v3.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(CELLS), "cells")
