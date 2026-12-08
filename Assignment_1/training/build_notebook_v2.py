"""Builds training/AgriVision_YOLO26_Training_v2.ipynb (run2: hard negatives + larger model + stronger aug).

Run: uv run python training/build_notebook_v2.py
Reuses the v1 data cells (sections 0-4: versions, Roboflow download, validation, identical seed-42 grouped split)
from build_notebook.py so the TEST split is the same as v1, then adds:
  * hard-negative background frames (uploaded as /content/hard_negatives.zip, train part only; held-out part for FP rate)
  * yolo26s (and yolo26m if VRAM >= 20 GB) full fine-tune, 150 epochs / patience 30, stronger aug, cos_lr
  * test metrics, FP per held-out negative frame, conf sweep (threshold chosen on VAL), comparison vs v1
  * ONNX export WITHOUT nms/end2end args -> one2many raw head, output [N, 4+nc, anchors] verified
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
v1_src = v1_src.split("\n", 2)[2]  # drop body of code()
exec(v1_src, {"md": md, "code": code})
CELLS.pop(0)  # v1 intro
CELLS[:] = [(t, s.replace("drive.mount('/content/drive')", "raise RuntimeError('v2 run: Drive disabled, outputs kept in /content and downloaded')")
             .replace("Path('/content/AgriVision_AI')", "Path('/content/AgriVision_AI_v2')")) for t, s in CELLS]

intro = """
# AgriVision AI — YOLO26 run2 (v2): hard negatives + larger model + stronger augmentation

* Same dataset / same seed-42 grouped split as run1 (`label-knoos/rice-disease-and-pest` v4, test = 51 images / 292 boxes); a test-file-list hash is checked against run1.
* **Hard negatives**: frames from the 3 authorised field videos (presenter, wide field, sky, product/text cards — no pest segments) added to TRAIN only as background images (empty label files). A separate, time-disjoint set of negative frames is held out to measure *false positives per negative frame*.
* Candidates: `yolo26s` (always), `yolo26m` (only if GPU VRAM >= 20 GB); no freeze; 150 epochs, patience 30, imgsz 640, cos_lr, seed 42, stronger aug.
* ONNX is exported **without** `nms=`/`end2end` args -> one2many raw head `[N, 4+nc, anchors]` (server does NMS).
* Secrets: `ROBOFLOW_API_KEY` from Colab Secrets, never printed. All numbers come from executed cells.
"""
CELLS.insert(0, ("markdown", intro.strip("\n")))

md("## 4b. Check split identity with run1 and add hard negatives")
code("""
RUN1_TEST_LIST_SHA = '6936024fca5287bc833ed7f9593d7bf67e3b7d114791dae34da79a9913a609d8'  # sha256 of sorted run1 test_subset file names + '\\n'
test_list = ''.join(n + '\\n' for n in sorted(p.name for p in (YOLO / 'images' / 'test').iterdir()))
SAME_TEST_SPLIT = hashlib.sha256(test_list.encode()).hexdigest() == RUN1_TEST_LIST_SHA
print('test images:', len(list((YOLO / 'images' / 'test').iterdir())), '| same test split as run1:', SAME_TEST_SPLIT)
""")
md("Upload `hard_negatives.zip` (built locally, see `reports/training/v2/RESULTS.md`) to `/content` with the Files sidebar, then run the next cell (it waits up to 10 min).")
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

md("## 5. Training candidates")
code("""
from ultralytics import YOLO as UY
DATA = str(YOLO / 'data.yaml')
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
CANDIDATES = ['yolo26s'] + (['yolo26m'] if VRAM_GB >= 20 else [])
BATCH = 32 if VRAM_GB >= 20 else 16
AUG = dict(mosaic=1.0, close_mosaic=15, mixup=0.1, copy_paste=0.3, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
           degrees=10.0, translate=0.1, scale=0.5, fliplr=0.5, flipud=0.2)
HP = dict(epochs=150, patience=30, imgsz=640, batch=BATCH, freeze=None, cos_lr=True, seed=SEED, deterministic=True,
          optimizer='auto', workers=4, device=0, plots=True, **AUG)
print('GPU', VERSIONS['gpu'], f'{VRAM_GB:.1f} GB', '| candidates', CANDIDATES, '| batch', BATCH)
RUN_DIR = OUT / 'runs'; TRAINED = {}
""")
code("""
for arch in CANDIDATES:
    t0 = time.time()
    r = UY(f'{arch}.pt').train(data=DATA, project=str(RUN_DIR), name=arch, exist_ok=True, **HP)
    TRAINED[arch] = {'dir': Path(r.save_dir), 'train_seconds': round(time.time() - t0, 1)}
    print(arch, 'done in', f"{TRAINED[arch]['train_seconds']/60:.1f} min")
""")

md("## 6. Evaluation helpers: test metrics, FP per negative frame, confidence sweep")
code("""
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)
def gts_of(split, p, W, H):
    out = []
    for l in filter(None, (YOLO / 'labels' / split / (p.stem + '.txt')).read_text().split('\\n')):
        c, cx, cy, w, h = map(float, l.split()); out.append((int(c), [(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H]))
    return out
def raw_preds(m, paths):
    res = []
    for r in m.predict([str(p) for p in paths], imgsz=640, conf=0.01, device=0, verbose=False, stream=True):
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
                          'fp_per_frame': sum(sum(s >= t for _, _, s in pr) for _, pr in preds) / len(preds),
                          'by_class': pd.Series([CLASS_NAMES[c] for _, pr in preds for c, _, s in pr if s >= t]).value_counts().to_dict()} for t in confs])
CONFS = [round(x, 2) for x in np.arange(0.05, 0.91, 0.05)]
test_paths = sorted((YOLO / 'images' / 'test').iterdir()); val_paths = sorted((YOLO / 'images' / 'val').iterdir())
""")
code("""
EVAL = {}
for arch, t in TRAINED.items():
    m = UY(t['dir'] / 'weights' / 'best.pt')
    tm = m.val(data=DATA, split='test', imgsz=640, batch=16, device=0, plots=True, project=str(RUN_DIR), name=f'{arch}_test', exist_ok=True)
    P, R = float(tm.box.mp), float(tm.box.mr)
    met = {'precision': P, 'recall': R, 'f1': 2*P*R/(P+R+1e-9), 'mAP50': float(tm.box.map50), 'mAP50_95': float(tm.box.map),
           'per_class_AP50_95': {CLASS_NAMES[c]: float(tm.box.maps[c]) for c in range(len(CLASS_NAMES))},
           'per_class_AP50': {CLASS_NAMES[int(c)]: float(v) for c, v in zip(tm.box.ap_class_index, tm.box.ap50)},
           'per_class_P': {CLASS_NAMES[int(c)]: float(v) for c, v in zip(tm.box.ap_class_index, tm.box.p)},
           'per_class_R': {CLASS_NAMES[int(c)]: float(v) for c, v in zip(tm.box.ap_class_index, tm.box.r)}}
    sv = sweep('val', raw_preds(m, val_paths), val_paths, CONFS)
    st = sweep('test', raw_preds(m, test_paths), test_paths, CONFS)
    nf = neg_fp(raw_preds(m, NEG_HELD), CONFS)
    thr = float(sv.loc[sv.F1_micro.idxmax(), 'conf'])   # operating threshold chosen on VAL (not test)
    EVAL[arch] = {'metrics_test': met, 'sweep_val': sv, 'sweep_test': st, 'neg_fp': nf, 'conf_thr_val_f1': thr}
    print(arch, json.dumps({k: round(v, 4) for k, v in met.items() if isinstance(v, float)}), '| thr(val F1) =', thr)
    print(' test@thr:', st[st.conf == thr].round(3).to_dict('records'), '\\n neg@thr:', nf[nf.conf == thr].to_dict('records'),
          '\\n neg@0.25:', nf[nf.conf == 0.25].to_dict('records'))
""")
code("""
RUN1 = {'precision': 0.8441, 'recall': 0.6888, 'f1': 0.7586, 'mAP50': 0.7721, 'mAP50_95': 0.5256}  # models/current manifest (run1)
rows = [{'model': 'run1 yolo26n freeze10', **RUN1}] + [{'model': f'run2 {a}', **{k: EVAL[a]['metrics_test'][k] for k in RUN1}} for a in EVAL]
COMPARE = pd.DataFrame(rows); print(COMPARE.round(4).to_string(index=False))
BEST_ARCH = max(EVAL, key=lambda a: EVAL[a]['metrics_test']['mAP50_95']); print('BEST_ARCH =', BEST_ARCH)
for a in EVAL: print(a, '\\n', EVAL[a]['sweep_test'].round(3).to_string(index=False), '\\n', EVAL[a]['neg_fp'][['conf','fp_boxes','frames_with_fp','fp_per_frame']].round(3).to_string(index=False))
""")

md("## 7. Export: best.pt, ONNX one2many (no nms/end2end args), verify output shape")
code("""
TRAIN_DIR = TRAINED[BEST_ARCH]['dir']; best = UY(TRAIN_DIR / 'weights' / 'best.pt')
onnx_path = Path(best.export(format='onnx', dynamic=True, imgsz=640, simplify=True, batch=5))   # NO nms=False -> one2many
sess = ort.InferenceSession(str(onnx_path), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
meta = {p.key: p.value for p in onnx.load(str(onnx_path)).metadata_props}
ONNX_IO = {'inputs': [(i.name, i.shape, i.type) for i in sess.get_inputs()], 'outputs': [(o.name, o.shape, o.type) for o in sess.get_outputs()], 'metadata': meta}
raw_shape = sess.run(None, {sess.get_inputs()[0].name: np.random.rand(5, 3, 640, 640).astype(np.float32)})[0].shape
print('raw output shape batch=5:', raw_shape, '| end2end meta:', meta.get('end2end'))
assert raw_shape[1] == 4 + len(CLASS_NAMES) and raw_shape[2] == 8400, raw_shape
""")
code("""
hist = pd.read_csv(TRAIN_DIR / 'results.csv'); hist.columns = [c.strip() for c in hist.columns]
TRAINING = {'epochs_requested': HP['epochs'], 'epochs_completed': int(len(hist)), 'early_stopped': bool(len(hist) < HP['epochs']),
            'best_epoch_by_fitness': int(hist.assign(f=0.1*hist['metrics/mAP50(B)'] + 0.9*hist['metrics/mAP50-95(B)'])['f'].idxmax() + 1),
            'freeze': 0, 'imgsz': 640, 'batch': BATCH, 'patience': HP['patience'], 'seed': SEED, 'cos_lr': True, 'augmentation': AUG,
            'train_seconds': TRAINED[BEST_ARCH]['train_seconds'], 'hard_negatives': NEG_INFO,
            'candidates': {a: {'train_seconds': TRAINED[a]['train_seconds'], 'test_mAP50_95': EVAL[a]['metrics_test']['mAP50_95']} for a in EVAL}}
tot = sum(p.numel() for p in best.model.parameters())
E = EVAL[BEST_ARCH]; thr = E['conf_thr_val_f1']
MET = {**E['metrics_test'], 'definition': 'P/R mean over classes at conf maximising mean F1 (Ultralytics), IoU=0.5',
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
MANIFEST = {'model_id': f'agrivision-{BEST_ARCH}', 'model_version': f'{dt.datetime.utcnow():%Y-%m-%d}-v{CHOSEN_VERSION}-run2',
    'architecture': BEST_ARCH, 'base_weights': f'{BEST_ARCH}.pt (Ultralytics official, COCO pretrained)',
    'class_names': CLASS_NAMES, 'input_size': 640, 'stride': int(best.model.stride.max()),
    'preprocessing': {'letterbox': True, 'pad_value': 114, 'color': 'RGB', 'normalize': '/255', 'layout': 'NCHW', 'dtype': 'float32'},
    'output_format': {'onnx_io': ONNX_IO, 'raw_output_shape_batch5': list(raw_shape),
                      'note': 'one2many raw head (exported without nms/end2end): [N, 4+nc, anchors] = cx,cy,w,h + class scores in letterboxed pixels; class-aware NMS on the server'},
    'files': files, 'training': TRAINING, 'params': {'total': tot, 'frozen': 0, 'trainable': tot}, 'metrics_test': MET,
    'versions': VERSIONS, 'dataset': {**PROJECT_INFO, 'version': CHOSEN_VERSION, 'split_policy': SPLIT_POLICY,
                                      'split_counts': DATA_MANIFEST.groupby('split').size().to_dict(), 'hard_negatives': NEG_INFO}}
json.dump(MANIFEST, open(BUNDLE / 'manifest.json', 'w'), indent=1, default=str)
REP = BUNDLE / 'reports'; REP.mkdir()
json.dump({'compare': COMPARE.to_dict('records'), 'best_arch': BEST_ARCH,
           'eval': {a: {'metrics_test': EVAL[a]['metrics_test'], 'conf_thr_val_f1': EVAL[a]['conf_thr_val_f1'],
                        'sweep_val': EVAL[a]['sweep_val'].to_dict('records'), 'sweep_test': EVAL[a]['sweep_test'].to_dict('records'),
                        'neg_fp': EVAL[a]['neg_fp'].to_dict('records')} for a in EVAL}}, open(REP / 'metrics_v2.json', 'w'), indent=1, default=str)
for a, t in TRAINED.items():
    for d in [t['dir'], RUN_DIR / f'{a}_test']:
        for f in list(d.glob('*.png')) + list(d.glob('*.csv')): shutil.copy2(f, REP / f'{d.name}__{f.name}')
shutil.make_archive(str(OUT / 'agrivision_model_bundle_v2'), 'zip', BUNDLE)
print(json.dumps(MET, indent=1, default=str)[:3000])
""")
code("""
from google.colab import files as colab_files
colab_files.download(str(OUT / 'agrivision_model_bundle_v2.zip'))
""")

nb = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
    "cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
               **({"execution_count": None, "outputs": []} if t == "code" else {})} for t, s in CELLS],
}
out = HERE / "AgriVision_YOLO26_Training_v2.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(CELLS), "cells")
