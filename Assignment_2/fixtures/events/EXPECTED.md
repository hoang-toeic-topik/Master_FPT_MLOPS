# EXPECTED ground truth for SYNTHETIC replay fixtures

All events are SYNTHETIC (`source_mode: replay`, model_id `synthetic-replay-fixture`). Not real detections.
Anchor time 2026-12-07T10:00:00.000000Z is shifted to 'now' at load time, so windows are relative to now.
Pests = `rice bug`, `rice-leaf roller`; diseases = `blight`, `rice blast`. Low confidence < 0.40.
Incident = consecutive frames of same (stream,class) with gap <= 10 s. Boxes != unique pests.

## Window: last 30 minutes (-30m)

| camera | frames_inferred | class | boxes | frames | incidents |
|---|---|---|---|---|---|
| CAM01 | 45 | rice bug | 20 | 15 | 3 |
| CAM02 | 52 | rice-leaf roller | 54 | 22 | 2 |
| CAM03 | 47 | rice blast | 14 | 14 | 2 |
| CAM03 | 47 | blight | 3 | 3 | 1 |
| CAM04 | 32 | rice-leaf roller | 2 | 2 | 1 |
| CAM05 | 0 | (none) | 0 | 0 | 0 |

## Window: last 2 hours (-2h, default window)

| camera | frames_inferred | class | boxes | frames | incidents |
|---|---|---|---|---|---|
| CAM01 | 143 | rice bug | 28 | 23 | 4 |
| CAM02 | 152 | rice-leaf roller | 64 | 32 | 3 |
| CAM03 | 142 | rice blast | 19 | 19 | 3 |
| CAM03 | 142 | blight | 3 | 3 | 1 |
| CAM04 | 125 | rice bug | 3 | 3 | 1 |
| CAM04 | 125 | rice-leaf roller | 2 | 2 | 1 |
| CAM05 | 0 | (none) | 0 | 0 | 0 |

## Key expected answers

1. UC1 most rice-pest boxes in last 30 min: **CAM02** (54 rice-leaf roller boxes, 22 frames, 2 incidents); CAM01 20 rice bug boxes / 15 frames / 3 incidents; CAM04 2 low-confidence boxes; CAM03 0 pest boxes; CAM05 0 (stale).
2. UC2 CAM03 rice blast (-2h): 19 boxes, 19 frames, 3 incidents, confidence low/medium (0.38-0.58); also 3 blight boxes (low conf). Risk = `moderate` capped by confidence (never `elevated`), inspection recommended.
3. UC3 report: CAM05 stale/offline (last event ~2h53m before now) -> missing evidence; CAM04 only low-confidence detections; CAM03 low/medium confidence.
4. Invalid camera CAM09 -> INVALID_ARGUMENT / not found, no fabricated data.
5. No detections: CAM05 in -30m (0 frames), CAM03 pests in -30m (0 boxes).
6. Live mode with A1 offline -> UNAVAILABLE structured error, answer says data unavailable.

## Camera role mapping (actual, authoritative)
- CAM01: rice bug, normal confidence; most pest *incidents* in -30m (3) but fewer boxes than CAM02.
- CAM02: most pest boxes/frames in -30m (rice-leaf roller).
- CAM03: rice blast (+ blight), low/medium confidence.
- CAM04: online/fresh, ONLY low-confidence detections (max < 0.30) -> risk `unknown`.
- CAM05: BOTH the stale camera AND the no-detection camera (offline, last event ~2h53m ago; 0 frames in -30m and -2h).
  Note for eval cases: if a case assumed "CAM04 = stale", use CAM05 instead.
