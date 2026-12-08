import hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def test_contract_drift():
    ours = hashlib.sha256((ROOT / "contracts/detection_event.schema.json").read_bytes()).hexdigest()
    up = ROOT.parent / "Assignment_1/contracts/detection_event.schema.json"
    ref = hashlib.sha256(up.read_bytes()).hexdigest() if up.exists() else (ROOT / "contracts/UPSTREAM_SHA256").read_text().split()[0]
    assert ours == ref
