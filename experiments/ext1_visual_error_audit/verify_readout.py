"""Replay the two locked trials and the original-readout diagnosis. No GPU required."""

import csv

from experiments.ext1_visual_error_audit import (
    candidate_ledger,
    dc_report,
    kv_report,
    readout_report,
    verify,
)
from experiments.ext1_visual_error_audit.details import DIR, ROOT, load, sha

DOC = DIR.parent
FILES = {
    "readout-parts": 24,
    "readout-tests": 3,
    "dc": 8,
    "dc-contrasts": 31,
    "kv": 8,
    "kv-contrasts": 40,
    "candidates-09": 9,
    "candidates-10": 10,
}


def summary():
    digest = {}
    for key, n in FILES.items():
        f = DOC / (key + ".csv")
        with f.open(encoding="utf8", newline="") as g:
            rows = list(csv.DictReader(g))
        assert len(rows) == n, (key, len(rows))
        if key.startswith("candidates"):
            assert all(float(r["passed_primary"]) == 0 for r in rows)
            assert len(set(r["trial"] for r in rows)) == n
        elif key.endswith("contrasts"):
            assert len({tuple(r.items()) for r in rows}) == n
        digest[key] = sha(f)
    return digest


def verify_manifest(name):
    rows = (DOC / name).read_text(encoding="utf8").splitlines()
    for row in rows:
        h, rel = row.split("  ", 1)
        f = (ROOT / rel).resolve()
        assert f.is_relative_to(ROOT) and sha(f) == h, rel
    print("Verified", len(rows), "entries in", name)


def main():
    prev = summary()
    for name in ("readout-parts", "dc-base", "dc-transfer", "kv-base", "kv-transfer"):
        _, m = load(name)
        assert m["gpu"] == "Tesla T4" and m["seen"] == 0 and m["seed"] == 42
    readout_report.report()
    dc = dc_report.report()
    kv = kv_report.report()
    assert not dc and not kv
    candidate_ledger.report()
    assert prev == summary()
    verify_manifest("transfer-sha256.txt")
    verify_manifest("readout-sha256.txt")
    verify.main()
    print("PASS | Recomputed 8 tables identically. No candidate passed.")


if __name__ == "__main__":
    main()
