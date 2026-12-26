#!/usr/bin/env python3
"""Verify Project Pelagic without modifying it.

    python verify.py              quick: tests, model fingerprint, API smoke, frontend lint
    python verify.py --full       quick + frontend build + 30-scene holdout regression
    python verify.py --only api   run selected checks (repeatable)
    python verify.py --record-fingerprint
                                  rewrite fingerprint.json (only after a human approves
                                  a new checkpoint or preprocessing recipe)

Each check ends PASS, FAIL or SKIP. SKIP means "not verified", never "fine".
Exit code: 0 = nothing failed, 1 = something failed, 2 = verify itself could not run.
A run with skips exits 0 but says INCOMPLETE; add --strict to make skips fail.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FINGERPRINT = HERE / "fingerprint.json"
CHECKPOINT = "model_real_v2_best.pt"

# docs/holdout_per_scene_results.json was written by compare_checkpoints.py, whose
# always-dB path differs from the app on this all-zero scene (docs/status.md,
# "Evaluation"). The app's 100% false positive is a documented open bug.
KNOWN_SCENE = "no_oil_00005"


class Skip(Exception):
    pass


class Fail(Exception):
    pass


def find_repo():
    for start in (HERE, Path.cwd()):
        for d in (start, *start.parents):
            if (d / "src/api/main.py").is_file() and (d / "AGENTS.md").is_file():
                return d
    print("verify: can't find the Project-Pelagic repo root", file=sys.stderr)
    sys.exit(2)


REPO = find_repo()


def tail(text, n=25):
    return "\n".join(text.strip().splitlines()[-n:])


def run(cmd, cwd=REPO, timeout=900):
    env = {**os.environ, "NO_COLOR": "1", "FORCE_COLOR": "0", "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run(cmd, cwd=cwd, env=env, text=True, encoding="utf-8", errors="replace",
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    return p.returncode, p.stdout


def snapshot():
    """Tracked-file state plus the database hash, to prove verify changed nothing."""
    db = REPO / "data/pelagic.db"
    md5 = hashlib.md5(db.read_bytes()).hexdigest() if db.is_file() else None
    code, out = run(["git", "status", "--porcelain"])
    _, diff = run(["git", "diff", "HEAD"])
    return md5, (out if code == 0 else None), hashlib.md5(diff.encode()).hexdigest()


def load_model():
    import torch
    sys.path.insert(0, str(REPO))
    from src.models.unet import UNet
    path = REPO / "checkpoints" / CHECKPOINT
    if not path.is_file():
        raise Fail(f"{path.relative_to(REPO)} is missing; /api/predict would return 503")
    # CPU first: the recorded fingerprint must not depend on the GPU.
    ckpt = torch.load(path, map_location="cpu")
    model = UNet(in_channels=2, out_channels=1)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()
    return model, torch


# --- checks -----------------------------------------------------------------

def check_tests():
    cmd = [sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]
    if os.name == "nt":
        cmd += ["-k", "not symlink"]  # needs a Windows privilege; CI covers it
    code, out = run(cmd)
    if code:
        raise Fail(tail(out))
    return next((l for l in reversed(out.splitlines()) if " passed" in l), "passed").strip("= ")


def measure_fingerprint():
    """Preprocessing on every synthetic scene, the model on four tiles of two of them."""
    import tifffile
    model, torch = load_model()
    from src.data.preprocess import preprocess_for_prediction
    from src.inference import run_tiled_inference
    result = {}
    for path in sorted((REPO / "data/synthetic/images").glob("*.tif")):
        norm = preprocess_for_prediction(tifffile.imread(path))
        entry = result[path.stem] = {
            "norm_mean_per_channel": [round(float(norm[..., c].mean()), 6) for c in range(norm.shape[-1])]}
        if len(result) <= 2:
            probs, pred = run_tiled_inference(model, norm[:256], torch.device("cpu"))
            # Per tile, so tiles stitched back in the wrong place are caught too.
            entry["positive_px_per_tile"] = [int(pred[:, x:x + 256].sum()) for x in range(0, pred.shape[1], 256)]
            entry["prob_mean"] = round(float(probs.mean()), 6)
    if not result:
        raise Fail("no synthetic scenes in data/synthetic/images")
    return result


def check_model():
    """Same weights + same preprocessing + same tiling must give the same output."""
    if not FINGERPRINT.is_file():
        raise Fail("fingerprint.json is missing from the verify skill")
    want, got = json.loads(FINGERPRINT.read_text()), measure_fingerprint()
    tolerance = {"norm_mean_per_channel": 1e-4, "positive_px_per_tile": 66, "prob_mean": 1e-3}
    label = {"norm_mean_per_channel": "preprocessing changed"}
    bad = []
    if set(want) != set(got):
        bad.append(f"scene list changed: {sorted(set(want) ^ set(got))}")
    for scene in sorted(set(want) & set(got)):
        for key, w in want[scene].items():
            g = got[scene].get(key)
            pairs = list(zip(w, g)) if isinstance(w, list) and isinstance(g, list) else [(w, g)]
            same_len = not isinstance(w, list) or (isinstance(g, list) and len(w) == len(g))
            if g is None or not same_len or any(abs(x - y) > tolerance[key] for x, y in pairs):
                bad.append(f"{scene}: {label.get(key, 'model output changed')}, {key} {w} -> {g}")
    if bad:
        raise Fail("\n".join(bad))
    return f"output matches the recorded fingerprint ({len(got)} synthetic scenes)"


API_SMOKE = r'''
import shutil, sys
from pathlib import Path
repo, tmp = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo))
# main.py calls init_db() at import, so redirect the database BEFORE importing it.
from src.api import database
shutil.copy(repo / "data/pelagic.db", tmp / "pelagic.db")
database.DB_PATH = str(tmp / "pelagic.db")
from src.api import main
main.BASE_DIR = str(tmp)  # /api/predict writes its mask under BASE_DIR
from fastapi.testclient import TestClient
c = TestClient(main.app)

h = c.get("/health").json()
assert h["model_loaded"] is True, f"model not loaded: {h}"

rows = c.get("/api/detections").json()
demo = {"oil_00000", "oil_00001", "oil_00003", "oil_00004"}
missing = demo - {r["scene_id"] for r in rows}
assert not missing, f"cached demo scenes missing from the database: {sorted(missing)}"

def check_geometry(d):
    lat0, lon0, lat1, lon1 = d["bbox"]
    for poly in d["geojson_mask"]["coordinates"]:
        for ring in poly:
            for lon, lat in ring:
                assert lat0 - .01 <= lat <= lat1 + .01 and lon0 - .01 <= lon <= lon1 + .01, \
                    f"{d['scene_id']}: point ({lat}, {lon}) is outside its scene"

for r in rows:
    if r["scene_id"] in demo:
        d = c.get(f"/api/detections/{r['id']}")
        assert d.status_code == 200, d.text
        assert d.json()["geojson_mask"]["coordinates"], f"{r['scene_id']}: no polygons"
        check_geometry(d.json())

scene = "S1_MOCK_SCENE_001"
(tmp / "data/synthetic/images").mkdir(parents=True)
shutil.copy(repo / f"data/synthetic/images/{scene}.tif", tmp / "data/synthetic/images")
r = c.post("/api/predict", json={"scene_id": scene})
assert r.status_code == 201, f"predict returned {r.status_code}: {r.text[:300]}"
new = [x for x in c.get("/api/detections").json() if x["scene_id"] == scene]
assert len(new) == 1 and 0 <= new[0]["confidence_score"] <= 1, f"bad stored row: {new}"
check_geometry(new[0])
assert c.post("/api/predict", json={"scene_id": "does_not_exist"}).status_code == 404
print(f"SMOKE_OK {len(rows)} stored detections, 4 demo scenes, live predict and 404 path")
'''


def check_api():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        code, out = run([sys.executable, "-c", API_SMOKE, str(REPO), tmp])
    ok = [l for l in out.splitlines() if l.startswith("SMOKE_OK ")]
    if code or not ok:
        raise Fail(tail(out))
    return ok[0][len("SMOKE_OK "):]


def npm_ready():
    npm = shutil.which("npm")
    if not npm:
        raise Skip("npm is not installed")
    if not (REPO / "frontend/node_modules").is_dir():
        raise Skip("frontend/node_modules is missing; run `npm ci` in frontend/")
    return npm


def check_lint():
    code, out = run([npm_ready(), "run", "lint"], cwd=REPO / "frontend")
    if code:
        raise Fail(tail(out))
    return "oxlint clean"


def check_build():
    npm = npm_ready()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        code, out = run([npm, "run", "build", "--", "--outDir", tmp, "--emptyOutDir"],
                        cwd=REPO / "frontend")
        built = (Path(tmp) / "index.html").is_file()
    if code or not built:
        raise Fail(tail(out))
    return "production build succeeds"


def outcome(category, tp, fp, fn):
    """Same buckets as src/compare_checkpoints.py::classify_outcome."""
    if category != "oil":
        return "correct" if fp == 0 else "false_positive"
    if tp == 0:
        return "false_negative"
    return "correct" if tp / (tp + fp + fn) >= 0.5 else "partial"


def check_holdout():
    """Compare every holdout scene with the committed v2 results, pixel counts included."""
    base = {r["scene_id"]: r for r in
            json.loads((REPO / "docs/holdout_per_scene_results.json").read_text())}
    images = REPO / "data/holdout/images"
    have = {p.stem for p in images.glob("*.tif")} if images.is_dir() else set()
    if not have:
        raise Skip("data/holdout/ is not on this machine (gitignored); IoU was NOT checked")
    if set(base) - have:
        raise Fail(f"holdout set is incomplete, missing {sorted(set(base) - have)}")

    import numpy as np
    import tifffile
    model, torch = load_model()
    from src.data.preprocess import preprocess_for_prediction
    from src.inference import run_tiled_inference
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    bad, notes, ious, buckets = [], [], {}, {}
    for i, (scene, b) in enumerate(sorted(base.items()), 1):
        print(f"      holdout {i}/{len(base)} {scene}", file=sys.stderr, flush=True)
        cat = b["category"]
        norm = preprocess_for_prediction(tifffile.imread(images / f"{scene}.tif"))
        try:
            _, pred = run_tiled_inference(model, norm, device)
        except torch.cuda.OutOfMemoryError:
            print("      GPU out of memory, continuing on CPU (slower)", file=sys.stderr)
            device = torch.device("cpu")
            _, pred = run_tiled_inference(model.to(device), norm, device)
        pred = pred > 0
        gt = tifffile.imread(REPO / f"data/holdout/masks/{scene}.tif") > 0
        tp, fp, fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
        got = outcome(cat, tp, fp, fn)
        iou = (tp / (tp + fp + fn)) if gt.any() else float(fp == 0)
        ious.setdefault(cat, []).append(iou)
        buckets[(cat, got)] = buckets.get((cat, got), 0) + 1
        if scene == KNOWN_SCENE:
            if got == "correct":
                notes.append(f"{scene} is now correct: the all-zero dB/linear bug looks fixed, update docs/status.md")
            else:
                notes.append(f"{scene}: known open bug (all-zero scene read as oil), not a new regression; "
                             "it is why no_oil shows one fewer correct here than in the README")
            continue
        drift = max(abs(tp - b["v2_tp_px"]), abs(fp - b["v2_fp_px"]), abs(fn - b["v2_fn_px"]))
        if got != b["v2_outcome"] or drift > 0.001 * pred.size:
            bad.append(f"{scene}: {b['v2_outcome']} -> {got}, IoU {b['v2_iou']} -> {iou:.4f}, "
                       f"fp_px {b['v2_fp_px']} -> {fp}")
    table = "; ".join(f"{c} mean IoU {np.mean(v):.4f} "
                      f"({buckets.get((c, 'correct'), 0)}/{len(v)} correct)" for c, v in ious.items())
    if bad:
        raise Fail("\n".join(["results differ from docs/holdout_per_scene_results.json:", *bad, table, *notes]))
    return "\n".join([table, *notes])


CHECKS = {"tests": check_tests, "model": check_model, "api": check_api, "lint": check_lint,
          "build": check_build, "holdout": check_holdout}
QUICK = ["tests", "model", "api", "lint"]


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Verify Project Pelagic without modifying it.")
    ap.add_argument("--full", action="store_true", help="also build the frontend and run the holdout set")
    ap.add_argument("--only", action="append", choices=list(CHECKS), help="run just this check (repeatable)")
    ap.add_argument("--strict", action="store_true", help="treat skipped checks as failures")
    ap.add_argument("--record-fingerprint", action="store_true",
                    help="rewrite fingerprint.json; needs human approval first")
    args = ap.parse_args()

    missing = []
    for mod in ("torch", "cv2", "tifffile", "fastapi", "httpx", "pytest", "skimage", "joblib"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        print(f"verify: this Python ({sys.executable}) lacks {', '.join(missing)}.\n"
              "Use the project venv, or: pip install -r requirements.txt pytest httpx "
              "tifffile scikit-learn scikit-image joblib", file=sys.stderr)
        return 2

    if args.record_fingerprint:
        FINGERPRINT.write_text(json.dumps(measure_fingerprint(), indent=2) + "\n")
        print(f"wrote {FINGERPRINT}")
        return 0

    names = args.only or (list(CHECKS) if args.full else QUICK)
    before, status = snapshot(), {}
    for name in names:
        t = time.time()
        try:
            state, detail = "PASS", CHECKS[name]()
        except Skip as e:
            state, detail = "SKIP", str(e)
        except Fail as e:
            state, detail = "FAIL", str(e)
        except Exception as e:  # a crash inside a check is a failure, not a pass
            state, detail = "FAIL", f"{type(e).__name__}: {e}"
        status[name] = state
        print(f"[{state}] {name} ({time.time() - t:.0f}s)")
        print("\n".join("       " + l for l in detail.splitlines()), flush=True)

    if snapshot() != before:
        status["untouched"] = "FAIL"
        print("[FAIL] untouched\n       verify changed tracked files or data/pelagic.db; check `git status`")

    failed = [n for n, s in status.items() if s == "FAIL"]
    skipped = [n for n, s in status.items() if s == "SKIP"]
    if failed:
        print(f"\nRESULT: FAILED ({', '.join(failed)})")
    elif skipped:
        print(f"\nRESULT: INCOMPLETE, nothing failed but not verified: {', '.join(skipped)}")
    else:
        print("\nRESULT: PASSED" + ("" if "holdout" in names else " (holdout IoU not checked; use --full)"))
    return 1 if failed or (skipped and args.strict) else 0


if __name__ == "__main__":
    sys.exit(main())
