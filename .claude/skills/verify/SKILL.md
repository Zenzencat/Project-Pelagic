---
name: verify
description: Verify that Project Pelagic still works after a change - backend tests, U-Net output, API, frontend and holdout IoU. Use before committing, before calling a task done, and whenever asked to check, test or verify this repo.
---

# Verify Project Pelagic

Prove the change works by running it. Reading the code is not verification.

## 1. Run the checks

Use the project's virtual environment, whichever of these exists (run from the repo root):

```
venv/Scripts/python.exe  "${CLAUDE_SKILL_DIR}/scripts/verify.py"    # Windows
.venv/Scripts/python.exe "${CLAUDE_SKILL_DIR}/scripts/verify.py"    # Windows, other name
venv/bin/python          "${CLAUDE_SKILL_DIR}/scripts/verify.py"    # macOS / Linux
```

| Check | Proves | Runs in |
|---|---|---|
| `tests` | Backend suite passes, including the live `[VH, VV]` channel-order tests | quick, full |
| `model` | Checkpoint, preprocessing and tiling still give the recorded output | quick, full |
| `api` | App loads the model, serves the 4 demo scenes, and predicts a scene end to end | quick, full |
| `lint` | Frontend lint is clean | quick, full |
| `build` | Frontend production build succeeds | full |
| `holdout` | All 30 holdout scenes match `docs/holdout_per_scene_results.json` | full |

Quick is the default. Add `--full` for everything, or `--only NAME` to repeat one check.
The script works on a temporary copy of the database and fails itself if it changes a tracked file.

## 2. Add what the change needs

| Changed | Also do |
|---|---|
| `src/inference.py`, `src/models/`, `src/data/preprocess.py`, `checkpoints/` | Run `--full`. Quick is not enough. |
| `src/data/preprocess.py`, `src/data/dataset.py` | Mirror it in `kaggle_kernel/train_kaggle.py`, which holds a manual copy. |
| `src/analysis/candidate_region_features.py`, `lookalike_filter.py` | Check every caller, then run `python src/evaluate_holdout_lookalike_filter.py --gate --gate-threshold 0.975`. It rewrites result files under `docs/`, so show the diff and don't commit it unasked. |
| `frontend/src/` | Run `--only lint --only build`, then start the backend and `npm run dev`, open all 4 demo scenes in a browser, and check the polygons, the area badge and the console. If no browser is available, say the UI was not checked. |
| `/api/live/fetch`, `cdse_fetch.py`, `gfw_client.py`, ERA5 or optical code | The tests use fakes. A real fetch uses the owner's API quota and writes to `data/pelagic.db`, so ask first. Otherwise report "live path tested with fakes only". |

## 3. Handle failures

- Find the cause and fix the code, then rerun the failed check and the quick set.
- Never make a check pass by loosening a tolerance, skipping a test, or editing the committed results.
- If the model output was *meant* to change (new checkpoint or preprocessing), stop. Show the owner the
  per-scene before and after from `--full`. Only after they approve, run `--record-fingerprint` and
  regenerate the results with `python src/compare_checkpoints.py`.
- A higher IoU is still a difference to explain. Check for leakage or a changed metric before calling it better.

## 4. Known state, not regressions

- Lookalike scenes score 0/10. This is the unsolved core limitation.
- `no_oil_00005` (all zeros) comes out as 100% oil in the app, while the committed JSON says "correct".
  So `holdout` shows no_oil 6/10 where the README says 7/10. See "Evaluation" in `docs/status.md`.
- SAR index 0 is VH and index 1 is VV in real scenes. Don't "fix" it back to VV first.
- The symlink tests need a Windows privilege, so the script leaves them out there. CI runs them.

## 5. Report

Lead with the script's RESULT line, then list:

- **Verified:** each check that passed, with its key number (tests passed, IoU per category).
- **Not verified:** every SKIP and every manual step from section 2 you didn't do, with the reason.
- **Failed:** the check, the cause, and what you changed.

SKIP means unknown, not fine. If `holdout` didn't run, never say accuracy is unchanged.
