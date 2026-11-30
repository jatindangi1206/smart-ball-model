# smart-ball-model

Private. Research, training and export code for the Smart Ball model: predict the
deliveries a cricket ball has left from one photo.

**Never commit** photos, exports, crops, weights (`.pt`, `.onnx`), keys or `.env`.
`.gitignore` blocks the common ones. Data lives in `data/` (outside git).

Related repos: `smart-ball` (user app, Supabase, `model-server/app.py`),
`ball-life-scan` (collector app; its README defines the data format).
Plan: Smart Ball Model Framework v3 (Claude Doc), which replaces `research/model-framework.html` v2.

## Run

```bash
pip install -e '.[dev]'
ballmodel all --raw data/raw --data data     # ingest -> crop -> splits
pytest
```

Put extracted export ZIPs (folders that hold `phone-XXXXXX/`) anywhere under `data/raw/`.

| Step | Output |
|---|---|
| `ingest` | `data/sets.csv` (one row per set, with labels), `balls.csv`, `photos.csv`, `issues.csv` |
| `crop` | `data/crops/<phone>/<ball>/<set>/angleN.png` (512 px) + `crops.csv` (ball circle, app QC numbers) |
| `splits` | `reports/splits.json` (commit it with results) |

## Code

| File | What it does |
|---|---|
| `ballmodel/config.py` | Every fixed number. APP values must match the Smart Ball app. |
| `ballmodel/ingest.py` | Reads exports, checks every set, merges ball status across phones. |
| `ballmodel/labels.py` | deliveries left, life fraction, bowled, censoring. |
| `ballmodel/ballcrop.py` | **Shared with the model server.** Upload bytes -> model input. |
| `ballmodel/qc.py` | Port of the app's brightness / glare / sharpness check. |
| `ballmodel/splits.py` | Split by ball: leave-one-ball-out, then grouped k-fold + locked test at 50+ balls. |

## Rules

1. **Train = serve.** The app uploads the full frame (768 x 1024, JPEG 0.9). Rig photos go
   through `to_app_upload()` first, then the same `prepare()` the server calls.
   `tests/test_ballcrop.py::test_parity_training_equals_server` must pass.
2. **Split by ball.** Never put sets of one ball in train and test.
3. **Labels.** `deliveries_left = end_delivery - delivery` only for balls retired for wear.
   Active balls and "Fixed limit reached" are censored (lower bound only). Train only, never test.
4. **Special Ball IDs.** `GREY*` = grey card (no split). `<id>-H` = hand-held sets of a rig
   ball (shoot in the collector app under that ID). They take the rig ball's label and fold,
   train and test, and are scored separately: the hand-held score is the one that matches users.
5. Report per-ball results, 95% bootstrap CI over balls, baseline always shown.
