# Sangli Season Detection & Multi-Crop Classification — Yun Solutions Assessment

**Candidate:** Jakka Durga Prasad

This repo reverse-engineers Google's AMED pipeline for Sangli district, Maharashtra:

- **Task 1:** data forensics on all 10 shards.
- **Task 2:** Sentinel-1/2 ingestion and AMED Appendix B season detection.
- **Task 3:** in-season S1+S2 crop classification and the blind submission.
- **Task 4:** critique memo.

All results, tables and discussion are in **[REPORT.md](REPORT.md)**.

---

## 1. Repository layout

```
.
├── README.md                     # this file
├── REPORT.md                     # full report (Tasks 1–4)
├── blind_predictions.csv         # 297 blind fields, schema = sample_submission.csv
├── requirements.txt
├── notebooks/
│   └── Jakka_Durga_Prasad_Yun_Solutions.ipynb   # Task 1, Task 2, Task 3 cells
├── src/
│   └── gee_export_task2.py       # GEE export of S2 NDVI + S1 for the 300 Task 2 fields
├── data/                         # NOT in git — see §3
│   ├── training/                 # fields_000..009.geojson, seasons_000..009.csv, shard_inventory.csv
│   └── blind_test/               # blind_test_fields.geojson, sample_submission.csv
└── outputs/
    ├── TASK_1/                   # forensics tables (CSV) + figures (PNG)
    ├── TASK_2_COMPLETE/          # Stage 1 benchmark tables, cached 5-day NDVI, diagnostic plots
    └── TASK_3_COMPLETE/          # cached S1+S2 feature tables, ablation, confusion matrices, predictions
```

## 2. Environment setup

Tested on Google Colab (Python 3.10+).

```bash
pip install -r requirements.txt
```

`requirements.txt`:

```
numpy
pandas
geopandas
shapely>=2.0
matplotlib
scikit-learn
lightgbm
earthengine-api
```

**Google Earth Engine** is needed only if the satellite export CSVs are missing:

```python
import ee
ee.Authenticate()
ee.Initialize(project="<your-gee-project-id>")
```

## 3. Data

Copy the assessment pack into `data/` as shown in §1. The code finds shard files by pattern (`*fields_000.geojson`, `*seasons_000.csv`, …), so Drive's "Copy of …" prefixes are fine.

**Paths.** All paths are set in the configuration block at the top of each notebook cell:

| Variable | Default | Meaning |
|---|---|---|
| `ROOT_DIR` | `/content/drive/MyDrive/Yun_Solutions` | Project root |
| `DATA_DIR` | `ROOT_DIR/data/training` | 10 training shards |
| `S2_DIR`, `S1_DIR` | `…/Yun_Solutions_NDVI`, `…/Yun_Solutions_Sentinel1` | Task 2 GEE exports |
| `EXPORT_DIR` | `…/Yun_T3` | Task 3 GEE exports |
| `OUT_DIR` | `ROOT_DIR/outputs/TASK_n` | Outputs per task |

When running outside Colab, change only `ROOT_DIR` (and the export folders) and skip the `drive.mount()` line.

## 4. How to run (in this order)

| Step | What | Runtime (Colab CPU) | Main outputs |
|---|---|---|---|
| 1 | Notebook cell **Task 1** | ~2 min | `outputs/TASK_1/*.csv`, `*.png` |
| 2a | `src/gee_export_task2.py` → GEE exports S2 NDVI (CloudScore+ cs_cdf ≥ 0.6) and S1 VV/VH for 300 stratified fields, 2024–2026, in 10 batches | GEE tasks, ~30–60 min | `NDVI_Batch_1..10.csv`, `s1_fields_*.csv` in Drive |
| 2b | Notebook cell **Task 2** | ~3 min | `outputs/TASK_2_COMPLETE/` (benchmark, plots, `t2_ndvi_5day.csv.gz`) |
| 3a | Notebook cell **Task 3**, first run: starts 6 GEE exports (`t3_train_0..4`, `t3_blind`) and **stops on purpose** with a "STOP: export(s) missing" message | GEE tasks, ~30–90 min | CSVs in `EXPORT_DIR` |
| 3b | Notebook cell **Task 3**, second run once exports finish | ~5 min | `outputs/TASK_3_COMPLETE/`, `blind_predictions.csv` |

Task 4 has no code; it is written in REPORT.md §4 from the outputs of Tasks 1–3.

**Skipping GEE.** If the export CSVs are already present (cached copies are under `outputs/` and the export folders), steps 2a and 3a are skipped automatically. The notebook then runs end to end from the cache.

## 5. Determinism

- Fixed seed **42** for NumPy, field sampling, `StratifiedGroupKFold` and LightGBM (`deterministic=True`, `force_row_wise=True`).
- Field samples are drawn after sorting by `field_id`, so the same inputs always give the same 300 (Task 2) and 1,492 (Task 3) fields.
- GEE exports are deduplicated by `(field_id, image_id)`, so re-running a failed batch does not change results.
- Re-running Task 3 from the cached CSVs reproduces `blind_predictions.csv` exactly.

## 6. Anti-leakage checks (built into Task 3)

- Features are spectral/SAR only; `lat`, `lon`, `field_id`, Plus Codes and `area_ha` are never used as features.
- Validation is spatial `StratifiedGroupKFold(5)` on 0.05° grid cells. The code **asserts** zero `field_id` and zero cell overlap between train and validation.
- The 60-day cutoff is **unit-tested**: corrupting all post-cutoff data leaves every 60-day feature unchanged. The run fails if this breaks.

## 7. Submission file

`blind_predictions.csv` has 297 rows with columns:

```
field_id, pred_season_start, pred_season_end, pred_crop_60d, conf_60d, pred_crop_full, conf_full
```

The column order is checked against `sample_submission.csv` before saving.
