# Reverse-Engineering Field-Level Season Detection & Multi-Crop Classification — Sangli District, Maharashtra

**Candidate:** Jakka Durga Prasad
**Assessment:** Yun Solutions LLP · Geospatial Data Scientist · Open-book take-home
**References:** ALU (arXiv:2411.05359) · AMED (arXiv:2507.02972)
**Compute:** Google Earth Engine (free tier) + Python (GeoPandas, Shapely 2, pandas, LightGBM, scikit-learn), run in Google Colab

---

## 0. Executive summary

| Task | Question | Headline result |
|---|---|---|
| 1 · Forensics | *What did Google produce?* | 122,029 fields / 820,044 field-seasons. **36.4% of parcels < 0.15 ha**. Under AMED's 10 m inward buffer, **25.2% of fields keep zero S2 pixel centres** and only 31.5% keep ≥ 10. **29.8% of seasons are UNKNOWN_CROP**, 35.2% have conf_1 < 0.5, and 9.1% carry crops outside AMED's 12 (turmeric, onion, mango, coconut, castor, potato). |
| 2 · Stage 1 | *How are seasons detected?* | Real S2 (CloudScore+ cs_cdf ≥ 0.6) + S1 for **300 stratified fields** (10 shards, 92 × 10 km cells, 2024–26). AMED App. B reproduced. Against 920 Google seasons: **start MAE 36.6 d, end MAE 26.3 d, mean IoU 0.647, missed 1.4%, over-split 1.0%**. After a start offset learned on shards 000–004 and applied to the held-out shards 005–009: **start MAE 26.8 d, end MAE 19.2 d, IoU 0.735**. |
| 3 · Stage 2 | *Which crop?* | LightGBM on causal 10-day S1+S2 composites, 1,492 training fields / 5,195 seasons, **spatially disjoint 5-fold CV (297 cells)**, unit-tested 60-day cutoff. **Out-of-fold macro-F1: 0.484 (60 d) / 0.574 (full)**, or 0.561 / 0.667 on trusted labels. S1 adds **+2.3 macro-F1 at 60 d (+3.6 in Kharif)**. All **297 blind fields** predicted; the schema matches `sample_submission.csv`. |
| 4 · Memo | *Why?* | Static ALU polygons and the 54% ground-truth funnel make Google's reported metrics an upper bound. The "94% / 75%" figures are **cosine similarities of state crop-area vectors**, not farm-level accuracy. The redesign spends 350–550 GT farms on **statistical calibration of acreage and stress**, not on model capacity. |

---

## 1. Task 1 — Full-district Sangli data forensics ("What did Google actually produce?")

**Code:** Notebook cell `Task_1` · **Outputs:** `outputs/TASK_1/` (CSV tables `00_…13e_*.csv`, figures `11_*.png`, `12_*.png`, `13_*.png`)

All 10 shards (`fields_000..009.geojson`, `seasons_000..009.csv`) were loaded in full (≈19 s). Geometry was projected to **UTM 43N (EPSG:32643)** for metric area, perimeter and buffers. Data-quality checks (duplicates, orphan seasons, end < start, invalid or empty geometry) are written to `00_data_quality.csv`.

- Fields: **122,029** rows, 122,029 unique `field_id` (no duplicates)
- Seasons: **820,044** rows covering all 122,029 fields

### 1.1 Smallholder geometry & buffer collapse

Field size distribution (cumulative share of fields):

| Threshold | < 0.05 ha | < 0.10 ha | < 0.15 ha | < 0.20 ha | < 0.50 ha | < 1 ha | < 2 ha |
|---|---|---|---|---|---|---|---|
| Fields | 2.2% | 19.7% | **36.4%** | 49.6% | 85.8% | 96.8% | 99.5% |

Compactness was measured with the Polsby-Popper index (4πA/P²) and the short/long side of the minimum rotated rectangle (`min_width_m`, `length_m`). Many Sangli parcels are long, narrow strips, and a strip narrower than 20 m vanishes entirely under a 10 m inward buffer whatever its area.

**Sentinel-2 10 m pixel-centre survival** (pixel centres counted on the 10 m grid inside each polygon):

| Interior class | No buffer | −5 m buffer | **−10 m (AMED)** |
|---|---|---|---|
| Empty polygon | 0.0% | 0.0% | **9.3%** |
| 0 pixels (sliver) | 0.0% | 0.8% | **15.9%** |
| 1–2 pixels | 0.1% | 9.1% | 16.2% |
| 3–9 pixels | 18.1% | 35.4% | 27.1% |
| ≥ 10 pixels | 81.8% | 54.7% | 31.5% |

**Finding.** AMED's 10 m inward buffer leaves **25.2% of Sangli parcels with no usable interior pixel** and **41.4% with ≤ 2 pixels**. A −5 m buffer keeps ≥ 3 pixels for 90.1% of fields. AMED's buffer was designed to keep edge contamination out of training samples. Applied to *every* field at inference, it effectively makes a quarter of the district unobservable, which motivated the fallback ladder in Task 2 (§2.2).

### 1.2 Season & temporal anomalies

Season duration by crop (days, 2020–2026; top crops by count):

| crop_1 | Seasons | Share | P10 | Median | Mean | P90 | > 365 d | < 60 d |
|---|---|---|---|---|---|---|---|---|
| SUGARCANE | 347,780 | 42.4% | 70 | 120 | 141 | 245 | 2.2% | 3.0% |
| UNKNOWN_CROP | 244,388 | 29.8% | 70 | 120 | 149 | 260 | 2.7% | 3.9% |
| SORGHUM | 57,133 | 7.0% | 65 | 95 | 96 | 123 | 0.0% | 3.5% |
| CORN | 26,514 | 3.2% | 65 | 90 | 92 | 120 | 0.0% | 5.1% |
| WHEAT | 25,636 | 3.1% | 65 | 90 | 90 | 110 | 0.1% | 2.1% |
| TURMERIC | 20,892 | 2.5% | 90 | 130 | 133 | 180 | 0.0% | 0.8% |
| MANGO | 19,474 | 2.4% | 90 | 155 | 205 | 360 | **9.0%** | 2.2% |
| ONIONS | 19,144 | 2.3% | 55 | 75 | 80 | 105 | 0.0% | 10.2% |
| COTTON | 18,382 | 2.2% | 70 | 115 | 115 | 160 | 0.0% | 3.1% |
| COCONUT | 14,365 | 1.8% | 90 | 175 | 181 | 270 | 2.1% | 2.2% |

Inter-season structure (698,015 consecutive season pairs on the same field):

- **Overlapping seasons: 0.00%.** Google's product enforces strictly non-overlapping seasons per field, so intercrops and relay crops cannot be represented.
- Short gap (0–29 d): 11.0% · Normal (30–120 d): 36.5% · **Long fallow (> 120 d): 52.6%**
- Median gap 130 d; P10 25 d; **P90 640 d**. Multi-year "holes" exist where no season was detected at all.
- **Google's season dates sit on a fixed 5-day grid:** (date − 2020-01-01) mod 5 = 4 for 94% of all season starts (found in Task 2). This confirms the 5-day interpolation step in AMED App. B.

**Perennial behaviour and fragmentation:**

| crop_1 | Records | < 120 d (fragmented) | 120–365 d | 366–600 d | > 600 d | Max |
|---|---|---|---|---|---|---|
| SUGARCANE | 347,780 | **47.8%** | 50.1% | 2.0% | 0.2% | 1,440 d |
| MANGO | 19,474 | 27.0% | 64.0% | 7.5% | 1.6% | 1,520 d |
| COCONUT | 14,365 | 20.0% | 77.9% | 1.8% | 0.3% | 1,700 d |

**Why this happens.** Sugarcane is a 12–18-month crop (adsali/pre-seasonal/suru) followed by ratoons. Mango and coconut are perennial. A single NDVI ≥ 0.4 threshold with < 30-day gap merging does two things to them:

- **Fragments** the canopy into several short runs whenever NDVI dips below 0.4 for ≥ 30 days. Causes are harvest-and-ratoon, monsoon cloud contamination, pre-monsoon water stress, and leaf shedding or pruning in orchards. This produces the 47.8% of sugarcane "seasons" under 120 days.
- **Merges** across years when NDVI never drops below threshold (irrigated cane, closed orchard canopy), producing the 400–1,700-day windows.

AMED's Appendix C caps sugarcane at 600 days for training, which acknowledges the problem but does not fix it at inference.

### 1.3 Label confidence & paper discrepancies

| crop_1 | Share | In AMED 12? | Median conf_1 | conf_1 < 0.5 | Median top-1/top-2 margin |
|---|---|---|---|---|---|
| SUGARCANE | 42.4% | ✔ | 0.811 | 19.3% | 0.712 |
| UNKNOWN_CROP | 29.8% | ✘ | 0.545 | 41.2% | 0.322 |
| SORGHUM | 7.0% | ✔ | 0.532 | 45.1% | 0.349 |
| CORN | 3.2% | ✔ | 0.449 | 60.3% | 0.217 |
| WHEAT | 3.1% | ✔ | 0.528 | 44.9% | 0.324 |
| TURMERIC | 2.5% | ✘ | 0.660 | 28.5% | 0.490 |
| MANGO | 2.4% | ✘ | 0.513 | 46.8% | 0.209 |
| ONIONS | 2.3% | ✘ | 0.376 | **74.1%** | 0.140 |
| COTTON | 2.2% | ✔ | 0.428 | 65.8% | 0.181 |
| COCONUT | 1.8% | ✘ | 0.461 | 61.0% | 0.168 |
| GRAM | 0.8% | ✔ | 0.433 | 61.4% | 0.211 |
| SOYBEANS | 0.5% | ✔ | 0.390 | 70.8% | 0.175 |
| BAJRA | 0.4% | ✔ | 0.342 | 84.2% | 0.126 |

District-wide label summary:

- **19 distinct crop_1 labels**: AMED's 12, plus UNKNOWN_CROP and six crops absent from the paper (TURMERIC, ONIONS, MANGO, COCONUT, CASTOR, POTATOES).
- In AMED's 12: 61.1% of seasons · Outside AMED's 12 (excluding UNKNOWN): **9.1%** · UNKNOWN_CROP: **29.8%**
- conf_1 < 0.50: **35.2%** · top-1/top-2 margin < 0.10: **16.2%**
- `new_crop` populated on **20.2%** of rows (MANGO 59,325 · ONION 41,079 · COCONUT 35,184 · TURMERIC 28,801 · CASTOR 672 · POTATO 559). The column name and vocabulary (ONION vs ONIONS, POTATO vs POTATOES) differ from `crop_1`, which points to a separately trained "new crop" head added after the paper.

**Concrete differences between the paper and the CSVs:**

1. The paper reports 12 crops + "Others". The Sangli data has **no "Others" class**; it has UNKNOWN_CROP (29.8%) plus six named non-paper crops.
2. RICE, MUSTARD, GROUNDNUT and CHILLI are among AMED's 12 but are marginal in Sangli (≤ 1.1% each), while turmeric and onion (major Sangli cash crops) are absent from the paper.
3. The paper's per-crop precision and recall are computed on a filtered labelled set (§4.2). The Sangli CSVs show the *unfiltered* inference product, where confidence is low for most non-sugarcane crops.
4. The paper's season-length caps (App. C: sugarcane ≤ 600 d) are violated in the product (sugarcane up to 1,440 d).
5. The CSV labels are **model predictions, not ground truth**. Every "accuracy" computed against them in Tasks 2–3 measures *agreement with Google*.

UNKNOWN_CROP prevalence by shard and by year/season is in `13b_unknown_and_non_amed_by_shard.csv` and `13c_unknown_by_year_and_season.csv` (figure `13_confidence_and_unknown_crop.png`).

---

## 2. Task 2 — Stage 1: satellite ingestion + season detection ("How?")

**Code:** Notebook cell `Task 2` (loads GEE exports) · **Outputs:** `outputs/TASK_2_COMPLETE/` (`t2_metrics_overall.csv`, `t2_versionA_by_*.csv`, `t2_ndvi_5day.csv.gz`, `t2_monsoon_s2_gaps_with_s1.csv`, `s8_01…04_*.png`, `REPORT_task2.md`)

### 2.1 Spatially stratified sample (≥ 300 fields)

**300 fields** were sampled as 30 per crop for the 10 target crops (CORN, COTTON, GRAM, ONIONS, SORGHUM, SOYBEANS, SUGARCANE, TURMERIC, UNKNOWN_CROP, WHEAT). They come from **all 10 shards** and **92 distinct 10 km grid cells**, stratified by size class:

| Size class | Sample | District (Task 1) |
|---|---|---|
| small < 0.15 ha | 84 (28.0%) | 36.4% |
| medium 0.15–0.5 ha | 172 (57.3%) | 49.4% |
| large ≥ 0.5 ha | 44 (14.7%) | 14.2% |

Small fields are slightly under-represented relative to the district (28% vs 36%), so the Stage 1 errors below are, if anything, optimistic for the district as a whole.

**Batch extraction.** GEE exports run in 10 batches of ~30 fields (`NDVI_Batch_1..10.csv` for S2, `s1_fields_*.csv` for S1) to stay within free-tier memory and task limits. Loaders deduplicate by `(field_id, image_id)`, so re-running a failed batch is idempotent.

### 2.2 Interior pixel sampling with a justified tiny-field fallback

The buffer rule (implemented in GEE and re-created in Python, **100% match**) works as a ladder:

1. Use the **−10 m** inward buffer (AMED §3.2.2) if the result is non-empty.
2. Otherwise fall back to **−5 m**.
3. Otherwise use the **un-buffered polygon** and flag the field.

Result: 285 fields at −10 m, 15 at −5 m.

**Justification.** −5 m is half an S2 pixel. A pixel centre ≥ 5 m inside the boundary has at most half its footprint outside the field, compared with fully mixed edge pixels without a buffer. Dropping these fields instead would remove a third of Sangli's parcels (Task 1.1). Each field is tagged with `interior_quality` so the cost of the fallback is measured, not hidden:

| Size class | ≥ 3 px | 1–2 px | edge (< 1 px) |
|---|---|---|---|
| large | 44 | 0 | 0 |
| medium | 149 | 15 | 8 |
| small | 14 | 40 | 30 |

### 2.3 Pre-processing (AMED Appendix B)

| Step | Implementation |
|---|---|
| Cloud masking | **CloudScore+ `cs_cdf ≥ 0.6`** (`GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` linked to `COPERNICUS/S2_SR_HARMONIZED`) |
| Spatial aggregation | **Median NDVI over interior pixels** per field per acquisition; same-day duplicate tiles also combined by median |
| Sentinel-1 | `COPERNICUS/S1_GRD`, IW, VV+VH. **One dominant relative orbit per field** (desc ~00:55 UTC for 237 fields, ~00:47 UTC for 63) so that mixing incidence angles does not distort the backscatter series |
| Uniform grid | Linear interpolation onto a **5-day grid aligned to Google's phase** ((date − 2020-01-01) mod 5 = 4) |
| Smoothing | **20-day centred moving average** (5 grid points) |
| Gap flag | Grid steps bridging a > 45-day gap between clear observations are flagged (11.9% of steps) |

Data volume: **1,960 S2 images, 50,933 cloud-free field-dates** (median 155 per field; no field below the 20-observation minimum). For S1, **93,300 rows → 23,261 field-dates** after deduplication and track selection (median 78 per field).

### 2.4 Season segmentation & benchmark against Google

Segmentation: **NDVI_smooth ≥ 0.4** binary runs, then **merging of runs separated by < 30 days**. Four variants were evaluated so that every calibration step is explicit:

- **A:** pure AMED App. B
- **B:** A plus dropping runs < 55 d (the minimum Google season length seen in Task 1)
- **C:** A with a start offset (−20 d) learned **only on shards 000–004**, seasonal crops
- **D:** C + the 55-day minimum

Matching uses best temporal IoU per Google season within 2024-01 → 2026-12. Definitions:

- **Missed:** no overlapping detection.
- **Over-split:** ≥ 2 detections each covering ≥ 20% of the Google season.
- **Extra:** detections matching no Google season.
- Starts and ends too close to the data window edges are excluded from the MAE.

| Version | n Google seasons | Start MAE (d) | Start bias | End MAE (d) | End bias | Mean IoU | Missed | Over-split | Extra |
|---|---|---|---|---|---|---|---|---|---|
| A (AMED App. B) | 920 | 36.6 | −7.8 | 26.3 | +13.6 | 0.647 | 1.4% | 1.0% | 36.1% |
| B (+ min 55 d) | 920 | 39.4 | −13.3 | 30.2 | +18.3 | 0.552 | 18.2% | 0.9% | 19.2% |
| C (+ offset) | 920 | 31.9 | −27.7 | 26.2 | +13.7 | **0.735** | 1.3% | 1.7% | 35.9% |
| D (C + min 55 d) | 920 | 32.7 | −28.7 | 27.0 | +15.0 | 0.711 | 4.9% | 1.1% | 24.9% |
| **A — held-out shards 005–009** | 469 | 32.4 | −1.8 | 19.4 | +7.0 | 0.649 | 2.1% | 1.1% | – |
| **C — held-out shards 005–009** | 469 | **26.8** | −21.5 | **19.2** | +7.3 | **0.735** | 2.1% | 2.1% | – |

**Version C was carried into the blind pipeline.** Its offset was learned on 000–004 and still improves the untouched shards 005–009 (start MAE 32.4 → 26.8 d, IoU 0.649 → 0.735). The 55-day filter (B/D) trades missed seasons for fewer extras and is not worth it.

**Breakdown of Version A** (the honest App. B reproduction):

| By crop | n | Start MAE | Start bias | End MAE | End bias | IoU |
|---|---|---|---|---|---|---|
| UNKNOWN_CROP | 178 | 58.7 | −36.1 | 41.5 | +29.1 | 0.633 |
| SUGARCANE | 150 | **60.3** | −39.4 | **70.6** | +55.9 | 0.558 |
| SORGHUM | 100 | 25.7 | +15.4 | 10.6 | −2.6 | 0.647 |
| WHEAT | 88 | 21.1 | +18.0 | 8.4 | −4.3 | 0.660 |
| COTTON | 87 | 26.1 | −3.0 | 12.6 | +0.4 | 0.697 |
| CORN | 84 | 20.6 | +15.1 | 20.6 | +11.5 | 0.700 |
| ONIONS | 78 | 20.2 | +20.1 | 7.8 | −3.5 | 0.636 |
| TURMERIC | 44 | 29.1 | −14.8 | 6.0 | −2.6 | **0.782** |
| GRAM | 30 | 20.8 | +19.3 | 8.0 | −3.0 | 0.599 |
| SOYBEANS | 27 | 22.9 | +3.7 | 8.2 | +0.4 | 0.682 |

| By size / interior | n | Start MAE | End MAE | IoU |
|---|---|---|---|---|
| large ≥ 0.5 ha | 124 | 33.7 | 21.7 | 0.641 |
| medium | 526 | 31.6 | 20.6 | 0.655 |
| **small < 0.15 ha** | 270 | **48.0** | **40.0** | 0.635 |
| ≥ 3 px interior | 624 | 32.3 | 21.8 | 0.656 |
| 1–2 px | 187 | 45.3 | 26.9 | 0.631 |
| **edge < 1 px** | 109 | **47.2** | **51.8** | 0.621 |

| By season | n | Start MAE | Start bias | End MAE | End bias | IoU |
|---|---|---|---|---|---|---|
| Kharif (Jun–Sep start) | 544 | **44.8** | −23.3 | 18.6 | +3.1 | 0.673 |
| Rabi (Oct–Jan start) | 291 | 24.0 | +15.9 | 21.4 | +11.7 | 0.652 |
| Summer (Feb–May start) | 85 | 23.8 | +16.8 | **91.0** | +83.9 | 0.465 |

**Interpretation:**

- **Seasonal crops start ~15–20 days late.** NDVI crosses 0.4 only at canopy closure. Google's start sits earlier, consistent with a lower or derivative-based onset (green-up), so its "season start" is closer to sowing plus emergence than to the 0.4 crossing. This is the offset learned in Version C.
- **Sugarcane and UNKNOWN start early and end late** (bias −36 to −39 d / +29 to +56 d). My runs merge cane and ratoon cycles, which Google cuts into shorter pieces (Task 1.2: 47.8% of cane seasons < 120 d). Google clearly applies extra splitting logic beyond App. B for these crops.
- **Summer seasons end 84 days late:** a summer crop's green-up runs straight into monsoon vegetation without a 30-day dip, so the run merges into Kharif.
- **Small and edge fields roughly double the end error** (51.8 vs 21.8 d), because their medians are dominated by mixed pixels from neighbouring fields.
- **Kharif starts are the hardest (MAE 44.8 d)** because of monsoon cloud (see §2.5).
- **"Extra" detections are 36%.** These are real green-up runs (weeds, fallow greening, intercrops, short fodder) that Google never labels as a season. Google either filters them by length or confidence, or keeps them as gaps.

### 2.5 Sentinel-1 during monsoon optical gaps

There are **600 S2 cloud gaps > 45 days across 285 of 300 fields**, concentrated in June–September. Sentinel-1 provides a **median of 4 acquisitions inside each gap, and 71.3% of gaps have ≥ 1 S1 pass**. SAR is therefore the obvious way to anchor Kharif onset: a VH rise after a bare-soil or flooded-soil minimum. App. B's NDVI-only rule simply interpolates across the gap, which explains the −23-day Kharif start bias.

### 2.6 Diagnostic plots (`outputs/TASK_2_COMPLETE/`)

Plots are chosen by rule, not by hand:

| File | Case | Selection rule (Version A results) | What to look for |
|---|---|---|---|
| `s8_01_clean_match.png` | Clean match | Highest-IoU seasonal (non-cane, non-orchard, non-UNKNOWN) season with IoU ≥ 0.80 | Smoothed NDVI crosses 0.4 close to Google's start and end |
| `s8_02_monsoon_cloud_gap.png` | Monsoon cloud-gap mismatch | Kharif season with the largest start error (≥ 35 d) | Gold markers = > 45-day interpolated cloud gap; S1 VV/VH keeps sampling through it |
| `s8_03_sugarcane_perennial.png` | Sugarcane / perennial | Sugarcane season with the largest end error | One long NDVI ≥ 0.4 run vs Google's shorter cane/ratoon seasons |
| `s8_04_tiny_field.png` | Tiny-field failure | < 0.15 ha field with a missed season or IoU < 0.45 | Fallback-buffer interior; noisy, damped NDVI from mixed edge pixels |

Each plot has a top panel (raw clear NDVI, 5-day interpolated + 20-day smoothed NDVI, 0.4 threshold, Google vs detected season spans, shaded long gaps) and a bottom panel (S1 VV/VH in dB).

---

## 3. Task 3 — Stage 2: in-season multi-crop classification & blind submission

**Code:** Notebook cell `Task 3` · **Outputs:** `outputs/TASK_3_COMPLETE/` (`t3_feature_timeseries_train.csv.gz`, `t3_feature_timeseries_blind.csv.gz` = cached satellite feature tables; `ablation.csv`, `per_class_metrics.csv`, `report_*_{All,Kharif,Rabi}.txt`, `confusion_*.png`, `feature_importance_60d_S1_S2.csv`, `blind_predictions.csv`, `blind_predictions_with_flags.csv`, `blind_summary.png`)

### 3.1 Labels and training sample

- Labels: Google seasons for the 10 target crops with `season_start ≥ 2024-02-01` and `season_end < 2026-12-01` (389,746 seasons on 120,113 fields).
- Season type is taken from the start month: Kharif = Jun–Sep, Rabi = Oct–Jan, Summer = Feb–May.
- **Training sample:** up to 150 fields per crop, drawn round-robin across **0.05° (~5 km) grid cells** so no single cell dominates. Only fields with a season of `conf_1 ≥ 0.5` were eligible. Result: **1,492 fields with satellite data → 5,195 labelled seasons**, exported in 5 GEE batches of 300 plus 1 blind batch of 297.

### 3.2 Satellite features (real S1 + S2 from GEE)

| Sensor | Bands / indices |
|---|---|
| Sentinel-2 SR Harmonized, CloudScore+ cs_cdf ≥ 0.6 | B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12 + **NDVI, EVI, NDWI, NDRE, LSWI** |
| Sentinel-1 GRD IW | **VV, VH, VH−VV (dB ratio)** |

- Per field: median over the buffered interior with the same ladder as Task 2, expressed in area terms: −10 m if ≥ 200 m² (≥ 2 pixels) remain, else −5 m, else none.
- Compositing: **10-day median composites**, 2024-01-01 → 2026-12-01.
- Feature vector per season: composites binned from **t_start − 30 d** (to capture land preparation and sowing), linearly interpolated *inside* the observed range only, plus per-band max/min/mean/std.
  - 60-day mode: 9 bins → 234 features
  - Full-season mode: 33 bins → 666 features

### 3.3 Anti-leakage controls (all enforced in code)

| Rule | Implementation |
|---|---|
| No spatial/metadata shortcuts | Features are *only* spectral/SAR bins and their statistics. `lat`, `lon`, `field_id`, Plus Code and `area_ha` are never in X. lat/lon are used only to build CV groups. |
| Spatially disjoint splits | `StratifiedGroupKFold(5)` with **groups = 0.05° grid cell**, applied at season level. All seasons of a field share a cell, so a field never appears in both train and validation across years. **Asserted in code:** zero field overlap and zero cell overlap across 297 cells. |
| Causal 60-day cutoff | A 10-day composite is used only if its *whole window ends* by t_start + 60 d. Interpolation is restricted to observed bins (`limit_area="inside"`) and statistics are computed on the truncated series, so no post-cutoff value reaches smoothing, interpolation or scaling. Tree models need no feature scaling. |
| Leakage unit test | All 48 post-cutoff windows of a season were corrupted with random values and the 60-day features recomputed. **All 234 features were identical**, so the test passed. |
| Label noise | Models are trained only on `conf_1 ≥ 0.5` seasons within each training fold. Evaluation is reported on **all labels** and on **trusted labels**. |

**Model:** LightGBM, 300 trees, lr 0.03, 31 leaves, subsample 0.8, colsample 0.6, `class_weight="balanced"`, deterministic, seed 42.

### 3.4 Required ablation — S2 vs S1+S2 × 60-day vs full × Kharif vs Rabi (out-of-fold)

**All labels:**

| Mode | Sensors | Macro-F1 All | Kharif | Rabi | Weighted-F1 All | Kharif | Rabi |
|---|---|---|---|---|---|---|---|
| 60 d | S2 | 0.461 | 0.313 | 0.420 | 0.496 | 0.452 | 0.530 |
| 60 d | **S1+S2** | **0.484** | **0.349** | **0.434** | **0.522** | **0.484** | **0.543** |
| Full | S2 | 0.563 | 0.402 | 0.494 | 0.580 | 0.546 | 0.618 |
| Full | **S1+S2** | **0.574** | **0.414** | **0.505** | **0.592** | **0.557** | **0.632** |

**Trusted labels (conf_1 ≥ 0.5), macro-F1:**

| Mode | Sensors | All | Kharif | Rabi |
|---|---|---|---|---|
| 60 d | S2 | 0.528 | 0.368 | 0.478 |
| 60 d | S1+S2 | **0.561** | **0.405** | **0.499** |
| Full | S2 | 0.652 | 0.474 | 0.569 |
| Full | S1+S2 | **0.667** | **0.489** | **0.584** |

**Per-class (S1+S2, all seasons, all labels):**

| Crop | P (60 d) | R (60 d) | F1 (60 d) | P (full) | R (full) | F1 (full) |
|---|---|---|---|---|---|---|
| CORN | 0.532 | 0.387 | 0.448 | 0.608 | 0.473 | 0.532 |
| COTTON | 0.298 | 0.254 | 0.274 | 0.361 | 0.308 | 0.333 |
| GRAM | 0.489 | 0.546 | 0.516 | 0.583 | 0.676 | 0.626 |
| ONIONS | 0.559 | 0.438 | 0.491 | 0.578 | 0.576 | 0.577 |
| SORGHUM | 0.448 | 0.358 | 0.398 | 0.523 | 0.433 | 0.474 |
| SOYBEANS | 0.416 | 0.513 | 0.459 | 0.475 | 0.613 | 0.535 |
| SUGARCANE | 0.584 | 0.729 | 0.649 | 0.652 | 0.749 | 0.697 |
| TURMERIC | 0.481 | 0.432 | 0.455 | 0.759 | 0.693 | 0.725 |
| UNKNOWN_CROP | 0.502 | 0.472 | 0.487 | 0.524 | 0.516 | 0.520 |
| WHEAT | 0.670 | 0.645 | 0.657 | 0.770 | 0.682 | 0.724 |

The per-class breakdowns for Kharif and Rabi separately, for all four setups, are in `per_class_metrics.csv` and `report_<setup>_{Kharif,Rabi}.txt`. Row-normalised confusion matrices (All / Kharif / Rabi) are in `confusion_{60d,full}_{S2,S1_S2}.png`.

**Findings:**

1. **SAR helps most where optics fail.** S1+S2 beats S2 in every cell. The gain is largest in-season in Kharif (+3.6 macro-F1; +3.7 on trusted labels) and smallest full-season in Rabi (+1.1). SAR features take **26.3% of tree splits** in the 60-day model.
2. **Kharif is much harder than Rabi** (0.35 vs 0.43 at 60 d), consistent with AMED's own monsoon gap.
3. **Turmeric is a late-separating crop:** its F1 rises from 0.46 (60 d) to 0.73 (full), because its long canopy development only separates it from cane and soybean after day 60. Wheat and sugarcane are separable early.
4. **Cotton is weakest (F1 0.27–0.33)**, which matches AMED's finding that cotton precision is poor early and that cotton area is over-estimated in the monsoon.
5. The **8–9 point gap between trusted-label and all-label scores** measures how much of the "error" is disagreement with Google's own low-confidence labels rather than model error.

### 3.5 Blind submission (297 fields)

End-to-end pipeline on `blind_test_fields.geojson`:

1. **Stage 1:** 10-day S2 NDVI → 5-day grid → 20-day moving average → NDVI ≥ 0.4 runs with < 30-day merging (Version C logic, start −20 d).
2. Keep runs ending after 2025-05-01 and select the **latest active season** (preferring runs ≥ 30 d), clipped to 2026-12-01. A 120-day fallback window exists for fields with no run; **it was not needed (297/297 detected)**.
3. **Stage 2:** the final 60-day and full-season S1+S2 models (trained on all trusted training seasons) predict `pred_crop_60d` / `pred_crop_full` with their max class probabilities as `conf_60d` / `conf_full`.

- **`blind_predictions.csv`: 297 rows**, columns `field_id, pred_season_start, pred_season_end, pred_crop_60d, conf_60d, pred_crop_full, conf_full`. The schema is asserted against `sample_submission.csv` and confidences are checked to lie in [0, 1].
- The 60-day and full-season predictions agree on **64.3%** of blind fields, as expected given the 60-day vs full macro-F1 gap.
- No blind-field metadata (`area_ha`, `boundary_conf`, `alu_image_date`, coordinates) is used as a feature.

---

## 4. Task 4 — Critical critique & architecture memo ("The Why")

### 4.1 ALU + AMED decoupling

**Why decouple.** The two stages solve different problems with different data:

- ALU delineates fields from ~1 m VHR imagery that is refreshed only every one to two years; its training imagery is 2019–2021 Google Maps tiles.
- AMED labels crops from a 5-day S1/S2 time series.

Separating them lets each model train on its own labels (polygon annotations vs. ~70k crop points). Boundaries are computed once and reused as a fixed spatial index (S2 cells), and crop typing becomes a cheap per-field time-series problem (median over interior pixels), which is what makes pan-India inference affordable. AMED explicitly frames its two-stage split as a way to decouple and simplify the problem.

**What breaks in 2026 with static 2019–2023 polygons.** AMED itself notes that it assumes ALU boundaries remain valid indefinitely. In Sangli:

- **Boundary drift.** Plots are subdivided by inheritance or lease, merged, re-laid for sugarcane, or converted to orchards (mango and coconut appear as `new_crop` labels). A polygon spanning two current plots returns a median of two crops: a mixed signal labelled as one crop.
- **Geometry is too tight for the buffer.** 36.4% of fields are < 0.15 ha, and 25.2% keep zero interior pixels under the −10 m buffer (Task 1.1). A 1–2 m boundary shift is decisive at this scale. In Task 2, edge fields had start/end MAE of 47/52 d vs 32/22 d for ≥ 3 px fields.
- **Area errors flow straight into acreage**, because predicted area = polygon area × label. Fields that are new or re-drawn since the ALU image date have no polygon and are silently missed. This is consistent with Maharashtra's winter predicted area being 4,034 vs 6,285 k ha in the census (AMED Table 2).
- **Mitigation:** tie every prediction to `alu_image_date` and `boundary_conf`, and trigger a boundary refresh when a polygon's interior S2 pixels split into two NDVI trajectories (bimodality or high within-field IQR).

### 4.2 Ground-truth funnel & selection bias

AMED's funnel is 69,723 labels → 48,285 after the ALU join → **32,208** after season detection and the season-length filter (App. C), so **54% are discarded**.

**What survives.** The survivors are points inside clean, correctly drawn polygons with one crisp NDVI season of normal length. The filter removes the hard cases: small or narrow parcels, intercrops, ratoon and long-duration cane, unusual sowing dates, and cloud-gapped monsoon fields.

**Why that biases the metrics.**

- The test set comes from the same filtered pool, so reported precision and recall are **conditional on ALU and Stage 1 both succeeding**. They are an upper bound, while production predicts every field without that filter.
- The bias is not uniform. It hits Kharif and irregular-phenology crops hardest, which is exactly where AMED is weakest.

**How I handled noisy labels in Sangli.** The Sangli CSV labels are Google's own predictions, not ground truth: conf_1 < 0.5 on 35.2%, margin < 0.10 on 16.2%, UNKNOWN_CROP on 29.8%, and 9.1% of labels are outside AMED's 12 crops.

1. Training uses only seasons with `conf_1 ≥ 0.5`, with balanced class weights, and UNKNOWN_CROP is kept as an explicit class instead of being dropped.
2. Validation is spatially disjoint 5-fold CV over 297 cells, with zero field or cell overlap asserted.
3. I report **both views**: 60-day macro-F1 is 0.484 on all labels vs 0.561 on trusted labels. The 8–9 point gap is the size of the selection effect, because the confidence filter is itself a selection toward fields Google finds easy.
4. Stage 1 errors are stratified by size and interior-pixel class so the small-field penalty stays visible.

### 4.3 Metric literacy — "94% winter / 75% monsoon"

These numbers are the **cosine similarity** between *state-level* predicted and census crop-area vectors (AMED Table 2, "OVERALL"). No farm is checked. What the metric can hide:

- **Scale blindness.** Cosine ignores magnitude. Nationally, predicted area is 63.4 vs 72.2 M ha in winter (−12%) and 91.1 vs 113.3 M ha in monsoon (−20%), yet the scores are 0.94 and 0.75. Maharashtra captures only 64% (winter) and 67% (monsoon) of census area at cosine 0.80/0.77.
- **Dominance and cancellation.** Wheat and rice dominate the vector, so minor crops (gram, onion, turmeric) barely move the score. Cotton↔soybean swaps between fields, or commission offsetting omission within a state, are invisible if the totals balance.
- **Wrong timing and wrong reference.** The score uses the latest end-of-season prediction, not the 60-day in-season one. The 2023-24 census has no dates and a different area basis from ALU. Missed fields, double-counted seasons and mis-seasoned sugarcane never show up.

For comparison, my farm-level, spatially held-out macro-F1 is **0.48 at 60 days and 0.57 full-season** (Kharif 0.35 / 0.41). A usable report should include:

- per-class P/R/F1 on held-out labelled fields, stratified by size and season;
- an area-weighted confusion matrix;
- district acreage bias and MAPE with confidence intervals;
- a calibration curve.

### 4.4 EO → financial signal redesign (350–550 GT farms + IMD, MOSDAC, JAXA)

A commodity desk needs **unbiased district acreage with error bars, early in the season, plus a yield-stress anomaly**, not a per-farm label map.

| Layer | Keep from Google | Build differently |
|---|---|---|
| Geometry | ALU polygons as the starting field index; `boundary_conf`, image date | Version polygons by image date; flag a split or merge when interior NDVI turns bimodal; keep tiny fields with the −5 m / no-buffer fallback and a purity weight instead of dropping them |
| Stage 1: seasons | Separate season detection; 5-day grid; S2 NDVI segmentation for annual crops | Crop-aware rules: S1 VH/RVI fills monsoon gaps (71% of > 45-day S2 gaps had ≥ 1 S1 pass); a perennial/ratoon mode for sugarcane, mango and coconut instead of forcing them into seasons |
| Stage 2: crop | S1+S2 fusion (+2.3 macro-F1 at 60 d, +3.6 in Kharif); strict causal 60-day cutoff | Pretrained embeddings or boosted trees with a light head (350–550 farms is too few for a transformer); Google's 820k seasons as confidence-weighted weak labels; calibrated probabilities |
| Ground truth | Spatial-block evaluation | Place farms by active learning (uncertainty × acreage value) across crop × size × agro-zone; hold out ~100; record sowing and harvest dates and crop-cutting yield, not just the crop name |
| Acreage | Field-level area from polygons | No summing of argmax areas. Use probability-weighted area plus a model-assisted survey (difference/regression) estimator calibrated on the GT sample, giving district acreage with confidence intervals |
| Yield stress | S2 indices (NDVI, NDRE, LSWI) and SAR | Anomaly against each field's own 2020–25 baseline, weighted by crop stage; IMD gridded rain and dry spells, MOSDAC INSAT-3D LST, JAXA GSMaP rain and AMSR2 soil moisture; calibrated to district yields and crop-cutting data |
| Operations | Scalable batch inference | Weekly cadence; versioned features; backtests 2020–25 against APMC arrivals and prices; publish only above coverage/confidence thresholds; drift monitoring |

**Bottom line:** keep ALU geometry, S1+S2 fusion and the two-stage design. Treat Google's outputs as priors, not truth. Spend the small GT budget on **statistical calibration rather than model capacity**, so every published acreage and stress number comes with a measured error and a backtest.

---

## 5. Reproducibility

| Item | Value |
|---|---|
| Random seed | 42 everywhere (NumPy, sampling, `StratifiedGroupKFold`, LightGBM `deterministic=True`) |
| CRS | EPSG:32643 (UTM 43N) for all metric operations |
| Satellite collections | `COPERNICUS/S2_SR_HARMONIZED` + `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`; `COPERNICUS/S1_GRD` (IW, VV+VH) |
| Cached feature tables | `outputs/TASK_2_COMPLETE/t2_ndvi_5day.csv.gz`; `outputs/TASK_3_COMPLETE/t3_feature_timeseries_{train,blind}.csv.gz` |
| GEE behaviour | Task 3 starts exports only if the CSVs are missing, then stops with a clear message; re-running after the exports land continues from the cache |
| Run order | Task 1 → Task 2 → Task 3 (Task 4 uses their outputs) |

---

## 6. Limitations & honest caveats

1. **The benchmark is agreement with Google, not truth.** All Stage 1 MAE/IoU values and Stage 2 F1 scores are measured against Google's predicted seasons and labels.
2. **Small fields are under-sampled in Task 2** (28% vs 36.4% of the district), so district-wide Stage 1 error is likely somewhat higher than reported.
3. **Task 2 and Task 3 use different temporal compositing.** Task 2 interpolates individual clear S2 scenes; Task 3 uses 10-day median composites to keep GEE free-tier exports tractable for ~1,800 fields. The blind Stage 1 re-grids those composites to 5 days before applying App. B.
4. **The −20 d start offset and the 0.4 threshold are global.** The per-crop biases in §2.4 show a crop- or season-specific onset rule (or SAR-anchored onset) would do better.
5. **Single relative orbit per field for S1** avoids incidence-angle mixing but halves the SAR revisit in places.
6. **Training on `conf_1 ≥ 0.5` inherits Google's own selection bias** toward easy fields (§4.2). This is why all-label metrics are reported alongside trusted-label ones.
