<p align="center">
  <img src="docs/brand/glucosight-lockup.svg" alt="GlucoSight" width="360">
</p>

<p align="center">
  <b>Post-meal blood glucose forecasting from a smartphone: no CGM required.</b><br>
  A research prototype for Indonesian Type 2 diabetics, built by IRIS (Innovative Research on Intelligent Systems).
</p>

> **Research prototype. Not a medical device.** It does not diagnose, treat or dose anything. Do not use its output for medical decisions.

## What it does

GlucoSight walks a user through a fixed three-step flow and forecasts their blood glucose 60 and 120 minutes after a meal.

| Step | Input | How it works |
|---|---|---|
| **1. Current glucose** | Glucometer entry, a CGM reading, or a **finger PPG scan** (fingertip on the camera lens, flash on) | PPG is scored by a ridge model on 7 handcrafted waveform features. The scan screen shows a range (about ±25 mg/dL), not a point value. |
| **2. Meal** | A **photo**, or manual item-by-item entry | Gemini (`gemini-3.5-flash-lite`) names the dishes. A local character n-gram matcher maps each name to a row in a locally built Indonesian dish table (TKPI 2017). Items below the confidence rule go to manual entry. |
| **3. Forecast** | Steps 1 and 2 plus age, sex, BMI, diabetes status and hour of day | Two LightGBM models, one per horizon (T+60, T+120), each shown with an error band per glucose source. |

```mermaid
flowchart LR
    A[Glucometer / CGM / finger PPG] --> G[Step 1<br/>current glucose g0]
    B[Meal photo / manual items] --> M[Step 2<br/>dishes + macros]
    G --> F[Step 3<br/>LightGBM forecast]
    M --> F
    P[Profile: age, sex, BMI, diabetes, hour] --> F
    F --> R[T+60 and T+120<br/>with error bands]
```

**Target population:** Indonesian Type 2 diabetics (about 19.5 million people, under 7% CGM penetration), with participant recruitment planned in Surabaya.

## What the evidence says

The project reports negative results as negative. A stage claims a gain only if it passes the gate in [ADR 0004](docs/adr/0004-model-level-fusion-plan.md): positive gain over a baseline on held-out *people*, most folds won, a bootstrap CI that excludes zero, and a permutation control. A stage that fails is still served, labelled honestly, and shown with its error.

| Stage | Result | Gate |
|---|---|---|
| Forecast, CGM `g0`, T+60 | MAE 28.78 vs 31.68 mg/dL for the B2 baseline (+2.90, 95% CI [1.36, 4.42]) | Pass |
| Forecast, CGM `g0`, T+120 | MAE 28.49 vs 32.05 mg/dL (+3.56, CI [1.62, 5.51]) | Pass |
| Forecast, PPG `g0` (simulated), T+60 / T+120 | CI includes zero for both horizons | **Fail** |
| PPG glucose estimate | Held-out MAE 14.69 vs 14.55 for predicting the mean; it barely tracks glucose (r = 0.045) | **Fail** ([ADR 0005](docs/adr/0005-ppg-option-serves-a-real-glucose-estimate.md)) |
| Photo dish ID, held-out | Coverage 61.5%, 85.6% correct when accepted, 8.8% false match | Coverage vs accuracy trade-off, by design |

There is **no end-to-end accuracy number**, and nothing here claims Clarke Error Grid zone A above 70%. Forecasts are cross-validated by participant on CGMacros (45 people), not on a prospective Indonesian cohort. Read [`docs/METRICS.md`](docs/METRICS.md) before quoting any figure: it records, for every number, whether a committed file and command reproduce it.

## Quick start

**Prerequisites:** Python 3.12, Node.js, MariaDB/MySQL (XAMPP works), and a Gemini API key. The trained models and the dish table are **gitignored** and must be put in place first (see [Data and licensing](#data-and-licensing)). A missing artefact makes the dependent endpoint return `503`; it never falls back to something else.

```bash
# Backend, from the repo root: http://127.0.0.1:8000
pip install -r integration/requirements.txt
python -m integration.db.init_db          # creates the `glucosight` database; safe to re-run
python -m uvicorn integration.api:app --reload

# Frontend, second terminal (Vite proxies the API to :8000)
cd frontend
npm install
npm run dev                               # desktop browser
npm run dev:phone                         # phone on the same LAN: HTTPS, needed for the camera
```

Put the Gemini key in `cv/experiments/vlm_vs_mobilenet/GEMINI_API_KEY.env` (gitignored). `GET /health` shows which models and which dish-table build are being served.

Full backend notes, database settings, the dish-table build and the Heroku deploy are in [`integration/README.md`](integration/README.md).

### Tests

```bash
pip install -r integration/requirements.txt
python -m pytest integration/tests utils/tests    # backend and shared utilities
python -m pytest rppg/tests forecasting/tests cv/tests

cd frontend
npx playwright install chromium webkit            # once
npm run test:ui                                   # layout at phone/tablet/desktop widths, API mocked
```

## Repository layout

```
integration/      FastAPI backend: stages/ (glucose, meal, forecast), dishes/ (matcher), db/, contract.py
frontend/         Vite + React + TypeScript app, including the PPG capture module (src/ppg.ts)
rppg/             Contact PPG track: features, ridge model, PPG_Dataset and BUT PPG validation
cv/               Food recognition track: MobileNetV2 comparison model, dish-ID experiments
nlp/              IndoBERT research track (free-text path retired from serving in v2)
forecasting/      LightGBM forecasters, CGMacros pipeline, committed trial results
utils/            Clarke Error Grid and shared helpers
paper/            Manuscript sources, numbers check and build script
docs/             Specs, interface contract, ADRs, protocol, review findings, brand
agents/           Per-track agent context (see AGENTS.md)
```

The optical track was previously called "rPPG". It is **contact PPG** (finger on the lens), a different modality from remote PPG. The `rppg/` directory name is kept so paths do not break.

## Documentation

Read in this order:

| Document | What it settles |
|---|---|
| [`CLAUDE.md`](CLAUDE.md) | Project scope and the shared rules |
| [`docs/SPEC_V2_PIPELINE.md`](docs/SPEC_V2_PIPELINE.md) | The v2 pipeline: fixed flow, served models, evidence |
| [`docs/interface/INTERFACE_CONTRACT_v2.md`](docs/interface/INTERFACE_CONTRACT_v2.md) | Stage schema and HTTP API (authoritative) |
| [`docs/EVALUATION_PLAN.md`](docs/EVALUATION_PLAN.md) | Which numbers the paper reports |
| [`docs/METRICS.md`](docs/METRICS.md) | Every number, and whether it is real |
| [`docs/protocol/DATA_COLLECTION_PROTOCOL.md`](docs/protocol/DATA_COLLECTION_PROTOCOL.md) | Meal timing, camera capture, ethics, retention |
| [`docs/REVIEW_FINDINGS.md`](docs/REVIEW_FINDINGS.md) | Architecture review findings (C1 to C7, H1 to H9, M1 to M7) |
| [`docs/adr/`](docs/adr) | Architecture decision records |
| [`GLOSSARY.md`](GLOSSARY.md) | Project terms |

### Four rules that silently ruin results

Each of these gives a clean run and a good-looking number while the model learns nothing.

1. **Causality (C2).** No reading at or after `t0` may enter `glucose_history`. Filter first, interpolate second.
2. **Baselines (C3).** Zone A is ±20% of reference, so a constant predictor can reach 50 to 70% on a T2D cohort. No result counts without the B0/B1/B2 baselines in the same table.
3. **Grouped splits (C4).** Split by participant. The effective sample size is the number of held-out people, not meals.
4. **Timing (C1).** T=0 is the first bite, logged to the second.

## Data and licensing

This repository is **public**. Human-subjects data and licensed tables are never committed.

- **Gitignored:** the PPG glucose set and BUT PPG under `rppg/PPG_Dataset/`, raw `data/`, trained model weights, API keys and the dish table.
- **TKPI 2017 has no open licence.** Git holds only the parser, aliases, recipes and class mapping. The dish table is built locally:

  ```bash
  python -m integration.dishes.build --tkpi-pdf /path/to/TKPI-2017.pdf --out data/dish_table/dish_table.csv
  ```

- **Photos are never stored.** History keeps dish names and macros only.
- **Datasets used:** CGMacros (forecaster training), BUT PPG (CC-BY 4.0), and the provided 23-subject PPG glucose set.
- **No licence file yet.** Until one is added, all rights are reserved by the authors; third-party datasets keep their own terms.

## Branches

`main` receives merges only after review. Track work lives on `{track}/dev` and `{track}/experiment-{name}` branches. Evidence branches (`wayfinder/*`, `prototype/dish-gate`, `research/*`) hold the trials behind the numbers above and are never merged. `ui/mobile-first-refinement` is the current frontend line.

## Team

IRIS (Innovative Research on Intelligent Systems), [Irisearch-org](https://github.com/Irisearch-org). Four sub-teams (contact PPG, CV, NLP, forecasting) merge at a PM-owned integration layer.
