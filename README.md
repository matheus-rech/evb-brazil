# EVB Prognosis — 1-Year Mortality Risk Calculator

A clinical decision support tool for predicting 1-year mortality in cirrhotic patients following esophageal variceal bleeding (EVB). Built with a calibrated Random Forest ensemble (AUC 0.915) trained on a Brazilian cohort.

> **For research use only.** Not intended for direct clinical decision-making without physician oversight.

## Live Demo

| Interface | URL |
|-----------|-----|
| Desktop (Gradio) | [mmrech-evb-br.hf.space](https://mmrech-evb-br.hf.space) |
| Mobile HTML | [mmrech-evb-br.hf.space/mobile](https://mmrech-evb-br.hf.space/mobile) |
| Mirror | [mmrech-evb-brazil.hf.space](https://mmrech-evb-brazil.hf.space) |

## Architecture

```
evb-brazil/
├── app.py                  ← Gradio + FastAPI application
├── requirements.txt        ← Python dependencies
├── models/
│   ├── rf_fold_0..4.onnx   ← 5-fold ONNX Random Forest models
│   ├── calibrated_random_forest_model_updated_v1.1.joblib
│   ├── random_forest_pipeline.joblib
│   ├── preprocessor_v1.0.joblib
│   └── isotonic_calibration.json
└── static/
    ├── index.html           ← Landing page (device detection)
    └── evb_prognosis_mobile.html   ← Mobile-optimized calculator
```

## Features

### Prediction Engine

- **5-fold ONNX ensemble** with isotonic calibration for well-calibrated probability estimates
- **34 clinical features**: demographics, lab values, medications, endoscopic findings
- **Traditional scores**: MELD, MELD-Na, Child-Pugh, ALBI computed alongside ML prediction
- **Individual risk estimates** are point estimates. No validated patient-specific confidence interval is available. Confidence intervals for validation AUC describe model discrimination across a cohort.

### Explainability

- **Global SHAP** — Mean |SHAP| across representative patient profiles showing which features matter most overall
- **Patient-specific SHAP** — Per-prediction waterfall chart showing how each feature pushes the risk up or down
- **Partial Dependence Plots (PDP)** — Interactive curves showing how each numeric feature affects mortality probability

### Interfaces

- **Gradio Desktop UI** — Tabbed interface with glassmorphism dark theme, clinical scenario presets, and a classic theme toggle
- **Mobile HTML** — Lightweight standalone page with touch-optimized sliders, SHAP visualizations, and interactive PDP charts
- **Landing Page** — Automatic device detection redirecting to the appropriate interface

### JSON API

Programmatic endpoints for external consumers:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/global-shap` | GET | Top 20 features by mean SHAP importance |
| `/api/pdp` | GET | List of available features for PDP |
| `/api/pdp/{feature}` | GET | PDP curve data (30 grid points) for a specific feature |

## Model Details

| Property | Value |
|----------|-------|
| Algorithm | Calibrated Random Forest (CalibratedClassifierCV) |
| Folds | 5-fold cross-validation |
| Calibration | Isotonic regression |
| AUC | 0.915 |
| Features | 34 (16 numeric, 18 categorical) |
| Training cohort | Brazilian cirrhotic patients with EVB |
| Outcome | 1-year all-cause mortality |

### Input Features

**Numeric:** Age, Albumin, Total Bilirubin, Direct Bilirubin, INR, Creatinine, Platelets, AST, ALT, Hemoglobin, Hematocrit, Leukocytes, Sodium, Potassium, Terlipressin Dose, Time to Endoscopy

**Categorical:** Sex, Race, Etiology of Cirrhosis, Hepatorenal Syndrome, Omeprazole, Spironolactone, Furosemide, Propranolol, Dialysis, Portal Vein Thrombosis, Ascites, HCC, Varices, Red Wale Marks, Rupture Point, Active Bleeding, Endoscopic Therapy, Rebleeding

## Local Development

### Prerequisites

- Python 3.10+
- Git LFS (for model files)

### Setup

```bash
git clone https://github.com/matheus-rech/evb-brazil.git
cd evb-brazil
git lfs pull
pip install -r requirements.txt
python app.py
```

The app starts on `http://localhost:7860` by default.

### Running Tests

```bash
# Test the prediction endpoint
curl -X POST http://localhost:7860/call/predict_patient_outcome \
  -H "Content-Type: application/json" \
  -d '{"data": [50, "Male", "White", "Alcohol", "No", "No", "Yes", "Yes", "No", "No", "No", "Yes", "No", 3.5, 2.0, 0.5, 1.2, 1.0, 150, 35, 25, 13, 40, 6, 140, 4, "Yes", "No", "No", "No", "Banding", 2, 12, "No"]}'

# Test PDP API
curl http://localhost:7860/api/pdp/albumin

# Test Global SHAP API
curl http://localhost:7860/api/global-shap
```

## Deployment to HuggingFace Spaces

The HF Space uses flat file paths (no subdirectories). To deploy:

1. Copy all model files from `models/` to the Space root
2. Copy all HTML files from `static/` to the Space root
3. Use the original `app.py` from the HF Space (with flat paths) or adjust paths

```bash
# Clone the HF Space
git clone https://USER:TOKEN@huggingface.co/spaces/mmrech/evb-br

# Copy files (flatten structure for HF)
cp models/* evb-br/
cp static/* evb-br/
# Use the HF-compatible app.py (flat paths)

cd evb-br && git add -A && git commit -m "Update" && git push
```

## Related Projects

- **[evb-prognosis](https://github.com/matheus-rech/evb-prognosis)** — Expo React Native mobile app with on-device inference and live model verification
- **[mmrech/evb-br](https://huggingface.co/spaces/mmrech/evb-br)** — Primary HuggingFace Space
- **[mmrech/evb-brazil](https://huggingface.co/spaces/mmrech/evb-brazil)** — Mirror HuggingFace Space

## License

This project is licensed under the BigScience OpenRAIL-M License. See the HuggingFace Space for full terms.
