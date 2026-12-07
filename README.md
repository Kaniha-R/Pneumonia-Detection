# PneumoVision AI — Chest X-Ray Pneumonia Detection Web Application

Full-stack deep learning web application for **Pneumonia Detection from Chest X-Rays** powered by **PyTorch CNN**, **Grad-CAM visual explainability**, **FastAPI**, and **SQLite**.

## Features

- **4-Block PyTorch 2D CNN (`PneumoCNN`)**: Classifies posteroanterior (PA) chest radiographs into **Normal**, **Bacterial Pneumonia**, and **Viral Pneumonia** (`app/model.py`).
- **Real Backward-Pass Grad-CAM**: Computes class-specific gradients on `block4` to render an anatomically aligned Jet heatmap over pulmonary opacities, plus 3 intermediate Conv2D feature map visualizations.
- **Radiomic Lung Opacity Biomarkers**: Quantifies right lung opacity, left lung opacity, and bilateral asymmetry percentage.
- **Interactive Detection Studio (`index.html` + `static/app.js`)**:
  - Drag-and-drop upload, file picker, camera capture, and 6 verified test specimens (`static/samples/`).
  - Grad-CAM overlay toggle, opacity slider, polarity invert filter, and downloadable clinical screening report (`.txt`).
- **SQLite Session Analytics Dashboard (`app/database.py`)**: Persists scan history, KPIs, and full scan snapshots (including uploaded X-rays and Grad-CAMs) so any historical scan can be re-inspected.
- **Live Validation Telemetry**: Displays validation accuracy, parameter count, per-class Precision/Recall/F1, and 3×3 confusion matrix from `models/metrics.json`.

## Project Structure

```text
├── app/
│   ├── __init__.py
│   ├── database.py      # SQLite repository for scan history & contact messages
│   ├── main.py          # FastAPI routes & static asset serving
│   ├── model.py         # PyTorch PneumoCNN, Grad-CAM, feature maps & radiomics
│   └── synth_xray.py    # Chest radiograph generator & verified specimen manager
├── models/
│   ├── pneumo_cnn.pt    # Trained PyTorch CNN weights
│   └── metrics.json     # Validation metrics & confusion matrix
├── static/
│   ├── app.js           # Frontend API controller
│   └── samples/         # 6 verified chest X-ray sample PNGs
├── tests/
│   └── test_app.py      # Automated FastAPI + CNN integration tests
├── index.html           # Web application UI
├── train_model.py       # CNN training & evaluation script
└── requirements.txt
```

## Quick Start

1. **Install dependencies** (Python 3.12+ recommended):
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Retrain the CNN model**:
   - By default, `train_model.py` trains `PneumoCNN` on a balanced 900-scan PA chest radiograph corpus and saves `models/pneumo_cnn.pt` + `models/metrics.json`.
   - To train on the **Kaggle Chest X-Ray Pneumonia Dataset**, extract it to `data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}` and run:
     ```bash
     python train_model.py
     ```

3. **Run the web application**:
   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

4. **Run tests**:
   ```bash
   python -m unittest discover -s tests -v
   ```
