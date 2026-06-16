# NAP Hospital AI Diagnostic System

Simple Streamlit app that predicts breast tumor malignancy using a Random Forest model.

Project files
- [create_model.py](create_model.py) — trains the model and saves artifacts (`breast_cancer_model.pkl`, `scaler.pkl`). Creates [`model`](create_model.py) and [`scaler`](create_model.py).
- [app.py](app.py) — Streamlit app that loads artifacts (`breast_cancer_model.pkl`, `scaler.pkl`) via [`model`](app.py) and [`scaler`](app.py), collects inputs, shows results, and exports a PDF report.
- [requirements.txt](requirements.txt) — Python dependencies.

Quick start
1. Install dependencies:
```sh
pip install -r requirements.txt
```
2. Create the ML artifacts:
```sh
python create_model.py
```
This produces `breast_cancer_model.pkl` and `scaler.pkl` in the project folder.

3. Run the Streamlit app:
```sh
streamlit run app.py
```

Notes
- `logo.png` is optional (app will run without it).
- `create_model.py` saves model/scaler as `.pkl` files; [app.py](app.py) loads them before use.
- Generated files: `breast_cancer_model.pkl`, `scaler.pkl`, and any downloaded PDFs.