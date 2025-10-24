# Smartwatch Price Prediction — Streamlit App

This folder contains a small Streamlit app (`app.py`) that loads a scikit-learn-compatible model saved as a `.pkl` file and lets you run predictions on CSV input.

Files added:
- `app.py` — Streamlit app. It will look for `.pkl` files in the same folder and also allow uploading a model.
- `requirements.txt` — packages required to run the app.

Quick start (Windows PowerShell):

1. Create and activate a virtual environment (recommended):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the Streamlit app (from this folder):

```powershell
streamlit run app.py
```

Usage notes:
- The app will try to load `best_smartwatch_price_model.pkl` if present. You can also select another `.pkl` file in the folder or upload one.
- Provide an input CSV with the same features the model expects. You may upload a CSV or paste CSV text into the app.
- If the input CSV contains a target column such as `Price (USD)` it will be dropped before predicting.
- Predictions are displayed and can be downloaded as `predictions.csv`.

If you want, I can:
- add a small example input CSV with the exact feature columns the model expects (I can try to inspect the saved model to infer feature names),
- or modify the app to provide per-feature input widgets (sliders/text inputs) if there are only a handful of features.
