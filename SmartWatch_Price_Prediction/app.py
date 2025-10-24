import os
import io
import pickle
from typing import Optional

import pandas as pd
import streamlit as st


@st.cache_resource
def load_model(path: str):
    """Try joblib first, then pickle to load model file."""
    try:
        # lazy import to avoid adding joblib to requirements explicitly
        import joblib

        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


def try_format_price(x):
    try:
        return f"${float(x):,.2f}"
    except Exception:
        return x


def main():
    st.set_page_config(page_title="Smartwatch Price Predictor", layout="wide")
    st.title("Smartwatch Price — Predict with your model")

    col1, col2 = st.columns([2, 1])

    # find pkl files in the current directory
    pkl_files = [f for f in os.listdir('.') if f.lower().endswith('.pkl')]
    default_model = "best_smartwatch_price_model.pkl" if "best_smartwatch_price_model.pkl" in pkl_files else (pkl_files[0] if pkl_files else None)

    with col2:
        st.header("Model")
        model_choice = st.selectbox("Select model file (.pkl)", options=(pkl_files + ["Upload a model file..."]) if pkl_files else ["Upload a model file..."], index=0 if default_model else 0)
        uploaded_model = None
        if model_choice == "Upload a model file...":
            uploaded_model = st.file_uploader("Upload a .pkl model", type=["pkl"])

    model = None
    model_path = None
    try:
        if uploaded_model is not None:
            # save temp to disk and load
            model_bytes = uploaded_model.read()
            model_path = "uploaded_model.pkl"
            with open(model_path, "wb") as f:
                f.write(model_bytes)
            model = load_model(model_path)
        else:
            if model_choice and model_choice != "Upload a model file...":
                model_path = model_choice
                model = load_model(model_path)
    except Exception as e:
        st.error(f"Failed to load model: {e}")

    st.markdown("---")

    st.header("Input data")
    st.write("Provide a CSV with the same feature columns the model expects. You can upload a file or paste CSV text.")

    uploaded_csv = st.file_uploader("Upload input CSV", type=["csv"] , key="csv_input")
    csv_text = st.text_area("Or paste CSV here (include header) — leave empty if uploading a file", height=150)

    df: Optional[pd.DataFrame] = None
    if uploaded_csv is not None:
        try:
            df = pd.read_csv(uploaded_csv)
        except Exception as e:
            st.error(f"Could not read uploaded CSV: {e}")
    elif csv_text:
        try:
            df = pd.read_csv(io.StringIO(csv_text))
        except Exception as e:
            st.error(f"Could not parse pasted CSV: {e}")

    if df is None:
        st.info("No input data yet. Upload a CSV or paste CSV text to enable predictions.")
        st.stop()

    st.subheader("Preview input")
    st.dataframe(df.head())

    if model is None:
        st.warning("No model loaded yet. Select or upload a .pkl model to run predictions.")
        st.stop()

    # Try to infer expected features from model if possible
    expected = None
    if hasattr(model, 'feature_names_in_'):
        expected = list(model.feature_names_in_)
    elif hasattr(model, 'get_booster'):
        # xgboost / lightgbm fallback not exhaustive
        try:
            expected = list(df.columns)
        except Exception:
            expected = None

    if expected:
        st.sidebar.subheader("Model info")
        st.sidebar.write(f"Model class: {model.__class__.__name__}")
        st.sidebar.write("Expected features (sample):")
        st.sidebar.write(expected[:20])

    # Prepare X for prediction: assume df already contains the same columns
    X = df.copy()
    # Drop any target column that might be present
    for name in ['Price (USD)', 'Price', 'price', 'Target']:
        if name in X.columns:
            X = X.drop(columns=[name])

    predict_button = st.button("Run predictions")
    if predict_button:
        try:
            # If the model provides expected feature names, attempt to align inputs.
            # Many models were trained after one-hot encoding; we'll create dummies for
            # object columns and then select/align to the model's expected features.
            X_for_pred = X.copy()
            if expected:
                # Expand categorical/text columns into dummies
                for col in list(X_for_pred.columns):
                    if X_for_pred[col].dtype == 'object' or X_for_pred[col].dtype.name == 'category':
                        try:
                            dummies = pd.get_dummies(X_for_pred[col], prefix=col)
                            X_for_pred = pd.concat([X_for_pred.drop(columns=[col]), dummies], axis=1)
                        except Exception:
                            # if get_dummies fails for some reason, drop the column
                            X_for_pred = X_for_pred.drop(columns=[col])

                # Ensure all expected features exist; add missing with zeros
                for feat in expected:
                    if feat not in X_for_pred.columns:
                        X_for_pred[feat] = 0

                # Select only expected features and coerce to numeric
                X_for_pred = X_for_pred[expected].copy()
                X_for_pred = X_for_pred.apply(pd.to_numeric, errors='coerce').fillna(0)
            else:
                # No expected feature list: coerce all columns to numeric where possible
                X_for_pred = X_for_pred.apply(pd.to_numeric, errors='coerce').fillna(0)

            preds = model.predict(X_for_pred)
            out = df.copy()
            out['prediction'] = preds
            # try formatting numeric predictions
            try:
                out['prediction_formatted'] = out['prediction'].apply(try_format_price)
            except Exception:
                out['prediction_formatted'] = out['prediction']

            st.success("Predictions generated")
            st.dataframe(out.head(50))

            # Download button
            csv_bytes = out.to_csv(index=False).encode('utf-8')
            st.download_button("Download predictions CSV", data=csv_bytes, file_name="predictions.csv", mime='text/csv')
        except Exception as e:
            st.error(f"Prediction failed: {e}")


if __name__ == '__main__':
    main()
