## Stroke Risk Prediction (Streamlit)

### Problem Statement
Stroke is a leading cause of death and disability. Early risk screening helps clinicians and patients take preventive action. The goal is to build a lightweight web app that predicts whether a user is at high or low risk of stroke from basic demographic and health inputs.

### Solution (Artificial Neural Network)
- Inputs are preprocessed with a `ColumnTransformer` (standard scaling for numeric features, one‑hot encoding for categorical). The trained preprocessor is saved as `preprocessor.pkl` and reused at inference.
- A TensorFlow/Keras ANN consumes the 22‑feature preprocessed vector and outputs a single sigmoid probability. The app thresholds the score to display a clear High/Low risk result.

### Project Structure
```
Stroke_Prediction/
├── app.py                       # Streamlit one‑page prediction app
├── preprocessor.pkl             # Saved sklearn ColumnTransformer
├── requirements.txt             # Python dependencies
├── README.md
├── stroke prediction.jpg        # Header image (optional)
├── Model/
│   └── stroke_prediction_model.h5   # Trained Keras model
├── Data/                        # (Optional) original dataset
└── Notebook/
    └── Stroke_Prediction.ipynb  # Training & experimentation
```

### How to Run
1) Create and activate a virtual environment (Windows example):
```bash
python -m venv my_venv
my_venv\Scripts\activate
```

2) Install dependencies:
```bash
pip install -r requirements.txt
```

3) Launch the app:
```bash
streamlit run app.py
```

4) Open the shown local URL (default `http://localhost:8501`). If you use a different port:
```bash
streamlit run app.py --server.port 8502
```

Notes
- Ensure `Model/stroke_prediction_model.h5` and `preprocessor.pkl` exist before running.
- For Streamlit dark theme, create `.streamlit/config.toml` with `base = "dark"`.

Disclaimer: This app is for educational/research purposes only and is not a medical device.