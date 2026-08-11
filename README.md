# Emotion Classification Streamlit App 

# Live: https://akash-raj-int-nlp-app-upload-local-files-btoply.streamlit.app/

## Overview
A small demo project that trains a TF‑IDF + Multinomial Naive Bayes classifier to predict emotions from short texts, and exposes a simple Streamlit web UI for interactive prediction.

## Files
- `app.py`: Streamlit app (data loading, preprocessing, training/loading model, prediction UI).
- `train.txt`: Semicolon-separated dataset lines in the format `text;emotion`.
- `model.joblib`, `vect.joblib`: Saved model and vectorizer artifacts (created by the app when trained).
- `requirements.txt`: Python dependencies.
- `finalproject.ipynb`: Notebook copy for analysis or experimentation.

## Requirements
Install dependencies with:

```bash
pip install -r requirements.txt
```

Minimum dependencies: `streamlit`, `scikit-learn`, `pandas`, `numpy`, `joblib`.

## How it works (brief)
- The app preprocesses text (lowercase, remove non-ascii, punctuation, digits, remove stopwords).
- `train.txt` is read (separator `;`) and labels are mapped to numeric IDs.
- If `vect.joblib` and `model.joblib` exist, the app loads them; otherwise it fits a `TfidfVectorizer` and trains a `MultinomialNB` classifier and saves the artifacts.
- The UI allows entering text, pressing `Predict`, and viewing the predicted emotion and class probabilities.

## Run locally
From the project root run:

```bash
streamlit run app.py
```

Then open the Local URL printed by Streamlit (e.g., `http://localhost:8501`).

To retrain from the UI: open the app sidebar and click `Retrain model` — this deletes the saved artifacts, clears Streamlit caches, and retrains from `train.txt`.

## Data format
Each line in `train.txt` is `text;emotion`. Example:

```
i didnt feel humiliated;sadness
```

Labels observed in the dataset include `joy`, `sadness`, `anger`, `fear`, `love`, `surprise`, etc.

## Notes & suggestions
- The label mapping is generated at runtime; to ensure consistent labels across sessions, persist the mapping to disk (e.g., JSON) when saving the model.
- Add a train/test split and report evaluation metrics (accuracy, F1) before deploying.
- Consider richer preprocessing (lemmatization) and handling class imbalance if present.
- Add input validation and better UX (top‑k predictions, confidence threshold).

## Next steps
- Option A: Save label mapping when persisting artifacts.
- Option B: Add validation split and show metrics in the UI.
- Option C: Containerize with a Dockerfile for consistent deployment.

## License & Contact
- This project is a demo; add a LICENSE file if you intend to publish.
- For changes: edit `app.py` or `train.txt` and restart the app.
