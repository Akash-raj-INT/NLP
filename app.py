import streamlit as st
import pandas as pd
import string
from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.naive_bayes import MultinomialNB


def preprocess(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = ''.join(ch for ch in text if ch.isascii())
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ''.join(ch for ch in text if not ch.isdigit())
    tokens = text.split()
    tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    return ' '.join(tokens)


@st.cache_data
def load_data(path: str = 'train.txt'):
    df = pd.read_csv(path, sep=';', header=None, names=['text', 'emotion'])
    df['text'] = df['text'].astype(str).apply(preprocess)
    # map emotions to numeric labels
    mapping = {e: i for i, e in enumerate(df['emotion'].unique())}
    df['label'] = df['emotion'].map(mapping)
    return df, mapping


MODEL_FILE = Path('model.joblib')
VECT_FILE = Path('vect.joblib')


@st.cache_resource
def get_vectorizer_and_model(df):
    if VECT_FILE.exists() and MODEL_FILE.exists():
        vect = joblib.load(VECT_FILE)
        model = joblib.load(MODEL_FILE)
        return vect, model

    vect = TfidfVectorizer()
    X = vect.fit_transform(df['text'])
    y = df['label']
    model = MultinomialNB()
    model.fit(X, y)
    try:
        joblib.dump(vect, VECT_FILE)
        joblib.dump(model, MODEL_FILE)
    except Exception:
        pass
    return vect, model


def main():
    st.title('Emotion Classification (Streamlit)')
    st.markdown('A small demo app that trains a simple classifier on startup from `train.txt`.')

    with st.expander('Dataset sample'):
        df, mapping = load_data()
        st.dataframe(df.head())

    vect, model = get_vectorizer_and_model(df)
    inv_map = {v: k for k, v in mapping.items()}

    st.subheader('Predict emotion from text')
    user_text = st.text_area('Enter text', value='I am so happy and excited today!')

    if st.button('Predict'):
        proc = preprocess(user_text)
        X = vect.transform([proc])
        pred = model.predict(X)[0]
        probs = model.predict_proba(X)[0]
        st.markdown(f'**Prediction:** {inv_map[pred]}')
        st.markdown('**Class probabilities:**')
        for idx, p in enumerate(probs):
            st.write(f'{inv_map[idx]}: {p:.3f}')

    st.sidebar.header('Options')
    if st.sidebar.button('Retrain model'):
        try:
            if VECT_FILE.exists():
                VECT_FILE.unlink()
            if MODEL_FILE.exists():
                MODEL_FILE.unlink()
        except Exception:
            pass
        st.cache_resource.clear()
        st.cache_data.clear()
        st.experimental_rerun()


if __name__ == '__main__':
    main()
