import os
import re
import joblib
import pandas as pd
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


MODEL_PATH = os.path.join("artifacts", "sentiment_model.joblib")

app = FastAPI(
    title="Sentiment Analysis API",
    description="Predicts sentiment from review text using a trained NLP pipeline.",
    version="1.0.0",
)

model = None
stemmer = PorterStemmer()
CUSTOM_STOPWORDS_TO_KEEP = {"not", "no", "nor"}


class SentimentInput(BaseModel):
    text: str = Field(..., min_length=1, description="Input review text for sentiment prediction")


def ensure_nltk_resources():
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")


def build_stopwords():
    stop_words = set(stopwords.words("english"))
    stop_words = stop_words - CUSTOM_STOPWORDS_TO_KEEP
    return stop_words


def clean_text(text: str, stop_words: set) -> str:
    if pd.isna(text):
        return ""

    text = BeautifulSoup(str(text), "html.parser").get_text()
    text = text.lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)

    tokens = text.split()
    tokens = [
        stemmer.stem(word)
        for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    return " ".join(tokens)


@app.on_event("startup")
def load_model():
    global model
    ensure_nltk_resources()

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            f"Run train_nlp.py first."
        )

    model = joblib.load(MODEL_PATH)


@app.get("/")
def home():
    return {
        "message": "Sentiment Analysis API is running.",
        "docs": "/docs"
    }


@app.post("/predict")
def predict_sentiment(data: SentimentInput):
    try:
        user_text = data.text.strip()

        if not user_text:
            raise HTTPException(status_code=400, detail="Input text cannot be empty.")

        stop_words = build_stopwords()
        cleaned_text = clean_text(user_text, stop_words)

        if not cleaned_text:
            raise HTTPException(
                status_code=400,
                detail="Input text became empty after preprocessing. Please enter more meaningful text."
            )

        input_series = pd.Series([cleaned_text])

        prediction = model.predict(input_series)[0]

        response = {
            "input_text": user_text,
            "cleaned_text": cleaned_text,
            "prediction": int(prediction),
            "prediction_label": "Positive" if int(prediction) == 1 else "Negative"
        }

        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(input_series)[0][1]
            response["positive_probability"] = round(float(prob), 4)

        return response

    except HTTPException as http_err:
        raise http_err
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))