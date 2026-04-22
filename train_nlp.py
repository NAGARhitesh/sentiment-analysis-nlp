import os
import re
import json
import warnings
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from bs4 import BeautifulSoup

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    ConfusionMatrixDisplay,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

warnings.filterwarnings("ignore")


# =========================
# CONFIG
# =========================
DATA_PATH = "text_data_NLP.csv"
MODEL_DIR = "artifacts"
TEXT_COLUMN = "ReviewText"
TARGET_COLUMN = "Score"
RANDOM_STATE = 42
TEST_SIZE = 0.30

# Keep "not", "no", "nor" because they are important for sentiment
CUSTOM_STOPWORDS_TO_KEEP = {"not", "no", "nor"}


# =========================
# NLTK DOWNLOADS
# =========================
def ensure_nltk_resources() -> None:
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")


# =========================
# TEXT CLEANING
# =========================
def build_stopwords() -> set:
    stop_words = set(stopwords.words("english"))
    stop_words = stop_words - CUSTOM_STOPWORDS_TO_KEEP
    return stop_words


STEMMER = PorterStemmer()


def clean_text(text: str, stop_words: set) -> str:
    if pd.isna(text):
        return ""

    # Remove HTML
    text = BeautifulSoup(str(text), "html.parser").get_text()

    # Lowercase
    text = text.lower()

    # Keep only alphabets
    text = re.sub(r"[^a-zA-Z]", " ", text)

    # Tokenize
    tokens = text.split()

    # Remove stopwords + stemming
    tokens = [
        STEMMER.stem(word)
        for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    return " ".join(tokens)


# =========================
# DATA LOADING
# =========================
def load_data(file_path: str) -> pd.DataFrame:
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset not found at: {file_path}\n"
            f"Please place 'Reviews.csv' in the same folder as this script."
        )
    return pd.read_csv(file_path)


def basic_data_report(df: pd.DataFrame) -> None:
    print("\n" + "=" * 80)
    print("DATASET OVERVIEW")
    print("=" * 80)
    print(f"Shape: {df.shape}")

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nTarget Distribution (raw Score):")
    if TARGET_COLUMN in df.columns:
        print(df[TARGET_COLUMN].value_counts(dropna=False).sort_index())


# =========================
# TARGET CREATION
# =========================
def prepare_binary_sentiment_dataset(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = [TEXT_COLUMN, TARGET_COLUMN]
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Keep only needed columns
    df = df[[TEXT_COLUMN, TARGET_COLUMN]].copy()

    # Drop missing rows
    df = df.dropna(subset=[TEXT_COLUMN, TARGET_COLUMN])

    # Remove neutral reviews (Score == 3)
    df = df[df[TARGET_COLUMN] != 3]

    # Map sentiment
    # Score < 3 => 0 (negative)
    # Score > 3 => 1 (positive)
    df["sentiment"] = df[TARGET_COLUMN].apply(lambda x: 1 if x > 3 else 0)

    return df


def preprocess_text_column(df: pd.DataFrame) -> pd.DataFrame:
    stop_words = build_stopwords()

    print("\nCleaning text data... This may take a bit depending on dataset size.")
    df["clean_text"] = df[TEXT_COLUMN].apply(lambda x: clean_text(x, stop_words))

    # Remove rows that became empty after cleaning
    df = df[df["clean_text"].str.strip() != ""]

    return df


# =========================
# TRAIN / TEST SPLIT
# =========================
def split_data(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    X = df["clean_text"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print("\nTrain shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    print("\nTrain class ratio:")
    print(y_train.value_counts(normalize=True))

    print("\nTest class ratio:")
    print(y_test.value_counts(normalize=True))

    return X_train, X_test, y_train, y_test


# =========================
# MODEL BUILDERS
# =========================
def build_models() -> Dict[str, Pipeline]:
    models = {
        "MultinomialNB": Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=5000,
                        ngram_range=(1, 2),
                        min_df=5,
                    ),
                ),
                ("model", MultinomialNB()),
            ]
        ),
        "LogisticRegression": Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=5000,
                        ngram_range=(1, 2),
                        min_df=5,
                    ),
                ),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "LinearSVC": Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=5000,
                        ngram_range=(1, 2),
                        min_df=5,
                    ),
                ),
                (
                    "model",
                    LinearSVC(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        dual=False
                    ),
                ),
            ]
        ),
    }
    return models


# =========================
# METRICS / EVALUATION
# =========================
def predict_with_scores(
    model: Pipeline,
    X_test: pd.Series,
) -> Tuple[np.ndarray, np.ndarray]:
    y_pred = model.predict(X_test)

    # For AUC we need scores/probabilities
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        raw_scores = model.decision_function(X_test)
        # convert to 0-1 style range for convenience if needed
        y_score = raw_scores
    else:
        y_score = y_pred

    return y_pred, y_score


def evaluate_model(
    model: Pipeline,
    X_test: pd.Series,
    y_test: pd.Series,
    model_name: str,
) -> Dict[str, float]:
    y_pred, y_score = predict_with_scores(model, X_test)

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
    }

    try:
        metrics["ROC_AUC"] = roc_auc_score(y_test, y_score)
    except Exception:
        metrics["ROC_AUC"] = np.nan

    print("\n" + "=" * 80)
    print(f"{model_name} EVALUATION")
    print("=" * 80)
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    if not np.isnan(metrics["ROC_AUC"]):
        print(f"ROC-AUC: {metrics['ROC_AUC']:.4f}")

    return metrics


def compare_baseline_models(
    models: Dict[str, Pipeline],
    X_train: pd.Series,
    y_train: pd.Series,
    X_test: pd.Series,
    y_test: pd.Series,
) -> pd.DataFrame:
    rows = []

    print("\n" + "=" * 80)
    print("TRAINING BASELINE NLP MODELS")
    print("=" * 80)

    for name, pipeline in models.items():
        print(f"\nTraining {name}...")
        pipeline.fit(X_train, y_train)
        row = evaluate_model(pipeline, X_test, y_test, name)
        rows.append(row)

    comparison_df = pd.DataFrame(rows).sort_values(by="F1", ascending=False)
    print("\nBaseline Model Comparison:")
    print(comparison_df)

    return comparison_df


# =========================
# TUNING
# =========================
def tune_logistic_regression() -> GridSearchCV:
    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer()),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    param_grid = {
        "tfidf__max_features": [5000, 10000],
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [3, 5],
        "model__C": [0.1, 1.0, 5.0],
    }

    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=3,
        n_jobs=-1,
        verbose=1,
    )
    return grid


def tune_multinomial_nb() -> GridSearchCV:
    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer()),
            ("model", MultinomialNB()),
        ]
    )

    param_grid = {
        "tfidf__max_features": [5000, 10000],
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [3, 5],
        "model__alpha": [0.1, 0.5, 1.0],
    }

    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=3,
        n_jobs=-1,
        verbose=1,
    )
    return grid


def tune_linear_svc_with_calibration() -> GridSearchCV:
    # LinearSVC doesn't support predict_proba directly.
    # We wrap it with CalibratedClassifierCV for probability estimates.
    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer()),
            (
                "model",
                CalibratedClassifierCV(
                    estimator=LinearSVC(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        dual=False
                    ),
                    cv=3,
                ),
            ),
        ]
    )

    param_grid = {
        "tfidf__max_features": [5000, 10000],
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [3, 5],
    }

    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=3,
        n_jobs=-1,
        verbose=1,
    )
    return grid


def tune_models(
    X_train: pd.Series,
    y_train: pd.Series,
) -> Tuple[str, Pipeline, dict]:
    tuning_objects = {
        "TunedMultinomialNB": tune_multinomial_nb(),
        "TunedLogisticRegression": tune_logistic_regression(),
        "TunedLinearSVC": tune_linear_svc_with_calibration(),
    }

    best_name = None
    best_model = None
    best_score = -1
    best_params = {}

    print("\n" + "=" * 80)
    print("TUNING NLP MODELS")
    print("=" * 80)

    for name, grid in tuning_objects.items():
        print(f"\nTuning {name}...")
        grid.fit(X_train, y_train)
        print("Best Params:", grid.best_params_)
        print("Best CV F1:", round(grid.best_score_, 4))

        if grid.best_score_ > best_score:
            best_score = grid.best_score_
            best_name = name
            best_model = grid.best_estimator_
            best_params = grid.best_params_

    print("\nBest Tuned Model:", best_name)
    print("Best CV F1:", round(best_score, 4))

    return best_name, best_model, best_params


# =========================
# FEATURE INSPECTION
# =========================
def save_top_features(
    model: Pipeline,
    output_path: str,
    top_n: int = 20,
) -> None:
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["model"]

    feature_names = np.array(tfidf.get_feature_names_out())

    # LogisticRegression has coef_
    # MultinomialNB has feature_log_prob_
    # CalibratedClassifierCV around LinearSVC doesn't expose direct coef_ easily
    if hasattr(clf, "coef_"):
        coefs = clf.coef_[0]
        top_positive_idx = np.argsort(coefs)[-top_n:]
        top_negative_idx = np.argsort(coefs)[:top_n]

        top_positive_words = feature_names[top_positive_idx][::-1]
        top_positive_vals = coefs[top_positive_idx][::-1]

        top_negative_words = feature_names[top_negative_idx]
        top_negative_vals = coefs[top_negative_idx]

        feature_df = pd.DataFrame({
            "positive_word": list(top_positive_words),
            "positive_weight": list(top_positive_vals),
            "negative_word": list(top_negative_words),
            "negative_weight": list(top_negative_vals),
        })

    elif hasattr(clf, "feature_log_prob_"):
        # class 1 - positive, class 0 - negative
        positive_scores = clf.feature_log_prob_[1]
        negative_scores = clf.feature_log_prob_[0]

        top_positive_idx = np.argsort(positive_scores)[-top_n:]
        top_negative_idx = np.argsort(negative_scores)[-top_n:]

        top_positive_words = feature_names[top_positive_idx][::-1]
        top_positive_vals = positive_scores[top_positive_idx][::-1]

        top_negative_words = feature_names[top_negative_idx][::-1]
        top_negative_vals = negative_scores[top_negative_idx][::-1]

        feature_df = pd.DataFrame({
            "positive_word": list(top_positive_words),
            "positive_weight": list(top_positive_vals),
            "negative_word": list(top_negative_words),
            "negative_weight": list(top_negative_vals),
        })

    else:
        print("\nTop feature extraction not directly supported for this model.")
        return

    feature_df.to_csv(output_path, index=False)
    print(f"\nTop features saved to: {output_path}")
    print(feature_df.head(10))


# =========================
# PLOTS
# =========================
def save_confusion_matrix_plot(
    model: Pipeline,
    X_test: pd.Series,
    y_test: pd.Series,
    output_path: str,
    title: str,
) -> None:
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(values_format="d")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    print(f"Confusion matrix plot saved to: {output_path}")


# =========================
# SAVE ARTIFACTS
# =========================
def save_artifacts(
    best_model_name: str,
    best_model: Pipeline,
    comparison_df: pd.DataFrame,
    metrics_dict: Dict[str, float],
    best_params: dict,
) -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, "sentiment_model.joblib")
    comparison_path = os.path.join(MODEL_DIR, "nlp_model_comparison.csv")
    metrics_path = os.path.join(MODEL_DIR, "nlp_evaluation_metrics.json")
    params_path = os.path.join(MODEL_DIR, "nlp_best_params.json")

    joblib.dump(best_model, model_path)
    comparison_df.to_csv(comparison_path, index=False)

    with open(metrics_path, "w") as f:
        json.dump(metrics_dict, f, indent=4)

    with open(params_path, "w") as f:
        json.dump(best_params, f, indent=4, default=str)

    print("\nSaved artifacts:")
    print(f"- Best model: {model_path}")
    print(f"- Comparison CSV: {comparison_path}")
    print(f"- Metrics JSON: {metrics_path}")
    print(f"- Best Params JSON: {params_path}")
    print(f"- Best model name: {best_model_name}")


# =========================
# MAIN
# =========================
def main() -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    ensure_nltk_resources()

    # 1. Load data
    df = load_data(DATA_PATH)
    basic_data_report(df)

    # 2. Prepare binary sentiment dataset
    df = prepare_binary_sentiment_dataset(df)

    print("\nAfter binary sentiment preparation:")
    print(df["sentiment"].value_counts())
    print(df["sentiment"].value_counts(normalize=True))

    # 3. Clean text
    df = preprocess_text_column(df)

    print("\nDataset shape after cleaning:", df.shape)

    # 4. Split
    X_train, X_test, y_train, y_test = split_data(df)

    # 5. Baseline model comparison
    models = build_models()
    comparison_df = compare_baseline_models(models, X_train, y_train, X_test, y_test)

    # 6. Tune models and select best
    best_model_name, best_model, best_params = tune_models(X_train, y_train)

    # 7. Final evaluation
    final_metrics = evaluate_model(best_model, X_test, y_test, best_model_name)

    # 8. Save confusion matrix
    save_confusion_matrix_plot(
        model=best_model,
        X_test=X_test,
        y_test=y_test,
        output_path=os.path.join(MODEL_DIR, "nlp_confusion_matrix.png"),
        title=f"{best_model_name} - Confusion Matrix",
    )

    # 9. Save top features
    save_top_features(
        model=best_model,
        output_path=os.path.join(MODEL_DIR, "top_sentiment_features.csv"),
        top_n=20,
    )

    # 10. Save artifacts
    save_artifacts(
        best_model_name=best_model_name,
        best_model=best_model,
        comparison_df=comparison_df,
        metrics_dict=final_metrics,
        best_params=best_params,
    )

    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)
    print("NLP sentiment project upgraded successfully.")
    print("Next step: create FastAPI app and GitHub-ready structure.")


if __name__ == "__main__":
    main()