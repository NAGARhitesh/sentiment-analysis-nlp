# Sentiment Analysis NLP Pipeline

An end-to-end NLP sentiment classification project built using traditional machine learning and deployed with FastAPI.

## Project Overview

This project classifies user reviews into **positive** and **negative** sentiment categories using text preprocessing, TF-IDF feature extraction, and machine learning models.

It was upgraded from a notebook-based workflow into a **production-style NLP pipeline** with:
- reusable training script
- model comparison
- hyperparameter tuning
- saved artifacts
- API deployment

## Problem Statement

The goal is to predict sentiment from review text.

### Label Mapping
- `Score > 3` → Positive (`1`)
- `Score < 3` → Negative (`0`)
- `Score == 3` → Removed as neutral

## Features Used

- `ReviewText` as the main text input
- Optional extension: combine `ReviewSummary + ReviewText`

## Tech Stack

- Python
- Pandas
- Scikit-learn
- NLTK
- BeautifulSoup
- TF-IDF
- FastAPI
- Joblib
- Matplotlib

## Models Compared

- Multinomial Naive Bayes
- Logistic Regression
- Linear SVM / calibrated variant

## Key Improvements

- Replaced notebook logic with reusable `train_nlp.py`
- Added preprocessing pipeline
- Used `TfidfVectorizer` with n-grams
- Compared multiple models
- Tuned best models using `GridSearchCV`
- Evaluated using Accuracy, Precision, Recall, F1-score, and ROC-AUC
- Saved trained model for deployment
- Exposed the model through FastAPI for real-time inference

## How to Run

### 1. Train the model
```bash
python train_nlp.py