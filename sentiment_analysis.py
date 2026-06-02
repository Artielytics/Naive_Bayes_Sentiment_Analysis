

# -*- coding: utf-8 -*-
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.utils import resample
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


# --- Preprocessing ---
def preprocess_csv(file_path, text_column):
    stop_words = set(stopwords.words("english"))
    try:
        df = pd.read_csv(file_path, encoding="utf-8")
    except UnicodeDecodeError:
        print("UTF-8 encoding failed — trying latin1...")
        df = pd.read_csv(file_path, encoding="latin1")
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return None, []

    processed = []
    for text in df[text_column].dropna():
        sentences = sent_tokenize(str(text))
        review_tokens = []
        for sent in sentences:
            tokens = word_tokenize(sent)
            tokens = [t.lower() for t in tokens if t.isalpha()]
            tokens = [t for t in tokens if t not in stop_words]
            review_tokens.extend(tokens)
        processed.append(review_tokens)

    return df, processed


# --- Main  ---
if __name__ == "__main__":
    file_path = "amazon.csv"
    text_column = "review_content"

    df, processed = preprocess_csv(file_path, text_column)
    if df is None:
        raise SystemExit("Failed to load data.")

    # attach processed tokens
    df = df.dropna(subset=[text_column]).reset_index(drop=True)
    df["processed_tokens"] = processed

    # Join tokens to strings (TF-IDF expects strings)
    X = df["processed_tokens"].apply(lambda toks: " ".join(toks))

    # Ratings -> sentiment labels
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    def get_sentiment(r):
        if pd.isna(r):
            return "unknown"
        if r >= 4:
            return "positive"
        elif r == 3:
            return "neutral"
        else:
            return "negative"

    y = df["rating"].apply(get_sentiment)
    # Drop any rows labeled 'unknown' if present
    keep_mask = y.isin(["negative", "neutral", "positive"])
    X = X[keep_mask]
    y = y[keep_mask]


    # 1) 3-fold Cross-Validation (Naive Bayes only)


    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    nb_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("clf", MultinomialNB(alpha=1.0)),  # Laplace smoothing
    ])

    cv_acc = cross_val_score(nb_pipe, X, y, cv=cv, scoring="accuracy")
    cv_f1m = cross_val_score(nb_pipe, X, y, cv=cv, scoring="f1_macro")

    print("\n=== Naive Bayes 3-Fold Cross-Validation ===")
    print(f"Accuracy:  {cv_acc.mean():.3f} ± {cv_acc.std():.3f}")
    print(f"Macro-F1:  {cv_f1m.mean():.3f} ± {cv_f1m.std():.3f}")


    # 2) Held-out split (train upsampled only; test untouched)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Upsample TRAIN ONLY to balance classes
    train_df = pd.DataFrame({"X": X_train, "y": y_train})
    pos = train_df[train_df["y"] == "positive"]
    neu = train_df[train_df["y"] == "neutral"]
    neg = train_df[train_df["y"] == "negative"]


    sizes = [len(pos), len(neu), len(neg)]
    if min(sizes) > 0:
        max_size = max(sizes)
        pos = resample(pos, replace=True, n_samples=max_size, random_state=42)
        neu = resample(neu, replace=True, n_samples=max_size, random_state=42)
        neg = resample(neg, replace=True, n_samples=max_size, random_state=42)

    balanced_train = pd.concat([pos, neu, neg]).sample(frac=1, random_state=42)
    X_train = balanced_train["X"]
    y_train = balanced_train["y"]

    # TF-IDF on train; transform test
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Train NB
    clf = MultinomialNB(alpha=1.0)
    clf.fit(X_train_tfidf, y_train)

    # Predict & evaluate on untouched test
    y_pred = clf.predict(X_test_tfidf)

    print("\n=== Held-out Evaluation (original test set) ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, digits=3, zero_division=0))

    # Confusion matrix
    labels = ["negative", "neutral", "positive"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("\nConfusion matrix (rows=true, cols=pred):")
    print(labels)
    print(cm)

    # Plot
    try:
        import matplotlib.pyplot as plt
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
        disp.plot(xticks_rotation=45, values_format='d')
        plt.tight_layout()
        plt.show()
    except Exception:
        pass





