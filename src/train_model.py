import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from text_preprocessing import clean_text


DATA_PATH = "data/spam.csv"
MODEL_PATH = "models/spam_detection_model.joblib"

REPORTS_DIR = "reports"
VISUALIZATIONS_DIR = "visualizations"


def create_directories():
    """Create required project output folders."""
    os.makedirs("models", exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)


def load_dataset():
    """Load and prepare SMS spam dataset."""
    try:
        df = pd.read_csv(DATA_PATH, encoding="latin-1")
    except UnicodeDecodeError:
        df = pd.read_csv(DATA_PATH)

    # Kaggle SMS Spam dataset usually has columns v1 and v2.
    # v1 = label, v2 = message.
    if "v1" in df.columns and "v2" in df.columns:
        df = df.rename(columns={"v1": "label", "v2": "message"})
    elif "label" in df.columns and "message" in df.columns:
        df = df[["label", "message"]]
    else:
        raise ValueError(
            "Dataset must contain either columns 'v1' and 'v2' "
            "or columns 'label' and 'message'."
        )

    df = df[["label", "message"]]
    df = df.dropna()

    df["clean_message"] = df["message"].apply(clean_text)

    df["target"] = df["label"].map(
        {
            "ham": 0,
            "spam": 1,
        }
    )

    df = df.dropna(subset=["target"])

    df["target"] = df["target"].astype(int)

    return df


def plot_class_distribution(df):
    """Save graph showing ham vs spam message count."""
    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="label",
        hue="label",
        palette="viridis",
        legend=False,
    )

    plt.title("SMS Class Distribution")
    plt.xlabel("Message Type")
    plt.ylabel("Number of Messages")
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/class_distribution.png")
    plt.close()


def plot_confusion_matrix(y_test, y_pred):
    """Save confusion matrix graph."""
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Spam", "Spam"],
        yticklabels=["Not Spam", "Spam"],
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/confusion_matrix.png")
    plt.close()


def plot_roc_curve(y_test, y_prob):
    """Save ROC curve graph."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)

    plt.figure(figsize=(7, 5))

    plt.plot(fpr, tpr, label=f"ROC Curve AUC = {auc_score:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")

    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/roc_curve.png")
    plt.close()


def plot_model_metrics(metrics):
    """Save model metrics bar chart."""
    metric_names = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_values = [metrics[name] for name in metric_names]

    plt.figure(figsize=(9, 5))

    sns.barplot(
        x=metric_names,
        y=metric_values,
        hue=metric_names,
        palette="mako",
        legend=False,
    )

    plt.ylim(0, 1)
    plt.title("Model Evaluation Metrics")
    plt.xlabel("Metric")
    plt.ylabel("Score")

    for index, value in enumerate(metric_values):
        plt.text(index, value + 0.01, f"{value:.3f}", ha="center")

    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/model_metrics.png")
    plt.close()


def plot_top_spam_words(model, top_n=20):
    """Save graph showing words most strongly associated with spam."""
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    feature_names = vectorizer.get_feature_names_out()

    # Difference between spam and ham log probabilities.
    spam_strength = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]

    top_indices = np.argsort(spam_strength)[-top_n:]
    top_words = feature_names[top_indices]
    top_scores = spam_strength[top_indices]

    plt.figure(figsize=(9, 7))

    sns.barplot(
        x=top_scores,
        y=top_words,
        palette="rocket",
        hue=top_words,
        legend=False,
    )

    plt.title("Top Words Associated with Spam")
    plt.xlabel("Spam Association Score")
    plt.ylabel("Word")
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/top_spam_words.png")
    plt.close()


def save_metrics(metrics):
    """Save model metrics into JSON file."""
    with open(f"{REPORTS_DIR}/metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)


def train_model():
    """Train SMS spam detection model and generate evaluation outputs."""
    create_directories()

    print("Loading dataset...")
    df = load_dataset()

    print("Creating class distribution graph...")
    plot_class_distribution(df)

    X = df["clean_message"]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    max_features=10000,
                    ngram_range=(1, 2),
                    min_df=2,
                ),
            ),
            (
                "classifier",
                MultinomialNB(alpha=0.5),
            ),
        ]
    )

    print("Training model...")
    model.fit(X_train, y_train)

    print("Evaluating model...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Not Spam", "Spam"]))

    print("\nMetrics:")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")

    print("Saving evaluation graphs...")
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_prob)
    plot_model_metrics(metrics)
    plot_top_spam_words(model)

    save_metrics(metrics)

    joblib.dump(model, MODEL_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {REPORTS_DIR}/metrics.json")
    print(f"Visualizations saved inside: {VISUALIZATIONS_DIR}/")


if __name__ == "__main__":
    train_model()