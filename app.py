import os
import json
import joblib
import streamlit as st

from src.text_preprocessing import clean_text


MODEL_PATH = "models/spam_detection_model.joblib"
METRICS_PATH = "reports/metrics.json"


st.set_page_config(
    page_title="Spam SMS Detection App",
    page_icon="📩",
    layout="centered",
)


st.title("📩 Spam SMS Detection App")

st.write(
    "Enter an SMS message below. The machine learning model will predict "
    "whether the message is spam or not spam."
)


@st.cache_resource
def load_model():
    """Load trained spam detection model."""
    if not os.path.exists(MODEL_PATH):
        return None

    return joblib.load(MODEL_PATH)


def load_metrics():
    """Load saved model evaluation metrics."""
    if not os.path.exists(METRICS_PATH):
        return None

    with open(METRICS_PATH, "r") as file:
        return json.load(file)


model = load_model()
metrics = load_metrics()

if model is None:
    st.error(
        "Model not found. Train the model first by running:\n\n"
        "`python3.11 src/train_model.py`"
    )
    st.stop()


message = st.text_area(
    "Enter SMS Message",
    height=160,
    placeholder="Example: Congratulations! You have won a free prize. Click now to claim...",
)


if st.button("Detect Spam"):
    if not message.strip():
        st.warning("Please enter an SMS message.")
    else:
        cleaned_message = clean_text(message)

        prediction = model.predict([cleaned_message])[0]
        probability = model.predict_proba([cleaned_message])[0]

        not_spam_probability = probability[0]
        spam_probability = probability[1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Spam Message")
            st.write(f"Confidence: {spam_probability:.2%}")
        else:
            st.success("Not Spam Message")
            st.write(f"Confidence: {not_spam_probability:.2%}")

        st.subheader("Probability Scores")
        st.write(f"Not Spam: {not_spam_probability:.2%}")
        st.write(f"Spam: {spam_probability:.2%}")

        st.progress(float(spam_probability))


st.divider()

st.subheader("Model Evaluation Metrics")

if metrics:
    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    col2.metric("Precision", f"{metrics['precision']:.3f}")
    col3.metric("Recall", f"{metrics['recall']:.3f}")
    col4.metric("F1 Score", f"{metrics['f1_score']:.3f}")
    col5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
else:
    st.info("Metrics file not found. Run training to generate metrics.")


st.divider()

st.subheader("Model Evaluation Visualizations")

graph_paths = {
    "Class Distribution": "visualizations/class_distribution.png",
    "Confusion Matrix": "visualizations/confusion_matrix.png",
    "ROC Curve": "visualizations/roc_curve.png",
    "Model Metrics": "visualizations/model_metrics.png",
    "Top Spam Words": "visualizations/top_spam_words.png",
}

for title, path in graph_paths.items():
    if os.path.exists(path):
        st.markdown(f"### {title}")
        st.image(path, use_container_width=True)
    else:
        st.warning(f"{title} graph not found. Run training to generate it.")