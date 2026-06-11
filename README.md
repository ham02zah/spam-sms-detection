# Spam SMS Detection App

## Project Overview

This project is a machine learning web application that predicts whether an SMS message is spam or not spam.

The model is trained using the SMS Spam Collection Dataset. The project includes text preprocessing, TF-IDF vectorization, Naive Bayes classification, model evaluation, visualization graphs, and an interactive Streamlit web application.

---

## Dataset

Dataset used:

SMS Spam Collection Dataset  
https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

The dataset usually contains the following columns:

- `v1`: message label, either ham or spam
- `v2`: SMS message text

In this project:

```text
ham = Not Spam
spam = Spam
```

Due to file size and licensing, the dataset is not included in this repository.

Download it from Kaggle and place it inside:

```text
data/spam.csv
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

---

## Machine Learning Workflow

1. Load SMS spam dataset
2. Rename dataset columns
3. Clean SMS text
4. Convert labels into numerical format
5. Convert text into numerical features using TF-IDF
6. Train Multinomial Naive Bayes classifier
7. Evaluate model performance
8. Save trained model
9. Save metrics and visualization graphs
10. Build Streamlit prediction app

---

## Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- ROC Curve

Evaluation graphs are saved in:

```text
visualizations/
```

Metrics are saved in:

```text
reports/metrics.json
```

---

## Project Structure

```text
spam-sms-detection/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── spam.csv
│
├── models/
│   └── spam_detection_model.joblib
│
├── reports/
│   └── metrics.json
│
├── visualizations/
│   ├── class_distribution.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── model_metrics.png
│   └── top_spam_words.png
│
└── src/
    ├── __init__.py
    ├── train_model.py
    └── text_preprocessing.py
```

---

## How to Run the Project

### 1. Install dependencies

```bash
python3.11 -m pip install -r requirements.txt
```

### 2. Add dataset

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

Place the CSV file here:

```text
data/spam.csv
```

### 3. Train the model

```bash
python3.11 src/train_model.py
```

This creates:

```text
models/spam_detection_model.joblib
reports/metrics.json
visualizations/class_distribution.png
visualizations/confusion_matrix.png
visualizations/roc_curve.png
visualizations/model_metrics.png
visualizations/top_spam_words.png
```

### 4. Run the Streamlit app

```bash
python3.11 -m streamlit run app.py
```

Open the local URL shown in the terminal.

Usually:

```text
http://localhost:8501
```

---

## Example Input

```text
Congratulations! You have won a free prize. Call now to claim your reward.
```

Example output:

```text
Spam Message
Confidence: 98%
```

Another example:

```text
Hey, are we still meeting for lunch today?
```

Example output:

```text
Not Spam Message
Confidence: 99%
```

---

## Future Improvements

- Add Logistic Regression and SVM model comparison
- Add word cloud visualization
- Add batch prediction from CSV upload
- Deploy app on Streamlit Cloud
- Add email spam detection support
- Add explainability for why a message was classified as spam

---

## Author

Hamzah Jawad