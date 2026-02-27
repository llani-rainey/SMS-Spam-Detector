
# SMS Spam Detection Pipeline 🛡️

A Machine Learning project that classifies SMS messages as **Ham** (legitimate) or **Spam** with **96.68% accuracy**.

## 📌 Project Overview

This project was built to demonstrate a full "End-to-End" Machine Learning pipeline. It takes raw text data, cleans it, transforms it into numerical features, and trains a probabilistic model to identify spam patterns.

The goal was to create a "cautious" filter—prioritizing **Precision** so that important messages are never accidentally blocked.

## 🚀 Features

* **Automated Data Cleaning:** Handles Latin-1 encoding issues and removes redundant data columns.
* **Portable File Paths:** Uses Python's `os` library to ensure the script runs on any machine (Windows, Mac, or Linux) without modification.
* **NLP Preprocessing:** Implements **TF-IDF Vectorization** (Term Frequency-Inverse Document Frequency) to weigh the importance of keywords while ignoring common English "stop words."
* **Model Visualization:** Automatically generates and saves a **Confusion Matrix** to the `/images` folder to track performance.

## 📊 Model Performance

The model was evaluated on a test set of **1,115 messages** it had never seen before.

**Overall Accuracy:** `96.68%`

### Classification Report:

```text
              precision    recall  f1-score   support

           0       0.96      1.00      0.98       965
           1       1.00      0.75      0.86       150

    accuracy                           0.97      1115
   macro avg       0.98      0.88      0.92      1115
weighted avg       0.97      0.97      0.96      1115

```

### Key Takeaways:

* **Precision (1.00 for Spam):** The model achieved a perfect precision score for spam. This means **zero "Ham" messages were misclassified**.
* **Recall (0.75 for Spam):** The model caught 75% of all spam. Future iterations will focus on increasing this "catch rate" without sacrificing precision.

### Confusion Matrix:

## 🛠️ Installation & Usage

1. **Clone the repository:**
```bash
git clone https://github.com/llani-rainey/SMS-Spam-Detector.git
cd SMS-Spam-Detector

```


2. **Install requirements:**
```bash
pip install -r requirements.txt

```


3. **Run the script:**
```bash
python sms_spam_detector.py

```



## 📂 Project Structure

* `sms_spam_detector.py`: The main Python script.
* `data.csv`: The SMS Spam Collection dataset.
* `requirements.txt`: List of necessary Python libraries (Pandas, Scikit-Learn, etc.).
* `images/`: Folder containing the performance visualizations.

---
