"""
SMS Spam Detection Pipeline
---------------------------
Description: 
This script cleans, processes, and classifies SMS messages as 'Ham' or 'Spam' 
using a Multinomial Naive Bayes model. It includes text vectorization (TF-IDF) 
and performance visualization via a Confusion Matrix.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import os

# 1. LOAD & CLEAN 

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, 'data.csv')
df = pd.read_csv(data_path, encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# 2. PREPROCESS 
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label_num'], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 3. TRAIN 
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# 4. EVALUATE 
y_pred = model.predict(X_test_vec)

print(f"Accuracy: {model.score(X_test_vec, y_test) * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# visual matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Ham', 'Spam'])

# Plotting
fig, ax = plt.subplots(figsize=(6, 4))
disp.plot(cmap='Blues', ax=ax)
plt.title('Spam Detection Confusion Matrix')
images_dir = os.path.join(BASE_DIR, 'images')
if not os.path.exists(images_dir):
    os.makedirs(images_dir)
plt.savefig(os.path.join(images_dir, 'confusion_matrix.png'))
plt.show()