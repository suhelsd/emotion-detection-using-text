# Import Libraries
import pandas as pd
import numpy as np
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt

# Download required NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

# Sample Dataset (you can replace with Kaggle dataset)
data = pd.DataFrame({
    'text': [
        "I am very happy today",
        "I feel so sad and depressed",
        "I am angry at you",
        "This is scary and frightening",
        "I feel nothing special",
        "I am so excited and happy",
        "I am very upset",
        "I am terrified"
    ],
    'emotion': [
        "happy", "sad", "angry", "fear",
        "neutral", "happy", "sad", "fear"
    ]
})

# -------------------------------
# 🔹 Text Preprocessing Function
# -------------------------------
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = text.lower()  # lowercase
    text = re.sub(r'[^\w\s]', '', text)  # remove punctuation
    words = text.split()
    
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    
    return " ".join(words)

# Apply preprocessing
data['clean_text'] = data['text'].apply(preprocess)

# -------------------------------
# 🔹 Feature Extraction (TF-IDF)
# -------------------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['clean_text'])
y = data['emotion']

# -------------------------------
# 🔹 Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# 🔹 Model Training
# -------------------------------
model = MultinomialNB()
model.fit(X_train, y_train)

# -------------------------------
# 🔹 Prediction
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# 🔹 Evaluation
# -------------------------------
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# -------------------------------
# 🔹 Visualization
# -------------------------------
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.show()

# -------------------------------
# 🔹 Custom Prediction
# -------------------------------
def predict_emotion(text):
    text = preprocess(text)
    vec = vectorizer.transform([text])
    prediction = model.predict(vec)
    return prediction[0]

# Test
print("\nCustom Prediction:", predict_emotion("I am feeling awesome today"))