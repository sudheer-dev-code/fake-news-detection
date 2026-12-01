import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Page configuration
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

# Title
st.title("📰 Fake News Detection System")
st.write("Enter a news headline to check whether it is REAL or FAKE.")

# Load dataset
data = pd.read_csv("news.csv")

# Prepare data
X = data["text"]
y = data["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# Convert text into numerical features
vectorizer = TfidfVectorizer()
X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)
# Train model
model = LogisticRegression()
model.fit(X_train_vector, y_train)
# Calculate accuracy
accuracy = accuracy_score(y_test, model.predict(X_test_vector))
st.success(f"Model Accuracy: {accuracy * 100:.2f}%")
# News input
news = st.text_area("Enter a news headline:")
# Button
if st.button("Check News"):
    if news.strip():
        news_vector = vectorizer.transform([news])
        prediction = model.predict(news_vector)[0]
        if str(prediction).upper() == "FAKE":
            st.error("🚨 This news is predicted to be FAKE.")
        else:
            st.success("✅ This news is predicted to be REAL.")
        st.write("Prediction:", prediction)
    else:
        st.warning("Please enter a news headline.")