import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detection System")
st.write(
    "Enter a news headline or article to get a machine-learning "
    "prediction. This tool does not independently verify news."
)

# ---------------- LOAD DATASET ----------------
@st.cache_data
def load_data():
    data = pd.read_csv("balanced_news.csv.gz", compression="gzip")

    required_columns = {"text", "label"}
    if not required_columns.issubset(data.columns):
        raise ValueError("news.csv must contain text and label columns.")

    
    data = data[["text", "label"]].dropna()
        data["text"] = data["text"].astype(str).str.strip()
        data["label"] = data["label"].astype(str).str.strip().str.upper()
        data["label"] = data["label"].replace({
            "0": "FAKE",
            "1": "REAL"
        })
        data = data[data["text"] != ""]
        data = data[data["label"].isin(["REAL", "FAKE"])]
        data = data.drop_duplicates()
        return data

try:
    data = load_data()

    if data["label"].nunique() != 2:
        st.error("Your dataset must contain both REAL and FAKE labels.")
        st.stop()

    label_counts = data["label"].value_counts()

    if label_counts.min() < 2:
        st.error("Add at least 2 examples for each label.")
        st.stop()

    # ---------------- DATASET SUMMARY ----------------
    st.subheader("Dataset Information")
    col1, col2 = st.columns(2)
    col1.metric("Total News Records", len(data))
    col2.metric("Labels", data["label"].nunique())

    st.write("Label distribution:")
    st.bar_chart(label_counts)

    # ---------------- SPLIT DATA ----------------
    X = data["text"]
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # ---------------- TEXT VECTORIZATION ----------------
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000
    )

    X_train_vector = vectorizer.fit_transform(X_train)
    X_test_vector = vectorizer.transform(X_test)

    # ---------------- TRAIN MODEL ----------------
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )

    model.fit(X_train_vector, y_train)

    # ---------------- MODEL EVALUATION ----------------
    test_predictions = model.predict(X_test_vector)

    accuracy = accuracy_score(y_test, test_predictions)
    precision = precision_score(
        y_test, test_predictions, pos_label="FAKE", zero_division=0
    )
    recall = recall_score(
        y_test, test_predictions, pos_label="FAKE", zero_division=0
    )
    f1 = f1_score(
        y_test, test_predictions, pos_label="FAKE", zero_division=0
    )

    st.subheader("Model Evaluation")
    st.caption(
        f"Results on {len(y_test)} held-out test records. "
        "These scores may be unreliable with a small dataset."
    )

    c1, c2 = st.columns(2)
    c1.metric("Test Accuracy", f"{accuracy * 100:.2f}%")
    c2.metric("FAKE Precision", f"{precision * 100:.2f}%")

    c3, c4 = st.columns(2)
    c3.metric("FAKE Recall", f"{recall * 100:.2f}%")
    c4.metric("FAKE F1-score", f"{f1 * 100:.2f}%")

    st.write("Confusion Matrix")
    matrix = confusion_matrix(
        y_test, test_predictions, labels=["FAKE", "REAL"]
    )
    st.dataframe(
        pd.DataFrame(
            matrix,
            index=["Actual FAKE", "Actual REAL"],
            columns=["Predicted FAKE", "Predicted REAL"]
        )
    )

    with st.expander("Detailed classification report"):
        report = classification_report(
            y_test,
            test_predictions,
            labels=["FAKE", "REAL"],
            zero_division=0,
            output_dict=True
        )
        st.dataframe(pd.DataFrame(report).transpose())

    # ---------------- NEWS PREDICTION ----------------
    st.divider()
    st.subheader("Check a News Article")

    news = st.text_area(
        "Enter news headline or article:",
        placeholder="Example: India launches a new satellite..."
    )

    if st.button("Check News", type="primary"):
        if not news.strip():
            st.warning("Please enter a news headline or article.")
        else:
            news_vector = vectorizer.transform([news])

            if news_vector.nnz == 0:
                st.warning(
                    "The model does not recognize the words in this input. "
                    "Please try a different text."
                )
            else:
                probabilities = model.predict_proba(news_vector)[0]
                best_index = probabilities.argmax()
                prediction = model.classes_[best_index]
                confidence = probabilities[best_index]

                if confidence < 0.60:
                    st.warning(
                        "The model is uncertain about this text. "
                        "Do not treat this prediction as a verified result."
                    )
                elif prediction == "FAKE":
                    st.error("🚨 Model prediction: FAKE")
                else:
                    st.success("✅ Model prediction: REAL")

                st.write(
                    f"Model confidence score: {confidence * 100:.2f}%"
                )

                st.caption(
                    "This score is the model's estimated class probability, "
                    "not the probability that the news is actually true."
                )

                st.info(
                    "Please verify important claims using reliable news "
                    "sources and official fact-checking websites."
                )

except FileNotFoundError:
    st.error("news.csv was not found. Upload it to your GitHub repository.")
except Exception as e:
    st.error(f"Something went wrong: {e}")
