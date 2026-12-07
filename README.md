Fake News Detection System

Project Overview

The Fake News Detection System is a machine learning web application that predicts whether a given news article is likely to be REAL or FAKE.

The application uses Natural Language Processing (NLP) and machine learning techniques to analyze news text and display a prediction.

Note: This tool predicts based on learned text patterns. It does not independently verify news facts.
## Live Demo

Try the Fake News Detection System:
[Open Live Application](https://fake-news-detection-b4mbxgpottbyyjpdds9xzy.streamlit.app/)
Technologies Used

- Python
- Machine Learning
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Logistic Regression
- Streamlit
- Pandas
- Scikit-learn

Dataset

- Dataset file: "balanced_news.csv.gz"
- Records after cleaning: 9,674
- Categories: REAL and FAKE
- Text and label columns are used for training.

Model Evaluation

The model was evaluated using a held-out test dataset.

Metric| Result
Test Accuracy| 90.54%
FAKE Precision| 92.92%
FAKE Recall| 88.34%
FAKE F1-score| 90.57%

Features

- Predicts REAL or FAKE news labels.
- Accepts news headlines or article text.
- Displays dataset information.
- Shows model evaluation metrics.
- Provides a simple Streamlit interface.

How to Run the Project

1. Clone the repository:
   "git clone https://github.com/sudheer-dev-code/fake-news-detection.git"

2. Open the project folder:
   "cd fake-news-detection"

3. Install dependencies:
   "pip install -r requirements.txt"

4. Run the application:
   "streamlit run app.py"

Project Structure

- "app.py" – Main Streamlit application
- "balanced_news.csv.gz" – Dataset used by the application
- "news.csv" – Original dataset file
- "requirements.txt" – Required Python libraries
- "README.md" – Project documentation

Future Improvements

- Use larger and more diverse datasets.
- Improve model performance and generalization.
- Explore advanced NLP and deep learning techniques.
- Add reliable external fact-checking sources.

Author
Sudheer D.
