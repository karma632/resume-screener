# train_model.py
import os, sys
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/samples.csv"
os.makedirs("models", exist_ok=True)

df = pd.read_csv(DATA_PATH)

X = df["Resume"]      # Features = resume text
y = df["Category"]    # Labels   = category

# Build pipeline: TF-IDF + Logistic Regression
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
    ("clf", LogisticRegression(max_iter=200))
])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X.fillna(""), y, test_size=0.2, random_state=42
)

# Train
pipeline.fit(X_train, y_train)

# Evaluate
y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

# Save the whole pipeline
joblib.dump(pipeline, "models/resume_screener.joblib")
print("✅ Pipeline saved at models/resume_screener.joblib")
