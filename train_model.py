import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

# Read file manually
data = pd.read_csv("sentiment_data.csv", header=None)

# Split each row at comma
data = data[0].str.split(",", expand=True)

# Set column names from first row
data.columns = data.iloc[0]
data = data[1:]

print(data.head())
print(data.columns)

# Features and labels
X = data["text"]
y = data["sentiment"]

# Convert text to vectors
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_vectorized, y)

# Save model
with open("sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Model trained successfully!")