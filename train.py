# train.py (balanced training)
import os
import pandas as pd
import pickle
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils import resample

# -------------------------------
# 1. Load dataset
# -------------------------------
data_path = "data/raw/book_genres.csv"
df = pd.read_csv(data_path)

print("Columns in dataset:", df.columns)

# -------------------------------
# 2. Drop missing values
# -------------------------------
df = df.dropna(subset=['summary', 'genre'])

# Convert genres to list if not already
df['genre'] = df['genre'].apply(lambda x: [x] if isinstance(x, str) else x)

# -------------------------------
# 3. Balance dataset by oversampling
# -------------------------------
# Expand rows for multiple genres
df_expanded = df.explode('genre')

# Count genres
genre_counts = df_expanded['genre'].value_counts()
max_count = genre_counts.max()
print("Before balancing:\n", genre_counts)

# Oversample minority genres
balanced_frames = []
for genre in genre_counts.index:
    genre_df = df_expanded[df_expanded['genre'] == genre]
    genre_upsampled = resample(
        genre_df,
        replace=True,               # allow duplicates
        n_samples=max_count,        # upsample to max count
        random_state=42
    )
    balanced_frames.append(genre_upsampled)

df_balanced = pd.concat(balanced_frames)
print("After balancing:\n", df_balanced['genre'].value_counts())

# -------------------------------
# 4. Train-test split
# -------------------------------
X = df_balanced['summary']
y = df_balanced['genre']

mlb = MultiLabelBinarizer()
y_mlb = mlb.fit_transform([[g] for g in y])  # wrap genres in list for multi-label

X_train, X_test, y_train, y_test = train_test_split(
    X, y_mlb, test_size=0.2, random_state=42
)

print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
print(f"Unique genres: {len(mlb.classes_)}")

# -------------------------------
# 5. TF-IDF + Classifier
# -------------------------------
vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

clf = OneVsRestClassifier(LogisticRegression(max_iter=1000))
clf.fit(X_train_tfidf, y_train)

print("Training complete ✅")

# -------------------------------
# 6. Save models
# -------------------------------
os.makedirs("models", exist_ok=True)

with open("models/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

with open("models/genre_classifier.pkl", "wb") as f:
    pickle.dump(clf, f)

with open("models/mlb.pkl", "wb") as f:
    pickle.dump(mlb, f)

print("✅ Balanced models saved in 'models/' folder")
