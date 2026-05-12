# predict.py
import pickle
import re

# Load models
with open("models/tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)
with open("models/genre_classifier.pkl", "rb") as f:
    clf = pickle.load(f)
with open("models/mlb.pkl", "rb") as f:
    mlb = pickle.load(f)

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

print("📚 Book Genre Classifier")
print("Type 'exit' to quit.\n")

while True:
    user_input = input("Enter a book description (or type 'exit' to quit): ")
    if user_input.lower() == "exit":
        break

    # Handle empty or meaningless input
    if len(user_input.strip()) < 15:
        print("⚠️ Please provide a longer/more meaningful description.\n")
        continue

    # Preprocess
    cleaned = clean_text(user_input)
    X = vectorizer.transform([cleaned])

    # Predict probabilities
    probs = clf.predict_proba(X)[0]

    # Get top 3 genres (always show at least one)
    top_indices = probs.argsort()[-3:][::-1]
    top_genres = [mlb.classes_[i] for i in top_indices]

    print("\n📖 Top Predicted Genres:")
    for genre in top_genres:
        print(f" - {genre}")
    print()
