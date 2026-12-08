import csv
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

# 1. Load the data from the CSV file
texts = []
labels = []
with open("reviews.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        texts.append(row["text"])
        labels.append(row["label"])

# 2. Split into training data (to learn from) and test data (to check with)
x_train, x_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.25, random_state=7, stratify=labels
)
print(f"Training on {len(x_train)} sentences, testing on {len(x_test)} sentences...")

# 3. Build the model
#    CountVectorizer turns words into counts (numbers).
#    LogisticRegression learns which words point to which label.
model = make_pipeline(
    CountVectorizer(ngram_range=(1, 2)),
    MultinomialNB()
)
# 4. Train the model
model.fit(x_train, y_train)
print("Classes learned:", model.classes_)

# 5. Test the model on sentences it has never seen
predictions = model.predict(x_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Accuracy: {accuracy:.0%}")

# 6. Save the model so we can use it later
joblib.dump(model, "model_nb.joblib")
print("Model saved to model_nb.joblib")