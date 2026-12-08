import joblib

# Load the model we saved earlier
model = joblib.load("model.joblib")

while True:
    sentence = input("\nType a sentence (or 'quit'): ").strip()

    if sentence.lower() == "quit":
        print("Goodbye!")
        break

    if not sentence:
        print("Please type something.")
        continue

    label = model.predict([sentence])[0]
    confidence = model.predict_proba([sentence]).max()
    print(f"Prediction: {label} (confidence: {confidence:.0%})")
    