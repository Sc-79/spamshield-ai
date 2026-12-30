import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from src.preprocessing import clean_text

def create_sample_dataset(csv_path: str):
    """শুরুতে পরীক্ষা করার জন্য একটি পরিষ্কার ডেটাসেট তৈরি করে।"""
    data = [
        ("spam", "WINNER!! You have won a $1000 Walmart gift card. Click here to claim now!"),
        ("spam", "URGENT! Your bank account is suspended. Verify your password immediately."),
        ("spam", "Congratulations! You are selected for a FREE iPhone 15. Reply YES to claim."),
        ("spam", "Get cheap loans instantly with zero credit check! Apply today."),
        ("spam", "Free entry in a weekly competition to win cash prize of 50000 rupees."),
        ("spam", "Claim your exclusive discount coupon now, limited time offer!"),
        ("spam", "You have 1 new voicemail from lottery desk. Call back immediately."),
        ("spam", "Work from home and earn 5000 per day guaranteed. No experience needed."),
        ("spam", "Exclusive crypto airdrop! Send 0.1 BTC to receive 1 BTC back."),
        ("spam", "Final reminder: your mobile recharge offer expires tonight. Click link."),
        ("spam", "Win a brand new car! Text WIN to 55443 right now."),
        ("spam", "Cheap medicines available online without prescription. Order fast."),
        ("ham", "Hey Sourav, are we meeting at 5 PM today for the project discussion?"),
        ("ham", "Please send me the updated Python code file by evening."),
        ("ham", "Mom called and asked you to buy milk and bread on your way home."),
        ("ham", "I will be a little late to the office due to heavy rain."),
        ("ham", "Did you check the latest commit I pushed to GitHub yesterday?"),
        ("ham", "Happy birthday brother! Have a wonderful year ahead."),
        ("ham", "The team standup meeting has been moved to 11 AM tomorrow."),
        ("ham", "Can we reschedule our study session for GATE preparation?"),
        ("ham", "Thanks for your help with the FastAPI bug earlier."),
        ("ham", "Let me know once you reach home safely."),
        ("ham", "Dinner is ready, please come to the table."),
        ("ham", "I finished reading today's newspaper editorial, great points on the economy."),
    ]
    df = pd.DataFrame(data, columns=["label", "message"])
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df

def train_and_save():
    data_path = "data/spam_data.csv"
    model_path = "models/spam_classifier.joblib"

    if not os.path.exists(data_path):
        df = create_sample_dataset(data_path)
    else:
        df = pd.read_csv(data_path)

    df["cleaned_message"] = df["message"].apply(clean_text)
    y = df["label"].map({"ham": 0, "spam": 1})
    X = df["cleaned_message"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Pipeline: একসাথে TF-IDF ও Naive Bayes বাঁধা
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("clf", MultinomialNB(alpha=0.5)),
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=["Ham", "Spam"]))

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_and_save()