from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import os
from src.preprocessing import clean_text

app = FastAPI(title="SpamShield AI API", version="1.0.0")

MODEL_PATH = "models/spam_classifier.joblib"
model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

class MessageRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    label: str
    is_spam: bool
    spam_probability: float
    cleaned_text: str

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(req: MessageRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not trained yet.")
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Message text cannot be empty.")

    cleaned = clean_text(req.text)
    proba = model.predict_proba([cleaned])[0]
    spam_prob = float(proba[1])
    is_spam = spam_prob >= 0.5

    return PredictionResponse(
        label="SPAM" if is_spam else "HAM (Safe)",
        is_spam=is_spam,
        spam_probability=round(spam_prob * 100, 2),
        cleaned_text=cleaned,
    )