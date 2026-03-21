from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import re

app = FastAPI(title="Spam Classifier API")

model = None
vectorizer = None

class Message(BaseModel):
    text: str

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

@app.on_event("startup")
def load_model():
    global model, vectorizer
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")

@app.get("/")
def home():
    return {"message": "Spam Classifier API is running"}

@app.post("/predict", summary="Predict if a message is spam")
def predict_spam(message: Message):
    if not message.text.strip():
        raise HTTPException(status_code=400, detail="Empty message")

    try:
        cleaned = clean_text(message.text)
        vector = vectorizer.transform([cleaned])

        prediction = model.predict(vector)[0]
        prob = model.predict_proba(vector)[0][1]

        label = "spam" if prediction == 1 else "not spam"

        return {
            "input": message.text,
            "prediction": label,
            "confidence": round(prob, 3)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
