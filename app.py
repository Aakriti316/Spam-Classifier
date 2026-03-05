from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import re

# Load model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

app = FastAPI(title="Spam Classifier API")

class Message(BaseModel):
    text: str

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

@app.get("/")
def home():
    return {"message": "Spam Classifier API is running"}

@app.post("/predict")
def predict_spam(message: Message):
    cleaned = clean_text(message.text)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]

    return {
        "input": message.text,
        "prediction": prediction
    }

#  This for FastAPI   