
import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

app = FastAPI(title="Ticket Classification API")

MODEL_PATH = "./saved_distilbert_model"

# Load model and tokenizer only once
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()

class PredictionRequest(BaseModel):
    text: str = Field(min_length=1)

@app.post("/predict")
def predict(request: PredictionRequest):

    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = F.softmax(outputs.logits, dim=1)

    confidence, predicted_class = torch.max(probabilities, dim=1)

    label = model.config.id2label[predicted_class.item()]

    return {
        "label": label,
        "confidence": round(confidence.item(), 4)
    }

@app.get("/")
def home():
    return {"message": "Ticket Classification API is running!"}
