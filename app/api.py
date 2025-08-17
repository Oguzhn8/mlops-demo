from fastapi import FastAPI
from app.model_io import get_model
from app.schema import PredictRequest, PredictResponse

app = FastAPI(title="Iris Demo")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model = get_model()
    preds = model.predict(req.rows).tolist()
    return PredictResponse(preds=preds)
