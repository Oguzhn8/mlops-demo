from pydantic import BaseModel, Field
from typing import List

class PredictRequest(BaseModel):
    # 4 iris features per row
    rows: List[List[float]] = Field(..., min_items=1)

class PredictResponse(BaseModel):
    preds: List[int]