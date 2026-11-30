# Captcha Solver Server — Boss-র জন্য, কোডিং জানতে হবে না
# FastAPI + CLIP: ছবি + লেখা (যেমন "elephant", "forest") পাঠালে বলে দেয় ছবিটা মিলছে কি না
# MobileNet-এর চেয়ে ভালো, কারণ CLIP লেখা-ছবির মিল বোঝে, শুধু আসল ফটো চেনে না

import base64, io, os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel

app = FastAPI(title="Captcha Solver Server")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_model = None
_processor = None

def get_model():
    global _model, _processor
    if _model is None:
        _model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        _processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        _model.eval()
    return _model, _processor

class SolveRequest(BaseModel):
    image: str  # base64, data:image/...;base64,.... আকারেও চলবে
    targets: list[str]  # যেমন ["elephant", "forest"]

class SolveResponse(BaseModel):
    match: bool
    best: str
    scores: dict

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/solve", response_model=SolveResponse)
def solve(req: SolveRequest):
    model, processor = get_model()
    b64 = req.image.split(",", 1)[-1]
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    # প্রতিটা target-এর জন্য একটা করে বাক্য বানাই — CLIP এভাবে ভালো বোঝে
    texts = [f"a photo of {t}" for t in req.targets]
    inputs = processor(text=texts, images=img, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = model(**inputs)
        probs = out.logits_per_image.softmax(dim=1)[0].tolist()
    scores = {t: round(float(p), 4) for t, p in zip(req.targets, probs)}
    best = max(scores, key=scores.get)
    # 0.30-এর উপরে হলে মিল ধরো — ছোট ছবির জন্য threshold কম রাখা
    match = scores[best] >= 0.30
    return {"match": match, "best": best, "scores": scores}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
