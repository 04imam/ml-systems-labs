import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.inference import InferenceEngine
from app.preprocessing import preprocess


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = InferenceEngine()
    print("ONNX model loaded successfully")
    yield


app = FastAPI(
    title="Fashion-MNIST Inference API",
    description="Lab 10 - Deployment and MLOps",
    version="1.0.0",
    lifespan=lifespan
)


class PredictionRequest(BaseModel):
    image: list[list[float]]


class PredictionResponse(BaseModel):
    prediction: int
    class_name: str
    confidence: float
    probabilities: list[float]
    latency_ms: float


@app.exception_handler(RequestValidationError)
async def validation_handler(request, exc):
    return JSONResponse(
        status_code=400,
        content={"detail": "Invalid input. Expected a 28x28 numeric image."}
    )


@app.get("/")
def root():
    return {
        "application": "Fashion-MNIST Inference API",
        "student": "Imam Hossain",
        "student_id": "73947",
        "lab": 10,
        "documentation": "/docs"
    }


@app.get("/health")
def health(request: Request):
    return {
        "status": "healthy",
        "model": "teacher_fp32.onnx",
        "model_loaded": hasattr(request.app.state, "engine"),
        "runtime": "ONNX Runtime",
        "device": "CPU"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request):
    start = time.perf_counter()

    try:
        tensor = preprocess(payload.image)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    result = request.app.state.engine.predict(tensor)

    result["latency_ms"] = (
        time.perf_counter() - start
    ) * 1000

    from app.monitoring import log_prediction

    log_prediction(payload.image, result)

    return result

