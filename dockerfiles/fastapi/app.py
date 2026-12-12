"""REST API that serves the SDSS17 champion model (GALAXY / QSO / STAR).

The model is loaded once at startup from the MLflow Model Registry
(``models:/<REGISTERED_MODEL_NAME>@champion``). The registered model bundles
the feature transformer and the project code (``code_paths``), so this
service only receives the six raw photometric columns.

Endpoints:
    GET  /               basic service info
    GET  /health         liveness + whether a model is loaded
    GET  /model          name, version and run of the loaded champion
    POST /model/reload   reload the current champion (after a new training)
    POST /predict        classify one or more observations
"""
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger("uvicorn.error")

MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "sdss17_xgboost")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
RAW_FEATURES = ["u", "g", "r", "i", "z", "redshift"]
# Same alphabetical LabelEncoder mapping used in training (src/config.py).
CLASS_NAMES = {0: "GALAXY", 1: "QSO", 2: "STAR"}
MAX_BATCH = 1000

STATE: dict[str, Any] = {"model": None, "info": None, "error": None}


def load_champion() -> tuple[Any, dict[str, Any]]:
    """Load the model under MODEL_ALIAS and describe its registry version."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    client = MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    info = {
        "name": MODEL_NAME,
        "alias": MODEL_ALIAS,
        "version": int(version.version),
        "run_id": version.run_id,
        "f1_macro": version.tags.get("f1_macro"),
        "full_training": version.tags.get("full_training"),
    }
    return model, info


def refresh_model() -> None:
    """Try to (re)load the champion; keep the service up if it is not available."""
    try:
        model, info = load_champion()
    except Exception as exc:  # noqa: BLE001 - report any loading problem via /health
        logger.warning("Could not load %s@%s: %s", MODEL_NAME, MODEL_ALIAS, exc)
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        return
    STATE.update(model=model, info=info, error=None)
    logger.info("Loaded %s v%s (@%s)", info["name"], info["version"], MODEL_ALIAS)


@asynccontextmanager
async def lifespan(_: FastAPI):
    refresh_model()
    yield


app = FastAPI(
    title="SDSS17 Stellar Classification API",
    description=(
        "Clasifica observaciones del SDSS DR17 en GALAXY, QSO o STAR con el "
        "modelo champion registrado en MLflow."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class Observation(BaseModel):
    """Raw photometric magnitudes (u, g, r, i, z) and redshift of one object."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {"u": 23.87882, "g": 22.2753, "r": 20.39501,
                        "i": 19.16573, "z": 18.79371, "redshift": 0.6347936}
        }
    )

    u: float = Field(..., gt=0, lt=100, description="Magnitud en el filtro ultravioleta")
    g: float = Field(..., gt=0, lt=100, description="Magnitud en el filtro verde")
    r: float = Field(..., gt=0, lt=100, description="Magnitud en el filtro rojo")
    i: float = Field(..., gt=0, lt=100, description="Magnitud en el infrarrojo cercano")
    z: float = Field(..., gt=0, lt=100, description="Magnitud en el infrarrojo")
    redshift: float = Field(..., ge=-1, lt=10, description="Corrimiento al rojo")


class PredictRequest(BaseModel):
    observations: list[Observation] = Field(..., min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    class_id: int
    class_name: str


class PredictResponse(BaseModel):
    model_name: str
    model_version: int
    predictions: list[Prediction]


def _require_model() -> Any:
    if STATE["model"] is None:
        raise HTTPException(
            status_code=503,
            detail=(f"No hay modelo {MODEL_NAME}@{MODEL_ALIAS} cargado. "
                    "Entrenar y registrar con el DAG sdss17_training y luego "
                    f"llamar a POST /model/reload. Error: {STATE['error']}"),
        )
    return STATE["model"]


@app.get("/")
def root() -> dict[str, Any]:
    return {"service": "sdss17-api", "docs": "/docs", "model": STATE["info"]}


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": STATE["model"] is not None,
        "error": STATE["error"],
    }


@app.get("/model")
def model_info() -> dict[str, Any]:
    _require_model()
    return STATE["info"]


@app.post("/model/reload")
def reload_model() -> dict[str, Any]:
    refresh_model()
    _require_model()
    return STATE["info"]


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    model = _require_model()
    frame = pd.DataFrame([obs.model_dump() for obs in request.observations],
                         columns=RAW_FEATURES)
    class_ids = [int(value) for value in model.predict(frame)]
    return PredictResponse(
        model_name=STATE["info"]["name"],
        model_version=STATE["info"]["version"],
        predictions=[Prediction(class_id=c, class_name=CLASS_NAMES[c]) for c in class_ids],
    )
