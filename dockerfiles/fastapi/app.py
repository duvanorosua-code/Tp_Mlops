"""API de predicción SDSS17 (placeholder del paso 1).

Por ahora solo expone un health check para validar que el contenedor levanta.
El endpoint /predict con el modelo champion de MLflow se agrega en el paso 5.
"""
from fastapi import FastAPI

app = FastAPI(title="SDSS17 Stellar Classification API", version="0.1.0")


@app.get("/")
def health() -> dict[str, str]:
    return {"status": "ok", "detail": "API en construcción: /predict llega en el paso 5"}
