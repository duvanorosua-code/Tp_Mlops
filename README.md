# Clasificación de objetos astronómicos SDSS17 — Proyecto MLOps

Trabajo final de **Operaciones de Aprendizaje de Máquina I** (Especialización en
Inteligencia Artificial, FIUBA). Simulamos el trabajo en *ML Models and something
more Inc.*: el clasificador XGBoost desarrollado en Aprendizaje de Máquina se lleva
a un entorno productivo contenerizado, con orquestación, ciclo de vida del modelo
y una API REST.

**Integrantes:** Angie Mariana Marroquin Diaz · Duvan Steven Orozco Suarez

**Nivel implementado:** contenedores (Apache Airflow, MLflow, PostgreSQL, MinIO y
FastAPI en Docker). Los cambios desde la primera entrega están en
[CHANGELOG.md](CHANGELOG.md).

## Contenido

1. [Problema y dataset](#problema-y-dataset)
2. [Arquitectura](#arquitectura)
3. [Requisitos](#requisitos)
4. [Puesta en marcha](#puesta-en-marcha)
5. [Entrenar y registrar el modelo](#entrenar-y-registrar-el-modelo)
6. [Usar la API](#usar-la-api)
7. [Resultados](#resultados)
8. [Desarrollo local y tests](#desarrollo-local-y-tests)
9. [Estructura del repositorio](#estructura-del-repositorio)
10. [Decisiones técnicas y problemas conocidos](#decisiones-técnicas-y-problemas-conocidos)
11. [Detener y limpiar](#detener-y-limpiar)
12. [Referencias](#referencias)

## Problema y dataset

Clasificación supervisada multiclase: a partir de mediciones fotométricas y del
corrimiento al rojo, el modelo asigna cada objeto a **GALAXY (0)**, **QSO (1)** o
**STAR (2)**.

- **Dataset:** [Stellar Classification Dataset — SDSS17](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17)
  (Kaggle, fedesoriano), 100.000 observaciones. Se descarga con KaggleHub; no
  hace falta cuenta para este dataset público.
- **Limpieza:** se descarta `obj_ID` (truncado en el CSV), la fila con valores
  centinela `-9999` y la columna constante `rerun_ID` → 99.999 filas.
- **Features:** las magnitudes `u, g, r, i, z`, los colores `u−g, g−r, r−i, i−z` y
  `sign(redshift)·log1p(|redshift|)`. Se calculan dentro del pipeline de
  scikit-learn (`AstronomyFeatureTransformer`), así que entrenamiento e inferencia
  usan exactamente las mismas fórmulas y la API recibe solo las 6 columnas crudas.
- **Modelo:** XGBoost con los hiperparámetros elegidos en el trabajo original
  (`src/config.py`): 587 árboles, `learning_rate=0.0167`, `max_depth=9`, entre otros.
- **Notebook original:** `notebooks/AdMq1_TP_Final_Marroquin_Orozco_VF.ipynb`.

## Arquitectura

```mermaid
flowchart LR
    KAGGLE[(Kaggle<br/>SDSS17)] --> EXTRACT
    subgraph AIRFLOW[Airflow · DAG sdss17_training]
        EXTRACT[extract_raw_data] --> CLEAN[clean_data] --> TRAIN[train_and_log] --> REGISTER[register_model]
    end
    EXTRACT -- raw/ --> DATA[(MinIO<br/>s3://data)]
    CLEAN -- processed/ --> DATA
    DATA --> TRAIN
    TRAIN -- params, métricas, modelo --> MLFLOW[MLflow Tracking]
    REGISTER -- versión + alias --> REGISTRY[MLflow Model Registry<br/>sdss17_xgboost @champion]
    MLFLOW --> PG[(PostgreSQL)]
    MLFLOW --> ART[(MinIO<br/>s3://mlflow)]
    REGISTRY --> API[FastAPI<br/>/predict]
    CLIENT[Cliente] --> API
```

| Servicio | Rol | URL local |
|---|---|---|
| Airflow 3.0.2 (Celery) | Orquesta el ETL y el entrenamiento | http://localhost:8080 |
| MLflow 3.16.1 | Tracking de experimentos y Model Registry | http://localhost:5001 |
| MinIO | Data lake (`data`) y artefactos de MLflow (`mlflow`) | http://localhost:9001 (consola) |
| PostgreSQL | Metadatos de Airflow y MLflow | localhost:5432 |
| Valkey | Broker de Celery para Airflow | interno |
| FastAPI | Sirve el modelo champion | http://localhost:8800/docs |

Las credenciales de Airflow y MinIO están en `.env` (ver
[Puesta en marcha](#puesta-en-marcha)). Más detalle de perfiles, dependencias y
healthchecks en [docs/infrastructure.md](docs/infrastructure.md).

## Requisitos

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (o Docker
  Engine + Compose v2) con **al menos 6 GB de memoria** asignada (recomendado 8 GB)
  y unos 10 GB libres en disco.
- Python 3.10 o superior, solo para generar `.env` (o [uv](https://docs.astral.sh/uv/)).
- Git y conexión a internet (imágenes Docker y descarga del dataset).

## Puesta en marcha

Los comandos funcionan en macOS, Linux y Windows (PowerShell). En Windows usar
`python` en lugar de `python3`.

```bash
git clone https://github.com/duvanorosua-code/Tp_Mlops.git
cd Tp_Mlops

# 1. Crear .env con credenciales aleatorias (imprime usuario y contraseña de Airflow y MinIO)
python3 scripts/generate_env.py

# 2. Construir y levantar todos los servicios (la primera vez tarda 10-15 minutos)
docker compose --profile all up -d --build

# 3. Esperar a que todos los servicios estén "healthy"
docker compose --profile all ps
```

> Las credenciales impresas en el paso 1 quedan guardadas en `.env`
> (`_AIRFLOW_WWW_USER_*` para Airflow, `MINIO_*` para MinIO). `.env` no se versiona.

## Entrenar y registrar el modelo

1. Entrar a Airflow (http://localhost:8080) con el usuario de `.env`.
2. Activar el DAG **`sdss17_training`** y ejecutarlo con **Trigger**.
   - `sample_size` **vacío** → entrena con el dataset completo (modelo final).
   - `sample_size` = un número (mín. 300) → muestra estratificada para pruebas rápidas.
3. Las cuatro tareas tardan unos 2 minutos en total con el dataset completo.

| Tarea | Qué hace |
|---|---|
| `extract_raw_data` | Descarga el CSV (caché de KaggleHub) y lo guarda en `s3://data/raw/` |
| `clean_data` | Aplica la limpieza del notebook y guarda `s3://data/processed/` |
| `train_and_log` | Split estratificado 80/20, entrena XGBoost, evalúa y registra parámetros, métricas, matriz de confusión y el modelo en MLflow |
| `register_model` | Crea una versión de `sdss17_xgboost` y aplica la política champion/challenger |

**Política champion/challenger** (`src/models/registry.py`):

- La versión nueva pasa a **`@champion`** solo si se entrenó con el **dataset
  completo** y su **F1 macro** es mayor o igual al del champion actual.
- Si no, queda como **`@challenger`**. Los modelos entrenados con una muestra nunca
  son champion: su F1 se mide sobre otro holdout y no es comparable.
- El registro es **idempotente**: si la tarea se reintenta, reutiliza la versión
  de ese run en lugar de duplicarla.

Para verlo en MLflow (http://localhost:5001): seleccionar **Model training** arriba
a la izquierda y abrir **Model registry → `sdss17_xgboost`**.

El DAG `smoke_test_infra` es opcional: verifica que Airflow accede a `src/`,
MLflow y MinIO.

## Usar la API

La API carga `models:/sdss17_xgboost@champion` al iniciar. Si se levanta antes del
primer entrenamiento, arranca igual y `/predict` responde 503 hasta que haya un
champion: después de entrenar, recargarlo sin reiniciar el contenedor.

```bash
# Cargar el champion actual (también después de cada entrenamiento nuevo)
curl -X POST http://localhost:8800/model/reload

# Clasificar observaciones (6 columnas crudas)
curl -X POST http://localhost:8800/predict \
  -H "Content-Type: application/json" \
  -d '{"observations":[{"u":23.87882,"g":22.2753,"r":20.39501,"i":19.16573,"z":18.79371,"redshift":0.6347936}]}'
```

Respuesta:

```json
{"model_name":"sdss17_xgboost","model_version":1,"predictions":[{"class_id":0,"class_name":"GALAXY"}]}
```

En PowerShell:

```powershell
Invoke-RestMethod -Method Post http://localhost:8800/model/reload
$body = '{"observations":[{"u":23.87882,"g":22.2753,"r":20.39501,"i":19.16573,"z":18.79371,"redshift":0.6347936}]}'
Invoke-RestMethod -Method Post http://localhost:8800/predict -ContentType "application/json" -Body $body
```

| Endpoint | Descripción |
|---|---|
| `GET /health` | Estado del servicio y si hay un modelo cargado |
| `GET /model` | Nombre, versión, run, F1 macro y `full_training` del champion cargado |
| `POST /model/reload` | Recarga el champion desde el Model Registry |
| `POST /predict` | Clasifica de 1 a 1.000 observaciones |

Validaciones: las seis columnas son obligatorias y numéricas; las magnitudes deben
estar entre 0 y 100 (rechaza el centinela `-9999`) y el redshift entre −1 y 10.
Una entrada inválida responde 422. La documentación interactiva está en
http://localhost:8800/docs.

## Resultados

Modelo final: `sdss17_xgboost` v1 `@champion`, entrenado por el DAG con el dataset
completo (79.999 filas de entrenamiento y 20.000 de evaluación, split estratificado,
`random_state=42`).

| Métrica (holdout 20 %) | Valor |
|---|---:|
| F1 macro | 0.9759 |

El entrenamiento es reproducible: dos ejecuciones desde cero (6 y 12 de diciembre)
dieron el mismo F1 macro, 0.975850. El reporte por clase y la matriz de confusión
de cada corrida quedan en MLflow, en los artefactos `evaluation/`. Estas métricas
no se comparan directamente con las del notebook original, que usó otro flujo de
partición.

## Desarrollo local y tests

Para correr el código fuera de Docker se usa [uv](https://docs.astral.sh/uv/) con
Python 3.12. En macOS, XGBoost necesita OpenMP: `brew install libomp`.

```bash
uv sync
uv run pytest -q        # 23 tests; no descargan datos ni requieren servicios
```

El pipeline también corre desde la línea de comandos. Sin variables de entorno usa
MLflow local (SQLite en `mlflow.db`):

```bash
uv run python -m src.validate_model --sample-size 1000      # muestra rápida
uv run python -m src.validate_model --full-data --register  # dataset completo + registry
```

Para registrar contra el MLflow de Docker, exportar antes las variables
(macOS/Linux; los valores `MINIO_*` están en `.env`):

```bash
export MLFLOW_TRACKING_URI=http://localhost:5001
export MLFLOW_S3_ENDPOINT_URL=http://localhost:9000
export AWS_ACCESS_KEY_ID=<MINIO_ACCESS_KEY>
export AWS_SECRET_ACCESS_KEY=<MINIO_SECRET_ACCESS_KEY>
```

| Archivo de tests | Qué cubre |
|---|---|
| `test_preprocessing.py` | Limpieza, fórmulas, orden de features, mapeo de clases, muestreo |
| `test_mlflow_config.py` | Tracking URI y experimento desde variables de entorno |
| `test_registry.py` | Alias champion/challenger, idempotencia, regla `full_training`, carga del champion |
| `test_api.py` | Validaciones 422, 503 sin modelo, predicción end-to-end con el registry |
| `test_generate_env.py` | `.env` generado completo y con clave Fernet válida |

## Estructura del repositorio

```text
Tp_Mlops/
├── airflow/
│   ├── dags/
│   │   ├── sdss17_training.py     # ETL + entrenamiento + Model Registry
│   │   └── smoke_test_infra.py    # verificación de infraestructura
│   └── secrets/                   # variables y conexiones de Airflow
├── dockerfiles/                   # imágenes de Airflow, MLflow, PostgreSQL y FastAPI
│   └── fastapi/app.py             # API de predicción
├── docs/
│   ├── infrastructure.md          # perfiles, dependencias y evidencias
│   └── diagrams/                  # diagramas de la primera entrega
├── notebooks/                     # notebook original de Aprendizaje de Máquina
├── scripts/generate_env.py        # genera .env
├── src/
│   ├── config.py                  # features, hiperparámetros, nombres MLflow
│   ├── data/                      # carga (KaggleHub) y lectura/escritura en MinIO
│   ├── features/preprocessing.py  # limpieza, features y split
│   ├── models/                    # entrenamiento, bundle, predicción y registry
│   ├── evaluation/evaluate.py     # métricas y matriz de confusión
│   ├── pipelines/training_pipeline.py
│   └── validate_model.py          # CLI
├── tests/
├── docker-compose.yaml
├── .env.example
├── pyproject.toml / uv.lock
├── CHANGELOG.md
└── README.md
```

## Decisiones técnicas y problemas conocidos

- **DAG como capa fina:** cada tarea llama a funciones de `src/` que también se
  pueden ejecutar sin Airflow. Entre tareas solo viajan rutas de S3 (XCom), nunca
  DataFrames.
- **Modelo autocontenido:** el pipeline se registra con `code_paths=["src"]`, así
  la API no necesita el código del proyecto. MLflow 3.16 serializa con skops, por
  lo que el transformer y las clases de XGBoost se declaran como tipos confiables.
- **Versiones alineadas:** Airflow (donde se entrena) y FastAPI (donde se carga)
  usan las mismas versiones exactas de numpy, pandas, scikit-learn y xgboost.
- **Problema conocido de Airflow 3.0.2:** reejecutar una tarea con **Clear** puede
  dejarla colgada (error 422 del API server). Usar **Trigger**; si ocurre:
  `docker compose --profile all restart airflow-worker airflow-scheduler`.
- **Credenciales:** solo para desarrollo local; `.env` está en `.gitignore`. Si se
  regenera `.env` con volúmenes existentes, borrar los volúmenes (siguiente sección).

## Detener y limpiar

```bash
docker compose --profile all down              # detiene; conserva datos y modelos
docker compose --profile all down --volumes    # borra también bases y buckets (empezar de cero)
```

## Referencias

1. fedesoriano. [Stellar Classification Dataset — SDSS17](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17). Kaggle.
2. Abdurro'uf et al. (2022). [The Seventeenth Data Release of the Sloan Digital Sky Surveys](https://doi.org/10.3847/1538-4365/ac4414).
3. Chen, T. y Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of KDD*.
4. Ambiente base de la materia: [facundolucianna/amq2-service-ml](https://github.com/facundolucianna/amq2-service-ml).
5. [MLflow](https://mlflow.org/docs/latest/) · [Apache Airflow](https://airflow.apache.org/docs/) · [FastAPI](https://fastapi.tiangolo.com/).

Proyecto académico. El uso del dataset debe respetar las condiciones de su fuente.
