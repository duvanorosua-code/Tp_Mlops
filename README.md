# Clasificación de objetos astronómicos SDSS17 — Proyecto MLOps

Trabajo práctico de Operaciones de Aprendizaje de Máquina I, CEIA-UBA. El proyecto lleva un clasificador multiclase a un entorno contenerizado con orquestación, seguimiento de experimentos, registro de modelos y una API de inferencia.

**Integrantes:** Angie Mariana Marroquin Diaz · Duvan Steven Orozco Suarez

**Revisión documental:** 13 de diciembre de 2026. Compose validó su configuración estática, pero durante esta actualización no se pudo consultar el estado runtime de Docker, `FastAPI`, `MLflow` o `MinIO`. La evidencia histórica se etiqueta como reportada y no confirma el estado actual de servicios o aliases.

## 1. Objetivo

El sistema clasifica observaciones del Sloan Digital Sky Survey Data Release 17 (SDSS DR17) en GALAXY (0), QSO (1) o STAR (2). El dataset público [Stellar Classification Dataset — SDSS17](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17) contiene 100.000 registros y se descarga con `KaggleHub`.

La limpieza elimina `obj_ID`, cuyos valores quedaron truncados en el CSV original; la fila con centinelas -9999; y la columna constante `rerun_ID`. Quedan 99.999 registros. El modelo es un pipeline de scikit-learn con XGBoost y `AstronomyFeatureTransformer`: recibe u, g, r, i, z y redshift; crea cuatro índices de color y `signed_log_redshift`. El transformer acompaña al modelo registrado para compartir las transformaciones entre entrenamiento e inferencia.

## 2. Arquitectura

`Airflow` orquesta extracción, limpieza, entrenamiento, evaluación y registro. `PostgreSQL` guarda metadatos de `Airflow` y `MLflow`. `MinIO` almacena los datos y artefactos S3. `Valkey` sirve de broker Celery. `FastAPI` carga el alias `champion` del Registry y ejecuta inferencias.

```mermaid
flowchart LR
    K[KaggleHub / SDSS17] --> E[Airflow: extracción]
    E --> R[(MinIO: data / raw)]
    R --> C[Airflow: limpieza]
    C --> P[(MinIO: data / processed)]
    P --> T[Airflow: entrenamiento y evaluación]
    T --> M[MLflow Tracking]
    M --> PG[(PostgreSQL: metadatos)]
    M --> A[(MinIO: mlflow / artefactos)]
    M --> V[Model Registry: versiones]
    V --> CH[Alias champion: modelo aprobado]
    CH --> API[FastAPI]
    API --> OUT[Predicción GALAXY / QSO / STAR]
    AF[Airflow Scheduler / Worker] -. orquesta .-> E
    AF -. orquesta .-> C
    AF -. orquesta .-> T
```

`MLflow` recibe runs; `PostgreSQL` conserva metadatos y `MinIO` artefactos. Dentro de Compose, los servicios usan http://mlflow:5000 y http://s3:9000. Desde el host, `MLflow` se publica en el puerto 5001 según `.env.example`.

Los diagramas de docs/diagrams reflejan etapas anteriores: architecture-current muestra SQLite local y architecture-proposed conserva un diseño como propuesta. Este diagrama describe el despliegue contenerizado de `docker-compose.yaml`.

## 3. Estructura

```text
Tp_Mlops/
├── airflow/dags/                 # training, comparison y smoke test
├── airflow/secrets/              # variables/conexiones locales
├── dockerfiles/                  # Airflow, FastAPI, MLflow y PostgreSQL
├── docs/diagrams/                # diagramas de distintas etapas
├── notebooks/                    # notebook original exploratorio
├── scripts/generate_env.py
├── src/                          # extracción, features, modelo, evaluación, pipeline
├── tests/
├── data/ models/ outputs/        # artefactos locales, ignorados por Git
├── docker-compose.yaml
├── pyproject.toml / uv.lock
├── .env.example
├── CHANGELOG.md
└── README.md
```

.env, datos descargados, modelos, resultados, bases SQLite y caches están excluidos por .gitignore. airflow/secrets/variables.yaml contiene nombres/valores no sensibles; connections.yaml está vacío.

| Archivo/módulo | Responsabilidad |
|---|---|
| src/config.py | Dataset, features, clases, hiperparámetros y configuración MLflow. |
| src/data/data_loader.py y src/data/storage.py | Carga KaggleHub y lectura/escritura CSV en MinIO/S3. |
| src/features/preprocessing.py | Limpieza, features, split y fingerprint de comparación. |
| src/models/train.py y src/models/artifacts.py | Pipeline XGBoost y bundle de artefactos. |
| src/models/registry.py | Registro de versiones y política de aliases para el DAG principal. |
| src/evaluation/evaluate.py | Métricas, reporte por clase y matriz de confusión. |
| src/pipelines/training_pipeline.py | Entrenamiento, logging MLflow y entrenamiento pareado. |
| src/validate_model.py | CLI local alternativo. |
| dockerfiles/fastapi/app.py | Aplicación REST, esquema de entrada, carga y predicción. |
| airflow/dags/*.py | Orquestación del pipeline, comparación y smoke test. |

## 4. Requisitos previos

- Docker Desktop con Compose v2, o Docker Engine y Compose v2.
- Recomendado: 8 GB de memoria para Docker y 10 GB libres en disco.
- Git e Internet para imágenes y dataset.
- Python 3.12 y `uv` para tests, CLI y notebook. Python local no es necesario para Compose; sí para generar .env.

| Servicio | Dirección host | Uso |
|---|---|---|
| `Airflow` | http://localhost:8080 | DAGs y logs |
| `MLflow` | http://localhost:5001 | Runs y Registry |
| `MinIO` API | http://localhost:9000 | S3 |
| `MinIO` Console | http://localhost:9001 | Buckets/objetos |
| `FastAPI` | http://localhost:8800 | Inferencia |
| Swagger UI | http://localhost:8800/docs | Prueba interactiva |
| OpenAPI | http://localhost:8800/openapi.json | Esquema de la API |
| `PostgreSQL` | localhost:5432 | Acceso local opcional |
| `Valkey` | Solo red Docker | Broker Celery |

Los puertos host se configuran en `.env.example`; `MLflow` usa puerto interno 5000.

## 5. Preparar entorno

Desde PowerShell:

```powershell
git clone https://github.com/duvanorosua-code/Tp_Mlops.git
Set-Location .\Tp_Mlops
docker version
docker compose version
python scripts/generate_env.py
```

El script lee `.env.example`, crea .env con credenciales aleatorias y clave Fernet válida. Imprime credenciales en consola; no compartas esa salida ni la versionés. .env está ignorado por Git. Para revisar las variables locales usa notepad .env.

La plantilla usa el nombre local airflow para Airflow y placeholders para claves y contraseñas. El script genera las credenciales aleatorias que quedan en .env. Cámbialas según el entorno y no compartas el archivo. El generador no sobrescribe .env sin --force. No regeneres credenciales sobre bases/volúmenes inicializados: `PostgreSQL` y `MinIO` conservan las credenciales originales.

Variables principales: `Airflow` (`AIRFLOW_UID`, AIRFLOW_GID, `AIRFLOW_PROJ_DIR`, AIRFLOW_PORT, `_AIRFLOW_WWW_USER_USERNAME`/PASSWORD y claves Fernet/API); `PostgreSQL` (`PG_USER`, `PG_PASSWORD`, `PG_DATABASE`, PG_PORT); `MLflow` (MLFLOW_PORT, `MLFLOW_S3_ENDPOINT_URL`, `MLFLOW_SERVER_ALLOWED_HOSTS`); `MinIO` (`MINIO_ACCESS_KEY`, `MINIO_SECRET_ACCESS_KEY`, MINIO_PORT, MINIO_PORT_UI, `MLFLOW_BUCKET_NAME`, `DATA_REPO_BUCKET_NAME`); `FastAPI` (`FASTAPI_PORT`). Compose define `MLFLOW_TRACKING_URI` como http://mlflow:5000 para `Airflow` y `FastAPI`. Modelo y alias predeterminados: `sdss17_xgboost` y `champion`. Compose no asigna aliases.

## 6. Docker Compose

Validar, construir y levantar el perfil completo:

```powershell
docker compose --profile all config --quiet
docker compose --profile all up -d --build
docker compose --profile all ps
```

Logs:

```powershell
docker compose --profile all logs --tail 100
docker compose --profile all logs -f airflow-apiserver airflow-scheduler airflow-dag-processor airflow-worker mlflow fastapi
```

Los logs detallados de tareas están en la ejecución de `Airflow`. Para detener servicios sin borrar datos persistentes:

```powershell
docker compose --profile all down
```

El apagado normal conserva db_data y minio_data.

| Perfil | Servicios | Uso |
|---|---|---|
| airflow | `PostgreSQL`, `Valkey`, `MinIO`, buckets, `MLflow`, inicialización y procesos `Airflow` | Orquestación |
| mlflow | `PostgreSQL`, `MinIO`, buckets y `MLflow` | Tracking sin `Airflow` |
| debug | Dependencias, inicialización y airflow-cli | Diagnóstico |
| all | Infraestructura, `Airflow` y `FastAPI` | Entorno completo |

`FastAPI` solo está en el perfil all y depende de `MLflow` healthy. Su healthcheck consulta `GET /`; puede estar healthy sin un modelo cargado.

## 7. Interfaces

`Airflow`: http://localhost:8080 (credenciales locales de .env). `MLflow`: http://localhost:5001 (experimento predeterminado `sdss17-xgboost`). `MinIO` Console: http://localhost:9001 (`MINIO_ACCESS_KEY`/`MINIO_SECRET_ACCESS_KEY` de .env). `FastAPI`: http://localhost:8800. Swagger: http://localhost:8800/docs. El esquema OpenAPI está en http://localhost:8800/openapi.json. Es un entorno académico local sin TLS ni autenticación de producción.

En Airflow se consultan las ejecuciones y logs por DAG. En MLflow, selecciona sdss17-xgboost para ver runs; abre un run para revisar métricas, parámetros y artefactos. En Models se consultan versiones y aliases del Registry.

## 8. Notebooks

El único notebook es `notebooks/AdMq1_TP_Final_Marroquin_Orozco_VF.ipynb`. Tiene 72 celdas, salidas guardadas y celdas de código sin número de ejecución.

| Clase | Objetivo/entrada | Resultados/dependencias | ¿Necesario? |
|---|---|---|---|
| Exploratorio, experimental e histórico | Explora calidad/distribución de SDSS17, features, validación cruzada, compara modelos y busca hiperparámetros. Descarga star_classification.csv con `KaggleHub`. | Tablas, gráficos, métricas CV/evaluación. Jupyter, `KaggleHub`, pandas, NumPy, scikit-learn, XGBoost, LightGBM, SciPy, Matplotlib y Seaborn. | No para Compose, DAGs ni inferencia. |

La primera celda instala dependencias sin fijar versiones; la descarga requiere Internet, por lo que no se garantiza una ejecución idéntica. `pyproject.toml` y `uv.lock` declaran/bloquean el entorno.

```powershell
uv sync --all-groups
uv run jupyter lab notebooks/AdMq1_TP_Final_Marroquin_Orozco_VF.ipynb
```

El notebook no forma parte del flujo operativo: `Airflow` ya implementa extracción, limpieza, entrenamiento y evaluación.

## 9. `Airflow` y DAGs

Los DAG se crean pausados y son manuales (schedule=None). En `Airflow`, seleccionar el DAG, usar Trigger y consultar Graph/Grid y logs de tareas.

### `sdss17_training` — pipeline principal

1. `extract_raw_data` descarga SDSS17 con `KaggleHub` y escribe s3://data/raw/star_classification.csv.
2. `clean_data` elimina la fila centinela y `rerun_ID`; escribe s3://data/processed/sdss17_clean.csv.
3. `train_and_log` hace split estratificado 80/20, entrena/evalúa y registra parámetros, métricas, modelo y artefactos.
4. `register_model` registra o reutiliza la versión del run y aplica promoción.

`sample_size` es null por defecto (dataset completo); un entero de al menos 300 habilita muestra de validación. La política de código solo promueve a `champion` modelos de dataset completo con F1 macro mayor o igual al `champion` actual, o si no existe uno válido; de otro modo asigna `challenger`. Esta promoción es automática por regla: no existe aprobación humana explícita.

La documentación de infraestructura registra un entrenamiento completo previo con 79.999 filas de train, 20.000 de holdout y F1 macro 0.975850. Es evidencia histórica, no una lectura del run actual.

### `sdss17_comparison` — experimento Baseline vs. Challenger

1. `extract_raw_data` guarda una copia en el prefijo `comparisons/{comparison_id}/raw/` del bucket data.
2. `clean_data` guarda la copia limpia en `comparisons/{comparison_id}/processed/`.
3. `train_both_models` toma una muestra estratificada de 1.000 filas y entrena ambos con el mismo split 80/20.
4. `register_versions` registra dos versiones con tags de rol, `comparison_id` y fingerprint.

Este DAG limita ejecuciones simultáneas y no modifica aliases. No es requisito de `FastAPI`. Cada ejecución crea objetos `MinIO`, runs/artefactos `MLflow` y versiones Registry.

#### Resultados comunicados por el equipo

| Candidato | Accuracy | F1 macro | Duración | Versión reportada |
|---|---:|---:|---:|---:|
| Baseline | 0.965 | 0.9616 | 54.8 s | 1 |
| Challenger | 0.970 | 0.9677 | 42.4 s | 2 |

Son resultados reportados de la ejecución real del equipo; no se reconsultaron los runs durante esta edición. Los dos candidatos comparten split. `fingerprint_data_split` calcula SHA-256 de particiones, etiquetas, columnas e índices; `comparison_id` relaciona runs y objetos procesados. Los runs contienen modelos y artefactos de evaluación.

`smoke_test_infra` comprueba importación de src/, acceso `MLflow` y existencia de los buckets data/mlflow desde `Airflow`. No entrena y es opcional.

## 10. `MLflow` y `Model Registry`

El experimento predeterminado `sdss17-xgboost` registra parámetros efectivos, accuracy, F1 macro, reporte/matriz de confusión y modelo. `PostgreSQL` guarda metadatos; el bucket mlflow almacena artefactos. El modelo predeterminado es `sdss17_xgboost`.

En la interfaz de `MLflow`, selecciona el experimento `sdss17-xgboost` para revisar runs, métricas, parámetros y artefactos. En Models, abre `sdss17_xgboost` para consultar versiones, runs asociados y aliases.

`champion` debe apuntar al modelo aprobado para inferencia; `challenger` identifica candidatos del pipeline principal. El DAG de comparación registra Baseline/Challenger sin asignar aliases. La promoción es independiente de esa comparación. El DAG `sdss17_training` sí asigna `champion` automáticamente con la regla de dataset completo/F1; no existe aprobación humana explícita.

**Estado actual de `champion`:** el equipo informa que durante la prueba `FastAPI` apuntó temporalmente a Baseline v1. El estado actual no se pudo consultar al actualizar este README, por lo que no se afirma que siga en v1 ni que haya sido restituido. Antes de presentar inferencia como aprobada, revisa `MLflow` → Models → `sdss17_xgboost` → Aliases. No cambies aliases para ejecutar la comparación.

## 11. `MinIO`

Compose configura los buckets data (raw/processed y prefijos `comparisons/{comparison_id}/`) y mlflow (artefactos de `MLflow`). Los nombres vienen de `DATA_REPO_BUCKET_NAME` y `MLFLOW_BUCKET_NAME`; defaults: data y mlflow. El inicializador los crea idempotentemente. La consola http://localhost:9001 permite revisar objetos con credenciales de .env. `docs/infrastructure.md` registra uso histórico; el contenido actual no se verificó en esta edición.

## 12. `FastAPI` e inferencia

La implementación existente de Mariana está en `dockerfiles/fastapi/app.py`. No requiere notebook ni DAG de comparación. REGISTERED_MODEL_NAME selecciona el nombre del modelo (default `sdss17_xgboost`) y MODEL_ALIAS selecciona el alias (default `champion`). Compose no redefine esos valores. Al iniciar intenta cargar:

```text
models:/sdss17_xgboost@champion
```

`MLflow` resuelve la versión y artefactos; `FastAPI` recibe endpoint y credenciales S3 de Compose. El modelo registrado incluye transformer/código de features.

| Ruta | Función |
|---|---|
| `GET /` | Información básica y modelo cargado, si existe. |
| `GET /health` | Liveness, `model_loaded` y error; no es readiness. |
| `GET /model` | Nombre, alias, versión, run y tags del modelo en memoria. |
| `POST /model/reload` | Recarga desde el alias configurado sin reinicio. |
| `POST /predict` | Predice entre 1 y 1.000 observaciones. |
| `GET /openapi.json` | Esquema generado por FastAPI, consultable también desde Swagger. |

Campos obligatorios: u, g, r, i, z, redshift. Magnitudes: 0 < valor < 100. Redshift: -1 <= valor < 10. Los límites de magnitudes son estrictos.

```json
{
  "observations": [{
    "u": 23.87882,
    "g": 22.2753,
    "r": 20.39501,
    "i": 19.16573,
    "z": 18.79371,
    "redshift": 0.6347936
  }]
}
```

Éxito: `HTTP 200` con model_name, model_version y class_id/class_name. Esquema, tipo, rango o tamaño de lote inválido: `HTTP 422`. Si no existe `champion` o falla la carga, la app sigue arriba; /health indica `model_loaded`=false y /model, /predict y /model/reload responden `HTTP 503` hasta cargar un modelo. El healthcheck Compose consulta `GET /` y no confirma modelo cargado.

Ejemplo de respuesta exitosa:

```json
{"model_name":"sdss17_xgboost","model_version":1,"predictions":[{"class_id":0,"class_name":"GALAXY"}]}
```

En Swagger, ejecutar `POST /model/reload`, consultar `GET /model` y enviar el JSON a `POST /predict`.

```powershell
Invoke-RestMethod -Uri http://localhost:8800/health
Invoke-RestMethod -Method Post -Uri http://localhost:8800/model/reload
Invoke-RestMethod -Uri http://localhost:8800/model
$body = '{"observations":[{"u":23.87882,"g":22.2753,"r":20.39501,"i":19.16573,"z":18.79371,"redshift":0.6347936}]}'
Invoke-RestMethod -Method Post -Uri http://localhost:8800/predict -ContentType "application/json" -Body $body
```

Ejemplo centinela que debe producir 422:

```powershell
$badBody = '{"observations":[{"u":-9999,"g":22.2753,"r":20.39501,"i":19.16573,"z":18.79371,"redshift":0.6347936}]}'
try { Invoke-RestMethod -Method Post -Uri http://localhost:8800/predict -ContentType "application/json" -Body $badBody } catch { [int]$_.Exception.Response.StatusCode }
```

### Pruebas manuales reportadas por el equipo

El equipo informa: construcción/arranque del contenedor; healthcheck; recarga; consulta de metadatos; predicción exitosa desde PowerShell y Swagger; rechazo `HTTP 422` de u=-9999; rechazo 422 de tipo incorrecto; inspección de OpenAPI. También informa que `champion` se asignó temporalmente a Baseline v1 para la prueba inicial. No se repitieron estas verificaciones al redactar esta versión. `docs/infrastructure.md` conserva evidencia histórica de recarga/predicción.

## 13. Tests

```powershell
uv sync --all-groups
uv run pytest -q
```

| Archivo | Tipo y cobertura |
|---|---|
| `tests/test_preprocessing.py` | Unitarias: limpieza, features, clases y split. |
| `tests/test_storage.py` | Unitarias con S3 simulado; no usa `MinIO`. |
| `tests/test_comparison.py` | Mock-only: configuración, split, fingerprint, tags y no mutación de aliases. |
| `tests/test_mlflow_config.py` | Unitarias: URI y experimento. |
| `tests/test_generate_env.py` | Unitaria del generador .env. |
| `tests/test_registry.py` | Integración local SQLite/artefactos temporales: versiones, aliases e idempotencia. |
| `tests/test_api.py` | TestClient con modelo falso y una integración con `MLflow` local temporal/modelo sintético. |

La suite no necesita Docker ni `MLflow`/`MinIO` de Compose. La integración usa un store temporal, no el Registry real. No hay test automatizado que prediga contra `FastAPI` en Docker usando el `champion` y artefactos actuales de `MinIO`.

El repositorio contiene 29 casos de prueba contando por separado los tres valores parametrizados de validación de API.

En una ejecución Windows reportada durante el trabajo, la suite tuvo 22 pasadas y 7 fallidas por `WinError 206` al crear rutas temporales de artefactos `MLflow` demasiado largas. Afectó integraciones API–Registry y Registry; no fueron siete errores de aserción funcional. El resultado puede variar por entorno; repetir con ruta temporal corta. Las pruebas manuales son evidencia separada.

`smoke_test_infra` es la verificación de infraestructura disponible. DAGs y entrenamiento escriben datos/runs/versiones persistentes; no son parte de la suite local.

## 14. Evolución y desarrollo

### Etapa 1 — Análisis

El notebook explora SDSS17, calidad/distribución, features y comparación de modelos. Es antecedente académico, no dependencia de Compose.

### Etapa 2 — Pipeline modular

La lógica se separó en src/data, src/features, src/models, src/evaluation y src/pipelines: `KaggleHub`, limpieza, split reproducible, features, XGBoost, evaluación y artefactos.

### Etapa 3 — `MLflow`

Se añadió tracking local/remoto y Registry para runs, métricas y versiones. El pipeline principal estableció la regla de promoción de `champion` por entrenamiento completo y F1 macro.

### Etapa 4 — Infraestructura

Compose integró `Airflow`, `PostgreSQL`, `MinIO`, `MLflow` y `Valkey`. `Airflow` orquesta el pipeline y `FastAPI` sirve inferencias en perfil all.

### Etapa 5 — Baseline vs. Challenger

`sdss17_comparison` usa split compartido, fingerprint y `comparison_id`, y registra versiones independientes. Los resultados comunicados están en la sección de `Airflow`. Es demostrativo, no requerido por `FastAPI`, y no promueve Challenger.

### Etapa 6 — `FastAPI` de Mariana

Se conservó la implementación existente con health, metadatos, recarga, inferencia, Pydantic y Swagger. Las pruebas manuales reportadas están arriba. Durante ellas, `champion` apuntó temporalmente a Baseline v1; su estado actual no pudo confirmarse.

### Etapa 7 — Inferencia y promoción

La arquitectura objetivo consume `champion` como modelo aprobado: registrar candidatos, evaluar/promover y servir por alias. La comparación no toca el puntero. Hoy `sdss17_training` promueve automáticamente según full-data/F1; aprobación humana no está implementada. Distinguir el objetivo de aprobación del comportamiento vigente.

## 15. Componentes necesarios y experimentales

| Componente | Clasificación | ¿Necesario? |
|---|---|---|
| `PostgreSQL`, `MinIO`, `MLflow` | Infraestructura central | Sí: metadatos y artefactos. |
| `Valkey` y procesos `Airflow` | Orquestación | Sí para DAGs; `FastAPI` no depende directamente de `Airflow`. |
| `sdss17_training` | Pipeline principal | Para reentrenar en `Airflow`; no para iniciar API con modelo disponible. |
| `FastAPI` | Inferencia | Sí para predicciones HTTP. |
| `sdss17_comparison` | Experimento demostrativo | No; registra candidatos sin alias. |
| `smoke_test_infra` | Diagnóstico opcional | No. |
| Notebook exploratorio existente | Exploración/histórico | No; DAGs ejecutan el flujo operativo. |
| tests/ | Verificación local | No para iniciar servicios. |
| `scripts/generate_env.py` | Preparación local | Una vez para entorno nuevo. |
| `src/validate_model.py` | CLI alternativo | Opcional; no reemplaza DAGs en Compose. |

Flujos:
- **A. Levantar:** crear .env, validar Compose y levantar perfil all.
- **B. Reentrenar:** ejecutar `sdss17_training`; genera runs/artefactos/versiones y puede cambiar `champion` por la política.
- **C. Comparar:** ejecutar `sdss17_comparison`; crea objetos, dos runs y dos versiones, sin aliases.
- **D. Predecir:** verificar `champion` aprobado, recargarlo y enviar `POST /predict`.

## 16. Referencias

- fedesoriano, [Stellar Classification Dataset — SDSS17](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17).
- Abdurro'uf et al. (2022), [The Seventeenth Data Release of the Sloan Digital Sky Surveys](https://doi.org/10.3847/1538-4365/ac4414).
- Chen y Guestrin (2016), *XGBoost: A Scalable Tree Boosting System*, KDD.
- [`MLflow`](https://mlflow.org/docs/latest/), [Apache `Airflow`](https://airflow.apache.org/docs/) y [`FastAPI`](https://fastapi.tiangolo.com/).

Proyecto académico. No compartas ni versionés credenciales locales.
