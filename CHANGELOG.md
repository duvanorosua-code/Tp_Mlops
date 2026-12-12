# Changelog

Cambios del proyecto entre la primera entrega y la entrega final. El formato sigue
[Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/).

## [1.0.0] - 2026-12-13 — Entrega final (nivel contenedores)

### Agregado
- **Infraestructura en Docker Compose** basada en el ambiente de la materia
  (`amq2-service-ml`): Airflow 3.0.2 (Celery), MLflow 3.16.1 con PostgreSQL y
  artefactos en MinIO, Valkey y FastAPI. `src/` se monta en los contenedores de
  Airflow, de modo que los DAGs son una capa fina sobre el código existente.
- **DAG `sdss17_training`** con cuatro tareas:
  `extract_raw_data` (Kaggle → `s3://data/raw/`), `clean_data`
  (→ `s3://data/processed/`), `train_and_log` (entrenamiento, evaluación y
  tracking en MLflow) y `register_model` (Model Registry). Parámetro
  `sample_size`: vacío entrena con el dataset completo; un número usa una muestra.
- **DAG `smoke_test_infra`** que verifica el acceso a `src/`, MLflow y MinIO.
- **Model Registry** (`sdss17_xgboost`) con política champion/challenger: solo un
  modelo entrenado con el dataset completo y con F1 macro mayor o igual al del
  champion actual recibe `@champion`; el resto queda como `@challenger`.
- **Modelo MLflow** con firma, ejemplo de entrada y `code_paths`: cualquier
  servicio lo carga sin tener el proyecto instalado.
- **API FastAPI** que carga `models:/sdss17_xgboost@champion` al iniciar y expone
  `GET /health`, `GET /model`, `POST /model/reload` y `POST /predict`
  (validación de entradas, errores 422/503).
- **`scripts/generate_env.py`**: genera `.env` con credenciales aleatorias y una
  clave Fernet válida en macOS, Linux y Windows.
- **Tests**: de 5 a 23. Nuevos: configuración de MLflow, entrenamiento con
  dataset completo, Model Registry (alias, idempotencia, regla de
  `full_training`), carga del champion con predicciones idénticas al original,
  API (validaciones, 503, predicción end-to-end con el registry) y generador de `.env`.
- `CHANGELOG.md` y `docs/infrastructure.md`.

### Cambiado
- MLflow 2.22.5 → **3.16.1**, la misma versión del servidor.
- El tracking URI y el experimento se leen de variables de entorno; sin ellas, el
  modo local con SQLite sigue funcionando.
- El modelo final se entrena con el **dataset completo** (99.999 filas, holdout
  estratificado del 20 %) en lugar de una muestra de 5.000.
- Versiones exactas e iguales de numpy, pandas, scikit-learn y xgboost en
  Airflow, FastAPI y `uv.lock`.
- Credenciales fuera del código: `docker-compose.yaml` las exige desde `.env`;
  healthchecks y dependencias entre servicios ajustados.
- README reescrito: integrantes, comandos para cualquier sistema operativo y
  estado real del proyecto. Las corridas se nombran `sdss17-xgb-full-*` o
  `sdss17-xgb-sample-*`.

### Corregido
- **pyOpenSSL**: la imagen de Airflow traía pyOpenSSL 25.1, incompatible con el
  `cryptography` que instala MLflow 3.16 (`module 'lib' has no attribute
  'GEN_EMAIL'`). Se fijó `pyopenssl>=26.0`.
- **Permisos en Airflow**: el pipeline escribía copias locales en una carpeta
  de solo lectura dentro del contenedor; ahora se configuran con
  `SDSS17_LOCAL_ARTIFACTS_DIR`.
- **skops**: MLflow 3.16 rechaza cargar clases no declaradas; se declararon el
  transformer y las clases de XGBoost como tipos confiables.
- **Champion duplicado**: un reintento de `register_model` registraba otra
  versión del mismo run. El registro ahora es idempotente por `run_id`.
- **Comparación injusta de F1**: un modelo entrenado con una muestra podía
  superar al del dataset completo por azar. Solo los modelos con
  `full_training=true` pueden ser champion o servir de referencia.
- Al promover una versión a champion se le quita el alias challenger.

### Problemas conocidos
- En Airflow 3.0.2, reejecutar una tarea con **Clear** puede dejarla colgada
  (error 422 del API server, `'body' Field required`). Usar **Trigger**; si
  ocurre, `docker compose --profile all restart airflow-worker airflow-scheduler`.
- En macOS, correr el pipeline fuera de Docker requiere `brew install libomp`
  para XGBoost.

## [0.1.0] - 2026-11-22 — Primera entrega

- Pipeline modular en `src/` (carga, limpieza, features, entrenamiento,
  evaluación, serialización) a partir del notebook de Aprendizaje de Máquina.
- Corrida de validación con una muestra de 5.000 filas registrada en MLflow
  local (SQLite).
- 5 tests de preprocesamiento.
