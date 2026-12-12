# Infraestructura local con Docker Compose

> Estado al 12 de diciembre de 2026. Se validó el flujo completo desde un entorno limpio: arranque y salud de los servicios, DAG `sdss17_training` (ETL a MinIO, entrenamiento, tracking y Model Registry) y predicción con la API FastAPI usando el modelo `@champion`.

## Arquitectura implementada

| Servicio | Función y estado |
|---|---|
| PostgreSQL | Backend de metadatos de Airflow y MLflow; saludable. |
| Redis/Valkey | Broker Celery para Airflow; saludable y accesible desde el Worker. |
| MinIO | Almacenamiento S3 local; saludable, con los buckets mlflow y data. |
| MLflow 3.16.1 | Tracking con backend PostgreSQL y artefactos en mlflow; saludable. |
| Airflow 3.0.2 API Server | Interfaz/API local en 8080; saludable. |
| Airflow Scheduler | Planificación; saludable. |
| Airflow DAG Processor | Procesamiento de DAGs; saludable. |
| Airflow Triggerer | Tareas diferibles; saludable. |
| Airflow Celery Worker | Conectado a Redis, ready y saludable. |
| FastAPI | En el perfil all; carga `models:/sdss17_xgboost@champion` y expone `/health`, `/model`, `/model/reload` y `/predict`; saludable. |

Las imágenes Docker necesarias se construyeron correctamente antes de estas pruebas.

## Perfiles Docker Compose

| Perfil | Servicios incluidos | Uso |
|---|---|---|
| airflow | PostgreSQL, Redis/Valkey, MinIO, create_s3_buckets, MLflow, airflow-init y API Server, Scheduler, DAG Processor, Triggerer y Worker | Orquestación; el DAG usa el hostname mlflow. |
| mlflow | PostgreSQL, MinIO, create_s3_buckets y MLflow | Tracking y artefactos sin Airflow ni Redis. |
| debug | Dependencias, airflow-init y airflow-cli | Comandos CLI sin iniciar los procesos permanentes de Airflow. |
| all | Servicios de airflow y FastAPI | Composición completa (la que se usa en la entrega). |

Puertos locales de ejemplo: Airflow 8080, MLflow 5001 (interno 5000), MinIO API 9000, MinIO Console 9001 y PostgreSQL 5432. El puerto host de MLflow se configura mediante MLFLOW_PORT.

## Variables locales y arranque

Genera `.env` desde la plantilla con credenciales aleatorias (macOS, Linux o Windows; en Windows usar `python` en lugar de `python3`):

```bash
python3 scripts/generate_env.py
docker compose --profile all config --quiet
docker compose --profile all up -d --build
docker compose --profile all ps
```

El script reemplaza cada valor CHANGE_ME o REPLACE_WITH, genera una clave Fernet válida, ajusta `AIRFLOW_UID` en macOS/Linux e imprime los usuarios de Airflow y MinIO. Si se regenera `.env` sobre volúmenes existentes, PostgreSQL y MinIO conservan las credenciales anteriores: en ese caso usar `docker compose --profile all down --volumes`.

.env está excluido por Git y no debe compartirse. Genera una clave Fernet válida y claves aleatorias distintas para la API/JWT y la sesión de Airflow. Usa contraseñas únicas para PostgreSQL, el usuario inicial de Airflow y MinIO. La contraseña de PostgreSQL debe ser válida en una URL o estar codificada para URL.

Con el perfil airflow, Airflow está en http://localhost:8080 y MLflow en http://localhost:5001. El usuario inicial de Airflow se configura en .env. Consulta docker-compose.yaml para los detalles de servicios y dependencias de cada perfil.

## Dependencias e inicialización

PostgreSQL persiste en db_data. En un volumen nuevo, dockerfiles/postgres/mlflow.sql crea mlflow_db para MLflow; PG_DATABASE es la base de Airflow. PostgreSQL no vuelve a ejecutar scripts de inicialización cuando el volumen ya contiene datos. airflow-init migra el esquema de metadatos y crea el usuario inicial. `docker compose --profile all down --volumes` borra bases y buckets: usarlo solo para empezar desde cero.

Redis/Valkey es el broker de Celery. El Worker se conecta al servicio redis por la red Docker; Scheduler, DAG Processor y Triggerer son procesos separados.

MinIO expone http://s3:9000. create_s3_buckets espera a MinIO healthy, configura el alias mc y crea mlflow y data mediante mc mb --ignore-existing. La operación es idempotente; fallos de conexión, autenticación o creación hacen fallar el inicializador.

MLflow espera PostgreSQL, MinIO y la inicialización exitosa de buckets. Usa PostgreSQL con postgresql+psycopg y almacena artefactos en s3://mlflow/. Airflow espera PostgreSQL, Redis/Valkey, MinIO, buckets, MLflow healthy y airflow-init completado. El Worker también espera al API Server healthy. FastAPI espera a MLflow y no depende de Airflow.

## Healthchecks

- PostgreSQL: pg_isready.
- Redis/Valkey: valkey-cli ping.
- MinIO: mc ready local.
- MLflow: petición HTTP; no comprueba por sí sola escrituras S3.
- Airflow API Server: /api/v2/version.
- Scheduler: /health en el puerto 8974.
- DAG Processor y Triggerer: airflow jobs check.
- Celery Worker: celery --app airflow.providers.celery.executors.celery_executor.app inspect ping -d celery@$HOSTNAME. Requiere control remoto habilitado. El primer check puede ejecutarse antes de que el Worker se registre; los siguientes confirmaron pong.

## Estado de integración

| Estado | Componentes y evidencia |
|---|---|
| Implementado | Compose, perfiles, servicios, dependencias, persistencia, buckets, tracking PostgreSQL/S3, healthchecks, DAG de entrenamiento, Model Registry y API de predicción. |
| Validado | Configuración Compose, imágenes construidas, inicio y salud de servicios, migraciones y usuario inicial de Airflow, HTTP 200, artefacto MLflow recuperado desde MinIO mediante boto3 y ping Celery pong. |
| Validado (12 dic) | Flujo completo desde volúmenes vacíos: DAG `sdss17_training` en verde, CSV crudo y procesado en `s3://data`, run en MLflow, `sdss17_xgboost` v1 con alias `@champion` y predicción correcta desde la API. |

### Evidencias realizadas el 9 de diciembre de 2026

1. docker compose --profile airflow config --quiet terminó correctamente.
2. PostgreSQL inició y quedaron disponibles las bases necesarias para Airflow y MLflow.
3. Redis/Valkey inició y quedó saludable, disponible para Celery.
4. MinIO quedó saludable; el inicializador creó los buckets mlflow y data.
5. MLflow 3.16.1 alcanzó estado healthy.
6. La prueba MLflow → MinIO creó experimento y run, registró y recuperó parámetros y métricas, almacenó un artefacto y recuperó su contenido del bucket mlflow mediante boto3.
7. airflow-init terminó con código 0 tras migrar los metadatos y crear el usuario inicial.
8. Airflow API Server respondió HTTP 200.
9. Scheduler, DAG Processor y Triggerer alcanzaron estado healthy.
10. Celery Worker se conectó a Redis, quedó ready y respondió pong.
11. El healthcheck se corrigió para usar exclusivamente el módulo del proveedor compatible con Airflow 3.0.2; start_period se conservó.
12. Las imágenes Docker de los servicios se construyeron correctamente antes de estas comprobaciones.

### Evidencias realizadas el 12 de diciembre de 2026 (entorno limpio)

1. `.env` generado con `scripts/generate_env.py`; `docker compose --profile all down --volumes` y `up -d --build` desde cero.
2. Todos los servicios alcanzaron estado healthy; `GET /health` de la API respondió `model_loaded: false` (todavía sin modelo).
3. DAG `sdss17_training` con `sample_size` vacío (dataset completo): `extract_raw_data`, `clean_data`, `train_and_log` (44 s) y `register_model` en verde.
4. MLflow: run con origen `airflow` y `sdss17_xgboost` v1 con alias `@champion`, `full_training=true`, F1 macro 0.975850 (idéntico a la corrida del 6 de diciembre: el entrenamiento es reproducible).
5. `POST /model/reload` cargó v1 y `POST /predict` clasificó la primera fila del dataset como GALAXY (su clase real).

La política champion/challenger (una corrida con `sample_size=2000` queda como `@challenger`) y la idempotencia del registro se validaron el 6 de diciembre y están cubiertas por tests automáticos.

## Persistencia y alcance

db_data y minio_data persisten entre reinicios. Esta configuración es para desarrollo académico local y no incluye TLS ni gestión de secretos de producción.
