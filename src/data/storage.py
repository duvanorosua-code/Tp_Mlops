"""Read and write CSV files in the S3 data lake (MinIO in Docker).

boto3 takes the endpoint and credentials from environment variables
(AWS_ENDPOINT_URL_S3, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY), which
docker-compose already defines for the Airflow containers.
"""
import io
import logging

import boto3
import pandas as pd

LOGGER = logging.getLogger(__name__)


def _client():
    return boto3.client("s3")


def upload_dataframe(data: pd.DataFrame, bucket: str, key: str) -> str:
    """Save a DataFrame as CSV in s3://bucket/key and return that URI."""
    buffer = io.StringIO()
    data.to_csv(buffer, index=False)
    _client().put_object(Bucket=bucket, Key=key, Body=buffer.getvalue().encode("utf-8"))
    uri = f"s3://{bucket}/{key}"
    LOGGER.info("Uploaded %d rows to %s", len(data), uri)
    return uri


def read_dataframe(bucket: str, key: str) -> pd.DataFrame:
    """Read a CSV stored in s3://bucket/key."""
    body = _client().get_object(Bucket=bucket, Key=key)["Body"].read()
    data = pd.read_csv(io.BytesIO(body), dtype={"spec_obj_ID": str})
    LOGGER.info("Read %d rows from s3://%s/%s", len(data), bucket, key)
    return data
