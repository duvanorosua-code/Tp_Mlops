"""Unit tests for CSV I/O through the MinIO-compatible S3 client."""
from io import BytesIO

import pandas as pd

from src.data import storage


class MemoryS3Client:
    """Small in-memory stand-in for boto3's S3 client."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> None:
        self.objects[(Bucket, Key)] = Body

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, BytesIO]:
        return {"Body": BytesIO(self.objects[(Bucket, Key)])}


def test_upload_dataframe_writes_csv_to_bucket(monkeypatch):
    client = MemoryS3Client()
    monkeypatch.setattr(storage, "_client", lambda: client)
    frame = pd.DataFrame({"spec_obj_ID": ["000123"], "class": ["GALAXY"]})

    uri = storage.upload_dataframe(frame, "data", "raw/catalog.csv")

    assert uri == "s3://data/raw/catalog.csv"
    body = client.objects[("data", "raw/catalog.csv")]
    assert b"000123,GALAXY" in body


def test_read_dataframe_preserves_spec_obj_id_as_text(monkeypatch):
    client = MemoryS3Client()
    client.objects[("data", "processed/catalog.csv")] = (
        b"spec_obj_ID,class\n000123,GALAXY\n"
    )
    monkeypatch.setattr(storage, "_client", lambda: client)

    frame = storage.read_dataframe("data", "processed/catalog.csv")

    assert frame.loc[0, "spec_obj_ID"] == "000123"
    assert frame.loc[0, "class"] == "GALAXY"

