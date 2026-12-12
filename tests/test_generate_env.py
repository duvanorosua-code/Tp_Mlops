"""The .env generator fills every placeholder and yields a valid Fernet key."""
import base64
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("generate_env", ROOT / "scripts" / "generate_env.py")
generate_env = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generate_env)


def test_all_placeholders_replaced_with_valid_values():
    template = (ROOT / ".env.example").read_text(encoding="utf-8")
    content, generated = generate_env.build_env(template)

    assert "CHANGE_ME" not in content and "REPLACE_WITH" not in content
    assert len(base64.urlsafe_b64decode(generated["AIRFLOW_FERNET_KEY"])) == 32
    assert len(generated["MINIO_SECRET_ACCESS_KEY"]) >= 8
    assert "MLFLOW_PORT=5001" in content  # non-secret values are kept
