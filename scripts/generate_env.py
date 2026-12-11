"""Create .env from .env.example with random local credentials.

Works on macOS, Linux and Windows (only the Python standard library):

    python scripts/generate_env.py          # or: uv run python scripts/generate_env.py
    python scripts/generate_env.py --force  # overwrite an existing .env

Every CHANGE_ME / REPLACE_WITH value gets a random value, the Fernet key is
valid for Airflow and, on macOS/Linux, AIRFLOW_UID is set to the current user.
The values are for local development only; .env is excluded by .gitignore.
"""
import argparse
import base64
import os
import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / ".env.example"
TARGET = ROOT / ".env"


def random_value(key: str) -> str:
    if key == "AIRFLOW_FERNET_KEY":
        return base64.urlsafe_b64encode(os.urandom(32)).decode()
    if key == "MINIO_ACCESS_KEY":
        return "minio-" + secrets.token_hex(4)
    # token_urlsafe only uses [A-Za-z0-9_-]: safe inside PostgreSQL URLs.
    return secrets.token_urlsafe(24)


def build_env(template: str) -> tuple[str, dict[str, str]]:
    generated: dict[str, str] = {}
    lines = []
    for line in template.splitlines():
        match = re.match(r"^([A-Z_][A-Z0-9_]*)=(.*)$", line)
        if match:
            key, value = match.groups()
            if value.startswith(("CHANGE_ME", "REPLACE_WITH")):
                value = random_value(key)
                generated[key] = value
            elif key == "AIRFLOW_UID" and hasattr(os, "getuid"):
                value = str(os.getuid())
            line = f"{key}={value}"
        lines.append(line)
    return "\n".join(lines) + "\n", generated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite an existing .env")
    args = parser.parse_args()
    if TARGET.exists() and not args.force:
        print(f"{TARGET.name} ya existe; usa --force para regenerarlo "
              "(si cambias credenciales, recrea los volúmenes con "
              "`docker compose --profile all down --volumes`).")
        return 1
    content, generated = build_env(TEMPLATE.read_text(encoding="utf-8"))
    TARGET.write_text(content, encoding="utf-8")
    print(f"{TARGET.name} creado con {len(generated)} credenciales aleatorias.")
    user = re.search(r"^_AIRFLOW_WWW_USER_USERNAME=(.*)$", content, re.M).group(1)
    print(f"Airflow  -> usuario: {user}  contraseña: {generated['_AIRFLOW_WWW_USER_PASSWORD']}")
    print(f"MinIO    -> usuario: {generated['MINIO_ACCESS_KEY']}  "
          f"contraseña: {generated['MINIO_SECRET_ACCESS_KEY']}")
    print("Las credenciales quedan guardadas en .env.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
