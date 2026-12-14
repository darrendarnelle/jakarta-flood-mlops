import argparse
import os
import time
import requests
from mlflow.tracking import MlflowClient

MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "workspace.default.JakartaFloodModel")
WEB_APP_URL = os.getenv("WEB_APP_URL", "http://localhost:8000").rstrip("/")


def promote_model():
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        raise RuntimeError(f"Tidak ada versi model ditemukan untuk {MODEL_NAME}")

    latest_version = str(max(versions, key=lambda v: int(v.version)).version)
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=latest_version,
    )
    print(f"[CD] {MODEL_NAME} v{latest_version} ditetapkan sebagai @champion")


def verify_web_app():
    # 1. Reload model @champion di aplikasi web (jika endpoint tersedia)
    reload_res = requests.post(f"{WEB_APP_URL}/reload-model", timeout=60)
    if reload_res.status_code == 404:
        print("[CD] Endpoint /reload-model belum tersedia (404), lanjut ke smoke test.")
    else:
        reload_res.raise_for_status()
        print(f"[CD] Reload model berhasil: {reload_res.json()}")
        
    # 2. Cek halaman utama web (/)
    home_res = requests.get(f"{WEB_APP_URL}/", timeout=30)
    home_res.raise_for_status()
    print(f"[CD] Halaman web '/' aktif (status {home_res.status_code})")

    # 3. Smoke test endpoint prediksi (/predict)
    sample_payload = {
        "rainfall": 45.2,
        "water_level": 180.0,
        "humidity": 85.0,
        "temperature": 27.5,
    }
    for attempt in range(1, 4):
        pred_res = requests.post(f"{WEB_APP_URL}/predict", json=sample_payload, timeout=30)
        if pred_res.status_code == 200:
            print(f"[CD] Smoke test /predict sukses: {pred_res.json()}")
            return
        time.sleep(3)

    raise RuntimeError(f"Smoke test /predict gagal: {pred_res.text}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=["promote", "verify"], required=True)
    args = parser.parse_args()

    if args.action == "promote":
        promote_model()
    elif args.action == "verify":
        verify_web_app()