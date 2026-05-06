import os
import requests

# Reads from environment variable so Docker Compose injects the correct
# internal service URL (http://api:8000). Falls back to localhost for
# local development without Docker.
API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")


def call_rgb_api(uploaded_file, site_name: str, panel_id: str) -> dict:
    uploaded_file.seek(0)

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }
    data = {
        "site_name": site_name,
        "panel_id": panel_id,
    }

    response = requests.post(
        f"{API_BASE_URL}/predict/rgb",
        files=files,
        data=data,
        timeout=120,
    )
    response.raise_for_status()
    result = response.json()
    result["system_type"] = "RGB"
    return result


def call_thermal_api(uploaded_file, site_name: str, panel_id: str) -> dict:
    uploaded_file.seek(0)

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }
    data = {
        "site_name": site_name,
        "panel_id": panel_id,
    }

    response = requests.post(
        f"{API_BASE_URL}/predict/thermal",
        files=files,
        data=data,
        timeout=120,
    )
    response.raise_for_status()
    result = response.json()
    result["system_type"] = "Thermal"
    return result
