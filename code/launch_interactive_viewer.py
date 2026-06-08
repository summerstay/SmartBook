import json
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path


API_BASE_URL = "http://127.0.0.1:8080/v1"
API_MODELS_URL = f"{API_BASE_URL}/models"
QWEN_LAUNCHER = Path(r"D:\models\Qwen_Qwen3.5-122B-A10B-GGUF\Launch-Qwen-API.cmd")
VIEWER_HOST = "127.0.0.1"
VIEWER_PORT = 8767
VIEWER_URL = f"http://{VIEWER_HOST}:{VIEWER_PORT}/"
VIEWER_HEALTH_URL = f"http://{VIEWER_HOST}:{VIEWER_PORT}/api/studio/bootstrap"
DEFAULT_WEB_DIR = Path("output") / "qwen_122b_demo_emergent" / "web"
SERVER_STDOUT = Path(".smartbook-ui.out")
SERVER_STDERR = Path(".smartbook-ui.err")


def http_json(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def wait_for_http(url, timeout_seconds, interval=2):
    deadline = time.time() + timeout_seconds
    last_error = None
    while time.time() < deadline:
        try:
            return http_json(url, timeout=5)
        except Exception as exc:
            last_error = exc
            time.sleep(interval)
    raise RuntimeError(f"Timed out waiting for {url}: {last_error}")


def is_viewer_ready():
    try:
        with urllib.request.urlopen(VIEWER_HEALTH_URL, timeout=3) as response:
            return response.status == 200
    except Exception:
        return False


def pick_web_dir(repo_root):
    preferred = repo_root / DEFAULT_WEB_DIR
    if (preferred / "index.html").is_file():
        return preferred

    candidates = []
    for path in (repo_root / "output").glob("*/web"):
        index_file = path / "index.html"
        if index_file.is_file():
            candidates.append((index_file.stat().st_mtime, path))

    if not candidates:
        return None

    candidates.sort(reverse=True)
    return candidates[0][1]


def get_model_id(models_payload):
    for item in models_payload.get("data", []):
        model_id = item.get("id")
        if model_id:
            return model_id
    for item in models_payload.get("models", []):
        model_name = item.get("name") or item.get("model")
        if model_name:
            return model_name
    raise RuntimeError("Could not determine model id from /v1/models")


def ensure_qwen_api():
    try:
        return http_json(API_MODELS_URL, timeout=5)
    except Exception:
        if not QWEN_LAUNCHER.is_file():
            raise FileNotFoundError(f"Qwen launcher not found: {QWEN_LAUNCHER}")

    print(f"Starting Qwen API with {QWEN_LAUNCHER} ...")
    subprocess.Popen(
        ["cmd.exe", "/c", str(QWEN_LAUNCHER)],
        cwd=str(QWEN_LAUNCHER.parent),
    )
    return wait_for_http(API_MODELS_URL, timeout_seconds=180, interval=3)


def ensure_viewer_server(repo_root, web_dir, model_id):
    if is_viewer_ready():
        return None

    stdout_handle = open(repo_root / SERVER_STDOUT, "w", encoding="utf-8")
    stderr_handle = open(repo_root / SERVER_STDERR, "w", encoding="utf-8")

    creationflags = 0
    for flag_name in ("DETACHED_PROCESS", "CREATE_NEW_PROCESS_GROUP"):
        creationflags |= getattr(subprocess, flag_name, 0)

    command = [
        sys.executable,
        "code/interactive_studio.py",
        "--host",
        VIEWER_HOST,
        "--port",
        str(VIEWER_PORT),
        "--generation_model",
        model_id,
        "--openai_api_key",
        "dummy",
        "--openai_base_url",
        API_BASE_URL,
        "--max_tokens",
        "400",
    ]
    if web_dir:
        command.extend(["--web_dir", str(web_dir)])

    process = subprocess.Popen(
        command,
        cwd=str(repo_root),
        stdout=stdout_handle,
        stderr=stderr_handle,
        creationflags=creationflags,
    )

    deadline = time.time() + 30
    while time.time() < deadline:
        if is_viewer_ready():
            return process.pid
        time.sleep(1)

    raise RuntimeError(
        f"SmartBook viewer did not start on {VIEWER_URL}. Check {repo_root / SERVER_STDERR}"
    )


def main():
    repo_root = Path(__file__).resolve().parent.parent
    os.chdir(repo_root)

    print("Checking local Qwen API ...")
    models_payload = ensure_qwen_api()
    model_id = get_model_id(models_payload)
    print(f"Using model: {model_id}")

    web_dir = pick_web_dir(repo_root)
    if web_dir:
        print(f"Studio will expose existing SmartBook bundle from: {web_dir}")
    else:
        print("No published SmartBook bundle found. The studio will start without an initial report.")

    viewer_pid = ensure_viewer_server(repo_root, web_dir, model_id)
    if viewer_pid:
        print(f"Started SmartBook viewer server on {VIEWER_URL} (PID {viewer_pid})")
    else:
        print(f"SmartBook viewer server already running on {VIEWER_URL}")

    webbrowser.open(VIEWER_URL)
    print(f"Opened {VIEWER_URL}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}")
        raise
