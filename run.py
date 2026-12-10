"""Start Glass-GPT: backend and frontend together, with ONE command.

From the project folder:

    python run.py

It will:
  1. install missing Python packages (first time only),
  2. load the model (downloads ~550 MB the first time),
  3. start the server that runs the model AND serves the website,
  4. open http://127.0.0.1:8000 in your browser when it's ready.

Press Ctrl+C to stop. Add --no-browser to skip opening the browser.
"""

import importlib.util
import json
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
REQUIRED_MODULES = ["torch", "safetensors", "huggingface_hub", "transformers", "fastapi", "uvicorn"]


def check_python() -> None:
    if sys.version_info < (3, 10):
        sys.exit(f"Glass-GPT needs Python 3.10 or newer (you have {sys.version.split()[0]}).")


def install_missing_packages() -> None:
    missing = [m for m in REQUIRED_MODULES if importlib.util.find_spec(m) is None]
    if not missing:
        return
    print(f"Installing missing packages: {', '.join(missing)} (first run only) ...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-r", str(BACKEND / "requirements.txt")]
    )


def open_browser_when_ready(url: str) -> None:
    """Wait until the model is loaded, then open the website."""
    for _ in range(1200):                       # up to ~10 min (first-run download)
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=2) as r:
                if json.load(r).get("model_loaded"):
                    webbrowser.open(url)
                    return
        except OSError:
            pass                                # server not up yet
        time.sleep(0.5)


def main() -> None:
    check_python()
    install_missing_packages()

    sys.path.insert(0, str(BACKEND))            # lets Python find backend/app and backend/glass_gpt
    import uvicorn
    from app import config
    from app.main import app

    browser_host = "127.0.0.1" if config.HOST == "0.0.0.0" else config.HOST
    url = f"http://{browser_host}:{config.PORT}"

    if "--no-browser" not in sys.argv:
        threading.Thread(target=open_browser_when_ready, args=(url,), daemon=True).start()

    uvicorn.run(app, host=config.HOST, port=config.PORT)


if __name__ == "__main__":
    main()
