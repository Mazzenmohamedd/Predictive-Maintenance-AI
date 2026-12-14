
import os
import sys
import time
import subprocess
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

API_URL = "http://127.0.0.1:8000"
DASHBOARD_URL = "http://localhost:8501"


def wait_for_api(process):
    print("Waiting for API to start...")

    for _ in range(30):
        if process.poll() is not None:
            raise RuntimeError("API stopped unexpectedly.")

        try:
            urllib.request.urlopen(API_URL, timeout=2)
            print("API is ready!")
            return
        except Exception:
            time.sleep(1)

    raise RuntimeError("API did not start within 30 seconds.")


def main():
    env = os.environ.copy()
    env["MAINTAI_API"] = API_URL

    api = None
    dashboard = None

    try:
        print("Starting MaintAI API...")

        api = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn",
                "api.main:app",
                "--host", "127.0.0.1",
                "--port", "8000"
            ],
            cwd=BASE_DIR,
            env=env
        )

        wait_for_api(api)

        print("Starting Streamlit Dashboard...")

        dashboard = subprocess.Popen(
            [
                sys.executable, "-m", "streamlit",
                "run", "app/main.py",
                "--server.port", "8501"
            ],
            cwd=BASE_DIR,
            env=env
        )

        print("\nMaintAI is running!")
        print("API:       http://127.0.0.1:8000")
        print("Dashboard: http://localhost:8501")
        print("\nPress CTRL+C to stop both services.")

        dashboard.wait()

    except KeyboardInterrupt:
        print("\nStopping MaintAI...")

    except Exception as error:
        print(f"\nError: {error}")

    finally:
        for process in (dashboard, api):
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()

        print("MaintAI stopped.")


if __name__ == "__main__":
    main()
