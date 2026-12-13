import os
import socket
import subprocess
import sys
import time

import webview

PORT = 8501
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def wait_for_server(port, timeout=40):
    start = time.time()
    while time.time() - start < timeout:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex(("localhost", port)) == 0:
                return True
        time.sleep(0.3)
    return False


def main():
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", str(PORT),
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=BASE_DIR,
    )

    try:
        if not wait_for_server(PORT):
            print("Streamlit did not start. Check the errors above.")
            return

        if hasattr(webview, "settings"):
            webview.settings["ALLOW_DOWNLOADS"] = True

        webview.create_window(
            "Edge Vision",
            f"http://localhost:{PORT}",
            width=1280,
            height=800,
        )
        webview.start()
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()