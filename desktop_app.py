"""Standalone Native Windows Desktop App for HybridTier LLM Studio.

Embeds the Flask hybrid backend inside a single native PyQt6-WebEngine window
with zero browser tabs required and clean shutdown when closed.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import QApplication, QMainWindow
from werkzeug.serving import make_server

import app as backend


def _find_free_port(preferred: int = 5055) -> int:
    # Reuse preferred port if free; otherwise pick an ephemeral local port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class ServerThread(threading.Thread):
    def __init__(self, port: int):
        super().__init__(daemon=True)
        self.port = port
        self.server = make_server("127.0.0.1", port, backend.app, threaded=True)

    def run(self) -> None:
        self.server.serve_forever()

    def stop(self) -> None:
        try:
            self.server.shutdown()
        except Exception:
            pass


class HybridTierWindow(QMainWindow):
    def __init__(self, url: str, server_thread: ServerThread | None):
        super().__init__()
        self.server_thread = server_thread
        self.setWindowTitle("HybridTier LLM Studio — Unified CPU · RAM · GPU · NVMe")
        self.resize(1380, 880)
        self.setMinimumSize(960, 640)

        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor("#080b12"))
        self.setPalette(palette)

        self.web = QWebEngineView(self)
        self.web.page().setBackgroundColor(QColor("#080b12"))
        self.web.load(QUrl(url))
        self.setCentralWidget(self.web)

    def closeEvent(self, event) -> None:
        try:
            from engine_bootstrap import stop_embedded_llama
            stop_embedded_llama()
        except Exception:
            pass
        if self.server_thread is not None:
            self.server_thread.stop()
        super().closeEvent(event)


def main() -> None:
    os.environ["HYBRIDTIER_NO_BROWSER"] = "1"
    # If an instance is already serving on 5055, attach cleanly to it
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        already_running = (s.connect_ex(("127.0.0.1", 5055)) == 0)

    server_thread = None
    if already_running:
        port = 5055
    else:
        port = _find_free_port(5055)
        server_thread = ServerThread(port)
        server_thread.start()
        time.sleep(0.35)

    qt_app = QApplication(sys.argv)
    qt_app.setApplicationName("HybridTier LLM Studio")
    win = HybridTierWindow(f"http://127.0.0.1:{port}", server_thread)
    win.show()
    sys.exit(qt_app.exec())


if __name__ == "__main__":
    main()
