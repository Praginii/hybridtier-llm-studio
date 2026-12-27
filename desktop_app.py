"""Standalone Native Windows Desktop App for HybridTier LLM Studio.

Embeds the Flask hybrid backend inside a single native PyQt6-WebEngine window
with zero browser tabs required and clean shutdown when closed.
"""

from __future__ import annotations

import os
import socket
import sys
import threading

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QColor, QPalette, QDesktopServices
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import QApplication, QMainWindow, QFileDialog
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
        self.setWindowTitle("HybridTier Studio 2.0 • Local inference")
        self.resize(1380, 880)
        self.setMinimumSize(960, 640)

        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor("#080b12"))
        self.setPalette(palette)

        self.web = QWebEngineView(self)
        self.web.page().setBackgroundColor(QColor("#080b12"))
        self.web.page().profile().downloadRequested.connect(self.save_download)
        self.web.page().newWindowRequested.connect(self.open_release)
        self.web.load(QUrl(url))
        self.setCentralWidget(self.web)

    def save_download(self, item):
        path, _ = QFileDialog.getSaveFileName(self, "Export", item.downloadFileName())
        if path:
            item.setDownloadDirectory(os.path.dirname(path))
            item.setDownloadFileName(os.path.basename(path))
            item.accept()

    def open_release(self, request):
        url = request.requestedUrl()
        if url.scheme() == "https" and url.host() == "github.com" and url.path().startswith(
                "/Praginii/hybridtier-llm-studio/releases/"):
            QDesktopServices.openUrl(url)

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
    if "--self-test" in sys.argv:
        from native_qwen import cpu_kernel
        client = backend.app.test_client()
        for path in ("/", "/static/app.js", "/static/studio.js", "/static/studio.css"):
            if client.get(path).status_code != 200:
                sys.exit(2)
        if "--require-avx2" in sys.argv and not cpu_kernel():
            sys.exit(3)
        return
    os.environ["HYBRIDTIER_NO_BROWSER"] = "1"
    port = _find_free_port(int(os.environ.get("HYBRIDTIER_PORT","5055")))
    server_thread = ServerThread(port)
    server_thread.start()
    qt_app = QApplication(sys.argv)
    qt_app.setApplicationName("HybridTier LLM Studio")
    win = HybridTierWindow(f"http://127.0.0.1:{port}", server_thread)
    win.show()
    sys.exit(qt_app.exec())


if __name__ == "__main__":
    main()
