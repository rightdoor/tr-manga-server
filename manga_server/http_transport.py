"""Threaded HTTP/1.1 transport around the application handler."""
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .http_base import FileResponse, Request, error_envelope, json_response
from .domain import new_id

log = logging.getLogger("manga-server.http")

CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
    "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
}


class MangaHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128

    def __init__(self, server_address, app, max_body, max_connections=64, large_body_limit=2, large_body_threshold=8 << 20):
        self.app = app
        self.max_body = int(max_body)
        self.large_body_threshold = int(large_body_threshold)
        self._connections = threading.BoundedSemaphore(int(max_connections))
        self._large_slots = threading.BoundedSemaphore(max(1, int(large_body_limit)))
        super().__init__(server_address, MangaRequestHandler)

    def process_request(self, request, client_address):
        if not self._connections.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except Exception:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connections.release()


class MangaRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "manga-server/" + __version__
    timeout = 30.0

    def log_message(self, fmt, *args):
        log.info("%s - %s", self.address_string(), fmt % args)

    def _send_cors(self):
        for key, value in CORS_HEADERS.items():
            self.send_header(key, value)

    def _send_response_obj(self, resp):
        self.send_response(resp.status)
        for key, value in (resp.headers or {}).items():
            self.send_header(key, value)
        self._send_cors()
        self.send_header("Content-Length", str(len(resp.body)))
        self.end_headers()
        if self.command != "HEAD" and resp.body:
            try:
                self.wfile.write(resp.body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    def _send_file(self, resp):
        fh = resp.fh
        if fh is None:
            try:
                fh = open(resp.path, "rb")
            except OSError:
                err = json_response(404, error_envelope(new_id("req"), "not_found", "file content missing"))
                self._send_response_obj(err)
                return
        try:
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.content_type)
            for key, value in (resp.headers or {}).items():
                self.send_header(key, value)
            self._send_cors()
            self.send_header("Content-Length", str(resp.size))
            self.end_headers()
            if self.command == "HEAD":
                return
            try:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.close_connection = True
        finally:
            try:
                fh.close()
            except Exception:
                pass

    def _handle(self):
        if self.command == "OPTIONS":
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        raw_length = self.headers.get("Content-Length") or "0"
        try:
            length = int(raw_length)
        except ValueError:
            length = 0
        if length < 0:
            length = 0
        if length > self.server.max_body:
            resp = json_response(413, error_envelope(new_id("req"), "payload_too_large", "payload too large"))
            self._send_response_obj(resp)
            self.close_connection = True
            return
        large = length > self.server.large_body_threshold
        if large:
            self.server._large_slots.acquire()
        try:
            body = self.rfile.read(length) if length > 0 else b""
            headers = {k.lower(): v for k, v in self.headers.items()}
            req = Request(method=self.command, path=self.path, raw_query="", headers=headers, body=body)
            if "?" in self.path:
                req.path, req.raw_query = self.path.split("?", 1)
            resp = self.server.app.handle(req)
            del req, body, headers
        finally:
            if large:
                self.server._large_slots.release()
        if isinstance(resp, FileResponse):
            self._send_file(resp)
        else:
            self._send_response_obj(resp)

    def do_GET(self):
        self._handle()

    def do_POST(self):
        self._handle()

    def do_PUT(self):
        self._handle()

    def do_DELETE(self):
        self._handle()

    def do_OPTIONS(self):
        self._handle()

    def do_HEAD(self):
        self._handle()


def make_server(host, port, app, max_body, max_connections=64, large_body_limit=2, large_body_threshold=8 << 20):
    return MangaHTTPServer(
        (host, int(port)), app, max_body,
        max_connections=max_connections,
        large_body_limit=large_body_limit,
        large_body_threshold=large_body_threshold,
    )
