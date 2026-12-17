"""Локальный учебный HTTP API модуля: POST /queue, POST /decision, GET /health. Только адрес 127.0.0.1.

Запуск из папки lab11:  python -m aml_queue.server --port 8765
Остановить: Ctrl+C. Это стандартный http.server для учебного запуска на этом компьютере, не промышленный сервер.
"""
import argparse
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

from .core import InputError, QueueModule

LOOPBACK = ("127.0.0.1", "localhost", "::1")


class Handler(BaseHTTPRequestHandler):
    server_version = "aml-queue/1.0"

    def _send(self, code, body):
        data = (json.dumps(body, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self):
        cfg = self.server.module.cfg
        length = self.headers.get("Content-Length", "0")
        try:
            n = int(length)
        except ValueError:
            raise InputError("bad_content_length", "заголовок Content-Length не число") from None
        if n > cfg["max_body_bytes"]:
            # тело не читается: сервер отвечает сразу и закрывает соединение
            raise InputError("body_too_large", f"тело больше {cfg['max_body_bytes']} байт", {"bytes": n}, http=413)
        raw = self.rfile.read(n) if n > 0 else b""
        if not raw.strip():
            raise InputError("invalid_json", "тело запроса пустое")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise InputError("invalid_json", "тело запроса не в кодировке UTF-8") from None
        try:
            return json.loads(text)
        except ValueError as err:
            raise InputError("invalid_json", f"ошибка JSON: {err.msg}, строка {err.lineno}, позиция {err.colno}") \
                from None

    def _route(self, routes):
        handler = routes.get(self.path)
        if handler is None:
            known = {"/queue", "/decision", "/health"}
            code, err = (405, "method_not_allowed") if self.path in known else (404, "not_found")
            return self._send(code, {"status": "error", "error": err,
                                     "message": f"{self.command} {self.path} не поддерживается"})
        try:
            return self._send(*handler())
        except InputError as err:
            self.close_connection = True
            return self._send(err.http, err.body())
        except Exception:                       # непредвиденная ошибка: подробности только в журнале сервера
            traceback.print_exc()
            return self._send(500, {"status": "error", "error": "internal_error",
                                    "message": "внутренняя ошибка модуля, подробности в журнале сервера"})

    def do_POST(self):
        m = self.server.module
        self._route({"/queue": lambda: m.queue(self._read_json()), "/decision": lambda: m.decide(self._read_json())})

    def do_GET(self):
        self._route({"/health": self.server.module.health})

    def log_request(self, code="-", size="-"):
        # в журнал сервера пишется только метод, путь и код: тела запросов с транзакциями не сохраняются
        if not getattr(self.server, "quiet", False):
            sys.stderr.write(f"{self.command} {self.path} {code}\n")


def make_server(module, host, port):
    if host not in LOOPBACK:
        raise SystemExit("модуль работает только на этом компьютере: host должен быть 127.0.0.1")
    httpd = HTTPServer((host, port), Handler)
    httpd.module = module
    return httpd


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Локальный HTTP API модуля очереди (ЛР 11)")
    ap.add_argument("--config", default=None, help="путь к config.json (по умолчанию config.json в папке lab11)")
    ap.add_argument("--host", default=None, help="адрес, по умолчанию из config.json")
    ap.add_argument("--port", type=int, default=None, help="порт, по умолчанию из config.json")
    a = ap.parse_args(argv)
    module = QueueModule(a.config)
    host, port = a.host or module.cfg["host"], a.port or module.cfg["port"]
    httpd = make_server(module, host, port)
    info = module.model_info()
    print(f"Модуль очереди: http://{host}:{port} | режим {module.mode} | модель {info['name']} | "
          f"sha256 {(info['sha256'] or '-')[:12]} | остановить: Ctrl+C", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
