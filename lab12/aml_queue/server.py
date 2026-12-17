"""Локальный учебный HTTP API модуля 1.1. Только адрес 127.0.0.1.

POST /queue      очередь периода с карточками, источниками и статусами
POST /feedback   действие специалиста: confirm, reject, correct, escalate
POST /review     решение эксперта по событию: accept или reject с причиной
GET  /feedback   журнал событий с текущим статусом, фильтр ?status=pending_review
GET  /knowledge  правила слоя знаний с источниками, справочник причин, реестр
GET  /health     режим модуля, версии модели и слоя знаний, счетчики журнала

Запуск из папки lab12:  python -m aml_queue.server --port 8766
Остановить: Ctrl+C. Это стандартный http.server для учебного запуска на этом компьютере, не промышленный сервер.
Роль участника задается кодом в теле запроса: это демонстрация ролей, а не вход по учетной записи.
"""
import argparse
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

from . import __version__
from .core import InputError, QueueModule

LOOPBACK = ("127.0.0.1", "localhost", "::1")
POST_PATHS = ("/queue", "/feedback", "/review")
GET_PATHS = ("/feedback", "/knowledge", "/health")


class Handler(BaseHTTPRequestHandler):
    server_version = f"aml-queue/{__version__}"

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

    def _drain(self):
        """Дочитать тело запроса, на который модуль отвечает отказом без разбора (404, 405). Если тело не прочитать,
        Windows может оборвать соединение раньше, чем клиент получит ответ. Слишком большое тело не читается."""
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = -1
        if 0 < n <= self.server.module.cfg["max_body_bytes"]:
            self.rfile.read(n)
        elif n != 0:
            self.close_connection = True

    def _route(self, routes):
        parts = urlsplit(self.path)
        handler = routes.get(parts.path)
        if handler is None:
            self._drain()
            known = set(POST_PATHS) | set(GET_PATHS)
            code, err = (405, "method_not_allowed") if parts.path in known else (404, "not_found")
            return self._send(code, {"status": "error", "error": err,
                                     "message": f"{self.command} {parts.path} не поддерживается"})
        try:
            return self._send(*handler(parse_qs(parts.query)))
        except InputError as err:
            self.close_connection = True
            return self._send(err.http, err.body())
        except Exception:                       # непредвиденная ошибка: подробности только в журнале сервера
            traceback.print_exc()
            return self._send(500, {"status": "error", "error": "internal_error",
                                    "message": "внутренняя ошибка модуля, подробности в журнале сервера"})

    def do_POST(self):
        m = self.server.module
        self._route({"/queue": lambda q: m.queue(self._read_json()),
                     "/feedback": lambda q: m.feedback(self._read_json()),
                     "/review": lambda q: m.review(self._read_json())})

    def do_GET(self):
        m = self.server.module
        self._route({"/feedback": lambda q: m.feedback_list((q.get("status") or [None])[-1]),
                     "/knowledge": lambda q: m.knowledge_view(),
                     "/health": lambda q: m.health()})

    def log_request(self, code="-", size="-"):
        # в журнал сервера пишется только метод, путь и код: тела запросов с транзакциями не сохраняются
        if not getattr(self.server, "quiet", False):
            sys.stderr.write(f"{self.command} {urlsplit(self.path).path} {code}\n")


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
    ap = argparse.ArgumentParser(description="Локальный HTTP API модуля очереди (ЛР 12)")
    ap.add_argument("--config", default=None, help="путь к config.json (по умолчанию config.json в папке lab12)")
    ap.add_argument("--host", default=None, help="адрес, по умолчанию из config.json")
    ap.add_argument("--port", type=int, default=None, help="порт, по умолчанию из config.json")
    a = ap.parse_args(argv)
    module = QueueModule(a.config)
    host, port = a.host or module.cfg["host"], a.port or module.cfg["port"]
    httpd = make_server(module, host, port)
    info, kn = module.model_info(), module.knowledge_info()
    print(f"Модуль очереди {__version__}: http://{host}:{port} | режим {module.mode} | модель "
          f"{(info['sha256'] or '-')[:12]} | слой знаний {kn.get('version', 'недоступен')} | остановить: Ctrl+C",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
