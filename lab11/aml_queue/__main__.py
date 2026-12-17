"""Командная строка модуля (из папки lab11):

  python -m aml_queue run                          примеры и сложные случаи через HTTP в отдельном процессе
  python -m aml_queue queue examples/normal.json   очередь одного периода без сервера, ответ в консоль
  python -m aml_queue health                       состояние модуля: режим, модель, журнал, пределы
  python -m aml_queue serve --port 8765            локальный HTTP API, то же, что python -m aml_queue.server
"""
import argparse
import json
import sys
from pathlib import Path

from .core import QueueModule


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m aml_queue", description="Модуль очереди проверки транзакций (ЛР 11)")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="примеры и сложные случаи через HTTP в отдельном процессе")
    q = sub.add_parser("queue", help="очередь одного периода из JSON-файла без сервера")
    q.add_argument("request", help="файл с запросом, например examples/normal.json")
    q.add_argument("--out", default=None, help="куда записать ответ (по умолчанию в консоль)")
    q.add_argument("--config", default=None)
    h = sub.add_parser("health", help="состояние модуля")
    h.add_argument("--config", default=None)
    s = sub.add_parser("serve", help="локальный HTTP API")
    s.add_argument("--config", default=None)
    s.add_argument("--port", type=int, default=None)
    a = ap.parse_args(argv)
    if a.command == "run":
        from .cases import run_cases
        results = run_cases()
        return 0 if all(r["passed"] for r in results) else 1
    if a.command == "serve":
        from .server import main as serve
        return serve(["--config", a.config] * bool(a.config) + ["--port", str(a.port)] * bool(a.port))
    module = QueueModule(a.config)
    if a.command == "health":
        code, out = module.health()
    else:
        try:
            req = json.loads(Path(a.request).read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            code, out = 400, {"status": "error", "error": "invalid_json", "message": f"файл не прочитан: {err}"}
        else:
            code, out = module.queue(req)
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if getattr(a, "out", None):
        Path(a.out).write_text(text + "\n", encoding="utf-8", newline="\n")
        print(f"HTTP {code}, status {out.get('status')}, ответ записан в {a.out}")
    else:
        print(text)
    return 0 if code == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
