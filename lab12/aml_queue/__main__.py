"""Командная строка модуля (из папки lab12):

  python -m aml_queue run                                   сценарий ЛР 12 и сложные случаи через HTTP
  python -m aml_queue queue examples/normal.json            очередь одного периода без сервера
  python -m aml_queue feedback examples/correct.json        действие специалиста без сервера
  python -m aml_queue review examples/review_correct.json   решение эксперта без сервера
  python -m aml_queue knowledge                             правила слоя знаний, источники, реестр
  python -m aml_queue knowledge-build --out knowledge/knowledge_v1.1.json   новая версия из принятых событий
  python -m aml_queue health                                состояние модуля
  python -m aml_queue serve --port 8766                     локальный HTTP API, то же, что python -m aml_queue.server
"""
import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import QueueModule, build_knowledge


def read_request(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")), None
    except (OSError, ValueError) as err:
        return None, {"status": "error", "error": "invalid_json", "message": f"файл не прочитан: {err}"}


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m aml_queue",
                                 description=f"Модуль очереди проверки транзакций {__version__} (ЛР 12)")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="сценарий исправления и эскалации и сложные случаи через HTTP")
    for name, help_text in (("queue", "очередь периода из JSON-файла"), ("feedback", "действие специалиста"),
                            ("review", "решение эксперта")):
        p = sub.add_parser(name, help=help_text + " без сервера")
        p.add_argument("request", help="файл с запросом, например examples/normal.json")
        p.add_argument("--out", default=None, help="куда записать ответ (по умолчанию в консоль)")
        p.add_argument("--config", default=None)
    for name in ("knowledge", "health"):
        sub.add_parser(name, help="правила и реестр" if name == "knowledge" else "состояние модуля") \
            .add_argument("--config", default=None)
    b = sub.add_parser("knowledge-build", help="новая версия слоя знаний из событий, принятых экспертом")
    b.add_argument("--out", required=True, help="файл новой версии, например knowledge/knowledge_v1.1.json")
    b.add_argument("--config", default=None)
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
    if a.command == "knowledge-build":
        try:
            out = build_knowledge(module, a.out)
        except (RuntimeError, FileExistsError) as err:
            print(json.dumps({"status": "error", "message": str(err)}, ensure_ascii=False, indent=1))
            return 1
        print(json.dumps(dict(out, status="built", next_step="проверить по review_policy.md и только потом "
                                                           "вписать файл и sha256 в config.json"),
                         ensure_ascii=False, indent=1))
        return 0
    if a.command in ("health", "knowledge"):
        code, out = module.health() if a.command == "health" else module.knowledge_view()
    else:
        req, err = read_request(a.request)
        code, out = (400, err) if err else {"queue": module.queue, "feedback": module.feedback,
                                            "review": module.review}[a.command](req)
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if getattr(a, "out", None):
        Path(a.out).write_text(text + "\n", encoding="utf-8", newline="\n")
        print(f"HTTP {code}, status {out.get('status')}, ответ записан в {a.out}")
    else:
        print(text)
    return 0 if code == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
