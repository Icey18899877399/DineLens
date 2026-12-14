import argparse
import json
import logging
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from aspect_detection.evidence import load_evidence_extractor
from aspect_detection.pipeline import load_predictor
from aspect_detection.visualization_data import load_visualization_data

from .catalog import ASPECT_BY_KEY, NEWLINES, ReviewCatalog

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = Path(__file__).with_name("public")
RESULTS = ROOT / "runs" / "autodl-20261123" / "runs"
MAX_REVIEW_LENGTH = 4_000
BATCH_RUNS = {"baseline": RESULTS / "sentiment_baseline", "bert": RESULTS / "joint_bert"}
MAX_BATCH_DIRS = 10
ERROR_PAGE = 10


class ReviewApp:
    def __init__(self):
        self.catalog = ReviewCatalog.from_files(
            ROOT / "dataset" / "test.csv", RESULTS / "joint_bert" / "test_predictions.csv"
        )
        self.overview = self.catalog.overview()
        self.metrics = load_visualization_data(RESULTS)
        self._predictor = None
        self._extractor = None
        self._predictors = {}
        self._ranking_report = None
        self._errors = None
        self._lock = Lock()
        self._dialog_lock = Lock()

    def _with_evidence(self, data):
        with self._lock:
            if self._extractor is None:
                self._extractor = load_evidence_extractor(RESULTS / "aspect_baseline")
        return {
            **data,
            "aspects": self._extractor.annotate_predictions(data["text"], data["aspects"]),
        }

    def detail(self, review_id):
        return self._with_evidence(self.catalog.detail(review_id))

    def _get_predictor(self, run_path, device="cpu"):
        # The caller must hold self._lock.
        key = str(run_path.resolve())
        predictor = self._predictors.get(key)
        if predictor is None:
            predictor = load_predictor(run_path, device=device)
            self._predictors[key] = predictor
        return predictor

    def analyze(self, review):
        if not isinstance(review, str) or not review.strip():
            raise ValueError("请先输入一条评论")
        if len(review) > MAX_REVIEW_LENGTH:
            raise ValueError(f"评论请控制在 {MAX_REVIEW_LENGTH:,} 字以内")
        with self._lock:
            predictor = self._get_predictor(RESULTS / "joint_bert")
            rows = predictor.predict(review)
        return self._with_evidence({"text": review, "aspects": rows})

    def batch_analyze(self, dirs, run_key, evidence):
        if run_key not in BATCH_RUNS:
            raise ValueError("请选择有效的模型")
        if not isinstance(dirs, list) or not dirs or len(dirs) > MAX_BATCH_DIRS:
            raise ValueError("请提供 1 到 10 个目录")
        if any(not isinstance(path, str) or not path.strip() for path in dirs):
            raise ValueError("目录路径无效")
        from aspect_detection.batch import run_batch

        # The lock is held across scoring so concurrent model calls never
        # overlap; acceptable for this local single-user server.
        with self._lock:
            predictor = self._get_predictor(BATCH_RUNS[run_key])
            extractor = None
            if evidence:
                if self._extractor is None:
                    self._extractor = load_evidence_extractor(RESULTS / "aspect_baseline")
                extractor = self._extractor
            return run_batch(
                [Path(path) for path in dirs], run=BATCH_RUNS[run_key],
                evidence=evidence, predictor=predictor, extractor=extractor,
            )

    def pick_directory(self):
        """Open the system folder dialog on this machine; the server only listens on localhost."""
        if not self._dialog_lock.acquire(blocking=False):
            raise ValueError("目录选择窗口已打开，请先完成选择")
        try:
            import tkinter
            from tkinter import filedialog

            root = tkinter.Tk()
            try:
                root.withdraw()
                root.attributes("-topmost", True)
                path = filedialog.askdirectory(parent=root, title="选择评论目录", mustexist=True)
            finally:
                root.destroy()
        except ImportError:
            raise ValueError("当前 Python 缺少 tkinter，请手动填写目录路径") from None
        finally:
            self._dialog_lock.release()
        return {"path": str(Path(path)) if path else None}

    def ranking(self):
        with self._lock:
            if self._ranking_report is None:
                from aspect_detection.ranking import build_ranking_report, error_rows

                counts = [
                    {"aspect": row["aspect"], "group": row["group"], "name": row["name"],
                     "gold_negative": row["gold_negative"], "negative": row["negative"]}
                    for row in self.overview["aspects"]
                ]
                rows = []
                for review_id, by_aspect in self.catalog.predictions.items():
                    text, star = self.catalog.reviews[review_id]
                    for key, row in by_aspect.items():
                        rows.append({
                            **{field: row[field] for field in
                               ("aspect", "group", "name", "gold_sentiment", "sentiment", "score")},
                            "id": review_id, "star": star, "review": text,
                        })
                self._errors = error_rows(rows)
                self._ranking_report = {
                    **build_ranking_report(counts, self._errors),
                    "n_reviews": len(self.catalog.reviews),
                }
            return self._ranking_report

    def errors(self, aspect=None, kind=None, offset=0):
        if self._ranking_report is None:
            self.ranking()
        if aspect is not None and aspect not in ASPECT_BY_KEY:
            raise ValueError("请选择有效的评价方面")
        if kind is not None and kind not in ("fp", "fn"):
            raise ValueError("请选择有效的错例类型")
        if offset < 0:
            raise ValueError("评论页码无效")
        items = [
            error for error in self._errors
            if (aspect is None or error["aspect"] == aspect)
            and (kind is None or error["kind"] == kind)
        ]
        return {
            "items": [self._error_preview(error) for error in items[offset:offset + ERROR_PAGE]],
            "total": len(items),
            "next_offset": offset + ERROR_PAGE if offset + ERROR_PAGE < len(items) else None,
        }

    @staticmethod
    def _error_preview(error):
        text = NEWLINES.sub(" ", error["review"]).strip()
        return {
            "id": error["id"],
            "aspect": error["aspect"],
            "group": error["group"],
            "name": error["name"],
            "kind": error["kind"],
            "gold_sentiment": error["gold_sentiment"],
            "sentiment": error["sentiment"],
            "score": error["score"],
            "star": error["star"],
            "preview": text[:112].rstrip() + ("…" if len(text) > 112 else ""),
        }


def serve(app, port):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(PUBLIC), **kwargs)

        def _json(self, value, status=200):
            content = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            url = urlsplit(self.path)
            if not url.path.startswith("/api/"):
                return super().do_GET()
            query = parse_qs(url.query)
            try:
                if url.path == "/api/overview":
                    return self._json(app.overview)
                if url.path == "/api/metrics":
                    return self._json(app.metrics)
                if url.path == "/api/reviews":
                    polarity = query.get("sentiment", [None])[0]
                    return self._json(app.catalog.browse(
                        query.get("aspect", [None])[0],
                        int(polarity) if polarity is not None else None,
                        int(query.get("offset", ["0"])[0]),
                    ))
                if url.path == "/api/review":
                    return self._json(app.detail(query.get("id", [""])[0]))
                if url.path == "/api/ranking":
                    return self._json(app.ranking())
                if url.path == "/api/errors":
                    return self._json(app.errors(
                        query.get("aspect", [None])[0],
                        query.get("kind", [None])[0],
                        int(query.get("offset", ["0"])[0]),
                    ))
                return self._json({"message": "找不到该页面"}, 404)
            except KeyError:
                return self._json({"message": "这条评论未找到"}, 404)
            except ValueError:
                return self._json({"message": "评论筛选参数无效"}, 400)
            except Exception:
                logging.exception("Unable to load review")
                return self._json({"message": "暂时无法读取评论，请重试"}, 503)

        def do_POST(self):
            path = urlsplit(self.path).path
            if path not in ("/api/analyze", "/api/batch", "/api/pick-dir"):
                return self._json({"message": "找不到该页面"}, 404)
            if self.headers.get_content_type() != "application/json":
                return self._json({"message": "请求格式无效"}, 415)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length < 100_000:
                    return self._json({"message": "请求内容为空或过长"}, 400)
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("请求格式无效")
                if path == "/api/pick-dir":
                    return self._json(app.pick_directory())
                if path == "/api/batch":
                    return self._json(app.batch_analyze(
                        request.get("dirs"), request.get("run", "baseline"),
                        bool(request.get("evidence")),
                    ))
                return self._json(app.analyze(request.get("review")))
            except (UnicodeError, json.JSONDecodeError):
                return self._json({"message": "请求格式无效"}, 400)
            except FileExistsError as exc:
                return self._json({"message": str(exc)}, 409)
            except ValueError as exc:
                return self._json({"message": str(exc)}, 400)
            except Exception:
                logging.exception("Unable to analyze review")
                return self._json({"message": "本地模型暂时不可用，请稍后重试"}, 503)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Local: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="启动餐前点评本地网页")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    serve(ReviewApp(), args.port)

