import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from aspect_detection.batch import load_reviews
from test_aspect_detection import KEYS, ROOT, fixture_dataset
from test_evidence import REVIEW, extractor

NEGATIVE_TEXT = "点完菜等了四十分钟才上桌"


def negative_stub(texts):
    mentions = np.full((len(texts), 18), 0.9)
    sentiments = np.zeros((len(texts), 18, 3))
    sentiments[..., 0] = 0.9
    sentiments[..., 1] = 0.05
    sentiments[..., 2] = 0.05
    return mentions, sentiments


def aspect_only_stub(texts):
    return np.full((len(texts), 18), 0.9)


def make_predictor(with_sentiment=True):
    from aspect_detection.pipeline import AspectPredictor

    return AspectPredictor(negative_stub if with_sentiment else aspect_only_stub, np.full(18, 0.5))


def make_dirs(root, entries):
    paths = []
    for source, reviews in entries.items():
        directory = root / source
        directory.mkdir(parents=True)
        for review_id, text in reviews.items():
            (directory / f"{review_id}.txt").write_text(text, encoding="utf-8-sig")
        paths.append(directory)
    return paths


class TestLoadReviews(unittest.TestCase):
    def test_collects_top_level_files_and_skips_empty_dirs(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "sub").mkdir()
            (root / "sub" / "nested.txt").write_text("嵌套目录的评论", encoding="utf-8")
            dirs = make_dirs(root, {
                "门店A": {"a01": "甲评论", "a02": "乙评论"},
                "门店B": {"b01": "丙评论"},
                "空目录": {},
            })
            items, skipped = load_reviews(dirs)
            self.assertEqual([(item.source, item.review_id) for item in items],
                             [("门店A", "a01"), ("门店A", "a02"), ("门店B", "b01")])
            self.assertEqual([item.text for item in items], ["甲评论", "乙评论", "丙评论"])
            self.assertEqual(skipped, ["空目录"])

    def test_errors(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "empty-a").mkdir()
            (root / "empty-b").mkdir()
            with self.assertRaises(ValueError):
                load_reviews([root / "missing"])
            with self.assertRaises(ValueError):
                load_reviews([root / "empty-a", root / "empty-b"])
            make_dirs(root, {"门店A": {"a01": "评论"}})
            with self.assertRaises(ValueError):
                load_reviews([root / "门店A", root / "门店A"])
            (root / "empty.txt").write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_reviews([root])
            other = root / "other"
            make_dirs(other, {"门店A": {"b01": "重名来源"}})
            with self.assertRaises(ValueError):
                load_reviews([root / "门店A", other / "门店A"])
            make_dirs(root, {"门店B": {"a01": "评论 ID 重复"}})
            with self.assertRaises(ValueError):
                load_reviews([root / "门店A", root / "门店B"])
            (root / "门店A" / "gbk.txt").write_text("GBK 编码", encoding="gbk")
            with self.assertRaises(ValueError):
                load_reviews([root / "门店A"])

    def test_caps_total_files(self):
        from aspect_detection.batch import MAX_BATCH_REVIEWS

        with tempfile.TemporaryDirectory() as work:
            directory = Path(work) / "门店"
            directory.mkdir()
            for index in range(MAX_BATCH_REVIEWS + 1):
                (directory / f"{index:04d}.txt").write_text("评论", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_reviews([directory])


class TestPredictMany(unittest.TestCase):
    def test_returns_rows_per_review_and_predict_stays_unchanged(self):
        predictor = make_predictor()
        rows = predictor.predict_many(["甲评论", "乙评论"])
        self.assertEqual(len(rows), 2)
        for review_rows in rows:
            self.assertEqual(len(review_rows), 18)
            self.assertTrue(all(row["mentioned"] == 1 for row in review_rows))
            self.assertTrue(all(row["sentiment"] == -1 for row in review_rows))
            for row in review_rows:
                self.assertAlmostEqual(sum(row["sentiment_scores"].values()), 1.0)
        single = predictor.predict("甲评论")
        self.assertEqual(len(single), 18)
        self.assertIn("sentiment", single[0])
        with self.assertRaises(ValueError):
            predictor.predict_many([])
        with self.assertRaises(ValueError):
            predictor.predict_many(["正常评论", "  "])


class TestRunBatch(unittest.TestCase):
    def test_requires_sentiment_model(self):
        from aspect_detection.batch import run_batch

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            dirs = make_dirs(root, {"门店A": {"a01": "评论"}})
            with self.assertRaises(ValueError):
                run_batch(dirs, run=Path("unused"), output=root / "out",
                          predictor=make_predictor(with_sentiment=False))

    def test_writes_outputs_and_ranks(self):
        from aspect_detection.batch import run_batch

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            dirs = make_dirs(root, {
                "门店A": {"a01": "甲评论", "a02": "乙评论"},
                "门店B": {"b01": "=丙评论"},
            })
            output = root / "out"
            summary = run_batch(dirs, run=root / "run", output=output, predictor=make_predictor())
            self.assertEqual(summary["total_reviews"], 3)
            self.assertEqual(summary["negative_reviews"], 3)
            self.assertEqual(len(summary["sources"]), 2)
            self.assertEqual(len(summary["pain_points"]), 18)
            # 全部方面并列 3 条负面，并列时按方面键排序。
            self.assertEqual(summary["pain_points"][0]["aspect"], "Ambience#Decoration")
            self.assertEqual(summary["pain_points"][0]["negative"], 3)
            self.assertEqual(summary["pain_points"][0]["share"], 1.0)
            with (output / "summary.json").open(encoding="utf-8") as stream:
                saved = json.load(stream)
            self.assertEqual(saved["total_reviews"], 3)
            with (output / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader)
                rows = list(reader)
            self.assertEqual(header[:4], ["source", "id", "review", "aspect"])
            self.assertEqual(len(rows), 3 * 18)
            self.assertTrue(any(row[2].startswith("'=") for row in rows))
            with (output / "pain_points.csv").open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream)
                self.assertEqual(next(reader),
                                 ["rank", "aspect", "group", "name", "negative", "share", "total_reviews"])
                self.assertEqual(len(list(reader)), 18)
            self.assertIn("痛点排行", (output / "report.md").read_text(encoding="utf-8"))
            with (output / "result_log.jsonl").open(encoding="utf-8") as stream:
                records = [json.loads(line) for line in stream]
            self.assertEqual(len(records), 3)
            first = records[0]
            for field in ("TimeStamp", "FileName", "Title", "提及方面", "各方面情感",
                          "负面方面", "负面证据", "Document"):
                self.assertIsInstance(first[field], list)
                self.assertEqual(len(first[field]), 1)
            float(first["TimeStamp"][0])
            self.assertEqual(first["FileName"], ["a01.txt"])
            self.assertEqual(first["Document"], ["甲评论"])
            self.assertEqual(records[2]["Document"], ["=丙评论"])
            self.assertEqual(len(first["各方面情感"][0]), 18)
            self.assertEqual(first["各方面情感"][0]["服务·点菜／上菜速度"], "负面")

    def test_exclusive_output(self):
        from aspect_detection.batch import run_batch

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            dirs = make_dirs(root, {"门店A": {"a01": "评论"}})
            run_batch(dirs, run=root / "run", output=root / "out", predictor=make_predictor())
            with self.assertRaises(FileExistsError):
                run_batch(dirs, run=root / "run", output=root / "out", predictor=make_predictor())

    def test_evidence_column(self):
        from aspect_detection.batch import run_batch

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            dirs = make_dirs(root, {"门店A": {"a01": REVIEW}})
            output = root / "out"
            run_batch(dirs, run=root / "run", output=output, predictor=make_predictor(),
                      evidence=True, extractor=extractor())
            with (output / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
            self.assertIn("evidence", rows[0])
            timely = next(row for row in rows if row["aspect"] == "Service#Timely")
            evidence = json.loads(timely["evidence"])
            self.assertEqual(evidence["tfidf"]["text"], NEGATIVE_TEXT)
            self.assertIn("textrank", evidence)
            with (output / "result_log.jsonl").open(encoding="utf-8") as stream:
                record = json.loads(stream.readline())
            self.assertEqual(record["负面证据"][0]["服务·点菜／上菜速度"]["TF-IDF"], NEGATIVE_TEXT)


class TestBatchCommandLine(unittest.TestCase):
    def test_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            dataset = root / "dataset"
            fixture_dataset(dataset, varied_sentiment=True)
            run = root / "run"
            trained = subprocess.run(
                [sys.executable, "-m", "aspect_detection", "train", "--task", "sentiment",
                 "--model", "baseline", "--dataset", str(dataset), "--output", str(run)],
                cwd=ROOT,
                env={**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "2"},
                capture_output=True, encoding="utf-8", timeout=130,
            )
            if trained.returncode:
                self.fail(f"training failed: {trained.stderr}\n{trained.stdout}")
            comments = root / "comments"
            dirs = make_dirs(comments, {"门店A": {"a01": "排队太久", "a02": "上菜很慢"}})
            output = root / "out"
            analyzed = subprocess.run(
                [sys.executable, "-m", "aspect_detection", "batch", "--dirs", *map(str, dirs),
                 "--run", str(run), "--output", str(output)],
                cwd=ROOT,
                env={**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "2"},
                capture_output=True, encoding="utf-8", timeout=130,
            )
            if analyzed.returncode:
                self.fail(f"batch failed: {analyzed.stderr}\n{analyzed.stdout}")
            result = json.loads(analyzed.stdout)
            self.assertEqual(result["total_reviews"], 2)
            self.assertEqual(result["sources"], 1)
            self.assertEqual(Path(result["output"]).resolve(), output.resolve())
            with (output / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(stream)), 2 * 18 + 1)
            self.assertTrue((output / "summary.json").is_file())
            self.assertTrue((output / "pain_points.csv").is_file())
            self.assertTrue((output / "report.md").is_file())
            with (output / "result_log.jsonl").open(encoding="utf-8") as stream:
                self.assertEqual(len(list(stream)), 2)


if __name__ == "__main__":
    unittest.main()
