import csv
import json
from pathlib import Path
import tempfile
import unittest

from test_aspect_detection import KEYS


class TestMetrics(unittest.TestCase):
    def test_spearman_extremes_and_none(self):
        from aspect_detection.ranking import spearman

        self.assertAlmostEqual(spearman([5, 4, 3, 2, 1], [1, 2, 3, 4, 5]), -1.0, places=6)
        self.assertAlmostEqual(spearman([3, 1, 2], [3, 1, 2]), 1.0, places=6)
        self.assertIsNone(spearman([0, 0, 0], [1, 2, 3]))

    def test_kendall_tau_b_worked_vectors(self):
        from aspect_detection.ranking import kendall_tau_b

        self.assertAlmostEqual(kendall_tau_b([2, 2, 1, 1, 0], [2, 1, 1, 0, 0]), 0.75)
        self.assertAlmostEqual(kendall_tau_b([5, 4, 3, 2, 1], [1, 2, 3, 4, 5]), -1.0)
        self.assertAlmostEqual(kendall_tau_b([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertIsNone(kendall_tau_b([1, 1, 1], [1, 1, 1]))

    def test_ndcg_worked_vector(self):
        from aspect_detection.ranking import ndcg

        self.assertAlmostEqual(ndcg([1, 2, 3, 4, 5]), 0.7222, places=4)
        self.assertAlmostEqual(ndcg([5, 4, 3, 2, 1]), 1.0)
        self.assertIsNone(ndcg([0, 0, 0]))

    def test_top_k_overlap(self):
        from aspect_detection.ranking import top_k_overlap

        self.assertEqual(top_k_overlap(["a", "b", "c", "d", "e"], ["c", "b", "a", "e", "d"], 3), (3, 1.0))
        self.assertEqual(top_k_overlap(["a", "b", "c", "d", "e"], ["c", "b", "a", "e", "d"], 5), (5, 1.0))
        self.assertEqual(top_k_overlap(["a", "b", "c"], ["d", "e", "f"], 3), (0, 0.0))


def count_rows(gold, negative):
    rows = []
    for index, key in enumerate(KEYS):
        name = "方面" + str(index)
        rows.append({
            "aspect": key, "group": "组" + str(index // 4), "name": name,
            "gold_negative": gold[index], "negative": negative[index],
        })
    return rows


class TestEvaluateRanking(unittest.TestCase):
    def test_orders_by_gold_and_reports_ranks(self):
        from aspect_detection.ranking import evaluate_ranking

        gold = [5, 4, 3, 2, 1] + [0] * 13
        negative = [1, 2, 3, 4, 5] + [0] * 13
        report = evaluate_ranking(count_rows(gold, negative))
        self.assertEqual([row["aspect"] for row in report["aspects"][:5]], list(KEYS[:5]))
        self.assertEqual([row["gold_rank"] for row in report["aspects"][:5]], [1, 2, 3, 4, 5])
        self.assertEqual([row["pred_rank"] for row in report["aspects"][:5]], [5, 4, 3, 2, 1])
        # 13 tied zeros: rank correlation of ranks, 282.5 / 302.5.
        self.assertAlmostEqual(report["metrics"]["spearman"], 113 / 121, places=6)
        self.assertAlmostEqual(report["metrics"]["ndcg"], 0.7222, places=4)
        # 金标 Top-3 {K0,K1,K2}，预测 Top-3 {K4,K3,K2}，交集只有 K2。
        self.assertEqual(report["metrics"]["top_k_overlap"]["3"], {"overlap": 1, "ratio": 1 / 3})

    def test_pairs_values_with_their_own_aspect_names(self):
        # 计数不按方面顺序排列时，每个方面仍须报告自己的数值
        from aspect_detection.ranking import evaluate_ranking

        gold = [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0]
        negative = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 0]
        report = evaluate_ranking(count_rows(gold, negative))
        by_key = {row["aspect"]: row for row in report["aspects"]}
        self.assertEqual(by_key[KEYS[0]]["gold_negative"], 2)
        self.assertEqual(by_key[KEYS[0]]["negative"], 1)
        self.assertEqual(by_key[KEYS[16]]["gold_negative"], 3)
        self.assertEqual(by_key[KEYS[16]]["negative"], 9)
        self.assertEqual(by_key[KEYS[16]]["gold_rank"], 1)
        self.assertEqual(by_key[KEYS[0]]["gold_rank"], 2)

    def test_ties_share_average_ranks(self):
        from aspect_detection.ranking import evaluate_ranking

        gold = [10, 10] + [0] * 16
        negative = [1, 1] + [0] * 16
        report = evaluate_ranking(count_rows(gold, negative))
        self.assertEqual(report["aspects"][0]["gold_rank"], 1.5)
        self.assertEqual(report["aspects"][1]["gold_rank"], 1.5)
        self.assertEqual(report["aspects"][2]["gold_rank"], 10.5)
        self.assertAlmostEqual(report["metrics"]["spearman"], 1.0, places=6)

    def test_requires_all_eighteen_aspects(self):
        from aspect_detection.ranking import evaluate_ranking

        with self.assertRaises(ValueError):
            evaluate_ranking(count_rows([1] * 18, [1] * 18)[:17])
        rows = count_rows([1] * 18, [1] * 18)
        rows[-1] = {**rows[-1], "aspect": "Not#An#Aspect"}
        with self.assertRaises(ValueError):
            evaluate_ranking(rows)


class TestErrors(unittest.TestCase):
    def test_marks_and_sorts_error_rows(self):
        from aspect_detection.ranking import error_rows

        rows = [
            {"id": "b", "aspect": KEYS[1], "group": "g", "name": "n",
             "gold_sentiment": -1, "sentiment": 0, "score": 0.8, "review": "乙"},
            {"id": "a", "aspect": KEYS[0], "group": "g", "name": "n",
             "gold_sentiment": 1, "sentiment": -1, "score": 0.6, "review": "甲"},
            {"id": "c", "aspect": KEYS[0], "group": "g", "name": "n",
             "gold_sentiment": -2, "sentiment": -1, "score": 0.9, "review": "丙"},
            {"id": "d", "aspect": KEYS[0], "group": "g", "name": "n",
             "gold_sentiment": -1, "sentiment": -1, "score": 0.5, "review": "丁"},
        ]
        errors = error_rows(rows)
        self.assertEqual([(row["id"], row["kind"]) for row in errors],
                         [("c", "fp"), ("a", "fp"), ("b", "fn")])
        self.assertEqual(errors[0]["review"], "丙")

    def test_counts_fill_all_aspects(self):
        from aspect_detection.ranking import error_counts

        errors = [
            {"aspect": KEYS[0], "kind": "fp"},
            {"aspect": KEYS[0], "kind": "fn"},
            {"aspect": KEYS[1], "kind": "fn"},
        ]
        counts = error_counts(errors)
        self.assertEqual(counts["total"], 3)
        self.assertEqual(counts["fp"], 1)
        self.assertEqual(counts["fn"], 2)
        self.assertEqual(counts["aspects"][KEYS[0]], {"fp": 1, "fn": 1})
        self.assertEqual(counts["aspects"][KEYS[2]], {"fp": 0, "fn": 0})


def write_predictions(run, rows):
    columns = ("id", "aspect", "group", "name", "gold_sentiment", "sentiment", "score")
    with (run / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for review_id, aspect, gold_sentiment, sentiment, score in rows:
            writer.writerow((review_id, aspect, "组", "名", gold_sentiment, sentiment, score))


def write_reviews(dataset, entries):
    with (dataset / "test.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "review", "star", *KEYS))
        for review_id, text, star in entries:
            writer.writerow((review_id, text, star, *([-2] * len(KEYS))))


def fixture_run(folder):
    run = folder / "run"
    run.mkdir()
    dataset = folder / "dataset"
    dataset.mkdir()
    rows = []
    for review_id in ("r0", "r1"):
        for index, key in enumerate(KEYS):
            if review_id == "r0" and index == 0:
                gold_sentiment, sentiment = -1, 1
            elif review_id == "r0" and index == 1:
                gold_sentiment, sentiment = 1, -1
            else:
                gold_sentiment, sentiment = -2, -2
            rows.append((review_id, key, gold_sentiment, sentiment, 0.7))
    write_predictions(run, rows)
    write_reviews(dataset, [("r0", "=甲评论", 3), ("r1", "乙评论", 4)])
    return run, dataset


class TestReadRunPredictions(unittest.TestCase):
    def test_happy_path_joins_reviews(self):
        from aspect_detection.ranking import read_run_predictions

        with tempfile.TemporaryDirectory() as work:
            run, dataset = fixture_run(Path(work))
            rows, reviews = read_run_predictions(run, dataset)
            self.assertEqual(len(rows), 2 * 18)
            self.assertEqual(reviews, {"r0": ("=甲评论", "3"), "r1": ("乙评论", "4")})
            self.assertTrue(all("star" in row and "review" in row for row in rows))

    def test_validations(self):
        from aspect_detection.ranking import read_run_predictions

        with tempfile.TemporaryDirectory() as work:
            run, dataset = fixture_run(Path(work))
            with self.assertRaises(ValueError):
                read_run_predictions(Path(work) / "missing", dataset)
            with (run / "test_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.reader(stream))
            header, data = rows[0], rows[1:]

            def write(records):
                with (run / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                    csv.writer(stream).writerows(records)

            broken = list(data[0])
            broken[6] = "nonsense"  # score
            write([header, broken, *data[1:]])
            with self.assertRaises(ValueError):
                read_run_predictions(run, dataset)

            write([header, data[0], data[0], *data[2:]])
            with self.assertRaises(ValueError):
                read_run_predictions(run, dataset)

            write([header, *data[:-1]])
            with self.assertRaises(ValueError):
                read_run_predictions(run, dataset)

            bad = list(data[0])
            bad[4] = "9"  # gold_sentiment
            write([header, bad, *data[1:]])
            with self.assertRaises(ValueError):
                read_run_predictions(run, dataset)

            unknown = list(data[0])
            unknown[0] = "ghost"
            write([header, unknown, *data[1:]])
            with self.assertRaises(ValueError):
                read_run_predictions(run, dataset)


class TestWriteRankingReport(unittest.TestCase):
    def test_writes_report_and_errors(self):
        from aspect_detection.ranking import write_ranking_report

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            run, dataset = fixture_run(root)
            output = root / "out"
            report = write_ranking_report(run, dataset, output)
            self.assertEqual(report["n_reviews"], 2)
            self.assertIn("spearman", report["metrics"])
            self.assertEqual(len(report["aspects"]), 18)
            self.assertEqual(report["error_counts"]["total"], 2)
            self.assertEqual(report["aspects"][0]["fp"], 0)
            self.assertEqual(report["aspects"][0]["fn"], 1)
            with (output / "ranking_report.json").open(encoding="utf-8") as stream:
                saved = json.load(stream)
            self.assertEqual(saved["metrics"], report["metrics"])
            with (output / "errors.csv").open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream)
                self.assertEqual(next(reader), [
                    "review_id", "aspect", "group", "name", "kind",
                    "gold_sentiment", "sentiment", "score", "star", "review",
                ])
                rows = list(reader)
            self.assertEqual(len(rows), 2)
            self.assertEqual({row[0] for row in rows}, {"r0"})
            self.assertTrue(all(row[4] in ("fp", "fn") for row in rows))
            self.assertTrue(any(row[9].startswith("'=") for row in rows))
            with self.assertRaises(FileExistsError):
                write_ranking_report(run, dataset, output)


if __name__ == "__main__":
    unittest.main()
