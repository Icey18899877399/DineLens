"""Validate the pain-point ranking against gold labels and list error cases."""

import csv
import json
from pathlib import Path

import numpy as np

from .data import ASPECT_KEYS, ASPECTS, SENTIMENT_VALUES, UNMENTIONED
from .evidence_eval import _display_review

ASPECT_BY_KEY = {aspect.key: aspect for aspect in ASPECTS}
VALID_POLARITIES = {UNMENTIONED, *SENTIMENT_VALUES}
REQUIRED_PREDICTION_COLUMNS = {"id", "aspect", "group", "name", "gold_sentiment", "sentiment", "score"}
REQUIRED_REVIEW_COLUMNS = {"id", "review", "star"}
ERROR_COLUMNS = ("review_id", "aspect", "group", "name", "kind", "gold_sentiment", "sentiment",
                 "score", "star", "review")
TOP_K = (3, 5, 10)


def _average_ranks(values):
    """One-based average ranks, rank 1 for the largest value; ties share
    the mean of their descending positions."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        ranks[order[start:end + 1]] = (start + end + 2) / 2
        start = end + 1
    return ranks


def spearman(gold, predicted):
    """Pearson correlation of average ranks; None when a vector is all tied."""
    gold = np.asarray(gold, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if not len(gold) or gold.std() == 0 or predicted.std() == 0:
        return None
    ranks = np.stack((_average_ranks(gold), _average_ranks(predicted)))
    return float(np.corrcoef(ranks)[0, 1])


def kendall_tau_b(gold, predicted):
    """Kendall tau-b with tie adjustment; None when the denominator vanishes."""
    gold = np.asarray(gold, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    concordant = discordant = ties_gold = ties_pred = 0
    for i in range(len(gold)):
        for j in range(i + 1, len(gold)):
            dg = gold[i] - gold[j]
            dp = predicted[i] - predicted[j]
            if dg == 0:
                ties_gold += 1
                if dp == 0:
                    ties_pred += 1
            elif dp == 0:
                ties_pred += 1
            elif (dg > 0) == (dp > 0):
                concordant += 1
            else:
                discordant += 1
    total = len(gold) * (len(gold) - 1) / 2
    denominator = ((total - ties_gold) * (total - ties_pred)) ** 0.5
    return (concordant - discordant) / denominator if denominator else None


def ndcg(gains_in_predicted_order, ideal_gains=None):
    """NDCG with the gold negative counts as gains; None when IDCG is zero."""
    predicted_gains = np.asarray(gains_in_predicted_order, dtype=float)
    ideal = (
        np.asarray(ideal_gains, dtype=float)
        if ideal_gains is not None
        else np.sort(predicted_gains)[::-1]
    )
    discounts = 1.0 / np.log2(np.arange(2, len(predicted_gains) + 2))
    dcg = float((predicted_gains * discounts).sum())
    idcg = float((ideal * discounts).sum())
    return dcg / idcg if idcg > 0 else None


def top_k_overlap(gold_order, predicted_order, k):
    overlap = len(set(gold_order[:k]) & set(predicted_order[:k]))
    return overlap, overlap / k


def evaluate_ranking(aspect_rows):
    """Compare per-aspect gold and predicted negative counts on the 18 aspects.

    aspect_rows entries need aspect/group/name/gold_negative/negative. The
    returned aspects list is ordered by gold negative count descending, ties
    broken by aspect key.
    """
    by_key = {row["aspect"]: row for row in aspect_rows}
    if set(by_key) != set(ASPECT_BY_KEY) or len(by_key) != len(ASPECTS):
        raise ValueError("排行校验需要全部 18 个方面的计数")
    gold = np.array([by_key[key]["gold_negative"] for key in ASPECT_KEYS], dtype=float)
    predicted = np.array([by_key[key]["negative"] for key in ASPECT_KEYS], dtype=float)
    gold_ranks = _average_ranks(gold)
    pred_ranks = _average_ranks(predicted)
    key_index = {key: index for index, key in enumerate(ASPECT_KEYS)}
    gold_order = sorted(ASPECT_KEYS, key=lambda key: (-by_key[key]["gold_negative"], key))
    pred_order = sorted(ASPECT_KEYS, key=lambda key: (-by_key[key]["negative"], key))
    metrics = {
        "spearman": spearman(gold, predicted),
        "kendall_tau_b": kendall_tau_b(gold, predicted),
        "ndcg": ndcg([by_key[key]["gold_negative"] for key in pred_order]),
        "top_k_overlap": {
            str(k): dict(zip(("overlap", "ratio"), top_k_overlap(gold_order, pred_order, k)))
            for k in TOP_K
        },
    }
    return {
        "metrics": metrics,
        "aspects": [
            {
                "aspect": key,
                "group": by_key[key]["group"],
                "name": by_key[key]["name"],
                "gold_negative": int(by_key[key]["gold_negative"]),
                "negative": int(by_key[key]["negative"]),
                "gold_rank": float(gold_ranks[key_index[key]]),
                "pred_rank": float(pred_ranks[key_index[key]]),
            }
            for key in gold_order
        ],
    }


def error_rows(review_rows):
    """Mark false-positive and false-negative negative aspects per review.

    review_rows entries need id/aspect/group/name/gold_sentiment/sentiment/score
    plus any extra fields (star/review) that are passed through. Sorted by
    aspect order, confidence descending, then id.
    """
    aspect_order = {key: index for index, key in enumerate(ASPECT_KEYS)}
    errors = []
    for row in review_rows:
        if row["sentiment"] == -1 and row["gold_sentiment"] != -1:
            errors.append({**row, "kind": "fp"})
        elif row["gold_sentiment"] == -1 and row["sentiment"] != -1:
            errors.append({**row, "kind": "fn"})
    return sorted(errors, key=lambda row: (aspect_order[row["aspect"]], -row["score"], row["id"]))


def error_counts(errors):
    counts = {"total": len(errors), "fp": 0, "fn": 0,
              "aspects": {key: {"fp": 0, "fn": 0} for key in ASPECT_BY_KEY}}
    for row in errors:
        counts[row["kind"]] += 1
        counts["aspects"][row["aspect"]][row["kind"]] += 1
    return counts


def build_ranking_report(counts_rows, errors):
    """Merge the ranking metrics with per-aspect error counts."""
    counts = error_counts(errors)
    ranking = evaluate_ranking(counts_rows)
    report = {**ranking, "error_counts": counts}
    by_key = {row["aspect"]: row for row in report["aspects"]}
    for key, pair in counts["aspects"].items():
        by_key[key].update(fp=pair["fp"], fn=pair["fn"])
    return report


def _read_predictions(path):
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_PREDICTION_COLUMNS.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name} 缺少列：{', '.join(sorted(missing))}")
        for raw in reader:
            location = f"{path.name} 第 {reader.line_num} 行"
            key = raw["aspect"]
            if key not in ASPECT_BY_KEY:
                raise ValueError(f"{location} 包含未知方面：{key}")
            review_id = raw["id"]
            if (review_id, key) in seen:
                raise ValueError(f"{location} 的评论 ID 与方面组合重复")
            seen.add((review_id, key))
            try:
                gold_sentiment, sentiment = int(raw["gold_sentiment"]), int(raw["sentiment"])
                score = float(raw["score"])
            except ValueError:
                raise ValueError(f"{location} 的标签或分数无法解析") from None
            if gold_sentiment not in VALID_POLARITIES or sentiment not in VALID_POLARITIES:
                raise ValueError(f"{location} 包含无效的情感标签")
            rows.append({
                "id": review_id,
                "aspect": key,
                "group": raw["group"],
                "name": raw["name"],
                "gold_sentiment": gold_sentiment,
                "sentiment": sentiment,
                "score": score,
            })
    return rows


def read_run_predictions(run, dataset, split="test"):
    """Read run predictions joined with the dataset split texts and stars.

    Returns (review_rows, reviews) where review_rows extend the prediction
    rows with star/review and reviews maps id to (text, star).
    """
    predictions_path = run / f"{split}_predictions.csv"
    if not predictions_path.is_file():
        raise ValueError(f"找不到预测文件：{predictions_path}")
    rows = _read_predictions(predictions_path)
    reviews_path = dataset / f"{split}.csv"
    with reviews_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_REVIEW_COLUMNS.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{reviews_path.name} 缺少列：{', '.join(sorted(missing))}")
        reviews = {raw["id"]: (raw["review"], raw["star"]) for raw in reader}
    per_review = {}
    for row in rows:
        if row["id"] not in reviews:
            raise ValueError(f"预测文件的评论 {row['id']} 不在 {split}.csv 中")
        text, star = reviews[row["id"]]
        per_review.setdefault(row["id"], []).append({**row, "star": star, "review": text})
    for review_id, entries in per_review.items():
        if len(entries) != len(ASPECTS):
            raise ValueError(f"评论 {review_id} 应有 {len(ASPECTS)} 行预测，实际 {len(entries)} 行")
    return [row for entries in per_review.values() for row in entries], reviews


def write_ranking_report(run, dataset, output, split="test"):
    """Write ranking_report.json and errors.csv under a new output directory."""
    rows, reviews = read_run_predictions(run, dataset, split)
    counts_rows = []
    for aspect in ASPECTS:
        gold_negative = sum(row["gold_sentiment"] == -1 for row in rows if row["aspect"] == aspect.key)
        negative = sum(row["sentiment"] == -1 for row in rows if row["aspect"] == aspect.key)
        counts_rows.append({
            "aspect": aspect.key,
            "group": aspect.group,
            "name": aspect.name,
            "gold_negative": gold_negative,
            "negative": negative,
        })
    errors = error_rows(rows)
    report = build_ranking_report(counts_rows, errors)
    report.update(
        run=str(run), dataset=str(dataset), split=split, n_reviews=len(reviews),
    )
    output = Path(output)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir()
    except FileExistsError:
        raise FileExistsError(f"输出目录已存在，请指定新的 --output：{output}") from None
    with (output / "ranking_report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    with (output / "errors.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(ERROR_COLUMNS)
        for row in errors:
            writer.writerow(
                (row["id"], row["aspect"], row["group"], row["name"], row["kind"],
                 row["gold_sentiment"], row["sentiment"], row["score"], row["star"],
                 _display_review(row["review"]))
            )
    return report
