"""Batch pain-point analysis: scan text directories, analyze, and save results."""

import csv
import json
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .data import ASPECTS, SENTIMENTS, UNMENTIONED
from .pipeline import load_predictor

ROOT = Path(__file__).resolve().parents[1]
MAX_BATCH_REVIEWS = 2000
PREVIEW_LENGTH = 112
# Match the preview flattening used by the review web site.
NEWLINES = re.compile(r"\\+[rn]|[\r\n]+")
PREDICTION_COLUMNS = (
    "source", "id", "review", "aspect", "group", "name", "mentioned", "score",
    "threshold", "sentiment", "sentiment_name",
    *(f"{key}_score" for _, key, _ in SENTIMENTS),
)
PAIN_COLUMNS = ("rank", "aspect", "group", "name", "negative", "share", "total_reviews")
RESULT_LOG = "result_log.jsonl"
EVIDENCE_METHODS = (("tfidf", "TF-IDF"), ("textrank", "TextRank"))


@dataclass(frozen=True)
class ReviewText:
    source: str
    review_id: str
    path: Path
    text: str


def _display_review(review):
    # Keep operator-prefixed reviews as literal text when opening the CSV in Excel.
    if review.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + review
    return review


def _preview(text):
    flat = NEWLINES.sub(" ", text).strip()
    return flat[:PREVIEW_LENGTH].rstrip() + ("…" if len(flat) > PREVIEW_LENGTH else "")


def _read_utf8(path):
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"无法以 UTF-8 读取：{path}，请另存为 UTF-8") from None


def load_reviews(dirs):
    """Scan each directory's top-level .txt files, one review per file.

    The file stem is the review id and the directory name is the source
    group. Returns (items, skipped_dirs) where skipped_dirs holds the names
    of directories without any .txt file.
    """
    seen_dirs = set()
    seen_sources = {}
    seen_ids = set()
    items = []
    skipped = []
    for raw in dirs:
        directory = Path(raw)
        resolved = directory.resolve()
        if resolved in seen_dirs:
            raise ValueError(f"目录重复：{raw}")
        seen_dirs.add(resolved)
        if not directory.is_dir():
            raise ValueError(f"目录不存在或不是目录：{raw}")
        source = directory.name
        if source in seen_sources:
            raise ValueError(f"来源目录重名：{source}，请重命名后重试")
        seen_sources[source] = directory
        files = sorted(directory.glob("*.txt"))
        if not files:
            skipped.append(source)
            continue
        for file in files:
            review_id = file.stem
            if review_id in seen_ids:
                raise ValueError(f"评论 ID 重复：{review_id}（{file}）")
            seen_ids.add(review_id)
            text = _read_utf8(file)
            if not text.strip():
                raise ValueError(f"评论正文为空：{file}")
            items.append(ReviewText(source, review_id, file, text))
    if not items:
        raise ValueError("目录中没有找到任何 .txt 评论文件")
    if len(items) > MAX_BATCH_REVIEWS:
        raise ValueError(f"评论文件超过 {MAX_BATCH_REVIEWS:,} 个上限，请分批处理")
    return items, skipped


def _negative_counts(items, predictions):
    counts = Counter()
    top_rows = {aspect.key: [] for aspect in ASPECTS}
    negative_reviews = 0
    for item, rows in zip(items, predictions):
        negative = False
        for row in rows:
            if row["sentiment"] == -1:
                negative = True
                counts[row["aspect"]] += 1
                top_rows[row["aspect"]].append((row["score"], item, _preview(item.text)))
        negative_reviews += negative
    return counts, top_rows, negative_reviews


def _pain_points(items, counts, top_rows):
    total = len(items)
    ranked = sorted(ASPECTS, key=lambda aspect: (-counts[aspect.key], aspect.key))
    points = []
    for rank, aspect in enumerate(ranked, start=1):
        negative = counts[aspect.key]
        if not negative:
            continue
        candidates = sorted(top_rows[aspect.key], key=lambda entry: -entry[0])[:3]
        points.append({
            "rank": rank,
            "aspect": aspect.key,
            "group": aspect.group,
            "name": aspect.name,
            "negative": negative,
            "share": negative / total,
            "top_reviews": [
                {"source": item.source, "id": item.review_id, "score": score, "preview": preview}
                for score, item, preview in candidates
            ],
        })
    return points


def _sources(items, predictions, counts):
    groups = {}
    for item, rows in zip(items, predictions):
        group = groups.setdefault(item.source, {"reviews": 0, "negative_reviews": 0})
        group["reviews"] += 1
        group["negative_reviews"] += any(row["sentiment"] == -1 for row in rows)
    return [
        {
            "source": source,
            "reviews": group["reviews"],
            "negative_reviews": group["negative_reviews"],
            "pain_points": [
                {
                    "aspect": aspect.key,
                    "group": aspect.group,
                    "name": aspect.name,
                    "negative": counts[aspect.key],
                }
                for aspect in sorted(ASPECTS, key=lambda aspect: (-counts[aspect.key], aspect.key))
                if counts[aspect.key] > 0
            ][:5],
        }
        for source, group in groups.items()
    ]


def _write_csv(path, columns, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _result_record(item, rows):
    """One review per line, following Appendix 1: every value is a one-item list."""
    label = {row["aspect"]: f"{row['group']}·{row['name']}" for row in rows}
    mentioned = [row for row in rows if row["mentioned"]]
    negative = [row for row in mentioned if row["sentiment"] == -1]
    evidence = {}
    for row in negative:
        spans = row.get("evidence") or {}
        texts = {name: spans[key]["text"] for key, name in EVIDENCE_METHODS if spans.get(key)}
        if texts:
            evidence[label[row["aspect"]]] = texts
    record = {
        "TimeStamp": str(time.time()),
        "FileName": item.path.name,
        "Title": "",
        "来源目录": item.source,
        "提及方面": "、".join(label[row["aspect"]] for row in mentioned),
        "各方面情感": {label[row["aspect"]]: row["sentiment_name"] for row in mentioned},
        "负面方面": "、".join(label[row["aspect"]] for row in negative),
        "负面证据": evidence,
        "Document": item.text,
    }
    return {key: [value] for key, value in record.items()}


def _write_result_log(path, items, predictions):
    with path.open("x", encoding="utf-8") as stream:
        for item, rows in zip(items, predictions):
            stream.write(json.dumps(_result_record(item, rows), ensure_ascii=False) + "\n")


def _write_report(path, summary):
    lines = [
        "# 批量痛点分析报告",
        "",
        f"- 评论总数：{summary['total_reviews']}",
        f"- 含负面评论：{summary['negative_reviews']}",
        f"- 模型：{summary['run']}",
        f"- 原文证据：{'开启' if summary['evidence'] else '关闭'}",
        f"- 来源目录：{len(summary['sources'])} 个"
        + (f"，跳过空目录：{', '.join(summary['skipped_dirs'])}" if summary["skipped_dirs"] else ""),
        "",
        "## 痛点排行",
        "",
        "| 排名 | 方面 | 分组 | 负面条数 | 占比 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for point in summary["pain_points"]:
        lines.append(
            f"| {point['rank']} | {point['name']} | {point['group']} "
            f"| {point['negative']} | {point['share']:.1%} |"
        )
    lines += ["", "## 各来源概况", ""]
    for source in summary["sources"]:
        lines.append(
            f"### {source['source']}（{source['reviews']} 条，含负面 {source['negative_reviews']} 条）"
        )
        for point in source["pain_points"]:
            lines.append(f"- {point['name']}：{point['negative']} 条负面")
        lines.append("")
    lines += [
        "## 输出文件",
        "",
        "- `predictions.csv`：每条评论 18 个方面的逐条预测",
        "- `summary.json`：总览与排行（机器可读）",
        "- `pain_points.csv`：痛点排行表",
        f"- `{RESULT_LOG}`：每条评论一行的分析记录（TimeStamp、FileName、Title、分析结果、Document）",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_batch(dirs, run=None, output=None, device="auto", evidence=False,
              tfidf_run=None, predictor=None, extractor=None):
    """Analyze all .txt reviews under dirs and save the ranked pain points.

    predictor/extractor may be injected (the web server caches them); otherwise
    they are loaded from run and tfidf_run. Returns the summary dict, which
    also describes the files written to the output directory.
    """
    items, skipped = load_reviews(dirs)
    if output is None:
        output = ROOT / "runs" / "batch" / datetime.now().strftime("%Y%m%d-%H%M%S")
    else:
        output = Path(output)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir()
    except FileExistsError:
        raise FileExistsError(f"输出目录已存在，请指定新的 --output：{output}") from None

    if predictor is None:
        print(f"正在加载模型并分析 {len(items)} 条评论…", file=sys.stderr)
        predictor = load_predictor(run, device)
    else:
        print(f"正在分析 {len(items)} 条评论…", file=sys.stderr)
    predictions = predictor.predict_many([item.text for item in items])
    if not predictions or "sentiment" not in predictions[0][0]:
        raise ValueError("批量痛点分析需要功能 2 的情感模型，请使用 --task sentiment 训练的运行目录")

    if evidence:
        if extractor is None:
            from .evidence import load_evidence_extractor

            extractor = load_evidence_extractor(tfidf_run)
        predictions = [
            extractor.annotate_predictions(item.text, rows) for item, rows in zip(items, predictions)
        ]

    counts, top_rows, negative_reviews = _negative_counts(items, predictions)
    points = _pain_points(items, counts, top_rows)
    summary = {
        "output": str(output.resolve()),
        "run": str(run),
        "device": device,
        "evidence": evidence,
        "total_reviews": len(items),
        "negative_reviews": negative_reviews,
        "sources": _sources(items, predictions, counts),
        "skipped_dirs": skipped,
        "pain_points": points,
    }
    _write_json(output / "summary.json", summary)
    _write_report(output / "report.md", summary)
    _write_csv(
        output / "pain_points.csv", PAIN_COLUMNS,
        [
            (point["rank"], point["aspect"], point["group"], point["name"],
             point["negative"], point["share"], summary["total_reviews"])
            for point in points
        ],
    )
    columns = [*PREDICTION_COLUMNS, *(["evidence"] if evidence else [])]
    rows = []
    for item, predictions_rows in zip(items, predictions):
        for row in predictions_rows:
            record = (
                item.source, item.review_id, _display_review(item.text),
                row["aspect"], row["group"], row["name"], row["mentioned"],
                row["score"], row["threshold"], row["sentiment"], row["sentiment_name"],
                *(
                    row["sentiment_scores"][key] if row["sentiment_scores"] else ""
                    for _, key, _ in SENTIMENTS
                ),
            )
            if evidence:
                record += (
                    json.dumps(row["evidence"], ensure_ascii=False, separators=(",", ":"))
                    if row.get("evidence") else "",
                )
            rows.append(record)
    _write_csv(output / "predictions.csv", columns, rows)
    _write_result_log(output / RESULT_LOG, items, predictions)
    return summary
