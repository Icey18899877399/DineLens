"""Export the read-only review site as static files for GitHub Pages."""
import argparse
import json
import re
import shutil
from pathlib import Path

from .catalog import ASPECT_BY_KEY
from .server import PUBLIC, ReviewApp

ADAPTER = Path(__file__).with_name("pages") / "static-api.js"
ROOT_LINK = re.compile(r'\b(href|src)="/(?!/)')
FIRST_SCRIPT = '<script src="evaluation.js'
REVIEW_ID = re.compile(r"\w+")


def rewrite_html(html):
    """Make root-relative links relative so the site works under /<repo>/."""
    html = ROOT_LINK.sub(r'\1="', html)
    if FIRST_SCRIPT not in html:
        raise ValueError("index.html 缺少 evaluation.js，无法注入静态数据脚本")
    return html.replace(FIRST_SCRIPT, '<script src="static-api.js" defer></script>\n  ' + FIRST_SCRIPT, 1)


def rewrite_css(css):
    return css.replace('url("/assets/', 'url("assets/')


def _dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.write_text(text, encoding="utf-8")


def browse_lists(catalog):
    """All review id orderings the filter UI can request, keyed by "aspect|sentiment"."""
    lists = {}
    for aspect in ("", *ASPECT_BY_KEY):
        for sentiment in ("", "-1", "0", "1"):
            ids, offset = [], 0
            while offset is not None:
                page = catalog.browse(aspect or None, int(sentiment) if sentiment else None, offset, 24)
                ids.extend(item["id"] for item in page["items"])
                offset = page["next_offset"]
            lists[f"{aspect}|{sentiment}"] = ids
    return lists


def review_index(catalog):
    """Preview text plus mentioned aspects; the browser orders tags like ReviewCatalog._preview."""
    index = {}
    for review_id in catalog.reviews:
        preview = catalog._preview(review_id, None, None)
        rows = [row for row in catalog.predictions[review_id].values() if row["mentioned"]]
        index[review_id] = {
            "preview": preview["preview"],
            "star": preview["star"],
            "rows": [[row["aspect"], row["sentiment"], row["score"]] for row in rows],
        }
    return index


def export(output: Path):
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(PUBLIC, output)
    (output / "index.html").write_text(
        rewrite_html((PUBLIC / "index.html").read_text(encoding="utf-8")), encoding="utf-8")
    (output / "styles.css").write_text(
        rewrite_css((PUBLIC / "styles.css").read_text(encoding="utf-8")), encoding="utf-8")
    shutil.copy2(ADAPTER, output / "static-api.js")
    (output / ".nojekyll").write_text("", encoding="utf-8")

    app = ReviewApp()
    data = output / "data"
    _dump(data / "overview.json", app.overview)
    _dump(data / "metrics.json", app.metrics)
    _dump(data / "ranking.json", app.ranking())
    _dump(data / "errors.json", [app._error_preview(error) for error in app._errors])
    _dump(data / "browse.json", browse_lists(app.catalog))
    _dump(data / "reviews.json", review_index(app.catalog))
    for review_id in app.catalog.reviews:
        if not REVIEW_ID.fullmatch(review_id):
            raise ValueError(f"评论 ID 不能用作文件名：{review_id!r}")
        _dump(data / "review" / f"{review_id}.json", app.detail(review_id))
    print(f"Exported {len(app.catalog.reviews):,} reviews to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="导出 GitHub Pages 静态网页")
    parser.add_argument("--output", type=Path, default=Path("_site"))
    export(parser.parse_args().output)

