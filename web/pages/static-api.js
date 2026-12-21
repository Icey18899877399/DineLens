// GitHub Pages has no Python server. This shim answers the site's /api/ GET
// requests from JSON files exported by `python -m web.export_static`.
(() => {
  const nativeFetch = window.fetch.bind(window);
  const POLARITY_ORDER = {"-1": 0, "1": 1, "0": 2};
  const PAGE = 6;
  const ERROR_PAGE = 10;
  const OFFLINE = "在线演示版不含本地模型。请按 README 在本机运行 web.server 使用此功能。";
  const cache = new Map();

  function load(name) {
    if (!cache.has(name)) {
      cache.set(name, nativeFetch("data/" + name).then((response) => {
        if (!response.ok) throw Object.assign(new Error(name), {status: response.status});
        return response.json();
      }));
      cache.get(name).catch(() => cache.delete(name));
    }
    return cache.get(name);
  }

  function page(items, offset, size) {
    return {
      items: items.slice(offset, offset + size),
      total: items.length,
      next_offset: offset + size < items.length ? offset + size : null,
    };
  }

  // Same ordering as ReviewCatalog._preview in web/catalog.py.
  function preview(id, review, labels, focus, sentiment) {
    const rows = [...review.rows].sort((a, b) =>
      (a[0] !== focus) - (b[0] !== focus) ||
      (sentiment !== null && a[1] !== sentiment) - (sentiment !== null && b[1] !== sentiment) ||
      POLARITY_ORDER[a[1]] - POLARITY_ORDER[b[1]] ||
      b[2] - a[2]);
    const tags = rows.slice(0, 3).map(([aspect, value]) => ({aspect, name: labels[aspect], sentiment: value}));
    return {id, preview: review.preview, star: review.star, tags};
  }

  async function reviews(query) {
    const aspect = query.get("aspect") || "";
    const sentiment = query.get("sentiment") || "";
    const [lists, index, overview] = await Promise.all([load("browse.json"), load("reviews.json"), load("overview.json")]);
    const ids = lists[aspect + "|" + sentiment];
    if (!ids) throw Object.assign(new Error("评论筛选参数无效"), {status: 400});
    const labels = Object.fromEntries(overview.aspects.map(row => [row.aspect, row.label]));
    const result = page(ids, Number(query.get("offset") || 0), PAGE);
    result.items = result.items.map(id =>
      preview(id, index[id], labels, aspect || null, sentiment ? Number(sentiment) : null));
    return result;
  }

  async function errors(query) {
    const aspect = query.get("aspect");
    const kind = query.get("kind");
    const items = (await load("errors.json")).filter(row =>
      (!aspect || row.aspect === aspect) && (!kind || row.kind === kind));
    return page(items, Number(query.get("offset") || 0), ERROR_PAGE);
  }

  async function route(path, query) {
    if (path === "/api/overview") return load("overview.json");
    if (path === "/api/metrics") return load("metrics.json");
    if (path === "/api/ranking") return load("ranking.json");
    if (path === "/api/reviews") return reviews(query);
    if (path === "/api/errors") return errors(query);
    if (path === "/api/review") {
      const id = query.get("id") || "";
      if (!/^\w+$/.test(id)) throw Object.assign(new Error("这条评论未找到"), {status: 404});
      return load("review/" + id + ".json");
    }
    throw Object.assign(new Error("找不到该页面"), {status: 404});
  }

  function reply(value, status = 200) {
    return new Response(JSON.stringify(value), {
      status, headers: {"Content-Type": "application/json; charset=utf-8"},
    });
  }

  window.fetch = async (input, options = {}) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.origin);
    if (!url.pathname.startsWith("/api/")) return nativeFetch(input, options);
    if ((options.method || "GET").toUpperCase() !== "GET") return reply({message: OFFLINE}, 503);
    try {
      return reply(await route(url.pathname, url.searchParams));
    } catch (error) {
      const status = error.status === 404 ? 404 : error.status === 400 ? 400 : 503;
      const message = status === 404 ? "这条评论未找到" : status === 400 ? error.message : "暂时无法读取评论，请重试";
      return reply({message}, status);
    }
  };

  // Tell visitors up front which features need the local server.
  document.addEventListener("DOMContentLoaded", () => {
    const note = document.createElement("p");
    note.className = "state";
    note.textContent = "在线演示版：「分析我的评论」和「批量痛点」需要在本机运行 web.server，其余内容来自 4,940 条测试集预测。";
    document.querySelector(".hero-copy")?.append(note);
    for (const id of ["batch-pick", "batch-button", "analyze-button"]) {
      const control = document.getElementById(id);
      if (control) control.title = OFFLINE;
    }
  });
})();
