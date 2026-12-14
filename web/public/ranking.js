const rankingState = {loaded: false, request: 0, nextOffset: null, aspect: "", kind: ""};

function initRanking() {
  for (const link of document.querySelectorAll('a[href="#ranking"]')) {
    link.addEventListener("click", () => {
      if (!rankingState.loaded) loadReport();
    });
  }
  if (location.hash === "#ranking") loadReport();

  byId("error-aspect").addEventListener("change", () => {
    rankingState.aspect = byId("error-aspect").value;
    loadErrors();
  });
  byId("error-more").addEventListener("click", () => loadErrors(true));
  const controls = [];
  for (const [value, label] of [["", "全部"], ["fp", "误报"], ["fn", "漏报"]]) {
    const control = button(label, "chip", () => {
      rankingState.kind = value;
      for (const item of controls) item.setAttribute("aria-pressed", String(item === control));
      loadErrors();
    });
    if (!value) control.setAttribute("aria-pressed", "true");
    controls.push(control);
    byId("error-kinds").append(control);
  }
}

async function loadReport() {
  const status = byId("ranking-status");
  status.textContent = "正在加载排行校验";
  try {
    const data = await request("/api/ranking");
    rankingState.loaded = true;
    const groups = new Map();
    for (const aspect of data.aspects) {
      if (!groups.has(aspect.group)) {
        const group = element("optgroup");
        group.label = aspect.group;
        groups.set(aspect.group, group);
        byId("error-aspect").append(group);
      }
      const option = element("option", aspect.name);
      option.value = aspect.aspect;
      groups.get(aspect.group).append(option);
    }
    byId("ranking-count").textContent =
      integer.format(data.n_reviews) + " 条测试评论 · 误报 " + integer.format(data.error_counts.fp) +
      " · 漏报 " + integer.format(data.error_counts.fn);
    renderRankingMetrics(byId("ranking-metrics"), data);
    renderRankingPlot(byId("ranking-plot"), data);
    status.textContent = "";
    loadErrors();
  } catch (error) {
    status.textContent = error.message;
  }
}

const metricText = (value) => value === null ? "—" : scoreText(value);

function renderRankingMetrics(container, data) {
  const metrics = data.metrics;
  const cards = element("div", undefined, "metric-cards");
  const entries = [
    ["Spearman ρ", metricText(metrics.spearman)],
    ["Kendall τ-b", metricText(metrics.kendall_tau_b)],
    ["NDCG", metricText(metrics.ndcg)],
    ...Object.entries(metrics.top_k_overlap).map(([k, value]) => [
      "Top-" + k + " 命中", value.overlap + "/" + k,
    ]),
  ];
  for (const [label, value] of entries) {
    const card = element("div", undefined, "metric-card");
    card.append(element("strong", value), element("span", label));
    cards.append(card);
  }
  container.append(cards);
}

function renderRankingPlot(container, data) {
  const section = evaluationSection(
    "负面评论数排行对照",
    "行序按人工金标负面数从高到低。金标与预测条越长代表被提及为负面的评论越多。点击一行可筛选该方面的错例。",
  );
  const chart = element("div", undefined, "aspect-plot");
  const legend = element("div", undefined, "plot-legend");
  for (const [key, name] of [["gold", "人工金标"], ["pred", "模型预测"]]) {
    const item = element("span", name, "plot-key");
    item.prepend(element("i", undefined, "plot-mark " + key));
    item.firstChild.setAttribute("aria-hidden", "true");
    legend.append(item);
  }
  chart.append(legend);
  const axis = element("div", undefined, "aspect-axis");
  axis.append(element("span", "方面"), element("span", ""), element("span", "金标 / 预测"));
  chart.append(axis);
  const max = Math.max(...data.aspects.flatMap(row => [row.gold_negative, row.negative]));
  let lastGroup;
  for (const row of data.aspects) {
    if (row.group !== lastGroup) {
      chart.append(element("p", row.group, "plot-group"));
      lastGroup = row.group;
    }
    const track = element("span", undefined, "score-track");
    track.setAttribute("aria-hidden", "true");
    const gold = element("i", undefined, "plot-mark gold");
    gold.style.width = 100 * row.gold_negative / max + "%";
    const pred = element("i", undefined, "plot-mark pred");
    pred.style.width = 100 * row.negative / max + "%";
    track.append(gold, pred);
    const control = button(undefined, "aspect-plot-row", () => {
      byId("error-aspect").value = row.aspect;
      rankingState.aspect = row.aspect;
      loadErrors();
    });
    control.setAttribute("aria-label", row.name + "，人工负面 " + integer.format(row.gold_negative) +
      " 条，模型预测 " + integer.format(row.negative) + " 条，点按筛选该方面错例");
    control.append(element("span", row.name), track,
      element("span", integer.format(row.gold_negative) + " / " + integer.format(row.negative),
        "score-value"));
    chart.append(control);
  }
  section.append(chart);
  container.append(section);
}

async function loadErrors(more = false) {
  const generation = ++rankingState.request;
  const offset = more ? rankingState.nextOffset : 0;
  const query = new URLSearchParams({offset: String(offset)});
  if (rankingState.aspect) query.set("aspect", rankingState.aspect);
  if (rankingState.kind) query.set("kind", rankingState.kind);
  const grid = byId("error-grid");
  const status = byId("error-status");
  const moreButton = byId("error-more");
  moreButton.disabled = true;
  if (!more) {
    grid.replaceChildren();
    moreButton.hidden = true;
  }
  status.textContent = "正在加载错例";
  try {
    const data = await request("/api/errors?" + query);
    if (generation !== rankingState.request) return;
    grid.append(...data.items.map(errorCard));
    status.textContent = data.total ? integer.format(data.total) + " 条错例" : "这个筛选条件下暂无错例";
    rankingState.nextOffset = data.next_offset;
    moreButton.hidden = data.next_offset === null;
  } catch (error) {
    if (generation === rankingState.request) status.textContent = error.message;
  } finally {
    if (generation === rankingState.request) moreButton.disabled = false;
  }
}

function errorCard(item) {
  const card = element("article", undefined, "review-card");
  const tags = element("div", undefined, "tags");
  tags.append(
    sentimentTag(item.gold_sentiment, "人工" + SENTIMENT[item.gold_sentiment].label),
    sentimentTag(item.sentiment, "预测" + SENTIMENT[item.sentiment].label),
  );
  const head = element("p");
  head.append(element("strong",
    item.name + " · " + (item.kind === "fp" ? "误报" : "漏报") + " · 原评分 " + item.star + " / 5"));
  card.append(
    tags, head, element("p", item.preview),
    button("读完整评论", "text-button", () => openReview(item.id, item.aspect)),
  );
  return card;
}
