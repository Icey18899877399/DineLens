function initBatch() {
  const form = byId("batch-form");
  const dirs = byId("batch-dirs");
  const status = byId("batch-status");
  const result = byId("batch-result");
  const submit = byId("batch-button");
  const pick = byId("batch-pick");

  pick.addEventListener("click", async () => {
    pick.disabled = true;
    status.textContent = "请在弹出的系统窗口中选择评论目录。";
    try {
      const data = await request("/api/pick-dir", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: "{}",
      });
      const current = dirs.value.split(/\r?\n/).map(value => value.trim()).filter(Boolean);
      if (data.path && !current.includes(data.path)) dirs.value = [...current, data.path].join("\n");
      status.textContent = data.path ? "已添加：" + data.path : "未选择目录";
    } catch (error) {
      status.textContent = error.message;
    } finally {
      pick.disabled = false;
    }
  });
  byId("batch-clear").addEventListener("click", () => { dirs.value = ""; status.textContent = ""; });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const paths = dirs.value.split(/\r?\n/).map(value => value.trim()).filter(Boolean);
    if (!paths.length) {
      status.textContent = "请先填写至少一个目录路径";
      return;
    }
    result.replaceChildren();
    status.textContent = "正在批量分析，首次运行需要加载模型，可能耗时几分钟。";
    submit.disabled = true;
    try {
      const data = await request("/api/batch", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          dirs: paths,
          run: byId("batch-run").value,
          evidence: byId("batch-evidence").checked,
        }),
      });
      renderBatchResult(result, data);
      status.textContent = "";
    } catch (error) {
      status.textContent = error.message;
    } finally {
      submit.disabled = false;
    }
  });
}

function renderBatchResult(container, data) {
  const head = element("div", undefined, "section-head");
  head.append(
    element("h3", "痛点排行"),
    element("span", "已保存到 " + data.output, "source"),
  );
  container.append(head);
  if (data.skipped_dirs.length) {
    container.append(element("p", "跳过空目录：" + data.skipped_dirs.join("、"), "state"));
  }
  const points = data.pain_points;
  if (!points.length) {
    container.append(element("p", "这批评论没有识别出负面方面。", "state"));
  } else {
    const max = Math.max(...points.map(point => point.negative));
    const list = element("div", undefined, "pain-list");
    for (const point of points) {
      const row = element("div", undefined, "pain-row");
      row.append(element("span", point.rank + " · " + point.name));
      const track = element("span", undefined, "score-track");
      track.setAttribute("aria-hidden", "true");
      const bar = element("i", undefined, "plot-mark pain");
      bar.style.width = 100 * point.negative / max + "%";
      track.append(bar);
      row.append(track, element("span",
        integer.format(point.negative) + " 条负面 · " + percentText(point.share), "pain-count"));
      list.append(row);
    }
    container.append(list);
  }
  container.append(evaluationSection(
    "各来源概况",
    "共 " + integer.format(data.total_reviews) + " 条评论，含负面 " +
      integer.format(data.negative_reviews) + " 条。结果已保存到磁盘，可在输出目录查看逐条预测。",
  ));
  container.append(table(["来源", "评论数", "含负面", "主要痛点"], data.sources.map(source => [
    source.source,
    integer.format(source.reviews),
    integer.format(source.negative_reviews),
    source.pain_points.map(point => point.name).join("、"),
  ])));
}
