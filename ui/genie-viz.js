/*
 * Genie result rendering for the Agent Bricks chat.
 *
 * agent/genie_viz.py appends a fenced ```genie-viz block to the reply. Its JSON holds the Genie SQL,
 * statement results (columns and rows) and visualization attachments for the turn, plus charts the agent
 * built with its plot_chart tool (a query-shaped result with a chart_type). This classic script
 * (loaded before app.js) turns that block into one card per visualization:
 *
 *   - "Static PNG" (default when Genie made a visualization): the PNG Genie rendered, fetched through
 *     /api/demo/genie/visualization.
 *   - "Interactive chart": a Vega-Lite chart built from the result rows, styled to the Databricks dashboard
 *     palette, with a chart-type picker and a table fallback.
 *
 * Results without a Genie visualization get the interactive view only. Exposes window.GenieViz.
 */
(function () {
  "use strict";

  const FENCE = /```genie-viz[ \t]*\r?\n([\s\S]*?)\r?\n```/g;
  const UNFINISHED_FENCE = /```genie-viz[\s\S]*$/;
  const ID_PATTERN = /^[A-Za-z0-9_-]{1,128}$/;
  const CHART_HEIGHT = 300;
  const MAX_CHART_ROWS = 2000;
  const MAX_TABLE_ROWS = 200;
  const MAX_BAR_CATEGORIES = 40;
  const MAX_DONUT_CATEGORIES = 12;
  const HORIZONTAL_BAR_CATEGORIES = 12;
  const INFERENCE_SAMPLE = 200;
  const SQL_STATE_OK = "SUCCEEDED";

  // Databricks dashboard chart palette (categorical), in series order.
  const PALETTE = ["#1B5162", "#FF3621", "#FFAB00", "#00A972", "#4299E1", "#98102A", "#BD2B73", "#6B4FBB"];
  const FONT_STACK =
    'ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif';
  const THEME = {
    background: null,
    font: FONT_STACK,
    view: { stroke: null },
    range: { category: PALETTE },
    axis: {
      labelColor: "#4b5563",
      titleColor: "#374151",
      labelFontSize: 12,
      titleFontSize: 12,
      titleFontWeight: 600,
      titlePadding: 10,
      labelPadding: 6,
      gridColor: "#eceff3",
      domainColor: "#cdd3dc",
      tickColor: "#cdd3dc",
    },
    legend: {
      labelColor: "#4b5563",
      titleColor: "#374151",
      labelFontSize: 12,
      titleFontSize: 12,
      symbolType: "circle",
      symbolSize: 90,
      orient: "top",
      padding: 0,
    },
    line: { strokeWidth: 2.25 },
    point: { filled: true, size: 60 },
    arc: { stroke: "#ffffff", strokeWidth: 2 },
  };

  const CHART_TYPES = [
    ["auto", "Auto"],
    ["bar", "Bar"],
    ["line", "Line"],
    ["area", "Area"],
    ["scatter", "Scatter"],
    ["donut", "Donut"],
    ["table", "Table"],
  ];
  const CHART_NAMES = Object.fromEntries(CHART_TYPES);

  const NUMERIC_TYPE = /^(TINYINT|SMALLINT|INT|INTEGER|BIGINT|LONG|SHORT|BYTE|FLOAT|DOUBLE|DECIMAL|NUMERIC|REAL|NUMBER)/;
  const TEMPORAL_TYPE = /^(DATE|TIMESTAMP)/;

  // ---- Fence extraction ----------------------------------------------------

  function parsePayload(body) {
    try {
      const value = JSON.parse(body);
      return value && Array.isArray(value.results) ? value : null;
    } catch {
      return null;
    }
  }

  // Split a message into its markdown text and the genie-viz payloads it carries.
  // A block that is still streaming (no closing fence yet) is hidden until it completes.
  function extract(content) {
    const payloads = [];
    let text = String(content ?? "").replace(FENCE, (match, body) => {
      const payload = parsePayload(body);
      if (!payload) return match.replace("genie-viz", "text"); // malformed: show it as plain code
      payloads.push(payload);
      return "";
    });
    text = text.replace(UNFINISHED_FENCE, "");
    return { text: text.replace(/\n{3,}/g, "\n\n").trim(), payloads };
  }

  // ---- Data shaping ---------------------------------------------------------

  function columnKind(typeName, sample) {
    if (NUMERIC_TYPE.test(typeName)) return "quantitative";
    if (TEMPORAL_TYPE.test(typeName)) return "temporal";
    if (!typeName && sample.length && sample.every((value) => Number.isFinite(Number(value)))) {
      return "quantitative";
    }
    return "nominal";
  }

  function convertValue(value, kind) {
    if (value === null || value === undefined || value === "") return null;
    if (kind === "quantitative") {
      const number = Number(value);
      return Number.isFinite(number) ? number : null;
    }
    // Text and temporal values keep their string form; Vega-Lite parses ISO dates itself.
    return String(value);
  }

  // A query result as columns plus rows keyed c0..cN, so field names never need escaping.
  function datasetForQuery(query) {
    const response = query?.statement_response;
    const columns = response?.manifest?.schema?.columns;
    if (!Array.isArray(columns) || !columns.length) return null;
    const rawRows = (Array.isArray(response?.result?.data_array) ? response.result.data_array : []).filter(
      Array.isArray,
    );
    const cols = columns.map((column, index) => {
      const typeName = String(column?.type_name || column?.type_text || "").toUpperCase();
      const sample = rawRows
        .slice(0, INFERENCE_SAMPLE)
        .map((row) => row[index])
        .filter((value) => value !== null && value !== undefined && value !== "");
      return {
        key: `c${index}`,
        index,
        label: String(column?.name || `Column ${index + 1}`),
        kind: columnKind(typeName, sample),
      };
    });
    const rows = rawRows.slice(0, MAX_CHART_ROWS).map((raw) => {
      const row = {};
      for (const col of cols) row[col.key] = convertValue(raw[col.index], col.kind);
      return row;
    });
    const manifest = response.manifest || {};
    const total = Number(manifest.total_row_count);
    return {
      attachmentId: typeof query.attachment_id === "string" ? query.attachment_id : null,
      title: query.title || "",
      description: query.description || "",
      sql: query.sql || "",
      cols,
      rows,
      totalRows: Number.isFinite(total) ? total : rawRows.length,
      truncated: Boolean(manifest.truncated) || rawRows.length > MAX_CHART_ROWS,
      state: response.status?.state || null,
    };
  }

  function partition(dataset) {
    return {
      dims: dataset.cols.filter((col) => col.kind !== "quantitative"),
      measures: dataset.cols.filter((col) => col.kind === "quantitative"),
    };
  }

  function distinctCount(rows, key) {
    return new Set(rows.map((row) => row[key])).size;
  }

  // Pick the chart that fits the columns. Explicit choices that do not fit fall back to the table.
  function resolveChart(dataset, requested) {
    if (!dataset.rows.length) return { type: "table", note: "The query returned no rows." };
    const { dims, measures } = partition(dataset);
    const dim = dims[0];
    const categories = dim ? distinctCount(dataset.rows, dim.key) : 0;
    const fits = {
      bar: Boolean(dim && measures.length && categories <= MAX_BAR_CATEGORIES),
      line: Boolean(dim && measures.length && dataset.rows.length > 1),
      area: Boolean(dim && measures.length && dataset.rows.length > 1),
      scatter: measures.length >= 2,
      donut: Boolean(dim && measures.length && categories <= MAX_DONUT_CATEGORIES),
      table: true,
    };
    if (requested !== "auto") {
      if (fits[requested]) return { type: requested };
      return {
        type: "table",
        note: `${CHART_NAMES[requested]} does not fit these columns, so the table is shown.`,
      };
    }
    let type = "table";
    if (!measures.length) type = "table";
    else if (!dim) type = measures.length >= 2 ? "scatter" : "table";
    else if (dim.kind === "temporal") type = "line";
    else type = "bar";
    return { type: fits[type] ? type : "table" };
  }

  // ---- Vega-Lite specs -------------------------------------------------------

  function fieldTooltip(col) {
    if (col.kind === "quantitative") return { field: col.key, type: "quantitative", title: col.label, format: ",.4~g" };
    return { field: col.key, type: col.kind, title: col.label };
  }

  function buildSpec(dataset, type, width) {
    const { dims, measures } = partition(dataset);
    const base = {
      $schema: "https://vega.github.io/schema/vega-lite/v5.json",
      width,
      height: CHART_HEIGHT,
      autosize: { type: "fit", contains: "padding" },
      background: null,
      config: THEME,
    };

    if (type === "scatter") {
      const [x, y] = measures;
      const color = dims[0];
      const tooltip = [fieldTooltip(x), fieldTooltip(y), ...(color ? [fieldTooltip(color)] : [])];
      return {
        ...base,
        data: { values: dataset.rows },
        mark: { type: "point", size: 72, opacity: 0.85 },
        encoding: {
          x: { field: x.key, type: "quantitative", title: x.label, scale: { zero: false }, axis: { format: "~s" } },
          y: { field: y.key, type: "quantitative", title: y.label, scale: { zero: false }, axis: { format: "~s" } },
          ...(color ? { color: { field: color.key, type: "nominal", title: color.label } } : {}),
          tooltip,
        },
      };
    }

    if (type === "donut") {
      const [dim] = dims;
      const [measure] = measures;
      return {
        ...base,
        data: { values: dataset.rows },
        mark: { type: "arc", innerRadius: 70 },
        encoding: {
          theta: { field: measure.key, type: "quantitative", stack: true, title: measure.label },
          color: { field: dim.key, type: "nominal", title: dim.label, sort: null },
          tooltip: [fieldTooltip(dim), fieldTooltip(measure)],
        },
      };
    }

    // bar / line / area: the first category column is the x axis; each measure is a series.
    const dim = dims[0];
    const multi = measures.length > 1;
    const temporal = dim.kind === "temporal";
    const values = [];
    for (const row of dataset.rows) {
      for (const measure of measures) {
        values.push({ x: row[dim.key], series: measure.label, value: row[measure.key] });
      }
    }
    const categories = new Set(values.map((item) => item.x)).size;
    const valueTitle = multi ? "Value" : measures[0].label;
    const xField = { field: "x", type: temporal ? "temporal" : "nominal", title: dim.label, sort: null };
    const valueField = { field: "value", type: "quantitative", title: valueTitle, axis: { format: "~s" } };
    const seriesColor = multi ? { field: "series", type: "nominal", title: null, sort: null } : undefined;
    const tooltip = [
      { field: "x", type: temporal ? "temporal" : "nominal", title: dim.label },
      ...(multi ? [{ field: "series", type: "nominal", title: "Series" }] : []),
      { field: "value", type: "quantitative", title: valueTitle, format: ",.4~g" },
    ];

    if (type === "bar") {
      const horizontal = categories > HORIZONTAL_BAR_CATEGORIES;
      const encoding = horizontal
        ? {
            y: { ...xField, axis: { labelLimit: 180 } },
            x: valueField,
          }
        : {
            x: { ...xField, axis: { labelAngle: categories > 8 ? -35 : 0, labelLimit: 140 } },
            y: valueField,
          };
      if (multi) {
        encoding[horizontal ? "yOffset" : "xOffset"] = { field: "series", type: "nominal", sort: null };
        encoding.color = seriesColor;
      }
      encoding.tooltip = tooltip;
      return {
        ...base,
        data: { values },
        mark: { type: "bar", cornerRadiusEnd: 3, ...(multi ? {} : { color: PALETTE[0] }) },
        encoding,
      };
    }

    const mark =
      type === "area"
        ? { type: "area", line: true, opacity: multi ? 0.3 : 0.45, ...(multi ? {} : { color: PALETTE[0] }) }
        : { type: "line", point: values.length <= 80, ...(multi ? {} : { color: PALETTE[0] }) };
    const encoding = {
      x: xField,
      y: { ...valueField, stack: null },
      tooltip,
      ...(multi ? { color: seriesColor } : {}),
    };
    return { ...base, data: { values }, mark, encoding };
  }

  // ---- Chart mounting --------------------------------------------------------

  function mountChart(container) {
    if (container.dataset.mounted === "true" || !container.isConnected) return;
    if (typeof window.vegaEmbed !== "function") {
      container.replaceChildren(note("Interactive charts are unavailable: the Vega bundle did not load."));
      return;
    }
    const width = Math.max(240, Math.floor(container.clientWidth) || 600);
    const spec = buildSpec(container.__chart.dataset, container.__chart.type, width);
    container.dataset.mounted = "true";
    container.__width = width;
    container.__disposed = false;
    container.__embed = window
      .vegaEmbed(container, spec, { actions: false, renderer: "svg" })
      .then((result) => {
        if (container.__disposed) {
          result.finalize();
          return null;
        }
        container.__view = result;
        return result;
      })
      .catch((error) => {
        container.dataset.mounted = "";
        container.replaceChildren(note(`The chart could not render: ${error?.message || error}`));
      });
    if (typeof ResizeObserver === "function") {
      container.__resize = new ResizeObserver(() => {
        const view = container.__view?.view;
        const width = Math.floor(container.clientWidth);
        if (view && width > 0 && Math.abs(width - container.__width) > 4) {
          container.__width = width;
          view.width(Math.max(240, width)).run();
        }
      });
      container.__resize.observe(container);
    }
  }

  function hydrate(root) {
    root.querySelectorAll("[data-genie-chart]").forEach(mountChart);
  }

  function disposeChart(container) {
    container.__disposed = true;
    container.__resize?.disconnect();
    container.__view?.finalize();
    container.__view = null;
  }

  function dispose(root) {
    root.querySelectorAll("[data-genie-chart]").forEach(disposeChart);
  }

  // ---- DOM helpers -----------------------------------------------------------

  function el(tag, className = "", text = "") {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function icon(id, className = "icon") {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", className);
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", `#${id}`);
    svg.append(use);
    return svg;
  }

  function note(text, className = "genie-note") {
    return el("p", className, text);
  }

  function copyButton(text, label) {
    const button = el("button", "genie-action");
    button.type = "button";
    button.append(icon("i-copy"), el("span", "", label));
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(text);
      } catch {
        /* clipboard may be unavailable */
      }
      const span = button.querySelector("span");
      span.textContent = "Copied";
      window.setTimeout(() => {
        span.textContent = label;
      }, 1200);
    });
    return button;
  }

  // A small action button. Shows `doneLabel` briefly after `run` succeeds, or "Failed" if it throws.
  function actionButton(iconId, label, doneLabel, run) {
    const button = el("button", "genie-action");
    button.type = "button";
    button.append(icon(iconId), el("span", "", label));
    button.addEventListener("click", async () => {
      const span = button.querySelector("span");
      button.disabled = true;
      try {
        await run();
        span.textContent = doneLabel;
      } catch (error) {
        span.textContent = "Failed";
        button.title = error?.message || "The image could not be exported.";
      }
      window.setTimeout(() => {
        span.textContent = label;
        button.disabled = false;
        button.title = "";
      }, 1500);
    });
    return button;
  }

  // The card's current picture as a PNG blob: Genie's static image, or the rendered interactive chart.
  async function pngBlob(body) {
    const image = body.querySelector("img.genie-png");
    if (image) return (await fetch(image.src)).blob();
    const view = body.querySelector("[data-genie-chart]")?.__view?.view;
    if (!view) throw new Error("The chart is still rendering.");
    // Two pixels per unit, so the export stays sharp when pasted or printed.
    const url = await view.toImageURL("png", 2);
    return (await fetch(url)).blob();
  }

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = el("a");
    link.href = url;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function pngFileName(title) {
    const slug = String(title || "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 60);
    return `${slug || "genie-chart"}.png`;
  }

  function formatValue(value, kind) {
    if (value === null || value === undefined) return "—";
    if (kind === "quantitative") return Number(value).toLocaleString(undefined, { maximumFractionDigits: 4 });
    return String(value);
  }

  function tableFor(dataset) {
    const wrap = el("div", "genie-table-wrap");
    const table = el("table", "genie-table");
    const head = table.createTHead().insertRow();
    for (const col of dataset.cols) {
      const th = el("th", col.kind === "quantitative" ? "num" : "", col.label);
      th.scope = "col";
      head.append(th);
    }
    const body = table.createTBody();
    for (const row of dataset.rows.slice(0, MAX_TABLE_ROWS)) {
      const tr = body.insertRow();
      for (const col of dataset.cols) {
        const td = tr.insertCell();
        if (col.kind === "quantitative") td.className = "num";
        td.textContent = formatValue(row[col.key], col.kind);
      }
    }
    wrap.append(table);
    if (dataset.rows.length > MAX_TABLE_ROWS) {
      wrap.append(note(`Showing the first ${MAX_TABLE_ROWS} of ${dataset.rows.length} rows.`, "genie-note"));
    }
    return wrap;
  }

  // ---- Cards -----------------------------------------------------------------

  // The PNG proxy only accepts the ID shapes below, so anything else is never requested.
  function pngSource(result, attachmentId) {
    const ids = [result.space_id, result.conversation_id, result.message_id, attachmentId];
    if (!ids.every((id) => typeof id === "string" && ID_PATTERN.test(id))) return null;
    const params = new URLSearchParams({
      space_id: ids[0],
      conversation_id: ids[1],
      message_id: ids[2],
      attachment_id: ids[3],
    });
    return `/api/demo/genie/visualization?${params}`;
  }

  function metaText(dataset) {
    const parts = [`${dataset.totalRows.toLocaleString()} ${dataset.totalRows === 1 ? "row" : "rows"}`];
    if (dataset.truncated) parts.push("Genie truncated this result");
    if (dataset.rows.length >= MAX_CHART_ROWS) parts.push(`chart uses the first ${MAX_CHART_ROWS.toLocaleString()} rows`);
    if (dataset.state && dataset.state !== SQL_STATE_OK) parts.push(`query ${dataset.state.toLowerCase()}`);
    return parts.join(" · ");
  }

  function card({ title, description, dataset, sql, png, chartType }) {
    const section = el("section", "genie-card");
    const view = { mode: png ? "png" : "interactive", chartType: chartType || "auto" };

    const head = el("header", "genie-card-head");
    const heading = el("div", "genie-card-title");
    heading.append(el("strong", "", title || "Genie result"));
    if (description) heading.append(el("span", "genie-card-sub", description));
    const controls = el("div", "genie-card-controls");
    const typeSelect = el("select", "genie-type");
    typeSelect.setAttribute("aria-label", "Chart type");
    for (const [value, label] of CHART_TYPES) {
      const option = el("option", "", label);
      option.value = value;
      typeSelect.append(option);
    }
    typeSelect.value = view.chartType;
    typeSelect.addEventListener("change", () => {
      view.chartType = typeSelect.value;
      renderBody();
    });
    controls.append(typeSelect);
    head.append(heading, controls);

    const body = el("div", "genie-card-body");
    const foot = el("footer", "genie-card-foot");

    // Toggle between Genie's static PNG and the interactive chart. Shown only when both exist.
    const toggle = el("button", "genie-action genie-toggle");
    toggle.type = "button";
    toggle.addEventListener("click", () => {
      view.mode = view.mode === "png" ? "interactive" : "png";
      renderBody();
    });

    // Download and copy the card as a PNG. Shown for the static image or an interactive chart, not the table.
    const exportsEl = el("span", "genie-exports");
    exportsEl.hidden = true;
    exportsEl.append(
      actionButton("i-download", "Download PNG", "Downloaded", async () => {
        downloadBlob(await pngBlob(body), pngFileName(title));
      }),
      actionButton("i-copy", "Copy PNG", "Copied", () =>
        navigator.clipboard.write([new ClipboardItem({ "image/png": pngBlob(body) })]),
      ),
    );

    function renderBody() {
      dispose(body);
      body.replaceChildren();
      exportsEl.hidden = true;
      const showPng = view.mode === "png" && png;
      toggle.hidden = !(png && dataset);
      toggle.replaceChildren(icon(showPng ? "i-bar" : "i-image"), el("span", "", showPng ? "Interactive chart" : "Static PNG"));
      toggle.setAttribute("aria-label", showPng ? "Show interactive chart" : "Show static PNG");
      typeSelect.hidden = showPng || !dataset;

      if (showPng) {
        exportsEl.hidden = false;
        const image = el("img", "genie-png");
        image.alt = `${title || "Genie"} visualization`;
        image.loading = "lazy";
        image.src = png;
        image.addEventListener("error", () => {
          if (dataset) {
            view.mode = "interactive";
            renderBody();
          } else {
            body.replaceChildren(note("The static image could not be loaded."));
          }
        });
        body.append(image);
        return;
      }

      if (!dataset) {
        body.append(note("Genie returned no rows for this result."));
        return;
      }
      const resolved = resolveChart(dataset, view.chartType);
      exportsEl.hidden = resolved.type === "table";
      if (resolved.note) body.append(note(resolved.note));
      if (resolved.type === "table") {
        body.append(tableFor(dataset));
        return;
      }
      const container = el("div", "genie-chart");
      container.setAttribute("data-genie-chart", "");
      container.__chart = { dataset, type: resolved.type };
      body.append(container);
      // The caller hydrates charts once the card is in the document; Vega needs a measurable width.
      if (section.isConnected) hydrate(body);
    }

    const meta = el("span", "genie-meta", dataset ? metaText(dataset) : "");
    foot.append(meta, exportsEl);
    if (sql) {
      const details = el("details", "genie-sql");
      details.append(el("summary", "", "SQL"));
      const block = el("div", "genie-sql-body");
      block.append(el("pre", "", ""), copyButton(sql, "Copy SQL"));
      block.querySelector("pre").append(el("code", "", sql));
      details.append(block);
      foot.append(details);
    }
    foot.prepend(toggle);

    section.append(head, body, foot);
    renderBody();
    return section;
  }

  function renderResult(result) {
    const datasets = (Array.isArray(result?.queries) ? result.queries : []).map(datasetForQuery).filter(Boolean);
    const vizList = Array.isArray(result?.viz) ? result.viz : [];
    if (vizList.length) {
      return vizList.map((viz) => {
        const dataset =
          datasets.find((item) => item.attachmentId && item.attachmentId === viz.query_attachment_id) ||
          datasets[0] ||
          null;
        return card({
          title: viz.title || dataset?.title,
          description: dataset?.description,
          dataset,
          sql: dataset?.sql,
          png: pngSource(result, viz.attachment_id),
        });
      });
    }
    // Charts the agent made with plot_chart carry the chart type it asked for; Genie results do not.
    return datasets.map((dataset) =>
      card({
        title: dataset.title || "Query result",
        description: dataset.description,
        dataset,
        sql: dataset.sql,
        png: null,
        chartType: result?.chart_type,
      }),
    );
  }

  // One payload (the genie-viz JSON for a reply) as a wrapper of cards, or null if nothing renders.
  function render(payload) {
    const cards = (Array.isArray(payload?.results) ? payload.results : []).flatMap(renderResult);
    if (!cards.length) return null;
    const wrap = el("div", "genie-results");
    wrap.append(...cards);
    return wrap;
  }

  window.GenieViz = { extract, render, hydrate, dispose };
})();
