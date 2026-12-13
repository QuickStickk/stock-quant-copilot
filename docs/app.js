"use strict";

// Categorical slots in their fixed, pre-validated order for a dark surface.
const SLOTS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"];
const INK_2 = "#9c9c9c";
const GRID = "#303030";
const PORTFOLIO_STYLE = {
  "V1 (technicals)": { color: SLOTS[0] },
  "V2 (all)": { color: SLOTS[1] },
  "Volatility only": { color: SLOTS[2] },
  "Equal weight, all 35 (no fees)": { color: SLOTS[3] },
  "SPY (no fees)": { color: INK_2, dash: "dash" },
};
const SYMBOLS = ["circle", "square", "diamond", "triangle-up", "cross", "pentagon", "star"];

// Every term explained for someone who reads signals, not balance sheets.
const TERMS = {
  price: "The share price, adjusted for splits and dividends. The 50-day and 200-day lines are moving averages: low-pass filters that hide short-term noise.",
  rsi: "Relative Strength Index, 0 to 100: the share of recent (14-day) movement that was upward. Above 70 is often called 'overbought', below 30 'oversold'. Simple-average version.",
  profitability: "How much the company earns: return on owners' money and profit per dollar of sales. Think of it as conversion efficiency.",
  growth: "How much sales grew compared with a year earlier: the first derivative of revenue.",
  debt_safety: "Higher = less borrowed money relative to what the company owns. Like headroom before a structure is overloaded.",
  cheapness: "How much yearly profit you get for each $100 of share price. Higher = cheaper relative to earnings.",
  momentum: "Price change over the last 60 trading days, ranked. A description of the past, not a prediction.",
  roe_ttm: "Return on equity: yearly profit divided by the owners' stake. Output over invested input. Companies that buy back many shares shrink that stake, which can push this far above 100%.",
  pretax_margin_ttm: "Profit before tax from each $1 of sales. An efficiency ratio: how much survives after costs.",
  revenue_yoy: "Sales over the past 12 months compared with the 12 months before.",
  debt_to_assets: "Debt divided by everything the company owns. 30% means 30 cents borrowed per dollar of assets.",
  earnings_yield: "Annual profit per $100 paid for the shares. Like the yield of a machine relative to its purchase price.",
  cagr: "Compound annual growth rate: the steady yearly rate that would turn the start value into the end value.",
  sharpe: "Sharpe ratio: average return divided by how much it wobbles. A signal-to-noise ratio; higher is steadier. No risk-free rate is subtracted here.",
  drawdown: "Maximum drawdown: the worst peak-to-trough drop. The deepest hole you would have had to sit through.",
  ic: "Rank IC: the correlation between the model's predicted order of stocks and the order that actually happened. +1 perfect, 0 no skill, negative means backwards.",
  shuffle: "Permutation test: scramble the training answers, retrain, and measure again. It shows how large a score pure luck can produce.",
};

const METRICS = [
  ["roe_ttm", "Return on equity", (v) => pct(v)],
  ["pretax_margin_ttm", "Pretax margin", (v) => pct(v)],
  ["revenue_yoy", "Revenue growth, 1 year", (v) => signedPct(v)],
  ["debt_to_assets", "Debt to assets", (v) => pct(v)],
  ["earnings_yield", "Earnings yield", (v) => `$${(v * 100).toFixed(2)} per $100`],
];
const PILLARS = [
  ["profitability", "Profitability"],
  ["growth", "Growth"],
  ["debt_safety", "Debt safety"],
  ["cheapness", "Cheapness"],
  ["momentum", "Momentum"],
];
const PILLAR_REASON = {
  profitability: ["roe_ttm", "pretax_margin_ttm"],
  growth: ["revenue_yoy"],
  debt_safety: ["debt_to_assets"],
  cheapness: ["earnings_yield"],
  momentum: [],
};

const $ = (id) => document.getElementById(id);
const pct = (v) => `${(v * 100).toFixed(1)}%`;
const signedPct = (v) => `${v >= 0 ? "+" : ""}${pct(v)}`;
const median = (values) => {
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
};

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

function tip(term) {
  const button = el("button", { type: "button", class: "tip", "aria-label": TERMS[term] }, "?");
  const box = $("tooltip");
  const show = () => {
    box.textContent = TERMS[term];
    box.hidden = false;
    const rect = button.getBoundingClientRect();
    const left = Math.min(rect.left, document.documentElement.clientWidth - box.offsetWidth - 8);
    box.style.left = `${Math.max(8, left) + window.scrollX}px`;
    box.style.top = `${rect.bottom + window.scrollY + 6}px`;
  };
  const hide = () => { box.hidden = true; };
  for (const name of ["mouseenter", "focus", "click"]) button.addEventListener(name, show);
  for (const name of ["mouseleave", "blur"]) button.addEventListener(name, hide);
  return button;
}

function layout(extra = {}) {
  const axis = { gridcolor: GRID, zerolinecolor: "#474747", linecolor: "#474747" };
  return {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: INK_2, family: "system-ui, sans-serif", size: 12 },
    margin: { l: 52, r: 12, t: 8, b: 40 },
    legend: { orientation: "h", y: 1.02, yanchor: "bottom", x: 0 },
    hovermode: "x unified",
    hoverlabel: { bgcolor: "#262626", font: { color: "#efefef" } },
    ...extra,
    xaxis: { ...axis, ...extra.xaxis },
    yaxis: { ...axis, ...extra.yaxis },
  };
}

const draw = (id, traces, spec) =>
  Plotly.react($(id), traces, layout(spec), { responsive: true, displayModeBar: false });

const line = (x, y, name, color, extra = {}) => ({
  type: "scatter", mode: "lines", x, y, name, line: { color, width: 2, dash: extra.dash },
  hovertemplate: extra.hovertemplate,
});

// ---------- View 1: report card ----------

function movingAverage(values, window) {
  return values.map((_, i) => {
    if (i < window - 1) return null;
    const slice = values.slice(i - window + 1, i + 1);
    return slice.includes(null) ? null : slice.reduce((a, b) => a + b, 0) / window;
  });
}

function renderCard(data, ticker) {
  const stock = data.stocks.find((s) => s.ticker === ticker);
  const from = data.show_from;
  const dates = data.dates.slice(from);
  const price = "%{y:.1f}";
  draw("price-chart", [
    line(dates, stock.price.slice(from), ticker, SLOTS[0], { hovertemplate: price }),
    line(dates, movingAverage(stock.price, 50).slice(from), "50-day average", SLOTS[1], { hovertemplate: price }),
    line(dates, movingAverage(stock.price, 200).slice(from), "200-day average", SLOTS[2], { hovertemplate: price }),
  ]);
  const band = (y) => ({ type: "line", xref: "paper", x0: 0, x1: 1, y0: y, y1: y, line: { color: INK_2, width: 1, dash: "dot" } });
  draw("rsi-chart", [line(dates, stock.rsi, "RSI", SLOTS[0])],
    { yaxis: { range: [0, 100], tickvals: [0, 30, 50, 70, 100] }, shapes: [band(30), band(70)], showlegend: false });

  const pillars = $("pillars");
  const metrics = $("metrics");
  const rank = $("model-rank");
  pillars.replaceChildren();
  metrics.replaceChildren();
  rank.replaceChildren();
  if (!stock.pillars) {
    pillars.append(el("p", { class: "reason" }, "This is the index fund used as the yardstick, so it has no company accounts to score."));
    return;
  }
  for (const [key, label] of PILLARS) {
    const score = stock.pillars[key];
    const row = el("div", { class: "bar-row" },
      el("div", { class: "bar-label" },
        el("span", {}, label, " ", tip(key)),
        el("strong", {}, score === null ? "no score" : `${score} / 100`)));
    const fill = el("div", { class: "bar-fill" });
    fill.style.width = `${score ?? 0}%`;
    row.append(el("div", { class: "bar-track" }, fill));
    if (score === null) {
      const why = PILLAR_REASON[key].map((m) => stock.metrics[m].reason).find(Boolean);
      row.append(el("p", { class: "reason" }, why ?? "Not available."));
    }
    pillars.append(row);
  }
  for (const [key, label, format] of METRICS) {
    const metric = stock.metrics[key];
    const box = el("div", { class: "metric" },
      el("div", { class: "metric-head" },
        el("span", {}, label, " ", tip(key)),
        el("strong", {}, metric.value === null ? "blank" : format(metric.value))));
    if (metric.value === null) box.append(el("p", { class: "reason" }, metric.reason));
    metrics.append(box);
  }
  rank.append(
    `Model ordering on this date: V1 places it ${stock.rank.v1} of 35, V2 places it ${stock.rank.v2} of 35. `,
    el("strong", {}, "Neither model beats random guessing, so treat these as noise."),
    stock.filed ? ` Latest filing used: ${stock.filed}.` : "");
}

// ---------- View 2: map and leaderboard ----------

function renderMap(companies, sectors) {
  const scored = companies.filter((s) => s.metrics.earnings_yield.pct !== null && s.metrics.roe_ttm.pct !== null);
  const largest = Math.max(...scored.map((s) => s.market_cap_bn));
  // Put a label underneath when its bubble sits right next to an earlier one.
  const x = (s) => s.metrics.earnings_yield.pct;
  const y = (s) => s.metrics.roe_ttm.pct;
  const below = new Set(scored.filter((s, i) =>
    scored.slice(0, i).some((t) => Math.abs(x(s) - x(t)) < 7 && Math.abs(y(s) - y(t)) < 6)));
  const traces = sectors.map((sector, i) => {
    const group = scored.filter((s) => s.sector === sector);
    return {
      type: "scatter", mode: "markers+text", name: sector,
      x: group.map((s) => s.metrics.earnings_yield.pct),
      y: group.map((s) => s.metrics.roe_ttm.pct),
      text: group.map((s) => s.ticker),
      textposition: group.map((s) => (below.has(s) ? "bottom center" : "top center")),
      textfont: { color: "#efefef", size: 11 },
      customdata: group.map((s) => [
        s.name,
        (s.metrics.earnings_yield.value * 100).toFixed(2),
        pct(s.metrics.roe_ttm.value),
        s.market_cap_bn,
      ]),
      hovertemplate: "<b>%{customdata[0]}</b><br>$%{customdata[1]} profit per $100<br>Return on equity %{customdata[2]}<br>Company value $%{customdata[3]}bn<extra></extra>",
      marker: {
        color: SLOTS[i], symbol: SYMBOLS[i], opacity: 0.85, line: { color: "#191919", width: 2 },
        size: group.map((s) => 10 + 26 * Math.sqrt(s.market_cap_bn / largest)),
      },
    };
  });
  const corner = (x, y, text, anchor) => ({ x, y, text, showarrow: false, xanchor: anchor, font: { color: INK_2 } });
  const half = (spec) => ({ type: "line", line: { color: GRID, width: 1, dash: "dot" }, ...spec });
  draw("map-chart", traces, {
    hovermode: "closest",
    xaxis: { title: { text: "Cheaper →" }, range: [-6, 106] },
    yaxis: { title: { text: "More profitable →" }, range: [-6, 112] },
    shapes: [
      half({ x0: 50, x1: 50, y0: -6, y1: 112 }),
      half({ x0: -6, x1: 106, y0: 50, y1: 50 }),
    ],
    annotations: [
      corner(104, 110, "profitable and cheap", "right"),
      corner(-4, 110, "profitable but expensive", "left"),
      corner(104, -4, "cheap but less profitable", "right"),
      corner(-4, -4, "expensive and less profitable", "left"),
    ],
  });

  const missing = companies.filter((s) => !scored.includes(s));
  $("not-plotted").replaceChildren(
    el("strong", {}, "Not on the map:"),
    ...missing.map((s) => {
      const m = s.metrics.earnings_yield.reason ?? s.metrics.roe_ttm.reason;
      return el("div", {}, `${s.ticker}: ${m}`);
    }));
}

function renderBoard(companies, state) {
  const columns = [
    ["ticker", "Company", (s) => s.ticker],
    ["sector", "Sector", (s) => s.sector],
    ...PILLARS.map(([key, label]) => [key, label, (s) => s.pillars[key]]),
  ];
  const read = columns.find(([key]) => key === state.sort)[2];
  const rows = companies
    .filter((s) => state.sector === "All" || s.sector === state.sector)
    .sort((a, b) => {
      const x = read(a);
      const y = read(b);
      // Blank scores always sink to the bottom.
      if (x === null || y === null) return (x === null) - (y === null);
      return (x < y ? -1 : x > y ? 1 : 0) * state.direction;
    });

  const head = el("tr", {}, ...columns.map(([key, label]) => {
    const arrow = state.sort === key ? (state.direction > 0 ? " ▲" : " ▼") : "";
    const button = el("button", { type: "button" }, label + arrow);
    button.addEventListener("click", () => {
      state.direction = state.sort === key ? -state.direction : (key === "ticker" || key === "sector" ? 1 : -1);
      state.sort = key;
      renderBoard(companies, state);
    });
    return el("th", {}, button);
  }));
  const body = rows.map((s) => el("tr", {}, ...columns.map(([key, , get], i) => {
    const value = get(s);
    if (i < 2) return el("td", { title: s.name }, value);
    const cell = el("td", {}, value === null ? "–" : String(value));
    if (value !== null) cell.style.background = `rgba(51,140,237,${(value / 100) * 0.45})`;
    return cell;
  })));
  $("board").replaceChildren(head, ...body);
}

// ---------- View 3: time machine ----------

function renderPortfolios(data, offset) {
  const { weeks, portfolios } = data.portfolio;
  const trace = (p, values, template) => line(weeks, values, p.label, PORTFOLIO_STYLE[p.key].color,
    { dash: PORTFOLIO_STYLE[p.key].dash, hovertemplate: template });
  draw("equity-chart",
    portfolios.map((p) => trace(p, p.equity[offset], "$%{y:,.0f}")),
    { yaxis: { tickprefix: "$", tickformat: ",.0f" } });
  draw("drawdown-chart",
    portfolios.map((p) => trace(p, p.drawdown[offset].map((v) => (v === null ? null : v / 10)), "%{y:.1f}%")),
    { yaxis: { ticksuffix: "%", rangemode: "tozero" }, showlegend: false });

  $("offset-out").textContent = `${offset} trading days (starts ${portfolios[0].stats[offset].start})`;

  const header = el("tr", {},
    el("th", {}, "Strategy"),
    el("th", {}, "$10k became"),
    el("th", {}, "CAGR ", tip("cagr")),
    el("th", {}, "Sharpe ", tip("sharpe")),
    el("th", {}, "Max drawdown ", tip("drawdown")),
    el("th", {}, "CAGR over all 20 starts: median (range)"));
  const rows = portfolios.map((p) => {
    const s = p.stats[offset];
    const all = p.stats.map((x) => x.cagr);
    const swatch = el("span", { class: "swatch" });
    swatch.style.background = PORTFOLIO_STYLE[p.key].color;
    return el("tr", {},
      el("td", {}, swatch, p.label),
      el("td", {}, `$${s.final.toLocaleString("en-US")}`),
      el("td", {}, pct(s.cagr)),
      el("td", {}, s.sharpe.toFixed(2)),
      el("td", {}, pct(s.max_drawdown)),
      el("td", {}, `${pct(median(all))} (${pct(Math.min(...all))} to ${pct(Math.max(...all))})`));
  });
  $("stats").replaceChildren(header, ...rows);
}

function renderSkill(ic) {
  const shown = [
    ["V1 (technicals)", "V1: price signals", SLOTS[0]],
    ["V2 (all)", "V2: + fundamentals and regime", SLOTS[1]],
    ["Volatility only", "Volatility only, no model", SLOTS[2]],
  ];
  const years = ic.years.map((y, i) => (i === ic.years.length - 1 ? `${y} (part)` : String(y)));
  draw("ic-chart", shown.map(([key, name, color]) => ({
    type: "bar", name, x: years, y: ic.models[key], marker: { color }, hovertemplate: "%{y:+.3f}",
  })), { bargap: 0.3, bargroupgap: 0.08, xaxis: { type: "category" }, yaxis: { title: { text: "Rank IC" }, automargin: true } });

  const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
  const signed = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(3)}`;
  $("ic-table").replaceChildren(
    el("tr", {}, el("th", {}, "Model"), ...years.map((y) => el("th", {}, y)), el("th", {}, "Mean")),
    ...Object.entries(ic.models).map(([name, values]) =>
      el("tr", {}, el("td", {}, name), ...values.map((v) => el("td", {}, signed(v))), el("td", {}, signed(mean(values))))));

  const luck = [...ic.shuffled].sort((a, b) => a - b);
  draw("shuffle-chart", [
    {
      type: "bar", name: "Scrambled answers (luck)", x: luck.map((_, i) => `#${i + 1}`), y: luck,
      marker: { color: "#6b6b6b" }, hovertemplate: "%{y:+.3f}<extra>scrambled</extra>",
    },
    ...shown.map(([key, name, color]) => ({
      type: "bar", name, x: [name.startsWith("V1") ? "V1" : name.startsWith("V2") ? "V2" : "Vol."], y: [mean(ic.models[key])],
      marker: { color }, hovertemplate: `%{y:+.3f}<extra>${name}</extra>`,
    })),
  ], {
    hovermode: "closest",
    xaxis: { type: "category" },
    yaxis: { title: { text: "Mean rank IC" }, automargin: true },
    shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: ic.p95, y1: ic.p95, line: { color: "#efefef", width: 1, dash: "dash" } }],
    annotations: [{ xref: "paper", x: 0, y: ic.p95, yanchor: "bottom", xanchor: "left", showarrow: false, text: `luck line ${signed(ic.p95)}` }],
  });

  $("checks").replaceChildren(...Object.entries(ic.checks).map(([text, ok]) =>
    el("li", { class: ok ? "pass" : "fail" }, `V2 ${text.replace("mean IC", "ranking score")}`)));
}

// ---------- wiring ----------

function start(data) {
  const companies = data.stocks.filter((s) => s.pillars);
  const sectors = [...new Set(companies.map((s) => s.sector))];
  const board = { sector: "All", sort: "ticker", direction: 1 };
  $("as-of").textContent = data.as_of;
  $("price-tip").append(tip("price"));
  $("rsi-tip").append(tip("rsi"));
  $("dd-tip").append(tip("drawdown"));
  $("ic-tip").append(tip("ic"));
  $("shuffle-tip").append(tip("shuffle"));

  $("ticker").append(...data.stocks.map((s) => el("option", { value: s.ticker }, `${s.ticker}: ${s.name}`)));
  $("ticker").addEventListener("change", (e) => renderCard(data, e.target.value));
  $("sector").append(...["All", ...sectors].map((s) => el("option", { value: s }, s)));
  $("sector").addEventListener("change", (e) => { board.sector = e.target.value; renderBoard(companies, board); });
  $("offset").addEventListener("input", (e) => renderPortfolios(data, Number(e.target.value)));

  // Plotly sizes itself from the visible box, so each view draws when shown.
  const views = {
    card: () => renderCard(data, $("ticker").value),
    map: () => { renderMap(companies, sectors); renderBoard(companies, board); },
    time: () => { renderPortfolios(data, Number($("offset").value)); renderSkill(data.ic); },
  };
  const show = (name) => {
    for (const button of document.querySelectorAll("[role=tab]")) {
      button.setAttribute("aria-selected", String(button.dataset.view === name));
    }
    for (const key of Object.keys(views)) $(`view-${key}`).hidden = key !== name;
    $("tooltip").hidden = true;
    views[name]();
    history.replaceState(null, "", `#${name}`);
  };
  for (const button of document.querySelectorAll("[role=tab]")) {
    button.addEventListener("click", () => show(button.dataset.view));
  }
  const wanted = location.hash.slice(1);
  show(wanted in views ? wanted : "card");
}

fetch("data.json")
  .then((response) => {
    if (!response.ok) throw new Error(`data.json returned ${response.status}`);
    return response.json();
  })
  .then(start)
  .catch((error) => {
    const box = $("load-error");
    box.hidden = false;
    box.textContent = `Could not load the dashboard: ${error.message}`;
  });
