// Charts of forecasts against what was counted, from the study results in
// web/studies/. Each file holds one list of times ("dates" or "hours"), the
// counted totals and one list per forecast, as the study commands save them.

const SVG = "http://www.w3.org/2000/svg";
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const number = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });

function el(name, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

/** Mean absolute percentage miss of a forecast against the counted totals. */
export function averageMiss(forecast, counted) {
  let total = 0;
  let n = 0;
  for (let i = 0; i < counted.length; i++) {
    if (counted[i] > 0 && Number.isFinite(forecast[i])) {
      total += Math.abs(forecast[i] - counted[i]) / counted[i];
      n++;
    }
  }
  return n ? (100 * total) / n : NaN;
}

/** A round step giving about ``count`` ticks up to ``max``. */
function step(max, count) {
  const raw = max / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw);
}

function label(time, kind) {
  const d = new Date(kind === "hours" ? time + ":00Z" : time + "T00:00Z");
  const day = d.getUTCDate();
  const month = MONTHS[d.getUTCMonth()];
  if (kind === "hours") {
    const weekday = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][d.getUTCDay()];
    return `${weekday} ${day} ${month}, ${String(d.getUTCHours()).padStart(2, "0")}:00`;
  }
  return `${day} ${month} ${d.getUTCFullYear()}`;
}

function draw(figure, data) {
  const kind = figure.dataset.x;
  const times = data[kind];
  const lines = JSON.parse(figure.dataset.lines).filter(([key]) => data[key]);
  const counted = data[lines[0][0]];
  const plot = figure.querySelector(".plot");
  const readout = figure.querySelector(".readout");
  const unit = figure.dataset.unit;

  const legend = figure.querySelector(".legend");
  legend.replaceChildren();
  for (const [key, cls, name] of lines) {
    const item = document.createElement("span");
    item.className = cls;
    item.innerHTML = "<i></i>";
    item.append(name || key);
    if (cls !== "counted") {
      const miss = document.createElement("b");
      miss.textContent = `${averageMiss(data[key], counted).toFixed(1)}% off`;
      item.append(" ", miss);
    }
    legend.append(item);
  }

  const render = () => {
    const width = plot.clientWidth;
    const height = plot.clientHeight;
    const pad = { left: 52, right: 8, top: 8, bottom: 24 };
    const w = Math.max(10, width - pad.left - pad.right);
    const h = Math.max(10, height - pad.top - pad.bottom);
    const max = Math.max(...lines.flatMap(([key]) => data[key].filter(Number.isFinite)));
    const yStep = step(max, 4);
    const top = Math.ceil(max / yStep) * yStep;
    const x = (i) => pad.left + (i / Math.max(1, times.length - 1)) * w;
    const y = (v) => pad.top + h - (v / top) * h;

    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: "none" });
    const grid = el("g", { class: "grid" }, svg);
    const axis = el("g", { class: "axis" }, svg);
    for (let v = 0; v <= top + 1e-9; v += yStep) {
      el("line", { x1: pad.left, x2: pad.left + w, y1: y(v), y2: y(v) }, grid);
      const t = el("text", { x: pad.left - 6, y: y(v) + 4, "text-anchor": "end" }, axis);
      t.textContent = v >= 1000 ? `${number.format(v / 1000)}k` : number.format(v);
    }
    // Time ticks: the first of each month, or midnight each day, thinned to fit.
    const ticks = [];
    times.forEach((time, i) => {
      if (kind === "dates" ? time.endsWith("-01") : time.endsWith("T00")) ticks.push(i);
    });
    const every = Math.ceil(ticks.length / Math.max(2, Math.floor(w / 70)));
    ticks.forEach((i, k) => {
      if (k % every) return;
      const d = new Date(kind === "hours" ? times[i] + ":00Z" : times[i] + "T00:00Z");
      const t = el("text", { x: x(i), y: pad.top + h + 17, "text-anchor": "middle" }, axis);
      t.textContent = kind === "dates" ? MONTHS[d.getUTCMonth()] : `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}`;
    });
    for (const [key, cls] of [...lines].reverse()) {
      const values = data[key];
      let path = "";
      values.forEach((v, i) => {
        if (!Number.isFinite(v)) return;
        path += `${path && Number.isFinite(values[i - 1]) ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      });
      el("path", { d: path, class: `line ${cls}`, "vector-effect": "non-scaling-stroke" }, svg);
    }
    const cursor = el("line", { class: "cursor", y1: pad.top, y2: pad.top + h, visibility: "hidden" }, svg);

    const show = (clientX) => {
      const box = svg.getBoundingClientRect();
      const i = Math.round(((clientX - box.left - pad.left) / w) * (times.length - 1));
      if (i < 0 || i >= times.length) return;
      cursor.setAttribute("x1", x(i));
      cursor.setAttribute("x2", x(i));
      cursor.setAttribute("visibility", "visible");
      const parts = lines.map(([key, , name]) => `${name || key}: ${number.format(data[key][i])}`);
      readout.textContent = `${label(times[i], kind)}. ${parts.join(" · ")} ${unit}.`;
    };
    svg.addEventListener("pointermove", (ev) => show(ev.clientX));
    svg.addEventListener("pointerdown", (ev) => show(ev.clientX));
    plot.replaceChildren(svg);
  };

  render();
  let pending = 0;
  new ResizeObserver(() => {
    cancelAnimationFrame(pending);
    pending = requestAnimationFrame(render);
  }).observe(plot);
}

if (typeof document !== "undefined") {
  for (const figure of document.querySelectorAll(".chart")) {
    fetch(figure.dataset.src)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.statusText))))
      .then((data) => draw(figure, data))
      .catch(() => {
        figure.querySelector(".readout").textContent = "The results could not be loaded.";
      });
  }
}
