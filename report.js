"use strict";

const byId = id => document.getElementById(id);
const names = ["Original training", "Augmented training"];
const fmt = n => n.toLocaleString("en-US");
const pct = (part, total) => total ? (100 * part / total).toFixed(2) + "%" : "undefined";
const sign = n => n > 0 ? "+" + n : String(n);
const states = ["correct", "wrong", "defer"];

// The released file is a numeric table with four unquoted categorical columns.
function parseCSV(text) {
  const [header, ...lines] = text.trim().split(/\r?\n/);
  const keys = header.split(",");
  if (lines.length !== 360) throw Error("Incomplete table");
  return lines.map(line => {
    const fields = line.split(",");
    if (fields.length !== keys.length) throw Error("Invalid row");
    return Object.fromEntries(keys.map((key, i) => {
      if (i < 3 || key === "cutoff") return [key, fields[i]];
      const number = Number(fields[i]);
      if (!Number.isFinite(number)) throw Error("Invalid number");
      return [key, number];
    }));
  });
}

function chart(series, dx) {
  const x = d => 58 + (d + 4) * 52;
  const y = v => 222 - 195 * v;
  let plot = "";
  for (const p of [0, 25, 50, 75, 100]) {
    const h = y(p / 100);
    plot += `<path d="M58 ${h} H474" stroke="#bdcbc4"/>
      <text x="48" y="${h + 5}" text-anchor="end">${p}%</text>`;
  }
  plot += `<path d="M${x(dx)} 18 V230" stroke="#526965" stroke-dasharray="3 4"/>`;
  for (const {dx: d} of series[0]) {
    plot += `<text x="${x(d)}" y="251" text-anchor="middle"
      font-weight="${d === dx ? 700 : 400}">${sign(d)}</text>`;
  }
  series.forEach((rows, i) => {
    const colour = i ? "#006555" : "#ab401b";
    const points = rows.map(r => x(r.dx) + "," + y(r.coverage)).join(" ");
    plot += `<polyline points="${points}" fill="none" stroke="${colour}" stroke-width="3"
      stroke-dasharray="${i ? 'none' : '7 4'}"/>`;
    for (const r of rows) {
      const radius = (r.dx === dx ? 7 : 3) + (i ? 0 : 2);
      plot += `<circle cx="${x(r.dx)}" cy="${y(r.coverage)}" r="${radius}"
        fill="${colour}" stroke="#fcfbf6" stroke-width="1.5"/>`;
    }
  });
  byId("plot").innerHTML = plot;
}

function matrix(row, i) {
  const headings = ["Correct", "Wrong", "Deferred"];
  const cols = headings.map(h => `<th scope="col">${h}</th>`).join("");
  const body = states.map((from, k) => {
    const cells = states.map(to => {
      const count = row[from + "_to_" + to];
      const changed = (from === "defer") !== (to === "defer");
      return `<td class="${changed && count ? 'change' : ''}">${fmt(count)}</td>`;
    }).join("");
    return `<tr><th scope="row">${headings[k]}</th>${cells}</tr>`;
  }).join("");
  return `<table><caption>${names[i]}</caption><thead><tr><th scope="col">From ↓</th>${cols}</tr></thead>
    <tbody>${body}</tbody></table>`;
}

function draw(rows) {
  const dx = Number(byId("dx").value);
  const subset = byId("subset").value;
  const split = byId("split").value;
  const target = parseInt(byId("target").value, 10);
  const series = ["clean", "augmented"].map(model => rows.filter(r =>
    r.subset === subset && r.split === split && r.target_pct === target && r.model === model
  ).sort((a, b) => a.dx - b.dx));
  const pair = series.map(group => group.find(r => r.dx === dx));
  byId("amount").textContent = sign(dx) + " px";
  byId("heading").textContent = dx === 0 ? "Unshifted digits" : "Shift of " + sign(dx) + " px";
  chart(series, dx);
  byId("stats").innerHTML = pair.map((r, i) =>
    `<p>${names[i]}<strong>${pct(r.accepted, r.n)} coverage</strong>
      ${fmt(r.accepted)} of ${fmt(r.n)} answered<br>
      ${fmt(r.errors)} wrong among answers (${pct(r.errors, r.accepted)})</p>`
  ).join("");
  const r = pair[1];
  const gained = r.defer_to_correct + r.defer_to_wrong;
  const lost = r.correct_to_defer + r.wrong_to_defer;
  byId("delta").textContent = "With augmentation, " + fmt(lost) + " earlier answers became deferrals and " +
    fmt(gained) + " deferrals became answers. The net change was " + sign(gained - lost) + ".";
  byId("matrices").innerHTML = pair.map(matrix).join("");
  const data = series[0].map((a, j) => {
    const b = series[1][j];
    return `<tr><th scope="row">${sign(a.dx)}</th>` + [a, b].map(s =>
      `<td>${pct(s.accepted, s.n)}</td><td>${pct(s.errors, s.accepted)}</td>`).join("") + "</tr>";
  }).join("");
  byId("tabular").innerHTML = `<table><caption>Coverage and error among answers</caption>
    <thead><tr><th>Shift</th><th colspan="2">Original</th><th colspan="2">Augmented</th></tr>
    <tr><th>px</th><th>Coverage</th><th>Error</th><th>Coverage</th><th>Error</th></tr></thead>
    <tbody>${data}</tbody></table>`;
}

async function start() {
  const response = await fetch("results.csv");
  if (!response.ok) throw Error("Missing table");
  const rows = parseCSV(await response.text());
  for (const id of ["dx", "subset", "split", "target"]) {
    byId(id).addEventListener("input", () => draw(rows));
  }
  draw(rows);
  byId("loading").hidden = true;
  byId("experiment").hidden = false;
}

start().catch(() => {
  byId("loading").textContent = "Could not load the data. Use the CSV or the static results on GitHub.";
});
