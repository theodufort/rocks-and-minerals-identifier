"use strict";

const $ = (sel) => document.querySelector(sel);
const PAGE = 120;
const THUMB = 256;

const state = {
  classes: [],
  filter: { label: null, status: "any", suspect: false, boxes: "any", queue: "any" },
  items: [], // grid tiles loaded so far
  total: 0,
  order: null, // full ordered list of matching indices (for prev/next)
  detail: null, // { idx, pos, data, boxes, selected, img }
};

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text}`);
  }
  return res.json();
}

function toast(msg) {
  const el = $("#toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toast.t);
  toast.t = setTimeout(() => (el.hidden = true), 1800);
}

// ---------------------------------------------------------------- sidebar
async function loadSummary() {
  const s = await api("/api/summary");
  state.classes = s.classes;
  const sc = s.status_counts;
  const done = (sc.approved || 0) + (sc.rejected || 0) + (sc.unsure || 0);
  $("#progress").textContent =
    `${done.toLocaleString()} / ${s.total.toLocaleString()} reviewed · ` +
    `${(sc.approved || 0).toLocaleString()} ✓ · ${(sc.rejected || 0).toLocaleString()} ✗ · ` +
    `${(sc.unsure || 0).toLocaleString()} ?`;
  $("#label-options").innerHTML = s.classes
    .filter((c) => !c.suspicious)
    .map((c) => `<option value="${escapeHtml(c.label)}"></option>`)
    .join("");
  renderClasses();
}

function renderClasses() {
  const q = $("#class-search").value.trim().toLowerCase();
  const list = state.classes.filter((c) => !q || c.label.includes(q));
  $("#class-list-head").textContent = `${list.length.toLocaleString()} classes`;
  const rows = [
    `<li data-label="" class="${state.filter.label === null ? "active" : ""}">` +
      `<span class="name"><b>All classes</b></span></li>`,
  ];
  for (const c of list.slice(0, 1500)) {
    const pct = Math.round((100 * c.reviewed) / c.count);
    rows.push(
      `<li data-label="${escapeHtml(c.label)}" class="${c.suspicious ? "suspicious" : ""} ${
        state.filter.label === c.label ? "active" : ""
      }" title="${c.reviewed}/${c.count} reviewed, ${c.rejected} rejected">` +
        `<span class="name">${escapeHtml(c.label || "(empty)")}</span>` +
        `<span class="muted">${c.count}</span>` +
        `<span class="bar"><i style="width:${pct}%"></i></span></li>`,
    );
  }
  $("#class-list").innerHTML = rows.join("");
}

$("#class-list").addEventListener("click", (e) => {
  const li = e.target.closest("li");
  if (!li) return;
  state.filter.label = li.dataset.label === "" ? null : li.dataset.label;
  renderClasses();
  reloadGrid();
});
$("#class-search").addEventListener("input", renderClasses);
for (const [id, key] of [["#f-status", "status"], ["#f-boxes", "boxes"], ["#f-queue", "queue"]]) {
  $(id).addEventListener("change", (e) => {
    state.filter[key] = e.target.value;
    reloadGrid();
  });
}
$("#f-suspect").addEventListener("change", (e) => {
  state.filter.suspect = e.target.checked;
  reloadGrid();
});

// ------------------------------------------------------------------- grid
function query(offset) {
  const p = new URLSearchParams({
    offset, limit: PAGE, status: state.filter.status, boxes: state.filter.boxes, queue: state.filter.queue,
  });
  if (state.filter.label !== null) p.set("label", state.filter.label);
  if (state.filter.suspect) p.set("suspect", "true");
  return `/api/items?${p}`;
}

async function reloadGrid() {
  state.items = [];
  $("#grid").innerHTML = "";
  await loadMore();
}

async function loadMore() {
  const r = await api(query(state.items.length));
  state.total = r.total;
  if (r.offset === 0) state.order = r.indices;
  state.items.push(...r.items);
  $("#grid").insertAdjacentHTML("beforeend", r.items.map(tileHtml).join(""));
  $("#grid-title").textContent = state.filter.label === null ? "All images" : state.filter.label || "(empty label)";
  $("#grid-count").textContent = `${state.items.length.toLocaleString()} of ${r.total.toLocaleString()} shown`;
  $("#load-more").hidden = state.items.length >= r.total;
}

function tileHtml(it) {
  return (
    `<div class="tile ${it.status}" data-idx="${it.idx}">` +
    `<img loading="lazy" src="/api/image/${it.idx}?size=${THUMB}" alt="" />` +
    `<div class="quick"><button data-q="approved" title="Approve">✓</button>` +
    `<button data-q="rejected" title="Reject">✗</button></div>` +
    `<div class="cap"><span class="lab">${escapeHtml(it.label)}</span><span class="muted">#${it.idx}</span></div></div>`
  );
}

function setTileStatus(idx, status, label) {
  const el = document.querySelector(`.tile[data-idx="${idx}"]`);
  const it = state.items.find((x) => x.idx === idx);
  if (it) {
    it.status = status;
    if (label !== undefined) it.label = label;
  }
  if (el) {
    el.className = `tile ${status}`;
    if (label !== undefined) el.querySelector(".lab").textContent = label;
  }
}

$("#grid").addEventListener("click", async (e) => {
  const tile = e.target.closest(".tile");
  if (!tile) return;
  const idx = Number(tile.dataset.idx);
  const quick = e.target.closest("button[data-q]");
  if (quick || e.shiftKey) {
    const status = quick ? quick.dataset.q : "rejected";
    const cur = state.items.find((x) => x.idx === idx);
    const next = cur && cur.status === status ? "unreviewed" : status;
    await api("/api/bulk-status", { method: "POST", body: JSON.stringify({ indices: [idx], status: next }) });
    setTileStatus(idx, next);
    loadSummary();
    return;
  }
  openDetail(idx);
});

$("#load-more").addEventListener("click", loadMore);
$("#approve-page").addEventListener("click", async () => {
  const ids = state.items.filter((x) => x.status === "unreviewed").map((x) => x.idx);
  if (!ids.length) return toast("Nothing unreviewed on this page");
  if (!confirm(`Approve ${ids.length} unreviewed images shown on this page?`)) return;
  await api("/api/bulk-status", { method: "POST", body: JSON.stringify({ indices: ids, status: "approved" }) });
  ids.forEach((i) => setTileStatus(i, "approved"));
  toast(`Approved ${ids.length}`);
  loadSummary();
});

// ----------------------------------------------------------------- detail
const canvas = $("#canvas");
const ctx = canvas.getContext("2d");
const HANDLE = 10; // px in canvas space

function orderList() {
  return state.order || state.items.map((x) => x.idx);
}

async function openDetail(idx) {
  const data = await api(`/api/items/${idx}`);
  const img = new Image();
  img.src = `/api/image/${idx}`;
  await img.decode();
  const list = orderList();
  state.detail = {
    idx,
    pos: list.indexOf(idx),
    data,
    boxes: data.boxes.map((b) => b.slice()),
    suggested: data.box_source === "suggested",
    selected: -1,
    img,
    drag: null,
    dirty: false,
  };
  $("#detail").hidden = false;
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  $("#label-input").value = data.label;
  $("#original-label").textContent =
    data.original_label !== data.label ? `dataset label: ${data.original_label}` : "";
  $("#note").value = data.note || "";
  $("#detail-pos").textContent =
    `#${idx}` + (state.detail.pos >= 0 ? ` · ${state.detail.pos + 1} / ${list.length}` : "");
  $("#current-status").textContent = `status: ${data.status}`;
  document.querySelectorAll(".status-buttons button").forEach((b) => {
    b.classList.toggle("current", b.dataset.status === data.status);
  });
  $("#box-source").textContent =
    data.box_source === "suggested" ? "(suggested, not yet reviewed)" : data.box_source === "review" ? "(reviewed)" : "";
  draw();
  renderBoxList();
}

function closeDetail() {
  $("#detail").hidden = true;
  state.detail = null;
}

function lineWidth() {
  return Math.max(2, Math.round(Math.max(canvas.width, canvas.height) / 400));
}

function draw() {
  const d = state.detail;
  if (!d) return;
  ctx.drawImage(d.img, 0, 0);
  const W = canvas.width;
  const H = canvas.height;
  const lw = lineWidth();
  d.boxes.forEach((b, i) => {
    const [x0, y0, x1, y1] = [b[0] * W, b[1] * H, b[2] * W, b[3] * H];
    const sel = i === d.selected;
    ctx.lineWidth = sel ? lw * 1.6 : lw;
    ctx.strokeStyle = sel ? "#ffcc00" : "#00e0ff";
    ctx.setLineDash(d.suggested && !d.dirty ? [lw * 4, lw * 3] : []);
    ctx.fillStyle = sel ? "rgba(255,204,0,0.12)" : "rgba(0,224,255,0.08)";
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    if (sel) {
      ctx.setLineDash([]);
      ctx.fillStyle = "#ffcc00";
      const hs = handleSize();
      for (const [hx, hy] of [[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) {
        ctx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs);
      }
    }
  });
  ctx.setLineDash([]);
  if (d.drag && d.drag.kind === "new") {
    const { x0, y0, x1, y1 } = d.drag;
    ctx.lineWidth = lw;
    ctx.strokeStyle = "#ff3df2";
    ctx.strokeRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
  }
}

function handleSize() {
  const scale = canvas.width / canvas.getBoundingClientRect().width;
  return HANDLE * scale;
}

function renderBoxList() {
  const d = state.detail;
  $("#box-list").innerHTML = d.boxes.length
    ? d.boxes
        .map(
          (b, i) =>
            `<li data-i="${i}" class="${i === d.selected ? "sel" : ""}"><span>box ${i + 1}</span>` +
            `<span>${b.map((v) => v.toFixed(3)).join(", ")}</span></li>`,
        )
        .join("")
    : `<li class="muted">No boxes. Drag on the image to draw one.</li>`;
}

$("#box-list").addEventListener("click", (e) => {
  const li = e.target.closest("li[data-i]");
  if (!li || !state.detail) return;
  state.detail.selected = Number(li.dataset.i);
  draw();
  renderBoxList();
});

function canvasPoint(e) {
  const r = canvas.getBoundingClientRect();
  return {
    x: ((e.clientX - r.left) / r.width) * canvas.width,
    y: ((e.clientY - r.top) / r.height) * canvas.height,
  };
}

function hitTest(p) {
  const d = state.detail;
  const W = canvas.width;
  const H = canvas.height;
  const hs = handleSize();
  // Corner handles of the selected box first.
  if (d.selected >= 0) {
    const b = d.boxes[d.selected];
    const corners = [[0, 1], [2, 1], [0, 3], [2, 3]];
    for (const [cx, cy] of corners) {
      if (Math.abs(p.x - b[cx] * W) <= hs && Math.abs(p.y - b[cy] * H) <= hs) {
        return { kind: "resize", i: d.selected, cx, cy };
      }
    }
  }
  // Smallest box containing the point (so nested boxes stay selectable).
  let best = -1;
  let bestArea = Infinity;
  d.boxes.forEach((b, i) => {
    if (p.x >= b[0] * W && p.x <= b[2] * W && p.y >= b[1] * H && p.y <= b[3] * H) {
      const area = (b[2] - b[0]) * (b[3] - b[1]);
      if (area < bestArea) [best, bestArea] = [i, area];
    }
  });
  return best >= 0 ? { kind: "move", i: best } : null;
}

const clamp01 = (v) => Math.min(1, Math.max(0, v));

canvas.addEventListener("mousedown", (e) => {
  const d = state.detail;
  if (!d) return;
  const p = canvasPoint(e);
  const hit = hitTest(p);
  if (hit && hit.kind === "resize") {
    d.drag = { ...hit };
  } else if (hit && hit.kind === "move" && hit.i === d.selected) {
    // Only an already-selected box moves; elsewhere a drag always draws a new box.
    d.drag = { kind: "move", i: hit.i, start: p, orig: d.boxes[hit.i].slice() };
  } else {
    d.drag = { kind: "new", x0: p.x, y0: p.y, x1: p.x, y1: p.y, clickHit: hit ? hit.i : -1 };
  }
  draw();
  renderBoxList();
});

window.addEventListener("mousemove", (e) => {
  const d = state.detail;
  if (!d || !d.drag) return;
  const p = canvasPoint(e);
  const W = canvas.width;
  const H = canvas.height;
  if (d.drag.kind === "new") {
    d.drag.x1 = Math.min(W, Math.max(0, p.x));
    d.drag.y1 = Math.min(H, Math.max(0, p.y));
  } else if (d.drag.kind === "move") {
    const o = d.drag.orig;
    let dx = (p.x - d.drag.start.x) / W;
    let dy = (p.y - d.drag.start.y) / H;
    dx = Math.min(1 - o[2], Math.max(-o[0], dx));
    dy = Math.min(1 - o[3], Math.max(-o[1], dy));
    d.boxes[d.drag.i] = [o[0] + dx, o[1] + dy, o[2] + dx, o[3] + dy];
    d.dirty = true;
  } else if (d.drag.kind === "resize") {
    const b = d.boxes[d.drag.i];
    b[d.drag.cx] = clamp01(p.x / W);
    b[d.drag.cy] = clamp01(p.y / H);
    d.dirty = true;
  }
  draw();
});

window.addEventListener("mouseup", () => {
  const d = state.detail;
  if (!d || !d.drag) return;
  const W = canvas.width;
  const H = canvas.height;
  if (d.drag.kind === "new") {
    const { x0, y0, x1, y1, clickHit } = d.drag;
    const minSize = handleSize() * 0.6; // ~6 screen px
    if (Math.abs(x1 - x0) < minSize && Math.abs(y1 - y0) < minSize) {
      d.selected = clickHit; // a plain click selects the box under the cursor (or none)
    } else if (Math.abs(x1 - x0) > minSize && Math.abs(y1 - y0) > minSize) {
      d.boxes.push([
        clamp01(Math.min(x0, x1) / W),
        clamp01(Math.min(y0, y1) / H),
        clamp01(Math.max(x0, x1) / W),
        clamp01(Math.max(y0, y1) / H),
      ]);
      d.selected = d.boxes.length - 1;
      d.dirty = true;
    }
  } else if (d.drag.kind === "resize") {
    const b = d.boxes[d.drag.i];
    d.boxes[d.drag.i] = [Math.min(b[0], b[2]), Math.min(b[1], b[3]), Math.max(b[0], b[2]), Math.max(b[1], b[3])];
  }
  d.drag = null;
  draw();
  renderBoxList();
});

function deleteSelected() {
  const d = state.detail;
  if (!d || d.selected < 0) return;
  d.boxes.splice(d.selected, 1);
  d.selected = -1;
  d.dirty = true;
  draw();
  renderBoxList();
}

$("#clear-boxes").addEventListener("click", () => {
  const d = state.detail;
  if (!d) return;
  d.boxes = [];
  d.selected = -1;
  d.dirty = true;
  draw();
  renderBoxList();
});

async function saveDetail(status) {
  const d = state.detail;
  if (!d) return;
  const body = {
    status: status || d.data.status,
    label: $("#label-input").value.trim().toLowerCase() || null,
    boxes: d.boxes.filter((b) => b[2] - b[0] > 0.001 && b[3] - b[1] > 0.001),
    note: $("#note").value,
  };
  const saved = await api(`/api/items/${d.idx}`, { method: "PUT", body: JSON.stringify(body) });
  setTileStatus(d.idx, saved.status, saved.label || d.data.original_label);
  return saved;
}

async function setStatusAndNext(status) {
  await saveDetail(status);
  toast(`#${state.detail.idx} ${status}`);
  loadSummary();
  await step(1);
}

async function step(delta) {
  const d = state.detail;
  if (!d) return;
  const list = orderList();
  const pos = d.pos + delta;
  if (pos < 0 || pos >= list.length) {
    toast(delta > 0 ? "End of list" : "Start of list");
    return;
  }
  // Grow the grid if we walked past what's loaded, so it stays in sync.
  if (pos >= state.items.length && state.items.length < state.total) await loadMore();
  await openDetail(list[pos]);
}

document.querySelectorAll(".status-buttons button").forEach((b) =>
  b.addEventListener("click", () => setStatusAndNext(b.dataset.status)),
);
$("#save").addEventListener("click", async () => {
  await saveDetail();
  state.detail.dirty = false;
  toast("Saved");
  loadSummary();
});
$("#back").addEventListener("click", closeDetail);
$("#prev").addEventListener("click", () => step(-1));
$("#next").addEventListener("click", () => step(1));

document.addEventListener("keydown", (e) => {
  if (!state.detail) return;
  const typing = ["INPUT", "TEXTAREA"].includes(document.activeElement.tagName);
  if (typing) {
    if (e.key === "Enter" && document.activeElement.id === "label-input") {
      e.preventDefault();
      document.activeElement.blur();
      setStatusAndNext("approved");
    } else if (e.key === "Escape") {
      document.activeElement.blur();
    }
    return;
  }
  const k = e.key.toLowerCase();
  if (k === "a") setStatusAndNext("approved");
  else if (k === "r") setStatusAndNext("rejected");
  else if (k === "u") setStatusAndNext("unsure");
  else if (k === "s") $("#save").click();
  else if (k === "l") {
    e.preventDefault();
    $("#label-input").select();
  } else if (e.key === "ArrowRight") step(1);
  else if (e.key === "ArrowLeft") step(-1);
  else if (e.key === "Delete" || e.key === "Backspace") deleteSelected();
  else if (e.key === "Escape") closeDetail();
});

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

loadSummary().then(reloadGrid);
