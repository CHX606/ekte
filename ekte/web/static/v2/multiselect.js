/* ekte web UI v2 — the shared multi-select (window.EkteMulti, issue 324):
 * a button like the selects that opens a group of checkboxes. The relay /
 * model filters (filters.js, issue 205) and a table's Columns choice
 * (datatable.js, issue 320) are built with it. Styles: .ekf-ms* in ekte.css.
 *
 *   <div class="ekf-ms" data-ms="<key>" data-msid="<id>">
 *     <span class="ekf-lbl" id="<id>-l">Label</span>
 *     <button class="in ekf-ms-btn" id="<id>-b" aria-haspopup="true"
 *             aria-expanded aria-controls="<id>-p" aria-labelledby="<id>-l <id>-t">
 *       <span class="ekf-ms-t" id="<id>-t">All</span><span class="ekf-ms-n">2</span></button>
 *     <div class="ekf-ms-pop" id="<id>-p" role="group" aria-labelledby="<id>-l" hidden>
 *       a search box from `searchFrom` options on (<id>-q, data-msq), "Select
 *       all" (or "Select shown" while searching) and "Clear" (data-msa), then
 *       the checkboxes (data-m="<key>", value), or "Nothing matches …"
 *
 * ArrowDown on the button (or Enter / Space) opens the list and moves focus
 * into it; arrows move, Enter ticks, Escape closes and returns to the button;
 * a click or focus outside closes it. The search text never goes through
 * HTML (it is put back through the DOM).
 *
 * EkteMulti.create(o) -> instance; o:
 *   id        the ids' prefix ("ekf-relay"); key: the data-m / data-ms value
 *   label()   the field's label (text); labelHidden: the label is sr-only
 *   options() [{ value, label, note (markup after the label, e.g. a count),
 *             disabled }]
 *   selected() the values ticked
 *   set(values) apply a new selection; returns whether anything changed
 *   text()    the button's text; count(): the badge (default: the number
 *             ticked, shown from 2 on)
 *   find      [zh, en] the search box's label
 *   all, none [zh, en] the two actions (default "Select all" / "Clear");
 *             noneValues(): what "Clear" selects (default nothing)
 *   searchFrom (default 6), say(text) (announces the shown count), bound()
 *             (the element the list must not stick out of)
 * instance: html() (the field, open or not), sync() (button text and count),
 *   refresh() (the list again, after new options), isOpen(), open(focusIn),
 *   close(focusBtn), after() (call after the field was drawn again: the
 *   search text and the list's place come back)
 */
(function () {
  "use strict";

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function tr(p) { return window.T ? window.T(p[0], p[1]) : p[1]; }
  function Tf(zh, en, vals) { return window.EkteFmt.fill(tr([zh, en]), vals); }
  function num(n) { return window.EkteFmt ? window.EkteFmt.num(n) : String(n); }

  var REG = {}; // id -> instance
  var openId = null; // the one list open on the page

  function create(o) {
    var inst = { o: o, q: null }; // q: the search text while open, null while closed
    var id = o.id;
    function el(sfx) { return document.getElementById(id + sfx); }
    function opts() { return o.options() || []; }
    function sel() { return o.selected() || []; }
    function countOf() { return o.count ? o.count() : sel().length; }
    function shown() {
      var q = (inst.q || "").trim().toLowerCase();
      return opts().filter(function (c) {
        return !q || String(c.label).toLowerCase().indexOf(q) >= 0 || String(c.value).toLowerCase().indexOf(q) >= 0;
      });
    }
    function listHTML() {
      var list = shown(), on = sel();
      var items = list.map(function (c, i) {
        return '<li><label class="ekf-opt"><input type="checkbox" id="' + id + "-" + i + '" data-fk="' + esc(o.key + ":v:" + c.value) + '" data-m="' + esc(o.key) +
          '" value="' + esc(c.value) + '"' + (on.indexOf(c.value) >= 0 ? " checked" : "") + (c.disabled ? " disabled" : "") + " /><span>" +
          esc(c.label) + (c.note || "") + "</span></label></li>";
      }).join("");
      return list.length ? '<ul class="ekf-ms-list">' + items + "</ul>" : '<p class="ekf-ms-none"></p>';
    }
    function popHTML() {
      var find = o.find && opts().length >= (o.searchFrom || 6)
        ? '<label class="ekf-ms-q"><span class="sr-only">' + esc(tr(o.find)) + '</span><input class="in" type="search" id="' + id +
          '-q" data-fk="' + esc(o.key) + ':q" data-msq="' + esc(o.key) + '" placeholder="' + esc(tr(o.find)) + '" autocomplete="off" /></label>'
        : "";
      var searching = !!(inst.q && inst.q.trim());
      var acts = '<div class="ekf-ms-acts"><button type="button" class="linkbtn" data-fk="' + esc(o.key) + ':all" data-msa="all">' +
        esc(searching ? tr(["全选显示项", "Select shown"]) : tr(o.all || ["全选", "Select all"])) + "</button>" +
        '<button type="button" class="linkbtn" data-fk="' + esc(o.key) + ':none" data-msa="none">' + esc(tr(o.none || ["清除", "Clear"])) + "</button></div>";
      return '<div class="ekf-ms-head">' + find + acts + '</div><div class="ekf-ms-body">' + listHTML() + "</div>";
    }
    // the parts that show the search text, set as text
    function fill() {
      var p = el("-p");
      if (!p || inst.q == null) return;
      var q = inst.q, qi = p.querySelector("[data-msq]"), all = p.querySelector('[data-msa="all"]'), none = p.querySelector(".ekf-ms-none");
      if (qi && qi.value !== q) qi.value = q;
      if (all) all.textContent = q.trim() ? tr(["全选显示项", "Select shown"]) : tr(o.all || ["全选", "Select all"]);
      if (none) none.textContent = Tf("没有匹配“{q}”的项", "Nothing matches “{q}”", { q: q.trim() });
    }
    function list() {
      var body = el("-p") && el("-p").querySelector(".ekf-ms-body");
      if (body) { body.innerHTML = listHTML(); fill(); }
    }
    // a list that would stick out of its bound (or the viewport) opens to the
    // left of its button's right edge instead
    function place() {
      var p = el("-p");
      if (!p || p.hidden) return;
      p.classList.remove("ekf-ms-end");
      var r = p.getBoundingClientRect(), w = document.documentElement.clientWidth || window.innerWidth;
      var b = o.bound && o.bound();
      var edge = Math.min(w - 8, b ? b.getBoundingClientRect().right : w);
      if (r.right > edge) p.classList.add("ekf-ms-end");
    }
    function items() {
      var p = el("-p");
      return p ? Array.prototype.slice.call(p.querySelectorAll("input:not(:disabled)")) : [];
    }
    inst.html = function () {
      var isOpen = inst.q != null, n = countOf();
      return '<div class="ekf-ms" data-ms="' + esc(o.key) + '" data-msid="' + esc(id) + '"><span class="ekf-lbl' + (o.labelHidden ? " sr-only" : "") +
        '" id="' + id + '-l">' + esc(o.label()) + "</span>" +
        '<button type="button" class="in ekf-ms-btn" id="' + id + '-b" data-fk="' + esc(o.key) + ':btn" aria-haspopup="true" aria-expanded="' + isOpen +
        '" aria-controls="' + id + '-p" aria-labelledby="' + id + "-l " + id + '-t">' +
        '<span class="ekf-ms-t" id="' + id + '-t">' + esc(o.text()) + "</span>" +
        '<span class="ekf-ms-n" aria-hidden="true"' + (n > 1 ? "" : " hidden") + ">" + esc(num(n)) + "</span></button>" +
        '<div class="ekf-ms-pop" id="' + id + '-p" role="group" aria-labelledby="' + id + '-l"' + (isOpen ? "" : " hidden") + ">" +
        (isOpen ? popHTML() : "") + "</div></div>";
    };
    inst.sync = function () {
      var t = el("-t"), b = el("-b"), n = b && b.querySelector(".ekf-ms-n"), c = countOf();
      if (t) t.textContent = o.text();
      if (n) { n.textContent = num(c); n.hidden = c < 2; }
    };
    inst.refresh = function () { if (inst.q != null) list(); inst.sync(); };
    inst.isOpen = function () { return inst.q != null; };
    inst.after = function () {
      if (inst.q == null) return;
      // the list went away with its field: closed
      if (!el("-p")) { inst.q = null; if (openId === id) openId = null; return; }
      fill();
      place();
      // the caret stays at the end of the search text
      var qi = document.activeElement;
      if (qi && qi.hasAttribute("data-msq") && el("-p").contains(qi)) qi.setSelectionRange(qi.value.length, qi.value.length);
    };
    inst.open = function (focusIn) {
      if (openId && openId !== id && REG[openId]) REG[openId].close(false);
      var p = el("-p"), b = el("-b");
      if (!p || !b) return;
      inst.q = "";
      openId = id;
      p.innerHTML = popHTML();
      fill();
      p.hidden = false;
      b.setAttribute("aria-expanded", "true");
      place();
      if (focusIn && items()[0]) items()[0].focus();
    };
    inst.close = function (focusBtn) {
      if (inst.q == null) return;
      inst.q = null;
      if (openId === id) openId = null;
      var p = el("-p"), b = el("-b");
      if (p) { p.hidden = true; p.innerHTML = ""; }
      if (b) { b.setAttribute("aria-expanded", "false"); if (focusBtn) b.focus(); }
    };
    // events, from the listeners below
    inst.toggleBtn = function (fromKeys) { if (inst.q != null) inst.close(false); else inst.open(fromKeys); };
    inst.tick = function (box) {
      // one value on or off; values the search hides stay as they are. The
      // value is the listed one, not the box's DOM text
      var hit = opts().filter(function (c) { return String(c.value) === box.value; })[0];
      if (!hit || hit.disabled) return;
      var vals = sel().filter(function (v) { return v !== hit.value; });
      if (box.checked) vals.push(hit.value);
      if (o.set(vals)) inst.sync();
    };
    inst.act = function (which) {
      var vals;
      if (which === "none") vals = o.noneValues ? o.noneValues() : [];
      else {
        var add = shown().filter(function (c) { return !c.disabled; }).map(function (c) { return c.value; });
        vals = sel().concat(add.filter(function (v) { return sel().indexOf(v) < 0; }));
      }
      // the checkboxes are drawn again with their new ticks; focus stays on the link
      if (o.set(vals)) { list(); inst.sync(); }
    };
    inst.search = function (text) {
      inst.q = text;
      list();
      if (o.say) o.say(Tf("显示 {n} / {total} 项", "{n} of {total} shown", { n: num(shown().length), total: num(opts().length) }));
    };
    inst.items = items;
    inst.place = place;
    REG[id] = inst;
    return inst;
  }

  // ---- one set of listeners for every multi-select ------------------------- //
  function instOf(node) {
    var f = node && node.closest && node.closest("[data-msid]");
    return f ? REG[f.getAttribute("data-msid")] || null : null;
  }
  document.addEventListener("click", function (ev) {
    var inst = instOf(ev.target);
    if (!inst) return;
    var b = ev.target.closest(".ekf-ms-btn");
    // from the keyboard (detail 0) focus moves into the list
    if (b) { inst.toggleBtn(ev.detail === 0); return; }
    var a = ev.target.closest("[data-msa]");
    if (a && inst.isOpen()) inst.act(a.getAttribute("data-msa"));
  });
  document.addEventListener("change", function (ev) {
    var inst = instOf(ev.target);
    if (inst && ev.target.hasAttribute("data-m") && ev.target.type === "checkbox") inst.tick(ev.target);
  });
  document.addEventListener("input", function (ev) {
    var inst = instOf(ev.target);
    if (inst && inst.isOpen() && ev.target.hasAttribute("data-msq")) inst.search(ev.target.value);
  });
  document.addEventListener("keydown", function (ev) {
    var inst = instOf(ev.target);
    if (!inst) return;
    var b = ev.target.closest(".ekf-ms-btn");
    if (b && ev.key === "ArrowDown") {
      ev.preventDefault();
      if (!inst.isOpen()) inst.open(true);
      else if (inst.items()[0]) inst.items()[0].focus();
      return;
    }
    if (!inst.isOpen()) return;
    if (ev.key === "Escape") { ev.preventDefault(); ev.stopPropagation(); inst.close(true); return; }
    if ((ev.key === "ArrowDown" || ev.key === "ArrowUp") && !b) {
      var items = inst.items(), i = items.indexOf(ev.target);
      if (i < 0) i = ev.key === "ArrowDown" ? -1 : items.length;
      var next = items[Math.max(0, Math.min(items.length - 1, i + (ev.key === "ArrowDown" ? 1 : -1)))];
      if (next) { ev.preventDefault(); next.focus(); }
      return;
    }
    // Enter ticks a checkbox like Space; in the search box it does nothing
    if (ev.key === "Enter" && ev.target.type === "checkbox") { ev.preventDefault(); ev.target.click(); }
    else if (ev.key === "Enter" && ev.target.hasAttribute("data-msq")) ev.preventDefault();
  });
  // a click or focus outside the open list closes it
  function outside(ev) {
    var inst = openId && REG[openId];
    if (!inst) return;
    var f = document.querySelector('[data-msid="' + CSS.escape(openId) + '"]');
    if (!f || !f.contains(ev.target)) inst.close(false);
  }
  document.addEventListener("pointerdown", outside, true);
  document.addEventListener("focusin", outside);
  window.addEventListener("resize", function () { if (openId && REG[openId]) REG[openId].place(); });

  window.EkteMulti = { create: create, get: function (id) { return REG[id] || null; } };
})();
