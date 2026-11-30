/* ekte web UI v2 — the shared Table component (window.EkteTable, issue 320).
 * Styles: .tbl, .tscroll and .sortb in ekte.css; a page adds only its own cells.
 *
 * A table is drawn from a spec; every table gets the base layer, each other
 * layer is switched on by its spec:
 *
 *   base      <div class="dtw" id="dtw-<id>">, a scroll box
 *             (.tscroll role="region" tabindex="0" aria-labelledby=<cap>)
 *             around <table class="tbl"> with a <caption id=<cap>>; numbers
 *             right-aligned (.n); an empty state when no row is left
 *   sort      a column with value(row): its header is a sort button
 *             (button.sortb[data-sort="<id>:<col>"], th[aria-sort]); a click
 *             cycles the column's first direction, the other one and the
 *             table's own order (the rows as given); stable, no value last
 *   columns   spec.base (the keys always shown) + spec.colsKey: the viewer's
 *             other columns, chosen in a "Columns" multi-select above the
 *             table (multiselect.js, EkteMulti): the base columns ticked and
 *             disabled, "Default columns" goes back to the base ones
 *   filter    spec.filters: a row of fields above the table (.tfilters, the
 *             shared .grp / .lab / .in) and "Showing n of N" (role="status");
 *             they narrow the rows the page loaded, with no request. A table
 *             filter never repeats a filter of the page's filter panel.
 *   details   a column with details(row): its cell is a Disclosure (lead
 *             chevron) labelled summary(row) whose body is details(row);
 *             spec.rowId(row) names it. Every Disclosure in a table (nested
 *             ones too) keeps its open state across redraws:
 *             EkteTable.isOpen(id, regionId) tells a page's markup.
 *
 * spec: id, cap (caption id, default "<id>-cap"), caption, captionHidden
 *   (sr-only), cls (extra table classes, default "dense dt"), wrap (the
 *   scroll box's extra class), cols, rows, rowClass(row), pin(row) (rows kept
 *   after the others whatever the sort), empty (text when there is no row),
 *   sortKey (the state key of the sort, "<col>.<asc|desc>"; none: no sort),
 *   base / colsKey (columns), filters, filtersCls, count(n, total) (the
 *   "Showing" text), emptyFiltered (text when the filters leave no row),
 *   rowId(row), state, status(text), onDraw(host), bare (no scroll box of
 *   its own: the page's container is the region, e.g. a disclosure's body).
 * A filter: key (its state key, "<id>.q"), type ("search" | "select"), id
 *   (the field's id), label, cls (the .grp's extra class), placeholder;
 *   search: text(row) (what it searches, case-insensitive); select: options
 *   [{ value, label }] after "All", get(row) (the row's value); or
 *   match(row, value) for both.
 * A column: key, label (text; labelHTML: the header's markup, e.g. with a
 *   unit), num (numbers: .n), cls, cell(row) (its <td>/<th>
 *   markup; default the escaped text(row) or value(row)), value(row) (what it
 *   sorts by: a number, a string, a list compared item by item, or null for
 *   none), first ("asc" or "desc", the direction of the first click; default
 *   "desc": largest first; text and time columns set "asc"), sortable: false (a value without a
 *   sort button).
 *
 * State: the view lives in the URL query string, as every view of the UI
 * (docs/dev/ui.md, EkteFilters). spec.state is { get(key), set(patch) }:
 *   - a page with EkteFilters passes EkteTable.filtersState(F, set) (its keys
 *     are page-only widget keys no endpoint reads: "<id>.sort", …, declared
 *     in its defaults; set: how the page writes a change quietly);
 *   - EkteTable.memState(): held in the page only (a panel with no URL);
 *   - otherwise EkteTable.urlState() reads and writes the same kind of keys
 *     with history.replaceState (a value equal to its default is left out, so
 *     links stay short; arrays are repeated keys).
 * A sort or column change redraws only that table from the spec of its last
 * draw, with no request: the rows are what the page loaded (through the
 * browser's HTTP cache, EkteFilters.fetchWidget); the focus stays on the
 * control and spec.status(text) announces the change.
 *
 * EkteTable.html(spec) -> markup (and registers the spec under its id)
 * EkteTable.redraw(id[, patch]) -> redraws a drawn table (patch: spec fields)
 * EkteTable.spec(id), EkteTable.sorted(spec) (the rows in the shown order),
 * EkteTable.cmp(a, b) (the comparison the sort uses)
 */
(function () {
  "use strict";

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function Tf(zh, en, vals) { return window.EkteFmt.fill(T(zh, en), vals); }
  function ico(n) { return window.ekteIcon ? window.ekteIcon(n, {}) : ""; }
  function locale() { try { return window.EKTE_LANG.locale(); } catch (e) { return undefined; } }

  var TABLES = {};

  // ---- state --------------------------------------------------------------- //
  // EkteFilters: its state() holds every declared key with its effective value
  function filtersState(F, set) {
    return {
      get: function (k) { var s = F.state(); return s[k]; },
      set: set || function (patch) { F.set(patch, { quiet: true, remember: false }); },
    };
  }
  // the page's own URL keys (pages without EkteFilters): defaults are left out
  function urlState(defaults) {
    defaults = defaults || {};
    function params() { return new URLSearchParams(location.search); }
    return {
      get: function (k) {
        var p = params();
        if (!p.has(k)) return defaults[k];
        var all = p.getAll(k);
        return Array.isArray(defaults[k]) ? all.filter(Boolean) : all[0];
      },
      set: function (patch) {
        var p = params();
        Object.keys(patch).forEach(function (k) {
          var v = patch[k], d = defaults[k];
          p.delete(k);
          if (v == null) return;
          var same = Array.isArray(v) ? Array.isArray(d) && v.join("\n") === d.join("\n") : String(v) === String(d == null ? "" : d);
          if (same) return;
          [].concat(v).forEach(function (x) { p.append(k, x); });
        });
        var qs = p.toString();
        try { history.replaceState(history.state, "", location.pathname + (qs ? "?" + qs : "") + location.hash); } catch (e) { /* ignore */ }
      },
    };
  }
  var OPEN = {}; // table id -> { region id: open } of every Disclosure in it
  function isOpen(id, region) { return !!(OPEN[id] && OPEN[id][region]); }
  function memState(init) {
    var st = init || {};
    return { get: function (k) { return st[k]; }, set: function (patch) { Object.keys(patch).forEach(function (k) { st[k] = patch[k]; }); } };
  }
  function get(spec, k) { return k && spec.state ? spec.state.get(k) : undefined; }
  function list(spec, k) { return [].concat(get(spec, k) || []).filter(Boolean); }

  // ---- columns ------------------------------------------------------------- //
  function shownCols(spec) {
    if (!spec.base) return spec.cols;
    var on = list(spec, spec.colsKey);
    return spec.cols.filter(function (c) { return spec.base.indexOf(c.key) >= 0 || on.indexOf(c.key) >= 0; });
  }
  function colOf(spec, k) { return shownCols(spec).filter(function (c) { return c.key === k; })[0] || null; }
  function sortable(c) { return !!c.value && c.sortable !== false; }
  function firstDir(c) { return c.first || "desc"; }

  // ---- filter ------------------------------------------------------------- //
  function filterVal(spec, f) { return String([].concat(get(spec, f.key))[0] || ""); }
  function matches(f, r, v) {
    if (f.match) return f.match(r, v);
    if (f.type === "search") return String(f.text(r)).toLowerCase().indexOf(v.trim().toLowerCase()) >= 0;
    return String(f.get(r)) === v;
  }
  function filteredRows(spec) {
    var on = (spec.filters || []).map(function (f) { return { f: f, v: filterVal(spec, f) }; })
      .filter(function (x) { return x.f.type === "search" ? x.v.trim() : x.v; });
    return on.length ? spec.rows.filter(function (r) { return on.every(function (x) { return matches(x.f, r, x.v); }); }) : spec.rows;
  }
  function countText(spec, n) {
    var total = spec.rows.length;
    return spec.count ? spec.count(n, total) : Tf("显示 {n} / {total} 行", "Showing {n} of {total} rows", { n: n, total: total });
  }
  function filtersHTML(spec) {
    if (!spec.filters || !spec.filters.length) return "";
    return '<div class="tfilters' + (spec.filtersCls ? " " + spec.filtersCls : "") + '">' + spec.filters.map(function (f, i) {
      var id = f.id || spec.id + "-f" + i, v = filterVal(spec, f), ref = esc(spec.id + ":" + i);
      var field = f.type === "search"
        ? '<input class="in" id="' + id + '" type="search" autocomplete="off" spellcheck="false" data-tfilter="' + ref + '" value="' + esc(v) + '"' +
          (f.placeholder ? ' placeholder="' + esc(f.placeholder) + '"' : "") + ">"
        : '<select class="in" id="' + id + '" data-tfilter="' + ref + '"><option value="">' + esc(T("全部", "All")) + "</option>" +
          f.options.map(function (o) {
            return '<option value="' + esc(o.value) + '"' + (String(o.value) === v ? " selected" : "") + ">" + esc(o.label) + "</option>";
          }).join("") + "</select>";
      return '<div class="grp' + (f.cls ? " " + f.cls : "") + '"><label class="lab" for="' + id + '">' + esc(f.label) + "</label>" + field + "</div>";
    }).join("") + "</div>" +
      '<p class="shown" id="' + esc(spec.id) + '-shown" role="status">' + esc(countText(spec, filteredRows(spec).length)) + "</p>";
  }

  // ---- sort ---------------------------------------------------------------- //
  function sortOf(spec) {
    if (!spec.sortKey) return null;
    var v = String([].concat(get(spec, spec.sortKey))[0] || ""), at = v.lastIndexOf(".");
    var dir = v.slice(at + 1), col = at > 0 ? colOf(spec, v.slice(0, at)) : null;
    // a column the table does not show now (another grouping or metric): its own order
    return col && sortable(col) && (dir === "asc" || dir === "desc") ? { key: col.key, dir: dir, col: col } : null;
  }
  function noValue(v) { return v == null || (typeof v === "number" && isNaN(v)); }
  function cmp(x, y) {
    if (Array.isArray(x)) {
      for (var i = 0; i < x.length; i++) { var c = cmp(x[i], y[i]); if (c) return c; }
      return 0;
    }
    if (typeof x === "string") return x.localeCompare(String(y), locale(), { numeric: true, sensitivity: "base" });
    return x < y ? -1 : x > y ? 1 : 0;
  }
  // stable: ties keep the table's own order
  function sortedRows(spec, sort) {
    if (sort === undefined) sort = sortOf(spec);
    var rows = filteredRows(spec);
    if (!sort) return rows;
    var dir = sort.dir === "asc" ? 1 : -1, pin = spec.pin || function () { return false; };
    return rows.map(function (r, i) { return { r: r, i: i, v: sort.col.value(r), p: pin(r) ? 1 : 0 }; }).sort(function (a, b) {
      if (a.p !== b.p) return a.p - b.p;
      var na = noValue(a.v), nb = noValue(b.v);
      if (na || nb) return na === nb ? a.i - b.i : na ? 1 : -1;
      return cmp(a.v, b.v) * dir || a.i - b.i;
    }).map(function (x) { return x.r; });
  }

  // ---- markup -------------------------------------------------------------- //
  function headHTML(spec, sort) {
    return shownCols(spec).map(function (c) {
      var cls = ((c.num ? "n" : "") + (c.cls ? " " + c.cls : "")).trim(), attr = cls ? ' class="' + cls + '"' : "";
      var lab = c.labelHTML || esc(c.label);
      if (!spec.sortKey || !sortable(c)) return '<th scope="col"' + attr + ">" + lab + "</th>";
      var on = sort && sort.key === c.key;
      var name = on ? Tf("{key}，{dir}", "{key}, {dir}", { key: c.label, dir: sort.dir === "asc" ? T("升序排列", "sorted ascending") : T("降序排列", "sorted descending") })
        : Tf("按{key}排序", "Sort by {key}", { key: c.label });
      return '<th scope="col"' + attr + (on ? ' aria-sort="' + (sort.dir === "asc" ? "ascending" : "descending") + '"' : "") + ">" +
        '<button type="button" class="sortb" data-sort="' + esc(spec.id + ":" + c.key) + '" title="' + esc(name) + '"><span>' + lab + "</span>" +
        ico("chevronDown") + "</button></th>";
    }).join("");
  }
  function cellHTML(spec, c, r) {
    if (c.details) {
      var rid = spec.id + "-" + String(spec.rowId(r)).replace(/[^\w-]/g, "_") + "-" + c.key;
      return '<td' + (c.cls ? ' class="' + c.cls + '"' : "") + ">" + EkteDisclosure.html({ id: rid, lead: true, open: isOpen(spec.id, rid),
        label: c.summary(r), body: c.details(r) }) + "</td>";
    }
    if (c.cell) return c.cell(r);
    var v = c.text ? c.text(r) : c.value ? c.value(r) : "";
    return "<td" + (c.num ? ' class="n"' : "") + ">" + esc(v) + "</td>";
  }
  function bodyHTML(spec, sort) {
    var cols = shownCols(spec), rows = sortedRows(spec, sort);
    if (!rows.length) {
      var narrowed = spec.rows.length > 0;
      if (!narrowed && !spec.empty) return "";
      var text = narrowed ? spec.emptyFiltered || T("没有符合筛选条件的行。", "No row matches the filters.")
        : spec.empty;
      var opts = narrowed ? { icon: "search" } : spec.emptyOpts;
      return '<tr><td colspan="' + cols.length + '">' + (window.EkteNotice ? EkteNotice.empty(text, opts) : esc(text)) + "</td></tr>";
    }
    return rows.map(function (r) {
      var cls = spec.rowClass ? spec.rowClass(r) : "";
      return "<tr" + (cls ? ' class="' + cls + '"' : "") + ">" + cols.map(function (c) { return cellHTML(spec, c, r); }).join("") + "</tr>";
    }).join("");
  }
  // the "Columns" multi-select (one per table, kept across redraws): every
  // column, the base ones ticked and disabled
  var COLS = {};
  function colsPick(spec) {
    var extra = spec.base ? spec.cols.filter(function (c) { return spec.base.indexOf(c.key) < 0; }) : [];
    if (!extra.length || !window.EkteMulti) return null;
    var id = spec.id;
    if (!COLS[id]) {
      var cur = function () { return TABLES[id]; };
      COLS[id] = window.EkteMulti.create({
        id: id + "-cols", key: "cols:" + id,
        label: function () { return T("列", "Columns"); },
        options: function () {
          var sp = cur();
          return sp.cols.map(function (c) { return { value: c.key, label: c.label, disabled: sp.base.indexOf(c.key) >= 0 }; });
        },
        selected: function () { return shownCols(cur()).map(function (c) { return c.key; }); },
        set: function (vals) { return setCols(cur(), vals); },
        text: function () { var sp = cur(); return Tf("{n} / {total}", "{n} of {total}", { n: shownCols(sp).length, total: sp.cols.length }); },
        count: function () { return 0; },
        all: ["全部显示", "Show all"], none: ["默认列", "Default columns"],
        noneValues: function () { return cur().base.slice(); },
        find: ["筛选列…", "Filter columns…"], searchFrom: 10,
        say: function (msg) { announce(cur(), msg); },
      });
    }
    return COLS[id];
  }
  function colsHTML(spec) {
    var pick = colsPick(spec);
    return pick ? '<div class="tcols">' + pick.html() + "</div>" : "";
  }
  // a new choice of columns: only the table is drawn again (the list stays
  // open, the focus in it)
  function setCols(spec, vals) {
    var before = shownCols(spec).map(function (c) { return c.key; }).join(" ");
    var on = spec.cols.filter(function (c) { return spec.base.indexOf(c.key) < 0 && vals.indexOf(c.key) >= 0; }).map(function (c) { return c.key; });
    var patch = {}; patch[spec.colsKey] = on.length ? on : null;
    spec.state.set(patch);
    var now = shownCols(spec);
    if (now.map(function (c) { return c.key; }).join(" ") === before) return false;
    var host = hostOf(spec), table = host && host.querySelector("table");
    if (table) {
      var sort = sortOf(spec);
      table.tHead.rows[0].innerHTML = headHTML(spec, sort);
      table.tBodies[0].innerHTML = bodyHTML(spec, sort);
      if (spec.onDraw) spec.onDraw(host);
    }
    announce(spec, Tf("显示 {n} / {total} 列", "{n} of {total} columns shown", { n: now.length, total: spec.cols.length }));
    return true;
  }
  function inner(spec) {
    var sort = sortOf(spec), cap = spec.cap;
    var table = '<table class="tbl ' + (spec.cls == null ? "dense dt" : spec.cls) + '"><caption id="' + cap + '"' + (spec.captionHidden ? ' class="sr-only"' : "") + ">" +
      esc(spec.caption) + "</caption><thead><tr>" + headHTML(spec, sort) + "</tr></thead><tbody>" + bodyHTML(spec, sort) + "</tbody></table>";
    return filtersHTML(spec) + colsHTML(spec) + (spec.bare ? table
      : '<div class="tscroll' + (spec.wrap ? " " + spec.wrap : "") + '" tabindex="0" role="region" aria-labelledby="' + cap + '">' + table + "</div>");
  }
  function html(spec) {
    spec.cap = spec.cap || spec.id + "-cap";
    TABLES[spec.id] = spec;
    return '<div class="dtw" id="dtw-' + esc(spec.id) + '">' + inner(spec) + "</div>";
  }
  function hostOf(spec) { return document.getElementById("dtw-" + spec.id); }
  function redraw(id, patch) {
    var spec = TABLES[id], host = spec && hostOf(spec);
    if (!host) return false;
    if (patch) Object.keys(patch).forEach(function (k) { spec[k] = patch[k]; });
    host.innerHTML = inner(spec);
    if (spec.onDraw) spec.onDraw(host);
    if (COLS[id]) COLS[id].after();
    return true;
  }
  function announce(spec, text) { if (spec.status) spec.status(text); }
  function refocus(host, attr, ref) {
    var again = host.querySelector("[" + attr + '="' + CSS.escape(ref) + '"]');
    if (again) again.focus();
  }

  // ---- events (one listener for every table) ------------------------------- //
  function specOf(btn, attr) {
    var ref = btn.getAttribute(attr), at = ref.indexOf(":");
    var spec = at > 0 ? TABLES[ref.slice(0, at)] : null, host = spec && hostOf(spec);
    return host && host.contains(btn) ? { spec: spec, host: host, ref: ref, key: ref.slice(at + 1) } : null;
  }
  // a sort button: its first direction, then the other, then the table's own order
  function onSort(b) {
    var t = specOf(b, "data-sort");
    var col = t && colOf(t.spec, t.key);
    if (!col || !sortable(col)) return;
    var spec = t.spec, cur = sortOf(spec), first = firstDir(col), next;
    if (!cur || cur.key !== col.key) next = first;
    else if (cur.dir === first) next = first === "asc" ? "desc" : "asc";
    else next = null;
    var patch = {}; patch[spec.sortKey] = next ? col.key + "." + next : null;
    spec.state.set(patch);
    var sort = sortOf(spec), table = t.host.querySelector("table");
    table.tHead.rows[0].innerHTML = headHTML(spec, sort);
    table.tBodies[0].innerHTML = bodyHTML(spec, sort);
    if (spec.onDraw) spec.onDraw(t.host);
    refocus(t.host, "data-sort", t.ref);
    announce(spec, next ? Tf("已按{key}排序，{dir}", "Sorted by {key}, {dir}", { key: col.label, dir: next === "asc" ? T("升序", "ascending") : T("降序", "descending") })
      : T("默认顺序", "Default order"));
  }
  // a filter field: only the body and the count are redrawn (the field keeps
  // the focus and the caret); the count is a status, so it is announced
  function onFilter(el) {
    var t = specOf(el, "data-tfilter"), f = t && t.spec.filters && t.spec.filters[+t.key];
    if (!f) return;
    var spec = t.spec, patch = {}; patch[f.key] = el.value || null;
    spec.state.set(patch);
    var table = t.host.querySelector("table");
    table.tBodies[0].innerHTML = bodyHTML(spec, sortOf(spec));
    var shown = document.getElementById(spec.id + "-shown");
    if (shown) shown.textContent = countText(spec, filteredRows(spec).length);
    if (spec.onDraw) spec.onDraw(t.host);
  }
  ["input", "change"].forEach(function (type) {
    document.addEventListener(type, function (ev) {
      var el = ev.target;
      if (el && el.hasAttribute && el.hasAttribute("data-tfilter") && (type === "input") === (el.tagName === "INPUT")) onFilter(el);
    });
  });
  // every Disclosure in a table: remember it across redraws
  document.addEventListener("ekte:disclosure", function (ev) {
    var host = ev.target.closest && ev.target.closest(".dtw"), region = ev.target.getAttribute("aria-controls");
    if (!host || !region) return;
    var id = host.id.slice(4);
    (OPEN[id] = OPEN[id] || {})[region] = !!(ev.detail && ev.detail.open);
  });
  document.addEventListener("click", function (ev) {
    var b = ev.target.closest && ev.target.closest("button[data-sort]");
    if (b) onSort(b);
  });

  window.EkteTable = {
    html: html, redraw: redraw, spec: function (id) { return TABLES[id] || null; },
    sorted: function (spec) { return sortedRows(spec); }, cmp: cmp, isOpen: isOpen,
    filtersState: filtersState, urlState: urlState, memState: memState,
  };
})();
