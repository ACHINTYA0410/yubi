"""Local web front end: ``python -m bondpricer serve`` (standard library only).

One HTML page plus two JSON endpoints:

    GET  /             the page
    GET  /api/sample   seeded sample ``bonds``/``market``/``holidays`` CSV texts
    POST /api/price    ``{"bonds": csv, "market": csv, "holidays": csv?, "engine": "batch"|"scalar"}``
                       -> summary, result rows and the exact ``results.csv`` text

The page runs the same parsers and engine as the CLI, so its ``results.csv`` download is
byte-identical to ``bondpricer price --out``. The server binds to 127.0.0.1 by default, has no
authentication, reads no files named by the client, caps request bodies at ``MAX_BODY_BYTES``,
and handles one request at a time (the engine is single-threaded by design). The page writes
every piece of data with ``textContent``, never as HTML, so CSV contents cannot inject markup.
"""

import csv
import io
import json
import sys
import tempfile
import time
from collections.abc import Sequence
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from bondpricer.calendar import WEEKENDS_ONLY
from bondpricer.csvio import format_cell, parse_bonds, parse_holidays
from bondpricer.curve import build_curve
from bondpricer.engine import ENGINES, RESULT_COLUMNS, price_portfolio, summarise
from bondpricer.errors import BondPricerError, ValidationError
from bondpricer.marketdata import parse_snapshot

MAX_BODY_BYTES = 50 * 1024 * 1024      # ~250k bonds of CSV; larger books belong on the CLI
SAMPLE_RANDOM_BONDS = 200              # plus the ~50 named bonds; enough to explore, quick to load
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def csv_text(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """CSV text in exactly the bytes ``csvio.write_csv`` writes (``\\n`` line endings)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def price_texts(bonds: str, market: str, holidays: str = "", engine: str = "batch") -> dict[str, Any]:
    """Price CSV texts the way ``bondpricer price`` prices files.

    Returns a JSON-ready dict: ``valuation_date``, ``calendar``, ``engine``, ``seconds``,
    ``summary``, ``columns``, ``rows`` (formatted cells, as in the CSV) and ``csv``.

    Raises:
        BondPricerError: unusable bonds header, market data or holidays, or an unknown engine
            (the CLI's exit-code-2 cases). Bad bond *rows* are reported per row instead.
    """
    if engine not in ENGINES:
        raise ValidationError(f"engine must be one of {list(ENGINES)}, got {engine!r}")
    rows = parse_bonds(bonds.splitlines(), source="bonds.csv")
    curve = build_curve(parse_snapshot(market.splitlines(), source="market.csv"))
    calendar = parse_holidays(holidays.splitlines(), source="holidays.csv") if holidays.strip() else WEEKENDS_ONLY
    t0 = time.perf_counter()
    results = price_portfolio(rows, curve, calendar, engine=engine)
    seconds = time.perf_counter() - t0
    cells = [[format_cell(v) for v in r.cells()] for r in results]
    return {
        "valuation_date": curve.valuation_date.isoformat(),
        "calendar": calendar.name,
        "engine": engine,
        "seconds": seconds,
        "summary": summarise(results),
        "columns": list(RESULT_COLUMNS),
        "rows": cells,
        "csv": csv_text(RESULT_COLUMNS, cells),
    }


@lru_cache(maxsize=1)
def sample_texts() -> dict[str, str]:
    """Seeded sample data (the same generator as ``bondpricer generate``) as CSV texts."""
    from bondpricer.sampledata import generate

    with tempfile.TemporaryDirectory() as tmp:
        paths = generate(tmp, seed=42, n_random=SAMPLE_RANDOM_BONDS)
        return {name: Path(p).read_text(encoding="utf-8") for name, p in paths.items()}


def _price_request(body: bytes) -> dict[str, Any]:
    """Validate a ``/api/price`` JSON body and price it.

    Raises:
        ValidationError: malformed JSON or fields. BondPricerError: from ``price_texts``.
    """
    try:
        req = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"request body is not valid UTF-8 JSON: {exc}") from None
    if not isinstance(req, dict):
        raise ValidationError("request body must be a JSON object")
    unknown = sorted(set(req) - {"bonds", "market", "holidays", "engine"})
    if unknown:
        raise ValidationError(f"unknown request fields: {unknown}")
    for name in ("bonds", "market"):
        if not isinstance(req.get(name), str) or not req[name].strip():
            raise ValidationError(f"{name} must be non-empty CSV text")
    for name in ("holidays", "engine"):
        if name in req and not isinstance(req[name], str):
            raise ValidationError(f"{name} must be a string")
    return price_texts(req["bonds"], req["market"], req.get("holidays", ""), req.get("engine", "batch"))


class Handler(BaseHTTPRequestHandler):
    """Routes for the page and the JSON API."""

    server_version = "bondpricer"
    quiet = True

    # The parameter name `format` is fixed by the stdlib signature.
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Silence per-request logging unless the server was started verbose."""
        if not self.quiet:
            super().log_message(format, *args)

    def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "connect-src 'self'; img-src data:",
        )
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: HTTPStatus, payload: object) -> None:
        self._send(status, json.dumps(payload, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json(status, {"error": message})

    def do_GET(self) -> None:  # noqa: N802
        """Serve the page or the sample data."""
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/sample":
            self._json(HTTPStatus.OK, sample_texts())
        else:
            self._error(HTTPStatus.NOT_FOUND, f"no such page: {path}")

    def do_POST(self) -> None:  # noqa: N802
        """Price the posted CSV texts."""
        if self.path.split("?", 1)[0] != "/api/price":
            self._error(HTTPStatus.NOT_FOUND, f"no such endpoint: {self.path}")
            return
        length_text = self.headers.get("Content-Length")
        if length_text is None or not length_text.isdigit():
            self._error(HTTPStatus.LENGTH_REQUIRED, "Content-Length header required")
            return
        length = int(length_text)
        if length > MAX_BODY_BYTES:
            self.close_connection = True       # do not read the oversized body
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        f"request is {length:,} bytes; the limit is {MAX_BODY_BYTES:,} (use the CLI for larger books)")
            return
        try:
            result = _price_request(self.rfile.read(length))
        except BondPricerError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        # Report anything unexpected as a 500 instead of dropping the connection.
        except Exception as exc:  # noqa: BLE001
            print(f"internal error: {exc!r}", file=sys.stderr)
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "internal error; see the server log")
            return
        self._json(HTTPStatus.OK, result)


def make_server(host: str = "127.0.0.1", port: int = 8000, *, quiet: bool = True) -> HTTPServer:
    """Create (but do not start) the server; ``port=0`` picks a free port."""
    handler = type("BoundHandler", (Handler,), {"quiet": quiet})
    return HTTPServer((host, port), handler)


def serve(host: str = "127.0.0.1", port: int = 8000, *, quiet: bool = True) -> None:
    """Run the server until Ctrl+C."""
    httpd = make_server(host, port, quiet=quiet)
    shown = "127.0.0.1" if host in ("0.0.0.0", "") else host
    print(f"bondpricer web UI on http://{shown}:{httpd.server_address[1]}/  (Ctrl+C to stop)", flush=True)
    if host not in LOOPBACK_HOSTS:
        print("note: listening beyond this machine; there is no authentication", file=sys.stderr)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>bondpricer</title>
<style>
  :root { --bg:#f6f7f9; --card:#fff; --ink:#1b1f24; --muted:#5b6470; --line:#dde1e6;
          --accent:#1f5fbf; --bad:#b42318; --badbg:#fdecea; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#111418; --card:#1a1e24; --ink:#e6e9ee; --muted:#9aa3ad; --line:#2c323a;
            --accent:#6ea2ff; --bad:#ff8a80; --badbg:#3a1d1b; }
  }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
         background:var(--bg); color:var(--ink); }
  header { padding:20px 28px 8px; }
  h1 { margin:0; font-size:22px; }
  header p { margin:4px 0 0; color:var(--muted); }
  main { padding:12px 28px 40px; display:grid; gap:16px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 18px; }
  .inputs { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px 18px; }
  label { display:block; font-weight:600; margin-bottom:4px; }
  .hint { color:var(--muted); font-size:12px; font-weight:400; }
  .file-state { color:var(--muted); font-size:12px; margin-top:3px; min-height:1.2em; }
  .actions { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-top:14px; }
  button, select, input[type=search] { font:inherit; border-radius:7px; border:1px solid var(--line);
         background:var(--card); color:var(--ink); padding:7px 12px; }
  button { cursor:pointer; }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }
  button:disabled { opacity:.55; cursor:default; }
  #status { color:var(--muted); }
  #status.bad { color:var(--bad); white-space:pre-wrap; font-family:ui-monospace,Consolas,monospace; font-size:12px; }
  .tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; }
  .tile { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }
  .tile .k { color:var(--muted); font-size:12px; }
  .tile .v { font-size:22px; font-weight:650; font-variant-numeric:tabular-nums; }
  .tile.bad .v { color:var(--bad); }
  .toolbar { display:flex; gap:12px; align-items:center; flex-wrap:wrap; margin-bottom:10px; }
  .toolbar .grow { flex:1; }
  .scroll { overflow:auto; max-height:65vh; border:1px solid var(--line); border-radius:8px; }
  table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
  th, td { padding:6px 10px; border-bottom:1px solid var(--line); white-space:nowrap; text-align:right; }
  th { position:sticky; top:0; background:var(--card); cursor:pointer; user-select:none; font-size:12px; }
  th.txt, td.txt { text-align:left; }
  td.err { text-align:left; color:var(--bad); white-space:normal; min-width:280px; }
  tr.failed td { background:var(--badbg); }
  .note { color:var(--muted); font-size:12px; margin-top:8px; }
  [hidden] { display:none !important; }
</style>
</head>
<body>
<header>
  <h1>bondpricer</h1>
  <p>Fixed-rate bond pricing: yield, price, accrued, duration, convexity, DV01, curve price and Z-spread.
     Same engine and output as <code>python -m bondpricer price</code>.</p>
</header>
<main>
  <section class="card">
    <div class="inputs">
      <div>
        <label for="f-bonds">bonds.csv <span class="hint">term sheets and quotes</span></label>
        <input type="file" id="f-bonds" accept=".csv,text/csv">
        <div class="file-state" id="s-bonds"></div>
      </div>
      <div>
        <label for="f-market">market.csv <span class="hint">curve snapshot</span></label>
        <input type="file" id="f-market" accept=".csv,text/csv">
        <div class="file-state" id="s-market"></div>
      </div>
      <div>
        <label for="f-holidays">holidays.csv <span class="hint">optional</span></label>
        <input type="file" id="f-holidays" accept=".csv,text/csv">
        <div class="file-state" id="s-holidays"></div>
      </div>
      <div>
        <label for="engine">Engine</label>
        <select id="engine">
          <option value="batch">batch (numpy, fast)</option>
          <option value="scalar">scalar (reference)</option>
        </select>
      </div>
    </div>
    <div class="actions">
      <button id="sample">Load sample data</button>
      <button id="price" class="primary" disabled>Price</button>
      <span id="status">Choose bonds.csv and market.csv, or load the sample data.</span>
    </div>
  </section>

  <section id="results" hidden>
    <div class="tiles" id="tiles"></div>
  </section>

  <section class="card" id="table-card" hidden>
    <div class="toolbar">
      <input type="search" id="filter" placeholder="Filter by bond id or error text">
      <label class="hint"><input type="checkbox" id="only-errors"> errors only</label>
      <span class="grow"></span>
      <button id="download">Download results.csv</button>
    </div>
    <div class="scroll"><table><thead><tr id="head"></tr></thead><tbody id="body"></tbody></table></div>
    <div class="note" id="note"></div>
  </section>
</main>
<script>
"use strict";
const MAX_ROWS = 500;
const COLS = [
  // [result column, heading, kind, decimals]   kind: txt | pct | num | bp | err
  ["bond_id", "Bond", "txt"], ["settlement_date", "Settle", "txt"], ["yield_method", "Method", "txt"],
  ["quote_source", "Quote", "txt"], ["ytm", "YTM %", "pct", 4], ["clean_price", "Clean", "num", 4],
  ["dirty_price", "Dirty", "num", 4], ["accrued", "Accrued", "num", 4],
  ["macaulay_duration", "Mac dur", "num", 3], ["modified_duration", "Mod dur", "num", 3],
  ["convexity", "Convexity", "num", 2], ["dv01", "DV01", "num", 5],
  ["curve_clean_price", "Curve clean", "num", 4], ["z_spread", "Z-spread bp", "bp", 1],
  ["error", "Error", "err"],
];
const texts = { bonds: "", market: "", holidays: "" };
let result = null, sortKey = null, sortDir = 1;
const $ = (id) => document.getElementById(id);

function setStatus(msg, bad = false) { const s = $("status"); s.textContent = msg; s.className = bad ? "bad" : ""; }
function refreshButton() { $("price").disabled = !(texts.bonds && texts.market); }
function lineCount(t) { return t.split(/\r?\n/).filter((l) => l.trim() && !l.trim().startsWith("#")).length - 1; }

for (const name of ["bonds", "market", "holidays"]) {
  $("f-" + name).addEventListener("change", async (ev) => {
    const file = ev.target.files[0];
    texts[name] = file ? await file.text() : "";
    $("s-" + name).textContent = file ? `${file.name}: ${lineCount(texts[name]).toLocaleString()} data rows` : "";
    refreshButton();
  });
}

$("sample").addEventListener("click", async () => {
  setStatus("Loading sample data...");
  try {
    const r = await fetch("/api/sample");
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    for (const name of ["bonds", "market", "holidays"]) {
      texts[name] = data[name];
      $("f-" + name).value = "";
      $("s-" + name).textContent = `sample: ${lineCount(data[name]).toLocaleString()} data rows`;
    }
    refreshButton();
    setStatus("Sample loaded (seed 42). Press Price.");
  } catch (e) { setStatus("Could not load the sample: " + e.message, true); }
});

$("price").addEventListener("click", async () => {
  $("price").disabled = true;
  setStatus("Pricing...");
  try {
    const r = await fetch("/api/price", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...texts, engine: $("engine").value }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    result = data; sortKey = null;
    renderTiles(); renderTable();
    setStatus(`Valuation date ${data.valuation_date}, calendar ${data.calendar}, ${data.engine} engine.`);
  } catch (e) { setStatus(e.message, true); }
  refreshButton();
});

function tile(k, v, bad = false) {
  const d = document.createElement("div"); d.className = "tile" + (bad ? " bad" : "");
  const a = document.createElement("div"); a.className = "k"; a.textContent = k;
  const b = document.createElement("div"); b.className = "v"; b.textContent = v;
  d.append(a, b); return d;
}

function renderTiles() {
  const s = result.summary, t = $("tiles");
  t.replaceChildren(
    tile("Bonds", s.bonds.toLocaleString()), tile("Priced", s.priced.toLocaleString()),
    tile("Errors", s.errors.toLocaleString(), s.errors > 0),
    tile("Mean YTM", s.mean_ytm === undefined ? "-" : (100 * s.mean_ytm).toFixed(3) + " %"),
    tile("Mean mod. duration", s.mean_modified_duration === undefined ? "-" : s.mean_modified_duration.toFixed(3)),
    tile("Total DV01 / 100 face", s.total_dv01_per_100_face === undefined ? "-" : s.total_dv01_per_100_face.toFixed(4)),
    tile("Engine time", (result.seconds * 1000).toFixed(0) + " ms"),
  );
  $("results").hidden = false;
}

function display(raw, kind, dp) {
  if (raw === "" || kind === "txt" || kind === "err") return raw;
  const x = Number(raw);
  if (kind === "pct") return (100 * x).toFixed(dp);
  if (kind === "bp") return (10000 * x).toFixed(dp);
  return x.toFixed(dp);
}

function sortValue(raw, kind) {
  if (kind === "txt" || kind === "err") return raw;
  return raw === "" ? Infinity : Number(raw);
}

function renderTable() {
  const idx = Object.fromEntries(result.columns.map((c, i) => [c, i]));
  const head = $("head"); head.replaceChildren();
  for (const [col, title, kind] of COLS) {
    const th = document.createElement("th");
    th.textContent = title + (sortKey === col ? (sortDir > 0 ? " ▲" : " ▼") : "");
    th.className = kind === "txt" || kind === "err" ? "txt" : "";
    th.addEventListener("click", () => { sortDir = sortKey === col ? -sortDir : 1; sortKey = col; renderTable(); });
    head.append(th);
  }
  const needle = $("filter").value.trim().toLowerCase(), onlyErr = $("only-errors").checked;
  let rows = result.rows.filter((r) => {
    if (onlyErr && !r[idx.error]) return false;
    return !needle || r[idx.bond_id].toLowerCase().includes(needle) || r[idx.error].toLowerCase().includes(needle);
  });
  if (sortKey) {
    const kind = COLS.find((c) => c[0] === sortKey)[2], i = idx[sortKey];
    rows = rows.map((r, n) => [r, n]).sort((a, b) => {
      const x = sortValue(a[0][i], kind), y = sortValue(b[0][i], kind);
      return (x < y ? -1 : x > y ? 1 : a[1] - b[1]) * (x === y ? 1 : sortDir);
    }).map((p) => p[0]);
  }
  const body = $("body"), frag = document.createDocumentFragment();
  for (const r of rows.slice(0, MAX_ROWS)) {
    const tr = document.createElement("tr");
    if (r[idx.error] && !r[idx.ytm]) tr.className = "failed";
    for (const [col, , kind, dp] of COLS) {
      const td = document.createElement("td"), raw = r[idx[col]];
      td.textContent = display(raw, kind, dp);
      if (kind === "txt") td.className = "txt";
      if (kind === "err") td.className = "err";
      if (kind !== "txt" && kind !== "err" && raw !== "") td.title = raw;   // full precision on hover
      tr.append(td);
    }
    frag.append(tr);
  }
  body.replaceChildren(frag);
  $("note").textContent = (rows.length > MAX_ROWS ? `Showing ${MAX_ROWS} of ${rows.length.toLocaleString()} matching rows. ` : `${rows.length.toLocaleString()} rows. `)
    + "Hover a number for its full precision; the CSV download has every row and column.";
  $("table-card").hidden = false;
}

$("filter").addEventListener("input", () => result && renderTable());
$("only-errors").addEventListener("change", () => result && renderTable());
$("download").addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([result.csv], { type: "text/csv" }));
  const a = document.createElement("a"); a.href = url; a.download = "results.csv"; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
</script>
</body>
</html>
"""
