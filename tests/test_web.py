"""Tests for the local web front end (bondpricer.web): pricing core, HTTP API, and the page."""

import http.client
import json
import re
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from bondpricer.calendar import WEEKENDS_ONLY
from bondpricer.cli import build_parser, main
from bondpricer.csvio import parse_bonds, parse_holidays, write_csv
from bondpricer.curve import build_curve
from bondpricer.engine import RESULT_COLUMNS, price_portfolio, summarise
from bondpricer.errors import BondPricerError, DataError, ValidationError
from bondpricer.marketdata import parse_snapshot
from bondpricer import web

HEADER = "bond_id,issue_date,maturity_date,coupon_rate,frequency,day_count,clean_price,ytm"
SMALL_BONDS = "\n".join([
    HEADER,
    "PAR-BOND,2025-12-07,2030-12-07,0.07,2,30/360,100,",
    "SAME-AS-YIELD,2025-12-07,2030-12-07,0.07,2,30/360,,0.07",
    "CURVE-ONLY,2025-12-07,2030-12-07,0.07,2,30/360,,",
    "TYPO,2025-12-07,2030-12-07,7.0,2,30/360,100,",
]) + "\n"


@pytest.fixture(scope="module")
def sample() -> dict[str, str]:
    return web.sample_texts()


@pytest.fixture(scope="module")
def server() -> Iterator[tuple[str, int]]:
    httpd = web.make_server("127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield "127.0.0.1", httpd.server_address[1]
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _request(server: tuple[str, int], method: str, path: str, body: bytes | None = None,
             headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(*server, timeout=30)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def _post_json(server: tuple[str, int], payload: object) -> tuple[int, dict]:
    status, _, body = _request(server, "POST", "/api/price", json.dumps(payload).encode(),
                               {"Content-Type": "application/json"})
    return status, json.loads(body)


# --- pricing core ------------------------------------------------------------------------------

def test_csv_text_is_byte_identical_to_write_csv(tmp_path: Path) -> None:
    rows = [["a", "1.5", ""], ["b,c", 'say "hi"', "0.1"]]
    write_csv(tmp_path / "x.csv", ["h1", "h2", "h3"], rows)
    assert web.csv_text(["h1", "h2", "h3"], rows).encode("utf-8") == (tmp_path / "x.csv").read_bytes()


def test_price_texts_small_book(sample: dict[str, str]) -> None:
    out = web.price_texts(SMALL_BONDS, sample["market"])
    assert out["columns"] == list(RESULT_COLUMNS)
    assert out["calendar"] == WEEKENDS_ONLY.name and out["engine"] == "batch"
    by_id = {r[0]: dict(zip(RESULT_COLUMNS, r)) for r in out["rows"]}
    assert [r[0] for r in out["rows"]] == ["PAR-BOND", "SAME-AS-YIELD", "CURVE-ONLY", "TYPO"]
    assert abs(float(by_id["PAR-BOND"]["ytm"]) - 0.07) < 1e-12          # par bond on a coupon date
    assert abs(float(by_id["SAME-AS-YIELD"]["clean_price"]) - 100.0) < 1e-12
    assert by_id["CURVE-ONLY"]["quote_source"] == "curve"
    assert by_id["TYPO"]["ytm"] == "" and "coupon_rate must be in [0.0, 1.0)" in by_id["TYPO"]["error"]
    assert (out["summary"]["bonds"], out["summary"]["priced"], out["summary"]["errors"]) == (4, 3, 1)
    assert out["seconds"] >= 0.0


def test_price_texts_matches_engine_and_is_deterministic(sample: dict[str, str]) -> None:
    out = web.price_texts(sample["bonds"], sample["market"], sample["holidays"], engine="scalar")
    rows = parse_bonds(sample["bonds"].splitlines())
    results = price_portfolio(rows, build_curve(parse_snapshot(sample["market"].splitlines())),
                              parse_holidays(sample["holidays"].splitlines()), engine="scalar")
    assert out["summary"] == summarise(results)
    again = web.price_texts(sample["bonds"], sample["market"], sample["holidays"], engine="scalar")
    assert again["csv"] == out["csv"] and again["rows"] == out["rows"]


def test_holidays_optional_and_blank_means_weekends_only(sample: dict[str, str]) -> None:
    assert web.price_texts(SMALL_BONDS, sample["market"], "   \n")["calendar"] == WEEKENDS_ONLY.name
    assert web.price_texts(SMALL_BONDS, sample["market"], sample["holidays"])["calendar"] != WEEKENDS_ONLY.name


@pytest.mark.parametrize("bonds, market, engine, exc, match", [
    (SMALL_BONDS, "valuation_date,tenor,rate_type,rate\n2026-12-04,1Y,PAR,abc\n", "batch", DataError, "problem"),
    ("bond_id,coupon_rate\nX,0.07\n", None, "batch", BondPricerError, "issue_date"),
    (SMALL_BONDS, None, "turbo", ValidationError, "engine must be one of"),
])
def test_price_texts_file_level_errors(sample: dict[str, str], bonds: str, market: str | None, engine: str,
                                       exc: type[Exception], match: str) -> None:
    with pytest.raises(exc, match=match):
        web.price_texts(bonds, market if market is not None else sample["market"], engine=engine)


def test_sample_texts_are_seeded_and_cached(sample: dict[str, str]) -> None:
    assert set(sample) == {"bonds", "market", "holidays"}
    assert sample["bonds"].startswith("bond_id,")
    assert sample["market"].startswith("valuation_date,")
    assert len(sample["bonds"].splitlines()) > web.SAMPLE_RANDOM_BONDS
    assert web.sample_texts() is sample


# --- HTTP API ----------------------------------------------------------------------------------

def test_page_is_served_with_safe_headers(server: tuple[str, int]) -> None:
    status, headers, body = _request(server, "GET", "/")
    assert status == 200 and headers["content-type"].startswith("text/html")
    assert headers["x-content-type-options"] == "nosniff"
    assert "default-src 'none'" in headers["content-security-policy"]
    page = body.decode("utf-8")
    assert "<title>bondpricer</title>" in page
    assert ".innerHTML" not in page          # data is only ever written with textContent
    shown = re.findall(r'\["(\w+)", "[^"]+", "(?:txt|pct|num|bp|err)"', page)
    assert len(shown) >= 10 and set(shown) <= set(RESULT_COLUMNS)   # the page shows real result columns


def test_sample_endpoint(server: tuple[str, int], sample: dict[str, str]) -> None:
    status, headers, body = _request(server, "GET", "/api/sample")
    assert status == 200 and headers["content-type"].startswith("application/json")
    assert json.loads(body) == sample


def test_price_endpoint_csv_is_byte_identical_to_cli(server: tuple[str, int], sample: dict[str, str],
                                                     tmp_path: Path) -> None:
    for name, text in sample.items():
        (tmp_path / f"{name}.csv").write_text(text, encoding="utf-8", newline="")
    out = tmp_path / "results.csv"
    code = main(["price", "--bonds", str(tmp_path / "bonds.csv"), "--market", str(tmp_path / "market.csv"),
                 "--holidays", str(tmp_path / "holidays.csv"), "--out", str(out)])
    assert code == 0
    status, data = _post_json(server, {**sample, "engine": "batch"})
    assert status == 200
    assert data["csv"].encode("utf-8") == out.read_bytes()
    assert len(data["rows"]) == len(sample["bonds"].splitlines()) - 1
    assert data["summary"]["errors"] == 0


def test_price_endpoint_reports_bad_rows_per_row(server: tuple[str, int], sample: dict[str, str]) -> None:
    status, data = _post_json(server, {"bonds": SMALL_BONDS, "market": sample["market"]})
    assert status == 200
    assert data["summary"]["errors"] == 1 and data["summary"]["priced"] == 3


@pytest.mark.parametrize("payload, match", [
    ([1, 2], "JSON object"),
    ({"market": "x"}, "bonds must be non-empty CSV text"),
    ({"bonds": "  ", "market": "x"}, "bonds must be non-empty CSV text"),
    ({"bonds": SMALL_BONDS, "market": 5}, "market must be non-empty CSV text"),
    ({"bonds": SMALL_BONDS, "market": "m", "holidays": 3}, "holidays must be a string"),
    ({"bonds": SMALL_BONDS, "market": "m", "engine": None}, "engine must be a string"),
    ({"bonds": SMALL_BONDS, "market": "m", "path": "/etc/passwd"}, "unknown request fields"),
    ({"bonds": SMALL_BONDS, "market": "valuation_date,tenor,rate_type,rate\n"}, "market"),
])
def test_price_endpoint_rejects_bad_requests(server: tuple[str, int], payload: object, match: str) -> None:
    status, data = _post_json(server, payload)
    assert status == 400 and match in data["error"]


def test_price_endpoint_rejects_unknown_engine(server: tuple[str, int], sample: dict[str, str]) -> None:
    status, data = _post_json(server, {"bonds": SMALL_BONDS, "market": sample["market"], "engine": "turbo"})
    assert status == 400 and "engine must be one of" in data["error"]


def test_malformed_json_and_encoding(server: tuple[str, int]) -> None:
    for body in (b"{not json", b"\xff\xfe\x00"):
        status, _, raw = _request(server, "POST", "/api/price", body, {"Content-Type": "application/json"})
        assert status == 400 and "not valid UTF-8 JSON" in json.loads(raw)["error"]


def test_body_size_limit_and_length_required(server: tuple[str, int], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web, "MAX_BODY_BYTES", 10)
    status, _, raw = _request(server, "POST", "/api/price", b'{"bonds": "aaaaaaaaaaaa"}',
                              {"Content-Type": "application/json"})
    assert status == 413 and "limit" in json.loads(raw)["error"]
    conn = http.client.HTTPConnection(*server, timeout=30)
    try:
        conn.putrequest("POST", "/api/price")
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 411
    finally:
        conn.close()


def test_unknown_routes_are_404(server: tuple[str, int]) -> None:
    for method, path in (("GET", "/data/bonds.csv"), ("GET", "/../README.md"), ("POST", "/api/other")):
        status, _, raw = _request(server, method, path, b"{}" if method == "POST" else None,
                                  {"Content-Length": "2"} if method == "POST" else None)
        assert status == 404 and "error" in json.loads(raw)


def test_internal_errors_are_500_and_server_survives(server: tuple[str, int], sample: dict[str, str],
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_: object, **__: object) -> None:
        raise RuntimeError("unexpected")
    monkeypatch.setattr(web, "price_texts", boom)
    status, data = _post_json(server, {"bonds": SMALL_BONDS, "market": sample["market"]})
    assert status == 500 and data["error"] == "internal error; see the server log"
    monkeypatch.undo()
    assert _request(server, "GET", "/")[0] == 200


# --- CLI wiring --------------------------------------------------------------------------------

def test_serve_subcommand_arguments() -> None:
    args = build_parser().parse_args(["serve", "--port", "0", "--host", "0.0.0.0", "--verbose"])
    assert (args.host, args.port, args.verbose) == ("0.0.0.0", 0, True)
    defaults = build_parser().parse_args(["serve"])
    assert (defaults.host, defaults.port, defaults.verbose) == ("127.0.0.1", 8000, False)


def test_serve_stops_cleanly_on_ctrl_c(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def interrupted(self: object) -> None:
        raise KeyboardInterrupt
    monkeypatch.setattr(web.HTTPServer, "serve_forever", interrupted)
    web.serve("0.0.0.0", 0)
    captured = capsys.readouterr()
    assert "http://127.0.0.1:" in captured.out and "stopped" in captured.out
    assert "no authentication" in captured.err
