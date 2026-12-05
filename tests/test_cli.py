"""End-to-end CLI tests: generate -> price (byte-identical reruns), bench, and exit codes."""

import json
from pathlib import Path

import pytest

from bondpricer.cli import build_parser, main


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("data")
    assert main(["generate", "--out-dir", str(d), "--seed", "42", "--random", "150"]) == 0
    return d


def _price(data_dir: Path, out: Path, *extra: str) -> int:
    return main(["price", "--bonds", str(data_dir / "bonds.csv"), "--market", str(data_dir / "market.csv"),
                 "--holidays", str(data_dir / "holidays.csv"), "--out", str(out), *extra])


def test_price_end_to_end_is_byte_identical(data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    assert _price(data_dir, a, "--strict") == 0
    out = capsys.readouterr().out
    assert "0 errors" in out
    assert "By yield method and quote source" in out
    assert _price(data_dir, b) == 0
    assert a.read_bytes() == b.read_bytes()
    lines = a.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("bond_id,settlement_date,yield_method,quote_source,ytm,")
    assert len(lines) == 1 + 50 + 150
    assert "nan" not in a.read_text(encoding="utf-8").lower()


def test_generate_is_deterministic(data_dir: Path, tmp_path: Path) -> None:
    assert main(["generate", "--out-dir", str(tmp_path), "--seed", "42", "--random", "150"]) == 0
    for name in ("bonds.csv", "market.csv", "holidays.csv"):
        assert (tmp_path / name).read_bytes() == (data_dir / name).read_bytes()


def test_strict_exit_code_on_bad_rows(data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    bonds = tmp_path / "bonds.csv"
    text = (data_dir / "bonds.csv").read_text(encoding="utf-8").splitlines()
    bonds.write_text("\n".join([*text[:5], "BAD,2023-08-14,2023-01-01" + ",x" * 14]) + "\n", encoding="utf-8")
    args = ["price", "--bonds", str(bonds), "--market", str(data_dir / "market.csv"), "--out", str(tmp_path / "r.csv")]
    assert main(args) == 0
    assert main([*args, "--strict"]) == 1
    assert "ERROR BAD" in capsys.readouterr().err


def test_bad_market_file_exit_2(data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    market = tmp_path / "m.csv"
    market.write_text("valuation_date,tenor,rate_type,rate\n2026-12-04,1Y,PAR,7.1\n", encoding="utf-8")
    rc = main(["price", "--bonds", str(data_dir / "bonds.csv"), "--market", str(market), "--out", str(tmp_path / "r.csv")])
    assert rc == 2
    assert "outside plausible range" in capsys.readouterr().err
    assert main(["price", "--bonds", str(tmp_path / "nope.csv"), "--market", str(market), "--out", "x.csv"]) == 2


def test_bench_small_writes_json(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    out = tmp_path / "bench.json"
    assert main(["bench", "--sizes", "50,120", "--pool", "40", "--scalar-cap", "60", "--chunk", "100",
                 "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    env = report["environment"]
    for key in ("cpu_model", "logical_cores", "python", "numpy", "scipy"):
        assert env[key]
    assert [r["n"] for r in report["results"]] == [50, 120]
    r120 = report["results"][1]
    assert r120["scalar"]["sampled"] is True
    assert r120["scalar"]["bonds_timed"] == 60
    assert r120["batch"]["chunk_bonds"] == 100
    assert r120["batch_prepacked"]["chunk_bonds"] == 100
    for eng in ("scalar", "batch", "batch_prepacked"):
        s = r120[eng]
        assert 0 < s["p50_us"] <= s["p95_us"] <= s["p99_us"]
        assert s["bonds_per_sec"] > 0
    assert "bonds/s" in capsys.readouterr().out


def test_parser_rejects_bad_sizes() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["bench", "--sizes", "10,abc"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["bench", "--sizes", "0"])


def test_scalar_engine_flag_gives_same_book(data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    a, b = tmp_path / "batch.csv", tmp_path / "scalar.csv"
    assert _price(data_dir, a) == 0
    assert "with the batch engine" in capsys.readouterr().out
    assert _price(data_dir, b, "--engine", "scalar") == 0
    assert "with the scalar engine" in capsys.readouterr().out
    ra = a.read_text(encoding="utf-8").splitlines()
    rb = b.read_text(encoding="utf-8").splitlines()
    assert len(ra) == len(rb) and ra[0] == rb[0]
    for la, lb in zip(ra[1:], rb[1:]):
        for x, y in zip(la.split(","), lb.split(",")):
            try:
                assert abs(float(x) - float(y)) <= 1e-10
            except ValueError:
                assert x == y
    with pytest.raises(SystemExit):
        build_parser().parse_args(["price", "--bonds", "b", "--market", "m", "--out", "o", "--engine", "gpu"])
