from tools.recorder import run


def test_cli_default_ws_products_include_spot_and_nano_perps(tmp_path, monkeypatch):
    seen = {}

    async def fake_main(out, products):
        seen["products"] = products

    monkeypatch.setattr(run, "main", fake_main)
    assert run.cli(["--out", str(tmp_path)]) == 0
    assert seen["products"] == ["BTC-USD", "ETH-USD", "BIP-20DEC30-CDE", "ETP-20DEC30-CDE"]


def test_cli_products_flag_still_overrides_the_default(tmp_path, monkeypatch):
    seen = {}

    async def fake_main(out, products):
        seen["products"] = products

    monkeypatch.setattr(run, "main", fake_main)
    assert run.cli(["--out", str(tmp_path), "--products", "BTC-USD"]) == 0
    assert seen["products"] == ["BTC-USD"]
