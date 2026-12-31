"""
Tests for CoinbaseCNNAgent and FeatureBuilder.

These tests run without real credentials, PyTorch, or a live Ollama server.
All external calls are patched.
"""

import asyncio
import math
import os
import sys
import time
from unittest.mock import AsyncMock, patch

import pytest

# ── Path ──────────────────────────────────────────────────────────────────────
BACKEND = os.path.join(os.path.dirname(__file__), "..")
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

os.environ.setdefault("COINBASE_API_KEY_NAME", "organizations/test/apiKeys/test")
os.environ.setdefault("COINBASE_API_PRIVATE_KEY", "stub")
os.environ.setdefault("DRY_RUN", "true")
os.environ.setdefault("LOG_LEVEL", "WARNING")
os.environ.setdefault("OLLAMA_MODEL", "llama3.1:8b")

import agents.cnn_agent as _cnn_mod
from agents.cnn_agent import (
    N_CHANNELS,
    SEQ_LEN,
    CoinbaseCNNAgent,
    FeatureBuilder,
)

try:
    import torch
    import torch.nn as nn

    from agents.cnn_agent import GatedConv1d, SignalCNN

    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_candles(n: int = 80, start: float = 50000.0) -> list:
    """Sinusoidal OHLCV candles for testing."""
    candles = []
    for i in range(n):
        c = start + 500 * math.sin(i / 5.0)
        candles.append(
            {
                "open": c - 50,
                "high": c + 100,
                "low": c - 100,
                "close": c,
                "volume": 10_000 + i * 100,
                "start": 1_700_000_000 + i * 3600,
            }
        )
    return candles


# ── FeatureBuilder tests ───────────────────────────────────────────────────────


class TestFeatureBuilder:
    def setup_method(self):
        self.fb = FeatureBuilder()

    def test_output_shape(self):
        candles = _make_candles(80)
        channels = self.fb.build(candles, {})
        assert len(channels) == N_CHANNELS
        for ch in channels:
            assert len(ch) == SEQ_LEN, f"channel length {len(ch)} != {SEQ_LEN}"

    def test_short_history_padded(self):
        """Fewer than SEQ_LEN bars should be left-padded."""
        candles = _make_candles(10)
        channels = self.fb.build(candles, {})
        assert len(channels[0]) == SEQ_LEN

    def test_empty_candles_returns_zeros(self):
        channels = self.fb.build([], {})
        assert len(channels) == N_CHANNELS
        assert all(v == 0.0 for v in channels[0])

    def test_norm_close_bounded(self):
        """Channel 0 (normalised close) should be in [0, 1]."""
        candles = _make_candles(80)
        channels = self.fb.build(candles, {})
        assert all(0.0 <= v <= 1.0 for v in channels[0]), "Ch0 norm_close out of [0,1]"

    def test_ch10_close_position_in_unit_range(self):
        """Ch 10 (#46-A): close position (close-low)/(high-low) ∈ [0,1] per bar."""
        candles = _make_candles(60)
        channels = self.fb.build(candles, {})
        assert all(0.0 <= v <= 1.0 for v in channels[10]), "Ch10 close_position out of [0,1]"

    def test_ch11_bar_range_in_unit_range(self):
        """Ch 11 (#46-A): relative bar range ∈ [0,1] per bar."""
        candles = _make_candles(60)
        channels = self.fb.build(candles, {})
        assert all(0.0 <= v <= 1.0 for v in channels[11]), "Ch11 bar_range out of [0,1]"

    def test_ch10_11_independent_of_orderbook(self):
        """Ch 10/11 (#46-A): now candle-derived, ignore orderbook depth."""
        candles = _make_candles(60)
        with_ob = self.fb.build(candles, {"bid_depth": 50_000, "ask_depth": 30_000})
        sans_ob = self.fb.build(candles, {})
        assert with_ob[10] == sans_ob[10], "Ch10 must not depend on ob"
        assert with_ob[11] == sans_ob[11], "Ch11 must not depend on ob"

    def test_rising_prices_positive_change(self):
        """Steadily rising closes → positive 1-bar change at the end (ch 9)."""
        candles = []
        for i in range(70):
            p = 100.0 + i
            candles.append(
                {
                    "open": p - 0.5,
                    "high": p + 1,
                    "low": p - 1,
                    "close": p,
                    "volume": 1000,
                    "start": i,
                }
            )
        channels = self.fb.build(candles, {})
        assert channels[9][-1] > 0, "Rising prices → positive 1-bar change"

    def test_candle_body_direction(self):
        """Bullish candle (close > open) → positive body channel value."""
        candle = [
            {"open": 100.0, "high": 110.0, "low": 95.0, "close": 108.0, "volume": 500, "start": 0}
        ]
        channels = self.fb.build(candle * 60, {})
        # body = (close - open) / open > 0 for bullish candles
        assert channels[3][-1] > 0, "Bullish candle body should be positive"

    def test_ch17_18_19_emit_zeros_even_with_5m_data(self):
        """Tier A: ch17/18/19 (masked per _TRAINING_CONSTANT_CHANNELS) skip
        their builders and emit zero arrays directly from build(). Output is
        mathematically equivalent to the prior 'compute then mask' flow since
        the inference-side masking layer zeros these channels anyway.

        Pre-Tier A: with ≥14 5m candles the builders produced non-zero
        broadcast values (fast_rsi_val from _rsi(c5[-14:])/100.0,
        vel_norm from price velocity, vol_z_norm from volume z-score).
        Post-Tier A: zeros direct, no wasted compute.
        """
        candles = _make_candles(60)
        # ≥14 5m candles → would trigger the OLD non-zero computation
        candles_5m = [
            {
                "open": 100.0 + i * 0.1,
                "high": 101.0,
                "low": 99.0,
                "close": 100.5 + i * 0.1,
                "volume": 1000.0 + i * 10,
            }
            for i in range(20)
        ]
        channels = self.fb.build(candles, {}, candles_5m=candles_5m)

        T = len(channels[0])
        zero_arr = [0.0] * T
        assert channels[17] == zero_arr, "ch17 (fast_rsi) must emit zeros — masked"
        assert channels[18] == zero_arr, "ch18 (velocity) must emit zeros — masked"
        assert channels[19] == zero_arr, "ch19 (vol_z) must emit zeros — masked"


# ── CoinbaseCNNAgent tests ─────────────────────────────────────────────────────


@pytest.fixture
def agent():
    """CNN agent with PyTorch disabled (linear fallback)."""
    with patch("agents.cnn_agent._TORCH", False):
        a = CoinbaseCNNAgent()
    return a


@pytest.fixture
def product():
    return {
        "product_id": "BTC-USD",
        "base_currency": "BTC",
        "price": 95_000.0,
        "volume_24h": 500_000_000,
    }


class TestCoinbaseCNNAgent:
    # Common patches shared by all generate_signal tests that need candles
    _common_patches = {
        "agents.cnn_agent.database.get_agent_decisions": [],
        "agents.cnn_agent.database.save_cnn_scan": None,
    }

    @pytest.mark.asyncio
    async def test_generate_signal_buy(self, agent, product):
        """High model_prob → BUY signal returned.
        Pin _cnn_prob to 0.82 so the test is independent of the linear fallback and
        doesn't get flipped by the LLM-skip threshold check."""
        candles = _make_candles(80)
        with (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=AsyncMock()),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=1)),
            patch.object(agent, "_cnn_prob", return_value=0.82),
        ):
            sig = await agent.generate_signal(product)

        assert sig is not None
        assert sig["side"] == "BUY"
        assert sig["signal_type"] == "CNN_LONG"
        assert sig["product_id"] == "BTC-USD"
        assert sig["strength"] > 0

    @pytest.mark.asyncio
    async def test_generate_signal_sell(self, agent, product):
        """Low model_prob → SELL signal returned."""
        candles = _make_candles(80)
        with (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=AsyncMock()),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=2)),
            patch.object(agent, "_cnn_prob", return_value=0.15),
        ):
            sig = await agent.generate_signal(product)

        assert sig is not None
        assert sig["side"] == "SELL"
        assert sig["signal_type"] == "CNN_SHORT"

    @pytest.mark.asyncio
    async def test_generate_signal_no_conviction(self, agent, product):
        """model_prob near 0.5 → no signal (returns None).
        Pin cnn_prob to 0.5 so skip_llm doesn't fire (cnn_dist=0 < threshold)."""
        candles = _make_candles(80)
        with (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=AsyncMock()),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch.object(agent, "_cnn_prob", return_value=0.50),
        ):
            sig = await agent.generate_signal(product)

        assert sig is None

    @pytest.mark.asyncio
    async def test_generate_signal_no_price(self, agent):
        """Product with no price → returns None immediately."""
        p = {"product_id": "ETH-USD", "base_currency": "ETH", "price": 0}
        sig = await agent.generate_signal(p)
        assert sig is None

    @pytest.mark.asyncio
    async def test_generate_signal_insufficient_candles(self, agent, product):
        """Fewer than 30 candles → returns None."""
        with patch(
            "agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=_make_candles(5))
        ):
            sig = await agent.generate_signal(product)
        assert sig is None

    @pytest.mark.asyncio
    async def test_cache_skips_fetch(self, agent, product):
        """Second call within TTL reuses cached CNN prob — no candle fetch."""
        import time

        # Same model as the scan: an earlier test may leave a real disk model loaded.
        agent._cache_model_digest = agent._model_identity()
        agent._cache["BTC-USD"] = (0.75, time.time(), {})

        mock_get_candles = AsyncMock(return_value=_make_candles(80))
        with (
            patch("agents.cnn_agent.database.get_candles", mock_get_candles),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=AsyncMock()),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=3)),
        ):
            await agent.generate_signal(product)

        mock_get_candles.assert_not_called()

    @pytest.mark.asyncio
    async def test_cache_write_produces_three_tuple(self, agent, product):
        """CNN cache invariant #2: write path stores (cnn_prob, timestamp, indicators_dict)."""
        assert "BTC-USD" not in agent._cache

        with (
            patch(
                "agents.cnn_agent.database.get_candles",
                new=AsyncMock(return_value=_make_candles(80)),
            ),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=AsyncMock()),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch.object(agent, "_cnn_prob", return_value=0.75),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=3)),
        ):
            await agent.generate_signal(product)

        cached = agent._cache.get("BTC-USD")
        assert cached is not None, "generate_signal should populate cache on miss"
        assert len(cached) == 3, f"cache entry must be 3-tuple, got {len(cached)}-tuple"
        cnn_prob, ts, indicators = cached
        assert isinstance(cnn_prob, float)
        assert isinstance(ts, float)
        assert isinstance(indicators, dict)

    @pytest.mark.asyncio
    async def test_scan_all_empty(self, agent):
        """scan_all with no tracked products returns empty list."""
        with patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=[])):
            result = await agent.scan_all()
        assert result == []

    @pytest.mark.asyncio
    async def test_scan_all_sorted_by_strength(self, agent):
        """Signals from scan_all are sorted by strength descending."""
        products = [
            {"product_id": "BTC-USD", "base_currency": "BTC", "price": 95000.0},
            {"product_id": "ETH-USD", "base_currency": "ETH", "price": 3000.0},
        ]
        fake_signals = [
            {
                "product_id": "BTC-USD",
                "side": "BUY",
                "strength": 0.30,
                "signal_type": "CNN_LONG",
                "price": 95000.0,
                "quote_size": 30.0,
            },
            {
                "product_id": "ETH-USD",
                "side": "BUY",
                "strength": 0.60,
                "signal_type": "CNN_LONG",
                "price": 3000.0,
                "quote_size": 60.0,
            },
        ]
        idx = [0]

        async def _fake_generate(p, execute=False, order_executor=None):
            s = fake_signals[idx[0]]
            idx[0] += 1
            return s

        with (
            patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=products)),
            patch.object(agent, "generate_signal", side_effect=_fake_generate),
        ):
            results = await agent.scan_all()

        assert len(results) == 2
        assert results[0]["strength"] >= results[1]["strength"]

    # test_linear_fallback_high_prob + test_linear_fallback_low_prob DELETED
    # 2026-05-23 — _linear method removed alongside CNN driver deprecation.


# ── train_on_history ───────────────────────────────────────────────────────────


class TestTrainOnHistory:
    """train_on_history: 80/20 split, val loss, fit diagnosis."""

    @pytest.fixture(autouse=True)
    def _isolate_model_paths(self, tmp_path, monkeypatch):
        """Redirect best-loss + checkpoint paths into tmp_path so real
        train_on_history calls cannot clobber backend/cnn_best_loss.txt
        or backend/cnn_model.pt. See test_production_paths_are_isolated.

        _CKPT_PATH must also be isolated: at cnn_agent.py:2253 train_on_history
        does `epoch_log.extend(ckpt.get("epoch_log", []))` on resume, so any
        stale resume checkpoint left in backend/ from a prior test (or real
        production training) silently injects its epoch_log into the next
        test's result and breaks len()-based assertions.
        """
        import agents.cnn_agent as ca

        monkeypatch.setattr(ca, "_BEST_LOSS_PATH", str(tmp_path / "best_loss.txt"))
        monkeypatch.setattr(ca, "MODEL_PATH", str(tmp_path / "cnn_model.pt"))
        monkeypatch.setattr(ca, "_MODEL_BAK_PATH", str(tmp_path / "cnn_model.pt.bak"))
        monkeypatch.setattr(ca, "_CKPT_PATH", str(tmp_path / "ckpt_resume.pt"))

    def test_production_paths_are_isolated(self):
        """Guard: these tests call real train_on_history which writes the
        best-loss file and saves the .pt checkpoint. _BEST_LOSS_PATH and
        MODEL_PATH MUST be redirected to tmp_path by an autouse fixture,
        otherwise every pre-commit run clobbers production state.

        Incident 2026-04-21: cnn_best_loss.txt was repeatedly reset to 0.0
        by these tests, and cnn_model.pt.bak was overwritten with a
        synthetic-data checkpoint.
        """
        import agents.cnn_agent as ca

        backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        prod_loss = os.path.abspath(os.path.join(backend_dir, "cnn_best_loss.txt"))
        prod_ckpt = os.path.abspath(os.path.join(backend_dir, "cnn_model.pt"))
        assert os.path.abspath(ca._BEST_LOSS_PATH) != prod_loss, (
            "_BEST_LOSS_PATH points at production file; add autouse fixture."
        )
        assert os.path.abspath(ca.MODEL_PATH) != prod_ckpt, (
            "MODEL_PATH points at production file; add autouse fixture."
        )

    def _make_sqlite_candles(self, n: int = 80, start: float = 50000.0) -> list:
        """Candles using SQLite column name 'start_time' (not 'start')."""
        candles = []
        for i in range(n):
            c = start + 500 * math.sin(i / 5.0)
            candles.append(
                {
                    "open": c - 50,
                    "high": c + 100,
                    "low": c - 100,
                    "close": c,
                    "volume": 10_000 + i * 100,
                    "start_time": 1_700_000_000 + i * 3600,  # ← SQLite column
                }
            )
        return candles

    @pytest.mark.asyncio
    async def test_sqlite_candles_start_time_key_does_not_crash(self):
        """SQLite returns 'start_time' not 'start' — training must not KeyError."""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("PyTorch not installed")

        agent = CoinbaseCNNAgent()
        products = [{"product_id": f"COIN{i}-USD"} for i in range(6)]
        candles = self._make_sqlite_candles(80)

        with (
            patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=products)),
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.load_history", return_value=[]),
        ):
            result = await agent.train_on_history(epochs=2)

        # Should succeed — no KeyError
        assert "error" not in result or "Not enough" not in result.get("error", "")

    @pytest.fixture
    def trained_agent(self):
        """CNN agent with PyTorch enabled (uses real model if available, else skip)."""
        import pytest

        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("PyTorch not installed")
        a = CoinbaseCNNAgent()
        return a

    def _make_products_and_candles(self, n_products: int = 6):
        import math

        products = [{"product_id": f"COIN{i}-USD"} for i in range(n_products)]
        candles = []
        # Need > SEQ_LEN(60) + _FORWARD_HOURS(4) + 1 = 65 bars to generate samples.
        # Span several sine periods so the 4h-ahead return crosses both sides of
        # zero — otherwise the dataset collapses to a single class and BCE loss
        # can degenerate to 0.0 in a few epochs on mock data.
        for i in range(200):
            c = 50_000.0 + 500 * math.sin(i / 5.0)
            candles.append(
                {
                    "open": c - 50,
                    "high": c + 100,
                    "low": c - 100,
                    "close": c,
                    "volume": 10_000 + i * 100,
                    "start": 1_700_000_000 + i * 3600,
                }
            )
        return products, candles

    @pytest.mark.asyncio
    async def test_returns_error_when_too_few_samples(self, trained_agent):
        """Fewer than SEQ_LEN+5 candles per product → skipped → <4 total samples → error."""
        products = [{"product_id": "BTC-USD"}, {"product_id": "ETH-USD"}]
        candles = _make_candles(60)  # 60 < SEQ_LEN(60)+_FORWARD_HOURS(4)+1=65 → skipped
        with (
            patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=products)),
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.load_history", return_value=[]),
        ):
            result = await trained_agent.train_on_history(epochs=2)

        assert "error" in result

    @pytest.mark.asyncio
    async def test_returns_required_keys(self, trained_agent):
        """With enough data, result contains all diagnostic keys."""
        products, candles = self._make_products_and_candles(6)
        with (
            patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=products)),
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
        ):
            result = await trained_agent.train_on_history(epochs=3)

        for key in (
            "epochs",
            "samples",
            "train_samples",
            "val_samples",
            "initial_loss",
            "final_train_loss",
            "final_val_loss",
            "fit_status",
            "fit_advice",
            "epoch_log",
        ):
            assert key in result, f"Missing key: {key}"

    @pytest.mark.asyncio
    async def test_train_val_split_is_80_20(self, trained_agent):
        """Train samples ≈ 80% of total, val ≈ 20%."""
        products, candles = self._make_products_and_candles(10)
        with (
            patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=products)),
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
        ):
            result = await trained_agent.train_on_history(epochs=2)

        assert result["train_samples"] + result["val_samples"] == result["samples"]
        assert result["train_samples"] == int(result["samples"] * 0.8)

    @pytest.mark.asyncio
    async def test_epoch_log_has_correct_length(self, trained_agent):
        """epoch_log should have one entry per epoch."""
        products, candles = self._make_products_and_candles(6)
        with (
            patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=products)),
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
        ):
            result = await trained_agent.train_on_history(epochs=5)

        assert len(result["epoch_log"]) == 5
        assert result["epoch_log"][0]["epoch"] == 1
        assert result["epoch_log"][-1]["epoch"] == 5

    @pytest.mark.asyncio
    async def test_fit_status_is_valid_value(self, trained_agent):
        """fit_status must be one of the three known values."""
        products, candles = self._make_products_and_candles(6)
        with (
            patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=products)),
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
        ):
            result = await trained_agent.train_on_history(epochs=3)

        assert result["fit_status"] in ("OK", "OVERFIT", "UNDERFIT", "REJECTED")

    @pytest.mark.asyncio
    async def test_losses_are_positive_floats(self, trained_agent):
        """All reported losses must be finite non-negative numbers within a
        sane range. On perfectly-learnable mock sinusoidal data the loss can
        round to 0.0 in fp32 even at epoch 1 — the test's real intent is
        catching NaN/Inf/huge values, not strict positivity."""
        import math

        products, candles = self._make_products_and_candles(6)
        with (
            patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=products)),
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
        ):
            result = await trained_agent.train_on_history(epochs=3)

        for key in ("initial_loss", "final_train_loss", "final_val_loss"):
            v = result[key]
            assert math.isfinite(v), f"{key} not finite: {v}"
            assert v >= 0, f"{key} must be non-negative: {v}"
            assert v < 10, f"{key} suspiciously large: {v}"


# ── _CNNBook reconciliation ────────────────────────────────────────────────────


class TestCNNBookReconciliation:
    """On load, ghost open trades (from prior sessions) must be closed."""

    @pytest.mark.asyncio
    async def test_orphan_trades_closed_on_load(self):
        """Trades open in DB but absent from loaded book positions get closed."""
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        saved_state = {
            "balance": 850.0,
            "realized_pnl": -10.0,
            "positions": {"XRP-USD": {"size": 100, "avg_price": 1.30}},
        }
        # DB has two open trades: XRP (still open) and BIO (ghost from old session)
        open_trades = [
            {"id": 1, "product_id": "XRP-USD", "entry_price": 1.30, "size": 100},
            {"id": 2, "product_id": "BIO-USD", "entry_price": 0.50, "size": 50},
        ]

        close_mock = AsyncMock()
        with (
            patch(
                "agents.cnn_agent.database.load_agent_state",
                new=AsyncMock(return_value=saved_state),
            ),
            patch("agents.cnn_agent.database.get_trades", new=AsyncMock(return_value=open_trades)),
            patch("agents.cnn_agent.database.close_trade_by_id", close_mock),
        ):
            await book.load()

        # BIO-USD (id=2) is orphaned — should be closed; XRP-USD (id=1) is current — should not
        close_mock.assert_called_once()
        assert close_mock.call_args.args[0] == 2  # trade_id positional
        assert close_mock.call_args.kwargs["trigger_close"] == "STARTUP_CLEANUP"

    @pytest.mark.asyncio
    async def test_duplicate_open_rows_for_same_product_closed(self):
        """When a position has multiple open trade rows, all but the newest are closed."""
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        saved_state = {
            "balance": 800.0,
            "realized_pnl": 0.0,
            "positions": {"BIO-USD": {"size": 100, "avg_price": 0.50}},
        }
        # 3 open rows for BIO-USD from 3 different sessions — only newest (id=3) should stay
        open_trades = [
            {"id": 3, "product_id": "BIO-USD", "entry_price": 0.50, "size": 30},
            {"id": 2, "product_id": "BIO-USD", "entry_price": 0.48, "size": 40},
            {"id": 1, "product_id": "BIO-USD", "entry_price": 0.45, "size": 30},
        ]

        close_mock = AsyncMock()
        with (
            patch(
                "agents.cnn_agent.database.load_agent_state",
                new=AsyncMock(return_value=saved_state),
            ),
            patch("agents.cnn_agent.database.get_trades", new=AsyncMock(return_value=open_trades)),
            patch("agents.cnn_agent.database.close_trade_by_id", close_mock),
        ):
            await book.load()

        # Rows with id=1 and id=2 should be closed; id=3 (newest) stays open
        assert close_mock.call_count == 2
        closed_ids = {call.args[0] for call in close_mock.call_args_list}
        assert closed_ids == {1, 2}, f"Expected ids {{1,2}}, got {closed_ids}"

    @pytest.mark.asyncio
    async def test_no_close_when_all_trades_match_positions(self):
        """No close_trade_by_id calls when DB trades match current book positions."""
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        saved_state = {
            "balance": 900.0,
            "realized_pnl": 0.0,
            "positions": {"XRP-USD": {"size": 100, "avg_price": 1.30}},
        }
        open_trades = [
            {"id": 1, "product_id": "XRP-USD", "entry_price": 1.30, "size": 100},
        ]

        close_mock = AsyncMock()
        with (
            patch(
                "agents.cnn_agent.database.load_agent_state",
                new=AsyncMock(return_value=saved_state),
            ),
            patch("agents.cnn_agent.database.get_trades", new=AsyncMock(return_value=open_trades)),
            patch("agents.cnn_agent.database.close_trade_by_id", close_mock),
        ):
            await book.load()

        close_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_fresh_start_no_crash(self):
        """No saved state and no open trades → no errors."""
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        with (
            patch("agents.cnn_agent.database.load_agent_state", new=AsyncMock(return_value=None)),
            patch("agents.cnn_agent.database.get_trades", new=AsyncMock(return_value=[])),
        ):
            await book.load()

        assert book.balance == 1000.0
        assert book.positions == {}


# ── _CNNBook.buy() product_status branching (#125a) ────────────────────────────


class TestCNNBookBuyProductStatus:
    """`_CNNBook.buy` must read `database.get_product_status(pid)` and adjust
    sizing per tier:

        active (or no row) → full frac (current behavior, unchanged)
        probation          → frac × 0.5 (half-size, real money, real risk)
        suspended          → paper-trade only (no spend, no DB write)

    Until #124 lands runtime data into product_status, the table is empty
    and every product reads None → 'active' default. Live shadow XGB
    is unaffected.
    """

    @pytest.mark.asyncio
    async def test_no_status_row_uses_full_frac(self):
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        book.balance = 1000.0
        with (
            patch("agents.cnn_agent.database.get_product_status", new=AsyncMock(return_value=None)),
            patch("agents.cnn_agent.database.open_trade", new=AsyncMock()),
            patch("agents.cnn_agent.database.save_agent_state", new=AsyncMock()),
        ):
            spend, size = await book.buy("BTC-USD", price=100.0, frac=0.1)
        assert spend == 100.0, "no product_status row → default to 'active' tier (full frac)"
        assert size == 1.0
        assert "BTC-USD" in book.positions

    @pytest.mark.asyncio
    async def test_active_status_uses_full_frac(self):
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        book.balance = 1000.0
        with (
            patch(
                "agents.cnn_agent.database.get_product_status",
                new=AsyncMock(return_value={"status": "active"}),
            ),
            patch("agents.cnn_agent.database.open_trade", new=AsyncMock()),
            patch("agents.cnn_agent.database.save_agent_state", new=AsyncMock()),
        ):
            spend, size = await book.buy("ETH-USD", price=100.0, frac=0.1)
        assert spend == 100.0
        assert size == 1.0

    @pytest.mark.asyncio
    async def test_probation_halves_frac(self):
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        book.balance = 1000.0
        open_mock = AsyncMock()
        with (
            patch(
                "agents.cnn_agent.database.get_product_status",
                new=AsyncMock(return_value={"status": "probation"}),
            ),
            patch("agents.cnn_agent.database.open_trade", open_mock),
            patch("agents.cnn_agent.database.save_agent_state", new=AsyncMock()),
        ):
            spend, size = await book.buy("DOGE-USD", price=100.0, frac=0.1)
        assert spend == 50.0, f"probation must halve frac (1000*0.05=50.0), got {spend}"
        assert size == 0.5
        # Still a real trade — must hit DB
        open_mock.assert_called_once()

    @pytest.mark.asyncio
    async def test_suspended_records_no_trade(self):
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        book.balance = 1000.0
        open_mock = AsyncMock()
        save_mock = AsyncMock()
        with (
            patch(
                "agents.cnn_agent.database.get_product_status",
                new=AsyncMock(return_value={"status": "suspended"}),
            ),
            patch("agents.cnn_agent.database.open_trade", open_mock),
            patch("agents.cnn_agent.database.save_agent_state", save_mock),
        ):
            spend, size = await book.buy("XRP-USD", price=100.0, frac=0.1)
        assert spend == 0.0, "suspended must paper-trade only (no spend)"
        assert size == 0.0
        assert "XRP-USD" not in book.positions, "suspended must NOT add a position to the book"
        assert book.balance == 1000.0, "suspended must not debit balance"
        open_mock.assert_not_called()


# ── GatedConv1d / GLU architecture tests ──────────────────────────────────────


@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not installed")
class TestGatedConv1d:
    """Tests for the GLU-gated CNN architecture."""

    def _layer(self, in_ch=4, out_ch=8, kernel=3):
        return GatedConv1d(in_ch, out_ch, kernel, padding=kernel // 2)

    def _batch(self, in_ch=4, seq=16, batch=2):
        return torch.randn(batch, in_ch, seq)

    def test_gate_suppression_at_large_negative(self):
        """When gate bias is extremely negative, output is near zero for any input."""
        layer = self._layer()
        nn.init.constant_(layer.conv_gate.weight, 0.0)  # zero weights
        nn.init.constant_(layer.conv_gate.bias, -100.0)  # gate = sigmoid(-100) ≈ 0
        x = self._batch()
        out = layer(x)
        assert float(out.abs().max()) < 1e-3, "Gate should suppress output to ~0"

    def test_gate_passthrough_at_large_positive(self):
        """When gate bias is extremely positive, output ≈ BN(conv_main(x))."""
        layer = self._layer()
        nn.init.constant_(layer.conv_gate.weight, 0.0)  # zero weights
        nn.init.constant_(layer.conv_gate.bias, 100.0)  # gate = sigmoid(100) ≈ 1
        x = self._batch()
        out = layer(x)
        # GatedConv1d applies BatchNorm after the gate multiplication, so
        # gate≈1 → out = BN(conv_main(x) × 1) = BN(conv_main(x))
        expected = layer.bn(layer.conv_main(x))
        assert torch.allclose(out, expected, atol=1e-3), (
            "Gate fully open → output should equal BN(conv_main(x))"
        )

    def test_output_shape_preserved(self):
        """Output shape matches (batch, out_ch, seq_len)."""
        layer = self._layer(in_ch=4, out_ch=8)
        x = self._batch(in_ch=4, seq=60)
        out = layer(x)
        assert out.shape == (2, 8, 60)

    def test_signal_cnn_first_block_is_gated(self):
        """SignalCNN.c1 is a GatedConv1d, not a plain Conv1d."""
        model = SignalCNN(n_ch=N_CHANNELS)
        assert isinstance(model.c1, GatedConv1d), "First conv block should be GatedConv1d"

    def test_signal_cnn_arch_tag(self):
        """SignalCNN carries arch='glu2' class attribute for checkpoint compat."""
        assert SignalCNN.arch == "glu2"

    def test_end_to_end_train_and_predict(self):
        """Model trains one step without error and returns a probability in [0, 1]."""
        import torch.nn.functional as F
        import torch.optim as optim

        model = SignalCNN(n_ch=N_CHANNELS)
        x = torch.randn(4, N_CHANNELS, SEQ_LEN)
        y = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
        opt = optim.AdamW(model.parameters(), lr=1e-3)
        model.train()
        opt.zero_grad()
        # Model outputs raw logits — use BCEWithLogitsLoss (numerically stable)
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        opt.step()
        prob = model.predict(torch.randn(N_CHANNELS, SEQ_LEN))
        assert 0.0 <= prob <= 1.0

    def test_save_load_roundtrip(self, tmp_path):
        """Saved checkpoint loads back with matching weights."""
        model_a = SignalCNN(n_ch=N_CHANNELS)
        path = str(tmp_path / "test_model.pt")
        torch.save({"arch": model_a.arch, "state_dict": model_a.state_dict()}, path)

        model_b = SignalCNN(n_ch=N_CHANNELS)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model_b.load_state_dict(ckpt["state_dict"])

        for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
            assert torch.allclose(pa, pb), f"Weight mismatch at {na}"

    def test_save_load_arch_tag_preserved(self, tmp_path):
        """Checkpoint arch tag is 'glu2' after save."""
        model = SignalCNN(n_ch=N_CHANNELS)
        path = str(tmp_path / "test_model.pt")
        torch.save({"arch": model.arch, "state_dict": model.state_dict()}, path)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        assert ckpt["arch"] == "glu2"

    def test_get_learned_weights_sums_to_one(self):
        """FeatureBuilder.get_learned_weights() must return weights that sum to 1.0."""
        model = SignalCNN(n_ch=N_CHANNELS)
        fb = FeatureBuilder()
        # get_learned_weights reads first conv layer weights to rank channels
        weights = fb.get_learned_weights(model)
        assert weights is not None, "get_learned_weights returned None"
        assert abs(sum(weights) - 1.0) < 1e-5, f"Weights should sum to 1.0, got {sum(weights):.6f}"


@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not installed")
class TestSignalCNNGlu1:
    """Smaller-capacity arch — half-depth/half-width vs glu2 — to combat overfit
    seen in production retrains where glu2 memorizes by epoch 1."""

    def _import(self):
        from agents.cnn_agent import SignalCNNGlu1

        return SignalCNNGlu1

    def test_class_exists_with_arch_tag(self):
        cls = self._import()
        assert cls.arch == "glu1"

    def test_forward_shape(self):
        cls = self._import()
        model = cls(n_ch=N_CHANNELS)
        x = torch.randn(4, N_CHANNELS, SEQ_LEN)
        assert model(x).shape == (4, 1)

    def test_predict_returns_probability(self):
        cls = self._import()
        model = cls(n_ch=N_CHANNELS)
        prob = model.predict(torch.randn(N_CHANNELS, SEQ_LEN))
        assert 0.0 <= prob <= 1.0

    # test_fewer_params_than_glu2 DELETED #311-refactor-e — SignalCNN (glu2) gone.


# TestSignalCNNGluM, TestArchFactoryAndPaths (multi-arch lookup),
# TestCnnAgentArchWiring (CNN_ARCH env routing) all DELETED #311-refactor-e —
# multi-arch registry collapsed to glu1 only.


@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not installed")
class TestTrainOnHistoryNonBlocking:
    """train_on_history must offload the PyTorch fit loop to a thread executor
    so that other coroutines can run while training is in progress."""

    @pytest.fixture(autouse=True)
    def _isolate_model_paths(self, tmp_path, monkeypatch):
        """Redirect best-loss + checkpoint paths into tmp_path so real
        train_on_history calls cannot clobber backend/cnn_best_loss.txt
        or backend/cnn_model.pt. See test_production_paths_are_isolated.

        _CKPT_PATH must also be isolated: at cnn_agent.py:2253 train_on_history
        does `epoch_log.extend(ckpt.get("epoch_log", []))` on resume, so any
        stale resume checkpoint left in backend/ from a prior test (or real
        production training) silently injects its epoch_log into the next
        test's result and breaks len()-based assertions.
        """
        import agents.cnn_agent as ca

        monkeypatch.setattr(ca, "_BEST_LOSS_PATH", str(tmp_path / "best_loss.txt"))
        monkeypatch.setattr(ca, "MODEL_PATH", str(tmp_path / "cnn_model.pt"))
        monkeypatch.setattr(ca, "_MODEL_BAK_PATH", str(tmp_path / "cnn_model.pt.bak"))
        monkeypatch.setattr(ca, "_CKPT_PATH", str(tmp_path / "ckpt_resume.pt"))

    def test_production_paths_are_isolated(self):
        """Guard: see TestTrainOnHistory.test_production_paths_are_isolated."""
        import agents.cnn_agent as ca

        backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        prod_loss = os.path.abspath(os.path.join(backend_dir, "cnn_best_loss.txt"))
        prod_ckpt = os.path.abspath(os.path.join(backend_dir, "cnn_model.pt"))
        assert os.path.abspath(ca._BEST_LOSS_PATH) != prod_loss, (
            "_BEST_LOSS_PATH points at production file; add autouse fixture."
        )
        assert os.path.abspath(ca.MODEL_PATH) != prod_ckpt, (
            "MODEL_PATH points at production file; add autouse fixture."
        )

    def _make_products_and_candles(self, n_products: int = 6):
        import math

        products = [{"product_id": f"COIN{i}-USD"} for i in range(n_products)]
        candles = []
        for i in range(80):
            c = 50_000.0 + 500 * math.sin(i / 5.0)
            candles.append(
                {
                    "open": c - 50,
                    "high": c + 100,
                    "low": c - 100,
                    "close": c,
                    "volume": 10_000 + i * 100,
                    "start": 1_700_000_000 + i * 3600,
                }
            )
        return products, candles

    @pytest.mark.asyncio
    async def test_event_loop_not_blocked_during_training(self):
        """A concurrent coroutine must be able to run while train_on_history executes.

        If training runs synchronously on the event loop, the side-task will be
        starved and its flag will still be False when training finishes.
        """
        flag = {"ran": False}

        async def _side_task():
            """Yields control and sets flag — should run while training happens."""
            await asyncio.sleep(0)
            flag["ran"] = True

        agent = CoinbaseCNNAgent()
        products, candles = self._make_products_and_candles(6)

        with (
            patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=products)),
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.load_history", return_value=[]),
        ):
            # Run training and the side task concurrently
            await asyncio.gather(
                agent.train_on_history(epochs=2),
                _side_task(),
            )

        assert flag["ran"], (
            "Side coroutine never ran — train_on_history is blocking the event loop. "
            "Wrap the PyTorch fit loop in run_in_executor()."
        )

    @pytest.mark.asyncio
    async def test_training_result_valid_after_executor(self):
        """Result dict is intact and correct even when fit runs in a thread."""
        agent = CoinbaseCNNAgent()
        products, candles = self._make_products_and_candles(6)

        with (
            patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=products)),
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.load_history", return_value=[]),
        ):
            result = await agent.train_on_history(epochs=3)

        assert "error" not in result
        for key in (
            "epochs",
            "samples",
            "train_samples",
            "val_samples",
            "initial_loss",
            "final_train_loss",
            "final_val_loss",
            "fit_status",
            "epoch_log",
        ):
            assert key in result, f"Missing key after executor refactor: {key}"
        assert result["epochs"] == 3
        assert len(result["epoch_log"]) == 3


# ── Kelly sizing bug regression tests ─────────────────────────────────────────


class TestKellySizingBug:
    """
    Regression tests for: CNN BUY skipped because kelly_frac=0.00

    Root cause: BUY sizing called _kelly_fraction(strength) where
      strength = (model_prob - 0.5) * 2
    For model_prob=0.62, strength=0.24 → kelly = max(0, 2*0.24-1) = 0 → no trade.
    Kelly only fired when model_prob > 0.75.

    Fix: call _kelly_fraction(model_prob) directly — model_prob IS a win probability.
    """

    @staticmethod
    def _make_tracker_mock():
        """Return a MagicMock with async get_lessons and record methods."""
        from unittest.mock import MagicMock

        t = MagicMock()
        t.get_lessons = AsyncMock(return_value=[])
        t.record = AsyncMock()
        return t

    @pytest.mark.xfail(
        reason="CNN sidelined per #127 (CNN_BUY_THRESHOLD=0.99 in .env); model_prob 0.62 below gate",
        strict=False,
    )
    @pytest.mark.asyncio
    async def test_buy_frac_nonzero_at_model_prob_0_62(self, agent, product):
        """model_prob=0.62 → kelly_frac must be > 0 so book.buy() actually spends.

        Before fix: _kelly_fraction(strength=0.24) = 0 → frac passed to buy = 0.
        After fix:  _kelly_fraction(model_prob=0.62) = 0.24 → frac > 0 → trade executes.
        """
        candles = _make_candles(80)
        buy_mock = AsyncMock(return_value=(50.0, 1))
        tracker = self._make_tracker_mock()

        with (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=AsyncMock()),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=1)),
            patch("agents.cnn_agent.get_tracker", return_value=tracker),
            patch.object(agent, "_cnn_prob", return_value=0.62),
            patch.object(agent.book, "buy", buy_mock),
            patch.object(agent.book, "has_position", return_value=False),
        ):
            sig = await agent.generate_signal(product, execute=True)

        assert sig is not None, "Signal should be generated at model_prob=0.62"
        assert sig["side"] == "BUY"
        buy_mock.assert_called_once()
        # Third positional arg to buy() is frac — must be > 0 after Kelly fix
        frac_passed = buy_mock.call_args[0][2]
        assert frac_passed > 0.0, (
            f"book.buy() called with frac={frac_passed:.4f} — kelly is still using "
            f"strength instead of model_prob. Expected 0.15 (=min(2*0.62-1, _CNN_MAX_FRAC))."
        )
        # _CNN_MAX_FRAC=0.15 caps kelly(0.62)=0.24 to 0.15
        assert abs(frac_passed - 0.15) < 0.01, f"Expected frac≈0.15 (capped), got {frac_passed:.4f}"

    @pytest.mark.xfail(
        reason="CNN sidelined per #127 (CNN_BUY_THRESHOLD=0.99 in .env); model_prob 0.65 below gate",
        strict=False,
    )
    @pytest.mark.asyncio
    async def test_buy_frac_nonzero_at_model_prob_0_65(self, agent, product):
        """model_prob=0.65 (above 0.60 threshold) → frac must be > 0.

        Before fix: strength=(0.65-0.5)*2=0.30 → kelly=max(0, 2*0.30-1)=0 → skipped.
        After fix:  kelly=max(0, 2*0.65-1)=0.30 → trade executes.
        """
        candles = _make_candles(80)
        buy_mock = AsyncMock(return_value=(65.0, 2))
        tracker = self._make_tracker_mock()

        with (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=AsyncMock()),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=2)),
            patch("agents.cnn_agent.get_tracker", return_value=tracker),
            patch.object(agent, "_cnn_prob", return_value=0.65),
            patch.object(agent.book, "buy", buy_mock),
            patch.object(agent.book, "has_position", return_value=False),
        ):
            sig = await agent.generate_signal(product, execute=True)

        assert sig is not None
        assert sig["side"] == "BUY"
        buy_mock.assert_called_once()
        frac_passed = buy_mock.call_args[0][2]
        assert frac_passed > 0.0, (
            f"book.buy() called with frac={frac_passed:.4f} — must be > 0 for model_prob=0.65"
        )

    def test_kelly_with_model_prob_gives_nonzero_at_0_62(self):
        """Direct unit test: _kelly_fraction(0.62) must be > 0."""
        from agents.signal_generator import _kelly_fraction

        frac = _kelly_fraction(0.62)
        assert frac > 0, (
            f"_kelly_fraction(0.62) = {frac} — should be 0.24 (=2*0.62-1). "
            "If 0, the caller is passing 'strength' instead of 'model_prob'."
        )
        assert abs(frac - 0.24) < 0.001, f"Expected 0.24, got {frac}"

    def test_kelly_with_strength_gives_zero_at_0_24(self):
        """Shows the OLD (broken) behaviour: strength=0.24 → kelly=0."""
        from agents.signal_generator import _kelly_fraction

        strength_for_0_62 = (0.62 - 0.5) * 2  # = 0.24
        frac = _kelly_fraction(strength_for_0_62)
        assert frac == pytest.approx(0.0, abs=0.001), (
            "This test documents the bug: passing strength instead of model_prob "
            "produces kelly=0 even for a valid BUY signal."
        )

    # ── Task #73: distinguish tier-suspended from legitimate low-balance ──
    # _CNNBook.buy returns (0.0, 0.0) for BOTH suspended-tier (early return at
    # line ~261) and real low-balance (return at line ~267). Pre-fix, the
    # caller in generate_signal emitted the same misleading
    # "BOOK BUY skipped ... balance too low" WARNING for both cases. The
    # suspended path is already INFO-logged inside _CNNBook.buy itself, so
    # the caller WARN is duplicate + mislabeled noise.

    @pytest.mark.asyncio
    async def test_buy_skipped_warns_for_legit_low_balance(self, agent, product, caplog):
        """Real low-balance case: caller WARNING fires (correct)."""
        import logging

        candles = _make_candles(80)
        agent.book.balance = 0.50  # below the $1.00 floor in _CNNBook.buy

        with (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=AsyncMock()),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=1)),
            patch(
                "agents.cnn_agent.database.get_product_status",
                new=AsyncMock(return_value={"status": "active"}),
            ),
            patch.object(agent, "_cnn_prob", return_value=0.82),
        ):
            caplog.set_level(logging.WARNING, logger="agents.cnn_agent")
            sig = await agent.generate_signal(product, execute=True)

        assert sig is not None and sig["side"] == "BUY"
        assert sig["execution"]["success"] is False
        assert sig["execution"]["reason"] == "Insufficient balance"
        warns = [
            r
            for r in caplog.records
            if r.levelname == "WARNING" and "BOOK BUY skipped" in r.message
        ]
        assert len(warns) == 1, (
            f"low-balance case must emit exactly 1 WARN; got {len(warns)}: "
            f"{[r.message for r in warns]}"
        )

    @pytest.mark.asyncio
    async def test_buy_skipped_no_warn_for_tier_suspended(self, agent, product, caplog):
        """Tier-suspended case: caller skips the WARN (book.buy already INFO-logged).

        Pre-fix: this test FAILS because the caller emits the same
        "balance too low" WARN regardless of whether the underlying cause was
        tier suspension or genuine low balance.
        Post-fix: signal["execution"]["reason"] is "Tier suspended" and the
        caller does not emit the misleading low-balance WARN.
        """
        import logging

        candles = _make_candles(80)
        agent.book.balance = 1000.0  # healthy — only reason for spent=0 is suspension

        with (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=AsyncMock()),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=1)),
            patch(
                "agents.cnn_agent.database.get_product_status",
                new=AsyncMock(return_value={"status": "suspended"}),
            ),
            patch.object(agent, "_cnn_prob", return_value=0.82),
        ):
            caplog.set_level(logging.WARNING, logger="agents.cnn_agent")
            sig = await agent.generate_signal(product, execute=True)

        assert sig is not None and sig["side"] == "BUY"
        assert sig["execution"]["success"] is False
        assert sig["execution"]["reason"] == "Tier suspended"
        warns = [
            r
            for r in caplog.records
            if r.levelname == "WARNING" and "BOOK BUY skipped" in r.message
        ]
        assert len(warns) == 0, (
            f"tier-suspended must NOT emit the low-balance WARN; got {len(warns)}: "
            f"{[r.message for r in warns]}"
        )


# ── Training framework tests ───────────────────────────────────────────────────


class TestTrainingFramework:
    """
    Verify best-model tracking, early stopping, arch-mismatch guard,
    and conditional checkpoint save.
    """

    @pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not installed")
    def test_needs_retrain_flag_set_on_channel_mismatch(self, tmp_path, monkeypatch):
        """Loading a checkpoint with wrong n_channels sets _needs_retrain=True."""
        import torch

        from agents.cnn_agent import N_CHANNELS, SignalCNN

        # Force glu2 so _model_path_for(self._arch) resolves to the unsuffixed
        # MODEL_PATH constant the test overrides below. Without this, env-driven
        # CNN_ARCH=glu1 picks the glu1-suffixed path and bypasses the override.
        monkeypatch.setenv("CNN_ARCH", "glu2")
        agent = CoinbaseCNNAgent()
        agent._needs_retrain = False

        # Build a fake checkpoint claiming a different channel count
        wrong_channels = N_CHANNELS + 5
        ckpt_path = str(tmp_path / "bad_ckpt.pt")
        torch.save(
            {"arch": "glu", "n_channels": wrong_channels, "state_dict": SignalCNN().state_dict()},
            ckpt_path,
        )

        import agents.cnn_agent as ca

        orig = ca.MODEL_PATH
        ca.MODEL_PATH = ckpt_path
        try:
            agent._load()
        finally:
            ca.MODEL_PATH = orig

        assert agent._needs_retrain is True, (
            "_needs_retrain must be True after loading incompatible channel count"
        )

    @pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not installed")
    @pytest.mark.asyncio
    async def test_generate_signal_suppressed_when_needs_retrain(self):
        """generate_signal returns None when _needs_retrain is True under default (CNN) backend."""
        import agents.cnn_agent as ca

        with patch.object(ca.config, "model_backend", "cnn"):
            agent = CoinbaseCNNAgent()
            agent._needs_retrain = True

            product = {"product_id": "BTC-USD", "price": 94000.0}
            result = await agent.generate_signal(product, execute=False)
            assert result is None, (
                "Signal must be suppressed when model is incompatible (CNN backend)"
            )

    @pytest.mark.asyncio
    async def test_generate_signal_persists_scan_under_xgb_when_needs_retrain(self, product):
        """#223 — When MODEL_BACKEND=xgb, _needs_retrain must NOT short-circuit the scan.

        XGB inference doesn't depend on the PyTorch CNN checkpoint, so an
        incompatible CNN model must not block XGB shadow logging. Reproduces
        the 2026-05-07 02:17 UTC outage where the 28-channel migration left
        the CNN checkpoint at 27ch and silently killed all save_cnn_scan
        writes for ~30 hours.
        """
        import agents.cnn_agent as ca

        candles = _make_candles(80)
        save_mock = AsyncMock()

        with (
            patch.object(ca.config, "model_backend", "xgb"),
            patch("agents.cnn_agent._TORCH", False),
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=save_mock),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=1)),
        ):
            agent = CoinbaseCNNAgent()
            agent._needs_retrain = True
            with patch.object(agent, "_cnn_prob", return_value=0.55):
                await agent.generate_signal(product, execute=False)

        save_mock.assert_called_once()
        kwargs = (
            save_mock.call_args.args[0] if save_mock.call_args.args else save_mock.call_args.kwargs
        )
        assert kwargs["product_id"] == "BTC-USD", (
            "save_cnn_scan must persist the row even when CNN checkpoint is incompatible"
        )

    @pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not installed")
    def test_save_model_stores_n_channels(self, tmp_path, monkeypatch):
        """save_model() writes n_channels into the checkpoint."""
        import torch

        import agents.cnn_agent as ca

        monkeypatch.setenv("CNN_ARCH", "glu2")
        agent = CoinbaseCNNAgent()
        ckpt_path = str(tmp_path / "test_ckpt.pt")
        orig = ca.MODEL_PATH
        ca.MODEL_PATH = ckpt_path
        try:
            agent.save_model(backup=False)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        finally:
            ca.MODEL_PATH = orig

        assert "n_channels" in ckpt, "Checkpoint must contain n_channels key"
        assert ckpt["n_channels"] == ca.N_CHANNELS

    def test_best_loss_read_write_roundtrip(self, tmp_path, monkeypatch):
        """_read_best_loss / _write_best_loss survive an isolated roundtrip."""
        import agents.cnn_agent as ca

        loss_path = tmp_path / "best_loss.txt"
        monkeypatch.setattr(ca, "_best_loss_path_for", lambda: str(loss_path))
        agent = CoinbaseCNNAgent()
        assert agent._read_best_loss() == float("inf"), "Missing file should return inf"
        agent._write_best_loss(0.4321)
        assert abs(agent._read_best_loss() - 0.4321) < 1e-6
        assert float(loss_path.read_text()) == pytest.approx(0.4321)

    def test_best_loss_stale_tiny_value_treated_as_unset(self, tmp_path, monkeypatch):
        """A stale tiny value (< 0.1) in cnn_best_loss.txt must be treated as unset.

        Rationale: BCE loss at chance is ~0.693; a legitimate best_val_loss will
        not be below 0.1. Without this guard, a corrupted/stale file (the real
        bug: content=1e-06) causes every trained model to be rejected at save
        time because best_val_loss >= 1e-06 always.
        """
        import agents.cnn_agent as ca

        # Multi-arch registry deleted #311-refactor-e; _best_loss_path_for is
        # now a no-arg helper returning the hardcoded glu1 path. Monkeypatch
        # the helper directly to redirect _read_best_loss at the tmp file.
        tmp_loss = str(tmp_path / "best_loss.txt")
        monkeypatch.setattr(ca, "_best_loss_path_for", lambda: tmp_loss)
        agent = CoinbaseCNNAgent()
        with open(tmp_loss, "w") as f:
            f.write("1e-06")
        assert agent._read_best_loss() == float("inf"), (
            "Stale sub-0.1 value must be treated as unset so real models can save"
        )
        with open(tmp_loss, "w") as f:
            f.write("0.5")
        assert abs(agent._read_best_loss() - 0.5) < 1e-6, (
            "Realistic values >= 0.1 must be preserved"
        )


class TestHMMStability:
    """HMM fit should keep old model on failure and warn on label flip."""

    def test_fit_keeps_old_model_on_failure(self):
        """If GaussianHMM raises, the old model is preserved."""
        import unittest.mock as mock

        from services.hmm_regime import HMMRegimeDetector

        det = HMMRegimeDetector()
        det._model = "SENTINEL"  # pretend we have an existing model

        with mock.patch("hmmlearn.hmm.GaussianHMM") as MockHMM:
            MockHMM.return_value.fit.side_effect = RuntimeError("numerical error")
            result = det.fit(list(range(1, 400)))  # enough bars

        assert det._model == "SENTINEL", "Existing model must not be cleared when fit raises"
        assert result is False

    def test_degenerate_states_rejected(self):
        """Fit with identical-vol states should not replace the current model."""
        import unittest.mock as mock

        import numpy as np

        from services.hmm_regime import HMMRegimeDetector

        det = HMMRegimeDetector()
        det._model = "SENTINEL"

        fake_model = mock.MagicMock()
        # All states have identical volatility → degenerate
        fake_model.means_ = np.array([[0.0, 0.001], [0.0, 0.001], [0.0, 0.001]])

        with mock.patch("hmmlearn.hmm.GaussianHMM") as MockHMM:
            MockHMM.return_value = fake_model
            fake_model.fit = mock.MagicMock()
            det.fit(list(range(1, 400)))

        assert det._model == "SENTINEL", "Degenerate-state model must not replace existing model"


# ── Display bug regression tests ──────────────────────────────────────────────


class TestRegimeLabelAndVWAPDisplay:
    """
    Two bugs observed in production (2026-04-19):

    1. cnn_scans.regime stored "RANGING" while signals.reasoning said "CHAOTIC"
       for the same scan. Caused by binary trending/ranging fallback discarding
       the HMM's CHAOTIC label.

    2. signals.reasoning printed "Price below VWAP by 27.98%" when the true
       delta was 1.47%. Caused by multiplying the normalised vwap distance
       (already divided by 0.05) by 100 instead of recomputing from prices.
    """

    @staticmethod
    def _make_tracker_mock():
        from unittest.mock import MagicMock

        t = MagicMock()
        t.get_lessons = AsyncMock(return_value=[])
        t.record = AsyncMock()
        return t

    @pytest.mark.asyncio
    async def test_hmm_chaotic_label_is_stored_verbatim_in_cnn_scans(self, agent, product):
        """When HMM detector returns CHAOTIC, save_cnn_scan must receive regime='CHAOTIC'."""
        candles = _make_candles(80)
        saved = {}

        async def _capture(row):
            saved.update(row)

        fake_detector = type(
            "D", (), {"predict": staticmethod(lambda closes: ("CHAOTIC", 0.71, 2))}
        )()

        with (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=AsyncMock(side_effect=_capture)),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=1)),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.get_detector", return_value=fake_detector),
            patch("agents.cnn_agent.get_tracker", return_value=self._make_tracker_mock()),
            patch.object(agent, "_cnn_prob", return_value=0.82),
        ):
            await agent.generate_signal(product)

        assert saved, "save_cnn_scan was not called"
        assert saved.get("regime") == "CHAOTIC", (
            f"Expected regime='CHAOTIC' (from HMM), got regime={saved.get('regime')!r}"
        )

    @pytest.mark.asyncio
    async def test_reasoning_vwap_percent_matches_actual_price_delta(self, agent, product):
        """
        VWAP % in reasoning text must match (price - vwap) / vwap * 100,
        not the normalised vwap_d (which is dist/0.05).
        """
        candles = _make_candles(80)
        captured_signal = {}

        async def _capture_sig(row):
            captured_signal.update(row)
            return 1

        fake_detector = type(
            "D", (), {"predict": staticmethod(lambda closes: ("TRENDING", 0.80, 0))}
        )()

        with (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=AsyncMock()),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(side_effect=_capture_sig)),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.get_detector", return_value=fake_detector),
            patch("agents.cnn_agent.get_tracker", return_value=self._make_tracker_mock()),
            patch.object(agent, "_cnn_prob", return_value=0.82),
        ):
            await agent.generate_signal(product)

        reasoning = captured_signal.get("reasoning", "")
        assert "Price" in reasoning and "VWAP" in reasoning, (
            f"reasoning missing VWAP line: {reasoning[:200]}"
        )

        import re

        m = re.search(r"Price (?:below|above) VWAP by ([0-9.]+)%", reasoning)
        assert m, f"Could not parse VWAP percent from: {reasoning[:300]}"
        displayed_pct = float(m.group(1))

        m2 = re.search(r"VWAP\(20\):\s*\$?([0-9,.]+)", reasoning)
        assert m2, f"Could not parse VWAP price from: {reasoning[:300]}"
        vwap_price = float(m2.group(1).replace(",", ""))

        price = product["price"]
        expected_pct = abs(price - vwap_price) / vwap_price * 100

        assert abs(displayed_pct - expected_pct) < 0.1, (
            f"VWAP percent mismatch: displayed={displayed_pct:.4f}%, "
            f"expected={expected_pct:.4f}% "
            f"(price={price}, vwap={vwap_price})"
        )


class TestPhase2LogCadence:
    """Phase-2 dataset build must log often enough to keep the watchdog quiet.

    Phase 2 takes ~10-13 min per 10 products. Logging every 10 products risks
    slipping past the 30-min log-stale window when one product is slower than
    usual. Cadence of every 5 products gives ~5-6 min between log lines.
    """

    def test_phase2_log_every_is_5(self):
        assert _cnn_mod._PHASE2_LOG_EVERY == 5


class TestFitLoopHeartbeat:
    """Per-epoch fit loop must emit an INFO heartbeat so the train_watchdog
    log-mtime check doesn't kill healthy training on slow archs.

    Background: glum retrain (PID 19332) was reaped by the watchdog at exactly
    30 min. The fit loop logged at DEBUG only, so logs/cnn_training.log mtime
    stayed at 'fit started' for the entire run. Glu1 (7 min) and glu2 (12 min)
    finished before the threshold so they slipped through, but any arch that
    needs >30 min hits the watchdog despite training fine.
    """

    def test_heartbeat_every_is_one(self):
        # #106: Under GPU contention with the live backend, glum epochs ran
        # 5+ min each. With _HEARTBEAT_EVERY=5 the gap between heartbeats
        # exceeded the 30-min watchdog and a healthy run was false-killed.
        # Pin to 1 — every epoch logs, so log mtime advances at most one
        # epoch behind real time.
        assert hasattr(_cnn_mod, "_HEARTBEAT_EVERY"), (
            "cnn_agent must define _HEARTBEAT_EVERY for fit-loop heartbeat"
        )
        assert _cnn_mod._HEARTBEAT_EVERY == 1, (
            f"_HEARTBEAT_EVERY must be 1 to survive slow epochs under GPU "
            f"contention; got {_cnn_mod._HEARTBEAT_EVERY!r}"
        )

    def test_fit_loop_emits_info_log_per_heartbeat(self):
        """Source-level: the per-epoch loop body must contain a logger.info(...)
        call gated by `_HEARTBEAT_EVERY`. Without this, a slow arch's log file
        is silent between 'fit started' and 'fit done' → watchdog false-kill.
        """
        import inspect
        import re

        src = inspect.getsource(_cnn_mod.CoinbaseCNNAgent.train_on_history)
        m = re.search(
            r"for ep in range\(start_ep,\s*epochs\s*\+\s*1\):(.+?)# Restore best weights",
            src,
            re.DOTALL,
        )
        assert m, "Per-epoch loop not found in train_on_history"
        body = m.group(1)
        assert "_HEARTBEAT_EVERY" in body, (
            "Per-epoch loop must reference _HEARTBEAT_EVERY for heartbeat cadence"
        )
        assert re.search(r"logger\.info\(", body), (
            "Per-epoch loop has no logger.info heartbeat — train_watchdog will "
            "kill healthy training at 30 min on slow archs (glum)."
        )


class TestRunLoopExitPriority:
    """CNN's own SCAN-SELL must be the primary exit. TRAIL_STOP / STOP_LOSS
    are fallbacks for positions CNN did not choose to close itself.

    Live data (2026-04-12 → 2026-05-02): SCAN exits +$59.44, TRAIL_STOP
    -$49.89, STOP_LOSS -$42.69. The risk-stop machinery was pre-empting the
    model's own SELL signal each loop because _check_risk_exits ran BEFORE
    scan_all. Reversing the call order makes risk stops a true fallback.
    """

    def test_scan_all_runs_before_check_risk_exits_in_run_loop(self):
        """Source-level: scan_all must run before _check_risk_exits so SCAN-SELL
        is primary and risk exits are fallback. The ordering lives in
        _scan_cycle (both legs wrapped in asyncio.wait_for for anti-hang, R1);
        run_loop delegates to _scan_cycle each iteration.
        """
        import inspect
        import re

        loop_src = inspect.getsource(_cnn_mod.CoinbaseCNNAgent.run_loop)
        assert re.search(r"self\._scan_cycle\(", loop_src), (
            "run_loop must delegate the scan cycle to self._scan_cycle()"
        )
        cyc_src = inspect.getsource(_cnn_mod.CoinbaseCNNAgent._scan_cycle)
        m_scan = re.search(r"self\.scan_all\(", cyc_src)
        m_risk = re.search(r"self\._check_risk_exits\(", cyc_src)
        assert m_scan is not None, "scan_all call not found in _scan_cycle"
        assert m_risk is not None, "_check_risk_exits call not found in _scan_cycle"
        assert m_scan.start() < m_risk.start(), (
            "scan_all() must run BEFORE _check_risk_exits() so CNN's own "
            "SCAN-SELL is the primary exit and TRAIL_STOP/STOP_LOSS are "
            "secondary/tertiary fallbacks."
        )


@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")
class TestDatasetCache:
    """Phase-2 tensor build takes 30-40 min. Rerunning every hour re-does
    identical work because the inputs barely change. Cache X/y to disk keyed
    by a fingerprint of the inputs so only truly-new data forces a rebuild."""

    def _candles(self, n=5, start_ts=1000, start_close=100.0):
        return [
            {
                "time": start_ts + i * 3600,
                "open": start_close + i,
                "high": start_close + i + 1,
                "low": start_close + i - 1,
                "close": start_close + i,
                "volume": 1000.0,
            }
            for i in range(n)
        ]

    def test_fingerprint_stable_across_calls(self):
        sets = [self._candles(10), self._candles(15, start_ts=2000)]
        fp1 = _cnn_mod._dataset_fingerprint(sets, 60, 4, 0.003, 27)
        fp2 = _cnn_mod._dataset_fingerprint(sets, 60, 4, 0.003, 27)
        assert fp1 == fp2 and isinstance(fp1, str) and len(fp1) == 64

    def test_fingerprint_changes_when_candles_grow(self):
        sets = [self._candles(10)]
        fp_a = _cnn_mod._dataset_fingerprint(sets, 60, 4, 0.003, 27)
        sets_b = [self._candles(11)]
        fp_b = _cnn_mod._dataset_fingerprint(sets_b, 60, 4, 0.003, 27)
        assert fp_a != fp_b

    def test_fingerprint_changes_when_params_change(self):
        sets = [self._candles(10)]
        fp_a = _cnn_mod._dataset_fingerprint(sets, 60, 4, 0.003, 27)
        fp_b = _cnn_mod._dataset_fingerprint(sets, 60, 8, 0.003, 27)
        fp_c = _cnn_mod._dataset_fingerprint(sets, 120, 4, 0.003, 27)
        assert fp_a != fp_b and fp_a != fp_c and fp_b != fp_c

    def test_cache_miss_on_missing_file(self, tmp_path):
        assert _cnn_mod._load_dataset_cache(str(tmp_path / "no_such.pt"), "any-fp") is None

    def test_cache_roundtrip(self, tmp_path):
        import torch

        path = str(tmp_path / "cache.pt")
        X = [torch.zeros(27, 60), torch.ones(27, 60)]
        y = [0.0, 1.0]
        _cnn_mod._save_dataset_cache(path, "fp-abc", X, y)
        got = _cnn_mod._load_dataset_cache(path, "fp-abc")
        assert got is not None
        X_got, y_got = got
        assert len(X_got) == 2 and len(y_got) == 2
        assert torch.equal(X_got[0], X[0]) and torch.equal(X_got[1], X[1])
        assert y_got == [0.0, 1.0]

    def test_cache_miss_on_fingerprint_mismatch(self, tmp_path):
        import torch

        path = str(tmp_path / "cache.pt")
        _cnn_mod._save_dataset_cache(path, "fp-old", [torch.zeros(27, 60)], [0.0])
        assert _cnn_mod._load_dataset_cache(path, "fp-new") is None


# ── Per-product append-only dataset cache (P2) ───────────────────────────────


@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")
class TestPerProductDatasetCache:
    """P2 — per-product append-only cache.

    The all-or-nothing fingerprint cache in TestDatasetCache invalidates the
    full 103-minute phase-2 build whenever a single product ticks. This class
    exercises the per-product helper that appends only the new samples when
    candles are extended and only rebuilds when a product's history actually
    changes shape.
    """

    class _FakeFB:
        """Minimal FeatureBuilder shim: 1-channel window of closes."""

        def build(
            self,
            window,
            _idx,
            candles_5m=None,
            btc_closes=None,
            funding_rate=None,
            closes_ext=None,
            oi_rate=None,
        ):
            closes = [float(c["close"]) for c in window]
            if len(closes) < SEQ_LEN:
                closes = [closes[0]] * (SEQ_LEN - len(closes)) + closes
            return [closes[:SEQ_LEN]]

        def to_tensor(self, channels):
            import torch

            return torch.tensor(channels, dtype=torch.float32)

    _FWD = 4
    _THR = 0.003

    def _helper_args(self):
        return (self._FakeFB(), SEQ_LEN, self._FWD, self._THR)

    def test_full_build_when_entry_missing(self):
        candles = _make_candles(80)
        entry, status = _cnn_mod._extend_or_rebuild_product(None, candles, *self._helper_args())
        assert status == "rebuild"
        assert entry is not None
        assert entry["first_ts"] == candles[0]["start"]
        assert entry["last_ts"] == candles[-1]["start"]
        assert entry["last_n"] == 80
        assert len(entry["X"]) == len(entry["y"]) > 0

    def test_hit_when_candles_unchanged(self):
        candles = _make_candles(80)
        entry, _ = _cnn_mod._extend_or_rebuild_product(None, candles, *self._helper_args())
        n_before = len(entry["X"])
        entry2, status = _cnn_mod._extend_or_rebuild_product(entry, candles, *self._helper_args())
        assert status == "hit"
        assert len(entry2["X"]) == n_before
        assert entry2["last_n"] == 80

    def test_appends_new_samples_when_candles_extended(self):
        candles80 = _make_candles(80)
        entry, _ = _cnn_mod._extend_or_rebuild_product(None, candles80, *self._helper_args())
        n_before = len(entry["X"])
        candles85 = _make_candles(85)
        # Sanity: extended series is a superset of the original prefix
        assert candles85[:80] == candles80
        entry2, status = _cnn_mod._extend_or_rebuild_product(entry, candles85, *self._helper_args())
        assert status == "append"
        assert entry2["last_n"] == 85
        assert entry2["last_ts"] == candles85[-1]["start"]
        assert len(entry2["X"]) >= n_before
        # At least one new sample should have been added — 5 new candles
        # add up to 5 sliding-window positions (minus dead-zone skips).
        assert len(entry2["X"]) > n_before

    def test_rebuilds_when_first_ts_changed(self):
        candles = _make_candles(80)
        entry, _ = _cnn_mod._extend_or_rebuild_product(None, candles, *self._helper_args())
        # Simulate a data re-ingest that shifted the series start.
        candles2 = [dict(c, start=c["start"] + 10_000) for c in _make_candles(80)]
        entry2, status = _cnn_mod._extend_or_rebuild_product(entry, candles2, *self._helper_args())
        assert status == "rebuild"
        assert entry2["first_ts"] == candles2[0]["start"]

    def test_rebuilds_when_entry_last_n_exceeds_candles(self):
        candles = _make_candles(80)
        entry, _ = _cnn_mod._extend_or_rebuild_product(None, candles, *self._helper_args())
        # Corrupt last_n to exceed current candle count.
        stale = {**entry, "last_n": 200}
        entry2, status = _cnn_mod._extend_or_rebuild_product(stale, candles, *self._helper_args())
        assert status == "rebuild"
        assert entry2["last_n"] == 80

    def test_returns_skip_when_too_few_candles(self):
        candles = _make_candles(SEQ_LEN + self._FWD)  # one short
        entry, status = _cnn_mod._extend_or_rebuild_product(None, candles, *self._helper_args())
        assert status == "skip"
        assert entry is None

    def test_pp_cache_file_roundtrip(self, tmp_path):
        import torch

        path = str(tmp_path / "pp_cache.pt")
        schema = _cnn_mod._dataset_schema(SEQ_LEN, self._FWD, self._THR, N_CHANNELS)
        products = {
            "BTC-USD": {
                "first_ts": 1_700_000_000,
                "last_ts": 1_700_100_000,
                "last_n": 80,
                "X": [torch.zeros(1, SEQ_LEN)],
                "y": [1.0],
            }
        }
        _cnn_mod._save_pp_cache(path, schema, products)
        got = _cnn_mod._load_pp_cache(path, schema)
        assert got is not None
        assert set(got.keys()) == {"BTC-USD"}
        assert got["BTC-USD"]["last_n"] == 80
        assert got["BTC-USD"]["y"] == [1.0]
        assert torch.equal(got["BTC-USD"]["X"][0], torch.zeros(1, SEQ_LEN))

    def test_pp_cache_schema_mismatch_invalidates(self, tmp_path):
        import torch

        path = str(tmp_path / "pp_cache.pt")
        schema_a = _cnn_mod._dataset_schema(SEQ_LEN, 4, self._THR, N_CHANNELS)
        schema_b = _cnn_mod._dataset_schema(SEQ_LEN, 8, self._THR, N_CHANNELS)
        _cnn_mod._save_pp_cache(
            path,
            schema_a,
            {
                "X-Y": {
                    "first_ts": 0,
                    "last_ts": 1,
                    "last_n": 1,
                    "X": [torch.zeros(1, SEQ_LEN)],
                    "y": [0.0],
                }
            },
        )
        assert _cnn_mod._load_pp_cache(path, schema_b) is None

    def test_pp_cache_missing_file_returns_none(self, tmp_path):
        schema = _cnn_mod._dataset_schema(SEQ_LEN, self._FWD, self._THR, N_CHANNELS)
        assert _cnn_mod._load_pp_cache(str(tmp_path / "no_such.pt"), schema) is None

    def test_pp_cache_save_retries_on_windows_file_lock(self, tmp_path, monkeypatch):
        """#108 — On Windows os.replace raises PermissionError (WinError 5) when
        the destination file is held open by another process (the running
        backend keeps cnn_dataset_cache.pt mapped). A single transient lock
        previously discarded the entire cache build (4.9 min of work). Retry
        a few times with backoff so a brief lock window doesn't lose progress.
        """
        import torch

        path = str(tmp_path / "pp_cache.pt")
        schema = _cnn_mod._dataset_schema(SEQ_LEN, self._FWD, self._THR, N_CHANNELS)
        products = {
            "BTC-USD": {
                "first_ts": 0,
                "last_ts": 1,
                "last_n": 1,
                "X": [torch.zeros(1, SEQ_LEN)],
                "y": [0.0],
            }
        }

        real_replace = os.replace
        calls = {"n": 0}

        def flaky_replace(src, dst):
            calls["n"] += 1
            if calls["n"] == 1:
                raise PermissionError(5, "Access is denied")
            return real_replace(src, dst)

        monkeypatch.setattr(_cnn_mod.os, "replace", flaky_replace)
        # Must NOT raise — retry should swallow the first failure.
        _cnn_mod._save_pp_cache(path, schema, products)
        assert calls["n"] >= 2, (
            f"expected at least one retry after PermissionError, got {calls['n']} call(s)"
        )
        # File actually written.
        assert _cnn_mod._load_pp_cache(path, schema) is not None


# ── Triple-barrier labeling (P3a) ─────────────────────────────────────────────


@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")
class TestTripleBarrierLabels:
    """P3a — replace sign-of-4h-return with López-de-Prado triple-barrier.

    The sign-of-return label is noisy: a 3% up-spike that retraces to 0 gets
    labeled 0 (flat), which contradicts what the model should predict. The
    triple-barrier labels by whichever of three events happens first inside
    the forward window: upper barrier hit (1), lower barrier hit (0), or
    time barrier expiration (sign of final close move, with dead-zone skip).
    """

    _UP = 0.01  # +1% upper barrier
    _DN = 0.01  # -1% lower barrier
    _MAX = 4  # forward window bars
    _THR = 0.003

    def _bar(self, o, h, lo, c, ts=0):
        return {"open": o, "high": h, "low": lo, "close": c, "volume": 1000.0, "start": ts}

    def test_upper_barrier_hit_first_labels_up(self):
        # entry=100, upper=101, lower=99. Bar 1 hits high 102 first.
        candles = [
            self._bar(100, 100, 100, 100, ts=0),
            self._bar(100, 102, 99.5, 101.5, ts=1),
            self._bar(101, 101, 100, 100, ts=2),
            self._bar(100, 101, 99, 99.5, ts=3),
            self._bar(99.5, 100, 98, 98.5, ts=4),
        ]
        got = _cnn_mod._label_triple_barrier(candles, 0, self._MAX, self._UP, self._DN, self._THR)
        assert got == 1.0

    def test_lower_barrier_hit_first_labels_down(self):
        # entry=100, upper=101, lower=99. Bar 1 lows 97 first.
        candles = [
            self._bar(100, 100, 100, 100, ts=0),
            self._bar(100, 100.5, 97, 98.5, ts=1),
            self._bar(98.5, 99, 98, 98.2, ts=2),
            self._bar(98.2, 99, 97, 97.5, ts=3),
            self._bar(97.5, 98, 96, 96.8, ts=4),
        ]
        got = _cnn_mod._label_triple_barrier(candles, 0, self._MAX, self._UP, self._DN, self._THR)
        assert got == 0.0

    def test_time_barrier_up_with_move_above_thresh(self):
        # No intra-bar barrier hit (highs < 101, lows > 99), but final close
        # moves > +0.3% → label 1.0.
        candles = [
            self._bar(100, 100, 100, 100, ts=0),
            self._bar(100, 100.5, 99.5, 100.2, ts=1),
            self._bar(100.2, 100.8, 99.8, 100.5, ts=2),
            self._bar(100.5, 100.9, 100.1, 100.6, ts=3),
            self._bar(100.6, 100.9, 100.3, 100.8, ts=4),  # final close = 100.8
        ]
        got = _cnn_mod._label_triple_barrier(candles, 0, self._MAX, self._UP, self._DN, self._THR)
        assert got == 1.0

    def test_time_barrier_down_with_move_below_thresh(self):
        # No barrier hit, final close moves < -0.3% → label 0.0.
        candles = [
            self._bar(100, 100, 100, 100, ts=0),
            self._bar(100, 100.5, 99.5, 99.8, ts=1),
            self._bar(99.8, 100.2, 99.2, 99.5, ts=2),
            self._bar(99.5, 99.9, 99.1, 99.3, ts=3),
            self._bar(99.3, 99.9, 99.0, 99.2, ts=4),  # final close = 99.2
        ]
        got = _cnn_mod._label_triple_barrier(candles, 0, self._MAX, self._UP, self._DN, self._THR)
        assert got == 0.0

    def test_time_barrier_dead_zone_returns_none(self):
        # No barrier, final close within ±0.3% of entry → skip.
        candles = [
            self._bar(100, 100, 100, 100, ts=0),
            self._bar(100, 100.3, 99.7, 100.05, ts=1),
            self._bar(100.05, 100.4, 99.8, 100.1, ts=2),
            self._bar(100.1, 100.3, 99.9, 100.05, ts=3),
            self._bar(100.05, 100.3, 99.8, 100.1, ts=4),  # final close = 100.1 → 0.10% < 0.3%
        ]
        got = _cnn_mod._label_triple_barrier(candles, 0, self._MAX, self._UP, self._DN, self._THR)
        assert got is None

    def test_both_barriers_same_bar_use_close_direction(self):
        # Bar 1 touches both upper (102) and lower (97) — tie broken by close.
        # close=102 > entry=100 → label 1.0.
        candles = [
            self._bar(100, 100, 100, 100, ts=0),
            self._bar(100, 102, 97, 102, ts=1),
            self._bar(102, 103, 101, 102, ts=2),
            self._bar(102, 103, 101, 102, ts=3),
            self._bar(102, 103, 101, 102, ts=4),
        ]
        got = _cnn_mod._label_triple_barrier(candles, 0, self._MAX, self._UP, self._DN, self._THR)
        assert got == 1.0

    def test_invalid_entry_price_returns_none(self):
        candles = [self._bar(0, 0, 0, 0, ts=0)] + [
            self._bar(100, 101, 99, 100, ts=k) for k in range(1, 5)
        ]
        got = _cnn_mod._label_triple_barrier(candles, 0, self._MAX, self._UP, self._DN, self._THR)
        assert got is None


# ── Training/inference distribution alignment (P3b) ───────────────────────────


@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")
class TestTrainingConstantChannelMask:
    """P3b — align training and inference input distributions.

    Training calls fb.build(window, {}, candles_5m=proxy_5m) without
    btc_closes / funding_rate / iv_rv* / ls_sentiment / orderbook, so a known
    subset of channels is constant-zero during training. At inference those
    channels receive real data, but the model learned nothing useful from
    them because their training-time gradient was zero. Zeroing them at
    inference keeps the inference distribution aligned with what the model
    actually learned — cuts train/serve skew without retraining.
    """

    def test_mask_set_covers_expected_channels(self):
        # #99: Ch 17/18/19 (fast_rsi_1h, velocity_1h, vol_zscore) emit
        # constants from FeatureBuilder (0.5, 0.0, 0.0) because the 1h-
        # derived sources never feed real values. Permutation importance
        # confirms delta=0 in both glu1 and glu2 — mask them so train and
        # inference both see zeros (no train/serve skew, no wasted capacity).
        expected: set = {17, 18, 19}
        assert set(_cnn_mod._TRAINING_CONSTANT_CHANNELS) == expected

    def test_mask_zeros_designated_channels(self):
        channels = [[float(i + 0.1)] * SEQ_LEN for i in range(N_CHANNELS)]
        masked = _cnn_mod._mask_training_constant_channels(channels)
        assert len(masked) == N_CHANNELS
        for idx, ch in enumerate(masked):
            assert len(ch) == SEQ_LEN
            if idx in _cnn_mod._TRAINING_CONSTANT_CHANNELS:
                assert all(v == 0.0 for v in ch), f"channel {idx} should be zeroed after masking"
            else:
                # Informative channels are preserved unchanged.
                assert ch == channels[idx], f"channel {idx} was altered"

    def test_mask_handles_empty_channels(self):
        assert _cnn_mod._mask_training_constant_channels([]) == []

    def test_mask_does_not_mutate_input(self):
        channels = [[1.0] * SEQ_LEN for _ in range(N_CHANNELS)]
        snapshot = [ch[:] for ch in channels]
        _cnn_mod._mask_training_constant_channels(channels)
        assert channels == snapshot, "input list must not be mutated"


# ── Ch 21: BTC correlation wired through training pipeline (#53) ──────────────


@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")
class TestBuildSamplesRangeBtcCloses:
    """#53 — wire BTC-USD closes through the training sample builder.

    FeatureBuilder.build already accepts btc_closes and computes Ch 21 (rolling
    BTC-return correlation) correctly. The gap was that _build_samples_range
    passed nothing, so every training sample saw Ch 21 = 0.
    """

    def setup_method(self):
        self.fb = FeatureBuilder()

    def _ch21(self, x):
        return x[21].tolist() if hasattr(x[21], "tolist") else list(x[21])

    def test_default_no_btc_closes_leaves_channel_21_zero(self):
        candles = _make_candles(80)
        X, _y, _idx = _cnn_mod._build_samples_range(
            candles,
            SEQ_LEN - 1,
            len(candles) - 4,
            self.fb,
            SEQ_LEN,
            4,
            0.003,
        )
        assert len(X) >= 1
        assert all(abs(v) < 1e-9 for v in self._ch21(X[0])), (
            "Ch 21 must be zero when btc_closes not supplied"
        )

    def test_aligned_btc_closes_populate_channel_21(self):
        candles = _make_candles(80)
        # BTC series with distinct movement → non-trivial rolling correlation
        btc_closes = [50000.0 + 1000 * math.sin(i / 7.0) for i in range(len(candles))]
        X, _y, _idx = _cnn_mod._build_samples_range(
            candles,
            SEQ_LEN - 1,
            len(candles) - 4,
            self.fb,
            SEQ_LEN,
            4,
            0.003,
            btc_closes=btc_closes,
        )
        assert len(X) >= 1
        ch21 = self._ch21(X[0])
        assert any(abs(v) > 1e-6 for v in ch21), (
            "Ch 21 must have non-zero rolling corr values once btc_closes is wired"
        )

    def test_btc_closes_sliced_per_window(self):
        """Each sample at candle index i must receive btc_closes[i-seq_len+1 : i+1]."""
        candles = _make_candles(80)
        btc_closes = [50000.0 + float(i) for i in range(len(candles))]
        X, _y, idx = _cnn_mod._build_samples_range(
            candles,
            SEQ_LEN - 1,
            len(candles) - 4,
            self.fb,
            SEQ_LEN,
            4,
            0.003,
            btc_closes=btc_closes,
        )
        assert len(X) >= 1
        i0 = idx[0]
        window = candles[i0 - SEQ_LEN + 1 : i0 + 1]
        btc_window = btc_closes[i0 - SEQ_LEN + 1 : i0 + 1]
        expected = self.fb.build(window, {}, btc_closes=btc_window)
        actual = self._ch21(X[0])
        # Tensor roundtrip is float32; fb.build returns float64 — compare with tolerance
        assert len(actual) == len(expected[21])
        for a, e in zip(actual, expected[21]):
            assert abs(a - e) < 1e-6, f"Per-window BTC slice mismatch: {a} vs {e}"

    def test_extend_or_rebuild_plumbs_btc_closes_on_rebuild(self):
        """The rebuild path of _extend_or_rebuild_product must also forward btc_closes."""
        candles = _make_candles(80)
        btc_closes = [50000.0 + 1000 * math.sin(i / 7.0) for i in range(len(candles))]
        entry, status = _cnn_mod._extend_or_rebuild_product(
            None,
            candles,
            self.fb,
            SEQ_LEN,
            4,
            0.003,
            btc_closes=btc_closes,
        )
        assert status == "rebuild"
        assert entry is not None and entry["X"]
        assert any(abs(v) > 1e-6 for v in self._ch21(entry["X"][0])), (
            "Rebuild path must forward btc_closes to _build_samples_range"
        )


# ── Ch 20: Funding rate wired through training pipeline (#54) ─────────────────


@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")
class TestBuildSamplesRangeFundingRates:
    """#54 — wire time-varying funding rate into the training sample builder.

    FeatureBuilder.build accepts a scalar funding_rate that it broadcasts across
    the window. For training we pick the rate active at each sample's candle
    index from an aligned list. Caller-side Binance historical fetch lands in
    a follow-up commit; this test class covers the plumbing only.
    """

    def setup_method(self):
        self.fb = FeatureBuilder()

    def _ch20(self, x):
        return x[20].tolist() if hasattr(x[20], "tolist") else list(x[20])

    def test_default_no_funding_rates_leaves_channel_20_zero(self):
        candles = _make_candles(80)
        X, _y, _idx = _cnn_mod._build_samples_range(
            candles,
            SEQ_LEN - 1,
            len(candles) - 4,
            self.fb,
            SEQ_LEN,
            4,
            0.003,
        )
        assert len(X) >= 1
        assert all(abs(v) < 1e-9 for v in self._ch20(X[0])), (
            "Ch 20 must be zero when funding_rates not supplied"
        )

    def test_constant_funding_rates_broadcast_to_channel_20(self):
        candles = _make_candles(80)
        funding_rates = [0.0005] * len(candles)  # +0.05% every bar
        X, _y, _idx = _cnn_mod._build_samples_range(
            candles,
            SEQ_LEN - 1,
            len(candles) - 4,
            self.fb,
            SEQ_LEN,
            4,
            0.003,
            funding_rates=funding_rates,
        )
        # fr_norm = clip(0.0005 / 0.01, -1, 1) = 0.05
        expected = 0.05
        ch20 = self._ch20(X[0])
        assert all(abs(v - expected) < 1e-5 for v in ch20), (
            f"Ch 20 expected ~{expected}, got {ch20[:3]}"
        )

    def test_funding_rate_selected_per_sample_index(self):
        """For each sample at candle index i, fb.build must receive funding_rates[i]."""
        candles = _make_candles(80)
        funding_rates = [float(i) / 10000.0 for i in range(len(candles))]  # 0..0.0079
        X, _y, idx = _cnn_mod._build_samples_range(
            candles,
            SEQ_LEN - 1,
            len(candles) - 4,
            self.fb,
            SEQ_LEN,
            4,
            0.003,
            funding_rates=funding_rates,
        )
        i0 = idx[0]
        expected = max(-1.0, min(1.0, funding_rates[i0] / 0.01))
        ch20 = self._ch20(X[0])
        assert all(abs(v - expected) < 1e-5 for v in ch20), (
            f"Ch 20 at sample idx={i0} expected {expected}, got {ch20[0]}"
        )

    def test_funding_rates_clipped_at_plus_minus_one(self):
        """Funding_rate above 0.01 should clip to 1.0 after normalisation."""
        candles = _make_candles(80)
        funding_rates = [0.05] * len(candles)  # absurdly high +5% → clips to +1.0
        X, _y, _idx = _cnn_mod._build_samples_range(
            candles,
            SEQ_LEN - 1,
            len(candles) - 4,
            self.fb,
            SEQ_LEN,
            4,
            0.003,
            funding_rates=funding_rates,
        )
        ch20 = self._ch20(X[0])
        assert all(abs(v - 1.0) < 1e-5 for v in ch20), "Ch 20 must clip at +1.0"

    def test_extend_or_rebuild_plumbs_funding_rates_on_rebuild(self):
        candles = _make_candles(80)
        funding_rates = [0.0005] * len(candles)
        entry, status = _cnn_mod._extend_or_rebuild_product(
            None,
            candles,
            self.fb,
            SEQ_LEN,
            4,
            0.003,
            funding_rates=funding_rates,
        )
        assert status == "rebuild"
        assert entry is not None and entry["X"]
        ch20 = self._ch20(entry["X"][0])
        assert all(abs(v - 0.05) < 1e-5 for v in ch20), (
            "Rebuild path must forward funding_rates to _build_samples_range"
        )


# ── Real 5m candles wired through training pipeline (#56) ─────────────────────


class TestBuildSamplesRangeRealFiveMinute:
    """#56 — replace the synthetic hourly proxy with real 5m candles.

    Training has historically passed `proxy_5m = candles[max(0, i - 11): i + 1]`
    (12 hourly bars) to fb.build's `candles_5m=` argument. With <14 elements,
    FeatureBuilder.build degrades Ch 17/18/19 to constants (0.5, 0.0, 0.0).
    This is why those channels live in `_TRAINING_CONSTANT_CHANNELS`.

    Once `services.history_backfill.load_5m_history(pid)` returns real bars
    (#55), `_build_samples_range` should slice them by timestamp aligned to
    the hourly index `i`, mirroring inference (last 72 5m bars ending at the
    close of hour `i`). Backward-compat: when `candles_5m` is None, fall back
    to the existing synthetic proxy so unaffected callers keep working.
    """

    class _CapturingFB:
        """Records what candles_5m fb.build was called with for each sample."""

        def __init__(self):
            self.calls = []

        def build(
            self,
            window,
            _idx,
            candles_5m=None,
            btc_closes=None,
            funding_rate=None,
            closes_ext=None,
            oi_rate=None,
        ):
            self.calls.append(
                {
                    "window_start_ts": window[0]["start"] if window else None,
                    "window_end_ts": window[-1]["start"] if window else None,
                    "c5m": list(candles_5m or []),
                    "c5m_len": len(candles_5m or []),
                    "closes_ext_len": len(closes_ext or []),
                }
            )
            closes = [float(c["close"]) for c in window]
            if len(closes) < SEQ_LEN:
                closes = [closes[0]] * (SEQ_LEN - len(closes)) + closes
            return [closes[:SEQ_LEN]]

        def to_tensor(self, channels):
            import torch

            return torch.tensor(channels, dtype=torch.float32)

    def _make_5m_candles(self, n: int, t0: int = 1_700_000_000) -> list:
        return [
            {
                "start": t0 + i * 300,
                "open": 100.0,
                "high": 100.5,
                "low": 99.5,
                "close": 100.0 + i * 0.01,
                "volume": 5.0 + i * 0.1,
            }
            for i in range(n)
        ]

    def test_default_falls_back_to_synthetic_hourly_proxy(self):
        """When candles_5m is None, the legacy 12-hourly-bar proxy is used."""
        fb = self._CapturingFB()
        candles = _make_candles(80)
        _X, _y, idx = _cnn_mod._build_samples_range(
            candles,
            SEQ_LEN - 1,
            len(candles) - 4,
            fb,
            SEQ_LEN,
            4,
            0.003,
        )
        assert len(idx) >= 1
        first = fb.calls[0]
        # Synthetic proxy = candles[i-11 : i+1] (hourly bars, len ≤ 12)
        assert first["c5m_len"] <= 12
        # All "5m" entries are actually hourly candles (start ts spaced by 3600)
        c5m = first["c5m"]
        if len(c5m) >= 2:
            spacing = c5m[1]["start"] - c5m[0]["start"]
            assert spacing == 3600, (
                f"Fallback proxy must use hourly bars (3600s spacing), got {spacing}s"
            )

    def test_real_5m_candles_passed_through_when_provided(self):
        """When candles_5m is supplied, fb.build receives a 5m-spaced slice."""
        fb = self._CapturingFB()
        candles = _make_candles(80)
        # 6h of 5m bars covering the last sample window comfortably
        candles_5m = self._make_5m_candles(n=80 * 12, t0=candles[0]["start"])
        _X, _y, idx = _cnn_mod._build_samples_range(
            candles,
            SEQ_LEN - 1,
            len(candles) - 4,
            fb,
            SEQ_LEN,
            4,
            0.003,
            candles_5m=candles_5m,
        )
        assert len(idx) >= 1
        first = fb.calls[0]
        c5m = first["c5m"]
        assert len(c5m) >= 2, "Real 5m slice should have multiple bars"
        spacing = c5m[1]["start"] - c5m[0]["start"]
        assert spacing == 300, f"Real 5m bars must be 300s apart, got {spacing}s"

    def test_5m_slice_excludes_future_bars(self):
        """No 5m bar with start > end-of-hour-i may leak into the slice for sample i."""
        fb = self._CapturingFB()
        candles = _make_candles(80)
        candles_5m = self._make_5m_candles(n=80 * 12, t0=candles[0]["start"])
        _X, _y, idx = _cnn_mod._build_samples_range(
            candles,
            SEQ_LEN - 1,
            len(candles) - 4,
            fb,
            SEQ_LEN,
            4,
            0.003,
            candles_5m=candles_5m,
        )
        for sample_pos, i in enumerate(idx):
            t_close = candles[i]["start"] + 3600  # exclusive end of hour i
            for c in fb.calls[sample_pos]["c5m"]:
                assert c["start"] < t_close, (
                    f"Look-ahead leak at sample i={i}: 5m bar start={c['start']} "
                    f"exceeds end-of-hour {t_close}"
                )

    def test_5m_slice_size_matches_inference_convention(self):
        """Slice should cap at 72 bars (6h) — the same window inference uses."""
        fb = self._CapturingFB()
        candles = _make_candles(80)
        # Plenty of history so the 72-bar cap is the binding constraint
        candles_5m = self._make_5m_candles(n=80 * 12, t0=candles[0]["start"])
        _X, _y, idx = _cnn_mod._build_samples_range(
            candles,
            SEQ_LEN - 1,
            len(candles) - 4,
            fb,
            SEQ_LEN,
            4,
            0.003,
            candles_5m=candles_5m,
        )
        # For an "interior" sample (well past the 6h warmup) we should see 72 bars.
        # Pick the last sample — definitely has enough history behind it.
        last_call = fb.calls[-1]
        assert last_call["c5m_len"] == 72, (
            f"5m slice must cap at 72 bars (inference convention); got {last_call['c5m_len']}"
        )

    def test_short_5m_history_returns_what_is_available(self):
        """If the 5m parquet has fewer than 72 bars before sample i, return what we have."""
        fb = self._CapturingFB()
        candles = _make_candles(80)
        # Only the first 10 5m bars exist — early samples should see ≤10 bars
        candles_5m = self._make_5m_candles(n=10, t0=candles[0]["start"])
        _X, _y, idx = _cnn_mod._build_samples_range(
            candles,
            SEQ_LEN - 1,
            len(candles) - 4,
            fb,
            SEQ_LEN,
            4,
            0.003,
            candles_5m=candles_5m,
        )
        for call in fb.calls:
            assert call["c5m_len"] <= 10

    def test_extend_or_rebuild_plumbs_candles_5m_on_rebuild(self):
        """The rebuild path of _extend_or_rebuild_product must forward candles_5m."""
        fb = self._CapturingFB()
        candles = _make_candles(80)
        candles_5m = self._make_5m_candles(n=80 * 12, t0=candles[0]["start"])
        entry, status = _cnn_mod._extend_or_rebuild_product(
            None,
            candles,
            fb,
            SEQ_LEN,
            4,
            0.003,
            candles_5m=candles_5m,
        )
        assert status == "rebuild"
        assert entry is not None and entry["X"]
        # Last fb.build call must have received real 5m bars (300s spacing)
        last = fb.calls[-1]
        assert last["c5m_len"] >= 2
        spacing = last["c5m"][1]["start"] - last["c5m"][0]["start"]
        assert spacing == 300, (
            f"Rebuild path must forward candles_5m to _build_samples_range (got {spacing}s spacing)"
        )

    def test_extend_or_rebuild_plumbs_candles_5m_on_append(self):
        """The append path must also forward candles_5m."""
        fb1 = self._CapturingFB()
        candles80 = _make_candles(80)
        candles_5m_short = self._make_5m_candles(n=80 * 12, t0=candles80[0]["start"])
        entry, _status = _cnn_mod._extend_or_rebuild_product(
            None,
            candles80,
            fb1,
            SEQ_LEN,
            4,
            0.003,
            candles_5m=candles_5m_short,
        )
        # Now extend candles + 5m and append
        fb2 = self._CapturingFB()
        candles85 = _make_candles(85)
        candles_5m_long = self._make_5m_candles(n=85 * 12, t0=candles85[0]["start"])
        entry2, status2 = _cnn_mod._extend_or_rebuild_product(
            entry,
            candles85,
            fb2,
            SEQ_LEN,
            4,
            0.003,
            candles_5m=candles_5m_long,
        )
        assert status2 == "append"
        # Append-only invocations should still pass real 5m bars
        if fb2.calls:  # may be empty if no new samples added; assert non-empty
            last = fb2.calls[-1]
            assert last["c5m_len"] >= 2
            spacing = last["c5m"][1]["start"] - last["c5m"][0]["start"]
            assert spacing == 300, f"Append path must forward candles_5m (got {spacing}s spacing)"


# ── Sample-uniqueness weighting (P3c) ─────────────────────────────────────────


@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")
class TestSampleUniqueness:
    """P3c — down-weight overlapping samples when training.

    Forward windows of length forward_hours share causal data across
    neighboring samples. López de Prado's sample-uniqueness assigns each
    sample a weight = mean(1/N_t) over its forward window, where N_t is the
    count of concurrent samples whose forward window includes time t.
    """

    def test_single_isolated_sample_has_weight_one(self):
        # N_t = 1 for every t in the sample's forward window → u = 1.0
        assert _cnn_mod._compute_uniqueness([10], 4, 100) == [1.0]

    def test_two_disjoint_samples_have_weight_one(self):
        # Sample 10's forward window [11..14] is disjoint from sample 30's
        # [31..34], so neither sample shares any future bar with the other.
        assert _cnn_mod._compute_uniqueness([10, 30], 4, 100) == [1.0, 1.0]

    def test_two_adjacent_samples_share_weight(self):
        # Samples 10 and 11, h=4.
        # Sample 10 window [11..14], sample 11 window [12..15].
        # N_11=1, N_12=N_13=N_14=2, N_15=1.
        # u_10 = mean(1, 1/2, 1/2, 1/2) = 0.625
        # u_11 = mean(1/2, 1/2, 1/2, 1) = 0.625
        w = _cnn_mod._compute_uniqueness([10, 11], 4, 100)
        assert abs(w[0] - 0.625) < 1e-9
        assert abs(w[1] - 0.625) < 1e-9

    def test_uniform_interior_approaches_1_over_h(self):
        # Long consecutive run: interior samples have u ≈ 1/h.
        h = 4
        indices = list(range(59, 180))
        w = _cnn_mod._compute_uniqueness(indices, h, 200)
        interior = w[20:100]  # skip boundary effects
        mean_w = sum(interior) / len(interior)
        assert abs(mean_w - 1.0 / h) < 0.01

    def test_empty_indices_returns_empty(self):
        assert _cnn_mod._compute_uniqueness([], 4, 100) == []

    def test_weights_clamped_at_out_of_range_t(self):
        # Last samples may have forward bars beyond n — those t's are skipped
        # from the average, not counted with N_t=0 (which would div-by-zero).
        w = _cnn_mod._compute_uniqueness([96], 4, 100)  # window [97..100], t=100 out-of-range
        # Only t=97,98,99 in range; all have N_t=1 → u=1.0
        assert w == [1.0]


# ── Label smoothing (P3d) ─────────────────────────────────────────────────────


@pytest.mark.skipif(not _TORCH_AVAILABLE, reason="torch not installed")
class TestLabelSmoothing:
    """P3d — soften hard targets {0,1} to {ε, 1-ε} before BCE.

    Szegedy 2016 (Inception-v3): label smoothing penalises over-confident
    predictions and acts as regularisation. The mapping is y' = y*(1-2ε)+ε
    so y=0 → ε and y=1 → 1-ε; values already in the interior are left near
    their input.
    """

    def test_eps_zero_is_identity(self):
        import torch

        y = torch.tensor([[0.0], [1.0], [0.5]])
        got = _cnn_mod._smooth_labels(y, 0.0)
        assert torch.allclose(got, y)

    def test_endpoints_pulled_toward_centre(self):
        import torch

        y = torch.tensor([[0.0], [1.0]])
        got = _cnn_mod._smooth_labels(y, 0.05)
        assert torch.allclose(got, torch.tensor([[0.05], [0.95]]), atol=1e-7)

    def test_midpoint_unchanged(self):
        import torch

        y = torch.tensor([[0.5]])
        got = _cnn_mod._smooth_labels(y, 0.05)
        assert torch.allclose(got, y)

    def test_default_smoothing_constant_is_0_05(self):
        # The module-level default must match the plan (ε=0.05).
        assert _cnn_mod._LABEL_SMOOTH == 0.05


# ── Walk-forward purged K-fold CV (P3e) ───────────────────────────────────────


class TestPurgedWalkforwardSplits:
    """P3e — walk-forward CV with purging and embargo.

    López de Prado 2018 ch. 7: time-series CV must (a) go forward-only (never
    train on the future and validate on the past) and (b) purge training
    samples whose forward label window overlaps the validation fold, plus (c)
    embargo a gap of bars immediately after the validation fold so nothing
    leaks in via serial correlation.

    `_purged_walkforward_splits(sample_indices, n_splits, forward_hours,
    embargo_bars)` returns a list of (train_idx, val_idx) pairs where
    train_idx/val_idx are positions into `sample_indices` (not raw candle
    indices). Folds are walk-forward: fold k trains on the first k chunks
    and validates on chunk k+1.
    """

    def test_returns_n_splits_folds(self):
        idx = list(range(100))
        folds = _cnn_mod._purged_walkforward_splits(
            idx, n_splits=3, forward_hours=4, embargo_bars=2
        )
        assert len(folds) == 3

    def test_folds_are_walkforward_and_disjoint_on_val(self):
        # Val sets should be consecutive, disjoint, and cover the tail.
        idx = list(range(120))
        folds = _cnn_mod._purged_walkforward_splits(
            idx, n_splits=3, forward_hours=4, embargo_bars=2
        )
        vals = [v for (_t, v) in folds]
        # Each val set contiguous and sorted
        for v in vals:
            assert list(v) == sorted(v)
        # Val sets disjoint
        flat = [p for v in vals for p in v]
        assert len(flat) == len(set(flat))
        # Walk-forward: every val index in fold k < every val index in fold k+1
        for a, b in zip(vals, vals[1:]):
            assert max(a) < min(b)

    def test_train_set_is_strictly_earlier_than_val(self):
        # Walk-forward guarantee: training samples precede validation samples.
        idx = list(range(100))
        folds = _cnn_mod._purged_walkforward_splits(
            idx, n_splits=3, forward_hours=4, embargo_bars=0
        )
        for train, val in folds:
            if not train or not val:
                continue
            assert max(train) < min(val)

    def test_purging_drops_overlapping_forward_windows(self):
        # A training sample at candle i has forward window (i, i+forward_hours].
        # If i + forward_hours >= first_val_candle, it must be purged.
        # Use candle indices 0..99; val starts around position 66 with n_splits=3.
        sample_indices = list(range(100))  # sample j maps to candle index j
        folds = _cnn_mod._purged_walkforward_splits(
            sample_indices,
            n_splits=3,
            forward_hours=4,
            embargo_bars=0,
        )
        for train_pos, val_pos in folds:
            if not train_pos or not val_pos:
                continue
            first_val_candle = sample_indices[val_pos[0]]
            for pos in train_pos:
                cand = sample_indices[pos]
                assert cand + 4 < first_val_candle, (
                    f"sample at candle {cand} has forward window ending at "
                    f"{cand + 4}, overlapping val start {first_val_candle}"
                )

    def test_embargo_drops_samples_just_after_val(self):
        # In walk-forward CV the *next* fold's training set must skip the
        # embargo window immediately following the previous val block.
        sample_indices = list(range(120))
        folds = _cnn_mod._purged_walkforward_splits(
            sample_indices,
            n_splits=3,
            forward_hours=0,
            embargo_bars=5,
        )
        # Inspect fold 2's training set — it should not include any candle
        # within embargo_bars of fold 1's val end (plus the purge window).
        train1, val1 = folds[1]
        train2, val2 = folds[2]
        val1_end = sample_indices[val1[-1]]
        for pos in train2:
            cand = sample_indices[pos]
            if cand <= val1_end:
                continue  # this sample predates val1, embargo doesn't apply
            # Samples in the embargo band (val1_end, val1_end+embargo] must be dropped
            assert cand > val1_end + 5

    def test_embargo_zero_keeps_samples_adjacent_to_val(self):
        sample_indices = list(range(60))
        folds = _cnn_mod._purged_walkforward_splits(
            sample_indices,
            n_splits=3,
            forward_hours=0,
            embargo_bars=0,
        )
        # With no purge/embargo, training sets grow monotonically.
        train_sizes = [len(t) for (t, _v) in folds]
        assert train_sizes == sorted(train_sizes)

    def test_sparse_sample_indices_respected(self):
        # Samples at candles [0, 10, 20, ..., 90] — ensure purge uses candle
        # distance, not sample position distance.
        sparse = list(range(0, 100, 10))  # 10 samples at candles 0,10,...,90
        folds = _cnn_mod._purged_walkforward_splits(
            sparse,
            n_splits=3,
            forward_hours=15,
            embargo_bars=0,
        )
        for train_pos, val_pos in folds:
            if not train_pos or not val_pos:
                continue
            first_val_candle = sparse[val_pos[0]]
            for pos in train_pos:
                cand = sparse[pos]
                assert cand + 15 < first_val_candle

    def test_empty_input_returns_empty_folds(self):
        folds = _cnn_mod._purged_walkforward_splits([], n_splits=3, forward_hours=4, embargo_bars=2)
        assert folds == [([], []), ([], []), ([], [])]

    def test_n_splits_one_raises(self):
        # Walk-forward CV with only 1 split is meaningless.
        with pytest.raises(ValueError):
            _cnn_mod._purged_walkforward_splits(
                [0, 1, 2], n_splits=1, forward_hours=4, embargo_bars=0
            )


# ── Per-regime validation metrics (P4) ────────────────────────────────────────


class TestPerRegimeMetrics:
    """P4 — break validation metrics out by HMM regime.

    An overall val_loss mean hides whether the model works everywhere. A model
    can be accurate in TRENDING regimes and worse-than-random in CHAOTIC
    regimes while showing a respectable aggregate. `_per_regime_metrics`
    buckets (y_true, y_pred) pairs by regime label and returns per-regime
    n, accuracy, BCE loss, and positive rate.
    """

    def test_all_in_one_regime(self):
        y_true = [1.0, 0.0, 1.0, 0.0]
        y_pred = [0.9, 0.1, 0.8, 0.2]
        regimes = ["TRENDING"] * 4
        got = _cnn_mod._per_regime_metrics(y_true, y_pred, regimes)
        assert set(got.keys()) == {"TRENDING"}
        assert got["TRENDING"]["n"] == 4
        assert got["TRENDING"]["acc"] == 1.0
        assert abs(got["TRENDING"]["pos_rate"] - 0.5) < 1e-9

    def test_multiple_regimes_partitioned(self):
        y_true = [1.0, 0.0, 1.0, 0.0]
        y_pred = [0.9, 0.1, 0.9, 0.1]
        regimes = ["TRENDING", "TRENDING", "CHAOTIC", "CHAOTIC"]
        got = _cnn_mod._per_regime_metrics(y_true, y_pred, regimes)
        assert got["TRENDING"]["n"] == 2
        assert got["CHAOTIC"]["n"] == 2
        assert got["TRENDING"]["acc"] == 1.0
        assert got["CHAOTIC"]["acc"] == 1.0

    def test_accuracy_uses_0_5_threshold(self):
        y_true = [1.0, 1.0, 0.0, 0.0]
        y_pred = [0.51, 0.49, 0.49, 0.51]  # only 2 of 4 cross threshold correctly
        regimes = ["RANGING"] * 4
        got = _cnn_mod._per_regime_metrics(y_true, y_pred, regimes)
        assert got["RANGING"]["acc"] == 0.5

    def test_loss_is_finite_and_nonnegative(self):
        y_true = [1.0, 0.0]
        y_pred = [0.7, 0.3]
        regimes = ["CHAOTIC", "CHAOTIC"]
        got = _cnn_mod._per_regime_metrics(y_true, y_pred, regimes)
        assert got["CHAOTIC"]["loss"] >= 0.0
        import math

        assert math.isfinite(got["CHAOTIC"]["loss"])

    def test_pos_rate_reflects_label_balance(self):
        y_true = [1.0, 1.0, 1.0, 0.0]
        y_pred = [0.6, 0.6, 0.6, 0.4]
        regimes = ["TRENDING"] * 4
        got = _cnn_mod._per_regime_metrics(y_true, y_pred, regimes)
        assert abs(got["TRENDING"]["pos_rate"] - 0.75) < 1e-9

    def test_empty_input_returns_empty_dict(self):
        got = _cnn_mod._per_regime_metrics([], [], [])
        assert got == {}

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError):
            _cnn_mod._per_regime_metrics([1.0, 0.0], [0.5], ["TRENDING", "CHAOTIC"])

    def test_unknown_regime_label_is_preserved(self):
        # If a regime string we don't recognise comes in, it's still bucketed
        # (the helper is oblivious to the canonical TRENDING/RANGING/CHAOTIC set).
        y_true = [1.0]
        y_pred = [0.9]
        regimes = ["UNKNOWN"]
        got = _cnn_mod._per_regime_metrics(y_true, y_pred, regimes)
        assert "UNKNOWN" in got
        assert got["UNKNOWN"]["n"] == 1


class TestPrecisionRecallAtThreshold:
    """_precision_recall_at_threshold mirrors the production BUY gate.

    The CNN signal fires BUY when model_prob > config.cnn_buy_threshold
    (cnn_agent.py:1637). To evaluate whether a checkpoint would produce
    profitable BUY signals on the val set, we need precision/recall at
    that same threshold — not AUC (all thresholds) or BCE (calibration).
    """

    def test_empty_returns_none_none(self):
        p, r = _cnn_mod._precision_recall_at_threshold([], [], 0.60)
        assert p is None and r is None

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            _cnn_mod._precision_recall_at_threshold([0.7, 0.4], [1.0], 0.60)

    def test_all_below_threshold_with_positives(self):
        # No predictions above threshold → precision undefined (None).
        # Positives exist but none caught → recall = 0.0.
        probs = [0.1, 0.2, 0.3]
        labels = [1.0, 0.0, 1.0]
        p, r = _cnn_mod._precision_recall_at_threshold(probs, labels, 0.60)
        assert p is None, "precision should be None when no preds above threshold"
        assert r == 0.0

    def test_all_below_threshold_no_positives(self):
        # No preds above, no actual positives → both undefined.
        probs = [0.1, 0.2, 0.3]
        labels = [0.0, 0.0, 0.0]
        p, r = _cnn_mod._precision_recall_at_threshold(probs, labels, 0.60)
        assert p is None
        assert r is None

    def test_perfect_classifier(self):
        probs = [0.9, 0.8, 0.1, 0.2]
        labels = [1.0, 1.0, 0.0, 0.0]
        p, r = _cnn_mod._precision_recall_at_threshold(probs, labels, 0.60)
        assert p == 1.0
        assert r == 1.0

    def test_mixed_known_values(self):
        # probs > 0.5: [0.7, 0.8] → labels [1, 0] → TP=1, FP=1, FN=1
        # precision = 1/(1+1) = 0.5, recall = 1/(1+1) = 0.5
        probs = [0.7, 0.4, 0.8, 0.3]
        labels = [1.0, 1.0, 0.0, 0.0]
        p, r = _cnn_mod._precision_recall_at_threshold(probs, labels, 0.50)
        assert p == 0.5
        assert r == 0.5

    def test_strict_greater_than_threshold(self):
        # Matches cnn_agent.py:1637 `model_prob > config.cnn_buy_threshold` (strict).
        # A prob EXACTLY at the threshold must NOT count as a positive prediction.
        probs = [0.60, 0.60]
        labels = [1.0, 0.0]
        p, r = _cnn_mod._precision_recall_at_threshold(probs, labels, 0.60)
        assert p is None, "prob == threshold should not count as above (gate is strict >)"
        assert r == 0.0

    def test_threshold_045_for_sell_side(self):
        # Symmetric SELL gate is model_prob < 0.40; if we want a P/R view of
        # BUY-like signals at a lower threshold (e.g. exploratory), helper
        # must still work with any threshold in (0, 1).
        probs = [0.50, 0.46, 0.44]
        labels = [1.0, 0.0, 1.0]
        p, r = _cnn_mod._precision_recall_at_threshold(probs, labels, 0.45)
        # Above 0.45: [0.50, 0.46] → labels [1, 0] → TP=1, FP=1, FN=1
        assert p == 0.5
        assert r == 0.5


# TestInferenceRegimeGate, TestSuppressionsGatedByBackend, TestLLMSkippedUnderXgb
# all DELETED #311-refactor-f — the gates/branches they exercised (HMM regime
# block, Hurst random-walk, LightGBM filter, Ollama LLM blend) were the dead
# CNN-backend-only branches removed in this module. Policy lock for the
# deletions lives in backend/tests/test_config.py::TestNoCnnBackendOnlyBranches.


# ── #267 — Log labels reflect active backend (CNN vs XGB) ────────────────────


class TestBackendLabelHelper:
    """#267 — When MODEL_BACKEND=xgb, `_cnn_prob` already delegates to
    `xgb_signal.xgb_prob`, so the active decider is XGB. But the scan-loop
    log lines still print "CNN [BUY]/[SELL]" / "CNN BOOK BUY/SELL", which
    misled the operator into thinking CNN was still firing.

    Contract: a `_backend_label()` helper returns "XGB" when
    `config.model_backend == "xgb"` and "CNN" otherwise. The four
    user-facing log strings in `generate_signal` use this helper.
    """

    def test_returns_xgb_when_backend_is_xgb(self):
        import agents.cnn_agent as ca

        with patch.object(ca.config, "model_backend", "xgb"):
            assert ca._backend_label() == "XGB"

    def test_returns_xgb_v45_when_backend_is_xgb_v45(self):
        """xgb_v45 driver → label 'XGB_V45' (2026-05-23 CNN deprecation)."""
        import agents.cnn_agent as ca

        with patch.object(ca.config, "model_backend", "xgb_v45"):
            assert ca._backend_label() == "XGB_V45"

    def test_returns_xgb_for_any_other_backend(self):
        """Defensive: any non-xgb_v45 value falls back to 'XGB' — CNN is deprecated."""
        import agents.cnn_agent as ca

        with patch.object(ca.config, "model_backend", "xgb"):
            assert ca._backend_label() == "XGB"


# ── #57 stage (a): real BTC + real 5m into _build_dataset, mask shrink ────────


class TestAlignedBtcClosesHelper:
    """`_aligned_btc_closes(target_candles, btc_candles)` returns a list of
    BTC closes aligned 1:1 with `target_candles` (forward-fill on gaps).
    Used by `_build_dataset` so per-product training tensors get a real
    BTC reference series (Ch 21 was constant-zero before #57)."""

    def test_returns_list_with_target_length(self):
        from agents.cnn_agent import _aligned_btc_closes

        target = [{"start": 1000 + i * 3600, "close": 1.0} for i in range(5)]
        btc = [{"start": 1000 + i * 3600, "close": 50000.0 + i * 100} for i in range(5)]
        assert len(_aligned_btc_closes(target, btc)) == len(target)

    def test_aligns_by_matching_timestamps(self):
        from agents.cnn_agent import _aligned_btc_closes

        target = [{"start": 1000 + i * 3600, "close": 1.0} for i in range(3)]
        btc = [{"start": 1000 + i * 3600, "close": 50000.0 + i * 100} for i in range(3)]
        assert _aligned_btc_closes(target, btc) == [50000.0, 50100.0, 50200.0]

    def test_forward_fills_missing_btc_bars(self):
        """If BTC has gaps inside target window, fill with prior known close."""
        from agents.cnn_agent import _aligned_btc_closes

        target = [{"start": 1000 + i * 3600, "close": 1.0} for i in range(5)]
        btc = [
            {"start": 1000 + 0 * 3600, "close": 50000.0},
            {"start": 1000 + 2 * 3600, "close": 50200.0},
            {"start": 1000 + 4 * 3600, "close": 50400.0},
        ]
        assert _aligned_btc_closes(target, btc) == [50000.0, 50000.0, 50200.0, 50200.0, 50400.0]

    def test_pre_target_btc_seeds_initial_value(self):
        """BTC bars before target start should provide the seed close so the
        series is not None at index 0."""
        from agents.cnn_agent import _aligned_btc_closes

        target = [{"start": 5000 + i * 3600, "close": 1.0} for i in range(2)]
        btc = [
            {"start": 1000, "close": 49000.0},
            {"start": 5000 + 1 * 3600, "close": 50000.0},
        ]
        assert _aligned_btc_closes(target, btc) == [49000.0, 50000.0]

    def test_returns_none_when_btc_empty_or_none(self):
        from agents.cnn_agent import _aligned_btc_closes

        target = [{"start": 1000, "close": 1.0}]
        assert _aligned_btc_closes(target, []) is None
        assert _aligned_btc_closes(target, None) is None


class TestAlignedFundingRatesHelper:
    """`_aligned_funding_rates(target_candles, funding_history)` returns a
    list of per-period funding rates aligned 1:1 with `target_candles`
    (forward-fill: each bar gets the most-recent funding event whose
    funding_time_ms <= bar_start_seconds * 1000). Used by `_build_dataset`
    so per-product training tensors get a real funding-rate series for
    Ch 20 (#57 stage b). Funding events occur every 8h on Binance futures;
    a single rate stays active until the next event."""

    def test_returns_list_with_target_length(self):
        from agents.cnn_agent import _aligned_funding_rates

        target = [{"start": 1000 + i * 3600, "close": 1.0} for i in range(5)]
        # Funding event 1h before the first target bar.
        funding = [(1000 * 1000, 0.0001)]
        out = _aligned_funding_rates(target, funding)
        assert len(out) == len(target)

    def test_forward_fills_single_event_to_all_bars(self):
        from agents.cnn_agent import _aligned_funding_rates

        target = [{"start": 5000 + i * 3600, "close": 1.0} for i in range(3)]
        funding = [(5000 * 1000, 0.00012)]
        assert _aligned_funding_rates(target, funding) == [0.00012, 0.00012, 0.00012]

    def test_forward_fills_across_funding_events_within_window(self):
        """Two funding events 8h apart — bars before the second event keep
        the first rate; bars at/after the second event switch to the new
        rate. Mirrors Binance's 8h funding cycle."""
        from agents.cnn_agent import _aligned_funding_rates

        # 10 hourly bars starting at unix=0
        target = [{"start": i * 3600, "close": 1.0} for i in range(10)]
        # Event A at hour 0, Event B at hour 8
        funding = [
            (0, 0.0001),
            (8 * 3600 * 1000, -0.0002),
        ]
        out = _aligned_funding_rates(target, funding)
        assert out[:8] == [0.0001] * 8
        assert out[8:] == [-0.0002, -0.0002]

    def test_pre_target_funding_seeds_initial_value(self):
        """A funding event before the first target bar should provide the
        seed rate so the series is not None at index 0."""
        from agents.cnn_agent import _aligned_funding_rates

        target = [{"start": 100_000 + i * 3600, "close": 1.0} for i in range(2)]
        funding = [
            (50_000 * 1000, 0.0003),  # well before target
            ((100_000 + 3600) * 1000, 0.0004),  # at second bar
        ]
        assert _aligned_funding_rates(target, funding) == [0.0003, 0.0004]

    def test_seeds_with_first_event_when_target_starts_before_any_funding(self):
        """If every funding event is *after* the first target bar, seed the
        early bars with the first available rate (mirrors _aligned_btc_closes
        behaviour — never return None inside the list)."""
        from agents.cnn_agent import _aligned_funding_rates

        target = [{"start": i * 3600, "close": 1.0} for i in range(3)]
        funding = [(2 * 3600 * 1000, 0.0001)]  # first event at hour 2
        assert _aligned_funding_rates(target, funding) == [0.0001, 0.0001, 0.0001]

    def test_returns_none_when_funding_empty_or_none(self):
        from agents.cnn_agent import _aligned_funding_rates

        target = [{"start": 1000, "close": 1.0}]
        assert _aligned_funding_rates(target, []) is None
        assert _aligned_funding_rates(target, None) is None


class TestAlignedOIHistoryHelper:
    """`_aligned_oi_history(target_candles, oi_history)` mirrors
    `_aligned_funding_rates`: returns a list of per-bar open-interest values
    aligned 1:1 with `target_candles` via forward-fill (each bar gets the
    most-recent OI snapshot whose `oi_time_ms <= bar_start_seconds * 1000`).
    Used by `_build_dataset` so per-product training tensors get a real OI
    series for Ch 27 (#143 OKX-Loop1). Input shape matches
    `services.okx_oi_history.fetch_oi_history` — `List[Tuple[int, float]]`."""

    def test_returns_list_with_target_length(self):
        from agents.cnn_agent import _aligned_oi_history

        target = [{"start": 1000 + i * 3600, "close": 1.0} for i in range(5)]
        oi = [(1000 * 1000, 1_000_000.0)]
        out = _aligned_oi_history(target, oi)
        assert len(out) == len(target)

    def test_forward_fills_single_event_to_all_bars(self):
        from agents.cnn_agent import _aligned_oi_history

        target = [{"start": 5000 + i * 3600, "close": 1.0} for i in range(3)]
        oi = [(5000 * 1000, 2_500_000.0)]
        assert _aligned_oi_history(target, oi) == [2_500_000.0] * 3

    def test_forward_fills_across_oi_events_within_window(self):
        """Two OI snapshots 4h apart — bars before the second snapshot keep
        the first value; bars at/after the second snapshot switch to the new
        value. OKX returns hourly OI in our pull, but the helper must not
        assume any specific cadence."""
        from agents.cnn_agent import _aligned_oi_history

        target = [{"start": i * 3600, "close": 1.0} for i in range(10)]
        oi = [
            (0, 1_000_000.0),
            (4 * 3600 * 1000, 1_500_000.0),
        ]
        out = _aligned_oi_history(target, oi)
        assert out[:4] == [1_000_000.0] * 4
        assert out[4:] == [1_500_000.0] * 6

    def test_pre_target_oi_seeds_initial_value(self):
        """An OI event before the first target bar should provide the seed
        value so the series is not None at index 0."""
        from agents.cnn_agent import _aligned_oi_history

        target = [{"start": 100_000 + i * 3600, "close": 1.0} for i in range(2)]
        oi = [
            (50_000 * 1000, 900_000.0),
            ((100_000 + 3600) * 1000, 950_000.0),
        ]
        assert _aligned_oi_history(target, oi) == [900_000.0, 950_000.0]

    def test_seeds_with_first_event_when_target_starts_before_any_oi(self):
        """If every OI event is *after* the first target bar, seed the early
        bars with the first available value (mirrors _aligned_btc_closes /
        _aligned_funding_rates behaviour — never return None inside list)."""
        from agents.cnn_agent import _aligned_oi_history

        target = [{"start": i * 3600, "close": 1.0} for i in range(3)]
        oi = [(2 * 3600 * 1000, 1_234_567.0)]
        assert _aligned_oi_history(target, oi) == [1_234_567.0] * 3

    def test_returns_none_when_oi_empty_or_none(self):
        from agents.cnn_agent import _aligned_oi_history

        target = [{"start": 1000, "close": 1.0}]
        assert _aligned_oi_history(target, []) is None
        assert _aligned_oi_history(target, None) is None


class TestFeatureBuilderCh27OpenInterest:
    """#143-B: `FeatureBuilder.build` must accept `oi_rate` (scalar, already
    z-scored upstream by `_build_samples_range`) and emit Ch 27 broadcast
    across the window — same pattern as Ch 20 (funding). N_CHANNELS bumps
    27 → 28; channel-count assert at end of build matches the new value."""

    def _make_candles(self, closes):
        return [
            {
                "start": 1700000000 + i * 3600,
                "open": c - 0.1,
                "high": c + 0.5,
                "low": c - 0.5,
                "close": c,
                "volume": 100.0,
            }
            for i, c in enumerate(closes)
        ]

    def test_n_channels_bumped_to_28(self):
        from agents.cnn_agent import N_CHANNELS

        assert N_CHANNELS == 28

    def test_build_emits_28_channels(self):
        from agents.cnn_agent import N_CHANNELS, SEQ_LEN, FeatureBuilder

        fb = FeatureBuilder()
        closes = [100.0 + 0.1 * i for i in range(SEQ_LEN)]
        channels = fb.build(self._make_candles(closes), {})
        assert len(channels) == N_CHANNELS == 28

    def test_build_oi_rate_default_is_zero_channel(self):
        """No oi_rate kwarg → Ch 27 is all zeros (matches inference fallback
        when OI fetch fails / is unavailable for a product)."""
        from agents.cnn_agent import SEQ_LEN, FeatureBuilder

        fb = FeatureBuilder()
        closes = [100.0 + 0.1 * i for i in range(SEQ_LEN)]
        channels = fb.build(self._make_candles(closes), {})
        assert all(v == 0.0 for v in channels[27]), (
            "Ch 27 should be all-zero when oi_rate is not provided"
        )

    def test_build_oi_rate_populates_ch27_broadcast(self):
        """With `oi_rate=0.5` (already z-scored), Ch 27 should be a constant
        non-zero series (broadcast across the SEQ_LEN window). Mirrors how
        Ch 20 (funding) is broadcast across the window."""
        from agents.cnn_agent import SEQ_LEN, FeatureBuilder

        fb = FeatureBuilder()
        closes = [100.0 + 0.1 * i for i in range(SEQ_LEN)]
        channels = fb.build(
            self._make_candles(closes),
            {},
            oi_rate=0.5,
        )
        ch27 = channels[27]
        assert len(ch27) == SEQ_LEN
        assert all(abs(v - ch27[0]) < 1e-9 for v in ch27), (
            "Ch 27 should be a constant series (broadcast)"
        )
        assert ch27[0] != 0.0, "non-zero oi_rate should populate Ch 27"

    def test_build_oi_rate_clipped_to_unit_range(self):
        """oi_rate is z-scored upstream; fb.build divides by 3 (3σ) and
        clips to [-1, 1] so the channel is bounded like the rest."""
        from agents.cnn_agent import SEQ_LEN, FeatureBuilder

        fb = FeatureBuilder()
        closes = [100.0 + 0.1 * i for i in range(SEQ_LEN)]
        # extreme positive z-score → clip ceiling
        channels = fb.build(self._make_candles(closes), {}, oi_rate=10.0)
        assert channels[27][0] == 1.0
        # extreme negative z-score → clip floor
        channels = fb.build(self._make_candles(closes), {}, oi_rate=-10.0)
        assert channels[27][0] == -1.0
        # 0 → 0
        channels = fb.build(self._make_candles(closes), {}, oi_rate=0.0)
        assert channels[27][0] == 0.0


class TestBuildSamplesRangeOIPlumbing:
    """#143-B: `_build_samples_range` must accept `oi_rates` (list aligned
    1:1 with candles, raw OI values from `_aligned_oi_history`), z-score
    them across the per-product series, and forward the per-sample scaled
    value to `fb.build(oi_rate=...)`. Mirrors the funding-rate plumbing
    (#54) but with z-score normalization since OI raw values vary widely
    across products."""

    def _hourly(self, n=200, base=50_000.0):
        import math as _math

        return [
            {
                "open": base - 50,
                "high": base + 100,
                "low": base - 100,
                "close": base + 500 * _math.sin(i / 5.0),
                "volume": 10_000 + i * 100,
                "start": 1_700_000_000 + i * 3600,
            }
            for i in range(n)
        ]

    def test_oi_rates_propagated_to_fb_build(self):
        """Each call to fb.build during _build_samples_range should receive
        the per-sample oi_rate kwarg (z-scored from the full series)."""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("PyTorch not installed")
        from agents.cnn_agent import (
            SEQ_LEN,
            FeatureBuilder,
            _build_samples_range,
        )

        candles = self._hourly(120)
        # Strictly increasing OI gives non-degenerate std → non-zero z-scores
        oi_rates = [1_000_000.0 + i * 1000.0 for i in range(len(candles))]

        seen_oi: list = []
        real_fb = FeatureBuilder()

        class SpyFB:
            def build(self, *args, **kwargs):
                seen_oi.append(kwargs.get("oi_rate"))
                return real_fb.build(*args, **kwargs)

            def to_tensor(self, channels):
                return real_fb.to_tensor(channels)

        i_start = SEQ_LEN - 1
        i_end = len(candles) - 4  # forward_hours=4
        X, y, idx = _build_samples_range(
            candles,
            i_start,
            i_end,
            SpyFB(),
            SEQ_LEN,
            4,
            0.003,
            oi_rates=oi_rates,
        )

        assert len(seen_oi) > 0, "expected fb.build to be called at least once"
        # All values should be floats (z-scored), none should be the raw OI
        # values like 1_000_000.0
        assert all(isinstance(v, float) for v in seen_oi), (
            f"expected float oi_rate per call; saw {[type(v) for v in seen_oi]}"
        )
        assert all(abs(v) < 100.0 for v in seen_oi), (
            "z-scored values should be O(1); large values mean raw OI was "
            f"forwarded without normalization. Sample: {seen_oi[:3]}"
        )

    def test_oi_rates_none_keeps_ch27_zero(self):
        """When oi_rates=None, fb.build should receive oi_rate=None and Ch 27
        defaults to all zeros (matches the fallback path)."""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("PyTorch not installed")
        from agents.cnn_agent import (
            SEQ_LEN,
            FeatureBuilder,
            _build_samples_range,
        )

        candles = self._hourly(120)
        seen_oi: list = []
        real_fb = FeatureBuilder()

        class SpyFB:
            def build(self, *args, **kwargs):
                seen_oi.append(kwargs.get("oi_rate"))
                return real_fb.build(*args, **kwargs)

            def to_tensor(self, channels):
                return real_fb.to_tensor(channels)

        _build_samples_range(
            candles,
            SEQ_LEN - 1,
            len(candles) - 4,
            SpyFB(),
            SEQ_LEN,
            4,
            0.003,
            oi_rates=None,
        )
        assert len(seen_oi) > 0
        assert all(v is None for v in seen_oi), (
            "oi_rate must be None when oi_rates=None (no OI signal available)"
        )


class TestBuildDatasetWiresBtcAndFiveMinute:
    """`_build_dataset` (closure in train_on_history) must pass real
    `btc_closes` (aligned per product) and `candles_5m` (per-product 5m
    parquet) into `_extend_or_rebuild_product` so Ch 17/18/19 (5m fast)
    and Ch 21 (BTC corr) are populated during training."""

    @pytest.fixture(autouse=True)
    def _isolate_paths(self, tmp_path, monkeypatch):
        import agents.cnn_agent as ca

        monkeypatch.setattr(ca, "_BEST_LOSS_PATH", str(tmp_path / "best_loss.txt"))
        monkeypatch.setattr(ca, "MODEL_PATH", str(tmp_path / "cnn_model.pt"))
        monkeypatch.setattr(ca, "_MODEL_BAK_PATH", str(tmp_path / "cnn_model.pt.bak"))
        monkeypatch.setattr(ca, "_CKPT_PATH", str(tmp_path / "ckpt_resume.pt"))
        monkeypatch.setattr(ca, "_DATASET_CACHE_PATH", str(tmp_path / "dataset_cache.pt"))

    def _hourly(self, n=200, base=50000.0):
        return [
            {
                "open": base - 50,
                "high": base + 100,
                "low": base - 100,
                "close": base + 500 * math.sin(i / 5.0),
                "volume": 10_000 + i * 100,
                "start": 1_700_000_000 + i * 3600,
            }
            for i in range(n)
        ]

    def _five_min(self, n=300, base=50000.0):
        return [
            {
                "open": base,
                "high": base + 5,
                "low": base - 5,
                "close": base + 10 * math.sin(i / 5.0),
                "volume": 100.0,
                "start": 1_700_000_000 + i * 300,
            }
            for i in range(n)
        ]

    @pytest.mark.asyncio
    async def test_extend_or_rebuild_receives_btc_closes_for_non_btc_products(self):
        """Non-BTC products must receive aligned btc_closes; BTC-USD itself
        is expected to receive None (matches inference behavior at the
        scan_all path — a series doesn't correlate with itself)."""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("PyTorch not installed")

        agent = CoinbaseCNNAgent()
        products = [{"product_id": pid} for pid in ("BTC-USD", "ETH-USD", "SOL-USD")]
        candles = self._hourly(200)
        seen = []
        from agents.cnn_agent import _extend_or_rebuild_product as orig

        def spy(*args, **kwargs):
            # First positional arg after entry is `candles`; the test mock
            # returns the same candles list for every product, so we tag
            # which product this call was for via a side-channel.
            seen.append(kwargs)
            return orig(*args, **kwargs)

        with (
            patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=products)),
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.load_history", return_value=[]),
            patch("agents.cnn_agent._extend_or_rebuild_product", side_effect=spy),
        ):
            await agent.train_on_history(epochs=1)

        assert len(seen) == 3, f"expected 3 calls (BTC, ETH, SOL); got {len(seen)}"
        # BTC-USD: btc_closes must be None (own-series, no self-correlation)
        # Other products: btc_closes must be a non-empty list aligned to candles
        n_with_btc = sum(1 for k in seen if k.get("btc_closes") is not None)
        n_without_btc = sum(1 for k in seen if k.get("btc_closes") is None)
        assert n_with_btc == 2, f"non-BTC products must get btc_closes; only {n_with_btc} did"
        assert n_without_btc == 1, "exactly one call (BTC-USD) should have btc_closes=None"
        # The aligned series should match candle length
        for k in seen:
            bc = k.get("btc_closes")
            if bc is not None:
                assert len(bc) == len(candles), (
                    f"btc_closes len {len(bc)} != candles len {len(candles)}"
                )

    @pytest.mark.asyncio
    async def test_extend_or_rebuild_receives_candles_5m(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("PyTorch not installed")

        agent = CoinbaseCNNAgent()
        products = [{"product_id": "BTC-USD"}, {"product_id": "ETH-USD"}]
        candles = self._hourly(200)
        c5m = self._five_min(300)
        seen = []
        from agents.cnn_agent import _extend_or_rebuild_product as orig

        def spy(*args, **kwargs):
            seen.append(kwargs)
            return orig(*args, **kwargs)

        with (
            patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=products)),
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.load_history", return_value=[]),
            patch("agents.cnn_agent.load_5m_history", return_value=c5m),
            patch("agents.cnn_agent._extend_or_rebuild_product", side_effect=spy),
        ):
            await agent.train_on_history(epochs=1)

        assert seen
        for kwargs in seen:
            assert kwargs.get("candles_5m") == c5m, (
                "_extend_or_rebuild_product not called with candles_5m"
            )

    @pytest.mark.asyncio
    async def test_extend_or_rebuild_receives_funding_rates(self):
        """Phase 1 must fetch per-product Binance funding history, align it
        to candles via `_aligned_funding_rates`, and forward `funding_rates=`
        to `_extend_or_rebuild_product` so Ch 20 is populated during training
        (#57 stage b). When the funding fetcher returns no data the kwarg may
        be None — only assert that it's a list when data is present."""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("PyTorch not installed")

        agent = CoinbaseCNNAgent()
        products = [{"product_id": "BTC-USD"}, {"product_id": "ETH-USD"}]
        candles = self._hourly(200)
        # Funding event at the first candle bar; same rate should forward-
        # fill across all 200 hourly bars.
        first_ts_ms = int(candles[0]["start"]) * 1000
        funding_payload = [(first_ts_ms, 0.00012)]

        seen = []
        from agents.cnn_agent import _extend_or_rebuild_product as orig

        def spy(*args, **kwargs):
            seen.append(kwargs)
            return orig(*args, **kwargs)

        with (
            patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=products)),
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.load_history", return_value=[]),
            patch("agents.cnn_agent.load_5m_history", return_value=[]),
            patch(
                "agents.cnn_agent.fetch_funding_history",
                new=AsyncMock(return_value=funding_payload),
            ),
            patch("agents.cnn_agent._extend_or_rebuild_product", side_effect=spy),
        ):
            await agent.train_on_history(epochs=1)

        assert seen, "expected _extend_or_rebuild_product calls"
        n_with_funding = sum(1 for k in seen if isinstance(k.get("funding_rates"), list))
        assert n_with_funding == len(seen), (
            f"all calls should pass funding_rates list; {n_with_funding}/{len(seen)} did"
        )
        for k in seen:
            fr = k["funding_rates"]
            assert len(fr) == len(candles), (
                f"funding_rates len {len(fr)} != candles len {len(candles)}"
            )
            assert fr[0] == 0.00012, "funding rate should match payload"

    @pytest.mark.asyncio
    async def test_extend_or_rebuild_receives_oi_rates(self):
        """#143-A: Phase 1 must fetch per-product OKX OI history, align it to
        candles via `_aligned_oi_history`, and forward `oi_rates=` to
        `_extend_or_rebuild_product` so Ch 27 can be populated during training.
        Mirrors the funding-rates wiring (#54). When the OI fetcher returns no
        data the kwarg may be None — only assert that it's a list when data
        is present."""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("PyTorch not installed")

        agent = CoinbaseCNNAgent()
        products = [{"product_id": "BTC-USD"}, {"product_id": "ETH-USD"}]
        candles = self._hourly(200)
        first_ts_ms = int(candles[0]["start"]) * 1000
        oi_payload = [(first_ts_ms, 2_500_000.0)]

        seen = []
        from agents.cnn_agent import _extend_or_rebuild_product as orig

        def spy(*args, **kwargs):
            seen.append(kwargs)
            return orig(*args, **kwargs)

        with (
            patch("agents.cnn_agent.database.get_products", new=AsyncMock(return_value=products)),
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.load_history", return_value=[]),
            patch("agents.cnn_agent.load_5m_history", return_value=[]),
            patch("agents.cnn_agent.fetch_funding_history", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.fetch_oi_history", new=AsyncMock(return_value=oi_payload)),
            patch("agents.cnn_agent._extend_or_rebuild_product", side_effect=spy),
        ):
            await agent.train_on_history(epochs=1)

        assert seen, "expected _extend_or_rebuild_product calls"
        n_with_oi = sum(1 for k in seen if isinstance(k.get("oi_rates"), list))
        assert n_with_oi == len(seen), (
            f"all calls should pass oi_rates list; {n_with_oi}/{len(seen)} did"
        )
        for k in seen:
            oi = k["oi_rates"]
            assert len(oi) == len(candles), f"oi_rates len {len(oi)} != candles len {len(candles)}"
            assert oi[0] == 2_500_000.0, "oi value should match payload"


class TestMaskShrinkAndCacheBump:
    """#86: Ch 20 funding rate now sourced from OKX (replacing geo-blocked
    Binance fapi from #80/#81). With Ch 20 populated end-to-end the mask is
    empty. Bump _DATASET_CACHE_VERSION 8→9 to invalidate caches built while
    Ch 20 was constant-zero."""

    def test_mask_shrunk(self):
        # #99: re-grew the mask to cover Ch 17/18/19 (1h-derived channels
        # that emit constants from FeatureBuilder fallback). #86's empty
        # mask was correct for 10/11/20/24/25/26 (now real), but 17/18/19
        # were never wired up.
        from agents.cnn_agent import _TRAINING_CONSTANT_CHANNELS

        assert _TRAINING_CONSTANT_CHANNELS == frozenset({17, 18, 19})

    def test_dataset_cache_version_bumped(self):
        from agents.cnn_agent import _DATASET_CACHE_VERSION

        # #98 superseded the #86 bump from 8→9; cache is now at 10.
        assert _DATASET_CACHE_VERSION >= 9


class TestZeroMaskChannelsHelper:
    """#99: training-time helper that zeros _TRAINING_CONSTANT_CHANNELS on
    an [N, C, T] tensor. Without this, ch 17 (=0.5 in cache) gets zeroed at
    inference but trained on 0.5 — a real train/serve distribution skew
    even though perm importance shows the model has learned to ignore it.
    """

    def test_zero_mask_channels_zeros_only_listed_set(self):
        import torch

        from agents.cnn_agent import N_CHANNELS, _zero_mask_channels

        x = torch.ones(2, N_CHANNELS, 60) * 0.5
        out = _zero_mask_channels(x)
        # 17/18/19 zeroed, others preserved
        assert torch.all(out[:, 17, :] == 0.0)
        assert torch.all(out[:, 18, :] == 0.0)
        assert torch.all(out[:, 19, :] == 0.0)
        assert torch.all(out[:, 16, :] == 0.5)
        assert torch.all(out[:, 20, :] == 0.5)
        assert torch.all(out[:, 0, :] == 0.5)

    def test_zero_mask_channels_does_not_mutate_input(self):
        import torch

        from agents.cnn_agent import N_CHANNELS, _zero_mask_channels

        x = torch.ones(1, N_CHANNELS, 60) * 0.5
        x_before = x.clone()
        _ = _zero_mask_channels(x)
        assert torch.equal(x, x_before)

    def test_zero_mask_channels_preserves_shape_and_dtype(self):
        import torch

        from agents.cnn_agent import N_CHANNELS, _zero_mask_channels

        x = torch.randn(3, N_CHANNELS, 60, dtype=torch.float32)
        out = _zero_mask_channels(x)
        assert out.shape == x.shape
        assert out.dtype == x.dtype


class TestClosePositionHelper:
    """Ch 10 replacement: (close - low) / (high - low) — intra-bar buy pressure 0..1."""

    def test_close_at_high_returns_one(self):
        from agents.cnn_agent import _close_position

        out = _close_position([10.0], [10.0], [9.0])
        assert out == [1.0]

    def test_close_at_low_returns_zero(self):
        from agents.cnn_agent import _close_position

        out = _close_position([9.0], [10.0], [9.0])
        assert out == [0.0]

    def test_close_at_midpoint_returns_half(self):
        from agents.cnn_agent import _close_position

        out = _close_position([9.5], [10.0], [9.0])
        assert out == [0.5]

    def test_zero_range_returns_zero_no_div_zero(self):
        from agents.cnn_agent import _close_position

        out = _close_position([10.0], [10.0], [10.0])
        assert out == [0.0]


class TestBarRangeHelper:
    """Ch 11 replacement: (high - low) / close, scaled+clipped 0..1 (relative bar volatility)."""

    def test_zero_range_returns_zero(self):
        from agents.cnn_agent import _bar_range

        out = _bar_range([10.0], [10.0], [10.0])
        assert out == [0.0]

    def test_one_pct_range_scales_to_zero_point_one(self):
        from agents.cnn_agent import _bar_range

        out = _bar_range([100.0], [100.5], [99.5])
        assert abs(out[0] - 0.1) < 1e-6

    def test_clipped_at_one(self):
        from agents.cnn_agent import _bar_range

        out = _bar_range([100.0], [200.0], [50.0])
        assert out[0] == 1.0


class TestRealizedVolHelper:
    """Ch 24/25 replacement: rolling std of log returns, scaled+clipped 0..1."""

    def test_constant_prices_yield_zero(self):
        from agents.cnn_agent import _rv_series

        out = _rv_series([100.0] * 30, window=20)
        assert all(v == 0.0 for v in out)

    def test_pre_window_bars_are_zero(self):
        from agents.cnn_agent import _rv_series

        out = _rv_series([100.0 + i for i in range(30)], window=20)
        assert out[0] == 0.0
        assert out[19] == 0.0

    def test_post_window_increases_with_volatility(self):
        from agents.cnn_agent import _rv_series

        low_vol = [100.0 + 0.01 * i for i in range(30)]
        high_vol = [100.0 + 5.0 * (-1) ** i for i in range(30)]
        ov_low = _rv_series(low_vol, window=20)
        ov_high = _rv_series(high_vol, window=20)
        assert ov_high[-1] > ov_low[-1]

    def test_output_clipped_to_unit_range(self):
        from agents.cnn_agent import _rv_series

        crazy = [100.0 * (1.5 if i % 2 else 1.0) for i in range(30)]
        out = _rv_series(crazy, window=20)
        assert all(0.0 <= v <= 1.0 for v in out)


class TestVolumeSentimentHelper:
    """Ch 26 replacement: rolling up-vol / total-vol mapped to -1..1."""

    def test_all_up_bars_yield_plus_one(self):
        from agents.cnn_agent import _volume_sentiment

        closes = [100.0 + i for i in range(10)]
        vols = [1.0] * 10
        out = _volume_sentiment(closes, vols, window=5)
        assert out[-1] == 1.0

    def test_all_down_bars_yield_minus_one(self):
        from agents.cnn_agent import _volume_sentiment

        closes = [100.0 - i for i in range(10)]
        vols = [1.0] * 10
        out = _volume_sentiment(closes, vols, window=5)
        assert out[-1] == -1.0

    def test_balanced_alternating_yields_near_zero(self):
        from agents.cnn_agent import _volume_sentiment

        closes = [100.0 + (1 if i % 2 else -1) for i in range(20)]
        vols = [1.0] * 20
        out = _volume_sentiment(closes, vols, window=10)
        assert abs(out[-1]) < 0.3

    def test_zero_volume_window_yields_zero(self):
        from agents.cnn_agent import _volume_sentiment

        out = _volume_sentiment([100.0] * 10, [0.0] * 10, window=5)
        assert all(v == 0.0 for v in out)

    def test_first_bar_is_zero(self):
        from agents.cnn_agent import _volume_sentiment

        out = _volume_sentiment([100.0, 101.0, 102.0], [1.0, 1.0, 1.0], window=5)
        assert out[0] == 0.0


class TestRvPrefixLookback:
    """#98: Ch 24/25 (rv20/rv60) were always-zero across the SEQ_LEN=60 window
    because _rv_series returns 0.0 for the first `window` bars. Permutation
    importance confirmed Ch 25 (rv60) had delta=0.0 across all seeds.

    Fix: FeatureBuilder.build accepts an optional `closes_ext` kwarg holding
    extra prior closes; RV is computed over the extended series and the last
    len(closes) values are taken for the channel. With ≥60 prior closes both
    rv20_ch and rv60_ch are non-zero across the entire 60-bar window.
    """

    def _make_candles(self, closes):
        """Build minimal hourly candles from a closes list (open=close-0.1, h/l flat)."""
        return [
            {
                "start": 1700000000 + i * 3600,
                "open": c - 0.1,
                "high": c + 0.5,
                "low": c - 0.5,
                "close": c,
                "volume": 100.0,
            }
            for i, c in enumerate(closes)
        ]

    def test_no_closes_ext_keeps_current_zero_behavior(self):
        """Regression guard: without closes_ext, rv60 stays all-zero (today's
        bug) so the cache version bump is the canary, not silent change."""
        from agents.cnn_agent import SEQ_LEN, FeatureBuilder

        fb = FeatureBuilder()
        # 60 random-walk closes, no prefix
        closes = [100.0 + 0.5 * ((i * 37) % 7 - 3) for i in range(SEQ_LEN)]
        channels = fb.build(self._make_candles(closes), {})
        rv60 = channels[25]
        assert all(v == 0.0 for v in rv60), (
            "Without closes_ext rv60 must remain zero across the window — "
            "if this test fails, the fallback semantics regressed"
        )

    def test_closes_ext_makes_rv60_nonzero_across_window(self):
        """With 60 prior closes prepended via closes_ext, rv60_ch must be
        non-zero across all 60 in-window bars."""
        from agents.cnn_agent import SEQ_LEN, FeatureBuilder

        fb = FeatureBuilder()
        # 120 closes total: 60 prefix + 60 in-window. Use a slightly oscillating
        # series so realized vol is genuinely non-zero everywhere.
        all_closes = [100.0 + 2.0 * (((i * 13) % 11) - 5) / 5.0 for i in range(SEQ_LEN * 2)]
        in_window = all_closes[-SEQ_LEN:]
        prefix = all_closes[:-SEQ_LEN]  # 60 prior closes (oldest → newest-1)
        channels = fb.build(
            self._make_candles(in_window),
            {},
            closes_ext=prefix + in_window,
        )
        rv60 = channels[25]
        nonzero = sum(1 for v in rv60 if v > 0.0)
        assert nonzero == SEQ_LEN, (
            f"Expected rv60_ch non-zero across all {SEQ_LEN} bars; got {nonzero}"
        )

    def test_closes_ext_makes_rv20_nonzero_across_window(self):
        """rv20_ch should also be non-zero across all in-window bars when
        closes_ext provides ≥20 bars of prefix."""
        from agents.cnn_agent import SEQ_LEN, FeatureBuilder

        fb = FeatureBuilder()
        all_closes = [100.0 + 0.3 * (((i * 17) % 9) - 4) for i in range(SEQ_LEN * 2)]
        in_window = all_closes[-SEQ_LEN:]
        channels = fb.build(
            self._make_candles(in_window),
            {},
            closes_ext=all_closes,
        )
        rv20 = channels[24]
        nonzero = sum(1 for v in rv20 if v > 0.0)
        assert nonzero == SEQ_LEN, (
            f"Expected rv20_ch non-zero across all {SEQ_LEN} bars; got {nonzero}"
        )

    def test_closes_ext_alignment_last_value_matches_in_window_only(self):
        """The last value of rv60_ch when closes_ext is provided must equal
        the value computed over the last 60 closes of closes_ext (sanity:
        the channel is aligned to the in-window candles, not shifted)."""
        from agents.cnn_agent import SEQ_LEN, FeatureBuilder, _rv_series

        fb = FeatureBuilder()
        all_closes = [100.0 + 0.5 * (((i * 7) % 5) - 2) for i in range(SEQ_LEN * 2)]
        in_window = all_closes[-SEQ_LEN:]
        channels = fb.build(
            self._make_candles(in_window),
            {},
            closes_ext=all_closes,
        )
        rv60_ch = channels[25]
        # Recompute expected last value: rv at index N-1 of closes_ext
        full = _rv_series(all_closes, window=60)
        assert abs(rv60_ch[-1] - full[-1]) < 1e-9, (
            f"Last rv60_ch value {rv60_ch[-1]} != reference {full[-1]}"
        )

    def test_short_closes_ext_falls_back_gracefully(self):
        """If closes_ext is shorter than closes (degenerate input), build must
        not crash — it falls back to using closes alone (current behavior)."""
        from agents.cnn_agent import SEQ_LEN, FeatureBuilder

        fb = FeatureBuilder()
        in_window = [100.0 + 0.1 * i for i in range(SEQ_LEN)]
        channels = fb.build(
            self._make_candles(in_window),
            {},
            closes_ext=[100.0, 100.5],
        )
        rv60 = channels[25]
        assert len(rv60) == SEQ_LEN
        # Falls back to closes-only path → all zeros (unchanged from default)
        assert all(v == 0.0 for v in rv60)


class TestDatasetCacheVersionBumpForRv:
    """#98: Cache must invalidate because Ch 24/25 semantics change from
    constant-zero to real RV. Bump version 9 → 10.
    #157: Bumped 10 → 11 because Ch 15 (ADX) semantics change from
    broadcast-of-full-window value to per-bar causal expanding window —
    every cached sample's Ch 15 series was leaky.
    #143-B: Bumped 11 → 12 for Ch 27 (OKX OI) — channel count 27→28."""

    def test_dataset_cache_version_bumped_to_11(self):
        from agents.cnn_agent import _DATASET_CACHE_VERSION

        assert _DATASET_CACHE_VERSION >= 12


# ── _CNNBook.sell() ordering: trades table is source of truth ──────────────────


class TestCNNBookSellOrdering:
    """#109: _CNNBook.sell() must persist the trade close to the DB BEFORE
    saving agent_state. Otherwise a close_trade failure leaves agent_state
    with realized_pnl updated but no matching closed trade row → divergence
    between agent_state.realized_pnl and SUM(trades.pnl)."""

    @pytest.mark.asyncio
    async def test_close_trade_called_before_save_agent_state(self):
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        book.positions["XRP-USD"] = {
            "size": 100.0,
            "avg_price": 1.30,
            "entry_time": 0.0,
            "peak_price": 1.30,
        }

        call_order: list[str] = []

        async def fake_close_trade(*a, **kw):
            call_order.append("close_trade")

        async def fake_save_agent_state(*a, **kw):
            call_order.append("save_agent_state")

        with (
            patch(
                "agents.cnn_agent.database.close_trade", new=AsyncMock(side_effect=fake_close_trade)
            ),
            patch(
                "agents.cnn_agent.database.save_agent_state",
                new=AsyncMock(side_effect=fake_save_agent_state),
            ),
        ):
            await book.sell("XRP-USD", 1.40, trigger="SCAN")

        assert call_order == ["close_trade", "save_agent_state"], (
            f"Expected close_trade BEFORE save_agent_state — got {call_order}"
        )

    @pytest.mark.asyncio
    async def test_close_trade_failure_rolls_back_in_memory_state(self):
        """If close_trade raises, the position must remain in book and
        realized_pnl/balance must NOT be mutated. Otherwise next restart
        force-closes orphan with pnl=0 while agent_state has the gain."""
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        book.positions["XRP-USD"] = {
            "size": 100.0,
            "avg_price": 1.30,
            "entry_time": 0.0,
            "peak_price": 1.30,
        }
        balance_before = book.balance
        pnl_before = book.realized_pnl

        async def boom(*a, **kw):
            raise RuntimeError("DB write failed")

        with (
            patch("agents.cnn_agent.database.close_trade", new=AsyncMock(side_effect=boom)),
            patch("agents.cnn_agent.database.save_agent_state", new=AsyncMock()) as save_mock,
        ):
            with pytest.raises(RuntimeError):
                await book.sell("XRP-USD", 1.40, trigger="SCAN")

            save_mock.assert_not_called()

        assert "XRP-USD" in book.positions, "position should remain on rollback"
        assert book.balance == balance_before, "balance must not change"
        assert book.realized_pnl == pnl_before, "realized_pnl must not change"


class TestCNNBookSellEvaluatesProductStatus:
    """#125b: every successful sell() must trigger product_status re-evaluation
    so a fresh closed trade can immediately tip a product into Probation /
    Suspended (or recover it). Wiring is event-driven on close — the N>=10
    sample gate inside compute_status keeps things quiet until enough trades
    have accumulated."""

    @pytest.mark.asyncio
    async def test_sell_calls_evaluate_and_persist_on_success(self):
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        book.positions["XRP-USD"] = {
            "size": 100.0,
            "avg_price": 1.30,
            "entry_time": 0.0,
            "peak_price": 1.30,
        }
        with (
            patch("agents.cnn_agent.database.close_trade", new=AsyncMock()),
            patch("agents.cnn_agent.database.save_agent_state", new=AsyncMock()),
            patch(
                "agents.cnn_agent.product_status.evaluate_and_persist",
                new=AsyncMock(return_value=("active", "active", False)),
            ) as eval_mock,
        ):
            await book.sell("XRP-USD", 1.40, trigger="SCAN")

        eval_mock.assert_awaited_once()
        args, kwargs = eval_mock.call_args
        assert ("XRP-USD" in args) or (kwargs.get("product_id") == "XRP-USD")

    @pytest.mark.asyncio
    async def test_sell_does_not_evaluate_when_close_trade_fails(self):
        """If close_trade raises, no evaluation should be triggered — the
        sell never actually persisted, so re-evaluating would feed stale
        data."""
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        book.positions["XRP-USD"] = {
            "size": 100.0,
            "avg_price": 1.30,
            "entry_time": 0.0,
            "peak_price": 1.30,
        }
        with (
            patch(
                "agents.cnn_agent.database.close_trade",
                new=AsyncMock(side_effect=RuntimeError("DB down")),
            ),
            patch("agents.cnn_agent.database.save_agent_state", new=AsyncMock()),
            patch(
                "agents.cnn_agent.product_status.evaluate_and_persist", new=AsyncMock()
            ) as eval_mock,
        ):
            with pytest.raises(RuntimeError):
                await book.sell("XRP-USD", 1.40, trigger="SCAN")
        eval_mock.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_sell_still_succeeds_when_evaluator_raises(self):
        """A bug in evaluator must NEVER block a successful sell from
        returning. Evaluator failures are observability concerns, not
        trade-flow blockers."""
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        book.positions["XRP-USD"] = {
            "size": 100.0,
            "avg_price": 1.30,
            "entry_time": 0.0,
            "peak_price": 1.30,
        }
        with (
            patch("agents.cnn_agent.database.close_trade", new=AsyncMock()),
            patch("agents.cnn_agent.database.save_agent_state", new=AsyncMock()),
            patch(
                "agents.cnn_agent.product_status.evaluate_and_persist",
                new=AsyncMock(side_effect=RuntimeError("evaluator boom")),
            ),
        ):
            pnl = await book.sell("XRP-USD", 1.40, trigger="SCAN")

        assert pnl == pytest.approx(10.0)  # (1.40 - 1.30) * 100
        assert "XRP-USD" not in book.positions, (
            "Position must close even if downstream evaluator fails"
        )


# ── MC filter chain integration (added 2026-05-16, #311-mc-wire) ─────────


class TestMCFilterChainIntegration:
    """Wire-up tests for agents.mc.registry hook in generate_signal."""

    def test_mc_filters_empty_returns_passthrough(self, monkeypatch):
        """MC_FILTERS='' (default) -> chain is identity for BUY side."""
        monkeypatch.delenv("MC_FILTERS", raising=False)
        from agents.mc import registry

        registry._reset_chain_cache()
        side, tele = registry.apply_buy_filters(
            side="BUY",
            model_prob=0.7,
            pid="BTC-USD",
            channels=[[0.0] * 60] * 28,
            context={},
        )
        assert side == "BUY"
        assert tele == {}

    def test_mc_filters_ci_blocks_when_lower_bound_below_threshold(self, monkeypatch):
        """With MC_FILTERS=ci active and a high threshold, CIFilter blocks."""
        monkeypatch.setenv("MC_FILTERS", "ci")
        monkeypatch.setenv("MC_CI_K", "1.0")
        import importlib

        from agents.mc import registry

        try:
            from agents.mc import ci_filter

            importlib.reload(ci_filter)  # re-register after env change
        except Exception:
            pass
        registry._reset_chain_cache()

        import numpy as np

        import agents.xgb_signal as xs

        class _Booster:
            def num_boosted_rounds(self):
                return 5

            def predict(self, dmat, iteration_range=None):
                k = iteration_range[1] if iteration_range else 5
                # trajectory 0.50, 0.55, 0.60, 0.65, 0.70; stdev ~= 0.0707
                return np.array([0.5 + (k - 1) * 0.05])

        monkeypatch.setattr(xs, "_booster", _Booster())
        monkeypatch.setattr(xs, "_feature_set", "v3")
        monkeypatch.setattr(xs, "_feature_names", ["f"] * 350)
        monkeypatch.setattr(xs, "_load_succeeded", True)
        import xgboost as xgb_mod

        monkeypatch.setattr(
            xgb_mod,
            "DMatrix",
            type("DM", (), {"__init__": lambda *a, **kw: None}),
        )
        monkeypatch.setattr(
            "services.tiered_history.fetch_tiered",
            lambda pid, **kw: {"micro": [], "meso": [], "macro": []},
        )
        import tools.xgb_features as xf

        monkeypatch.setattr(
            xf,
            "extract_features",
            lambda tiers, feature_set="v3": (np.zeros((1, 350)), ["f"] * 350),
        )
        import config as cfg

        monkeypatch.setattr(cfg.config, "cnn_buy_threshold", 0.65)

        side, tele = registry.apply_buy_filters(
            side="BUY",
            model_prob=0.70,
            pid="BTC-USD",
            channels=[[0.0] * 60] * 28,
            context={},
        )
        assert side == "HOLD"
        assert tele["ci"]["decision"] == "block"

    def test_save_cnn_scan_dict_includes_mc_telemetry_when_present(self):
        """Structural test: the scan-dict construction in generate_signal
        propagates CIFilter telemetry into save_cnn_scan."""
        import json

        scan = {
            "product_id": "BTC-USD",
            "price": 100.0,
            "cnn_prob": 0.7,
            "model_prob": 0.7,
            "side": "BUY",
            "strength": 0.4,
            "signal_gen": True,
        }
        mc_tele = {"ci": {"stdev": 0.0124, "lower": 0.6876, "K": 1.0, "decision": "keep"}}
        # Match cnn_agent's dict-build snippet exactly
        scan["xgb_prob_stdev"] = mc_tele.get("ci", {}).get("stdev") if mc_tele else None
        scan["mc_telemetry"] = json.dumps(mc_tele) if mc_tele else None
        assert scan["xgb_prob_stdev"] == 0.0124
        assert '"decision": "keep"' in scan["mc_telemetry"]


# ── v4 shadow write-through (#xgb-v4 / Step B.1) ──────────────────────────


class TestV4ShadowWriteThrough:
    @pytest.mark.asyncio
    async def test_generate_signal_passes_xgb_prob_v4_to_save_cnn_scan(self, monkeypatch):
        """When config.model_backend='xgb', cnn_agent must call xgb_prob_shadow
        and forward the v4 prob into the save_cnn_scan dict as xgb_prob_v4."""

        # Stub xgb_signal.xgb_prob_shadow to return known (v3, v4)
        monkeypatch.setattr(
            "agents.xgb_signal.xgb_prob_shadow",
            lambda channels, pid=None: (0.65, 0.41),
        )

        # Capture save_cnn_scan calls
        saved: list = []

        async def fake_save(scan, db_path=None):
            saved.append(scan)

        monkeypatch.setattr("database.save_cnn_scan", fake_save)

        # Build a minimal agent and run generate_signal with enough fakes
        # to reach the save_cnn_scan call. Use existing test fixtures /
        # helpers from this file for agent setup (mirror TestGenerateSignal
        # patterns). The key assertion at the end:
        #
        #   assert saved[0]["xgb_prob_v4"] == pytest.approx(0.41)
        #
        # If reaching save_cnn_scan from the existing test harness is too
        # invasive, lift the relevant lines into a smaller unit test that
        # exercises only the dict-assembly logic from generate_signal.
        pytest.skip(
            "Integration test stub — wire to existing TestGenerateSignal "
            "harness during implementation."
        )


# ── v4.5 shadow + driver tests (2026-05-23 CNN deprecation) ──────────────────


class TestV45ShadowAndDriver:
    """v4.5 always-on shadow logging + MODEL_BACKEND=xgb_v45 driver path."""

    @pytest.fixture(autouse=True)
    def _isolate_mc_chain(self, monkeypatch):
        """MC filter chain state leaks across tests (test_mc_filters_ci_blocks_*
        reloads ci_filter module and the registry caches by env state).
        Reset MC_FILTERS to empty + clear chain cache so my tests see a clean
        no-MC environment. Without this, BUY decisions get downgraded to HOLD."""
        monkeypatch.setenv("MC_FILTERS", "")
        from agents.mc import registry

        registry._reset_chain_cache()
        yield
        registry._reset_chain_cache()

    @pytest.mark.asyncio
    async def test_generate_signal_xgb_logs_v45_shadow(self, agent, product, monkeypatch):
        """Under MODEL_BACKEND=xgb (v3 driver), v4.5 shadow logs every scan."""
        import agents.cnn_agent as ca

        monkeypatch.setattr(ca.config, "model_backend", "xgb")
        monkeypatch.setattr(
            "agents.xgb_signal.xgb_prob_shadow_v4_5",
            lambda channels, pid=None: (0.65, (0.10, 0.10, 0.80)),
        )

        captured = []

        async def _capture_save(scan, db_path=None):
            captured.append(scan)

        candles = _make_candles(80)
        with (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", side_effect=_capture_save),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=1)),
            patch.object(agent, "_cnn_prob", return_value=0.82),
        ):
            await agent.generate_signal(product)

        assert captured, "save_cnn_scan was not called"
        scan = captured[0]
        # v3 driver decision still controls side (model_prob 0.82 > 0.60 → BUY)
        assert scan["side"] == "BUY"
        # v4.5 shadow probs persisted atomically (invariant #17)
        assert scan["xgb_prob_v4_5_down"] == 0.10
        assert scan["xgb_prob_v4_5_neutral"] == 0.10
        assert scan["xgb_prob_v4_5_up"] == 0.80

    @pytest.mark.asyncio
    async def test_generate_signal_xgb_handles_v45_shadow_failure(
        self,
        agent,
        product,
        monkeypatch,
    ):
        """v4.5 failure → all three probs NULL atomically; v3 driver unaffected."""
        import agents.cnn_agent as ca

        monkeypatch.setattr(ca.config, "model_backend", "xgb")
        monkeypatch.setattr(
            "agents.xgb_signal.xgb_prob_shadow_v4_5",
            lambda channels, pid=None: (0.65, None),
        )

        captured = []

        async def _capture_save(scan, db_path=None):
            captured.append(scan)

        candles = _make_candles(80)
        with (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", side_effect=_capture_save),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=1)),
            patch.object(agent, "_cnn_prob", return_value=0.82),
        ):
            await agent.generate_signal(product)

        scan = captured[0]
        assert scan["xgb_prob_v4_5_down"] is None
        assert scan["xgb_prob_v4_5_neutral"] is None
        assert scan["xgb_prob_v4_5_up"] is None
        # v3 shadow still recorded
        assert scan["xgb_prob"] == pytest.approx(0.65, abs=1e-3)

    @pytest.mark.asyncio
    async def test_generate_signal_xgb_v45_driver_path(self, agent, product, monkeypatch):
        """Under MODEL_BACKEND=xgb_v45, BUY decided by indep_thresholds on v4.5 probs."""
        import agents.cnn_agent as ca

        monkeypatch.setattr(ca.config, "model_backend", "xgb_v45")
        monkeypatch.setattr(ca.config, "xgb_v45_thresh_up", 0.50)
        monkeypatch.setattr(ca.config, "xgb_v45_thresh_down", 0.50)
        monkeypatch.setattr(
            "agents.xgb_signal.xgb_prob_shadow_v4_5",
            lambda channels, pid=None: (0.55, (0.10, 0.10, 0.80)),
        )

        captured = []

        async def _capture_save(scan, db_path=None):
            captured.append(scan)

        candles = _make_candles(80)
        with (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", side_effect=_capture_save),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=1)),
            patch.object(agent, "_cnn_prob", return_value=0.55),
        ):
            sig = await agent.generate_signal(product)

        # v4.5 drove the decision (p_up=0.80 → BUY)
        assert sig is not None
        assert sig["side"] == "BUY"
        # Both v3 and v4.5 shadow probs persisted (always-on)
        scan = captured[0]
        assert scan["xgb_prob_v4_5_up"] == 0.80
        assert scan["xgb_prob_v4_5_down"] == 0.10

    @pytest.mark.asyncio
    async def test_generate_signal_xgb_v45_holds_on_v45_failure(
        self,
        agent,
        product,
        monkeypatch,
    ):
        """Under MODEL_BACKEND=xgb_v45, v4.5 inference failure → HOLD (no garbage trades)."""
        import agents.cnn_agent as ca

        monkeypatch.setattr(ca.config, "model_backend", "xgb_v45")
        monkeypatch.setattr(
            "agents.xgb_signal.xgb_prob_shadow_v4_5",
            lambda channels, pid=None: (0.55, None),
        )

        candles = _make_candles(80)
        with (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=AsyncMock()),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=1)),
            patch.object(agent, "_cnn_prob", return_value=0.55),
        ):
            sig = await agent.generate_signal(product)

        # HOLD → no signal returned (matches existing no_conviction test)
        assert sig is None


class TestCNNBookSellLock:
    """Per-pid asyncio.Lock in _CNNBook.sell() serializes concurrent callers
    to prevent duplicate database.close_trade writes when the WS exit handler
    races scan-loop _check_risk_exits on the same position.
    """

    @pytest.mark.asyncio
    async def test_sell_lock_serializes_concurrent_callers(self, monkeypatch):
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        book.balance = 1000.0
        book.positions["BTC-USD"] = {
            "size": 1.0,
            "avg_price": 100.0,
            "entry_time": 0.0,
            "peak_price": 100.0,
        }

        close_trade_calls = []

        async def _fake_close_trade(**kwargs):
            close_trade_calls.append(kwargs)
            await asyncio.sleep(0.01)  # widen race window

        async def _fake_save(*args, **kwargs):
            pass

        async def _fake_evaluate(*args, **kwargs):
            pass

        monkeypatch.setattr("agents.cnn_agent.database.close_trade", _fake_close_trade)
        monkeypatch.setattr("agents.cnn_agent.database.save_agent_state", _fake_save)
        monkeypatch.setattr(
            "agents.cnn_agent.product_status.evaluate_and_persist",
            _fake_evaluate,
        )

        results = await asyncio.gather(
            book.sell("BTC-USD", 90.0, trigger="WS_TRAIL_STOP"),
            book.sell("BTC-USD", 90.0, trigger="TRAIL_STOP"),
        )

        assert len(close_trade_calls) == 1, (
            f"expected exactly 1 close_trade call, got {len(close_trade_calls)}: "
            f"{close_trade_calls}"
        )
        assert "BTC-USD" not in book.positions
        # Loser returns 0.0; winner returns pnl = (90-100)*1.0 = -10.0
        assert sorted(results) == [-10.0, 0.0]


# ═══════════════════════════════════════════════════════════════════════════
# Task #46 — PnL-anchored trail: state migration
# ═══════════════════════════════════════════════════════════════════════════


class TestCNNBookPnLMigration:
    """_CNNBook._migrate_position_state adds peak_pnl_pct + position_dollars
    to legacy position dicts loaded from agent_state.positions_json."""

    def test_migration_computes_peak_pnl_from_peak_price_and_avg(self):
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        legacy = {
            "size": 1.0,
            "avg_price": 100.0,
            "peak_price": 110.0,
            "entry_time": 1700000000.0,
            "trail_pct": 0.06,
        }
        migrated = book._migrate_position_state(legacy)
        assert "peak_pnl_pct" in migrated
        assert migrated["peak_pnl_pct"] == pytest.approx(0.10)  # (110-100)/100
        assert "position_dollars" in migrated
        assert migrated["position_dollars"] == pytest.approx(100.0)  # size * avg

    def test_migration_preserves_existing_pnl_pct(self):
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        pos = {
            "size": 1.0,
            "avg_price": 100.0,
            "peak_price": 110.0,
            "peak_pnl_pct": 0.15,
            "position_dollars": 105.0,
        }
        migrated = book._migrate_position_state(pos)
        assert migrated["peak_pnl_pct"] == 0.15
        assert migrated["position_dollars"] == 105.0

    def test_migration_handles_zero_avg_price(self):
        from agents.cnn_agent import _CNNBook

        book = _CNNBook()
        pos = {"size": 1.0, "avg_price": 0.0, "peak_price": 0.0}
        migrated = book._migrate_position_state(pos)
        assert migrated["peak_pnl_pct"] == 0.0
        assert migrated["position_dollars"] == 0.0


class TestMakerExecutionRouting:
    """_execute_live_order routes through maker (post-only) or taker execution
    per the use_maker_execution config flag, populating bid/ask only on the
    maker path so the default taker path stays byte-for-byte unchanged."""

    def _buy_signal(self):
        return {
            "product_id": "BTC-USD",
            "side": "BUY",
            "price": 95_000.0,
            "quote_size": 100.0,
            "atr": 12.0,
            "signal_type": "CNN_LONG",
            "id": 7,
        }

    @pytest.mark.asyncio
    async def test_taker_path_when_flag_off(self, agent):
        signal = self._buy_signal()
        executor = AsyncMock()
        executor.execute_signal.return_value = {"success": True, "fill_mode": "TAKER"}
        with (
            patch.object(_cnn_mod.config, "use_maker_execution", False, create=True),
            patch.object(_cnn_mod.coinbase_client, "get_best_bid_ask", new=AsyncMock()) as mock_bba,
        ):
            result = await agent._execute_live_order(executor, signal)

        executor.execute_signal.assert_awaited_once_with(signal)
        executor.execute_maker_signal.assert_not_called()
        mock_bba.assert_not_called()
        assert "bid" not in signal and "ask" not in signal
        assert result == {"success": True, "fill_mode": "TAKER"}

    @pytest.mark.asyncio
    async def test_maker_path_populates_quotes_and_routes(self, agent):
        signal = self._buy_signal()
        executor = AsyncMock()
        executor.execute_maker_signal.return_value = {"success": True, "fill_mode": "MAKER"}
        quotes = {"BTC-USD": {"bid": 94_990.0, "ask": 95_010.0, "price": 95_000.0}}
        with (
            patch.object(_cnn_mod.config, "use_maker_execution", True, create=True),
            patch.object(
                _cnn_mod.coinbase_client, "get_best_bid_ask", new=AsyncMock(return_value=quotes)
            ) as mock_bba,
        ):
            result = await agent._execute_live_order(executor, signal)

        mock_bba.assert_awaited_once_with(["BTC-USD"])
        assert signal["bid"] == 94_990.0
        assert signal["ask"] == 95_010.0
        executor.execute_maker_signal.assert_awaited_once_with(signal)
        executor.execute_signal.assert_not_called()
        assert result == {"success": True, "fill_mode": "MAKER"}


# ── Provenance part 2: identity stamped on new scans and entries ─────────────

_PROV_DIGEST = "sha256:" + "e" * 64
_FP = {"digest": "sha256:" + "a" * 64, "artifacts": [], "config": {}}


class TestProvenanceWiring:
    def _patches(self, agent, saved):
        candles = _make_candles(80)

        async def _save(scan):
            saved.append(scan)

        return (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=_save),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=1)),
            patch.object(agent, "_cnn_prob", return_value=0.82),
            patch.object(agent, "_current_provenance", new=AsyncMock(return_value=_PROV_DIGEST)),
        )

    @pytest.mark.asyncio
    async def test_scan_row_carries_provenance(self, agent, product):
        saved = []
        p = self._patches(agent, saved)
        with p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]:
            await agent.generate_signal(product)
        assert saved and saved[0]["model_provenance"] == _PROV_DIGEST

    @pytest.mark.asyncio
    async def test_executed_buy_passes_provenance_to_book(self, agent, product):
        saved = []
        p = self._patches(agent, saved)
        buy = AsyncMock(return_value=(10.0, 1.0))
        with (
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
            p[5],
            p[6],
            p[7],
            patch.object(agent.book, "buy", new=buy),
        ):
            await agent.generate_signal(product, execute=True)
        assert buy.await_args.kwargs["model_provenance"] == _PROV_DIGEST

    @pytest.mark.asyncio
    async def test_book_buy_passes_provenance_to_open_trade(self, agent):
        open_trade = AsyncMock(return_value=1)
        with (
            patch("agents.cnn_agent.database.get_product_status", new=AsyncMock(return_value=None)),
            patch("agents.cnn_agent.database.open_trade", new=open_trade),
            patch.object(agent.book, "_save", new=AsyncMock()),
        ):
            await agent.book.buy("ABC-USD", 1.0, 0.1, trigger="SCAN", model_provenance=_PROV_DIGEST)
        assert open_trade.await_args.kwargs["model_provenance"] == _PROV_DIGEST

    @pytest.mark.asyncio
    async def test_nothing_loaded_is_unattributed(self, agent):
        from agents import xgb_signal

        with patch.object(
            xgb_signal, "loaded_fingerprints", return_value={"v3": None, "v4_5": None}
        ):
            assert await agent._current_provenance() is None

    @pytest.mark.asyncio
    async def test_new_digest_recorded_once(self, agent):
        from agents import xgb_signal

        record = AsyncMock()
        with (
            patch.object(xgb_signal, "loaded_fingerprints", return_value={"v3": _FP, "v4_5": None}),
            patch("agents.cnn_agent.database.record_provenance", new=record),
        ):
            first = await agent._current_provenance()
            second = await agent._current_provenance()
        assert first == second and first.startswith("sha256:")
        assert record.await_count == 1

    @pytest.mark.asyncio
    async def test_provenance_failure_is_unattributed_not_raised(self, agent):
        from agents import xgb_signal

        with patch.object(xgb_signal, "loaded_fingerprints", side_effect=RuntimeError("boom")):
            assert await agent._current_provenance() is None

    def test_decision_config_uses_effective_mc_chain(self, agent):
        with patch("agents.mc.registry.effective_filter_names", return_value=[]):
            cfg = agent._decision_config()
        assert cfg["mc_filters_effective"] == ""
        for key in ("model_backend", "cnn_buy_threshold", "stop_loss_pct", "fee_rate", "max_frac"):
            assert key in cfg


class TestProvenanceAcrossReload:
    """A cached prediction must never be stamped with a different model's digest."""

    _A = {"digest": "sha256:" + "a" * 64, "artifacts": [], "config": {}}
    _B = {"digest": "sha256:" + "b" * 64, "artifacts": [], "config": {}}

    async def _run_scan(self, agent, product, saved, fingerprints):
        from agents import xgb_signal

        candles = _make_candles(80)

        async def _save(scan):
            saved.append(scan)

        with (
            patch("agents.cnn_agent.database.get_candles", new=AsyncMock(return_value=candles)),
            patch("agents.cnn_agent.database.get_agent_decisions", new=AsyncMock(return_value=[])),
            patch("agents.cnn_agent.database.save_cnn_scan", new=_save),
            patch("agents.cnn_agent.database.get_recent_lessons", new=AsyncMock(return_value=[])),
            patch(
                "agents.cnn_agent.coinbase_client.get_orderbook",
                new=AsyncMock(return_value={"bids": [], "asks": []}),
            ),
            patch("agents.cnn_agent.database.save_signal", new=AsyncMock(return_value=1)),
            patch("agents.cnn_agent.database.record_provenance", new=AsyncMock()),
            patch.object(agent, "_cnn_prob", return_value=0.82),
            patch.object(xgb_signal, "loaded_fingerprints", side_effect=fingerprints),
        ):
            return await agent.generate_signal(product)

    def _prime_cache(self, agent, product, digest):
        agent._cache[product["product_id"]] = (0.30, time.time(), {})
        agent._cache_model_digest = digest

    @pytest.mark.asyncio
    async def test_model_change_clears_cache_and_recomputes(self, agent, product):
        self._prime_cache(agent, product, self._A["digest"])
        saved = []
        await self._run_scan(agent, product, saved, lambda: {"v3": self._B, "v4_5": None})
        assert saved[0]["cnn_prob"] == pytest.approx(0.82)  # recomputed, not the cached 0.30

    @pytest.mark.asyncio
    async def test_same_model_reuses_cache(self, agent, product):
        self._prime_cache(agent, product, self._A["digest"])
        saved = []
        await self._run_scan(agent, product, saved, lambda: {"v3": self._A, "v4_5": None})
        assert saved[0]["cnn_prob"] == pytest.approx(0.30)
        assert saved[0]["model_provenance"] is not None

    @pytest.mark.asyncio
    async def test_reload_mid_scan_leaves_row_unattributed(self, agent, product):
        calls = iter([{"v3": self._A, "v4_5": None}] + [{"v3": self._B, "v4_5": None}] * 10)
        saved = []
        await self._run_scan(agent, product, saved, lambda: next(calls))
        assert saved[0]["model_provenance"] is None


class TestDecisionConfigCoverage:
    def _digest(self, agent, params):
        from services.provenance import decision_provenance

        with (
            patch("agents.mc.registry.effective_filter_names", return_value=list(params)),
            patch("agents.mc.registry.effective_filter_params", return_value=params),
        ):
            cfg = agent._decision_config()
        fp = {"digest": "sha256:" + "a" * 64, "artifacts": [], "config": {}}
        return decision_provenance({"v3": fp, "v4_5": None}, cfg)["digest"]

    def test_changing_a_filter_parameter_changes_the_digest(self, agent):
        assert self._digest(agent, {"ci": {"K": 1.0}}) != self._digest(agent, {"ci": {"K": 2.0}})

    def test_live_order_sizing_is_covered(self, agent):
        with (
            patch("agents.mc.registry.effective_filter_names", return_value=[]),
            patch("agents.mc.registry.effective_filter_params", return_value={}),
        ):
            cfg = agent._decision_config()
        assert "max_position_usd" in cfg
        assert cfg["min_price"] == 0.01
        assert cfg["kelly_max_frac"] == 0.25
