import json
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "producer"))

from tick_generator import Tick, generate_stream, generate_tick, next_price


def _valid_tick_dict():
    return {"symbol": "AAPL", "price": 101.25, "volume": 42, "timestamp": 1700000000.5}


def test_from_dict_json_round_trip_matches_original():
    # Mirrors producer.py's json.dumps value_serializer and a consumer's json.loads.
    for tick in generate_stream(["AAPL", "MSFT"], n_per_symbol=25, seed=3):
        wire = json.dumps(tick.to_dict()).encode("utf-8")
        restored = Tick.from_dict(json.loads(wire.decode("utf-8")))
        assert restored == tick


def test_from_dict_coerces_numeric_types():
    raw = {"symbol": "MSFT", "price": "99.5", "volume": "7", "timestamp": 1700000000}
    tick = Tick.from_dict(raw)
    assert tick == Tick(symbol="MSFT", price=99.5, volume=7, timestamp=1700000000.0)
    assert isinstance(tick.price, float)
    assert isinstance(tick.timestamp, float)
    assert isinstance(tick.volume, int)


def test_from_dict_accepts_whole_number_float_volume():
    raw = _valid_tick_dict()
    raw["volume"] = 42.0
    tick = Tick.from_dict(raw)
    assert tick.volume == 42 and isinstance(tick.volume, int)


@pytest.mark.parametrize("missing", ["symbol", "price", "volume", "timestamp"])
def test_from_dict_rejects_missing_key(missing):
    raw = _valid_tick_dict()
    del raw[missing]
    with pytest.raises(ValueError, match="missing keys"):
        Tick.from_dict(raw)


def test_from_dict_rejects_extra_key():
    raw = _valid_tick_dict()
    raw["exchange"] = "NASDAQ"
    with pytest.raises(ValueError, match="unexpected keys"):
        Tick.from_dict(raw)


@pytest.mark.parametrize(
    "field,value",
    [("price", "not-a-number"), ("timestamp", None), ("volume", "lots"), ("volume", 3.7)],
)
def test_from_dict_rejects_uncoercible_values(field, value):
    raw = _valid_tick_dict()
    raw[field] = value
    with pytest.raises(ValueError):
        Tick.from_dict(raw)


def test_from_dict_rejects_non_string_symbol():
    raw = _valid_tick_dict()
    raw["symbol"] = 123
    with pytest.raises(ValueError, match="symbol"):
        Tick.from_dict(raw)


def test_from_dict_rejects_non_dict():
    with pytest.raises(ValueError):
        Tick.from_dict(["AAPL", 1.0, 1, 1.0])


def test_next_price_stays_positive_under_extreme_volatility():
    rng = random.Random(0)
    price = 0.02
    for _ in range(1000):
        price = next_price(price, volatility=0.5, rng=rng)
        assert price > 0


def test_generate_tick_schema():
    tick = generate_tick("AAPL", 100.0, rng=random.Random(1))
    d = tick.to_dict()
    assert set(d.keys()) == {"symbol", "price", "volume", "timestamp"}
    assert d["symbol"] == "AAPL"
    assert d["price"] > 0
    assert 1 <= d["volume"] <= 500


def test_generate_stream_length_and_order():
    ticks = generate_stream(["AAPL", "MSFT"], n_per_symbol=10, seed=42)
    assert len(ticks) == 20
    aapl_ticks = [t for t in ticks if t.symbol == "AAPL"]
    assert len(aapl_ticks) == 10
    # timestamps should be non-decreasing within a symbol's sequence
    timestamps = [t.timestamp for t in aapl_ticks]
    assert timestamps == sorted(timestamps)


def test_generate_stream_is_deterministic_with_seed():
    a = generate_stream(["AAPL"], n_per_symbol=50, seed=7)
    b = generate_stream(["AAPL"], n_per_symbol=50, seed=7)
    assert [t.price for t in a] == [t.price for t in b]
