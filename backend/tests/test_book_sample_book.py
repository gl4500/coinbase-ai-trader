"""§5 parsing and single-book classification (PROTOCOL_DRAFT_v5)."""

import json
from decimal import Decimal as D

import pytest

from tools.book_sample.book import (
    INVALID_BOOK,
    PARSE_ERROR,
    STRUCTURALLY_VALID,
    classify_book,
    parse_depth,
    parse_server_time,
)

TICK = D("0.01")


def _body(**kw: object) -> bytes:
    doc = {"lastUpdateId": 10, "bids": [["99.00", "1"]], "asks": [["100.00", "2"]]}
    doc.update(kw)
    return json.dumps(doc).encode()


def test_valid_book_parses_to_decimals() -> None:
    book = parse_depth(_body())
    assert book.last_update_id == 10
    assert book.bids == [(D("99.00"), D("1"))]
    assert book.asks == [(D("100.00"), D("2"))]
    assert classify_book(book, TICK, None) == STRUCTURALLY_VALID


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        _body(lastUpdateId=True),
        _body(lastUpdateId=-1),
        _body(lastUpdateId=1.0),
        _body(lastUpdateId="10"),
        _body(bids="x"),
        _body(bids=[["99", "1", "x"]]),
        _body(bids=[[99, "1"]]),
        _body(asks=[["100", "NaN"]]),
        _body(asks=[["Infinity", "1"]]),
        _body(asks=[["100", "0"]]),
        _body(asks=[["-100", "1"]]),
        _body(asks=[["abc", "1"]]),
        json.dumps({"bids": [], "asks": []}).encode(),
    ],
)
def test_parse_errors(body: bytes) -> None:
    assert parse_depth(body) == PARSE_ERROR


@pytest.mark.parametrize(
    "kw",
    [
        {"bids": []},
        {"asks": []},
        {"asks": [["100.00", "1"], ["100.00", "1"]]},
        {"bids": [["98.00", "1"], ["99.00", "1"]]},
        {"asks": [["101.00", "1"], ["100.00", "1"]]},
        {"bids": [["100.00", "1"]]},
        {"asks": [["100.005", "1"]]},
    ],
)
def test_invalid_books(kw: dict) -> None:
    assert classify_book(parse_depth(_body(**kw)), TICK, None) == INVALID_BOOK


def test_update_id_going_backwards_is_invalid_and_equal_is_valid() -> None:
    book = parse_depth(_body(lastUpdateId=10))
    assert classify_book(book, TICK, 11) == INVALID_BOOK
    assert classify_book(book, TICK, 10) == STRUCTURALLY_VALID


def test_server_time() -> None:
    assert parse_server_time(b'{"serverTime": 1790000000000}') == 1790000000000
    for bad in (
        b'{"serverTime": true}',
        b'{"serverTime": 1.5}',
        b"{}",
        b"x",
        b'{"serverTime": -1}',
    ):
        assert parse_server_time(bad) is None
