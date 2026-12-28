"""Regression tests: pending writes whose serialized value is empty must be kept.

LangGraph's serializer stores `None` as `("null", b"")`, and marks a finished
task that wrote nothing with a `("__no_writes__", None)` pending write. The
savers skipped every row with an empty value, so that marker was lost and the
task ran a second time when the thread was resumed.
"""

import operator
import sqlite3
from typing import Annotated, Any, Dict, List, Optional, Sequence, TypedDict
from unittest.mock import patch

import pytest
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.graph import END, START, StateGraph

from langgraph_checkpoint_cloudflare_d1 import (
    AsyncCloudflareD1Saver,
    CloudflareD1Saver,
    WorkerCloudflareD1Saver,
)

from .test_worker import FakeD1Binding

CONFIG: Dict[str, Any] = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}
WRITES = [("a", None), ("b", b""), ("c", 1)]
EXPECTED = [("task-1", "a", None), ("task-1", "b", b""), ("task-1", "c", 1)]


class _FakeD1Api:
    """Answers the savers' HTTP requests from an in-memory SQLite database."""

    def __init__(self) -> None:
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)

    def run(self, sql: str, params: Sequence[Any]) -> dict:
        rows: List[dict] = []
        if params:
            cursor = self._conn.execute(sql, params)
            columns = [d[0] for d in cursor.description or []]
            rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
        else:
            self._conn.executescript(sql)
        return {"success": True, "result": [{"results": rows, "success": True}]}

    def post(self, url: str, json: Optional[dict] = None, **_: Any) -> "_Response":
        assert json is not None
        return _Response(self.run(json["sql"], json["params"]))


class _Response:
    def __init__(self, body: dict) -> None:
        self._body = body

    def raise_for_status(self) -> None:
        return

    def json(self) -> dict:
        return self._body


def _sync_saver() -> CloudflareD1Saver:
    return CloudflareD1Saver(account_id="a", database_id="d", api_token="t")


def test_sync_saver_keeps_empty_pending_writes() -> None:
    saver = _sync_saver()
    with patch("requests.post", _FakeD1Api().post):
        config = saver.put(CONFIG, empty_checkpoint(), {}, {})
        saver.put_writes(config, WRITES, "task-1")
        tup = saver.get_tuple(config)
        listed = list(saver.list(CONFIG))

    assert tup is not None
    assert tup.pending_writes == EXPECTED
    assert [t.pending_writes for t in listed] == [EXPECTED]


@pytest.mark.parametrize("kind", ["async", "worker"])
async def test_async_savers_keep_empty_pending_writes(kind: str) -> None:
    saver: Any
    if kind == "async":
        api = _FakeD1Api()
        saver = AsyncCloudflareD1Saver(account_id="a", database_id="d", api_token="t")

        async def post(url: str, **kwargs: Any) -> _Response:
            return api.post(url, **kwargs)

        saver.client = type("Client", (), {"post": staticmethod(post)})()
    else:
        saver = WorkerCloudflareD1Saver(FakeD1Binding())

    config = await saver.aput(CONFIG, empty_checkpoint(), {}, {})
    await saver.aput_writes(config, WRITES, "task-1")
    tup = await saver.aget_tuple(config)
    listed = [t async for t in saver.alist(CONFIG)]

    assert tup is not None
    assert tup.pending_writes == EXPECTED
    assert [t.pending_writes for t in listed] == [EXPECTED]


class _State(TypedDict):
    log: Annotated[list, operator.add]


def test_resume_does_not_rerun_a_finished_node_that_wrote_nothing() -> None:
    calls = {"notify": 0, "flaky": 0}

    def notify(state: _State) -> None:
        calls["notify"] += 1

    def flaky(state: _State) -> dict:
        calls["flaky"] += 1
        if calls["flaky"] == 1:
            raise ValueError("boom")
        return {"log": ["flaky"]}

    builder = StateGraph(_State)
    builder.add_node("notify", notify)
    builder.add_node("flaky", flaky)
    builder.add_edge(START, "notify")
    builder.add_edge(START, "flaky")
    builder.add_edge("notify", END)
    builder.add_edge("flaky", END)

    config: Any = {"configurable": {"thread_id": "t1"}, "max_concurrency": 1}
    with patch("requests.post", _FakeD1Api().post):
        graph = builder.compile(checkpointer=_sync_saver())
        with pytest.raises(ValueError, match="boom"):
            graph.invoke({"log": []}, config)
        graph.invoke(None, config)

    assert calls == {"notify": 1, "flaky": 2}
