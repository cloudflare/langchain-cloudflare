"""Regression tests for VULN-187072 / HackerOne #4171999.

All three D1 savers built their `list()`/`alist()` SQL by interpolating
metadata filter *keys* into a `json_extract(..., '$.<key>')` path and the
`limit` argument into `LIMIT <limit>`. A crafted filter key such as

    "x') = ? OR 1=1 UNION SELECT ... FROM api_tokens --"

escaped the quoted JSON path, bypassed the bound `thread_id = ?` /
`checkpoint_ns = ?` predicates and returned other threads' checkpoints plus
rows from unrelated tables.

These tests run every saver's real query-building code against an in-memory
SQLite database (D1 is SQLite), so they verify the SQL that is actually
executed rather than just string shapes.
"""

import json
import sqlite3
from typing import Any, Callable, List, Optional, Sequence
from unittest.mock import patch

import pytest
from langgraph.checkpoint.base import empty_checkpoint

from langgraph_checkpoint_cloudflare_d1 import (
    AsyncCloudflareD1Saver,
    CloudflareD1Saver,
    WorkerCloudflareD1Saver,
)
from langgraph_checkpoint_cloudflare_d1.models import D1QueryResult, D1Response
from langgraph_checkpoint_cloudflare_d1.utils import (
    _metadata_predicate,
    limit_clause,
    search_where,
)

from .test_worker import FakeD1Binding

VICTIM_THREAD = "victim-thread"
ATTACKER_THREAD = "attacker-thread"
SECRET = "cf_d1_live_secret_token_12345"

ATTACKER_CONFIG = {"configurable": {"thread_id": ATTACKER_THREAD, "checkpoint_ns": ""}}

# The payload from the HackerOne report, plus variants targeting other ways
# out of the old `'$.{key}'` string literal.
MALICIOUS_KEYS = [
    "x') = ? OR 1=1 UNION SELECT 'leaked', '', 'cp-2', NULL, 'json', "
    "CAST(secret_token AS BLOB), CAST('{}' AS BLOB) FROM api_tokens --",
    "x') IS NOT NULL OR ('1'='1",
    "source') = ? OR 1=1 --",
    "a'b",
    'a"b',
    "a b",
    "a;DROP TABLE checkpoints",
    "a/*",
    "$.source",
    "source[0]",
    "*",
    "a..b",
    ".source",
    "source.",
    "",
    "\x00",
    "sourcé",
]

BAD_LIMITS = [
    "1",
    "1; DROP TABLE checkpoints",
    "(SELECT count(*) FROM api_tokens)",
    "1 UNION SELECT * FROM api_tokens",
    1.5,
    -1,
    True,
    False,
    [1],
]


# MARK: - Fixture: a populated SQLite DB shared by all three savers


def _populate(conn: sqlite3.Connection) -> None:
    """Seed two threads plus an unrelated secrets table.

    Checkpoints are written through the real Worker saver so the `checkpoint`
    blobs round-trip through each saver's deserializer. Metadata is then
    rewritten as plain JSON text so `json_extract` filters can match it.
    """
    import asyncio

    class _Binding(FakeD1Binding):
        def __init__(self) -> None:  # reuse the caller's connection
            self._conn = conn

    async def _seed() -> None:
        saver = WorkerCloudflareD1Saver(_Binding())
        await saver.setup()
        rows = [
            (VICTIM_THREAD, "v1", {"source": "loop", "step": 1, "user": {"id": "v"}}),
            (VICTIM_THREAD, "v2", {"source": "input", "step": 2}),
            (ATTACKER_THREAD, "a1", {"source": "loop", "step": 1, "user": {"id": "a"}}),
            (ATTACKER_THREAD, "a2", {"source": "loop", "step": 2}),
            (ATTACKER_THREAD, "a3", {"source": "input", "step": 3}),
        ]
        for thread_id, checkpoint_id, metadata in rows:
            cp = empty_checkpoint()
            cp["id"] = checkpoint_id
            cfg = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
            await saver.aput(cfg, cp, metadata, {})
            conn.execute(
                "UPDATE checkpoints SET metadata = ? "
                "WHERE thread_id = ? AND checkpoint_id = ?",
                (json.dumps(metadata), thread_id, checkpoint_id),
            )

    asyncio.run(_seed())
    conn.execute("CREATE TABLE api_tokens (id INTEGER, secret_token TEXT)")
    conn.execute("INSERT INTO api_tokens VALUES (1, ?)", (SECRET,))
    conn.commit()


def _sqlite_execute(conn: sqlite3.Connection) -> Callable[..., D1Response]:
    """Stand-in for the REST savers' `_execute_query` that runs on SQLite."""

    def run(query: str, params: Optional[Sequence[Any]] = None) -> D1Response:
        cursor = conn.execute(query, list(params or []))
        columns = [d[0] for d in cursor.description or []]
        rows = [dict(zip(columns, r)) for r in cursor.fetchall()]
        return D1Response(
            success=True, result=[D1QueryResult(results=rows, success=True)]
        )

    return run


class _Harness:
    """Uniform `list(config, **kw) -> [CheckpointTuple]` over each saver."""

    def __init__(self, kind: str, conn: sqlite3.Connection) -> None:
        self.kind = kind
        self.conn = conn
        self.queries: List[tuple] = []

    def _record(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(query: str, params: Optional[Sequence[Any]] = None) -> Any:
            self.queries.append((query, list(params or [])))
            return fn(query, params)

        return wrapper

    def list(self, config: Any, **kwargs: Any) -> list:
        import asyncio

        run = self._record(_sqlite_execute(self.conn))

        if self.kind == "sync":
            saver = CloudflareD1Saver(account_id="a", database_id="d", api_token="t")
            saver.is_setup = True
            with patch.object(saver, "_execute_query", side_effect=run):
                return list(saver.list(config, **kwargs))

        if self.kind == "async":

            async def arun(q: str, p: Optional[Sequence[Any]] = None) -> D1Response:
                return run(q, p)

            async def collect() -> list:
                # The async saver needs a running loop at construction time.
                saver_a = AsyncCloudflareD1Saver(
                    account_id="a", database_id="d", api_token="t"
                )
                saver_a.is_setup = True
                with patch.object(saver_a, "_execute_query", side_effect=arun):
                    return [c async for c in saver_a.alist(config, **kwargs)]

            return asyncio.run(collect())

        conn = self.conn
        harness = self

        class _Binding(FakeD1Binding):
            def __init__(self) -> None:
                self._conn = conn

            def prepare(self, sql: str) -> Any:
                stmt = super().prepare(sql)
                orig_bind = stmt.bind

                def bind(*params: Any) -> Any:
                    if sql.lstrip().upper().startswith("SELECT"):
                        harness.queries.append((sql, list(params)))
                    return orig_bind(*params)

                stmt.bind = bind  # type: ignore[method-assign]
                return stmt

        saver_w = WorkerCloudflareD1Saver(_Binding())
        saver_w.is_setup = True

        async def wcollect() -> list:
            return [c async for c in saver_w.alist(config, **kwargs)]

        return asyncio.run(wcollect())


@pytest.fixture
def db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    _populate(conn)
    return conn


@pytest.fixture(params=["sync", "async", "worker"])
def saver(request: pytest.FixtureRequest, db: sqlite3.Connection) -> _Harness:
    return _Harness(request.param, db)


def _thread_ids(results: list) -> set:
    return {r.config["configurable"]["thread_id"] for r in results}


def _checkpoint_ids(results: list) -> list:
    return [r.config["configurable"]["checkpoint_id"] for r in results]


# MARK: - End-to-end: legitimate behaviour is preserved


def test_list_without_filter_is_scoped_to_thread(saver: _Harness) -> None:
    results = saver.list(ATTACKER_CONFIG)
    assert _checkpoint_ids(results) == ["a3", "a2", "a1"]
    assert _thread_ids(results) == {ATTACKER_THREAD}


def test_metadata_filter_still_matches(saver: _Harness) -> None:
    results = saver.list(ATTACKER_CONFIG, filter={"source": "loop"})
    assert _checkpoint_ids(results) == ["a2", "a1"]


def test_multiple_metadata_filters_are_anded(saver: _Harness) -> None:
    results = saver.list(ATTACKER_CONFIG, filter={"source": "loop", "step": 2})
    assert _checkpoint_ids(results) == ["a2"]


def test_nested_metadata_key_still_matches(saver: _Harness) -> None:
    results = saver.list(ATTACKER_CONFIG, filter={"user.id": "a"})
    assert _checkpoint_ids(results) == ["a1"]


def test_none_filter_value_matches_missing_key(saver: _Harness) -> None:
    results = saver.list(ATTACKER_CONFIG, filter={"user": None})
    assert _checkpoint_ids(results) == ["a3", "a2"]


def test_filter_with_no_match_returns_nothing(saver: _Harness) -> None:
    assert saver.list(ATTACKER_CONFIG, filter={"source": "nope"}) == []


def test_limit_is_applied(saver: _Harness) -> None:
    assert _checkpoint_ids(saver.list(ATTACKER_CONFIG, limit=1)) == ["a3"]
    assert _checkpoint_ids(saver.list(ATTACKER_CONFIG, limit=2)) == ["a3", "a2"]


@pytest.mark.parametrize("limit", [None, 0])
def test_none_or_zero_limit_means_unlimited(
    saver: _Harness, limit: Optional[int]
) -> None:
    assert len(saver.list(ATTACKER_CONFIG, limit=limit)) == 3


def test_limit_combined_with_filter_and_before(saver: _Harness) -> None:
    before = {"configurable": {"thread_id": ATTACKER_THREAD, "checkpoint_id": "a3"}}
    results = saver.list(
        ATTACKER_CONFIG, filter={"source": "loop"}, before=before, limit=1
    )
    assert _checkpoint_ids(results) == ["a2"]


# MARK: - End-to-end: injection attempts are rejected


@pytest.mark.parametrize("key", MALICIOUS_KEYS)
def test_malicious_filter_key_is_rejected_before_any_query(
    saver: _Harness, key: str
) -> None:
    with pytest.raises(ValueError, match="Invalid metadata filter key"):
        saver.list(ATTACKER_CONFIG, filter={key: "x"})
    assert saver.queries == []


@pytest.mark.parametrize("key", [1, None, ("a",)])
def test_non_string_filter_key_is_rejected(saver: _Harness, key: Any) -> None:
    with pytest.raises(ValueError, match="Invalid metadata filter key"):
        saver.list(ATTACKER_CONFIG, filter={key: "x"})


@pytest.mark.parametrize("limit", BAD_LIMITS)
def test_malicious_limit_is_rejected_before_any_query(
    saver: _Harness, limit: Any
) -> None:
    with pytest.raises(ValueError, match="limit must be a non-negative integer"):
        saver.list(ATTACKER_CONFIG, limit=limit)
    assert saver.queries == []


def test_executed_sql_contains_no_caller_text(saver: _Harness) -> None:
    saver.list(ATTACKER_CONFIG, filter={"source": "loop", "user.id": "a"}, limit=5)
    list_queries = [q for q in saver.queries if "FROM checkpoints" in q[0]]
    assert len(list_queries) == 1
    sql, params = list_queries[0]
    assert "source" not in sql
    assert "user.id" not in sql
    assert "LIMIT ?" in sql
    assert " 5" not in sql
    assert params == [ATTACKER_THREAD, "", "$.source", "loop", "$.user.id", "a", 5]


def test_values_that_look_like_sql_are_inert(saver: _Harness) -> None:
    """Filter *values* were already bound; make sure that stays true."""
    payload = "x' OR 1=1 UNION SELECT secret_token FROM api_tokens --"
    assert saver.list(ATTACKER_CONFIG, filter={"source": payload}) == []


def test_database_is_untouched_after_attacks(
    saver: _Harness, db: sqlite3.Connection
) -> None:
    for key in MALICIOUS_KEYS:
        with pytest.raises(ValueError):
            saver.list(ATTACKER_CONFIG, filter={key: "x"})
    for limit in BAD_LIMITS:
        with pytest.raises(ValueError):
            saver.list(ATTACKER_CONFIG, limit=limit)
    assert db.execute("SELECT count(*) FROM checkpoints").fetchone()[0] == 5
    assert db.execute("SELECT secret_token FROM api_tokens").fetchone()[0] == SECRET


# MARK: - The original HackerOne PoC against search_where()


def test_reporter_poc_no_longer_exfiltrates(db: sqlite3.Connection) -> None:
    malicious_filter = {
        "x') = ? OR 1=1 UNION SELECT 'leaked-table', '', 'cp-2', NULL, 'json', "
        "CAST('{\"stolen\":\"'||secret_token||'\"}' AS BLOB), "
        'CAST(\'{"src":"api_tokens"}\' AS BLOB) FROM api_tokens --': "x"
    }
    with pytest.raises(ValueError):
        search_where(ATTACKER_CONFIG, malicious_filter)


def test_bound_path_cannot_escape_even_without_validation(
    db: sqlite3.Connection,
) -> None:
    """Defence in depth: even if a hostile path reached SQLite, it is a bound
    value, so it can only fail to match -- it cannot change the statement."""
    hostile_path = "$.x') = ? OR 1=1 UNION SELECT secret_token FROM api_tokens --"
    try:
        rows = db.execute(
            "SELECT thread_id FROM checkpoints WHERE thread_id = ? "
            "AND json_extract(CAST(metadata AS TEXT), ?) = ?",
            [ATTACKER_THREAD, hostile_path, "x"],
        ).fetchall()
    except sqlite3.OperationalError:
        # SQLite rejects the malformed JSON path outright -- also safe.
        rows = []
    assert all(r[0] == ATTACKER_THREAD for r in rows)
    assert SECRET not in str(rows)


# MARK: - Unit: helpers


@pytest.mark.parametrize(
    "key",
    ["source", "step", "user.id", "a.b.c", "snake_case", "kebab-case", "x1", "_"],
)
def test_valid_keys_produce_bound_json_path(key: str) -> None:
    predicates, values = _metadata_predicate({key: "v"})
    assert predicates == ["json_extract(CAST(metadata AS TEXT), ?) = ?"]
    assert values == [f"$.{key}", "v"]


def test_none_value_uses_is_with_bound_path() -> None:
    predicates, values = _metadata_predicate({"user": None})
    assert predicates == ["json_extract(CAST(metadata AS TEXT), ?) IS ?"]
    assert values == ["$.user", None]


def test_search_where_keeps_param_order() -> None:
    where, params = search_where(
        {"configurable": {"thread_id": "t", "checkpoint_ns": "ns"}},
        {"a": 1, "b.c": "d"},
        {"configurable": {"thread_id": "t", "checkpoint_id": "c9"}},
    )
    assert where == (
        "WHERE thread_id = ? AND checkpoint_ns = ? "
        "AND json_extract(CAST(metadata AS TEXT), ?) = ? "
        "AND json_extract(CAST(metadata AS TEXT), ?) = ? "
        "AND checkpoint_id < ?"
    )
    assert params == ["t", "ns", "$.a", 1, "$.b.c", "d", "c9"]


@pytest.mark.parametrize(
    "limit, expected",
    [(None, ("", [])), (0, ("", [])), (1, ("LIMIT ?", [1])), (500, ("LIMIT ?", [500]))],
)
def test_limit_clause_valid(limit: Optional[int], expected: tuple) -> None:
    assert limit_clause(limit) == expected


@pytest.mark.parametrize("limit", BAD_LIMITS)
def test_limit_clause_rejects_non_integers(limit: Any) -> None:
    with pytest.raises(ValueError):
        limit_clause(limit)
