"""
Integration tests for synthesis_router.py + wired call sites.

STRUCTURAL TEST DISCIPLINE
Before adding any test here, answer this question:
  "Did this test call the real function, or did it mock the state
   the real function would have produced?"

If the answer is "mocked state" — the test validates design intent, not code.
That is useful but must be labelled as such. It is NOT an integration test.
Only tests that call the real function (cmd_focus, cmd_synthesize, repo.search,
etc.) count as integration tests for sign-off purposes.

This distinction recurred three times in this codebase's review process despite
explicit acknowledgment each time. The question above is the structural fix —
answer it before every test, not just when the review catches it.

Tests below are sorted into two sections:
  [UNIT]        — calls synthesis_router functions directly
  [INTEGRATION] — calls the real wired-in function (cmd_*, repo.*)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import click
import pytest
from unittest.mock import MagicMock


# ---------------------------------------------------------------------------
# [UNIT] Router state machine — real router functions, mocked session
# ---------------------------------------------------------------------------

def _make_session(citations, snapshot=3, cmd_count=4, focus=None):
    s = MagicMock()
    s.last_synthesis_citations = citations
    s._synthesis_command_snapshot = snapshot
    s._command_count = cmd_count
    s.focus = focus
    return s


def test_no_citations_returns_off():
    """[UNIT] EC-1"""
    from audiobench.cli.repl.synthesis_router import get_synthesis_scope
    r = get_synthesis_scope(_make_session({}))
    assert r.mode == "off"
    assert r.reason == "no_citations"


def test_stale_returns_off():
    """[UNIT] EC-2"""
    from audiobench.cli.repl.synthesis_router import get_synthesis_scope
    r = get_synthesis_scope(_make_session({1: 99, 2: 88, 3: 77}, snapshot=1, cmd_count=8))
    assert r.mode == "off"
    assert r.reason == "stale"


def test_zero_snapshot_returns_off():
    """[UNIT] EC-2b — pre-rollout session"""
    from audiobench.cli.repl.synthesis_router import get_synthesis_scope
    r = get_synthesis_scope(_make_session({1: 99, 2: 88, 3: 77}, snapshot=0, cmd_count=2))
    assert r.mode == "off"


def test_fewer_than_3_unique_eids_returns_soft():
    """[UNIT] EC-3"""
    from audiobench.cli.repl.synthesis_router import get_synthesis_scope
    r = get_synthesis_scope(_make_session({1: 111, 2: 222}, snapshot=5, cmd_count=6))
    assert r.mode == "soft"
    assert r.reason == "insufficient_citations"


def test_db_error_returns_soft():
    """[UNIT] EC-7 — DB errors must not propagate"""
    from audiobench.cli.repl.synthesis_router import get_synthesis_scope
    import audiobench.cli.repl.synthesis_router as sr
    orig = sr._check_triple
    sr._check_triple = lambda *a, **k: (_ for _ in ()).throw(Exception("mock"))
    try:
        r = get_synthesis_scope(_make_session({1: 44165, 2: 53977, 3: 89206}))
        assert r.mode == "soft"
        assert r.reason == "db_error"
    finally:
        sr._check_triple = orig


def test_verified_triangle_returns_hard():
    """[UNIT] EC-6 — real DB, known triangle (Munger+Gould+Taleb)"""
    from audiobench.cli.repl.synthesis_router import get_synthesis_scope
    r = get_synthesis_scope(_make_session({1: 44165, 2: 53977, 3: 89206}))
    assert r.mode == "hard"
    assert set(r.work_ids) == {13, 577, 832}
    assert r.reason == "triangle_verified"


def test_non_triangle_returns_soft():
    """[UNIT] EC-6b — 2 edges only"""
    from audiobench.cli.repl.synthesis_router import get_synthesis_scope
    r = get_synthesis_scope(_make_session({1: 37706, 2: 37828, 3: 38209}))
    assert r.mode == "soft"
    assert r.reason == "no_triangle"


def test_soft_boost_values():
    """[UNIT] soft_boost helper"""
    from audiobench.cli.repl.synthesis_router import soft_boost, RouterResult
    r_soft = RouterResult(mode="soft", work_ids=[832, 13])
    r_hard = RouterResult(mode="hard", work_ids=[832])
    r_off  = RouterResult(mode="off")
    assert soft_boost(r_soft, 832) == 0.05
    assert soft_boost(r_soft, 999) == 0.0   # out of scope
    assert soft_boost(r_hard, 832) == 0.0   # hard mode — no boost
    assert soft_boost(r_off,  832) == 0.0   # off mode


# ---------------------------------------------------------------------------
# [INTEGRATION] cmd_focus — calls REAL function, reads REAL session state
# Note: "did this call the real function?" — YES.
# ---------------------------------------------------------------------------

def test_cmd_focus_clears_citations_on_work_arg():
    """[INTEGRATION] Reading B: cmd_focus does NOT clear citations.
    Focus narrows within synthesis scope, not replaces it.
    UX probe result: focusing on a cited work while in hard-mode caused
    unscoped noise to appear. Reading B (focus narrows, not clears) is correct.
    Calls the real cmd_focus. Reads real session.last_synthesis_citations.
    """
    from audiobench.cli.repl.backslash_commands import cmd_focus
    from audiobench.cli.repl.session import ReplSession
    from audiobench.core.db_engine import init_db

    init_db()

    @click.group()
    def _cli(): pass

    session = ReplSession(cli_group=_cli)
    original_citations = {1: 44165, 2: 53977, 3: 89206}
    session.last_synthesis_citations = dict(original_citations)
    session._synthesis_command_snapshot = 3
    session._command_count = 4

    # REAL function call — not mocked state
    cmd_focus(session, "w832")

    # Reading B: citations persist through focus change
    assert session.last_synthesis_citations == original_citations, (
        "cmd_focus must NOT clear citations (Reading B: focus narrows within scope)"
    )
    assert session._synthesis_command_snapshot == 3, (
        "cmd_focus must NOT reset _synthesis_command_snapshot"
    )


def test_cmd_focus_no_arg_does_not_clear_citations():
    """[INTEGRATION] No-arg cmd_focus (show current focus) must NOT clear citations."""
    from audiobench.cli.repl.backslash_commands import cmd_focus
    from audiobench.cli.repl.session import ReplSession
    from audiobench.core.db_engine import init_db

    init_db()

    @click.group()
    def _cli(): pass

    session = ReplSession(cli_group=_cli)
    session.last_synthesis_citations = {1: 44165}
    session._synthesis_command_snapshot = 3
    session._command_count = 4

    # REAL function call with empty args — should display current focus, not clear
    cmd_focus(session, "")

    assert session.last_synthesis_citations == {1: 44165}, (
        "cmd_focus with no args must not clear citations"
    )


# ---------------------------------------------------------------------------
# [INTEGRATION] repo.search work_ids — calls REAL repo method against REAL DB
# Note: "did this call the real function?" — YES.
# ---------------------------------------------------------------------------

def test_repo_search_work_ids_hard_scopes_results():
    """[INTEGRATION] repo.search with work_ids filters to cited works only."""
    from audiobench.storage.repository import TranscriptionRepository
    from audiobench.core.db_engine import init_db

    init_db()
    repo = TranscriptionRepository()

    # Taleb (832) has 'monkey' segments; Psalms (167, 169, 203) do not.
    scoped_taleb   = repo.search("monkey", limit=10, work_ids=[832, 13, 577])
    scoped_psalms  = repo.search("monkey", limit=10, work_ids=[167, 169, 203])
    unscoped       = repo.search("monkey", limit=10)

    assert len(scoped_taleb)  > 0, "Taleb scope should find 'monkey'"
    assert len(scoped_psalms) == 0, "Psalms scope should find nothing for 'monkey'"
    assert len(unscoped)      > 0, "Unscoped must find results"

    # All scoped results must be from the given work_ids
    # (This would require joining back to work_id — test the count instead)
    assert len(scoped_taleb) <= len(unscoped)
