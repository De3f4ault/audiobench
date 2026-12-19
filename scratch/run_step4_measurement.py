"""
Step 4 Measurement Execution Script.
Executes the pre-registered protocol from scratch/step4_soft_kill_queries.py.
Captures live logs from audiobench.synthesis_router and computes Option B and Option C.
"""

import sys
import os
import builtins
import logging
from dataclasses import dataclass

sys.path.insert(0, "src")
sys.path.insert(0, ".")

# Monkey-patch input to always return 'q' so _interactive_result_loop returns immediately
builtins.input = lambda prompt="": "q"

from audiobench.core.logger_factory import setup_logging
setup_logging("DEBUG")

# Custom log handler to capture synthesis_router logs specifically
router_events = []

class RouterLogCapture(logging.Handler):
    def emit(self, record):
        if "audiobench.synthesis_router" in record.name or "synthesis_router" in record.name:
            router_events.append(record.getMessage())

capture_handler = RouterLogCapture()
logging.getLogger("audiobench.synthesis_router").addHandler(capture_handler)
logging.getLogger("audiobench").addHandler(capture_handler)

import click
from audiobench.cli.repl.session import ReplSession
from audiobench.cli.repl.dispatch import dispatch_backslash
from audiobench.cli.repl.dot_commands import dispatch_dot
from audiobench.cli.repl.synthesis_router import get_synthesis_scope
from audiobench.core.db_engine import init_db

init_db()

@click.group()
def cli(): pass

@dataclass
class QueryRecord:
    event: str
    query_name: str
    query_text: str
    mode: str
    work_ids: list[int]
    in_scope: int = 0
    total: int = 0
    shifted: int = 0
    max_shift: int = 0
    per_result: list = None
    reason: str = ""
    counts_for_option_b: bool = False

records: list[QueryRecord] = []

def run_query(session: ReplSession, event_name: str, q_name: str, q_text: str) -> QueryRecord:
    router_events.clear()
    scope_before = get_synthesis_scope(session)
    mode = scope_before.mode
    work_ids = scope_before.work_ids
    reason = scope_before.reason

    print(f"  Running {q_name}: .search \"{q_text}\" [pre-scope: mode={mode}]")
    dispatch_dot(session, f'search "{q_text}"')

    # Parse captured log for this query
    in_scope = 0
    total = 0
    shifted = 0
    max_shift = 0
    per_result = []

    for msg in reversed(router_events):
        if "soft_mode" in msg:
            # Parse fields: in_scope=X total=X shifted=X max_shift=X per_result=X reason=X
            import re
            m = re.search(r"in_scope=(\d+)\s+total=(\d+)\s+shifted=(\d+)\s+max_shift=(\d+)\s+per_result=(\[[^\]]*\])\s+reason=(\S+)", msg)
            if m:
                in_scope = int(m.group(1))
                total = int(m.group(2))
                shifted = int(m.group(3))
                max_shift = int(m.group(4))
                try:
                    per_result = eval(m.group(5))
                except Exception:
                    per_result = []
                reason = m.group(6)
            break
        elif "EC-13" in msg:
            mode = "hard (fallback)"

    rec = QueryRecord(
        event=event_name,
        query_name=q_name,
        query_text=q_text,
        mode=mode,
        work_ids=work_ids,
        in_scope=in_scope,
        total=total,
        shifted=shifted,
        max_shift=max_shift,
        per_result=per_result or [],
        reason=reason,
        counts_for_option_b=(mode == "soft"),
    )
    records.append(rec)
    print(f"    -> mode={rec.mode}, in_scope={rec.in_scope}, total={rec.total}, shifted={rec.shifted}, max_shift={rec.max_shift}")
    return rec


print("=" * 70)
print("STARTING STEP 4 PRE-REGISTERED MEASUREMENT")
print("=" * 70)

# =========================================================================
# EVENT 1: "luck and randomness in success"
# =========================================================================
print("\n--- EVENT 1: luck and randomness in success ---")
session1 = ReplSession(cli)
dispatch_backslash(session1, 'synthesize "luck and randomness in success"')
scope1 = get_synthesis_scope(session1)
print(f"Event 1 post-synthesis scope: mode={scope1.mode}, reason={scope1.reason}")

rec1 = run_query(session1, "Event 1", "Q1", "survivorship bias in success stories")
if rec1.mode != "soft":
    print(f"  [DISCIPLINE 2]: Event 1 mode is '{rec1.mode}' != 'soft'. Skipping remaining queries in Event 1.")
else:
    run_query(session1, "Event 1", "Q2", "randomness versus skill in performance")
    run_query(session1, "Event 1", "Q3", "the role of luck in financial outcomes")
    run_query(session1, "Event 1", "Q4", "narrative fallacy and hindsight")
    run_query(session1, "Event 1", "Q5", "fooled by skill when it was randomness")

# =========================================================================
# EVENT 2: "uncertainty and decision making under risk"
# =========================================================================
print("\n--- EVENT 2: uncertainty and decision making under risk ---")
session2 = ReplSession(cli)
dispatch_backslash(session2, 'synthesize "uncertainty and decision making under risk"')
scope2 = get_synthesis_scope(session2)
print(f"Event 2 post-synthesis scope: mode={scope2.mode}, reason={scope2.reason}")

run_query(session2, "Event 2", "Q6", "cognitive bias in decision making")
run_query(session2, "Event 2", "Q7", "black swan events and tail risk")
run_query(session2, "Event 2", "Q8", "uncertainty and human judgment")
run_query(session2, "Event 2", "Q9", "mean reversion and regression to the mean")
run_query(session2, "Event 2", "Q10", "sample size and statistical significance")

# =========================================================================
# EVENT 3: "discipline self-improvement and habit formation"
# =========================================================================
print("\n--- EVENT 3: discipline self-improvement and habit formation ---")
session3 = ReplSession(cli)
dispatch_backslash(session3, 'synthesize "discipline self-improvement and habit formation"')
scope3 = get_synthesis_scope(session3)
print(f"Event 3 post-synthesis scope: mode={scope3.mode}, reason={scope3.reason}")

run_query(session3, "Event 3", "Q11", "daily habits and morning routines")
run_query(session3, "Event 3", "Q12", "negotiation tactics and salary")
run_query(session3, "Event 3", "Q13", "software architecture and design patterns")
run_query(session3, "Event 3", "Q14", "meditation and mindfulness practice")
run_query(session3, "Event 3", "Q15", "stoic philosophy and discipline")

# =========================================================================
# RESERVE EVENT 4: "emotional intelligence and self-awareness in leadership"
# (Run to provide 15 total soft queries since Event 1 was hard mode)
# =========================================================================
print("\n--- RESERVE EVENT 4: emotional intelligence and self-awareness in leadership ---")
session4 = ReplSession(cli)
dispatch_backslash(session4, 'synthesize "emotional intelligence and self-awareness in leadership"')
scope4 = get_synthesis_scope(session4)
print(f"Event 4 post-synthesis scope: mode={scope4.mode}, reason={scope4.reason}")

run_query(session4, "Reserve 4", "R1", "vulnerability and authenticity in leadership")
run_query(session4, "Reserve 4", "R2", "emotional regulation under stress")
run_query(session4, "Reserve 4", "R3", "empathy and active listening")
run_query(session4, "Reserve 4", "R4", "imposter syndrome and confidence")
run_query(session4, "Reserve 4", "R5", "growth mindset and learning from failure")

# =========================================================================
# RESULTS COMPILATION
# =========================================================================
print("\n" + "=" * 70)
print("MEASUREMENT TABLE")
print("=" * 70)
print(f"{'Event':<10} | {'Query':<5} | {'Mode':<6} | {'In-Scope':<8} | {'Total':<5} | {'Shifted':<7} | {'MaxShift':<8} | {'Counts(B)?':<10}")
print("-" * 75)
for r in records:
    counts_str = "YES" if r.counts_for_option_b else "NO (hard/off)"
    print(f"{r.event:<10} | {r.query_name:<5} | {r.mode:<6} | {r.in_scope:<8} | {r.total:<5} | {r.shifted:<7} | {r.max_shift:<8} | {counts_str:<10}")

soft_records = [r for r in records if r.counts_for_option_b]
soft_count = len(soft_records)
shifted_count = sum(1 for r in soft_records if r.shifted >= 1)

print("\n" + "=" * 70)
print("OPTION B DECISION (PRE-REGISTERED PRIMARY RULE)")
print("=" * 70)
print(f"Total queries evaluated: {len(records)}")
print(f"Soft-mode queries (Denominator): {soft_count}")
print(f"Soft-mode queries with rank shift >= 1 (Numerator): {shifted_count}")
if soft_count > 0:
    pct_b = (shifted_count / soft_count) * 100.0
    print(f"Shift percentage (Option B): {pct_b:.1f}% ({shifted_count}/{soft_count})")
    print(f"Kill threshold: 30.0%")
    if pct_b >= 30.0:
        verdict = "KEEP SOFT-BOOST (>= 30%)"
    else:
        verdict = "KILL SOFT-BOOST (< 30%)"
else:
    verdict = "INCONCLUSIVE (no soft-mode queries fired)"

print(f"\n>>> FINAL VERDICT: {verdict} <<<")

# =========================================================================
# OPTION C (DIAGNOSTIC ONLY — RECORDED AFTER VERDICT)
# =========================================================================
print("\n" + "=" * 70)
print("OPTION C DIAGNOSTIC (RECORDED POST-VERDICT — DID NOT INFORM DECISION)")
print("=" * 70)
print("Notice: This number did not inform the decision above.")
in_scope_soft_records = [r for r in soft_records if r.in_scope > 0]
in_scope_soft_count = len(in_scope_soft_records)
in_scope_shifted_count = sum(1 for r in in_scope_soft_records if r.shifted >= 1)
print(f"Soft queries with at least 1 in-scope result (Denominator C): {in_scope_soft_count}")
print(f"In-scope queries with shift >= 1 (Numerator C): {in_scope_shifted_count}")
if in_scope_soft_count > 0:
    pct_c = (in_scope_shifted_count / in_scope_soft_count) * 100.0
    print(f"Shift percentage (Option C): {pct_c:.1f}% ({in_scope_shifted_count}/{in_scope_soft_count})")
else:
    print("No soft queries had in-scope results in top-k.")

# Check for shifted=0 on in_scope > 0 (boost magnitude diagnostic)
inert_count = sum(1 for r in in_scope_soft_records if r.shifted == 0)
print(f"\nInert queries (in_scope > 0 but shifted == 0): {inert_count}/{in_scope_soft_count}")
if inert_count > 0:
    print("  -> Signal: in-scope results appeared in top-k but +0.05 boost did not alter their relative ranking.")
