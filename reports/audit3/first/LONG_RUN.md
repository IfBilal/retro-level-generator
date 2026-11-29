# 1500 s budget runs (real model, CPU, overloaded box: load average about 30), 2026-11-29
Script: /tmp/claude-1000/long.py (svc.run(..., fast=True, time_budget_s=1500), width 48, w 7.5); judge = scripts/audit_positional.judge on the raw grid.

| case | seed | judge ok | app adherence | reason | whole-level attempts | window redraws | seconds |
|---|---|---|---|---|---|---|---|
| user_example | 9301 | False | unmet | adherence budget exhausted | 6 | 15 | 1019 |
| user_example | 9302 | False | unmet | adherence budget exhausted | 4 | 20 | 780 |
| between | 9302 | True | met | none | 0 | 3 | 124 |

Reading: the binding limit was adherence.max_extra_draws (40), not time. Not a pass rate (n=3, CPU).
