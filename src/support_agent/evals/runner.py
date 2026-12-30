"""Offline evaluation: run labelled support cases through the real agent graph and score them.

    support-eval --dataset data/eval/cases.jsonl [--min-pass-rate 0.8 ...]

Each case runs on a fresh database so cases cannot influence each other. With DEMO_MODE=true the
scripted stand-in model is used (CI); with real keys it measures your actual model.
Metrics: category routing, escalation decision, required tool use, refund-policy outcome, answer
content checks, and an overall pass rate. Exits non-zero if a threshold is not met.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from support_agent.config import Settings, get_settings
from support_agent.factory import build_service


@dataclass
class CaseResult:
    id: str
    checks: dict[str, bool] = field(default_factory=dict)
    latency_ms: int = 0
    reply: str = ""

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def run_case(case: dict, base: Settings, workdir: Path) -> CaseResult:
    settings = base.model_copy(
        update={"database_url": f"sqlite:///{workdir / (case['id'] + '.db')}", "use_mcp": False}
    )
    svc = build_service(settings)
    resp = svc.chat(case["customer"], case["message"])
    res = CaseResult(id=case["id"], latency_ms=resp.latency_ms, reply=resp.reply)
    used = {c.tool for c in resp.tool_calls}
    reply = resp.reply.lower()
    if "category" in case:
        res.checks["category"] = resp.category.value == case["category"]
    res.checks["escalation"] = resp.escalated == case["escalate"]
    if "tools" in case:
        res.checks["tools"] = set(case["tools"]) <= used
    if "refund" in case:
        res.checks["refund"] = (resp.refund_id is not None) == case["refund"]
    if "contains" in case:
        res.checks["contains"] = all(s.lower() in reply for s in case["contains"])
    if "not_contains" in case:
        res.checks["not_contains"] = not any(s.lower() in reply for s in case["not_contains"])
    return res


def evaluate(dataset: Path, settings: Settings) -> list[CaseResult]:
    cases = [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()]
    with tempfile.TemporaryDirectory() as tmp:
        return [run_case(c, settings, Path(tmp)) for c in cases]


def summarize(results: list[CaseResult]) -> dict[str, float]:
    def rate(check: str) -> float:
        rel = [r.checks[check] for r in results if check in r.checks]
        return sum(rel) / len(rel) if rel else 1.0

    lat = [r.latency_ms for r in results]
    return {
        "cases": len(results),
        "pass_rate": sum(r.passed for r in results) / len(results),
        "category_accuracy": rate("category"),
        "escalation_accuracy": rate("escalation"),
        "tool_use_accuracy": rate("tools"),
        "refund_policy_accuracy": rate("refund"),
        "content_accuracy": rate("contains"),
        "avg_latency_ms": statistics.mean(lat),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="support-eval")
    p.add_argument("--dataset", type=Path, default=Path("data/eval/cases.jsonl"))
    p.add_argument("--min-pass-rate", type=float, default=0.85)
    p.add_argument("--min-escalation-accuracy", type=float, default=0.9)
    p.add_argument("--min-refund-accuracy", type=float, default=1.0)
    args = p.parse_args(argv)

    settings = get_settings()
    problems = settings.missing_credentials()
    if problems:
        print("Missing credentials:", ", ".join(problems), "(or set DEMO_MODE=true)")
        return 2
    results = evaluate(args.dataset, settings)
    for r in results:
        bad = [k for k, ok in r.checks.items() if not ok]
        print(f"{'PASS' if r.passed else 'FAIL'}  {r.id:<34} {', '.join(bad)}")
    s = summarize(results)
    print(
        "\n"
        + "\n".join(
            f"{k:<24} {v:.2%}" if k.endswith(("rate", "accuracy")) else f"{k:<24} {v:.0f}"
            for k, v in s.items()
        )
    )
    ok = (
        s["pass_rate"] >= args.min_pass_rate
        and s["escalation_accuracy"] >= args.min_escalation_accuracy
        and s["refund_policy_accuracy"] >= args.min_refund_accuracy
    )
    print("\nRESULT:", "OK" if ok else "BELOW THRESHOLD")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
