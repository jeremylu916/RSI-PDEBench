"""Fixed supervisor helpers for isolated, fully charged harness continuation trials."""

import json
import math
import time

from .costs import response_cost
from .experiment import write_json
from .model_backend import ModelCallError


TRIAL_RULE_VERSION = "equal-branch-limits-v2"
LEGACY_TRIAL_RULE_VERSION = "legacy-shared-limits-v1"
LOCAL_LIMIT_EVENTS = frozenset({"time_budget_reached", "model_call_budget_exhausted", "validation_budget_reached",
    "solver_budget_exhausted", "spending_cap_reached", "input_character_budget_exhausted",
    "branch_resource_budget_exhausted"})
SHARED_LIMIT_EVENTS = frozenset({"shared_model_budget_exhausted", "model_identity_changed",
    "provider_failure"})  # an outage or throttling hits one branch, not the controller


def pair_inconclusive_reason(branches, *, failure=None, shared_limits=()):
    """Check comparability, not which endpoint wins.

    Using a branch's own wall/CPU/solver/call/submission/context/spend allocation is a normal stop. Different
    actual usage is allowed. Both arms must have identical allocations and initial P/M/conversation state,
    successful terminal reports, and complete validation coverage. Shared interruptions invalidate the pair.
    """
    if failure:
        return failure
    if set(branches) != {"incumbent", "proposed"}:
        return "both trial branches did not finish"
    before, after = branches["incumbent"], branches["proposed"]
    if before.get("error") or after.get("error") or before.get("score") is None or after.get("score") is None:
        return "a branch failed to produce an accepted-solver endpoint"
    if not before.get("allocation") or before["allocation"] != after.get("allocation"):
        return "trial branches had unequal allocated budgets or supervisor settings"
    if not before.get("starting_state_sha256") or before["starting_state_sha256"] != after.get("starting_state_sha256"):
        return "trial branches did not start from identical solver, memory and conversation state"
    if (before["score"]["cases"] != after["score"]["cases"] or
            set(before["score"]["class_means"]) != set(after["score"]["class_means"])):
        return "trial endpoints cover different validation cases or classes"
    shared = set(shared_limits)
    for branch in branches.values():
        shared.update(branch.get("shared_limits_hit", []))
    if shared:
        return "trial interrupted by a shared limit or model change: "+", ".join(sorted(shared))
    return None


def check_settings(settings):
    for name, value in settings.items():
        if name == "trial_seconds":
            valid = type(value) in (int, float) and math.isfinite(value) and value >= 60
        else:
            minimum = 0 if name in ("max_proposals", "after_rejections") else 1
            valid = type(value) is int and value >= minimum
        if not valid:
            raise ValueError(f"invalid harness_trials {name}: {value!r}")


def resource_limits(budget, settings, final_cases, deadline=None):
    """Equal branch allocations, leaving the live run's final evaluation reserve untouched.

    CPU counters of the parent already include ordinary process CPU. Only sandbox CPU, solve calls and child
    wall time need explicitly merging from the isolated child budgets after each branch.
    """
    wall = budget.remaining_seconds - min(600.0, 0.1 * budget.max_wall_seconds)
    if deadline is not None:
        wall = min(wall, deadline - time.time())
    cpu = budget.remaining_cpu_seconds - min(600.0, 0.1 * budget.max_cpu_seconds)
    return {"solver_calls": max(0, (budget.max_solver_calls - budget.solver_calls - final_cases) // 2),
            "seconds": min(settings["trial_seconds"], max(0.0, wall / 2)),
            "cpu_seconds": max(0.0, cpu / 2)}


def validation_count(directory):
    path = directory / "events.jsonl"
    if not path.exists():
        return 0
    events = [json.loads(line) for line in path.read_text().splitlines() if line]
    started = sum(event.get("event") == "validation_submission_started" for event in events)
    # A submission is charged even if evaluating it raises before the gate writes its decision.
    return started or sum("gate" in event for event in events)


class TrialBackend:
    """Meter branch requests independently of run_arm returning successfully.

    A branch can raise after a provider response or during evaluation. Its calls, tokens, model identities and
    spend still enter the live run, using this journal rather than a possibly missing terminal report.
    """

    def __init__(self, backend, maximum, prices, model, directory):
        self.backend, self.config = backend, backend.config
        self.maximum, self.prices, self.model, self.directory = maximum, prices, model, directory
        self.calls, self.seconds, self.cost = 0, 0.0, 0.0
        self.usage, self.resolved = [], []

    def complete(self, messages, schema, directory, timeout):
        if self.calls >= self.maximum:
            raise ModelCallError("trial model call allowance exhausted", call_attempted=False)
        began = time.monotonic()
        try:
            result = self.backend.complete(messages, schema, directory, timeout)
        except Exception as error:
            attempted = int(getattr(error, "call_attempted", True))
            self.calls += attempted
            self.seconds += getattr(error, "wall_seconds", time.monotonic() - began)
            if attempted:
                self.usage.append(getattr(error, "usage", {"available": False, "prompt_tokens": None,
                                                          "completion_tokens": None, "total_tokens": None}))
            resolved = getattr(error, "resolved_model", None)
            if resolved:
                self.resolved.append(resolved)
            raise
        else:
            self.calls += 1
            self.seconds += result["wall_seconds"]
            self.usage.append(result["usage"])
            if result.get("resolved_model"):
                self.resolved.append(result["resolved_model"])
            return result
        finally:
            if self.prices is not None:
                self.cost += response_cost(directory / "response.json", self.model, self.prices) or 0.0
            write_json(self.directory / "model_accounting.json", self.report())

    def report(self):
        return {"model_calls": self.calls, "model_wall_seconds": self.seconds, "model_usage": self.usage,
                "resolved_models": self.resolved, "model_cost_usd": self.cost if self.prices is not None else None}
