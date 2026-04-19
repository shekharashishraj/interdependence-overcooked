"""
pddl_validator.py
-----------------
Strict step-by-step validator for exported STRIPS rollouts.
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

from pddl_writer import build_problem_init_atoms
from strips_rollout import StripsRollout


def _parse_action(action: str) -> Tuple[str, List[str]]:
    tokens = action.strip()[1:-1].split()
    return tokens[0], tokens[1:]


def _rule(name: str, args: List[str]) -> Tuple[Set[str], Set[str], Set[str]]:
    pre, add, delete = set(), set(), set()
    if name == "pickup-from-dispenser":
        a, o, _d = args
        pre |= {f"(handempty {a})"}
        delete |= {f"(handempty {a})"}
        add |= {f"(holding {a} {o})"}
    elif name == "place-on-counter":
        a, o, s = args
        pre |= {f"(holding {a} {o})", f"(slot-clear {s})"}
        delete |= {f"(holding {a} {o})", f"(slot-clear {s})"}
        add |= {f"(handempty {a})", f"(counter-at {o} {s})"}
    elif name == "pickup-from-counter":
        a, o, s = args
        pre |= {f"(handempty {a})", f"(counter-at {o} {s})"}
        delete |= {f"(handempty {a})", f"(counter-at {o} {s})"}
        add |= {f"(holding {a} {o})", f"(slot-clear {s})"}
    elif name == "put-in-utensil":
        a, o, u = args
        pre |= {f"(holding {a} {o})", f"(utensil-empty {u})"}
        delete |= {f"(holding {a} {o})", f"(utensil-empty {u})"}
        add |= {f"(handempty {a})", f"(in-utensil {o} {u})"}
    elif name == "pickup-from-utensil":
        a, source, target, u = args
        pre |= {f"(handempty {a})", f"(in-utensil {source} {u})"}
        delete |= {f"(handempty {a})", f"(in-utensil {source} {u})"}
        add |= {f"(holding {a} {target})", f"(utensil-empty {u})"}
    elif name == "recover-pickup-from-utensil":
        a, target, u = args
        pre |= {f"(handempty {a})", f"(utensil-empty {u})"}
        delete |= {f"(handempty {a})"}
        add |= {f"(holding {a} {target})"}
    elif name in {"cook-utensil", "cut-utensil", "bake-utensil", "stir-utensil"}:
        _a, u, o = args
        pre |= {f"(in-utensil {o} {u})"}
    elif name == "fill-dish-from-utensil":
        a, dish, food, output, u = args
        pre |= {f"(holding {a} {dish})", f"(in-utensil {food} {u})"}
        delete |= {f"(holding {a} {dish})", f"(in-utensil {food} {u})"}
        add |= {f"(utensil-empty {u})", f"(holding {a} {output})"}
    elif name == "deliver":
        a, o = args
        pre |= {f"(holding {a} {o})"}
        delete |= {f"(holding {a} {o})"}
        add |= {f"(handempty {a})", f"(delivered {o})"}
    elif name == "noop":
        pass
    else:
        raise ValueError(f"Unknown action name for strict validation: {name}")
    return pre, add, delete


def _categorize(missing: List[str]) -> str:
    if any(p.startswith("(handempty ") for p in missing):
        return "hand_occupancy_violation"
    if any(("utensil-empty" in p or "in-utensil" in p) for p in missing):
        return "utensil_occupancy_violation"
    if any(("counter-at" in p or "slot-clear" in p) for p in missing):
        return "counter_slot_violation"
    return "precondition_violation"


def _normalize_atoms(atoms: Set[str], rollout: StripsRollout) -> Set[str]:
    normalized = set(atoms)
    for utensil in rollout.utensils:
        has_utensil_fact = any(
            a == f"(utensil-empty {utensil})" or a.endswith(f" {utensil})")
            for a in normalized
        )
        if not has_utensil_fact:
            normalized.add(f"(utensil-empty {utensil})")
    return normalized


def validate_rollout_strict(rollout: StripsRollout, on_invalid: str = "report") -> Dict:
    """
    Validate one rollout against strict action preconditions/effects.

    on_invalid:
      - "report": collect all violations, continue using replayed next state
      - "fail": stop at first violation
    """
    state = _normalize_atoms(set(build_problem_init_atoms(rollout)), rollout)
    violations: List[Dict] = []

    for idx, step in enumerate(rollout, start=1):
        name, args = _parse_action(step.grounded_action)
        pre, add, delete = _rule(name, args)
        missing = sorted(p for p in pre if p not in state)

        if missing:
            violations.append(
                {
                    "step_index": idx,
                    "timestamp": step.timestamp,
                    "raw_action": step.raw_action,
                    "grounded_action": step.grounded_action,
                    "category": _categorize(missing),
                    "missing_preconditions": missing,
                }
            )
            if on_invalid == "fail":
                break
            state = _normalize_atoms(set(step.atoms_after), rollout)
            continue

        predicted = (state - delete) | add
        observed = _normalize_atoms(set(step.atoms_after), rollout)
        if predicted != observed:
            violations.append(
                {
                    "step_index": idx,
                    "timestamp": step.timestamp,
                    "raw_action": step.raw_action,
                    "grounded_action": step.grounded_action,
                    "category": "state_transition_mismatch",
                    "missing_preconditions": [],
                    "predicted_not_observed": sorted(predicted - observed),
                    "observed_not_predicted": sorted(observed - predicted),
                }
            )
            if on_invalid == "fail":
                break
            state = observed
        else:
            state = predicted

    strictly_valid = len(violations) == 0
    return {
        "strictly_valid": strictly_valid,
        "first_invalid_step": violations[0]["step_index"] if violations else None,
        "violations": violations,
    }
