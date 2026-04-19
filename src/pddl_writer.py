"""
pddl_writer.py
--------------
Render domain/problem/plan artifacts for STRIPS replay exports.
"""

from pathlib import Path
from typing import Iterable, List, Set

from strips_rollout import StripsRollout


DOMAIN_PATH = Path(__file__).resolve().parent.parent / "resources" / "strips" / "domain.pddl"


def render_domain_pddl() -> str:
    return DOMAIN_PATH.read_text()


def build_problem_init_atoms(rollout: StripsRollout) -> Set[str]:
    atoms = set(rollout.initial_atoms)
    for utensil in sorted(rollout.utensils):
        has_utensil_fact = any(
            a == f"(utensil-empty {utensil})" or a.endswith(f" {utensil})")
            for a in atoms
        )
        if not has_utensil_fact:
            atoms.add(f"(utensil-empty {utensil})")
    return atoms


def render_problem_pddl(problem_name: str, rollout: StripsRollout) -> str:
    items = " ".join(rollout.object_ids) or "dummy_item"
    utensils = " ".join(sorted(rollout.utensils)) or "dummy_utensil"
    counter_slots = " ".join(rollout.counter_slots) or "counter_slot1"
    dispensers = " ".join(rollout.dispensers)
    init_atoms = "\n    ".join(sorted(build_problem_init_atoms(rollout)))
    delivered = sorted(atom for atom in rollout.final_atoms if atom.startswith("(delivered "))
    if delivered:
        goal_atoms = "\n      ".join(delivered)
    else:
        goal_atoms = "(handempty a0)"

    return f"""(define (problem {problem_name})
  (:domain collab-overcooked-strips)
  (:objects
    a0 a1 - agent
    {items} - item
    {utensils} - utensil
    {counter_slots} - counter_slot
    {dispensers} - dispenser
  )
  (:init
    {init_atoms}
  )
  (:goal
    (and
      {goal_atoms}
    )
  )
)"""


def render_plan_text(rollout: StripsRollout) -> str:
    return "\n".join(step.grounded_action for step in rollout)
