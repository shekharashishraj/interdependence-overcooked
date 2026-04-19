"""
strips_operators.py
-------------------
Translate replayed symbolic events into grounded PDDL/STRIPS action strings.
"""

from dataclasses import dataclass
from typing import FrozenSet

from collab_log_to_symbolic import (
    ACT_DELIVER,
    ACT_FILL_DISH,
    ACT_PICKUP_COUNTER,
    ACT_PICKUP_DISPENSER,
    ACT_PICKUP_UTENSIL,
    ACT_PLACE_COUNTER,
    ACT_PUT_UTENSIL,
    ACT_UTENSIL_OP,
    SymbolicEvent,
    parse_action_str,
)
from strips_atoms import AGENT_NAMES


@dataclass(frozen=True)
class GroundedOperator:
    action: str
    add_effects: FrozenSet[str]
    del_effects: FrozenSet[str]


def grounded_operator_for_event(event: SymbolicEvent, before, after) -> GroundedOperator:
    agent = AGENT_NAMES[event.agent_id]
    add_effects = frozenset(sorted(after.atoms - before.atoms))
    del_effects = frozenset(sorted(before.atoms - after.atoms))
    name, args = parse_action_str(event.action_str)

    if event.action_type == ACT_PICKUP_DISPENSER and event.obj is not None:
        source = args[1].strip() if len(args) >= 2 else "ingredient_dispenser"
        action = f"(pickup-from-dispenser {agent} {event.obj.obj_id} {source})"
    elif event.action_type == ACT_PLACE_COUNTER and event.obj is not None:
        slot = after.counter_slots.get(event.obj.obj_id, "counter_slot1")
        action = f"(place-on-counter {agent} {event.obj.obj_id} {slot})"
    elif event.action_type == ACT_PICKUP_COUNTER and event.obj is not None:
        slot = before.counter_slots.get(event.obj.obj_id, "counter_slot1")
        action = f"(pickup-from-counter {agent} {event.obj.obj_id} {slot})"
    elif event.action_type == ACT_PUT_UTENSIL and event.obj is not None and args:
        action = f"(put-in-utensil {agent} {event.obj.obj_id} {args[0].strip()})"
    elif event.action_type == ACT_PICKUP_UTENSIL and event.obj is not None and args:
        source = args[1].strip()
        source_obj = event.preconditions.get(source)
        if source_obj is not None:
            action = (
                f"(pickup-from-utensil {agent} {source_obj.obj_id} "
                f"{event.obj.obj_id} {source})"
            )
        else:
            action = f"(recover-pickup-from-utensil {agent} {event.obj.obj_id} {source})"
    elif event.action_type == ACT_UTENSIL_OP and args and event.obj is not None:
        verb = name.replace("_", "-")
        action = f"({verb}-utensil {agent} {args[0].strip()} {event.obj.obj_id})"
    elif event.action_type == ACT_FILL_DISH:
        utensil = args[0].strip() if args else "unknown_utensil"
        held_before = before.holding_by_agent.get(agent)
        food_before = before.utensil_contents.get(utensil)
        if held_before is not None and food_before is not None and event.obj is not None:
            action = (
                f"(fill-dish-from-utensil {agent} {held_before} "
                f"{food_before} {event.obj.obj_id} {utensil})"
            )
        else:
            action = f"(noop {agent})"
    elif event.action_type == ACT_DELIVER and event.obj is not None:
        action = f"(deliver {agent} {event.obj.obj_id})"
    else:
        action = f"(noop {agent})"

    return GroundedOperator(action=action, add_effects=add_effects, del_effects=del_effects)
