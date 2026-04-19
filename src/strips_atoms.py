"""
strips_atoms.py
---------------
Helpers for projecting replayed Collab-Overcooked simulator state into a
canonical set of STRIPS/PDDL-style ground atoms.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Set, Tuple

from collab_log_to_symbolic import ObjInstance


AGENT_NAMES = {0: "a0", 1: "a1"}
DEFAULT_DISPENSERS = ("ingredient_dispenser", "dish_dispenser")


@dataclass(frozen=True)
class StripsSnapshot:
    atoms: frozenset[str]
    counter_slots: Dict[str, str]
    object_ids: frozenset[str]
    utensils: frozenset[str]
    counter_slot_names: Tuple[str, ...]
    holding_by_agent: Dict[str, str]
    utensil_contents: Dict[str, str]


def atom(predicate: str, *args: str) -> str:
    return f"({predicate}{(' ' + ' '.join(args)) if args else ''})"


def counter_slot_name(index: int) -> str:
    return f"counter_slot{index + 1}"


def flatten_counter_queue(counter_queue: Dict[str, Sequence[ObjInstance]]) -> Tuple[ObjInstance, ...]:
    ordered = []
    for obj_type in sorted(counter_queue.keys()):
        ordered.extend(counter_queue[obj_type])
    return tuple(ordered)


def collect_object_ids_from_simulator(simulator) -> Set[str]:
    object_ids: Set[str] = set()

    for held in simulator.agent_holding.values():
        if held is not None:
            object_ids.add(held.obj_id)

    for obj in flatten_counter_queue(simulator.counter_queue):
        object_ids.add(obj.obj_id)

    for obj in simulator.utensil_objects.values():
        if obj is not None:
            object_ids.add(obj.obj_id)

    for obj in simulator.delivered:
        object_ids.add(obj.obj_id)

    return object_ids


def snapshot_from_simulator(simulator, counter_slot_count: int) -> StripsSnapshot:
    atoms: Set[str] = set()
    object_ids = collect_object_ids_from_simulator(simulator)
    occupied_counter = flatten_counter_queue(simulator.counter_queue)
    slot_names = tuple(counter_slot_name(i) for i in range(counter_slot_count))
    counter_slots: Dict[str, str] = {}
    holding_by_agent: Dict[str, str] = {}

    for agent_id, agent_name in AGENT_NAMES.items():
        held = simulator.agent_holding.get(agent_id)
        if held is None:
            atoms.add(atom("handempty", agent_name))
        else:
            atoms.add(atom("holding", agent_name, held.obj_id))
            holding_by_agent[agent_name] = held.obj_id

    for index, slot_name in enumerate(slot_names):
        if index < len(occupied_counter):
            obj = occupied_counter[index]
            atoms.add(atom("counter-at", obj.obj_id, slot_name))
            counter_slots[obj.obj_id] = slot_name
        else:
            atoms.add(atom("slot-clear", slot_name))

    utensils = frozenset(sorted(simulator.utensil_objects.keys()))
    utensil_contents: Dict[str, str] = {}
    for utensil in utensils:
        obj = simulator.utensil_objects[utensil]
        if obj is None:
            atoms.add(atom("utensil-empty", utensil))
        else:
            atoms.add(atom("in-utensil", obj.obj_id, utensil))
            utensil_contents[utensil] = obj.obj_id

    for obj in simulator.delivered:
        atoms.add(atom("delivered", obj.obj_id))

    return StripsSnapshot(
        atoms=frozenset(sorted(atoms)),
        counter_slots=counter_slots,
        object_ids=frozenset(sorted(object_ids)),
        utensils=utensils,
        counter_slot_names=slot_names,
        holding_by_agent=holding_by_agent,
        utensil_contents=utensil_contents,
    )
