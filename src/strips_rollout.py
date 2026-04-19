"""
strips_rollout.py
-----------------
Replay Collab-Overcooked logs with the existing world simulator and collect
STRIPS/PDDL-friendly state transitions.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Sequence

from collab_log_parser import CollabEpisode
from collab_log_to_symbolic import SymbolicEvent, WorldStateSimulator
from strips_atoms import DEFAULT_DISPENSERS, StripsSnapshot, collect_object_ids_from_simulator, flatten_counter_queue, snapshot_from_simulator
from strips_operators import grounded_operator_for_event


@dataclass(frozen=True)
class StripsStep:
    timestamp: int
    raw_action: str
    grounded_action: str
    atoms_before: frozenset[str]
    atoms_after: frozenset[str]
    add_effects: frozenset[str]
    del_effects: frozenset[str]
    event: SymbolicEvent


@dataclass(frozen=True)
class StripsRollout:
    steps: Sequence[StripsStep]
    initial_atoms: frozenset[str]
    final_atoms: frozenset[str]
    object_ids: Sequence[str]
    counter_slots: Sequence[str]
    utensils: frozenset[str]
    dispensers: Sequence[str]

    def __iter__(self) -> Iterator[StripsStep]:
        return iter(self.steps)

    def __len__(self) -> int:
        return len(self.steps)

    def __getitem__(self, index):
        return self.steps[index]


@dataclass(frozen=True)
class _ReplayFrame:
    event: SymbolicEvent
    before_sim: WorldStateSimulator
    after_sim: WorldStateSimulator


def strips_rollout(episode: CollabEpisode) -> StripsRollout:
    simulator = WorldStateSimulator()
    frames: List[_ReplayFrame] = []
    object_ids: List[str] = []
    max_counter_slots = 1

    def remember_object_ids(candidates):
        for obj_id in candidates:
            if obj_id not in object_ids:
                object_ids.append(obj_id)

    for action in episode.all_actions_sorted():
        before_sim = copy.deepcopy(simulator)
        event = simulator.process_action(action)
        after_sim = copy.deepcopy(simulator)
        frames.append(_ReplayFrame(event=event, before_sim=before_sim, after_sim=after_sim))

        remember_object_ids(sorted(collect_object_ids_from_simulator(before_sim)))
        remember_object_ids(sorted(collect_object_ids_from_simulator(after_sim)))
        max_counter_slots = max(
            max_counter_slots,
            len(flatten_counter_queue(before_sim.counter_queue)),
            len(flatten_counter_queue(after_sim.counter_queue)),
        )

    steps: List[StripsStep] = []
    all_utensils = set()

    for frame in frames:
        before_snapshot = snapshot_from_simulator(frame.before_sim, max_counter_slots)
        after_snapshot = snapshot_from_simulator(frame.after_sim, max_counter_slots)
        op = grounded_operator_for_event(frame.event, before_snapshot, after_snapshot)
        steps.append(
            StripsStep(
                timestamp=frame.event.timestamp,
                raw_action=frame.event.action_str,
                grounded_action=op.action,
                atoms_before=before_snapshot.atoms,
                atoms_after=after_snapshot.atoms,
                add_effects=op.add_effects,
                del_effects=op.del_effects,
                event=frame.event,
            )
        )
        all_utensils.update(before_snapshot.utensils)
        all_utensils.update(after_snapshot.utensils)
        remember_object_ids(before_snapshot.object_ids)
        remember_object_ids(after_snapshot.object_ids)

    initial_snapshot = snapshot_from_simulator(frames[0].before_sim if frames else simulator, max_counter_slots)
    final_snapshot = snapshot_from_simulator(frames[-1].after_sim if frames else simulator, max_counter_slots)

    return StripsRollout(
        steps=tuple(steps),
        initial_atoms=initial_snapshot.atoms,
        final_atoms=final_snapshot.atoms,
        object_ids=tuple(object_ids),
        counter_slots=tuple(initial_snapshot.counter_slot_names),
        utensils=frozenset(sorted(all_utensils)),
        dispensers=DEFAULT_DISPENSERS,
    )
