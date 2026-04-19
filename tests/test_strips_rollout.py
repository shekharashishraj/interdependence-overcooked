import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from collab_log_parser import CollabEpisode
from pddl_writer import render_domain_pddl, render_plan_text, render_problem_pddl
from pddl_validator import validate_rollout_strict
from strips_rollout import strips_rollout


def _write_simple_episode(tmp_path):
    path = tmp_path / "simple_episode.json"
    episode = {
        "total_timestamp": list(range(9)),
        "total_order_finished": ["boiled_egg"],
        "total_score": 20,
        "total_action_list": [
            [
                {"timestamp": 1, "action": "pickup(egg,ingredient_dispenser)"},
                {"timestamp": 2, "action": "place_obj_on_counter()"},
            ],
            [
                {"timestamp": 3, "action": "pickup(egg,counter)"},
                {"timestamp": 4, "action": "put_obj_in_utensil(pot0)"},
                {"timestamp": 5, "action": "cook(pot0)"},
                {"timestamp": 6, "action": "pickup(boiled_egg,pot0)"},
                {"timestamp": 7, "action": "deliver_soup()"},
            ],
        ],
        "content": [],
    }
    path.write_text(json.dumps(episode))
    return path


def _write_fill_dish_episode(tmp_path):
    path = tmp_path / "fill_dish_episode.json"
    episode = {
        "total_timestamp": list(range(8)),
        "total_order_finished": ["filled_egg"],
        "total_score": 20,
        "total_action_list": [
            [
                {"timestamp": 1, "action": "pickup(dish,dish_dispenser)"},
                {"timestamp": 5, "action": "fill_dish_with_food(pot0)"},
                {"timestamp": 6, "action": "deliver_soup()"},
            ],
            [
                {"timestamp": 1, "action": "pickup(egg,ingredient_dispenser)"},
                {"timestamp": 2, "action": "put_obj_in_utensil(pot0)"},
                {"timestamp": 3, "action": "cook(pot0)"},
            ],
        ],
        "content": [],
    }
    path.write_text(json.dumps(episode))
    return path


def test_strips_rollout_tracks_counter_slots_and_delivery(tmp_path):
    episode = CollabEpisode.from_json(str(_write_simple_episode(tmp_path)))

    rollout = strips_rollout(episode)

    assert [step.timestamp for step in rollout] == [1, 2, 3, 4, 5, 6, 7]

    place_step = rollout[1]
    assert place_step.grounded_action == "(place-on-counter a0 egg_001 counter_slot1)"
    assert "(counter-at egg_001 counter_slot1)" in place_step.atoms_after
    assert "(handempty a0)" in place_step.atoms_after

    pickup_counter_step = rollout[2]
    assert pickup_counter_step.grounded_action == "(pickup-from-counter a1 egg_001 counter_slot1)"
    assert "(slot-clear counter_slot1)" in pickup_counter_step.atoms_after
    assert "(holding a1 egg_001)" in pickup_counter_step.atoms_after

    assert "(delivered boiled_egg_001)" in rollout[-1].atoms_after


def test_grounded_action_effects_match_state_deltas(tmp_path):
    episode = CollabEpisode.from_json(str(_write_simple_episode(tmp_path)))

    rollout = strips_rollout(episode)

    for step in rollout:
        recomputed = (step.atoms_before - step.del_effects) | step.add_effects
        assert recomputed == step.atoms_after


def test_problem_domain_and_plan_renderers_emit_expected_pddl(tmp_path):
    episode = CollabEpisode.from_json(str(_write_simple_episode(tmp_path)))
    rollout = strips_rollout(episode)

    domain_text = render_domain_pddl()
    problem_text = render_problem_pddl("simple_episode", rollout)
    plan_text = render_plan_text(rollout)

    assert "(:action place-on-counter" in domain_text
    assert "(:action pickup-from-counter" in domain_text
    assert "a0 a1 - agent" in problem_text
    assert "counter_slot1 - counter_slot" in problem_text
    assert "egg_001 boiled_egg_001 - item" in problem_text
    assert "(utensil-empty pot0)" in problem_text
    assert "(handempty a0)" in problem_text
    assert "(delivered boiled_egg_001)" in problem_text
    assert "(pickup-from-dispenser a0 egg_001 ingredient_dispenser)" in plan_text
    assert "(deliver a1 boiled_egg_001)" in plan_text


def test_fill_dish_export_models_real_state_change_without_none_placeholders(tmp_path):
    episode = CollabEpisode.from_json(str(_write_fill_dish_episode(tmp_path)))

    rollout = strips_rollout(episode)
    domain_text = render_domain_pddl()
    problem_text = render_problem_pddl("fill_dish_episode", rollout)
    plan_text = render_plan_text(rollout)

    fill_step = next(step for step in rollout if step.raw_action == "fill_dish_with_food(pot0)")
    assert fill_step.grounded_action == (
        "(fill-dish-from-utensil a0 dish_001 egg_001 filled_dish_001 pot0)"
    )
    assert "(holding a0 filled_dish_001)" in fill_step.atoms_after
    assert "(utensil-empty pot0)" in fill_step.atoms_after
    assert " none)" not in plan_text
    assert "(:action fill-dish-from-utensil" in domain_text
    assert "filled_dish_001 - item" in problem_text


def test_strict_validator_reports_hand_occupancy_violation(tmp_path):
    scenario_a = "/Users/ashishrajshekhar/Desktop/interdependence-overcooked/test_data/boiled_corn_slices/experiment_test_scenario_A_level2.json"
    episode = CollabEpisode.from_json(scenario_a)
    rollout = strips_rollout(episode)

    report = validate_rollout_strict(rollout)

    assert report["strictly_valid"] is False
    assert report["first_invalid_step"] == 7
    assert report["violations"], "Expected at least one strict validation violation"
    first = report["violations"][0]
    assert first["step_index"] == 7
    assert first["category"] == "hand_occupancy_violation"
    assert "(handempty a1)" in first["missing_preconditions"]
