"""
export_strips.py
----------------
Standalone CLI for exporting existing Collab-Overcooked JSON logs to
PDDL/STRIPS artifacts without affecting the analysis pipeline.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from collab_log_parser import CollabEpisode
from pddl_writer import render_domain_pddl, render_plan_text, render_problem_pddl
from pddl_validator import validate_rollout_strict
from strips_rollout import strips_rollout


def _iter_logs(log_path: str = None, log_dir: str = None):
    if log_path:
        yield log_path
        return

    for root, _, files in os.walk(log_dir):
        for name in sorted(files):
            if name.endswith(".json"):
                yield os.path.join(root, name)


def _safe_stem(path: str) -> str:
    return Path(path).stem.replace(".", "_")


def export_log(log_path: str, output_dir: str, strict: bool = False, on_invalid: str = "report") -> Path:
    episode = CollabEpisode.from_json(log_path)
    rollout = strips_rollout(episode)
    episode_dir = Path(output_dir) / _safe_stem(log_path)
    episode_dir.mkdir(parents=True, exist_ok=True)

    (episode_dir / "domain.pddl").write_text(render_domain_pddl())
    (episode_dir / "problem.pddl").write_text(
        render_problem_pddl(_safe_stem(log_path), rollout)
    )
    (episode_dir / "plan.txt").write_text(render_plan_text(rollout))
    if strict:
        report = validate_rollout_strict(rollout, on_invalid=on_invalid)
        (episode_dir / "validation_report.json").write_text(json.dumps(report, indent=2))
        if on_invalid == "fail" and not report["strictly_valid"]:
            first = report["violations"][0]
            raise RuntimeError(
                f"Strict validation failed at step {first['step_index']}: "
                f"{first['grounded_action']} missing={first['missing_preconditions']}"
            )
    return episode_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export existing Collab-Overcooked logs to STRIPS/PDDL artifacts."
    )
    parser.add_argument("--log", help="Path to one experiment JSON file.")
    parser.add_argument("--log_dir", help="Directory of experiment JSON files.")
    parser.add_argument(
        "--output_dir",
        default="exports/strips",
        help="Output directory for exported artifacts.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Run strict step-by-step validation and emit validation_report.json.",
    )
    parser.add_argument(
        "--on_invalid",
        choices=["report", "fail"],
        default="report",
        help="Behavior when strict validation finds invalid steps.",
    )
    args = parser.parse_args()

    if bool(args.log) == bool(args.log_dir):
        parser.error("Provide exactly one of --log or --log_dir.")

    exported = []
    for log_path in _iter_logs(args.log, args.log_dir):
        exported.append(export_log(log_path, args.output_dir, strict=args.strict, on_invalid=args.on_invalid))

    print(f"Exported {len(exported)} episode(s) to {args.output_dir}")


if __name__ == "__main__":
    main()
