import subprocess
import sys

import pytest

from scripts.reinforcement_learning import cli

TASK = "Cyclo-InHandRotationWorldModel-TennisSpin-HX5-Rev3-001"
FAMILY = "in_hand_rotation_world_model"


def test_task_prefix_routes_to_the_family_cli(monkeypatch):
    from source.tasks.in_hand_rotation_world_model import cli as family_cli

    calls = []
    monkeypatch.setattr(cli, "version", lambda name: "1.6.1")
    monkeypatch.setattr(family_cli, "main", lambda action, argv: calls.append((action, argv)))
    assert cli.route_command("train", [TASK, "--envs", "8"]) is None
    assert calls == [("train", [TASK, "--envs", "8"])]


def test_mismatched_algorithm_rejected_before_import(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py", "--algorithm", "supermimic", TASK])
    with pytest.raises(SystemExit) as error:
        cli.route_command("train")
    assert error.value.code == 2


def test_listing_shows_the_registered_task(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["train.py", "--list-tasks", "--algorithm", FAMILY])
    assert cli.route_command("train") is None
    assert TASK in capsys.readouterr().out


def test_export_dispatch_knows_the_family():
    from scripts.reinforcement_learning import export

    assert export.EXPORTERS[FAMILY] == "source.tasks.in_hand_rotation_world_model.export"


def test_task_listing_does_not_import_the_learner_packages():
    code = (
        "import sys; from source.tasks.in_hand_rotation_world_model.config import TASKS; "
        "assert TASKS; assert not {'wuji_mjlab', 'in_hand_rotation_mjlab'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_submodule_has_setup_hint(monkeypatch):
    import source.tasks.in_hand_rotation_world_model as package

    missing = package.REPO_ROOT / "third_party/not_checked_out/src"
    monkeypatch.setattr(package, "THIRD_PARTY_SRC", (package.REPO_ROOT / "third_party/wuji_mjlab/src", missing))
    with pytest.raises(SystemExit, match="git submodule update --init third_party/not_checked_out"):
        package.require_third_party()
