import re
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


def test_train_and_environment_listings_show_the_same_hx5_tasks(capsys):
    from scripts.list_envs import list_environments

    task_id = re.compile(r"Cyclo-[\w-]*HX5[\w-]*")
    assert cli.route_command("train", ["--list-tasks"]) is None
    train_tasks = set(task_id.findall(capsys.readouterr().out))
    assert TASK in train_tasks

    assert list_environments("HX5") == len(train_tasks)
    assert set(task_id.findall(capsys.readouterr().out)) == train_tasks


def test_export_dispatch_knows_the_family():
    from scripts.reinforcement_learning import export

    assert export.EXPORTERS[FAMILY] == "source.tasks.in_hand_rotation_world_model.export"


def test_task_listing_does_not_import_the_learner():
    code = (
        "import sys; from source.tasks.in_hand_rotation_world_model.config import TASKS; "
        "assert TASKS; assert 'source.tasks.in_hand_rotation_world_model.training.networks' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
