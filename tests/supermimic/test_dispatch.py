import sys

import pytest

from scripts.reinforcement_learning import cli


def test_legacy_mimic_name_does_not_match_specialized_families():
    task = "Cyclo-Mimic-K1-Rev1-Dance1"
    assert cli.route_command("train", [task]) == [task]


def test_mismatched_algorithm_rejected_before_import(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--algorithm", "beyondmimic", "Cyclo-SuperMimic-GenCoord-K1-Rev1-001"],
    )
    with pytest.raises(SystemExit) as error:
        cli.route_command("train")
    assert error.value.code == 2


def test_wrong_runtime_has_setup_hint(monkeypatch):
    monkeypatch.setattr(cli, "version", lambda name: "1.6.0")
    with pytest.raises(SystemExit, match="requires mjlab 1.6.1; found 1.6.0"):
        cli.route_command("train", ["Cyclo-SuperMimic-GenCoord-K1-Rev1-001"])


def test_common_runtime_registers_existing_tasks():
    import source.tasks  # noqa: F401

    from mjlab.tasks.registry import list_tasks

    assert "Cyclo-BeyondMimic-K1-Rev1-Dance1" in list_tasks()
    assert not any(task.startswith("Cyclo-Mimic-") for task in list_tasks())
    assert "Cyclo-Velocity-Flat-K1-Rev1-v0" in list_tasks()
    for revision in ("Rev1", "Rev2", "Rev3"):
        for representation in ("GenCoord", "MaxCoord"):
            assert f"Cyclo-SuperMimic-{representation}-K1-{revision}-001" in list_tasks()
    assert not any(task.startswith("Cyclo-BlinkMimic-") for task in list_tasks())


def test_supermimic_wrong_python_rejected(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(sys, "version_info", (3, 13))
        with pytest.raises(SystemExit, match="requires Python 3.12"):
            cli.route_command("play", ["Cyclo-SuperMimic-GenCoord-K1-Rev1-001"])


def test_shared_runtime_is_accepted(monkeypatch):
    monkeypatch.setattr(cli, "version", lambda name: "1.6.1")
    cli.require_runtime()


def test_blinkmimic_listing_reads_registered_configs(monkeypatch, capsys):
    family = "blinkmimic"
    from importlib import import_module

    registry = import_module(f"source.tasks.{family}.config").TASKS
    name = f"Cyclo-{family}-Custom"
    monkeypatch.setitem(registry, name, next(iter(registry.values())))
    monkeypatch.setattr(sys, "argv", ["train.py", "--list-tasks", "--algorithm", family])
    assert cli.route_command("train") is None
    assert name in capsys.readouterr().out


@pytest.mark.parametrize("family", ["BeyondMimic", "SuperMimic"])
def test_listing_includes_new_registered_tasks(family, monkeypatch, capsys):
    from mjlab.tasks import registry
    import source.tasks  # noqa: F401

    name = f"Cyclo-{family}-K1-Rev1-NewMotion"
    monkeypatch.setitem(
        registry._REGISTRY, name,
        registry._REGISTRY["Cyclo-BeyondMimic-K1-Rev1-Dance1"],
    )
    monkeypatch.setattr(sys, "argv", ["train.py", "--list-tasks", "--algorithm", family.lower()])
    assert cli.route_command("train") is None
    assert name in capsys.readouterr().out


@pytest.mark.parametrize("action", ["train", "play"])
@pytest.mark.parametrize("family", ["blinkmimic", "supermimic"])
def test_dispatch_forwards_arguments_without_mutating_argv(action, family, monkeypatch):
    import types

    task = f"Cyclo-{'BlinkMimic' if family == 'blinkmimic' else 'SuperMimic'}-K1-Rev1"
    arguments = [task, "--help"]
    original = list(arguments)
    process_args = ["unrelated-entry.py", "untouched"]
    monkeypatch.setattr(sys, "argv", process_args)
    module = types.ModuleType(f"source.tasks.{family}.cli")
    calls = []
    module.main = lambda *args: calls.append(args)
    monkeypatch.setitem(sys.modules, module.__name__, module)

    assert cli.route_command(action, arguments) is None
    expected = (action, arguments) if family == "blinkmimic" else ([action, *arguments],)
    assert calls == [expected]
    assert arguments == original
    assert sys.argv is process_args
    assert sys.argv == ["unrelated-entry.py", "untouched"]


@pytest.mark.parametrize("task", ["Cyclo-BeyondMimic-K1-Rev1-Dance1", "Cyclo-Velocity-Flat-K1-Rev1-v0"])
def test_shared_options_removed_before_default_backend(task, monkeypatch):
    monkeypatch.setattr(cli, "require_runtime", lambda: None)
    options = [task, "--help"]
    if "BeyondMimic" in task:
        options = ["--algorithm", "beyondmimic", *options]
    original = list(options)
    monkeypatch.setattr(sys, "argv", ["train.py", *options])
    process_args = sys.argv
    remaining = cli.route_command("train", options)

    assert remaining == [task, "--help"]
    assert options == original
    assert sys.argv is process_args
    assert sys.argv == ["train.py", *options]



@pytest.mark.parametrize("revision", [2, 3])
def test_revision_counterparts_use_own_geometry_and_matching_motion_libraries(revision):
    from importlib import import_module

    from mjlab.tasks.registry import list_tasks, load_env_cfg
    from source.tasks.blinkmimic.config import TASKS as blinkmimic_tasks
    from source.tasks.supermimic.config import register_tasks

    load_spec = getattr(
        import_module(f"source.assets.robots.ai_sapiens.k1_rev{revision}"), f"load_k1_rev{revision}_spec"
    )
    register_tasks()
    for task in list_tasks():
        if "-K1-Rev1-" in task:
            for play in (False, True):
                cfg = load_env_cfg(task.replace("-Rev1-", f"-Rev{revision}-"), play=play)
                assert cfg.scene.entities["robot"].spec_fn is load_spec
    for task, cfg in blinkmimic_tasks.items():
        if "-K1-Rev1-" in task:
            name = task.replace("-Rev1-", f"-Rev{revision}-")
            from source import SRC_PATH
            motion_root = SRC_PATH / "assets/motions"
            expected = tuple(motion_root / f"K1_rev{revision}" / path.relative_to(motion_root / "K1_rev1")
                             for path in cfg.motion_paths)
            assert blinkmimic_tasks[name].motion_paths == expected
            assert all(path.is_file() for path in expected)
            # BlinkMimic wraps the revision spec to simplify collision hulls.
            robot = blinkmimic_tasks[name].robot_factory()
            assert robot.robot_cfg().spec_fn().modelname == f"k1_rev{revision}"
