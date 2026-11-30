"""Terminal formatting preserves upstream metrics and the original log."""

from io import StringIO

import pytest

from source.tasks.blinkmimic.cli import format_progress


PROGRESS = (
    "it 50 | 0.033 h | wm 1.2172 e8 2.7447 | pi -1.487 v 0.0651 "
    "imag_r 0.372 surv 0.524 | sim_r 0.503 ep_len 42.8 ep_ret 0.529 "
    "term 0.87 | 0.42 it/s\n"
)


def test_progress_preserves_all_metric_values():
    output = format_progress(PROGRESS)
    assert "Learning iteration 50" in output
    fields = dict(line.strip().split(": ", 1) for line in output.splitlines() if ": " in line)
    assert fields == {
        "World model loss": "1.2172",
        "World model error (8 steps)": "2.7447",
        "Policy loss": "-1.487",
        "Value loss": "0.0651",
        "Imagined reward": "0.372",
        "Imagined survival": "0.524",
        "Simulation reward": "0.503",
        "Mean episode length": "42.8",
        "Normalized episode return": "0.529",
        "Termination fraction": "0.87",
        "Iterations / second": "0.42",
        "Time elapsed (h)": "0.033",
    }


@pytest.mark.parametrize("line", [
    "cuda_graph: captured policy_update in 0.1 s, 8.9 GB reserved\n",
    "--lr_decay_ret: training return 0.819 >= 0.75 at it 300\n",
    "RuntimeError: CUDA out of memory\n",
    PROGRESS.replace("wm 1.2172", "wm_loss 1.2172"),
    PROGRESS.rstrip() + " | new_metric 2\n",
    "it 50 | partial output",
    "\n",
])
def test_unrecognized_output_is_unchanged(line):
    assert format_progress(line) == line


def test_nonfinite_metrics_remain_visible():
    output = format_progress(PROGRESS.replace("wm 1.2172", "wm nan").replace("v 0.0651", "v inf"))
    assert "World model loss: nan" in output
    assert "Value loss: inf" in output


def test_forwarding_changes_only_terminal_output(capsys):
    from source.tasks.blinkmimic.cli import forward_worker_output

    warning = "WARNING: example\n"
    original = warning + PROGRESS + "final fragment"
    log = StringIO()
    forward_worker_output(StringIO(original), log)
    assert log.getvalue() == original
    assert capsys.readouterr().out == warning + format_progress(PROGRESS) + "final fragment"
