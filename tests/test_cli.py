import json

import pytest

from tracelab.cli import main
from tracelab.traces.writer import read_traces


def test_config_file_with_flag_override_and_repeats(tmp_path, capsys):
    config = tmp_path / "c.yaml"
    config.write_text("policy: careful\nfaults: high\nfamilies: stack\nn: 2\nrepeats: 2\n")
    args = ["run", "--config", str(config), "--n", "1", "--out-dir", str(tmp_path), "--run-id", "r"]
    assert main(args) == 0
    traces = list(read_traces(tmp_path / "r" / "traces.jsonl"))
    assert [(t.task.task_id, t.env.episode_seed) for t in traces] == [
        ("stack/train/0", 0),
        ("stack/train/0", 1),
    ]
    assert traces[0].env.faults.silent_fail_p > 0
    saved = json.loads((tmp_path / "r" / "config.json").read_text())
    assert saved["policy"] == "careful" and saved["n"] == 1


def test_tasks_option_selects_exact_tasks(tmp_path):
    ids = "stack/val/3,pick_place/val/1"
    args = ["run", "--policy", "oracle", "--tasks", ids, "--out-dir", str(tmp_path)]
    assert main([*args, "--run-id", "r"]) == 0
    traces = read_traces(tmp_path / "r" / "traces.jsonl")
    assert ",".join(t.task.task_id for t in traces) == ids


def test_unknown_config_keys_are_rejected(tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text("polcy: oracle\n")
    with pytest.raises(SystemExit):
        main(["run", "--config", str(config)])
