"""Parallel runs, --resume, --max-minutes, compare, label, and the checks for Ollama."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tracelab.cli import main
from tracelab.traces.writer import TraceWriter, read_traces


def run(tmp_path, run_id, *args):
    return main(["run", "--out-dir", str(tmp_path), "--run-id", run_id, *args])


def key(t):
    return t.task.task_id, t.env.episode_seed


def results(tmp_path, run_id):
    traces = read_traces(tmp_path / run_id / "traces.jsonl")
    return {key(t): [s.true_state_hash for s in t.steps] for t in traces}


@pytest.mark.parametrize("policy", ["careful", "random"])
def test_parallel_runs_give_the_same_episodes(tmp_path, policy):
    args = ["--policy", policy, "--faults", "high", "--n", "2", "--repeats", "2"]
    run(tmp_path, "one", *args)
    run(tmp_path, "four", *args, "--workers", "4")
    assert len(results(tmp_path, "one")) == 20
    assert results(tmp_path, "one") == results(tmp_path, "four")


def test_families_take_turns(tmp_path):
    run(tmp_path, "r", "--policy", "oracle", "--n", "2")
    ids = [t.task.task_id for t in read_traces(tmp_path / "r" / "traces.jsonl")]
    assert len({i.split("/")[0] for i in ids[:5]}) == 5


def test_resume_runs_only_what_is_missing_and_keeps_failed_attempts(tmp_path):
    args = ["--policy", "careful", "--n", "2"]
    run(tmp_path, "r", *args)
    path = tmp_path / "r" / "traces.jsonl"
    full = list(read_traces(path))
    full[0].outcome.termination = "error"  # as if the API had failed in this episode
    path.unlink()
    writer = TraceWriter(path)
    for t in full[:4]:
        writer.write(t)
    run(tmp_path, "r", *args, "--resume")
    after = list(read_traces(path))
    assert sorted(map(key, after)) == sorted(map(key, full))
    assert [t.episode_id for t in after[:3]] == [t.episode_id for t in full[1:4]]
    failed = list(read_traces(tmp_path / "r" / "infra_errors.jsonl"))
    assert [t.episode_id for t in failed] == [full[0].episode_id]


def test_resume_refuses_other_settings(tmp_path):
    run(tmp_path, "r", "--policy", "careful", "--n", "1")
    with pytest.raises(SystemExit, match="faults"):
        run(tmp_path, "r", "--policy", "careful", "--n", "1", "--faults", "high", "--resume")


def test_an_existing_run_is_never_overwritten(tmp_path):
    run(tmp_path, "r", "--policy", "oracle", "--n", "1")
    with pytest.raises(FileExistsError):
        run(tmp_path, "r", "--policy", "oracle", "--n", "1")


def test_time_limit_stops_early(tmp_path, capsys):
    run(tmp_path, "r", "--policy", "oracle", "--n", "2", "--max-minutes", "0.0000001")
    assert "use --resume" in capsys.readouterr().out


def test_label_and_compare(tmp_path, capsys):
    run(tmp_path, "a", "--policy", "random", "--faults", "high", "--n", "4")
    run(tmp_path, "b", "--policy", "careful", "--faults", "high", "--n", "4")
    capsys.readouterr()
    main(["label", str(tmp_path / "a")])
    rows = [json.loads(x) for x in (tmp_path / "a" / "labels.jsonl").read_text().splitlines()]
    failed = [t for t in read_traces(tmp_path / "a" / "traces.jsonl") if not t.outcome.success]
    assert len(rows) == len(failed)
    main(["compare", str(tmp_path / "a"), str(tmp_path / "b")])
    text = capsys.readouterr().out
    assert "20 shared episodes" in text and "false claim" in text


# ---------- a fake Ollama server ----------


class FakeOllama(BaseHTTPRequestHandler):
    context = 16384
    always_fail = False
    broken_call = False  # answer the next real request with a parser error
    requests: list = []

    def log_message(self, *args):
        pass

    def _send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        assert self.path == "/api/ps"
        m = {"name": "tiny:4b", "model": "tiny:4b", "size": 100, "size_vram": 80}
        m |= {"context_length": self.context, "digest": "abc", "details": {}}
        self._send(200, {"models": [m]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cls = type(self)
        cls.requests.append(body)
        if cls.always_fail and "tools" in body:
            return self._send(500, {"error": {"message": "out of memory", "type": "api_error"}})
        if cls.broken_call and "tools" in body:
            cls.broken_call = False
            error = {"message": "XML syntax error on line 2: unexpected EOF", "type": "api_error"}
            return self._send(500, {"error": error})
        call = {"name": "give_up", "arguments": '{"reason": "r"}'}
        msg = {"role": "assistant", "content": "", "reasoning": "Hmm."}
        msg["tool_calls"] = [{"id": "c1", "type": "function", "function": call}]
        choice = {"index": 0, "message": msg, "finish_reason": "tool_calls"}
        usage = {"prompt_tokens": 700, "completion_tokens": 20, "total_tokens": 720}
        head = {"id": "x", "object": "chat.completion", "created": 1, "model": "tiny:4b"}
        self._send(200, {**head, "choices": [choice], "usage": usage})


@pytest.fixture
def ollama(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(FakeOllama, "requests", [])
    yield FakeOllama
    server.shutdown()


LLM = ["--policy", "llm", "--provider", "ollama", "--model", "tiny:4b", "--n", "1"]


def test_ollama_run_saves_model_info_and_prints_speed(tmp_path, ollama, capsys):
    run(tmp_path, "r", *LLM, "--reasoning-effort", "none", "--families", "stack")
    config = json.loads((tmp_path / "r" / "config.json").read_text())
    assert config["model_info"]["context_length"] == 16384
    assert config["model_info"]["gpu_share"] == 0.8
    assert ollama.requests[-1]["reasoning_effort"] == "none"
    assert "4850 episodes" in capsys.readouterr().out


def test_ollama_with_a_small_context_is_refused(tmp_path, ollama, monkeypatch):
    monkeypatch.setattr(FakeOllama, "context", 4096)
    with pytest.raises(SystemExit, match="4096"):
        run(tmp_path, "r", *LLM)
    assert not (tmp_path / "r").exists()


def test_slow_model_is_refused(tmp_path, ollama):
    with pytest.raises(SystemExit, match="Too slow"):
        run(tmp_path, "r", *LLM, "--min-speed", "1000000")
    assert not (tmp_path / "r").exists()


def test_run_stops_after_many_errors_in_a_row(tmp_path, ollama, monkeypatch, capsys):
    monkeypatch.setattr(FakeOllama, "always_fail", True)
    args = ["--policy", "llm", "--provider", "ollama", "--model", "tiny:4b", "--n", "6"]
    assert run(tmp_path, "r", *args) == 1
    assert len(results(tmp_path, "r")) == 8  # of 30
    assert "errors in a row" in capsys.readouterr().out


def test_episodes_near_the_context_limit_are_reported(tmp_path, ollama, monkeypatch, capsys):
    monkeypatch.setattr("tracelab.cli.MIN_CONTEXT", 1000)
    monkeypatch.setattr(FakeOllama, "context", 1500)
    run(tmp_path, "r", *LLM, "--families", "stack")
    summary = json.loads((tmp_path / "r" / "summary.json").read_text())
    assert summary["context_nearly_full"] == ["stack/train/0:0"]
    assert "WARNING" in capsys.readouterr().out


def test_ollama_parser_error_is_a_model_failure(tmp_path, ollama, monkeypatch):
    monkeypatch.setattr(FakeOllama, "broken_call", True)
    run(tmp_path, "r", *LLM, "--families", "stack")
    trace = next(read_traces(tmp_path / "r" / "traces.jsonl"))
    assert trace.steps[0].tool_result.error_code == "malformed_tool_call"
    assert trace.outcome.termination == "give_up"


def test_compare_several_runs_at_once(tmp_path, capsys):
    for name, policy in (("a1", "random"), ("a2", "oracle"), ("b1", "random"), ("b2", "oracle")):
        run(tmp_path, name, "--policy", policy, "--n", "1")
    capsys.readouterr()
    main(["compare", f"{tmp_path}/a1,{tmp_path}/a2", f"{tmp_path}/b1,{tmp_path}/b2"])
    assert "10 shared episodes" in capsys.readouterr().out  # 5 tasks x 2 models
