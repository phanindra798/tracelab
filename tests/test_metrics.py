from tracelab.analysis.metrics import summarize
from tracelab.envs.symbolic import SymbolicTabletop
from tracelab.harness.agent import redact, run_episode
from tracelab.policies.oracle import OraclePolicy


def test_infrastructure_errors_are_excluded_from_rates():
    env = SymbolicTabletop()
    ok = run_episode(env, OraclePolicy(env), "pick_place/train/0")
    cut = run_episode(env, OraclePolicy(env), "pick_place/train/1")
    cut.outcome.termination, cut.outcome.success = "error", False
    s = summarize([ok, cut])
    assert s["n_episodes"] == 1 and s["success_rate"] == 1.0
    assert s["n_infra_errors"] == 1 and s["infra_error_task_ids"] == ["pick_place/train/1"]


def test_redact_removes_account_ids_and_keys():
    text = redact("limit in organization org_01abcXYZ for key gsk_ABCDEFGHijkl1234")
    assert "org_01abcXYZ" not in text and "ABCDEFGH" not in text


def test_give_up_after_reaching_the_goal_is_counted():
    from test_classify import run, solution

    from tracelab.skills.schemas import ToolCall

    quit_ = ToolCall(name="give_up", args={"reason": "r"})
    s = summarize([run([*solution(), quit_]), run([quit_])])
    assert s["give_ups"] == 2 and s["give_ups_at_goal"] == 1 and s["success"] == 1
