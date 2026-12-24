"""Tests for the on-call task view (rcaeval-agent export --on-call): nothing the agent sees gives the fault start away."""
import json
import os
from os.path import join
from types import SimpleNamespace

import pandas as pd
import pytest

from agent_synthetic import INJECT, make_dataset
from RCAEval.agent import react
from RCAEval.agent.export import AFTER_ALERT, ALERT_DELAY, BEFORE_ALERT, crop, export, on_call_window
from RCAEval.agent.prompt import SYSTEM_PROMPTS, full_prompt
from RCAEval.agent.toolkit import CaseToolkit, to_seconds, tools_for


@pytest.fixture
def on_call(tmp_path):
    data_root = make_dataset(str(tmp_path / "raw"), faults=(("cartservice", "cpu"),))
    task_dir, answers_path = export("re2-ob", out_dir=str(tmp_path / "out"), data_root=data_root, on_call=True)
    answer = json.loads(open(answers_path).readline())
    return join(task_dir, "cases", answer["case_id"]), answer


def test_the_fault_has_no_fixed_place_in_the_window():
    # at a fixed distance from the alert or the file edges, the start could be worked out
    last = INJECT + 720
    windows = [on_call_window(f"re2-ob-{i:04d}", INJECT, last) for i in range(200)]
    delays = [alert - INJECT for alert, _, _ in windows]
    assert ALERT_DELAY[0] <= min(delays) < 120 and 420 < max(delays) <= ALERT_DELAY[1]
    positions = [(INJECT - start) / (end - start) for _, start, end in windows]
    assert max(positions) - min(positions) > 0.4
    for alert, start, end in windows:
        assert INJECT - start >= 120 and BEFORE_ALERT[0] <= alert - start <= BEFORE_ALERT[1]
        assert AFTER_ALERT[0] <= end - alert <= AFTER_ALERT[1] and end <= last
    assert windows == [on_call_window(f"re2-ob-{i:04d}", INJECT, last) for i in range(200)]


def test_every_file_is_cut_to_the_window(on_call):
    case_dir, _ = on_call
    task = json.load(open(join(case_dir, "task.json")))
    columns = {"logs.csv": "timestamp", "traces.csv": "startTime"}
    checked = 0
    for name in os.listdir(case_dir):
        if name.endswith(".csv"):
            t = to_seconds(pd.read_csv(join(case_dir, name))[columns.get(name, "time")])
            assert len(t) and t.min() >= task["window"]["start"] and t.max() <= task["window"]["end"], name
            checked += 1
    assert checked == 6


def test_a_gap_at_the_cut_keeps_the_value_from_before_it(tmp_path):
    # the toolkit fills what is left with 0, so an unfilled gap at the cut would look like a jump
    (tmp_path / "in.csv").write_text("time,cart_cpu\n100,5\n101,\n102,\n103,6\n")
    crop(tmp_path / "in.csv", tmp_path / "out.csv", 101, 103)
    assert pd.read_csv(tmp_path / "out.csv")["cart_cpu"].tolist() == [5, 5, 6]


@pytest.mark.parametrize("version", sorted(SYSTEM_PROMPTS))
def test_nothing_the_agent_reads_names_the_start(on_call, version):
    case_dir, answer = on_call
    toolkit = CaseToolkit(case_dir)
    text = " ".join([full_prompt(toolkit.task, version), json.dumps(toolkit.call("describe_case")),
                     json.dumps(tools_for(toolkit.task)),
                     json.dumps(toolkit.call("get_metric", {"name": "cartservice_cpu", "points": 1})),
                     open(join(case_dir, "task.json")).read()])
    assert answer["inject_time"] == INJECT and str(INJECT) not in text
    for word in ("inject", "standard_window", "standard window", "known time"):
        assert word not in text, word


def test_the_reference_agent_solves_an_on_call_case(on_call):
    seen = []

    def completion(**kwargs):
        seen.append(kwargs)
        name, args = [("rank_anomalies", {"modality": "metrics"}), ("submit", {"ranks": ["cartservice_cpu"]})][len(seen) - 1]
        call = SimpleNamespace(id=str(len(seen)), function=SimpleNamespace(name=name, arguments=json.dumps(args)))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[call]))],
                               usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))

    prediction, records = react.run_case(on_call[0], "test/model", completion=completion, cost=lambda r: 0.0)
    assert prediction["ranks"] == ["cartservice_cpu"]
    assert all(r["ok"] for r in records if r["type"] == "tool_call")
    assert "inject" not in json.dumps([seen[0]["messages"][:2], seen[0]["tools"]])
