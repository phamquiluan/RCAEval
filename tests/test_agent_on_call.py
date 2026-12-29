"""Tests for the on-call task view (rcaeval-agent export --on-call): nothing the agent sees gives the fault start away."""
import hashlib
import json
import os
from os.path import join
from types import SimpleNamespace

import pandas as pd
import pytest

from agent_synthetic import INJECT, exported_case, make_dataset
from RCAEval.agent import react
from RCAEval.agent.export import AFTER_ALERT, ALERT_DELAY, BEFORE_ALERT, crop, export, on_call_window
from RCAEval.agent.prompt import SYSTEM_PROMPTS, full_prompt
from RCAEval.agent.toolkit import CaseToolkit, to_seconds, tools_for


def export_on_call(tmp_path):
    data_root = make_dataset(str(tmp_path / "raw"), faults=(("cartservice", "cpu"),), before=720, after=720)
    task_dir, answers_path = export("re2-ob", out_dir=str(tmp_path / "out"), data_root=data_root, on_call=True)
    answer = json.loads(open(answers_path).readline())
    return join(task_dir, "cases", answer["case_id"]), answer


@pytest.fixture
def on_call(tmp_path):
    return export_on_call(tmp_path)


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


def test_the_draw_cannot_be_redone_from_what_the_agent_knows(on_call):
    # a seed the agent can see gives the start; the source path is worse, as trying the public list of paths
    # until the window matches gives the answer itself
    case_dir, answer = on_call
    task = json.load(open(join(case_dir, "task.json")))
    drawn = (task["alert_time"], task["window"]["start"], task["window"]["end"])
    known = [task["case_id"], task["dataset"], answer["source"], f"{task['dataset']}:{answer['source']}",
             open(join(case_dir, "metrics.csv")).read()]
    known += [hashlib.sha256(k.encode()).hexdigest() for k in known]
    for seed in known:
        assert on_call_window(seed, INJECT, INJECT + 719) != drawn, seed[:80]


def test_a_case_too_short_to_hide_the_start_stops_the_export(tmp_path):
    # its file would begin at the original first row, a fixed time before the fault (most of RE1)
    data_root = make_dataset(str(tmp_path / "raw"), before=100, after=720)
    out = tmp_path / "out"
    export("re1-ob", out_dir=str(out), data_root=data_root)
    with pytest.raises(ValueError, match="2 of 2 cases"):
        export("re1-ob", out_dir=str(out), data_root=data_root, on_call=True, force=True)
    assert (out / "re1-ob" / "manifest.json").exists()  # stopped before replacing the earlier export


def test_the_agent_can_move_the_split(monkeypatch, tmp_path):
    monkeypatch.setattr("RCAEval.agent.export.ALERT_DELAY", (480, 480))  # most of "before" is faulty
    toolkit = CaseToolkit(export_on_call(tmp_path)[0])
    alert = toolkit.task["alert_time"]

    def shift(**split):
        m = toolkit.call("get_metric", {"name": "cartservice_cpu", **split})
        return m["split"], m["after"]["mean"] - m["before"]["mean"]

    assert shift()[0] == alert and shift() == shift(split=alert)
    assert shift(split=INJECT)[1] == pytest.approx(9, abs=0.1)
    assert shift()[1] < shift(split=INJECT)[1]
    for modality, name in (("metrics", "cartservice_cpu"), ("logs", "checkoutservice_1"),
                           ("trace_latency", "cartservice_GetCart"), ("trace_errors", "cartservice_GetCart")):
        score = {s: next(r["score"] for r in toolkit.call("rank_anomalies", {"modality": modality, "split": s})["ranked"]
                         if r["name"] == name) for s in (INJECT, alert)}
        assert score[INJECT] > score[alert], modality
    errors = toolkit.call("search_logs", {"pattern": "refused", "split": INJECT})["groups"][0]
    assert errors["before"] == 0 < toolkit.call("search_logs", {"pattern": "refused"})["groups"][0]["before"]
    cart = toolkit.call("trace_summary", {"service": "cartservice", "split": INJECT})["rows"][0]
    assert cart["before"]["errors"] == 0 < cart["after"]["errors"]

    assert "inside the window" in toolkit.call("get_metric", {"name": "cartservice_cpu", "split": 5})["error"]
    standard = CaseToolkit(exported_case(tmp_path / "standard")[0])
    assert "unknown argument" in standard.call("get_metric", {"name": "cartservice_cpu", "split": INJECT})["error"]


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
