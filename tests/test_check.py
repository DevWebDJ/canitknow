import json

import pytest

from canitknow import Case, CaseError, assert_can_know, check, drop, keep


def lookup_cases():
    return [
        {"name": "empty", "situation": {"text": "not found", "is_error": False}, "decision": "say nothing matched"},
        {"name": "failed", "situation": {"text": "not found", "is_error": True}, "decision": "report failure"},
    ]


def invoice_cases():
    base = {"invoice": "INV-42", "days_overdue": 14}
    return [
        {"name": "not paid", "situation": {**base, "balance_due": 12000, "dispute_open": False}, "decision": "remind"},
        {"name": "paid", "situation": {**base, "balance_due": 0, "dispute_open": False}, "decision": "skip"},
        {"name": "disputed", "situation": {**base, "balance_due": 12000, "dispute_open": True}, "decision": "escalate"},
    ]


def lossy(result):
    return {"text": result["text"]}


def faithful(result):
    return {"text": result["text"], "is_error": result["is_error"]}


# ------------------------------------------------------------ the verdict ----

def test_dropped_flag_makes_the_decision_impossible():
    report = check(lookup_cases(), lossy)
    assert not report.can_know
    assert (report.best_possible, report.total) == (1, 2)
    assert report.score == 0.5
    assert len(report.mixups) == 1
    assert report.mixups[0].sees == {"text": "not found"}
    assert report.mixups[0].cases == ["empty", "failed"]
    assert report.mixups[0].decisions == ["say nothing matched", "report failure"]


def test_keeping_the_flag_makes_it_possible():
    report = check(lookup_cases(), faithful)
    assert report.can_know and report.ok
    assert (report.best_possible, report.total) == (2, 2)
    assert report.mixups == [] and report.lost == [] and not report.fix


def test_same_input_same_decision_is_not_a_problem():
    cases = [
        {"situation": {"text": "not found", "request": 1}, "decision": "say nothing matched"},
        {"situation": {"text": "not found", "request": 2}, "decision": "say nothing matched"},
        {"situation": {"text": "3 results", "request": 3}, "decision": "list them"},
    ]
    report = check(cases, lossy)
    assert report.can_know and report.best_possible == 3


def test_best_possible_counts_the_majority_of_each_group():
    cases = [{"situation": {"text": "x", "n": i}, "decision": d}
             for i, d in enumerate(["a", "a", "a", "b", "c"])]
    report = check(cases, lossy)
    assert (report.best_possible, report.total) == (3, 5)


def test_two_separate_mix_ups_are_both_reported():
    cases = [
        {"name": "a1", "situation": {"text": "A", "flag": 0}, "decision": "x"},
        {"name": "a2", "situation": {"text": "A", "flag": 1}, "decision": "y"},
        {"name": "b1", "situation": {"text": "B", "flag": 0}, "decision": "x"},
        {"name": "b2", "situation": {"text": "B", "flag": 1}, "decision": "y"},
    ]
    report = check(cases, lossy)
    assert [c.cases for c in report.mixups] == [["a1", "a2"], ["b1", "b2"]]
    assert report.best_possible == 2
    assert report.fix.fields == ["flag"] and report.fix.best_possible_after == 4


def test_decisions_can_be_any_json_value():
    cases = [
        {"situation": {"text": "x", "k": 1}, "decision": {"action": "send", "to": "a"}},
        {"situation": {"text": "x", "k": 2}, "decision": {"to": "a", "action": "send"}},   # same, reordered
        {"situation": {"text": "x", "k": 3}, "decision": {"action": "skip"}},
    ]
    report = check(cases, lossy)
    assert (report.best_possible, report.total) == (2, 3)


def test_the_agent_input_can_be_a_plain_string():
    report = check(lookup_cases(), lambda r: f"Tool said: {r['text']}")
    assert not report.can_know
    assert report.mixups[0].sees == "Tool said: not found"


def test_key_order_does_not_matter_but_types_do():
    cases = [{"situation": {"a": 1, "b": True}, "decision": "x"},
             {"situation": {"b": 1, "a": 1}, "decision": "y"}]
    assert check(cases, lambda s: s).can_know            # True is not 1
    cases[1]["situation"] = {"b": True, "a": 1}
    assert not check(cases, lambda s: s).can_know        # same content, different order


# ----------------------------------------------------- where it got lost ----

def merge_tools(record):
    return {k: v for k, v in record.items() if k != "dispute_open"}


def summarize(record):
    return {"invoice": record["invoice"], "days_overdue": record["days_overdue"]}


def test_report_names_the_step_that_dropped_each_field():
    report = check(invoice_cases(), [merge_tools, summarize])
    assert [(s.name, s.best_possible, s.dropped) for s in report.steps] == [
        ("your data", 3, []),
        ("merge_tools", 2, ["dispute_open"]),
        ("summarize", 1, ["balance_due"]),
    ]
    lost = {(x.field, x.dropped_by): x for x in report.lost}
    assert set(lost) == {("dispute_open", "merge_tools"), ("balance_due", "summarize")}
    assert lost[("dispute_open", "merge_tools")].between == [("not paid", "disputed")]
    assert lost[("dispute_open", "merge_tools")].values == (False, True)
    assert sorted(lost[("balance_due", "summarize")].between) == [("not paid", "paid"), ("paid", "disputed")]


def test_steps_can_be_named_pairs_or_a_dict_and_lambdas_get_numbers():
    by_pairs = check(invoice_cases(), [("merge", merge_tools), ("shorten", summarize)])
    assert [s.name for s in by_pairs.steps] == ["your data", "merge", "shorten"]
    by_dict = check(invoice_cases(), {"merge": merge_tools, "shorten": summarize})
    assert [s.name for s in by_dict.steps] == ["your data", "merge", "shorten"]
    by_lambda = check(lookup_cases(), [lambda r: r, lambda r: {"text": r["text"]}])
    assert [s.name for s in by_lambda.steps] == ["your data", "step 1", "step 2"]


def test_a_step_cannot_change_the_callers_data():
    cases = lookup_cases()

    def destructive(result):
        result.pop("is_error")
        return result

    check(cases, destructive)
    assert cases[0]["situation"] == {"text": "not found", "is_error": False}


# ------------------------------------------------------------------ fix ----

def test_fix_is_the_smallest_set_that_separates_everything():
    report = check(invoice_cases(), [merge_tools, summarize])
    assert report.fix.fields == ["balance_due", "dispute_open"]
    assert report.fix.best_possible_after == 3 and report.fix.exact
    assert report.unknowable == []


def test_fix_prefers_cheaper_fields():
    cases = [
        {"situation": {"text": "x", "flag": False, "full_record": {"a": 1}}, "decision": "a"},
        {"situation": {"text": "x", "flag": True, "full_record": {"a": 2}}, "decision": "b"},
    ]
    assert check(cases, lossy, costs={"flag": 5, "full_record.a": 1}).fix.fields == ["full_record.a"]
    assert check(cases, lossy, costs={"flag": 1, "full_record.a": 5}).fix.fields == ["flag"]


def test_fix_only_suggests_allowed_fields():
    cases = [
        {"name": "a", "situation": {"text": "x", "secret": 1, "public": 1}, "decision": "a"},
        {"name": "b", "situation": {"text": "x", "secret": 2, "public": 2}, "decision": "b"},
    ]
    assert check(cases, lossy, fields=["public"]).fix.fields == ["public"]
    blocked = check(cases, lossy, fields=["text"])
    assert not blocked.fix and blocked.unknowable == [] and blocked.blocked == ["public", "secret"]
    assert "your `fields` list leaves them out" in str(blocked) and "not in your system" not in str(blocked)


def test_identical_data_means_the_answer_is_not_in_the_system():
    cases = [
        {"name": "20 kg left", "situation": {"sent_kg": 1000}, "decision": "yes"},
        {"name": "80 kg left", "situation": {"sent_kg": 1000}, "decision": "no"},
    ]
    report = check(cases, lambda s: s)
    assert not report.can_know
    assert not report.fix
    assert report.unknowable == [("20 kg left", "80 kg left")]
    assert report.steps[0].best_possible == 1
    assert "not in your system" in str(report)


def test_partial_fix_when_only_some_pairs_can_be_separated():
    cases = [
        {"name": "a", "situation": {"text": "x", "flag": 0}, "decision": "1"},
        {"name": "b", "situation": {"text": "x", "flag": 1}, "decision": "2"},
        {"name": "c", "situation": {"text": "x", "flag": 1}, "decision": "3"},
    ]
    report = check(cases, lossy)
    assert report.fix.fields == ["flag"] and report.fix.best_possible_after == 2
    assert report.unknowable == [("b", "c")]


def test_add_simulates_showing_a_field():
    assert check(lookup_cases(), lossy, add=["is_error"]).can_know
    partly = check(invoice_cases(), [merge_tools, summarize], add=["balance_due"])
    assert partly.best_possible == 2 and partly.fix.fields == ["dispute_open"]
    with pytest.raises(CaseError, match="no such field"):
        check(lookup_cases(), lossy, add=["nope"])


def test_greedy_search_takes_over_for_many_fields():
    n = 20
    cases = [{"name": f"c{i}", "situation": {"text": "x", **{f"f{j}": int(i == j) for j in range(n)}},
              "decision": f"d{i}"} for i in range(n)]
    report = check(cases, lossy)
    assert not report.fix.exact
    assert report.fix.best_possible_after == n


# ------------------------------------------------------ captured outputs ----

def test_cases_can_carry_what_the_agent_saw():
    cases = [
        {"name": "empty", "situation": {"is_error": False}, "sees": "not found", "decision": "a"},
        {"name": "failed", "situation": {"is_error": True}, "sees": "not found", "decision": "b"},
    ]
    report = check(cases)
    assert not report.can_know
    assert [s.name for s in report.steps] == ["your data", "what the agent sees"]
    assert report.steps[1].dropped == ["is_error"]
    assert report.fix.fields == ["is_error"]


def test_captured_outputs_alone_still_give_a_verdict():
    cases = [{"sees": "not found", "decision": "a"}, {"sees": "not found", "decision": "b"}]
    report = check(cases)
    assert not report.can_know and not report.fix and report.unknowable == []
    assert 'Give each case a "situation"' in str(report)


# ----------------------------------------------------- identifiers trap ----

def test_warns_when_only_an_identifier_tells_cases_apart():
    cases = [
        {"name": "paid", "situation": {"invoice_id": "A", "balance": 0}, "decision": "skip"},
        {"name": "unpaid", "situation": {"invoice_id": "B", "balance": 9}, "decision": "remind"},
    ]
    report = check(cases, lambda s: {"invoice_id": s["invoice_id"], "status": "overdue"})
    assert report.can_know
    assert len(report.warnings) == 1 and "invoice_id" in report.warnings[0]
    fixed = check(cases, lambda s: {"invoice_id": s["invoice_id"], "status": "overdue"},
                  ignore=["invoice_id"])
    assert not fixed.can_know and fixed.fix.fields == ["balance"]


def test_no_warning_when_a_real_field_differs():
    assert check(lookup_cases(), faithful).warnings == []


def test_warns_when_every_case_expects_the_same_decision():
    cases = [{"situation": {"a": 1}, "decision": "x"}, {"situation": {"a": 2}, "decision": "x"}]
    report = check(cases, lambda s: s)
    assert report.can_know and "same decision" in report.warnings[0]


# ---------------------------------------------------------------- inputs ----

def test_case_objects_and_auto_names():
    report = check([Case("empty", "a", {"text": "x", "e": 0}), Case("failed", "b", {"text": "x", "e": 1})], lossy)
    assert report.mixups[0].cases == ["empty", "failed"]
    unnamed = check([{"situation": {"text": "x", "e": 0}, "decision": "a"},
                     {"situation": {"text": "x", "e": 1}, "decision": "b"}], lossy)
    assert unnamed.mixups[0].cases == ["case 1", "case 2"]


def test_duplicate_names_are_made_unique():
    cases = [{"name": "same", "situation": {"text": "x", "e": i}, "decision": str(i)} for i in range(2)]
    assert check(cases, lossy).mixups[0].cases == ["same", "same (2)"]


@pytest.mark.parametrize("cases,sees,message", [
    ([{"situation": {}, "decision": "a"}], lossy, "at least 2 cases"),
    ([{"situation": {}}, {"situation": {}, "decision": "a"}], lossy, 'missing "decision"'),
    ([{"situation": {}, "decision": "a", "expect": 1}, {"situation": {}, "decision": "b"}], lossy, "unknown key"),
    (["nope", "nope"], lossy, "expected a dict"),
    ([{"situation": {}, "decision": "a"}, {"situation": {}, "decision": "b"}], None, "Nothing to check"),
    ([{"sees": 1, "decision": "a"}, {"sees": 1, "decision": "b"}], lossy, 'needs a "situation"'),
    ([{"situation": {}, "sees": 1, "decision": "a"}, {"sees": 1, "decision": "b"}], None, "all or none"),
    ([{"situation": {}, "decision": "a"}, {"situation": {}, "decision": "b"}], [lossy, lossy], "unique"),
    ([{"situation": {}, "decision": "a"}, {"situation": {}, "decision": "b"}], [42], "expected a function"),
])
def test_clear_errors_for_bad_input(cases, sees, message):
    with pytest.raises(CaseError, match=message):
        check(cases, sees)


def test_a_crashing_step_says_which_step_and_case():
    with pytest.raises(CaseError, match='step "lossy" failed on case "failed"'):
        check([{"name": "ok", "situation": {"text": "x"}, "decision": "a"},
               {"name": "failed", "situation": {}, "decision": "b"}], lossy)


def test_bad_costs_are_rejected():
    with pytest.raises(CaseError, match="positive"):
        check(lookup_cases(), lossy, costs={"is_error": 0})


# ------------------------------------------------------------- reporting ----

def test_assert_can_know_raises_with_the_full_report():
    with pytest.raises(AssertionError) as failure:
        assert_can_know(lookup_cases(), lossy)
    message = str(failure.value)
    assert "✗ NO" in message and "is_error" in message and "1 of 2" in message
    assert assert_can_know(lookup_cases(), faithful).can_know


def test_text_report_reads_like_an_explanation():
    out = str(check(invoice_cases(), [merge_tools, summarize]))
    for expected in ["✗ NO", "1 of 3 (33%)", "Even a perfect model has to guess",
                     '{"invoice": "INV-42", "days_overdue": 14}',
                     "not paid", "→  escalate", "after merge_tools", "dropped: dispute_open",
                     "Let the agent see:  balance_due, dispute_open", "3 of 3 (100%)"]:
        assert expected in out, expected
    assert "\033[" not in out


def test_report_prints_on_a_console_that_cannot_show_symbols(monkeypatch):
    import io
    import sys
    legacy = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", legacy)
    print(check(lookup_cases(), lossy))               # must not raise UnicodeEncodeError
    print(check(lookup_cases(), faithful))
    legacy.flush()
    out = legacy.buffer.getvalue().decode("cp1252")
    assert "CanItKnow?  NO   Best possible score: 1 of 2" in out
    assert "->  report failure" in out and "CanItKnow?  YES" in out


def test_identifier_warning_is_given_once_per_field():
    cases = [{"name": f"c{i}", "situation": {"order_id": i, "paid": i % 2}, "decision": ["skip", "remind"][i % 2]}
             for i in range(6)]
    report = check(cases, lambda s: {"order_id": s["order_id"]})
    assert len(report.warnings) == 1 and "order_id" in report.warnings[0]


def test_passing_report_is_honest_about_its_limits():
    out = str(check(lookup_cases(), faithful))
    assert "✓ YES" in out and "2 of 2 (100%)" in out
    assert "says nothing about cases you did not list" in out


def test_json_report_is_complete_and_serializable():
    data = json.loads(check(invoice_cases(), [merge_tools, summarize]).to_json())
    assert data["can_know"] is False and data["best_possible"] == 1 and data["total"] == 3
    assert data["fix"] == {"fields": ["balance_due", "dispute_open"], "cost": 2.0,
                           "best_possible_after": 3, "exact": True}
    assert [s["name"] for s in data["steps"]] == ["your data", "merge_tools", "summarize"]
    assert data["mixups"][0]["decisions"] == ["remind", "skip", "escalate"]


def test_markdown_report_for_pull_requests():
    md = check(invoice_cases(), [merge_tools, summarize]).to_markdown()
    assert md.startswith("### :x: CanItKnow? No")
    assert "| not paid | remind |" in md and "`dispute_open`" in md and "**Fix:**" in md
    assert check(lookup_cases(), faithful).to_markdown().startswith("### :white_check_mark: CanItKnow? Yes")


def test_long_inputs_are_shortened_in_the_report():
    cases = [{"situation": {"text": "x" * 2000, "e": i}, "decision": str(i)} for i in range(2)]
    out = str(check(cases, lossy))
    assert "…" in out and max(len(line) for line in out.splitlines()) < 300


# ------------------------------------------------------ keep / drop steps ----

def test_keep_and_drop_reach_inside_nested_objects():
    record = {"invoice": {"id": "INV-42", "balance": 0}, "dispute": {"open": True}, "note": "x"}
    assert keep("invoice.id", "note")(record) == {"invoice": {"id": "INV-42"}, "note": "x"}
    assert keep("invoice")(record) == {"invoice": {"id": "INV-42", "balance": 0}}
    assert drop("dispute", "invoice.balance")(record) == {"invoice": {"id": "INV-42"}, "note": "x"}
    assert keep("missing")(record) == {}
    report = check(invoice_cases(), [drop("dispute_open"), keep("invoice", "days_overdue")])
    assert [s.name for s in report.steps] == ["your data", "drop dispute_open", "keep invoice, days_overdue"]
    assert report.fix.fields == ["balance_due", "dispute_open"]
