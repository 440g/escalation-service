import pytest
from pydantic import ValidationError

from experiments.simulate import simulate
from experiments.workload import Arrival
from pheacs.policies import Policy, priority, severity
from pheacs.risk import featurize, prefix
from pheacs.schemas import EscalationRequest

CONV = [
    {"role": "user", "content": "\\tau task_index:airline-0"},
    {"role": "assistant", "content": "<|canvas|>instructions"},
    {"role": "user", "content": "first"},
    {"role": "assistant", "content": "reply"},
    {"role": "user", "content": "second"},
]


def arrival(i, offset, label=0, service=10.0):
    return Arrival(f"r{i}", offset, "c", [], label, service, True)


def test_prefix_skips_meta_and_stops_at_checkpoint():
    assert [m["content"] for m in prefix(CONV, 1)] == ["first"]
    assert [m["content"] for m in prefix(CONV, 2)] == ["first", "reply", "second"]
    assert prefix(CONV, 3) is None
    assert "canvas" not in featurize(CONV)


def test_perturbed_scores_are_bounded_and_deterministic():
    p = Policy("severity", "perturbed", perturb_sigma=5.0)
    for i in range(200):
        assert 0.0 <= severity(p, f"id{i}", None, i % 2) <= 1.0
    assert severity(p, "x", None, 1) == severity(p, "x", None, 1)


def test_zero_noise_perturbation_equals_reference():
    assert severity(Policy("severity", "perturbed", perturb_sigma=0.0), "x", 0.3, 1) == 1.0


def test_predicted_falls_back_to_neutral_without_model():
    assert severity(Policy("severity", "predicted"), "x", None, None) == 0.5


@pytest.mark.parametrize("source", ["reference", "perturbed"])
def test_label_sources_require_label(source):
    with pytest.raises(ValueError):
        severity(Policy("severity", source), "x", 0.5, None)


def test_fifo_prefers_earlier_arrival():
    p = Policy("fifo")
    assert priority(p, 0.0, 1.0, 5.0) > priority(p, 1.0, 2.0, 5.0)


def test_severity_prefers_higher_score_then_earlier():
    p = Policy("severity")
    assert priority(p, 0.9, 100.0, 100.0) > priority(p, 0.1, 0.0, 100.0)
    assert priority(p, 0.5, 1.0, 9.0) > priority(p, 0.5, 2.0, 9.0)


def test_capped_aging_reorders_over_time():
    capped, linear = Policy("aging", aging_horizon=10, aging_cap=20), Policy("aging", aging_horizon=10, aging_cap=1e9)
    old_low, new_high = (0.0, 0.0), (0.5, 10.0)
    assert priority(capped, *old_low, now=10.0) > priority(capped, *new_high, now=10.0)
    assert priority(capped, *new_high, now=40.0) > priority(capped, *old_low, now=40.0)
    for now in (10.0, 40.0, 1000.0):
        assert priority(linear, *old_low, now=now) > priority(linear, *new_high, now=now)


def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        Policy("lottery")


def test_request_schema_validation():
    with pytest.raises(ValidationError):
        EscalationRequest(request_id="", conversation_id="c", messages=[{"role": "user", "content": "x"}])
    with pytest.raises(ValidationError):
        EscalationRequest(request_id="a", conversation_id="c", messages=[{"role": "system", "content": "x"}])


def test_simulator_fifo_serves_in_arrival_order():
    arrivals = [arrival(i, float(i), label=i % 2) for i in range(6)]
    out = simulate(arrivals, {a.request_id: 0.5 for a in arrivals}, Policy("fifo"), workers=1)
    assert [r["arrived_at"] for r in out] == sorted(r["arrived_at"] for r in out)


def test_simulator_reference_severity_serves_urgent_first():
    arrivals = [arrival(0, 0.0)] + [arrival(i, 1.0, label=i % 2) for i in range(1, 7)]
    out = simulate(arrivals, {a.request_id: 0.5 for a in arrivals}, Policy("severity", "reference"), workers=1)
    labels = [r["reference_label"] for r in out[1:]]
    assert labels == sorted(labels, reverse=True)


def test_simulator_is_work_conserving():
    arrivals = [arrival(i, 0.0, service=5.0) for i in range(4)]
    out = simulate(arrivals, {a.request_id: 0.5 for a in arrivals}, Policy("fifo"), workers=2)
    assert sorted(r["first_claimed_at"] for r in out) == [0.0, 0.0, 5.0, 5.0]


def test_featurize_drops_tool_output_and_reasoning():
    turn = {"role": "assistant", "content": '<|think|>secret<|/think|><function=get_user_details>\n<parameter=id>1</parameter>\n</function><|tool|>{"dob": "1990"}'}
    text = featurize([turn, {"role": "user", "content": "hi"}])
    assert "CALL_get_user_details" in text and "secret" not in text and "1990" not in text
