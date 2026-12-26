from sim.users import ACT0_PERSONAS
from sim.workload import build_act0_workload


def test_same_seed_is_identical():
    assert build_act0_workload(seed=7) == build_act0_workload(seed=7)


def test_different_seed_changes_prompts():
    a = build_act0_workload(seed=0)
    b = build_act0_workload(seed=1)
    assert [r.prompt for r in a.requests] != [r.prompt for r in b.requests]


def test_act0_cast_order_and_ids():
    workload = build_act0_workload(seed=0)
    assert [r.user_id for r in workload.requests] == ["U1", "U2", "U3", "U4", "U5"]
    arrivals = [r.arrival_s for r in workload.requests]
    assert arrivals == sorted(arrivals)
    ids = [r.request_id for r in workload.requests]
    assert len(ids) == len(set(ids))
    for request in workload.requests:
        persona = ACT0_PERSONAS[request.user_id]
        assert request.max_tokens == persona.max_tokens
        assert request.arrival_s == persona.arrival_s
        assert request.prompt


def test_prompt_sizes_cover_the_act0_stress_profile():
    workload = build_act0_workload(seed=0)
    lengths = {r.user_id: len(r.prompt.split()) for r in workload.requests}
    assert lengths["U1"] < 80
    assert lengths["U2"] > 120
    assert lengths["U3"] > 700
    assert lengths["U4"] > 250
    assert lengths["U5"] > 600
