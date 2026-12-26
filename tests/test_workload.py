import pytest

from sim.users import ACT0_PERSONAS, U7_PERSONA, U10_PERSONA, build_prompt
from sim.workload import (
    ACT1_HOG_ARRIVAL_S,
    ACT1_HOG_COUNT,
    ACT1_HOG_STAGGER_S,
    ACT2_BURST_ARRIVAL_S,
    ACT2_BURST_COUNT,
    build_act0_workload,
    build_act1_workload,
    build_act2_workload,
)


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


def test_act1_extends_act0_with_u10_memory_hogs():
    act0 = build_act0_workload(seed=3)
    workload = build_act1_workload(seed=3)
    assert workload.name == "act1_oom"
    assert workload.seed == 3
    assert workload.requests[:5] == act0.requests
    hogs = workload.requests[5:]
    assert len(hogs) == ACT1_HOG_COUNT
    assert all(r.user_id == "U10" for r in hogs)
    assert [r.arrival_s for r in hogs] == [
        ACT1_HOG_ARRIVAL_S + i * ACT1_HOG_STAGGER_S for i in range(ACT1_HOG_COUNT)
    ]
    assert all(r.max_tokens == U10_PERSONA.max_tokens for r in hogs)
    assert all(r.prompt == hogs[0].prompt for r in hogs)
    ids = [r.request_id for r in workload.requests]
    assert len(ids) == len(set(ids))


def test_act1_hog_prompt_is_long_and_seeded():
    a = build_act1_workload(seed=0)
    b = build_act1_workload(seed=0)
    assert a == b
    hog = a.requests[-1]
    assert hog.prompt.startswith("You are the game master")
    assert "[Turn 351]" in hog.prompt
    assert len(hog.prompt) > 100_000
    assert build_prompt("U10", seed=1) != hog.prompt
    assert build_act1_workload(seed=1).requests[5].prompt != hog.prompt


def test_act1_hogs_param_and_validation():
    workload = build_act1_workload(seed=0, hogs=2)
    assert len(workload.requests) == 7
    assert [r.arrival_s for r in workload.requests[5:]] == [
        ACT1_HOG_ARRIVAL_S,
        ACT1_HOG_ARRIVAL_S + ACT1_HOG_STAGGER_S,
    ]
    with pytest.raises(ValueError):
        build_act1_workload(seed=0, hogs=0)


def test_act2_extends_act0_with_u7_burst():
    act0 = build_act0_workload(seed=5)
    workload = build_act2_workload(seed=5)
    assert workload.name == "act2_batching"
    assert workload.seed == 5
    assert workload.requests[:5] == act0.requests
    burst = workload.requests[5:]
    assert len(burst) == ACT2_BURST_COUNT
    assert all(r.user_id == "U7" for r in burst)
    assert [r.arrival_s for r in burst] == [ACT2_BURST_ARRIVAL_S] * ACT2_BURST_COUNT
    assert all(r.max_tokens == U7_PERSONA.max_tokens for r in burst)
    assert len({r.prompt for r in burst}) == ACT2_BURST_COUNT
    ids = [r.request_id for r in workload.requests]
    assert len(ids) == len(set(ids))
    assert all(r.request_id.startswith("req-") for r in burst)
    assert [r.request_id for r in burst] == [f"req-{i:03d}-U7" for i in range(5, 15)]


def test_act2_u7_prompts_are_short_seeded_and_match_build_prompt():
    a = build_act2_workload(seed=0)
    b = build_act2_workload(seed=0)
    assert a == b
    burst = a.requests[5:]
    for i, request in enumerate(burst):
        assert request.prompt == build_prompt("U7", 0, index=i)
        assert request.prompt.startswith("You are a concise coding assistant.")
        assert len(request.prompt.split()) < 60
    c = build_act2_workload(seed=1)
    assert [r.prompt for r in burst] != [r.prompt for r in c.requests[5:]]


def test_act2_burst_param_and_validation():
    workload = build_act2_workload(seed=0, burst=3)
    assert len(workload.requests) == 8
    assert all(r.arrival_s == ACT2_BURST_ARRIVAL_S for r in workload.requests[5:])
    with pytest.raises(ValueError):
        build_act2_workload(seed=0, burst=0)


def test_unknown_user_is_rejected():
    with pytest.raises(KeyError):
        build_prompt("U99", seed=0)
