from dataclasses import dataclass

from engine.request import Request
from sim.users import ACT0_PERSONAS, U10_PERSONA, build_prompt

ACT0_USER_ORDER = ["U1", "U2", "U3", "U4", "U5"]
ACT1_HOG_COUNT = 8
ACT1_HOG_ARRIVAL_S = 6.0
ACT1_HOG_STAGGER_S = 0.05


@dataclass(frozen=True)
class Workload:
    name: str
    seed: int
    requests: tuple[Request, ...]


def make_request_id(index: int, user_id: str) -> str:
    return f"req-{index:03d}-{user_id}"


def build_act0_workload(seed: int = 0) -> Workload:
    requests = []
    for index, user_id in enumerate(ACT0_USER_ORDER):
        persona = ACT0_PERSONAS[user_id]
        requests.append(
            Request(
                request_id=make_request_id(index, user_id),
                user_id=user_id,
                prompt=build_prompt(user_id, seed),
                max_tokens=persona.max_tokens,
                arrival_s=persona.arrival_s,
            )
        )
    return Workload(name="act0_baseline", seed=seed, requests=tuple(requests))


def build_act1_workload(seed: int = 0, hogs: int = ACT1_HOG_COUNT) -> Workload:
    if hogs < 1:
        raise ValueError(f"hogs must be >= 1, got {hogs}")
    base = build_act0_workload(seed)
    requests = list(base.requests)
    hog_prompt = build_prompt("U10", seed)
    for i in range(hogs):
        index = len(requests)
        requests.append(
            Request(
                request_id=make_request_id(index, "U10"),
                user_id="U10",
                prompt=hog_prompt,
                max_tokens=U10_PERSONA.max_tokens,
                arrival_s=ACT1_HOG_ARRIVAL_S + i * ACT1_HOG_STAGGER_S,
            )
        )
    return Workload(name="act1_oom", seed=seed, requests=tuple(requests))
