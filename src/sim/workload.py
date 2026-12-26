from dataclasses import dataclass

from engine.request import Request
from sim.users import ACT0_PERSONAS, build_prompt

ACT0_USER_ORDER = ["U1", "U2", "U3", "U4", "U5"]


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
