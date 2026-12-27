from dataclasses import dataclass

from engine.request import Request
from sim.users import (
    ACT0_PERSONAS,
    U3_BOMB_DOC_COUNT,
    U6_PERSONA,
    U7_PERSONA,
    U8_PERSONA,
    U9_PERSONA,
    U10_PERSONA,
    U11_PERSONA,
    U12_PERSONA,
    build_prompt,
    build_u3_bomb_prompt,
)

ACT0_USER_ORDER = ["U1", "U2", "U3", "U4", "U5"]
ACT1_HOG_COUNT = 8
ACT1_HOG_ARRIVAL_S = 6.0
ACT1_HOG_STAGGER_S = 0.05
ACT2_BURST_COUNT = 10
ACT2_BURST_ARRIVAL_S = U7_PERSONA.arrival_s
ACT3_BOMB_DOCS = U3_BOMB_DOC_COUNT
ACT3_BOMB_ARRIVAL_S = 0.8
ACT3_DECODE_MAX_TOKENS = {"U1": 64, "U2": 96, "U4": 64, "U5": 96}
ACT4_BURST_COUNT = 8
ACT4_BURST_ARRIVAL_S = 0.4
ACT4_BURST_MAX_TOKENS = 24
ACT5_DEFAULT_TOTAL_BLOCKS = 128
ACT5_MAX_TOKENS = {"U1": 48, "U2": 64, "U4": 48, "U5": 48}
ACT6_TWIN_COUNT = 4
ACT6_DEFAULT_TOTAL_BLOCKS = 320
ACT7_STORM_COUNT = 8
ACT7_DEFAULT_TOTAL_BLOCKS = 256
ACT7_MAX_QUEUE_DEPTH = 4
ACT7_MAX_PER_USER_QUEUE = 2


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


def build_act2_workload(seed: int = 0, burst: int = ACT2_BURST_COUNT) -> Workload:
    if burst < 1:
        raise ValueError(f"burst must be >= 1, got {burst}")
    base = build_act0_workload(seed)
    requests = list(base.requests)
    for i in range(burst):
        index = len(requests)
        requests.append(
            Request(
                request_id=make_request_id(index, "U7"),
                user_id="U7",
                prompt=build_prompt("U7", seed, index=i),
                max_tokens=U7_PERSONA.max_tokens,
                arrival_s=ACT2_BURST_ARRIVAL_S,
            )
        )
    return Workload(name="act2_batching", seed=seed, requests=tuple(requests))


def build_act3_workload(
    seed: int = 0,
    bomb_docs: int = ACT3_BOMB_DOCS,
    bomb_arrival_s: float = ACT3_BOMB_ARRIVAL_S,
) -> Workload:
    if bomb_docs < 1:
        raise ValueError(f"bomb_docs must be >= 1, got {bomb_docs}")
    if bomb_arrival_s < 0:
        raise ValueError(f"bomb_arrival_s must be >= 0, got {bomb_arrival_s}")
    decode_users = [("U1", 0.0), ("U2", 0.1), ("U4", 0.2), ("U5", 0.3)]
    requests = []
    for index, (user_id, arrival_s) in enumerate(decode_users):
        requests.append(
            Request(
                request_id=make_request_id(index, user_id),
                user_id=user_id,
                prompt=build_prompt(user_id, seed),
                max_tokens=ACT3_DECODE_MAX_TOKENS[user_id],
                arrival_s=arrival_s,
            )
        )
    requests.append(
        Request(
            request_id=make_request_id(len(requests), "U3"),
            user_id="U3",
            prompt=build_u3_bomb_prompt(seed=seed, doc_count=bomb_docs),
            max_tokens=ACT0_PERSONAS["U3"].max_tokens,
            arrival_s=float(bomb_arrival_s),
        )
    )
    return Workload(name="act3_chunked", seed=seed, requests=tuple(requests))


def build_act4_workload(seed: int = 0, burst: int = ACT4_BURST_COUNT) -> Workload:
    if burst < 1:
        raise ValueError(f"burst must be >= 1, got {burst}")
    base = build_act0_workload(seed)
    requests = list(base.requests)
    for i in range(burst):
        requests.append(
            Request(
                request_id=make_request_id(len(requests), "U7"),
                user_id="U7",
                prompt=build_prompt("U7", seed, index=i),
                max_tokens=ACT4_BURST_MAX_TOKENS,
                arrival_s=ACT4_BURST_ARRIVAL_S,
            )
        )
    return Workload(name="act4_paged", seed=seed, requests=tuple(requests))


def build_act5_workload(seed: int = 0) -> Workload:
    """Workload designed to genuinely exceed a tight BlockPool (e.g. 128x16=2048 tok).

    U1, U2, U4 start decoding first (~846 prompt tokens total). U5 (~1395 prompt
    tokens) arrives at t=0.25 s, pushing total live KV past 2048 tokens and
    forcing preemption of an active victim without dropping any request.
    """
    spec = [("U1", 0.0), ("U2", 0.05), ("U4", 0.1), ("U5", 0.25)]
    requests = []
    for index, (user_id, arrival_s) in enumerate(spec):
        requests.append(
            Request(
                request_id=make_request_id(index, user_id),
                user_id=user_id,
                prompt=build_prompt(user_id, seed),
                max_tokens=ACT5_MAX_TOKENS[user_id],
                arrival_s=arrival_s,
            )
        )
    return Workload(name="act5_preempt", seed=seed, requests=tuple(requests))


def build_act6_workload(seed: int = 0, twins: int = ACT6_TWIN_COUNT) -> Workload:
    """Shared-prefix workload: U4 + N U8 Prefix Twins + U11 Reconnector + U1 chatter."""
    if twins < 1:
        raise ValueError(f"twins must be >= 1, got {twins}")
    requests = [
        Request(
            request_id=make_request_id(0, "U4"),
            user_id="U4",
            prompt=build_prompt("U8", seed, index=0),
            max_tokens=ACT0_PERSONAS["U4"].max_tokens,
            arrival_s=0.0,
        ),
        Request(
            request_id=make_request_id(1, "U1"),
            user_id="U1",
            prompt=build_prompt("U1", seed),
            max_tokens=ACT0_PERSONAS["U1"].max_tokens,
            arrival_s=0.1,
        ),
    ]
    for i in range(twins):
        requests.append(
            Request(
                request_id=make_request_id(len(requests), "U8"),
                user_id="U8",
                prompt=build_prompt("U8", seed, index=i + 1),
                max_tokens=U8_PERSONA.max_tokens,
                arrival_s=0.25 + i * 0.15,
            )
        )
    requests.append(
        Request(
            request_id=make_request_id(len(requests), "U11"),
            user_id="U11",
            prompt=build_prompt("U11", seed),
            max_tokens=U11_PERSONA.max_tokens,
            arrival_s=0.25 + twins * 0.15 + 0.15,
        )
    )
    return Workload(name="act6_prefix", seed=seed, requests=tuple(requests))


def build_act7_workload(seed: int = 0, storm: int = ACT7_STORM_COUNT) -> Workload:
    """Overload + fairness workload: U1, U6, U9 (cancels), U12 retry storm, late U1/U4."""
    if storm < 1:
        raise ValueError(f"storm must be >= 1, got {storm}")
    requests = [
        Request(
            request_id=make_request_id(0, "U1"),
            user_id="U1",
            prompt=build_prompt("U1", seed),
            max_tokens=ACT0_PERSONAS["U1"].max_tokens,
            arrival_s=0.0,
        ),
        Request(
            request_id=make_request_id(1, "U6"),
            user_id="U6",
            prompt=build_prompt("U6", seed),
            max_tokens=U6_PERSONA.max_tokens,
            arrival_s=0.05,
        ),
        Request(
            request_id=make_request_id(2, "U9"),
            user_id="U9",
            prompt=build_prompt("U9", seed),
            max_tokens=U9_PERSONA.max_tokens,
            arrival_s=0.10,
            cancel_after_tokens=4,
        ),
    ]
    for i in range(storm):
        requests.append(
            Request(
                request_id=make_request_id(len(requests), "U12"),
                user_id="U12",
                prompt=build_prompt("U12", seed, index=i),
                max_tokens=U12_PERSONA.max_tokens,
                arrival_s=0.15 + i * 0.04,
            )
        )
    # Well-behaved users arriving behind the U12 retry storm.
    requests.append(
        Request(
            request_id=make_request_id(len(requests), "U1"),
            user_id="U1",
            prompt=build_prompt("U1", seed + 1),
            max_tokens=ACT0_PERSONAS["U1"].max_tokens,
            arrival_s=0.15 + storm * 0.04 + 0.05,
        )
    )
    requests.append(
        Request(
            request_id=make_request_id(len(requests), "U4"),
            user_id="U4",
            prompt=build_prompt("U4", seed),
            max_tokens=ACT0_PERSONAS["U4"].max_tokens,
            arrival_s=0.15 + storm * 0.04 + 0.10,
        )
    )
    return Workload(name="act7_admission", seed=seed, requests=tuple(requests))
