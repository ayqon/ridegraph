"""Restrictions through a stretch of road, checked against an independent search."""

from __future__ import annotations

import heapq
import random
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from ridegraph.dijkstra import dijkstra
from ridegraph.graph import RoadNetwork, encode_paths, free_flow_cost
from ridegraph.synthetic import grid_network
from ridegraph.turns import NO_PENALTIES, TurnGraph, plan_copies, segment_chains

Path = tuple[bool, list[int]]


def oracle(network: RoadNetwork, paths: list[Path], s: int, t: int) -> float:
    """Quickest time from s to t, remembering the last few junctions driven.

    It knows nothing of segment copies: a move is refused if it would finish
    a "no" path, or leave an "only" path after entering it from its first
    segment.
    """
    seconds = free_flow_cost(network)
    best: dict[tuple[int, int], float] = {}
    for i, (u, v) in enumerate(zip(network.src.tolist(), network.dst.tolist(), strict=True)):
        best[(u, v)] = min(best.get((u, v), np.inf), float(seconds[i]))
    out: dict[int, list[int]] = {}
    for u, v in best:
        out.setdefault(u, []).append(v)
    keep = max(len(p) for _, p in paths)

    def allowed(history: tuple[int, ...], w: int) -> bool:
        seq = (*history, w)
        for only, p in paths:
            if not only and seq[-len(p) :] == tuple(p):
                return False
            if only:
                for j in range(2, len(p)):  # driven p[0..j-1], about to choose
                    if seq[-j - 1 : -1] == tuple(p[:j]) and w != p[j]:
                        return False
        return True

    dist = {(s,): 0.0}
    heap = [(0.0, (s,))]
    while heap:
        d, hist = heapq.heappop(heap)
        if d > dist.get(hist, np.inf):
            continue
        if hist[-1] == t:
            return d
        for w in out.get(hist[-1], []):
            if allowed(hist, w):
                nxt = (*hist, w)[-keep:]
                nd = d + best[(hist[-1], w)]
                if nd < dist.get(nxt, np.inf):
                    dist[nxt] = nd
                    heapq.heappush(heap, (nd, nxt))
    return np.inf


def turn_time(network: RoadNetwork, s: int, t: int) -> tuple[float, list[int]]:
    turns = TurnGraph(network, NO_PENALTIES)
    route = dijkstra(turns.graph(), turns.start(s), turns.end(t))
    return route.seconds, turns.intersections(route.path) if route.path else []


def random_paths(network: RoadNetwork, count: int, seed: int) -> list[Path]:
    """Random walks of 4 to 6 junctions that share no segment with each other."""
    rng = random.Random(seed)
    out_of: dict[int, list[int]] = {}
    for u, v in zip(network.src.tolist(), network.dst.tolist(), strict=True):
        out_of.setdefault(u, []).append(v)
    used: set[tuple[int, int]] = set()
    paths: list[Path] = []
    while len(paths) < count:
        walk = [rng.randrange(network.num_nodes)]
        for _ in range(rng.randint(3, 5)):
            options = [v for v in out_of.get(walk[-1], []) if len(walk) < 2 or v != walk[-2]]
            if not options:
                break
            walk.append(rng.choice(options))
        segs = set(pairwise(walk))
        if len(walk) >= 4 and len(segs) == len(walk) - 1 and not segs & used:
            used |= segs
            paths.append((rng.random() < 0.3, walk))
    return paths


@pytest.mark.parametrize("seed", range(20))
def test_quickest_times_match_the_independent_search(seed):
    network = grid_network(6, 6, seed=seed)
    paths = random_paths(network, 10, seed)
    restricted = replace(network, restricted_paths=encode_paths(paths))
    rng = random.Random(seed)
    changed = 0
    # Trips between the two ends of each restricted stretch, then random ones.
    trips = [(p[0], p[-1]) for _, p in paths]
    trips += [(rng.randrange(36), rng.randrange(36)) for _ in range(60)]
    for s, t in trips:
        got, route = turn_time(restricted, s, t)
        assert got == pytest.approx(oracle(network, paths, s, t), rel=1e-9, abs=1e-9)
        changed += got > turn_time(network, s, t)[0] + 1e-9
        for only, p in paths:
            if not only:  # the route never drives a banned stretch in full
                assert all(route[i : i + len(p)] != p for i in range(len(route)))
    assert changed  # the restrictions made a difference somewhere


def test_a_no_straight_on_stretch_forces_a_detour():
    # 0 - 1 - 2 - 3 along the top, with a slower way round 1 - 4 - 5 - 2.
    edges = [(0, 1, 100), (1, 2, 100), (2, 3, 100), (1, 4, 100), (4, 5, 100), (5, 2, 100)]
    network = grid_free(edges)
    assert turn_time(network, 0, 3)[1] == [0, 1, 2, 3]
    banned = replace(network, restricted_paths=encode_paths([(False, [0, 1, 2, 3])]))
    assert turn_time(banned, 0, 3)[1] == [0, 1, 4, 5, 2, 3]
    assert turn_time(banned, 1, 3)[1] == [1, 2, 3]  # starting on the stretch is fine
    only = replace(network, restricted_paths=encode_paths([(True, [0, 1, 4, 5])]))
    assert turn_time(only, 0, 2)[1] == [0, 1, 4, 5, 2]


def test_chains_that_start_alike_share_copies():
    chains = [(False, [7, 1, 2, 3]), (False, [7, 1, 2, 4]), (True, [7, 1, 5])]
    plan = plan_copies(chains)
    assert plan.seg == [1, 2]
    assert plan.root_children == {7: {1: 0}} and plan.children == [{2: 1}, {}]
    assert plan.banned == [set(), {3, 4}] and plan.only == [{5}, None]
    assert plan.root_only == {7: {1}}


def test_paths_with_a_missing_segment_are_left_out():
    network = grid_free([(0, 1, 100), (1, 2, 100), (2, 3, 100)])
    paths = [(False, [0, 1, 2, 3]), (False, [3, 2, 1, 0])]
    assert segment_chains(replace(network, restricted_paths=encode_paths(paths))) == [
        (False, [0, 1, 2])
    ]


def grid_free(edges: list[tuple[int, int, int]]) -> RoadNetwork:
    from .conftest import make_network

    return make_network(edges)
