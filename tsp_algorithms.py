"""TSP solver implementations: Backtracking, Hill Climbing, Nearest Neighbor,
Simulated Annealing, Genetic Algorithm."""
from __future__ import annotations

import math
import random
import sys
import time
from typing import Callable


# ── helpers ────────────────────────────────────────────────────────────────────

def random_matrix(n: int, seed: int | None = None,
                  lo: int = 1, hi: int = 100) -> list[list[int]]:
    rng = random.Random(seed)
    m = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = rng.randint(lo, hi)
            m[i][j] = m[j][i] = d
    return m


def load_matrix(path: str) -> tuple[int, list[list[int]]]:
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    n = int(lines[0])
    m = [[int(x) for x in lines[i + 1].split()] for i in range(n)]
    return n, m


def save_matrix(path: str, n: int, matrix: list[list[int]]) -> None:
    with open(path, "w") as f:
        f.write(f"{n}\n")
        for row in matrix:
            f.write(" ".join(map(str, row)) + "\n")


def tour_cost(tour: list[int], matrix: list[list[int]]) -> int:
    n = len(tour)
    return sum(matrix[tour[i]][tour[(i + 1) % n]] for i in range(n))


def _nn_tour(matrix: list[list[int]], n: int, start: int = 0) -> list[int]:
    visited = [False] * n
    tour = [start]
    visited[start] = True
    for _ in range(n - 1):
        cur = tour[-1]
        best, bd = -1, float("inf")
        for j in range(n):
            if not visited[j] and matrix[cur][j] < bd:
                bd = matrix[cur][j]
                best = j
        tour.append(best)
        visited[best] = True
    return tour


def tour_to_str(tour: list[int]) -> str:
    return " → ".join(map(str, tour)) + f" → {tour[0]}"


# ── Backtracking ───────────────────────────────────────────────────────────────

def backtracking(
    n: int,
    matrix: list[list[int]],
    mode: str = "all",        # "all" | "first" | "time" | "y"
    time_limit: float = 30.0,
    y_limit: int = 10,
    stop_flag: Callable | None = None,
) -> tuple[list[int], float, float, int]:
    """Return (best_tour, best_cost, elapsed_sec, solutions_found)."""
    best: dict = {"tour": None, "cost": float("inf"), "n": 0}
    done = [False]
    t0 = time.perf_counter()
    sys.setrecursionlimit(max(10000, n * n + 500))

    def bt(cur: int, vis: list[bool], path: list[int], cost: float) -> None:
        if done[0]:
            return
        if stop_flag and stop_flag():
            done[0] = True
            return
        if mode == "time" and time.perf_counter() - t0 >= time_limit:
            done[0] = True
            return
        if len(path) == n:
            total = cost + matrix[cur][path[0]]
            best["n"] += 1
            if total < best["cost"]:
                best["cost"] = total
                best["tour"] = path[:]
            if mode == "first":
                done[0] = True
            elif mode == "y" and best["n"] >= y_limit:
                done[0] = True
            return
        for nxt in range(n):
            if done[0] or vis[nxt]:
                continue
            c = cost + matrix[cur][nxt]
            if c >= best["cost"]:
                continue
            vis[nxt] = True
            path.append(nxt)
            bt(nxt, vis, path, c)
            path.pop()
            vis[nxt] = False

    vis = [False] * n
    vis[0] = True
    bt(0, vis, [0], 0)
    return best["tour"] or list(range(n)), best["cost"], time.perf_counter() - t0, best["n"]


# ── Nearest Neighbor ───────────────────────────────────────────────────────────

def nearest_neighbor(
    n: int,
    matrix: list[list[int]],
    multistart: bool = True,
    stop_flag: Callable | None = None,
) -> tuple[list[int], float, float, list[float]]:
    """Return (best_tour, best_cost, elapsed, per_start_costs)."""
    best_tour, best_cost = None, float("inf")
    history: list[float] = []
    t0 = time.perf_counter()
    for s in (range(n) if multistart else [0]):
        if stop_flag and stop_flag():
            break
        t = _nn_tour(matrix, n, s)
        c = tour_cost(t, matrix)
        history.append(c)
        if c < best_cost:
            best_cost = c
            best_tour = t[:]
    return best_tour or list(range(n)), best_cost, time.perf_counter() - t0, history


# ── Hill Climbing (2-opt random restart) ───────────────────────────────────────

def hill_climbing(
    n: int,
    matrix: list[list[int]],
    restarts: int = 20,
    stop_flag: Callable | None = None,
) -> tuple[list[int], float, float, list[float]]:
    """Return (best_tour, best_cost, elapsed, per_restart_costs)."""
    best_tour, best_cost = None, float("inf")
    history: list[float] = []
    rng = random.Random()
    t0 = time.perf_counter()
    for _ in range(restarts):
        if stop_flag and stop_flag():
            break
        tour = list(range(n))
        rng.shuffle(tour)
        cost = tour_cost(tour, matrix)
        improved = True
        while improved:
            improved = False
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    new = tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
                    nc = tour_cost(new, matrix)
                    if nc < cost:
                        tour, cost = new, nc
                        improved = True
                        break
                if improved:
                    break
        history.append(cost)
        if cost < best_cost:
            best_cost = cost
            best_tour = tour[:]
    return best_tour or list(range(n)), best_cost, time.perf_counter() - t0, history


# ── Simulated Annealing ────────────────────────────────────────────────────────

def simulated_annealing(
    n: int,
    matrix: list[list[int]],
    T_start: float = 1000.0,
    cooling: float = 0.995,
    max_iter: int = 50000,
    stop_flag: Callable | None = None,
) -> tuple[list[int], float, float, list[tuple[int, float]]]:
    """Return (best_tour, best_cost, elapsed, convergence_history)."""
    tour = _nn_tour(matrix, n, 0)
    cost = tour_cost(tour, matrix)
    best_tour, best_cost = tour[:], cost
    T = T_start
    history: list[tuple[int, float]] = []
    rng = random.Random()
    t0 = time.perf_counter()
    step = max(1, max_iter // 200)
    for i in range(1, max_iter + 1):
        if stop_flag and stop_flag():
            break
        a, b = sorted(rng.sample(range(n), 2))
        new = tour[:a] + tour[a:b + 1][::-1] + tour[b + 1:]
        nc = tour_cost(new, matrix)
        dE = nc - cost
        if dE < 0 or rng.random() < math.exp(-dE / max(T, 1e-10)):
            tour, cost = new, nc
            if cost < best_cost:
                best_cost = cost
                best_tour = tour[:]
        T *= cooling
        if i % step == 0:
            history.append((i, best_cost))
    return best_tour, best_cost, time.perf_counter() - t0, history


# ── Genetic Algorithm ──────────────────────────────────────────────────────────

def _ox_crossover(p1: list, p2: list, n: int, rng: random.Random) -> list:
    """Order crossover (OX)."""
    a, b = sorted(rng.sample(range(n), 2))
    child = [-1] * n
    child[a:b + 1] = p1[a:b + 1]
    in_child = set(child[a:b + 1])
    fill = [x for x in p2 if x not in in_child]
    fi = 0
    for k in range(n):
        if child[k] == -1:
            child[k] = fill[fi]
            fi += 1
    return child


def genetic_algorithm(
    n: int,
    matrix: list[list[int]],
    pop_size: int = 80,
    generations: int = 150,
    mutation_rate: float = 0.02,
    elite: int = 2,
    stop_flag: Callable | None = None,
) -> tuple[list[int], float, float, list[tuple[int, float]]]:
    """Return (best_tour, best_cost, elapsed, convergence_history)."""
    rng = random.Random()

    pop = [_nn_tour(matrix, n, s) for s in range(min(n, pop_size // 2))]
    while len(pop) < pop_size:
        t = list(range(n))
        rng.shuffle(t)
        pop.append(t)

    history: list[tuple[int, float]] = []
    best_tour, best_cost = None, float("inf")
    t0 = time.perf_counter()

    for gen in range(1, generations + 1):
        if stop_flag and stop_flag():
            break
        costs = [tour_cost(t, matrix) for t in pop]
        idx = sorted(range(pop_size), key=lambda i: costs[i])
        cb = costs[idx[0]]
        if cb < best_cost:
            best_cost = cb
            best_tour = pop[idx[0]][:]
        history.append((gen, best_cost))

        new_pop = [pop[i][:] for i in idx[:elite]]
        total = sum(1.0 / max(1, costs[i]) for i in range(pop_size))
        w = [1.0 / max(1, costs[i]) / total for i in range(pop_size)]

        while len(new_pop) < pop_size:
            p1, p2 = rng.choices(pop, weights=w, k=2)
            child = _ox_crossover(p1, p2, n, rng)
            if rng.random() < mutation_rate:
                a, b = sorted(rng.sample(range(n), 2))
                child[a:b + 1] = child[a:b + 1][::-1]
            new_pop.append(child)
        pop = new_pop

    return best_tour or list(range(n)), best_cost, time.perf_counter() - t0, history


# ── Benchmark ──────────────────────────────────────────────────────────────────

def run_benchmark(
    n_values: list[int],
    seed: int = 42,
    bt_max_n: int = 12,
    stop_flag: Callable | None = None,
) -> dict:
    """Run all algorithms on random instances for each N.

    Returns {n: {algo: (cost, elapsed), ...}, ...}.
    """
    results: dict = {}
    for n in n_values:
        if stop_flag and stop_flag():
            break
        m = random_matrix(n, seed=seed)
        row: dict = {}

        _, c, e, _ = nearest_neighbor(n, m, multistart=True, stop_flag=stop_flag)
        row["nn"] = (c, e)

        _, c, e, _ = hill_climbing(n, m, restarts=min(n, 15), stop_flag=stop_flag)
        row["hc"] = (c, e)

        _, c, e, _ = simulated_annealing(n, m, stop_flag=stop_flag)
        row["sa"] = (c, e)

        _, c, e, _ = genetic_algorithm(n, m, pop_size=50, generations=100,
                                        stop_flag=stop_flag)
        row["ga"] = (c, e)

        if n <= bt_max_n:
            _, c, e, _ = backtracking(n, m, mode="all", time_limit=30.0,
                                       stop_flag=stop_flag)
            row["bt"] = (c, e)

        results[n] = row
    return results
