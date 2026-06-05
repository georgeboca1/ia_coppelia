"""Standalone reach probe — find the *real* horizontal pick radius.

The main pipeline rejects any cube whose horizontal distance from the
robot base exceeds REACH_M (= 0.72 m, a conservative cap with a ~60 mm
safety margin below the ~0.781 m geometric limit at pick height). This
script measures empirically where the suction *actually* stops attaching,
so REACH_M can be set from data instead of a guess.

It is fully self-contained: it does NOT import or modify the pick loop.
It reuses only Robot + the connect/suction helpers, and treats REACH_M
as a read-only reference line.

Usage:
    python reach_test.py                  # sweep 0.68..0.80 along -X
    python reach_test.py 0.70 0.82 0.01   # rmin rmax rstep
    python reach_test.py 0.70 0.82 0.01 200   # ... and a direction in degrees

Direction is the bearing (deg) of the test ray from the base in the XY
plane: 180 = straight -X (toward the spawn area, the default and the
case in question), 90 = +Y, etc.
"""
from __future__ import annotations

import math
import sys

from sim_connect import connect, patch_suction_script, restore_suction_script, set_suction
from robot import Robot, HOVER_Z, PICK_Z
from main import gather_cubes, BASE_XY, GRAVEYARD


SETTLE_AFTER_TELEPORT = 20   # sim steps to let the teleported cube come to rest
CUBE_REST_Z = 0.05           # expected cube-center z when resting on the floor
Z_TOLERANCE = 0.04           # if the settled z strays this far, assume no support


def _settle(robot, n):
    robot.step(n)


def _teleport_cube(sim, robot, h, x, y):
    """Drop the probe cube at (x, y) on the floor and let it settle.
    Returns the cube's actual resting (x, y, z) so the pick targets where
    the cube really ended up."""
    sim.setObjectPosition(h, -1, [x, y, CUBE_REST_Z])
    sim.setObjectOrientation(h, -1, [0.0, 0.0, 0.0])
    try:
        sim.resetDynamicObject(h)
    except Exception:
        pass
    _settle(robot, SETTLE_AFTER_TELEPORT)
    return sim.getObjectPosition(h, -1)


def main():
    rmin = float(sys.argv[1]) if len(sys.argv) > 1 else 0.68
    rmax = float(sys.argv[2]) if len(sys.argv) > 2 else 0.80
    rstep = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
    bearing_deg = float(sys.argv[4]) if len(sys.argv) > 4 else 180.0

    ux = math.cos(math.radians(bearing_deg))
    uy = math.sin(math.radians(bearing_deg))

    client, sim = connect()
    original = patch_suction_script(sim)
    try:
        cubes = gather_cubes(sim)
        if not cubes:
            print("No cubes in the scene; nothing to probe with.")
            return
        probe_h, probe_alias, _ = cubes[0]
        print(f"Using {probe_alias} as the probe cube; "
              f"parking {len(cubes) - 1} others in the graveyard.")

        client.setStepping(True)
        robot = Robot(client, sim)
        sim.startSimulation()
        client.step()

        # park every other cube far off-scene so it can't interfere
        for h, _, _ in cubes[1:]:
            sim.setObjectPosition(h, -1, list(GRAVEYARD))
            try:
                sim.resetDynamicObject(h)
            except Exception:
                pass
        _settle(robot, 5)

        print(f"\nReach sweep along bearing {bearing_deg:.0f} deg "
              f"(unit dir = ({ux:+.2f}, {uy:+.2f})), base at "
              f"({BASE_XY[0]:+.3f}, {BASE_XY[1]:+.3f}).")
        print("Reference cap REACH_M = 0.720 (current code).\n")
        header = f"{'r_cmd':>6} | {'target xy':>16} | {'settled xy':>16} | {'r_true':>6} | result"
        print(header)
        print("-" * len(header))

        results = []   # (r_true, attached)
        r = rmin
        # guard against float drift adding a phantom final step
        while r <= rmax + 1e-9:
            tx = BASE_XY[0] + r * ux
            ty = BASE_XY[1] + r * uy

            set_suction(sim, False)          # ensure a clean start, drop anything held
            _settle(robot, 3)

            sx, sy, sz = _teleport_cube(sim, robot, probe_h, tx, ty)
            supported = abs(sz - CUBE_REST_Z) <= Z_TOLERANCE
            r_true = math.hypot(sx - BASE_XY[0], sy - BASE_XY[1])

            if not supported:
                print(f"{r:6.3f} | ({tx:+.3f},{ty:+.3f}) | "
                      f"({sx:+.3f},{sy:+.3f}) | {r_true:6.3f} | "
                      f"NO SUPPORT (z={sz:+.3f}) -- past table edge, stopping sweep")
                break

            attached = robot.pick_at(sx, sy)
            results.append((r_true, attached))
            print(f"{r:6.3f} | ({tx:+.3f},{ty:+.3f}) | "
                  f"({sx:+.3f},{sy:+.3f}) | {r_true:6.3f} | "
                  f"{'ATTACHED' if attached else 'miss'}")

            # drop it again before the next point
            set_suction(sim, False)
            _settle(robot, 5)
            r += rstep

        # park the arm out of the way
        robot.hover_over(-0.45, 0.05, HOVER_Z)

        # ---- summary -------------------------------------------------
        print("\n=== summary ===")
        if not results:
            print("No points were tested (no supported positions).")
            return
        hits = [rt for rt, ok in results if ok]
        misses = [rt for rt, ok in results if not ok]
        max_hit = max(hits) if hits else None
        min_miss = min(misses) if misses else None
        print(f"attached up to r_true = "
              f"{max_hit:.3f}" if max_hit is not None else "no successful picks")
        if min_miss is not None:
            print(f"first miss at r_true = {min_miss:.3f}")
        if max_hit is not None:
            recommended = round(max_hit - 0.01, 3)   # 10 mm guard below the last hit
            print(f"\nLast reliable attach was r={max_hit:.3f}. "
                  f"A data-driven REACH_M would be ~{recommended:.3f} "
                  f"(10 mm guard), vs the current 0.720.")
            print("Re-run a few times (picks have some stochasticity) before "
                  "committing a value.")
    finally:
        sim.stopSimulation()
        while sim.getSimulationState() != sim.simulation_stopped:
            pass
        restore_suction_script(sim, original)
        print("\n[reach_test] sim stopped, suction script restored.")


if __name__ == "__main__":
    main()
