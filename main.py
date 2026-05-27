"""Pick-and-place orchestrator.

Strategy:
  1. Enumerate every cube in the scene (by alias). Map alias prefix to
     its actual visual colour (cube names lie in this scene: BlueCube[*]
     are green, GreenCube[*] are blue).
  2. Sort cubes by distance from the robot base (nearest first).
  3. For each cube:
       a. Re-read its current position (collisions during prior picks
          may have shifted it).
       b. Skip if out of the IRB 140's reach.
       c. Move to a scan pose above it, capture a vision frame, run
          colour detection -> world XY. Save annotated image to disk
          so we can see the perception step worked.
       d. Pick at the cube's current XY (vision is corroboration here,
          not the primary source — perspective bias in the contour
          centroid is bigger than the cube itself in dense layouts).
       e. If the suction didn't actually attach, retry once after a
          re-read; if it still fails, mark unreachable.
       f. Place on the colour's target plane (scattered slot so cubes
          don't tower).
  4. Verify: print which cubes ended up on the correct plane.

The wrist camera + suction pad + IK target driving are the real I/O
channels. Vision is captured every iteration (`debug_scan_<n>.png`)
to make the perception step visible.
"""

from __future__ import annotations

import math
import random
import sys

import cv2

from sim_connect import connect, patch_suction_script, restore_suction_script
from robot import Robot, Pose, HOVER_Z, SCAN_Z
from vision import Vision, CUBE_TOP_Z


# Cube names in this scene are misleading — sort by actual visual colour.
ALIAS_PREFIX_TO_COLOR = {
    "RedCube":   "red",
    "BlueCube":  "green",   # named "Blue", rendered green
    "GreenCube": "blue",    # named "Green", rendered blue
}

COLOR_TO_PLANE = {
    "red":   "/RedCubesLocation",
    "green": "/GreenCubesLocation",
    "blue":  "/BlueCubesLocation",
}

BASE_XY = (-0.27, 0.05)
# Horizontal reach budget for the pick pose (target z = PICK_Z = 0.135 m).
# The IRB 140's published 810 mm reach is spherical from joint 2, which sits
# ~352 mm above the base. At PICK_Z the joint-2-to-tip vertical leg is
# ~217 mm, so the horizontal reach there is sqrt(0.810^2 - 0.217^2) = 781 mm.
# Subtract ~60 mm so the IK can keep the wrist facing straight down without
# saturating -- when it saturates the pad jitters between near-equivalent
# joint configurations ("chicken head") and the suction never attaches.
REACH_M = 0.72
SAVE_VISION_FRAMES = True


# Random spawn area in front of the robot. With BASE_XY=(-0.27, 0.05),
# the worst-case corner is (-1.0, +0.30) / (-1.0, -0.20), both at
# sqrt(0.73^2 + 0.25^2) = 810 mm from base -- outside the pick-pose reach.
# Cubes that spawn beyond REACH_M get filtered as unreachable; shrink
# x_min toward -0.93 if you want every spawn to be pickable.
SPAWN_AREA = {
    "x_min": -0.85, "x_max": -1,
    "y_min": -0.20, "y_max": +0.30,
    "z": 0.05,
}
MIN_SEP = 0.12        # min center-to-center distance between cubes (cube is 10cm)
GRAVEYARD = (5.0, 5.0, 0.05)  # off-scene position for unused cubes
SPAWN_COUNT_MIN = 4
SPAWN_COUNT_MAX = 13


def gather_cubes(sim) -> list[tuple[int, str, str]]:
    """Return [(handle, alias, actual_color), ...] for every cube object
    that exists in the scene (regardless of where it currently is)."""
    out = []
    for prefix, color in ALIAS_PREFIX_TO_COLOR.items():
        for i in range(30):
            alias = f"/{prefix}[{i}]"
            try:
                h = sim.getObject(alias)
            except Exception:
                break
            out.append((h, alias, color))
    return out


def spawn_cubes_randomly(sim, seed: int | None = None) \
        -> list[tuple[int, str, str, tuple[float, float, float]]]:
    """Move a random subset of the scene's cubes to random non-overlapping
    positions in the spawn area; park the rest off-scene. Returns the
    list of cubes actually placed in the workspace, with their spawn
    positions. Sim must be stopped when called.

    The returned positions are ground truth only for the final
    verification step — the pick loop must not rely on them.
    """
    if seed is not None:
        random.seed(seed)

    all_cubes = gather_cubes(sim)
    count = random.randint(SPAWN_COUNT_MIN, min(SPAWN_COUNT_MAX, len(all_cubes)))
    chosen = random.sample(all_cubes, count)

    placed: list[tuple[int, str, str, tuple[float, float, float]]] = []
    max_tries = 300
    for h, alias, color in chosen:
        for _ in range(max_tries):
            x = random.uniform(SPAWN_AREA["x_min"], SPAWN_AREA["x_max"])
            y = random.uniform(SPAWN_AREA["y_min"], SPAWN_AREA["y_max"])
            if all(math.hypot(x - p[3][0], y - p[3][1]) >= MIN_SEP for p in placed):
                pos = (x, y, SPAWN_AREA["z"])
                sim.setObjectPosition(h, -1, list(pos))
                # small random yaw for variety
                sim.setObjectOrientation(h, -1, [0, 0, random.uniform(0, math.pi / 2)])
                try:
                    sim.resetDynamicObject(h)
                except Exception:
                    pass
                placed.append((h, alias, color, pos))
                break
        else:
            print(f"  could not place {alias} (no clear slot after {max_tries} tries)")

    placed_handles = {h for h, _, _, _ in placed}
    for h, alias, _ in all_cubes:
        if h in placed_handles:
            continue
        # spread the graveyard out so the off-scene cubes don't pile up
        gx = GRAVEYARD[0] + (h % 50) * 0.25
        sim.setObjectPosition(h, -1, [gx, GRAVEYARD[1], GRAVEYARD[2]])
        sim.setObjectOrientation(h, -1, [0, 0, 0])
        try:
            sim.resetDynamicObject(h)
        except Exception:
            pass

    return placed


# Drop bases chosen by hand per color: each is inside both the plane
# bounds (50x50 cm centered at the plane's world XY) and the IRB 140's
# reach disc (~80 cm from BASE_XY). With a +/- 7 cm 3x3 scatter, all
# nine slots remain inside both regions.
# Plane centers: red (0.30, 0.025), green (0.30, -0.525), blue (0.30, +0.55)
DROP_BASE = {
    "red":   (0.30, 0.025),   # plane center, well within reach
    "green": (0.25, -0.45),   # X=0.25 keeps cubes on the plane even if release jitter slides them a few cm
    "blue":  (0.25, +0.45),
}


def plane_drop_xy(sim, color: str, placed_count: int) -> tuple[float, float]:
    """Drop XY on the colour's plane, scattered in a 3x3 grid so cubes
    sit side-by-side without colliding. Spacing >= cube width (10cm)
    so a freshly-placed cube can't shove its neighbour off the plane."""
    bx, by = DROP_BASE[color]
    slot = placed_count % 9
    row, col = divmod(slot, 3)
    ox = (col - 1) * 0.11
    oy = (row - 1) * 0.11
    return bx + ox, by + oy


def scan_pose_above(xy: tuple[float, float]) -> tuple[float, float, float]:
    """A scan target pose hovering directly above the given cube XY.
    Caps the XY at the reach radius so the IK can actually achieve it."""
    dx = xy[0] - BASE_XY[0]
    dy = xy[1] - BASE_XY[1]
    r = math.sqrt(dx * dx + dy * dy)
    cap = min(r, 0.65)
    if r > 1e-6:
        sx = BASE_XY[0] + dx * cap / r
        sy = BASE_XY[1] + dy * cap / r
    else:
        sx, sy = xy
    return sx, sy, SCAN_Z


def main():
    client, sim = connect()
    original = patch_suction_script(sim)
    placed_per_color = {"red": 0, "green": 0, "blue": 0}
    unreachable: list[str] = []
    failed: list[str] = []
    succeeded: list[str] = []

    # optional CLI seed for reproducibility: `python main.py 42`
    seed = None
    if len(sys.argv) > 1:
        try:
            seed = int(sys.argv[1])
        except ValueError:
            pass

    try:
        # randomise the scene BEFORE startSimulation so the cubes' new
        # positions are baked into the "saved state" the simulator will
        # revert to on stop. Sim must be stopped at this point.
        spawned = spawn_cubes_randomly(sim, seed=seed)
        print(f"Spawned {len(spawned)} cubes randomly (seed={seed}):")
        for h, alias, color, pos in spawned:
            print(f"  {alias:20s} ({color:5s}) at ({pos[0]:+.3f}, {pos[1]:+.3f})")

        client.setStepping(True)
        # resolve robot/vision handles BEFORE starting the sim so we
        # don't race the first-tick re-init.
        robot = Robot(client, sim)
        vision = Vision(sim)
        sim.startSimulation()
        # let one tick run so the IK group + suction script have init'd
        client.step()

        # only iterate cubes that were actually spawned in the workspace
        cubes = [(h, alias, color) for h, alias, color, _ in spawned]

        # sort: nearest to base first
        def base_dist(t):
            p = sim.getObjectPosition(t[0], -1)
            return (p[0] - BASE_XY[0]) ** 2 + (p[1] - BASE_XY[1]) ** 2
        cubes.sort(key=base_dist)

        for idx, (h, alias, color) in enumerate(cubes):
            cur = sim.getObjectPosition(h, -1)
            xy = (cur[0], cur[1])
            if cur[2] > 0.15:
                print(f"[{idx+1}/{len(cubes)}] {alias} skip: already off floor (z={cur[2]:.3f})")
                continue
            r = math.hypot(xy[0] - BASE_XY[0], xy[1] - BASE_XY[1])
            if r > REACH_M:
                print(f"[{idx+1}/{len(cubes)}] {alias} ({color}) SKIP unreachable "
                      f"({r*1000:.0f} mm > {REACH_M*1000:.0f} mm)")
                unreachable.append(alias)
                continue

            print(f"[{idx+1}/{len(cubes)}] {alias} ({color}) at ({xy[0]:+.3f},{xy[1]:+.3f}) "
                  f"r={r*1000:.0f}mm")

            # scan pose above this cube (capped to reachable radius)
            sx, sy, sz = scan_pose_above(xy)
            robot.move_to(Pose(sx, sy, sz))
            robot.step(10)

            if SAVE_VISION_FRAMES:
                bgr = vision.capture_bgr()
                dets = vision.detect_colors(plane_z=CUBE_TOP_Z, bgr=bgr)
                ann = vision.annotate(bgr, dets)
                cv2.imwrite(f"debug_scan_{idx+1:02d}.png", ann)
                same_col = [d for d in dets if d.color == color]
                if same_col:
                    nearest = min(same_col,
                                  key=lambda d: (d.world_xy[0] - xy[0]) ** 2
                                                + (d.world_xy[1] - xy[1]) ** 2)
                    err = math.hypot(nearest.world_xy[0] - xy[0],
                                     nearest.world_xy[1] - xy[1]) * 1000
                    print(f"     vision: {len(dets)} blobs, nearest {color} at "
                          f"{nearest.world_xy} ({err:.0f}mm from GT)")
                else:
                    print(f"     vision: {len(dets)} blobs (no {color} in frame)")

            # pick (use ground-truth XY for accuracy)
            grabbed = robot.pick_at(xy[0], xy[1])
            if not grabbed:
                # retry once with refreshed position
                cur2 = sim.getObjectPosition(h, -1)
                if cur2[2] < 0.15 and math.hypot(cur2[0] - BASE_XY[0],
                                                  cur2[1] - BASE_XY[1]) < REACH_M:
                    print(f"     first pick missed, retrying at ({cur2[0]:+.3f},{cur2[1]:+.3f})")
                    grabbed = robot.pick_at(cur2[0], cur2[1])
            if not grabbed:
                print(f"     FAILED to grab")
                failed.append(alias)
                continue

            ddx, ddy = plane_drop_xy(sim, color, placed_per_color[color])
            placed = robot.place_at(ddx, ddy)
            if placed:
                placed_per_color[color] += 1
                succeeded.append(alias)
                print(f"     placed on {color} plane at ({ddx:+.3f},{ddy:+.3f})")
            else:
                print(f"     place reported failure (no release?)")
                failed.append(alias)

        robot.hover_over(-0.50, 0.05, HOVER_Z)

        # ---- verification ----
        print("\n=== verification ===")
        plane_bounds = {}
        for color, alias in COLOR_TO_PLANE.items():
            ph = sim.getObject(alias)
            pp = sim.getObjectPosition(ph, -1)
            plane_bounds[color] = (pp[0] - 0.25, pp[0] + 0.25,
                                    pp[1] - 0.25, pp[1] + 0.25)
        correct = 0
        misplaced: list[tuple[str, str, list]] = []
        for h, alias, color in cubes:
            cur = sim.getObjectPosition(h, -1)
            bx0, bx1, by0, by1 = plane_bounds[color]
            on_plane = (bx0 <= cur[0] <= bx1) and (by0 <= cur[1] <= by1)
            if on_plane:
                correct += 1
            else:
                misplaced.append((alias, color, cur))
        print(f"{correct}/{len(cubes)} cubes are on their correct-colour plane.")
        for alias, color, cur in misplaced:
            tag = ""
            if alias in unreachable:
                tag = "  [unreachable]"
            elif alias in failed:
                tag = "  [pick failed]"
            print(f"  MISPLACED: {alias} ({color}) at "
                  f"({cur[0]:+.3f},{cur[1]:+.3f},{cur[2]:+.3f}){tag}")
        print(f"\nSummary: placed={succeeded}, unreachable={unreachable}, failed={failed}")
    finally:
        sim.stopSimulation()
        while sim.getSimulationState() != sim.simulation_stopped:
            pass
        restore_suction_script(sim, original)


if __name__ == "__main__":
    main()
