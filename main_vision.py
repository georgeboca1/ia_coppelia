"""Pure-vision pick-and-place orchestrator.

No `sim.getObjectPosition(cube_handle)` is used for pick decisions —
every pick coordinate comes from the wrist camera. Ground truth is only
read at the very end (final verification) to score the run.

Strategy ("Overview-only"):
  1. Move to an OVERVIEW scan pose above the spawn area; capture frame;
     detect every colored blob; back-project to world XY.
  2. Pick the nearest detected blob (least travel).
  3. Pick directly at the overview-detected XY (slow descent, stop on
     attach). Place at the color's plane.
  4. Loop back to step 1. Exit when overview returns no blobs OR when
     a safety check trips (same XY hit twice, or blob count not
     dropping after a successful pick).

Local refine was removed because the move from overview to a tiny local
offset doesn't reset the IK joint configuration; the wrist tilts and
the back-projection becomes useless.

Run with the project venv:
    .venv/Scripts/python.exe main_vision.py            # random seed each run
    .venv/Scripts/python.exe main_vision.py 42         # reproducible
"""

from __future__ import annotations

import math
import sys
from typing import Callable, Optional

import cv2

from sim_connect import connect, patch_suction_script, restore_suction_script
from robot import Robot, Pose, HOVER_Z, SCAN_Z
from vision import Vision, CUBE_TOP_Z
from main import (
    BASE_XY, REACH_M, COLOR_TO_PLANE, DROP_BASE, SPAWN_AREA,
    spawn_cubes_randomly, plane_drop_xy, scan_pose_above,
)


LogFn = Callable[[str], None]
StopFn = Callable[[], bool]
FrameFn = Callable[[object], None]   # receives a BGR ndarray


# Overview scan. The arm's IK picks a tilted-wrist configuration when
# the target XY sits too close to the base (small horizontal radius),
# which destroys the back-projection. The pose below is the same one
# every per-cube scan used successfully -- camera ends up looking down.
# It's offset from the spawn-area centre but its FOV still covers the
# whole spawn strip at this height.
OVERVIEW_XY = (-0.85, 0.05)
OVERVIEW_Z = SCAN_Z   # 0.55 m

# When the overview gives us a blob, we move directly above it and
# re-scan. Local-scan acceptance: a same-colour blob must lie within
# this radius of the expected XY to count as the same cube.
LOCAL_MATCH_M = 0.15

# Where to drop a blob whose color->plane mapping we already know
# (red/green/blue). Anything else is a detection error -> skip.
VALID_COLORS = {"red", "green", "blue"}

# Stop the outer loop if we get this many empty overview scans in a row
# (defensive — typically one is enough since overview sees the whole area).
EMPTY_OVERVIEW_BREAK = 2


def overview_scan(robot: Robot, vision: Vision,
                  on_frame: Optional[FrameFn] = None) -> list:
    """Move to the overview pose, capture, return detections filtered
    to those in the reachable workspace and on valid colors."""
    # Use the polar-arc transit: after a place, the EE is sitting at the
    # drop plane on the +X side, and a straight line back to the overview
    # pose (-X side) would cross the shoulder singularity over the base.
    robot.transit_to(OVERVIEW_XY[0], OVERVIEW_XY[1], OVERVIEW_Z)
    robot.step(20)
    # debug: print actual camera pose so we can tell if the wrist tilted
    cam_pos = robot.sim.getObjectPosition(vision.handle, -1)
    cam_ori = robot.sim.getObjectOrientation(vision.handle, -1)
    print(f"  camera at ({cam_pos[0]:+.3f}, {cam_pos[1]:+.3f}, {cam_pos[2]:+.3f})"
          f"  ori=({cam_ori[0]:+.2f}, {cam_ori[1]:+.2f}, {cam_ori[2]:+.2f})")
    bgr = vision.capture_bgr()
    cv2.imwrite("vision_overview.png", bgr)
    raw = vision.detect_colors(plane_z=CUBE_TOP_Z, bgr=bgr)
    ann = vision.annotate(bgr, raw)
    cv2.imwrite("vision_overview_annotated.png", ann)
    if on_frame is not None:
        on_frame(ann)
    # debug: list every cube currently in the scene with its live position
    print(f"  cube positions right now:")
    for alias_prefix in ("RedCube", "BlueCube", "GreenCube"):
        for i in range(10):
            try:
                hh = robot.sim.getObject(f"/{alias_prefix}[{i}]")
            except Exception:
                break
            p = robot.sim.getObjectPosition(hh, -1)
            if abs(p[0]) < 2 and abs(p[1]) < 2:  # ignore the graveyard
                print(f"    /{alias_prefix}[{i}] at ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})")
    out = []
    for d in raw:
        if d.color not in VALID_COLORS:
            continue
        r = math.hypot(d.world_xy[0] - BASE_XY[0],
                        d.world_xy[1] - BASE_XY[1])
        if r > REACH_M:
            print(f"    drop: {d.color} @ ({d.world_xy[0]:+.3f}, {d.world_xy[1]:+.3f}) unreachable r={r:.3f}")
            continue
        out.append(d)
    return out


def local_refine(robot: Robot, vision: Vision,
                 target_color: str, expected_xy: tuple[float, float],
                 idx: int) -> tuple[float, float] | None:
    """Move directly above the candidate cube and re-detect. Return
    the refined world XY of the matching cube, or None if not visible."""
    sx, sy, sz = scan_pose_above(expected_xy)
    robot.move_to(Pose(sx, sy, sz))
    robot.step(15)
    bgr = vision.capture_bgr()
    dets = vision.detect_colors(plane_z=CUBE_TOP_Z, bgr=bgr)
    ann = vision.annotate(bgr, dets)
    cv2.imwrite(f"vision_local_{idx:02d}.png", ann)
    matches = [d for d in dets if d.color == target_color]
    if not matches:
        return None
    best = min(matches,
               key=lambda d: (d.world_xy[0] - expected_xy[0]) ** 2
                             + (d.world_xy[1] - expected_xy[1]) ** 2)
    if math.hypot(best.world_xy[0] - expected_xy[0],
                  best.world_xy[1] - expected_xy[1]) > LOCAL_MATCH_M:
        return None
    return best.world_xy


def run_pick_place_loop(robot: Robot, vision: Vision, sim, spawned: list,
                        stop_flag: Optional[StopFn] = None,
                        on_frame: Optional[FrameFn] = None) -> dict:
    """Execute the overview-scan / pick / place loop until exhaustion,
    a stop request, or a safety bail. Returns a stats dict."""
    placed_per_color = {"red": 0, "green": 0, "blue": 0}
    picks_attempted = 0
    picks_succeeded = 0

    def aborted() -> bool:
        return bool(stop_flag and stop_flag())

    empty = 0
    round_no = 0
    prev_blob_count = None
    prev_target_xy: tuple[float, float] | None = None
    repeat_count = 0
    while empty < EMPTY_OVERVIEW_BREAK:
        if aborted():
            print("  ! stop requested; exiting loop")
            break
        round_no += 1
        print(f"\n--- round {round_no}: overview scan ---")
        detections = overview_scan(robot, vision, on_frame=on_frame)
        print(f"  {len(detections)} valid blobs detected:")
        for d in detections:
            print(f"    {d.color:6s} @ ({d.world_xy[0]:+.3f}, {d.world_xy[1]:+.3f})"
                  f"  pixel={d.pixel_uv}  area={d.area_px}")

        if not detections:
            empty += 1
            continue
        empty = 0

        if prev_blob_count is not None and len(detections) >= prev_blob_count:
            print(f"  ! blob count did not drop after last pick "
                  f"({prev_blob_count} -> {len(detections)}); bailing")
            break

        tip = robot.get_tip_pos()
        detections.sort(key=lambda d: (d.world_xy[0] - tip[0]) ** 2
                                      + (d.world_xy[1] - tip[1]) ** 2)
        target = detections[0]
        print(f"  -> target: {target.color} blob at "
              f"({target.world_xy[0]:+.3f}, {target.world_xy[1]:+.3f})")

        if prev_target_xy is not None:
            d2 = math.hypot(target.world_xy[0] - prev_target_xy[0],
                            target.world_xy[1] - prev_target_xy[1])
            if d2 < 0.03:
                repeat_count += 1
                if repeat_count >= 2:
                    print(f"  ! same target XY for 3 rounds; bailing")
                    break
            else:
                repeat_count = 0
        prev_target_xy = target.world_xy

        pick_xy = target.world_xy
        picks_attempted += 1
        grabbed = robot.pick_at(pick_xy[0], pick_xy[1])
        if aborted():
            break
        if not grabbed:
            print(f"     suction did not attach")
            prev_blob_count = None
            continue

        dx, dy = plane_drop_xy(sim, target.color,
                               placed_per_color[target.color])
        placed = robot.place_at(dx, dy)
        if placed:
            placed_per_color[target.color] += 1
            picks_succeeded += 1
            print(f"     placed on {target.color} plane at ({dx:+.3f}, {dy:+.3f})")
            prev_blob_count = len(detections)
        else:
            print(f"     place reported no release")
            prev_blob_count = None

    robot.hover_over(-0.45, 0.05, HOVER_Z)

    print(f"\n=== verification ===")
    print(f"picks attempted={picks_attempted}, succeeded={picks_succeeded}")
    plane_bounds = {}
    for color, alias in COLOR_TO_PLANE.items():
        ph = sim.getObject(alias)
        pp = sim.getObjectPosition(ph, -1)
        plane_bounds[color] = (pp[0] - 0.25, pp[0] + 0.25,
                                pp[1] - 0.25, pp[1] + 0.25)
    correct = 0
    misplaced = []
    for h, alias, color, _ in spawned:
        cur = sim.getObjectPosition(h, -1)
        bx0, bx1, by0, by1 = plane_bounds[color]
        on_plane = (bx0 <= cur[0] <= bx1) and (by0 <= cur[1] <= by1)
        if on_plane:
            correct += 1
        else:
            misplaced.append((alias, color, cur))
    print(f"{correct}/{len(spawned)} spawned cubes ended on their correct plane")
    for alias, color, cur in misplaced:
        print(f"  MISPLACED: {alias} ({color}) at "
              f"({cur[0]:+.3f}, {cur[1]:+.3f}, {cur[2]:+.3f})")

    return {
        "picks_attempted": picks_attempted,
        "picks_succeeded": picks_succeeded,
        "correct_on_plane": correct,
        "spawned_total": len(spawned),
        "placed_per_color": placed_per_color,
    }


def main():
    client, sim = connect()
    original = patch_suction_script(sim)

    seed = None
    if len(sys.argv) > 1:
        try:
            seed = int(sys.argv[1])
        except ValueError:
            pass

    try:
        spawned = spawn_cubes_randomly(sim, seed=seed)
        print(f"Spawned {len(spawned)} cubes (seed={seed}):")
        for h, alias, color, pos in spawned:
            print(f"  {alias:20s} ({color:5s}) at ({pos[0]:+.3f}, {pos[1]:+.3f})")

        client.setStepping(True)
        robot = Robot(client, sim)
        vision = Vision(sim)
        sim.startSimulation()
        client.step()

        run_pick_place_loop(robot, vision, sim, spawned)
    finally:
        sim.stopSimulation()
        while sim.getSimulationState() != sim.simulation_stopped:
            pass
        restore_suction_script(sim, original)


if __name__ == "__main__":
    main()
