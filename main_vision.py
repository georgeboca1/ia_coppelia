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
from vision import Vision, CUBE_TOP_Z, PLANE_Z
from main import (
    BASE_XY, REACH_M, COLOR_TO_PLANE, DROP_BASE, SPAWN_AREA,
    spawn_cubes_randomly, plane_drop_xy, scan_pose_above,
)


# Second, link3-mounted camera used only to locate the coloured drop
# planes by rotating the robot's base. It is calibrated only in the idle
# "standard" arm configuration, so the scan turns rigidly about that pose
# (see robot.rigid_base_rotate) and must run before any picking begins.
PLANE_SENSOR_ALIAS = ("/IRB140/joint/link/joint/link/link3_visible/"
                      "visionSensorForPlanes")
PLANE_SCAN_SPAN_DEG = 175   # sweep +/- this about home (joint-1 is cyclic)
PLANE_SCAN_STEP_DEG = 12    # base-yaw step between captures
# A plane mostly in view back-projects to a ~15k-50k px blob; require the
# best view of each colour to clear this so a partial/oblique glance isn't
# mistaken for the plane centre.
PLANE_MIN_AREA = 6000
# The camera sees a plane obliquely, so its visible-area centroid is biased
# toward the near (base-side) edge by ~0.1 m. Push the detected centre this
# far back out along the base->plane ray to recover the true centre.
PLANE_RADIAL_CORR = 0.11


LogFn = Callable[[str], None]
StopFn = Callable[[], bool]
FrameFn = Callable[[object], None]   # receives a BGR ndarray


# Overview sweep. A single look-down frame only covers ~one camera
# footprint (~0.5 m), but the spawn area is now wider than that, so we
# tile it with several look-down poses and merge their detections. Each
# pose is kept in a clean reach band (SCAN_MIN_R..SCAN_MAX_R) so the IK
# holds a straight-down wrist -- too close to the base or near full
# stretch tilts it and ruins the back-projection.
OVERVIEW_Z = SCAN_Z        # 0.55 m scan height
OVERVIEW_OVERLAP = 0.8     # step scan centres this fraction of a frame footprint
OVERVIEW_MERGE_M = 0.07    # same-colour blobs within this across frames -> one cube
SCAN_MIN_R = 0.45          # clean look-down reach band (radii from the base):
SCAN_MAX_R = 0.80          # below tilts toward the base, above nears full stretch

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


def _frame_footprint(vision: Vision, z: float) -> float:
    """Side length (m) of the square ground patch the camera sees looking
    straight down from height `z` onto the cube-top plane."""
    return 2.0 * max(z - CUBE_TOP_Z, 0.05) * math.tan(vision.fov / 2.0)


def _spread(lo: float, hi: float, footprint: float) -> list[float]:
    """Evenly spaced scan-centre coordinates whose frames (width
    `footprint`, overlapping by OVERVIEW_OVERLAP) cover [lo, hi]."""
    lo, hi = min(lo, hi), max(lo, hi)
    inset = min(footprint / 2.0, (hi - lo) / 2.0)
    c_lo, c_hi = lo + inset, hi - inset        # the range the centres must span
    span = c_hi - c_lo
    if span < 1e-6:
        return [(lo + hi) / 2.0]
    n = int(math.ceil(span / (footprint * OVERVIEW_OVERLAP))) + 1
    return [c_lo + span * i / (n - 1) for i in range(n)]


def _clamp_to_reach(x: float, y: float) -> tuple[float, float]:
    """Pull a scan centre into the [SCAN_MIN_R, SCAN_MAX_R] band around
    the base so the IK keeps a straight-down wrist. The camera's FOV still
    reaches well past its own XY, so cubes outside the band stay visible."""
    dx, dy = x - BASE_XY[0], y - BASE_XY[1]
    r = math.hypot(dx, dy)
    if r < 1e-6:
        return BASE_XY[0] + SCAN_MIN_R, BASE_XY[1]
    target_r = min(SCAN_MAX_R, max(SCAN_MIN_R, r))
    f = target_r / r
    return BASE_XY[0] + dx * f, BASE_XY[1] + dy * f


def _overview_centers(vision: Vision, wide: bool = True) -> list[tuple[float, float]]:
    """Look-down scan centre(s) over the spawn area, clamped to the clean
    reach band. `wide=True` tiles the whole area (slower, full coverage);
    `wide=False` returns the single centre frame (faster, may miss cubes
    near the edges of a wide spawn area)."""
    mid = _clamp_to_reach((SPAWN_AREA["x_min"] + SPAWN_AREA["x_max"]) / 2.0,
                          (SPAWN_AREA["y_min"] + SPAWN_AREA["y_max"]) / 2.0)
    if not wide:
        return [mid]
    fp = _frame_footprint(vision, OVERVIEW_Z)
    xs = _spread(SPAWN_AREA["x_min"], SPAWN_AREA["x_max"], fp)
    ys = _spread(SPAWN_AREA["y_min"], SPAWN_AREA["y_max"], fp)
    centers: list[tuple[float, float]] = []
    for x in xs:
        for y in ys:
            cx, cy = _clamp_to_reach(x, y)
            if not any(math.hypot(cx - sx, cy - sy) < 0.05 for sx, sy in centers):
                centers.append((cx, cy))
    return centers or [mid]


def _dedupe_across_frames(dets: list, thresh: float) -> list:
    """Collapse same-colour detections seen from overlapping frames. Keeps
    the largest-area (most nadir, least foreshortened) instance of each
    cube and drops nearby same-colour duplicates. Real cubes are >= MIN_SEP
    (0.12 m) apart, so `thresh` < that only ever merges true duplicates."""
    kept: list = []
    for d in sorted(dets, key=lambda d: -d.area_px):
        if any(k.color == d.color and
               math.hypot(k.world_xy[0] - d.world_xy[0],
                          k.world_xy[1] - d.world_xy[1]) <= thresh
               for k in kept):
            continue
        kept.append(d)
    return kept


def _in_spawn_area(x: float, y: float, margin: float = 0.18) -> bool:
    """True if (x, y) lies in the cube spawn area (plus a margin). The
    plane camera sees the coloured cubes too, so detections that land here
    are cubes, not drop planes, and must be rejected."""
    return (SPAWN_AREA["x_min"] - margin <= x <= SPAWN_AREA["x_max"] + margin and
            SPAWN_AREA["y_min"] - margin <= y <= SPAWN_AREA["y_max"] + margin)


def _push_outward(x: float, y: float, dist: float) -> tuple[float, float]:
    """Move (x, y) `dist` metres away from the base along the base->point ray."""
    dx, dy = x - BASE_XY[0], y - BASE_XY[1]
    r = math.hypot(dx, dy)
    if r < 1e-6:
        return x, y
    return x + dx / r * dist, y + dy / r * dist


def scan_planes(robot: Robot, plane_vision: Vision,
                on_frame: Optional[FrameFn] = None,
                log: Callable[[str], None] = print) -> dict:
    """Rotate the robot about its base and locate the three coloured drop
    planes with the link3-mounted camera. Returns {color: (x, y)} of the
    plane centres in world coords (only colours actually found).

    Must be called from the idle/home configuration: the camera is only
    calibrated there, so the sweep is a rigid base rotation that keeps the
    arm's shape fixed (robot.rigid_base_rotate). The planes ring the robot,
    so we turn through the whole reachable yaw range and keep, per colour,
    the most-fully-in-view (largest-area) detection. Cube blobs (same
    colours) are rejected by _in_spawn_area."""
    log("  scanning around the base for the drop planes ...")
    best: dict[str, tuple[int, tuple[float, float]]] = {}   # color -> (area, xy)
    deg = -PLANE_SCAN_SPAN_DEG
    while deg <= PLANE_SCAN_SPAN_DEG:
        robot.rigid_base_rotate(math.radians(deg))
        bgr = plane_vision.capture_bgr()
        dets = plane_vision.detect_planes(plane_z=PLANE_Z, bgr=bgr)
        if on_frame is not None:
            on_frame(plane_vision.annotate(bgr, dets))
        for d in dets:
            if _in_spawn_area(d.world_xy[0], d.world_xy[1]):
                continue
            if d.color not in best or d.area_px > best[d.color][0]:
                best[d.color] = (d.area_px, d.world_xy)
        deg += PLANE_SCAN_STEP_DEG
    robot.return_to_scan_home()

    centers: dict[str, tuple[float, float]] = {}
    for color in ("red", "green", "blue"):
        if color not in best or best[color][0] < PLANE_MIN_AREA:
            seen = best[color][0] if color in best else 0
            log(f"    plane '{color}' NOT found (best area {seen}); "
                f"will fall back to the hard-coded location")
            continue
        rx, ry = best[color][1]
        cx, cy = _push_outward(rx, ry, PLANE_RADIAL_CORR)
        centers[color] = (cx, cy)
        log(f"    plane '{color}' at ({cx:+.3f}, {cy:+.3f})  "
            f"[raw ({rx:+.3f}, {ry:+.3f}), area {best[color][0]}]")
    return centers


def overview_scan(robot: Robot, vision: Vision,
                  on_frame: Optional[FrameFn] = None,
                  wide: bool = True) -> list:
    """Sweep one or more look-down poses across the spawn area, capture at
    each, merge the detections, and return those that are on valid colors
    and inside the reachable workspace. `wide=False` uses a single centre
    frame (faster); `wide=True` tiles the whole area (slower, full coverage)."""
    centers = _overview_centers(vision, wide=wide)
    print(f"  overview sweep ({'wide' if wide else 'fast'}): "
          f"{len(centers)} look-down pose(s)")
    all_dets: list = []
    for i, (cx, cy) in enumerate(centers):
        # Polar-arc transit: after a place the EE sits at the drop plane on
        # the +X side; a straight line back to a -X scan pose would cross
        # the shoulder singularity over the base. transit_to arcs around it.
        robot.transit_to(cx, cy, OVERVIEW_Z)
        robot.step(20)
        # debug: print actual camera pose so we can tell if the wrist tilted
        cam_pos = robot.sim.getObjectPosition(vision.handle, -1)
        cam_ori = robot.sim.getObjectOrientation(vision.handle, -1)
        print(f"    [{i + 1}/{len(centers)}] camera at "
              f"({cam_pos[0]:+.3f}, {cam_pos[1]:+.3f}, {cam_pos[2]:+.3f})"
              f"  ori=({cam_ori[0]:+.2f}, {cam_ori[1]:+.2f}, {cam_ori[2]:+.2f})")
        bgr = vision.capture_bgr()
        dets = vision.detect_colors(plane_z=CUBE_TOP_Z, bgr=bgr)
        ann = vision.annotate(bgr, dets)
        cv2.imwrite(f"vision_overview_{i}.png", bgr)
        cv2.imwrite(f"vision_overview_{i}_annotated.png", ann)
        cv2.imwrite("vision_overview_annotated.png", ann)   # latest, for a quick look
        if on_frame is not None:
            on_frame(ann)
        all_dets.extend(dets)

    raw = _dedupe_across_frames(all_dets, OVERVIEW_MERGE_M)

    # debug: list every cube currently in the scene with its live position
    print("  cube positions right now:")
    for hh in robot.sim.getObjectsInTree(robot.sim.handle_scene,
                                         robot.sim.object_shape_type, 0):
        if robot.sim.getObjectAlias(hh) != "Cube":
            continue
        p = robot.sim.getObjectPosition(hh, -1)
        if abs(p[0]) < 2 and abs(p[1]) < 2:  # ignore the graveyard
            alias = robot.sim.getObjectAlias(hh, 2)
            print(f"    {alias} at ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})")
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
                        on_frame: Optional[FrameFn] = None,
                        wide_scan: bool = True) -> dict:
    """Execute the overview-scan / pick / place loop until exhaustion,
    a stop request, or a safety bail. Returns a stats dict. `wide_scan`
    selects the multi-pose overview sweep (full coverage, slower) vs the
    single-frame scan (faster)."""
    placed_per_color = {"red": 0, "green": 0, "blue": 0}
    picks_attempted = 0
    picks_succeeded = 0

    def aborted() -> bool:
        return bool(stop_flag and stop_flag())

    # Locate the coloured drop planes by scanning around the base BEFORE
    # picking anything (the plane camera is only calibrated in the idle
    # pose). Any plane the scan misses falls back to its hard-coded centre.
    plane_vision = Vision(sim, alias=PLANE_SENSOR_ALIAS)
    plane_centers = scan_planes(robot, plane_vision, on_frame=on_frame)
    for color in ("red", "green", "blue"):
        plane_centers.setdefault(color, DROP_BASE[color])
    if aborted():
        print("  ! stop requested during plane scan; exiting")
        return {"picks_attempted": 0, "picks_succeeded": 0,
                "correct_on_plane": 0, "spawned_total": len(spawned),
                "placed_per_color": placed_per_color}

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
        detections = overview_scan(robot, vision, on_frame=on_frame, wide=wide_scan)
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
                               placed_per_color[target.color],
                               centers=plane_centers)
        placed = robot.place_at(dx, dy)
        # Pull the wrist back in to a mid-reach pose before the next
        # transit, so a placement out near the reach limit can't leave the
        # IK flipped ("elbow bent backwards") and desync the next pick.
        robot.resync()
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
