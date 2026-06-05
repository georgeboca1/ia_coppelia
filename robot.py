"""IRB 140 motion helpers built on top of the IK target dummy.

The CoppeliaSim stock IRB 140 model has an IK group that drives the
6 joints so that `/IRB140/tip` follows `/IRB140/target`. So all motion
here is just "set target pose, step the simulation, repeat".

Convention: poses are (x, y, z) Cartesian world coordinates. Orientation
is held fixed at whatever the target dummy is initialised with by the
scene (which already has the suction pointing straight down). We never
need to rotate the EE for this task.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from sim_connect import set_suction


TARGET_ALIAS = "/IRB140/target"
TIP_ALIAS = "/IRB140/tip"
SUCTION_ALIAS = "/IRB140/suctionPad"
SUCTION_LOOP_DUMMY = "/IRB140/suctionPad/LoopClosureDummy1"

# World Z heights (target dummy Z, not tip / suction Z). The target dummy
# sits ~32 mm above the suction pad face in the scene, so subtract that
# to get the suction's z. Adjust if the model differs.
HOVER_Z = 0.45      # safe travel height
SCAN_Z = 0.55       # height for vision scan (camera sees a wide patch)
PICK_Z = 0.135      # target z while picking up a 10cm cube (suction face touches cube top)
RELEASE_Z = 0.15    # target z while releasing on a target plane (cube bottom right on plane top)

# Motion tuning
STEP_DT_S = 0.05    # default sim step length (CoppeliaSim default is 50 ms)
MAX_SPEED_M_S = 0.5 # cap on cartesian velocity for interpolated moves
SETTLE_STEPS = 10   # extra sim steps after each motion segment

# Robot base XY in world coords. Used by transit_to() to route long
# transits as polar arcs instead of straight Cartesian lines, which
# would cross the shoulder singularity directly above the base and
# cause the IK to flip the arm "over the top" mid-transit.
# Keep in sync with BASE_XY in main.py.
BASE_XY = (-0.27, 0.05)
TRANSIT_MIN_RADIUS = 0.45   # don't let the arc dip closer than this to the base
TRANSIT_MAX_RADIUS = 0.75   # don't let it exceed published IRB 140 reach
TRANSIT_STRAIGHT_DEG = 20.0 # below this angular sweep, a straight line is safe
RESYNC_RADIUS = 0.55        # mid-reach radius resync() pulls the wrist in to


def _quat_mul(a: list[float], b: list[float]) -> list[float]:
    """Hamilton product of two [x, y, z, w] quaternions (a applied after b)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz]


@dataclass
class Pose:
    x: float
    y: float
    z: float

    def as_list(self) -> list[float]:
        return [self.x, self.y, self.z]


class Robot:
    def __init__(self, client, sim):
        self.client = client
        self.sim = sim
        self.target = sim.getObject(TARGET_ALIAS)
        self.tip = sim.getObject(TIP_ALIAS)
        self.suction = sim.getObject(SUCTION_ALIAS)
        self.loop_dummy = sim.getObject(SUCTION_LOOP_DUMMY)
        # capture the "down" orientation that the scene already provides.
        self._down_quat = sim.getObjectQuaternion(self.target, -1)
        # anchor pose for the plane-finding base-rotation scan: the idle
        # "standard" arm configuration the scene starts in. The link-mounted
        # plane camera is only calibrated in this configuration, so the scan
        # rotates rigidly about this pose (see rigid_base_rotate).
        self._scan_home_pos = sim.getObjectPosition(self.target, -1)
        # Global movement-speed multiplier (1.0 = nominal). The GUI speed
        # slider writes this live. It scales the gross travel motions and
        # the (safe) upward lifts; the delicate pick/place DESCENTS stay at
        # their fixed slow rate regardless, so a fast setting can't shove a
        # neighbour on the way down or drop a cube hard on the plane.
        self.speed_scale = 1.0

    def _scaled(self, n: int) -> int:
        """Scale a waypoint count by the current speed (more speed -> fewer
        waypoints -> bigger per-step jumps -> faster), clamped sensibly."""
        scale = max(0.1, min(self.speed_scale, 8.0))
        return max(2, int(math.ceil(n / scale)))

    def is_holding_something(self) -> int:
        """Return the handle of the shape currently attached to the
        suction pad's loop dummy (= the grabbed cube), or -1 if nothing
        is attached. When idle, the loop dummy is parented to the
        suction body; while holding, it's parented to the grabbed shape."""
        parent = self.sim.getObjectParent(self.loop_dummy)
        if parent == self.suction:
            return -1
        return parent

    # ---------- raw setters ----------

    def get_target_pos(self) -> list[float]:
        return self.sim.getObjectPosition(self.target, -1)

    def set_target_pos(self, pos: list[float]) -> None:
        self.sim.setObjectPosition(self.target, -1, list(pos))
        # keep orientation locked to "down" so the suction always faces -Z.
        self.sim.setObjectQuaternion(self.target, -1, self._down_quat)

    def get_tip_pos(self) -> list[float]:
        return self.sim.getObjectPosition(self.tip, -1)

    # ---------- stepping ----------

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self.client.step()

    def settle(self, n: int = SETTLE_STEPS) -> None:
        """Let the IK solver / dynamics catch up after a motion segment."""
        self.step(n)

    # ---------- interpolated motion ----------

    def move_to(self, dst: Pose, speed: float = MAX_SPEED_M_S) -> None:
        """Move the target dummy in a straight world-frame line from its
        current position to `dst`, interpolating one waypoint per sim
        step. The IK solver follows automatically."""
        start = self.get_target_pos()
        end = dst.as_list()
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        dz = end[2] - start[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < 1e-5:
            return
        # number of steps so that distance/step <= speed*dt, then sped up /
        # slowed down by the global speed multiplier.
        speed = max(0.01, speed * self.speed_scale)
        n = max(2, int(math.ceil(dist / (speed * STEP_DT_S))))
        for i in range(1, n + 1):
            t = i / n
            self.set_target_pos([
                start[0] + dx * t,
                start[1] + dy * t,
                start[2] + dz * t,
            ])
            self.client.step()
        self.settle()

    def hover_over(self, x: float, y: float, z: float = HOVER_Z) -> None:
        self.move_to(Pose(x, y, z))

    def transit_to(self, x: float, y: float, z: float = HOVER_Z) -> None:
        """Move to (x, y, z) along a constant-radius arc around the
        robot base. Use this instead of `move_to` for long transits
        between the spawn area (-X side) and the drop planes (+X side):
        a straight Cartesian line between those would cross right over
        the base, hit the shoulder singularity, and the IK would flip
        the arm "above the robot" mid-move.

        For short hops (angular sweep < TRANSIT_STRAIGHT_DEG) this just
        falls through to `move_to`, since the straight path can't cross
        the singularity anyway."""
        bx, by = BASE_XY
        start = self.get_target_pos()
        sx, sy, sz = start
        r0 = math.hypot(sx - bx, sy - by)
        r1 = math.hypot(x - bx, y - by)
        a0 = math.atan2(sy - by, sx - bx)
        a1 = math.atan2(y - by, x - bx)
        # shortest signed angular delta in (-pi, pi]
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        if abs(da) < math.radians(TRANSIT_STRAIGHT_DEG):
            self.move_to(Pose(x, y, z))
            return
        # travel radius: stay at least as far from base as either endpoint,
        # and never closer than TRANSIT_MIN_RADIUS; cap to reach margin.
        r_travel = min(TRANSIT_MAX_RADIUS,
                       max(TRANSIT_MIN_RADIUS, r0, r1))
        arc_len = abs(da) * r_travel
        # one waypoint per ~4 deg of sweep or ~15 mm of arc length, whichever is finer
        n = self._scaled(max(8, int(math.ceil(max(abs(da) / math.radians(4),
                                                   arc_len / 0.015)))))
        for i in range(1, n + 1):
            t = i / n
            a = a0 + da * t
            # lerp the endpoint radii, then bow outward to r_travel so the
            # middle of the arc never gets closer to the base than the ends.
            lerp_r = r0 * (1 - t) + r1 * t
            rr = lerp_r + max(0.0, r_travel - lerp_r) * math.sin(math.pi * t)
            zz = sz + (z - sz) * t
            self.set_target_pos([
                bx + rr * math.cos(a),
                by + rr * math.sin(a),
                zz,
            ])
            self.client.step()
        self.settle()

    # ---------- compound actions ----------

    def pick_at(self, x: float, y: float) -> bool:
        """Hover -> turn suction on -> descend slowly, stopping the
        instant the suction attaches -> lift. Avoids both (a) collision
        shove from descending too low and (b) timeouts from PICK_Z
        being too high above the cube. Returns True iff holding."""
        self.hover_over(x, y, HOVER_Z)
        set_suction(self.sim, True)
        # slow descent: 7 mm per step from HOVER_Z down to PICK_Z.
        # break as soon as the suction script attaches to anything.
        start_z = HOVER_Z
        end_z = PICK_Z
        n = max(2, int(math.ceil(abs(start_z - end_z) / 0.007)))
        attached = False
        for i in range(1, n + 1):
            t = i / n
            self.set_target_pos([x, y, start_z + (end_z - start_z) * t])
            self.client.step()
            if self.is_holding_something() != -1:
                attached = True
                # give the link constraint one extra tick to settle
                self.step(2)
                break
        # always lift back to HOVER_Z (whether attached or not)
        cur_z = self.get_target_pos()[2]
        n_lift = self._scaled(max(2, int(math.ceil(abs(HOVER_Z - cur_z) / 0.012))))
        for i in range(1, n_lift + 1):
            t = i / n_lift
            self.set_target_pos([x, y, cur_z + (HOVER_Z - cur_z) * t])
            self.client.step()
        self.settle()
        return attached or self.is_holding_something() != -1

    def place_at(self, x: float, y: float) -> bool:
        """Hover -> lower slowly -> let cube settle -> release. Cube
        should touch the plane at RELEASE_Z and have ~zero velocity
        before suction lets go."""
        # Route around the base: a straight Cartesian hover from the
        # pick area (-X) to the drop plane (+X) crosses the shoulder
        # singularity and the IK flips the cube "over the top".
        self.transit_to(x, y, HOVER_Z)
        # slow descent for the place so cube doesn't accumulate velocity
        start_z = HOVER_Z
        end_z = RELEASE_Z
        n = max(2, int(math.ceil(abs(start_z - end_z) / 0.010)))
        for i in range(1, n + 1):
            t = i / n
            self.set_target_pos([x, y, start_z + (end_z - start_z) * t])
            self.client.step()
        # let the cube come to rest on the plane before releasing
        self.step(20)
        was_holding = self.is_holding_something() != -1
        set_suction(self.sim, False)
        # let the link break and cube stabilise before lift
        self.step(20)
        released = was_holding and self.is_holding_something() == -1
        # gentle lift so the suction doesn't drag the cube back up
        n_lift = self._scaled(max(2, int(math.ceil(abs(HOVER_Z - RELEASE_Z) / 0.012))))
        for i in range(1, n_lift + 1):
            t = i / n_lift
            self.set_target_pos([x, y, RELEASE_Z + (HOVER_Z - RELEASE_Z) * t])
            self.client.step()
        self.settle()
        return released

    def resync(self, radius: float = RESYNC_RADIUS) -> None:
        """Recover a canonical (elbow-down) arm configuration after a
        near-full-stretch placement.

        Pulls the wrist straight in along its current bearing to a
        comfortable mid radius -- a pure radial move with no base rotation,
        so the elbow un-straightens and leaves the singular boundary. A
        place out near the reach limit can otherwise leave the IK flipped
        ("elbow bent backwards"); rotating back from there desyncs the tip
        and the next pick misses. Doing the radial pull-in first means the
        later transit starts from a well-conditioned, mid-reach pose, and
        any already-flipped branch resolves back to canonical here."""
        cur = self.get_target_pos()
        bx, by = BASE_XY
        dx, dy = cur[0] - bx, cur[1] - by
        r = math.hypot(dx, dy)
        if r <= radius:
            return  # already comfortably inside the safe band
        f = radius / r
        self.move_to(Pose(bx + dx * f, by + dy * f, HOVER_Z))
        self.settle()

    def go_to_scan_pose(self, scan_xy=(-0.85, 0.05)) -> None:
        """Move to a known pose where the wrist-mounted vision sensor
        sees the cube area from above."""
        self.move_to(Pose(scan_xy[0], scan_xy[1], SCAN_Z))

    # ---------- base-yaw scan (for the link-mounted plane camera) ----------

    def rigid_base_rotate(self, delta_rad: float, settle: int = 10) -> None:
        """Rotate the whole arm about the base's vertical axis by
        `delta_rad` from the captured scan-home pose, keeping the arm's
        shape fixed (a pure joint-1 turn).

        Both the target position AND its orientation are rotated about the
        base Z axis. Rotating only the position (with the wrist locked
        "down", as set_target_pos does) makes the IK contort the arm into a
        different configuration; rotating the orientation too lets the IK
        solve it as a clean base rotation. That preserves the
        link3-mounted plane camera's viewing geometry, which the scene only
        guarantees in this standard configuration."""
        p0 = self._scan_home_pos
        bx, by = BASE_XY
        c, s = math.cos(delta_rad), math.sin(delta_rad)
        nx = bx + c * (p0[0] - bx) - s * (p0[1] - by)
        ny = by + s * (p0[0] - bx) + c * (p0[1] - by)
        qz = [0.0, 0.0, math.sin(delta_rad / 2.0), math.cos(delta_rad / 2.0)]
        self.sim.setObjectPosition(self.target, -1, [nx, ny, p0[2]])
        self.sim.setObjectQuaternion(self.target, -1, _quat_mul(qz, self._down_quat))
        self.step(settle)

    def return_to_scan_home(self) -> None:
        """Restore the standard idle pose (down-facing wrist) after a
        base-rotation scan, so picking resumes from a known configuration."""
        self.sim.setObjectPosition(self.target, -1, list(self._scan_home_pos))
        self.sim.setObjectQuaternion(self.target, -1, self._down_quat)
        self.settle()

    # ---------- fun ----------

    def dance(self, stop_flag=None) -> None:
        """Short EE choreography for the GUI's Dance button: arc sweep,
        horizontal circle around the base, figure-8, three bobs, park.
        Suction stays off. `stop_flag` is an optional callable returning
        True to abort early between segments."""

        def aborted() -> bool:
            return bool(stop_flag and stop_flag())

        set_suction(self.sim, False)

        bx, by = BASE_XY
        r = 0.55   # comfortably inside the IRB 140 reach disc
        z_mid = HOVER_Z
        z_hi = HOVER_Z + 0.08
        z_lo = HOVER_Z - 0.10

        # 1. transit to the dance start pose (front of the robot)
        self.transit_to(bx + r, by, z_mid)
        if aborted():
            return

        # 2. horizontal circle around the base
        steps = 60
        for i in range(steps + 1):
            if aborted():
                return
            a = 2 * math.pi * i / steps
            self.set_target_pos([bx + r * math.cos(a),
                                  by + r * math.sin(a),
                                  z_mid])
            self.client.step()
        self.settle(2)

        # 3. figure-8 (Lissajous: x = r*sin(2t), y = r*sin(t)) in front of robot
        steps = 80
        for i in range(steps + 1):
            if aborted():
                return
            t = 2 * math.pi * i / steps
            self.set_target_pos([bx + r * 0.95 + 0.0 + 0.15 * math.sin(2 * t),
                                  by + 0.30 * math.sin(t),
                                  z_mid])
            self.client.step()
        self.settle(2)

        # 4. three bobs: up-down at the front-center
        for _ in range(3):
            if aborted():
                return
            self.move_to(Pose(bx + r, by, z_hi), speed=0.6)
            if aborted():
                return
            self.move_to(Pose(bx + r, by, z_lo), speed=0.6)
        self.move_to(Pose(bx + r, by, z_mid), speed=0.6)

        # 5. park
        self.hover_over(-0.45, 0.05, HOVER_Z)
