"""Vision pipeline for the wrist-mounted vision sensor.

1. Grab the 256x256 RGB frame from `/visionSensor` via the ZMQ API.
2. Threshold in HSV for red / green / blue.
3. Find the largest contour per colour, compute its image centroid.
4. Back-project each centroid through the camera's intrinsics + world
   pose, intersecting with the plane z = `cube_top_z`, to get the
   world (x, y) where the cube top centre sits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


VISION_ALIAS = "/visionSensor"
CUBE_TOP_Z = 0.10   # cubes are 10 cm tall sitting on z=0, top face at z=0.10
PLANE_Z = 0.002     # the coloured drop planes sit ~2 mm above the floor


# HSV thresholds. OpenCV uses H in [0, 180], S/V in [0, 255].
# Red wraps around 0/180, so we OR two ranges.
#
# Value (brightness) floor is high on purpose: CoppeliaSim shades the
# cubes' vertical side faces darker than the fully-lit horizontal top
# face (its way of faking shadow). A pure primary top face renders at
# V=255, while the shaded sides sit around V~150-180. Without a high V
# floor the detector finds a second blob on a visible side face and
# back-projects a phantom cube. Measured split for a green cube was
# sides V<=156 vs top V=255 -- a clean gap -- so TOP_FACE_V_MIN=200
# keeps the top, drops the sides, with headroom on both ends. The cubes
# only ever get a yaw (z) rotation, so the top face stays horizontal and
# fully lit; this floor is safe across positions.
TOP_FACE_V_MIN = 200
HSV_RANGES = {
    "red":   [((0, 120, TOP_FACE_V_MIN),   (10, 255, 255)),
              ((170, 120, TOP_FACE_V_MIN), (180, 255, 255))],
    "green": [((40, 80, TOP_FACE_V_MIN),   (85, 255, 255))],
    "blue":  [((100, 120, TOP_FACE_V_MIN), (130, 255, 255))],
}


@dataclass
class Detection:
    color: str
    pixel_uv: tuple[int, int]   # image-space centroid (u right, v down)
    world_xy: tuple[float, float]
    area_px: int


# Above this oriented-bbox aspect ratio, treat a single same-color blob
# as multiple touching cubes and split it into N centroids along the
# long axis (N = round(aspect)). Below this it's accepted as one cube.
# Cubes that are slightly tilted or partially occluded sit at ~1.0-1.2,
# so 1.3 leaves headroom against false splits.
CLUSTER_SPLIT_ASPECT = 1.3

# After back-projecting, merge same-color detections whose world XY are
# closer than this (metres). The spawner keeps cube centres at least
# MIN_SEP=0.12 m apart, so two *real* same-color cubes can never land
# inside this radius -- anything that does is an over-split of one cube's
# top face (e.g. a frame-edge-clipped or perspective-foreshortened top
# whose wedge shape tricks the aspect-ratio cluster split). Merging them
# collapses the phantom back into one blob at the face centroid. Half of
# MIN_SEP gives a clean margin below the real-cube spacing.
MERGE_WORLD_DIST_M = 0.06


def _split_contour_centroids(contour) -> list[tuple[int, int]]:
    """Return one pixel centroid per cube in this contour. For an
    isolated cube the contour's oriented bbox is roughly square and we
    return a single moment centroid. For a row of N touching same-color
    cubes the bbox is N:1, so we lay N centroids evenly along its long
    axis."""
    rect = cv2.minAreaRect(contour)  # ((cx, cy), (w, h), angle_deg)
    (cx, cy), (w, h), angle_deg = rect
    long_side = max(w, h)
    short_side = max(min(w, h), 1.0)
    aspect = long_side / short_side
    if aspect < CLUSTER_SPLIT_ASPECT:
        # plain moment centroid -- more accurate than bbox center for a
        # single blob (handles minor occlusion / mask noise gracefully).
        M = cv2.moments(contour)
        if M["m00"] == 0:
            return [(int(cx), int(cy))]
        return [(int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))]
    n = max(2, int(round(aspect)))
    # unit vector along the long side of the oriented bbox
    long_angle = math.radians(angle_deg) if w >= h else math.radians(angle_deg + 90)
    ux, uy = math.cos(long_angle), math.sin(long_angle)
    spacing = long_side / n
    return [
        (int(cx + ux * (i - (n - 1) / 2) * spacing),
         int(cy + uy * (i - (n - 1) / 2) * spacing))
        for i in range(n)
    ]


def _merge_nearby(dets: list["Detection"]) -> list["Detection"]:
    """Collapse same-color detections that sit within MERGE_WORLD_DIST_M
    of each other in world XY into a single detection at their
    area-weighted centroid (summed area). Real cubes are >=MIN_SEP apart
    so this only ever merges an over-split of one cube's top face."""
    merged: list[Detection] = []
    for d in dets:
        for i, m in enumerate(merged):
            if m.color != d.color:
                continue
            if math.hypot(m.world_xy[0] - d.world_xy[0],
                          m.world_xy[1] - d.world_xy[1]) <= MERGE_WORLD_DIST_M:
                wa, wb = m.area_px, d.area_px
                tot = wa + wb
                merged[i] = Detection(
                    color=m.color,
                    pixel_uv=((m.pixel_uv[0] * wa + d.pixel_uv[0] * wb) // tot,
                              (m.pixel_uv[1] * wa + d.pixel_uv[1] * wb) // tot),
                    world_xy=((m.world_xy[0] * wa + d.world_xy[0] * wb) / tot,
                              (m.world_xy[1] * wa + d.world_xy[1] * wb) / tot),
                    area_px=tot)
                break
        else:
            merged.append(d)
    return merged


class Vision:
    def __init__(self, sim, alias: str = VISION_ALIAS):
        self.sim = sim
        self.handle = sim.getObject(alias)
        res = sim.getVisionSensorResolution(self.handle)
        self.width, self.height = int(res[0]), int(res[1])
        self.fov = float(sim.getObjectFloatParam(
            self.handle, sim.visionfloatparam_perspective_angle))
        # focal length in pixels (square sensor, both axes equal here).
        # f = (W/2) / tan(fov/2)
        self.fx = (self.width / 2.0) / math.tan(self.fov / 2.0)
        self.fy = (self.height / 2.0) / math.tan(self.fov / 2.0)
        self.cx = self.width / 2.0
        self.cy = self.height / 2.0

    # ---------- frame capture ----------

    def capture_bgr(self) -> np.ndarray:
        """Return the current vision sensor frame as a BGR uint8 image
        with top-left origin (OpenCV convention)."""
        buf, res = self.sim.getVisionSensorImg(self.handle)
        w, h = int(res[0]), int(res[1])
        img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
        # CoppeliaSim returns bottom-left origin RGB; flip vertically and
        # swap to BGR for OpenCV.
        img = np.flipud(img)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img

    # ---------- back-projection ----------

    def _camera_world_basis(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (R_world_from_cam, cam_position_world). R has the
        camera's local-axis vectors as columns expressed in world."""
        # sim.getObjectMatrix returns 12 floats: [m00 m01 m02 tx m10 m11 m12 ty m20 m21 m22 tz]
        m = self.sim.getObjectMatrix(self.handle, -1)
        m = np.array(m, dtype=np.float64).reshape(3, 4)
        R = m[:, :3]      # rotation: world_v = R @ cam_v
        t = m[:, 3]       # camera origin in world
        return R, t

    def pixel_to_world(self, u: float, v: float, plane_z: float) -> tuple[float, float]:
        """Back-project the pixel (u,v) through the pinhole model and
        intersect with the plane z = plane_z in the world frame.

        Convention: pixel (0,0) is top-left in the saved image. The
        CoppeliaSim vision sensor's local +X/+Y axes are EFFECTIVELY
        rotated 180° around the optical axis relative to OpenCV pinhole
        convention (image right = cam -X, image down = cam -Y), so we
        negate dx and dy. This bug was invisible in per-cube scans
        because the target cube was always at image centre where 180°
        rotation is identity; it only surfaced with overview scans."""
        R, t = self._camera_world_basis()
        # ray direction in camera frame -- negate to correct for the
        # 180° image rotation, per the comment above.
        dx = -(u - self.cx) / self.fx
        dy = -(v - self.cy) / self.fy
        d_cam = np.array([dx, dy, 1.0], dtype=np.float64)
        # rotate into world
        d_world = R @ d_cam
        if abs(d_world[2]) < 1e-9:
            raise ValueError("Ray is parallel to target plane, cannot intersect.")
        s = (plane_z - t[2]) / d_world[2]
        if s <= 0:
            # the plane is behind the camera — usually means the optical-axis
            # convention is the opposite (camera looking along local -Z, not +Z).
            # Try flipping the ray and re-intersecting.
            d_cam_flip = np.array([-dx, -dy, -1.0], dtype=np.float64)
            d_world = R @ d_cam_flip
            s = (plane_z - t[2]) / d_world[2]
        wx = t[0] + s * d_world[0]
        wy = t[1] + s * d_world[1]
        return float(wx), float(wy)

    # ---------- color detection ----------

    def detect_colors(self, plane_z: float = CUBE_TOP_Z,
                      min_area: int = 150,
                      bgr: np.ndarray | None = None) -> list[Detection]:
        """Capture a frame (or use given one) and return one Detection
        per colored blob found (all of them, not just the largest)."""
        if bgr is None:
            bgr = self.capture_bgr()
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        out: list[Detection] = []
        for color, ranges in HSV_RANGES.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                area = cv2.contourArea(c)
                if area < min_area:
                    continue
                # split same-color clusters (adjacent cubes that merged
                # into one connected component) into per-cube centroids.
                centers = _split_contour_centroids(c)
                per_cube_area = int(area / len(centers))
                for u, v in centers:
                    wx, wy = self.pixel_to_world(u, v, plane_z)
                    out.append(Detection(color=color, pixel_uv=(u, v),
                                         world_xy=(wx, wy),
                                         area_px=per_cube_area))
        return _merge_nearby(out)

    def detect_planes(self, plane_z: float = PLANE_Z, min_area: int = 2500,
                      bgr: np.ndarray | None = None) -> list[Detection]:
        """Return the single largest blob per colour, back-projected to the
        floor -- meant for finding the big solid coloured drop planes.

        Unlike `detect_colors`, this does NOT split clusters or merge: a
        plane is one large square, so we just take each colour's largest
        contour and its moment centroid. Use a higher `min_area` than the
        cube detector so partial/oblique glances are ignored; the caller
        keeps the largest area seen across a sweep (most fully in view)."""
        if bgr is None:
            bgr = self.capture_bgr()
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        out: list[Detection] = []
        for color, ranges in HSV_RANGES.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best = None
            best_area = 0.0
            for c in contours:
                a = cv2.contourArea(c)
                if a > best_area:
                    best_area, best = a, c
            if best is None or best_area < min_area:
                continue
            M = cv2.moments(best)
            if M["m00"] == 0:
                continue
            u = M["m10"] / M["m00"]
            v = M["m01"] / M["m00"]
            wx, wy = self.pixel_to_world(u, v, plane_z)
            out.append(Detection(color=color, pixel_uv=(int(u), int(v)),
                                 world_xy=(wx, wy), area_px=int(best_area)))
        return out

    def annotate(self, bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """Draw circles + labels on a copy of `bgr` for debugging."""
        out = bgr.copy()
        color_bgr = {"red": (0, 0, 255), "green": (0, 255, 0), "blue": (255, 0, 0)}
        for d in detections:
            cv2.circle(out, d.pixel_uv, 8, color_bgr[d.color], 2)
            label = f"{d.color} ({d.world_xy[0]:+.3f}, {d.world_xy[1]:+.3f})"
            cv2.putText(out, label, (d.pixel_uv[0] + 12, d.pixel_uv[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color_bgr[d.color], 1)
        return out
