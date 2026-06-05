"""IRB 140 Pick & Place — Control Panel  (extended)

Tabs:
  1. Robot    — CoppeliaSim pick-and-place controller (original functionality).
  2. TSP      — Algorithm comparison: BT / HC / NN / SA / GA with graphs.
  3. NLP      — TF-IDF text classification with multiple dictionaries.
  4. Echipa   — Team information.
"""
from __future__ import annotations

import sys
import traceback

import numpy as np
from PyQt6.QtCore import Qt, QObject, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QFont, QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QPlainTextEdit, QPushButton,
    QScrollArea, QSizePolicy, QSlider, QSpinBox, QDoubleSpinBox, QCheckBox,
    QComboBox, QStackedWidget, QStatusBar, QTabWidget, QVBoxLayout,
    QWidget, QSplitter,
)

try:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    import matplotlib
    matplotlib.rcParams.update({"font.size": 9})
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False

from sim_connect import connect, patch_suction_script, restore_suction_script
from robot import Robot, Pose
from vision import Vision
from main_vision import run_pick_place_loop
from main import spawn_cubes_randomly
import tsp_algorithms as tsp
import nlp_module as nlp


# -- Team info — edit these fields --------------------------------------------
TEAM_INFO = {
    "team_name": "Echipa IA",
    "discipline": "Inteligenta Artificiala",
    "year": "2025-2026",
    "university": 'Universitatea "Stefan cel Mare" Suceava',
    "members": [
        {"name": "Adelin Prelipcean", "initials": "AP", "color": "#4a90d9"},
        {"name": "Boca Gheorghe",     "initials": "BG", "color": "#e87040"},
        {"name": "Opritescu Cosmin-Mihai","initials": "OCM", "color": "#5cb85c"},
    ],
}


# -- Matplotlib canvas --------------------------------------------------------

class _MplCanvas(FigureCanvas):
    def __init__(self, parent=None, figsize=(8, 4)):
        self.fig = Figure(figsize=figsize, tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
        sp = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setSizePolicy(sp)
        self.setMinimumSize(360, 220)

    def clear_fig(self):
        self.fig.clear()
        self.draw()


def _canvas_or_label(parent=None, figsize=(8, 4)):
    if MPL_AVAILABLE:
        return _MplCanvas(parent, figsize)
    lbl = QLabel("Instalati matplotlib:\npip install matplotlib", parent)
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lbl.setStyleSheet("background:#1e1e1e;color:#aaa;border:1px solid #444;")
    return lbl


# -- stdout -> Qt signal ------------------------------------------------------

class _StreamToSignal:
    def __init__(self, emit_line):
        self._emit = emit_line
        self._buf = ""

    def write(self, text):
        if not text:
            return
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._emit(line)

    def flush(self):
        if self._buf:
            self._emit(self._buf)
            self._buf = ""


# =============================================================================
# Worker: CoppeliaSim robot
# =============================================================================

class SimWorker(QObject):
    log_line     = pyqtSignal(str)
    frame_ready  = pyqtSignal(object)
    status_changed = pyqtSignal(str)
    state_changed  = pyqtSignal(bool, bool, bool)
    task_finished  = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.client = self.sim = self.robot = self.vision = None
        self.original_script = None
        self.spawned: list = []
        self._connected = self._sim_running = self._task_busy = False
        self._stop_requested = False
        self._speed_scale = 1.0

    def _emit_state(self):
        self.state_changed.emit(self._connected, self._sim_running, self._task_busy)

    def _run_with_stdout(self, name: str, fn):
        self._stop_requested = False
        self._task_busy = True
        self._emit_state()
        old = sys.stdout
        sys.stdout = _StreamToSignal(self.log_line.emit)
        try:
            fn()
        except Exception as e:
            for line in traceback.format_exc().splitlines():
                self.log_line.emit(line)
            self._handle_sim_exception(e)
        finally:
            sys.stdout = old
            self._task_busy = False
            self._emit_state()
            self.task_finished.emit(name)

    def _handle_sim_exception(self, e: Exception):
        msg = str(e).lower()
        if any(s in msg for s in ("zmq", "timeout", "timed out", "connection",
                                   "abort", "remote", "no reply", "broken pipe")):
            self.log_line.emit("[gui] sim connection looks broken; resetting state")
            self.client = self.sim = self.robot = self.vision = None
            self.original_script = None
            self._sim_running = self._connected = False
            self.status_changed.emit("disconnected (connection lost)")

    def _stop_flag(self): return self._stop_requested

    @pyqtSlot()
    def connect_sim(self):
        if self._connected:
            self.log_line.emit("[gui] already connected"); return
        try:
            self.log_line.emit("[gui] connecting to CoppeliaSim ZMQ remote API ...")
            self.client, self.sim = connect()
            self.original_script = patch_suction_script(self.sim)
            self._connected = True
            self.status_changed.emit("connected")
            self.log_line.emit("[gui] connected; suction script patched")
        except Exception as e:
            self.log_line.emit(f"[gui] connect failed: {e}")
        self._emit_state()

    @pyqtSlot(object)
    def start_sim(self, seed=None):
        if not self._connected:
            self.log_line.emit("[gui] not connected"); return
        if self._sim_running:
            self.log_line.emit("[gui] sim already running"); return

        def go():
            # spawn the cubes while the sim is still stopped
            self.spawned = spawn_cubes_randomly(self.sim, seed=seed)
            print(f"[gui] spawned {len(self.spawned)} cubes (seed={seed}):")
            for h, alias, color, pos in self.spawned:
                print(f"  {alias:20s} ({color:5s}) at ({pos[0]:+.3f}, {pos[1]:+.3f})")

            self.client.setStepping(True)
            self.robot = Robot(self.client, self.sim)
            self.robot.speed_scale = self._speed_scale
            self.vision = Vision(self.sim)
            self.sim.startSimulation()
            self.client.step()
            self._sim_running = True
            self.status_changed.emit("simulation running")
            print("[gui] simulation started — click Pick & Place")

        self._run_with_stdout("start_sim", go)

    @pyqtSlot()
    def stop_sim(self):
        if not self._connected or not self._sim_running:
            self.log_line.emit("[gui] sim is not running"); return

        def go():
            print("[gui] stopping simulation ...")
            self.sim.stopSimulation()
            while self.sim.getSimulationState() != self.sim.simulation_stopped:
                pass
            self._sim_running = False
            self.robot = self.vision = None
            self.status_changed.emit("simulation stopped")
            print("[gui] simulation stopped")

        self._run_with_stdout("stop_sim", go)

    @pyqtSlot()
    def disconnect_sim(self):
        if not self._connected: return

        def go():
            try:
                if self._sim_running:
                    self.sim.stopSimulation()
                    while self.sim.getSimulationState() != self.sim.simulation_stopped:
                        pass
                    self._sim_running = False
                restore_suction_script(self.sim, self.original_script)
            finally:
                self.client = self.sim = self.robot = self.vision = None
                self._connected = False
                self.status_changed.emit("disconnected")
                print("[gui] disconnected")

        self._run_with_stdout("disconnect", go)

    @pyqtSlot(bool)
    def run_pick_place(self, wide_scan=True):
        if not (self._sim_running and self.robot and self.vision):
            self.log_line.emit("[gui] start the simulation first"); return

        def go():
            print(f"[gui] starting pick & place "
                  f"({'wide' if wide_scan else 'fast'} vision sweep) ...")
            stats = run_pick_place_loop(
                self.robot, self.vision, self.sim, self.spawned,
                stop_flag=self._stop_flag, on_frame=self.frame_ready.emit,
                wide_scan=wide_scan,
            )
            print(f"[gui] pick & place done: {stats}")

        self._run_with_stdout("pick_place", go)

    @pyqtSlot()
    def dance(self):
        if not (self._sim_running and self.robot):
            self.log_line.emit("[gui] start the simulation first"); return

        def go():
            print("[gui] dance mode!")
            self.robot.dance(stop_flag=self._stop_flag)
            print("[gui] dance complete")

        self._run_with_stdout("dance", go)

    @pyqtSlot(float, float, float)
    def jog(self, dx: float, dy: float, dz: float):
        """Nudge the EE target by (dx, dy, dz) in world metres. Kept light
        (no stdout swap / task-finished log) so repeated jogs stay snappy;
        still flips the busy flag so the buttons disable during the move and
        a jog can't overlap another task."""
        if not (self._sim_running and self.robot):
            self.log_line.emit("[gui] start the simulation first"); return
        if self._task_busy:
            return
        self._task_busy = True
        self._emit_state()
        try:
            cur = self.robot.get_target_pos()
            nx, ny, nz = cur[0] + dx, cur[1] + dy, max(0.05, cur[2] + dz)
            self.robot.move_to(Pose(nx, ny, nz))
            self.log_line.emit(f"[gui] jog -> ({nx:+.3f}, {ny:+.3f}, {nz:+.3f})")
        except Exception as e:
            for line in traceback.format_exc().splitlines():
                self.log_line.emit(line)
            self._handle_sim_exception(e)
        finally:
            self._task_busy = False
            self._emit_state()

    @pyqtSlot()
    def request_stop(self):
        self._stop_requested = True
        self.log_line.emit("[gui] stop requested")

    @pyqtSlot(float)
    def set_speed(self, scale: float):
        # Called on a DirectConnection so it applies live even while a task
        # is running (the worker thread's event loop is blocked then).
        # Writing a single float attribute across threads is safe enough here.
        self._speed_scale = scale
        if self.robot is not None:
            self.robot.speed_scale = scale

    @pyqtSlot()
    def tick_idle_frame(self):
        if self._task_busy or not (self._sim_running and self.vision and self.client):
            return
        try:
            self.client.step()
            bgr = self.vision.capture_bgr()
            self.frame_ready.emit(bgr)
        except Exception as e:
            self.log_line.emit(f"[gui] idle frame failed: {e}")
            self._handle_sim_exception(e)


# =============================================================================
# Worker: TSP algorithms
# =============================================================================

class TspWorker(QObject):
    log_line       = pyqtSignal(str)
    result_ready   = pyqtSignal(object)
    benchmark_ready = pyqtSignal(object)
    finished       = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._stop = False

    def _stop_flag(self): return self._stop

    @pyqtSlot(str, int, object, object)
    def run_algo(self, algo: str, n: int, matrix: list, params: dict):
        self._stop = False
        old = sys.stdout
        sys.stdout = _StreamToSignal(self.log_line.emit)
        try:
            result = self._dispatch(algo, n, matrix, params)
            self.result_ready.emit(result)
        except Exception:
            for line in traceback.format_exc().splitlines():
                self.log_line.emit(line)
        finally:
            sys.stdout = old
            self.finished.emit()

    def _dispatch(self, algo, n, matrix, params):
        sf = self._stop_flag
        if algo == "Backtracking":
            tour, cost, elapsed, sols = tsp.backtracking(
                n, matrix, mode=params["mode"],
                time_limit=params.get("time_limit", 30.0),
                y_limit=params.get("y_limit", 10), stop_flag=sf)
            print(f"[TSP] BT  cost={cost:.0f}  solutii={sols}  timp={elapsed:.3f}s")
            return {"algo": algo, "n": n, "tour": tour, "cost": cost,
                    "elapsed": elapsed, "history": None, "extra": sols}
        if algo == "Nearest Neighbor":
            tour, cost, elapsed, history = tsp.nearest_neighbor(
                n, matrix, multistart=params.get("multistart", True), stop_flag=sf)
            print(f"[TSP] NN  cost={cost:.0f}  start-uri={len(history)}  timp={elapsed:.3f}s")
            return {"algo": algo, "n": n, "tour": tour, "cost": cost,
                    "elapsed": elapsed, "history": history, "extra": None}
        if algo == "Hill Climbing":
            tour, cost, elapsed, history = tsp.hill_climbing(
                n, matrix, restarts=params.get("restarts", 20), stop_flag=sf)
            print(f"[TSP] HC  cost={cost:.0f}  restarts={len(history)}  timp={elapsed:.3f}s")
            return {"algo": algo, "n": n, "tour": tour, "cost": cost,
                    "elapsed": elapsed, "history": history, "extra": None}
        if algo == "Simulated Annealing":
            tour, cost, elapsed, history = tsp.simulated_annealing(
                n, matrix, T_start=params.get("T_start", 1000.0),
                cooling=params.get("cooling", 0.995),
                max_iter=params.get("max_iter", 50000), stop_flag=sf)
            print(f"[TSP] SA  cost={cost:.0f}  timp={elapsed:.3f}s")
            return {"algo": algo, "n": n, "tour": tour, "cost": cost,
                    "elapsed": elapsed, "history": history, "extra": None}
        if algo == "Genetic Algorithm":
            tour, cost, elapsed, history = tsp.genetic_algorithm(
                n, matrix, pop_size=params.get("pop_size", 80),
                generations=params.get("generations", 150),
                mutation_rate=params.get("mutation_rate", 0.02),
                elite=params.get("elite", 2), stop_flag=sf)
            print(f"[TSP] GA  cost={cost:.0f}  generatii={len(history)}  timp={elapsed:.3f}s")
            return {"algo": algo, "n": n, "tour": tour, "cost": cost,
                    "elapsed": elapsed, "history": history, "extra": None}
        raise ValueError(f"Unknown algo: {algo}")

    @pyqtSlot(object, int, int)
    def run_benchmark(self, n_values: list, seed: int, bt_max_n: int):
        self._stop = False
        old = sys.stdout
        sys.stdout = _StreamToSignal(self.log_line.emit)
        try:
            print(f"[TSP] Benchmark  N={n_values}  seed={seed}  bt_max={bt_max_n}")
            results = tsp.run_benchmark(n_values, seed=seed, bt_max_n=bt_max_n,
                                         stop_flag=self._stop_flag)
            for n, row in results.items():
                parts = "  ".join(
                    f"{k.upper()}={v[0]:.0f}({v[1]:.2f}s)" for k, v in row.items())
                print(f"  N={n:3d}: {parts}")
            self.benchmark_ready.emit(results)
        except Exception:
            for line in traceback.format_exc().splitlines():
                self.log_line.emit(line)
        finally:
            sys.stdout = old
            self.finished.emit()

    @pyqtSlot()
    def request_stop(self):
        self._stop = True
        self.log_line.emit("[TSP] stop solicitat")


# =============================================================================
# Worker: NLP
# =============================================================================

class NlpWorker(QObject):
    log_line     = pyqtSignal(str)
    result_ready = pyqtSignal(object)
    all_ready    = pyqtSignal(object)
    finished     = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._stop = False

    def _stop_flag(self): return self._stop

    @pyqtSlot(str, str, object)
    def run_single(self, clf_name: str, vec_name: str, categories):
        self._stop = False
        old = sys.stdout
        sys.stdout = _StreamToSignal(self.log_line.emit)
        try:
            print(f"[NLP] {clf_name}  |  {vec_name}")
            r = nlp.run_experiment(clf_name, vec_name, categories, self._stop_flag)
            if r:
                print(f"[NLP] Acuratete: {r['accuracy']*100:.1f}%  Timp: {r['elapsed']:.1f}s")
                self.result_ready.emit(r)
        except Exception:
            for line in traceback.format_exc().splitlines():
                self.log_line.emit(line)
        finally:
            sys.stdout = old
            self.finished.emit()

    @pyqtSlot(str, object)
    def run_all(self, vec_name: str, categories):
        self._stop = False
        old = sys.stdout
        sys.stdout = _StreamToSignal(self.log_line.emit)
        try:
            print(f"[NLP] Toti clasificatorii  |  {vec_name}")
            results = nlp.run_all_classifiers(vec_name, categories, self._stop_flag)
            for r in results:
                print(f"  {r['clf_name']:30s} -> {r['accuracy']*100:.1f}%  ({r['elapsed']:.1f}s)")
            self.all_ready.emit(results)
        except Exception:
            for line in traceback.format_exc().splitlines():
                self.log_line.emit(line)
        finally:
            sys.stdout = old
            self.finished.emit()

    @pyqtSlot()
    def request_stop(self):
        self._stop = True
        self.log_line.emit("[NLP] stop solicitat")


# =============================================================================
# Main window — 4 tabs
# =============================================================================

class MainWindow(QMainWindow):
    # Robot signals
    sig_connect    = pyqtSignal()
    sig_disconnect = pyqtSignal()
    sig_start_sim  = pyqtSignal(object)
    sig_stop_sim   = pyqtSignal()
    sig_run_pp     = pyqtSignal(bool)
    sig_dance      = pyqtSignal()
    sig_stop_task  = pyqtSignal()
    sig_idle_tick  = pyqtSignal()
    sig_set_speed  = pyqtSignal(float)
    sig_jog        = pyqtSignal(float, float, float)

    # TSP signals
    sig_tsp_run       = pyqtSignal(str, int, object, object)
    sig_tsp_benchmark = pyqtSignal(object, int, int)
    sig_tsp_stop      = pyqtSignal()

    # NLP signals
    sig_nlp_single = pyqtSignal(str, str, object)
    sig_nlp_all    = pyqtSignal(str, object)
    sig_nlp_stop   = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("IRB 140 — IA Control Panel")
        self.resize(1300, 840)

        self._current_tsp_matrix: list | None = None
        self._current_tsp_n: int = 12

        self._setup_workers()

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_robot_tab(), "Robot (CoppeliaSim)")
        self.tabs.addTab(self._build_tsp_tab(),   "TSP — Algoritmi")
        self.tabs.addTab(self._build_nlp_tab(),   "NLP — Clasificare")
        self.tabs.addTab(self._build_team_tab(),  "Echipa")
        self.setCentralWidget(self.tabs)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("disconnected")

        self._idle_timer = QTimer(self)
        self._idle_timer.setInterval(150)
        self._idle_timer.timeout.connect(lambda: self.sig_idle_tick.emit())
        self._idle_timer.start()

        self._set_robot_buttons(False, False, False)
        self._set_tsp_busy(False)
        self._set_nlp_busy(False)

    # -------------------------------------------------------------------------

    def _setup_workers(self):
        self._sim_thread = QThread(self)
        self._sim_worker = SimWorker()
        self._sim_worker.moveToThread(self._sim_thread)
        self._sim_thread.start()

        self._tsp_thread = QThread(self)
        self._tsp_worker = TspWorker()
        self._tsp_worker.moveToThread(self._tsp_thread)
        self._tsp_thread.start()

        self._nlp_thread = QThread(self)
        self._nlp_worker = NlpWorker()
        self._nlp_worker.moveToThread(self._nlp_thread)
        self._nlp_thread.start()

    # =========================================================================
    # Tab 1 — Robot
    # =========================================================================

    def _build_robot_tab(self) -> QWidget:
        w = QWidget()

        self.btn_connect    = QPushButton("Connect")
        self.btn_disconnect = QPushButton("Disconnect")
        self.btn_start_sim  = QPushButton("Start Sim")
        self.btn_stop_sim   = QPushButton("Stop Sim")

        self.seed_edit = QLineEdit()
        self.seed_edit.setPlaceholderText("seed (blank = random)")
        self.seed_edit.setMaximumWidth(150)
        self.seed_edit.setToolTip(
            "Optional integer seed for randomizing the spawned cubes.\n"
            "Leave blank for a fresh random layout each Start Sim.")

        top = QHBoxLayout()
        top.addWidget(self.btn_connect)
        top.addWidget(self.btn_disconnect)
        top.addSpacing(16)
        top.addWidget(QLabel("Seed:"))
        top.addWidget(self.seed_edit)
        top.addWidget(self.btn_start_sim)
        top.addWidget(self.btn_stop_sim)
        top.addStretch(1)

        self.vision_label = QLabel("vision sensor — sim not running")
        self.vision_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.vision_label.setMinimumSize(384, 384)
        self.vision_label.setStyleSheet(
            "background:#101010;color:#777;border:1px solid #333;")
        self.vision_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        cam_box = QGroupBox("Wrist camera (live)")
        cl = QVBoxLayout(); cl.addWidget(self.vision_label)
        cam_box.setLayout(cl)

        self.btn_pick      = QPushButton("Pick && Place")
        self.btn_dance     = QPushButton("Dance")
        self.btn_stop_task = QPushButton("Stop Task")
        for b in (self.btn_pick, self.btn_dance, self.btn_stop_task):
            b.setMinimumHeight(40)
        self.btn_dance.setStyleSheet(
            "QPushButton{background:#5b2a86;color:white;font-weight:bold;}"
            "QPushButton:disabled{background:#3a2056;color:#999;}")
        self.btn_stop_task.setStyleSheet(
            "QPushButton{background:#8b1a1a;color:white;}"
            "QPushButton:disabled{background:#4a1212;color:#888;}")
        self.chk_wide_scan = QCheckBox("Wide vision sweep (slower)")
        self.chk_wide_scan.setChecked(True)
        self.chk_wide_scan.setToolTip(
            "On: tile several look-down poses to cover the whole spawn area "
            "(full coverage, slower).\n"
            "Off: a single centre frame each round (faster, may miss cubes "
            "near the edges of a wide spawn area).")

        self.speed_label = QLabel("Speed: 1.00x")
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(25, 300)   # 0.25x .. 3.00x
        self.speed_slider.setValue(100)
        self.speed_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.speed_slider.setTickInterval(25)
        self.speed_slider.setToolTip(
            "Robot movement speed multiplier (0.25x - 3.0x).\n"
            "Scales travel and lift motions; takes effect live, even mid-task.\n"
            "The careful pick/place descents stay slow for grab/drop safety.")

        # ---- manual jog controls ----
        self.jog_step = QDoubleSpinBox()
        self.jog_step.setRange(0.01, 0.20)
        self.jog_step.setSingleStep(0.01)
        self.jog_step.setValue(0.05)
        self.jog_step.setDecimals(2)
        self.jog_step.setSuffix(" m")
        self.jog_step.setToolTip(
            "How far each jog button nudges the end-effector.\n"
            "The arm keeps its downward (suction-facing) orientation.")

        self.btn_xp = QPushButton("+X")
        self.btn_xm = QPushButton("-X")
        self.btn_yp = QPushButton("+Y")
        self.btn_ym = QPushButton("-Y")
        self.btn_zp = QPushButton("+Z")
        self.btn_zm = QPushButton("-Z")
        self._jog_buttons = [self.btn_xp, self.btn_xm, self.btn_yp,
                             self.btn_ym, self.btn_zp, self.btn_zm]
        for b in self._jog_buttons:
            b.setMinimumHeight(34)
        self.btn_xp.setToolTip("Move forward (world +X)")
        self.btn_xm.setToolTip("Move back (world -X)")
        self.btn_yp.setToolTip("Move left (world +Y)")
        self.btn_ym.setToolTip("Move right (world -Y)")
        self.btn_zp.setToolTip("Move up (world +Z)")
        self.btn_zm.setToolTip("Move down (world -Z)")

        jog_grid = QGridLayout()
        jog_grid.addWidget(QLabel("Step:"), 0, 0)
        jog_grid.addWidget(self.jog_step, 0, 1, 1, 2)
        jog_grid.addWidget(self.btn_xp, 1, 1)   # forward = top
        jog_grid.addWidget(self.btn_yp, 2, 0)   # left
        jog_grid.addWidget(self.btn_xm, 2, 1)   # back = bottom-centre
        jog_grid.addWidget(self.btn_ym, 2, 2)   # right
        jog_grid.addWidget(self.btn_zp, 3, 0)   # up
        jog_grid.addWidget(self.btn_zm, 3, 2)   # down
        manual_box = QGroupBox("Manual control")
        manual_box.setLayout(jog_grid)

        task_box = QGroupBox("Tasks")
        tbl = QVBoxLayout()
        tbl.addWidget(self.btn_pick)
        tbl.addWidget(self.chk_wide_scan)
        tbl.addWidget(self.speed_label)
        tbl.addWidget(self.speed_slider)
        tbl.addWidget(self.btn_dance)
        tbl.addWidget(manual_box)
        tbl.addWidget(self.btn_stop_task)
        tbl.addStretch(1)
        task_box.setLayout(tbl)
        task_box.setMaximumWidth(220)

        self.robot_log = QPlainTextEdit()
        self.robot_log.setReadOnly(True)
        self.robot_log.setMaximumBlockCount(4000)
        self.robot_log.setStyleSheet(
            "QPlainTextEdit{background:#1b1b1b;color:#d8d8d8;"
            "font-family:Consolas,monospace;font-size:11px;}")
        log_box = QGroupBox("Log")
        ll = QVBoxLayout(); ll.addWidget(self.robot_log)
        log_box.setLayout(ll)

        mid = QHBoxLayout()
        mid.addWidget(cam_box, 3)
        mid.addWidget(task_box, 1)
        root = QVBoxLayout()
        root.addLayout(top)
        root.addLayout(mid, 3)
        root.addWidget(log_box, 2)
        w.setLayout(root)

        Q = Qt.ConnectionType.QueuedConnection
        D = Qt.ConnectionType.DirectConnection
        self.sig_connect.connect(self._sim_worker.connect_sim, Q)
        self.sig_disconnect.connect(self._sim_worker.disconnect_sim, Q)
        self.sig_start_sim.connect(self._sim_worker.start_sim, Q)
        self.sig_stop_sim.connect(self._sim_worker.stop_sim, Q)
        self.sig_run_pp.connect(self._sim_worker.run_pick_place, Q)
        self.sig_dance.connect(self._sim_worker.dance, Q)
        self.sig_stop_task.connect(self._sim_worker.request_stop, D)
        self.sig_idle_tick.connect(self._sim_worker.tick_idle_frame, Q)
        # Direct so the speed change applies live even while a task is running.
        self.sig_set_speed.connect(self._sim_worker.set_speed, D)
        self.sig_jog.connect(self._sim_worker.jog, Q)

        self._sim_worker.log_line.connect(self._on_robot_log)
        self._sim_worker.frame_ready.connect(self._on_frame)
        self._sim_worker.status_changed.connect(self.statusBar().showMessage)
        self._sim_worker.state_changed.connect(self._on_robot_state)
        self._sim_worker.task_finished.connect(
            lambda n: self._on_robot_log(f"[gui] task '{n}' finished"))

        self.btn_connect.clicked.connect(lambda: self.sig_connect.emit())
        self.btn_disconnect.clicked.connect(lambda: self.sig_disconnect.emit())
        self.btn_start_sim.clicked.connect(self._on_start_sim_clicked)
        self.btn_stop_sim.clicked.connect(lambda: self.sig_stop_sim.emit())
        self.btn_pick.clicked.connect(
            lambda: self.sig_run_pp.emit(self.chk_wide_scan.isChecked()))
        self.btn_dance.clicked.connect(lambda: self.sig_dance.emit())
        self.btn_stop_task.clicked.connect(lambda: self.sig_stop_task.emit())
        self.speed_slider.valueChanged.connect(self._on_speed_changed)
        self.btn_xp.clicked.connect(lambda: self.sig_jog.emit(self.jog_step.value(), 0.0, 0.0))
        self.btn_xm.clicked.connect(lambda: self.sig_jog.emit(-self.jog_step.value(), 0.0, 0.0))
        self.btn_yp.clicked.connect(lambda: self.sig_jog.emit(0.0, self.jog_step.value(), 0.0))
        self.btn_ym.clicked.connect(lambda: self.sig_jog.emit(0.0, -self.jog_step.value(), 0.0))
        self.btn_zp.clicked.connect(lambda: self.sig_jog.emit(0.0, 0.0, self.jog_step.value()))
        self.btn_zm.clicked.connect(lambda: self.sig_jog.emit(0.0, 0.0, -self.jog_step.value()))
        return w

    def _on_speed_changed(self, val: int):
        scale = val / 100.0
        self.speed_label.setText(f"Speed: {scale:.2f}x")
        self.sig_set_speed.emit(scale)

    def _on_start_sim_clicked(self):
        text = self.seed_edit.text().strip()
        seed = None
        if text:
            try:
                seed = int(text)
            except ValueError:
                self._on_robot_log(
                    f"[gui] invalid seed '{text}' — using a random layout")
        self.sig_start_sim.emit(seed)

    def _on_robot_log(self, line: str):
        self.robot_log.appendPlainText(line)

    def _on_frame(self, bgr):
        if bgr is None or not isinstance(bgr, np.ndarray):
            return
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        self._last_rgb = rgb
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg.copy())
        pix = pix.scaled(self.vision_label.size(),
                          Qt.AspectRatioMode.KeepAspectRatio,
                          Qt.TransformationMode.SmoothTransformation)
        self.vision_label.setPixmap(pix)

    def _on_robot_state(self, connected, sim_running, task_busy):
        self._set_robot_buttons(connected, sim_running, task_busy)

    def _set_robot_buttons(self, connected, sim_running, task_busy):
        self.btn_connect.setEnabled(not connected and not task_busy)
        self.btn_disconnect.setEnabled(connected and not task_busy)
        self.btn_start_sim.setEnabled(connected and not sim_running and not task_busy)
        self.btn_stop_sim.setEnabled(connected and sim_running and not task_busy)
        can = connected and sim_running and not task_busy
        self.btn_pick.setEnabled(can)
        self.btn_dance.setEnabled(can)
        for b in self._jog_buttons:
            b.setEnabled(can)
        self.jog_step.setEnabled(connected and sim_running)
        self.btn_stop_task.setEnabled(task_busy)

    # =========================================================================
    # Tab 2 — TSP
    # =========================================================================

    def _build_tsp_tab(self) -> QWidget:
        w = QWidget()

        # ---- left panel ----
        left = QWidget()
        left.setMaximumWidth(295)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(4, 4, 4, 4)

        prob_box = QGroupBox("Problema TSP")
        pf = QFormLayout()
        self.tsp_n_spin    = QSpinBox(); self.tsp_n_spin.setRange(4, 100); self.tsp_n_spin.setValue(12)
        self.tsp_seed_spin = QSpinBox(); self.tsp_seed_spin.setRange(0, 9999); self.tsp_seed_spin.setValue(42)
        pf.addRow("Numar orase (N):", self.tsp_n_spin)
        pf.addRow("Seed:", self.tsp_seed_spin)
        btn_gen  = QPushButton("Genereaza matrice")
        btn_load = QPushButton("Incarca fisier (.txt)")
        btn_save_mat = QPushButton("Salveaza matrice")
        self.tsp_mat_lbl = QLabel("Nicio matrice generata")
        self.tsp_mat_lbl.setStyleSheet("color:#888;font-size:10px;")
        for b in (btn_gen, btn_load, btn_save_mat):
            pf.addRow(b)
        pf.addRow(self.tsp_mat_lbl)
        prob_box.setLayout(pf)
        ll.addWidget(prob_box)

        algo_box = QGroupBox("Algoritm + Parametri")
        af = QVBoxLayout()
        self.tsp_algo_combo = QComboBox()
        self.tsp_algo_combo.addItems([
            "Backtracking", "Nearest Neighbor",
            "Hill Climbing", "Simulated Annealing", "Genetic Algorithm",
        ])
        af.addWidget(self.tsp_algo_combo)
        self.tsp_param_stack = QStackedWidget()
        self.tsp_param_stack.addWidget(self._tsp_page_bt())
        self.tsp_param_stack.addWidget(self._tsp_page_nn())
        self.tsp_param_stack.addWidget(self._tsp_page_hc())
        self.tsp_param_stack.addWidget(self._tsp_page_sa())
        self.tsp_param_stack.addWidget(self._tsp_page_ga())
        self.tsp_algo_combo.currentIndexChanged.connect(
            self.tsp_param_stack.setCurrentIndex)
        af.addWidget(self.tsp_param_stack)
        algo_box.setLayout(af)
        ll.addWidget(algo_box)

        act_box = QGroupBox("Actiuni")
        abl = QVBoxLayout()
        self.btn_tsp_run   = QPushButton("Ruleaza algoritm")
        self.btn_tsp_bench = QPushButton("Ruleaza benchmark (toti)")
        self.btn_tsp_stop  = QPushButton("Stop")
        for b in (self.btn_tsp_run, self.btn_tsp_bench, self.btn_tsp_stop):
            b.setMinimumHeight(32)
        self.btn_tsp_run.setStyleSheet(
            "QPushButton{background:#1a5c1a;color:white;font-weight:bold;}"
            "QPushButton:disabled{background:#2a3a2a;color:#888;}")
        self.btn_tsp_bench.setStyleSheet(
            "QPushButton{background:#1a3a6a;color:white;font-weight:bold;}"
            "QPushButton:disabled{background:#1a2a3a;color:#888;}")
        self.btn_tsp_stop.setStyleSheet(
            "QPushButton{background:#6a1a1a;color:white;}"
            "QPushButton:disabled{background:#3a1a1a;color:#888;}")
        for b in (self.btn_tsp_run, self.btn_tsp_bench, self.btn_tsp_stop):
            abl.addWidget(b)
        act_box.setLayout(abl)
        ll.addWidget(act_box)

        bm_box = QGroupBox("Configurare benchmark")
        bmf = QFormLayout()
        self.tsp_bench_n    = QLineEdit("5,8,10,12,15,20,30,50")
        self.tsp_bench_seed = QSpinBox(); self.tsp_bench_seed.setRange(0,9999); self.tsp_bench_seed.setValue(42)
        self.tsp_bench_bt   = QSpinBox(); self.tsp_bench_bt.setRange(4,20); self.tsp_bench_bt.setValue(12)
        bmf.addRow("Valori N (virgula):", self.tsp_bench_n)
        bmf.addRow("Seed:", self.tsp_bench_seed)
        bmf.addRow("BT max N:", self.tsp_bench_bt)
        bm_box.setLayout(bmf)
        ll.addWidget(bm_box)
        ll.addStretch(1)

        # ---- right panel ----
        right = QWidget()
        rl = QVBoxLayout(right)

        self.tsp_canvas = _canvas_or_label(figsize=(9, 4))
        rl.addWidget(self.tsp_canvas, 3)

        btn_save_graph = QPushButton("Salveaza grafic (PNG/PDF)")
        btn_save_graph.setMaximumWidth(200)
        btn_save_graph.clicked.connect(self._on_tsp_save_graph)
        rl.addWidget(btn_save_graph, 0, Qt.AlignmentFlag.AlignRight)

        self.tsp_result_text = QPlainTextEdit()
        self.tsp_result_text.setReadOnly(True)
        self.tsp_result_text.setMaximumBlockCount(2000)
        self.tsp_result_text.setStyleSheet(
            "background:#1b1b1b;color:#d8d8d8;"
            "font-family:Consolas,monospace;font-size:11px;")
        rl.addWidget(self.tsp_result_text, 2)

        self.tsp_log = QPlainTextEdit()
        self.tsp_log.setReadOnly(True)
        self.tsp_log.setMaximumBlockCount(2000)
        self.tsp_log.setMaximumHeight(110)
        self.tsp_log.setStyleSheet(
            "background:#111;color:#9a9;font-family:Consolas,monospace;font-size:10px;")
        rl.addWidget(self.tsp_log)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        root = QVBoxLayout(w)
        root.addWidget(splitter)

        # wire
        Q = Qt.ConnectionType.QueuedConnection
        D = Qt.ConnectionType.DirectConnection
        self.sig_tsp_run.connect(self._tsp_worker.run_algo, Q)
        self.sig_tsp_benchmark.connect(self._tsp_worker.run_benchmark, Q)
        self.sig_tsp_stop.connect(self._tsp_worker.request_stop, D)
        self._tsp_worker.log_line.connect(lambda l: self.tsp_log.appendPlainText(l))
        self._tsp_worker.result_ready.connect(self._on_tsp_result)
        self._tsp_worker.benchmark_ready.connect(self._on_tsp_benchmark)
        self._tsp_worker.finished.connect(lambda: self._set_tsp_busy(False))

        btn_gen.clicked.connect(self._on_tsp_generate)
        btn_load.clicked.connect(self._on_tsp_load)
        btn_save_mat.clicked.connect(self._on_tsp_save_matrix)
        self.btn_tsp_run.clicked.connect(self._on_tsp_run)
        self.btn_tsp_bench.clicked.connect(self._on_tsp_benchmark_click)
        self.btn_tsp_stop.clicked.connect(lambda: self.sig_tsp_stop.emit())
        return w

    # ---- TSP parameter pages ------------------------------------------------

    def _tsp_page_bt(self) -> QWidget:
        w = QWidget(); f = QFormLayout(w)
        self.bt_mode = QComboBox(); self.bt_mode.addItems(["all","first","time","y"])
        self.bt_tlim = QDoubleSpinBox(); self.bt_tlim.setRange(1,300); self.bt_tlim.setValue(30)
        self.bt_ylim = QSpinBox();       self.bt_ylim.setRange(1,100000); self.bt_ylim.setValue(100)
        f.addRow("Mod:", self.bt_mode)
        f.addRow("Timp maxim (s):", self.bt_tlim)
        f.addRow("Nr. solutii (y):", self.bt_ylim)
        return w

    def _tsp_page_nn(self) -> QWidget:
        w = QWidget(); f = QFormLayout(w)
        self.nn_multi = QCheckBox("Multistart (toate orasele)"); self.nn_multi.setChecked(True)
        f.addRow(self.nn_multi); return w

    def _tsp_page_hc(self) -> QWidget:
        w = QWidget(); f = QFormLayout(w)
        self.hc_rest = QSpinBox(); self.hc_rest.setRange(1,200); self.hc_rest.setValue(20)
        f.addRow("Reporniri:", self.hc_rest); return w

    def _tsp_page_sa(self) -> QWidget:
        w = QWidget(); f = QFormLayout(w)
        self.sa_T    = QDoubleSpinBox(); self.sa_T.setRange(10,100000); self.sa_T.setValue(1000)
        self.sa_cool = QDoubleSpinBox(); self.sa_cool.setRange(0.800,0.9999); self.sa_cool.setSingleStep(0.001); self.sa_cool.setDecimals(4); self.sa_cool.setValue(0.995)
        self.sa_iter = QSpinBox();       self.sa_iter.setRange(1000,500000); self.sa_iter.setSingleStep(5000); self.sa_iter.setValue(50000)
        f.addRow("T initial:", self.sa_T)
        f.addRow("Rata racire:", self.sa_cool)
        f.addRow("Iteratii max:", self.sa_iter)
        return w

    def _tsp_page_ga(self) -> QWidget:
        w = QWidget(); f = QFormLayout(w)
        self.ga_pop  = QSpinBox(); self.ga_pop.setRange(10,1000); self.ga_pop.setValue(80)
        self.ga_gen  = QSpinBox(); self.ga_gen.setRange(10,2000); self.ga_gen.setValue(150)
        self.ga_mut  = QDoubleSpinBox(); self.ga_mut.setRange(0.001,0.5); self.ga_mut.setSingleStep(0.005); self.ga_mut.setDecimals(3); self.ga_mut.setValue(0.02)
        self.ga_elit = QSpinBox(); self.ga_elit.setRange(1,20); self.ga_elit.setValue(2)
        f.addRow("Populatie:", self.ga_pop)
        f.addRow("Generatii:", self.ga_gen)
        f.addRow("Rata mutatie:", self.ga_mut)
        f.addRow("Elitism (top k):", self.ga_elit)
        return w

    # ---- TSP actions --------------------------------------------------------

    def _on_tsp_generate(self):
        n = self.tsp_n_spin.value(); s = self.tsp_seed_spin.value()
        self._current_tsp_n = n
        self._current_tsp_matrix = tsp.random_matrix(n, seed=s)
        self.tsp_mat_lbl.setText(f"Matrice {n}x{n}  seed={s}  OK")
        self.tsp_log.appendPlainText(f"[TSP] Matrice {n}x{n} generata (seed={s})")

    def _on_tsp_load(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Incarca matrice TSP", "", "Text (*.txt);;All (*)")
        if not path: return
        try:
            n, m = tsp.load_matrix(path)
            self._current_tsp_n = n; self._current_tsp_matrix = m
            self.tsp_n_spin.setValue(n)
            self.tsp_mat_lbl.setText(f"Matrice {n}x{n} din fisier OK")
            self.tsp_log.appendPlainText(f"[TSP] Incarcat: {path} (N={n})")
        except Exception as e:
            self.tsp_log.appendPlainText(f"[TSP] Eroare: {e}")

    def _on_tsp_save_matrix(self):
        if self._current_tsp_matrix is None:
            self.tsp_log.appendPlainText("[TSP] Nicio matrice de salvat."); return
        path, _ = QFileDialog.getSaveFileName(
            self, "Salveaza matrice", "matrice.txt", "Text (*.txt)")
        if path:
            tsp.save_matrix(path, self._current_tsp_n, self._current_tsp_matrix)
            self.tsp_log.appendPlainText(f"[TSP] Salvata: {path}")

    def _on_tsp_run(self):
        if self._current_tsp_matrix is None:
            self._on_tsp_generate()
        self._set_tsp_busy(True)
        algo   = self.tsp_algo_combo.currentText()
        params = self._tsp_params(algo)
        self.sig_tsp_run.emit(algo, self._current_tsp_n,
                               self._current_tsp_matrix, params)

    def _on_tsp_benchmark_click(self):
        try:
            ns = [int(x.strip()) for x in self.tsp_bench_n.text().split(",")]
        except ValueError:
            self.tsp_log.appendPlainText("[TSP] Valori N invalide (ex: 5,10,20)."); return
        self._set_tsp_busy(True)
        self.sig_tsp_benchmark.emit(ns, self.tsp_bench_seed.value(),
                                     self.tsp_bench_bt.value())

    def _tsp_params(self, algo: str) -> dict:
        if algo == "Backtracking":
            return {"mode": self.bt_mode.currentText(),
                    "time_limit": self.bt_tlim.value(),
                    "y_limit": self.bt_ylim.value()}
        if algo == "Nearest Neighbor":
            return {"multistart": self.nn_multi.isChecked()}
        if algo == "Hill Climbing":
            return {"restarts": self.hc_rest.value()}
        if algo == "Simulated Annealing":
            return {"T_start": self.sa_T.value(), "cooling": self.sa_cool.value(),
                    "max_iter": self.sa_iter.value()}
        if algo == "Genetic Algorithm":
            return {"pop_size": self.ga_pop.value(), "generations": self.ga_gen.value(),
                    "mutation_rate": self.ga_mut.value(), "elite": self.ga_elit.value()}
        return {}

    def _set_tsp_busy(self, busy: bool):
        self.btn_tsp_run.setEnabled(not busy)
        self.btn_tsp_bench.setEnabled(not busy)
        self.btn_tsp_stop.setEnabled(busy)

    def _on_tsp_save_graph(self):
        if not MPL_AVAILABLE or not isinstance(self.tsp_canvas, _MplCanvas): return
        path, _ = QFileDialog.getSaveFileName(
            self, "Salveaza grafic", "tsp_grafic.png", "PNG (*.png);;PDF (*.pdf)")
        if path:
            self.tsp_canvas.fig.savefig(path, dpi=150, bbox_inches="tight")
            self.tsp_log.appendPlainText(f"[TSP] Grafic salvat: {path}")

    # ---- TSP result handlers ------------------------------------------------

    def _on_tsp_result(self, r: dict):
        lines = [
            f"=== {r['algo']} ===",
            f"N = {r['n']}   Cost optim: {r['cost']:.0f}   Timp: {r['elapsed']:.3f}s",
            f"Traseu: {tsp.tour_to_str(r['tour'])}",
        ]
        if r.get("extra") is not None:
            lines.append(f"Solutii gasite: {r['extra']}")
        self.tsp_result_text.setPlainText("\n".join(lines))

        if not MPL_AVAILABLE or not isinstance(self.tsp_canvas, _MplCanvas): return
        fig = self.tsp_canvas.fig; fig.clear()
        algo = r["algo"]; history = r.get("history")

        if history and algo in ("Simulated Annealing", "Genetic Algorithm"):
            ax = fig.add_subplot(111)
            xs = [h[0] for h in history]; ys = [h[1] for h in history]
            ax.plot(xs, ys, color="#2196F3", linewidth=1.6)
            ax.fill_between(xs, ys, min(ys)*0.98, alpha=0.12, color="#2196F3")
            ax.set_xlabel("Iteratie" if algo == "Simulated Annealing" else "Generatie")
            ax.set_ylabel("Cost cel mai bun")
            ax.set_title(f"Convergenta — {algo}  (N={r['n']})")
            ax.grid(True, alpha=0.3)
            ax.annotate(f"Final: {ys[-1]:.0f}", xy=(xs[-1], ys[-1]),
                        xytext=(-60, 10), textcoords="offset points",
                        fontsize=8, color="#e74c3c",
                        arrowprops=dict(arrowstyle="->", color="#e74c3c"))
        elif history:
            ax = fig.add_subplot(111)
            mn = min(history)
            colors = ["#e74c3c" if c == mn else "#3498db" for c in history]
            ax.bar(range(len(history)), history, color=colors, width=0.7)
            lbl = "start" if algo == "Nearest Neighbor" else "repornire"
            ax.set_xlabel(f"Nr. {lbl}")
            ax.set_ylabel("Cost tur")
            ax.set_title(f"Cost per {lbl} — {algo}  (N={r['n']})")
            ax.axhline(mn, color="#2ecc71", linestyle="--", linewidth=1,
                       label=f"minim={mn:.0f}")
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis="y")
        else:
            ax = fig.add_subplot(111)
            ax.bar([algo], [r["cost"]], color="#3498db")
            ax.set_ylabel("Cost tur")
            ax.set_title(f"{algo}  N={r['n']}  cost={r['cost']:.0f}")
            ax.grid(True, alpha=0.3, axis="y")

        self.tsp_canvas.draw()

    def _on_tsp_benchmark(self, results: dict):
        ns = sorted(results.keys())
        algo_map = {"nn": "NN", "hc": "HC", "sa": "SA", "ga": "GA", "bt": "BT"}
        colors   = {"nn": "#e74c3c", "hc": "#f39c12", "sa": "#2ecc71",
                    "ga": "#3498db", "bt": "#9b59b6"}
        lines = ["=== BENCHMARK ===", f"N = {ns}", ""]
        for n in ns:
            row = results[n]
            parts = "  ".join(
                f"{k.upper()}={v[0]:.0f}({v[1]:.2f}s)" for k, v in row.items())
            lines.append(f"N={n:3d}: {parts}")
        self.tsp_result_text.setPlainText("\n".join(lines))

        if not MPL_AVAILABLE or not isinstance(self.tsp_canvas, _MplCanvas): return
        fig = self.tsp_canvas.fig; fig.clear()
        ax1 = fig.add_subplot(121); ax2 = fig.add_subplot(122)

        for key, label in algo_map.items():
            xs, cs, ts = [], [], []
            for n in ns:
                if key in results[n]:
                    xs.append(n); cs.append(results[n][key][0]); ts.append(results[n][key][1])
            if xs:
                ax1.plot(xs, cs, marker="o", label=label, color=colors[key], linewidth=1.5)
                ax2.semilogy(xs, ts, marker="s", label=label, color=colors[key], linewidth=1.5)

        ax1.set_xlabel("N (orase)"); ax1.set_ylabel("Cost tur")
        ax1.set_title("Calitate solutie vs N"); ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)
        ax2.set_xlabel("N (orase)"); ax2.set_ylabel("Timp (s) — scala log")
        ax2.set_title("Timp executie vs N"); ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)
        self.tsp_canvas.draw()

    # =========================================================================
    # Tab 3 — NLP
    # =========================================================================

    def _build_nlp_tab(self) -> QWidget:
        w = QWidget()

        left = QWidget(); left.setMaximumWidth(295)
        ll = QVBoxLayout(left); ll.setContentsMargins(4, 4, 4, 4)

        cfg_box = QGroupBox("Configurare")
        cf = QFormLayout()
        self.nlp_cat = QComboBox(); self.nlp_cat.addItems(list(nlp.CATEGORY_GROUPS.keys()))
        self.nlp_vec = QComboBox(); self.nlp_vec.addItems(list(nlp.VECTORIZER_CONFIGS.keys()))
        self.nlp_clf = QComboBox(); self.nlp_clf.addItems(nlp.CLASSIFIER_NAMES)
        cf.addRow("Categorii:", self.nlp_cat)
        cf.addRow("Dictionar (vectorizare):", self.nlp_vec)
        cf.addRow("Clasificator:", self.nlp_clf)
        cfg_box.setLayout(cf); ll.addWidget(cfg_box)

        act_box = QGroupBox("Actiuni")
        abl = QVBoxLayout()
        self.btn_nlp_one  = QPushButton("Ruleaza clasificatorul selectat")
        self.btn_nlp_all  = QPushButton("Ruleaza toti clasificatorii")
        self.btn_nlp_stop = QPushButton("Stop")
        for b in (self.btn_nlp_one, self.btn_nlp_all, self.btn_nlp_stop):
            b.setMinimumHeight(32); abl.addWidget(b)
        self.btn_nlp_one.setStyleSheet(
            "QPushButton{background:#1a5c1a;color:white;font-weight:bold;}"
            "QPushButton:disabled{background:#2a3a2a;color:#888;}")
        self.btn_nlp_all.setStyleSheet(
            "QPushButton{background:#1a3a6a;color:white;font-weight:bold;}"
            "QPushButton:disabled{background:#1a2a3a;color:#888;}")
        self.btn_nlp_stop.setStyleSheet(
            "QPushButton{background:#6a1a1a;color:white;}"
            "QPushButton:disabled{background:#3a1a1a;color:#888;}")
        act_box.setLayout(abl); ll.addWidget(act_box)

        info_box = QGroupBox("Info")
        inf = QVBoxLayout()
        info = QLabel(
            "Prima rulare descarca setul 20 Newsgroups\n(~14 MB, o singura data).\n\n"
            "Necesita: pip install scikit-learn\n\n"
            "\"Dictionar\" = vocabular TF-IDF cu\nn-gram range si dimensiune diferite.\n"
            "5 dictionare x 5 clasificatori = 25 combinatii."
        )
        info.setWordWrap(True); info.setStyleSheet("color:#999;font-size:10px;")
        inf.addWidget(info); info_box.setLayout(inf); ll.addWidget(info_box)
        ll.addStretch(1)

        # right
        right = QWidget(); rl = QVBoxLayout(right)
        self.nlp_canvas = _canvas_or_label(figsize=(9, 4))
        rl.addWidget(self.nlp_canvas, 3)

        btn_save_nlp = QPushButton("Salveaza grafic (PNG/PDF)")
        btn_save_nlp.setMaximumWidth(210)
        btn_save_nlp.clicked.connect(self._on_nlp_save_graph)
        rl.addWidget(btn_save_nlp, 0, Qt.AlignmentFlag.AlignRight)

        self.nlp_result_text = QPlainTextEdit()
        self.nlp_result_text.setReadOnly(True)
        self.nlp_result_text.setMaximumBlockCount(3000)
        self.nlp_result_text.setStyleSheet(
            "background:#1b1b1b;color:#d8d8d8;"
            "font-family:Consolas,monospace;font-size:11px;")
        rl.addWidget(self.nlp_result_text, 2)

        self.nlp_log = QPlainTextEdit()
        self.nlp_log.setReadOnly(True)
        self.nlp_log.setMaximumBlockCount(2000)
        self.nlp_log.setMaximumHeight(100)
        self.nlp_log.setStyleSheet(
            "background:#111;color:#9a9;font-family:Consolas,monospace;font-size:10px;")
        rl.addWidget(self.nlp_log)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left); splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        root = QVBoxLayout(w); root.addWidget(splitter)

        Q = Qt.ConnectionType.QueuedConnection
        D = Qt.ConnectionType.DirectConnection
        self.sig_nlp_single.connect(self._nlp_worker.run_single, Q)
        self.sig_nlp_all.connect(self._nlp_worker.run_all, Q)
        self.sig_nlp_stop.connect(self._nlp_worker.request_stop, D)
        self._nlp_worker.log_line.connect(lambda l: self.nlp_log.appendPlainText(l))
        self._nlp_worker.result_ready.connect(self._on_nlp_result)
        self._nlp_worker.all_ready.connect(self._on_nlp_all)
        self._nlp_worker.finished.connect(lambda: self._set_nlp_busy(False))

        self.btn_nlp_one.clicked.connect(self._on_nlp_run_single)
        self.btn_nlp_all.clicked.connect(self._on_nlp_run_all)
        self.btn_nlp_stop.clicked.connect(lambda: self.sig_nlp_stop.emit())
        return w

    def _nlp_cats(self):
        return nlp.CATEGORY_GROUPS.get(self.nlp_cat.currentText())

    def _on_nlp_run_single(self):
        self._set_nlp_busy(True)
        self.sig_nlp_single.emit(self.nlp_clf.currentText(),
                                  self.nlp_vec.currentText(),
                                  self._nlp_cats())

    def _on_nlp_run_all(self):
        self._set_nlp_busy(True)
        self.sig_nlp_all.emit(self.nlp_vec.currentText(), self._nlp_cats())

    def _set_nlp_busy(self, busy: bool):
        self.btn_nlp_one.setEnabled(not busy)
        self.btn_nlp_all.setEnabled(not busy)
        self.btn_nlp_stop.setEnabled(busy)

    def _on_nlp_save_graph(self):
        if not MPL_AVAILABLE or not isinstance(self.nlp_canvas, _MplCanvas): return
        path, _ = QFileDialog.getSaveFileName(
            self, "Salveaza grafic", "nlp_grafic.png", "PNG (*.png);;PDF (*.pdf)")
        if path:
            self.nlp_canvas.fig.savefig(path, dpi=150, bbox_inches="tight")
            self.nlp_log.appendPlainText(f"[NLP] Grafic salvat: {path}")

    def _on_nlp_result(self, r: dict):
        lines = [
            f"=== {r['clf_name']} ===",
            f"Vectorizare: {r['vec_name']}",
            f"Acuratete: {r['accuracy']*100:.2f}%   Timp: {r['elapsed']:.1f}s",
            "",
            r["report"],
        ]
        self.nlp_result_text.setPlainText("\n".join(lines))
        if not MPL_AVAILABLE or not isinstance(self.nlp_canvas, _MplCanvas): return
        fig = self.nlp_canvas.fig; fig.clear()
        ax = fig.add_subplot(111)
        cm = r["confusion_matrix"]
        names = [n.split(".")[-1] for n in r["target_names"]]
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set_xticks(list(range(len(names)))); ax.set_yticks(list(range(len(names))))
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
        ax.set_yticklabels(names, fontsize=8)
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > thresh else "black")
        ax.set_ylabel("Eticheta reala"); ax.set_xlabel("Eticheta prezisa")
        ax.set_title(f"Matrice de confuzie — {r['clf_name']}\n"
                     f"Acuratete: {r['accuracy']*100:.1f}%")
        self.nlp_canvas.draw()

    def _on_nlp_all(self, results: list):
        if not results: return
        lines = [f"=== Comparatie clasificatori ===",
                 f"Vectorizare: {results[0]['vec_name']}", ""]
        for r in sorted(results, key=lambda x: -x["accuracy"]):
            lines.append(f"  {r['clf_name']:30s}  {r['accuracy']*100:.1f}%   {r['elapsed']:.1f}s")
        self.nlp_result_text.setPlainText("\n".join(lines))

        if not MPL_AVAILABLE or not isinstance(self.nlp_canvas, _MplCanvas): return
        fig = self.nlp_canvas.fig; fig.clear()
        ax1 = fig.add_subplot(121); ax2 = fig.add_subplot(122)
        names  = [r["clf_name"].replace(" (", "\n(") for r in results]
        accs   = [r["accuracy"] * 100 for r in results]
        times  = [r["elapsed"] for r in results]
        pal    = ["#3498db","#2ecc71","#e74c3c","#f39c12","#9b59b6"][:len(results)]

        bars = ax1.barh(range(len(names)), accs, color=pal)
        ax1.set_yticks(range(len(names))); ax1.set_yticklabels(names, fontsize=8)
        ax1.set_xlabel("Acuratete (%)"); ax1.set_title("Comparatie acuratete")
        ax1.set_xlim(0, 108); ax1.grid(True, alpha=0.3, axis="x")
        for bar, val in zip(bars, accs):
            ax1.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                     f"{val:.1f}%", va="center", fontsize=8)

        ax2.bar(range(len(names)), times, color=pal)
        ax2.set_xticks(range(len(names)))
        ax2.set_xticklabels(names, rotation=25, ha="right", fontsize=7)
        ax2.set_ylabel("Timp antrenare (s)"); ax2.set_title("Timp executie")
        ax2.grid(True, alpha=0.3, axis="y")
        self.nlp_canvas.draw()

    # =========================================================================
    # Tab 4 — Team
    # =========================================================================

    def _build_team_tab(self) -> QWidget:
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        c = QWidget()
        lay = QVBoxLayout(c)
        lay.setAlignment(Qt.AlignmentFlag.AlignTop)
        lay.setSpacing(18); lay.setContentsMargins(50, 30, 50, 30)

        title = QLabel(TEAM_INFO["team_name"])
        title.setFont(QFont("Arial", 22, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("color:#4a90d9;")
        lay.addWidget(title)

        sub = QLabel(
            f"{TEAM_INFO['discipline']}  ·  {TEAM_INFO['year']}\n"
            f"{TEAM_INFO['university']}"
        )
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet("color:#aaa;font-size:13px;")
        lay.addWidget(sub)

        sep = QLabel("─" * 80)
        sep.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sep.setStyleSheet("color:#444;margin:4px 0;")
        lay.addWidget(sep)

        mem_lbl = QLabel("Membri echipa")
        mem_lbl.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        mem_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mem_lbl.setStyleSheet("color:#ddd;")
        lay.addWidget(mem_lbl)

        row = QHBoxLayout(); row.setSpacing(30); row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for m in TEAM_INFO["members"]:
            card = QWidget(); card.setFixedSize(160, 200)
            card.setStyleSheet("background:#1e1e1e;border-radius:10px;border:1px solid #333;")
            cl = QVBoxLayout(card); cl.setAlignment(Qt.AlignmentFlag.AlignCenter); cl.setSpacing(10)
            av = QLabel(m["initials"]); av.setFixedSize(80, 80)
            av.setAlignment(Qt.AlignmentFlag.AlignCenter)
            av.setFont(QFont("Arial", 22, QFont.Weight.Bold))
            av.setStyleSheet(f"background:{m.get('color','#4a90d9')};border-radius:40px;color:white;border:none;")
            cl.addWidget(av, 0, Qt.AlignmentFlag.AlignCenter)
            nm = QLabel(m["name"]); nm.setAlignment(Qt.AlignmentFlag.AlignCenter); nm.setWordWrap(True)
            nm.setStyleSheet("color:#eee;font-size:12px;font-weight:bold;border:none;background:transparent;")
            cl.addWidget(nm); row.addWidget(card)
        lay.addLayout(row)

        sep2 = QLabel("─" * 80)
        sep2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sep2.setStyleSheet("color:#444;margin:4px 0;")
        lay.addWidget(sep2)

        alg_lbl = QLabel("Algoritmi implementati")
        alg_lbl.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        alg_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        alg_lbl.setStyleSheet("color:#ddd;")
        lay.addWidget(alg_lbl)

        for name, desc in [
            ("Robot (CoppeliaSim)", "Control robot IRB 140, suction pad, camera vizuala, pick & place"),
            ("Backtracking + B&B",  "Solutie exacta TSP (4 moduri: all/first/time/y solutii)"),
            ("Hill Climbing (2-opt)","Cautare locala cu reporniri aleatorii, vecinatate 2-opt"),
            ("Nearest Neighbor",    "Euristica greedy constructiva, varianta monostart si multistart"),
            ("Simulated Annealing", "Metaeuristica SA, criteriu Metropolis, racire configurabila"),
            ("Genetic Algorithm",   "AG cu crossover OX, selectie proportionala, elitism"),
            ("NLP — Clasificare",   "TF-IDF (5 dictionare) + 5 clasificatori scikit-learn (20 Newsgroups)"),
        ]:
            hr = QHBoxLayout()
            nl = QLabel(name); nl.setFixedWidth(240)
            nl.setStyleSheet("color:#4a90d9;font-size:12px;font-weight:bold;")
            dl = QLabel(desc); dl.setStyleSheet("color:#bbb;font-size:11px;")
            hr.addWidget(nl); hr.addWidget(dl); hr.addStretch(1)
            lay.addLayout(hr)

        lay.addStretch(1)
        scroll.setWidget(c)
        return scroll

    # =========================================================================
    # Close
    # =========================================================================

    def closeEvent(self, event):
        self.sig_tsp_stop.emit()
        self.sig_nlp_stop.emit()
        try:
            self.sig_stop_task.emit()
            if self._sim_worker._connected:
                self.sig_disconnect.emit()
                self._sim_thread.quit(); self._sim_thread.wait(3000)
            else:
                self._sim_thread.quit(); self._sim_thread.wait(1000)
        finally:
            self._tsp_thread.quit(); self._tsp_thread.wait(2000)
            self._nlp_thread.quit(); self._nlp_thread.wait(2000)
            super().closeEvent(event)


# -- Entry point ---------------------------------------------------------------

def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
