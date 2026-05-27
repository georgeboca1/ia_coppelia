"""PyQt6 control panel for the CoppeliaSim IRB 140 pick-and-place.

Layout:
  - Top: Connect / Start Sim / Stop Sim / Disconnect buttons + status.
  - Middle left: live wrist-camera view (auto-refreshes ~10 Hz when idle,
    streams overview frames during pick & place).
  - Middle right: task buttons (Pick & Place, Dance, Home, Stop Task) +
    seed entry.
  - Bottom: scrolling log panel (captures stdout from the worker).

Threading model:
  - A single SimWorker QObject owns the ZMQ client + sim handles, lives
    on its own QThread. The UI thread never touches the sim API; it
    sends queued signals to the worker and receives log lines / vision
    frames back the same way.
  - Long-running tasks (pick&place, dance) check `_stop_requested`
    between steps so the Stop Task button cuts the loop cleanly.
"""

from __future__ import annotations

import sys
import traceback

import numpy as np
from PyQt6.QtCore import (
    Qt, QObject, QThread, QTimer, pyqtSignal, pyqtSlot,
)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QPlainTextEdit,
    QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QLineEdit, QStatusBar,
    QSizePolicy,
)

from sim_connect import connect, patch_suction_script, restore_suction_script
from robot import Robot, HOVER_Z
from vision import Vision
from main import spawn_cubes_randomly
from main_vision import run_pick_place_loop


# -------------------- stdout redirection --------------------

class _StreamToSignal:
    """File-like object: each newline-terminated chunk written becomes
    one `emit(line)` call. Used to capture print() output from the
    worker thread and pipe it to the GUI log panel."""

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


# -------------------- worker --------------------

class SimWorker(QObject):
    """Runs all sim interactions on its own thread."""

    log_line = pyqtSignal(str)
    frame_ready = pyqtSignal(object)            # np.ndarray BGR
    status_changed = pyqtSignal(str)            # human-readable status
    state_changed = pyqtSignal(bool, bool, bool)  # connected, sim_running, task_busy
    task_finished = pyqtSignal(str)             # name of finished task

    def __init__(self):
        super().__init__()
        self.client = None
        self.sim = None
        self.robot = None
        self.vision = None
        self.original_script = None
        self.spawned: list = []
        self._connected = False
        self._sim_running = False
        self._task_busy = False
        self._stop_requested = False

    # ---- internal helpers ----

    def _emit_state(self):
        self.state_changed.emit(self._connected, self._sim_running, self._task_busy)

    def _log(self, msg: str):
        # mirror into stdout so anyone running with a terminal still sees it
        print(msg)

    def _run_with_stdout(self, name: str, fn):
        """Run `fn()` with print() redirected to log_line. If the call
        raises, log the traceback and — if it looks like the ZMQ link
        died — reset to a disconnected state so the UI can recover
        instead of getting stuck with all buttons disabled."""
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
        """If a sim call failed in a way that suggests the ZMQ link is
        gone, drop our cached handles so the UI flips back to
        'disconnected' and the user can re-Connect."""
        msg = str(e).lower()
        looks_dead = any(s in msg for s in (
            "zmq", "timeout", "timed out", "connection", "abort",
            "remote", "no reply", "broken pipe",
        ))
        if not looks_dead:
            return
        self.log_line.emit("[gui] sim connection looks broken; resetting state")
        self.client = None
        self.sim = None
        self.robot = None
        self.vision = None
        self.original_script = None
        self._sim_running = False
        self._connected = False
        self.status_changed.emit("disconnected (connection lost)")

    def _stop_flag(self) -> bool:
        return self._stop_requested

    # ---- slots invoked from the UI thread ----

    @pyqtSlot()
    def connect_sim(self):
        if self._connected:
            self.log_line.emit("[gui] already connected")
            return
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

    @pyqtSlot(int)
    def start_sim(self, seed: int):
        """seed < 0 means random."""
        if not self._connected:
            self.log_line.emit("[gui] not connected")
            return
        if self._sim_running:
            self.log_line.emit("[gui] sim already running")
            return

        def go():
            seed_arg = None if seed < 0 else seed
            self.spawned = spawn_cubes_randomly(self.sim, seed=seed_arg)
            print(f"[gui] spawned {len(self.spawned)} cubes (seed={seed_arg})")
            for h, alias, color, pos in self.spawned:
                print(f"  {alias:20s} ({color:5s}) at ({pos[0]:+.3f}, {pos[1]:+.3f})")
            self.client.setStepping(True)
            self.robot = Robot(self.client, self.sim)
            self.vision = Vision(self.sim)
            self.sim.startSimulation()
            self.client.step()
            self._sim_running = True
            self.status_changed.emit("simulation running")

        self._run_with_stdout("start_sim", go)

    @pyqtSlot()
    def stop_sim(self):
        if not self._connected or not self._sim_running:
            self.log_line.emit("[gui] sim is not running")
            return

        def go():
            print("[gui] stopping simulation ...")
            self.sim.stopSimulation()
            while self.sim.getSimulationState() != self.sim.simulation_stopped:
                pass
            self._sim_running = False
            self.robot = None
            self.vision = None
            self.status_changed.emit("simulation stopped")
            print("[gui] simulation stopped")

        self._run_with_stdout("stop_sim", go)

    @pyqtSlot()
    def disconnect_sim(self):
        if not self._connected:
            return

        def go():
            try:
                if self._sim_running:
                    self.sim.stopSimulation()
                    while self.sim.getSimulationState() != self.sim.simulation_stopped:
                        pass
                    self._sim_running = False
                restore_suction_script(self.sim, self.original_script)
            finally:
                self.client = None
                self.sim = None
                self.robot = None
                self.vision = None
                self._connected = False
                self.status_changed.emit("disconnected")
                print("[gui] disconnected")

        self._run_with_stdout("disconnect", go)

    @pyqtSlot()
    def run_pick_place(self):
        if not (self._sim_running and self.robot and self.vision):
            self.log_line.emit("[gui] start the simulation first")
            return

        def go():
            print("[gui] starting pick & place ...")
            stats = run_pick_place_loop(
                self.robot, self.vision, self.sim, self.spawned,
                stop_flag=self._stop_flag,
                on_frame=self.frame_ready.emit,
            )
            print(f"[gui] pick & place done: {stats}")

        self._run_with_stdout("pick_place", go)

    @pyqtSlot()
    def dance(self):
        if not (self._sim_running and self.robot):
            self.log_line.emit("[gui] start the simulation first")
            return

        def go():
            print("[gui] dance mode! shaking the IRB 140 ...")
            self.robot.dance(stop_flag=self._stop_flag)
            print("[gui] dance complete")

        self._run_with_stdout("dance", go)

    @pyqtSlot()
    def home(self):
        if not (self._sim_running and self.robot):
            self.log_line.emit("[gui] start the simulation first")
            return

        def go():
            print("[gui] homing to park pose")
            self.robot.hover_over(-0.45, 0.05, HOVER_Z)

        self._run_with_stdout("home", go)

    @pyqtSlot()
    def request_stop(self):
        """Called from UI thread. Just flips the flag; the running task
        picks it up between steps."""
        self._stop_requested = True
        self.log_line.emit("[gui] stop requested")

    @pyqtSlot()
    def tick_idle_frame(self):
        """Step the sim once and capture a vision frame so the live feed
        updates between tasks. Stepping here is REQUIRED: start_sim
        enables stepping mode, and if nothing steps the sim between
        tasks the ZMQ link goes idle and CoppeliaSim aborts the
        connection. No-op if busy or not connected."""
        if self._task_busy:
            return
        if not (self._sim_running and self.vision and self.client):
            return
        try:
            self.client.step()
            bgr = self.vision.capture_bgr()
            self.frame_ready.emit(bgr)
        except Exception as e:
            self.log_line.emit(f"[gui] idle frame failed: {e}")
            self._handle_sim_exception(e)


# -------------------- main window --------------------

class MainWindow(QMainWindow):
    # signals (queued) to the worker. Defined here so the queued connection
    # crosses the thread boundary cleanly.
    sig_connect = pyqtSignal()
    sig_disconnect = pyqtSignal()
    sig_start_sim = pyqtSignal(int)
    sig_stop_sim = pyqtSignal()
    sig_run_pp = pyqtSignal()
    sig_dance = pyqtSignal()
    sig_home = pyqtSignal()
    sig_stop_task = pyqtSignal()
    sig_idle_tick = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("IRB 140 Pick & Place — Control Panel")
        self.resize(1080, 720)

        # ---- worker on its own thread ----
        self.worker_thread = QThread(self)
        self.worker = SimWorker()
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.start()

        # ---- widgets ----
        # connection bar
        self.btn_connect = QPushButton("Connect")
        self.btn_disconnect = QPushButton("Disconnect")
        self.btn_start_sim = QPushButton("Start Sim")
        self.btn_stop_sim = QPushButton("Stop Sim")
        self.seed_edit = QLineEdit()
        self.seed_edit.setPlaceholderText("seed (blank = random)")
        self.seed_edit.setMaximumWidth(160)

        top_bar = QHBoxLayout()
        top_bar.addWidget(self.btn_connect)
        top_bar.addWidget(self.btn_disconnect)
        top_bar.addSpacing(20)
        top_bar.addWidget(QLabel("Seed:"))
        top_bar.addWidget(self.seed_edit)
        top_bar.addWidget(self.btn_start_sim)
        top_bar.addWidget(self.btn_stop_sim)
        top_bar.addStretch(1)

        # vision view
        self.vision_label = QLabel("vision sensor — sim not running")
        self.vision_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.vision_label.setMinimumSize(384, 384)
        self.vision_label.setStyleSheet(
            "background:#101010;color:#777;border:1px solid #333;")
        self.vision_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        vision_box = QGroupBox("Wrist camera (live)")
        vbl = QVBoxLayout()
        vbl.addWidget(self.vision_label)
        vision_box.setLayout(vbl)

        # task buttons
        self.btn_pick = QPushButton("Pick && Place")
        self.btn_dance = QPushButton("Dance")
        self.btn_home = QPushButton("Home")
        self.btn_stop_task = QPushButton("Stop Task")
        for b in (self.btn_pick, self.btn_dance, self.btn_home, self.btn_stop_task):
            b.setMinimumHeight(40)
        self.btn_dance.setStyleSheet(
            "QPushButton{background:#5b2a86;color:white;font-weight:bold;}"
            "QPushButton:disabled{background:#3a2056;color:#999;}")
        self.btn_stop_task.setStyleSheet(
            "QPushButton{background:#8b1a1a;color:white;}"
            "QPushButton:disabled{background:#4a1212;color:#888;}")

        task_box = QGroupBox("Tasks")
        tbl = QVBoxLayout()
        tbl.addWidget(self.btn_pick)
        tbl.addWidget(self.btn_dance)
        tbl.addWidget(self.btn_home)
        tbl.addWidget(self.btn_stop_task)
        tbl.addStretch(1)
        task_box.setLayout(tbl)
        task_box.setMaximumWidth(220)

        # log panel
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setStyleSheet(
            "QPlainTextEdit{background:#1b1b1b;color:#d8d8d8;"
            "font-family:Consolas,monospace;font-size:11px;}")
        log_box = QGroupBox("Log")
        lbl = QVBoxLayout()
        lbl.addWidget(self.log)
        log_box.setLayout(lbl)

        # layout
        mid = QHBoxLayout()
        mid.addWidget(vision_box, 3)
        mid.addWidget(task_box, 1)

        root = QVBoxLayout()
        root.addLayout(top_bar)
        root.addLayout(mid, 3)
        root.addWidget(log_box, 2)

        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("disconnected")

        # ---- wiring: UI signals -> worker slots (queued) ----
        self.sig_connect.connect(self.worker.connect_sim, Qt.ConnectionType.QueuedConnection)
        self.sig_disconnect.connect(self.worker.disconnect_sim, Qt.ConnectionType.QueuedConnection)
        self.sig_start_sim.connect(self.worker.start_sim, Qt.ConnectionType.QueuedConnection)
        self.sig_stop_sim.connect(self.worker.stop_sim, Qt.ConnectionType.QueuedConnection)
        self.sig_run_pp.connect(self.worker.run_pick_place, Qt.ConnectionType.QueuedConnection)
        self.sig_dance.connect(self.worker.dance, Qt.ConnectionType.QueuedConnection)
        self.sig_home.connect(self.worker.home, Qt.ConnectionType.QueuedConnection)
        # Stop must be DirectConnection so the flag is flipped immediately,
        # even while the worker thread is busy in a long Python loop.
        self.sig_stop_task.connect(self.worker.request_stop, Qt.ConnectionType.DirectConnection)
        self.sig_idle_tick.connect(self.worker.tick_idle_frame, Qt.ConnectionType.QueuedConnection)

        # ---- wiring: worker signals -> UI ----
        self.worker.log_line.connect(self._on_log)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.status_changed.connect(self.statusBar().showMessage)
        self.worker.state_changed.connect(self._on_state)
        self.worker.task_finished.connect(lambda name: self._on_log(f"[gui] task '{name}' finished"))

        # ---- buttons -> UI signals ----
        self.btn_connect.clicked.connect(lambda: self.sig_connect.emit())
        self.btn_disconnect.clicked.connect(lambda: self.sig_disconnect.emit())
        self.btn_start_sim.clicked.connect(self._on_start_sim_clicked)
        self.btn_stop_sim.clicked.connect(lambda: self.sig_stop_sim.emit())
        self.btn_pick.clicked.connect(lambda: self.sig_run_pp.emit())
        self.btn_dance.clicked.connect(lambda: self.sig_dance.emit())
        self.btn_home.clicked.connect(lambda: self.sig_home.emit())
        self.btn_stop_task.clicked.connect(lambda: self.sig_stop_task.emit())

        # ---- idle vision tick ----
        self.idle_timer = QTimer(self)
        self.idle_timer.setInterval(150)   # ~6-7 Hz; cheap, smooth enough
        self.idle_timer.timeout.connect(lambda: self.sig_idle_tick.emit())
        self.idle_timer.start()

        self._set_buttons(connected=False, sim_running=False, task_busy=False)

    # ---- handlers ----

    def _on_start_sim_clicked(self):
        text = self.seed_edit.text().strip()
        seed = -1
        if text:
            try:
                seed = int(text)
            except ValueError:
                self._on_log(f"[gui] invalid seed '{text}', using random")
        self.sig_start_sim.emit(seed)

    def _on_log(self, line: str):
        self.log.appendPlainText(line)

    def _on_frame(self, bgr):
        if bgr is None or not isinstance(bgr, np.ndarray):
            return
        # numpy BGR -> contiguous RGB -> QImage(RGB888). Keep the array
        # alive as long as the QImage might be reading from it (PyQt
        # doesn't take a copy of the raw bytes by default).
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        self._last_rgb = rgb
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        # copy() so QPixmap owns its pixel data — safe to drop the numpy buf
        pix = QPixmap.fromImage(qimg.copy())
        target = self.vision_label.size()
        pix = pix.scaled(target,
                          Qt.AspectRatioMode.KeepAspectRatio,
                          Qt.TransformationMode.SmoothTransformation)
        self.vision_label.setPixmap(pix)

    def _on_state(self, connected: bool, sim_running: bool, task_busy: bool):
        self._set_buttons(connected, sim_running, task_busy)

    def _set_buttons(self, connected: bool, sim_running: bool, task_busy: bool):
        self.btn_connect.setEnabled(not connected and not task_busy)
        self.btn_disconnect.setEnabled(connected and not task_busy)
        self.btn_start_sim.setEnabled(connected and not sim_running and not task_busy)
        self.btn_stop_sim.setEnabled(connected and sim_running and not task_busy)
        can_task = connected and sim_running and not task_busy
        self.btn_pick.setEnabled(can_task)
        self.btn_dance.setEnabled(can_task)
        self.btn_home.setEnabled(can_task)
        self.btn_stop_task.setEnabled(task_busy)

    def closeEvent(self, event):
        # try to leave the sim in a clean state on exit
        try:
            self.sig_stop_task.emit()  # tell any running task to bail
            if self.worker._connected:
                # do a final disconnect synchronously-ish — queue it and
                # give the worker thread a moment to finish
                self.sig_disconnect.emit()
                self.worker_thread.quit()
                self.worker_thread.wait(3000)
            else:
                self.worker_thread.quit()
                self.worker_thread.wait(1000)
        finally:
            super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
