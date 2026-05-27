# CoppeliaSim IRB 140 Pick-and-Place

A Python-based orchestrator for controlling an ABB IRB 140 robot in CoppeliaSim using the ZMQ Remote API. This project demonstrates robotic pick-and-place tasks driven by a wrist-mounted vision sensor.

## Features

- **GUI Interface:** A PyQt6 control panel (gui.py) to connect/disconnect the ZMQ remote API, control the simulation state, view the live wrist-camera feed, and launch tasks.
- **Computer Vision:** Utilizes OpenCV for color detection (HSV thresholding) via the wrist camera to find and back-project the coordinates of colored cubes (ision.py).
- **Robot Control:** Wraps CoppeliaSim's inverse kinematics (IK) solver to perform straight linear paths and curved polar arc transits avoiding singularities (obot.py).
- **Pick-and-Place Strategy:** Dynamically scans cubes, approaches with safe travel heights, and places them onto their respective colored planes without collisions (main.py / main_vision.py).

## Dependencies
- CoppeliaSim (with ZMQ Remote API enabled)
- Python 3.x
- coppeliasim-zmqremoteapi-client
- PyQt6
- opencv-python
- 
umpy

## Setup & Running

1. **Install requirements:**
   ``bash
   pip install -r requirements.txt
   ``
2. **Start CoppeliaSim:**
   Open CoppeliaSim and ensure the ZMQ Remote API plugin is loaded, along with the correct scene containing the IRB 140 robot and the suction pad configurations.
3. **Launch the GUI:**
   ``bash
   python gui.py
   ``
   Alternatively, you can run python main.py or python main_vision.py for headless execution tasks if supported.
