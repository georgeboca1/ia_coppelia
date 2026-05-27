"""ZMQ Remote API connection helper.

Also patches the stock CoppeliaSim suction-pad Lua script so that its
`enabled` flag can be driven from Python via the int signal
`suction_enabled` (0 = released, 1 = sucking). The original script body
is captured before the patch and restored on `restore_suction_script`.
"""

from __future__ import annotations

from coppeliasim_zmqremoteapi_client import RemoteAPIClient


SUCTION_SCRIPT_PATH = "/IRB140/suctionPad/Script"
SUCTION_SIGNAL = "suction_enabled"

# Marker we insert so we can detect (and skip) already-patched scripts.
_PATCH_MARKER = "-- python-driven suction signal hook"

_SENSING_HOOK = f"""    {_PATCH_MARKER}
    local sig = sim.getInt32Signal('{SUCTION_SIGNAL}')
    if sig ~= nil then enabled = (sig ~= 0) end
"""


def connect():
    """Open a ZMQ remote API connection and return (client, sim)."""
    client = RemoteAPIClient()
    sim = client.require("sim")
    return client, sim


def _get_script_handle(sim) -> int:
    return sim.getObject(SUCTION_SCRIPT_PATH)


def _read_script_text(sim, handle) -> str:
    # newer API: sim.getScriptStringParam(handle, sim.scriptstringparam_text)
    if hasattr(sim, "getScriptStringParam"):
        return sim.getScriptStringParam(handle, sim.scriptstringparam_text)
    return sim.getScriptText(handle)


def _write_script_text(sim, handle, text: str) -> None:
    if hasattr(sim, "setScriptStringParam"):
        sim.setScriptStringParam(handle, sim.scriptstringparam_text, text)
    else:
        sim.setScriptText(handle, text)


def patch_suction_script(sim) -> str | None:
    """Insert a signal-read hook at the top of `sysCall_sensing` in the
    suction-pad script. Returns the original text (so caller can restore
    later), or None if the script was already patched.

    Must be called with the simulation **stopped** so the script
    re-initialises with the new text on next simulation start.
    """
    sim.stopSimulation()
    # spin until the sim is actually stopped
    while sim.getSimulationState() != sim.simulation_stopped:
        pass

    handle = _get_script_handle(sim)
    original = _read_script_text(sim, handle)
    if _PATCH_MARKER in original:
        return None

    needle = "function sysCall_sensing()"
    idx = original.find(needle)
    if idx == -1:
        raise RuntimeError("Could not find sysCall_sensing in suction script.")
    # insert hook on the line right after `function sysCall_sensing()`
    line_end = original.find("\n", idx)
    if line_end == -1:
        raise RuntimeError("Malformed suction script (no newline after sensing decl).")
    patched = original[: line_end + 1] + _SENSING_HOOK + original[line_end + 1 :]
    _write_script_text(sim, handle, patched)
    return original


def restore_suction_script(sim, original_text: str | None) -> None:
    """Put back the original script text (no-op if `original_text` is None)."""
    if original_text is None:
        return
    sim.stopSimulation()
    while sim.getSimulationState() != sim.simulation_stopped:
        pass
    handle = _get_script_handle(sim)
    _write_script_text(sim, handle, original_text)


def set_suction(sim, on: bool) -> None:
    """Turn suction on/off. Requires `patch_suction_script` to have been
    applied (otherwise the suction script ignores the signal and stays on)."""
    sim.setInt32Signal(SUCTION_SIGNAL, 1 if on else 0)
