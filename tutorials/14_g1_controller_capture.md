# Record controller input on the simulated G1

This exercise records two pick-and-place attempts in Isaac, including
failures, then exports each attempt to LeRobot and Lance. It uses the
[internal NexuLibrary controller example](https://github.com/NexuFed/NexuLibrary/blob/fb7a20e/configs/robotics/README.md#simulated-controller-inputs).
The virtual input test covers replay and export. The live procedure still
needs verification with a human operator. No physical robot is involved.

## Check the recording path first

Set `NEXUML_ROOT` and `NEXULIBRARY` to absolute checkout paths. Follow the
[Physical AI prerequisites](https://nexufed.github.io/NexuML/how-to/isaac-native-configuration/#install-from-the-workspace-lock).
Use Bash on a Linux workstation with RTX rendering and the G1 task assets.
Run the following blocks in order in the same shell.

```bash
cd "$NEXUML_ROOT"
uv run --no-project --python 3.12 scripts/sync_physical_ai.py "$PWD/.venv" --dev
PYTHON="$PWD/.venv/bin/python"
uv pip install --python "$PYTHON" --no-deps "$NEXULIBRARY"
NEXUML_RUN_SIMULATOR_TESTS=1 bash scripts/physical_ai_video.sh "$PWD/.venv" \
  -m pytest -q "$NEXULIBRARY/tests/robotics/integration/test_simulated_controllers.py" -k g1
```

Look for two passing G1 tests. They exercise retargeting and two short
`virtual-controller` attempts, including pause, resume and reset. The
second test replays eight steps in a fresh simulator and compares the two
dataset readers. Stop here if you have no tracked controllers.

## Capture with an operator

Connect both tracked hand controllers to a configured CloudXR OpenXR
runtime. The recorder does not launch a server. This task has no keyboard
or gamepad mapping. The Kit loader paths below apply only to capture.

```bash
run=$(mktemp -d "$HOME/g1-capture-XXXXXX") || exit 1
echo "$run"
sim=$("$PYTHON" -c 'from importlib.metadata import distribution; print(distribution("isaacsim").locate_file("isaacsim"))')
plugins="$sim/kit/kernel/plugins"
usd=("$sim"/extscache/omni.usd.libs-*)
LD_PRELOAD="$plugins/libcarb.env.shim.so${LD_PRELOAD:+:$LD_PRELOAD}" \
LD_LIBRARY_PATH="${usd[0]}/bin:$plugins${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
PYTHONPATH="${usd[0]}${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" - "$run" <<'PY'
import sys
from pathlib import Path
from nexulibrary.robotics.data.teleoperation import collect

collect(Path(sys.argv[1]) / "capture", "g1", "Pick up and place the object",
        seed=166, episodes=2, steps=500, polls=6000)
PY
```

Capture requests start automatically. Each attempt lasts up to 500 ticks
at 50 Hz. A reset ends a nonempty attempt and pauses the next one.
Resume to continue. The 6,000 polls cover both attempts, including pauses.

## Inspect and export after Isaac exits

```bash
"$PYTHON" - "$run" <<'PY'
import sys
from pathlib import Path
import h5py
from nexulibrary.robotics.data.teleoperation import export

root = Path(sys.argv[1])
with h5py.File(root / "capture/dataset.hdf5") as recording:
    for name, episode in recording["data"].items():
        attrs = episode.attrs
        print(name, attrs["seed"], attrs["task"], attrs["command_source"],
              episode["actions"].shape, "success", attrs["success"])
export(root / "capture", root / "data", "g1")
PY
```

Expect seeds 166 and 167, source `isaac-capture` and 32 values per action.
Keep the operator record alongside the capture. The source label identifies
the input path alone. The export puts both attempts in the test split of
`data/lerobot` and `data/lerobot_lance`, with calibrated head RGB and
pre- and post-step joint positions.

The 32 inputs encode two wrist poses, 14 hand targets and four base
commands. Match the 43 processed targets to the applied joint targets by
joint name before comparing them. The 23-value Apple-to-Plate controller
and motion-token policies require their own training targets.
