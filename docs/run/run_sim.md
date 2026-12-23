# Running a mission in the simulator

A mission flies the laps, scans the search area, delivers to the targets the operator approves,
then returns home and builds the map.

## 1. Start the simulator

From `bv_bevy`, in two terminals, PX4 first:

```bash
./px4.sh --prebuilt suas_2026
```

```bash
cargo run --release -- suas_2026
```

Wait for PX4 to print `Ready for takeoff!`.

## 2. Run the mission

From `bv_autonomy`:

```bash
uv run python -m bv_autonomy.missions.suas2026
```

Type `y` when it asks `Start the mission? [y/N]`.

Open the dashboard at http://localhost:8765 to follow the flight and approve targets. It can show the camera
too, from before takeoff until the drone turns for home.

## SUAS 2027

Name the version of the lap to fly from `bv_autonomy/missions/suas2027/sites.py`:

```bash
uv run python -m bv_autonomy.missions.suas2027 --lap a
```

Its scan doesn't stop for targets. Each one confirmed waits in a queue on the dashboard: Approve
delivers to it, and Reject moves on to the next. Until you answer, each new sighting of the target is
averaged into the position it delivers to. After the scan the drone holds until all are answered.

Add `--no-gcs` to fly without the dashboard. It then scans the whole area before delivering to the
target it saw most often. Add it again when resuming.

By default it finds the hiker with a fake detector, which gets the hiker's box in each picture from Bevy,
takes as long as the TensorRT engine on the Jetson, and sometimes misses or reports something false. To run
a real model on the simulator's camera instead, add `--detector dfine` or `--detector ltdetr`. Both look at
the whole frame at once, so from the scan height the hiker is too small for them to find, and on a Mac their
timing doesn't match the Jetson's.

Resuming it with `--resume` starts the lap it was on again. Its outputs are in `output/suas2027/`.

## Stopping and resuming

Press Ctrl-C to stop. The drone holds where it is.

Pick up where it stopped:

```bash
uv run python -m bv_autonomy.missions.suas2026 --resume
```

Without `--resume`, the mission starts over and moves the last run's outputs to
`output/suas2026/old/`.

## Outputs

Logs, frames and the stitched map are saved in `output/suas2026/`.

On a Mac, PX4 accepts one connection per simulator start. Restart `./px4.sh` before
running the mission again.
