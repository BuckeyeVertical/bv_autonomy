# Running a mission in the simulator

A mission flies the laps, scans the search area, delivers to the targets the operator picks, then
returns home and builds the map.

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

Open the dashboard at http://localhost:8765 to follow the flight. It shows the camera until the drone turns
for home. While it scans, a row of squares shows which of the last few frames saw a new target. Once enough of
them have, it appears as a card: Deliver here goes to it, and Reject carries on without it. After 60 seconds
without an answer it's delivered to.

It chimes when a target needs an answer, once you've clicked anywhere on the page. The corner of the video
shows how fast it's arriving and how many frames a second the detector is getting through.

Move on to scan skips the laps that are left, and Return home ends the mission from anywhere. Everything that
sends the drone somewhere has to be held for a second, so a stray click does nothing.

## SUAS 2027

Its map is built with OpenDroneMap in Docker. Download it once:

```bash
docker pull opendronemap/odm
```

Then name the version of the lap to fly from `bv_autonomy/missions/suas2027/sites.py`:

```bash
uv run python -m bv_autonomy.missions.suas2027 --lap a
```

Its scan doesn't stop for targets. Each one confirmed joins a stack of cards on the dashboard, and you can
click any of them to bring it forward and answer about it first. Until you do, each new sighting of the target
is averaged into the position it delivers to, and the card shows the one closest to the middle of the frame.
There's one payload, so delivering to a target drops the rest.

Rejected targets stay behind a button on the video, and Undo there puts one back in the stack. After the scan the
drone holds until you deliver to a target or send it home, even if you've rejected every one. If the scan
confirmed nothing, it goes home by itself.

Add `--no-gcs` to fly without the dashboard. It then scans the whole area before delivering to the
target it saw most often. Add it again when resuming.

By default it finds the hiker with a fake detector, which gets the hiker's box in each picture from Bevy,
takes as long as the TensorRT engine on the Jetson, and sometimes misses or reports something false. To run
a real model on the simulator's camera instead, add `--detector dfine` or `--detector ltdetr`. Both look at
the whole frame at once, so from the scan height the hiker is too small for them to find, and on a Mac their
timing doesn't match the Jetson's.

Resuming it with `--resume` starts the lap it was on again. Its outputs are in `output/suas2027/`, with the map in
`stitching/project/odm_orthophoto/odm_orthophoto.png`. The simulator's grass repeats, so expect a poor map from it.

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

Add `--record` to either mission to also record the whole flight, in `output/suas2026/bags/`, which you can
[play back](recordings.md). Simulator runs aren't recorded without it.

On a Mac, PX4 accepts one connection per simulator start. Restart `./px4.sh` before
running the mission again.
