# Flight recordings

A mission flown on an aircraft always records its whole flight. In the simulator it only does if you add `--record`:

```bash
uv run python -m bv_autonomy.missions.suas2027 --lap a --record
```

Recordings are in the mission's output folder, `output/suas2026/bags/` or `output/suas2027/bags/`. The first flight is
`flight_1.mcap`, and each `--resume` adds the next number. In the simulator, add `--record` again when resuming.
Starting a new mission moves them to `old/` with the other outputs. Nothing deletes them, so clear out `old/` now and
then.

Each file holds:

- where the drone was, its speed and battery, and whether the pilot had control, ten times a second
- the video, and the drone's position and the camera's lens for each frame
- what the detector found in each frame it checked
- everything the mission reported and everything the dashboard showed
- each answer from the operator, and each release
- the mission's log, with every button press
- in the simulator, the positions the simulator sent to Bevy

With `--offboard`, the video is kept exactly as the aircraft sent it, all of it in 4K. On the drone and in the
simulator it's kept as JPEGs, five a second plus every frame the detector checked. The video stops when the mission
turns the camera off to fly home.

A minute of video is about 130 MB in the simulator, up to 1 GB in 4K on the drone, and 150 MB with `--offboard` at
20 Mbit/s. If the disk can't keep up or has less than 2 GB left, pictures are left out and everything else is kept.
If the recording fails, the log says so and the mission flies on without it.

## Replaying a flight

This plays the flight back on the dashboard, as the operator saw it, and in Bevy. Give it the recording's path:

```bash
uv run python -m bv_autonomy.replay output/suas2027/bags/flight_1.mcap
```

It prints the dashboard's address and the command that starts Bevy. Open them, wait for them to load, then press
Enter. Use `--start 120` to begin 120 seconds in. Bevy doesn't need PX4 for this.

For a flight from the simulator, start Bevy with the world it was flown in. A real flight plays over satellite
imagery of where it was flown, using the drone's own positions, with the camera pointing straight down.

## Looking through a flight

Open the file in [Foxglove](https://foxglove.dev/download) for graphs, the map, the log, and the video with the
detector's boxes drawn on it: show `camera` in an Image panel and turn on `camera/boxes`.

If the program was killed or the power cut out, the file ends early. Replaying it still works. For Foxglove, repair
it first:

```bash
brew install mcap
mcap recover flight_1.mcap -o repaired.mcap
```
