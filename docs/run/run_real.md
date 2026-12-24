# Running a mission on the aircraft

## 1. Set up the Jetson

Once, following [Jetson setup](../setup/jetson.md).

## 2. Check the hardware

On the Jetson, with the Pixhawk and camera plugged in:

```bash
.venv/bin/python -m pytest tests/hardware -s
```

For the X650:

```bash
.venv/bin/python -m pytest tests/hardware -s --platform x650
```

See [hardware tests](../tests/hardware.md) and [telemetry echo](../tests/echo.md).

## 3. Switch main to the aircraft

In `bv_autonomy/missions/suas2026/__main__.py`, change the platform
```python
platform = CompDronePlatform()
```

or

```python
platform = X650Platform()
```

## 4. Change the site

In the same file, change the site to one from `sites.py`
```python
site = sites.GLACIER
```

## 5. Run the mission

On the Jetson:

```bash
.venv/bin/python -m bv_autonomy.missions.suas2026
```

Once the preflight checks pass, it asks `Start the mission? [y/N]`. Type `y` to arm and take off;
anything else exits without arming.

Open the dashboard at `http://<jetson-ip>:8765` to follow the flight and answer about targets. Its video uses
up to about 5 Mbit/s of the radio while the page is open.

## SUAS 2027

Its map is built with OpenDroneMap in Docker, on whichever computer runs the mission. Download it there while you
have internet, because the mission won't start without it:

```bash
docker pull opendronemap/odm
```

Set `SITE` in `bv_autonomy/missions/suas2027/__main__.py`, then name the aircraft when you run it:

```bash
.venv/bin/python -m bv_autonomy.missions.suas2027 --lap a --platform comp_drone
```

It finds the hiker with LT-DETR. Add `--detector dfine` or `--detector tensorrt` to use another.

Add `--offboard` to run it on a computer on the ground, with PX4 and the video over the radio. The drone
has to be running [bv_link](https://github.com/BuckeyeVertical/bv_link), sending to this computer. Set the
computer up once:

```bash
sudo apt install python3-gi gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 gstreamer1.0-plugins-bad
uv pip install -e ".[link]"
```

Then check the video and the radio with the hardware tests, adding `--offboard` to them too. The dashboard is
on that computer as well, at http://localhost:8765, and shows every picture the aircraft sends. The corner of the
video shows how many frames a second are arriving and how much of the radio they take.

Those commands are for a Jetson set up with the script. On another computer, install GStreamer, run
`uv pip install pygobject`, and pass `LinkCamera` the `SOFTWARE_DECODER` in the aircraft's platform.

## Stopping and resuming

Press Ctrl-C to stop. The drone holds where it is.

Pick up where it stopped:

```bash
.venv/bin/python -m bv_autonomy.missions.suas2026 --resume
```

Without `--resume`, the mission starts over and moves the last run's outputs to
`output/suas2026/old/`.

## Outputs

Logs, frames and the stitched map are saved in `output/suas2026/` on the Jetson. So is a recording of the whole
flight, in `output/suas2026/bags/`, which you can copy to a laptop and [play back](recordings.md).
