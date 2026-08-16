# Flower ASCII Cam

A webcam filter for Zoom (or any app that reads a camera) that replaces only
your **face** with a mosaic of flower photos — the same idea as classic ASCII
art, except each "character" is a flower tile instead of a text glyph, chosen
by how light/dark that patch of your face is and how close it is to your skin
tone. Your hair, body, and background pass through untouched.

It runs locally against your webcam and publishes the result to a virtual
camera device, which you then select as the camera inside Zoom.

## How it works

1. **`slice_sheet`** takes a photo of individual flowers laid out on a light
   background (like a grid of flower cutouts) and auto-detects each flower as
   a separate tile, saving it as a small transparent PNG plus its average
   color/brightness in `assets/palette.json`.
2. **`camera`** opens your webcam, finds your face (MediaPipe Face Mesh, or an
   OpenCV Haar cascade if MediaPipe isn't installed), and divides just the
   face region into a grid of cells.
3. For each cell, it picks the flower tile whose brightness (and, for
   mid-tones, hue relative to your detected skin tone) is the closest match —
   very dark cells (shadows) get the darkest flowers, very bright cells
   (highlights) get the palest ones, and mid-tones favor flowers close to your
   skin's hue so the result reads as a coherent portrait rather than random
   color noise.
4. The mosaic is alpha-blended back into the frame using a soft face mask, so
   only the face is affected — everything outside it is the original,
   unmodified camera frame.
5. The composited frame is sent to a virtual camera via `pyvirtualcam`, which
   Zoom sees as an ordinary camera device.

## Setup

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

You also need an OS virtual-camera backend for `pyvirtualcam` to write to:

- **macOS / Windows**: install [OBS Studio](https://obsproject.com/) (free).
  Installing it registers the "OBS Virtual Camera" device — you don't need to
  open OBS itself.
- **Linux**: install and load `v4l2loopback`:
  ```
  sudo apt install v4l2loopback-dkms
  sudo modprobe v4l2loopback video_nr=2 card_label="Flower ASCII Cam" exclusive_caps=1
  ```

## Add your flowers

This session couldn't save the flower-grid photo you shared in chat to disk,
so add it yourself: save it as `assets/flower_sheet.jpg`, then run

```
python -m flower_ascii_cam.slice_sheet assets/flower_sheet.jpg
```

No photo yet, or just want to try the pipeline first? Generate a placeholder:

```
python -m flower_ascii_cam.tools.generate_demo_sheet
python -m flower_ascii_cam.slice_sheet assets/demo_flower_sheet.png
```

See `assets/README.md` for details. `slice_sheet` works best with flowers on
a fairly uniform light/white background (as opposed to busy or dark
backdrops); tune `--min-area` / `--bg-threshold` if it detects too many/few
tiles.

## Run it

```
python -m flower_ascii_cam.camera --preview
```

`--preview` opens a local window so you can see the effect before switching
to Zoom (press `q` to close it). Then in Zoom: **Settings > Video > Camera**
and pick the virtual camera ("OBS Virtual Camera" on macOS/Windows, or the
`card_label` you set on Linux).

Useful flags:

- `--camera N` — webcam index, if you have more than one.
- `--tile-size N` — pixel size of each flower cell (default `18`). Smaller =
  more detail but slower; larger = chunkier/faster.
- `--palette PATH` — palette file to use (default `assets/palette.json`).

## Project layout

```
flower_ascii_cam/
  palette.py      # per-tile color/brightness stats, saved to palette.json
  slice_sheet.py  # crops a flower grid photo into individual tiles
  face_mask.py    # face-only soft mask (MediaPipe, falls back to Haar cascade)
  mosaic.py       # picks/tints/composites flower tiles over the face
  camera.py       # webcam -> filter -> virtual camera loop
  tools/generate_demo_sheet.py  # synthetic placeholder flower grid
tests/            # unit tests for the palette and tile-matching logic
```

## Testing

```
pip install -r requirements-dev.txt
python -m pytest
```

(Run with `python -m pytest`, not bare `pytest`, so the repo root is on
`sys.path` for the `flower_ascii_cam` import.)

## Known limitations

- This was built and reviewed without being executed end-to-end — the
  development sandbox that produced it has no camera, no GUI, and no package
  index access, so `pip install` and a live webcam run need to happen on your
  machine to fully verify it.
- MediaPipe's classic Face Mesh API downloads its model file on first use, so
  the first run needs internet access; after that it's cached locally.
- Face detection is single-face by default (`max_faces=1` in `FaceMasker`);
  pass a higher value there if you want multiple faces mosaicked.
