Put your flower grid photo here as `flower_sheet.jpg` (or `.png`), then run:

```
python -m flower_ascii_cam.slice_sheet assets/flower_sheet.jpg
```

This crops each flower into its own tile under `assets/flowers/` and writes
`assets/palette.json`, which `flower_ascii_cam.camera` reads at runtime.

No photo handy yet? Generate a placeholder grid instead:

```
python -m flower_ascii_cam.tools.generate_demo_sheet
python -m flower_ascii_cam.slice_sheet assets/demo_flower_sheet.png
```
