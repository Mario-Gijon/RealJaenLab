# Field lab

1. Open a match video in **VIDEO** and pick a frame with visible pitch markings.
2. Send that frame to **TEST**. Pick a line on the miniature pitch and mark two points along that line in the image. Repeat for other lines you can identify.
3. Check the pitch dimensions and geometry feedback before interpreting the overlay. The camera state tools and propagation between frames are experiments.

[Pitch geometry](../supervisor/field/pitch.py) defines the field markings. The [calibration solver](../supervisor/field/calibration.py) works from the observations and checks whether the selected lines constrain the solution. [View transform probes](../supervisor/field/view_transform_probe.py) explore how to carry a projection between frames.

The original plan explains the image to pitch mapping and why calibration starts with human annotations. [Plan en español](plan-calibracion-homografia-campo.md) · [English plan](field-calibration-homography-plan.md).
