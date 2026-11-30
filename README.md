# RealJaenLab

A local football video lab for annotating pitch lines in real match footage. The Supervisor brings video playback, frame stepping and an experimental pitch calibration workspace together in one browser window.

**VIDEO** manages the local MP4 library. From there you can capture a frame and open it in **TEST**, mark visible pitch lines and inspect a projected pitch. **PREVIEW** and **CALIBRACIÓN** are separate development spaces. Player detection and tracking remain outside the current app.

## Run locally

From the repository root, install the Python dependencies in a virtual environment and start FastAPI:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r supervisor/requirements.txt
python -m uvicorn supervisor.app:app --reload
```

Open [127.0.0.1:8000](http://127.0.0.1:8000) and add a local MP4 in the video workspace. FFprobe is used for video metadata when available.

The [field lab notes](docs/field-lab.md) point to the current geometry code and the original calibration plan.
