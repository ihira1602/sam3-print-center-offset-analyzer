# SAM3 Print Center Offset Analyzer

Local web app to measure how far a print position is shifted from the snack center.

## Stack
- Python (Flask)
- HTML (plain server-rendered page, no htmx)
- OpenCV for fallback detection
- SAM3 for segmentation-first detection

## Features
- Upload one image
- Detect snack center and print center
- Show offset `dx`, `dy`, and Euclidean distance (px)
- Optional mm conversion with known snack diameter
- SAM3-first mode with automatic OpenCV fallback

## Requirements
- Python 3.12 recommended
- For SAM3 mode: PyTorch + SAM3 model download access
- GPU is recommended for SAM3 (`SAM3_DEVICE=cuda`)

## Setup
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python app.py
```
Open: http://127.0.0.1:8000

## Environment variables
- `SAM3_ENABLED=1` to enable SAM3 (default: 1)
- `SAM3_DEVICE=cuda` or `cpu` (default: cuda)
- `SAM3_CONFIDENCE=0.45` confidence threshold

Example (PowerShell):
```powershell
$env:SAM3_ENABLED='1'
$env:SAM3_DEVICE='cuda'
python app.py
```

## Notes
- If SAM3 cannot run (missing deps/model/device), the app automatically falls back to OpenCV and shows a note.
- Better segmentation usually needs task-specific prompts, e.g. `round cookie`, `logo`, `chocolate print`.

## Suggested repo name
`sam3-print-center-offset-analyzer`
