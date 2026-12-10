# FloodLens — connected interface

This version connects the new web UI to the existing trained flood pipeline.

## Interface Demo
<video src="https://raw.githubusercontent.com/CharanReddy1457/UAV-Multimodal-Flood-Detection/main/assets/demo.mp4" controls="controls" style="max-width: 100%;">
</video>

## Before running

This folder is designed to be merged into the root of your existing
`project` folder. Do NOT delete your existing model folders or `app.py`.

Expected root:

project/
  app.py
  Models/
  Flood_Detection/
  vlm_flood_adapter_internvl3_8b/
  backend/
  frontend/
  run_local.bat

## Install

Open Command Prompt in the project root:

    pip install -r requirements_web.txt

The project still needs the ML dependencies used by your existing
model code (TensorFlow, PyTorch, Transformers, Ultralytics, PEFT, etc.).
Use the same environment in which the current `app.py` works.

## Run

    python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000

Then open:

    http://127.0.0.1:8000

Windows users can also double-click `run_local.bat`.

## Important

No model is retrained. The backend loads the existing trained weights
and reuses the inference logic from the original Streamlit app.

The InternVL3 base model is referenced by:
    OpenGVLab/InternVL3-8B-hf

so the base model may need to be present in the local Hugging Face cache
or downloaded on first use. The LoRA adapter remains in the project.
