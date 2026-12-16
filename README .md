# YOLO Webcam Detection: Complete Project Guide

Live object detection from your webcam using a custom-trained YOLO model.
This guide covers everything: virtual environment, installation, running the app, changing the model, and fixing common problems.

---

## 1. Quick Start (summary)

Run these commands inside the project folder, in the VS Code terminal (Windows):

```
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Every command is explained in detail below.

---

## 2. Project Structure

```
yolo project/
  venv/                 <- virtual environment (created by you, do not edit)
  app.py                <- the webcam app
  requirements.txt      <- list of Python packages
  README.md             <- this guide
  best.pt               <- your trained model (copied from Colab)
  captures/             <- screenshots (created automatically when you press "s")
```

---

## 3. What You Need

| Requirement | Details |
|---|---|
| Python | Version 3.10 to 3.12 recommended. Download from python.org. During install, tick **"Add Python to PATH"**. |
| VS Code | With the **Python** extension (Microsoft). Install it from the Extensions panel (`Ctrl+Shift+X`). |
| Webcam | Built-in or USB camera. |
| Model file | Your trained `.pt` file (see Section 11 for how it is made). |
| Internet | Needed once to install packages (PyTorch is a large download). |

Check Python is installed. Open a terminal and run:

```
python --version
```

---

## 4. Open the Project in VS Code

1. Open VS Code.
2. Go to `File > Open Folder` and choose your project folder (for example `yolo project`).
3. Copy `app.py`, `requirements.txt` and your model file (`best.pt`) into this folder. You can drag and drop them into the VS Code Explorer.

---

## 5. Open the Terminal

In VS Code press ``Ctrl + ` `` (the key above Tab), or use `Terminal > New Terminal`.

The terminal path must end with your project folder name. If it does not, close the terminal and reopen the folder with `File > Open Folder`.

---

## 6. Create the Virtual Environment (one time only)

A virtual environment (venv) keeps this project's packages separate from the rest of your computer.

```
python -m venv venv
```

This creates a folder called `venv` inside your project. If your folder already contains `venv`, skip this step.

---

## 7. Activate the Virtual Environment

```
venv\Scripts\activate
```

You should now see `(venv)` at the start of the terminal line. This means the venv is active.

If PowerShell shows **"running scripts is disabled on this system"**, run this once and then activate again:

```
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Alternative: open a **Command Prompt** terminal instead of PowerShell (click the arrow next to the `+` in the terminal panel).

Mac / Linux:

```
python3 -m venv venv
source venv/bin/activate
```

**Important:** activate the venv every time you open a new terminal.

---

## 8. Select the Interpreter in VS Code

This tells VS Code to use the Python inside your venv.

1. Open `app.py`.
2. Press `Ctrl + Shift + P`.
3. Choose **Python: Select Interpreter**.
4. Choose the option that points to `.\venv\Scripts\python.exe`.

The Python version in the bottom right corner of VS Code should now show `venv`.

---

## 9. Install the Packages (one time only)

Make sure `(venv)` is visible, then run:

```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

This installs `ultralytics` (YOLO), `opencv-python` (webcam) and `torch` (PyTorch). It can take several minutes. Do not close the terminal while it runs.

We use `python -m pip` instead of `pip` because it always installs into the active venv, even if the folder name contains spaces.

### Verify the installation

```
python -c "import cv2, ultralytics, torch; print('OK', torch.cuda.is_available())"
```

- `OK` means all packages work.
- `True` after it means an NVIDIA GPU is used. `False` means the CPU is used. Both work, but the CPU is slower.

---

## 10. Run the App

```
python app.py
```

A webcam window opens. Detections are drawn on the video with a live FPS counter, the confidence value and the number of objects per class.

You can also open `app.py` and click the Run button (the triangle at the top right of VS Code).

### Keyboard controls (click the video window first)

| Key | Action |
|---|---|
| `q` or `Esc` | Quit the app |
| `s` | Save a screenshot to the `captures/` folder |
| `+` | Increase confidence by 0.05 |
| `-` | Decrease confidence by 0.05 |

### Command line options

You do not need to edit the code to change these.

| Option | Meaning | Example |
|---|---|---|
| `--model` | Model file name or full path | `python app.py --model ppe_best.pt` |
| `--camera` | Camera number (0 = default, 1 = second camera) | `python app.py --camera 1` |
| `--conf` | Minimum confidence, 0.0 to 1.0 | `python app.py --conf 0.4` |
| `--imgsz` | Image size used for prediction | `python app.py --imgsz 640` |

Combine them as needed:

```
python app.py --model "D:/models/animals_best.pt" --camera 1 --conf 0.4
```

---

## 11. Where the Model Comes From

The model is trained on Google Colab (free GPU) and then copied here.

1. Train in Colab with your notebook (`YOLO11_Training_Animal_and_PPE.ipynb`).
2. After training, the best model is saved as `weights/best.pt` inside the results folder.
3. Download it (Colab `files.download`) or copy it from Google Drive.
4. Put the file into this project folder.

`best.pt` is the best epoch. `last.pt` is the final epoch. Use `best.pt`.

---

## 12. Change the Model Later

**Option A: edit the code.** Copy the new `.pt` file into this folder, then change this line at the top of `app.py`:

```python
MODEL_NAME = "best.pt"   # change this to your new file name
```

**Option B: no code change.** Use the command line:

```
python app.py --model new_model.pt
```

A full path also works if the file is somewhere else:

```
python app.py --model "D:/models/new_model.pt"
```

The model decides what can be detected. A PPE model finds helmets and vests. An animal model finds animals. Objects the model was not trained on are not detected correctly.

---

## 13. Daily Use (after the first setup)

1. Open VS Code and the project folder.
2. Open the terminal (``Ctrl + ` ``).
3. Activate the venv if `(venv)` is not visible: `venv\Scripts\activate`
4. Run: `python app.py`
5. When finished, press `q` in the video window.
6. Optional: leave the venv with `deactivate`.

---

## 14. Useful Maintenance Commands

| Task | Command |
|---|---|
| See installed packages | `python -m pip list` |
| Update YOLO | `python -m pip install -U ultralytics` |
| Save exact package versions | `python -m pip freeze > requirements-lock.txt` |
| Leave the venv | `deactivate` |
| Delete a broken venv (Windows) | `rmdir /s /q venv` then repeat Sections 6 to 9 |

If a model trained with a newer YOLO version does not load, update with `python -m pip install -U ultralytics`.

---

## 15. Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognized | Python is not on PATH. Reinstall it and tick "Add Python to PATH". Or try `py -m venv venv`. |
| "running scripts is disabled" | Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, or use Command Prompt. |
| `No module named ...` | The venv is not active or packages are missing. Activate the venv, then run Section 9 again. |
| `Model file not found` | Put the `.pt` file next to `app.py`, set `MODEL_NAME`, or use `--model`. |
| `Could not load the model` | The file is not a valid YOLO `.pt` file, or YOLO is too old. Run `python -m pip install -U ultralytics`. |
| `Could not open camera 0` | Close Zoom, Teams and browser tabs that use the camera. Try `python app.py --camera 1`. Check Windows camera privacy settings. |
| Very low FPS | Train and use a smaller model (`yolo11n` or `yolo11s`). Or lower `--imgsz` (for example 416). |
| Too many wrong detections | Raise confidence: `--conf 0.5` or press `+` while running. |
| Objects missing | Lower confidence: `--conf 0.15` or press `-` while running. |
| `torch.cuda.is_available()` is `False` on an NVIDIA laptop | A CPU-only PyTorch was installed. Get the CUDA install command from pytorch.org/get-started/locally and run it inside the venv. |
| OpenCV error "function is not implemented" | Run `python -m pip uninstall -y opencv-python-headless` then `python -m pip install opencv-python`. |

---

## 16. Tips

- Always work inside the venv. Look for `(venv)` in the terminal.
- Keep `best.pt` safe. Make a backup copy in Google Drive.
- Name your models clearly (for example `ppe_v1.pt`, `animals_v2.pt`) so you can switch with `--model`.
- Better lighting and a steady camera improve accuracy a lot.
- The webcam shows what the model learned. To detect new objects or improve results, add more labeled images and train again.
- Do not share your Roboflow or other API keys in notebooks, chats or screenshots.
