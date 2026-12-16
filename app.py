"""Live webcam object detection with your trained YOLO model.

Run:   python app.py
Keys:  q or Esc = quit | s = save a screenshot | + / - = change confidence
"""

import argparse  # Read options typed in the terminal
import sys  # Exit the program and detect the operating system
import time  # Used to calculate FPS and file names
from pathlib import Path  # Safe file and folder paths

# ======================= SETTINGS (edit here) =======================
MODEL_NAME = "best.pt"  # Your model file. Put it in the same folder as app.py, or write a full path
CAMERA_INDEX = 0  # 0 = default webcam, 1 = second camera
CONFIDENCE = 0.25  # Minimum confidence to show a detection (0.0 to 1.0)
IMAGE_SIZE = 640  # Image size used for prediction (use the size you trained with)
# ====================================================================

APP_DIR = Path(__file__).resolve().parent  # Folder that contains this script
WINDOW = "YOLO Webcam (q = quit, s = screenshot, +/- = confidence)"  # Window title


def parse_args():
    """Read optional settings from the terminal so the code does not need editing."""
    p = argparse.ArgumentParser(description="Live webcam detection with a YOLO model")  # Create the parser
    p.add_argument("--model", default=MODEL_NAME, help="Model file name or full path (default: %(default)s)")  # Model option
    p.add_argument("--camera", type=int, default=CAMERA_INDEX, help="Camera index (default: %(default)s)")  # Camera option
    p.add_argument("--conf", type=float, default=CONFIDENCE, help="Confidence threshold (default: %(default)s)")  # Confidence option
    p.add_argument("--imgsz", type=int, default=IMAGE_SIZE, help="Prediction image size (default: %(default)s)")  # Size option
    return p.parse_args()  # Return the chosen values


def find_model(name):
    """Return the model path, or None if the file cannot be found."""
    path = Path(name).expanduser()  # Allow ~ in paths
    if path.is_file():  # Full path or path relative to the current folder
        return path
    path = APP_DIR / name  # Look next to app.py
    if path.is_file():
        return path
    return None  # Not found


def main():
    args = parse_args()  # Get settings

    try:  # Import the packages and show a clear message if they are missing
        import cv2  # Webcam and window handling
        from ultralytics import YOLO  # YOLO model loader
    except ImportError:
        print("[ERROR] Required packages are missing.")
        print("        Run this command, then start the app again:")
        print("        pip install -r requirements.txt")
        return 1

    model_path = find_model(args.model)  # Locate the model file
    if model_path is None:  # Stop if the model is missing
        print(f"[ERROR] Model file not found: {args.model}")
        print(f"        1) Copy your trained model into this folder: {APP_DIR}")
        print("        2) Set MODEL_NAME at the top of app.py to the file name")
        print("        3) Or run: python app.py --model path/to/your_model.pt")
        return 1

    print(f"[INFO] Loading model: {model_path}")  # Tell the user which model is used
    try:
        model = YOLO(str(model_path))  # Load the trained model
    except Exception as e:  # Broken or wrong file
        print(f"[ERROR] Could not load the model: {e}")
        print("        Make sure the file is a YOLO .pt model trained with Ultralytics.")
        return 1
    print(f"[INFO] Classes: {list(model.names.values())}")  # Show what the model can detect

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY  # Faster camera start on Windows
    cap = cv2.VideoCapture(args.camera, backend)  # Open the webcam
    if not cap.isOpened():  # Camera could not be opened
        print(f"[ERROR] Could not open camera {args.camera}.")
        print("        - Close other apps that use the camera (Zoom, Teams, browser)")
        print("        - Try another index: python app.py --camera 1")
        print("        - Check the camera privacy permission in your system settings")
        return 1

    conf = args.conf  # Current confidence threshold (can change with + and -)
    shots = APP_DIR / "captures"  # Folder for screenshots
    prev = time.time()  # Time of the previous frame
    fps = 0.0  # Smoothed frames per second
    print("[INFO] Webcam started. Press q or Esc to quit.")  # Ready message

    try:
        while True:
            ok, frame = cap.read()  # Read one frame from the webcam
            if not ok:  # Camera stopped sending frames
                print("[ERROR] Could not read a frame from the camera.")
                break

            result = model.predict(frame, conf=conf, imgsz=args.imgsz, verbose=False)[0]  # Run detection
            annotated = result.plot()  # Draw boxes and labels on the frame

            counts = {}  # Number of objects per class in this frame
            for c in result.boxes.cls.tolist():  # Loop over detected class IDs
                name = result.names[int(c)]  # Class name
                counts[name] = counts.get(name, 0) + 1  # Count it

            now = time.time()  # Current time
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))  # Smooth the FPS value
            prev = now  # Remember this frame time

            info = f"FPS: {fps:.1f} | Conf: {conf:.2f} | Objects: {sum(counts.values())}"  # Top status line
            cv2.putText(annotated, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)  # Draw the status line
            if counts:  # Show a per-class summary when something is detected
                summary = ", ".join(f"{k}: {v}" for k, v in counts.items())  # Example: helmet: 2, person: 3
                cv2.putText(annotated, summary, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)  # Draw the summary

            cv2.imshow(WINDOW, annotated)  # Show the frame in a window
            key = cv2.waitKey(1) & 0xFF  # Check the keyboard

            if key in (ord("q"), 27):  # q or Esc quits
                break
            if key == ord("s"):  # Save a screenshot
                shots.mkdir(exist_ok=True)  # Create the folder if needed
                out = shots / f"capture_{time.strftime('%Y%m%d_%H%M%S')}.jpg"  # File name with date and time
                cv2.imwrite(str(out), annotated)  # Save the annotated frame
                print(f"[INFO] Saved: {out}")
            if key in (ord("+"), ord("=")):  # Raise confidence
                conf = min(0.95, round(conf + 0.05, 2))
                print(f"[INFO] Confidence: {conf:.2f}")
            if key in (ord("-"), ord("_")):  # Lower confidence
                conf = max(0.05, round(conf - 0.05, 2))
                print(f"[INFO] Confidence: {conf:.2f}")
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:  # Window closed with the X button
                break
    except KeyboardInterrupt:  # Ctrl+C in the terminal
        print("[INFO] Stopped by user.")
    finally:
        cap.release()  # Free the camera
        cv2.destroyAllWindows()  # Close the window

    print("[INFO] Done.")  # Finished
    return 0


if __name__ == "__main__":
    sys.exit(main())  # Run the app and return its exit code
