"""
Nicolette Face-inator — webcam face → emotion → meme popup

How it works (simple version):
1. Open your webcam
2. MediaPipe estimates facial "blendshapes" (smile, frown, open jaw, etc.)
3. We map those scores to an expression: happy / sad / angry / surprised / tongue_out / neutral
4. When the expression stays stable for a moment, a meme window pops up

Controls:
  q  — quit
  r  — pick a random meme for the current emotion
"""

from __future__ import annotations

import random
import ssl
import urllib.request
from pathlib import Path

import certifi
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------------------------------------------------------------------
# Paths / settings you might tweak
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
MEMES_DIR = ROOT / "memes"
MODEL_PATH = ROOT / "models" / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

# How many frames in a row must agree before we switch the meme
STABLE_FRAMES_NEEDED = 12

# Webcam index (0 is usually the built-in camera)
CAMERA_INDEX = 0

EMOTIONS = ("happy", "sad", "angry", "surprised", "tongue_out", "neutral")


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------
def download_model_if_needed() -> None:
    """Download the MediaPipe face model once (about 3–4 MB)."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading face model (one-time)...")
    # macOS Python often needs certifi for HTTPS
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(MODEL_URL, context=context) as response:
        MODEL_PATH.write_bytes(response.read())
    print(f"Saved to {MODEL_PATH}")


def load_memes() -> dict[str, list[Path]]:
    """Find all image files under memes/<emotion>/."""
    memes: dict[str, list[Path]] = {e: [] for e in EMOTIONS}
    for emotion in EMOTIONS:
        folder = MEMES_DIR / emotion
        if not folder.exists():
            continue
        for path in folder.iterdir():
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
                memes[emotion].append(path)
    return memes


def make_landmarker() -> vision.FaceLandmarker:
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def blendshape_map(blendshapes) -> dict[str, float]:
    """Turn MediaPipe's list into a name → score dictionary."""
    return {b.category_name: b.score for b in blendshapes}


def emotion_from_blendshapes(scores: dict[str, float]) -> str:
    """
    Rough expression guess from facial muscle scores.
    Not perfect — good enough for a fun meme project.
    """
    tongue = scores.get("tongueOut", 0.0)
    smile = (
        scores.get("mouthSmileLeft", 0.0) + scores.get("mouthSmileRight", 0.0)
    ) / 2
    frown = (
        scores.get("mouthFrownLeft", 0.0) + scores.get("mouthFrownRight", 0.0)
    ) / 2
    jaw_open = scores.get("jawOpen", 0.0)
    brow_down = (
        scores.get("browDownLeft", 0.0) + scores.get("browDownRight", 0.0)
    ) / 2
    eye_wide = (
        scores.get("eyeWideLeft", 0.0) + scores.get("eyeWideRight", 0.0)
    ) / 2

    # Order matters: check strong / unique expressions first
    if tongue > 0.35:
        return "tongue_out"
    if smile > 0.45:
        return "happy"
    if jaw_open > 0.35 and eye_wide > 0.2:
        return "surprised"
    if brow_down > 0.4 and frown > 0.15:
        return "angry"
    if frown > 0.35 or (scores.get("browInnerUp", 0.0) > 0.45 and smile < 0.15):
        return "sad"
    return "neutral"


def pick_meme(memes: dict[str, list[Path]], emotion: str) -> Path | None:
    choices = memes.get(emotion) or []
    if not choices:
        return None
    return random.choice(choices)


def load_meme_bgr(path: Path, size: tuple[int, int] = (640, 480)) -> np.ndarray:
    """Load a meme image for OpenCV (BGR color order)."""
    img = cv2.imread(str(path))
    if img is None:
        # Fallback gray box if the file is broken
        img = np.full((size[1], size[0], 3), 80, dtype=np.uint8)
        cv2.putText(
            img,
            "Could not load meme",
            (40, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )
        return img
    return cv2.resize(img, size)


def draw_label(frame: np.ndarray, text: str) -> None:
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(
        frame,
        text,
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main() -> None:
    download_model_if_needed()
    memes = load_memes()

    missing = [e for e in EMOTIONS if not memes[e]]
    if missing:
        print("Missing memes for:", ", ".join(missing))
        print("Run:  python make_placeholder_memes.py")
        return

    landmarker = make_landmarker()
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Could not open webcam. Is another app using it?")
        return

    print("Camera on. Make faces! Press q to quit, r for a new random meme.")

    current_emotion = "neutral"
    candidate_emotion = "neutral"
    stable_count = 0
    meme_path = pick_meme(memes, current_emotion)
    meme_img = load_meme_bgr(meme_path) if meme_path else None
    frame_timestamp_ms = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lost camera frame.")
            break

        # Flip so it feels like a mirror
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
        frame_timestamp_ms += 33  # ~30 fps clock for MediaPipe

        detected = "no face"
        if result.face_blendshapes:
            scores = blendshape_map(result.face_blendshapes[0])
            guessed = emotion_from_blendshapes(scores)
            detected = guessed

            # Debounce: only change meme after the same emotion for a bit
            if guessed == candidate_emotion:
                stable_count += 1
            else:
                candidate_emotion = guessed
                stable_count = 1

            if (
                stable_count >= STABLE_FRAMES_NEEDED
                and guessed != current_emotion
            ):
                current_emotion = guessed
                meme_path = pick_meme(memes, current_emotion)
                if meme_path:
                    meme_img = load_meme_bgr(meme_path)
                    print(f"→ {current_emotion}: {meme_path.name}")

        draw_label(frame, f"emotion: {detected}   (stable: {current_emotion})")

        cv2.imshow("Nicolette Face-inator — You", frame)
        if meme_img is not None:
            captioned = meme_img.copy()
            draw_label(captioned, f"meme: {current_emotion}")
            cv2.imshow("Nicolette Face-inator — Meme", captioned)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r") and meme_img is not None:
            meme_path = pick_meme(memes, current_emotion)
            if meme_path:
                meme_img = load_meme_bgr(meme_path)
                print(f"↻ random {current_emotion}: {meme_path.name}")

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
