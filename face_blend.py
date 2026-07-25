"""
Nicolette Face-inator — face similarity blend (no labels needed).

1. Drop any face photos into refs/ (memes, selfies, whatever)
2. Run this script
3. When your live expression is similar enough to a ref photo,
   that photo is warped onto your face and blended in

Controls:
  q      quit
  + / -  raise / lower similarity threshold
  [ / ]  weaker / stronger blend
  b      toggle blend on/off
  s      print current scores for all refs
"""

from __future__ import annotations

import ssl
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import certifi
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------------------------------------------------------------------
# Settings you can tweak
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
REFS_DIR = ROOT / "refs"
MODEL_PATH = ROOT / "models" / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

CAMERA_INDEX = 0

# How similar your face must be (0–1). Lower = triggers easier.
DEFAULT_THRESHOLD = 0.72

# How hard to blend the matched photo onto you (0–1)
DEFAULT_BLEND = 0.65

# Smooth who the "active match" is so it doesn't flicker
STABLE_FRAMES_NEEDED = 8

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


# ---------------------------------------------------------------------------
# Model / IO
# ---------------------------------------------------------------------------
def download_model_if_needed() -> None:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading face model (one-time)...")
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(MODEL_URL, context=context) as response:
        MODEL_PATH.write_bytes(response.read())
    print(f"Saved to {MODEL_PATH}")


def make_landmarker(mode: vision.RunningMode) -> vision.FaceLandmarker:
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mode,
        num_faces=1,
        output_face_blendshapes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def list_ref_images() -> list[Path]:
    if not REFS_DIR.exists():
        REFS_DIR.mkdir(parents=True, exist_ok=True)
        return []
    return sorted(
        p
        for p in REFS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


# ---------------------------------------------------------------------------
# Face features
# ---------------------------------------------------------------------------
def blendshape_vector(blendshapes) -> np.ndarray:
    """Fixed-order vector so we can compare any two faces' expressions."""
    pairs = sorted((b.category_name, float(b.score)) for b in blendshapes)
    return np.array([score for _, score in pairs], dtype=np.float32)


def landmarks_px(face_landmarks, width: int, height: int) -> np.ndarray:
    pts = np.array(
        [[lm.x * width, lm.y * height] for lm in face_landmarks],
        dtype=np.float32,
    )
    return pts


def expression_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of blendshape vectors (1 = same expression)."""
    if a.shape != b.shape or a.size == 0:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


@dataclass
class RefFace:
    path: Path
    image_bgr: np.ndarray
    landmarks: np.ndarray
    expression: np.ndarray


def index_refs(landmarker: vision.FaceLandmarker) -> list[RefFace]:
    refs: list[RefFace] = []
    for path in list_ref_images():
        image = cv2.imread(str(path))
        if image is None:
            print(f"  skip (unreadable): {path.name}")
            continue
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)
        if not result.face_landmarks or not result.face_blendshapes:
            print(f"  skip (no face): {path.name}")
            continue
        h, w = image.shape[:2]
        refs.append(
            RefFace(
                path=path,
                image_bgr=image,
                landmarks=landmarks_px(result.face_landmarks[0], w, h),
                expression=blendshape_vector(result.face_blendshapes[0]),
            )
        )
        print(f"  indexed: {path.name}")
    return refs


# ---------------------------------------------------------------------------
# Warp + blend (Delaunay triangle morph)
# ---------------------------------------------------------------------------
def _rect_contains(rect: tuple[int, int, int, int], point: tuple[float, float]) -> bool:
    x, y, w, h = rect
    return x <= point[0] < x + w and y <= point[1] < y + h


def triangles_for(points: np.ndarray, width: int, height: int) -> list[tuple[int, int, int]]:
    """Build a triangle mesh; each triple is indices into `points`."""
    rect = (0, 0, width, height)
    subdiv = cv2.Subdiv2D(rect)
    for x, y in points:
        px = float(np.clip(x, 1, width - 2))
        py = float(np.clip(y, 1, height - 2))
        try:
            subdiv.insert((px, py))
        except cv2.error:
            continue

    tris: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for t in subdiv.getTriangleList():
        tri_pts = [(t[0], t[1]), (t[2], t[3]), (t[4], t[5])]
        if not all(_rect_contains(rect, p) for p in tri_pts):
            continue
        ids: list[int] = []
        for p in tri_pts:
            dists = np.sum((points - np.array(p, dtype=np.float32)) ** 2, axis=1)
            ids.append(int(np.argmin(dists)))
        key = tuple(sorted(ids))
        if len(set(ids)) == 3 and key not in seen:
            seen.add(key)  # type: ignore[arg-type]
            tris.append((ids[0], ids[1], ids[2]))
    return tris


def warp_triangle(
    src: np.ndarray,
    dst: np.ndarray,
    t_src: np.ndarray,
    t_dst: np.ndarray,
) -> None:
    r1 = cv2.boundingRect(t_src.astype(np.float32))
    r2 = cv2.boundingRect(t_dst.astype(np.float32))
    if r1[2] <= 0 or r1[3] <= 0 or r2[2] <= 0 or r2[3] <= 0:
        return

    t1_rect = np.float32([[p[0] - r1[0], p[1] - r1[1]] for p in t_src])
    t2_rect = np.float32([[p[0] - r2[0], p[1] - r2[1]] for p in t_dst])
    mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(t2_rect), (1.0, 1.0, 1.0), 16, 0)

    img1_rect = src[r1[1] : r1[1] + r1[3], r1[0] : r1[0] + r1[2]]
    if img1_rect.size == 0:
        return
    warp = cv2.getAffineTransform(t1_rect, t2_rect)
    warped = cv2.warpAffine(
        img1_rect,
        warp,
        (r2[2], r2[3]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    dst_slice = dst[r2[1] : r2[1] + r2[3], r2[0] : r2[0] + r2[2]]
    if dst_slice.shape[:2] != mask.shape[:2]:
        return
    dst_slice[:] = dst_slice * (1 - mask) + warped * mask


def warp_ref_to_live(
    ref_img: np.ndarray,
    ref_pts: np.ndarray,
    live_pts: np.ndarray,
    live_shape: tuple[int, int],
) -> np.ndarray:
    """Morph the reference photo onto the live face geometry."""
    h, w = live_shape
    n = min(len(ref_pts), len(live_pts))
    # Subsample for speed; same indices on both faces keep the mesh aligned
    idx = np.arange(0, n, 4)
    src_pts = ref_pts[idx].copy()
    dst_pts = live_pts[idx].copy()
    dst_pts[:, 0] = np.clip(dst_pts[:, 0], 1, w - 2)
    dst_pts[:, 1] = np.clip(dst_pts[:, 1], 1, h - 2)

    output = np.zeros((h, w, 3), dtype=np.float32)
    tris = triangles_for(dst_pts, w, h)
    src_f = ref_img.astype(np.float32)
    for i, j, k in tris:
        warp_triangle(
            src_f,
            output,
            src_pts[[i, j, k]],
            dst_pts[[i, j, k]],
        )
    return output


def face_mask(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    hull = cv2.convexHull(points.astype(np.float32))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.int32(hull), 255)
    # Soft edges so the blend doesn't look stamped on
    mask = cv2.GaussianBlur(mask, (15, 15), 0)
    return mask


def blend_onto_live(
    live_bgr: np.ndarray,
    warped_ref: np.ndarray,
    live_pts: np.ndarray,
    amount: float,
) -> np.ndarray:
    h, w = live_bgr.shape[:2]
    mask = face_mask(live_pts, (h, w)).astype(np.float32) / 255.0
    mask = mask * float(np.clip(amount, 0.0, 1.0))
    mask3 = mask[..., None]
    live_f = live_bgr.astype(np.float32)
    out = live_f * (1.0 - mask3) + warped_ref * mask3
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_label(frame: np.ndarray, text: str) -> None:
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 54), (0, 0, 0), -1)
    cv2.putText(
        frame,
        text,
        (12, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    download_model_if_needed()
    REFS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading faces from {REFS_DIR} ...")
    image_landmarker = make_landmarker(vision.RunningMode.IMAGE)
    refs = index_refs(image_landmarker)
    image_landmarker.close()

    if not refs:
        print("\nNo usable faces found.")
        print(f"Drop photos into: {REFS_DIR}")
        print("Then run:  python face_blend.py")
        return

    print(f"Ready with {len(refs)} reference face(s).\n")

    video_landmarker = make_landmarker(vision.RunningMode.VIDEO)
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Could not open webcam. Is another app using it?")
        return

    threshold = DEFAULT_THRESHOLD
    blend_amount = DEFAULT_BLEND
    blend_enabled = True
    frame_ts = 0
    active_idx: int | None = None
    candidate_idx: int | None = None
    stable_count = 0

    print("Camera on.")
    print("Make faces that look like your refs. Press q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        display = frame.copy()
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = video_landmarker.detect_for_video(mp_image, frame_ts)
        frame_ts += 33

        status = "no face"
        match_panel = None

        if result.face_landmarks and result.face_blendshapes:
            live_expr = blendshape_vector(result.face_blendshapes[0])
            live_pts = landmarks_px(result.face_landmarks[0], w, h)

            scores = [
                (i, expression_similarity(live_expr, ref.expression))
                for i, ref in enumerate(refs)
            ]
            scores.sort(key=lambda t: t[1], reverse=True)
            best_i, best_score = scores[0]

            status = f"best={refs[best_i].path.name[:18]} {best_score:.2f}"

            # Debounce the winning match
            if best_score >= threshold:
                if best_i == candidate_idx:
                    stable_count += 1
                else:
                    candidate_idx = best_i
                    stable_count = 1
                if stable_count >= STABLE_FRAMES_NEEDED:
                    active_idx = best_i
            else:
                candidate_idx = None
                stable_count = 0
                # Fade back to plain webcam if nothing matches
                if active_idx is not None and best_score < threshold - 0.05:
                    active_idx = None

            if blend_enabled and active_idx is not None:
                ref = refs[active_idx]
                warped = warp_ref_to_live(
                    ref.image_bgr, ref.landmarks, live_pts, (h, w)
                )
                display = blend_onto_live(frame, warped, live_pts, blend_amount)
                status = (
                    f"MATCH {ref.path.name[:16]} "
                    f"sim={best_score:.2f} blend={blend_amount:.2f}"
                )
                match_panel = cv2.resize(ref.image_bgr, (320, 240))

        draw_label(
            display,
            f"{status} | thr={threshold:.2f}  (+/- thr  [/] blend  b toggle)",
        )
        cv2.imshow("Nicolette Face-inator", display)
        if match_panel is not None:
            draw_label(match_panel, "matched ref")
            cv2.imshow("Matched Ref", match_panel)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in (ord("+"), ord("=")):
            threshold = min(0.95, threshold + 0.02)
            print(f"threshold → {threshold:.2f}")
        if key == ord("-"):
            threshold = max(0.40, threshold - 0.02)
            print(f"threshold → {threshold:.2f}")
        if key == ord("]"):
            blend_amount = min(1.0, blend_amount + 0.05)
            print(f"blend → {blend_amount:.2f}")
        if key == ord("["):
            blend_amount = max(0.1, blend_amount - 0.05)
            print(f"blend → {blend_amount:.2f}")
        if key == ord("b"):
            blend_enabled = not blend_enabled
            print(f"blend enabled → {blend_enabled}")
        if key == ord("s") and result.face_blendshapes:
            live_expr = blendshape_vector(result.face_blendshapes[0])
            print("--- scores ---")
            for ref in refs:
                sim = expression_similarity(live_expr, ref.expression)
                print(f"  {sim:.3f}  {ref.path.name}")

    cap.release()
    cv2.destroyAllWindows()
    video_landmarker.close()


if __name__ == "__main__":
    main()
