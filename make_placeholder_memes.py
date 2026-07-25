"""
Creates simple placeholder meme images for each emotion.
Later you can replace these with real memes — just drop .jpg/.png files
into the matching folder under memes/.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Emotion name → background color (RGB)
EMOTIONS = {
    "happy": (255, 220, 50),
    "sad": (80, 120, 200),
    "angry": (200, 60, 60),
    "surprised": (180, 100, 255),
    "tongue_out": (255, 140, 180),
    "neutral": (160, 160, 160),
}

CAPTIONS = {
    "happy": "WHEN THE CODE\nACTUALLY WORKS",
    "sad": "WHEN IT'S A\nSEMICOLON",
    "angry": "WHEN PYTHON\nSAYS IndentationError",
    "surprised": "WAIT...\nTHAT WORKED?!",
    "tongue_out": "BLEP\nMODE ACTIVATED",
    "neutral": "STARING AT THE\nSCREEN AGAIN",
}


def main() -> None:
    root = Path(__file__).parent / "memes"
    for emotion, color in EMOTIONS.items():
        folder = root / emotion
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "placeholder.png"

        img = Image.new("RGB", (640, 480), color)
        draw = ImageDraw.Draw(img)

        # Big emotion label at top
        draw.text((40, 40), emotion.upper(), fill=(0, 0, 0))
        # Fake meme caption in the middle
        draw.multiline_text(
            (40, 180),
            CAPTIONS[emotion],
            fill=(0, 0, 0),
            spacing=12,
        )
        draw.text(
            (40, 420),
            "Replace this file with a real meme!",
            fill=(40, 40, 40),
        )

        img.save(path)
        print(f"Wrote {path}")

    print("\nDone. Swap in your own images anytime.")


if __name__ == "__main__":
    main()
