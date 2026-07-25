# Nicolette Face-inator

Webcam face matching and blending — make a face, get Nicolette'd.

Two modes:

1. **`main.py`** — labeled emotion folders → meme popup  
2. **`face_blend.py`** — drop unlabeled face photos → live similarity match → blend that photo onto your face

## Setup (one time)

```bash
cd "/Users/jasoncharwin/Personal Code Projects/Computer Vision/nicolette-face-inator"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python make_placeholder_memes.py
```

## Mode A — emotion memes

```bash
source .venv/bin/activate
python main.py
```

Two windows: **You** (webcam) and **Meme**.  
Keys: `q` quit · `r` random meme for the same emotion

Drop images into:

```
memes/happy/
memes/sad/
memes/angry/
memes/surprised/
memes/tongue_out/
memes/neutral/
```

Supports `.png`, `.jpg`, `.jpeg`, `.webp`.

| Face-ish cue | Expression |
|---|---|
| Tongue out | tongue_out |
| Smile | happy |
| Open jaw + wide eyes | surprised |
| Brow down + frown | angry |
| Frown / inner brows up | sad |
| Otherwise | neutral |

## Mode B — unlabeled face blend (no labeling)

1. Drop any face photos into `refs/` (no folders, no names required)
2. Run:

```bash
source .venv/bin/activate
python face_blend.py
```

When your expression is similar enough to a ref, that image is warped onto your face and blended.

Keys:

| Key | Action |
|-----|--------|
| `q` | quit |
| `+` / `-` | harder / easier to trigger a match |
| `[` / `]` | weaker / stronger blend |
| `b` | toggle blend on/off |
| `s` | print similarity scores for every ref |

Tip: clear face photos work best (one face, front-facing, good light).
