# Expression Memes

Webcam reads your face → guesses an emotion → pops up a matching meme.

## Setup (one time)

```bash
cd "/Users/jasoncharwin/Personal Code Projects/Computer Vision/Untitled"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python make_placeholder_memes.py
```

## Run

```bash
source .venv/bin/activate
python main.py
```

Two windows open:
- **You** — your webcam (mirrored)
- **Meme** — image for your current expression

Keys: `q` quit · `r` random new meme for the same emotion

## Add your own memes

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

Give the app one (or more) images per expression folder — when your face is close to that expression, it shows that image.

## Expressions it looks for

| Face-ish cue | Expression |
|---|---|
| Tongue out | tongue_out |
| Smile | happy |
| Open jaw + wide eyes | surprised |
| Brow down + frown | angry |
| Frown / inner brows up | sad |
| Otherwise | neutral |

It's intentionally simple (blendshapes, not a big ML model), so lighting and big exaggerated faces work best.
