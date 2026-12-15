"""
uno_vision.py — read Uno cards from an image or a Reachy camera frame
=====================================================================
Step 1 of the Uno project: can a vision model reliably read the cards?

Usage:
  # From a photo (no robot needed) — try this first
  python uno_vision.py photo.jpg --mode hand
  python uno_vision.py photo.jpg --mode pile

  # From Reachy's camera (daemon must be running)
  python uno_vision.py --robot --mode hand

Backends (pick with --backend, or it auto-selects from env vars in .env):
  hf        HF_API_TOKEN      free tier, Qwen2.5-VL via HF Inference Providers
  gemini    GEMINI_API_KEY    free tier (Google AI Studio key)
  anthropic ANTHROPIC_API_KEY Claude, billed per use (not covered by a Claude subscription)
"""

import argparse
import base64
import json
import logging
import os
import re
import sys

import requests
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("uno_vision")

HF_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
GEMINI_MODEL = "gemini-2.0-flash"
ANTHROPIC_MODEL = "claude-sonnet-5-5"

CARD_FORMAT = (
    'Write each card as "<color> <value>". Colors: red, yellow, green, blue, wild. '
    "Values: 0-9, skip, reverse, draw2, wild, wild_draw4 (wild cards use color \"wild\")."
)

PROMPTS = {
    "hand": (
        "This image shows Uno cards held up by a player. List every card you can "
        f"clearly read. {CARD_FORMAT} "
        'Respond with ONLY JSON: {"cards": ["red 5", "blue skip"], "uncertain": ["anything you could not read confidently"]}'
    ),
    "pile": (
        "This image shows an Uno discard pile on a table. Identify the top (face-up, "
        f"fully visible) card. {CARD_FORMAT} "
        'Respond with ONLY JSON: {"top_card": "blue 3", "uncertain": []}'
    ),
}


# ── Image capture ─────────────────────────────────────────────────────────────

def load_image_file(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def grab_robot_frame(swap_rgb: bool = False) -> bytes:
    """Grab one frame from Reachy's camera and return JPEG bytes."""
    import cv2
    from reachy_mini import ReachyMini

    with ReachyMini() as mini:
        frame = mini.media.get_frame()  # numpy uint8 (h, w, 3)
    if frame is None:
        raise RuntimeError("Camera returned no frame — is the daemon running?")
    if swap_rgb:
        frame = frame[:, :, ::-1]
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


# ── Backends ──────────────────────────────────────────────────────────────────

def _ask_hf(image_b64: str, prompt: str) -> str:
    resp = requests.post(
        "https://router.huggingface.co/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['HF_API_TOKEN']}"},
        json={
            "model": HF_MODEL,
            "max_tokens": 400,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                {"type": "text", "text": prompt},
            ]}],
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _ask_gemini(image_b64: str, prompt: str) -> str:
    resp = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
        json={"contents": [{"parts": [
            {"inline_data": {"mime_type": "image/jpeg", "data": image_b64}},
            {"text": prompt},
        ]}]},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["candidates"][0]["content"]["parts"][0]["text"]


def _ask_anthropic(image_b64: str, prompt: str) -> str:
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01",
        },
        json={
            "model": ANTHROPIC_MODEL,
            "max_tokens": 400,
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}},
                {"type": "text", "text": prompt},
            ]}],
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["content"][0]["text"]


BACKENDS = {
    "hf": ("HF_API_TOKEN", _ask_hf),
    "gemini": ("GEMINI_API_KEY", _ask_gemini),
    "anthropic": ("ANTHROPIC_API_KEY", _ask_anthropic),
}


def pick_backend(name: str | None) -> str:
    if name:
        env_var, _ = BACKENDS[name]
        if not os.getenv(env_var):
            sys.exit(f"{env_var} is not set — add it to .env")
        return name
    for candidate, (env_var, _) in BACKENDS.items():  # free options first
        if os.getenv(env_var):
            return candidate
    sys.exit("No vision key found. Set HF_API_TOKEN or GEMINI_API_KEY in .env")


# ── Public API ────────────────────────────────────────────────────────────────

def parse_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates code fences/chatter)."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON in model reply: {text!r}")
    return json.loads(match.group(0))


def read_cards(image_bytes: bytes, mode: str = "hand", backend: str | None = None) -> dict:
    backend = pick_backend(backend)
    logger.info(f"Reading cards ({mode}) via {backend}...")
    image_b64 = base64.b64encode(image_bytes).decode()
    reply = BACKENDS[backend][1](image_b64, PROMPTS[mode])
    return parse_json(reply)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", help="path to a photo of Uno cards")
    ap.add_argument("--robot", action="store_true", help="grab a frame from Reachy's camera instead")
    ap.add_argument("--mode", choices=PROMPTS, default="hand")
    ap.add_argument("--backend", choices=BACKENDS)
    ap.add_argument("--swap-rgb", action="store_true", help="flip BGR/RGB if card colors look wrong")
    args = ap.parse_args()

    if args.robot:
        img = grab_robot_frame(args.swap_rgb)
        with open("last_frame.jpg", "wb") as f:  # keep it so you can see what Reachy saw
            f.write(img)
        logger.info("Saved camera frame to last_frame.jpg")
    elif args.image:
        img = load_image_file(args.image)
    else:
        ap.error("give an image path or --robot")

    print(json.dumps(read_cards(img, args.mode, args.backend), indent=2))
