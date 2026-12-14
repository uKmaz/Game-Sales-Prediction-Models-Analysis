"""Vercel entry point: every request is routed here (see vercel.json) and served by the Flask app in web/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "web"))

from app import app  # noqa: E402  (Vercel looks for the WSGI variable named "app")
