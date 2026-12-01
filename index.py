"""Entry point for serverless platforms (e.g. Vercel) that look for an `app` object at the project root."""

from app.api import app

__all__ = ["app"]
