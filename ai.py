"""Thin, defensive wrapper around the Gemini API. The key is never logged, echoed or written to disk."""
from __future__ import annotations

import os

DEFAULT_MODEL = "gemini-2.5-flash"
SYSTEM = ("You are a support-operations analyst helping a Flipkart customer-support team. Use only the facts you are given. "
          "If the facts do not cover a question, say so. Be concrete, brief and warm. Never invent statistics.")


def resolve_key(secrets, user_key: str = "") -> tuple[str, str]:
    """Return (key, source). Order: Streamlit secrets -> environment -> key typed in this session."""
    try:
        k = secrets.get("GEMINI_API_KEY", "")
        if k:
            return k, "secrets"
    except Exception:
        pass
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"], "environment"
    return (user_key.strip(), "session") if user_key.strip() else ("", "none")


def resolve_model(secrets) -> str:
    try:
        return secrets.get("GEMINI_MODEL", "") or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    except Exception:
        return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)


def generate(prompt: str, key: str, model: str = DEFAULT_MODEL) -> tuple[str, str | None]:
    """Return (text, error). Exactly one of them is non-empty."""
    if not key:
        return "", "No Gemini API key configured."
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return "", "The google-genai package is not installed."
    try:
        client = genai.Client(api_key=key)
        resp = client.models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.4, max_output_tokens=900))
        text = (resp.text or "").strip()
        return (text, None) if text else ("", "Gemini returned an empty answer. Try rephrasing.")
    except Exception as exc:
        msg = str(exc).replace(key, "***")
        low = msg.lower()
        if "api key" in low or "permission" in low or "401" in low or "403" in low:
            return "", "Gemini rejected the key. Check that it is valid and has the Gemini API enabled."
        if "429" in low or "quota" in low or "rate" in low:
            return "", "Gemini rate limit reached. Wait a minute and try again."
        return "", f"Gemini request failed: {msg[:200]}"
