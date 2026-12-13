"""Thin, defensive wrapper around the Gemini API. The key is never logged, echoed or written to disk."""
from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_MODEL = "gemini-3.5-flash-lite"
# Tried in order if the chosen model has been retired or is unavailable to this key (model names change over time).
FALLBACKS = ["gemini-3.5-flash", "gemini-3.1-flash-lite"]
SYSTEM = (
    "You are the assistant inside 'CSAT Risk Desk', a capstone project built by Deep Rushil on a historical Flipkart customer-support dataset. "
    "Use the PROJECT BRIEF for anything about this project, its data, findings, model or author. "
    "For general questions (what Flipkart or CSAT is, how e-commerce support works, what a metric means) answer from your own general knowledge in 2-4 sentences. "
    "When asked WHY something happens, separate what the data shows from plausible explanations the data cannot confirm, and label the latter as likely or possible. "
    "Never invent statistics about this project; if the brief lacks a project-specific number, say so. "
    "Be short, warm and plain-spoken. Do not claim any affiliation with Flipkart."
)


def resolve_key(secrets) -> tuple[str, str]:
    """Return (key, source). The key comes only from the server: Streamlit secrets first, then the environment."""
    try:
        k = secrets.get("GEMINI_API_KEY", "")
        if k:
            return k, "secrets"
    except Exception:
        pass
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"], "environment"
    return "", "none"


def resolve_model(secrets) -> str:
    try:
        return secrets.get("GEMINI_MODEL", "") or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    except Exception:
        return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)


def _unavailable(msg: str) -> bool:
    low = msg.lower()
    return "404" in low or "not_found" in low or "not found" in low or "no longer available" in low


def generate(prompt: str, key: str, model: str = DEFAULT_MODEL) -> tuple[str, str | None]:
    """Return (text, error). Exactly one of them is non-empty. Falls back to another model if the first is retired."""
    if not key:
        return "", "No Gemini API key configured."
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return "", "The google-genai package is not installed."
    last = ""
    for name in [model] + [m for m in FALLBACKS if m != model]:
        try:
            client = genai.Client(api_key=key)
            resp = client.models.generate_content(
                model=name, contents=prompt,
                config=types.GenerateContentConfig(system_instruction=SYSTEM, max_output_tokens=2048))
            text = (resp.text or "").strip()
            return (text, None) if text else ("", "Gemini returned an empty answer. Try rephrasing.")
        except Exception as exc:
            msg = str(exc).replace(key, "***")
            low = msg.lower()
            if _unavailable(msg):
                last = msg
                continue                                   # try the next model
            if "api key" in low or "permission" in low or "401" in low or "403" in low:
                return "", "Gemini rejected the key. Check that it is valid and has the Gemini API enabled."
            if "429" in low or "quota" in low or "rate" in low:
                return "", "Gemini rate limit reached. Wait a minute and try again."
            return "", f"Gemini request failed: {msg[:200]}"
    return "", f"No available Gemini model worked. Set GEMINI_MODEL in secrets. Last error: {last[:160]}"



# ---------------------------------------------------------------------------------------------- providers
@dataclass
class Provider:
    name: str            # "azure-openai" or "gemini"
    key: str
    model: str           # Azure: the deployment name
    endpoint: str = ""
    api_version: str = ""

    @property
    def label(self) -> str:
        return "Azure OpenAI" if self.name == "azure-openai" else "Google Gemini"


def _setting(secrets, name: str) -> str:
    try:
        v = secrets.get(name, "")
        if v:
            return str(v)
    except Exception:
        pass
    return os.environ.get(name, "")


def resolve_provider(secrets) -> Provider | None:
    """Azure OpenAI is used when its three settings exist; otherwise Gemini; otherwise None (AI features switched off)."""
    ep, k, dep = (_setting(secrets, n) for n in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"))
    if ep and k and dep:
        return Provider("azure-openai", k, dep, ep.rstrip("/"), _setting(secrets, "AZURE_OPENAI_API_VERSION") or "2024-10-21")
    key, _ = resolve_key(secrets)
    return Provider("gemini", key, resolve_model(secrets)) if key else None


def generate_text(p: Provider, prompt: str) -> tuple[str, str | None]:
    """Return (text, error) using whichever provider is configured."""
    return _azure_generate(p, prompt) if p.name == "azure-openai" else generate(prompt, p.key, p.model)


def _azure_generate(p: Provider, prompt: str) -> tuple[str, str | None]:
    try:
        from openai import AzureOpenAI
    except ImportError:
        return "", "The openai package is not installed."
    try:
        client = AzureOpenAI(azure_endpoint=p.endpoint, api_key=p.key, api_version=p.api_version)
        resp = client.chat.completions.create(model=p.model, max_completion_tokens=1500,
                                              messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
        text = (resp.choices[0].message.content or "").strip()
        return (text, None) if text else ("", "The model returned an empty answer. Try rephrasing.")
    except Exception as exc:
        msg = str(exc).replace(p.key, "***")
        low = msg.lower()
        if "401" in low or "403" in low or "access denied" in low or "invalid" in low and "key" in low:
            return "", "Azure OpenAI rejected the credentials. Check the endpoint and key."
        if "deploymentnotfound" in low or "404" in low:
            return "", "Azure OpenAI could not find that deployment. Check the deployment name."
        if "429" in low or "rate" in low or "quota" in low:
            return "", "Azure OpenAI rate limit reached. Wait a minute and try again."
        return "", f"Azure OpenAI request failed: {msg[:200]}"
