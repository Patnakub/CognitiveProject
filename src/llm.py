from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "llm"
load_dotenv(ROOT / ".env")

BACKENDS = {
    "typhoon": {
        "base_url": "https://api.opentyphoon.ai/v1",
        "key_env": "TYPHOON_API_KEY",
        "model_env": "TYPHOON_MODEL",
        "default_model": "typhoon-v2.5-30b-a3b-instruct",
        "supports_temperature": True,
    },
    "openai": {
        "base_url": None,
        "key_env": "OPENAI_API_KEY",
        "model_env": "OPENAI_MODEL",
        "default_model": "gpt-5-mini",
        "supports_temperature": False,
    },
}


class LLM:
    def __init__(self, backend: str | None = None, model: str | None = None,
                 max_tokens: int = 512, use_cache: bool = True):
        self.backend = backend or os.getenv("LLM_BACKEND", "typhoon")
        cfg = BACKENDS[self.backend]
        self.cfg = cfg
        self.model = model or os.getenv(cfg["model_env"]) or cfg["default_model"]
        self.max_tokens = max_tokens
        self.use_cache = use_cache
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI
            key = os.getenv(self.cfg["key_env"])
            if not key:
                raise RuntimeError(f"{self.cfg['key_env']} is not set in .env")
            kwargs = {"api_key": key}
            if self.cfg["base_url"]:
                kwargs["base_url"] = self.cfg["base_url"]
            self._client = OpenAI(**kwargs)
        return self._client

    def _params(self, messages):
        p = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        if self.cfg["supports_temperature"]:
            p["temperature"] = 0
        return p

    @staticmethod
    def _key(params) -> str:
        blob = json.dumps(params, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @retry(wait=wait_exponential(multiplier=2, min=2, max=60), stop=stop_after_attempt(8),
           retry=retry_if_exception_type(Exception), reraise=True)
    def _call(self, params):
        resp = self.client.chat.completions.create(**params)
        return resp.choices[0].message.content or ""

    def chat(self, messages: list[dict], tag: str = "") -> str:
        params = self._params(messages)
        key = self._key(params)
        path = CACHE_DIR / f"{key}.json"
        if self.use_cache and path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["response"]
        text = self._call(params)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "backend": self.backend, "model": self.model, "params": params,
            "response": text, "tag": tag,
            "timestamp": _dt.datetime.now().astimezone().isoformat(),
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        return text
