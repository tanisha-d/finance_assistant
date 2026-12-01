"""
The answer model: an open-weight chat model hosted by Groq, which has a free,
rate-limited tier. Groq speaks the OpenAI API, so LangChain's ChatOpenAI is
pointed at it. This is the only module that knows who serves the model, so
changing provider means changing it and nothing else.

Needs GROQ_API_KEY (in the environment or in .env, which is gitignored), from
https://console.groq.com/keys. Override the model with ANSWER_MODEL.
"""

from __future__ import annotations

import os

from rag.config import ANSWER_BASE_URL, ANSWER_MAX_TOKENS, ANSWER_MODEL, ROOT


class MissingApiKey(RuntimeError):
    pass


def get_chat_model(model: str | None = None):
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise MissingApiKey("GROQ_API_KEY is not set. Add the line GROQ_API_KEY=<your key> to .env in the project "
                            "folder (see README), or use --dry-run to see the prompt without calling a model.")

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model or os.environ.get("ANSWER_MODEL") or ANSWER_MODEL,
        api_key=key, base_url=ANSWER_BASE_URL, max_tokens=ANSWER_MAX_TOKENS, temperature=0,
        timeout=120, max_retries=4,          # retries back off when the free tier's rate limit is hit
    )
