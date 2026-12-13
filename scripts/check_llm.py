"""Phase 0 exit check: confirm the Groq API key works.

Run:  python -m scripts.check_llm
Sends one tiny request using the settings in .env. Never prints the key.
"""

import sys
import time

import httpx
from groq import APIConnectionError, APIStatusError, AuthenticationError, Groq, RateLimitError

from app.config import get_settings


def main() -> int:
    settings = get_settings()
    if settings.groq_api_key is None:
        print("FAIL: no GROQ_API_KEY in .env (see .env.example).")
        return 1

    http_client = None
    if settings.llm_force_ipv4:
        http_client = httpx.Client(transport=httpx.HTTPTransport(local_address="0.0.0.0"))
    client = Groq(
        api_key=settings.groq_api_key.get_secret_value(),
        timeout=settings.llm_timeout_s,
        http_client=http_client,
    )

    print(f"Model: {settings.llm_model}  (IPv4 only: {settings.llm_force_ipv4})")
    start = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": "Reply with exactly: pong"}],
            max_tokens=200,
            temperature=0,
        )
    except AuthenticationError:
        print("FAIL: the API key was rejected (401). Check GROQ_API_KEY in .env.")
        return 1
    except RateLimitError:
        print("FAIL: rate limited (429). The key works; try again shortly.")
        return 1
    except APIConnectionError as e:
        print(f"FAIL: could not reach Groq ({e.__class__.__name__}). Check the network.")
        return 1
    except APIStatusError as e:
        print(f"FAIL: HTTP {e.status_code}: {e.message}")
        return 1

    elapsed = time.perf_counter() - start
    choice = resp.choices[0]
    print(f"OK in {elapsed:.2f}s")
    print(f"Reply: {(choice.message.content or '').strip()!r}  (finish_reason={choice.finish_reason})")
    if resp.usage:
        print(f"Tokens: prompt={resp.usage.prompt_tokens}, completion={resp.usage.completion_tokens}")
    if elapsed > 15 and not settings.llm_force_ipv4:
        print("Hint: slow connection. Try LLM_FORCE_IPV4=true in .env.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
