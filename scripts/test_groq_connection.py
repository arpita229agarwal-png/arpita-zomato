"""Check that the Groq API key in the project-root .env works.

Run from the project root:  python scripts/test_groq_connection.py
Sends one tiny request. Never prints the key.
"""

import sys
import time
from pathlib import Path

import httpx
from dotenv import dotenv_values
from groq import Groq, APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def main() -> int:
    env = dotenv_values(ENV_PATH)
    key = env.get("GROQ_API_KEY") or env.get("LLM_API_KEY")
    model = env.get("LLM_MODEL") or "llama-3.3-70b-versatile"
    if not key:
        print(f"No GROQ_API_KEY or LLM_API_KEY found in {ENV_PATH}")
        return 1

    # Force IPv4: on this network IPv6 to api.groq.com times out, adding ~20 s per new connection.
    http_client = httpx.Client(transport=httpx.HTTPTransport(local_address="0.0.0.0"))
    client = Groq(api_key=key, timeout=30, http_client=http_client)
    print(f"Model: {model}")
    start = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with exactly: pong"}],
            max_tokens=200,
            temperature=0,
        )
    except AuthenticationError:
        print("FAILED: the API key was rejected (401). Check that it was copied correctly.")
        return 1
    except RateLimitError:
        print("FAILED: rate limited (429). The key works, but try again shortly.")
        return 1
    except APIConnectionError as e:
        print(f"FAILED: could not reach Groq ({e.__class__.__name__}). Check the network.")
        return 1
    except APIStatusError as e:
        print(f"FAILED: HTTP {e.status_code}: {e.message}")
        return 1

    elapsed = time.perf_counter() - start
    choice = resp.choices[0]
    print(f"OK in {elapsed:.2f}s")
    print(f"Reply: {(choice.message.content or '').strip()!r}  (finish_reason={choice.finish_reason})")
    if resp.usage:
        print(f"Tokens: prompt={resp.usage.prompt_tokens}, completion={resp.usage.completion_tokens}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
