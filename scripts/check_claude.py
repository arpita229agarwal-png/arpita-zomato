"""Phase 0 exit check: confirm Claude API credentials work.

Run:  python -m scripts.check_claude
"""

import sys

import anthropic

from app.config import get_settings


def main() -> int:
    settings = get_settings()
    client = anthropic.Anthropic(timeout=settings.llm_timeout_s)

    try:
        response = client.beta.messages.create(
            model=settings.llm_model,
            max_tokens=1024,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": "Reply with exactly: ready"}],
        )
    except anthropic.AuthenticationError:
        print("FAIL: credentials rejected. Run `ant auth login` or set ANTHROPIC_API_KEY in .env.")
        return 1
    except anthropic.APIConnectionError as e:
        print(f"FAIL: could not reach the Claude API ({e}).")
        return 1
    except anthropic.APIStatusError as e:
        print(f"FAIL: API error {e.status_code}: {e.message}")
        return 1
    except TypeError as e:
        # Raised if no credentials could be resolved at all.
        print(f"FAIL: no Anthropic credentials found ({e}).")
        return 1

    if response.stop_reason == "refusal":
        print("FAIL: request was refused.")
        return 1

    text = "".join(b.text for b in response.content if b.type == "text").strip()
    print(f"OK: model={response.model} reply={text!r} "
          f"tokens in/out={response.usage.input_tokens}/{response.usage.output_tokens}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
