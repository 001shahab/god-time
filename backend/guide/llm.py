"""The one place that talks to the language model.

It uses only the standard library. The key is read from the environment on the
server and is never sent to the browser, logged or put in an error message.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

API_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_MODEL = "gpt-5.6-luna"
TIMEOUT_SECONDS = 45

Message = dict[str, str]
Transport = Callable[[list[Message], int], Iterator[str]]


class GuideUnavailable(Exception):
    """The model could not answer. The message is safe to show to a reader."""


def load_env(path: Path) -> None:
    """Read KEY=VALUE lines from a .env file into the environment.

    Values that are already set win, so a real environment variable (for example
    on a hosting service) is never replaced by the file.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name and name not in os.environ:
            os.environ[name] = value


def openai_transport(api_key: str, model: str = DEFAULT_MODEL) -> Transport:
    """Return a function that streams the reply to a list of chat messages."""

    def stream(messages: list[Message], max_tokens: int) -> Iterator[str]:
        body = json.dumps({
            "model": model,
            "messages": messages,
            "max_completion_tokens": max_tokens,
            "reasoning_effort": "low",
            "stream": True,
        }).encode("utf-8")
        request = urllib.request.Request(API_URL, data=body, headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        })
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                for raw in response:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        return
                    try:
                        choices = json.loads(payload).get("choices") or []
                    except ValueError:
                        continue
                    if choices:
                        piece = (choices[0].get("delta") or {}).get("content")
                        if piece:
                            yield piece
        except urllib.error.HTTPError as error:
            # The body of the error is not passed on: it can echo the request.
            raise GuideUnavailable(f"The guide could not answer just now (code {error.code}).") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise GuideUnavailable("The guide could not be reached just now.") from None

    return stream
