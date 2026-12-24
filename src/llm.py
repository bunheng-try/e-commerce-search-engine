"""The language model behind the RAG assistant, chosen in the .env file.

Claude is called with its own SDK. OpenAI, Gemini, Groq, OpenRouter and Ollama
all offer the OpenAI chat API, so one class serves them.
"""
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator

from .config import CLAUDE_MODEL

BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
}


class GenerationError(Exception):
    """The answer could not be generated. The message is meant for the user."""


def explain(error: Exception, sdk, name: str, model: str) -> GenerationError:
    """Both SDKs use the same exception names."""
    if isinstance(error, sdk.AuthenticationError):
        text = f"{name} did not accept the API key. Check CHATBOT_API_KEY in .env."
    elif isinstance(error, sdk.PermissionDeniedError):
        text = f"This {name} key may not use the model {model}."
    elif isinstance(error, sdk.NotFoundError):
        text = f"{name} has no model called {model}. Check CHATBOT_MODEL in .env."
    elif isinstance(error, sdk.RateLimitError):
        text = f"The {name} limit or credit is used up. Try again later or check the account."
    elif isinstance(error, sdk.APIStatusError):
        text = f"{name} returned an error ({error.status_code}): {error.message}"
    else:
        text = f"{name} could not be reached. Check the connection."
    return GenerationError(text)


class ClaudeLLM:
    def __init__(self, client, model: str = CLAUDE_MODEL):
        self.client, self.model = client, model

    def stream(self, system: str, messages: list[dict], effort: str) -> Iterator[str]:
        import anthropic
        try:
            with self.client.beta.messages.stream(
                model=self.model, max_tokens=16000, system=system, messages=messages,
                output_config={"effort": effort},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            ) as stream:
                yield from stream.text_stream
                reason = stream.get_final_message().stop_reason
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            raise explain(e, anthropic, "Claude", self.model) from e
        if reason == "refusal":
            raise GenerationError("Claude declined to answer this question.")
        if reason == "max_tokens":
            raise GenerationError("The answer was cut off because it was too long.")


class OpenAICompatibleLLM:
    def __init__(self, client, model: str, name: str):
        self.client, self.model, self.name = client, model, name

    def stream(self, system: str, messages: list[dict], effort: str) -> Iterator[str]:
        """`effort` is ignored: these services do not share a setting for it."""
        import openai
        reason = None
        try:
            for chunk in self.client.chat.completions.create(
                    model=self.model, stream=True, messages=[{"role": "system", "content": system}, *messages]):
                if not chunk.choices:
                    continue
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                reason = chunk.choices[0].finish_reason or reason
        except (openai.APIStatusError, openai.APIConnectionError) as e:
            raise explain(e, openai, self.name, self.model) from e
        if reason == "content_filter":
            raise GenerationError(f"{self.name} declined to answer this question.")
        if reason == "length":
            raise GenerationError("The answer was cut off because it was too long.")


class ClaudeCodeLLM:
    """Claude through the Claude Code program and the user's own sign-in, without a key.

    Meant for trying the app on your own computer. It uses your Claude plan's limits.
    """

    def __init__(self, program: str, model: str = ""):
        self.program, self.model = program, model

    def stream(self, system: str, messages: list[dict], effort: str) -> Iterator[str]:
        *past, last = messages
        prompt = last["content"]
        if past:
            chat = "\n\n".join(f"{m['role']}: {m['content']}" for m in past)
            prompt = f"<conversation>\n{chat}\n</conversation>\n\n{prompt}"
        command = [self.program, "-p", "--system-prompt", system, "--effort", effort, "--tools", "",
                   "--safe-mode", "--strict-mcp-config", "--no-session-persistence",
                   "--output-format", "stream-json", "--include-partial-messages", "--verbose"]
        command += ["--model", self.model] if self.model else []
        result = None
        with tempfile.TemporaryFile("w+", encoding="utf-8") as stdin:     # too long for the command line
            stdin.write(prompt)
            stdin.seek(0)
            process = subprocess.Popen(command, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                       encoding="utf-8", cwd=tempfile.gettempdir(),
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                for line in process.stdout:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") == "result":
                        result = event
                    delta = event.get("event", {}).get("delta", {}) if event.get("type") == "stream_event" else {}
                    if delta.get("type") == "text_delta":
                        yield delta["text"]
            finally:
                process.kill()            # no effect if it has already finished
                process.stdout.close()
                process.wait()
        if result is None or result.get("is_error"):
            raise GenerationError("Claude Code could not answer: "
                                  + str((result or {}).get("result") or "run `claude` once and sign in."))


def load_llm():
    """The model set in .env. Raises GenerationError that says what is missing."""
    provider, key, model, url = (os.environ.get(f"CHATBOT_{n}", "").strip()
                                 for n in ("PROVIDER", "API_KEY", "MODEL", "BASE_URL"))
    provider = provider.lower() or "claude"
    if provider == "claude":
        import anthropic
        client = anthropic.Anthropic(api_key=key or None, base_url=url or None, timeout=60)
        # Without a key in .env, an existing Claude sign-in on this computer also works.
        if not (client.api_key or client.auth_token or getattr(client, "credentials", None)):
            raise GenerationError("CHATBOT_API_KEY is empty in the .env file.")
        return ClaudeLLM(client, model or CLAUDE_MODEL)
    if provider == "claude-code":
        program = shutil.which("claude")
        if not program:
            raise GenerationError("Claude Code is not installed on this computer.")
        return ClaudeCodeLLM(program, model)
    if provider not in BASE_URLS and not url:
        raise GenerationError(f"CHATBOT_PROVIDER in .env is \"{provider}\". Use claude, claude-code, {', '.join(BASE_URLS)}, "
                              "or set CHATBOT_BASE_URL.")
    if not key and provider != "ollama":
        raise GenerationError("CHATBOT_API_KEY is empty in the .env file.")
    if not model:
        raise GenerationError(f"CHATBOT_MODEL is empty in the .env file. Enter a model name from {provider}.")
    import openai
    # The address is always explicit, so a key never goes to a service set elsewhere on the computer.
    address = url or BASE_URLS[provider]
    return OpenAICompatibleLLM(openai.OpenAI(api_key=key or "ollama", base_url=address, timeout=60),
                               model, provider)
