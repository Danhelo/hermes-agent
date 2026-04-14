"""OpenAI-compatible shim that forwards Hermes requests to `claude -p`.

This adapter routes Hermes inference through the official Claude Code binary,
so requests are billed against whatever plan the user has authenticated `claude`
with (including Claude Max / Pro subscriptions) instead of pay-per-token API
billing. It mirrors the structure of ``copilot_acp_client.py``.

How it works:
  - Each Hermes turn spawns ``claude --print --input-format stream-json
    --output-format stream-json --verbose`` as a short-lived subprocess.
  - The full Hermes transcript (system + user + assistant + tool messages)
    is flattened into a single user stream-json message, the same way the
    Copilot ACP client does. Claude Code itself handles OAuth and billing —
    we're just using it as an inference backend.
  - The subprocess is launched with the full set of isolation flags
    (``--tools "" --disable-slash-commands --strict-mcp-config``,
    empty MCP config, ``--setting-sources user``, a clean cwd) so that
    plugins, slash commands, CLAUDE.md, and MCP servers from the calling
    user's main Claude Code install don't leak into the Hermes response.
  - Tool-use is done the same way as the Copilot bridge: tool schemas are
    embedded in the prompt and the model is instructed to respond with
    ``<tool_call>{...}</tool_call>`` blocks, which we parse back out.
  - OAuth credentials in ``~/.claude/.credentials.json`` are picked up by
    the ``claude`` binary automatically; Hermes does not need to pass a key.

This is NOT a spoof or a workaround — we are literally asking Claude Code
to run inference on our behalf, which is exactly what it's built to do.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

logger = logging.getLogger(__name__)

CLAUDE_CLI_MARKER_BASE_URL = "claude-cli://default"
_DEFAULT_TIMEOUT_SECONDS = 900.0

_TOOL_CALL_BLOCK_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL
)


def _coerce_timeout(value: Any) -> float:
    """Best-effort float coercion for OpenAI SDK ``timeout`` parameters.

    The OpenAI client routinely passes ``httpx.Timeout`` objects here,
    which cannot be ``float()``-ed directly. We pull the ``read``
    component out if we can, fall back to ``connect``/``pool``, and
    finally to the default.
    """
    if value is None:
        return _DEFAULT_TIMEOUT_SECONDS
    if isinstance(value, (int, float)):
        return float(value)
    for attr in ("read", "connect", "pool"):
        inner = getattr(value, attr, None)
        if isinstance(inner, (int, float)) and inner > 0:
            return float(inner)
    try:
        return float(value)  # type: ignore[arg-type]
    except Exception:
        return _DEFAULT_TIMEOUT_SECONDS

_TOOL_CALL_JSON_RE = re.compile(
    r"\{\s*\"id\"\s*:\s*\"[^\"]+\"\s*,\s*\"type\"\s*:\s*\"function\"\s*,\s*\"function\"\s*:\s*\{.*?\}\s*\}",
    re.DOTALL,
)


def _resolve_command() -> str:
    return (
        os.getenv("HERMES_CLAUDE_CLI_COMMAND", "").strip()
        or os.getenv("CLAUDE_CLI_PATH", "").strip()
        or "claude"
    )


def _resolve_extra_args() -> list[str]:
    raw = os.getenv("HERMES_CLAUDE_CLI_EXTRA_ARGS", "").strip()
    if not raw:
        return []
    return shlex.split(raw)


def _resolve_isolated_cwd() -> str:
    """Pick a cwd that won't pollute the claude session with CLAUDE.md files.

    We deliberately do NOT use Hermes' cwd here — if the user has a
    CLAUDE.md in their project, the claude subprocess would auto-load it
    and its contents would leak into every response. An isolated scratch
    dir avoids that entirely.
    """
    override = os.getenv("HERMES_CLAUDE_CLI_CWD", "").strip()
    if override:
        return str(Path(override).resolve())
    scratch = Path(tempfile.gettempdir()) / "hermes-claude-cli"
    scratch.mkdir(parents=True, exist_ok=True)
    return str(scratch)


def _format_messages_as_prompt(
    messages: list[dict[str, Any]],
    model: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
) -> tuple[str, str]:
    """Flatten Hermes messages into (system_prompt, user_prompt) text blobs.

    The system prompt becomes ``--system-prompt``; the user prompt becomes
    the single stream-json user message fed on stdin. System messages from
    Hermes are stitched together for the system prompt; everything else
    (user/assistant/tool) is rendered into a transcript under the user
    message so claude sees one unified context.
    """
    system_parts: list[str] = []
    transcript: list[str] = []

    for message in messages or []:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "unknown").strip().lower()
        rendered = _render_message_content(message.get("content"))
        if not rendered:
            continue
        if role == "system":
            system_parts.append(rendered)
            continue
        label = {
            "user": "User",
            "assistant": "Assistant",
            "tool": "Tool",
        }.get(role, role.title())
        transcript.append(f"{label}:\n{rendered}")

    system_header = (
        "You are being used as an inference backend for Hermes, an external "
        "agent. Respond to the conversation below as the assistant for the "
        "current turn. Do not add greetings, meta-commentary, or Claude Code "
        "framing — Hermes will forward your reply to the end user verbatim."
    )
    if system_parts:
        system_prompt = system_header + "\n\n" + "\n\n".join(system_parts)
    else:
        system_prompt = system_header

    user_sections: list[str] = []
    if model:
        user_sections.append(f"Hermes requested model hint: {model}")

    if isinstance(tools, list) and tools:
        tool_specs: list[dict[str, Any]] = []
        for t in tools:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") or {}
            if not isinstance(fn, dict):
                continue
            name = fn.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            tool_specs.append(
                {
                    "name": name.strip(),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {}),
                }
            )
        if tool_specs:
            user_sections.append(
                "Available tools (OpenAI function schema). "
                "When using a tool, emit ONLY <tool_call>{...}</tool_call> "
                "blocks — one JSON object each, containing "
                "id/type/function{name,arguments}. arguments must be a JSON "
                "string. If no tool is needed, answer normally.\n"
                + json.dumps(tool_specs, ensure_ascii=False)
            )

    if tool_choice is not None:
        user_sections.append(
            f"Tool choice hint: {json.dumps(tool_choice, ensure_ascii=False)}"
        )

    if transcript:
        user_sections.append(
            "Conversation transcript:\n\n" + "\n\n".join(transcript)
        )

    user_sections.append("Continue the conversation from the latest user request.")
    user_prompt = "\n\n".join(s.strip() for s in user_sections if s and s.strip())
    return system_prompt, user_prompt


def _render_message_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, dict):
        if "text" in content:
            return str(content.get("text") or "").strip()
        if "content" in content and isinstance(content.get("content"), str):
            return str(content.get("content") or "").strip()
        return json.dumps(content, ensure_ascii=True)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts).strip()
    return str(content).strip()


def _extract_tool_calls_from_text(text: str) -> tuple[list[SimpleNamespace], str]:
    if not isinstance(text, str) or not text.strip():
        return [], ""

    extracted: list[SimpleNamespace] = []
    consumed_spans: list[tuple[int, int]] = []

    def _try_add_tool_call(raw_json: str) -> None:
        try:
            obj = json.loads(raw_json)
        except Exception:
            return
        if not isinstance(obj, dict):
            return
        fn = obj.get("function")
        if not isinstance(fn, dict):
            return
        fn_name = fn.get("name")
        if not isinstance(fn_name, str) or not fn_name.strip():
            return
        fn_args = fn.get("arguments", "{}")
        if not isinstance(fn_args, str):
            fn_args = json.dumps(fn_args, ensure_ascii=False)
        call_id = obj.get("id")
        if not isinstance(call_id, str) or not call_id.strip():
            call_id = f"claude_cli_call_{len(extracted)+1}"

        extracted.append(
            SimpleNamespace(
                id=call_id,
                call_id=call_id,
                response_item_id=None,
                type="function",
                function=SimpleNamespace(name=fn_name.strip(), arguments=fn_args),
            )
        )

    for m in _TOOL_CALL_BLOCK_RE.finditer(text):
        _try_add_tool_call(m.group(1))
        consumed_spans.append((m.start(), m.end()))

    if not extracted:
        for m in _TOOL_CALL_JSON_RE.finditer(text):
            _try_add_tool_call(m.group(0))
            consumed_spans.append((m.start(), m.end()))

    if not consumed_spans:
        return extracted, text.strip()

    consumed_spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in consumed_spans:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))

    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        if cursor < start:
            parts.append(text[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(text):
        parts.append(text[cursor:])

    cleaned = "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return extracted, cleaned


def _synthesize_chunk_stream(
    *,
    text: str,
    reasoning_text: str,
    tool_calls: list[SimpleNamespace],
    finish_reason: str,
    model: str,
    usage: SimpleNamespace,
):
    """Yield OpenAI ``ChatCompletionChunk``-shaped deltas from a full response.

    ``claude --print`` gives us the whole turn in one shot, so we simulate
    streaming by chunking the final text into OpenAI-style delta events.
    This lets Hermes' streaming consumer iterate the result naturally and
    avoids issuing a second subprocess call as a non-streaming fallback.
    """
    def _chunk(delta: SimpleNamespace, finish: str | None = None) -> SimpleNamespace:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(index=0, delta=delta, finish_reason=finish)
            ],
            model=model,
            usage=None,
        )

    # Reasoning delta (if the model emitted thinking blocks).
    if reasoning_text:
        yield _chunk(
            SimpleNamespace(
                role="assistant",
                content=None,
                reasoning=reasoning_text,
                reasoning_content=reasoning_text,
                tool_calls=None,
            )
        )

    # Text content delta — emit as a single chunk containing the full text.
    if text:
        yield _chunk(
            SimpleNamespace(
                role="assistant",
                content=text,
                tool_calls=None,
            )
        )

    # Tool-call deltas. OpenAI streams each tool call's arguments
    # incrementally; we just emit the whole thing as one delta.
    for idx, call in enumerate(tool_calls or []):
        tool_delta = SimpleNamespace(
            role="assistant",
            content=None,
            tool_calls=[
                SimpleNamespace(
                    index=idx,
                    id=getattr(call, "id", None),
                    type="function",
                    function=SimpleNamespace(
                        name=getattr(call.function, "name", ""),
                        arguments=getattr(call.function, "arguments", "") or "",
                    ),
                )
            ],
        )
        yield _chunk(tool_delta)

    # Terminal chunk carrying only the finish_reason.
    yield _chunk(
        SimpleNamespace(role="assistant", content=None, tool_calls=None),
        finish=finish_reason,
    )

    # Final chunk with empty choices + usage (matches OpenAI stream_options).
    yield SimpleNamespace(choices=[], model=model, usage=usage)


class _ChatCompletions:
    def __init__(self, client: "ClaudeCliClient"):
        self._client = client

    def create(self, **kwargs: Any) -> Any:
        return self._client._create_chat_completion(**kwargs)


class _ChatNamespace:
    def __init__(self, client: "ClaudeCliClient"):
        self.completions = _ChatCompletions(client)


class ClaudeCliClient:
    """Minimal OpenAI-client-compatible facade for ``claude --print``.

    Hermes treats this object like an ``openai.OpenAI`` client: it calls
    ``client.chat.completions.create(...)`` and expects something with the
    shape of an OpenAI ChatCompletion back. We hide the subprocess plumbing
    behind that shim so the rest of Hermes doesn't need to know inference
    is happening through another binary.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        default_headers: dict[str, str] | None = None,
        command: str | None = None,
        args: list[str] | None = None,
        cwd: str | None = None,
        **_: Any,
    ):
        self.api_key = api_key or "claude-cli"
        self.base_url = base_url or CLAUDE_CLI_MARKER_BASE_URL
        self._default_headers = dict(default_headers or {})
        self._command = command or _resolve_command()
        self._extra_args = list(args or _resolve_extra_args())
        self._cwd = str(Path(cwd).resolve()) if cwd else _resolve_isolated_cwd()
        self.chat = _ChatNamespace(self)
        self.is_closed = False
        self._active_process: subprocess.Popen[str] | None = None
        self._active_process_lock = threading.Lock()
        # Interrupt flag: set by close() / interrupt() / main-thread SIGINT
        # handler to tell the _run_prompt loop to terminate the child and
        # return as soon as possible instead of waiting for the timeout.
        self._interrupt_event = threading.Event()

    def interrupt(self) -> None:
        """Signal any in-flight subprocess to abort.

        Called by Hermes when the user requests cancellation. Safe to call
        from any thread; ``_run_prompt`` polls this event and escalates
        SIGTERM → SIGKILL if the child doesn't exit quickly.
        """
        self._interrupt_event.set()
        with self._active_process_lock:
            proc = self._active_process
        if proc is None:
            return
        try:
            proc.terminate()
        except Exception:
            pass

    def close(self) -> None:
        proc: subprocess.Popen[str] | None
        with self._active_process_lock:
            proc = self._active_process
            self._active_process = None
        self.is_closed = True
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _create_chat_completion(
        self,
        *,
        model: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        timeout: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        stream: bool = False,
        **_: Any,
    ) -> Any:
        system_prompt, user_prompt = _format_messages_as_prompt(
            messages or [],
            model=model,
            tools=tools,
            tool_choice=tool_choice,
        )
        response_text, reasoning_text, usage_dict = self._run_prompt(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            timeout_seconds=_coerce_timeout(timeout),
        )

        tool_calls, cleaned_text = _extract_tool_calls_from_text(response_text)

        prompt_tokens = int(usage_dict.get("input_tokens") or 0)
        completion_tokens = int(usage_dict.get("output_tokens") or 0)
        cached_tokens = int(usage_dict.get("cache_read_input_tokens") or 0)
        usage = SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
        )

        finish_reason = "tool_calls" if tool_calls else "stop"
        effective_model = model or "claude-cli"

        if stream:
            return _synthesize_chunk_stream(
                text=cleaned_text,
                reasoning_text=reasoning_text,
                tool_calls=tool_calls,
                finish_reason=finish_reason,
                model=effective_model,
                usage=usage,
            )

        assistant_message = SimpleNamespace(
            content=cleaned_text,
            tool_calls=tool_calls,
            reasoning=reasoning_text or None,
            reasoning_content=reasoning_text or None,
            reasoning_details=None,
        )
        choice = SimpleNamespace(
            message=assistant_message, finish_reason=finish_reason
        )
        return SimpleNamespace(
            choices=[choice],
            usage=usage,
            model=effective_model,
        )

    def _build_argv(self, system_prompt: str, model: str | None) -> list[str]:
        # ``--bare`` is claude's official "inference-only" mode: it skips
        # hooks, LSP, plugin sync, auto-memory, background prefetches,
        # keychain reads, and CLAUDE.md discovery. That's exactly what we
        # want as an inference backend — no Claude Code session state
        # bleeds into Hermes turns. It does force auth to come from
        # ``ANTHROPIC_API_KEY`` / ``apiKeyHelper``, *not* the OAuth keychain,
        # so we deliberately do NOT pass ``--bare`` when running under
        # subscription OAuth. We still layer on the explicit isolation
        # flags so plugins/MCP/slash-commands never leak in.
        #
        # We keep ``--no-session-persistence`` so a per-turn subprocess
        # doesn't litter ``~/.claude/`` with transient Hermes sessions.
        argv: list[str] = [
            self._command,
            "--print",
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--verbose",
            "--no-session-persistence",
            "--tools", "",
            "--disable-slash-commands",
            "--strict-mcp-config",
            "--mcp-config", '{"mcpServers":{}}',
            "--setting-sources", "user",
            "--system-prompt", system_prompt,
        ]
        if model:
            argv.extend(["--model", model])
        if self._extra_args:
            argv.extend(self._extra_args)
        return argv

    def _run_prompt(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None,
        timeout_seconds: float,
    ) -> tuple[str, str, dict[str, Any]]:
        argv = self._build_argv(system_prompt, model)

        # Strip ANTHROPIC_API_KEY from the child env so `claude` falls back
        # to its OAuth credentials in ~/.claude/.credentials.json. If an API
        # key is present it takes priority and the subscription is bypassed.
        env = os.environ.copy()
        env.pop("ANTHROPIC_API_KEY", None)

        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=self._cwd,
                env=env,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Could not start Claude Code command '{self._command}'. "
                "Install Claude Code or set HERMES_CLAUDE_CLI_COMMAND/CLAUDE_CLI_PATH."
            ) from exc

        logger.debug(
            "claude-cli spawn pid=%s argv_bytes=%d system_prompt_bytes=%d user_prompt_bytes=%d cwd=%s",
            proc.pid,
            sum(len(a.encode()) for a in argv),
            len(system_prompt),
            len(user_prompt),
            self._cwd,
        )

        if proc.stdin is None or proc.stdout is None:
            proc.kill()
            raise RuntimeError("Claude Code subprocess did not expose stdin/stdout.")

        self.is_closed = False
        with self._active_process_lock:
            self._active_process = proc

        inbox: queue.Queue[dict[str, Any]] = queue.Queue()
        stderr_tail: deque[str] = deque(maxlen=80)

        def _stdout_reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.rstrip("\n")
                if not line:
                    continue
                try:
                    inbox.put(json.loads(line))
                except Exception:
                    inbox.put({"_raw": line})

        def _stderr_reader() -> None:
            if proc.stderr is None:
                return
            for line in proc.stderr:
                stderr_tail.append(line.rstrip("\n"))

        out_thread = threading.Thread(target=_stdout_reader, daemon=True)
        err_thread = threading.Thread(target=_stderr_reader, daemon=True)
        out_thread.start()
        err_thread.start()

        try:
            stream_msg = {
                "type": "user",
                "message": {"role": "user", "content": user_prompt},
            }
            proc.stdin.write(json.dumps(stream_msg) + "\n")
            proc.stdin.flush()
            proc.stdin.close()
        except Exception as exc:
            self.close()
            raise RuntimeError(f"Failed to write prompt to claude: {exc}") from exc

        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage_dict: dict[str, Any] = {}
        result_error: str | None = None
        deadline = time.time() + timeout_seconds
        # Reset the interrupt flag for this run so a stale signal from a
        # previous turn doesn't abort us on spawn.
        self._interrupt_event.clear()
        interrupted = False

        def _escalate_kill() -> None:
            """SIGTERM → short grace → SIGKILL on interrupt/timeout."""
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        try:
            while True:
                if self._interrupt_event.is_set():
                    interrupted = True
                    _escalate_kill()
                    break
                if time.time() > deadline:
                    _escalate_kill()
                    raise TimeoutError(
                        f"Timed out waiting for claude response after {timeout_seconds:.0f}s."
                    )
                try:
                    msg = inbox.get(timeout=0.1)
                except queue.Empty:
                    if proc.poll() is not None and inbox.empty():
                        break
                    continue

                mtype = msg.get("type")
                if mtype == "assistant":
                    inner = msg.get("message") or {}
                    content = inner.get("content") or []
                    if isinstance(content, list):
                        for block in content:
                            if not isinstance(block, dict):
                                continue
                            btype = block.get("type")
                            if btype == "text":
                                text_parts.append(str(block.get("text") or ""))
                            elif btype == "thinking":
                                reasoning_parts.append(
                                    str(block.get("thinking") or "")
                                )
                    inner_usage = inner.get("usage") or {}
                    if isinstance(inner_usage, dict):
                        usage_dict = inner_usage
                elif mtype == "result":
                    if msg.get("is_error"):
                        result_error = str(msg.get("result") or "claude -p reported error")
                    final_usage = msg.get("usage") or {}
                    if isinstance(final_usage, dict):
                        usage_dict = final_usage
                    # Fall back to the final result text if the assistant
                    # stream was empty (edge case when claude short-circuits).
                    if not text_parts:
                        final_text = msg.get("result")
                        if isinstance(final_text, str) and final_text:
                            text_parts.append(final_text)
                    break
                # Ignore system/init, rate_limit_event, tool_use (we disabled
                # tools), and any unrecognised events.
        finally:
            # Make sure the subprocess has actually exited so returncode is
            # set, and give the stderr reader thread a moment to drain —
            # otherwise a fast-failing claude will raise before the stderr
            # tail is populated, losing the actual error message.
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
            try:
                err_thread.join(timeout=1.0)
            except Exception:
                pass
            try:
                out_thread.join(timeout=0.5)
            except Exception:
                pass
            self.close()

        if interrupted:
            # Surface cancellation explicitly so Hermes' retry loop doesn't
            # treat it as a transient failure and re-spawn claude.
            raise KeyboardInterrupt("claude-cli subprocess cancelled by interrupt.")

        if proc.returncode not in (None, 0):
            tail = "\n".join(stderr_tail).strip()
            if not tail:
                # Drain any leftover stdout events we might not have parsed
                # (claude occasionally reports errors as a terminal result
                # event with is_error=true before exiting non-zero).
                leftovers: list[str] = []
                while not inbox.empty():
                    try:
                        leftover_msg = inbox.get_nowait()
                    except queue.Empty:
                        break
                    leftovers.append(json.dumps(leftover_msg))
                if leftovers:
                    tail = "stdout tail:\n" + "\n".join(leftovers[-10:])
            # Dump the failing invocation to disk for offline debugging.
            try:
                dump_dir = Path(tempfile.gettempdir()) / "hermes-claude-cli-fail"
                dump_dir.mkdir(parents=True, exist_ok=True)
                dump_path = dump_dir / f"fail_{int(time.time()*1000)}_{proc.pid}.json"
                dump_path.write_text(json.dumps({
                    "argv": argv,
                    "cwd": self._cwd,
                    "returncode": proc.returncode,
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "stderr_tail": list(stderr_tail),
                    "stdout_text_parts": text_parts,
                }, ensure_ascii=False, indent=2))
                logger.warning("claude-cli failure dumped to %s", dump_path)
            except Exception:
                pass
            raise RuntimeError(
                f"claude subprocess exited with code {proc.returncode}. {tail}".strip()
            )

        if result_error:
            raise RuntimeError(f"claude -p error: {result_error}")

        return "".join(text_parts), "".join(reasoning_parts), usage_dict


def is_claude_cli_available() -> bool:
    """Check whether the ``claude`` binary can be found on PATH."""
    cmd = _resolve_command()
    return shutil.which(cmd) is not None


def has_claude_oauth_credentials() -> bool:
    """Check whether ``claude`` has stored OAuth credentials we can reuse."""
    return (Path.home() / ".claude" / ".credentials.json").is_file()
