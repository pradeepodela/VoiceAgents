#!/usr/bin/env python3
"""
Voice Agent for Raspberry Pi with VAD, tool use, and long-term memory.

Only records/processes audio when speech is detected (VAD), so the CPU
idles between utterances.

Tools the LLM can call mid-turn:
  • get_datetime  – current date/time
  • get_weather   – weather via wttr.in (no API key needed)
  • set_timer     – countdown timer (announced after the current turn)
  • calculate     – safe arithmetic evaluator
  • run_shell     – shell command on the Pi (opt-in via ALLOW_SHELL)

Memory (mem0):
  • Relevant facts from past conversations are retrieved before each LLM call.
  • After each turn the conversation is stored asynchronously (non-blocking).
  • Uses HuggingFace all-MiniLM-L6-v2 for local embeddings + Chroma on disk.

Flow: listen (VAD) → transcribe → recall (mem0)
      → LLM + tools (OpenRouter) → store (mem0, async) → TTS → playback → repeat
"""

import ast
import collections
import datetime
import json
import operator as op
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import requests
import sounddevice as sd
import soundfile as sf
import webrtcvad
import whisper

from helper import load_text_to_speech, load_voice_style, sanitize_filename

# mem0 is optional — imported lazily in init_memory()
_Memory = None


# ============================================================
#  CONFIGURATION — edit the values below, then run the script
# ============================================================

# --- API keys -----------------------------------------------
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
GROQ_API_KEY       = os.environ.get("GROQ_API_KEY", "")   # leave "" to use local Whisper

# --- LLM (OpenRouter) ----------------------------------------
OPENROUTER_MODEL    = "gpt-oss-120b:free"
OPENROUTER_REFERRER = "https://github.com/supertone-ai"
OPENROUTER_TITLE    = "Supertonic Voice Agent"
MAX_RETRIES         = 3
MAX_HISTORY         = 10   # conversation turns kept in context

SYSTEM_PROMPT = (
    "You are a concise, friendly voice assistant running on a Raspberry Pi. "
    "Keep every response under three sentences. "
    "Use your tools whenever they would give a better answer — "
    "always call get_datetime when asked about the time, "
    "get_weather when asked about weather, and set_timer when asked to set a timer."
)

# --- STT -----------------------------------------------------
GROQ_STT_MODEL   = "whisper-large-v3-turbo"  # used when GROQ_API_KEY is set
WHISPER_MODEL    = "tiny"                     # local fallback (tiny/base/small/…)
WHISPER_LANGUAGE = None                       # e.g. "en", or None for auto-detect

# --- TTS -----------------------------------------------------
ONNX_DIR    = "assets/onnx"
VOICE_STYLE = "assets/voice_styles/M1.json"
TOTAL_STEP  = 5      # denoising steps (lower = faster but lower quality)
SPEED       = 1.05   # speech speed factor
USE_GPU     = False
TEXT_ONLY   = False  # True = skip TTS entirely and print responses as text

# --- VAD / Audio ---------------------------------------------
SAMPLE_RATE           = 16000  # must be 8000, 16000, 32000, or 48000
VAD_AGGRESSIVENESS    = 2      # 0 = least aggressive … 3 = most aggressive
SILENCE_TIMEOUT       = 1.5    # seconds of silence that ends an utterance
PRE_SPEECH_PADDING_MS = 300    # ms of audio buffered before speech onset
MIN_SPEECH_DURATION   = 0.4    # utterances shorter than this (s) are discarded

# --- Tools ---------------------------------------------------
TOOLS_ENABLED = True
ALLOW_SHELL   = False  # True = let the LLM run arbitrary shell commands on the Pi

# --- Memory (mem0) -------------------------------------------
MEMORY_ENABLED = True
MEMORY_DB      = "./voice_agent_memory"  # Chroma vector store directory
USER_ID        = "default"               # change per-person on a shared Pi
MEMORY_MODEL   = "meta-llama/llama-3.1-8b-instruct"  # lighter model for extraction
MEMORY_LIMIT   = 5   # max memories injected per turn

# --- Output --------------------------------------------------
SAVE_DIR = ""  # directory to save synthesized WAVs, or "" to disable

# ============================================================


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GROQ_STT_URL   = "https://api.groq.com/openai/v1/audio/transcriptions"
EXIT_PHRASES   = {"exit", "quit", "bye", "goodbye", "stop", "shutdown"}


# ---------------------------------------------------------------------------
# Tool definitions  (OpenAI function-calling format)
# ---------------------------------------------------------------------------

_TOOLS_BASE: List[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": "Return the current local date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city or location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name e.g. 'Seoul', 'London', or 'here' for auto-detect",
                    }
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_timer",
            "description": "Set a countdown timer. When it fires the agent will announce it aloud.",
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {"type": "integer", "description": "Duration in seconds"},
                    "label": {"type": "string", "description": "Optional name for the timer"},
                },
                "required": ["seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a safe arithmetic expression, e.g. '(12 * 3.5) / 2'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression to evaluate"},
                },
                "required": ["expression"],
            },
        },
    },
]

_TOOL_SHELL: dict = {
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": (
            "Run a shell command on the Raspberry Pi and return its stdout/stderr. "
            "Useful for GPIO control, system info, etc."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute"},
            },
            "required": ["command"],
        },
    },
}


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

_SAFE_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,
    ast.Mod: op.mod,
    ast.FloorDiv: op.floordiv,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


def execute_tool(
    name: str,
    arguments: dict,
    timer_queue: "queue.Queue[str]",
) -> str:
    if name == "get_datetime":
        return datetime.datetime.now().strftime("%A, %B %d %Y — %I:%M %p")

    if name == "get_weather":
        location = (arguments.get("location") or "here").strip()
        try:
            resp = requests.get(
                f"https://wttr.in/{location}?format=3",
                timeout=8,
                headers={"User-Agent": "voice-agent/1.0"},
            )
            return resp.text.strip() if resp.ok else f"Weather unavailable ({resp.status_code})"
        except Exception as exc:
            return f"Weather lookup failed: {exc}"

    if name == "set_timer":
        seconds = max(1, int(arguments.get("seconds", 60)))
        label = (arguments.get("label") or "Timer").strip()

        def _ring() -> None:
            time.sleep(seconds)
            timer_queue.put(f"{label} is done! {seconds} seconds are up.")

        threading.Thread(target=_ring, daemon=True).start()
        mins, secs = divmod(seconds, 60)
        dur = (
            f"{mins} minute{'s' if mins != 1 else ''} {secs} second{'s' if secs != 1 else ''}"
            if mins else
            f"{secs} second{'s' if secs != 1 else ''}"
        )
        return f"Timer '{label}' set for {dur}."

    if name == "calculate":
        expr = (arguments.get("expression") or "").strip()
        try:
            result = _safe_eval(ast.parse(expr, mode="eval").body)
            return str(int(result)) if result == int(result) else f"{result:.6g}"
        except Exception as exc:
            return f"Calculation error: {exc}"

    if name == "run_shell":
        if not ALLOW_SHELL:
            return "Shell execution is disabled. Set ALLOW_SHELL = True in the script to enable it."
        command = (arguments.get("command") or "").strip()
        if not command:
            return "No command provided."
        try:
            proc = subprocess.run(
                command, shell=True, capture_output=True, text=True, timeout=15
            )
            return ((proc.stdout + proc.stderr).strip() or "(no output)")[:1000]
        except subprocess.TimeoutExpired:
            return "Command timed out after 15 seconds."
        except Exception as exc:
            return f"Command failed: {exc}"

    return f"Unknown tool: '{name}'"


# ---------------------------------------------------------------------------
# Memory  (mem0)
# ---------------------------------------------------------------------------

def init_memory() -> Optional[object]:
    """
    Initialise a local mem0 Memory instance using the module-level config.

    LLM  : OpenRouter  — used for memory extraction
    Embed: HuggingFace all-MiniLM-L6-v2 (local, ~80 MB)
    Store: Chroma on disk at MEMORY_DB
    """
    global _Memory
    if _Memory is None:
        try:
            from mem0 import Memory as _M  # type: ignore
            _Memory = _M
        except ImportError:
            print(
                "  [memory] mem0ai not installed — long-term memory disabled.\n"
                "  Install with: pip install mem0ai chromadb sentence-transformers"
            )
            return None

    config = {
        "llm": {
            "provider": "openai",
            "config": {
                "model": MEMORY_MODEL,
                "openai_base_url": "https://openrouter.ai/api/v1",
                "api_key": OPENROUTER_API_KEY,
                "temperature": 0.1,
                "max_tokens": 2000,
            },
        },
        "embedder": {
            "provider": "huggingface",
            "config": {"model": "all-MiniLM-L6-v2", "embedding_dims": 384},
        },
        "vector_store": {
            "provider": "chroma",
            "config": {"collection_name": "voice_agent", "path": MEMORY_DB},
        },
    }

    try:
        memory = _Memory.from_config(config)
        print(f"  [memory] Initialised  db={MEMORY_DB}")
        return memory
    except Exception as exc:
        print(f"  [memory] Init failed: {exc}")
        return None


def _normalise_search(raw) -> List[dict]:
    if isinstance(raw, dict):
        return raw.get("results", [])
    if isinstance(raw, list):
        return raw
    return []


def retrieve_memories(memory, query: str) -> str:
    try:
        raw = memory.search(query, user_id=USER_ID, limit=MEMORY_LIMIT)
        items = [r["memory"] for r in _normalise_search(raw) if r.get("memory")]
        if not items:
            return ""
        return "Relevant memories about this user:\n" + "\n".join(f"- {m}" for m in items)
    except Exception as exc:
        print(f"  [memory] Search error: {exc}")
        return ""


def store_memory_async(memory, user_text: str, assistant_text: str) -> None:
    def _add() -> None:
        try:
            memory.add(
                [{"role": "user", "content": user_text},
                 {"role": "assistant", "content": assistant_text}],
                user_id=USER_ID,
            )
        except Exception as exc:
            print(f"  [memory] Store error: {exc}")
    threading.Thread(target=_add, daemon=True).start()


# ---------------------------------------------------------------------------
# VAD-based recording
# ---------------------------------------------------------------------------

def record_with_vad(vad: webrtcvad.Vad) -> Optional[np.ndarray]:
    """
    Block until speech is detected, then record until silence ends.
    Returns float32 numpy array at SAMPLE_RATE, or None if too short.
    """
    frame_duration_ms = 30
    frame_size        = int(SAMPLE_RATE * frame_duration_ms / 1000)
    silence_threshold = int(SILENCE_TIMEOUT * 1000 / frame_duration_ms)
    padding_frames    = max(1, PRE_SPEECH_PADDING_MS // frame_duration_ms)

    pre_buf: collections.deque = collections.deque(maxlen=padding_frames)
    voiced: List[np.ndarray] = []
    triggered = False
    silence_count = 0

    print("\nListening... (speak to start)", flush=True)

    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=frame_size
    ) as stream:
        while True:
            chunk, _ = stream.read(frame_size)
            try:
                is_speech = vad.is_speech(chunk.flatten().tobytes(), SAMPLE_RATE)
            except Exception:
                is_speech = False

            if not triggered:
                pre_buf.append(chunk.copy())
                if is_speech:
                    triggered = True
                    print("  [recording...]", end="", flush=True)
                    voiced.extend(list(pre_buf))
                    silence_count = 0
            else:
                voiced.append(chunk.copy())
                if is_speech:
                    silence_count = 0
                else:
                    silence_count += 1
                    if silence_count >= silence_threshold:
                        print()
                        break

    if not voiced:
        return None

    audio_f32 = np.concatenate(voiced, axis=0).flatten().astype(np.float32) / 32768.0
    duration = len(audio_f32) / SAMPLE_RATE
    if duration < MIN_SPEECH_DURATION:
        print(f"  Utterance too short ({duration:.1f}s), ignoring.", flush=True)
        return None
    return audio_f32


# ---------------------------------------------------------------------------
# STT
# ---------------------------------------------------------------------------

def transcribe_groq(audio: np.ndarray) -> str:
    import io
    buf = io.BytesIO()
    sf.write(buf, audio, SAMPLE_RATE, format="WAV")
    buf.seek(0)
    data: dict = {"model": GROQ_STT_MODEL}
    if WHISPER_LANGUAGE:
        data["language"] = WHISPER_LANGUAGE
    resp = requests.post(
        GROQ_STT_URL,
        headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        files={"file": ("audio.wav", buf, "audio/wav")},
        data=data,
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("text", "").strip()


def transcribe_local(model: "whisper.Whisper", audio: np.ndarray) -> str:
    if SAMPLE_RATE != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=SAMPLE_RATE, target_sr=16000)
    result = model.transcribe(audio, language=WHISPER_LANGUAGE, fp16=False)
    return result.get("text", "").strip()


# ---------------------------------------------------------------------------
# LLM  (tool-calling loop)
# ---------------------------------------------------------------------------

def query_with_tools(
    messages: List[dict],
    tools: Optional[List[dict]],
    timer_queue: "queue.Queue[str]",
) -> str:
    """
    Call OpenRouter, handle any tool calls internally, return the final text.
    Uses a local working copy of messages — the caller's list is never modified.
    """
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "HTTP-Referer": OPENROUTER_REFERRER,
        "X-Title": OPENROUTER_TITLE,
        "Content-Type": "application/json",
    }
    working = list(messages)

    for _round in range(10):
        payload: dict = {"model": OPENROUTER_MODEL, "messages": working}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        backoff = 2
        resp_data: Optional[dict] = None
        for attempt in range(1, MAX_RETRIES + 1):
            resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60)
            if resp.ok:
                resp_data = resp.json()
                break
            print(f"  OpenRouter error (attempt {attempt}/{MAX_RETRIES}): {resp.status_code}")
            if attempt == MAX_RETRIES:
                resp.raise_for_status()
            time.sleep(backoff)
            backoff *= 2

        choice      = resp_data["choices"][0]
        message     = choice["message"]
        finish_reason = choice.get("finish_reason", "")
        tool_calls  = message.get("tool_calls") or []

        if not tool_calls or finish_reason not in ("tool_calls", "stop", None, ""):
            content = (message.get("content") or "").strip()
            if content:
                return content
            break

        working.append(message)
        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            try:
                fn_args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                fn_args = {}
            print(f"\n  [tool] {fn_name}({fn_args})", end="", flush=True)
            result = execute_tool(fn_name, fn_args, timer_queue)
            print(f" → {result[:100]}", flush=True)
            working.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

    raise RuntimeError("Tool-calling loop did not produce a text response.")


# ---------------------------------------------------------------------------
# TTS + playback
# ---------------------------------------------------------------------------

def synthesize_and_play(text_to_speech, style, text: str, save_dir: Optional[Path], turn_idx: int) -> None:
    wav, duration = text_to_speech(text, style, TOTAL_STEP, SPEED)
    sr = text_to_speech.sample_rate
    trimmed = wav[0, : int(sr * float(duration[0]))]
    if save_dir is not None:
        sf.write(save_dir / f"turn_{turn_idx:04d}_{sanitize_filename(text, 32)}.wav", trimmed, sr)
    sd.play(trimmed, sr)
    sd.wait()


def speak(text: str, text_to_speech, style, save_dir: Optional[Path], turn_idx: int) -> None:
    print(f"[Agent] {text}")
    if not TEXT_ONLY and text_to_speech is not None:
        try:
            synthesize_and_play(text_to_speech, style, text, save_dir, turn_idx)
        except Exception as exc:
            print(f"  TTS error: {exc}")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    if not OPENROUTER_API_KEY:
        print("Error: OPENROUTER_API_KEY is empty. Set it in the config block above.", file=sys.stderr)
        sys.exit(1)

    save_dir: Optional[Path] = Path(SAVE_DIR) if SAVE_DIR else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    # ---- STT ----
    whisper_model = None
    if GROQ_API_KEY:
        print(f"STT: Groq ({GROQ_STT_MODEL})")
    else:
        print(f"STT: local Whisper ({WHISPER_MODEL}) — loading...")
        whisper_model = whisper.load_model(WHISPER_MODEL)

    # ---- TTS ----
    text_to_speech = None
    style = None
    if not TEXT_ONLY:
        print("Loading TTS pipeline...")
        text_to_speech = load_text_to_speech(ONNX_DIR, USE_GPU)
        style = load_voice_style([VOICE_STYLE])

    # ---- VAD ----
    vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)

    # ---- Memory ----
    memory = None
    if MEMORY_ENABLED:
        print("Initialising memory...")
        memory = init_memory()

    # ---- Tools ----
    tools: Optional[List[dict]] = None
    if TOOLS_ENABLED:
        tools = list(_TOOLS_BASE)
        if ALLOW_SHELL:
            tools.append(_TOOL_SHELL)
        print(f"Tools: {', '.join(t['function']['name'] for t in tools)}")
    else:
        print("Tools: disabled")

    timer_queue: queue.Queue = queue.Queue()

    # ---- Conversation state ----
    messages: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    turn_idx = 0

    print(
        f"\nVoice agent ready.  "
        f"VAD={VAD_AGGRESSIVENESS}  silence_timeout={SILENCE_TIMEOUT}s\n"
        "Say something to start.  Say 'exit' or 'quit' to stop.\n"
    )

    while True:
        # ---- announce any fired timers ----
        while not timer_queue.empty():
            notification = timer_queue.get_nowait()
            print(f"\n[Timer] {notification}")
            speak(notification, text_to_speech, style, save_dir, turn_idx)
            turn_idx += 1

        # ---- listen ----
        try:
            audio = record_with_vad(vad)
        except KeyboardInterrupt:
            print("\nInterrupted.")
            break
        except Exception as exc:
            print(f"  Audio error: {exc}")
            continue

        if audio is None:
            continue

        # ---- transcribe ----
        print("  Transcribing...", end="", flush=True)
        try:
            user_text = transcribe_groq(audio) if GROQ_API_KEY else transcribe_local(whisper_model, audio)
        except Exception as exc:
            print(f"\n  Transcription error: {exc}")
            continue

        if not user_text:
            print(" (empty, skipping)")
            continue
        print(f"\n[You]   {user_text}")

        # ---- exit check ----
        if set(user_text.lower().split()) & EXIT_PHRASES:
            farewell = "Goodbye! Have a great day."
            speak(farewell, text_to_speech, style, save_dir, turn_idx)
            break

        # ---- build context ----
        messages.append({"role": "user", "content": user_text})
        max_msgs = 1 + MAX_HISTORY * 2
        if len(messages) > max_msgs:
            messages = [messages[0]] + messages[-MAX_HISTORY * 2:]

        messages_for_llm = list(messages)
        if memory:
            print("  Recalling...", end="", flush=True)
            mem_ctx = retrieve_memories(memory, user_text)
            if mem_ctx:
                messages_for_llm = [messages_for_llm[0], {"role": "system", "content": mem_ctx}] + messages_for_llm[1:]
                n = mem_ctx.count("\n- ")
                print(f" ({n} memor{'y' if n == 1 else 'ies'} found)", flush=True)
            else:
                print(" (none)", flush=True)

        # ---- LLM ----
        print("  Thinking...", end="", flush=True)
        try:
            assistant_text = query_with_tools(messages_for_llm, tools, timer_queue)
        except Exception as exc:
            print(f"\n  LLM error: {exc}")
            messages.pop()
            continue

        print()
        messages.append({"role": "assistant", "content": assistant_text})

        if memory:
            store_memory_async(memory, user_text, assistant_text)

        speak(assistant_text, text_to_speech, style, save_dir, turn_idx)
        turn_idx += 1

    print("Voice agent stopped.")


if __name__ == "__main__":
    main()
