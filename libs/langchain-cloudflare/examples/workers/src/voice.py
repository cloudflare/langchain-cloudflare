"""One voice-agent turn around a text chat model: audio in, audio out.

PhoneLLM reads and writes text, so a voice agent puts speech recognition in
front of it and speech synthesis behind it:

    [audio] -> [Whisper] -> [PhoneLLM + tools] -> [Aura 2] -> [audio]

The REST tests and the Worker example share this module. Each passes its own
``run_json`` and ``run_audio`` callables, so only the transport differs.
"""

# MARK: - IMPORTS
import base64
import time
from typing import Any, Awaitable, Callable, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

if __package__:
    from .tools import ALL_TOOLS
else:
    # Wrangler loads sibling source modules directly; pytest uses the package.
    from tools import ALL_TOOLS

# MARK: - MODELS
VOICE_MODEL = "@cf/daily-co/phonellm-mini-alpha-2"
SPEECH_TO_TEXT_MODEL = "@cf/openai/whisper-large-v3-turbo"
TEXT_TO_SPEECH_MODEL = "@cf/deepgram/aura-2-en"

VOICE_PROMPT = (
    "You are a phone assistant. Your reply is read aloud, so answer in one or "
    "two short plain sentences with no markdown, lists or emoji."
)
MAX_TOOL_ROUNDS = 3


# MARK: - REPLY
async def voice_reply(llm: Any, transcript: str) -> Dict[str, Any]:
    """Answer a transcript, running any tools the model asks for."""
    tools = {tool.name: tool for tool in ALL_TOOLS}
    llm_with_tools = llm.bind_tools(ALL_TOOLS)
    messages: List[Any] = [
        SystemMessage(content=VOICE_PROMPT),
        HumanMessage(content=transcript),
    ]
    tool_calls: List[Dict[str, Any]] = []
    for _ in range(MAX_TOOL_ROUNDS):
        message = await llm_with_tools.ainvoke(messages)
        if not message.tool_calls:
            return {"text": message.text, "tool_calls": tool_calls}
        messages.append(message)
        for call in message.tool_calls:
            tool_calls.append({"name": call["name"], "args": call["args"]})
            messages.append(
                ToolMessage(
                    content=tools[call["name"]].invoke(call["args"]),
                    tool_call_id=call["id"],
                )
            )
    raise RuntimeError(f"No spoken reply after {MAX_TOOL_ROUNDS} tool rounds")


# MARK: - VOICE TURN
async def run_voice_turn(
    *,
    audio_base64: str,
    llm: Any,
    run_json: Callable[[str, Dict[str, Any]], Awaitable[Dict[str, Any]]],
    run_audio: Callable[[str, Dict[str, Any]], Awaitable[bytes]],
) -> Dict[str, Any]:
    """Transcribe a recording, answer it, and speak the answer as MP3.

    ``run_json`` returns a model's JSON result; ``run_audio`` returns its audio
    bytes. ``seconds`` reports how long each stage took.
    """
    start = time.perf_counter()
    speech = await run_json(SPEECH_TO_TEXT_MODEL, {"audio": audio_base64})
    transcript = speech["text"].strip()
    heard = time.perf_counter()
    reply = await voice_reply(llm, transcript)
    answered = time.perf_counter()
    audio = await run_audio(
        TEXT_TO_SPEECH_MODEL, {"text": reply["text"], "encoding": "mp3"}
    )
    spoken = time.perf_counter()
    return {
        "transcript": transcript,
        "tool_calls": reply["tool_calls"],
        "response": reply["text"],
        "audio_base64": base64.b64encode(audio).decode("ascii"),
        "seconds": {
            "speech_to_text": round(heard - start, 3),
            "reply": round(answered - heard, 3),
            "text_to_speech": round(spoken - answered, 3),
        },
    }
