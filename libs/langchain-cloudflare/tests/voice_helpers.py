"""Shared fixture and assertions for REST and Worker voice-agent turns."""

# MARK: - IMPORTS
import base64
from pathlib import Path

# MARK: - AUDIO FIXTURE
WEATHER_QUESTION_BASE64 = base64.b64encode(
    (Path(__file__).parent / "fixtures" / "voice" / "weather_question.wav").read_bytes()
).decode("ascii")


# MARK: - ASSERTIONS
def assert_spoken_weather(text: str) -> None:
    """The get_weather tool result (sunny, 72F) must survive into the reply."""
    text = text.lower()
    assert "sunny" in text, text
    assert "72" in text or "seventy" in text, text


def assert_voice_result(result: dict) -> None:
    """Check the transcript, tool call, speakable reply, and MP3 audio."""
    assert "weather in san francisco" in result["transcript"].lower()
    assert [call["name"] for call in result["tool_calls"]] == ["get_weather"]
    assert "san francisco" in result["tool_calls"][0]["args"]["city"].lower()
    assert_spoken_weather(result["response"])
    # Markdown and leaked thinking tags would be read aloud.
    for token in ("*", "#", "`", "think>"):
        assert token not in result["response"], result["response"]
    audio = base64.b64decode(result["audio_base64"])
    assert audio[:3] == b"ID3" or audio[0] == 0xFF, audio[:8]
    assert len(audio) > 1000
