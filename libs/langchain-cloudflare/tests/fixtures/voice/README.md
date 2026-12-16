# Voice-agent fixture

`weather_question.wav` is synthetic speech (macOS `say`, Samantha voice, mono
16-bit PCM at 16 kHz) saying "What's the weather in San Francisco right now?".
The REST and Worker voice tests send it through speech recognition, PhoneLLM
with a weather tool, and speech synthesis.
