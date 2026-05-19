# Problems Faced & Solutions

## 1. Wake Phrase Not Detected

**Problem:** Said "hey agent" but the agent never responded. Logs showed `Resetting aggregation` after every transcription — the wake phrase strategy stayed in IDLE state.

**Root Cause:** Whisper was transcribing "hey agent" differently (dropping the word "agent"), so the regex pattern `\bhey\s*agent\b` never matched.

**Solution:** Changed the wake phrase to a simpler, more reliably transcribed word: `"hello"`.

---

## 2. Bot Interrupting Its Own Speech (Echo)

**Problem:** The agent would start speaking, then immediately interrupt itself mid-response. Logs showed VAD detecting "user started speaking" while the bot was talking.

**Root Cause:** The microphone was picking up the bot's speaker output. Whisper transcribed the bot's own audio (e.g., `"The city located."` from the bot saying `"Paris is a city located..."`), VAD thought the user was speaking, and triggered an interruption.

**Solution:** Created `BotSpeakingGate` — a FrameProcessor that sits between mic input and STT. It tracks `BotStartedSpeakingFrame`/`BotStoppedSpeakingFrame` and drops all `InputAudioRawFrame` while the bot is speaking.

---

## 3. Chunky/Delayed TTS Audio

**Problem:** TTS output felt chunky — long silence followed by a burst of audio.

**Root Cause:** The original `_synthesize()` method collected ALL audio chunks from `self._model.generate()` into a list, concatenated them, then returned everything at once. No audio played until the entire synthesis was complete.

**Solution:** Switched to a streaming approach using `asyncio.Queue`. Each audio chunk from `generate()` is pushed to the queue immediately, and the async generator yields frames as they arrive. First audio plays as soon as the first chunk is ready.

---

## 4. Sentence Splitting (Fragmented User Input)

**Problem:** A single spoken sentence like "tell me the oil price in India per liter in Rupees, in Hindi" was split into 3 separate user messages:
- `"tell me the oil price in India per liter in Peace."`
- `"me"`
- `"in Hindi."`

**Root Cause:** The turn stop strategy (smart turn analyzer + VAD) was too aggressive. Default VAD `stop_secs` was 0.2s — even a brief mid-sentence pause was treated as "user stopped speaking", triggering end-of-turn.

**Solution:** Tuned turn detection parameters:
- VAD `stop_secs`: 0.2s → 0.5s (more tolerant of natural pauses)
- Smart turn `stop_secs`: 3.0s → 4.0s (ML model gets more time to decide if the user is truly done)

---

## 5. MLX GPU Stream Threading Error

**Problem:** After switching from Chatterbox Turbo (English-only) to Chatterbox Multilingual, TTS crashed with: `"There is no Stream(gpu, 2) in current thread."`

**Root Cause:** MLX GPU streams are thread-local. The model was loaded on one thread but `run_in_executor` ran `generate()` on a different thread pool thread. The multilingual model uses MLX operations that require the GPU stream from the loading thread.

**Solution:** Replaced `run_in_executor` (thread pool) with `asyncio.to_thread` (dedicated single thread). Moved both `_ensure_model()` and `generate()` into the same `_synthesize_blocking()` method so model loading and inference always happen on the same thread.

---

## 6. No Conversation Mode (Wake Word Required Every Time)

**Problem:** User had to say the wake word before every single interaction. No way to have a natural back-and-forth conversation.

**Root Cause:** `WakePhraseUserTurnStartStrategy` returns to IDLE after a 10-second timeout, blocking all subsequent transcriptions until the wake phrase is said again.

**Solution:** Added `ConversationModeProcessor` with a second wake phrase `"conversation mode"`. When detected, it sets the strategy's timeout to 86400s (effectively infinite), keeping it in AWAKE state. VAD handles turn detection naturally. Saying `"exit conversation"` resets the timeout and transitions back to IDLE.
