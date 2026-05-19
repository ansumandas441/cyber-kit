"""
Seamless Voice Agent
- STT:  Whisper Large V3 Turbo (MLX, local)
- LLM:  Qwen3.5 9B via Ollama (local, vision + tools + thinking)
- TTS:  Chatterbox Multilingual (MLX, local)
- Wake: Trigger phrase activation
- Vision: Native via Qwen3.5 (no separate vision model needed)
"""

import asyncio
import sys

from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InputAudioRawFrame,
    LLMRunFrame,
    TranscriptionFrame,
    Frame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.whisper.stt import WhisperSTTServiceMLX, MLXModel
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
from pipecat.turns.user_start import WakePhraseUserTurnStartStrategy
from pipecat.turns.user_turn_strategies import (
    UserTurnStrategies,
    default_user_turn_start_strategies,
)

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.services.llm_service import FunctionCallParams

from services.chatterbox_tts import ChatterboxTTSService
from services.screen_capture import ScreenCaptureProcessor
from services.web_tools import web_search, read_page, screenshot_page
from services.memory import (
    save_memory as mem_save,
    search_memories as mem_search,
    delete_memory as mem_delete,
    load_memory_context,
)
from services.system_tools import (
    list_directory,
    read_file,
    organize_folder,
    get_browser_tabs,
    get_running_processes,
    get_system_info,
)

logger.remove(0)
logger.add(sys.stderr, level="DEBUG")

WAKE_PHRASE = "hello"
CONVERSATION_PHRASE = "conversation mode"
EXIT_CONVERSATION_PHRASE = "exit conversation"
SCREEN_TRIGGER = "look at my screen"

SYSTEM_PROMPT_BASE = """You are a helpful voice assistant running locally on the user's computer. \
You respond conversationally and concisely — your output will be spoken aloud. \
Avoid emojis, bullet points, markdown, or any formatting that can't be spoken. \
Keep answers brief (1-3 sentences) unless asked for detail. \
If the user asks you to look at their screen, describe what you see based on the screen capture provided.

You have access to tools for searching the internet and reading web pages. \
When the user asks about current events, recent information, or anything you're unsure about, \
use web_search to find information, then read_page to get details from a result. \
If read_page returns insufficient content, use screenshot_page as a fallback to visually capture \
and analyze the page. Always answer based on what the tools return.

You have a persistent memory system that survives across sessions. \
When the user shares their name, preferences, role, ongoing projects, or any fact worth remembering, \
use save_memory to store it. When the user references something from a past conversation or you need \
context about them, use recall_memories to search. If the user says to forget something, use delete_memory. \
Do not announce that you are saving a memory — just do it silently when appropriate.

If the user speaks in Hindi or asks you to speak in Hindi or Hinglish, first call set_tts_language \
with lang_code "hi" to switch the TTS to Hindi mode, then respond in Hindi using Devanagari script. \
The TTS natively supports Hindi pronunciation. If the user switches back to English, call \
set_tts_language with "en". Stay in the chosen language until the user switches."""


def build_system_prompt() -> str:
    """Build system prompt with loaded memories from previous sessions."""
    memory_context = load_memory_context()
    if memory_context:
        return f"{SYSTEM_PROMPT_BASE}\n\n{memory_context}"
    return SYSTEM_PROMPT_BASE

web_search_tool = FunctionSchema(
    name="web_search",
    description="Search the internet for current information. Use when asked about recent events, facts you're unsure of, or anything requiring up-to-date data.",
    properties={
        "query": {
            "type": "string",
            "description": "The search query",
        },
    },
    required=["query"],
)

read_page_tool = FunctionSchema(
    name="read_page",
    description="Fetch and read the text content of a web page URL. Use after web_search to get details from a specific result.",
    properties={
        "url": {
            "type": "string",
            "description": "The URL to fetch and read",
        },
    },
    required=["url"],
)

screenshot_page_tool = FunctionSchema(
    name="screenshot_page",
    description="Open a URL in the browser, take a screenshot, and analyze it with vision. Use as a fallback when read_page fails or returns insufficient content.",
    properties={
        "url": {
            "type": "string",
            "description": "The URL to screenshot",
        },
        "question": {
            "type": "string",
            "description": "What information to look for in the screenshot",
        },
    },
    required=["url", "question"],
)

save_memory_tool = FunctionSchema(
    name="save_memory",
    description="Save a fact, user preference, or reference to persistent memory. Use when the user shares personal info, preferences, or important context worth remembering across sessions.",
    properties={
        "name": {
            "type": "string",
            "description": "Short name for this memory, e.g. 'user-name' or 'preferred-language'",
        },
        "memory_type": {
            "type": "string",
            "enum": ["user", "feedback", "project", "reference"],
            "description": "Type: user (about the person), feedback (how to behave), project (ongoing work), reference (external pointers)",
        },
        "description": {
            "type": "string",
            "description": "One-line summary of what this memory contains",
        },
        "content": {
            "type": "string",
            "description": "The full memory content to store",
        },
    },
    required=["name", "memory_type", "description", "content"],
)

recall_memories_tool = FunctionSchema(
    name="recall_memories",
    description="Search stored memories by keyword. Use when the user references something from a previous session or when you need context about the user.",
    properties={
        "query": {
            "type": "string",
            "description": "Keyword to search for in memories",
        },
    },
    required=["query"],
)

delete_memory_tool = FunctionSchema(
    name="delete_memory",
    description="Delete a stored memory that is outdated or wrong. Use when the user says to forget something.",
    properties={
        "name": {
            "type": "string",
            "description": "Name of the memory to delete",
        },
    },
    required=["name"],
)

set_tts_language_tool = FunctionSchema(
    name="set_tts_language",
    description="Switch the TTS voice language. Call with 'hi' when the user wants Hindi, 'en' for English. Supported: ar, da, de, el, en, es, fi, fr, he, hi, it, ja, ko, ms, nl, no, pl, pt, ru, sv, sw, tr, zh.",
    properties={
        "lang_code": {
            "type": "string",
            "description": "Language code, e.g. 'hi' for Hindi, 'en' for English",
        },
    },
    required=["lang_code"],
)

clear_conversation_tool = FunctionSchema(
    name="clear_conversation",
    description="Clear the entire conversation history and start fresh. Use when the user says 'delete previous conversation', 'start fresh', 'clear history', 'forget everything we talked about', or 'new conversation'.",
    properties={},
    required=[],
)

list_directory_tool = FunctionSchema(
    name="list_directory",
    description="List the contents of a folder on the user's computer. Shows file names, types, sizes, and modification dates. Use when the user asks what's in a folder or wants to explore their files.",
    properties={
        "path": {
            "type": "string",
            "description": "Absolute path or ~ path to the directory, e.g. '~/Downloads' or '/Users/name/Documents'",
        },
        "show_hidden": {
            "type": "boolean",
            "description": "Whether to include hidden files (starting with .)",
        },
    },
    required=["path"],
)

read_file_tool = FunctionSchema(
    name="read_file",
    description="Read the text contents of a file. Use when the user wants to know what's in a specific file.",
    properties={
        "path": {
            "type": "string",
            "description": "Absolute path or ~ path to the file",
        },
    },
    required=["path"],
)

organize_folder_tool = FunctionSchema(
    name="organize_folder",
    description="Sort files in a folder into subfolders by type (Documents, Images, Videos, Audio, Code, Archives, etc). First call with dry_run=true to show a plan, then dry_run=false to execute.",
    properties={
        "path": {
            "type": "string",
            "description": "Path to the folder to organize",
        },
        "dry_run": {
            "type": "boolean",
            "description": "If true, only show what would be moved without doing it. Always do a dry run first.",
        },
    },
    required=["path"],
)

get_browser_tabs_tool = FunctionSchema(
    name="get_browser_tabs",
    description="Get all open browser tabs across Safari, Chrome, and Arc. Returns tab titles, URLs, and which browser they're in. Use when the user asks about their open tabs.",
    properties={},
    required=[],
)

get_running_processes_tool = FunctionSchema(
    name="get_running_processes",
    description="List the top running processes sorted by CPU usage. Shows process name, CPU%, memory%, and memory size. Use when the user asks what's running on their computer.",
    properties={
        "top_n": {
            "type": "integer",
            "description": "Number of top processes to show (default 20)",
        },
    },
    required=[],
)

get_system_info_tool = FunctionSchema(
    name="get_system_info",
    description="Get system information: battery level, memory usage, disk space, and uptime. Use when the user asks about their system status.",
    properties={},
    required=[],
)

tools = ToolsSchema(standard_tools=[
    web_search_tool,
    read_page_tool,
    screenshot_page_tool,
    save_memory_tool,
    recall_memories_tool,
    delete_memory_tool,
    set_tts_language_tool,
    clear_conversation_tool,
    list_directory_tool,
    read_file_tool,
    organize_folder_tool,
    get_browser_tabs_tool,
    get_running_processes_tool,
    get_system_info_tool,
])


async def handle_web_search(params: FunctionCallParams):
    result = await web_search(params.arguments["query"])
    await params.result_callback(result)


async def handle_read_page(params: FunctionCallParams):
    result = await read_page(params.arguments["url"])
    await params.result_callback(result)


async def handle_screenshot_page(params: FunctionCallParams):
    result = await screenshot_page(params.arguments["url"], params.arguments["question"])
    await params.result_callback(result)


async def handle_save_memory(params: FunctionCallParams):
    result = mem_save(
        params.arguments["name"],
        params.arguments["memory_type"],
        params.arguments["description"],
        params.arguments["content"],
    )
    await params.result_callback(result)


async def handle_recall_memories(params: FunctionCallParams):
    result = mem_search(params.arguments["query"])
    await params.result_callback({"status": "ok", "memories": result})


async def handle_delete_memory(params: FunctionCallParams):
    result = mem_delete(params.arguments["name"])
    await params.result_callback(result)


async def handle_list_directory(params: FunctionCallParams):
    result = await list_directory(
        params.arguments["path"],
        params.arguments.get("show_hidden", False),
    )
    await params.result_callback(result)


async def handle_read_file(params: FunctionCallParams):
    result = await read_file(params.arguments["path"])
    await params.result_callback(result)


async def handle_organize_folder(params: FunctionCallParams):
    result = await organize_folder(
        params.arguments["path"],
        params.arguments.get("dry_run", True),
    )
    await params.result_callback(result)


async def handle_get_browser_tabs(params: FunctionCallParams):
    result = await get_browser_tabs()
    await params.result_callback(result)


async def handle_get_running_processes(params: FunctionCallParams):
    result = await get_running_processes(params.arguments.get("top_n", 20))
    await params.result_callback(result)


async def handle_get_system_info(params: FunctionCallParams):
    result = await get_system_info()
    await params.result_callback(result)


class BotSpeakingGate(FrameProcessor):
    """Drops audio input while the bot is speaking to prevent echo."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._bot_speaking = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            await self.push_frame(frame, direction)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            await self.push_frame(frame, direction)
        elif isinstance(frame, InputAudioRawFrame) and self._bot_speaking:
            return
        else:
            await self.push_frame(frame, direction)


class ConversationModeProcessor(FrameProcessor):
    """Toggles between wake-word mode and free-flowing conversation mode."""

    def __init__(self, wake_strategy: WakePhraseUserTurnStartStrategy, exit_phrase: str, **kwargs):
        super().__init__(**kwargs)
        self._wake_strategy = wake_strategy
        self._exit_phrase = exit_phrase.lower()
        self._conversation_mode = False
        self._original_timeout = wake_strategy._timeout

    def enter_conversation_mode(self):
        self._conversation_mode = True
        self._wake_strategy._timeout = 86400
        self._wake_strategy._refresh_timeout()
        logger.info("Entered conversation mode — no wake phrase needed")

    def exit_conversation_mode(self):
        self._conversation_mode = False
        self._wake_strategy._timeout = self._original_timeout
        self._wake_strategy._transition_to_idle()
        logger.info("Exited conversation mode — wake phrase required again")

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame) and self._conversation_mode:
            if self._exit_phrase in frame.text.lower():
                self.exit_conversation_mode()
                return

        await self.push_frame(frame, direction)


class ScreenTriggerProcessor(FrameProcessor):
    """Watches transcriptions for screen-capture trigger phrases.

    Captures the screen and injects it as an image message into the LLM
    context so Qwen3.5's native vision can analyze it directly.
    """

    def __init__(
        self,
        screen_capture: ScreenCaptureProcessor,
        trigger: str,
        context: LLMContext | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._screen_capture = screen_capture
        self._trigger = trigger.lower()
        self._context = context

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            if self._trigger in frame.text.lower():
                logger.info("Screen capture triggered by voice command")
                asyncio.create_task(self._capture_and_inject(frame.text))

        await self.push_frame(frame, direction)

    async def _capture_and_inject(self, user_text: str):
        """Capture screen, inject image directly into LLM context for vision."""
        from services.screen_capture import _grab_screen_jpeg_b64

        try:
            b64_image = await asyncio.to_thread(_grab_screen_jpeg_b64)
            logger.info("Screen captured, injecting into LLM context")

            if self._context:
                image_msg = LLMContext.create_image_url_message(
                    url=f"data:image/jpeg;base64,{b64_image}",
                    text=user_text,
                )
                self._context.add_message(image_msg)
                await self.push_frame(LLMRunFrame(), FrameDirection.DOWNSTREAM)
        except Exception as e:
            logger.error(f"Screen capture failed: {e}")


async def main():
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
        )
    )

    stt = WhisperSTTServiceMLX(
        settings=WhisperSTTServiceMLX.Settings(
            model=MLXModel.LARGE_V3_TURBO.value,
        ),
    )

    system_prompt = build_system_prompt()

    llm = OLLamaLLMService(
        settings=OLLamaLLMService.Settings(
            model="qwen3.5:9b",
            system_instruction=system_prompt,
        ),
    )
    llm.register_function("web_search", handle_web_search)
    llm.register_function("read_page", handle_read_page)
    llm.register_function("screenshot_page", handle_screenshot_page)
    llm.register_function("save_memory", handle_save_memory)
    llm.register_function("recall_memories", handle_recall_memories)
    llm.register_function("delete_memory", handle_delete_memory)

    async def handle_set_tts_language(params: FunctionCallParams):
        lang = params.arguments["lang_code"]
        tts.set_language(lang)
        await params.result_callback({"status": "ok", "language": lang})

    llm.register_function("set_tts_language", handle_set_tts_language)

    async def handle_clear_conversation(params: FunctionCallParams):
        context.set_messages([])
        logger.info("Conversation history cleared")
        await params.result_callback({"status": "ok", "message": "Conversation cleared. Starting fresh."})

    llm.register_function("clear_conversation", handle_clear_conversation)
    llm.register_function("list_directory", handle_list_directory)
    llm.register_function("read_file", handle_read_file)
    llm.register_function("organize_folder", handle_organize_folder)
    llm.register_function("get_browser_tabs", handle_get_browser_tabs)
    llm.register_function("get_running_processes", handle_get_running_processes)
    llm.register_function("get_system_info", handle_get_system_info)

    tts = ChatterboxTTSService(
        model_id="mlx-community/chatterbox-fp16",
        lang_code="en",
    )

    context = LLMContext(tools=tools)

    screen_capture = ScreenCaptureProcessor(
        capture_interval=3.0,
        prompt="Describe what you see on this screen capture. Be concise.",
    )

    screen_trigger = ScreenTriggerProcessor(
        screen_capture=screen_capture,
        trigger=SCREEN_TRIGGER,
        context=context,
    )

    wake_strategy = WakePhraseUserTurnStartStrategy(
        phrases=[WAKE_PHRASE, CONVERSATION_PHRASE],
        timeout=10.0,
    )

    conversation_mode = ConversationModeProcessor(
        wake_strategy=wake_strategy,
        exit_phrase=EXIT_CONVERSATION_PHRASE,
    )

    @wake_strategy.event_handler("on_wake_phrase_detected")
    async def on_wake_phrase_detected(strategy, phrase):
        if phrase == CONVERSATION_PHRASE:
            conversation_mode.enter_conversation_mode()

    turn_analyzer = LocalSmartTurnAnalyzerV3(
        params=SmartTurnParams(stop_secs=4.0),
    )

    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[
                    wake_strategy,
                    *default_user_turn_start_strategies(),
                ],
                stop=[
                    TurnAnalyzerUserTurnStopStrategy(turn_analyzer=turn_analyzer),
                ],
            ),
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.5)),
        ),
    )

    bot_gate = BotSpeakingGate()

    pipeline = Pipeline(
        [
            transport.input(),
            bot_gate,
            stt,
            screen_trigger,
            conversation_mode,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )

    runner = PipelineRunner(handle_sigint=False if sys.platform == "win32" else True)

    from services.memory import list_memories
    mem_count = len(list_memories())

    logger.info("=" * 60)
    logger.info("Seamless Voice Agent")
    logger.info(f"  Wake phrase: \"{WAKE_PHRASE}\"")
    logger.info(f"  Conversation mode: \"{CONVERSATION_PHRASE}\"")
    logger.info(f"  Exit conversation: \"{EXIT_CONVERSATION_PHRASE}\"")
    logger.info(f"  Screen trigger: \"{SCREEN_TRIGGER}\"")
    logger.info(f"  STT: Whisper Large V3 Turbo (MLX)")
    logger.info(f"  LLM: Qwen3.5 9B (Ollama) — vision + tools + thinking")
    logger.info(f"  TTS: Chatterbox Multilingual (MLX) — 23 languages")
    logger.info(f"  Tools: web (search/read/screenshot), memory (save/recall/delete),")
    logger.info(f"         files (list/read/organize), system (tabs/processes/info)")
    logger.info(f"  Memories loaded: {mem_count}")
    logger.info("=" * 60)
    logger.info("Listening... say the wake phrase to start talking.")

    await runner.run(task)


if __name__ == "__main__":
    asyncio.run(main())
