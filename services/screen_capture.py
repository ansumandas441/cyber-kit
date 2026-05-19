import asyncio
import base64
import io
import time

from loguru import logger
from PIL import Image

from pipecat.frames.frames import Frame, UserImageRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

try:
    import mss
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error("Install mss: pip install mss")
    raise Exception(f"Missing module: {e}")


def _grab_screen_jpeg_b64() -> str:
    """Capture the screen and return a base64-encoded JPEG string."""
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        screenshot = sct.grab(monitor)
        img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)

    img.thumbnail((1024, 768), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class ScreenCaptureProcessor(FrameProcessor):
    """Captures the screen and injects it as a vision frame when triggered."""

    def __init__(
        self,
        *,
        capture_interval: float = 5.0,
        max_size: tuple[int, int] = (1024, 768),
        prompt: str = "Describe what you see on the screen. Be concise.",
        auto_capture: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._capture_interval = capture_interval
        self._max_size = max_size
        self._prompt = prompt
        self._auto_capture = auto_capture
        self._last_capture = 0.0
        self._capture_task = None

    def _grab_screen(self) -> tuple[bytes, tuple[int, int]]:
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            screenshot = sct.grab(monitor)
            img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)

        img.thumbnail(self._max_size, Image.Resampling.LANCZOS)
        return img.tobytes(), img.size

    async def capture_screen(self) -> UserImageRawFrame | None:
        now = time.time()
        if now - self._last_capture < self._capture_interval:
            return None

        self._last_capture = now

        try:
            image_bytes, size = await asyncio.to_thread(self._grab_screen)
            return UserImageRawFrame(
                image=image_bytes,
                size=size,
                format="RGB",
                text=self._prompt,
            )
        except Exception as e:
            logger.error(f"Screen capture failed: {e}")
            return None

    async def trigger_capture(self):
        frame = await self.capture_screen()
        if frame:
            await self.push_frame(frame, FrameDirection.DOWNSTREAM)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
