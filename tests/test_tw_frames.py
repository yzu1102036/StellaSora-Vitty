"""Optional read-only regression on locally recorded TW game frames."""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from stellasora_vita.maa_bridge import _ensure_substrate_importable


@pytest.mark.parametrize("scene,node", [
    ("shop-main", "星塔_节点_进入商店_agent"),
    ("offer", "星塔_节点_进入潜能选择_agent"),
    ("event_decision", "星塔_节点_进入对话选择_agent"),
])
def test_tw_screen_recognition(scene: str, node: str) -> None:
    folder = os.getenv("VITTY_TW_FRAMES")
    if not folder:
        pytest.skip("Set VITTY_TW_FRAMES to a local tower-v2 folder")
    files = sorted(f for f in Path(folder).rglob(f"*-{scene}.png")
                   if f.stem.partition("-")[2] == scene)[:20]
    assert files, f"No {scene} screenshots found"
    root = _ensure_substrate_importable()
    from runtime.maa_engine import StandaloneMaaEngine
    from maa.controller import CustomController
    from maa.tasker import Tasker

    class FrameController(CustomController):
        image: np.ndarray

        def connect(self):
            return True

        def request_uuid(self):
            return "tw-offline"

        def screencap(self):
            return self.image

        def deny(self, *args):
            return False

        start_app = stop_app = click = swipe = input_text = deny
        touch_down = touch_move = touch_up = click_key = key_down = key_up = deny

    resource = StandaloneMaaEngine(project_root=root).build_resource(lang="tw")
    controller = FrameController()
    assert controller.post_connection().wait().succeeded
    tasker = Tasker()
    assert tasker.bind(resource, controller)
    # Keep the original recognizer and ROI, but never run actions or transitions.
    override = {node: {
        "action": {"type": "DoNothing"}, "next": [], "on_error": [],
        "timeout": 500, "post_delay": 0, "post_wait_freezes": 0,
    }}
    for path in files:
        controller.image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert controller.image is not None, path.name
        assert tasker.post_task(node, override).wait().succeeded, path.name
