import importlib.util
from pathlib import Path
import sys
import types

import torch
import torch.nn.functional as F


comfy = types.ModuleType("comfy")
comfy_utils = types.ModuleType("comfy.utils")
comfy_utils.common_upscale = lambda samples, width, height, method, crop: F.interpolate(
    samples, size=(height, width), mode="bilinear", align_corners=False)
comfy.utils = comfy_utils
minimax = types.ModuleType("comfy.text_encoders.minimax")
minimax.MiniMaxH3Tokenizer = type("MiniMaxH3Tokenizer", (), {})
latest = types.ModuleType("comfy_api.latest")
latest.ComfyExtension = type("ComfyExtension", (), {})
latest.io = types.SimpleNamespace(ComfyNode=type("ComfyNode", (), {}))
sys.modules["comfy"] = comfy
sys.modules["comfy.utils"] = comfy_utils
sys.modules["comfy.text_encoders"] = types.ModuleType("comfy.text_encoders")
sys.modules["comfy.text_encoders.minimax"] = minimax
sys.modules["comfy_api"] = types.ModuleType("comfy_api")
sys.modules["comfy_api.latest"] = latest


MODULE_PATH = Path(__file__).parents[1] / "__init__.py"
SPEC = importlib.util.spec_from_file_location("minimax_h3_timed_references", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class RecordingTokenizer:
    def __init__(self):
        self.calls = []

    def tokenize_with_weights(self, text, return_word_ids=False, **kwargs):
        call = (text, return_word_ids, kwargs)
        self.calls.append(call)
        return call


def test_non_ref2va_tokenization_is_unchanged():
    base = RecordingTokenizer()
    image = torch.zeros((1, 32, 32, 3))
    tokenizer = MODULE._MiniMaxH3TimedReferenceTokenizer(base, [{
        "prompt_tag": "face",
        "time_seconds": 2.0,
        "image": image,
    }])

    tokenizer.tokenize_with_weights("#face", images=[image])

    text, _, kwargs = base.calls[0]
    assert text == "#face"
    assert kwargs == {"images": [image]}


def test_ref2va_appends_timed_items_and_resolves_prompt_tags():
    base = RecordingTokenizer()
    face = torch.zeros((1, 32, 64, 3))
    wardrobe = torch.ones((1, 64, 32, 3))
    tokenizer = MODULE._MiniMaxH3TimedReferenceTokenizer(base, [
        {"prompt_tag": "face", "time_seconds": 1.5, "image": face},
        {"prompt_tag": "wardrobe", "time_seconds": 4.0, "image": wardrobe},
    ])
    native = [
        {"type": "image", "data": face},
        {"type": "video", "data": face.expand(2, -1, -1, -1)},
        {"type": "audio"},
    ]

    tokenizer.tokenize_with_weights(
        "Keep #face, then reveal #wardrobe. Do not replace #face_detail.",
        minimax_ref_items=native,
    )

    text, _, kwargs = base.calls[0]
    assert text == "Keep <Video 2>, then reveal <Video 3>. Do not replace #face_detail."
    items = kwargs["minimax_ref_items"]
    assert items[:3] == native
    assert items[3]["type"] == "video"
    assert items[3]["data"].shape == (2, 32, 64, 3)
    assert items[3]["timestamps"] == [1.5, 1.5]
    assert items[4]["timestamps"] == [4.0, 4.0]


def test_reference_resize_preserves_aspect_and_rgb():
    image = torch.zeros((1, 100, 200, 4))

    resized = MODULE._resize_reference_image(image, "512")

    assert resized.shape[0] == 1
    assert resized.shape[-1] == 3
    assert resized.shape[1] % 32 == 0
    assert resized.shape[2] % 32 == 0
    assert abs((resized.shape[2] / resized.shape[1]) - 2.0) < 0.1
