import importlib.util
from fractions import Fraction
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F


comfy = types.ModuleType("comfy")
comfy_utils = types.ModuleType("comfy.utils")
comfy_utils.common_upscale = lambda samples, width, height, method, crop: F.interpolate(
    samples, size=(height, width), mode="bilinear", align_corners=False)
comfy.utils = comfy_utils
minimax = types.ModuleType("comfy.text_encoders.minimax")
minimax.MiniMaxH3Tokenizer = type("MiniMaxH3Tokenizer", (), {})
minimax.VISION_START = 151652
minimax.VISION_END = 151653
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


class SegmentTokenizer:
    def __init__(self):
        self.text = []

    def tokenize_with_weights(self, text, **_kwargs):
        self.text.append(text)
        return [[("text:" + text, 1.0)]]


class ExactTokenizer:
    def __init__(self):
        self.qwen3vl_32b = SegmentTokenizer()

    @staticmethod
    def _vision_entry(data, video_block=False):
        return {"type": "image", "data": data, "minimax_video_block": video_block}

    def tokenize_with_weights(self, _text, _return_word_ids=False, **_kwargs):
        return {"qwen3vl_32b": [[("native", 1.0)]]}


def test_non_ref2va_tokenization_is_unchanged():
    base = RecordingTokenizer()
    image = torch.zeros((1, 32, 32, 3))
    tokenizer = MODULE._MiniMaxH3QwenReferenceTokenizer(base, [{
        "type": "image",
        "prompt_tag": "face",
        "image": image,
    }])

    tokenizer.tokenize_with_weights("#face", images=[image])

    text, _, kwargs = base.calls[0]
    assert text == "#face"
    assert kwargs == {"images": [image]}


def test_ref2va_appends_timed_and_untimed_items_and_resolves_prompt_tags():
    base = RecordingTokenizer()
    face = torch.zeros((1, 32, 64, 3))
    wardrobe = torch.ones((1, 64, 32, 3))
    tokenizer = MODULE._MiniMaxH3QwenReferenceTokenizer(base, [
        {
            "type": "video",
            "prompt_tag": "face",
            "frames": face.expand(2, -1, -1, -1),
            "timestamps": [1.5, 1.5],
        },
        {"type": "image", "prompt_tag": "wardrobe", "image": wardrobe},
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
    assert text == "Keep <Video 2>, then reveal <Picture 2>. Do not replace #face_detail."
    items = kwargs["minimax_ref_items"]
    assert items[:3] == native
    assert items[3]["type"] == "video"
    assert items[3]["data"].shape == (2, 32, 64, 3)
    assert items[3]["timestamps"] == [1.5, 1.5]
    assert items[4]["type"] == "image"
    assert items[4]["data"].shape == (1, 64, 32, 3)
    assert "timestamps" not in items[4]


def test_qwen_picture_and_timed_video_use_independent_native_numbering():
    base = RecordingTokenizer()
    image = torch.zeros((1, 32, 32, 3))
    tokenizer = MODULE._MiniMaxH3QwenReferenceTokenizer(base, [
        {"type": "image", "prompt_tag": "first", "image": image},
        {
            "type": "video",
            "prompt_tag": "moment",
            "frames": image.expand(2, -1, -1, -1),
            "timestamps": [2.0, 2.0],
        },
        {"type": "image", "prompt_tag": "second", "image": image},
    ])

    tokenizer.tokenize_with_weights(
        "#first #moment #second",
        minimax_ref_items=[
            {"type": "image", "data": image},
            {"type": "video", "data": image.expand(2, -1, -1, -1)},
        ],
    )

    text, _, kwargs = base.calls[0]
    assert text == "<Picture 2> <Video 2> <Picture 3>"
    assert [item["type"] for item in kwargs["minimax_ref_items"]] == [
        "image", "video", "image", "video", "image",
    ]


def test_exact_qwen_picture_uses_one_untimed_vision_block():
    base = ExactTokenizer()
    image = torch.zeros((1, 32, 32, 3))
    tokenizer = MODULE._MiniMaxH3QwenReferenceTokenizer(base, [{
        "type": "image",
        "prompt_tag": "hero",
        "image": image,
    }])

    result = tokenizer.tokenize_with_weights("Keep #hero recognizable.", minimax_ref_items=[])

    assert "<Picture 1>: " in base.qwen3vl_32b.text
    assert "Keep <Picture 1> recognizable." in base.qwen3vl_32b.text
    vision_entries = [
        entry[0] for entry in result["qwen3vl_32b"][0]
        if isinstance(entry[0], dict)
    ]
    assert len(vision_entries) == 1
    assert vision_entries[0]["data"] is image
    assert not vision_entries[0]["minimax_video_block"]


def test_ref2va_preserves_precise_timed_reference_timestamp_text():
    base = ExactTokenizer()
    frames = torch.zeros((2, 32, 32, 3))
    tokenizer = MODULE._MiniMaxH3TimedReferenceTokenizer(base, [{
        "prompt_tag": "motion",
        "frames": frames,
        "timestamps": [Fraction(0, 1), Fraction(1, 30)],
    }])

    result = tokenizer.tokenize_with_weights("Follow #motion exactly.", minimax_ref_items=[])

    assert "<0.016667 seconds>" in base.qwen3vl_32b.text
    assert "Follow <Video 1> exactly." in base.qwen3vl_32b.text
    entries = result["qwen3vl_32b"][0]
    assert any(isinstance(entry[0], dict) and entry[0]["minimax_video_block"] for entry in entries)


def test_reference_resize_preserves_aspect_and_rgb():
    image = torch.zeros((1, 100, 200, 4))

    resized = MODULE._resize_reference_image(image, "512")

    assert resized.shape[0] == 1
    assert resized.shape[-1] == 3
    assert resized.shape[1] % 32 == 0
    assert resized.shape[2] % 32 == 0
    assert abs((resized.shape[2] / resized.shape[1]) - 2.0) < 0.1


def test_reference_resize_supports_qwen_minimum_size_option():
    image = torch.zeros((1, 64, 64, 3))

    resized = MODULE._resize_reference_image(image, "64")

    assert resized.shape == (1, 64, 64, 3)


def test_timed_video_is_sampled_at_two_fps_and_shifted_to_target_time():
    video = torch.arange(49, dtype=torch.float32).view(49, 1, 1, 1).expand(-1, 32, 64, 3)

    frames, timestamps = MODULE._prepare_timed_video(
        video,
        source_fps=24.0,
        target_start_seconds=3.0,
        image_size="source",
    )

    assert frames.shape == (5, 32, 64, 3)
    assert frames[:, 0, 0, 0].tolist() == [0.0, 12.0, 24.0, 36.0, 48.0]
    assert timestamps == [3.0, 3.5, 4.0, 4.5, 5.0]


def test_timed_video_can_be_sampled_at_four_fps():
    video = torch.arange(49, dtype=torch.float32).view(49, 1, 1, 1).expand(-1, 32, 64, 3)

    frames, timestamps = MODULE._prepare_timed_video(
        video,
        source_fps=24.0,
        target_start_seconds=3.0,
        image_size="source",
        analysis_fps=4.0,
    )

    assert frames.shape == (9, 32, 64, 3)
    assert frames[:, 0, 0, 0].tolist() == [0.0, 6.0, 12.0, 18.0, 24.0, 30.0, 36.0, 42.0, 48.0]
    assert timestamps == [3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0]


def test_timed_video_rejects_clips_longer_than_qwen_reference_limit():
    video = torch.zeros((361, 8, 8, 3))

    try:
        MODULE._prepare_timed_video(video, 24.0, 0.0, "source")
    except ValueError as error:
        assert "limited to 15 seconds" in str(error)
    else:
        raise AssertionError("Expected an overlength timed video to be rejected")


def test_timed_video_supports_analysis_rates_above_eight_fps():
    video = torch.zeros((24, 8, 8, 3))

    frames, timestamps = MODULE._prepare_timed_video(
        video,
        source_fps=24.0,
        target_start_seconds=0.0,
        image_size="source",
        analysis_fps=12.0,
    )

    assert frames.shape[0] == 12
    assert [float(value) for value in timestamps] == pytest.approx([index / 12.0 for index in range(12)])


def test_timed_video_rejects_analysis_rate_above_source_rate():
    video = torch.zeros((24, 8, 8, 3))

    try:
        MODULE._prepare_timed_video(video, 24.0, 0.0, "source", analysis_fps=30.0)
    except ValueError as error:
        assert "cannot exceed source_fps" in str(error)
    else:
        raise AssertionError("Expected analysis above the source rate to be rejected")


def test_pts_sampling_selects_nearest_real_presentation_frame():
    indices = MODULE._nearest_sample_indices(
        [Fraction(0), Fraction(1, 10), Fraction(2, 5), Fraction(11, 20), Fraction(1)],
        analysis_fps=2,
    )

    assert indices == [0, 3, 4]


def test_core_video_path_stream_uses_pts_and_materializes_only_selected_frames(monkeypatch):
    converted_pts = []

    class FakeFrame:
        time_base = Fraction(1, 10)

        def __init__(self, pts):
            self.pts = pts

        def to_ndarray(self, format):
            assert format == "rgb24"
            converted_pts.append(self.pts)
            return np.full((32, 32, 3), self.pts, dtype=np.uint8)

    class FakeStream:
        type = "video"
        time_base = Fraction(1, 10)

    class FakeContainer:
        streams = [FakeStream()]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def decode(self, _stream):
            return iter(FakeFrame(pts) for pts in [0, 1, 4, 5, 10])

    fake_av = types.SimpleNamespace(open=lambda _source, mode: FakeContainer())
    monkeypatch.setitem(sys.modules, "av", fake_av)

    class FakeVideo:
        @staticmethod
        def get_frame_rate():
            return Fraction(10)

        @staticmethod
        def get_duration():
            return 1.1

        @staticmethod
        def get_stream_source():
            return "fake-video.mp4"

        @staticmethod
        def get_active_trim_window():
            return 0.0, 0.0

    frames, timestamps = MODULE._prepare_timed_core_video(
        FakeVideo(), target_start_seconds=2.0, image_size="source", analysis_fps=2.0)

    assert converted_pts == [0, 5, 10]
    assert frames.shape == (3, 32, 32, 3)
    assert timestamps == [Fraction(2), Fraction(5, 2), Fraction(3)]


def test_reference_timestamp_validation_rejects_reverse_order():
    with pytest.raises(ValueError, match="earliest to latest"):
        MODULE._validate_reference_timestamps([0.5, 0.25], 2)
