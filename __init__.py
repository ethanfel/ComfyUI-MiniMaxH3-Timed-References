# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Ethanfel

import math
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

import comfy.utils
from comfy.text_encoders.minimax import MiniMaxH3Tokenizer, VISION_END, VISION_START
from comfy_api.latest import ComfyExtension, io


QWEN_REFERENCE_IMAGE_SIZES = (
    "64", "96", "128", "192", "256", "384", "512", "768", "1024", "1280", "source"
)
TIMED_REFERENCE_IMAGE_SIZES = QWEN_REFERENCE_IMAGE_SIZES
QWEN_VIDEO_FPS = 2.0
MAX_QWEN_VIDEO_SECONDS = 15.0
TIMESTAMP_DECIMAL_PLACES = 6


def _normalize_prompt_tag(prompt_tag):
    prompt_tag = str(prompt_tag).strip().removeprefix("#")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", prompt_tag):
        raise ValueError("Prompt tags must start with a letter and contain only letters, numbers, _ or -.")
    return prompt_tag


def _resize_reference_frames(frames, image_size):
    if frames.ndim != 4 or frames.shape[0] < 1 or frames.shape[-1] < 3:
        raise ValueError("Timed references require an IMAGE frame batch.")

    frames = frames[..., :3]
    if image_size == "source":
        return frames

    target_area_edge = int(image_size)
    source_height, source_width = frames.shape[1], frames.shape[2]
    scale = math.sqrt((target_area_edge * target_area_edge) / (source_width * source_height))
    target_width = max(32, round(source_width * scale / 32) * 32)
    target_height = max(32, round(source_height * scale / 32) * 32)
    samples = frames.movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, target_width, target_height, "lanczos", "disabled")
    return samples.movedim(1, -1)


def _resize_reference_image(image, image_size):
    if image.ndim != 4 or image.shape[0] < 1:
        raise ValueError("Qwen image references require an IMAGE input.")
    return _resize_reference_frames(image[:1], image_size)


def _time_fraction(value, field_name="timestamp"):
    if isinstance(value, Fraction):
        result = value
    elif isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("{} must be finite.".format(field_name))
        result = Fraction(value)
    else:
        try:
            decimal_value = Decimal(str(value).strip())
        except (InvalidOperation, ValueError):
            raise ValueError("{} must be a finite number.".format(field_name)) from None
        if not decimal_value.is_finite():
            raise ValueError("{} must be finite.".format(field_name))
        result = Fraction(decimal_value)
    return result


def _format_timestamp(value):
    value = _time_fraction(value)
    if value < 0:
        raise ValueError("Reference timestamps must be non-negative.")
    rendered = "{:.{}f}".format(float(value), TIMESTAMP_DECIMAL_PLACES).rstrip("0").rstrip(".")
    return rendered or "0"


def _validate_reference_timestamps(timestamps, frame_count):
    if timestamps is None or len(timestamps) != frame_count:
        raise ValueError("Timed-reference timestamp count must match its frame count.")
    normalized = [_time_fraction(value) for value in timestamps]
    if any(value < 0 for value in normalized):
        raise ValueError("Reference timestamps must be non-negative.")
    if any(current < previous for previous, current in zip(normalized, normalized[1:])):
        raise ValueError("Reference timestamps must be ordered from earliest to latest.")
    return normalized


def _nearest_sample_indices(timestamps, analysis_fps):
    timestamps = [_time_fraction(value, "Video frame timestamp") for value in timestamps]
    if len(timestamps) < 2:
        raise ValueError("Timed video references require at least two timestamped frames.")
    if any(current <= previous for previous, current in zip(timestamps, timestamps[1:])):
        raise ValueError("Video presentation timestamps must be strictly increasing.")

    analysis_fps = _time_fraction(analysis_fps, "Video analysis_fps")
    if analysis_fps <= 0:
        raise ValueError("Video analysis_fps must be finite and greater than zero.")
    step = Fraction(1, 1) / analysis_fps
    relative = [value - timestamps[0] for value in timestamps]
    selected = []
    target = Fraction(0, 1)
    right = 0
    while target <= relative[-1]:
        while right < len(relative) and relative[right] < target:
            right += 1
        if right == 0:
            index = 0
        elif right >= len(relative):
            index = len(relative) - 1
        else:
            previous = right - 1
            index = previous if target - relative[previous] <= relative[right] - target else right
        if not selected or index != selected[-1]:
            selected.append(index)
        target += step
    return selected


def _prepare_timed_video(video_frames, source_fps, target_start_seconds, image_size, analysis_fps=QWEN_VIDEO_FPS):
    if video_frames.ndim != 4 or video_frames.shape[0] < 2 or video_frames.shape[-1] < 3:
        raise ValueError("Timed video references require an IMAGE batch containing at least two frames.")

    source_fps = _time_fraction(source_fps, "Video source_fps")
    target_start_seconds = _time_fraction(target_start_seconds, "Video target_start_seconds")
    analysis_fps = _time_fraction(analysis_fps, "Video analysis_fps")
    if source_fps <= 0:
        raise ValueError("Video source_fps must be finite and greater than zero.")
    if target_start_seconds < 0:
        raise ValueError("Video target_start_seconds must be finite and non-negative.")
    if analysis_fps <= 0:
        raise ValueError("Video analysis_fps must be finite and greater than zero.")
    if analysis_fps > source_fps:
        raise ValueError("Video analysis_fps cannot exceed source_fps because no additional source frames exist.")

    source_duration = Fraction(video_frames.shape[0], 1) / source_fps
    if source_duration > MAX_QWEN_VIDEO_SECONDS:
        raise ValueError(
            "Timed video references are limited to {:.0f} seconds; trim this clip before connecting it."
            .format(MAX_QWEN_VIDEO_SECONDS)
        )

    source_timestamps = [Fraction(index, 1) / source_fps for index in range(video_frames.shape[0])]
    sample_indices = _nearest_sample_indices(source_timestamps, analysis_fps)

    sampled = _resize_reference_frames(video_frames[sample_indices], image_size)
    timestamps = [target_start_seconds + source_timestamps[index] for index in sample_indices]
    return sampled, timestamps


def _prepare_timed_core_video(video, target_start_seconds, image_size, analysis_fps=QWEN_VIDEO_FPS):
    """Decode a core VIDEO at its presentation timestamps and sample nearest real frames."""
    import av
    import torch

    target_start_seconds = _time_fraction(target_start_seconds, "Video target_start_seconds")
    analysis_fps = _time_fraction(analysis_fps, "Video analysis_fps")
    if target_start_seconds < 0:
        raise ValueError("Video target_start_seconds must be finite and non-negative.")
    if analysis_fps <= 0:
        raise ValueError("Video analysis_fps must be finite and greater than zero.")

    source_fps = _time_fraction(video.get_frame_rate(), "Video frame rate")
    if source_fps <= 0:
        raise ValueError("The connected core VIDEO has no valid frame rate.")
    if analysis_fps > source_fps:
        raise ValueError("Video analysis_fps cannot exceed the source video's average frame rate.")

    duration = float(video.get_duration())
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("The connected core VIDEO has no valid duration.")
    if duration > MAX_QWEN_VIDEO_SECONDS + 1e-6:
        raise ValueError(
            "Timed video references are limited to {:.0f} seconds; trim this clip before connecting it."
            .format(MAX_QWEN_VIDEO_SECONDS)
        )

    source = video.get_stream_source()
    if hasattr(source, "seek"):
        source.seek(0)
    trim_start, trim_duration = video.get_active_trim_window()
    trim_start = max(0.0, float(trim_start))
    trim_end = trim_start + float(trim_duration) if trim_duration else None

    selected_frames = []
    selected_timestamps = []
    selected_indices = set()
    first_pts = None
    previous = None
    target = Fraction(0, 1)
    step = Fraction(1, 1) / analysis_fps
    decoded_index = 0

    def frame_tensor(candidate):
        array = candidate[2].to_ndarray(format="rgb24")
        return torch.from_numpy(array.copy()).to(dtype=torch.float32).div_(255.0)

    with av.open(source, mode="r") as container:
        stream = next((candidate for candidate in container.streams if candidate.type == "video"), None)
        if stream is None:
            raise ValueError("The connected core VIDEO has no video stream.")
        if trim_start > 0 and stream.time_base:
            container.seek(max(0, int(trim_start / float(stream.time_base))), stream=stream, backward=True)

        for frame in container.decode(stream):
            if frame.pts is not None and frame.time_base is not None:
                absolute_pts = Fraction(frame.pts, 1) * Fraction(frame.time_base)
            else:
                absolute_pts = _time_fraction(trim_start) + Fraction(decoded_index, 1) / source_fps
            decoded_index += 1
            if float(absolute_pts) + 1e-9 < trim_start:
                continue
            if trim_end is not None and float(absolute_pts) >= trim_end - 1e-9:
                break
            if first_pts is None:
                first_pts = absolute_pts
            relative_pts = absolute_pts - first_pts
            current = (decoded_index - 1, relative_pts, frame)
            if previous is not None and relative_pts <= previous[1]:
                raise ValueError("Core VIDEO presentation timestamps must be strictly increasing.")
            if relative_pts > MAX_QWEN_VIDEO_SECONDS:
                raise ValueError(
                    "Timed video references are limited to {:.0f} seconds; trim this clip before connecting it."
                    .format(MAX_QWEN_VIDEO_SECONDS)
                )

            while target <= relative_pts:
                if previous is None:
                    chosen = current
                else:
                    chosen = previous if target - previous[1] <= relative_pts - target else current
                if chosen[0] not in selected_indices:
                    selected_indices.add(chosen[0])
                    selected_frames.append(frame_tensor(chosen))
                    selected_timestamps.append(target_start_seconds + chosen[1])
                target += step
            previous = current

    if len(selected_frames) < 2:
        raise ValueError("Timed video references require at least two sampled frames.")
    frames = _resize_reference_frames(torch.stack(selected_frames), image_size)
    return frames, selected_timestamps


def _replace_prompt_tag(prompt, prompt_tag, label):
    pattern = r"(?<![A-Za-z0-9_-])#{}(?![A-Za-z0-9_-])".format(re.escape(prompt_tag))
    return re.sub(pattern, lambda _match: label, prompt)


class _MiniMaxH3QwenReferenceTokenizer:
    def __init__(self, tokenizer, references):
        self.tokenizer = tokenizer
        self.references = references

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def tokenize_with_weights(self, text, return_word_ids=False, **kwargs):
        if "minimax_ref_items" not in kwargs:
            return self.tokenizer.tokenize_with_weights(text, return_word_ids, **kwargs)

        ref_items = list(kwargs.get("minimax_ref_items") or [])
        reference_indices = {
            "image": sum(item.get("type") == "image" for item in ref_items),
            "video": sum(item.get("type") == "video" for item in ref_items),
        }
        prompt = str(text)
        labels = []

        for reference in self.references:
            reference_type = reference.get("type", "video")
            if reference_type not in reference_indices:
                raise ValueError("Qwen references must be image or video items.")
            reference_indices[reference_type] += 1
            label_type = "Picture" if reference_type == "image" else "Video"
            label = "<{} {}>".format(
                label_type, reference_indices[reference_type])
            labels.append(label)
            prompt = _replace_prompt_tag(prompt, reference["prompt_tag"], label)

        # Keep native reference construction delegated to core. Qwen-only references
        # are appended here so timed items keep precise sub-second timestamps.
        if not hasattr(self.tokenizer, "qwen3vl_32b") or not hasattr(self.tokenizer, "_vision_entry"):
            for reference in self.references:
                if reference.get("type", "video") == "image":
                    ref_items.append({
                        "type": "image",
                        "data": reference["image"],
                    })
                else:
                    ref_items.append({
                        "type": "video",
                        "data": reference["frames"],
                        "timestamps": reference["timestamps"],
                    })
            kwargs["minimax_ref_items"] = ref_items
            return self.tokenizer.tokenize_with_weights(prompt, return_word_ids, **kwargs)

        entries = []
        if ref_items:
            native_kwargs = dict(kwargs)
            native_kwargs["minimax_ref_items"] = ref_items
            native = self.tokenizer.tokenize_with_weights("", False, **native_kwargs)
            entries.extend(native["qwen3vl_32b"][0])

        def add_text(value):
            if not value:
                return
            token_batches = self.tokenizer.qwen3vl_32b.tokenize_with_weights(
                value,
                return_word_ids=False,
                disable_weights=True,
            )
            if len(token_batches) != 1:
                raise ValueError("MiniMax H3 text segment exceeds the supported prompt length.")
            entries.extend(token_batches[0])

        for reference, label in zip(self.references, labels):
            if reference.get("type", "video") == "image":
                add_text(label + ": ")
                entries.append((VISION_START, 1.0))
                entries.append((self.tokenizer._vision_entry(reference["image"]), 1.0))
                entries.append((VISION_END, 1.0))
                continue

            frames = reference["frames"]
            timestamps = _validate_reference_timestamps(reference["timestamps"], frames.shape[0])
            if frames.shape[0] % 2 == 1:
                import torch
                frames = torch.cat([frames, frames[-1:]], dim=0)
                timestamps.append(timestamps[-1])
            add_text(label + ": ")
            for index in range(0, frames.shape[0], 2):
                block_timestamp = (timestamps[index] + timestamps[index + 1]) / 2
                add_text("<{} seconds>".format(_format_timestamp(block_timestamp)))
                entries.append((VISION_START, 1.0))
                entries.append((self.tokenizer._vision_entry(frames[index:index + 2], True), 1.0))
                entries.append((VISION_END, 1.0))

        add_text(prompt)
        if not entries:
            entries.append((151643, 1.0))
        if return_word_ids:
            entries = [entry + (0,) for entry in entries]
        return {"qwen3vl_32b": [entries]}


def _append_qwen_reference(clip, reference):
    tokenizer = clip.tokenizer
    references = []
    if isinstance(tokenizer, _MiniMaxH3QwenReferenceTokenizer):
        references = list(tokenizer.references)
        tokenizer = tokenizer.tokenizer
    if not isinstance(tokenizer, MiniMaxH3Tokenizer):
        raise ValueError("Qwen references require the MiniMax H3 CLIP model.")
    if any(existing["prompt_tag"] == reference["prompt_tag"] for existing in references):
        raise ValueError("Each chained Qwen reference needs a unique prompt_tag.")

    references.append(reference)
    clip = clip.clone()
    clip.tokenizer = _MiniMaxH3QwenReferenceTokenizer(tokenizer, references)
    return io.NodeOutput(clip)


_MiniMaxH3TimedReferenceTokenizer = _MiniMaxH3QwenReferenceTokenizer


def _append_timed_reference(clip, reference):
    return _append_qwen_reference(clip, reference)


class MiniMaxH3AddTimedImageReference(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AddTimedImageReference",
            display_name="Add Timed Image Reference for MiniMax H3",
            category="model/conditioning/minimax",
            description="Adds a Qwen-only image reference at a target time. Chain nodes on the H3 CLIP line, then connect the result to the core MiniMax H3 Reference to Video node.",
            inputs=[
                io.Clip.Input("clip"),
                io.Image.Input("image", tooltip="Image presented to Qwen at the selected time. It is not VAE-encoded and does not consume a native H3 reference slot."),
                io.String.Input("prompt_tag", default="anchor", tooltip="Use this name with a leading # in the Ref2VA prompt, for example #anchor. The patch resolves it to the correct <Video N> label."),
                io.Float.Input("time_seconds", default=0.0, min=0.0, max=9999.0, step=0.001, tooltip="Target time represented by this image reference, in seconds. Sub-second values are preserved to microsecond display precision."),
                io.Combo.Input("image_size", options=list(QWEN_REFERENCE_IMAGE_SIZES), default="512", tooltip="Approximate pixel-area edge used for Qwen vision encoding. 64 is the technical floor but loses detail; 256-512 is more practical. Source preserves the input resolution."),
            ],
            outputs=[io.Clip.Output()],
        )

    @classmethod
    def execute(cls, clip, image, prompt_tag, time_seconds, image_size):
        prompt_tag = _normalize_prompt_tag(prompt_tag)
        time_seconds = float(time_seconds)
        if not math.isfinite(time_seconds) or time_seconds < 0:
            raise ValueError("Reference times must be finite and non-negative.")

        image = _resize_reference_image(image, image_size)
        return _append_qwen_reference(clip, {
            "type": "video",
            "prompt_tag": prompt_tag,
            "frames": image.expand(2, -1, -1, -1),
            "timestamps": [time_seconds, time_seconds],
        })


class MiniMaxH3AddTimedVideoReference(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AddTimedVideoReference",
            display_name="Add Timed Video Reference for MiniMax H3 (Experimental)",
            category="model/conditioning/minimax",
            description="Adds a Qwen-only video reference starting at a target time. Core VIDEO is streamed by real presentation timestamps; IMAGE batches remain available as a constant-FPS fallback.",
            inputs=[
                io.Clip.Input("clip"),
                io.Image.Input("video_frames", optional=True, tooltip="Legacy/VHS fallback: a decoded IMAGE batch with constant frame spacing. Connect either this or source_video, not both."),
                io.Video.Input("source_video", optional=True, tooltip="Preferred: connect core Load Video. The source stays path-backed and only selected frames become tensors; real presentation timestamps are preserved."),
                io.String.Input("prompt_tag", default="motion", tooltip="Use this name with a leading # in the Ref2VA prompt, for example #motion."),
                io.Float.Input("target_start_seconds", default=0.0, min=0.0, max=9999.0, step=0.001, tooltip="Where this reference clip begins on the generated video's timeline. Sub-second values are preserved."),
                io.Float.Input("source_fps", default=24.0, min=0.01, max=240.0, step=0.001, tooltip="Used only by the IMAGE-batch fallback. It must match the loaded frame rate; core VIDEO reads timing automatically."),
                io.Combo.Input("video_size", options=list(TIMED_REFERENCE_IMAGE_SIZES), default="512", tooltip="Approximate pixel-area edge used for Qwen vision encoding. 64 is the technical floor but loses detail."),
                io.Float.Input("analysis_fps", default=2.0, min=0.5, max=240.0, step=0.5, tooltip="Frames per second presented to Qwen. 2 matches core H3; higher rates cost more tokens and memory. Do not exceed the source rate."),
            ],
            outputs=[io.Clip.Output()],
        )

    @classmethod
    def execute(cls, clip, prompt_tag, target_start_seconds, source_fps, video_size, analysis_fps=2.0,
                source_video=None, video_frames=None):
        prompt_tag = _normalize_prompt_tag(prompt_tag)
        if source_video is not None and video_frames is not None:
            raise ValueError("Connect either source_video or video_frames, not both.")
        if source_video is not None:
            frames, timestamps = _prepare_timed_core_video(
                source_video, target_start_seconds, video_size, analysis_fps)
        elif video_frames is not None:
            frames, timestamps = _prepare_timed_video(
                video_frames, source_fps, target_start_seconds, video_size, analysis_fps)
        else:
            raise ValueError("Connect a core source_video or an IMAGE video_frames batch.")
        return _append_qwen_reference(clip, {
            "type": "video",
            "prompt_tag": prompt_tag,
            "frames": frames,
            "timestamps": timestamps,
        })


class MiniMaxH3AddQwenImageReference(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AddQwenImageReference",
            display_name="Add Qwen Image Reference for MiniMax H3",
            category="model/conditioning/minimax",
            description="Adds one untimed Qwen-only Picture reference. Chain nodes on the H3 CLIP line, then connect the result to the core MiniMax H3 Reference to Video node.",
            inputs=[
                io.Clip.Input("clip"),
                io.Image.Input("image", tooltip="Image presented once to Qwen as a Picture reference. It is not VAE-encoded and does not consume a native H3 reference slot."),
                io.String.Input("prompt_tag", default="anchor", tooltip="Use this name with a leading # in the Ref2VA prompt, for example #anchor. The patch resolves it to the correct <Picture N> label."),
                io.Combo.Input("image_size", options=list(QWEN_REFERENCE_IMAGE_SIZES), default="512", tooltip="Approximate pixel-area edge used for Qwen vision encoding. 64 is the technical floor but loses detail; 256-512 is more practical. Source preserves the input resolution."),
            ],
            outputs=[io.Clip.Output()],
        )

    @classmethod
    def execute(cls, clip, image, prompt_tag, image_size):
        prompt_tag = _normalize_prompt_tag(prompt_tag)
        return _append_qwen_reference(clip, {
            "type": "image",
            "prompt_tag": prompt_tag,
            "image": _resize_reference_image(image, image_size),
        })


class MiniMaxH3TimedReferencesExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            MiniMaxH3AddTimedImageReference,
            MiniMaxH3AddTimedVideoReference,
            MiniMaxH3AddQwenImageReference,
        ]


async def comfy_entrypoint():
    return MiniMaxH3TimedReferencesExtension()
