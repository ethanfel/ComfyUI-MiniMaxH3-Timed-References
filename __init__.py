import math
import re

import comfy.utils
from comfy.text_encoders.minimax import MiniMaxH3Tokenizer
from comfy_api.latest import ComfyExtension, io


TIMED_REFERENCE_IMAGE_SIZES = ("384", "512", "768", "1024", "1280", "source")
QWEN_VIDEO_FPS = 2.0
MAX_QWEN_VIDEO_SECONDS = 15.0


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
        raise ValueError("Timed image references require an IMAGE input.")
    return _resize_reference_frames(image[:1], image_size)


def _prepare_timed_video(video_frames, source_fps, target_start_seconds, image_size, analysis_fps=QWEN_VIDEO_FPS):
    if video_frames.ndim != 4 or video_frames.shape[0] < 2 or video_frames.shape[-1] < 3:
        raise ValueError("Timed video references require an IMAGE batch containing at least two frames.")

    source_fps = float(source_fps)
    target_start_seconds = float(target_start_seconds)
    analysis_fps = float(analysis_fps)
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("Video source_fps must be finite and greater than zero.")
    if not math.isfinite(target_start_seconds) or target_start_seconds < 0:
        raise ValueError("Video target_start_seconds must be finite and non-negative.")
    if not math.isfinite(analysis_fps) or analysis_fps <= 0:
        raise ValueError("Video analysis_fps must be finite and greater than zero.")
    if analysis_fps > source_fps:
        raise ValueError("Video analysis_fps cannot exceed source_fps because no additional source frames exist.")

    source_duration = video_frames.shape[0] / source_fps
    if source_duration > MAX_QWEN_VIDEO_SECONDS:
        raise ValueError(
            "Timed video references are limited to {:.0f} seconds; trim this clip before connecting it."
            .format(MAX_QWEN_VIDEO_SECONDS)
        )

    sample_indices = []
    sample_number = 0
    while True:
        source_time = sample_number / analysis_fps
        frame_index = round(source_time * source_fps)
        if frame_index >= video_frames.shape[0]:
            break
        if not sample_indices or frame_index != sample_indices[-1]:
            sample_indices.append(frame_index)
        sample_number += 1

    sampled = _resize_reference_frames(video_frames[sample_indices], image_size)
    timestamps = [target_start_seconds + (index / source_fps) for index in sample_indices]
    return sampled, timestamps


def _replace_prompt_tag(prompt, prompt_tag, label):
    pattern = r"(?<![A-Za-z0-9_-])#{}(?![A-Za-z0-9_-])".format(re.escape(prompt_tag))
    return re.sub(pattern, lambda _match: label, prompt)


class _MiniMaxH3TimedReferenceTokenizer:
    def __init__(self, tokenizer, references):
        self.tokenizer = tokenizer
        self.references = references

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def tokenize_with_weights(self, text, return_word_ids=False, **kwargs):
        if "minimax_ref_items" not in kwargs:
            return self.tokenizer.tokenize_with_weights(text, return_word_ids, **kwargs)

        ref_items = list(kwargs.get("minimax_ref_items") or [])
        video_index = sum(item.get("type") == "video" for item in ref_items)
        prompt = str(text)

        for offset, reference in enumerate(self.references, start=1):
            label = "<Video {}>".format(video_index + offset)
            prompt = _replace_prompt_tag(prompt, reference["prompt_tag"], label)
            ref_items.append({
                "type": "video",
                "data": reference["frames"],
                "timestamps": reference["timestamps"],
            })

        kwargs["minimax_ref_items"] = ref_items
        return self.tokenizer.tokenize_with_weights(prompt, return_word_ids, **kwargs)


def _append_timed_reference(clip, reference):
    tokenizer = clip.tokenizer
    references = []
    if isinstance(tokenizer, _MiniMaxH3TimedReferenceTokenizer):
        references = list(tokenizer.references)
        tokenizer = tokenizer.tokenizer
    if not isinstance(tokenizer, MiniMaxH3Tokenizer):
        raise ValueError("Timed references require the MiniMax H3 CLIP model.")
    if any(existing["prompt_tag"] == reference["prompt_tag"] for existing in references):
        raise ValueError("Each chained timed reference needs a unique prompt_tag.")

    references.append(reference)
    clip = clip.clone()
    clip.tokenizer = _MiniMaxH3TimedReferenceTokenizer(tokenizer, references)
    return io.NodeOutput(clip)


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
                io.Float.Input("time_seconds", default=0.0, min=0.0, max=9999.0, step=0.1, tooltip="Target time represented by this image reference, in seconds. Keep it within the output video's duration."),
                io.Combo.Input("image_size", options=list(TIMED_REFERENCE_IMAGE_SIZES), default="512", tooltip="Approximate pixel-area edge used for Qwen vision encoding. 512 is the compact default; source preserves the input resolution."),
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
        return _append_timed_reference(clip, {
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
            description="Adds a Qwen-only video reference starting at a target time. The IMAGE batch is sampled at the selected analysis rate and does not consume a native H3 video-reference slot.",
            inputs=[
                io.Clip.Input("clip"),
                io.Image.Input("video_frames", tooltip="Video frames as an IMAGE batch, such as the output from a video loader."),
                io.String.Input("prompt_tag", default="motion", tooltip="Use this name with a leading # in the Ref2VA prompt, for example #motion."),
                io.Float.Input("target_start_seconds", default=0.0, min=0.0, max=9999.0, step=0.1, tooltip="Where this reference clip begins on the generated video's timeline."),
                io.Float.Input("source_fps", default=24.0, min=0.01, max=240.0, step=0.01, tooltip="Frame rate of the connected IMAGE batch. H3 video loaders commonly output 24 fps."),
                io.Combo.Input("video_size", options=list(TIMED_REFERENCE_IMAGE_SIZES), default="512", tooltip="Approximate pixel-area edge used for Qwen vision encoding."),
                io.Float.Input("analysis_fps", default=2.0, min=0.5, max=240.0, step=0.5, tooltip="Frames per second presented to Qwen. 2 matches core H3; higher rates cost more tokens and memory. Do not exceed source_fps."),
            ],
            outputs=[io.Clip.Output()],
        )

    @classmethod
    def execute(cls, clip, video_frames, prompt_tag, target_start_seconds, source_fps, video_size, analysis_fps=2.0):
        prompt_tag = _normalize_prompt_tag(prompt_tag)
        frames, timestamps = _prepare_timed_video(
            video_frames,
            source_fps,
            target_start_seconds,
            video_size,
            analysis_fps,
        )
        return _append_timed_reference(clip, {
            "prompt_tag": prompt_tag,
            "frames": frames,
            "timestamps": timestamps,
        })


class MiniMaxH3TimedReferencesExtension(ComfyExtension):
    async def get_node_list(self):
        return [MiniMaxH3AddTimedImageReference, MiniMaxH3AddTimedVideoReference]


async def comfy_entrypoint():
    return MiniMaxH3TimedReferencesExtension()
