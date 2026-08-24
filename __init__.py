import math
import re

import comfy.utils
from comfy.text_encoders.minimax import MiniMaxH3Tokenizer
from comfy_api.latest import ComfyExtension, io


TIMED_REFERENCE_IMAGE_SIZES = ("384", "512", "768", "1024", "1280", "source")


def _normalize_prompt_tag(prompt_tag):
    prompt_tag = str(prompt_tag).strip().removeprefix("#")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", prompt_tag):
        raise ValueError("Prompt tags must start with a letter and contain only letters, numbers, _ or -.")
    return prompt_tag


def _resize_reference_image(image, image_size):
    if image.ndim != 4 or image.shape[0] < 1 or image.shape[-1] < 3:
        raise ValueError("Timed image references require an IMAGE input.")

    image = image[:1, ..., :3]
    if image_size == "source":
        return image

    target_area_edge = int(image_size)
    source_height, source_width = image.shape[1], image.shape[2]
    scale = math.sqrt((target_area_edge * target_area_edge) / (source_width * source_height))
    target_width = max(32, round(source_width * scale / 32) * 32)
    target_height = max(32, round(source_height * scale / 32) * 32)
    samples = image.movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, target_width, target_height, "lanczos", "disabled")
    return samples.movedim(1, -1)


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
                "data": reference["image"].expand(2, -1, -1, -1),
                "timestamps": [reference["time_seconds"], reference["time_seconds"]],
            })

        kwargs["minimax_ref_items"] = ref_items
        return self.tokenizer.tokenize_with_weights(prompt, return_word_ids, **kwargs)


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

        tokenizer = clip.tokenizer
        references = []
        if isinstance(tokenizer, _MiniMaxH3TimedReferenceTokenizer):
            references = list(tokenizer.references)
            tokenizer = tokenizer.tokenizer
        if not isinstance(tokenizer, MiniMaxH3Tokenizer):
            raise ValueError("Add Timed Image Reference requires the MiniMax H3 CLIP model.")
        if any(reference["prompt_tag"] == prompt_tag for reference in references):
            raise ValueError("Each chained timed image reference needs a unique prompt_tag.")

        references.append({
            "prompt_tag": prompt_tag,
            "time_seconds": time_seconds,
            "image": _resize_reference_image(image, image_size),
        })
        clip = clip.clone()
        clip.tokenizer = _MiniMaxH3TimedReferenceTokenizer(tokenizer, references)
        return io.NodeOutput(clip)


class MiniMaxH3TimedReferencesExtension(ComfyExtension):
    async def get_node_list(self):
        return [MiniMaxH3AddTimedImageReference]


async def comfy_entrypoint():
    return MiniMaxH3TimedReferencesExtension()
