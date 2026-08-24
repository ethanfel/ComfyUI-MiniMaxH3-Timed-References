# ComfyUI MiniMax H3 Timed References

Adds compact, timestamped image references to ComfyUI's core MiniMax H3 Ref2VA workflow.

The pack contains one chainable node: **Add Timed Image Reference for MiniMax H3**.

## Installation

Clone or copy this repository into `ComfyUI/custom_nodes/`, then restart ComfyUI.

## Usage

1. Insert **Add Timed Image Reference for MiniMax H3** on the MiniMax H3 `CLIP` line.
2. Connect an image and choose the target time in seconds.
3. Give the reference a unique `prompt_tag`, such as `face`.
4. Use `#face` in the core Ref2VA prompt.
5. Connect the patched `CLIP` output to the stock **MiniMax H3 Reference to Video** node.
6. Chain another patch node for every additional image or timestamp.

Keep each `time_seconds` value within the duration selected on the downstream core Ref2VA node. The CLIP-line patch cannot validate that duration because the `length` input belongs to the downstream node.

```text
H3 CLIP -> Timed Image Reference -> Timed Image Reference -> Core H3 Ref2VA
```

The patch counts native reference videos at tokenization time and replaces each `#prompt_tag` with the correct `<Video N>` label. Each image is presented to Qwen as a two-frame video block carrying the selected timestamp.

These are lightweight semantic references: they are not VAE-encoded, do not enter `minimax_refs`, and do not consume native H3 reference slots. They guide meaning and timing but are not hard pixel or latent anchors.

Outside the core H3 Ref2VA tokenizer path, the patched CLIP behaves normally.
