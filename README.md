<p align="center">
  <img src="assets/icon.svg" alt="MiniMax H3 Timed References" width="680">
</p>

# MiniMax H3 Timed References for ComfyUI

Add lightweight image references at specific times in a MiniMax H3 video.

The main release contains one node:

**Add Timed Image Reference for MiniMax H3**

It sits on the H3 `CLIP` line and presents an image to Qwen at the selected
timestamp. The image is used for semantic guidance only: it is not VAE-encoded
and does not consume a native H3 reference slot.

## Install

In **ComfyUI Manager**, search for **MiniMax H3 Timed References** and click
Install.

Or clone the repository into `ComfyUI/custom_nodes/`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ethanfel/ComfyUI-MiniMaxH3-Timed-References.git
```

Restart ComfyUI.

## Use

Place the node between the MiniMax H3 CLIP loader and the core
**MiniMax H3 Reference to Video** node:

```text
H3 CLIP
  -> Add Timed Image Reference
  -> MiniMax H3 Reference to Video
```

Then:

1. Connect an image.
2. Set its target time in seconds.
3. Give it a short tag such as `red_car`.
4. Write `#red_car` in the Ref2VA prompt.

Chain more nodes to add more images:

```text
H3 CLIP
  -> Timed Reference: red_car at 0.0s
  -> Timed Reference: blue_car at 0.0s
  -> Core H3 Ref2VA
```

Each tag must be unique. Keep every timestamp within the generated video's
duration.

## How it works

At tokenization time the node:

- finds the next available H3 `<Video N>` reference number;
- replaces your `#tag` with that label;
- presents the image to Qwen as a two-frame reference at the chosen timestamp.

Native H3 images, videos, and audio can still be connected normally. Timed
references do not enter `minimax_refs` and do not use native reference slots.

The patch activates only through ComfyUI's core **MiniMax H3 Reference to
Video** tokenizer path. Other CLIP workflows pass through unchanged.

## Experimental video-reference branch

The `video-reference-test` branch also includes **Add Timed Video Reference for
MiniMax H3 (Experimental)**. Connect a video as an `IMAGE` frame batch, enter
its source frame rate, and choose where it begins on the generated timeline.
The node samples the clip for Qwen and shifts those frame timestamps to the
selected start time. `analysis_fps=2` matches core H3 behavior; higher rates can
be tested up to the source video's actual frame rate. Every increase adds vision
tokens and memory use, and rates above the source frame rate provide no new
information. Like the image node, it is semantic conditioning only: the clip is
not VAE-encoded and does not consume a native H3 video-reference slot.

## Example workflow

The repository includes:

`example_workflows/MiniMax H3 Timed References - Street Race Comparison.json`

It compares the same 10-second street race in two branches:

- both cars described entirely with text;
- both cars supplied through `#red_car` and `#blue_car` timed references.

Copy the two JPG files from `example_workflows/assets/` into `ComfyUI/input/`
before loading the workflow. Asset credits are in
`example_workflows/assets/ATTRIBUTION.md`.

## License

GPL-3.0. The bundled example images retain their separate CC BY-SA 4.0 license.
