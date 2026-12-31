"""Offline RGB to motion codes for one new, local observation. Never connects to a device."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from backend import Backend, HERE, VERSIONS, checked, base_metadata
from temporal22 import evidence as four
from temporal187 import evidence as six


PROMPT = ("Understand how the person moves over time, the social intent conveyed "
          "by the motion, and how the robot could respond naturally with its body. "
          "Consider the initial robot root orientation [w,x,y,z] ")
SHARDS = (
    "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
)


def validate(rgb, times, root):
    if (rgb.shape != (16, 384, 384, 3) or rgb.dtype != np.uint8
            or not rgb.flags.c_contiguous or times.dtype != np.float64
            or times.shape != (16,) or not np.allclose(times, np.arange(16) / 10., rtol=0., atol=1e-10)
            or times[-1] > 1.5
            or root.shape != (1, 4) or root.dtype != np.float32
            or not np.isfinite(root).all() or abs(float(np.linalg.norm(root)) - 1.) >= .001):
        raise ValueError("expected 16 consecutive RGB frames at 10 Hz and an initial wxyz quaternion")


def prepare(processor, rgb, times, root):
    validate(rgb, times, root)
    text = PROMPT + json.dumps(root.reshape(4).tolist(), separators=(",", ":"), allow_nan=False) + "."
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}],
        tokenize=False, add_generation_prompt=False, enable_thinking=False)
    assert prompt.count(text) == 1
    ticks = np.rint((times - times[0]) * 1_000_000).astype(np.int64)
    meta = dict(total_num_frames=16, fps=1_000_000., frames_indices=ticks.tolist(),
                height=384, width=384, duration=1.5,
                video_backend="acquired_RGB_microsecond_timebase_not_cameraFPS")
    frames = torch.from_numpy(np.ascontiguousarray(rgb.transpose(0, 3, 1, 2)))
    packet = processor(text=[prompt], videos=[frames], video_metadata=[meta],
                       do_sample_frames=False, size=dict(shortest_edge=16*64*64, longest_edge=16*384*384),
                       return_tensors="pt")
    assert set(packet) == {"input_ids", "attention_mask", "mm_token_type_ids",
                           "pixel_values_videos", "video_grid_thw"}
    grid = packet["video_grid_thw"]
    assert grid.shape == (1, 3) and int(grid[0, 0]) == 8
    assert packet["pixel_values_videos"].shape == (int(grid.prod()), 3*2*16*16)
    assert packet["input_ids"].shape[0] == 1 and packet["attention_mask"].all()
    return packet


def pool(output, ids, grid, video_token):
    t, h, w = grid[0].tolist()
    assert t == 8 and h % 2 == w % 2 == 0
    h, w = h // 2, w // 2
    states = output.last_hidden_state
    assert output.past_key_values is None and states.shape == (1, ids.shape[1], 2560)
    assert min(h, w) >= 2 and not states.requires_grad
    ix = torch.nonzero(ids[0] == video_token).flatten()
    assert ix.numel() == t*h*w and int(ix[-1]) < ids.shape[1]-1
    video = states[0].index_select(0, ix).float().reshape(t, h, w, 2560)
    means = video.reshape(t, h*w, 2560).mean(1)
    areas = [q.flatten(1, 2).mean(1) - means for half in torch.tensor_split(video, 2, 1)
             for q in torch.tensor_split(half, 2, 2)]
    hidden = torch.cat((means, states[0, -1:].float()), 0)
    spatial = torch.stack([means, *areas], 1)
    return hidden.contiguous().cpu().numpy(), spatial.contiguous().cpu().numpy()


def _positions(core):
    """Transformers 5.3.0 only. Expand metadata for eight existing timestamp groups."""
    original = core.get_rope_index

    def fixed(input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None):
        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw[:, 0] = 1
        return original(input_ids=input_ids, mm_token_type_ids=mm_token_type_ids,
                        image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw,
                        attention_mask=attention_mask)

    core.get_rope_index = fixed


def _load(base, version):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import transformers
    from peft import PeftModel
    from peft.utils.save_and_load import get_peft_model_state_dict
    from safetensors.torch import load_file

    if transformers.__version__ != "5.3.0" or not torch.cuda.is_available():
        raise RuntimeError("RGB inference requires Transformers 5.3.0 and a CUDA device")
    base = Path(base).resolve(strict=True)
    for name, expected in base_metadata().items():
        if sha256((base / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"unexpected Qwen3.5-4B metadata: {name}")
    for i, expected in enumerate(SHARDS, 1):
        digest = sha256()
        with (base / f"model.safetensors-{i:05d}-of-00002.safetensors").open("rb") as stream:
            for chunk in iter(lambda: stream.read(2**22), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("unexpected Qwen3.5-4B base shard")
    options = dict(local_files_only=True, trust_remote_code=False)
    processor = transformers.AutoProcessor.from_pretrained(str(base), **options)
    model, info = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        str(base), dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa",
        use_safetensors=True, output_loading_info=True, **options)
    assert not any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs"))
    assert all(k.startswith("mtp.") for k in info.get("unexpected_keys", ()))
    assert model.config.model_type == "qwen3_5" and model.config.vision_config.spatial_merge_size == 2
    model.eval().requires_grad_(False)
    _positions(model.model)
    model.config.use_cache = model.config.text_config.use_cache = False
    folder = HERE / version / "adapter"
    checked(version + "/adapter/adapter_config.json")
    checked(version + "/adapter/adapter_model.safetensors")
    peft = PeftModel.from_pretrained(model, str(folder), is_trainable=False, local_files_only=True)
    peft.eval().requires_grad_(False)
    params = get_peft_model_state_dict(peft, adapter_name="default", save_embedding_layers=False)
    ref = load_file(folder / "adapter_model.safetensors", device="cpu")
    assert set(params) == set(ref) and len(ref) == 64
    assert all(torch.equal(ref[k], p.detach().cpu()) for k, p in params.items())
    return peft.get_base_model(), processor


class Pipeline:
    """Serialize requests on one frozen model and release clip state on every exit."""

    def __init__(self, base, version="t100"):
        self.backend = Backend(version)
        self._model, self.processor = _load(base, version)
        self._core = self._model.model
        self._core.rope_deltas = None
        self._visual_calls = 0
        self._serial = Lock()
        self._rank = four if version == "t100" else six

    @torch.inference_mode()
    def __call__(self, rgb, times, root):
        with self._serial:
            packet = prepare(self.processor, rgb, times, root)
            batch = {k: v.to(self._model.get_input_embeddings().weight.device) for k, v in packet.items()}
            core = self._core
            assert not core.training and core.rope_deltas is None

            def count(*_):
                self._visual_calls += 1

            def reject(*_):
                raise RuntimeError("unexpected language output")

            try:
                with ExitStack() as stack:
                    stack.callback(core.visual.register_forward_hook(count).remove)
                    stack.callback(self._model.lm_head.register_forward_pre_hook(reject).remove)
                    with self._rank.inject(self, rgb):
                        out = core(**batch, use_cache=False, past_key_values=None, return_dict=True)
                    h, x = pool(out, batch["input_ids"], batch["video_grid_thw"], self._model.config.video_token_id)
            finally:
                core.rope_deltas = None
            return self.backend(rgb, times, h, x)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path, help="local Qwen3.5-4B snapshot")
    cli.add_argument("clip", type=Path, help="npz with only rgb, times, root")
    cli.add_argument("output", type=Path, help="new .npy file created only if generated")
    cli.add_argument("--version", choices=VERSIONS, default="t100")
    args = cli.parse_args()
    if args.output.exists() or args.output.suffix != ".npy":
        cli.error("choose a new .npy path")
    with np.load(args.clip, allow_pickle=False) as data:
        if sorted(data.files) != ["rgb", "root", "times"]:
            cli.error("expected exactly rgb, root, times")
        rgb, times, root = data["rgb"], data["times"], data["root"]
    validate(rgb, times, root)
    torch.set_num_threads(1)
    result = Pipeline(args.base, args.version)(rgb, times, root)
    n = 0
    if result.motion is not None:
        with args.output.open("xb") as f:
            np.save(f, result.motion, allow_pickle=False)
        n = len(result.motion)
    print(json.dumps(dict(version=args.version, status=result.status, score=result.score,
                          duration_estimate=result.duration_estimate, rows=n), allow_nan=False))


if __name__ == "__main__":
    main()
