"""CPU-only, synthetic checks. No downloads, model forward or source clips."""
import json
import math

import numpy as np
import torch
from safetensors.torch import load_file

import continuous
from backend import Backend, HERE, VERSIONS, checked
from temporal22 import evidence as four
from temporal187 import evidence as six


def assert_rejects(fn, error=ValueError):
    try:
        fn()
    except error:
        return
    raise RuntimeError("expected a rejection")


def independent(z, n, decoder):
    clock = torch.linspace(0., 1., n, dtype=torch.float32).numpy()
    phase = clock[:, None] * np.arange(1, 35, dtype=np.float32) * np.float32(math.pi)
    x = np.concatenate((np.broadcast_to(z, (n, 24)), np.sin(phase), np.cos(phase)), axis=1)
    for i in (0, 2, 4, 6):
        x = x @ decoder[f"net.{i}.weight"].numpy().T + decoder[f"net.{i}.bias"].numpy()
        if i < 6:
            x = x / (1. + np.exp(-x))
    return x


def synthetic():
    # Geometric patches exercise the RGB interface only. They carry no annotations.
    rgb = np.zeros((16, 384, 384, 3), np.uint8)
    for i in range(16):
        a = 80 + i*4
        rgb[i, 105:175, a:a+33] = [190, 220, 180]
        rgb[i, 120:156, 270-i:290-i] = [90, 150, 235]
    times = np.arange(16) / 10.
    rng = np.random.default_rng(420)
    h = rng.standard_normal((9, 2560), dtype=np.float32)
    x = rng.standard_normal((8, 5, 2560), dtype=np.float32)
    x[:, 0] = h[:8]
    return rgb, times, h, x


def check(version):
    folder = HERE / version / "adapter"
    cfg = json.loads(checked(version + "/adapter/adapter_config.json"))
    checked(version + "/adapter/adapter_model.safetensors")
    assert cfg["base_model_name_or_path"] == "Qwen/Qwen3.5-4B" and cfg["r"] == 16
    adapter = load_file(folder / "adapter_model.safetensors", device="cpu")
    assert len(adapter) == 64 and sum(v.numel() for v in adapter.values()) == 3145728
    assert all(torch.isfinite(v).all() for v in adapter.values())
    model = Backend(version)
    decoder = model.weights["decoder"]
    rgb, times, h, x = synthetic()
    rank = four if version == "t100" else six
    _, offset = rank._signal(rgb)
    assert offset.shape == (16,) and offset.dtype == np.float32 and np.isfinite(offset).all()
    item = model.condition(rgb, times, h, x)
    assert np.isfinite([item.score, item.duration_estimate]).all()
    assert np.isfinite(item.latent).all() and np.abs(item.latent).max() <= 1.
    result = model(rgb, times, h, x)
    assert result.status == item.status and result.score == item.score
    if result.motion is None:
        assert result.status in ("idle", "rejected_duration")
    else:
        assert np.array_equal(result.motion, continuous.decode(*item, decoder))
    z = np.linspace(-.24, .24, 24, dtype=np.float32)
    maximum = 0.
    for n in (1, 108, 238, 305):
        motion = continuous.decode(z, 1., float(n), decoder)
        assert motion.shape == (n, 64) and motion.dtype == np.float32
        e = np.abs(independent(z, n, decoder).astype(np.float64) - motion)
        assert e.max() <= 5e-5 and e.mean() <= 5e-6, (n, e.max(), e.mean())
        maximum = max(maximum, float(e.max()))
    for score, length, status in ((0., 128., "idle"), (-1., 305., "idle"),
                                  (1., .5, "rejected_duration"), (1., 305.5, "rejected_duration")):
        try:
            continuous.decode(z, score, length, decoder)
        except continuous.MotionRejected as rejected:
            assert rejected.status == status
        else:
            raise RuntimeError("expected no output")
    assert_rejects(lambda: continuous.decode(z, np.nan, 42., decoder))
    assert_rejects(lambda: continuous.decode(z, 1., 108., {}))
    assert_rejects(lambda: model.condition(rgb, times[::-1], h, x))
    assert_rejects(lambda: model.condition(rgb, times, h + 1., x))
    print(f"{version} OK, 64 LoRA tensors, maximum decoder difference {maximum:.3g}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    torch.set_num_threads(1)
    for name in VERSIONS:
        check(name)
