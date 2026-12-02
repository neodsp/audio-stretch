#!/usr/bin/env python3
"""Regenerate the deterministic input fixtures (not needed to run tests)."""
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "input"


def generate(frames: int, name: str, wide: bool = False, silence: bool = False) -> None:
    path = ROOT / name
    with path.open("wb") as f:
        for channel in range(2):
            for i in range(frames):
                if silence:
                    value = 0.0
                else:
                    t = i / 48000
                    value = 0.35 * math.sin(2 * math.pi * (220 * (channel + 1)) * t)
                    value += 0.15 * math.sin(2 * math.pi * 1234 * t + channel)
                    value += 0.01 * math.sin(i * 12.9898) * math.cos(i * 0.017)
                f.write(struct.pack("<d" if wide else "<f", value))


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for frames, name in [(12000, "in12k"), (10000, "in10k"), (5750, "in5750")]:
        generate(frames, f"{name}.f32")
    generate(12000, "in12k.f64", wide=True)
    generate(5750, "in5750.f64", wide=True)
    generate(12000, "silence12k.f32", silence=True)


if __name__ == "__main__":
    main()