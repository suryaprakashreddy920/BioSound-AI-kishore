from __future__ import annotations

import math
import struct
import sys
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_DIR, TARGET_SAMPLE_RATE


def make_synthetic_chirp(
    output_path: Path = DATA_DIR / "synthetic_demo_chirp.wav",
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    duration_seconds: float = 6.0,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_samples = int(sample_rate * duration_seconds)
    values = bytearray()
    chirp_starts = (0.55, 1.45, 2.6, 4.1, 4.8)
    for sample_index in range(total_samples):
        time = sample_index / sample_rate
        signal = 0.006 * math.sin(2 * math.pi * 83 * time)
        for start in chirp_starts:
            local = time - start
            if 0 <= local <= 0.22:
                envelope = math.sin(math.pi * local / 0.22) ** 2
                frequency = 1500 + 1700 * local / 0.22
                signal += 0.34 * envelope * math.sin(2 * math.pi * frequency * local)
                signal += 0.1 * envelope * math.sin(2 * math.pi * frequency * 1.37 * local)
        clipped = max(-1.0, min(1.0, signal))
        values.extend(struct.pack("<h", int(clipped * 32767)))

    with wave.open(str(output_path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(values)
    return output_path


if __name__ == "__main__":
    print(f"Created synthetic demo audio (not a real bird recording): {make_synthetic_chirp()}")
