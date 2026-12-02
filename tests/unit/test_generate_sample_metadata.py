"""scripts/generate_sample_metadata.py — the fake videos must be H.264 on Linux (#102).

Pip's Linux OpenCV has no H.264 encoder, so the old cv2.VideoWriter with avc1 failed on
the first video; the mp4v fallback made each file ~17 MB instead of ~2.5 MB. The script
now pipes frames to ffmpeg with libx264.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "generate_sample_metadata", SCRIPTS_DIR / "generate_sample_metadata.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["generate_sample_metadata"] = module
    spec.loader.exec_module(module)
    return module


def _probe(path):
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration:stream=codec_name,width,height,r_frame_rate",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    import json

    data = json.loads(out.stdout)
    stream = data["streams"][0]
    return stream["codec_name"], float(data["format"]["duration"]), stream


@pytest.mark.skipif(importlib.util.find_spec("cv2") is None, reason="needs OpenCV")
def test_write_video_is_h264_and_full_length(tmp_path, monkeypatch):
    mod = _load_module()
    monkeypatch.setattr(mod, "OUT_DIR", tmp_path)
    mod.write_video("media/S/TEST_01/TEST_01.mp4", "TEST_01", 185)

    out = tmp_path / "media/S/TEST_01/TEST_01.mp4"
    assert out.exists()
    codec, duration, stream = _probe(out)
    assert codec == "h264"
    assert duration == pytest.approx(185, abs=0.5)
    assert (stream["width"], stream["height"]) == (640, 360)
    # small file: the static head and tail compress to almost nothing
    assert out.stat().st_size < 5_000_000
    # the fish minute actually decodes (frames at t=150s are not the static frame)
    decoded = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", "150", "-i", str(out),
         "-frames:v", "10", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    assert decoded.returncode == 0


def test_ffmpeg_writer_reports_a_missing_ffmpeg(tmp_path, monkeypatch):
    mod = _load_module()
    monkeypatch.setattr(mod.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="ffmpeg is required"):
        mod._ffmpeg_video_writer(tmp_path / "x.mp4", 10, (64, 36))
