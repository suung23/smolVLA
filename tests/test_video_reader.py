"""The mp4 reader falls back to PyAV when OpenCV cannot open or decode a file."""

from __future__ import annotations

import numpy as np
import pytest

from svdt.data import backends
from svdt.data.backends import BackendUnavailable, _PyAVReader, _VideoReader

av = pytest.importorskip("av")

N_FRAMES = 40


@pytest.fixture
def video(tmp_path):
    """A short mp4 whose frame i shows i in binary as 8 black/white bars, keyframe every 10."""
    path = tmp_path / "v.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.gop_size = 10
        stream.options = {"qscale": "1"}
        for i in range(N_FRAMES):
            img = np.zeros((48, 64, 3), dtype=np.uint8)
            for bit in range(8):
                if i >> bit & 1:
                    img[:, 8 * bit : 8 * bit + 8] = 255
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


def _level(img: np.ndarray) -> int:
    bars = img.reshape(48, 8, 8, 3)[:, :, 2:6].mean(axis=(0, 2, 3))  # bar centres
    return int(sum(1 << bit for bit in range(8) if bars[bit] > 128))


def test_pyav_reader_random_access(video):
    r = _PyAVReader(str(video))
    assert r.num_frames == N_FRAMES
    for i in [0, 1, 2, 25, 26, 3, 39, 12]:  # sequential, jump ahead, jump back
        img = r.read(i)
        assert img.shape == (48, 64, 3)
        assert _level(img) == i
    with pytest.raises(BackendUnavailable):
        r.read(N_FRAMES + 5)
    r.close()


class _BrokenCapture:
    """Opens but decodes nothing, like OpenCV on AV1 without a decoder."""

    def __init__(self, *_):
        pass

    def isOpened(self):
        return True

    def get(self, _):
        return N_FRAMES

    def set(self, *_):
        return True

    def read(self):
        return False, None

    def release(self):
        pass


class _ClosedCapture(_BrokenCapture):
    def isOpened(self):
        return False


@pytest.mark.parametrize("capture", [_BrokenCapture, _ClosedCapture])
def test_video_reader_falls_back_to_pyav(video, monkeypatch, capture):
    cv2 = pytest.importorskip("cv2")
    monkeypatch.setattr(cv2, "VideoCapture", capture)
    r = _VideoReader(video)
    assert [_level(r.read(i)) for i in (5, 6, 30)] == [5, 6, 30]
    assert r.num_frames == N_FRAMES
    r.close()


def test_without_pyav_the_error_names_both_decoders(video, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    monkeypatch.setattr(cv2, "VideoCapture", _ClosedCapture)

    def no_av(path):
        raise BackendUnavailable("the `av` package is not installed")

    monkeypatch.setattr(backends, "_PyAVReader", no_av)
    with pytest.raises(BackendUnavailable, match="PyAV could not either"):
        _VideoReader(video)
