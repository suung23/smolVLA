"""Cap the decoder threads PyAV uses for each video it opens.

libdav1d (the AV1 decoder bundled with PyAV) starts one worker thread per CPU
core for every opened file. LeRobot's PyAV path opens a file for every sample
and camera, so on a 128-core host each data-loader worker kept spawning
hundreds of threads: measured 63-78 ms per frame with the default against 9 ms
with one thread, and a load average far above the core count once several
trainings ran side by side.

``SVDT_AV_DECODER_THREADS`` sets the cap (default 1); 0 leaves PyAV alone.
The patch is applied when :mod:`svdt` is imported, so data-loader workers
inherit it.
"""
from __future__ import annotations

import os


def install(threads: int | None = None) -> bool:
    """Patch ``av.open`` so video streams opened for reading decode with ``threads`` threads."""
    if threads is None:
        try:
            threads = int(os.environ.get("SVDT_AV_DECODER_THREADS", "1"))
        except ValueError:
            threads = 1
    if threads <= 0:
        return False
    try:
        import av
    except Exception:
        return False
    if getattr(av.open, "_svdt_thread_cap", None) is not None:
        return True
    original = av.open

    def open_capped(*args, **kwargs):
        container = original(*args, **kwargs)
        mode = kwargs.get("mode", args[1] if len(args) > 1 else "r")
        if mode in (None, "r"):
            try:
                for stream in container.streams.video:
                    stream.codec_context.thread_count = threads
            except Exception:
                pass  # never let the cap break opening a file
        return container

    open_capped._svdt_thread_cap = threads  # type: ignore[attr-defined]
    open_capped.__wrapped__ = original  # type: ignore[attr-defined]
    av.open = open_capped
    return True
