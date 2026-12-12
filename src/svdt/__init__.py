"""Demonstration-trust weighted policy training (ACT by default, or SmolVLA).

Public surface is deliberately thin: everything is reachable through
:mod:`svdt.cli` so that download / inspect / split / corrupt / score / train /
eval stay independently runnable commands.
"""

__version__ = "0.1.0"

# One decoder thread per opened video instead of one per CPU core (see data/av_threads.py).
from svdt.data.av_threads import install as _cap_av_decoder_threads  # noqa: E402

_cap_av_decoder_threads()
