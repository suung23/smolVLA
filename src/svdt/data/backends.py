"""Frame sources: one interface, four interchangeable readers.

Scoring, corruption and visualisation only ever see :class:`FrameSource`, so
they run identically on

* ``lerobot``   -- the real ``LeRobotDataset`` (full fidelity, needs torch),
* ``local``     -- LeRobot v3.0 files on disk: parquet + mp4 (no torch),
* ``hub_rows``  -- *sample mode*: low-dim rows from the HF datasets-server
  plus mp4 frames via OpenCV (no torch, no pyarrow),
* ``synthetic`` -- deterministic renderer used by unit/smoke tests (no network).

Images are streamed in batches rather than materialised per episode: one ALOHA
episode is 1500 frames x 3 cameras x 480x640x3, which does not fit in memory.
"""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from ..config import DatasetConfig
from ..ids import make_keys
from .schema import DatasetSchema, schema_from_info

#: datasets-server caps a single `rows` request at 100 rows.
ROWS_PAGE_LIMIT = 100


class BackendUnavailable(RuntimeError):
    """The requested backend cannot run here; the message says what is missing."""


# --------------------------------------------------------------------------- #
# payload containers
# --------------------------------------------------------------------------- #


@dataclass
class LowDimEpisode:
    """Per-frame numeric arrays of one episode. Cheap to hold in memory."""

    dataset_id: str
    episode_index: int
    frame_index: np.ndarray  # (T,) int64
    timestamp: np.ndarray  # (T,) float64
    state: np.ndarray  # (T, Ds) float32
    action: np.ndarray  # (T, Da) float32
    task: str | None = None
    extras: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        t = len(self.frame_index)
        for name, arr in (
            ("timestamp", self.timestamp),
            ("state", self.state),
            ("action", self.action),
        ):
            if len(arr) != t:
                raise ValueError(
                    f"episode {self.episode_index}: {name} has {len(arr)} rows, expected {t}"
                )
        if np.any(np.diff(self.frame_index) <= 0):
            raise ValueError(
                f"episode {self.episode_index}: frame_index must be strictly increasing"
            )

    @property
    def num_frames(self) -> int:
        return len(self.frame_index)

    def keys(self) -> np.ndarray:
        """Stable transition keys for every frame of this episode."""
        return make_keys(
            self.dataset_id,
            np.full(self.num_frames, self.episode_index, dtype=np.int64),
            self.frame_index,
        )


@dataclass
class FrameBatch:
    """A contiguous run of decoded frames for one episode."""

    episode_index: int
    frame_index: np.ndarray  # (B,) int64
    images: dict[str, np.ndarray]  # camera_key -> (B, H, W, 3) uint8

    def __len__(self) -> int:
        return len(self.frame_index)


# --------------------------------------------------------------------------- #
# interface
# --------------------------------------------------------------------------- #


class FrameSource(ABC):
    """Read-only access to one dataset variant."""

    #: Populated by every concrete backend.
    schema: DatasetSchema

    @property
    def dataset_id(self) -> str:
        return self.schema.dataset_id

    @abstractmethod
    def episode_indices(self) -> list[int]:
        """Episodes available from this source, ascending."""

    @abstractmethod
    def read_lowdim(self, episode_index: int) -> LowDimEpisode:
        """State/action/timestamp arrays of one episode."""

    @abstractmethod
    def iter_image_batches(
        self,
        episode_index: int,
        camera_keys: Sequence[str],
        *,
        batch_size: int = 32,
        stride: int = 1,
        max_frames: int | None = None,
    ) -> Iterator[FrameBatch]:
        """Stream decoded frames. ``stride > 1`` subsamples for cheap scoring."""

    def episode_length(self, episode_index: int) -> int:
        known = self.schema.episode_lengths.get(episode_index)
        if known is not None:
            return known
        return self.read_lowdim(episode_index).num_frames

    def close(self) -> None:  # pragma: no cover - most backends are stateless
        """Release decoders/handles."""

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# synthetic backend
# --------------------------------------------------------------------------- #

#: Simple palette used by the deterministic test renderer.
SYNTHETIC_PALETTE = {
    "background": (245, 245, 245),
    "object": (75, 140, 210),
    "gripper": (220, 90, 70),
    "goal": (120, 190, 120),
    "wall": (180, 180, 180),
}

class SyntheticFrameSource(FrameSource):
    """Deterministic scene renderer with a configurable schema.

    Exists so pipeline stages are testable without network access, torch, or a dataset download.
    """

    def __init__(
        self,
        cfg: DatasetConfig,
        *,
        num_episodes: int = 4,
        episode_length: int = 24,
        image_size: int = 96,
        state_dim: int = 2,
        action_dim: int = 2,
        num_cameras: int = 1,
        seed: int = 0,
        coord_scale: float = 512.0,
    ) -> None:
        self.num_episodes = int(num_episodes)
        self._length = int(episode_length)
        self.image_size = int(image_size)
        self.coord_scale = float(coord_scale)
        self._seed = int(seed)

        camera_keys = (
            [c.key for c in cfg.cameras]
            if cfg.cameras
            else (
                ["observation.image"]
                if num_cameras == 1
                else [f"observation.images.cam_{i}" for i in range(num_cameras)]
            )
        )
        info: dict[str, Any] = {
            "codebase_version": "v3.0-synthetic",
            "robot_type": "synthetic",
            "fps": cfg.fps or 10.0,
            "total_episodes": self.num_episodes,
            "total_frames": self.num_episodes * self._length,
            "features": {
                **{
                    k: {
                        "dtype": "video",
                        "shape": [self.image_size, self.image_size, 3],
                        "names": ["height", "width", "channel"],
                    }
                    for k in camera_keys
                },
                cfg.state_key: {"dtype": "float32", "shape": [state_dim]},
                cfg.action_key: {"dtype": "float32", "shape": [action_dim]},
            },
        }
        synth_cfg = DatasetConfig(**{**cfg.__dict__, "cameras": list(cfg.cameras)})
        if not synth_cfg.cameras:
            from ..config import CameraSpec

            synth_cfg.cameras = [CameraSpec(key=k) for k in camera_keys]
        self.schema = schema_from_info(
            info,
            synth_cfg,
            revision="synthetic",
            tasks=[cfg.task_prompt or "Move the object toward the target."],
            episode_lengths={i: self._length for i in range(self.num_episodes)},
            source="synthetic",
        )

    # -- geometry ---------------------------------------------------------- #

    def _trajectory(self, episode_index: int) -> tuple[np.ndarray, np.ndarray]:
        """End-effector path and object path in dataset coordinates (0..coord_scale)."""
        rng = np.random.default_rng(self._seed * 1000 + episode_index)
        t = np.arange(self._length, dtype=np.float64)
        phase = rng.uniform(0, 2 * np.pi, size=2)
        amp = self.coord_scale * 0.18
        centre = self.coord_scale * 0.5
        pusher = np.stack(
            [
                centre + amp * np.sin(0.22 * t + phase[0]),
                centre + amp * np.cos(0.17 * t + phase[1]),
            ],
            axis=1,
        )
        # The object lags the end effector in this simple synthetic trajectory.
        block = np.copy(pusher)
        lag = 4
        block[lag:] = pusher[:-lag]
        block[:lag] = pusher[0]
        block = block * 0.75 + centre * 0.25
        return pusher, block

    def episode_indices(self) -> list[int]:
        return list(range(self.num_episodes))

    def episode_length(self, episode_index: int) -> int:
        if episode_index not in range(self.num_episodes):
            raise KeyError(f"no such synthetic episode: {episode_index}")
        return self._length

    def read_lowdim(self, episode_index: int) -> LowDimEpisode:
        if episode_index not in range(self.num_episodes):
            raise KeyError(f"no such synthetic episode: {episode_index}")
        pusher, _ = self._trajectory(episode_index)
        a_dim = self.schema.action_dim
        s_dim = self.schema.state_dim
        # action[t] is the absolute position target realised at state[t+1].
        action = np.zeros((self._length, a_dim), dtype=np.float32)
        action[:-1, : min(2, a_dim)] = pusher[1:, : min(2, a_dim)]
        action[-1, : min(2, a_dim)] = pusher[-1, : min(2, a_dim)]
        state = np.zeros((self._length, s_dim), dtype=np.float32)
        state[:, : min(2, s_dim)] = pusher[:, : min(2, s_dim)]
        if s_dim > 2:  # pad extra joints with a smooth signal, not noise
            extra = np.linspace(0, 1, self._length, dtype=np.float32)
            state[:, 2:] = extra[:, None] * np.arange(1, s_dim - 1, dtype=np.float32)
        if a_dim > 2:
            action[:, 2:] = state[:, 2 : a_dim] if s_dim >= a_dim else 0.0
        fps = self.schema.fps
        return LowDimEpisode(
            dataset_id=self.dataset_id,
            episode_index=episode_index,
            frame_index=np.arange(self._length, dtype=np.int64),
            timestamp=np.arange(self._length, dtype=np.float64) / fps,
            state=state,
            action=action,
            task=self.schema.tasks[0] if self.schema.tasks else None,
        )

    def _render(self, episode_index: int, frames: np.ndarray) -> np.ndarray:
        """Render the requested frames as (B, H, W, 3) uint8."""
        import cv2

        n = self.image_size
        pusher, block = self._trajectory(episode_index)
        scale = n / self.coord_scale
        out = np.empty((len(frames), n, n, 3), dtype=np.uint8)
        for i, f in enumerate(frames):
            img = np.full((n, n, 3), SYNTHETIC_PALETTE["background"], dtype=np.uint8)
            cv2.rectangle(img, (0, 0), (n - 1, n - 1), SYNTHETIC_PALETTE["wall"], 1)
            # static goal region
            gx, gy = int(0.45 * n), int(0.45 * n)
            cv2.rectangle(
                img, (gx - 9, gy - 9), (gx + 9, gy + 9), SYNTHETIC_PALETTE["goal"], -1
            )
            bx, by = block[int(f)] * scale
            # Render a simple rectangular object.
            cv2.rectangle(
                img,
                (int(bx) - 6, int(by) - 6),
                (int(bx) + 6, int(by) + 6),
                SYNTHETIC_PALETTE["object"],
                -1,
            )
            px, py = pusher[int(f)] * scale
            cv2.circle(img, (int(px), int(py)), 3, SYNTHETIC_PALETTE["gripper"], -1)
            out[i] = img
        return out

    def iter_image_batches(
        self,
        episode_index: int,
        camera_keys: Sequence[str],
        *,
        batch_size: int = 32,
        stride: int = 1,
        max_frames: int | None = None,
    ) -> Iterator[FrameBatch]:
        frames = np.arange(0, self._length, max(1, stride), dtype=np.int64)
        if max_frames is not None:
            frames = frames[:max_frames]
        for start in range(0, len(frames), batch_size):
            chunk = frames[start : start + batch_size]
            rendered = self._render(episode_index, chunk)
            yield FrameBatch(
                episode_index=episode_index,
                frame_index=chunk,
                # Extra cameras repeat the scene view; enough to exercise the
                # multi-camera code paths without pretending to be real data.
                images={k: rendered.copy() for k in camera_keys},
            )


# --------------------------------------------------------------------------- #
# video decoding shared by the real file-based backends
# --------------------------------------------------------------------------- #


class _VideoReader:
    """Random-access mp4 reader with a sequential fast path.

    ``cv2.VideoCapture.set(POS_FRAMES)`` re-seeks the decoder, which is slow on
    long AV1 files, so sequential reads are preferred and seeks only happen
    when the requested frame is behind or far ahead of the cursor.
    """

    SEEK_THRESHOLD = 16

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self.cap = None
        self._av: _PyAVReader | None = None
        self._cursor = 0
        try:
            import cv2
        except Exception:  # pragma: no cover - cv2 is a core dependency
            cv2 = None
        self._cv2 = cv2
        if cv2 is not None:
            cap = cv2.VideoCapture(self.path)
            if cap.isOpened():
                self.cap = cap
                self.num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                return
            cap.release()
        # Many OpenCV wheels have no AV1 decoder (the LeRobot videos are AV1).
        self._switch_to_pyav(reason="OpenCV could not open it")

    def _switch_to_pyav(self, reason: str) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        try:
            self._av = _PyAVReader(self.path)
        except BackendUnavailable as exc:
            raise BackendUnavailable(
                f"{reason} and PyAV could not either ({exc}). The LeRobot videos are "
                "AV1; install `av` or an OpenCV build with AV1 support, or use the "
                "lerobot backend."
            ) from exc
        self.num_frames = self._av.num_frames

    def read(self, frame_number: int) -> np.ndarray:
        if self._av is not None:
            return self._av.read(frame_number)
        cv2 = self._cv2
        if frame_number < self._cursor or frame_number - self._cursor > self.SEEK_THRESHOLD:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
            self._cursor = int(frame_number)
        while self._cursor <= frame_number:
            ok, frame = self.cap.read()
            self._cursor += 1
            if not ok:
                # OpenCV opens AV1 files it cannot decode; let PyAV try.
                self._switch_to_pyav(reason=f"OpenCV could not decode frame {frame_number}")
                return self._av.read(frame_number)  # type: ignore[union-attr]
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self._av is not None:
            self._av.close()
            self._av = None


class _PyAVReader:
    """Frame-index reader on PyAV, which bundles its own AV1 decoder (libdav1d)."""

    SEEK_THRESHOLD = 16

    def __init__(self, path: str) -> None:
        try:
            import av
        except Exception as exc:
            raise BackendUnavailable("the `av` package is not installed") from exc
        self.path = path
        try:
            self.container = av.open(path)
        except Exception as exc:
            raise BackendUnavailable(f"av.open failed: {exc}") from exc
        if not self.container.streams.video:
            self.container.close()
            raise BackendUnavailable("no video stream")
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"
        rate = self.stream.average_rate or self.stream.guessed_rate
        self.fps = float(rate) if rate else 0.0
        tb = self.stream.time_base
        self.time_base = float(tb) if tb else 0.0
        n = int(self.stream.frames or 0)
        if n <= 0 and self.stream.duration and self.time_base and self.fps:
            n = int(round(self.stream.duration * self.time_base * self.fps))
        self.num_frames = n
        self._iter = None
        self._cursor = 0  # index of the next frame the iterator yields
        self._start_pts = self.stream.start_time or 0

    def _index_of(self, frame) -> int:
        if frame.pts is None or not self.time_base or not self.fps:
            return self._cursor
        return int(round((frame.pts - self._start_pts) * self.time_base * self.fps))

    def _restart(self, frame_number: int) -> None:
        if self.time_base and self.fps:
            target = int(frame_number / self.fps / self.time_base) + self._start_pts
        else:
            target = self._start_pts
        # backward=True lands on the keyframe at or before the target; decoding
        # then runs forward to the requested frame.
        self.container.seek(target, stream=self.stream, backward=True, any_frame=False)
        self._iter = self.container.decode(self.stream)
        # with timestamps the index comes from each frame's pts; without them
        # frames are counted from the start of the file
        self._cursor = -1 if (self.time_base and self.fps) else 0

    def read(self, frame_number: int) -> np.ndarray:
        frame_number = int(frame_number)
        if (
            self._iter is None
            or frame_number < self._cursor
            or frame_number - self._cursor > self.SEEK_THRESHOLD
        ):
            self._restart(frame_number)
        for frame in self._iter:
            idx = self._index_of(frame)
            self._cursor = idx + 1
            if idx == frame_number:
                return frame.to_ndarray(format="rgb24")
            if idx > frame_number:
                break
        self._iter = None
        raise BackendUnavailable(f"could not decode frame {frame_number} of {self.path}")

    def close(self) -> None:
        try:
            self.container.close()
        except Exception:  # pragma: no cover
            pass


# --------------------------------------------------------------------------- #
# hub_rows backend (sample mode)
# --------------------------------------------------------------------------- #


class HubRowsFrameSource(FrameSource):
    """Sample-mode reader: low-dim via datasets-server, images via OpenCV.

    Deliberately limited and explicit about it: the rows endpoint is paged at
    100 rows, so this is for inspecting a handful of episodes and producing a
    first score sidecar, not for training. It needs neither torch, nor pyarrow,
    nor a multi-GB download.

    Frame addressing uses the parquet ``index`` column for the corresponding
    per-camera video stream. ``verify_alignment`` is on by default and the
    check is recorded in the manifest.
    """

    ROWS_URL = "https://datasets-server.huggingface.co/rows"

    def __init__(
        self,
        cfg: DatasetConfig,
        *,
        info: dict[str, Any],
        revision: str | None = None,
        tasks: Sequence[str] | None = None,
        episodes: Sequence[int] | None = None,
        max_frames_per_episode: int | None = None,
        cache_dir: str | None = None,
        rows_cache_dir: str | None = ".cache/svdt/rows",
        timeout: float = 60.0,
        max_retries: int = 5,
    ) -> None:
        self.cfg = cfg
        self.repo_id = cfg.repo_id
        self.revision = revision
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self.cache_dir = cache_dir
        self._disk_cache = Path(rows_cache_dir) if rows_cache_dir else None
        self.max_frames_per_episode = max_frames_per_episode
        self._rows_cache: dict[int, list[dict[str, Any]]] = {}
        self._page_cache: dict[int, list[dict[str, Any]]] = {}
        self._videos: dict[str, _VideoReader] = {}
        self._video_paths: dict[str, str] = {}

        requested = sorted({int(e) for e in episodes}) if episodes else [0]
        self._episodes = requested
        self.schema = schema_from_info(
            info,
            cfg,
            revision=revision,
            tasks=list(tasks or []),
            source="hub_rows",
        )
        self.schema.warnings.append(
            "hub_rows is a sample-mode backend (datasets-server paging, 100 rows "
            "per request); use backend=lerobot or backend=local for training."
        )

    # -- rows -------------------------------------------------------------- #

    def _fetch_rows(self, offset: int, length: int) -> list[dict[str, Any]]:
        """One rows request, with retry on throttling and a disk cache.

        The public datasets-server rate-limits unauthenticated clients, so
        pages are persisted: re-running ``svdt score`` on the same episodes
        costs no requests at all, which is what makes the command cheap to
        repeat.
        """
        length = int(min(length, ROWS_PAGE_LIMIT))
        cache_file = self._page_cache_file(offset, length)
        if cache_file is not None and cache_file.exists():
            try:
                return json.loads(cache_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass  # corrupt cache entry: refetch and overwrite

        params: dict[str, Any] = {
            "dataset": self.repo_id,
            "config": "default",
            "split": "train",
            "offset": int(offset),
            "length": length,
        }
        if self.revision:
            params["revision"] = self.revision
        url = f"{self.ROWS_URL}?{urllib.parse.urlencode(params)}"

        headers = {"User-Agent": "svdt/0.1"}
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"

        last: Exception | None = None
        delay = 2.0
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.load(resp)
                rows = [r["row"] for r in payload.get("rows", [])]
                if cache_file is not None:
                    try:
                        cache_file.parent.mkdir(parents=True, exist_ok=True)
                        cache_file.write_text(
                            json.dumps(rows), encoding="utf-8"
                        )
                    except OSError:
                        pass  # caching is an optimisation, not a requirement
                return rows
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code not in (429, 500, 502, 503, 504):
                    break
                wait = delay
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if retry_after:
                    try:
                        wait = max(wait, float(retry_after))
                    except ValueError:
                        pass
                if attempt < self.max_retries - 1:
                    time.sleep(min(wait, 30.0))
                    delay *= 2
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                ConnectionError,
            ) as exc:
                # Throttling also shows up as a reset connection, so transient
                # network failures retry on the same backoff schedule.
                last = exc
                if attempt < self.max_retries - 1:
                    time.sleep(min(delay, 30.0))
                    delay *= 2
            except Exception as exc:
                last = exc
                break
        hint = ""
        if isinstance(last, urllib.error.HTTPError) and last.code == 429:
            hint = (
                " The public datasets-server throttles unauthenticated clients; "
                "set HF_TOKEN, or use backend=local / backend=lerobot for bulk reads."
            )
        raise BackendUnavailable(
            f"datasets-server rows request failed for {self.repo_id}: {last}.{hint}"
        ) from last

    def _page_cache_file(self, offset: int, length: int) -> Path | None:
        if self._disk_cache is None:
            return None
        rev = self.revision or "main"
        safe_repo = self.repo_id.replace("/", "__")
        return self._disk_cache / safe_repo / rev / f"rows_{offset}_{length}.json"

    def _page(self, page_number: int) -> list[dict[str, Any]]:
        """Fetch one page-aligned block of rows, memoised.

        Page alignment is what keeps this usable: locating an episode by
        bisection then reading it costs a handful of HTTP requests instead of
        one request per row, and neighbouring episodes reuse the same pages.
        """
        if page_number in self._page_cache:
            return self._page_cache[page_number]
        rows = self._fetch_rows(page_number * ROWS_PAGE_LIMIT, ROWS_PAGE_LIMIT)
        self._page_cache[page_number] = rows
        return rows

    def _row(self, global_row: int) -> dict[str, Any] | None:
        page = self._page(global_row // ROWS_PAGE_LIMIT)
        offset_in_page = global_row % ROWS_PAGE_LIMIT
        return page[offset_in_page] if offset_in_page < len(page) else None

    def _episode_rows(self, episode_index: int) -> list[dict[str, Any]]:
        """Rows of one episode, located by bisection over cached pages."""
        if episode_index in self._rows_cache:
            return self._rows_cache[episode_index]

        total = self.schema.total_frames
        if total <= 0:
            raise BackendUnavailable(f"{self.repo_id} reports total_frames={total}")

        # `episode_index` is non-decreasing in row order, so bisect for the
        # first row belonging to this episode.
        lo, hi = 0, total - 1
        start: int | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            row = self._row(mid)
            if row is None:
                hi = mid - 1
                continue
            ep = int(row["episode_index"])
            if ep < episode_index:
                lo = mid + 1
            else:
                if ep == episode_index:
                    start = mid
                hi = mid - 1
        if start is None:
            raise KeyError(
                f"episode {episode_index} not found in {self.repo_id} "
                f"(total_episodes={self.schema.total_episodes})"
            )

        rows: list[dict[str, Any]] = []
        budget = self.max_frames_per_episode
        cursor = start
        while cursor < total:
            row = self._row(cursor)
            if row is None or int(row["episode_index"]) != episode_index:
                break
            rows.append(row)
            cursor += 1
            if budget is not None and len(rows) >= budget:
                break
        if not rows:
            raise KeyError(f"episode {episode_index} has no rows in {self.repo_id}")
        self._rows_cache[episode_index] = rows
        return rows

    def episode_indices(self) -> list[int]:
        return list(self._episodes)

    def read_lowdim(self, episode_index: int) -> LowDimEpisode:
        rows = self._episode_rows(episode_index)
        s_key, a_key = self.cfg.state_key, self.cfg.action_key
        frame_index = np.array([int(r["frame_index"]) for r in rows], dtype=np.int64)
        timestamp = np.array(
            [float(r.get("timestamp", i / self.schema.fps)) for i, r in enumerate(rows)],
            dtype=np.float64,
        )
        state = np.asarray([r[s_key] for r in rows], dtype=np.float32)
        action = np.asarray([r[a_key] for r in rows], dtype=np.float32)
        extras: dict[str, np.ndarray] = {}
        for key in ("index", "next.reward", "next.success", "next.done", "task_index"):
            if key in rows[0]:
                extras[key] = np.asarray(
                    [r[key] for r in rows],
                    dtype=np.float64 if key.startswith("next.") else np.int64,
                )
        task = self.schema.tasks[0] if self.schema.tasks else None
        return LowDimEpisode(
            dataset_id=self.dataset_id,
            episode_index=episode_index,
            frame_index=frame_index,
            timestamp=timestamp,
            state=state,
            action=action,
            task=task,
            extras=extras,
        )

    # -- images ------------------------------------------------------------ #

    def _video_path(self, camera_key: str) -> str:
        if camera_key in self._video_paths:
            return self._video_paths[camera_key]
        from .hub import download_file

        template = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
        filename = template.format(video_key=camera_key, chunk_index=0, file_index=0)
        path = download_file(
            self.repo_id,
            filename,
            repo_type="dataset",
            revision=self.revision,
            cache_dir=self.cache_dir,
        )
        self._video_paths[camera_key] = path
        return path

    def _video(self, camera_key: str) -> _VideoReader:
        if camera_key not in self._videos:
            self._videos[camera_key] = _VideoReader(self._video_path(camera_key))
        return self._videos[camera_key]

    def iter_image_batches(
        self,
        episode_index: int,
        camera_keys: Sequence[str],
        *,
        batch_size: int = 32,
        stride: int = 1,
        max_frames: int | None = None,
    ) -> Iterator[FrameBatch]:
        low = self.read_lowdim(episode_index)
        if "index" not in low.extras:
            raise BackendUnavailable(
                "hub_rows needs the global 'index' column to address video frames; "
                f"{self.repo_id} does not expose it."
            )
        global_index = low.extras["index"].astype(np.int64)
        sel = np.arange(0, low.num_frames, max(1, stride))
        if max_frames is not None:
            sel = sel[:max_frames]
        for start in range(0, len(sel), batch_size):
            pos = sel[start : start + batch_size]
            images: dict[str, np.ndarray] = {}
            for cam in camera_keys:
                reader = self._video(cam)
                stack = [reader.read(int(global_index[p])) for p in pos]
                images[cam] = np.stack(stack, axis=0)
            yield FrameBatch(
                episode_index=episode_index,
                frame_index=low.frame_index[pos],
                images=images,
            )

    def verify_alignment(
        self, episode_index: int | None = None, *, num_probes: int = 4
    ) -> dict[str, Any]:
        """Report that visual-state alignment needs a dataset-specific detector."""
        return {
            "status": "not_applicable",
            "reason": "visual-state alignment detector is not configured for this dataset",
        }

    def close(self) -> None:
        for reader in self._videos.values():
            reader.close()
        self._videos.clear()


# --------------------------------------------------------------------------- #
# local v3.0 backend
# --------------------------------------------------------------------------- #


class LocalV3FrameSource(FrameSource):
    """Read a downloaded LeRobot v3.0 dataset directory without torch.

    Uses ``pyarrow`` directly rather than ``pandas.read_parquet`` so list-valued
    state/action columns are flattened to numpy arrays. Video frames are
    addressed through ``meta/episodes/*.parquet``, which provides each
    episode's video file and its ``from_timestamp`` mapping.
    """

    DATA_COLUMNS = ("episode_index", "frame_index", "timestamp", "index")
    OPTIONAL_COLUMNS = ("next.reward", "next.success", "next.done", "task_index")

    def __init__(
        self,
        cfg: DatasetConfig,
        root: str | Path,
        *,
        episodes: Sequence[int] | None = None,
    ) -> None:
        self.cfg = cfg
        self.root = Path(root)
        info_path = self.root / "meta" / "info.json"
        if not info_path.exists():
            raise BackendUnavailable(
                f"{self.root} is not a LeRobot dataset root (missing meta/info.json)"
            )
        self._info = json.loads(info_path.read_text(encoding="utf-8"))
        self._columns: dict[str, np.ndarray] = {}
        self._episode_meta: dict[int, dict[str, Any]] = {}
        self._videos: dict[str, _VideoReader] = {}
        self._row_ranges: dict[int, tuple[int, int]] = {}

        self._load_episode_meta()
        self._load_columns()

        available = sorted(self._row_ranges)
        if not available:
            raise BackendUnavailable(f"no episodes found under {self.root}")
        wanted = {int(e) for e in episodes} if episodes is not None else None
        if wanted is not None:
            unknown = sorted(wanted - set(available))
            if unknown:
                raise KeyError(f"requested episode(s) {unknown} absent from {self.root}")
        self._episodes = [e for e in available if wanted is None or e in wanted]

        self.schema = schema_from_info(
            self._info,
            cfg,
            revision=cfg.revision,
            tasks=self._load_tasks(),
            episode_lengths={
                e: int(stop - start) for e, (start, stop) in self._row_ranges.items()
            },
            source="local_v3",
        )

    # -- metadata ---------------------------------------------------------- #

    @staticmethod
    def _read_table(path: Path, columns: Sequence[str] | None = None):
        try:
            import pyarrow.parquet as pq
        except Exception as exc:
            raise BackendUnavailable(
                "the local backend needs pyarrow: pip install 'pyarrow>=21'"
            ) from exc
        # ``ParquetFile.schema`` is the *physical* parquet schema, whose names
        # are flattened leaf paths ("observation.state.list.element"); the Arrow
        # schema is what ``read_table(columns=...)`` matches against.
        available = set(pq.ParquetFile(path).schema_arrow.names)
        cols = [c for c in columns if c in available] if columns else None
        return pq.read_table(path, columns=cols)

    @staticmethod
    def _to_numpy(table, name: str) -> np.ndarray | None:
        """Column -> numpy, flattening fixed-width list columns in one step."""
        if name not in table.schema.names:
            return None
        import pyarrow as pa

        col = table.column(name).combine_chunks()
        if (
            pa.types.is_list(col.type)
            or pa.types.is_large_list(col.type)
            or pa.types.is_fixed_size_list(col.type)
        ):
            flat = col.flatten().to_numpy(zero_copy_only=False)
            return flat.reshape(len(col), -1)
        return col.to_numpy(zero_copy_only=False)

    def _load_episode_meta(self) -> None:
        """Episode row ranges and per-camera video placement."""
        shards = sorted((self.root / "meta" / "episodes").rglob("*.parquet"))
        if shards:
            for shard in shards:
                table = self._read_table(shard)
                names = list(table.schema.names)
                for i in range(table.num_rows):
                    row = {k: table.column(k)[i].as_py() for k in names}
                    ep = int(row["episode_index"])
                    start = row.get("dataset_from_index")
                    stop = row.get("dataset_to_index")
                    if start is not None and stop is not None:
                        self._row_ranges[ep] = (int(start), int(stop))
                    self._episode_meta[ep] = row
            return
        # v2.1-style layout: episodes.jsonl carries only lengths.
        jsonl = self.root / "meta" / "episodes.jsonl"
        if jsonl.exists():
            cursor = 0
            for line in jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                ep = int(row["episode_index"])
                length = int(row["length"])
                self._row_ranges[ep] = (cursor, cursor + length)
                self._episode_meta[ep] = row
                cursor += length

    def _load_columns(self) -> None:
        shards = sorted((self.root / "data").rglob("*.parquet"))
        if not shards:
            raise BackendUnavailable(f"no parquet shards under {self.root / 'data'}")
        wanted = (
            *self.DATA_COLUMNS,
            *self.OPTIONAL_COLUMNS,
            self.cfg.state_key,
            self.cfg.action_key,
        )
        parts: dict[str, list[np.ndarray]] = {}
        for shard in shards:
            table = self._read_table(shard, wanted)
            for name in wanted:
                arr = self._to_numpy(table, name)
                if arr is not None:
                    parts.setdefault(name, []).append(arr)
        for name, chunks in parts.items():
            self._columns[name] = (
                chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
            )
        for required in (
            "episode_index",
            "frame_index",
            self.cfg.state_key,
            self.cfg.action_key,
        ):
            if required not in self._columns:
                raise BackendUnavailable(
                    f"column {required!r} missing from the parquet shards of {self.root}"
                )
        if not self._row_ranges:
            # No episode metadata: derive ranges from the episode_index column.
            ep_col = self._columns["episode_index"].astype(np.int64)
            for ep in np.unique(ep_col):
                pos = np.nonzero(ep_col == ep)[0]
                self._row_ranges[int(ep)] = (int(pos[0]), int(pos[-1]) + 1)

    def _load_tasks(self) -> list[str]:
        jsonl = self.root / "meta" / "tasks.jsonl"
        if jsonl.exists():
            return [
                json.loads(line)["task"]
                for line in jsonl.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        parquet = self.root / "meta" / "tasks.parquet"
        if not parquet.exists():
            return []
        try:
            table = self._read_table(parquet)
        except BackendUnavailable:
            return []
        for name in ("task", "tasks", "task_description"):
            if name in table.schema.names:
                return [str(v) for v in table.column(name).to_pylist()]
        # v3.0 stores the task string as the pandas index and keeps
        # ``task_index`` as the only real column.
        index_cols = [n for n in table.schema.names if n.startswith("__index_level_")]
        if index_cols:
            return [str(v) for v in table.column(index_cols[0]).to_pylist()]
        from .hub import _scan_parquet_strings

        return _scan_parquet_strings(parquet)

    # -- reading ----------------------------------------------------------- #

    def episode_indices(self) -> list[int]:
        return list(self._episodes)

    def read_lowdim(self, episode_index: int) -> LowDimEpisode:
        if episode_index not in self._row_ranges:
            raise KeyError(f"episode {episode_index} absent from {self.root}")
        start, stop = self._row_ranges[episode_index]
        cols = self._columns
        extras: dict[str, np.ndarray] = {}
        for key in ("index", *self.OPTIONAL_COLUMNS):
            if key in cols:
                extras[key] = np.asarray(cols[key][start:stop])
        timestamp = (
            np.asarray(cols["timestamp"][start:stop], dtype=np.float64)
            if "timestamp" in cols
            else np.arange(stop - start, dtype=np.float64) / self.schema.fps
        )
        tasks = self._episode_meta.get(episode_index, {}).get("tasks")
        if isinstance(tasks, str):
            task = tasks
        elif isinstance(tasks, (list, tuple, np.ndarray)) and len(tasks):
            task = str(tasks[0])
        else:
            task = self.schema.tasks[0] if self.schema.tasks else None
        return LowDimEpisode(
            dataset_id=self.dataset_id,
            episode_index=episode_index,
            frame_index=np.asarray(cols["frame_index"][start:stop], dtype=np.int64),
            timestamp=timestamp,
            state=np.asarray(cols[self.cfg.state_key][start:stop], dtype=np.float32),
            action=np.asarray(cols[self.cfg.action_key][start:stop], dtype=np.float32),
            task=task,
            extras=extras,
        )

    def _video_location(self, episode_index: int, camera_key: str) -> tuple[Path, int]:
        """``(video_path, frame_number_of_this_episode_start)``."""
        meta = self._episode_meta.get(episode_index, {})
        chunk = meta.get(f"videos/{camera_key}/chunk_index", 0)
        file_index = meta.get(f"videos/{camera_key}/file_index", 0)
        from_ts = meta.get(f"videos/{camera_key}/from_timestamp")
        template = self._info.get(
            "video_path",
            "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        )
        rel = template.format(
            video_key=camera_key,
            chunk_index=int(chunk or 0),
            file_index=int(file_index or 0),
        )
        path = self.root / rel
        if not path.exists():
            raise BackendUnavailable(
                f"video file missing: {path}. Re-run `svdt download` with videos enabled."
            )
        if from_ts is None:
            # Single-file dataset without per-episode video metadata: the global
            # row index doubles as the frame number.
            start, _ = self._row_ranges[episode_index]
            index_col = self._columns.get("index")
            offset = int(index_col[start]) if index_col is not None else start
            return path, offset
        return path, int(round(float(from_ts) * self.schema.fps))

    def _video(self, path: Path) -> _VideoReader:
        key = str(path)
        if key not in self._videos:
            self._videos[key] = _VideoReader(path)
        return self._videos[key]

    def iter_image_batches(
        self,
        episode_index: int,
        camera_keys: Sequence[str],
        *,
        batch_size: int = 32,
        stride: int = 1,
        max_frames: int | None = None,
    ) -> Iterator[FrameBatch]:
        low = self.read_lowdim(episode_index)
        locations = {cam: self._video_location(episode_index, cam) for cam in camera_keys}
        sel = np.arange(0, low.num_frames, max(1, stride))
        if max_frames is not None:
            sel = sel[:max_frames]
        for start in range(0, len(sel), batch_size):
            pos = sel[start : start + batch_size]
            images: dict[str, np.ndarray] = {}
            for cam in camera_keys:
                path, first = locations[cam]
                reader = self._video(path)
                images[cam] = np.stack(
                    [reader.read(first + int(low.frame_index[p])) for p in pos]
                )
            yield FrameBatch(
                episode_index=episode_index,
                frame_index=low.frame_index[pos],
                images=images,
            )

    def verify_alignment(
        self, episode_index: int | None = None, *, num_probes: int = 4
    ) -> dict[str, Any]:
        """Report that visual-state alignment needs a dataset-specific detector."""
        return {
            "status": "not_applicable",
            "reason": "visual-state alignment detector is not configured for this dataset",
        }

    def close(self) -> None:
        for reader in self._videos.values():
            reader.close()
        self._videos.clear()


# --------------------------------------------------------------------------- #
# lerobot backend
# --------------------------------------------------------------------------- #


class LeRobotFrameSource(FrameSource):
    """The real thing: delegates decoding and metadata to ``LeRobotDataset``.

    Verified against lerobot 0.6.1, whose constructor accepts
    ``(repo_id, root, episodes, revision, video_backend, ...)`` and whose
    metadata object exposes ``features``/``fps``/``tasks``.
    """

    def __init__(
        self,
        cfg: DatasetConfig,
        *,
        episodes: Sequence[int] | None = None,
        video_backend: str | None = None,
    ) -> None:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except Exception as exc:
            raise BackendUnavailable(
                "the lerobot backend needs the lerobot package: "
                "pip install 'svdt[lerobot]' (requires an importable torch)"
            ) from exc
        self.cfg = cfg
        self.dataset = LeRobotDataset(
            cfg.repo_id,
            root=cfg.root,
            episodes=list(episodes) if episodes is not None else None,
            revision=cfg.revision,
            video_backend=video_backend,
        )
        meta = self.dataset.meta
        info = dict(getattr(meta, "info", {}) or {})
        if "features" not in info:
            info["features"] = {
                k: dict(v) for k, v in dict(getattr(meta, "features", {})).items()
            }
            info.setdefault("fps", getattr(meta, "fps", None))
            info.setdefault("total_episodes", getattr(meta, "total_episodes", 0))
            info.setdefault("total_frames", getattr(meta, "total_frames", 0))
        tasks = getattr(meta, "tasks", None)
        task_list: list[str] = []
        if tasks is not None:
            try:
                task_list = [str(t) for t in list(tasks)]
            except Exception:  # pragma: no cover - pandas index variants
                task_list = []
        self.schema = schema_from_info(
            info,
            cfg,
            revision=getattr(meta, "revision", None) or cfg.revision,
            tasks=task_list,
            source="lerobot",
        )
        self._episodes = (
            sorted({int(e) for e in episodes})
            if episodes is not None
            else list(range(self.schema.total_episodes))
        )

    def episode_indices(self) -> list[int]:
        return list(self._episodes)

    def _rows_for(self, episode_index: int) -> range:
        ds = self.dataset
        for attr in ("episode_data_index", "meta"):
            holder = getattr(ds, attr, None)
            idx = getattr(holder, "episode_data_index", holder)
            if isinstance(idx, dict) and "from" in idx and "to" in idx:
                start = int(idx["from"][episode_index])
                stop = int(idx["to"][episode_index])
                return range(start, stop)
        raise BackendUnavailable(
            "could not locate episode row ranges on this LeRobotDataset version"
        )

    def read_lowdim(self, episode_index: int) -> LowDimEpisode:
        rows = self._rows_for(episode_index)
        hf = self.dataset.hf_dataset.select_columns(
            [
                c
                for c in (
                    "episode_index",
                    "frame_index",
                    "timestamp",
                    "index",
                    self.cfg.state_key,
                    self.cfg.action_key,
                )
                if c in self.dataset.hf_dataset.column_names
            ]
        )
        batch = hf[rows.start : rows.stop]
        return LowDimEpisode(
            dataset_id=self.dataset_id,
            episode_index=episode_index,
            frame_index=np.asarray(batch["frame_index"], dtype=np.int64),
            timestamp=np.asarray(batch["timestamp"], dtype=np.float64),
            state=np.asarray(batch[self.cfg.state_key], dtype=np.float32),
            action=np.asarray(batch[self.cfg.action_key], dtype=np.float32),
            task=self.schema.tasks[0] if self.schema.tasks else None,
            extras=(
                {"index": np.asarray(batch["index"], dtype=np.int64)}
                if "index" in batch
                else {}
            ),
        )

    def iter_image_batches(
        self,
        episode_index: int,
        camera_keys: Sequence[str],
        *,
        batch_size: int = 32,
        stride: int = 1,
        max_frames: int | None = None,
    ) -> Iterator[FrameBatch]:
        rows = list(self._rows_for(episode_index))[:: max(1, stride)]
        if max_frames is not None:
            rows = rows[:max_frames]
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            items = [self.dataset[i] for i in chunk]
            images: dict[str, np.ndarray] = {}
            for cam in camera_keys:
                stack = [_to_uint8_hwc(item[cam]) for item in items]
                images[cam] = np.stack(stack, axis=0)
            yield FrameBatch(
                episode_index=episode_index,
                frame_index=np.asarray(
                    [int(item["frame_index"]) for item in items], dtype=np.int64
                ),
                images=images,
            )


def _to_uint8_hwc(value: Any) -> np.ndarray:
    """Normalise a LeRobot image tensor to HWC uint8 RGB."""
    arr = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[0] < arr.shape[-1]:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        scale = 255.0 if float(np.nanmax(arr)) <= 1.0 + 1e-6 else 1.0
        arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return arr


# --------------------------------------------------------------------------- #
# factory
# --------------------------------------------------------------------------- #


def make_frame_source(
    cfg: DatasetConfig,
    *,
    backend: str = "auto",
    episodes: Sequence[int] | None = None,
    max_frames_per_episode: int | None = None,
    cache_dir: str | None = None,
    synthetic_kwargs: dict[str, Any] | None = None,
) -> FrameSource:
    """Build a frame source.

    ``backend="auto"`` prefers fidelity over convenience: ``lerobot`` if it
    imports, else a local v3.0 root if one is configured, else ``hub_rows``.
    It never silently falls back to ``synthetic`` -- fake data must be asked
    for by name so a result can never be mistaken for a real one.
    """
    order: list[str]
    if backend == "auto":
        order = ["lerobot", "local", "hub_rows"]
    else:
        order = [backend]

    errors: list[str] = []
    for name in order:
        try:
            if name == "synthetic":
                return SyntheticFrameSource(cfg, **(synthetic_kwargs or {}))
            if name == "lerobot":
                return LeRobotFrameSource(cfg, episodes=episodes)
            if name == "local":
                if not cfg.root:
                    raise BackendUnavailable("dataset.root is not set")
                return LocalV3FrameSource(cfg, cfg.root, episodes=episodes)
            if name == "hub_rows":
                from .hub import fetch_dataset_info_json, fetch_tasks_best_effort

                info = fetch_dataset_info_json(
                    cfg.repo_id, revision=cfg.revision, cache_dir=cache_dir
                )
                tasks, _ = fetch_tasks_best_effort(
                    cfg.repo_id, revision=cfg.revision, cache_dir=cache_dir
                )
                return HubRowsFrameSource(
                    cfg,
                    info=info,
                    revision=cfg.revision,
                    tasks=tasks or ([cfg.task_prompt] if cfg.task_prompt else []),
                    episodes=episodes,
                    max_frames_per_episode=max_frames_per_episode,
                    cache_dir=cache_dir,
                )
            raise BackendUnavailable(f"unknown backend {name!r}")
        except BackendUnavailable as exc:
            errors.append(f"{name}: {exc}")
        except Exception as exc:  # a real failure in a named backend must surface
            if backend != "auto":
                raise
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise BackendUnavailable(
        "no usable frame source. Tried:\n  " + "\n  ".join(errors)
    )
