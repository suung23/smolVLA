r"""Camera-level selective input (contribution 3).

Sample-level weighting treats a transition as one unit: if the overhead camera
is occluded, the whole sample is down-weighted, even though the two wrist
cameras still see the scene and the recorded action is correct. In the team's
v1 datasets that is exactly the situation: steam and the detergent-bottle
occluder are composited into ``cam_high`` only.

This module moves the decision down to the camera:

1. **Evaluate** every camera of every transition:

   .. math::

      u_c(t) = \frac{\beta_{iq}\, q^{iq}_c(t) + \beta_p\, q^{perc}_c(t)}{\beta_{iq} + \beta_p}

   ``q^iq_c`` is the per-camera image-quality score ``svdt score`` already
   stores (``q_image_quality__<camera>``). ``q^perc_c`` is the detector's
   per-camera confidence (``seg_confidence__<role>__<camera>``), normalised by
   its own reference percentile; it is what notices an occluder that leaves
   the image sharp and well exposed. A missing term is dropped and the betas
   renormalised.

2. **Select** what the policy sees: camera ``c`` is masked in transition ``t``
   when ``u_c(t) < threshold`` (:class:`CameraGate`). The best camera is never
   masked, so no sample is left blind.

3. **Weight** what is left. ``weighting.method: selective`` uses

   .. math::

      w_{i,k} = \mathrm{clip}\big(\mathrm{mean}_{c \in kept(t_i)} u_c(t_i)\big)
                \cdot \mathrm{clip}\big(c_{t_i + k}\big)

   so the observation weight comes only from the views the policy actually
   receives, and the action weight is the recorded action's reliability, step
   by step, as in ``factorized``.

The ``random`` gate is the control: the same per-camera masking *rate*, at
random transitions. If ``trust`` beats ``random``, the gain comes from *which*
views were removed, not from camera-dropout augmentation.

Nothing here needs torch; :meth:`CameraGate.apply` touches a batch only through
item assignment, so it works on torch tensors and numpy arrays alike.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from ..config import SelectiveInputConfig, WeightingConfig
from ..ids import TransitionID
from ..scoring.sidecar import ScoreSidecar
from .weights import WeightResult, _weights_from_coefficients


class SelectiveInputError(ValueError):
    """The sidecar cannot support camera-level selection as configured."""


# --------------------------------------------------------------------------- #
# per-camera trust
# --------------------------------------------------------------------------- #


def fill_nearest_within_episode(
    values: np.ndarray, episode_index: np.ndarray, frame_index: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fill NaNs from the nearest scored frame of the same episode.

    ``svdt score --stride k`` measures every k-th frame; the rows in between
    are NaN. Ties go to the earlier frame, as in q_perception's stride
    alignment. Returns ``(filled, was_filled)``; an episode with no finite
    value at all stays NaN.
    """
    vals = np.asarray(values, dtype=np.float64).copy()
    filled = np.zeros(vals.shape, dtype=bool)
    ep = np.asarray(episode_index)
    fr = np.asarray(frame_index)
    for e in np.unique(ep):
        rows = np.nonzero(ep == e)[0]
        order = rows[np.argsort(fr[rows], kind="stable")]
        v = vals[order]
        ok = np.isfinite(v)
        if ok.all() or not ok.any():
            continue
        f = fr[order].astype(np.float64)
        src_f = f[ok]
        src_v = v[ok]
        holes = np.nonzero(~ok)[0]
        pos = np.searchsorted(src_f, f[holes])
        left = np.clip(pos - 1, 0, src_f.size - 1)
        right = np.clip(pos, 0, src_f.size - 1)
        dl = np.abs(f[holes] - src_f[left])
        dr = np.abs(src_f[right] - f[holes])
        pick = np.where(dl <= dr, left, right)
        v[holes] = src_v[pick]
        vals[order] = v
        filled[order[holes]] = True
    return vals, filled


def _perception_for_camera(
    sidecar: ScoreSidecar, camera: str, cfg: SelectiveInputConfig
) -> tuple[np.ndarray | None, list[str]]:
    """Best normalised detector confidence over ``cfg.perception_roles``."""
    per_role: list[np.ndarray] = []
    used: list[str] = []
    if cfg.perception_source == "visibility":
        for role in cfg.perception_roles:
            col = f"seg_visibility__{role}__{camera}"
            if col in sidecar.raw:
                per_role.append(np.clip(np.asarray(sidecar.raw[col], dtype=np.float64), 0.0, 1.0))
                used.append(col)
        if not per_role:
            return None, used
        stack = np.stack(per_role, axis=0)
        with np.errstate(invalid="ignore"):
            best = np.where(
                np.isfinite(stack).any(axis=0),
                np.nanmax(np.where(np.isfinite(stack), stack, -np.inf), axis=0),
                np.nan,
            )
        return best, used
    for role in cfg.perception_roles:
        col = f"seg_confidence__{role}__{camera}"
        if col not in sidecar.raw:
            continue
        score = np.asarray(sidecar.raw[col], dtype=np.float64)
        ev_col = f"seg_evidence__{role}__{camera}"
        if ev_col in sidecar.raw:
            ev = np.asarray(sidecar.raw[ev_col], dtype=np.float64)
            # Evidence codes: -1 not sampled (strided frame), 0 nothing found, 1 detected.
            # Sampled and nothing found -> 0 (a miss is evidence); unsampled -> NaN,
            # so the stride fill below takes the nearest scored frame instead of 0.
            sampled = np.isfinite(ev) & (ev >= 0)
            score = np.where(ev > 0.5, score, np.where(sampled, 0.0, np.nan))
        finite = score[np.isfinite(score) & (score > 0)]
        if finite.size == 0:
            continue
        ref = float(np.percentile(finite, cfg.perception_reference_percentile))
        if ref <= 1e-12:
            continue
        per_role.append(np.clip(score / ref, 0.0, 1.0))
        used.append(col)
    if not per_role:
        return None, used
    stack = np.stack(per_role, axis=0)
    with np.errstate(invalid="ignore"):
        best = np.where(np.isfinite(stack).any(axis=0), np.nanmax(np.where(np.isfinite(stack), stack, -np.inf), axis=0), np.nan)
    return best, used


@dataclass
class CameraTrust:
    """``u[n, c]`` for the sidecar's transitions and the eligible cameras."""

    cameras: list[str]
    u: np.ndarray  # (N, C) float, NaN = no evidence for that camera
    meta: dict[str, Any] = field(default_factory=dict)
    #: ``combine: either`` only: each term's (N, C) score, stride-filled like
    #: ``u``; NaN where the camera has no such term.
    terms: dict[str, np.ndarray] = field(default_factory=dict)


def camera_trust(
    sidecar: ScoreSidecar, cameras: Sequence[str], cfg: SelectiveInputConfig
) -> CameraTrust:
    """Per-camera trust ``u_c(t)`` from the per-camera sidecar columns."""
    if not cameras:
        raise SelectiveInputError("camera-level selection needs at least one camera")
    columns: list[np.ndarray] = []
    term_columns: dict[str, list[np.ndarray]] = {"image_quality": [], "perception": []}
    meta: dict[str, Any] = {"per_camera": {}}
    for cam in cameras:
        iq_col = f"q_image_quality__{cam}"
        iq = sidecar.raw.get(iq_col)
        perc, perc_cols = (
            _perception_for_camera(sidecar, cam, cfg) if cfg.beta_perception > 0 else (None, [])
        )
        if iq is None and perc is None:
            have = sorted(k for k in sidecar.raw if k.endswith(f"__{cam}"))[:8]
            raise SelectiveInputError(
                f"sidecar {sidecar.dataset_id!r} has no per-camera score for {cam!r}: "
                f"expected {iq_col!r} (from `svdt score`) or seg_confidence__<role>__{cam}. "
                f"Columns for this camera: {have or 'none'}. Is the camera key spelled "
                "as in dataset.cameras?"
            )
        num = np.zeros(len(sidecar), dtype=np.float64)
        den = np.zeros(len(sidecar), dtype=np.float64)
        lowest = np.full(len(sidecar), np.inf)
        for name, arr, beta in (
            ("image_quality", iq, cfg.beta_image_quality),
            ("perception", perc, cfg.beta_perception),
        ):
            if arr is None or beta <= 0:
                if cfg.combine == "either":
                    term_columns[name].append(np.full(len(sidecar), np.nan))
                continue
            a = np.asarray(arr, dtype=np.float64)
            if cfg.combine == "either":
                t = np.where(np.isfinite(a), np.clip(a, 0.0, 1.0), np.nan)
                term_columns[name].append(
                    fill_nearest_within_episode(t, sidecar.episode_index, sidecar.frame_index)[0]
                )
            ok = np.isfinite(a)
            num += np.where(ok, beta * np.clip(a, 0.0, 1.0), 0.0)
            den += np.where(ok, beta, 0.0)
            lowest = np.where(ok, np.minimum(lowest, np.clip(a, 0.0, 1.0)), lowest)
        if cfg.combine in {"min", "either"}:
            u = np.where(np.isfinite(lowest), lowest, np.nan)
        else:
            u = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
        u, filled = fill_nearest_within_episode(u, sidecar.episode_index, sidecar.frame_index)
        columns.append(u)
        meta["per_camera"][cam] = {
            "image_quality_column": iq_col if iq is not None else None,
            "perception_columns": perc_cols,
            "n_stride_filled": int(filled.sum()),
            "n_no_evidence": int((~np.isfinite(u)).sum()),
            "mean_u": round(float(np.nanmean(u)), 6) if np.isfinite(u).any() else None,
        }
    meta["formula"] = (
        "mask if any of q_iq_c, q_perc_c < its own threshold; u_c = min" if cfg.combine == "either"
        else "u_c = min(q_iq_c, q_perc_c)" if cfg.combine == "min"
        else "u_c = (b_iq*q_iq_c + b_p*q_perc_c) / (b_iq + b_p)"
    ) + ", missing terms dropped"
    meta["perception_source"] = cfg.perception_source
    meta["beta_image_quality"] = cfg.beta_image_quality
    meta["beta_perception"] = cfg.beta_perception
    terms = (
        {k: np.stack(v, axis=1) for k, v in term_columns.items()} if cfg.combine == "either" else {}
    )
    return CameraTrust(cameras=list(cameras), u=np.stack(columns, axis=1), meta=meta, terms=terms)


def camera_thresholds(
    trust: CameraTrust, cfg: SelectiveInputConfig, values: np.ndarray | None = None
) -> np.ndarray:
    """Per-camera masking threshold: ``cfg.threshold`` or median - k * MAD.

    ``values`` defaults to ``trust.u``; pass one of ``trust.terms`` to get that
    term's thresholds.
    """
    u = trust.u if values is None else values
    if cfg.threshold_mode != "robust":
        return np.full(u.shape[1], float(cfg.threshold))
    out = np.full(u.shape[1], -np.inf)
    for i in range(u.shape[1]):
        col = u[:, i]
        col = col[np.isfinite(col)]
        if col.size:
            med = float(np.median(col))
            dev = np.abs(col - med)
            mad = float(np.median(dev))
            if mad == 0.0 and (dev > 0).any():
                # More than half the values tie at the median (a score clipped
                # at 1, e.g. visibility): take the spread of the untied ones,
                # instead of a zero scale that would mask everything below 1.
                mad = float(np.median(dev[dev > 0]))
            out[i] = med - cfg.robust_k * 1.4826 * mad
    return out


def trust_keep_mask(trust: CameraTrust, cfg: SelectiveInputConfig) -> np.ndarray:
    """``keep[n, c]``: True where camera ``c`` is fed in transition ``n``.

    A camera with no evidence (NaN) is kept: the gate removes views it has a
    reason to distrust, never views it simply could not score.
    """
    u = trust.u
    if trust.terms:
        keep = np.ones(u.shape, dtype=bool)
        for t in trust.terms.values():
            keep &= ~(np.isfinite(t) & (t < camera_thresholds(trust, cfg, t)[None, :]))
    else:
        keep = ~(np.isfinite(u) & (u < camera_thresholds(trust, cfg)[None, :]))
    if cfg.keep_at_least_one and u.shape[1] > 0:
        blind = ~keep.any(axis=1)
        if blind.any():
            best = np.argmax(np.where(np.isfinite(u), u, -np.inf), axis=1)
            keep[np.nonzero(blind)[0], best[blind]] = True
    return keep


# --------------------------------------------------------------------------- #
# loss weights for weighting.method = selective
# --------------------------------------------------------------------------- #


def selective_weights(
    weighting: WeightingConfig,
    sidecar: ScoreSidecar,
    trust: CameraTrust,
    keep: np.ndarray,
) -> WeightResult:
    """``w_obs`` from the kept cameras' trust, ``w_act`` from ``c`` (per step)."""
    u = np.where(keep, trust.u, np.nan)
    with np.errstate(invalid="ignore"):
        counts = np.isfinite(u).sum(axis=1)
        obs_trust = np.where(counts > 0, np.nansum(u, axis=1) / np.maximum(counts, 1), np.nan)
    if sidecar.c is None:
        raise SelectiveInputError(
            "weighting.method=selective needs the action reliability c_t; run "
            "`svdt score` with reliability enabled"
        )
    keys = np.asarray(sidecar.keys, dtype=object)
    obs = _weights_from_coefficients(
        weighting,
        {"v": 1.0},
        keys=keys,
        values_in={"v": obs_trust, "c": sidecar.c, "q_perception": None},
        v_model_score_terms=(),
        alpha=None,
        label="selective:observation",
    )
    act = _weights_from_coefficients(
        weighting,
        {"c": 1.0},
        keys=keys,
        values_in={"v": None, "c": sidecar.c, "q_perception": None},
        v_model_score_terms=(),
        alpha=None,
        label="selective:action",
    )
    masked = ~keep
    meta = dict(obs.meta)
    meta.update(
        {
            "method": "selective",
            "uses_visibility": False,
            "uses_reliability": True,
            "uses_camera_trust": True,
            "formula": "w[i,k] = clip(mean_{c kept} u_c(t_i)) * clip(c(t_i + k))",
            "cameras": trust.cameras,
            "mask_rate_by_camera": {
                cam: round(float(masked[:, j].mean()), 6) for j, cam in enumerate(trust.cameras)
            },
            "n_action_missing": int(act.missing.sum()),
            "camera_trust": trust.meta,
        }
    )
    return WeightResult(
        keys=keys,
        w=obs.w,
        trust=obs.trust,
        missing=obs.missing,
        dropped=obs.dropped | act.dropped,
        meta=meta,
        w_action=act.w,
    )


# --------------------------------------------------------------------------- #
# the training-time gate
# --------------------------------------------------------------------------- #


class CameraGate:
    """Masks cameras in a training batch, by trust or at a matched random rate.

    Transitions are addressed by ``(dataset_id, episode_index, frame_index)``
    from the batch itself, like :class:`~svdt.weighting.sample_weighter.TrustSampleWeighter`.
    A transition missing from the sidecar keeps every camera.
    """

    def __init__(
        self,
        cfg: SelectiveInputConfig,
        *,
        cameras: Sequence[str],
        sidecar: ScoreSidecar | None,
        dataset_id: str | None = None,
    ) -> None:
        cfg.validate()
        if cfg.gating == "off":
            raise ValueError("CameraGate is only built for gating trust|random")
        self.cfg = cfg
        self.cameras = list(cfg.cameras or cameras)
        if not self.cameras:
            raise SelectiveInputError("no cameras to gate: set selective_input.cameras or dataset.cameras")
        self.dataset_id = dataset_id or (sidecar.dataset_id if sidecar is not None else None)
        self.trust: CameraTrust | None = None
        self.keep: np.ndarray | None = None
        self._lookup: dict[str, int] = {}
        self.drop_rate: dict[str, float] = {}
        self._rng = np.random.default_rng(cfg.seed)
        self._seen = 0
        self._masked = np.zeros(len(self.cameras), dtype=np.int64)

        if sidecar is not None:
            self.trust = camera_trust(sidecar, self.cameras, cfg)
            self.keep = trust_keep_mask(self.trust, cfg)
            self._lookup = {str(k): i for i, k in enumerate(sidecar.keys)}
            self.drop_rate = {
                cam: float((~self.keep[:, j]).mean()) for j, cam in enumerate(self.cameras)
            }
        if cfg.gating == "trust" and sidecar is None:
            raise SelectiveInputError("trust gating needs the score sidecar")
        if cfg.gating == "random":
            if cfg.random_drop_rate is not None:
                self.drop_rate = {cam: float(cfg.random_drop_rate) for cam in self.cameras}
            elif sidecar is None:
                raise SelectiveInputError(
                    "random gating matches the trust gate's per-camera rate, which needs "
                    "the sidecar; or set selective_input.random_drop_rate"
                )

    # -- decisions --------------------------------------------------------- #

    def keep_for(self, episode_index: Sequence[int], frame_index: Sequence[int]) -> np.ndarray:
        """``keep[b, c]`` for one batch."""
        n = len(episode_index)
        if self.cfg.gating == "random":
            rates = np.array([self.drop_rate.get(c, 0.0) for c in self.cameras])
            keep = self._rng.random((n, len(self.cameras))) >= rates[None, :]
            if self.cfg.keep_at_least_one:
                blind = ~keep.any(axis=1)
                if blind.any():
                    keep[np.nonzero(blind)[0], self._rng.integers(0, len(self.cameras), blind.sum())] = True
            return keep
        assert self.keep is not None
        out = np.ones((n, len(self.cameras)), dtype=bool)
        for i, (e, f) in enumerate(zip(episode_index, frame_index)):
            key = TransitionID(self.dataset_id, int(e), int(f)).key
            pos = self._lookup.get(key)
            if pos is not None:
                out[i] = self.keep[pos]
        return out

    def apply(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Mask the gated cameras of ``batch`` in place; returns batch stats.

        Call it after frames are scaled to [0, 1] and before the policy's
        preprocessor, so ``fill: gray`` (0.5) means mid-grey in pixel space.
        """
        from .sample_weighter import _batch_indices

        ep, fr = _batch_indices(batch)
        keep = self.keep_for(ep, fr)
        fill = 0.0 if self.cfg.fill == "zero" else 0.5
        stats: dict[str, Any] = {"gating": self.cfg.gating}
        for j, cam in enumerate(self.cameras):
            if cam not in batch:
                continue
            drop = np.nonzero(~keep[:, j])[0]
            if drop.size:
                images = batch[cam]
                if hasattr(images, "device"):
                    import torch

                    idx = torch.as_tensor(drop, device=images.device)
                    images[idx] = fill
                else:
                    images[drop] = fill
            self._masked[j] += int(drop.size)
            stats[f"mask_rate__{cam.split('.')[-1]}"] = round(float(drop.size / max(len(ep), 1)), 4)
        self._seen += len(ep)
        return stats

    def get_stats(self) -> dict[str, Any]:
        return {
            "gating": self.cfg.gating,
            "cameras": self.cameras,
            "threshold": self.cfg.threshold if self.cfg.gating == "trust" else None,
            "threshold_mode": self.cfg.threshold_mode,
            "camera_thresholds": (
                {
                    cam: round(float(th), 6)
                    for cam, th in zip(self.cameras, camera_thresholds(self.trust, self.cfg))
                }
                if self.trust is not None and self.cfg.gating == "trust"
                else None
            ),
            "term_thresholds": (
                {
                    name: {
                        cam: (round(float(th), 6) if np.isfinite(th) else None)
                        for cam, th in zip(self.cameras, camera_thresholds(self.trust, self.cfg, t))
                    }
                    for name, t in self.trust.terms.items()
                }
                if self.trust is not None and self.trust.terms and self.cfg.gating == "trust"
                else None
            ),
            "target_drop_rate": self.drop_rate,
            "observed_drop_rate": {
                cam: round(float(self._masked[j] / max(self._seen, 1)), 6)
                for j, cam in enumerate(self.cameras)
            },
            "samples_seen": self._seen,
            "fill": self.cfg.fill,
            "camera_trust": self.trust.meta if self.trust is not None else None,
        }
