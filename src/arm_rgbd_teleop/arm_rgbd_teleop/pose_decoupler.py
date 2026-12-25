"""Four-layer 3D pose decoupler separating wrist rotation from TCP translation.

Layers (applied sequentially in camera frame, meters):
  1. Anatomical Wrist Pivot: compensates 3D palm-anchor lever arm back to wrist joint LM[0].
  2. Geometric Shape-Confidence Gate: holds last clean position when skeleton scale distorts
     or tracking/edge confidence drops (AnyTeleop-style geometric gate).
  3. 3D Rotation-Gated Position Lock: locks X, Y, Z during active wrist pitch/roll and absorbs
     residual 3D drift into pos_rot_offset (with intentional-reach breakout).
  4. 3D Spherical Deadband Leash: C0-continuous deadband sphere around the anchor point.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass
class PoseDecouplerResult:
    """Output of one 4-layer PoseDecoupler update step."""

    position_m: np.ndarray
    pos_untrusted: bool = False
    rot_lock_active: bool = False
    sphere_holding: bool = False
    shape_ratio: float | None = None
    omega_deg_s: float = 0.0
    hand_speed_m_s: float = 0.0
    p_pivot_m: np.ndarray | None = None
    p_trusted_m: np.ndarray | None = None
    p_corrected_m: np.ndarray | None = None
    pos_rot_offset_m: np.ndarray | None = None


def _wrap_delta_deg(cur_deg: float, prev_deg: float) -> float:
    """Shortest signed angular delta in degrees wrapped to [-180, 180]."""
    diff = math.radians(cur_deg - prev_deg)
    return math.degrees(math.atan2(math.sin(diff), math.cos(diff)))


def _compute_palm_size(world_landmarks: np.ndarray | None) -> float | None:
    """Median rigid palm triangle edge length from LM[0], LM[5], LM[17] in meters."""
    if world_landmarks is None:
        return None
    w = np.asarray(world_landmarks, dtype=float)
    if w.shape != (21, 3) or not np.all(np.isfinite(w[[0, 5, 17]])):
        return None
    d1 = float(np.linalg.norm(w[5] - w[0]))
    d2 = float(np.linalg.norm(w[17] - w[0]))
    d3 = float(np.linalg.norm(w[5] - w[17]))
    med = float(np.median([d1, d2, d3]))
    return med if med > 1e-5 else None


class PoseDecoupler:
    """Four-layer 3D hand-position decoupler in camera coordinates (meters)."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = dict(config or {})
        self.enabled: bool = bool(cfg.get("enabled", True))
        # Layer 1 — Anatomical Wrist Pivot
        self.pivot_gain: float = float(cfg.get("pivot_gain", 1.0))
        self.pivot_max_offset_m: float = float(cfg.get("pivot_max_offset_m", 0.065))
        self.pivot_offset_ema_alpha: float = float(
            np.clip(cfg.get("pivot_offset_ema_alpha", 0.35), 0.05, 1.0)
        )
        self.anchor_wrist_weight: float = float(cfg.get("anchor_wrist_weight", 0.55))
        self.anchor_mcp_weight: float = float(cfg.get("anchor_mcp_weight", 0.45))

        # Layer 2 — Geometric Shape-Confidence Gate
        self.shape_gate_enabled: bool = bool(cfg.get("shape_gate_enabled", True))
        self.shape_ratio_min: float = float(cfg.get("shape_ratio_min", 0.70))
        self.shape_ratio_max: float = float(cfg.get("shape_ratio_max", 1.35))

        # Layer 3 — 3D Rotation-Gated Position Lock
        self.rot_lock_enabled: bool = bool(cfg.get("rot_lock_enabled", True))
        self.rot_lock_enter_deg_s: float = float(cfg.get("rot_lock_enter_deg_s", 32.0))
        self.rot_lock_max_hand_speed_m_s: float = float(cfg.get("rot_lock_max_hand_speed_m_s", 0.045))
        self.rot_lock_exit_deg_s: float = float(cfg.get("rot_lock_exit_deg_s", 12.0))
        self.rot_lock_settle_s: float = float(cfg.get("rot_lock_settle_s", 0.08))
        self.rot_lock_breakout_m: float = float(cfg.get("rot_lock_breakout_m", 0.020))
        self.rot_lock_breakout_decay_alpha: float = float(
            np.clip(cfg.get("rot_lock_breakout_decay_alpha", 0.12), 0.02, 0.5)
        )

        # Layer 4 — 3D Spherical Deadband Leash
        self.sphere_deadband_m: float = max(0.0, float(cfg.get("sphere_deadband_m", 0.010)))

        # Runtime state
        self._offset_ema: np.ndarray | None = None
        self._ref_palm_size: float | None = None
        self._p_trusted: np.ndarray | None = None

        self._prev_pitch_deg: float | None = None
        self._prev_roll_deg: float | None = None
        self._prev_t: float | None = None
        self._prev_p_trusted_for_speed: np.ndarray | None = None
        self._hand_speed_ema_m_s: float | None = None
        self._rot_lock_active: bool = False
        self._p_hold: np.ndarray | None = None
        self._p_raw_at_lock: np.ndarray | None = None
        self._rot_settle_since: float | None = None
        self._pos_rot_offset: np.ndarray = np.zeros(3, dtype=float)
        self._offset_before_lock: np.ndarray = np.zeros(3, dtype=float)
        self._breakout_target_offset: np.ndarray | None = None
        self._p_corrected_prev: np.ndarray | None = None

        self._p_leash: np.ndarray | None = None

    def reset_home(self, world_landmarks: np.ndarray | None = None) -> None:
        """Reset all decoupler offsets/states on Home ('h') or hand re-acquisition."""
        self._offset_ema = None
        self._ref_palm_size = _compute_palm_size(world_landmarks)
        self._p_trusted = None

        self._prev_pitch_deg = None
        self._prev_roll_deg = None
        self._prev_t = None
        self._prev_p_trusted_for_speed = None
        self._hand_speed_ema_m_s = None
        self._rot_lock_active = False
        self._p_hold = None
        self._p_raw_at_lock = None
        self._rot_settle_since = None
        self._pos_rot_offset = np.zeros(3, dtype=float)
        self._offset_before_lock = np.zeros(3, dtype=float)
        self._breakout_target_offset = None
        self._p_corrected_prev = None

        self._p_leash = None

    def update(
        self,
        p_palm_cam: np.ndarray,
        world_landmarks: np.ndarray | None,
        pitch_deg: float | None,
        roll_deg: float | None,
        timestamp: float,
        mp_ok: bool = True,
        orientation_edge_clipped: bool = False,
    ) -> PoseDecouplerResult:
        """Run all 4 layers sequentially and return the decoupled 3D camera-frame position."""
        p_in = np.asarray(p_palm_cam, dtype=float).reshape(3)
        if not self.enabled:
            return PoseDecouplerResult(position_m=p_in.copy())

        # --- Layer 2 pre-check (shape ratio & trust) so distorted frames don't poison Layer 1 EMA ---
        cur_palm_size = _compute_palm_size(world_landmarks)
        if (self._ref_palm_size is None and cur_palm_size is not None
                and mp_ok and not orientation_edge_clipped):
            self._ref_palm_size = cur_palm_size

        shape_ratio: float | None = None
        shape_bad = False
        if cur_palm_size is not None and self._ref_palm_size is not None and self._ref_palm_size > 1e-5:
            shape_ratio = float(cur_palm_size / self._ref_palm_size)
            if self.shape_gate_enabled:
                shape_bad = bool(
                    shape_ratio < self.shape_ratio_min or shape_ratio > self.shape_ratio_max
                )
        pos_untrusted = bool(shape_bad or (not mp_ok) or orientation_edge_clipped)

        # --- Layer 1: Anatomical Wrist Pivot (khử cánh tay đòn 3D về tâm xoay LM[0]) ---
        offset_3d: np.ndarray | None = None
        if not pos_untrusted and world_landmarks is not None:
            w = np.asarray(world_landmarks, dtype=float)
            if w.shape == (21, 3) and np.all(np.isfinite(w[[0, 5, 9, 13, 17]])):
                w_palm = (
                    self.anchor_wrist_weight * w[0]
                    + self.anchor_mcp_weight * np.mean(w[[5, 9, 13, 17]], axis=0)
                )
                raw_off = w[0] - w_palm
                off_norm = float(np.linalg.norm(raw_off))
                if self.pivot_max_offset_m > 0.0 and off_norm > self.pivot_max_offset_m:
                    raw_off = raw_off * (self.pivot_max_offset_m / off_norm)
                if self._offset_ema is None:
                    self._offset_ema = raw_off.copy()
                else:
                    a = self.pivot_offset_ema_alpha
                    self._offset_ema = a * raw_off + (1.0 - a) * self._offset_ema
                offset_3d = self._offset_ema
        elif self._offset_ema is not None:
            offset_3d = self._offset_ema

        if offset_3d is not None:
            p_pivot = p_in + self.pivot_gain * offset_3d
        else:
            p_pivot = p_in.copy()

        # --- Layer 2: Geometric Shape-Confidence Gate ---
        if pos_untrusted and self._p_trusted is not None:
            p_trusted = self._p_trusted.copy()
        else:
            self._p_trusted = p_pivot.copy()
            p_trusted = self._p_trusted.copy()

        # --- Layer 3: 3D Rotation-Gated Position Lock ---
        omega_deg_s = 0.0
        hand_speed_m_s = float(self._hand_speed_ema_m_s) if self._hand_speed_ema_m_s is not None else 0.0
        if not pos_untrusted:
            if self._prev_t is not None:
                dt = float(np.clip(float(timestamp) - self._prev_t, 0.01, 0.25))
                dp = (
                    _wrap_delta_deg(float(pitch_deg), self._prev_pitch_deg)
                    if (pitch_deg is not None and self._prev_pitch_deg is not None
                        and math.isfinite(pitch_deg))
                    else 0.0
                )
                dr = (
                    _wrap_delta_deg(float(roll_deg), self._prev_roll_deg)
                    if (roll_deg is not None and self._prev_roll_deg is not None
                        and math.isfinite(roll_deg))
                    else 0.0
                )
                omega_deg_s = math.hypot(dp / dt, dr / dt)
                if self._prev_p_trusted_for_speed is not None:
                    inst_speed = float(np.linalg.norm(p_trusted - self._prev_p_trusted_for_speed) / dt)
                    if self._hand_speed_ema_m_s is None:
                        self._hand_speed_ema_m_s = inst_speed
                    else:
                        self._hand_speed_ema_m_s = 0.4 * inst_speed + 0.6 * self._hand_speed_ema_m_s
                    hand_speed_m_s = float(self._hand_speed_ema_m_s)
            if pitch_deg is not None and math.isfinite(pitch_deg):
                self._prev_pitch_deg = float(pitch_deg)
            if roll_deg is not None and math.isfinite(roll_deg):
                self._prev_roll_deg = float(roll_deg)
            self._prev_p_trusted_for_speed = p_trusted.copy()
            self._prev_t = float(timestamp)

        if self.rot_lock_enabled:
            if not self._rot_lock_active:
                if (not pos_untrusted
                        and omega_deg_s > self.rot_lock_enter_deg_s
                        and hand_speed_m_s < self.rot_lock_max_hand_speed_m_s):
                    self._rot_lock_active = True
                    self._offset_before_lock = self._pos_rot_offset.copy()
                    self._breakout_target_offset = None
                    self._p_hold = (
                        self._p_corrected_prev.copy()
                        if self._p_corrected_prev is not None
                        else (p_trusted - self._pos_rot_offset)
                    )
                    self._p_raw_at_lock = p_trusted.copy()
                    self._rot_settle_since = None
                    self._pos_rot_offset = p_trusted - self._p_hold
                    p_corrected = self._p_hold.copy()
                else:
                    # Sau breakout, trượt mượt pos_rot_offset về mốc trước khi khóa mà không giật bước.
                    if self._breakout_target_offset is not None:
                        diff_off = self._breakout_target_offset - self._pos_rot_offset
                        if float(np.linalg.norm(diff_off)) < 1e-4:
                            self._pos_rot_offset = self._breakout_target_offset.copy()
                            self._breakout_target_offset = None
                        else:
                            self._pos_rot_offset = (
                                self._pos_rot_offset + self.rot_lock_breakout_decay_alpha * diff_off
                            )
                    p_corrected = p_trusted - self._pos_rot_offset
            else:
                if self._p_hold is None:
                    self._p_hold = p_trusted - self._pos_rot_offset
                if self._p_raw_at_lock is None:
                    self._p_raw_at_lock = p_trusted.copy()

                # Điều kiện thoát khẩn cấp (breakout) khi người dùng cố tình đưa cả cánh tay đi xa > 4.5 cm.
                raw_travel = float(np.linalg.norm(p_trusted - self._p_raw_at_lock))
                if not pos_untrusted and raw_travel > self.rot_lock_breakout_m:
                    self._rot_lock_active = False
                    self._rot_settle_since = None
                    # Bắt đầu từ đúng offset hiện tại (0 mm jump) rồi trượt mượt dần về _offset_before_lock.
                    self._pos_rot_offset = p_trusted - self._p_hold
                    self._breakout_target_offset = self._offset_before_lock.copy()
                    p_corrected = p_trusted - self._pos_rot_offset
                else:
                    self._pos_rot_offset = p_trusted - self._p_hold
                    p_corrected = self._p_hold.copy()
                    if not pos_untrusted and omega_deg_s < self.rot_lock_exit_deg_s:
                        if self._rot_settle_since is None:
                            self._rot_settle_since = float(timestamp)
                        elif float(timestamp) - self._rot_settle_since >= self.rot_lock_settle_s:
                            self._rot_lock_active = False
                            self._rot_settle_since = None
                            p_corrected = p_trusted - self._pos_rot_offset
                    elif not pos_untrusted:
                        self._rot_settle_since = None
        else:
            self._rot_lock_active = False
            p_corrected = p_trusted.copy()

        self._p_corrected_prev = p_corrected.copy()

        # --- Layer 4: 3D Spherical Deadband Leash (liên tục C0, không nhảy bước) ---
        if self._p_leash is None:
            self._p_leash = p_corrected.copy()
            sphere_holding = True
            p_out = self._p_leash.copy()
        else:
            vec = p_corrected - self._p_leash
            dist = float(np.linalg.norm(vec))
            if dist <= self.sphere_deadband_m or dist < 1e-12:
                sphere_holding = True
                p_out = self._p_leash.copy()
            else:
                sphere_holding = False
                self._p_leash = p_corrected - self.sphere_deadband_m * (vec / dist)
                p_out = self._p_leash.copy()

        return PoseDecouplerResult(
            position_m=p_out,
            pos_untrusted=pos_untrusted,
            rot_lock_active=bool(self._rot_lock_active),
            sphere_holding=sphere_holding,
            shape_ratio=shape_ratio,
            omega_deg_s=omega_deg_s,
            hand_speed_m_s=hand_speed_m_s,
            p_pivot_m=p_pivot.copy(),
            p_trusted_m=p_trusted.copy(),
            p_corrected_m=p_corrected.copy(),
            pos_rot_offset_m=self._pos_rot_offset.copy(),
        )
