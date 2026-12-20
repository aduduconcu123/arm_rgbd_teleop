"""MuJoCo B601-RS command sink with bounded Cartesian IK."""

from __future__ import annotations

from pathlib import Path
import importlib
import threading
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .teleop_mapper import RobotCommandSink, RobotTarget


DEFAULT_MODEL = (Path.home() / "ReBot_Arm_DigitalTwin_RS/rebotarm_ros2_RS/src/"
                 "rebotarm_mujoco_rs/models/rs_grasp_scene.xml")


class MujocoB601Sink(RobotCommandSink):
    """Solve a small DLS IK step and advance the simulated arm per command."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL, headless: bool = False,
                 max_dq_rad: float = 0.60, position_only: bool = False,
                 wrist_bind_joints: tuple[int, ...] = (4, 5),
                 initial_qpos: list[float] | tuple[float, ...] | None = None):
        self._headless = bool(headless)
        self.position_only = bool(position_only)
        self.wrist_bind_joints = tuple(int(i) for i in wrist_bind_joints if 0 <= int(i) < 6)
        self._last_wall = time.perf_counter()
        self.model = mujoco.MjModel.from_xml_path(str(Path(model_path).expanduser()))
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)
        self._gravity_scratch = mujoco.MjData(self.model)
        self._gravity_lock = threading.Lock()
        self.arm_joint_ids = [i for i in range(self.model.njnt)
                              if (self.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE and
                                  self.model.jnt_qposadr[i] < 6)][:6]
        if len(self.arm_joint_ids) != 6:
            raise ValueError("Expected six arm hinge joints in the B601 model")
        self.arm_joint_names = [self.model.joint(i).name for i in self.arm_joint_ids]
        self.arm_qpos = np.array([self.model.jnt_qposadr[i] for i in self.arm_joint_ids])
        self.arm_dof = np.array([self.model.jnt_dofadr[i] for i in self.arm_joint_ids])
        self.arm_actuator_ids = [i for i in range(self.model.nu)
                                 if self.model.actuator_trnid[i, 0] in self.arm_joint_ids]
        self.arm_actuator_map = [
            (a, self.arm_joint_ids.index(int(self.model.actuator_trnid[a, 0])), self._is_position_actuator(a))
            for a in self.arm_actuator_ids]
        self.gripper_joint_ids = [i for i in range(self.model.njnt)
                                  if self.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_SLIDE
                                  and i not in self.arm_joint_ids]
        self.gripper_actuator_ids = [i for i in range(self.model.nu)
                                     if self.model.actuator_trnid[i, 0] in self.gripper_joint_ids]
        self.gripper_actuator_map = [
            (a, int(self.model.actuator_trnid[a, 0]), self._is_position_actuator(a))
            for a in self.gripper_actuator_ids]
        self.gripper_actuator_names = [self.model.actuator(i).name for i in self.gripper_actuator_ids]
        self.gripper_joint_names = [self.model.joint(i).name for i in self.gripper_joint_ids]
        sites = [(i, self.model.site(i).name) for i in range(self.model.nsite)]
        candidates = [(i, name) for i, name in sites if
                      ("tcp" in name.lower() or "ee" in name.lower()) and "target" not in name.lower()]
        if not candidates:
            raise ValueError("B601 model has no end-effector site")
        site = candidates[0][0]
        self.site_id = site
        self.end_effector_name = self.model.site(site).name
        self.max_dq_rad = float(max_dq_rad)
        if initial_qpos is not None:
            q_init = np.asarray(initial_qpos, dtype=float)
            if q_init.shape == (6,):
                self.data.qpos[self.arm_qpos] = q_init
        self.viewer = None
        if not headless:
            self.viewer = importlib.import_module("mujoco.viewer").launch_passive(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._pending_target: RobotTarget | None = None
        self._pending_home_reset = False
        self._pending_return_to_default_home = False
        self._pending_sync_qpos: np.ndarray | None = None
        self._pending_sync_gripper: float | None = None
        self._prev_sim_time = float(self.data.time)
        self._cached_tcp_pos = self.data.site_xpos[self.site_id].copy()
        self._cached_tcp_quat = Rotation.from_matrix(
            self.data.site_xmat[self.site_id].reshape(3, 3)).as_quat()
        self._last_sync = 0.0
        self._sim_thread: threading.Thread | None = None
        self.home_qpos = self.data.qpos[self.arm_qpos].copy()
        self._default_home_qpos = np.zeros(6, dtype=float)
        import yaml
        _cfg_p = Path(__file__).resolve().parents[3] / "config" / "hand_teleop.yaml"
        _raw = yaml.safe_load(_cfg_p.read_text()) if _cfg_p.exists() else {}
        self.ik_config = _raw.get("mujoco", _raw.get("ik", {}))
        self.last_arm_goal = self.home_qpos.copy()
        self._smoothed_goal = self.home_qpos.copy()
        self.last_gripper = "OPEN"
        self._telemetry_qpos = self.home_qpos.copy()
        self._telemetry_ctrl = np.zeros(self.model.nu, dtype=float)
        self._last_tcp_err_mm = 0.0
        self._last_singularity_damped = False
        self._last_sigma_min = 1.0
        self._last_ik_branch_rejected = False
        if not self._headless:
            self._sim_thread = threading.Thread(target=self._sim_loop, name="mujoco_sim", daemon=True)
            self._sim_thread.start()

    def _is_position_actuator(self, a: int) -> bool:
        """Recognize MuJoCo's affine position servo form."""
        return bool(self.model.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
                    and self.model.actuator_gainprm[a, 0] > 0.0
                    and self.model.actuator_biasprm[a, 1] < 0.0)

    def robot_home_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the actual simulated TCP pose for a new hand home."""
        if not self._headless:
            with self._state_lock:
                self._pending_home_reset = True
                return self._cached_tcp_pos.copy(), self._cached_tcp_quat.copy()
        mujoco.mj_forward(self.model, self.data)
        self.home_qpos = self.data.qpos[self.arm_qpos].copy()
        self._smoothed_goal = self.home_qpos.copy()
        return (self.data.site_xpos[self.site_id].copy(),
                Rotation.from_matrix(self.data.site_xmat[self.site_id].reshape(3, 3)).as_quat())

    def _ik_step(self, target: RobotTarget) -> np.ndarray:
        """Warm-start DLS at measured qpos and cap every joint change."""
        initial = self.data.qpos[self.arm_qpos].copy()
        q = initial.copy()
        config = getattr(self, "ik_config", {})
        lock_roll = bool(config.get("lock_wrist_roll", False))
        direct_pitch = bool(config.get("direct_wrist_pitch_joint", False))
        direct_roll = bool(config.get("direct_wrist_roll_joint", False)) and not lock_roll
        if direct_pitch or direct_roll or lock_roll:
            locked = tuple(int(i) for i in config.get("locked_joint_indices", [4])
                           if 0 <= int(i) < 6)
            max_step = min(self.max_dq_rad, float(config.get("max_joint_step", 0.18)))
            wrist_step = min(self.max_dq_rad, float(config.get("max_wrist_step", max_step)))
            pitch_step = min(max_step, float(config.get("max_pitch_step", 0.14)))
            lower = np.full(6, -np.inf)
            upper = np.full(6, np.inf)
            for index, joint in enumerate(self.arm_joint_ids):
                if self.model.jnt_limited[joint]:
                    lo, hi = self.model.jnt_range[joint]
                    margin = min(0.05, 0.25 * (hi - lo))
                    lower[index] = min(lo + margin, float(self.home_qpos[index]))
                    upper[index] = max(hi - margin, float(self.home_qpos[index]))
            cfg_limits = config.get("joint_limits_rad")
            if cfg_limits is not None:
                lim_arr = np.asarray(cfg_limits, dtype=float)
                if lim_arr.shape == (6, 2):
                    lower = np.maximum(lower, lim_arr[:, 0])
                    upper = np.minimum(upper, lim_arr[:, 1])
            q[list(locked)] = self.home_qpos[list(locked)]
            pitch = int(config.get("wrist_pitch_joint_index", 3))
            roll = int(config.get("wrist_roll_joint_index", 5))
            if (direct_pitch and not 3 <= pitch < 6) or ((direct_roll or lock_roll) and not 3 <= roll < 6):
                raise ValueError("Direct wrist indices must identify wrist joints")
            roll_locked_goal: float | None = None
            if lock_roll:
                roll_home_cfg = config.get("wrist_roll_home_rad", None)
                roll_home = (float(self.home_qpos[roll]) if roll_home_cfg is None
                             else float(np.clip(float(roll_home_cfg), lower[roll], upper[roll])))
                roll_locked_goal = float(np.clip(roll_home, initial[roll] - wrist_step, initial[roll] + wrist_step))
                q[roll] = roll_locked_goal
            elif direct_roll and roll not in locked:
                goal = np.clip(self.home_qpos[roll] + (target.wrist_roll_delta or 0.0),
                               lower[roll], upper[roll])
                q[roll] = np.clip(goal, initial[roll] - wrist_step, initial[roll] + wrist_step)
            active = np.array([i for i in range(3) if i not in locked], dtype=int)
            drive_pitch = direct_pitch and pitch not in locked
            compensation = np.zeros(3)
            compensate = drive_pitch and config.get("compensate_arm_pitch", True)
            if compensate:
                # xaxis is model.jnt_axis transformed into the common world frame.
                axes = self.data.xaxis[self.arm_joint_ids]
                compensation[1:] = -(axes[1:3] @ axes[pitch])
            self.scratch.qpos[:] = self.data.qpos

            def set_pitch_goal() -> bool:
                """Apply compensation and report whether pitch can follow the arm."""
                goal = (self.home_qpos[pitch] + (target.wrist_pitch_delta or 0.0)
                        + compensation @ (q[:3] - self.home_qpos[:3]))
                bounded = np.clip(goal, lower[pitch], upper[pitch])
                q[pitch] = np.clip(bounded, initial[pitch] - pitch_step, initial[pitch] + pitch_step)
                return (lower[pitch] < goal < upper[pitch]
                        and abs(goal - initial[pitch]) < pitch_step)

            max_iters = max(8, int(config.get("ik_max_iters", 16)))
            pos_tol_m = float(config.get("ik_pos_tol_m", 0.0015))
            damping_min = float(config.get("damping_min", 0.055))
            damping_max = float(config.get("damping_max", max(damping_min, float(config.get("damping", 0.07)) * 2.0)))
            sigma_thresh = float(config.get("singularity_sigma_threshold", 0.10))
            posture_w = float(config.get("posture_weight", 0.004))
            step_reg = float(config.get("step_continuity_weight", 0.008))
            q_pref = np.array([float(initial[0]), 0.85, 1.35], dtype=float)
            singularity_damped = False
            min_sigma_seen = 1.0

            # Hold current pose without posture-pull lift when already at target and wrist deltas are zero.
            self.scratch.qpos[self.arm_qpos] = initial
            self.scratch.qvel[:] = 0
            mujoco.mj_forward(self.model, self.scratch)
            init_pos_err = float(np.linalg.norm(target.position_m - self.scratch.site_xpos[self.site_id]))
            roll_at_goal = (roll_locked_goal is None or abs(roll_locked_goal - initial[roll]) < 1e-4)
            if (init_pos_err < pos_tol_m
                    and abs(target.wrist_pitch_delta or 0.0) < 1e-4
                    and abs(target.wrist_roll_delta or 0.0) < 1e-4
                    and roll_at_goal):
                with self._state_lock:
                    self._last_tcp_err_mm = init_pos_err * 1000.0
                    self._last_singularity_damped = False
                    self._last_sigma_min = 1.0
                    self._last_ik_branch_rejected = False
                return initial.copy()

            for _ in range(max_iters):
                q[list(locked)] = self.home_qpos[list(locked)]
                if roll_locked_goal is not None:
                    q[roll] = roll_locked_goal
                follows_arm = drive_pitch and set_pitch_goal()
                self.scratch.qpos[self.arm_qpos] = q
                self.scratch.qvel[:] = 0
                mujoco.mj_forward(self.model, self.scratch)
                pos_err = target.position_m - self.scratch.site_xpos[self.site_id]
                if np.linalg.norm(pos_err) < pos_tol_m:
                    break
                jacp = np.zeros((3, self.model.nv))
                jacr = np.zeros((3, self.model.nv))
                mujoco.mj_jacSite(self.model, self.scratch, jacp, jacr, self.site_id)
                if not len(active):
                    break
                jp = jacp[:, self.arm_dof[active]]
                if follows_arm:
                    # d(TCP)/dq includes the induced wrist pitch for each active joint.
                    jp += jacp[:, self.arm_dof[pitch], None] * compensation[active]
                svals = np.linalg.svd(jp, compute_uv=False)
                sigma_min = float(svals[-1]) if svals.size >= min(jp.shape) else 0.0
                min_sigma_seen = min(min_sigma_seen, sigma_min)
                if sigma_min < sigma_thresh:
                    ratio = sigma_min / max(sigma_thresh, 1e-6)
                    lam2 = damping_min ** 2 + (damping_max ** 2 - damping_min ** 2) * max(0.0, 1.0 - ratio * ratio)
                    singularity_damped = True
                else:
                    lam2 = damping_min ** 2
                posture = np.array([0.0, posture_w, posture_w], dtype=float)[active]
                eye_n = np.eye(len(active))
                a_dls = jp.T @ jp + lam2 * eye_n
                # Project elbow-up posture into the damped nullspace N = lam^2 * (J^T J + lam^2 I)^-1:
                # full authority near singularities (sigma -> 0), negligible TCP pull (<1 mm) when well-conditioned.
                posture_null = lam2 * np.linalg.solve(a_dls, posture * (q_pref[active] - q[active]))
                a = a_dls + step_reg * eye_n
                b = jp.T @ pos_err + posture_null + step_reg * (initial[active] - q[active])
                dq = np.linalg.solve(a, b)
                candidate = np.clip(q[active] + dq, initial[active] - max_step,
                                    initial[active] + max_step)
                candidate = np.clip(candidate, lower[active], upper[active])
                if compensate:
                    # Slow the entire arm step if its induced pitch exceeds J4's budget.
                    offset = candidate - initial[active]
                    induced = abs(compensation[active] @ offset)
                    if induced > pitch_step:
                        candidate = initial[active] + offset * (pitch_step / induced)
                q[active] = candidate
            if drive_pitch:
                set_pitch_goal()
            q[list(locked)] = self.home_qpos[list(locked)]
            if roll_locked_goal is not None:
                q[roll] = roll_locked_goal
            branch_limit = float(config.get("max_branch_jump_rad", 0.45))
            branch_rejected = bool(np.max(np.abs(q[:3] - initial[:3])) > branch_limit)
            if branch_rejected:
                q[:3] = initial[:3]
                if drive_pitch:
                    set_pitch_goal()
            self.scratch.qpos[self.arm_qpos] = q
            self.scratch.qvel[:] = 0
            mujoco.mj_forward(self.model, self.scratch)
            final_err_mm = float(np.linalg.norm(target.position_m - self.scratch.site_xpos[self.site_id]) * 1000.0)
            with self._state_lock:
                self._last_tcp_err_mm = final_err_mm
                self._last_singularity_damped = singularity_damped
                self._last_sigma_min = min_sigma_seen
                self._last_ik_branch_rejected = branch_rejected
            return q
        desired_r = Rotation.from_quat(target.quaternion_xyzw)
        for _ in range(8):
            self.scratch.qpos[:] = self.data.qpos
            self.scratch.qpos[self.arm_qpos] = q
            self.scratch.qvel[:] = 0
            mujoco.mj_forward(self.model, self.scratch)
            position = self.scratch.site_xpos[self.site_id]
            current_r = Rotation.from_matrix(self.scratch.site_xmat[self.site_id].reshape(3, 3))
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.scratch, jacp, jacr, self.site_id)
            if self.position_only:
                pos_err = target.position_m - position
                if np.linalg.norm(pos_err) < 0.002:
                    break
                jp = jacp[:, self.arm_dof]
                w = np.ones(6, dtype=float)
                k_null = np.array([0.0, 0.04, 0.04, 0.08, 0.08, 0.08], dtype=float)
                for idx in self.wrist_bind_joints:
                    w[idx] = 0.08
                    k_null[idx] = 0.45
                q_lim_push = np.zeros(6, dtype=float)
                for i, joint in enumerate(self.arm_joint_ids):
                    if self.model.jnt_limited[joint]:
                        lo, hi = self.model.jnt_range[joint]
                        span = hi - lo
                        if span > 1e-6:
                            margin = 0.12 * span
                            if q[i] < lo + margin:
                                q_lim_push[i] = 0.35 * ((lo + margin) - q[i]) / margin
                            elif q[i] > hi - margin:
                                q_lim_push[i] = -0.35 * (q[i] - (hi - margin)) / margin
                damping = 0.04
                w_jpt = w[:, None] * jp.T
                j_pinv = w_jpt @ np.linalg.solve(jp @ w_jpt + damping**2 * np.eye(3), np.eye(3))
                null_proj = np.eye(6) - j_pinv @ jp
                dq = j_pinv @ pos_err + null_proj @ (k_null * (self.home_qpos - q) + q_lim_push)
            else:
                position_error = target.position_m - position
                rot_error = (desired_r * current_r.inv()).as_rotvec()
                max_rot_error = float(config.get("max_rot_error_rad", 0.35))
                rot_norm = float(np.linalg.norm(rot_error))
                if rot_norm > max_rot_error > 0.0:
                    rot_error *= max_rot_error / rot_norm
                ori_weight = float(config.get("ori_weight", 0.6))
                error = np.r_[position_error, rot_error * ori_weight]
                if np.linalg.norm(position_error) < 0.002 and np.linalg.norm(rot_error) < 0.02:
                    break
                jac = np.vstack((jacp[:, self.arm_dof], jacr[:, self.arm_dof] * ori_weight))
                damping = float(config.get("damping", 0.07))
                posture = np.asarray(config.get("posture_weights", [0.01] * 6), dtype=float)
                if posture.shape != (6,):
                    posture = np.full(6, 0.01, dtype=float)
                limit_push = np.zeros(6, dtype=float)
                for index, joint in enumerate(self.arm_joint_ids):
                    if self.model.jnt_limited[joint]:
                        lo, hi = self.model.jnt_range[joint]
                        margin = 0.12 * (hi - lo)
                        if margin > 1e-6:
                            if q[index] < lo + margin:
                                limit_push[index] = 0.05 * (lo + margin - q[index]) / margin
                            elif q[index] > hi - margin:
                                limit_push[index] = -0.05 * (q[index] - hi + margin) / margin
                a = jac.T @ jac + damping**2 * np.eye(6) + np.diag(posture)
                b = jac.T @ error + posture * (self.home_qpos - q) + limit_push
                dq = np.linalg.solve(a, b)
            dq = np.clip(dq, -self.max_dq_rad, self.max_dq_rad)
            q += dq
            for index, joint in enumerate(self.arm_joint_ids):
                if self.model.jnt_limited[joint]:
                    q[index] = np.clip(q[index], *self.model.jnt_range[joint])
        out_q = np.clip(q, initial - self.max_dq_rad, initial + self.max_dq_rad)
        self.scratch.qpos[self.arm_qpos] = out_q
        self.scratch.qvel[:] = 0
        mujoco.mj_forward(self.model, self.scratch)
        final_err_mm = float(np.linalg.norm(target.position_m - self.scratch.site_xpos[self.site_id]) * 1000.0)
        with self._state_lock:
            self._last_tcp_err_mm = final_err_mm
            self._last_singularity_damped = False
            self._last_sigma_min = 1.0
            self._last_ik_branch_rejected = False
        return out_q

    def _step_sim(self, goal: np.ndarray, gripper: str | float) -> None:
        """Advance a held goal while compensating motor torque for gravity."""
        ik_cfg = getattr(self, "ik_config", {})
        locked = ik_cfg.get("locked_joint_indices", ())
        alpha_cfg = ik_cfg.get("goal_smooth_alpha", (0.55, 0.55, 0.55, 0.45, 0.45, 0.45))
        if isinstance(alpha_cfg, (int, float, np.floating)):
            a = float(alpha_cfg)
            goal_alpha = np.array([a, a, a, a, a, a], dtype=float)
        else:
            arr = np.asarray(alpha_cfg, dtype=float)
            goal_alpha = (arr if arr.shape == (6,)
                          else np.array([0.55, 0.55, 0.55, 0.45, 0.45, 0.45], dtype=float))
        goal_alpha = np.clip(goal_alpha, 0.01, 1.0)
        self._smoothed_goal = self._smoothed_goal + goal_alpha * (goal - self._smoothed_goal)
        kp_cfg = np.asarray(ik_cfg.get("joint_kp", (200.0, 220.0, 200.0, 75.0, 90.0, 38.0)), dtype=float)
        if kp_cfg.shape != (6,):
            kp_cfg = np.array([200.0, 220.0, 200.0, 75.0, 90.0, 38.0], dtype=float)
        kd_cfg = np.asarray(ik_cfg.get("joint_kd", (14.0, 16.0, 14.0, 5.2, 6.5, 2.8)), dtype=float)
        if kd_cfg.shape != (6,):
            kd_cfg = np.array([14.0, 16.0, 14.0, 5.2, 6.5, 2.8], dtype=float)
        now = time.perf_counter()
        dt = now - self._last_wall
        self._last_wall = now
        n_steps = 10 if self._headless else int(np.clip(round(dt / self.model.opt.timestep), 10, 16))
        grip_cmd = (float(np.clip(gripper, 0.0, 1.0))
                    if isinstance(gripper, (int, float, np.floating))
                    else (0.0 if gripper == "OPEN" else 1.0))
        for _ in range(n_steps):
            for actuator, goal_idx, is_pos in self.arm_actuator_map:
                joint = self.model.actuator_trnid[actuator, 0]
                qadr = self.model.jnt_qposadr[joint]
                dadr = self.model.jnt_dofadr[joint]
                # This model uses torque motors, so hold a locked joint with a home-angle PD target.
                joint_goal = (self.home_qpos[goal_idx] if goal_idx in locked
                              else self._smoothed_goal[goal_idx])
                kp, kd = float(kp_cfg[goal_idx]), float(kd_cfg[goal_idx])
                ctrl = (float(joint_goal) if is_pos else
                        float(kp * (joint_goal - self.data.qpos[qadr]) - kd * self.data.qvel[dadr]
                              + self.data.qfrc_bias[dadr]))
                if self.model.actuator_ctrllimited[actuator]:
                    ctrl = float(np.clip(ctrl, *self.model.actuator_ctrlrange[actuator]))
                self.data.ctrl[actuator] = ctrl
            for actuator, joint, is_pos in self.gripper_actuator_map:
                qadr, dadr = self.model.jnt_qposadr[joint], self.model.jnt_dofadr[joint]
                low, high = (self.model.jnt_range[joint] if self.model.jnt_limited[joint]
                             else (0.0, 0.04))
                open_ctrl, close_ctrl = high, low
                desired = open_ctrl + grip_cmd * (close_ctrl - open_ctrl)
                ctrl = (float(desired) if is_pos else
                        float(2500.0 * (desired - self.data.qpos[qadr]) - 60.0 * self.data.qvel[dadr]
                              + self.data.qfrc_bias[dadr]))
                if self.model.actuator_ctrllimited[actuator]:
                    ctrl = float(np.clip(ctrl, *self.model.actuator_ctrlrange[actuator]))
                self.data.ctrl[actuator] = ctrl
            mujoco.mj_step(self.model, self.data)
        with self._state_lock:
            self._telemetry_qpos = self.data.qpos[self.arm_qpos].copy()
            self._telemetry_ctrl = self.data.ctrl.copy()
            self._cached_tcp_pos = self.data.site_xpos[self.site_id].copy()
            self._cached_tcp_quat = Rotation.from_matrix(
                self.data.site_xmat[self.site_id].reshape(3, 3)).as_quat()
        if (not self._stop_event.is_set() and self.viewer is not None
                and self.viewer.is_running() and now - self._last_sync >= 0.05):
            self.viewer.sync()
            self._last_sync = now

    def telemetry_snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        """Return a thread-safe copy of arm joint positions and actuator controls."""
        with self._state_lock:
            return self._telemetry_qpos.copy(), self._telemetry_ctrl.copy()

    def ik_diagnostics(self) -> dict[str, float | bool]:
        """Return latest IK TCP error (mm) and singularity/branch flags."""
        with self._state_lock:
            return {
                "tcp_err_mm": float(self._last_tcp_err_mm),
                "singularity_damped": bool(self._last_singularity_damped),
                "sigma_min": float(self._last_sigma_min),
                "branch_rejected": bool(self._last_ik_branch_rejected),
            }

    def compute_gravity_torques(self, arm_qpos: np.ndarray) -> np.ndarray:
        """Compute generalized gravity torques g(q) [N*m] for J1..J6 at zero velocity."""
        q = np.asarray(arm_qpos, dtype=float).reshape(6)
        with self._gravity_lock:
            self._gravity_scratch.qpos[:] = 0.0
            self._gravity_scratch.qvel[:] = 0.0
            self._gravity_scratch.qacc[:] = 0.0
            self._gravity_scratch.qpos[self.arm_qpos] = q
            mujoco.mj_forward(self.model, self._gravity_scratch)
            return self._gravity_scratch.qfrc_bias[self.arm_dof].copy()

    def sync_joint_positions(
        self, arm_qpos: np.ndarray, gripper_close: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Thread-safely align MuJoCo arm joints to measured physical B601-RS joint angles."""
        q = np.asarray(arm_qpos, dtype=float).reshape(6).copy()
        for index, joint in enumerate(self.arm_joint_ids):
            if self.model.jnt_limited[joint]:
                q[index] = np.clip(q[index], *self.model.jnt_range[joint])
        with self._gravity_lock:
            self._gravity_scratch.qpos[:] = 0.0
            self._gravity_scratch.qvel[:] = 0.0
            self._gravity_scratch.qpos[self.arm_qpos] = q
            mujoco.mj_forward(self.model, self._gravity_scratch)
            tcp_pos = self._gravity_scratch.site_xpos[self.site_id].copy()
            tcp_quat = Rotation.from_matrix(
                self._gravity_scratch.site_xmat[self.site_id].reshape(3, 3)
            ).as_quat()
        if not self._headless:
            with self._state_lock:
                self._pending_target = None
                self._pending_home_reset = False
                self._pending_return_to_default_home = False
                self._pending_sync_qpos = q.copy()
                self._pending_sync_gripper = (
                    None if gripper_close is None else float(np.clip(gripper_close, 0.0, 1.0))
                )
                self._telemetry_qpos = q.copy()
                self._cached_tcp_pos = tcp_pos.copy()
                self._cached_tcp_quat = tcp_quat.copy()
            return tcp_pos, tcp_quat
        self.data.qpos[self.arm_qpos] = q
        self.data.qvel[self.arm_dof] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.home_qpos = q.copy()
        self.last_arm_goal = q.copy()
        self._smoothed_goal = q.copy()
        if gripper_close is not None:
            self.last_gripper = float(np.clip(gripper_close, 0.0, 1.0))
        with self._state_lock:
            self._telemetry_qpos = q.copy()
            self._cached_tcp_pos = tcp_pos.copy()
            self._cached_tcp_quat = tcp_quat.copy()
        return tcp_pos, tcp_quat

    def reset_to_home(self) -> None:
        """Smoothly return the simulated arm to its startup Home pose [0, 0, 0, 0, 0, 0]."""
        if not self._headless:
            with self._state_lock:
                self._pending_target = None
                self._pending_return_to_default_home = True
            return
        self.home_qpos = self._default_home_qpos.copy()
        self.last_arm_goal = self._default_home_qpos.copy()
        self.last_gripper = "OPEN"

    def _sim_loop(self) -> None:
        """Advance the viewer simulation independently of incoming commands."""
        while not self._stop_event.is_set() and (self.viewer is None or self.viewer.is_running()):
            with self._state_lock:
                target = self._pending_target
                self._pending_target = None
                reset_home = self._pending_home_reset
                self._pending_home_reset = False
                return_default = self._pending_return_to_default_home
                self._pending_return_to_default_home = False
                sync_q = self._pending_sync_qpos
                self._pending_sync_qpos = None
                sync_grip = self._pending_sync_gripper
                self._pending_sync_gripper = None
            # Detect if user clicked 'Reset' directly inside MuJoCo's viewer panel (data.time jumps back to 0).
            viewer_reset = float(self.data.time) < self._prev_sim_time
            if sync_q is not None:
                self.data.qpos[self.arm_qpos] = sync_q
                self.data.qvel[self.arm_dof] = 0.0
                mujoco.mj_forward(self.model, self.data)
                self.home_qpos = sync_q.copy()
                self.last_arm_goal = sync_q.copy()
                self._smoothed_goal = sync_q.copy()
                if sync_grip is not None:
                    self.last_gripper = sync_grip
            elif return_default or viewer_reset:
                self.home_qpos = self._default_home_qpos.copy()
                self.last_arm_goal = self._default_home_qpos.copy()
                if viewer_reset:
                    self._smoothed_goal = self._default_home_qpos.copy()
                self.last_gripper = "OPEN"
            elif reset_home:
                self.home_qpos = self.data.qpos[self.arm_qpos].copy()
                self._smoothed_goal = self.home_qpos.copy()
            if target is not None and not target.hand_lost:
                goal = self._ik_step(target)
                self.last_arm_goal = goal.copy()
                self.last_gripper = target.gripper
            self._step_sim(self.last_arm_goal, self.last_gripper)
            self._prev_sim_time = float(self.data.time)
            time.sleep(0.002)

    def send(self, target: RobotTarget) -> None:
        """Track a new IK target, or keep advancing the last safe goal."""
        if not self._headless:
            with self._state_lock:
                self._pending_target = target
            return
        if target.hand_lost:
            self._step_sim(self.last_arm_goal, self.last_gripper)
            return
        goal = self._ik_step(target)
        self.last_arm_goal = goal.copy()
        self.last_gripper = target.gripper
        self._step_sim(goal, target.gripper)

    def hold(self) -> None:
        """Keep the simulated arm alive while teleoperation is idle."""
        if not self._headless:
            return
        self._step_sim(self.last_arm_goal, self.last_gripper)

    def close(self) -> None:
        """Release the optional viewer."""
        self._stop_event.set()
        if self._sim_thread is not None:
            self._sim_thread.join(timeout=1.5)
            self._sim_thread = None
        viewer = self.viewer
        self.viewer = None
        if viewer is not None:
            try:
                if viewer.is_running():
                    viewer.close()
            except RuntimeError:
                pass
            time.sleep(0.05)
