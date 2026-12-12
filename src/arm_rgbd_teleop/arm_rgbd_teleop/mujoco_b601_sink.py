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
                 wrist_bind_joints: tuple[int, ...] = (4, 5)):
        self._headless = bool(headless)
        self.position_only = bool(position_only)
        self.wrist_bind_joints = tuple(int(i) for i in wrist_bind_joints if 0 <= int(i) < 6)
        self._last_wall = time.perf_counter()
        self.model = mujoco.MjModel.from_xml_path(str(Path(model_path).expanduser()))
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)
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
        self.viewer = None
        if not headless:
            self.viewer = importlib.import_module("mujoco.viewer").launch_passive(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._pending_target: RobotTarget | None = None
        self._pending_home_reset = False
        self._cached_tcp_pos = self.data.site_xpos[self.site_id].copy()
        self._cached_tcp_quat = Rotation.from_matrix(
            self.data.site_xmat[self.site_id].reshape(3, 3)).as_quat()
        self._last_sync = 0.0
        self._sim_thread: threading.Thread | None = None
        self.home_qpos = self.data.qpos[self.arm_qpos].copy()
        import yaml
        _cfg_p = Path(__file__).resolve().parents[3] / "config" / "hand_teleop.yaml"
        _raw = yaml.safe_load(_cfg_p.read_text()) if _cfg_p.exists() else {}
        self.ik_config = _raw.get("ik", {})
        self.last_arm_goal = self.home_qpos.copy()
        self.last_gripper = "OPEN"
        self._telemetry_qpos = self.home_qpos.copy()
        self._telemetry_ctrl = np.zeros(self.model.nu, dtype=float)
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
        return (self.data.site_xpos[self.site_id].copy(),
                Rotation.from_matrix(self.data.site_xmat[self.site_id].reshape(3, 3)).as_quat())

    def _ik_step(self, target: RobotTarget) -> np.ndarray:
        """Warm-start DLS at measured qpos and cap every joint change."""
        initial = self.data.qpos[self.arm_qpos].copy()
        q = initial.copy()
        config = getattr(self, "ik_config", {})
        direct_pitch = bool(config.get("direct_wrist_pitch_joint", False))
        direct_roll = bool(config.get("direct_wrist_roll_joint", False))
        if direct_pitch or direct_roll:
            locked = tuple(int(i) for i in config.get("locked_joint_indices", [4])
                           if 0 <= int(i) < 6)
            max_step = min(self.max_dq_rad, float(config.get("max_joint_step", 0.12)))
            lower = np.full(6, -np.inf)
            upper = np.full(6, np.inf)
            for index, joint in enumerate(self.arm_joint_ids):
                if self.model.jnt_limited[joint]:
                    lo, hi = self.model.jnt_range[joint]
                    margin = min(0.05, 0.25 * (hi - lo))
                    lower[index], upper[index] = lo + margin, hi - margin
            q[list(locked)] = self.home_qpos[list(locked)]
            for enabled, key, joint_key, default_index in (
                (direct_pitch, "wrist_pitch_delta", "wrist_pitch_joint_index", 3),
                (direct_roll, "wrist_roll_delta", "wrist_roll_joint_index", 5),
            ):
                if enabled:
                    index = int(config.get(joint_key, default_index))
                    if not 3 <= index < 6:
                        raise ValueError(f"{joint_key} must identify a wrist joint")
                    delta = getattr(target, key, None)
                    goal = np.clip(self.home_qpos[index] + (0.0 if delta is None else delta),
                                   lower[index], upper[index])
                    q[index] = np.clip(goal, initial[index] - max_step, initial[index] + max_step)
            q[list(locked)] = self.home_qpos[list(locked)]
            active = np.array([i for i in range(3) if i not in locked], dtype=int)
            for _ in range(8):
                self.scratch.qpos[:] = self.data.qpos
                self.scratch.qpos[self.arm_qpos] = q
                self.scratch.qvel[:] = 0
                mujoco.mj_forward(self.model, self.scratch)
                pos_err = target.position_m - self.scratch.site_xpos[self.site_id]
                if np.linalg.norm(pos_err) < 0.002:
                    break
                jacp = np.zeros((3, self.model.nv))
                jacr = np.zeros((3, self.model.nv))
                mujoco.mj_jacSite(self.model, self.scratch, jacp, jacr, self.site_id)
                if not len(active):
                    break
                jp = jacp[:, self.arm_dof[active]]
                posture = np.array([0.0, 0.01, 0.01])[active]
                damping = float(config.get("damping", 0.07))
                a = jp.T @ jp + damping**2 * np.eye(len(active)) + np.diag(posture)
                b = jp.T @ pos_err + posture * (self.home_qpos[active] - q[active])
                dq = np.linalg.solve(a, b)
                q[active] = np.clip(q[active] + dq, initial[active] - max_step,
                                    initial[active] + max_step)
                q[active] = np.clip(q[active], lower[active], upper[active])
            q[list(locked)] = self.home_qpos[list(locked)]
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
                error = np.r_[target.position_m - position,
                              (desired_r * current_r.inv()).as_rotvec() * 0.35]
                if np.linalg.norm(error[:3]) < 0.002 and np.linalg.norm(error[3:]) < 0.02:
                    break
                jac = np.vstack((jacp[:, self.arm_dof], jacr[:, self.arm_dof] * 0.35))
                damping = 0.03
                dq = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(6), error)
            dq = np.clip(dq, -self.max_dq_rad, self.max_dq_rad)
            q += dq
            for index, joint in enumerate(self.arm_joint_ids):
                if self.model.jnt_limited[joint]:
                    q[index] = np.clip(q[index], *self.model.jnt_range[joint])
        return np.clip(q, initial - self.max_dq_rad, initial + self.max_dq_rad)

    def _step_sim(self, goal: np.ndarray, gripper: str | float) -> None:
        """Advance a held goal while compensating motor torque for gravity."""
        locked = getattr(self, "ik_config", {}).get("locked_joint_indices", ())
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
                              else goal[goal_idx])
                ctrl = (float(joint_goal) if is_pos else
                        float(200.0 * (joint_goal - self.data.qpos[qadr])
                              - 16.0 * self.data.qvel[dadr] + self.data.qfrc_bias[dadr]))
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
                        float(180.0 * (desired - self.data.qpos[qadr])
                              - 8.0 * self.data.qvel[dadr] + self.data.qfrc_bias[dadr]))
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

    def _sim_loop(self) -> None:
        """Advance the viewer simulation independently of incoming commands."""
        while not self._stop_event.is_set() and (self.viewer is None or self.viewer.is_running()):
            with self._state_lock:
                target = self._pending_target
                self._pending_target = None
                reset_home = self._pending_home_reset
                self._pending_home_reset = False
            if reset_home:
                self.home_qpos = self.data.qpos[self.arm_qpos].copy()
            if target is not None and not target.hand_lost:
                goal = self._ik_step(target)
                self.last_arm_goal = goal.copy()
                self.last_gripper = target.gripper
            self._step_sim(self.last_arm_goal, self.last_gripper)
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
