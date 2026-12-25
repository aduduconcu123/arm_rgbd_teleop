"""MuJoCo B601-RS command sink with bounded Cartesian IK."""

from __future__ import annotations

from pathlib import Path
import importlib
import threading
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

try:
    import mink
except ImportError:  # pragma: no cover - optional QP IK dependency
    mink = None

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
        self._mink_cfg = None
        self._mink_collision_pairs: list[tuple[list[int], list[int]]] = []
        self._mink_collision_pair_labels: list[tuple[list[str], list[str]]] = []
        self._mink_collision_limit = None
        self._mink_fallback_warned = False
        self._mink_local_pitch_axis = np.array([0.0, 1.0, 0.0], dtype=float)
        self._init_mink()
        if not self._headless:
            self._sim_thread = threading.Thread(target=self._sim_loop, name="mujoco_sim", daemon=True)
            self._sim_thread.start()

    def _init_mink(self) -> None:
        """Initialize reusable Mink configuration and table/floor collision pairs once."""
        if mink is None:
            return
        self._mink_cfg = mink.Configuration(self.model)
        # Xác định trục pitch cục bộ của site TCP ứng với khớp J4 (wrist pitch) tại tư thế hiện tại.
        pitch_idx = int(self.ik_config.get("wrist_pitch_joint_index", 3))
        if 0 <= pitch_idx < len(self.arm_joint_ids):
            r_tcp = self.data.site_xmat[self.site_id].reshape(3, 3)
            ax_local = np.abs(r_tcp.T @ self.data.xaxis[self.arm_joint_ids[pitch_idx]])
            if float(np.linalg.norm(ax_local)) > 1e-6:
                self._mink_local_pitch_axis = ax_local / float(np.linalg.norm(ax_local))

        # Tự động rà geom cánh tay (link2..link6, elbow, wrist, gripper_palm — bỏ base/link1) và geom bàn/sàn.
        arm_keywords = ("link2", "link3", "link4", "link5", "link6", "elbow", "wrist", "gripper_palm")
        exclude_keywords = ("base_link", "link1")
        env_keywords = ("table", "floor", "ground", "desk")
        arm_geoms: list[int] = []
        arm_labels: list[str] = []
        env_geoms: list[int] = []
        env_labels: list[str] = []
        for gid in range(self.model.ngeom):
            if self.model.geom_contype[gid] == 0 and self.model.geom_conaffinity[gid] == 0:
                continue
            gname = self.model.geom(gid).name or ""
            bname = self.model.body(self.model.geom_bodyid[gid]).name or ""
            g_low, b_low = gname.lower(), bname.lower()
            combined = f"{b_low}:{g_low}"
            label = f"{bname}/{gname}" if gname else f"{bname}#g{gid}"
            if any(k in g_low or k in b_low for k in env_keywords):
                env_geoms.append(gid)
                env_labels.append(label)
                continue
            if any(ex == b_low or ex in g_low for ex in exclude_keywords):
                continue
            if any(k in combined for k in arm_keywords):
                arm_geoms.append(gid)
                arm_labels.append(label)

        self._mink_collision_pairs = []
        self._mink_collision_pair_labels = []
        self._mink_collision_limit = None
        if arm_geoms and env_geoms:
            self._mink_collision_pairs = [(arm_geoms, env_geoms)]
            self._mink_collision_pair_labels = [(arm_labels, env_labels)]
            min_dist = float(self.ik_config.get("mink_collision_min_dist_m", 0.02))
            det_dist = float(self.ik_config.get("mink_collision_detect_dist_m", max(0.08, min_dist + 0.06)))
            self._mink_collision_limit = mink.CollisionAvoidanceLimit(
                model=self.model,
                geom_pairs=self._mink_collision_pairs,
                minimum_distance_from_collisions=min_dist,
                collision_detection_distance=det_dist,
            )
        else:
            print("[Mink IK] Khong tim thay cap geom ban/san hop le -> bo qua CollisionAvoidanceLimit.")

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
        """Dispatch IK to Mink QP solver (default) with automatic safe fallback to DLS."""
        config = getattr(self, "ik_config", {})
        ik_solver = str(config.get("ik_solver", "mink")).strip().lower()
        if ik_solver == "mink" and mink is not None and self._mink_cfg is not None:
            try:
                q_mink = self._ik_step_mink(target)
                if np.all(np.isfinite(q_mink)):
                    return q_mink
                raise ValueError("Mink returned non-finite joint angles")
            except Exception as exc:
                if not self._mink_fallback_warned:
                    print(f"[Mink IK] Fallback sang DLS do loi QP: {exc}")
                    self._mink_fallback_warned = True
        return self._ik_step_dls(target)

    def _compute_arm_limits(self, config: dict) -> tuple[np.ndarray, np.ndarray]:
        """Compute safe joint lower/upper bounds from MuJoCo ranges and YAML joint_limits_rad."""
        lower = np.full(6, -np.inf)
        upper = np.full(6, np.inf)
        for index, joint in enumerate(self.arm_joint_ids):
            if self.model.jnt_limited[joint]:
                lo, hi = self.model.jnt_range[joint]
                margin = min(0.02, 0.25 * (hi - lo))
                lower[index] = min(lo + margin, float(self.home_qpos[index]))
                upper[index] = max(hi - margin, float(self.home_qpos[index]))
        cfg_limits = config.get("joint_limits_rad")
        if cfg_limits is not None:
            lim_arr = np.asarray(cfg_limits, dtype=float)
            if lim_arr.shape == (6, 2):
                lower = np.maximum(lower, lim_arr[:, 0])
                upper = np.minimum(upper, lim_arr[:, 1])
        return lower, upper

    def _ik_step_mink(self, target: RobotTarget) -> np.ndarray:
        """Solve bounded differential IK via Mink QP (daqp) with elbow-up posture & table avoidance."""
        config = getattr(self, "ik_config", {})
        initial = self.data.qpos[self.arm_qpos].copy()
        lower, upper = self._compute_arm_limits(config)

        lock_roll = bool(config.get("lock_wrist_roll", False))
        direct_pitch = bool(config.get("direct_wrist_pitch_joint", False))
        direct_roll = bool(config.get("direct_wrist_roll_joint", False)) and not lock_roll
        locked = tuple(int(i) for i in config.get("locked_joint_indices", [4]) if 0 <= int(i) < 6)
        pitch = int(config.get("wrist_pitch_joint_index", 3))
        roll = int(config.get("wrist_roll_joint_index", 5))

        max_step = min(self.max_dq_rad, float(config.get("max_joint_step", 0.18)))
        wrist_step = min(self.max_dq_rad, float(config.get("max_wrist_step", max_step)))
        pitch_step = min(max_step, float(config.get("max_pitch_step", 0.14)))
        pos_tol_m = float(config.get("ik_pos_tol_m", 0.0015))

        # Tính góc mục tiêu cho J6 (Roll) áp trực tiếp sau QP để không nhiễu TCP.
        if lock_roll:
            roll_home_cfg = config.get("wrist_roll_home_rad", None)
            roll_home = (float(self.home_qpos[roll]) if roll_home_cfg is None
                         else float(np.clip(float(roll_home_cfg), lower[roll], upper[roll])))
            roll_target = float(np.clip(roll_home, initial[roll] - wrist_step, initial[roll] + wrist_step))
        elif direct_roll and roll not in locked:
            goal_r = float(np.clip(self.home_qpos[roll] + (target.wrist_roll_delta or 0.0),
                                   lower[roll], upper[roll]))
            roll_target = float(np.clip(goal_r, initial[roll] - wrist_step, initial[roll] + wrist_step))
        else:
            roll_target = float(initial[roll])

        # Giữ nguyên tư thế nếu đang đứng tại đúng mục tiêu và delta cổ tay bằng 0 (tránh nhấc tay khi bấm 'h').
        self.scratch.qpos[:] = self.data.qpos
        self.scratch.qpos[self.arm_qpos] = initial
        self.scratch.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.scratch)
        init_pos_err = float(np.linalg.norm(target.position_m - self.scratch.site_xpos[self.site_id]))
        if (init_pos_err < pos_tol_m
                and abs(target.wrist_pitch_delta or 0.0) < 1e-4
                and abs(target.wrist_roll_delta or 0.0) < 1e-4
                and abs(roll_target - initial[roll]) < 1e-4):
            with self._state_lock:
                self._last_tcp_err_mm = init_pos_err * 1000.0
                self._last_singularity_damped = False
                self._last_sigma_min = 1.0
                self._last_ik_branch_rejected = False
            return initial.copy()

        # Cấu hình khóa/nới khớp J5 (Yaw) và khóa toàn bộ khớp ngoài cánh tay (gripper + vật thể freejoint).
        j5_slack_deg = max(0.0, float(config.get("mink_j5_slack_deg", 0.0)))
        j5_slack_rad = float(np.radians(j5_slack_deg))
        j5_hard_locked = (4 in locked and j5_slack_rad <= 1e-9)
        if not j5_hard_locked and j5_slack_rad > 1e-9:
            lower[4] = max(lower[4], float(self.home_qpos[4]) - j5_slack_rad)
            upper[4] = min(upper[4], float(self.home_qpos[4]) + j5_slack_rad)

        arm_dof_set = set(int(d) for d in self.arm_dof)
        frozen_dofs = [d for d in range(self.model.nv) if d not in arm_dof_set]
        for idx in locked:
            if idx == 4 and not j5_hard_locked:
                continue
            d = int(self.arm_dof[idx])
            if d not in frozen_dofs:
                frozen_dofs.append(d)
        if direct_roll or lock_roll:
            d_roll = int(self.arm_dof[roll])
            if d_roll not in frozen_dofs:
                frozen_dofs.append(d_roll)
        frozen_dofs.sort()

        # Warm-start từ qpos hiện tại; đưa tạm J6 về 0.0 rad trong QP để trục pitch cục bộ [0, 1, 0] của site TCP
        # luôn trùng khớp 100% với trục J4 dù home_qpos[5] đang ở góc bất kỳ (rồi gán lại roll_target sau QP).
        q_full = self.data.qpos.copy()
        q_arm = np.clip(initial.copy(), lower, upper)
        for idx in locked:
            if idx == 4 and not j5_hard_locked:
                continue
            q_arm[idx] = float(np.clip(self.home_qpos[idx], lower[idx], upper[idx]))
        qp_roll_zero = float(np.clip(0.0, lower[roll], upper[roll]))
        if direct_roll or lock_roll:
            q_arm[roll] = qp_roll_zero
        q_full[self.arm_qpos] = q_arm
        self._mink_cfg.update(q_full)

        mink_iters = max(1, int(config.get("mink_iters", 10)))
        dt = max(1e-3, float(config.get("mink_dt", 0.035)))
        damping = max(1e-6, float(config.get("mink_damping", 0.005)))
        solver_name = str(config.get("mink_solver", "daqp"))
        pos_cost = float(config.get("mink_pos_cost", 5.0))
        pitch_cost = float(config.get("mink_pitch_cost", 0.25))
        posture_cost = float(config.get("mink_posture_cost", 0.015))
        use_frame_pitch = bool(config.get("mink_use_frame_pitch", True)) and direct_pitch and (pitch not in locked)

        # Task 1: FrameTask bám TCP (vị trí + pitch bất đẳng hướng theo trục pitch cục bộ, tự do yaw/roll).
        if use_frame_pitch and pitch_cost > 0.0:
            ori_cost_vec = self._mink_local_pitch_axis * pitch_cost
        else:
            ori_cost_vec = np.zeros(3, dtype=float)
        frame_task = mink.FrameTask(
            frame_name=self.end_effector_name,
            frame_type="site",
            position_cost=pos_cost,
            orientation_cost=ori_cost_vec,
            gain=1.0,
            lm_damping=0.0,
        )

        # Task 2: PostureTask giữ dáng elbow-up đẹp cho J2/J3 và dẫn nhẹ J1/J4/J5.
        pref_j2_j3 = config.get("mink_posture_j2_j3_rad", [0.85, 1.25])
        pref_j2 = max(float(self.home_qpos[1]), float(pref_j2_j3[0]))
        pref_j3 = max(float(self.home_qpos[2]), float(pref_j2_j3[1]))
        posture_weights = np.zeros(self.model.nv, dtype=float)
        posture_weights[self.arm_dof[0]] = 0.005
        posture_weights[self.arm_dof[1]] = posture_cost
        posture_weights[self.arm_dof[2]] = posture_cost
        if use_frame_pitch:
            posture_weights[self.arm_dof[pitch]] = 0.01
        elif direct_pitch and pitch not in locked:
            posture_weights[self.arm_dof[pitch]] = float(config.get("mink_pitch_posture_cost", 0.35))
        if not j5_hard_locked and j5_slack_rad > 1e-9:
            posture_weights[self.arm_dof[4]] = float(config.get("mink_j5_posture_cost", 0.30))

        posture_q = q_full.copy()
        posture_q[self.arm_qpos[0]] = float(initial[0])
        posture_q[self.arm_qpos[1]] = float(np.clip(pref_j2, lower[1], upper[1]))
        posture_q[self.arm_qpos[2]] = float(np.clip(pref_j3, lower[2], upper[2]))
        if use_frame_pitch:
            posture_q[self.arm_qpos[pitch]] = 0.0
        elif direct_pitch and pitch not in locked:
            posture_q[self.arm_qpos[pitch]] = float(np.clip(
                self.home_qpos[pitch] + (target.wrist_pitch_delta or 0.0), lower[pitch], upper[pitch]
            ))
        posture_q[self.arm_qpos[4]] = float(np.clip(self.home_qpos[4], lower[4], upper[4]))
        posture_gain = float(config.get("mink_posture_gain", 0.15))
        posture_task = mink.PostureTask(model=self.model, cost=posture_weights, gain=posture_gain)
        posture_task.set_target(posture_q)

        # Limits: ConfigurationLimit (áp trực tiếp lower/upper có lề 0.02 rad + joint_limits_rad lên 6 khớp tay,
        # không làm rỗng dải khớp trượt gripper [0, 0.05] m) + VelocityLimit + CollisionAvoidanceLimit.
        cfg_limit = mink.ConfigurationLimit(model=self.model, gain=0.95, min_distance_from_limits=0.0)
        cfg_limit.lower[self.arm_qpos] = lower
        cfg_limit.upper[self.arm_qpos] = upper
        limits: list = [cfg_limit]
        mink_vel_floor = max(0.5, float(config.get("mink_vel_limit_rad_s", 2.5)))
        vel_map: dict[str, float] = {}
        for jid in range(self.model.njnt):
            jtype = int(self.model.jnt_type[jid])
            if jtype == mujoco.mjtJoint.mjJNT_FREE:
                continue
            jname = self.model.joint(jid).name
            if not jname:
                continue
            if jid in self.arm_joint_ids:
                arm_i = self.arm_joint_ids.index(jid)
                if arm_i == pitch:
                    # Giữ J4 êm hơn J1–J3 để cổ tay cụp/ngẩng mượt, không giật theo mink_vel_limit_rad_s.
                    vel_map[jname] = min(mink_vel_floor, max(2.0, pitch_step / dt))
                elif arm_i == roll and (direct_roll or lock_roll):
                    vel_map[jname] = 0.0
                elif arm_i in locked and not (arm_i == 4 and not j5_hard_locked):
                    vel_map[jname] = 0.0
                else:
                    vel_map[jname] = max(mink_vel_floor, max_step / dt)
            else:
                vel_map[jname] = 0.0
        if vel_map:
            limits.append(mink.VelocityLimit(model=self.model, velocities=vel_map))

        if bool(config.get("mink_collision_avoidance", True)) and self._mink_collision_limit is not None:
            min_dist = float(config.get("mink_collision_min_dist_m", 0.02))
            if abs(float(self._mink_collision_limit.minimum_distance_from_collisions) - min_dist) > 1e-6:
                det_dist = float(config.get("mink_collision_detect_dist_m", max(0.08, min_dist + 0.06)))
                self._mink_collision_limit = mink.CollisionAvoidanceLimit(
                    model=self.model,
                    geom_pairs=self._mink_collision_pairs,
                    minimum_distance_from_collisions=min_dist,
                    collision_detection_distance=det_dist,
                )
            limits.append(self._mink_collision_limit)

        constraints = [mink.DofFreezingTask(model=self.model, dof_indices=frozen_dofs)] if frozen_dofs else None
        tasks = [frame_task, posture_task]

        pitch_delta = float(target.wrist_pitch_delta or 0.0)
        q_ref_pitch = self.home_qpos.copy()
        q_ref_pitch[pitch] = float(np.clip(self.home_qpos[pitch] + pitch_delta, lower[pitch], upper[pitch]))
        if direct_roll or lock_roll:
            q_ref_pitch[roll] = qp_roll_zero
        q_step_lo = np.maximum(lower, initial - max_step)
        q_step_hi = np.minimum(upper, initial + max_step)
        q_step_lo[pitch] = max(lower[pitch], initial[pitch] - pitch_step)
        q_step_hi[pitch] = min(upper[pitch], initial[pitch] + pitch_step)

        for _ in range(mink_iters):
            # Tính hướng mục tiêu TCP trong mặt phẳng J1 hiện tại ứng với wrist_pitch_delta.
            cur_j1 = float(self._mink_cfg.q[self.arm_qpos[0]])
            self.scratch.qpos[:] = q_full
            self.scratch.qpos[self.arm_qpos] = q_ref_pitch
            self.scratch.qpos[self.arm_qpos[0]] = cur_j1
            self.scratch.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.scratch)
            r_des = self.scratch.site_xmat[self.site_id].reshape(3, 3)
            t_des = mink.SE3.from_rotation_and_translation(
                mink.SO3.from_matrix(r_des),
                np.asarray(target.position_m, dtype=float),
            )
            frame_task.set_target(t_des)

            vel = mink.solve_ik(
                self._mink_cfg,
                tasks,
                dt,
                solver=solver_name,
                damping=damping,
                safety_break=False,
                limits=limits,
                constraints=constraints,
            )
            self._mink_cfg.integrate_inplace(vel, dt)

            # Kẹp cứng sau mỗi bước theo joint_limits_rad và giới hạn bước max_joint_step / max_pitch_step.
            q_iter = self._mink_cfg.q[self.arm_qpos].copy()
            q_iter = np.clip(q_iter, q_step_lo, q_step_hi)
            for idx in locked:
                if idx == 4 and not j5_hard_locked:
                    continue
                q_iter[idx] = float(np.clip(self.home_qpos[idx], lower[idx], upper[idx]))
            if direct_roll or lock_roll:
                q_iter[roll] = qp_roll_zero
            q_next_full = q_full.copy()
            q_next_full[self.arm_qpos] = q_iter
            self._mink_cfg.update(q_next_full)

            cur_err = float(np.linalg.norm(target.position_m - self._mink_cfg.data.site_xpos[self.site_id]))
            if cur_err < min(pos_tol_m, 0.001):
                if not use_frame_pitch:
                    break
                r_cur = self._mink_cfg.data.site_xmat[self.site_id].reshape(3, 3)
                rot_vec = Rotation.from_matrix(r_cur.T @ r_des).as_rotvec()
                pitch_err_rad = abs(float(np.dot(rot_vec, self._mink_local_pitch_axis)))
                if pitch_err_rad < 0.015:
                    break

        q_out = self._mink_cfg.q[self.arm_qpos].copy()
        q_out = np.clip(q_out, q_step_lo, q_step_hi)
        for idx in locked:
            if idx == 4 and not j5_hard_locked:
                continue
            q_out[idx] = float(np.clip(self.home_qpos[idx], lower[idx], upper[idx]))
        q_out[roll] = roll_target

        branch_limit = float(config.get("max_branch_jump_rad", 0.45))
        branch_rejected = bool(np.max(np.abs(q_out[:3] - initial[:3])) > branch_limit)
        if branch_rejected:
            q_out[:3] = initial[:3]

        # Cập nhật đầy đủ telemetry chẩn đoán (TCP err, sigma_min, singularity_damped, branch_rejected).
        self.scratch.qpos[:] = self.data.qpos
        self.scratch.qpos[self.arm_qpos] = q_out
        self.scratch.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.scratch)
        final_err_mm = float(np.linalg.norm(target.position_m - self.scratch.site_xpos[self.site_id]) * 1000.0)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.scratch, jacp, jacr, self.site_id)
        jp = jacp[:, self.arm_dof[:3]]
        svals = np.linalg.svd(jp, compute_uv=False)
        sigma_min = float(svals[-1]) if svals.size >= min(jp.shape) else 0.0
        sigma_thresh = float(config.get("singularity_sigma_threshold", 0.10))
        with self._state_lock:
            self._last_tcp_err_mm = final_err_mm
            self._last_singularity_damped = bool(sigma_min < sigma_thresh)
            self._last_sigma_min = sigma_min
            self._last_ik_branch_rejected = branch_rejected
        return q_out

    def _ik_step_dls(self, target: RobotTarget) -> np.ndarray:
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
        locked = set(int(i) for i in ik_cfg.get("locked_joint_indices", ()))
        if (str(ik_cfg.get("ik_solver", "mink")).strip().lower() == "mink"
                and float(ik_cfg.get("mink_j5_slack_deg", 0.0)) > 1e-6):
            locked.discard(4)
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
                and self.viewer.is_running() and now - self._last_sync >= 0.02):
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
