import torch

from functools import partial
from inspect import getmembers, isfunction, signature

from isaacsim.core.utils.stage import get_current_stage
from isaaclab.envs import ManagerBasedRLEnv, VecEnvStepReturn
import isaaclab.utils.math as math_utils

from expertgen.envs.anytask.utils import env_apis
from expertgen.envs.anytask.utils.util import (
    canonicalize_object_bbox,
    compute_path_bbox,
    find_prims_by_name,
    get_corners_from_min_max,
)
from expertgen.envs.anytask.utils.obj_db import get_all_part_names

from .env_cfgs import FrankaGenMPEnvCfg


class FrankaGenMPEnv(ManagerBasedRLEnv):

    def __init__(self, cfg: FrankaGenMPEnvCfg, render_mode: str | None = None, **kwargs):
        self.all_object_internal_ids = list(cfg.episode_cfg["internal_ids"].values())
        self.all_object_internal_ids.sort()
        self.all_object_external_ids = list(cfg.episode_cfg["external_ids"].values())
        self.all_object_external_ids.sort()
        super().__init__(cfg, render_mode, **kwargs)

        # add some constant for VPLSaver to access
        # self.ee_record_link_idx = self.scene.articulations["robot"].find_bodies("endeffector_record")[0][0]
        # self.ee_link_idx = self.scene.articulations["robot"].find_bodies("endeffector")[0][0]
        self._init_grasp_states()
        self._init_poses()
        self._init_bboxes()
        self._parse_config()

    def _parse_config(self):
        action_space = self.single_action_space
        self.cfg.num_actions = action_space.shape[0]
        self._global_step = 0
        self._step_counter = 0

    def _init_poses(self):
        # initial object pose per reset
        self.init_obj_pose = {
            obj_internal_id: env_apis.get_object_by_internal_id(self, obj_internal_id).data.root_state_w[:, :7].clone()
            for obj_internal_id in self.all_object_internal_ids
        }
        self.safe_init_obj_pose = {
            obj_internal_id: self.init_obj_pose[obj_internal_id].clone()
            for obj_internal_id in self.all_object_internal_ids
        }

    def _init_bboxes(self):
        self.canonicalize_object_bbox_corners = {}
        self.canonicalize_object_bbox_corners_parts = {}
        self.init_rot_parts = {}
        self.init_pos_parts = {}
        self.init_pos_parts_local = {}
        stage = get_current_stage()
        for external_id in self.cfg.episode_cfg["internal_ids"]:  # internal_ids is ext -> int id mapping
            internal_id = self.cfg.episode_cfg["internal_ids"][external_id]
            prim_path = f"/World/envs/env_0/{internal_id}"
            bbox = compute_path_bbox(stage, prim_path)
            self.cfg.episode_cfg["objects"][int(external_id) - 1]["bbox"] = bbox
            obj = env_apis.get_object_by_internal_id(self, internal_id)
            canonicalize_object_bbox_corner = canonicalize_object_bbox(bbox, obj)  # 8 3
            self.canonicalize_object_bbox_corners[internal_id] = canonicalize_object_bbox_corner
            if internal_id in self.scene.articulations:
                self.canonicalize_object_bbox_corners_parts[internal_id] = {}
                self.init_rot_parts[internal_id] = {}
                self.init_pos_parts[internal_id] = {}
                self.init_pos_parts_local[internal_id] = {}
                metadata = self.cfg.episode_cfg["object_metadata"][internal_id]
                all_part_names = get_all_part_names(metadata)
                for part_name in all_part_names:
                    part_index = obj.find_bodies(part_name)[0][0]
                    part_prim_path = sorted(find_prims_by_name(stage, prim_name=part_name))[0]
                    bbox = compute_path_bbox(stage, part_prim_path)
                    translation = obj.data.body_pos_w[0, part_index]
                    rotation = math_utils.matrix_from_quat(obj.data.root_quat_w[0])  # use obj's rotation
                    part_rotation = math_utils.matrix_from_quat(
                        obj.data.body_quat_w[0, part_index]
                    )  # record part's rotation
                    corners = get_corners_from_min_max(bbox[0], bbox[1], device=translation.device)
                    canonicalize_object_bbox_corner = (corners - translation) @ (rotation.T)  # (8, 3)
                    self.canonicalize_object_bbox_corners_parts[internal_id][
                        part_index
                    ] = canonicalize_object_bbox_corner
                    self.init_rot_parts[internal_id][part_index] = part_rotation
                    self.init_pos_parts[internal_id][part_index] = translation
                    self.init_pos_parts_local[internal_id][part_index] = translation - obj.data.root_pos_w[0]

    def _safe_init_obj_pose(self, env_ids: torch.Tensor):
        # set the init obj pose to safe init pose for the env ids
        for k in self.init_obj_pose:
            self.init_obj_pose[k][env_ids] = self.safe_init_obj_pose[k][env_ids].clone()

    def _init_grasp_states(self):
        self.num_all_parts = len(self.cfg.episode_cfg["part_primpath_list"])
        # grasp states
        self.object_grasped = torch.zeros((self.num_envs, self.num_all_parts), device=self.device, dtype=torch.bool)
        self.success_grasped = torch.zeros((self.num_envs, self.num_all_parts), device=self.device, dtype=torch.bool)
        self.drop_grasped = torch.zeros((self.num_envs, self.num_all_parts), device=self.device, dtype=torch.bool)

    def _update_object_grasp(self):
        # (N, self.num_all_parts, 3) -> (after norm) (N, self.num_all_parts)
        l_contact_forces = self.scene.sensors["contact_sensor_left"].data.force_matrix_w.squeeze(1).norm(dim=-1)
        r_contact_forces = self.scene.sensors["contact_sensor_right"].data.force_matrix_w.squeeze(1).norm(dim=-1)
        # condition is that both grippers have contact force on that object
        # and the gripper is not actively opening/closing
        # shape (N, num_objects)
        self.object_grasped = (l_contact_forces >= self.cfg.grasp_force_thresh) & (
            r_contact_forces >= self.cfg.grasp_force_thresh
        )
        self.success_grasped = self.success_grasped | self.object_grasped
        self.drop_grasped = self.success_grasped & ~self.object_grasped
        self.success_grasped[self.drop_grasped] = False

    def _check_all_collision(self, env_ids: torch.Tensor, _in_reset: bool = True) -> torch.Tensor:
        no_collision = torch.ones(len(env_ids), dtype=torch.bool, device=self.device)
        for i in self.all_object_external_ids:
            proposed_position = env_apis.get_object_position(self, i, env_ids, _in_reset=_in_reset)
            no_collision_object = env_apis.check_no_collision(self, i, proposed_position, env_ids, _in_reset=_in_reset)
            no_collision &= no_collision_object
        return no_collision

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        out = super().step(action)
        self._update_object_grasp()
        return out

    def _reset_idx(self, env_ids):
        if not hasattr(self, "last_episode_success"):
            self.last_episode_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if hasattr(self, "command_manager"):
            term = self.command_manager.get_term("gen_success")
            current = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            if (self.episode_length_buf[env_ids] > 0).any():
                self._update_object_grasp()
                current = term.evaluate_success().bool()
            self.last_episode_success[env_ids] = (term.metrics["ever_success"].bool() | current)[env_ids]
        super()._reset_idx(env_ids)
        # update the init pose after reset
        for k in self.init_obj_pose.keys():
            self.init_obj_pose[k][env_ids] = env_apis.get_object_by_internal_id(self, k).data.root_state_w[env_ids, :7].clone()
        # print("Init Object Pose:", self.init_obj_pose)

    def get_success(self) -> torch.Tensor:
        return self.command_manager.get_term("gen_success").metrics["success"]

    def get_pointcloud_flat(self, render=False) -> torch.Tensor:
        """Render camera sensors and return point cloud observation."""
        if render:
            # render first before query the camera images
            self.sim.render()

        camera_names = [ n for n in self.scene.sensors.keys() if "camera" in n ]
        from expertgen.envs.anytask import mdp as gen_mdp
        pc = gen_mdp.pointcloud_flat(self, camera_names=camera_names)

        return pc
