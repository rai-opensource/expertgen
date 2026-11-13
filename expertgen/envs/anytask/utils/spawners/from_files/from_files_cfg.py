# Copyright (c) 2024-2025 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from __future__ import annotations

from collections.abc import Callable

from isaaclab.sim.spawners import materials
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass

from . import from_files


@configclass
class UsdFileApplyRigidCfg(UsdFileCfg):
    """USD file to spawn asset from with rigid body properties applied."""

    func: Callable = from_files.spawn_from_usd_apply_rigid

    physics_material: materials.RigidBodyMaterialCfg = materials.RigidBodyMaterialCfg()
    physics_material_path: str = "material"
