# Copyright (c) 2024-2025 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

from __future__ import annotations

from typing import TYPE_CHECKING

from pxr import Usd, UsdPhysics

from isaaclab.sim.schemas import define_collision_properties, define_rigid_body_properties, modify_mass_properties
from isaaclab.sim.spawners.from_files.from_files import _spawn_from_usd_file
from isaaclab.sim.utils import bind_physics_material, clone

if TYPE_CHECKING:
    from . import from_files_cfg


@clone
def spawn_from_usd_apply_rigid(
    prim_path: str,
    cfg: from_files_cfg.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
) -> Usd.Prim:
    """Spawn an asset from a USD file and override the settings with the given config.
    In addition to that, it applies rigid and collision properties to the prim.

    NOTE: This file was inspired by the function spawn_from_usd in the IsaacLab repo:
    IsaacLab/source/extensions/isaaclab/omni/isaac/lab/sim/spawners/from_files/from_files.py.

    Args:
        prim_path: The prim path or pattern to spawn the asset at. If the prim path is a regex pattern,
            then the asset is spawned at all the matching prim paths.
        cfg: The configuration instance.
        translation: The translation to apply to the prim w.r.t. its parent prim. Defaults to None, in which
            case the translation specified in the USD file is used.
        orientation: The orientation in (w, x, y, z) to apply to the prim w.r.t. its parent prim. Defaults to None,
            in which case the orientation specified in the USD file is used.

    Returns:
        The prim of the spawned asset.

    Raises:
        FileNotFoundError: If the USD file does not exist at the given path.
    """
    prim = _spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    define_rigid_body_properties(prim_path, cfg.rigid_props)
    define_collision_properties(prim_path, cfg.collision_props)

    if cfg.mass_props is not None:
        modify_mass_properties(prim_path, cfg.mass_props)

    if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
        collision_api = UsdPhysics.MeshCollisionAPI(prim)
    else:
        collision_api = UsdPhysics.MeshCollisionAPI.Apply(prim)

    collision_api.GetApproximationAttr().Set("convexDecomposition")

    if cfg.physics_material is not None:
        if not cfg.physics_material_path.startswith("/"):
            material_path = f"{prim_path}/{cfg.physics_material_path}"
        else:
            material_path = cfg.physics_material_path
        # create material
        cfg.physics_material.func(material_path, cfg.physics_material)
        # apply material
        bind_physics_material(prim_path, material_path)

    return prim
