# Copyright (c) 2025 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import random
from typing import Any

from pxr import Usd, UsdGeom

from expertgen.envs.anytask.utils.spawners.from_files.from_files_cfg import UsdFileApplyRigidCfg
from expertgen.envs.anytask.utils.constants import \
    FM_ASSETS_PATH, FRAME_MARKER_SMALL_CFG, \
    FRANKA_WITH_ROBOTIQ_GRIPPER_CFG, \
    FRANKA_WITH_ROBOTIQ_GRIPPER_SLOW_CFG, \
    FRANKA_WITH_ROBOTIQ_GRIPPER_STIFF_CFG

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.sensors.frame_transformer import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import CollisionPropertiesCfg, RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import configclass


@configclass
class FrankaGenSceneCfg(InteractiveSceneCfg):
    """Configuration for a multi-object scene."""

    # ground plane
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, -5)),
        spawn=GroundPlaneCfg(),
    )

    # lights
    shared_light = AssetBaseCfg(
        prim_path="/World/SharedLight",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0, color_temperature=5000),
    )

    # robot
    robot = FRANKA_WITH_ROBOTIQ_GRIPPER_CFG.replace(
        prim_path="/World/envs/env_.*/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1, 0.0, 0.0, 0.0),
            joint_pos={
                "fr3_joint1": 0.00,
                "fr3_joint2": -0.32,
                "fr3_joint3": 0.0,
                "fr3_joint4": -2.25,
                "fr3_joint5": 0.00,
                "fr3_joint6": 2.00,
                "fr3_joint7": 0.80,
                "robotiq_85_.*._knuckle_joint": 0.0,  # 2
                "robotiq_85_.*._finger_joint": 0.0,  # 2
                "robotiq_85_.*._finger_tip_joint": 0.0,  # 2
                "robotiq_85_.*._finger_knuckle": 0.0,  # 2
            },
        ),
    )

    hand_frame = FrameTransformerCfg(
        prim_path=robot.frame_transformer_source_prim_path,
        debug_vis=True,
        visualizer_cfg=FRAME_MARKER_SMALL_CFG.replace(prim_path="/Visuals/EndEffectorFrameTransformer"),
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path=robot.frame_transformer_target_prim_path,
                name="ee_tcp",
                offset=OffsetCfg(
                    pos=robot.frame_transformer_offset_pos,
                    rot=robot.frame_transformer_offset_rot,
                ),
            ),
        ],
    )

    def place_table(self, randomize=False) -> str:
        # table
        if randomize:
            # a list of tables to test.
            # They have different pivot so manually configuring the table position is still required.
            table_paths = [
                str(FM_ASSETS_PATH / "usd/table/FM_Table_instanceable.usd"),
                str(FM_ASSETS_PATH / "usd/table/oaktablesmall/oaktablesmall.usd"),
                str(FM_ASSETS_PATH / "usd/table/oaktablelarge/oaktablelarge.usd"),
                str(FM_ASSETS_PATH / "usd/table/dellwood_coffeetable/dellwood_coffeetable.usd"),
                str(FM_ASSETS_PATH / "usd/table/dellwood_diningtable/dellwood_diningtable.usd"),
                str(FM_ASSETS_PATH / "usd/table/capricetable_b/capricetable_b.usd"),
                str(FM_ASSETS_PATH / "usd/table/capricetable_c/capricetable_c.usd"),
                str(FM_ASSETS_PATH / "usd/table/capricetable_yin/capricetable_yin.usd"),
                str(FM_ASSETS_PATH / "usd/table/appleseed_coffeetable/appleseed_coffeetable.usd"),
                str(FM_ASSETS_PATH / "usd/table/appleseed_sofatable/appleseed_sofatable.usd"),
            ]
            selected_table_path = random.choice(table_paths)
        else:
            selected_table_path = str(FM_ASSETS_PATH / "usd/table/FM_Table_instanceable.usd")
        table_scale = (1.0, 1.0, 1.0)
        table_pos = (0.0, 0.2, 0.0)

        # adjust other tables which have the pivot in the center of the bottom surface
        if "FM_Table" not in selected_table_path:
            table_usd_stage = Usd.Stage.Open(selected_table_path)
            imageable = UsdGeom.Imageable(table_usd_stage.GetPseudoRoot())
            time = Usd.TimeCode.Default()  # The time at which we compute the bounding box
            bound = imageable.ComputeWorldBound(time, UsdGeom.Tokens.default_)
            bound_range = bound.ComputeAlignedBox().GetSize()
            # 0.25 is the half of the franka base xy extent
            table_pos = (bound_range[0] / 2 - 0.25, -bound_range[1] / 2 + 0.25, -bound_range[2])
            del table_usd_stage

        table = AssetBaseCfg(
            prim_path="/World/envs/env_.*/Table",
            init_state=AssetBaseCfg.InitialStateCfg(pos=table_pos),
            spawn=UsdFileCfg(
                scale=table_scale,
                usd_path=selected_table_path,
                collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.01, rest_offset=0.01),
                visible=True,
            ),
        )
        setattr(self, "table", table)
        return selected_table_path

    def add_object(
        self,
        name: str,
        usd_path: str,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        is_articulated: bool = False,
        articulated_joint_names: list[str] = [],
        relevant: bool = False,
    ) -> dict[str, Any]:
        """Dynamically add an object configuration to the scene config.

        Args:
            name (str): name of the object
            usd_path (str): path to the .usd file of the object
            pos (tuple[float, float, float]): object position of length 3
            rot (tuple[float, float, float, float]): object quaternion rotation of length 4
            is_articulated (bool): if the object is articulated object
            relevant (bool): if the object is relevant to the task which RL wants to learn.
                             (e.g, the banana object is relevant to the task of picking up a banana)
        Return:
            (dict[str, Any]) information of the object
        """
        # TODO: deal with object name more structural
        # mainly about how to obtain observations from the "relevant" object
        if not relevant:
            object_name = f"other_object__{name}"
        else:
            object_name = f"object__{name}"
        prim_path = f"/World/envs/env_.*/{object_name}"
        bbox = None  # can not get bbox here. initialize it with None
        usd_path.replace("object_instanceable_meshes.usd", "object.usd")
        if is_articulated:
            print(articulated_joint_names)
            # using solver position iteration count 16.
            new_object = ArticulationCfg(
                prim_path=prim_path,
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(FM_ASSETS_PATH / usd_path),
                    activate_contact_sensors=False,
                    scale=(1.0, 1.0, 1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(
                        collision_enabled=True, contact_offset=0.01, rest_offset=0.01
                    ),
                    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                        enabled_self_collisions=False,
                        solver_position_iteration_count=16,
                        solver_velocity_iteration_count=1,
                    ),
                ),
                init_state=ArticulationCfg.InitialStateCfg(
                    pos=pos,
                    rot=rot,
                ),
                actuators={
                    joint_name: ImplicitActuatorCfg(
                        joint_names_expr=[joint_name],
                        effort_limit=87.0,
                        velocity_limit=100.0,
                        stiffness=0.0,
                        damping=0.0,
                        friction=0.1,
                    )
                    for joint_name in articulated_joint_names
                },
            )
        else:
            new_object = RigidObjectCfg(
                prim_path=prim_path,
                init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot),
                spawn=UsdFileApplyRigidCfg(
                    usd_path=str(
                        FM_ASSETS_PATH / usd_path,
                    ),
                    scale=(1.0, 1.0, 1.0),
                    rigid_props=RigidBodyPropertiesCfg(
                        solver_position_iteration_count=16,
                        solver_velocity_iteration_count=1,
                        max_angular_velocity=1000.0,
                        max_linear_velocity=1000.0,
                        max_depenetration_velocity=5.0,
                        disable_gravity=False,
                    ),
                    collision_props=CollisionPropertiesCfg(
                        collision_enabled=True,
                        contact_offset=0.02,
                        rest_offset=0.001,
                    ),
                ),
            )
        setattr(self, object_name, new_object)
        return {"internal_id": object_name, "bbox": bbox}

    def setup_fence(self) -> None:
        # fence for each env
        fence = AssetBaseCfg(
            prim_path="/World/envs/env_.*/Fence",
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -1.0, 0.5)),
            spawn=UsdFileCfg(
                usd_path=str(FM_ASSETS_PATH / "usd" / "addons" / "cube_without_top_instanceable.usd"),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=True,
                    kinematic_enabled=False,
                ),
                scale=(5.0, 5.0, 2.5),
            ),
        )
        self.fence = fence

    def setup_contact_sensors(self, part_primpath_list: list[str]) -> None:
        """Setup (gripper) contact sensors.
        Give all the objects into the filter so we can get the gripper -> object contact for each object.

        Args:
            part_primpath_list (list[str]): prim paths of object parts to setup contact filter.
        """
        print(f"part_primpath_list: {part_primpath_list}")
        filter_prim_paths_expr = part_primpath_list
        for contact_sensor_info in self.robot.contact_sensors_info:
            contact_sensor = ContactSensorCfg(
                prim_path=contact_sensor_info.prim_path,
                filter_prim_paths_expr=filter_prim_paths_expr,
            )
            setattr(self, contact_sensor_info.name, contact_sensor)

    def setup_light(self, dome_light: bool = False):
        if dome_light:
            shared_light = AssetBaseCfg(
                prim_path="/World/SharedLight",
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -0.375, 2.0)),
                spawn=sim_utils.DomeLightCfg(
                    intensity=3000.0, texture_file=str(FM_ASSETS_PATH / "hdri_selections/indoor/aft_lounge_8k.hdr")
                ),
            )
            setattr(self, "shared_light", shared_light)
            # Set to None instead of deleting to allow InteractiveScene to skip them
            if hasattr(self, "fence"):
                setattr(self, "fence", None)
            if hasattr(self, "plane"):
                setattr(self, "plane", None)
        else:
            light = AssetBaseCfg(
                prim_path="/World/envs/env_.*/Light",
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -0.375, 2.0)),
                spawn=sim_utils.SphereLightCfg(intensity=25000.0, color_temperature=5000, radius=1.0),
            )
            setattr(self, "light", light)


@configclass
class FrankaSlowSceneCfg(FrankaGenSceneCfg):
    def __post_init__(self):
        super().__post_init__()
        self.robot = FRANKA_WITH_ROBOTIQ_GRIPPER_SLOW_CFG.replace(
            prim_path="/World/envs/env_.*/Robot",
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.0),
                rot=(1, 0.0, 0.0, 0.0),
                joint_pos={
                    "fr3_joint1": 0.192,
                    "fr3_joint2": 0.004,
                    "fr3_joint3": 0.192,
                    "fr3_joint4": -2.144,
                    "fr3_joint5": 0.004,
                    "fr3_joint6": 2.152,
                    "fr3_joint7": 1.162,
                    "robotiq_85_.*._knuckle_joint": 0.0,  # 2
                    "robotiq_85_.*._finger_joint": 0.0,  # 2
                    "robotiq_85_.*._finger_tip_joint": 0.0,  # 2
                    "robotiq_85_.*._finger_knuckle": 0.0,  # 2
                },
            ),
        )


@configclass
class FrankaStiffSceneCfg(FrankaGenSceneCfg):
    def __post_init__(self):
        super().__post_init__()
        self.robot = FRANKA_WITH_ROBOTIQ_GRIPPER_STIFF_CFG.replace(
            prim_path="/World/envs/env_.*/Robot",
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.0),
                rot=(1, 0.0, 0.0, 0.0),
                joint_pos={
                    "fr3_joint1": 0.192,
                    "fr3_joint2": 0.004,
                    "fr3_joint3": 0.192,
                    "fr3_joint4": -2.144,
                    "fr3_joint5": 0.004,
                    "fr3_joint6": 2.152,
                    "fr3_joint7": 1.162,
                    "robotiq_85_.*._knuckle_joint": 0.0,  # 2
                    "robotiq_85_.*._finger_joint": 0.0,  # 2
                    "robotiq_85_.*._finger_tip_joint": 0.0,  # 2
                    "robotiq_85_.*._finger_knuckle": 0.0,  # 2
                },
            ),
        )
