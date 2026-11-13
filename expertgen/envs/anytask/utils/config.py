# Copyright (c) 2024-2025 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Sub-module with utilities for parsing and loading configurations."""

import json as json_std
import os
import pickle
from typing import Any

import pyjson5 as json

from expertgen.envs.anytask.utils.constants import DEFAULT_TASK_FILE_NAME, EXT_HANDEYE_CALIBRATION_PATH, FM_ASSETS_PATH, FM_EPISODE_PATH
from expertgen.envs.anytask.utils.obj_db import get_all_part_names

from isaaclab.envs import DirectRLEnvCfg, ManagerBasedRLEnvCfg


def read_task_file(fp: str) -> list[dict[str, Any]]:
    """Read task file.

    Args:
        fp (str): file path

    Returns:
        list[dict[str, Any]]: parsed task file
    """
    all_tasks = []
    try:
        with open(fp) as f:
            task_config = json.load(f)
            tasks = task_config["tasks"]
            objects = task_config["objects"]
            for task in tasks:
                # skip invalid tasks
                if task.get("_invalid", False):
                    continue
                if "objects" not in task:
                    task["objects"] = objects
                all_tasks.append(task)
    except (RuntimeError, ValueError) as e:
        print(e, f"Skip bad task configuration file `{fp}`.")
        return []
    return all_tasks


def find_episode_cfg(task_type: str, task_index: int | None = None, iter: int = -1):
    """
    Search for the episode configuration given a task type and a task index.

    Args:
        task_type (str): The type of task.
        task_index (int | None, optional): The index of the task to retrieve. If None, retrieves the first task. Defaults to None.
        iter (int, optional): Iteration number for task refinement files. If not -1, will look for a specific iteration file. Defaults to -1 (disabled).

    Returns:
        dict: The episode configuration dictionary for the specified task and iteration.

    Raises:
        ValueError: If the task directory does not exist, or if no matching configuration file is found, or if no valid tasks are present.
    """
    all_tasks = []
    # read generated episode configuration
    task_dir = FM_EPISODE_PATH
    if task_type != "mtbc_test":
        raise ValueError("This release contains the eight mtbc_test benchmark tasks only")
    if not task_dir.is_dir():
        raise ValueError(f"`{task_type}` does not have paired directory `{task_dir}` to hold task configurations.")

    cnt = 0
    file_name = ""
    if iter != -1:
        # Example filename patterns:
        #   Default (iter=-1): "ycb_lifting_1obj_2025-08-22_15-32-28_textured_0005.config.json"
        #   Iteration (iter=2): "_ycb_lifting_1obj_2025-08-22_15-32-28_textured_0005_2.config.json"
        pattern = f"_*_{task_index:04d}_{iter}.config.json"
        matching_files = list(task_dir.glob(pattern))
        if matching_files:
            task_file = matching_files[0]  # Take the first match
            print(f"Found task file for iter {iter}: {task_file}")
            return read_task_file(task_file)[0]
        else:
            raise ValueError(f"No file found matching pattern {pattern} in {task_dir}")
    elif task_index is None:
        task_file = task_dir / DEFAULT_TASK_FILE_NAME
        all_tasks.extend(read_task_file(str(task_file)))
        task_index = 0
    else:
        for task_file in sorted(task_dir.glob("*.json")):
            if task_file.name.startswith("_"):
                continue
            all_tasks.extend(read_task_file(task_file))
            if cnt == task_index:
                file_name = task_file
            cnt += 1

    if len(all_tasks) == 0:
        raise ValueError(
            f"`{task_dir}` has 0 task configuration. This could be caused by an empty configuration directory or none"
            " of the configuration files is legit."
        )
    print("config_file_name: ", file_name)
    return all_tasks[task_index]


def update_scene_cfg_by_task_cfg(
    cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg,
    task_type: str,
    task_index: int | None = None,
    iter: int = -1,
    debug: bool = False,
    randomize_table: bool = False,
    add_act_noise: bool = False,
    add_obs_noise: bool = False,
    use_contact_sampling_obs: bool = False,
    add_fence: bool = True,
    env_spacing: float | None = None,
    replicate_physics: bool = False,
    dome_light: bool = False,
) -> None:
    """Update the scene configuration by reading from a task configuration.

    Args:
        cfg (ManagerBasedRLEnvCfg | DirectRLEnvCfg): sim scene config.
        task_type (str): task type.
        task_index (int): index of the task of all available under `task_type`.
        iter (int): iteration number for task refinement files. Defaults to -1 (disabled).
        debug (bool): if debug mode is on. Defaults to False.
        randomize_table (bool): if randomize table. Defaults to False.
        add_act_noise (bool): if add action noise. Defaults to False
        add_obs_noise (bool): if add observation noise. Defaults to False.
        add_fence (bool): if add walls around each env. Defaults to True.
        env_spacing (float | None): overwrite env spacing. Defaults to None (use the default spacing value).
        replicate_physics (bool): if replicate physics. Defaults to False.
        dome_light (bool): if use dome light. Defaults to False.
    """

    cfg.scene.replicate_physics = replicate_physics
    if hasattr(cfg, "use_contact_sampling_obs"):
        cfg.use_contact_sampling_obs = use_contact_sampling_obs

    if add_fence:
        cfg.scene.setup_fence()

    if env_spacing is not None:
        cfg.scene.env_spacing = env_spacing

    episode_cfg = find_episode_cfg(task_type, task_index, iter)
    # inject more information into the configuration
    episode_cfg["internal_ids"] = {}
    episode_cfg["external_ids"] = {}
    episode_cfg["articulated_objects"] = []
    episode_cfg["object_metadata"] = {}
    episode_cfg["object_metadata_paths"] = {}
    episode_cfg["part_ids"] = {}
    part_index = 0
    episode_cfg["part_primpath_list"] = []

    object_name_count = {}
    # update scene configuration with objects
    for i, obj in enumerate(episode_cfg["objects"]):
        obj["id"] = obj["object_id"]  # make generated code less buggy
        relevant = obj["id"] in episode_cfg["relevant_object_ids"]
        # backward compatibility of some attributes
        if "object_name" in obj:
            obj["name"] = obj["object_name"]
        if "asset_path" in obj:
            obj["path"] = obj["asset_path"]

        # deal with objects with the same name
        if obj["name"] in object_name_count:
            object_name_count[obj["name"]] += 1
            obj["name"] = obj["name"] + f"_{object_name_count[obj['name']]}"
        else:
            object_name_count[obj["name"]] = 1

        # return the internal id
        object_info = cfg.scene.add_object(
            name=obj["name"].replace(" ", "_"),
            usd_path=obj["path"],
            is_articulated=obj.get("articulated_object", False),
            articulated_joint_names=obj.get("articulated_joint_names", []),
            relevant=relevant,
            pos=(i * 2, i * 2, -10),
        )  # use default rot value
        obj.update(object_info)  # internal_id, bbox

        # internal <-> external id mapping
        episode_cfg["internal_ids"][str(obj["object_id"])] = obj["internal_id"]
        episode_cfg["external_ids"][obj["internal_id"]] = obj["object_id"]

        # load metadata
        obj_metadata_path = obj["path"].replace(".usd", ".metadata.pkl")
        if os.path.exists(FM_ASSETS_PATH / obj_metadata_path):
            with open(FM_ASSETS_PATH / obj_metadata_path, "rb") as f:
                obj_metadata = pickle.load(f)
        else:
            obj_metadata = {}
        episode_cfg["object_metadata"][obj["internal_id"]] = obj_metadata
        episode_cfg["object_metadata_paths"][obj["internal_id"]] = str(FM_ASSETS_PATH / obj_metadata_path)

        # assign part ids
        if obj.get("articulated_object", False):
            episode_cfg["articulated_objects"].append(obj["internal_id"])
            episode_cfg["part_ids"][obj["internal_id"]] = {}
            all_part_names = get_all_part_names(obj_metadata)
            for part_name in all_part_names:
                episode_cfg["part_ids"][obj["internal_id"]][part_name] = part_index
                episode_cfg["part_primpath_list"].append(f"/World/envs/env_.*/{obj['internal_id']}/{part_name}")
                part_index += 1
        else:
            episode_cfg["part_ids"][obj["internal_id"]] = part_index
            episode_cfg["part_primpath_list"].append(f"/World/envs/env_.*/{obj['internal_id']}")
            part_index += 1

    # update scene configuration with contact sensors using internal id
    cfg.scene.setup_contact_sensors(episode_cfg["part_primpath_list"])

    # randomly pick an table

    cfg.scene.setup_light(dome_light=dome_light)

    # randomly pick a table
    cfg.scene.place_table(randomize=randomize_table)

    # update env configuration
    cfg.debug = debug
    cfg.episode_id = task_index if task_index is not None else 0
    cfg.episode_cfg = episode_cfg
    cfg.task_type = task_type
    cfg.task_index = task_index
    cfg.task_description = episode_cfg["task_description"]
    print("task description", cfg.task_description)
    cfg.domain_rand = episode_cfg["domain_randomize"]

    # noise in rl
    cfg.add_act_noise = add_act_noise
    cfg.add_obs_noise = add_obs_noise

    if "scipted_policy" in episode_cfg.keys():
        cfg.scripted_policy = episode_cfg["scipted_policy"]
    elif "scripted_policy" in episode_cfg.keys():
        cfg.scripted_policy = episode_cfg["scripted_policy"]
    else:
        raise ValueError("scripted policy not found")


def disable_scene_cameras(scene_cfg: Any) -> list[str]:
    """Remove camera configurations from the scene configuration.

    This utility is used when the application is launched without ``--enable_cameras``.
    It attempts to read the list of configured cameras from the hand-eye calibration file
    and falls back to commonly used default camera names. Any matching attributes on the
    provided ``scene_cfg`` are deleted to prevent camera sensors from being constructed.

    Args:
        scene_cfg: The scene configuration object whose camera attributes should be removed.

    Returns:
        list[str]: The names of camera configurations that were found (and attempted to be removed).
    """

    camera_names: list[str] = []

    # If the scene already exposes camera names, use them first.
    if hasattr(scene_cfg, "camera_names"):
        names_attr = getattr(scene_cfg, "camera_names")
        if isinstance(names_attr, (list, tuple)):
            camera_names.extend(list(names_attr))

    # Augment with any cameras listed in the hand-eye calibration file.
    try:
        with open(EXT_HANDEYE_CALIBRATION_PATH) as f:
            calibration_data = json_std.load(f)
        if isinstance(calibration_data, dict):
            camera_names.extend(list(calibration_data.keys()))
    except (FileNotFoundError, json_std.JSONDecodeError):
        pass

    # Fallback to common default camera names if none were discovered.
    if not camera_names:
        camera_names.extend([name for name in ("camera0", "camera1", "camera2", "camera3") if hasattr(scene_cfg, name)])

    # Deduplicate while preserving order.
    seen: set[str] = set()
    unique_camera_names: list[str] = []
    for name in camera_names:
        if name not in seen:
            seen.add(name)
            unique_camera_names.append(name)

    # Remove camera configurations from the scene.
    for name in unique_camera_names:
        if hasattr(scene_cfg, name):
            delattr(scene_cfg, name)

    if hasattr(scene_cfg, "camera_names"):
        setattr(scene_cfg, "camera_names", [])

    return unique_camera_names
