# Copyright (c) 2025 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

import numpy as np
from collections.abc import Iterator
from typing import Any


MESH_STR_FIELDS = ["name", "joints", "_type"]
MESH_LANG_FIELDS = ["label", "desc", "shape", "material", "bbox_desc", "color_desc", "pattern", "texture"]
# texture is a combination of "material", "color_desc", and "pattern"
MESH_NUMBER_FIELDS = ["bbox", "color", "size"]

JOINT_STR_FIELDS = ["name", "_type", "type", "parent", "child"]
JOINT_LANG_FIELDS = ["desc", "limit_desc"]
JOINT_NUMBER_FIELDS = ["limit"]

ROOT_OBJECT_STR_FIELDS = ["joints", "_type"]
ROOT_OBJECT_LANG_FIELDS = [
    "name",
    "desc",
    "shape",
    "material",
    "bbox_desc",
    "color_desc",
    "pattern",
    "texture",
]
ROOT_OBJECT_NUMBER_FIELDS = ["bbox", "color", "size"]

ALLOWED_JOINT_ATTRIBUTES = [
    # shared
    "physics:lowerLimit",
    "physics:upperLimit",
    "physics:axis",
    "drive:linear:physics:damping",
    "drive:linear:physics:maxForce",
    "drive:linear:physics:stiffness",
    "physxJoint:maxJointVelocity"
    # spherical joint
    "physics:coneAngle0Limit",
    "physics:coneAngle1Limit",
]


def get_all_joint_names(metadata: dict[str, Any], non_fixed: bool = True) -> list[str]:
    """Get the names of all joints from the metadata

    Args:
        metadata (dict[str, Any]): loaded object metadata

    Returns:
        list[str]: list of joint names
    """
    all_joint_names = []
    for k in metadata:
        if isinstance(metadata[k], dict):
            if metadata[k].get("_type") == "joint":
                if non_fixed and metadata[k].get("type") != "fixed":
                    all_joint_names.append(k)
    return all_joint_names


def get_all_part_names(metadata: dict[str, Any]) -> list[str]:
    """Get the names of all object parts from the metadata

    Args:
        metadata (dict[str, Any]): loaded object metadata

    Returns:
        list[str]: list of object part names
    """
    all_part_names = []
    for k in metadata:
        if isinstance(metadata[k], dict):
            if metadata[k].get("_type") == "link":
                all_part_names.append(k)
    return all_part_names


def traverse_metadata(
    metadata: dict[str, Any],
    level: str | None = None,
) -> Iterator[tuple[dict[str, Any], str, str | None]]:
    """Traverse metadata structure, filtered by *_LANG_FIELDS.

    Args:
        metadata (dict[str, Any]): metadata to traverse.
        level (str): level of traverse.
            - `link`, traverse all links.
            - `joint`, traverse all joints.
            - `object`, traverse at only object level.

    Yields:
        Iterator[tuple[dict[str, Any], str, str | None]]: iterator of a tuple:
            - The parent node of the current key
            - The current key
            - The language embedding if it has.
    """
    for elm in metadata:
        if level is not None:
            if level == "object" and metadata[elm]["_type"] != "object":
                continue
            if level == "link" and metadata[elm]["_type"] != "link":
                continue
            if level == "joint" and metadata[elm]["_type"] != "joint":
                continue
        if metadata[elm]["_type"] == "link":
            if "children" in metadata[elm]:
                for mesh in metadata[elm]["children"]:
                    for k in metadata[elm]["children"][mesh]:
                        if k in MESH_LANG_FIELDS:
                            lang = metadata[elm]["children"][mesh][k]
                            yield metadata[elm]["children"][mesh], k, lang
            for k in metadata[elm]:
                if k in MESH_LANG_FIELDS:
                    lang = metadata[elm][k]
                    yield metadata[elm], k, lang
        elif metadata[elm]["_type"] == "object":
            for k in metadata[elm]:
                if k in ROOT_OBJECT_LANG_FIELDS:
                    lang = metadata[elm][k]
                    yield metadata[elm], k, lang
        elif metadata[elm]["_type"] == "joint":
            for k in metadata[elm]:
                if k in JOINT_LANG_FIELDS:
                    lang = metadata[elm][k]
                    yield metadata[elm], k, lang
