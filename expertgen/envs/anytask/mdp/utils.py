from inspect import getmembers, isfunction
from functools import partial

FUNC_VARIANT_RESET = [
    "get_object_position",
    "get_object_rotation",
    "get_object_bbox",
    "get_articulated_obj_part_pos",
    "get_articulated_obj_part_bbox",
    "check_no_collision",
]

def update_api_in_namespace(apis, namespace={}, in_reset: bool = False):
    for func_name, func in getmembers(apis, isfunction):
        if func_name.startswith("__") or func_name in apis.API_NOT_EXPOSED_TO_LLM:
            continue
        if func_name in FUNC_VARIANT_RESET:
            namespace[func_name] = partial(func, _in_reset=in_reset)
        else:
            namespace[func_name] = func
