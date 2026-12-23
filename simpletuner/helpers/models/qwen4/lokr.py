"""Translate SimpleTuner's LoKr groups into Qwen4 language model projections."""

ATTENTION = r"^model\.language_model\.layers\.\d+\.(?:self_attn\.[qkvo]_proj|linear_attn\.(?:in_proj_qkv|out_proj))$"
FEED_FORWARD = r"^model\.language_model\.layers\.\d+\.mlp\.shared_expert\.(?:gate|up|down)_proj$"
GROUPS = {"Attention": ATTENTION, "FeedForward": FEED_FORWARD}


def lokr_preset(settings):
    if settings.get("algo") != "lokr":
        raise ValueError("Qwen4 requires algo='lokr' in the LyCORIS config.")
    preset = dict(settings.get("apply_preset") or {})
    modules = list(preset.get("target_module", []))
    names = list(preset.get("target_name", []))
    module_map = dict(preset.get("module_algo_map", {}))
    name_map = dict(preset.get("name_algo_map", {}))
    if any(opts.get("algo", "lokr") != "lokr" for opts in (*module_map.values(), *name_map.values())):
        raise ValueError("Qwen4 requires LoKr for every LyCORIS target.")
    if not (modules or names or module_map or name_map):
        modules = ["Attention"]
    for group, pattern in GROUPS.items():
        if group in modules or group in module_map:
            if preset.get("use_fnmatch"):
                raise ValueError("Use regular expression matching for Qwen4 LyCORIS groups.")
            names.append(pattern)
            if group in module_map:
                name_map[pattern] = module_map.pop(group)
    return {
        **preset,
        "target_module": [name for name in modules if name not in GROUPS],
        "target_name": names,
        "module_algo_map": module_map,
        "name_algo_map": name_map,
    }
