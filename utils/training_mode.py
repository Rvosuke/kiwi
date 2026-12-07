def resolve_world_modalities(training_mode):
    modes = set(training_mode.split("_"))
    supervise_rgb = "image" in modes
    supervise_depth = "depth" in modes
    supervise_flow = "flow" in modes
    if supervise_depth and supervise_flow:
        auxiliary = "depth_flow"
    elif supervise_depth:
        auxiliary = "depth"
    elif supervise_flow:
        auxiliary = "flow"
    else:
        auxiliary = None
    return supervise_rgb, auxiliary
