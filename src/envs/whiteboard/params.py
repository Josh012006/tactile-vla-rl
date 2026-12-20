"""The `whiteboard:` block of the task YAML: its keys, their defaults and the checks (no Isaac, no numpy: importable anywhere)."""

DEFAULTS = {
    "board_size": (0.60, 0.40),          # m (x, y), the board is horizontal on the table: the policy sees it from above and from the side
    "board_thickness": 0.02,
    "board_mass": 20.0,                  # kg: the board is a free body resting on the table (no world joint, see below), heavy so that the eraser's friction (a few N) cannot slide it
    "eraser_mass": 0.1,
    "cell_m": 0.005,                     # side of an ink cell: the resolution of the writing AND of the mesh the cameras see
    "writing_box": (-0.18, 0.18, -0.10, 0.10),     # x0, x1, y0, y1 around the board centre
    "pen_width_m": 0.012,
    "strokes": (4, 7),
    "min_force": 3.0,                    # N, normal force under which the eraser does not rub (set to 3 N by Josué on 18 Dec. 2026: the arm only gave 2.4 to 4 N while moving; PROVISIONAL, to tune with the demos)
    "success_erased_fraction": 0.95,     # 0.90 on 17 Dec. 2026, 0.95 since 20 Dec. 2026: only the success flag (and the success rate); the RL signal and the reported share erased are continuous
    "hand_init_height": 0.07,            # m above the board's top face, the fingertip at reset (FORGE's PegInsert value: 0.047 -> the pad would start 7 mm above the board)
    "board_z": -0.003,                   # m, height of the board's bottom face (measured: the board came to rest there on the table when it was left free)
    "board_pos_noise": 0.0,              # m: FORGE moves the fixed asset at each reset by up to its `fixed_asset_init_pos_noise`; 0 = the board stays where it is
    "render_ink": True,
    "board_world_joint": False,          # True = the board USD carries a fixed joint to the world. Measured on 17 Dec. 2026: that joint anchors the board at the WORLD origin in every environment (board at env-frame (-1, 0, 0) and (1, 0, 0)), the reset's IK target is then out of reach and FORGE's `while True` never ends. Keep False
}


def whiteboard_params(cfg_block: dict) -> dict:
    """The `whiteboard:` block of the task YAML over DEFAULTS (unknown keys are an error: a typo must not pass silently)."""
    unknown = set(cfg_block) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"whiteboard: unknown keys {sorted(unknown)} (known: {sorted(DEFAULTS)})")
    params = {**DEFAULTS, **cfg_block}
    if not 0.0 < float(params["success_erased_fraction"]) <= 1.0:
        raise ValueError(f"whiteboard.success_erased_fraction must be in (0, 1], got {params['success_erased_fraction']}")
    return params
