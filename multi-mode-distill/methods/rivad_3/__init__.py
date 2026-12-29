"""RIVAD-3: Information-Theoretic Bridge Decomposition & Soft Mode Mixing."""

from .arguments import (
    MODES,
    add_rivad3_args,
    get_rivad3_args,
    parse_mode_schedule,
    validate_rivad3_args,
)
from .bridge_scheduler import (
    BridgeDevEvaluator,
    BridgeSoftScheduler,
    allocate_block_steps,
    interleave_step_modes,
    run_bridge_block_decision,
)

from .self_distill import ema_update_reference_model, select_context_step_indices

__all__ = [
    "MODES",
    "add_rivad3_args",
    "get_rivad3_args",
    "parse_mode_schedule",
    "validate_rivad3_args",
    "BridgeDevEvaluator",
    "BridgeSoftScheduler",
    "allocate_block_steps",
    "interleave_step_modes",
    "run_bridge_block_decision",
    "ema_update_reference_model",
    "select_context_step_indices",
]
