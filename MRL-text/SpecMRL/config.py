"""Method constants for SpecMRL aligned with the shared Matryoshka dimension grid."""

from utils.model_paths import MODEL_CONFIGS

BASE_PREFIX_DIMS = (16, 32, 64, 128, 256, 512)
TRAINING_DIMS = [16, 32, 64, 128, 256, 512, 1024]
DEFAULT_LEVEL_WEIGHT = 1.0
DIMENSION_WEIGHTS = [DEFAULT_LEVEL_WEIGHT] * len(TRAINING_DIMS)
PROJECTION_EXPANSION = 128
PROJECTION_INIT_STD = 0.02
POWER_ITERATIONS = 1


def resolve_training_dims(hidden_size, training_dims=None):
    """Default to 16..512 + hidden_size (e.g. 16..768 for BERT, 16..512,1024 for BGE-M3)."""
    if training_dims is not None:
        return list(training_dims)
    return [d for d in BASE_PREFIX_DIMS if d < hidden_size] + [hidden_size]
