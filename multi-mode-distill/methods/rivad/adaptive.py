"""One categorical exposure decision per optimizer step, guided by dev discrepancies."""

from dataclasses import dataclass, fields
import math
import random

import torch
import torch.distributed as dist


DEPRECATED_ADAPTIVE_ARGUMENTS = (
    "rho_min", "rho_max", "rho_increment", "progress_signal", "scheduler_metric",
    "loss_improvement_threshold", "metric_improvement_threshold", "eval_ema_beta",
    "min_evals_between_rho_updates", "off_ema_beta", "off_min_absorption",
    "off_plateau_threshold", "off_transition_patience",
)


@dataclass(frozen=True)
class AdaptiveConfig:
    rho_self_init: float = 0.10
    rho_on_init: float = 0.05
    rho_self_max: float = 0.25
    rho_on_max: float = 0.25
    rho_self_increment: float = 0.05
    rho_on_increment: float = 0.025
    improvement_threshold: float = 0.05
    eps: float = 1e-8

    @classmethod
    def from_args(cls, args):
        values = {field.name: getattr(args, field.name, field.default) for field in fields(cls)}
        values["improvement_threshold"] = getattr(
            args,
            "adaptive_improvement_threshold",
            getattr(args, "adaptive_deterioration_threshold", cls.improvement_threshold),
        )
        values["eps"] = getattr(args, "adaptive_eps", cls.eps)
        return cls(**values)

    def __post_init__(self):
        for field in fields(self):
            if not math.isfinite(getattr(self, field.name)):
                raise ValueError(f"--{field.name.replace('_', '-')} must be finite")
        if not (0 <= self.rho_self_init <= self.rho_self_max
                and 0 <= self.rho_on_init <= self.rho_on_max
                and self.rho_self_max + self.rho_on_max <= 1):
            raise ValueError("Adaptive rho initial values must fit their caps; caps must sum to at most 1")
        if self.rho_self_increment <= 0 or self.rho_on_increment <= 0:
            raise ValueError("Adaptive rho increments must be positive")
        if self.improvement_threshold < 0 or self.eps <= 0:
            raise ValueError("Improvement threshold must be nonnegative and adaptive eps positive")


class AdaptiveScheduler:
    MODES = ("off_policy", "self_distill", "on_policy")
    ROUTING_ORDER = ("off_policy", "self_distill", "on_policy")
    MODE_SETS = {
        "all": MODES,
        "on_self": ("self_distill", "on_policy"),
        "off_self": ("off_policy", "self_distill"),
    }
    SCHEDULER_TYPES = ("legacy", "teacher_anchored")

    def __init__(self, config=None, seed=42, mode_set="all", scheduler_type="legacy"):
        self.config = config or AdaptiveConfig()
        if mode_set not in self.MODE_SETS:
            raise ValueError(
                f"Unknown adaptive mode set {mode_set!r}; "
                f"choose one of {', '.join(self.MODE_SETS)}")
        if scheduler_type not in self.SCHEDULER_TYPES:
            raise ValueError(
                f"Unknown adaptive scheduler type {scheduler_type!r}; "
                f"choose one of {', '.join(self.SCHEDULER_TYPES)}")
        self.mode_set = mode_set
        self.enabled_modes = self.MODE_SETS[mode_set]
        if scheduler_type == "teacher_anchored" and "off_policy" not in self.enabled_modes:
            raise ValueError(
                "teacher_anchored scheduler requires off_policy to be enabled "
                "(use mode_set 'all' or 'off_self')")
        if (mode_set == "on_self"
                and self.config.rho_self_init + self.config.rho_on_init <= 0):
            raise ValueError(
                "on_self adaptive routing requires a positive initial SELF or ON weight")
        self.scheduler_type = scheduler_type
        self._on_policy_active = True
        self.rng = random.Random(seed)
        self.rho_self = self.config.rho_self_init
        self.rho_on = self.config.rho_on_init
        self.prev_self_loss = None
        self.prev_on_loss = None
        self.prev_off_loss = None
        self.best_off_loss = None
        self.counts = dict.fromkeys(self.MODES, 0)

    @property
    def on_policy_active(self):
        return self._on_policy_active and "on_policy" in self.enabled_modes

    def set_on_policy_active(self, active: bool):
        self._on_policy_active = bool(active)

    @property
    def active_modes(self):
        return tuple(
            mode for mode in self.enabled_modes
            if mode != "on_policy" or self._on_policy_active
        )

    @property
    def requires_off_loss(self):
        return self.scheduler_type == "teacher_anchored"

    @property
    def rho_off(self):
        return self.mode_probabilities["off_policy"]

    @property
    def mode_probabilities(self):
        """Return normalized probabilities, with disabled/gated modes fixed at zero."""
        if not self.on_policy_active and "on_policy" in self.enabled_modes:
            if self.mode_set == "on_self":
                return {
                    "off_policy": 0.0,
                    "self_distill": 1.0,
                    "on_policy": 0.0,
                }
            return {
                "off_policy": 1.0 - self.rho_self,
                "self_distill": self.rho_self,
                "on_policy": 0.0,
            }
        if self.mode_set == "on_self":
            total = self.rho_self + self.rho_on
            return {
                "off_policy": 0.0,
                "self_distill": self.rho_self / total,
                "on_policy": self.rho_on / total,
            }
        if self.mode_set == "off_self":
            return {
                "off_policy": 1.0 - self.rho_self,
                "self_distill": self.rho_self,
                "on_policy": 0.0,
            }
        return {
            "off_policy": 1.0 - self.rho_self - self.rho_on,
            "self_distill": self.rho_self,
            "on_policy": self.rho_on,
        }

    def sample_mode(self, device=None):
        """Rank zero draws once; every rank receives the same categorical mode."""
        distributed = dist.is_available() and dist.is_initialized()
        mode_id = 0
        if not distributed or dist.get_rank() == 0:
            u = self.rng.random()
            cumulative = 0.0
            probabilities = self.mode_probabilities
            selected_mode = self.ROUTING_ORDER[-1]
            for mode in self.ROUTING_ORDER:
                if probabilities[mode] > 0:
                    selected_mode = mode
                cumulative += probabilities[mode]
                if u < cumulative:
                    selected_mode = mode
                    break
            mode_id = self.MODES.index(selected_mode)
        if distributed:
            routing_device = (device if device is not None else torch.cuda.current_device()) \
                if dist.get_backend() == "nccl" else "cpu"
            decision = torch.tensor(mode_id, dtype=torch.long, device=routing_device)
            dist.broadcast(decision, src=0)
            mode_id = int(decision.item())
        return self.MODES[mode_id]

    def record_step(self, mode):
        """Count completed optimizer updates, not micro-batches or unfinished windows."""
        if mode not in self.counts:
            raise ValueError(f"Unknown distillation mode: {mode}")
        self.counts[mode] += 1

    def peek_off_regime(self, off_loss):
        """Classify the teacher-anchored off_policy regime without mutating state."""
        if off_loss is None:
            raise ValueError("Missing adaptive evaluation loss for off_policy")
        if not math.isfinite(off_loss):
            raise FloatingPointError("Non-finite adaptive evaluation loss for off_policy")
        if self.prev_off_loss is None:
            return "init"
        c = self.config
        off_improvement = (self.prev_off_loss - off_loss) / (abs(self.prev_off_loss) + c.eps)
        off_drift = (off_loss - self.best_off_loss) / (abs(self.best_off_loss) + c.eps)
        if off_improvement >= c.improvement_threshold:
            return "absorbing"
        if off_improvement < -c.improvement_threshold or off_drift > c.improvement_threshold:
            return "drift_pullback"
        return "saturated"

    def on_evaluation(self, self_loss=None, on_loss=None, off_loss=None):
        losses = {"self_distill": self_loss, "on_policy": on_loss}
        active_monitored = set(self.active_modes) & losses.keys()
        self_improvement = on_improvement = None
        off_improvement = off_drift = None
        off_regime = "legacy"
        self_updated = on_updated = False
        c = self.config

        if self.scheduler_type == "teacher_anchored":
            off_regime = self.peek_off_regime(off_loss)
            for mode in active_monitored:
                loss = losses[mode]
                if loss is None:
                    if off_regime == "saturated":
                        raise ValueError(f"Missing adaptive evaluation loss for {mode}")
                    continue
                if not math.isfinite(loss):
                    raise FloatingPointError("Non-finite adaptive evaluation loss")

            if "self_distill" in active_monitored and self_loss is not None:
                if self.prev_self_loss is not None:
                    self_improvement = (self.prev_self_loss - self_loss) / (abs(self.prev_self_loss) + c.eps)
                self.prev_self_loss = self_loss
            if "on_policy" in active_monitored and on_loss is not None:
                if self.prev_on_loss is not None:
                    on_improvement = (self.prev_on_loss - on_loss) / (abs(self.prev_on_loss) + c.eps)
                self.prev_on_loss = on_loss

            if off_regime == "init":
                self.prev_off_loss = off_loss
                self.best_off_loss = off_loss
            else:
                off_improvement = (self.prev_off_loss - off_loss) / (abs(self.prev_off_loss) + c.eps)
                off_drift = (off_loss - self.best_off_loss) / (abs(self.best_off_loss) + c.eps)
                self.prev_off_loss = off_loss
                self.best_off_loss = min(self.best_off_loss, off_loss)
                if off_regime == "drift_pullback":
                    if "self_distill" in active_monitored:
                        new_rho = max(self.rho_self - c.rho_self_increment, c.rho_self_init)
                        self_updated = new_rho != self.rho_self
                        self.rho_self = new_rho
                    if "on_policy" in active_monitored:
                        new_rho = max(self.rho_on - c.rho_on_increment, c.rho_on_init)
                        on_updated = new_rho != self.rho_on
                        self.rho_on = new_rho
                elif off_regime == "saturated":
                    if ("self_distill" in active_monitored
                            and (self_improvement is None
                                 or self_improvement < c.improvement_threshold)):
                        new_rho = min(self.rho_self + c.rho_self_increment, c.rho_self_max)
                        self_updated = new_rho > self.rho_self
                        self.rho_self = new_rho
                    if ("on_policy" in active_monitored
                            and (on_improvement is None
                                 or on_improvement < c.improvement_threshold)):
                        new_rho = min(self.rho_on + c.rho_on_increment, c.rho_on_max)
                        on_updated = new_rho > self.rho_on
                        self.rho_on = new_rho
        else:
            for mode in active_monitored:
                loss = losses[mode]
                if loss is None:
                    raise ValueError(f"Missing adaptive evaluation loss for {mode}")
                if not math.isfinite(loss):
                    raise FloatingPointError("Non-finite adaptive evaluation loss")
            if "self_distill" in active_monitored:
                if self.prev_self_loss is None:
                    self.prev_self_loss = self_loss
                else:
                    self_improvement = (self.prev_self_loss - self_loss) / (abs(self.prev_self_loss) + c.eps)
                    if self_improvement < c.improvement_threshold:
                        new_rho = min(self.rho_self + c.rho_self_increment, c.rho_self_max)
                        self_updated = new_rho > self.rho_self
                        self.rho_self = new_rho
                    self.prev_self_loss = self_loss
            if "on_policy" in active_monitored:
                if self.prev_on_loss is None:
                    self.prev_on_loss = on_loss
                else:
                    on_improvement = (self.prev_on_loss - on_loss) / (abs(self.prev_on_loss) + c.eps)
                    if on_improvement < c.improvement_threshold:
                        new_rho = min(self.rho_on + c.rho_on_increment, c.rho_on_max)
                        on_updated = new_rho > self.rho_on
                        self.rho_on = new_rho
                    self.prev_on_loss = on_loss
        probabilities = self.mode_probabilities
        return {
            "scheduler/scheduler_type": self.scheduler_type,
            "scheduler/off_regime": off_regime,
            "scheduler/mode_set": self.mode_set,
            "scheduler/enabled_modes": list(self.enabled_modes),
            "scheduler/on_policy_active": self.on_policy_active,
            "scheduler/rho_off": probabilities["off_policy"],
            "scheduler/rho_self": probabilities["self_distill"],
            "scheduler/rho_on": probabilities["on_policy"],
            "scheduler/eval_self_loss": self_loss,
            "scheduler/eval_on_loss": on_loss,
            "scheduler/best_off_loss": self.best_off_loss,
            "scheduler/off_improvement": off_improvement,
            "scheduler/off_drift": off_drift,
            "scheduler/prev_self_loss": self.prev_self_loss,
            "scheduler/prev_on_loss": self.prev_on_loss,
            "scheduler/self_improvement": self_improvement,
            "scheduler/on_improvement": on_improvement,
            "scheduler/self_updated": self_updated,
            "scheduler/on_updated": on_updated,
            "scheduler/off_steps": self.counts["off_policy"],
            "scheduler/self_distill_steps": self.counts["self_distill"],
            "scheduler/on_policy_steps": self.counts["on_policy"],
        }


class OptimizerStepModeRouter:
    """Hold one sampled mode until the optimizer finishes its accumulation window."""

    def __init__(self, scheduler=None, fixed_mode=None):
        self.scheduler = scheduler
        self.fixed_mode = fixed_mode
        self.current_mode = None

    def for_microbatch(self, device=None):
        if self.current_mode is None:
            self.current_mode = (self.scheduler.sample_mode(device) if self.scheduler
                                 else self.fixed_mode)
        return self.current_mode

    def on_optimizer_step(self):
        if self.current_mode is None:
            raise RuntimeError("No mode was selected for this optimizer step")
        if self.scheduler:
            self.scheduler.record_step(self.current_mode)
        self.current_mode = None
