"""Shared controller; observations contain no future arrivals or replay lengths."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ControllerConfig:
    drop_fraction: float = 0.85
    restore_fraction: float = 0.70
    queue_wait_ms: float = 100.0
    persistence: int = 3
    idle_tick_ms: float = 10.0

    def __post_init__(self):
        if not 0 < self.restore_fraction < self.drop_fraction < 1:
            raise ValueError("Invalid hysteresis")
        if self.persistence < 1 or self.idle_tick_ms <= 0 or self.queue_wait_ms < 0:
            raise ValueError("Invalid controller settings")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Observation:
    need_blocks: int
    mandatory_need_blocks: int
    oldest_queue_wait_ms: float = 0.0
    memory_blocked_wait_ms: float = 0.0
    idle_needs_drop: bool = False


class Controller:
    def __init__(self, capacities, config=None):
        self.capacities = capacities
        self.config = config or ControllerConfig()
        self.drop_count = self.restore_count = 0
        self.last_observation = None

    def reset(self):
        self.drop_count = self.restore_count = 0
        self.last_observation = None

    def observe(self, q, obs, observation_id=None):
        c, caps = self.config, self.capacities
        soft_drop = obs.need_blocks >= c.drop_fraction * caps[q]
        queue_drop = obs.memory_blocked_wait_ms > c.queue_wait_ms
        hard_drop = obs.mandatory_need_blocks > caps[q] or obs.idle_needs_drop
        restore = (
            q > 0
            and obs.need_blocks <= c.restore_fraction * caps[q - 1]
            and obs.oldest_queue_wait_ms <= c.queue_wait_ms
            and obs.mandatory_need_blocks <= caps[q - 1]
        )
        # A timestamp's multiple callbacks cannot create extra observations.
        if observation_id is not None and observation_id != self.last_observation:
            self.drop_count = self.drop_count + 1 if soft_drop or queue_drop else 0
            self.restore_count = self.restore_count + 1 if restore and not hard_drop else 0
            self.last_observation = observation_id
        target, reason = None, None
        if q < len(caps) - 1 and (hard_drop or self.drop_count >= c.persistence):
            greater = list(range(q + 1, len(caps)))
            # Strictly below the soft boundary, matching 'reaches 85%' as a trigger.
            soft = [i for i in greater if obs.need_blocks < c.drop_fraction * caps[i]]
            hard = [i for i in greater if obs.need_blocks <= caps[i]]
            candidates = soft or hard
            if candidates:
                target = candidates[0]
                reason = "hard_drop" if hard_drop else "sustained_drop"
        elif restore and self.restore_count >= c.persistence:
            target, reason = q - 1, "sustained_restore"
        return {
            "target": target,
            "reason": reason,
            "soft_drop": soft_drop,
            "hard_drop": hard_drop,
            "restore_eligible": restore,
            "drop_count": self.drop_count,
            "restore_count": self.restore_count,
        }
