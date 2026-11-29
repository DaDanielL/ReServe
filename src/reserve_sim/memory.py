"""Request-owned KV blocks and exclusive transition backing, with explicit reader fences."""

import math
from dataclasses import dataclass

from .artifacts import require


def block_count(tokens, block_tokens=16):
    require(type(tokens) is int and tokens >= 0, "Invalid cache length")
    return (tokens + block_tokens - 1) // block_tokens


@dataclass
class Block:
    block_id: int
    owner: str | None
    readers_until_ms: float = 0.0


class MemoryLedger:
    def __init__(self, spec, scenario, q=0):
        require(scenario in spec["scenarios"], "Unknown memory scenario")
        self.spec, self.scenario, self.q = spec, scenario, q
        self.layout = spec["scenarios"][scenario]
        self.blocks = {}
        self.next_block_id = 0
        self.detached_total = 0
        self.D = 0
        self.reservation_target = None
        require(0 <= q < len(self.layout["W_bytes"]), "Invalid q")
        self.check()

    @property
    def max_q(self):
        return len(self.layout["W_bytes"]) - 1

    def capacity(self, q):
        available = (
            self.spec["B_bytes"]
            - self.spec["R_bytes"]
            - self.spec["H_bytes"]
            - self.layout["W_bytes"][q]
        )
        return max(0, available // self.spec["kv_block_bytes"])

    def charged(self, q=None, D=None, attached=None):
        q = self.q if q is None else q
        D = self.D if D is None else D
        attached = len(self.blocks) if attached is None else attached
        return (
            self.layout["W_bytes"][q]
            + attached * self.spec["kv_block_bytes"]
            + self.spec["R_bytes"]
            + self.spec["H_bytes"]
            + D
        )

    def check(self):
        require(self.D >= 0 and self.charged() <= self.spec["B_bytes"], "Memory budget violated")
        require(all(b.block_id == i for i, b in self.blocks.items()), "Block identity")
        require((self.D == 0) or self.reservation_target is not None, "Unowned destination")

    def snapshot(self, now):
        live = sum(b.owner is not None for b in self.blocks.values())
        pending = sum(b.owner is None and b.readers_until_ms > now for b in self.blocks.values())
        return {
            "q": self.q,
            "live_blocks": live,
            "empty_attached_blocks": len(self.blocks) - live,
            "reusable_empty_blocks": len(self.blocks) - live - pending,
            "pending_reader_blocks": pending,
            "attached_blocks": len(self.blocks),
            "detached_blocks_total": self.detached_total,
            "in_flight_D_bytes": self.D,
            "charged_bytes": self.charged(),
            "B_bytes": self.spec["B_bytes"],
            "budget_ok": self.charged() <= self.spec["B_bytes"],
        }

    def owned(self, request_id):
        return [b for b in self.blocks.values() if b.owner == request_id]

    def can_allocate(self, count, now):
        ready = sum(b.owner is None and b.readers_until_ms <= now for b in self.blocks.values())
        return (
            self.charged(attached=len(self.blocks) + max(0, count - ready)) <= self.spec["B_bytes"]
        )

    def allocate(self, request_id, count, now):
        require(type(count) is int and count >= 0, "Invalid block allocation")
        require(self.reservation_target is None, "Allocation forbidden during a transition")
        require(self.can_allocate(count, now), "Allocation cannot fit")
        reusable = sorted(
            (b for b in self.blocks.values() if b.owner is None and b.readers_until_ms <= now),
            key=lambda b: b.block_id,
        )
        for index in range(count):
            if index < len(reusable):
                reusable[index].owner = request_id
            else:
                b = Block(self.next_block_id, request_id)
                self.blocks[b.block_id] = b
                self.next_block_id += 1
        self.check()

    def readers(self, request_id, until):
        for b in self.owned(request_id):
            b.readers_until_ms = max(until, b.readers_until_ms)

    def release(self, request_id):
        count = 0
        for b in self.owned(request_id):
            b.owner = None
            count += 1
        self.check()
        return count

    def destination(self, target):
        require(abs(target - self.q) == 1 and 0 <= target <= self.max_q, "Nonadjacent target")
        index = target if target > self.q else self.q
        return self.layout["D_drop_bytes" if target > self.q else "D_restore_bytes"][index]

    def transition_plan(self, target, now, need_live=None):
        """Plan against both source coexistence and destination steady state."""
        require(self.reservation_target is None, "Another transition already reserved")
        D = self.destination(target)
        live = sum(b.owner is not None for b in self.blocks.values())
        need_live = live if need_live is None else max(live, need_live)
        excess = max(
            0,
            self.charged(D=D) - self.spec["B_bytes"],
            self.charged(q=target, D=0) - self.spec["B_bytes"],
        )
        detach = math.ceil(excess / self.spec["kv_block_bytes"])
        empty = [b for b in self.blocks.values() if b.owner is None]
        ready = [b for b in empty if b.readers_until_ms <= now]
        ordered = sorted(empty, key=lambda b: (b.readers_until_ms, b.block_id))
        feasible = detach <= len(empty) and need_live <= self.capacity(target)
        readers_ready = max((b.readers_until_ms for b in self.blocks.values()), default=now)
        return {
            "feasible": feasible,
            "physically_feasible_now": feasible and detach <= len(ready) and readers_ready <= now,
            "D": D,
            "detach": detach,
            "detach_ids": [b.block_id for b in ordered[:detach]],
            "readers_ready_ms": max(now, readers_ready),
            "target": target,
            "source": self.q,
        }

    def detach(self, ids, now):
        for block_id in ids:
            b = self.blocks[block_id]
            require(b.owner is None and b.readers_until_ms <= now, "Cannot detach live/pending KV")
        for block_id in ids:
            del self.blocks[block_id]
        self.detached_total += len(ids)
        self.check()

    def reserve(self, target):
        require(self.reservation_target is None, "Duplicate reservation")
        D = self.destination(target)
        require(self.charged(D=D) <= self.spec["B_bytes"], "Insufficient transition staging")
        self.reservation_target, self.D = target, D
        self.check()

    def cancel_reservation(self):
        self.reservation_target, self.D = None, 0
        self.check()

    def commit(self, target):
        require(self.reservation_target == target, "Unreserved commit")
        # Atomic exchange: destination backing becomes W; old backing and D disappear together.
        self.q, self.D, self.reservation_target = target, 0, None
        self.check()
