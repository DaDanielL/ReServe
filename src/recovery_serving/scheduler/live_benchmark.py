"""Wall-clock iteration admission and measurement on one actual model."""

import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field

from ..metrics import percentile, recovery_episodes
from ..precision import PrecisionMode, RestoreStep, profile_name
from .admission import AdmissionState, OnlineRequest, RecoveryAwareScheduler, blocks
from .live_data import Encoded


@dataclass
class Job:
    prompt: Encoded
    arrival: float
    deadline: float
    cache: object = None
    tokens: list = field(default_factory=list)
    admitted: float | None = None
    started: float | None = None
    first: float | None = None
    last: float | None = None
    low_tokens: int = 0
    max_gap: float = 0.0

    @property
    def key(self):
        return self.prompt.source.source_id

    @property
    def cached_tokens(self):
        return len(self.prompt.tokens) + len(self.tokens) - 1 if self.tokens else 0

    def view(self, block_size):
        n = len(self.prompt.tokens)
        emitted = len(self.tokens)
        return OnlineRequest(
            self.key,
            self.arrival,
            self.deadline,
            n,
            emitted,
            blocks(self.cached_tokens, block_size),
        )

    def row(self, engine):
        n = len(self.tokens)
        eos = self.tokens[-1] in engine.eos
        return {
            "source_id": self.key,
            "prompt_group": self.prompt.group,
            "arrival_s": self.arrival,
            "deadline_s": self.deadline,
            "admitted_s": self.admitted,
            "started_s": self.started,
            "admission_wait_s": self.admitted - self.arrival if self.admitted is not None else None,
            "dispatch_wait_s": self.started - self.admitted if self.admitted is not None else None,
            "first_token_s": self.first,
            "finished_s": self.last,
            "queue_s": self.started - self.arrival,
            "ttft_s": self.first - self.arrival,
            "tpot_s": (self.last - self.first) / (n - 1) if n > 1 else None,
            "max_intertoken_gap_s": self.max_gap if n > 1 else None,
            "e2e_s": self.last - self.arrival,
            "input_tokens": len(self.prompt.tokens),
            "generated_tokens": n,
            "low_tokens": self.low_tokens,
            "token_ids": self.tokens,
            "status": "eos" if eos else "length_cap",
            "deadline_met": eos and self.last <= self.deadline,
        }


def forward_group(engine, group, clock):
    ids = [job.tokens[-1:] if job.tokens else job.prompt.tokens for job in group]
    caches = [job.cache for job in group]
    start = clock()
    tokens, past = engine.step(ids, caches)
    end = clock()
    for job, token, cache in zip(group, tokens, past):
        if job.first is None:
            job.started = start
            job.first = end
        else:
            job.max_gap = max(job.max_gap, end - job.last)
        job.tokens.append(token)
        job.cache = cache
        job.last = end
        job.low_tokens += int(engine.mode == PrecisionMode.LOW)


def warmup(engine, prompt):
    """Exercise both forward paths. Keep a measured decode fallback for one-token cohorts."""
    first, cache = engine.step([prompt.tokens], [None])
    start = time.perf_counter()
    engine.step([[first[0]]], cache)
    return time.perf_counter() - start


def profile_prompts(engine, prompts, limit):
    rows = []
    for prompt in prompts:
        job = Job(prompt, 0.0, 0.0)
        start = time.perf_counter()
        while len(job.tokens) < limit:
            forward_group(engine, [job], lambda: time.perf_counter() - start)
            if job.tokens[-1] in engine.eos:
                break
        row = job.row(engine)
        rows.append(
            {
                k: row[k]
                for k in (
                    "source_id",
                    "prompt_group",
                    "input_tokens",
                    "generated_tokens",
                    "ttft_s",
                    "tpot_s",
                    "e2e_s",
                    "status",
                    "token_ids",
                )
            }
        )
    return rows


def run_policy(engine, prompts, online, profiles, device_mode, policy, opts, bursts, emit):
    """Inputs in online have public IDs, prompt length, arrivals and frozen deadlines only."""
    mode = PrecisionMode.LOW if device_mode == "low" else PrecisionMode.HIGH
    engine.set_mode(mode)
    jobs = [Job(p, r.arrival_s, r.deadline_s) for p, r in zip(prompts, online)]
    block = 16
    high = opts.high_kv_tokens // block
    capacities = [high]
    freed_bytes = 0
    for saved in engine.layer_savings:
        freed_bytes += saved
        capacities.append(high + freed_bytes // (block * engine.kv_bytes_per_token))
    low = capacities[-1]
    count = len(engine.layer_names)
    if high <= 0 or any(
        blocks(len(j.prompt.tokens) + opts.max_new_tokens, block) > high for j in jobs
    ):
        raise ValueError("high-kv-tokens must fit the largest retained prompt plus its output cap")
    if engine.device.type == "cuda":
        import torch

        torch.cuda.reset_peak_memory_stats(engine.device)
    scheduler = RecoveryAwareScheduler(profiles["high"].predictor, opts.lookahead, opts.max_wait)
    waiting, active = {}, {}
    transitions, completed, decision_times = [], [], []
    switch_times = []
    forecast_deferrals = set()
    peak_live_kv = 0
    next_job = 0
    intent = False
    restores = [
        RestoreStep(name, after, before, after - before + opts.staging_blocks)
        for name, before, after in zip(engine.layer_names, capacities, capacities[1:])
    ]
    start = time.perf_counter()

    def clock():
        return time.perf_counter() - start

    def event(name, **kw):
        t = clock()
        emit({"event": name, "time_s": t, "mode": engine.mode.value, **kw})
        if name in {"low_active", "restore_requested", "high_ready"}:
            transitions.append((t, name))

    def switch(target):
        source = engine.level
        layer = engine.layer_names[min(source, target)]
        before = clock()
        event(
            "switch_started",
            layer=layer,
            source_q=source,
            target_q=target,
            to="low" if target > source else "high",
            capacity_blocks=capacities[source],
            **engine.device_memory(),
        )
        engine.set_level(target)
        duration = clock() - before
        switch_times.append(duration)
        event(
            "layer_committed",
            layer=layer,
            source_q=source,
            target_q=target,
            capacity_blocks=capacities[target],
            transfer_s=duration,
            **engine.device_memory(),
        )
        if target == 0 or source == 0:
            event("high_ready" if target == 0 else "low_active", transfer_s=duration)

    event(
        "initial_mode",
        high_blocks=high,
        low_blocks=low,
        q=engine.level,
        capacities_blocks=capacities,
        **engine.device_memory(),
    )
    while next_job < len(jobs) or waiting or active:
        now = clock()
        while next_job < len(jobs) and jobs[next_job].arrival <= now:
            j = jobs[next_job]
            waiting[j.key] = j
            next_job += 1
        running = [j.view(block) for j in active.values()]
        next_live = sum(blocks(r.input_tokens + r.generated, block) for r in running)
        q = engine.level
        capacity = capacities[q]
        restore = restores[q - 1] if device_mode == "dynamic" and q else None
        if device_mode == "dynamic":
            if q < count and (len(waiting) >= opts.down_queue or next_live > capacity):
                switch(q + 1)
                intent = False
                continue
            if restore is not None:
                wants_high = len(waiting) <= opts.up_queue
                if wants_high and not intent:
                    event("restore_requested", layer=restore.target)
                intent = wants_high
                if intent and next_live <= restore.live_limit_blocks:
                    switch(q - 1)
                    intent = False
                    continue
        if not waiting and not active:
            if next_job < len(jobs):
                time.sleep(max(0, jobs[next_job].arrival - clock()))
            continue
        profile = profiles[profile_name(q, count)]
        bound = high if device_mode == "high" else low
        reserved = sum(blocks(r.input_tokens + opts.max_new_tokens, block) for r in running)
        state = AdmissionState(
            clock(),
            engine.mode,
            intent,
            opts.batch_size - len(active),
            opts.batch_size * opts.max_prompt_tokens,
            capacity - next_live,
            bound - reserved,
            restores[0].live_limit_blocks,
            block,
            opts.max_new_tokens,
            profile.decode_step_s or 0.0,
            next_restore=restore,
            hold_low_precision=restore is not None and len(waiting) >= opts.down_queue,
        )
        decision_start = time.perf_counter_ns()
        decision = scheduler.plan(
            [j.view(block) for j in waiting.values()],
            running,
            state,
            profile.service,
            policy,
        )
        decision_times.append(time.perf_counter_ns() - decision_start)
        forecast_deferrals.update(decision.forecast_deferred)
        admit = decision.admitted
        admitted_at = clock()
        if waiting:
            event(
                "admission_decision",
                restore_target=state.next_restore.target if state.next_restore else None,
                hold_low_precision=state.hold_low_precision,
                **asdict(decision),
            )
        for key in admit:
            job = waiting.pop(key)
            job.admitted = admitted_at
            active[key] = job
        if not active:
            raise RuntimeError("No admissible work on an empty device")
        # Equal-length forwards use real tensor batching with unpadded KV. Other groups
        # run sequentially. Give already-streaming requests their decode step first.
        groups = defaultdict(list)
        for j in active.values():
            n = len(j.prompt.tokens)
            group_key = (0, n + len(j.tokens) - 1) if j.tokens else (1, n)
            groups[group_key].append(j)
        step_kv = sum(len(j.prompt.tokens) + len(j.tokens) for j in active.values())
        live_kv = sum(j.cached_tokens for j in active.values())
        for _, group in sorted(groups.items()):
            live_kv += sum(1 if j.tokens else len(j.prompt.tokens) for j in group)
            forward_group(engine, group, clock)
            peak_live_kv = max(peak_live_kv, live_kv)
            for j in group:
                if j.tokens[-1] in engine.eos or len(j.tokens) == opts.max_new_tokens:
                    completed.append(j.row(engine))
                    live_kv -= j.cached_tokens
                    j.cache = None
                    del active[j.key]
        event(
            "iteration",
            q=q,
            capacity_blocks=capacity,
            admitted=admit,
            waiting=len(waiting),
            running=len(active),
            forward_batches=[len(g) for _, g in sorted(groups.items())],
            kv_tokens_before_release=step_kv,
            kv_tokens=live_kv,
            **engine.device_memory(),
        )
    while device_mode == "dynamic" and engine.level:
        if not intent:
            event("restore_requested", layer=restores[engine.level - 1].target)
        switch(engine.level - 1)
        intent = False
    elapsed = clock()
    by_source = {r["source_id"]: r for r in completed}
    rows = [by_source[j.key] for j in jobs]
    ontime = sum(r["deadline_met"] for r in rows)
    horizon = max(r.deadline_s for r in online)
    generated = sum(r["generated_tokens"] for r in rows)
    low_tokens = sum(r["low_tokens"] for r in rows)
    summary = {
        "requests": len(rows),
        "natural_eos": sum(r["status"] == "eos" for r in rows),
        "length_capped": sum(r["status"] == "length_cap" for r in rows),
        "deadline_met": ontime,
        "deadline_attainment": ontime / len(rows),
        "deadline_goodput_rps": ontime / horizon,
        "common_deadline_window_s": horizon,
        "elapsed_through_drain_s": elapsed,
        "generated_tokens": generated,
        "generated_tokens_per_s": generated / elapsed,
        "p95_ttft_s": percentile([r["ttft_s"] for r in rows], 0.95),
        "p95_tpot_s": percentile([r["tpot_s"] for r in rows if r["tpot_s"] is not None], 0.95),
        "p95_admission_wait_s": percentile([r["admission_wait_s"] for r in rows], 0.95),
        "p95_dispatch_wait_s": percentile([r["dispatch_wait_s"] for r in rows], 0.95),
        "p95_queue_s": percentile([r["queue_s"] for r in rows], 0.95),
        "p95_e2e_natural_s": percentile([r["e2e_s"] for r in rows if r["status"] == "eos"], 0.95),
        "decision_p95_us": percentile(decision_times, 0.95) / 1000,
        "low_tokens": low_tokens,
        "quantized_token_fraction": low_tokens / generated,
        "low_switches": sum(name == "low_active" for _, name in transitions),
        "layer_commits": len(switch_times),
        "switch_elapsed_s": sum(switch_times),
        "forecast_deferred_requests": len(forecast_deferrals),
        "peak_live_kv_tokens": peak_live_kv,
        "peak_live_kv_bytes": peak_live_kv * engine.kv_bytes_per_token,
        "fp16_logical_kv_capacity_tokens": high * block,
        "peak_live_kv_above_fp16_tokens": max(0, peak_live_kv - high * block),
        "burst_recovery": recovery_episodes(
            bursts, transitions, elapsed, 0.0, device_mode == "dynamic"
        ),
        **engine.device_memory(),
    }
    return rows, summary
