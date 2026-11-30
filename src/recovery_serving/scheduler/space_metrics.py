"""Space usage and restoration pressure derived from the precision event log."""

MIB = 2**20
SAMPLE_BOUNDARIES = {
    "controller_observation",
    "transition_requested",
    "assignment_committed_old_backing_released",
    "run_finished",
}


def restore_deficit(memory, events, burst_end_ms):
    """Return peak blocks and block-seconds after the burst, or nulls without a sample."""
    if burst_end_ms is None:
        return None, None

    block_bytes = memory.spec["kv_block_bytes"]
    budget = memory.spec["B_bytes"]
    limits = {}
    for q in range(1, memory.max_q + 1):
        staging = memory.layout["D_restore_bytes"][q]
        copy_room = (budget - memory.charged(q=q, D=staging, attached=0)) // block_bytes
        limits[q] = min(memory.capacity(q - 1), copy_room)

    peak, area, previous = None, 0.0, None
    for event in events:
        name = event["event"]
        if name not in SAMPLE_BOUNDARIES:
            continue
        now = event["time_ms"]
        if previous is not None:
            at, blocks = previous
            seconds = (now - max(at, burst_end_ms)) / 1000
            if seconds > 0:
                area += blocks * seconds
                peak = blocks if peak is None else max(peak, blocks)
        previous = None
        q = event["q"]
        if name == "controller_observation" and q > 0:
            mandatory = event["mandatory_need_blocks"] + event["pending_reader_blocks"]
            blocks = max(0, mandatory - limits[q])
            previous = now, blocks
            if now >= burst_end_ms:
                peak = blocks if peak is None else max(peak, blocks)
    return peak, None if peak is None else area


def summarize_space(memory, events, burst_end_ms):
    """Count live occupancy, modeled backing, and volume returned for restoration."""
    mib_per_block = memory.spec["kv_block_bytes"] / MIB
    fp16_capacity = memory.capacity(0)
    peak_capacity = max(memory.capacity(q) for q in {event["q"] for event in events})
    peak_live = max(event["live_blocks"] for event in events)
    peak_charged = max(event["charged_bytes"] for event in events)
    peak_gap, gap_area = restore_deficit(memory, events, burst_end_ms)

    released, reclaimed, restoring = 0, 0, False
    for event in events:
        name = event["event"]
        if name == "request_completed":
            released += event["released_blocks"]
        elif name == "transition_requested":
            restoring = event["target_q"] < event["source_q"]
        elif name == "empty_backing_detached" and restoring:
            reclaimed += event["detached_blocks"]

    return {
        "peak_live_kv_mib": peak_live * mib_per_block,
        "peak_modeled_charge_mib": peak_charged / MIB,
        "minimum_modeled_headroom_mib": (memory.spec["B_bytes"] - peak_charged) / MIB,
        "peak_attached_kv_mib": max(event["attached_blocks"] for event in events) * mib_per_block,
        "peak_staging_mib": max(event["in_flight_D_bytes"] for event in events) / MIB,
        "peak_added_kv_capacity_mib": (peak_capacity - fp16_capacity) * mib_per_block,
        "peak_live_kv_above_fp16_mib": max(0, peak_live - fp16_capacity) * mib_per_block,
        "released_kv_mib": released * mib_per_block,
        "detached_for_restore_mib": reclaimed * mib_per_block,
        "post_burst_peak_restore_deficit_mib": None
        if peak_gap is None
        else peak_gap * mib_per_block,
        "post_burst_restore_deficit_mib_s": None if gap_area is None else gap_area * mib_per_block,
    }
