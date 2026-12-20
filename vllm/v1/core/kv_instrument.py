# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Temporary prefix-cache instrumentation (diagnostics only).

Enabled by ``VLLM_KV_INSTRUMENT_PATH``: per KV cache group it counts the
blocks freed out of the window and at request finish (hashed or not), the
cached blocks evicted and hit with the time they sat free, and at every
admission the decomposition of the prompt into the combined hit, the
full-attention group's current hit, and the full group's hit had nothing
been evicted (``ever``). Writes JSON lines; a no-op when the variable is
unset.
"""

import json
import os
import time
from collections import defaultdict

_PATH = os.environ.get("VLLM_KV_INSTRUMENT_PATH", "")
ENABLED = bool(_PATH)
_SNAP_S = float(os.environ.get("VLLM_KV_INSTRUMENT_SNAP_S", "10"))

# Age buckets (seconds) for the time a cached block sat free.
_AGE_EDGES = (1.0, 5.0, 15.0, 45.0, 120.0, 300.0)


def _bucket(age: float) -> int:
    for i, edge in enumerate(_AGE_EDGES):
        if age < edge:
            return i
    return len(_AGE_EDGES)


class _State:
    def __init__(self) -> None:
        self.fh = open(_PATH, "a", buffering=1)  # noqa: SIM115
        self.block_pool = None
        self.hash_block_size = 0
        self.groups: list[dict] = []
        self.full_gid = -1
        self.swa_gid = -1
        # block_id -> (free time, group id) for free blocks that carry a hash
        self.free_cached: dict[int, tuple[float, int]] = {}
        # raw block hashes ever inserted, per group
        self.ever: dict[int, set[bytes]] = defaultdict(set)
        self.lookups: dict[str, list] = {}
        self.last_snap = time.monotonic()
        self._reset_counters()

    def _reset_counters(self) -> None:
        z = lambda: [0] * (len(_AGE_EDGES) + 1)  # noqa: E731
        self.evict_age: dict[int, list[int]] = defaultdict(z)
        self.hit_age: dict[int, list[int]] = defaultdict(z)
        self.win_free: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        self.fin_free: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        self.cached_new: dict[int, int] = defaultdict(int)

    def write(self, rec: dict) -> None:
        rec["t"] = round(time.time(), 3)
        self.fh.write(json.dumps(rec) + "\n")


_S: _State | None = None


def _st() -> _State:
    global _S
    if _S is None:
        _S = _State()
    return _S


def init(kv_cache_config, block_pool, hash_block_size: int) -> None:
    s = _st()
    s.block_pool = block_pool
    s.hash_block_size = hash_block_size
    s.groups, s.full_gid, s.swa_gid = [], -1, -1
    for gid, g in enumerate(kv_cache_config.kv_cache_groups):
        spec = g.kv_cache_spec
        info = {
            "gid": gid,
            "spec": type(spec).__name__,
            "block_size": spec.block_size,
            "layers": len(g.layer_names),
            "sliding_window": getattr(spec, "sliding_window", None),
            "eagle": bool(getattr(g, "is_eagle_group", False)),
            "first_layer": g.layer_names[0] if g.layer_names else None,
        }
        s.groups.append(info)
        if s.full_gid < 0 and info["spec"] == "FullAttentionSpec":
            s.full_gid = gid
        if s.swa_gid < 0 and info["spec"] == "SlidingWindowSpec":
            s.swa_gid = gid
    s.write(
        {
            "ev": "init",
            "num_blocks": kv_cache_config.num_blocks,
            "hash_block_size": hash_block_size,
            "groups": s.groups,
            "full_gid": s.full_gid,
            "swa_gid": s.swa_gid,
        }
    )


def _gid_of(block) -> int:
    h = block.block_hash
    return int.from_bytes(h[-4:], "big") if h is not None else -1


def on_cache(group_id: int, raw_hash: bytes) -> None:
    s = _st()
    s.ever[group_id].add(raw_hash)
    s.cached_new[group_id] += 1


def on_free_cached(block) -> None:
    s = _st()
    s.free_cached[block.block_id] = (time.monotonic(), _gid_of(block))


def on_hit(block) -> None:
    s = _st()
    ent = s.free_cached.pop(block.block_id, None)
    if ent is not None:
        s.hit_age[ent[1]][_bucket(time.monotonic() - ent[0])] += 1


def on_evict(block) -> None:
    s = _st()
    ent = s.free_cached.pop(block.block_id, None)
    gid = _gid_of(block)
    age = time.monotonic() - ent[0] if ent is not None else -1.0
    s.evict_age[gid][_bucket(age) if age >= 0 else len(_AGE_EDGES)] += 1


def on_window_free(group_id: int, blocks) -> None:
    s = _st()
    c = s.win_free[group_id]
    for b in blocks:
        c[0 if b.block_hash is None else 1] += 1


def on_finish_free(group_id: int, blocks) -> None:
    s = _st()
    c = s.fin_free[group_id]
    for b in blocks:
        if not b.is_null:
            c[0 if b.block_hash is None else 1] += 1


def on_reset() -> None:
    s = _st()
    s.free_cached.clear()
    s.ever.clear()
    s.write({"ev": "reset"})


def on_lookup(request, hit: int, num_uncached: int) -> None:
    s = _st()
    rec = s.lookups.get(request.request_id)
    if rec is None:
        rec = s.lookups[request.request_id] = [time.time(), 0, 0, 0]
    rec[1] += 1
    rec[2] = hit
    rec[3] = hit + num_uncached


def _ever_len(block_hashes, gid: int, limit_tokens: int) -> int:
    s = _st()
    ever = s.ever.get(gid)
    if not ever:
        return 0
    hbs = s.hash_block_size
    n = min(len(block_hashes), limit_tokens // hbs)
    for i in range(n - 1, -1, -1):
        if bytes(block_hashes[i]) in ever:
            return (i + 1) * hbs
    return 0


def on_admit(request, num_hits: int) -> None:
    s = _st()
    rec = s.lookups.pop(request.request_id, None)
    first_t, n_lookups, hit, full_hit = rec if rec else (None, 0, num_hits, num_hits)
    limit = request.num_tokens - 1
    ever_full = _ever_len(request.block_hashes, s.full_gid, limit)
    ever_swa = _ever_len(request.block_hashes, s.swa_gid, limit)
    now = time.time()
    s.write(
        {
            "ev": "admit",
            "req": request.request_id,
            "num_tokens": request.num_tokens,
            "num_prompt": request.num_prompt_tokens,
            "hit": num_hits,
            "full_hit": full_hit,
            "ever_full": ever_full,
            "ever_swa": ever_swa,
            "lookups": n_lookups,
            "wait_s": round(now - request.arrival_time, 3),
            "lookup_wait_s": round(now - first_t, 3) if first_t else None,
            "preempted": request.num_preemptions,
        }
    )


def maybe_snapshot() -> None:
    s = _st()
    now = time.monotonic()
    if now - s.last_snap < _SNAP_S:
        return
    s.last_snap = now
    per_gid: dict[int, int] = defaultdict(int)
    for _, gid in s.free_cached.values():
        per_gid[gid] += 1
    bp = s.block_pool
    s.write(
        {
            "ev": "snap",
            "free_blocks": bp.get_num_free_blocks() if bp is not None else None,
            "free_cached": dict(per_gid),
            "evict_age": dict(s.evict_age),
            "hit_age": dict(s.hit_age),
            "win_free": dict(s.win_free),
            "fin_free": dict(s.fin_free),
            "cached_new": dict(s.cached_new),
            "ever_sizes": {g: len(v) for g, v in s.ever.items()},
            "pending_lookups": len(s.lookups),
        }
    )
    s._reset_counters()
