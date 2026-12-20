# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A hybrid (full + sliding-window) request keeps the sliding window before its
prompt's end cached for as long as its full-attention prefix: the window is held
while the request decodes past it, and the request's blocks are freed tail
first across groups, so a later turn of the same conversation still hits."""

import pytest
import torch

import vllm.v1.core.kv_cache_coordinator as coordinator_mod
import vllm.v1.core.single_type_kv_cache_manager as stm_mod
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)

from .test_prefix_caching import make_request

pytestmark = pytest.mark.cpu_test

SWA_BLOCK = 8
FULL_BLOCK = 16
WINDOW = 16


@pytest.fixture(autouse=True)
def _hash():
    init_none_hash(sha256)


@pytest.fixture(params=[True, False], ids=["retain", "legacy"])
def retain(request, monkeypatch):
    monkeypatch.setattr(stm_mod, "_SWA_TAIL_RETENTION", request.param)
    monkeypatch.setattr(coordinator_mod, "_SWA_TAIL_RETENTION", request.param)
    return request.param


def _manager(num_blocks: int, use_eagle: bool = False) -> KVCacheManager:
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["full"],
                FullAttentionSpec(
                    block_size=FULL_BLOCK,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            KVCacheGroupSpec(
                ["swa0"],
                SlidingWindowSpec(
                    block_size=SWA_BLOCK,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=WINDOW,
                ),
            ),
            KVCacheGroupSpec(
                ["swa1"],
                SlidingWindowSpec(
                    block_size=SWA_BLOCK,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=WINDOW,
                ),
            ),
        ],
        prefix_cache_retention_interval=0,
    )
    return KVCacheManager(
        config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=SWA_BLOCK,
        scheduler_block_size=FULL_BLOCK,
        use_eagle=use_eagle,
    )


def _run(manager: KVCacheManager, req, num_output: int) -> None:
    """Prefill ``req`` in one chunk, then decode ``num_output`` tokens."""
    blocks, hit, _ = manager.get_computed_blocks(req)
    assert manager.allocate_slots(req, req.num_tokens - hit, hit, blocks) is not None
    req.num_computed_tokens = req.num_tokens
    for t in range(num_output):
        req.append_output_token_ids([1000 + t])
        assert manager.allocate_slots(req, 1) is not None
        req.num_computed_tokens += 1


def _prompt(n: int, seed: int = 0) -> list[int]:
    return [seed * 10000 + i for i in range(n)]


def _cached_swa_tail_ids(manager: KVCacheManager, req) -> set[int]:
    ids = set()
    for gid in (1, 2):
        for h in req.block_hashes:
            blks = manager.block_pool.get_cached_block(h, [gid])
            if blks:
                ids.add(blks[0].block_id)
    return ids


def test_prompt_end_window_held_while_decoding(retain):
    manager = _manager(num_blocks=200)
    req = make_request("0", _prompt(100), SWA_BLOCK, sha256)
    _run(manager, req, num_output=40)
    tail = _cached_swa_tail_ids(manager, req)
    assert tail, "the window before the prompt's end must be cached"
    pool = manager.block_pool
    held = [pool.blocks[i].ref_cnt == 1 for i in tail]
    # The decode moved the window past the prompt's end: legacy frees the
    # cached tail into the LRU queue, retention holds it until the free.
    assert all(held) if retain else not any(held)
    manager.free(req)
    assert all(pool.blocks[i].ref_cnt == 0 for i in tail)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


def test_free_order_is_tail_first_across_groups(retain):
    manager = _manager(num_blocks=200)
    req = make_request("0", _prompt(100), SWA_BLOCK, sha256)
    _run(manager, req, num_output=40)
    full_table = manager.coordinator.single_type_managers[0].req_to_blocks[
        req.request_id
    ]
    full_ids = [b.block_id for b in full_table]
    full_cached = [b.block_id for b in full_table if b.block_hash is not None]
    tail = _cached_swa_tail_ids(manager, req)
    manager.free(req)
    order = [b.block_id for b in manager.block_pool.free_block_queue.get_all_free_blocks()]
    pos = {bid: i for i, bid in enumerate(order)}
    # Full blocks past the prompt's end (the decode) go before the window that
    # resumes the prompt, the full prefix under it after it.
    past_end = [full_ids[i] for i in range(100 // FULL_BLOCK, len(full_ids))]
    under = [full_ids[i] for i in range(100 // FULL_BLOCK - 1)]
    if retain:
        assert max(pos[b] for b in past_end) < min(pos[b] for b in tail)
        assert max(pos[b] for b in tail) < min(pos[b] for b in under)
    else:
        # Legacy: the tail was freed while decoding, ahead of every cached
        # full block.
        assert max(pos[b] for b in tail) < min(pos[b] for b in full_cached)


def test_next_turn_hits_after_pool_pressure(retain):
    """A conversation's next turn hits its previous prompt's end although
    another request's prefill evicted part of the cache meanwhile."""
    manager = _manager(num_blocks=64)
    turn0 = _prompt(100)
    req0 = make_request("0", turn0, SWA_BLOCK, sha256)
    _run(manager, req0, num_output=40)
    output = list(req0.output_token_ids)
    manager.free(req0)

    # An unrelated request whose blocks force evictions of cached blocks.
    # It leaves 2 of the 12 cached blocks to evict: the first two in the LRU.
    other = make_request("1", _prompt(168, seed=1), SWA_BLOCK, sha256)
    _run(manager, other, num_output=0)

    req2 = make_request("2", turn0 + output + _prompt(20, seed=2), SWA_BLOCK, sha256)
    _, hit, _ = manager.get_computed_blocks(req2)
    manager.free(other)
    if retain:
        # Hit at the last aligned boundary before the previous prompt's end.
        assert hit == (100 - 1) // FULL_BLOCK * FULL_BLOCK
    else:
        assert hit < (100 - 1) // FULL_BLOCK * FULL_BLOCK


def test_preempted_request_releases_held_blocks(retain):
    manager = _manager(num_blocks=200)
    req = make_request("0", _prompt(100), SWA_BLOCK, sha256)
    _run(manager, req, num_output=40)
    pool = manager.block_pool
    pops = manager.pop_blocks_for_free(req)
    # Every block the request holds is returned exactly once.
    assert len({b.block_id for b in pops}) == len(pops)
    pool.free_blocks(reversed(pops))
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1
    stm = manager.coordinator.single_type_managers[1]
    assert req.request_id not in stm._held_tail_blocks


@pytest.mark.parametrize("use_eagle", [False, True])
def test_identical_outputs_of_hit_lengths_without_pressure(retain, use_eagle):
    """Without pool pressure retention changes no hit: both orders keep
    everything cached."""
    manager = _manager(num_blocks=400, use_eagle=use_eagle)
    req0 = make_request("0", _prompt(100), SWA_BLOCK, sha256)
    _run(manager, req0, num_output=40)
    output = list(req0.output_token_ids)
    manager.free(req0)
    req1 = make_request("1", _prompt(100) + output + [7] * 5, SWA_BLOCK, sha256)
    _, hit, _ = manager.get_computed_blocks(req1)
    boundary = (100 - 1) // FULL_BLOCK * FULL_BLOCK
    assert hit >= boundary - (FULL_BLOCK if use_eagle else 0)
