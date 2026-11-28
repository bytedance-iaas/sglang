"""Request table and separate KV page pools used by IAAS DSV4.1 sessions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req


class ResumeUnits(msgspec.Struct, frozen=True, kw_only=True):
    unit_ids: torch.Tensor
    token_start: int
    token_boundary: int


class Dsv41CheckpointStorage:
    """Acquire restored rows through the existing pools and SWA mapping."""

    owner = "kv"
    window = "swa"

    def __init__(self, tree_cache):
        self.requests = tree_cache.req_to_token_pool
        self.allocator = tree_cache.token_to_kv_pool_allocator
        self.retained_window = tree_cache.sliding_window_size

    @classmethod
    def for_cache(cls, tree_cache):
        allocator = tree_cache.token_to_kv_pool_allocator
        # Boundary copies require fixed paged pools. Unified/page-moving and
        # ring layouts recover through token replay.
        if type(allocator) is not SWATokenToKVPoolAllocator or allocator.swa_req_ring:
            return None
        if not getattr(tree_cache, "sliding_window_size", None):
            return None
        return cls(tree_cache)

    def _pool(self, sub_pool: str):
        if sub_pool == self.owner:
            return self.allocator.full_attn_allocator
        if sub_pool == self.window:
            return self.allocator.swa_attn_allocator
        raise KeyError(sub_pool)

    def available_units(self, sub_pool: str) -> int:
        return self._pool(sub_pool).available_size()

    def take_units(self, sub_pool: str, count: int) -> torch.Tensor | None:
        return self._pool(sub_pool).alloc(count)

    def release_taken(self, sub_pool: str, units: torch.Tensor) -> None:
        self._pool(sub_pool).free(units)

    def take_rows(self, count: int) -> list[int] | None:
        return self.requests.alloc_rows(count)

    def release_rows(self, rows: list[int]) -> None:
        self.requests.free_rows(rows)

    def release_row(self, req: Req) -> None:
        self.requests.free(req)

    def bind_window(
        self, sub_pool: str, owner_ids: torch.Tensor, window_ids: torch.Tensor
    ) -> None:
        assert sub_pool == self.window
        self.allocator.set_full_to_swa_mapping(owner_ids, window_ids)

    def unbind_window(self, sub_pool: str, owner_ids: torch.Tensor) -> None:
        assert sub_pool == self.window
        self.allocator.clear_full_to_swa_mapping(owner_ids)

    def resume_units(
        self, sub_pool: str, req: Req, *, token_start: int, token_boundary: int
    ) -> ResumeUnits:
        assert sub_pool == self.window and 0 <= token_start <= token_boundary
        page_size = self.allocator.page_size
        start = max(token_start, token_boundary - self.retained_window)
        start = start // page_size * page_size
        full_ids = self.requests.req_to_token[req.kv.req_pool_idx, start:token_boundary]
        window_ids = self.allocator.translate_swa_indices_for_transfer(full_ids)
        return ResumeUnits(
            unit_ids=window_ids[::page_size] // page_size,
            token_start=start,
            token_boundary=token_boundary,
        )
