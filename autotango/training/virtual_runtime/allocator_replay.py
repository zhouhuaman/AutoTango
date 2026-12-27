"""O(N log N) Ascend NPU two-pool caching allocator replay simulator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, Union

from .contracts import Event, EventTape, MemoryReport, VirtualAllocEvent

_SPLITMIX_MASK = (1 << 64) - 1


def _align_up(nbytes: int, alignment: int) -> int:
    if nbytes <= 0:
        return 0
    return ((nbytes + alignment - 1) // alignment) * alignment


def _priority_for_addr(addr: int, size: int) -> int:
    x = ((addr * 0x9E3779B97F4A7C15) ^ (size * 0xBF58476D1CE4E5B9)) & _SPLITMIX_MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _SPLITMIX_MASK
    return ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _SPLITMIX_MASK


class _Segment:
    """Contiguous virtual HBM reservation carved from device capacity."""

    __slots__ = ("base_addr", "total_bytes", "pool_kind", "active_blocks", "head_block")

    def __init__(self, base_addr: int, total_bytes: int, pool_kind: str) -> None:
        self.base_addr = base_addr
        self.total_bytes = total_bytes
        self.pool_kind = pool_kind
        self.active_blocks = 0
        self.head_block: Optional[_Block] = None


class _Block:
    """Sub-allocation inside a _Segment with O(1) physical neighbor links."""

    __slots__ = (
        "addr",
        "size",
        "segment",
        "is_free",
        "prev_block",
        "next_block",
    )

    def __init__(self, addr: int, size: int, segment: _Segment, is_free: bool = True) -> None:
        self.addr = addr
        self.size = size
        self.segment = segment
        self.is_free = is_free
        self.prev_block: Optional[_Block] = None
        self.next_block: Optional[_Block] = None


class _TreapNode:
    """Deterministic treap node ordered by (size, addr) for O(log N) best-fit lookup."""

    __slots__ = ("key", "prio", "value", "left", "right")

    def __init__(self, key: Tuple[int, int], prio: int, value: Any) -> None:
        self.key = key
        self.prio = prio
        self.value = value
        self.left: Optional[_TreapNode] = None
        self.right: Optional[_TreapNode] = None


class _OrderedBlockIndex:
    """Deterministic O(log N) ordered tree supporting insert, delete, lower_bound, and pop_max."""

    __slots__ = ("_root", "_count")

    def __init__(self) -> None:
        self._root: Optional[_TreapNode] = None
        self._count: int = 0

    def __len__(self) -> int:
        return self._count

    def __bool__(self) -> bool:
        return self._root is not None

    @staticmethod
    def _rot_right(y: _TreapNode) -> _TreapNode:
        x = y.left
        assert x is not None
        y.left = x.right
        x.right = y
        return x

    @staticmethod
    def _rot_left(x: _TreapNode) -> _TreapNode:
        y = x.right
        assert y is not None
        x.right = y.left
        y.left = x
        return y

    def insert(self, key: Tuple[int, int], value: Any) -> None:
        prio = _priority_for_addr(key[1], key[0])

        def _ins(node: Optional[_TreapNode]) -> _TreapNode:
            if node is None:
                self._count += 1
                return _TreapNode(key, prio, value)
            if key < node.key:
                node.left = _ins(node.left)
                if node.left.prio > node.prio:
                    return self._rot_right(node)
            elif key > node.key:
                node.right = _ins(node.right)
                if node.right.prio > node.prio:
                    return self._rot_left(node)
            else:
                node.value = value
            return node

        self._root = _ins(self._root)

    def remove(self, key: Tuple[int, int]) -> bool:
        removed = False

        def _del(node: Optional[_TreapNode]) -> Optional[_TreapNode]:
            nonlocal removed
            if node is None:
                return None
            if key < node.key:
                node.left = _del(node.left)
                return node
            if key > node.key:
                node.right = _del(node.right)
                return node
            removed = True
            if node.left is None:
                return node.right
            if node.right is None:
                return node.left
            if node.left.prio > node.right.prio:
                node = self._rot_right(node)
                node.right = _del(node.right)
            else:
                node = self._rot_left(node)
                node.left = _del(node.left)
            return node

        self._root = _del(self._root)
        if removed:
            self._count -= 1
        return removed

    def lower_bound(self, min_key: Tuple[int, int]) -> Optional[Any]:
        """Return value with smallest key >= min_key in O(log N) steps."""
        cur = self._root
        best: Optional[_TreapNode] = None
        while cur is not None:
            if cur.key >= min_key:
                best = cur
                cur = cur.left
            else:
                cur = cur.right
        return best.value if best is not None else None

    def pop_max(self) -> Optional[Any]:
        """Remove and return value with largest key in O(log N) steps."""
        if self._root is None:
            return None
        cur = self._root
        while cur.right is not None:
            cur = cur.right
        max_key = cur.key
        max_val = cur.value
        self.remove(max_key)
        return max_val


@dataclass
class _LiveEntry:
    block: _Block
    refcount: int = 1


def _detect_per_alias_free_mode(events: Sequence[Event]) -> bool:
    """Detect in O(N) whether the tape emits one free per alias vs one free per storage death."""
    active_frees: Dict[int, int] = {}
    for ev in events:
        if not isinstance(ev, VirtualAllocEvent):
            continue
        key = ev.storage_id if ev.storage_id != 0 else ev.tensor_id
        if key == 0:
            continue
        if ev.kind == "alloc":
            active_frees[key] = 0
        elif ev.kind == "free":
            if key in active_frees:
                cnt = active_frees[key] + 1
                if cnt > 1:
                    return True
                active_frees[key] = cnt
    return False


class NPUCachingAllocatorReplay:
    """Ascend NPU two-pool caching allocator simulator with O(N log N) split & coalesce."""

    def __init__(
        self,
        capacity_bytes: int = 64 << 30,
        *,
        alignment_bytes: int = 512,
        small_pool_limit_bytes: int = 1 << 20,
        small_segment_bytes: int = 2 << 20,
        large_segment_bytes: int = 20 << 20,
        large_round_bytes: int = 2 << 20,
    ) -> None:
        for label, val in (
            ("capacity_bytes", capacity_bytes),
            ("alignment_bytes", alignment_bytes),
            ("small_pool_limit_bytes", small_pool_limit_bytes),
            ("small_segment_bytes", small_segment_bytes),
            ("large_segment_bytes", large_segment_bytes),
            ("large_round_bytes", large_round_bytes),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{label} must be a positive integer, got {val!r}")

        self.capacity_bytes = capacity_bytes
        self.alignment_bytes = alignment_bytes
        self.small_pool_limit_bytes = small_pool_limit_bytes
        self.small_segment_bytes = _align_up(small_segment_bytes, alignment_bytes)
        self.large_segment_bytes = _align_up(large_segment_bytes, alignment_bytes)
        self.large_round_bytes = _align_up(large_round_bytes, alignment_bytes)

    def _pool_kind(self, aligned_bytes: int) -> str:
        return "small" if aligned_bytes <= self.small_pool_limit_bytes else "large"

    def _segment_request_bytes(self, aligned_bytes: int, pool_kind: str) -> int:
        if pool_kind == "small":
            return max(self.small_segment_bytes, aligned_bytes)
        if aligned_bytes <= self.large_segment_bytes:
            return self.large_segment_bytes
        return _align_up(aligned_bytes, self.large_round_bytes)

    def replay(self, events_or_tape: Union[EventTape, Iterable[Event]]) -> MemoryReport:
        """Replay an EventTape or sequence of Events and return a dual-metric MemoryReport."""
        raw_events = (
            events_or_tape.events
            if isinstance(events_or_tape, EventTape)
            else list(events_or_tape)
        )
        per_alias_frees = _detect_per_alias_free_mode(raw_events)

        free_trees: Dict[str, _OrderedBlockIndex] = {
            "small": _OrderedBlockIndex(),
            "large": _OrderedBlockIndex(),
        }
        idle_segments = _OrderedBlockIndex()
        live_by_storage: Dict[int, _LiveEntry] = {}

        next_virtual_addr = self.alignment_bytes
        current_allocated = 0
        current_reserved = 0
        peak_allocated = 0
        peak_reserved = 0
        oom = False
        phase_peaks: Dict[str, int] = {}

        def _record_phase(phase: str) -> None:
            if not phase:
                return
            prev = phase_peaks.get(phase, 0)
            if current_allocated > prev:
                phase_peaks[phase] = current_allocated

        def _update_idle_segment_state(seg: _Segment) -> None:
            head = seg.head_block
            key = (seg.total_bytes, seg.base_addr)
            if (
                seg.active_blocks == 0
                and head is not None
                and head.is_free
                and head.next_block is None
                and head.size == seg.total_bytes
            ):
                idle_segments.insert(key, seg)
            else:
                idle_segments.remove(key)

        def _release_cached_segments_until_fits(required_bytes: int) -> None:
            nonlocal current_reserved
            while current_reserved + required_bytes > self.capacity_bytes and idle_segments:
                seg = idle_segments.pop_max()
                if seg is None:
                    break
                head = seg.head_block
                if head is not None and head.is_free:
                    free_trees[seg.pool_kind].remove((head.size, head.addr))
                current_reserved -= seg.total_bytes

        def _allocate_block(aligned_bytes: int) -> _Block:
            nonlocal next_virtual_addr, current_reserved, peak_reserved, oom
            pool_kind = self._pool_kind(aligned_bytes)
            tree = free_trees[pool_kind]
            candidate: Optional[_Block] = tree.lower_bound((aligned_bytes, -1))

            if candidate is not None:
                tree.remove((candidate.size, candidate.addr))
                seg = candidate.segment
                if seg.active_blocks == 0:
                    idle_segments.remove((seg.total_bytes, seg.base_addr))
            else:
                seg_bytes = self._segment_request_bytes(aligned_bytes, pool_kind)
                if current_reserved + seg_bytes > self.capacity_bytes:
                    _release_cached_segments_until_fits(seg_bytes)
                if current_reserved + seg_bytes > self.capacity_bytes:
                    # Try exact-size segment fallback before declaring device HBM exhaustion.
                    if current_reserved + aligned_bytes <= self.capacity_bytes:
                        seg_bytes = aligned_bytes
                    else:
                        oom = True
                seg = _Segment(next_virtual_addr, seg_bytes, pool_kind)
                next_virtual_addr += seg_bytes + self.alignment_bytes
                candidate = _Block(seg.base_addr, seg_bytes, seg, is_free=True)
                seg.head_block = candidate
                current_reserved += seg_bytes
                if current_reserved > peak_reserved:
                    peak_reserved = current_reserved

            remainder = candidate.size - aligned_bytes
            if remainder >= self.alignment_bytes:
                tail = _Block(candidate.addr + aligned_bytes, remainder, candidate.segment, is_free=True)
                tail.prev_block = candidate
                tail.next_block = candidate.next_block
                if candidate.next_block is not None:
                    candidate.next_block.prev_block = tail
                candidate.next_block = tail
                candidate.size = aligned_bytes
                tree.insert((tail.size, tail.addr), tail)

            candidate.is_free = False
            candidate.segment.active_blocks += 1
            return candidate

        def _free_block(block: _Block) -> None:
            seg = block.segment
            tree = free_trees[seg.pool_kind]
            seg.active_blocks -= 1

            prev_b = block.prev_block
            if prev_b is not None and prev_b.is_free:
                tree.remove((prev_b.size, prev_b.addr))
                prev_b.size += block.size
                prev_b.next_block = block.next_block
                if block.next_block is not None:
                    block.next_block.prev_block = prev_b
                block = prev_b

            next_b = block.next_block
            if next_b is not None and next_b.is_free:
                tree.remove((next_b.size, next_b.addr))
                block.size += next_b.size
                block.next_block = next_b.next_block
                if next_b.next_block is not None:
                    next_b.next_block.prev_block = block

            block.is_free = True
            tree.insert((block.size, block.addr), block)
            _update_idle_segment_state(seg)

        for ev in raw_events:
            _record_phase(ev.phase)
            if not isinstance(ev, VirtualAllocEvent):
                continue

            key = ev.storage_id if ev.storage_id != 0 else ev.tensor_id
            if ev.kind == "alloc":
                aligned = _align_up(ev.nbytes, self.alignment_bytes)
                if aligned <= 0 or key == 0:
                    continue
                existing = live_by_storage.get(key)
                if existing is not None:
                    if per_alias_frees:
                        existing.refcount += 1
                    continue
                blk = _allocate_block(aligned)
                live_by_storage[key] = _LiveEntry(block=blk, refcount=1)
                current_allocated += blk.size
                if current_allocated > peak_allocated:
                    peak_allocated = current_allocated
                if current_allocated > self.capacity_bytes:
                    oom = True
                _record_phase(ev.phase)

            elif ev.kind == "view":
                if key != 0 and per_alias_frees:
                    existing = live_by_storage.get(key)
                    if existing is not None:
                        existing.refcount += 1

            elif ev.kind == "free":
                if key == 0:
                    continue
                existing = live_by_storage.get(key)
                if existing is None:
                    continue
                if per_alias_frees and existing.refcount > 1:
                    existing.refcount -= 1
                    continue
                del live_by_storage[key]
                current_allocated -= existing.block.size
                _free_block(existing.block)
                _record_phase(ev.phase)

        if peak_reserved > 0:
            frag = max(0.0, min(1.0, float(peak_reserved - peak_allocated) / float(peak_reserved)))
        else:
            frag = 0.0

        return MemoryReport(
            peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved,
            fragmentation_ratio=frag,
            oom=oom,
            phase_peaks=phase_peaks,
        )
