"""Static memory planner: place every activation tensor at a fixed offset in one
arena, so that tensors alive at the same time never overlap.

A tensor is alive from the step that writes it to the last step that reads it,
both included. The model input is written at step -1 (copied in before layer 0
runs). Two tensors may share bytes only if their lifetimes are disjoint.

Placement is greedy: biggest tensor first, each at the lowest aligned offset
that does not collide with an already placed tensor whose lifetime overlaps.
For a plain chain of layers this reaches the lower bound, max over layers of
(input size + output size). It is not optimal in general (the problem is
NP-hard), which is why the predicted peak is always checked against the
measured one rather than trusted.
"""

from __future__ import annotations

from dataclasses import dataclass

ALIGN = 4


@dataclass(frozen=True)
class Tensor:
    name: str
    size: int
    first: int  # step that writes it (-1 for the model input)
    last: int   # last step that reads it

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError(f"{self.name}: size must be positive, got {self.size}")
        if self.last < self.first:
            raise ValueError(f"{self.name}: last use {self.last} before first {self.first}")

    def overlaps_in_time(self, other: "Tensor") -> bool:
        return self.first <= other.last and other.first <= self.last


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def plan(tensors: list[Tensor], align: int = ALIGN) -> tuple[dict[str, int], int]:
    """Return ({name: offset}, peak bytes). Ties in size keep the input order,
    so the plan is deterministic."""
    names = [t.name for t in tensors]
    if len(set(names)) != len(names):
        raise ValueError("tensor names must be unique")
    order = sorted(range(len(tensors)), key=lambda i: -tensors[i].size)
    placed: list[tuple[Tensor, int]] = []
    offsets: dict[str, int] = {}
    for i in order:
        t = tensors[i]
        size = align_up(t.size, align)
        busy = sorted((off, off + align_up(p.size, align)) for p, off in placed if p.overlaps_in_time(t))
        offset = 0
        for start, end in busy:
            if offset + size <= start:
                break
            offset = max(offset, end)
        offsets[t.name] = offset
        placed.append((t, offset))
    peak = max(offsets[t.name] + t.size for t in tensors) if tensors else 0
    return offsets, peak


def chain_lower_bound(sizes: list[int]) -> int:
    """max(size[i] + size[i+1]): no plan of a chain can do better."""
    if len(sizes) == 1:
        return sizes[0]
    return max(a + b for a, b in zip(sizes, sizes[1:]))
