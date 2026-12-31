"""Centralized configuration for Ecphory long-term memory governance, recall, and extraction."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MemoryCategory = Literal["profile", "preference", "project", "fact"]

MEMORY_CATEGORY_ORDER: tuple[MemoryCategory, ...] = ("profile", "preference", "project", "fact")

MEMORY_CATEGORY_LABELS: dict[str, str] = {
    "profile": "关于我",
    "preference": "个人偏好",
    "project": "项目目标",
    "fact": "稳定事实",
}


class MemoryPolicyConfig(BaseModel):
    """Single source of truth for all long-term memory limits, budgets, and thresholds."""

    # Capacity limits (chats, notebooks, and workspace documents do NOT count toward this limit).
    max_memories_capacity: int = Field(default=200, ge=10, le=2000)
    min_capacity_limit: int = Field(default=10, ge=1)
    max_capacity_limit: int = Field(default=2000, ge=10)
    max_memory_chars: int = Field(default=150, ge=30, le=500)
    capacity_warning_ratio: float = Field(default=0.80, gt=0.1, lt=1.0)

    # Per-turn recall limits (enforced jointly on count AND token budget including wrapper overhead).
    max_recall_count: int = Field(default=6, ge=1, le=20)
    recall_token_budget_ratio: float = Field(default=0.05, gt=0.005, le=0.25)
    recall_token_absolute_max: int = Field(default=1000, ge=100, le=4000)
    max_style_preferences_per_turn: int = Field(default=3, ge=0, le=6)

    # Background extraction budget, candidate cap, debounce, and idle retry settings.
    extraction_max_candidates: int = Field(default=12, ge=1, le=40)
    extraction_token_budget_ratio: float = Field(default=0.12, gt=0.02, le=0.35)
    extraction_token_absolute_max: int = Field(default=1800, ge=300, le=6000)
    extraction_debounce_ms: int = Field(default=1200, ge=0, le=10000)
    extraction_retry_idle_ms: int = Field(default=1800, ge=100, le=15000)
    extraction_max_deferred_queue: int = Field(default=12, ge=1, le=50)

    def clamp_capacity(self, value: int) -> int:
        if value < self.min_capacity_limit or value > self.max_capacity_limit:
            raise ValueError(
                f"记忆容量上限需设置在 {self.min_capacity_limit} ~ {self.max_capacity_limit} 条之间。"
            )
        return int(value)

    def recall_token_budget(self, num_ctx: int) -> int:
        effective = max(2048, int(num_ctx))
        return min(
            self.recall_token_absolute_max,
            max(80, int(effective * self.recall_token_budget_ratio)),
        )

    def extraction_token_budget(self, num_ctx: int) -> int:
        effective = max(2048, int(num_ctx))
        return min(
            self.extraction_token_absolute_max,
            max(350, int(effective * self.extraction_token_budget_ratio)),
        )

    def evaluate_capacity(self, used_count: int, *, limit_override: int | None = None) -> dict[str, object]:
        limit = int(limit_override) if limit_override is not None else self.max_memories_capacity
        limit = max(1, limit)
        used = max(0, int(used_count))
        ratio = round(used / limit, 4)
        percent = round(ratio * 100.0, 1)
        if used >= limit:
            state = "full"
        elif ratio >= self.capacity_warning_ratio:
            state = "warning"
        else:
            state = "normal"
        return {
            "used": used,
            "limit": limit,
            "ratio": ratio,
            "percent": percent,
            "state": state,
            "over_limit": used > limit,
            "can_add": used < limit,
            "warning_threshold_ratio": self.capacity_warning_ratio,
            "warning_threshold_percent": int(round(self.capacity_warning_ratio * 100)),
            "max_memory_chars": self.max_memory_chars,
            "max_recall_count": self.max_recall_count,
            "recall_token_budget_ratio": self.recall_token_budget_ratio,
            "recall_token_absolute_max": self.recall_token_absolute_max,
            "min_capacity_limit": self.min_capacity_limit,
            "max_capacity_limit": self.max_capacity_limit,
        }


DEFAULT_MEMORY_CONFIG = MemoryPolicyConfig()
