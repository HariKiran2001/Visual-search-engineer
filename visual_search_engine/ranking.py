from __future__ import annotations

from visual_search_engine.catalog import CatalogItem


def reciprocal_rank_fusion(
    result_groups: list[list[tuple[CatalogItem, float]]],
    top_k: int,
) -> list[tuple[CatalogItem, float]]:
    fused: dict[str, tuple[CatalogItem, float]] = {}
    for group in result_groups:
        for rank, (item, _score) in enumerate(group, start=1):
            prior = fused.get(item.image_id, (item, 0.0))[1]
            fused[item.image_id] = (item, prior + 1.0 / (60 + rank))
    return sorted(fused.values(), key=lambda pair: pair[1], reverse=True)[:top_k]
