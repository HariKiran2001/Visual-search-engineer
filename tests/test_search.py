from visual_search_engine.catalog import CatalogItem
from visual_search_engine.ranking import reciprocal_rank_fusion


def test_reciprocal_rank_fusion_deduplicates_and_ranks() -> None:
    shirt = CatalogItem(image_id="shirt", image_path="shirt.jpg")
    jacket = CatalogItem(image_id="jacket", image_path="jacket.jpg")

    results = reciprocal_rank_fusion(
        [
            [(shirt, 0.9), (jacket, 0.8)],
            [(shirt, 0.7)],
        ],
        top_k=2,
    )

    assert [item.image_id for item, _score in results] == ["shirt", "jacket"]
