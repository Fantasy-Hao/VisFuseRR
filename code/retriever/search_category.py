"""Search shared category weights and individual query weights on the same grid."""

from ast import literal_eval
from collections import defaultdict

import numpy as np

from .fusion import IMAGE_WEIGHT, fuse
from .search import rank


CATEGORY_FIELDS = {"mmdocir": "content_type", "docscope": "group", "longdocurl": "answer_format"}


def answer_category(query, dataset_name):
    value = query.get(CATEGORY_FIELDS[dataset_name])
    if dataset_name == "mmdocir" and isinstance(value, str) and value.startswith("["):
        try:
            value = literal_eval(value)
        except (ValueError, SyntaxError):
            return None
    if isinstance(value, (list, tuple)):
        value = next(iter(value), None)
    if isinstance(value, str):
        return value.strip() or None
    return None


def search_weights(scored, dataset_name, alpha_grid, objective_k):
    categories = []
    rows_by_category = defaultdict(list)
    recalls = np.empty((len(scored), len(alpha_grid)))
    for i, (query, page_ids, _, _, text, image) in enumerate(scored):
        category = answer_category(query, dataset_name)
        categories.append(category)
        if category is not None:
            rows_by_category[category].append(i)
        relevant = np.isin(page_ids, query["gt_pages"])
        for j, alpha in enumerate(alpha_grid):
            order = rank(fuse(text, image, alpha), page_ids, objective_k)
            recalls[i, j] = np.count_nonzero(relevant[order]) / len(query["gt_pages"])

    def best_weight(rows):
        averages = rows.mean(axis=0)
        # The grid is ordered by the preferred tie-break before fitting.
        column = np.flatnonzero(np.isclose(averages, averages.max(), rtol=0, atol=1e-12))[0]
        return {"alpha": alpha_grid[column], "n": len(rows), f"Recall@{objective_k}": float(averages[column])}

    category_summary = {category: best_weight(recalls[rows]) for category, rows in sorted(rows_by_category.items())}
    category_weights = {
        row[0]["qid"]: {
            "alpha": category_summary[category]["alpha"] if category is not None else IMAGE_WEIGHT,
            "answer_category": category,
            "weight_source": "category" if category is not None else "fixed",
        }
        for row, category in zip(scored, categories, strict=True)
    }
    query_weights = {
        row[0]["qid"]: {"alpha": alpha_grid[column]}
        for row, column in zip(scored, recalls.argmax(axis=1), strict=True)
    }
    return {"category_search": category_weights, "query_search": query_weights}, {
        "category_field": CATEGORY_FIELDS[dataset_name], "uses_gold_category": True,
        "validation": "in_sample", "missing_category_alpha": IMAGE_WEIGHT,
        "category_weights": category_summary, "missing_category_queries": categories.count(None),
    }
