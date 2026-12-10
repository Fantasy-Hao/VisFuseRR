"""ms-swift GRPO reward for a complete ranking and grounded evidence boxes."""

import json
import math
from statistics import mean

from common.pages import is_normalized_box
from reranker.metrics import best_overlap
from reranker.prompts import (
    FORMAT_VERSION, complete_message, parse_sections, parse_think_answer, validate_student_output,
)


def listwise_reward(completion, solution):
    try:
        truth = json.loads(solution) if isinstance(solution, str) else solution
        if not isinstance(truth, dict):
            return 0.0
        grades, gold_boxes = truth.get("grades"), truth.get("boxes", {})
        if (not isinstance(grades, list) or not grades or any(type(grade) is not int or grade not in (0, 1, 2)
                                                               for grade in grades)
                or not isinstance(gold_boxes, dict)):
            return 0.0
        version = truth.get("format_version")
        legacy = version != FORMAT_VERSION
        sections = (
            parse_think_answer(complete_message(completion), allow_legacy=legacy)
            if version in (4, FORMAT_VERSION) else parse_sections(completion, allow_legacy=True)
        )
        boxes_by_id = validate_student_output(
            sections, len(grades), legacy=legacy,
            require_analysis=("analysis" in sections or version in (2, 3, FORMAT_VERSION)),
        )
        annotated = {}
        for candidate, boxes in gold_boxes.items():
            candidate = int(candidate)
            if candidate < 1 or candidate > len(grades) or not isinstance(boxes, list):
                return 0.0
            if not all(map(is_normalized_box, boxes)) or len({tuple(box) for box in boxes}) != len(boxes):
                return 0.0
            if boxes:
                annotated[candidate] = boxes
        if any(grades[candidate - 1] == 0 for candidate in annotated):
            return 0.0
    except (KeyError, TypeError, ValueError, OverflowError):
        return 0.0

    def dcg(scores):
        return sum((2 ** grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(scores))

    ideal = dcg(sorted(grades, reverse=True))
    ranking = sections["ranking"]
    ranking_score = dcg(grades[uid - 1] for uid in ranking) / ideal if ideal else 0.0
    localization = []
    for candidate in sorted(annotated.keys() | boxes_by_id.keys()):
        gold, guess = annotated.get(candidate, []), boxes_by_id.get(candidate, [])
        if candidate not in annotated:
            if grades[candidate - 1] == 0:
                localization.extend([0.0] * len(guess))
        elif not gold or not guess:
            localization.extend([0.0] * max(len(gold), len(guess), 1))
        else:
            precision = [best_overlap([box], gold)[0] for box in guess]
            recall = [best_overlap([box], guess)[0] for box in gold]
            localization.extend((*precision, *recall))
    localization_score = mean(localization) if localization else 0.0
    return 0.8 * ranking_score + 0.2 * localization_score if localization else ranking_score


if __name__ != "__main__":
    try:
        from swift.rewards import ORM, orms
    except ModuleNotFoundError as error:
        if error.name != "swift":
            raise
    else:
        class ListwiseReward(ORM):
            def __call__(self, completions, solution, **kwargs):
                return [listwise_reward(completion, label)
                        for completion, label in zip(completions, solution, strict=True)]

        orms["document_listwise"] = ListwiseReward
