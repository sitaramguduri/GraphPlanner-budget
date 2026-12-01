"""
Unified response evaluation dispatcher.

Routes evaluation to the appropriate metric function based on
the task name and metric type. Supports:
- Exact Match (EM) and Contained Exact Match (CEM)
- F1 score for partial token matching
- BERT score for semantic similarity
- GSM8K and MATH answer extraction and comparison
- Code evaluation via HumanEval and MBPP execution
- CommonGen concept coverage
"""

import json
import re
import textwrap
from .utils import f1_score, exact_match_score, cem_score, cem_alias_score, evaluate_commongen_coverage
from .evaluation.human_eval.evaluate_functional_correctness import entry_point_item
from .evaluation.mbpp.mbpp_eval import entry_point_item_mbpp
from .math_eval import last_boxed_only_string, remove_boxed, is_equiv
from functools import lru_cache


@lru_cache(maxsize=4)
def _humaneval_entry_points(path):
    """task_id -> name of the function the HumanEval tests call."""
    with open(path) as f:
        return {j["task_id"]: j["entry_point"] for j in map(json.loads, f)}


def eval_perf(
    metric: str,
    prediction: str,
    ground_truth: str,
    task_name: str,
    task_id=None,
    humaneval_path: str = "data/HumanEval.jsonl",
    mbpp_path: str = "data/mbpp.jsonl",
) -> float:
    """
    Evaluate model prediction against ground truth using the specified metric.

    Args:
        metric: Metric name (e.g., "em", "cem", "f1_score", "GSM8K", "MATH", "code_eval").
        prediction: Model's predicted output.
        ground_truth: Expected correct answer.
        task_name: Name of the benchmark task.
        task_id: Task identifier (required for code evaluation).
        humaneval_path: Path to HumanEval problems file.
        mbpp_path: Path to MBPP problems file.

    Returns:
        Score as a float (0.0 to 1.0).
    """
    # Override metric for specific QA tasks to use CEM.
    # mmlu and gpqa are intentionally NOT here: their answers are single letters
    # (A-D), and CEM on a single letter is broken ("A" normalizes to "" and
    # matches every output; "B"/"C"/"D" match any word containing that letter).
    # They use their data metric em_mc, which extracts the last "(X)" instead.
    # TriviaQA ground truths are JSON lists of all correct answers (value + aliases),
    # written by scripts/fix_triviaqa_labels.py: the released data kept one random,
    # often garbled alias ("temz river", "foot sweat"). Correct if any alias appears.
    if task_name == "trivia_qa" and str(ground_truth).lstrip().startswith("["):
        try:
            aliases = json.loads(ground_truth)
        except ValueError:
            aliases = None
        if isinstance(aliases, list):
            return cem_alias_score(prediction, aliases)

    if task_name in [
        "natural_qa", "trivia_qa", "squad", "boolq",
        "agentverse-mgsm", "agentverse-logicgrid",
    ]:
        metric = "cem"

    # --- Exact Match ---
    if metric == "em":
        return float(exact_match_score(prediction, ground_truth))

    # --- Contained Exact Match ---
    elif metric == "cem":
        return float(cem_score(prediction, ground_truth))

    # --- Multiple-Choice Exact Match ---
    elif metric == "em_mc":
        # A few ARC-Challenge questions label their options 1-4 instead of A-D (the prompt
        # shows "(1) ...", "(2) ..."); the "(X)" extractor only reads letters, so read the
        # last "(digit)" for those. Letter-labelled questions are unchanged.
        gt = str(ground_truth).strip()
        if gt.isdigit():
            found = re.findall(r"\(\s*(\d)\s*\)", prediction)
            return float(bool(found) and found[-1] == gt)
        if re.search(r"\(\s*[a-zA-Z]\s*\)", prediction):     # "(X)" present: original rule
            return float(exact_match_score(prediction, ground_truth, normal_method="mc"))
        # No "(X)" at all: some models (ChatQA, CodeGemma) answer with a bare option
        # letter, e.g. " D", "B. Involuntary manslaughter", "The answer is D. Murder.",
        # "The correct answer is D) backpack." Accept a letter that is the whole reply or
        # starts it followed by "." ")" ":", or follows "answer is" / "Answer:".
        # A reply starting with the word "A " ("A victim was...") is not read as option A.
        m = re.match(r"\s*\**([A-E])\**\s*(?:$|[.):])", prediction) or \
            re.search(r"(?i:answer)\**(?: is|:)\**\s*:?\s*\**([A-E])\**\s*(?:$|[.):,\s])", prediction)
        return float(bool(m) and m.group(1).upper() == gt.upper())

    # --- BERT Score ---
    elif metric == "bert_score":
        from .utils import get_bert_score
        return get_bert_score([prediction], [ground_truth])

    # --- GSM8K: extract last number and compare ---
    elif metric == "GSM8K":
        # Where to read the answer: after the last "####" (the prompt asks for it), else
        # inside the last \boxed{}, else the whole reply. Then take the last number there
        # and compare numerically, so "18.00" == "18" and "20,000" == "20000" (the original
        # code deleted "." from numbers, turning "18.00" into "1800").
        def to_num(s):
            s = s.replace(",", "").replace("$", "").strip().rstrip(".")
            try:
                return float(s)
            except ValueError:
                return None

        gt_num = to_num(ground_truth.split("####")[-1])
        region, pick = prediction, -1                 # default: last number of the reply
        if "####" in prediction:
            # the number right after the last "####" ("#### 4 is the answer ... 2 bagels" -> 4)
            region, pick = prediction.split("####")[-1], 0
        else:
            boxed = last_boxed_only_string(prediction)
            if boxed is not None:
                region = boxed
        numbers = [n for n in re.findall(r"-?\d[\d,]*(?:\.\d+)?", region) if to_num(n) is not None]
        if not numbers or gt_num is None:
            return 0.0
        return 1.0 if abs(to_num(numbers[pick]) - gt_num) < 1e-6 else 0.0

    # --- MATH: extract \\boxed{} and check equivalence ---
    elif metric == "MATH":
        gt_boxed = remove_boxed(last_boxed_only_string(ground_truth))
        try:
            pred_boxed_str = last_boxed_only_string(prediction)
            if pred_boxed_str is not None:
                answer = remove_boxed(pred_boxed_str)
                if is_equiv(answer, gt_boxed):
                    return 1.0
        except Exception:
            return 0.0
        return 0.0

    # --- F1 Score ---
    elif metric == "f1_score" or task_name in ["quac"]:
        return f1_score(prediction, ground_truth)[0]

    # --- CommonGen Coverage ---
    elif metric == "commongen_coverage" or task_name == "commongen":
        return evaluate_commongen_coverage(prediction, ground_truth)

    # --- Code Evaluation (HumanEval / MBPP) ---
    elif metric == "code_eval":
        if task_id is None:
            raise ValueError("task_id is required for code_eval metric")

        is_mbpp = not str(task_id).startswith("HumanEval")
        # Some models wrap the code in markdown fences even inside [BEGIN]...[Done]
        # ("[BEGIN]\n```python\ndef f(): ...\n```\n[Done]"); the fence lines are not Python and
        # made correct code fail with a SyntaxError. Drop fence lines before running the code.
        prediction = re.sub(r"(?m)^[ \t]*```[\w+-]*[ \t]*$\n?", "", prediction)

        # Extract code between [BEGIN] and [Done]/[DONE] tags
        code_match = re.search(
            r"\[BEGIN\](.*?)(?:\[DONE\]|\[Done\]|$)", prediction, re.DOTALL | re.IGNORECASE
        )

        if is_mbpp:
            code = code_match.group(1).strip() if code_match else prediction.strip()
            sample = {"task_id": int(task_id), "completion": code}
            result = entry_point_item_mbpp(sample, mbpp_path)
            return result["pass@1"]
        else:
            if code_match:
                # Remove the indentation shared by all lines first (dedent), then decide.
                # The original code did .strip() + "add 4 spaces to every line": .strip()
                # removed the indentation of the FIRST line only, so an already-indented
                # body came out as 4 spaces / 8 spaces -> IndentationError, even for
                # correct code. And a full solution starting with "import"/"from" was
                # treated as a body and nested inside the header (returns None).
                raw_code = textwrap.dedent(code_match.group(1).strip("\n")).strip()
                # A complete solution defines the problem's own function at the top level
                # ("def <entry_point>(") and is used as is; anything else is the function
                # body (which may itself start with a helper def or an import) and goes
                # one level under the prompt's header.
                entry = _humaneval_entry_points(humaneval_path).get(task_id)
                complete = bool(entry) and re.search(
                    rf"^def\s+{re.escape(entry)}\s*\(", raw_code, re.MULTILINE) is not None
                code = raw_code if complete else textwrap.indent(raw_code, "    ")
            else:
                code = prediction.strip()
            sample = {"task_id": task_id, "completion": code}
            result = entry_point_item(sample, humaneval_path)
            return result["pass@1"]

    # --- Default: unknown metric ---
    else:
        return 0.0
