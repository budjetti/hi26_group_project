"""Grade model answers against the answer key.

Usage as a module (from the runner):
    from grade import grade
    result = grade("T04", response_text)   # {"status": "correct" | "incorrect" | "needs_review", ...}

Usage from the command line, on a CSV with columns `task_id` and `response`:
    python grade.py results.csv            # writes results_graded.csv and prints accuracy

Agents are asked to end with a line "FINAL ANSWER: <short answer>".
Only that line is graded. If it is missing or ambiguous, the result is
"needs_review" so a person can check it by hand.
"""
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

TASK_DIR = Path(__file__).parent
KEY = json.loads((TASK_DIR / "answer_key.json").read_text(encoding="utf-8"))
KEY.update(
    json.loads((TASK_DIR / "hard_answer_key.json").read_text(encoding="utf-8"))
)
KEY.update(
    json.loads((TASK_DIR / "extra_hard_answer_key.json").read_text(encoding="utf-8"))
)


def normalize(text):
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return " " + re.sub(r"\s+", " ", text).strip() + " "


def final_answer(response):
    matches = re.findall(r"final answer\s*[:\-]\s*(.+)", response, flags=re.IGNORECASE)
    return matches[-1].strip() if matches else None


def has(term, norm_text):
    return normalize(term) in norm_text


def grade(task_id, response):
    item = KEY[task_id]
    final = final_answer(response or "")
    if final is None:
        return {"status": "needs_review", "final": "", "reason": "no FINAL ANSWER line"}
    norm = normalize(final)
    kind = item["answer_type"]

    if kind == "boolean":
        says_true, says_false = has("true", norm), has("false", norm)
        if says_true == says_false:
            return {"status": "needs_review", "final": final, "reason": "true/false unclear"}
        got = "true" if says_true else "false"
        ok = got == item["answer"].lower()
        return {"status": "correct" if ok else "incorrect", "final": final, "reason": ""}

    if kind == "number":
        numbers = re.findall(r"\d+", final.replace(",", ""))
        if item["answer"] not in numbers:
            return {"status": "incorrect", "final": final, "reason": "expected number not found"}
        if len(set(numbers)) > 1:
            return {"status": "needs_review", "final": final, "reason": "several numbers in answer"}
        return {"status": "correct", "final": final, "reason": ""}

    hit = any(has(a, norm) for a in item["accepted"])
    wrong = [r for r in item["reject"] if has(r, norm)]
    if hit and wrong:
        return {"status": "needs_review", "final": final, "reason": "also mentions " + ", ".join(wrong)}
    if hit:
        return {"status": "correct", "final": final, "reason": ""}
    return {"status": "incorrect", "final": final, "reason": ""}


def main(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for row in rows:
        row.update({f"grade_{k}": v for k, v in grade(row["task_id"], row["response"]).items()})
    out = Path(path).with_name(Path(path).stem + "_graded.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    counts = {}
    for row in rows:
        counts[row["grade_status"]] = counts.get(row["grade_status"], 0) + 1
    print(f"{counts.get('correct', 0)}/{len(rows)} correct; counts: {counts}; written to {out}")


if __name__ == "__main__":
    main(sys.argv[1])
