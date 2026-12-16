import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


LABELS = {
    "single_agent": "Single Agent",
    "single_agent_critique": "Single + Critique",
    "gemini_3_1_flash_lite_single": "3.1 Flash-Lite (Single)",
    "gemini_3_5_flash_lite_single": "3.5 Flash-Lite (Single)",
    "gemini_3_1_pro_single": "3.1 Pro (Single)",
    "same_model_verifier_3_5": "3.5 + 3.5 Verifier",
    "flash_diverse_verifier": "3.5 + 3.1 Verifier",
    "diverse_reversed_3_1_then_3_5": "3.1 + 3.5 Verifier",
    "flash_then_pro": "3.5 + 3.1 Pro Checker",
    "multi_agent_auto": "Multi-Agent (Auto)",
    "multi_agent_hitl": "Multi-Agent + HITL",
    "hitl_3_5_3_1_rescue": "3.5 + 3.1 + HITL",
}

TIERS = [("T", "Standard"), ("H", "Hard"), ("E", "Extra Hard")]


def to_float(val):
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def get_tier(task_id):
    tid = str(task_id or "").strip().upper()
    for prefix, name in TIERS:
        if tid.startswith(prefix):
            return name
    return "Other"


def parse_grade(row):
    # Support both a manual 'correct' column and grade.py's 'grade_status'
    for col in ("correct", "grade_status"):
        val = str(row.get(col, "")).strip().lower()
        if not val or val == "needs_review":
            continue
        if val in ("1", "true", "correct", "yes"):
            return 1.0
        if val in ("0", "false", "incorrect", "no"):
            return 0.0
        try:
            return float(val)
        except ValueError:
            pass
    return None


def load_answer_key(path):
    if not path or not path.exists():
        return {}
    key = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            tid = (row.get("task_id") or row.get("id") or "").strip()
            ans = (row.get("answer") or row.get("ground_truth") or "").strip()
            if tid:
                key[tid] = ans
    return key


def review_ungraded(paths, answer_key):
    for p in paths:
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)

        if "correct" not in fieldnames:
            fieldnames.append("correct")

        changed = False
        for row in rows:
            if parse_grade(row) is not None:
                continue
            tid = row.get("task_id", "?")
            print(f"\n[{p.name}] {tid} ({row.get('mode', '?')})")
            if row.get("grade_status") == "needs_review":
                print(f"grade.py note: {row.get('grade_reason', '')}")
            print(f"Q: {row.get('question', '')}")
            if tid in answer_key:
                print(f"Expected: {answer_key[tid]}")
            print(f"Response: {row.get('response') or row.get('final_answer', '')}")

            while True:
                g = input("Grade (1=correct, 0.5=partial, 0=wrong, s=skip): ").strip().lower()
                if g == "s":
                    break
                if g in ("1", "0.5", "0"):
                    row["correct"] = g
                    changed = True
                    break

        if changed:
            with p.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            print(f"Saved grades to {p}")


def ordered_modes(rows):
    seen = {r.get("mode", "unknown") for r in rows}
    return [m for m in LABELS if m in seen] + [m for m in sorted(seen) if m not in LABELS]


def summarize(rows):
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r.get("mode", "unknown")].append(r)

    summary = []
    for mode in ordered_modes(rows):
        items = by_mode[mode]
        grades = [g for r in items if (g := parse_grade(r)) is not None]
        needs_review = len(items) - len(grades)
        tokens = [to_float(r.get("total_tokens")) for r in items]
        agent_t = [to_float(r.get("agent_latency_s") or r.get("latency_s")) for r in items]
        total_t = [to_float(r.get("total_latency_s") or r.get("agent_latency_s") or r.get("latency_s")) for r in items]
        calls = [to_float(r.get("llm_calls")) for r in items]
        hitl = [to_float(r.get("human_interventions")) for r in items]

        summary.append({
            "mode": mode,
            "label": LABELS.get(mode, mode),
            "n": len(items),
            "needs_review": needs_review,
            "accuracy_pct": round(statistics.mean(grades) * 100, 1) if grades else None,
            "avg_tokens": round(statistics.mean(tokens), 1) if tokens else 0.0,
            "avg_agent_s": round(statistics.mean(agent_t), 2) if agent_t else 0.0,
            "avg_total_s": round(statistics.mean(total_t), 2) if total_t else 0.0,
            "avg_calls": round(statistics.mean(calls), 2) if calls else 0.0,
            "avg_interventions": round(statistics.mean(hitl), 2) if hitl else 0.0,
        })
    return summary


def summarize_by_tier(rows):
    modes = ordered_modes(rows)
    tier_names = [name for _, name in TIERS]
    present_tiers = [t for t in tier_names if any(get_tier(r.get("task_id")) == t for r in rows)]
    if not present_tiers:
        return [], []

    table = []
    for mode in modes:
        mode_rows = [r for r in rows if r.get("mode", "unknown") == mode]
        entry = {"mode": mode, "label": LABELS.get(mode, mode)}
        for tier in present_tiers:
            t_rows = [r for r in mode_rows if get_tier(r.get("task_id")) == tier]
            grades = [g for r in t_rows if (g := parse_grade(r)) is not None]
            entry[tier] = round(statistics.mean(grades) * 100, 1) if grades else None
        table.append(entry)
    return present_tiers, table


def save_per_task_table(rows, out_dir):
    modes = ordered_modes(rows)
    by_task = defaultdict(dict)
    questions = {}
    for r in rows:
        tid = r.get("task_id", "")
        mode = r.get("mode", "unknown")
        questions[tid] = r.get("question", "")
        g = parse_grade(r)
        if g == 1.0:
            status = "correct"
        elif g == 0.0:
            status = "incorrect"
        elif g is not None:
            status = str(g)
        else:
            status = r.get("grade_status") or "ungraded"
        by_task[tid][mode] = status

    out_path = out_dir / "per_task_results.csv"
    fieldnames = ["task_id", "tier", "question"] + modes
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for tid in sorted(by_task):
            row = {"task_id": tid, "tier": get_tier(tid), "question": questions[tid]}
            for m in modes:
                row[m] = by_task[tid].get(m, "")
            writer.writerow(row)


def save_plots(summary, rows, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save summary.csv and per-task comparison CSV
    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    save_per_task_table(rows, out_dir)

    # Print overall markdown table
    print("\n| Workflow | N | Needs Review | Accuracy | Avg Tokens | Agent Time (s) | Total Time (s) | Calls | Interventions |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in summary:
        acc = f"{s['accuracy_pct']:.1f}%" if s["accuracy_pct"] is not None else "N/A"
        print(
            f"| {s['label']} | {s['n']} | {s['needs_review']} | {acc} | {s['avg_tokens']:.0f} "
            f"| {s['avg_agent_s']:.2f} | {s['avg_total_s']:.2f} "
            f"| {s['avg_calls']:.1f} | {s['avg_interventions']:.2f} |"
        )

    # Save and print difficulty-tier breakdown if T/H/E task IDs are present
    present_tiers, tier_table = summarize_by_tier(rows)
    if present_tiers:
        with (out_dir / "summary_by_tier.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["mode", "label"] + present_tiers)
            writer.writeheader()
            writer.writerows(tier_table)

        print("\n| Workflow | " + " | ".join(present_tiers) + " |")
        print("|---|" + "|".join(["---:"] * len(present_tiers)) + "|")
        for row in tier_table:
            vals = [f"{row[t]:.1f}%" if row[t] is not None else "N/A" for t in present_tiers]
            print(f"| {row['label']} | " + " | ".join(vals) + " |")

    if plt is None:
        print("\nPlot generation skipped: matplotlib is not installed.")
        print(f"\nSaved summary to {out_dir}")
        return

    labels = [s["label"] for s in summary]

    # 1. Overall accuracy bar chart
    if any(s["accuracy_pct"] is not None for s in summary):
        vals = [s["accuracy_pct"] or 0 for s in summary]
        fig, ax = plt.subplots(figsize=(8, 4.2))
        bars = ax.bar(labels, vals)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Overall Accuracy by Workflow")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", fontsize=9)
        plt.xticks(rotation=18, ha="right")
        plt.tight_layout()
        fig.savefig(out_dir / "accuracy_by_workflow.png", dpi=150)
        plt.close(fig)

    # 2. Accuracy by difficulty tier (grouped bar chart)
    if len(present_tiers) >= 2:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        x = list(range(len(present_tiers)))
        n_modes = len(tier_table)
        width = 0.8 / max(n_modes, 1)
        for i, row in enumerate(tier_table):
            offsets = [xi - 0.4 + width * (i + 0.5) for xi in x]
            vals = [row[t] or 0 for t in present_tiers]
            bars = ax.bar(offsets, vals, width=width, label=row["label"])
            for b, v in zip(bars, vals):
                if v > 0:
                    ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(present_tiers)
        ax.set_ylim(0, 115)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Accuracy by Task Difficulty Tier")
        ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        plt.tight_layout()
        fig.savefig(out_dir / "accuracy_by_tier.png", dpi=150)
        plt.close(fig)

    # 3. Tokens + agent latency side-by-side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    toks = [s["avg_tokens"] for s in summary]
    lats = [s["avg_agent_s"] for s in summary]

    b1 = ax1.bar(labels, toks)
    ax1.set_title("Avg Tokens per Task")
    ax1.set_ylabel("Tokens")
    ax1.set_ylim(0, max(toks) * 1.18 if toks else 1)
    for b, v in zip(b1, toks):
        ax1.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    ax1.tick_params(axis="x", rotation=20)

    b2 = ax2.bar(labels, lats)
    ax2.set_title("Avg Agent Time per Task")
    ax2.set_ylabel("Seconds")
    ax2.set_ylim(0, max(lats) * 1.18 if lats else 1)
    for b, v in zip(b2, lats):
        ax2.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}s", ha="center", va="bottom", fontsize=8)
    ax2.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    fig.savefig(out_dir / "tokens_and_latency.png", dpi=150)
    plt.close(fig)

    # 4. Accuracy vs tokens scatter
    graded = sorted(
        [s for s in summary if s["accuracy_pct"] is not None],
        key=lambda s: s["avg_tokens"],
    )
    if graded:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for s in graded:
            ax.scatter(s["avg_tokens"], s["accuracy_pct"], s=95, label=s["label"])
        ax.set_xlabel("Avg Total Tokens per Task")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 112)
        ax.set_xlim(left=0, right=max(s["avg_tokens"] for s in graded) * 1.12)
        ax.set_title("Accuracy vs. Token Usage")
        ax.legend(fontsize=8.5, loc="lower right", framealpha=0.9)
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        fig.savefig(out_dir / "accuracy_vs_tokens.png", dpi=150)
        plt.close(fig)

    print(f"\nSaved summary and plots to {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path, help="Result CSV files")
    parser.add_argument("--grade", action="store_true", help="Review ungraded or needs_review rows")
    parser.add_argument("--answer-key", type=Path, default=Path("task_set/answer_key.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("plots"))
    args = parser.parse_args()

    if args.grade:
        review_ungraded(args.inputs, load_answer_key(args.answer_key))

    rows = []
    for p in args.inputs:
        with p.open("r", encoding="utf-8", newline="") as f:
            rows.extend(csv.DictReader(f))

    if not rows:
        print("No rows found.")
        return

    summary = summarize(rows)
    save_plots(summary, rows, args.out_dir)


if __name__ == "__main__":
    main()
