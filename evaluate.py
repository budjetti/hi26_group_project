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
    "multi_agent_auto": "Multi-Agent (Auto)",
    "multi_agent_hitl": "Multi-Agent + HITL",
}


def to_float(val):
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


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


def summarize(rows):
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r.get("mode", "unknown")].append(r)

    order = [m for m in LABELS if m in by_mode] + [m for m in sorted(by_mode) if m not in LABELS]
    summary = []

    for mode in order:
        items = by_mode[mode]
        grades = [g for r in items if (g := parse_grade(r)) is not None]
        tokens = [to_float(r.get("total_tokens")) for r in items]
        agent_t = [to_float(r.get("agent_latency_s") or r.get("latency_s")) for r in items]
        total_t = [to_float(r.get("total_latency_s") or r.get("agent_latency_s") or r.get("latency_s")) for r in items]
        calls = [to_float(r.get("llm_calls")) for r in items]
        hitl = [to_float(r.get("human_interventions")) for r in items]

        summary.append({
            "mode": mode,
            "label": LABELS.get(mode, mode),
            "n": len(items),
            "accuracy_pct": round(statistics.mean(grades) * 100, 1) if grades else None,
            "avg_tokens": round(statistics.mean(tokens), 1) if tokens else 0.0,
            "avg_agent_s": round(statistics.mean(agent_t), 2) if agent_t else 0.0,
            "avg_total_s": round(statistics.mean(total_t), 2) if total_t else 0.0,
            "avg_calls": round(statistics.mean(calls), 2) if calls else 0.0,
            "avg_interventions": round(statistics.mean(hitl), 2) if hitl else 0.0,
        })
    return summary


def save_plots(summary, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save summary.csv
    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    # Print markdown table
    print("\n| Workflow | N | Accuracy | Avg Tokens | Agent Time (s) | Total Time (s) | Calls | Interventions |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in summary:
        acc = f"{s['accuracy_pct']:.1f}%" if s["accuracy_pct"] is not None else "N/A"
        print(
            f"| {s['label']} | {s['n']} | {acc} | {s['avg_tokens']:.0f} "
            f"| {s['avg_agent_s']:.2f} | {s['avg_total_s']:.2f} "
            f"| {s['avg_calls']:.1f} | {s['avg_interventions']:.2f} |"
        )

    if plt is None:
        print("\nPlot generation skipped: matplotlib is not installed.")
        print(f"\nSaved summary to {out_dir}")
        return

    labels = [s["label"] for s in summary]

    # Accuracy bar chart
    if any(s["accuracy_pct"] is not None for s in summary):
        vals = [s["accuracy_pct"] or 0 for s in summary]
        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(labels, vals)
        ax.set_ylim(0, 110)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Accuracy by Workflow")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center")
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()
        fig.savefig(out_dir / "accuracy_by_workflow.png", dpi=150)
        plt.close(fig)

    # Tokens + agent latency side-by-side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    toks = [s["avg_tokens"] for s in summary]
    lats = [s["avg_agent_s"] for s in summary]

    b1 = ax1.bar(labels, toks)
    ax1.set_title("Avg Tokens per Task")
    ax1.set_ylabel("Tokens")
    ax1.set_ylim(0, max(toks) * 1.15 if toks else 1)
    for b, v in zip(b1, toks):
        ax1.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom")
    ax1.tick_params(axis="x", rotation=15)

    b2 = ax2.bar(labels, lats)
    ax2.set_title("Avg Agent Time per Task")
    ax2.set_ylabel("Seconds")
    ax2.set_ylim(0, max(lats) * 1.15 if lats else 1)
    for b, v in zip(b2, lats):
        ax2.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}s", ha="center", va="bottom")
    ax2.tick_params(axis="x", rotation=15)

    plt.tight_layout()
    fig.savefig(out_dir / "tokens_and_latency.png", dpi=150)
    plt.close(fig)

    # Accuracy vs tokens scatter
    graded = [s for s in summary if s["accuracy_pct"] is not None]
    if graded:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for s in graded:
            ax.scatter(s["avg_tokens"], s["accuracy_pct"], s=80)
            ax.annotate(s["label"], (s["avg_tokens"], s["accuracy_pct"]), xytext=(6, 4), textcoords="offset points")
        ax.set_xlabel("Avg Total Tokens per Task")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 110)
        ax.set_xlim(left=0)
        ax.set_title("Accuracy vs. Token Usage")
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
    save_plots(summary, args.out_dir)


if __name__ == "__main__":
    main()
