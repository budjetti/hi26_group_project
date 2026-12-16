import argparse
import csv
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from camel.human import Human
from camel.models import ModelFactory
from camel.societies import RolePlaying
from camel.toolkits import SearchToolkit
from camel.types import ModelPlatformType


DEFAULT_INSTRUCTION = (
    "Answer the question. You may search the web. End your response with one "
    "line in exactly this form:\nFINAL ANSWER: <short answer>"
)

CSV_COLUMNS = [
    "task_id",
    "mode",
    "question",
    "response",
    "turns",
    "llm_calls",
    "human_interventions",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "agent_latency_s",
    "total_latency_s",
]


class StopTask(Exception):
    pass


# Subclass CAMEL's Human critic so we can count interventions, exclude human
# typing time from agent latency, and stop a task without killing the whole script.
class TrackedHuman(Human):
    def __init__(self, name="Human"):
        super().__init__(name=name)
        self.interventions = 0
        self.wait_time = 0.0

    def display_options(self, messages):
        self.options_dict = {}
        options = [m.content for m in messages] + [self.input_button, self.kill_button]
        print(f"\n--- {messages[0].role_name} ---")
        for i, opt in enumerate(options, 1):
            self.options_dict[str(i)] = opt
            print(f"[{i}] {opt}\n")

    def get_input(self):
        t0 = time.perf_counter()
        try:
            while True:
                choice = input(
                    f"Choice [1-{len(self.options_dict)}] "
                    "(Enter=approve, 2=override, 3=stop task): "
                ).strip()
                if choice == "":
                    choice = "1"
                if choice in self.options_dict:
                    return choice
                print("Invalid choice.")
        finally:
            self.wait_time += time.perf_counter() - t0

    def parse_input(self, human_input):
        picked = self.options_dict[human_input]
        if picked == self.input_button:
            t0 = time.perf_counter()
            try:
                msg = input("Your message: ").strip()
            finally:
                self.wait_time += time.perf_counter() - t0
            self.interventions += 1
            return msg
        if picked == self.kill_button:
            raise StopTask()
        return picked


def add_usage(stats, resp):
    usage = (resp.info or {}).get("usage") or {}
    stats["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
    stats["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
    stats["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
    stats["llm_calls"] += 1


def load_tasks(path_str):
    path = Path(path_str) if path_str else Path(__file__).parent / "task_set" / "tasks.json"
    if not path.exists():
        raise FileNotFoundError(f"Could not find tasks file: {path}")

    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        instruction = data.get("instruction", DEFAULT_INSTRUCTION) if isinstance(data, dict) else DEFAULT_INSTRUCTION
        raw = data["tasks"] if isinstance(data, dict) else data
        tasks = [
            {"task_id": str(t.get("id") or t.get("task_id")), "question": t["question"]}
            for t in raw
        ]
        if path_str is None:
            task_dir = Path(__file__).parent / "task_set"
            for filename in ("hard_tasks.json", "extra_hard_tasks.json"):
                set_data = json.loads((task_dir / filename).read_text(encoding="utf-8"))
                tasks.extend(
                    {"task_id": str(t.get("id") or t.get("task_id")), "question": t["question"]}
                    for t in set_data["tasks"]
                )
        return instruction, tasks

    with path.open("r", encoding="utf-8", newline="") as f:
        tasks = [
            {"task_id": str(r.get("id") or r.get("task_id")), "question": r["question"]}
            for r in csv.DictReader(f)
        ]
    return DEFAULT_INSTRUCTION, tasks


def run_task(
    task,
    instruction,
    assistant_model,
    user_model,
    search_tool,
    with_human=True,
    max_turns=5,
    mode_name=None,
):
    mode = mode_name or ("multi_agent_hitl" if with_human else "multi_agent_auto")
    task_prompt = (
        f"{instruction}\n\n"
        "Work together as Web Researcher and Skeptic Fact-Checker to verify the answer. "
        "When the Skeptic Fact-Checker is confident in the answer, reply with "
        "'CAMEL_TASK_DONE' and end with:\nFINAL ANSWER: <short answer>\n\n"
        f"Question: {task['question']}"
    )

    session = RolePlaying(
        assistant_role_name="Web Researcher",
        user_role_name="Skeptic Fact-Checker",
        critic_role_name="human" if with_human else "critic",
        task_prompt=task_prompt,
        with_task_specify=False,
        with_critic_in_the_loop=with_human,
        model=assistant_model,
        assistant_agent_kwargs={"model": assistant_model, "tools": [search_tool]},
        user_agent_kwargs={"model": user_model, "tools": [search_tool]},
    )

    human = None
    if with_human:
        human = TrackedHuman()
        session.critic = human

    print(f"\n=== [{task['task_id']}] ({mode}) {task['question']} ===")

    stats = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "llm_calls": 0,
    }
    turns = 0
    last_answer = ""
    msg = session.init_chat()
    t0 = time.perf_counter()

    try:
        for turn in range(1, max_turns + 1):
            turns = turn
            assistant_resp, user_resp = session.step(msg)

            if user_resp.terminated:
                break
            add_usage(stats, user_resp)

            if assistant_resp.terminated:
                break
            add_usage(stats, assistant_resp)

            user_text = user_resp.msg.content
            assistant_text = assistant_resp.msg.content
            last_answer = assistant_text

            if not with_human:
                print(f"\n[Turn {turn} - Fact-Checker]\n{user_text}")
                print(f"\n[Turn {turn} - Researcher]\n{assistant_text}")

            if "CAMEL_TASK_DONE" in user_text:
                cleaned = user_text.replace("CAMEL_TASK_DONE", "").strip()
                last_answer = cleaned or assistant_text
                break

            msg = assistant_resp.msg
    except StopTask:
        print("\n[Stopped by human]")

    total_s = time.perf_counter() - t0
    wait_s = human.wait_time if human else 0.0
    agent_s = max(0.0, total_s - wait_s)
    interventions = human.interventions if human else 0

    print(
        f"Done {task['task_id']}: turns={turns}, tokens={stats['total_tokens']}, "
        f"agent={agent_s:.2f}s, total={total_s:.2f}s, interventions={interventions}"
    )

    return {
        "task_id": task["task_id"],
        "mode": mode,
        "question": task["question"],
        "response": last_answer.strip(),
        "turns": turns,
        "llm_calls": stats["llm_calls"],
        "human_interventions": interventions,
        "prompt_tokens": stats["prompt_tokens"],
        "completion_tokens": stats["completion_tokens"],
        "total_tokens": stats["total_tokens"],
        "agent_latency_s": round(agent_s, 3),
        "total_latency_s": round(total_s, 3),
    }


def save_row(path, row):
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-file", default=None)
    parser.add_argument("--task-ids", nargs="+", default=None)
    parser.add_argument("--assistant-model", default="gemini-3.5-flash-lite")
    parser.add_argument("--user-model", default=None, help="Optional separate model for Skeptic Fact-Checker")
    parser.add_argument("--mode-name", default=None, help="Optional mode label for CSV output")
    parser.add_argument("--no-human", action="store_true")
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--output", default="hitl_results.csv")
    args = parser.parse_args()

    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("Set GEMINI_API_KEY in your environment or .env file.")

    assistant_model = ModelFactory.create(
        model_platform=ModelPlatformType.GEMINI,
        model_type=args.assistant_model,
        model_config_dict={},
    )
    if args.user_model and args.user_model != args.assistant_model:
        user_model = ModelFactory.create(
            model_platform=ModelPlatformType.GEMINI,
            model_type=args.user_model,
            model_config_dict={},
        )
    else:
        user_model = assistant_model
    search_tool = SearchToolkit().search_duckduckgo

    instruction, tasks = load_tasks(args.tasks_file)
    if args.task_ids:
        tasks = [t for t in tasks if t["task_id"] in set(args.task_ids)]

    out_path = Path(args.output)
    for task in tasks:
        row = run_task(
            task,
            instruction,
            assistant_model,
            user_model,
            search_tool,
            with_human=not args.no_human,
            max_turns=args.max_turns,
            mode_name=args.mode_name,
        )
        save_row(out_path, row)

    print(f"\nSaved {len(tasks)} runs to {out_path}")


if __name__ == "__main__":
    main()
