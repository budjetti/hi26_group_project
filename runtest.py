# USAGE EXAMPLES
# python runtest.py
# python runtest.py --task-ids T03 H07 E10
# python runtest.py --teams-file .\teams.json
# python runtest.py --skip-evaluation
# python runtest.py --easy-only
# python runtest.py --hard-only
# python runtest.py --extra-hard-only

import argparse
import csv
from datetime import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.toolkits import SearchToolkit
from camel.types import ModelPlatformType

from task_set.grade import KEY, grade


ROOT = Path(__file__).resolve().parent
DEFAULT_INSTRUCTION = (
    "Answer the question. You may search the web. End your response with one "
    "line in exactly this form:\nFINAL ANSWER: <short answer>"
)
DEFAULT_TEAMS = [
    {
        "name": "gemini_3_1_flash_lite_single",
        "agents": [{"role": "Searcher", "model": "gemini-3.1-flash-lite-preview"}],
    },
    {
        "name": "gemini_3_5_flash_lite_single",
        "agents": [{"role": "Searcher", "model": "gemini-3.5-flash-lite"}],
    },
    # {
    #     "name": "gemini_3_1_pro_single",
    #     "agents": [{"role": "Searcher", "model": "gemini-3.1-pro-preview"}],
    # },
    {
        "name": "flash_diverse_verifier",
        "agents": [
            {"role": "Searcher", "model": "gemini-3.5-flash-lite"},
            {"role": "Independent Verifier", "model": "gemini-3.1-flash-lite-preview"},
        ],
    },
    # {
    #     "name": "flash_then_pro",
    #     "agents": [
    #         {"role": "Searcher", "model": "gemini-3.5-flash-lite"},
    #         {"role": "Skeptical Fact-Checker", "model": "gemini-3.1-pro-preview"},
    #     ],
    # },
]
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
    "grade_status",
    "grade_final",
    "grade_reason",
]


def load_tasks(path):
    task_path = Path(path) if path else ROOT / "task_set" / "tasks.json"
    if not task_path.is_absolute():
        task_path = Path.cwd() / task_path
    if not task_path.exists():
        raise FileNotFoundError(f"Could not find tasks file: {task_path}")

    if task_path.suffix.lower() == ".json":
        data = json.loads(task_path.read_text(encoding="utf-8"))
        instruction = (
            data.get("instruction", DEFAULT_INSTRUCTION)
            if isinstance(data, dict)
            else DEFAULT_INSTRUCTION
        )
        raw_tasks = data["tasks"] if isinstance(data, dict) else data
        tasks = [
            {
                "task_id": str(task.get("id") or task.get("task_id")),
                "question": task["question"],
            }
            for task in raw_tasks
        ]
        if path is None:
            for set_filename in ("hard_tasks.json", "extra_hard_tasks.json"):
                set_path = ROOT / "task_set" / set_filename
                set_data = json.loads(set_path.read_text(encoding="utf-8"))
                tasks.extend(
                    {
                        "task_id": str(task.get("id") or task.get("task_id")),
                        "question": task["question"],
                    }
                    for task in set_data["tasks"]
                )
        return instruction, tasks

    with task_path.open("r", encoding="utf-8", newline="") as file:
        tasks = [
            {
                "task_id": str(row.get("id") or row.get("task_id")),
                "question": row["question"],
            }
            for row in csv.DictReader(file)
        ]
    return DEFAULT_INSTRUCTION, tasks


def load_teams(path):
    if path is None:
        teams = DEFAULT_TEAMS
    else:
        config_path = Path(path)
        if not config_path.is_absolute():
            config_path = Path.cwd() / config_path
        config = json.loads(config_path.read_text(encoding="utf-8"))
        teams = config["teams"] if isinstance(config, dict) else config

    if not teams:
        raise ValueError("At least one team must be configured.")
    names = set()
    for team in teams:
        name = team.get("name")
        agents = team.get("agents")
        if not name or name in names:
            raise ValueError("Every team must have a unique, non-empty name.")
        if not agents:
            raise ValueError(f"Team {name!r} must contain at least one agent.")
        names.add(name)
        for agent in agents:
            if not agent.get("role") or not agent.get("model"):
                raise ValueError(
                    f"Every agent in team {name!r} must define role and model."
                )
    return teams


def usage_values(response):
    usage = (response.info or {}).get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    total_tokens = int(
        usage.get("total_tokens", prompt_tokens + completion_tokens) or 0
    )
    return prompt_tokens, completion_tokens, total_tokens


def response_content(response):
    msgs = getattr(response, "msgs", None) or []
    if not msgs:
        return ""
    content = getattr(msgs[0], "content", "")
    return content.strip() if content else ""


def timestamped_output_path(path):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    suffix = path.suffix or ".csv"
    return path.with_name(f"{path.stem}_{timestamp}{suffix}")


def build_agents(team, search_tool, models):
    agents = []
    for config in team["agents"]:
        model_type = config["model"]
        if model_type not in models:
            models[model_type] = ModelFactory.create(
                model_platform=ModelPlatformType.GEMINI,
                model_type=model_type,
                model_config_dict={},
            )
        agents.append(
            {
                "role": config["role"],
                "agent": ChatAgent(model=models[model_type], tools=[search_tool]),
            }
        )
    return agents


def run_task(task, instruction, team, agents):
    for entry in agents:
        entry["agent"].reset()

    question = task["question"]
    task_id = task["task_id"]
    previous_response = ""
    prompt_tokens = completion_tokens = total_tokens = llm_calls = 0
    t0 = time.perf_counter()

    for index, entry in enumerate(agents):
        role = entry["role"]
        if index == 0:
            prompt = (
                f"{instruction}\n\n"
                f"Act as the {role}. Search the web as needed and answer the question. "
                "End with exactly one line in this form:\n"
                "FINAL ANSWER: <short answer>\n\n"
                f"Question: {question}"
            )
        else:
            prompt = (
                f"{instruction}\n\n"
                f"Act as the {role}. Independently verify the previous agent's "
                "research using web search as needed. Correct any errors and give "
                "the final answer. End with exactly one line in this form:\n"
                "FINAL ANSWER: <short answer>\n\n"
                f"Question: {question}\n\n"
                f"Previous agent's response:\n{previous_response}"
            )

        previous_response = ""
        for attempt in range(3):
            response = entry["agent"].step(prompt)
            llm_calls += 1
            used_prompt, used_completion, used_total = usage_values(response)
            prompt_tokens += used_prompt
            completion_tokens += used_completion
            total_tokens += used_total

            previous_response = response_content(response)
            if previous_response:
                break
            print(
                f"Warning: {team['name']} / {task_id} / {role} returned "
                f"an empty response (attempt {attempt + 1}/3)"
            )

    elapsed = time.perf_counter() - t0
    if task_id in KEY:
        grade_result = grade(task_id, previous_response)
    else:
        grade_result = {
            "status": "needs_review",
            "final": "",
            "reason": "task ID is not present in the answer key",
        }

    return {
        "task_id": task_id,
        "mode": team["name"],
        "question": question,
        "response": previous_response.strip(),
        "turns": len(agents),
        "llm_calls": llm_calls,
        "human_interventions": 0,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "agent_latency_s": round(elapsed, 3),
        "total_latency_s": round(elapsed, 3),
        "grade_status": grade_result["status"],
        "grade_final": grade_result["final"],
        "grade_reason": grade_result["reason"],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare configurable web-search agent teams on the task set."
    )
    parser.add_argument("--tasks-file", default=None, help="JSON or CSV task file")
    parser.add_argument("--task-ids", nargs="+", default=None)
    task_set_group = parser.add_mutually_exclusive_group()
    task_set_group.add_argument(
        "--easy-only", action="store_true", help="Run only the standard T01-T15 tasks"
    )
    task_set_group.add_argument(
        "--hard-only", action="store_true", help="Run only the hard H01-H10 tasks"
    )
    task_set_group.add_argument(
        "--extra-hard-only",
        action="store_true",
        help="Run only the extra-hard E01-E10 tasks",
    )
    parser.add_argument(
        "--teams-file",
        default=None,
        help="JSON file containing {\"teams\": [{\"name\", \"agents\": [{\"role\", \"model\"}]}]}",
    )
    parser.add_argument("--output", default="results/runtest_results.csv")
    parser.add_argument("--evaluation-dir", default="results/evaluation")
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Write graded results without running evaluate.py and generating plots",
    )
    args = parser.parse_args()

    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("Set GEMINI_API_KEY in your environment or .env file.")

    instruction, tasks = load_tasks(args.tasks_file)
    if args.easy_only:
        tasks = [task for task in tasks if task["task_id"].startswith("T")]
    elif args.hard_only:
        tasks = [task for task in tasks if task["task_id"].startswith("H")]
    elif args.extra_hard_only:
        tasks = [task for task in tasks if task["task_id"].startswith("E")]
    if args.task_ids:
        selected_ids = set(args.task_ids)
        tasks = [task for task in tasks if task["task_id"] in selected_ids]
    if not tasks:
        raise ValueError("No tasks selected; check the task file and --task-ids.")

    teams = load_teams(args.teams_file)
    search_tool = SearchToolkit().search_duckduckgo
    models = {}
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path
    output_path = timestamped_output_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output_path.open("x", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for team in teams:
            agents = build_agents(team, search_tool, models)
            for task in tasks:
                row = run_task(task, instruction, team, agents)
                writer.writerow(row)
                output_file.flush()
                count += 1
                print(
                    f"{team['name']} / {task['task_id']}: "
                    f"{row['grade_status']}, {row['total_tokens']} tokens, "
                    f"{row['agent_latency_s']:.2f}s"
                )

    print(f"\nSaved {count} graded runs to {output_path}")
    if not args.skip_evaluation:
        evaluation_dir = Path(args.evaluation_dir)
        if not evaluation_dir.is_absolute():
            evaluation_dir = Path.cwd() / evaluation_dir
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "evaluate.py"),
                str(output_path),
                "--out-dir",
                str(evaluation_dir),
            ],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
