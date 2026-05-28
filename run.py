"""
Main run harness.

Usage:
    python run.py --scenario find_red_cube
    python run.py --scenario key_and_door --max-steps 80
    python run.py --scenario explore_dungeon --max-steps 120 --model claude-haiku-4-5-20251001
    python run.py --list-scenarios
"""
from __future__ import annotations
import argparse
import os
import sys
import time

from agent.llm_agent import LLMAgent
from tasks.scenarios import load_scenario, SCENARIOS
from world.actions import execute_action
from world.grid import GridWorld


# ---------------------------------------------------------------------------
# ANSI colours for terminal output
# ---------------------------------------------------------------------------
RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[32m"
YELLOW = "\033[33m"
CYAN   = "\033[36m"
RED    = "\033[31m"
GREY   = "\033[90m"


def _print_header(text: str, colour: str = CYAN):
    width = 70
    print(f"\n{colour}{BOLD}{'═' * width}")
    print(f"  {text}")
    print(f"{'═' * width}{RESET}")


def _print_step(step: int, action: str, params: dict, reasoning: str, feedback: str, success: bool):
    status = f"{GREEN}✓{RESET}" if success else f"{RED}✗{RESET}"
    param_str = f" {params}" if params else ""
    print(f"{BOLD}Step {step:3d}{RESET}  {status}  "
          f"{YELLOW}{action}{param_str}{RESET}")
    print(f"         {GREY}Reason: {reasoning}{RESET}")
    print(f"         Feedback: {feedback}")


# ---------------------------------------------------------------------------
# Run loop
# ---------------------------------------------------------------------------

def run(
    scenario_name: str,
    max_steps: int = 100,
    model: str = "claude-sonnet-4-20250514",
    delay: float = 0.0,
    verbose_map: bool = True,
    api_key: str | None = None,
):
    _print_header(f"LLM Agent  ▸  Scenario: {scenario_name}  ▸  Model: {model}")

    world, goal, goal_checker = load_scenario(scenario_name)
    agent = LLMAgent(model=model, api_key=api_key)

    print(f"\n{BOLD}GOAL:{RESET} {goal}\n")

    history: list[dict] = []   # for the run log

    for step in range(1, max_steps + 1):
        # --- render world ---
        if verbose_map:
            print(f"\n{GREY}" + world.render() + f"{RESET}")

        # --- observe ---
        obs = world.get_observation()

        # --- LLM decides ---
        try:
            decision = agent.decide(obs, goal)
        except Exception as e:
            print(f"{RED}LLM error: {e}{RESET}")
            break

        action_name = decision["action"]
        params      = decision["params"]
        reasoning   = decision["reasoning"]

        # --- execute ---
        success, feedback = execute_action(world, action_name, **params)
        _print_step(step, action_name, params, reasoning, feedback, success)

        history.append({
            "step": step,
            "pos": world.agent_pos,
            "action": action_name,
            "params": params,
            "reasoning": reasoning,
            "feedback": feedback,
            "success": success,
        })

        # --- check goal ---
        done, done_msg = goal_checker(world)
        if done:
            if verbose_map:
                print(f"\n{GREY}" + world.render() + f"{RESET}")
            _print_header(done_msg, GREEN)
            print(f"  Completed in {step} steps.\n")
            _print_summary(history)
            return True

        if delay > 0:
            time.sleep(delay)

    _print_header(f"Max steps ({max_steps}) reached without completing goal.", RED)
    _print_summary(history)
    return False


def _print_summary(history: list[dict]):
    print(f"\n{BOLD}── Run Summary ──{RESET}")
    action_counts: dict[str, int] = {}
    failures = 0
    for h in history:
        action_counts[h["action"]] = action_counts.get(h["action"], 0) + 1
        if not h["success"]:
            failures += 1
    print(f"  Total steps: {len(history)}")
    print(f"  Failed actions: {failures}")
    print(f"  Action breakdown: " + ", ".join(f"{k}×{v}" for k, v in sorted(action_counts.items())))
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="LLM Agent in a Virtual World")
    parser.add_argument(
        "--scenario", "-s",
        default="find_red_cube",
        help=f"Scenario name. One of: {list(SCENARIOS)}",
    )
    parser.add_argument(
        "--max-steps", "-m",
        type=int,
        default=100,
        help="Maximum agent steps before giving up (default: 100).",
    )
    parser.add_argument(
        "--model",
        default="claude-sonnet-4-20250514",
        help="Anthropic model string (default: claude-sonnet-4-20250514).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds to pause between steps (useful for watching, default: 0).",
    )
    parser.add_argument(
        "--no-map",
        action="store_true",
        help="Suppress the ASCII map render each step.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Anthropic API key (falls back to ANTHROPIC_API_KEY env var).",
    )
    parser.add_argument(
        "--list-scenarios",
        action="store_true",
        help="Print available scenarios and exit.",
    )

    args = parser.parse_args()

    if args.list_scenarios:
        print("Available scenarios:")
        for name in SCENARIOS:
            print(f"  {name}")
        return

    success = run(
        scenario_name=args.scenario,
        max_steps=args.max_steps,
        model=args.model,
        delay=args.delay,
        verbose_map=not args.no_map,
        api_key=args.api_key,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
