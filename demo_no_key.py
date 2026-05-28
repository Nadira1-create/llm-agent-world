"""
demo_no_key.py — run the agent harness WITHOUT an API key.

Uses a BFS-based heuristic agent to demonstrate the full perception-action
loop end-to-end.

Scenarios:
  - find_red_cube   ✓ solved by heuristic (pure navigation + pick-up)
  - key_and_door    requires LLM reasoning (multi-step sequencing with locked door)
  - explore_dungeon requires LLM reasoning (collect items + portal interaction)

The heuristic agent proves the harness, world engine, and action dispatcher all
work correctly.  For the full experience (and to see the LLM reason through
locked-door puzzles) use run.py with an API key.

Usage:
    python demo_no_key.py
    python demo_no_key.py --scenario find_red_cube
"""
from __future__ import annotations
import argparse
import random
from world.grid import GridWorld, Direction
from world.actions import execute_action, ACTION_REGISTRY
from tasks.scenarios import load_scenario, SCENARIOS


# ---------------------------------------------------------------------------
# Simple heuristic agent (no LLM)
# ---------------------------------------------------------------------------

class HeuristicAgent:
    """
    Heuristic agent with BFS-based pathfinding.
    Builds a partial map from observations and navigates intelligently.
    Priority: pick up visible items → BFS toward known objects → systematic exploration.
    """

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)
        self._visited: set = set()
        self._passable: dict = {}       # (col,row) -> bool, known cells
        self._known_objects: dict = {}  # (col,row) -> name
        self._path: list = []           # current planned path (directions)
        self._facing_dir = {
            "north": (0, -1), "east": (1, 0), "south": (0, 1), "west": (-1, 0)
        }

    def decide(self, obs: dict, goal: str) -> dict:
        pos = tuple(obs["agent_pos"])
        facing = obs["agent_facing"]
        adjacent = obs["adjacent"]
        notable = obs["notable_objects"]

        # Update our map from observation
        self._visited.add(pos)
        for d, info in adjacent.items():
            dc, dr = self._facing_dir[d]
            npos = (pos[0] + dc, pos[1] + dr)
            self._passable[npos] = info["passable"]
        for obj in notable:
            opos = tuple(obj["pos"])
            self._known_objects[opos] = obj["name"]

        # 1. If object at current position → pick up or interact
        for obj in notable:
            if tuple(obj["rel"]) == (0, 0):
                if "key" in obj["name"] or "potion" in obj["name"] or "scroll" in obj["name"] \
                        or "sword" in obj["name"] or "orb" in obj["name"] or "cube" in obj["name"]:
                    return {"action": "pick_up", "params": {"target": obj["name"]},
                            "reasoning": f"Object at my position, picking up {obj['name']}"}
                return {"action": "interact", "params": {"target": obj["name"]},
                        "reasoning": f"Interacting with {obj['name']} at my position"}

        inventory = obs["inventory"]

        # 2. Adjacent object → if it's a door and we have a key, interact; else walk onto pickables
        for obj in notable:
            rx, ry = obj["rel"]
            if abs(rx) + abs(ry) == 1:
                opos = tuple(obj["pos"])
                if "door" in obj["name"] or "chest" in obj["name"] or "portal" in obj["name"]:
                    # interact directly (need to be facing it)
                    return {"action": "interact", "params": {"target": obj["name"]},
                            "reasoning": f"Adjacent to {obj['name']}, interacting"}
                # for pickable items: walk onto them
                path = self._bfs(pos, opos)
                if path:
                    self._path = path
                    return self._follow_path(pos, facing, adjacent)

        # 3. If we have a planned path, follow it
        if self._path:
            return self._follow_path(pos, facing, adjacent)

        # 4. Plan path to nearest known object
        if self._known_objects:
            target_pos = min(self._known_objects.keys(),
                             key=lambda p: abs(p[0]-pos[0]) + abs(p[1]-pos[1]))
            path = self._bfs(pos, target_pos)
            if path:
                self._path = path
                return self._follow_path(pos, facing, adjacent)

        # 5. Explore: go to nearest unvisited reachable cell
        unvisited = [p for p, passable in self._passable.items()
                     if passable and p not in self._visited]
        if unvisited:
            target = min(unvisited, key=lambda p: abs(p[0]-pos[0]) + abs(p[1]-pos[1]))
            path = self._bfs(pos, target)
            if path:
                self._path = path
                return self._follow_path(pos, facing, adjacent)

        # 6. Fallback: move forward or turn
        if adjacent[facing]["passable"]:
            return {"action": "move_forward", "params": {}, "reasoning": "Moving forward to explore"}
        for d in ["east", "south", "west", "north"]:
            if adjacent[d]["passable"]:
                return {"action": "turn_right", "params": {}, "reasoning": "Turning to find a path"}
        return {"action": "wait", "params": {}, "reasoning": "Stuck"}

    def _bfs(self, start: tuple, goal: tuple) -> list:
        """Return list of direction strings from start toward goal."""
        from collections import deque
        queue = deque([(start, [])])
        visited = {start}
        dirs = [("north", (0,-1)), ("east", (1,0)), ("south", (0,1)), ("west", (-1,0))]
        while queue:
            pos, path = queue.popleft()
            if pos == goal:
                return path
            if len(path) > 40:
                continue
            for d_name, (dc, dr) in dirs:
                npos = (pos[0]+dc, pos[1]+dr)
                if npos in visited:
                    continue
                # only traverse known-passable cells or the goal itself
                if npos != goal and self._passable.get(npos, True) == False:
                    continue
                visited.add(npos)
                queue.append((npos, path + [d_name]))
        return []

    def _follow_path(self, pos: tuple, facing: str, adjacent: dict) -> dict:
        if not self._path:
            return {"action": "wait", "params": {}, "reasoning": "No path"}
        desired = self._path[0]
        if facing == desired:
            if adjacent[facing]["passable"]:
                self._path.pop(0)
                return {"action": "move_forward", "params": {},
                        "reasoning": f"Following planned path ({len(self._path)} steps left)"}
            else:
                self._path = []  # path blocked, replan next turn
                return {"action": "turn_right", "params": {}, "reasoning": "Path blocked, replanning"}
        # need to turn toward desired
        return {"action": "turn_right", "params": {},
                "reasoning": f"Turning to face {desired}"}

    def reset(self):
        self._visited = set()
        self._passable = {}
        self._known_objects = {}
        self._path = []


# ---------------------------------------------------------------------------
# Run loop (mirrors run.py but uses HeuristicAgent)
# ---------------------------------------------------------------------------

RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[32m"
YELLOW = "\033[33m"
CYAN   = "\033[36m"
RED    = "\033[31m"
GREY   = "\033[90m"


def run_demo(scenario_name: str, max_steps: int = 120):
    print(f"\n{CYAN}{BOLD}{'═'*60}")
    print(f"  DEMO (heuristic agent, no API key)")
    print(f"  Scenario: {scenario_name}")
    print(f"{'═'*60}{RESET}")

    world, goal, goal_checker = load_scenario(scenario_name)
    agent = HeuristicAgent()

    print(f"\n{BOLD}GOAL:{RESET} {goal}\n")

    for step in range(1, max_steps + 1):
        print(f"\n{GREY}" + world.render() + f"{RESET}")
        obs = world.get_observation()
        decision = agent.decide(obs, goal)

        action = decision["action"]
        params  = decision["params"]
        reasoning = decision["reasoning"]

        ok, feedback = execute_action(world, action, **params)
        status = f"{GREEN}✓{RESET}" if ok else f"{RED}✗{RESET}"
        print(f"{BOLD}Step {step:3d}{RESET}  {status}  {YELLOW}{action}{RESET}")
        print(f"         {GREY}{reasoning}{RESET}")
        print(f"         {feedback}")

        done, done_msg = goal_checker(world)
        if done:
            print(f"\n{GREY}" + world.render() + f"{RESET}")
            print(f"\n{GREEN}{BOLD}{'═'*60}")
            print(f"  {done_msg}")
            print(f"  Completed in {step} steps.")
            print(f"{'═'*60}{RESET}\n")
            return True

    print(f"\n{RED}{BOLD}Max steps reached.{RESET}\n")
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", "-s", default="find_red_cube",
                        choices=list(SCENARIOS))
    parser.add_argument("--max-steps", "-m", type=int, default=120)
    args = parser.parse_args()
    run_demo(args.scenario, args.max_steps)
