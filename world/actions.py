"""
Action space & execution layer.

Every action is a pure function:  execute(world, **kwargs) -> (success, message)
The agent calls actions by name; the harness dispatches here.
"""
from __future__ import annotations
from typing import Callable, Any
from world.grid import GridWorld, Direction, DELTA, TURN_LEFT, TURN_RIGHT, WorldObject


ActionResult = tuple[bool, str]   # (success, feedback_message)


# ---------------------------------------------------------------------------
# Individual action implementations
# ---------------------------------------------------------------------------

def _move_forward(world: GridWorld) -> ActionResult:
    cx, cy = world.agent_pos
    dc, dr = DELTA[world.agent_facing]
    nx, ny = cx + dc, cy + dr
    if world.is_passable(nx, ny):
        world.agent_pos = (nx, ny)
        objs = world.objects_at(nx, ny)
        msg = f"Moved {world.agent_facing.value} to ({nx},{ny})."
        if objs:
            msg += f" You see: {', '.join(o.describe() for o in objs)}."
        return True, msg
    tile = world.tile_at(nx, ny)
    return False, f"Cannot move {world.agent_facing.value}: blocked by {tile.value}."


def _turn_left(world: GridWorld) -> ActionResult:
    world.agent_facing = TURN_LEFT[world.agent_facing]
    return True, f"Turned left. Now facing {world.agent_facing.value}."


def _turn_right(world: GridWorld) -> ActionResult:
    world.agent_facing = TURN_RIGHT[world.agent_facing]
    return True, f"Turned right. Now facing {world.agent_facing.value}."


def _look_around(world: GridWorld) -> ActionResult:
    obs = world.get_observation()
    notable = obs["notable_objects"]
    if not notable:
        return True, "You look around. Nothing of note is visible."
    parts = [f"{o['description']} at relative ({o['rel'][0]},{o['rel'][1]})" for o in notable]
    return True, "You look around and see: " + "; ".join(parts) + "."


def _pick_up(world: GridWorld, target: str) -> ActionResult:
    cx, cy = world.agent_pos
    objs = world.objects_at(cx, cy)
    for obj in objs:
        if obj.name == target or target in obj.name:
            if not obj.pickable:
                return False, f"The {obj.name} cannot be picked up."
            world.remove_object(cx, cy, obj.name)
            world.inventory.append(obj)
            return True, f"Picked up {obj.describe()}."
    return False, f"No '{target}' here to pick up."


def _drop(world: GridWorld, target: str) -> ActionResult:
    for i, obj in enumerate(world.inventory):
        if obj.name == target or target in obj.name:
            world.inventory.pop(i)
            cx, cy = world.agent_pos
            world.add_object(cx, cy, obj)
            return True, f"Dropped {obj.describe()} at ({cx},{cy})."
    return False, f"'{target}' not in inventory."


def _interact(world: GridWorld, target: str) -> ActionResult:
    """Generic interact — used for doors, chests, levers, NPCs, etc."""
    cx, cy = world.agent_pos
    # also check the cell in front
    dc, dr = DELTA[world.agent_facing]
    candidates = [(cx, cy), (cx + dc, cy + dr)]
    for col, row in candidates:
        for obj in world.objects_at(col, row):
            if obj.name == target or target in obj.name:
                if not obj.interactable:
                    return False, f"The {obj.name} cannot be interacted with."
                # Dispatch per object type
                return _handle_interaction(world, obj, col, row)
    # also check inventory items
    for obj in world.inventory:
        if obj.name == target or target in obj.name:
            return True, f"You examine {obj.describe()} in your inventory."
    return False, f"No '{target}' nearby to interact with."


def _handle_interaction(world: GridWorld, obj: WorldObject, col: int, row: int) -> ActionResult:
    kind = obj.state.get("type", obj.name)

    if "door" in kind:
        locked = obj.state.get("locked", False)
        open_ = obj.state.get("open", False)
        if locked:
            # check inventory for matching key
            key_colour = obj.colour
            for inv_obj in world.inventory:
                if "key" in inv_obj.name and inv_obj.colour == key_colour:
                    obj.state["locked"] = False
                    obj.state["open"] = True
                    obj.blocking = False
                    return True, f"Used the {inv_obj.describe()} to unlock and open the {obj.describe()}!"
            return False, f"The {obj.describe()} is locked. You need a matching key."
        elif not open_:
            obj.state["open"] = True
            obj.blocking = False
            return True, f"Opened the {obj.describe()}."
        else:
            obj.state["open"] = False
            obj.blocking = True
            return True, f"Closed the {obj.describe()}."

    if "chest" in kind:
        if obj.state.get("open", False):
            contents = obj.state.get("contents", [])
            return True, f"The chest is already open. Contents: {contents or 'empty'}."
        obj.state["open"] = True
        contents = obj.state.get("contents", [])
        return True, f"Opened the chest! Contents: {contents or 'empty'}."

    if "lever" in kind or "switch" in kind:
        current = obj.state.get("on", False)
        obj.state["on"] = not current
        state_str = "ON" if obj.state["on"] else "OFF"
        return True, f"Toggled the {obj.name}: now {state_str}."

    return True, f"You interact with {obj.describe()}. Nothing special happens."


def _wait(world: GridWorld) -> ActionResult:
    return True, "You wait a moment."


def _inspect(world: GridWorld, target: str) -> ActionResult:
    """Detailed inspection of an object."""
    cx, cy = world.agent_pos
    dc, dr = DELTA[world.agent_facing]
    candidates = [(cx, cy), (cx + dc, cy + dr)]
    for col, row in candidates:
        for obj in world.objects_at(col, row):
            if obj.name == target or target in obj.name:
                detail = f"{obj.describe()} [pickable:{obj.pickable}, blocking:{obj.blocking}]"
                if obj.state:
                    detail += f" State: {obj.state}"
                return True, f"Inspecting {detail}."
    for obj in world.inventory:
        if obj.name == target or target in obj.name:
            return True, f"In your inventory: {obj.describe()}."
    return False, f"Cannot find '{target}' to inspect."


# ---------------------------------------------------------------------------
# Action registry
# ---------------------------------------------------------------------------
ACTION_REGISTRY: dict[str, dict] = {
    "move_forward": {
        "description": "Move one step in the direction you are facing.",
        "params": [],
        "fn": lambda world, **kw: _move_forward(world),
    },
    "turn_left": {
        "description": "Rotate 90° to the left.",
        "params": [],
        "fn": lambda world, **kw: _turn_left(world),
    },
    "turn_right": {
        "description": "Rotate 90° to the right.",
        "params": [],
        "fn": lambda world, **kw: _turn_right(world),
    },
    "look_around": {
        "description": "Survey your visible surroundings and list notable objects.",
        "params": [],
        "fn": lambda world, **kw: _look_around(world),
    },
    "pick_up": {
        "description": "Pick up an object at your current position.",
        "params": ["target"],
        "fn": lambda world, **kw: _pick_up(world, kw["target"]),
    },
    "drop": {
        "description": "Drop an inventory item at your current position.",
        "params": ["target"],
        "fn": lambda world, **kw: _drop(world, kw["target"]),
    },
    "interact": {
        "description": "Interact with a nearby object (open door, flip lever, open chest …).",
        "params": ["target"],
        "fn": lambda world, **kw: _interact(world, kw["target"]),
    },
    "inspect": {
        "description": "Get detailed information about a nearby or inventory object.",
        "params": ["target"],
        "fn": lambda world, **kw: _inspect(world, kw["target"]),
    },
    "wait": {
        "description": "Do nothing for one step.",
        "params": [],
        "fn": lambda world, **kw: _wait(world),
    },
}


def execute_action(world: GridWorld, action_name: str, **kwargs) -> ActionResult:
    """Dispatch an action by name, update step counter, record message."""
    world.messages = []
    world.step_count += 1
    entry = ACTION_REGISTRY.get(action_name)
    if entry is None:
        msg = f"Unknown action '{action_name}'. Valid: {list(ACTION_REGISTRY)}."
        world.messages.append(msg)
        return False, msg
    success, msg = entry["fn"](world, **kwargs)
    world.messages.append(msg)
    return success, msg


def action_schema_text() -> str:
    """Human-readable list of all actions for the LLM system prompt."""
    lines = ["Available actions (use exactly these names):"]
    for name, info in ACTION_REGISTRY.items():
        params = ", ".join(f'"{p}": <string>' for p in info["params"])
        param_str = f"  params: {{{params}}}" if params else "  params: none"
        lines.append(f'  - "{name}": {info["description"]}')
        lines.append(param_str)
    return "\n".join(lines)
