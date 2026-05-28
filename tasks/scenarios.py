"""
Scenario definitions.

Each scenario returns:
  - a fully-configured GridWorld
  - a goal string (shown to the agent)
  - a goal_checker(world) -> (done: bool, message: str)
"""
from __future__ import annotations
from world.grid import GridWorld, Tile, WorldObject, Direction


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _border_walls(world: GridWorld):
    """Fill the perimeter with wall tiles."""
    for col in range(world.width):
        world.set_tile(col, 0, Tile.WALL)
        world.set_tile(col, world.height - 1, Tile.WALL)
    for row in range(world.height):
        world.set_tile(0, row, Tile.WALL)
        world.set_tile(world.width - 1, row, Tile.WALL)


def _hwall(world: GridWorld, row: int, col_start: int, col_end: int):
    for c in range(col_start, col_end + 1):
        world.set_tile(c, row, Tile.WALL)


def _vwall(world: GridWorld, col: int, row_start: int, row_end: int):
    for r in range(row_start, row_end + 1):
        world.set_tile(col, r, Tile.WALL)


# ---------------------------------------------------------------------------
# Scenario 1 — "Find the Red Cube"
# ---------------------------------------------------------------------------

def scenario_find_red_cube() -> tuple[GridWorld, str, object]:
    world = GridWorld(15, 10)
    _border_walls(world)

    # a few internal walls to make it interesting
    _hwall(world, 4, 2, 7)
    _hwall(world, 6, 5, 12)
    _vwall(world, 8, 1, 4)

    world.agent_pos = (2, 2)
    world.agent_facing = Direction.EAST

    cube = WorldObject("red_cube", "R", colour="red", pickable=True)
    world.add_object(11, 8, cube)

    goal = (
        "Find the RED CUBE and pick it up. "
        "The cube is somewhere in the room — explore until you find it."
    )

    def goal_checker(w: GridWorld):
        for obj in w.inventory:
            if obj.name == "red_cube":
                return True, "🎉 Goal achieved! You picked up the red cube."
        return False, ""

    return world, goal, goal_checker


# ---------------------------------------------------------------------------
# Scenario 2 — "Find the Key and Open the Door"
# ---------------------------------------------------------------------------

def scenario_key_and_door() -> tuple[GridWorld, str, object]:
    world = GridWorld(18, 12)
    _border_walls(world)

    # divide into two rooms with a door in the middle wall
    _vwall(world, 9, 1, 5)
    _vwall(world, 9, 7, 10)
    # door gap at row 6, col 9 — we place a door object there
    world.set_tile(9, 6, Tile.EMPTY)

    # key in first room
    key = WorldObject("blue_key", "k", colour="blue", pickable=True)
    world.add_object(3, 8, key)

    # door
    door = WorldObject(
        "blue_door", "D", colour="blue",
        blocking=True, interactable=True,
        state={"type": "door", "locked": True, "open": False},
    )
    world.add_object(9, 6, door)

    # treasure in second room
    treasure = WorldObject("treasure_chest", "T", colour="gold", interactable=True,
                           state={"type": "chest", "open": False, "contents": ["100 gold coins"]})
    world.add_object(14, 6, treasure)

    world.agent_pos = (2, 2)
    world.agent_facing = Direction.SOUTH

    goal = (
        "Find the BLUE KEY, then use it to unlock the BLUE DOOR, "
        "and finally open the TREASURE CHEST on the other side."
    )

    def goal_checker(w: GridWorld):
        # find the chest object anywhere in the world
        for pos, objs in w._objects.items():
            for obj in objs:
                if obj.name == "treasure_chest" and obj.state.get("open"):
                    return True, "🎉 Goal achieved! You opened the treasure chest!"
        return False, ""

    return world, goal, goal_checker


# ---------------------------------------------------------------------------
# Scenario 3 — "Explore and Map the Dungeon"
# ---------------------------------------------------------------------------

def scenario_explore_dungeon() -> tuple[GridWorld, str, object]:
    world = GridWorld(20, 15)
    _border_walls(world)

    # maze-like rooms
    walls = [
        (5, 1, 5, 6), (5, 8, 5, 13),
        (10, 3, 10, 11),
        (15, 1, 15, 5), (15, 9, 15, 13),
        (2, 7, 4, 7), (6, 7, 9, 7),
    ]
    for (c, rs, ce, re) in [(r[0], r[1], r[0], r[3]) if r[0] == r[2] else (r[0], r[1], r[2], r[1]) for r in walls]:
        pass  # replaced below for clarity

    # horizontal walls
    _hwall(world, 7, 2, 4)
    _hwall(world, 7, 6, 9)
    _hwall(world, 4, 11, 14)
    # vertical walls
    _vwall(world, 5, 1, 6)
    _vwall(world, 5, 8, 13)
    _vwall(world, 10, 3, 10)
    _vwall(world, 10, 12, 13)
    _vwall(world, 15, 1, 5)
    _vwall(world, 15, 9, 13)

    # scatter interesting objects
    items = [
        (3,  3,  WorldObject("ancient_scroll", "s", colour="yellow", pickable=True)),
        (7,  2,  WorldObject("iron_sword",     "†", colour="grey",   pickable=True)),
        (12, 5,  WorldObject("healing_potion", "p", colour="red",    pickable=True)),
        (17, 3,  WorldObject("magic_orb",      "O", colour="purple", pickable=True)),
        (3,  11, WorldObject("skeleton",       "X", colour="white",  interactable=True,
                             state={"type": "npc", "alive": False})),
        (16, 11, WorldObject("exit_portal",    "E", colour="cyan",   interactable=True,
                             state={"type": "portal"})),
    ]
    for col, row, obj in items:
        world.add_object(col, row, obj)

    world.agent_pos = (2, 2)
    world.agent_facing = Direction.EAST

    # track which rooms visited (by quadrant)
    goal = (
        "Explore the dungeon and collect at least 3 items, "
        "then reach the EXIT PORTAL (cyan 'E') and interact with it."
    )

    def goal_checker(w: GridWorld):
        has_3 = len(w.inventory) >= 3
        # check if agent interacted with portal (we check position proximity + inventory as proxy,
        # actually track via portal state)
        for pos, objs in w._objects.items():
            for obj in objs:
                if obj.name == "exit_portal" and obj.state.get("activated"):
                    if has_3:
                        return True, "🎉 Goal achieved! You escaped the dungeon with 3 items!"
                    return False, "You reached the portal but need at least 3 items."
        # also check if agent is standing on portal and has items
        cx, cy = w.agent_pos
        for obj in w.objects_at(cx, cy):
            if obj.name == "exit_portal":
                return False, "Interact with the portal to escape!"
        return False, ""

    return world, goal, goal_checker


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
SCENARIOS: dict[str, tuple] = {
    "find_red_cube":   scenario_find_red_cube,
    "key_and_door":    scenario_key_and_door,
    "explore_dungeon": scenario_explore_dungeon,
}


def load_scenario(name: str):
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Available: {list(SCENARIOS)}")
    return SCENARIOS[name]()
