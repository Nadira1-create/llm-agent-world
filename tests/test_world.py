"""
Unit tests — no API key required.
Tests the world engine, action space, and scenario goal checkers.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from world.grid import GridWorld, Tile, WorldObject, Direction
from world.actions import execute_action
from tasks.scenarios import load_scenario


# ---------------------------------------------------------------------------
# GridWorld basics
# ---------------------------------------------------------------------------

def make_simple_world():
    w = GridWorld(10, 10)
    for col in range(10):
        w.set_tile(col, 0, Tile.WALL)
        w.set_tile(col, 9, Tile.WALL)
    for row in range(10):
        w.set_tile(0, row, Tile.WALL)
        w.set_tile(9, row, Tile.WALL)
    w.agent_pos = (2, 2)
    w.agent_facing = Direction.EAST
    return w


def test_move_forward():
    w = make_simple_world()
    ok, msg = execute_action(w, "move_forward")
    assert ok
    assert w.agent_pos == (3, 2)


def test_move_into_wall():
    w = make_simple_world()
    w.agent_pos = (1, 1)
    w.agent_facing = Direction.NORTH
    ok, msg = execute_action(w, "move_forward")
    assert not ok
    assert w.agent_pos == (1, 1)


def test_turn_left():
    w = make_simple_world()
    w.agent_facing = Direction.EAST
    execute_action(w, "turn_left")
    assert w.agent_facing == Direction.NORTH


def test_turn_right():
    w = make_simple_world()
    w.agent_facing = Direction.NORTH
    execute_action(w, "turn_right")
    assert w.agent_facing == Direction.EAST


def test_pick_up():
    w = make_simple_world()
    cube = WorldObject("cube", "C", colour="red", pickable=True)
    w.add_object(2, 2, cube)
    ok, msg = execute_action(w, "pick_up", target="cube")
    assert ok
    assert len(w.inventory) == 1
    assert w.inventory[0].name == "cube"
    assert not w.objects_at(2, 2)


def test_pick_up_not_pickable():
    w = make_simple_world()
    rock = WorldObject("rock", "o", pickable=False)
    w.add_object(2, 2, rock)
    ok, msg = execute_action(w, "pick_up", target="rock")
    assert not ok
    assert len(w.inventory) == 0


def test_drop():
    w = make_simple_world()
    key = WorldObject("key", "k", colour="gold", pickable=True)
    w.inventory.append(key)
    ok, msg = execute_action(w, "drop", target="key")
    assert ok
    assert len(w.inventory) == 0
    assert w.objects_at(2, 2)[0].name == "key"


def test_blocking_object():
    w = make_simple_world()
    box = WorldObject("box", "B", blocking=True)
    w.add_object(3, 2, box)
    w.agent_facing = Direction.EAST
    ok, msg = execute_action(w, "move_forward")
    assert not ok


def test_step_counter():
    w = make_simple_world()
    assert w.step_count == 0
    execute_action(w, "wait")
    execute_action(w, "wait")
    assert w.step_count == 2


def test_observation_structure():
    w = make_simple_world()
    obs = w.get_observation()
    assert "agent_pos" in obs
    assert "agent_facing" in obs
    assert "inventory" in obs
    assert "adjacent" in obs
    assert "notable_objects" in obs
    assert "visible_cells" in obs


def test_look_around():
    w = make_simple_world()
    cube = WorldObject("red_cube", "R", colour="red")
    w.add_object(3, 2, cube)
    ok, msg = execute_action(w, "look_around")
    assert ok
    assert "red_cube" in msg


def test_unknown_action():
    w = make_simple_world()
    ok, msg = execute_action(w, "fly_to_moon")
    assert not ok
    assert "Unknown action" in msg


# ---------------------------------------------------------------------------
# Door / key interaction
# ---------------------------------------------------------------------------

def test_door_locked_without_key():
    w = make_simple_world()
    door = WorldObject("blue_door", "D", colour="blue", blocking=True, interactable=True,
                       state={"type": "door", "locked": True, "open": False})
    w.add_object(3, 2, door)
    w.agent_facing = Direction.EAST
    ok, msg = execute_action(w, "interact", target="blue_door")
    assert not ok
    assert "locked" in msg.lower()


def test_door_unlock_with_key():
    w = make_simple_world()
    door = WorldObject("blue_door", "D", colour="blue", blocking=True, interactable=True,
                       state={"type": "door", "locked": True, "open": False})
    w.add_object(3, 2, door)
    key = WorldObject("blue_key", "k", colour="blue", pickable=True)
    w.inventory.append(key)
    w.agent_facing = Direction.EAST
    ok, msg = execute_action(w, "interact", target="blue_door")
    assert ok
    assert "unlock" in msg.lower() or "opened" in msg.lower()
    assert not door.blocking


# ---------------------------------------------------------------------------
# Scenario smoke tests (no LLM)
# ---------------------------------------------------------------------------

def test_scenario_find_red_cube_loads():
    world, goal, checker = load_scenario("find_red_cube")
    assert "red cube" in goal.lower() or "red_cube" in goal.lower()
    done, _ = checker(world)
    assert not done   # not done at start


def test_scenario_find_red_cube_goal():
    world, goal, checker = load_scenario("find_red_cube")
    # manually put the cube in inventory
    from world.grid import WorldObject
    world.inventory.append(WorldObject("red_cube", "R", colour="red"))
    done, msg = checker(world)
    assert done
    assert "red_cube" in msg.lower() or "goal" in msg.lower()


def test_scenario_key_and_door_loads():
    world, goal, checker = load_scenario("key_and_door")
    done, _ = checker(world)
    assert not done


def test_scenario_key_and_door_goal():
    world, goal, checker = load_scenario("key_and_door")
    # open the chest directly
    for pos, objs in world._objects.items():
        for obj in objs:
            if obj.name == "treasure_chest":
                obj.state["open"] = True
    done, msg = checker(world)
    assert done


def test_scenario_explore_dungeon_loads():
    world, goal, checker = load_scenario("explore_dungeon")
    done, _ = checker(world)
    assert not done


def test_render_output():
    world, _, _ = load_scenario("find_red_cube")
    rendered = world.render()
    assert ">" in rendered or "<" in rendered or "^" in rendered or "v" in rendered
    assert "Step" in rendered


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
