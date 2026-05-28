"""
2D Grid World Engine
Handles the physical simulation: tiles, objects, agent position, line-of-sight.
"""
from __future__ import annotations
import copy
import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Tile types
# ---------------------------------------------------------------------------
class Tile(Enum):
    EMPTY  = "."
    WALL   = "#"
    DOOR   = "D"   # passable when unlocked
    WATER  = "~"   # impassable
    GRASS  = ","


PASSABLE = {Tile.EMPTY, Tile.DOOR, Tile.GRASS}


# ---------------------------------------------------------------------------
# Objects that can sit on tiles
# ---------------------------------------------------------------------------
@dataclass
class WorldObject:
    name: str            # e.g. "key", "red_cube", "chest"
    symbol: str          # single char for map display
    colour: str = "white"
    pickable: bool = False
    blocking: bool = False
    interactable: bool = False
    state: dict = field(default_factory=dict)

    def describe(self) -> str:
        parts = [f"a {self.colour} {self.name}"]
        if self.state:
            parts.append(f"(state: {self.state})")
        return " ".join(parts)


# ---------------------------------------------------------------------------
# Facing directions & movement deltas
# ---------------------------------------------------------------------------
class Direction(Enum):
    NORTH = "north"
    EAST  = "east"
    SOUTH = "south"
    WEST  = "west"


DELTA: dict[Direction, tuple[int, int]] = {
    Direction.NORTH: (0, -1),
    Direction.EAST:  (1,  0),
    Direction.SOUTH: (0,  1),
    Direction.WEST:  (-1, 0),
}

TURN_LEFT = {
    Direction.NORTH: Direction.WEST,
    Direction.WEST:  Direction.SOUTH,
    Direction.SOUTH: Direction.EAST,
    Direction.EAST:  Direction.NORTH,
}
TURN_RIGHT = {v: k for k, v in TURN_LEFT.items()}


# ---------------------------------------------------------------------------
# Grid World
# ---------------------------------------------------------------------------
class GridWorld:
    """
    A 2-D tile-based world.

    Coordinate system: (col, row) with (0,0) at top-left.
    """

    def __init__(self, width: int, height: int):
        self.width  = width
        self.height = height

        # tile map
        self._tiles: list[list[Tile]] = [
            [Tile.EMPTY] * width for _ in range(height)
        ]
        # objects keyed by (col, row)
        self._objects: dict[tuple[int, int], list[WorldObject]] = {}

        # agent state
        self.agent_pos: tuple[int, int] = (1, 1)
        self.agent_facing: Direction = Direction.EAST
        self.inventory: list[WorldObject] = []

        # bookkeeping
        self.step_count: int = 0
        self.messages: list[str] = []   # feedback from the last action

    # ------------------------------------------------------------------
    # Map builders
    # ------------------------------------------------------------------
    def set_tile(self, col: int, row: int, tile: Tile):
        self._tiles[row][col] = tile

    def add_object(self, col: int, row: int, obj: WorldObject):
        self._objects.setdefault((col, row), []).append(obj)

    def remove_object(self, col: int, row: int, name: str) -> Optional[WorldObject]:
        objs = self._objects.get((col, row), [])
        for i, o in enumerate(objs):
            if o.name == name:
                return objs.pop(i)
        return None

    def tile_at(self, col: int, row: int) -> Tile:
        if 0 <= col < self.width and 0 <= row < self.height:
            return self._tiles[row][col]
        return Tile.WALL   # out of bounds = wall

    def objects_at(self, col: int, row: int) -> list[WorldObject]:
        return list(self._objects.get((col, row), []))

    def is_passable(self, col: int, row: int) -> bool:
        if not (0 <= col < self.width and 0 <= row < self.height):
            return False
        tile = self._tiles[row][col]
        if tile not in PASSABLE:
            return False
        for obj in self.objects_at(col, row):
            if obj.blocking:
                return False
        return True

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def get_observation(self, vision_radius: int = 5) -> dict[str, Any]:
        """
        Return a structured observation centred on the agent.
        Includes:
          - agent position / facing / inventory
          - a 2-D view of tiles & objects within vision_radius
          - list of visible notable objects with positions
          - adjacent-cell summaries (N/E/S/W)
        """
        cx, cy = self.agent_pos
        visible_cells: list[dict] = []
        notable: list[dict] = []

        for row in range(max(0, cy - vision_radius), min(self.height, cy + vision_radius + 1)):
            for col in range(max(0, cx - vision_radius), min(self.width, cx + vision_radius + 1)):
                dist = math.hypot(col - cx, row - cy)
                if dist > vision_radius:
                    continue
                tile = self.tile_at(col, row)
                objs = self.objects_at(col, row)
                cell: dict[str, Any] = {
                    "pos": (col, row),
                    "tile": tile.value,
                    "objects": [o.name for o in objs],
                }
                visible_cells.append(cell)
                for o in objs:
                    notable.append({
                        "name": o.name,
                        "colour": o.colour,
                        "pos": (col, row),
                        "rel": (col - cx, row - cy),
                        "description": o.describe(),
                    })

        # adjacent cells
        adjacent = {}
        for d in Direction:
            dc, dr = DELTA[d]
            nc, nr = cx + dc, cy + dr
            tile = self.tile_at(nc, nr)
            objs = self.objects_at(nc, nr)
            adjacent[d.value] = {
                "tile": tile.value,
                "passable": self.is_passable(nc, nr),
                "objects": [o.name for o in objs],
            }

        return {
            "step": self.step_count,
            "agent_pos": self.agent_pos,
            "agent_facing": self.agent_facing.value,
            "inventory": [o.name for o in self.inventory],
            "visible_cells": visible_cells,
            "notable_objects": notable,
            "adjacent": adjacent,
            "messages": list(self.messages),
        }

    # ------------------------------------------------------------------
    # Render (ASCII)
    # ------------------------------------------------------------------
    def render(self, vision_radius: int = 5) -> str:
        cx, cy = self.agent_pos
        lines = []
        for row in range(self.height):
            line_chars = []
            for col in range(self.width):
                dist = math.hypot(col - cx, row - cy)
                if dist > vision_radius:
                    line_chars.append(" ")
                    continue
                if (col, row) == self.agent_pos:
                    facing_sym = {
                        Direction.NORTH: "^",
                        Direction.EAST:  ">",
                        Direction.SOUTH: "v",
                        Direction.WEST:  "<",
                    }[self.agent_facing]
                    line_chars.append(facing_sym)
                elif self._objects.get((col, row)):
                    line_chars.append(self._objects[(col, row)][-1].symbol)
                else:
                    line_chars.append(self._tiles[row][col].value)
            lines.append("".join(line_chars))
        status = (
            f"Step:{self.step_count:3d}  "
            f"Pos:({cx},{cy})  "
            f"Facing:{self.agent_facing.value:<5}  "
            f"Inventory:[{', '.join(o.name for o in self.inventory) or 'empty'}]"
        )
        return "\n".join(lines) + "\n" + status
