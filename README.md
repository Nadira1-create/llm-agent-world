# LLM Agent in a Virtual World

An autonomous LLM agent that perceives, reasons, and acts inside a 2-D grid world — built as a clean, extensible harness that wires Claude (or any Anthropic model) to a fully-simulated environment.

---

## Demo (no API key needed)

```bash
python demo_no_key.py --scenario find_red_cube
python demo_no_key.py --scenario key_and_door
```

This runs a deterministic heuristic agent through the same perception–action loop, so you can verify the whole system before adding your API key.

---

## Quick start with a real LLM

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...

# Simple task: find the red cube
python run.py --scenario find_red_cube

# Multi-step: get the key, unlock the door, open the chest
python run.py --scenario key_and_door --max-steps 80

# Exploration: collect items and reach the exit portal
python run.py --scenario explore_dungeon --max-steps 120

# Use a cheaper model
python run.py --scenario find_red_cube --model claude-haiku-4-5-20251001

# Slower playback (easier to watch)
python run.py --scenario key_and_door --delay 0.5
```

### All flags

| Flag | Default | Description |
|------|---------|-------------|
| `--scenario` | `find_red_cube` | Which scenario to run |
| `--max-steps` | `100` | Step budget before giving up |
| `--model` | `claude-sonnet-4-20250514` | Anthropic model string |
| `--delay` | `0.0` | Seconds between steps |
| `--no-map` | off | Suppress ASCII map per step |
| `--api-key` | env var | Explicit API key |
| `--list-scenarios` | — | Print available scenarios |

---

## Running the tests

No API key required:

```bash
python -m pytest tests/ -v
```

All 20 tests cover: movement, walls, turns, pick-up/drop, inventory, blocking objects, door/key locking, all three scenario loaders, and goal-checker logic.

---

## Project structure

```
llm-agent-world/
├── run.py                  ← main LLM run harness
├── demo_no_key.py          ← heuristic demo (no API key)
├── requirements.txt
│
├── world/
│   ├── grid.py             ← GridWorld, Tile, WorldObject, Direction
│   └── actions.py          ← full action space + dispatcher
│
├── agent/
│   └── llm_agent.py        ← LLMAgent (Anthropic API, prompt, parsing)
│
├── tasks/
│   └── scenarios.py        ← three built-in scenarios + goal checkers
│
└── tests/
    └── test_world.py       ← 20 unit tests (pytest)
```

---

## The three scenarios

| Scenario | Goal | Key mechanics |
|----------|------|---------------|
| `find_red_cube` | Explore and pick up the red cube | navigation, pick-up |
| `key_and_door` | Find the blue key, unlock the door, open the chest | inventory, locked doors, multi-step sequencing |
| `explore_dungeon` | Collect 3 items and reach the exit portal | large maze, multiple objects, win condition |

---

## Design choices

### World: 2-D tile grid

The environment is a `GridWorld` with a tile map (`Tile` enum: `EMPTY`, `WALL`, `DOOR`, `WATER`, `GRASS`), a dictionary of `WorldObject`s keyed by `(col, row)`, and per-cell passability. This is simpler than a 3-D scene, but the coordinate system and object model are rich enough to express locking, chests, levers, and NPC states without special-casing.

### Observation format

Each step the agent receives a structured Python dict (serialised as a compact text block in the prompt):

```
STEP / POSITION / FACING / INVENTORY
ADJACENT: tile, passable, objects in all four directions
VISIBLE OBJECTS: name, colour, absolute pos, relative offset
LAST ACTION FEEDBACK: natural-language result of the previous action
```

Keeping observations *compact and relative* matters because LLMs process tokens, not pixels. The relative-offset field (`rel`) lets the model reason geometrically ("the key is 3 east, 2 south") without managing an absolute coordinate system in its head.

### Action space

Nine named actions defined in a central registry (`world/actions.py`):

| Action | Params | Effect |
|--------|--------|--------|
| `move_forward` | — | Move one step in facing direction |
| `turn_left` / `turn_right` | — | Rotate 90° |
| `look_around` | — | Verbose surroundings description |
| `pick_up` | `target` | Pick up item at current cell |
| `drop` | `target` | Drop inventory item |
| `interact` | `target` | Open door/chest, toggle lever |
| `inspect` | `target` | Detailed object info |
| `wait` | — | No-op |

The registry also generates the schema text injected into the LLM system prompt, so the agent always has an accurate, up-to-date reference.

### LLM harness

`LLMAgent` in `agent/llm_agent.py`:

1. **System prompt** — describes the action schema once, instructs the model to respond with `{"reasoning": "...", "action": "...", "params": {...}}` JSON only.
2. **Conversation history** — every user observation and assistant action are appended, giving the model full episodic memory at no extra cost (the API handles the context window).
3. **Parsing** — the response parser strips markdown fences, falls back to regex extraction if the model adds preamble, and degrades gracefully to `wait` on any parse failure.
4. **Chain-of-thought in the JSON** — the `"reasoning"` field is kept in the response so it stays in the conversation history; the model can refer back to its own prior reasoning without extra prompting.

### Goal checkers

Each scenario ships a pure function `goal_checker(world) -> (done, message)`. This keeps goal logic completely separate from world mechanics and makes it trivial to add new win conditions or partial-credit checks.

### Extensibility

- **Add a scenario**: write a function in `tasks/scenarios.py` that returns `(world, goal_str, goal_checker_fn)` and register it in `SCENARIOS`.
- **Add an action**: add an entry to `ACTION_REGISTRY` in `world/actions.py`; the schema, dispatcher, and LLM prompt all update automatically.
- **Swap the LLM**: `LLMAgent` takes any model string; swapping to GPT-4o requires only changing the `client` and API call in `llm_agent.py`.

---

## Example terminal output

```
══════════════════════════════════════════════════════════════════════
  LLM Agent  ▸  Scenario: key_and_door  ▸  Model: claude-sonnet-4-20250514
══════════════════════════════════════════════════════════════════════

GOAL: Find the BLUE KEY, then use it to unlock the BLUE DOOR ...

###################
#.>.......         
#.........         
...

Step   1  ✓  move_forward
         Reason: I need to explore south to find the blue key.
         Moved south to (2,3).

Step  14  ✓  pick_up {"target": "blue_key"}
         Reason: The blue key is at my position — picking it up.
         Picked up a blue blue_key.

Step  31  ✓  interact {"target": "blue_door"}
         Reason: I have the blue key; unlocking the door now.
         Used the blue blue_key to unlock and open the blue blue_door!

══════════════════════════════════════════════════════════════════════
  🎉 Goal achieved! You opened the treasure chest!
  Completed in 47 steps.
══════════════════════════════════════════════════════════════════════
```
