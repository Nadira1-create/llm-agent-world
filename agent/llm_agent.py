"""
LLM Agent harness.

Wraps the Anthropic Messages API, maintains conversation history,
formats observations into prompts, and parses structured action responses.
"""
from __future__ import annotations
import json
import os
import re
import textwrap
from typing import Any, Optional

import anthropic

from world.actions import action_schema_text, ACTION_REGISTRY
from world.grid import GridWorld


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = textwrap.dedent("""\
    You are an autonomous agent navigating a 2-D grid world.
    Your goal will be provided. At each step you receive a JSON observation
    and must respond with a single JSON action object.

    {action_schema}

    Response format — respond ONLY with a JSON object, nothing else:
    {{
      "reasoning": "<brief chain-of-thought, 1-3 sentences>",
      "action": "<action_name>",
      "params": {{}}         // include required params, empty object if none
    }}

    Rules:
    - Always include "reasoning", "action", and "params" keys.
    - Use exact action names from the list above.
    - If you cannot see the goal yet, explore systematically (try different directions).
    - Keep reasoning concise.
    - Remember your inventory and surroundings from previous steps.
    - When you have achieved the goal, use action "wait" and state in reasoning that the goal is done.
""")


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------

class LLMAgent:
    """
    Connects an Anthropic LLM to the GridWorld via a perception-action loop.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 512,
        temperature: float = 0.3,
        api_key: Optional[str] = None,
    ):
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError(
                "Anthropic API key required. Set ANTHROPIC_API_KEY env var "
                "or pass api_key= to LLMAgent."
            )
        self.client = anthropic.Anthropic(api_key=key)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

        self._history: list[dict] = []   # alternating user/assistant messages
        self._system = SYSTEM_PROMPT.format(action_schema=action_schema_text())

    # ------------------------------------------------------------------
    # Main interface
    # ------------------------------------------------------------------

    def decide(self, observation: dict[str, Any], goal: str) -> dict[str, Any]:
        """
        Given an observation dict and goal string, call the LLM and return
        a parsed action dict: {"action": str, "params": dict, "reasoning": str}
        """
        user_msg = self._format_user_message(observation, goal)
        self._history.append({"role": "user", "content": user_msg})

        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=self._system,
            messages=self._history,
        )

        raw = response.content[0].text.strip()
        self._history.append({"role": "assistant", "content": raw})

        parsed = self._parse_response(raw)
        return parsed

    def reset(self):
        """Clear conversation history (call between episodes)."""
        self._history = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _format_user_message(self, obs: dict, goal: str) -> str:
        # Build a concise but complete observation string
        lines = [
            f"GOAL: {goal}",
            f"STEP: {obs['step']}",
            f"POSITION: {obs['agent_pos']}",
            f"FACING: {obs['agent_facing']}",
            f"INVENTORY: {obs['inventory'] or ['empty']}",
        ]

        # Adjacent cells
        adj = obs.get("adjacent", {})
        adj_parts = []
        for direction, info in adj.items():
            tile = info["tile"]
            passable = info["passable"]
            objs = info["objects"]
            desc = f"{direction}: tile={tile}, passable={passable}"
            if objs:
                desc += f", objects={objs}"
            adj_parts.append(desc)
        lines.append("ADJACENT: " + " | ".join(adj_parts))

        # Notable visible objects
        notable = obs.get("notable_objects", [])
        if notable:
            obj_strs = [
                f"{o['name']}({o['colour']}) at {o['pos']} rel({o['rel'][0]},{o['rel'][1]})"
                for o in notable
            ]
            lines.append("VISIBLE OBJECTS: " + ", ".join(obj_strs))
        else:
            lines.append("VISIBLE OBJECTS: none")

        # Last action feedback
        messages = obs.get("messages", [])
        if messages:
            lines.append("LAST ACTION FEEDBACK: " + " | ".join(messages))

        lines.append("\nRespond with a JSON action object.")
        return "\n".join(lines)

    def _parse_response(self, raw: str) -> dict:
        """Parse LLM output into an action dict. Robust to minor formatting issues."""
        # Strip any markdown code fences
        raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("```").strip()

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Try to extract JSON from the response
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    return {"action": "wait", "params": {}, "reasoning": f"Parse error: {raw[:100]}"}
            else:
                return {"action": "wait", "params": {}, "reasoning": f"No JSON found: {raw[:100]}"}

        action = data.get("action", "wait")
        params = data.get("params", {})
        reasoning = data.get("reasoning", "")

        # Validate action
        if action not in ACTION_REGISTRY:
            action = "wait"
            reasoning = f"(invalid action '{data.get('action')}') " + reasoning

        return {"action": action, "params": params, "reasoning": reasoning}
