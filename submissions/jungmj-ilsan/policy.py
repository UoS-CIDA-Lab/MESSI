"""JungMJ-Ilsan's selected entry in the official NumPy league format."""

import json
from pathlib import Path

from footballworld.policies import RulePolicyConfig
from footballworld.policies.rule_based.tactical_plan import TacticalPlan
from footballworld.submission import RulePolicy


class Policy:
    def __init__(self, directory: str) -> None:
        root = Path(directory).resolve()
        selection = json.loads((root / "runtime.json").read_text(encoding="utf-8"))
        if selection == {"mode": "rule"}:
            plan = TacticalPlan.CATENACCIO
            self.policy = RulePolicy(str(root), RulePolicyConfig(team_tactical_plans=(plan, plan)))
        elif selection.get("mode") == "hybrid" and set(selection) <= {"mode", "attackers", "general", "setpieces"}:
            from jungmj_runtime.host import HostHybrid

            attackers = selection["attackers"]
            if type(attackers) is not int or not 0 <= attackers <= 3:
                raise ValueError("The exported attacker count must be an integer between 0 and 3")
            general, setpieces = selection.get("general", True), selection.get("setpieces", True)
            if type(general) is not bool or type(setpieces) is not bool:
                raise ValueError("Exported hybrid switches must be boolean")
            self.policy = HostHybrid(root, attackers, general=general, setpieces=setpieces)
        else:
            raise ValueError("Invalid JungMJ-Ilsan runtime selection")

    def reset(self, team: int, observation: dict, roster: dict) -> None:
        self.policy.reset(team, observation, roster)

    def act(self, observation: dict, roster: dict) -> dict:
        return self.policy.act(observation, roster)

    def on_roster_change(self, observation, previous_roster, roster) -> None:
        self.policy.on_roster_change(observation, previous_roster, roster)

    def on_tactics(self, tactics, roster) -> None:
        self.policy.on_tactics(tactics, roster)
