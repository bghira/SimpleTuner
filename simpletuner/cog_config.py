"""Training configuration shared by the Replicate client and Cog runner."""

from typing import Any


def cog_training_config(config: dict[str, Any]) -> dict[str, Any]:
    """Keep orchestrator agent settings out of standalone Cog training jobs."""
    return {key: value for key, value in config.items() if key not in ("agent_config", "--agent_config")}
