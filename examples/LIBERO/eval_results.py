"""Read only the outputs requested by the current LIBERO launcher."""

import json
from pathlib import Path
from typing import Tuple


def shard_totals(directory: Path, num_shards: int) -> Tuple[int, int]:
    if num_shards < 1:
        raise ValueError("Expected a positive shard count.")
    successes = episodes = 0
    for i in range(num_shards):
        shard = directory if num_shards == 1 else directory / f"shard_{i}"
        path = shard / "summary.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["num_shards"] != num_shards or data["shard_id"] != i:
            raise ValueError(f"Unexpected shard metadata in {path}")
        if data["total_episodes"] <= 0 or not 0 <= data["total_successes"] <= data["total_episodes"]:
            raise ValueError(f"Invalid episode counts in {path}")
        successes += data["total_successes"]
        episodes += data["total_episodes"]
    return successes, episodes
