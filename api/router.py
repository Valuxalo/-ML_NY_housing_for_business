"""Правила распределения трафика между A и B."""
import hashlib
import random

STRATEGIES = ("hash", "random", "parity")


def choose_variant(user_id, share_b: float, strategy: str) -> str:
    if strategy == "parity":  # user_id % 2, всегда 50/50
        return "B" if int(user_id) % 2 else "A"
    if strategy == "random":
        return "B" if random.random() < share_b else "A"
    # hash: доля настраивается, а пользователь "прилипает" к своей модели
    bucket = int(hashlib.sha256(f"ab1:{user_id}".encode()).hexdigest(), 16) % 10_000
    return "B" if bucket < share_b * 10_000 else "A"
