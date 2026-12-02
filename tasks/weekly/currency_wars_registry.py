"""货币战争策略配置与按需加载入口。"""

from tasks.weekly.currency_wars_driver import AutonomousStrategy

DEFAULT_STRATEGY = "default"
PROMOTION_CAP_DIFFICULTY = "promotion_cap"
HIGH_ANAXA = "s2_anaxa_high"
LEGACY_STRATEGIES = ("aglaea", "seele", "s2_anaxa")
A820_ANAXA = "s2_anaxa_a820"
HIGH_FIREFLY = "s2_firefly_hanya"
HIGH_SERVAL = "s2_serval_hanya"
HIGH_HERTA = "s2_herta_high"

STRATEGY_NAMES = {
    DEFAULT_STRATEGY: "默认",
    HIGH_ANAXA: "连击那刻夏",
    A820_ANAXA: "那刻夏（A820）",
    "s2_herta_high": "连击大黑塔",
    HIGH_FIREFLY: "寒鸦流萤（高难）",
    HIGH_SERVAL: "寒鸦希露瓦（高难）",
}
VISIBLE_STRATEGIES = (DEFAULT_STRATEGY, HIGH_ANAXA, A820_ANAXA, HIGH_HERTA)


def resolve_strategy(value: str) -> str:
    if value in LEGACY_STRATEGIES:
        return HIGH_ANAXA
    if value in STRATEGY_NAMES:
        return value
    raise ValueError("货币战争策略配置无效。请将 currencywars_strategy 设为 default。")


def create_autonomous_strategy(value: str) -> AutonomousStrategy | None:
    if value == HIGH_HERTA:
        from tasks.weekly.currency_wars_herta import HertaAutonomousStrategy

        return HertaAutonomousStrategy()
    return None
