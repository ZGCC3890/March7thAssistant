"""开局重开的用户设置。这里只保存配置规则，不保存任何对局记录。"""

from tasks.weekly.currency_wars_catalog import catalog
from tasks.weekly.currency_wars_s2_card_catalog import S2_AFFIXES


def selected_affixes(config, strategy: str) -> tuple[str, ...]:
    """仅使用指定策略自己的有效清单。缺失或异常时不触发自动重开。"""
    profiles = config.get_value("currencywars_dangerous_affixes", {})
    if strategy not in catalog() or not isinstance(profiles, dict):
        return ()
    names = profiles.get(strategy)
    if not isinstance(names, list) or not all(isinstance(n, str) and n in S2_AFFIXES for n in names):
        return ()
    return tuple(name for name in S2_AFFIXES if name in names)
