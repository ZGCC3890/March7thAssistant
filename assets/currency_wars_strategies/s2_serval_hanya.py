"""货币战争 · 寒鸦希露瓦（高难）。"""
from __future__ import annotations

from tasks.weekly import currency_wars_strategy as rules

DISPLAY_NAME = "寒鸦希露瓦（高难）"
ORDER = 40
VISIBLE = False
LINEUP = rules.Lineup(("希露瓦",), ("希露瓦", "星期日", "椒丘", "雪衣", "花火"),
                       (*rules.COMBO_SUPPORT, "海瑟音", "黑天鹅", "桑博", "千冶·刃", "缇宝", "藿藿"),
                       (("希露瓦", 2), ("寒鸦", 2), ("白露", 2), ("刻律德菈", 2), ("星期日", 2),
                        ("海瑟音", 2), ("椒丘", 2)),
                       frozenset(("星期日", "椒丘", "雪衣", "花火")),
                       frozenset(("希露瓦", "海瑟音", "黑天鹅", "桑博", "椒丘", "卡芙卡")))
