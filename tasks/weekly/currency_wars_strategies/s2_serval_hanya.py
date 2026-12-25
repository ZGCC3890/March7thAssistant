"""货币战争 · 寒鸦希露瓦（高难）。"""
from tasks.weekly.currency_wars_driver import COMBO_SUPPORT, Lineup
from tasks.weekly.currency_wars_strategies._anaxa_serval_policy import AnaxaServalPolicy
from tasks.weekly.currency_wars_strategies._autonomous import RecommendedEquipmentRunner


DISPLAY_NAME = "寒鸦希露瓦（高难）"
ORDER = 40
VISIBLE = False
LINEUP = Lineup(("希露瓦",), ("希露瓦", "星期日", "椒丘", "雪衣", "花火"),
                (*COMBO_SUPPORT, "海瑟音", "黑天鹅", "桑博", "千冶·刃", "缇宝", "藿藿"),
                (("希露瓦", 2), ("寒鸦", 2), ("白露", 2), ("刻律德菈", 2), ("星期日", 2),
                 ("海瑟音", 2), ("椒丘", 2)),
                frozenset(("星期日", "椒丘", "雪衣", "花火")),
                frozenset(("希露瓦", "海瑟音", "黑天鹅", "桑博", "椒丘", "卡芙卡")))
EQUIPMENT_FOCUS = None


class ServalStrategy(AnaxaServalPolicy):
    def __init__(self):
        super().__init__("s2_serval_hanya", DISPLAY_NAME, LINEUP, EQUIPMENT_FOCUS)


class HanyaServal(RecommendedEquipmentRunner):
    pass


RUNNER = HanyaServal
AUTONOMOUS_STRATEGY = ServalStrategy
