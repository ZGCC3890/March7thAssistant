"""货币战争 · 连击那刻夏。"""
from __future__ import annotations

from tasks.weekly import currency_wars_strategy as rules

DISPLAY_NAME = "连击那刻夏"
ORDER = 10
VISIBLE = True
LINEUP = rules.Lineup((rules.CORE,),
                      (rules.CORE, "花火", "知更鸟", "昔涟", "星期日", rules.BACK_LEAD),
                      (rules.BACK_LEAD, "寒鸦", "星期日", "风堇", "千冶·刃", "白露", "缇宝", "不死途"),
                      ((rules.CORE, 3), (rules.BACK_LEAD, 3), ("星期日", 2), ("寒鸦", 2), ("花火", 2)),
                      frozenset(("花火", "知更鸟", "昔涟", "星期日")),
                      halos=("逐日",), level_from=(1, 4), three_star_level=9, emblems=("梦境交织星徽",),
                      dancers=(rules.CORE, "花火"), settle_with=("花火",), combo=frozenset((rules.CORE, *rules.COMBO_SUPPORT)),
                      combo_goal=4, key_supports=("昔涟", "知更鸟", "寒鸦", "风堇", "千冶·刃"),
                      guide_front=frozenset((rules.BACK_LEAD,)), dragon_bond="连击")

EQUIPMENT_FOCUS = frozenset((rules.CORE, "昔涟", rules.BACK_LEAD))
