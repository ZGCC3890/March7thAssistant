"""货币战争 · 连击那刻夏。"""
from tasks.weekly.currency_wars_driver import BACK_LEAD, COMBO_SUPPORT, CORE, Lineup
from tasks.weekly.currency_wars_strategies._anaxa_serval_policy import AnaxaServalPolicy
from tasks.weekly.currency_wars_strategies._autonomous import RecommendedEquipmentRunner


DISPLAY_NAME = "连击那刻夏"
ORDER = 10
VISIBLE = False
LINEUP = Lineup((CORE,),
                (CORE, "花火", "知更鸟", "昔涟", "星期日", BACK_LEAD),
                (BACK_LEAD, "寒鸦", "星期日", "风堇", "千冶·刃", "白露", "缇宝", "不死途"),
                ((CORE, 3), (BACK_LEAD, 3), ("星期日", 2), ("寒鸦", 2), ("花火", 2)),
                frozenset(("花火", "知更鸟", "昔涟", "星期日")),
                halos=("逐日",), level_from=(1, 4), three_star_level=9, emblems=("梦境交织星徽",),
                dancers=(CORE, "花火"), settle_with=("花火",), combo=frozenset((CORE, *COMBO_SUPPORT)),
                combo_goal=4, key_supports=("昔涟", "知更鸟", "寒鸦", "风堇", "千冶·刃"),
                guide_front=frozenset((BACK_LEAD,)), dragon_bond="连击")

EQUIPMENT_FOCUS = frozenset((CORE, "昔涟", BACK_LEAD))


class AnaxaStrategy(AnaxaServalPolicy):
    def __init__(self):
        super().__init__("s2_anaxa_high", DISPLAY_NAME, LINEUP, EQUIPMENT_FOCUS)


class ComboAnaxa(RecommendedEquipmentRunner):
    pass


RUNNER = ComboAnaxa
AUTONOMOUS_STRATEGY = AnaxaStrategy
