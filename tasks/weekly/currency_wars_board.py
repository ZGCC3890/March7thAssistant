"""货币战争的棋盘、货架、装备与通用操作判定。"""

from __future__ import annotations
from dataclasses import dataclass, replace
from tasks.weekly.currency_wars_driver import (
    BACK_LEAD, Board as UpstreamBoard, COMBO_SUPPORT, CORE, COSTS, EVERNIGHT, FRONT_SUPPORT, HEALERS,
    HIGH_HEALERS, HIGH_SUSTAIN, Lineup, Move, Offer, Point, REAR_SUPPORT, SPECIAL, SUSTAIN, Slot, Unit,
    Zone, _copies_short, _merge_ready, _owned, _progress,
)
from tasks.weekly.currency_wars_strategies._formation import _empty, _guards_front
from tasks.weekly.currency_wars_strategies._equipment import DEFENSE, Equipment, EquipmentOption, OPENING, SPEED


# 只校验已核对的固定价格。其它角色和可变价格以当前商店的显示为准。
# 入画奇航的基础费用仅用于补给估值；商店仍读取实际报价。
SUPPLY_COST = {name: fee for fee, group in enumerate((
    "桂乃芬 真珠 三月七·巡猎 火花 灵砂 那刻夏 瓦尔特 波提欧 托帕&账账 刻律德菈 景元 忘归人 长夜月 黑天鹅",
    "知更鸟·晴歌 白露 绯英 万敌 知更鸟 星期日 云璃 娜塔莎 大黑塔 花火 流萤 海瑟音",
    "银狼LV.999 开拓者·欢愉 爻光 大丽花 乱破 镜流 椒丘 飞霄 赛飞儿 罗刹 遐蝶 符玄",
    "星神★阿哈 寒鸦 砂金·戏浪 希露瓦 姬子·启行 千冶·刃 昔涟 藿藿 风堇 砂金 黄泉 刃 缇宝",
    "雪衣 帕姆王 克拉拉 不死途 丹恒·饮月 阿格莱雅 丹恒·腾荒 卡芙卡 白厄 翡翠",
), 1) for name in group.split()}


FIREFLY_HEALERS = HIGH_HEALERS - {EVERNIGHT}
FIREFLY_SUSTAIN = HIGH_SUSTAIN - {EVERNIGHT}
# 这些对象的站位或拖放机制有额外规则。


@dataclass(frozen=True)
class Board(UpstreamBoard):
    first_boss: str = "1-9"
    recent_loss: int = 0
    firefly_core_gear_ready: bool = False
    firefly_full_set: bool = False
    cheer_active: bool = False
    xueyi_has_storm: bool = False
    needs_survival_gear: bool = False
    consecutive_losses: int = 0
    sold_transition: frozenset[str] = frozenset()
    parked_sustains: frozenset[str] = frozenset()
    xueyi_storm_count: int = 0
    firefly_worn_goals: tuple[str, ...] = ()

    @property
    def core(self) -> str:
        return self.lineup.core if self.lineup else CORE

    @property
    def healers(self):
        if self.core == "流萤":
            return FIREFLY_HEALERS
        return HIGH_HEALERS if self.lineup else HEALERS

    @property
    def sustain(self):
        if self.core == "流萤":
            return FIREFLY_SUSTAIN
        return HIGH_SUSTAIN if self.lineup else SUSTAIN

    @property
    def units(self) -> tuple[Unit, ...]:
        return tuple(slot.unit for slot in self.slots if slot.unit is not None)

    @property
    def field(self) -> tuple[Slot, ...]:
        return tuple(slot for slot in self.slots if slot.zone != "bench" and slot.occupied)

    @property
    def core_ready(self) -> bool:
        return any(slot.zone == "front" and slot.unit and slot.unit.name == self.core
                   and (slot.unit.stars or 0) >= 2 for slot in self.field)

    @property
    def core_upgraded(self) -> bool:
        return any(slot.unit and not slot.blocked and slot.unit.name == self.core
                   and (slot.unit.stars or 0) >= 2 for slot in self.slots)

    @property
    def front_count(self) -> int:
        return sum(slot.occupied for slot in self.slots if slot.zone == "front")

    @property
    def front_output_count(self) -> int:
        return sum(slot.zone == "front" and slot.unit is not None and (slot.unit.is_output or slot.unit.name == self.core)
                   for slot in self.field)

    @property
    def empty_bench(self) -> tuple[Slot, ...]:
        return tuple(slot for slot in self.slots if slot.zone == "bench" and not slot.occupied and not slot.blocked)

    @property
    def has_bench_space(self) -> bool:
        return bool(self.empty_bench)


def _can_use_zone(unit: Unit, zone: Zone, core=CORE) -> bool:
    if zone == "front":
        return unit.front
    return zone == "back" and unit.back and unit.name != core


def _prefers_back(board: Board, name: str) -> bool:
    return name == EVERNIGHT and board.core == CORE


def _can_deploy_to(board: Board, unit: Unit, zone: Zone) -> bool:
    # 策略偏好只用于自动布阵。实际能否放下仍由 can_move 和拖动后的新画面复核。
    return _zone_allowed(board, unit, zone) and (zone != "front" or not _prefers_back(board, unit.name))


def _zone_allowed(board: Board, unit: Unit, zone: Zone) -> bool:
    """卡面标记是游戏推荐的站位，多数角色照推荐站；攻略有特殊要求的角色（lineup.guide_front）也能站前台。"""
    if _can_use_zone(unit, zone, board.core):
        return True
    return zone == "front" and board.lineup is not None and unit.name in board.lineup.guide_front


def _front_competitor(board: Board, unit: Unit) -> bool:
    return (_guards_front(board) and unit.is_output and unit.name != board.core
            and unit.name not in board.lineup.compatible_front and unit.name not in board.sustain | SPECIAL)


def can_move(board: Board, source: Slot, target: Slot, *, replacing_same_name=False, allow_halo_retirement=False) -> bool:
    unit = source.unit
    if (not source.occupied or source.blocked or unit is None or unit.name in SPECIAL
            or target.occupied or target.blocked):
        return False
    if target.zone == "bench":
        return source.zone != "bench" and (not unit.has_halo or replacing_same_name or allow_halo_retirement)
    if not _zone_allowed(board, unit, target.zone):
        return False
    if source.zone == "bench":
        return board.used < board.capacity and all(
            slot.unit is None or slot.unit.name != unit.name for slot in board.field
        )
    if source.zone == "front" and target.zone == "back":
        return board.front_count > 1 and (not (unit.is_output or unit.name == board.core) or board.front_output_count > 1)
    return True


def experience_purchases(experience: tuple[int, int] | None) -> int:
    if experience is None:
        return 0
    current, required = experience
    if not 0 <= current < required:
        return 0
    return (required - current + 3) // 4


def one_loss_from_exit(board: Board) -> bool:
    return (board.core == "流萤" and _progress(board)[0] >= 2 and board.hp is not None
            and board.hp <= max(10, board.recent_loss))


# 顺序对应正式服图鉴和推荐面板的图标模板。
ITEMS = (
    "轮滑鞋", "折叠小刀", "和平手枪", "幸运星", "生命之花", "量产型装甲", "以太钻头", "光能电池",
    "追逐星辰", "光速螺旋桨", "武器大师", "高周波电锯", "信心注入器", "反卫星狙击枪",
    "掩体生成枪", "蓄能帆", "随便骰子", "热血沸腾拳", "胜利之旗", "生命之环", "痛觉阻断芯片",
    "反重力皮靴", "火力风暴潮", "电磁弹射器", "反螺旋舞步", "流星飞翼", "星航履", "杀红眼", "财富宝钻", "绝对热量", "闪光手榴弹",
    "欢愉星徽", "追击星徽", "战技点星徽", "减益星徽", "群攻星徽", "燃血星徽",
    "持续伤害星徽", "击破星徽", "能量星徽", "昼之半神星徽", "仙舟星徽", "夜之半神星徽",
    "盛会之星星徽", "狼狩星徽", "贝洛伯格星徽", "星间旅人星徽", "银河学者星徽", "命运圣杯星徽",
    "列车同行星徽", "护盾星徽", "治疗星徽", "量子同频星徽", "行星钻地弹", "幻造巨铠", "虫洞掘进钻头", "破解芯片",
)
RECIPES = {frozenset(parts): name for parts, name in {
    ("轮滑鞋", "轮滑鞋"): "反重力皮靴",
    ("折叠小刀", "轮滑鞋"): "火力风暴潮",
    ("和平手枪", "轮滑鞋"): "电磁弹射器",
    ("生命之花", "轮滑鞋"): "反螺旋舞步",
    ("以太钻头", "轮滑鞋"): "光速螺旋桨",
    ("光能电池", "轮滑鞋"): "星航履",
    ("幸运星", "轮滑鞋"): "追逐星辰",
    ("量产型装甲", "轮滑鞋"): "流星飞翼",
    ("光能电池", "和平手枪"): "蓄能帆",
    ("以太钻头", "光能电池"): "行星钻地弹",
    ("以太钻头", "以太钻头"): "虫洞掘进钻头",
    ("和平手枪", "生命之花"): "掩体生成枪",
    ("生命之花", "光能电池"): "绝对热量",
    ("量产型装甲", "以太钻头"): "闪光手榴弹",
    ("生命之花", "生命之花"): "生命之环",
    ("生命之花", "量产型装甲"): "痛觉阻断芯片",
    ("折叠小刀", "量产型装甲"): "信心注入器",
    ("幸运星", "折叠小刀"): "高周波电锯",
    ("和平手枪", "折叠小刀"): "武器大师",
    ("幸运星", "幸运星"): "随便骰子",
    ("幸运星", "以太钻头"): "胜利之旗",
    ("幸运星", "量产型装甲"): "幻造巨铠",
    ("幸运星", "和平手枪"): "反卫星狙击枪",
}.items()}
DAMAGE = {"高周波电锯", "火力风暴潮", "光速螺旋桨", "追逐星辰", "反卫星狙击枪", "折叠小刀", "杀红眼"}


RECIPE_PARTS = {name: parts for parts, name in RECIPES.items()}
SKATE_RECIPES = frozenset(item for parts, item in RECIPES.items() if "轮滑鞋" in parts)
