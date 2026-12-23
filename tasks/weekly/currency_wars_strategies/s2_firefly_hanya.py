"""货币战争 S2 流萤击破队。用已经观察到的棋盘计算决策，实际操作交给对局执行器。"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum
from itertools import combinations, product

from tasks.weekly import currency_wars_driver as cw
from tasks.weekly.currency_wars_catalog import HIGH_FIREFLY
from tasks.weekly.currency_wars_driver import (
    BOSS_STAGES, DEFENSE, Page, Equipment, EquipmentOption, OPENING, SPEED,
    BACK_LEAD, Board as UpstreamBoard, COMBO_SUPPORT, CORE, COSTS, EVERNIGHT, HEALERS,
    HIGH_HEALERS, HIGH_SUSTAIN, Lineup, Move, Offer, S2_SUPPLY_COSTS as SUPPLY_COST, SPECIAL, SUSTAIN, Slot, Unit,
    PROJECTORS, Zone, _copies_short, _merge_ready, _owned, _progress,
)
from tasks.weekly.currency_wars_strategies._facts import empty_slot as _empty
from tasks.weekly.currency_wars_strategies._autonomous import AutonomousRunner
from tasks.weekly.currency_wars_strategies._scored_choices import (
    ChoiceTrace, decide_halo, decide_investment, decide_tea, dialog_card_text, encounter_rank, halo_candidate, items_text,
)


# 遭遇、补给与一般事件偏好。
SUPPLY_ITEMS = ("火力风暴潮", "反螺旋舞步", "永动机", "电磁弹射器", "轮滑鞋", "折叠小刀",
                "生命之花", "和平手枪", "幸运星", "光能电池", "以太钻头", "量产型装甲",
                "生命之环", "信心注入器", "绝对热量", "反卫星狙击枪")
EMBLEM_PREFERENCES = ("连击星徽", "治疗星徽", "开拓银轨星徽", "奇兽花园星徽")
SAFE_BENEFITS = ("免费刷新", "额外金币", "获得金币", "简易装备", "获得装备", "提升伤害",
                 "伤害提高", "伤害增幅", "额外造成", "回复生命值", "经验", "治疗",
                 "前台强度", "后台强度", "速度增幅提高", "战利品晶矿")
EVENT_RISKS = ("失去", "消耗", "出售", "替换", "变为", "无法上场", "随机移除", "敌人难度", "扣除", "损失")
RESTRICTED_STAGES = frozenset(("1-8", "2-6", "3-6"))
INVESTMENT_RESTRICTIONS = ("节省工位", "只有3个备战", "奋斗协议", "钻石商人", "长线空头", "无法合成")
WEAPON_BOXES = ("武装箱", "简易武装箱", "完整武装箱", "进阶武装箱", "特权武装箱")
EQUIPMENT_REWARD = "选择装备"
AHA_EQUIPMENT_REWARD = "为阿哈选择1件简易装备"
ITEM_CHOICES = (*WEAPON_BOXES, *(f"阿哈·{box}" for box in WEAPON_BOXES),
                "星徽秘典", "阿哈", "好运令牌", EQUIPMENT_REWARD, AHA_EQUIPMENT_REWARD)


FIREFLY_HEALERS = HIGH_HEALERS - {EVERNIGHT}
FIREFLY_SUSTAIN = HIGH_SUSTAIN - {EVERNIGHT}


@dataclass(frozen=True)
class Board(UpstreamBoard):
    first_boss: str = "1-9"
    break_formation_established: bool = False
    recent_loss: int = 0
    firefly_core_gear_ready: bool = False
    firefly_full_set: bool = False
    cheer_active: bool = False
    xueyi_has_storm: bool = False
    needs_survival_gear: bool = False
    consecutive_losses: int = 0
    sold_transition: frozenset[str] = frozenset()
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


def _guards_front(board: Board) -> bool:
    return board.lineup is not None and board.core_ready and not _first_plane(board)


def _front_competitor(board: Board, unit: Unit) -> bool:
    return (_guards_front(board) and unit.is_output and unit.name != board.core
            and unit.name not in board.lineup.compatible_front and unit.name not in board.sustain | SPECIAL)


def can_move(board: Board, source: Slot, target: Slot, *, replacing_same_name=False, allow_halo_retirement=False) -> bool:
    unit = source.unit
    if (not source.occupied or source.blocked or unit is None or unit.name in SPECIAL
            or target.occupied or target.blocked):
        return False
    if target.zone == "bench":
        if board.core == "流萤" and not replacing_same_name:
            if unit.name in {"流萤", "花火"}:
                return False
            if unit.name == "波提欧":
                dancers = _owned(board, "花火")
                if any(s.zone != "bench" for s in dancers) or not any(s.unit.front for s in dancers):
                    return False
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


def one_loss_from_exit(board: Board) -> bool:
    return (board.core == "流萤" and _progress(board)[0] >= 2 and board.hp is not None
            and board.hp <= max(10, board.recent_loss))


# 顺序对应正式服图鉴和推荐面板的图标模板。
BASE_RECIPES = {frozenset(parts): name for parts, name in {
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


RECIPE_PARTS = {name: parts for parts, name in BASE_RECIPES.items()}
SKATE_RECIPES = frozenset(item for parts, item in BASE_RECIPES.items() if "轮滑鞋" in parts)


STRATEGY_ID = HIGH_FIREFLY
DISPLAY_NAME = "流萤击破（高难）"
ORDER = 30
XUEYI_STORM = "火力风暴潮"
XUEYI_SAW = "高周波电锯"
KINETIC_SWORD = "动能激发剑"
RECIPES = {**BASE_RECIPES,
           frozenset(("和平手枪",)): "天基轨道炮",
           frozenset(("折叠小刀", "以太钻头")): KINETIC_SWORD,
           frozenset(("折叠小刀", "生命之花")): "杀红眼",
           frozenset(("以太钻头", "和平手枪")): "斩首行动",
           frozenset(("量产型装甲",)): "很硬的甲"}
XUEYI_REPLACEMENTS = frozenset(("乱破",))
BREAK_SUPPORTS = frozenset(("大丽花", "忘归人"))


FIREFLY_BREAK = frozenset(("流萤", "波提欧", "忘归人", "大丽花", "乱破", "雪衣"))
CLOUD_QUINTET = frozenset(("景元", "白露", "镜流", "刃", "丹恒·饮月"))
OPENING_BONDS = (
    ("云上五骁", 2, CLOUD_QUINTET),
    ("幻月游戏", 3, frozenset(("真珠", "火花", "绯英", "星期日", "银狼LV.999", "千冶·刃", "不死途"))),
    ("群攻", 2, frozenset(("瓦尔特", "灵砂", "大黑塔", "赛飞儿", "黄泉", "千冶·刃", "翡翠"))),
    ("连击", 2, frozenset(("那刻夏", "刻律德菈", "白露", "星期日", "镜流", "寒鸦", "阿格莱雅"))),
    ("开拓银轨", 2, frozenset(("瓦尔特", "三月七", "星期日", "开拓者", "姬子", "丹恒·饮月"))),
    ("持续伤害", 3, frozenset(("桂乃芬", "黑天鹅", "海瑟音", "娜塔莎", "椒丘", "希露瓦", "卡芙卡"))),
    ("仙舟舰队", 2, frozenset(("雪衣", "寒鸦", "椒丘", "飞霄", "云璃", "桂乃芬", "灵砂"))),
    ("奇兽花园", 3, frozenset(("阿格莱雅", "风堇", "赛飞儿", "万敌", "海瑟音", "那刻夏", "长夜月"))),
    ("击破", 2, FIREFLY_BREAK),
)

# 只在流萤分配星徽时排除原生羁绊，不改变开局过渡羁绊的评分与人数。
NATIVE_EMBLEM_MEMBERS = {
    **{bond + "星徽": members for bond, _, members in OPENING_BONDS},
    "星间旅人星徽": {"波提欧", "忘归人", "娜塔莎", "大黑塔", "罗刹", "砂金", "克拉拉"},
    "星核猎手星徽": {"流萤", "银狼LV.999", "开拓者", "千冶·刃", "卡芙卡"},
    "小小巨人星徽": {"刻律德菈", "花火", "符玄", "藿藿", "缇宝"},
    "梦境交织星徽": {"长夜月", "黑天鹅", "花火", "大丽花", "黄泉"},
    "黄金大饭店星徽": {"万敌", "遐蝶", "昔涟"},
    "追击星徽": {"三月七", "托帕&账账", "知更鸟", "飞霄", "砂金", "缇宝", "不死途"},
    "召唤星徽": {"景元", "长夜月", "知更鸟·晴歌", "遐蝶", "昔涟", "风堇"},
    "欢愉星徽": {"火花", "花火", "银狼LV.999", "爻光", "砂金·戏浪"},
    "反击星徽": {"万敌", "云璃", "符玄", "刃", "克拉拉"},
    "能量星徽": {"知更鸟·晴歌", "绯英", "开拓者", "姬子", "藿藿"},
    "治疗星徽": {"灵砂", "白露", "娜塔莎", "罗刹", "藿藿", "风堇"},
    "守护星徽": {"真珠", "符玄", "砂金"},
}
NATIVE_EMBLEM_MEMBERS["开拓银轨星徽"] |= {"帕姆王"}
EMBLEM_WEARER_ALIASES = {
    "三月七·巡猎": "三月七", "开拓者·欢愉": "开拓者", "无名氏": "开拓者", "姬子·启行": "姬子",
}


class EmblemReceipt(Enum):
    APPLIED = "已穿戴"
    REFUSED = "游戏明确拒绝"
    UNCHANGED = "复核星徽仍在原格、角色未穿戴"


class FireflyEmblems:
    """流萤独立决定星徽候选。普通失败仅限制当前节点的该名队员，游戏明确拒绝才记到局末。"""

    def __init__(self):
        self.conflicts = set()
        self.failed = set()

    def eligible(self, stage, slot, item, worn):
        name = EMBLEM_WEARER_ALIASES.get(slot.unit.name, slot.unit.name)
        return (name not in NATIVE_EMBLEM_MEMBERS.get(item, ()) and item not in worn
                and (name, item) not in self.conflicts
                and (stage, name, item) not in self.failed)

    def exclude(self, stage, slot, item, result):
        name = EMBLEM_WEARER_ALIASES.get(slot.unit.name, slot.unit.name)
        if result == EmblemReceipt.REFUSED:
            self.conflicts.add((name, item))
        elif result == EmblemReceipt.UNCHANGED:
            self.failed.add((stage, name, item))


OPENING_CARRIES = frozenset(("瓦尔特", "那刻夏", "波提欧", "云璃", "景元", "流萤", "雪衣", "大黑塔",
                           "希露瓦", "镜流", "黄泉", "乱破", "飞霄", "阿格莱雅", "卡芙卡"))

_LINEUP = Lineup(("流萤",), ("流萤", "波提欧", "雪衣", "花火", "大丽花"),
               ("大丽花", "忘归人", "乱破", "翡翠", "千冶·刃", "寒鸦", "风堇", "白露", "藿藿", "灵砂", "缇宝"),
               (("流萤", 3), ("波提欧", 2), ("忘归人", 2), ("大丽花", 3), ("乱破", 2)),
               frozenset(("波提欧", "雪衣", "花火", "大丽花", "椒丘")), level_from=(1, 2), three_star_level=6,
               combo=FIREFLY_BREAK, combo_goal=2, key_supports=("波提欧", "忘归人", "大丽花", "雪衣", "乱破"),
               emblems=("击破星徽", "治疗星徽"), dancers=("流萤", "波提欧"))


def firefly_sustain_optional(stage: str | None) -> bool:
    return stage in {"1-1", "1-2", "1-3", "1-4", "1-5", "1-6"}


def best_sustain(board: Board) -> Slot | None:
    candidates = (s for s in board.slots if s.occupied and not s.blocked and s.unit
                  and s.unit.name in board.sustain and (s.unit.front or s.unit.back))
    return max(candidates, key=lambda s: (sustain_priority(s.unit.name), s.zone != "bench",
               s.unit.stars or 0, s.unit.removable_equipment or 0, -s.index), default=None)


def surplus_sustain_bench(board: Board) -> tuple[Slot, ...]:
    active = {s.unit.name for s in board.field if s.unit and not s.blocked} & board.sustain
    if not active:
        return ()
    rank = max(map(sustain_priority, active))
    return tuple(s for s in board.slots if s.zone == "bench" and s.occupied and not s.blocked and s.unit
                 and s.unit.name in board.sustain - active and sustain_priority(s.unit.name) <= rank
                 and s.unit.stars and not s.unit.has_halo)


def firefly_needs_sustain(board: Board) -> bool:
    return board.core == "流萤"


def sustain_priority(name):
    return 2 if name == "风堇" else int(name == "白露")


def _sustain_limit_reached(board: Board, field_names: set[str]) -> bool:
    return (board.core == "流萤" and bool(field_names & board.sustain))


def _first_plane(board: Board) -> bool:
    return board.core == "流萤" and board.stage.startswith("1-")


def improves_opening_bonds(field: set[str], name: str) -> bool:
    active = set(opening_bonds(field)) - {"击破"}
    if set(opening_bonds(field | {name})) - {"击破"} - active:
        return True
    return name in CLOUD_QUINTET - field and len(field & CLOUD_QUINTET) == 2


def opening_bonds(names) -> tuple[str, ...]:
    names = set(names)
    return tuple(label for label, minimum, members in OPENING_BONDS if len(names & members) >= minimum
                 and (label != "连击" or bool(names & members & OPENING_CARRIES)))


def first_firefly_member(board: Board, name: str) -> bool:
    return (board.core == "流萤" and name in FIREFLY_BREAK
            and all(u.name != name for u in board.units))


def equipped_support_copy(board, field_unit, reserve_unit):
    return (board.core == _LINEUP.core and field_unit.name == reserve_unit.name
            and field_unit.name in _LINEUP.preferences and field_unit.name not in {_LINEUP.core, "雪衣"}
            and not field_unit.has_halo and field_unit.equipment == 0
            and field_unit.stars == reserve_unit.stars and bool(reserve_unit.equipment))


def can_finish_six_break(board, field, *, planning_ninth=False):
    late_seat = (_progress(board)[0] == 3 and (board.capacity >= 9
                 or planning_ninth and board.level == board.used == board.capacity == 8))
    if (board.used == board.capacity and "翡翠" in field and "乱破" not in field
            and field <= FIREFLY_BREAK | board.sustain | {"花火", "寒鸦", "翡翠"}
            and not (planning_ninth and board.level == 8)):
        return False
    return (board.core == "流萤" and board.stage is not None and board.capacity >= 8
            and (late_seat or board.stage == board.final_node and "寒鸦" in field)
            and len(field & board.sustain) == 1
            and FIREFLY_BREAK - {"乱破"} <= field)


def snow_replaces_rappa(board):
    field = {s.unit.name for s in board.field if s.unit and not s.blocked}
    return (board.core == "流萤" and board.used == board.capacity
            and {"流萤", "雪衣", "大丽花", "忘归人"} <= field and not can_finish_six_break(board, field))


def final_reserve_aha(board, slot):
    unit = slot.unit
    return (board is not None and board.core == "流萤" and board.stage == board.final_node
            and board.used == board.capacity and slot.zone == "bench" and slot.occupied and not slot.blocked
            and unit is not None and unit.name == "星神★阿哈" and unit.stars in (1, None)
            and unit.equipment == 0 and not unit.has_halo)


def retired_firefly_carries(board: Board) -> tuple[Slot, ...]:
    field = {s.unit.name for s in board.field if s.unit}
    ready = (board.core == "流萤" and board.used == board.capacity
             and any(s.zone == "front" and s.unit and s.unit.name == board.core for s in board.field)
             and len(field & FIREFLY_BREAK) >= 2)
    retired = set()
    keep = None
    if snow_replaces_rappa(board):
        retired.update(XUEYI_REPLACEMENTS - field)
        if can_finish_six_break(board, field, planning_ninth=True):
            # 五名击破已经上场，留一张实际持有的乱破给第九人，重复牌仍可回收。
            keep = max((s for s in board.slots if s.zone == "bench" and not s.blocked
                        and s.unit and s.unit.name == "乱破"),
                       key=lambda s: (s.unit.stars or 0, s.unit.equipment or 0), default=None)
    retired.update(s.unit.name for s in surplus_sustain_bench(board))
    if ready and not _transition(board):
        retired.update(("那刻夏", "大黑塔", EVERNIGHT))
    return tuple(s for s in board.slots if final_reserve_aha(board, s) or (
        s.zone == "bench" and s != keep and not s.blocked and s.unit and s.unit.name in retired
        and s.unit.stars and not s.unit.has_halo and s.unit.equipment is not None))


def has_four_breakers(board: Board) -> bool:
    return board.core == "流萤" and len({s.unit.name for s in board.slots if s.unit and s.occupied and not s.blocked} & FIREFLY_BREAK) >= 4


def _transition(board: Board) -> bool:
    return (_first_plane(board) and board.stage != board.first_boss
            and not board.break_formation_established and not has_four_breakers(board))


def firefly_supply_need(board: Board | None, name: str) -> int:
    if board is None:
        return 3 if name == "流萤" else 2 if name in FIREFLY_BREAK else int(name in _LINEUP.preferences)
    copies = _owned(board, name)
    field = {s.unit.name for s in board.field if s.unit}
    owned = {u.name for u in board.units}
    if name == board.core and not any(u.unit.stars == 3 for u in copies):
        return 9 if not board.core_upgraded else 6
    if name == "大丽花" and (count := _dahlia_count(board)) is not None:
        if count in (2, 8):
            return 9
        if count < 3:
            return 8
        return 5 if count < 9 else 0
    if name in board.sustain:
        own = owned & board.sustain
        if not own:
            return 8 + sustain_priority(name)
        if sustain_priority(name) > max(map(sustain_priority, own)):
            return 7 + sustain_priority(name)
        best = best_sustain(board)
        return 5 if copies and _merge_ready(copies) and best and best.unit.name == name else 0
    if not copies and (name in FIREFLY_BREAK or name == "花火"):
        return 8
    if copies:
        return 5 if name in board.lineup.preferences and _merge_ready(copies) else 0
    if _transition(board):
        if improves_opening_bonds(field, name):
            return 5
        if not board.front_output_count and name in OPENING_CARRIES:
            return 3
    return int(name in board.lineup.preferences and name not in board.sustain)


def _opening_strength(board: Board, field) -> int:
    field = tuple(field)
    names = {u.name for u, _ in field}
    carries = [(u, z) for u, z in field if u.is_output or u.name in OPENING_CARRIES]
    other_bonds = set(opening_bonds(names)) - {"击破"}
    breakers = len(names & FIREFLY_BREAK)
    firefly = next((u for u, z in field if u.name == board.core and z == "front"), None)
    has_firefly = firefly is not None
    sustain = len(names & board.sustain)
    # 两个击破成员可以在候补等成型。四击破能直接开档；二连击、二群攻和三持续各自提供过渡战力。
    bond_score = 42 * bool(other_bonds) + 16 * max(0, len(other_bonds)-1)
    if other_bonds & {"仙舟舰队", "奇兽花园", "持续伤害", "云上五骁"}:
        bond_score += 15
    if "持续伤害" in other_bonds:
        bond_score += 30
    if {"仙舟舰队", "开拓银轨"} <= other_bonds:
        bond_score += 20
    if board.recent_loss > 0 and other_bonds == {"开拓银轨"}:
        # 单开银轨提供商店。上一战掉血后，有现成的战斗羁绊时先补战力。
        bond_score -= 30
    # 五骁连携在三人档提高速度、群攻倍率及每次全队增伤。保住可直接上场的第三名。
    if len(names & CLOUD_QUINTET) >= 3:
        bond_score += 42
    if breakers >= 2:
        bond_score += 22 if has_firefly else 15
    break_supports = len(names & {"忘归人", "大丽花"})
    if breakers >= 4:
        bond_score += 140
        if has_firefly:
            bond_score += 22 * break_supports
    elif firefly and (firefly.stars or 0) >= 2:
        # 击破辅助的技能在两击破时已经生效，成档的过渡伤害仍有更高权重。
        bond_score += 7 * break_supports
    front_carry = any(z == "front" for _, z in carries)
    optional = firefly_sustain_optional(board.stage)
    damage_ready = front_carry and (other_bonds or breakers >= 4 and has_firefly)
    missing_sustain_cost = 32 if optional and damage_ready else 350
    return (32 * bool(carries) + 20 * front_carry
            + bond_score + 23 * has_firefly
            - missing_sustain_cost * (not sustain) + (5 if optional else 120) * ("风堇" in names)
            - 180 * max(0, sustain-1) + 3 * len(carries)
            + 3 * ("风堇" in names)
            + sum(4 * (u.stars or 1) + 2 * (u.removable_equipment or 0) for u, _ in field))


def allowed_xueyi_exchange(board, incoming, outgoing, field):
    if outgoing == "波提欧" and incoming != "花火":
        return False
    if incoming in {"波提欧", "乱破"} and outgoing in {"花火", "寒鸦", "翡翠"}:
        return False
    if incoming == "波提欧" and outgoing == "乱破" and "花火" in field:
        return False
    if outgoing == "寒鸦" and "乱破" in field and can_finish_six_break(board, field):
        return False
    if incoming == "雪衣":
        return outgoing in XUEYI_REPLACEMENTS
    if "雪衣" in field:
        if incoming in XUEYI_REPLACEMENTS:
            return can_finish_six_break(board, field) and outgoing not in FIREFLY_BREAK | board.sustain | {"寒鸦"}
        if outgoing in BREAK_SUPPORTS | {"雪衣"} and incoming not in BREAK_SUPPORTS:
            return False
    return True


def _opening_exchanges(board: Board, candidates):
    spare = next(iter(board.empty_bench), None)
    empty = tuple(s for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked)
    for source in candidates:
        if board.used < board.capacity:
            for target in empty:
                if _can_deploy_to(board, source.unit, target.zone) and can_move(board, source, target):
                    yield ((source, target),)
        elif spare:
            for old in board.field:
                if not can_move(board, old, spare) or not allowed_xueyi_exchange(
                        board, source.unit.name, old.unit.name, {s.unit.name for s in board.field if s.unit}):
                    continue
                for target in (_empty(old), *empty):
                    if not _can_deploy_to(board, source.unit, target.zone):
                        continue
                    if old.zone == "front" and board.front_count == 1 and target.zone != "front":
                        continue
                    yield ((old, spare), (source, target))


def _opening_after(board, moves):
    changes = {}
    used = board.used
    for source, target in moves:
        changes[source.point] = _empty(source)
        changes[target.point] = replace(target, occupied=True, unit=source.unit)
        used += (source.zone == "bench") - (target.zone == "bench")
    return replace(board, used=used, slots=tuple(changes.get(s.point, s) for s in board.slots))


def _opening_deployment(board: Board, candidates) -> tuple[Move, ...]:

    def strength(b):
        healers = {s.unit.name for s in b.field if s.unit and s.unit.name in b.sustain}
        rank = max(map(sustain_priority, healers), default=-1)
        return (len(healers) <= 1, len(healers) == 1, rank,
                _opening_strength(b, ((s.unit, s.zone) for s in b.field if s.unit)))

    current = {s.unit.name for s in board.field if s.unit}
    reserves = {s.unit.name for s in candidates}
    tiers = [(need, members) for _, need, members in OPENING_BONDS] + [(4, FIREFLY_BREAK)]
    pair_tiers = [members for need, members in tiers
                  if len(current & members) == need-2 and len(reserves & members) >= 2 and board.capacity >= need]
    best_score, best = strength(board), ()
    first_steps = []
    for moves in _opening_exchanges(board, candidates):
        after = _opening_after(board, moves)
        score = strength(after)
        if score > best_score:
            best_score, best = score, moves
        joined = moves[-1][0].unit.name
        partners = set().union(*(members for members in pair_tiers if joined in members)) & reserves - {joined}
        if partners:
            first_steps.append((moves, after, partners))

    # 只有两步后的完成阵容严格优于所有一步方案才承担中间换位。下一次读盘重新校验后半步。
    for first, after, partners in first_steps:
        for second in _opening_exchanges(after, (s for s in _bench_candidates(after) if s.unit.name in partners)):
            final = _opening_after(after, second)
            score = strength(final)
            if score > best_score:
                best_score, best = score, first
    return best


def _opening_offer_fits(board: Board, unit: Unit) -> bool:
    if not board.empty_bench:
        return False
    seat = board.empty_bench[0]
    new = replace(seat, occupied=True, unit=unit)
    after = replace(board, slots=tuple(new if s == seat else s for s in board.slots))
    return bool(_opening_deployment(after, (new,)))


def _firefly_late_support(board: Board) -> bool:
    return board.capacity >= 8 and len({s.unit.name for s in board.field if s.unit} & FIREFLY_BREAK) >= 4


def _cipher_transition(board: Board) -> bool:
    if board.core != "流萤" or not board.stage.startswith("3-") or not _firefly_late_support(board):
        return False
    names = {s.unit.name for s in board.field if s.unit}
    return "灵砂" in names and names.isdisjoint({"翡翠", "千冶·刃"})


def _firefly_weak_opening(board: Board) -> bool:
    plane, node, _ = _progress(board)
    if board.core != "流萤" or board.level not in (5, 6) or plane != 1 or node < 3:
        return False
    available = {s.unit.name for s in board.slots if s.occupied and not s.blocked and s.unit}
    return board.core not in available and len(available & FIREFLY_BREAK) < 2


def _firefly_six_reserve(board: Board) -> int:
    if board.stage == "1-7" and board.level == board.used == board.capacity == 5 and board.consecutive_losses >= 2:
        field = {s.unit.name for s in board.field if s.unit and not s.blocked}
        open_rows = {s.zone for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked}
        if (len(field & FIREFLY_BREAK) >= 4 and field & board.sustain
                and any(s.unit.name in {"花火", "寒鸦"} - field
                        and any(_can_deploy_to(board, s.unit, zone) for zone in open_rows)
                        for s in _bench_candidates(board))):
            return 20
    missing = _copies_short(board, board.core, 2)
    return 20 + (6 + COSTS[board.core] * missing if missing else 0)


def _buy_firefly_shop_six(board: Board, price: int | None) -> bool:
    if (board.core != "流萤" or board.level != 5 or price != 4 or board.gold is None
            or board.stage == board.final_node or not board.front_count
            or _first_plane(board) and _progress(board)[:2] < (1, 7) and board.stage != board.first_boss):
        return False
    purchases = cw.experience_purchases(board.exp)
    return (purchases > 0 and board.gold >= purchases * price + (_firefly_six_reserve(board) if board.stage == "1-7" else 10)
            and not any(u.name == board.core and u.stars == 3 for u in board.units))


def _firefly_roll_target(board: Board) -> int:
    # 标准博弈只在 1-7 为第三星集中刷新，其后保底二星。
    return 3 if board.stage == "1-7" else 2


def _level_six_firefly(board: Board) -> bool:
    return (board.core == "流萤" and board.level == 6 and board.stage != board.final_node
            and not any(s.unit.stars is not None and s.unit.stars >= _firefly_roll_target(board)
                        for s in _owned(board, board.core)))


def firefly_holds_level(board: Board) -> bool:
    return (board.core == "流萤" and board.level is not None and board.level >= 5 and _first_plane(board)
            and _progress(board)[:2] < (1, 7) and board.stage != board.first_boss)


def firefly_copy_count(board: Board, name: str) -> int | None:
    copies = _owned(board, name)
    if any(s.unit.stars not in (1, 2, 3) for s in copies):
        return None
    return sum(3 ** (s.unit.stars - 1) for s in copies)


def _dahlia_count(board: Board) -> int | None:
    """流萤至少二星后才专门追大丽花。锁定或星级未明时不推算缺口。"""
    if board.core != "流萤" or not board.core_upgraded:
        return None
    if any(s.blocked and s.unit and s.unit.name == "大丽花" for s in board.slots):
        return None
    return firefly_copy_count(board, "大丽花")


def firefly_tool_target(board: Board, kind: str) -> Slot | None:

    if board.core != "流萤":
        return None
    final = board.stage == board.final_node
    choices = []
    for s in board.field:
        u = s.unit
        if s.blocked or not u or u.name in SPECIAL or u.stars not in (1, 2, 3):
            continue
        core = u.name == board.core
        if kind == "好运令牌":
            if u.equipment is None or u.equipment >= 3:
                continue
            score = (core, u.name in FIREFLY_BREAK, slot_priority(board, u, s.zone), -u.equipment)
        else:
            if _first_plane(board) and not core:
                continue
            finish_dahlia = u.name == "大丽花" and _dahlia_count(board) == 8
            target = 3 if u.name in {board.core, "雪衣"} or finish_dahlia else 2
            if u.stars >= target or (u.name not in FIREFLY_BREAK and not final and u.name not in board.lineup.preferences):
                continue
            cost = u.cost
            if cost is None:
                cost = {"流萤": 2, "波提欧": 1, "忘归人": 1, "乱破": 3, "大丽花": 3}.get(u.name)
            if kind == "员工投影仪" and (cost is None or cost > 3):
                continue
            copies = _owned(board, u.name)
            if not board.has_bench_space and not _merge_ready(copies):
                continue
            count = firefly_copy_count(board, u.name)
            if count is None or any(other.unit.stars > u.stars for other in copies):
                continue
            missing = 3 ** u.stars - count
            if missing < 1 or not (missing == 1 or core and (kind == "员工投影仪" or u.stars == 1) or final):
                continue
            score = (core and kind == "员工投影仪" and (u.stars == 1 or _level_six_firefly(board)), missing == 1, core,
                     u.name in FIREFLY_BREAK, -missing, cost or 0, slot_priority(board, u, s.zone))
        choices.append((score, s))
    return max(choices, key=lambda choice: choice[0])[1] if choices else None


def _firefly_saving_copies(board: Board) -> bool:
    return (board.core == "流萤" and board.level in (6, 7) and board.core_ready
            and (board.gold or 0) >= 32 and len(board.empty_bench) >= 2
            and len({s.unit.name for s in board.field if s.unit} & FIREFLY_BREAK) >= 2)


# 流萤独立评分。优先击破、成装、升星与保命，排除强制换人、扣费及改变合成规则的选项。
# -1 排除，0 无明显收益，1 至 5 为递增优先级。策略只引用本模块的表。
FIREFLY_ENVIRONMENT_SCORES: dict[str, int] = {
    "火药味": 5,
    "特权阶级": 3,
    "增发货币": 4,
    "深井角斗场": 0,
    "经济过热": 0,
    "二手市场": 1,
    "人身意外险": 5,
    "过剩经费": 5,
    "人才引进": 2,
    "彩虹时代": 1,
    "黄金时代": 0,
    "白银时代": 5,
    "蓝海": -1,
    "轮岗": -1,
    "三星佩佩": 1,
    "粗星佩佩": 1,
    "战争边疆": -1,
    "劳务派遣合同": 1,
    "经济严重过热": 1,
    "长线利好": 2,
    "人才下沉": 4,
    "联席决策": 1,
    "头彩": 1,
    "尾彩": 1,
    "红钻贵族": 4,
    "蓝钻贵族": 4,
    "英雄登场": 1,
    "命运礼物": 1,
    "银·金·彩": 3,
    "战力提升": 3,
    "战力飙升": 4,
    "成功经验": 2,
    "人才储备": 1,
    "进化算法": 5,
    "敌后破坏": 4,
    "策略大师": 1,
    "提前登场": -1,
    "刷刷刷": 3,
    "光环采购": 3,
    "青梅牛马": 1,
    "仙舟舰队邀请": 2,
    "奇兽花园邀请": 1,
    "幻月游戏邀请": 0,
    "星间旅人邀请": 0,
    "开拓银轨邀请": 1,
    "星核猎手邀请": 2,
    "小小巨人邀请": 1,
    "梦境交织邀请": 0,
    "黄金大饭店邀请": 0,
    "追击邀请": 0,
    "持续伤害邀请": 0,
    "群攻邀请": 0,
    "连击邀请": 0,
    "击破邀请": 5,
    "召唤邀请": 0,
    "欢愉邀请": 0,
    "反击邀请": 0,
    "能量邀请": 0,
    "仙舟舰队概念股": 1,
    "奇兽花园概念股": 1,
    "幻月游戏概念股": 0,
    "开拓银轨概念股": 1,
    "千星商会概念股": 0,
    "追击概念股": 4,
    "持续伤害概念股": 0,
    "群攻概念股": 3,
    "连击概念股": 0,
    "击破概念股": 5,
    "召唤概念股": 0,
    "欢愉概念股": 0,
    "反击概念股": 0,
    "能量概念股": 0,
}

FIREFLY_INVESTMENT_SCORES: dict[str, int] = {
    "开源节流": 4,
    "商业间谍": 3,
    "概率事件": 4,
    "天降救兵": 2,
    "被动收入": 2,
    "及时雨": 3,
    "利息上调": 4,
    "买断制": 0,
    "本金充裕": 4,
    "本金充裕+": 4,
    "节节高升": 2,
    "彩虹矿": 2,
    "彩虹矿+": 2,
    "晋升名额": 1,
    "公司严选": 2,
    "爆晶矿·彩": 5,
    "淘金客": 3,
    "高效决策": -1,
    "奋斗协议": -1,
    "临时工合约": 3,
    "武装突入": 4,
    "黄晶矿工": 2,
    "黄金投资": 4,
    "决议：娱乐星球": -1,
    "伟大征服": 2,
    "孪生姵姵": 0,
    "价值投资·彩": 3,
    "节假日礼盒": 1,
    "藏一手": 5,
    "控制规模": -1,
    "星际和平保险": 5,
    "采购专员·彩": 0,
    "金币大使叽米": 4,
    "武器批发商": 3,
    "远见": -1,
    "搜打撤": 3,
    "不等价交换": -1,
    "着眼当下": -1,
    "装备变现": 3,
    "装备变现+": 4,
    "中坚接力": 1,
    "再议一次·彩": 3,
    "分批扩招": 2,
    "星徽大使叽米": 3,
    "仙舟舰队星徽套组": 2,
    "奇兽花园星徽套组": 1,
    "幻月游戏星徽套组": 1,
    "星间旅人星徽套组": 1,
    "开拓银轨星徽套组": 1,
    "星核猎手星徽套组": 1,
    "小小巨人星徽套组": 2,
    "梦境交织星徽套组": 1,
    "黄金大饭店星徽套组": 0,
    "追击星徽套组": 0,
    "持续伤害星徽套组": 0,
    "群攻星徽套组": 0,
    "连击星徽套组": 0,
    "击破星徽套组": 5,
    "召唤星徽套组": 1,
    "欢愉星徽套组": 1,
    "反击星徽套组": 1,
    "能量星徽套组": 1,
    "治疗星徽套组": 2,
    "守护星徽套组": 1,
    "优势火力论": 3,
    "财富就是力量": 2,
    "复印件": 1,
    "客制化服务": 3,
    "军备供应链": 4,
    "公司军火更新·彩": -1,
    "手枪发烧友": 1,
    "多元化团队": 3,
    "终身学习": 1,
    "佩佩客串": 2,
    "入职礼包": 2,
    "独家代言": -1,
    "精密拆装·彩": 1,
    "好运令牌·彩": 3,
    "全都要·彩": 3,
    "分解万物": -1,
    "脱颖而出": 4,
    "融合召唤": -1,
    "环保大使叽米": 4,
    "跨界礼包": 4,
    "人脉网络": 2,
    "人脉网络+": 2,
    "扩编筹备": 3,
    "人脉进阶": 1,
    "独乐乐不如众乐乐": 0,
    "幸运之子": 2,
    "超光速提拔": 1,
    "战术义眼": 2,
    "战术义眼+": 2,
    "战术义眼++": 2,
    "榜样的力量·彩": 3,
    "佩佩驾到": 1,
    "万箭齐发": 1,
    "后勤超响应": 0,
    "三五成群": 2,
    "更快，更幸运": 3,
    "打通上下游·彩": 4,
    "野蛮成长": 3,
    "攻防一体": 2,
    "幸运闪避EX": 3,
    "羁绊的力量": 3,
    "定点爆破": 4,
    "乱成一锅粥": -1,
    "乱成一锅粥+": -1,
    "扩张的代价": -1,
    "定期福利": 3,
    "孪生素数": 2,
    "加油站": 2,
    "价值投资·金": 2,
    "枪在手": 2,
    "枪在手+": 3,
    "小复制": 4,
    "小复制+": 4,
    "延迟收益": 1,
    "市场活力": 3,
    "不要小看我们的羁绊": 0,
    "星级压制": 1,
    "彩虹期货": 2,
    "彩虹期货+": 2,
    "采购专员·金": -1,
    "长期主义": 3,
    "长期主义+": 4,
    "星变": 2,
    "嘴硬": -1,
    "固定理财": 1,
    "固定理财+": 1,
    "市场混乱": -1,
    "爆晶矿·金": 5,
    "大裁员": -1,
    "四费晋升": 3,
    "空仓": 1,
    "空仓+": 1,
    "超发货币": -1,
    "人才空洞": 2,
    "人才济济": 0,
    "剩余价值": 2,
    "成本控制": 5,
    "五百强": 1,
    "大扩招": -1,
    "白银投资": 3,
    "专家招募": 3,
    "专家招募+": 3,
    "全都要·金": 3,
    "广聚天下英才": 3,
    "双星馈赠": 2,
    "人才大礼包": 2,
    "人才大礼包+": 3,
    "人才大礼包++": 3,
    "新人报到": 1,
    "换角开演": 1,
    "刷新连锁": 2,
    "刷新连锁+": 2,
    "再议一次·金": 3,
    "仙舟舰队星徽": 2,
    "奇兽花园星徽": 0,
    "幻月游戏星徽": 0,
    "星间旅人星徽": 1,
    "开拓银轨星徽": 1,
    "星核猎手星徽": 2,
    "小小巨人星徽": 2,
    "梦境交织星徽": 0,
    "黄金大饭店星徽": 0,
    "追击星徽": 0,
    "持续伤害星徽": 0,
    "群攻星徽": 0,
    "连击星徽": 0,
    "击破星徽": 5,
    "召唤星徽": 0,
    "欢愉星徽": 0,
    "反击星徽": 0,
    "能量星徽": 2,
    "治疗星徽": 0,
    "守护星徽": 0,
    "幸运星祝福": 2,
    "折叠小刀祝福": 0,
    "和平手枪祝福": 0,
    "公司军火更新·金": -1,
    "回收计划": -1,
    "回收计划+": -1,
    "升级锅炉": -1,
    "秘密典籍": 2,
    "秘密典籍+": 3,
    "全武行": 1,
    "这么大的钻石": 2,
    "红钻闪耀": 4,
    "蓝钻闪耀": 4,
    "精密拆装·金": 2,
    "好运令牌·金": 3,
    "好运来": -1,
    "黄金垃圾": 3,
    "奇美成长记": 0,
    "舰装焕新": 1,
    "幻月集结": 1,
    "全速开拓": 2,
    "全速开拓+": 2,
    "终结加演": 1,
    "伙伴总动员": 1,
    "愈挫愈烈": 0,
    "阿哈大悦": 0,
    "人海战术": 1,
    "打通上下游·金": 4,
    "独狼": 3,
    "中产阶级": 3,
    "前段发力": 2,
    "三三三": 4,
    "创伤小组": -1,
    "绕口令": 2,
    "榜样的力量·金": 2,
    "OOTD·金": 1,
    "打人就打脸·金": 3,
    "团队力量·金": 2,
    "钻石恒永久": 4,
    "星魂升华": 3,
    "爆仓": 3,
    "终身雇佣": -1,
    "高端人才投资": 2,
    "超额幸运": 1,
    "退化": 5,
    "特战资金": 2,
    "特战资金+": 2,
    "经验到账": 2,
    "免费午餐": 4,
    "二费援军": 3,
    "三费援军": 2,
    "四费援军": 3,
    "存款回报": 2,
    "尾款交付": 3,
    "打捞人才库": 2,
    "打捞人才库+": 2,
    "胜利，还是胜利": 1,
    "全队的希望": 3,
    "黄金期货": 2,
    "黄金期货+": 2,
    "返利": 0,
    "返利+": 1,
    "规模效应": 4,
    "军火贸易": 2,
    "军火贸易+": 3,
    "以战养战": 3,
    "人才激励": 4,
    "人才激励+": 4,
    "成长基金": 2,
    "武力刷新": 1,
    "节省工位": -1,
    "躺平": -1,
    "公司人才流动": -1,
    "市场干预": -1,
    "恢复生机": 3,
    "扩充团队": 2,
    "武装支援": 2,
    "武装支援+": 2,
    "爆晶矿·银": 5,
    "全员晋升": -1,
    "合并同类项": 3,
    "无伤通关": 1,
    "招聘资金": 3,
    "招聘资金+": 2,
    "气氛组": 2,
    "气氛组+": 2,
    "健康充值": 5,
    "溜佩佩": 2,
    "溜佩佩+": 1,
    "招财狗": 1,
    "成长的快乐": 2,
    "二极管": 3,
    "免费升舱": 2,
    "星星相印": 2,
    "片场解散": -1,
    "投资升级": 1,
    "实习生培养计划": 1,
    "买彩票": 2,
    "买彩票+": 2,
    "公司军火更新·银": -1,
    "许诺特权": 1,
    "赌神·银": 0,
    "钻石商人": -1,
    "保险": 2,
    "自由市场": 5,
    "先亏后盈": -1,
    "精密拆装·银": 1,
    "好运令牌·银": 3,
    "全都要·银": -1,
    "无害垃圾": 2,
    "团队力量·银": 1,
    "应援团": 4,
    "正能量": 2,
    "完美开局": 1,
    "基层贡献": 1,
    "榜样的力量·银": 1,
    "当头一棒": 3,
    "简单模式": 4,
    "难度修改器": 4,
    "幸运喷雾": 2,
    "免战牌": 3,
}

FIREFLY_HALO_SCORES: dict[str, int] = {
    "蚁群效应": 2,
    "一瞬提拔": 1,
    "双数跃迁": 5,
    "三项冠军": 2,
    "五冕之王": 5,
    "光环辐射": 2,
    "集气勇者": 3,
    "天可汗": 2,
    "全阶共鸣": 3,
    "刷新视界": 2,
    "社交达人": 1,
    "战场学者": 3,
    "战场学者·精英": 4,
    "自我拷贝": 2,
    "领猎人": 1,
    "刷新视界·进阶": 2,
    "与死神赛跑": 3,
    "囤金勇者": 3,
    "未来增援": 2,
    "高傲巨人": 3,
    "炼金术": 2,
    "狂热连胜": 2,
    "全勤底薪": 2,
    "纳米改件": 3,
    "邀请函": 1,
    "共生战衣": -1,
    "脆弱杀手": 4,
    "虚弱猎手": 3,
    "信心激励": 2,
    "飞速进场": 4,
    "刀具收藏家": 0,
    "枪炮收藏家": 0,
    "战技点奖池": 0,
    "终结火铳": 2,
    "渐冻寒潮": 0,
    "疾行派对客": 3,
    "追忆回唤者": 1,
    "伤痕击破者": 5,
    "乱披风拳法": -1,
    "毒药专家": 3,
    "天选幸运儿": 1,
    "涡轮增压": 4,
    "遇强则强": 3,
    "前台专家": 3,
    "后台专家": 1,
    "花团锦簇": 1,
    "如履添翼": 4,
    "终结精英": 2,
    "重甲护卫": 1,
    "天才医师": 1,
    "守阵者": 1,
    "速度专家": 5,
    "薪火相传": -1,
    "强化激素": 2,
    "普攻精英": 1,
    "战技精英": 2,
    "收割者": 2,
    "从师": 1,
    "连携追击": 0,
    "星狩誓言": 4,
    "黑洞引力": 3,
    "双数成阵": 4,
    "意志传承": -1,
    "富翁的梦泡": 2,
    "闭关": -1,
    "弑君王储": 1,
    "靴履收藏家": 0,
    "逐日": 3,
    "枯海行者": -1,
    "心灵激励师": 4,
    "四维狂潮": 0,
    "闪耀蓝星": 3,
    "替罪羊": -1,
    "自我拷贝·过载": 2,
    "社交大师": 2,
    "幸运勇者": 1,
    "苦战寻宝": 1,
    "灵魂打击者": 5,
    "风眼骑士": -1,
    "救世主": -1,
    "命定主角": 2,
    "仰卧起坐": 3,
}

FIREFLY_HALO_ROLES: dict[str, tuple[str, ...]] = {
    "蚁群效应": ("流萤",),
    "双数跃迁": ("流萤",),
    "三项冠军": ("流萤", "雪衣", "乱破", "忘归人"),
    "五冕之王": ("雪衣",),
    "光环辐射": ("流萤", "雪衣", "大丽花", "花火", "忘归人"),
    "集气勇者": ("流萤",),
    "天可汗": ("流萤",),
    "全阶共鸣": ("流萤",),
    "刷新视界": ("大丽花", "忘归人", "花火", "寒鸦"),
    "社交达人": ("大丽花", "忘归人", "花火", "寒鸦"),
    "战场学者": ("流萤", "雪衣", "大丽花", "花火", "忘归人"),
    "战场学者·精英": ("流萤", "雪衣", "大丽花", "花火", "忘归人"),
    "自我拷贝": ("流萤", "雪衣", "大丽花"),
    "领猎人": ("大丽花", "忘归人", "花火", "寒鸦"),
    "刷新视界·进阶": ("大丽花", "忘归人", "花火", "寒鸦"),
    "与死神赛跑": ("流萤",),
    "囤金勇者": ("流萤",),
    "未来增援": ("流萤", "雪衣", "大丽花"),
    "高傲巨人": ("流萤",),
    "炼金术": ("流萤",),
    "狂热连胜": ("流萤",),
    "全勤底薪": ("大丽花", "忘归人", "花火", "寒鸦"),
    "纳米改件": ("流萤",),
    "邀请函": ("大丽花", "忘归人", "花火", "寒鸦"),
    "脆弱杀手": ("流萤", "雪衣", "波提欧", "乱破"),
    "虚弱猎手": ("流萤", "雪衣", "波提欧", "乱破"),
    "飞速进场": ("流萤", "雪衣", "大丽花", "花火", "忘归人"),
    "终结火铳": ("流萤",),
    "疾行派对客": ("流萤",),
    "追忆回唤者": ("雪衣", "乱破", "波提欧"),
    "伤痕击破者": ("流萤", "雪衣", "波提欧", "乱破"),
    "毒药专家": ("流萤",),
    "天选幸运儿": ("雪衣", "乱破", "波提欧"),
    "涡轮增压": ("流萤", "雪衣", "大丽花", "花火", "忘归人"),
    "遇强则强": ("流萤",),
    "前台专家": ("流萤",),
    "花团锦簇": ("灵砂", "风堇", "白露", "藿藿"),
    "如履添翼": ("流萤", "雪衣", "波提欧", "乱破"),
    "终结精英": ("流萤",),
    "重甲护卫": ("灵砂", "白露", "风堇", "藿藿"),
    "天才医师": ("灵砂", "风堇", "白露", "藿藿"),
    "守阵者": ("灵砂", "白露", "风堇", "藿藿"),
    "速度专家": ("流萤", "雪衣", "波提欧", "乱破"),
    "普攻精英": ("波提欧", "寒鸦"),
    "战技精英": ("流萤",),
    "收割者": ("流萤",),
    "从师": ("流萤", "雪衣", "大丽花", "花火", "忘归人"),
    "星狩誓言": ("流萤",),
    "黑洞引力": ("流萤",),
    "双数成阵": ("流萤",),
    "富翁的梦泡": ("流萤",),
    "弑君王储": ("雪衣", "乱破", "波提欧"),
    "逐日": ("流萤",),
    "心灵激励师": ("流萤", "雪衣", "波提欧", "乱破"),
    "闪耀蓝星": ("流萤",),
    "自我拷贝·过载": ("流萤", "雪衣", "大丽花"),
    "社交大师": ("大丽花", "忘归人", "花火", "寒鸦"),
    "幸运勇者": ("雪衣", "乱破", "波提欧"),
    "苦战寻宝": ("大丽花", "忘归人", "花火", "寒鸦"),
    "灵魂打击者": ("流萤", "雪衣", "波提欧", "乱破"),
    "命定主角": ("流萤", "雪衣", "大丽花", "忘归人", "波提欧", "乱破"),
    "仰卧起坐": ("流萤",),
    "信心激励": ("花火", "寒鸦"),
    "强化激素": ("花火", "寒鸦"),
    "一瞬提拔": ("波提欧", "忘归人", "灵砂"),
    "后台专家": ("大丽花", "忘归人", "寒鸦"),
}


# 每条规则直接在整数档位上调整。基础分为 -1 或 0 时，不因局面变化启用。
def firefly_halo_score(title: str, holder: Unit, board: Board | None = None) -> int | None:
    base = FIREFLY_HALO_SCORES.get(title)
    if base is None or base <= 0:
        return base

    def adjust(delta: int) -> int:
        return min(5, max(1, base + delta))

    stars, gear = holder.stars, holder.equipment
    if title == "一瞬提拔":
        return base if (holder.cost or SUPPLY_COST.get(holder.name)) == 1 and stars in (1, 2, 3) else 0
    if title == "双数跃迁":
        if (holder.cost or SUPPLY_COST.get(holder.name)) != 2 or stars not in (1, 2):
            return 0
        return base if stars == 1 else adjust(-1)
    if title in ("未来增援", "自我拷贝", "自我拷贝·过载"):
        return base if stars in (1, 2) else 0
    if title == "三项冠军":
        count = int(stars == 3) + int(gear == 3) + int((holder.cost or SUPPLY_COST.get(holder.name)) == 3)
        return adjust(count - 2) if count else 0
    if not board:
        return base
    if title == "高傲巨人":
        return base if board.used < board.capacity else 0
    if title == "炼金术":
        return base if board.gold is not None and board.gold >= 20 and not should_buy_exp(board, 4) else 0
    if holder.name != _LINEUP.core:
        return base
    field = [s.unit for s in board.field if s.unit and not s.blocked]
    if title == "双数成阵":
        total = sum(u.stars or 0 for u in field if (u.cost or SUPPLY_COST.get(u.name)) == 2)
        return adjust(min(total // 2, 3) - 2)
    if title == "速度专家":
        return base if board.firefly_core_gear_ready else adjust(-1)
    if title == "星狩誓言":
        weight = sum({1: 1, 2: 2, 3: 4, 4: 8}.get(s.unit.stars, 0) for s in board.field
                     if s.zone == "front" and s.unit and not s.blocked and s.unit.name != holder.name)
        return adjust(sum(weight >= threshold for threshold in (3, 5, 7)) - 2)
    if title == "与死神赛跑":
        lost = max(0, 100 - board.hp) if board.hp is not None else 0
        return adjust(sum(lost >= threshold for threshold in (20, 30, 50, 60)) - 2)
    if title == "全阶共鸣":
        return adjust(int({1, 2, 3, 4, 5} <= {u.cost or SUPPLY_COST.get(u.name) for u in field}))
    if title in ("囤金勇者", "富翁的梦泡"):
        gold = board.gold or 0
        if title == "囤金勇者":
            return adjust(0 if gold >= 42 else -1 if gold >= 12 else -2)
        return base if gold >= 40 else adjust(-1)
    if title == "纳米改件":
        return base if board.firefly_core_gear_ready else adjust(-2) if gear else 0
    if title == "集气勇者":
        count = len({u.name for u in field} & FIREFLY_BREAK)
        return adjust(0 if count >= 5 else -1 if count >= 3 else -2)
    if title == "蚁群效应":
        stacks = sum(1 + (u.stars == 3) for u in field if (u.cost or SUPPLY_COST.get(u.name)) == 1)
        return adjust(1 if stacks >= 3 else 0 if stacks == 2 else -1) if stacks else 0
    if title.startswith("战场学者"):
        return base if board.level and board.level < 9 else adjust(-1)
    if title == "狂热连胜" and board.recent_loss:
        return adjust(-1)
    return base


def retired_gear_holders(board: Board) -> tuple[Slot, ...]:
    """布阵完成后回收闲置装备。生存备份和流萤备份保留配装。"""
    if board.core != "流萤" or board.used != board.capacity or not board.lineup:
        return ()
    roster = board.lineup.preferences
    candidates = []
    for slot in board.slots:
        unit = slot.unit
        if slot.zone != "bench" or slot.blocked or not unit or not unit.removable_equipment or not unit.stars or unit.name in SPECIAL:
            continue
        if (unit.name in BREAK_SUPPORTS | {"雪衣"} and any(u.name == "雪衣" for u in board.units)
                and not any(s.unit and s.unit.name == unit.name for s in board.field)):
            continue
        if board.stage == board.final_node:
            candidates.append(slot)
            continue
        if unit.name == board.core or unit.name in board.sustain:
            continue
        stronger_on_field = any(s.unit and s.unit.name == unit.name and (s.unit.stars or 0) > unit.stars
                                for s in board.field)
        if unit.name not in roster or stronger_on_field:
            candidates.append(slot)
    return tuple(sorted(candidates, key=lambda s: (-s.unit.removable_equipment, s.index)))


def surplus_support_copies(board: Board) -> tuple[Slot, ...]:
    if board.core != "流萤" or not board.lineup:
        return ()
    capped = {s.unit.name for s in board.field if s.unit and (s.unit.stars or 0) >= 2 and not s.blocked}
    capped.intersection_update(board.lineup.preferences)
    capped.difference_update(SPECIAL | {"流萤", "雪衣"})
    # 终战不再从四五张起步追九张，回收无法兑现的一星副本。
    retire_dahlia = board.stage == board.final_node and _dahlia_count(board) in (4, 5)
    if not retire_dahlia and not any(s.unit.stars == 3 for s in _owned(board, "大丽花")):
        capped.discard("大丽花")
    return tuple(s for s in board.slots if s.zone == "bench" and not s.blocked and s.unit
                 and s.unit.name in capped and s.unit.stars == 1 and s.unit.equipment == 0 and not s.unit.has_halo)


HACKER_CHIP = "破解芯片"


def hacker_chip_holder(board):
    return next((s for s in board.field if s.unit and not s.blocked and s.unit.name == "银狼LV.999"), None)


FIREFLY_GOAL_GEAR = ("反重力皮靴", "光速螺旋桨", "火力风暴潮", "反螺旋舞步", "星航履", "杀红眼")
FIREFLY_CORE_GEAR = frozenset(("反重力皮靴", "光速螺旋桨"))
DIAMOND_MATERIALS = (cw.RED_DIAMOND, cw.BLUE_DIAMOND)
FIREFLY_MATERIALS = frozenset(("轮滑鞋", "以太钻头"))
SURVIVAL_GEAR = ("绝对热量", "闪光手榴弹", "痛觉阻断芯片", "很硬的甲", "掩体生成枪", "生命之环")
SURVIVAL_PARTS = frozenset(("生命之花", "和平手枪", "量产型装甲", "光能电池"))


def spare_drill_pair(inventory, worn, *, reserve_grenade=False):
    """留下螺旋桨和首件生存装的材料，仅用多出来的实物给流萤做过渡钻头。"""
    drills = [entry for entry in inventory if entry[1] == "以太钻头"]
    if len(drills) < 2 or worn is not None and "虫洞掘进钻头" in worn:
        return None
    keep = int(worn is not None and "光速螺旋桨" not in worn)
    if reserve_grenade and any(name == "量产型装甲" for _, name in inventory):
        keep += 1
    if len(drills) < 2 + keep or drills[0][0] == drills[1][0]:
        return None
    return drills[0], drills[1]


def available_firefly_goals(inventory):
    """背包中的目标成装，以及用两个不同实物格可以合成的目标件。"""
    materials = [name for _, name in inventory if name in cw.BASIC]
    ready = {name for _, name in inventory if name in FIREFLY_GOAL_GEAR}
    for pair in combinations(materials, 2):
        item = RECIPES.get(frozenset(pair))
        if item in {"反重力皮靴", "光速螺旋桨"}:
            ready.add(item)
    return ready


def firefly_gear_quality(names):
    """先拿一双反重力皮靴，再补螺旋桨与第二双皮靴，星航履可临时补位。"""
    boot_count = min(2, names.count("反重力皮靴"))
    return (boot_count > 0, "光速螺旋桨" in names, boot_count, "火力风暴潮" in names, "反螺旋舞步" in names,
            "星航履" in names, "杀红眼" in names)


def firefly_refit_improves(worn, goals, *, temporary=False):
    """未读出的图标可能已经是核心件。只有各种可能下都能提升时才消耗扳手。"""
    if not goals:
        return False
    unknown = [i for i, name in enumerate(worn) if name is None]
    possibilities = (None,) if temporary else (None, *FIREFLY_GOAL_GEAR)
    for values in product(possibilities, repeat=len(unknown)):
        known = list(worn)
        for i, value in zip(unknown, values):
            known[i] = value
        current = firefly_gear_quality(known)
        if not any(firefly_gear_quality((*known[:i], *known[i+1:], goal)) > current
                   for i in range(len(known)) for goal in goals):
            return False
    return True


def ally_inventory(inventory, board):
    """按实物预留流萤仍缺的成品和散件，返回这次能花在队友身上的格子。"""
    boots, prop = "反重力皮靴", "光速螺旋桨"
    worn = Counter(board.firefly_worn_goals)
    used_boots = max(worn[boots], 2 if board.firefly_full_set else int(board.firefly_core_gear_ready))
    used_prop = max(worn[prop], int(board.firefly_full_set or board.firefly_core_gear_ready))
    wanted = Counter({boots: max(0, 2 - used_boots), prop: max(0, 1 - used_prop)})
    free = []
    for entry in inventory:
        name = entry[1]
        if wanted[name] > 0:
            wanted[name] -= 1
        else:
            free.append(entry)
    parts = Counter({"轮滑鞋": 2 * wanted[boots] + wanted[prop], "以太钻头": wanted[prop]})
    # 终战奖励已收齐，单只散鞋合不出第二双皮靴，留给队友凑成装。
    if (board.stage and board.stage == board.final_node and board.firefly_core_gear_ready
            and wanted[boots] == 1 and not wanted[prop] and sum(n == "轮滑鞋" for _, n in free) == 1):
        parts["轮滑鞋"] = 0
    spare = []
    for entry in free:
        if parts[entry[1]] > 0:
            parts[entry[1]] -= 1
        else:
            spare.append(entry)
    return tuple(spare)


def survival_recipe(inventory, board, recipients):
    materials = [(point, name) for point, name in ally_inventory(inventory, board) if name in cw.BASIC]
    choices = []
    for a, b in combinations(materials, 2):
        pair = frozenset((a[1], b[1]))
        name = RECIPES.get(pair)
        if name not in SURVIVAL_GEAR or not any(survival_recipient(board, slot, name) for slot in recipients):
            continue
        choices.append((SURVIVAL_GEAR.index(name), name, a, b))
    return min(choices)[1:] if choices else None


def surplus_for_reforge(inventory, *, needs_survival, seek_drill=False, seek_second_boot=False):
    materials = [(point, n) for point, n in inventory if n in cw.BASIC]
    counts = Counter(n for _, n in materials)
    if seek_drill:
        if not counts["轮滑鞋"] or counts["以太钻头"]:
            return None
    elif len(materials) < (2 if seek_second_boot else 3) or counts["轮滑鞋"] >= 3:
        return None
    protect = {"以太钻头": int(needs_survival or not seek_second_boot)}
    if needs_survival:
        protect.update({n: 1 for n in SURVIVAL_PARTS})
    options = [(counts[n] - protect.get(n, 0), n not in SURVIVAL_PARTS, pt, n)
               for pt, n in materials if n != "轮滑鞋" and counts[n] > protect.get(n, 0)]
    return max(options)[2:] if options else None


def survival_recipient(board, slot, name):
    if not slot.unit or slot.zone == "bench" or slot.unit.name == board.core:
        return False
    if (name == "很硬的甲" and slot.zone == "front" and slot.unit.name == "波提欧"
            and board.stage.startswith(("2-", "3-")) and board.firefly_core_gear_ready):
        return any(s.unit and s.unit.name in board.sustain and s.unit.equipment for s in board.field)
    if name in ("痛觉阻断芯片", "很硬的甲"):
        return slot.unit.name in board.sustain
    return name in SURVIVAL_GEAR


def reserved_for_firefly(action: Equipment) -> bool:
    if not action.ingredients:
        return action.name in FIREFLY_CORE_GEAR | FIREFLY_MATERIALS
    if FIREFLY_MATERIALS.intersection(action.ingredients):
        return True
    known_recipe = RECIPE_PARTS.get(action.name)
    if known_recipe is not None:
        return not FIREFLY_MATERIALS.isdisjoint(known_recipe)
    return any(part not in cw.BASIC for part in action.ingredients) or len(action.ingredients) != 2


def uses_second_boot_material(action: Equipment, spare_skates: int | None) -> bool:
    if spare_skates is None:
        return False
    if not action.ingredients:
        return action.name == "反重力皮靴" or action.name == "轮滑鞋" and not spare_skates
    required = action.ingredients.count("轮滑鞋")
    if action.name in SKATE_RECIPES:
        required = max(required, 2 if action.name == "反重力皮靴" else 1)
    elif not action.name and any(part not in cw.BASIC for part in action.ingredients):
        required += sum(part not in cw.BASIC for part in action.ingredients)
    return required > spare_skates


def xueyi_handoff_items(board, snow, worn, offered):
    # 只接有输出收益的成装，普通材料、生存装和其他岗位的专用装留给原来的分配规则。
    order = (XUEYI_STORM, XUEYI_SAW, "斩首行动", "虫洞掘进钻头", "行星钻地弹", "杀红眼",
             "追逐星辰", "反卫星狙击枪", "光速螺旋桨", "反重力皮靴", "星航履")
    return tuple(n for n in order if n in offered and worn.count(n) < (2 if n == XUEYI_STORM else 1)
                 and (n != XUEYI_SAW or snow.zone == "front")
                 and (n not in FIREFLY_CORE_GEAR or board.firefly_full_set))


def equipment_override(board, option, *, core, imminent, sustain):
    unit = option.slot.unit
    item = option.action.name
    worn = set(option.worn)
    if core and item and item.endswith("星徽"):
        return 0
    if item == "财富宝钻":
        if core or unit.name not in FIREFLY_BREAK or option.slot.zone == "bench":
            return 0
        return 190 if unit.name in {"忘归人", "大丽花", "乱破"} else 180
    if item == XUEYI_STORM and board.xueyi_storm_count < 2 and any(
            s.unit and not s.blocked and s.unit.name == "雪衣" for s in board.slots):
        if unit.name != "雪衣" or option.worn.count(item) >= 2:
            return 0
        if not board.firefly_core_gear_ready and reserved_for_firefly(option.action):
            return 0
        return 205
    if board.needs_survival_gear:
        if item in SURVIVAL_GEAR:
            if (not survival_recipient(board, option.slot, item) or item in worn
                    or not board.firefly_core_gear_ready and reserved_for_firefly(option.action)):
                return 0
            return 242 - 8 * SURVIVAL_GEAR.index(item) + (4 if sustain else 0)
        if item in SURVIVAL_PARTS or SURVIVAL_PARTS.intersection(option.action.ingredients):
            return 0
    if item == "很硬的甲":
        if unit.name == "波提欧" and item not in worn and survival_recipient(board, option.slot, item):
            return 185
        return 135 if sustain and not core and item not in worn else 0
    if item == "痛觉阻断芯片" and sustain and not core and item not in worn and board.firefly_core_gear_ready:
        return 180
    if (item in SURVIVAL_GEAR and unit.name == "风堇" and not option.action.ingredients
            and item not in worn):
        return 174 - SURVIVAL_GEAR.index(item)
    if item == "胜利之旗" and not core:
        return 118 + 6 * (unit.name in {"寒鸦", "千冶·刃", "忘归人", "大丽花"}) if item not in worn else 72
    if item == "随便骰子":
        return 42 if not core and not option.worn and unit.name != "雪衣" and not sustain else 0
    if item == "虫洞掘进钻头":
        if item in worn or not core and option.action.ingredients and not board.firefly_core_gear_ready:
            return 0
        if core:
            return 130
        return {"雪衣": 142, "乱破": 136, "波提欧": 124, "忘归人": 105, "大丽花": 97}.get(unit.name, 0)
    if item == "高周波电锯":
        if option.slot.zone != "front":
            return 0
        if unit.name == "雪衣":
            return 204 if item not in worn else 0
        if core:
            return 115 if item not in worn else 72
        # 席位即将变化，等部署到账再把前台专用成装交给队友。
        if deployment(board):
            return 0
        return 78 if unit.is_output else 52
    if item == "天基轨道炮":
        if option.slot.zone != "back" or unit.name not in ("乱破", "雪衣") or item in worn:
            return 0
        return 124 if (unit.stars or 0) >= 2 else 96
    if item == "永动机":
        if item in worn or option.slot.zone == "bench":
            return 0
        if unit.name == "大丽花" and option.slot.zone == "back":
            return 155
        return 143 if unit.name == "花火" else 0
    if item == "杀红眼" and not core and unit.name in {"雪衣", "乱破", "波提欧"}:
        if item in worn or any(s.unit and s.unit.name == board.core and s.unit.equipment in (0, 1, 2)
                               for s in board.field):
            return 0
        return 108 if unit.name == "雪衣" else 94
    if item == "斩首行动":
        if item in worn:
            return 0
        return {board.core: 136, "雪衣": 144, "乱破": 133, "波提欧": 121}.get(unit.name, 0)
    if item == KINETIC_SWORD:
        if option.slot.zone != "front" or item in worn:
            return 0
        return 120 if core else 95 if unit.name in {"雪衣", "乱破", "波提欧"} else 62 if unit.name in FIREFLY_BREAK else 0
    if item == "幻造巨铠":
        if option.slot.zone != "front" or item in worn:
            return 0
        return 80 + 10 * unit.is_output + 4 * (unit.name in FIREFLY_BREAK)
    if item == "行星钻地弹":
        if core or item in worn or (option.action.ingredients and not board.firefly_core_gear_ready):
            return 0
        return {"忘归人": 151, "大丽花": 146, "翡翠": 144, "雪衣": 143, "乱破": 140,
                "波提欧": 129, "千冶·刃": 126}.get(unit.name, 0)
    if item == "信心注入器" and unit.name in {"花火", "星期日", "布洛妮娅", "刻律德菈", "昔涟", "娜塔莎"}:
        return 132 if item not in worn else 44
    uses_skates = bool(option.action.ingredients) and (
        "轮滑鞋" in option.action.ingredients or item in SKATE_RECIPES)
    if (not core and unit.is_output and item in (DAMAGE | {"反重力皮靴", "光速螺旋桨", "星航履"})
            and any(s.zone == "front" and s.unit and s.unit.name == board.core
                    and s.unit.equipment in (0, 1, 2) for s in board.field)):
        return 0
    if not core and not board.firefly_core_gear_ready and reserved_for_firefly(option.action):
        return 0
    if (core and uses_skates and item not in {"反重力皮靴", "光速螺旋桨"}
            and board.stage != board.final_node
            and (option.worn.count("反重力皮靴") < 2 or "光速螺旋桨" not in worn)):
        return 0
    if core and item == "光速螺旋桨":
        return 165 if item not in worn else 75
    if item == "反重力皮靴":
        if core:
            if item not in worn:
                return 172
            has_room = len(option.worn) < 2 or "光速螺旋桨" in worn
            if option.worn.count(item) >= 2 or not has_room:
                return 0
            return 159
        if unit.name == "寒鸦":
            return 141
        if not imminent:
            return 0
    if core and item == "星航履" and item not in worn:
        return 152 if len(option.worn) < 2 or "光速螺旋桨" in worn else 0
    if core and item == "火力风暴潮":
        return 155 if item not in worn else 65
    if core and item == "反螺旋舞步":
        return 153 if item not in worn else 65
    return None


ITEM_PRIORITIES = ("反重力皮靴", "光速螺旋桨", "火力风暴潮", "轮滑鞋", "星航履", "以太钻头", "反螺旋舞步",
                 "光能电池", "折叠小刀", "生命之花")


def _eight_ready(board: Board) -> bool:
    names = {s.unit.name for s in board.slots if s.occupied and not s.blocked and s.unit}
    return (board.core in names and len(names & FIREFLY_BREAK) >= 4 and bool(names & board.sustain)
            and bool(names & {"寒鸦", "翡翠", "千冶·刃"})
            and (board.used >= 8 or board.used + _open_field_count(board) >= 8))


def _ninth_ready(board: Board) -> bool:
    """只统计能上阵的不同名队员，额外人口、重复卡和第二名生存不凑数。"""
    if board.core != "流萤" or board.level != 8 or board.used != board.capacity:
        return False
    field = {s.unit.name for s in board.field if s.unit and not s.blocked}
    candidates = _bench_candidates(board)
    names = field | {s.unit.name for s in candidates}
    if (board.core not in names or not names & board.sustain
            or len((names & set(board.lineup.preferences)) - board.sustain) < 8):
        return False
    expanded = replace(board, capacity=board.capacity + 1)
    empty = [s for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked]
    front = [s for s in board.field if s.zone == "front"]
    for source in candidates:
        if source.unit.name in board.sustain:
            if field & board.sustain:
                continue
        elif source.unit.name not in board.lineup.preferences:
            continue
        if any(can_move(expanded, source, dest) for dest in empty):
            return True
        if source.unit.front and any(_front_yielders(expanded, front, dest) for dest in empty if dest.zone == "back"):
            return True
    return False


def _level_nine_after_loss(board: Board) -> bool:
    return (board.recent_loss > 0 or board.consecutive_losses > 0) and _ninth_ready(board)


def can_expand(board: Board, price: int | None) -> bool:

    if board.level is None or board.level >= 9:
        return False
    if board.level == 8 and not (_eight_ready(board) or _ninth_ready(board)):
        return False
    if board.lineup and _progress(board)[:2] < board.lineup.level_from:
        return False
    if firefly_holds_level(board):
        return False
    if _buy_firefly_shop_six(board, price):
        return True
    if not (price == 4 and board.level is not None and board.level < 10
            and board.front_count > 0):
        return False
    if _progress(board)[0] >= 2 and board.level < 9:
        return True
    if board.used != board.capacity:
        return False
    if _level_six_firefly(board) and _progress(board)[0] == 1:
        return False
    if (board.core_ready and _progress(board)[:2] > (1, 7)
            and board.level in (6, 7, 8) and board.stage != board.final_node):
        return True
    if board.exp and _progress(board)[0] <= 2 and not _progress(board)[2]:
        total = price * cw.experience_purchases(board.exp)
        field = {s.unit.name for s in board.field if s.unit}
        if (board.core in field and len(field & FIREFLY_BREAK) >= 2 and total >= 16
                and board.gold is not None and board.gold - total < 50):
            vacancies = {s.zone for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked}
            useful = set(board.lineup.preferences) - field
            if board.capacity < 7:
                useful -= {"翡翠", "千冶·刃"}
            if field.isdisjoint(board.sustain):
                useful |= board.sustain
            if not any(s.unit.name in useful and any(_can_deploy_to(board, s.unit, z) for z in vacancies)
                       for s in _bench_candidates(board)):
                return False
        if ((board.level == 6 or _firefly_weak_opening(board)) and not board.core_ready
                and total >= 16 and (board.gold or 0) < total + 30):
            needed = (FIREFLY_BREAK - field) | (board.sustain if field.isdisjoint(board.sustain) else set())
            if not any(s.unit.name in needed
                       for s in _bench_candidates(board)):
                return False
    # 攻略停搜后直接升人口，新开的位置再找关键辅助补上；其余情况要有能上场的候补才升。
    return _open_field_count(board) > 0 or search_settled(board)


def midgame_attack_reserve(board):
    field = {s.unit.name for s in board.field if s.unit and not s.blocked}
    # 第二首领前若再掉上场的血就会跌过搜牌线，八人齐场时先在本级补寒鸦和升星。
    boss_loss = (board.recent_loss if board.level == board.used == board.capacity == 8
                 and any((board.first_boss, board.stage) == bosses[:2] for bosses in BOSS_STAGES.values()) else 0)
    if (board.hp is not None and board.hp - boss_loss <= 65 and board.level in (7, 8)
            and board.core_ready and len(field & FIREFLY_BREAK) >= 4
            and field & board.sustain and not _owned(board, "寒鸦")):
        return 20
    return 50


def experience_reserve(board: Board) -> int | None:

    plane, node, _ = _progress(board)
    if (plane == 1 and 3 <= node <= 6 and board.level == 4 and board.recent_loss > 0
            and board.used == board.capacity and _open_field_count(board)):
        return COSTS[board.core]
    if plane >= 2 and board.level in (6, 7, 8):
        if _level_nine_after_loss(board):
            return 0
        if (board.level == board.used == board.capacity == 7
                and (plane >= 3 or any((board.first_boss, board.stage) == bosses[:2]
                                       for bosses in BOSS_STAGES.values()))
                and _eight_ready(board)):
            # 第八人已经到手，首领前把整级预算用于实际出战人数。
            return 0
        if (plane == 3 and board.stage != board.final_node and board.level == board.used == board.capacity == 8
                and one_loss_from_exit(board)):
            # 八人已就位，升九只多一张无装的一星辅助。给场上已有的对子留出买第三张的钱。
            ninth = _bench_candidates(board)
            if ninth and all(s.unit.name in {"翡翠", "千冶·刃"} and s.unit.stars == 1
                             and s.unit.equipment == 0 for s in ninth):
                pairs = {s.unit.name for s in board.field if s.unit and s.unit.stars == 1
                         and s.unit.name in _LINEUP.preferences and _merge_ready(_owned(board, s.unit.name))}
                if len(pairs) >= 2:
                    return sum(SUPPLY_COST[name] for name in pairs)
        if (board.hp is not None and board.hp <= 35 or one_loss_from_exit(board)
                or board.level == 6 and _progress(board)[:2] >= (2, 5)):
            return 0
        if plane == 2 and board.level == board.used == board.capacity == 6 and board.core_ready:
            field = {s.unit.name for s in board.field if s.unit and not s.blocked}
            if field & board.sustain and len(field & FIREFLY_BREAK) == 3:
                vacancies = {s.zone for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked}
                if any(s.unit.name in FIREFLY_BREAK - field and any(_can_deploy_to(board, s.unit, z) for z in vacancies)
                       for s in _bench_candidates(board)):
                    return 40
        return midgame_attack_reserve(board)
    if plane >= 2 and (board.level or 0) < 6:
        return 0
    if board.level == 5 and board.stage == "1-7":
        return _firefly_six_reserve(board)
    if board.hp is not None and board.hp > 55 and board.recent_loss < 10:
        if _first_plane(board) and board.stage != board.first_boss and (board.level or 0) >= 4:
            return 50
        if board.stage == board.first_boss and board.core_ready:
            names = {s.unit.name for s in board.field if s.unit}
            count = len(names & FIREFLY_BREAK)
            if count >= 2 and (board.exp is None or cw.experience_purchases(board.exp) > 2):
                vacancies = {s.zone for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked}
                incoming = {s.unit.name for s in _bench_candidates(board)
                            if any(_can_deploy_to(board, s.unit, z) for z in vacancies)}
                if board.level == board.used == board.capacity == 5 and count < 4 and incoming & (FIREFLY_BREAK - names):
                    return 10
                new_tier = count in (3, 5) and bool(incoming & FIREFLY_BREAK)
                first_sustain = not names & board.sustain and bool(incoming & board.sustain)
                if not (new_tier or first_sustain or "大丽花" in incoming):
                    return 50
    return None


def xueyi_deployment(board, candidates, field_names):
    snow = next((s for s in candidates if s.unit.name == "雪衣"), None)
    if not snow and "雪衣" not in field_names:
        return ()
    spare = next(iter(board.empty_bench), None)
    # 续局可能只完成了旧换位的第一步。先恢复已拥有的两名击破辅助，再考虑雪衣。
    if not _first_plane(board) or board.stage == board.first_boss:
        supports = [s for s in candidates if s.unit.name in BREAK_SUPPORTS - field_names]
        options = [moves for moves in _opening_exchanges(board, supports)
                   if len(moves) == 1 or moves[0][0].unit.name in XUEYI_REPLACEMENTS | {"雪衣"}]
        if options:
            return min(options, key=lambda moves: (len(moves), moves[0][0].unit.name == "雪衣"))
    if snow is None:
        return ()
    if board.used < board.capacity:
        return next(_opening_exchanges(board, (snow,)), ())
    if spare is None:
        return ()
    donors = sorted((s for s in board.field if s.unit and s.unit.name in XUEYI_REPLACEMENTS
                     and can_move(board, s, spare, allow_halo_retirement=True)),
                   key=lambda s: s.unit.has_halo)
    for donor in donors:
        first = (donor, spare)
        after = _opening_after(board, (first,))
        seats = sorted((s for s in after.slots if s.zone != "bench" and not s.occupied and not s.blocked),
                       key=lambda s: (s.zone != "front", s.point != donor.point))
        for seat in seats:
            if can_move(after, snow, seat):
                return first, (snow, seat)
        for seat in seats:
            for shift in after.field:
                if shift.zone == seat.zone or not can_move(after, shift, seat):
                    continue
                shifted = _opening_after(after, ((shift, seat),))
                if can_move(shifted, snow, _empty(shift)):
                    return first, (shift, seat), (snow, _empty(shift))
    return ()


def _sparkle_deployment(board, front, rear, spare, candidates, field_names):
    """花火给流萤拉条。能调前后台就调位，满员时允许牺牲六击破。"""
    sparkle = next((s for s in candidates if s.unit.name == "花火" and s.unit.front), None)
    if not sparkle or board.core not in field_names:
        return ()
    if board.used < board.capacity:
        direct = next((s for s in front if can_move(board, sparkle, s)), None)
        if direct:
            return ((sparkle, direct),)
        empty = next((s for s in rear if not s.occupied and not s.blocked), None)
        if empty:
            shift = max(_front_yielders(board, front, empty),
                        key=lambda s: slot_priority(board, s.unit, "back") - slot_priority(board, s.unit, "front"),
                        default=None)
            if shift:
                return ((shift, empty), (sparkle, _empty(shift)))
    if not spare:
        return ()
    options = []
    for victim in board.field:
        if not victim.unit or not can_move(board, victim, spare):
            continue
        name = victim.unit.name
        if name in board.sustain | BREAK_SUPPORTS | {"雪衣", "寒鸦"}:
            continue
        moves = ((victim, spare),)
        if victim.zone == "front":
            seat = _empty(victim)
        else:
            shift = next(iter(_front_yielders(board, front, _empty(victim))), None)
            if not shift:
                continue
            moves += ((shift, _empty(victim)),)
            seat = _empty(shift)
        # 过渡位先让。正式成员中优先用波提欧、乱破换回花火，能保四击破就保四。
        keep_four = len((field_names - {name}) & FIREFLY_BREAK) >= 4
        score = (keep_four, name not in board.lineup.preferences, name in {"波提欧", "乱破"},
                 -len(moves), -(victim.unit.stars or 0), -(victim.unit.equipment or 0))
        options.append((score, (*moves, (sparkle, seat))))
    return max(options, key=lambda option: option[0])[1] if options else ()


def priority_deployment(board, front, rear, spare, candidates, field_names):

    field_sustain = field_names & board.sustain

    if snow_replaces_rappa(board):
        if field_names & XUEYI_REPLACEMENTS:
            need_sustain = not field_sustain
            replacement_names = board.sustain if need_sustain else {"寒鸦", "翡翠"}
            incoming = [s for s in candidates if s.unit.name in replacement_names]
            swaps = (moves for moves in _opening_exchanges(board, incoming)
                     if moves[0][0].unit.name in XUEYI_REPLACEMENTS)
            swap = max(swaps, key=lambda moves: (sustain_priority(moves[-1][0].unit.name),
                       slot_priority(board, moves[-1][0].unit, moves[-1][1].zone)), default=None)
            if swap:
                return swap
    active_rank = min((sustain_priority(n) for n in field_sustain), default=-1)
    if len(field_sustain) <= 1 and (field_sustain or not _transition(board)):
        healers = [s for s in candidates if s.unit.name in board.sustain
                   and sustain_priority(s.unit.name) > active_rank]
        options = []
        for moves in _opening_exchanges(board, healers):
            incoming = moves[-1][0].unit
            if field_sustain and len(moves) == 1:
                # 人口尚有空格时，先腾出现役低顺位治疗的席位，再上新的单生存。
                old = min((s for s in board.field if s.unit and s.unit.name in field_sustain and spare
                           and can_move(board, s, spare)), key=lambda s: sustain_priority(s.unit.name), default=None)
                if not old:
                    continue
                moves = ((old, spare), *moves)
            if len(moves) > 1:
                victim = moves[0][0].unit
                if (victim.name == board.core or field_sustain and (victim.name not in board.sustain
                        or sustain_priority(victim.name) >= sustain_priority(incoming.name))):
                    continue
            after = _opening_after(board, moves)
            if not after.front_count:
                continue
            names = {s.unit.name for s in after.field if s.unit}
            options.append(((sustain_priority(incoming.name),
                             len(names & FIREFLY_BREAK) >= 4, len(names & {"大丽花", "忘归人"}),
                             sum(slot_priority(board, s.unit, s.zone) for s in after.field if s.unit)), moves))
        if options:
            return max(options, key=lambda option: option[0])[1]
    if spare and len(field_sustain) > 1 and not _transition(board):
        healers = [s for s in board.field if s.unit and s.unit.name in board.sustain]
        keep = max(healers, key=lambda s: (sustain_priority(s.unit.name), s.unit.stars or 0,
                                           s.unit.equipment or 0, -s.index))
        retired = [s for s in healers if s != keep and can_move(board, s, spare)
                   and not (s.zone == "front" and board.front_count == 1)]
        if retired:
            old = min(retired, key=lambda s: (sustain_priority(s.unit.name), s.unit.stars or 0, s.index))
            return ((old, spare),)
    if moves := _sparkle_deployment(board, front, rear, spare, candidates, field_names):
        return moves
    # 五击破加翡翠优先于六击破。加人口或换人中断后，先把翡翠补到后台空位。
    if FIREFLY_BREAK - {"乱破"} <= field_names:
        jade = next((s for s in candidates if s.unit.name == "翡翠" and s.unit.back), None)
        if jade:
            if board.used < board.capacity:
                seat = next((s for s in rear if can_move(board, jade, s)), None)
                if seat:
                    return ((jade, seat),)
            elif spare:
                rappa = next((s for s in rear if s.unit and s.unit.name == "乱破"
                              and can_move(board, s, spare, allow_halo_retirement=True)), None)
                if rappa:
                    return ((rappa, spare), (jade, _empty(rappa)))
    boothill = next((s for s in candidates if s.unit.name == "波提欧"), None)
    if boothill:
        protected = {board.core, "雪衣", "花火", "寒鸦"} | field_sustain | BREAK_SUPPORTS
        moves = (m for m in _opening_exchanges(board, (boothill,)) if m[-1][1].zone == "front"
                 and (len(m) == 1 or m[0][0].unit.name not in protected))
        plan = min(moves, key=lambda m: (len(m), slot_priority(board, m[0][0].unit, m[0][0].zone)),
                   default=None)
        if plan:
            return plan
    return xueyi_deployment(board, candidates, field_names)


def _dahlia_has_space(board: Board, count: int) -> bool:
    """非即时合成至少留一格调位。流萤已有两个二星时，给两人各留到合成前一张。"""
    if count in (2, 5, 8):
        return True
    free = len(board.empty_bench)
    if free < (3 if count in (3, 4) else 2):
        return False
    # 八级后还没拿到寒鸦，先给她留一格，再考虑第四张大丽花。
    if count == 3 and free == 3 and (board.level or 0) >= 8 and not _owned(board, "寒鸦"):
        return False
    fly = firefly_copy_count(board, board.core)
    if count >= 3 and fly in (6, 7):
        dahlia_slots = 2 if count in (3, 6) else 1
        return free >= (8 - fly) + dahlia_slots
    return True


def _dahlia_roll_budget(board: Board) -> int | None:
    """只为二星或最后三张主动搜牌，预留从当前张数补齐目标的最低买价。"""
    count = _dahlia_count(board)
    if count not in (0, 1, 2, 6, 7, 8) or not _dahlia_has_space(board, count):
        return None
    return (3 - count if count < 3 else 9 - count) * SUPPLY_COST["大丽花"]


def _last_upgrade_cost(board: Board) -> int:
    if firefly_copy_count(board, board.core) == 8:
        return COSTS[board.core]
    return SUPPLY_COST["大丽花"] if _dahlia_count(board) in (2, 8) else 0


def _search_dahlia(board, price, refreshes, experience_price):
    if not board.core_ready or (board.level or 0) < 6 or board.used < board.capacity:
        return False
    if _first_plane(board) and board.stage not in ("1-7", board.first_boss):
        return False
    budget = _dahlia_roll_budget(board)
    if budget is None or not any(s.unit and s.unit.name in board.sustain for s in board.field):
        return False
    if should_buy_exp(board, experience_price) or should_probe_exp(board, experience_price):
        return False
    if price == 0:
        return refreshes < 12 and board.gold >= budget
    reserve = 30 if board.stage == "1-7" else 50
    return refreshes < 3 and board.gold >= reserve + price + budget


def refresh_override(board, price, refreshes, experience_price):

    plane, node, final = _progress(board)
    if board.stage in ("1-1", "1-2") or (
            board.first_boss == "1-9" and board.stage in ("1-8", "2-6", "3-6")):
        return False
    if price > 0 and _buy_firefly_shop_six(board, experience_price):
        return False
    if _level_nine_after_loss(board) and should_buy_exp(board, experience_price):
        return False
    if (not board.has_bench_space and _dahlia_count(board) == 6
            and not any(_merge_ready(_owned(board, name)) for name in board.lineup.preferences)):
        # 满席可以直接买货架上的二星大丽花，不专门刷新等二星商品。
        return False
    if final:
        if not (board.has_bench_space or has_merge_pair(board)):
            return False
        if price == 0:
            return refreshes < 32
        if should_buy_exp(board, experience_price) and (board.level == 8 or _open_field_count(board)):
            return False
        return board.gold >= price + _last_upgrade_cost(board)
    if board.stage == "3-5" and board.final_node in (None, "3-7"):
        # 遭遇前集中搜主队。
        if (board.level or 0) < 9 and should_buy_exp(board, experience_price):
            return False
        if not board.has_bench_space and not has_merge_pair(board):
            return False
        carry = any((n := firefly_copy_count(board, name)) is not None and n < 9 for name in ("流萤", "雪衣"))
        allies = any(s.unit and s.unit.stars == 1 and s.unit.name in _LINEUP.preferences for s in board.field)
        missing = any(not _owned(board, name) for name in ("寒鸦", "翡翠"))
        buy_budget = _last_upgrade_cost(board) or (5 if carry or allies or missing else _dahlia_roll_budget(board))
        if not buy_budget:
            return False
        if price == 0:
            return refreshes < 32 and board.gold >= buy_budget
        return board.gold >= price + buy_budget
    if _search_dahlia(board, price, refreshes, experience_price):
        return True
    danger = one_loss_from_exit(board)
    if not board.has_bench_space and not (danger and has_merge_pair(board)):
        if not ((plane >= 2 or board.stage == "1-7") and _merge_ready(_owned(board, board.core))):
            return False
    urgent = board.hp is not None and board.hp <= 55
    lacks_sustain = (firefly_needs_sustain(board) and (plane >= 2 and node >= 4 or board.consecutive_losses >= 2)
                     and not any(u.name in board.sustain for u in board.units))
    reserve = midgame_attack_reserve(board)
    if plane >= 2 and board.level == 8 and (not _eight_ready(board) or reserve == 20):
        if danger or (board.hp is not None and board.hp <= 35 and board.used < board.capacity
                      and not _open_field_count(board)):
            reserve = 0
        return refreshes < 32 and board.gold >= reserve + price + 5
    if (plane >= 2 and (board.level or 0) < 9
            and should_buy_exp(board, experience_price)):
        return False
    if (plane >= 2 and (board.level or 0) < 9 and price > 0
            and not danger and not lacks_sustain):
        # 严重战损时可为第四名击破短搜。能升整级、队内已有第四人或预算不足时继续速本。
        if (plane != 2 or board.hp is None or refreshes >= 3 or not board.empty_bench
                or experience_price != 4 or not board.exp):
            return False
        upgrade = cw.experience_purchases(board.exp) * experience_price
        field = {s.unit.name for s in board.field if s.unit and not s.blocked} & FIREFLY_BREAK
        owned = {u.name for u in board.units} & FIREFLY_BREAK
        if board.core not in field or len(field) != 3 or field != owned or upgrade <= board.gold:
            return False
        if board.recent_loss < 10 or board.hp >= 3 * board.recent_loss:
            return False
        fourth_cost = min(SUPPLY_COST[name] for name in FIREFLY_BREAK - owned)
        return board.gold >= 20 + price + fourth_cost
    if _progress(board)[:2] >= (1, 7):
        target = _firefly_roll_target(board)
        if not any((s.unit.stars or 0) >= target for s in _owned(board, board.core)):
            if not price:
                return refreshes < 32 and board.gold >= COSTS[board.core]
            if plane == 1 and not board.core_upgraded:
                emergency = not board.front_output_count or board.hp is not None and board.hp <= max(10, board.recent_loss)
                if board.stage in ("1-7", board.first_boss):
                    copies = firefly_copy_count(board, board.core)
                    if copies is None:
                        return False
                    needed = max(0, 3 - copies)
                    return needed > 0 and board.gold >= price + needed * COSTS[board.core]
                reserve = 0 if emergency else 20
                limit = 32 if emergency else 3
            else:
                reserve = 30 if board.core_upgraded else 0
                limit = 3 if board.core_upgraded else 32
            return refreshes < limit and board.gold >= reserve + price + COSTS[board.core]
        if board.stage == "1-7":
            return False
    if _first_plane(board):
        field = {s.unit.name for s in board.field if s.unit}
        has_damage = any(s.unit and (s.unit.is_output or s.unit.name in OPENING_CARRIES) for s in board.field)
        if board.stage == board.first_boss:
            owned_breakers = {u.name for u in board.units} & FIREFLY_BREAK
            if not board.core_upgraded or len(owned_breakers) < 2:
                return refreshes < 32 and board.gold >= price + 3
            if len(owned_breakers) != 3:
                return False
            fourth_cost = min((SUPPLY_COST[n] for n in FIREFLY_BREAK - owned_breakers
                               if SUPPLY_COST.get(n, 5) <= 3), default=None)
            reserve = 10 if urgent or board.recent_loss >= 10 else 20
            unarmed_core = any(s.zone == "front" and s.unit and s.unit.name == board.core
                               and s.unit.equipment == 0 and (s.unit.stars or 0) >= 2 for s in board.field)
            limit = 6 if board.hp is not None and board.hp <= 50 and unarmed_core else 3
            return fourth_cost is not None and refreshes < limit and board.gold >= reserve + price + fourth_cost
        if price == 0:
            return refreshes < 2
        if has_four_breakers(board):
            return False
        weak = urgent or board.recent_loss >= 10 or not has_damage
        damage = set(opening_bonds(field)) - {"击破"}
        one_short = not damage and any(label != "击破" and len(field & members) == minimum - 1
                                       for label, minimum, members in OPENING_BONDS)
        if not weak and board.recent_loss <= 0 and node < 7 and (board.core in field or damage):
            # 有前台输出且最近未净掉血，补过渡羁绊要先留足利息。
            return one_short and refreshes < 1 and board.gold >= 50 + price + 3
        return (weak or one_short) and refreshes < (2 if weak else 1) and board.gold >= price + 3 + (5 if weak else 15)
    if (lacks_sustain and not final and price > 0 and refreshes < 3 and board.gold >= 30 + price + 5
            and (board.used < board.capacity or len(board.empty_bench) >= 2)):
        return True
    if (price > 0 and not final and not urgent and board.recent_loss < 10
            and board.core_ready and board.gold < 50 + price + COSTS[board.core]):
        return False
    if (plane >= 2 and board.core_ready and not urgent and board.recent_loss < 10
            and board.level in (6, 7, 8) and not lacks_sustain and board.used == board.capacity):
        return price == 0 and refreshes < 12 and not should_buy_exp(board, experience_price)
    return None


def emergency_opening_pair(board, offer, offers, unit, field, active):
    if not active or board.recent_loss < 15 or offer.cost > 2 or len(board.empty_bench) < 2:
        return False
    pool = {o.name: _potential_offer(board, o) for o in offers
            if o.name != offer.name and 0 < o.cost <= 2 and board.gold >= o.cost + offer.cost}
    reserves = {s.unit.name: s.unit for s in board.slots if s.zone == "bench" and s.unit and not s.blocked}
    pool.update(reserves)
    for name, partner in pool.items():
        if name in field or name == unit.name or not any(
                bond not in active and bond != "击破" and {name, unit.name} <= members
                and len(field & members) == need - 2 for bond, need, members in OPENING_BONDS):
            continue
        additions = (unit,) if name in reserves else (unit, partner)
        seats = dict(zip((s.point for s in board.empty_bench), additions))
        projected = replace(board, slots=tuple(replace(s, unit=seats[s.point], occupied=True)
                                               if s.point in seats else s for s in board.slots))
        for _ in range(2):
            moves = _opening_deployment(projected, _bench_candidates(projected))
            if not moves:
                break
            projected = _opening_after(projected, moves)
            deployed = {s.unit.name for s in projected.field if s.unit}
            if ({unit.name, name} <= deployed
                    and len(set(opening_bonds(deployed)) - {"击破"}) > len(active)):
                return True
    return False


def opening_offer(board, offer, offers, unit, field, open_bench, target_sustain):

    name = offer.name
    active = set(opening_bonds(field)) - {"击破"}
    completes = improves_opening_bonds(field, name)
    current = bool(opening_bonds(field))
    partners = {s.unit.name for s in board.slots if s.zone == "bench" and s.unit and not s.blocked}
    partners.update(o.name for o in offers if o.name != name and 0 < o.cost <= 2
                    and board.gold >= o.cost + offer.cost)
    pair = (not active and offer.cost <= 2 and open_bench >= 2 and any(
        set(opening_bonds(field | {name, partner})) - set(opening_bonds(field | {partner}))
        - {"击破"} for partner in partners if name != partner))
    missing_carry = not any(s.unit and (s.unit.is_output or s.unit.name in OPENING_CARRIES)
                            for s in board.field)
    if completes and offer.cost <= 3:
        value = 126
    elif (board.capacity >= 4 and current and name in board.sustain and offer.cost <= 2
          and (name == target_sustain or not any(u.name in board.sustain for u in board.units))):
        value = 119
    elif pair or emergency_opening_pair(board, offer, offers, unit, field, active):
        pair = True
        value = 112
    elif missing_carry and name in OPENING_CARRIES and offer.cost <= 3:
        value = 120
    elif (board.used + _open_field_count(board) < board.capacity
          and offer.cost <= 2 and name in OPENING_CARRIES):
        value = 85
    else:
        return None, "过渡期只买能补伤害、激活羁绊或转流萤队的首张牌"
    if (name not in FIREFLY_BREAK and not _opening_offer_fits(board, unit)
            and not (pair or completes and offer.cost <= 2 and open_bench >= 2)):
        return None, "当前站位无法用这张牌补强"
    return value, None


def first_high_cost(offer, copies):
    fee = SUPPLY_COST.get(offer.name, offer.cost if offer.stars == 1 else None)
    return not copies and fee in (4, 5)


def _dahlia_offer(board, offer, offers, copies, level_budget):
    count = _dahlia_count(board)
    if count is None:
        return None, "大丽花有锁定卡或星级未确认"
    if count + 3 ** (offer.stars - 1) > 9:
        return None, "大丽花已够三星或购买后会超出九张"
    merging = merge_purchase(board, offer)
    if not board.has_bench_space and not merging:
        return None, "备战席已满且买入无法立即合成"
    pair = same_shop_merge(board, offer, offers, copies)
    # 第六张只会多出一个二星。第三、九张才会提高场上星级。
    finish = (offer.stars == 2 and (count < 3 or count == 6)
              or count in (2, 8) and merging or count in (1, 7) and pair)
    if finish:
        return 159, None
    if not count:
        return 149, None
    if not pair and not _dahlia_has_space(board, count):
        return None, "保留调位和流萤合星需要的备战席"
    if level_budget is not None and board.gold >= level_budget > board.gold - offer.cost:
        return None, "保留本轮整级经验预算"
    if count < 3:
        if board.gold < 2 * offer.cost:
            return None, "留足合成二星大丽花的购卡金"
        return 114, None

    # 第二个二星用余钱攒，已有两个二星才集中补最后三张。
    if count < 6:
        reserve = 20 if (board.level or 0) >= 9 or (board.stage.startswith("3-") and merging) else 50
        # 攒第四、五张前，先算上补完三星流萤和第二个二星大丽花的卡钱。
        if count < 5:
            reserve += _copies_short(board, board.core, 3) * COSTS[board.core]
        purchase = max(offer.cost, (6 - count) * SUPPLY_COST["大丽花"])
        if board.stage == board.final_node or board.gold < reserve + purchase:
            return None, "暂不动用升本或终战资金攒第二个二星大丽花"
        return 72, None
    if board.gold < (9 - count) * SUPPLY_COST["大丽花"]:
        return None, "剩余金币不足以补齐三星大丽花"
    return 114, None


def natural_offer(board, offer, copies, field, experience_price):
    """给自然货架上的核心牌定价，也可返回这张牌应跳过的原因。"""
    plane, _, _ = _progress(board)
    name = offer.name
    open_bench = bool(board.empty_bench)
    if name == "花火" and not copies and open_bench:
        return 152, None
    if (name == "翡翠" and not copies and FIREFLY_BREAK - {"乱破"} <= field
            and open_bench and (board.used < board.capacity or len(board.empty_bench) >= 2)):
        return 125, None
    if name == "缇宝" and not copies:
        seats = [s for s in board.slots if s.zone == "back" and not s.occupied and not s.blocked]
        purchases = cw.experience_purchases(board.exp)
        xp_price = 4 if experience_price is None else experience_price
        next_seat = (board.stage == board.first_boss and board.used == board.capacity
                     and board.core_ready and field & board.sustain and open_bench and purchases
                     and (board.level or 0) in (5, 6, 7, 8)
                     and board.gold - offer.cost >= max(50, purchases * xp_price))
        expanded = replace(board, capacity=board.capacity + 1) if next_seat else board
        bench_fills = any(s.zone == "bench" and s.unit and s.unit.name not in field
                          and not (s.unit.name in board.sustain and _sustain_limit_reached(board, field))
                          and any(can_move(expanded, s, seat) for seat in seats) for s in board.slots)
        if next_seat and len(field & FIREFLY_BREAK) >= 4 and seats and not bench_fills:
            return 103, None
        if (plane < 2 or len(field & FIREFLY_BREAK) < 4 or board.used >= board.capacity or not seats
                or bench_fills):
            return None, "后台无需自然补位或本轮优先升级"
    if name in {"流萤", "雪衣"}:
        count = firefly_copy_count(board, name)
        if any(s.blocked and s.unit and s.unit.name == name for s in board.slots):
            return None, "同名卡位被锁定"
        if count is None:
            unknown = "、".join(f"{s.zone}第{s.index + 1}格" for s in copies if s.unit.stars not in (1, 2, 3))
            return None, f"已有{name}星级未核实（{unknown}）"
        if count >= 9:
            return None, f"已有{name}折合{count}张，已够三星"
        if open_bench or offer.stars == 1 and _merge_ready(copies):
            if name == board.core and count + 3 ** (offer.stars - 1) == 9:
                return 160, None
            return (158 if name == board.core else 150), None
        return None, "备战席已满且买入无法立即合成"
    if plane == 1 and open_bench and board.capacity >= 4 and first_firefly_member(board, name):
        owned = {s.unit.name for s in board.slots if s.unit and s.occupied and not s.blocked}
        if len(owned & FIREFLY_BREAK) == 3:
            return 146, None
    if (name in {"千冶·刃", "寒鸦", "翡翠"} and first_high_cost(offer, copies) and _transition(board)):
        if open_bench:
            return 108, None
        return None, "备战席已满，无法保留首张高费辅助"
    if name in board.sustain:
        best = best_sustain(board)
        rank = sustain_priority(name)
        if best and name != best.unit.name and rank <= sustain_priority(best.unit.name):
            return None, "只保留一名生存，已有同顺位或更高顺位角色"
        if not copies:
            if not open_bench:
                return None, "备战席已满，无法买入新的生存"
            return (161 if best is None else 145) + rank, None
        if (plane >= 2 and name in {"白露", "风堇"} and name in field and best and best.unit.name == name
                and offer.stars == 1 and all(slot.unit.stars == 1 for slot in copies)):
            if _merge_ready(copies) or (len(copies) == 1 and len(board.empty_bench) >= 2
                                        and board.gold - offer.cost >= 20):
                return 115, None
    if (plane >= 2 and name == "花火" and offer.stars == 1
            and any(s.zone == "front" and s.unit and not s.blocked and s.unit.name == name for s in board.field)
            and copies and all(not s.blocked and s.unit.stars == 1 for s in copies)):
        # 前台花火要扛伤害。宽裕时留自然货架的第二张，第三张直接升星。
        if _merge_ready(copies) or (len(copies) == 1 and len(board.empty_bench) >= 2
                                    and board.gold - offer.cost >= 50):
            return 104, None
    if (board.stage == "3-5" and board.final_node in (None, "3-7") and name in field and name in _LINEUP.preferences
            and copies and all(s.unit.stars == 1 for s in copies) and len(copies) == 1
            and len(board.empty_bench) >= 2 and board.gold >= 2 * offer.cost + 2):
        return 91, None
    if (plane == 1 and name == "波提欧" and name in field and field & board.sustain
            and offer.stars == offer.cost == 1 and copies and all(slot.unit.stars == 1 for slot in copies)):
        if _merge_ready(copies) or (len(copies) == 1 and len(board.empty_bench) >= 2
                                    and board.gold >= 3 and (board.gold > 50 or board.gold % 10)):
            return 112, None
    if _first_plane(board) and name != board.core and any(u.name == name for u in board.units):
        return None, "第一位面暂缓这张重复牌，保留金币"
    return None, None


def upgrade_budget_skip_reason(board, offer, copies, field, visible_pair, level_budget):
    plane, _, final = _progress(board)
    name = offer.name
    deployed_healer = bool(field & board.healers)
    open_bench = len(board.empty_bench)
    target_sustain = "风堇"
    expand = level_budget is not None and board.gold >= level_budget
    best_star = max((s.unit.stars or 0 for s in copies), default=0)
    merging = offer.stars == 1 and _merge_ready(copies)
    one_on_hand = sum(s.unit.stars == 1 for s in copies) == 1
    buy_boothill_pair = (plane >= 2 and name == "波提欧" and offer.cost == 1
                         and (board.gold > 50 or board.gold % 10 != 0))
    keep_pair = ((buy_boothill_pair or plane == 2 and name in {"大丽花", "忘归人"})
                 and name in field and best_star == 1 and one_on_hand and open_bench >= 2)
    if first_high_cost(offer, copies):
        return None
    if keep_pair and expand and board.gold - offer.cost < level_budget and not (merging or visible_pair):
        return "购入对子会用掉本轮整级经验预算"
    if (plane >= 2 and (board.level or 0) < 9 and not final
            and not one_loss_from_exit(board) and copies and not keep_pair
            and not (merging or visible_pair or offer.stars > best_star)
            and name not in ({"流萤", "雪衣"} | (board.sustain if not deployed_healer else set()))):
        return "升九前保留人口资金，等待货架能直接合星"
    if (plane >= 2 and board.level == 8 and expand
            and board.gold - offer.cost < level_budget and not one_loss_from_exit(board)
            and not (merging or visible_pair or first_firefly_member(board, name)
                     or offer.stars > 1 and offer.stars > best_star
                     or name in board.sustain and (not deployed_healer
                         or name == target_sustain or not field & board.sustain))):
        return "先保整级升九，升级后重新检查这张自然货架"
    return None


def same_shop_merge(board, offer, offers, copies):
    name = offer.name
    one_on_hand = sum(s.unit.stars == 1 for s in copies) == 1
    matching_columns = {o.column for o in offers if o.name == name and o.stars == 1 and o.cost == offer.cost}
    return one_on_hand and offer.stars == 1 and board.gold >= 2 * offer.cost and len(matching_columns) >= 2


def ally_priority_bonus(board, name, field):
    value = 0
    plane, _, _ = _progress(board)
    if name in {"翡翠", "千冶·刃"}:
        value += 19 if _firefly_late_support(board) else -30
    if name in FIREFLY_BREAK:
        # 先买未持有的击破队员，凑新档位优先于购买普通辅助。
        value += 32 if len(field & FIREFLY_BREAK) < 4 else 18
        if plane == 1 and name == "大丽花":
            value += 16
    return value


def _front_rank(board: Board, unit: Unit) -> tuple[int, int]:
    """补前台时的先后：前台优先级高的先上，同分时后台优先级低的先上。"""
    return slot_priority(board, unit, "front"), -slot_priority(board, unit, "back")


def _front_vacancy_source(board: Board, rear: tuple[Slot, ...]) -> Slot | None:
    """按卡面前台标记与站位优先级选择补位角色。"""
    options = (slot for slot in rear if slot.occupied and slot.unit and not slot.blocked
               and _front_fill_candidate(slot.unit))
    return max(options, key=lambda slot: (_front_rank(board, slot.unit), slot.unit.stars or 0), default=None)


def _lead_holds_front(board: Board) -> bool:
    """攻略要求刻律德菈前期站前台，开局给那刻夏挂军功。攻略前台顺序里排在她前面的场上角色能坐满前台时，她再回后台
    一号位，四连击在那里新增连击地格。只按攻略顺序比，不看星级和装备：二星、穿了装备的她也排在一星的星期日后面。"""
    lineup = board.lineup
    if lineup is None or BACK_LEAD not in lineup.guide_front:
        return False
    if not any(slot.unit and slot.unit.name == BACK_LEAD for slot in (*board.field, *_bench_candidates(board))):
        return False
    order = lineup.front[:lineup.front.index(BACK_LEAD)] if BACK_LEAD in lineup.front else lineup.front
    seats = sum(slot.zone == "front" and not slot.blocked for slot in board.slots)
    ahead = sum(1 for slot in board.field if slot.unit and slot.unit.name in order
                and _can_deploy_to(board, slot.unit, "front"))
    return ahead < seats


def _needs_copy(board: Board, name: str, target: int, copies: tuple[Slot, ...]) -> bool:
    return _copy_block_reason(board, name, target, copies) is None


def _spare_to_sell(board: Board) -> bool:
    return any(slot.unit.equipment == 0 for slot in disposable_bench(board))


def _valuable_expansion(board: Board) -> bool:
    options = (slot_priority(board, slot.unit, target.zone)
               for slot in _bench_candidates(board) for target in board.slots
               if target.zone != "bench" and not target.occupied and not target.blocked
               and _can_deploy_to(board, slot.unit, target.zone))
    return max(options, default=0) >= 60


def slot_priority(board: Board, unit: Unit, zone: Zone) -> int:
    lineup = board.lineup
    if lineup is None:
        # 默认策略的棋盘按卡位命名，只比较星级。
        return 10 + 5 * (unit.stars or 1)
    if unit.name == lineup.core:
        if lineup.core == "希露瓦" and (unit.stars or 0) < 2:
            return 124 if zone == "front" else 0
        return 155 if zone == "front" else 0
    preferred = lineup.front if zone == "front" else lineup.back
    quality = 16 * ((unit.stars or 1) - 1)
    if unit.name in preferred:
        base = 96 - 5 * preferred.index(unit.name)
    else:
        base = 26 if zone == "front" and unit.is_output else 20
    if board.core == "流萤" and unit.name in FIREFLY_BREAK and unit.name in preferred:
        base += 28
    if (board.cheer_active and zone == "back" and unit.name in lineup.back and unit.name not in lineup.compatible_front
            and sum(s.zone == "back" for s in board.field) <= 4):
        base += 6
    if zone == "back" and unit.name == "寒鸦" and _firefly_late_support(board):
        if board.stage.startswith("3-") and board.core_ready:
            base += 35
        elif (unit.stars or 0) >= 2:
            base += 23
    if board.core == "流萤" and zone == "back" and unit.name in {"翡翠", "千冶·刃"}:
        base += 23 if _firefly_late_support(board) else -30
        if (unit.name == "千冶·刃" and board.stage.startswith("3-") and one_loss_from_exit(board)
                and board.core_ready and any(s.unit and s.unit.name == "寒鸦" for s in board.field)):
            # 仍由寒鸦提速，濒危时让同星无装的两个辅助位优先开流萤的双星核猎手。
            base += 6
    if zone == "back" and unit.name == "赛飞儿" and _cipher_transition(board):
        base = 60
    if zone == "back" and unit.name == "风堇":
        base += 10
    if zone == "back" and unit.name in lineup.dot and unit.name in preferred:
        base += 12
    if zone == "back" and unit.name == "星期日" and lineup.core == CORE:
        base += 8
    return base + quality + 4 * (unit.equipment or 0)


def _front_fill_candidate(unit: Unit) -> bool:
    return unit.name not in SPECIAL and unit.front


def _front_vacancy_move(board: Board, front: tuple[Slot, ...], rear: tuple[Slot, ...],
                        overflow=False) -> tuple[Move, ...]:
    """把后台能站前台的角色移到可用空格，满人口时同样补位。"""
    if overflow or board.lineup is None:
        return ()
    target = next((slot for slot in front if not slot.occupied and not slot.blocked), None)
    source = _front_vacancy_source(board, rear) if target is not None else None
    return ((source, target),) if source is not None and can_move(board, source, target) else ()


def _front_yielders(board: Board, front: tuple[Slot, ...], seat: Slot) -> tuple[Slot, ...]:
    """前台坐满时可以退到后台 seat 的角色：核心以外、卡面推荐也能站后台的角色。"""
    if board.lineup is None:
        return ()
    return tuple(slot for slot in front if slot.unit and not slot.blocked and slot.unit.name != board.core
                 and slot.unit.name not in SPECIAL and _can_deploy_to(board, slot.unit, "back")
                 and can_move(board, slot, seat))


def _bench_candidates(board: Board) -> tuple[Slot, ...]:
    deployed = {slot.unit.name for slot in board.field if slot.unit}
    available = {}
    for slot in board.slots:
        unit = slot.unit
        if (slot.zone != "bench" or not slot.occupied or slot.blocked or not unit
                or unit.name in SPECIAL or unit.name in deployed
                or not (_can_deploy_to(board, unit, "front") or _can_deploy_to(board, unit, "back"))):
            continue
        if (board.core == "流萤" and "雪衣" in deployed and unit.name in XUEYI_REPLACEMENTS
                and (board.used >= board.capacity or not BREAK_SUPPORTS <= deployed)
                and not can_finish_six_break(board, deployed)):
            continue
        previous = available.get(unit.name)
        if (previous is None or (unit.stars or 0) > (previous.unit.stars or 0)
                or equipped_support_copy(board, previous.unit, unit)):
            available[unit.name] = slot
    return tuple(available.values())


def _open_field_count(board: Board) -> int:
    front = sum(slot.zone == "front" and not slot.occupied and not slot.blocked for slot in board.slots)
    back = sum(slot.zone == "back" and not slot.occupied and not slot.blocked for slot in board.slots)
    candidates = _bench_candidates(board)
    front_only = back_only = flexible = 0
    at_sustain_limit = _sustain_limit_reached(board, {s.unit.name for s in board.field if s.unit})
    for slot in candidates:
        if at_sustain_limit and slot.unit.name in board.sustain:
            continue
        can_front = _can_deploy_to(board, slot.unit, "front") and not (
            board.core == "流萤" and _front_competitor(board, slot.unit))
        can_back = _can_deploy_to(board, slot.unit, "back")
        front_only += can_front and not can_back
        back_only += can_back and not can_front
        flexible += can_front and can_back
    fixed = min(front, front_only) + min(back, back_only)
    return fixed + min(front + back - fixed, flexible)


def stronger_bench_copy(board: Board, deployed: Slot, *, preserve_gear=True) -> Slot | None:
    unit = deployed.unit
    if unit is None or deployed.blocked or unit.name in SPECIAL or unit.stars is None or unit.equipment is None:
        return None
    return max(
        (slot for slot in board.slots if slot.zone == "bench" and slot.occupied and not slot.blocked and slot.unit
         and slot.unit.name == unit.name and _can_deploy_to(board, slot.unit, deployed.zone)
         and slot.unit.stars is not None and (slot.unit.stars > unit.stars
              or equipped_support_copy(board, unit, slot.unit))
         and slot.unit.equipment is not None
         and (not preserve_gear or slot.unit.equipment >= unit.equipment)),
        key=lambda slot: (slot.unit.stars, slot.unit.equipment), default=None,
    )


def _front_lead_moves(board: Board, front: tuple[Slot, ...], spare: Slot | None) -> tuple[Move, ...]:
    if board.lineup is None or not front:
        return ()
    first = front[0]
    core = next((slot for slot in front[1:] if slot.unit and slot.unit.name == board.core), None)
    if core is None or not can_move(board, core, _empty(first)):
        return ()
    if not first.occupied:
        return ((core, first),)
    if (spare is None or first.unit is None or not can_move(board, first, spare)
            or not _can_deploy_to(board, first.unit, "front")):
        return ()
    stored = replace(spare, occupied=True, unit=first.unit)
    return ((first, spare), (core, _empty(first)), (stored, _empty(core)))


def _back_lead_moves(board: Board, rear: tuple[Slot, ...], spare: Slot | None,
                     candidates: tuple[Slot, ...]) -> tuple[Move, ...]:
    if not rear or board.core == "流萤":
        return ()
    lead = next((s for s in (*board.field, *candidates) if s.unit and s.unit.name == BACK_LEAD), None)
    first = rear[0]
    if lead is None or lead == first or not can_move(board, lead, _empty(first)):
        return ()
    if _lead_holds_front(board) and (lead.zone == "front" or any(
            slot.zone == "front" and not slot.occupied and not slot.blocked for slot in board.slots)):
        # 攻略让她前期站前台：已在前台就留着；前台有空位时由 _front_vacancy_move 把她挪上去。
        return ()
    if lead.zone == "bench" and board.front_count == 0 and board.used == board.capacity - 1:
        return ()
    if not first.occupied:
        return ((lead, first),)
    if first.unit is None or first.unit.name in SPECIAL:
        return ()
    empty_rear = next((slot for slot in rear[1:] if not slot.occupied and not slot.blocked), None)
    if empty_rear and _can_deploy_to(board, first.unit, "back"):
        return ((first, empty_rear), (lead, _empty(first)))
    # 满后台使用空备战位暂存首格角色，原队员在位置变更后回到空出的合法格。
    if spare is None or lead.zone == "bench":
        return ()
    stored = replace(spare, occupied=True, unit=first.unit)
    start = ((first, spare), (lead, _empty(first)))
    if _can_deploy_to(board, first.unit, lead.zone):
        return (*start, (stored, _empty(lead)))
    if lead.zone != "front":
        return ()
    flex = min(
        (s for s in rear[1:] if s.unit and s.unit.name not in SPECIAL and _can_deploy_to(board, s.unit, "front")),
        key=lambda s: slot_priority(board, s.unit, "back") - slot_priority(board, s.unit, "front"), default=None,
    )
    return (*start, (flex, _empty(lead)), (stored, _empty(flex))) if flex else ()


def deployment(board: Board, *, overflow=False) -> tuple[Move, ...]:
    """返回逐步执行的移动方案，每一步都须用最新棋盘核验。"""
    front = tuple(sorted((slot for slot in board.slots if slot.zone == "front"), key=lambda slot: slot.index))
    rear = tuple(sorted((slot for slot in board.slots if slot.zone == "back"), key=lambda slot: slot.index))
    spare = next(iter(board.empty_bench), None)
    candidates = _bench_candidates(board)
    rows = (("front", front), ("back", rear))
    front_output = board.front_output_count
    def front_damage(unit):
        return unit.front and (unit.is_output or unit.name == board.core)

    bench_outputs = {s for s in candidates if _can_deploy_to(board, s.unit, "front") and front_damage(s.unit)}
    need_output = not front_output and bool(bench_outputs)
    field_names = {slot.unit.name for slot in board.field if slot.unit}
    combo_members = FIREFLY_BREAK if board.core == "流萤" else {*COMBO_SUPPORT, "镜流", "阿格莱雅", CORE}
    combo_count = len(field_names & combo_members)
    def is_competitor(unit):
        return not overflow and _front_competitor(board, unit)
    competitors = tuple(s for s in front if s.unit and (
        is_competitor(s.unit) or not overflow and _prefers_back(board, s.unit.name)
    ))
    preserve_sustain = firefly_needs_sustain(board)
    target_sustain = "风堇"
    field_sustain = len(field_names & board.sustain)
    at_sustain_limit = _sustain_limit_reached(board, field_names)

    if not overflow and board.core == _LINEUP.core:
        priority = priority_deployment(board, front, rear, spare, candidates, field_names)
        if priority:
            return priority
    if not overflow and spare is not None:
        for deployed in sorted(board.field, key=lambda s: s.unit is not None and s.unit.name == board.core,
                               reverse=True):
            if incoming := stronger_bench_copy(board, deployed):
                if can_move(board, deployed, spare, replacing_same_name=True):
                    return ((deployed, spare), (incoming, _empty(deployed)))
    if not overflow and (_transition(board) or _first_plane(board) and has_four_breakers(board) and board.stage != board.first_boss):
        return _opening_deployment(board, candidates) or _front_vacancy_move(board, front, rear)
    if not overflow and (positioning := _front_lead_moves(board, front, spare)):
        return positioning
    if board.lineup and not overflow and board.used == board.capacity and spare is not None and front:
        main = next((s for s in candidates if s.unit.name == board.core), None)
        first = front[0]
        if (main is not None and main.unit.front and not first.blocked and first.unit
                and first.unit.name not in board.sustain | SPECIAL
                and can_move(board, first, spare)
                and (first.unit.equipment == 0 or not board.front_output_count)):
            # 用核心直接替换前台首位，避免先腾后台再转移两个前台角色。
            return ((first, spare), (main, _empty(first)))
    if not overflow and not front_output and not need_output:
        target = next((slot for slot in front if not slot.occupied and not slot.blocked), None)
        if target is not None:
            source = next((slot for slot in rear if slot.unit and _can_deploy_to(board, slot.unit, "front")
                           and front_damage(slot.unit)
                           and can_move(board, slot, target)), None)
            if source is not None:
                return ((source, target),)
    positioning = () if overflow else _back_lead_moves(board, rear, spare, candidates)
    if positioning and not need_output:
        return positioning
    # 前台有空位时，部署最后会把后台里最该上前台的角色挪上去（_front_vacancy_move）。新上场的角色排得比它靠前，
    # 就直接放前台，省一次拖动。
    front_open = not overflow and board.lineup is not None and any(
        not slot.occupied and not slot.blocked for slot in front)
    vacancy_pick = _front_vacancy_source(board, rear) if front_open else None

    def straight_to_front(unit):
        if (board.core == "流萤" and unit.name == "大丽花"
                and any(not s.occupied and not s.blocked for s in rear)):
            return False
        return front_open and _front_fill_candidate(unit) and (
            vacancy_pick is None or _front_rank(board, unit) > _front_rank(board, vacancy_pick.unit))

    def shift_value(shifted):
        return slot_priority(board, shifted.unit, "back") - slot_priority(board, shifted.unit, "front")

    fillings = []
    if board.used < board.capacity:
        empty_rear = next((s for s in rear if not s.occupied and not s.blocked), None)
        for source in candidates:
            if at_sustain_limit and source.unit.name in board.sustain:
                continue
            for zone, row in rows:
                target = next((s for s in row if not s.occupied and not s.blocked), None)
                if (not _can_deploy_to(board, source.unit, zone)
                        or zone == "front" and is_competitor(source.unit) and not overflow):
                    continue
                if zone == "back" and (not board.front_count and board.used == board.capacity - 1
                                       or straight_to_front(source.unit)):
                    continue
                score = slot_priority(board, source.unit, zone)
                if (_first_plane(board) and not overflow and source.unit.name not in board.lineup.preferences
                        and improves_opening_bonds(field_names, source.unit.name)):
                    score += 12
                if preserve_sustain and not field_sustain and source.unit.name in board.sustain:
                    score += 100
                if zone == "front":
                    score += 100 if board.front_count == 0 else 18 if board.front_count == 1 and board.capacity >= 4 else 0
                    if need_output and source in bench_outputs:
                        score += 120
                if target is not None:
                    fillings.append((score, source.unit.stars or 0, ((source, target),)))
                elif zone == "front" and not overflow and empty_rear is not None:
                    # 前台坐满时，让前台里更适合后台的角色退到后台空位，新角色补上它的前台位。
                    fillings.extend((score + shift_value(shifted), source.unit.stars or 0,
                                     ((shifted, empty_rear), (source, _empty(shifted))))
                                    for shifted in _front_yielders(board, front, empty_rear))
    if fillings:
        return max(fillings, key=lambda option: option[:2])[2]
    if overflow or spare is None:
        return positioning or _front_vacancy_move(board, front, rear, overflow)

    # 小队掉血来自限定行动内没打完怪物，看的是阵容战斗力，治疗多一个影响不大：不再为凑生存角色换人，
    # 也不护着场上最后一名治疗或生存角色。
    preferred = board.lineup.preferences if board.lineup else ()
    if _cipher_transition(board):
        preferred = (*preferred, "赛飞儿")
    replacements = []
    for source in candidates:
        fills_output = need_output and source in bench_outputs
        fills_sustain = preserve_sustain and not field_sustain and source.unit.name in board.sustain
        if not fills_output and not fills_sustain and source.unit.name not in preferred:
            continue
        for zone, row in rows:
            if (not _can_deploy_to(board, source.unit, zone) or zone == "front" and is_competitor(source.unit)
                    or zone == "back" and straight_to_front(source.unit)):
                continue
            adds_output = zone == "front" and front_damage(source.unit)
            incoming = slot_priority(board, source.unit, zone) + (120 if need_output and adds_output else 0)
            if fills_sustain:
                incoming += 100
            empty = next((s for s in row if not s.occupied and not s.blocked), None)
            for victim in board.field:
                unit = victim.unit
                if (unit is None or unit.name == board.core or (unit.name == BACK_LEAD and board.core != "流萤")
                        or not can_move(board, victim, spare)):
                    continue
                if board.core == "流萤" and not allowed_xueyi_exchange(board, source.unit.name, unit.name, field_names):
                    continue
                if at_sustain_limit and source.unit.name in board.sustain and (
                        unit.name not in board.sustain or sustain_priority(source.unit.name) <= sustain_priority(unit.name)):
                    continue
                if (board.core == "流萤" and source.unit.name in {"翡翠", "千冶·刃"} and zone == "back"
                        and combo_count >= 4 and victim.zone == "front" and unit.name in board.lineup.front[:4]):
                    continue
                if (preserve_sustain and field_sustain <= 1 and unit.name in board.sustain
                        and source.unit.name not in board.sustain):
                    continue
                if (source.unit.name == target_sustain and field_sustain >= 1 and unit.name not in board.sustain):
                    continue
                if unit.name == target_sustain:
                    continue
                if source.unit.name == "灵砂" and target_sustain in field_names and unit.name not in board.sustain and not fills_sustain:
                    continue
                shifts = (None,)
                if empty is None and victim.zone != zone:
                    # 前台坐满时也可以换下后台角色：前台里更适合后台的角色退到那一格，新角色补上它的前台位。
                    if zone != "front" or victim.zone != "back":
                        continue
                    shifts = _front_yielders(board, front, _empty(victim))
                if board.front_count - (victim.zone == "front") + (zone == "front") == 0:
                    continue
                if victim.zone == "front" and front_damage(unit) and front_output == 1 and not adds_output:
                    continue
                combo_delta = 0
                if board.lineup:
                    if unit.name in board.lineup.dot and source.unit.name not in board.lineup.dot:
                        if len(field_names & board.lineup.dot) <= 3:
                            continue
                    after_combo = combo_count + (source.unit.name in combo_members) - (unit.name in combo_members)
                    if after_combo // 2 < combo_count // 2:
                        continue
                    combo_delta = 42 * (after_combo // 2 > combo_count // 2)
                    # 换下后连击人数仍够阵容要求，就不护着多出来的连击角色：攻略在寒鸦、风堇到场后让白露退场，
                    # 给昔涟等关键辅助让位。
                    spare_member = board.lineup.combo_goal and after_combo >= board.lineup.combo_goal
                    if unit.name in combo_members and source.unit.name not in combo_members and not spare_member:
                        combo_delta -= 30
                    if board.core != "流萤" and source.unit.name == "寒鸦" and unit.name not in combo_members:
                        combo_delta += 12
                equipped_loss = 16 * (unit.equipment or 0) if board.lineup else 0
                gain = (incoming - slot_priority(board, unit, victim.zone) + combo_delta
                        + 35 * (victim in competitors) - equipped_loss)
                incoming_priority = incoming
                if source.unit.name == target_sustain and unit.name in board.sustain:
                    # 已经能合法接替生存位时，一星风堇也可换下带装的过渡治疗。
                    gain = max(1, gain)
                for shifted in shifts:
                    if shifted is None:
                        moves = ((victim, spare), (source, empty or _empty(victim)))
                    else:
                        moves = ((victim, spare), (shifted, _empty(victim)), (source, _empty(shifted)))
                    net_gain = gain + (shift_value(shifted) if shifted else 0)
                    if board.core == "流萤" and not overflow and victim.zone == "front" and zone == "back":
                        # 换下前台后要有人补位。按补位后的真实站位比较两套阵容。
                        after = _opening_after(board, moves)
                        refill = _front_vacancy_move(after, (_empty(victim),),
                                                     tuple(s for s in after.field if s.zone == "back"))
                        if refill:
                            net_gain -= shift_value(refill[0][0])
                            moves += refill
                    if (source.unit.name == "乱破" and can_finish_six_break(board, field_names)
                            and _opening_after(board, moves).front_count >= board.front_count):
                        net_gain = max(net_gain, 1)
                    if net_gain > 0:
                        replacements.append((incoming_priority, net_gain, moves))
    if replacements:
        return max(replacements, key=lambda option: option[:2])[2]
    return positioning or _front_vacancy_move(board, front, rear, overflow)


def shop_purchase(board: Board, offers: tuple[Offer, ...], *, experience_price: int | None = None,
                  skipped: dict[Offer, str] | None = None) -> Offer | None:
    if board.gold is None:
        if skipped is not None:
            skipped.update((offer, "金币未确认") for offer in offers)
        return None
    if board.lineup is None:
        return None
    return _high_purchase(board, offers, experience_price, skipped)


def should_refresh(board: Board, price: int, refreshes: int, *, experience_price=None) -> bool:
    if board.lineup is None:
        return False
    return _high_refresh(board, price, refreshes, experience_price)


def _can_expand(board: Board, price: int | None) -> bool:
    if board.core == _LINEUP.core:
        return can_expand(board, price)
    if board.lineup and _progress(board)[:2] < board.lineup.level_from:
        return False
    if not (price == 4 and board.level is not None and board.level < 10
            and board.front_count > 0 and board.used == board.capacity):
        return False
    return _open_field_count(board) > 0 or search_settled(board)


def _experience_reserve(board: Board) -> int:
    if board.lineup is None:
        return 0
    plane, _, final = _progress(board)
    if final:
        return 0
    if board.core == _LINEUP.core:
        reserve = experience_reserve(board)
        if reserve is not None:
            return reserve
    pressure = _quality_pressure(board)
    if board.hp is not None and board.hp <= 45:
        return 2 if pressure >= 3 else 0
    return (4 if plane == 1 else 2) if pressure else 0


def _upgrade_budget(board: Board, price: int | None) -> int | None:
    purchases = cw.experience_purchases(board.exp)
    if not purchases or not _can_expand(board, price):
        return None
    return purchases * price + _experience_reserve(board)


def should_buy_exp(board: Board, price: int | None) -> bool:
    budget = _upgrade_budget(board, price)
    return budget is not None and board.gold is not None and board.gold >= budget


def should_probe_exp(board: Board, price: int | None) -> bool:
    return (board.exp is None and _can_expand(board, price) and board.gold is not None
            and board.gold >= price + _experience_reserve(board))


def merge_purchase(board: Board, offer: Offer) -> bool:
    if not board.lineup:
        return False
    copies = _owned(board, offer.name)
    if offer.name == "大丽花" and offer.stars == 2:
        return sum(s.unit.stars == 2 for s in copies) == 2
    return offer.stars == 1 and _merge_ready(copies)


def has_merge_pair(board: Board) -> bool:
    lineup = board.lineup
    if lineup is None:
        return False
    # 按攻略停搜的阵容对没设星级目标的阵容角色也补能立即合成的第三张。
    names = lineup.preferences if lineup.combo_goal else tuple(name for name, _ in lineup.stars)
    return _dahlia_count(board) == 6 or any(_merge_ready(_owned(board, name)) for name in names)


def _high_target(board: Board, name: str, stars: int, copies: tuple[Slot, ...]) -> int:
    plane, node, _ = _progress(board)
    lineup = board.lineup
    urgent = board.hp is not None and board.hp <= 55
    if name == "大丽花" and board.core == "流萤":
        if board.core_upgraded:
            return stars
        return 1 if plane == 1 else min(stars, 2)
    if _first_plane(board) and name != board.core:
        return 1
    if name == "流萤" and board.core == name and stars >= 3 and (board.level or 0) < 8 and not _progress(board)[2]:
        if board.stage == "1-7" or board.level == 6 or _firefly_saving_copies(board) or _copies_short(board, name, 3) <= (2 if one_loss_from_exit(board) else 1):
            return 3
        return 2
    if stars >= 3 and lineup is not None and lineup.three_star_level is not None and not urgent:
        # 追三星排在上人口之后：人口等级到了才收第三星的同名卡。小队扛不住时按位面照常补强。
        return 3 if (board.level or 0) >= lineup.three_star_level else 2
    if stars >= 3 and (plane > 1 or name == board.core and (node >= 5 or _merge_ready(copies))):
        return 3
    return min(stars, 2)


def _copy_block_reason(board: Board, name: str, target: int, copies: tuple[Slot, ...]) -> str | None:
    if any(slot.blocked and slot.unit and slot.unit.name == name for slot in board.slots):
        return "已有同名卡锁定"
    if not copies:
        return None
    if any(slot.unit.stars is None for slot in copies):
        return "已有同名卡星级未确认"
    if max(slot.unit.stars for slot in copies) >= _high_target(board, name, target, copies):
        return "已达到当前阶段星级目标"
    return None


def _quality_pressure(board: Board) -> int:
    if not board.core_ready:
        return 3
    field = {slot.unit.name: slot.unit for slot in board.field if slot.unit}
    plane, node, _ = _progress(board)
    core = field.get(board.core)
    if (plane >= 2 or node >= 6) and core and (core.stars or 0) < 3 and _high_target(board, board.core, 3, ()) >= 3:
        copies = _owned(board, board.core)
        if (board.hp is not None and board.hp <= 65) or any(slot.unit.stars == 2 and slot.zone == "bench"
                                                           for slot in copies):
            return 3
    supports = FIREFLY_BREAK - {board.core} if board.core == "流萤" else {"白露", BACK_LEAD, "寒鸦", "星期日"}
    if any(unit.name in supports
           and unit.stars == 1 and _merge_ready(_owned(board, unit.name)) for unit in field.values()):
        return 2
    if any(_needs_copy(board, name, stars, _owned(board, name))
           for name, stars in board.lineup.stars):
        return 1
    return 0


def _potential_offer(board: Board, offer: Offer) -> Unit:
    lineup = board.lineup
    return Unit(offer.name, offer.front or offer.name in lineup.front,
                offer.back if offer.back is not None else offer.name in lineup.back or not offer.front, 1)


def _field_star_targets(board: Board) -> dict[str, int]:
    targets = dict(board.lineup.stars)
    if board.core == "流萤" and _progress(board)[0] == 3:
        supports = {"雪衣", "风堇"}
        if (board.level or 0) >= 9:
            supports.update(("寒鸦", "花火", "千冶·刃", "翡翠"))
        elif one_loss_from_exit(board):
            supports.update(("寒鸦", "花火"))
        for slot in board.field:
            if slot.unit and slot.unit.name in supports:
                targets[slot.unit.name] = max(2, targets.get(slot.unit.name, 0))
    return targets


def _late_copy_skip_reason(board, offer, offers, copies, final, last_cost):
    """末段先保留一次刷新和最后一张的买价，同页就能升星的牌仍可买。"""
    name = offer.name
    if not copies:
        return None
    if name in {"流萤", "雪衣", "大丽花"} and any(s.zone != "bench" for s in copies):
        count = firefly_copy_count(board, name)
        if count is None:
            return None
        needed = (3 if count < 3 else 9) - count
        if final and board.used == board.capacity and board.gold < needed * SUPPLY_COST[name]:
            return "终战剩余金币不足以让场上角色升星"
        # 第六张只合出第二个二星。第三、九张才能让场上角色升星。
        if needed <= 3 ** (offer.stars - 1) or needed == 2 and same_shop_merge(board, offer, offers, copies):
            return None
        cost = offer.cost
    elif (name not in {board.core, "大丽花"} and offer.stars == 1
          and not _merge_ready(copies) and not same_shop_merge(board, offer, offers, copies)):
        cost = 2 * offer.cost
    else:
        return None
    if last_cost and board.gold < cost + 2 + last_cost:
        return "保留刷新和补齐流萤或大丽花最后一张的金币"
    return None


def _high_purchase(board: Board, offers: tuple[Offer, ...], experience_price: int | None,
                   skipped: dict[Offer, str] | None) -> Offer | None:
    def skip(offer: Offer, reason: str):
        if skipped is not None:
            skipped[offer] = reason

    lineup = board.lineup
    plane, _, final = _progress(board)
    field = {slot.unit.name for slot in board.field if slot.unit}
    deployed_healer = bool(field & board.healers)
    target_sustain = "风堇"
    urgent = board.hp is not None and board.hp <= 55
    open_bench = len(board.empty_bench)
    can_deploy = board.used < board.capacity or open_bench >= 2
    targets = _field_star_targets(board)
    preferences = lineup.preferences
    level_budget = _upgrade_budget(board, experience_price)
    expand = level_budget is not None and board.gold >= level_budget
    economy = 0 if urgent or final else 2 if plane == 1 else 4
    if expand and (_valuable_expansion(board) or _quality_pressure(board) < 3):
        economy = max(economy, level_budget)
    # 两人一起追三星时，副本不算作待上场的候补，避免因此跳过首张寒鸦。实际空位仍由 open_bench 检查。
    dahlia = _dahlia_count(board)
    chasing = {"大丽花"} if dahlia else set()
    if dahlia and dahlia >= 6:
        chasing.add(board.core)
    chasing.intersection_update(field)
    holds = sum(slot.zone == "bench" and slot.unit is not None and not slot.blocked
                and slot.unit.name not in chasing for slot in board.slots)
    last_cost = _last_upgrade_cost(board) if final or board.stage == "3-5" else 0
    choices = []
    for offer in offers:
        name = offer.name
        if name in XUEYI_REPLACEMENTS and snow_replaces_rappa(board) and name not in field:
            skip(offer, "四击破已成型，雪衣已接替该副输出")
            continue
        if name == "乱破" and name in field and name in board.sold_transition:
            skip(offer, "本节点已出售这张副输出备份，为扩人口腾出资金")
            continue
        base_cost = SUPPLY_COST.get(name) if board.core == "流萤" and name in {"流萤", "雪衣", "大丽花"} else COSTS.get(name)
        expected = base_cost * 3 if base_cost is not None and offer.stars == 2 else base_cost
        front_support = (name == "椒丘" and board.core == "流萤" and plane >= 2 and (board.level or 0) >= 7
                         and (board.hp is not None and 0 < board.hp < 2 * board.recent_loss
                              or board.level >= 8 and board.gold - offer.cost >= 50)
                         and board.used < board.capacity and len(field & FIREFLY_BREAK) >= 4
                         and bool(field & board.sustain) and board.core in field and open_bench
                         and not _owned(board, name) and name not in board.sold_transition
                         and any(s.zone == "front" and not s.blocked and not s.occupied for s in board.slots)
                         and not _open_field_count(board))
        dance_support = (name == "黑天鹅" and offer.cost == 1 and board.core == "流萤" and plane >= 2
                         and board.used < board.capacity and {"花火", "大丽花", "流萤"} <= field
                         and bool(field & board.sustain) and len(field & FIREFLY_BREAK) >= 4
                         and "长夜月" not in field and "黄泉" not in field and not _owned(board, name)
                         and name not in board.sold_transition and open_bench and not _open_field_count(board)
                         and any(s.zone == "back" and not s.occupied and not s.blocked for s in board.slots))
        if (board.core == "流萤" and name not in board.sustain and name not in lineup.preferences
                and not (front_support or dance_support) and (has_four_breakers(board) or name in board.sold_transition)):
            skip(offer, "四击破已齐或本节点已卖出这张过渡牌")
            continue
        if name in SPECIAL:
            skip(offer, "特殊角色")
            continue
        if expected is not None and offer.cost != expected or offer.cost <= 0:
            skip(offer, "报价不符合购买规则")
            continue
        if offer.cost > board.gold:
            skip(offer, "金币不足")
            continue
        copies = _owned(board, name)
        if final or last_cost:
            if reason := _late_copy_skip_reason(board, offer, offers, copies, final, last_cost):
                skip(offer, reason)
                continue
        if front_support or dance_support:
            choices.append((48, False, -offer.cost, -offer.column, offer))
            continue
        if board.core == _LINEUP.core:
            if name == "大丽花" and board.core_upgraded:
                priority, reason = _dahlia_offer(board, offer, offers, copies, level_budget)
            else:
                priority, reason = natural_offer(board, offer, copies, field, experience_price)
            if reason:
                skip(offer, reason)
                continue
            if priority is not None:
                choices.append((priority, False, -offer.cost, -offer.column, offer))
                continue
        merging = offer.stars == 1 and _merge_ready(copies)
        # 同页两张可给在手的一星直接合二星。第二次买入会自动合成，只需一个候补位。
        visible_pair = board.core == _LINEUP.core and same_shop_merge(board, offer, offers, copies)
        best_star = max((slot.unit.stars or 0 for slot in copies), default=0)
        if not open_bench and not merging:
            skip(offer, "备战席已满且买入无法立即合成")
            continue
        preferred = name in preferences
        unit = _potential_offer(board, offer)
        if (name in board.sustain and board.core == "流萤" and not copies
                and not any(u.name in board.sustain for u in board.units)):
            value = 165 if name == target_sustain else 161
        elif first_firefly_member(board, name):
            # 可以占用最后一个合法候补位，等出售过渡角色或增加人口再上阵。
            value = 145 if name == board.core else 115 + (len(field & FIREFLY_BREAK) in (1, 3, 5))
        elif offer.stars > 1 and offer.stars > best_star and can_deploy and (name == board.core or preferred):
            value = 139 if name == board.core else 105
        elif copies:
            if name in targets:
                target = targets[name]
            elif not preferred:
                # 阵容外的卡会立即出售，不为它们买同名卡。
                skip(offer, "阵容外角色不买同名卡")
                continue
            elif lineup.combo_goal:
                # 按攻略停搜的阵容不为没设星级目标的角色囤同名卡，只补能立即合成的第三张。
                if not (merging or visible_pair or final and _final_pair(board, name, copies)):
                    skip(offer, "未设追星目标，只在能立即合成时补买")
                    continue
                target = 2
            else:
                target = 2 if name in field else 1
            if reason := _copy_block_reason(board, name, target, copies):
                skip(offer, reason)
                continue
            core_two = name == board.core and not board.core_upgraded
            chase_six = name == board.core and _level_six_firefly(board)
            can_hold = chase_six and (any(s.unit.stars == 1 for s in copies) or _spare_to_sell(board))
            if not (merging or visible_pair or can_hold) and open_bench < 2 and not (core_two and _spare_to_sell(board)):
                skip(offer, "保留最后一格供调位，买入无法立即合成")
                continue
            if final and not (merging or visible_pair) and not (board.gold >= 2 * offer.cost and _final_pair(board, name, copies)):
                skip(offer, "终局暂缓购入不能立即合成的同名卡")
                continue
            if offer.cost >= 4 and not (merging or visible_pair) and (plane == 1 or name not in field and not board.core_ready):
                skip(offer, "当前阶段暂缓购入不能立即合成的高费同名卡")
                continue
            # 最优先核对能立即到账的升星。高费辅助的对子和单张仍留出人口预算。
            if merging or visible_pair:
                value = 118 if core_two or name == board.core else 100 if name in field else 83
            else:
                value = 110 if chase_six else 94 if core_two else 80 if name == board.core else 58 if name in field else 43
        else:
            if not can_deploy and not (name == target_sustain and open_bench == 1 and _spare_to_sell(board)):
                skip(offer, "已满编，留一格供调位")
                continue
            first_output = (not board.front_output_count and _can_deploy_to(board, unit, "front")
                            and (offer.front or name == board.core))
            if name == "赛飞儿" and _cipher_transition(board):
                value = 62
            elif _transition(board) and name != board.core:
                value, reason = opening_offer(board, offer, offers, unit, field, open_bench, target_sustain)
                if reason:
                    skip(offer, reason)
                    continue
            elif name == board.core or first_output:
                value = 145 if name == board.core else 111
                if name == "希露瓦" and plane == 1 and deployed_healer and board.front_output_count:
                    value = 89
            elif name == target_sustain:
                value = 110
            elif firefly_needs_sustain(board) and name in board.sustain and not any(
                    u.name in board.sustain for u in board.units):
                value = 108
            elif preferred:
                key = name in lineup.key_supports
                urgent_hanya = (name == "寒鸦" and one_loss_from_exit(board)
                                and board.gold >= offer.cost + 2 + last_cost)
                if holds >= 5 and board.used == board.capacity and name not in targets and not key and not urgent_hanya:
                    skip(offer, "已满编且候补较多，暂缓未设追星目标的角色")
                    continue
                if offer.cost >= 4 and not board.core_ready and board.level is not None and board.level < 5:
                    skip(offer, "主力未成型且人口等级较低，暂缓高费角色")
                    continue
                value = 78 - preferences.index(name)
                if name in lineup.dot and len(field & lineup.dot) < 3:
                    value += 19
                if board.core == _LINEUP.core:
                    value += ally_priority_bonus(board, name, field)
                elif name in COMBO_SUPPORT and len(field & set(COMBO_SUPPORT)) < 4:
                    value += 12
                if key and search_settled(board):
                    # 攻略九人口的关键辅助：停搜后见到就买，换下白露、缇宝等过渡位。仍为升人口留钱。
                    value = max(value, 88)
            elif board.used + _open_field_count(board) < board.capacity and offer.cost <= 3:
                # 优先用可上场的过渡位补人数，避免反复占用已满的一侧。前台由核心把守时部署不放阵容外的输出，
                # 商店卡看不出是不是输出，只按后台空位补，免得买下就卖。
                guarded = _guards_front(board) and name not in lineup.compatible_front and name not in board.sustain
                if not any(not slot.occupied and not slot.blocked and _can_deploy_to(board, unit, slot.zone)
                           and not (guarded and slot.zone == "front")
                           for slot in board.slots if slot.zone != "bench"):
                    skip(offer, "过渡角色没有可部署的空位")
                    continue
                value = 34
            else:
                skip(offer, "本轮无需该角色补阵")
                continue
        if board.core == _LINEUP.core:
            reason = upgrade_budget_skip_reason(board, offer, copies, field, visible_pair, level_budget)
            if reason:
                skip(offer, reason)
                continue
        first_high = board.core == _LINEUP.core and first_high_cost(offer, copies)
        reserve = 0 if value >= 90 or first_high else economy
        if offer.cost <= board.gold - reserve:
            choices.append((value, name == target_sustain, -offer.cost, -offer.column, offer))
        else:
            skip(offer, f"需预留 {reserve} 金币")
    chosen = max(choices, key=lambda option: option[:-1])[-1] if choices else None
    if skipped is not None:
        skipped.update((offer, "本轮优先购买另一张牌") for *_, offer in choices if offer != chosen)
    return chosen


def search_settled(board: Board) -> bool:
    """攻略「那刻夏二星、花火、四连击都到位且能过战斗，就停搜升级」。核心迟迟升不了二星时，第二位面起一星在场也算；
    小队血量吃紧时不算到位。"""
    lineup = board.lineup
    if lineup is None or not lineup.combo_goal:
        return False
    core_on_front = any(slot.zone == "front" and slot.unit and slot.unit.name == board.core for slot in board.field)
    if not (board.core_ready or core_on_front and _progress(board)[0] >= 2):
        return False
    if board.hp is not None and board.hp <= 55:
        return False
    field = {slot.unit.name for slot in board.field if slot.unit}
    goal = 4 if board.core == "流萤" and board.capacity >= 6 else lineup.combo_goal
    return set(lineup.settle_with) <= field and len(field & lineup.combo) >= goal


def _final_pair(board: Board, name: str, copies: tuple[Slot, ...]) -> bool:
    if board.core != "流萤" or name not in board.lineup.preferences:
        return False
    field_stars = max((s.unit.stars or 0 for s in copies if s.zone != "bench"), default=0)
    return field_stars in (1, 2) and _copies_short(board, name, field_stars + 1) == 2


def _search_targets(board: Board) -> tuple[tuple[str, int], ...]:
    """刷新商店要找的角色和目标星级。"""
    lineup = board.lineup
    if board.core == "流萤" and _progress(board)[2]:
        targets = _field_star_targets(board)
        for name in lineup.key_supports:
            targets.setdefault(name, 1)
        return tuple(targets.items())
    if not lineup.combo_goal or board.hp is not None and board.hp <= 55:
        return tuple(_field_star_targets(board).items())
    near_three = _firefly_saving_copies(board) and _copies_short(board, board.core, 3) <= 2
    if not search_settled(board):
        # 开局只搜二星核心、花火和四连击。
        field = {slot.unit.name for slot in board.field if slot.unit}
        wanted = [(lineup.core, 3 if near_three else 2), *((name, 1) for name in lineup.settle_with)]
        if board.core == "流萤" or len(field & lineup.combo) < lineup.combo_goal:
            wanted.extend((name, 1) for name in lineup.preferences if name in lineup.combo and name != lineup.core)
        return tuple(wanted)
    # 停搜升级：新开了人口位才为还没有的关键辅助刷新；人口到三星等级后再按星级目标追星。
    owned = {slot.unit.name for slot in board.slots if slot.occupied and not slot.blocked and slot.unit}
    wanted = [(board.core, 3)] if near_three else []
    if board.used < board.capacity:
        wanted.extend((name, 1) for name in lineup.key_supports if name not in owned)
    if lineup.three_star_level is not None and (board.level or 0) >= lineup.three_star_level:
        # 三星要九张一星卡，后期商店很少再出那刻夏、刻律德菈这类一费卡：差两张以内才为三星刷新，否则只补到二星。
        wanted.extend((name, stars if stars < 3 or _copies_short(board, name, stars) <= 2 else 2)
                      for name, stars in lineup.stars)
    return tuple(wanted)


def _high_refresh(board: Board, price: int, refreshes: int, experience_price: int | None) -> bool:
    if board.gold is None or price < 0:
        return False
    plane, node, final = _progress(board)
    danger = one_loss_from_exit(board)
    urgent = board.hp is not None and board.hp <= 55
    if board.core == _LINEUP.core:
        decision = refresh_override(board, price, refreshes, experience_price)
        if decision is not None:
            return decision
    elif not board.has_bench_space and not (danger and has_merge_pair(board)):
        return False
    pressure = _quality_pressure(board)
    open_bench = len(board.empty_bench)
    needed = []
    targets = dict(_search_targets(board))
    lost_health = board.core == "流萤" and plane == 3 and board.recent_loss >= 10
    if board.core == "流萤" and not final:
        targets[board.core] = _firefly_roll_target(board)
        # 健康时已按大丽花的次数和预算判断过，不能在通用逻辑里再为她付费刷新。
        if board.core_upgraded and price > 0 and not danger:
            targets.pop("大丽花", None)
        elif targets.get("大丽花") == 3 and not (danger and _dahlia_count(board) == 8):
            targets["大丽花"] = 2
        if danger:
            if _copies_short(board, board.core, 3) <= 2:
                targets[board.core] = 3
            for name in ("雪衣", "寒鸦", "风堇"):
                targets.setdefault(name, 1)
    for name, stars in targets.items():
        copies = _owned(board, name)
        can_buy = (open_bench >= 2 or _merge_ready(copies) or not copies and board.used < board.capacity
                   or name == board.core and not board.core_upgraded and _spare_to_sell(board))
        if can_buy and _needs_copy(board, name, stars, copies):
            needed.append((name, copies))
    if final:
        needed = [(name, copies) for name, copies in needed
                  if not copies or _merge_ready(copies) or _final_pair(board, name, copies)]
    if not needed:
        return False
    if danger and not final:
        # 不能再承受上一场的伤害。已经先看过本页、人口和免费刷新，只为有位置的有效牌留出买价。
        budget = min(SUPPLY_COST.get(name, 5) for name, _ in needed)
        field = {s.unit.name for s in board.field if s.unit}
        if plane == 3 and board.used >= board.capacity and len(field & FIREFLY_BREAK) >= 4 and field & board.sustain:
            budget = min((SUPPLY_COST.get(name, 5) for name, copies in needed
                          if name in field and _merge_ready(copies)), default=budget)
        return refreshes < 32 and (price == 0 or board.gold >= price + budget)
    core_missing_quality = any(name == board.core for name, _ in needed)
    late_critical = plane == 3 and urgent and pressure >= 2 or lost_health
    limit = 4 if plane >= 2 or node >= 5 else 3
    if final:
        limit = 8
    elif late_critical:
        limit = 8
    elif urgent or core_missing_quality and node >= 5:
        limit = 6
    if board.lineup.combo_goal and not urgent and not _owned(board, board.core) and not (final and board.core == "流萤"):
        limit = min(limit, 2)
    if board.core == "流萤" and price > 0 and not final and (board.level or 0) < 8:
        copies = _owned(board, board.core)
        core_pair = not board.core_upgraded and _merge_ready(copies)
        critical = board.hp is not None and board.hp <= 35
        # 先买当前可见的牌，再决定是否付费换店。有人能立刻补位时，把升人口预算留给经验。
        if should_buy_exp(board, experience_price) and (_open_field_count(board) or board.level == 4):
            return False
        # 低等级刷四费寒鸦的命中率低。只为找第一张主力、凑二星或救急花钱。
        missing_break = len({u.name for u in board.units} & FIREFLY_BREAK) < 2
        falling = board.hp is not None and board.hp <= 75
        midgame = plane == 2 and board.level in (6, 7) and board.gold >= 30 + price + COSTS[board.core]
        if midgame and not board.core_upgraded:
            limit = 5 if falling else 3
        else:
            if not (not copies or core_pair or critical or missing_break):
                return False
            limit = min(limit, 3 if critical else 2 if core_pair else 1)
            if board.gold - price < (4 if critical else 10):
                return False
    if refreshes >= limit:
        return False
    if price == 0:
        return True
    if node == 1 and plane == 1 and not urgent:
        return False
    purchase_budget = min(COSTS.get(name, 2) for name, _ in needed)
    reserve = 7 if plane == 1 else 5
    if core_missing_quality:
        reserve = min(reserve, 4)
    if urgent or final:
        reserve = 0 if final else 2
    reserve += purchase_budget
    if lost_health and not final and not urgent:
        reserve = max(reserve, 20 + purchase_budget)
    expand = _upgrade_budget(board, experience_price)
    immediate_merge = any(_merge_ready(copies) and any(s.zone != "bench" for s in copies)
                          for _, copies in needed)
    if expand is not None and board.gold >= expand and (pressure < 3 or _valuable_expansion(board)):
        if not (late_critical and immediate_merge):
            reserve = max(reserve, expand)
    return board.gold >= price + reserve


def off_roster_bench(board: Board, *, expansion_price: int | None = None) -> tuple[Slot, ...]:
    """阵容外的备战席角色立即出售，不占备战位。部署已先用它们补满空位；第一位面再留一张最能补位的，供升级后上场。
    特殊对象、带装备或星级未读清的卡不在此出售。"""
    if board.lineup is None:
        return ()
    roster = set(board.lineup.preferences)
    selected_sustain = best_sustain(board)
    outsiders = [slot for slot in board.slots
                 if slot.zone == "bench" and not slot.blocked and slot.unit and slot.unit.name not in roster
                 and slot != selected_sustain and slot.unit.name not in SPECIAL and slot.unit.stars is not None
                 and (slot.unit.equipment == 0 or slot.unit.name == "赛飞儿" and not slot.unit.has_halo
                      and slot.unit.removable_equipment == 0 and has_four_breakers(board))]
    # 只差一笔即可升本时，不要把唯一能填新席位的辅助卖掉，却留下无法上场的副输出重复牌。
    if (len(outsiders) == 1 and outsiders[0].unit.name == "椒丘" and board.core == "流萤"
            and board.stage.startswith(("2-", "3-")) and board.level in (7, 8) and board.hp is not None
            and board.hp <= 25 and board.used == board.capacity and board.gold is not None
            and expansion_price and _open_field_count(board) == 1
            and any(s.zone == "front" and not s.occupied and not s.blocked for s in board.slots)):
        cost = _upgrade_budget(board, expansion_price)
        copies = _owned(board, "乱破")
        spare = next((s for s in copies if s.zone == "bench" and not s.blocked and s.unit.stars == 1
                      and s.unit.equipment == 0 and not s.unit.has_halo), None)
        if (cost and 0 < cost - board.gold <= SUPPLY_COST["乱破"] and len(copies) == 2 and spare
                and any(s.zone != "bench" and s.unit.stars == 1 for s in copies)):
            return (spare,)
    if (outsiders and board.core == "流萤" and board.used == board.capacity and expansion_price
            and should_buy_exp(board, expansion_price)):
        # 本轮能买足经验。优先留不同名的可部署候补，升完补位后再清理。
        if _first_plane(board):
            field = {s.unit.name for s in board.field if s.unit}
            candidates = set(_bench_candidates(board))
            return tuple(s for s in outsiders if s not in candidates
                         or s.unit.name in board.sustain and _sustain_limit_reached(board, field))
        return ()
    if outsiders and _progress(board)[0] == 1 and not has_four_breakers(board):
        def filler_value(slot):
            names = {s.unit.name for s in board.field if s.unit}
            completes = _transition(board) and improves_opening_bonds(names, slot.unit.name)
            return completes, max((slot_priority(board, slot.unit, zone) for zone in ("front", "back")
                        if _can_deploy_to(board, slot.unit, zone)), default=0), -slot.index

        outsiders.remove(max(outsiders, key=filler_value))
    return tuple(outsiders)


def disposable_bench(board: Board, *, kept: dict[Slot, str] | None = None) -> tuple[Slot, ...]:
    if board.lineup is None:
        return ()
    preferred = set(board.lineup.preferences)
    special = SPECIAL | {"昔涟", "砂金·戏浪"}
    selected_sustain = best_sustain(board)
    reserve = []
    for slot in board.slots:
        if slot.zone != "bench":
            continue
        unit = slot.unit
        if slot.blocked:
            reason = "卡位不可用"
        elif unit is None:
            if not slot.occupied:
                continue
            reason = "占用对象未确认"
        elif unit.stars != 1:
            reason = "星级未确认" if unit.stars is None else "常规清理仅考虑一星卡"
        elif slot == selected_sustain:
            reason = "保留将上场的唯一生存"
        elif unit.name in preferred:
            reason = "阵容偏好保护"
        elif unit.name in special:
            reason = "特殊角色保护"
        else:
            reserve.append(slot)
            continue
        if kept is not None:
            kept[slot] = reason
    return tuple(reserve)


def overflow_reserves(board: Board) -> tuple[Slot, ...]:
    selected_sustain = best_sustain(board)
    deployed = {slot.unit.name for slot in board.slots if slot.zone != "bench" and slot.unit}
    protected = SPECIAL | {board.core, "昔涟", "砂金·戏浪"}
    if board.lineup:
        protected |= {name for name, target in board.lineup.stars if name not in deployed
                      or _needs_copy(board, name, target, _owned(board, name))}
    choices = [
        slot for slot in board.slots
        if (slot.zone == "bench" and not slot.blocked and slot.unit
            and slot != selected_sustain and slot.unit.stars in (1, 2) and slot.unit.name not in protected)
    ]
    return tuple(sorted(choices, key=lambda slot: (
        slot.unit.name not in deployed, slot_priority(board, slot.unit, "back"), slot.unit.stars, slot.index
    )))


SUPPORT = {"信心注入器", "武器大师", "胜利之旗", "掩体生成枪", "电磁弹射器"}

def equipment_score(board: Board, option: EquipmentOption) -> int:
    unit = option.slot.unit
    item = option.action.name
    worn = set(option.worn)
    if item in worn and item == "蓄能帆":
        return 0
    imminent = board.hp is not None and board.hp <= 60 or board.stage == board.final_node
    core = option.slot.zone == "front" and unit.name == board.core
    main_support = unit.name in {"寒鸦", "白露", "星期日", "刻律德菈", "雪衣"}
    sustain = unit.name in board.sustain
    if board.core == "流萤":
        specific = equipment_override(board, option, core=core, imminent=imminent, sustain=sustain)
        if specific is not None:
            return specific
    score = 8
    if core:
        if item in DAMAGE:
            score = max(score, 115 if not worn & DAMAGE else 72)
        if board.core == "那刻夏" and item in {"火力风暴潮", "反螺旋舞步"}:
            score = max(score, 126 if item not in worn else 91)
        if item in SPEED | OPENING:
            score = max(score, 106 if not worn & (SPEED | OPENING) else 67)
        if item in DEFENSE:
            score = max(score, 109 if imminent and not worn & DEFENSE else 69)
        if board.core == "希露瓦" and item in {"火力风暴潮", "反螺旋舞步", "蓄能帆", "星航履", "光速螺旋桨"}:
            score = max(score, 120 if item not in worn else 70)
        if item is None:
            score = 42
    elif unit.name == "寒鸦" and item in SPEED | OPENING:
        score = 120 if not worn & (SPEED | OPENING) and unit.stars and unit.stars >= 2 else 94
        if worn & (SPEED | OPENING):
            score -= 29
    elif sustain and item in DEFENSE | OPENING:
        score = 118 if imminent and not worn & DEFENSE else 100 if not worn & DEFENSE else 65
        if item in {"掩体生成枪", "痛觉阻断芯片", "生命之环"} and not worn & DEFENSE:
            score += 8
    elif main_support and item in SPEED | OPENING | SUPPORT:
        score = 102 if not worn & (SPEED | OPENING | SUPPORT) else 63
        if unit.name == "刻律德菈" and item == "电磁弹射器":
            score = max(score, 117 if not worn & {"电磁弹射器", "蓄能帆"} else 70)
    elif unit.is_output and item in SPEED | DAMAGE:
        score = 64 if not worn & (SPEED | DAMAGE) else 43
    elif item in SUPPORT | DEFENSE:
        score = 58 if item not in worn else 32
    if item in cw.BASIC:
        score = min(score, 35)
    if item in worn and item in {"生命之环", "掩体生成枪", "反重力皮靴"}:
        score //= 2
    if not option.action.ingredients:
        score += 8
    return score


def equipment_order(board: Board, options: tuple[EquipmentOption, ...], **_) -> tuple[EquipmentOption, ...]:
    """优先执行当前收益最大的配方，给其它角色保留能形成关键装备的材料。"""
    ranks = [(equipment_score(board, option), option) for option in options]
    choices = []
    for score, option in ranks:
        if not score:
            continue
        materials = Counter(part for part in option.action.ingredients if part)
        conflict = max(
            (other_score for other_score, other in ranks if other.slot != option.slot
             and materials.keys() & set(other.action.ingredients)), default=0,
        )
        # 有冲突时给缺少功能的角色优先。收益相近时优先穿现成装备，保留材料组合。
        marginal = score - max(0, conflict - score + 8) // 2
        choices.append((marginal, score, option))
    choices.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return tuple(option for _, _, option in choices)


class FireflyRunner(AutonomousRunner):
    review_names = True
    catalog_halos = True
    track_enemy_affixes = True
    verify_opening_cards = True
    allow_partial_shop = False
    include_large_reward_orbs = True
    expanded_inventory = True
    craft_confirmation_attempts = 1
    independent_three_star = None
    three_star_spare_only = frozenset()
    tracked_employees = ("大黑塔", "流萤")
    frame_options = cw.FrameOptions(
        strict_badge_digits=True, strict_card_cost=True,
        synthesis_preview_on_board=True, encounter_icons_only=True,
    )
    strict_rank = True
    prep_round_limit = 120
    stop_on_prep_exhaustion = True
    prep_stall_limit = 16
    retry_unready = 2
    strict_reward_orbs = True
    track_reward_nodes = True
    enable_rail_shop = True
    controlled_overflow = True
    verify_sale_returns = True
    same_star_equipped_names = frozenset(_LINEUP.preferences) - {_LINEUP.core, "雪衣"}
    track_box_rewards = True
    verify_gear_icons = True
    track_equipment_progress = True
    read_inventory_cells = True
    tracked_bonds = ("击破",)
    retain_shop_level = True
    sustain_names = FIREFLY_SUSTAIN
    controlled_consumables = True
    track_supply = True
    decide_mentor = True
    decide_tea_menu = True
    allow_tea_menu_change = False
    track_battle_health = True
    verify_fight = True


_RAIL_ORDER = ("反重力皮靴", "光速螺旋桨", "轮滑鞋", "特权武装箱", "进阶武装箱",
               "简易武装箱", "员工投影仪", "好运令牌")


def _rail_action(stage, catalog):
    choices = [o for o in catalog.offers if o.name in _RAIL_ORDER and o.point and o.column is not None
               and o.price and 0 < o.price <= (catalog.balance or 0)]
    if catalog.currency != "开拓力" or not choices:
        return cw.CloseShopAction()
    best = min(choices, key=lambda o: (_RAIL_ORDER.index(o.name), o.price, o.column))
    return cw.ExchangeRailOfferAction(stage, best, catalog.currency, catalog.balance)


def _move_plan(board, moves, failed):
    if not moves or any((s.point, t.point) in failed for s, t in moves):
        return None
    (source, target), *rest = moves
    if any(not s.unit or s.unit.move_stars is None for s, _ in rest):
        return None
    hold = target.zone == "bench" and bool(rest)
    same = bool(hold and rest[0][1].point == source.point and rest[0][0] == stronger_bench_copy(board, source))
    equipped = same and equipped_support_copy(board, source.unit, rest[0][0].unit)
    grant = None
    if hold and source.unit.has_halo and not same:
        successor = rest[-1][0]
        if source.unit.name != "乱破" or successor.unit.name not in ("雪衣", "翡翠"):
            return None
        grant = cw.HaloWithdrawal(board.stage, board.slots, successor)
    return cw.MoveUnitAction(source, target, replacing_same_name=same, hold_step=hold,
                             remaining=tuple(rest), allow_same_star_equipped=equipped, halo_withdrawal=grant)


def _pending_move(board, moves, failed):
    slots = {s.point: s for s in board.slots}
    for i, (old, dest) in enumerate(moves):
        source, target = slots.get(old.point), slots.get(dest.point)

        def matches(s):
            return (s.unit and old.unit and s.unit.name == old.unit.name and s.unit.move_stars is not None
                    and old.unit.move_stars in (None, s.unit.move_stars))

        if not source or not target:
            break
        if not source.occupied and matches(target):
            continue
        if matches(source) and target.zone != "bench" and can_move(board, source, target):
            return _move_plan(board, ((source, target), *moves[i + 1:]), failed)
        break
    return None


def _field_slot(board, name):
    return next((s for s in board.field if not s.blocked and s.unit and s.unit.name == name), None)


def _active_names(board):
    return {s.unit.name for s in board.field if not s.blocked and s.unit}


class FireflyAutonomousStrategy:
    """只消费本次观察与已核实的回执。棋盘视图不回写公共调度。"""

    strategy_id = HIGH_FIREFLY
    display_name = DISPLAY_NAME
    cores = _LINEUP.cores
    allow_dual_output = True
    reforgeable_items = cw.BASIC - {"轮滑鞋"}

    def __init__(self):
        self.reset_match()

    def reset_match(self):
        self.mode = "normal"
        self.stage = None
        self.reward_nodes = set()
        self.battle_stage = None
        self.settled_battles = set()
        self.combat_losses = []
        self.last_health = None
        self.last_result = None
        self.break_formation_established = False
        self.investments = set()
        self.supply_for_sale = set()
        self.supply_finishing_items = frozenset()
        self.firefly_halo = None
        self.last_halo_holder = None
        self._last_trace = None
        self.emblems = FireflyEmblems()
        self.inherited = {}
        self.inventory = ()
        self.worn = {}
        self.last_equipment = None
        self.last_equipment_reward = ()
        self._reset_node()

    def _reset_node(self):
        self.sold_transition = set()
        self.survival_refresh_start = None
        self.space_checks = 0
        self.experience_paid_prices = {}
        self.experience_top_up = False
        self.experience_probe = False
        self.last_purchase = None
        self.pending_merge = None
        self.consumed = set()
        self.disassembled = set()
        self.refitting = set()
        self.emblems.failed.clear()
        self.equip_layout = None
        self.last_material_layout = None
        self.rail_seen = False
        self.formation_deferred = False

    def _node(self, stage):
        if stage and self.stage != stage:
            self._reset_node()
            self.stage = stage

    def _view(self, board, worn=None, *, complete=False):
        if board is None:
            return None
        gear = self.worn if worn is None else dict(worn)
        field = _active_names(board)
        if complete and _LINEUP.core in field and len(field & FIREFLY_BREAK) >= 4:
            self.break_formation_established = True
        fly, snow = _field_slot(board, _LINEUP.core), _field_slot(board, "雪衣")
        def equipment(slot):
            if not slot or len(gear.get(slot.point, ())) != slot.unit.equipment:
                return ()
            return gear.get(slot.point, ())
        goals = tuple(n for n in equipment(fly) if n in FIREFLY_CORE_GEAR)
        ready = FIREFLY_CORE_GEAR.issubset(goals)
        storms = equipment(snow).count(XUEYI_STORM)
        hp = board.hp
        if self.last_health and board.stage == self.last_health.source_stage:
            hp = self.last_health.hp_after
        values = {k: getattr(board, k) for k in UpstreamBoard.__dataclass_fields__}
        values.update(lineup=_LINEUP, hp=hp)
        return Board(**values, first_boss=BOSS_STAGES[self.mode][0],
                     break_formation_established=self.break_formation_established,
                     recent_loss=self.combat_losses[-1] if self.combat_losses else 0,
                     consecutive_losses=len(self.combat_losses), cheer_active="应援团" in self.investments,
                     sold_transition=frozenset(self.sold_transition), firefly_worn_goals=goals,
                     firefly_core_gear_ready=ready, firefly_full_set=ready and goals.count("反重力皮靴") == 2,
                     xueyi_has_storm=bool(storms), xueyi_storm_count=storms)

    def mark_reward_node(self, stage):
        if stage:
            self.reward_nodes.add(stage)

    def mark_battle(self, stage):
        if stage and stage not in self.reward_nodes:
            self.battle_stage = stage

    def record_node_result(self, result):
        self.last_result = result

    def record_battle_health(self, health: cw.BattleHealth):
        source = health.source_stage
        key = health.battle_id, source
        if (not source or not health.next_stage or source == health.next_stage or source in self.reward_nodes
                or key in self.settled_battles or health.hp_before is None or health.hp_after is None):
            return
        self.settled_battles.add(key)
        self.last_health = health
        self.battle_stage = None
        damage = max(0, health.hp_before - health.hp_after)
        if damage:
            self.combat_losses.append(damage)
        else:
            self.combat_losses.clear()

    def battle_roster(self, board, worn_gear):
        return tuple(f"{s.unit.name}{s.unit.stars or '?'}星" for s in board.field if s.unit and not s.blocked)

    def consume_decision_trace(self):
        trace, self._last_trace = self._last_trace, None
        return trace.freeze() if trace else None

    def decide_battle(self, board, failed_moves=frozenset(), *, can_retry=True):
        board = self._view(board, complete=True)
        stage = board.stage
        if board.used > board.capacity or not board.front_count:
            return cw.BattlePlan(_LINEUP, blocked=f"{stage} 前台为空或人口超限，停止出战", allow_confirmation=False)
        front = tuple(s for s in board.slots if s.zone == "front")
        rear = tuple(s for s in board.slots if s.zone == "back")
        vacancy = _front_vacancy_move(board, front, rear)
        moves = vacancy or (deployment(board) if board.used < board.capacity and failed_moves else ())
        if moves and (moves[0][0].point, moves[0][1].point) in failed_moves:
            return cw.BattlePlan(_LINEUP, blocked=f"{stage} 补位未完成，停止出战", allow_confirmation=False)
        active = _active_names(board) & board.sustain
        best = best_sustain(board)
        missing = not active and not firefly_sustain_optional(stage)
        mismatch = best and active != {best.unit.name}
        if missing or mismatch or vacancy:
            retry = bool(can_retry and (vacancy or best))
            back = bool(can_retry and missing and not retry)
            reason = "" if retry or back else f"{stage} 未完成前台或生存位部署，停止出战"
            return cw.BattlePlan(_LINEUP, retry_deployment=retry, blocked=reason, return_to_prep_once=back,
                                 allow_confirmation=False)
        return cw.BattlePlan(_LINEUP, allow_confirmation=True, blade=cw.BladeAuthorization(
            restore_returned=True, allow_unconfirmed=True, allowed_restore_items=frozenset(FIREFLY_GOAL_GEAR)))

    def keep_shop_after_level(self, stage):
        return True

    def observe_merge(self, board, name, stars):
        self.pending_merge = (board.stage, name, stars)

    def record_shop_purchase(self, receipt):
        self._node(receipt.stage)
        self.last_purchase = receipt
        if receipt.offer:
            self.supply_for_sale.discard(receipt.offer.name)

    def record_experience(self, receipt):
        self._node(receipt.stage)
        if receipt.quoted_price and receipt.actual_cost == receipt.quoted_price + 1:
            self.experience_paid_prices[receipt.quoted_price] = receipt.actual_cost
        self.experience_top_up |= receipt.retried

    def _experience(self, board, price, deferred):
        if not price or board.gold is None or "经验" in deferred or firefly_holds_level(board):
            return None
        probe = board.exp is None
        if probe and (self.experience_probe or "经验探买" in deferred):
            return None
        count = 1 if probe else cw.experience_purchases(board.exp)
        cost = self.experience_paid_prices.get(price, price)
        budgeted = replace(board, gold=board.gold - count * (cost - price))
        if not (should_probe_exp if probe else should_buy_exp)(budgeted, price):
            return None
        extra = board.level == 8 and not probe
        return cw.BuyExpAction(probe=probe, quoted_price=price, budget=board.gold,
                               allow_single_extra_gold=extra, allow_retry_once=extra and not self.experience_top_up)

    def authorize_experience_retry(self, board, action):
        if not action.allow_retry_once or self.experience_top_up or board.stage != self.stage:
            return False
        return self._experience(self._view(board), action.quoted_price, ()) == action

    def _session(self, board, purpose, refreshes):
        if purpose == "sustain":
            if self.survival_refresh_start is None:
                self.survival_refresh_start = refreshes
            refreshes = self.survival_refresh_start
        return cw.ShopSession(purpose, board.stage, purpose != "natural" and board.stage not in self.reward_nodes,
                              0, refreshes, close_after_refresh=True)

    def decide_shop(self, state: cw.ShopSnapshot) -> cw.ShopAction:
        self._node(state.stage)
        if state.rail_catalog is not None:
            return _rail_action(state.stage, state.rail_catalog)
        board = self._view(state.board, state.worn_gear)
        session = state.session or self._session(board, "normal", state.refreshes_used)
        if session.stage not in (None, state.stage) or board.gold is None:
            return cw.CloseShopAction()
        sustain = session.purpose == "sustain"
        offers = tuple(o for o in state.offers if o.column not in state.unavailable_columns
                       and (not sustain or o.name in board.sustain))
        price = state.experience_cost if session.purpose == "normal" else None
        offer = shop_purchase(board, offers, experience_price=price)
        floor = session.gold_floor or 0
        if offer and board.gold >= offer.cost + floor:
            merge = merge_purchase(board, offer)
            pair = [s for s in _owned(board, offer.name) if s.unit.stars == offer.stars]
            retry = (board.stage == board.final_node and len(pair) == 2 and board.gold < 2 * offer.cost
                     if merge else offer.cost > 0 and board.has_bench_space)
            return cw.BuyShopOfferAction(offer, merge, verify_same_column_restock=not merge,
                                         allow_retry_once=retry, pair_stars=offer.stars if merge else None)
        cost = state.refresh_price
        if (session.purpose == "natural" or board.stage in self.reward_nodes or not session.allow_refresh
                or cost is None or cost < 0 or board.gold < cost + floor):
            return cw.CloseShopAction()
        if sustain:
            if self.survival_refresh_start is None:
                self.survival_refresh_start = (session.refreshes_at_open if session.refreshes_at_open is not None
                                               else state.refreshes_used)
            refresh = (0 <= state.refreshes_used - self.survival_refresh_start < 8 and board.has_bench_space
                       and board.gold >= cost + 1)
        else:
            refresh = should_refresh(board, cost, state.refreshes_used, experience_price=price)
        return cw.RefreshShopAction() if refresh else cw.CloseShopAction()

    def _shop_visit(self, state, board, purpose):
        if "商店" in state.deferred_ops or board.gold is None:
            return None
        catalog = state.cached_shop
        session = self._session(board, purpose, state.refreshes_used)
        if catalog and catalog.stage == board.stage and catalog.refreshes == state.refreshes_used:
            check = cw.ShopSnapshot(board, catalog.refresh_price, catalog.offers, state.refreshes_used,
                                    state.experience_cost, session=session, worn_gear=state.worn_gear)
            if isinstance(self.decide_shop(check), cw.CloseShopAction):
                return None
        return cw.OpenShopAction(session)

    def _sale(self, state, board, slots, *, reclaim=False):
        if "备战腾位" in state.deferred_ops:
            return None
        for slot in slots:
            u = slot.unit
            if (slot.point in state.blocked_sales or slot.blocked or slot.fixed_partner or not u
                    or slot.zone != "bench" or u.has_halo or u.equipment is None):
                continue
            if reclaim and final_reserve_aha(board, slot):
                return cw.SellUnitAction(slot, exact_price=4, special_name_once="星神★阿哈", stage=board.stage)
            if u.name in SPECIAL or not u.stars or u.removable_equipment and not reclaim:
                continue
            snow = _field_slot(board, "雪衣")
            transfer = (reclaim and u.name in XUEYI_REPLACEMENTS and u.removable_equipment and snow
                        and xueyi_handoff_items(board, snow, self.worn.get(snow.point, ()), self.worn.get(slot.point, ())))
            return cw.SellUnitAction(slot, allow_equipped=bool(u.equipment), inherit_to="雪衣" if transfer else None)

    def _supply_sale(self, board, state):
        if not self.supply_for_sale:
            return None
        if best := best_sustain(board):
            self.supply_for_sale.discard(best.unit.name)
        if all(not s.occupied or s.unit or s.blocked for s in board.slots):
            self.supply_for_sale.intersection_update(s.unit.name for s in board.slots
                                                    if s.zone == "bench" and s.unit and s.unit.stars == 1)
        return self._sale(state, board, (s for s in board.slots if s.unit and s.unit.stars == 1
                                         and s.unit.name in self.supply_for_sale), reclaim=True)

    def _assets(self, state, board, swap):
        for tool in state.consumables:
            if (tool.name not in (*PROJECTORS, "好运令牌") or tool.name in self.consumed
                    or tool.name in state.deferred_ops or tool.charges == 0):
                continue
            if target := firefly_tool_target(board, tool.name):
                return cw.UseConsumableAction(tool.name, target, tool.point, allow_unread_charges=True)
        if swap or "配装" in state.deferred_ops:
            return None
        donor = (_field_slot(board, "雪衣") and any(s.zone == "bench" and s.unit
                 and s.unit.name in XUEYI_REPLACEMENTS and s.unit.removable_equipment for s in board.slots))
        if not (state.disassembly_tool_ready or state.inventory_items or donor
                or any(c.occupied for c in state.inventory_cells)):
            return None
        for s in board.slots:
            if (s.zone == "bench" and s.unit and s.unit.removable_equipment and not s.blocked
                    and s.point not in self.worn and self.should_read_equipment(s, state.inventory_items)
                    and f"穿戴核对:{s.point}" not in state.deferred_ops
                    and (donor and s.unit.name in XUEYI_REPLACEMENTS or state.disassembly_tool_ready)):
                return cw.RunEquipAction(sync_slot=s)
        layout = (board.slots, board.used, board.capacity, board.level, board.hp, board.consecutive_losses,
                  one_loss_from_exit(board) and board.gold is not None and board.gold < 5,
                  state.inventory_items, state.inventory_cells, state.worn_gear,
                  state.wrench_charges, state.furnace, self.formation_deferred)
        if not state.equip_done or self.equip_layout != layout:
            self.equip_layout = layout
            return cw.RunEquipAction()
        if donor and (source := _FireflyGear(self, board, state).sale_donor()):
            return self._sale(state, board, (source,), reclaim=True)

    def decide_prep(self, state: cw.PrepSnapshot) -> cw.PrepAction:
        self._node(state.stage)
        self.mode = state.mode
        if self.battle_stage and self.battle_stage != state.stage:
            # 已回到完整棋盘仍没有可信生命，按零损收尾。
            self.combat_losses.clear()
            self.battle_stage = None
        self.observe_inventory(state.inventory_items, state.worn_gear)
        board = self._view(state.board, complete=True)
        stage, deferred = board.stage, state.deferred_ops
        if state.is_reward_node:
            self.mark_reward_node(stage)
        reward = stage in self.reward_nodes
        self.formation_deferred = "部署" in deferred
        self.supply_finishing_items = self._finishers(board, state.wrench_charges)
        if state.pending_moves:
            return (_pending_move(board, state.pending_moves, state.failed_moves)
                    or cw.BlockPrepAction(f"{stage} 连续调位的来源或落点未核实，停止推进"))
        if state.halo_preview:
            return cw.EnterHaloAction()
        if state.has_uncollected_rewards:
            return cw.CollectRewardsAction(verify_glow=stage == "1-1" and not board.used)
        if state.rail_entry and "开拓商店查看" not in deferred and not self.rail_seen:
            self.rail_seen = True
            return cw.OpenRailShopAction(stage, state.rail_entry)
        exp = self._experience(board, state.experience_cost, deferred)
        if exp and board.exp and _level_nine_after_loss(board):
            return exp
        moves = () if self.formation_deferred else deployment(board)
        swap = (len(moves) >= 2 and moves[0][1].zone == "bench" and moves[1][1].point == moves[0][0].point
                and moves[1][0] == stronger_bench_copy(board, moves[0][0]))
        if action := self._assets(state, board, swap) or self._supply_sale(board, state):
            return action
        active = _active_names(board) & board.sustain
        best = best_sustain(board)
        if (not reward or stage in ("1-1", "1-2") or swap or len(active) != 1
                or best and best.unit.name not in active
                or any(s.unit.name in ("花火", "翡翠") for s in _bench_candidates(board))):
            if action := _move_plan(board, moves, state.failed_moves):
                return action
        if action := (self._sale(state, board, retired_firefly_carries(board), reclaim=True)
                      or self._sale(state, board, surplus_support_copies(board))):
            return action
        catalog = state.cached_shop
        known = catalog and catalog.stage == stage and catalog.refreshes == state.refreshes_used
        if known and not board.has_bench_space and board.gold and not shop_purchase(board, catalog.offers):
            for spare in off_roster_bench(board):
                if spare.unit.name in board.sustain:
                    continue
                freed = replace(board, slots=tuple(_empty(s) if s == spare else s for s in board.slots))
                if shop_purchase(freed, catalog.offers) and (sale := self._sale(state, board, (spare,))):
                    return sale
        if reward:
            if board.gold and (visit := self._shop_visit(state, board, "natural")):
                return visit
        else:
            price = state.experience_cost if "经验" not in deferred else None
            if sale := self._sale(state, board, off_roster_bench(board, expansion_price=price)):
                return sale
            if state.disassembly_tool_ready and board.has_bench_space and "拆装" not in deferred:
                gear = _FireflyGear(self, board, state)
                if action := gear.upgrade():
                    return action
            merge = has_merge_pair(board)
            if (self.space_checks < 2 and not board.has_bench_space and not merge and board.gold
                    and "备战腾位" not in deferred and _spare_to_sell(board)):
                self.space_checks += 1
                if action := self._sale(state, board, disposable_bench(board)):
                    return action
            if board.has_bench_space or merge or not known:
                if visit := self._shop_visit(state, board, "normal"):
                    return visit
            if exp:
                self.experience_probe |= exp.probe
                return exp
            if (stage.startswith("3-") and stage != board.final_node and one_loss_from_exit(board)
                    and board.firefly_full_set and sum(n in cw.BASIC for n in state.inventory_items) == 1
                    and self.last_material_layout != (board.slots, state.inventory_items)):
                self.last_material_layout = (board.slots, state.inventory_items)
                return cw.RunEquipAction(before_battle=True)
        if state.advance_text == "选择主角":
            return cw.EnterHaloAction()
        if not state.advance_text or not (state.advance_text == "出战" or state.advance_text.startswith("跳过")
                                          or state.advance_text in cw.NON_COMBAT_ADVANCE):
            return cw.BlockPrepAction(f"{stage} 未核实推进按钮，保留棋盘")
        if state.advance_text == "出战":
            if not board.front_count or board.used > board.capacity:
                return cw.BlockPrepAction(f"{stage} 前台为空或人口超限，保留棋盘")
            if not active and not firefly_sustain_optional(stage) and not best:
                if not board.has_bench_space:
                    spare = (s for s in off_roster_bench(board) if s.unit.name not in board.sustain)
                    if sale := self._sale(state, board, spare):
                        return sale
                if board.has_bench_space and (visit := self._shop_visit(state, board, "sustain")):
                    return visit
                return cw.BlockPrepAction(f"{stage} 补购后仍无生存角色可上场，停止出战")
        return cw.AdvanceBoardAction(recheck_gold_orbs="晶矿" in deferred and "金球复查" not in deferred)

    def decide_overflow(self, state: cw.OverflowSnapshot) -> cw.OverflowAction:
        self._node(state.stage)
        board = self._view(state.board, state.worn_gear)
        if len(board.empty_bench) >= state.minimum_free:
            return cw.OverflowAbortAction("已有足够空席，等待安放")
        moves = deployment(board, overflow=True)
        if moves and board.used == len(board.field):
            src, dst = moves[0]
            if ((src.point, dst.point) in state.failed_moves or src.point in state.blocked_points
                    or dst.point in state.blocked_points or len(moves) > 1):
                return cw.OverflowAbortAction("腾位调位受阻或交接尚未完成")
            return cw.OverflowMoveAction(src, dst)
        if not state.optional and (exp := self._experience(board, state.experience_cost, state.deferred_ops)):
            return cw.OverflowBuyExpAction(exp.times, exp.probe)
        candidates = disposable_bench(board)
        if board.stage == board.final_node and board.front_count and board.used == board.capacity:
            candidates += tuple(s for s in board.slots if s.zone == "bench" and s.unit and s.unit.stars == 1
                                and s.unit.name not in {board.core, "大丽花", "昔涟", "砂金·戏浪"})
        if not state.optional:
            candidates += overflow_reserves(board)
        for s in candidates:
            if (s.point not in state.blocked_points and s != best_sustain(board) and not s.fixed_partner
                    and not s.blocked and not s.unit.has_halo and s.unit.name not in SPECIAL
                    and s.unit.equipment == 0 and s.unit.name not in self.inherited):
                return cw.OverflowSellAction(s)
        return cw.OverflowAbortAction("备战席已满且没有可安全出售的角色")

    def halo_review(self, stage):
        if stage and stage.startswith("2-") and not self.firefly_halo:
            return cw.HaloReview(_LINEUP.core)

    def record_worn_halo(self, owner, title):
        if owner == _LINEUP.core:
            self.firefly_halo = title

    def allow_halo_skip(self, stage):
        return not stage.startswith(("1-", "2-"))

    def allow_halo_replacement(self, stage, target, previous=None):
        return bool(stage and stage.startswith("2-") and target.unit and target.unit.name == _LINEUP.core
                    and self.firefly_halo in FIREFLY_HALO_SCORES and previous in (None, self.firefly_halo))

    def record_halo_selection(self, stage, target, title):
        if target.unit:
            self.last_halo_holder = target.unit.name
            self.record_worn_halo(target.unit.name, title)

    def decide_halo_target(self, state: cw.HaloTargetSnapshot) -> cw.HaloTargetAction:
        # 明确带目标的词条由查表流程直接授予。此处仅处理尚未指定目标的请求。
        board = self._view(state.board)
        second = state.stage.startswith("2-")
        pool = [s for s in state.candidates if s.unit and halo_candidate(s) and s.point not in state.excluded]
        target = max(pool, key=lambda s: (second and s.unit.name == "雪衣", s.unit.name == board.core,
                                          s.unit.name not in XUEYI_REPLACEMENTS, s.unit.name in FIREFLY_BREAK,
                                          slot_priority(board, s.unit, s.zone), -s.index), default=None)
        return cw.SelectHaloTargetAction(target) if target else None

    def decide_halo_option(self, state: cw.HaloSnapshot) -> cw.HaloOptionAction:
        board = self._view(state.board)
        if board and state.gold is not None:
            board = replace(board, gold=state.gold)
        self._last_trace = ChoiceTrace(state.stage, "光环词条", self.display_name)
        return decide_halo(
            state, self._last_trace, core_name=_LINEUP.core, previous_halo=self.firefly_halo,
            scores=FIREFLY_HALO_SCORES, roles_by_card=FIREFLY_HALO_ROLES,
            outputs_by_name=frozenset(("流萤", "雪衣", "乱破", "波提欧")), restricted_stages=RESTRICTED_STAGES,
            score_for=lambda name, unit: firefly_halo_score(name, unit, board),
        )

    def _finishers(self, board, charges):
        fly = _field_slot(board, board.core)
        if not fly or fly.zone != "front" or fly.unit.equipment not in (2, 3) or fly.unit.equipment == 3 and not charges:
            return frozenset()
        worn = self.worn.get(fly.point, ())
        missing = Counter(("反重力皮靴", "反重力皮靴", "光速螺旋桨")) - Counter(worn)
        if missing.total() != 1 or len(worn) != fly.unit.equipment:
            return frozenset()
        goal = next(iter(missing))
        if goal in available_firefly_goals(tuple(enumerate(self.inventory))):
            return frozenset()
        return frozenset({goal} | {n for n in FIREFLY_MATERIALS for other in self.inventory
                                   if other in FIREFLY_MATERIALS and RECIPES.get(frozenset((n, other))) == goal})

    def _supply(self, state, board, cards, trace):
        def rank(c):
            fee = SUPPLY_COST.get(c.title, 0)
            premium = c.title in ("雪衣", "翡翠") and fee == 5
            items = c.supply_item.split("、")
            return (not self.supply_finishing_items.isdisjoint(items), premium, premium and c.title == "雪衣",
                    "轮滑鞋" in items, firefly_supply_need(board, c.title), fee, -_left(c))
        names = {c.title for c in cards}
        keep = (board and _dahlia_count(board) in (2, 8) and "大丽花" in names
                or board and _first_plane(board) and board.recent_loss and board.core in names
                and (not _owned(board, board.core) or not board.core_upgraded and _merge_ready(_owned(board, board.core))))
        if (state.refresh_available and not keep and not state.attempted_indices and not any(c.selected for c in cards)
                and not any(c.title in {"雪衣", "翡翠"} or "轮滑鞋" in c.supply_item.split("、")
                            or not self.supply_finishing_items.isdisjoint(c.supply_item.split("、")) for c in cards)):
            trace.debug.extend(f"{dialog_card_text(c)}，装备={c.supply_item}，刷新前排序键={rank(c)}" for c in cards)
            return trace.choose(cw.RefreshDialogAction(), "刷新补给", "没有需要保留的关键角色、轮滑鞋或成装材料")
        eligible = [c for c in cards if not c.selected and c.title not in SPECIAL
                    and (c.title not in ("", "角色未辨认") or "轮滑鞋" in c.supply_item.split("、"))]
        for c in cards:
            reason = (f"排序键={rank(c)}" if c in eligible else "排除：已选" if c.selected else
                      "排除：特殊角色" if c.title in SPECIAL else "排除：角色未辨认且未读到轮滑鞋")
            trace.debug.append(f"{dialog_card_text(c)}，装备={c.supply_item}，{reason}")
        ranked = tuple(sorted(eligible, key=rank, reverse=True))
        # 执行器逐张重读。返回候选顺序，普通日志只记录本次准备点选的目标。
        return trace.choose(cw.SelectDialogIndicesAction(tuple(c.index for c in ranked)),
                            dialog_card_text(ranked[0]) if ranked else "暂不点选",
                            "依次比较成装材料、关键五费、轮滑鞋、阵容需求和费用")

    def record_supply_board(self, state, indices, board):
        if not all(s.unit or s.blocked or not s.occupied for s in board.slots):
            return
        bench = {s.unit.name for s in board.slots if s.zone == "bench" and s.unit and s.unit.stars == 1}
        self.supply_for_sale.intersection_update(bench)
        if state.board:
            before = self._view(state.board)
            owned = {u.name for u in before.units}
            for c in state.cards:
                if (c.index in indices and c.title in bench and c.title not in owned | SPECIAL | {"雪衣", "翡翠", "角色未辨认"}
                        and not firefly_supply_need(before, c.title)):
                    self.supply_for_sale.add(c.title)
        if best := best_sustain(self._view(board)):
            self.supply_for_sale.discard(best.unit.name)

    def record_investment(self, state, group):
        self.investments.update(c.title for c in state.cards if c.index in group and c.title)

    def decide_dialog(self, state: cw.DialogSnapshot) -> cw.DialogAction:
        self.mode = state.mode
        page, title = state.page, state.title
        self._last_trace = trace = ChoiceTrace(state.stage, title, self.display_name)
        if title in ("投资环境", "投资策略", "请选择投资策略"):
            return decide_investment(state, trace, environments=FIREFLY_ENVIRONMENT_SCORES,
                                     investments=FIREFLY_INVESTMENT_SCORES)

        board = self._view(state.board, state.worn_gear or None)
        observed = state.mentor_candidates or state.cards
        cards = [c for c in observed if c.index not in state.attempted_indices]
        trace.info.append("候选 " + items_text(
            dialog_card_text(c) + (f"/{c.supply_item}" if c.supply_item else "") + ("（已选）" if c.selected else "")
            for c in observed))
        trace.debug.extend(f"{dialog_card_text(c)}，排除：本轮已尝试" for c in observed if c.index in state.attempted_indices)

        def skip(reason):
            return trace.choose(cw.SkipDialogAction(), "离开" if state.can_skip else "停止点选", reason)

        def select(key, reason, *, reverse=False, exclude=None, learner=None):
            ranked = []
            for card in cards:
                rejected = exclude(card) if exclude else None
                if rejected:
                    trace.debug.append(f"{dialog_card_text(card)}，排除：{rejected}")
                    continue
                rank = key(card)
                trace.debug.append(f"{dialog_card_text(card)}，排序键={rank}")
                ranked.append((rank, card))
            if not ranked:
                return skip("没有符合条件的候选")
            _, best = (max if reverse else min)(ranked, key=lambda entry: entry[0])
            return trace.choose(cw.SelectDialogIndicesAction((best.index,), learner=learner),
                                dialog_card_text(best), reason)

        if page == Page.TEA:
            return decide_tea(state, trace)
        if page == Page.TREASURY and state.claim_point:
            return trace.choose(cw.ClickDialogPointAction(state.claim_point, "领取全部"), "领取全部", "已确认宝库领取按钮")
        if title == "补给阶段":
            return self._supply(state, board, cards, trace)
        if title == "遭遇节点":
            known = [c for c in cards if c.encounter_stars and c.encounter_stars > 0]
            if not any(c.encounter_stars == 1 for c in known):
                if len(known) != 2:
                    if any(encounter_rank(c) < 11 for c in cards):
                        return select(lambda c: (encounter_rank(c), _left(c)), "难度不全，按可见遭遇标题和位置选择")
                    return skip("难度不全且没有可用标题")
                if state.refresh_available and (state.refresh_remaining or 0) > 0:
                    trace.debug.extend(f"{dialog_card_text(c)}，难度={c.encounter_stars} 星" for c in known)
                    return trace.choose(cw.RefreshEncounterAction(state.stage, state.cards, state.refresh_remaining),
                                        "刷新遭遇", "两侧都不是一星，尚有刷新次数")
            return select(lambda c: (c.encounter_stars, _left(c)), "优先低星，同星取左侧",
                          exclude=lambda c: "未读到难度" if c not in known else None)
        if not cards:
            if state.fallback_point and title in ITEM_CHOICES and not state.consumable_item:
                return trace.choose(cw.ClickDialogPointAction(state.fallback_point, "详情上方的奖励"),
                                    str(state.fallback_point), "未读到名称，已核实奖励详情位置")
            return skip("没有读到可用候选")
        if page == Page.HALO_MENTOR:
            learner = state.learner or self.last_halo_holder
            field = _active_names(board) if board else set()
            active = [members for _, minimum, members in OPENING_BONDS
                      if learner and learner not in members and len(field & members) >= minimum]
            return select(lambda c: sum(c.title in members for members in active),
                          f"优先补足{learner or '学习者'}未拥有的已激活羁绊，同分按可见顺序", reverse=True, learner=learner)
        if page == Page.SVAROG_MODIFICATION:
            return select(lambda c: c.index, "只选已核实免费的改装",
                          exclude=lambda c: "收费或报价未知" if c.price != 0 else None)
        if page in (Page.GARDEN, Page.HACK):
            return select(_effect_priority, "按效果风险和增益顺序选择", exclude=lambda c: None if c.effect_text else "未读到效果")
        if page in (Page.DRAGON_CLEANSE, Page.DRAGON_BOND):
            return select(lambda c: c.index, "按当前可见顺序选择")
        if page in (Page.DANCE, Page.RANGER) or title in ("选择主角", "请选择主角"):
            sequence = (*_LINEUP.dancers, *_LINEUP.preferences) if page == Page.DANCE else (
                _LINEUP.preferences if page == Page.RANGER else _LINEUP.front)
            return select(lambda c: (_order(sequence, c.title), _left(c)), "按当前阵容角色顺位选择，同档取左侧",
                          exclude=lambda c: "已选中" if c.selected else None)
        if title in ("员工招募书", "员工聘用书", "专家邀请函") or "费聘用书" in title or "费招募书" in title:
            best = best_sustain(board) if board else None
            return select(lambda c: (
                c.title in SPECIAL, bool(best and c.title in FIREFLY_SUSTAIN and c.title != best.unit.name
                                         and sustain_priority(c.title) <= sustain_priority(best.unit.name)),
                _order(_LINEUP.preferences, c.title), c.title not in FIREFLY_SUSTAIN,
                state.pending_recruits.count(c.title), _left(c)), "按阵容、生存位和连续招募记录选择")
        if title == "星徽秘典":
            order = tuple(n for n in (*_LINEUP.emblems, *EMBLEM_PREFERENCES) if n != "连击星徽")
            return select(lambda c: (_order(order, c.title), _left(c)), "按击破阵容星徽顺位选择",
                          exclude=lambda c: None if c.title.endswith("星徽") else "未识别为星徽")
        if title in ITEM_CHOICES or state.consumable_item or state.box_source:
            if board and state.consumable_slot:
                target = state.consumable_slot
                worn = dict(state.worn_gear).get(target.point, ())
                return select(lambda c: equipment_score(board, EquipmentOption(target, Equipment(c.title), worn)),
                              "按使用道具的角色和已穿装备评分", reverse=True)
            order = ITEM_PRIORITIES
            stock = state.inventory_items
            if state.stage.startswith("2-") and not _has_survival(board, dict(state.worn_gear) or self.worn):
                missing = "光能电池" if "生命之花" in stock else "生命之花"
                order = (*SURVIVAL_GEAR, "轮滑鞋", missing, "生命之花", "和平手枪", "量产型装甲", *order)
            if (board and title in WEAPON_BOXES and "轮滑鞋" in stock and "以太钻头" not in stock
                    and "光速螺旋桨" not in stock and "反重力皮靴" in board.firefly_worn_goals
                    and "光速螺旋桨" not in board.firefly_worn_goals):
                order = ("光速螺旋桨", "以太钻头", *order)
            items = (*_LINEUP.preferences, *order, *SUPPLY_ITEMS)
            return select(lambda c: (_order(items, c.title.removesuffix("·特权")), c.title.endswith("·特权"), _left(c)),
                          "按阵容和当前装备缺口选择")
        ranked = []
        for c in cards:
            effect = c.title + c.effect_text
            if _costly(effect) or any(word in effect for word in INVESTMENT_RESTRICTIONS):
                trace.debug.append(f"{dialog_card_text(c)}，排除：含代价或限制，效果={effect}")
                continue
            score = _event_score(effect, board, state.stage)
            trace.debug.append(f"{dialog_card_text(c)}，效果={effect}，" + (f"评分={score}" if score else "排除：无收益"))
            if score:
                ranked.append((score, c))
        if not ranked:
            return skip("没有可安全选择的收益")
        score, card = max(ranked, key=lambda pair: pair[0])
        return trace.pick((card,), f"安全事件中评分最高（{score} 分）")

    def observe_inventory(self, inventory, worn_gear):
        self.inventory = tuple(inventory)
        self.worn = dict(worn_gear)
        # 继承意图只跟随仍在包中的实物，不能把同名新奖励算成上一次返装。
        stock = Counter(self.inventory)
        for name in tuple(self.inherited):
            self.inherited[name] &= stock
            stock -= self.inherited[name]
            if not self.inherited[name]:
                del self.inherited[name]

    def record_equipment_progress(self, receipt):
        self._node(receipt.stage)
        self.last_equipment = receipt
        self.equip_layout = None
        if isinstance(receipt.action, cw.DisassembleAction):
            owner = receipt.action.slot.unit.name
            self.disassembled.add(owner)
            if receipt.action.same_owner_refit:
                self.refitting.add(owner)
        # 只记净变化。返料不扣，替代产物不记成配方目标。
        self.inventory = tuple((Counter(self.inventory) - Counter(receipt.consumed) + Counter(receipt.gained)).elements())

    def record_equipment_reward(self, items):
        # 选装和武装箱可能已通知同一笔实物净增。库存只按实物回执和完整观察更新。
        self.last_equipment_reward = tuple(items)
        self.equip_layout = None

    def record_loadout_sync(self, slot):
        self.worn.pop(slot.point, None)
        self.equip_layout = None

    def record_reforge(self, item):
        self.equip_layout = None

    def record_consumable(self, action):
        if action.item not in PROJECTORS:
            self.consumed.add(action.item)
        self.equip_layout = None

    def record_sale(self, name, successor, gear):
        self.supply_for_sale.discard(name)
        self.sold_transition.add(name)
        self.equip_layout = None
        if successor and gear:
            self.record_disassembly(successor, gear)

    def record_disassembly(self, successor, items):
        self.inherited.setdefault(successor, Counter()).update(items)

    def is_inherited_equipment(self, name, item):
        return self.inherited.get(name, {}).get(item, 0) > 0

    def record_equipped(self, name, item):
        if self.is_inherited_equipment(name, item):
            self.inherited[name][item] -= 1
            if not self.inherited[name].total():
                del self.inherited[name]

    def record_emblem_conflict(self, name, item):
        self.emblems.conflicts.add((EMBLEM_WEARER_ALIASES.get(name, name), item))

    def record_emblem_receipt(self, receipt: cw.EmblemReceipt):
        if receipt.result in (cw.EmblemResult.REFUSED, cw.EmblemResult.UNCHANGED):
            self.emblems.exclude(receipt.stage, receipt.target, receipt.item, EmblemReceipt[receipt.result.name])
        # APPLIED 由穿戴与库存回执入账。UNKNOWN 由调度停止，不登记排除。

    def should_read_equipment(self, slot, inventory):
        return bool(slot.unit and not slot.blocked and slot.unit.name not in SPECIAL
                    and (inventory or slot.unit.name in _LINEUP.preferences or slot.unit.name in FIREFLY_SUSTAIN))

    def check_disassembly(self, inventory):
        return True

    @property
    def acquired_basic_counts(self):
        return ()

    def equipment_restrictions(self):
        return {f"{name}·{item}": "本局已拒绝" for name, item in self.emblems.conflicts} | {
            f"{name}·{item}": "本节点未生效" for stage, name, item in self.emblems.failed if stage == self.stage}

    def decide_inventory_equip(self, state: cw.InventoryEquipSnapshot) -> cw.InventoryEquipAction:
        self._node(state.stage)
        self.mode = state.mode
        self.observe_inventory(state.inventory, state.worn_gear)
        return _FireflyGear(self, self._view(state.board), state).choose()


def _left(card):
    return card.point[0] if card.point else card.index


def _order(sequence, name):
    return sequence.index(name) if name in sequence else len(sequence)


def _effect_priority(card):
    effect = card.effect_text
    priorities = ("降低敌人属性", "初始能量提升", "免费刷新", "行动提前", "幸运一击率提升",
                  "幸运一击伤害提升", *SAFE_BENEFITS, "获得更多", "获得额外")
    risky = any(risk in effect for risk in EVENT_RISKS) or bool(re.search(
        r"(?:敌人|敌方(?:小队|全体|目标)?)(?:获得|提高|提升|增加)", effect))
    boost = re.search(r"我方(?:小队|全体|前台|后台)[^，。！？]{1,20}(?:提升|提高|增加)\d", effect)
    score = next((i for i, word in enumerate(priorities) if word in effect), len(priorities) + int(not boost))
    return risky, score, _left(card)


def _costly(text):
    text = text.replace("消耗品", "").replace("未损失小队生命值", "")
    text = re.sub(r"敌人难度降低(?=[1-9])", "", text)
    return any(word in text for word in EVENT_RISKS)


def _event_score(effect, board, stage):
    pressure = board is not None and board.hp is not None and board.hp <= 65
    score = sum(word in effect for word in SAFE_BENEFITS)
    if re.search(r"敌人难度降低[1-9]", effect):
        score += 13 + 4 * pressure
    if re.search(r"我方(?:小队|全体|角色|队友)[^。]{0,25}(?:恢复|回复|获得)[^。]{0,22}能量", effect):
        score += 8
    if "前台1号位" in effect and any(word in effect for word in ("伤害", "生命", "强度")):
        score += 5
    if re.search(r"回复\d+点?小队生命值", effect) and "最终首领战结束时" not in effect:
        score += 12 if pressure else 6
    if re.search(r"战斗开始\d+行动值后", effect):
        score -= 7 if stage.startswith("3-") else 3
    score += 14 * any(word in effect for word in ("好运来", "轮滑鞋", "反重力皮靴"))
    score += 8 * any(word in effect for word in ("武装箱", "2费角色", "击破星徽", "击破效率", "削韧"))
    score += 5 * any(word in effect for word in ("击破星徽", "免费刷新", "初始能量", "小小巨人星徽"))
    score += 4 * any(word in effect for word in ("武装箱", "进阶装备", "立刻获得", "立即获得"))
    score += 2 * any(word in effect for word in ("伤害增幅", "恢复能量", "速度增幅提高"))
    score += 3 * bool(re.search(r"我方(?:小队|全体|角色|队友)(?:均|额外|立即|将)?(?:恢复|回复|获得)[^，。！？；]{0,20}能量", effect))
    score += bool(re.search(r"获得(?:\d+|[一二两三四五六七八九十]+)(个|件|金币)", effect))
    return score + 3 * any(name in effect for name in _LINEUP.preferences)


def _has_survival(board, worn):
    return bool(board and any(survival_recipient(board, s, n) for s in board.field if not s.blocked
                              for n in worn.get(s.point, ())))


class _FireflyGear:
    """一次背包或棋盘快照的配装计划。每次只返回一个能核实来源的动作。"""

    def __init__(self, policy, board, state):
        self.policy = policy
        self.state = state
        self.worn = dict(state.worn_gear)
        self.cells = {c.point: c for c in state.inventory_cells if c.occupied and c.point is not None}
        self.bag = tuple((p, c.item) for p, c in self.cells.items())
        self.stock = Counter(n for _, n in self.bag)
        self.charges = (state.wrench_charges or 0) if state.disassembly_tool_ready else 0
        self.core = _field_slot(board, board.core)
        if self.core and self.core.zone != "front":
            self.core = None
        self.snow = _field_slot(board, "雪衣")
        self.final = board.stage == board.final_node
        self.survival = _has_survival(board, self.worn)
        self.recipients = tuple(s for s in board.field if s.unit and s.unit.stars and not s.blocked
                                and s.unit.name not in SPECIAL and s.unit.equipment in (0, 1, 2))
        due = (not _first_plane(board) or sum(self.stock[n] for n in cw.BASIC) >= 4
               or any(self.stock[n] for n in SURVIVAL_GEAR))
        self.reclaim_only = (not due and not firefly_sustain_optional(board.stage) and self.charges >= 2
                             and any(s.unit.name in board.sustain for s in self.recipients)
                             and any(s.zone == "bench" and not s.blocked and s.unit and s.unit.name in board.sustain
                                     and s.unit.removable_equipment for s in board.slots))
        self.board = replace(board, needs_survival_gear=not self.survival and (due or self.reclaim_only))
        self.goals = available_firefly_goals(self.bag)
        self.keep_storm = board.xueyi_storm_count < 2 and any(
            s.unit and s.unit.name == "雪衣" and not s.blocked for s in board.slots)
        if self.keep_storm:
            self.goals.discard(XUEYI_STORM)
        self.temporary = any(n not in FIREFLY_CORE_GEAR for n in self.gear(self.core))
        self.spare_skates = None
        if (board.firefly_core_gear_ready and not self.final and self.core and
                (self.core.unit.equipment == 2 or self.temporary and self.charges)):
            self.spare_skates = max(0, self.stock["轮滑鞋"] - 2)

    def gear(self, slot):
        if slot and slot.unit and slot.unit.equipment and len(self.worn.get(slot.point, ())) == slot.unit.equipment:
            return self.worn[slot.point]
        return ()

    def _spare(self, point, item):
        if item is None:
            return self.cells[point].advanced
        return not item.endswith("星徽") and item not in (
            *cw.BASIC, *DIAMOND_MATERIALS, *SURVIVAL_GEAR, "随便骰子", "财富宝钻", "信心注入器", "行星钻地弹", HACKER_CHIP)

    def _keep_wrench(self):
        if not self.core:
            return False
        return (self.core.unit.equipment == 3 and bool(available_firefly_goals(self.bag))
                or not self.final and (self.temporary or self.core in self.recipients and any(
                    n not in FIREFLY_GOAL_GEAR and self._spare(p, n) for p, n in self.bag)))

    def _remove(self, source, target, purpose, minimum=1):
        unit = source.unit
        worn = self.gear(source)
        if (self.charges < minimum or not unit.removable_equipment or not unit.stars or not worn
                or not all(worn) or unit.name in self.policy.disassembled
                or source.point in getattr(self.state, "deferred_disassembly", ())
                or f"已拆装:{unit.name}" in getattr(self.state, "deferred_ops", ())):
            return None
        retained = ("翻飞之币",) if unit.name == "赛飞儿" else ()
        if Counter(retained) - Counter(worn):
            return None
        return cw.DisassembleAction(source, target, target.unit.name if target else None, purpose == "refit",
                                    worn, purpose, retained, minimum)

    def upgrade(self):
        for source in self.board.field:
            if not source.unit or not source.unit.removable_equipment:
                continue
            target = stronger_bench_copy(self.board, source, preserve_gear=False)
            if target and target.unit.equipment < source.unit.equipment:
                minimum = 1 + int(source != self.core and self._keep_wrench())
                if action := self._remove(source, target, "upgrade", minimum):
                    return action

    def _craft(self, name, pair):
        a, b = pair
        action = cw.CraftEquipmentAction((a[1], b[1]), name, (a[0], b[0]),
                                         allow_reverse_once=True, substitute="垃圾袋")
        if a[0] != b[0] and action.key not in self.state.unavailable_actions:
            return action

    def _equip(self, slot, name, *, origin=None, last=False, directed=True):
        worn = self.gear(slot)
        if not slot or not slot.unit.stars or slot.unit.equipment not in (0, 1, 2, 3):
            return None
        if name != HACKER_CHIP and len(worn) != slot.unit.equipment:
            return None
        if name != HACKER_CHIP and slot not in self.recipients:
            return None
        if name in DIAMOND_MATERIALS or (name in cw.BASIC and not last and (not self.final or worn)):
            return None
        if self.board.needs_survival_gear and not last and (
                name in SURVIVAL_PARTS or name in SURVIVAL_GEAR and not survival_recipient(self.board, slot, name)):
            return None
        if slot != self.core:
            if (not self.board.firefly_core_gear_ready and reserved_for_firefly(Equipment(name))
                    or uses_second_boot_material(Equipment(name), self.spare_skates)):
                return None
            if name == XUEYI_STORM and self.keep_storm and slot != self.snow:
                return None
        if name == "财富宝钻" and (slot == self.core or slot.unit.name not in FIREFLY_BREAK):
            return None
        if name == "随便骰子" and worn or name == "蓄能帆" and name in worn:
            return None
        emblem = bool(name and name.endswith("星徽"))
        if emblem and (slot == self.core or not self.policy.emblems.eligible(self.board.stage, slot, name, worn)):
            return None
        if origin is None:
            origin = next((p for p, n in self.bag if n == name), None)
        if origin is None or name is None and not self.cells[origin].comparable:
            return None
        mode = {HACKER_CHIP: cw.EquipAcceptance.CHIP, "随便骰子": cw.EquipAcceptance.DICE,
                None: cw.EquipAcceptance.UNKNOWN_ITEM}.get(name)
        if last:
            mode = cw.EquipAcceptance.LAST_BASIC
        action = cw.EquipInventoryItemAction(
            slot, name or "", origin, mode, worn, same_owner_refit=slot.unit.name in self.policy.refitting,
            allow_retry_once=directed and not mode and not emblem and self.stock[name] == 1,
            emblem=emblem, active_bond="击破" if name == "击破星徽" else None)
        if action.key not in self.state.unavailable_actions:
            return action

    def _core(self):
        slot = self.core
        worn = self.gear(slot)
        if not slot or len(worn) != slot.unit.equipment:
            return None
        goals = self.goals.copy()
        if len(worn) == 3:
            if not self.board.firefly_core_gear_ready:
                goals.discard("星航履")
            if firefly_refit_improves(worn, goals, temporary=self.temporary):
                return self._remove(slot, slot, "refit")
            return None
        useful = [n for n in goals if firefly_gear_quality((*worn, n)) > firefly_gear_quality(worn)
                  and not (n == "杀红眼" and not self.charges)
                  and not (n == "反重力皮靴" and n in worn and len(worn) == 2 and "光速螺旋桨" not in worn)]
        if useful:
            goal = max(useful, key=lambda n: firefly_gear_quality((*worn, n)))
            if self.stock[goal]:
                return self._equip(slot, goal)
            for a, b in combinations(self.bag, 2):
                if RECIPES.get(frozenset((a[1], b[1]))) == goal:
                    return self._craft(goal, (a, b))
        if not self.charges:
            return None
        pair = spare_drill_pair(self.bag, worn, reserve_grenade=not _first_plane(self.board) and not self.survival)
        if pair and not self.stock["虫洞掘进钻头"]:
            return self._craft("虫洞掘进钻头", pair)
        choices = []
        for p, n in self.bag:
            if (not self._spare(p, n) or not self.final and n in (None, "垃圾袋")
                    or n == XUEYI_STORM and self.keep_storm or n == XUEYI_SAW and self.snow
                    or len(worn) == 2 and any(firefly_gear_quality((*worn, g)) > firefly_gear_quality((*worn, n))
                                              for g in goals)):
                continue
            score = self._score(slot, n) if n else -len(worn)
            if not score and (n == "天基轨道炮" or n == XUEYI_SAW and not self.final):
                continue
            if action := self._equip(slot, n, origin=p, directed=False):
                choices.append(((bool(n), score), action))
        return _top_action(choices)

    def sale_donor(self):
        # 扳手不足时只允许已组成四人阵容的候补移交。出售仍走备战的原格与返装校验。
        if {"流萤", "雪衣", "大丽花", "忘归人"} <= _active_names(self.board):
            return self._snow(sale_only=True)

    def _snow(self, *, sale_only=False):
        snow, board = self.snow, self.board
        worn = self.gear(snow)
        if not snow or len(worn) != snow.unit.equipment:
            return None
        missing = Counter((XUEYI_STORM, XUEYI_STORM, XUEYI_SAW)) - Counter(worn)
        if snow.zone != "front":
            missing.pop(XUEYI_SAW, None)
        if not missing:
            return None
        full = len(worn) == 3
        reserve = int(not board.firefly_full_set and self.core is not None and self.core.unit.equipment == 3)
        minimum = reserve + 1 + int(full)
        if sale_only and (self.charges >= minimum or full and not self.state.disassembly_tool_ready):
            return None
        items = xueyi_handoff_items(board, snow, worn, self.stock)
        for n in items:
            if n in missing:
                if sale_only:
                    return None
                if full:
                    return self._remove(snow, snow, "refit", 1 + reserve)
                return self._equip(snow, n)
        donors = []
        for donor in board.slots:
            names = self.gear(donor)
            if (not donor.unit or donor.blocked or not names or not all(names) or not donor.unit.removable_equipment
                    or donor.unit.name in self.policy.disassembled
                    or donor.unit.name not in FIREFLY_BREAK - {board.core, "雪衣"}
                    or donor.zone == "bench" and donor.unit.name not in XUEYI_REPLACEMENTS):
                continue
            matches = Counter(names) & missing
            extras = donor.zone == "bench" and xueyi_handoff_items(board, snow, worn, names)
            if matches or extras and not full:
                if donor.zone == "bench" or self.charges >= minimum:
                    donors.append(((bool(matches), donor.zone == "bench", matches.total(),
                                    matches[XUEYI_STORM], -donor.index), donor))
        if sale_only:
            return _top_action(donors)
        if donors:
            return self._remove(_top_action(donors), snow, "transfer", minimum)
        if items and not full:
            return self._equip(snow, items[0])
        if XUEYI_STORM not in worn and XUEYI_STORM in self.gear(self.core):
            return self._remove(self.core, snow, "transfer")

    def _score(self, slot, item):
        return equipment_score(self.board, EquipmentOption(slot, Equipment(item), self.gear(slot)))

    def _survival(self):
        board = self.board
        if not board.needs_survival_gear:
            return None
        if any(self.stock[n] for n in SURVIVAL_GEAR):
            return _top_action([((self._score(s, n), -s.unit.equipment), action)
                                for s in self.recipients for _, n in self.bag if n in SURVIVAL_GEAR
                                and survival_recipient(board, s, n) and (action := self._equip(s, n))])
        if not self.reclaim_only and (plan := survival_recipe(self.bag, board, self.recipients)):
            return self._craft(plan[0], plan[1:])
        choices = []
        for donor in board.slots:
            worn = self.gear(donor)
            if (donor.zone != "bench" or donor.blocked or not worn or donor.unit.has_halo
                    or donor.unit.name not in board.sustain or donor not in surplus_sustain_bench(board)
                    and any(n not in SURVIVAL_GEAR for n in worn)):
                continue
            for s in self.recipients:
                rank = min((SURVIVAL_GEAR.index(n) for n in worn if survival_recipient(board, s, n)), default=None)
                if rank is not None and (action := self._remove(donor, s, "transfer", 2)):
                    choices.append(((-rank, s.unit.name in board.sustain, -donor.index, -s.index), action))
        return _top_action(choices)

    def _break_emblem(self):
        count = dict(self.state.active_bonds).get("击破")
        if self.stock["击破星徽"] and count in (1, 3, 5, 7):
            order = ("寒鸦", "花火", "风堇", "白露")
            for s in sorted(self.recipients, key=lambda s: (_order(order, s.unit.name), s.unit.equipment)):
                if action := self._equip(s, "击破星徽"):
                    return action

    def _allies(self):
        board = self.board
        if self.stock[HACKER_CHIP] and (holder := hacker_chip_holder(board)):
            if action := self._equip(holder, HACKER_CHIP):
                return action
        spare = ally_inventory(self.bag, board)
        recipes = [(n, None) for _, n in spare if n and n not in (
            *cw.BASIC, *DIAMOND_MATERIALS, HACKER_CHIP, "击破星徽")]
        finished = {n for n, _ in recipes}
        protection = {"很硬的甲", "痛觉阻断芯片"}
        armor = (not _first_plane(board) and not self.final and board.firefly_core_gear_ready and self.survival
                 and any(s.zone == "front" and s.unit and s.unit.name == "波提欧" for s in board.field)
                 and not any(protection.intersection(self.gear(s)) for s in board.field))
        for a, b in combinations(spare, 2):
            parts = frozenset((a[1], b[1]))
            n = RECIPES.get(parts)
            if (not n or n in finished or n == "天基轨道炮" and not (one_loss_from_exit(board) or self.final)
                    or armor and "量产型装甲" in parts and n not in protection
                    or n == "行星钻地弹" and any(n in self.gear(s) for s in board.field)
                    or n in ("杀红眼", "斩首行动") and board.needs_survival_gear):
                continue
            recipes.append((n, (a, b)))
        moves = deployment(board) if recipes else ()
        if moves and _first_plane(board) and not self.policy.formation_deferred:
            return None
        leaving = {s.point for s, t in moves if t.zone == "bench"}
        temporary = (self.charges and self.core in self.recipients and not (
            board.firefly_core_gear_ready and not board.firefly_full_set and "反重力皮靴" in self.goals))
        choices = []
        for s in self.recipients:
            if s.point in leaving or s == self.core and not temporary:
                continue
            for n, pair in recipes:
                if (s == self.core and n not in (XUEYI_SAW, KINETIC_SWORD)
                        or n == XUEYI_SAW and temporary and s != self.core
                        or n in SURVIVAL_GEAR and not survival_recipient(board, s, n)
                        or n == XUEYI_STORM and self.keep_storm and s != self.snow):
                    continue
                score = self._score(s, n)
                if score < 48 and (score <= 0 or pair and n != "随便骰子"):
                    continue
                action = self._craft(n, pair) if pair else self._equip(s, n)
                if action:
                    choices.append(((n == XUEYI_STORM and s == self.snow, score, s == self.snow,
                                     s.unit.name in FIREFLY_BREAK, not pair, -s.unit.equipment), action))
        return _top_action(choices)

    def _reforge(self):
        board, state = self.board, self.state
        if (not state.furnace or _first_plane(board) and not self.policy.formation_deferred and deployment(board)
                or self.core and self.core.unit.equipment != len(self.gear(self.core))):
            return None
        worn = self.gear(self.core)
        goals = Counter(worn) + self.stock
        replaceable = len(worn) == 2 or len(worn) == 3 and self.temporary and self.charges
        second = board.firefly_core_gear_ready and not board.firefly_full_set and not self.final
        target = 2 if replaceable and board.firefly_core_gear_ready and not self.final else 1
        needed = 2 * max(0, target - goals["反重力皮靴"]) + (not goals["光速螺旋桨"])
        drill = bool(not goals["光速螺旋桨"] and goals["轮滑鞋"] and not goals["以太钻头"])
        if not drill and not board.firefly_full_set and needed <= goals["轮滑鞋"]:
            return None
        candidate = surplus_for_reforge(self.bag, needs_survival=not self.survival, seek_drill=drill,
                                        seek_second_boot=second)
        if candidate:
            point, name = candidate
            action = cw.ReforgeItemAction(name, min_charges=1, source_cell=point, furnace=state.furnace,
                                          allow_icon_only=True)
            if action.key not in state.unavailable_actions:
                return action

    def _reclaim(self):
        board = self.board
        if not self.charges:
            return None
        holders = [s for s in retired_gear_holders(board) if s not in retired_firefly_carries(board)]
        if self.charges == float("inf") and _active_names(board) & board.sustain:
            holders.extend(s for s in board.slots if s.zone == "bench" and not s.blocked and s.unit
                           and s.unit.name in board.sustain and s.unit.name not in _LINEUP.preferences
                           and s.unit.stars == 1 and not s.unit.has_halo and s.unit.removable_equipment)
        if self.recipients and (self.final or self.charges >= 2 or self.core in self.recipients):
            for s in holders:
                if action := self._remove(s, None, "reclaim", 1 + int(self._keep_wrench())):
                    return action

    def _last_material(self):
        board = self.board
        basics = [n for _, n in self.bag if n in cw.BASIC]
        if (len(basics) != 1 or not board.firefly_full_set or self.final or not board.stage.startswith("3-")
                or board.stage in self.policy.reward_nodes or not one_loss_from_exit(board)):
            return None
        n = basics[0]
        energy = ("雪衣", "寒鸦", "翡翠", "花火", "忘归人", "藿藿", "大丽花", "白露")
        choices = []
        for s in self.recipients:
            if s in (self.core, self.snow) or n == "光能电池" and s.unit.name not in energy:
                continue
            score = -energy.index(s.unit.name) if n == "光能电池" else equipment_score(
                board, EquipmentOption(s, Equipment(n), ()))
            if action := self._equip(s, n, last=True):
                choices.append(((score, -s.unit.equipment), action))
        return _top_action(choices)

    def _leftovers(self, *, wealth_only=False):
        choices = []
        for s in self.recipients:
            for p, n in self.bag:
                if (n in (HACKER_CHIP, "击破星徽") or wealth_only and n != "财富宝钻"
                        or not n and not self.board.firefly_core_gear_ready and not self.cells[p].advanced):
                    continue
                last = n in cw.BASIC and sum(self.stock[k] for k in cw.BASIC) == 1
                if action := self._equip(s, n, origin=p, last=last, directed=False):
                    score = self._score(s, n) if n else -s.unit.equipment
                    if not score and n == "天基轨道炮":
                        continue
                    choices.append(((bool(n), score, -s.unit.equipment), action))
        return _top_action(choices)

    def choose(self):
        if self.state.before_battle:
            return self._last_material() or cw.SkipEquipAction()
        return (self._core() or self._snow() or self._survival() or self._break_emblem() or self._allies()
                or self._reforge() or self._leftovers(wealth_only=True) or self._reclaim()
                or (self.final and self._leftovers()) or cw.SkipEquipAction())


def _top_action(choices):
    return max(choices, key=lambda pair: pair[0], default=(None, None))[1]


RUNNER = FireflyRunner
AUTONOMOUS_STRATEGY = FireflyAutonomousStrategy
