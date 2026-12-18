"""连击大黑塔的独立备战、商店、装备和事件决策。"""

from collections import Counter
from dataclasses import replace
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations, count
import random
import re
from typing import NamedTuple, TypeVar

from tasks.weekly.currency_wars_s2_card_catalog import resolve_environment, resolve_investment, resolve_halo
from tasks.weekly.currency_wars_strategies._workflow import (
    AUTONOMOUS_DIALOGS, MAX_AUTONOMOUS_STEPS, CurrencyWarsUnavailable, StrategyRunner, log,
)
from tasks.weekly.currency_wars_driver import (
    BACK_LEAD, BASIC, BLUE_DIAMOND, COMBO_EMBLEM, FLEET_EMBLEM, FOLLOW_UP_EMBLEM, FORTUNE_TOKEN, INTEREST_CAP,
    NON_CHARACTERS, NON_COMBAT_ADVANCE, PRIVILEGE_CARD, PROJECTORS,
    RED_DIAMOND, S2_EMBLEM_RECIPES, S2_EMPLOYEE_ALIASES, S2_RECIPES, SPECIAL,
    AdvanceBoardAction, Board, BuyExpAction, BuyShopOfferAction, CraftEquipmentAction,
    ClickDialogPointAction, CloseShopAction, CollectRewardsAction, DecisionTrace, DialogAction, DialogCard,
    DialogSnapshot, DisassembleAction, EnterHaloAction, EquipInventoryItemAction,
    HaloOptionAction, HaloOptionCard, HaloSnapshot, HaloTargetAction, HaloTargetSnapshot,
    InventoryEquipAction, InventoryEquipSnapshot, Lineup,
    Move, MoveUnitAction, Offer, OpenShopAction, OverflowAbortAction, OverflowAction,
    OverflowBuyExpAction, OverflowMoveAction, OverflowSellAction, OverflowSnapshot, Page, Point,
    PrepAction, PrepSnapshot, ReforgeItemAction, RefreshDialogAction, RefreshHaloAction, RefreshShopAction, RunEquipAction,
    SelectDialogIndicesAction, SelectHaloOptionAction, SelectHaloTargetAction, SellUnitAction,
    ShopAction, ShopSnapshot, SkipDialogAction, SkipEquipAction, SkipHaloAction, Slot, Unit, Zone,
    UseConsumableAction, base_equipment_name, basic_equipment_counts,
)


DISPLAY_NAME = "连击大黑塔"
ORDER = 35
HIGH_HERTA = "s2_herta_high"
CORE = "大黑塔"
OPENING_FRONT = (CORE, "花火", "星期日", BACK_LEAD)
FINAL_FRONT = (CORE, "花火", "雪衣", "知更鸟")
FINAL_BACK = (BACK_LEAD, "白露", "寒鸦", "千冶·刃", "缇宝", "星期日")
STAR_TARGETS = {name: 3 if name == CORE else 2 for name in (*FINAL_FRONT, *FINAL_BACK)}
LEVEL_NINE_REQUIRED = frozenset(("千冶·刃", "寒鸦"))
AOE_CHAIN = ("千冶·刃", "赛飞儿", "瓦尔特")
SUSTAIN_ORDER = ("白露", "风堇")
RETAINED_RESERVES = AOE_CHAIN[1:]
FRONT_ONLY = frozenset(FINAL_FRONT)
BACK_ONLY = frozenset(("白露", "寒鸦", "赛飞儿"))
FRONT_FILL = ("缇宝", "星期日", BACK_LEAD, "瓦尔特", "千冶·刃")
ROSTER_FILL = ("雪衣", "缇宝", "知更鸟", "寒鸦", *RETAINED_RESERVES)
PREDECESSORS = {name: AOE_CHAIN[:i] for i, name in enumerate(AOE_CHAIN) if i}
BOSS_SLOTS = ((CORE,), ("花火",), (BACK_LEAD,), ("星期日",), AOE_CHAIN, ("白露",))
OPENING_RESERVE = 4
LOSS_SEARCH_RESERVE = 10
CORE_REVIEW_LIMIT = 3
RESTRICTED_STAGES = frozenset(("1-8", "2-6", "3-6"))
# 仅确认超频时应用压缩节点。键为购买整级经验后的目标等级。
LEVEL_STAGES = {
    "3-7": {6: (1, 9), 7: (2, 4), 8: (2, 7), 9: (3, 4)},
    "3-5": {6: (1, 6), 7: (2, 2), 8: (2, 5), 9: (3, 2)},
}
HERTA_COSTS = {
    CORE: 2, "花火": 2, "知更鸟": 2, BACK_LEAD: 1, "星期日": 2, "白露": 2, "寒鸦": 4,
    "风堇": 4, "缇宝": 4, "千冶·刃": 4, "雪衣": 5, "瓦尔特": 1, "赛飞儿": 3,
    "那刻夏": 1, "长夜月": 1, "万敌": 2, "海瑟音": 2, "阿格莱雅": 5,
    "景元": 1, "镜流": 3, "刃": 4, "丹恒·饮月": 5,
    "黑天鹅": 1, "桂乃芬": 1, "娜塔莎": 2, "椒丘": 3, "希露瓦": 4, "卡芙卡": 5,
    "灵砂": 1, "云璃": 2, "飞霄": 3, "三月七": 1, "开拓者": 3, "姬子": 4,
}
DOT = frozenset(("黑天鹅", "桂乃芬", "娜塔莎", "海瑟音", "椒丘", "希露瓦", "卡芙卡"))
MONSTER_GARDEN = frozenset(("那刻夏", "长夜月", "万敌", "海瑟音", "赛飞儿", "风堇", "阿格莱雅"))
QUINTET = frozenset(("景元", "白露", "镜流", "刃", "丹恒·饮月"))
FLEET = frozenset(("桂乃芬", "灵砂", "云璃", "椒丘", "飞霄", "寒鸦", "雪衣"))
EXPRESS = frozenset(("瓦尔特", "三月七", "星期日", "开拓者", "姬子", "丹恒·饮月"))
SUSTAINS = frozenset((*SUSTAIN_ORDER, "灵砂", "真珠", "娜塔莎", "罗刹", "符玄", "藿藿", "砂金"))
GEAR_SUSTAINS = (*SUSTAIN_ORDER, "丹恒·腾荒", *sorted(SUSTAINS - set(SUSTAIN_ORDER)))
AOE_ORDER = (CORE, *AOE_CHAIN, "翡翠")
AOE = frozenset(AOE_ORDER)
COMBO_ORDER = ("寒鸦", BACK_LEAD, "白露", "星期日")
COMBO = frozenset((*COMBO_ORDER, "那刻夏", "镜流", "阿格莱雅"))
FORMATION_AOE = frozenset((CORE, *AOE_CHAIN))
FORMATION_COMBO = frozenset(COMBO_ORDER)
TRANSITION = DOT | MONSTER_GARDEN | QUINTET | FLEET | EXPRESS | SUSTAINS
EARLY_STAGES = ("1-1", "1-2")
PURCHASE_ONLY = (STAR_TARGETS.keys() | PREDECESSORS.keys()) - TRANSITION
# 每个羁绊只取达到的最高分值，未列出更高档时沿用上一档。
TRANSITION_RULES = {
    "持续伤害": (DOT, {3: 3, 5: 5}),
    "奇兽花园": (MONSTER_GARDEN, {3: 2}),
    "云上五骁": (QUINTET, {2: 2, 3: 4, 4: 7}),
    "仙舟舰队": (FLEET, {2: 1, 4: 2}),
    "开拓银轨": (EXPRESS, {2: 1}),
}
TRANSITION_BONDS = tuple(TRANSITION_RULES.values())
# 满席时先卖低档，跨羁绊取最高档。保留顺序与羁绊得分、购买顺序相互独立。
TRANSITION_KEEP = {name: rank for rank, members in enumerate(
    (EXPRESS, FLEET, MONSTER_GARDEN, QUINTET, DOT), 1) for name in members}
TRANSITION_TAGS = tuple(members for members, _ in TRANSITION_BONDS) + (SUSTAINS, AOE, COMBO)
LINEUP_CANDIDATES = STAR_TARGETS.keys() | PREDECESSORS.keys() | AOE | COMBO
TRANSITION_DEPLOYABLE = TRANSITION | (LINEUP_CANDIDATES - PURCHASE_ONLY)
ROLE_GOALS = ((SUSTAINS, SUSTAIN_ORDER, 1), (AOE, AOE_ORDER, 2), (COMBO, COMBO_ORDER, 2))
OPENING_ROLE_GOALS = ((SUSTAINS, (*SUSTAIN_ORDER, "灵砂"), 1), *ROLE_GOALS[1:])
OUTPUTS = AOE | {"那刻夏", "波提欧", "火花", "流萤", "希露瓦", "飞霄", "黑天鹅", "卡芙卡", "云璃"}
HERTA_LINEUP = Lineup(
    (CORE,), FINAL_FRONT, FINAL_BACK, tuple(STAR_TARGETS.items()), frozenset(),
    dot=DOT, dancers=(CORE, "花火", "知更鸟", "星期日"),
    guide_front=frozenset(FRONT_FILL), dragon_bond="连击",
)
DIALOG_PREFERENCES = (CORE, "花火", "知更鸟", "雪衣", BACK_LEAD, "千冶·刃", "白露", "寒鸦",
                      "星期日", "缇宝", *RETAINED_RESERVES)
HALO_FRONT = (CORE, "花火", "雪衣", "知更鸟", "缇宝", "星期日")
BOSS_STAGES = {"normal": ("1-9", "2-7", "3-7"), "overclock": ("1-6", "2-5", "3-5")}
ZONE_NAMES = {"front": "前台", "back": "后台", "bench": "备战席"}
ActionT = TypeVar("ActionT")


class _Decision:
    def __init__(self, stage: str, section: str) -> None:
        self.prefix = f"{stage} [连击大黑塔·{section}]"
        self.info: list[str] = []
        self.debug: list[str] = []

    def choose(self, action: ActionT, choice: str, reason: str) -> ActionT:
        self.info.append(f"选择 {choice}，理由：{reason}")
        return action

    def pick(self, chosen: tuple[DialogCard, ...], reason: str) -> SelectDialogIndicesAction:
        return self.choose(SelectDialogIndicesAction(tuple(c.index for c in chosen)),
                           _items(map(_dialog_card_text, chosen)) if chosen else "暂不点选", reason)

    def freeze(self) -> DecisionTrace:
        return DecisionTrace(
            tuple(f"{self.prefix} {line}" for line in self.info),
            tuple(f"{self.prefix} {line}" for line in self.debug),
        )


def _items(values) -> str:
    return "、".join(map(str, values)) or "无"


def _known(value) -> str:
    return str(value) if value is not None else "未识别"


def _seat(slot: Slot) -> str:
    return f"{ZONE_NAMES[slot.zone]}{slot.index + 1}"


def _slot_text(slot: Slot) -> str:
    name = slot.unit.name if slot.unit else "未识别角色" if slot.occupied else "空位"
    return f"{_seat(slot)} {name}"


def _roster_text(slots, *, worn_gear: dict[Point, tuple[str, ...]] | None = None) -> str:
    def star_text(unit):
        if unit.local_stars is not None:
            return f"{unit.local_stars}★仅调位"
        return f"{unit.stars}★" if unit.stars is not None else "星级未识别"

    def equipment_text(slot):
        quantity = slot.unit.equipment
        if worn_gear is None:
            return _known(quantity)
        if (worn := _known_worn(slot, worn_gear)) is not None:
            return _items(worn)
        return "未识别" if quantity is None else f"{quantity} 件，名称未识别"

    return _items(
        f"{_slot_text(s)}（{star_text(s.unit)}，装备 {equipment_text(s)}，"
        f"光环{'有' if s.unit.has_halo else '无'}{'，已锁定' if s.blocked else ''}）"
        if s.unit else f"{_slot_text(s)}{'（已锁定）' if s.blocked else ''}"
        for s in slots
    )


def _plan_text(moves: tuple[Move, ...]) -> str:
    return "；".join(f"{_slot_text(source)} → {_seat(target)}" for source, target in moves)


def _move_reason(moves: tuple[Move, ...], upgrade: bool) -> str:
    source, target = moves[-1]
    if upgrade:
        return "两步保底换阵（hold_step），同名高星替换"
    if _name(source.unit.name) == CORE and target.zone == "front" and target.index == 0:
        return f"{'两步保底换阵（hold_step），' if len(moves) == 2 else ''}大黑塔锁定前台1号位"
    if source.unit.name == BACK_LEAD and source.zone != "bench":
        return f"{'两步保底换阵（hold_step），' if len(moves) == 2 else ''}按阵容顺位，刻律德菈前后排切换"
    if len(moves) == 2:
        return "两步保底换阵（hold_step），上位替下位并保留在场羁绊底线"
    return "空位补阵" if source.zone == "bench" else f"调至{_seat(target)}以提高部署顺位"


def _name(name: str) -> str:
    return S2_EMPLOYEE_ALIASES.get(name, name)


def _progress(board: Board) -> tuple[int, int]:
    plane, _, node = (board.stage or "").partition("-")
    return (int(plane), int(node)) if plane.isdecimal() and node.isdecimal() else (0, 0)


def _final_node(board: Board) -> str:
    return "3-5" if board.final_node == "3-5" else "3-7"


def _final(board: Board) -> bool:
    return board.stage == _final_node(board)


def _opening_nodes(board: Board) -> tuple[int, int]:
    # 只有已确认的超频模式才提供 3-5 终局标记，进而映射一位面 1-5 / 1-6。
    return (5, 6) if board.final_node == "3-5" else (7, 9)


def _opening_cleanup(board: Board) -> bool:
    return board.stage == "1-8" and board.final_node != "3-5"


def _opening_transition(board: Board, formed: bool) -> bool:
    plane, node = _progress(board)
    return not formed and plane == 1 and 0 < node <= _opening_nodes(board)[0]


def _first_boss(board: Board) -> bool:
    return _progress(board) == (1, _opening_nodes(board)[1])


def _identified(slots: tuple[Slot, ...]) -> tuple[Slot, ...]:
    return tuple(s for s in slots if s.occupied and not s.blocked and s.unit is not None)


def _names(slots: tuple[Slot, ...]) -> set[str]:
    return {_name(s.unit.name) for s in _identified(slots)}


def _owned(board: Board, name: str) -> tuple[Slot, ...]:
    return tuple(s for s in _identified(board.slots) if _name(s.unit.name) == name)


def _owned_by_name(board: Board) -> dict[str, list[Slot]]:
    owned = {}
    for slot in _identified(board.slots):
        owned.setdefault(_name(slot.unit.name), []).append(slot)
    return owned


def _main_card_priority(slot: Slot) -> tuple[int, bool, int]:
    return slot.unit.stars or 0, slot.zone != "bench", -slot.index


def _capacity(board: Board) -> int:
    # 回执仍使用原始人口。固定伙伴同时占一人、增加一个上限，普通锁定格不扣减。
    return board.capacity - sum(s.fixed_partner for s in board.field)


def _preferred_rows(board: Board) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """人口上限决定站位，空缺仍保留目标格号。"""
    names = _names(board.slots)
    capacity = _capacity(board)
    if capacity <= 7:
        aoe = next((name for name in AOE_CHAIN if name in names), "瓦尔特")
        if capacity <= 6:
            return OPENING_FRONT, (aoe, "白露")
        return (*OPENING_FRONT[:3], "知更鸟"), (BACK_LEAD, aoe, "白露")
    if capacity == 8:
        return (*OPENING_FRONT[:3], "知更鸟"), FINAL_BACK[:4]
    substitute = "雪衣" not in names and "缇宝" in names
    front = (CORE, "花火", "缇宝", "知更鸟") if substitute else FINAL_FRONT
    back = FINAL_BACK if capacity >= 10 else (*FINAL_BACK[:4], "星期日")
    # 缇宝代打时后台 5 号留给补位，星期日仍在 6 号。
    if substitute and capacity >= 10:
        back = (*back[:4], "", "星期日")
    return front, back


def _deployment_rows(board: Board, *, transition=False) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """先保住已达成的职责，按阵容顺位选人，再独立决定前台；空字符串保留目标格号。"""
    preferred = _preferred_rows(board)
    field = _names(board.field)
    units = {}
    for slot in _identified(board.slots):
        name = _name(slot.unit.name)
        if name not in SPECIAL | NON_CHARACTERS and (slot.zone != "bench" or not transition):
            units.setdefault(name, slot.unit)
    fixed = {s.point for s in board.field if s.blocked or not s.unit or _name(s.unit.name) in SPECIAL}
    seats = [[s.index for s in board.slots if s.zone == zone and not s.blocked and s.point not in fixed]
             for zone in ("front", "back")]
    free_front, free_back = min(4, len(seats[0])), len(seats[1])
    limit = min(len(units), free_front + free_back, board.capacity - board.used + len(field - SPECIAL))
    main = (*preferred[0], *preferred[1])
    bench = sorted((s for s in _identified(board.slots) if s.zone == "bench"), key=lambda s: s.index)
    others = [*(_name(s.unit.name) for s in _identified(board.field)), *(_name(s.unit.name) for s in bench)]
    fillers = ROSTER_FILL if _capacity(board) >= 6 else ()
    ranks = (*main, *fillers, *(n for n in others if n in TRANSITION_DEPLOYABLE), *others)
    names = list(dict.fromkeys(n for n in ranks if n in units))
    required = {n for n in names if not _can_use_zone(units[n], "back")}
    rear = {n for n in names if not _can_use_zone(units[n], "front")}
    flexible = [n for n in dict.fromkeys((*FRONT_FILL, *names)) if n in units and n not in required | rear]
    # 同一人数下 combinations 按候选顺序枚举，找到首个满足职责与站位限制的组合即停。
    for size in range(limit, -1, -1):
        for selection in combinations(names, size):
            team = set(selection)
            if not transition and not _preserves_roles(field, team | (field & SPECIAL), True):
                continue
            front = team & required
            if len(front) > free_front or front & rear:
                continue
            front.update([n for n in flexible if n in team][:free_front - len(front)])
            if size - len(front) > free_back or size and not front and free_front and not board.front_count:
                continue
            rows = []
            for zone, members, indices, order in zip(("front", "back"), (front, team - front), seats, preferred):
                if zone == "back" and BACK_LEAD in members and BACK_LEAD not in order:
                    order = (BACK_LEAD, *order)
                row = [""] * (max(indices, default=-1) + 1)
                for i in indices:
                    if i < len(order) and order[i] in members:
                        row[i] = order[i]
                # 已在空缺格补位的成员留在原格，避免为了互换两个候补而暂时拆掉职责。
                for slot in _identified(board.field):
                    name = _name(slot.unit.name)
                    if (slot.zone == zone and slot.index in indices
                            and not row[slot.index] and name in members and name not in row):
                        row[slot.index] = name
                remaining = [n for n in selection if n in members and n not in row]
                for i in indices:
                    if not row[i] and remaining:
                        row[i] = remaining.pop(0)
                rows.append(tuple(row))
            return rows[0], rows[1]
    return (), ()


def _required_front(board: Board) -> tuple[str, ...]:
    return tuple(filter(None, _deployment_rows(board)[0]))


def _needs_upgrade(board: Board, name: str) -> bool:
    return all(s.unit.stars is not None and s.unit.stars < STAR_TARGETS[name] for s in _owned(board, name))


def _successor(name: str, names: set[str]) -> str | None:
    return next((upper for upper in PREDECESSORS.get(name, ()) if upper in names), None)


def _fillers(names: set[str], released: bool) -> tuple[str, ...]:
    if released or {"缇宝", "雪衣"} <= names:
        return ()
    return RETAINED_RESERVES if names.isdisjoint(("缇宝", "雪衣")) else ("赛飞儿",)


def _retained_reserves(board: Board, names: set[str], *, released=False, crowded=False) -> frozenset[Point]:
    keep = _fillers(names, released)
    if not crowded and keep == ("赛飞儿",) and "赛飞儿" not in names:
        keep = ("瓦尔特",)
    return _carrier_points(board, keep)


def _boss_missing(board: Board) -> tuple[str, ...]:
    front, back = _preferred_rows(board)
    positions = {"前台": _names(tuple(s for s in board.field if s.zone == "front")),
                 "后台": _names(tuple(s for s in board.field if s.zone == "back"))}
    deployed = positions["前台"] | positions["后台"]
    missing = [f"{zone}{name}" for zone, row in (("前台", front), ("后台", back))
               for name in row if name and name not in (deployed if name in FRONT_FILL else positions[zone])]
    if board.used < board.capacity:
        missing.append(f"人口 {board.used - board.capacity + _capacity(board)}/{_capacity(board)}")
    return tuple(missing)


def _front_ready(board: Board) -> bool:
    seats = tuple(s for s in board.slots if s.zone == "front" and not s.blocked)
    required = _required_front(board)
    return (bool(seats) and len(required) == len(seats) and BACK_LEAD not in required
            and set(required) <= _names(seats))


def _can_use_zone(unit: Unit, zone: Zone) -> bool:
    name = _name(unit.name)
    if name in FRONT_ONLY:
        return zone == "front"
    if name in BACK_ONLY:
        return zone == "back"
    if name in FRONT_FILL:
        return zone in ("front", "back")
    return unit.front if zone == "front" else zone == "back" and unit.back


def _can_move(board: Board, source: Slot, target: Slot, *, same_name_upgrade=False, lead_handoff=False, population_fill=False) -> bool:
    if (not source.occupied or source.blocked or source.unit is None or _name(source.unit.name) in SPECIAL
            or target.occupied or target.blocked or source.point == target.point):
        return False
    if target.zone == "bench":
        return (source.zone != "bench"
                and (same_name_upgrade or _name(source.unit.name) != CORE and not source.unit.has_halo))
    name = _name(source.unit.name)
    if (source.zone != target.zone or name in FRONT_ONLY | BACK_ONLY) and not _can_use_zone(source.unit, target.zone):
        return False
    if (name == BACK_LEAD and source.zone == "front" and target.zone == "back" and _capacity(board) >= 6
            and not (population_fill or same_name_upgrade or lead_handoff or _front_ready(board))):
        return False
    return source.zone != "bench" or (
        board.used < board.capacity and name not in _names(board.field)
    )


def _can_fill_population(board: Board, sale: Slot | None = None) -> bool:
    field = tuple(s for s in board.field if s != sale)
    used = board.used - int(sale is not None and sale.zone != "bench")
    if used >= board.capacity:
        return True
    # 同名备战副本不能同时部署。锁定、未识别和无合法站位的候补也不计入。
    field_names = _names(field)
    reserves = {}
    for slot in _identified(board.slots):
        if slot == sale or slot.zone != "bench":
            continue
        name = _name(slot.unit.name)
        if name in SPECIAL or name in field_names:
            continue
        reserves.setdefault(name, set()).update(zone for zone in ("front", "back") if _can_use_zone(slot.unit, zone))
    if used + sum(bool(zones) for zones in reserves.values()) < board.capacity:
        return False
    # 已经在场的角色原则上保留，能前后移动的角色也可为单排候补让位。
    if used > len(field):
        return sale is None
    counts = Counter((s.zone,) for s in field if s.blocked or s.unit is None or _name(s.unit.name) in SPECIAL)
    movable = tuple(s for s in _identified(field) if _name(s.unit.name) not in SPECIAL)
    for slot in movable:
        zones = tuple(zone for zone in ("front", "back") if zone == slot.zone or _can_use_zone(slot.unit, zone))
        counts[zones] += 1
    counts.update(tuple(zone for zone in ("front", "back") if zone in zones) for zones in reserves.values())
    seats = {zone: sum(s.zone == zone and not s.blocked for s in board.slots)
             + sum(s.zone == zone and s.blocked for s in field) for zone in ("front", "back")}
    possible = sum(min(seats[zone], counts[(zone,)]) for zone in seats) + counts[("front", "back")]
    return min(sum(seats.values()), possible) >= board.capacity


def _population_plan(board: Board, failed_moves: frozenset[tuple[Point, Point]], *,
                     overflow: bool = False, transition: bool = False) -> tuple[Move, ...]:
    if board.used >= board.capacity:
        return ()
    vacancies = tuple(s for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked)
    front, back = ((), ()) if transition else _deployment_rows(board)
    preferred = set(front + back) - {""}
    reserves = sorted((s for s in _identified(board.slots) if s.zone == "bench"
                       and (transition or _name(s.unit.name) in preferred)),
                      key=lambda s: (_name(s.unit.name) not in preferred,
                                     _index(RETAINED_RESERVES if transition else ROSTER_FILL, _name(s.unit.name)),
                                     _name(s.unit.name) not in TRANSITION_DEPLOYABLE, s.index))

    def legal(current, source, target):
        return ((source.point, target.point) not in failed_moves
                and _can_move(current, source, target, population_fill=True))

    for source in reserves:
        name = _name(source.unit.name)
        prefer_back = name in back or transition and name in RETAINED_RESERVES and board.front_count
        row, zone = (back, "back") if prefer_back else (front, "front")
        for target in sorted(vacancies, key=lambda s: (s.zone != zone, s.index != _index(row, name))):
            if legal(board, source, target):
                return ((source, target),)
    if overflow:
        return ()
    for shifted in _identified(board.field):
        for target in vacancies:
            if target.zone == shifted.zone or not legal(board, shifted, target):
                continue
            current = _after_move(board, shifted, target)
            for source in reserves:
                if source.unit.stars is not None and legal(current, source, _empty(shifted)):
                    return (shifted, target), (source, _empty(shifted))
    return ()


def _empty(slot: Slot) -> Slot:
    return replace(slot, occupied=False, unit=None)


def _after_move(board: Board, source: Slot, target: Slot) -> Board:
    moved = replace(target, occupied=True, unit=source.unit)
    return replace(board, used=board.used + int(source.zone == "bench") - int(target.zone == "bench"),
                   slots=tuple(_empty(s) if s.point == source.point else moved if s.point == target.point else s
                               for s in board.slots))


def _role_rank(order: tuple[str, ...], name: str) -> int:
    return len(order) + 1 - _index(order, name)


def _role_value(names: set[str], members: frozenset[str], order: tuple[str, ...], goal: int) -> int:
    return sum(sorted((_role_rank(order, name) for name in names & members), reverse=True)[:goal])


def _preserves_field(before: Board, after: Board, formed: bool) -> bool:
    old, new = _names(before.field), _names(after.field)
    if before.front_count and not after.front_count:
        return False
    if _opening_transition(before, formed):
        return all(s in after.field for s in before.field if _transition_fixed(s))
    return _preserves_roles(old, new, formed or _first_boss(before))


def _preserves_roles(old: set[str], new: set[str], formed: bool) -> bool:
    if (old & {CORE, "花火", BACK_LEAD}) - new:
        return False
    for members, order, goal in ROLE_GOALS:
        if not formed and members != SUSTAINS:
            continue
        if len(old & members) >= goal > len(new & members):
            return False
        if not formed and _role_value(new, members, order, goal) < _role_value(old, members, order, goal):
            return False
    return True


def _slot_priority(board: Board, unit: Unit, zone: Zone,
                   rows: tuple[tuple[str, ...], tuple[str, ...]] | None = None) -> int:
    name = _name(unit.name)
    if zone == "front" and name == CORE:
        base = 160
    else:
        front, back = rows if rows is not None else _preferred_rows(board)
        preferred = front if zone == "front" else back
        base = 90 - 8 * preferred.index(name) if name in preferred else 25
        if zone == "front" and name not in preferred and (unit.is_output or name in OUTPUTS):
            base += 20
    return base + 12 * ((unit.stars or 1) - 1) + 4 * (unit.equipment or 0)


@lru_cache(maxsize=512)
def _transition_score(counts: tuple[int, ...], capacity: int) -> tuple:
    points = 0
    tiers, progress = [], []
    for count, (members, thresholds) in zip(counts, TRANSITION_BONDS):
        limit = min(capacity, len(members))
        ceiling = max((threshold for threshold in thresholds if threshold <= limit), default=limit)
        progress.append(min(count, ceiling))
        reached = [score for threshold, score in thresholds.items() if threshold <= progress[-1]]
        points += max(reached, default=0)
        tiers.append(len(reached))
    active = tuple(tier > 0 for tier in tiers)
    return points, active, sum(tiers), tuple(tiers), (sum(progress), tuple(progress))


def _transition_value(names: set[str], capacity: int) -> tuple:
    return _transition_score(tuple(len(names & members) for members, _ in TRANSITION_BONDS), capacity)


def _transition_roster_value(board: Board, names: set[str]) -> tuple:
    # 按人口合并等价的羁绊计数状态，同一个跨标签角色只占一个位置。
    field = _names(board.field)
    fixed_slots = tuple(s for s in board.field if _transition_fixed(s))
    fixed = _names(fixed_slots)
    optional = (names & TRANSITION) - fixed - (SPECIAL - field)
    capacity = _capacity(board)
    fixed_seats = sum(not s.fixed_partner for s in fixed_slots) + max(0, board.used - len(board.field))
    counts = tuple(len(fixed & members) for members, _ in TRANSITION_BONDS)
    states = {(fixed_seats, counts)}
    for name in optional:
        tags = tuple(name in members for members, _ in TRANSITION_BONDS)
        states |= {(used + 1, tuple(count + tag for count, tag in zip(counts, tags)))
                   for used, counts in states if used < capacity}
    eligible = [counts for _, counts in states]
    values = (_transition_score(counts, capacity) for counts in eligible)
    *activation, progress = max(values)
    # 尚未上齐的高顺位羁绊可以继续攒首档拼图，即使当前最优阵容暂时上不了这些卡。
    active = tuple(len(field & members) >= min(thresholds) for members, thresholds in TRANSITION_BONDS)
    first_tier_progress = tuple(
        0 if active[index] else min(min(thresholds), max(counts[index] for counts in eligible))
        for index, (_, thresholds) in enumerate(TRANSITION_BONDS)
    )
    return *activation, (*progress, first_tier_progress)


def _opening_threshold(board: Board) -> int | None:
    plane, node = _progress(board)
    # 升 5 后用新人口重算羁绊，低等级时既不搜牌也不提前锁定停搜。
    if plane == 1 and 3 <= node < _opening_nodes(board)[0] and (board.level or 0) >= 5:
        return 4 if node == 6 else 3
    return None


def _transition_fixed(slot: Slot) -> bool:
    return (slot.blocked or slot.unit is None or slot.unit.equipment is None
            or slot.unit.has_halo or _name(slot.unit.name) in SPECIAL)


def _transition_move_allowed(board: Board, source: Slot, target: Slot, *, fallback=False) -> bool:
    if (not source.occupied or not source.unit or source.blocked or target.occupied or target.blocked
            or _name(source.unit.name) in SPECIAL):
        return False
    if source.zone != "bench" and _transition_fixed(source):
        return False
    if target.zone == "bench":
        return source.zone != "bench"
    if source.zone == "bench":
        name = _name(source.unit.name)
        if (board.used >= board.capacity or name in _names(board.field)
                or name not in TRANSITION_DEPLOYABLE and not (fallback and not board.front_count and target.zone == "front")):
            return False
    return _can_use_zone(source.unit, target.zone)


class _TransitionRank(NamedTuple):
    front: bool
    points: int
    has_sustain: bool
    used: int
    active: tuple[bool, ...]
    tiers: int
    bond_tiers: tuple[int, ...]
    progress: tuple[int, tuple[int, ...]]
    sustain_rank: int


def _transition_rank(front: bool, used: int, counts: tuple[int, ...], sustain: int, capacity: int) -> _TransitionRank:
    points, active, tiers, bond_tiers, progress = _transition_score(counts, capacity)
    return _TransitionRank(front, points, bool(sustain), used, active, tiers, bond_tiers, progress, sustain)


def _transition_goal(board: Board) -> _TransitionRank:
    # 先按站位、人口和固定卡求评分上界，再用真实拖动验证可达性。
    fixed = tuple(s for s in board.field if _transition_fixed(s))
    fixed_names = _names(fixed)
    free_front, free_back = (sum(s.zone == zone and not s.blocked and s not in fixed for s in board.slots)
                            for zone in ("front", "back"))
    options, reserves = {}, {}
    for s in _identified(board.slots):
        name = _name(s.unit.name)
        if s in fixed or name in SPECIAL or s.zone == "bench" and name not in TRANSITION_DEPLOYABLE:
            continue
        steps = tuple((int(zone == "front"), int(zone == "back")) for zone in ("front", "back")
                      if _can_use_zone(s.unit, zone))
        if s.zone == "bench":
            if name not in fixed_names:
                reserves.setdefault(name, set()).update(steps)
        else:
            positions = options.setdefault(name, {(0, 0)})
            positions |= {(front + f, back + b) for front, back in positions for f, b in steps}
    for name, positions in reserves.items():
        options.setdefault(name, set()).update(positions)
    counts = tuple(len(fixed_names & members) for members, _ in TRANSITION_BONDS)
    states = {(0, 0, counts, _role_value(fixed_names, SUSTAINS, SUSTAIN_ORDER, 1))}
    capacity = _capacity(board)
    fixed_used = board.used - (board.capacity - capacity) - sum(s not in fixed for s in board.field)
    for name, positions in options.items():
        tags = tuple(name not in fixed_names and name in members for members, _ in TRANSITION_BONDS)
        rank = _role_rank(SUSTAIN_ORDER, name) if name in SUSTAINS else 0
        states |= {(front + f, back + b, tuple(count + tag for count, tag in zip(counts, tags)), max(sustain, rank))
                   for front, back, counts, sustain in states for f, b in positions if f or b
                   if front + f <= free_front and back + b <= free_back
                   and fixed_used + front + f + back + b <= capacity}
    fixed_front = any(s.zone == "front" for s in fixed)
    return max(_transition_rank(bool(front or fixed_front), fixed_used + front + back, counts, sustain, capacity)
               for front, back, counts, sustain in states)


def _transition_neighbors(board: Board, failed_moves: frozenset[tuple[Point, Point]], *,
                          failure_points: set[Point], overflow: bool, fallback=False):
    sources = _identified(board.slots)
    if not board.front_count:
        sources = tuple(sorted(sources, key=lambda s: _name(s.unit.name) not in TRANSITION))
    targets = {}
    for s in board.slots:
        if not s.occupied and not s.blocked:
            targets.setdefault((s.zone, s.point if s.point in failure_points else None), s)

    def legal(source: Slot, target: Slot, current: Board) -> bool:
        return ((source.point, target.point) not in failed_moves
                and _transition_move_allowed(current, source, target, fallback=fallback))

    for source in sources:
        if overflow and source.zone != "bench":
            continue
        for target in targets.values():
            if (source.zone == target.zone and not ({source.point, target.point} & failure_points)
                    or not legal(source, target, board)):
                continue
            plan = ((source, target),)
            result = _after_move(board, source, target)
            if result.front_count or overflow:
                yield result, plan
            else:
                # 唯一前台离场时，必须有可立即补前台的第二步，交给驱动成组确认及回退。
                for incoming in _identified(result.slots):
                    if incoming.unit.move_stars is None:
                        continue
                    for seat in result.slots:
                        if seat.zone == "front" and not seat.occupied and legal(incoming, seat, result):
                            yield _after_move(result, incoming, seat), (*plan, (incoming, seat))


def _transition_plan(board: Board, failed_moves: frozenset[tuple[Point, Point]] = frozenset(), *,
                     overflow=False) -> tuple[tuple[Move, ...], set[str]]:
    capacity = _capacity(board)
    failure_points = {point for move in failed_moves for point in move}

    def layout(current: Board) -> tuple:
        # 同一排空位等价，只有涉及失败拖动的卡位才保留具体坐标。
        return tuple(frozenset(Counter(s.unit for s in current.field if s.zone == zone and not s.blocked).items())
                     for zone in ("front", "back")) + tuple(s.unit for s in current.slots if s.point in failure_points)

    @lru_cache(maxsize=None)
    def rank(front: bool, used: int, names: frozenset[str]) -> _TransitionRank:
        counts = tuple(len(names & members) for members, _ in TRANSITION_BONDS)
        sustain = _role_value(names, SUSTAINS, SUSTAIN_ORDER, 1)
        return _transition_rank(front, used - (board.capacity - capacity), counts, sustain, capacity)

    best_plan, best_names = (), _names(board.field)
    if board.front_count and board.used >= board.capacity and not board.has_bench_space:
        return best_plan, best_names
    best = rank(bool(board.front_count), board.used, frozenset(best_names))
    goal = _transition_goal(board)
    if best < goal:
        def remaining_moves(score: _TransitionRank) -> int:
            missing = max(wanted - current for wanted, current in zip(goal.progress[1], score.progress[1]))
            incoming = max(0, missing, goal.used - score.used, int(goal.sustain_rank > score.sustain_rank))
            return max(int(goal.front and not score.front), incoming + max(0, score.used + incoming - goal.used))

        best_cost = (0, 0)
        order = count()
        start = layout(board)
        visited = {start: best_cost}
        estimate = remaining_moves(best)
        queue = [((0, estimate, estimate), next(order), (best_cost, start, board, (), best_names, best))]
        while queue:
            _, _, (cost, key, current, first, names, score) = heappop(queue)
            if cost != visited[key]:
                continue
            if score > best or score == best and cost < best_cost:
                best, best_cost, best_plan, best_names = score, cost, first, names
                if best >= goal:
                    return best_plan, best_names
            if overflow and first:
                continue
            for result, moves in _transition_neighbors(current, failed_moves, failure_points=failure_points,
                                                       overflow=overflow):
                if (len(first) == 1 and first[0][1].zone == "bench" and len(moves) == 1
                        and moves[0][0].unit.move_stars is None):
                    continue
                key = layout(result)
                # 临时空前台只在已有同组补位时合法，优先走全程前台有人的路线。
                next_cost = (cost[0] + int(current.front_count > 0 and len(moves) == 2), cost[1] + len(moves))
                if key in visited and next_cost >= visited[key]:
                    continue
                visited[key] = next_cost
                # 首次撤到备战席后，下一步和撤回成组交付。后续换阵从新读盘重新规划。
                prefix = first or moves
                if first and len(first) == len(moves) == 1 and first[0][1].zone == "bench":
                    prefix = (*first, moves[0])
                names = _names(result.field)
                score = rank(bool(result.front_count), result.used, frozenset(names))
                estimate = remaining_moves(score)
                priority = next_cost[0], next_cost[1] + estimate, estimate
                heappush(queue, (priority, next(order), (next_cost, key, result, prefix, names, score)))
    if not best.front:
        fallback = max(((result, moves) for result, moves in _transition_neighbors(
            board, failed_moves, failure_points=failure_points, overflow=overflow, fallback=True) if result.front_count),
            key=lambda candidate: (-len(candidate[1]), _slot_priority(board, candidate[1][-1][0].unit, "front")),
            default=None)
        if fallback:
            result, moves = fallback
            if overflow:
                return moves, _names(result.field)
            return moves, _transition_plan(result, failed_moves)[1]
    return best_plan, best_names


def _deployment_progress(board: Board, rows) -> tuple[int, int, int, int]:
    """仅比较到同一个目标阵容的距离，星级与装备不改变上阵名单。"""
    selected = set(rows[0] + rows[1]) - {""}
    correct = exact = 0
    for slot in _identified(board.field):
        name = _name(slot.unit.name)
        row = rows[slot.zone == "back"]
        correct += name in row
        exact += slot.index < len(row) and row[slot.index] == name
    lead_placed = any(s.zone == "back" and s.index == 0 and _name(s.unit.name) == BACK_LEAD
                      for s in _identified(board.field))
    return len(_names(board.field) & selected), correct, int(BACK_LEAD in rows[1] and lead_placed), exact


def _stronger_copy(board: Board, source: Slot, *, preserve_gear=True) -> Slot | None:
    copies = _owned(board, _name(source.unit.name))
    if (source.unit.stars is None or source.unit.equipment is None
            or _name(source.unit.name) == CORE and any(s.unit.stars is None for s in copies)):
        return None
    return max(
        (s for s in copies if s.zone == "bench" and _can_use_zone(s.unit, source.zone)
         and (s.unit.stars or 0) > source.unit.stars and s.unit.equipment is not None
         and (not preserve_gear or s.unit.equipment >= source.unit.equipment)),
        key=lambda s: (s.unit.stars, s.unit.equipment), default=None,
    )


def _front_one_swap(board: Board, first: Slot, cores: tuple[Slot, ...], vacancies: tuple[Slot, ...],
                    formed: bool, failed_moves: frozenset[tuple[Point, Point]]) -> tuple[Board, tuple[Move, ...]] | None:
    if not first.unit or _name(first.unit.name) == CORE:
        return None
    destination = _empty(first)
    parking = sorted(vacancies, key=lambda s: (s.zone != "front", s.index))
    if not first.unit.has_halo:
        parking.extend(board.empty_bench)
    for temporary in parking:
        if (first.point, temporary.point) in failed_moves or not _can_move(board, first, temporary):
            continue
        parked = _after_move(board, first, temporary)
        for core in cores:
            if (core.unit.stars is None or (core.point, first.point) in failed_moves
                    or not _can_move(parked, core, destination)):
                continue
            result = _after_move(parked, core, destination)
            if _preserves_field(board, result, formed):
                return result, ((first, temporary), (core, destination))
            if temporary.zone != "bench" or _name(first.unit.name) != "花火":
                continue
            # 大黑塔从前台移走后会留下空位。先验证花火可以立即回场，再放行这组交接。
            if (return_move := _restore_sparkle(result, failed_moves)) is not None:
                restored = _after_move(result, *return_move)
                if _preserves_field(board, restored, formed):
                    return restored, ((first, temporary), (core, destination))
    return None


def _restore_sparkle(board: Board, failed_moves: frozenset[tuple[Point, Point]]) -> Move | None:
    first = next((s for s in _identified(board.field) if s.zone == "front" and s.index == 0), None)
    if not first or _name(first.unit.name) != CORE or "花火" in _names(board.field):
        return None
    for source in sorted(_owned(board, "花火"), key=lambda s: (-(s.unit.stars or 0), s.index)):
        for target in board.slots:
            if (target.zone == "front" and _can_move(board, source, target)
                    and (source.point, target.point) not in failed_moves):
                return source, target
    return None


def deployment(board: Board, *, formed: bool, searching_opening=False, overflow=False,
               failed_moves: frozenset[tuple[Point, Point]] = frozenset(),
               debug: list[str] | None = None) -> tuple[Move, ...]:
    transition = _opening_transition(board, formed)
    if transition:
        moves, target = _transition_plan(board, failed_moves, overflow=overflow)
        if debug is not None:
            points = _transition_value(target, _capacity(board))[0]
            threshold = _opening_threshold(board) if searching_opening else None
            goal = f"，停搜要求 {threshold} 分" if threshold else ""
            debug.append(f"过渡目标={_items(sorted(target))}，可达 {points} 分{goal}，"
                         f"部署结果 {_plan_text(moves) or '保持原阵'}")
        moves = moves or _population_plan(board, failed_moves, overflow=overflow, transition=True)
        if moves or overflow:
            return moves
    identified = _identified(board.slots)
    field = tuple(s for s in identified if s.zone != "bench")
    bench = tuple(s for s in identified if s.zone == "bench")
    vacancies = tuple(s for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked)
    first = next((s for s in board.slots if s.zone == "front" and s.index == 0 and not s.blocked), None)
    rows = _deployment_rows(board, transition=transition)
    current = _deployment_progress(board, rows) + (False,)
    best, best_value = (), current
    if debug is not None:
        debug.append(f"部署基准={current}，空位={_items(map(_seat, vacancies))}，"
                     f"failed_moves={_items(sorted(failed_moves))}")

    def consider(result: Board, plan: tuple[Move, ...], followup: tuple[Move, ...] = (), *, upgrade=False) -> None:
        nonlocal best, best_value
        evaluated = (*plan, *followup)
        if any(s.unit.move_stars is None for s, _ in evaluated[1:]):
            return
        if any((a.point, b.point) in failed_moves for a, b in evaluated):
            if debug is not None:
                debug.append(f"部署 {_plan_text(evaluated)}，被 failed_moves 排除")
            return
        if not _preserves_field(board, result, formed):
            if debug is not None:
                debug.append(f"部署 {_plan_text(evaluated)}，未保住前台或在场羁绊底线")
            return
        value = _deployment_progress(result, rows) + (upgrade,)
        if debug is not None:
            debug.append(f"部署 {_plan_text(evaluated)}{'（含下轮补阵）' if followup else ''}，评分={value}，"
                         f"{'当前最优' if value > best_value else '未超过当前最优'}")
        if value > best_value:
            best, best_value = plan, value

    if first and first.occupied and not overflow and not transition:
        cores = tuple(s for s in (*field, *bench) if _name(s.unit.name) == CORE)
        if cores and (swap := _front_one_swap(board, first, cores, vacancies, formed, failed_moves)):
            result, plan = swap
            consider(result, plan)
            if debug is not None:
                debug.append(f"部署结果 {_plan_text(plan)}，大黑塔锁定前台1号位")
            return plan
    if not transition and (restore := _restore_sparkle(board, failed_moves)) is not None:
        return (restore,)

    if not overflow and rows[1] and rows[1][0] == BACK_LEAD:
        lead = next((s for s in (*field, *bench) if _name(s.unit.name) == BACK_LEAD), None)
        target = next(s for s in board.slots if s.zone == "back" and s.index == 0)
        if lead and lead.point != target.point and (not transition or lead.zone == "back"):
            for result, moves, followup in _lead_plans(board, lead, target, tuple(filter(None, rows[0]))):
                if not transition or all(not _transition_fixed(a) for a, _ in moves):
                    consider(result, moves, followup)

    if transition:
        # 过渡羁绊决定出战名单，后续只调整在场角色的前后台。
        for source in field:
            for target in vacancies:
                if source.zone != target.zone and _transition_move_allowed(board, source, target):
                    consider(_after_move(board, source, target), ((source, target),))
        return best

    for source in bench if overflow else (*bench, *field):
        for target in vacancies:
            if _can_move(board, source, target):
                consider(_after_move(board, source, target), ((source, target),))
    front_order = tuple(filter(None, rows[0]))
    if not best and (fill := _population_plan(board, failed_moves, overflow=overflow)):
        return fill
    if overflow or not board.has_bench_space:
        if debug is not None:
            debug.append(f"部署结果 {_plan_text(best) or '保持原阵'}，本轮只评估直接移位")
        return best

    spare = board.empty_bench[0]
    owned = {_name(s.unit.name) for s in identified}
    field_names = {_name(s.unit.name) for s in field}
    level = _capacity(board)
    for victim in field:
        if (upgrade := _stronger_copy(board, victim)) and upgrade.unit.name == victim.unit.name and _can_move(
                board, victim, spare, same_name_upgrade=True):
            withdrawn = _after_move(board, victim, spare)
            destination = _empty(victim)
            if _can_move(withdrawn, upgrade, destination):
                consider(_after_move(withdrawn, upgrade, destination), ((victim, spare), (upgrade, destination)),
                         upgrade=True)
        name = _name(victim.unit.name)
        successor = _successor(name, owned) if level >= 6 and name not in rows[0] + rows[1] else None
        if not _can_move(board, victim, spare):
            continue
        withdrawn = _after_move(board, victim, spare)
        vacancy = _empty(victim)
        back_to_front = tuple(s for s in field if s.zone == "back"
                              and _name(s.unit.name) in (*front_order, BACK_LEAD)) if victim.zone == "front" else ()
        required = successor if successor not in field_names and successor in rows[0] + rows[1] else None
        for incoming in (*bench, *back_to_front):
            if required and _name(incoming.unit.name) != required:
                continue
            for target in (vacancy, *vacancies):
                if _can_move(withdrawn, incoming, target):
                    result = _after_move(withdrawn, incoming, target)
                    plan = (victim, spare), (incoming, target)
                    consider(result, plan)
        # 用一个空备战格重新排列已占用的前后台。两步调位后重新读盘补回空位。
        if not successor:
            # 两步后会重新选人。暂存职责成员前确认重排仍会补回这项职责。
            if not _preserves_roles(field_names, field_names - {name}, True):
                front, back = _deployment_rows(withdrawn)
                if not _preserves_roles(field_names, set(front + back), True):
                    continue
            parked = replace(spare, occupied=True, unit=victim.unit)
            for shifted in field:
                # 大黑塔接管前台首格必须经过 _front_one_swap 的职责和回场检查。
                if _name(shifted.unit.name) == CORE or not _can_move(withdrawn, shifted, vacancy):
                    continue
                positioned = _after_move(withdrawn, shifted, vacancy)
                destination = _empty(shifted)
                for incoming in (*bench, parked):
                    if (incoming.point, destination.point) in failed_moves:
                        if debug is not None:
                            debug.append(f"后续部署 {_plan_text(((incoming, destination),))}，被 failed_moves 排除")
                    elif _can_move(positioned, incoming, destination):
                        consider(_after_move(positioned, incoming, destination), ((victim, spare), (shifted, vacancy)),
                                 ((incoming, destination),))
    if debug is not None:
        debug.append(f"部署结果 {_plan_text(best) or '保持原阵'}")
    return best


def _lead_plans(board: Board, lead: Slot, lead_target: Slot, front_order: tuple[str, ...]):
    front = tuple(s for s in board.slots if s.zone == "front" and not s.blocked)
    other_names = _names(tuple(s for s in front if s != lead))
    missing = set(front_order) - other_names
    ready = _front_ready(board)
    handing_off = (lead.zone == "front" and len(front_order) == len(front) and BACK_LEAD not in front_order
                   and len(missing) == 1 and len(_identified(front)) == len(front))
    if not (lead.zone == "back" or ready or handing_off):
        return
    ready_boards = [(board, ())]
    if handing_off and board.used == board.capacity and board.empty_bench:
        spare = board.empty_bench[0]
        for filler in _identified(board.field):
            if (filler.zone == "back" and _name(filler.unit.name) not in STAR_TARGETS
                    and _can_move(board, filler, spare)):
                ready_boards.append((_after_move(board, filler, spare), ((filler, spare),)))
    for current, preparation in ready_boards:
        target = next(s for s in current.slots if s.point == lead_target.point)
        parking = [(current, preparation)] if not target.occupied else [
            (_after_move(current, target, empty), (*preparation, (target, empty)))
            for empty in current.slots if empty.zone == "back" and _can_move(current, target, empty)
        ]
        for shifted, moves in parking:
            destination = _empty(target)
            if not _can_move(shifted, lead, destination, lead_handoff=handing_off):
                continue
            positioned = _after_move(shifted, lead, destination)
            if not handing_off:
                yield positioned, (*moves, (lead, destination)), ()
                continue
            front_seat = _empty(lead)
            for incoming in _identified(positioned.slots):
                if _name(incoming.unit.name) in missing and _can_move(positioned, incoming, front_seat):
                    result = _after_move(positioned, incoming, front_seat)
                    if _front_ready(result):
                        handoff = ((lead, destination), (incoming, front_seat))
                        # 有预备调位时先做一步，真正交接保持成组执行和回退。
                        yield (result, moves[:1], (*moves[1:], *handoff)) if moves else (result, handoff, ())


def _level_due(board: Board, *, allow_early: bool = False) -> bool:
    """检查节点和阵容门槛。提前升级的整级费用与留金由 _exp_action 核对。"""
    level = board.level
    if not level or level >= 10 or board.stage in RESTRICTED_STAGES:
        return False
    if level < 5:
        return level < 4 if board.stage == "1-1" else _progress(board) >= (1, 2)
    if level == 8 and not LEVEL_NINE_REQUIRED <= _names(board.slots):
        return False
    if allow_early and level >= 6 and _progress(board)[0] in (2, 3):
        return True
    if level == 9:
        return _final(board)
    schedule = LEVEL_STAGES[_final_node(board)]
    return _progress(board) >= schedule[level + 1]


def _short_for_level_ten(board: Board, price: int | None) -> bool:
    return (_final(board) and board.level == 9 and price is not None and price > 0
            and board.gold is not None and board.exp_per_purchase > 0
            and board.purchases_to_level > 0 and board.gold < board.purchases_to_level * price)


def _exp_action(board: Board, price: int | None, deferred: frozenset[str], *,
                previous_loss: bool = False) -> BuyExpAction | None:
    if ("经验" in deferred or not _level_due(board, allow_early=True) or not price or price < 0
            or board.gold is None or board.exp_per_purchase <= 0):
        return None
    purchases = board.purchases_to_level
    if board.stage in EARLY_STAGES:
        if board.exp is None and "经验探买" not in deferred and board.gold >= price:
            return BuyExpAction(probe=True)
        purchases = min(purchases, board.gold // price)
    reserve = 0 if previous_loss or _level_due(board) else INTEREST_CAP
    if purchases and board.gold >= purchases * price + reserve:
        return BuyExpAction(purchases)
    return None


def _can_merge(offer: Offer, copies: tuple[Slot, ...] | list[Slot]) -> bool:
    return (offer.stars == 1 or offer.stars == 2 and _name(offer.name) == CORE) and (
        sum(s.unit.stars == offer.stars for s in copies) >= 2
    )


def merge_purchase(board: Board, offer: Offer) -> bool:
    # 合成回执按商店的原名匹配已看到的卡位。不同 OCR 别名按同一角色计数，
    # 缺少相同原名时使用购买回执，回棋盘后再读星级。
    copies = _owned(board, _name(offer.name))
    return _can_merge(offer, copies) and any(s.unit.name == offer.name for s in copies)


def _role_gain(name: str, names: set[str], *, formed: bool) -> int:
    goals = ROLE_GOALS if formed else OPENING_ROLE_GOALS
    return sum(_role_value(names | {name}, members, order, goal) - _role_value(names, members, order, goal)
               for members, order, goal in goals if name in members)


def _core_offer(offer: Offer) -> bool:
    return (_name(offer.name) == CORE and offer.stars in (1, 2)
            and offer.cost == HERTA_COSTS[CORE] * (3 if offer.stars == 2 else 1))


def _shop_purchase(board: Board, offers: tuple[Offer, ...], formed: bool,
                   *, fillers_released=False, tribbie_released=False,
                   carriers: frozenset[str] = frozenset(("瓦尔特",)),
                   evaluated: dict[int, tuple[str, tuple | None]] | None = None) -> Offer | None:
    if board.gold is None:
        return None
    owned = _owned_by_name(board)
    names = set(owned)
    opening_transition = _opening_transition(board, formed)
    transition = _transition_roster_value(board, names) if opening_transition else ()
    plane, _ = _progress(board)
    missing = _lineup_targets(board) - names
    ranked = []
    full = not board.has_bench_space

    def record(offer: Offer, reason: str, key: tuple | None = None) -> None:
        if evaluated is not None:
            evaluated[offer.column] = reason, key

    for offer in offers:
        name = _name(offer.name)
        base = HERTA_COSTS.get(name)
        if name in SPECIAL:
            record(offer, "SPECIAL拦截")
            continue
        if offer.stars not in (1, 2) or offer.cost < 1:
            record(offer, "报价异常或星级未核对")
            continue
        multiplier = 3 if offer.stars == 2 else 1
        if offer.cost > 5 * multiplier or offer.cost % multiplier or base is not None and offer.cost != base * multiplier:
            record(offer, "报价异常，与星级或角色费用不符")
            continue
        if offer.cost > board.gold:
            record(offer, "金币不足")
            continue
        copies = owned.get(name, ())
        merges = _can_merge(offer, copies)
        chasing = bool(copies)
        successor = _successor(name, names) if name in PREDECESSORS else None
        if name in STAR_TARGETS:
            if name == "缇宝" and (tribbie_released or chasing and not _chase_tribbie(board)):
                record(offer, "当前人口无需补缇宝或追星")
                continue
            if name != CORE and chasing and not _needs_upgrade(board, name):
                record(offer, f"已达{STAR_TARGETS[name]}★或现有星级待核对")
                continue
            key_first = plane >= 2 and not chasing and name in LEVEL_NINE_REQUIRED
            reason = ("补升 9 必要首张" if key_first else "补正式成员" if not chasing
                      else "大黑塔追 3★" if name == CORE else "追星")
            tier = 6 if not chasing else 5 if name == CORE else 1
            priority = (tier, _role_gain(name, names, formed=formed), merges, offer.stars, -offer.cost)
        elif name in PREDECESSORS and (chasing or not opening_transition or successor):
            active = not successor
            filler = missing and name in _fillers(names, fillers_released)
            if chasing:
                if not active or any(s.unit.stars != 1 for s in copies):
                    record(offer, "非现役群攻或无需追星")
                    continue
                reason, priority = "阶段群攻追 2★", (1, -1, merges)
            elif active:
                reason, priority = "补阶段群攻", (3, -AOE_CHAIN.index(name))
            elif filler or name in carriers:
                reason = "阵容补位" if filler else "购买好运令牌目标"
                priority = (2, -AOE_CHAIN.index(name))
            else:
                record(offer, "无需补位或已由上位成员接替")
                continue
        elif (_opening_cleanup(board) and not formed and name in TRANSITION and not chasing
              and (gain := _role_gain(name, names, formed=False)) > 0):
            reason, priority = "1-8 仍需补足生存或战斗职责", (2, gain, -offer.cost)
        elif opening_transition and name in TRANSITION and not chasing:
            next_transition = _transition_roster_value(board, names | {name})
            helps_role = _role_gain(name, names, formed=False) > 0
            if not helps_role and next_transition <= transition:
                record(offer, "当前阶段没有该过渡牌的缺口")
                continue
            cross_tags = sum(name in members for members in TRANSITION_TAGS)
            reason = (f"开局过渡补员，过渡羁绊新增档位 {next_transition[2] - transition[2]:+d}、"
                      f"凑数进度 {next_transition[-1][0] - transition[-1][0]:+d}、标签 {cross_tags} 项，"
                      f"得分 {next_transition[0] - transition[0]:+d}")
            priority = (2, next_transition[0], name in SUSTAINS and not names & SUSTAINS,
                        next_transition, helps_role, cross_tags, -offer.cost)
        else:
            record(offer, "已成型过滤纯过渡牌" if formed else "非当前目标")
            continue
        # 满席时可先合星，再回来收下同批需要空位的成员。
        key = (full and merges, priority, -offer.column)
        record(offer, f"{reason}，可直接合成" if merges else reason, key)
        ranked.append((key, offer))
    return max(ranked, key=lambda entry: entry[0])[1] if ranked else None


def _lineup_targets(board: Board) -> set[str]:
    front, back = _preferred_rows(board)
    targets = set(front + back) - {""}
    if _capacity(board) >= 9:
        targets.add("雪衣")
        if _capacity(board) == 9:
            targets.discard("缇宝")
        else:
            targets.add("缇宝")
    return targets


def _chase_tribbie(board: Board) -> bool:
    capacity = _capacity(board)
    return capacity >= 10 or (
        capacity == 9 and not _owned(board, "雪衣")
        and any(s.zone == "front" for s in _owned(board, "缇宝")))


def _search_targets(board: Board, formed: bool, opening_done: bool) -> tuple[set[str], int]:
    if board.stage in RESTRICTED_STAGES:
        return set(), 0
    names = _names(board.slots)
    plane, _ = _progress(board)
    if plane == 1:
        if _opening_threshold(board) and not (formed or opening_done):
            replaced = {name for name in PREDECESSORS if _successor(name, names)}
            return (TRANSITION | LINEUP_CANDIDATES) - names - SPECIAL - replaced, OPENING_RESERVE
        if _first_boss(board) and board.level == 6:
            return {name for group in BOSS_SLOTS if names.isdisjoint(group) for name in group}, OPENING_RESERVE
    if plane >= 2:
        if board.level == 8 and (missing := LEVEL_NINE_REQUIRED - names):
            return set(missing), 0 if _final(board) else INTEREST_CAP
        if _final(board):
            targets = _lineup_targets(board) & STAR_TARGETS.keys()
            return targets - names or {name for name in targets if _needs_upgrade(board, name)}, 0
    return set(), 0


def _refresh_budget(board: Board, price: int | None, targets: set[str], interest: int, *,
                    previous_loss: bool = False) -> tuple[int | None, str]:
    progress = _progress(board)
    if board.stage in RESTRICTED_STAGES:
        return None, "限消费节点只买当前商品，禁止刷新"
    if progress >= (1, 3) and (board.level or 0) < 5:
        return None, "未确认达到 5 级，只买当前商品，暂停刷新"
    if price is None or price < 0:
        return None, "未核对刷新报价"
    if not targets:
        return None, "当前阶段没有待搜目标"
    if not board.has_bench_space:
        # 可部署或出售时，备战流程先腾位再开店。没有腾出空位时只计可直接合星的目标。
        costs = []
        for name in targets:
            copies = _owned(board, name)
            if sum(s.unit.stars == 1 for s in copies) >= 2:
                costs.append(HERTA_COSTS.get(name, 1))
            if name == CORE and sum(s.unit.stars == 2 for s in copies) >= 2:
                costs.append(3 * HERTA_COSTS[CORE])
        if not costs:
            return None, "备战席满，搜牌目标中没有能够直接合成的牌"
    else:
        costs = [HERTA_COSTS.get(name, 1) for name in targets]
    if progress[0] == 1:
        return price + interest, f"刷新 {price} 金、刷新后留 {interest} 金"
    # 只放宽非终局 8 级补首张的主动刷新。10 金已包含买牌预算，买已展示商品不受此线限制。
    if previous_loss and board.level == 8 and not _final(board) and targets <= LEVEL_NINE_REQUIRED:
        remaining = board.gold - price if board.gold is not None else None
        return (price + LOSS_SEARCH_RESERVE,
                f"战败搜牌，刷新 {price} 金，预计剩余 {_known(remaining)} 金，刷新后至少留 {LOSS_SEARCH_RESERVE} 金")
    reserve = min(costs)
    return price + interest + reserve, f"刷新 {price} 金、利息保留 {interest} 金、买卡预留 {reserve} 金"


def _can_refresh(board: Board, price: int | None, formed: bool, opening_done: bool, *,
                 previous_loss: bool = False) -> bool:
    if board.gold is None:
        return False
    targets, interest = _search_targets(board, formed, opening_done)
    minimum, _ = _refresh_budget(board, price, targets, interest, previous_loss=previous_loss)
    return minimum is not None and board.gold >= minimum


def _role_reserve_can_deploy(board: Board, slot: Slot, formed: bool, sale: Slot,
                             failed_moves: frozenset[tuple[Point, Point]]) -> bool:
    in_transition = _opening_transition(board, formed)
    if in_transition and _name(slot.unit.name) not in TRANSITION_DEPLOYABLE:
        return False
    replaceable = tuple(s for s in _identified(board.field) if not _transition_fixed(s)
                        and (in_transition or s.unit.equipment == 0 and _name(s.unit.name) not in STAR_TARGETS))
    for target in board.slots:
        if (target.zone == "bench" or target.blocked or not _can_use_zone(slot.unit, target.zone)
                or (slot.point, target.point) in failed_moves):
            continue
        if not target.occupied and board.used < board.capacity:
            return True
        victims = (target,) if target in replaceable else () if target.occupied else replaceable
        for victim in victims:
            if all((victim.point, spare.point) in failed_moves for spare in (*board.empty_bench, sale)):
                continue
            positioned = replace(board, slots=tuple(replace(s, occupied=True, unit=slot.unit) if s == target
                                                   else _empty(s) if s == victim else s for s in board.slots))
            if _preserves_field(board, positioned, formed):
                return True
    return False


def _bench_role_covered(board: Board, slot: Slot, owned: list[Slot], field: set[str], formed: bool,
                        *, rank_bench: bool, failed_moves: frozenset[tuple[Point, Point]]) -> bool:
    copies = [s for s in owned if s.point != slot.point]
    if copies:
        return any(s.unit.stars >= slot.unit.stars for s in copies)
    name = _name(slot.unit.name)
    goals = ROLE_GOALS if formed else OPENING_ROLE_GOALS
    for members, order, goal in goals:
        if (name not in members
                or _role_value(field | {name}, members, order, goal) == _role_value(field, members, order, goal)):
            continue

        def priority(s: Slot) -> tuple:
            return _role_rank(order, _name(s.unit.name)), s.unit.stars, -s.index

        # 过渡满席只检查职责是否有人接替，不能用生存等单项偏好倒置羁绊保留顺序。
        covered = {member for member in field & members
                   if rank_bench or _role_rank(order, member) >= _role_rank(order, name)}
        covered.update(_name(s.unit.name) for s in _identified(board.slots)
                       if s.zone == "bench" and s != slot and s.unit.stars is not None
                       and s.unit.equipment is not None and _name(s.unit.name) in members
                       and (rank_bench or priority(s) > priority(slot))
                       and _role_reserve_can_deploy(board, s, formed, slot, failed_moves))
        if len(covered) < goal:
            return False
    return True


def _copy_protection(board: Board, main: Slot) -> int:
    """副本跟随主卡职责。预留成员按首次计划上场位置判定。"""
    name = _name(main.unit.name)
    front, back = _deployment_rows(board)
    if name not in front and name not in back:
        if main.zone != "bench":
            return 2 if main.zone == "front" else 1
        front, back = _preferred_rows(board)
    if name not in front and name not in back:
        return 2 if name in FINAL_FRONT else 1
    return 2 if name in front else 1


def _field_can_yield(board: Board, victim: Slot, formed: bool, failed_moves) -> bool:
    """只有已持有的备战成员能安全接替，才可通过出售场上角色腾位。"""
    rows = _deployment_rows(board)
    if _name(victim.unit.name) in rows[0] + rows[1]:
        return False
    vacancy = _empty(victim)
    reduced = replace(board, used=board.used - 1,
                      slots=tuple(vacancy if s == victim else s for s in board.slots))
    for incoming in _identified(reduced.slots):
        if incoming.zone != "bench":
            continue
        for target in reduced.slots:
            if (target.zone == "bench" or (incoming.point, target.point) in failed_moves
                    or not _can_move(reduced, incoming, target, population_fill=True)):
                continue
            result = _after_move(reduced, incoming, target)
            if _preserves_field(board, result, formed) and _name(incoming.unit.name) in rows[0] + rows[1]:
                return True
    return False


def _sale_action(board: Board, slot: Slot, *, overflow=False) -> SellUnitAction | OverflowSellAction:
    successor = _successor(_name(slot.unit.name), _names(board.slots))
    action = OverflowSellAction if overflow else SellUnitAction
    return action(slot, allow_equipped=bool(successor or slot.unit.equipment), inherit_to=successor)


def disposable_bench(board: Board, *, formed: bool, overflow=False, include_field=False, can_free_slot=False,
                     blocked_points: frozenset[Point] = frozenset(),
                     failed_moves: frozenset[tuple[Point, Point]] = frozenset(),
                     carriers: frozenset[str] = frozenset(("瓦尔特",)),
                     fillers_released=False, tribbie_released=False, core_conflict=False, worn_gear=(),
                     debug: list[str] | None = None) -> tuple[Slot, ...]:
    """常规清仓只售 0 级。满席只取一张，过渡期只在备战席比较保留档。"""
    early = board.stage in EARLY_STAGES
    crowded = overflow or not board.has_bench_space
    by_name = _owned_by_name(board)
    names = set(by_name)
    main_cards = {name: max(copies, key=_main_card_priority) for name, copies in by_name.items()
                  if all(s.unit.stars in (1, 2, 3) for s in copies)}
    field = _names(board.field)
    opening = _opening_transition(board, formed)
    rank_bench = crowded and opening
    transition = _transition_roster_value(board, names) if opening and not early else ()
    token_points = _carrier_points(board, carriers)
    fillers = _retained_reserves(board, names, released=fillers_released, crowded=crowded)
    gear = dict(worn_gear)
    rows = _preferred_rows(board)
    target = _deployment_rows(board) if not opening and _capacity(board) >= 6 else ((), ())
    candidates = []

    def protection(slot: Slot) -> tuple[int | None, str]:
        unit = slot.unit
        if slot.point in blocked_points or slot.blocked or not unit:
            return None, "卡位锁定、未识别或操作未确认"
        name = _name(unit.name)
        if name in NON_CHARACTERS or name in SPECIAL or unit.has_halo:
            return None, "特殊角色、非角色或光环保护"
        if unit.stars not in (1, 2, 3) or _known_worn(slot, gear) is None:
            return None, "星级或穿戴明细待核实"
        if early and unit.equipment:
            return None, "开局带装保护"
        if not early and not _can_fill_population(board, slot):
            return None, "售出后无法补满当前人口"
        main = main_cards.get(name)
        if main is None:
            return None, "同名主卡星级待核实"
        if name == CORE:
            if (not core_conflict and slot.zone == "bench" and main.unit.stars == 3
                    and unit.stars < 3 and not unit.equipment):
                return 0, "已有三星大黑塔，出售前再次核实"
            return None, "大黑塔主卡及追星副本"
        successor = _successor(name, names)
        formal = name in STAR_TARGETS and not (name == "缇宝" and tribbie_released)
        protected_main = formal or name in PREDECESSORS and not successor
        if slot == main and (protected_main or name in target[0] + target[1]):
            return None, "主力首张或现役群攻"
        if early and not rank_bench and slot == main and name in TRANSITION | LINEUP_CANDIDATES:
            return None, "开局过渡或主力保护"
        if slot.zone != "bench" and not _field_can_yield(board, slot, formed, failed_moves):
            return None, "不能安全换下并补满"
        if (slot.zone == "bench" and (not early or rank_bench) and (not successor or not formed)
                and not _bench_role_covered(board, slot, by_name[name], field, formed,
                                            rank_bench=rank_bench, failed_moves=failed_moves)):
            return None, "保留必要羁绊、生存或站位"
        protections = [(0, "无保护")]
        if (slot != main and main.unit.stars == unit.stars == 1 and protected_main
                and (name != "缇宝" or _chase_tribbie(board))):
            protections.append((_copy_protection(board, main), "普通追星副本"))
        if slot.point in token_points:
            protections.append((3, "好运令牌"))
        if slot.point in fillers:
            protections.append((5 if name == "赛飞儿" else 4, "补位"))
        return max(protections)

    field_sale = (include_field and crowded and not can_free_slot and formed and not early and not _opening_cleanup(board)
                  and board.used >= board.capacity)
    for slot in board.slots:
        if not slot.occupied or slot.zone != "bench" and not field_sale:
            continue
        rank, reason = protection(slot)
        key = None
        keep = 0
        if opening and rank is not None:
            name = _name(slot.unit.name)
            # 无保护卡先清。正式成员的追星副本不继承主卡的羁绊档。
            if name in STAR_TARGETS and rank in (1, 2):
                keep = 1
            elif rank:
                keep = 2 + TRANSITION_KEEP.get(name, 0)
            elif (name in TRANSITION_KEEP and len(by_name[name]) == 1
                  and (early or _transition_roster_value(board, names - {name}) < transition)):
                keep = 2 + TRANSITION_KEEP[name]
                reason = "过渡羁绊保护"
        if rank is not None and (rank == keep == 0 or crowded and not can_free_slot):
            name = _name(slot.unit.name)
            key = (keep, rank, name in LINEUP_CANDIDATES, slot.unit.stars,
                   _slot_priority(board, slot.unit, "back", rows), slot.zone != "bench", slot.index)
            candidates.append((key, slot))
        if debug is not None:
            status = "禁售" if rank is None else f"保护 {rank} 级"
            if keep:
                status = f"过渡保留档 {keep}" + (f"，保护 {rank} 级" if rank else "")
            debug.append(f"出售评估 {_slot_text(slot)}，{status}，{reason}，出售排序键={key}")
    ranked = tuple(s for _, s in sorted(candidates, key=lambda pair: pair[0]))
    return ranked[:1] if crowded else ranked

# 同一散件的顺位由各自的合成链决定。全局顺位用于挑选现成装备及可同时合成的配方。
CORE_GEAR = ("高周波电锯", "碎星斩舰刀")
CORE_EMBLEMS = (COMBO_EMBLEM, FLEET_EMBLEM, FOLLOW_UP_EMBLEM)
FOUR_COST_RECRUITS = ("千冶·刃", "寒鸦", "缇宝")
TRANSITION_EMBLEMS = {"仙舟星徽", "持续伤害星徽", "奇兽花园星徽", "开拓银轨星徽"}
GIANT = "小小巨人星徽"
EMBLEM_INGREDIENTS = {result: parts for parts, result in S2_EMBLEM_RECIPES.items() if result in (*CORE_EMBLEMS, GIANT)}
EmblemPlan = tuple[tuple[str, str], ...]
CORE_REWARD_ORDER = ("碎星斩舰刀", "高周波电锯")
FLAG = "胜利之旗"
DEFENSIVE_REWARDS = ("生命之环", "痛觉阻断芯片")
DEFENSE = (*DEFENSIVE_REWARDS, "很硬的甲")
FLOWER, ARMOR = "生命之花", "量产型装甲"
GRENADE = "闪光手榴弹"
FINISHER = "斩首行动"
MASTER = "武器大师"
FLEX_OWNERS = tuple(n for n in STAR_TARGETS if n not in (CORE, "白露"))
GRENADE_OWNERS = ("花火", *(name for name in FLEX_OWNERS if name != "花火"))
EXTRA_GEAR = {
    "信心注入器": ("花火",), "光能盾牌": ("知更鸟",), "反重力皮靴": (BACK_LEAD,),
    "掩体生成枪": ("千冶·刃",), MASTER: FLEX_OWNERS, "流星飞翼": ("花火",),
    "行星钻地弹": ("千冶·刃",), FINISHER: (CORE,), "绝对热量": ("白露",), "未唱名面具": ("知更鸟",),
}
GEAR_ORDER = (
    (CORE, CORE_GEAR[0]), (CORE, CORE_GEAR[1]), (BACK_LEAD, "电磁弹射器"),
    ("知更鸟", "永动机"), ("花火", "蓄能帆"), ("花火", "闪光手榴弹"),
    ("白露", "痛觉阻断芯片"), ("白露", "生命之环"), ("知更鸟", "很硬的甲"),
    ("寒鸦", "星航履"), ("千冶·刃", "追逐星辰"), ("花火", "星航履"),
)
GEAR_GROUPS = {"千冶·刃": AOE_CHAIN}
EQUIPMENT_TARGETS = frozenset(name for name, _ in GEAR_ORDER) | set(AOE_CHAIN) | set(GEAR_SUSTAINS) | set(STAR_TARGETS)
REQUIRED_GEAR = {"花火": "蓄能帆", "白露": "痛觉阻断芯片", "知更鸟": "永动机",
                 BACK_LEAD: "电磁弹射器", "寒鸦": "星航履",
                 "千冶·刃": "追逐星辰", "赛飞儿": "追逐星辰"}
RECIPES = {item: parts for parts, item in S2_RECIPES.items()}
GEAR_RECIPES = {item: RECIPES[item] for item in (FLAG, *(product for _, product in GEAR_ORDER))}
SMELT_ONLY = frozenset(RECIPES.keys() - GEAR_RECIPES.keys() - EXTRA_GEAR.keys())
MATERIAL_CHAINS = {
    material: tuple(target for target in GEAR_ORDER if material in GEAR_RECIPES[target[1]])
    for material in dict.fromkeys(part for parts in GEAR_RECIPES.values() for part in parts)
}
BASIC_EQUIPMENT_ORDER = ("光能电池", "轮滑鞋", "和平手枪", "生命之花", "量产型装甲", "幸运星", "折叠小刀", "以太钻头")
SUPPLY_EQUIPMENT_ICONS = ("折叠小刀", "幸运星", "光能电池", "轮滑鞋", FLOWER, RED_DIAMOND, BLUE_DIAMOND)
SUPPLY_ITEMS = tuple(dict.fromkeys((*(item for _, item in GEAR_ORDER), FLAG, *BASIC_EQUIPMENT_ORDER)))
REWARD_ITEMS = (
    "火力风暴潮", "高周波电锯", "反螺旋舞步", "痛觉阻断芯片", "永动机", "电磁弹射器",
    "星航履", "光速螺旋桨", "追逐星辰", "反重力皮靴", "胜利之旗", "蓄能帆", "掩体生成枪",
    "生命之环", "信心注入器", "绝对热量", "反卫星狙击枪", *BASIC_EQUIPMENT_ORDER,
)
BOX_EQUIPMENT_ORDER = tuple(dict.fromkeys((*(item for item in REWARD_ITEMS if item not in BASIC), *SUPPLY_ITEMS)))


def _acquired_text(counts: Counter[str]) -> str:
    return "本局简易获取：" + "、".join(f"{item}×{counts[item]}" for item in BASIC_EQUIPMENT_ORDER)


def _needs_reserved_slot(name: str, worn: tuple[str, ...]) -> bool:
    if name == "白露":
        return not any(item in worn for item in DEFENSIVE_REWARDS)
    return name in REQUIRED_GEAR and REQUIRED_GEAR[name] not in worn


def _gear_need(name: str, item: str, worn: tuple[str, ...]) -> int:
    if name == CORE and item in CORE_GEAR:
        return max(0, 3 - len(worn))
    return int((item == FLAG or item not in worn) and len(worn) < 3
               and (len(worn) < 2 or not _needs_reserved_slot(name, (*worn, item))))


def _known_worn(slot: Slot, gear: dict[Point, tuple[str, ...]]) -> tuple[str, ...] | None:
    if slot.unit.equipment == 0:
        return ()
    worn = gear.get(slot.point)
    return worn if worn is not None and all(worn) and len(worn) == slot.unit.equipment else None


def _equipment_totals(inventory, worn_gear) -> Counter[str]:
    return Counter(base_equipment_name(item) for item in
                   (*inventory, *(item for _, gear in worn_gear for item in gear)) if item)


def _privileged_core_item(item: str) -> bool:
    return item.endswith("·特权") and base_equipment_name(item) in CORE_GEAR


def _fortune_carriers(inventory, worn_gear) -> frozenset[str]:
    totals = _equipment_totals(inventory, worn_gear)
    return frozenset() if totals["永动机"] else frozenset(("瓦尔特",))


def _carrier_points(board: Board, carriers) -> frozenset[Point]:
    return frozenset(max(owned, key=_main_card_priority).point
                     for name in carriers if (owned := _owned(board, name)))


def _consumable_target(board: Board, name: str) -> Slot | None:
    return max((s for s in _owned(board, name) if s.unit.stars in (1, 2, 3)),
               key=_main_card_priority, default=None)


def _fortune_target(board: Board, totals: Counter[str], *, formed=False) -> Slot | None:
    if (core := _consumable_target(board, CORE)) and core.unit.equipment in (0, 1, 2):
        return core
    if (walter := _consumable_target(board, "瓦尔特")) and not (totals["永动机"] and totals["蓄能帆"]):
        return walter
    if (leader := _consumable_target(board, BACK_LEAD)) and not totals["电磁弹射器"]:
        return leader
    sustain = SUSTAIN_ORDER if _opening_transition(board, formed) else ("白露",)
    return next((s for name in sustain for s in _identified(board.field)
                 if _name(s.unit.name) == name and s.unit.stars in (1, 2, 3)), None)


def _consumable_reward_order(state: DialogSnapshot, item: str) -> tuple[str, ...]:
    totals = _equipment_totals(state.inventory_items, state.worn_gear)
    if item == PRIVILEGE_CARD:
        return tuple(sorted(CORE_REWARD_ORDER, key=totals.__getitem__))
    target = state.consumable_target
    if target is None and state.board is not None and (slot := _fortune_target(state.board, totals)):
        target = _name(slot.unit.name)
    boots = ("星航履",) if totals["星航履"] < 2 else ()
    if target == "瓦尔特":
        return (*(name for name in ("永动机", "蓄能帆") if not totals[name]), *boots)
    if target == BACK_LEAD:
        return ("电磁弹射器", *boots, FLAG)
    if target in SUSTAIN_ORDER:
        return (*DEFENSIVE_REWARDS, FLAG, "流星飞翼")
    return (*CORE_REWARD_ORDER, "星航履")


def _consumable_plan(state: PrepSnapshot, board: Board, *, formed=False,
                     trace: _Decision | None = None) -> UseConsumableAction | None:
    charges = Counter()
    for tool in state.consumables:
        if tool.charges and tool.name not in state.deferred_ops:
            charges[tool.name] += tool.charges

    core = _consumable_target(board, CORE)
    leader = _consumable_target(board, BACK_LEAD)
    intern, staff, perfect = PROJECTORS
    if charges[intern] and leader and leader.unit.stars < 3:
        return UseConsumableAction(intern, leader)
    if any(tool.name in (staff, perfect) for tool in state.consumables):
        owned = _owned(board, CORE)
        if not state.deferred_ops.isdisjoint((staff, perfect)):
            reason = "本节点已暂停员工及完美投影仪"
        elif not owned:
            reason = "未持有大黑塔"
        elif not core or any(s.unit.stars not in (1, 2, 3) for s in owned):
            reason = "大黑塔星级未核实，暂停投影"
        elif core.unit.stars == 3:
            reason = "大黑塔已达三星"
        else:
            copies = sum(3 ** (s.unit.stars - 1) for s in owned)
            missing = 3 ** core.unit.stars - copies
            available = charges[staff] + charges[perfect]
            reason = f"大黑塔折合{copies}张，升{core.unit.stars + 1}★还缺{max(0, missing)}张，可用投影仪{available}次"
            if 0 < missing <= available:
                if trace:
                    trace.info.append(reason)
                return UseConsumableAction(staff if charges[staff] else perfect, core)
        if trace:
            trace.info.append(f"跳过投影仪，{reason}")

    if charges[PRIVILEGE_CARD] and core:
        return UseConsumableAction(PRIVILEGE_CARD, core)
    if charges[FORTUNE_TOKEN]:
        totals = _equipment_totals(state.inventory_items, state.worn_gear)
        if target := _fortune_target(board, totals, formed=formed):
            return UseConsumableAction(FORTUNE_TOKEN, target)
    return None


def _flex_room(name: str, worn: tuple[str, ...]) -> int:
    return max(0, 3 - len(worn) - int(_needs_reserved_slot(name, worn)))


def _emblem_plan(stock: Counter[str], worn, charges: int = 0, *, full=False) -> EmblemPlan:
    """逐颗分钻，保留重复的小小巨人配方。空来源表示尚未分到钻石。"""
    if full:
        return (((GIANT, RED_DIAMOND),) * stock[RED_DIAMOND]
                + ((GIANT, BLUE_DIAMOND),) * min(charges, stock[BLUE_DIAMOND]))
    remaining = stock.copy()
    plan = []
    for item in CORE_EMBLEMS:
        if stock[item] or item in worn:
            continue
        diamond, _ = EMBLEM_INGREDIENTS[item]
        other = RED_DIAMOND if diamond == BLUE_DIAMOND else BLUE_DIAMOND
        if remaining[diamond]:
            source = diamond
        elif charges > 0 and remaining[other]:
            source = other
            charges -= 1
        else:
            plan.append((item, ""))
            continue
        remaining[source] -= 1
        plan.append((item, source))
    return tuple(plan)


def _emblem_reserve(plan: EmblemPlan) -> Counter[str]:
    return Counter(EMBLEM_INGREDIENTS[item][1] for item, source in plan if source)


def _core_emblem_equip(slot: Slot, worn: tuple[str, ...], stock, unavailable) -> EquipInventoryItemAction | None:
    if len(worn) < 3:
        for emblem in CORE_EMBLEMS:
            if emblem in stock and emblem not in worn:
                action = EquipInventoryItemAction(slot, emblem)
                if action.key not in unavailable:
                    return action
    return None


def _inherit_disassembly(slot: Slot, successor: str, state: PrepSnapshot, worn: dict, trace: _Decision
                         ) -> DisassembleAction | RunEquipAction | None:
    if not state.disassembly_tool_ready or not slot.unit.removable_equipment:
        return None
    if f"拆装:{slot.point}" in state.deferred_ops:
        return None
    if _known_worn(slot, worn):
        return trace.choose(DisassembleAction(slot, inherit_to=successor), f"卸下{_slot_text(slot)}的装备",
                            f"保留替补角色并将装备交给{successor}")
    if f"穿戴核对:{slot.point}" not in state.deferred_ops:
        return trace.choose(RunEquipAction(slot), f"核对{_slot_text(slot)}穿戴", f"确认{successor}要继承的装备")
    return None


def _core_output_count(worn: tuple[str, ...]) -> int:
    # 未核实的格位仍保留，已确认的普通星徽不抵扣输出装缺口。
    return sum(item in (*CORE_GEAR, FINISHER, "") for item in worn) + len(set(worn).intersection(CORE_EMBLEMS))


def _usable_core_stock(worn: tuple[str, ...], stock: Counter[str]) -> int:
    return int(stock[FINISHER] > 0 and FINISHER not in worn) + sum(stock[item] for item in CORE_GEAR) + sum(
        stock[item] > 0 and item not in worn for item in CORE_EMBLEMS
    )


def _core_room(loadouts: dict, stock: Counter) -> int:
    worn = loadouts.get(CORE, ())
    return max(0, 3 - _core_output_count(worn) - _usable_core_stock(worn, stock))


def _needs_grenade(loadouts, stock):
    return not stock[GRENADE] and not any(GRENADE in items for items in loadouts.values())


def _grenade_owner(state, targets, loadouts):
    return next((name for name in GRENADE_OWNERS
                 if name in targets and _gear_need(name, GRENADE, loadouts[name])
                 and EquipInventoryItemAction(targets[name], GRENADE).key not in state.unavailable_actions), None)


def _gear_missing(loadouts: dict[str, tuple[str, ...]], stock: Counter, *,
                  include_full=False) -> set[tuple[str, str]]:
    # 闲置成品按顺位抵扣一次，避免把同一双星航履同时算给寒鸦和花火。
    unused = stock.copy()
    core_room = _core_room(loadouts, stock)
    missing = set()
    for name, item in GEAR_ORDER:
        if item == GRENADE:
            if _needs_grenade(loadouts, stock):
                missing.add((name, item))
            continue
        if name == CORE:
            if core_room:
                missing.add((name, item))
            continue
        group = GEAR_GROUPS.get(name, (name,))
        group_loadouts = tuple(loadouts[member] for member in group if member in loadouts)
        if any(item in worn for worn in group_loadouts) and name in GEAR_GROUPS:
            continue
        worn = group_loadouts[0] if group_loadouts else ()
        need = _gear_need(name, item, worn)
        if include_full and REQUIRED_GEAR.get(name) == item and _needs_reserved_slot(name, worn):
            need = 1
        covered = min(need, unused[item])
        unused[item] -= covered
        if need > covered:
            missing.add((name, item))
    return missing


def _same_column(state: InventoryEquipSnapshot, parts: tuple[str, str]) -> bool:
    a, b = parts
    return any(a in column and column.count(b) >= 1 + (a == b) for column in state.inventory_columns)


def _defense_craft(state: InventoryEquipSnapshot, stock: Counter, loadouts: dict) -> CraftEquipmentAction | None:
    usable = stock.copy()
    if _needs_grenade(loadouts, stock):
        usable[ARMOR] = max(0, usable[ARMOR] - 1)
    pairs = [parts for parts, result in S2_RECIPES.items()
             if result in DEFENSE and not (Counter(parts) - usable)
             and ("craft", result) not in state.unavailable_actions]
    if not pairs:
        return None
    parts = max(pairs, key=lambda pair: _same_column(state, pair))
    return CraftEquipmentAction(parts, S2_RECIPES[parts])


def _terminal_pairs(state: InventoryEquipSnapshot, stock: Counter, targets: dict[str, Slot],
                    loadouts: dict[str, tuple[str, ...]]) -> tuple[tuple[str, str], ...]:
    """对实际背包枚举整组配方。固定接收人先占格，最后统一安排旗和武器大师。"""
    parts = Counter({item: stock[item] for item in BASIC})
    worn = {name: loadouts[name] for name in targets}
    blocked = state.unavailable_actions

    def usable(name, item):
        return (name in worn and not stock[item] and ("craft", item) not in blocked
                and EquipInventoryItemAction(targets[name], item).key not in blocked
                and _gear_need(name, item, worn[name]))

    grenade = _grenade_owner(state, targets, loadouts) if _needs_grenade(loadouts, stock) else None
    fixed = [(grenade if item == GRENADE else name, item) for name, item in GEAR_ORDER]
    fixed.extend((owners[0], item) for item, owners in EXTRA_GEAR.items() if item != MASTER)
    fixed = [(name, item) for name, item in fixed if usable(name, item) and not (Counter(RECIPES[item]) - parts)]
    if not fixed and not any(not (Counter(RECIPES[item]) - parts) for item in (FLAG, MASTER)):
        return ()

    def priority(pair):
        name, item = pair
        return (item not in GEAR_RECIPES, name != CORE, item not in DEFENSE,
                REQUIRED_GEAR.get(name) != item, not _same_column(state, RECIPES[item]))

    fixed.sort(key=priority)
    regular_count = sum(item in GEAR_RECIPES for _, item in fixed)
    flag_owners = tuple(n for n in FLEX_OWNERS if usable(n, FLAG))
    master_owners = tuple(n for n in FLEX_OWNERS if usable(n, MASTER))
    best = ()
    best_score = ()
    chosen = []

    def complete():
        nonlocal best, best_score
        # 旗可重复，先给不能接武器大师的角色，再用尽量少的其他角色。
        rooms = {n: _flex_room(n, worn[n]) for n in FLEX_OWNERS if n in worn}
        flags = min(parts[p] for p in RECIPES[FLAG])
        masters = min(parts[p] for p in RECIPES[MASTER])
        pairs = list(chosen)
        for n in sorted(flag_owners, key=lambda n: (n in master_owners, -rooms[n])):
            if not flags:
                break
            amount = min(flags, rooms[n])
            pairs.extend([(n, FLAG)] * amount)
            rooms[n] -= amount
            flags -= amount
        for n in master_owners:
            if masters and rooms[n]:
                pairs.append((n, MASTER))
                masters -= 1
        score = (sum(item in GEAR_RECIPES for _, item in pairs), len(pairs),
                 sum(n == CORE for n, _ in pairs), sum(item in DEFENSE for _, item in pairs),
                 sum(REQUIRED_GEAR.get(n) == item for n, item in pairs))
        if score > best_score:
            best_score = score
            best = tuple(sorted(pairs, key=priority))

    def visit(index):
        if index == regular_count and best_score:
            # 后续只剩非规范配方。即使所有可用旗都配上仍落后时，无需枚举这些配方。
            flags = min(parts[p] for p in RECIPES[FLAG])
            if len(chosen) + min(flags, sum(_flex_room(n, worn[n]) for n in flag_owners)) < best_score[0]:
                return
        if index == len(fixed):
            complete()
            return
        name, item = fixed[index]
        a, b = RECIPES[item]
        if parts[a] and parts[b] >= 1 + (a == b) and _gear_need(name, item, worn[name]):
            parts[a] -= 1
            parts[b] -= 1
            worn[name] += (item,)
            chosen.append((name, item))
            visit(index if item in CORE_GEAR else index + 1)
            chosen.pop()
            worn[name] = worn[name][:-1]
            parts[a] += 1
            parts[b] += 1
        visit(index + 1)

    visit(0)
    return best


def _equipment_final(state: InventoryEquipSnapshot) -> bool:
    return state.stage == "3-7" or (state.stage == "3-5" and state.mode_confirmed and state.mode == "overclock")


def _equipment_priority(slot: Slot) -> tuple[bool, int]:
    return slot.zone == "bench", -(slot.unit.stars or 0)


def _inventory_loadouts(slots: tuple[Slot, ...], verified: dict[Slot, tuple[str, ...]]):
    targets = {}
    loadouts = {}
    unverified = set()
    for slot in sorted(slots, key=_equipment_priority):
        name = _name(slot.unit.name)
        if name not in EQUIPMENT_TARGETS or name in loadouts:
            continue
        if slot in verified:
            loadouts[name] = tuple(map(base_equipment_name, verified[slot]))
            if slot.zone != "bench":
                targets[name] = slot
        else:
            unverified.add(name)
            if slot.unit.equipment == 3 or (name == CORE and slot.unit.equipment in (1, 2)):
                loadouts[name] = ("",) * slot.unit.equipment
    return targets, loadouts, unverified


def _craft_reservations(loadouts: dict, stock: Counter, emblem_reserve: Counter) -> tuple[Counter, Counter]:
    core_room, saws, blades = _core_supply_needs(loadouts, stock, emblem_reserve)
    core_reserved = Counter({"折叠小刀": 2 * core_room - saws, "幸运星": core_room - blades})
    core_reserved.update(emblem_reserve)
    reserved = core_reserved.copy()
    for name, item in _gear_missing(loadouts, stock, include_full=True):
        if name != CORE and item not in DEFENSE:
            reserved.update(GEAR_RECIPES[item])
    return core_reserved, reserved


def _reforge_excess(state: InventoryEquipSnapshot, trace: _Decision, stock: Counter,
                    raw_stock: Counter, reserved: Counter, smelt_finishers: int) -> ReforgeItemAction | None:
    for item in reversed(BASIC_EQUIPMENT_ORDER):
        action = ReforgeItemAction(item)
        if item not in (FLOWER, ARMOR) and stock[item] > reserved[item] and action.key not in state.unavailable_actions:
            return trace.choose(action, f"冶炼{item}", "已为合成链预留材料，冶炼一件闲置散件")
    if state.reforge_charges > 1:
        for item in raw_stock:
            action = ReforgeItemAction(item)
            pending = item in SMELT_ONLY or (item == FINISHER and smelt_finishers)
            if pending and action.key not in state.unavailable_actions:
                return trace.choose(action, f"冶炼{item}", "转钻和闲置散件均已处理，保留最后一次冶炼")
    return None


def _inventory_equip_plan(state: InventoryEquipSnapshot, trace: _Decision, *,
                          acquired: Counter[str], inherited_gear: dict[str, list[str]],
                          conflicts: set[tuple[str, str]], formed: bool, pending_core_merge: bool,
                          smelt_finishers: int, terminal_wearers: dict[str, str]) -> InventoryEquipAction:
    raw_stock = Counter(item for item in state.inventory if item)
    stock = _equipment_totals(state.inventory, ())
    stock[FINISHER] -= min(stock[FINISHER], smelt_finishers)
    ending = _equipment_final(state)
    gear = dict(state.worn_gear)
    slots = _identified(state.board.slots)
    verified = {s: worn for s in slots if (worn := _known_worn(s, gear)) is not None}
    targets, loadouts, unverified = _inventory_loadouts(slots, verified)
    trace.debug.append(f"已穿戴 {loadouts}，闲置背包 {dict(stock)}")
    trace.info.append(_acquired_text(acquired))
    core_slot = targets.get(CORE) or next((s for s in verified if _name(s.unit.name) == CORE
                      and tuple(map(base_equipment_name, verified[s])) == loadouts.get(CORE)), None)

    def equip(slot, item):
        found = sorted((name for name, qty in raw_stock.items() if qty and base_equipment_name(name) == item),
                       key=lambda name: name == item)
        return next((action for name in found if (action := EquipInventoryItemAction(slot, name)).key
                     not in state.unavailable_actions), None)

    if (core_slot and not pending_core_merge
            and (action := _core_emblem_equip(core_slot, verified[core_slot], raw_stock, state.unavailable_actions))):
        return trace.choose(action, f"{CORE}穿戴{action.item}", "专属星徽优先于普通输出装")

    core_pending = pending_core_merge or any(s not in verified for s in slots if _name(s.unit.name) == CORE)
    full = not core_pending and len(loadouts.get(CORE, ())) == 3
    plan = _emblem_plan(stock, _equipment_totals((), state.worn_gear), state.reforge_charges, full=full)
    emblem_reserve = _emblem_reserve(plan)
    if core_slot or core_pending:
        wear = "待核对" if core_pending else _items(loadouts.get(CORE, ()))
        gaps = _items(item for item in CORE_EMBLEMS if not stock[item] and item not in loadouts.get(CORE, ()))
        trace.info.append(f"核心装备 穿戴={wear}，背包星徽={_items(i for i in CORE_EMBLEMS if stock[i])}，"
                          f"缺口={gaps}，预留={_items(emblem_reserve.elements())}，"
                          f"暂停配方={_items(sorted(k[1] for k in state.unavailable_actions if k[0] == 'craft'))}")
    available_parts = stock.copy()
    for item, source in plan:
        if core_pending:
            trace.debug.append("大黑塔穿戴待核对，保留星徽材料")
            break
        if not source:
            continue
        parts = EMBLEM_INGREDIENTS[item]
        if source != parts[0]:
            reforge = ReforgeItemAction(source)
            if reforge.key not in state.unavailable_actions:
                return trace.choose(reforge, f"冶炼{source}", f"转换为{item}需要的{parts[0]}")
            break
        if available_parts[parts[1]] > 0:
            available_parts[parts[1]] -= 1
            action = CraftEquipmentAction(parts, item)
            if action.key not in state.unavailable_actions:
                return trace.choose(action, f"合成{item}", "按大黑塔实际穿戴件数选择星徽配方")

    field = tuple(s for s in slots if s.zone != "bench" and _name(s.unit.name) not in SPECIAL)
    flexible = tuple((s, _flex_room(_name(s.unit.name), tuple(map(base_equipment_name, verified[s]))))
                     for s in field if s in verified and HertaAutonomousStrategy.emblem_wearer(s))
    opening = _opening_transition(state.board, formed)

    def eligible(name, item):
        return ((name, item) not in conflicts
                and not (opening and item in TRANSITION_EMBLEMS and name in STAR_TARGETS))
    for name, items in inherited_gear.items():
        wearer = loadouts.get(name, ())
        badges = tuple(item for item in items if item.endswith("星徽") and item not in CORE_EMBLEMS
                       and eligible(name, item))
        items = tuple(item for item in items if not item.endswith("星徽") or name == CORE and item in CORE_EMBLEMS)
        if name != CORE and name not in GEAR_SUSTAINS:
            items += badges[:_flex_room(name, (*wearer, *items))]
        if FLAG in items:
            others = tuple(item for item in items if item != FLAG)
            items = (*others, *((FLAG,) * min(items.count(FLAG), _flex_room(name, (*wearer, *others)))))
        for item in items:
            if not raw_stock[item]:
                continue
            raw_stock[item] -= 1
            stock[base_equipment_name(item)] -= 1
            target = targets.get(name) or (core_slot if name == CORE else None)
            if target and len(loadouts[name]) < 3:
                action = EquipInventoryItemAction(target, item)
                if action.key not in state.unavailable_actions:
                    return trace.choose(action, f"{name}继承{item}", "优先穿戴同位置下位角色退回的装备")
        if name in loadouts:
            loadouts[name] = (*loadouts[name], *map(base_equipment_name, items))

    # 核对主卡后才放行多余的连击星徽。可以优先拆装时交回备战流程处理。
    core_worn = loadouts.get(CORE, ())
    surplus_combo = not core_pending and (COMBO_EMBLEM in core_worn or full and not (
        state.disassembly_tool_ready and any(item in (*CORE_GEAR, FINISHER) for item in core_worn)))
    for item, quantity in stock.items():
        if quantity and item.endswith("星徽") and (
                item not in CORE_EMBLEMS or item == COMBO_EMBLEM and surplus_combo):
            choices = [action for slot, room in flexible
                       if room and item not in verified[slot] and eligible(_name(slot.unit.name), item)
                       and (action := equip(slot, item))]
            if item == COMBO_EMBLEM:
                sparkle = next((a for a in choices if _name(a.slot.unit.name) == "花火"), None)
                if sparkle:
                    return trace.choose(sparkle, f"花火穿戴{item}", "大黑塔已满足或无法安全换装")
            if choices:
                action = random.choice(choices)
                return trace.choose(action, f"{action.slot.unit.name}穿戴{item}", "保留必带装备空位，随机选择无冲突成员")
    if state.fast_mode and not _equipment_boss(state.stage, state.mode, state.mode_confirmed, state.is_boss_stage):
        return trace.choose(SkipEquipAction(), "跳过配装", "快速模式在非首领节点保留装备")

    roster = {_name(s.unit.name) for s in slots}
    active = {name: next((member for member in group[:2] if member in roster), name)
              for name, group in GEAR_GROUPS.items()}
    pending_groups = {name for name, group in GEAR_GROUPS.items() if not unverified.isdisjoint(group)}
    available = stock.copy()
    flag_slots = [(slot, room) for slot, room in flexible if _name(slot.unit.name) in FLEX_OWNERS]
    flag_needed = max(0, sum(room for _, room in flag_slots) - stock[FLAG])

    # 上一步合成的成品按整组方案分配，避免通用装备挤占后续指定角色的格位。
    if ending and state.before_battle:
        for item, owner in tuple(terminal_wearers.items()):
            if (stock[item] and owner in targets and _gear_need(owner, item, loadouts[owner])
                    and (action := equip(targets[owner], item))):
                return trace.choose(action, f"{owner}穿戴{item}", "确认终局成品到账并核对剩余装备格")
            del terminal_wearers[item]

    # 两种核心装备各有普通版，先穿特权版，避免普通装备提前占满栏位。
    if core_slot and len(verified[core_slot]) < 3:
        for base in CORE_GEAR:
            item = f"{base}·特权"
            action = EquipInventoryItemAction(core_slot, item)
            if raw_stock[item] and action.key not in state.unavailable_actions:
                return trace.choose(action, f"{CORE}穿戴{item}", "优先使用背包里的特权核心装备")
        if any(map(_privileged_core_item, verified[core_slot])):
            targets[CORE] = core_slot

    for name, item in GEAR_ORDER:
        owner = _grenade_owner(state, targets, loadouts) if item == GRENADE else active.get(name, name)
        if owner not in loadouts:
            continue
        if name in GEAR_GROUPS and any(item in loadouts.get(member, ()) for member in GEAR_GROUPS[name]):
            continue
        need = _gear_need(owner, item, loadouts[owner])
        assigned = min(available[item], need)
        available[item] -= assigned
        if owner not in targets or name in pending_groups or not assigned:
            continue
        if action := equip(targets[owner], item):
            return trace.choose(action, f"{owner}穿戴{item}", "优先使用背包现成成品")
        trace.debug.append(f"{owner}穿戴{item}，跳过：本轮已失败")

    if "白露" in targets and len(loadouts["白露"]) < 3:
        for item in DEFENSIVE_REWARDS:
            if action := equip(targets["白露"], item):
                return trace.choose(action, f"白露穿戴{item}", "剩余防装继续给白露")
    for slot, room in flag_slots:
        if room and (action := equip(slot, FLAG)):
            return trace.choose(action, f"{slot.unit.name}穿戴{FLAG}", "保留必带装备格，分配胜利之旗")

    # 同名角色按主卡分配成品，但全队需求还要抵扣其他副本上已核实的手榴弹。
    stock[GRENADE] += _equipment_totals((), state.worn_gear)[GRENADE]
    if defense := _defense_craft(state, stock, loadouts):
        return trace.choose(defense, f"合成{defense.result}", "为闪光手榴弹留甲后，花和甲有两件即配对")

    # 现成斩首行动抵扣补给缺口，但不能抢占可立即合成的高顺位输出装。
    craft_stock = stock.copy()
    craft_stock[FINISHER] = 0
    missing = _gear_missing(loadouts, craft_stock)
    core_reserved, reserved = _craft_reservations(loadouts, stock, emblem_reserve)
    for target in GEAR_ORDER:
        name, item = target
        if item in DEFENSE or (core_pending and (name == CORE or "幸运星" in GEAR_RECIPES[item])):
            continue
        owner = _grenade_owner(state, targets, loadouts) if item == GRENADE else active.get(name, name)
        if target not in missing:
            trace.debug.append(f"{name}合成{item}，跳过：已穿戴、已有闲置成品或装备位不足")
            continue
        if owner not in targets or name in pending_groups:
            trace.debug.append(f"{name}合成{item}，跳过：角色未在场或穿戴待核对")
            continue
        ingredients = GEAR_RECIPES[item]
        action = CraftEquipmentAction(ingredients, item)
        if action.key in state.unavailable_actions:
            trace.debug.append(f"{name}合成{item}，跳过：本轮已失败")
            continue
        reasons = []
        for material, quantity in Counter(ingredients).items():
            chain = MATERIAL_CHAINS[material]
            higher = [requirement for requirement in chain[:chain.index(target)]
                      if requirement in missing and not (name == CORE == requirement[0])]
            reserve = sum(GEAR_RECIPES[product].count(material) for role, product in higher if role != CORE)
            if name != CORE:
                reserve += core_reserved[material]
            else:
                reserve += emblem_reserve[material]
            trace.debug.append(f"{item}：{material}有{stock[material]}，消耗{quantity}，留料{reserve}，"
                               f"高顺位={_items(f'{owner}/{product}' for owner, product in higher)}")
            if stock[material] < quantity + reserve:
                reasons.append(f"{material}不足以合成并留料")
        if not reasons:
            return trace.choose(action, f"合成{item}给{owner}", "材料充足且满足高顺位留料")
        trace.debug.append(f"{name}合成{item}，跳过：{_items(reasons)}")
    flag_parts = GEAR_RECIPES[FLAG]
    flag_action = CraftEquipmentAction(flag_parts, FLAG)
    if (not core_pending and flag_needed and flag_action.key not in state.unavailable_actions
            and all(stock[part] > reserved[part] for part in flag_parts)):
        return trace.choose(flag_action, f"合成{FLAG}", "高顺位装备已留料，且有可穿戴的非主C非生存位")
    for part in flag_parts:
        reserved[part] += flag_needed
    for item, owners in EXTRA_GEAR.items():
        if not stock[item] or (item == FINISHER and core_pending):
            continue
        for owner in owners:
            if owner in targets and _gear_need(owner, item, loadouts[owner]) and (action := equip(targets[owner], item)):
                return trace.choose(action, f"{owner}穿戴{item}", "规范配装优先，保留必带格后分配进阶成品")

    if ending:
        if not state.before_battle or core_pending:
            return trace.choose(SkipEquipAction(), "暂留散件", "等待出战前复核终局配对")
        pairs = _terminal_pairs(state, stock, targets, loadouts)
        left = Counter({part: stock[part] for part in BASIC if stock[part]})
        for _, product in pairs:
            left.subtract(RECIPES[product])
        trace.info.append(f"终局配对 {_items(f'{item}给{name}' for name, item in pairs)}，剩余散件 {dict(+left)}")
        if pairs:
            owner, item = pairs[0]
            terminal_wearers[item] = owner
            return trace.choose(CraftEquipmentAction(RECIPES[item], item), f"终局合成{item}给{owner}",
                                "解除散件预留，优先规范配装，再最大化可穿戴总件数")

    if state.reforge_charges > 0 and not core_pending:
        if action := _reforge_excess(state, trace, stock, raw_stock, reserved, smelt_finishers):
            return action
    return trace.choose(SkipEquipAction(), "跳过配装", "当前没有可执行的背包配装操作")


def _equipment_boss(stage: str, mode: str, mode_confirmed: bool, is_boss_stage=False) -> bool:
    if mode_confirmed:
        return is_boss_stage or stage in BOSS_STAGES.get(mode, ())
    return any(stage in stages for stages in BOSS_STAGES.values())


def _blocked_loadout(state: PrepSnapshot, board: Board, transfers: dict[str, list[str]]) -> Slot | None:
    stock = _equipment_totals(state.inventory_items, ())
    privileged_core_stock = any(map(_privileged_core_item, state.inventory_items))
    gear = dict(state.worn_gear)
    field = _identified(board.field)
    core_slots = _owned(board, CORE)
    bench_cores = ()
    emblem_stock = tuple(item for item in CORE_EMBLEMS if stock[item])
    if (privileged_core_stock or emblem_stock) and all(s.zone == "bench" for s in core_slots):
        if core := _consumable_target(board, CORE):
            bench_cores = (core,)
    for slot in (*field, *bench_cores):
        name = _name(slot.unit.name)
        if f"拆装:{slot.point}" in state.deferred_ops:
            continue
        worn = _known_worn(slot, gear)
        if worn is None:
            continue
        if name == CORE and len(worn) == 3:
            if any(item in (*CORE_GEAR, FINISHER) for item in map(base_equipment_name, worn)) and any(
                    item not in worn for item in emblem_stock):
                return slot
            if f"已拆装:{CORE}" in state.deferred_ops or all(item.endswith("·特权") for item in worn):
                continue
            if privileged_core_stock:
                return slot
        if slot.zone == "bench":
            continue
        if incoming := tuple(item for item in transfers.get(name, ()) if item != FLAG):
            ready = Counter(incoming) & stock
            if ready.total() == len(incoming) <= 3 and len(worn) + len(incoming) > 3:
                return slot
            continue
        preferred = REQUIRED_GEAR.get(name)
        if not (preferred or name == CORE):
            continue
        if len(worn) < 3:
            continue
        worn = tuple(map(base_equipment_name, worn))
        if name == CORE:
            if FINISHER in worn and any(stock[item] for item in CORE_GEAR):
                return slot
            if all(item in (*CORE_GEAR, *CORE_EMBLEMS, FINISHER) for item in worn):
                continue
            if any(stock[item] or not (Counter(GEAR_RECIPES[item]) - stock) for item in CORE_GEAR):
                return slot
        elif _needs_reserved_slot(name, worn) and (stock[preferred] or (
                name == "白露" and stock["生命之环"])):
            return slot
    return None


def _primary_core(board: Board) -> Slot | None:
    return min(_owned(board, CORE), key=_equipment_priority, default=None)


def _reward_loadouts(state: DialogSnapshot) -> dict[str, tuple[str, ...]]:
    gear = dict(state.worn_gear)
    loadouts = {}
    if state.board:
        core = _primary_core(state.board)
        for slot in _identified(state.board.slots):
            name = _name(slot.unit.name)
            if name not in EQUIPMENT_TARGETS or name == CORE and slot != core:
                continue
            worn = _known_worn(slot, gear)
            if name == CORE and slot.unit.equipment is not None:
                known = gear.get(slot.point, ())[:slot.unit.equipment] if worn is None else worn
                worn = tuple(item or "" for item in known) + ("",) * (slot.unit.equipment - len(known))
            if worn is not None and (name not in loadouts or len(worn) > len(loadouts[name])):
                loadouts[name] = tuple(map(base_equipment_name, worn))
    return loadouts


def _core_supply_needs(loadouts: dict[str, tuple[str, ...]], stock: Counter[str],
                       reserve: Counter[str] | None = None) -> tuple[int, int, int]:
    core_room = _core_room(loadouts, stock)
    if reserve is None:
        reserve = _emblem_reserve(_emblem_plan(stock, loadouts.get(CORE, ()), full=len(loadouts.get(CORE, ())) == 3))
    knife = max(0, stock["折叠小刀"] - reserve["折叠小刀"])
    star = max(0, stock["幸运星"] - reserve["幸运星"])
    saws = min(knife, star, core_room)
    blades = min((knife - saws) // 2, core_room - saws)
    return core_room, saws, blades


def _supply_gear_order(loadouts: dict[str, tuple[str, ...]], stock: Counter[str],
                       plan: EmblemPlan | None = None) -> tuple[str, ...]:
    if plan is None:
        plan = _emblem_plan(stock, loadouts.get(CORE, ()), full=len(loadouts.get(CORE, ())) == 3)
    reserve = _emblem_reserve(plan)
    core_room, saws, blades = _core_supply_needs(loadouts, stock, reserve)
    star = max(0, stock["幸运星"] - reserve["幸运星"])
    priority = [item for item, _ in plan]
    for item, source in plan:
        if not source:
            priority.append(EMBLEM_INGREDIENTS[item][0])
    priority.extend(reserve - stock)
    if core_room > saws + blades:
        priority.extend((*CORE_GEAR, "折叠小刀"))
        if star < core_room:
            priority.append("幸运星")
    materials = stock - reserve
    materials["幸运星"] -= min(star, core_room - blades)
    missing = _gear_missing(loadouts, stock, include_full=True)
    for name, item in GEAR_ORDER:
        if name != CORE and (name, item) in missing:
            priority.append(item)
            for material, count in Counter(GEAR_RECIPES[item]).items():
                if materials[material] < count:
                    priority.append(material)
                materials[material] = max(0, materials[material] - count)
    if _needs_flag(loadouts, stock):
        priority.append(FLAG)
        priority.extend(part for part in GEAR_RECIPES[FLAG] if materials[part] <= 0)
    return tuple(dict.fromkeys(priority))


def _needs_flag(loadouts: dict, stock: Counter) -> bool:
    return sum(_flex_room(n, loadouts.get(n, ())) for n in FLEX_OWNERS) > stock[FLAG]


def _reward_products(loadouts: dict, stock: Counter) -> tuple[str, ...]:
    missing = _gear_missing(loadouts, stock, include_full=True)
    regular = [item for role, item in GEAR_ORDER if (role, item) in missing]
    if _needs_flag(loadouts, stock):
        regular.append(FLAG)
    return tuple(dict.fromkeys(regular))


def _extra_rewards(loadouts: dict, stock: Counter) -> set[str]:
    extra = set()
    for item, owners in EXTRA_GEAR.items():
        if item == FINISHER and not _core_room(loadouts, stock):
            continue
        if sum(_gear_need(n, item, loadouts.get(n, ())) for n in owners) > stock[item]:
            extra.add(item)
    return extra


class _EarlyRewards(NamedTuple):
    shortages: tuple[str, ...]
    output: tuple[str, ...]
    need_battery: bool
    rest: tuple[str, ...]

    def rank(self, item: str, *, supply=True) -> tuple[int, int]:
        if item in self.shortages:
            return 1, self.shortages.index(item)
        if supply and item in (RED_DIAMOND, BLUE_DIAMOND):
            return 2, 0
        if item in self.output:
            return 3, self.output.index(item)
        if self.need_battery and item == "光能电池":
            return 4, 0
        if item == FLOWER:
            return 6, 0
        return 7, _index(self.rest, item)


def _early_equipment_order(loadouts: dict, stock: Counter, acquired: Counter, plan: EmblemPlan,
                           worn: Counter) -> _EarlyRewards:
    reserve = _emblem_reserve(plan)
    core_room, saws, blades = _core_supply_needs(loadouts, stock, reserve)
    output = []
    if core_room > saws + blades:
        output.extend((*CORE_GEAR, "折叠小刀"))
        if stock["幸运星"] - reserve["幸运星"] < core_room - blades:
            output.append("幸运星")
    rest = sorted(BASIC_EQUIPMENT_ORDER[1:-2], key=acquired.__getitem__)
    rest.extend(BASIC_EQUIPMENT_ORDER[-2:])
    rest.extend(_reward_products(loadouts, stock))
    return _EarlyRewards(tuple(reserve - stock), tuple(output),
                         not (stock["永动机"] or worn["永动机"]), tuple(rest))


# 按《连击大黑塔_选择结果.txt》中的图鉴全名和分档评分。
HERTA_ENVIRONMENT_SCORES: dict[str, int] = {
    "火药味": 4,
    "特权阶级": 2,
    "增发货币": 3,
    "深井角斗场": 1,
    "经济过热": -1,
    "二手市场": 4,
    "人身意外险": 5,
    "过剩经费": 3,
    "人才引进": 1,
    "彩虹时代": -1,
    "黄金时代": 0,
    "白银时代": 5,
    "蓝海": -1,
    "轮岗": -1,
    "三星佩佩": 1,
    "粗星佩佩": 1,
    "战争边疆": -1,
    "劳务派遣合同": 2,
    "经济严重过热": -1,
    "长线利好": 3,
    "人才下沉": 3,
    "联席决策": 2,
    "头彩": 0,
    "尾彩": 0,
    "红钻贵族": 5,
    "蓝钻贵族": 5,
    "英雄登场": 1,
    "命运礼物": 1,
    "银·金·彩": 4,
    "战力提升": 1,
    "战力飙升": 1,
    "成功经验": 2,
    "人才储备": 1,
    "进化算法": 2,
    "敌后破坏": 4,
    "策略大师": 2,
    "提前登场": -1,
    "刷刷刷": 2,
    "光环采购": 1,
    "青梅牛马": 0,
    "仙舟舰队邀请": 4,
    "奇兽花园邀请": 1,
    "幻月游戏邀请": 0,
    "星间旅人邀请": 0,
    "开拓银轨邀请": 1,
    "星核猎手邀请": 0,
    "小小巨人邀请": 2,
    "梦境交织邀请": 0,
    "黄金大饭店邀请": 0,
    "追击邀请": 4,
    "持续伤害邀请": 1,
    "群攻邀请": 0,
    "连击邀请": 5,
    "击破邀请": 0,
    "召唤邀请": 0,
    "欢愉邀请": 0,
    "反击邀请": 0,
    "能量邀请": 0,
    "仙舟舰队概念股": 1,
    "奇兽花园概念股": 1,
    "幻月游戏概念股": 0,
    "开拓银轨概念股": 1,
    "千星商会概念股": 0,
    "追击概念股": 0,
    "持续伤害概念股": 2,
    "群攻概念股": 1,
    "连击概念股": 1,
    "击破概念股": 0,
    "召唤概念股": 0,
    "欢愉概念股": 0,
    "反击概念股": 0,
    "能量概念股": 0,
}
HERTA_INVESTMENT_SCORES: dict[str, int] = {
    "特战资金": 2,
    "特战资金+": 2,
    "经验到账": 2,
    "免费午餐": 4,
    "二费援军": 3,
    "三费援军": 1,
    "四费援军": 3,
    "存款回报": 2,
    "尾款交付": 3,
    "打捞人才库": 2,
    "打捞人才库+": 2,
    "胜利，还是胜利": 1,
    "全队的希望": 2,
    "黄金期货": 2,
    "黄金期货+": 2,
    "返利": 0,
    "返利+": 1,
    "规模效应": 4,
    "军火贸易": 3,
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
    "恢复生机": 4,
    "扩充团队": 2,
    "武装支援": 1,
    "武装支援+": 2,
    "爆晶矿·银": 5,
    "全员晋升": -1,
    "合并同类项": 3,
    "无伤通关": 1,
    "招聘资金": 1,
    "招聘资金+": 2,
    "气氛组": 1,
    "气氛组+": 1,
    "健康充值": 5,
    "溜佩佩": 2,
    "溜佩佩+": 2,
    "招财狗": 1,
    "成长的快乐": 2,
    "二极管": 4,
    "免费升舱": 2,
    "星星相印": 2,
    "片场解散": -1,
    "投资升级": 1,
    "实习生培养计划": 1,
    "买彩票": 1,
    "买彩票+": 1,
    "公司军火更新·银": -1,
    "许诺特权": 1,
    "赌神·银": 0,
    "钻石商人": 0,
    "保险": 1,
    "自由市场": 5,
    "先亏后盈": 2,
    "精密拆装·银": 1,
    "好运令牌·银": 2,
    "全都要·银": -1,
    "无害垃圾": 2,
    "团队力量·银": 1,
    "应援团": 2,
    "正能量": 1,
    "完美开局": 1,
    "基层贡献": 1,
    "榜样的力量·银": 1,
    "当头一棒": 2,
    "简单模式": 4,
    "难度修改器": 4,
    "幸运喷雾": 2,
    "免战牌": 3,
    "定期福利": 4,
    "孪生素数": 2,
    "加油站": 4,
    "价值投资·金": 2,
    "枪在手": 1,
    "枪在手+": 2,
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
    "星变": 1,
    "嘴硬": -1,
    "固定理财": 1,
    "固定理财+": 1,
    "市场混乱": -1,
    "爆晶矿·金": 5,
    "大裁员": -1,
    "四费晋升": 4,
    "空仓": 0,
    "空仓+": 1,
    "超发货币": -1,
    "人才空洞": 0,
    "人才济济": 0,
    "剩余价值": 1,
    "成本控制": 5,
    "五百强": 1,
    "大扩招": 4,
    "白银投资": 3,
    "专家招募": 4,
    "专家招募+": 4,
    "全都要·金": 3,
    "广聚天下英才": 3,
    "双星馈赠": 1,
    "人才大礼包": 2,
    "人才大礼包+": 3,
    "人才大礼包++": 3,
    "新人报到": 2,
    "换角开演": 1,
    "刷新连锁": 1,
    "刷新连锁+": 1,
    "再议一次·金": 3,
    "仙舟舰队星徽": 4,
    "奇兽花园星徽": 0,
    "幻月游戏星徽": 0,
    "星间旅人星徽": 1,
    "开拓银轨星徽": 0,
    "星核猎手星徽": 0,
    "小小巨人星徽": 3,
    "梦境交织星徽": 0,
    "黄金大饭店星徽": 0,
    "追击星徽": 0,
    "持续伤害星徽": 0,
    "群攻星徽": 0,
    "连击星徽": 4,
    "击破星徽": 0,
    "召唤星徽": 0,
    "欢愉星徽": 0,
    "反击星徽": 0,
    "能量星徽": 0,
    "治疗星徽": 0,
    "守护星徽": 0,
    "幸运星祝福": 2,
    "折叠小刀祝福": 3,
    "和平手枪祝福": 0,
    "公司军火更新·金": -1,
    "回收计划": 1,
    "回收计划+": 1,
    "升级锅炉": -1,
    "秘密典籍": 2,
    "秘密典籍+": 2,
    "全武行": 1,
    "这么大的钻石": 4,
    "红钻闪耀": 4,
    "蓝钻闪耀": 4,
    "精密拆装·金": 2,
    "好运令牌·金": 3,
    "好运来": -1,
    "黄金垃圾": 3,
    "奇美成长记": 0,
    "舰装焕新": 0,
    "幻月集结": 2,
    "全速开拓": 1,
    "全速开拓+": 1,
    "终结加演": 1,
    "伙伴总动员": 1,
    "愈挫愈烈": 0,
    "阿哈大悦": 0,
    "人海战术": 1,
    "打通上下游·金": 2,
    "独狼": 0,
    "中产阶级": 3,
    "前段发力": 1,
    "三三三": 1,
    "创伤小组": -1,
    "绕口令": 2,
    "榜样的力量·金": 2,
    "OOTD·金": 1,
    "打人就打脸·金": 2,
    "团队力量·金": 1,
    "钻石恒永久": 4,
    "星魂升华": 3,
    "爆仓": 3,
    "终身雇佣": -1,
    "高端人才投资": 2,
    "超额幸运": 2,
    "退化": 5,
    "开源节流": 4,
    "商业间谍": 4,
    "概率事件": 5,
    "天降救兵": 1,
    "被动收入": 2,
    "及时雨": 3,
    "利息上调": 4,
    "买断制": 1,
    "本金充裕": 4,
    "本金充裕+": 4,
    "节节高升": 2,
    "彩虹矿": 2,
    "彩虹矿+": 2,
    "晋升名额": 1,
    "公司严选": 4,
    "爆晶矿·彩": 5,
    "淘金客": 3,
    "高效决策": -1,
    "奋斗协议": -1,
    "临时工合约": 4,
    "武装突入": 3,
    "黄晶矿工": 1,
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
    "金币大使叽米": 5,
    "武器批发商": 4,
    "远见": -1,
    "搜打撤": 4,
    "不等价交换": -1,
    "着眼当下": 3,
    "装备变现": 2,
    "装备变现+": 2,
    "中坚接力": 1,
    "再议一次·彩": 3,
    "分批扩招": 4,
    "星徽大使叽米": 5,
    "仙舟舰队星徽套组": 3,
    "奇兽花园星徽套组": 1,
    "幻月游戏星徽套组": 1,
    "星间旅人星徽套组": 1,
    "开拓银轨星徽套组": 1,
    "星核猎手星徽套组": 0,
    "小小巨人星徽套组": 2,
    "梦境交织星徽套组": 0,
    "黄金大饭店星徽套组": 0,
    "追击星徽套组": 0,
    "持续伤害星徽套组": 0,
    "群攻星徽套组": 0,
    "连击星徽套组": 4,
    "击破星徽套组": 0,
    "召唤星徽套组": 1,
    "欢愉星徽套组": 1,
    "反击星徽套组": 1,
    "能量星徽套组": 1,
    "治疗星徽套组": 1,
    "守护星徽套组": 0,
    "优势火力论": 3,
    "财富就是力量": 3,
    "复印件": 0,
    "客制化服务": 2,
    "军备供应链": 4,
    "公司军火更新·彩": -1,
    "手枪发烧友": 1,
    "多元化团队": 4,
    "终身学习": 2,
    "佩佩客串": 2,
    "入职礼包": 1,
    "独家代言": -1,
    "精密拆装·彩": 0,
    "好运令牌·彩": 2,
    "全都要·彩": 3,
    "分解万物": -1,
    "脱颖而出": 4,
    "融合召唤": 3,
    "环保大使叽米": 5,
    "跨界礼包": 4,
    "人脉网络": 2,
    "人脉网络+": 2,
    "扩编筹备": 3,
    "人脉进阶": 1,
    "独乐乐不如众乐乐": 0,
    "幸运之子": 3,
    "超光速提拔": 1,
    "战术义眼": 2,
    "战术义眼+": 2,
    "战术义眼++": 2,
    "榜样的力量·彩": 3,
    "佩佩驾到": 1,
    "万箭齐发": 1,
    "后勤超响应": 0,
    "三五成群": 1,
    "更快，更幸运": 1,
    "打通上下游·彩": 2,
    "野蛮成长": 1,
    "攻防一体": 4,
    "幸运闪避EX": 3,
    "羁绊的力量": 3,
    "定点爆破": 1,
    "乱成一锅粥": -1,
    "乱成一锅粥+": -1,
    "扩张的代价": -1,
}
HERTA_HALO_SCORES: dict[str, int] = {
    "高傲巨人": -1,
    "乱披风拳法": -1,
    "意志传承": -1,
    "闭关": -1,
    "枯海行者": -1,
    "替罪羊": -1,
    "风眼骑士": -1,
    "救世主": -1,
    "未来增援": 0,
    "枪炮收藏家": 0,
    "战技点奖池": 0,
    "终结火铳": 3,
    "渐冻寒潮": 0,
    "伤痕击破者": 0,
    "后台专家": 0,
    "花团锦簇": 0,
    "从师": 0,
    "连携追击": 0,
    "四维狂潮": 0,
    "蚁群效应": 1,
    "一瞬提拔": 1,
    "三项冠军": 0,
    "集气勇者": 1,
    "共生战衣": 1,
    "疾行派对客": 1,
    "涡轮增压": 1,
    "如履添翼": 0,
    "守阵者": 1,
    "速度专家": 0,
    "普攻精英": 1,
    "靴履收藏家": 1,
    "自我拷贝·过载": 0,
    "苦战寻宝": 0,
    "仰卧起坐": 1,
    "五冕之王": 2,
    "光环辐射": 2,
    "社交达人": 2,
    "自我拷贝": 2,
    "与死神赛跑": 2,
    "全勤底薪": 0,
    "脆弱杀手": 2,
    "虚弱猎手": 2,
    "飞速进场": 2,
    "追忆回唤者": 2,
    "终结精英": 2,
    "重甲护卫": 2,
    "天才医师": 2,
    "薪火相传": 2,
    "收割者": 2,
    "弑君王储": 2,
    "心灵激励师": 2,
    "社交大师": 0,
    "天可汗": 3,
    "全阶共鸣": 3,
    "刷新视界": 3,
    "战场学者": 3,
    "刷新视界·进阶": 3,
    "囤金勇者": 3,
    "狂热连胜": 3,
    "邀请函": 3,
    "天选幸运儿": 3,
    "星狩誓言": 3,
    "富翁的梦泡": 3,
    "命定主角": -1,
    "战场学者·精英": 4,
    "炼金术": 4,
    "信心激励": 4,
    "毒药专家": 5,
    "遇强则强": 4,
    "强化激素": 4,
    "黑洞引力": 4,
    "闪耀蓝星": 4,
    "双数跃迁": 5,
    "领猎人": 5,
    "纳米改件": 5,
    "刀具收藏家": 5,
    "前台专家": 5,
    "战技精英": 5,
    "双数成阵": 5,
    "逐日": 5,
    "幸运勇者": 5,
    "灵魂打击者": 5,
}
HERTA_HALO_ROLES: dict[str, tuple[str, ...]] = {
    "蚁群效应": (CORE,),
    "一瞬提拔": ("刻律德菈",),
    "双数跃迁": (CORE,),
    "五冕之王": (CORE,),
    "光环辐射": ("千冶·刃",),
    "集气勇者": (CORE,),
    "天可汗": (CORE,),
    "全阶共鸣": (CORE,),
    "刷新视界": ("花火",),
    "社交达人": ("刻律德菈",),
    "战场学者": ("花火",),
    "战场学者·精英": ("花火",),
    "自我拷贝": (CORE,),
    "领猎人": ("千冶·刃", "寒鸦", "缇宝"),
    "刷新视界·进阶": ("花火",),
    "与死神赛跑": ("花火",),
    "囤金勇者": (CORE,),
    "炼金术": (CORE,),
    "狂热连胜": (CORE,),
    "纳米改件": (CORE,),
    "邀请函": ("刻律德菈",),
    "共生战衣": ("花火",),
    "脆弱杀手": ("刻律德菈",),
    "虚弱猎手": ("花火",),
    "信心激励": ("花火",),
    "飞速进场": ("知更鸟",),
    "刀具收藏家": (CORE,),
    "疾行派对客": ("花火",),
    "追忆回唤者": (CORE,),
    "毒药专家": ("花火",),
    "天选幸运儿": (CORE,),
    "涡轮增压": ("花火",),
    "遇强则强": (CORE,),
    "前台专家": (CORE,),
    "终结火铳": (CORE,),
    "终结精英": (CORE,),
    "重甲护卫": ("花火",),
    "天才医师": ("白露",),
    "守阵者": ("白露",),
    "薪火相传": ("花火",),
    "强化激素": ("花火",),
    "普攻精英": (CORE,),
    "战技精英": (CORE,),
    "收割者": (CORE,),
    "星狩誓言": (CORE,),
    "黑洞引力": ("花火",),
    "双数成阵": (CORE,),
    "富翁的梦泡": (CORE,),
    "弑君王储": (CORE,),
    "靴履收藏家": ("寒鸦",),
    "逐日": (CORE,),
    "心灵激励师": ("寒鸦",),
    "闪耀蓝星": (CORE,),
    "幸运勇者": (CORE,),
    "灵魂打击者": (CORE,),
    "仰卧起坐": (CORE,),
}

INVESTMENT_RESTRICTIONS = ("全员晋升", "只有3个备战", "节省工位", "无法合成", "钻石商人", "长线空头", "奋斗协议")
EVENT_RISKS = ("失去", "消耗", "出售", "替换", "变为", "无法上场", "随机移除", "敌人难度", "扣除", "损失")
EVENT_RISK_PATTERN = r"(?:敌人|敌方(?:小队|全体|目标)?)(?:获得|提高|提升|增加)"
INVESTMENT_RISK_PATTERN = r"从商店中移除|交换[^。；]{0,24}(?:生命值|金币)|移除[^。；]{0,24}角色"
SAFE_BENEFITS = ("免费刷新", "额外金币", "获得金币", "简易装备", "获得装备", "提升伤害",
                 "伤害提高", "伤害增幅", "额外造成", "回复生命值", "经验", "治疗", "前台强度",
                 "后台强度", "速度增幅提高", "战利品晶矿", "生命值恢复", "回复小队生命",
                 "初始能量", "降低敌人属性")
EVENT_PRIORITIES = ("降低敌人属性", "初始能量提升", "免费刷新", "行动提前", "幸运一击率提升",
                    "幸运一击伤害提升", *SAFE_BENEFITS, "获得更多", "获得额外")
SIMPLE_ITEM_CHOICES = ("简易武装箱", "阿哈·简易武装箱", "为阿哈选择1件简易装备")
HALO_RISKS = (
    "熄火", "只能造成1", "变为", "无法", "献祭", "离场", "乱披风拳法", "优先施放普攻", "优先施放普通攻击",
    "自伤", "退回备战席", "同名角色不可上阵", "消耗自身生命", "损失生命", "失去生命",
    "扣除生命", "受到伤害提高", "受到伤害增加", "强度降低", "伤害分摊", "替罪羊", "薪火相传", "救世主", "闭关", "炼金术",
    "枯海行者", "风眼骑士", "共生战衣", "意志传承",
)
HALO_RISK_PATTERN = (
    r"(?:强制|只能|优先)(?:施放|使用)?(?:普通攻击|普攻)|"
    r"自身[^。；]{0,12}(?:扣除|消耗|流失)[^。；]{0,8}生命|"
    r"(?<!受到)(?<!承受)(?:伤害|暴击率|速度)(?:降低|下降|减少)"
)
HALO_DAMAGE = ("前台强度", "前/后台强度", "前后台强度", "伤害增幅", "施放战技", "暴击", "恢复能量",
               "速度增幅", "额外伤害", "真实伤害", "幸运一击", "商店刷2星", "商店内概率刷出2星",
               "自身复制", "自身的一个复制", "任一羁绊相同", "金币")
HALO_SUPPORT = ("治疗", "护盾", "回复生命", "延后倒计时", "倒计时延后", "减伤")
HALO_OUTPUT_HAZARDS = ("薪火相传", "共生战衣", "熄火", "卸下所有装备")
HALO_CAPACITY = r"占用([2-9二两三四五六七八九])(?:个)?(?:团队规模|人口|上阵位置)"


def _index(order: tuple[str, ...], value: str) -> int:
    return order.index(value) if value in order else len(order)


def _event_risky(text: str) -> bool:
    return any(term in text for term in EVENT_RISKS) or bool(re.search(EVENT_RISK_PATTERN, text))


def _risk_matches(text: str, words: tuple[str, ...], pattern: str) -> list[str]:
    matches = [f"风险词「{word}」" for word in words if word in text]
    if match := re.search(pattern, text):
        matches.append(f"风险正则「{match[0]}」")
    return matches


def _halo_capacity_available(card: HaloOptionCard, board: Board | None, text: str) -> bool:
    match = re.search(HALO_CAPACITY, text)
    if not card.uses_extra_capacity and match is None:
        return True
    total = 2
    if match:
        number = match[1].replace("两", "二")
        total = int(number) if number.isdecimal() else "一二三四五六七八九".index(number) + 1
    return board is not None and board.capacity - board.used >= total - 1


def _halo_output(slot: Slot) -> bool:
    return slot.unit.is_output or _name(slot.unit.name) in OUTPUTS


def _halo_candidate(slot: Slot) -> bool:
    return (slot.zone in ("front", "back") and slot.occupied and not slot.blocked
            and (slot.unit is None or not slot.unit.has_halo and _name(slot.unit.name) not in SPECIAL))


def _event_score(text: str, hp: int | None, *, exclusions: list[str]) -> int | None:
    normalized = (text.replace("消耗品", "").replace("未损失小队生命值", "")
                  .replace("已损失小队生命值", ""))
    safe_text = re.sub(r"敌人难度(?:降低|[-－−])[1-9]\d*|降低敌人难度", "", normalized)
    exclusions.extend(f"限制「{term}」" for term in INVESTMENT_RESTRICTIONS if term in text)
    exclusions.extend(_risk_matches(safe_text, EVENT_RISKS, EVENT_RISK_PATTERN))
    if match := re.search(INVESTMENT_RISK_PATTERN, text):
        exclusions.append(f"投资风险正则「{match[0]}」")
    if exclusions:
        return None
    score = sum(word in text for word in SAFE_BENEFITS)
    score += 12 * any(word in text for word in ("群攻", "小小巨人", "连击", "幻月游戏"))
    score += 9 * any(word in text for word in ("武装箱", "进阶装备", "免费刷新"))
    score += 6 * any(word in text for word in ("初始能量", "恢复能量", "回复小队生命", "我方恢复"))
    if re.search(r"我方(?:小队|全体|角色|队友)[^。；]{0,22}(?:恢复|回复|获得)[^。；]{0,20}能量", text):
        score += 6
    if re.search(r"(?:恢复|回复)\d+点?小队生命", text) and "最终首领战结束时" not in text:
        score += 10 if hp is not None and hp <= 65 else 5
    if safe_text != normalized:
        score += 12 if hp is not None and hp <= 55 else 7
    score += 3 * any(word in text for word in ("伤害增幅", "速度增幅", "提升伤害"))
    score += 3 * any(name in text for name in HERTA_LINEUP.preferences)
    score += bool(re.search(r"获得(?:\d+|[一二两三四五六七八九十]+)(个|件|金币)", text))
    return score


def _dialog_card_text(card: DialogCard) -> str:
    return f"{card.index}:{card.title or '未识别'}{'（未收录）' if card.uncollected else ''}"


def _decide_investment(state: DialogSnapshot, trace: _Decision) -> DialogAction:
    cards = {card.index: card for card in state.cards}
    groups = state.groups or tuple((index,) for index in sorted(cards))
    trace.info.append("投资分组 " + _items(
        f"组{group[0]}［{_items(_dialog_card_text(cards[i]) if i in cards else f'{i}:未识别' for i in group)}］"
        for group in groups
    ) + f"；收录优先={'是' if state.catalog_first else '否'}，可刷新={'是' if state.refresh_available else '否'}，"
        f"可跳过={'是' if state.can_skip else '否'}")
    is_environment = state.title == "投资环境"
    resolve = resolve_environment if is_environment else resolve_investment
    score_table = HERTA_ENVIRONMENT_SCORES if is_environment else HERTA_INVESTMENT_SCORES
    readable = {i: card for i, card in cards.items() if card.title.strip()}
    scores = {i: score_table[entry.name] for i, card in readable.items()
              if (entry := resolve(card.title)) is not None and entry.name in score_table}
    unmatched = readable.keys() - scores.keys()
    if is_environment:
        scores.update(dict.fromkeys(unmatched, -0.5))

    def score_text(index: int) -> str:
        if index not in readable:
            return f"{index}:未完整识别"
        if index in unmatched:
            value = "图鉴未匹配，按 -0.5 分" if is_environment else "图鉴未匹配"
        else:
            value = f"{scores[index]} 分"
        return f"{_dialog_card_text(cards[index])}={value}"

    indices = cards.keys() | {index for group in groups for index in group}
    trace.info.append("单卡评分 " + _items(map(score_text, sorted(indices))))
    ranked = []
    unsafe = set()
    for group in groups:
        if not all(index in scores for index in group):
            unsafe.add(group)
            trace.debug.append(f"投资组 {group}，组内卡名未全部确认")
            if len(group) > 1:
                trace.info.append(f"投资组 {group}，组评分=未完整识别")
            continue
        values = tuple(scores[index] for index in group)
        score = min(values) if min(values) < 0 else sum(values)
        if len(group) > 1:
            trace.info.append(f"投资组 {group}，组评分={score} 分")
        trace.debug.append(f"投资组 {group} {_items(cards[i].title for i in group)}，单卡评分={values}，组评分={score}")
        if score == -1:
            unsafe.add(group)
            continue
        ranked.append((score, -min(group), group))

    best = max(ranked, default=None)
    if state.refresh_available:
        if is_environment and (best is None or best[0] <= 1):
            reason = "没有安全环境" if best is None else f"当前最高分为 {best[0]} 分"
            return trace.choose(RefreshDialogAction(), "免费重选投资环境", reason)
        if not is_environment:
            available = (g for g in (state.refreshable_groups or groups) if best is None or g != best[2])
            refresh = tuple(sorted(available, key=lambda g: g not in unsafe))
            if refresh:
                reason = "没有安全投资组" if best is None else f"保留当前最高分组 {best[2]}（{best[0]} 分）"
                return trace.choose(RefreshDialogAction(refresh), f"刷新投资组 {_items(refresh)}", reason)
    if best is None:
        if not groups:
            return trace.choose(SkipDialogAction(), "停止投资点选", "未确认投资卡位")
        left = min(groups, key=min)
        return trace.choose(SelectDialogIndicesAction(left), f"选择最左组 {left}", "无安全候选且无法刷新，按最左项兜底")
    score, _, group = best
    return trace.choose(SelectDialogIndicesAction(group),
                        f"投资组 {_items(_dialog_card_text(cards[i]) for i in group)}",
                        f"查表最高分 {score} 分，同分取最左组")


def _encounter_rank(card: DialogCard) -> int:
    digits = "一二三四五六七八九"
    if match := re.fullmatch(r"遭遇其([一二三四五六七八九1-9])", card.title):
        number = match[1]
        return digits.index(number) + 1 if number in digits else int(number)
    return 10 if card.title in {"普通遭遇", "普通挑战", "稳妥迎战"} else 11


class HertaAutonomousStrategy:
    strategy_id = HIGH_HERTA
    display_name = "连击大黑塔"
    cores = HERTA_LINEUP.cores
    allow_dual_output = True
    reforgeable_items = BASIC | {RED_DIAMOND, BLUE_DIAMOND, *SMELT_ONLY, FINISHER}

    def __init__(self) -> None:
        self.formation_reached: bool
        self.opening_search_done: bool
        self.reset_match()

    def reset_match(self) -> None:
        self.formation_reached = False
        self.opening_search_done = False
        self._stopping_at_nine = False
        self._fillers_released = False
        self._search_threshold: int | None = None
        self._last_trace: _Decision | None = None
        self._last_prep_view: tuple[str, str, bool] | None = None
        self._last_options = None
        self._last_protection = None
        self._last_shop_stage: str | None = None
        self._level_ready_at: tuple[str, int | None] | None = None
        self._battle_stage: str | None = None
        self._battle_lost: bool | None = None
        self._reward_stages: set[str] = set()
        self._reward_battle = False
        self.core_halo: str | None = None
        self.pending_halo_check: str | None = None
        self.first_halo_stage: str | None = None
        self._reforge_charges = 0
        self._pending_finishers = 0
        self._terminal_wearers: dict[str, str] = {}
        self.inherited_gear: dict[str, list[str]] = {}
        self.emblem_conflicts: set[tuple[str, str]] = set()
        self.pending_recipes: set[tuple[str, str]] = set()
        self.core_three_confirmed = False
        self.core_star_conflict = False
        self.core_offer_stage = None
        self.reset_core_review()
        self.pending_core_merge = False
        self.basic_acquired: Counter[str] = Counter()
        self.basic_spent: Counter[str] = Counter()
        self._inventory_observed = False
        self.reset_supply()

    def should_read_equipment(self, slot: Slot, inventory: tuple[str, ...]) -> bool:
        if _name(slot.unit.name) in EQUIPMENT_TARGETS:
            return True
        return (slot.unit.equipment in (0, 1, 2) and self.emblem_wearer(slot)
                and any(item and item.endswith("星徽") and item not in (FLEET_EMBLEM, FOLLOW_UP_EMBLEM) for item in inventory))

    def record_loadout_sync(self, slot: Slot) -> None:
        if _name(slot.unit.name) == CORE:
            self.pending_core_merge = False

    def record_emblem_conflict(self, name: str, item: str) -> None:
        if item.endswith("星徽") and item not in (FLEET_EMBLEM, FOLLOW_UP_EMBLEM):
            self.emblem_conflicts.add((_name(name), item))

    def _release_badges(self, board, worn_gear):
        gear = dict(worn_gear)
        for name, items in tuple(self.inherited_gear.items()):
            seen = {item for slot in _owned(board, name) if slot.zone != "bench"
                    for item in _known_worn(slot, gear) or ()}
            for item in tuple(items):
                if item.endswith("星徽") and item not in CORE_EMBLEMS:
                    if item in seen or (name, item) in self.emblem_conflicts:
                        self.record_equipped(name, item)
                    seen.add(item)

    def defer_recipe(self, stage: str, item: str) -> None:
        self.pending_recipes.add((stage, item))

    def _inherit(self, successor: str, items) -> None:
        # 其他配方成品仍按分配表处理，不能触发交接拆装或绕过待冶炼条件。
        transferable = [item for item in items
                        if base_equipment_name(item) not in SMELT_ONLY
                        and base_equipment_name(item) not in EXTRA_GEAR
                        and item != COMBO_EMBLEM and base_equipment_name(item) != GRENADE
                        and (item != FLAG or successor in FLEX_OWNERS)]
        if transferable:
            self.inherited_gear.setdefault(successor, []).extend(transferable)

    def record_sale(self, name: str, successor: str | None, gear: tuple[str, ...]) -> None:
        returned = tuple(item for item in gear if item != "翻飞之币")
        items = (*returned, *self.inherited_gear.pop(_name(name), ()))
        if successor and items:
            self._inherit(successor, items)

    def record_disassembly(self, successor: str, items: tuple[str, ...]) -> None:
        if successor == "寒鸦":
            # 扳手会卸下整套装备。只有一双星航履交给寒鸦，其余按已确认的回包还给星期日。
            returned = list(items)
            boots = next((item for item in returned if base_equipment_name(item) == "星航履"), None)
            if boots is None:
                log.warning("星期日拆装回包未核实星航履，暂停向寒鸦交接")
                return
            returned.remove(boots)
            if returned:
                self._inherit("星期日", returned)
            items = (boots,)
        self._inherit(successor, items)

    def is_inherited_equipment(self, name: str, item: str) -> bool:
        return item in self.inherited_gear.get(_name(name), ())

    def record_equipped(self, name: str, item: str) -> None:
        owner = _name(name)
        self._terminal_wearers.pop(item, None)
        items = self.inherited_gear.get(owner)
        if items and item in items:
            items.remove(item)
            if not items:
                del self.inherited_gear[owner]

    def observe_inventory(self, inventory, worn_gear) -> None:
        physical = basic_equipment_counts((*inventory, *(item for _, gear in worn_gear for item in gear)))
        self.basic_acquired |= physical + self.basic_spent
        self._inventory_observed = True

    @property
    def acquired_basic_counts(self) -> tuple[tuple[str, int], ...]:
        return tuple(self.basic_acquired.items())

    def _acquired_counts(self, state: PrepSnapshot | DialogSnapshot | InventoryEquipSnapshot) -> Counter[str]:
        if state.acquired_basic_counts:
            return Counter(dict(state.acquired_basic_counts))
        # 接管前没有已核对的库存时，只按本次可见物品估算。预选的奖励不计入历史。
        if not self._inventory_observed and not self.basic_acquired:
            inventory = state.inventory if isinstance(state, InventoryEquipSnapshot) else state.inventory_items
            return basic_equipment_counts((*inventory, *(item for _, gear in state.worn_gear for item in gear)))
        return self.basic_acquired.copy()

    def record_equipment_reward(self, items) -> None:
        self.basic_acquired.update(basic_equipment_counts(items))

    def record_reforge(self, item: str) -> None:
        self.basic_spent.update(basic_equipment_counts((item,)))
        if item == FINISHER:
            self._pending_finishers = max(0, self._pending_finishers - 1)
        self._reforge_charges = max(0, self._reforge_charges - 1)

    def reset_supply(self) -> None:
        self.supply_items: dict[int, str] = {}
        self.supply_selected: set[int] = set()

    def prepare_supply(self, cards, attempted) -> None:
        if not attempted and not self.supply_selected and not any(c.selected for c in cards):
            self.supply_items.clear()

    def restore_supply_cards(self, cards: tuple[DialogCard, ...]) -> tuple[DialogCard, ...]:
        # 已选卡可能被遮住，只补回当前弹窗已识别过的装备。
        return tuple(replace(c, supply_item=self.supply_items[c.index])
                     if not c.supply_item and c.index in self.supply_items else c for c in cards)

    def remember_supply_items(self, cards: tuple[DialogCard, ...]) -> None:
        self.supply_items.update((c.index, c.supply_item) for c in cards if c.supply_item)

    def record_supply_selection(self, indices) -> None:
        self.supply_selected.update(indices)

    def finish_supply(self) -> None:
        self.record_equipment_reward(item for x in self.supply_selected
                                     for item in self.supply_items.get(x, "").split("、"))
        self.reset_supply()

    def record_halo_selection(self, stage: str, target: Slot, title: str) -> None:
        if target.unit and _name(target.unit.name) == CORE:
            self.core_halo = title
        self.first_halo_stage = None

    def consume_decision_trace(self) -> DecisionTrace | None:
        trace, self._last_trace = self._last_trace, None
        return trace.freeze() if trace is not None else None

    def _begin(self, stage: str, section: str) -> _Decision:
        self._last_trace = _Decision(stage, section)
        return self._last_trace

    @staticmethod
    def battle_roster(board: Board, worn_gear: dict[Point, tuple[str, ...]]) -> tuple[str, ...]:
        return tuple(
            _roster_text(sorted((s for s in board.slots if s.zone == zone), key=lambda s: s.index),
                         worn_gear=worn_gear)
            for zone in ("front", "back")
        )

    def reset_core_review(self, key=None) -> None:
        self.core_review_key = key
        self.core_review_rounds = 0
        self.core_low_streak = 0

    def mark_reward_node(self, stage: str | None) -> None:
        if not stage or stage in self._reward_stages or stage == self._battle_stage:
            return
        self._reward_stages.add(stage)
        if self._battle_lost:
            log.info(f"{stage} [连击大黑塔·有效战斗记录] 补给或奖励节点，保留 {self._battle_stage} 战败记录")

    def mark_battle(self, stage: str | None) -> None:
        # 奖励关也可能有出战、二次确认和节点结算。其结算通常不带节点号。
        self._reward_battle = stage in self._reward_stages
        if self._reward_battle:
            return
        if stage != self._battle_stage:
            self._battle_stage = stage
            self._battle_lost = None

    def record_node_result(self, stage: str | None, heading: str | None, *, labels=()) -> None:
        # 标题下的小字有时含节点号和关卡类型。缺少编号时用本局实际出战记录，编号矛盾时不推断。
        text = tuple(label.text for label in labels)
        stages = {n for value in text for n in re.findall(r"(?<!\d)[1-3]-[1-9]\d?(?!\d)", value)}
        if stage:
            stages.add(stage)
        kind = next((k for k in ("奖励", "补给", "首领", "遭遇", "战斗") if any(k in t for t in text)), None)
        if kind in ("奖励", "补给"):
            return
        if self._reward_battle or stage in self._reward_stages or not self._battle_stage:
            return
        lost = heading == "挑战结束" and (not stages or stages == {self._battle_stage})
        # 同一结算反复出现时，有任何矛盾都撤销战败判定。
        if self._battle_lost is False or self._battle_lost == lost:
            return
        self._battle_lost = lost
        raw = tuple(label.raw_text or label.text for label in labels)
        log.info(f"{self._battle_stage} [连击大黑塔·节点结算] 类型={kind or '未显示'}，标题区域OCR={raw}，"
                 f"标题={heading or '未确认胜负'}，结算节点={','.join(sorted(stages)) or '未显示'}，"
                 f"确认战败={lost}，战败许可={'生效' if lost else '无'}")

    def _previous_battle_lost(self, board: Board) -> bool:
        if not self._battle_lost:
            return False
        plane, node = _progress(board)
        if plane not in (2, 3):
            return False
        # 只跨过已核实的补给、奖励节点。漏读的战斗、遭遇或结算不能让更早的战败继续生效。
        while node > 1:
            node -= 1
            previous = f"{plane}-{node}"
            if previous not in self._reward_stages:
                return self._battle_stage == previous
        # 跨位面时仍须核实上一位面的首领节点。
        return node == 1 and any(board.final_node == bosses[-1] and self._battle_stage == bosses[plane - 2]
                                 for bosses in BOSS_STAGES.values())

    def _level_reason(self, board: Board) -> str:
        if _level_due(board):
            return f"{board.stage} 按节点升至 {board.level + 1} 级"
        reason = (f"上一场有效战斗 {self._battle_stage} 战败，免留 {INTEREST_CAP} 金" if self._previous_battle_lost(board)
                  else f"升级后仍保留至少 {INTEREST_CAP} 金")
        return f"{board.stage} 提前升至 {board.level + 1} 级，{reason}"

    def _finish_leveling(self, board: Board, price: int | None) -> None:
        """终局领完奖励、清仓并处理自然商店后再定级。不能把经验或报价漏读当成金币不足。"""
        if not _final(board) or board.level != 9:
            return
        if _short_for_level_ten(board, price):
            if not self._stopping_at_nine and self._last_trace:
                self._last_trace.info.append(f"终局停级 升10需{board.purchases_to_level * price}金，"
                                             f"当前{board.gold}金，按9级收官")
            self._stopping_at_nine = True
        if self._stopping_at_nine and _capacity(board) == 9 and _owned(board, "雪衣"):
            self._fillers_released = True

    @staticmethod
    def _final_nine_ready(board: Board | None) -> bool:
        if board is None or not _final(board) or board.level != 9 or _capacity(board) != 9:
            return False
        front, back = _deployment_rows(board)
        return _lineup_targets(board).issubset(front + back)

    def _tribbie_released(self, board: Board | None) -> bool:
        return self._stopping_at_nine and self._final_nine_ready(board)

    def _skip_tribbie_purchase(self, board: Board, price: int | None) -> bool:
        # 余额已不足且九人齐备时不再买缇宝，但完成自然商店前不解除已有主卡的出售保护。
        return (self._stopping_at_nine or _short_for_level_ten(board, price)) and self._final_nine_ready(board)

    @staticmethod
    def emblem_wearer(slot: Slot) -> bool:
        return slot.zone != "bench" and _name(slot.unit.name) not in {CORE, *GEAR_SUSTAINS, *SPECIAL}

    def _formed(self, board: Board) -> bool:
        return self.formation_reached or _first_boss(board) or _progress(board)[0] >= 2

    def _sync(self, board: Board, trace: _Decision) -> None:
        names = _names(board.slots)
        aoe, combo = names & FORMATION_AOE, names & FORMATION_COMBO
        if not self.formation_reached and {CORE, "花火"} <= names and len(aoe) >= 2 and len(combo) >= 2:
            self.formation_reached = True
            trace.info.append(f"开局过渡 -> 阵容成型，已集齐大黑塔、花火、群攻组件 {_items(sorted(aoe))}"
                              f" 与连击组件 {_items(sorted(combo))}")
        threshold = _opening_threshold(board)
        if threshold and threshold != self._search_threshold:
            self._search_threshold = threshold
            self.opening_search_done = False
        if self.opening_search_done or _progress(board) < (1, 3):
            return
        if self.formation_reached:
            reason = "阵容成型"
        elif threshold and board.front_count:
            field = _names(board.field)
            points = _transition_value(field, _capacity(board))[0]
            if points < threshold:
                return
            bonds = _items(f"{len(field & members)}{label}" for label, (members, tiers) in TRANSITION_RULES.items()
                           if len(field & members) >= min(tiers))
            reason = f"{bonds}，羁绊总分 {points} ≥ {threshold}"
        else:
            return
        self.opening_search_done = True
        trace.info.append(f"opening_search_done 锁定，命中 {reason}")

    def _log_prep_view(self, state: PrepSnapshot, board: Board, trace: _Decision) -> None:
        view = state.stage, state.mode, state.mode_confirmed
        if view != self._last_prep_view:
            self._last_prep_view = view
            names = _names(board.field)
            roles = "；".join(f"{label} {len(names & members)} 名（{_items(sorted(names & members))}）"
                             for label, members in (("连击", COMBO), ("群攻", AOE), ("生存位", SUSTAINS)))
            mode = {"normal": "高难", "overclock": "超频"}.get(state.mode, state.mode)
            experience = "/".join(map(str, board.exp)) if board.exp is not None else "未识别"
            population = f"{board.used}/{board.capacity}"
            capacity = _capacity(board)
            if capacity != board.capacity:
                population += f"（扣除固定伙伴后 {board.used - board.capacity + capacity}/{capacity}）"
            trace.info.append(f"节点概览 模式 {mode}{'' if state.mode_confirmed else '（待确认）'}，"
                              f"等级 {_known(board.level)}，经验 {experience}，金币 {_known(board.gold)}，"
                              f"血量 {_known(board.hp)}，人口 {population}；{roles}")

    def _log_prep_options(self, state: PrepSnapshot, board: Board, trace: _Decision,
                          exp: BuyExpAction | None, sales: tuple[Slot, ...]) -> None:
        deferred = state.deferred_ops
        deployment_status = ("两步调位待完成" if state.pending_moves else
                             "已延后" if "部署" in deferred and board.front_count else "可评估")
        options = (
            f"备战选项 奖励={'可领' if state.has_uncollected_rewards else '无'}，"
            f"经验={f'可买 {exp.times} 次' if exp else '暂缓'}，"
            f"部署={deployment_status}，拆装={'工具可用' if state.disassembly_tool_ready else '无可用工具'}，"
            f"可出售={_items(s.unit.name for s in sales)}，"
            f"商店={'已延后' if '商店' in deferred else '已读' if state.cached_shop else '待读'}，"
            f"配装={'已处理' if state.equip_done or '配装' in deferred else '待评估'}，"
            f"背包={_items(state.inventory_items)}，光环={'待选' if state.halo_preview else '无预览'}，"
            f"推进={state.advance_text or '待核对'}"
        )
        view = state.stage, options
        if self._last_options != view:
            self._last_options = view
            trace.info.append(options)
            if exp:
                trace.info.append(f"升本预算 当前{board.level}级，经验{board.exp}，计划{exp.times}次，"
                                  f"单价{state.experience_cost}金，余额{board.gold}金")
            elif board.stage in RESTRICTED_STAGES:
                trace.info.append("限消费节点，仅购买已展示商品，不刷新、不买经验")
            elif board.level == 8 and _progress(board)[0] in (2, 3):
                missing = LEVEL_NINE_REQUIRED - _names(board.slots)
                if missing:
                    trace.info.append(f"升9延后 缺少首张{_items(sorted(missing))}")
        for tool in state.consumables:
            if tool.name in PROJECTORS:
                count = f"剩余{tool.charges}次" if tool.charges is not None else "次数未确认，不计入可用次数"
                trace.info.append(f"{tool.name}位置{tool.point}，OCR 识别{count}")
        trace.info.append(_acquired_text(self._acquired_counts(state)))
        trace.debug.append(f"经验报价={_known(state.experience_cost)}，达到升本条件={bool(exp)}，"
                           f"已到固定节点={_level_due(board)}，上一场有效战斗失败={self._previous_battle_lost(board)}，"
                           f"延后操作={_items(sorted(deferred))}，待完成调位={_plan_text(state.pending_moves) or '无'}")

    @staticmethod
    def _pending_move(state: PrepSnapshot, board: Board, trace: _Decision, in_transition: bool) -> PrepAction:
        source, target = state.pending_moves[0]
        actual = {s.point: s for s in board.slots}
        current_source, current_target = actual.get(source.point), actual.get(target.point)
        if (current_source and current_target and current_source.unit and source.unit
                and current_source.unit.name == source.unit.name
                and current_source.unit.move_stars is not None
                and source.unit.move_stars in (None, current_source.unit.move_stars)
                and (source.point, target.point) not in state.failed_moves
                and (_can_move(board, current_source, current_target, population_fill=True)
                     if current_source.zone == "bench" and board.used < board.capacity
                     else _transition_move_allowed(board, current_source, current_target, fallback=True)
                     if in_transition else _can_move(board, current_source, current_target))):
            return trace.choose(MoveUnitAction(current_source, current_target),
                                _plan_text(((current_source, current_target),)), "完成两步保底换阵的第二步")
        trace.info.append(f"后续调位复核失败，计划{_slot_text(source)} {source.unit.move_stars}★ → {_seat(target)}，"
                          f"实际来源{current_source and current_source.unit}，目标占用{current_target and current_target.occupied}，"
                          f"目标锁定{current_target and current_target.blocked}")
        return trace.choose(AdvanceBoardAction(), "回退暂存调位", "第二步当前无法安全执行，先恢复原位")

    def decide_prep(self, state: PrepSnapshot) -> PrepAction:
        self._reforge_charges = state.reforge_charges
        if state.advance_text in NON_COMBAT_ADVANCE:
            self.mark_reward_node(state.stage)
        trace = self._begin(state.stage, "备战")
        final_node = "3-5" if state.mode_confirmed and state.mode == "overclock" else state.board.final_node
        board = replace(state.board, lineup=HERTA_LINEUP, final_node=final_node)
        self._log_prep_view(state, board, trace)
        self._sync(board, trace)
        formed, opening_done = self._formed(board), self.opening_search_done
        in_transition = _opening_transition(board, formed)
        cleanup = _opening_cleanup(board)
        full_opening = in_transition and not board.has_bench_space
        bench_text = _roster_text(s for s in board.slots if s.zone == "bench")
        trace.debug.extend((f"在场名单 {_roster_text(board.field)}", f"备战席名单 {bench_text}"))
        carriers = _fortune_carriers(state.inventory_items, state.worn_gear)
        deferred = state.deferred_ops
        first_halo = (board.stage.startswith("1-") and "光环" not in state.deferred_ops
                      and (state.halo_preview or state.advance_text in ("选择主角", "返回主角选择")))
        self.first_halo_stage = board.stage if first_halo else None
        early = board.stage in EARLY_STAGES
        shop_allowed = "商店" not in deferred and board.gold is not None
        tribbie_released = self._tribbie_released(board)
        cached = state.cached_shop
        same_batch = cached is not None and cached.stage == board.stage and cached.refreshes == state.refreshes_used
        buy = None
        if same_batch:
            self._check_core_offers(board, cached.offers, trace)
        if shop_allowed and same_batch:
            buy = _shop_purchase(board, cached.offers, formed, carriers=carriers,
                                 fillers_released=self._fillers_released,
                                 tribbie_released=self._skip_tribbie_purchase(board, state.experience_cost))
        can_merge = buy and not board.has_bench_space and _can_merge(buy, _owned(board, _name(buy.name)))
        merge = can_merge and not cleanup
        fill = ()
        if (not state.pending_moves and not board.has_bench_space and board.used < board.capacity
                and ("部署" not in deferred or full_opening and not board.front_count)):
            fill = (_population_plan(board, state.failed_moves, overflow=True, transition=True) if in_transition
                    else deployment(board, formed=formed, failed_moves=state.failed_moves, debug=trace.debug))
        sales = disposable_bench(board, formed=formed, blocked_points=state.blocked_sales,
                                 core_conflict=self.core_star_conflict,
                                 can_free_slot=bool(fill or merge), include_field=True,
                                 failed_moves=state.failed_moves, carriers=carriers, debug=trace.debug,
                                 fillers_released=self._fillers_released, tribbie_released=tribbie_released,
                                 worn_gear=state.worn_gear)
        # 买卖回执后重新按当前棋盘和余额判断。满席且无安全腾位办法时，允许升本增加人口。
        blocked_buy = buy is not None and not (board.has_bench_space or can_merge or fill or sales)
        ready = shop_allowed and same_batch and (
            not buy or blocked_buy or state.refreshes_used > 0 and not cached.unknown_columns)
        self._level_ready_at = (board.stage, board.level) if ready else None
        previous_loss = self._previous_battle_lost(board)
        if previous_loss:
            trace.info.append(f"战败许可 来源={self._battle_stage}，提前升级免留{INTEREST_CAP}金，"
                              f"非终局8级补首张刷新后至少留{LOSS_SEARCH_RESERVE}金，限消费节点仍禁升禁刷")
        exp = None
        if ready and not self._stopping_at_nine:
            exp = _exp_action(board, state.experience_cost, deferred, previous_loss=previous_loss)
            if (previous_loss and state.refreshes_used and board.level == 8 and not _final(board)
                    and LEVEL_NINE_REQUIRED <= _names(board.slots)):
                trace.info.append("战败搜牌 千冶·刃和寒鸦已集齐，停止搜牌，复核升 9 条件")
        self._log_prep_options(state, board, trace, exp, sales)
        if not board.has_bench_space:
            protected = tuple(line.partition("，出售排序键=")[0] for line in trace.debug if line.startswith("出售评估 "))
            demand = buy.name if buy else "待腾位"
            if (state.stage, demand, protected) != self._last_protection:
                self._last_protection = state.stage, demand, protected
                trace.info.append(f"满席核对 目标={demand}，可直接合星={bool(can_merge)}，"
                                  f"可让位={_items(map(_slot_text, sales))}，{_items(protected)}")
        else:
            self._last_protection = None

        if state.pending_moves:
            return self._pending_move(state, board, trace, in_transition)
        halo_ready = first_halo and (ready or state.refreshes_used > 0 or not shop_allowed) and not exp
        if halo_ready and CORE in _names(board.field):
            return trace.choose(EnterHaloAction(), "进入主角光环", "自然购买与升级已处理，大黑塔已在场")
        deploy_for_halo = halo_ready and bool(_owned(board, CORE))
        # 可合星时先保留副本，领奖后再开店。
        if not deploy_for_halo and not sales and merge and not exp and not state.has_uncollected_rewards:
            return trace.choose(OpenShopAction(), "打开商店", f"{buy.name}可直接合星，无需先卖副本")
        if not sales and fill:
            return trace.choose(MoveUnitAction(*fill[0], hold_step=len(fill) == 2, remaining=fill[1:]),
                                _plan_text(fill), "部署候补腾出备战空格")

        def sell(sale: Slot, reason: str) -> SellUnitAction:
            action = _sale_action(board, sale)
            trace.info.append(f"售前核对 {_slot_text(sale)} {sale.unit.stars}★，装备{sale.unit.equipment}件，"
                              f"空位{len(board.empty_bench)}，最低售价{action.minimum_price}")
            if action.inherit_to:
                reason += f"，交接装备给{action.inherit_to}"
            return trace.choose(action, f"出售{_slot_text(sale)}", reason)

        if full_opening and sales:
            return sell(sales[0], "过渡期满席，按角色保留顺序腾一格")
        if cleanup and sales:
            return sell(sales[0], "1-8 奖励前清仓，解除过渡羁绊保护后逐张复核")
        if sales and (board.has_bench_space or fill or merge) and board.front_count:
            return sell(sales[0], "常规清仓，无有效保护")
        consumable = _consumable_plan(state, board, formed=formed, trace=trace)
        if isinstance(consumable, UseConsumableAction) and consumable.item in PROJECTORS:
            return trace.choose(consumable, f"对{consumable.slot.unit.name}使用{consumable.item}",
                                "当前角色和投影仪次数已达到使用条件")
        need_space = not board.has_bench_space and bool(sales)
        if not in_transition and "部署" not in deferred and (restore := _restore_sparkle(board, state.failed_moves)) is not None:
            return trace.choose(MoveUnitAction(*restore), _plan_text((restore,)), "大黑塔接管前台1号位后优先让花火回到前台")
        if not first_halo and state.halo_preview and "光环" not in deferred:
            return trace.choose(EnterHaloAction(), "进入主角光环", "已看到待处理的光环预览")
        if state.has_uncollected_rewards and not need_space and not cleanup:
            return trace.choose(CollectRewardsAction(), "领取奖励", "先处理棋盘上可领取的武装箱或晶矿")
        if isinstance(consumable, UseConsumableAction) and consumable.item == PRIVILEGE_CARD:
            return trace.choose(consumable, f"对{consumable.slot.unit.name}使用{consumable.item}",
                                "打开选装，领取特权装备")
        if sales and early:
            if not board.front_count:
                opening_moves = deployment(board, formed=formed, failed_moves=state.failed_moves, debug=trace.debug)
                if any(target.zone == "front" for _, target in opening_moves):
                    source, target = opening_moves[0]
                    return trace.choose(MoveUnitAction(source, target, hold_step=len(opening_moves) == 2,
                                                       remaining=opening_moves[1:]),
                                        _plan_text(opening_moves), "前台无人，清仓前先确保有角色可出战")
            sale = sales[0]
            return trace.choose(SellUnitAction(sale), f"出售{_slot_text(sale)}", "开局出售阵容外角色，回笼金币")
        worn = dict(state.worn_gear)
        self._mark_finishers(board, state.inventory_items, worn)
        self._release_badges(board, state.worn_gear)
        if self.pending_core_merge and (merged := _consumable_target(board, CORE)):
            if f"穿戴核对:{merged.point}" not in deferred:
                return trace.choose(RunEquipAction(merged), f"核对{_slot_text(merged)}穿戴", "升星后重新确认主核星徽")
        names = _names(board.slots)
        field_names = _names(board.field)
        protected = _carrier_points(board, carriers) | _retained_reserves(
            board, names, released=self._fillers_released, crowded=not board.has_bench_space)
        for slot in _identified(board.slots):
            name = _name(slot.unit.name)
            if (slot.unit.equipment and (name in RETAINED_RESERVES or
                    slot.zone == "bench" and not sales and name not in STAR_TARGETS)
                    and (board.front_count or not in_transition)
                    and name not in SPECIAL | NON_CHARACTERS and _known_worn(slot, worn) is None
                    and "配装" not in deferred and f"穿戴核对:{slot.point}" not in deferred):
                return trace.choose(RunEquipAction(slot), f"核对{_slot_text(slot)}穿戴", "出售或交接前核实穿戴")
            if state.disassembly_tool_ready and slot.point in protected and (successor := _successor(name, field_names)):
                if action := _inherit_disassembly(slot, successor, state, worn, trace):
                    return action
        if sales:
            reason = ("备战席满，按最低保护等级腾一格" if not board.has_bench_space else "常规清仓，无有效保护")
            return sell(sales[0], reason)
        if exp:
            if blocked_buy:
                trace.info.append(f"满席无法安全腾位，先升本再核对 {buy.name}")
            return trace.choose(exp, "试买经验" if exp.probe else f"购买经验 {exp.times} 次",
                                f"核对当前商品后余额 {board.gold} 金，{self._level_reason(board)}")
        released = self._fillers_released
        if ready:
            self._finish_leveling(board, state.experience_cost)
        if self._fillers_released and not released:
            # 停级后重算补位保护，缇宝另外核对九人主力是否齐备。
            return self.decide_prep(state)

        if (not deploy_for_halo and buy and board.has_bench_space and formed and board.used == board.capacity
                and (not cleanup or not state.has_uncollected_rewards)):
            return trace.choose(OpenShopAction(), "打开商店", f"复核同批剩余目标 {buy.name}")
        if not full_opening and ("部署" not in deferred or not board.front_count or board.used < board.capacity):
            searching_opening = in_transition and _opening_threshold(board) is not None and not opening_done
            moves = deployment(board, formed=formed, searching_opening=searching_opening,
                               failed_moves=state.failed_moves, debug=trace.debug)
            if moves:
                source, target = moves[0]
                if target.zone == "bench" and (successor := _successor(_name(source.unit.name), names)):
                    if source.unit.removable_equipment and _known_worn(source, worn) is None:
                        if f"穿戴核对:{source.point}" not in deferred:
                            return trace.choose(RunEquipAction(source), f"核对{_slot_text(source)}穿戴", "换阵前确认继承装备")
                    if source.point in protected:
                        if action := _inherit_disassembly(source, successor, state, worn, trace):
                            return action
                upgrade = not in_transition and len(moves) == 2 and moves[1][0].unit.name == source.unit.name
                withdraw_core = in_transition and _name(source.unit.name) == CORE and target.zone == "bench"
                if in_transition:
                    reason = ("前台无人，先补可上阵角色" if not board.front_count
                              else "按可达羁绊总分调整过渡阵容，同分优先保留生存位")
                else:
                    reason = _move_reason(moves, upgrade)
                return trace.choose(MoveUnitAction(source, target, upgrade, len(moves) == 2, moves[1:],
                                                   allow_core_withdrawal=withdraw_core), _plan_text(moves), reason)
        else:
            trace.debug.append("部署已延后，保留当前阵容")
        if deploy_for_halo:
            raise CurrencyWarsUnavailable(f"{board.stage} 大黑塔仍在备战席且未找到安全上场方案，保留现场")
        if cleanup and state.has_uncollected_rewards:
            return trace.choose(CollectRewardsAction(), "领取奖励", "1-8 已处理可安全清仓的角色，再领取武装箱或晶矿")
        if cleanup and can_merge:
            return trace.choose(OpenShopAction(), "打开商店", f"{buy.name}可直接合星，无需先卖副本")
        if not in_transition and state.disassembly_tool_ready and board.has_bench_space:
            for slot in _identified(board.field):
                name = _name(slot.unit.name)
                if not slot.unit.equipment or f"拆装:{slot.point}" in deferred or name in SPECIAL:
                    continue
                target = _stronger_copy(board, slot, preserve_gear=False)
                if target and target.unit.equipment < slot.unit.equipment:
                    return trace.choose(DisassembleAction(slot, target), f"卸下{_slot_text(slot)}的装备",
                                        f"为同名 {target.unit.stars}★ 替换保留装备")
                if (name == "星期日" and "配装" not in deferred
                        and any(base_equipment_name(i) == "星航履" for i in _known_worn(slot, worn) or ())
                        and not _equipment_totals(state.inventory_items, ())["星航履"]):
                    crow = next((s for s in _owned(board, "寒鸦") if s.zone != "bench"), None)
                    gear = _known_worn(crow, worn) if crow else None
                    if gear is not None and len(gear) < 3 and "星航履" not in map(base_equipment_name, gear):
                        return trace.choose(DisassembleAction(slot, inherit_to="寒鸦"), "交接星航履",
                                            "寒鸦有空位，核实装备回包后将其他装备归还星期日")
        if "配装" not in deferred:
            for reserve in _owned(board, CORE):
                if (reserve.zone == "bench" and _known_worn(reserve, worn) is None
                        and f"穿戴核对:{reserve.point}" not in deferred):
                    return trace.choose(RunEquipAction(reserve), f"核对{_slot_text(reserve)}穿戴", "避免重复获取主核星徽")
            if state.equip_sync_needed and not state.equip_done:
                return trace.choose(RunEquipAction(), "核对穿戴", "在场角色的穿戴明细有变化")
            can_requip = not state.fast_mode or _equipment_boss(state.stage, state.mode, state.mode_confirmed)
            if (state.disassembly_tool_ready and (self.inherited_gear or can_requip or any(item in CORE_EMBLEMS for item in state.inventory_items))
                    and (blocked_loadout := _blocked_loadout(state, board, self.inherited_gear))):
                return trace.choose(DisassembleAction(blocked_loadout), f"卸下{_slot_text(blocked_loadout)}的装备",
                                    "已有可用核心装备，腾出满载的穿戴栏后重新配装")
            equipment = InventoryEquipSnapshot(
                board, state.inventory_items, state.worn_gear, mode=state.mode, fast_mode=state.fast_mode,
                unavailable_actions=state.unavailable_equip_actions, reforge_charges=state.reforge_charges,
                mode_confirmed=state.mode_confirmed, acquired_basic_counts=state.acquired_basic_counts,
            )
            equipment_trace = _Decision(state.stage, "背包配装")
            planned = self._plan_equipment(equipment, equipment_trace, preview=True)
            trace.debug.extend(equipment_trace.debug)
            if not isinstance(planned, SkipEquipAction) and (
                    not isinstance(planned, ReforgeItemAction)
                    or planned.item in (RED_DIAMOND, BLUE_DIAMOND) or consumable is None):
                return trace.choose(RunEquipAction(), "执行背包配装", "已找到可执行的背包配装操作")
        if isinstance(consumable, UseConsumableAction):
            return trace.choose(consumable, f"对{consumable.slot.unit.name}使用{consumable.item}",
                                "按顺位使用好运令牌并补充目标装备")
        if shop_allowed:
            if not same_batch:
                if self._last_shop_stage != board.stage:
                    reason = "首次开店核对当前商品"
                elif cached is None or cached.stage != board.stage:
                    reason = "本节点没有完整商品缓存，重读商店栏位"
                else:
                    reason = "刷新次数已变化，核对新一轮商品"
                return trace.choose(OpenShopAction(), "打开商店", reason)
            if buy and board.has_bench_space:
                return trace.choose(OpenShopAction(), "打开商店", f"缓存中有可买商品 {buy.name}")
            blind = cached.unknown_columns and not cached.offers
            if blind:
                trace.info.append("本批非空商品均未识别，暂停主动刷新，升级仍按余额判断")
            if not blind and not full_opening and not buy and _can_refresh(
                    board, cached.refresh_price, formed, opening_done, previous_loss=previous_loss):
                return trace.choose(OpenShopAction(), "打开商店", "当前搜牌目标和金币仍允许刷新")
            if buy:
                trace.info.append(f"备战席满，无法安全腾位收下{buy.name}，停止本批购买")
        if _level_due(board, allow_early=True):
            if not ready:
                trace.info.append("商店或余额未核实，本轮暂停升本和刷新")
            elif state.experience_cost and board.exp and board.exp_per_purchase > 0 and board.purchases_to_level:
                goal_cost = board.purchases_to_level * state.experience_cost
                reserve = 0 if _level_due(board) or previous_loss else INTEREST_CAP
                trace.info.append(f"升{board.level + 1}级还需 {board.purchases_to_level} 次、{goal_cost} 金，"
                                  f"需保留 {reserve} 金，当前金币 {_known(board.gold)}，本轮暂不买经验")
            else:
                trace.info.append("经验或报价未核实，本轮暂停升本")
        if (board.level or _capacity(board)) >= 8 and _equipment_boss(state.stage, state.mode, state.mode_confirmed):
            if late_missing := _boss_missing(board):
                trace.info.append(f"首领战复核 缺 {_items(late_missing)}")
        first_boss = _first_boss(board)
        missing = _boss_missing(board) if first_boss else ()
        if first_boss and (missing or (board.level or 0) < 6):
            targets, interest = _search_targets(board, formed, opening_done)
            minimum, budget = _refresh_budget(board, state.cached_shop.refresh_price if state.cached_shop else None,
                                              targets, interest)
            if "商店" in deferred:
                stopped = "商店操作已延后"
            elif buy and not board.has_bench_space:
                stopped = f"备战席满，未能安全腾位购买{buy.name}"
            elif minimum is not None:
                stopped = f"刷新至少需{minimum}金，当前{_known(board.gold)}金"
            else:
                stopped = budget
            exp_status = "，经验已延后或当前无法购买，将以现有等级应战" if (board.level or 0) < 6 else ""
            roster = f"缺 {_items(missing)}" if missing else "阵容主目标已达成"
            trace.info.append(f"首领战复核 {roster}，{stopped}{exp_status}，按现有阵容继续")
        if state.advance_text in NON_COMBAT_ADVANCE:
            return trace.choose(AdvanceBoardAction(), f"推进节点（{state.advance_text}）", "完成本节点允许的备战操作，进入非战斗阶段")
        if first_halo or state.advance_text in ("选择主角", "返回主角选择"):
            if "光环" in deferred:
                return trace.choose(AdvanceBoardAction(), "暂缓推进", "当前节点仍需处理已延后的主角光环")
            return trace.choose(EnterHaloAction(), "进入主角光环", "棋盘的推进入口要求先选择主角")
        if state.advance_text == "出战" or (state.advance_text or "").startswith("跳过"):
            if _final(board) and "配装" not in deferred:
                final_trace = _Decision(state.stage, "终局配装")
                action = self._plan_equipment(replace(equipment, before_battle=True), final_trace, preview=True)
                trace.info.extend(final_trace.info)
                if not isinstance(action, SkipEquipAction):
                    return trace.choose(RunEquipAction(before_battle=True), "终局配装", "常规备战结束，复核剩余散件")
            if not board.has_bench_space:
                trace.info.append("备战席没有空位，未找到可安全出售的角色")
            trace.info.append(f"出战前备战席 {bench_text}")
            return trace.choose(AdvanceBoardAction(), f"推进出战（{state.advance_text}）", "本轮备战没有更高优先级操作")
        return trace.choose(AdvanceBoardAction(), "核对推进按钮", "本轮备战无可执行操作，等待界面确认下一步")

    def _check_core_offers(self, board, offers, trace):
        if any(_core_offer(o) for o in offers):
            self.core_offer_stage = board.stage
            if self.core_three_confirmed or any(s.unit.stars == 3 for s in _owned(board, CORE)):
                trace.info.append("当前商店有大黑塔，撤销三星判定，回棋盘复核")
                self.core_three_confirmed = False
                self.core_star_conflict = True

    def decide_shop(self, state: ShopSnapshot) -> ShopAction:
        trace = self._begin(state.stage, "商店")
        self._last_shop_stage = state.stage
        board = replace(state.board, lineup=HERTA_LINEUP)
        self._sync(board, trace)
        columns = {o.column: f"{o.name}/{o.stars}★/{o.cost}金" for o in state.offers}
        columns.update({i: f"{name}（SPECIAL）" for i, name in state.special_columns})
        trace.info.append("商品栏 " + _items(
            f"{i + 1}:{columns.get(i, '空栏' if i in state.empty_columns else '未识别')}"
            for i in sorted(set(range(5)) | columns.keys())
        ) + f"；刷新费 {_known(state.refresh_price)} 金，当前金币 {_known(state.gold)}")
        formed, opening_done = self._formed(board), self.opening_search_done
        offers = tuple(o for o in state.offers if o.column not in state.unavailable_columns)
        self._check_core_offers(board, offers, trace)
        evaluated: dict[int, tuple[str, tuple | None]] = {}
        carriers = _fortune_carriers(state.inventory_items, state.worn_gear)
        unknown = set(range(5)) - columns.keys() - state.empty_columns
        buy = _shop_purchase(board, offers, formed, carriers=carriers, evaluated=evaluated,
                             fillers_released=self._fillers_released,
                             tribbie_released=self._skip_tribbie_purchase(board, state.experience_cost))
        # 首次进店和接管时先买完自然商品。主动刷新后仍可在集齐关键角色时立即升本。
        partial = bool(unknown and state.allow_partial)
        ready = board.gold is not None and (not unknown or partial) and (
            not buy or state.refreshes_used > 0 and not unknown)
        if partial:
            trace.info.append(f"本批忽略未识别栏位 {tuple(i + 1 for i in sorted(unknown))}，只购买已核实商品")
        self._level_ready_at = (board.stage, board.level) if ready else None
        if ready:
            self._finish_leveling(board, state.experience_cost)
        previous_loss = self._previous_battle_lost(board)
        exp_first = ready and not self._stopping_at_nine and _exp_action(
            board, state.experience_cost, frozenset(), previous_loss=previous_loss)
        targets, interest = _search_targets(board, formed, opening_done)
        minimum, budget = _refresh_budget(board, state.refresh_price, targets, interest, previous_loss=previous_loss)
        trace.debug.append(f"_search_targets={_items(sorted(targets))}，上一场有效战斗失败={previous_loss}，"
                           f"预算阈值={minimum if minimum is not None else '不刷新'}（{budget}）")
        trace.info.append(f"刷新预算 目标={_items(sorted(targets))}，"
                          f"最低余额={minimum if minimum is not None else '不刷新'}，{budget}")
        for o in state.offers:
            skipped = "已停用该栏" if o.column in state.unavailable_columns else "金币未识别"
            reason, key = evaluated.get(o.column, (skipped, None))
            result = ("跳过" if key is None else "入选" if o == buy and not exp_first
                      else "经验优先，暂缓购买" if exp_first else "顺位落后")
            if _name(o.name) in STAR_TARGETS and result != "入选":
                trace.info.append(f"商店判断 第{o.column + 1}栏{o.name}，{result}，{reason}")
            trace.debug.append(f"第 {o.column + 1} 栏 {columns[o.column]}，{result}，{reason}"
                               + (f"，排序键={key}" if key is not None else ""))
        for column, name in state.special_columns:
            trace.debug.append(f"第 {column + 1} 栏 {name}，SPECIAL拦截（玩家自定义开拓者名）")
        if board.gold is None:
            return trace.choose(CloseShopAction(), "关闭商店", "未核对当前金币")
        if exp_first:
            return trace.choose(CloseShopAction(), "关闭商店", f"刷新前先升级，{self._level_reason(board)}")
        if buy:
            if not board.has_bench_space and not _can_merge(buy, _owned(board, _name(buy.name))):
                return trace.choose(CloseShopAction(), "关闭商店", f"备战满，返回棋盘为 {buy.name} 腾位")
            if not state.refreshes_used:
                trace.info.append(f"自然商店优先购买 {buy.name}，回执后按余额复核同批商品和升本条件")
            return trace.choose(BuyShopOfferAction(buy, merge_purchase(board, buy)), f"购买 {columns[buy.column]}",
                                evaluated[buy.column][0])
        if unknown and not partial:
            return trace.choose(CloseShopAction(), "关闭商店", "商品栏未读全，返回棋盘重试，暂不升本或刷新")
        if partial and not state.offers:
            return trace.choose(CloseShopAction(), "关闭商店", "本批非空商品均未识别，暂停主动刷新")
        if not board.has_bench_space and _opening_transition(board, formed):
            return trace.choose(CloseShopAction(), "关闭商店", "过渡期满席，先返回棋盘腾一格")
        if not (formed or opening_done) and (threshold := _opening_threshold(board)):
            _, target = _transition_plan(board, state.failed_moves)
            points = _transition_value(target, _capacity(board))[0]
            trace.debug.append(f"过渡可达阵容 {_items(sorted(target))}，羁绊总分 {points}，停搜要求 {threshold}")
            if points >= threshold:
                return trace.choose(CloseShopAction(), "关闭商店", f"返回棋盘激活 {points} 分羁绊")
        if minimum is None:
            return trace.choose(CloseShopAction(), "关闭商店", budget)
        if board.gold < minimum:
            return trace.choose(CloseShopAction(), "关闭商店", f"刷新后预算不足，至少需 {minimum} 金（{budget}）")
        if self.first_halo_stage == board.stage and _owned(board, CORE):
            return trace.choose(CloseShopAction(), "关闭商店", "第一位面主动搜牌前先为大黑塔选择光环")
        return trace.choose(RefreshShopAction(), "刷新商店", f"当前阶段继续搜 {_items(sorted(targets))}")

    def _mark_finishers(self, board: Board, inventory, gear: dict) -> None:
        core = _primary_core(board)
        if core and not self.pending_core_merge and core.unit.equipment == 3 and _known_worn(core, gear):
            self._pending_finishers = inventory.count(FINISHER)

    def _plan_equipment(self, state: InventoryEquipSnapshot, trace: _Decision, *, preview=False) -> InventoryEquipAction:
        self._release_badges(state.board, state.worn_gear)
        self._mark_finishers(state.board, state.inventory, dict(state.worn_gear))
        blocked = {("craft", item) for stage, item in self.pending_recipes if stage == state.stage}
        if blocked:
            state = replace(state, unavailable_actions=state.unavailable_actions | blocked)
        return _inventory_equip_plan(state, trace, acquired=self._acquired_counts(state),
                                     inherited_gear=self.inherited_gear, conflicts=self.emblem_conflicts,
                                     formed=self._formed(state.board), pending_core_merge=self.pending_core_merge,
                                     smelt_finishers=self._pending_finishers,
                                     terminal_wearers={} if preview else self._terminal_wearers)

    def decide_inventory_equip(self, state: InventoryEquipSnapshot) -> InventoryEquipAction:
        self._reforge_charges = state.reforge_charges
        return self._plan_equipment(state, self._begin(state.stage, "背包配装"))

    def _reward_counts(self, state: DialogSnapshot, selected: tuple[str, ...],
                       trace: _Decision) -> tuple[Counter, Counter]:
        acquired = self._acquired_counts(state)
        acquired.update(basic_equipment_counts(selected))
        trace.info.append(_acquired_text(acquired))
        stock = _equipment_totals(state.inventory_items, ())
        stock[FINISHER] = max(0, stock[FINISHER] - self._pending_finishers)
        stock[GRENADE] += _equipment_totals((), state.worn_gear)[GRENADE]
        stock.update(map(base_equipment_name, selected))
        return acquired, stock

    def _decide_supply(self, state: DialogSnapshot, cards: tuple[DialogCard, ...], trace: _Decision) -> DialogAction:
        board = state.board
        released = self._tribbie_released(board)
        eligible = [c for c in cards if not c.selected and (c.supply_item or c.title)]
        observed = [c for c in state.cards if c.selected or c.index in state.attempted_indices]
        supplied_items = tuple(item for c in observed for item in c.supply_item.split("、") if item)
        acquired, stock = self._reward_counts(state, supplied_items, trace)
        third_plane = state.stage.startswith("3-")
        owned_names = _names(board.slots) if board else set()
        owned_names.update(_name(c.title) for c in observed)
        owned_names.update(state.pending_recruits)
        loadouts = _reward_loadouts(state)
        worn = _equipment_totals((), state.worn_gear)

        def supply_priorities():
            plan = _emblem_plan(stock, worn, self._reforge_charges, full=len(loadouts.get(CORE, ())) == 3)
            if third_plane:
                return _supply_gear_order(loadouts, stock, plan), _extra_rewards(loadouts, stock), (), None
            recruits = ()
            if state.stage.startswith("2-") and board:
                recruits = tuple(n for n in FOUR_COST_RECRUITS if n not in owned_names and not (released and n == "缇宝"))
            return (), set(), recruits, _early_equipment_order(loadouts, stock, acquired, plan, worn)

        gear_order, extras, recruits, early = supply_priorities()
        trace.debug.append(f"补给物资顺位={early or gear_order}，缺少四费={_items(recruits)}")
        if (state.refresh_available and (state.stage not in RESTRICTED_STAGES or state.supply_refresh_free)
                and not observed and not state.attempted_indices):
            shown = {base_equipment_name(item) for c in eligible for item in c.supply_item.split("、")}
            names = {_name(c.title) for c in eligible}
            if third_plane:
                wanted, visible = ("雪衣",), names
            elif early.shortages:
                wanted, visible = early.shortages[:1], shown
            elif shown.intersection((RED_DIAMOND, BLUE_DIAMOND)):
                wanted, visible = (), shown
            elif early.output:
                wanted, visible = ("折叠小刀",), shown
            elif early.need_battery:
                wanted, visible = ("光能电池",), shown
            elif recruits:
                wanted, visible = recruits, names
            else:
                wanted, visible = (FLOWER,), shown
            if wanted and visible.isdisjoint(wanted):
                return trace.choose(RefreshDialogAction(), "刷新补给", f"候选没有 {_items(wanted)}")

        def supply_rank(card: DialogCard) -> tuple:
            name = _name(card.title)
            needed = name in STAR_TARGETS and (board is None or _needs_upgrade(board, name))
            if name == "缇宝" and name in owned_names and (not board or not _chase_tribbie(board)):
                needed = False
            items = tuple(base_equipment_name(item) for item in card.supply_item.split("、"))
            if third_plane:
                rank = min((_index(gear_order, item), item not in extras) for item in items)
            else:
                rank = min(map(early.rank, items))
                if name in recruits:
                    rank = min(rank, (5, recruits.index(name)))
            return (not (third_plane and name == "雪衣"), rank, released and name == "缇宝", not needed,
                    _index(DIALOG_PREFERENCES, name), min(_index(SUPPLY_ITEMS, item) for item in items),
                    not card.supply_front, card.index)

        remaining = max(0, state.selection_count - len(observed))
        scored = sorted(((supply_rank(card), card) for card in eligible), key=lambda pair: pair[0])
        trace.debug.extend(f"{_dialog_card_text(card)}，补给排序键={key}" for key, card in scored)
        ranked = [card for _, card in scored]
        if remaining > 1:
            # 首张直接采用已记录的排序，后续每张按上一次预选更新缺口。
            ranked = ranked[:1]
            while len(ranked) < min(remaining, len(scored)):
                chosen = ranked[-1]
                eligible.remove(chosen)
                owned_names.add(_name(chosen.title))
                if chosen.supply_item:
                    items = chosen.supply_item.split("、")
                    acquired.update(basic_equipment_counts(items))
                    stock.update(map(base_equipment_name, items))
                gear_order, extras, recruits, early = supply_priorities()
                ranked.append(min(eligible, key=supply_rank))
        others = [c for c in cards if c not in ranked and not c.selected]
        if others and remaining and not any(c.title or c.supply_item for c in state.cards):
            left = sorted(others, key=lambda c: c.index)
            return trace.pick(tuple(left[:remaining]), "剩余补给均未识别，按最左项兜底")
        trace.debug.extend(f"{_dialog_card_text(c)}，兜底靠中距离={abs(c.index - 960)}" for c in others)
        choices = [*ranked, *sorted(others, key=lambda c: (abs(c.index - 960), c.index))]
        if not choices or not remaining:
            return trace.pick((), "补给名额已满或没有剩余候选")
        return trace.pick(tuple(choices[:remaining]), "按当前缺失的物资顺位与阵容角色顺位选择补给")

    def decide_dialog(self, state: DialogSnapshot) -> DialogAction:
        title, page = state.title, state.page
        trace = self._begin(state.stage, title)
        if (title in ("投资环境", "投资策略", "请选择投资策略")
                and page not in (Page.TREASURY, Page.DANCE, Page.RANGER, Page.DRAGON_BOND,
                                 Page.DRAGON_CLEANSE, Page.SVAROG_MODIFICATION, Page.GARDEN, Page.HACK)):
            return _decide_investment(state, trace)
        restricted = state.stage in RESTRICTED_STAGES
        cards = tuple(c for c in state.cards if c.index not in state.attempted_indices
                      and (not restricted or c.price == 0 or c.price is None and page != Page.SVAROG_MODIFICATION))
        dialog_board = state.board
        order = DIALOG_PREFERENCES
        trace.info.append("候选 " + _items(
            _dialog_card_text(c) + (f"/{c.supply_item}" if c.supply_item else "")
            + (f"/{c.price}金" if c.price is not None else "") + ("（已选）" if c.selected else "")
            for c in state.cards
        ) + (f"；领取按钮 {'可用' if state.claim_point is not None else '未识别'}" if page == Page.TREASURY else ""))
        for card in state.cards:
            risks = _risk_matches(card.effect_text, EVENT_RISKS, EVENT_RISK_PATTERN)
            trace.debug.append(f"{_dialog_card_text(card)} 效果={card.effect_text or '未读到'}，"
                               f"费用={_known(card.price)}，风险={_items(risks)}，"
                               f"已选={card.selected}，已尝试={card.index in state.attempted_indices}")

        def preference(card: DialogCard) -> tuple[int, int]:
            return _index(order, _name(card.title)), card.index

        def skip(reason: str) -> DialogAction:
            return trace.choose(SkipDialogAction(), "跳过" if state.can_skip else "停止点选", reason)

        def select(eligible, key, reason: str, *, excluded="不符合当前选择规则") -> DialogAction:
            ranked = [(key(card), card) for card in eligible]
            for card in cards:
                entry = next((rank for rank, option in ranked if option == card), None)
                trace.debug.append(f"{_dialog_card_text(card)}，"
                                   + (f"排序键={entry}" if entry is not None else f"排除：{excluded}"))
            if ranked:
                return trace.pick((min(ranked, key=lambda entry: entry[0])[1],), reason)
            return skip("没有读到符合选择规则的候选")

        def click(point: Point, description: str, reason: str) -> DialogAction:
            trace.debug.append(f"界面操作坐标={point}")
            return trace.choose(ClickDialogPointAction(point, description), description, reason)

        if restricted and not cards and any(c.index not in state.attempted_indices for c in state.cards):
            return skip("限消费节点没有确认免费的候选")
        if page == Page.TREASURY:
            if state.claim_point is not None:
                return click(state.claim_point, "领取珠珠鱼宝库", "已确认宝库领取按钮")
            return skip("未核对到宝库领取按钮")
        if page == Page.DANCE:
            dancers = tuple(dict.fromkeys((*HERTA_LINEUP.dancers, *order)))
            remaining = max(0, min(2, state.selection_count) -
                            sum(c.selected or c.index in state.attempted_indices for c in state.cards))
            def dance_rank(card: DialogCard) -> tuple[int, int]:
                return _index(dancers, _name(card.title)), card.index

            choices = sorted((c for c in cards if not c.selected), key=dance_rank)
            trace.debug.extend(f"{_dialog_card_text(c)}，共舞排序键={dance_rank(c)}" for c in choices)
            trace.debug.append(f"共舞剩余选择数={remaining}")
            reason = "按共舞角色顺位补足名额" if choices and remaining else "共舞名额已满或暂无剩余候选"
            return trace.pick(tuple(choices[:remaining]), reason)
        if page == Page.RANGER:
            return select(cards, preference, "按阵容角色顺位选择候选")
        if page == Page.DRAGON_BOND:
            combo = tuple(c for c in cards if c.title == "连击")
            return select(combo or (cards if not state.can_skip else ()), lambda c: c.index,
                          "优先激活连击羁绊" if combo else "不可跳过兜底，选最靠前的羁绊", excluded="不是连击羁绊")
        if page == Page.DRAGON_CLEANSE:
            return select(cards, lambda c: c.index, "优先净化最靠前的词条")
        if page == Page.SVAROG_MODIFICATION:
            free = tuple(c for c in cards if c.price == 0)
            return select(free, lambda c: c.index, "优先选择明确免费的改装", excluded="改装收费或报价不明")
        if page in (Page.GARDEN, Page.HACK):
            def rank(card):
                text = card.effect_text
                benefit = next((i for i, word in enumerate(EVENT_PRIORITIES) if word in text),
                               len(EVENT_PRIORITIES) + 1)
                if benefit > len(EVENT_PRIORITIES) and re.search(
                        r"我方(?:小队|全体|前台|后台)[^，。！？]{1,20}(?:提升|提高|增加)\d", text):
                    benefit -= 1
                return _event_risky(text), benefit, card.index
            return select((c for c in cards if c.effect_text), rank, "先避开风险，再按正向效果优先级和栏位排序",
                          excluded="未读到效果，无法判断风险")
        if title == "补给阶段":
            self.mark_reward_node(state.stage)
            return self._decide_supply(state, cards, trace)
        if title == "遭遇节点":
            matched = tuple(c for c in cards if _encounter_rank(c) < 11) or cards
            if matched:
                return select(matched, lambda c: (_encounter_rank(c), c.index),
                              "优先选序号小的已识别遭遇，其次普通遭遇，再按栏位兜底",
                              excluded="已有识别更完整的遭遇选项")
            if state.can_skip:
                return skip("未读到遭遇候选，使用离开入口")
            if state.fallback_point is not None:
                return click(state.fallback_point, "左侧遭遇", "不可跳过且未读到候选，核对左侧默认位置")
            return skip("未读到遭遇候选或可用的兜底位置")
        if title == "4费聘用书":
            def four_cost_rank(card: DialogCard) -> tuple:
                name = _name(card.title)
                if name in FOUR_COST_RECRUITS:
                    owned = _owned(dialog_board, name) if dialog_board else ()
                    pending = state.pending_recruits.count(name)
                    if not owned and not pending:
                        return (0, FOUR_COST_RECRUITS.index(name), card.index)
                    if ((name != "缇宝" or dialog_board and _capacity(dialog_board) >= 10)
                            and all(s.unit.stars == 1 for s in owned) and len(owned) + pending < 3):
                        return (1, FOUR_COST_RECRUITS.index(name), card.index)
                return (2, name in SPECIAL, name not in SUSTAINS, card.index)

            released = self._tribbie_released(dialog_board)
            eligible = tuple(c for c in cards if not (released and _name(c.title) == "缇宝"))
            return select(eligible, four_cost_rank, "四费按千冶·刃、寒鸦、缇宝先补首张再追二星")
        if title == "专家邀请函" or "招募" in title or "聘用" in title:
            return select(cards, lambda c: (_name(c.title) in SPECIAL, _index(order, _name(c.title)),
                                            _name(c.title) not in SUSTAINS, c.index),
                          "优先普通角色，再按阵容顺位、生存位和栏位排序")
        if title == "星徽秘典":
            emblems = tuple(c for c in cards if c.title.endswith("星徽"))
            owned = _equipment_totals(state.inventory_items, state.worn_gear)
            if preferred := tuple(c for c in emblems if c.title in CORE_EMBLEMS and not owned[c.title]):
                return select(preferred, lambda c: (_index(CORE_EMBLEMS, c.title), c.index), "优先选择大黑塔输出星徽")
            if state.can_skip:
                return skip("当前没有缺少的大黑塔专属输出星徽")
            if not emblems and state.fallback_point is not None:
                return click(state.fallback_point, "详情上方的星徽", "未核对到星徽标题，按详情按钮位置兜底")
            return select(emblems or cards, lambda c: (bool(owned[c.title]), c.title in CORE_EMBLEMS, c.index),
                          "不可跳过，优先尚未持有的星徽",
                          excluded="未识别为星徽")
        consumable = state.consumable_item or title
        if consumable in (FORTUNE_TOKEN, PRIVILEGE_CARD):
            priorities = _consumable_reward_order(state, consumable)
            names = Counter(base_equipment_name(c.title) for c in cards)

            def reward_rank(card):
                item = base_equipment_name(card.title)
                known = item in priorities or item in BOX_EQUIPMENT_ORDER
                return (_index(priorities, item), _index(BOX_EQUIPMENT_ORDER, item),
                        not known and names[item] > 1, card.index)

            return select((c for c in cards if c.title), reward_rank,
                          f"优先选择 {_items(priorities)}，缺少时按武装箱顺位和可识别候选选择")
        if title == "选择装备" or "武装箱" in title or "阿哈" in title:
            selected = tuple(c.title for c in state.cards if c.selected or c.index in state.attempted_indices)
            acquired, stock = self._reward_counts(state, selected, trace)
            if not cards and state.fallback_point is not None:
                return click(state.fallback_point, "详情上方的奖励", "未读到奖励标题，按详情按钮位置兜底")
            loadouts = _reward_loadouts(state)
            if title in SIMPLE_ITEM_CHOICES:
                worn = _equipment_totals((), state.worn_gear)
                plan = _emblem_plan(stock, worn, self._reforge_charges, full=len(loadouts.get(CORE, ())) == 3)
                early = _early_equipment_order(loadouts, stock, acquired, plan, worn)
                return select((c for c in cards if not c.selected),
                              lambda c: (early.rank(base_equipment_name(c.title), supply=False),
                                         _index(BOX_EQUIPMENT_ORDER, base_equipment_name(c.title)), c.index),
                              "按星徽缺料、主核缺口、永动机、生命之花和本局获取数选择散件")
            if "进阶武装箱" in title or "进阶装备" in title:
                regular = _reward_products(loadouts, stock)
                extras = _extra_rewards(loadouts, stock)
                return select((c for c in cards if not c.selected),
                              lambda c: (_index(regular, base_equipment_name(c.title)),
                                         base_equipment_name(c.title) not in extras,
                                         _index(BOX_EQUIPMENT_ORDER, base_equipment_name(c.title)), c.index),
                              "优先补齐规范配装，再选有穿戴对象的进阶装备")
            return select(cards, lambda c: (_index(order, _name(c.title)),
                                           _index(BOX_EQUIPMENT_ORDER, base_equipment_name(c.title)), c.index),
                          "按阵容角色和装备优先级选择奖励")
        if title in ("请选择主角", "选择主角"):
            return select(cards, lambda c: (_index(HALO_FRONT, _name(c.title)), c.index),
                          "优先核心及其他前台成员")
        ranked = []
        for card in cards:
            exclusions: list[str] = []
            score = _event_score(card.title + card.effect_text, state.board.hp if state.board else None,
                                 exclusions=exclusions)
            key = score, -card.index
            trace.debug.append(f"{_dialog_card_text(card)}，得分={_known(score)}，排序键={key}，"
                               f"排除理由={_items(exclusions)}")
            if score is not None and score > 0:
                ranked.append((*key, card))
        if ranked:
            return trace.pick((max(ranked)[-1],), "正向效果得分最高")
        if state.can_skip:
            return skip("没有读到正向的安全选项")
        return select(tuple(c for c in cards if not _event_risky(c.effect_text)) or cards, lambda c: c.index,
                      "不可跳过兜底，优先选效果文本未命中风险的最靠前选项", excluded="效果命中风险")

    def decide_halo_target(self, state: HaloTargetSnapshot) -> HaloTargetAction:
        trace = self._begin(state.stage, "光环角色")
        board = replace(state.board, lineup=HERTA_LINEUP)
        trace.info.append(f"授予对象候选 {_items(_slot_text(s) for s in (*state.candidates, *state.fallback_unidentified))}")
        ranked = []
        rows = _preferred_rows(board)
        for slot in state.candidates:
            if not slot.unit or not _halo_candidate(slot) or slot.point in state.excluded:
                trace.debug.append(f"{_slot_text(slot)}，排除：已授予、非可用在场卡位、特殊角色或处于排除清单")
                continue
            key = (slot.unit.name == board.core, _name(slot.unit.name) == "千冶·刃",
                   _halo_output(slot), _slot_priority(board, slot.unit, slot.zone, rows), slot.zone == "front", -slot.index)
            ranked.append((key, slot))
            trace.debug.append(f"{_slot_text(slot)}，光环角色排序键={key}")
        fallbacks = tuple(s for s in state.fallback_unidentified if s.point not in state.excluded
                          and _halo_candidate(s))
        trace.debug.extend(f"{_slot_text(s)}，{'占位已核对，可兜底' if s in fallbacks else '排除：卡位不可用'}"
                           for s in state.fallback_unidentified)
        if ranked:
            key, best = max(ranked, key=lambda pair: pair[0])
            core, blade, output, *_ = key
            reason = ("优先核心" if core else "核心不可用，优先千冶·刃" if blade else
                      "按输出顺位授予" if output else "按可用角色顺位授予")
            return trace.choose(SelectHaloTargetAction(best), _slot_text(best), reason)
        if fallbacks:
            return trace.choose(SelectHaloTargetAction(fallbacks[0]), _slot_text(fallbacks[0]),
                                "未识别到可用角色，使用已核对占位的在场卡位兜底")
        return trace.choose(None, "暂不授予光环", "未核对到尚可授予光环的在场角色")

    def decide_halo_option(self, state: HaloSnapshot) -> HaloOptionAction:
        trace = self._begin(state.stage, "光环词条")
        required = True if state.stage.startswith("1-") else False if state.stage.startswith("2-") else None
        provided = state.candidates or ((state.target,) if state.target else ())
        candidates = tuple(s for s in provided if _halo_candidate(s))
        outputs = {s for s in candidates if s.unit and _halo_output(s)}
        roles = "任选" if required is None else "主 C" if required else "辅助"

        def title(card: HaloOptionCard) -> str:
            return f"{card.index + 1}:{card.title or '未识别'}"

        def select(card, target, reason):
            return trace.choose(SelectHaloOptionAction(card.index, target), f"{title(card)} → {_slot_text(target)}", reason)

        trace.info.append("光环卡 " + _items(
            f"{title(c)}（{'占额外人口' if c.uses_extra_capacity else '不占额外人口'}）" for c in state.options
        ) + f"；刷新报价 {_known(state.refresh_price)}，余次 {_known(state.refresh_remaining)}，"
            f"光环金币 {_known(state.gold)}，可跳过={'是' if state.can_skip else '否'}，本位面要求 {roles}")
        trace.debug.append(f"授予对象候选 {_items(_slot_text(s) for s in candidates)}")

        ranked = []
        refreshable = []
        forced_cards = []
        other_cards = []
        for card in state.options:
            entry = resolve_halo(card.title)
            if entry is None:
                trace.debug.append(f"{title(card)}，未匹配图鉴，禁止授予")
                if card.title.strip():
                    refreshable.append(((), card))
                continue
            name = entry.name
            score = HERTA_HALO_SCORES[name]
            if score < 0:
                trace.debug.append(f"{title(card)}，排除理由=策略禁用（{score} 分）")
                refreshable.append(((False,), card))
                continue

            allowed_names = HERTA_HALO_ROLES.get(name, ())
            plane_ok = not allowed_names or required is None or (allowed_names == (CORE,)) == required
            effect = re.sub(r"\s|[*＊]", "", entry.effect)
            text = f"{name}。{effect}"
            has_space = _halo_capacity_available(card, state.board, effect)
            can_pay = "炼金术" not in name or state.gold is not None and state.gold >= 20
            output_hazard = any(term in text for term in HALO_OUTPUT_HAZARDS)
            eligible = (s for s in candidates if s.unit and _name(s.unit.name) in allowed_names
                        and not (output_hazard and s in outputs))
            target = min(eligible, key=lambda s: (
                allowed_names.index(_name(s.unit.name)), -(s.unit.stars or 0), s.zone != "front", s.index,
            ), default=None)
            exclusions = [reason for excluded, reason in (
                (score <= 0, "图鉴未匹配或评分不为正"),
                (not plane_ok, f"位面要求{roles}光环"),
                (target is None, "推荐角色没有可用卡位"),
                (not has_space, "额外人口不足"),
                (not can_pay, "炼金术至少需要 20 金币"),
            ) if excluded]
            trace.debug.append(f"{title(card)} 图鉴效果={effect}，策略评分={score}，"
                               f"对象={_slot_text(target) if target else '无'}，排除理由={_items(exclusions)}")
            if not exclusions:
                ranked.append((score, card, target))
            viable = has_space and can_pay
            refreshable.append(((True, plane_ok, viable, target is not None, score), card))
            if viable:
                forced_cards.append((card, entry, score, text, output_hazard))
                if not plane_ok:
                    other_cards.append((score, card))

        if ranked:
            score, card, target = max(ranked, key=lambda item: (item[0], -item[1].index))
            return select(card, target, f"可选词条中评分最高（{score} 分），立即停止刷新")

        if state.probe_only:
            return SkipHaloAction()

        # 空白栏无法核对刷新回执，也不能因此刷掉另一栏保留的高分词条。
        if other_cards and len(state.options) > 1:
            _, kept = max(other_cards, key=lambda pair: (pair[0], -pair[1].index))
            refreshable = [(key, card) for key, card in refreshable if card != kept]

        limit = min(10, state.refresh_limit)
        if state.attempt_round >= limit:
            refresh_block = f"已达刷新上限 {limit}"
        elif state.refresh_remaining == 0:
            refresh_block = "刷新余次为 0"
        elif state.refresh_price is None or state.gold is None or state.refresh_price < 0:
            refresh_block = "刷新报价或光环金币未核对"
        elif state.stage in RESTRICTED_STAGES and state.refresh_price > 0:
            refresh_block = "限消费节点禁止付费刷新光环"
        elif state.refresh_price > state.gold:
            refresh_block = "光环金币不足"
        elif refreshable:
            _, card = min(refreshable, key=lambda item: (item[0], item[1].index != state.attempt_round % 2))
            return trace.choose(RefreshHaloAction(card.index), f"刷新 {title(card)}",
                                "两侧均不可选，优先刷新潜力较低的一侧")
        else:
            refresh_block = "没有核对到可刷新的卡标题"
        trace.debug.append(f"本轮停止刷新：{refresh_block}")
        if required is not None:
            free = tuple(s for s in candidates if s.unit and _name(s.unit.name) not in NON_CHARACTERS)
            if not required:
                # 只有实盘确认原光环且评分严格提升时，才可向执行层申请替换。
                old = self.core_halo
                for card, entry, score, _, hazard in sorted(forced_cards, key=lambda row: (-row[2], row[0].index)):
                    if hazard or HERTA_HALO_ROLES.get(entry.name) != (CORE,):
                        continue
                    for core in provided:
                        if (not core.unit or _name(core.unit.name) != CORE or core.blocked
                                or not core.occupied or core.zone not in ("front", "back")):
                            continue
                        if core in free and not old:
                            return select(card, core, f"{refresh_block}，大黑塔尚无光环")
                        if core.unit.has_halo and old in HERTA_HALO_SCORES and score > HERTA_HALO_SCORES[old]:
                            return trace.choose(SelectHaloOptionAction(card.index, core, replaces=old),
                                                f"{title(card)} → {CORE}", f"{refresh_block}，评分高于原光环《{old}》")
            choices = []
            for card, entry, score, _, hazard in forced_cards:
                safe = tuple(s for s in free if not (hazard and s in outputs)
                             and (required or _name(s.unit.name) != CORE))
                if not safe:
                    continue
                core = tuple(s for s in safe if _name(s.unit.name) == CORE)
                choices.append(((bool(core), score, -card.index), card, core or safe))
            if choices:
                _, card, targets = max(choices, key=lambda row: row[0])
                return select(card, random.choice(targets), f"{refresh_block}，按最高分安全兜底")
            return trace.choose(SkipHaloAction(), "停止点选", f"{refresh_block}，无安全对象或词条，禁止跳过")

        if state.can_skip:
            return trace.choose(SkipHaloAction(), "跳过光环", f"{refresh_block}，没有可选词条")

        fallback = []
        for card, entry, score, text, output_hazard in forced_cards:
            risks = _risk_matches(text, HALO_RISKS, HALO_RISK_PATTERN)
            transfer_risks = any(word in text for word in ("不可脱下", "不可修改", "重选主角光环"))
            difficulty = entry.difficulty_delta
            benefits = sum(word in text for word in (*HALO_DAMAGE, *HALO_SUPPORT))
            safe = not risks and difficulty <= 5
            tier = (0 if score == 0 and safe else
                    1 if score > 0 and safe and difficulty == 0 and not transfer_risks else 2)
            for target in candidates:
                if target.unit is None:
                    if tier != 0:
                        continue
                elif output_hazard and target in outputs:
                    continue
                key = (tier, len(risks), difficulty, -score, -benefits, card.index,
                       target.unit is None, target.unit is not None and _name(target.unit.name) == CORE,
                       target in outputs, target.index)
                fallback.append((key, card, target))
            trace.debug.append(f"{title(card)} 兜底档={tier}，风险={_items(risks)}，敌人难度={_known(difficulty)}")

        if fallback:
            _, card, target = min(fallback, key=lambda item: item[0])
            return select(card, target, f"{refresh_block}且不可跳过，按安全优先级兜底")
        return trace.choose(SkipHaloAction(), "停止点选", f"{refresh_block}且不可跳过，没有允许授予的词条与角色")

    def decide_overflow(self, state: OverflowSnapshot) -> OverflowAction:
        trace = self._begin(state.stage, "备战席溢出")
        board = replace(state.board, lineup=HERTA_LINEUP)
        # 溢出弹窗有时只能读到备战席，成型状态仍由完整棋盘同步。
        if any(s.zone != "bench" for s in board.slots):
            self._sync(board, trace)
        available = replace(board, slots=tuple(
            replace(s, blocked=True) if s.point in state.blocked_points and s.zone == "bench" else s
            for s in board.slots
        ))
        formed = self._formed(board)
        # 溢出弹窗没有商品快照，不能绕过本节点的自然商店核对。
        exp = None
        if (not state.optional and not self._stopping_at_nine and board.stage not in EARLY_STAGES
                and self._level_ready_at == (board.stage, board.level) and "商店" not in state.deferred_ops):
            exp = _exp_action(board, state.experience_cost, state.deferred_ops,
                              previous_loss=self._previous_battle_lost(board))
        carriers = _fortune_carriers(state.inventory_items, state.worn_gear)
        moves = _population_plan(available, state.failed_moves, overflow=True,
                                 transition=_opening_transition(board, formed))
        sales = disposable_bench(board, formed=formed, overflow=not state.optional, carriers=carriers,
                                 core_conflict=self.core_star_conflict,
                                 can_free_slot=bool(moves), include_field=True,
                                 blocked_points=state.blocked_points, failed_moves=state.failed_moves, debug=trace.debug,
                                 fillers_released=self._fillers_released, tribbie_released=self._tribbie_released(available),
                                 worn_gear=state.worn_gear)
        purpose = "预留备战位" if state.optional else "备战席空位不足，需要为待安放角色腾位"
        trace.info.append(f"{purpose}，备战席可用空格 {len(board.empty_bench)}；"
                          f"候选 移位={_plan_text(moves) or '无'}，经验={'可买' if exp else '暂缓'}，"
                          f"可出售={_items(_slot_text(s) for s in sales)}")
        trace.debug.append(f"blocked_points={_items(sorted(state.blocked_points))}，"
                           f"备战席名单 {_roster_text(s for s in available.slots if s.zone == 'bench')}，"
                           f"经验报价={_known(state.experience_cost)}，延后项={_items(sorted(state.deferred_ops))}")
        if moves and not sales:
            return trace.choose(OverflowMoveAction(*moves[0]), _plan_text(moves), "空位补阵，直接腾出备战位")
        if exp and not sales:
            return trace.choose(OverflowBuyExpAction(exp.times, exp.probe), f"购买经验 {exp.times} 次",
                                self._level_reason(board))
        if sales:
            action = _sale_action(board, sales[0], overflow=True)
            reason = "为上位成员腾位，优先继承已核实装备" if action.inherit_to else "卖出最低保留顺位候补"
            return trace.choose(action, f"出售{_slot_text(action.slot)}", reason)
        reason = "备战席已满，未确认可以安全出售的候补角色"
        return trace.choose(OverflowAbortAction(reason), "中止腾位", reason)


class HertaRunner(StrategyRunner):
    allow_partial_shop = True
    include_large_reward_orbs = True
    expanded_inventory = True
    craft_confirmation_attempts = 1

    independent_three_star = CORE
    catalog_halos = True
    track_enemy_affixes = True

    def _mark_battle_entry(self):
        super()._mark_battle_entry()
        if self.autonomous_strategy is not None:
            if self.frame.page == Page.BOARD and self.frame.active_reward_node:
                self.autonomous_strategy.mark_reward_node(self._battle_entry_stage)
            self.autonomous_strategy.mark_battle(self._battle_entry_stage)

    def _verify_merge(self, before, name, *, stars=None):
        if (self.autonomous_strategy is not None and _name(name) == CORE
                and any(s.unit.stars == stars and s.unit.equipment for s in _owned(before, CORE))):
            self.autonomous_strategy.pending_core_merge = True
        return super()._verify_merge(before, name, stars=stars)

    def _use_autonomous_consumable(self, frame, board, action):
        updated = super()._use_autonomous_consumable(frame, board, action)
        if action.item in PROJECTORS and _name(action.slot.unit.name) == CORE and action.slot.unit.equipment:
            self.autonomous_strategy.pending_core_merge = True
        return updated

    def _buy_shop_offer(self, frame, board, offer, offers, refreshes, **kwargs):
        result = super()._buy_shop_offer(frame, board, offer, offers, refreshes, **kwargs)
        policy = self.autonomous_strategy
        if not policy or not result[2]:
            return result
        if _core_offer(offer) and (policy.core_star_conflict or self.confirmed_copies.get(CORE, 0) >= 9):
            # 商店已否定旧的三星结论，不能从错误的九张继续累加。
            self._change_copies(CORE, None)
        else:
            self._record_purchase(board, offer)
        if _core_offer(offer):
            # 购买回执后才允许本次合星产生新的三星判定。
            unavailable = kwargs.get("unavailable_columns") or ()
            remaining = any(o != offer and o.column not in unavailable and _core_offer(o) for o in offers)
            policy.core_offer_stage = board.stage if remaining else None
            policy.core_star_conflict = False
            policy.reset_core_review()
        return result

    def _read_board(self, frame, *, front_only=False, bench_only=False):
        frame, board = super()._read_board(frame, front_only=front_only, bench_only=bench_only)
        policy = self.autonomous_strategy
        if policy is None or front_only or bench_only:
            return frame, board
        if board is None or frame.page != Page.BOARD:
            policy.core_low_streak = 0
            return frame, board
        if policy.pending_halo_check:
            core = next((s for s in _identified(board.field) if _name(s.unit.name) == CORE), None)
            if not core or not (core.unit.has_halo or frame.assigned_halo(core.point)):
                raise CurrencyWarsUnavailable("替换后未确认大黑塔在场及光环标记，已停止备战")
            frame, actual = self._read_worn_halo(frame, core, HERTA_HALO_SCORES)
            if actual != policy.pending_halo_check:
                raise CurrencyWarsUnavailable(f"大黑塔光环替换未核实，预期{policy.pending_halo_check}，实读{actual}")
            policy.pending_halo_check = None
            policy.core_halo = actual
            if frame.page != Page.BOARD or frame.stage != board.stage:
                return frame, None
        initial = _owned(board, CORE)
        has_three = any(s.unit.stars == 3 for s in initial)
        offered = policy.core_offer_stage == board.stage
        check = bool(initial and (policy.core_star_conflict or has_three != policy.core_three_confirmed
                                  or offered and has_three))
        prior_count = self.confirmed_copies.get(CORE)
        layout = tuple((s.point, s.unit.stars) for s in initial)
        key = (board.stage, prior_count, layout, offered)
        if key != policy.core_review_key:
            policy.reset_core_review(key)
        # 只暂停同一结构的大黑塔额外取帧。普通角色继续核对，常规读盘仍能发现新的三星证据。
        paused = check and policy.core_review_rounds >= CORE_REVIEW_LIMIT
        if check and not paused:
            policy.core_review_rounds += 1
        frame, board = self._verify_board_stars(
            frame, board, require_pair=CORE if check and not paused else None, skip_name=CORE if paused else None)
        self.last_board = board
        if board is None:
            policy.core_low_streak = 0
            return frame, None
        cores = _owned(board, CORE)
        three = {s.point for s in cores if s.unit.stars == 3}
        if not check and not (three and not policy.core_three_confirmed):
            self._run_log.board(board, self._run_log.board_sources)
            return frame, board
        conflict = policy.core_star_conflict
        stars = tuple(s.unit.stars for s in cores)
        # 不能把一次读盘的两张截图算成两次恢复。初读、独立复核、旧账和实际卡位须同时吻合。
        stable_low = (not paused and not offered and conflict and prior_count is not None
                      and all(n in (1, 2) for n in stars) and self._copy_count(stars) == prior_count
                      and tuple((s.point, s.unit.stars) for s in cores) == layout
                      and self._star_history.get(CORE) == dict(layout))
        policy.core_low_streak = policy.core_low_streak + 1 if stable_low else 0
        if stable_low:
            log.info(f"{board.stage} [大黑塔星级恢复] 初读与复核一致{stars}，折合及历史持牌{prior_count}张，"
                     f"稳定{policy.core_low_streak}/2")
        # 强化往返时特效可能遮住首帧。只沿用已确认的三星，公共复核须在计划落点
        # 连续两帧读到三星，且其他副本、折合持牌均与本次移动前相符。
        held = self.held_deployment
        restored_three = False
        if (self._blade_board and self._blade_board.stage == board.stage and held
                and policy.core_three_confirmed and not conflict
                and check and not paused and not offered and prior_count is not None
                and held[0].unit.name == CORE and held[0].unit.stars == 3):
            point = held[0].point if self._return_sent else held[1].point
            copies = {s.point: s.unit.stars for s in _owned(self._blade_board, CORE) if s.point != held[0].point}
            restored_three = (three == {point} and self._copy_count(stars) == prior_count
                              and dict(layout) == {**copies, point: None}
                              and {s.point: s.unit.stars for s in cores} == {**copies, point: 3})
        if restored_three or (not paused and not offered and any(
                s.unit.stars == 3 and s.point in three for s in initial)):
            policy.core_three_confirmed = True
            policy.core_star_conflict = False
        elif policy.core_low_streak >= 2 or (
                not paused and offered and cores and all(s.unit.stars in (1, 2) for s in cores)):
            policy.core_three_confirmed = False
            policy.core_star_conflict = False
        else:
            policy.core_three_confirmed = False
            policy.core_star_conflict = True
            self._star_history.pop(CORE, None)
            # 初读三星与复核低星冲突，不能将本次尚未确认的低星张数作为下次复核的依据。
            if not paused and prior_count is None:
                self._expect_copies(CORE, None)
            evidence = (board.stage, prior_count, tuple(s.unit.stars for s in initial),
                        tuple(s.unit.stars for s in cores), offered)
            if not paused:
                self._run_log.count("核心复核未决")
                if policy.core_review_rounds == CORE_REVIEW_LIMIT:
                    log.warning(f"{board.stage} 大黑塔同一持牌结构复核已达{CORE_REVIEW_LIMIT}轮，"
                                "保留历史持牌和保护，等节点、卡位、商店或星标变化后再核对")
            if not paused and (self._run_log.once("核心冲突", evidence) or not conflict):
                log.warning(f"{board.stage} 大黑塔星级待核对，原持牌{prior_count}，初读{evidence[2]}，"
                            f"复核{evidence[3]}，本节点商店出现={offered}，"
                            "暂停主动追星刷新、投影、高星替换与出售副本，商店照常购买")
            # 保留已核实的低星副本，满席时仍能买入合星。
            low = {s.point for s in initial if not paused and has_three and s.unit.stars in (1, 2)}
            slots = tuple(self._set_slot_stars(s, None) if s in cores and not (
                s.point in low and s.unit.stars in (1, 2)) else s for s in board.slots)
            self.last_board = board = replace(board, slots=slots)
        if not policy.core_star_conflict:
            policy.reset_core_review()
        if conflict and not policy.core_star_conflict:
            log.info(f"{board.stage} [限制解除] 大黑塔星级已复核，三星确认={policy.core_three_confirmed}，"
                     f"本节点此前未决{self._run_log.node['核心复核未决']}次")
        self._run_log.board(board, self._run_log.board_sources)
        return frame, board

    def _core_sale_ready(self, frame, slot):
        board = self.last_board
        if (not board or board.stage != frame.stage or not self.autonomous_strategy.core_three_confirmed
                or self.autonomous_strategy.core_offer_stage == frame.stage
                or slot.zone != "bench" or slot.unit.has_halo or slot.unit.stars not in (1, 2) or slot.unit.equipment != 0):
            return False

        def matches(candidate):
            identity = self._cached_identity(frame, candidate)
            return (getattr(identity, "name", None) == CORE and frame.slot_occupied(candidate.point)
                    and self._card_stars(frame, candidate) == candidate.unit.stars)

        return matches(slot) and frame.card_equipment(slot) == 0 and any(
            s.point != slot.point and s.unit.stars == 3 and matches(s) for s in _owned(board, CORE)
        )

    @staticmethod
    def _autonomous_supply_cards(frame, layout):
        return frame.supply_cards(layout, detailed=True, equipment_icons=SUPPLY_EQUIPMENT_ICONS)

    def _sell_reserve(self, frame, slot, *, identified=False, minimum_price=None,
                      allow_equipped=False, inherit_to=None):
        gear = self.autonomous_worn_gear.get((slot.point, slot.unit.name, slot.unit.stars), ()) if slot.unit else ()
        core = slot.unit is not None and _name(slot.unit.name) == CORE
        if core and (frame.stage, slot.point) not in self.reserve_sales:
            fresh = self._observe()
            if (fresh.page != frame.page or fresh.stage != frame.stage or fresh.capacity != frame.capacity
                    or not self._core_sale_ready(fresh, slot)):
                log.warning(f"{frame.stage} 未核实另一张三星大黑塔和空装低星副本，取消出售")
                return fresh, False
            frame = fresh
        return self._force_sell_reserve(frame, slot, excluded_names=NON_CHARACTERS | SPECIAL,
                                        minimum_price=minimum_price, inheritance=(inherit_to, gear),
                                        require_empty=core)

    def _advance_existing_team(self):
        if self.autonomous_strategy is None:
            return super()._advance_existing_team()
        frame = self._observe()
        if frame.page != Page.BOARD:
            return frame
        if frame.shop_open:
            return self._close_shop(frame)
        return self._run_autonomous_prepare(frame)

    def _failed_moves(self, board):
        failed = super()._failed_moves(board)
        if self._deployment_retries and board.front_count == 1 and len(board.empty_bench) == 1:
            # 唯一前台撤下后若会回到刚才失败的空前台，先排除无法完成的第二步。
            front = next(s for s in board.field if s.zone == "front")
            parked = _after_move(board, front, board.empty_bench[0])
            failed |= frozenset((a, b) for a, b in super()._failed_moves(parked) if b == front.point)
        return failed

    def _enter_autonomous_halo(self, frame, board):
        policy = self.autonomous_strategy
        check = (board.stage, "读取原光环")
        if board.stage.startswith("2-") and not policy.core_halo and check not in self.deferred_operations:
            core = next((s for s in _identified(board.field) if _name(s.unit.name) == CORE
                         and (s.unit.has_halo or frame.assigned_halo(s.point))), None)
            if core:
                self.deferred_operations.add(check)
                frame, policy.core_halo = self._read_worn_halo(frame, core, HERTA_HALO_SCORES)
                if frame.page != Page.BOARD or frame.stage != board.stage:
                    return frame
        return super()._enter_autonomous_halo(frame, board)

    def _advance_autonomous_board(self, frame):
        board = self.last_board
        if board and board.stage == frame.stage and frame.board_advance and frame.board_advance.text == "出战":
            if frame.capacity != (board.used, board.capacity):
                raise CurrencyWarsUnavailable(f"{board.stage} 出战前人口与读盘不符，已保留现场")
            shortage = board.used < board.capacity and _can_fill_population(board)
            board = replace(board, lineup=HERTA_LINEUP)
            transition = _opening_transition(board, self.autonomous_strategy._formed(board))
            rows = _deployment_rows(board, transition=transition)
            front = tuple(s for s in board.field if s.zone == "front")
            missing = set(filter(None, rows[0])) - _names(front)
            illegal = [s for s in _identified(board.field) if _name(s.unit.name) in FRONT_ONLY | BACK_ONLY
                       and not _can_use_zone(s.unit, s.zone)]
            eligible = {_name(s.unit.name) for s in _identified(board.field) if _can_use_zone(s.unit, "front")}
            short = len(_names(front)) < min(4, len(eligible - SPECIAL))
            wrong = (set(rows[0] + rows[1]) - {""}) - _names(board.field)
            core_displaced = CORE in _names(board.field) and not any(
                s.index == 0 and _name(s.unit.name) == CORE for s in _identified(front))
            formed = self.autonomous_strategy._formed(board)
            unknown = {s.unit.name for s in _identified(board.slots) if s.unit.stars is None}
            lead_displaced = any(s.zone == "back" and s.index != 0 and _name(s.unit.name) == BACK_LEAD
                                 for s in _identified(board.field))
            if shortage or illegal or short or lead_displaced or (missing or wrong) and (
                    deployment(board, formed=formed) or (missing | wrong) & unknown):
                failed = self._failed_moves(board)
                layout = self._deployment_layout(board)
                if (not self.held_deployment and layout not in self._failed_layouts
                        and self.autonomous_steps[board.stage] < MAX_AUTONOMOUS_STEPS
                        and deployment(board, formed=formed, failed_moves=failed)):
                    self._failed_layouts.add(layout)
                    self.deployment_history.discard(layout)
                    self.deferred_operations.discard((board.stage, "部署"))
                    log.info(f"{board.stage} 出战前仍有合法调位，重新读盘部署一次")
                    return frame
                reason = ("刻律德菈未站后台1号位" if lead_displaced else
                          f"仍可补至 {_capacity(board)} 人" if shortage else "出战前站位未达标")
                raise CurrencyWarsUnavailable(f"{board.stage} {reason}，目标{rows}，"
                                              f"实际{_items(_slot_text(s) for s in _identified(board.field))}，"
                                              f"备战空位{len(board.empty_bench)}，失败调位{failed}，保留现场")
            if core_displaced or missing:
                log.warning(f"{board.stage} 前台未按目标落位，目标{rows[0]}，实际{_items(_slot_text(s) for s in _identified(front))}，"
                            f"备战空位{len(board.empty_bench)}，失败调位{self._failed_moves(board)}")
            log.info(f"{board.stage} [出战检查] 人口{board.used}/{board.capacity}，"
                     f"前台{board.front_count}人，目标{rows}，备战空位{len(board.empty_bench)}")
            if updated := self._check_blade_empowerment(frame, board):
                return updated
        return super()._advance_autonomous_board(frame)

    def _play_step(self, frame):
        if self.held_deployment and not self._move_dialog_slots and frame.page != Page.BOARD:
            return self._resolve_held_dialogs(frame)
        if self._consumable_reward is not None and not self._consumable_reward.matches(frame):
            self._consumable_reward = None
        if self.autonomous_strategy is not None:
            page = frame.page
            if page == Page.NODE_RESULT:
                self.autonomous_strategy.record_node_result(
                    frame.stage, frame.node_result_heading, labels=frame.node_result_labels)
            if page in AUTONOMOUS_DIALOGS or page in (Page.BOARD, Page.BENCH_FULL, Page.HALO):
                self.tea_menu_fallback = None
            if page == Page.BOARD:
                return self._run_autonomous_prepare(frame)
            if page == Page.BENCH_FULL:
                return self._run_autonomous_overflow(frame)
            if page == Page.HALO:
                return self._run_autonomous_halo(frame)
            if page == Page.CHOICE:
                # 已选满的补给可能直接确认，不经过 decide_dialog。
                if frame.choice == "补给阶段":
                    self.autonomous_strategy.mark_reward_node(frame.stage or self.supply_stage or self.last_result_stage)
                return super()._play_step(frame)
            if page in AUTONOMOUS_DIALOGS:
                return self._run_autonomous_dialog(frame)
        return super()._play_step(frame)


RUNNER = HertaRunner
AUTONOMOUS_STRATEGY = HertaAutonomousStrategy
