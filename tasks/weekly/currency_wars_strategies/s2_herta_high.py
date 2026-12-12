"""连击大黑塔的独立备战、商店、装备和事件决策。"""

from collections import Counter
from dataclasses import replace
from functools import lru_cache
from heapq import heappop, heappush
from itertools import count
import random
import re
from typing import NamedTuple, TypeVar

from tasks.weekly.currency_wars_s2_card_catalog import resolve_environment, resolve_investment, resolve_halo
from tasks.weekly.currency_wars_strategies._workflow import (
    AUTONOMOUS_DIALOGS, CurrencyWarsPageBlocked, SlotIdentity, StrategyRunner, log,
)
from tasks.weekly.currency_wars_driver import (
    BACK_LEAD, BASIC, BLUE_DIAMOND, COMBO_EMBLEM, FLEET_EMBLEM, FORTUNE_TOKEN, INTEREST_CAP,
    NON_CHARACTERS, NON_COMBAT_ADVANCE, PRIVILEGE_CARD, PROJECTORS,
    RED_DIAMOND, S2_EMBLEM_RECIPES, S2_EMPLOYEE_ALIASES, S2_RECIPES, SPECIAL, SUMMON_EMBLEM,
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
FINAL_FRONT = (CORE, "花火", "雪衣", "昔涟")
FINAL_BACK = (BACK_LEAD, "千冶·刃", "风堇", "寒鸦", "缇宝")
STAR_TARGETS = {name: 3 if name == CORE else 2 for name in (*FINAL_FRONT, *FINAL_BACK)}
EIGHT_TARGETS = STAR_TARGETS.keys() - {"雪衣"}
AOE_CHAIN = ("千冶·刃", "赛飞儿", "瓦尔特")
SUPPORT_CHAIN = ("昔涟", "知更鸟")
SUSTAIN_ORDER = ("风堇", "白露")
COMBO_CHAIN = ("寒鸦", "星期日")
RETAINED_RESERVES = ("星期日", "瓦尔特")
REPLACEMENT_CHAINS = (AOE_CHAIN, SUPPORT_CHAIN, SUSTAIN_ORDER, COMBO_CHAIN)
PREDECESSORS = {name: chain[:i] for chain in REPLACEMENT_CHAINS for i, name in enumerate(chain) if i}
BOSS_SLOTS = ((CORE,), ("花火",), (BACK_LEAD,), COMBO_CHAIN, AOE_CHAIN, SUSTAIN_ORDER)
EARLY_RESERVES = frozenset((*SUPPORT_CHAIN, "缇宝", "雪衣"))
OPENING_RESERVE = 4
LOW_HP_THRESHOLD = 60
LOW_HP_BUY_RESERVE = 10
HERTA_COSTS = {
    CORE: 2, "花火": 2, "知更鸟": 2, BACK_LEAD: 1, "星期日": 2, "白露": 2, "寒鸦": 4,
    "昔涟": 4, "风堇": 4, "缇宝": 4, "千冶·刃": 4, "雪衣": 5, "瓦尔特": 1, "赛飞儿": 3,
    "那刻夏": 1, "长夜月": 1, "万敌": 2, "海瑟音": 2, "阿格莱雅": 5,
    "景元": 1, "镜流": 3, "刃": 4, "丹恒·饮月": 5,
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
EARLY_SALE_STAGES = ((1, 1), (1, 2))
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
TRANSITION_TAGS = tuple(members for members, _ in TRANSITION_BONDS) + (SUSTAINS, AOE, COMBO)
LINEUP_CANDIDATES = STAR_TARGETS.keys() | PREDECESSORS.keys() | AOE | COMBO
TRANSITION_DEPLOYABLE = TRANSITION | (LINEUP_CANDIDATES - PURCHASE_ONLY)
ROLE_GOALS = ((SUSTAINS, SUSTAIN_ORDER, 1), (AOE, AOE_ORDER, 2), (COMBO, COMBO_ORDER, 2))
OPENING_ROLE_GOALS = ((SUSTAINS, (*SUSTAIN_ORDER, "灵砂"), 1), *ROLE_GOALS[1:])
OUTPUTS = AOE | {"那刻夏", "波提欧", "火花", "流萤", "希露瓦", "飞霄", "黑天鹅", "卡芙卡", "云璃"}
HERTA_LINEUP = Lineup(
    (CORE,), FINAL_FRONT, FINAL_BACK, tuple(STAR_TARGETS.items()), frozenset(),
    dot=DOT, dancers=(CORE, "花火", "昔涟", "知更鸟", "星期日"),
    guide_front=frozenset((BACK_LEAD, "缇宝")), dragon_bond="连击",
)
COMBO_STAR_TARGETS = {("星期日" if name == "缇宝" else name): stars for name, stars in STAR_TARGETS.items()}
COMBO_LINEUP = replace(HERTA_LINEUP, back=(*FINAL_BACK[:-1], "星期日"), stars=tuple(COMBO_STAR_TARGETS.items()))
DIALOG_PREFERENCES = (CORE, "花火", "昔涟", "雪衣", *FINAL_BACK, "知更鸟", "白露", "星期日", "赛飞儿", "瓦尔特")
HALO_FRONT = (CORE, "花火", "雪衣", "昔涟", "缇宝", "知更鸟", "星期日")
BOSS_STAGES = {"normal": ("1-9", "2-7", "3-7"), "overclock": ("1-6", "2-5", "3-5")}
NO_REFRESH_STAGES = frozenset(("1-1", "1-2", "1-8", "2-6", "3-6"))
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
    def equipment_text(slot):
        quantity = slot.unit.equipment
        if worn_gear is None:
            return _known(quantity)
        if (worn := _known_worn(slot, worn_gear)) is not None:
            return _items(worn)
        return "未识别" if quantity is None else f"{quantity} 件，名称未识别"

    return _items(
        f"{_slot_text(s)}（{f'{s.unit.stars}★' if s.unit.stars is not None else '星级未识别'}，装备 {equipment_text(s)}，"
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


def _final(board: Board) -> bool:
    return board.stage == "3-7" or board.stage == "3-5" and board.final_node == "3-5"


def _opening_nodes(board: Board) -> tuple[int, int]:
    # 只有已确认的超频模式才提供 3-5 终局标记，进而映射一位面 1-5 / 1-6。
    return (5, 6) if board.final_node == "3-5" else (7, 9)


def _opening_transition(board: Board, formed: bool) -> bool:
    plane, node = _progress(board)
    return not formed and plane == 1 and 0 < node < _opening_nodes(board)[1]


def _first_boss(board: Board) -> bool:
    return _progress(board) == (1, _opening_nodes(board)[1])


def _identified(slots: tuple[Slot, ...]) -> tuple[Slot, ...]:
    return tuple(s for s in slots if s.occupied and not s.blocked and s.unit is not None)


def _names(slots: tuple[Slot, ...]) -> set[str]:
    return {_name(s.unit.name) for s in _identified(slots)}


def _owned(board: Board, name: str) -> tuple[Slot, ...]:
    return tuple(s for s in _identified(board.slots) if _name(s.unit.name) == name)


def _final_flex(board: Board) -> str:
    return "星期日" if board.lineup == COMBO_LINEUP else "缇宝"


def _star_targets(board: Board) -> dict[str, int]:
    return COMBO_STAR_TARGETS if _final_flex(board) == "星期日" else STAR_TARGETS


def _eight_targets(board: Board) -> set[str]:
    return _star_targets(board).keys() - {"雪衣"}


def _needs_upgrade(board: Board, name: str) -> bool:
    return all(s.unit.stars is not None and s.unit.stars < _star_targets(board)[name] for s in _owned(board, name))


def _successor(board: Board, name: str, names: set[str]) -> str | None:
    if name == _final_flex(board):
        return None
    return next((upper for upper in PREDECESSORS.get(name, ()) if upper in names), None)


def _retained_reserves(board: Board, names: set[str]) -> frozenset[Point]:
    if (board.level or 0) >= 9 and _star_targets(board).keys() <= names:
        return frozenset()
    retained = set()
    if not {"缇宝", "雪衣"} <= names and _successor(board, "星期日", names):
        retained.add("星期日")
    if names.isdisjoint(("缇宝", "雪衣")) and _successor(board, "瓦尔特", names):
        retained.add("瓦尔特")
    return _carrier_points(board, frozenset(retained))


def _boss_coverage(names: set[str]) -> int:
    return sum(not names.isdisjoint(members) for members in BOSS_SLOTS)


def _boss_team_ready(board: Board) -> bool:
    return not _boss_missing(board)


def _boss_missing(board: Board) -> tuple[str, ...]:
    front = tuple(s for s in _identified(board.field) if s.zone == "front")
    fronts = _names(front)
    backs = _names(tuple(s for s in board.field if s.zone == "back"))
    level = board.level or board.capacity
    if level >= 8:
        owned = _names(board.slots)
        targets = _eight_targets(board) if level == 8 else _star_targets(board).keys()
        missing = sorted(targets - owned)
        flex = _final_flex(board)
        front_flex = "雪衣" if "雪衣" in owned else flex
        expected_front = (*FINAL_FRONT[:2], front_flex, FINAL_FRONT[-1])
        expected_back = (*FINAL_BACK[:-1], flex) if level >= 9 and front_flex == "雪衣" else FINAL_BACK[:-1]
        missing.extend(f"前台{name}" for name in expected_front if name in owned - fronts)
        missing.extend(f"后台{name}" for name in expected_back if name in owned - backs)
        if board.used < board.capacity:
            missing.append(f"人口 {board.used}/{board.capacity}")
        return tuple(missing)
    missing = [] if CORE in fronts else ["前台大黑塔"]
    missing.extend(f"前台{name}" for name in ("花火", BACK_LEAD) if name not in fronts)
    if "星期日" not in fronts and "寒鸦" not in backs:
        missing.append("前台星期日或后台寒鸦")
    missing.extend(f"后台{'/'.join(chain)}" for chain in (AOE_CHAIN, SUSTAIN_ORDER) if backs.isdisjoint(chain))
    if board.used < board.capacity or board.capacity < 6:
        missing.append(f"人口 {board.used}/{max(6, board.capacity)}")
    return tuple(missing)


def _required_front(board: Board) -> tuple[str, ...]:
    names = _names(board.slots)
    level = board.level or board.capacity
    seats = sum(s.zone == "front" and not s.blocked for s in board.slots)
    if level < 6:
        return OPENING_FRONT[:seats]
    support = tuple(name for name in SUPPORT_CHAIN if name in names)[:1]
    sunday = ("星期日",) if "寒鸦" not in names else ()
    if level == 6:
        # 六人首领阵优先，只有缺员时才临时部署预留的前台角色。
        reserves = (*support, "雪衣", "缇宝") if _boss_coverage(names) < 6 else ()
        order = (*OPENING_FRONT[:2], *reserves, *sunday, BACK_LEAD)
    else:
        # 8 人口时雪衣直接接替缇宝，缇宝留在备战席等待第九个位置。
        final_flex = _final_flex(board)
        flex = ("雪衣", final_flex) if level == 7 or "雪衣" not in names else ("雪衣",)
        order = (*OPENING_FRONT[:2], *support, *flex, *sunday, BACK_LEAD)
    if any(slot.unit.front for slot in _owned(board, "瓦尔特")):
        order = (*order, "瓦尔特")
    return tuple(dict.fromkeys(name for name in order if name in names))[:seats]


def _front_ready(board: Board) -> bool:
    seats = tuple(s for s in board.slots if s.zone == "front" and not s.blocked)
    required = _required_front(board)
    return (bool(seats) and len(required) == len(seats) and BACK_LEAD not in required
            and set(required) <= _names(seats))


def _can_use_zone(unit: Unit, zone: Zone) -> bool:
    name = _name(unit.name)
    if zone == "front":
        return unit.front or name in HERTA_LINEUP.guide_front
    return zone == "back" and name != CORE and (unit.back or name in RETAINED_RESERVES or name == "赛飞儿")


def _can_move(board: Board, source: Slot, target: Slot, *, same_name_upgrade=False, lead_handoff=False, population_fill=False) -> bool:
    if (not source.occupied or source.blocked or source.unit is None or _name(source.unit.name) in SPECIAL
            or target.occupied or target.blocked or source.point == target.point):
        return False
    if target.zone == "bench":
        return (source.zone != "bench"
                and (same_name_upgrade or _name(source.unit.name) != CORE and not source.unit.has_halo))
    name = _name(source.unit.name)
    level = board.level or board.capacity
    if (name == BACK_LEAD and target.zone == "back" and source.zone != "back"
            and not population_fill and (target.index != 0 or not (_front_ready(board) or lead_handoff))):
        return False
    names = _names(board.slots)
    final_flex = _final_flex(board)
    successor = _successor(board, name, names)
    retained = name in RETAINED_RESERVES and successor is not None
    welt_front_fill = target.zone == "front" and name == "瓦尔特" and name in _required_front(board)
    if name == CORE and target.zone != "front":
        return False
    if not population_fill and level >= 6 and (
            target.zone == "front" and name in (*AOE_CHAIN, *SUSTAIN_ORDER, "寒鸦") and not welt_front_fill
            or target.zone == "back" and (name in ("花火", *SUPPORT_CHAIN, "雪衣")
                                          or name == "星期日" and not (retained or name == final_flex))):
        return False
    if source.zone != target.zone and not _can_use_zone(source.unit, target.zone):
        return False
    if not population_fill and not same_name_upgrade and level >= 6:
        if name == final_flex and level == 8 and "雪衣" in names:
            return False
        if source.zone == "bench":
            if successor and not (welt_front_fill or retained and target.zone == "back" and successor in _names(board.field)):
                return False
            if level == 6 and name in EARLY_RESERVES and _boss_coverage(names) == 6:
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
                     overflow: bool = False) -> tuple[Move, ...]:
    if board.used >= board.capacity:
        return ()
    vacancies = tuple(s for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked)
    reserves = sorted((s for s in _identified(board.slots) if s.zone == "bench"),
                      key=lambda s: (_index(RETAINED_RESERVES, _name(s.unit.name)),
                                     _name(s.unit.name) not in TRANSITION_DEPLOYABLE, s.index))

    def legal(current, source, target):
        return ((source.point, target.point) not in failed_moves
                and _can_move(current, source, target, population_fill=True))

    for source in reserves:
        preferred = "back" if board.front_count and _name(source.unit.name) in RETAINED_RESERVES else "front"
        for target in sorted(vacancies, key=lambda s: s.zone != preferred):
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
                if legal(current, source, _empty(shifted)):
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
    if (old & {CORE, "花火", BACK_LEAD}) - new:
        return False
    for members, order, goal in ROLE_GOALS:
        if not formed and members != SUSTAINS and not _first_boss(before):
            continue
        if len(old & members) >= goal > len(new & members):
            return False
        if not formed and members == SUSTAINS and _role_value(new, members, order, goal) < _role_value(old, members, order, goal):
            return False
    return True


def _preferred_rows(board: Board) -> tuple[tuple[str, ...], tuple[str, ...]]:
    level = board.level or board.capacity
    front = _required_front(board)
    names = _names(board.slots)
    back = tuple(next((name for name in chain if name in names), chain[0])
                 for chain in (AOE_CHAIN, SUSTAIN_ORDER))
    if "寒鸦" in names:
        back = (*back, "寒鸦")
    if level >= 9 and "雪衣" in names:
        back = (*back, _final_flex(board))
    if _front_ready(board):
        back = (BACK_LEAD, *back)
    return front, back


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
    in_transition = _opening_transition(board, formed=False)
    fixed_slots = tuple(s for s in board.field if _transition_fixed(s))
    fixed = _names(fixed_slots)
    if not in_transition:
        fixed.update(names & {CORE, "花火"})
    if not in_transition and _first_boss(board):
        for members, _, goal in ROLE_GOALS[1:]:
            if len(field & members) <= goal:
                fixed.update(field & members)
    optional = (names & TRANSITION) - fixed - (SPECIAL - field)
    capacity = board.capacity
    fixed_seats = (len(fixed_slots) + max(0, board.used - len(board.field)) if in_transition
                   else len(fixed) + max(0, board.used - len(_identified(board.field))))
    counts = tuple(len(fixed & members) for members, _ in TRANSITION_BONDS)
    sustain = _role_value(fixed, SUSTAINS, SUSTAIN_ORDER, 1)
    states = {(fixed_seats, counts, sustain)}
    for name in optional:
        tags = tuple(name in members for members, _ in TRANSITION_BONDS)
        rank = _role_rank(SUSTAIN_ORDER, name) if name in SUSTAINS else 0
        states |= {(used + 1, tuple(count + tag for count, tag in zip(counts, tags)), max(sustain, rank))
                   for used, counts, sustain in states if used < capacity}
    required_sustain = _role_value(field, SUSTAINS, SUSTAIN_ORDER, 1)
    sustainable = [counts for _, counts, sustain in states if sustain >= required_sustain and sustain > 0]
    eligible = (None if in_transition else sustainable) or [counts for _, counts, _ in states]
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
    if plane == 1 and 3 <= node < _opening_nodes(board)[0]:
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
                      if s.zone == zone or _can_use_zone(s.unit, zone))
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
    fixed_used = board.used - sum(s not in fixed for s in board.field)
    for name, positions in options.items():
        tags = tuple(name not in fixed_names and name in members for members, _ in TRANSITION_BONDS)
        rank = _role_rank(SUSTAIN_ORDER, name) if name in SUSTAINS else 0
        states |= {(front + f, back + b, tuple(count + tag for count, tag in zip(counts, tags)), max(sustain, rank))
                   for front, back, counts, sustain in states for f, b in positions if f or b
                   if front + f <= free_front and back + b <= free_back
                   and fixed_used + front + f + back + b <= board.capacity}
    fixed_front = any(s.zone == "front" for s in fixed)
    return max(_transition_rank(bool(front or fixed_front), fixed_used + front + back, counts, sustain, board.capacity)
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
                    for seat in result.slots:
                        if seat.zone == "front" and not seat.occupied and legal(incoming, seat, result):
                            yield _after_move(result, incoming, seat), (*plan, (incoming, seat))


def _transition_plan(board: Board, failed_moves: frozenset[tuple[Point, Point]] = frozenset(), *,
                     overflow=False) -> tuple[tuple[Move, ...], set[str]]:
    failure_points = {point for move in failed_moves for point in move}

    def layout(current: Board) -> tuple:
        # 同一排空位等价，只有涉及失败拖动的卡位才保留具体坐标。
        return tuple(frozenset(Counter(s.unit for s in current.field if s.zone == zone and not s.blocked).items())
                     for zone in ("front", "back")) + tuple(s.unit for s in current.slots if s.point in failure_points)

    @lru_cache(maxsize=None)
    def rank(front: bool, used: int, names: frozenset[str]) -> _TransitionRank:
        counts = tuple(len(names & members) for members, _ in TRANSITION_BONDS)
        sustain = _role_value(names, SUSTAINS, SUSTAIN_ORDER, 1)
        return _transition_rank(front, used, counts, sustain, board.capacity)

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


def _field_value(board: Board, formed: bool) -> tuple:
    field = _identified(board.field)
    names = _names(field)
    fronts = {_name(s.unit.name) for s in field if s.zone == "front"}
    backs = names - fronts
    coverage = sum(min(goal, len(names & members)) for members, _, goal in ROLE_GOALS[1:])
    activation = _transition_value(set() if formed else names, board.capacity)[:-1]
    final_members = len(names & _star_targets(board).keys())
    final_flex = _final_flex(board)
    level = board.level or board.capacity
    front_order, back_order = _preferred_rows(board)
    preferred_count = len(names.intersection((*front_order, *back_order)))
    preferred_seats = len(fronts.intersection(front_order)), len(backs.intersection(back_order))
    back_lead_first = back_order[:1] == (BACK_LEAD,) and any(
        s.zone == "back" and s.index == 0 and _name(s.unit.name) == BACK_LEAD for s in field
    )
    flex_stowed = level == 8 and "雪衣" in fronts and final_flex not in names
    flex_fifth = level >= 9 and "雪衣" in fronts and any(
        s.zone == "back" and s.index == 4 and _name(s.unit.name) == final_flex for s in field
    )
    role_goals = ROLE_GOALS if formed else OPENING_ROLE_GOALS
    first = next((s for s in board.slots if s.zone == "front" and s.index == 0 and not s.blocked), None)
    front_ready = _front_ready(board)
    preferred_front = tuple(name in fronts for name in front_order)
    return (
        bool(board.front_count), board.used, bool(names & SUSTAINS), CORE in fronts,
        bool(first and first.occupied and first.unit and _name(first.unit.name) == CORE),
        front_ready or BACK_LEAD in fronts,
        _boss_coverage(names) if level == 6 else 0,
        preferred_front if level >= 6 else (), coverage, "花火" in names, flex_stowed, *activation,
        preferred_count, preferred_seats, final_members,
        tuple(name in backs for name in RETAINED_RESERVES),
        -sum(_successor(board, name, names) is not None for name in names),
        tuple(_role_value(names, members, order, goal) for members, order, goal in role_goals),
        back_lead_first, flex_fifth,
        sum(_slot_priority(board, s.unit, s.zone, (front_order, back_order)) for s in field),
        bool(first and not first.occupied),
    )


def _stronger_copy(board: Board, source: Slot, *, preserve_gear=True) -> Slot | None:
    if source.unit.stars is None or source.unit.equipment is None:
        return None
    return max(
        (s for s in _owned(board, _name(source.unit.name)) if s.zone == "bench" and _can_use_zone(s.unit, source.zone)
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
            if (core.point, first.point) in failed_moves or not _can_move(parked, core, destination):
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
    if _opening_transition(board, formed):
        moves, target = _transition_plan(board, failed_moves, overflow=overflow)
        if debug is not None:
            points = _transition_value(target, board.capacity)[0]
            threshold = _opening_threshold(board) if searching_opening else None
            goal = f"，停搜要求 {threshold} 分" if threshold else ""
            debug.append(f"过渡目标={_items(sorted(target))}，可达 {points} 分{goal}，"
                         f"部署结果 {_plan_text(moves) or '保持原阵'}")
        return moves or _population_plan(board, failed_moves, overflow=overflow)
    field = _identified(board.field)
    bench = tuple(s for s in _identified(board.slots) if s.zone == "bench")
    vacancies = tuple(s for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked)
    first = next((s for s in board.slots if s.zone == "front" and s.index == 0 and not s.blocked), None)
    current = _field_value(board, formed)
    best, best_value = (), current
    if debug is not None:
        debug.append(f"部署基准={current}，空位={_items(map(_seat, vacancies))}，"
                     f"failed_moves={_items(sorted(failed_moves))}")

    def consider(result: Board, plan: tuple[Move, ...], followup: tuple[Move, ...] = ()) -> None:
        nonlocal best, best_value
        evaluated = (*plan, *followup)
        if any((a.point, b.point) in failed_moves for a, b in evaluated):
            if debug is not None:
                debug.append(f"部署 {_plan_text(evaluated)}，被 failed_moves 排除")
            return
        if not _preserves_field(board, result, formed):
            if debug is not None:
                debug.append(f"部署 {_plan_text(evaluated)}，未保住前台或在场羁绊底线")
            return
        value = _field_value(result, formed)
        if debug is not None:
            debug.append(f"部署 {_plan_text(evaluated)}{'（含下轮补阵）' if followup else ''}，评分={value}，"
                         f"{'当前最优' if value > best_value else '未超过当前最优'}")
        if value > best_value:
            best, best_value = plan, value

    if first and first.occupied and not overflow:
        cores = tuple(s for s in (*field, *bench) if _name(s.unit.name) == CORE)
        if cores and (swap := _front_one_swap(board, first, cores, vacancies, formed, failed_moves)):
            result, plan = swap
            consider(result, plan)
            if debug is not None:
                debug.append(f"部署结果 {_plan_text(plan)}，大黑塔锁定前台1号位")
            return plan
    if (restore := _restore_sparkle(board, failed_moves)) is not None:
        return (restore,)

    for source in bench if overflow else (*bench, *field):
        for target in vacancies:
            name = _name(source.unit.name)
            if (source.zone != target.zone or target == first and name == CORE
                    or target.zone == "back" and (target.index == 0 and name == BACK_LEAD
                                                  or target.index == 4 and name == _final_flex(board))) and _can_move(board, source, target):
                consider(_after_move(board, source, target), ((source, target),))
    front_order = _required_front(board)
    if not overflow:
        lead = next((s for s in (*field, *bench) if _name(s.unit.name) == BACK_LEAD), None)
        back_one = next((s for s in board.slots if s.zone == "back" and s.index == 0 and not s.blocked), None)
        if lead and back_one and lead.point != back_one.point:
            for result, moves, followup in _lead_plans(board, lead, back_one, front_order):
                consider(result, moves, followup)
    if not best and (fill := _population_plan(board, failed_moves, overflow=overflow)):
        return fill
    if overflow or not board.has_bench_space:
        if debug is not None:
            debug.append(f"部署结果 {_plan_text(best) or '保持原阵'}，本轮只评估直接移位")
        return best

    spare = board.empty_bench[0]
    owned = _names(board.slots)
    level = board.level or board.capacity
    for victim in field:
        if (upgrade := _stronger_copy(board, victim)) and upgrade.unit.name == victim.unit.name and _can_move(
                board, victim, spare, same_name_upgrade=True):
            withdrawn = _after_move(board, victim, spare)
            destination = _empty(victim)
            if _can_move(withdrawn, upgrade, destination):
                consider(_after_move(withdrawn, upgrade, destination), ((victim, spare), (upgrade, destination)))
        name = _name(victim.unit.name)
        stow_flex = level == 8 and name == _final_flex(board) and "雪衣" in owned
        successor = _successor(board, name, owned) if level >= 6 else None
        if not _can_move(board, victim, spare):
            continue
        withdrawn = _after_move(board, victim, spare)
        vacancy = _empty(victim)
        back_to_front = tuple(s for s in field if s.zone == "back"
                              and _name(s.unit.name) in (*front_order, BACK_LEAD)) if victim.zone == "front" else ()
        for incoming in (*bench, *back_to_front):
            if successor and successor not in _names(board.field) and _name(incoming.unit.name) != successor:
                continue
            if stow_flex and _name(incoming.unit.name) != "雪衣" and "雪衣" not in _names(board.field):
                continue
            for target in (vacancy, *vacancies):
                if _can_move(withdrawn, incoming, target):
                    result = _after_move(withdrawn, incoming, target)
                    plan = (victim, spare), (incoming, target)
                    consider(result, plan)
        # 后排没有空位时，先安全撤下后排冗余，再把前排角色移到刚腾出的格。
        # 第三步是下一次读盘后的独立部署。回退在任何时候只跟踪这一组两步。
        if victim.zone == "back" and not successor:
            parked = replace(spare, occupied=True, unit=victim.unit)
            for shifted in field:
                if shifted.zone != "front" or not _can_move(withdrawn, shifted, vacancy):
                    continue
                positioned = _after_move(withdrawn, shifted, vacancy)
                if not _preserves_field(board, positioned, formed):
                    if debug is not None:
                        debug.append(f"部署 {_plan_text(((victim, spare), (shifted, vacancy)))}，暂存后未保住在场底线")
                    continue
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


def _lead_plans(board: Board, lead: Slot, back_one: Slot, front_order: tuple[str, ...]):
    front = tuple(s for s in board.slots if s.zone == "front" and not s.blocked)
    other_names = _names(tuple(s for s in front if s != lead))
    missing = set(front_order) - other_names
    ready = _front_ready(board)
    handing_off = (lead.zone == "front" and len(front_order) == len(front) and BACK_LEAD not in front_order
                   and len(missing) == 1 and len(_identified(front)) == len(front))
    if not (ready or handing_off):
        return
    ready_boards = [(board, ())]
    if handing_off and board.used == board.capacity and board.empty_bench:
        spare = board.empty_bench[0]
        for filler in _identified(board.field):
            if (filler.zone == "back" and _name(filler.unit.name) not in _star_targets(board)
                    and _can_move(board, filler, spare)):
                ready_boards.append((_after_move(board, filler, spare), ((filler, spare),)))
    for current, preparation in ready_boards:
        target = next(s for s in current.slots if s.point == back_one.point)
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


def _low_hp(board: Board) -> bool:
    return board.hp is not None and board.hp < LOW_HP_THRESHOLD


def _exp_reserve(board: Board, *, formed: bool = False) -> int | None:
    level = board.level
    if board.stage == "2-5" and (level or 0) < 7:
        return 0
    if level is None or level >= 9:
        return None
    plane, node = _progress(board)
    _, first_boss = _opening_nodes(board)
    if plane == 1 and node < first_boss and level >= 5:
        return None
    if plane and level >= 6 and _low_hp(board):
        return 0
    if level == 8 and not _eight_targets(board) <= _names(board.slots):
        return None
    if level >= 6:
        return (0 if _final(board) else INTEREST_CAP) if plane else None
    if plane == 1:
        if node == 1:
            return 0 if level < 4 else None
        if node == 2:
            return 0 if level < 5 else None
        return 0 if level < 6 and node == first_boss else None
    if plane >= 2 and level < 6:
        return 0
    return None


def _exp_action(board: Board, price: int | None, deferred: frozenset[str], *,
                formed: bool = False) -> BuyExpAction | None:
    reserve = _exp_reserve(board, formed=formed)
    if "经验" in deferred or reserve is None or price is None or price <= 0 or board.gold is None:
        return None
    purchases = board.purchases_to_level
    if _low_hp(board) or (_final(board) and board.level == 8):
        return BuyExpAction(purchases) if purchases and board.gold >= purchases * price else None
    affordable = (board.gold - reserve) // price
    if affordable <= 0:
        return None
    if board.exp is None:
        return None if "经验探买" in deferred else BuyExpAction(probe=True)
    if purchases:
        return BuyExpAction(min(purchases, affordable))
    return None


def _exp_before_shop(board: Board, *, formed: bool = False) -> bool:
    return (_exp_reserve(board, formed=formed) == 0
            and (_low_hp(board) or (board.level or 0) < 6 or board.stage == "2-5" and board.level < 7
                 or _final(board) and board.level == 8))


def _exp_reason(board: Board, *, formed: bool = False) -> str:
    if _low_hp(board) and board.level:
        return f"血量 {board.hp}，金币足够直接升至{board.level + 1}级"
    if board.stage == "2-5" and (board.level or 0) < 7:
        return "2-5 用可用金币补升7级，优先买经验"
    if board.stage == "1-1" and (board.level or 0) < 4:
        return "1-1 升4级"
    if board.stage == "1-2" and (board.level or 0) < 5:
        return "1-2 补升4级" if (board.level or 0) < 4 else "1-2 再购经验升5级"
    if board.level < 6 and _progress(board) == (1, _opening_nodes(board)[1]):
        return f"{board.stage} 首领前先升6级"
    if _final(board):
        return f"{board.stage} 终局升{board.level + 1}级"
    if board.level < 6:
        return f"{board.stage} 先补至6级，再按利息升本"
    return f"{board.stage} 保{INTEREST_CAP}买经验，推进{8 if board.level < 8 else board.level + 1}级"


def _can_merge(board: Board, offer: Offer) -> bool:
    name = _name(offer.name)
    return sum(s.unit.stars == offer.stars for s in _owned(board, name)) >= 2 and (
        offer.stars == 1 or offer.stars == 2 and name == CORE
    )


def merge_purchase(board: Board, offer: Offer) -> bool:
    # 合成回执按商店的原名匹配已看到的卡位。不同 OCR 别名按同一角色计数，
    # 缺少相同原名时使用购买回执，回棋盘后再读星级。
    return _can_merge(board, offer) and any(
        s.unit.name == offer.name for s in _owned(board, _name(offer.name))
    )


def _role_gain(name: str, names: set[str], *, formed: bool) -> int:
    goals = ROLE_GOALS if formed else OPENING_ROLE_GOALS
    return sum(_role_value(names | {name}, members, order, goal) - _role_value(names, members, order, goal)
               for members, order, goal in goals if name in members)


def _shop_purchase(board: Board, offers: tuple[Offer, ...], formed: bool,
                   *, require_space=True, mandatory_only=False,
                   carriers: frozenset[str] = frozenset(("瓦尔特",)),
                   evaluated: dict[int, tuple[str, tuple | None]] | None = None) -> Offer | None:
    if board.gold is None:
        return None
    names = _names(board.slots)
    opening_transition = not mandatory_only and _opening_transition(board, formed)
    transition = _transition_roster_value(board, names) if opening_transition else ()
    plane, node = _progress(board)
    formation_node, boss = _opening_nodes(board)
    level = board.level or 0
    first_boss = (plane, node) == (1, boss)
    opening_formation = plane == 1 and formation_node <= node < boss
    last_slot_for_core = ((opening_formation or first_boss) and CORE not in names
                          and len(board.empty_bench) == 1 and board.gold >= HERTA_COSTS[CORE])
    saving_population = plane >= 2 and level < 9
    star_targets = _star_targets(board)
    eight_targets = _eight_targets(board)
    eight_ready = eight_targets <= names
    reserve_for_boss = first_boss and not _low_hp(board) and _boss_coverage(names) < 6
    upgrade_floor = (OPENING_RESERVE if reserve_for_boss else
                     INTEREST_CAP if level >= 6 and plane >= 2 and not _final(board) and not _low_hp(board)
                     and not (board.stage == "2-5" and level < 7) else 0)
    missing_final = star_targets.keys() - names
    ranked = []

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
        merges = _can_merge(board, offer)
        if require_space and not board.has_bench_space and not merges:
            record(offer, "备战满且不合成")
            continue
        if len(board.empty_bench) == 1 and not merges and name != CORE and name in names and offer.stars == 1:
            record(offer, "最后一个备战位不买无法直接合星的追星副本")
            continue
        if name == "缇宝" and _final_flex(board) == "星期日":
            record(offer, "连击星徽阵容由星期日替代缇宝")
            continue
        natural_carrier = not mandatory_only and name in carriers and name not in names
        if natural_carrier and last_slot_for_core and (name not in SUSTAINS or names & SUSTAINS):
            record(offer, "最后一个备战位留给首张大黑塔")
            continue
        successor = _successor(board, name, names)
        if natural_carrier and (name not in PREDECESSORS or successor):
            reason = "自然购买并保留一张好运令牌目标"
            priority = (2, False)
        elif name in star_targets:
            if not _needs_upgrade(board, name):
                record(offer, f"已达{star_targets[name]}★或现有星级待核对")
                continue
            chasing = name != CORE and name in names
            if chasing:
                if level >= 9 and missing_final:
                    record(offer, "先补齐当前目标阵容")
                    continue
                if board.gold - offer.cost < upgrade_floor:
                    record(offer, f"购卡后不足{upgrade_floor}金，先保留阶段预算")
                    continue
            if reserve_for_boss and name in EARLY_RESERVES and board.gold - offer.cost < OPENING_RESERVE:
                record(offer, "先保首领搜牌预算")
                continue
            reason = f"规则9:{name}3★前必买" if name == CORE else "补最终阵容成员" if name not in names else "追2★"
            priority = (4 if name == CORE else 3 if not chasing else 2 if level < 6 else 1,
                        -1 if chasing else 0,
                        name == "雪衣" and (level >= 9 or level == 8 and eight_ready),
                        name in eight_targets and (level != 8 or not eight_ready),
                        _role_gain(name, names, formed=formed), merges, offer.stars, -offer.cost)
        elif name in PREDECESSORS:
            if successor:
                record(offer, "已有同位置上位成员")
                continue
            if any(s.unit.stars != 1 for s in _owned(board, name)):
                record(offer, "阶段主力已达2★或现有星级待核对")
                continue
            chasing = name in names
            if chasing and board.gold - offer.cost < upgrade_floor:
                record(offer, f"购卡后不足{upgrade_floor}金，先保留阶段预算")
                continue
            if reserve_for_boss and name in EARLY_RESERVES and board.gold - offer.cost < OPENING_RESERVE:
                record(offer, "先保首领搜牌预算")
                continue
            if (opening_formation and CORE not in names and len(board.empty_bench) == 1 and not merges
                    and board.gold >= HERTA_COSTS[CORE] and (name not in SUSTAINS or names & SUSTAINS)):
                record(offer, "最后一个备战位留给首张大黑塔")
                continue
            reason = "补阶段替补"
            role_gain = _role_gain(name, names, formed=formed)
            if chasing:
                reason = "阶段主力追2★"
                # 已拥有的阶段主力自然追星，补缺的首张仍优先。
                priority = (1, -2, merges, offer.stars, -offer.cost)
            elif opening_transition and name not in EARLY_RESERVES:
                next_transition = _transition_roster_value(board, names | {name})
                tags = sum(name in members for members in TRANSITION_TAGS)
                priority = (1, next_transition[0], name in SUSTAINS and not names & SUSTAINS,
                            next_transition, role_gain > 0, tags, -offer.cost)
                reason += f"，过渡羁绊得分 {next_transition[0] - transition[0]:+d}、标签 {tags} 项"
            else:
                priority = (2, False, name not in EARLY_RESERVES, role_gain, merges, offer.stars, -offer.cost)
        else:
            role_gain = _role_gain(name, names, formed=formed)
            helps_role = role_gain > 0
            if formed and name in TRANSITION - LINEUP_CANDIDATES:
                record(offer, "已成型过滤纯过渡牌")
                continue
            next_transition = transition
            if opening_transition and name in TRANSITION and name not in names:
                next_transition = _transition_roster_value(board, names | {name})
            needs_sustain = name in SUSTAINS and not names & SUSTAINS
            needs_opening_role = opening_formation and (
                name in FORMATION_AOE and len((names & FORMATION_AOE) | {CORE}) < 2
                or name in FORMATION_COMBO and len(names & FORMATION_COMBO) < 2)
            if ((first_boss or saving_population or opening_formation)
                    and not (opening_transition or needs_sustain or needs_opening_role)):
                record(offer, "有过渡人选或正在攒钱，金币留给目标阵容与经验")
                continue
            if mandatory_only or name in names or not (helps_role or next_transition > transition):
                if formed and name in TRANSITION - LINEUP_CANDIDATES and not helps_role:
                    reason = "已成型过滤纯过渡牌"
                elif name in names:
                    reason = "已有同名过渡成员"
                elif not helps_role and name in LINEUP_CANDIDATES:
                    reason = "同羁绊已有足够人选或更高顺位"
                else:
                    reason = "当前阶段没有该过渡牌的缺口"
                record(offer, reason)
                continue
            if last_slot_for_core and not merges:
                # A missing first sustain can justify the last slot while the team is still unprotected.
                if name not in SUSTAINS or names & SUSTAINS:
                    record(offer, "最后一个备战位留给首张大黑塔")
                    continue
            if helps_role:
                reason = "补羁绊或提高同羁绊顺位"
            else:
                reason = "开局过渡补员"
            if opening_transition:
                cross_tags = sum(name in members for members in TRANSITION_TAGS)
                tier_gain = next_transition[2] - transition[2]
                progress_gain = next_transition[-1][0] - transition[-1][0]
                reason += (f"，过渡羁绊新增档位 {tier_gain:+d}、凑数进度 {progress_gain:+d}、标签 {cross_tags} 项"
                           f"，得分 {next_transition[0] - transition[0]:+d}")
                first_sustain = name in SUSTAINS and not names & SUSTAINS
                priority = (1, next_transition[0], first_sustain, next_transition, helps_role, cross_tags, -offer.cost)
            else:
                priority = (1, role_gain, -offer.cost)
        record(offer, f"{reason}，可直接合成" if merges else reason, (priority, -offer.column))
        ranked.append((priority, -offer.column, offer))
    return max(ranked, key=lambda entry: entry[:2])[-1] if ranked else None


def _late_search(board: Board, names: set[str]) -> tuple[set[str], int] | None:
    level = board.level or 0
    if _progress(board)[0] < 2:
        return None
    final = _final(board)
    interest = 0 if final or _low_hp(board) else INTEREST_CAP
    if _low_hp(board) and level in (6, 7):
        groups = (*BOSS_SLOTS, SUPPORT_CHAIN) if level == 7 else BOSS_SLOTS
        return {name for group in groups if names.isdisjoint(group) for name in group}, 0
    star_targets = _star_targets(board)
    if level == 8 and (missing := _eight_targets(board) - names):
        return missing, interest
    # 后期追星只搜最终成员。未替换的阶段主力只购买商店可见的副本。
    if level == 8 and final:
        return {name for name in star_targets if _needs_upgrade(board, name)}, 0
    if level >= 9:
        missing = star_targets.keys() - names
        return missing or {name for name in star_targets if _needs_upgrade(board, name)}, interest
    return None


def _search_targets(board: Board, formed: bool, opening_done: bool) -> tuple[set[str], int]:
    if board.stage in NO_REFRESH_STAGES:
        return set(), 0
    names = _names(board.slots)
    plane, node = _progress(board)
    _, first_boss = _opening_nodes(board)
    if plane == 1:
        replaced = {name for name in PREDECESSORS if _successor(board, name, names)}
        reserve = 0 if _low_hp(board) else OPENING_RESERVE
        if _opening_threshold(board) and not (formed or opening_done):
            return (TRANSITION | LINEUP_CANDIDATES) - names - replaced - SPECIAL, reserve
        if node == first_boss and (board.level or 0) >= 6 and not _boss_team_ready(board):
            # 已有对应角色时由棋盘部署，刷新只解决实际缺卡。
            return {name for members in BOSS_SLOTS if names.isdisjoint(members) for name in members}, reserve
    return _late_search(board, names) or (set(), 0)


def _refresh_budget(board: Board, price: int | None, targets: set[str], interest: int,
                    *, require_space: bool) -> tuple[int | None, str]:
    if not targets and board.stage in NO_REFRESH_STAGES:
        return None, "奖励关前只买自然商品，禁止刷新"
    if price is None or price < 0:
        return None, "未核对刷新报价"
    if not targets:
        return None, "当前阶段没有待搜目标"
    if require_space and not board.has_bench_space:
        # 满席只能找会当场合成的牌，价格也要按能触发合成的卡面计算。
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
        if require_space and len(board.empty_bench) == 1:
            # 与商店保留最后一格的条件一致，避免为无法收下的追星副本耗尽金币。
            targets = {name for name in targets if name == CORE or not _owned(board, name)
                       or sum(s.unit.stars == 1 for s in _owned(board, name)) >= 2}
            if not targets:
                return None, "预留最后一个备战位，没有能直接合星的目标"
        costs = [HERTA_COSTS.get(name, 1) for name in targets]
    if _low_hp(board):
        return price + LOW_HP_BUY_RESERVE, f"血量 {board.hp}，刷新 {price} 金、买卡预留 {LOW_HP_BUY_RESERVE} 金"
    if _progress(board)[0] == 1:
        return price + interest, f"刷新 {price} 金、刷新后留 {interest} 金"
    reserve = min(costs)
    return price + interest + reserve, f"刷新 {price} 金、利息保留 {interest} 金、买卡预留 {reserve} 金"


def _can_refresh(board: Board, price: int | None, formed: bool, opening_done: bool) -> bool:
    if board.gold is None or price is None or price < 0:
        return False
    targets, interest = _search_targets(board, formed, opening_done)
    minimum, _ = _refresh_budget(board, price, targets, interest, require_space=True)
    return minimum is not None and board.gold >= minimum


def _role_reserve_can_deploy(board: Board, slot: Slot, formed: bool, sale: Slot,
                             failed_moves: frozenset[tuple[Point, Point]]) -> bool:
    in_transition = _opening_transition(board, formed)
    if in_transition and _name(slot.unit.name) not in TRANSITION_DEPLOYABLE:
        return False
    replaceable = tuple(s for s in _identified(board.field) if not _transition_fixed(s)
                        and (in_transition or s.unit.equipment == 0 and _name(s.unit.name) not in _star_targets(board)))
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


def _bench_cover_reason(board: Board, slot: Slot, formed: bool, names: set[str], transition: tuple,
                        *, overflow: bool, failed_moves: frozenset[tuple[Point, Point]]) -> str | None:
    name = _name(slot.unit.name)
    field = _names(board.field)
    copies = tuple(s for s in _owned(board, name) if s.point != slot.point)
    if copies:
        if any(s.unit.stars is not None and s.unit.stars >= slot.unit.stars for s in copies):
            return "已有同星或高星副本"
        return None
    if not formed and any(name in members for members, _ in TRANSITION_BONDS):
        without = _transition_roster_value(board, names - {name})
        if without[:-1] < transition[:-1]:
            return None
        if not overflow and _opening_transition(board, formed) and without < transition:
            return None
    if _role_gain(name, field, formed=formed) > 0:
        reserves = tuple(s for s in _identified(board.slots) if s.zone == "bench" and s != slot
                         and s.unit.stars is not None and s.unit.equipment is not None)
        goals = ROLE_GOALS if formed else OPENING_ROLE_GOALS
        for members, order, goal in goals:
            if (name not in members
                    or _role_value(field | {name}, members, order, goal) == _role_value(field, members, order, goal)):
                continue

            def priority(s: Slot) -> tuple:
                return _role_rank(order, _name(s.unit.name)), s.unit.stars, -s.index

            better_field = {member for member in field & members
                            if _role_rank(order, member) >= _role_rank(order, name)}
            better_reserves = {_name(s.unit.name) for s in reserves
                               if _name(s.unit.name) in members and priority(s) > priority(slot)
                               and _role_reserve_can_deploy(board, s, formed, slot, failed_moves)}
            if len(better_field | better_reserves) < goal:
                return None
        return "已确认有足够高顺位的在场成员或可上场候补"
    return "当前阵容已覆盖该卡职责或过渡需求"


def disposable_bench(board: Board, *, formed: bool, overflow=False,
                     blocked_points: frozenset[Point] = frozenset(),
                     failed_moves: frozenset[tuple[Point, Point]] = frozenset(),
                     carriers: frozenset[str] = frozenset(("瓦尔特",)),
                     debug: list[str] | None = None) -> tuple[Slot, ...]:
    candidates = []
    early_sale = _progress(board) in EARLY_SALE_STAGES
    names = _names(board.slots)
    transition = () if formed or early_sale else _transition_roster_value(board, names)
    token_points = _carrier_points(board, carriers)
    fillers = _retained_reserves(board, names)
    protected = token_points | fillers
    star_targets = _star_targets(board)
    # 常规清仓无候选时才解除追星、补位保护，且只腾出一格。
    crowded = not board.has_bench_space
    extra_copies = []
    spare_fillers = []

    def sale_rank(slot: Slot) -> tuple:
        return (_name(slot.unit.name) in LINEUP_CANDIDATES, slot.unit.stars,
                _slot_priority(board, slot.unit, "back"), slot.index)

    for slot in board.slots:
        if slot.zone != "bench" or not slot.occupied:
            continue
        unit = slot.unit
        name = _name(unit.name) if unit else ""
        soft_protection = False
        if slot.point in blocked_points:
            reason = "被 blocked_points 排除，界面未确认可安全出售或已有操作失败"
        elif slot.blocked or unit is None:
            reason = "保留，卡位锁定或角色未识别"
        elif name in NON_CHARACTERS:
            reason = "保留，非角色"
        elif unit.has_halo:
            reason = "保留，光环保护"
        elif unit.stars not in (1, 2, 3):
            reason = "保留，星级未核对"
        elif name == CORE and (unit.stars == 3 or unit.equipment != 0):
            reason = "保留，主核已三星或未确认空装"
        elif early_sale:
            if name in TRANSITION | LINEUP_CANDIDATES:
                soft_protection = True
                reason = "保留，开局过渡或主力阵容所需"
            else:
                reason = "可卖，开局阵容外角色"
                candidates.append(slot)
        elif not _can_fill_population(board, slot):
            reason = "保留，售出后无法补满当前人口"
        elif slot.point in protected:
            soft_protection = True
            reason = "保留一张好运令牌目标或退役补位角色"
        elif name == "缇宝" and _final_flex(board) == "星期日":
            reason = "可卖，星徽阵容由星期日替代缇宝"
            candidates.append(slot)
        elif (_successor(board, name, names) and name in TRANSITION and _opening_transition(board, formed)
              and not _bench_cover_reason(board, slot, formed, names, transition,
                                          overflow=overflow, failed_moves=failed_moves)):
            reason = "保留，上位成员尚无法覆盖过渡羁绊或站位"
        elif _successor(board, name, names):
            reason = "可卖，已有同位置上位成员"
            candidates.append(slot)
        elif name in PREDECESSORS:
            best = max(_owned(board, name), key=lambda s: (
                s.unit.stars or 0, s.zone != "bench", s.unit.has_halo, -s.index,
            ))
            if (best.unit.stars or 0) < 2:
                soft_protection = True
                reason = "保留，尚未被替换的阶段主力追2★"
            elif slot != best:
                reason = "可卖，阶段主力已达2★"
                candidates.append(slot)
            else:
                reason = "保留，尚未被替换的高星阶段主力"
        elif name in star_targets:
            if any(s.point != slot.point and (s.unit.stars or 0) >= max(star_targets[name], unit.stars)
                   for s in _owned(board, name)):
                reason = "可卖，已另有达到目标星级的同星或高星成员"
                candidates.append(slot)
            else:
                soft_protection = True
                reason = f"保留，尚无另一张达到目标星级 {star_targets[name]}★ 且可替代的同名成员"
        elif cover := _bench_cover_reason(board, slot, formed, names, transition,
                                          overflow=overflow, failed_moves=failed_moves):
            reason = f"可卖，{cover}"
            candidates.append(slot)
        else:
            reason = "保留，承担在场羁绊缺口底线或仍有过渡用途"
        if (crowded and soft_protection
                and name != CORE and unit.equipment == 0 and slot.point not in token_points
                and _can_fill_population(board, slot)):
            copies = _owned(board, name)
            best = max(copies, key=lambda s: (s.unit.stars or 0, s.zone != "bench", -s.index))
            if slot.point in fillers:
                spare_fillers.append(slot)
                reason = "满席时可释放补位保护"
            elif (name in star_targets or name in PREDECESSORS) and slot != best and unit.stars == best.unit.stars == 1:
                extra_copies.append(slot)
                reason = "满席时可出售追星副本"
        if debug is not None:
            key = f"，出售排序键={sale_rank(slot)}" if slot in candidates else ""
            debug.append(f"出售评估 {_slot_text(slot)}，{reason}{key}")
    if (not candidates and (extra_copies or spare_fillers)
            and not _field_replacement_sale(board, formed, blocked_points, failed_moves, carriers)):
        return (min(extra_copies or spare_fillers, key=sale_rank),)
    return tuple(sorted(candidates, key=sale_rank))


def _field_replacement_sale(board: Board, formed: bool, blocked: frozenset[Point],
                            failed_moves: frozenset[tuple[Point, Point]], carriers: frozenset[str]) -> Slot | None:
    if (_progress(board) in EARLY_SALE_STAGES or _opening_transition(board, formed)
            or board.has_bench_space or (board.level or board.capacity) < 6):
        return None
    if board.used < board.capacity and deployment(board, formed=formed, overflow=True, failed_moves=failed_moves):
        return None
    names = _names(board.slots)
    blocked = blocked | _carrier_points(board, carriers) | _retained_reserves(board, names)
    for victim in _identified(board.field):
        unit = victim.unit
        name = _name(unit.name)
        if name in NON_CHARACTERS:
            continue
        successor = _successor(board, name, names)
        if name == "缇宝" and _final_flex(board) == "星期日":
            successor = "雪衣" if (board.level or board.capacity) == 8 and "雪衣" in names else "星期日"
        if (not successor or victim.point in blocked or unit.has_halo or not _can_fill_population(board, victim)
                or unit.stars not in (1, 2, 3)):
            continue
        vacancy = _empty(victim)
        reduced = replace(board, used=board.used - 1,
                          slots=tuple(vacancy if s == victim else s for s in board.slots))
        for incoming in _owned(board, successor):
            if incoming.zone != "bench":
                if _preserves_field(board, reduced, formed):
                    return victim
                continue
            for target in reduced.slots:
                if ((incoming.point, target.point) not in failed_moves and _can_move(reduced, incoming, target)
                        and _preserves_field(board, _after_move(reduced, incoming, target), formed)):
                    return victim
    return None


# 同一散件的顺位由各自的合成链决定。全局顺位用于挑选现成装备及可同时合成的配方。
CORE_GEAR = ("高周波电锯", "碎星斩舰刀")
CORE_EMBLEMS = (COMBO_EMBLEM, FLEET_EMBLEM, SUMMON_EMBLEM)
FOUR_COST_RECRUITS = ("千冶·刃", "昔涟", "寒鸦", "风堇", "缇宝")
TRANSITION_EMBLEMS = {"仙舟星徽", "持续伤害星徽", "奇兽花园星徽", "开拓银轨星徽"}
EMBLEM_INGREDIENTS = {result: parts for parts, result in S2_EMBLEM_RECIPES.items()}
CORE_REWARD_ORDER = ("碎星斩舰刀", "高周波电锯")
FLAG = "胜利之旗"
DEFENSIVE_REWARDS = ("生命之环", "痛觉阻断芯片")
GEAR_ORDER = (
    (CORE, CORE_GEAR[0]), (CORE, CORE_GEAR[1]), (BACK_LEAD, "电磁弹射器"),
    ("知更鸟", "永动机"), ("花火", "蓄能帆"), ("花火", "闪光手榴弹"),
    ("白露", "痛觉阻断芯片"), ("白露", "生命之环"), ("白露", "很硬的甲"),
    ("寒鸦", "星航履"), ("千冶·刃", "追逐星辰"), ("花火", "星航履"),
)
GEAR_GROUPS = {"知更鸟": SUPPORT_CHAIN, "白露": SUSTAIN_ORDER, "千冶·刃": AOE_CHAIN, "寒鸦": COMBO_CHAIN}
GEAR_RECIPIENTS = {"千冶·刃": AOE_CHAIN[:2], "寒鸦": ("寒鸦",)}
EQUIPMENT_TARGETS = frozenset(name for name, _ in GEAR_ORDER) | {
    name for chain in REPLACEMENT_CHAINS for name in chain
} | frozenset(GEAR_SUSTAINS)
REQUIRED_GEAR = {"花火": "蓄能帆", "白露": "痛觉阻断芯片", "知更鸟": "永动机", "昔涟": "永动机",
                 BACK_LEAD: "电磁弹射器", "风堇": "痛觉阻断芯片", "寒鸦": "星航履",
                 "千冶·刃": "追逐星辰", "赛飞儿": "追逐星辰"}
GEAR_RECIPES = {item: parts for parts, item in S2_RECIPES.items()
                if item == FLAG or any(item == product for _, product in GEAR_ORDER)}
MATERIAL_CHAINS = {
    material: tuple(target for target in GEAR_ORDER if material in GEAR_RECIPES[target[1]])
    for material in dict.fromkeys(part for parts in GEAR_RECIPES.values() for part in parts)
}
BASIC_EQUIPMENT_ORDER = ("光能电池", "轮滑鞋", "和平手枪", "生命之花", "量产型装甲", "幸运星", "折叠小刀", "以太钻头")
SUPPLY_EQUIPMENT_ICONS = ("折叠小刀", "幸运星", "光能电池", "生命之花")
SUPPLY_ITEMS = tuple(dict.fromkeys((*(item for _, item in GEAR_ORDER), FLAG, *BASIC_EQUIPMENT_ORDER)))
REWARD_ITEMS = (
    "火力风暴潮", "高周波电锯", "反螺旋舞步", "痛觉阻断芯片", "永动机", "电磁弹射器",
    "星航履", "光速螺旋桨", "追逐星辰", "反重力皮靴", "胜利之旗", "蓄能帆", "掩体生成枪",
    "生命之环", "信心注入器", "绝对热量", "反卫星狙击枪", *BASIC_EQUIPMENT_ORDER,
)
BOX_EQUIPMENT_ORDER = tuple(dict.fromkeys((*(item for item in REWARD_ITEMS if item not in BASIC), *SUPPLY_ITEMS)))


def _acquired_text(counts: Counter[str]) -> str:
    return "本局简易获取：" + "、".join(f"{item}×{counts[item]}" for item in BASIC_EQUIPMENT_ORDER)


def _gear_need(name: str, item: str, worn: tuple[str, ...]) -> int:
    free = 3 - len(worn)
    if name == CORE:
        return free
    required = REQUIRED_GEAR.get(name)
    if required and item != required and required not in worn:
        free -= 1
    return int(free > 0 and item not in worn)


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
    return frozenset() if totals["永动机"] and totals["蓄能帆"] else frozenset(("瓦尔特",))


def _carrier_points(board: Board, carriers: frozenset[str]) -> frozenset[Point]:
    return frozenset(max(owned, key=lambda s: (s.unit.has_halo, s.zone != "bench", s.unit.stars or 0,
                                             s.unit.equipment or 0, -s.index)).point
                     for name in carriers if (owned := _owned(board, name)))


def _consumable_target(board: Board, name: str) -> Slot | None:
    return max((s for s in _owned(board, name) if s.unit.stars in (1, 2, 3)),
               key=lambda s: (s.unit.stars, s.zone != "bench", -s.index), default=None)


def _fortune_target(board: Board, totals: Counter[str]) -> Slot | None:
    if (core := _consumable_target(board, CORE)) and core.unit.equipment in (0, 1, 2):
        return core
    if (walter := _consumable_target(board, "瓦尔特")) and not (totals["永动机"] and totals["蓄能帆"]):
        return walter
    if (leader := _consumable_target(board, BACK_LEAD)) and not totals["电磁弹射器"]:
        return leader
    return next((s for s in _identified(board.field)
                 if _name(s.unit.name) in SUSTAIN_ORDER and s.unit.stars in (1, 2, 3)), None)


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


def _consumable_plan(state: PrepSnapshot, board: Board) -> UseConsumableAction | None:
    charges = Counter()
    for tool in state.consumables:
        if tool.charges and tool.name not in state.deferred_ops:
            charges[tool.name] += tool.charges

    core = _consumable_target(board, CORE)
    leader = _consumable_target(board, BACK_LEAD)
    intern, staff, perfect = PROJECTORS
    if charges[intern] and leader and leader.unit.stars < 3:
        return UseConsumableAction(intern, leader)
    if core and core.unit.stars < 3 and state.deferred_ops.isdisjoint((staff, perfect)):
        owned = _owned(board, CORE)
        if all(s.unit.stars in (1, 2, 3) for s in owned):
            copies = sum(3 ** (s.unit.stars - 1) for s in owned)
            threshold = 3 ** core.unit.stars
            if copies < threshold <= copies + charges[staff] + charges[perfect]:
                return UseConsumableAction(staff if charges[staff] else perfect, core)

    if charges[PRIVILEGE_CARD] and core:
        return UseConsumableAction(PRIVILEGE_CARD, core)
    if charges[FORTUNE_TOKEN]:
        totals = _equipment_totals(state.inventory_items, state.worn_gear)
        if target := _fortune_target(board, totals):
            return UseConsumableAction(FORTUNE_TOKEN, target)
    return None


def _flex_room(name: str, worn: tuple[str, ...]) -> int:
    required = REQUIRED_GEAR.get(name)
    return max(0, 3 - len(worn) - int(required is not None and required not in worn))


def _emblem_plan(stock: Counter[str], worn: Counter[str] | tuple[str, ...], charges: int = 0) -> dict[str, str]:
    """按缺口逐颗分配现有钻石。值为实际占用的钻石，空串表示暂时无钻。"""
    remaining = stock.copy()
    plan = {}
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
            plan[item] = ""
            continue
        remaining[source] -= 1
        plan[item] = source
    return plan


def _emblem_reserve(plan: dict[str, str]) -> Counter[str]:
    return Counter(EMBLEM_INGREDIENTS[item][1] for item, source in plan.items() if source)


def _emblem_shortages(plan: dict[str, str], stock: Counter[str]) -> tuple[str, ...]:
    return tuple(_emblem_reserve(plan) - stock)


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
    return sum(item in CORE_GEAR or item == "" for item in worn) + len(set(worn).intersection(CORE_EMBLEMS))


def _usable_core_stock(worn: tuple[str, ...], stock: Counter[str]) -> int:
    return sum(stock[item] for item in CORE_GEAR) + sum(
        stock[item] > 0 and item not in worn for item in CORE_EMBLEMS
    )

def _gear_missing(loadouts: dict[str, tuple[str, ...]], stock: Counter, *,
                  include_full=False) -> set[tuple[str, str]]:
    # 闲置成品按顺位抵扣一次，避免把同一双星航履同时算给寒鸦和花火。
    unused = stock.copy()
    core_stock = _usable_core_stock(loadouts.get(CORE, ()), unused)
    missing = set()
    for name, item in GEAR_ORDER:
        group = GEAR_GROUPS.get(name, (name,))
        group_loadouts = tuple(loadouts[member] for member in group if member in loadouts)
        if any(item in worn for worn in group_loadouts) and name in GEAR_GROUPS:
            continue
        worn = group_loadouts[0] if group_loadouts else ()
        need = _gear_need(name, item, worn)
        if include_full and REQUIRED_GEAR.get(name) == item and item not in worn:
            need = 1
        if name == CORE:
            if 3 - _core_output_count(worn) > core_stock:
                missing.add((name, item))
            continue
        covered = min(need, unused[item])
        unused[item] -= covered
        if need > covered:
            missing.add((name, item))
    return missing


def _inventory_equip_plan(state: InventoryEquipSnapshot, trace: _Decision, *,
                          acquired: Counter[str], inherited_gear: dict[str, list[str]],
                          conflicts: set[tuple[str, str]], formed: bool, pending_core_merge: bool) -> InventoryEquipAction:
    raw_stock = Counter(item for item in state.inventory if item)
    stock = _equipment_totals(state.inventory, ())
    gear = dict(state.worn_gear)
    verified = {slot: worn for slot in _identified(state.board.slots)
                if (worn := _known_worn(slot, gear)) is not None}
    targets = {}
    loadouts = {}
    unverified = set()
    core_can_prepare = False
    for slot in sorted(_identified(state.board.slots), key=lambda s: (s.zone == "bench", -(s.unit.stars or 0))):
        name = _name(slot.unit.name)
        if name not in EQUIPMENT_TARGETS or name in loadouts:
            continue
        if slot in verified:
            loadouts[name] = tuple(map(base_equipment_name, verified[slot]))
            if slot.zone != "bench":
                targets[name] = slot
        else:
            unverified.add(name)
            if slot.unit.equipment == 3:
                loadouts[name] = ("",) * 3
            elif name == CORE and slot.zone != "bench" and slot.unit.equipment in (1, 2):
                # 刀仅留给主核。装备格有空时可先合成进背包，实际穿戴仍要核对详情。
                core_can_prepare = True
                loadouts[name] = ("",) * slot.unit.equipment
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

    plan = _emblem_plan(stock, _equipment_totals((), state.worn_gear), state.reforge_charges)
    emblem_reserve = _emblem_reserve(plan)
    available_parts = stock.copy()
    for item, source in plan.items():
        if pending_core_merge or any(s not in verified for s in _owned(state.board, CORE)):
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
                return trace.choose(action, f"合成{item}", "优先完成大黑塔星徽配方")

    field = tuple(s for s in _identified(state.board.field) if _name(s.unit.name) not in SPECIAL)
    flexible = tuple((s, _flex_room(_name(s.unit.name), tuple(map(base_equipment_name, verified[s]))))
                     for s in field if s in verified and HertaAutonomousStrategy.emblem_wearer(s))
    opening = _opening_transition(state.board, formed)

    def eligible(name, item):
        return ((name, item) not in conflicts
                and not (opening and item in TRANSITION_EMBLEMS and name in _star_targets(state.board)))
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

    for item, quantity in stock.items():
        if quantity and item.endswith("星徽") and item not in CORE_EMBLEMS:
            choices = [action for slot, room in flexible
                       if room and item not in verified[slot] and eligible(_name(slot.unit.name), item)
                       and (action := equip(slot, item))]
            if choices:
                action = random.choice(choices)
                return trace.choose(action, f"{action.slot.unit.name}穿戴{item}", "保留必带装备空位，随机选择无冲突成员")
    if state.fast_mode and not _equipment_boss(state.stage, state.mode, state.mode_confirmed, state.is_boss_stage):
        return trace.choose(SkipEquipAction(), "跳过配装", "快速模式在非首领节点保留装备")

    roster = _names(state.board.slots)
    active = {name: next((member for member in GEAR_RECIPIENTS.get(name, group) if member in roster), name)
              for name, group in GEAR_GROUPS.items()}
    pending_groups = {name for name, group in GEAR_GROUPS.items() if not unverified.isdisjoint(group)}
    available = stock.copy()
    flag_needed = max(0, sum(room for _, room in flexible) - stock[FLAG])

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
        owner = active.get(name, name)
        if owner not in loadouts:
            continue
        # 风堇先消化已有芯片，再考虑合成其他防装。合成仍只保底一件，共享白露已穿的需求。
        extra_chips = owner == "风堇" and item == "痛觉阻断芯片"
        if not extra_chips and name in GEAR_GROUPS and any(item in loadouts.get(member, ()) for member in GEAR_GROUPS[name]):
            continue
        need = 3 - len(loadouts[owner]) if extra_chips else _gear_need(name, item, loadouts[owner])
        assigned = min(available[item], max(0, need))
        available[item] -= assigned
        if owner not in targets or (name in pending_groups and not extra_chips) or not assigned:
            continue
        if action := equip(targets[owner], item):
            return trace.choose(action, f"{owner}穿戴{item}", "优先使用背包现成成品")
        trace.debug.append(f"{owner}穿戴{item}，跳过：本轮已失败")

    sustains = tuple(s for name in GEAR_SUSTAINS for s in field if _name(s.unit.name) == name)
    for item in DEFENSIVE_REWARDS:
        for slot in sustains:
            if slot in verified and len(verified[slot]) < 3 and (action := equip(slot, item)):
                return trace.choose(action, f"{slot.unit.name}穿戴{item}", "防装优先交给在场生存位")
        if sustains and all(s.unit.equipment == 3 for s in sustains):
            for slot, room in flexible:
                if room and (action := equip(slot, item)):
                    return trace.choose(action, f"{slot.unit.name}穿戴{item}", "生存位已满，保留必带装备格后分配防装")
    for slot, room in flexible:
        if room and (action := equip(slot, FLAG)):
            return trace.choose(action, f"{slot.unit.name}穿戴{FLAG}", "保留必带装备格，分配胜利之旗")

    missing = _gear_missing(loadouts, stock)
    core_room, saws, blades = _core_supply_needs(loadouts, stock, emblem_reserve)
    core_reserved = Counter({"折叠小刀": 2 * core_room - saws, "幸运星": core_room - blades})
    core_reserved.update(emblem_reserve)
    reserved = core_reserved.copy()
    for name, item in _gear_missing(loadouts, stock, include_full=True):
        if name != CORE:
            reserved.update(GEAR_RECIPES[item])
    for target in GEAR_ORDER:
        name, item = target
        owner = active.get(name, name)
        if target not in missing:
            trace.debug.append(f"{name}合成{item}，跳过：已穿戴、已有闲置成品或装备位不足")
            continue
        if (owner not in targets and not (owner == CORE and core_can_prepare)) or name in pending_groups:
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
    if (flag_needed and flag_action.key not in state.unavailable_actions
            and all(stock[part] > reserved[part] for part in flag_parts)):
        return trace.choose(flag_action, f"合成{FLAG}", "高顺位装备已留料，且有可穿戴的非主C非生存位")
    for part in flag_parts:
        reserved[part] += flag_needed
    if state.reforge_charges > 0:
        for item in reversed(BASIC_EQUIPMENT_ORDER):
            action = ReforgeItemAction(item)
            if stock[item] > reserved[item] and action.key not in state.unavailable_actions:
                return trace.choose(action, f"冶炼{item}", "已为合成链预留材料，冶炼一件闲置散件")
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
            if any(item in CORE_GEAR for item in map(base_equipment_name, worn)) and any(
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
        preferred = next((REQUIRED_GEAR[owner] for owner, group in GEAR_GROUPS.items()
                          if owner in REQUIRED_GEAR and name in group), REQUIRED_GEAR.get(name))
        if not (preferred or name == CORE):
            continue
        if len(worn) < 3:
            continue
        worn = tuple(map(base_equipment_name, worn))
        if name == CORE:
            if all(item in (*CORE_GEAR, *CORE_EMBLEMS) for item in worn):
                continue
            if any(stock[item] or not (Counter(GEAR_RECIPES[item]) - stock) for item in CORE_GEAR):
                return slot
        elif preferred not in worn and stock[preferred]:
            return slot
    return None


def _reward_loadouts(state: DialogSnapshot) -> dict[str, tuple[str, ...]]:
    gear = dict(state.worn_gear)
    loadouts = {}
    if state.board:
        for slot in _identified(state.board.slots):
            name = _name(slot.unit.name)
            if name not in EQUIPMENT_TARGETS:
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
    core_worn = _core_output_count(loadouts.get(CORE, ()))
    core_room = max(0, 3 - core_worn - _usable_core_stock(loadouts.get(CORE, ()), stock))
    if reserve is None:
        reserve = _emblem_reserve(_emblem_plan(stock, loadouts.get(CORE, ())))
    knife, star = max(0, stock["折叠小刀"] - reserve["折叠小刀"]), stock["幸运星"]
    saws = min(knife, star, core_room)
    blades = min((knife - saws) // 2, core_room - saws)
    return core_room, saws, blades


def _supply_gear_order(loadouts: dict[str, tuple[str, ...]], stock: Counter[str],
                       plan: dict[str, str] | None = None) -> tuple[str, ...]:
    if plan is None:
        plan = _emblem_plan(stock, loadouts.get(CORE, ()))
    reserve = _emblem_reserve(plan)
    core_room, saws, blades = _core_supply_needs(loadouts, stock, reserve)
    star = stock["幸运星"]
    priority = list(plan)
    for item, source in plan.items():
        if not source:
            priority.append(EMBLEM_INGREDIENTS[item][0])
    priority.extend(_emblem_shortages(plan, stock))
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
    return tuple(dict.fromkeys(priority))


def _early_equipment_order(loadouts: dict[str, tuple[str, ...]], stock: Counter[str], acquired: Counter[str],
                           plan: dict[str, str]) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    core_room, saws, blades = _core_supply_needs(loadouts, stock, _emblem_reserve(plan))
    before_recruits = _emblem_shortages(plan, stock)
    priority = list(before_recruits)
    if core_room > saws + blades:
        priority.extend(CORE_GEAR)
        priority.append("折叠小刀")
        if stock["幸运星"] < core_room - blades:
            priority.append("幸运星")
    priority.append("光能电池")
    priority.extend(sorted(BASIC_EQUIPMENT_ORDER[1:-2], key=acquired.__getitem__))
    priority.extend(BASIC_EQUIPMENT_ORDER[-2:])
    missing = _gear_missing(loadouts, stock, include_full=True)
    priority.extend(item for name, item in GEAR_ORDER if (name, item) in missing)
    return tuple(dict.fromkeys(priority)), before_recruits, core_room <= saws + blades


# 投资分值按《连击大黑塔_选择结果.txt》导出的图鉴全名配置。
HERTA_ENVIRONMENT_SCORES: dict[str, int] = {
    "火药味": 4,
    "特权阶级": 2,
    "增发货币": 3,
    "深井角斗场": 2,
    "经济过热": -1,
    "二手市场": 4,
    "人身意外险": 4,
    "过剩经费": 3,
    "人才引进": 1,
    "彩虹时代": -1,
    "黄金时代": 0,
    "白银时代": 5,
    "蓝海": 1,
    "轮岗": -1,
    "三星佩佩": 1,
    "粗星佩佩": 1,
    "战争边疆": -1,
    "劳务派遣合同": 1,
    "经济严重过热": -1,
    "长线利好": 5,
    "人才下沉": 3,
    "联席决策": 2,
    "头彩": 0,
    "尾彩": 0,
    "红钻贵族": 3,
    "蓝钻贵族": 3,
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
    "提前登场": 1,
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
    "追击邀请": 0,
    "持续伤害邀请": 1,
    "群攻邀请": 0,
    "连击邀请": 4,
    "击破邀请": 0,
    "召唤邀请": 3,
    "欢愉邀请": 0,
    "反击邀请": 0,
    "能量邀请": 0,
    "仙舟舰队概念股": 1,
    "奇兽花园概念股": 1,
    "幻月游戏概念股": 0,
    "开拓银轨概念股": 2,
    "千星商会概念股": 0,
    "追击概念股": 0,
    "持续伤害概念股": 2,
    "群攻概念股": 2,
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
    "简单模式": 1,
    "难度修改器": 1,
    "幸运喷雾": 2,
    "免战牌": 0,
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
    "长期主义+": 3,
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
    "五百强": 3,
    "大扩招": 5,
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
    "刷新连锁": 0,
    "刷新连锁+": 0,
    "再议一次·金": 3,
    "仙舟舰队星徽": 3,
    "奇兽花园星徽": 0,
    "幻月游戏星徽": 0,
    "星间旅人星徽": 1,
    "开拓银轨星徽": 0,
    "星核猎手星徽": 0,
    "小小巨人星徽": 3,
    "梦境交织星徽": 3,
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
    "折叠小刀祝福": 2,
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
    "好运令牌·金": 2,
    "好运来": 5,
    "黄金垃圾": 4,
    "奇美成长记": 0,
    "舰装焕新": 0,
    "幻月集结": 2,
    "全速开拓": 1,
    "全速开拓+": 1,
    "终结加演": 2,
    "伙伴总动员": 1,
    "愈挫愈烈": 0,
    "阿哈大悦": 0,
    "人海战术": 1,
    "打通上下游·金": 2,
    "独狼": 0,
    "中产阶级": 2,
    "前段发力": 2,
    "三三三": 1,
    "创伤小组": -1,
    "绕口令": 1,
    "榜样的力量·金": 1,
    "OOTD·金": 1,
    "打人就打脸·金": 2,
    "团队力量·金": 1,
    "钻石恒永久": 2,
    "星魂升华": 4,
    "爆仓": 3,
    "终身雇佣": -1,
    "高端人才投资": 2,
    "超额幸运": 2,
    "退化": 4,
    "开源节流": 4,
    "商业间谍": 3,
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
    "着眼当下": -1,
    "装备变现": 2,
    "装备变现+": 2,
    "中坚接力": 1,
    "再议一次·彩": 3,
    "分批扩招": 4,
    "星徽大使叽米": 5,
    "仙舟舰队星徽套组": 2,
    "奇兽花园星徽套组": 1,
    "幻月游戏星徽套组": 1,
    "星间旅人星徽套组": 1,
    "开拓银轨星徽套组": 1,
    "星核猎手星徽套组": 0,
    "小小巨人星徽套组": 2,
    "梦境交织星徽套组": 2,
    "黄金大饭店星徽套组": 0,
    "追击星徽套组": 0,
    "持续伤害星徽套组": 0,
    "群攻星徽套组": 2,
    "连击星徽套组": 3,
    "击破星徽套组": 0,
    "召唤星徽套组": 1,
    "欢愉星徽套组": 1,
    "反击星徽套组": 1,
    "能量星徽套组": 1,
    "治疗星徽套组": 0,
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
    "跨界礼包": 3,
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
    "榜样的力量·彩": 4,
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
    "终结火铳": 0,
    "渐冻寒潮": 0,
    "伤痕击破者": 0,
    "后台专家": 0,
    "花团锦簇": 0,
    "从师": 0,
    "连携追击": 0,
    "四维狂潮": 0,
    "蚁群效应": 1,
    "一瞬提拔": 1,
    "三项冠军": 1,
    "集气勇者": 1,
    "共生战衣": 1,
    "疾行派对客": 1,
    "涡轮增压": 1,
    "如履添翼": 1,
    "守阵者": 1,
    "速度专家": 1,
    "普攻精英": 1,
    "靴履收藏家": 1,
    "自我拷贝·过载": 1,
    "苦战寻宝": 1,
    "仰卧起坐": 1,
    "五冕之王": 2,
    "光环辐射": 2,
    "社交达人": 2,
    "自我拷贝": 2,
    "与死神赛跑": 2,
    "全勤底薪": 2,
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
    "社交大师": 2,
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
    "命定主角": 3,
    "战场学者·精英": 4,
    "炼金术": 4,
    "信心激励": 4,
    "毒药专家": 4,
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
    "三项冠军": (CORE,),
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
    "领猎人": ("昔涟", "千冶·刃", "风堇", "寒鸦", "缇宝"),
    "刷新视界·进阶": ("花火",),
    "与死神赛跑": ("花火",),
    "囤金勇者": (CORE,),
    "炼金术": (CORE,),
    "狂热连胜": (CORE,),
    "全勤底薪": ("花火",),
    "纳米改件": (CORE,),
    "邀请函": ("刻律德菈",),
    "共生战衣": ("花火",),
    "脆弱杀手": ("刻律德菈",),
    "虚弱猎手": ("花火",),
    "信心激励": ("花火",),
    "飞速进场": ("昔涟",),
    "刀具收藏家": (CORE,),
    "疾行派对客": ("花火",),
    "追忆回唤者": (CORE,),
    "毒药专家": ("千冶·刃",),
    "天选幸运儿": (CORE,),
    "涡轮增压": ("花火",),
    "遇强则强": (CORE,),
    "前台专家": (CORE,),
    "如履添翼": ("花火",),
    "终结精英": (CORE,),
    "重甲护卫": ("花火",),
    "天才医师": ("风堇",),
    "守阵者": ("风堇",),
    "速度专家": ("花火",),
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
    "靴履收藏家": ("花火",),
    "逐日": (CORE,),
    "心灵激励师": ("花火",),
    "闪耀蓝星": (CORE,),
    "自我拷贝·过载": (CORE,),
    "社交大师": ("刻律德菈",),
    "幸运勇者": (CORE,),
    "苦战寻宝": ("风堇",),
    "灵魂打击者": (CORE,),
    "命定主角": ("刻律德菈",),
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
RECRUIT_CHOICES = ("员工招募书", "员工聘用书", "专家邀请函")
ITEM_CHOICES = ("武装箱", "重装武装箱", "火力武装箱", "星徽秘典", "选择装备", "为阿哈选择1件简易装备")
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


def _investment_score(text: str, hp: int | None, *, exclusions: list[str]) -> int | None:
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
    groups = state.groups or tuple((index,) for index in cards)
    trace.info.append("投资分组 " + _items(
        f"组{group[0]}［{_items(_dialog_card_text(cards[i]) if i in cards else f'{i}:未识别' for i in group)}］"
        for group in groups
    ) + f"；收录优先={'是' if state.catalog_first else '否'}，可刷新={'是' if state.refresh_available else '否'}，"
        f"可跳过={'是' if state.can_skip else '否'}")
    is_environment = state.title == "投资环境"
    resolve = resolve_environment if is_environment else resolve_investment
    score_table = HERTA_ENVIRONMENT_SCORES if is_environment else HERTA_INVESTMENT_SCORES
    readable = {i: card for i, card in cards.items() if card.title.strip()}
    catalog_scores = {i: score_table[entry.name] for i, card in readable.items()
                      if (entry := resolve(card.title)) is not None and entry.name in score_table}

    def score_text(index: int) -> str:
        if index not in readable:
            return f"{index}:未完整识别"
        value = f"{catalog_scores[index]} 分" if index in catalog_scores else "图鉴未匹配，按 0 分"
        return f"{_dialog_card_text(cards[index])}={value}"

    indices = cards.keys() | {index for group in groups for index in group}
    trace.info.append("单卡评分 " + _items(map(score_text, sorted(indices))))
    if is_environment:
        missing = tuple(index for index in range(3) if index not in readable)
        if missing:
            trace.debug.append(f"投资环境未识别栏位 {missing}")
            return trace.choose(SkipDialogAction(), "等待重读投资环境", "三栏卡名尚未读齐")
    ranked = []
    for group in groups:
        if not all(index in readable for index in group):
            trace.debug.append(f"投资组 {group}，未读到组内完整卡名")
            if len(group) > 1:
                trace.info.append(f"投资组 {group}，组评分=未完整识别")
            continue
        scores = tuple(catalog_scores.get(index, 0) for index in group)
        score = min(scores) if min(scores) < 0 else sum(scores)
        if len(group) > 1:
            trace.info.append(f"投资组 {group}，组评分={score} 分")
        trace.debug.append(f"投资组 {group} {_items(cards[i].title for i in group)}，单卡评分={scores}，组评分={score}")
        ranked.append((score, -min(group), group))

    best = max(ranked, default=None)
    if best is None:
        return trace.choose(SkipDialogAction(), "停止投资点选", "没有读到任何完整投资组")
    score, _, group = best
    if state.refresh_available:
        if is_environment and score <= 1:
            return trace.choose(RefreshDialogAction(), "免费重选投资环境", f"当前最高分为 {score} 分")
        if not is_environment:
            refresh = tuple(g for g in (state.refreshable_groups or groups) if g != group)
            if refresh:
                return trace.choose(RefreshDialogAction(refresh), f"刷新投资组 {_items(refresh)}",
                                    f"保留当前最高分组 {group}（{score} 分）")
    return trace.choose(SelectDialogIndicesAction(group),
                        f"投资组 {_items(_dialog_card_text(cards[i]) for i in group)}",
                        f"查表最高分 {score} 分，同分取最左组")


def _encounter_rank(card: DialogCard) -> int:
    digits = "一二三四五六七八九"
    if match := re.fullmatch(r"遭遇其([一二三四五六七八九1-9])", card.title):
        number = match[1]
        return digits.index(number) + 1 if number in digits else int(number)
    return 10 if card.title in {"普通遭遇", "普通挑战", "稳妥迎战"} else 11


def _halo_difficulty(text: str) -> int | None:
    difficulty = 0
    for clause in re.split(r"[，。；,;]", text):
        if "敌人难度" not in clause or re.search(r"降低敌人难度|敌人难度(?:降低|[-－−])", clause):
            continue
        match = re.search(r"敌人难度(?:提高|提升|增加|[+＋])(\d+)", clause)
        if match is None:
            return None
        difficulty = max(difficulty, int(match[1]))
    return difficulty


class HertaAutonomousStrategy:
    strategy_id = HIGH_HERTA
    display_name = "连击大黑塔"
    cores = HERTA_LINEUP.cores
    allow_dual_output = True

    def __init__(self) -> None:
        self.formation_reached: bool
        self.opening_search_done: bool
        self.reset_match()

    def reset_match(self) -> None:
        self.formation_reached = False
        self.opening_search_done = False
        self._search_threshold: int | None = None
        self._last_trace: _Decision | None = None
        self._last_prep_view: tuple[str, str, bool] | None = None
        self._last_shop_stage: str | None = None
        self._first_halo_on_core: bool | None = None
        self._reforge_charges = 0
        self.inherited_gear: dict[str, list[str]] = {}
        self.emblem_conflicts: set[tuple[str, str]] = set()
        self.pending_recipes: set[tuple[str, str]] = set()
        self.core_three_confirmed = False
        self.pending_core_merge = False
        self.basic_acquired: Counter[str] = Counter()
        self.basic_spent: Counter[str] = Counter()
        self._inventory_observed = False
        self.reset_supply()

    def should_read_equipment(self, slot: Slot, inventory: tuple[str, ...]) -> bool:
        if _name(slot.unit.name) in EQUIPMENT_TARGETS:
            return True
        return (slot.unit.equipment in (0, 1, 2) and self.emblem_wearer(slot)
                and any(item and item.endswith("星徽") and item not in CORE_EMBLEMS for item in inventory))

    def record_loadout_sync(self, slot: Slot) -> None:
        if _name(slot.unit.name) == CORE:
            self.pending_core_merge = False

    def record_emblem_conflict(self, name: str, item: str) -> None:
        if item.endswith("星徽") and item not in CORE_EMBLEMS:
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

    def record_sale(self, name: str, successor: str | None, gear: tuple[str, ...]) -> None:
        returned = tuple(item for item in gear if item != "翻飞之币")
        items = (*returned, *self.inherited_gear.pop(_name(name), ()))
        if successor and items:
            self.inherited_gear.setdefault(successor, []).extend(items)

    def record_disassembly(self, successor: str, items: tuple[str, ...]) -> None:
        self.inherited_gear.setdefault(successor, []).extend(items)

    def is_inherited_equipment(self, name: str, item: str) -> bool:
        return item in self.inherited_gear.get(_name(name), ())

    def record_equipped(self, name: str, item: str) -> None:
        owner = _name(name)
        items = self.inherited_gear.get(owner)
        if items and item in items:
            items.remove(item)
            if not items:
                del self.inherited_gear[owner]

    def observe_inventory(self, inventory, worn_gear) -> None:
        physical = basic_equipment_counts((*inventory, *(item for _, gear in worn_gear for item in gear)))
        self.basic_acquired |= physical + self.basic_spent
        self._inventory_observed = True

    def _acquired_counts(self, inventory, worn_gear) -> Counter[str]:
        # 接管前没有已核对的库存时，只按本次可见物品估算。预选的奖励不计入历史。
        if not self._inventory_observed and not self.basic_acquired:
            return basic_equipment_counts((*inventory, *(item for _, gear in worn_gear for item in gear)))
        return self.basic_acquired.copy()

    def record_equipment_reward(self, items) -> None:
        self.basic_acquired.update(basic_equipment_counts(items))

    def record_reforge(self, item: str) -> None:
        self.basic_spent[item] += 1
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

    def record_halo_selection(self, stage: str, target: Slot) -> None:
        if stage.startswith("1-"):
            self._first_halo_on_core = _name(target.unit.name) == CORE if target.unit else None

    def _required_halo_on_core(self, state: HaloSnapshot) -> bool | None:
        if not state.stage.startswith("2-"):
            return None
        field = state.board.field if state.board else ()
        assigned = {_name(s.unit.name) == CORE for s in field if s.unit and s.unit.has_halo}
        if len(assigned) == 1:
            return not next(iter(assigned))
        if not assigned and self._first_halo_on_core is not None:
            return not self._first_halo_on_core
        return None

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

    @staticmethod
    def _board(board: Board, worn_gear=()) -> Board:
        gear = dict(worn_gear)
        cores = _owned(board, CORE)
        active = tuple(slot for slot in cores if slot.zone != "bench") or cores
        combo = (board.level or board.capacity) >= 8 and any(
            COMBO_EMBLEM in (_known_worn(slot, gear) or ()) for slot in active
        )
        return replace(board, lineup=COMBO_LINEUP if combo else HERTA_LINEUP)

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
            points = _transition_value(field, board.capacity)[0]
            if points < threshold:
                return
            bonds = _items(f"{len(field & members)}{label}" for label, (members, tiers) in TRANSITION_RULES.items()
                           if len(field & members) >= min(tiers))
            reason = f"{bonds}，羁绊总分 {points} ≥ {threshold}"
        else:
            return
        self.opening_search_done = True
        trace.info.append(f"opening_search_done 锁定，命中 {reason}")

    def decide_prep(self, state: PrepSnapshot) -> PrepAction:
        self._reforge_charges = state.reforge_charges
        trace = self._begin(state.stage, "备战")
        board = self._board(state.board, state.worn_gear)
        if state.mode_confirmed and state.mode == "overclock":
            board = replace(board, final_node="3-5")
        view = state.stage, state.mode, state.mode_confirmed
        if view != self._last_prep_view:
            self._last_prep_view = view
            names = _names(board.field)
            roles = "；".join(f"{label} {len(names & members)} 名（{_items(sorted(names & members))}）"
                             for label, members in (("连击", COMBO), ("群攻", AOE), ("生存位", SUSTAINS)))
            mode = {"normal": "高难", "overclock": "超频"}.get(state.mode, state.mode)
            experience = "/".join(map(str, board.exp)) if board.exp is not None else "未识别"
            trace.info.append(f"节点概览 模式 {mode}{'' if state.mode_confirmed else '（待确认）'}，"
                              f"等级 {_known(board.level)}，经验 {experience}，金币 {_known(board.gold)}，"
                              f"血量 {_known(board.hp)}，人口 {board.used}/{board.capacity}；{roles}")
        self._sync(board, trace)
        formed, opening_done = self._formed(board), self.opening_search_done
        in_transition = _opening_transition(board, formed)
        bench = tuple(s for s in board.slots if s.zone == "bench")
        trace.debug.extend((f"在场名单 {_roster_text(board.field)}", f"备战席名单 {_roster_text(bench)}"))
        carriers = _fortune_carriers(state.inventory_items, state.worn_gear)
        sales = disposable_bench(board, formed=formed, blocked_points=state.blocked_sales,
                                 failed_moves=state.failed_moves, carriers=carriers, debug=trace.debug)
        deferred = state.deferred_ops
        exp = _exp_action(board, state.experience_cost, deferred, formed=formed)
        deployment_status = ("两步调位待完成" if state.pending_moves else
                             "已延后" if "部署" in deferred and board.front_count else "可评估")
        trace.info.append(
            f"备战选项 奖励={'可领' if state.has_uncollected_rewards else '无'}，"
            f"经验={f'可买 {exp.times} 次' if exp else '暂缓'}，"
            f"部署={deployment_status}，拆装={'工具可用' if state.disassembly_tool_ready else '无可用工具'}，"
            f"可出售={_items(s.unit.name for s in sales)}，"
            f"商店={'已延后' if '商店' in deferred else '已读' if state.cached_shop else '待读'}，"
            f"配装={'已处理' if state.equip_done or '配装' in deferred else '待评估'}，"
            f"背包={_items(state.inventory_items)}，光环={'待选' if state.halo_preview else '无预览'}，"
            f"推进={state.advance_text or '待核对'}"
        )
        trace.info.append(_acquired_text(self._acquired_counts(state.inventory_items, state.worn_gear)))
        exp_reserve = _exp_reserve(board, formed=formed)
        trace.debug.append(f"经验报价={_known(state.experience_cost)}，经验保留金币={_known(exp_reserve)}，"
                           f"延后操作={_items(sorted(deferred))}，待完成调位={_plan_text(state.pending_moves) or '无'}")

        def buy_exp(action: BuyExpAction) -> PrepAction:
            return trace.choose(action, "试买经验" if action.probe else f"购买经验 {action.times} 次",
                                _exp_reason(board, formed=formed))

        if state.pending_moves:
            source, target = state.pending_moves[0]
            actual = {s.point: s for s in board.slots}
            current_source, current_target = actual.get(source.point), actual.get(target.point)
            if (current_source and current_target and current_source.unit and source.unit
                    and current_source.unit.name == source.unit.name
                    and current_source.unit.stars == source.unit.stars
                    and (source.point, target.point) not in state.failed_moves
                    and (_can_move(board, current_source, current_target, population_fill=True)
                         if current_source.zone == "bench" and board.used < board.capacity
                         else _transition_move_allowed(board, current_source, current_target, fallback=True)
                         if in_transition else _can_move(board, current_source, current_target))):
                return trace.choose(MoveUnitAction(current_source, current_target),
                                    _plan_text(((current_source, current_target),)), "完成两步保底换阵的第二步")
            # 驱动看到暂存调位的第二步不再合法时，会先恢复原位再重新规划。
            return trace.choose(AdvanceBoardAction(), "回退暂存调位", "第二步当前无法安全执行，先恢复原位")
        consumable = _consumable_plan(state, board)
        if isinstance(consumable, UseConsumableAction) and consumable.item in PROJECTORS:
            return trace.choose(consumable, f"对{consumable.slot.unit.name}使用{consumable.item}",
                                "当前角色和投影仪次数已达到使用条件")
        need_space = not board.has_bench_space and bool(sales)
        if state.advance_text in NON_COMBAT_ADVANCE and not need_space:
            return trace.choose(AdvanceBoardAction(), f"推进节点（{state.advance_text}）", "前往茶歇、宝库或补给等非战斗阶段")
        if not in_transition and "部署" not in deferred and (restore := _restore_sparkle(board, state.failed_moves)) is not None:
            return trace.choose(MoveUnitAction(*restore), _plan_text((restore,)), "大黑塔接管前台1号位后优先让花火回到前台")
        if exp and _first_boss(board) and (board.level or 0) < 6:
            return buy_exp(exp)
        if state.halo_preview and "光环" not in deferred:
            return trace.choose(EnterHaloAction(), "进入主角光环", "已看到待处理的光环预览")
        if state.has_uncollected_rewards and not need_space:
            return trace.choose(CollectRewardsAction(), "领取奖励", "先处理棋盘上可领取的武装箱或晶矿")
        if isinstance(consumable, UseConsumableAction) and consumable.item == PRIVILEGE_CARD:
            return trace.choose(consumable, f"对{consumable.slot.unit.name}使用{consumable.item}",
                                "打开选装，领取特权装备")
        if sales and _progress(board) in EARLY_SALE_STAGES:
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
        self._release_badges(board, state.worn_gear)
        core = next((slot for slot in _owned(board, CORE) if slot.zone != "bench"), None)
        if self.pending_core_merge and (merged := _consumable_target(board, CORE)):
            if f"穿戴核对:{merged.point}" not in deferred:
                return trace.choose(RunEquipAction(merged), f"核对{_slot_text(merged)}穿戴", "升星后重新确认主核星徽")
        if (board.level or board.capacity) >= 8 and core:
            core_gear = _known_worn(core, worn)
            if core_gear is None and f"穿戴核对:{core.point}" not in deferred:
                return trace.choose(RunEquipAction(core), f"核对{_slot_text(core)}穿戴", "先确认连击星徽阵容")
            if ("配装" not in deferred and core_gear is not None and not self.pending_core_merge
                    and COMBO_EMBLEM in state.inventory_items and COMBO_EMBLEM not in core_gear):
                if _core_emblem_equip(core, core_gear, state.inventory_items, state.unavailable_equip_actions):
                    return trace.choose(RunEquipAction(), "穿戴大黑塔专属星徽", "先确认阵容再调位或清仓")
                if state.disassembly_tool_ready and _blocked_loadout(state, board, self.inherited_gear) == core:
                    return trace.choose(DisassembleAction(core), "腾出大黑塔星徽栏", "穿上连击星徽后重新核对阵容")
        if state.disassembly_tool_ready:
            for slot in (*_owned(board, "白露"), *(
                    slot for name in RETAINED_RESERVES for slot in _owned(board, name))):
                successor = _successor(board, _name(slot.unit.name), _names(board.field))
                protected = _carrier_points(board, carriers) | _retained_reserves(board, _names(board.slots))
                if successor and (_name(slot.unit.name) == "白露" or slot.point in protected):
                    if action := _inherit_disassembly(slot, successor, state, worn, trace):
                        return action
        moves = None
        deploy = "部署" not in deferred or not board.front_count or board.used < board.capacity
        if in_transition and deploy:
            searching_opening = _opening_threshold(board) is not None and not opening_done
            moves = deployment(board, formed=formed, searching_opening=searching_opening,
                               failed_moves=state.failed_moves, debug=trace.debug)
            if moves:
                # 先执行已验证的换阵，避免出售稍后才会用到的过渡拼图。
                sales = tuple(s for s in sales if _name(s.unit.name) not in TRANSITION
                              and all(s != source for source, _ in moves))
        direct_sale = _field_replacement_sale(board, formed, state.blocked_sales, state.failed_moves, carriers)
        names = _names(board.slots)
        for sale in (*sales, *((direct_sale,) if direct_sale else ())):
            successor = _successor(board, _name(sale.unit.name), names)
            if successor or _name(sale.unit.name) == "缇宝" and _final_flex(board) == "星期日":
                if not successor:
                    return trace.choose(SellUnitAction(sale, allow_equipped=True),
                                        f"出售{_slot_text(sale)}", "连击星徽阵容已由星期日接替")
                return trace.choose(SellUnitAction(sale, allow_equipped=True, inherit_to=successor),
                                    f"出售{_slot_text(sale)}", f"由{successor}接替，优先继承已核实装备")
            reason = ("备战席满，预留一个空位" if not board.has_bench_space else
                      "阵容成型后立刻售卖阵容外角色或多余副本" if formed
                      else "过渡期立刻售卖无缺口用途的候补，回笼金币")
            return trace.choose(SellUnitAction(sale), f"出售{_slot_text(sale)}", reason)
        # 零储备升本均优先于商店，无法购买经验时仍处理自然商品。
        if exp and _exp_before_shop(board, formed=formed):
            return buy_exp(exp)

        plane, node = _progress(board)
        if deploy:
            if moves is None:
                moves = deployment(board, formed=formed, failed_moves=state.failed_moves, debug=trace.debug)
            if moves:
                source, target = moves[0]
                if target.zone == "bench" and (successor := _successor(board, _name(source.unit.name), names)):
                    if source.unit.removable_equipment and _known_worn(source, worn) is None:
                        if f"穿戴核对:{source.point}" not in deferred:
                            return trace.choose(RunEquipAction(source), f"核对{_slot_text(source)}穿戴", "换阵前确认继承装备")
                    if (_name(source.unit.name) == "白露"
                            or source.point in (_retained_reserves(board, names) | _carrier_points(board, carriers))):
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
        if not in_transition and state.disassembly_tool_ready and board.has_bench_space:
            for slot in _identified(board.field):
                name = _name(slot.unit.name)
                if not slot.unit.equipment or f"拆装:{slot.point}" in deferred or name in SPECIAL:
                    continue
                target = _stronger_copy(board, slot, preserve_gear=False)
                if target and target.unit.equipment < slot.unit.equipment:
                    return trace.choose(DisassembleAction(slot, target), f"卸下{_slot_text(slot)}的装备",
                                        f"为同名 {target.unit.stars}★ 替换保留装备")
                if board.core_ready and name in {"瓦尔特", "那刻夏"} and "部署" not in deferred:
                    unequipped = replace(slot, unit=replace(slot.unit, equipment=0))
                    planned_board = replace(board, slots=tuple(unequipped if s == slot else s for s in board.slots))
                    moves = deployment(planned_board, formed=formed, failed_moves=state.failed_moves, debug=trace.debug)
                    if len(moves) == 2 and moves[0][0] == unequipped:
                        return trace.choose(DisassembleAction(slot), f"卸下{_slot_text(slot)}的装备",
                                            f"保留装备以执行安全换阵 {_plan_text(moves)}")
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
                mode_confirmed=state.mode_confirmed,
            )
            equipment_trace = _Decision(state.stage, "背包配装")
            planned = self._plan_equipment(equipment, equipment_trace)
            trace.debug.extend(equipment_trace.debug)
            if not isinstance(planned, SkipEquipAction) and (
                    not isinstance(planned, ReforgeItemAction)
                    or planned.item in (RED_DIAMOND, BLUE_DIAMOND) or consumable is None):
                return trace.choose(RunEquipAction(), "执行背包配装", "已找到可执行的背包配装操作")
        if isinstance(consumable, UseConsumableAction):
            return trace.choose(consumable, f"对{consumable.slot.unit.name}使用{consumable.item}",
                                "按顺位使用好运令牌并补充目标装备")
        mandatory = None
        if "商店" not in deferred and board.gold is not None:
            cached = state.cached_shop
            if cached is None or cached.stage != board.stage or cached.refreshes != state.refreshes_used:
                if self._last_shop_stage != board.stage:
                    reason = "首次开店核对自然商品"
                elif cached is None or cached.stage != board.stage:
                    reason = "本节点没有完整商品缓存，重读商店栏位"
                else:
                    reason = "刷新次数已变化，核对新一轮商品"
                return trace.choose(OpenShopAction(), "打开商店", reason)
            mandatory = _shop_purchase(board, cached.offers, formed,
                                       require_space=False, mandatory_only=True, carriers=carriers)
            buy = _shop_purchase(board, cached.offers, formed, carriers=carriers)
            if mandatory and buy == mandatory:
                return trace.choose(OpenShopAction(), "打开商店", f"缓存中有规则9必买卡 {mandatory.name}")
            if buy and not (mandatory and _name(mandatory.name) == CORE) or not mandatory and _can_refresh(
                    board, cached.refresh_price, formed, opening_done):
                reason = f"缓存中有可买商品 {buy.name}" if buy else "当前搜牌目标和金币仍允许刷新"
                return trace.choose(OpenShopAction(), "打开商店", reason)
        if exp:
            return buy_exp(exp)
        if (board.level in (6, 7, 8) and exp_reserve is not None and board.gold is not None
                and state.experience_cost and board.purchases_to_level):
            goal_cost = board.purchases_to_level * state.experience_cost
            floor = exp_reserve
            reason = "本节点经验已延后" if "经验" in deferred else f"当前金币 {board.gold}，保留 {floor} 金"
            trace.info.append(f"升{board.level + 1}级还需 {board.purchases_to_level} 次、{goal_cost} 金，{reason}")
        if (board.level or board.capacity) >= 8 and _equipment_boss(state.stage, state.mode, state.mode_confirmed):
            if late_missing := _boss_missing(board):
                trace.info.append(f"首领战复核 缺 {_items(late_missing)}")
        missing = _boss_missing(board) if (plane, node) == (1, _opening_nodes(board)[1]) else ()
        boss_unready = missing or (board.level or 0) < 6
        if (plane, node) == (1, _opening_nodes(board)[1]) and boss_unready:
            targets, interest = _search_targets(board, formed, opening_done)
            minimum, budget = _refresh_budget(board, state.cached_shop.refresh_price if state.cached_shop else None,
                                              targets, interest, require_space=True)
            if "商店" in deferred:
                stopped = "商店操作已延后"
            elif mandatory and not board.has_bench_space:
                stopped = f"备战席满，未能安全腾位购买{mandatory.name}"
            elif minimum is not None:
                stopped = f"刷新至少需{minimum}金，当前{_known(board.gold)}金"
            else:
                stopped = budget
            exp_status = "，经验已延后或当前无法购买，将以现有等级应战" if (board.level or 0) < 6 else ""
            roster = f"缺 {_items(missing)}" if missing else "阵容主目标已达成"
            trace.info.append(f"首领战复核 {roster}，{stopped}{exp_status}，按现有阵容继续")
        if state.advance_text in ("选择主角", "返回主角选择"):
            if "光环" in deferred:
                return trace.choose(AdvanceBoardAction(), "暂缓推进", "当前节点仍需处理已延后的主角光环")
            return trace.choose(EnterHaloAction(), "进入主角光环", "棋盘的推进入口要求先选择主角")
        if state.advance_text == "出战" or (state.advance_text or "").startswith("跳过"):
            if not board.has_bench_space:
                trace.info.append("备战席没有空位，未找到可安全出售的角色")
            trace.info.append(f"出战前备战席 {_roster_text(s for s in board.slots if s.zone == 'bench')}")
            return trace.choose(AdvanceBoardAction(), f"推进出战（{state.advance_text}）", "本轮备战没有更高优先级操作")
        return trace.choose(AdvanceBoardAction(), "核对推进按钮", "本轮备战无可执行操作，等待界面确认下一步")

    def decide_shop(self, state: ShopSnapshot) -> ShopAction:
        trace = self._begin(state.stage, "商店")
        self._last_shop_stage = state.stage
        board = self._board(state.board, state.worn_gear)
        self._sync(board, trace)
        columns = {o.column: f"{o.name}/{o.stars}★/{o.cost}金" for o in state.offers}
        columns.update({i: f"{name}（SPECIAL）" for i, name in state.special_columns})
        trace.info.append("商品栏 " + _items(
            f"{i + 1}:{columns.get(i, '空栏' if i in state.empty_columns else '未识别')}"
            for i in sorted(set(range(5)) | columns.keys())
        ) + f"；刷新费 {_known(state.refresh_price)} 金，当前金币 {_known(state.gold)}")
        formed, opening_done = self._formed(board), self.opening_search_done
        offers = tuple(o for o in state.offers if o.column not in state.unavailable_columns)
        evaluated: dict[int, tuple[str, tuple | None]] = {}
        carriers = _fortune_carriers(state.inventory_items, state.worn_gear)
        buy = _shop_purchase(board, offers, formed, carriers=carriers, evaluated=evaluated)
        mandatory = _shop_purchase(board, offers, formed, require_space=False, mandatory_only=True, carriers=carriers)
        core_offered = mandatory is not None and _name(mandatory.name) == CORE
        exp_first = (_first_boss(board) or not core_offered) and _exp_before_shop(board, formed=formed) and _exp_action(
            board, state.experience_cost, frozenset(), formed=formed)
        targets, interest = _search_targets(board, formed, opening_done)
        minimum, budget = _refresh_budget(board, state.refresh_price, targets, interest, require_space=True)
        trace.debug.append(f"_search_targets={_items(sorted(targets))}，利息保留={interest}，"
                           f"预算阈值={minimum if minimum is not None else '不刷新'}（{budget}）")
        for o in state.offers:
            reason, key = evaluated.get(o.column, (
                "已停用该栏" if o.column in state.unavailable_columns else "金币未识别", None))
            result = ("跳过" if key is None else "入选" if o == buy and not exp_first
                      else "经验优先，暂缓购买" if exp_first else "顺位落后")
            trace.debug.append(f"第 {o.column + 1} 栏 {columns[o.column]}，{result}，{reason}"
                               + (f"，排序键={key}" if key is not None else ""))
        for column, name in state.special_columns:
            trace.debug.append(f"第 {column + 1} 栏 {name}，SPECIAL拦截（玩家自定义开拓者名）")
        if board.gold is None:
            return trace.choose(CloseShopAction(), "关闭商店", "未核对当前金币")
        if exp_first:
            return trace.choose(CloseShopAction(), "关闭商店", _exp_reason(board, formed=formed))
        if buy and (not core_offered or _name(buy.name) == CORE):
            return trace.choose(BuyShopOfferAction(buy, merge_purchase(board, buy)), f"购买 {columns[buy.column]}",
                                evaluated[buy.column][0])
        if mandatory:
            return trace.choose(CloseShopAction(), "关闭商店", f"备战满且 {mandatory.name} 无法直接合成，返回棋盘腾位")
        if not (formed or opening_done) and (threshold := _opening_threshold(board)):
            _, target = _transition_plan(board, state.failed_moves)
            points = _transition_value(target, board.capacity)[0]
            trace.debug.append(f"过渡可达阵容 {_items(sorted(target))}，羁绊总分 {points}，停搜要求 {threshold}")
            if points >= threshold:
                return trace.choose(CloseShopAction(), "关闭商店", f"返回棋盘激活 {points} 分羁绊")
        if minimum is None:
            return trace.choose(CloseShopAction(), "关闭商店", budget)
        if board.gold < minimum:
            return trace.choose(CloseShopAction(), "关闭商店", f"刷新后预算不足，至少需 {minimum} 金（{budget}）")
        return trace.choose(RefreshShopAction(), "刷新商店", f"当前阶段继续搜 {_items(sorted(targets))}")

    def _plan_equipment(self, state: InventoryEquipSnapshot, trace: _Decision) -> InventoryEquipAction:
        self._release_badges(state.board, state.worn_gear)
        blocked = {("craft", item) for stage, item in self.pending_recipes if stage == state.stage}
        if blocked:
            state = replace(state, unavailable_actions=state.unavailable_actions | blocked)
        return _inventory_equip_plan(state, trace, acquired=self._acquired_counts(state.inventory, state.worn_gear),
                                     inherited_gear=self.inherited_gear, conflicts=self.emblem_conflicts,
                                     formed=self._formed(state.board), pending_core_merge=self.pending_core_merge)

    def decide_inventory_equip(self, state: InventoryEquipSnapshot) -> InventoryEquipAction:
        self._reforge_charges = state.reforge_charges
        return self._plan_equipment(state, self._begin(state.stage, "背包配装"))

    def decide_dialog(self, state: DialogSnapshot) -> DialogAction:
        title, page = state.title, state.page
        trace = self._begin(state.stage, title)
        if (title in ("投资环境", "投资策略", "请选择投资策略")
                and page not in (Page.TREASURY, Page.DANCE, Page.RANGER, Page.DRAGON_BOND,
                                 Page.DRAGON_CLEANSE, Page.SVAROG_MODIFICATION, Page.GARDEN, Page.HACK)):
            return _decide_investment(state, trace)
        cards = tuple(c for c in state.cards if c.index not in state.attempted_indices)
        dialog_board = self._board(state.board, state.worn_gear) if state.board is not None else None
        combo = dialog_board is not None and _final_flex(dialog_board) == "星期日"
        order = (tuple("星期日" if name == "缇宝" else name for name in DIALOG_PREFERENCES if name != "星期日")
                 if combo else DIALOG_PREFERENCES)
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

        def picks(chosen: tuple[DialogCard, ...], reason: str) -> DialogAction:
            return trace.choose(SelectDialogIndicesAction(tuple(c.index for c in chosen)),
                                _items(map(_dialog_card_text, chosen)) if chosen else "暂不点选", reason)

        def skip(reason: str) -> DialogAction:
            return trace.choose(SkipDialogAction(), "跳过" if state.can_skip else "停止点选", reason)

        def select(eligible, key, reason: str, *, excluded="不符合当前选择规则") -> DialogAction:
            ranked = [(key(card), card) for card in eligible]
            for card in cards:
                entry = next((rank for rank, option in ranked if option == card), None)
                trace.debug.append(f"{_dialog_card_text(card)}，"
                                   + (f"排序键={entry}" if entry is not None else f"排除：{excluded}"))
            if ranked:
                return picks((min(ranked, key=lambda entry: entry[0])[1],), reason)
            return skip("没有读到符合选择规则的候选")

        def click(point: Point, description: str, reason: str) -> DialogAction:
            trace.debug.append(f"界面操作坐标={point}")
            return trace.choose(ClickDialogPointAction(point, description), description, reason)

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
            return picks(tuple(choices[:remaining]), "按共舞角色顺位补足名额" if choices and remaining
                         else "共舞名额已满或暂无剩余候选")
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
            return select(free or tuple(c for c in cards[-1:] if c.price is None), lambda c: c.index,
                          "优先选择明确免费的改装" if free else "未读到免费报价，核对末栏兜底",
                          excluded="改装收费或报价不明且并非末栏")
        if page in (Page.GARDEN, Page.HACK):
            def rank(card):
                text = card.effect_text
                benefit = next((i for i, word in enumerate(EVENT_PRIORITIES) if word in text),
                               len(EVENT_PRIORITIES) + 1)
                if benefit > len(EVENT_PRIORITIES) and re.search(
                        r"我方(?:小队|全体|前台|后台)[^，。！？]{1,20}(?:提升|提高|增加)\d", text):
                    benefit -= 1
                return _event_risky(text), benefit, card.index
            return select(cards, rank, "先避开风险，再按正向效果优先级和栏位排序")
        if title == "补给阶段":
            excluded = SPECIAL | ({"缇宝"} if combo else set())
            eligible = [c for c in cards if not c.selected and _name(c.title) not in excluded
                        and (c.supply_item or _name(c.title) in order)]
            observed = [c for c in state.cards if c.selected or c.index in state.attempted_indices]
            supplied_items = tuple(item for c in observed for item in c.supply_item.split("、") if item)
            acquired = self._acquired_counts(state.inventory_items, state.worn_gear)
            acquired.update(basic_equipment_counts(supplied_items))
            trace.info.append(_acquired_text(acquired))
            third_plane = state.stage.startswith("3-")
            prefer_snow = third_plane or bool(state.board and (state.board.level or 0) >= 8)
            owned_names = _names(dialog_board.slots) if dialog_board else set()
            owned_names.update(_name(c.title) for c in observed)
            loadouts = _reward_loadouts(state)
            stock = _equipment_totals((*state.inventory_items, *supplied_items), ())
            worn = _equipment_totals((), state.worn_gear)

            if state.refresh_available and not observed and not state.attempted_indices:
                if third_plane:
                    if all(_name(c.title) != "雪衣" for c in eligible):
                        return trace.choose(RefreshDialogAction(), "刷新补给", "三位面候选没有雪衣")
                else:
                    reserve = _emblem_reserve(_emblem_plan(stock, worn, self._reforge_charges))
                    core_room, saws, blades = _core_supply_needs(loadouts, stock, reserve)
                    priorities = ("折叠小刀",) if core_room > saws + blades else ("光能电池",)
                    if all(item not in priorities for c in eligible for item in c.supply_item.split("、")):
                        return trace.choose(RefreshDialogAction(), "刷新补给", f"候选没有 {_items(priorities)}")

            def supply_priorities():
                plan = _emblem_plan(stock, worn, self._reforge_charges)
                if third_plane:
                    return _supply_gear_order(loadouts, stock, plan), (), ()
                gear, first, complete = _early_equipment_order(loadouts, stock, acquired, plan)
                recruits = ()
                if state.stage.startswith("2-") and dialog_board and complete:
                    recruits = tuple(n for n in FOUR_COST_RECRUITS if n not in owned_names and n not in excluded
                                     and not (n == "缇宝" and COMBO_EMBLEM in loadouts.get(CORE, ())))
                return gear, first, recruits

            gear_order, first, recruits = supply_priorities()
            trace.debug.append(f"补给物资顺位={_items(gear_order)}，优先散件={_items(first)}，缺少四费={_items(recruits)}")

            def supply_rank(card: DialogCard) -> tuple:
                name = _name(card.title)
                needed = name in (_star_targets(dialog_board) if dialog_board is not None else STAR_TARGETS)
                needed = needed and (dialog_board is None or _needs_upgrade(dialog_board, name))
                items = card.supply_item.split("、")
                return (not (prefer_snow and name == "雪衣"), min(_index(first, item) for item in items),
                        _index(recruits, name), min(_index(gear_order, item) for item in items),
                        not needed, _index(order, name), min(_index(SUPPLY_ITEMS, item) for item in items),
                        not card.supply_front, card.index)

            remaining = max(0, state.selection_count - len(observed))
            ranked = sorted(eligible, key=supply_rank)
            trace.debug.extend(f"{_dialog_card_text(c)}，补给排序键={supply_rank(c)}" for c in ranked)
            if remaining > 1:
                ranked = []
                while eligible and len(ranked) < remaining:
                    chosen = min(eligible, key=supply_rank)
                    ranked.append(chosen)
                    eligible.remove(chosen)
                    owned_names.add(_name(chosen.title))
                    if chosen.supply_item:
                        items = chosen.supply_item.split("、")
                        acquired.update(basic_equipment_counts(items))
                        stock.update(map(base_equipment_name, items))
                    gear_order, first, recruits = supply_priorities()
            others = [c for c in cards if c not in ranked and not c.selected and _name(c.title) not in excluded]
            trace.debug.extend(f"{_dialog_card_text(c)}，兜底靠中距离={abs(c.index - 960)}" for c in others)
            trace.debug.extend(f"{_dialog_card_text(c)}，排除：SPECIAL拦截" for c in cards if _name(c.title) in SPECIAL)
            choices = [*ranked, *sorted(others, key=lambda c: (abs(c.index - 960), c.index))]
            if not choices or not remaining:
                return picks((), "补给名额已满或没有剩余候选")
            return picks(tuple(choices[:remaining]), "按当前缺失的物资顺位与阵容角色顺位选择补给")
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
            has_combo = combo or COMBO_EMBLEM in _reward_loadouts(state).get(CORE, ())

            def four_cost_rank(card: DialogCard) -> tuple:
                name = _name(card.title)
                if name in FOUR_COST_RECRUITS and not (has_combo and name == "缇宝"):
                    if not dialog_board or not _owned(dialog_board, name):
                        return (0, FOUR_COST_RECRUITS.index(name), card.index)
                    if _needs_upgrade(dialog_board, name):
                        return (1, FOUR_COST_RECRUITS.index(name), card.index)
                return (2, name in SPECIAL, name not in SUSTAINS, card.index)

            return select(cards, four_cost_rank, "终局四费先补缺再追二星，按千冶·刃、昔涟、寒鸦、风堇、缇宝排序")
        if title in RECRUIT_CHOICES or "招募" in title or "聘用" in title:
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
        if title in ITEM_CHOICES or "武装箱" in title or "阿哈" in title:
            acquired = self._acquired_counts(state.inventory_items, state.worn_gear)
            acquired.update(basic_equipment_counts(c.title for c in state.cards
                                                   if c.selected or c.index in state.attempted_indices))
            trace.info.append(_acquired_text(acquired))
            if not cards and state.fallback_point is not None:
                return click(state.fallback_point, "详情上方的奖励", "未读到奖励标题，按详情按钮位置兜底")
            if title in SIMPLE_ITEM_CHOICES:
                stock = _equipment_totals(state.inventory_items, ())
                plan = _emblem_plan(stock, _equipment_totals((), state.worn_gear), self._reforge_charges)
                gear_order, _, _ = _early_equipment_order(_reward_loadouts(state), stock, acquired, plan)
                return select((c for c in cards if not c.selected),
                              lambda c: (_index(gear_order, base_equipment_name(c.title)),
                                         _index(BOX_EQUIPMENT_ORDER, base_equipment_name(c.title)), c.index),
                              "按星徽缺料、主核缺口及本局简易装备获取数选择奖励")
            return select(cards, lambda c: (_index(order, _name(c.title)),
                                           _index(BOX_EQUIPMENT_ORDER, base_equipment_name(c.title)), c.index),
                          "按阵容角色和装备优先级选择奖励")
        if title in ("请选择主角", "选择主角"):
            return select(cards, lambda c: (_index(HALO_FRONT, _name(c.title)), c.index),
                          "优先核心及其他前台成员")
        ranked = []
        for card in cards:
            exclusions: list[str] = []
            score = _investment_score(card.title + card.effect_text, state.board.hp if state.board else None,
                                      exclusions=exclusions)
            key = score, -card.index
            trace.debug.append(f"{_dialog_card_text(card)}，得分={_known(score)}，排序键={key}，"
                               f"排除理由={_items(exclusions)}")
            if score is not None and score > 0:
                ranked.append((*key, card))
        if ranked:
            return picks((max(ranked)[-1],), "正向效果得分最高")
        if state.can_skip:
            return skip("没有读到正向的安全选项")
        return select(tuple(c for c in cards if not _event_risky(c.effect_text)) or cards, lambda c: c.index,
                      "不可跳过兜底，优先选效果文本未命中风险的最靠前选项", excluded="效果命中风险")

    def decide_halo_target(self, state: HaloTargetSnapshot) -> HaloTargetAction:
        trace = self._begin(state.stage, "光环角色")
        board = replace(state.board, lineup=HERTA_LINEUP)
        trace.info.append(f"授予对象候选 {_items(_slot_text(s) for s in (*state.candidates, *state.fallback_unidentified))}")
        options = tuple(s for s in state.candidates if s.unit and _halo_candidate(s) and s.point not in state.excluded)

        def rank(s: Slot) -> tuple:
            return (s.unit.name == board.core, _name(s.unit.name) == "千冶·刃",
                    _halo_output(s), _slot_priority(board, s.unit, s.zone), s.zone == "front", -s.index)

        for slot in state.candidates:
            if slot in options:
                trace.debug.append(f"{_slot_text(slot)}，光环角色排序键={rank(slot)}")
            else:
                trace.debug.append(f"{_slot_text(slot)}，排除：已授予、非可用在场卡位、特殊角色或处于排除清单")
        fallbacks = tuple(s for s in state.fallback_unidentified if s.point not in state.excluded
                          and _halo_candidate(s))
        trace.debug.extend(f"{_slot_text(s)}，{'占位已核对，可兜底' if s in fallbacks else '排除：卡位不可用'}"
                           for s in state.fallback_unidentified)
        if options:
            best = max(options, key=rank)
            core, blade, output, *_ = rank(best)
            reason = ("优先核心" if core else "核心不可用，优先千冶·刃" if blade else
                      "按输出顺位授予" if output else "按可用角色顺位授予")
            return trace.choose(SelectHaloTargetAction(best), _slot_text(best), reason)
        if fallbacks:
            return trace.choose(SelectHaloTargetAction(fallbacks[0]), _slot_text(fallbacks[0]),
                                "未识别到可用角色，使用已核对占位的在场卡位兜底")
        return trace.choose(None, "暂不授予光环", "未核对到尚可授予光环的在场角色")

    def decide_halo_option(self, state: HaloSnapshot) -> HaloOptionAction:
        trace = self._begin(state.stage, "光环词条")
        required = self._required_halo_on_core(state)
        provided = state.candidates or ((state.target,) if state.target else ())
        candidates = tuple(s for s in provided if _halo_candidate(s))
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
        for card in state.options:
            entry = resolve_halo(card.title)
            name = entry.name if entry else card.title
            score = HERTA_HALO_SCORES[name] if entry else 0
            if score < 0:
                trace.debug.append(f"{title(card)}，排除理由=策略禁用（{score} 分）")
                refreshable.append(((False,), card))
                continue

            allowed_names = HERTA_HALO_ROLES.get(name, ())
            plane_ok = not allowed_names or required is None or (allowed_names == (CORE,)) == required
            effect = re.sub(r"\s|[*＊]", "", f"{card.effect_text}。{entry.effect if entry else ''}")
            text = f"{name}。{effect}"
            has_space = _halo_capacity_available(card, state.board, effect)
            can_pay = "炼金术" not in name or state.gold is not None and state.gold >= 20
            output_hazard = any(term in text for term in HALO_OUTPUT_HAZARDS)
            eligible = (s for s in candidates if s.unit and _name(s.unit.name) in allowed_names
                        and not (output_hazard and _halo_output(s)))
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
            trace.debug.append(f"{title(card)} 效果={card.effect_text or '未读到'}，策略评分={score}，"
                               f"对象={_slot_text(target) if target else '无'}，排除理由={_items(exclusions)}")
            if not exclusions:
                ranked.append((score, card, target))
            if card.title:
                refreshable.append(((True, plane_ok, has_space and can_pay, target is not None, score), card))
                if has_space and can_pay and (entry or card.effect_text.strip()):
                    forced_cards.append((card, entry, score, text, output_hazard))

        if ranked:
            score, card, target = max(ranked, key=lambda item: (item[0], -item[1].index))
            return select(card, target, f"可选词条中评分最高（{score} 分），立即停止刷新")

        limit = min(10, state.refresh_limit)
        if state.attempt_round >= limit:
            refresh_block = f"已达刷新上限 {limit}"
        elif state.refresh_remaining == 0:
            refresh_block = "刷新余次为 0"
        elif state.refresh_price is None or state.gold is None or state.refresh_price < 0:
            refresh_block = "刷新报价或光环金币未核对"
        elif state.refresh_price > state.gold:
            refresh_block = "光环金币不足"
        elif refreshable:
            _, card = min(refreshable, key=lambda item: (item[0], item[1].index != state.attempt_round % 2))
            return trace.choose(RefreshHaloAction(card.index), f"刷新 {title(card)}",
                                "两侧均不可选，优先刷新潜力较低的一侧")
        else:
            refresh_block = "没有核对到可刷新的卡标题"
        trace.debug.append(f"本轮停止刷新：{refresh_block}")
        if state.can_skip:
            return trace.choose(SkipHaloAction(), "跳过光环", f"{refresh_block}，没有可选词条")

        fallback = []
        for card, entry, score, text, output_hazard in forced_cards:
            risks = _risk_matches(text, HALO_RISKS, HALO_RISK_PATTERN)
            transfer_risks = any(word in text for word in ("不可脱下", "不可修改", "重选主角光环"))
            difficulty = _halo_difficulty(re.sub(r"\s|[*＊]", "", card.effect_text))
            if entry:
                difficulty = max(difficulty or 0, entry.difficulty_delta)
            benefits = sum(word in text for word in (*HALO_DAMAGE, *HALO_SUPPORT))
            safe = not risks and difficulty is not None and difficulty <= 5 and (entry or benefits)
            tier = (0 if entry and score == 0 and safe else
                    1 if score > 0 and safe and difficulty == 0 and not transfer_risks else 2)
            for target in candidates:
                if target.unit is None:
                    if required is not None or tier != 0:
                        continue
                elif ((required is not None and (_name(target.unit.name) == CORE) != required)
                      or output_hazard and _halo_output(target)):
                    continue
                key = (tier, len(risks), difficulty if difficulty is not None else 99, -score, -benefits, card.index,
                       target.unit is None, target.unit is not None and _name(target.unit.name) == CORE,
                       target.unit is not None and _halo_output(target), target.index)
                fallback.append((key, card, target))
            trace.debug.append(f"{title(card)} 兜底档={tier}，风险={_items(risks)}，敌人难度={_known(difficulty)}")

        if fallback:
            _, card, target = min(fallback, key=lambda item: item[0])
            return select(card, target, f"{refresh_block}且不可跳过，按安全优先级兜底")
        return trace.choose(SkipHaloAction(), "停止点选", f"{refresh_block}且不可跳过，没有允许授予的词条与角色")

    def decide_overflow(self, state: OverflowSnapshot) -> OverflowAction:
        trace = self._begin(state.stage, "备战席溢出")
        board = self._board(state.board, state.worn_gear)
        # 溢出弹窗有时只能读到备战席，成型状态仍由完整棋盘同步。
        if any(s.zone != "bench" for s in board.slots):
            self._sync(board, trace)
        available = replace(board, slots=tuple(
            replace(s, blocked=True) if s.point in state.blocked_points and s.zone == "bench" else s
            for s in board.slots
        ))
        formed = self._formed(board)
        exp = None if state.optional else _exp_action(board, state.experience_cost, state.deferred_ops, formed=formed)
        carriers = _fortune_carriers(state.inventory_items, state.worn_gear)
        sales = disposable_bench(board, formed=formed, overflow=not state.optional, carriers=carriers,
                                 blocked_points=state.blocked_points, failed_moves=state.failed_moves, debug=trace.debug)
        early_sale = _progress(board) in EARLY_SALE_STAGES
        moves = () if early_sale and sales else deployment(
            available, formed=formed, overflow=True, failed_moves=state.failed_moves, debug=trace.debug)
        if not sales and (direct_sale := _field_replacement_sale(
                board, formed, state.blocked_points, state.failed_moves, carriers)):
            sales = (direct_sale,)
        purpose = "预留备战位" if state.optional else "备战席空位不足，需要为待安放角色腾位"
        trace.info.append(f"{purpose}，备战席可用空格 {len(board.empty_bench)}；"
                          f"候选 移位={_plan_text(moves) or '无'}，经验={'可买' if exp else '暂缓'}，"
                          f"可出售={_items(_slot_text(s) for s in sales)}")
        trace.debug.append(f"blocked_points={_items(sorted(state.blocked_points))}，"
                           f"备战席名单 {_roster_text(s for s in available.slots if s.zone == 'bench')}，"
                           f"经验报价={_known(state.experience_cost)}，延后项={_items(sorted(state.deferred_ops))}")
        if moves:
            return trace.choose(OverflowMoveAction(*moves[0]), _plan_text(moves), "空位补阵，直接腾出备战位")
        if exp and not (sales and (early_sale or not board.has_bench_space)):
            return trace.choose(OverflowBuyExpAction(exp.times, exp.probe), "试买经验" if exp.probe else f"购买经验 {exp.times} 次",
                                f"{_exp_reason(board, formed=formed)}，增加人口后再腾位")
        if sales:
            sale = sales[0]
            successor = None if early_sale else _successor(board, _name(sale.unit.name), _names(board.slots))
            return trace.choose(OverflowSellAction(sale, allow_equipped=bool(successor),
                                                   inherit_to=successor),
                                f"出售{_slot_text(sale)}", "为上位成员腾位，优先继承已核实装备" if successor else "卖出最低保留顺位候补")
        reason = "备战席已满，未确认可以安全出售的候补角色"
        return trace.choose(OverflowAbortAction(reason), "中止腾位", reason)




class HertaRunner(StrategyRunner):
    include_large_reward_orbs = True
    expanded_inventory = True
    craft_confirmation_attempts = 1
    strict_deployment_recovery = True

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

    def _read_board(self, frame, *, front_only=False, bench_only=False):
        frame, board = super()._read_board(frame, front_only=front_only, bench_only=bench_only)
        policy = self.autonomous_strategy
        if board is None or policy is None or front_only or bench_only:
            return frame, board
        cores = _owned(board, CORE)
        has_three = any(s.unit.stars == 3 for s in cores)
        if not cores or has_three == policy.core_three_confirmed:
            return frame, board
        fresh = self._observe()
        if fresh.page != frame.page or fresh.stage != board.stage or fresh.capacity != frame.capacity:
            return fresh, None
        verified = any(s.unit.stars == 3 and fresh.slot_occupied(s.point)
                       and fresh.slot_portrait_matches(s.point, frame.slot_mark(s.point))
                       and self._card_stars(fresh, s) == 3 for s in cores)
        if verified:
            policy.core_three_confirmed = True
        else:
            log.warning(f"{board.stage} 大黑塔星级与复核结果不一致，暂停追星、投影与出售副本")
            slots = []
            for slot in board.slots:
                if slot in cores:
                    gear = self.autonomous_worn_gear.get((slot.point, CORE, slot.unit.stars))
                    slot = replace(slot, unit=replace(slot.unit, stars=None))
                    if gear is not None:
                        self._remember_autonomous_worn(slot, gear)
                        key = slot.zone, slot.index
                        if isinstance(identity := self.slot_cache.get(key), SlotIdentity):
                            self.slot_cache[key] = identity._replace(stars=None)
                slots.append(slot)
            board = replace(board, slots=tuple(slots))
            self.last_board = board
        return fresh, board

    def _core_sale_ready(self, frame, slot):
        board = self.last_board
        if (not board or board.stage != frame.stage or not self.autonomous_strategy.core_three_confirmed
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
        return self._force_sell_reserve(frame, slot, excluded_names=NON_CHARACTERS,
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

    def _advance_autonomous_board(self, frame):
        board = self.last_board
        if (board is not None and board.stage == frame.stage and frame.board_advance
                and frame.board_advance.text == "出战" and frame.capacity == (board.used, board.capacity)
                and board.used < board.capacity and _can_fill_population(board)):
            raise CurrencyWarsPageBlocked(frame, f"{board.stage} 阵容仍可补至 {board.capacity} 人，部署未完成，已保留现场")
        if board and board.stage == frame.stage and frame.board_advance and frame.board_advance.text == "出战":
            worn, _ = self._autonomous_loadouts(board, include_bench=True, include_confirmed=True)
            board = self.autonomous_strategy._board(board, worn)
            if _opening_transition(board, self.autonomous_strategy._formed(board)):
                return super()._advance_autonomous_board(frame)
            front = tuple(s for s in board.slots if s.zone == "front")
            missing = set(_required_front(board)) - _names(front)
            if missing or _owned(board, CORE) and not any(
                    s.index == 0 and s.unit and _name(s.unit.name) == CORE for s in front):
                log.warning(f"{board.stage} 出战前站位未达标，前台缺少{_items(sorted(missing))}，"
                            f"实际前台{_items(_slot_text(s) for s in _identified(front))}，"
                            f"备战空位{len(board.empty_bench)}，失败调位{self._autonomous_move_failures(board)}")
        return super()._advance_autonomous_board(frame)

    def _play_step(self, frame):
        if self._consumable_reward is not None and not self._consumable_reward.matches(frame):
            self._consumable_reward = None
        if self.autonomous_strategy is not None:
            page = frame.page
            if page in AUTONOMOUS_DIALOGS or page in (Page.BOARD, Page.BENCH_FULL, Page.HALO):
                self.tea_menu_fallback = None
            if page == Page.BOARD:
                return self._run_autonomous_prepare(frame)
            if page == Page.BENCH_FULL:
                return self._run_autonomous_overflow(frame)
            if page == Page.HALO:
                return self._run_autonomous_halo(frame)
            if page == Page.CHOICE:
                return super()._play_step(frame)
            if page in AUTONOMOUS_DIALOGS:
                return self._run_autonomous_dialog(frame)
        return super()._play_step(frame)


RUNNER = HertaRunner
AUTONOMOUS_STRATEGY = HertaAutonomousStrategy
