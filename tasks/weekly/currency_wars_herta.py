"""连击大黑塔的独立备战、商店、装备和事件决策。"""

from collections import Counter
from dataclasses import replace
from functools import lru_cache
import re
from typing import TypeVar

from tasks.weekly.currency_wars_driver import (
    BACK_LEAD, BASIC, INTEREST_CAP, NON_COMBAT_ADVANCE, S2_EMPLOYEE_ALIASES, S2_RECIPES, SPECIAL,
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
    basic_equipment_counts,
)


HIGH_HERTA = "s2_herta_high"
CORE = "大黑塔"
OPENING_FRONT = (CORE, BACK_LEAD, "花火", "知更鸟", "星期日")
OPENING_BACK = ("白露", "瓦尔特", "赛飞儿")
FINAL_FRONT = (CORE, "花火", "知更鸟", "雪衣")
FINAL_BACK = (BACK_LEAD, "千冶·刃", "缇宝", "白露", "寒鸦", "星期日")
STAR_TARGETS = {name: 3 if name == CORE else 2 for name in (*FINAL_FRONT, *FINAL_BACK)}
EIGHT_TARGETS = frozenset(STAR_TARGETS) - {"雪衣", "缇宝"}
MID_FRONT = (*FINAL_FRONT[:3], "星期日")
MID_BACK = tuple(name for name in FINAL_BACK if name != "星期日")
BOSS_BACK = (BACK_LEAD, "白露")
BOSS_MEMBERS = frozenset((*MID_FRONT, *BOSS_BACK))
OPENING_INTEREST = 10
MIDGAME_REFRESH_LIMIT = 2
HERTA_COSTS = {
    CORE: 2, "花火": 2, "知更鸟": 2, BACK_LEAD: 1, "星期日": 2, "白露": 2, "寒鸦": 4,
    "昔涟": 4, "风堇": 4, "缇宝": 4, "千冶·刃": 4, "雪衣": 5, "瓦尔特": 1,
}
DOT = frozenset(("黑天鹅", "桂乃芬", "娜塔莎", "海瑟音", "椒丘", "希露瓦", "卡芙卡"))
FLEET = frozenset(("桂乃芬", "灵砂", "云璃", "椒丘", "飞霄", "寒鸦", "雪衣"))
EXPRESS = frozenset(("瓦尔特", "三月七", "星期日", "开拓者", "姬子", "丹恒·饮月"))
SUSTAIN_ORDER = ("白露", "风堇")
SUSTAINS = frozenset((*SUSTAIN_ORDER, "灵砂", "真珠", "娜塔莎", "罗刹", "符玄", "藿藿", "砂金"))
AOE_ORDER = (CORE, "千冶·刃", "瓦尔特", "赛飞儿", "翡翠")
AOE = frozenset(AOE_ORDER)
COMBO_ORDER = ("寒鸦", BACK_LEAD, "白露", "星期日")
COMBO = frozenset((*COMBO_ORDER, "那刻夏", "镜流", "阿格莱雅"))
TRANSITION = DOT | FLEET | EXPRESS | SUSTAINS
# 入画奇航羁绊图鉴的分级人数，按策略已知成员和当前人口计算可达档位。
TRANSITION_BONDS = ((DOT, (3, 5, 7, 9)), (FLEET, (2, 4, 6, 9)), (EXPRESS, (2, 4, 6, 8, 10)))
LINEUP_CANDIDATES = STAR_TARGETS.keys() | AOE | COMBO
ROLE_GOALS = ((SUSTAINS, SUSTAIN_ORDER, 1), (AOE, AOE_ORDER, 2), (COMBO, COMBO_ORDER, 2))
OPENING_ROLE_GOALS = ((SUSTAINS, (*SUSTAIN_ORDER, "灵砂"), 1), *ROLE_GOALS[1:])
OUTPUTS = AOE | {"那刻夏", "波提欧", "火花", "流萤", "希露瓦", "飞霄", "黑天鹅", "卡芙卡", "云璃"}
HERTA_LINEUP = Lineup(
    (CORE,), FINAL_FRONT, FINAL_BACK, tuple(STAR_TARGETS.items()), frozenset(),
    dot=DOT, dancers=(CORE, "花火", "知更鸟", "星期日"),
    guide_front=frozenset((BACK_LEAD,)), dragon_bond="连击",
)
DIALOG_PREFERENCES = tuple(dict.fromkeys(
    (CORE, "花火", "知更鸟", BACK_LEAD, "白露", "星期日", *FINAL_FRONT, *FINAL_BACK)
))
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


def _roster_text(slots) -> str:
    return _items(
        f"{_slot_text(s)}（{_known(s.unit.stars)}★，装备 {_known(s.unit.equipment)}，"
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
    return not formed and plane == 1 and 0 < node < _opening_nodes(board)[0]


def _formation_window(board: Board) -> bool:
    plane, node = _progress(board)
    start, boss = _opening_nodes(board)
    return plane == 1 and start <= node <= boss


def _identified(slots: tuple[Slot, ...]) -> tuple[Slot, ...]:
    return tuple(s for s in slots if s.occupied and not s.blocked and s.unit is not None)


def _names(slots: tuple[Slot, ...]) -> set[str]:
    return {_name(s.unit.name) for s in _identified(slots)}


def _owned(board: Board, name: str) -> tuple[Slot, ...]:
    return tuple(s for s in _identified(board.slots) if _name(s.unit.name) == name)


def _needs_upgrade(board: Board, name: str) -> bool:
    return all((s.unit.stars or 0) < STAR_TARGETS[name] for s in _owned(board, name))


def _boss_team_ready(board: Board) -> bool:
    return not _boss_missing(board)


def _boss_missing(board: Board) -> tuple[str, ...]:
    front = tuple(s for s in _identified(board.field) if s.zone == "front")
    back = _names(tuple(s for s in board.field if s.zone == "back"))
    missing = [] if any(_name(s.unit.name) == CORE and (s.unit.stars or 0) >= 2 for s in front) else ["前台2★大黑塔"]
    return (*missing, *(f"前台{name}" for name in MID_FRONT[1:] if name not in _names(front)),
            *(f"后台{name}" for name in BOSS_BACK if name not in back))


def _required_front(board: Board) -> tuple[str, ...]:
    if (board.level or board.capacity) >= 10 and _owned(board, "雪衣"):
        return FINAL_FRONT
    return MID_FRONT


def _front_ready(board: Board) -> bool:
    seats = tuple(s for s in board.slots if s.zone == "front" and not s.blocked)
    names = _names(seats)
    return set(_required_front(board)) <= names and len(_identified(seats)) == len(seats)


def _can_use_zone(unit: Unit, zone: Zone) -> bool:
    name = _name(unit.name)
    if zone == "front":
        return unit.front or name in HERTA_LINEUP.guide_front
    return zone == "back" and unit.back and name != CORE


def _can_move(board: Board, source: Slot, target: Slot, *, same_name_upgrade=False, lead_handoff=False) -> bool:
    if (not source.occupied or source.blocked or source.unit is None or _name(source.unit.name) in SPECIAL
            or target.occupied or target.blocked or source.point == target.point):
        return False
    if target.zone == "bench":
        return (source.zone != "bench"
                and (same_name_upgrade or _name(source.unit.name) != CORE and not source.unit.has_halo))
    if (_name(source.unit.name) == BACK_LEAD and target.zone == "back" and source.zone != "back"
            and (target.index != 0 or not (_front_ready(board) or lead_handoff))):
        return False
    if source.zone != target.zone and not _can_use_zone(source.unit, target.zone):
        return False
    if source.zone == "bench" and (
            _name(source.unit.name) == "缇宝" and board.capacity <= 8
            or _name(source.unit.name) == "雪衣" and (board.level or board.capacity) < 10):
        return False
    return source.zone != "bench" or (
        board.used < board.capacity and _name(source.unit.name) not in _names(board.field)
    )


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
    formation_node, boss = _opening_nodes(before)
    progress = _progress(before)
    if progress >= (1, formation_node) and (old & BOSS_MEMBERS) - new:
        return False
    if BACK_LEAD in old - new and any(s.zone == "front" and _name(s.unit.name) == BACK_LEAD
                                     for s in _identified(before.field)):
        return False
    # A full first-boss lineup has only one AoE member. Let the exact six replace temporary role fillers.
    adds_boss_member = progress >= (1, boss) and BOSS_MEMBERS <= new and not BOSS_MEMBERS <= old
    if formed and len(old & COMBO) >= 4 and len(new & COMBO) < 4:
        return False
    for members, order, goal in ROLE_GOALS:
        if adds_boss_member and members == AOE:
            continue
        if not formed and members != SUSTAINS and not _formation_window(before):
            continue
        if len(new & members) < min(goal, len(old & members)):
            return False
        if (formed or members == SUSTAINS) and _role_value(new, members, order, goal) < _role_value(old, members, order, goal):
            return False
    return True


def _preferred_rows(board: Board) -> tuple[tuple[str, ...], tuple[str, ...]]:
    level = board.level or board.capacity
    front = _required_front(board)
    back = FINAL_BACK if front == FINAL_FRONT else MID_BACK
    back = tuple(name for name in back if board.capacity > 8 or name != "缇宝")
    if _front_ready(board):
        return front, back
    back = tuple(name for name in back if name != BACK_LEAD)
    waiting_front = (CORE, BACK_LEAD, *front[1:]) if front == FINAL_FRONT else OPENING_FRONT
    return waiting_front, (*OPENING_BACK, *back) if level <= 6 else back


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
    tiers, progress = [], []
    for count, (members, thresholds) in zip(counts, TRANSITION_BONDS):
        limit = min(capacity, len(members))
        ceiling = max((threshold for threshold in thresholds if threshold <= limit), default=limit)
        progress.append(min(count, ceiling))
        tiers.append(sum(threshold <= progress[-1] for threshold in thresholds))
    active = tuple(tier > 0 for tier in tiers)
    return sum(active), active, sum(tiers), tuple(tiers), (sum(progress), tuple(progress))


def _transition_value(names: set[str], capacity: int) -> tuple:
    return _transition_score(tuple(len(names & members) for members, _ in TRANSITION_BONDS), capacity)


def _transition_roster_value(board: Board, names: set[str]) -> tuple:
    # 按人口合并等价的羁绊计数状态，同一个跨标签角色只占一个位置。
    field = _names(board.field)
    fixed = names & {CORE, "花火"}
    fixed.update(_name(s.unit.name) for s in _identified(board.field) if s.unit.has_halo or s.unit.equipment != 0)
    if _formation_window(board):
        for members, _, goal in ROLE_GOALS[1:]:
            if len(field & members) <= goal:
                fixed.update(field & members)
    optional = (names & TRANSITION) - fixed - (SPECIAL - field)
    if (board.level or board.capacity) < 10:
        optional -= {"雪衣"} - field
    capacity = board.capacity
    unknown_seats = max(0, board.used - len(_identified(board.field)))
    counts = tuple(len(fixed & members) for members, _ in TRANSITION_BONDS)
    sustain = _role_value(fixed, SUSTAINS, SUSTAIN_ORDER, 1)
    states = {(unknown_seats + len(fixed), counts, sustain)}
    for name in optional:
        tags = tuple(name in members for members, _ in TRANSITION_BONDS)
        rank = _role_rank(SUSTAIN_ORDER, name) if name in SUSTAINS else 0
        states |= {(used + 1, tuple(count + tag for count, tag in zip(counts, tags)), max(sustain, rank))
                   for used, counts, sustain in states if used < capacity}
    required_sustain = _role_value(field, SUSTAINS, SUSTAIN_ORDER, 1)
    sustainable = [counts for _, counts, sustain in states if sustain >= required_sustain and sustain > 0]
    eligible = sustainable or [counts for _, counts, _ in states]
    *activation, progress = max(_transition_score(counts, capacity) for counts in eligible)
    # 尚未上齐的高顺位羁绊可以继续攒首档拼图，即使当前最优阵容暂时上不了这些卡。
    active = _transition_value(field, capacity)[1]
    first_active = next((index for index, enabled in enumerate(active) if enabled), len(active))
    first_tier_progress = tuple(
        min(thresholds[0], max(counts[index] for counts in eligible))
        for index, (_, thresholds) in enumerate(TRANSITION_BONDS[:first_active])
    )
    return *activation, (*progress, first_tier_progress)


def _opening_bond_triggers(names: set[str]) -> tuple[bool, bool]:
    return len(names & DOT) >= 3, len(names & FLEET) >= 2 and len(names & EXPRESS) >= 2


def _field_value(board: Board, formed: bool, searching_opening: bool) -> tuple:
    field = _identified(board.field)
    names = _names(field)
    fronts = {_name(s.unit.name) for s in field if s.zone == "front"}
    backs = names - fronts
    coverage = sum(min(goal, len(names & members)) for members, _, goal in ROLE_GOALS[1:])
    opening_transition = _opening_transition(board, formed)
    *activation, progress = _transition_value(set() if formed else names, board.capacity)
    opening_trigger = searching_opening and (formed or any(_opening_bond_triggers(names)))
    final_members = len(names & STAR_TARGETS.keys())
    level = board.level or 0
    front_order, back_order = _preferred_rows(board)
    preferred_count = len(names.intersection((*front_order, *back_order)))
    preferred_seats = len(fronts.intersection(front_order)), len(backs.intersection(back_order))
    back_lead_first = back_order[0] == BACK_LEAD and any(
        s.zone == "back" and s.index == 0 and _name(s.unit.name) == BACK_LEAD for s in field
    )
    tibao_stowed = level >= 8 and board.capacity <= 8 and "缇宝" not in names
    role_goals = ROLE_GOALS if formed else OPENING_ROLE_GOALS
    first = next((s for s in board.slots if s.zone == "front" and s.index == 0 and not s.blocked), None)
    formation_node, boss = _opening_nodes(board)
    progress = _progress(board)
    front_ready = _front_ready(board)
    return (
        bool(board.front_count), bool(names & SUSTAINS), CORE in fronts,
        bool(first and first.occupied and first.unit and _name(first.unit.name) == CORE),
        front_ready or BACK_LEAD in fronts,
        len(fronts.intersection(_required_front(board))) if progress >= (1, formation_node) else 0,
        len(names & BOSS_MEMBERS) if progress == (1, boss) else 0,
        0 if opening_transition else coverage, "花火" in names, tibao_stowed,
        *activation, opening_trigger,
        final_members if not formed else 0, progress if opening_transition else 0, board.used, coverage,
        preferred_count if level >= 8 else 0, final_members if level >= 9 else 0,
        tuple(_role_value(names, members, order, goal) for members, order, goal in role_goals),
        preferred_seats, final_members if formed else 0, back_lead_first,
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
    if first.unit.equipment == 0 and not first.unit.has_halo:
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
    return None


def deployment(board: Board, *, formed: bool, searching_opening=False, overflow=False,
               failed_moves: frozenset[tuple[Point, Point]] = frozenset(),
               debug: list[str] | None = None) -> tuple[Move, ...]:
    field = _identified(board.field)
    bench = tuple(s for s in _identified(board.slots) if s.zone == "bench")
    vacancies = tuple(s for s in board.slots if s.zone != "bench" and not s.occupied and not s.blocked)
    first = next((s for s in board.slots if s.zone == "front" and s.index == 0 and not s.blocked), None)
    current = _field_value(board, formed, searching_opening)
    best, best_value, best_board = (), current, board
    transition_swaps = []
    prepare_transition = _opening_transition(board, formed) and not overflow and len(bench) >= 2
    if debug is not None:
        debug.append(f"部署基准={current}，空位={_items(map(_seat, vacancies))}，"
                     f"failed_moves={_items(sorted(failed_moves))}")

    def consider(result: Board, plan: tuple[Move, ...], followup: tuple[Move, ...] = ()) -> bool:
        nonlocal best, best_value, best_board
        evaluated = (*plan, *followup)
        if any((a.point, b.point) in failed_moves for a, b in evaluated):
            if debug is not None:
                debug.append(f"部署 {_plan_text(evaluated)}，被 failed_moves 排除")
            return False
        if not _preserves_field(board, result, formed):
            if debug is not None:
                debug.append(f"部署 {_plan_text(evaluated)}，未保住前台或在场羁绊底线")
            return False
        value = _field_value(result, formed, searching_opening)
        if debug is not None:
            debug.append(f"部署 {_plan_text(evaluated)}{'（含下轮补阵）' if followup else ''}，评分={value}，"
                         f"{'当前最优' if value > best_value else '未超过当前最优'}")
        if value > best_value:
            best, best_value, best_board = plan, value, result
        return True

    if first and first.occupied and not overflow:
        cores = tuple(s for s in (*field, *bench) if _name(s.unit.name) == CORE)
        if cores and (swap := _front_one_swap(board, first, cores, vacancies, formed, failed_moves)):
            result, plan = swap
            consider(result, plan)
            if debug is not None:
                debug.append(f"部署结果 {_plan_text(plan)}，大黑塔锁定前台1号位")
            return plan

    for source in bench if overflow else (*bench, *field):
        for target in vacancies:
            if (source.zone != target.zone or target == first and _name(source.unit.name) == CORE
                    or target.zone == "back" and target.index == 0 and _name(source.unit.name) == BACK_LEAD) and _can_move(
                    board, source, target):
                consider(_after_move(board, source, target), ((source, target),))
    front_order = _required_front(board)
    if not overflow:
        lead = next((s for s in (*field, *bench) if _name(s.unit.name) == BACK_LEAD), None)
        back_one = next((s for s in board.slots if s.zone == "back" and s.index == 0 and not s.blocked), None)
        if lead and back_one and lead.point != back_one.point:
            for result, moves, followup in _lead_plans(board, lead, back_one, front_order):
                consider(result, moves, followup)
    if overflow or not board.has_bench_space:
        if debug is not None:
            debug.append(f"部署结果 {_plan_text(best) or '保持原阵'}，本轮只评估直接移位")
        return best

    spare = board.empty_bench[0]
    for victim in field:
        if (upgrade := _stronger_copy(board, victim)) and upgrade.unit.name == victim.unit.name and _can_move(
                board, victim, spare, same_name_upgrade=True):
            withdrawn = _after_move(board, victim, spare)
            destination = _empty(victim)
            if _can_move(withdrawn, upgrade, destination):
                consider(_after_move(withdrawn, upgrade, destination), ((victim, spare), (upgrade, destination)))
        name = _name(victim.unit.name)
        stow_tibao = (board.capacity <= 8 and (board.level or 0) >= 8 and name == "缇宝"
                      and victim.unit.equipment is not None)
        snow_lineup = (board.level or board.capacity) >= 10 and "雪衣" in _names(board.slots)
        move_geared_for_snow = (snow_lineup and victim.unit.equipment is not None
                                and (name == "雪衣" and victim.zone == "back"
                                     or name not in STAR_TARGETS and victim.zone == "back"
                                     and any(_name(s.unit.name) == "雪衣" for s in bench)))
        if (victim.unit.equipment != 0 and not (stow_tibao or move_geared_for_snow)
                or not _can_move(board, victim, spare)):
            continue
        withdrawn = _after_move(board, victim, spare)
        if stow_tibao:
            consider(withdrawn, ((victim, spare),))
        vacancy = _empty(victim)
        back_to_front = tuple(s for s in field if s.zone == "back"
                              and _name(s.unit.name) in (*front_order, BACK_LEAD)) if victim.zone == "front" else ()
        for incoming in (*bench, *back_to_front) if not victim.unit.equipment or stow_tibao else ():
            for target in (vacancy, *vacancies):
                if _can_move(withdrawn, incoming, target):
                    result = _after_move(withdrawn, incoming, target)
                    plan = (victim, spare), (incoming, target)
                    if consider(result, plan) and prepare_transition:
                        transition_swaps.append((result, plan))
        # 后排没有空位时，先安全撤下后排冗余，再把前排角色移到刚腾出的格。
        # 第三步是下一次读盘后的独立部署。回退在任何时候只跟踪这一组两步。
        if victim.zone == "back":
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
                    if victim.unit.equipment and not stow_tibao and _name(incoming.unit.name) != "雪衣":
                        continue
                    if (incoming.point, destination.point) in failed_moves:
                        if debug is not None:
                            debug.append(f"后续部署 {_plan_text(((incoming, destination),))}，被 failed_moves 排除")
                    elif _can_move(positioned, incoming, destination):
                        consider(_after_move(positioned, incoming, destination), ((victim, spare), (shifted, vacancy)),
                                 ((incoming, destination),))
    if transition_swaps:
        known_best = _transition_value(_names(best_board.field), board.capacity)[:-1]
        possible = _transition_roster_value(board, _names(board.slots))[:-1]
        if possible > known_best:
            _prepare_transition_swaps(board, transition_swaps, known_best, failed_moves, consider)
    if debug is not None:
        debug.append(f"部署结果 {_plan_text(best) or '保持原阵'}")
    return best


def _lead_plans(board: Board, lead: Slot, back_one: Slot, front_order: tuple[str, ...]):
    front = tuple(s for s in board.slots if s.zone == "front" and not s.blocked)
    other_names = _names(tuple(s for s in front if s != lead))
    missing = set(front_order) - other_names
    ready = _front_ready(board)
    handing_off = (lead.zone == "front" and len(missing) == 1 and len(_identified(front)) == len(front))
    if not (ready or handing_off):
        return
    ready_boards = [(board, ())]
    if handing_off and board.used == board.capacity and board.empty_bench:
        spare = board.empty_bench[0]
        for filler in _identified(board.field):
            if (filler.zone == "back" and _name(filler.unit.name) not in STAR_TARGETS
                    and filler.unit.equipment == 0 and _can_move(board, filler, spare)):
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


def _prepare_transition_swaps(board: Board, swaps: list[tuple[Board, tuple[Move, ...]]],
                              known_best: tuple, failed_moves: frozenset[tuple[Point, Point]], consider) -> None:
    # 最多预估再换一名。每组仍单独交给驱动核对，第二组下轮从实际棋盘重新规划。
    original = _transition_value(_names(board.field), board.capacity)[3]
    for intermediate, plan in swaps:
        parked, first_incoming = plan[0][1], plan[1][0]
        intermediate_tiers = _transition_value(_names(intermediate.field), board.capacity)[3]
        lost = next((i for i, (old, new) in enumerate(zip(original, intermediate_tiers)) if new < old), None)
        if lost == 0:
            continue
        spare = intermediate.empty_bench[0]
        reserves = [s for s in _identified(intermediate.slots) if s.zone == "bench" and s.point != parked.point]
        vacancies = [s for s in intermediate.slots if s.zone != "bench" and not s.occupied and not s.blocked]
        for victim in _identified(intermediate.field):
            if (victim.unit == first_incoming.unit or victim.unit.equipment != 0
                    or not _can_move(intermediate, victim, spare) or (victim.point, spare.point) in failed_moves):
                continue
            withdrawn = _after_move(intermediate, victim, spare)
            for incoming in reserves:
                for target in (_empty(victim), *vacancies):
                    if (incoming.point, target.point) in failed_moves:
                        continue
                    if not _can_move(withdrawn, incoming, target):
                        continue
                    result = _after_move(withdrawn, incoming, target)
                    *activation, _ = _transition_value(_names(result.field), board.capacity)
                    if tuple(activation) <= known_best or not _preserves_field(intermediate, result, formed=False):
                        continue
                    if lost is not None and not any(activation[3][i] > original[i] for i in range(lost)):
                        continue
                    consider(result, plan, ((victim, spare), (incoming, target)))


def _exp_reserve(board: Board, *, formed: bool = False) -> int | None:
    level = board.level
    if level is None:
        return None
    plane, node = _progress(board)
    formation_node, first_boss = _opening_nodes(board)
    if plane == 1:
        if node == 1:
            return 0 if level < 4 else None
        if node == 2:
            return 0 if level < 5 else None
        return 0 if level < 6 and (node == first_boss or formed and formation_node <= node < first_boss) else None
    if plane >= 2 and level < 6:
        return 0
    if plane >= 2 and level in (6, 7, 8, 9):
        return INTEREST_CAP
    return None


def _exp_action(board: Board, price: int | None, deferred: frozenset[str], *,
                formed: bool = False) -> BuyExpAction | None:
    reserve = _exp_reserve(board, formed=formed)
    if "经验" in deferred or reserve is None or price is None or price <= 0 or board.gold is None:
        return None
    purchases = board.purchases_to_level
    if _final(board) and board.level in (8, 9):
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
    return (_exp_reserve(board, formed=formed) == 0 or _final(board) and board.level in (8, 9))


def _exp_reason(board: Board, *, formed: bool = False) -> str:
    if board.stage == "1-1" and (board.level or 0) < 4:
        return "1-1 升4级"
    if board.stage == "1-2" and (board.level or 0) < 5:
        return "1-2 补升4级" if (board.level or 0) < 4 else "1-2 再购经验升5级"
    if _progress(board) == (1, _opening_nodes(board)[1]):
        return f"{board.stage} 首领前先升6级"
    if _formation_window(board) and formed and (board.level or 0) < 6:
        return f"{board.stage} 成型后尽早升6级，优先买经验，再处理商店"
    if _final(board) and board.level in (8, 9):
        return f"{board.stage} 终局冲{board.level + 1}级"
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
    saving_population = plane >= 2 and level < 10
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
        core_below_two = name == CORE and not any((s.unit.stars or 0) >= 2 for s in _owned(board, CORE))
        if name in STAR_TARGETS and (opening_formation or first_boss or saving_population):
            if first_boss and name not in BOSS_MEMBERS:
                record(offer, "首领前预算留给六人阵")
                continue
            if (name in names and not core_below_two and not (opening_formation and name == CORE)
                    or saving_population and (name == "缇宝" and level < 9 or name == "雪衣" and level < 10)):
                record(offer, "已有成员或尚未达到上阵等级，优先留钱升本")
                continue
            if (saving_population and name not in BOSS_MEMBERS and not _final(board)
                    and board.gold - offer.cost < INTEREST_CAP):
                record(offer, f"购卡后不足{INTEREST_CAP}金，先保利息升本")
                continue
        merges = _can_merge(board, offer)
        if require_space and not board.has_bench_space and not merges:
            record(offer, "备战满且不合成")
            continue
        if name in STAR_TARGETS:
            if not _needs_upgrade(board, name):
                record(offer, f"{'核心' if name == CORE else '最终成员'}已{STAR_TARGETS[name]}★")
                continue
            target_stars = 2 if name == CORE and (first_boss or saving_population) else STAR_TARGETS[name]
            reason = f"规则9:{name}{target_stars}★前必买"
            priority = (3 if name == CORE else 2, merges, name not in names, _role_gain(name, names, formed=formed),
                        offer.stars, -offer.cost)
        else:
            role_gain = _role_gain(name, names, formed=formed)
            helps_role = role_gain > 0
            next_transition = transition
            if opening_transition and name in TRANSITION and name not in names:
                next_transition = _transition_roster_value(board, names | {name})
            needs_sustain = name in SUSTAINS and not names & SUSTAINS
            needs_opening_role = opening_formation and (name in AOE and len((names & AOE) | {CORE}) < 2
                                                        or name in COMBO and len(names & COMBO) < 2)
            if ((first_boss or saving_population or opening_formation)
                    and not (needs_sustain or needs_opening_role)):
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
            if (_formation_window(board) and CORE not in names and len(board.empty_bench) == 1
                    and board.gold >= HERTA_COSTS[CORE] and not merges):
                # A missing first sustain can justify the last slot while the team is still unprotected.
                if name not in SUSTAINS or names & SUSTAINS:
                    record(offer, "最后一个备战位留给首张大黑塔")
                    continue
            if helps_role:
                reason = "补羁绊或提高同羁绊顺位"
            else:
                reason = "开局过渡补员"
            if opening_transition:
                cross_tags = sum(name in members for members in (DOT, FLEET, EXPRESS, SUSTAINS, AOE, COMBO))
                tier_gain = next_transition[2] - transition[2]
                progress_gain = next_transition[-1][0] - transition[-1][0]
                reason += f"，过渡羁绊新增档位 {tier_gain:+d}、凑数进度 {progress_gain:+d}、标签 {cross_tags} 项"
                first_sustain = name in SUSTAINS and not names & SUSTAINS
                priority = (1, first_sustain, next_transition, helps_role, cross_tags, -offer.cost)
            else:
                priority = (1, role_gain, -offer.cost)
        record(offer, f"{reason}，可直接合成" if merges else reason, (priority, -offer.column))
        ranked.append((priority, -offer.column, offer))
    return max(ranked, key=lambda entry: entry[:2])[-1] if ranked else None


def _late_search(board: Board, names: set[str]) -> tuple[set[str], int] | None:
    level = board.level or 0
    if _progress(board)[0] < 2:
        return None
    if level == 8:
        return (set(EIGHT_TARGETS) - names if _progress(board)[0] == 2 else set()), INTEREST_CAP
    if level >= 10:
        if "雪衣" not in names:
            return {"雪衣"}, 0
        return {name for name in STAR_TARGETS if _needs_upgrade(board, name)}, 0 if _final(board) else INTEREST_CAP
    return None


def _search_targets(board: Board, formed: bool, opening_done: bool, *,
                    experience_first: bool = False, experience_price: int | None = 4) -> tuple[set[str], int]:
    if board.stage in NO_REFRESH_STAGES:
        return set(), 0
    names = _names(board.slots)
    plane, node = _progress(board)
    formation_node, first_boss = _opening_nodes(board)
    if plane == 1:
        if 3 <= node < formation_node and not (formed or opening_done):
            return (TRANSITION | LINEUP_CANDIDATES) - names - SPECIAL, OPENING_INTEREST
        if formation_node <= node < first_boss and not formed:
            targets = {CORE, "花火"} - names
            if len((names & AOE) | {CORE}) < 2:
                targets.update(AOE - names)
            if len(names & COMBO) < 2:
                targets.update(COMBO - names)
            reserve = board.purchases_to_level * (experience_price or 4) if 0 < (board.level or 0) < 6 else 0
            return targets, OPENING_INTEREST + reserve
        if node == first_boss and not experience_first and not _boss_team_ready(board):
            targets = set(BOSS_MEMBERS) - names
            if not any((s.unit.stars or 0) >= 2 for s in _owned(board, CORE)):
                targets.add(CORE)
            # If every required copy is already owned, the remaining work is deployment.
            return targets, OPENING_INTEREST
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
        costs = [HERTA_COSTS.get(name, 1) for name in targets]
    reserve = min(costs)
    return price + interest + reserve, f"刷新 {price} 金、利息保留 {interest} 金、买卡预留 {reserve} 金"


def _can_refresh(board: Board, price: int | None, formed: bool, opening_done: bool, *, require_space=True,
                 experience_price: int | None = 4, refreshes=0) -> bool:
    if board.gold is None or price is None or price < 0:
        return False
    if _progress(board)[0] >= 2 and board.level == 8 and (refreshes >= MIDGAME_REFRESH_LIMIT or _final(board)):
        return False
    targets, interest = _search_targets(board, formed, opening_done, experience_price=experience_price)
    minimum, _ = _refresh_budget(board, price, targets, interest, require_space=require_space)
    return minimum is not None and board.gold >= minimum


def _role_reserve_can_deploy(board: Board, slot: Slot, formed: bool, sale: Slot,
                             failed_moves: frozenset[tuple[Point, Point]]) -> bool:
    replaceable = tuple(s for s in _identified(board.field) if s.unit.equipment == 0 and not s.unit.has_halo
                        and _name(s.unit.name) not in STAR_TARGETS.keys() | SPECIAL)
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
    if not formed and name in DOT | FLEET | EXPRESS:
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
                     debug: list[str] | None = None) -> tuple[Slot, ...]:
    candidates = []
    names = _names(board.slots)
    transition = () if formed else _transition_roster_value(board, names)

    def sale_rank(slot: Slot) -> tuple:
        return (_name(slot.unit.name) in LINEUP_CANDIDATES, slot.unit.stars,
                _slot_priority(board, slot.unit, "back"), slot.index)

    for slot in board.slots:
        if slot.zone != "bench" or not slot.occupied:
            continue
        unit = slot.unit
        name = _name(unit.name) if unit else ""
        if slot.point in blocked_points:
            reason = "被 blocked_points 排除，界面未确认可安全出售或已有操作失败"
        elif slot.blocked or unit is None:
            reason = "保留，卡位锁定或角色未识别"
        elif name in SPECIAL or name == "砂金·戏浪":
            reason = "保留，特殊角色"
        elif unit.has_halo:
            reason = "保留，光环保护"
        elif unit.equipment:
            reason = "保留，装备保护"
        elif unit.equipment is None or unit.stars not in (1, 2, 3):
            reason = "保留，星级或装备数量未核对"
        elif name in STAR_TARGETS:
            if any(s.point != slot.point and (s.unit.stars or 0) >= max(STAR_TARGETS[name], unit.stars)
                   for s in _owned(board, name)):
                reason = "可卖，已另有达到目标星级的同星或高星成员"
                candidates.append(slot)
            else:
                reason = f"保留，尚无另一张达到目标星级 {STAR_TARGETS[name]}★ 且可替代的同名成员"
        elif cover := _bench_cover_reason(board, slot, formed, names, transition,
                                          overflow=overflow, failed_moves=failed_moves):
            reason = f"可卖，{cover}"
            candidates.append(slot)
        else:
            reason = "保留，承担在场羁绊缺口底线或仍有过渡用途"
        if debug is not None:
            key = f"，出售排序键={sale_rank(slot)}" if slot in candidates else ""
            debug.append(f"出售评估 {_slot_text(slot)}，{reason}{key}")
    return tuple(sorted(candidates, key=sale_rank))


# 同一散件的顺位由各自的合成链决定。全局顺位用于挑选现成装备及可同时合成的配方。
CORE_GEAR = ("高周波电锯", "碎星斩舰刀")
GEAR_ORDER = (
    (CORE, CORE_GEAR[0]), (CORE, CORE_GEAR[1]), (BACK_LEAD, "电磁弹射器"),
    ("知更鸟", "永动机"), ("花火", "蓄能帆"), ("花火", "闪光手榴弹"),
    ("白露", "痛觉阻断芯片"), ("白露", "生命之环"), ("白露", "很硬的甲"),
    ("寒鸦", "星航履"), ("千冶·刃", "追逐星辰"), ("花火", "星航履"), ("星期日", "胜利之旗"),
)
EQUIPMENT_TARGETS = frozenset(name for name, _ in GEAR_ORDER)
REQUIRED_GEAR = {"花火": "蓄能帆", "白露": "痛觉阻断芯片", "知更鸟": "永动机", BACK_LEAD: "电磁弹射器"}
GEAR_RECIPES = {item: parts for parts, item in S2_RECIPES.items() if any(item == product for _, product in GEAR_ORDER)}
MATERIAL_CHAINS = {
    material: tuple(target for target in GEAR_ORDER if material in GEAR_RECIPES[target[1]])
    for material in dict.fromkeys(part for parts in GEAR_RECIPES.values() for part in parts)
}
BASIC_EQUIPMENT_ORDER = ("光能电池", "轮滑鞋", "和平手枪", "生命之花", "量产型装甲", "幸运星", "折叠小刀", "以太钻头")
SUPPLY_ITEMS = tuple(dict.fromkeys((*(item for _, item in GEAR_ORDER), *BASIC_EQUIPMENT_ORDER)))
REWARD_ITEMS = (
    "火力风暴潮", "高周波电锯", "反螺旋舞步", "痛觉阻断芯片", "永动机", "电磁弹射器",
    "星航履", "光速螺旋桨", "追逐星辰", "反重力皮靴", "胜利之旗", "蓄能帆", "掩体生成枪",
    "生命之环", "信心注入器", "绝对热量", "反卫星狙击枪", *BASIC_EQUIPMENT_ORDER,
)
BOX_EQUIPMENT_ORDER = tuple(dict.fromkeys((*(item for item in REWARD_ITEMS if item not in BASIC), *SUPPLY_ITEMS)))


def _acquired_counts(reported, inventory, worn_gear) -> Counter[str]:
    if reported is not None:
        return Counter(dict(reported))
    return basic_equipment_counts((*inventory, *(item for _, gear in worn_gear for item in gear)))


def _acquired_text(counts: Counter[str]) -> str:
    return "本局简易获取：" + "、".join(f"{item}×{counts[item]}" for item in BASIC_EQUIPMENT_ORDER)


def _gear_need(name: str, item: str, worn: tuple[str, ...]) -> int:
    free = 3 - len(worn)
    if name in (CORE, "星期日"):
        return free
    required = REQUIRED_GEAR.get(name)
    if required and item != required and required not in worn:
        free -= 1
    return int(free > 0 and item not in worn)


def _known_worn(slot: Slot, gear: dict[Point, tuple[str, ...]]) -> tuple[str, ...] | None:
    if slot.unit.equipment == 0:
        return ()
    worn = gear.get(slot.point)
    return worn if worn is not None and len(worn) == slot.unit.equipment else None


def _gear_missing(loadouts: dict[str, tuple[str, ...]], stock: Counter, *, include_full=False) -> set[tuple[str, str]]:
    # 闲置成品按顺位抵扣一次，避免把同一双星航履同时算给寒鸦和花火。
    unused = stock.copy()
    core_stock = sum(unused[item] for item in CORE_GEAR)
    missing = set()
    for name, item in GEAR_ORDER:
        worn = loadouts.get(name, ())
        need = _gear_need(name, item, worn)
        if include_full and REQUIRED_GEAR.get(name) == item and item not in worn:
            need = 1
        if name == CORE:
            if need > core_stock:
                missing.add((name, item))
            continue
        covered = min(need, unused[item])
        unused[item] -= covered
        if need > covered:
            missing.add((name, item))
    return missing


def _inventory_equip_plan(state: InventoryEquipSnapshot, trace: _Decision) -> InventoryEquipAction:
    stock = Counter(item for item in state.inventory if item)
    gear = dict(state.worn_gear)
    targets = {}
    loadouts = {}
    for slot in sorted(_identified(state.board.slots), key=lambda s: (s.zone == "bench", -(s.unit.stars or 0))):
        name = _name(slot.unit.name)
        if name not in EQUIPMENT_TARGETS or name in loadouts:
            continue
        if (worn := _known_worn(slot, gear)) is not None:
            loadouts[name] = worn
            if slot.zone != "bench":
                targets[name] = slot
        elif slot.unit.equipment == 3:
            loadouts[name] = ("",) * 3
    trace.debug.append(f"已穿戴 {loadouts}，闲置背包 {dict(stock)}")
    trace.info.append(_acquired_text(_acquired_counts(state.acquired_basic_counts, state.inventory, state.worn_gear)))
    if state.fast_mode and not _equipment_boss(state.stage, state.mode, state.mode_confirmed, state.is_boss_stage):
        return trace.choose(SkipEquipAction(), "跳过配装", "快速模式在非首领节点保留装备")

    available = stock.copy()
    for name, item in GEAR_ORDER:
        if name not in loadouts:
            continue
        assigned = min(available[item], max(0, _gear_need(name, item, loadouts[name])))
        available[item] -= assigned
        if name not in targets or not assigned:
            continue
        action = EquipInventoryItemAction(targets[name], item)
        if action.key not in state.unavailable_actions:
            return trace.choose(action, f"{name}穿戴{item}", "优先使用背包现成成品")
        trace.debug.append(f"{name}穿戴{item}，跳过：本轮已失败")

    missing = _gear_missing(loadouts, stock)
    for target in GEAR_ORDER:
        name, item = target
        if name == "星期日" and stock["以太钻头"] >= 2 and state.reforge_charges > 0:
            action = ReforgeItemAction("以太钻头")
            if action.key not in state.unavailable_actions:
                return trace.choose(action, "冶炼以太钻头", "至少有两件闲置钻头，保留一件供高顺位合成")
            trace.debug.append("冶炼以太钻头，跳过：本轮已失败")
        if target not in missing:
            trace.debug.append(f"{name}合成{item}，跳过：已穿戴、已有闲置成品或装备位不足")
            continue
        if name not in targets:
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
            reserve = sum(2 if requirement[1] == "永动机" else 1 for requirement in higher)
            trace.debug.append(f"{item}：{material}有{stock[material]}，消耗{quantity}，留料{reserve}，"
                               f"高顺位={_items(f'{owner}/{product}' for owner, product in higher)}")
            if stock[material] < quantity + reserve:
                reasons.append(f"{material}不足以合成并留料")
        if not reasons:
            return trace.choose(action, f"合成{item}给{name}", "材料充足且满足高顺位留料")
        trace.debug.append(f"{name}合成{item}，跳过：{_items(reasons)}")
    return trace.choose(SkipEquipAction(), "跳过配装", "当前没有可执行的背包配装操作")


def _equipment_boss(stage: str, mode: str, mode_confirmed: bool, is_boss_stage=False) -> bool:
    if mode_confirmed:
        return is_boss_stage or stage in BOSS_STAGES.get(mode, ())
    return any(stage in stages for stages in BOSS_STAGES.values())


def _blocked_loadout(state: PrepSnapshot, board: Board) -> Slot | None:
    stock = Counter(state.inventory_items)
    gear = dict(state.worn_gear)
    for slot in _identified(board.field):
        name = _name(slot.unit.name)
        if f"拆装:{slot.point}" in state.deferred_ops or name not in REQUIRED_GEAR.keys() | {CORE}:
            continue
        worn = _known_worn(slot, gear)
        if worn is None or len(worn) < 3:
            continue
        if name == CORE:
            if all(item in CORE_GEAR for item in worn):
                continue
            if any(stock[item] or not (Counter(GEAR_RECIPES[item]) - stock) for item in CORE_GEAR):
                return slot
        elif REQUIRED_GEAR[name] not in worn and stock[REQUIRED_GEAR[name]]:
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
                loadouts[name] = worn
    return loadouts


def _core_supply_needs(loadouts: dict[str, tuple[str, ...]], stock: Counter[str]) -> tuple[int, int, int]:
    core_worn = sum(item in CORE_GEAR or item == "" for item in loadouts.get(CORE, ()))
    core_room = max(0, 3 - core_worn - sum(stock[item] for item in CORE_GEAR))
    knife, star = stock["折叠小刀"], stock["幸运星"]
    saws = min(knife, star, core_room)
    blades = min((knife - saws) // 2, core_room - saws)
    return core_room, saws, blades


def _supply_gear_order(state: DialogSnapshot) -> tuple[str, ...]:
    loadouts = _reward_loadouts(state)
    stock = Counter(state.inventory_items)
    core_room, saws, blades = _core_supply_needs(loadouts, stock)
    star = stock["幸运星"]
    priority = []
    if core_room > saws + blades:
        priority.extend((*CORE_GEAR, "折叠小刀"))
        if star < core_room:
            priority.append("幸运星")
    materials = stock.copy()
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


def _early_equipment_order(loadouts: dict[str, tuple[str, ...]], stock: Counter[str],
                           acquired: Counter[str]) -> tuple[str, ...]:
    core_room, saws, blades = _core_supply_needs(loadouts, stock)
    priority = list(CORE_GEAR) if core_room > 0 else []
    if core_room > saws + blades:
        priority.append("折叠小刀")
        if stock["幸运星"] < core_room - blades:
            priority.append("幸运星")
    priority.append("光能电池")
    priority.extend(sorted(BASIC_EQUIPMENT_ORDER[1:-2], key=acquired.__getitem__))
    priority.extend(BASIC_EQUIPMENT_ORDER[-2:])
    missing = _gear_missing(loadouts, stock, include_full=True)
    priority.extend(item for name, item in GEAR_ORDER if (name, item) in missing)
    return tuple(dict.fromkeys(priority))


INVESTMENT_ENVIRONMENTS = (
    "群攻概念股", "连击概念股", "人才下沉", "青梅牛马", "银·金·彩", "头彩",
    "长线利好", "增发货币", "人身意外险",
)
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


def _index(order: tuple[str, ...], value: str) -> int:
    return order.index(value) if value in order else len(order)


def _event_risky(text: str) -> bool:
    return any(term in text for term in EVENT_RISKS) or bool(re.search(EVENT_RISK_PATTERN, text))


def _risk_matches(text: str, words: tuple[str, ...], pattern: str) -> list[str]:
    matches = [f"风险词「{word}」" for word in words if word in text]
    if match := re.search(pattern, text):
        matches.append(f"风险正则「{match[0]}」")
    return matches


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
    ungrouped = [card for card in state.cards if not any(card.index in group for group in groups)]
    if ungrouped:
        trace.info.append("未分组卡 " + _items(map(_dialog_card_text, ungrouped)))
    ranked = []
    neutral = []
    safe_groups = []
    for group in groups:
        if not all(index in cards for index in group):
            trace.debug.append(f"投资组 {group}，排除：组内有未读到的栏")
            continue
        members = tuple(cards[index] for index in group)
        if not any("全员晋升" in card.title for card in members):
            safe_groups.append(group)
        text = "。".join(card.title + card.effect_text for card in members)
        detail = f"投资组 {group} 效果={text or '未识别'}"
        if not text.strip("。"):
            trace.debug.append(f"{detail}，跳过评分：未读到标题或效果")
            continue
        exclusions: list[str] = []
        score = _investment_score(text, state.board.hp if state.board else None, exclusions=exclusions)
        if score is None:
            trace.debug.append(f"{detail}，排除：{_items(exclusions)}")
            continue
        rank = 0
        if state.title == "投资环境":
            rank = max((len(INVESTMENT_ENVIRONMENTS) - _index(INVESTMENT_ENVIRONMENTS, c.title)
                        for c in members), default=0)
        catalog = state.catalog_first and any(card.uncollected for card in members)
        key = catalog, rank, score, -group[0], group
        if catalog or rank or score > 0:
            ranked.append(key)
        elif all(card.title for card in members):
            neutral.append(group)
        trace.debug.append(f"{detail}，得分={score}，排序键={key}，"
                           f"{'参与优先排序' if catalog or rank or score > 0 else '无正向优先项'}")

    def choose(group: tuple[int, ...], reason: str) -> DialogAction:
        return trace.choose(SelectDialogIndicesAction(group),
                            f"投资组 {_items(_dialog_card_text(cards[i]) for i in group)}", reason)

    if ranked:
        catalog, rank, score, _, group = max(ranked)
        reason = "优先收录安全的未收录投资" if catalog else "命中投资环境优先顺位" if rank else f"正向效果得分最高（{score} 分）"
        return choose(group, reason)
    if state.refresh_available:
        return trace.choose(RefreshDialogAction(), "免费刷新投资", "没有达到优先条件的安全投资组，仍有免费刷新")
    if state.can_skip:
        return trace.choose(SkipDialogAction(), "跳过投资", "没有达到优先条件的安全投资组，且无法免费刷新")
    column_rank = {1: 0, 0: 1, 2: 2}
    fallback_pool = neutral or safe_groups or [g for g in groups if all(index in cards for index in g)]

    def fallback_key(group: tuple[int, ...]) -> tuple:
        return len(group), min(column_rank.get(i, 3 + i) for i in group), group

    if fallback_pool:
        trace.debug.extend(f"投资组 {group}，兜底排序键={fallback_key(group)}" for group in fallback_pool)
        basis = "中性组" if neutral else "避开全员晋升的组" if safe_groups else "所有已读组含全员晋升"
        return choose(min(fallback_pool, key=fallback_key), f"不可跳过兜底，从{basis}优先选卡数少且栏位靠前的组")
    return trace.choose(SkipDialogAction(), "停止投资点选", "没有读到完整投资组，交给驱动处理")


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
    equipment_targets = EQUIPMENT_TARGETS
    allow_dual_output = True

    def __init__(self) -> None:
        self.formation_reached: bool
        self.opening_search_done: bool
        self.reset_match()

    def reset_match(self) -> None:
        self.formation_reached = False
        self.opening_search_done = False
        self._last_trace: _Decision | None = None
        self._last_prep_view: tuple[str, str, bool] | None = None
        self._last_shop_stage: str | None = None

    def consume_decision_trace(self) -> DecisionTrace | None:
        trace, self._last_trace = self._last_trace, None
        return trace.freeze() if trace is not None else None

    def _begin(self, stage: str, section: str) -> _Decision:
        self._last_trace = _Decision(stage, section)
        return self._last_trace

    @staticmethod
    def _board(board: Board) -> Board:
        return replace(board, lineup=HERTA_LINEUP)

    def _sync(self, board: Board, trace: _Decision) -> None:
        names = _names(board.slots)
        if (not self.formation_reached and {CORE, "花火"} <= names
                and len(names & AOE) >= 2 and len(names & COMBO) >= 2):
            self.formation_reached = True
            trace.info.append(f"开局过渡 -> 阵容成型，已集齐大黑塔、花火、群攻组件 {_items(sorted(names & AOE))}"
                              f" 与连击组件 {_items(sorted(names & COMBO))}")
        if not self.opening_search_done and _progress(board) >= (1, 3):
            field = _names(board.field)
            dot_ready, fleet_express_ready = _opening_bond_triggers(field)
            triggers = [reason for enabled, reason in (
                (dot_ready, f"3持续伤害（{_items(sorted(field & DOT))}）"),
                (fleet_express_ready, f"2仙舟舰队（{_items(sorted(field & FLEET))}）"
                                      f"+2开拓银轨（{_items(sorted(field & EXPRESS))}）"),
                (self.formation_reached, "阵容成型"),
            ) if enabled]
            if triggers:
                self.opening_search_done = True
                trace.info.append(f"opening_search_done 锁定，命中 {_items(triggers)}")

    def decide_prep(self, state: PrepSnapshot) -> PrepAction:
        trace = self._begin(state.stage, "备战")
        board = self._board(state.board)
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
        formed, opening_done = self.formation_reached, self.opening_search_done
        bench = tuple(s for s in board.slots if s.zone == "bench")
        trace.debug.extend((f"在场名单 {_roster_text(board.field)}", f"备战席名单 {_roster_text(bench)}"))
        sales = disposable_bench(board, formed=formed, blocked_points=state.blocked_sales,
                                 failed_moves=state.failed_moves, debug=trace.debug)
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
        trace.info.append(_acquired_text(_acquired_counts(state.acquired_basic_counts, state.inventory_items,
                                                          state.worn_gear)))
        reserve = _exp_reserve(board, formed=formed)
        trace.debug.append(f"经验报价={_known(state.experience_cost)}，经验保留金币={_known(reserve)}，"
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
                    and _can_move(board, current_source, current_target)):
                return trace.choose(MoveUnitAction(current_source, current_target),
                                    _plan_text(((current_source, current_target),)), "完成两步保底换阵的第二步")
            # 驱动看到暂存调位的第二步不再合法时，会先恢复原位再重新规划。
            return trace.choose(AdvanceBoardAction(), "回退暂存调位", "第二步当前无法安全执行，先恢复原位")
        if state.advance_text in NON_COMBAT_ADVANCE:
            return trace.choose(AdvanceBoardAction(), f"推进节点（{state.advance_text}）", "前往茶歇、宝库或补给等非战斗阶段")
        if state.halo_preview and "光环" not in deferred:
            return trace.choose(EnterHaloAction(), "进入主角光环", "已看到待处理的光环预览")
        if state.has_uncollected_rewards:
            return trace.choose(CollectRewardsAction(), "领取奖励", "先处理棋盘上可领取的武装箱或晶矿")
        if sales:
            reason = ("阵容成型后立刻售卖阵容外角色或多余副本" if formed
                      else "过渡期立刻售卖无缺口用途的候补，回笼金币")
            return trace.choose(SellUnitAction(sales[0]), f"出售{_slot_text(sales[0])}",
                                reason)
        # 两种零储备升本均优先于商店，无法购买经验时仍处理自然商品。
        if exp and _exp_before_shop(board, formed=formed):
            return buy_exp(exp)

        formation_node, _ = _opening_nodes(board)
        plane, node = _progress(board)
        searching_opening = plane == 1 and 3 <= node < formation_node and not opening_done
        if "部署" not in deferred or not board.front_count:
            moves = deployment(board, formed=formed, searching_opening=searching_opening,
                               failed_moves=state.failed_moves, debug=trace.debug)
            if moves:
                source, target = moves[0]
                upgrade = len(moves) == 2 and moves[1][0].unit.name == source.unit.name
                return trace.choose(MoveUnitAction(source, target, upgrade, len(moves) == 2, moves[1:]),
                                    _plan_text(moves), _move_reason(moves, upgrade))
        else:
            trace.debug.append("部署已延后，保留当前阵容")
        if state.disassembly_tool_ready and board.has_bench_space:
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
                    moves = deployment(planned_board, formed=formed, searching_opening=searching_opening,
                                       failed_moves=state.failed_moves, debug=trace.debug)
                    if len(moves) == 2 and moves[0][0] == unequipped:
                        return trace.choose(DisassembleAction(slot), f"卸下{_slot_text(slot)}的装备",
                                            f"保留装备以执行安全换阵 {_plan_text(moves)}")
        if "配装" not in deferred:
            if state.equip_sync_needed and not state.equip_done:
                return trace.choose(RunEquipAction(), "核对穿戴", "在场角色的穿戴明细有变化")
            if (state.disassembly_tool_ready
                    and (not state.fast_mode or _equipment_boss(state.stage, state.mode, state.mode_confirmed))
                    and (blocked_loadout := _blocked_loadout(state, board))):
                return trace.choose(DisassembleAction(blocked_loadout), f"卸下{_slot_text(blocked_loadout)}的装备",
                                    "已有可用核心装备，腾出满载的穿戴栏后重新配装")
            equipment = InventoryEquipSnapshot(
                board, state.inventory_items, state.worn_gear, mode=state.mode, fast_mode=state.fast_mode,
                unavailable_actions=state.unavailable_equip_actions, reforge_charges=state.reforge_charges,
                mode_confirmed=state.mode_confirmed, acquired_basic_counts=state.acquired_basic_counts,
            )
            equipment_trace = _Decision(state.stage, "背包配装")
            planned = _inventory_equip_plan(equipment, equipment_trace)
            trace.debug.extend(equipment_trace.debug)
            if not isinstance(planned, SkipEquipAction):
                return trace.choose(RunEquipAction(), "执行背包配装", "已找到可执行的背包配装操作")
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
                                       require_space=False, mandatory_only=True)
            buy = _shop_purchase(board, cached.offers, formed)
            if mandatory and buy == mandatory:
                return trace.choose(OpenShopAction(), "打开商店", f"缓存中有规则9必买卡 {mandatory.name}")
            if buy or not mandatory and _can_refresh(
                    board, cached.refresh_price, formed, opening_done,
                    experience_price=state.experience_cost, refreshes=state.refreshes_used):
                reason = f"缓存中有可买商品 {buy.name}" if buy else "当前搜牌目标和金币仍允许刷新"
                return trace.choose(OpenShopAction(), "打开商店", reason)
        if exp:
            return buy_exp(exp)
        if (plane >= 2 and board.level in (6, 7, 8, 9) and board.gold is not None
                and state.experience_cost and board.purchases_to_level):
            goal_cost = board.purchases_to_level * state.experience_cost
            floor = 0 if _final(board) and board.level in (8, 9) else INTEREST_CAP
            reason = "本节点经验已延后" if "经验" in deferred else f"当前金币 {board.gold}，保留 {floor} 金"
            trace.info.append(f"升{board.level + 1}级还需 {board.purchases_to_level} 次、{goal_cost} 金，{reason}")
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
            return trace.choose(AdvanceBoardAction(), f"推进出战（{state.advance_text}）", "本轮备战没有更高优先级操作")
        return trace.choose(AdvanceBoardAction(), "核对推进按钮", "本轮备战无可执行操作，等待界面确认下一步")

    def decide_shop(self, state: ShopSnapshot) -> ShopAction:
        trace = self._begin(state.stage, "商店")
        self._last_shop_stage = state.stage
        board = self._board(state.board)
        self._sync(board, trace)
        columns = {o.column: f"{o.name}/{o.stars}★/{o.cost}金" for o in state.offers}
        columns.update({i: f"{name}（SPECIAL）" for i, name in state.special_columns})
        trace.info.append("商品栏 " + _items(
            f"{i + 1}:{columns.get(i, '空栏' if i in state.empty_columns else '未识别')}"
            for i in sorted(set(range(5)) | columns.keys())
        ) + f"；刷新费 {_known(state.refresh_price)} 金，当前金币 {_known(state.gold)}")
        formed, opening_done = self.formation_reached, self.opening_search_done
        offers = tuple(o for o in state.offers if o.column not in state.unavailable_columns)
        evaluated: dict[int, tuple[str, tuple | None]] = {}
        buy = _shop_purchase(board, offers, formed, evaluated=evaluated)
        exp_first = _exp_before_shop(board, formed=formed) and _exp_action(
            board, state.experience_cost, frozenset(), formed=formed)
        targets, interest = _search_targets(board, formed, opening_done, experience_first=bool(exp_first),
                                            experience_price=state.experience_cost)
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
        if buy:
            return trace.choose(BuyShopOfferAction(buy, merge_purchase(board, buy)), f"购买 {columns[buy.column]}",
                                evaluated[buy.column][0])
        mandatory = _shop_purchase(board, offers, formed, require_space=False, mandatory_only=True)
        if mandatory:
            return trace.choose(CloseShopAction(), "关闭商店", f"备战满且 {mandatory.name} 无法直接合成，返回棋盘腾位")
        if _progress(board)[0] >= 2 and board.level == 8 and (
                state.refreshes_used >= MIDGAME_REFRESH_LIMIT or _final(board)):
            return trace.choose(CloseShopAction(), "关闭商店", "8级刷新额度已用完或已到终局，保留金币升本")
        if minimum is None:
            return trace.choose(CloseShopAction(), "关闭商店", budget)
        if board.gold < minimum:
            return trace.choose(CloseShopAction(), "关闭商店", f"刷新后预算不足，至少需 {minimum} 金（{budget}）")
        fallback = (f"当前等级 {_known(board.level)} 无法先升6级，首领前继续搜"
                    if _progress(board) == (1, _opening_nodes(board)[1]) and (board.level or 0) < 6 else "当前阶段继续搜")
        return trace.choose(RefreshShopAction(), "刷新商店", f"{fallback} {_items(sorted(targets))}")

    def decide_inventory_equip(self, state: InventoryEquipSnapshot) -> InventoryEquipAction:
        return _inventory_equip_plan(state, self._begin(state.stage, "背包配装"))

    def decide_dialog(self, state: DialogSnapshot) -> DialogAction:
        title, page = state.title, state.page
        trace = self._begin(state.stage, title)
        if (title in ("投资环境", "投资策略", "请选择投资策略")
                and page not in (Page.TREASURY, Page.DANCE, Page.RANGER, Page.DRAGON_BOND,
                                 Page.DRAGON_CLEANSE, Page.SVAROG_MODIFICATION, Page.GARDEN, Page.HACK)):
            return _decide_investment(state, trace)
        cards = tuple(c for c in state.cards if c.index not in state.attempted_indices)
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
            eligible = [c for c in cards if not c.selected and _name(c.title) not in SPECIAL
                        and (c.supply_item or c.title in order)]
            observed = [c for c in state.cards if c.selected or c.index in state.attempted_indices]
            acquired = _acquired_counts(state.acquired_basic_counts, state.inventory_items, state.worn_gear)
            acquired.update(basic_equipment_counts(c.supply_item for c in observed))
            trace.info.append(_acquired_text(acquired))
            late_plane = state.stage.startswith("3-")
            if late_plane:
                gear_order = _supply_gear_order(state)
            else:
                loadouts = _reward_loadouts(state)
                stock = Counter(state.inventory_items)
                stock.update(c.supply_item for c in observed if c.supply_item)
                gear_order = _early_equipment_order(loadouts, stock, acquired)
            trace.debug.append(f"按穿戴与库存计算的补给物资顺位={_items(gear_order)}")

            def supply_rank(card: DialogCard) -> tuple:
                name = _name(card.title)
                needed = name in STAR_TARGETS and (state.board is None or _needs_upgrade(state.board, name))
                return (not (late_plane and name == "雪衣"), _index(gear_order, card.supply_item),
                        not needed, _index(order, name), _index(SUPPLY_ITEMS, card.supply_item),
                        not card.supply_front, card.index)

            remaining = max(0, state.selection_count - len(observed))
            ranked = sorted(eligible, key=supply_rank)
            trace.debug.extend(f"{_dialog_card_text(c)}，补给排序键={supply_rank(c)}" for c in ranked)
            if not late_plane and remaining > 1:
                ranked = []
                while eligible and len(ranked) < remaining:
                    chosen = min(eligible, key=supply_rank)
                    ranked.append(chosen)
                    eligible.remove(chosen)
                    if chosen.supply_item:
                        acquired.update(basic_equipment_counts((chosen.supply_item,)))
                        stock[chosen.supply_item] += 1
                        gear_order = _early_equipment_order(loadouts, stock, acquired)
            others = [c for c in cards if c not in ranked and not c.selected and _name(c.title) not in SPECIAL]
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
        if title in RECRUIT_CHOICES or "招募" in title or "聘用" in title:
            return select(cards, lambda c: (_name(c.title) in SPECIAL, _index(order, _name(c.title)),
                                            _name(c.title) not in SUSTAINS, c.index),
                          "优先普通角色，再按阵容顺位、生存位和栏位排序")
        if title == "星徽秘典":
            if state.can_skip:
                return skip("连击大黑塔无需选取星徽")
            emblems = tuple(c for c in cards if c.title.endswith("星徽"))
            if not emblems and state.fallback_point is not None:
                return click(state.fallback_point, "详情上方的星徽", "未核对到星徽标题，按详情按钮位置兜底")
            return select(emblems or cards, lambda c: c.index,
                          "不可跳过，按现有候选的栏位选择",
                          excluded="未识别为星徽")
        if title in ITEM_CHOICES or "武装箱" in title or "阿哈" in title:
            acquired = _acquired_counts(state.acquired_basic_counts, state.inventory_items, state.worn_gear)
            acquired.update(basic_equipment_counts(c.title for c in state.cards
                                                   if c.selected or c.index in state.attempted_indices))
            trace.info.append(_acquired_text(acquired))
            if not cards and state.fallback_point is not None:
                return click(state.fallback_point, "详情上方的奖励", "未读到奖励标题，按详情按钮位置兜底")
            if title in SIMPLE_ITEM_CHOICES:
                stock = Counter(state.inventory_items)
                gear_order = _early_equipment_order(_reward_loadouts(state), stock, acquired)
                return select((c for c in cards if not c.selected),
                              lambda c: (_index(gear_order, c.title), _index(BOX_EQUIPMENT_ORDER, c.title), c.index),
                              "按主核缺口、光能电池及本局简易装备获取数选择奖励")
            return select(cards, lambda c: (_index(order, _name(c.title)), _index(BOX_EQUIPMENT_ORDER, c.title), c.index),
                          "按阵容角色和装备优先级选择奖励")
        if title in ("请选择主角", "选择主角"):
            return select(cards, lambda c: (_index((*FINAL_FRONT, "星期日"), _name(c.title)), c.index),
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
        board = self._board(state.board)
        trace.info.append(f"授予对象候选 {_items(_slot_text(s) for s in (*state.candidates, *state.fallback_unidentified))}")
        options = tuple(s for s in state.candidates if s.unit and s.zone == "front" and s.occupied and not s.blocked
                        and not s.unit.has_halo and s.point not in state.excluded and _name(s.unit.name) not in SPECIAL)

        def rank(s: Slot) -> tuple:
            return (s.unit.name == board.core, _name(s.unit.name) == "千冶·刃",
                    s.unit.is_output or s.unit.name in OUTPUTS, _slot_priority(board, s.unit, "front"), -s.index)

        for slot in state.candidates:
            if slot in options:
                trace.debug.append(f"{_slot_text(slot)}，光环角色排序键={rank(slot)}")
            else:
                trace.debug.append(f"{_slot_text(slot)}，排除：已授予、非可用前台、特殊角色或处于排除清单")
        fallbacks = tuple(s for s in state.fallback_unidentified if s.point not in state.excluded
                          and s.zone == "front" and s.occupied and not s.blocked)
        trace.debug.extend(f"{_slot_text(s)}，{'占位已核对，可兜底' if s in fallbacks else '排除：卡位不可用'}"
                           for s in state.fallback_unidentified)
        if options:
            best = max(options, key=rank)
            core, blade, output, _, _ = rank(best)
            reason = ("优先核心" if core else "核心不可用，优先千冶·刃" if blade else
                      "按前台输出顺位授予" if output else "按可用前台角色顺位授予")
            return trace.choose(SelectHaloTargetAction(best), _slot_text(best), reason)
        if fallbacks:
            return trace.choose(SelectHaloTargetAction(fallbacks[0]), _slot_text(fallbacks[0]),
                                "未识别到可用角色，使用已核对占位的前台兜底")
        return trace.choose(None, "暂不授予光环", "未核对到尚可授予光环的前台角色")

    def decide_halo_option(self, state: HaloSnapshot) -> HaloOptionAction:
        trace = self._begin(state.stage, "光环词条")

        def title(card: HaloOptionCard) -> str:
            return f"{card.index + 1}:{card.title or '未识别'}"

        trace.info.append("光环卡 " + _items(
            f"{title(c)}（{'占额外人口' if c.uses_extra_capacity else '不占额外人口'}）" for c in state.options
        ) + f"；刷新报价 {_known(state.refresh_price)}，余次 {_known(state.refresh_remaining)}，"
            f"光环金币 {_known(state.gold)}，可跳过={'是' if state.can_skip else '否'}")

        def capacity_available(card: HaloOptionCard) -> bool:
            if not card.uses_extra_capacity or state.board is None:
                return True
            digits = "一二三四五六七八九"
            match = re.search(r"占用([2-9二两三四五六七八九])(?:个)?(?:团队规模|人口|上阵位置)", card.effect_text)
            total = 2
            if match:
                number = match[1].replace("两", "二")
                total = int(number) if number.isdecimal() else digits.index(number) + 1
            return state.board.capacity - state.board.used >= total - 1

        ranked = []
        fallback = []
        for card in state.options:
            text = re.sub(r"\s|[*＊]", "", f"{card.title}。{card.effect_text}")
            risks = _risk_matches(text, HALO_RISKS, HALO_RISK_PATTERN)
            difficulty = _halo_difficulty(text)
            damage = sum(word in text for word in HALO_DAMAGE)
            support = sum(word in text for word in HALO_SUPPORT)
            has_space = capacity_available(card)
            exclusions = [reason for excluded, reason in (
                (not has_space, "额外人口不足"),
                (not card.effect_text.strip(), "效果正文未识别"),
                (difficulty is None or difficulty > 5, "敌人难度未知或超过 5"),
                (not (damage or support), "未命中正向效果"),
            ) if excluded]
            exclusions.extend(risks)
            score = None
            if not exclusions:
                score = (2 if damage and not difficulty else 1, damage * 10 + support - difficulty)
                ranked.append((score, -card.index, card))
            fallback_key = not has_space, bool(risks), difficulty if difficulty is not None else 99, -damage - support, card.index
            fallback.append((fallback_key, card))
            trace.debug.append(f"{title(card)} 效果={card.effect_text or '未读到'}，风险={_items(risks)}，"
                               f"敌人难度={_known(difficulty)}，评分={_known(score)}，"
                               f"排除理由={_items(exclusions)}，兜底排序键={fallback_key}")
        best = max(ranked, default=None)
        if best and best[0][0] == 2:
            return trace.choose(SelectHaloOptionAction(best[-1].index), title(best[-1]),
                                "有输出增益且不提高敌人难度，安全词条评分最高")
        limit = min(10, state.refresh_limit)
        if state.attempt_round >= limit:
            refresh_block = f"已达刷新上限 {limit}"
        elif state.refresh_remaining == 0:
            refresh_block = "刷新余次为 0"
        elif state.refresh_price is None or state.gold is None or state.refresh_price < 0:
            refresh_block = "刷新报价或光环金币未核对"
        elif state.refresh_price > state.gold:
            refresh_block = "光环金币不足"
        else:
            order = state.attempt_round % 2, 1 - state.attempt_round % 2
            trace.debug.append(f"刷新轮次={state.attempt_round}，刷新栏顺序={order}")
            for index in order:
                if card := next((c for c in state.options if c.index == index and c.title), None):
                    return trace.choose(RefreshHaloAction(index), f"刷新 {title(card)}", "未命中顶档安全词条，继续寻找输出增益")
            refresh_block = "没有核对到可刷新的卡标题"
        trace.debug.append(f"本轮停止刷新：{refresh_block}")
        if best:
            return trace.choose(SelectHaloOptionAction(best[-1].index), title(best[-1]),
                                f"{refresh_block}，选现有安全词条中评分最高的一张")
        if state.can_skip or not state.options:
            return trace.choose(SkipHaloAction(), "跳过光环" if state.can_skip else "停止点选",
                                f"{refresh_block}，没有核对到安全可用的词条")
        best_fallback = min(fallback, key=lambda entry: entry[0])[1]
        return trace.choose(SelectHaloOptionAction(best_fallback.index), title(best_fallback),
                            f"{refresh_block}且不可跳过兜底，依次比较人口、风险、难度和增益")

    def decide_overflow(self, state: OverflowSnapshot) -> OverflowAction:
        trace = self._begin(state.stage, "备战席溢出")
        board = self._board(state.board)
        # 溢出弹窗有时只能读到备战席，成型状态仍由完整棋盘同步。
        if any(s.zone != "bench" for s in board.slots):
            self._sync(board, trace)
        available = replace(board, slots=tuple(
            replace(s, blocked=True) if s.point in state.blocked_points and s.zone == "bench" else s
            for s in board.slots
        ))
        formed = self.formation_reached
        moves = deployment(available, formed=formed, overflow=True, debug=trace.debug)
        exp = None if state.optional else _exp_action(board, state.experience_cost, state.deferred_ops, formed=formed)
        sales = disposable_bench(available, formed=formed, overflow=not state.optional,
                                 blocked_points=state.blocked_points, debug=trace.debug)
        purpose = "预留备战位" if state.optional else "备战席空位不足，需要为待安放角色腾位"
        trace.info.append(f"{purpose}，备战席可用空格 {len(board.empty_bench)}；"
                          f"候选 移位={_plan_text(moves) or '无'}，经验={'可买' if exp else '暂缓'}，"
                          f"可出售={_items(_slot_text(s) for s in sales)}")
        trace.debug.append(f"blocked_points={_items(sorted(state.blocked_points))}，"
                           f"备战席名单 {_roster_text(s for s in available.slots if s.zone == 'bench')}，"
                           f"经验报价={_known(state.experience_cost)}，延后项={_items(sorted(state.deferred_ops))}")
        if moves:
            return trace.choose(OverflowMoveAction(*moves[0]), _plan_text(moves), "空位补阵，直接腾出备战位")
        if exp:
            return trace.choose(OverflowBuyExpAction(exp.times, exp.probe), "试买经验" if exp.probe else f"购买经验 {exp.times} 次",
                                f"{_exp_reason(board, formed=formed)}，增加人口后再腾位")
        if sales:
            return trace.choose(OverflowSellAction(sales[0]), f"出售{_slot_text(sales[0])}", "没有可用移位或升人口机会，卖出最低保留顺位候补")
        reason = "备战席已满，未确认可以安全出售的候补角色"
        return trace.choose(OverflowAbortAction(reason), "中止腾位", reason)
