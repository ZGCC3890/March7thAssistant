"""货币战争 · 连击那刻夏。"""
from __future__ import annotations

import re
import sys
from collections import Counter
from collections.abc import Set
from dataclasses import replace
from logging import DEBUG
from time import perf_counter

from module.config import cfg
from module.logger import log
from tasks.weekly import currency_wars_driver as cw
from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_driver import (
    EVERNIGHT, BACK_LEAD, CORE, DAMAGE, DEFENSE, INTEREST_CAP, ITEMS, OPENING, SPECIAL, SPEED, SUPPORT,
    Board, EquipmentOption, Lineup, Move, Offer, Point, Slot, Unit, Zone,
)
from tasks.weekly.currency_wars_io import (
    CurrencyWarsActionUnready, CurrencyWarsError, CurrencyWarsRecoverable,
)
from tasks.weekly.currency_wars_strategies._workflow import (
    ACTIVE_PAGES, PLAY_PAGES, PREP_OVERLAYS, CurrencyWarsReceiptTimeout, HaloSelection, StrategyRunner,
)
from tasks.weekly.currency_wars_ui import Page

NEUTRAL_ENVIRONMENTS = ("连击概念股", "增发货币", "能量概念股", "人身意外险", "蓝钻贵族")
SUPPLY_ITEMS = ("火力风暴潮", "反螺旋舞步", "永动机", "电磁弹射器", "轮滑鞋", "折叠小刀",
                "生命之花", "和平手枪", "幸运星", "光能电池", "以太钻头", "量产型装甲",
                "生命之环", "信心注入器", "绝对热量", "反卫星狙击枪")
REWARD_CHOICES = (*ui.ITEM_CHOICES, *ui.RECRUIT_CHOICES)
EMBLEM_PREFERENCES = ("连击星徽", "治疗星徽", "开拓银轨星徽", "奇兽花园星徽")
SAFE_BENEFITS = ("免费刷新", "额外金币", "获得金币", "简易装备", "获得装备", "提升伤害",
                 "伤害提高", "伤害增幅", "额外造成", "回复生命值", "经验", "治疗",
                 "前台强度", "后台强度", "速度增幅提高", "战利品晶矿")
EVENT_RISKS = ("失去", "消耗", "出售", "替换", "变为", "无法上场", "随机移除", "敌人难度", "扣除", "损失")
INVESTMENT_BLACKLIST = ("全员晋升",)
INVESTMENT_RESTRICTIONS = ("节省工位", "只有3个备战", "奋斗协议", "钻石商人", "长线空头", "无法合成")

INTEREST_STEP = 10
COSTS = {CORE: 1, "刻律德菈": 1, "火花": 1, "瓦尔特": 1, "灵砂": 1,
         "花火": 2, "星期日": 2, "白露": 2, "知更鸟": 2, "飞霄": 3,
         "寒鸦": 4, "流萤": 2, "希露瓦": 4}
COMBO_SUPPORT = ("刻律德菈", "白露", "寒鸦", "星期日")

DISPLAY_NAME = "连击那刻夏"
ORDER = 10
VISIBLE = True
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


def slot_priority(board: Board, unit: Unit, zone: Zone) -> int:
    lineup = board.lineup
    if lineup is None:
        return 10 + 5 * (unit.stars if unit.stars is not None else 0)
    if unit.name in lineup.cores and zone == 'front':
        return 124 if unit.name == '希露瓦' and (unit.stars or 0) < 2 else 155
    preferred = lineup.front if zone == 'front' else lineup.back
    quality = 16 * ((unit.stars or 1) - 1)
    if unit.name in preferred:
        base = 96 - 5 * preferred.index(unit.name)
    elif zone == 'front' and unit.front and (unit.name in lineup.front + lineup.back):
        base = 60
    else:
        base = 26 if zone == 'front' and unit.is_output else 20
    if zone == 'back' and unit.name in lineup.dot and (unit.name in preferred):
        base += 12
    if zone == 'back' and unit.name == '星期日' and (lineup.core == CORE):
        base += 8
    return base + quality + 4 * (unit.equipment or 0)


def _can_use_zone(unit: Unit, zone: Zone) -> bool:
    """只按卡面站位标记判断。核心不特殊处理：核心该站前还是后由 slot_priority 加分决定
    （后台输出核心也能站后台），硬禁核心站后台是原策略的错误假设，动态阵容下有害。"""
    if zone == "front":
        return unit.front
    return zone == "back" and unit.back


def _prefers_back(board: Board, name: str) -> bool:
    return board.core == CORE and name == EVERNIGHT


def _zone_allowed(board: Board, unit: Unit, zone: Zone) -> bool:
    """卡面标记是游戏推荐的站位，多数角色照推荐站；攻略有特殊要求的角色（lineup.guide_front）也能站前台。"""
    if _can_use_zone(unit, zone):
        return True
    return zone == 'front' and board.lineup is not None and (unit.name in board.lineup.guide_front)


def _can_deploy_to(board: Board, unit: Unit, zone: Zone) -> bool:
    # 策略偏好只用于自动布阵。实际能否放下仍由 can_move 和拖动后的新画面复核。
    return _zone_allowed(board, unit, zone) and (zone != "front" or not _prefers_back(board, unit.name))


def _guards_front(board: Board) -> bool:
    """二星核心在前台，且寒鸦、星期日或刻律德菈在场时，前台不放与核心争位的输出。"""
    field = {slot.unit.name for slot in board.field if slot.unit}
    return board.lineup is not None and board.core_ready and bool(field & {"寒鸦", "星期日", BACK_LEAD})


def _front_competitor(board: Board, unit: Unit) -> bool:
    # 核心守前台时才把其它输出赶去后台。但这份攻略核心(星期日)是辅助(output=False)，
    # 它守着前台却没伤害，此时赶走唯一真输出(瓦尔特)会造成 front↔back 振荡。
    # 核心自己不能输出时，不触发"赶走其它输出"。
    core_guard = _guards_front(board)
    if core_guard:
        core_unit = next((s.unit for s in board.field if s.zone == "front" and s.unit
                          and board.is_core(s.unit.name)), None)
        if core_unit is not None and not core_unit.is_output:
            core_guard = False
    return (core_guard and unit.is_output and not board.is_core(unit.name)
            and unit.name not in board.lineup.compatible_front and unit.name not in board.sustain | SPECIAL)


def _front_rank(board: Board, unit: Unit) -> tuple[int, int]:
    """补前台时的先后：前台优先级高的先上，同分时后台优先级低的先上。"""
    return slot_priority(board, unit, "front"), -slot_priority(board, unit, "back")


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


def _front_fill_candidate(board: Board, unit: Unit) -> bool:
    return (unit.name not in SPECIAL and not board.is_core(unit.name) and _can_deploy_to(board, unit, "front")
            and not _front_competitor(board, unit) and (unit.name != BACK_LEAD or _lead_holds_front(board)))


def _front_vacancy_source(board: Board, rear: tuple[Slot, ...]) -> Slot | None:
    """前台有空位时最该从后台挪上去的角色：只挑卡面推荐（或攻略要求）可站前台的角色。"""
    rear_sustain = sum(1 for slot in rear if slot.unit and slot.unit.name in board.sustain)
    options = (slot for slot in rear if slot.unit and not slot.blocked and _front_fill_candidate(board, slot.unit)
               # 后台只剩这一名生存角色时，部署会把前台的生存角色挪回后台，不能把她挪走。
               and not (slot.unit.name in board.sustain and rear_sustain == 1))
    return max(options, key=lambda slot: (_front_rank(board, slot.unit), slot.unit.stars or 0), default=None)


def _front_vacancy_move(board: Board, front: tuple[Slot, ...], rear: tuple[Slot, ...],
                        overflow=False) -> tuple[Move, ...]:
    """前台有空位、备战席也补不上时，把后台里可站前台的角色挪上去：前台少一人，出战就少一人。"""
    if overflow or board.lineup is None:
        return ()
    target = next((slot for slot in front if not slot.occupied and not slot.blocked), None)
    source = _front_vacancy_source(board, rear) if target is not None else None
    return ((source, target),) if source is not None and can_move(board, source, target) else ()


def _front_yielders(board: Board, front: tuple[Slot, ...], seat: Slot) -> tuple[Slot, ...]:
    """前台坐满时可以退到后台 seat 的角色：核心以外、卡面推荐也能站后台的角色。"""
    if board.lineup is None:
        return ()
    return tuple(slot for slot in front if slot.unit and not slot.blocked and not board.is_core(slot.unit.name)
                 and slot.unit.name not in SPECIAL and _can_deploy_to(board, slot.unit, "back")
                 and can_move(board, slot, seat))


def _bench_candidates(board: Board) -> tuple[Slot, ...]:
    deployed = {slot.unit.name for slot in board.field if slot.unit}
    available = {}
    for slot in board.slots:
        unit = slot.unit
        if (slot.zone != "bench" or not slot.occupied or slot.blocked or not unit
                or unit.name in SPECIAL or unit.name in deployed or unit.name in board.rejected_recruits
                or not (_can_deploy_to(board, unit, "front") or _can_deploy_to(board, unit, "back"))):
            continue
        previous = available.get(unit.name)
        if previous is None or (unit.stars or 0) > (previous.unit.stars or 0):
            available[unit.name] = slot
    return tuple(available.values())


def _open_field_count(board: Board) -> int:
    front = sum(slot.zone == "front" and not slot.occupied and not slot.blocked for slot in board.slots)
    back = sum(slot.zone == "back" and not slot.occupied and not slot.blocked for slot in board.slots)
    candidates = _bench_candidates(board)
    front_only = back_only = flexible = 0
    for slot in candidates:
        can_front = _can_deploy_to(board, slot.unit, "front")
        can_back = _can_deploy_to(board, slot.unit, "back")
        front_only += can_front and not can_back
        back_only += can_back and not can_front
        flexible += can_front and can_back
    fixed = min(front, front_only) + min(back, back_only)
    return fixed + min(front + back - fixed, flexible)


def can_move(board: Board, source: Slot, target: Slot, *, replacing_same_name=False) -> bool:
    unit = source.unit
    if (not source.occupied or source.blocked or unit is None or unit.name in SPECIAL
            or target.occupied or target.blocked):
        return False
    if target.zone == "bench":
        # 核心不能移入备战位：_move() 会拒绝，计划必然进入恢复暂缓。
        # 同名升星替换是例外：从棋盘直接推导（候补席有更高星同名卡），
        # 不依赖调用方额外传 replacing_same_name——deployment() 生成的计划
        # 必须能被 can_move 直接判定可执行。
        upgrade = stronger_bench_copy(board, source)
        if board.is_core(unit.name) and not replacing_same_name and upgrade is None:
            return False
        return source.zone != "bench" and (not unit.has_halo or replacing_same_name or upgrade is not None)
    if not _zone_allowed(board, unit, target.zone):
        return False
    if source.zone == "bench":
        return board.used < board.capacity and all(
            slot.unit is None or slot.unit.name != unit.name for slot in board.field
        )
    if source.zone == "front" and target.zone == "back":
        # 真输出计数：辅助核心(星期日 output=False)被 front_output_count 算成输出时，
        # 会把前台唯一真输出误判成"还有第二个输出"而放行退到后台，最终前台全是辅助。
        real_outputs = sum(s.zone == "front" and s.unit and s.unit.is_output for s in board.field)
        return board.front_count > 1 and (not (unit.is_output or board.is_core(unit.name)) or real_outputs > 1)
    return True


def anaxa_front_fallback(board: Board) -> Move | None:
    """常规运营结束后，给仍然空置的前台补一名可出战的角色。"""
    if board.core != CORE or board.front_count or board.used > board.capacity:
        return None
    target = next((s for s in board.slots if s.zone == "front" and not s.occupied and not s.blocked), None)
    if target is None:
        return None
    source = max(
        (s for s in board.slots if can_move(board, s, target)),
        key=lambda s: (not _prefers_back(board, s.unit.name), slot_priority(board, s.unit, "front")),
        default=None,
    )
    return (source, target) if source is not None else None


def _empty(slot: Slot) -> Slot:
    return replace(slot, occupied=False, unit=None)


def default_priority(slot: Slot) -> tuple[int, int]:
    return slot.unit.cost or 1, slot.unit.stars or 1


def default_bench(board: Board) -> tuple[Slot, ...]:
    return tuple(sorted((slot for slot in board.slots if slot.zone == "bench" and not slot.blocked
                         and slot.unit and (slot.unit.front or slot.unit.back)),
                        key=default_priority, reverse=True))


def default_front_offer(board: Board, offers: tuple[Offer, ...]) -> Offer | None:
    if board.gold is None or board.front_count or not board.has_bench_space:
        return None
    return min(
        (offer for offer in offers if offer.front and offer.name not in SPECIAL and 0 < offer.cost <= board.gold),
        key=lambda offer: (offer.cost, -offer.stars, offer.column), default=None,
    )


def _default_fits(source: Slot, zone: Zone) -> bool:
    return zone == "front" and source.unit.front or zone == "back" and source.unit.back


def _default_improvement(source: Slot, target: Slot, *, same_copy=False) -> bool | None:
    """按已确认的数据比较强弱；漏读不作为换人或出售候补的依据。"""
    if not same_copy:
        if source.unit.cost is None or target.unit.cost is None:
            return None
        if source.unit.cost != target.unit.cost:
            return source.unit.cost > target.unit.cost
    if source.unit.stars is None or target.unit.stars is None:
        return None
    return source.unit.stars > target.unit.stars


def default_deployment(board: Board, copies: dict[Slot, Slot], skipped: set[tuple[Point, Zone]],
                       *, overflow=False, replaced: Set[tuple[Point, Point]] = frozenset()) -> Move | None:
    """先补空位，再按费用和星级换掉较弱且没有装备的角色。"""
    candidates = default_bench(board)
    empty = {zone: next((slot for slot in board.slots if slot.zone == zone and not slot.occupied
                         and not slot.blocked), None) for zone in ("front", "back")}

    def fits(source, target):
        return (_default_fits(source, target.zone) and (source.point, target.zone) not in skipped
                and (target.zone == "front" or board.front_count > 0))

    if board.used < board.capacity:
        deployable = [slot for slot in candidates if slot not in copies]
        for source in deployable:
            choices = [target for target in empty.values() if target is not None and fits(source, target)]
            if choices:
                # 双站位卡给单站位候补留一个可用的空位。
                target = min(choices, key=lambda target: sum(
                    _default_fits(other, target.zone) and not (other.unit.front and other.unit.back)
                    for other in deployable if other != source
                ))
                return source, target
        if (overflow and board.stage == "1-1" and not board.front_count and board.used + 1 < board.capacity
                and (target := empty["back"]) is not None):
            # 开局腾备战位时可以先上一个后台角色，留出一个名额给前台。
            source = next((s for s in deployable if s.unit.back and (s.point, "back") not in skipped), None)
            if source is not None:
                return source, target
    if overflow or board.used > board.capacity:
        return None
    if not board.front_count and empty["front"] is not None:
        for source in sorted((slot for slot in board.field if slot.unit), key=default_priority, reverse=True):
            if fits(source, empty["front"]):
                return source, empty["front"]
    weaker = sorted((slot for slot in board.field if slot.unit
                     and slot.unit.equipment == 0 and not slot.unit.has_halo),
                    key=default_priority)
    for source in candidates:
        for target in weaker:
            if (source.point, target.point) in replaced:
                continue
            copy = copies.get(source)
            better = _default_improvement(source, target, same_copy=copy == target)
            if better and (copy is None or copy == target) and fits(source, target):
                return source, target
    return None


def default_surplus(board: Board, copies: dict[Slot, Slot], *, make_space=False) -> tuple[Slot, ...]:
    open_zones = {slot.zone for slot in board.slots if slot.zone != "bench" and not slot.occupied and not slot.blocked}
    can_expand = board.used < board.capacity or board.capacity < 10
    saleable = tuple(sorted((slot for slot in default_bench(board) if slot.unit.equipment == 0), key=default_priority))

    def surplus(slot):
        if deployed := copies.get(slot):
            return _default_improvement(slot, deployed, same_copy=True) is False
        if can_expand and any(_default_fits(slot, zone) for zone in open_zones):
            return False
        # 满人口时，暂不能比较的候补仍可能在下一节点换入，不能因本轮漏读直接卖掉。
        return not any(target.unit and target.unit.equipment == 0 and not target.unit.has_halo
                       and _default_fits(slot, target.zone)
                       and _default_improvement(slot, target) is not False for target in board.field)

    extras = tuple(slot for slot in saleable if surplus(slot))
    return (*extras, *(slot for slot in saleable if slot not in extras)) if make_space else extras


def stronger_bench_copy(board: Board, deployed: Slot, *, preserve_gear=True) -> Slot | None:
    unit = deployed.unit
    if unit is None or deployed.blocked or unit.name in SPECIAL or unit.stars is None or unit.equipment is None:
        return None
    return max(
        (slot for slot in board.slots if slot.zone == "bench" and slot.occupied and not slot.blocked and slot.unit
         and slot.unit.name == unit.name and _can_deploy_to(board, slot.unit, deployed.zone)
         and slot.unit.stars is not None and slot.unit.stars > unit.stars
         and slot.unit.equipment is not None
         and (not preserve_gear or slot.unit.equipment >= unit.equipment)),
        key=lambda slot: (slot.unit.stars, slot.unit.equipment), default=None,
    )


def _front_lead_moves(board: Board, front: tuple[Slot, ...], spare: Slot | None) -> tuple[Move, ...]:
    if board.lineup is None or not front:
        return ()
    first = front[0]
    # 首格已是核心就无需置顶：多核心阵容里若继续找后面的核心，会生成
    # 「首格核心移到备战位」的方案，而 _move() 禁止移走核心 → 每节点恢复并暂缓部署。
    if first.unit and board.is_core(first.unit.name):
        return ()
    core = next((slot for slot in front[1:] if slot.unit and board.is_core(slot.unit.name)), None)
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
    if not rear:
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
        return unit.front and (unit.is_output or board.is_core(unit.name))

    bench_outputs = {s for s in candidates if _can_deploy_to(board, s.unit, "front") and front_damage(s.unit)}
    need_output = not front_output and bool(bench_outputs)
    field_names = {slot.unit.name for slot in board.field if slot.unit}
    combo_members = {*COMBO_SUPPORT, "镜流", "阿格莱雅", CORE}
    combo_count = len(field_names & combo_members)
    def is_competitor(unit):
        return not overflow and _front_competitor(board, unit)
    competitors = tuple(s for s in front if s.unit and (
        is_competitor(s.unit) or not overflow and _prefers_back(board, s.unit.name)
    ))
    has_rear_sustain = any(s.unit and s.unit.name in board.sustain for s in rear)

    if not overflow and spare is not None:
        for deployed in sorted(board.field, key=lambda s: s.unit is not None and board.is_core(s.unit.name),
                               reverse=True):
            if incoming := stronger_bench_copy(board, deployed):
                if can_move(board, deployed, spare, replacing_same_name=True):
                    return ((deployed, spare), (incoming, _empty(deployed)))
    if not overflow and (positioning := _front_lead_moves(board, front, spare)):
        return positioning
    if board.lineup and not overflow and board.used == board.capacity and spare is not None and front:
        main = next((s for s in candidates if board.is_core(s.unit.name)), None)
        first = front[0]
        # 首格已是核心时不能用候补核心替换它：_move() 拒绝把核心移到备战位，
        # 会进入恢复并暂缓本节点，第二核心反而上不了场。
        if main is not None and first.unit and board.is_core(first.unit.name):
            main = None
        # 核心是辅助(本攻略星期日 output=False)时，别用它挤掉前台唯一的真输出(瓦尔特)，
        # 否则和"后台/候补输出补前台"互相打架，造成 front↔bench 振荡。
        first_is_only_output = (first.unit and first.unit.is_output
                                and not any(s is not first and s.unit and s.unit.is_output for s in front))
        if (main is not None and main.unit.front and not first.blocked and first.unit
                and first.unit.name not in board.sustain | SPECIAL
                and not (main.unit.is_output is False and first_is_only_output)
                and can_move(board, first, spare)
                and (first.unit.equipment == 0 or not board.front_output_count)):
            # 用核心直接替换前台首位，避免先腾后台再转移两个前台角色。
            return ((first, spare), (main, _empty(first)))
    for source in competitors:
        target = next((s for s in rear if can_move(board, source, s)), None)
        if target is not None:
            return ((source, target),)
    # 过渡期前台全是辅助、输出却站在后台：把后台能站前台的输出换上来。
    # 原逻辑只从候补席找输出（bench_outputs），漏了已在后台的输出，导致前台没伤害。
    # 两种落位：①前台有空位→输出一步移上；②前台满→候补空位中转三步。
    # 注意：不能用 board.front_output_count——它把「核心站前台」也算输出，
    # 而这份攻略核心(星期日)是辅助、主C(瓦尔特)在后台，front_output_count=1 会误判成"有输出"。
    real_front_output = any(s.unit and s.unit.is_output for s in front)
    if not overflow and not real_front_output:
        empty_front = next((s for s in front if not s.occupied and not s.blocked), None)
        if empty_front is not None:
            # 前台有空位：从后台或候补席找一个能站前台的真输出，一步补上。
            # 官方 need_output 只查候补席且被 front_output_count(核心凑数) 拦住，这里统一兜底。
            outputs = [s for s in board.slots if s.zone in ("back", "bench") and s.unit
                       and s.unit.is_output and _can_deploy_to(board, s.unit, "front")]
            # 按前台打分降序：攻略内输出(瓦尔特60+)优先于阵容外输出(火花26)。
            # 不排序会按 slot 顺序抓到 index 小的火花，把攻略主C留在候补。
            # 同分时，从同名换卡中断后能核对到星级的那张补回前台。
            outputs.sort(key=lambda s: (slot_priority(board, s.unit, "front"),
                                        board.lineup is None and s.unit.stars is not None), reverse=True)
            for source in outputs:
                if can_move(board, source, empty_front):
                    return ((source, empty_front),)
        back_outputs = [s for s in rear if s.unit and s.unit.is_output
                        and _can_deploy_to(board, s.unit, "front")]
        for source in back_outputs:
            if spare is not None:
                for yielding in front:
                    if (not yielding.unit or yielding.unit.is_output or board.is_core(yielding.unit.name)
                            or not _can_deploy_to(board, yielding.unit, "back")
                            or not can_move(board, yielding, spare)
                            or not can_move(board, source, _empty(yielding))):
                        continue
                    # 第三步源必须是存到 spare 的那张卡（此时 yielding 原格已是 source），
                    # 否则 _next_deployment 姓名不符清空计划、本节点暂缓部署。
                    stored = replace(spare, occupied=True, unit=yielding.unit)
                    return ((yielding, spare), (source, _empty(yielding)), (stored, _empty(source)))
    if board.lineup and not overflow and not has_rear_sustain:
        reserve = next((s for s in front if s.unit and s.unit.name in board.sustain and s.unit.back
                        and not board.is_core(s.unit.name)), None)
        if reserve is not None and (target := next((s for s in rear if can_move(board, reserve, s)), None)):
            return ((reserve, target),)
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
        return front_open and _front_fill_candidate(board, unit) and (
            vacancy_pick is None or _front_rank(board, unit) > _front_rank(board, vacancy_pick.unit))

    def shift_value(shifted):
        return slot_priority(board, shifted.unit, "back") - slot_priority(board, shifted.unit, "front")

    fillings = []
    if board.used < board.capacity:
        empty_rear = next((s for s in rear if not s.occupied and not s.blocked), None)
        for source in candidates:
            for zone, row in rows:
                target = next((s for s in row if not s.occupied and not s.blocked), None)
                if (not _can_deploy_to(board, source.unit, zone)
                        or zone == "front" and is_competitor(source.unit) and not overflow):
                    continue
                if zone == "back" and (not board.front_count and board.used == board.capacity - 1
                                       or straight_to_front(source.unit)):
                    continue
                score = slot_priority(board, source.unit, zone)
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
    replacements = []
    for source in candidates:
        fills_output = need_output and source in bench_outputs
        if not fills_output and source.unit.name not in preferred:
            continue
        for zone, row in rows:
            if (not _can_deploy_to(board, source.unit, zone) or zone == "front" and is_competitor(source.unit)
                    or zone == "back" and straight_to_front(source.unit)):
                continue
            # 用真输出判断，不用 front_damage（它把辅助核心也算输出）。
            # 否则辅助核心(星期日)上前台被当成"补了输出"，就会放行换掉唯一真输出(瓦尔特)。
            adds_output = zone == "front" and source.unit.is_output
            incoming = slot_priority(board, source.unit, zone) + (120 if need_output and adds_output else 0)
            empty = next((s for s in row if not s.occupied and not s.blocked), None)
            for victim in board.field:
                unit = victim.unit
                # 刻律德菈保护只在阵容确实需要她时生效：固定策略里她是必备位；
                # 动态攻略若不含她，过渡期的刻律德菈是阵容外卡，满人口时该让位给攻略角色。
                back_lead_needed = (board.lineup is None or BACK_LEAD in board.lineup.preferences)
                if (unit is None or unit.name in board.cores
                        or (unit.name == BACK_LEAD and back_lead_needed)
                        or not can_move(board, victim, spare)):
                    continue
                shifts = (None,)
                if empty is None and victim.zone != zone:
                    # 前台坐满时也可以换下后台角色：前台里更适合后台的角色退到那一格，新角色补上它的前台位。
                    if zone != "front" or victim.zone != "back":
                        continue
                    shifts = _front_yielders(board, front, _empty(victim))
                if board.front_count - (victim.zone == "front") + (zone == "front") == 0:
                    continue
                # 前台唯一真输出不能被换下，除非换上来的是真输出。
                # 这里必须数真 is_output：辅助核心(如星期日)被 front_output_count 计入会误判成"还有输出"。
                real_outputs = sum(s.zone == "front" and s.unit and s.unit.is_output for s in board.field)
                if victim.zone == "front" and unit.is_output and real_outputs == 1 and not adds_output:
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
                    if source.unit.name == "寒鸦" and unit.name not in combo_members:
                        combo_delta += 12
                equipped_loss = 16 * (unit.equipment or 0) if board.lineup else 0
                gain = (incoming - slot_priority(board, unit, victim.zone) + combo_delta
                        + 35 * (victim in competitors) - equipped_loss)
                for shifted in shifts:
                    if shifted is None:
                        moves = ((victim, spare), (source, empty or _empty(victim)))
                    else:
                        moves = ((victim, spare), (shifted, _empty(victim)), (source, _empty(shifted)))
                    if gain + (shift_value(shifted) if shifted else 0) > 0:
                        replacements.append((incoming, gain + (shift_value(shifted) if shifted else 0), moves))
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
    if board.lineup and _progress(board)[:2] < board.lineup.level_from:
        return False
    if not (price == 4 and board.level is not None and (board.level < 10) and (board.front_count > 0) and (board.used == board.capacity)):
        return False
    return _open_field_count(board) > 0 or search_settled(board)


def _experience_reserve(board: Board) -> int:
    if board.lineup is None:
        return 0
    plane, _, final = _progress(board)
    if final:
        return 0
    pressure = _quality_pressure(board)
    if board.hp is not None and board.hp <= 45:
        return 2 if pressure >= 3 else 0
    return (4 if plane == 1 else 2) if pressure else 0


def _upgrade_budget(board: Board, price: int | None) -> int | None:
    purchases = board.purchases_to_level
    if not purchases or not _can_expand(board, price):
        return None
    return purchases * price + _experience_reserve(board)


def should_buy_exp(board: Board, price: int | None) -> bool:
    budget = _upgrade_budget(board, price)
    return budget is not None and board.gold is not None and board.gold >= budget


def should_probe_exp(board: Board, price: int | None) -> bool:
    return board.exp is None and _can_expand(board, price) and (board.gold is not None) and (board.gold >= price + _experience_reserve(board))


def _progress(board: Board) -> tuple[int, int, bool]:
    plane, _, node = (board.stage or "1-1").partition("-")
    return int(plane), int(node), board.stage is not None and board.stage == board.final_node


def interest_tier(gold: int, cap: int = INTEREST_CAP) -> int:
    return min(gold // INTEREST_STEP * INTEREST_STEP, cap)


def _owned(board: Board, name: str) -> tuple[Slot, ...]:
    return tuple(slot for slot in board.slots if slot.occupied and not slot.blocked
                 and slot.unit and slot.unit.name == name)


def _merge_ready(copies: tuple[Slot, ...]) -> bool:
    # 游戏在收到第三张一星牌时自动合成，也会连锁合成已有的二星牌。
    return sum(slot.unit.stars == 1 for slot in copies) >= 2


def merge_purchase(board: Board, offer: Offer) -> bool:
    if board.lineup is None:
        return False
    copies = _owned(board, offer.name)
    return _merge_ready(copies) if offer.stars == 1 else offer.stars == 2 and offer.name == board.core and False


def has_merge_pair(board: Board) -> bool:
    lineup = board.lineup
    if lineup is None:
        return False
    names = lineup.preferences if lineup.combo_goal else tuple((name for (name, _) in lineup.stars))
    return any((_merge_ready(_owned(board, name)) for name in names))


def _high_target(board: Board, name: str, stars: int, copies: tuple[Slot, ...]) -> int:
    (plane, node, _) = _progress(board)
    lineup = board.lineup
    urgent = board.hp is not None and board.hp <= 55
    if stars >= 3 and lineup is not None and (lineup.three_star_level is not None) and (not urgent):
        return 3 if (board.level or 0) >= lineup.three_star_level else 2
    if stars >= 3 and (plane > 1 or (board.is_core(name) and (node >= 5 or _merge_ready(copies)))):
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


def _needs_copy(board: Board, name: str, target: int, copies: tuple[Slot, ...]) -> bool:
    return _copy_block_reason(board, name, target, copies) is None


def _quality_pressure(board: Board) -> int:
    if not board.core_ready:
        return 3
    field = {slot.unit.name: slot.unit for slot in board.field if slot.unit}
    (plane, node, _) = _progress(board)
    core = field.get(board.core)
    if (plane >= 2 or node >= 6) and core and ((core.stars or 0) < 3) and (_high_target(board, board.core, 3, ()) >= 3):
        copies = _owned(board, board.core)
        if board.hp is not None and board.hp <= 65 or any((slot.unit.stars == 2 and slot.zone == 'bench' for slot in copies)):
            return 3
    if any((unit.name in {'白露', BACK_LEAD, '寒鸦', '星期日'} and unit.stars == 1 and _merge_ready(_owned(board, unit.name)) for unit in field.values())):
        return 2
    if any((_needs_copy(board, name, stars, _owned(board, name)) for (name, stars) in board.lineup.stars)):
        return 1
    return 0


def _potential_offer(board: Board, offer: Offer) -> Unit:
    lineup = board.lineup
    return Unit(offer.name, offer.front or offer.name in lineup.front, offer.back if offer.back is not None else offer.name in lineup.back or not offer.front, 1, output=False, equipment=None)


def _valuable_expansion(board: Board) -> bool:
    options = (slot_priority(board, slot.unit, target.zone)
               for slot in _bench_candidates(board) for target in board.slots
               if target.zone != "bench" and not target.occupied and not target.blocked
               and _can_deploy_to(board, slot.unit, target.zone))
    return max(options, default=0) >= 60


def _high_purchase(board: Board, offers: tuple[Offer, ...], experience_price: int | None,
                   skipped: dict[Offer, str] | None) -> Offer | None:
    def skip(offer: Offer, reason: str):
        if skipped is not None:
            skipped[offer] = reason

    lineup = board.lineup
    plane, _, final = _progress(board)
    field = {slot.unit.name for slot in board.field if slot.unit}
    deployed_healer = bool(field & board.healers)
    urgent = board.hp is not None and board.hp <= 55
    open_bench = len(board.empty_bench)
    can_deploy = board.used < board.capacity or open_bench >= 2
    targets = dict(lineup.stars)
    preferences = lineup.preferences
    level_budget = _upgrade_budget(board, experience_price)
    expand = level_budget is not None and board.gold >= level_budget
    economy = 0 if urgent or final else 2 if plane == 1 else 4
    if expand and (_valuable_expansion(board) or _quality_pressure(board) < 3):
        economy = max(economy, level_budget)
    holds = sum(slot.zone == "bench" and slot.unit is not None and not slot.blocked for slot in board.slots)
    choices = []
    for offer in offers:
        name = offer.name
        base_cost = COSTS.get(name)
        expected = base_cost * 3 if base_cost is not None and offer.stars == 2 else base_cost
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
        merging = offer.stars == 1 and _merge_ready(copies)
        best_star = max((slot.unit.stars or 0 for slot in copies), default=0)
        if not open_bench and not merging:
            skip(offer, "备战席已满且买入无法立即合成")
            continue
        preferred = name in preferences
        unit = _potential_offer(board, offer)
        if offer.stars > 1 and offer.stars > best_star and can_deploy and (board.is_core(name) or preferred):
            value = 139 if board.is_core(name) else 105
        elif copies:
            if name in targets:
                target = targets[name]
            elif not preferred:
                # 阵容外的卡会立即出售，不为它们买同名卡。
                skip(offer, "阵容外角色不买同名卡")
                continue
            elif lineup.combo_goal:
                # 按攻略停搜的阵容不为没设星级目标的角色囤同名卡，只补能立即合成的第三张。
                if not merging:
                    skip(offer, "未设追星目标，只在能立即合成时补买")
                    continue
                target = 2
            else:
                target = 2 if name in field else 1
            if reason := _copy_block_reason(board, name, target, copies):
                skip(offer, reason)
                continue
            core_two = board.is_core(name) and not board.core_upgraded_for(name)
            if not merging and open_bench < 2 and not (core_two and _spare_to_sell(board)):
                skip(offer, "保留最后一格供调位，买入无法立即合成")
                continue
            if final and not merging:
                skip(offer, "终局暂缓购入不能立即合成的同名卡")
                continue
            if offer.cost >= 4 and not merging and (plane == 1 or name not in field and not board.core_ready):
                skip(offer, "当前阶段暂缓购入不能立即合成的高费同名卡")
                continue
            # 最优先核对能立即到账的升星。高费辅助的对子和单张仍留出人口预算。
            if merging:
                value = 118 if core_two or board.is_core(name) else 100 if name in field else 83
            else:
                value = 94 if core_two else 80 if board.is_core(name) else 58 if name in field else 43
        else:
            if not can_deploy:
                skip(offer, "已满编，留一格供调位")
                continue
            first_output = (not board.front_output_count and _can_deploy_to(board, unit, "front")
                            and (offer.front or board.is_core(name)))
            if board.is_core(name) or first_output:
                value = 145 if board.is_core(name) else 111
                if name == "希露瓦" and plane == 1 and deployed_healer and board.front_output_count:
                    value = 89
            elif preferred:
                key = name in lineup.key_supports
                if holds >= 5 and board.used == board.capacity and name not in targets and not key:
                    skip(offer, "已满编且候补较多，暂缓未设追星目标的角色")
                    continue
                if offer.cost >= 4 and not board.core_ready and board.level is not None and board.level < 5:
                    skip(offer, "主力未成型且人口等级较低，暂缓高费角色")
                    continue
                value = 78 - preferences.index(name)
                if name in lineup.dot and len(field & lineup.dot) < 3:
                    value += 19
                if name in COMBO_SUPPORT and len(field & set(COMBO_SUPPORT)) < 4:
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
        reserve = 0 if value >= 90 else economy
        if offer.cost <= board.gold - reserve:
            choices.append((value, -offer.cost, -offer.column, offer))
        else:
            skip(offer, f"需预留 {reserve} 金币")
    chosen = max(choices, key=lambda option: option[:3], default=(0, 0, 0, None))[3]
    if skipped is not None:
        skipped.update((offer, "本轮优先购买另一张牌") for _, _, _, offer in choices if offer != chosen)
    return chosen


def _spare_to_sell(board: Board) -> bool:
    return any(slot.unit.equipment == 0 for slot in disposable_bench(board))


def search_settled(board: Board) -> bool:
    """攻略「那刻夏二星、花火、四连击都到位且能过战斗，就停搜升级」。核心迟迟升不了二星时，第二位面起一星在场也算；
    小队血量吃紧时不算到位。"""
    lineup = board.lineup
    if lineup is None or not lineup.combo_goal:
        return False
    core_on_front = any(slot.zone == "front" and slot.unit and board.is_core(slot.unit.name) for slot in board.field)
    if not (board.core_ready or core_on_front and _progress(board)[0] >= 2):
        return False
    if board.hp is not None and board.hp <= 55:
        return False
    field = {slot.unit.name for slot in board.field if slot.unit}
    return set(lineup.settle_with) <= field and len(field & lineup.combo) >= lineup.combo_goal


def _copies_short(board: Board, name: str, stars: int) -> int:
    """离目标星级还差几张一星卡：二星要三张，三星要九张。"""
    owned = sum(3 ** ((slot.unit.stars or 1) - 1) for slot in _owned(board, name))
    return max(0, 3 ** (stars - 1) - owned)


def _search_targets(board: Board) -> tuple[tuple[str, int], ...]:
    """刷新商店要找的角色和目标星级。"""
    lineup = board.lineup
    if not lineup.combo_goal or board.hp is not None and board.hp <= 55:
        return lineup.stars
    if not search_settled(board):
        # 开局只搜二星核心、花火和四连击。
        field = {slot.unit.name for slot in board.field if slot.unit}
        wanted = [(lineup.core, 2), *((name, 1) for name in lineup.settle_with)]
        if len(field & lineup.combo) < lineup.combo_goal:
            wanted.extend((name, 1) for name in lineup.preferences if name in lineup.combo and name != lineup.core)
        return tuple(wanted)
    # 停搜升级：新开了人口位才为还没有的关键辅助刷新；人口到三星等级后再按星级目标追星。
    owned = {slot.unit.name for slot in board.slots if slot.occupied and not slot.blocked and slot.unit}
    wanted = []
    if board.used < board.capacity:
        wanted.extend((name, 1) for name in lineup.key_supports if name not in owned)
    if lineup.three_star_level is not None and (board.level or 0) >= lineup.three_star_level:
        # 三星要九张一星卡，后期商店很少再出那刻夏、刻律德菈这类一费卡：差两张以内才为三星刷新，否则只补到二星。
        wanted.extend((name, stars if stars < 3 or _copies_short(board, name, stars) <= 2 else 2)
                      for name, stars in lineup.stars)
    return tuple(wanted)


def _high_refresh(board: Board, price: int, refreshes: int, experience_price: int | None) -> bool:
    if board.gold is None or price < 0 or not board.has_bench_space:
        return False
    plane, node, final = _progress(board)
    urgent = board.hp is not None and board.hp <= 55
    pressure = _quality_pressure(board)
    open_bench = len(board.empty_bench)
    needed = []
    for name, stars in _search_targets(board):
        copies = _owned(board, name)
        can_buy = (open_bench >= 2 or _merge_ready(copies) or not copies and board.used < board.capacity
                   or board.is_core(name) and not board.core_upgraded and _spare_to_sell(board))
        if can_buy and _needs_copy(board, name, stars, copies):
            needed.append((name, copies))
    if not needed:
        return False
    if final and not any(_merge_ready(copies) or not copies for _, copies in needed):
        return False
    core_missing_quality = any(board.is_core(name) for name, _ in needed)
    late_critical = plane == 3 and urgent and pressure >= 2
    limit = 4 if plane >= 2 or node >= 5 else 3
    if final:
        limit = 8
    elif late_critical:
        limit = 8
    elif urgent or core_missing_quality and node >= 5:
        limit = 6
    if board.lineup.combo_goal and not urgent and not _owned(board, board.core):
        # 一张核心都没有时搜牌命中率低，每节点最多刷两次，省下的钱先升人口。
        limit = min(limit, 2)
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
    expand = _upgrade_budget(board, experience_price)
    immediate_merge = any(_merge_ready(copies) and any(s.zone != "bench" for s in copies)
                          for _, copies in needed)
    if expand is not None and board.gold >= expand and (pressure < 3 or _valuable_expansion(board)):
        if not (late_critical and immediate_merge):
            reserve = max(reserve, expand)
    return board.gold >= price + reserve


def off_roster_bench(board: Board) -> tuple[Slot, ...]:
    """阵容外的备战席角色立即出售，不占备战位。部署已先用它们补满空位；第一位面再留一张最能补位的，供升级后上场。
    特殊对象、带装备或星级未读清的卡不在此出售。"""
    if board.lineup is None:
        return ()
    roster = set(board.lineup.preferences)
    outsiders = [slot for slot in board.slots
                 if slot.zone == "bench" and not slot.blocked and slot.unit and slot.unit.name not in roster
                 and slot.unit.name not in SPECIAL and slot.unit.stars is not None and slot.unit.equipment == 0]
    if outsiders and _progress(board)[0] == 1:
        def filler_value(slot):
            return max((slot_priority(board, slot.unit, zone) for zone in ("front", "back")
                        if _can_deploy_to(board, slot.unit, zone)), default=0), -slot.index

        outsiders.remove(max(outsiders, key=filler_value))
    return tuple(outsiders)


def disposable_bench(board: Board, *, kept: dict[Slot, str] | None = None) -> tuple[Slot, ...]:
    if board.lineup is None:
        return ()
    preferred = set(board.lineup.preferences)
    special = SPECIAL | {"昔涟", "砂金·戏浪"}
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


def should_make_shop_space(board: Board, *, kept: dict[Slot, str] | None=None) -> bool:
    if not board.lineup or not board.front_count or board.gold is None:
        return False
    empty = len(board.empty_bench)
    if empty >= 2:
        return False
    candidates = disposable_bench(board, kept=kept)
    if kept is not None:
        kept.update(((slot, '装备未确认为空') for slot in candidates if slot.unit.equipment != 0))
    spare = next((slot for slot in candidates if slot.unit.equipment == 0), None)
    if spare is None:
        return False
    if not board.core_ready and empty == 0:
        return board.gold >= COSTS.get(board.core, 1)
    (plane, _, final) = _progress(board)
    rescue = False
    if plane < 2 and (not rescue) or board.gold < (2 if final or rescue else 7):
        return False
    for (name, target) in board.lineup.stars:
        copies = _owned(board, name)
        if _needs_copy(board, name, target, copies) and (not final or not copies or _merge_ready(copies)):
            return True
    if empty == 0:
        freed = replace(board, slots=tuple((_empty(slot) if slot == spare else slot for slot in board.slots)))
        return bool(deployment(freed))
    return False


def overflow_reserves(board: Board) -> tuple[Slot, ...]:
    deployed = {slot.unit.name for slot in board.slots if slot.zone != "bench" and slot.unit}
    protected = SPECIAL | {board.core, "昔涟", "砂金·戏浪"}
    if board.lineup:
        protected |= {name for name, target in board.lineup.stars if name not in deployed
                      or _needs_copy(board, name, target, _owned(board, name))}
    choices = [
        slot for slot in board.slots
        if (slot.zone == "bench" and not slot.blocked and slot.unit
            and slot.unit.stars in (1, 2) and slot.unit.name not in protected)
    ]
    return tuple(sorted(choices, key=lambda slot: (
        slot.unit.name not in deployed, slot_priority(board, slot.unit, "back"), slot.unit.stars, slot.index
    )))


def equipment_score(board: Board, option: EquipmentOption) -> int:
    unit = option.slot.unit
    # 站位不匹配的不配装；但攻略 guide_front 明确放行的角色（如刻律德菈前期站前台）仍可配装。
    if not _zone_allowed(board, unit, option.slot.zone):
        return 0
    item = option.action.name
    worn = set(option.worn)
    if item in worn and item == "蓄能帆":
        return 0
    imminent = board.hp is not None and board.hp <= 60 or board.stage == board.final_node
    # 多核心：任一 C 标志的真输出核心都走核心配装优先级（board.core 只返回第一个）。辅助 C（output=False）走辅助评分。
    # 不限制 zone：核心也可以是后台输出，站后台时同样要优先拿关键装备。
    core = unit.name in board.cores and unit.is_output
    main_support = unit.name in {"寒鸦", "白露", "星期日", "刻律德菈", "雪衣"}
    sustain = unit.name in board.sustain
    score = 8
    if core:
        if item in DAMAGE:
            score = max(score, 115 if not worn & DAMAGE else 72)
        if unit.name == "那刻夏" and item in {"火力风暴潮", "反螺旋舞步"}:
            score = max(score, 126 if item not in worn else 91)
        if item in SPEED | OPENING:
            score = max(score, 106 if not worn & (SPEED | OPENING) else 67)
        if item in DEFENSE:
            score = max(score, 109 if imminent and not worn & DEFENSE else 69)
        if unit.name == "流萤" and item in {"光速螺旋桨", "反重力皮靴", "星航履"}:
            score = max(score, 124 if not worn & SPEED else 86)
        if unit.name == "希露瓦" and item in {"火力风暴潮", "反螺旋舞步", "蓄能帆", "星航履", "光速螺旋桨"}:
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
    if item in ITEMS[:8]:
        score = min(score, 35)
    if item in worn and item in {"生命之环", "掩体生成枪", "反重力皮靴"}:
        score //= 2
    if not option.action.ingredients:
        score += 8
    return score


def equipment_order(board: Board, options: tuple[EquipmentOption, ...], *, inventory=None,
                    dream_reforge=False) -> tuple[EquipmentOption, ...]:
    """优先执行当前收益最大的配方，给其它角色保留能形成关键装备的材料。"""
    ranks = [(equipment_score(board, option), option, Counter(part for part in option.action.ingredients if part))
             for option in options]
    choices = []
    for score, option, materials in ranks:
        if not score:
            continue
        conflict = max((other_score for other_score, other, other_materials in ranks
                        if other.slot != option.slot and materials.keys() & other_materials.keys()), default=0)
        marginal = score - max(0, conflict - score + 8) // 2
        choices.append((marginal, score, option))
    choices.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return tuple(option for _, _, option in choices)


class ComboAnaxa(StrategyRunner):
    formation = sys.modules[__name__]
    shop_rules = sys.modules[__name__]
    _equipment_order = staticmethod(equipment_order)

    def _play_step(self, frame):
        page = frame.page
        if page != Page.TEA and page in ACTIVE_PAGES:
            self.tea_menu_fallback = None
        if page == Page.MODES:
            expected_mode = self.mode if self.mode_confirmed else None
            if (frame.unfinished_match and frame.menu_mode is not None
                    and (expected_mode is None or frame.menu_mode == expected_mode)):
                return self._resume_saved_match(frame, expected_mode=expected_mode)
            return self._go_back(frame, Page.HOME)
        if page == Page.END_MATCH_CONFIRM:
            return self._cancel_end_match(frame)
        if page == Page.RANK:
            return self._go_back(frame, Page.MODES)
        if page in (Page.REWARD_RECEIPT, Page.REWARD_LIMIT):
            return self._homepage(frame)
        if page == Page.BOARD:
            return self._prepare(frame)
        if page == Page.EMPTY_FRONT:
            return self._click_to(
                frame, lambda f: ui.point(f.empty_front_confirm()),
                lambda f: f.page in PLAY_PAGES - {Page.EMPTY_FRONT},
                "未确认返回棋盘重新部署前台", seconds=5, attempts=2,
            )
        if page == Page.BENCH_FULL:
            return self._free_reward_slot(frame)
        if page == Page.SHOP:
            # 奖励节点有时自动展开商店，先回棋盘重新读阵容和余额。稳定的商品先记下，备战时不必再开一次。
            frame = self._remember_open_shop(frame)
            if frame.page != Page.SHOP:
                return frame
            return self._close_shop(frame)
        if page == Page.TIMED_SHOP:
            return self._expect(lambda f: f.page in PLAY_PAGES - {Page.TIMED_SHOP}, 65,
                                "限时商店结束后未确认货币战争页面")
        if page == Page.RAIL_SHOP:
            return self._rail_shop(frame)
        if page == Page.BLACK_MARKET:
            return self._dismiss_event_overlay(
                frame, lambda f: (12, 12), lambda f: f.page in PREP_OVERLAYS - {page} or f.page == Page.BOARD,
                "关闭黑市商店后未确认返回备战",
            )
        if page in (Page.DETAIL, Page.PARTNER_DETAIL):
            return self._close_detail(frame)
        if page == Page.EQUIPMENT:
            return self._close_equipment(frame)
        if page == Page.INVENTORY_CRAFT:
            return self._close_inventory_craft(frame)
        if page == Page.BATTLE:
            return self._watch_battle(frame)
        if page == Page.CHOICE:
            return self._choose(frame)
        if page == Page.TREASURY:
            return self._claim_treasury(frame)
        if page == Page.DANCE:
            return self._dance(frame)
        if page == Page.RANGER:
            return self._appoint_ranger(frame)
        if page == Page.SVAROG_MODIFICATION:
            return self._choose_special_event(frame)
        if page == Page.DRAGON_CLEANSE:
            return self._choose_dragon_cleanse(frame)
        if page == Page.DRAGON_BOND:
            return self._choose_dragon_bond(frame)
        if page == Page.PREP_COLLAPSED:
            return self._click_to(
                frame, lambda f: ui.point(f.collapsed_preparation) if f.stage == frame.stage else None,
                lambda f: f.page in PREP_OVERLAYS - {page} and f.stage in (None, frame.stage),
                "未确认展开待选择的备战弹层", seconds=8, attempts=1,
            )
        if page in (Page.GARDEN, Page.HACK):
            return self._choose_board_effect(frame)
        if page == Page.HALO_TIP:
            return self._click_to(
                frame, lambda f: (125, 170) if f.page == Page.HALO_TIP else None,
                lambda f: f.page in PLAY_PAGES - {Page.HALO_TIP},
                "未确认重选主角光环提示的转场", seconds=10, attempts=2,
            )
        if page == Page.HALO_INFO:
            tip_area = (640, 164, 1360, 260)
            if frame.has("前往重选", area=tip_area, contains=True):
                return self._click_to(
                    frame, lambda f: ui.point(f.find("前往重选", area=tip_area, contains=True)),
                    lambda f: f.page == Page.HALO_INFO and not f.has("前往重选", area=tip_area, contains=True)
                    or f.page == Page.BOARD,
                    "未确认关闭光环详情内的教学文字", seconds=10, attempts=2,
                )
            return self._click_to(
                frame, lambda f: (1862, 65) if f.page == Page.HALO_INFO else None,
                lambda f: f.page == Page.BOARD or f.page in PREP_OVERLAYS - {Page.HALO_INFO},
                "未从主角光环与奇遇详情返回备战", seconds=10, attempts=2,
            )
        if page == Page.HALO:
            return self._halo(frame)
        if page == Page.HALO_DETAIL:
            return self._close_halo_detail(frame)
        if page == Page.HALO_REPLACE:
            return self._cancel_halo_replacement(frame)
        if page == Page.HALO_MENTOR:
            return self._halo_mentor(frame)
        if page == Page.TEA:
            return self._tea(frame)
        if page in (Page.NODE_RESULT, Page.MATCH_RESULT):
            return self._result_page(frame)
        if page == Page.CONFIRM_FIGHT:
            return self._click_to(
                frame, lambda f: ui.point(f.find("确认", area=(780, 605, 1280, 830))),
                lambda f: f.page in PLAY_PAGES - {Page.BOARD, Page.CHOICE},
                "出战确认后未进入战斗", seconds=22, before_click=self._mark_battle_entry,
            )
        if page == Page.REVEAL:
            previous = frame.reveal_kind
            return self._click_to(
                frame, lambda f: ui.point(f.reveal_button()),
                lambda f: f.page in PLAY_PAGES and (f.page != Page.REVEAL or f.reveal_kind != previous),
                f"{previous}未确认转场", seconds=16,
            )
        recoverable = PLAY_PAGES | {Page.HOME, Page.CONFIRM_FIGHT, Page.DETAIL, Page.PARTNER_DETAIL, Page.EQUIPMENT}
        return self._expect(lambda f: f.page in recoverable, 20, f"货币战争页面未确认（{page.value}）")

    def _prepare(self, frame):
        stage = frame.stage
        if stage and self.pointer_parked_stage != stage:
            self._park_pointer(stage)
        frame = self._settle_board(frame)
        if frame.page != Page.BOARD or frame.stage != stage:
            return frame
        # 对局内读推荐攻略（开新局 1-1、买第一张卡之前）：_settle_board 已用项目自己的
        # 稳定判据等掉「本局奇遇/入场动画」，这里棋盘才真正可操作，书本图标不会被弹窗挡住。
        if self._inmatch_guide_pending and stage == "1-1":
            self._inmatch_guide_pending = False
            frame = self._apply_inmatch_guide(frame)
            if frame.page != Page.BOARD or frame.stage != stage:
                return frame
        if frame.halo_preview():
            # 从光环临时返回的预览棋盘会锁住商店，先恢复主角选择。正常准备页仍先运营。
            frame, board = self._read_board(frame, front_only=True)
            return self._enter_halo(frame, board) if board is not None else frame
        frame, ready = self._collect_preparation_rewards(frame)
        if not ready:
            return frame
        refreshes = self.stage_refreshes.get(stage, 0)
        shop_needed = True
        shop_space_checks = 0
        try_experience = try_disassembly = True

        for _ in range(64 if self.lineup else 40):
            frame, board = self._read_board(frame)
            if board is None or board.stage != stage:
                return frame
            if self.held_deployment is not None and not self.deployment_moves:
                frame = self._recover_deployment(board, CurrencyWarsActionUnready("暂存角色的布阵计划需要重读"))
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                continue
            move = self._next_deployment(board) if (stage, "部署") not in self.deferred_operations else None
            if self.held_deployment is not None and not self.deployment_moves:
                continue
            if move:
                source, destination = move
                if destination.zone == "bench" and len(self.deployment_moves) > 1 and self.held_deployment is None:
                    self.held_deployment = move
                try:
                    frame = self._move(frame, board, source, destination)
                except CurrencyWarsRecoverable as error:
                    if isinstance(error, CurrencyWarsActionUnready) and self.held_deployment == move:
                        # 暂存这一步还没发出输入，角色仍在原位，按普通部署失败恢复。
                        self.held_deployment = None
                    frame = self._recover_deployment(board, error)
                else:
                    if frame.page == Page.BOARD and frame.stage == stage:
                        self.deployment_history.add(self._deployment_layout(board))
                        self.deployment_moves = self.deployment_moves[1:]
                        if not self.deployment_moves:
                            self.held_deployment = None
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                if not board.has_bench_space and move[0].zone == "bench":
                    shop_needed = True
                continue
            # 阵容外的卡不占备战席：部署已先用它们补满空位，其余立即出售（第一位面留一张过渡卡）。
            if (stage, "备战腾位") not in self.deferred_operations and (
                    outsiders := self._reserve_sale_candidates(frame, self.shop_rules.off_roster_bench(board))):
                slot = outsiders[0]
                log.debug(f"{stage}备战席的{slot.unit.name}不在阵容内，出售腾出备战位")
                frame = self._sell_for_space(frame, slot, identified=True)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                shop_needed = True
                continue
            if try_disassembly and (stage, "拆装") not in self.deferred_operations:
                try:
                    disassembled = self._disassemble_for_upgrade(frame, board)
                except CurrencyWarsRecoverable as error:
                    if isinstance(error, CurrencyWarsActionUnready):
                        try_disassembly = False
                    disassembled = self._recover_preparation(stage, "拆装", error)
                if disassembled is not None:
                    frame = disassembled
                    if frame.page != Page.BOARD or frame.stage != stage:
                        return frame
                    continue
            price = frame.experience_cost
            can_merge = board.lineup and self.shop_rules.has_merge_pair(board)
            if ((stage, "备战腾位") not in self.deferred_operations and shop_space_checks < 2
                    and (not shop_needed or not can_merge) and self._should_make_shop_space(board)):
                shop_space_checks += 1
                empty = len(board.empty_bench)
                try:
                    frame = self._free_reward_slot(frame, optional=True, minimum_free=empty + 1)
                except CurrencyWarsRecoverable as error:
                    frame = self._recover_preparation(stage, "备战腾位", error)
                    if frame.page != Page.BOARD or frame.stage != stage:
                        return frame
                    continue
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                if sum(not s.occupied and not s.blocked for s in frame.bench_slots()) > empty:
                    shop_needed = True
                    continue
            if ((stage, "商店") not in self.deferred_operations and shop_needed and board.gold is not None
                    and (board.gold > 0 or board.lineup) and (board.has_bench_space or can_merge)
                    and self._shop_needs_visit(board, refreshes, price)):
                try:
                    frame, refreshes, bought = self._shop(frame, board, refreshes, experience_price=price)
                except CurrencyWarsRecoverable as error:
                    frame = self._recover_preparation(stage, "商店", error)
                    bought = False
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                shop_needed = bought
                continue
            if (try_experience and (stage, "经验") not in self.deferred_operations and frame.find("购买经验", area=ui.BOARD_XP)
                    and self._can_buy_exp(board, price)):
                try:
                    frame = self._buy_exp(frame, board, price)
                except CurrencyWarsRecoverable as error:
                    if isinstance(error, CurrencyWarsActionUnready):
                        try_experience = False
                    frame = self._recover_preparation(stage, "经验", error)
                if frame.page != Page.BOARD or frame.stage != stage:
                    return frame
                shop_needed = (frame.capacity is not None and frame.capacity[1] != board.capacity
                               or board.exp is not None and frame.experience is not None
                               and frame.experience[1] != board.exp[1])
                if (frame.capacity is not None and board.capacity is not None and frame.capacity[1] > board.capacity
                        and (stage, "部署") in self.deferred_operations and self.held_deployment is None):
                    # 升级后人口上限变大，暂缓的部署按新棋盘重新规划一次，备战席的角色可以补上。
                    self.deferred_operations.discard((stage, "部署"))
                    log.info(f"{stage}人口上限提高到 {frame.capacity[1]}，重新规划上阵")
                continue
            break
        else:
            # 达到优化上限后仍可用已经核对的前台出战。先读取最后一次实际操作的结果。
            frame, board = self._read_board(frame)
            if board is None or board.stage != stage:
                return frame
            log.warning(f"{stage}备战优化达到上限，使用当前阵容")

        return self._finish_preparation(frame, board)

    def _finish_preparation(self, frame, board):
        stage = board.stage
        if (self.held_deployment is None
                and (stage, "部署") not in self.deferred_operations and (move := self.formation.anaxa_front_fallback(board))):
            try:
                frame = self._move(frame, board, *move)
            except CurrencyWarsRecoverable as error:
                frame = self._recover_deployment(board, error)
            if frame.page != Page.BOARD or frame.stage != stage:
                return frame
            frame, board = self._read_board(frame)
            if board is None or board.stage != stage:
                return frame
        frame = self._equip(frame, board)
        if frame.page != Page.BOARD or frame.stage != board.stage:
            return frame
        fight = frame.board_advance
        if fight is None or (fight.text == "出战" and not board.front_count):
            raise CurrencyWarsActionUnready("备战结束时未确认可推进按钮或前台角色")
        if fight.text == "出战" and board.used > board.capacity:
            raise CurrencyWarsActionUnready("部署人数仍超过上限")
        if fight.text == "选择主角":
            return self._enter_halo(frame, board)
        return self._advance_board(frame, fight)


    def _shop(self, frame, board, refreshes, *, experience_price=None):
        self.shop_catalog = None
        frame = self._open_shop(frame)
        unavailable_columns = set()
        while frame.page == Page.SHOP:
            frame = self._settle_shop(frame)
            if frame.page != Page.SHOP or frame.stage not in (None, board.stage):
                break
            shop_board = replace(board, gold=frame.gold)
            offers = tuple(offer for offer in frame.offers if offer.column not in unavailable_columns)
            debug = bool(board.lineup and log.logger.isEnabledFor(DEBUG))
            skipped = {} if debug else None
            offer = self.shop_rules.shop_purchase(shop_board, offers, experience_price=experience_price, skipped=skipped)
            if debug:
                selected = f"本轮选中{offer.name}（第 {offer.column + 1} 栏）" if offer else "本轮没有购买计划"
                details = [f"第 {card.column + 1} 栏 {card.name}（{card.stars} 星，{card.cost} 金）{skipped[card]}"
                           for card in offers if card in skipped]
                if not offers:
                    details.append("未识别到商品")
                mode_name = ui.MODE_NAMES.get(self.mode, "模式未确认")
                log.debug(f"货币战争 {mode_name} {board.stage} 商店，" + "；".join([selected, *details]))
            if offer:
                result = self._buy_shop_offer(frame, board, offer, offers, refreshes,
                                             merge_pair=self.shop_rules.merge_purchase(shop_board, offer),
                                             unavailable_columns=unavailable_columns)
                if result[2] is not None:
                    return result
                frame = result[0]
                continue
            price = frame.shop_refresh_price
            if price is None or not self.shop_rules.should_refresh(shop_board, price, refreshes,
                                                            experience_price=experience_price):
                self._remember_catalog(frame, board.stage, offers, refreshes)
                break
            frame, pressed = self._refresh_shop(frame, price, refreshes, board.stage)
            refreshes += int(pressed)
            if pressed:
                unavailable_columns.clear()
        if frame.page == Page.SHOP:
            frame = self._close_shop(frame)
        return frame, refreshes, False

    def _equipment_waiting(self, frame, board, slot):
        """那刻夏策略先给核心和后台主力配装，其余上阵角色留到最终节点或小队生命值偏低时再配。"""
        if self.equipment_focus is None or slot.unit.name in self.equipment_focus:
            return None
        threshold = cw.EQUIPMENT_SPREAD_HP
        if board.stage == board.final_node or board.hp is not None and board.hp < threshold:
            # 不再等核心穿满：她的推荐页可能整局配不上第三件，物品栏里的装备会一直闲置。
            return None
        core = next((s for s in board.field if s.unit and board.is_core(s.unit.name)), None)
        if core is None or frame.card_equipment(core) != 3:
            return f"{board.core}未配满"
        return f"留到最终节点或生命值低于 {threshold} 再配"

    def _equip_team(self, frame, board):
        started = perf_counter()
        rounds = opened_menus = confirmed = 0
        skipped = {}
        try:
            candidates = [slot for slot in board.field if slot.unit and slot.unit.name not in cw.SPECIAL]
            candidates.sort(key=lambda slot: self.formation.slot_priority(board, slot.unit, slot.zone), reverse=True)
            for _ in range(12):
                inventory = frame.inventory_equipment()
                if not inventory:
                    break
                # 单独的简易材料留给后续奖励配对。终局交给游戏推荐的可穿戴项。
                if (board.stage != board.final_node and len(inventory) == 1 and inventory[0][1] in ui.ITEMS[:8]):
                    break
                rounds += 1
                options = []
                tried = None
                applied = False
                for index, slot in enumerate(candidates):
                    if not frame.slot_occupied(slot.point):
                        continue
                    # 已穿满或上一轮已确认无可配的角色不再打开推荐页，原因写进配装跳过日志。
                    if reason := self._equipment_waiting(frame, board, slot) or self._equipment_skip_reason(frame, slot):
                        skipped[slot.unit.name] = reason
                        continue
                    original = frame
                    frame = self._open_equipment(frame, slot)
                    if frame.page != Page.EQUIPMENT:
                        if frame.page != Page.BOARD:
                            return frame
                        continue
                    opened_menus += 1
                    worn = frame.equipped_names()
                    actions = () if frame.equipment_refused() else frame.equipment_actions()
                    if not actions:
                        self._remember_equipment(original, slot)
                    options.extend(EquipmentOption(slot, frame.equipment_option(button), worn) for button in actions)
                    last = tried is None and actions and not self._equipment_ahead(original, board, candidates[index + 1:])
                    best = self._equipment_order(board, tuple(options))[:1] if last else ()
                    if best and best[0].slot == slot:
                        # 后面没有要看的角色，这一页正是本轮首选：就地配装，不必关页再重开。
                        log.debug(f"{board.stage}{slot.unit.name}的推荐页正是本轮首选，就地配装")
                        tried = best[0]
                        frame, applied = self._equip_on_page(frame, original, slot, preferred=tried.action)
                        confirmed += int(applied)
                        if frame.page != Page.BOARD or self.equipment_deferred_stage == board.stage:
                            return frame
                        if applied:
                            break
                        continue
                    frame = self._return_from_equipment(frame)
                    if frame.page != Page.BOARD or frame.stage != original.stage:
                        return frame
                if applied:
                    continue
                choices = tuple(choice for choice in self._equipment_order(board, tuple(options)) if choice != tried)
                if not choices:
                    break
                for choice in choices:
                    # 能执行的选择随材料变化。每次有回执后重新读取全队可合成项。
                    frame, applied = self._equip_once(frame, choice.slot, preferred=choice.action)
                    confirmed += int(applied)
                    if frame.page != Page.BOARD or self.equipment_deferred_stage == board.stage:
                        return frame
                    if applied:
                        break
                if not applied:
                    break
            return frame
        finally:
            mode_name = ui.MODE_NAMES.get(self.mode, "模式未确认")
            log.debug(f"货币战争 {mode_name} {board.stage} 全队配装扫描 {rounds} 轮（打开推荐页 {opened_menus} 次），"
                      f"确认装备更新或扣料 {confirmed} 次，用时 {perf_counter() - started:.2f} 秒")
            self._log_equipment_skips(board.stage, skipped)

    def _enter_halo(self, frame, board):
        available = [slot for slot in board.slots if slot.zone == "front" and slot.occupied and not slot.blocked
                     and (board.stage, slot.point) not in self.halo_excluded
                     and not frame.assigned_halo(slot.point)]
        fronts = [slot for slot in available if slot.unit
                  and slot.unit.name not in self.halo_excluded]
        if not fronts:
            # 姓名或站位标记漏读时，仍能用已占用且未分配光环的真实卡位进入选主角页。
            fronts = [slot for slot in available if slot.unit is None and frame.slot_occupied(slot.point)]
            if not fronts:
                raise CurrencyWarsError("主角光环节点没有可确认的前台角色")
            target = fronts[0]
        else:
            target = max(fronts, key=lambda slot: (
                board.is_core(slot.unit.name),
                slot.unit.is_output,
                self.formation.slot_priority(board, slot.unit, "front")))
        ordered = (target, *(slot for slot in fronts if slot.index != target.index))
        self.halo_candidate = HaloSelection(
            board.stage, tuple((slot, frame.slot_mark(slot.point).copy()) for slot in ordered),
        )
        return self._click_to(
            frame, lambda f: ui.point(f.find("返回主角选择", area=ui.TEA_RETURN)
                                      or f.find("选择主角", area=ui.BOARD_FIGHT)),
            lambda f: f.page == Page.HALO, "未打开主角光环", seconds=18,
        )

    def _halo(self, frame):
        if self.halo_candidate is None:
            return self._return_halo_board(frame)
        frame = self._select_halo_target(frame)
        if frame.page != Page.HALO:
            if frame.page not in (Page.HALO_DETAIL, Page.HALO_REPLACE):
                self.halo_candidate = None
            return frame
        selection = self.halo_candidate
        target, _ = selection.cards[0]

        halos = self.lineup.halos if self.lineup else ()
        if (not any(frame.halo_effect_texts())):
            frame = self._wait(lambda f: f.page == Page.HALO and any(f.halo_effect_texts()), 3) or frame
        stage = self.last_result_stage
        full = (self.last_board is not None and self.last_board.stage == stage
                and self.last_board.used >= self.last_board.capacity)
        allowed = (0, 1)
        retry_refresh = ((stage, "光环刷新") not in self.deferred_operations)
        max_difficulty = 5 if (self.lineup is None and cfg.currencywars_rank_difficulty == "lowest"
                               and target.unit is not None and (target.unit.stars or 0) >= 2) else 0
        effect = frame.halo_effect(allowed=allowed, preferred=halos)
        if self.lineup:
            effect = effect or frame.halo_effect(allow_support=True, preferred=halos)
        refresh_limit = ((10 if self.lineup else 6))
        for attempt in range(refresh_limit):
            index = attempt % 2
            if effect or not retry_refresh:
                break
            refresh = frame.halo_refresh_status()
            if refresh is None or not frame.halo_title(index):
                break
            cost, remaining = refresh
            gold = frame.halo_gold
            reserve = 0 if self.lineup else 5
            if remaining == 0 or gold is None or cost > 0 and gold - cost < reserve:
                break
            try:
                frame = self._refresh_halo(frame, refresh, index)
            except CurrencyWarsRecoverable as error:
                if isinstance(error, CurrencyWarsReceiptTimeout):
                    self.deferred_operations.add((stage, "光环刷新"))
                frame = self._expect(
                    lambda f: f.page in PLAY_PAGES - {Page.HALO_DETAIL},
                    7, "光环刷新后未确认当前页面",
                )
                log.warning(f"暂停光环刷新，读取实际卡片和现有前台：{error}")
                if frame.page != Page.HALO:
                    self.halo_candidate = None
                    return frame
                break
            effect = frame.halo_effect(preferred=halos)
            if self.lineup:
                effect = effect or frame.halo_effect(allow_support=True, preferred=halos)
        effect = (effect or frame.halo_effect(allow_support=True, allowed=allowed, preferred=halos)
                  or frame.halo_effect(max_difficulty=max_difficulty, allowed=allowed, preferred=halos))
        if effect is None and self.lineup:
            # 强制选择且预算已耗尽时，可以接受有明确增益的难度词条。自伤和手动条件仍排除。
            effect = frame.halo_effect(max_difficulty=5, allow_support=True, preferred=halos)

        def advanced(f):
            return f.page in PLAY_PAGES - {Page.HALO} and (f.page != Page.BOARD or not f.halo_preview())

        if effect is None and frame.halo_skip():
            try:
                frame = self._click_to(frame, lambda f: ui.point(f.halo_skip()), advanced,
                                       "跳过主角光环后未确认转场", seconds=8, attempts=1)
            except CurrencyWarsRecoverable as error:
                frame = self._expect(lambda f: f.page == Page.HALO or advanced(f),
                                     5, "跳过光环后未识别当前界面")
                if frame.page == Page.HALO:
                    log.warning(f"跳过光环未推进，尝试选择光环：{error}")
            if frame.page != Page.HALO:
                if frame.page != Page.HALO_REPLACE:
                    self.halo_candidate = None
                return frame
        effect = effect or frame.halo_effect(max_difficulty=5, allow_support=True, allowed=allowed, preferred=halos)

        def option(f, attempt):
            if not selection.same_face(f):
                return None
            if effect is not None:
                _, index, title = effect
                return f.halo_title_label(index) or ui.Label(title.text, ui.HALO_OPTION_POINTS[index])
            choices = f.halo_fallbacks()
            if choices:
                return choices[attempt % len(choices)]
            indices = allowed or (0, 1)
            index = indices[attempt % len(indices)]
            return ui.Label("光环卡片", ui.HALO_OPTION_POINTS[index])

        def confirm(f):
            return ui.point(f.find("确认", area=ui.HALO_CONFIRM)) or (969, 954)

        updated = self._choose_single(
            frame, option, confirm, advanced, "主角光环点选并确认后未转场",
            can_confirm=lambda f, _: selection.same_face(f),
        )
        return self._settle_halo_confirmation(updated)

    def _investment_value(self, effect):
        """衡量能在后续战斗生效的收益，并给高难启动和保命留出优先级。"""
        stage = self.last_result_stage or "1-1"
        plane = int(stage[0])
        hp = self.last_board.hp if self.last_board is not None else None
        under_pressure = hp is not None and hp <= 65
        score = 0
        if re.search(r"敌人难度降低[1-9]", effect):
            score += 13 + 4 * under_pressure
        if re.search(r"我方(?:小队|全体|角色|队友)[^。]{0,25}(?:恢复|回复|获得)[^。]{0,22}能量", effect):
            score += 8
        if "前台1号位" in effect and any(word in effect for word in ("伤害", "生命", "强度")):
            score += 5
        if re.search(r"回复\d+点?小队生命值", effect):
            if "最终首领战结束时" not in effect:
                score += 12 if under_pressure else 6
        if re.search(r"战斗开始\d+行动值后", effect):
            score -= 3 if plane < 3 else 7
        return score

    def _blacklisted_investment_columns(self, frame):
        excluded = INVESTMENT_BLACKLIST
        blocked = set()
        for group in frame.investment_groups:
            for index in group:
                text = "".join(label.text for label in frame.investment_card_texts(index))
                if any(name in text for name in excluded):
                    # 泡泡狼右侧卡片会成组领取，同组另一张也不能代选。
                    blocked.update(group)
                    break
        return blocked

    def _choice_option(self, frame, *, investment_scores=None):
        title = frame.choice
        labels = frame.texts((200, 220, 1735, 835))
        supply_items = (SUPPLY_ITEMS)
        priorities = () if self.lineup is None else self.lineup.preferences
        investment = title == "投资环境" or title in ui.INVESTMENT_CHOICES
        blocked_columns = self._blacklisted_investment_columns(frame) if investment else set()
        catalog_first = investment and (cfg.get_value("currencywars_investment_priority", "strategy") == "catalog")
        uncollected = frame.uncollected_investment_columns - blocked_columns if catalog_first else ()
        environments = ()
        preferred_environment = None
        if title == "补给阶段":
            eligible = [card for card in frame.supply_cards(self.supply_layout) if card[0].text not in cw.SPECIAL
                        and ((card[1]) or card[0].text in priorities)]
            best = min(eligible, key=lambda card: (
                priorities.index(card[0].text) if card[0].text in priorities else len(priorities),
                supply_items.index(card[1]) if card[1] in supply_items else len(supply_items),
                not card[2], card[0].point[0],
            ), default=None)
            return best[0] if best else None
        if title == "投资环境":
            environments = NEUTRAL_ENVIRONMENTS
            if self.lineup:
                environments = ("连击概念股", "人才下沉", "青梅牛马", "银·金·彩", "头彩",
                                "长线利好", "增发货币", "人身意外险")
            for name in (environments):
                if preferred_environment := frame.find(name, area=(210, 360, 1720, 420)):
                    if not uncollected:
                        return preferred_environment
                    break
        if (title in ("请选择主角", "选择主角")):
            for name in (self.lineup.front if self.lineup else ()):
                if label := frame.find(name, area=(350, 235, 1615, 795)):
                    return label
        if title == "遭遇节点":
            area = (215, 250, 1720, 1005)
            digits = "一二三四五六七八九"
            levels = []
            for label in frame.texts(area):
                if match := re.fullmatch(r"遭遇其([一二三四五六七八九1-9])", label.text):
                    number = match[1]
                    levels.append((digits.index(number) + 1 if number in digits else int(number), label))
            if levels:
                return min(levels, key=lambda option: (option[0], option[1].point))[1]
            return (frame.find("普通遭遇", "普通挑战", "稳妥迎战", area=area)
                    or frame.find("离开", "跳过", area=area))
        if title in ui.RECRUIT_CHOICES or title and title == frame.priced_recruitment:
            return min(frame.recruitment_cards, key=lambda label: (
                label.text in cw.SPECIAL,
                priorities.index(label.text) if label.text in priorities else len(priorities),
                label.text not in cw.SUSTAIN, label.point[0],
            ), default=None)
        if title in REWARD_CHOICES:
            if title == "星徽秘典":
                emblems = [label for label in frame.item_cards() if label.text.endswith("星徽")]
                order = (
                    (*self.lineup.emblems, *EMBLEM_PREFERENCES) if self.lineup else EMBLEM_PREFERENCES
                )
                return min(emblems, key=lambda label: (
                    order.index(label.text) if label.text in order else len(order), label.point[0]
                ), default=None)
            area = ui.ITEM_CARD_NAMES if title in (ui.EQUIPMENT_REWARD, ui.AHA_EQUIPMENT_REWARD) else (230, 220, 1750, 839)
            for name in (*priorities, *supply_items):
                if label := frame.find(name, area=area):
                    return label
            if title in ui.ITEM_CHOICES:
                return next(iter(frame.item_cards()), None)

        # 对可选说明逐栏检查；拿不到完整效果时等候可识别选项。
        # 主要匹配显式收益，排除涉及放弃、支付或替换角色的效果。
        scores = []
        catalog_scores = []
        columns = ((195, 700), (700, 1225), (1225, 1740))
        groups = frame.investment_groups if investment else ((0,), (1,), (2,))
        for group in groups:
            if group[0] in blocked_columns:
                continue
            if investment:
                effect = "。".join("".join(label.text for label in frame.investment_card_texts(index))
                                  for index in group)
            else:
                left, right = columns[group[0]]
                column = [label for label in labels if left <= label.point[0] < right]
                effect = "".join(label.text for label in column)
            cost_text = effect.replace("消耗品", "").replace("未损失小队生命值", "")
            if self.lineup is not None and re.search(r"敌人难度降低[1-9]", effect):
                cost_text = cost_text.replace("敌人难度降低", "")
            if any(risk in cost_text for risk in EVENT_RISKS):
                continue
            restricted = any(text in effect for text in INVESTMENT_RESTRICTIONS)
            if self.lineup and restricted:
                continue
            score = sum(word in effect for word in SAFE_BENEFITS)
            if self.lineup:
                score += self._investment_value(effect)
                score += 9 * any(word in effect for word in ("超光速提拔", "脱颖而出", "1费角色升星", "1费角色获得"))
                score += 5 * any(word in effect for word in ("连击星徽", "免费刷新", "初始能量", "小小巨人星徽"))
                score += 4 * any(word in effect for word in ("武装箱", "进阶装备", "立刻获得", "立即获得"))
            score += 2 * any(word in effect for word in ("伤害增幅", "恢复能量", "速度增幅提高"))
            score += 3 * bool(re.search(
                r"我方(?:小队|全体|角色|队友)(?:均|额外|立即|将)?(?:恢复|回复|获得)[^，。！？；]{0,20}能量", effect
            ))
            score += bool(re.search(r"获得(?:\d+|[一二两三四五六七八九十]+)(个|件|金币)", effect))
            score += 3 * any(name in effect for name in priorities)
            if investment_scores is not None:
                investment_scores[group[0]] = score
            if score != 0:
                if investment:
                    index = group[0]
                    card = frame.investment_card_title(index) or ui.Label("投资卡牌", frame.investment_card_point(index))
                else:
                    card = next((label for label in column if 353 <= label.point[1] <= 559), column[0])
                scores.append((score, card))
            if restricted or not uncollected or re.search(
                    r"从商店中移除|交换[^。；]{0,24}(?:生命值|金币)|移除[^。；]{0,24}角色", effect):
                continue
            for index in group:
                if index not in uncollected:
                    continue
                if card := frame.investment_card_title(index):
                    rank = len(environments) - environments.index(card.text) if card.text in environments else 0
                    catalog_scores.append((rank, score, card))
        if catalog_scores:
            return max(catalog_scores, key=lambda option: option[:2])[2]
        return preferred_environment or max(scores, key=lambda option: option[0], default=(0, None))[1]

RUNNER = ComboAnaxa
