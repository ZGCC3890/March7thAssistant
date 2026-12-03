"""按已识别的棋盘计算布阵和换位。"""

from collections.abc import Set
from dataclasses import replace

from tasks.weekly.currency_wars_catalog import decision
from tasks.weekly.currency_wars_driver import (
    BACK_LEAD, Board, COMBO_SUPPORT, CORE, EVERNIGHT, Move, Offer, Point, SPECIAL, Slot, Unit, Zone,
)


def slot_priority(board: Board, unit: Unit, zone: Zone) -> int:
    handler = decision(board, "slot_priority")
    if handler is not None:
        return handler(board, unit, zone)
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
    handler = decision(board, "_zone_allowed")
    if handler is not None:
        return handler(board, unit, zone)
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


def _open_seat(board: Board, unit: Unit, row: tuple[Slot, ...]) -> Slot | None:
    handler = decision(board, "_open_seat")
    if handler is not None:
        return handler(board, unit, row)
    open_slots = tuple((slot for slot in row if not slot.occupied and (not slot.blocked)))
    return next(iter(open_slots), None)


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
    handler = decision(board, "deployment")
    if handler is not None:
        return handler(board, overflow=overflow)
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
