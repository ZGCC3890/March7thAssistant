"""按已识别的商店和场上阵容计算购买、刷新与扩编。"""

from dataclasses import replace

from tasks.weekly.currency_wars_catalog import decision
from tasks.weekly.currency_wars_driver import (
    BACK_LEAD, Board, COMBO_SUPPORT, COSTS, Offer, SPECIAL, Slot, Unit, _copies_short, _merge_ready,
    _owned, _progress,
)
from tasks.weekly.currency_wars_strategies._formation import (
    _bench_candidates, _can_deploy_to, _empty, _guards_front, _open_field_count, deployment,
    slot_priority,
)


def shop_purchase(board: Board, offers: tuple[Offer, ...], *, experience_price: int | None = None,
                  skipped: dict[Offer, str] | None = None) -> Offer | None:
    handler = decision(board, "shop_purchase")
    if handler is not None:
        return handler(board, offers, experience_price=experience_price, skipped=skipped)
    if board.gold is None:
        if skipped is not None:
            skipped.update((offer, "金币未确认") for offer in offers)
        return None
    if board.lineup is None:
        return None
    return _high_purchase(board, offers, experience_price, skipped)


def should_refresh(board: Board, price: int, refreshes: int, *, experience_price=None) -> bool:
    handler = decision(board, "should_refresh")
    if handler is not None:
        return handler(board, price, refreshes, experience_price=experience_price)
    if board.lineup is None:
        return False
    return _high_refresh(board, price, refreshes, experience_price)


def _can_expand(board: Board, price: int | None) -> bool:
    handler = decision(board, "_can_expand")
    if handler is not None:
        return handler(board, price)
    if board.lineup and _progress(board)[:2] < board.lineup.level_from:
        return False
    if not (price == 4 and board.level is not None and (board.level < 10) and (board.front_count > 0) and (board.used == board.capacity)):
        return False
    return _open_field_count(board) > 0 or search_settled(board)


def _experience_reserve(board: Board) -> int:
    handler = decision(board, "_experience_reserve")
    if handler is not None:
        return handler(board)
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
    handler = decision(board, "should_buy_exp")
    if handler is not None:
        return handler(board, price)
    budget = _upgrade_budget(board, price)
    return budget is not None and board.gold is not None and board.gold >= budget


def should_probe_exp(board: Board, price: int | None) -> bool:
    handler = decision(board, "should_probe_exp")
    if handler is not None:
        return handler(board, price)
    return board.exp is None and _can_expand(board, price) and (board.gold is not None) and (board.gold >= price + _experience_reserve(board))


def merge_purchase(board: Board, offer: Offer) -> bool:
    handler = decision(board, "merge_purchase")
    if handler is not None:
        return handler(board, offer)
    if board.lineup is None:
        return False
    copies = _owned(board, offer.name)
    return _merge_ready(copies) if offer.stars == 1 else offer.stars == 2 and offer.name == board.core and False


def has_merge_pair(board: Board) -> bool:
    handler = decision(board, "has_merge_pair")
    if handler is not None:
        return handler(board)
    lineup = board.lineup
    if lineup is None:
        return False
    names = lineup.preferences if lineup.combo_goal else tuple((name for (name, _) in lineup.stars))
    return any((_merge_ready(_owned(board, name)) for name in names))


def _high_target(board: Board, name: str, stars: int, copies: tuple[Slot, ...]) -> int:
    handler = decision(board, "_high_target")
    if handler is not None:
        return handler(board, name, stars, copies)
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
    handler = decision(board, "_quality_pressure")
    if handler is not None:
        return handler(board)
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
    handler = decision(board, "_potential_offer")
    if handler is not None:
        return handler(board, offer)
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
    handler = decision(board, "_high_purchase")
    if handler is not None:
        return handler(board, offers, experience_price, skipped)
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
    handler = decision(board, "_high_refresh")
    if handler is not None:
        return handler(board, price, refreshes, experience_price)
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
    handler = decision(board, "should_make_shop_space")
    if handler is not None:
        return handler(board, kept=kept)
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
