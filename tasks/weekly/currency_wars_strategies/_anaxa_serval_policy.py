"""连击那刻夏、寒鸦希露瓦共同采用的 L5 决策。阵容和配装关注名单由入口提供。"""
from collections import Counter

from tasks.weekly import currency_wars_driver as cw
from tasks.weekly.currency_wars_driver import ITEMS, SPECIAL, Lineup
from tasks.weekly.currency_wars_strategies import _guide_policy as guide
from tasks.weekly.currency_wars_strategies._equipment import equipment_order
from tasks.weekly.currency_wars_strategies._formation import (
    anaxa_front_fallback, deployment, slot_priority, stronger_bench_copy,
)
from tasks.weekly.currency_wars_strategies._shop import (
    disposable_bench, has_merge_pair, merge_purchase, off_roster_bench, overflow_reserves,
    shop_purchase, should_buy_exp, should_make_shop_space, should_probe_exp, should_refresh,
)


def _move_plan(moves, failed):
    if not moves or any((s.point, t.point) in failed for s, t in moves):
        return None
    source, target = moves[0]
    hold = target.zone == "bench" and len(moves) > 1
    upgrade = (hold and moves[1][1].point == source.point and moves[1][0].unit is not None
               and moves[1][0].unit.name == source.unit.name)
    return cw.MoveUnitAction(source, target, replacing_same_name=upgrade, hold_step=hold, remaining=moves[1:])


def _experience(board, price, deferred, *, overflow=False):
    if "经验" in deferred:
        return None
    probe = board.exp is None
    if probe:
        if "经验探买" in deferred or not should_probe_exp(board, price):
            return None
    elif not should_buy_exp(board, price):
        return None
    count = 1 if probe else board.purchases_to_level
    action = cw.OverflowBuyExpAction if overflow else cw.BuyExpAction
    return action(count, probe, quoted_price=price, budget=count * price)


def _spare(board, blocked, *, overflow=False):
    choices = disposable_bench(board)
    if board.stage == board.final_node and board.front_count and board.used == board.capacity:
        choices += tuple(s for s in board.slots if s.zone == "bench" and not s.blocked and s.unit
                         and s.unit.stars == 1 and s.unit.name not in SPECIAL | set(board.cores) | {"昔涟", "砂金·戏浪"})
    if overflow:
        choices += overflow_reserves(board)
    return next((s for s in choices if s.point not in blocked and s.unit.equipment == 0), None)


class AnaxaServalPolicy(cw.StrategyNotifications):
    allow_dual_output = True
    reforgeable_items = frozenset()
    acquired_basic_counts = ()
    restore_halo_preview_first = True

    def __init__(self, strategy_id: str, display_name: str, lineup: Lineup, equipment_focus):
        self.strategy_id = strategy_id
        self.display_name = display_name
        self.lineup = lineup
        self.cores = lineup.cores
        self.equipment_focus = equipment_focus
        self.reset_match()

    def reset_match(self):
        self.space_checks = Counter()
        self.equipment_rounds = Counter()
        self.refused = set()
        self.closed_shop = None

    def prioritize_minerals(self, board):
        return False

    def open_box_for_space(self, board):
        return True

    def consume_decision_trace(self):
        return None

    def should_read_equipment(self, slot, inventory):
        return False

    def equipment_restrictions(self):
        return {}

    def is_inherited_equipment(self, name, item):
        return False

    def decide_blade_restore(self, slot, item, remaining, before, after):
        return None

    def decide_inventory_equip(self, state):
        return cw.SkipEquipAction()

    def battle_roster(self, board, worn_gear):
        return tuple(s.unit.name for s in board.field if s.unit)

    def decide_battle(self, board, failed_moves, *, can_retry, returned_to_prep=False):
        reason = ""
        if not board.front_count:
            reason = "出战前未确认前台角色"
        elif board.used > board.capacity:
            reason = "部署人数仍超过上限"
        return cw.BattlePlan(self.lineup, blocked=reason, summary=f"{board.stage} {self.display_name} 已核对出战阵容")

    @staticmethod
    def _shop_key(board, refreshes):
        return board.stage, board.slots, board.level, board.capacity, board.gold, refreshes

    def _needs_shop(self, state):
        catalog, board = state.cached_shop, state.board
        if not catalog or catalog.stage != board.stage or catalog.refreshes != state.refreshes_used:
            # 缺栏不能缓存整批货架。已决定关店时，同一棋盘不再反复开店。
            return self.closed_shop != self._shop_key(board, state.refreshes_used)
        return bool(shop_purchase(board, catalog.offers, experience_price=state.experience_cost)
                    or catalog.refresh_price is not None and should_refresh(
                        board, catalog.refresh_price, catalog.refreshes, experience_price=state.experience_cost))

    def decide_shop(self, state: cw.ShopSnapshot) -> cw.ShopAction:
        offers = tuple(o for o in state.offers if o.column not in state.unavailable_columns)
        board = state.board
        if offer := shop_purchase(board, offers, experience_price=state.experience_cost):
            return cw.BuyShopOfferAction(offer, merge_purchase(board, offer))
        if state.refresh_price is not None and should_refresh(
                board, state.refresh_price, state.refreshes_used, experience_price=state.experience_cost):
            return cw.RefreshShopAction()
        self.closed_shop = self._shop_key(board, state.refreshes_used)
        return cw.CloseShopAction()

    def decide_overflow(self, state: cw.OverflowSnapshot) -> cw.OverflowAction:
        board = state.board
        moves = deployment(board, overflow=True)
        if moves and _move_plan(moves, state.failed_moves):
            return cw.OverflowMoveAction(*moves[0])
        if not state.optional and (exp := _experience(board, state.experience_cost, state.deferred_ops, overflow=True)):
            return exp
        if slot := _spare(board, state.blocked_points, overflow=bool(state.visual_slots)):
            return cw.OverflowSellAction(slot)
        return cw.OverflowAbortAction("没有可确认的空位或允许出售的候补")

    def decide_prep(self, state: cw.PrepSnapshot) -> cw.PrepAction:
        board, stage, deferred = state.board, state.stage, state.deferred_ops
        if state.halo_preview:
            return cw.EnterHaloAction()
        if (state.rewards.can_open_box or state.has_uncollected_rewards) and "武装箱" not in deferred:
            return cw.CollectRewardsAction("box")
        if state.rewards.can_collect_minerals and "晶矿" not in deferred:
            return cw.CollectRewardsAction("minerals")
        if "部署" not in deferred and (plan := _move_plan(deployment(board), state.failed_moves)):
            return plan
        if "备战腾位" not in deferred:
            for slot in off_roster_bench(board):
                if slot.point not in state.blocked_sales:
                    return cw.SellUnitAction(slot)
        if (board.has_bench_space and state.disassembly_tool_ready and state.wrench_point
                and state.wrench_charges and "拆装" not in deferred):
            for source in board.field:
                if (not source.unit or not source.unit.removable_equipment
                        or f"拆装:{source.point}" in deferred or f"已拆装:{source.unit.name}" in deferred):
                    continue
                target = stronger_bench_copy(board, source, preserve_gear=False)
                if target and target.unit.equipment is not None and target.unit.equipment < source.unit.equipment:
                    return cw.DisassembleAction(source, target, purpose="upgrade", tool_point=state.wrench_point)
        merge = has_merge_pair(board)
        needed = "商店" not in deferred and board.gold is not None and self._needs_shop(state)
        if ("备战腾位" not in deferred and self.space_checks[stage] < 2 and (not needed or not merge)
                and should_make_shop_space(board) and (slot := _spare(board, state.blocked_sales))):
            self.space_checks[stage] += 1
            return cw.SellUnitAction(slot)
        if needed and (board.has_bench_space or merge):
            return cw.OpenShopAction()
        if exp := _experience(board, state.experience_cost, deferred):
            return exp
        if "部署" not in deferred and (move := anaxa_front_fallback(board)):
            if plan := _move_plan((move,), state.failed_moves):
                return plan
        bosses = (cw.BOSS_STAGES[state.mode] if state.mode_confirmed else
                  {node for stages in cw.BOSS_STAGES.values() for node in stages})
        if ((not state.fast_mode or stage in bosses) and not state.equip_done
                and "配装" not in deferred and self.equipment_rounds[stage] < 12):
            items = tuple(item for _, item in state.inventory_layout) or state.inventory_items
            if items and not (board.stage != board.final_node and len(items) == 1 and items[0] in ITEMS[:8]):
                slots = tuple(s for s in board.field if s.unit and not s.blocked and not s.fixed_partner
                              and s.unit.name not in SPECIAL and not self.equipment_waiting(board, s))
                if slots:
                    self.equipment_rounds[stage] += 1
                    return cw.ScanRecommendationsAction(tuple(sorted(
                        slots, key=lambda s: slot_priority(board, s.unit, s.zone), reverse=True)))
        if state.advance_text == "选择主角":
            return cw.EnterHaloAction()
        return cw.AdvanceBoardAction()

    def equipment_waiting(self, board, slot):
        if self.equipment_focus is None or slot.unit.name in self.equipment_focus:
            return None
        threshold = cw.EQUIPMENT_SPREAD_HP
        if board.stage == board.final_node or board.hp is not None and board.hp < threshold:
            return None
        core = next((s for s in board.field if s.unit and board.is_core(s.unit.name)), None)
        if not core or core.unit.equipment != 3:
            return f"{board.core}未配满"
        return f"留到最终节点或生命值低于 {threshold} 再配"

    def decide_recommendation(self, state: cw.RecommendedEquipmentSnapshot):
        options = tuple(o for o in state.options if o.executable and o.action.name
                        and (state.board.stage, o) not in self.refused
                        and not self.equipment_waiting(state.board, o.slot))
        ranked = equipment_order(state.board, options)
        if ranked:
            return cw.EquipRecommendationAction(ranked[0], ranked[0].action.name)

    def record_recommendation(self, receipt):
        if receipt.result == "已拒绝":
            self.refused.add((receipt.stage, receipt.action.option))
        elif receipt.result == "已穿戴":
            self.refused.clear()

    def halo_review(self, stage):
        return None

    def allow_halo_skip(self, stage):
        return True

    def allow_halo_replacement(self, stage, target, previous=None):
        return False

    def decide_halo_target(self, state: cw.HaloTargetSnapshot):
        def available(slot):
            return (slot.zone == "front" and slot.occupied and not slot.blocked and not slot.fixed_partner
                    and slot.point not in state.excluded and slot.point not in state.assigned_points
                    and slot.point not in state.unknown_assignment_points
                    and (not slot.unit or not slot.unit.has_halo))

        named = tuple(s for s in state.candidates if s.unit and available(s))
        if named:
            target = max(named, key=lambda s: (
                state.board.is_core(s.unit.name), s.unit.is_output, slot_priority(state.board, s.unit, "front")
            ))
            ordered = (target, *(s for s in named if s != target))
            return cw.SelectHaloTargetAction(target, target_first=True, position_candidates=ordered)
        anonymous = tuple(s for s in state.fallback_unidentified if not s.unit and available(s))
        if anonymous:
            return cw.SelectHaloTargetAction(anonymous[0], target_first=True, allow_anonymous=True,
                                             position_candidates=anonymous)

    def decide_halo_option(self, state: cw.HaloSnapshot):
        target = state.target
        if (not state.target_verified or not target or target.zone != "front" or state.target_assigned is not False
                or target.point in state.assigned_points or target.unit and target.unit.has_halo):
            return cw.SkipHaloAction()
        for support, limit in ((False, 0), (True, 0), (True, 5)):
            if limit:
                index = state.attempt_round % 2
                price, remaining = state.refresh_price, state.refresh_remaining
                if (state.attempt_round < min(10, state.refresh_limit)
                        and any(c.index == index and c.title for c in state.options)
                        and price in (0, 1, 2) and state.gold is not None and state.gold >= price
                        and (remaining is not None and remaining > 0 or price == 2 and remaining is None)):
                    return cw.RefreshHaloAction(index)
            ranked = [(score, c) for c in state.options
                      if (score := guide.halo_effect_score(c, preferred_titles=self.lineup.halos, support=support, limit=limit)) is not None]
            if ranked:
                return cw.SelectHaloOptionAction(max(ranked, key=lambda entry: entry[0])[1].index, target)
        if not state.can_skip:
            safe = (c for c in state.options if c.title and c.effect_text and c.difficulty is not None
                    and c.difficulty <= 5 and not any(word in c.effect_text for word in cw.HALO_RISKS))
            if fallback := min(safe, key=lambda c: (c.difficulty, c.index), default=None):
                return cw.SelectHaloOptionAction(fallback.index, target)
        return cw.SkipHaloAction()

    def probe_halo_option(self, state):
        return self.decide_halo_option(state)

    def decide_dialog(self, state: cw.DialogSnapshot) -> cw.DialogAction:
        return guide.decide_dialog(state, self.lineup)
