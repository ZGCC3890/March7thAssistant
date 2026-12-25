"""默认策略。只根据本轮快照和本局回执选择动作，无需全队姓名。"""

from dataclasses import replace

from tasks.weekly import currency_wars_driver as cw
from tasks.weekly.currency_wars_strategies import _default_policy as ranking
from tasks.weekly.currency_wars_strategies import _guide_policy as choices
from tasks.weekly.currency_wars_strategies._autonomous import RecommendedEquipmentRunner

DISPLAY_NAME = "默认"
ORDER = 0
LINEUP = None


class DefaultStrategy(cw.StrategyNotifications):
    strategy_id = "default"
    display_name = DISPLAY_NAME
    cores = ()
    allow_dual_output = False
    reforgeable_items = frozenset()
    acquired_basic_counts = ()
    restore_halo_preview_first = True

    def __init__(self):
        self.reset_match()

    def reset_match(self):
        self.visited = set()
        self.replaced = {}
        self.duplicates = set()
        self.opening_shop = False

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
        return tuple(f"{s.unit.name} {s.unit.cost or '?'}费 {s.unit.stars or '?'}星" for s in board.field if s.unit)

    def decide_battle(self, board, failed_moves, *, can_retry, returned_to_prep=False):
        reason = "" if board.front_count and board.used <= board.capacity else "前台为空或部署人数超限，停止出战"
        return cw.BattlePlan(None, blocked=reason, summary=f"{board.stage} 默认策略已核对出战阵容")

    def record_deployment(self, stage, move, withdrawn, *, rejected):
        source, target = move
        if rejected and source.zone == "bench":
            self.duplicates.add((stage, source.point))
        if not rejected and withdrawn and withdrawn.evidence and target.point == withdrawn.point:
            self.replaced[stage, withdrawn.evidence.portrait_id, target.point] = withdrawn.unit.stars

    def _layout(self, board, failed):
        by_point = {s.point: s for s in board.slots}
        copies, replaced = {}, set()
        skipped = {(a, by_point[b].zone) for a, b in failed if b in by_point}
        for slot in ranking.default_bench(board):
            if (board.stage, slot.point) in self.duplicates:
                skipped.update((slot.point, zone) for zone in ("front", "back"))
            evidence = slot.evidence
            if not evidence:
                continue
            if evidence.deployed_copy in by_point:
                copies[slot] = by_point[evidence.deployed_copy]
            for (stage, portrait, target), stars in self.replaced.items():
                if (board.stage == stage and evidence.portrait_id == portrait
                        and not (stars and slot.unit.stars and slot.unit.stars > stars)):
                    replaced.add((slot.point, target))
        return copies, skipped, replaced

    @staticmethod
    def _expand(board, price, copies, skipped, deferred, *, overflow=False):
        if ("经验" in deferred or not board.front_count or board.used < board.capacity
                or board.level is None or board.level >= 10 or board.gold is None or not price or price < 0
                or board.experience_price(price) != price or not board.purchases_to_level):
            return None
        expanded = replace(board, capacity=board.capacity + 1)
        if board.used == board.capacity and not ranking.default_deployment(expanded, copies, skipped, overflow=True):
            return None
        count = board.purchases_to_level
        if price * count <= board.gold:
            action = cw.OverflowBuyExpAction if overflow else cw.BuyExpAction
            return action(count, quoted_price=price, budget=count * price)

    @staticmethod
    def _sale(board, copies, blocked, *, make_space, reserved=None, overflow=False):
        action = cw.OverflowSellAction if overflow else cw.SellUnitAction
        for slot in ranking.default_surplus(board, copies, make_space=make_space):
            evidence = slot.evidence
            if (slot != reserved and slot.point not in blocked and evidence and evidence.matches(board.stage, slot)
                    and evidence.copies_checked and not slot.unit.has_halo and not board.is_core(slot.unit.name)
                    and slot.unit.name not in cw.SPECIAL):
                return action(slot, identified=False, anonymous=evidence)

    def decide_overflow(self, state):
        board = state.board
        copies, skipped, _ = self._layout(board, state.failed_moves)
        if move := ranking.default_deployment(board, copies, skipped, overflow=True):
            return cw.OverflowMoveAction(*move)
        if exp := self._expand(board, state.experience_cost, copies, skipped, state.deferred_ops, overflow=True):
            return exp
        return (self._sale(board, copies, state.blocked_points, make_space=True, overflow=True)
                or cw.OverflowAbortAction("未确认可以安全出售的空装候补，停止腾位"))

    def decide_shop(self, state):
        if state.stage == "1-1" and not state.board.front_count and not state.unavailable_columns:
            offers = tuple(o for o in state.offers if o.column not in state.unavailable_columns)
            if offer := ranking.default_front_offer(state.board, offers):
                return cw.BuyShopOfferAction(offer)
            if (not state.refreshes_used and state.refresh_price == 0 and state.free_refresh_visible
                    and state.gold is not None):
                return cw.RefreshShopAction()
        return cw.CloseShopAction()

    def decide_prep(self, state):
        board, stage, deferred = state.board, state.stage, state.deferred_ops
        if state.halo_preview:
            return cw.EnterHaloAction()
        if (state.rewards.can_open_box or state.has_uncollected_rewards) and "武装箱" not in deferred:
            return cw.CollectRewardsAction("box")
        if state.rewards.can_collect_minerals and "晶矿" not in deferred:
            return cw.CollectRewardsAction("minerals")

        copies, skipped, replaced = self._layout(board, state.failed_moves)
        opening = stage == "1-1" and not board.front_count and state.advance_text == "出战"
        move = None
        if "部署" not in deferred:
            move = ranking.default_deployment(board, copies, skipped, replaced=replaced)
            if move:
                source, target = move
                if not target.occupied:
                    return cw.MoveUnitAction(source, target)
                if (board.has_bench_space and source.evidence and target.evidence
                        and source.evidence.matches(stage, source) and target.evidence.matches(stage, target)
                        and source.evidence.copies_checked and (target.point, board.empty_bench[0].point)
                        not in state.failed_moves):
                    empty = replace(target, occupied=False, unit=None, evidence=None)
                    return cw.MoveUnitAction(target, board.empty_bench[0], hold_step=True, remaining=((source, empty),))

        if exp := self._expand(board, state.experience_cost, copies, skipped, deferred):
            return exp
        vacancy = next((s for s in board.slots if s.zone == "front" and not s.occupied and not s.blocked), None)
        retreat = next((s for s in sorted((s for s in board.field if s.unit), key=ranking.default_priority)
                        if not s.blocked and not s.fixed_partner and not s.unit.has_halo
                        and (s.zone == "back" or board.front_count > 1) and (s.point, "bench") not in skipped), None)
        bench = tuple(s for s in board.slots if s.zone == "bench" and not s.blocked and s.unit
                      and s not in copies and (s.point, "front") not in skipped)
        candidate = next((s for s in bench if s.unit.front), None)
        if opening and not candidate:
            # 赠送卡有时漏读站位标记，先让游戏在空前台验证一次。
            candidate = next((s for s in bench if not s.unit.back), None)
        if opening and vacancy and candidate and board.used < board.capacity and "部署" not in deferred:
            return cw.MoveUnitAction(candidate, vacancy)
        full = board.used == board.capacity
        if (board.used > board.capacity or opening and full and candidate) and retreat and board.has_bench_space:
            if "部署" not in deferred:
                return cw.MoveUnitAction(retreat, board.empty_bench[0])
        if board.used > board.capacity:
            if (retreat and not board.has_bench_space and "备战腾位" not in deferred
                    and (sale := self._sale(board, copies, state.blocked_sales, make_space=True, reserved=candidate))):
                return sale
            return cw.BlockPrepAction("部署人数超限且无法安全退场", opening_blocked=stage == "1-1")
        if opening:
            if not vacancy or full and not retreat:
                return cw.BlockPrepAction("开局缺少前台且没有可用部署位", opening_blocked=True)
            if len(board.empty_bench) < (2 if full else 1):
                if "部署" not in deferred and (deploy := ranking.default_deployment(board, copies, skipped, overflow=True)):
                    return cw.MoveUnitAction(*deploy)
                if sale := self._sale(board, copies, state.blocked_sales, make_space=True, reserved=candidate):
                    return sale
                return cw.BlockPrepAction("开局无法安全腾出备战位", opening_blocked=True)
            if not candidate and not self.opening_shop and "商店" not in deferred:
                self.opening_shop = True
                return cw.OpenShopAction()
            return cw.BlockPrepAction("开局缺少可上阵的前台角色，商店补位未成功", opening_blocked=True)

        if "备战腾位" not in deferred and (sale := self._sale(
                board, copies, state.blocked_sales, make_space=bool(move) and not board.has_bench_space,
                reserved=move[0] if move else None)):
            return sale
        bosses = (cw.BOSS_STAGES[state.mode] if state.mode_confirmed else
                  {node for stages in cw.BOSS_STAGES.values() for node in stages})
        if ((not state.fast_mode or stage in bosses) and "配装" not in deferred
                and (state.inventory_layout or state.inventory_items)):
            for slot in sorted((s for s in board.field if s.unit and not s.blocked and not s.fixed_partner),
                               key=ranking.default_priority, reverse=True):
                if (slot.unit.equipment or 0) < 3 and (stage, slot.point) not in self.visited:
                    self.visited.add((stage, slot.point))
                    return cw.ScanRecommendationsAction((slot,))
        if state.advance_text == "选择主角":
            return cw.EnterHaloAction()
        return cw.AdvanceBoardAction()

    def decide_recommendation(self, state):
        for option in state.options:
            if option.executable and option.action.name and (state.board.stage, option.slot.point) in self.visited:
                return cw.EquipRecommendationAction(option, option.action.name)

    def decide_dialog(self, state):
        if state.page == cw.Page.DRAGON_BOND:
            order = choices.DRAGON_BOND_PREFERENCES
            candidates = [c for c in state.cards if c.title in order]
            if candidates:
                chosen = min(candidates, key=lambda c: (not c.active_bond, order.index(c.title)))
                return cw.SelectDialogIndicesAction((chosen.index,))
            if state.fallback_point:
                return cw.ClickDialogPointAction(state.fallback_point, "双龙吟首格")
        return choices.decide_dialog(state, None)

    def halo_review(self, stage):
        return None

    def allow_halo_skip(self, stage):
        return True

    def allow_halo_replacement(self, stage, target, previous=None):
        return False

    def decide_halo_target(self, state):
        eligible = tuple(s for s in (*state.candidates, *state.fallback_unidentified)
                         if s.zone == "front" and s.occupied and not s.blocked and not s.fixed_partner
                         and s.point not in state.excluded | state.assigned_points | state.unknown_assignment_points
                         and not (s.unit and s.unit.has_halo))
        if eligible:
            target = max(eligible, key=lambda s: ranking.default_priority(s) if s.unit else (0, 0))
            return cw.SelectHaloTargetAction(target, target_first=True, allow_anonymous=True,
                                             position_candidates=(target, *(s for s in eligible if s != target)))

    def probe_halo_option(self, state):
        return self.decide_halo_option(state)

    def decide_halo_option(self, state):
        target = state.target
        if (not state.target_verified or not target or target.zone != "front" or state.target_assigned is not False
                or target.point in state.assigned_points or target.unit and target.unit.has_halo):
            return cw.SkipHaloAction()
        full = state.board is None or state.board.used >= state.board.capacity
        allowed = tuple(c for c in state.options if not full or (
            not c.uses_extra_capacity and "额外人口" not in c.unknown))
        for support, limit in ((False, 0), (True, 0), (True, 5)):
            if limit and state.can_skip and not (state.lowest_difficulty and target.unit
                                                 and (target.unit.stars or 0) >= 2):
                break
            ranked = [(score, c) for c in allowed
                      if (score := choices.halo_effect_score(c, support=support, limit=limit)) is not None]
            if ranked:
                return cw.SelectHaloOptionAction(max(ranked, key=lambda entry: entry[0])[1].index, target)
        index = state.attempt_round % 2
        if (not allowed and state.options and state.attempt_round < min(2, state.refresh_limit)
                and any(c.index == index and c.title for c in state.options)
                and state.refresh_price in (0, 1, 2) and state.gold is not None
                and (not state.refresh_price or state.gold - state.refresh_price >= 5)
                and (state.refresh_remaining or 0) > 0):
            return cw.RefreshHaloAction(index)
        if not state.can_skip:
            safe = (c for c in allowed if c.title and c.effect_text and c.difficulty is not None
                    and c.difficulty <= 5 and not any(word in c.effect_text for word in cw.HALO_RISKS))
            if option := min(safe, key=lambda c: (c.difficulty, c.index), default=None):
                return cw.SelectHaloOptionAction(option.index, target)
        return cw.SkipHaloAction()


class DefaultRunner(RecommendedEquipmentRunner):
    free_refresh_only = True
    frame_options = cw.FrameOptions(anonymous_slots=True, review_names=False, verify_gear_icons=False,
                                    read_inventory_cells=False, verify_opening_cards=False, read_card_cost=True)


RUNNER = DefaultRunner
AUTONOMOUS_STRATEGY = DefaultStrategy
