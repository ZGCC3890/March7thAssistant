"""L4 自主策略调度。以棋盘、弹窗和行为回执为边界，向当前策略请求决策。"""

from collections import Counter
from dataclasses import replace

from module.logger import log
from tasks.weekly import currency_wars_driver as cw
from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_driver import Page
from tasks.weekly.currency_wars_io import CurrencyWarsRecoverable
from tasks.weekly.currency_wars_strategies._actions import AutonomousActions
from tasks.weekly.currency_wars_strategies._facts import VisualCards, after_move, halo_options, halo_owner, node_result, owned
from tasks.weekly.currency_wars_strategies._workflow import (
    AUTONOMOUS_DIALOGS, MAX_AUTONOMOUS_STEPS, PLAY_PAGES, CurrencyWarsPageBlocked, CurrencyWarsUnavailable,
    HaloSelection, SlotReadUnready, StrategyRunner,
)


class AutonomousRunner(AutonomousActions, StrategyRunner):
    # 自主策略共用页面调度和回执。入口按需声明识别范围，运营选择由策略负责。
    requires_autonomous_strategy = True
    frame_options = cw.FrameOptions(strict_card_cost=True)
    review_names = catalog_halos = track_enemy_affixes = verify_opening_cards = True
    allow_partial_shop = include_large_reward_orbs = expanded_inventory = True
    track_reward_nodes = enable_rail_shop = track_battle_health = True
    verify_gear_icons = read_inventory_cells = track_supply = True
    decide_mentor = decide_tea_menu = True
    allow_tea_menu_change = False
    craft_confirmation_attempts = 1
    tracked_employees = ()
    regular_sale_exclusions = cw.NON_CHARACTERS
    supply_equipment_icons = ("折叠小刀", "幸运星", "光能电池", "轮滑鞋", "生命之花", cw.RED_DIAMOND, cw.BLUE_DIAMOND)

    def _reread_autonomous(self, before, stage, error=None):
        if error is not None:
            self._run_log.issue("棋盘重读", before, error)
        if before.page not in (Page.BOARD, Page.BENCH_FULL):
            return self._observe()
        pending = self._pending_move_check
        if pending or self.deployment_moves or self.held_deployment:
            affected = ((pending.move,) if pending else self.deployment_moves)
            for slot in (*(self.held_deployment or ()), *(s for pair in affected for s in pair)):
                key = slot.zone, slot.index
                self.slot_cache.pop(key, None)
                self.moved_identities.pop(key, None)
        elif isinstance(error, SlotReadUnready):
            slot = error.slot
            if not error.gear_only:
                self.slot_cache.pop((slot.zone, slot.index), None)
                self.moved_identities.pop((slot.zone, slot.index), None)
                self._forget_autonomous_worn(slot.point)
            self.last_board = None
            scope = "穿戴" if error.gear_only else "身份"
            log.info(f"{stage} 仅重查{slot.point}的{scope}，保留其他卡位和货架记录")
        elif not self._pending_equipment and not self._pending_consumables:
            self.slot_cache.clear()
            self.moved_identities.clear()
            self.purchased_card = self.shop_catalog = self.last_board = None
            self.autonomous_worn_gear.clear()
            self._gear_marks.clear()
            self._gear_corrections.clear()
            for point in tuple(self._failed_gear_reads):
                self._clear_gear_failure(point)
            self.autonomous_equip_inventory = None
            self._invalidate_operation(stage, "配装")
        self._park_pointer(stage)
        return self._stable_preparation(stage, "重新识别")

    def _reset_board_tracking(self):
        super()._reset_board_tracking()
        self._visual_cards = VisualCards()
        self.pending_halo_check: cw.HaloReview | None = None
        self._battle_sequence = 0
        self._battle_sources = set()
        self._pending_health = None
        self._fight_returns = {}
        self._halo_spent = Counter()
        self._previous_halos = {}
        self._last_learner = None
        self._replacement = None

    def _notify_reward(self, stage):
        if not stage or stage in self._reward_nodes:
            return
        self._reward_nodes.add(stage)
        if reason := self.autonomous_strategy.mark_reward_node(stage):
            log.info(reason)

    def _mark_battle_entry(self):
        frame = self.frame
        if self.autonomous_strategy is None or not self.track_battle_health:
            return super()._mark_battle_entry()
        if frame.page == Page.CONFIRM_FIGHT:
            # 中途接管没有战前血量，确认战斗后仍登记本节点。
            stage = frame.stage or self._battle_entry_stage or self.last_result_stage
            hp = None
        elif frame.page == Page.BOARD:
            self._supply_assets = self._reward_assets(frame)
            self._observe_reward_node(frame, frame.stage)
            if not frame.stage or not frame.board_advance or frame.board_advance.text != "出战":
                self._cancel_registration()
                return
            stage, hp = frame.stage, frame.squad_health
        else:
            return
        if not stage or stage in self._reward_nodes or stage in self._battle_sources:
            return
        if self._pending_health and self._pending_health.source_stage == stage:
            return
        super()._mark_battle_entry()
        self._pending_health = cw.BattleHealth(self._battle_sequence + 1, stage,
                                               hp_before=hp if hp is not None and 0 < hp <= 150 else None)

    def _cancel_registration(self):
        self._battle_entry_stage = self._pending_health = None

    def _observe_battle_progress(self, frame):
        pending = self._pending_health
        if not pending or frame.page not in PLAY_PAGES or frame.page == Page.EMPTY_FRONT:
            if frame.page == Page.EMPTY_FRONT:
                self._cancel_registration()
            return
        stage = pending.source_stage
        if stage in self._reward_nodes:
            self._cancel_registration()
            return
        crossed = bool(frame.stage and frame.stage != stage and frame.page not in (
            Page.NODE_RESULT, Page.MATCH_RESULT, Page.BATTLE))
        if pending.battle_id > self._battle_sequence:
            if not crossed and frame.page not in (Page.BATTLE, Page.NODE_RESULT, Page.MATCH_RESULT):
                if frame.page == Page.BOARD and frame.stage == stage:
                    self._cancel_registration()
                return
            self._battle_sequence = pending.battle_id
            self._battle_sources.add(stage)
            self.autonomous_strategy.mark_battle(stage)
        if not self.track_battle_health or pending.hp_before is None:
            self._pending_health = None
            return
        if crossed and (hp := frame.squad_health) is not None and 0 <= hp <= 150:
            self._pending_health = None
            if self.last_board and self.last_board.stage == stage:
                self.last_board = replace(self.last_board, hp=hp)
            if record := getattr(self.autonomous_strategy, "record_battle_health", None):
                record(replace(pending, next_stage=frame.stage, hp_after=hp))

    def _verify_merge(self, before, name, *, stars=None, current=None):
        if self.autonomous_strategy is not None:
            self.autonomous_strategy.observe_merge(before, name, stars)
        return super()._verify_merge(before, name, stars=stars, current=current)

    def _use_autonomous_consumable(self, frame, board, action):
        updated = super()._use_autonomous_consumable(frame, board, action)
        # 令牌打开的选装页仍需核实实际入包，不能在拖动后提前记为本局已用。
        if action.item in cw.PROJECTORS or (action.source_point is None and action.item != cw.FORTUNE_TOKEN):
            self.autonomous_strategy.record_consumable(action)
        return updated

    def _buy_shop_offer(self, frame, board, action, offers, refreshes, **kwargs):
        offer = action.offer
        result = super()._buy_shop_offer(frame, board, action, offers, refreshes, **kwargs)
        if not self.autonomous_strategy or not result[2]:
            return result
        review = self.star_review
        tracked = review is not None and review.matches(offer)
        if tracked and (review.conflict or self.confirmed_copies.get(review.name, 0) >= 9):
            # 商店已否定旧的三星结论，不能从错误的九张继续累加。
            self._change_copies(review.name, None)
        else:
            self._record_purchase(board, offer)
        if tracked:
            catalog = self.shop_catalog
            review.purchased(board.stage, catalog.offers if catalog and catalog.stage == board.stage else ())
        if isinstance(result[2], cw.ShopPurchaseReceipt):
            if record := getattr(self.autonomous_strategy, "record_shop_purchase", None):
                record(result[2])
        return result

    def _read_board(self, frame, *, front_only=False, bench_only=False):
        if self.autonomous_strategy is None:
            return super()._read_board(frame, front_only=front_only, bench_only=bench_only)
        if self.anonymous_slots:
            # 匿名卡位仅复用轻量读盘，不把格位描述当作姓名提交给持牌和装备复核。
            if self.pending_halo_check or self.star_review:
                raise CurrencyWarsUnavailable("匿名读盘无法完成待核实的角色身份或光环检查")
            frame, board = self._read_default_board(frame, bench_only=bench_only)
            if board:
                pending = self._pending_move_check
                if pending and pending.face is not None:
                    source, target = pending.move
                    if (source.evidence and source.evidence.portrait_matches and not frame.slot_occupied(source.point)
                            and frame.slot_occupied(target.point)
                            and self._visual_cards.landed(frame, source, target, pending.face)):
                        self._visual_cards.transfer(frame, source, target)
                if self._return_sent and self.held_deployment and self._held_face is not None:
                    # 回场超时后只核实原位肖像，不再拖动，也不能把新上场的角色当成旧卡。
                    original, temporary = self.held_deployment
                    if (original.evidence and original.evidence.stage == frame.stage
                            and not frame.slot_occupied(temporary.point) and frame.slot_occupied(original.point)
                            and frame.slot_portrait_matches(original.point, self._held_face)):
                        self._visual_cards.transfer(frame, temporary, original, identity=original)
                board = self._visual_cards.observe(frame, board, bench_only=bench_only)
                board = self._experience_board(board, getattr(frame, "experience_cost", None))
            if not front_only and not bench_only:
                self.last_board = board
                if board:
                    self._run_log.board(board, {})
            return frame, board
        if frame.page == Page.BOARD and frame.stage:
            for key in tuple(self._sold_slots):
                if key[0] != frame.stage:
                    del self._sold_slots[key]
            for point, (key, _) in tuple(self._gear_corrections.items()):
                if key[1] != frame.stage:
                    del self._gear_corrections[point]
            for point, (key, _) in tuple(self._failed_gear_reads.items()):
                if key[1] != frame.stage:
                    self._clear_gear_failure(point)
        reads = {} if (not front_only and not bench_only
                       and frame.page == Page.BOARD) else None
        details = {} if reads is not None else None
        frame, board = super()._read_board(frame, front_only=front_only, bench_only=bench_only,
                                           gear_reads=reads, detail_identities=details)
        policy = self.autonomous_strategy
        if self.track_battle_health and policy is not None:
            self._observe_battle_progress(frame)
        if policy is None or front_only or bench_only:
            return frame, board
        review = self.star_review
        if board is None or frame.page != Page.BOARD:
            if review:
                review.low_streak = 0
            return frame, board
        if request := self.pending_halo_check:
            details = None  # 光环检查会另开页面，不能再用之前的详情代替持牌复核。
            owner = halo_owner(frame, board, request)
            if self._replacement:
                stage, target, before, title = self._replacement
                if (board.stage != stage or not owner or target.point != owner.point
                        or target.unit.stars != owner.unit.stars):
                    raise CurrencyWarsUnavailable("替换后未核实光环原角色、原位或星级")
            if not owner:
                raise CurrencyWarsUnavailable(f"替换后未确认{request.owner}在场及光环标记，已停止备战")
            frame, actual = self._inspect_worn_halo(frame, owner, request)
            policy.record_worn_halo(request.owner, actual)
            if self._replacement:
                self._previous_halos[stage, owner.point] = actual
                self._replacement = None
                policy.record_halo_selection(stage, owner, title)
                if record := getattr(policy, "record_halo_replacement", None):
                    record(stage, owner, before, title)
            self.pending_halo_check = None
            if frame.page != Page.BOARD or frame.stage != board.stage:
                return frame, None

        check = review.begin(board, self.confirmed_copies.get(review.name)) if review else None
        frame, board = self._verify_board_stars(
            frame, board, require_pair=review.name if check and check.required and not check.paused else None,
            skip_name=review.name if check and check.paused else None, detail_identities=details)
        self.last_board = board
        if board is None:
            if review:
                review.low_streak = 0
            return frame, None
        if check:
            self.last_board = board = self._finish_star_review(board, review, check)
        if reads:
            frame, board = self._resolve_board_gear(frame, board, reads)
            self.last_board = board
            if board is None:
                return frame, None
        if self._recruit_events:
            self._settle_recruits(board, frame=frame)
        if self.track_supply and self._pending_supply and all(
                not s.occupied or s.blocked or s.unit for s in board.slots):
            pending, self._pending_supply = self._pending_supply, []
            for state, card in pending:
                policy.record_supply_board(state, card, board)
        self._run_log.board(board, self._run_log.board_sources)
        return frame, board

    def _finish_star_review(self, board, review, check):
        name, conflict = review.name, review.conflict
        hidden = review.resolve(check, board, self._star_history.get(name), blade_board=self._blade_board,
                                held=self.held_deployment, returned=self._return_sent)
        if hidden is None:
            return board
        stars = tuple(s.unit.stars for s in owned(board, name))
        if review.low_streak:
            log.info(f"{board.stage} [{name}星级恢复] 初读与复核一致{stars}，折合及历史持牌{check.prior_count}张，"
                     f"稳定{review.low_streak}/2")
        if review.conflict:
            self._star_history.pop(name, None)
            if not check.paused and check.prior_count is None:
                self._expect_copies(name, None)
            evidence = (board.stage, check.prior_count, tuple(n for _, n in check.layout), stars, check.offered)
            if not check.paused:
                self._run_log.issue("星级复核", self.frame, f"{name} 原持牌{check.prior_count}，复核{stars}")
                self._run_log.count("核心复核未决")
                if review.rounds == review.limit:
                    log.warning(f"{board.stage} {name}同一持牌结构复核已达{review.limit}轮，"
                                "等节点、卡位、商店或星标变化后再核对")
                if self._run_log.once("核心冲突", evidence) or not conflict:
                    log.warning(f"{board.stage} {name}星级待核对，原持牌{check.prior_count}，初读{evidence[2]}，"
                                f"复核{stars}，本节点商店出现={check.offered}")
            slots = tuple(self._set_slot_stars(s, None) if s.point in hidden else s for s in board.slots)
            return replace(board, slots=slots)
        review.reset_attempts()
        if conflict:
            log.info(f"{board.stage} [星级复核] {name}星级已复核，三星确认={review.confirmed}，"
                     f"本节点此前未决{self._run_log.node['核心复核未决']}次")
        return board

    def _advance_existing_team(self):
        if self.autonomous_strategy is None:
            return super()._advance_existing_team()
        frame = self._observe()
        if frame.page != Page.BOARD:
            return frame
        if frame.shop_open:
            return self._close_shop(frame)
        if (self._can_review_field(frame) and frame.stage and frame.capacity and not frame.preparation_banner
                and frame.board_advance and frame.board_advance.text == "出战"):
            # 备战席读盘反复失败时，仅复核原场上阵容。不得据此授权买卖、换人或消耗道具。
            field = tuple(frame.field_slots())
            board = cw.Board(frame.stage, None, None, *frame.capacity, None, None, field)
            if board.front_count and board.used and board.used <= board.capacity:
                plan = self.autonomous_strategy.decide_battle(board, frozenset(), can_retry=False)
                if not plan.blocked and not plan.retry_deployment and not plan.return_to_prep_once:
                    self.last_board = board
                    return self._advance_board(frame, frame.board_advance)
        return self._run_autonomous_prepare(frame)

    def _failed_moves(self, board):
        failed = super()._failed_moves(board)
        if self._deployment_retries and board.front_count == 1 and len(board.empty_bench) == 1:
            # 唯一前台撤下后若会回到刚才失败的空前台，先排除无法完成的第二步。
            front = next(s for s in board.field if s.zone == "front")
            parked = after_move(board, front, board.empty_bench[0])
            failed |= frozenset((a, b) for a, b in super()._failed_moves(parked) if b == front.point)
        return failed

    def _enter_autonomous_halo(self, frame, board):
        policy = self.autonomous_strategy
        check = (board.stage, "读取原光环")
        if (self.halo_target_first or check not in self.deferred_operations) and (request := policy.halo_review(board.stage)):
            owner = halo_owner(frame, board, request)
            if owner and self.halo_target_first:
                check = board.stage, f"读取原光环:{owner.point}"
            if owner and check not in self.deferred_operations:
                self.deferred_operations.add(check)
                frame, actual = self._inspect_worn_halo(frame, owner, request)
                policy.record_worn_halo(request.owner, actual)
                if self.halo_target_first:
                    self._previous_halos[board.stage, owner.point] = actual
                if frame.page != Page.BOARD or frame.stage != board.stage:
                    return frame
        assignments = {s.point: True if s.unit and s.unit.has_halo else frame.assigned_halo(s.point)
                       for s in board.field}
        assigned = {point for point, flag in assignments.items() if flag}
        unknown = frozenset(point for point, flag in assignments.items() if flag is None)
        board = replace(board, slots=tuple(
            replace(s, unit=replace(s.unit, has_halo=True)) if s.point in assigned and s.unit else s
            for s in board.slots
        ))
        available = tuple(s for s in board.field if not s.blocked and not s.fixed_partner
                          and s.point not in unknown and (not self.front_only_halo or s.zone == "front")
                          and (s.point not in assigned or self.autonomous_strategy.allow_halo_replacement(board.stage, s))
                          and s.point not in self.halo_excluded and (board.stage, s.point) not in self.halo_excluded
                          and (s.unit.name not in self.halo_excluded if s.unit else frame.slot_occupied(s.point)))
        if self.front_only_halo and not available:
            raise CurrencyWarsUnavailable(f"{board.stage} 未确认可授予光环的前台卡位，停止进入选择页")
        rear = sorted((s for s in board.slots if s.zone == "back"), key=lambda s: s.index)
        self.halo_candidate = HaloSelection(
            board.stage, tuple((s, frame.slot_mark(s.point).copy()) for s in available),
            board=board, assigned_points=frozenset(assigned), unknown_assignment_points=unknown,
            rear_points=tuple((round(960 + (s.point[0] - 960) * 0.694), 760) for s in rear),
        )
        return self._open_halo_selection(frame)

    def _run_autonomous_halo(self, frame):
        selection = self.halo_candidate
        if selection is None:
            return self._return_halo_board(frame)
        if not self._same_halo_page(frame, selection.stage):
            self.halo_candidate = None
            return frame
        stage = selection.stage
        candidates = tuple(s for s, _ in selection.cards)
        excluded = frozenset(s.point for s in selection.board.field
                             if (stage, s.point) in self.halo_excluded) if self.halo_target_first else frozenset()
        if self.halo_target_first:
            if selection.target is None:
                choice = self.autonomous_strategy.decide_halo_target(cw.HaloTargetSnapshot(
                    stage, selection.board, tuple(s for s in candidates if s.unit),
                    tuple(s for s in candidates if not s.unit), excluded=excluded, target_first=True,
                    assigned_points=selection.assigned_points,
                    unknown_assignment_points=selection.unknown_assignment_points))
                self._emit_autonomous_trace()
                if (not isinstance(choice, cw.SelectHaloTargetAction) or choice.slot not in candidates
                        or choice.slot.point in excluded or choice.slot.point in selection.unknown_assignment_points
                        or not choice.slot.unit and not (
                            choice.allow_anonymous and choice.target_first and not choice.strict_identity
                            and choice.slot.zone == "front" and choice.slot.occupied and not choice.slot.blocked
                            and not choice.slot.fixed_partner and choice.slot.point not in selection.assigned_points)):
                    raise CurrencyWarsUnavailable("未获有效光环目标许可，保留选择页")
                positions = choice.position_candidates
                if positions and (choice.strict_identity or not choice.target_first or not self.front_only_halo
                                  or positions[0] != choice.slot or len(set(positions)) != len(positions)
                                  or any(s not in candidates or s.zone != "front" or not s.occupied or s.blocked
                                         or s.fixed_partner or s.point in excluded or s.point in selection.assigned_points
                                         or s.point in selection.unknown_assignment_points
                                         or (s.unit.has_halo if s.unit else not choice.allow_anonymous) for s in positions)):
                    raise CurrencyWarsUnavailable("光环原格名单与授权不符，停止操作")
                chosen = next(pair for pair in selection.cards if pair[0] == choice.slot)
                self.halo_candidate = replace(selection, target=choice.slot, strict_identity=choice.strict_identity,
                                              position_candidates=positions,
                                              selected_face=None, cards=(chosen, *(pair for pair in selection.cards
                                                                                if pair[0] != choice.slot)))
            frame = self._select_halo_target(frame)
            selection = self.halo_candidate
            if not self._same_halo_page(frame, stage):
                return frame
            if not selection or not selection.same_face(frame):
                raise CurrencyWarsUnavailable("光环中央角色未核实，停止评估词条")

        def snapshot(f):
            price, remaining = self._halo_refresh_quote(f) or (None, None)
            if (stage, "光环刷新") in self.deferred_operations:
                remaining = 0
            extra = {}
            if self.halo_target_first:
                if not selection.same_face(f):
                    raise CurrencyWarsUnavailable("光环目标已变化，停止评估词条")
                extra = dict(target=selection.target, target_verified=True, target_first=True,
                             strict_identity=selection.strict_identity, excluded=excluded,
                             refresh_spent=self._halo_spent[stage],
                             assigned_points=selection.assigned_points,
                             target_assigned=bool(selection.target.point in selection.assigned_points
                                                  or selection.target.unit and selection.target.unit.has_halo))
                options = halo_options(f, ui.HALO_OPTION_POINTS, include_effects=not self.catalog_halos)
            else:
                options = halo_options(f, ui.HALO_OPTION_POINTS)
            return cw.HaloSnapshot(
                stage, selection.board, f.halo_gold, refresh_price=price, refresh_remaining=remaining,
                lowest_difficulty=self.lowest_difficulty,
                options=options, can_skip=bool(f.halo_skip()),
                attempt_round=self.autonomous_halo_refreshes[stage], candidates=candidates,
                unknown=frozenset(name for name, missing in (("金币", f.halo_gold is None),
                                  ("刷新报价", price is None), ("余次", remaining is None and price != 2))
                                  if missing), **extra,
            )

        def needs_refresh(f):
            # 只探测是否已有合格词条，不能将无跳过按钮时的强制兜底误当成首选。
            probe = replace(snapshot(f), can_skip=True, probe_only=True)
            if self.halo_target_first:
                probe_only = getattr(self.autonomous_strategy, "probe_halo_option", None)
                return (probe.attempt_round < probe.refresh_limit and
                        (probe_only is None or not isinstance(probe_only(probe), cw.SelectHaloOptionAction)))
            return (probe.attempt_round < probe.refresh_limit
                    and not isinstance(self.autonomous_strategy.decide_halo_option(probe), cw.SelectHaloOptionAction))

        frame = self._review_halo(frame, stage, needs_refresh)
        if not self._same_halo_page(frame, stage):
            return frame
        state = snapshot(frame)
        self._autonomous_step(frame, stage)
        action = self.autonomous_strategy.decide_halo_option(state)
        self._emit_autonomous_trace()
        if isinstance(action, cw.ReselectHaloTargetAction):
            if (not self.halo_target_first or not selection.target or not selection.same_face(frame)
                    or action.previous not in (None, selection.target)):
                raise CurrencyWarsUnavailable("光环改选未核实原目标")
            updated = self._return_halo_board(frame)
            if updated.page != Page.BOARD or updated.stage != stage:
                raise CurrencyWarsUnavailable("光环改选未返回原棋盘")
            self.halo_excluded.add((stage, selection.target.point))
            self.halo_candidate = None
            self._halo_review_stage = None
            return updated
        if isinstance(action, cw.RefreshHaloAction):
            if self.halo_target_first:
                if (state.refresh_price not in (0, 1, 2) or state.refresh_remaining == 0
                        or state.refresh_price != 2 and state.refresh_remaining is None
                        or state.gold is None or state.gold < state.refresh_price
                        or action.index not in (0, 1) or state.attempt_round >= state.refresh_limit
                        or not state.options[action.index].title):
                    raise CurrencyWarsUnavailable("未核实光环刷新报价或余次")
                try:
                    updated = self._refresh_halo(frame, (state.refresh_price, state.refresh_remaining), action.index)
                except CurrencyWarsRecoverable as error:
                    raise CurrencyWarsUnavailable("光环刷新未核实，停止重复消费") from error
                self.autonomous_halo_refreshes[stage] += 1
                self._halo_spent[stage] += state.refresh_price
                if record := getattr(self.autonomous_strategy, "record_halo_refresh", None):
                    record(state, action)
                return updated
            self.autonomous_halo_refreshes[stage] += 1
            try:
                return self._refresh_halo(frame, (state.refresh_price, state.refresh_remaining), action.index)
            except CurrencyWarsRecoverable as error:
                return self._stop_halo_refresh(stage, error)

        def advanced(f):
            return (f.page in PLAY_PAGES - {Page.HALO, Page.HALO_DETAIL, Page.HALO_REPLACE}
                    and (f.page != Page.BOARD or not f.halo_preview()))

        if isinstance(action, cw.SkipHaloAction):
            if not self.autonomous_strategy.allow_halo_skip(stage) or not state.can_skip:
                raise CurrencyWarsUnavailable(f"{stage} 没有可安全授予的光环且不允许跳过，已保留选择界面")
            updated = self._skip_halo(frame, advanced)
        elif isinstance(action, cw.SelectHaloOptionAction):
            target = action.target
            strict = action.strict_identity
            if self.halo_target_first:
                if (target not in (None, selection.target) or action.index not in (0, 1)
                        or strict and not selection.strict_identity):
                    raise CurrencyWarsUnavailable("词条授权与已验证光环目标不符")
                target = selection.target
                strict = selection.strict_identity
            if target is None:
                named = tuple(s for s in candidates if s.unit)
                unidentified = tuple(s for s in candidates if s.unit is None)
                choice = self.autonomous_strategy.decide_halo_target(
                    cw.HaloTargetSnapshot(stage, selection.board, named, unidentified))
                self._emit_autonomous_trace()
                target = choice.slot if choice else None
                strict = strict or bool(choice and choice.strict_identity)
            if target is None or target not in candidates:
                raise CurrencyWarsPageBlocked(frame, f"{stage} 光环词条已选定，未核对到可授予的角色")

            if selection.target != target or strict and not selection.strict_identity:
                chosen = next(pair for pair in selection.cards if pair[0] == target)
                selection = replace(selection, target=target, selected_face=None, strict_identity=strict,
                                    cards=(chosen, *(pair for pair in selection.cards if pair[0] != target)))
                self.halo_candidate = selection
            title = state.options[action.index].title
            allow_replace = bool(action.replaces and self.autonomous_strategy.allow_halo_replacement(
                stage, target, action.replaces))
            if self.halo_target_first and (action.replaces or state.target_assigned) and not (
                    allow_replace and target.unit and target.unit.has_halo and self._previous_halos.get((stage, target.point))
                    == action.replaces and title and title != action.replaces):
                raise CurrencyWarsUnavailable("原光环、目标或替换授权不匹配")
            updated, confirm_sent = self._apply_halo_option(
                frame, stage, target, action.index, title, allow_replace=allow_replace, advanced=advanced,
            )
            if confirm_sent is None:
                return updated
            if action.replaces and confirm_sent:
                if not advanced(updated):
                    raise CurrencyWarsUnavailable("替换光环后未确认离开选择界面，保留现场")
                self.pending_halo_check = cw.HaloReview(target.unit.name, title)
                if self.halo_target_first:
                    self._replacement = stage, target, action.replaces, title
            if confirm_sent and advanced(updated):
                if self.decide_mentor:
                    self._last_learner = target.unit.name if target.unit else None
                if action.replaces:
                    log.info(f"{stage} 已离开光环替换页，回场后核实{action.replaces} → {title}")
                else:
                    self.autonomous_strategy.record_halo_selection(stage, target, title)
                self.shop_catalog = None
                self._run_log.selections.append(f"{stage} 光环 {title}→{target.unit.name if target.unit else target.point}")
                log.info(f"{stage} [光环回执] {title} → {target.unit.name if target.unit else target.point}，"
                         f"已确认转至{updated.page.value}")
        else:
            raise TypeError(f"未知自主光环动作 {action!r}")
        if advanced(updated):
            self.halo_candidate = None
            self.autonomous_halo_refreshes.pop(stage, None)
            if self.halo_target_first:
                self._halo_spent.pop(stage, None)
        return updated

    def _halo_mentor(self, frame):
        if not self.decide_mentor:
            return super()._halo_mentor(frame)
        stage = frame.stage or ""
        attempted = set()
        original = tuple(cw.DialogCard(i, label.text, point=label.point)
                         for i, label in enumerate(frame.mentor_candidates))
        choice = None

        def option(f, attempt):
            nonlocal choice
            if (f.stage not in (None, stage) or tuple(q.text for q in f.mentor_candidates)
                    != tuple(c.title for c in original)):
                return None
            if choice is None:
                state = cw.DialogSnapshot(Page.HALO_MENTOR, f.page.value, stage, self.last_board, original,
                                          attempted_indices=frozenset(attempted), mentor_candidates=original,
                                          learner=self._last_learner)
                result = self.autonomous_strategy.decide_dialog(state)
                self._emit_autonomous_trace()
                if (not isinstance(result, cw.SelectDialogIndicesAction) or len(result.indices) != 1
                        or result.learner not in (None, self._last_learner)
                        or result.indices[0] in attempted or result.indices[0] not in range(len(original))):
                    raise CurrencyWarsUnavailable("从师未获有效候选许可，保留当前页面")
                choice = result.indices[0]
            return f.mentor_candidates[choice]

        def selected(f, point):
            nonlocal choice
            attempted.add(choice)
            choice = None

        def confirm(f):
            return ui.point(f.mentor_confirm()) if attempted and f.stage in (None, stage) else None

        updated = self._choose_single(
            frame, option, confirm, lambda f: f.page == Page.BOARD and not f.halo_preview(),
            "从师选择后未确认返回备战", seconds=6, ready_confirm=confirm, on_select=selected)
        self._last_learner = None
        return updated

    def _advance_autonomous_board(self, frame):
        board = self.last_board
        if self._pending_equipment or self._pending_consumables:
            raise CurrencyWarsUnavailable("出战前仍有未结清的装备或道具，停止推进")
        if frame.board_advance and frame.board_advance.text == "出战":
            if self._pending_move_check or self._move_dialog_slots or self.held_deployment or self.deployment_moves:
                raise CurrencyWarsUnavailable("出战前仍有调位待核实")
            if not board or board.stage != frame.stage:
                raise CurrencyWarsUnavailable("出战前没有同节点已确认的棋盘")
        if board and board.stage == frame.stage and frame.board_advance and frame.board_advance.text == "出战":
            if frame.capacity != (board.used, board.capacity):
                raise CurrencyWarsUnavailable(f"{board.stage} 出战前人口与读盘不符，已保留现场")
            layout = self._deployment_layout(board)
            remaining = self.autonomous_steps[board.stage] < MAX_AUTONOMOUS_STEPS
            can_retry = not self.held_deployment and layout not in self._failed_layouts and remaining
            progress = self.preparation_progress, board.used, board.capacity, board.slots
            previous = self._fight_returns.get(board.stage)
            plan = self.autonomous_strategy.decide_battle(
                board, self._failed_moves(board), can_retry=can_retry, returned_to_prep=previous is not None)
            self._run_log.plan("出战", plan)
            if previous is not None:
                log.info(f"{board.stage} [出战复核] 已返回备战 1 次，{'有进展' if previous != progress else '无进展'}")
            if plan.blocked:
                raise CurrencyWarsUnavailable(plan.blocked)
            if plan.return_to_prep_once:
                if not remaining or previous is not None:
                    raise CurrencyWarsUnavailable("本节点返回备战机会已耗尽")
                self._fight_returns[board.stage] = progress
                log.info(f"{board.stage} [出战复核] 按策略返回备战 1 次，{plan.summary}")
                return frame
            if plan.retry_deployment:
                if not can_retry:
                    raise CurrencyWarsUnavailable(f"{board.stage} 出战前部署重试已耗尽，保留现场")
                self._failed_layouts.add(layout)
                self.deployment_history.discard(layout)
                self.deferred_operations.discard((board.stage, "部署"))
                log.info(f"{board.stage} 出战前仍有合法调位，重新读盘部署一次")
                return frame
            if plan.warning:
                log.warning(plan.warning)
            log.info(plan.summary)
            if plan.blade:
                updated = self._check_blade_empowerment(frame, replace(board, lineup=plan.lineup),
                                                        authorization=plan.blade)
                if updated:
                    return updated
        return super()._advance_autonomous_board(frame)

    def _play_step(self, frame):
        self._run_log.plan_number = 0
        if self.autonomous_strategy is None:
            return super()._play_step(frame)
        self._observe_battle_progress(frame)
        if pending := self._pending_move_check:
            if frame.stage and frame.stage != pending.board.stage:
                raise CurrencyWarsUnavailable("移动回执未确认时节点变化，保留现场")
            if frame.page == Page.BOARD or pending.overflow and frame.page == Page.BENCH_FULL:
                return self._recover_move(frame, pending.board, pending.move, remaining=pending.remaining)
        if frame.page == Page.CONFIRM_FIGHT:
            return super()._play_step(frame)
        if self.held_deployment and not self._move_dialog_slots and frame.page != Page.BOARD:
            return self._resolve_held_dialogs(frame)
        if self._consumable_reward is not None and not self._consumable_reward.matches(frame):
            source = self._consumable_reward
            if source.item == cw.FORTUNE_TOKEN:
                self.deferred_operations.add((source.stage, source.item))
                self._pending_consumables.discard((source.stage, source.item))
                log.warning(f"{source.stage} 好运令牌选装回执中断，未核实入包，本节点暂停使用")
            self._consumable_reward = None
        page = frame.page
        if page == Page.NODE_RESULT:
            result = node_result(frame.stage, frame.node_result_heading, frame.node_result_labels)
            if reason := self.autonomous_strategy.record_node_result(result):
                log.info(reason)
        if page in AUTONOMOUS_DIALOGS or page in (Page.BOARD, Page.BENCH_FULL, Page.HALO):
            self.tea_menu_fallback = None
        if page == Page.BOARD:
            return self._run_autonomous_prepare(frame)
        if page == Page.BENCH_FULL:
            return self._free_reward_slot(frame)
        if page == Page.HALO:
            return self._run_autonomous_halo(frame)
        if page == Page.CHOICE:
            # 已选中的补给可能直接确认，不经过 decide_dialog。
            if frame.choice == "补给阶段":
                self._notify_reward(frame.stage or self.supply_stage)
            return self._choose(frame)
        if page in AUTONOMOUS_DIALOGS:
            return self._run_autonomous_dialog(frame)
        return super()._play_step(frame)


class RecommendedEquipmentRunner(AutonomousRunner):
    """用推荐页配装的自主入口，沿用原有读盘、售卡限制及前台光环流程。"""
    frame_options = cw.FrameOptions(review_names=False, verify_gear_icons=False, read_inventory_cells=False,
                                    verify_opening_cards=False, read_card_cost=False)
    catalog_halos = track_enemy_affixes = False
    allow_partial_shop = include_large_reward_orbs = expanded_inventory = False
    track_reward_nodes = enable_rail_shop = track_battle_health = track_supply = False
    decide_mentor = decide_tea_menu = False
    halo_target_first = front_only_halo = True
    inline_dialog_review = True
    allow_tea_menu_change = True
    regular_sale_exclusions = StrategyRunner.regular_sale_exclusions
    tracked_employees = StrategyRunner.tracked_employees
    supply_equipment_icons = ()
    craft_confirmation_attempts = StrategyRunner.craft_confirmation_attempts
