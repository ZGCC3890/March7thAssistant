"""L4 自主策略调度。以棋盘、弹窗和行为回执为边界，向当前策略请求决策。"""

from dataclasses import replace

from module.logger import log
from tasks.weekly import currency_wars_driver as cw
from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_driver import Page
from tasks.weekly.currency_wars_io import CurrencyWarsRecoverable
from tasks.weekly.currency_wars_strategies._actions import AutonomousActions
from tasks.weekly.currency_wars_strategies._facts import after_move, halo_options, halo_owner, node_result, owned
from tasks.weekly.currency_wars_strategies._workflow import (
    AUTONOMOUS_DIALOGS, MAX_AUTONOMOUS_STEPS, PLAY_PAGES, CurrencyWarsPageBlocked, CurrencyWarsUnavailable,
    CurrencyWarsMoveUnconfirmed, HaloSelection, StrategyRunner,
)


class AutonomousRunner(AutonomousActions, StrategyRunner):
    tracked_employees = ()

    def _reread_autonomous(self, before, stage):
        # 保留暂存原位、肖像和未核实的输入。读到新盘前不能继续旧队列。
        self.slot_cache.clear()
        self.moved_identities.clear()
        self.deployment_moves = ()
        self.deployment_history.clear()
        self.purchased_card = self.shop_catalog = self.last_board = None
        self.autonomous_worn_gear.clear()
        self.autonomous_equip_inventory = None
        self.autonomous_equip_done.discard(stage)
        self.equipment_checks.clear()
        if before.page in (Page.BOARD, Page.BENCH_FULL):
            self._park_pointer(stage)
            return self._stable_preparation(stage, "重新识别")
        return self._observe()

    def _check_pending_move(self, frame, board):
        previous, move, face = self._pending_move_check
        slots = {slot.point: slot for slot in board.slots}
        outcome = self._move_outcome(previous, board, move, slots, interrupted=True, frame=frame, face=face)
        if outcome is None:
            raise CurrencyWarsMoveUnconfirmed(f"{board.stage} 尚未核实{move[0].unit.name}的落点")
        self._pending_move_check = None
        if outcome == "已落位":
            if self.held_deployment != move:
                self._release_move()
            self.preparation_progress += 1
        else:
            self._reject_move(self._deployment_layout(previous), move, outcome)
            if self.held_deployment == move and outcome == "未移动":
                self._release_move()

    def _reset_board_tracking(self):
        super()._reset_board_tracking()
        self.pending_halo_check: cw.HaloReview | None = None

    def _notify_reward(self, stage):
        if stage and self.track_reward_nodes:
            if stage in self._reward_nodes:
                return
            self._reward_nodes.add(stage)
        if reason := self.autonomous_strategy.mark_reward_node(stage):
            log.info(reason)

    def _mark_battle_entry(self):
        super()._mark_battle_entry()
        if self.autonomous_strategy is not None:
            if self.frame.page == Page.BOARD and self.frame.active_reward_node:
                self._notify_reward(self._battle_entry_stage)
            self.autonomous_strategy.mark_battle(self._battle_entry_stage)

    def _verify_merge(self, before, name, *, stars=None):
        if self.autonomous_strategy is not None:
            self.autonomous_strategy.observe_merge(before, name, stars)
        return super()._verify_merge(before, name, stars=stars)

    def _use_autonomous_consumable(self, frame, board, action):
        updated = super()._use_autonomous_consumable(frame, board, action)
        self.autonomous_strategy.record_consumable(action)
        return updated

    def _buy_shop_offer(self, frame, board, offer, offers, refreshes, **kwargs):
        result = super()._buy_shop_offer(frame, board, offer, offers, refreshes, **kwargs)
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
            unavailable = kwargs.get("unavailable_columns") or ()
            review.purchased(board.stage, (o for o in offers if o != offer and o.column not in unavailable))
        if isinstance(result[2], cw.ShopPurchaseReceipt):
            if record := getattr(self.autonomous_strategy, "record_shop_purchase", None):
                record(result[2])
        return result

    def _read_board(self, frame, *, front_only=False, bench_only=False):
        frame, board = super()._read_board(frame, front_only=front_only, bench_only=bench_only)
        policy = self.autonomous_strategy
        if policy is None or front_only or bench_only:
            return frame, board
        review = self.star_review
        if board is None or frame.page != Page.BOARD:
            if review:
                review.low_streak = 0
            return frame, board
        if request := self.pending_halo_check:
            owner = halo_owner(frame, board, request)
            if not owner:
                raise CurrencyWarsUnavailable(f"替换后未确认{request.owner}在场及光环标记，已停止备战")
            frame, actual = self._inspect_worn_halo(frame, owner, request)
            policy.record_worn_halo(request.owner, actual)
            self.pending_halo_check = None
            if frame.page != Page.BOARD or frame.stage != board.stage:
                return frame, None

        check = review.begin(board, self.confirmed_copies.get(review.name)) if review else None
        frame, board = self._verify_board_stars(
            frame, board, require_pair=review.name if check and check.required and not check.paused else None,
            skip_name=review.name if check and check.paused else None)
        self.last_board = board
        if board is None:
            if review:
                review.low_streak = 0
            return frame, None
        if check:
            self.last_board = board = self._finish_star_review(board, review, check)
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
        if check not in self.deferred_operations and (request := policy.halo_review(board.stage)):
            if owner := halo_owner(frame, board, request):
                self.deferred_operations.add(check)
                frame, actual = self._inspect_worn_halo(frame, owner, request)
                policy.record_worn_halo(request.owner, actual)
                if frame.page != Page.BOARD or frame.stage != board.stage:
                    return frame
        assigned = {s.point for s in board.field if (s.unit and s.unit.has_halo) or frame.assigned_halo(s.point)}
        board = replace(board, slots=tuple(
            replace(s, unit=replace(s.unit, has_halo=True)) if s.point in assigned and s.unit else s
            for s in board.slots
        ))
        available = tuple(s for s in board.field if not s.blocked
                          and (s.point not in assigned or self.autonomous_strategy.allow_halo_replacement(board.stage, s))
                          and s.point not in self.halo_excluded and (board.stage, s.point) not in self.halo_excluded
                          and (s.unit.name not in self.halo_excluded if s.unit else frame.slot_occupied(s.point)))
        rear = sorted((s for s in board.slots if s.zone == "back"), key=lambda s: s.index)
        self.halo_candidate = HaloSelection(
            board.stage, tuple((s, frame.slot_mark(s.point).copy()) for s in available),
            board=board, rear_points=tuple((round(960 + (s.point[0] - 960) * 0.694), 760) for s in rear),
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

        def snapshot(f):
            price, remaining = self._halo_refresh_quote(f) or (None, None)
            if (stage, "光环刷新") in self.deferred_operations:
                remaining = 0
            options = halo_options(f, ui.HALO_OPTION_POINTS)
            return cw.HaloSnapshot(
                stage, selection.board, f.halo_gold, refresh_price=price, refresh_remaining=remaining,
                options=options, can_skip=bool(f.halo_skip()),
                attempt_round=self.autonomous_halo_refreshes[stage], candidates=candidates,
            )

        def needs_refresh(f):
            # 只探测是否已有合格词条，不能将无跳过按钮时的强制兜底误当成首选。
            probe = replace(snapshot(f), can_skip=True, probe_only=True)
            return (probe.attempt_round < probe.refresh_limit
                    and not isinstance(self.autonomous_strategy.decide_halo_option(probe), cw.SelectHaloOptionAction))

        frame = self._review_halo(frame, stage, needs_refresh)
        if not self._same_halo_page(frame, stage):
            return frame
        state = snapshot(frame)
        self._autonomous_step(frame, stage)
        action = self.autonomous_strategy.decide_halo_option(state)
        self._emit_autonomous_trace()
        if isinstance(action, cw.RefreshHaloAction):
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
            if target is None:
                named = tuple(s for s in candidates if s.unit)
                unidentified = tuple(s for s in candidates if s.unit is None)
                choice = self.autonomous_strategy.decide_halo_target(
                    cw.HaloTargetSnapshot(stage, selection.board, named, unidentified))
                self._emit_autonomous_trace()
                target = choice.slot if choice else None
            if target is None or target not in candidates:
                raise CurrencyWarsPageBlocked(frame, f"{stage} 光环词条已选定，未核对到可授予的角色")

            if selection.target != target:
                chosen = next(pair for pair in selection.cards if pair[0] == target)
                selection = replace(selection, target=target, selected_face=None,
                                    cards=(chosen, *(pair for pair in selection.cards if pair[0] != target)))
                self.halo_candidate = selection
            title = state.options[action.index].title
            allow_replace = bool(action.replaces and self.autonomous_strategy.allow_halo_replacement(
                stage, target, action.replaces))
            updated, confirm_sent = self._apply_halo_option(
                frame, stage, target, action.index, title, allow_replace=allow_replace, advanced=advanced,
            )
            if confirm_sent is None:
                return updated
            if action.replaces and confirm_sent:
                if not advanced(updated):
                    raise CurrencyWarsUnavailable("替换光环后未确认离开选择界面，保留现场")
                self.pending_halo_check = cw.HaloReview(target.unit.name, title)
            if confirm_sent and advanced(updated):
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
        return updated

    def _advance_autonomous_board(self, frame):
        board = self.last_board
        if board and board.stage == frame.stage and frame.board_advance and frame.board_advance.text == "出战":
            if frame.capacity != (board.used, board.capacity):
                raise CurrencyWarsUnavailable(f"{board.stage} 出战前人口与读盘不符，已保留现场")
            layout = self._deployment_layout(board)
            remaining = (self._prep_round < self.prep_round_limit if self.prep_round_limit is not None
                         else self.autonomous_steps[board.stage] < MAX_AUTONOMOUS_STEPS)
            can_retry = not self.held_deployment and layout not in self._failed_layouts and remaining
            plan = self.autonomous_strategy.decide_battle(board, self._failed_moves(board), can_retry=can_retry)
            if plan.retry_deployment:
                if not can_retry:
                    raise CurrencyWarsUnavailable(f"{board.stage} 出战前部署重试已耗尽，保留现场")
                self._failed_layouts.add(layout)
                self.deployment_history.discard(layout)
                self.deferred_operations.discard((board.stage, "部署"))
                log.info(f"{board.stage} 出战前仍有合法调位，重新读盘部署一次")
                return frame
            if plan.blocked:
                raise CurrencyWarsUnavailable(plan.blocked)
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
        if self._pending_move_check and frame.stage and frame.stage != self._pending_move_check[0].stage:
            raise CurrencyWarsUnavailable("移动回执未确认时节点变化，保留现场")
        if self.held_deployment and not self._move_dialog_slots and frame.page != Page.BOARD:
            return self._resolve_held_dialogs(frame)
        if self._consumable_reward is not None and not self._consumable_reward.matches(frame):
            self._consumable_reward = None
        if self.autonomous_strategy is not None:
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
                return self._run_autonomous_overflow(frame)
            if page == Page.HALO:
                return self._run_autonomous_halo(frame)
            if page == Page.CHOICE:
                # 已选满的补给可能直接确认，不经过 decide_dialog。
                if frame.choice == "补给阶段":
                    self._notify_reward(frame.stage or self.supply_stage or self.last_result_stage)
                return super()._play_step(frame)
            if page in AUTONOMOUS_DIALOGS:
                return self._run_autonomous_dialog(frame)
        return super()._play_step(frame)
