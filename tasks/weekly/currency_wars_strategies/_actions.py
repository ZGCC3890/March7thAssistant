"""L3 自主策略的操作与验收。只执行给定对象和授权，遇到其他页面交回流程。"""

from module.logger import log
from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_driver import NON_CHARACTERS, SPECIAL, Page
from tasks.weekly.currency_wars_s2_card_catalog import S2_HALOS
from tasks.weekly.currency_wars_strategies._facts import employee_name, owned
from tasks.weekly.currency_wars_strategies._workflow import CurrencyWarsUnavailable


class AutonomousActions:
    """复用 StrategyRunner 的输入派发、超时和回执处理。"""

    # 策略可禁止用普通出售动作绕过副本复核，与独立星级识别分别声明。
    three_star_spare_only: frozenset[str] = frozenset()

    def _inspect_worn_halo(self, frame, owner, request):
        frame, actual = self._read_worn_halo(frame, owner, S2_HALOS)
        if request.expected and actual != request.expected:
            raise CurrencyWarsUnavailable(f"{request.owner}光环替换未核实，预期{request.expected}，实读{actual}")
        return frame, actual

    def _open_halo_selection(self, frame):
        return self._click_to(
            frame, lambda f: ui.point(f.find("返回主角选择", area=ui.TEA_RETURN)
                                      or f.find("选择主角", area=ui.BOARD_FIGHT)),
            lambda f: f.page == Page.HALO, "未打开主角光环", seconds=18,
        )

    def _skip_halo(self, frame, advanced):
        return self._click_to(frame, lambda f: ui.point(f.halo_skip()), advanced,
                              "跳过主角光环后未确认转场", seconds=8, attempts=1)

    def _apply_halo_option(self, frame, stage, target, index, title, *, allow_replace, advanced):
        """返回最新页面与是否已派发词条确认。替换授权和离页后的记录由调度方处理。"""
        log.info(f"{stage} [光环对象] 选择{target.unit.name if target.unit else '待识别'}，位置{target.point}")
        frame = self._select_halo_target(frame)
        if frame.page == Page.HALO_REPLACE:
            return self._cancel_halo_replacement(frame), None
        if frame.page != Page.HALO:
            if frame.page != Page.HALO_DETAIL:
                self.halo_candidate = None
            return frame, None

        selection = self.halo_candidate
        updated, confirm_sent = self._choose_catalog_halo(
            frame, selection, index, title, lambda f: f.page == Page.HALO_REPLACE or advanced(f),
        )
        updated = self._settle_halo_confirmation(updated)
        if updated.page == Page.HALO_REPLACE:
            if not (confirm_sent and allow_replace and target.unit and target.unit.has_halo
                    and selection.target == target and selection.selected_face is not None):
                return self._cancel_halo_replacement(updated), None
            updated = self._click_to(
                updated, lambda f: ui.point(f.find("确认", "确定", area=(980, 631, 1370, 720)))
                if f.page == Page.HALO_REPLACE else None, advanced,
                "替换主角光环后未确认转场", seconds=8, attempts=1,
            )
            updated = self._settle_halo_confirmation(updated)

        return updated, confirm_sent

    def _core_sale_ready(self, frame, slot):
        board = self.last_board
        review = self.star_review
        if (not board or board.stage != frame.stage or not review or not review.confirmed
                or review.conflict or review.offer_stage == frame.stage
                or not slot.unit or employee_name(slot.unit.name) != review.name
                or slot.zone != "bench" or slot.unit.has_halo or slot.unit.stars not in (1, 2) or slot.unit.equipment != 0):
            return False

        def matches(candidate):
            identity = self._cached_identity(frame, candidate)
            return (getattr(identity, "name", None) == review.name and frame.slot_occupied(candidate.point)
                    and self._card_stars(frame, candidate) == candidate.unit.stars)

        return matches(slot) and frame.card_equipment(slot) == 0 and any(
            s.point != slot.point and s.unit.stars == 3 and matches(s) for s in owned(board, review.name)
        )

    def _sell_reserve(self, frame, slot, *, identified=False, minimum_price=None,
                      allow_equipped=False, inherit_to=None, as_three_star_spare=False,
                      sale_action=None, board=None):
        if sale_action is not None:
            if (not identified or allow_equipped or inherit_to or as_three_star_spare
                    or not self._special_sale_authorized(frame, board, slot, sale_action, minimum_price)):
                raise CurrencyWarsUnavailable(f"{frame.stage} 未核实特殊角色、原格和单次出售授权")
            return self._force_sell_reserve(frame, slot, excluded_names=NON_CHARACTERS | SPECIAL,
                                            minimum_price=minimum_price, require_empty=True,
                                            sale_action=sale_action, board=board)
        gear = self.autonomous_worn_gear.get((slot.point, slot.unit.name, slot.unit.stars), ()) if slot.unit else ()
        name = employee_name(slot.unit.name) if slot.unit else None
        pending = (frame.stage, slot.point) in self.reserve_sales
        if not pending and name in self.three_star_spare_only and not as_three_star_spare:
            log.warning(f"{frame.stage} 未获授权将{name}作为三星额外副本出售，取消出售")
            return frame, False
        if not pending and as_three_star_spare:
            fresh = self._observe()
            if (fresh.page != frame.page or fresh.stage != frame.stage or fresh.capacity != frame.capacity
                    or not self._core_sale_ready(fresh, slot)):
                log.warning(f"{frame.stage} 未核实另一张三星{name}和空装低星副本，取消出售")
                return fresh, False
            frame = fresh
        return self._force_sell_reserve(frame, slot, excluded_names=NON_CHARACTERS | SPECIAL,
                                        minimum_price=minimum_price, inheritance=(inherit_to, gear),
                                        require_empty=as_three_star_spare or not allow_equipped)
