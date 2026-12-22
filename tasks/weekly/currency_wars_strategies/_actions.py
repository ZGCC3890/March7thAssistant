"""L3 自主策略的操作与验收。只执行给定对象和授权，遇到其他页面交回流程。"""

from collections import Counter
from dataclasses import replace

import numpy as np

from module.logger import log
from tasks.weekly import currency_wars_driver as cw
from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_driver import NON_CHARACTERS, SPECIAL, Page
from tasks.weekly.currency_wars_s2_card_catalog import S2_HALOS
from tasks.weekly.currency_wars_io import CurrencyWarsRecoverable
from tasks.weekly.currency_wars_strategies._facts import employee_name, owned, recipe_matches
from tasks.weekly.currency_wars_strategies._workflow import (
    PREP_OVERLAYS, CurrencyWarsReceiptTimeout, CurrencyWarsUnavailable, synthesis_drop_point,
)


class AutonomousActions:
    """复用 StrategyRunner 的输入派发、超时和回执处理。"""

    # 策略可禁止用普通出售动作绕过副本复核，与独立星级识别分别声明。
    three_star_spare_only: frozenset[str] = frozenset()

    @staticmethod
    def _equipment_board(frame, board):
        return (frame.page == Page.BOARD and frame.stage == board.stage
                and frame.capacity == (board.used, board.capacity))

    def _same_equipment_owner(self, frame, board, slot, portrait):
        return (self._equipment_board(frame, board) and slot in board.slots and slot.occupied
                and not slot.blocked and not slot.fixed_partner and slot.unit and slot.unit.stars in (1, 2, 3)
                and slot.point not in frame.locked_bench_slots | frame.black_hole_slots
                and frame.slot_occupied(slot.point) and frame.slot_portrait_matches(slot.point, portrait)
                and self._card_stars(frame, slot) == slot.unit.stars)

    def _settle_equipment(self, frame):
        """已派发的拆装、合成确认或重铸跨弹层保留原账，回场先结清。"""
        stage, verify = self._pending_equipment
        receipt = None

        def settled(f):
            nonlocal receipt
            if f.page in PREP_OVERLAYS:
                return True
            if f.page == Page.BOARD and f.stage == stage:
                receipt = verify(f)
            return receipt is not None

        updated = frame if settled(frame) else self._wait(settled, 6)
        if updated is None:
            raise CurrencyWarsUnavailable(f"{stage} 装备已操作，尚未核实全部实物变化，停止后续操作")
        if receipt is None:
            return updated
        self._pending_equipment = None
        action = receipt.action
        if isinstance(action, cw.DisassembleAction):
            self._forget_autonomous_worn(action.slot.point)
            if action.inherit_to:
                if warning := self.autonomous_strategy.record_disassembly(action.inherit_to, receipt.gained):
                    log.warning(warning)
        elif isinstance(action, cw.ReforgeItemAction):
            if record := getattr(self.autonomous_strategy, "record_reforge", None):
                record(action.item)
        self._equipment_progress(receipt)
        return updated

    def _disassemble_authorized(self, frame, board, action):
        source, target = action.slot, action.replacement
        purpose = action.purpose or ("refit" if action.same_owner_refit else None)
        unit = source.unit
        if (self._pending_equipment or not unit or not unit.removable_equipment
                or not self._equipment_board(frame, board) or source not in board.slots
                or target and (target not in board.slots or not target.unit)
                or action.same_owner_refit and purpose != "refit"):
            raise CurrencyWarsUnavailable("拆装来源、接收对象或前次回执未核实")
        if purpose == "refit":
            allowed = target in (None, source) and action.inherit_to in (None, unit.name)
        elif purpose == "upgrade":
            allowed = (source in board.field and target and target.zone == "bench"
                       and unit.name == target.unit.name and unit.stars and target.unit.stars
                       and unit.stars < target.unit.stars and target.unit.equipment is not None
                       and unit.equipment > target.unit.equipment and action.inherit_to in (None, unit.name))
        elif purpose == "reclaim":
            allowed = source.zone == "bench" and target is None and not action.inherit_to
        else:
            allowed = (purpose == "transfer" and target and target != source
                       and action.inherit_to == target.unit.name)
        worn = self.autonomous_worn_gear.get((source.point, unit.name, unit.stars))
        items = Counter(action.expected_worn) - Counter(action.retained)
        tool = frame.disassembly_tool()
        charges = frame.wrench_charges(tool) if tool else None
        if (not allowed or not worn or len(worn) != unit.equipment or Counter(worn) != Counter(action.expected_worn)
                or items.total() != unit.removable_equipment or len(action.retained) + items.total() != len(worn)
                or not charges or charges < max(1, action.min_charges)):
            raise CurrencyWarsUnavailable("拆装目的、原穿戴、预留件或扳手余次不符，未拖动")
        face = frame.slot_mark(source.point)
        receiver = frame.slot_mark(target.point) if target and source != target else None
        x, y = tool
        area = x - 24, y - 24, x + 28, y + 36
        image = frame.crop(area).copy()
        layout = self._inventory_equipment(frame)
        expected = Counter(n for _, n in layout) + items

        def locate(f):
            if (not self._pending_equipment and self._same_equipment_owner(f, board, source, face)
                    and f.disassembly_tool() == tool and f.wrench_charges(tool) == charges
                    and np.array_equal(f.crop(area), image) and f.card_equipment(source) == len(worn)
                    and (not self.verify_gear_icons or self._worn_matches(f, source, worn))
                    and (receiver is None or self._same_equipment_owner(f, board, target, receiver)
                         and f.card_equipment(target) == target.unit.equipment)
                    and self._inventory_equipment(f) == layout):
                return tool, source.point

        def verify(f):
            if (self._same_equipment_owner(f, board, source, face)
                    and f.card_equipment(source) == len(action.retained)
                    and (receiver is None or self._same_equipment_owner(f, board, target, receiver)
                         and f.card_equipment(target) == target.unit.equipment)
                    and Counter(n for _, n in self._inventory_equipment(f)) == expected):
                return cw.EquipmentReceipt(board.stage, action, gained=tuple(items.elements()))

        def dispatched():
            self._pending_equipment = board.stage, verify

        updated = self._drag_to(frame, locate, lambda f: f.page in PREP_OVERLAYS
                                or self._pending_equipment is not None and verify(f) is not None,
                                "未确认拆装并完整回包", attempts=1, seconds=8, track_control=False,
                                require_same_points=True, before_drag=dispatched)
        return self._settle_equipment(updated) if self._pending_equipment else updated

    @staticmethod
    def _craft_receipt(stage, action, before, after, confirmed):
        consumed, gained = before - after, after - before
        parts = Counter(action.ingredients)
        if (len(action.ingredients) != 2 or not all(action.ingredients) or parts - before
                or gained.total() != 1 or not consumed <= parts or not 1 <= consumed.total() <= 2):
            return None
        product = next(iter(gained))
        if not product or (product != action.result and (not confirmed or product != action.substitute)):
            return None
        if consumed == parts or confirmed:
            return cw.EquipmentReceipt(stage, action, tuple(consumed.elements()), (product,))

    def _board_pair(self, frame, board, action):
        craft = isinstance(action, cw.CraftEquipmentAction)
        stage = board.stage
        if self._pending_equipment or not self._equipment_board(frame, board) or frame.synthesis_buttons:
            raise CurrencyWarsUnavailable("背包操作前棋盘、预览或前次回执未核实")
        layout = self._inventory_equipment(frame)
        before = Counter(n for _, n in layout)
        if craft:
            points = action.source_cells
            if not points:
                remaining = Counter(action.ingredients)
                for point, item in layout:
                    if remaining[item]:
                        points += (point,)
                        remaining[item] -= 1
            if (len(points) != 2 or len(set(points)) != 2 or not action.result
                    or not recipe_matches(action.ingredients, tuple(dict(layout).get(p) for p in points))):
                raise CurrencyWarsUnavailable("合成缺少两个独立且匹配配方的实物格")
            start, end = sorted(points)
        else:
            start, end = action.furnace, action.source_cell
            charges = frame.reforge_charges
            if (not start or not end or (end, action.item) not in layout or action.item not in cw.BASIC
                    or start != frame.smelting_furnace or max(abs(a - b) for a, b in zip(start, end)) <= 55
                    or (charges is None and (not action.allow_icon_only or action.min_charges > 1))
                    or charges is not None and (charges < max(1, action.min_charges)
                                                or frame.reforge_tool() != start)):
                raise CurrencyWarsUnavailable("重铸炉位、基础件或最低次数未核实")
            boxes = self._box_count(frame)
            seats = {s.point for s in frame.bench_slots() if not s.occupied and not s.blocked}

        def verify(f, confirmed=True):
            if not self._equipment_board(f, board) or f.synthesis_buttons:
                return None
            after = Counter(n for _, n in self._inventory_equipment(f))
            if craft:
                return self._craft_receipt(stage, action, before, after, confirmed)
            if (before - after != Counter((action.item,))
                    or charges is not None and f.reforge_charges != charges - 1):
                return None
            added = after - before
            if added.total() == 1 and set(added) <= cw.BASIC:
                return cw.EquipmentReceipt(stage, action, (action.item,), tuple(added))
            if not added and self._box_count(f) == boxes + 1:
                buttons = [q for q in f.texts(ui.BENCH_BOX) if q.text == "开启"]
                if any(s.point in seats and s.occupied and any(abs(q.point[0] - s.point[0]) < 35 for q in buttons)
                       for s in f.bench_slots()):
                    return cw.EquipmentReceipt(stage, action, (action.item,), new_box=True)

        def locate(f):
            if (not sent and self._equipment_board(f, board) and not f.synthesis_buttons
                    and self._inventory_equipment(f) == layout):
                if craft:
                    return start, synthesis_drop_point(end)
                if (f.smelting_furnace == start and f.reforge_charges == charges
                        and (charges is None or f.reforge_tool() == start)):
                    return start, end

        def submitted():
            self._pending_equipment = stage, verify

        def dispatched():
            nonlocal sent
            sent = True
            if not craft:
                submitted()

        def preview(f):
            return craft and f.page == Page.BOARD and f.stage == stage and f.synthesis_buttons

        def interrupted(f):
            key = stage, action.key, layout
            if key in self._pair_interruptions:
                raise CurrencyWarsUnavailable("合成预览连续被打断，停止重复派发")
            self._pair_interruptions.add(key)
            return f

        for attempt in range(2):
            sent = False
            updated = self._drag_to(
                frame, locate, lambda f: f.page in PREP_OVERLAYS or sent and (preview(f) or verify(f, False)),
                "合成预览或重铸产物未确认", seconds=12, attempts=1, track_control=False,
                require_same_points=True, before_drag=dispatched)
            if not craft:
                return self._settle_equipment(updated) if sent else updated
            if updated.page in PREP_OVERLAYS:
                return interrupted(updated)
            if not preview(updated):
                receipt = verify(updated, False)
                if not sent or not receipt:
                    raise CurrencyWarsUnavailable("未确认合成实物变化")
                self._equipment_progress(receipt)
                return updated
            if recipe_matches(action.ingredients, updated.synthesis_materials):
                updated = self._click_to(
                    updated, lambda f: f.synthesis_buttons[1] if preview(f)
                    and recipe_matches(action.ingredients, f.synthesis_materials) else None,
                    lambda f: f.page in PREP_OVERLAYS or self._pending_equipment and verify(f),
                    "合成确认后未核实材料和产物", seconds=6, attempts=1, before_click=submitted)
                return self._settle_equipment(updated) if self._pending_equipment else interrupted(updated)
            frame = self._clear_prep_preview(updated, stage)
            if frame.page in PREP_OVERLAYS:
                return interrupted(frame)
            if (attempt or not action.allow_reverse_once or start[0] == end[0] == ui.INVENTORY_COLUMNS[0]
                    or not self._equipment_board(frame, board) or self._inventory_equipment(frame) != layout):
                raise CurrencyWarsUnavailable("合成预览错误已取消，无安全换向许可")
            start, end = end, start

    def _equip_directed(self, frame, board, action, worn):
        """定向一次只授权一个原格和一张卡。未知结果绝不能作为拒绝重投。"""
        mode, slot, item = action.acceptance, action.slot, action.item or None
        stage = board.stage
        unknown = mode == cw.EquipAcceptance.UNKNOWN_ITEM
        chip = mode == cw.EquipAcceptance.CHIP
        dice = mode == cw.EquipAcceptance.DICE
        basic = mode == cw.EquipAcceptance.LAST_BASIC
        emblem = action.emblem or action.active_bond is not None
        count = slot.unit.equipment if slot.unit else None
        if (not self._equipment_board(frame, board) or slot not in board.slots or slot.blocked
                or count not in (0, 1, 2, 3) or count == 3 and not chip
                or mode is not None and not isinstance(mode, cw.EquipAcceptance)
                or dice and count or unknown != (item is None) or emblem and mode is not None
                or item in cw.BASIC and not basic and (mode is not None or count or emblem)
                or action.active_bond == "" or self._pending_equipment):
            raise CurrencyWarsUnavailable("定向穿戴的格位、目标或验收类型不符")
        cells = tuple(c for c in frame.inventory_cells if c.occupied)
        origin = action.source_cell
        source = next((c for c in cells if c.point == origin), None)
        stock = Counter(c.item for c in cells)
        if (not origin or not source or source.item != item or unknown and not source.comparable
                or basic and (item not in cw.BASIC or sum(stock[n] for n in cw.BASIC) != 1)
                or (basic or action.expected_worn or action.same_owner_refit) and (
                    len(action.expected_worn) != count or not all(action.expected_worn)
                    or Counter(action.expected_worn) != Counter(worn))):
            raise CurrencyWarsUnavailable("原格、装备图标、原穿戴或末件许可未核实")
        face = frame.slot_mark(slot.point)
        expected = stock - Counter((item,))
        bond = action.active_bond
        active = frame.active_bond_count(bond) if bond else None
        if bond and active is None:
            raise CurrencyWarsUnavailable("未确认原激活数量，不能派发星徽")
        sent = cleared = refused = False
        previous = last = None
        retry = bool(action.allow_retry_once and item and stock[item] == 1 and mode is None and not emblem)

        def unchanged(f):
            return (self._same_equipment_owner(f, board, slot, face)
                    and f.card_equipment(slot) == count
                    and (not bond or f.active_bond_count(bond) == active)
                    and tuple(c for c in f.inventory_cells if c.occupied) == cells
                    and (not unknown or f.same_inventory_item(origin, frame))
                    and (not (basic or action.expected_worn) or not count or (
                        self._worn_matches(f, slot, worn) if self.verify_gear_icons
                        else Counter(f.field_equipment(slot)) == Counter(worn))))

        def locate(f):
            nonlocal cleared
            if not sent and unchanged(f):
                if emblem:
                    cleared = not f.equipment_refused()
                return origin, slot.point

        def dispatched():
            nonlocal sent
            sent = True

        def received(f):
            nonlocal previous, last, refused, cleared
            if not sent:
                return False
            previous, last = last, f
            if not self._same_equipment_owner(f, board, slot, face):
                return False
            if emblem:
                if not f.equipment_refused():
                    cleared = True
                elif cleared and unchanged(f):
                    refused = True
                    return True
            current = Counter(c.item for c in f.inventory_cells if c.occupied)
            if current != expected:
                return False
            if bond:
                return f.active_bond_count(bond) == active + 1
            return chip or f.card_equipment(slot) == (3 if dice else count + 1)

        def notify(result, evidence):
            receipt = cw.EmblemReceipt(result, slot, item, stage, (evidence,))
            self.autonomous_strategy.record_emblem_receipt(receipt)

        if emblem and not callable(getattr(self.autonomous_strategy, "record_emblem_receipt", None)):
            raise CurrencyWarsUnavailable("未声明星徽回执接收方，未拖动")
        for attempt in range(2):
            try:
                updated = self._drag_to(
                    frame, locate, received, "定向穿戴未核实", seconds=8 if bond else 12,
                    attempts=1, track_control=False, require_same_points=True, before_drag=dispatched)
            except (CurrencyWarsRecoverable, CurrencyWarsUnavailable) as error:
                if not sent:
                    raise
                stable = (isinstance(error, CurrencyWarsReceiptTimeout) and previous is not None
                          and previous is not last and last is self.frame and unchanged(previous) and unchanged(last))
                if stable and emblem:
                    notify(cw.EmblemResult.UNCHANGED, "末两帧原格、同人、件数与库存未变")
                    return last
                if stable and retry and not attempt:
                    frame = last
                    sent = False
                    previous = last = None
                    continue
                if emblem:
                    notify(cw.EmblemResult.UNKNOWN, str(error))
                raise CurrencyWarsUnavailable(f"{stage} 穿戴已派发，结果未知，停止重复拖动") from error
            if emblem:
                if refused:
                    notify(cw.EmblemResult.REFUSED, "新拒绝提示且原格未变")
                    return updated
                notify(cw.EmblemResult.APPLIED, "激活数增加且精确扣件" if bond else "穿戴增加且精确扣件")
            self._forget_autonomous_worn(slot.point)
            if item and not dice and not chip and not bond and len(worn) == count:
                equipped = replace(slot, unit=replace(slot.unit, equipment=count + 1))
                self._remember_autonomous_worn(equipped, (*worn, item))
                if self.verify_gear_icons:
                    self._gear_marks[slot.point] = updated.gear_icon_marks(equipped, count + 1)
            if item and (record := getattr(self.autonomous_strategy, "record_equipped", None)):
                record(slot.unit.name, item)
            self._equipment_progress(cw.EquipmentReceipt(stage, action, (item,)))
            return updated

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
            replacement_sent = False

            def dispatched():
                nonlocal replacement_sent
                replacement_sent = True

            extra = {"before_click": dispatched} if self.halo_target_first else {}
            updated = self._click_to(
                updated, lambda f: ui.point(f.find("确认", "确定", area=(980, 631, 1370, 720)))
                if f.page == Page.HALO_REPLACE and (not self.halo_target_first or f.stage in (None, stage))
                else None, advanced,
                "替换主角光环后未确认转场", seconds=8, attempts=1, **extra,
            )
            if self.halo_target_first and not replacement_sent:
                raise CurrencyWarsUnavailable("光环替换确认未派发，停止记录")
            updated = self._settle_halo_confirmation(updated)
        elif self.halo_target_first and allow_replace and confirm_sent:
            raise CurrencyWarsUnavailable("未观察到已授权的光环替换确认页，停止记录")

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
        if self.track_equipment_progress and inherit_to and (
                not self.verify_sale_returns or not allow_equipped or not slot.unit or slot.unit.has_halo
                or frame.assigned_halo(slot.point)):
            raise CurrencyWarsUnavailable("未获带装移交许可或供体持有光环，停止出售")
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
