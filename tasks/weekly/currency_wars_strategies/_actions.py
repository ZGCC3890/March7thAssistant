"""L3 自主策略的操作与验收。只执行给定对象和授权，遇到其他页面交回流程。"""

from collections import Counter
from dataclasses import replace

import numpy as np

from module.logger import log
from tasks.weekly import currency_wars_driver as cw
from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_driver import Page
from tasks.weekly.currency_wars_s2_card_catalog import S2_HALOS
from tasks.weekly.currency_wars_io import CurrencyWarsActionUnready, CurrencyWarsRecoverable
from tasks.weekly.currency_wars_strategies._facts import employee_name, owned, recipe_matches
from tasks.weekly.currency_wars_strategies._workflow import (
    AUTONOMOUS_CRAFT_SECONDS, IDENTITY_STABLE_DIFF, PREP_OVERLAYS, SlotReadUnready,
    CurrencyWarsReceiptTimeout, CurrencyWarsUnavailable, SlotIdentity, _PendingEquipment, synthesis_drop_point,
)


class AutonomousActions:
    """复用 StrategyRunner 的输入派发、超时和回执处理。"""

    # 策略可禁止用普通出售动作绕过副本复核，与独立星级识别分别声明。
    three_star_spare_only: frozenset[str] = frozenset()

    def _settle_sold_slots(self, frame, slots, sold, *, bench_only):
        """只复核已成交的卡位，不重发出售，也不把原肖像残影当作新人。"""
        stage, page, capacity = frame.stage, frame.page, frame.capacity
        previous = {}
        settled = ()
        unstable = {}

        def sample(f, current):
            nonlocal settled
            unstable.clear()
            seen = set()
            for slot in current:
                point = slot.point
                if point not in sold:
                    continue
                seen.add(point)
                mark = f.slot_mark(point).astype(np.int16) if slot.occupied else None
                if mark is not None and np.abs(mark - sold[point]).mean() <= 27:
                    previous.pop(point, None)
                elif point in previous:
                    old = previous[point]
                    if (mark is None and old is None or mark is not None and old is not None
                            and np.abs(mark - old).mean() <= IDENTITY_STABLE_DIFF):
                        previous[point] = mark
                        continue
                    previous[point] = mark
                else:
                    previous[point] = mark
                unstable[point] = slot
            if seen == sold.keys() and not unstable:
                settled = current
                return True
            return False

        def ready(f):
            if f.page != page or f.stage != stage or f.capacity != capacity:
                return True
            current = f.bench_slots() if bench_only else f.slots()
            if not current or not bench_only and not f.field_count_matches(current):
                previous.clear()
                return False
            return sample(f, current)

        sample(frame, slots)
        latest = self._wait(ready, 6)
        if latest is None:
            if len(unstable) == 1:
                slot = next(iter(unstable.values()))
                raise SlotReadUnready(slot, f"出售后原格{slot.point}占用或肖像仍不稳定")
            raise CurrencyWarsActionUnready("出售后棋盘布局未稳定")
        return latest, settled

    @staticmethod
    def _equipment_board(frame, board):
        return (frame.page == Page.BOARD and frame.stage == board.stage
                and frame.capacity == (board.used, board.capacity))

    def _equipment_block(self, reason):
        self._input_block = reason
        log.debug(f"配装复核未通过，{reason}")
        return False

    def _same_equipment_owner(self, frame, board, slot, portrait, *, review=False):
        if not self._equipment_board(frame, board):
            return self._equipment_block(f"备战页、节点或人口变化，预期{board.stage} {board.used}/{board.capacity}")
        if (slot not in board.slots or not slot.occupied or slot.blocked or slot.fixed_partner
                or not slot.unit or slot.unit.stars not in (1, 2, 3)
                or slot.point in frame.locked_bench_slots | frame.black_hole_slots
                or not frame.slot_occupied(slot.point)):
            return self._equipment_block(f"目标格{slot.point}不可用或未确认角色")
        if not frame.slot_portrait_matches(slot.point, portrait):
            return self._equipment_block(f"目标格{slot.point}肖像不符")
        stars = self._card_stars(frame, slot)
        if stars == slot.unit.stars:
            return True
        if stars is None and review:
            # 只在首次定位时补证。要求最近完整读盘核对过同格、同人及同名持牌。
            name = self._card_name(slot.unit.name)
            history = self._star_history.get(name, {})
            identity = self._cached_identity(frame, slot)
            if (identity and identity.name and self._card_name(identity.name) == name
                    and identity.stars == history.get(slot.point) == slot.unit.stars
                    and name not in self._changed_copies and name not in self._copy_deltas
                    and self.confirmed_copies.get(name) == self._copy_count(history.values())
                    and self.confirmed_copies.get(name) is not None):
                log.debug(f"配装复核 {slot.point}星级缺读，已核对肖像、身份和持牌{history}")
                return True
        return self._equipment_block(f"目标格{slot.point}星级预期{slot.unit.stars}，实读{stars or '缺读'}")

    def _drag_disassembly(self, frame, board, action):
        source, target, tool = action.slot, action.replacement, action.tool_point
        unit = source.unit
        if (self._pending_equipment or not unit or not unit.removable_equipment
                or not self._equipment_board(frame, board) or source not in board.slots
                or target and (target not in board.slots or not target.unit)):
            raise CurrencyWarsUnavailable("拆装来源、接收对象或前次回执未核实")
        initial_tool = frame.disassembly_tool()
        if not tool or not initial_tool or not ui.Frame.same_position(tool, initial_tool):
            raise CurrencyWarsActionUnready("未核实指定扳手原格，取消拆装")
        charges = frame.wrench_charges(initial_tool)
        if not charges or charges < max(1, action.min_charges):
            raise CurrencyWarsActionUnready("扳手余次缺读或不足，未拖动")
        worn = self.autonomous_worn_gear.get((source.point, unit.name, unit.stars), ())
        items = tuple(n for n in worn if n and n != "翻飞之币")
        if action.inherit_to and (len(items) != unit.removable_equipment or len(worn) != unit.equipment
                                  or action.expected_worn and Counter(worn) != Counter(action.expected_worn)):
            raise CurrencyWarsActionUnready("交接前未认全可拆装备，未拖动")
        face = frame.slot_mark(source.point)
        receiver = frame.slot_mark(target.point) if target and source != target else None
        sent_frame = sent_tool = None
        layout, stock = (), Counter()
        verified_tool = retry_frame = None
        remaining = unit.equipment - unit.removable_equipment
        changed = False

        def same_owners(f, *, review=False):
            if not self._same_equipment_owner(f, board, source, face, review=review):
                return False
            if receiver is not None:
                if not self._same_equipment_owner(f, board, target, receiver, review=review):
                    return False
                if f.card_equipment(target) != target.unit.equipment:
                    return self._equipment_block("拆装接收人穿戴件数不符")
            return True

        def unchanged(f):
            nonlocal verified_tool
            if not same_owners(f, review=sent_frame is None):
                return False
            point = f.disassembly_tool()
            if not point or not ui.Frame.same_position(tool, point):
                return self._equipment_block(f"扳手位置预期{tool}，实读{point}")
            left = f.wrench_charges(point)
            if left != charges:
                return self._equipment_block(f"扳手类型或余次变化，预期{charges}，实读{left}")
            if f.card_equipment(source) != unit.equipment:
                return self._equipment_block(f"拆装角色穿戴件数不符，预期{unit.equipment}")
            if action.inherit_to and self.verify_gear_icons and not self._worn_matches(f, source, worn):
                return self._equipment_block("拆装交接的原穿戴未核实")
            if sent_frame is None:
                verified_tool = point
                return True
            x, y = sent_tool
            area = x - 24, y - 24, x + 28, y + 36
            return (point == sent_tool and np.array_equal(f.crop(area), sent_frame.crop(area))
                    and self._inventory_equipment(f) == layout and not self._equipment_inventory_changed(sent_frame, f))

        def locate(f):
            # 派发后 settled 已用同一帧核过角色、工具和背包，避免再读一次角标。
            if not changed and (retry_frame is f if sent_frame is not None else unchanged(f)):
                return tool, source.point

        def verify(f):
            if not same_owners(f) or f.card_equipment(source) != remaining:
                return None
            current = self._inventory_equipment(f)
            if len(current) != len(layout) or self._equipment_inventory_changed(sent_frame, f):
                added = Counter(n for _, n in current if n) - stock
                return cw.EquipmentReceipt(board.stage, action, gained=tuple(added.elements()))

        def settled(f):
            nonlocal changed, retry_frame
            pending = self._pending_equipment
            if f.page in PREP_OVERLAYS:
                return True
            if pending:
                if pending.check(f):
                    return True
                if not changed:
                    # 读图异常或任一条件变化都永久取消本次补拖资格。
                    changed = True
                    if unchanged(f):
                        retry_frame, changed = f, False
            return False

        def send(f, origin, recipient, *, mark_sent):
            nonlocal layout, stock
            if sent_frame is None:
                layout = self._inventory_equipment(f)
                stock = Counter(n for _, n in layout if n)

            def dispatched():
                nonlocal sent_frame, sent_tool
                if sent_frame is None:
                    sent_frame, sent_tool = f, verified_tool
                    self._pending_equipment = _PendingEquipment(
                        board, action, verify, transfer=items, operation=self._run_log.operation)

            return self._drag(f, origin, recipient, mark_sent=mark_sent, before_drag=dispatched)

        log.info(f"{board.stage} [拆装] 扳手{tool}，余次{charges}，{unit.name}{source.point}，"
                 f"穿戴{unit.equipment}→{remaining}，指定交接{action.inherit_to or '无'}")
        try:
            return self._action(frame, locate, send, settled, "未确认拆下装备",
                                attempts=2, seconds=9, retry_after=4, track_control=False, require_same_points=True)
        except CurrencyWarsReceiptTimeout:
            if sent_frame is not None and not changed and unchanged(self.frame):
                self._run_log.resolve_input(self._pending_equipment.operation)
                self._pending_equipment = None
                log.warning(f"{board.stage} {unit.name}拆装未生效，暂停本节点该角色拆装")
            return self.frame

    @staticmethod
    def _craft_receipt(stage, action, before, after, confirmed):
        if not confirmed or not action.result:
            return None
        parts = Counter(action.ingredients)
        if len(action.ingredients) != 2 or not all(action.ingredients) or parts - before:
            return None
        consumed, gained = before - after, after - before
        if gained[action.result] == 1:
            return cw.EquipmentReceipt(stage, action, tuple((consumed & parts).elements()), (action.result,))
        if (gained == Counter({"垃圾袋": 1}) and 1 <= consumed.total() <= 2 and consumed <= parts):
            return cw.EquipmentReceipt(stage, action, tuple(consumed.elements()), ("垃圾袋",))

    @staticmethod
    def _craft_confirmation(frame, action):
        if frame.page != Page.INVENTORY_CRAFT or not frame.inventory_craft_buttons:
            return None
        prompt = getattr(frame, "inventory_craft_prompt", None)
        product = prompt[2].name if prompt else None
        observed = prompt[2].ingredients if prompt else ()
        parts = Counter(action.ingredients)
        visible = Counter(item for item in observed if item)
        if product not in (None, action.result) or visible - parts:
            return None
        if visible == parts or product == action.result and visible:
            return frame.inventory_craft_buttons[1]
        if recipe_matches(action.ingredients, getattr(frame, 'synthesis_materials', ())):
            return frame.inventory_craft_buttons[1]

    @staticmethod
    def _furnace_issue(frame, action, charges):
        furnace = frame.smelting_furnace
        if not action.furnace or not ui.same_tool_slot(action.furnace, furnace):
            return f"冶金炉格预期{action.furnace}，实读{furnace}"
        if frame.reforge_charges != charges:
            return f"冶金炉余次变化，预期{charges}，实读{frame.reforge_charges}"
        if charges is None:
            if not action.allow_icon_only or action.min_charges != 1:
                return f"冶金炉位{furnace}余次缺读，要求至少{action.min_charges}次，不能仅凭图标操作"
        elif charges < max(1, action.min_charges):
            return f"冶金炉余次不足，要求至少{max(1, action.min_charges)}次，实读{charges}"
        elif not ui.same_tool_slot(furnace, point := frame.reforge_tool()):
            return f"冶金炉图标{furnace}与余次定位{point}不在同一格"
        return None

    def _drag_pair(self, frame, board, action, current):
        craft = isinstance(action, cw.CraftEquipmentAction)
        stage = board.stage
        if self._pending_equipment or not self._equipment_board(frame, board):
            raise CurrencyWarsUnavailable("背包操作前棋盘、预览或前次回执未核实")
        layout = self._inventory_equipment(frame)
        before = Counter(n for _, n in layout)
        if craft:
            points = action.source_cells
            if not any(table.get(pair) == action.result for table in (cw.S2_RECIPES, cw.S2_EMBLEM_RECIPES)
                       for pair in (action.ingredients, action.ingredients[::-1])):
                raise CurrencyWarsActionUnready("材料与目标成品不符合公共配方，未派发合成")
            if (len(points) != 2 or len(set(points)) != 2 or not action.result
                    or not recipe_matches(action.ingredients, tuple(dict(layout).get(p) for p in points))):
                raise CurrencyWarsActionUnready("合成缺少两个独立且匹配配方的实物格")
            start, end = sorted(points)
        else:
            start, end = action.furnace, action.source_cell
            charges = frame.reforge_charges
            if issue := self._furnace_issue(frame, action, charges):
                raise CurrencyWarsActionUnready(issue)
            if not end or not action.item or (end, action.item) not in layout:
                raise CurrencyWarsActionUnready(f"冶炼材料格{end}预期{action.item}，实读{dict(layout).get(end)}")
            if max(abs(a - b) for a, b in zip(start, end)) <= 55:
                raise CurrencyWarsActionUnready(f"冶金炉{start}与材料格{end}重叠")
            diamond = {cw.RED_DIAMOND: cw.BLUE_DIAMOND, cw.BLUE_DIAMOND: cw.RED_DIAMOND}.get(action.item)
            boxes = self._box_count(frame)
            seats = {s.point for s in frame.bench_slots() if not s.occupied and not s.blocked}

        previous = None

        def verify(f):
            nonlocal previous
            if not self._equipment_board(f, board):
                previous = None
                return None
            after = Counter(n for _, n in self._inventory_equipment(f))
            if craft:
                receipt = self._craft_receipt(stage, action, before, after, current.confirmed)
                stable = previous is not None and previous is not f
                previous = f if receipt and receipt.gained == (action.result,) else None
                if receipt and (stable or receipt.gained != (action.result,)):
                    return receipt
                return None
            if (before - after != Counter((action.item,))
                    or charges is not None and f.reforge_charges != charges - 1):
                return None
            added = after - before
            if diamond:
                if added == Counter((diamond,)):
                    return cw.EquipmentReceipt(stage, action, (action.item,), (diamond,))
                return None
            if added.total() == 1 and None not in added and (action.item not in cw.BASIC or set(added) <= cw.BASIC):
                return cw.EquipmentReceipt(stage, action, (action.item,), tuple(added))
            if not added and self._box_count(f) == boxes + 1:
                buttons = [q for q in f.texts(ui.BENCH_BOX) if q.text == "开启"]
                if any(s.point in seats and s.occupied and any(abs(q.point[0] - s.point[0]) < 35 for q in buttons)
                       for s in f.bench_slots()):
                    return cw.EquipmentReceipt(stage, action, (action.item,), new_box=True)

        def locate(f):
            if sent or not self._equipment_board(f, board):
                return None
            if not self._inventory_points_match(layout, self._inventory_equipment(f), (start, end)):
                self._equipment_block(f"背包占用或材料格变化，原计划{action.key}，来源{start}，目标{end}")
                return None
            if craft:
                return start, synthesis_drop_point(end)
            if issue := self._furnace_issue(f, action, charges):
                self._equipment_block(issue)
                return None
            return start, end

        def submitted():
            current.confirmed = True
            self._pending_equipment = _PendingEquipment(board, action, verify, operation=self._run_log.operation)

        def dispatched():
            nonlocal sent
            sent = True
            current.drags += 1
            if not craft:
                submitted()

        def done(f):
            return f.page in PREP_OVERLAYS or bool(self._pending_equipment and self._pending_equipment.check(f))

        def dragged(f):
            return done(f) or craft and sent and f.page == Page.INVENTORY_CRAFT and f.inventory_craft_buttons

        for attempt in range(2):
            sent = False
            log.info(f"{stage} [背包操作] {action.key}，来源{start}，目标{end}，"
                     f"实际落点{synthesis_drop_point(end) if craft else end}，第{attempt+1}次")
            try:
                updated = self._drag_to(frame, locate, dragged, "合成预览或冶炼产物未确认", seconds=9,
                                        attempts=1, track_control=False, duration=0.7, end_pause=0.35,
                                        require_same_points=True, before_drag=dispatched)
            except CurrencyWarsReceiptTimeout:
                updated = self.frame
            if not craft or not sent or updated.page in PREP_OVERLAYS:
                return updated
            if updated.page == Page.INVENTORY_CRAFT:
                prompt = getattr(updated, "inventory_craft_prompt", None)
                observed = prompt[2].ingredients if prompt else getattr(updated, "synthesis_materials", ())
                mismatch = (prompt and prompt[2].name not in (None, action.result)
                            or Counter(n for n in observed if n) - Counter(action.ingredients))
                if not mismatch:
                    try:
                        return self._click_to(
                            updated, lambda f: self._craft_confirmation(f, action), done,
                            "合成确认后未核实材料和产物", seconds=AUTONOMOUS_CRAFT_SECONDS, attempts=1,
                            track_control=False, receipt_seconds=6, before_click=submitted)
                    except CurrencyWarsReceiptTimeout:
                        return self.frame
                    except CurrencyWarsActionUnready:
                        updated = self.frame
                if updated.page == Page.INVENTORY_CRAFT:
                    updated = self._close_inventory_craft(updated, stage=stage)
            if updated.page in PREP_OVERLAYS:
                return updated
            if not self._equipment_board(updated, board) or self._inventory_equipment(updated) != layout:
                raise CurrencyWarsUnavailable(f"{stage} 未确认合成但棋盘或库存已变化，禁止换向重拖")
            if attempt or not action.allow_reverse_once:
                return updated
            frame, start, end = updated, end, start

    def _wear_from_cell(self, frame, board, action, worn):
        mode, slot, item = action.acceptance, action.slot, action.item
        stage = board.stage
        chip, dice, basic = (mode == cw.EquipAcceptance.CHIP, mode == cw.EquipAcceptance.DICE,
                             mode == cw.EquipAcceptance.LAST_BASIC)
        count = slot.unit.equipment if slot.unit else None
        if (not self._equipment_board(frame, board) or slot not in board.slots or slot.blocked
                or count not in (0, 1, 2, 3) or count == 3 and not chip or not item
                or mode is not None and not isinstance(mode, cw.EquipAcceptance)
                or dice and count or action.emblem and mode is not None or self._pending_equipment
                or dice != (item == "随便骰子") or chip != (item == "破解芯片")
                or item in cw.BASIC and not basic and count and not action.allow_basic_transfer):
            raise CurrencyWarsUnavailable("指定穿戴的物品、目标或验收类型不符")
        cells = tuple(c for c in frame.inventory_cells if c.occupied)
        layout = tuple((c.point, c.item) for c in cells)
        origin = action.source_cell
        source = next((c for c in cells if c.point == origin), None)
        stock = Counter(c.item for c in cells)
        if (not origin or not source or source.item != item or basic and (item not in cw.BASIC
                or sum(stock[n] for n in cw.BASIC) != 1 or any(not c.item and not c.advanced for c in cells))
                or (basic or action.expected_worn or action.same_owner_refit or action.allow_basic_transfer) and (
                    len(action.expected_worn) != count or not all(action.expected_worn)
                    or Counter(action.expected_worn) != Counter(worn))):
            raise CurrencyWarsActionUnready("原格、装备图标、原穿戴或末件许可未核实")
        face = frame.slot_mark(slot.point)
        observed_count = frame.card_equipment(slot)

        def corrected(f):
            # 按卡面原读数比对纠正记录，另外核对真实件数对应的图标，不能只看两侧空位。
            if (not self.verify_gear_icons or slot.point not in self._gear_corrections
                    or observed_count is None or len(worn) != count
                    or self.autonomous_worn_gear.get((slot.point, slot.unit.name, slot.unit.stars)) != tuple(worn)):
                return False
            identity = self._cached_identity(f, slot)
            raw = replace(slot, unit=replace(slot.unit, equipment=observed_count))
            return (isinstance(identity, SlotIdentity) and identity.name == slot.unit.name
                    and identity.stars == slot.unit.stars and identity.stars in (1, 2, 3)
                    and self._card_stars(f, slot) == slot.unit.stars
                    and self._gear_count_matches(f, raw, worn) and self._worn_matches(f, slot, worn))

        reused = observed_count != count and corrected(frame)
        if observed_count != count and not reused:
            frame, verified = self._inspect_slot_gear(frame, slot)
            if verified is None or len(verified) != count or Counter(verified) != Counter(worn):
                raise CurrencyWarsActionUnready("棋盘穿戴数与原记录不符，未通过详情复核")
        expected = stock - Counter((item,))
        sent = refused = changed = False
        cleared = not action.emblem or not frame.equipment_refused()
        previous = last = None
        retry = action.allow_retry_once and mode is None
        operation = ""

        def unchanged(f, *, first=False):
            if not self._same_equipment_owner(f, board, slot, face, review=first):
                return False
            observed = f.card_equipment(slot)
            if observed not in (count, observed_count):
                return self._equipment_block(f"穿戴件数预期{count}，实读{observed}")
            if reused:
                # 卡面恢复正确件数时直接核对实际穿戴，仍误读时须继续核对原布局。
                matches = self._worn_matches(f, slot, worn) if observed == count else corrected(f)
                if not matches:
                    return self._equipment_block(f"角色{slot.point}穿戴纠正依据已变化")
            current = tuple(c for c in f.inventory_cells if c.occupied)
            if current != cells:
                # 已发出时必须确认整个背包原样。末件基础装的许可也依赖其他格。
                actual = tuple((c.point, c.item) for c in current)
                if not first or mode is not None or not self._inventory_points_match(layout, actual, (origin,)):
                    log.debug(f"穿戴背包复核 {cells} → {current}")
                    return self._equipment_block(f"装备原格{origin}、背包占用或已识别名称不符")
            if not reused and count and (basic or action.expected_worn):
                matches = (self._worn_matches(f, slot, worn) if self.verify_gear_icons
                           else Counter(f.field_equipment(slot)) == Counter(worn))
                if not matches:
                    return self._equipment_block(f"角色{slot.point}原穿戴{worn}未核实")
            return True

        def locate(f):
            if not sent and unchanged(f, first=attempt == 0):
                return origin, slot.point

        def dispatched():
            nonlocal sent, operation
            operation = self._run_log.operation
            sent = True

        def received(f):
            nonlocal previous, last, refused, cleared, changed
            if not sent:
                return False
            previous, last = last, f
            if not self._same_equipment_owner(f, board, slot, face):
                changed = True
                return False
            if action.emblem:
                if not f.equipment_refused():
                    cleared = True
                elif cleared and unchanged(f):
                    refused = True
                    return True
            current = Counter(c.item for c in f.inventory_cells if c.occupied)
            if (current != stock or f.card_equipment(slot) not in (count, observed_count)
                    or tuple(c for c in f.inventory_cells if c.occupied) != cells):
                changed = True
            if current != expected:
                return False
            return chip or f.card_equipment(slot) == (3 if dice else count + 1)

        for attempt in range(2):
            try:
                log.info(f"{stage} [穿戴] {item}{origin} → {slot.unit.name}{slot.point}，"
                         f"原穿戴{count}件，第{attempt + 1}次")
                updated = self._drag_to(frame, locate, received, "指定穿戴未核实", seconds=12,
                                        duration=0.7, end_pause=0.35,
                                        attempts=1, track_control=False, require_same_points=True, before_drag=dispatched)
            except (CurrencyWarsRecoverable, CurrencyWarsUnavailable) as error:
                if not sent:
                    if attempt:
                        return self.frame, cw.EmblemResult.UNKNOWN, error
                    raise
                stable = (not changed and isinstance(error, CurrencyWarsReceiptTimeout) and previous is not None
                          and previous is not last and last is self.frame and unchanged(previous) and unchanged(last))
                if stable:
                    self._run_log.resolve_input(operation)
                if stable and retry and not attempt:
                    frame = last
                    sent = False
                    previous = last = None
                    continue
                if stable:
                    return last, cw.EmblemResult.UNCHANGED, "原格、同人、件数与库存未变"
                if (isinstance(error, CurrencyWarsReceiptTimeout) and last is not None and last is self.frame
                        and self._same_equipment_owner(last, board, slot, face)
                        and Counter(c.item for c in last.inventory_cells if c.occupied) == expected
                        and not chip and not dice and len(worn) == count):
                    try:
                        equipped = replace(slot, unit=replace(slot.unit, equipment=count + 1))
                        updated, actual = self._inspect_slot_gear(last, equipped)
                    except (CurrencyWarsRecoverable, CurrencyWarsUnavailable):
                        return self.frame, cw.EmblemResult.UNKNOWN, error
                    if (actual and Counter(actual) == Counter((*worn, item))
                            and self._same_equipment_owner(updated, board, slot, face)):
                        self._run_log.resolve_input(operation)
                        return updated, cw.EmblemResult.APPLIED, "详情确认穿戴与精确扣件"
                return self.frame, cw.EmblemResult.UNKNOWN, error
            if refused:
                return updated, cw.EmblemResult.REFUSED, "新拒绝提示且原格未变"
            if not sent:
                raise CurrencyWarsActionUnready("目标变化，未派发穿戴")
            return updated, cw.EmblemResult.APPLIED, "精确扣件与目标状态均已核实"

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
        if not board or not board.stage or board.stage != frame.stage or not slot.unit:
            return False
        name = employee_name(slot.unit.name)
        # 待售格由通用出售流程单独核实。这里只验证另一个实物格仍有同名三星。
        for other in owned(board, name):
            if other.point == slot.point or other.unit.stars != 3 or not frame.slot_occupied(other.point):
                continue
            identity = self._cached_identity(frame, other)
            if employee_name(getattr(identity, "name", "")) == name and self._card_stars(frame, other) == 3:
                return True
        return False

    def _sell_reserve(self, frame, slot, *, identified=False, minimum_price=None,
                      allow_equipped=False, inherit_to=None, as_three_star_spare=False,
                      sale_action=None, board=None):
        if (frame.stage, slot.point) not in self.reserve_sales and inherit_to and (
                not allow_equipped or not slot.unit or slot.unit.has_halo
                or frame.assigned_halo(slot.point)):
            raise CurrencyWarsUnavailable("未获带装移交许可或供体持有光环，停止出售")
        if sale_action is not None:
            if (not identified or allow_equipped or inherit_to or as_three_star_spare
                    or not self._special_sale_authorized(frame, board, slot, sale_action, minimum_price)):
                raise CurrencyWarsUnavailable(f"{frame.stage} 未核实特殊角色、原格和单次出售授权")
            return self._force_sell_reserve(frame, slot, minimum_price=minimum_price, require_empty=True,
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
                log.warning(f"{frame.stage} 未核实另一张同名三星{name}，取消出售")
                return fresh, False
            frame = fresh
        return self._force_sell_reserve(frame, slot, minimum_price=minimum_price, inheritance=(inherit_to, gear),
                                        require_empty=not allow_equipped)
