"""货币战争运行记录。只消费本局已有观测和回执，不在日志路径截图、识别或发送输入。"""

from collections import Counter, deque
from dataclasses import dataclass, field
from functools import wraps
from time import perf_counter
from weakref import ref

from module.logger import log
from tasks.weekly import currency_wars_driver as cw
from utils.screenshot_util import save_recognition_frame


def _counts(items):
    return "、".join(f"战斗{v:.1f}秒" if k == "战斗秒" else f"{k}×{v}" for k, v in items.items() if v) or "无"


@dataclass
class _Step:
    name: str
    start: float
    next_report: float
    counters: Counter
    operation: str = ""
    inputs: int = 0
    reported: int = 0
    missed: int = 0
    first_input: float | None = None
    block: str = ""

    @property
    def delivery(self):
        parts = []
        if self.reported:
            parts.append(f"已派发{self.reported}次")
        if self.inputs > self.reported:
            parts.append(f"仅调用输入接口{self.inputs - self.reported}次")
        if self.missed:
            parts.append(f"未记录派发{self.missed}次")
        return "，".join(parts)

    def status(self, fallback):
        if self.inputs:
            return f"{self.delivery}，{self.block or fallback}"
        return self.block or fallback


def measured(name):
    """用已有观察循环报告进度。嵌套动作结束后恢复外层计时。"""
    def decorate(method):
        @wraps(method)
        def wrapper(self, *args, **kwargs):
            journal = self._run_log
            action = name == "操作"
            label = kwargs.get("message", args[-1] if args else name) if action else name
            step = journal.enter(label, action)
            try:
                result = method(self, *args, **kwargs)
            except BaseException as error:
                journal.leave(step, error=error)
                raise
            journal.leave(step, result)
            return result
        return wrapper
    return decorate


@dataclass
class ShopReceipt:
    """只暂存购买输入后目标栏的读数，未成交、跳出商店及异常退出均保留诊断。"""
    journal: "RunLog"
    stage: str
    batch: int
    column: int
    confirmed: bool = False
    pending: dict[str, object] = field(default_factory=dict)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if not self.confirmed:
            for detail, frame in self.pending.items():
                self.journal.shop_failure(self.stage, self.batch, self.column, detail, "购买未确认，", frame=frame)


def _slot_text(slot):
    role = f"{slot.unit.name}{slot.unit.stars or '?'}★" if slot.unit else "空位"
    return f"{role} {slot.zone}{slot.index + 1}"


def _plan_text(action):
    if isinstance(action, cw.BuyShopOfferAction):
        item = action.offer
        return f"购买第{item.column+1}栏 {item.name}{item.stars}★，{item.cost}金，合星={action.merges}"
    if isinstance(action, cw.BuyExpAction):
        return f"买经验最多{action.times}次，预算={action.budget}，试买={action.probe}"
    if isinstance(action, (cw.MoveUnitAction, cw.OverflowMoveAction)):
        return f"调位 {_slot_text(action.source)} → {_slot_text(action.target)}"
    if isinstance(action, (cw.SellUnitAction, cw.OverflowSellAction)):
        count = action.slot.unit.equipment if action.slot.unit else None
        return f"出售 {_slot_text(action.slot)}，原穿戴{count if count is not None else '未知'}件"
    if isinstance(action, cw.DisassembleAction):
        return f"扳手{action.tool_point} 拆装 {_slot_text(action.slot)}，最低余次{action.min_charges}"
    if isinstance(action, cw.CraftEquipmentAction):
        return f"合成{action.result}，材料{action.ingredients}，格位{action.source_cells}"
    if isinstance(action, cw.ReforgeItemAction):
        return f"冶炼{action.item}，炉位{action.furnace}，材料格{action.source_cell}"
    if isinstance(action, cw.EquipInventoryItemAction):
        return f"穿戴{action.item}，{action.source_cell} → {_slot_text(action.slot)}"
    if isinstance(action, cw.UseConsumableAction):
        return f"使用{action.item} → {_slot_text(action.slot)}"
    if isinstance(action, cw.CollectRewardsAction):
        return "收集晶矿" if action.target == "minerals" else "开启武装箱"
    if isinstance(action, cw.BattlePlan):
        return action.blocked or action.warning or action.summary or "复核站位和出战条件"
    names = {
        cw.OpenShopAction: "打开商店", cw.CloseShopAction: "关闭商店", cw.RefreshShopAction: "刷新商店",
        cw.OpenRailShopAction: "打开开拓商店", cw.RunEquipAction: "评估配装", cw.SkipEquipAction: "完成本轮配装",
        cw.AdvanceBoardAction: "检查推进条件", cw.EnterHaloAction: "进入光环选择",
    }
    return names.get(type(action)) or getattr(action, "reason", None) or type(action).__name__


class RunLog:
    def __init__(self, tracked_employees=(), *, pending=tuple, match=1):
        self.pending = pending
        # 只供诊断。跨页接续由执行器的实际回执管理。
        self.unverified = set()
        self.plan_number = 0
        self.substep = 0
        self.last_trade = ""
        self.pending_inputs = {}
        self.late_crafts = {}
        self.tracked_employees = tracked_employees
        self.stack = []
        self.page = ""
        self.stage = ""
        self.started = self.node_start = perf_counter()
        self.total = Counter()
        self.node = Counter()
        self.timing = Counter()
        self.number = 0
        self.snapshots = {}
        self.entry = ""
        self.board_sources = Counter()
        self.last_board = self.first_board = None
        self.roster = {}
        self.last_lineup = ""
        self.restrictions = {}
        self.last_input = self.last_receipt = "无"
        self.selections = []
        self.milestones = {}
        self.finished = False
        self.failures = Counter()
        self.match = match
        self.review = 0
        self._frame_number = 0
        self._images = deque(maxlen=16)
        self.diagnostics = Counter()

    def _image_number(self, image):
        # 只留弱引用，旧帧不会因为日志而占用图像内存。
        for previous, number, name in self._images:
            if previous() is image:
                return number, name
        self._frame_number += 1
        return self._frame_number, None

    def issue(self, scope, frame, reason, *, image=None, attempt=None):
        """记录判断时的帧。不得在诊断路径调用惰性识别属性或取上一张截图。"""
        started = perf_counter()
        self.diagnostics["触发"] += 1
        operation = self.operation or str(self.plan_number)
        attempt = self.review if attempt is None else attempt
        number = "-"
        values = getattr(frame, "__dict__", {})
        page = getattr(values.get("page"), "value", None) or self.page
        stage = values.get("stage") or self.stage
        try:
            if image is None:
                image = values.get("image")
            if image is None:
                location = "无有效帧"
                self.diagnostics["无有效帧"] += 1
            else:
                number, name = self._image_number(image)
                if name:
                    location = f"复用 {name}"
                    self.diagnostics["复用"] += 1
                else:
                    location = save_recognition_frame(image, operation=operation, attempt=attempt, number=number)
                    self._images.appendleft((ref(image), number, location))
                    self.diagnostics["保存"] += 1
        except Exception as error:
            self.diagnostics["写入失败"] += 1
            location = f"写入失败 {error}"
        self.diagnostics["耗时"] += perf_counter() - started
        sent = next((s.reported for s in reversed(self.stack) if s.operation), None)
        log.info(f"[识别异常截图] 局{self.match} {stage or '-'} {page or '-'} {scope} 操作#{operation} "
                 f"轮次{attempt} 帧{number} 派发{sent if sent is not None else '-'}，{reason}，{location}")

    def once(self, key, value):
        if key in self.snapshots and self.snapshots[key] == value:
            return False
        self.snapshots[key] = value
        return True

    def count(self, key, amount=1):
        self.node[key] += amount
        self.total[key] += amount

    def shop_failure(self, stage, batch, column, detail, context, *, frame=None):
        if self.once(("商店识别失败", stage, batch, column), detail):
            log.info(f"{stage} [商店识别失败] 第{column + 1}栏，刷新批次={batch}，{context}{detail}")
            self.issue("货架", frame, f"批次{batch} 第{column + 1}栏识别失败")

    @property
    def prefix(self):
        return f"[操作#{self.plan_number}] " if self.plan_number else ""

    def plan(self, phase, action):
        """一个策略决定可以含多个输入，例如逐笔购买经验。"""
        self.number += 1
        self.plan_number = self.number
        self.substep = 0
        log.info(f"{self.stage or '未知节点'} {self.prefix}[{phase}] {_plan_text(action)}")
        log.debug(f"{self.prefix}操作要求 {action!r}")

    def _next_operation(self):
        if self.plan_number:
            self.substep += 1
            return f"{self.plan_number}.{self.substep}"
        self.number += 1
        return str(self.number)

    @property
    def operation(self):
        return next((s.operation for s in reversed(self.stack) if s.operation), "")

    def resolve_input(self, operation):
        """外层已根据同一笔输入的实际结果结清回执。"""
        self.pending_inputs.pop(operation, None)

    def trade(self, name, before, after, *, operation=""):
        self.resolve_input(operation)
        if before is None or after is None:
            return
        # 一笔购买可能在关店、读详情后才确认，交易归属原计划，不能归给最后一次点击。
        number = operation or self.plan_number or self.number
        self.last_trade = f"#{number} {name} {before}→{after}金，节点内{perf_counter()-self.node_start:.1f}秒"

    def _failure(self, reason):
        self.failures[reason] += 1
        self.count("操作异常")

    def finish_craft(self, operation, product, receipt):
        self.resolve_input(operation)
        delayed = self.late_crafts.pop(operation, None) is not None
        if receipt is None:
            self._failure("合成最终未确认")
            result = "最终未确认"
        else:
            result = "迟到确认" if delayed else "正常确认"
            if delayed:
                self.count("合成迟到确认")
            if receipt.gained != (product,):
                result += f"，实际获得{receipt.gained}，目标未获得"
        label = f"[操作#{operation}] " if operation else ""
        log.info(f"{self.stage} {label}合成{product}，{result}")

    def enter(self, name, action=False):
        now = perf_counter()
        step = _Step(name, now, now + (60 if name == "战斗" else 15), self.timing.copy(),
                     self._next_operation() if action else "")
        self.stack.append(step)
        if name == "战斗":
            log.info(f"{self.stage} [战斗开始] 已识别战斗页面")
        return step

    def leave(self, step, result=None, error=None):
        self.stack.pop()
        elapsed = perf_counter() - step.start
        page = getattr(getattr(result, "page", None), "value", self.page) if step.operation else self.page
        if step.operation:
            prefix = f"{self.stage} [操作#{step.operation}]"
            if error is not None and step.operation in self.late_crafts:
                log.info(f"{prefix} 合成首段超时，等待回场复核，{step.status(error)}，"
                         f"页面={self.page}，耗时{elapsed:.1f}秒")
            elif error is not None:
                reason = "输入后未确认" if step.inputs else "未记录派发"
                self._failure(reason)
                if step.inputs:
                    self.pending_inputs[step.operation] = step.name
                log.info(f"{prefix} {reason}，{step.name}，{step.status(error)}，"
                         f"页面={self.page}，耗时{elapsed:.1f}秒")
            else:
                state = "收到画面回执" if step.inputs else "输入前已满足返回条件"
                self.last_receipt = f"#{step.operation} {state} → {page}"
                log.info(f"{prefix} {state}，{step.delivery or '输入0次'}，页面={page}，耗时{elapsed:.1f}秒")
        if step.name == "战斗":
            self.count("战斗秒", elapsed)
            log.info(f"{self.stage} [战斗观察结束] 耗时{elapsed:.1f}秒，当前页面={page}")
        elif elapsed >= 5:
            delta = self.timing - step.counters
            delivery = ""
            if step.first_input is not None:
                wait = step.first_input - step.start
                delivery = f"，首次输入前{wait:.1f}秒，输入后{elapsed - wait:.1f}秒"
            if elapsed >= 30:
                other = max(0, elapsed - delta["截图"] - delta["OCR"])
                delivery += f"，输入、等待和其余处理合计{other:.1f}秒，最后页面={page}"
            label = f"操作#{step.operation}" if step.operation else step.name
            log.info(f"{self.stage} [耗时] {label} 共{elapsed:.1f}秒，"
                     f"截图{delta['帧']}帧/{delta['截图']:.1f}秒，整屏OCR {delta['OCR']:.1f}秒，"
                     f"打开详情{delta['详情']}次{delivery}")

    def input(self, description, reported):
        step = next((s for s in reversed(self.stack) if s.operation), None)
        if step is not None:
            step.inputs += 1
            step.reported += int(reported)
            step.block = ""
            if step.first_input is None:
                step.first_input = perf_counter()
        source = "已派发" if reported else "调用输入接口"
        prefix = f"操作#{step.operation if step else self._next_operation()}"
        attempt = f"第{step.inputs + step.missed}次 " if step else ""
        self.last_input = f"{prefix} {attempt}{source} {description}"
        log.info(f"{self.stage} [{prefix}] {attempt}{source} {description}，页面={self.page}")

    def missed_input(self, reason):
        step = self.stack[-1]
        step.missed += 1
        attempt = step.inputs + step.missed
        # 本次未派发只描述这次尝试，不能覆盖之前已派发、尚待画面确认的输入。
        step.block = "" if step.inputs else reason
        log.info(f"{self.stage} [操作#{step.operation}] 第{attempt}次尝试未记录派发，{reason}，页面={self.page}")

    def dispatch_review(self, label, previous, current, elapsed, remaining, status):
        log.info(f"{self.stage} [操作#{self.operation}] [派发复核] {label}，"
                 f"坐标{previous or '无'}→{current or '无'}，复核耗时{elapsed:.2f}秒，"
                 f"剩余{max(0, remaining):.2f}秒，{status}")

    @property
    def block_reason(self):
        return self.stack[-1].block if self.stack else ""

    def blocked(self, reason):
        if self.stack:
            self.stack[-1].block = reason

    def capture(self, observation):
        image = getattr(observation, "image", None)
        if image is not None and hasattr(image, "__weakref__"):
            self._frame_number += 1
            self._images.appendleft((ref(image), self._frame_number, None))
        self.timing["截图"] += observation.capture_seconds
        self.timing["OCR"] += observation.ocr_seconds
        self.timing["帧"] += 1
        if self.stack and self.stack[-1].operation:
            log.debug(f"[操作#{self.stack[-1].operation}] 复核帧{self.timing['帧']}，"
                      f"截图{observation.capture_seconds:.3f}秒，识别{observation.ocr_seconds:.3f}秒")
        now = perf_counter()
        for step in self.stack:
            if now >= step.next_report:
                step.next_report = now + (60 if step.name == "战斗" else 15)
                delta = self.timing - step.counters
                log.info(f"{self.stage} [处理中] {step.name}，已耗时{now-step.start:.1f}秒，"
                         f"当前步骤={self.stack[-1].name}，页面={self.page}，截图{delta['帧']}帧，"
                         f"OCR {delta['OCR']:.1f}秒，详情{delta['详情']}次，"
                         f"{step.status('等待画面回执' if step.inputs else '等待复核')}")
                break

    def observe(self, page):
        if page != self.page:
            if page == "角色详情":
                self.timing["详情"] += 1
            log.info(f"{self.stage} [页面切换] {self.page or '入口'} → {page}")
            self.page = page

    def stage_changed(self, stage):
        if self.stage == stage:
            return
        self.summarize_node()
        self.unverified.clear()
        self.pending_inputs.clear()
        self.last_trade = ""
        self.stage = stage
        self.plan_number = 0
        self.node_start = perf_counter()
        self.node.clear()
        self.first_board = None
        self.snapshots.clear()

    def board(self, board, sources):
        value = board.level, board.gold, board.hp, f"{board.used}/{board.capacity}"
        self.count("完整读盘")
        if not self.first_board:
            self.first_board = value
            self.roster.clear()
            if self.last_board and self.last_board[2] is not None and board.hp is not None:
                hp = self.last_board[2]
                log.info(f"{board.stage} [血量变化] {hp} → {board.hp}，净变化{board.hp - hp:+d}")
        if self.last_board and self.last_board[0] and board.level and board.level > self.last_board[0]:
            log.info(f"{board.stage} [升级完成] {self.last_board[0]}→{board.level}级，"
                     f"人口{self.last_board[3]}→{value[3]}，金币{self.last_board[1]}→{board.gold}")
        self.last_board = value
        current = {}
        for slot in board.slots:
            if not slot.occupied and not slot.blocked:
                continue
            zone = {"front": "前台", "back": "后台", "bench": "备战席"}[slot.zone]
            unit = slot.unit
            title = "固定伙伴" if slot.fixed_partner else "锁定" if slot.blocked else "身份未知"
            if unit:
                title = f"{unit.name}{unit.stars or '?'}★"
                if unit.equipment is not None:
                    title += f" 装备{unit.equipment}件"
                if unit.local_stars is not None:
                    title = f"{unit.name}{unit.local_stars}★（仅调位）"
                if unit.name in self.tracked_employees and unit.stars:
                    self.milestones.setdefault(f"首次观察到{unit.name}{unit.stars}★", board.stage)
            current[f"{zone}{slot.index+1}"] = title
        changes = [f"{k} {self.roster.get(k, '空')}→{current.get(k, '空')}"
                   for k in dict.fromkeys((*current, *self.roster)) if self.roster.get(k) != current.get(k)]
        if changes or sources.get("详情"):
            log.info(f"{board.stage} [棋盘核对] {'、'.join(changes) or '站位不变'}，身份来源={_counts(sources)}")
        self.roster = current
        if board.level:
            self.milestones.setdefault(f"首次读到{board.level}级", board.stage)

    def restrictions_changed(self, stage, values):
        old = self.restrictions
        for name in old.keys() - values.keys():
            log.info(f"{stage} [限制解除] {name}，原限制={old[name]}")
        for name, reason in values.items():
            if old.get(name) != reason:
                log.info(f"{stage} [操作暂停] {name}，{reason}")
        self.restrictions = values

    def summarize_node(self):
        if not self.stage:
            return
        change = ""
        if self.first_board:
            change = "，".join(f"{k}{a}→{b}" for k, a, b in zip(
                ("等级", "金币", "血量", "人口"), self.first_board, self.last_board))
        unresolved = dict.fromkeys((*self.pending(), *sorted(self.unverified)))
        for number, name in self.pending_inputs.items():
            unresolved[f"输入#{number} {name}"] = None
        for number, product in self.late_crafts.items():
            unresolved[f"合成#{number} {product}"] = None
        log.info(f"{self.stage} [节点汇总] 耗时{perf_counter()-self.node_start:.1f}秒，"
                 f"读盘变化={change or '无完整读盘'}，{_counts(self.node)}，"
                 f"最新核实交易={self.last_trade or '无'}，最后页面={self.page or '未知'}，"
                 f"未解除限制={'、'.join(self.restrictions) or '无'}，"
                 f"待核实={'、'.join(unresolved) or '无'}")

    def finish(self, reason):
        if self.finished:
            return
        self.finished = True
        if self.diagnostics:
            stats = self.diagnostics
            log.info(f"[识别异常截图汇总] 局{self.match} 触发{stats['触发']} 保存{stats['保存']} "
                     f"复用{stats['复用']} 无有效帧{stats['无有效帧']} 写入失败{stats['写入失败']} "
                     f"耗时{stats['耗时']:.2f}秒")
        for number, product in tuple(self.late_crafts.items()):
            self.unverified.add(f"合成#{number} {product}")
            self.finish_craft(number, product, None)
        self.summarize_node()
        lineup = self.last_lineup or "、".join(f"{k} {v}" for k, v in self.roster.items() if not k.startswith("备战席"))
        board = "未核对"
        if self.last_board:
            level, gold, hp, population = self.last_board
            board = f"{level}级 {gold}金 血量{hp} 人口{population}"
        log.info(f"[对局汇总] {reason}，{self.entry or '未记录入口'}，最后节点={self.stage or '未知'}，耗时{perf_counter()-self.started:.1f}秒，"
                 f"累计={_counts(self.total)}，截图{self.timing['截图']:.1f}秒，整屏OCR {self.timing['OCR']:.1f}秒，"
                 f"异常={_counts(self.failures)}，最近读盘={board}，最近核对阵容={lineup or '未核对'}，"
                 f"关键节点={self.milestones}，"
                 f"选择记录={'、'.join(self.selections) or '无'}，最后输入={self.last_input}，"
                 f"最后返回={self.last_receipt}，最后页面={self.page}")
