"""货币战争运行记录。只消费本局已有观测和回执，不在日志路径截图、识别或发送输入。"""

from collections import Counter
from dataclasses import dataclass, field
from functools import wraps
from time import perf_counter

from module.logger import log


def _counts(items):
    return "、".join(f"战斗{v:.1f}秒" if k == "战斗秒" else f"{k}×{v}" for k, v in items.items() if v) or "无"


@dataclass
class _Step:
    name: str
    start: float
    next_report: float
    counters: Counter
    operation: int = 0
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
    pending: dict[str, None] = field(default_factory=dict)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if not self.confirmed:
            for detail in self.pending:
                self.journal.shop_failure(self.stage, self.batch, self.column, detail, "购买未确认，")


class RunLog:
    def __init__(self, tracked_employees=()):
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

    def once(self, key, value):
        if key in self.snapshots and self.snapshots[key] == value:
            return False
        self.snapshots[key] = value
        return True

    def count(self, key, amount=1):
        self.node[key] += amount
        self.total[key] += amount

    def shop_failure(self, stage, batch, column, detail, context):
        if self.once(("商店识别失败", stage, batch, column), detail):
            log.info(f"{stage} [商店识别失败] 第{column + 1}栏，刷新批次={batch}，{context}{detail}")

    def enter(self, name, action=False):
        now = perf_counter()
        if action:
            self.number += 1
        step = _Step(name, now, now + (60 if name == "战斗" else 15), self.timing.copy(),
                     self.number if action else 0)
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
            if error is not None:
                reason = "输入后未确认" if step.inputs else "未记录派发"
                self.failures[reason] += 1
                self.count("操作异常")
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
        if not step:
            self.number += 1
        prefix = f"操作#{step.operation if step else self.number}"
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

    @property
    def block_reason(self):
        return self.stack[-1].block if self.stack else ""

    def blocked(self, reason):
        if self.stack:
            self.stack[-1].block = reason

    def capture(self, observation):
        self.timing["截图"] += observation.capture_seconds
        self.timing["OCR"] += observation.ocr_seconds
        self.timing["帧"] += 1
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
        self.stage = stage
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
                if unit.local_stars is not None:
                    title = f"{unit.name}{unit.local_stars}★（仅调位）"
                if unit.name in self.tracked_employees and unit.stars:
                    self.milestones.setdefault(f"首次观察到{title}", board.stage)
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
        log.info(f"{self.stage} [节点汇总] 耗时{perf_counter()-self.node_start:.1f}秒，"
                 f"读盘变化={change or '无完整读盘'}，{_counts(self.node)}，"
                 f"未解除限制={'、'.join(self.restrictions) or '无'}")

    def finish(self, reason):
        if self.finished:
            return
        self.finished = True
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
