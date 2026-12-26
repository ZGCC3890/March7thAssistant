"""提供新鲜截图、OCR 和可核对送达状态的输入操作。操作目标和顺序由调用方决定。"""

import time
from time import perf_counter
from typing import NamedTuple

import cv2
from PIL.Image import Image

from module.automation import auto
from module.automation.input_base import observe_input_dispatch
from tasks.base.list_drag import drag_list
from tasks.base.task_steps import GameRecoveryError
from utils.pause import pause_ctl

CLICK_HOLD = 0.075


class CurrencyWarsError(RuntimeError):
    """当前货币战争操作没有完成。"""


class CurrencyWarsTerminalError(CurrencyWarsError, GameRecoveryError):
    """本次运行应结束，由入口登记原因并释放运行锁。"""


class CurrencyWarsBudgetExceeded(CurrencyWarsTerminalError):
    """本次运行的总等待时间已用尽。"""

    reason = "currencywars_timeout"
    preserve_game = False


class CurrencyWarsRecoverable(CurrencyWarsError):
    """允许调用方根据新画面恢复或降级的局部故障。"""


class CurrencyWarsReadTimeout(CurrencyWarsRecoverable):
    """读取状态超时，等待本身没有发送任何输入。"""

    image = None


class CurrencyWarsActionUnready(CurrencyWarsRecoverable):
    """最新画面未满足动作前置条件，尚未发出输入。"""


class Observation(NamedTuple):
    image: Image
    labels: list
    capture_seconds: float
    ocr_seconds: float


class CurrencyWarsIO:
    deadline = None
    frame = None

    def _check_budget(self):
        pause_ctl.checkpoint()
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise CurrencyWarsBudgetExceeded("货币战争已到达任务总时限")

    @staticmethod
    def read_image():
        if not auto.take_screenshot():
            raise CurrencyWarsError("无法获取货币战争的新画面")
        return auto.screenshot

    @staticmethod
    def read_region_text(image, *, recognition_only=False, all_lines=False, original_size=False):
        from module.ocr import ocr

        crop = image if original_size else cv2.resize(image, None, fx=2, fy=2)
        if recognition_only:
            rows = ocr.recognize_multi_lines(crop, recognition_only=True)
            if not rows or len(rows) != 1:
                return None
            value, confidence = rows[0][1]
            return value if confidence >= 0.72 else None
        if all_lines:
            rows = ocr.recognize_multi_lines(crop) or ()
            return "".join(value for _, (value, confidence) in rows if confidence >= 0.55) or None
        result = ocr.recognize_single_line(crop)
        return result[0] if result and result[1] >= 0.55 else None

    def click_region(self, box):
        ox, oy = auto.screenshot_pos[:2]
        scale = auto.screenshot_scale_factor or 1
        region = ((ox + box[0] * scale, oy + box[1] * scale),
                  (ox + box[2] * scale, oy + box[3] * scale))
        return self._dispatch_input(auto.click_element_with_pos, region)

    @staticmethod
    def find_control(*args, **kwargs):
        return auto.find_element(*args, **kwargs)

    @staticmethod
    def read_score_text(crop):
        return auto.get_single_line_text(crop)

    def click_control(self, *args, **kwargs):
        self._check_budget()
        return auto.click_element(*args, **kwargs)

    def mouse_action(self, position, action):
        return self._dispatch_input(auto.click_element_with_pos, position, action=action)

    @staticmethod
    def release_mouse():
        # 停止请求到达时，也必须释放已经按住的按钮。
        return auto.input_handler.mouse_up() is not False

    def drag_list(self, start, end, **kwargs):
        self._check_budget()
        return drag_list(auto, start, end, **kwargs)

    @staticmethod
    def read_screen():
        """同一次截图和整屏 OCR 的结果。"""
        started = perf_counter()
        image = CurrencyWarsIO.read_image()
        captured = perf_counter()
        try:
            auto.perform_ocr(raise_on_error=True)
        except Exception as error:
            failure = CurrencyWarsReadTimeout(f"OCR 识别失败：{error}")
            failure.image = image
            raise failure from error
        recognized = perf_counter()
        return Observation(image, auto.ocr_result, captured - started, recognized - captured)

    def _press_key(self, key, **receipt):
        return self._dispatch_input(auto.press_key, key, description=f"按键 {key}", **receipt)

    def _move_pointer(self, point):
        return self._dispatch_input(auto.park_mouse, point)

    def _dispatch_input(self, send, *args, mark_sent=None, before_input=None, description=None, **kwargs):
        self._check_budget()
        journal = getattr(self, "_run_log", None)
        if getattr(getattr(auto, "input_handler", None), "reports_dispatch", False) is True:
            dispatched_at = None

            def record_dispatch(now):
                nonlocal dispatched_at
                dispatched_at = now

            try:
                with observe_input_dispatch(record_dispatch, deadline=self.deadline):
                    return send(*args, **kwargs)
            finally:
                if dispatched_at is not None:
                    # 状态变更和日志在后台输入锁外执行。
                    if journal and description:
                        journal.input(description, reported=True)
                    if mark_sent is not None:
                        mark_sent(dispatched_at)
                    if before_input is not None:
                        before_input()
        if mark_sent is not None:
            mark_sent()
        if before_input is not None:
            before_input()
        if journal and description:
            journal.input(description, reported=False)
        return send(*args, **kwargs)

    def click(self, point, *, hold=CLICK_HOLD, before_click=None, mark_sent=None):
        x, y = point
        pos = auto.find_element((x / 1920, y / 1080, 0, 0), "crop",
                                take_screenshot=False, need_ocr=False)
        if pos is None:
            raise CurrencyWarsActionUnready("未能映射游戏窗口点击坐标")
        return self._dispatch_input(auto.click_element_with_pos, pos, press_duration=hold,
                                    mark_sent=mark_sent, before_input=before_click, description=f"点击 {point}")

    def drag(self, start, end, *, duration=0.5, end_pause=0.10, park=None, before_drag=None, mark_sent=None):
        src = start[0] / 1920, start[1] / 1080
        dst = end[0] / 1920, end[1] / 1080

        def drag():
            delivered = auto.drag_mouse(src, dst, duration=duration, end_pause=end_pause, take_screenshot=False)
            if delivered is not False and park is not None:
                auto.park_mouse((park[0] / 1920, park[1] / 1080))
            return delivered

        return self._dispatch_input(drag, mark_sent=mark_sent, before_input=before_drag,
                                    description=f"拖动 {start} → {end}")
