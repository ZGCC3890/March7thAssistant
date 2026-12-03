"""由游戏推荐阵容运营；启用局内攻略时按读到的阵容继续。"""
from tasks.weekly.currency_wars_strategies._workflow import StrategyRunner
from tasks.weekly.currency_wars_ui import Page

DISPLAY_NAME = "默认"
ORDER = 0
LINEUP = None


class DefaultRunner(StrategyRunner):
    def _plan_board(self, frame, stage):
        if not self.default_strategy:
            return super()._plan_board(frame, stage)
        frame = self._prepare_default_team(frame)
        if frame.page != Page.BOARD or frame.stage != stage:
            return frame
        frame, board = self._read_default_board(frame)
        if board is None:
            return frame
        if (stage == "1-1" and not board.front_count and frame.board_advance
                and frame.board_advance.text == "出战"
                and not any(s.unit and s.unit.front and not s.blocked for s in board.slots)):
            return self._recruit_default_opening_front(frame, board)
        return self._finish_preparation(frame, board)


RUNNER = DefaultRunner
