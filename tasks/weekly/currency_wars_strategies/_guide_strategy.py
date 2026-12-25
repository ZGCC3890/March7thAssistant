"""本局明确选取的攻略。采用与固定阵容相同的纯决策算法，名单只来自本次识别。"""

from tasks.weekly import currency_wars_driver as cw
from tasks.weekly.currency_wars_strategies._anaxa_serval_policy import AnaxaServalPolicy


class GuideStrategy(AnaxaServalPolicy):
    def __init__(self, guide: cw.GuideInput):
        if not guide.confirmed:
            raise ValueError("推荐攻略未确认阵容、站位或核心")
        self.guide = guide
        super().__init__("inmatch_guide", "局内推荐攻略", guide.lineup, None)

    def decide_prep(self, state):
        if state.board.lineup != self.lineup:
            return cw.BlockPrepAction("局内推荐攻略与当前棋盘的阵容不符，停止备战")
        return super().decide_prep(state)
