"""L5 大黑塔与流萤共同采用的运营选择。其他阵容不默认继承。"""

from tasks.weekly import currency_wars_driver as cw


TRACKED_EMPLOYEES = ("大黑塔", "流萤")


class S2Policy(cw.StrategyNotifications):
    """可分别覆盖领取顺序和缺名奖励的选位规则。"""

    @staticmethod
    def decide_blade_restore(slot, item, remaining, before, after):
        """只补穿退回的原件。原本已有同名装备时需能分辨新增的实物格。"""
        old = {point for point, name in before if name == item}
        choices = [point for point, name in after if name == item and point not in old]
        if len(choices) == 1:
            return cw.EquipInventoryItemAction(
                slot, item, source_cell=choices[0], expected_worn=tuple(remaining), allow_retry_once=False,
                allow_basic_transfer=item in cw.BASIC,
            )

    @staticmethod
    def prioritize_minerals(board: cw.Board) -> bool:
        return True

    @staticmethod
    def open_box_for_space(board: cw.Board) -> bool:
        return True

    @staticmethod
    def reward_position(state: cw.DialogSnapshot):
        return min(state.detail_points, key=lambda point: point[0], default=state.fallback_point)
