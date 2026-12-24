"""大黑塔、流萤的共享事实和操作边界。"""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from tasks.weekly import currency_wars_driver as cw
from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_strategies import _facts, _run_log
from tasks.weekly.currency_wars_strategies import s2_firefly_hanya as fly
from tasks.weekly.currency_wars_strategies import s2_herta_high as herta


def team(*slots):
    return cw.Board("", 8, 90, 1, 2, 2, (2, 6), slots)


def test_unknown_stage_and_alias_identity():
    unit = cw.Unit("千冶刃", True, False, 1)
    slot = cw.Slot("front", 0, (200, 300), True, unit)
    board = team(slot, replace(slot, blocked=True), replace(slot, occupied=False))
    assert _facts.progress(board) == (0, 0)
    assert cw._progress(replace(board, final_node="")) == (0, 0, False)
    assert cw._progress(replace(board, stage="3-7", final_node="3-7")) == (3, 7, True)
    assert _facts.owned(board, "千冶·刃") == (slot,)
    assert cw._owned(board, "干冶·刃") == (slot,)
    assert not _facts.owned(board, "刃")
    assert slot.unit.name == "千冶刃"


def test_unknown_equipment_is_not_an_empty_loadout():
    slot = cw.Slot("front", 0, (200, 300), True, cw.Unit("流萤", True, False, 1, equipment=2))
    assert _facts.known_worn(slot, {slot.point: ("轮滑鞋", "")}) is None
    assert _facts.known_worn(slot, {slot.point: ("轮滑鞋",)}) is None
    empty = replace(slot, unit=replace(slot.unit, equipment=0))
    assert _facts.known_worn(empty, {}) == ()
    assert _facts.known_worn(empty, {slot.point: ("轮滑鞋",)}) is None


def test_projector_charges_require_all_matching_cells():
    a = cw.Consumable("员工投影仪", (1, 2), 2)
    b = replace(a, point=(3, 4), charges=None)
    view = cw.PrepSnapshot(team(), consumables=(a, b))
    assert view.consumable_charges(a.name) is None
    assert replace(view, consumables=(a, replace(b, charges=1))).consumable_charges(a.name) == 3
    assert view.consumable_charges("完美投影仪") == 0


@pytest.mark.parametrize("factory", (herta.HertaAutonomousStrategy, fly.FireflyAutonomousStrategy))
def test_order_and_reward_point_are_strategy_decisions(factory):
    strategy = factory()
    board = replace(team(), stage="1-8")
    assert strategy.prioritize_minerals(board)
    assert strategy.open_box_for_space(board)
    state = cw.DialogSnapshot(cw.Page.CHOICE, "简易武装箱", board.stage, detail_points=((500, 230), (325, 230)))
    assert strategy.decide_dialog(state).point == (325, 230)
    assert strategy.record_battle_health(cw.BattleHealth(3, "1-8", None)) is None


def test_no_notification_handler_does_not_grant_permission():
    assert not herta.HertaAutonomousStrategy().authorize_experience_retry(team(), cw.BuyExpAction())
    assert not _run_log.RunLog().tracked_employees
    assert herta.HertaRunner.tracked_employees is fly.FireflyRunner.tracked_employees


def test_one_detection_per_image():
    first = object.__new__(ui.Frame)
    first._reward_orbs_in = Mock(return_value=((1200, 220),))
    first.large_gold_orbs = ()
    assert first.reward_orbs() == first.reward_orbs(include_large=True)
    first._reward_orbs_in.assert_called_once()
    second = object.__new__(ui.Frame)
    second._reward_orbs_in = Mock(return_value=())
    assert not second.reward_orbs()
    second._reward_orbs_in.assert_called_once()


def test_shared_recipes_preserve_firefly_selection():
    assert len(cw.S2_RECIPES) == 36
    assert len(fly.RECIPES) == 28
    assert len(fly.BASE_RECIPES) == 23
    assert set(fly.BASE_RECIPES.items()) < set(fly.RECIPES.items())
    assert set(fly.RECIPES.items()) < {(frozenset(pair), product) for pair, product in cw.S2_RECIPES.items()}


def test_log_links_plan_input_and_pending_at_node_end(monkeypatch):
    lines = []
    monkeypatch.setattr(_run_log.log, "info", lines.append)
    events = _run_log.RunLog(pending=lambda: ("调位落点",))
    events.stage_changed("2-4")
    events.plan("备战", cw.BuyExpAction(times=2, budget=8))
    step = events.enter("买经验", action=True)
    events.input("F", True)
    events.leave(step)
    events.stage_changed("2-5")
    assert sum("操作#1" in line for line in lines) >= 3
    assert any("节点汇总" in line and "调位落点" in line for line in lines)
    assert not events.plan_number


def test_summary_keeps_trade_separate_and_does_not_merge_recovery_clicks(monkeypatch):
    lines = []
    monkeypatch.setattr(_run_log.log, "info", lines.append)
    events = _run_log.RunLog()
    events.stage_changed("3-6")
    events.board(replace(team(), stage="3-6", gold=15), {})
    events.plan("商店", cw.RefreshShopAction())
    first = events.enter("刷新", action=True)
    events.leave(first, error=TimeoutError("未派发"))
    close = events.enter("关店", action=True)
    events.input("点击", True)
    events.leave(close)
    events.trade("出售", 15, 23)
    events.observe("角色详情")
    step = events.enter("未退出角色详情", action=True)
    events.input("点击", True)
    events.leave(step, error=TimeoutError("总时限"))
    events.stage_changed("3-7")
    assert any("操作#1.1" in s and "未记录派发" in s for s in lines)
    assert any("操作#1.2" in s and "收到画面回执" in s for s in lines)
    summary = next(s for s in lines if "节点汇总" in s)
    assert "金币15→15" in summary and "出售 15→23金" in summary
    assert "待核实=输入#1.3 未退出角色详情" in summary and "最后页面=角色详情" in summary
    assert not events.last_trade and not events.pending_inputs
