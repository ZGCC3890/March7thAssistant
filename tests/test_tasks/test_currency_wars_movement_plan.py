"""两套自主策略共用的成组调位、三星证据和战前授权。"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tasks.weekly import currency_wars_catalog as registry
from tasks.weekly import currency_wars_driver as cw
from tasks.weekly.currency_wars_strategies import _facts as facts
from tasks.weekly.currency_wars_strategies import _workflow as workflow


@pytest.fixture(params=(registry.HIGH_HERTA, registry.HIGH_FIREFLY))
def runner(request):
    policy = registry.load_strategy(request.param)
    task = policy.RUNNER()
    task.autonomous_strategy = policy.AUTONOMOUS_STRATEGY()
    return task


def card(zone, index, name=None, stars=1):
    unit = cw.Unit(name, True, True, stars, equipment=0) if name else None
    y = {"front": 400, "back": 550, "bench": 700}[zone]
    return cw.Slot(zone, index, (500 + 100 * index, y), bool(unit), unit)


def board(*slots):
    return cw.Board("2-1", 16, 80, 2, 2, 5, (2, 12), slots, final_node="3-7")


def test_chain_uses_current_card_and_skips_verified_prefix():
    first, core, spare = card("front", 0, "星期日"), card("front", 1, "流萤"), card("bench", 0)
    initial = board(first, core, spare)
    # 第三步引用初始棋盘上的空位，推算时必须从第二步后的棋盘取得人物。
    plan = ((first, spare), (core, first), (spare, core))
    done = facts.after_moves(initial, plan)
    assert done.used == 2 and done.empty_bench == (spare,)
    assert done.slots[0].unit == core.unit and done.slots[1].unit == first.unit
    parked = facts.after_move(initial, first, spare)
    follow = ((core, facts.empty_slot(first)), (parked.slots[2], facts.empty_slot(core)))
    after_second = facts.after_move(parked, *follow[0])
    action = workflow.next_deployment_move(after_second, follow)
    assert (action.source, action.target) == follow[1]
    assert not action.remaining
    assert workflow.next_deployment_move(done, follow) is None


def test_duplicate_already_on_field_blocks_rejoining_after_popup():
    source = card("bench", 0, "白露")
    target = card("back", 1)
    changed = replace(board(card("front", 0, "白露"), source, target), used=1)
    assert isinstance(workflow.next_deployment_move(changed, ((source, target),)), cw.BlockPrepAction)


@pytest.mark.parametrize("recovered", [True, False])
def test_recheck_pending_move_before_restore(runner, monkeypatch, recovered):
    first, other = card("front", 0, "桂乃芬"), card("front", 1, "雪衣")
    entrant, spare = card("bench", 0, "刻律德菈"), card("bench", 1)
    initial = board(first, other, entrant, spare)
    runner._hold_move(initial, (first, spare))
    runner.deployment_moves = ((entrant, facts.empty_slot(first)),)
    parked = facts.after_move(initial, first, spare)
    uncertain = replace(parked, slots=(*parked.slots[:2], replace(entrant, unit=None), parked.slots[3]))
    frame = SimpleNamespace(stage=initial.stage, page=cw.Page.BOARD)
    monkeypatch.setattr(runner, "_observe", lambda: frame)
    read = Mock(return_value=(frame, parked if recovered else uncertain))
    monkeypatch.setattr(runner, "_read_board", read)
    dispatch = Mock(return_value=frame)
    rollback = Mock(return_value=frame)
    monkeypatch.setattr(runner, "_execute_autonomous_prep", dispatch)
    monkeypatch.setattr(runner, "_recover_move", rollback)
    assert runner._resume_deployment(frame, uncertain) is frame
    read.assert_called_once_with(frame)
    if recovered:
        dispatch.assert_called_once_with(frame, parked, cw.MoveUnitAction(*runner.deployment_moves[0]))
        rollback.assert_not_called()
    else:
        dispatch.assert_not_called()
        rollback.assert_called_once_with(frame, uncertain)


@pytest.mark.parametrize("runner", [registry.HIGH_FIREFLY], indirect=True)
def test_unclear_equipped_successor_rereads_before_rollback(runner, monkeypatch):
    first, spare = card("back", 0, "翡翠"), card("bench", 1)
    entrant = card("bench", 0, "翡翠")
    entrant = replace(entrant, unit=replace(entrant.unit, equipment=1))
    initial = board(card("front", 1, "流萤"), first, entrant, spare)
    parked = facts.after_move(initial, first, spare)
    runner._hold_move(initial, (first, spare))
    runner._held_successor = entrant
    runner.deployment_moves = ((entrant, facts.empty_slot(first)),)
    frame = SimpleNamespace(stage=initial.stage, page=cw.Page.BOARD,
                            card_equipment=lambda slot: slot.unit.equipment)
    monkeypatch.setattr(runner, "_observe", lambda: frame)
    monkeypatch.setattr(runner, "_card_stars", lambda *_: None)
    read = Mock(return_value=(frame, parked))
    rollback = Mock(return_value=frame)
    monkeypatch.setattr(runner, "_read_board", read)
    monkeypatch.setattr(runner, "_recover_move", rollback)
    assert runner._resume_deployment(frame, parked) is frame
    read.assert_called_once_with(frame)
    rollback.assert_called_once_with(frame, parked)


def test_three_star_conflict_is_per_core_and_layout(runner):
    name = runner.independent_three_star
    other = "流萤" if name == "大黑塔" else "大黑塔"
    b = board(card("front", 0, name, 3), card("front", 1, other, 3))
    offer = cw.Offer(name, cw.S2_SUPPLY_COSTS[name], (100, 100), 0)
    shop = cw.ShopSnapshot(b, 1, (offer,))
    assert runner._review_offer_stars(replace(shop, unavailable_columns=frozenset({0}))).board == b
    invalid = replace(offer, cost=offer.cost + 1)
    assert runner._review_offer_stars(replace(shop, offers=(invalid,))).board == b
    state = runner._review_offer_stars(shop)
    assert state.offer_contradicts_stars
    assert state.board.slots[0].unit.stars is None and state.board.slots[1].unit.stars == 3
    assert b.slots[0].unit.stars == 3
    checks = [runner.star_review.begin(b, 9) for _ in range(4)]
    assert [check.paused for check in checks] == [False, False, False, True]


def test_restore_only_new_copy_of_original_item(runner):
    owner = card("front", 0, runner.independent_three_star)
    before = (((1400, 450), "永动机"),)
    after = (*before, ((1400, 550), "永动机"))
    choose = runner.autonomous_strategy.decide_blade_restore
    action = choose(owner, "永动机", ("甲", "乙"), before, after)
    assert action.source_cell == (1400, 550) and action.expected_worn == ("甲", "乙")
    assert not action.allow_retry_once
    assert choose(owner, "永动机", ("甲", "乙"), (), after) is None


def test_explicit_block_is_never_overridden_on_second_attempt(runner, monkeypatch):
    b = board(card("front", 0, "雪衣"), card("front", 1, "翡翠"))
    runner.last_board = b
    runner._fight_returns[b.stage] = (0, b.used, b.capacity, b.slots)
    frame = SimpleNamespace(stage=b.stage, board_advance=SimpleNamespace(text="出战"), capacity=(2, 2))
    plan = cw.BattlePlan(None, blocked="保留现场")
    monkeypatch.setattr(runner.autonomous_strategy, "decide_battle", Mock(return_value=plan))
    with pytest.raises(workflow.CurrencyWarsUnavailable, match="保留现场"):
        runner._advance_autonomous_board(frame)
    runner._pending_move_check = object()
    with pytest.raises(workflow.CurrencyWarsUnavailable, match="调位待核实"):
        runner._advance_autonomous_board(frame)
