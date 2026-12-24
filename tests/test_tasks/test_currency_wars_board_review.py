"""大黑塔和流萤共用的读盘、穿戴核验与售后恢复。"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image

from tasks.weekly import currency_wars_driver as cw
from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_strategies import _workflow as runtime
from tasks.weekly.currency_wars_strategies import s2_firefly_hanya as fly
from tasks.weekly.currency_wars_strategies import s2_herta_high as herta


@pytest.fixture(params=[(fly, "流萤"), (herta, "大黑塔")], ids=["firefly", "herta"])
def scene(request, monkeypatch):
    module, name = request.param
    runner = module.RUNNER()
    runner.autonomous_strategy = module.AUTONOMOUS_STRATEGY()
    runner.mode = "normal"
    card = cw.Slot("front", 1, (888, 405), True, cw.Unit(name, True, False, 2, True, equipment=1))
    raw = replace(card, unit=None)
    portrait = np.full((12, 12, 3), 70, np.uint8)
    mark = np.full((12, 16, 3), 50, np.int16)
    frame = SimpleNamespace(
        page=cw.Page.BOARD, stage="1-8", capacity=(1, 6), gold=47, squad_health=32, level=6,
        experience=None, experience_cost=4, slots=lambda: (raw,), field_count_matches=lambda _: True,
        card_role=lambda _: (True, False), card_stars=lambda *a, **kw: None, slot_mark=lambda _: portrait,
        slot_portrait_matches=lambda *a: True, card_equipment=lambda _: 1, field_equipment=Mock(return_value=(None,)),
        gear_icon_marks=lambda *_: (mark.copy(),), assigned_halo=lambda _: False, inventory_cells=(),
        worn_icons_match=lambda s, a, b: np.array_equal(a[0], b[0]), slot_occupied=lambda _: True,
    )
    runner.slot_cache["front", 1] = runtime.SlotIdentity(portrait.astype(np.int16), name, True, portrait, 2)
    runner._star_history[name] = {card.point: 2}
    runner.confirmed_copies[name] = 3
    worn = ("反重力皮靴",)
    runner._remember_autonomous_worn(card, worn)
    runner._gear_marks[card.point] = (mark.copy(),)
    runner._observe_autonomous_inventory(frame.stage, (), ((card.point, worn),), frame=frame)
    runner.autonomous_equip_done.add(frame.stage)
    monkeypatch.setattr(runner, "_observe", Mock(return_value=frame))
    monkeypatch.setattr(runner, "_observe_battle_progress", Mock())
    monkeypatch.setattr(runner, "_inspect_slot_gear", Mock(return_value=(frame, worn)))
    return runner, frame, card, mark


@pytest.mark.parametrize("count", range(4))
@pytest.mark.parametrize("edge", [475, 480])
def test_card_bottom_highlight_does_not_join_separate_icons(count, edge):
    card = cw.Slot("front", 0, (745, 405), True)
    canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
    gold = (232, 186, 70)
    canvas[edge:edge + 3, 670:811] = gold
    for i in range(count):
        x = round(736 + (i - (count - 1) / 2) * 41.5)
        cv2.rectangle(canvas, (x - 18, 466), (x + 18, 501), gold, 2)
    assert ui.Frame(Image.fromarray(canvas), ()).card_equipment(card) == count


def test_whole_emblem_uses_existing_atlas_before_slow_search(monkeypatch):
    canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
    icon = ui.equipment_art()["群攻星徽"][0]
    canvas[368:436, 1812:1880] = cv2.resize(icon, (68, 68))
    frame = ui.Frame(Image.fromarray(canvas), ())
    monkeypatch.setattr(frame, "_nearby_equipment_art", lambda *a: None)
    monkeypatch.setattr(frame, "_bag_symbol", lambda *a: None)
    monkeypatch.setattr(frame, "advanced_item_tile", lambda *a: True)
    monkeypatch.setattr(ui, "equipment_name", lambda *a, **kw: None)
    monkeypatch.setattr(frame, "_finished_icon", Mock(side_effect=AssertionError("不应再次逐件缩放")))
    assert frame.equipment_icon(1844, 402) == "群攻星徽"


def test_detail_count_correction_is_local_and_tracks_outer_icons(scene):
    runner, frame, card, mark = scene
    side = mark.copy()
    frame.card_equipment = lambda _: 3
    frame.gear_icon_marks = lambda _, n: (side.copy(), mark.copy(), side.copy()) if n == 3 else (mark.copy(),)
    frame.field_equipment.return_value = (None, "反重力皮靴", None)
    for _ in range(5):
        _, board = runner._read_board(frame)
        assert board.field[0].unit.equipment == 1
        assert frame.stage in runner.autonomous_equip_done
    runner._inspect_slot_gear.assert_called_once()
    frame.stage = "2-2"
    runner._read_board(frame)
    assert runner._inspect_slot_gear.call_count == 2
    runner.autonomous_equip_done.add(frame.stage)
    side[:] = 155
    actual = ("红钻", "反重力皮靴", "蓝钻")
    runner._inspect_slot_gear.return_value = frame, actual
    _, board = runner._read_board(frame)
    assert runner._inspect_slot_gear.call_count == 3
    assert runner._autonomous_loadouts(board) == (((card.point, actual),), ())
    assert frame.stage not in runner.autonomous_equip_done
    assert not runner._gear_corrections


def test_missing_stars_do_not_reopen_confirmed_equipment(scene):
    runner, frame, card, _ = scene
    for _ in range(10):
        _, board = runner._read_board(frame)
        assert board.field[0].unit.stars == 2
        worn, missing = runner._autonomous_loadouts(board)
        assert not missing and worn == ((card.point, ("反重力皮靴",)),)
        runner._observe_autonomous_inventory(frame.stage, (), worn, frame=frame)
        assert frame.stage in runner.autonomous_equip_done
    runner._inspect_slot_gear.assert_not_called()
    assert not runner.autonomous_steps[frame.stage]


def test_changed_icons_are_checked_once_after_star_correction(scene):
    runner, frame, card, mark = scene
    mark[:] = 100
    runner._inspect_slot_gear.return_value = frame, ("光速螺旋桨",)
    for _ in range(2):
        _, board = runner._read_board(frame)
        assert runner._autonomous_loadouts(board) == (((card.point, ("光速螺旋桨",)),), ())
    runner._inspect_slot_gear.assert_called_once()
    assert runner._inspect_slot_gear.call_args.args[1].unit.stars == 2
    assert frame.stage not in runner.autonomous_equip_done


def test_complete_icon_read_replaces_changed_item_without_detail(scene):
    runner, frame, card, mark = scene
    mark[:] = 200
    frame.field_equipment.return_value = ("光速螺旋桨",)
    _, board = runner._read_board(frame)
    assert runner._autonomous_loadouts(board) == (((card.point, ("光速螺旋桨",)),), ())
    runner._inspect_slot_gear.assert_not_called()


def test_new_detail_and_recovered_stars_share_one_observation(scene, monkeypatch):
    runner, frame, card, _ = scene
    runner.slot_cache.clear()
    detail = SimpleNamespace(
        page=cw.Page.DETAIL, employee_name=lambda **_: card.unit.name, find=lambda *a, **kw: None,
        employee_output=lambda **_: True, equipped_names=Mock(return_value=("垃圾袋",)),
    )
    monkeypatch.setattr(runner, "_open_detail", Mock(return_value=detail))
    monkeypatch.setattr(runner, "_close_detail", lambda _, **kw: frame)
    for _ in range(2):
        _, board = runner._read_board(frame)
        assert board.field[0].unit.stars == 2
        assert runner._autonomous_loadouts(board) == (((card.point, ("垃圾袋",)),), ())
    runner._open_detail.assert_called_once()
    detail.equipped_names.assert_called_once()
    runner._inspect_slot_gear.assert_not_called()


@pytest.mark.parametrize("change", ["stars", "empty", "count"])
def test_real_change_still_invalidates_gear(scene, change):
    runner, frame, card, _ = scene
    stars = 3 if change == "stars" else 2
    actual = {"stars": ("垃圾袋",), "empty": (), "count": ("垃圾袋", "轮滑鞋")}[change]
    frame.card_stars = lambda *a, **kw: stars
    frame.card_equipment = lambda _: len(actual)
    runner._inspect_slot_gear.return_value = frame, actual
    _, board = runtime.StrategyRunner._read_board(runner, frame)
    assert runner._autonomous_loadouts(board) == (((card.point, actual),), ())
    runner._inspect_slot_gear.assert_called_once()
    assert frame.stage not in runner.autonomous_equip_done


def test_failed_read_only_suppresses_unchanged_evidence(scene, monkeypatch):
    runner, frame, card, mark = scene
    mark[:] = 90
    runner._inspect_slot_gear.return_value = frame, None
    with pytest.raises(runtime.SlotReadUnready) as failure:
        runner._read_board(frame)
    assert failure.value.gear_only
    monkeypatch.setattr(runner, "_park_pointer", Mock())
    monkeypatch.setattr(runner, "_stable_preparation", Mock(return_value=frame))
    runner.shop_catalog = catalog = object()
    assert runner._reread_autonomous(frame, frame.stage, failure.value) is frame
    assert runner.shop_catalog is catalog and (card.zone, card.index) in runner.slot_cache
    key = runner._autonomous_sync_key(frame.stage, card)
    frame.disassembly_tool = lambda: None
    frame.smelting_furnace = None
    monkeypatch.setattr(runner, "_inventory_equipment", lambda f: ())
    monkeypatch.setattr(runner.autonomous_strategy, "decide_inventory_equip", lambda _: cw.SkipEquipAction())
    for _ in range(3):
        _, board = runner._read_board(frame)
        assert key in runner.autonomous_equip_failed
        assert runner._autonomous_loadouts(board) == ((), board.field)
        runner._run_autonomous_inventory_equip(frame, board)
    assert runner.autonomous_steps[frame.stage] == 0
    runner._inspect_slot_gear.assert_called_once()
    mark[:] = 140
    _, board = runner._read_board(frame)
    assert key not in runner.autonomous_equip_failed
    frame.field_equipment.return_value = ("垃圾袋",)
    _, board = runner._read_board(frame)
    assert runner._autonomous_loadouts(board)[0] == ((card.point, ("垃圾袋",)),)


def test_detail_has_five_extra_observations_at_most(scene, monkeypatch):
    runner, frame, card, _ = scene
    detail = SimpleNamespace(page=cw.Page.DETAIL, stage=frame.stage,
                             employee_name=lambda **_: card.unit.name, equipped_names=Mock(return_value=(None,)))

    def wait(ready, seconds):
        assert seconds == runtime.AUTONOMOUS_DETAIL_SECONDS
        return next((detail for _ in range(10) if ready(detail)), None)

    monkeypatch.setattr(runner, "_wait", wait)
    assert runner._read_autonomous_detail_gear(detail, card, frame.stage) == (detail, None)
    assert detail.equipped_names.call_count == 6


@pytest.mark.parametrize("sample", [
    "908b45283c7b77556e8e879b7b4e6e48545f8b8779405d6842757e80659ead915e262669"
    "7b808b788962352e266a946126365e4e2d185a331f1f2e4f25295d7e5c2116211b275d7c",
    "9558301b6b7e655876a296875c63545062707097594a5c4b4d747783879aa6a4352b228c"
    "854eb2658b463826415f9440293c6f382a1927361c23364e232e627251191a221b265e7b",
])
def test_trash_bag_inner_samples_in_field_and_scaled_detail(sample, monkeypatch):
    # 3-6 实际棋盘前后台图标的 9×8 亮度采样，详情区域使用缩放样本。
    gray = np.frombuffer(bytes.fromhex(sample), np.uint8).reshape(8, 9)
    pixels = np.zeros((1080, 1920, 3), np.uint8)
    pixels[471:495, 727:751] = cv2.resize(gray, (24, 24))[..., None]
    pixels[800:834, 1629:1663] = cv2.resize(gray, (34, 34))[..., None]
    frame = ui.Frame(Image.fromarray(pixels), ())
    monkeypatch.setattr(frame, "card_equipment", lambda _: 1)
    assert frame.field_equipment(cw.Slot("front", 0, (745, 405), True)) == ("垃圾袋",)
    assert frame.equipment_icon(1646, 817, worn=True) == "垃圾袋"
    assert frame.equipment_icon(1731, 817, worn=True) is None
    core = pixels[471:495, 727:751].copy()
    assert not ui._worn_trash_bag(core[:, ::-1])
    core[:12] = 0
    assert not ui._worn_trash_bag(core)


@pytest.mark.parametrize("replacement", [False, True])
def test_sale_rechecks_only_original_slot_and_records_once(scene, monkeypatch, replacement):
    runner, frame, card, _ = scene
    slot = cw.Slot("bench", 5, (940, 912), True)
    old = np.full((12, 12, 3), 20, np.uint8)
    key = frame.stage, slot.point
    runner.reserve_sales[key] = runtime.ReserveSaleAttempt(
        "乱破", 15, frame.capacity, old, 1, (None, ("轮滑鞋",)), 23, forced=True, copies_after_sale=0,
    )
    record = Mock()
    monkeypatch.setattr(runner.autonomous_strategy, "record_sale", record)
    frame.shop_open = False
    frame.gold = 23
    frame.slot_occupied = lambda p: p != slot.point
    assert runner._finish_forced_sale(frame, key, slot)
    assert not runner._finish_forced_sale(frame, key, slot)
    assert key in runner._sold_slots
    other = runner.slot_cache[card.zone, card.index]

    def screen(value):
        current = SimpleNamespace(**vars(frame))
        current.bench_slots = lambda: (replace(slot, occupied=value is not None),)
        current.slot_mark = lambda _: np.full_like(old, value)
        current.slot_occupied = lambda _: value is not None
        current.card_stars = lambda *a, **kw: 1
        current.card_equipment = lambda _: 0
        return current

    stable = screen(155 if replacement else None)
    observations = [screen(None), screen(20), stable, stable]
    monkeypatch.setattr(runner, "_wait", lambda ready, _: next((f for f in observations if ready(f)), None))
    detail = SimpleNamespace(
        page=cw.Page.DETAIL, employee_deployment_locked=lambda: False, find=lambda *a, **kw: None,
        employee_name=lambda **_: "白露", employee_output=lambda **_: False, equipped_names=lambda: (),
    )
    monkeypatch.setattr(runner, "_open_detail", Mock(return_value=detail))
    monkeypatch.setattr(runner, "_close_detail", lambda _: stable)
    fresh, board = runner._read_board(screen(20), bench_only=True)
    assert fresh is stable and key not in runner._sold_slots
    assert board.slots[0].occupied is replacement
    assert runner.slot_cache[card.zone, card.index] is other
    assert (card.point, card.unit.name, 2) in runner.autonomous_worn_gear
    assert runner._open_detail.call_count == int(replacement)
    if replacement:
        assert board.slots[0].unit.name == "白露"
    record.assert_called_once_with("乱破", None, ("轮滑鞋",))


def test_sale_residual_portrait_never_becomes_a_new_card(scene, monkeypatch):
    runner, frame, card, _ = scene
    key = frame.stage, card.point
    runner._sold_slots[key] = frame.slot_mark(card.point)
    monkeypatch.setattr(runner, "_wait", lambda ready, _: frame if ready(frame) else None)
    monkeypatch.setattr(runner, "_open_detail", Mock())
    with pytest.raises(runtime.SlotReadUnready, match="出售后原格"):
        runner._read_board(frame)
    assert key in runner._sold_slots
    runner._open_detail.assert_not_called()


def test_name_failure_preserves_other_cards_catalog_and_receipt(scene, monkeypatch):
    runner, frame, card, _ = scene
    other = ("bench", 6)
    runner.slot_cache[other] = cached = runner.slot_cache["front", 1]
    runner.shop_catalog = catalog = object()
    runner._pending_equipment = receipt = object()
    monkeypatch.setattr(runner, "_park_pointer", Mock())
    monkeypatch.setattr(runner, "_stable_preparation", Mock(return_value=frame))
    error = runtime.SlotReadUnready(card, "目标不稳定")
    runner._reread_autonomous(frame, frame.stage, error)
    assert runner.slot_cache == {other: cached}
    assert runner._pending_equipment is receipt and runner.shop_catalog is catalog
    assert not runner.autonomous_worn_gear


def test_open_detail_timeout_keeps_slot_context(scene, monkeypatch):
    runner, frame, card, _ = scene
    runner.slot_cache.clear()
    monkeypatch.setattr(runner, "_open_detail", Mock(side_effect=runtime.CurrencyWarsActionUnready("未输入")))
    monkeypatch.setattr(runner, "_wait", Mock(return_value=None))
    with pytest.raises(runtime.SlotReadUnready, match="未输入") as caught:
        runner._read_board(frame)
    assert caught.value.slot.point == card.point and not caught.value.gear_only
    runner._open_detail.assert_called_once()


def test_trash_bag_does_not_override_other_equipment_art():
    for name, tiles in ui.equipment_art().items():
        if name != "垃圾袋":
            for tile in tiles:
                assert not ui._worn_trash_bag(cv2.resize(tile, (24, 24))), name
                assert not ui._worn_trash_bag(cv2.resize(tile, (48, 48))), name


def test_node_and_match_boundaries_clear_transient_reads(scene):
    runner, frame, card, _ = scene
    runner._mark_gear_failure(frame, card)
    key = runner._autonomous_sync_key(frame.stage, card)
    runner._sold_slots[frame.stage, (940, 912)] = frame.slot_mark(card.point)
    frame.stage = "1-9"
    runner._read_board(frame)
    assert not runner._failed_gear_reads and not runner._sold_slots
    assert key not in runner.autonomous_equip_failed
    runner._mark_gear_failure(frame, card)
    runner._sold_slots[frame.stage, (940, 912)] = frame.slot_mark(card.point)
    runner._reset_board_tracking()
    assert not runner._failed_gear_reads and not runner._sold_slots


@pytest.mark.parametrize("missing", ["stars", "count"])
def test_temporary_unknown_is_not_an_unequip_or_a_verified_loadout(scene, monkeypatch, missing):
    runner, frame, card, _ = scene
    runner._star_history.clear()
    runner.confirmed_copies.clear()
    if missing == "count":
        frame.card_stars = lambda *a, **kw: 2
        frame.card_equipment = lambda _: None
    notify = Mock()
    monkeypatch.setattr(runner.autonomous_strategy, "observe_inventory", notify)
    _, board = runner._read_board(frame)
    worn, _ = runner._autonomous_loadouts(board)
    assert not worn
    runner._observe_autonomous_inventory(frame.stage, (), worn, board=board, frame=frame)
    notify.assert_called_once_with((), ())
    assert frame.stage in runner.autonomous_equip_done
    frame.card_stars = lambda *a, **kw: 2
    frame.card_equipment = lambda _: 1
    _, board = runner._read_board(frame)
    worn, _ = runner._autonomous_loadouts(board)
    assert worn == ((card.point, ("反重力皮靴",)),)
    runner._observe_autonomous_inventory(frame.stage, (), worn, board=board, frame=frame)
    assert frame.stage in runner.autonomous_equip_done
    runner._inspect_slot_gear.assert_not_called()


def test_board_changed_after_gear_detail_does_not_commit_stale_gear(scene):
    runner, frame, card, mark = scene
    changed = SimpleNamespace(**vars(frame))
    changed.slot_occupied = lambda _: False
    mark[:] = 150
    runner._inspect_slot_gear.return_value = changed, ("轮滑鞋",)
    with pytest.raises(runtime.SlotReadUnready, match="原角色已变化"):
        runner._read_board(frame)
    assert not runner.autonomous_worn_gear


def _prepare_scene(scene, monkeypatch):
    runner, frame, card, _ = scene
    frame.__dict__.update(
        active_reward_node=False, inventory_craft_buttons=None, halo_preview=lambda: False, s2_consumables=(),
        privilege_card_unlocated=False, board_advance=None, disassembly_tool=lambda: (1750, 810),
        wrench_charges=lambda _: 2, smelting_furnace=None, rail_entry=lambda: None, reward_orbs=lambda **_: (),
    )
    runner.pointer_parked_stage = frame.stage
    monkeypatch.setattr(runner, "_settle_board", lambda f: f)
    monkeypatch.setattr(runner, "_inventory_equipment", lambda f: ())
    monkeypatch.setattr(runner, "_box_button", lambda f: None)
    monkeypatch.setattr(runner, "_autonomous_sale_blocks", lambda *a, **kw: frozenset())
    return runner, frame, card


@pytest.mark.parametrize("change", [False, True])
def test_repeated_empty_equipment_returns_control_to_strategy(scene, monkeypatch, change):
    runner, frame, _ = _prepare_scene(scene, monkeypatch)
    decisions = []

    def decide(state):
        decisions.append(state)
        if "配装" in state.deferred_ops:
            return cw.OpenShopAction()
        assert len(decisions) < 5
        return cw.RunEquipAction()

    def skip(state):
        if change and len(decisions) == 1:
            frame.gold += 1
        return cw.SkipEquipAction()

    monkeypatch.setattr(runner.autonomous_strategy, "decide_prep", decide)
    monkeypatch.setattr(runner.autonomous_strategy, "decide_inventory_equip", skip)
    shop = SimpleNamespace(page=cw.Page.SHOP)
    monkeypatch.setattr(runner, "_run_autonomous_shop", Mock(return_value=shop))
    assert runner._run_autonomous_prepare(frame) is shop
    assert len(decisions) == (4 if change else 3)
    assert "配装" not in runner._autonomous_deferred(frame.stage)
    runner._run_autonomous_shop.assert_called_once()


def test_prepare_with_wrench_empty_bag_and_covered_stars_moves_on(scene, monkeypatch):
    runner, frame, card = _prepare_scene(scene, monkeypatch)
    execute = Mock(return_value=SimpleNamespace(page=cw.Page.SHOP))
    monkeypatch.setattr(runner, "_execute_autonomous_prep", execute)
    decide = Mock(wraps=runner.autonomous_strategy.decide_prep)
    monkeypatch.setattr(runner.autonomous_strategy, "decide_prep", decide)
    for _ in range(10):
        runner._run_autonomous_prepare(frame)
        state = decide.call_args.args[0]
        assert state.equip_done and not state.equip_sync_needed
        assert state.worn_gear == ((card.point, ("反重力皮靴",)),)
    assert execute.call_count == 10
    assert not any(isinstance(call.args[-1], cw.RunEquipAction) for call in execute.call_args_list[1:])
    assert runner.autonomous_steps[frame.stage] == 10
    runner._inspect_slot_gear.assert_not_called()


@pytest.mark.parametrize("source", ["fresh", "cached", "portrait_changed", "star_flicker", "missing", "wrong_name"])
def test_new_card_only_reuses_current_detail_after_three_stable_reads(scene, monkeypatch, source):
    runner, frame, card, _ = scene
    name = card.unit.name
    runner.confirmed_copies[name] = 0
    runner._star_history.clear()
    if source != "cached":
        runner.slot_cache.clear()
    frame.card_stars = lambda *a, **kw: 1
    frame.card_equipment = lambda _: 0
    detail = SimpleNamespace(page=cw.Page.DETAIL, stage=frame.stage, employee_name=lambda **_: name,
                             employee_output=lambda **_: True, equipped_names=lambda: (), find=lambda *a, **kw: None)
    opened = Mock(return_value=detail)
    monkeypatch.setattr(runner, "_open_detail", opened)

    def close(original, button, closed, message, *, same_view, **kwargs):
        closing = SimpleNamespace(**vars(original))
        closing.employee_name = lambda: {"missing": None, "wrong_name": "白露"}.get(source, name)
        assert same_view(closing) and closed(frame)
        return frame

    monkeypatch.setattr(runner, "_click_to", close)
    first, second = SimpleNamespace(**vars(frame)), SimpleNamespace(**vars(frame))
    if source == "star_flicker":
        first.card_stars = lambda *a, **kw: None
    if source == "portrait_changed":
        second.slot_portrait_matches = lambda *a: False
    runner._observe.side_effect = (first, second)
    current, board = runner._read_board(frame)
    assert runner._observe.call_count == 2
    assert opened.call_count == (2 if source in ("missing", "wrong_name") else 1)
    if source == "portrait_changed":
        assert current is second and board is None
    elif source == "star_flicker":
        assert board.field[0].unit.stars is None
    else:
        assert board.field[0].unit.stars == 1
        assert opened.call_args.args[0] is (frame if source == "fresh" else second)
    assert runner.confirmed_copies[name] == (0 if source in ("portrait_changed", "star_flicker") else 1)


@pytest.mark.parametrize("change", ["same", "outer", "inner", "stage", "stars", "before_drag", "recovered"])
def test_wear_only_reuses_matching_detail_correction(scene, monkeypatch, change):
    runner, frame, slot, mark = scene
    source = (1844, 248)
    worn = ("反重力皮靴",)
    item = "光速螺旋桨"
    frame.inventory_cells = (cw.InventoryCell(source, True, item),)
    frame.locked_bench_slots = frame.black_hole_slots = frozenset()
    frame.card_stars = lambda *a, **kw: 2
    frame.card_equipment = lambda _: 3
    outer = mark.copy()
    frame.gear_icon_marks = lambda _, n: (outer.copy(), mark.copy(), outer.copy()) if n == 3 else (mark.copy(),)
    raw = replace(slot, unit=replace(slot.unit, equipment=3))
    runner._record_gear_marks(frame, raw, worn)
    if change == "outer":
        outer[:] = 180
    if change == "inner":
        mark[:] = 180
    if change == "stage":
        frame.stage = "1-9"
    if change == "stars":
        frame.card_stars = lambda *a, **kw: None
    board = cw.Board(frame.stage, 47, 32, 1, 6, 6, None, (slot,))
    action = cw.EquipInventoryItemAction(slot, item, source)

    def drag(current, locate, received, *args, before_drag, **kwargs):
        assert locate(current) == (source, slot.point)
        if change == "recovered":
            fresh = SimpleNamespace(**vars(frame))
            fresh.card_equipment = lambda _: 1
            assert locate(fresh) == (source, slot.point)
        if change == "before_drag":
            outer[:] = 180
            assert locate(SimpleNamespace(**vars(frame))) is None
            raise runtime.CurrencyWarsActionUnready("图标变化")
        before_drag()
        applied = SimpleNamespace(**vars(frame))
        applied.inventory_cells = ()
        applied.card_equipment = lambda _: 2
        assert received(applied)
        return applied

    monkeypatch.setattr(runner, "_drag_to", drag)
    if change in ("outer", "inner", "stage", "stars"):
        runner._inspect_slot_gear.return_value = frame, None
        with pytest.raises(runtime.CurrencyWarsActionUnready, match="详情复核"):
            runner._wear_from_cell(frame, board, action, worn)
        runner._inspect_slot_gear.assert_called_once()
    elif change == "before_drag":
        with pytest.raises(runtime.CurrencyWarsActionUnready, match="图标变化"):
            runner._wear_from_cell(frame, board, action, worn)
        runner._inspect_slot_gear.assert_not_called()
    else:
        assert runner._wear_from_cell(frame, board, action, worn)[1] == cw.EmblemResult.APPLIED
        runner._inspect_slot_gear.assert_not_called()


@pytest.mark.parametrize("evidence", ["clear", "hidden", "animating", "wrong_face", "weak_pattern"])
def test_merge_checks_close_frame_before_waiting(scene, monkeypatch, evidence):
    runner, frame, slot, _ = scene
    slot = replace(slot, unit=replace(slot.unit, stars=1))
    other = replace(slot, zone="bench", index=0, point=(440, 912), unit=replace(slot.unit, equipment=0))
    board = cw.Board(frame.stage, 47, 32, 1, 6, 6, None, (slot, other))
    frame.slot_occupied = lambda p: p == slot.point or evidence == "animating"
    frame.card_stars = lambda *a, **kw: None if evidence == "hidden" else 2
    frame.card_star_pattern_matches = lambda *a: evidence != "weak_pattern"
    if evidence == "wrong_face":
        runner.slot_cache.clear()
    late = SimpleNamespace(page=cw.Page.CHOICE)
    wait = Mock(return_value=late)
    monkeypatch.setattr(runner, "_wait", wait)
    actual = runner._verify_merge(board, slot.unit.name, stars=1, current=frame)
    if evidence == "clear":
        assert actual is frame
        wait.assert_not_called()
    else:
        assert actual is late
        wait.assert_called_once()
        assert wait.call_args.args[1] == 5


def test_card_reads_are_per_image_and_include_reference_and_recognition_mode(monkeypatch):
    image = Image.new("RGB", (1920, 1080))
    point = (888, 405)
    slot = cw.Slot("front", 1, point, True)
    named = replace(slot, unit=cw.Unit("流萤", True, False, 2))
    portrait = np.zeros((61, 60, 3), np.uint8)
    occupied = Mock(side_effect=(False, True))
    stars = Mock(side_effect=(None, 2, 3))
    count = Mock(side_effect=(0, 1))
    score = Mock(side_effect=(0.9, 0.2, 0.7))
    for key, read in (("_read_slot_occupied", occupied), ("_read_card_stars", stars),
                      ("_read_card_equipment", count), ("_match_slot_portrait", score)):
        monkeypatch.setattr(ui.Frame, key, read)
    frame = ui.Frame(image, ())
    for card in (slot, named):
        assert not frame.slot_occupied(point)
        assert frame.card_stars(card) is None
        assert frame.card_equipment(card) == 0
        assert frame.slot_portrait_score(point, portrait.copy()) == 0.9
    assert frame.card_stars(slot, separate_glow=True) == 2
    portrait[:] = 255
    assert frame.slot_portrait_score(point, portrait) == 0.2
    fresh = ui.Frame(image, ())
    assert fresh.slot_occupied(point)
    assert fresh.card_stars(named) == 3
    assert fresh.card_equipment(named) == 1
    assert fresh.slot_portrait_score(point, portrait) == 0.7


@pytest.mark.parametrize("result", ["one", "two", "missing", "popup", "stage", "pending", "moved"])
def test_projector_review_reads_board_only_on_latest_frame(scene, monkeypatch, result):
    runner, frame, card = _prepare_scene(scene, monkeypatch)
    tool = cw.Consumable("员工投影仪", (1650, 153), None)
    frame.s2_consumables = (tool,)
    frame.card_stars = lambda *a, **kw: card.unit.stars
    fresh, last = SimpleNamespace(**vars(frame)), SimpleNamespace(**vars(frame))
    if result == "popup":
        fresh.page = cw.Page.CHOICE
    elif result == "stage":
        fresh.stage = "1-9"
    elif result == "pending":
        runner._pending_recruits["白露"] = 1
        last.s2_consumables = (replace(tool, charges=8),)
    elif result == "moved":
        fresh.s2_consumables = (replace(tool, point=(1727, 153)),)
        last.s2_consumables = (replace(fresh.s2_consumables[0], charges=8),)
    elif result in ("one", "two"):
        resolved = fresh if result == "one" else last
        resolved.s2_consumables = (replace(tool, charges=8),)
    runner._observe.side_effect = (fresh, last)
    read = Mock(wraps=runner._read_board)
    decide = Mock(return_value=cw.OpenShopAction())
    monkeypatch.setattr(runner, "_read_board", read)
    monkeypatch.setattr(runner.autonomous_strategy, "decide_prep", decide)
    monkeypatch.setattr(runner, "_run_autonomous_shop", Mock(return_value=SimpleNamespace(page=cw.Page.SHOP)))
    current = runner._run_autonomous_prepare(frame)
    assert runner._observe.call_count == (1 if result in ("one", "popup", "stage") else 2)
    if result in ("popup", "stage"):
        assert current is fresh
        read.assert_not_called()
        decide.assert_not_called()
    else:
        if result in ("pending", "moved"):
            assert read.call_count == 2
            assert read.call_args_list[0].args[0] is (frame if result == "pending" else fresh)
        else:
            read.assert_called_once()
        assert read.call_args.args[0] is (fresh if result == "one" else last)
        assert decide.call_args.args[0].consumables[0].charges == (None if result == "missing" else 8)
