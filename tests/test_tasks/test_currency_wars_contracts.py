"""S2「入画奇航」公共配方、读盘能力和备战授权。"""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import numpy as np
from PIL import Image

from tasks.weekly import currency_wars_catalog as registry
from tasks.weekly import currency_wars_driver as cw
from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_io import CurrencyWarsActionUnready
from tasks.weekly.currency_wars_strategies import _workflow
from tasks.weekly.currency_wars_strategies import s2_anaxa_a820 as a820
from tasks.weekly.currency_wars_strategies import s2_firefly_hanya as firefly
from tasks.weekly.currency_wars_strategies import s2_herta_high as herta
from tasks.weekly.currency_wars_strategies._autonomous import AutonomousRunner


# 按 BWIKI「入画奇航」红钻 107319、蓝钻 107320 两页逐行独立记录，不能从被测表生成。
MATRIX = (
    ("轮滑鞋", "奇兽花园星徽", "追击星徽"),
    ("折叠小刀", "仙舟舰队星徽", "连击星徽"),
    ("和平手枪", "幻月游戏星徽", "反击星徽"),
    ("幸运星", "小小巨人星徽", "群攻星徽"),
    ("生命之花", "梦境交织星徽", "召唤星徽"),
    ("量产型装甲", "星核猎手星徽", "持续伤害星徽"),
    ("以太钻头", "星间旅人星徽", "击破星徽"),
    ("光能电池", "开拓银轨星徽", "能量星徽"),
    ("垃圾袋", "欢愉星徽", "欢愉星徽"),
)
EMBLEMS = {("红钻", item): red for item, red, _ in MATRIX} | {("蓝钻", item): blue for item, _, blue in MATRIX}
POINTS = ((1844, 248), (1844, 325))
BUTTONS = ((1520, 550), (1630, 550))


def board(*slots):
    return cw.Board("1-3", 8, 90, 1, 2, 2, (2, 6), slots)


def test_season_recipe_coverage_does_not_grant_new_targets():
    assert cw.S2_EMBLEM_RECIPES == EMBLEMS
    assert set(cw.recipes_for("欢愉星徽")) == {("红钻", "垃圾袋"), ("蓝钻", "垃圾袋")}
    assert set(herta.EMBLEM_INGREDIENTS) == {"连击星徽", "仙舟舰队星徽", "追击星徽", "小小巨人星徽"}
    assert not set(firefly.RECIPES.values()).intersection(EMBLEMS.values())
    assert a820.A820_CRAFT_TARGETS[36:] == ("梦境交织星徽", "奇兽花园星徽", "小小巨人星徽", "连击星徽")
    assert not list(cw.craftable_recipes(("红钻", "生命之花"), ()))
    for item in ("守护星徽", "治疗星徽", "千星商会星徽", "黄金大饭店星徽"):
        assert item in ui.EQUIPMENT_EMBLEM and not cw.recipes_for(item)
    for parts in (("红钻", "红钻"), ("蓝钻", "红钻"), ("蓝钻", "蓝钻"), ("红钻", "金垃圾袋"),
                  ("红钻",), ("红钻", None), ("红钻", "生命之花", "生命之花")):
        assert cw.recipe_result(parts) is None
    assert not list(cw.craftable_recipes(("轮滑鞋",), ("反重力皮靴",)))
    assert list(cw.craftable_recipes(("轮滑鞋",) * 2, ("反重力皮靴",))) == [(("轮滑鞋",) * 2, "反重力皮靴")]


@pytest.mark.parametrize("parts, product", EMBLEMS.items())
def test_recipe_lookup_recommendation_and_inventory_candidates(parts, product, monkeypatch):
    assert cw.recipe_result(parts) == cw.recipe_result(parts[::-1]) == product
    assert parts in cw.recipes_for(product)
    assert list(cw.craftable_recipes(parts, (product,))) == [(parts, product)]
    assert not list(cw.craftable_recipes(parts[:1], (product,)))
    assert any(ui.equipment_name(tile, extended=True) == product for tile in ui.equipment_art()[product])
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), ())
    monkeypatch.setattr(frame, "equipment_icon", lambda x, y: None)
    monkeypatch.setattr(frame, "_equipment_label_at", lambda x, y: (False, None))
    for legacy in (True, False):
        frame.options = a820.MODE_FRAME_OPTIONS["normal"] if legacy else cw.FrameOptions()
        monkeypatch.setattr(ui, "equipment_name", Mock(side_effect=parts[::-1]))
        option = frame.equipment_option(ui.Label("合成", (1030, 710)))
        assert option.name == product and not option.needs_recipe_review
    slot = cw.Slot("front", 0, (740, 405), True, cw.Unit("那刻夏", True, False))
    options = a820.a820_inventory_options(parts, {slot: ()})
    crafts = [o.action.name for o in options if o.action.ingredients]
    assert crafts == ([product] if product in a820.A820_CRAFT_TARGETS else [])


@pytest.mark.parametrize("key,mode", [
    (registry.DEFAULT_STRATEGY, "normal"), (registry.HIGH_ANAXA, "normal"),
    (registry.HIGH_SERVAL, "normal"), (registry.HIGH_HERTA, "normal"),
    (registry.HIGH_FIREFLY, "normal"), (registry.A820_ANAXA, "normal"),
    (registry.A820_ANAXA, "overclock"), (registry.HIGH_HERTA, "guide"),
])
def test_entry_points_share_the_same_craft_preview(key, mode, monkeypatch):
    module = registry.load_strategy(key)
    runner = module.RUNNER()
    runner.configured_strategy = key
    runner.mode = "normal" if mode == "guide" else mode
    runner._set_strategy_for_mode(runner.mode)
    if mode == "guide":
        import dynamic_guide
        guide = cw.Lineup(("那刻夏",), ("那刻夏", "花火"), ("白露", "寒鸦"), (), frozenset())
        data = cw.GuideInput(guide, "测试攻略", "", (), "局内推荐攻略第一条", True)
        first = SimpleNamespace(page=cw.Page.BOARD, stage="1-1")
        monkeypatch.setattr(dynamic_guide, "read_and_build_lineup", lambda *_: data)
        monkeypatch.setattr(runner, "_observe", lambda: first)
        assert runner._apply_inmatch_guide(first) is first
        assert runner.lineup is guide and runner.autonomous_strategy.guide is data
    elif key == registry.A820_ANAXA:
        assert runner.lineup is (module.LINEUP if mode == "normal" else module.MODE_PROFILES[mode][1])
    canvas = Image.new("RGB", (1920, 1080))
    x, y = BUTTONS[1][0] + 16, BUTTONS[1][1] - 77
    for parts, product in EMBLEMS.items():
        labels = (ui.Label(parts[0], (x - 210, y)), ui.Label(parts[1], (x - 105, y)))
        frame = ui.Frame(canvas, labels, options=runner.frame_options)
        frame.inventory_craft_buttons = BUTTONS
        assert frame.inventory_craft_prompt == (*BUTTONS, cw.Equipment(product, parts))


def bag(*items):
    cells = tuple(cw.InventoryCell(p, True, name) for p, name in zip(POINTS, items))
    return SimpleNamespace(page=cw.Page.BOARD, stage="1-3", capacity=(1, 2), inventory_cells=cells)


@pytest.mark.parametrize("parts, product", EMBLEMS.items())
def test_emblem_drag_confirmation_and_late_receipt_once(parts, product):
    runner = AutonomousRunner()
    record = Mock()
    runner.autonomous_strategy = SimpleNamespace(record_equipment_progress=record)
    action = cw.CraftEquipmentAction(parts, product, POINTS)
    first = bag(*parts[::-1])
    prompt = SimpleNamespace(page=cw.Page.INVENTORY_CRAFT, inventory_craft_buttons=BUTTONS,
                             inventory_craft_prompt=(*BUTTONS, cw.Equipment(None, parts)))
    result = bag(product)

    def drag(frame, locate, settled, *args, before_drag, **kwargs):
        assert locate(frame) == POINTS
        before_drag()
        assert locate(frame) is None and settled(prompt)
        return prompt

    def click(frame, locate, settled, *args, before_click, **kwargs):
        assert locate(frame) == BUTTONS[1]
        before_click()
        assert not settled(first)
        assert not settled(result) and not settled(result)  # 重复帧不能当作两次证据。
        record.assert_not_called()
        return SimpleNamespace(page=cw.Page.DANCE)

    runner._drag_to, runner._click_to = Mock(side_effect=drag), Mock(side_effect=click)
    assert runner._board_pair(first, board(), action).page == cw.Page.DANCE
    with pytest.raises(_workflow.CurrencyWarsUnavailable):
        runner._board_pair(first, board(), action)
    runner._drag_to.assert_called_once()
    runner._click_to.assert_called_once()
    runner._settle_equipment(bag(product))
    record.assert_called_once_with(cw.EquipmentReceipt("1-3", action, parts, (product,)))
    assert runner._pending_equipment is None


def test_conflicting_recipes_are_not_resolved_by_order_or_frame_options(monkeypatch):
    pair = ("生命之花", "红钻")
    with pytest.raises(cw.RecipeConflict):
        cw.FrameOptions(equipment_option_recipes={frozenset(pair): "召唤星徽"})
    monkeypatch.setitem(cw.S2_EMBLEM_RECIPES, pair, "召唤星徽")
    with pytest.raises(cw.RecipeConflict):
        cw.recipe_result(pair[::-1])
    with pytest.raises(cw.RecipeConflict):
        cw.recipes_for("梦境交织星徽")


def test_wrong_diamond_ambiguous_preview_and_partial_consumption_never_confirm():
    action = cw.CraftEquipmentAction(("红钻", "生命之花"), "梦境交织星徽", POINTS)
    runner = AutonomousRunner()
    runner._drag_to = Mock()
    for invalid, frame in (
        (action, bag("蓝钻", "生命之花")),
        (action, bag("红钻")),
        (replace(action, source_cells=(POINTS[0],) * 2), bag(*action.ingredients)),
        (replace(action, result="召唤星徽"), bag(*action.ingredients)),
    ):
        with pytest.raises(CurrencyWarsActionUnready):
            runner._drag_pair(frame, board(), invalid, _workflow._CraftRound())
    runner._drag_to.assert_not_called()
    conflict = cw.Equipment.from_recipe("召唤星徽", action.ingredients)
    assert conflict.name is None and conflict.needs_recipe_review
    frame = SimpleNamespace(page=cw.Page.INVENTORY_CRAFT, inventory_craft_buttons=BUTTONS,
                            inventory_craft_prompt=(*BUTTONS, conflict), synthesis_materials=action.ingredients)
    assert runner._craft_confirmation(frame, action) is None
    assert not cw.Equipment("欢愉星徽", (None, "垃圾袋")).confirms_recipe(("红钻", "垃圾袋"), "欢愉星徽")
    for after in (("召唤星徽",), (action.result, "红钻"), (action.result, *action.ingredients), ()):
        assert runner._craft_receipt("1-3", action, Counter(action.ingredients), Counter(after), True) is None
    assert not runner._inventory_points_match(tuple(zip(POINTS, action.ingredients)),
                                              tuple(zip(POINTS, action.ingredients[::-1])), POINTS)


def test_anonymous_read_is_independent_of_review_cost_gear_and_sale_authorization():
    class LightweightRunner(AutonomousRunner):
        frame_options = cw.FrameOptions(anonymous_slots=True, review_names=False, read_card_cost=True,
                                        read_equipment=False, verify_gear_icons=False,
                                        read_inventory_cells=False, verify_opening_cards=False)

    runner = LightweightRunner()
    runner.autonomous_strategy = herta.HertaAutonomousStrategy()
    slot = cw.Slot("bench", 0, ui.BENCH_POINTS[0], True)
    frame = SimpleNamespace(page=cw.Page.BOARD, stage="1-3", capacity=(0, 2), slots=lambda: (slot,),
                            field_count_matches=lambda slots: True, card_role=lambda slot: (True, False),
                            card_stars=lambda slot, **kw: 2, card_cost=lambda slot: 4)
    _, team = runner._read_board(frame)
    card = team.slots[0]
    assert (card.unit.cost, card.unit.stars, card.unit.equipment) == (4, 2, None)
    assert not any((runner.review_names, runner.verify_gear_icons, runner.read_inventory_cells,
                    runner.verify_opening_cards))
    assert runner._autonomous_sale_blocks(frame, team) == {slot.point}
    with pytest.raises(_workflow.CurrencyWarsUnavailable, match="匿名"):
        runner._sell_reserve(frame, card, identified=True)
    assert not runner.autonomous_strategy.authorize_experience_retry(team, cw.BuyExpAction())
    for normal in (herta.HertaRunner(), firefly.FireflyRunner()):
        assert normal.review_names and normal.verify_gear_icons and normal.verify_opening_cards
        assert normal.frame_options.strict_card_cost and not normal.frame_options.anonymous_slots


def reward_scene(*, free=False):
    runner = AutonomousRunner()
    first = cw.Slot("bench", 0, ui.BENCH_POINTS[0], True)
    field = cw.Slot("front", 0, (740, 405), True, cw.Unit("花火", True, False, stars=1))
    second = cw.Slot("bench", 1, ui.BENCH_POINTS[1], not free)
    team = board(field, first, second)
    box = ui.Label("开启", (first.point[0], 951))
    frame = SimpleNamespace(stage=team.stage, page=cw.Page.BOARD, shop_open=False, active_reward_node=False,
                            inventory_cells=(), s2_consumables=(), privilege_card_unlocated=False,
                            disassembly_tool=lambda: None, smelting_furnace=None, experience_cost=4,
                            halo_preview=lambda: False, rail_entry=lambda: None, board_advance=None,
                            reward_orbs=lambda **kw: ((1300, 250),), texts=lambda area: (box,),
                            bench_slots=lambda: (first, second))
    runner._read_board = lambda f, **kw: (f, team)
    runner._settle_board = lambda f: f
    runner.pointer_parked_stage = team.stage
    runner.autonomous_strategy = SimpleNamespace(
        prioritize_minerals=lambda b: False, open_box_for_space=lambda b: False,
        should_read_equipment=lambda *args: False, decide_prep=Mock(), decide_overflow=Mock())
    runner._open_box = Mock(return_value=SimpleNamespace(page=cw.Page.CHOICE))
    runner._gather = Mock(side_effect=AssertionError("未授权收矿"))
    return runner, team, frame


def test_prep_can_compare_box_minerals_and_short_moves_before_the_limit():
    runner, team, frame = reward_scene(free=True)
    runner.autonomous_steps[team.stage] = _workflow.MAX_AUTONOMOUS_STEPS - 1
    runner.autonomous_strategy.decide_prep.return_value = cw.CollectRewardsAction("box")
    assert runner._run_autonomous_prepare(frame).page == cw.Page.CHOICE
    state = runner.autonomous_strategy.decide_prep.call_args.args[0]
    assert (state.steps_used, state.steps_remaining) == (127, 1)
    assert state.rewards.mineral_points == ((1300, 250),) and state.rewards.can_collect_minerals
    assert state.rewards.box_slots == (ui.BENCH_POINTS[0],) and state.rewards.can_open_box
    assert state.rewards.free_bench_points == (ui.BENCH_POINTS[1],)
    field, _, empty = team.slots
    move = cw.MoveUnitAction(field, empty)
    assert state.can_finish(move)
    sequence = replace(move, hold_step=True, remaining=((empty, field),))
    assert sequence.required_steps == 3 and not state.can_finish(sequence)
    runner._open_box.assert_called_once()
    runner._gather.assert_not_called()


def test_incomplete_move_sequence_never_dispatches_its_first_step():
    runner, team, frame = reward_scene(free=True)
    field, _, empty = team.slots
    runner.autonomous_steps[team.stage] = _workflow.MAX_AUTONOMOUS_STEPS - 1
    runner.autonomous_strategy.decide_prep.side_effect = [
        cw.MoveUnitAction(field, empty, remaining=((empty, field),)), cw.CollectRewardsAction("box"),
    ]
    assert runner._run_autonomous_prepare(frame).page == cw.Page.CHOICE
    first, second = (call.args[0] for call in runner.autonomous_strategy.decide_prep.call_args_list)
    assert first.steps_remaining == second.steps_remaining == 1 and "部署" in second.deferred_ops
    runner._open_box.assert_called_once()


@pytest.mark.parametrize("early", (True, False))
def test_overflow_can_select_a_box_and_exposes_blocked_minerals(early):
    runner, team, frame = reward_scene()
    runner.blocked_orbs[team.stage] = [(1300, 250)]
    runner._blocked_orb_space[team.stage] = set()
    runner.deferred_operations.add((team.stage, "晶矿"))
    runner.autonomous_strategy.open_box_for_space = lambda board: early
    runner.autonomous_strategy.decide_overflow.return_value = cw.CollectRewardsAction("box")
    assert runner._run_autonomous_overflow(frame, optional=True).page == cw.Page.CHOICE
    runner._open_box.assert_called_once()
    assert runner.autonomous_steps[team.stage] == 1
    if early:
        runner.autonomous_strategy.decide_overflow.assert_not_called()
    else:
        state = runner.autonomous_strategy.decide_overflow.call_args.args[0]
        assert state.optional and state.steps_remaining == 128 and state.rewards.can_open_box
        assert state.rewards.minerals_blocked and state.rewards.blocked_minerals == ((1300, 250),)
        assert not state.rewards.free_bench_points and not state.rewards.can_collect_minerals


def test_protected_box_and_unapproved_advance_at_limit_never_dispatch():
    runner, team, frame = reward_scene()
    runner._move_dialog_slots = team.slots[1:2]
    runner.autonomous_strategy.open_box_for_space = lambda board: True
    runner.autonomous_strategy.decide_overflow.return_value = cw.CollectRewardsAction("box")
    with pytest.raises(_workflow.CurrencyWarsUnavailable, match="武装箱"):
        runner._run_autonomous_overflow(frame)
    runner._open_box.assert_not_called()
    runner._move_dialog_slots = ()
    runner.autonomous_steps[team.stage] = _workflow.MAX_AUTONOMOUS_STEPS
    frame.board_advance = ui.Label("跳过", (1700, 600))
    runner._advance_board = Mock()
    with pytest.raises(_workflow.CurrencyWarsUnavailable, match="未获"):
        runner._run_autonomous_prepare(frame)
    runner._advance_board.assert_not_called()


@pytest.mark.parametrize("key", [registry.HIGH_ANAXA, registry.HIGH_SERVAL, registry.A820_ANAXA])
def test_original_policies_have_no_execution_dependencies(key):
    import ast
    from pathlib import Path
    from tasks.weekly.currency_wars_strategies import _anaxa_serval_policy as shared

    module = registry.load_strategy(key)
    for source in (module, shared):
        tree = ast.parse(Path(source.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for name in node.names:
                    path = ((node.module or "") + "." if isinstance(node, ast.ImportFrom) else "") + name.name
                    if path.endswith("._autonomous.RecommendedEquipmentRunner"):
                        assert source is module
                        continue
                    assert not any(part.startswith(("s2_", "currency_wars_io", "currency_wars_ui"))
                                   or part in ("_actions", "_workflow", "_autonomous", "module")
                                   for part in path.split("."))
            if isinstance(node, ast.Call):
                target = node.func
                name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
                assert name not in {"_observe", "_action", "_tap", "_drag", "_wait", "_capture", "_click_to",
                                    "perform_ocr", "drag_mouse", "click", "find_element", "take_screenshot",
                                    "RecommendedEquipmentRunner", "__import__"}
    policy = _lineup_runner(key).autonomous_strategy
    assert all(hasattr(policy, name) for name in vars(cw.AutonomousStrategy) if not name.startswith("_"))
    runner = module.RUNNER()
    assert not any((runner.review_names, runner.verify_gear_icons, runner.allow_partial_shop, runner.track_reward_nodes,
                    runner.read_inventory_cells, runner.enable_rail_shop, runner.verify_opening_cards))
    assert runner.regular_sale_exclusions >= cw.SPECIAL


def _lineup_runner(key):
    runner = registry.load_strategy(key).RUNNER()
    runner.configured_strategy = key
    runner.mode = "normal"
    runner._set_strategy_for_mode(runner.mode)
    return runner


@pytest.mark.parametrize("key", [registry.HIGH_ANAXA, registry.HIGH_SERVAL])
def test_recommendations_compare_all_roles_and_recheck_before_input(monkeypatch, key):
    runner = _lineup_runner(key)
    policy = runner.autonomous_strategy
    core = cw.Slot("front", 0, (725, 405), True, cw.Unit(policy.cores[0], True, False, 2, True, 0))
    support = cw.Slot("back", 0, (725, 665), True, cw.Unit("寒鸦", False, True, 1, False, 0))
    board = cw.Board("2-5", 0, 60, 2, 2, 6, (4, 16), (support, core), policy.lineup, "3-7")
    layout = (((1818, 260), "火力风暴潮"), ((1818, 337), "电磁弹射器"))
    original = SimpleNamespace(page=cw.Page.BOARD, stage=board.stage, capacity=(2, 2),
                               inventory_equipment=lambda: layout, slot_occupied=lambda p: True,
                               slot_mark=lambda p: p, slot_portrait_matches=lambda p, face: p == face,
                               card_equipment=lambda s: 0)
    button = ui.Label("穿戴", (1030, 710))
    opens, snapshots, receipts = [], [], []
    current = None

    def open_menu(frame, slot):
        nonlocal current
        opens.append(slot)
        name = layout[int(slot == support)][1]
        current = SimpleNamespace(
            page=cw.Page.EQUIPMENT, stage=board.stage, equipment_actions=lambda: (button,),
            employee_name=lambda **kw: slot.unit.name, equipped_names=lambda: (),
            equipment_option=lambda button: cw.Equipment(name, cell=(1010, 656)),
            equipment_refused=lambda: False, equipment_full=lambda: False)
        return current

    def choose(state):
        snapshots.append(state)
        return decide(state)

    def execute(frame, locate, send, after, message, **kwargs):
        assert locate(frame) == (button.point,)
        send(frame, button.point, mark_sent=lambda timestamp: None)
        assert not after(frame)
        result = SimpleNamespace(**vars(frame))
        result.equipped_names = lambda: ("火力风暴潮",)
        result.equipment_changed = lambda before: before is frame
        assert after(result)
        return result

    decide = policy.decide_recommendation
    monkeypatch.setattr(policy, "decide_recommendation", choose)
    monkeypatch.setattr(policy, "record_recommendation", receipts.append)
    monkeypatch.setattr(runner, "_open_equipment", open_menu)
    monkeypatch.setattr(runner, "_return_from_equipment", lambda f: original)
    monkeypatch.setattr(runner, "_equipment_skip_reason", lambda *args: None)
    monkeypatch.setattr(runner, "_action", execute)
    tap = Mock(side_effect=lambda f, p, mark_sent: mark_sent(5.0))
    monkeypatch.setattr(runner, "_tap", tap)
    request = policy.decide_prep(cw.PrepSnapshot(board, inventory_layout=layout, deferred_ops={"商店", "部署"}))
    assert isinstance(request, cw.ScanRecommendationsAction)
    assert runner._execute_autonomous_prep(original, board, request) is original
    state, = snapshots
    assert state.inventory == layout and {o.slot for o in state.options} == {core, support}
    assert all(o.executable and o.source == "推荐页" for o in state.options)
    receipt, = receipts
    assert receipt.result == "已穿戴" and receipt.worn_after == ("火力风暴潮",)
    assert receipt.action.option.slot == core and opens[-1] == core
    assert tap.call_count == 1
    for change in (dict(slot_portrait_matches=lambda *args: False), dict(inventory_equipment=lambda: layout[::-1]),
                   dict(card_equipment=lambda s: 1)):
        different = SimpleNamespace(**(vars(original) | change))
        assert runner._apply_recommendation(different, state, receipt.action, original)[1].result == "未派发"
    assert tap.call_count == 1
    with pytest.raises(_workflow.CurrencyWarsUnavailable):
        runner._apply_recommendation(original, state, replace(receipt.action, expected_item="连击星徽"), original)

    def changed_before_send(frame, locate, send, after, message, **kwargs):
        assert locate(frame)
        frame.equipment_option = lambda b: cw.Equipment("火力风暴潮", cell=(1147, 656))
        assert not locate(frame) and after(frame)
        return frame

    monkeypatch.setattr(runner, "_action", changed_before_send)
    assert runner._apply_recommendation(original, state, receipt.action, original)[1].result == "未派发"
    assert tap.call_count == 1

    def missing_receipt(frame, locate, send, after, message, **kwargs):
        send(frame, button.point, mark_sent=lambda timestamp: None)
        raise _workflow.CurrencyWarsReceiptTimeout("等待回执")

    monkeypatch.setattr(runner, "_action", missing_receipt)
    with pytest.raises(_workflow.CurrencyWarsUnavailable, match="停止重复输入"):
        runner._execute_autonomous_prep(original, board, request)
    assert tap.call_count == 2 and receipts[-1].result == "待核实"


@pytest.fixture
def sunday_recommendation(monkeypatch):
    """使用真实的 _action、按钮图像比较及回执分类，仅替换画面来源、时钟和输入。"""
    runner = _lineup_runner(registry.HIGH_ANAXA)
    slot = cw.Slot("front", 3, (1173, 405), True, cw.Unit("星期日", True, True, 1, False, 0))
    team = replace(board(slot), stage="1-4", hp=79)
    item = cw.Equipment("星航履", ("光能电池", "轮滑鞋"), (1284, 656))
    option = cw.EquipmentOption(slot, item, ())
    inventory = tuple(zip(POINTS, item.ingredients))
    state = cw.RecommendedEquipmentSnapshot(team, inventory, (option,))
    original = SimpleNamespace(page=cw.Page.BOARD, stage=team.stage, inventory_equipment=lambda: inventory,
                               slot_occupied=lambda p: True, slot_mark=lambda p: p,
                               slot_portrait_matches=lambda p, mark: p == mark, card_equipment=lambda s: 0)
    fixture = SimpleNamespace(runner=runner, state=state, original=original, item=item, now=0., frames=[], events=[],
                              action=cw.EquipRecommendationAction(option, item.name))
    image = Image.new("RGB", (1920, 1080))

    def menu(x=1307, *, worn=(), product=item, owner="星期日", stage=team.stage, background=image):
        f = ui.Frame(background, ())
        f.page, f.stage = cw.Page.EQUIPMENT, stage
        f.employee_name = lambda **kw: owner
        f.equipment_full = f.equipment_refused = lambda: False
        f.equipped_names = lambda: worn
        f.equipment_actions = lambda: (ui.Label("合成", (x, 720)),)
        f.equipment_option = Mock(return_value=product)
        f.equipment_changed = lambda before: bool(worn)
        return f

    def advance(seconds):
        fixture.now += seconds

    def observe(**kw):
        seconds, frame = fixture.frames.pop(0)
        advance(seconds)
        runner.frame = frame
        return frame

    def tap(frame, point, *, mark_sent):
        mark_sent(fixture.now)
        return True

    fixture.menu = menu
    fixture.apply = lambda: runner._apply_recommendation(original, state, fixture.action, original)[1]
    runner._equipment_board = lambda f, b: f is original
    runner._open_equipment = Mock(return_value=menu())
    runner._return_from_equipment = Mock(return_value=original)
    runner._observe = observe
    runner._tap = Mock(side_effect=tap)
    runner._run_log.issue = Mock()
    monkeypatch.setattr(_workflow, "time", SimpleNamespace(monotonic=lambda: fixture.now, sleep=advance))
    monkeypatch.setattr(_workflow.log, "info", fixture.events.append)
    return fixture


@pytest.mark.parametrize("shift", [-5, 1, 5])
def test_recommendation_slow_stable_button_uses_current_point_and_reads_frame_once(sunday_recommendation, shift):
    case = sunday_recommendation
    target = case.menu(1307 + shift)
    case.frames.extend([(7.08, target), (1, case.menu(worn=("星航履",)))])
    assert case.apply().result == "已穿戴"
    case.runner._tap.assert_called_once()
    assert case.runner._tap.call_args.args == (target, (1307 + shift, 720))
    case.runner._open_equipment.return_value.equipment_option.assert_called_once()
    target.equipment_option.assert_called_once()
    assert any("复核耗时7.08秒" in e and "剩余2.92秒" in e and "1307" in e for e in case.events)


@pytest.mark.parametrize("fault", ["deadline", "backend", "offset", "pixels"])
def test_recommendation_rechecks_in_place_then_succeeds_on_third_round(sunday_recommendation, fault):
    case = sunday_recommendation
    runner = case.runner
    first, second = case.menu(), case.menu()
    if fault == "backend":
        dispatch = runner._tap.side_effect
        runner._tap.side_effect = lambda *a, **kw: False if runner._tap.call_count <= 2 else dispatch(*a, **kw)
    elif fault == "offset":
        first = case.menu(1313)
    elif fault == "pixels":
        first = case.menu(background=Image.new("RGB", (1920, 1080), "white"))
    delay = {"deadline": 10.1, "backend": 0.2}.get(fault, 9.9)
    case.frames.extend([(delay, first), (delay, second), (1, case.menu()), (1, case.menu(worn=("星航履",)))])
    assert case.apply().result == "已穿戴"
    assert runner._tap.call_count == (3 if fault == "backend" else 1)
    runner._open_equipment.assert_called_once()
    runner._return_from_equipment.assert_called_once()
    assert runner._run_log.review == 0 and not runner._paused_recommendations
    assert runner._run_log.issue.call_count == 2
    assert any("第3/3轮" in e for e in case.events)
    reason = {"deadline": "派发前已到达操作时限", "backend": "输入后端未报告派发",
              "offset": "按钮坐标偏移超过容差", "pixels": "按钮图像变化"}[fault]
    assert any(reason in e for e in case.events)


@pytest.mark.parametrize("change", ["owner", "stage", "worn", "cell", "materials", "page"])
def test_recommendation_revoked_target_stops_retry(sunday_recommendation, change):
    case = sunday_recommendation
    altered = case.menu(**{
        "owner": dict(owner="白露"), "stage": dict(stage="1-5"), "worn": dict(worn=("反重力皮靴",)),
        "cell": dict(product=replace(case.item, cell=(1147, 656))),
        "materials": dict(product=replace(case.item, ingredients=("轮滑鞋", "轮滑鞋"))), "page": {},
    }[change])
    if change == "page":
        altered.page = cw.Page.BOARD
    case.frames.extend([(10.1, case.menu()), (1, altered)])
    assert case.apply().result == "未派发"
    case.runner._tap.assert_not_called()
    assert case.runner._run_log.issue.call_args.args[1] is altered
    assert not case.runner._paused_recommendations


def test_recommendation_exhaustion_pauses_only_this_item_and_resets(sunday_recommendation):
    case = sunday_recommendation
    runner, state = case.runner, case.state
    case.frames.extend((10.1, case.menu()) for _ in range(3))
    assert case.apply().result == "未派发"
    assert runner._run_log.issue.call_count == 3
    assert case.apply().result == "未派发"
    runner._open_equipment.assert_called_once()
    runner._tap.assert_not_called()
    slot = case.action.option.slot
    for stage, target, item in (("1-5", slot, case.item), ("1-4", replace(slot, point=(888, 405)), case.item),
                                ("1-4", slot, replace(case.item, name="反重力皮靴"))):
        assert runner._recommendation_key(stage, target, item) not in runner._paused_recommendations
    runner._equipment_skip_reason = lambda *a: None
    runner._open_equipment.return_value = case.menu(product=replace(case.item, cell=(1147, 656)))
    runner.autonomous_strategy.decide_recommendation = Mock(return_value=None)
    runner._run_recommendations(case.original, state.board, cw.ScanRecommendationsAction((slot,)))
    snapshot, = runner.autonomous_strategy.decide_recommendation.call_args.args
    assert not snapshot.options[0].executable
    runner._reset_board_tracking()
    assert not runner._paused_recommendations


@pytest.mark.parametrize("missing", ["receipt", "dispatch", "exception"])
def test_recommendation_missing_receipt_never_repeats_input(sunday_recommendation, missing):
    case = sunday_recommendation
    case.frames.extend([(0.2, case.menu()), (11, case.menu())])
    if missing == "dispatch":
        case.runner._tap = Mock(return_value=True)
    elif missing == "exception":
        case.runner._tap = Mock(side_effect=RuntimeError("派发状态不明"))
    case.runner._wait = Mock(return_value=None)
    assert case.apply().result == "待核实"
    case.runner._tap.assert_called_once()
    case.runner._return_from_equipment.assert_not_called()
    assert not case.runner._paused_recommendations


def test_recommendation_stop_at_step_limit_and_keep_outer_review(sunday_recommendation):
    case = sunday_recommendation
    case.runner._run_log.review = 5
    case.runner.autonomous_steps["1-4"] = _workflow.MAX_AUTONOMOUS_STEPS - 1
    case.frames.append((10.1, case.menu()))
    assert case.apply().result == "未派发"
    assert case.runner._paused_recommendations
    assert case.runner._run_log.review == 5
    case.runner._tap.assert_not_called()


def test_recommendation_late_receipt_confirms_without_new_input(sunday_recommendation):
    case = sunday_recommendation
    case.frames.extend([(1, case.menu()), (11, case.menu())])
    late = case.menu(worn=("星航履",))

    def wait(predicate, seconds):
        assert seconds > 0 and predicate(late)
        return late

    case.runner._wait = wait
    assert case.apply().result == "已穿戴"
    case.runner._tap.assert_called_once()
    case.runner._run_log.issue.assert_not_called()


@pytest.mark.parametrize("key", [registry.HIGH_ANAXA, registry.HIGH_SERVAL])
def test_first_target_halo_facts_budget_and_preview(key):
    from tasks.weekly.currency_wars_strategies import _facts

    runner = _lineup_runner(key)
    policy = runner.autonomous_strategy
    anonymous = cw.Slot("front", 0, (710, 425), True)
    back = cw.Slot("back", 0, (710, 675), True, cw.Unit("寒鸦", False, True, 2))
    core = cw.Slot("front", 1, (845, 425), True, cw.Unit(policy.cores[0], True, False, 2, True, 0))
    board = cw.Board("2-3", 10, 99, 3, 4, 5, None, (anonymous, back, core), policy.lineup)
    rewards = cw.RewardSnapshot(can_open_box=True, can_collect_minerals=True)
    prep = cw.PrepSnapshot(board, rewards=rewards)
    assert not policy.prioritize_minerals(board)
    assert policy.decide_prep(prep) == cw.CollectRewardsAction("box")
    assert policy.decide_prep(replace(prep, rewards=replace(rewards, can_open_box=False))) == cw.CollectRewardsAction("minerals")
    assert policy.decide_prep(replace(prep, halo_preview=True)) == cw.EnterHaloAction()
    targets = cw.HaloTargetSnapshot(board.stage, board, (back, core), (anonymous,), target_first=True)
    named = policy.decide_halo_target(targets)
    assert named.slot == core and named.position_candidates == (core,) and not named.allow_anonymous
    assigned = replace(targets, assigned_points=frozenset({core.point}))
    choice = policy.decide_halo_target(assigned)
    assert choice.slot == anonymous and choice.allow_anonymous
    assert not policy.decide_halo_target(replace(assigned, excluded=frozenset({anonymous.point})))
    assert not policy.allow_halo_replacement(board.stage, core, "逐日")
    frame = SimpleNamespace(halo_title=lambda i: ("高傲巨人", "风眼骑士")[i],
                            halo_effect_texts=lambda: (("占用3个人口", "敌人难度+5", "伤害增幅"), ("自伤",)))
    options = _facts.halo_options(frame, ui.HALO_OPTION_POINTS, include_effects=True)
    assert options[0].effect_text == "占用3个人口敌人难度+5伤害增幅"
    assert options[0].uses_extra_capacity and options[0].extra_capacity == 2 and options[0].difficulty == 5
    assert not options[0].unknown
    view = cw.HaloSnapshot(board.stage, board, 2, anonymous, 2, None, options, True,
                           target_first=True, target_verified=True, target_assigned=False)
    for attempt in range(10):
        assert policy.decide_halo_option(replace(view, attempt_round=attempt)) == cw.RefreshHaloAction(attempt % 2)
    for change in (dict(gold=1), dict(refresh_remaining=0), dict(refresh_price=None),
                   dict(refresh_price=1), dict(attempt_round=10)):
        assert policy.decide_halo_option(replace(view, **change)) == cw.SelectHaloOptionAction(0, anonymous)
    for change in (dict(target_assigned=None), dict(target_assigned=True), dict(target_verified=False)):
        assert isinstance(policy.decide_halo_option(replace(view, **change)), cw.SkipHaloAction)
    unknown = _facts.halo_options(frame, ui.HALO_OPTION_POINTS)
    assert unknown[1].difficulty is unknown[1].extra_capacity is None
    assert unknown[1].unknown >= {"效果", "难度", "额外人口"}


def test_serval_has_own_roster_purchases_rewards_and_match_state():
    runner = _lineup_runner(registry.HIGH_SERVAL)
    policy = runner.autonomous_strategy
    assert not registry.catalog()[registry.HIGH_SERVAL].visible
    assert registry.resolve_strategy(registry.HIGH_SERVAL) == registry.HIGH_SERVAL
    assert policy.cores == ("希露瓦",) and policy.equipment_focus is None
    assert policy.lineup.front == ("希露瓦", "星期日", "椒丘", "雪衣", "花火")
    assert dict(policy.lineup.stars)["希露瓦"] == 2
    assert {"希露瓦", "桑博", "黑天鹅"} <= policy.lineup.dot
    empty = cw.Slot("front", 0, (735, 405), False)
    serval = cw.Unit("希露瓦", True, False, 1, True, 0)
    bench = cw.Slot("bench", 0, (735, 905), True, serval)
    board = cw.Board("2-2", 20, 100, 0, 3, 4, (0, 4), (empty, bench), policy.lineup, "3-7")
    move = policy.decide_prep(cw.PrepSnapshot(board))
    assert (move.source, move.target) == (bench, empty)
    board = replace(board, slots=(empty, replace(bench, unit=None, occupied=False)))
    offer = cw.Offer("希露瓦", 4, (500, 301), 1, front=True)
    assert policy.decide_shop(cw.ShopSnapshot(board, None, (offer,))) == cw.BuyShopOfferAction(offer)
    wrong = replace(offer, cost=1)
    assert policy.decide_shop(cw.ShopSnapshot(board, None, (wrong,))) == cw.CloseShopAction()
    for title in ("补给阶段", "员工招募书", "4费聘用书"):
        cards = (cw.DialogCard(0, "那刻夏", supply_item="火力风暴潮"), cw.DialogCard(1, "希露瓦"))
        view = cw.DialogSnapshot(cw.Page.CHOICE, title, board.stage, board, cards)
        assert policy.decide_dialog(view) == cw.SelectDialogIndicesAction((1,))
    emblems = (cw.DialogCard(0, "梦境交织星徽"), cw.DialogCard(1, "连击星徽"))
    state = cw.DialogSnapshot(cw.Page.CHOICE, "星徽秘典", board.stage, board, emblems)
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((1,))
    assert _lineup_runner(registry.HIGH_ANAXA).autonomous_strategy.decide_dialog(state).indices == (0,)
    assert policy.closed_shop
    runner._reset_match_state()
    assert policy.closed_shop is None and not policy.equipment_rounds and not policy.space_checks


@pytest.mark.parametrize("key", [registry.HIGH_ANAXA, registry.HIGH_SERVAL])
def test_lineup_executor_restores_preview_before_box_then_minerals(key):
    shared, team, frame = reward_scene(free=True)
    runner = _lineup_runner(key)
    team = replace(team, lineup=runner.lineup)
    frame.inventory_equipment = lambda: ()
    runner._read_board = Mock(return_value=(frame, team))
    runner._settle_board = shared._settle_board
    runner._open_box = shared._open_box
    runner._gather = Mock(return_value=SimpleNamespace(page=cw.Page.BATTLE))
    runner.pointer_parked_stage = team.stage
    runner._enter_autonomous_halo = Mock(return_value=SimpleNamespace(page=cw.Page.HALO))
    frame.halo_preview = lambda: True
    assert runner._play_step(frame).page == cw.Page.HALO
    runner._read_board.assert_called_once_with(frame, front_only=True)
    runner._open_box.assert_not_called()
    runner._gather.assert_not_called()
    frame.halo_preview = lambda: False
    assert runner._play_step(frame).page == cw.Page.CHOICE
    runner._open_box.assert_called_once()
    runner._gather.assert_not_called()
    frame.texts = lambda area: ()
    assert runner._play_step(frame).page == cw.Page.BATTLE
    runner._gather.assert_called_once_with(frame)


def test_authorized_recipe_is_revoked_if_the_materials_in_the_same_cell_change():
    runner = _lineup_runner(registry.HIGH_SERVAL)
    slot = cw.Slot("front", 0, (740, 405), True, cw.Unit("希露瓦", True, False, 2, True, 0))
    team = replace(board(slot), lineup=runner.lineup)
    parts = ("红钻", "垃圾袋")
    cell = (1010, 656)
    item = cw.Equipment.from_recipe("欢愉星徽", parts, cell)
    candidate = cw.EquipmentOption(slot, item, ())
    state = cw.RecommendedEquipmentSnapshot(team, tuple(zip(POINTS, parts)), (candidate,))
    permit = cw.EquipRecommendationAction(candidate, "欢愉星徽")
    original = SimpleNamespace(page=cw.Page.BOARD, stage=team.stage, capacity=(1, 2),
                               inventory_equipment=lambda: state.inventory, slot_occupied=lambda p: True,
                               slot_mark=lambda p: p, slot_portrait_matches=lambda p, mark: p == mark,
                               card_equipment=lambda s: 0)
    button = ui.Label("合成", (1025, 732))
    menu = SimpleNamespace(page=cw.Page.EQUIPMENT, stage=team.stage, employee_name=lambda **kw: "希露瓦",
                           equipment_full=lambda: False, equipment_refused=lambda: False,
                           equipped_names=lambda: (), equipment_actions=lambda: (button,),
                           equipment_option=lambda b: item)

    def change(frame, locate, send, after, message, **kwargs):
        assert locate(frame) == (button.point,)
        # 两种钻石都能合成相同星徽。原格、产物不变也必须撤销旧授权。
        frame.equipment_option = lambda b: cw.Equipment.from_recipe("欢愉星徽", ("蓝钻", "垃圾袋"), cell)
        assert not locate(frame) and after(frame)
        return frame

    runner._action = change
    runner._open_equipment = Mock(return_value=menu)
    runner._return_from_equipment = Mock(return_value=original)
    runner._tap = Mock(side_effect=AssertionError("材料已变化"))
    updated, receipt = runner._apply_recommendation(original, state, permit, original)
    assert updated is original and receipt.result == "未派发"
    runner._tap.assert_not_called()
    for inventory in (state.inventory[:1], ((POINTS[0], "红钻"), (POINTS[0], "垃圾袋"))):
        with pytest.raises(_workflow.CurrencyWarsUnavailable):
            runner._apply_recommendation(original, replace(state, inventory=inventory), permit, original)
    runner._open_equipment.assert_called_once()


@pytest.mark.parametrize("key", [registry.HIGH_ANAXA, registry.HIGH_SERVAL])
def test_anonymous_halo_requires_explicit_unassigned_front_permission(key):
    runner = _lineup_runner(key)
    slot = cw.Slot("front", 0, (740, 405), True)
    back = cw.Slot("back", 0, (740, 665), True)
    team = replace(board(slot, back), lineup=runner.lineup)
    frame = SimpleNamespace(page=cw.Page.BOARD, stage=team.stage, slot_occupied=lambda p: True,
                            slot_mark=lambda p: [p], assigned_halo=lambda p: None)
    halo = SimpleNamespace(page=cw.Page.HALO, stage=team.stage)
    runner._open_halo_selection = Mock(return_value=halo)
    runner._select_halo_target = Mock(side_effect=AssertionError("未经许可拖动"))
    for flag in (None, True):
        frame.assigned_halo = lambda p: flag
        with pytest.raises(_workflow.CurrencyWarsUnavailable, match="前台卡位"):
            runner._enter_autonomous_halo(frame, team)
    runner._open_halo_selection.assert_not_called()
    frame.assigned_halo = lambda p: False
    assert runner._enter_autonomous_halo(frame, team) is halo
    assert [s for s, _ in runner.halo_candidate.cards] == [slot]
    for action in (cw.SelectHaloTargetAction(slot, target_first=True),
                   cw.SelectHaloTargetAction(slot, target_first=True, allow_anonymous=True, strict_identity=True),
                   cw.SelectHaloTargetAction(slot, target_first=True, allow_anonymous=True,
                                             position_candidates=(slot, back))):
        runner.autonomous_strategy.decide_halo_target = Mock(return_value=action)
        with pytest.raises(_workflow.CurrencyWarsUnavailable, match="光环"):
            runner._run_autonomous_halo(halo)
    runner._select_halo_target.assert_not_called()


@pytest.mark.parametrize("key", [registry.HIGH_ANAXA, registry.HIGH_SERVAL])
def test_lineup_investment_pressure_and_encounter_order(key):
    from tasks.weekly.currency_wars_strategies import _selection

    policy = _lineup_runner(key).autonomous_strategy
    team = replace(board(), hp=65, lineup=policy.lineup)
    cards = (cw.DialogCard(0, "临时充能", "我方全体恢复10点能量"),
             cw.DialogCard(1, "恢复", "回复8点小队生命值"),
             cw.DialogCard(2, "都是这家伙的错!", "敌人难度降低8", uncollected=True))
    state = cw.DialogSnapshot(cw.Page.CHOICE, "请选择投资策略", team.stage, team, cards, catalog_first=True)
    assert policy.decide_dialog(state).indices == (1,)
    assert policy.decide_dialog(replace(state, board=replace(team, hp=90))).indices == (0,)
    grouped = replace(state, groups=((0,), (1, 2)))
    assert policy.decide_dialog(grouped).indices == (0,)
    labels = (ui.Label("遭遇其九", (555, 405)), ui.Label("遭遇其5", (1354, 405)))
    frame = SimpleNamespace(texts=lambda area: labels, encounter_refresh_count=1)
    assert not _selection.encounter(frame).encounter_cards
    options = _selection.encounter(frame, extended=True).encounter_cards
    encounter = replace(state, title="遭遇节点", cards=options, refresh_available=True)
    assert policy.decide_dialog(encounter).indices == (1,)


@pytest.mark.parametrize("key", [registry.HIGH_ANAXA, registry.HIGH_SERVAL])
def test_lineup_investment_requires_one_verified_free_refresh_per_group(key):
    runner = _lineup_runner(key)
    titles = ("待评估甲", "待评估乙", "待评估丙")
    stage = "2-4"
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), ())
    frame.__dict__.update(page=cw.Page.CHOICE, stage=stage, choice="请选择投资策略",
                          investment_groups=((0,), (1,), (2,)), investment_refresh_points=BUTTONS + ((1730, 550),),
                          uncollected_investment_columns=frozenset())
    frame.investment_card_title = lambda i: ui.Label(titles[i], (550 + i * 400, 420))
    frame.investment_card_texts = lambda i: ()
    frame.investment_titles = lambda: titles
    counts = dict(zip(frame.investment_refresh_points, (2, None, 1)))
    frame.investment_refresh_count = counts.get
    state = runner._autonomous_dialog_snapshot(frame)
    assert state.investment_refresh_counts == (((0,), 2), ((1,), None), ((2,), 1))
    action = runner.autonomous_strategy.decide_dialog(state)
    assert action == cw.RefreshDialogAction(((2,),))
    counts[frame.investment_refresh_points[-1]] = 0
    runner._tap = Mock(side_effect=AssertionError("余次已变，禁止补点"))
    with pytest.raises(CurrencyWarsActionUnready, match="刷新余次已变化"):
        runner._refresh_autonomous_investment(frame, state, action)
    changed = runner._autonomous_dialog_snapshot(frame)
    assert not isinstance(runner.autonomous_strategy.decide_dialog(changed), cw.RefreshDialogAction)
    runner._tap.assert_not_called()


def _a820_runner():
    runner = _lineup_runner(registry.A820_ANAXA)
    runner.requested_mode = "normal"
    runner.mode_confirmed = True
    runner._set_strategy_for_mode("normal")
    return runner


def test_a820_binding_owns_only_one_match_and_actual_mode():
    runner = _a820_runner()
    standard = runner.autonomous_strategy
    first = runner.binding
    assert first == cw.StrategyBinding(registry.A820_ANAXA, "normal", "normal", True, first.match_id)
    standard.interest_banks["1-2"] = 30
    runner._set_strategy_for_mode("normal")
    assert runner.autonomous_strategy is standard and standard.interest_banks["1-2"] == 30
    runner.stage_refreshes["1-2"] = 3
    runner.mode = "overclock"
    runner._set_strategy_for_mode("overclock")
    combo = runner.autonomous_strategy
    assert runner.binding == replace(first, actual_mode="overclock")
    assert combo.strategy_id == first.strategy_id and combo.lineup is runner.lineup
    assert not standard.interest_banks and not runner.stage_refreshes
    combo.space_checks["1-2"] = 2
    runner._reset_match_state()
    assert runner.binding.match_id != first.match_id and not combo.space_checks
    runner.requested_mode = "overclock"
    runner.mode = "normal"
    runner._set_strategy_for_mode("normal")
    assert runner.binding.requested_mode == "overclock" and runner.binding.actual_mode == "normal"
    assert runner.autonomous_strategy is not standard and not runner.autonomous_strategy.interest_banks
    with pytest.raises(_workflow.CurrencyWarsUnavailable):
        runner._set_strategy_for_mode("unknown", confirmed=True)


@pytest.mark.parametrize("key", [registry.DEFAULT_STRATEGY, registry.HIGH_FIREFLY,
                                  registry.HIGH_ANAXA, registry.HIGH_SERVAL])
def test_direct_takeover_does_not_request_an_exit(key):
    assert not _lineup_runner(key).verify_saved_mode


@pytest.mark.parametrize("left,right", [(None, "暂时离开"), ("结束对局", "结束对局"), ("放弃并结算", None)])
def test_a820_ambiguous_exit_controls_never_click(left, right):
    runner = _a820_runner()
    area = ui.END_ACTIVE_MATCH_CONFIRM_BUTTON

    def find(*texts, area):
        name = left if area == ui.END_ACTIVE_MATCH_CONFIRM_BUTTON else right
        return ui.Label(name, (1188, 744)) if name in texts else None

    prompt = SimpleNamespace(page=cw.Page.END_MATCH_CONFIRM, stage=None, end_match_confirm_area=area,
                             find=find, enabled_button=lambda label: label)
    runner._click_to = Mock(side_effect=AssertionError("不能依据结束对局提示猜测退出方向"))
    with pytest.raises(_workflow.CurrencyWarsUnavailable, match="暂时离开"):
        runner._resume_from_live_board(prompt)
    with pytest.raises(_workflow.CurrencyWarsUnavailable, match="未从存档入口"):
        runner._settle_saved_match(prompt)
    runner.mode_confirmed = False
    with pytest.raises(_workflow.CurrencyWarsUnavailable, match="局内模式未确认"):
        runner._settle_saved_match(prompt, current_match=True)
    unknown = SimpleNamespace(page=cw.Page.MODES, unfinished_match=True, menu_mode=None)
    with pytest.raises(_workflow.CurrencyWarsUnavailable, match="存档模式未确认"):
        runner._settle_saved_match(unknown)
    runner._click_to.assert_not_called()


def test_a820_only_counts_confirmed_refreshes_independently_of_automatic_batches():
    runner = _a820_runner()
    policy = runner.autonomous_strategy
    policy.record_refresh = Mock(wraps=policy.record_refresh)
    stage = "1-4"

    def shelf(batch, gold, auto=False):
        return SimpleNamespace(stage=stage, page=cw.Page.SHOP, gold=gold, batch=batch, shop_auto_refreshing=auto,
                               shop_catalog_changed=lambda other: batch != other.batch)

    before, after = shelf(0, 10, True), shelf(1, 10)

    def settle(ready, *args):
        assert not ready(after) and ready(after)
        return after

    runner._expect = settle
    runner._settle_shop(before)
    automatic = policy.record_refresh.call_args.args[0]
    assert automatic == cw.RefreshReceipt(stage, 0, None, 10, 10, True, False, automatic=True)
    assert automatic.free is None and not automatic.confirmed and not runner.stage_refreshes

    def click(frame, locate, ready, message, *, before_click, **kwargs):
        before_click()
        updated = shelf(frame.batch + 1, 10 if frame.batch == 1 else 8)
        assert not ready(updated) and ready(updated)
        return updated

    runner._click_to = click
    current, confirmed = runner._refresh_shop(after, 0, 0, stage)
    free = policy.record_refresh.call_args.args[0]
    assert confirmed and free == cw.RefreshReceipt(stage, 1, 0, 10, 10, True, True)
    assert free.free and free.confirmed
    current, confirmed = runner._refresh_shop(current, 2, 1, stage)
    paid = policy.record_refresh.call_args.args[0]
    assert confirmed and not paid.free and paid.confirmed and paid.actual_cost == 2
    assert paid.original_batch == 2 and runner.stage_refreshes == {stage: 2}
    policy.record_refresh(paid)
    policy.record_refresh(replace(paid, original_batch=3, gold_after=7))
    policy.record_refresh(replace(paid, original_batch=3, dispatched=False))
    policy.record_refresh(replace(paid, original_batch=3, changed=False))
    assert policy.paid_refreshes == policy.free_refreshes == {stage: 1}
    with pytest.raises(CurrencyWarsActionUnready):
        runner._refresh_shop(current, 9, 2, stage)
    assert not policy.record_refresh.call_args.args[0].dispatched
    assert policy.paid_refreshes == policy.free_refreshes == {stage: 1}


def test_a820_experience_receipt_preserves_level_population_exp_balance_and_transition_floor():
    runner = _a820_runner()
    policy = runner.autonomous_strategy
    policy.record_experience = Mock(wraps=policy.record_experience)
    names = (cw.CORE, "白露", "星期日", "花火", "知更鸟", "寒鸦", "风堇")
    slots = tuple(cw.Slot("front" if i < 4 else "back", i, (500 + 100 * i, 405), True,
                          cw.Unit(name, True, True, 2, name == cw.CORE, 0)) for i, name in enumerate(names))
    before = cw.Board("3-2", 40, 80, 7, 7, 7, (28, 32), slots, runner.lineup, "3-7")
    updated = SimpleNamespace(page=cw.Page.BOARD, level=8, capacity=(7, 8), gold=36, experience=(1, 36))
    runner._pay_experience = Mock(return_value=(updated, None))
    runner._execute_experience_plan(None, before, 4, cw.BuyExpAction(1, quoted_price=4, budget=4, max_gain=8))
    receipt = policy.record_experience.call_args.args[0]
    assert receipt.before == before and receipt.dispatched == 1 and receipt.actual_cost == 4
    assert (receipt.level, receipt.used, receipt.capacity, receipt.exp, receipt.gold_after, receipt.gain) == (
        8, 7, 8, (1, 36), 36, 5)
    assert policy.transition_interest_floors == {"3-2": 30}
    assert policy.decision_board(replace(before, stage="3-3")).exp_per_purchase == 5
    assert not hasattr(runner, "a820_transition_interest_floors")
    runner._reset_match_state()
    for invalid in (replace(receipt, dispatched=0), replace(receipt, gold_after=37), replace(receipt, stage="3-4")):
        policy.record_experience(invalid)
    assert not policy.transition_interest_floors and not policy.exp_per_plane


def test_a820_health_uses_verified_source_and_destination_only_within_one_match():
    runner = _a820_runner()
    policy = runner.autonomous_strategy
    raw = replace(board(), gold=42, hp=40)
    assert policy.decision_board(raw).recent_damage == 0
    assert policy.decision_board(replace(raw, gold=24)).interest_bank == 40
    policy.record_battle_health(cw.BattleHealth(1, "1-2", "1-3", 65, 40))
    assert policy.decision_board(raw).recent_damage == 25
    assert policy.event_board(raw, "1-4", 40).recent_damage == 0
    assert policy.decision_board(replace(raw, stage="1-4")).recent_damage == 0
    policy.record_dialog(cw.DialogReceipt(1, "1-1", cw.Page.CHOICE, "投资策略", ("利息上调",), True, True))
    assert policy.decision_board(replace(raw, gold=87)).interest_bank == 80
    assert not hasattr(raw, "interest_bank") and not hasattr(runner, "a820_interest_banks")
    runner._reset_match_state()
    policy.record_battle_health(cw.BattleHealth(2, "1-2", "1-3", None, 40))
    assert policy.decision_board(replace(raw, gold=9)).recent_damage == 0
    assert policy.interest_banks == {"1-3": 0} and not policy.investments


def test_a820_first_unaffordable_endgame_card_and_missing_columns_stop_even_free_refreshes():
    policy = _a820_runner().autonomous_strategy
    slots = tuple(cw.Slot("bench", i, p, False) for i, p in enumerate(ui.BENCH_POINTS[:3]))
    raw = cw.Board("1-4", 3, 32, 0, 3, 3, (0, 4), slots, policy.lineup, "3-7")
    state = cw.ShopSnapshot(raw, 0, ())
    assert policy.decide_shop(state) == cw.RefreshShopAction()
    key = cw.Offer("风堇", 4, (400, 400), 0)
    assert key.cost > raw.gold and policy.decide_shop(replace(state, offers=(key,))) == cw.CloseShopAction()
    assert not isinstance(policy.decide_prep(cw.PrepSnapshot(raw)), cw.OpenShopAction)
    policy.record_refresh(cw.RefreshReceipt(raw.stage, 0, None, 3, 3, True, False, automatic=True))
    assert policy.decide_prep(cw.PrepSnapshot(raw)) == cw.OpenShopAction()
    assert policy.decide_shop(replace(state, unknown_columns=frozenset({2}), allow_partial=True)) == cw.CloseShopAction()
    for batch in range(8):
        policy.record_refresh(cw.RefreshReceipt(raw.stage, batch, 2, 5, 3, True, True))
    assert policy.decide_shop(replace(state, refreshes_used=8)) == cw.RefreshShopAction()
    for batch in range(8, 16):
        policy.record_refresh(cw.RefreshReceipt(raw.stage, batch, 0, 3, 3, True, True))
    assert policy.decide_shop(replace(state, refreshes_used=16)) == cw.CloseShopAction()


def test_a820_deployment_rejection_is_node_local_and_replacement_is_match_local():
    runner = _a820_runner()
    policy = runner.autonomous_strategy
    empty = cw.Slot("front", 0, (740, 405), False)
    core = cw.Slot("bench", 0, ui.BENCH_POINTS[0], True, cw.Unit(cw.CORE, True, False, 1, True, 0))
    raw = cw.Board("1-4", 10, 95, 0, 3, 3, (0, 4), (empty, core), runner.lineup, "3-7")
    assert policy.decide_prep(cw.PrepSnapshot(raw)) == cw.MoveUnitAction(core, empty)
    assert policy.decide_overflow(cw.OverflowSnapshot(raw.stage, raw)) == cw.OverflowMoveAction(core, empty)
    runner._notify_deployment(raw, (core, empty), rejected=True)
    assert policy.decision_board(raw).rejected_recruits == {cw.CORE}
    assert not isinstance(policy.decide_prep(cw.PrepSnapshot(raw)), cw.MoveUnitAction)
    assert not policy.decision_board(replace(raw, stage="1-5")).rejected_recruits
    withdrawn = replace(empty, occupied=True, unit=cw.Unit("万敌", True, False, 1, True, 0))
    runner.held_deployment = (withdrawn, core)
    runner._finish_move(raw, (), move=(core, empty))
    assert policy.replaced_transitions == {"万敌"}
    runner._reset_match_state()
    assert not policy.rejected_recruits and not policy.replaced_transitions


@pytest.mark.parametrize("missing", [False, True])
def test_a820_standard_prep_uses_shared_shop_and_inventory_equipment(missing):
    shared, team, frame = reward_scene(free=True)
    runner = _a820_runner()
    core = replace(team.slots[0], unit=cw.Unit(cw.CORE, True, False, 2, True, 0))
    team = replace(team, lineup=runner.lineup, gold=3, slots=(core, team.slots[2]), final_node="3-7")
    frame.texts = frame.reward_orbs = lambda *args, **kwargs: ()
    frame.inventory_equipment = lambda: ()
    frame.board_advance = ui.Label("出战", (1680, 970))
    runner._read_board = Mock(return_value=(frame, team))
    runner._settle_board = shared._settle_board
    runner.pointer_parked_stage = team.stage
    key = cw.Offer("风堇", 4, (400, 400), 0)
    shop = SimpleNamespace(page=cw.Page.SHOP, stage=team.stage, gold=3, offers=(key,), shop_refresh_price=0,
                           shop_slot_empty=lambda column: not missing or column != 3, shop_column_name=lambda i: "")
    runner._open_shop = Mock(return_value=shop)
    runner._settle_shop = lambda f: f
    runner._close_shop = Mock(return_value=frame)
    runner._refresh_shop = runner._buy_shop_offer = Mock(side_effect=AssertionError("未授权消费"))
    runner._shop = runner._prepare = Mock(side_effect=AssertionError("不得调用旧运营路径"))
    runner._equip = Mock(side_effect=AssertionError("不得调用旧装备流程"))
    runner._run_autonomous_inventory_equip = Mock(wraps=runner._run_autonomous_inventory_equip)
    runner._advance_autonomous_board = Mock(return_value=SimpleNamespace(page=cw.Page.BATTLE))
    assert runner._play_step(frame).page == cw.Page.BATTLE
    assert runner._open_shop.call_count == (1 + _workflow.SHOP_CATALOG_RETRIES if missing else 1)
    assert runner._close_shop.call_count == runner._open_shop.call_count
    runner._equip.assert_not_called()
    runner._run_autonomous_inventory_equip.assert_called_once()
    runner._advance_autonomous_board.assert_called_once()


@pytest.mark.parametrize("change", ["slot", "locked", "halo", "equipment", "balance", "protected"])
def test_a820_rechecks_ordinary_sale_before_opening_details(change):
    runner = _a820_runner()
    slot = cw.Slot("bench", 0, ui.BENCH_POINTS[0], True, cw.Unit("银狼", True, True, 1, False, 0))
    team = replace(board(slot), lineup=runner.lineup)
    frame = SimpleNamespace(page=cw.Page.BOARD, stage=team.stage, capacity=(team.used, team.capacity),
                            gold=team.gold + int(change == "balance"), shop_open=False,
                            locked_bench_slots={slot.point} if change == "locked" else set(),
                            slot_occupied=lambda p: True, card_equipment=lambda s: int(change == "equipment"),
                            assigned_halo=lambda p: change == "halo")
    if change == "protected":
        runner._move_dialog_slots = (slot,)
    selected = replace(slot, point=ui.BENCH_POINTS[1]) if change == "slot" else slot
    runner._open_detail = Mock(side_effect=AssertionError("未获出售许可"))
    with pytest.raises(_workflow.CurrencyWarsUnavailable):
        runner._execute_autonomous_prep(frame, team, cw.SellUnitAction(selected, minimum_price=1))
    runner._open_detail.assert_not_called()
    assert not runner.reserve_sales


def test_a820_battle_health_receipt_counts_once_and_does_not_infer_loss_after_takeover():
    runner = _a820_runner()
    runner.frame = SimpleNamespace(page=cw.Page.BOARD, stage="1-3", capacity=(1, 2),
                                   active_reward_node=False, squad_health=84,
                                   board_advance=ui.Label("出战", (1680, 970)), inventory_cells=(), inventory_equipment=lambda: ())
    runner.last_board = board()
    runner._mark_battle_entry()
    runner._observe_battle_progress(SimpleNamespace(page=cw.Page.BATTLE, stage="1-3"))
    runner._observe_battle_progress(SimpleNamespace(page=cw.Page.BOARD, stage="1-4", squad_health=66))
    policy = runner.autonomous_strategy
    assert policy.last_health == cw.BattleHealth(1, "1-3", "1-4", 84, 66)
    runner._observe_battle_progress(SimpleNamespace(page=cw.Page.BOARD, stage="1-4", squad_health=58))
    assert policy.decision_board(replace(board(), stage="1-4")).recent_damage == 18
    runner._reset_match_state()
    runner.frame = SimpleNamespace(page=cw.Page.CONFIRM_FIGHT, stage="1-3")
    runner._mark_battle_entry()
    runner._observe_battle_progress(SimpleNamespace(page=cw.Page.BOARD, stage="1-4", squad_health=34))
    assert policy.decision_board(replace(board(), stage="1-4")).recent_damage == 0


@pytest.mark.parametrize("confirmed", [False, True])
def test_a820_ordinary_sale_needs_exact_balance_and_empty_original_slot(confirmed):
    runner = _a820_runner()
    slot = cw.Slot("bench", 0, ui.BENCH_POINTS[0], True, cw.Unit("银狼", True, True, 1, False, 0))
    team = replace(board(slot), lineup=runner.lineup)
    frame = SimpleNamespace(page=cw.Page.BOARD, stage=team.stage, capacity=(team.used, team.capacity),
                            gold=team.gold, shop_open=False, locked_bench_slots=set(),
                            slot_occupied=lambda p: True, card_equipment=lambda s: 0,
                            assigned_halo=lambda p: False, slot_mark=lambda p: Image.new("RGB", (8, 8)))
    detail = SimpleNamespace(page=cw.Page.DETAIL, stage=team.stage, employee_name=lambda **kw: "银狼",
                             shop_open=False, preparation_banner=False, employee_deployment_locked=lambda: False,
                             equipped_names=tuple, equipped_slots=tuple, sell_price=2,
                             find=lambda *a, **kw: ui.Label("出售", (1250, 920)))
    after = SimpleNamespace(page=cw.Page.BOARD, stage=team.stage, gold=team.gold + (2 if confirmed else 1),
                            slot_occupied=lambda p: False, shop_open=False)

    def open_detail(f, actual, *, check_portrait, ready):
        assert actual == slot and check_portrait and ready(f)
        assert not ready(SimpleNamespace(**(vars(f) | {"gold": f.gold + 1})))
        return detail

    def transact(f, locate, send, advanced, *args, **kw):
        assert locate(f) == ((1250, 920),)
        assert not locate(SimpleNamespace(**(vars(f) | {"employee_name": lambda **kw: "白露"})))
        assert not locate(SimpleNamespace(**(vars(f) | {"sell_price": 0})))
        send(f, *locate(f), mark_sent=lambda: None)
        assert bool(advanced(after)) == confirmed
        return after

    runner._open_detail = open_detail
    runner._action = transact
    runner._tap = Mock(side_effect=lambda f, point, **kw: kw["before_click"]())
    runner.autonomous_strategy.record_sale = Mock()
    action = cw.SellUnitAction(slot, minimum_price=1)
    if confirmed:
        assert runner._execute_autonomous_prep(frame, team, action) is after
        runner.autonomous_strategy.record_sale.assert_called_once_with("银狼", None, ())
        assert not runner.reserve_sales
    else:
        with pytest.raises(_workflow.CurrencyWarsUnavailable, match="未核实原位变化和准确售价到账"):
            runner._execute_autonomous_prep(frame, team, action)
        runner.autonomous_strategy.record_sale.assert_not_called()
        assert (team.stage, slot.point) in runner.reserve_sales
        with pytest.raises(_workflow.CurrencyWarsUnavailable, match="未核实的操作"):
            runner._resume_from_live_board(after)
    runner._tap.assert_called_once()


def test_a820_overclock_has_the_same_decisions_as_the_standalone_combo_strategy():
    runner = _a820_runner()
    runner.mode = "overclock"
    runner._set_strategy_for_mode("overclock")
    combo = _lineup_runner(registry.HIGH_ANAXA)
    combo.mode = "overclock"
    combo._set_strategy_for_mode("overclock", confirmed=True)
    assert runner.lineup == combo.lineup and runner.equipment_focus == combo.equipment_focus
    empty = cw.Slot("front", 0, (740, 405), False)
    core = cw.Slot("bench", 0, ui.BENCH_POINTS[0], True, cw.Unit(cw.CORE, True, False, 1, True, 0))
    team = cw.Board("1-4", 21, 65, 0, 3, 3, (0, 4), (empty, core, replace(
        core, index=1, point=ui.BENCH_POINTS[1], occupied=False, unit=None)), final_node="3-5")
    offer = cw.Offer(cw.CORE, 2, (400, 400), 0, True)

    def decisions(r):
        policy = r.autonomous_strategy
        raw = replace(team, lineup=r.lineup)
        return (policy.decide_prep(cw.PrepSnapshot(raw, "overclock")),
                policy.decide_shop(cw.ShopSnapshot(raw, 2, (offer,))),
                policy.decide_overflow(cw.OverflowSnapshot(raw.stage, raw)))

    assert decisions(runner) == decisions(combo)


def _a820_field(*, stars=2, equipment=0, hp=90, stage="3-7"):
    core = cw.Slot("front", 0, (740, 405), True, cw.Unit(cw.CORE, True, False, stars, equipment=equipment))
    team = replace(board(core), stage=stage, gold=51, hp=hp, lineup=a820.LINEUP, final_node="3-7")
    return team, core


def _a820_bag(team, *items, **kwargs):
    cells = tuple(cw.InventoryCell((1844 - i * 78, 248), True, name) for i, name in enumerate(items))
    return cw.InventoryEquipSnapshot(team, items, inventory_cells=cells, **kwargs)


@pytest.mark.parametrize("parts", [("红钻", "生命之花"), ("生命之花", "红钻")])
def test_a820_authorizes_two_real_cells_and_only_the_dream_recipe(parts):
    policy = a820.AnaxaA820Strategy()
    team, core = _a820_field()
    state = _a820_bag(team, *parts)
    action = policy.decide_inventory_equip(state)
    assert isinstance(action, cw.CraftEquipmentAction)
    assert action.require_exact_product and action.result == cw.DREAM_EMBLEM
    assert action.source_cells == tuple(c.point for c in state.inventory_cells)
    assert Counter(action.ingredients) == Counter(parts)
    left, right = state.inventory_cells
    for invalid in (replace(state, inventory_cells=(left, replace(right, point=left.point))),
                    replace(state, inventory_cells=(left,)), replace(state, mode_confirmed=False)):
        assert policy.decide_inventory_equip(invalid) == cw.SkipEquipAction()
    assert not isinstance(policy.decide_inventory_equip(_a820_bag(team, "蓝钻", "生命之花")),
                          cw.CraftEquipmentAction)
    wear = policy.decide_inventory_equip(_a820_bag(team, cw.DREAM_EMBLEM))
    assert wear.slot == core and wear.emblem and wear.verify_detail and not wear.allow_retry_once


@pytest.mark.parametrize("revealed,accepted", [("量产型装甲", True), ("红钻", False), (None, False),
                                               ("生命之花", False), (cw.DREAM_EMBLEM, False)])
def test_a820_full_bag_only_records_one_verified_product(revealed, accepted):
    parts = ("红钻", "生命之花")
    action = cw.CraftEquipmentAction(parts, cw.DREAM_EMBLEM, POINTS, require_exact_product=True)
    before = Counter(parts) + Counter({"轮滑鞋": 10})
    after = Counter((cw.DREAM_EMBLEM, revealed)) + Counter({"轮滑鞋": 10})
    receipt = AutonomousRunner._craft_receipt("3-7", action, before, after, True)
    assert bool(receipt) is accepted
    if receipt:
        assert receipt.consumed == parts and receipt.gained == (cw.DREAM_EMBLEM,)
    assert not AutonomousRunner._craft_receipt("3-7", action, before, after, False)


@pytest.mark.parametrize("stars,equipment", [(None, 0), (2, None), (2, 1), (2, 3)])
def test_a820_does_not_infer_empty_loadout(stars, equipment):
    team, _ = _a820_field(stars=stars, equipment=equipment)
    state = _a820_bag(team, "火力风暴潮", consumables=(cw.Consumable(cw.FORTUNE_TOKEN, POINTS[0], None),))
    assert a820.AnaxaA820Strategy().decide_inventory_equip(state) == cw.SkipEquipAction()


def test_a820_token_binds_original_slot_and_requires_a_receipt_before_stopping():
    team, core = _a820_field()
    policy = a820.AnaxaA820Strategy()
    token = cw.Consumable(cw.FORTUNE_TOKEN, POINTS[0], None)
    state = _a820_bag(team, consumables=(token,))
    use = policy.decide_inventory_equip(state)
    assert use == cw.UseConsumableAction(token.name, core, token.point, token_points=(token.point,))
    popup = cw.DialogSnapshot(cw.Page.CHOICE, token.name, team.stage, team,
                              (cw.DialogCard(0, "永动机"), cw.DialogCard(1, "火力风暴潮")),
                              consumable_slot=core, consumable_target=core.unit.name, consumable_item=token.name)
    assert policy.decide_dialog(popup) == cw.SelectDialogIndicesAction((1,), verify_inventory_gain=True)
    assert policy.decide_dialog(replace(popup, consumable_slot=None)) == cw.SkipDialogAction()
    assert policy.decide_inventory_equip(state) == use
    policy.record_equipment_progress(cw.EquipmentReceipt(team.stage, use, gained=("火力风暴潮",)))
    assert policy.decide_inventory_equip(state) == cw.SkipEquipAction()
    policy.reset_match()
    assert policy.decide_inventory_equip(state) == use


@pytest.mark.parametrize("stage,mode,allowed", [("3-7", "normal", True), ("3-5", "normal", False),
                                              ("3-7", "overclock", False), (None, "normal", False)])
def test_a820_terminal_resume_is_an_explicit_strategy_permission(stage, mode, allowed):
    runner = _a820_runner()
    runner.mode = mode
    frame = SimpleNamespace(page=cw.Page.CHOICE, stage=stage, choice=cw.FORTUNE_TOKEN)
    assert runner._can_resume_reward(frame) is allowed
    state = cw.DialogSnapshot(frame.page, frame.choice, stage, mode=mode, resuming=True,
                              cards=(cw.DialogCard(0, "胜利之旗"),))
    assert isinstance(runner.autonomous_strategy.decide_dialog(state), cw.SelectDialogIndicesAction) is allowed


@pytest.mark.parametrize("fault", ["no_gain", "wrong_stage", "unspent", "ok"])
def test_a820_token_return_requires_both_actual_gain_and_consumption(fault):
    runner = _a820_runner()
    team, core = _a820_field(stage="1-3")
    token = cw.Consumable(cw.FORTUNE_TOKEN, POINTS[0], None)
    use = cw.UseConsumableAction(token.name, core, token.point, token_points=(token.point,))
    item = "火力风暴潮"
    runner._consumable_reward = _workflow._ConsumableReward(token.name, cw.CORE, team.stage, None, Counter(), use)
    frame = bag(*(() if fault == "no_gain" else (item,)))
    frame.s2_consumables = (token,) if fault == "unspent" else ()
    if fault == "wrong_stage":
        frame.stage = "1-4"
    runner._wait = Mock(return_value=None)
    if fault == "ok":
        assert runner._finish_autonomous_consumable_reward(frame, item, verify_gain=True) is frame
        assert runner.autonomous_strategy.tokens_used == {"1-3"}
    else:
        with pytest.raises(_workflow.CurrencyWarsUnavailable, match="未确认入包"):
            runner._finish_autonomous_consumable_reward(frame, item, verify_gain=True)
        assert not runner.autonomous_strategy.tokens_used


def test_a820_projector_needs_verified_source_charge_count_and_a_free_bench():
    team, core = _a820_field(stars=1)
    free = cw.Slot("bench", 0, ui.BENCH_POINTS[0], False)
    team = replace(team, slots=(core, free))
    tool = cw.Consumable(cw.PROJECTORS[0], POINTS[0], 2)
    state = cw.PrepSnapshot(team, consumables=(tool,), deferred_ops=frozenset(("部署",)))
    policy = a820.AnaxaA820Strategy()
    use = policy.decide_prep(state)
    assert use == cw.UseConsumableAction(tool.name, core, tool.point, expected_charges=2)
    for change in (replace(state, consumables=(replace(tool, charges=None),)),
                   replace(state, board=replace(team, slots=(core,))),
                   replace(state, consumables=(tool, replace(tool, point=POINTS[1])))):
        assert not isinstance(policy.decide_prep(change), cw.UseConsumableAction)
    runner = _a820_runner()
    frame = SimpleNamespace(s2_consumables=(replace(tool, charges=1),))
    runner._drag_to = Mock()
    with pytest.raises(CurrencyWarsActionUnready, match="投影仪原格"):
        runner._use_autonomous_consumable(frame, team, use)
    runner._drag_to.assert_not_called()


def test_a820_furnace_protects_guide_components_and_rechecks_charges():
    policy = a820.AnaxaA820Strategy()
    team, _ = _a820_field()
    kwargs = dict(furnace=(1600, 755), reforge_charges=2)
    state = _a820_bag(team, "以太钻头", **kwargs)
    action = policy.decide_inventory_equip(state)
    assert isinstance(action, cw.ReforgeItemAction)
    assert action.expected_charges == 2 and action.source_cell == state.inventory_cells[0].point
    assert AutonomousRunner._furnace_issue(SimpleNamespace(smelting_furnace=state.furnace), action, 1)
    for item in ("生命之花", "红钻", "光能电池", "轮滑鞋"):
        assert not isinstance(policy.decide_inventory_equip(_a820_bag(team, item, **kwargs)), cw.ReforgeItemAction)
    policy.record_equipment_progress(cw.EquipmentReceipt(team.stage, action, (action.item,), ("永动机",)))
    assert not isinstance(policy.decide_inventory_equip(state), cw.ReforgeItemAction)


@pytest.mark.parametrize("hp,difficulty,extra,accept", [
    (90, 5, 0, True), (64, 5, 0, False), (35, 2, 0, False), (35, 1, 0, True),
    (65, 6, 0, False), (65, None, 0, False), (65, 0, None, False), (65, 0, 2, False), (65, 0, 1, True),
])
def test_a820_halo_limits_use_hp_capacity_and_explicit_effects(hp, difficulty, extra, accept):
    team, core = _a820_field(hp=hp)
    option = cw.HaloOptionCard(0, "灵魂打击者", "我方伤害提高", difficulty=difficulty, extra_capacity=extra)
    state = cw.HaloSnapshot(team.stage, team, 40, target=core, target_verified=True,
                            target_assigned=False, options=(option,))
    policy = a820.AnaxaA820Strategy()
    assert isinstance(policy.decide_halo_option(state), cw.SelectHaloOptionAction) is accept
    assert policy.decide_halo_option(replace(state, target_assigned=True)) == cw.SkipHaloAction()
    assert policy.decide_halo_option(replace(state, target_verified=False)) == cw.SkipHaloAction()


def test_a820_halo_only_pays_from_surplus_and_records_verified_interest_bonus():
    team, core = _a820_field(stage="1-9")
    options = tuple(cw.HaloOptionCard(i, title, "提高伤害", difficulty=2, extra_capacity=0)
                    for i, title in enumerate(("逐日", "天选幸运儿")))
    policy = a820.AnaxaA820Strategy()
    state = cw.HaloSnapshot(team.stage, team, 51, target=core, target_verified=True, target_assigned=False,
                            refresh_price=1, refresh_remaining=4, options=options)
    assert isinstance(policy.decide_halo_option(replace(state, gold=50)), cw.SelectHaloOptionAction)
    first = policy.decide_halo_option(state)
    assert first == cw.RefreshHaloAction(1)
    assert not policy.paid_halo_refreshes
    policy.record_halo_refresh(state, first)
    second = policy.decide_halo_option(replace(state, attempt_round=1))
    assert second == cw.RefreshHaloAction(1, reduce_difficulty=True)
    policy.record_halo_refresh(state, second)
    assert isinstance(policy.decide_halo_option(replace(state, attempt_round=2)), cw.SelectHaloOptionAction)
    assert policy.decide_halo_option(replace(state, can_skip=True, attempt_round=8)) == cw.SkipHaloAction()
    policy.record_halo_selection(team.stage, core, "富翁的梦泡")
    assert policy.decision_board(team).interest_cap == cw.INTEREST_CAP
    assigned = replace(core, unit=replace(core.unit, has_halo=True))
    assert policy.decision_board(replace(team, slots=(assigned,))).interest_cap == 80


@pytest.mark.parametrize("left,right,remaining,used,refresh", [
    ("遭遇其三", "遭遇其二", 1, 0, True), ("遭遇其四", "遭遇其一", 1, 0, False),
    ("遭遇其三", "遭遇其二", 0, 0, False), ("遭遇其三", "遭遇其二", 1, 1, False),
])
def test_a820_encounter_needs_an_original_pair_and_an_unused_free_refresh(left, right, remaining, used, refresh):
    policy = a820.AnaxaA820Strategy()
    cards = cw.DialogCard(0, left), cw.DialogCard(1, right)
    state = cw.DialogSnapshot(cw.Page.CHOICE, "遭遇节点", "1-3", cards=cards,
                              refresh_available=True, refresh_remaining=remaining, refreshes_used=used)
    expected = cw.RefreshEncounterAction(state.stage, cards, remaining) if refresh else cw.SelectDialogIndicesAction((1,))
    assert policy.decide_dialog(state) == expected
    assert policy.decide_dialog(replace(state, cards=cards[:1])) == cw.SkipDialogAction()


def test_a820_supply_keeps_high_value_and_never_refreshes_an_unknown_column():
    policy = a820.AnaxaA820Strategy()
    cards = cw.DialogCard(0, "银狼"), cw.DialogCard(1, "瓦尔特")
    state = cw.DialogSnapshot(cw.Page.CHOICE, "补给阶段", "1-3", cards=cards, refresh_available=True,
                              refresh_remaining=1)
    assert policy.decide_dialog(state) == cw.RefreshDialogAction()
    for title in ("", cw.CORE, "角色未辨认"):
        changed = replace(state, cards=(cards[0], cw.DialogCard(1, title)))
        action = policy.decide_dialog(changed)
        assert action == cw.SelectDialogIndicesAction((1 if title == cw.CORE else 0,))
    assert policy.decide_dialog(replace(state, refresh_remaining=0)) == cw.SelectDialogIndicesAction((0,))


def test_a820_dialog_receipts_do_not_credit_intent_or_duplicate_results():
    policy = a820.AnaxaA820Strategy()
    receipt = cw.DialogReceipt(1, "2-2", cw.Page.GARDEN, "奇兽花园", ("努努斯",))
    for partial in (receipt, replace(receipt, confirmation_sent=True), replace(receipt, departed=True),
                    replace(receipt, departed=True, confirmation_sent=True),
                    replace(receipt, departed=True, confirmation_sent=True, recruited=("蜜果羹",))):
        policy.record_dialog(partial)
        assert not policy.garden_recruits
    verified = replace(receipt, departed=True, confirmation_sent=True, recruited=receipt.selected)
    policy.record_dialog(verified)
    policy.record_dialog(verified)
    assert policy.garden_recruits == {"努努斯": 1}
    release = replace(verified, event_id=2, selected=("自由之角",), recruited=())
    policy.record_dialog(release)
    assert policy.garden_recruits
    policy.record_dialog(replace(release, released=True))
    assert not policy.garden_recruits
    investment = cw.DialogReceipt(3, "2-2", cw.Page.CHOICE, "投资策略", ("升级锅炉", "利息上调"))
    policy.record_dialog(replace(investment, departed=True))
    policy.record_dialog(replace(investment, confirmation_sent=True))
    assert not policy.investments
    policy.record_dialog(replace(investment, departed=True, confirmation_sent=True))
    assert policy.investments == set(investment.selected)
    policy.reset_match()
    assert not (policy.investments or policy.applied_events or policy.garden_recruits)


@pytest.mark.parametrize("text,stage,expected", [
    ("已招募「努努斯」", "2-2", 1), ("已招募「努努斯」", "2-3", 0), ("获得奇美拉蜜果羹", "2-2", 0),
    ("努努斯", "2-2", 0), ("招募努努斯后我方伤害提高", "2-2", 0), ("", "2-2", 0),
])
def test_a820_garden_result_must_match_selected_companion_and_node(text, stage, expected):
    runner = _a820_runner()
    canvas = Image.new("RGB", (1920, 1080))
    before = ui.Frame(canvas, ())
    before.page, before.stage, before.choice = cw.Page.GARDEN, "2-2", None
    before.board_effect_cards = ((ui.Label("努努斯", (350, 399)), "奇美拉"), (ui.Label("金币", (875, 399)), "金币"))
    after = ui.Frame(canvas, (ui.Label(text, (970, 332)),))
    after.page, after.stage = cw.Page.BOARD, stage

    def choose(frame, option, confirm, advanced, message, *, can_confirm, on_select, on_confirm):
        card = option(frame, 0)
        assert card.text == "努努斯" and can_confirm(frame, card)
        on_select(frame, card.point)
        on_confirm(frame)
        assert not runner.autonomous_strategy.garden_recruits
        return after

    runner._choose_single = choose
    assert runner._submit_autonomous_dialog(before) is after
    assert runner.autonomous_strategy.garden_recruits["努努斯"] == expected
    if not text:
        delayed = ui.Frame(canvas, (ui.Label("已招募「努努斯」", (970, 332)),))
        delayed.page, delayed.stage = cw.Page.BOARD, "2-2"
        for _ in range(2):
            runner._settle_recruits(replace(board(), stage="2-2"), frame=delayed)
        assert runner.autonomous_strategy.garden_recruits["努努斯"] == 1


def test_a820_pending_worn_and_owned_items_do_not_create_extra_inventory():
    runner = _a820_runner()
    team, core = _a820_field(equipment=1)
    gear = ((core.point, (cw.DREAM_EMBLEM,)),)
    state = cw.DialogSnapshot(cw.Page.CHOICE, "简易武装箱", team.stage, team, worn_gear=gear,
                              inventory_items=("轮滑鞋",), pending_reward_items=("火力风暴潮",))
    policy = runner.autonomous_strategy
    policy.observe_inventory(state.inventory_items, gear)
    stock, worn = policy._reward_assets(state, policy._loadouts(team, gear))
    assert stock == ("轮滑鞋", "火力风暴潮") and worn == (cw.DREAM_EMBLEM,)
    assert policy.inventory == ("轮滑鞋",)
    policy.record_dialog = Mock()
    for _ in range(2):
        receipt = runner._dialog_result(state, ("火力风暴潮",), True)
        runner._expect_reward_items(state, receipt.selected, receipt=receipt)
        runner._expect_reward_items(state, receipt.selected, receipt=receipt)
    assert runner._pending_reward_items == {"火力风暴潮": 2}
    for _ in range(2):
        runner._settle_reward_items(team.stage, stock)
    calls = [args[0] for args, _ in policy.record_dialog.call_args_list]
    assert [r.received for r in calls] == [(), (), ("火力风暴潮",)]
    assert calls[0].event_id == calls[-1].event_id and calls[1].event_id != calls[-1].event_id
    assert not runner._pending_reward_items


@pytest.mark.parametrize("changed,credited", [("same", 0), ("one", 1), ("unknown", 0), ("next_node", 0)])
def test_a820_recruit_arrival_is_limited_to_verified_copy_delta(changed, credited):
    runner = _a820_runner()
    team, core = _a820_field(stars=1)
    state = cw.DialogSnapshot(cw.Page.CHOICE, "员工招募书", team.stage, team)
    record = runner.autonomous_strategy.record_dialog = Mock()
    for _ in range(2):
        runner._expect_recruit(state, runner._dialog_result(state, (cw.CORE,), True))
    spare = replace(core, point=ui.BENCH_POINTS[0], zone="bench", unit=None if changed == "unknown" else core.unit)
    after = replace(team, stage="1-3" if changed == "next_node" else team.stage, slots=(core, spare))
    runner._settle_recruits(team if changed == "same" else after)
    runner._settle_recruits(after)
    assert sum(bool(args[0].recruited) for args, _ in record.call_args_list) == credited


def test_a820_furnace_receipt_binds_exact_charge_and_stable_actual_product():
    runner = _a820_runner()
    furnace = (1550, 775)
    action = cw.ReforgeItemAction("以太钻头", source_cell=POINTS[0], furnace=furnace, expected_charges=2)
    first = bag(action.item)
    first.smelting_furnace, first.reforge_charges = furnace, 2
    first.reforge_tool, first.bench_slots, first.texts = lambda: furnace, lambda: (), lambda *_: ()
    record = runner.autonomous_strategy.record_equipment_progress = Mock()

    def observed(item, charges):
        frame = bag(item)
        frame.reforge_charges = charges
        return frame

    def drag(frame, locate, settled, *args, before_drag, **kwargs):
        assert locate(frame) == (furnace, POINTS[0])
        before_drag()
        assert not locate(frame)
        assert not settled(observed("火力风暴潮", 2))
        assert not settled(observed("火力风暴潮", 1))
        assert not settled(observed("永动机", 1))
        assert not settled(observed(None, 1))
        after = observed("永动机", 1)
        assert not settled(after) and not settled(after)
        record.assert_not_called()
        last = observed("永动机", 1)
        assert settled(last)
        return last

    runner._drag_to = Mock(side_effect=drag)
    runner._board_pair(first, board(), action)
    record.assert_called_once_with(cw.EquipmentReceipt("1-3", action, ("以太钻头",), ("永动机",)))
    runner._drag_to.assert_called_once()


@pytest.mark.parametrize("actual", [("火力风暴潮",), ("蓄能帆",), None])
def test_a820_wear_requires_matching_owner_detail_after_stock_decreases(actual):
    runner = _a820_runner()
    team, core = _a820_field(stage="1-3")
    item = "火力风暴潮"
    use = cw.EquipInventoryItemAction(core, item, POINTS[0], allow_retry_once=False, verify_detail=True)
    first, after = bag(item), bag()
    for f in (first, after):
        f.slot_mark, f.slot_occupied, f.slot_portrait_matches = lambda _: 1, lambda _: True, lambda *_: True
        f.card_stars, f.gear_icon_marks = lambda *_, **kwargs: 2, lambda *_: ()
        f.locked_bench_slots = f.black_hole_slots = set()
    first.card_equipment, after.card_equipment = lambda _: 0, lambda _: 1

    def drag(frame, locate, settled, *args, before_drag, **kwargs):
        assert locate(frame) == (POINTS[0], core.point)
        before_drag()
        assert settled(after)
        return after

    runner._drag_to = Mock(side_effect=drag)
    runner._inspect_slot_gear = Mock(return_value=(after, actual))
    if actual == (item,):
        assert runner._equip_directed(first, team, use, ()) is after
        assert runner.autonomous_worn_gear[core.point, cw.CORE, 2] == actual
    else:
        with pytest.raises(_workflow.CurrencyWarsUnavailable, match="原角色详情未核实"):
            runner._equip_directed(first, team, use, ())
        assert not runner.autonomous_worn_gear
    runner._drag_to.assert_called_once()
    runner._inspect_slot_gear.assert_called_once()


def test_a820_projector_verifies_original_tool_and_equivalent_copies_twice():
    runner = _a820_runner()
    team, core = _a820_field(stars=1, stage="1-3")
    free = cw.Slot("bench", 0, ui.BENCH_POINTS[0], False)
    team = replace(team, slots=(core, free))
    tool = cw.Consumable(cw.PROJECTORS[0], POINTS[0], 2)
    use = cw.UseConsumableAction(tool.name, core, tool.point, expected_charges=2)

    def screen(*, copied=True, point=tool.point, charges=1):
        f = bag()
        f.gold, f.s2_consumables = team.gold, (replace(tool, point=point, charges=charges),)
        f.locked_bench_slots = f.black_hole_slots = set()
        f.slot_mark, f.slot_portrait_matches = lambda _: 1, lambda *_: True
        f.card_stars, f.slot_occupied = lambda *_, **kwargs: 1, lambda p: copied or p == core.point
        return f

    def drag(frame, locate, settled, *args, before_drag, **kwargs):
        assert locate(frame) == (tool.point, core.point)
        assert not locate(screen(copied=False, point=POINTS[1], charges=2))
        before_drag()
        assert not settled(screen(copied=False))
        assert not settled(screen(charges=2))
        assert not settled(screen(point=POINTS[1]))
        first = screen()
        assert not settled(first)
        assert not settled(first)
        last = screen()
        assert settled(last)
        return last

    runner._drag_to = Mock(side_effect=drag)
    runner._change_copies = Mock()
    runner._use_autonomous_consumable(screen(copied=False, charges=2), team, use)
    runner._change_copies.assert_called_once_with(cw.CORE, 1, team, source=tool.name)
    assert not runner._pending_consumables


@pytest.mark.parametrize("label,selected,enabled,allowed", [
    ("刷新", False, True, False), ("免费刷新", None, True, False), ("免费刷新", True, True, False),
    ("免费刷新", False, False, False), ("免费刷新", False, True, True),
])
def test_a820_supply_requires_verified_unused_free_button(label, selected, enabled, allowed):
    runner = _a820_runner()
    f = ui.Frame(Image.new("RGB", (1920, 1080)), (ui.Label(label, (855, 912)),))
    f.supply_selected = lambda: selected
    f.enabled_button = lambda button: button if enabled else None
    assert bool(runner._supply_refresh_control(f)) is allowed


def test_a820_encounter_executor_rechecks_both_original_titles_and_exact_debit():
    runner = _a820_runner()

    def popup(right, count):
        labels = tuple(ui.Label(name, (x, 389)) for x, name in zip(ui.ENCOUNTER_CENTERS, ("遭遇其三", right)))
        f = ui.Frame(Image.new("RGB", (1920, 1080)), labels, options=runner.frame_options)
        f.page, f.stage, f.choice = cw.Page.CHOICE, "1-3", "遭遇节点"
        f.encounter_refresh_count = count
        return f

    before = popup("遭遇其二", 2)
    state = runner._autonomous_dialog_snapshot(before)
    action = runner.autonomous_strategy.decide_dialog(state)
    assert isinstance(action, cw.RefreshEncounterAction)
    after = popup("遭遇其一", 1)

    def click(frame, locate, settled, *args, before_click, **kwargs):
        assert locate(frame) == (671, 900)
        assert not locate(popup("遭遇其四", 2))
        assert not locate(popup("遭遇其二", 1))
        assert not settled(after)
        before_click()
        assert not settled(before) and not settled(popup("遭遇其一", 0))
        assert settled(after)
        return after

    runner._click_to = Mock(side_effect=click)
    assert runner._refresh_encounter(before, state, action) is after
    assert runner.autonomous_strategy.decide_dialog(runner._autonomous_dialog_snapshot(after)).indices == (1,)
    with pytest.raises(_workflow.CurrencyWarsUnavailable):
        runner._refresh_encounter(before, state, action)
    runner._click_to.assert_called_once()


def test_a820_token_gain_cannot_complete_an_earlier_pending_reward():
    runner = _a820_runner()
    record = runner.autonomous_strategy.record_equipment_reward = Mock()
    actual = runner.autonomous_strategy.record_dialog = Mock()
    item = "火力风暴潮"
    state = cw.DialogSnapshot(cw.Page.CHOICE, "简易武装箱", "1-3", inventory_items=("轮滑鞋",))
    box = runner._dialog_result(state, (item,), True)
    runner._expect_reward_items(state, (item,), receipt=box)
    state = replace(state, title=cw.FORTUNE_TOKEN)
    token = runner._dialog_result(state, (item,), True)
    runner._consumable_reward = _workflow._ConsumableReward(state.title, "", state.stage, None,
                                                            Counter(state.inventory_items))
    result = bag("轮滑鞋", item)
    runner._finish_autonomous_consumable_reward(result, item, receipt=token, verify_gain=True)
    runner._settle_reward_items(state.stage, ("轮滑鞋", item))
    record.assert_called_once_with((item,))
    assert [args[0] for args, _ in actual.call_args_list if args[0].received] == [replace(token, received=(item,))]


def _guide_input():
    import dynamic_guide
    return dynamic_guide._parse_guide(
        [("【推荐阵容】", None), ("开局先攒金币，装备先给流萤，等到8级搜核心成员，再调整前后台阵容站位", None)],
        ["流萤", "花火"], ["白露", "寒鸦"], {}, ["流萤"], (1920, 1080))


@pytest.mark.parametrize("key", [registry.DEFAULT_STRATEGY, registry.HIGH_HERTA, registry.HIGH_FIREFLY,
                                registry.A820_ANAXA, registry.HIGH_ANAXA, registry.HIGH_SERVAL])
def test_confirmed_guide_binding_clears_original_permissions_for_one_match(monkeypatch, key):
    import dynamic_guide
    runner = _lineup_runner(key)
    options = runner.frame_options
    guide = _guide_input()
    assert guide.confirmed and guide.lineup.guide_front == {"流萤", "花火"}
    assert guide.lineup.three_star_level == 8 and guide.title and guide.operation
    frame = SimpleNamespace(stage="1-1", page=cw.Page.BOARD)
    monkeypatch.setattr(dynamic_guide, "read_and_build_lineup", lambda *_: guide)
    monkeypatch.setattr(runner, "_observe", lambda: frame)
    assert runner._apply_inmatch_guide(frame) is frame
    policy = runner.autonomous_strategy
    assert policy.guide is guide and policy.cores == guide.lineup.cores
    assert not runner.frame_options.anonymous_slots and not runner.anonymous_slots
    assert not runner.same_star_equipped_names and not runner.three_star_spare_only
    runner._set_strategy_for_mode("normal", confirmed=True)
    assert runner.autonomous_strategy is policy
    team = replace(board(), stage=frame.stage, lineup=guide.lineup)
    assert policy.decide_prep(cw.PrepSnapshot(team, has_uncollected_rewards=True)) == cw.CollectRewardsAction()
    assert isinstance(policy.decide_prep(cw.PrepSnapshot(board())), cw.BlockPrepAction)
    runner._reset_match_state()
    assert runner.autonomous_strategy.strategy_id == key
    assert runner.frame_options == options and runner.lineup != guide.lineup


@pytest.mark.parametrize("fault", ["error", "partial", "origin", "duplicate", "missing_core", "page", "node"])
def test_guide_failure_stops_before_any_strategy_decision(monkeypatch, fault):
    import dynamic_guide
    runner = _lineup_runner(registry.DEFAULT_STRATEGY)
    data = _guide_input()
    guide = data.lineup
    frame = SimpleNamespace(stage="1-1", page=cw.Page.BOARD)
    read = Mock(return_value={
        "partial": replace(data, complete=False), "origin": replace(data, source="未确认"),
        "duplicate": replace(data, lineup=replace(guide, back=("花火", "白露"))),
        "missing_core": replace(data, lineup=replace(guide, cores=("瓦尔特",))),
    }.get(fault, data))
    if fault == "error":
        read.side_effect = OSError("攻略详情读取超时")
    runner._inmatch_guide_pending = True
    monkeypatch.setattr(dynamic_guide, "read_and_build_lineup", read)
    runner._observe = lambda: SimpleNamespace(stage="1-2" if fault == "node" else frame.stage,
                                             page=cw.Page.SHOP if fault == "page" else frame.page)
    runner._park_pointer = runner._check_opening_affixes = Mock()
    runner._settle_board = lambda f: f
    runner._read_board = runner.autonomous_strategy.decide_prep = Mock(side_effect=AssertionError("不得继续备战"))
    with pytest.raises(_workflow.CurrencyWarsUnavailable, match="攻略"):
        runner._run_autonomous_prepare(frame)
    read.assert_called_once()
    runner._read_board.assert_not_called()


def test_guide_parser_rejects_unread_members_or_core():
    import dynamic_guide
    for front, back, cores in ((["流萤"], ["寒鸦"], ["流萤"]), (["流萤", "花火"], ["白露", "寒鸦"], [])):
        with pytest.raises(_workflow.CurrencyWarsTerminalError, match="不完整|核心"):
            dynamic_guide._parse_guide([], front, back, {}, cores, (1920, 1080))


def test_default_authorizes_only_first_confirmed_free_refresh_at_opening():
    policy = _lineup_runner(registry.DEFAULT_STRATEGY).autonomous_strategy
    team = replace(board(cw.Slot("front", 0, (740, 400), False), cw.Slot("bench", 0, (740, 910), False)),
                   stage="1-1", used=0)
    opening = cw.PrepSnapshot(team, advance_text="出战")
    assert policy.decide_prep(opening) == cw.OpenShopAction()
    assert policy.decide_prep(opening).opening_blocked
    state = cw.ShopSnapshot(team, 0, (), free_refresh_visible=True)
    assert policy.decide_shop(state) == cw.RefreshShopAction()
    for change in (dict(refresh_price=None), dict(refresh_price=1), dict(free_refresh_visible=False),
                   dict(refreshes_used=1), dict(unavailable_columns={1}), dict(board=replace(team, stage="1-2"))):
        assert policy.decide_shop(replace(state, **change)) == cw.CloseShopAction()
    policy.reset_match()
    assert policy.decide_prep(opening) == cw.OpenShopAction()


def test_default_exp_requires_affordable_level_and_deployable_successor():
    policy = _lineup_runner(registry.DEFAULT_STRATEGY).autonomous_strategy
    main = cw.Slot("front", 0, (740, 400), True, cw.Unit("前台", True, False, 1, equipment=0))
    reserve = cw.Slot("bench", 0, (740, 910), True, cw.Unit("候补", False, True, 1, equipment=0))
    team = replace(board(main, reserve, cw.Slot("back", 0, (740, 670), False)), capacity=1, exp=(0, 8))
    state = cw.PrepSnapshot(team, experience_cost=4)
    assert policy.decide_prep(state) == cw.BuyExpAction(2, quoted_price=4, budget=8)
    overflow = cw.OverflowSnapshot(team.stage, team, experience_cost=4)
    assert policy.decide_overflow(overflow) == cw.OverflowBuyExpAction(2, quoted_price=4, budget=8)
    for change in (dict(gold=7), dict(exp=None), dict(slots=(main, reserve)), dict(level=10)):
        assert policy.decide_prep(replace(state, board=replace(team, **change))) == cw.AdvanceBoardAction()
    assert isinstance(policy.decide_overflow(replace(overflow, experience_cost=None)), cw.OverflowAbortAction)


def test_default_and_guide_use_separate_dialog_preferences():
    from tasks.weekly.currency_wars_strategies._guide_strategy import GuideStrategy
    default = _lineup_runner(registry.DEFAULT_STRATEGY).autonomous_strategy
    guide = GuideStrategy(_guide_input())
    supply = cw.DialogSnapshot(cw.Page.CHOICE, "补给阶段", "1-1", cards=(
        cw.DialogCard(0, "瓦尔特", supply_front=True), cw.DialogCard(1, "流萤")))
    assert default.decide_dialog(supply) == cw.SelectDialogIndicesAction((0,))
    assert guide.decide_dialog(supply) == cw.SelectDialogIndicesAction((1,))
    for title, options in (("星徽秘典", ("反击星徽", "连击星徽")), ("投资策略", ("大裁员", "晋升名额"))):
        cards = tuple(cw.DialogCard(i, text) for i, text in enumerate(options))
        assert default.decide_dialog(replace(supply, title=title, cards=cards)).indices == (1,)


def _anonymous_team(runner):
    main = cw.Slot("front", 0, (700, 410), True, cw.Unit("前台", True, False, 1, equipment=0, cost=4))
    spare = cw.Slot("bench", 0, (700, 910), True, cw.Unit("候补", True, False, 1, equipment=0, cost=2))
    mark = np.random.default_rng(12).integers(0, 255, (61, 60, 3), dtype=np.uint8)
    initial = SimpleNamespace(
        page=cw.Page.BOARD, stage="1-3", capacity=(1, 1), slot_occupied=lambda _: True,
        fixed_partner=lambda _: False, locked_bench_slots=set(), black_hole_slots=set(),
        slot_mark=lambda _: mark, slot_portrait_matches=lambda p, m: np.array_equal(m, mark),
        deployed_copy=lambda *_: main, card_stars=lambda s, **kw: s.unit.stars,
        card_cost=lambda s: s.unit.cost, card_equipment=lambda s: s.unit.equipment,
        inventory_equipment=lambda: ((POINTS[0], "火力风暴潮"),))
    team = replace(board(main, spare), capacity=1)
    return initial, runner._visual_cards.observe(initial, team, bench_only=False)


@pytest.mark.parametrize("changed", [
    dict(stage="1-4"), dict(slot_occupied=lambda p: False), dict(card_stars=lambda *a, **kw: 2),
    dict(card_cost=lambda s: 3), dict(card_equipment=lambda s: 1), dict(deployed_copy=lambda *_: None),
    dict(slot_portrait_matches=lambda *a: False), dict(locked_bench_slots={(700, 910)})])
def test_default_anonymous_sale_rechecks_original_slot_and_copy(changed):
    runner = _lineup_runner(registry.DEFAULT_STRATEGY)
    before, team = _anonymous_team(runner)
    action = runner.autonomous_strategy.decide_prep(cw.PrepSnapshot(team))
    assert isinstance(action, cw.SellUnitAction) and not action.identified
    assert action.anonymous.deployed_copy == team.field[0].point
    runner._open_detail = Mock()
    altered = SimpleNamespace(**(vars(before) | changed))
    with pytest.raises(CurrencyWarsActionUnready, match="取消出售"):
        runner._sell_reserve(altered, action.slot, anonymous=action.anonymous, board=team)
    runner._open_detail.assert_not_called()


def test_default_anonymous_evidence_never_authorizes_special_or_equipped_sales():
    runner = _lineup_runner(registry.DEFAULT_STRATEGY)
    initial, team = _anonymous_team(runner)
    spare = team.slots[1]
    assert runner._anonymous_reserve(team, spare)
    for change in ({"equipment": 1}, {"equipment": None}, {"has_halo": True}, {"name": "白厄"}, {"name": cw.CORE}):
        altered = replace(spare, unit=replace(spare.unit, **change))
        assert not runner._anonymous_reserve(replace(team, slots=(team.field[0], altered)), altered)
    for change in (dict(zone="front"), dict(point=(1, 1)), dict(index=1), dict(occupied=False),
                   dict(copies_checked=False), dict(portrait_matches=False)):
        altered = replace(spare, evidence=replace(spare.evidence, **change))
        assert not runner._anonymous_reserve(replace(team, slots=(team.field[0], altered)), altered)
    for extra in (dict(allow_equipped=True), dict(identified=True), dict(as_three_star_spare=True),
                  dict(minimum_price=1), dict(sale_action=cw.SellUnitAction(spare))):
        with pytest.raises(_workflow.CurrencyWarsUnavailable, match="匿名"):
            runner._sell_reserve(initial, spare, board=team, anonymous=spare.evidence, **extra)


def test_default_anonymous_recommendation_opens_once_without_reading_names():
    runner = _lineup_runner(registry.DEFAULT_STRATEGY)
    original, team = _anonymous_team(runner)
    team = replace(team, slots=team.field)
    slot, = team.field
    request = runner.autonomous_strategy.decide_prep(
        cw.PrepSnapshot(team, inventory_layout=original.inventory_equipment()))
    button = ui.Label("穿戴", (1030, 710))
    menu = SimpleNamespace(
        page=cw.Page.EQUIPMENT, stage=team.stage, equipment_actions=lambda: (button,),
        slot_mark=original.slot_mark, slot_portrait_matches=original.slot_portrait_matches,
        equipped_names=lambda: (), equipment_refused=lambda: False, equipment_full=lambda: False,
        equipment_option=lambda b: cw.Equipment("火力风暴潮", cell=(1010, 656)))

    def open_menu(f, target, *, ready):
        assert target == slot and ready(f)
        return menu

    def execute(frame, locate, send, after, *args, **kw):
        assert locate(frame) == (button.point,)
        for change in (dict(slot_portrait_matches=lambda *a: False),
                       dict(equipment_option=lambda b: cw.Equipment("轮滑鞋", cell=(1010, 656)))):
            assert locate(SimpleNamespace(**(vars(menu) | change))) is None
        send(frame, button.point, mark_sent=lambda timestamp: None)
        result = SimpleNamespace(**vars(frame))
        result.equipped_names = lambda: ("火力风暴潮",)
        result.equipment_changed = lambda before: before is frame
        assert after(result)
        return result

    runner._open_equipment = Mock(side_effect=open_menu)
    runner._return_from_equipment = lambda f: original
    runner._action = execute
    runner._tap = Mock(side_effect=lambda f, p, mark_sent: mark_sent(5.0))
    runner.autonomous_strategy.record_recommendation = Mock()
    assert runner._execute_autonomous_prep(original, team, request) is original
    runner._open_equipment.assert_called_once()
    runner._tap.assert_called_once()
    assert runner.autonomous_strategy.record_recommendation.call_args.args[0].result == "已穿戴"


@pytest.mark.parametrize("fault", ["ambiguous", "no_return", "ready"])
def test_guide_navigation_requires_resolved_avatars_and_confirmed_return(monkeypatch, fault):
    import dynamic_guide
    image = Image.new("RGB", (1920, 1080))
    monkeypatch.setattr(dynamic_guide, "_read_detail", lambda *_: ([("【推荐攻略】", None)], image))
    controls = SimpleNamespace(read_image=Mock(return_value=image))
    details = {"back_2": [{"cn": "白露", "score": 12, "unresolved": True}]} if fault == "ambiguous" else {}
    match = Mock(return_value=(["流萤", "花火"], ["白露", "寒鸦"], details, ["流萤"]))
    back = Mock(return_value=fault != "no_return")
    monkeypatch.setattr(dynamic_guide, "_match_avatars", match)
    monkeypatch.setattr(dynamic_guide, "_back_to_battle", back)
    monkeypatch.setattr(dynamic_guide, "time", SimpleNamespace(sleep=Mock()))
    if fault == "ready":
        assert dynamic_guide.read_and_build_lineup(controls, Mock()).confirmed
    else:
        with pytest.raises(_workflow.CurrencyWarsTerminalError, match="不完整|返回备战"):
            dynamic_guide.read_and_build_lineup(controls, Mock())
    assert match.call_count == (4 if fault == "ambiguous" else 1)
    assert back.call_count == int(fault != "ambiguous")


def test_default_halo_rechecks_front_capacity_and_refresh_budget():
    runner = _lineup_runner(registry.DEFAULT_STRATEGY)
    _, team = _anonymous_team(runner)
    target, = team.field
    policy = runner.autonomous_strategy
    state = cw.HaloTargetSnapshot(team.stage, team, (target,), target_first=True)
    assert policy.decide_halo_target(state).slot == target
    assert policy.decide_halo_target(replace(state, assigned_points={target.point})) is None
    assert policy.decide_halo_target(replace(state, unknown_assignment_points={target.point})) is None
    giant = cw.HaloOptionCard(0, "高傲巨人", "占用2人口，提升暴击", uses_extra_capacity=True, difficulty=0)
    options = cw.HaloSnapshot(team.stage, team, 7, target, 2, 1, (giant,), can_skip=True,
                              target_first=True, target_verified=True, target_assigned=False)
    assert policy.decide_halo_option(options) == cw.RefreshHaloAction(0)
    for changes in (dict(gold=6), dict(attempt_round=2), dict(refresh_price=None), dict(refresh_remaining=0),
                    dict(target_verified=False), dict(target_assigned=True)):
        assert policy.decide_halo_option(replace(options, **changes)) == cw.SkipHaloAction()
    ordinary = cw.HaloOptionCard(1, "正常增益", "提升暴击", difficulty=0)
    assert policy.decide_halo_option(replace(options, options=(giant, ordinary))) == cw.SelectHaloOptionAction(1, target)


def test_default_replacement_binds_both_cards_and_requires_copy_comparison():
    runner = _lineup_runner(registry.DEFAULT_STRATEGY)
    frame, team = _anonymous_team(runner)
    weak, reserve = team.slots
    empty = cw.Slot("bench", 1, (830, 910), False)
    reserve = replace(reserve, unit=replace(reserve.unit, stars=2))
    team = runner._visual_cards.observe(frame, replace(team, slots=(weak, reserve, empty)), bench_only=False)
    weak, reserve, empty = team.slots
    policy = runner.autonomous_strategy
    action = policy.decide_prep(cw.PrepSnapshot(team))
    assert action.hold_step and (action.source, action.target) == (weak, empty)
    assert action.remaining == ((reserve, replace(weak, unit=None, occupied=False, evidence=None)),)
    with pytest.raises(CurrencyWarsActionUnready, match="本次授权"):
        runner._move(frame, team, weak, empty, action=replace(action, source=reserve))
    for changed in (dict(deployed_copy=lambda *_: None), dict(card_cost=lambda _: 9),
                    dict(slot_portrait_matches=lambda *_: False)):
        current = SimpleNamespace(**(vars(frame) | changed))
        with pytest.raises(CurrencyWarsActionUnready, match="匿名替换"):
            runner._move(current, team, weak, empty, action=action)
    runner._visual_cards = type(runner._visual_cards)()
    with pytest.raises(CurrencyWarsActionUnready, match="匿名替换"):
        runner._move(frame, team, weak, empty, action=action)


def test_enabled_guide_reads_once_at_opening_and_resettles_under_guide_options(monkeypatch):
    import dynamic_guide
    runner = _lineup_runner(registry.DEFAULT_STRATEGY)
    monkeypatch.setenv("M7A_INMATCH_GUIDE", "0")
    assert not runner._inmatch_guide_enabled()
    monkeypatch.setenv("M7A_INMATCH_GUIDE", "1")
    runner._inmatch_guide_pending = runner._inmatch_guide_enabled()
    original = SimpleNamespace(stage="1-1", page=cw.Page.BOARD)
    after = SimpleNamespace(stage="1-1", page=cw.Page.CHOICE)
    read = Mock(return_value=_guide_input())
    monkeypatch.setattr(dynamic_guide, "read_and_build_lineup", read)
    runner._observe = lambda: original
    runner._park_pointer = runner._check_opening_affixes = Mock()
    settled = []

    def settle(f):
        settled.append((runner.autonomous_strategy.strategy_id, runner.frame_options.anonymous_slots))
        return f if len(settled) == 1 else after

    runner._settle_board = settle
    assert runner._run_autonomous_prepare(original) is after
    assert settled == [("default", True), ("inmatch_guide", False)]
    assert runner.verify_opening_cards and not runner._inmatch_guide_pending
    read.assert_called_once()


def test_default_free_refresh_is_revoked_before_input_when_quote_changes():
    runner = _lineup_runner(registry.DEFAULT_STRATEGY)
    frame = SimpleNamespace(page=cw.Page.SHOP, stage="1-1", gold=6, shop_refresh_price=0,
                            shop_auto_refreshing=False, shop_catalog_changed=lambda _: False,
                            find=lambda *a, **kw: ui.Label("免费刷新", (810, 880)))

    def verify(before, locate, *args, **kwargs):
        assert locate(before) == (810, 880)
        for price in (None, 1, 2):
            with pytest.raises(CurrencyWarsActionUnready, match="取消本次刷新"):
                locate(SimpleNamespace(**(vars(frame) | dict(shop_refresh_price=price))))
        raise CurrencyWarsActionUnready("刷新报价变化")

    runner._click_to = Mock(side_effect=verify)
    for price, used in ((None, 0), (1, 0), (0, 1)):
        with pytest.raises(CurrencyWarsActionUnready):
            runner._refresh_shop(frame, price, used, frame.stage)
    runner._click_to.assert_not_called()
    with pytest.raises(CurrencyWarsActionUnready, match="刷新报价变化"):
        runner._refresh_shop(frame, 0, 0, frame.stage)
    runner._click_to.assert_called_once()
    assert not runner.stage_refreshes
