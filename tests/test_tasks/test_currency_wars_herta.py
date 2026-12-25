import ast
import hashlib
import json
from collections import Counter
from contextlib import nullcontext
from dataclasses import fields, replace
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from tasks.weekly.currency_wars_strategies import _workflow as runtime
from tasks.weekly.currency_wars_strategies._facts import halo_capacity_available, node_result
from tasks.weekly import currency_wars_driver as cw
from tasks.weekly import currency_wars_s2_card_catalog as s2_catalog
from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_io import CurrencyWarsActionUnready
from tasks.weekly.currency_wars_strategies._workflow import CurrencyWarsPageBlocked
from tasks.weekly.currency_wars_catalog import load_strategy

HIGH_HERTA = "s2_herta_high"
herta = load_strategy(HIGH_HERTA)
CurrencyWars = herta.RUNNER


@pytest.fixture
def policy():
    return herta.HertaAutonomousStrategy()


@pytest.fixture
def decision_logs(monkeypatch):
    lines = SimpleNamespace(info=[], debug=[], warning=[])
    for level in ("info", "debug", "warning"):
        monkeypatch.setattr(runtime.log, level, getattr(lines, level).append)
    return lines


def trace_text(policy):
    trace = policy.consume_decision_trace()
    assert isinstance(trace, cw.DecisionTrace)
    assert trace.info and trace.debug
    assert policy.consume_decision_trace() is None
    return "\n".join(trace.info), "\n".join(trace.debug)


def slot(zone, index, name="", *, front=None, back=None, stars=1, equipment=0, output=False, halo=False):
    point = (({"front": 550, "back": 600, "bench": 300}[zone]) + index * 125,
             {"front": 400, "back": 575, "bench": 725}[zone])
    if name:
        assert isinstance(front, bool) and isinstance(back, bool), name
    unit = cw.Unit(name, front, back, stars, output, equipment, halo) if name else None
    return cw.Slot(zone, index, point, bool(unit), unit)


def board(*slots, stage="2-2", gold=24, hp=95, level=8, capacity=8, exp=(0, 4), final_node="3-7"):
    return cw.Board(stage, gold, hp, sum(s.occupied and s.zone != "bench" for s in slots),
                    capacity, level, exp, slots, final_node=final_node)


def opening_team(*, stage="1-2", mode="normal", level=6, capacity=6):
    return board(
        slot("front", 0, "大黑塔", front=True, back=False, stars=2, output=True),
        slot("front", 1, "花火", front=True, back=True),
        slot("front", 2, "星期日", front=True, back=True),
        slot("front", 3, "刻律德菈", front=False, back=True),
        slot("back", 0, "瓦尔特", front=True, back=True),
        slot("back", 1, "白露", front=False, back=True),
        *(slot("back", i) for i in range(2, 5)),
        *(slot("bench", i) for i in range(4)),
        stage=stage, level=level, capacity=capacity, final_node="3-5" if mode == "overclock" else "3-7",
    )


def eight_targets(*, missing="", **kwargs):
    names = ("大黑塔", "花火", "知更鸟", "星期日", "刻律德菈", "白露", "寒鸦", "千冶·刃")
    bench = tuple(slot("bench", i, name, front=True, back=True) for i, name in enumerate(names) if name != missing)
    return board(*bench, slot("bench", len(names)), slot("bench", len(names) + 1), **kwargs)


def finalized_board(*, snow=False, level=8, **kwargs):
    front = ("大黑塔", "花火", ("雪衣" if snow else "缇宝") if level >= 9 else "星期日", "知更鸟")
    back = ("刻律德菈", "白露", "寒鸦", "千冶·刃") if level == 8 else (
        "刻律德菈", "白露", "寒鸦", "千冶·刃", *(("缇宝",) if level == 10 else ()), "星期日")
    return board(
        *(slot("front", i, name, front=name not in {"缇宝", "刻律德菈"}, back=name in {"缇宝", "刻律德菈"},
               stars=2 if name == "大黑塔" else 1)
          for i, name in enumerate(front)),
        *(slot("back", i, name, front=name == "星期日", back=True) for i, name in enumerate(back)),
        *(slot("back", i) for i in range(len(back), 6)),
        slot("bench", 0), slot("bench", 1),
        level=level, capacity=level, **kwargs,
    )


def offer(name, price, column=0, *, front, back, stars=1):
    return cw.Offer(name, price, (400 + column * 220, 496), column, front, back, stars)


def prep(b, **kwargs):
    if kwargs.get("disassembly_tool_ready"):
        kwargs.setdefault("wrench_charges", 2)
        kwargs.setdefault("wrench_point", (1700, 160))
    return cw.PrepSnapshot(b, experience_cost=kwargs.pop("experience_cost", 4),
                           advance_text=kwargs.pop("advance_text", "出战"), **kwargs)


def dialog(title, *cards, page=cw.Page.CHOICE, **kwargs):
    return cw.DialogSnapshot(page, title, kwargs.pop("stage", "2-2"), cards=cards, **kwargs)


# 策略入口与 S2 界面识别

def test_herta_strategy_keeps_pure_driver_boundary():
    path = Path(herta.__file__)
    source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported = {n.module for n in ast.walk(source) if isinstance(n, ast.ImportFrom)}
    imported |= {alias.name for n in ast.walk(source) if isinstance(n, ast.Import) for alias in n.names}
    assert "tasks.weekly.currency_wars_driver" in imported
    assert imported - {
        "tasks.weekly.currency_wars_driver",
        "tasks.weekly.currency_wars_s2_card_catalog",
        "tasks.weekly.currency_wars_strategies._facts",
        "tasks.weekly.currency_wars_strategies._autonomous",
        "tasks.weekly.currency_wars_strategies._scored_choices",
        "tasks.weekly.currency_wars_strategies._s2_policy",
    } <= sys.stdlib_module_names
    runner = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "HertaRunner")
    assert all(isinstance(node, (ast.Assign, ast.Expr)) for node in runner.body)
    assert not any(isinstance(n, ast.Attribute) and n.attr in {
        "_observe", "_tap", "_drag", "_click_to", "_wait", "read_local", "_read_board", "slot_occupied",
    } for n in ast.walk(source))
    assert load_strategy(HIGH_HERTA).AUTONOMOUS_STRATEGY().cores == ("大黑塔",)


def test_shared_scoring_does_not_import_a_strategy_or_executor():
    from tasks.weekly.currency_wars_strategies import _scored_choices

    path = Path(_scored_choices.__file__)
    source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports = {n.module for n in ast.walk(source) if isinstance(n, ast.ImportFrom)}
    imports.update(alias.name for n in ast.walk(source) if isinstance(n, ast.Import) for alias in n.names)
    assert {name for name in imports if name.split(".")[0] not in sys.stdlib_module_names} <= {
        "tasks.weekly.currency_wars_driver",
        "tasks.weekly.currency_wars_s2_card_catalog",
        "tasks.weekly.currency_wars_strategies._facts",
    }


def test_phase2_herta_capture_uses_strict_card_cost_and_no_extra_reads(monkeypatch):
    task = CurrencyWars()
    image = Image.new("RGB", (960, 540))
    labels = (([(400, 130)], ("（标题）", 1)), ([(20, 10)], ("[1.2]", .9)))
    observation = SimpleNamespace(image=image, labels=labels)
    calls = []
    original = ui.Frame.from_ocr

    def capture(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    def unexpected(*args, **kwargs):
        pytest.fail("建帧请求了额外的局部读图")

    reads = []
    monkeypatch.setattr(runtime.io.CurrencyWarsIO, "read_screen", lambda: reads.append(1) or observation)
    monkeypatch.setattr(runtime.io.CurrencyWarsIO, "read_region_text", unexpected)
    monkeypatch.setattr(ui.Frame, "crop", unexpected)
    monkeypatch.setattr(ui.Frame, "from_ocr", capture)
    monkeypatch.setattr(task, "_run_log", SimpleNamespace(capture=lambda _: None, timing={"帧": 2}))
    assert task.frame_options == ui.FrameOptions(strict_card_cost=True)
    frame = task._capture()
    assert reads == [1] and calls == [((image, labels), {"options": task.frame_options})]
    assert frame.review_names and not frame.options.local_shop_names
    assert frame.strict_card_cost
    assert frame.labels[0].text == "(标题)" and frame.number(ui.WHOLE, 99, badge=True) == 12
    task.frame_options = ui.FrameOptions(preserve_fullwidth_parentheses=True)
    other = task._capture()
    assert reads == [1, 1] and calls[-1] == ((image, labels), {"options": task.frame_options})
    assert other.labels[0].text == "（标题）" and other.number(ui.WHOLE, 99, badge=True) == 12
    assert not other.strict_card_cost
    assert frame.strict_card_cost and CurrencyWars.frame_options == ui.FrameOptions(strict_card_cost=True)


def test_name_review_and_catalog_halos_are_independent(monkeypatch):
    task = CurrencyWars()
    monkeypatch.setattr(runtime.io, "auto", SimpleNamespace(
        take_screenshot=lambda: True, perform_ocr=lambda **_: None, screenshot=Image.new("RGB", (1920, 1080)),
        ocr_result=(),
    ))
    task.catalog_halos = False
    assert task._capture().review_names
    task.review_names, task.catalog_halos = False, True
    assert not task._capture().review_names


@pytest.mark.parametrize("spec", ["March7th Assistant.spec", "March7th Launcher.spec"])
def test_herta_packaged_runner_is_included_with_the_public_workflow(spec):
    # 外置策略源码不会经过 PyInstaller 静态扫描，执行器和共享评分模块均须显式打包。
    path = Path(__file__).resolve().parents[2] / spec
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hidden = next(ast.literal_eval(arg.value) for node in ast.walk(tree)
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Analysis"
                  for arg in node.keywords if arg.arg == "hiddenimports")
    assert herta.AutonomousRunner.__module__ in hidden
    assert herta.decide_investment.__module__ in hidden
    assert runtime.__name__ in hidden


@pytest.mark.parametrize("key, expected", [
    (HIGH_HERTA, True), ("s2_firefly_hanya", True), ("default", False), ("s2_anaxa_a820", False),
    ("s2_anaxa_high", False), ("s2_serval_hanya", False),
])
def test_opening_review_uses_registration_and_not_core_name(key, expected, monkeypatch):
    task = load_strategy(key).RUNNER()
    task.configured_strategy = key
    task._set_strategy_for_mode("normal")
    if task.lineup:
        task.lineup = replace(task.lineup, cores=("流萤",) if not expected else ("青雀",))
    frame = SimpleNamespace(page=cw.Page.BOARD)
    monkeypatch.setattr(task, "_wait", lambda *_: frame)
    monkeypatch.setattr(task, "_settle_opening_cards", lambda _: "reviewed")
    assert (runtime.StrategyRunner._settle_board(task, frame) == "reviewed") is expected


@pytest.mark.parametrize("core, expected", [("流萤", True), ("大黑塔", False)])
def test_inmatch_guide_keeps_legacy_opening_behavior(monkeypatch, core, expected):
    task = CurrencyWars()
    task.lineup = cw.Lineup((core,), (), (), (), frozenset())
    frame = SimpleNamespace(page=cw.Page.BOARD)
    monkeypatch.setattr(task, "_wait", lambda *_: frame)
    monkeypatch.setattr(task, "_settle_opening_cards", lambda _: "reviewed")
    assert (task._settle_board(frame) == "reviewed") is expected


def test_only_explicit_milestones_and_tracked_employees_enter_summary(monkeypatch):
    task = SimCurrencyWars("normal")
    traces = iter((
        cw.DecisionTrace(("1-9 [测试] 开局过渡 -> 阵容成型",), stage="1-9"),
        cw.DecisionTrace(("显示文案可以变化",), stage="2-1", milestones=("阵容成型",)),
    ))
    monkeypatch.setattr(task.autonomous_strategy, "consume_decision_trace", lambda: next(traces))
    task._emit_autonomous_trace()
    assert not task._run_log.milestones
    task._emit_autonomous_trace()
    assert task._run_log.milestones == {"阵容成型": "2-1"}
    journal = runtime.RunLog(("青雀",))
    journal.board(board(slot("front", 0, "大黑塔", front=True, back=False),
                        slot("front", 1, "青雀", front=True, back=False)), {})
    assert any("青雀" in key for key in journal.milestones)
    assert all("大黑塔" not in key for key in journal.milestones)


def test_cached_shop_star_evidence_requires_current_batch_and_is_private_to_run():
    task = SimCurrencyWars("normal")
    other = SimCurrencyWars("normal")
    task.star_review.confirmed = True
    b = finalized_board(stage="2-7")
    current = catalog(b, offer("大黑塔", 2, front=True, back=False), refreshes=2)
    for stale in (replace(current, refreshes=1), replace(current, stage="2-6")):
        state = task._review_offer_stars(prep(b, cached_shop=stale, refreshes_used=2))
        assert not state.star_conflict and not state.offer_contradicts_stars and task.star_review.confirmed
    state = task._review_offer_stars(prep(b, cached_shop=current, refreshes_used=2))
    assert state.star_conflict and state.offer_contradicts_stars and not task.star_review.confirmed
    assert not other.star_review.conflict and other.star_review.offer_stage is None
    task._reset_match_state()
    assert not task.star_review.conflict and task.star_review.offer_stage is None


@pytest.mark.parametrize("strategy_id, mode, has_lineup, a820", [
    (HIGH_HERTA, "normal", False, False), (HIGH_HERTA, "overclock", False, False),
    ("s2_anaxa_a820", "normal", True, True), ("s2_anaxa_a820", "overclock", True, False),
    ("default", "normal", False, False), ("s2_anaxa_high", "normal", True, False),
    ("s2_firefly_hanya", "normal", False, False), ("s2_serval_hanya", "normal", True, False),
])
def test_capture_sets_recognition_options_from_the_active_mode(strategy_id, mode, has_lineup, a820, monkeypatch):
    task = CurrencyWars()
    task.configured_strategy = strategy_id
    selected = task._set_strategy_for_mode(mode)
    monkeypatch.setattr(runtime.io, "auto", SimpleNamespace(
        take_screenshot=lambda: True, perform_ocr=lambda **_: None, screenshot=Image.new("RGB", (1920, 1080)),
        ocr_result=(),
    ))
    frame = task._capture()
    assert type(frame) is ui.Frame and bool(frame.options.local_shop_names) is a820
    assert selected == strategy_id
    assert (task.lineup is not None) is has_lineup
    assert task.autonomous_strategy.strategy_id == strategy_id


def test_s2_ui_detects_craft_collapsed_board_inventory_and_supply_alias(monkeypatch):
    image = Image.new("RGB", (1920, 1080))
    right = tuple((1844, 248 + 77 * i) for i in range(6))
    icon = Image.fromarray(cv2.resize(ui.equipment_art()["永动机"][1], (48, 48)))
    for x, y in (*right, (1767, 248)):
        image.paste(icon, (x - 24, y - 24))
    frame = ui.Frame(image, (ui.Label("干冶·刃", (450, 566)),))
    frame.__dict__.update(stage="2-2", inventory_craft_buttons=((800, 850), (1100, 850)))
    frame.labels += (ui.Label("备战阶段", (286, 72)),)
    assert frame.page == cw.Page.INVENTORY_CRAFT
    collapsed = ui.Frame(image, ())
    collapsed.__dict__["collapsed_preparation"] = ui.Label("展开", (960, 720))
    assert collapsed.page == cw.Page.PREP_COLLAPSED

    monkeypatch.setattr(frame, "inventory_items", lambda: right)
    monkeypatch.setattr(frame, "_inventory_cell", lambda x, y: (x, y) == (1767, 248))
    assert frame.inventory_equipment() == tuple((point, "永动机") for point in (*right, (1767, 248)))
    assert frame.supply_cards((450,))[0][0].text == "千冶·刃"
    assert frame.equipment_icon(1844, 248) == "永动机"


def test_s2_ui_does_not_inherit_a820_exclusive_recognition(monkeypatch):
    def center(area):
        return ((area[0] + area[2]) // 2, (area[1] + area[3]) // 2)

    image = Image.new("RGB", (1920, 1080))
    for options in (ui.FrameOptions(), load_strategy("s2_anaxa_a820").MODE_FRAME_OPTIONS["normal"]):
        fortune = ui.Frame(image, (
            ui.Label(ui.FORTUNE_REWARD, center(ui.EQUIPMENT_REWARD_TITLE)),
            ui.Label("请选择1个", center(ui.ITEM_SELECTION)),
        ))
        fortune.options = options
        assert fortune.choice == ui.FORTUNE_REWARD

        investment = ui.Frame(image, ())
        investment.options = options
        investment.__dict__["choice"] = "投资策略"
        title = ui.Label("本金充裕+", (450, 390))
        monkeypatch.setattr(investment, "investment_card_texts", lambda _: (title,))
        assert investment.investment_card_title(0) is None

        shop = ui.Frame(image, (ui.Label("??", (440, 306)),))
        shop.options = options
        monkeypatch.setattr(shop, "shop_slot_empty", lambda col: col != 0)
        monkeypatch.setattr(shop, "read_local", lambda _, recognition_only=False, **kw: "2" if recognition_only else "花火")
        assert tuple(offer.name for offer in shop.offers) == ("花火",)


def test_s2_recipe_table_covers_all_standard_ingredient_pairs():
    assert len(cw.S2_RECIPES) == 36
    assert len({frozenset(parts) for parts in cw.S2_RECIPES}) == 36
    assert all(set(parts) <= cw.BASIC for parts in cw.S2_RECIPES)


def test_s2_equipment_option_uses_extended_recipe_lookup(monkeypatch):
    def equipment_name(mark, *, extended=False):
        return "光能电池" if mark.shape[:2] == (22, 22) else None

    monkeypatch.setattr(ui, "equipment_name", equipment_name)
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), ())
    button = ui.Label("合成", (1030, 710))
    assert frame.equipment_option(button).name == "永动机"


def test_dream_recipe_is_visible_to_both_paths_without_granting_herta_a_craft(monkeypatch):
    monkeypatch.setattr(ui, "equipment_name", lambda area, **_: {
        (1058, 626, 1080, 648): cw.RED_DIAMOND,
        (1058, 663, 1080, 685): "生命之花",
    }.get(area))
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), ())
    monkeypatch.setattr(frame, "equipment_icon", lambda x, y: None)
    monkeypatch.setattr(frame, "_visible_privileged_equipment", lambda x, y: None)
    monkeypatch.setattr(frame, "crop", lambda area: area)
    button = ui.Label("合成", (1030, 710))
    # H03 旧普通路径缺少这条配方。统一识别后，授权仍由大黑塔原目标决定。
    assert frame.equipment_option(button).name == cw.DREAM_EMBLEM
    assert cw.DREAM_EMBLEM not in herta.EMBLEM_INGREDIENTS
    frame.options = load_strategy("s2_anaxa_a820").MODE_FRAME_OPTIONS["normal"]
    assert frame.equipment_option(button).name == cw.DREAM_EMBLEM


@pytest.mark.parametrize("scale", (64, 68, 72))
@pytest.mark.parametrize("name", ("碎星斩舰刀", "闪光手榴弹", "很硬的甲"))
def test_s2_crafted_products_are_recognized_in_scaled_inventory_and_detail_crops(scale, name):
    icon = cv2.resize(ui.inventory_art()[name], (scale, scale), interpolation=cv2.INTER_AREA)
    start = (scale - 48) // 2
    assert ui.equipment_name(icon[start:start + 48, start:start + 48], extended=True) == name
    image = Image.new("RGB", (1920, 1080))
    image.paste(Image.fromarray(icon), (1646 + 2 - scale // 2, 817 - scale // 2))
    frame = ui.Frame(image, ())
    assert frame.equipped_names() == (name,)


@pytest.mark.parametrize("full, local, expected", [
    (None, "8", 8), ("8", None, 8), ("3", "8", None), (None, None, None), (None, "0", None),
    (None, "7", 7), (None, "6", 6), (None, "5", 5), (None, "4", 4), (None, "3", 3),
])
def test_live_staff_projector_reads_the_independent_badge_without_furnace_digits(monkeypatch, full, local, expected):
    image = Image.new("RGB", (1920, 1080))
    image.paste(Image.fromarray(ui.template("screen/currency_wars/s2_live_staff_projector.png")), (1749, 141))
    draw = ImageDraw.Draw(image)
    draw.ellipse((1726, 121, 1750, 145), outline="gold", width=2)
    draw.rectangle((1792, 181, 1801, 196), fill="white")
    frame = ui.Frame(image, (ui.Label(full, (1797, 189)),) if full else ())
    frame.__dict__["page"] = cw.Page.BOARD
    monkeypatch.setattr(frame, "_toolbar_charges", lambda *_: pytest.fail("投影仪不能套用冶炼炉数字模板"))

    def recognize(area, *, recognition_only):
        assert recognition_only and area == (1789, 178, 1805, 200)
        return local

    monkeypatch.setattr(frame, "read_local", recognize)
    assert frame.employee_projectors == (("员工投影仪", 3, (1769, 162), expected),)
    assert frame.s2_consumables == (cw.Consumable("员工投影仪", (1769, 162), expected),)


def test_legacy_projector_reads_two_digits_and_rejects_partial_counts(monkeypatch):
    image = Image.new("RGB", (1920, 1080))
    draw = ImageDraw.Draw(image)
    draw.rectangle((1787, 181, 1791, 196), fill="white")
    draw.rectangle((1794, 181, 1803, 196), fill="white")
    for reading, expected in (("12", 12), ("2", None)):
        frame = ui.Frame(image, ())
        frame.__dict__.update(page=cw.Page.BOARD, employee_projectors=(),
                              consumable_positions={"员工投影仪": (1768, 156)})
        monkeypatch.setattr(frame, "_toolbar_charges", lambda *_: pytest.fail("不能回退到数字模板"))
        monkeypatch.setattr(frame, "read_local", lambda *a, **kw: reading)
        assert frame.s2_consumables == (cw.Consumable("员工投影仪", (1768, 156), expected),)


def test_s2_toolbar_combines_projector_counts_token_art_and_exact_privilege_ocr(monkeypatch):
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label(cw.PRIVILEGE_CARD, (1790, 150)),
        ui.Label("碎星斩舰刀·特权", (1820, 150)),
    ))
    intern, staff, perfect = cw.PROJECTORS
    frame.__dict__.update(page=cw.Page.BOARD, employee_projectors=((intern, 1, (1560, 151), 1),
                                                                  (staff, 3, (1610, 151), 2)),
                          good_fortune_tokens=((1710, 151),), consumable_positions={perfect: (1660, 151)})
    monkeypatch.setattr(frame, "_projector_charges", lambda point: 3 if point == (1660, 151) else None)
    assert {tool.name: tool.charges for tool in frame.s2_consumables} == {
        intern: 1, staff: 2, perfect: 3, cw.FORTUNE_TOKEN: None, cw.PRIVILEGE_CARD: 1,
    }
    frame.__dict__.pop("s2_consumables")
    frame.labels = (ui.Label(cw.PRIVILEGE_CARD, (1800, 250)),)
    assert all(tool.name != cw.PRIVILEGE_CARD for tool in frame.s2_consumables)
    assert frame.privilege_card_unlocated


def test_s2_privilege_choice_reads_the_base_name_and_preserves_the_suffix():
    name = "碎星斩舰刀·特权"
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label(cw.PRIVILEGE_CARD, (961, 43)),
        ui.Label(name, (906, 316)),
    ))
    assert frame.choice == cw.PRIVILEGE_CARD
    assert frame.s2_consumable_reward_cards() == (ui.Label(name, (906, 316)),)
    assert cw.basic_equipment_counts((name, "高周波电锯·特权", "永动机")) == {
        "折叠小刀": 3, "幸运星": 1, "光能电池": 2,
    }
    bag = ui.Frame(Image.new("RGB", (1920, 1080)), (ui.Label(name, (1835, 248)),))
    assert bag.equipment_icon(1844, 248) == name


def test_s2_fortune_reward_reads_standalone_template_and_detail_card_names():
    cards = ui.Label("永动机", (550, 316)), ui.Label("天基轨道炮", (960, 316))
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label(ui.FORTUNE_REWARD, (961, 43)), *cards,
        ui.Label("查看详情", (960, 380)),
    ))
    assert frame.choice == ui.FORTUNE_REWARD
    assert frame.s2_consumable_reward_cards() == cards


# 过渡阵容与开局部署

def shop(b, *offers, price=2, policy=None, runner=None, **kwargs):
    kwargs.setdefault("empty_columns", frozenset(range(5)).difference(o.column for o in offers))
    state = cw.ShopSnapshot(b, price, offers, **kwargs)
    if runner is not None:
        state = runner._review_offer_stars(state)
    return (policy or herta.HertaAutonomousStrategy()).decide_shop(state)


def catalog(b, *offers, price=2, refreshes=0):
    return cw.ShopCatalog(b.stage, offers, price, refreshes)


def exp_plan(times):
    return cw.BuyExpAction(times, quoted_price=4, budget=times * 4, allow_retry_once=True)


def after_shop(b, *, refreshes=0, **kwargs):
    return prep(b, cached_shop=catalog(b, refreshes=refreshes), refreshes_used=refreshes, **kwargs)


def deploy_to_stability(policy, b, *, mode="normal"):
    pending = ()
    for _ in range(24):
        action = runtime.next_deployment_move(b, pending) if pending else policy.decide_prep(
            prep(b, mode=mode, cached_shop=catalog(b), deferred_ops=frozenset({"商店", "经验"})))
        if isinstance(action, cw.SellUnitAction):
            assert not pending
            b = replace(b, slots=tuple(herta._empty(s) if s == action.slot else s for s in b.slots))
            continue
        if not isinstance(action, cw.MoveUnitAction):
            return b, action
        assert action.hold_step == bool(action.remaining)
        assert len(action.remaining) <= 1
        assert next(s for s in b.slots if s.point == action.target.point).occupied is False
        b = herta._after_move(b, action.source, action.target)
        pending = action.remaining
    pytest.fail("部署没有收敛")


@pytest.mark.parametrize("stage,final_node", (("1-3", "3-7"), ("1-7", "3-7"), ("1-5", "3-5")))
@pytest.mark.parametrize("name,cost,front,back", [
    ("大黑塔", 2, True, False), ("花火", 2, True, False), ("刻律德菈", 1, False, True),
    ("缇宝", 4, False, True), ("千冶·刃", 4, False, True),
    ("知更鸟", 2, True, False),
])
def test_transition_buys_non_transition_final_and_substitute_cards_without_deploying(stage, final_node, name, cost, front, back):
    policy = herta.HertaAutonomousStrategy()
    b = board(slot("front", 0, "灵砂", front=True, back=True), slot("front", 1), slot("back", 0),
              slot("bench", 0), slot("bench", 1), stage=stage, final_node=final_node, level=5, capacity=1)
    card = offer(name, cost, front=front, back=back)
    assert shop(b, card, policy=policy) == cw.BuyShopOfferAction(card)
    reserve = slot("bench", 0, name, front=front, back=back)
    b = replace(b, slots=(*b.slots[:3], reserve, b.slots[-1]))
    assert policy.decide_prep(prep(b, deferred_ops=frozenset({"经验", "商店"}))) == cw.AdvanceBoardAction()
    assert herta._owned(b, name) == (reserve,)


@pytest.mark.parametrize("name,cost,front,back", [
    ("寒鸦", 4, False, True), ("雪衣", 5, True, False), ("瓦尔特", 1, False, True),
    ("星期日", 2, True, False), ("风堇", 4, False, True), ("白露", 2, False, True),
    ("赛飞儿", 3, False, True), ("海瑟音", 2, False, True),
])
def test_transition_deploys_final_or_substitute_cards_with_transition_tags(name, cost, front, back):
    b = board(slot("front", 0, "桂乃芬", front=True, back=True), slot("front", 1), slot("back", 0),
              slot("bench", 0), slot("bench", 1), stage="1-7", level=5, capacity=3)
    card = offer(name, cost, front=front, back=back)
    assert shop(b, card) == cw.BuyShopOfferAction(card)
    reserve = slot("bench", 0, name, front=front, back=back)
    stable, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), replace(b, slots=(*b.slots[:3], reserve, b.slots[-1])))
    assert name in herta._names(stable.field)


@pytest.mark.parametrize("stage,mode,formed", (("1-9", "normal", False), ("1-6", "overclock", False),
                                               ("1-3", "normal", True), ("2-1", "normal", False)))
def test_transition_restriction_ends_at_formation_or_first_boss(stage, mode, formed):
    b = board(slot("front", 0, "灵砂", front=True, back=True), slot("front", 1), slot("back", 0),
              slot("bench", 0, "大黑塔", front=True, back=False), slot("bench", 1), stage=stage, level=6, capacity=6)
    policy = herta.HertaAutonomousStrategy()
    policy.formation_reached = formed
    stable, _ = deploy_to_stability(policy, b, mode=mode)
    assert stable.slots[0].unit.name == "大黑塔"


def test_buy_only_fallback_fills_open_seats_after_available_transition_cards():
    core = slot("bench", 0, "大黑塔", front=True, back=False)
    sparkle = slot("bench", 1, "花火", front=True, back=False)
    sustain = slot("bench", 2, "灵砂", front=True, back=True)
    first, second = slot("front", 0), slot("front", 1)
    b = board(first, second, core, sparkle, slot("bench", 2), stage="1-2", level=4, capacity=4)
    stable, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), b)
    assert herta._names(stable.field) == {"大黑塔", "花火"}
    stable, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), replace(b, slots=(*b.slots[:-1], sustain)))
    assert stable.slots[0].unit.name == "灵砂" and stable.used == 2


@pytest.mark.parametrize("core_zone", ("front", "bench"))
@pytest.mark.parametrize("parking", ("front", "back", "bench"))
def test_herta_reclaims_front_one_and_keeps_the_held_swap_safe(core_zone, parking):
    first = slot("front", 0, "花火", front=True, back=parking == "back",
                 equipment=int(parking != "bench"), halo=parking != "bench")
    core = slot(core_zone, 1, "大黑塔", front=True, back=False, equipment=2, halo=True)
    temporary = slot(parking, 2)
    b = board(first, core, temporary, stage="1-3", level=5, capacity=5)
    policy = herta.HertaAutonomousStrategy()
    policy.formation_reached = True
    if parking == "back" or core_zone == parking == "bench":
        assert herta.deployment(b, formed=True) == ()
        return
    assert policy.decide_prep(prep(b)) == cw.MoveUnitAction(
        first, temporary, False, True, ((core, herta._empty(first)),),
    )
    if parking == "bench":
        held = herta._after_move(b, first, temporary)
        second = runtime.next_deployment_move(held, ((core, herta._empty(first)),))
        switched = herta._after_move(held, second.source, second.target)
        parked = replace(temporary, occupied=True, unit=first.unit)
        assert policy.decide_prep(prep(switched, has_uncollected_rewards=True)) == cw.MoveUnitAction(
            parked, herta._empty(core),
        )
        rejected = frozenset({(temporary.point, core.point)})
        assert herta.deployment(b, formed=True, failed_moves=rejected) == ()
    landed, _ = deploy_to_stability(policy, b)
    assert landed.slots[0].unit == core.unit
    if parking == "bench":
        assert landed.slots[1].unit == first.unit and landed.slots[1].zone == "front"
    assert herta.deployment(landed, formed=True) == ()
    for route in ((first.point, temporary.point), (core.point, first.point)):
        assert all(target.point != first.point or source.unit.name != "大黑塔" for source, target in
                   herta.deployment(b, formed=True, failed_moves=frozenset({route})))


def test_herta_moves_directly_to_front_one_and_only_yields_it_to_a_stronger_copy():
    first = slot("front", 0)
    core = slot("front", 3, "大黑塔", front=True, back=False, equipment=2, halo=True)
    high = slot("bench", 0, "大黑塔", front=True, back=False, stars=2, equipment=2)
    spare = slot("bench", 1)
    b = board(first, core, high, spare, capacity=1, level=7)
    assert herta.deployment(b, formed=False) == ((core, first),)
    assert herta.deployment(replace(b, slots=(replace(first, blocked=True), core)), formed=False) == ()
    failed = frozenset({(core.point, first.point)})
    assert herta.deployment(replace(b, slots=(first, core)), formed=False, failed_moves=failed) == ()
    b = herta._after_move(b, core, first)
    assert herta.HertaAutonomousStrategy().decide_prep(prep(b)) == cw.MoveUnitAction(
        b.slots[0], spare, True, True, ((high, first),),
    )
    landed, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), b)
    assert landed.slots[0].unit == high.unit


@pytest.mark.parametrize("first_name, gear, halo", (("灵砂", 0, False), ("花火", 0, True)))
def test_herta_leaves_first_in_place_without_a_safe_parking_slot(first_name, gear, halo):
    first = slot("front", 0, first_name, front=True, back=False, equipment=gear, halo=halo)
    core = slot("front", 1, "大黑塔", front=True, back=False)
    b = board(first, core, slot("bench", 0), capacity=2)
    assert herta.deployment(b, formed=True) == ()


def test_front_one_can_fill_a_missing_role_and_same_row_parking_keeps_an_existing_front_allocation():
    first = slot("front", 0)
    sparkle = slot("front", 1, "花火", front=True, back=True)
    other = replace(slot("front", 2), blocked=True)
    sustain = slot("bench", 0, "灵砂", front=True, back=False)
    b = board(first, sparkle, other, sustain, stage="1-2", level=5, capacity=5)
    assert herta.deployment(b, formed=False) == ((sustain, first),)

    geared = slot("front", 0, "灵砂", front=False, back=True, equipment=1)
    empty = slot("front", 2)
    core = slot("bench", 0, "大黑塔", front=True, back=False)
    b = board(geared, sparkle, empty, core, stage="1-3", level=5, capacity=5)
    assert herta.deployment(b, formed=True) == ((geared, empty), (core, first))


# 羁绊计分、成型与停搜

@pytest.mark.parametrize("members, points", [
    (("黑天鹅", "娜塔莎", "卡芙卡"), 3),
    (("黑天鹅", "娜塔莎", "卡芙卡", "海瑟音", "希露瓦"), 5),
    (("那刻夏", "万敌", "海瑟音", "风堇"), 2),
    (("景元", "白露"), 2),
    (("景元", "白露", "镜流"), 4),
    (("景元", "白露", "镜流", "刃"), 7),
    (("景元", "白露", "镜流", "刃", "丹恒饮月"), 7),
    (("景元", "丹恒·饮月", "星期日"), 3),
    (("景元", "景元", "千冶刃"), 0),
    (("桂乃芬", "云璃", "灵砂", "飞霄"), 2),
    (("瓦尔特", "三月七", "星期日", "姬子"), 1),
    (("桂乃芬", "椒丘", "娜塔莎", "景元", "白露"), 6),
])
def test_transition_bond_score_uses_highest_tier_once_and_sums_across_bonds(members, points):
    names = {herta._name(name) for name in members}
    assert herta._transition_value(names, len(members))[0] == points


@pytest.mark.parametrize("members", (
    ("那刻夏", "长夜月", "海瑟音", "灵砂", "桂乃芬"),
    ("那刻夏", "海瑟音", "赛飞儿", "星期日", "瓦尔特"),
    ("景元", "白露", "星期日", "瓦尔特"),
))
def test_three_points_from_two_bonds_stop_opening_search(members):
    bench = tuple(slot("bench", i, name, front=True, back=True) for i, name in enumerate(members))
    slots = (slot("front", 0), slot("front", 1), *(slot("back", i) for i in range(4)))
    b = board(*slots, *bench, slot("bench", len(bench)), stage="1-4", level=5, capacity=5)
    policy = herta.HertaAutonomousStrategy()
    assert shop(b, policy=policy) == cw.CloseShopAction()
    assert not policy.opening_search_done
    b, _ = deploy_to_stability(policy, b)
    assert policy.opening_search_done
    assert set(members) <= herta._names(b.field)


@pytest.mark.parametrize("members, formed", [
    (("刻律德菈", "白露", "瓦尔特杨"), True), (("星期日", "寒鸦", "赛飞儿"), True),
    (("白露", "寒鸦", "千冶刃"), True), (("刻律德菈", "白露"), False), (("瓦尔特杨",), False),
    (("白露", "镜流", "赛飞儿"), False), (("星期日", "那刻夏", "瓦尔特"), False),
    (("阿格莱雅", "刻律德菈", "千冶刃"), False), (("白露", "寒鸦", "翡翠"), False),
    (("白露", "寒鸦", "刃"), False),
])
def test_opening_formation_uses_only_designated_members(members, formed):
    policy = herta.HertaAutonomousStrategy()
    b = board(*(slot("front", i, name, front=True, back=True)
                for i, name in enumerate(("大黑塔", "花火", *members))),
              slot("bench", 0), stage="1-6", level=5, capacity=5)
    assert shop(b, policy=policy) == (cw.CloseShopAction() if formed else cw.RefreshShopAction())
    assert policy.formation_reached is formed


def test_one_three_levels_to_five_then_deploys_guinaifen_to_stop_search():
    policy = herta.HertaAutonomousStrategy()
    front = tuple(slot("front", i, name, front=True, back=False)
                  for i, name in enumerate(("灵砂", "那刻夏", "长夜月", "海瑟音")))
    guinaifen = slot("bench", 0, "桂乃芬", front=True, back=True)
    back = slot("back", 0)
    b = board(*front, back, guinaifen, slot("bench", 1), stage="1-3", level=4, capacity=4, exp=(4, 6), gold=14)
    core = offer("大黑塔", 2, front=True, back=False)
    assert shop(b, core, policy=policy, experience_cost=4) == cw.BuyShopOfferAction(core)
    assert policy.decide_prep(prep(b, cached_shop=catalog(b, core))) == cw.OpenShopAction()
    assert policy.decide_prep(after_shop(b)) == exp_plan(1)
    assert not policy.opening_search_done

    upgraded = replace(b, level=5, capacity=5, gold=10)
    assert policy.decide_prep(prep(upgraded)) == cw.MoveUnitAction(guinaifen, back)
    deployed = herta._after_move(upgraded, guinaifen, back)
    assert herta._transition_value(herta._names(deployed.field), 5)[0] == 3
    assert shop(deployed, policy=policy) == cw.CloseShopAction()
    assert policy.opening_search_done


@pytest.mark.parametrize("stage,final_node", [
    ("1-3", "3-7"), ("1-4", "3-7"), ("1-5", "3-7"), ("1-6", "3-7"),
    ("1-3", "3-5"), ("1-4", "3-5"),
])
def test_opening_waits_for_level_five_but_still_buys_natural_offers(stage, final_node):
    b = board(slot("front", 0, "灵砂", front=True, back=True), slot("bench", 0),
              stage=stage, final_node=final_node, level=4, capacity=4, exp=(0, 8), gold=6)
    core = offer("大黑塔", 2, front=True, back=False)
    assert herta._exp_action(b, 4, frozenset()) is None
    assert herta._exp_action(replace(b, gold=8), 4, frozenset()) == exp_plan(2)
    assert shop(b, core, experience_cost=4) == cw.BuyShopOfferAction(core)
    assert not herta._can_refresh(b, 2, False, False)
    assert shop(b, experience_cost=4) == cw.CloseShopAction()
    assert shop(b, price=0) == cw.CloseShopAction()
    assert shop(replace(b, level=None), price=0) == cw.CloseShopAction()
    ready = replace(b, level=5, capacity=5)
    assert shop(replace(ready, gold=5)) == cw.CloseShopAction()
    assert shop(ready) == cw.RefreshShopAction()


def test_opening_does_not_lock_three_points_before_level_five():
    policy = herta.HertaAutonomousStrategy()
    b = board(*(slot("front", i, name, front=True, back=True)
                for i, name in enumerate(("黑天鹅", "桂乃芬", "娜塔莎"))),
              slot("bench", 0), stage="1-3", level=4, capacity=4, gold=3)
    assert shop(b, price=0, policy=policy, experience_cost=4) == cw.CloseShopAction()
    assert not policy.opening_search_done
    assert shop(replace(b, level=5, capacity=5), policy=policy) == cw.CloseShopAction()
    assert policy.opening_search_done


def test_one_six_reopens_after_three_points_then_locks_at_four():
    policy = herta.HertaAutonomousStrategy()
    b = board(slot("front", 0, "桂乃芬", front=True, back=False),
              slot("front", 1, "黑天鹅", front=True, back=True),
              slot("back", 0, "娜塔莎", front=False, back=True),
              slot("back", 1), slot("bench", 0), stage="1-3", level=5, capacity=4)
    assert shop(b, policy=policy) == cw.CloseShopAction()
    assert policy.opening_search_done and not policy.formation_reached
    weak = board(b.slots[0], slot("bench", 0), stage="1-5", level=5, capacity=4)
    assert shop(weak, policy=policy) == cw.CloseShopAction()
    b = replace(b, stage="1-6")
    assert shop(b, policy=policy) == cw.RefreshShopAction()
    assert not policy.opening_search_done
    assert shop(replace(b, gold=5), policy=policy) == cw.CloseShopAction()
    reserve = slot("bench", 1, "灵砂", front=False, back=True)
    b = replace(b, slots=(*b.slots, reserve))
    assert shop(b, policy=policy) == cw.CloseShopAction()
    stable, _ = deploy_to_stability(policy, b)
    assert herta._transition_value(herta._names(stable.field), 4)[0] == 4
    assert policy.opening_search_done and not policy.formation_reached
    policy.reset_match()
    assert shop(replace(weak, stage="1-6"), policy=policy) == cw.RefreshShopAction()


def test_quintet_beats_three_dot_even_after_stopping_search():
    policy = herta.HertaAutonomousStrategy()
    field = tuple(slot("front", i, name, front=True, back=True)
                  for i, name in enumerate(("桂乃芬", "黑天鹅", "娜塔莎")))
    bench = tuple(slot("bench", i, name, front=True, back=True)
                  for i, name in enumerate(("景元", "镜流", "白露")))
    b = board(*field, slot("back", 0), *bench, slot("bench", 3), stage="1-3", level=5, capacity=3)
    assert shop(b, policy=policy) == cw.CloseShopAction()
    assert isinstance(policy.decide_prep(prep(b)), cw.MoveUnitAction)
    info, debug = trace_text(policy)
    assert "按可达羁绊总分" in info and "可达 4 分" in debug
    stable, _ = deploy_to_stability(policy, b)
    assert herta._names(stable.field) == {"景元", "镜流", "白露"}


def test_one_six_cannot_sum_mutually_exclusive_bonds():
    field = tuple(slot("front", i, name, front=True, back=True)
                  for i, name in enumerate(("桂乃芬", "黑天鹅", "娜塔莎")))
    b = board(*field, slot("bench", 0, "灵砂", front=True, back=True),
              slot("bench", 1), stage="1-6", level=5, capacity=3)
    assert shop(b) == cw.RefreshShopAction()


def test_formation_uses_distinct_names_and_unlocked_bench_then_stays_true():
    core = slot("front", 0, "大黑塔", front=True, back=False)
    sparkle = slot("front", 1, "花火", front=True, back=True)
    welt = slot("bench", 0, "瓦尔特杨", front=True, back=True)
    lead = slot("bench", 1, "刻律德菈", front=False, back=True)
    duplicate = replace(lead, index=2, point=slot("bench", 2).point)
    sunday = slot("bench", 3, "星期日", front=True, back=True)
    for partner, other in ((welt, sunday), (sunday, welt)):
        policy = herta.HertaAutonomousStrategy()
        b = board(core, sparkle, lead, duplicate, other, replace(partner, blocked=True), stage="1-3")
        shop(b, policy=policy, price=0)
        assert not policy.formation_reached and not policy.opening_search_done
        shop(replace(b, slots=(*b.slots[:-1], partner)), policy=policy, price=0)
        assert policy.formation_reached and policy.opening_search_done
        shop(board(core, stage="1-4"), policy=policy)
        assert policy.formation_reached and policy.opening_search_done
        policy.reset_match()
        assert not policy.formation_reached and not policy.opening_search_done


@pytest.mark.parametrize("stage, final_node", [("1-7", "3-7"), ("1-5", "3-5")])
def test_one_combat_bond_does_not_form_team_after_search_window(stage, final_node):
    policy = herta.HertaAutonomousStrategy()
    b = board(slot("front", 0, "大黑塔", front=True, back=False),
              slot("front", 1, "花火", front=True, back=True),
              slot("back", 0, "瓦尔特", front=True, back=True), slot("bench", 0),
              stage=stage, final_node=final_node, level=5)
    assert shop(b, policy=policy) == cw.CloseShopAction()
    assert not policy.formation_reached and not policy.opening_search_done
    assert herta._search_targets(b, formed=False, opening_done=False) == (set(), 0)


@pytest.mark.parametrize("stage", ["1-3", "1-6"])
def test_formation_keeps_searching_until_both_combat_bonds_are_ready(stage):
    policy = herta.HertaAutonomousStrategy()
    b = board(slot("front", 0, "大黑塔", front=True, back=False),
              slot("front", 1, "花火", front=True, back=True),
              slot("back", 0, "瓦尔特", front=True, back=True),
              slot("back", 1, "白露", front=False, back=True), slot("bench", 0),
              stage=stage, level=5, capacity=5, gold=24)
    assert shop(b, policy=policy) == cw.RefreshShopAction()
    assert not policy.formation_reached
    b = replace(b, slots=(*b.slots, slot("bench", 1, "刻律德菈", front=False, back=True)))
    assert shop(b, policy=policy) == cw.CloseShopAction()
    assert policy.formation_reached and policy.opening_search_done


@pytest.mark.parametrize("members", [("景元", "白露", "镜流"), ("黑天鹅", "海瑟音", "娜塔莎")])
def test_opening_buys_worthwhile_offers_then_locks_when_owned_cards_can_activate(members):
    policy = herta.HertaAutonomousStrategy()
    slots = tuple(slot("front" if i == 0 else "back", i, name, front=i == 0, back=i != 0)
                  for i, name in enumerate(members))
    duplicates = tuple(replace(s, unit=slots[0].unit) for s in slots)
    vacancy = slot("bench", len(slots))
    b = board(*duplicates, vacancy, stage="1-3", level=5, capacity=4)
    assert shop(b, policy=policy) == cw.RefreshShopAction()
    awaiting_deployment = board(*(herta._empty(s) for s in slots), vacancy,
                                *(slot("bench", i, s.unit.name, front=s.unit.front, back=s.unit.back)
                                  for i, s in enumerate(slots)), stage="1-4", level=5, capacity=4)
    core = offer("大黑塔", 2, front=True, back=False)
    assert shop(awaiting_deployment, core, policy=policy) == cw.BuyShopOfferAction(core)
    assert not policy.opening_search_done
    awaiting_deployment = replace(awaiting_deployment, slots=tuple(
        slot("bench", len(slots), core.name, front=core.front, back=core.back) if s == vacancy else s
        for s in awaiting_deployment.slots))
    assert shop(awaiting_deployment, policy=policy) == cw.CloseShopAction()
    assert not policy.opening_search_done
    stable, _ = deploy_to_stability(policy, awaiting_deployment)
    assert policy.opening_search_done
    assert herta._names(stable.field) >= set(members)
    assert shop(replace(b, stage="1-6"), policy=policy) == cw.RefreshShopAction()
    assert shop(replace(b, stage="1-7"), policy=policy) == cw.CloseShopAction()
    assert shop(replace(b, stage="1-8"), policy=policy) == cw.CloseShopAction()


def test_opening_fleet_and_express_only_score_two_and_keep_searching():
    policy = herta.HertaAutonomousStrategy()
    fleet = (slot("front", 0, "桂乃芬", front=True, back=True),
             slot("back", 0, "灵砂", front=False, back=True))
    welt = slot("front", 1, "瓦尔特", front=True, back=True)
    march = slot("back", 1, "三月七", front=True, back=True)
    b = board(*fleet, welt, slot("bench", 0, "三月七", front=True, back=True),
              slot("bench", 1), stage="1-3", level=5, capacity=4)
    assert shop(b, policy=policy) == cw.RefreshShopAction()
    assert not policy.opening_search_done
    targets, _ = herta._search_targets(b, formed=False, opening_done=False)
    assert "姬子" in targets
    b = board(*fleet, welt, march, slot("bench", 0), stage="1-2", level=4, capacity=4)
    assert shop(b, policy=policy) == cw.CloseShopAction()
    assert not policy.opening_search_done
    assert shop(replace(b, stage="1-3"), policy=policy) == cw.CloseShopAction()
    assert shop(replace(b, stage="1-3", level=5), policy=policy) == cw.RefreshShopAction()
    assert not policy.opening_search_done


def test_opening_search_excludes_welt_after_getting_cipher():
    opening = board(slot("bench", 0), stage="1-3", level=5, capacity=5)
    cipher = slot("back", 0, "赛飞儿", front=False, back=True)
    covered = replace(opening, slots=(cipher, *opening.slots), used=1)
    assert "瓦尔特" in herta._search_targets(opening, formed=False, opening_done=False)[0]
    assert "瓦尔特" not in herta._search_targets(covered, formed=False, opening_done=False)[0]


@pytest.mark.parametrize("protection", ("unknown_gear", "halo", "position", "bench"))
def test_opening_does_not_lock_for_owned_cards_that_cannot_be_deployed(protection):
    front = slot("front", 0, "大黑塔", front=True, back=False, equipment=None if protection == "unknown_gear" else 1,
                 halo=protection == "halo")
    rear = (slot("back", 0, "桂乃芬", front=True, back=True), slot("back", 1, "海瑟音", front=False, back=True))
    reserve = slot("bench", 0, "娜塔莎", front=False, back=protection != "position")
    b = board(front, *rear, reserve, slot("bench", 1), stage="1-3", level=5, capacity=3)
    if protection == "bench":
        # 所有部署位与备战位都满，只有零个可用暂存位。
        b = replace(b, slots=b.slots[:-1])
        assert herta.deployment(b, formed=False) == ()
    policy = herta.HertaAutonomousStrategy()
    expected = cw.CloseShopAction() if protection == "bench" else cw.RefreshShopAction()
    assert shop(b, policy=policy) == expected
    assert not policy.opening_search_done


# 自然商店与限消费节点

@pytest.mark.parametrize("stage, level, target, cost", [("1-1", 3, "大黑塔", 2), ("1-2", 4, "刻律德菈", 1)])
@pytest.mark.parametrize("price", [0, 2])
def test_opening_shop_buys_natural_targets_and_transition_cards_without_refresh(stage, level, target, cost, price):
    b = board(slot("front", 0, "大黑塔", front=True, back=False), slot("bench", 0),
              stage=stage, level=level, capacity=level, gold=6)
    policy = herta.HertaAutonomousStrategy()
    assert shop(b, price=price, policy=policy) == cw.CloseShopAction()
    assert "当前阶段没有待搜目标" in trace_text(policy)[0]
    empty_shop = prep(b, cached_shop=catalog(b, price=price), experience_cost=None)
    assert policy.decide_prep(empty_shop) == cw.AdvanceBoardAction()
    for card in (offer(target, cost, front=True, back=True), offer("娜塔莎", 2, front=False, back=True)):
        assert policy.decide_prep(prep(b, cached_shop=catalog(b, card, price=price))) == cw.OpenShopAction()
        assert shop(b, card, price=price, policy=policy) == cw.BuyShopOfferAction(card)


@pytest.mark.parametrize("stage, level, target, cost", [
    ("1-8", 5, "花火", 2),
    ("2-6", 8, "寒鸦", 4), ("2-6", 9, "雪衣", 5),
    ("3-6", 8, "寒鸦", 4), ("3-6", 9, "雪衣", 5),
])
@pytest.mark.parametrize("price", [0, 2])
def test_restricted_nodes_allow_current_offers_but_never_refresh(stage, level, target, cost, price):
    b = board(slot("front", 0, "大黑塔", front=True, back=False), slot("bench", 0),
              stage=stage, level=level, capacity=level, gold=90)
    policy = herta.HertaAutonomousStrategy()
    assert herta._search_targets(b, formed=False, opening_done=False) == (set(), 0)
    assert herta._search_targets(b, formed=True, opening_done=True) == (set(), 0)
    assert shop(b, price=price, policy=policy) == cw.CloseShopAction()
    assert "限消费节点只买当前商品，禁止刷新" in trace_text(policy)[0]
    assert policy.decide_prep(prep(b, cached_shop=catalog(b, price=price))) == cw.AdvanceBoardAction()
    card = offer(target, cost, front=True, back=True)
    assert policy.decide_prep(prep(b, cached_shop=catalog(b, card, price=price))) == cw.OpenShopAction()
    assert shop(b, card, price=price, policy=policy) == cw.BuyShopOfferAction(card)
    assert shop(b, card, refreshes_used=1, price=price) == cw.BuyShopOfferAction(card)
    assert shop(b, refreshes_used=1, price=price) == cw.CloseShopAction()


def test_natural_transition_purchase_prioritizes_activation_cross_tags_and_mandatory_cards():
    policy = herta.HertaAutonomousStrategy()
    b = board(slot("front", 0, "桂乃芬", front=True, back=True),
              slot("front", 1, "黑天鹅", front=True, back=True),
              slot("back", 0, "灵砂", front=False, back=True),
              slot("back", 1, "瓦尔特", front=True, back=True), slot("bench", 0),
              stage="1-4", capacity=4, level=4)
    march = offer("三月七", 1, 0, front=True, back=True)
    jiaoqiu = offer("椒丘", 3, 1, front=True, back=True)
    hysilens = offer("海瑟音", 2, 2, front=True, back=True)
    cipher = offer("赛飞儿", 3, 3, front=False, back=True)
    lead = offer("刻律德菈", 1, 4, front=False, back=True)
    core = offer("大黑塔", 2, front=True, back=False)
    assert shop(b, march, jiaoqiu, hysilens, cipher, policy=policy) == cw.BuyShopOfferAction(hysilens)
    assert not policy.opening_search_done and not policy.formation_reached
    assert "过渡羁绊新增档位 +1" in trace_text(policy)[0]
    assert shop(b, march, jiaoqiu, lead) == cw.BuyShopOfferAction(lead)
    assert shop(b, core, jiaoqiu, lead) == cw.BuyShopOfferAction(core)

    full_bonds = replace(b, slots=(*b.slots, slot("back", 2, "海瑟音", front=True, back=True)),
                         used=5, capacity=6, stage="1-5")
    assert shop(full_bonds, march, cipher, policy=policy) == cw.BuyShopOfferAction(march)
    assert shop(replace(full_bonds, capacity=5), march, cipher, policy=policy) == cw.BuyShopOfferAction(cipher)


def test_natural_transition_purchase_counts_each_higher_tier_crossed():
    policy = herta.HertaAutonomousStrategy()
    members = ("桂乃芬", "灵砂", "飞霄", "黑天鹅", "海瑟音", "娜塔莎")
    field = tuple(slot("front" if i < 3 else "back", i % 3, name, front=True, back=True)
                  for i, name in enumerate(members))
    b = board(*field, slot("bench", 0), stage="1-5", capacity=7, level=7)
    jiaoqiu = offer("椒丘", 3, 0, front=True, back=True)
    yunli = offer("云璃", 2, 1, front=True, back=True)
    assert shop(b, jiaoqiu, yunli, policy=policy) == cw.BuyShopOfferAction(jiaoqiu)
    assert "过渡羁绊新增档位 +2、凑数进度 +2" in trace_text(policy)[0]
    assert shop(replace(b, capacity=6), jiaoqiu, yunli, policy=policy) == cw.BuyShopOfferAction(jiaoqiu)
    assert "过渡羁绊新增档位 +1" in trace_text(policy)[0]


@pytest.mark.parametrize("members, preferred, alternative", [
    (("桂乃芬", "黑天鹅"), ("娜塔莎", 2), ("灵砂", 1)),
    (("灵砂", "瓦尔特"), ("云璃", 2), ("三月七", 1)),
])
def test_natural_transition_purchase_breaks_equal_activation_by_bond_priority(members, preferred, alternative):
    b = board(*(slot("front", i, name, front=True, back=True) for i, name in enumerate(members)),
              slot("bench", 0), stage="1-3", capacity=3, level=4)
    lower = offer(*alternative, 0, front=True, back=True)
    higher = offer(*preferred, 1, front=True, back=True)
    assert shop(b, lower, higher) == cw.BuyShopOfferAction(higher)


@pytest.mark.parametrize("stage, final_node", [
    ("1-7", "3-7"), ("1-8", "3-7"), ("1-5", "3-5"), ("2-1", "3-7"),
])
def test_formation_phase_skips_pure_transition_offers(stage, final_node):
    b = board(
        slot("front", 0, "桂乃芬", front=True, back=True),
        slot("front", 1, "黑天鹅", front=True, back=True),
        slot("back", 0, "灵砂", front=False, back=True),
        slot("bench", 0), stage=stage, final_node=final_node, level=6 if stage == "2-1" else 5, capacity=5,
    )
    transition = tuple(offer(name, cost, i, front=True, back=True) for i, (name, cost) in
                       enumerate((("海瑟音", 2), ("云璃", 2), ("椒丘", 3))))
    policy = herta.HertaAutonomousStrategy()
    policy.formation_reached = True
    assert shop(b, *transition, price=0, policy=policy) == cw.CloseShopAction()
    assert policy.decide_prep(prep(b, cached_shop=catalog(b, *transition, price=0))) == cw.AdvanceBoardAction()


@pytest.mark.parametrize("refreshes", [0, 1])
def test_transition_scores_welt_and_cipher_together_even_without_perpetual_motion(refreshes):
    b = board(slot("front", 0, "桂乃芬", front=True, back=True),
              slot("front", 1, "三月七", front=True, back=True),
              slot("back", 0, "灵砂", front=False, back=True),
              slot("back", 1, "那刻夏", front=True, back=True),
              slot("back", 2, "长夜月", front=True, back=True),
              slot("bench", 0), stage="1-3", capacity=5, level=5, gold=8)
    welt = offer("瓦尔特", 1, front=True, back=True)
    cipher = offer("赛飞儿", 3, 1, front=False, back=True)
    assert shop(b, welt, cipher, refreshes_used=refreshes) == cw.BuyShopOfferAction(cipher)
    assert shop(b, welt, refreshes_used=refreshes) == cw.BuyShopOfferAction(welt)


def test_transition_buys_missing_sustain_then_prioritizes_bonds_over_reserve_welt():
    b = board(slot("front", 0, "那刻夏", front=True, back=True), slot("bench", 0),
              stage="1-7", gold=45, level=5)
    hysilens = offer("海瑟音", 2, 0, front=True, back=True)
    lingsha = offer("灵砂", 1, 1, front=False, back=True)
    assert shop(b, hysilens, lingsha, price=0) == cw.BuyShopOfferAction(lingsha)

    b = replace(b, used=3, slots=(*b.slots, slot("back", 0, "翡翠", front=False, back=True),
                                  slot("back", 1, "赛飞儿", front=False, back=True)))
    welt = offer("瓦尔特", 1, 2, front=True, back=True)
    assert shop(b, hysilens, welt, price=0) == cw.BuyShopOfferAction(hysilens)
    b = replace(b, slots=(*b.slots, slot("bench", 1)))
    assert shop(b, hysilens, welt, price=0) == cw.BuyShopOfferAction(hysilens)
    assert shop(b, hysilens, welt, price=0, inventory_items=("永动机", "蓄能帆")) == cw.BuyShopOfferAction(hysilens)
    assert shop(b, welt, price=0) == cw.BuyShopOfferAction(welt)


@pytest.mark.parametrize("stage, formed", [("1-4", False), ("1-7", False), ("1-9", False), ("2-2", True)])
def test_natural_walter_is_kept_until_perpetual_motion_is_ready(stage, formed):
    core = slot("front", 0, "大黑塔", front=True, back=False, stars=2)
    successor = slot("back", 0, "赛飞儿", front=False, back=True, equipment=1)
    vacant = slot("bench", 0)
    snow = slot("back", 1, "雪衣", front=True, back=False)
    b = board(core, successor, snow, vacant, stage=stage, level=6)
    walter = offer("瓦尔特", 1, front=False, back=True)
    policy = herta.HertaAutonomousStrategy()
    policy.formation_reached = formed
    assert shop(b, walter, policy=policy) == cw.BuyShopOfferAction(walter)
    assert shop(b, walter, policy=policy, refreshes_used=1) == cw.BuyShopOfferAction(walter)

    reserve = slot("bench", 0, "瓦尔特", front=False, back=True)
    acquired = replace(b, slots=(core, successor, reserve, slot("bench", 1)))
    assert not isinstance(shop(acquired, walter, policy=policy), cw.BuyShopOfferAction)
    assert not isinstance(policy.decide_prep(prep(acquired)), cw.SellUnitAction)

    equipment = dict(inventory_items=("永动机",))
    for refreshes in (0, 1):
        assert not isinstance(shop(b, walter, policy=policy, refreshes_used=refreshes, **equipment),
                              cw.BuyShopOfferAction)
    only_core = replace(b, slots=(core, vacant), used=1)
    assert shop(only_core, walter, policy=policy, inventory_items=("永动机", "蓄能帆")) == cw.BuyShopOfferAction(walter)
    assert reserve not in herta.disposable_bench(replace(acquired, stage="2-2"), formed=True,
                                                carriers=frozenset())


@pytest.mark.parametrize("stage", ("1-7", "1-9"))
def test_natural_welt_can_take_last_slot_but_herta_has_priority(stage):
    teammate = slot("front", 0, "花火", front=True, back=False)
    successor = slot("back", 0, "赛飞儿", front=False, back=True)
    b = board(teammate, successor, slot("bench", 0), stage=stage, level=6)
    walter = offer("瓦尔特", 1, front=False, back=True)
    core = offer("大黑塔", 2, 1, front=True, back=False)
    assert herta._shop_purchase(b, (walter,), formed=False) == walter
    assert shop(b, walter, core) == cw.BuyShopOfferAction(core)


@pytest.mark.parametrize("component", ["那刻夏", "翡翠"])
def test_formation_deployment_keeps_components_when_sparkle_joins(component):
    b = board(
        slot("front", 0, "桂乃芬", front=True, back=True),
        slot("front", 1, component, front=True, back=True),
        slot("front", 2, "海瑟音", front=True, back=True),
        slot("back", 0, "灵砂", front=False, back=True),
        slot("back", 1, "黑天鹅", front=True, back=True),
        slot("bench", 0, "花火", front=True, back=True),
        slot("bench", 1), stage="1-7", gold=45, level=5, capacity=5,
    )
    policy = herta.HertaAutonomousStrategy()
    policy.formation_reached = True
    deployed, _ = deploy_to_stability(policy, b)
    assert {component, "花火", "灵砂"} <= herta._names(deployed.field)
    assert not any(s.occupied for s in deployed.slots if s.zone == "bench")


def test_formation_full_bench_makes_room_for_a_role_purchase_without_refresh_budget():
    reserve = slot("bench", 0, "虎克", front=True, back=True)
    b = board(
        slot("front", 0, "桂乃芬", front=True, back=True),
        slot("front", 1, "黑天鹅", front=True, back=True),
        slot("back", 0, "娜塔莎", front=False, back=True),
        reserve, slot("bench", 1, "那刻夏", front=True, back=True),
        slot("bench", 2, "花火", front=True, back=True),
        stage="1-7", gold=1, level=5, capacity=3,
    )
    welt = offer("瓦尔特", 1, front=True, back=True)
    policy = herta.HertaAutonomousStrategy()
    assert shop(b, welt, policy=policy) == cw.CloseShopAction()
    assert herta.disposable_bench(b, formed=False) == (reserve,)
    state = prep(b, cached_shop=catalog(b, welt))
    assert policy.decide_prep(state) == cw.SellUnitAction(reserve)
    assert policy.decide_prep(replace(state, blocked_sales=frozenset({reserve.point}))) == cw.AdvanceBoardAction()
    protected = replace(b, gold=45, slots=tuple(
        slot("bench", reserve.index, "翡翠", front=False, back=True) if s == reserve else s for s in b.slots
    ))
    assert herta.disposable_bench(protected, formed=False) == ()
    assert shop(protected, price=0) == cw.CloseShopAction()
    assert policy.decide_prep(prep(protected, cached_shop=catalog(protected, price=0))) == cw.AdvanceBoardAction()


# 开局买牌顺序与固定升本节点

@pytest.mark.parametrize("gold, times", [(4, 1), (8, 2), (12, 3)])
def test_opening_and_first_boss_check_natural_shop_before_experience(gold, times):
    policy = herta.HertaAutonomousStrategy()
    b = board(slot("bench", 0), stage="1-1", gold=gold, level=3, exp=(0, 12))
    assert policy.decide_prep(prep(b)) == cw.OpenShopAction()
    assert policy.decide_prep(prep(b, cached_shop=catalog(b))) == exp_plan(times)
    b = replace(b, stage="1-9", level=5)
    assert policy.decide_prep(prep(b)) == cw.OpenShopAction()
    assert isinstance(policy.decide_prep(after_shop(b)), cw.BuyExpAction) == (gold == 12)
    assert shop(b, price=0, experience_cost=4) == cw.CloseShopAction()
    b = replace(b, stage="1-2", level=3)
    assert policy.decide_prep(prep(b)) == cw.OpenShopAction()
    assert policy.decide_prep(prep(b, cached_shop=catalog(b))) == exp_plan(times)
    assert policy.decide_prep(prep(replace(b, level=4), cached_shop=catalog(b))) == exp_plan(times)
    assert policy.decide_prep(prep(replace(b, level=5))) == cw.OpenShopAction()


@pytest.mark.parametrize("mode", ("normal", "overclock"))
def test_opening_spends_last_exp_gold_on_natural_card_and_catches_up_after_shopping(mode):
    policy = herta.HertaAutonomousStrategy()
    b = board(slot("bench", 0), stage="1-1", gold=4, level=3, capacity=3)
    lead = offer("刻律德菈", 1, front=False, back=True)
    assert policy.decide_prep(prep(b, mode=mode, cached_shop=catalog(b, lead))) == cw.OpenShopAction()
    assert shop(b, lead, policy=policy, experience_cost=4) == cw.BuyShopOfferAction(lead)
    b = replace(b, gold=3, slots=(slot("bench", 0, lead.name, front=False, back=True), slot("bench", 1)))
    assert policy.decide_prep(prep(b, mode=mode, cached_shop=catalog(b))) == cw.AdvanceBoardAction()
    b = replace(b, stage="1-2", gold=4)
    assert policy.decide_prep(prep(b, mode=mode, cached_shop=catalog(b))) == exp_plan(1)
    assert "1-2 按节点升至 4 级" in trace_text(policy)[0]


def test_one_two_rechecks_same_offers_after_sale_and_never_levels_on_unread_shop():
    policy = herta.HertaAutonomousStrategy()
    front = slot("front", 0, "花火", front=True, back=False)
    junk = slot("bench", 0, "虎克", front=True, back=True)
    b = board(front, junk, slot("bench", 1), stage="1-2", level=4, capacity=4, gold=3)
    card = offer("寒鸦", 4, front=False, back=True)
    batch = catalog(b, card)
    assert policy.decide_prep(prep(b, cached_shop=batch)) == cw.SellUnitAction(junk)
    b = replace(b, gold=4, slots=(front, herta._empty(junk), slot("bench", 1)))
    assert policy.decide_prep(prep(b, cached_shop=batch)) == cw.OpenShopAction()
    assert shop(b, card, policy=policy, experience_cost=4) == cw.BuyShopOfferAction(card)
    assert policy.decide_prep(prep(b, cached_shop=replace(batch, stage="1-1", offers=()))) == cw.OpenShopAction()
    assert policy.decide_prep(prep(b, deferred_ops=frozenset({"商店"}))) == cw.AdvanceBoardAction()


def test_opening_full_bench_buys_direct_merge_before_selling_the_copy_or_leveling():
    policy = herta.HertaAutonomousStrategy()
    front = slot("front", 0, "花火", front=True, back=False)
    copy = slot("bench", 0, "花火", front=True, back=False)
    b = board(front, copy, stage="1-2", level=4, capacity=4, gold=6)
    card = offer("花火", 2, front=True, back=False)
    assert policy.decide_prep(prep(b, cached_shop=catalog(b, card))) == cw.OpenShopAction()
    assert shop(b, card, policy=policy, experience_cost=4) == cw.BuyShopOfferAction(card, merges=True)
    b = replace(b, slots=(front, replace(copy, blocked=True)))
    assert isinstance(policy.decide_overflow(cw.OverflowSnapshot(b.stage, b, experience_cost=4)),
                      cw.OverflowAbortAction)


def test_opening_buys_same_batch_including_chase_copy_before_spending_remaining_gold_on_exp():
    policy = herta.HertaAutonomousStrategy()
    sparkle = slot("front", 0, "花火", front=True, back=False)
    b = board(sparkle, *(slot("bench", i) for i in range(3)), stage="1-2", level=4, capacity=4, gold=8)
    core = offer("大黑塔", 2, front=True, back=False)
    copy = offer("花火", 2, 1, front=True, back=False)
    assert policy.decide_prep(prep(b, cached_shop=catalog(b, core, copy))) == cw.OpenShopAction()
    assert shop(b, core, copy, policy=policy, experience_cost=4) == cw.BuyShopOfferAction(core)
    b = replace(b, gold=6, slots=(sparkle, slot("bench", 0, "大黑塔", front=True, back=False), *b.slots[2:]))
    assert policy.decide_prep(prep(b, cached_shop=catalog(b, copy))) == cw.OpenShopAction()
    assert shop(b, copy, policy=policy, experience_cost=4) == cw.BuyShopOfferAction(copy)
    b = replace(b, gold=4, slots=(*b.slots[:2], slot("bench", 1, "花火", front=True, back=False), b.slots[3]))
    assert policy.decide_prep(prep(b, cached_shop=catalog(b))) == exp_plan(1)
    assert "1-2 按节点升至 5 级" in trace_text(policy)[0]
    assert not herta._level_due(replace(b, level=5))


@pytest.mark.parametrize("stage, mode, due", [
    *((f"1-{node}", "normal", False) for node in range(3, 9)),
    *((f"1-{node}", "overclock", False) for node in range(3, 6)),
    ("2-1", "normal", True),
])
def test_formed_below_six_sells_then_buys_natural_card_before_scheduled_experience(stage, mode, due):
    policy = herta.HertaAutonomousStrategy()
    b = opening_team(stage=stage, mode=mode, level=5, capacity=5)
    junk = slot("bench", 0, "那刻夏", front=True, back=True)
    b = replace(b, slots=tuple(junk if s.point == junk.point else herta._empty(s)
                               if s.unit and s.unit.name == "星期日" else s for s in b.slots), used=5, gold=4)
    core = offer("大黑塔", 2, front=True, back=False)
    cached = catalog(b, core)
    assert policy.decide_prep(prep(b, cached_shop=cached, mode=mode)) == cw.SellUnitAction(junk)
    reason = "1-8 奖励前清仓" if stage == "1-8" else "常规清仓，无有效保护"
    assert reason in trace_text(policy)[0]
    b = replace(b, slots=tuple(herta._empty(s) if s == junk else s for s in b.slots), gold=5)
    assert herta._level_due(b) is due
    assert policy.decide_prep(prep(b, cached_shop=cached, mode=mode)) == cw.OpenShopAction()
    assert shop(b, core, policy=policy, experience_cost=4) == cw.BuyShopOfferAction(core)
    assert not isinstance(policy.decide_prep(after_shop(replace(b, gold=3), mode=mode)), cw.BuyExpAction)
    if due:
        assert policy.decide_prep(after_shop(b, mode=mode)) == exp_plan(1)
        info, debug = trace_text(policy)
        assert f"{stage} 按节点升至 6 级" in info and "达到升本条件=True" in debug


@pytest.mark.parametrize("stage, mode", (("1-7", "normal"), ("1-5", "overclock")))
def test_last_opening_node_buys_natural_cards_without_refresh_or_experience(stage, mode):
    policy = herta.HertaAutonomousStrategy()
    complete = opening_team(stage=stage, mode=mode, level=5, capacity=5)
    b = replace(complete, slots=tuple(herta._empty(s) if s.unit and s.unit.name == "瓦尔特" else s
                                     for s in complete.slots), used=5, gold=18)
    assert shop(b, policy=policy, experience_cost=4) == cw.CloseShopAction()
    core = offer("大黑塔", 2, front=True, back=False)
    assert shop(b, core, policy=policy, experience_cost=4) == cw.BuyShopOfferAction(core)
    assert policy.decide_prep(prep(b, mode=mode, cached_shop=catalog(b))) == cw.AdvanceBoardAction()
    assert not policy.formation_reached and not policy.opening_search_done


@pytest.mark.parametrize("stage, mode", [("1-7", "normal"), ("1-8", "normal"), ("1-5", "overclock")])
@pytest.mark.parametrize("pair", [False, True])
def test_pre_boss_natural_upgrade_at_level_five(stage, mode, pair):
    policy = herta.HertaAutonomousStrategy()
    b = opening_team(stage=stage, mode=mode, level=5, capacity=5)
    slots = tuple(s for s in b.slots if not s.unit or s.unit.name != "星期日")
    if pair:
        slots = tuple(slot("bench", 0, "花火", front=True, back=True)
                      if s.zone == "bench" and s.index == 0 else s for s in slots)
    b = replace(b, slots=slots, used=5, gold=41)
    card = offer("花火", 2, 4, front=True, back=True)
    assert shop(b, card, policy=policy) == cw.BuyShopOfferAction(card, merges=pair)
    assert shop(b, policy=policy) == cw.CloseShopAction()


@pytest.mark.parametrize("final_node,stages", [
    ("3-7", ("1-9", "2-4", "2-7", "3-4", "3-7")),
    ("3-5", ("1-6", "2-2", "2-5", "3-2", "3-5")),
])
@pytest.mark.parametrize("level", range(5, 10))
def test_fixed_experience_schedule_requires_the_whole_level(final_node, stages, level):
    stage = stages[level - 5]
    plane, node = stage.split("-")
    b = eight_targets(stage=stage, final_node=final_node, level=level, capacity=level, gold=20, exp=(1, 21))
    assert herta._exp_action(b, 4, frozenset()) == exp_plan(5)
    before = replace(b, stage=f"{plane}-{int(node) - 1}", gold=69)
    for invalid in (before, replace(b, gold=19), replace(b, exp=None), replace(b, level=None)):
        assert herta._exp_action(invalid, 4, frozenset()) is None
    assert herta._exp_action(b, None, frozenset()) is None
    assert herta._exp_action(b, 4, frozenset({"经验"})) is None
    assert herta._exp_action(replace(b, exp_per_purchase=5), 4, frozenset()) == exp_plan(4)
    card = offer("大黑塔", 2, front=True, back=False)
    assert shop(b, card, experience_cost=4) == cw.BuyShopOfferAction(card)
    assert shop(b, experience_cost=4) == cw.CloseShopAction()
    assert shop(b, card, experience_cost=4, refreshes_used=1) == cw.CloseShopAction()
    assert shop(replace(b, gold=19), card, experience_cost=4) == cw.BuyShopOfferAction(card)


@pytest.mark.parametrize("stage, level", [("1-8", 4), ("2-6", 6), ("3-6", 7)])
def test_restricted_nodes_defer_affordable_catch_up_experience(stage, level):
    b = board(slot("bench", 0), stage=stage, level=level, gold=100)
    assert not herta._level_due(b)
    assert herta._exp_action(b, 4, frozenset()) is None
    card = offer("大黑塔", 2, front=True, back=False)
    assert shop(b, card, price=0, experience_cost=4) == cw.BuyShopOfferAction(card)
    assert shop(b, price=0, experience_cost=4) == cw.CloseShopAction()


@pytest.mark.parametrize("stage, final_node", [("3-4", "3-7"), ("3-2", "3-5")])
@pytest.mark.parametrize("gold", (17, 18))
def test_natural_shop_buys_last_required_card_and_two_star_copy_before_level_nine(stage, final_node, gold, policy):
    b = finalized_board(stage=stage, final_node=final_node, gold=gold, exp=(0, 8))
    hanya = herta._owned(b, "寒鸦")[0]
    missing = replace(b, used=7, slots=tuple(herta._empty(s) if s == hanya else s for s in b.slots))
    required = offer("寒鸦", 4, front=False, back=True)
    copy = offer("大黑塔", 6, 1, front=True, back=False, stars=2)
    assert shop(missing, copy, required, policy=policy, experience_cost=4) == cw.BuyShopOfferAction(required)
    complete = replace(b, gold=gold - 4)
    assert policy.decide_prep(prep(complete, cached_shop=catalog(b, copy))) == cw.OpenShopAction()
    assert shop(complete, copy, policy=policy, experience_cost=4) == cw.BuyShopOfferAction(copy)
    held = slot("bench", 0, "大黑塔", front=True, back=False, stars=2)
    bought = replace(b, gold=gold - 10, slots=(*b.slots[:-2], held, b.slots[-1]))
    action = policy.decide_prep(after_shop(bought, worn_gear=((held.point, ()),)))
    assert action == (exp_plan(2) if gold == 18 else cw.AdvanceBoardAction())
    assert shop(complete, copy, policy=policy, refreshes_used=1, experience_cost=4) == cw.CloseShopAction()


def test_incomplete_or_stale_shop_does_not_trigger_level_stop_or_free_refresh(policy):
    b = finalized_board(level=9, snow=True, stage="3-7", gold=8, exp=(0, 8))
    incomplete = frozenset(range(4))
    assert policy.decide_prep(prep(b)) == cw.OpenShopAction()
    assert policy.decide_prep(prep(b, cached_shop=catalog(b, refreshes=1))) == cw.OpenShopAction()
    assert policy.decide_prep(prep(b, cached_shop=replace(catalog(b), stage="3-6"))) == cw.OpenShopAction()
    assert policy.decide_prep(after_shop(b, deferred_ops=frozenset({"商店"}))) == cw.AdvanceBoardAction()
    poor = replace(b, gold=7)
    assert shop(poor, price=0, policy=policy, experience_cost=4, empty_columns=incomplete) == cw.CloseShopAction()
    assert not policy._stopping_at_nine
    assert policy.decide_prep(after_shop(b)) == exp_plan(2)
    assert shop(poor, price=0, policy=policy, experience_cost=4) == cw.RefreshShopAction()
    assert policy._stopping_at_nine


def test_natural_shop_full_protected_bench_allows_level_to_make_space(policy):
    b = finalized_board(stage="3-4", gold=10, exp=(0, 8))
    snow = slot("bench", 0, "雪衣", front=True, back=False)
    full = replace(b, slots=(*b.slots[:-2], snow))
    card = offer("大黑塔", 2, front=True, back=False)
    assert shop(full, card, policy=policy, experience_cost=4) == cw.CloseShopAction()
    assert policy.decide_prep(prep(full, cached_shop=catalog(full, card))) == exp_plan(2)
    raised = replace(full, level=9, capacity=9, gold=2)
    assert isinstance(policy.decide_prep(prep(raised)), cw.MoveUnitAction)
    deployed = finalized_board(level=9, snow=True, stage="3-4", gold=2)
    assert policy.decide_prep(prep(deployed)) == cw.OpenShopAction()
    assert shop(deployed, card, policy=policy, experience_cost=4) == cw.BuyShopOfferAction(card)


@pytest.mark.parametrize("final_node", ("3-7", "3-5"))
@pytest.mark.parametrize("level", (6, 7, 8, 9))
def test_early_level_requires_fifty_after_full_cost_unless_previous_node_lost(final_node, level, policy):
    b = eight_targets(stage="2-1", level=level, capacity=level, final_node=final_node, gold=66, exp=(1, 17))
    expected = exp_plan(4)
    assert not herta._level_due(b)
    assert policy.decide_prep(after_shop(b)) == expected
    assert "升级后仍保留至少 50 金" in trace_text(policy)[0]
    assert herta._exp_action(replace(b, gold=65), 4, frozenset()) is None
    assert herta._exp_action(replace(b, gold=15), 4, frozenset(), previous_loss=True) is None
    prev = "1-6" if final_node == "3-5" else "1-9"
    policy.mark_battle(prev)
    policy.record_node_result(node_result(None, "挑战结束"))
    assert policy.decide_prep(after_shop(replace(b, gold=16))) == expected
    assert f"上一场有效战斗 {prev} 战败，免留 50 金" in trace_text(policy)[0]
    for invalid in (replace(b, exp=None), replace(b, gold=None), replace(b, exp_per_purchase=0)):
        assert herta._exp_action(invalid, 4, frozenset(), previous_loss=True) is None
    assert herta._exp_action(b, None, frozenset(), previous_loss=True) is None
    assert herta._exp_action(b, 4, frozenset({"经验"}), previous_loss=True) is None


@pytest.mark.parametrize("loss, gold, levels", [
    (False, 65, 0), (False, 66, 1), (False, 90, 2),
    (True, 15, 0), (True, 16, 1), (True, 40, 2),
])
def test_early_level_rechecks_each_level_and_balance_in_same_node(policy, loss, gold, levels):
    policy.mark_battle("2-1")
    policy.record_node_result(node_result("2-1", "挑战结束" if loss else "挑战成功"))
    b = board(slot("front", 0, "花火", front=True, back=False), slot("bench", 0),
              stage="2-2", level=6, capacity=6, gold=gold, exp=(0, 16))
    for step, times in enumerate((4, 6)):
        assert policy.decide_prep(prep(b)) == cw.OpenShopAction()
        action = policy.decide_prep(after_shop(b))
        if step == levels:
            assert action == cw.AdvanceBoardAction()
            return
        assert action == exp_plan(times)
        b = replace(b, level=b.level + 1, capacity=b.capacity + 1, gold=b.gold - times * 4, exp=(0, 24))
    assert b.gold == (0 if loss else 50)


@pytest.mark.parametrize("stage, previous, final_node", [
    ("3-1", "2-7", "3-7"), ("3-1", "2-5", "3-5"), ("2-2", "2-1", "3-7"),
])
def test_early_level_loss_does_not_cross_unverified_nodes_or_modes(stage, previous, final_node, policy):
    policy.mark_battle(previous)
    policy.record_node_result(node_result(None, "挑战结束"))
    b = finalized_board(stage=stage, level=9, final_node=final_node, gold=4)
    assert policy.decide_prep(after_shop(b)) == exp_plan(1)
    skipped = replace(b, stage="3-2" if stage == "3-1" else "2-3")
    assert policy.decide_prep(after_shop(skipped)) == cw.AdvanceBoardAction()
    if stage == "3-1":
        for mode_end in (None, "3-5" if final_node == "3-7" else "3-7"):
            assert policy.decide_prep(after_shop(replace(b, final_node=mode_end))) == cw.AdvanceBoardAction()
    policy.reset_match()
    assert policy.decide_prep(after_shop(b)) == cw.AdvanceBoardAction()


@pytest.mark.parametrize("loss", (False, True))
def test_early_level_keeps_restrictions_and_buys_natural_cards_first(loss, policy):
    for stage in ("1-7", "1-8", "1-9", "2-6", "3-6"):
        b = eight_targets(stage=stage, level=6, gold=200)
        assert herta._exp_action(b, 4, frozenset(), previous_loss=loss) is None
    policy.mark_battle("2-1")
    policy.record_node_result(node_result(None, "挑战结束" if loss else "挑战成功"))
    b = finalized_board(stage="2-2", level=8, gold=8 if loss else 58, exp=(0, 8))
    card = offer("花火", 2, front=True, back=False)
    assert policy.decide_prep(prep(b, cached_shop=catalog(b, card))) == cw.OpenShopAction()
    assert shop(b, card, policy=policy, experience_cost=4) == cw.BuyShopOfferAction(card)
    assert policy.decide_prep(after_shop(replace(b, gold=b.gold - card.cost))) == cw.AdvanceBoardAction()
    for missing in herta.LEVEL_NINE_REQUIRED:
        gap = eight_targets(stage=b.stage, missing=missing, level=8, gold=99)
        assert shop(gap, policy=policy, experience_cost=4) == cw.RefreshShopAction()
    assert shop(b, policy=policy, experience_cost=4) == cw.CloseShopAction()
    assert policy.decide_prep(after_shop(b, refreshes=1)) == exp_plan(2)
    assert policy.decide_prep(after_shop(b, deferred_ops=frozenset({"商店"}))) == cw.AdvanceBoardAction()


@pytest.mark.parametrize("hp", (1, 60, 100, None))
def test_hp_does_not_change_whole_level_cost(hp):
    b = board(stage="2-4", level=6, hp=hp, gold=20, exp=(0, 20))
    assert herta._exp_action(b, 4, frozenset()) == exp_plan(5)
    assert herta._exp_action(replace(b, gold=19), 4, frozenset()) is None


def test_experience_catch_up_and_recheck_cost_after_delay():
    b = board(slot("bench", 0), stage="2-1", level=5, gold=4)
    policy = herta.HertaAutonomousStrategy()
    assert policy.decide_prep(after_shop(b)) == exp_plan(1)
    assert herta._exp_action(replace(b, level=6, gold=100), 4, frozenset()) == exp_plan(1)
    b = replace(b, stage="2-4", level=6, exp=(20, 40), gold=19)
    assert policy.decide_prep(prep(b)) == cw.OpenShopAction()
    assert policy.decide_prep(after_shop(replace(b, stage="2-5", exp=(24, 40)))) == exp_plan(4)
    assert policy.decide_prep(prep(replace(b, stage="2-6", gold=100))) == cw.OpenShopAction()
    assert policy.decide_prep(after_shop(replace(b, stage="2-7", gold=100))) == exp_plan(5)
    assert policy.decide_prep(after_shop(replace(b, stage="2-7", level=7, gold=100))) == exp_plan(5)


def test_overclock_mapping_requires_confirmation_or_board_metadata():
    policy = herta.HertaAutonomousStrategy()
    b = board(slot("bench", 0), stage="1-6", level=5, final_node=None)
    assert policy.decide_prep(prep(b, mode="overclock", mode_confirmed=False)) == cw.OpenShopAction()
    assert policy.decide_prep(after_shop(b, mode="overclock", mode_confirmed=True)) == exp_plan(1)
    assert policy.decide_prep(after_shop(replace(b, final_node="3-5"), mode_confirmed=False)) == exp_plan(1)
    b = eight_targets(stage="3-5", level=9, capacity=9, final_node=None)
    assert policy.decide_prep(prep(b, mode="overclock", mode_confirmed=False)) == cw.OpenShopAction()
    assert policy.decide_prep(after_shop(b, mode="overclock", mode_confirmed=True)) == exp_plan(1)
    assert shop(replace(b, final_node="3-5"), price=0, experience_cost=4) == cw.CloseShopAction()
    assert shop(b, price=0) == cw.CloseShopAction()
    transition = (slot("front", 0, "桂乃芬", front=True, back=True),
                  slot("back", 0, "灵砂", front=False, back=True),
                  slot("front", 1, "瓦尔特", front=True, back=True),
                  slot("back", 1, "三月七", front=True, back=True))
    b = board(*transition, slot("bench", 0), stage="1-5", level=5)
    assert shop(b) == cw.RefreshShopAction()
    assert shop(replace(b, final_node="3-5")) == cw.CloseShopAction()


# 首领阵容、自然购买与追星

@pytest.mark.parametrize("stage,mode", [("1-9", "normal"), ("1-6", "overclock")])
@pytest.mark.parametrize("support, cost", [("知更鸟", 2), ("缇宝", 4), ("雪衣", 5)])
def test_first_boss_buys_and_protects_reserves_without_replacing_the_six(stage, mode, support, cost):
    current = opening_team(stage=stage, mode=mode)
    card = offer(support, cost, front=support != "缇宝", back=support == "缇宝")
    assert shop(replace(current, gold=cost), card) == cw.BuyShopOfferAction(card)
    reserve = slot("bench", 0, support, front=card.front, back=card.back)
    current = replace(current, slots=tuple(reserve if s.point == reserve.point else s for s in current.slots))
    built, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), current, mode=mode)
    assert not herta._boss_missing(built)
    assert rows(built) == ({"大黑塔", "花火", "星期日", "刻律德菈"}, {"白露", "瓦尔特"})
    assert herta._owned(built, support) == (reserve,)
    assert shop(built) == cw.CloseShopAction()


@pytest.mark.parametrize("stage, mode", [("1-9", "normal"), ("1-6", "overclock")])
def test_first_boss_deploys_components_before_refresh_and_uses_distinct_field_members(stage, mode):
    known = opening_team(stage=stage, mode=mode)
    assert shop(known) == cw.CloseShopAction()
    field_welt = next(s for s in known.field if s.unit.name == "瓦尔特")
    moved = herta._after_move(known, field_welt, known.empty_bench[0])
    action = herta.HertaAutonomousStrategy().decide_prep(prep(moved, mode=mode))
    assert isinstance(action, cw.MoveUnitAction) and action.source.unit.name == "瓦尔特"
    lower_star = replace(known.slots[0], unit=replace(known.slots[0].unit, stars=1))
    b = replace(known, slots=(lower_star, *known.slots[1:]))
    assert shop(b) == cw.CloseShopAction()
    missing = replace(known, slots=tuple(s for s in known.slots if not s.unit or s.unit.name not in {
        "星期日", "白露"
    }), used=4)
    assert shop(missing) == cw.RefreshShopAction()
    assert herta._search_targets(missing, formed=False, opening_done=True) == ({"星期日", "白露"}, 4)


def test_first_boss_still_needs_bailu_even_with_hyacine():
    b = opening_team(stage="1-9")
    b = replace(b, slots=tuple(replace(s, unit=replace(s.unit, name="风堇"))
                               if s.unit and s.unit.name == "白露" else s for s in b.slots))
    assert herta._search_targets(b, True, True) == ({"白露"}, 4)
    assert shop(b) == cw.RefreshShopAction()
    assert shop(replace(b, stage="2-1")) == cw.CloseShopAction()


@pytest.mark.parametrize("stage, final_node", [("1-9", "3-7"), ("1-6", "3-5")])
def test_first_boss_prioritizes_affordable_experience_then_can_refresh(stage, final_node):
    b = board(slot("front", 0, "花火", front=True, back=True),
              slot("bench", 0), stage=stage, level=5, exp=(16, 20), gold=49, final_node=final_node)
    policy = herta.HertaAutonomousStrategy()
    assert policy.decide_prep(prep(b, cached_shop=catalog(b))) == exp_plan(1)
    assert shop(b, experience_cost=4, policy=policy) == cw.CloseShopAction()
    assert policy.decide_prep(prep(b, cached_shop=catalog(b), deferred_ops=frozenset({"经验"}))) == cw.AdvanceBoardAction()
    assert shop(b, experience_cost=None, policy=policy) == cw.CloseShopAction()
    ready = replace(b, level=6, capacity=6, gold=6)
    assert shop(replace(ready, gold=5), policy=policy) == cw.CloseShopAction()
    assert shop(ready, experience_cost=None, policy=policy) == cw.RefreshShopAction()
    assert policy.decide_prep(prep(b, deferred_ops=frozenset({"经验", "商店"}))) == cw.AdvanceBoardAction()
    info, _ = trace_text(policy)
    assert "首领战复核" in info and "商店操作已延后" in info and "经验已延后" in info


def test_first_boss_full_bench_accepts_natural_merge_without_refreshing_for_upgrades():
    b = board(slot("front", 0, "大黑塔", front=True, back=False),
              slot("bench", 0, "大黑塔", front=True, back=False), stage="1-9", gold=6, level=6)
    assert not b.has_bench_space
    assert shop(b) == cw.CloseShopAction()
    core = offer("大黑塔", 2, front=True, back=False)
    assert shop(b, core) == cw.BuyShopOfferAction(core, merges=True)
    assert shop(replace(b, slots=(b.slots[0], slot("bench", 0, "花火", front=True, back=False)))) == cw.CloseShopAction()


@pytest.mark.parametrize("stage, level", [("1-2", 4), ("1-9", 6), ("2-4", 7), ("2-7", 8), ("3-7", 9)])
@pytest.mark.parametrize("name, cost", [
    ("大黑塔", 2), ("花火", 2), ("知更鸟", 2), ("雪衣", 5), ("刻律德菈", 1),
    ("千冶刃", 4), ("缇宝", 4), ("白露", 2), ("寒鸦", 4), ("星期日", 2),
    ("昔涟", 4), ("风堇", 4), ("赛飞儿", 3), ("瓦尔特", 1),
])
def test_shop_respects_stage_gates_with_one_space_and_exact_gold(stage, level, name, cost):
    b = board(slot("bench", 0), stage=stage, level=level, gold=cost)
    card = offer(name, cost, front=True, back=True)
    allowed = name != "昔涟" and (name != "风堇" or stage == "1-2")
    assert isinstance(shop(b, card), cw.BuyShopOfferAction) == allowed


@pytest.mark.parametrize("name, cost", [("真珠", 1), ("真珠", 5), ("开拓者", 3), ("卡芙卡", 5),
                                        ("景元", 1), ("镜流", 3), ("刃", 4),
                                        ("干冶·刃", 4), ("瓦尔特杨", 1)])
def test_transition_members_and_aliases_accept_legal_live_prices(name, cost):
    b = board(slot("bench", 0), stage="1-2", level=4, gold=cost)
    card = offer(name, cost, front=True, back=True)
    assert shop(b, card) == cw.BuyShopOfferAction(card)


@pytest.mark.parametrize("stage,level,final_node", [
    ("1-1", 3, "3-7"), ("1-2", 4, "3-7"), ("1-7", 5, "3-7"),
    ("1-9", 6, "3-7"), ("1-6", 6, "3-5"), ("2-1", 6, "3-7"), ("2-6", 7, "3-7"),
    ("2-7", 8, "3-7"), ("3-2", 8, "3-7"), ("3-5", 9, "3-5"), ("3-7", 9, "3-7"),
])
def test_formal_first_copy_precedes_herta_chase_at_all_levels(stage, level, final_node):
    core = slot("front", 0, "大黑塔", front=True, back=False, stars=2)
    b = board(core, slot("bench", 0), stage=stage, gold=4, capacity=level, exp=(0, 12), level=level, final_node=final_node)
    herta_card = offer("大黑塔", 2, 1, front=True, back=False)
    sparkle = offer("花火", 2, front=True, back=False)
    assert shop(b, herta_card, experience_cost=None) == cw.BuyShopOfferAction(herta_card)
    assert shop(b, sparkle, herta_card, experience_cost=None) == cw.BuyShopOfferAction(sparkle)
    capped = replace(core, unit=replace(core.unit, stars=3))
    assert shop(replace(b, slots=(capped, b.slots[1])), herta_card, price=None) == cw.BuyShopOfferAction(herta_card)


@pytest.mark.parametrize("lower,upper,price", [
    ("瓦尔特", "赛飞儿", 1), ("赛飞儿", "千冶·刃", 3),
])
def test_stage_substitutes_buy_and_keep_copies_until_two_stars_or_a_successor(lower, upper, price):
    reserve = slot("bench", 0, lower, front=True, back=True)
    duplicate = replace(reserve, point=slot("bench", 1).point, index=1)
    upgraded = replace(reserve, unit=replace(reserve.unit, stars=2))
    replacement = slot("bench", 2, upper, front=True, back=True)
    empty = slot("bench", 3)
    card = offer(lower, price, front=True, back=True)
    two_star = replace(card, cost=price * 3, stars=2)
    b = board(empty, level=7, capacity=1, gold=price * 3, stage="2-6")
    assert shop(b, card) == cw.BuyShopOfferAction(card)
    chasing = replace(b, slots=(reserve, empty, slot("bench", 4)))
    assert shop(chasing, card) == cw.BuyShopOfferAction(card)
    assert shop(chasing, two_star) == cw.BuyShopOfferAction(two_star)

    full = replace(b, slots=(reserve, duplicate))
    assert herta.disposable_bench(full, formed=True, overflow=True) == ()
    assert shop(full, card) == cw.BuyShopOfferAction(card, merges=True)
    assert shop(full, two_star) == cw.CloseShopAction()

    active = slot("front", 0, "虎克", front=True, back=False)
    capped = replace(b, slots=(active, upgraded, duplicate, empty), used=1)
    covered = replace(b, slots=(active, reserve, duplicate, replacement, empty), used=1)
    for stopped in (capped, covered):
        assert shop(stopped, card) == shop(stopped, two_star) == cw.CloseShopAction()
    assert herta.disposable_bench(capped, formed=True) == (duplicate,)
    assert set(herta.disposable_bench(covered, formed=True)) == {duplicate}

    on_field = replace(reserve, zone="back", point=slot("back", 0).point)
    awaiting_deployment = replace(b, used=1, slots=(on_field, upgraded, duplicate, empty))
    assert herta.disposable_bench(awaiting_deployment, formed=True) == (duplicate,)


@pytest.mark.parametrize("name, cost, stars", [
    ("丹恒饮月", 5, 1), ("丹恒·饮月", 5, 1), ("千冶刃", 5, 1), ("千冶刃", 4, 2),
    ("千冶刃", 11, 2), ("真珠", 6, 1), ("瓦尔特杨", 2, 1),
])
def test_special_cards_and_invalid_live_prices_are_rejected(name, cost, stars):
    b = board(slot("bench", 0), stage="1-2", level=4)
    assert shop(b, offer(name, cost, front=True, back=True, stars=stars)) == cw.CloseShopAction()


def test_full_bench_merge_caps_and_two_star_quotes():
    def team(name, stars):
        return board(*(slot("bench", i, name, stars=stars, front=True, back=False) for i in range(2)),
                     stage="1-2", level=5)

    one = offer("大黑塔", 2, front=True, back=False)
    two = offer("大黑塔", 6, stars=2, front=True, back=False)
    assert shop(team("大黑塔", 1), one) == cw.BuyShopOfferAction(one, merges=True)
    assert shop(team("大黑塔", 2), two) == cw.BuyShopOfferAction(two, merges=True)
    b = board(slot("bench", 0, "大黑塔", stars=2, front=True, back=False), slot("bench", 1), stage="1-2", level=5)
    assert shop(b, one) == cw.BuyShopOfferAction(one)
    assert shop(replace(b, slots=(team("大黑塔", 3).slots[0], b.slots[1])), one) == cw.BuyShopOfferAction(one)
    sparkle = offer("花火", 2, front=True, back=True)
    assert shop(team("花火", 1), sparkle) == cw.BuyShopOfferAction(sparkle, merges=True)
    b = replace(b, slots=(team("花火", 2).slots[0], b.slots[1]))
    assert shop(b, sparkle) == cw.CloseShopAction()
    blade = offer("千冶刃", 12, stars=2, front=True, back=True)
    assert shop(b, blade) == cw.BuyShopOfferAction(blade)
    blade = offer("千冶·刃", 4, front=True, back=True)
    assert shop(team("千冶刃", 1), blade) == cw.BuyShopOfferAction(blade)


def test_formed_shop_stops_pure_transition_and_only_buys_useful_role_upgrades():
    policy = herta.HertaAutonomousStrategy()
    b = opening_team()
    assert shop(b, offer("桂乃芬", 1, front=True, back=True), policy=policy) == cw.CloseShopAction()
    assert shop(b, offer("真珠", 5, front=False, back=True), policy=policy) == cw.CloseShopAction()
    assert shop(b, offer("翡翠", 5, front=False, back=True), policy=policy) == cw.CloseShopAction()
    missing_welt = replace(b, slots=tuple(s for s in b.slots if not s.unit or s.unit.name != "瓦尔特"))
    cipher = offer("赛飞儿", 3, front=False, back=True)
    assert shop(missing_welt, cipher, policy=policy) == cw.BuyShopOfferAction(cipher)
    missing_support = replace(b, slots=tuple(s for s in b.slots if not s.unit or s.unit.name not in {"白露", "星期日"}))
    sunday = offer("星期日", 2, 0, front=True, back=True)
    bailu = offer("白露", 2, 1, front=False, back=True)
    assert shop(missing_support, sunday, bailu, policy=policy) == cw.BuyShopOfferAction(bailu)


def test_full_bench_reads_natural_shop_and_sells_or_deploys_to_buy():
    policy = herta.HertaAutonomousStrategy()
    herta_card = offer("大黑塔", 2, front=True, back=False)
    front = slot("front", 0, "花火", front=True, back=True)
    junk = slot("bench", 0, "虎克", front=True, back=False)
    b = board(front, junk, stage="2-2", capacity=1)
    cached = catalog(b, herta_card)
    assert policy.decide_prep(prep(b)) == cw.SellUnitAction(junk)
    assert policy.decide_shop(cw.ShopSnapshot(b, 2, (herta_card,))) == cw.CloseShopAction()
    assert policy.decide_prep(prep(b, cached_shop=cached)) == cw.SellUnitAction(junk)
    assert policy.decide_prep(prep(b, cached_shop=cached, blocked_sales=frozenset({junk.point}))) == (
        cw.AdvanceBoardAction()
    )
    free = slot("bench", 0)
    assert policy.decide_prep(prep(replace(b, slots=(front, free)), cached_shop=cached)) == cw.OpenShopAction()
    sustain = slot("bench", 0, "真珠", front=False, back=True)
    empty_back = slot("back", 0)
    b = board(front, sustain, empty_back, stage="2-2", capacity=2)
    assert policy.decide_prep(prep(b, cached_shop=cached)) == cw.MoveUnitAction(sustain, empty_back)


# 8 级搜牌预算与终局升级

@pytest.mark.parametrize("stage, previous, final_node", [
    ("2-2", "2-1", "3-7"), ("3-5", "3-4", "3-7"), ("3-1", "2-5", "3-5"),
])
@pytest.mark.parametrize("missing", ("千冶·刃", "寒鸦"))
@pytest.mark.parametrize("price", (0, 2, 3))
def test_loss_search_rechecks_ten_gold_after_refresh_in_prep_and_shop(stage, previous, final_node, missing, price, policy):
    b = eight_targets(stage=stage, final_node=final_node, missing=missing, gold=10 + price)
    policy.mark_battle(previous)
    policy.record_node_result(node_result(None, "挑战结束"))
    assert policy.decide_prep(prep(b, cached_shop=catalog(b, price=price))) == cw.OpenShopAction()
    assert shop(b, price=price, policy=policy, experience_cost=4) == cw.RefreshShopAction()
    info, debug = trace_text(policy)
    assert "战败搜牌" in info and "预计剩余 10 金" in info and f"预算阈值={10 + price}" in debug
    low = replace(b, gold=b.gold - 1)
    assert policy.decide_prep(prep(low, cached_shop=catalog(low, price=price))) == cw.AdvanceBoardAction()
    assert shop(low, price=price, policy=policy, refreshes_used=1) == cw.CloseShopAction()
    card = offer(missing, 4, front=missing != "寒鸦", back=True)
    assert shop(replace(b, gold=4), card, price=price, policy=policy, refreshes_used=1) == cw.BuyShopOfferAction(card)


def test_loss_search_buys_both_then_rechecks_level_nine_and_ten(policy):
    policy.mark_battle("2-1")
    policy.record_node_result(node_result(None, "挑战结束"))
    both = eight_targets(stage="2-2", gold=12)
    missing = replace(both, slots=tuple(s for s in both.slots if not s.unit or s.unit.name not in herta.LEVEL_NINE_REQUIRED))
    assert policy.decide_prep(after_shop(replace(missing, level=7, gold=16))) == exp_plan(1)
    assert shop(missing, policy=policy, experience_cost=4) == cw.RefreshShopAction()
    blade = offer("千冶·刃", 4, front=True, back=True)
    hanya = offer("寒鸦", 4, 1, front=False, back=True)
    assert shop(replace(missing, gold=10), blade, policy=policy, refreshes_used=1) == cw.BuyShopOfferAction(blade)
    one = eight_targets(stage="2-2", gold=6, missing="寒鸦")
    assert shop(one, policy=policy, refreshes_used=1) == cw.CloseShopAction()
    assert shop(one, hanya, policy=policy, refreshes_used=1) == cw.BuyShopOfferAction(hanya)
    assert shop(replace(both, gold=2), policy=policy, refreshes_used=1, experience_cost=4) == cw.CloseShopAction()
    assert policy.decide_prep(after_shop(replace(both, gold=2), refreshes=1)) == cw.AdvanceBoardAction()
    assert policy.decide_prep(after_shop(both, refreshes=1)) == exp_plan(1)
    assert "千冶·刃和寒鸦已集齐" in trace_text(policy)[0]
    assert policy.decide_prep(after_shop(replace(both, level=9, gold=8), refreshes=1)) == exp_plan(1)


@pytest.mark.parametrize("stage, previous", (("2-6", "2-5"), ("3-6", "3-5")))
def test_loss_search_respects_restricted_nodes_and_shop_safety(stage, previous, policy):
    policy.mark_battle(previous)
    policy.record_node_result(node_result(None, "挑战结束"))
    b = eight_targets(stage=stage, missing="寒鸦", gold=40)
    assert shop(b, price=0, policy=policy) == cw.CloseShopAction()
    assert policy.decide_prep(after_shop(b)) == cw.AdvanceBoardAction()
    policy.mark_reward_node(stage)
    next_board = replace(b, stage="2-7" if stage == "2-6" else "3-7")
    assert shop(next_board, price=None, policy=policy) == cw.CloseShopAction()
    assert shop(replace(next_board, gold=None), policy=policy) == cw.CloseShopAction()
    assert shop(next_board, empty_columns=frozenset(range(4)), policy=policy) == cw.CloseShopAction()
    full = replace(next_board, slots=tuple(s for s in b.slots if s.occupied))
    assert shop(full, policy=policy, price=0) == cw.CloseShopAction()
    assert shop(next_board, policy=policy) == cw.RefreshShopAction()


@pytest.mark.parametrize("stage, previous", (("3-7", "3-6"), ("3-5", "3-4")))
@pytest.mark.parametrize("price", (0, 2))
def test_terminal_loss_search_only_reserves_the_cost_of_a_target(stage, previous, price, policy):
    policy.mark_battle(previous)
    policy.record_node_result(node_result(None, "挑战结束"))
    b = eight_targets(stage=stage, final_node=stage, missing="寒鸦", gold=4 + price)
    assert policy.decide_prep(prep(b, cached_shop=catalog(b, price=price))) == cw.OpenShopAction()
    assert shop(b, price=price, policy=policy) == cw.RefreshShopAction()
    assert "战败搜牌" not in trace_text(policy)[0]
    assert shop(replace(b, gold=b.gold - 1), price=price, policy=policy) == cw.CloseShopAction()


@pytest.mark.parametrize("stage, final_node", [("2-7", "3-7"), ("3-5", "3-7"), ("3-2", "3-5")])
@pytest.mark.parametrize("missing", ("千冶·刃", "寒鸦"))
def test_level_eight_searches_missing_first_copy_before_leveling(stage, final_node, missing):
    b = eight_targets(stage=stage, final_node=final_node, gold=56, missing=missing, exp=(0, 8))
    assert herta._search_targets(b, True, True) == ({missing}, 50)
    assert shop(replace(b, gold=55), experience_cost=4) == cw.CloseShopAction()
    assert shop(b, refreshes_used=5, experience_cost=4) == cw.RefreshShopAction()
    assert not herta._level_due(b)
    policy = herta.HertaAutonomousStrategy()
    assert policy.decide_prep(prep(b, cached_shop=catalog(b))) == cw.OpenShopAction()
    assert policy.decide_prep(prep(b, deferred_ops=frozenset({"商店"}))) == cw.AdvanceBoardAction()


@pytest.mark.parametrize("level, stage", [(6, "2-3"), (7, "2-5"), (8, "3-1"), (9, "3-4")])
@pytest.mark.parametrize("price", [0, 2])
def test_hp_never_changes_search_or_level_schedule(level, stage, price):
    for hp in (1, 60, 100, None):
        b = board(slot("bench", 0), stage=stage, level=level, hp=hp, gold=53 + price)
        expected_exp = exp_plan(1) if level != 8 and b.gold >= 54 else None
        assert herta._exp_action(b, 4, frozenset()) == expected_exp
        assert shop(b, price=price) == cw.CloseShopAction()
        expected = cw.RefreshShopAction() if level == 8 else cw.CloseShopAction()
        assert shop(replace(b, gold=54 + price), price=price) == expected


def test_level_eight_with_both_required_cards_stops_refresh_and_buys_natural_upgrades():
    complete = eight_targets(stage="2-7", gold=54)
    assert shop(complete, price=0) == cw.CloseShopAction()
    policy = herta.HertaAutonomousStrategy()
    assert policy.decide_prep(prep(complete, cached_shop=catalog(complete))) == exp_plan(1)
    snow = offer("雪衣", 5, front=True, back=False)
    assert shop(replace(complete, gold=5), snow) == cw.BuyShopOfferAction(snow)
    for name in herta._names(complete.slots) - {"大黑塔"}:
        card = offer(name, herta.HERTA_COSTS[name], front=True, back=True)
        assert shop(complete, card) == cw.BuyShopOfferAction(card)
        assert shop(replace(complete, gold=card.cost), card) == cw.BuyShopOfferAction(card)
        assert shop(replace(complete, gold=49 + card.cost), card, refreshes_used=1) == cw.BuyShopOfferAction(card)


@pytest.mark.parametrize("level", (6, 7, 8))
def test_herta_buys_natural_stage_and_final_upgrades_before_nine_within_budget(level):
    b = replace(opening_team(stage="3-2", level=level, capacity=level), gold=66)
    wind = slot("bench", 0, "风堇", front=False, back=True)
    b = replace(b, slots=tuple(wind if s.point == wind.point else s for s in b.slots))
    for name, cost, stars in (("花火", 2, 1), ("白露", 6, 2), ("星期日", 6, 2)):
        card = offer(name, cost, front=True, back=True, stars=stars)
        assert shop(b, card) == cw.BuyShopOfferAction(card)
        assert isinstance(shop(replace(b, gold=49 + cost), card), cw.BuyShopOfferAction)
        assert name not in herta._search_targets(b, formed=True, opening_done=True)[0]
    capped = replace(wind, unit=replace(wind.unit, stars=2))
    card = offer("风堇", 4, front=False, back=True)
    assert not isinstance(shop(replace(b, slots=tuple(capped if s == wind else s for s in b.slots)), card),
                          cw.BuyShopOfferAction)


@pytest.mark.parametrize("stage,mode", [("3-7", "normal"), ("3-5", "overclock")])
def test_terminal_eight_spends_principal_and_levels_only_with_both_cards_and_full_cost(stage, mode):
    b = eight_targets(stage=stage, final_node=stage, gold=8, missing="寒鸦", exp=(0, 8))
    policy = herta.HertaAutonomousStrategy()
    assert shop(b, refreshes_used=8, experience_cost=4) == cw.RefreshShopAction()
    assert shop(replace(b, gold=6)) == cw.RefreshShopAction()
    assert shop(replace(b, gold=5)) == cw.CloseShopAction()
    assert policy.decide_prep(prep(b, mode=mode, deferred_ops=frozenset({"商店"}))) == cw.AdvanceBoardAction()
    complete = eight_targets(stage=stage, final_node=stage, gold=8, exp=(0, 8))
    assert policy.decide_prep(after_shop(complete, mode=mode)) == exp_plan(2)
    assert shop(replace(complete, gold=7), experience_cost=4) == cw.RefreshShopAction()


@pytest.mark.parametrize("stage", ("3-5", "3-7"))
def test_terminal_shop_pauses_for_levels_in_order(stage):
    policy = herta.HertaAutonomousStrategy()
    b = eight_targets(missing="寒鸦", stage=stage, final_node=stage, gold=19, exp=(0, 8))
    card = offer("寒鸦", 4, front=False, back=True)
    assert shop(b, card, refreshes_used=1, experience_cost=4, policy=policy) == cw.BuyShopOfferAction(card)
    full = eight_targets(stage=stage, final_node=stage, gold=15, exp=(0, 8))
    assert shop(full, refreshes_used=1, policy=policy, experience_cost=4) == cw.CloseShopAction()
    assert policy.decide_prep(after_shop(full, refreshes=1)) == exp_plan(2)
    nine = replace(full, level=9, capacity=9, gold=7)
    assert policy.decide_prep(after_shop(nine, refreshes=1)) == cw.OpenShopAction()
    assert policy.decide_prep(after_shop(replace(nine, gold=8), refreshes=1)) == cw.OpenShopAction()
    policy.reset_match()
    assert policy.decide_prep(after_shop(replace(nine, gold=8))) == exp_plan(2)


@pytest.mark.parametrize("stage,final_node", [("3-4", "3-7"), ("3-7", "3-7"), ("3-5", "3-5")])
def test_level_nine_search_and_spending_principal_only_at_final_without_loss(stage, final_node):
    b = eight_targets(stage=stage, final_node=final_node, level=9, capacity=9, gold=7, exp=(0, 8))
    final = stage == final_node
    assert isinstance(shop(b), cw.RefreshShopAction) == final
    assert shop(replace(b, gold=6)) == cw.CloseShopAction()
    assert herta._exp_action(replace(b, gold=8), 4, frozenset()) == (exp_plan(2) if final else None)
    snow = offer("雪衣", 5, 1, front=True, back=False)
    sparkle = offer("花火", 2, front=True, back=False)
    assert shop(b, sparkle, snow, experience_cost=4) == cw.BuyShopOfferAction(snow)
    assert shop(b, sparkle) == cw.BuyShopOfferAction(sparkle)
    roster = finalized_board(snow=True, stage=stage, final_node=final_node, level=9, gold=2)
    assert shop(roster, sparkle) == cw.BuyShopOfferAction(sparkle)
    assert shop(replace(roster, gold=1), sparkle) == cw.CloseShopAction()


def test_terminal_uses_upgrade_budget_and_never_sells_one_star_finals():
    protected = tuple(slot("bench", i, name, front=True, back=True)
                      for i, name in enumerate(("雪衣", "千冶·刃", "缇宝", "星期日")))
    junk = slot("bench", len(protected), "虎克", front=True, back=False)
    front = slot("front", 0, "大黑塔", stars=2, front=True, back=False)
    b = board(front, *protected, junk, stage="3-7", capacity=1, level=9)
    state = cw.OverflowSnapshot(b.stage, b)
    policy = herta.HertaAutonomousStrategy()
    assert policy.decide_overflow(state) == cw.OverflowSellAction(junk)
    assert isinstance(policy.decide_overflow(replace(state, blocked_points=frozenset({junk.point}))),
                      cw.OverflowAbortAction)
    empty = replace(b, slots=(slot("bench", 0),), used=0, gold=2)
    assert shop(empty) == cw.CloseShopAction()
    assert shop(replace(empty, gold=3)) == cw.RefreshShopAction()


def test_formation_frees_full_bench_with_ranked_role_reserves():
    field = (slot("front", 0, "花火", front=True, back=True),
             slot("front", 1, "桂乃芬", front=True, back=True),
             slot("back", 0, "灵砂", front=False, back=True), slot("back", 1))
    bench = tuple(slot("bench", i, name, front=True, back=True, **gear) for i, (name, gear) in enumerate((
        ("瓦尔特", {}), ("赛飞儿", {}), ("翡翠", {}), ("白露", {}),
        ("那刻夏", {}), ("镜流", {}), ("缇宝", {}), ("雪衣", {"halo": True}),
        ("海瑟音", {"equipment": 1}),
    )))
    b = board(*field, *bench, stage="1-8", capacity=3, level=5, gold=43)
    policy = herta.HertaAutonomousStrategy()
    sales = herta.disposable_bench(b, formed=False)
    # 镜流与白露组成 2 云上五骁，保留镜流，仍可卖翡翠腾位。
    assert {s.unit.name for s in sales} == {"翡翠"}
    target = offer("大黑塔", 2, front=True, back=False)
    state = prep(b, cached_shop=catalog(b, target), deferred_ops=frozenset({"部署"}))
    sale = policy.decide_prep(state)
    assert isinstance(sale, cw.SellUnitAction) and sale.slot in sales
    b = replace(b, slots=tuple(herta._empty(s) if s == sale.slot else s for s in b.slots))
    assert shop(b, target, policy=policy) == cw.BuyShopOfferAction(target)


def test_formed_clears_replaced_bench_roles_while_higher_members_wait_to_deploy():
    b = opening_team(stage="1-8")
    replacements = (
        slot("bench", 0, "千冶·刃", front=False, back=True),
        slot("bench", 1, "寒鸦", front=False, back=True),
        slot("bench", 2, "瓦尔特", front=True, back=True),
        slot("bench", 3, "那刻夏", front=True, back=True),
    )
    field = tuple(s for s in b.field if s.unit.name not in ("瓦尔特", "刻律德菈"))
    b = board(*field, slot("back", 1), slot("back", 2), *replacements, slot("bench", 4), stage="1-8", capacity=6)
    policy = herta.HertaAutonomousStrategy()
    sales = herta.disposable_bench(b, formed=True)
    assert {s.unit.name for s in sales} == {"那刻夏"}
    assert policy.decide_prep(prep(b)) == cw.SellUnitAction(sales[0])
    assert policy.decide_prep(prep(b, inventory_items=("永动机", "蓄能帆"))) == cw.SellUnitAction(sales[0])


# 部署、换位与备战席保护

@pytest.mark.parametrize("stage,searching_opening", (("1-4", True), ("1-7", False)))
def test_transition_deployment_adds_express_without_breaking_existing_fleet(stage, searching_opening):
    core = slot("front", 0, "大黑塔", front=True, back=False)
    lead = slot("front", 1, "刻律德菈", front=False, back=True)
    junk = slot("front", 2, "虎克", front=True, back=False)
    march = slot("bench", 0, "三月七", front=True, back=False)
    spare = slot("bench", 1)
    b = board(core, lead, junk, slot("back", 0, "灵砂", front=False, back=True),
              slot("back", 1, "桂乃芬", front=True, back=True),
              slot("back", 2, "瓦尔特", front=True, back=True), march, spare,
              stage=stage, capacity=6, level=6)
    moves = herta.deployment(b, formed=False, searching_opening=searching_opening)
    assert len(moves) == 2 and moves[1][0] == march
    for source, target in moves:
        b = herta._after_move(b, source, target)
    assert herta._transition_value(herta._names(b.field), b.capacity)[0] == 2
    assert herta._names(b.field) >= {"桂乃芬", "灵砂", "瓦尔特", "三月七"}


def test_opening_deployment_hits_fleet_threshold_and_keeps_the_sustain():
    policy = herta.HertaAutonomousStrategy()
    lead = slot("front", 0, "刻律德菈", front=False, back=True)
    junk = slot("front", 1, "虎克", front=True, back=False)
    feixiao = slot("bench", 0, "飞霄", front=True, back=False)
    spare = slot("bench", 1)
    b = board(lead, junk, slot("back", 0, "娜塔莎", front=False, back=True),
              slot("back", 1, "桂乃芬", front=True, back=True), feixiao, spare,
              stage="1-3", capacity=4, level=4)
    stable, _ = deploy_to_stability(policy, b)
    assert not policy.opening_search_done and not policy.formation_reached
    assert herta._names(stable.field) >= {"桂乃芬", "娜塔莎", "飞霄"}


@pytest.mark.parametrize("members, incoming, expected", [
    (("桂乃芬", "灵砂", "娜塔莎"), "黑天鹅", {"桂乃芬", "娜塔莎", "黑天鹅"}),
    (("瓦尔特", "三月七", "灵砂"), "云璃", {"三月七", "灵砂", "云璃"}),
    (("桂乃芬", "椒丘", "灵砂", "瓦尔特", "三月七"), "娜塔莎", {"桂乃芬", "椒丘", "娜塔莎", "瓦尔特", "三月七"}),
])
def test_opening_deployment_maximizes_activations_then_uses_bond_priority(members, incoming, expected):
    field = tuple(slot("front" if i < 3 else "back", i % 3, name, front=True, back=True)
                  for i, name in enumerate(members))
    b = board(*field, slot("bench", 0, incoming, front=True, back=True), slot("bench", 1),
              stage="1-3", level=4, capacity=len(members))
    stable, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), b)
    assert herta._names(stable.field) == expected


def test_opening_deployment_can_stage_two_safe_swaps_from_fleet_to_dot():
    field = (slot("front", 0, "云璃", front=True, back=True),
             slot("back", 0, "灵砂", front=False, back=True),
             slot("back", 1, "娜塔莎", front=False, back=True))
    black_swan = slot("bench", 0, "黑天鹅", front=True, back=True)
    hysilens = slot("bench", 1, "海瑟音", front=True, back=True)
    b = board(*field, black_swan, hysilens, slot("bench", 2), stage="1-3", level=5, capacity=3)
    policy = herta.HertaAutonomousStrategy()
    assert herta.disposable_bench(b, formed=False) == ()
    failures = frozenset((hysilens.point, target.point) for target in field)
    assert herta.deployment(b, formed=False, failed_moves=failures) == ()
    stable, _ = deploy_to_stability(policy, b)
    assert herta._names(stable.field) == {"娜塔莎", "黑天鹅", "海瑟音"}
    assert policy.opening_search_done


@pytest.mark.parametrize("size", (3, 4))
def test_opening_deployment_can_complete_three_swaps_to_prioritize_dot(size):
    field = (slot("front", 0, "瓦尔特", front=True, back=True),
             slot("front", 1, "三月七", front=True, back=False),
             slot("back", 0, "灵砂", front=False, back=True),
             slot("back", 1, "云璃", front=False, back=True))[:size]
    reserves = (slot("bench", 0, "黑天鹅", front=True, back=False),
                slot("bench", 1, "海瑟音", front=True, back=True),
                slot("bench", 2, "娜塔莎", front=False, back=True))
    b = board(*field, *reserves, slot("bench", 3), stage="1-3", level=5, capacity=size)
    policy = herta.HertaAutonomousStrategy()
    if size == 4:
        assert herta._transition_value(herta._names(b.field), size)[0] == 2
    stable, _ = deploy_to_stability(policy, b)
    assert herta._names(stable.field) & herta.DOT == herta._names(reserves)
    assert stable.used == size and stable.front_count > 0
    assert policy.opening_search_done


def test_opening_deployment_moves_a_second_unit_to_front_before_withdrawing_the_only_front():
    core = slot("front", 0, "大黑塔", front=True, back=False)
    vacancy = slot("front", 1)
    guinaifen = slot("back", 0, "桂乃芬", front=True, back=True)
    b = board(core, vacancy, guinaifen, slot("back", 1, "海瑟音", front=False, back=True),
              slot("bench", 0, "娜塔莎", front=False, back=True), slot("bench", 1),
              stage="1-3", level=4, capacity=3)
    assert herta.deployment(b, formed=False) == ((guinaifen, vacancy),)
    stable, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), b)
    assert herta._names(stable.field) == {"桂乃芬", "海瑟音", "娜塔莎"}


@pytest.mark.parametrize("front_names,incoming,expected", [
    (("桂乃芬", "海瑟音"), "娜塔莎", {"桂乃芬", "海瑟音", "娜塔莎"}),
    (("云璃",), "灵砂", {"云璃", "灵砂"}),
])
def test_opening_swaps_bailu_for_a_sustain_that_activates_a_bond(front_names, incoming, expected):
    field = tuple(slot("front", i, name, front=True, back=False) for i, name in enumerate(front_names))
    bailu = slot("back", 0, "白露", front=False, back=True)
    reserve = slot("bench", 0, incoming, front=False, back=True)
    b = board(*field, bailu, reserve, slot("bench", 1), stage="1-7", level=5, capacity=len(field) + 1)
    stable, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), b)
    assert herta._names(stable.field) == expected
    assert herta._owned(stable, "白露")[0].zone == "bench"


def test_opening_express_component_yields_to_successor_at_reward_cleanup():
    welt = slot("bench", 0, "瓦尔特", front=False, back=True)
    blade = slot("bench", 1, "千冶·刃", front=False, back=True)
    b = board(slot("front", 0, "三月七", front=True, back=False), slot("back", 0),
              welt, blade, slot("bench", 2), stage="1-7", level=5, capacity=2)
    assert welt not in herta.disposable_bench(b, formed=False)
    stable, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), b)
    assert herta._names(stable.field) == {"三月七", "瓦尔特"}
    stable, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), replace(b, stage="1-8"))
    assert herta._names(stable.field) == {"三月七", "千冶·刃"}
    assert herta._owned(stable, "瓦尔特") == (welt,)


def test_opening_keeps_a_higher_priority_first_tier_component_while_a_lower_bond_is_active():
    field = (slot("front", 0, "云璃", front=True, back=True),
             slot("back", 0, "灵砂", front=False, back=True),
             slot("back", 1, "娜塔莎", front=False, back=True))
    black_swan = slot("bench", 0, "黑天鹅", front=True, back=True)
    free = slot("bench", 1)
    b = board(*field, black_swan, free, stage="1-3", level=4, capacity=3)
    assert herta.disposable_bench(b, formed=False) == ()
    card = offer("黑天鹅", 1, front=True, back=True)
    assert shop(replace(b, slots=(*field, free)), card) == cw.BuyShopOfferAction(card)


def test_deployment_keeps_sustain_and_uses_expected_opening_and_final_rows():
    policy = herta.HertaAutonomousStrategy()
    early = opening_team(stage="1-9")
    lead = next(s for s in early.field if s.unit.name == "刻律德菈")
    messy = herta._after_move(early, lead, early.empty_bench[0])
    built, _ = deploy_to_stability(policy, messy)
    assert rows(built) == ({"大黑塔", "花火", "星期日", "刻律德菈"}, {"白露", "瓦尔特"})


def rows(b):
    return tuple(herta._names(tuple(s for s in b.field if s.zone == zone)) for zone in ("front", "back"))


@pytest.mark.parametrize("capacity", [7, 8, 9, 10])
def test_population_lineup_follows_capacity_at_fixed_level(capacity):
    policy = herta.HertaAutonomousStrategy()
    b = opening_team(stage="3-2", level=7, capacity=capacity)
    reserves = ("知更鸟", "寒鸦", "千冶·刃", "雪衣", "缇宝")
    b = replace(b, slots=(*b.field, *(slot("back", i) for i in range(2, 6)),
                          *(slot("bench", i, name, front=name in ("知更鸟", "雪衣"), back=True)
                            for i, name in enumerate(reserves)), slot("bench", 5), slot("bench", 6)))
    built, _ = deploy_to_stability(policy, b)
    expected = {
        7: (("大黑塔", "花火", "星期日", "知更鸟"), ("刻律德菈", "千冶·刃", "白露")),
        8: (("大黑塔", "花火", "星期日", "知更鸟"), ("刻律德菈", "白露", "寒鸦", "千冶·刃")),
        9: (("大黑塔", "花火", "雪衣", "知更鸟"), ("刻律德菈", "白露", "寒鸦", "千冶·刃", "星期日")),
        10: (("大黑塔", "花火", "雪衣", "知更鸟"), ("刻律德菈", "白露", "寒鸦", "千冶·刃", "缇宝", "星期日")),
    }
    assert built.used == capacity
    assert tuple(tuple(s.unit.name for s in built.field if s.zone == zone)
                 for zone in ("front", "back")) == expected[capacity]
    assert herta._search_targets(built, True, True) == (set(), 0)


@pytest.mark.parametrize("name,front,back", [
    *((n, True, False) for n in ("大黑塔", "花火", "知更鸟", "雪衣")),
    *((n, False, True) for n in ("白露", "寒鸦", "赛飞儿")),
    *((n, True, True) for n in ("缇宝", "星期日", "刻律德菈", "瓦尔特杨", "千冶刃")),
])
def test_herta_deployment_roles_override_card_markers(name, front, back):
    unit = cw.Unit(name, not front, not back)
    assert herta._can_use_zone(unit, "front") == front
    assert herta._can_use_zone(unit, "back") == back


def test_herta_partner_marker_only_discounts_confirmed_occupied_slots():
    point = (1100, ui.BACK_Y)
    frame = SimpleNamespace(back_row=lambda: (900, 1100), slot_occupied=lambda p: p[1] == ui.BACK_Y,
                            front_markers=set(), fixed_partner=lambda p: p == point)
    slots = ui.Frame.field_slots(frame)
    assert slots[-1].fixed_partner and slots[-1].blocked and not slots[-2].fixed_partner
    b = board(*slots, capacity=8, level=7)
    assert herta._capacity(b) == 7 and (b.used, b.capacity) == (2, 8)
    assert herta._capacity(replace(b, slots=(*slots[:-1], replace(slots[-1], fixed_partner=False)))) == 8


@pytest.mark.parametrize("extra", [False, True])
def test_herta_partner_preserves_real_extra_population_and_sunday(extra):
    b = finalized_board(level=9, snow=True, gold=1, stage="3-7", exp=(0, 80))
    sunday = herta._owned(b, "星期日")[0]
    npc = replace(slot("back", 6), occupied=True, blocked=True, fixed_partner=True)
    tibao = slot("back", 4, "缇宝", front=False, back=True)
    b = replace(b, used=10, capacity=10 + extra,
                slots=tuple(tibao if s == sunday else replace(s, unit=sunday.unit, occupied=True)
                            if s == b.empty_bench[0] else s for s in b.slots) + (npc,))
    policy = herta.HertaAutonomousStrategy()
    built, _ = deploy_to_stability(policy, b)
    assert built.used == built.capacity == 10 + extra and npc in built.field
    assert herta._owned(built, "星期日")[0].index == 4 + extra
    assert ("缇宝" in rows(built)[1]) == extra
    assert herta._chase_tribbie(b) == extra
    policy._finish_leveling(b, 4)
    assert policy._fillers_released == (not extra)


@pytest.mark.parametrize("capacity,front,back,reserves,expected_front,expected_back", [
    (6, "大黑塔 瓦尔特 星期日 刻律德菈", "赛飞儿 白露", "寒鸦 知更鸟",
     "大黑塔 知更鸟 星期日 刻律德菈", "赛飞儿 白露"),
    (6, "大黑塔 瓦尔特 星期日 刻律德菈", "赛飞儿 白露", "寒鸦",
     "大黑塔 星期日 刻律德菈", "赛飞儿 白露 寒鸦"),
    (6, "大黑塔 花火 星期日 刻律德菈", "赛飞儿 风堇", "知更鸟 寒鸦",
     "大黑塔 花火 星期日 刻律德菈", "赛飞儿 风堇"),
    (6, "大黑塔 花火 星期日 刻律德菈", "赛飞儿", "雪衣 缇宝 知更鸟",
     "大黑塔 花火 星期日 雪衣", "赛飞儿 刻律德菈"),
    (7, "大黑塔 花火 星期日", "刻律德菈 赛飞儿 白露", "缇宝 雪衣",
     "大黑塔 花火 星期日 雪衣", "刻律德菈 赛飞儿 白露"),
    (8, "大黑塔 花火 刻律德菈 知更鸟", "白露 寒鸦 千冶·刃 星期日", "",
     "大黑塔 花火 星期日 知更鸟", "刻律德菈 白露 寒鸦 千冶·刃"),
    (8, "大黑塔 花火 星期日 知更鸟", "白露 - - 刻律德菈", "赛飞儿 缇宝 雪衣 瓦尔特",
     "大黑塔 花火 雪衣 知更鸟", "白露 刻律德菈 星期日 缇宝"),
    (8, "大黑塔 花火 星期日 知更鸟", "白露 赛飞儿 - 刻律德菈", "缇宝 雪衣 瓦尔特",
     "大黑塔 花火 雪衣 知更鸟", "白露 刻律德菈 星期日 赛飞儿"),
    (8, "大黑塔 花火", "白露 寒鸦 千冶·刃 刻律德菈", "赛飞儿 瓦尔特",
     "大黑塔 花火 刻律德菈 瓦尔特", "白露 寒鸦 千冶·刃 赛飞儿"),
    (9, "大黑塔 花火 - 知更鸟", "刻律德菈 白露 寒鸦 千冶·刃 星期日 赛飞儿", "瓦尔特",
     "大黑塔 花火 星期日 知更鸟", "刻律德菈 白露 寒鸦 千冶·刃 赛飞儿"),
    (10, "大黑塔 花火 - 知更鸟", "刻律德菈 白露 寒鸦 千冶·刃 - 星期日", "瓦尔特 赛飞儿",
     "大黑塔 花火 星期日 知更鸟", "刻律德菈 白露 寒鸦 千冶·刃 赛飞儿 瓦尔特"),
])
def test_herta_deploys_by_duties_then_roster_then_front(capacity, front, back, reserves, expected_front, expected_back):
    slots = []
    for zone, names, total in (("front", front, 4), ("back", back, 6), ("bench", reserves, 8)):
        for i, name in enumerate(names.split() + ["-"] * (total - len(names.split()))):
            slots.append(slot(zone, i, name, front=name != "风堇", back=True) if name != "-" else slot(zone, i))
    b = board(*slots, level=capacity, capacity=capacity, stage="3-1", gold=0)
    built, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), b)
    assert rows(built) == (set(expected_front.split()), set(expected_back.split()))
    if "刻律德菈" in expected_back.split():
        assert next(s for s in built.field if s.zone == "back" and s.index == 0).unit.name == "刻律德菈"
    assert built.used == capacity
    assert herta.deployment(built, formed=True) == ()


def test_full_eight_reorders_rear_lead_without_changing_front():
    b = finalized_board(stage="2-7")
    back = [s for s in b.field if s.zone == "back"]
    previous = {s.point: back[(i + 1) % 4].unit for i, s in enumerate(back)}
    b = replace(b, slots=tuple(replace(s, unit=previous[s.point]) if s.point in previous else s for s in b.slots))
    built, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), b)
    assert [s.unit.name for s in built.field if s.zone == "back"] == list(herta.FINAL_BACK[:4])
    assert tuple(s for s in b.field if s.zone == "front") == tuple(s for s in built.field if s.zone == "front")


def test_rear_lead_reordered_during_transition_and_rechecked_before_battle():
    task = SimCurrencyWars("normal")
    b = board(*(slot("front", i, name, front=True, back=False)
                for i, name in enumerate(("大黑塔", "花火", "知更鸟", "雪衣"))),
              slot("back", 0, "白露", front=False, back=True),
              slot("back", 1, "刻律德菈", front=True, back=True),
              slot("back", 2), slot("bench", 0), level=6, capacity=6, stage="1-5")
    task.board = task.last_board = b
    frame = task.screen(cw.Page.BOARD)
    assert task._advance_autonomous_board(frame) is frame
    assert task._advance_autonomous_board(frame) is frame
    assert b.stage in task._fight_returns
    plan = task.autonomous_strategy.decide_battle(b, frozenset(), can_retry=False, returned_to_prep=True)
    assert "刻律德菈未站后台1号位" in plan.warning and not plan.blocked
    assert not task.events
    for source, target in herta.deployment(b, formed=False):
        b = herta._after_move(b, source, target)
    assert next(s.unit.name for s in b.field if s.zone == "back" and s.index == 0) == "刻律德菈"
    assert not herta.deployment(b, formed=False)


def test_herta_partner_does_not_hide_missing_front_or_population():
    task = SimCurrencyWars("normal")
    start = opening_team(stage="2-4", level=7, capacity=8)
    npc = replace(slot("back", 6), occupied=True, blocked=True, fixed_partner=True)
    robin = slot("bench", 0, "知更鸟", front=True, back=False)
    task.last_board = task.board = replace(start, slots=(*start.slots[:-4], npc, robin, *start.empty_bench[1:]), used=7)
    frame = task.screen(cw.Page.BOARD)
    assert task._advance_autonomous_board(frame) is frame
    assert task._advance_autonomous_board(frame) is frame
    assert start.stage in task._fight_returns
    plan = task.autonomous_strategy.decide_battle(task.board, frozenset(), can_retry=False, returned_to_prep=True)
    assert "仍可补至 7 人" in plan.warning and not plan.blocked
    built, _ = deploy_to_stability(task.autonomous_strategy, task.board)
    assert built.used == built.capacity == 8 and npc in built.field
    assert rows(built) == ({"大黑塔", "花火", "星期日", "知更鸟"}, {"刻律德菈", "瓦尔特", "白露"})
    back = next(s for s in built.slots if s.zone == "back" and not s.occupied)
    sunday = herta._owned(built, "星期日")[0]
    task.last_board = task.board = herta._after_move(built, sunday, back)
    frame = task.screen(cw.Page.BOARD)
    assert task._advance_autonomous_board(frame).page == cw.Page.BATTLE
    plan = task.autonomous_strategy.decide_battle(task.board, frozenset(), can_retry=False, returned_to_prep=True)
    assert "出战前站位未达标" in plan.warning and not plan.blocked


def test_herta_shop_first_copies_share_tier_and_recheck_after_each_purchase():
    b = board(slot("front", 0, "大黑塔", front=True, back=False, stars=None),
              slot("bench", 0), slot("bench", 1), stage="2-7", gold=54)
    blade = offer("千冶·刃", 4, 1, front=False, back=True)
    core = offer("大黑塔", 2, 2, front=True, back=False)
    assert shop(b, core, blade, refreshes_used=1) == cw.BuyShopOfferAction(blade)
    assert shop(replace(b, gold=50), core, refreshes_used=1) == cw.BuyShopOfferAction(core)
    robin = offer("知更鸟", 2, 0, front=True, back=False)
    sparkle = offer("花火", 2, 1, front=True, back=False)
    assert shop(replace(b, capacity=6, level=6), sparkle, robin, core) == cw.BuyShopOfferAction(robin)
    assert shop(replace(b, capacity=9, level=9), core, blade) == cw.BuyShopOfferAction(blade)
    full = board(*(slot("bench", i, "大黑塔", front=True, back=False) for i in range(2)))
    assert shop(full, blade, core) == cw.BuyShopOfferAction(core, merges=True)


def test_herta_shop_supersedes_conflicting_star_but_keeps_sale_blocked(monkeypatch):
    task = SimCurrencyWars("normal")
    policy = task.autonomous_strategy
    main = slot("front", 0, "大黑塔", front=True, back=False, stars=3)
    spare = slot("bench", 0, "大黑塔", front=True, back=False)
    task.board = board(main, spare, slot("bench", 1), stage="3-6")
    task.star_review.confirmed = True
    card = offer("大黑塔", 2, front=True, back=False)
    assert shop(task.board, replace(card, cost=3), policy=policy, runner=task) == cw.CloseShopAction()
    assert task.star_review.confirmed
    assert shop(task.board, card, policy=policy, runner=task, unavailable_columns=frozenset({0})) == cw.CloseShopAction()
    assert task.star_review.confirmed
    assert shop(task.board, card, policy=policy, runner=task) == cw.BuyShopOfferAction(card)
    assert not task.star_review.confirmed
    monkeypatch.setattr(runtime.StrategyRunner, "_read_board", lambda self, f, **kw: (f, task.board))
    monkeypatch.setattr(task, "_observe", lambda: task.screen(cw.Page.BOARD))
    monkeypatch.setattr(task, "_card_stars", lambda f, s: s.unit.stars)
    frame, uncertain = CurrencyWars._read_board(task, task.screen(cw.Page.BOARD))
    assert not task._core_sale_ready(frame, spare)
    assert not herta.disposable_bench(uncertain, formed=True)
    assert not herta._needs_upgrade(uncertain, "大黑塔")
    assert shop(uncertain, card, policy=policy, runner=task) == cw.BuyShopOfferAction(card)
    task.board = board(main, spare, slot("bench", 1, "大黑塔", front=True, back=False), stage="3-6")
    _, full = CurrencyWars._read_board(task, task.screen(cw.Page.BOARD))
    assert not full.has_bench_space
    assert shop(full, card, policy=policy, runner=task) == cw.BuyShopOfferAction(card, merges=True)
    assert not herta.disposable_bench(full, formed=True)
    task._reset_match_state()
    assert task.star_review.offer_stage is None and not task.star_review.conflict


@pytest.mark.parametrize("capacity", [9, 10])
@pytest.mark.parametrize("full_bench", [False, True])
def test_snow_replaces_tibao_and_sunday_stays_in_back(capacity, full_bench):
    initial = finalized_board(level=9)
    tibao = herta._owned(initial, "缇宝")[0]
    assert not tibao.unit.front and tibao.unit.back and "缇宝" in herta.HERTA_LINEUP.guide_front
    if capacity == 10:
        cipher = slot("back", 4, "赛飞儿", front=False, back=True)
        sunday = slot("back", 5, "星期日", front=True, back=True)
        initial = replace(initial, capacity=10, used=10, slots=(*initial.slots[:8], cipher, sunday, *initial.slots[-2:]))
    snow = slot("bench", 0, "雪衣", front=True, back=False)
    space = slot("bench", 1, "虎克", front=True, back=False) if full_bench else slot("bench", 1)
    b = replace(initial, slots=(*initial.slots[:-2], snow, space))
    policy = herta.HertaAutonomousStrategy()
    if full_bench:
        assert policy.decide_prep(prep(b)) == cw.SellUnitAction(space)
    built, _ = deploy_to_stability(policy, b)
    assert rows(built)[0] == set(herta.FINAL_FRONT)
    assert built.used == capacity
    assert herta._owned(built, "星期日")[0].index == capacity - 5
    parked = herta._owned(built, "缇宝")[0]
    assert parked.zone == ("bench" if capacity == 9 else "back")
    if capacity == 10:
        assert parked.index == 4


def test_front_lead_stays_when_owned_supports_are_benched_or_the_handoff_has_failed():
    core = slot("front", 0, "大黑塔", front=True, back=False, stars=2)
    sparkle = slot("front", 1, "花火", front=True, back=False)
    lead = slot("front", 2, "刻律德菈", front=False, back=True, equipment=1)
    vacancy = slot("front", 3)
    rear = slot("back", 0)
    bailu = slot("back", 1, "白露", front=False, back=True)
    robin = slot("bench", 0, "知更鸟", front=True, back=False)
    sunday = slot("bench", 1, "星期日", front=True, back=True)
    current = board(core, sparkle, lead, vacancy, rear, bailu, robin, sunday, slot("bench", 2),
                    stage="2-1", level=7, capacity=7)
    assert not herta._can_move(current, lead, rear)
    staged = herta._after_move(current, robin, vacancy)
    failures = frozenset({(sunday.point, lead.point), (sunday.point, rear.point)})
    assert not any(source == lead and target.zone == "back" for source, target in
                   herta.deployment(staged, formed=True, failed_moves=failures))
    assert herta.deployment(staged, formed=True) == ((lead, rear), (sunday, herta._empty(lead)))


def test_front_cutover_only_counts_unblocked_seats():
    b = finalized_board(level=9, snow=True)
    blank = slot("front", 4)
    extra = replace(b, slots=(*b.slots, blank))
    assert not herta._front_ready(extra)
    assert herta._front_ready(replace(extra, slots=(*b.slots, replace(blank, blocked=True))))


def test_two_step_substitution_preserves_aoe_combo_and_last_sustain():
    early = opening_team(stage="1-9")
    rear = next(s for s in early.field if s.unit.name == "瓦尔特")
    blade = slot("bench", 0, "千冶·刃", front=False, back=True)
    removed = tuple(s for s in early.slots if s.point != blade.point)
    b = replace(early, slots=(*removed, blade))
    policy = herta.HertaAutonomousStrategy()
    action = policy.decide_prep(prep(b))
    assert action.source.point == rear.point and action.target.zone == "bench"
    assert action.hold_step and len(action.remaining) == 1
    second, target = action.remaining[0]
    assert second.point == blade.point and target.point == rear.point and not target.occupied
    snapshot = herta._after_move(b, action.source, action.target)
    pending = runtime.next_deployment_move(snapshot, action.remaining)
    assert isinstance(pending, cw.MoveUnitAction) and pending.source.point == blade.point
    lost_slot = herta._after_move(snapshot, blade, target)
    assert runtime.next_deployment_move(lost_slot, action.remaining) is None

    snow = slot("bench", 0, "雪衣", front=True, back=False)
    herta_and_welt = tuple(s for s in early.field if s.unit.name in {"大黑塔", "瓦尔特"})
    b = board(*herta_and_welt, snow, slot("front", 1), slot("bench", 1), stage="3-7", capacity=2, level=9)
    protected_aoe, _ = deploy_to_stability(policy, b)
    assert herta._names(protected_aoe.field) == {"大黑塔", "瓦尔特"}
    sole_sustain = slot("front", 1, "灵砂", front=True, back=True)
    b = board(herta_and_welt[0], sole_sustain, snow, slot("bench", 1), stage="3-7", capacity=2, level=9)
    assert policy.decide_prep(prep(b, experience_cost=None)) == cw.OpenShopAction()

    early = opening_team(stage="2-7", level=6, capacity=6)
    hyacine = slot("bench", 0, "风堇", front=False, back=True)
    slots = tuple(hyacine if s.point == hyacine.point else s for s in early.slots)
    upgraded, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), replace(early, slots=slots))
    assert "白露" in herta._names(upgraded.field) and "风堇" not in herta._names(upgraded.slots)
    assert len(herta._names(upgraded.field) & herta.COMBO) == 3


def test_geared_welt_requires_a_detail_read_before_the_replacement():
    b = opening_team(stage="1-9")
    welt = next(s for s in b.field if s.unit.name == "瓦尔特")
    geared = replace(welt, unit=replace(welt.unit, equipment=2))
    blade = slot("bench", 0, "千冶·刃", front=False, back=True)
    b = replace(b, slots=tuple(geared if s == welt else blade if s.point == blade.point else s for s in b.slots))
    policy = herta.HertaAutonomousStrategy()
    assert policy.decide_prep(prep(b, disassembly_tool_ready=True)) == cw.RunEquipAction(geared)
    move = policy.decide_prep(prep(b, worn_gear=((geared.point, ("追逐星辰", "星航履")),)))
    assert isinstance(move, cw.MoveUnitAction) and move.source == geared and move.hold_step


@pytest.mark.parametrize("stage", ("1-4", "2-3"))
def test_population_guard_protects_outsider_until_distinct_deployable_reserve_arrives(stage):
    first = slot("front", 0, "灵砂", front=True, back=True)
    second = slot("back", 0)
    last = slot("bench", 0, "虎克", front=True, back=True)
    duplicate = slot("bench", 1, "灵砂", front=True, back=True)
    locked = slot("bench", 2, "青雀", front=True, back=True)
    b = board(first, second, last, duplicate, replace(locked, blocked=True), stage=stage, level=4, capacity=2)
    policy = herta.HertaAutonomousStrategy()
    assert last not in herta.disposable_bench(b, formed=stage == "2-3", overflow=True)
    assert policy.decide_overflow(cw.OverflowSnapshot(stage, b)) == cw.OverflowSellAction(duplicate)
    cleared = replace(b, slots=tuple(herta._empty(s) if s == duplicate else s for s in b.slots))
    assert policy.decide_overflow(cw.OverflowSnapshot(stage, cleared)) == cw.OverflowMoveAction(last, second)
    filled, _ = deploy_to_stability(policy, b)
    assert filled.used == filled.capacity
    room = replace(b, slots=(*b.slots[:-1], locked))
    assert last in herta.disposable_bench(room, formed=stage == "2-3")


def test_protected_reserves_fill_back_row_in_priority_order():
    b = finalized_board(level=8)
    reserves = tuple(slot("bench", i, name, front=False, back=True)
                     for i, name in enumerate(("瓦尔特", "赛飞儿")))
    b = replace(b, used=7, slots=(*(herta._empty(s) if s.unit and s.unit.name == "寒鸦" else s
                                  for s in b.slots if s.zone != "bench"), *reserves, slot("bench", 2)))
    assert herta._retained_reserves(b, herta._names(b.slots)) == {s.point for s in reserves}
    assert herta._population_plan(b, frozenset())[0][0] == reserves[1]
    built, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), b)
    assert "赛飞儿" in rows(built)[1] and "星期日" in rows(built)[0]
    assert "瓦尔特" not in rows(built)[1]


def test_formed_sale_protects_unreplaced_bench_roles_but_sells_equipped_outsiders():
    policy = herta.HertaAutonomousStrategy()
    early = opening_team()
    shop(early, policy=policy)
    bailu = slot("bench", 0, "白露", front=False, back=True)
    healer = slot("bench", 1, "灵砂", front=False, back=True)
    dot = slot("bench", 2, "卡芙卡", front=True, back=True)
    geared = slot("bench", 3, "桂乃芬", front=True, back=True, equipment=1)
    field = tuple(s for s in early.field if s.unit.name != "白露")
    b = board(*field, bailu, healer, dot, geared, capacity=len(field))
    state = cw.OverflowSnapshot(b.stage, b)
    assert policy.decide_overflow(state) == cw.OverflowSellAction(dot)
    known = replace(state, blocked_points=frozenset({dot.point}), worn_gear=((geared.point, ("生命之环",)),))
    assert policy.decide_overflow(known) == cw.OverflowSellAction(geared, allow_equipped=True)
    hyacine = slot("back", 2, "风堇", front=False, back=True)
    b = board(*field, hyacine, healer, geared, capacity=len(field) + 1)
    assert policy.decide_prep(prep(b)) == cw.SellUnitAction(healer)
    after_sale = replace(b, slots=tuple(herta._empty(s) if s == healer else s for s in b.slots))
    assert policy.decide_prep(prep(after_sale)) == cw.RunEquipAction(geared)
    assert policy.decide_prep(prep(b, worn_gear=known.worn_gear)) == cw.SellUnitAction(healer)


@pytest.mark.parametrize("stage,final_node", [
    ("1-1", "3-7"), ("1-2", "3-7"), ("1-3", "3-7"), ("1-7", "3-7"), ("1-5", "3-5"),
])
def test_opening_full_bench_keeps_highest_tag_and_only_sells_one_reserve(stage, final_node):
    field = (slot("front", 0, "花火", front=True, back=False),
             slot("back", 0, "虎克", front=False, back=True))
    # 海瑟音同时属于奇兽花园和持续伤害。花火是追星副本，主卡在场。
    names = ("海瑟音", "景元", "万敌", "云璃", "三月七", "花火", "素裳")
    bench = tuple(slot("bench", i, name, front=True, back=True) for i, name in enumerate(names))
    policy = herta.HertaAutonomousStrategy()
    for end in range(len(bench), 0, -1):
        b = board(*field, *bench[:end], stage=stage, final_node=final_node, capacity=2)
        lowest = bench[end - 1]
        assert herta.disposable_bench(b, formed=False, include_field=True) == (lowest,)
        assert policy.decide_prep(prep(b)) == cw.SellUnitAction(lowest)
        for optional in (False, True):
            assert policy.decide_overflow(cw.OverflowSnapshot(stage, b, optional=optional)) == cw.OverflowSellAction(lowest)


def test_one_three_keeps_jiaoqiu_by_selling_bailu_copy_before_robin_copy():
    front = tuple(slot("front", i, name, front=True, back=name in ("星期日", "海瑟音"))
                  for i, name in enumerate(("星期日", "长夜月", "海瑟音", "那刻夏")))
    back = (slot("back", 0, "瓦尔特", front=False, back=True), *(slot("back", i) for i in range(1, 6)))
    names = ("缇宝", "花火", "知更鸟", "刻律德菈", "椒丘", "白露", "知更鸟", "桂乃芬", "白露")
    bench = tuple(slot("bench", i, name, front=name not in ("缇宝", "刻律德菈", "白露"),
                       back=name not in ("花火", "知更鸟")) for i, name in enumerate(names))
    b = board(*front, *back, *bench, stage="1-3", level=5, capacity=5, gold=12)
    policy = herta.HertaAutonomousStrategy()
    assert policy.decide_prep(prep(b)) == cw.SellUnitAction(bench[8])
    for optional in (False, True):
        assert policy.decide_overflow(cw.OverflowSnapshot(b.stage, b, optional=optional)) == cw.OverflowSellAction(bench[8])
    assert herta.disposable_bench(b, formed=False, blocked_points=frozenset({bench[8].point})) == (bench[6],)
    deployed, _ = deploy_to_stability(policy, b)
    assert herta._transition_value(herta._names(deployed.field), 5)[0] == 6
    assert len(herta._owned(deployed, "知更鸟")) == 2
    assert len(herta._owned(deployed, "白露")) == 1


def test_opening_clears_all_unprotected_rewards_with_space_and_keeps_chase_copy():
    front = slot("front", 0, "花火", front=True, back=False)
    back = slot("back", 0, "白露", front=False, back=True)
    copy = slot("bench", 0, "白露", front=False, back=True)
    junk = tuple(slot("bench", i, name, front=True, back=True) for i, name in enumerate(("虎克", "素裳"), 1))
    b = board(front, back, copy, *junk, slot("bench", 3), stage="1-3", level=5, capacity=2)
    policy = herta.HertaAutonomousStrategy()
    for _ in junk:
        action = policy.decide_prep(prep(b, has_uncollected_rewards=True))
        assert isinstance(action, cw.SellUnitAction) and action.slot in junk
        b = replace(b, slots=tuple(herta._empty(s) if s == action.slot else s for s in b.slots))
    assert copy in b.slots and len(b.empty_bench) == 3
    assert policy.decide_prep(prep(b, has_uncollected_rewards=True)) == cw.CollectRewardsAction()


def test_opening_full_bench_clears_junk_then_deploys_before_selling_protected_cards():
    front = slot("front", 0, "大黑塔", front=True, back=False)
    target = slot("back", 0)
    core = slot("bench", 0, "大黑塔", front=True, back=False)
    bond = slot("bench", 1, "三月七", front=True, back=True)
    junk = slot("bench", 2, "虎克", front=True, back=True)
    b = board(front, target, core, bond, junk, stage="1-3", level=5, capacity=2)
    policy = herta.HertaAutonomousStrategy()
    assert policy.decide_prep(prep(b)) == cw.SellUnitAction(junk)
    assert policy.decide_overflow(cw.OverflowSnapshot(b.stage, b)) == cw.OverflowSellAction(junk)
    b = replace(b, slots=b.slots[:-1])
    assert policy.decide_prep(prep(b)) == cw.MoveUnitAction(bond, target)
    assert policy.decide_overflow(cw.OverflowSnapshot(b.stage, b)) == cw.OverflowMoveAction(bond, target)
    b = replace(b, capacity=1)
    assert policy.decide_prep(prep(b)) == cw.SellUnitAction(bond)
    assert not herta.disposable_bench(b, formed=False, blocked_points=frozenset({bond.point}))


def test_opening_full_bench_after_last_purchase_rechecks_each_batch_without_selling_the_field():
    front = slot("front", 0, "花火", front=True, back=False)
    first = slot("bench", 0, "三月七", front=True, back=True)
    second = slot("bench", 1, "云璃", front=True, back=True)
    policy = herta.HertaAutonomousStrategy()
    b = board(front, first, second, slot("bench", 2), stage="1-7", capacity=1)
    for i, (name, price, sale) in enumerate((("刻律德菈", 1, first), ("知更鸟", 2, second))):
        card = offer(name, price, i, front=True, back=True)
        assert shop(b, card, policy=policy) == cw.BuyShopOfferAction(card)
        empty, = b.empty_bench
        b = replace(b, slots=tuple(slot("bench", s.index, name, front=True, back=True)
                                   if s == empty else s for s in b.slots))
        assert policy.decide_prep(prep(b, cached_shop=catalog(b))) == cw.SellUnitAction(sale)
        b = replace(b, slots=tuple(herta._empty(s) if s == sale else s for s in b.slots))
        assert len(b.empty_bench) == 1 and not herta.disposable_bench(b, formed=False)
    assert b.field == (front,)


def test_opening_full_bench_never_drops_a_field_unit_or_unsafe_reserve_to_make_room():
    front = slot("front", 0, "虎克", front=True, back=True)
    reserves = (slot("bench", 0, "星期日", front=True, back=True),
                slot("bench", 1, "灵砂", front=True, back=True),
                slot("bench", 2, "三月七", front=True, back=True, halo=True),
                slot("bench", 3, "景元", front=True, back=True, stars=None))
    b = board(front, *reserves, stage="1-6", capacity=1)
    policy = herta.HertaAutonomousStrategy()
    assert not herta.disposable_bench(b, formed=False, include_field=True)
    assert isinstance(policy.decide_overflow(cw.OverflowSnapshot(b.stage, b)), cw.OverflowAbortAction)
    assert shop(b, policy=policy) == cw.CloseShopAction()
    assert policy.decide_prep(prep(b, cached_shop=catalog(b))) == cw.AdvanceBoardAction()


def test_opening_full_bench_keeps_dot_sustain_over_fleet_when_both_can_deploy():
    front = slot("front", 0, "景元", front=True, back=False)
    back = slot("back", 0, "万敌", front=True, back=True)
    fleet = slot("bench", 0, "灵砂", front=False, back=True)
    dot = slot("bench", 1, "娜塔莎", front=False, back=True)
    b = board(front, back, fleet, dot, stage="1-7", capacity=2)
    assert herta.disposable_bench(b, formed=False) == (fleet,)
    assert herta.disposable_bench(b, formed=False, failed_moves=frozenset({(dot.point, back.point)})) == (dot,)


def test_opening_reward_keeps_sustain_needs_but_ends_bond_purchases():
    b = board(slot("front", 0, "桂乃芬", front=True, back=True), slot("back", 0),
              slot("bench", 0), stage="1-8", capacity=2, level=5)
    pure = offer("云璃", 2, front=True, back=True)
    sustain = offer("风堇", 4, front=False, back=True)
    assert shop(replace(b, stage="1-7"), pure) == cw.BuyShopOfferAction(pure)
    assert shop(b, pure) == cw.CloseShopAction()
    assert shop(b, sustain) == cw.BuyShopOfferAction(sustain)


def test_opening_reward_cleanup_finishes_before_collecting_without_buying_bonds_back():
    policy = herta.HertaAutonomousStrategy()
    field = (slot("front", 0, "景元", front=True, back=True),
             slot("back", 0, "灵砂", front=False, back=True))
    reserves = (slot("bench", 0, "三月七", front=True, back=True),
                slot("bench", 1, "云璃", front=True, back=True),
                slot("bench", 2, "花火", front=True, back=False), slot("bench", 3))
    b = board(*field, *reserves, stage="1-8", capacity=2, level=5)
    pending, sold = (), []
    for _ in range(12):
        action = runtime.next_deployment_move(b, pending) if pending else policy.decide_prep(
            prep(b, has_uncollected_rewards=True))
        if isinstance(action, cw.CollectRewardsAction):
            break
        if isinstance(action, cw.SellUnitAction):
            assert not pending and action.slot.zone == "bench"
            sold.append(action.slot.unit.name)
            b = replace(b, slots=tuple(herta._empty(s) if s == action.slot else s for s in b.slots))
        else:
            assert isinstance(action, cw.MoveUnitAction)
            b = herta._after_move(b, action.source, action.target)
            pending = action.remaining
    else:
        pytest.fail("1-8 未完成清仓并领奖")
    assert set(sold[:2]) == {"三月七", "云璃"} and sold[2:] == ["景元"]
    assert herta._names(b.field) == {"花火", "灵砂"}
    assert not policy.formation_reached
    assert shop(b, offer("海瑟音", 2, front=False, back=True), policy=policy) == cw.CloseShopAction()
    core = offer("大黑塔", 2, front=True, back=False)
    assert shop(b, core, policy=policy) == cw.BuyShopOfferAction(core)


def test_opening_sells_outsiders_immediately_but_protects_deployment_and_upgrade_components():
    field = (
        slot("front", 0, "桂乃芬", front=True, back=True),
        slot("front", 1, "黑天鹅", front=True, back=True),
        slot("front", 2, "花火", front=True, back=True),
        slot("back", 0),
    )
    needed = tuple(slot("bench", i, name, front=True, back=True, **options)
                   for i, (name, options) in enumerate((
                       ("娜塔莎", {}), ("瓦尔特", {}), ("那刻夏", {}), ("花火", {}),
                       ("虎克", {"equipment": 1}), ("素裳", {"halo": True}), ("阿兰", {"stars": None}),
                   )))
    junk = slot("bench", 7, "虎克", front=True, back=True)
    locked = replace(slot("bench", 8, "素裳", front=True, back=True), blocked=True)
    b = board(*field, *needed, junk, locked, slot("bench", 9), stage="1-2", level=3, capacity=4, gold=8)
    policy = herta.HertaAutonomousStrategy()
    assert b.has_bench_space
    assert herta.disposable_bench(b, formed=False) == (junk,)
    assert policy.decide_prep(prep(b)) == cw.SellUnitAction(junk)
    assert policy.decide_prep(prep(b, blocked_sales=frozenset({junk.point}))) == cw.RunEquipAction(needed[4])
    assert policy.decide_prep(prep(b, blocked_sales=frozenset({junk.point}), cached_shop=catalog(b),
                                   worn_gear=((needed[4].point, ("星航履",)),))) == exp_plan(1)


@pytest.mark.parametrize("stage", ("1-1", "1-2", "1-3"))
def test_early_cleanup_sells_outsiders_until_population_protection_starts_at_one_three(stage):
    front = slot("front", 0, "灵砂", front=True, back=True)
    vacancy = slot("back", 0)
    outsider = slot("bench", 0, "虎克", front=True, back=True)
    b = board(front, vacancy, outsider, stage=stage, level=4, capacity=2)
    policy = herta.HertaAutonomousStrategy()
    assert not herta._can_fill_population(b, outsider)
    prep_action = policy.decide_prep(prep(b))
    overflow_action = policy.decide_overflow(cw.OverflowSnapshot(stage, b))
    if stage == "1-3":
        assert herta.disposable_bench(b, formed=False) == ()
        assert prep_action == cw.MoveUnitAction(outsider, vacancy)
        assert overflow_action == cw.OverflowMoveAction(outsider, vacancy)
    else:
        assert herta.disposable_bench(b, formed=False) == (outsider,)
        assert prep_action == cw.SellUnitAction(outsider)
        assert overflow_action == cw.OverflowSellAction(outsider)
        assert herta.disposable_bench(b, formed=False, blocked_points=frozenset({outsider.point})) == ()


@pytest.mark.parametrize("stage", ("1-1", "1-2", "1-3"))
def test_early_bench_cleanup_sells_excess_copies_but_keeps_the_first_robin(stage):
    front = slot("front", 0, "大黑塔", front=True, back=False, stars=3)
    support = slot("front", 1, "昔涟", front=True, back=True)
    sustain = slot("back", 0, "灵砂", front=True, back=True, stars=2)
    reserves = tuple(slot("bench", index, name, front=True, back=True)
                     for index, name in enumerate(("大黑塔", "知更鸟", "灵砂")))
    b = board(front, support, sustain, *reserves, slot("bench", 3), stage=stage, level=4, capacity=3)
    sold = herta.disposable_bench(b, formed=True)
    assert set(sold) == {reserves[0], reserves[2]}


@pytest.mark.parametrize("stage", ("1-1", "1-2", "1-3"))
def test_early_field_sale_does_not_bypass_lineup_protection_when_bench_is_full(stage):
    robin = slot("front", 0, "知更鸟", front=True, back=False)
    cyrene = slot("bench", 0, "昔涟", front=True, back=False)
    b = board(robin, cyrene, stage=stage, level=6, capacity=1)
    assert herta.disposable_bench(b, formed=True, include_field=True) == (cyrene,)


@pytest.mark.parametrize("better_name", ["白露", "灵砂"])
def test_opening_sells_covered_sustain_only_if_the_better_reserve_can_deploy(better_name):
    better = slot("bench", 1, better_name, front=False, back=True, stars=1)
    reserve = slot("bench", 0, "真珠", front=True, back=True, stars=2)
    back = slot("back", 0)
    b = board(slot("front", 0, "花火", front=True, back=True), back,
              reserve, better, slot("bench", 2), stage="1-3", level=4, capacity=2, gold=3)
    policy = herta.HertaAutonomousStrategy()
    assert reserve in herta.disposable_bench(b, formed=False)
    assert policy.decide_prep(prep(b)) == cw.SellUnitAction(reserve)
    cleared = replace(b, slots=tuple(herta._empty(s) if s == reserve else s for s in b.slots))
    assert policy.decide_prep(prep(cleared)) == cw.MoveUnitAction(better, back)
    assert reserve not in herta.disposable_bench(
        b, formed=False, failed_moves=frozenset({(better.point, back.point)}))


def test_opening_sells_redundant_traits_and_low_star_copies_after_the_best_bond_is_active():
    field = (slot("front", 0, "桂乃芬", front=True, back=True, stars=2),
             slot("front", 1, "黑天鹅", front=True, back=True),
             slot("back", 0, "娜塔莎", front=False, back=True))
    flight = slot("bench", 0, "飞霄", front=True, back=False)
    duplicate = slot("bench", 1, "桂乃芬", front=True, back=True)
    role = slot("bench", 2, "那刻夏", front=True, back=True)
    b = board(*field, flight, duplicate, role, slot("bench", 3), stage="1-4", level=4, capacity=3)
    assert set(herta.disposable_bench(b, formed=False)) == {duplicate}
    assert herta.HertaAutonomousStrategy().decide_prep(prep(b)) == cw.SellUnitAction(
        herta.disposable_bench(b, formed=False)[0])
    assert shop(b, offer("云璃", 2, front=True, back=True)) == cw.CloseShopAction()


@pytest.mark.parametrize("name", ["那刻夏", "镜流", "阿格莱雅", "翡翠", "黑天鹅", "灵砂", "符玄", "飞霄", "长夜月", "绯英"])
def test_formed_sells_covered_reserves_without_waiting_for_a_full_bench(name):
    policy = herta.HertaAutonomousStrategy()
    b = opening_team(stage="1-7")
    reserve = slot("bench", 0, name, front=True, back=True)
    b = replace(b, slots=tuple(reserve if s.point == reserve.point else s for s in b.slots))
    assert b.has_bench_space
    assert policy.decide_prep(prep(b)) == cw.SellUnitAction(reserve)
    assert "常规清仓，无有效保护" in trace_text(policy)[0]


def test_formed_sale_does_not_sell_a_stronger_final_before_deployment():
    policy = herta.HertaAutonomousStrategy()
    b = opening_team(stage="1-7")
    sparkle = replace(b.slots[1], unit=replace(b.slots[1].unit, stars=2))
    stronger = slot("bench", 0, "花火", front=True, back=True, stars=3)
    b = replace(b, slots=tuple(sparkle if s.point == sparkle.point else stronger
                               if s.point == stronger.point else s for s in b.slots))
    action = policy.decide_prep(prep(b))
    assert isinstance(action, cw.MoveUnitAction) and action.source == sparkle
    assert action.remaining[0][0] == stronger and action.hold_step


@pytest.mark.parametrize("stage, mode", [
    ("1-9", "normal"), ("1-6", "overclock"), ("2-1", "normal"), ("3-5", "overclock"),
])
def test_sunday_is_protected_and_only_chased_by_refresh_at_final(stage, mode):
    b = replace(opening_team(stage=stage, mode=mode), gold=52)
    sunday = slot("bench", 0, "星期日", front=True, back=True)
    b = replace(b, slots=tuple(sunday if s.point == sunday.point else herta._empty(s)
                               if s.unit and s.unit.name == "星期日" else s for s in b.slots), used=5)
    policy = herta.HertaAutonomousStrategy()
    assert sunday not in herta.disposable_bench(b, formed=True, overflow=True)
    card = offer("星期日", 2, front=True, back=True)
    assert shop(b, card, policy=policy) == cw.BuyShopOfferAction(card)
    final = stage == b.final_node
    assert isinstance(shop(b, policy=policy), cw.RefreshShopAction) == final
    targets, budget = herta._search_targets(b, formed=True, opening_done=True)
    assert ("星期日" in targets) == final
    assert budget == (4 if stage.startswith("1-") else 0)
    assert shop(replace(b, stage=b.final_node, level=9), policy=policy) == cw.RefreshShopAction()
    upgraded = replace(sunday, unit=replace(sunday.unit, stars=2))
    b = replace(b, slots=tuple(upgraded if s == sunday else s for s in b.slots))
    assert shop(b, card, policy=policy) != cw.BuyShopOfferAction(card)


def test_stage_substitute_upgrades_preserve_first_boss_priorities_and_budget():
    b = opening_team(stage="1-9")
    missing = next(s for s in b.field if s.unit.name == "瓦尔特")
    b = replace(b, slots=tuple(herta._empty(s) if s == missing else s for s in b.slots), used=5)
    welt = offer("瓦尔特", 1, front=False, back=True)
    sunday = offer("星期日", 2, 1, front=True, back=True)
    herta_card = offer("大黑塔", 2, 2, front=True, back=False)

    assert shop(b, sunday, welt, herta_card) == cw.BuyShopOfferAction(herta_card)
    assert shop(b, sunday, welt) == cw.BuyShopOfferAction(welt)
    sparkle = offer("花火", 2, 1, front=True, back=True)
    assert shop(b, sparkle, welt) == cw.BuyShopOfferAction(welt)
    assert shop(replace(b, gold=2), sunday) == cw.BuyShopOfferAction(sunday)
    assert shop(b) == cw.RefreshShopAction()
    assert herta._search_targets(b, formed=True, opening_done=True) == (set(herta.AOE_CHAIN), 4)


@pytest.mark.parametrize("second_seat", [False, True])
@pytest.mark.parametrize("defer_deployment", [False, True])
def test_empty_front_replans_when_preferred_drag_cannot_be_sent(second_seat, defer_deployment, policy):
    first = slot("front", 0)
    other = slot("front", 1)
    anaxa = slot("bench", 0, "那刻夏", output=True, front=True, back=True)
    sunday = slot("bench", 1, "星期日", back=True, front=True)
    fallback = slot("bench", 2, "托帕&账账", front=True, back=True, equipment=1)
    seats = (first, other) if second_seat else (first,)
    b = board(*seats, anaxa, sunday, fallback, stage="1-1", capacity=3, level=4)
    deferred = frozenset({"部署"}) if defer_deployment else frozenset()
    action = policy.decide_prep(prep(
        b, failed_moves=frozenset({(anaxa.point, first.point), (sunday.point, first.point)}),
        deferred_ops=deferred,
    ))
    assert isinstance(action, cw.MoveUnitAction)
    if second_seat:
        assert (action.source, action.target) == (anaxa, other)
    else:
        assert (action.source, action.target) == (fallback, first)


def _slow_observations(monkeypatch, task, delay):
    elapsed = [0.0]

    def observe():
        elapsed[0] += delay
        return task.frame

    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: elapsed[0], sleep=lambda _: None))
    monkeypatch.setattr(runtime.io, "time", runtime.time)
    monkeypatch.setattr(task, "_observe", observe)


@pytest.mark.parametrize("invalid_target", [False, True])
def test_autonomous_bench_deployment_rechecks_a_slow_frame(monkeypatch, invalid_target, policy):
    task = CurrencyWars()
    task.autonomous_strategy = policy
    source, target = slot("bench", 0, "那刻夏", front=True, back=True), slot("front", 0)
    b = board(source, target, stage="1-1", capacity=3, level=3)

    def frame(points, used):
        return SimpleNamespace(page=cw.Page.BOARD, stage=b.stage, capacity=(used, b.capacity),
                               action_context=(cw.Page.BOARD, b.stage, None), slot_occupied=points.__contains__,
                               card_stars=lambda card, *, separate_glow=False: (
                                   source.unit.stars if card.point in points else None
                               ),
                               fixed_partner=lambda _: False, locked_bench_slots=frozenset(),
                               front_markers=frozenset(), slot_mark=lambda _: np.zeros((25, 25, 3), dtype=np.uint8),
                               duplicate_deployment=lambda: False)

    before = frame({source.point}, 0)
    landed = frame({target.point}, 1)
    task.frame = frame({source.point, target.point}, 0) if invalid_target else before
    _slow_observations(monkeypatch, task, 3.4)
    inputs = []

    def drag(f, start, end, *, page, mark_sent, before_drag):
        mark_sent()
        before_drag()
        inputs.append((start, end))
        task.frame = landed

    monkeypatch.setattr(task, "_drag", drag)
    action = cw.MoveUnitAction(source, target)
    if invalid_target:
        with pytest.raises(CurrencyWarsActionUnready, match="已尝试 0 次.*目标卡位未确认空闲"):
            task._move(before, b, source, target, action=action)
        assert inputs == []
    else:
        assert task._move(before, b, source, target, action=action) is landed
        assert inputs == [(source.point, target.point)]


@pytest.mark.parametrize("new_stage", [None, "1-2"])
def test_autonomous_detail_exit_handles_occluded_stage_and_background_animation(monkeypatch, new_stage, policy):
    task = CurrencyWars()
    task.autonomous_strategy = policy

    def detail(stage):
        return SimpleNamespace(page=cw.Page.DETAIL, stage=stage, action_context=(cw.Page.DETAIL, stage, None),
                               same_control=lambda *args: False)

    start = detail("1-1")
    task.frame = detail(new_stage)
    completed = SimpleNamespace(page=cw.Page.BOARD, stage="1-1")
    _slow_observations(monkeypatch, task, 7.5)
    clicks = []

    def tap(f, point, *, mark_sent, **kwargs):
        mark_sent()
        clicks.append(point)
        task.frame = completed

    monkeypatch.setattr(task, "_tap", tap)
    if new_stage is None:
        assert task._close_detail(start) is completed
        assert clicks == [(12, 12)]
    else:
        with pytest.raises(CurrencyWarsActionUnready, match="已尝试 0 次"):
            task._close_detail(start)
        assert clicks == []


def test_failed_drag_does_not_block_a_different_unit_in_the_same_slot(monkeypatch, policy):
    task = CurrencyWars()
    task.autonomous_strategy = policy
    source, target = slot("bench", 0, "那刻夏", front=True, back=True), slot("front", 0)
    b = board(source, target, stage="1-1", capacity=3, level=3)
    frame = SimpleNamespace(page=cw.Page.BOARD, stage=b.stage)

    def blocked(*args, **kwargs):
        raise CurrencyWarsActionUnready("角色移动未确认")

    monkeypatch.setattr(task, "_move", blocked)
    monkeypatch.setattr(task, "_recover_preparation", lambda *args, **kwargs: frame)
    assert task._execute_autonomous_prep(frame, b, cw.MoveUnitAction(source, target)) is frame
    assert not task._failed_moves(b)
    assert task._execute_autonomous_prep(frame, b, cw.MoveUnitAction(source, target)) is frame
    assert task._failed_moves(b) == frozenset({(source.point, target.point)})
    replaced = replace(b, slots=(slot("bench", 0, "星期日", front=True, back=True), target))
    assert task._failed_moves(replaced) == frozenset()


# 图鉴、投资评分与主角光环

@pytest.mark.parametrize(
    "entries, resolve, entry_type, field_names, scores, count, title, canonical_name, unmatched",
    [
        (s2_catalog.S2_ENVIRONMENTS, s2_catalog.resolve_environment, s2_catalog.EnvironmentEntry,
         ("name", "effect"), herta.HERTA_ENVIRONMENT_SCORES, 72,
         " 银 • 金 ・ 彩 ", "银·金·彩", "银·金"),
        (s2_catalog.S2_INVESTMENTS, s2_catalog.resolve_investment, s2_catalog.InvestmentEntry,
         ("name", "tier", "planes", "effect"), herta.HERTA_INVESTMENT_SCORES, 298,
         " 本金 充裕 ＋ ", "本金充裕+", "本金充裕++"),
        (s2_catalog.S2_HALOS, s2_catalog.resolve_halo, s2_catalog.HaloEntry,
         ("name", "difficulty_delta", "effect"), herta.HERTA_HALO_SCORES, 82,
         " 自我拷贝 &middot; 过载 ", "自我拷贝·过载", "获得自身的一个复制"),
    ],
)
def test_s2_catalog_and_score_tables(entries, resolve, entry_type, field_names, scores,
                                     count, title, canonical_name, unmatched):
    assert tuple(field.name for field in fields(entry_type)) == field_names
    assert len(entries) == count
    assert all(name == entry.name and resolve(name) is entry for name, entry in entries.items())
    assert all(entry.effect.strip() for entry in entries.values())
    assert scores.keys() == entries.keys()
    assert all(type(value) is int and -1 <= value <= 5 for value in scores.values())
    assert resolve(title) is entries[canonical_name]
    assert resolve(unmatched) is None


def test_environment_and_investment_scores_match_the_selection_export():
    assert herta.HERTA_ENVIRONMENT_SCORES["追击邀请"] == 4
    assert herta.HERTA_ENVIRONMENT_SCORES["召唤邀请"] == 0
    assert herta.HERTA_ENVIRONMENT_SCORES["提前登场"] == -1
    assert herta.HERTA_ENVIRONMENT_SCORES["蓝海"] == -1
    assert herta.HERTA_INVESTMENT_SCORES["追击星徽"] == 0
    assert herta.HERTA_INVESTMENT_SCORES["好运来"] == -1
    for scores, expected in (
        (herta.HERTA_ENVIRONMENT_SCORES, "db082ac0aa1cc4685926c252fb8dcbfc9b127b78b4eb53a8548e5cb1af6cdd6e"),
        (herta.HERTA_INVESTMENT_SCORES, "749f50bc75fe66ab8afb978b90acc80099e32f1f14bf06482932f0f3b1b46bc4"),
    ):
        serialized = json.dumps(scores, sort_keys=True, ensure_ascii=False).encode()
        assert hashlib.sha256(serialized).hexdigest() == expected


def test_herta_halo_scores_and_roles_match_the_complete_strategy_tables():
    scores, roles = herta.HERTA_HALO_SCORES, herta.HERTA_HALO_ROLES
    assert scores.keys() == s2_catalog.S2_HALOS.keys()
    assert Counter(scores.values()) == {-1: 9, 0: 17, 1: 10, 2: 16, 3: 12, 4: 7, 5: 11}
    assert roles.keys() == {name for name, score in scores.items() if score > 0}
    assert Counter(names == ("大黑塔",) for names in roles.values()) == {True: 30, False: 26}
    assert roles["领猎人"] == ("千冶·刃", "寒鸦", "缇宝")
    assert roles["飞速进场"] == ("知更鸟",)
    assert roles["守阵者"] == ("白露",)
    assert roles["终结火铳"] == ("大黑塔",)
    assert roles["毒药专家"] == ("花火",)
    assert roles["心灵激励师"] == roles["靴履收藏家"] == ("寒鸦",)
    # 光环评分按选择结果，授权成员顺位按策略规范 §6.3。
    encoded = json.dumps([scores, roles], sort_keys=True, ensure_ascii=False).encode()
    assert hashlib.sha256(encoded).hexdigest() == "d8ddfa7fc13cb81193771117c0742b6ca31594a1409deb9a8c1cd849d28f9050"


def test_s2_card_catalog_stores_release_planes_and_halo_difficulty():
    investments = s2_catalog.S2_INVESTMENTS.values()
    assert Counter(entry.tier for entry in investments) == {"silver": 76, "gold": 113, "prismatic": 109}
    assert all(entry.planes and entry.planes == tuple(sorted(set(entry.planes)))
               and set(entry.planes) <= {1, 2, 3} for entry in investments)
    assert s2_catalog.resolve_investment("概率事件").planes == (1, 2)
    assert s2_catalog.resolve_investment("本金充裕＋").planes == (3,)
    assert Counter(entry.difficulty_delta for entry in s2_catalog.S2_HALOS.values()) == {0: 57, 3: 15, 5: 9, 8: 1}
    assert s2_catalog.resolve_halo("三项冠军").difficulty_delta == 3
    assert s2_catalog.resolve_halo("命定主角").difficulty_delta == 8


def test_environment_uses_catalog_score_left_ties_and_refresh_threshold():
    policy = herta.HertaAutonomousStrategy()
    cards = (cw.DialogCard(1, "深井 角斗场"), cw.DialogCard(0, "三星佩佩"), cw.DialogCard(2, "战争边疆"))
    state = dialog("投资环境", *cards, refresh_available=True)
    assert policy.decide_dialog(state) == cw.RefreshDialogAction()
    assert policy.decide_dialog(replace(state, refresh_available=False)) == cw.SelectDialogIndicesAction((0,))
    assert policy.decide_dialog(replace(state, cards=(*cards, cw.DialogCard(3, "二手市场")))) == cw.SelectDialogIndicesAction((3,))


def test_investment_environment_snapshot_uses_same_verified_title_as_receipts():
    x, y = ui.INVESTMENT_CENTERS[0], 390
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label("投资环境", (960, 100)),
        ui.Label("连 击概念股", (x, y)),
        ui.Label("未读全的环境名", (ui.INVESTMENT_CENTERS[1], y)),
    ))
    frame.__dict__.update(page=cw.Page.CHOICE, environment_refresh_remaining=1)
    task = SimCurrencyWars("normal")
    state = task._autonomous_dialog_snapshot(frame)
    assert state.title == "投资环境" and state.groups == ((0,), (1,), (2,))
    titles = tuple(card.title or None for card in state.cards)
    assert titles == frame.investment_titles()
    assert titles[0] and s2_catalog.resolve_environment(titles[0]).name == "连击概念股"
    assert titles[1:] == (None, None)
    assert state.refresh_available and not state.refreshable_groups
    assert task.autonomous_strategy.decide_dialog(state) == cw.RefreshDialogAction()
    chosen = task.autonomous_strategy.decide_dialog(replace(state, refresh_available=False))
    assert chosen == cw.SelectDialogIndicesAction((0,))


@pytest.mark.parametrize("title", ui.INVESTMENT_CHOICES)
def test_investment_title_ignores_symbol_icons_without_changing_effects(title, decision_logs):
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label(title, (960, 100)), ui.Label("★★", (460, 355)), ui.Label("人才大礼包+", (460, 408)),
        ui.Label("效果说明", (460, 510)), ui.Label("+++", (960, 370)), ui.Label("未收录·新策略", (960, 540)),
        ui.Label("效果说明", (960, 582)), ui.Label("？!", (1466, 354)), ui.Label("星变", (1460, 490)),
        ui.Label("战斗开始时，使一个随机1费角", (1454, 534)), ui.Label("色变为3星。", (1358, 564)),
    ))
    assert frame.investment_titles() == ("人才大礼包+", "未收录·新策略", "星变")
    assert frame.investment_card_texts(2)[-1].text == "色变为3星。"
    assert any("右栏忽略纯符号标题：？!，坐标 (1466, 354)" in line for line in decision_logs.info)
    assert all(any(ch.isalnum() for ch in name) for name in s2_catalog.S2_INVESTMENTS)


@pytest.mark.parametrize("title", ui.INVESTMENT_CHOICES)
def test_investment_strategy_titles_share_paired_snapshot_and_catalog_mapping(title):
    names = ("本金充裕＋", "全员晋升", "天降救兵")
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label(title, (960, 100)), ui.Label("两个都带走", (1100, 248)),
        *(ui.Label(name, (x, 550)) for x, name in zip(ui.PAIRED_INVESTMENT_CENTERS, names)),
        *(ui.Label("效果说明", (x, 630)) for x in ui.PAIRED_INVESTMENT_CENTERS),
    ))
    frame.__dict__["page"] = cw.Page.CHOICE
    task = SimCurrencyWars("normal")
    state = task._autonomous_dialog_snapshot(frame)
    assert state.title == title and state.groups == ((0,), (1, 2))
    assert tuple(card.title for card in state.cards) == frame.investment_titles()
    assert s2_catalog.resolve_investment(state.cards[0].title).name == "本金充裕+"
    assert task.autonomous_strategy.decide_dialog(state) == cw.SelectDialogIndicesAction((0,))


@pytest.mark.parametrize(("title", "shown", "expected"), (
    ("武装箱", (cw.RED_DIAMOND, cw.BLUE_DIAMOND, "未入图鉴星徽"), (cw.RED_DIAMOND, cw.BLUE_DIAMOND, "未入图鉴星徽")),
    ("特权武装箱", ("碎星斩舰刀", "高周波电锯·特权"), ("碎星斩舰刀·特权", "高周波电锯·特权")),
))
def test_autonomous_reward_snapshot_keeps_diamonds_emblems_and_privileged_names(title, shown, expected):
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label(title, (960, 60)), ui.Label("请选择1个", (960, 100)),
        *(ui.Label(name, (490 + 360 * i, 360)) for i, name in enumerate(shown)),
    ))
    frame.__dict__["page"] = cw.Page.CHOICE

    state = SimCurrencyWars("normal")._autonomous_dialog_snapshot(frame)

    assert state.title == title
    assert tuple(card.title for card in state.cards) == expected


def test_investment_pairs_sum_positive_scores_and_take_the_minimum_for_disabled_cards(monkeypatch):
    policy = herta.HertaAutonomousStrategy()
    cards = (cw.DialogCard(0, "本金充裕＋"), cw.DialogCard(1, "天降救兵"), cw.DialogCard(2, "全员晋升"))
    state = dialog("投资策略", *cards, groups=((0,), (1, 2)), refresh_available=True)
    for name, score in (("本金充裕+", 3), ("天降救兵", 5), ("全员晋升", -1)):
        monkeypatch.setitem(herta.HERTA_INVESTMENT_SCORES, name, score)
    assert policy.decide_dialog(state) == cw.RefreshDialogAction(((1, 2),))
    assert policy.decide_dialog(replace(state, refreshable_groups=((0,),))) == cw.SelectDialogIndicesAction((0,))
    monkeypatch.setitem(herta.HERTA_INVESTMENT_SCORES, "全员晋升", 0)
    assert policy.decide_dialog(state) == cw.RefreshDialogAction(((0,),))
    assert "投资组 (1, 2)，组评分=5 分" in trace_text(policy)[0]
    assert policy.decide_dialog(replace(state, refresh_available=False)) == cw.SelectDialogIndicesAction((1, 2))


def halo_option(index, title):
    entry = s2_catalog.S2_HALOS[title]
    return cw.HaloOptionCard(index, title, entry.effect)


@pytest.mark.parametrize("stage, mode", [("1-9", "normal"), ("1-6", "overclock")])
def test_first_halo_follows_natural_shop_and_experience_before_refresh(stage, mode, policy):
    b = opening_team(stage=stage, mode=mode, level=5, capacity=6)
    card = offer("知更鸟", 2, front=True, back=False)
    state = prep(b, mode=mode, advance_text="选择主角", halo_preview=True)
    assert policy.decide_prep(state) == cw.OpenShopAction()
    assert isinstance(policy.decide_prep(replace(state, cached_shop=catalog(b, card))), cw.OpenShopAction)
    assert isinstance(policy.decide_prep(replace(state, cached_shop=catalog(b))), cw.BuyExpAction)
    leveled = replace(b, level=6)
    assert shop(leveled, policy=policy) == cw.CloseShopAction()
    assert policy.decide_prep(replace(state, board=leveled, cached_shop=catalog(b))) == cw.EnterHaloAction()
    assert policy.decide_prep(replace(state, board=leveled, refreshes_used=1,
                                     cached_shop=catalog(b, card, refreshes=1))) == cw.EnterHaloAction()
    assert policy.decide_prep(replace(state, board=leveled, halo_preview=False, advance_text="出战",
                                     cached_shop=catalog(b, card))) == cw.OpenShopAction()


def test_first_halo_driver_opens_after_experience_without_reopening_or_refreshing(monkeypatch):
    task = SimCurrencyWars("normal")
    team = opening_team(stage="1-9", level=5, capacity=5)
    task.board = replace(team, used=5, slots=tuple(herta._empty(s) if s.unit and s.unit.name == "白露" else s
                                                   for s in team.slots))
    task.mode_confirmed = True
    task.pointer_parked_stage = task.board.stage
    task.inventory = []
    task.price = 2

    def level(frame, board, price, **kwargs):
        task.events.append("经验")
        task.board = replace(board, level=6, capacity=6, gold=board.gold - price)
        return task.screen(cw.Page.BOARD)

    def enter(frame, board):
        task.events.append("光环")
        return task.screen(cw.Page.HALO)

    monkeypatch.setattr(SimFrame, "board_advance", property(lambda f: ui.Label("选择主角", (1720, 951))))
    monkeypatch.setattr(task, "_buy_exp", level)
    monkeypatch.setattr(task, "_enter_autonomous_halo", enter)
    monkeypatch.setattr(task, "_refresh_shop", lambda *args: pytest.fail("选光环前不能主动搜牌"))
    assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.HALO
    assert task.events == ["open", "close", "经验", "光环"]


def test_first_halo_searches_until_core_then_deploys_before_choosing(policy):
    b = opening_team(stage="1-9")
    core = b.field[0]
    empty = replace(core, unit=None, occupied=False)
    missing = replace(b, slots=(empty, *b.slots[1:]), used=b.used - 1)
    state = after_shop(missing, advance_text="选择主角", deferred_ops=frozenset({"部署"}))
    assert isinstance(policy.decide_prep(state), cw.MoveUnitAction)
    assert shop(missing, policy=policy) == cw.RefreshShopAction()
    reserve = replace(b.empty_bench[0], unit=core.unit, occupied=True)
    found = replace(missing, slots=tuple(reserve if s.point == reserve.point else s for s in missing.slots))
    move = policy.decide_prep(after_shop(found, refreshes=1, advance_text="选择主角"))
    assert isinstance(move, cw.MoveUnitAction) and move.source == reserve and move.target == empty
    assert policy.decide_prep(after_shop(b, refreshes=1, advance_text="选择主角")) == cw.EnterHaloAction()
    assert policy.decide_prep(replace(state, board=replace(missing, gold=0, capacity=5))) == cw.EnterHaloAction()


def test_first_halo_block_preserves_board_when_core_cannot_deploy():
    task = SimCurrencyWars("normal")
    support = slot("front", 0, "花火", front=True, back=True)
    reserve = slot("bench", 0, "大黑塔", front=True, back=False)
    task.board = board(support, reserve, slot("bench", 1), stage="1-9", gold=0, capacity=1)
    state = after_shop(task.board, advance_text="选择主角", deferred_ops=frozenset({"部署"}))
    action = task.autonomous_strategy.decide_prep(state)
    reason = "1-9 大黑塔仍在备战席且未找到安全上场方案，保留现场"
    assert action == cw.BlockPrepAction(reason)
    frame = task.screen(cw.Page.BOARD)
    with pytest.raises(runtime.CurrencyWarsUnavailable, match=reason):
        task._execute_autonomous_prep(frame, task.board, action)
    assert task.frame is frame and not task.events


def halo_snapshot(b, *options, gold=24, can_skip=True, **kwargs):
    return cw.HaloSnapshot(b.stage, b, gold, refresh_price=kwargs.pop("refresh_price", 2),
                           refresh_remaining=kwargs.pop("refresh_remaining", 5), options=options, can_skip=can_skip,
                           candidates=kwargs.pop("candidates", b.field), **kwargs)


@pytest.mark.parametrize(("name", "zone", "member", "gold"), (
    ("炼金术", "front", "大黑塔", 20),
    ("薪火相传", "front", "花火", 2),
    ("共生战衣", "front", "花火", 2),
    ("守阵者", "back", "白露", 2),
    ("邀请函", "back", "刻律德菈", 2),
    ("光环辐射", "back", "千冶·刃", 2),
))
def test_herta_accepts_positive_catalog_halos_with_their_mapped_role(name, zone, member, gold):
    target = slot(zone, 0, member, front=True, back=zone == "back")
    b = board(target, stage="1-9" if member == herta.CORE else "2-7")
    card = halo_option(1, name)
    state = halo_snapshot(b, halo_option(0, "风眼骑士"), card, gold=gold)
    policy = herta.HertaAutonomousStrategy()
    assert policy.decide_halo_option(state) == cw.SelectHaloOptionAction(1, target)
    if name == "炼金术":
        for unconfirmed in (19, None):
            action = cw.RefreshHaloAction(0) if unconfirmed is not None else cw.SkipHaloAction()
            assert policy.decide_halo_option(replace(state, gold=unconfirmed)) == action


def test_herta_uses_catalog_capacity_instead_of_screen_text():
    core = slot("front", 0, "大黑塔", front=True, back=False)
    b = board(core, capacity=2, stage="1-9")
    card = replace(halo_option(0, "逐日"), effect_text="占用三个上阵位置")
    state = halo_snapshot(b, card)
    policy = herta.HertaAutonomousStrategy()
    assert policy.decide_halo_option(state) == cw.SelectHaloOptionAction(0, core)
    giant = halo_option(0, "高傲巨人")
    assert not halo_capacity_available(giant, replace(b, capacity=1), giant.effect_text)
    assert halo_capacity_available(giant, b, giant.effect_text)
    assert not halo_capacity_available(giant, None, giant.effect_text)
    assert policy.decide_halo_option(replace(state, options=(giant,))) == cw.RefreshHaloAction(0)


def test_herta_hunter_obeys_role_order_across_rows_and_skips_unavailable_slots():
    names = herta.HERTA_HALO_ROLES["领猎人"]
    lineup = tuple(slot("back" if i in (1, 2) else "front", i, name, front=True, back=True)
                   for i, name in enumerate(names))
    policy = herta.HertaAutonomousStrategy()
    state = halo_snapshot(board(*reversed(lineup)), halo_option(0, "领猎人"))
    for i, candidate in enumerate(lineup):
        assert policy.decide_halo_option(state) == cw.SelectHaloOptionAction(0, candidate)
        unavailable = (replace(candidate, unit=replace(candidate.unit, has_halo=True)) if i == 0 else
                       replace(candidate, blocked=True) if i == 1 else replace(candidate, zone="bench"))
        state = replace(state, candidates=tuple(unavailable if s == candidate else s for s in state.candidates))


def test_herta_first_plane_selects_core_second_selects_support_even_on_takeover(policy):
    core = slot("front", 0, "大黑塔", front=True, back=False)
    support = slot("back", 0, "刻律德菈", front=False, back=True)
    cards = (halo_option(0, "逐日"), halo_option(1, "邀请函"))
    first = halo_snapshot(board(core, support, stage="1-9"), *cards)
    second = halo_snapshot(board(core, support, stage="2-7"), *cards)
    assert policy.decide_halo_option(first) == cw.SelectHaloOptionAction(0, core)
    for prior in (None, core, support):
        policy.reset_match()
        if prior:
            policy.record_halo_selection(first.stage, prior, cards[prior == support].title)
        assert policy.decide_halo_option(second) == cw.SelectHaloOptionAction(1, support)
        assert policy.decide_halo_option(replace(second, options=cards[:1])) == cw.RefreshHaloAction(0)


@pytest.mark.parametrize("old, replace_old", [("终结火铳", True), ("战技精英", False), (None, False)])
def test_herta_second_plane_keeps_best_core_card_and_only_replaces_verified_lower_score(policy, old, replace_old):
    core = slot("front", 0, "大黑塔", front=True, back=False, halo=True)
    other = slot("back", 0, "寒鸦", front=False, back=True)
    state = halo_snapshot(board(core, other, stage="2-7"), halo_option(0, "逐日"), halo_option(1, "天可汗"))
    if old:
        policy.record_halo_selection("1-9", core, old)
    assert policy.decide_halo_option(state) == cw.RefreshHaloAction(1)
    assert policy.decide_halo_option(replace(state, refresh_remaining=0)) == (
        cw.SelectHaloOptionAction(0, core, replaces=old) if replace_old else cw.SelectHaloOptionAction(0, other))
    blank = replace(state, options=(state.options[0], cw.HaloOptionCard(1, "")))
    assert policy.decide_halo_option(blank) == policy.decide_halo_option(replace(state, refresh_remaining=0))
    assert policy.decide_halo_option(replace(state, options=(halo_option(0, "天可汗"), halo_option(1, "逐日")))) == (
        cw.RefreshHaloAction(0))
    policy.reset_match()
    assert policy.core_halo is None
    assert policy.decide_halo_option(replace(state, refresh_remaining=0, candidates=(other,))) == (
        cw.SelectHaloOptionAction(0, other))


def test_herta_immediately_selects_the_leftmost_positive_tie():
    support = slot("back", 0, "寒鸦", front=False, back=True)
    core = slot("front", 0, "大黑塔", front=True, back=False)
    state = halo_snapshot(board(core, support, stage="1-2"),
                          halo_option(1, "逐日"), halo_option(0, "战技精英"))
    assert herta.HertaAutonomousStrategy().decide_halo_option(state) == cw.SelectHaloOptionAction(0, core)


def test_investment_freezes_leftmost_tie_and_does_not_score_incomplete_groups(monkeypatch):
    policy = herta.HertaAutonomousStrategy()
    cards = (cw.DialogCard(2, "天降救兵"), cw.DialogCard(0, "本金充裕＋"), cw.DialogCard(1, ""))
    monkeypatch.setitem(herta.HERTA_INVESTMENT_SCORES, "天降救兵", 2)
    monkeypatch.setitem(herta.HERTA_INVESTMENT_SCORES, "本金充裕+", 2)
    state = dialog("投资策略", *cards, groups=((2,), (0,), (1,)), refresh_available=True, catalog_first=True)
    assert policy.decide_dialog(state) == cw.RefreshDialogAction(((1,), (2,)))
    assert policy.decide_dialog(replace(state, refresh_available=False)) == cw.SelectDialogIndicesAction((0,))
    incomplete = replace(state, cards=cards[:1], groups=((0,), (1, 2)))
    assert policy.decide_dialog(incomplete) == cw.RefreshDialogAction(((0,), (1, 2)))
    assert policy.decide_dialog(replace(incomplete, refresh_available=False)) == cw.SelectDialogIndicesAction((0,))


@pytest.mark.parametrize(("names", "selected", "reroll"), (
    (("战争边疆", "新环境", ""), 1, True),
    (("新环境", "黄金时代", "战争边疆"), 1, True),
    (("", "战争边疆", ""), 0, True),
    (("经济过热", "战争边疆", "轮岗"), 0, True),
    (("", "二手市场", ""), 1, False),
))
def test_environment_partial_scores_and_left_fallback(policy, names, selected, reroll):
    cards = tuple(cw.DialogCard(i, name) for i, name in enumerate(names))
    state = dialog("投资环境", *cards)
    choice = cw.SelectDialogIndicesAction((selected,))
    assert policy.decide_dialog(state) == choice
    if "新环境" in names:
        assert "图鉴未匹配，按 -0.5 分" in trace_text(policy)[0]
    expected = cw.RefreshDialogAction() if reroll else choice
    assert policy.decide_dialog(replace(state, refresh_available=True)) == expected


def test_investment_refreshes_unusable_groups_first_and_never_splits_a_pair(policy):
    state = dialog("投资策略", cw.DialogCard(0, "天降救兵"), cw.DialogCard(1, "本金充裕+"),
                   cw.DialogCard(2, "未知策略"), groups=((0,), (1,), (2,)), refresh_available=True)
    assert policy.decide_dialog(state) == cw.RefreshDialogAction(((2,), (0,)))
    pair = replace(state, groups=((0,), (1, 2)))
    assert policy.decide_dialog(pair) == cw.RefreshDialogAction(((1, 2),))
    assert policy.decide_dialog(replace(pair, refresh_available=False)) == cw.SelectDialogIndicesAction((0,))
    forbidden = replace(pair, cards=(cw.DialogCard(0, "全员晋升"), *pair.cards[1:]))
    assert policy.decide_dialog(forbidden) == cw.RefreshDialogAction(((0,), (1, 2)))
    assert policy.decide_dialog(replace(forbidden, refresh_available=False)) == cw.SelectDialogIndicesAction((0,))


def test_halo_target_fallback_uses_both_rows():
    core = slot("front", 0, "大黑塔", front=True, back=False)
    blade = slot("back", 0, "千冶·刃", front=True, back=True)
    other = slot("front", 1, "瓦尔特", stars=3, output=True, front=True, back=True)
    b = board(core, blade, other)
    policy = herta.HertaAutonomousStrategy()
    targets = cw.HaloTargetSnapshot(b.stage, b, b.slots)
    assert policy.decide_halo_target(targets) == cw.SelectHaloTargetAction(core)
    assigned = replace(core, unit=replace(core.unit, has_halo=True))
    assert policy.decide_halo_target(replace(targets, candidates=(assigned, blade, other))) == cw.SelectHaloTargetAction(blade)


def test_halo_refreshes_below_any_gold_reserve_until_a_card_is_selectable():
    core = slot("front", 0, "大黑塔", front=True, back=False)
    b = board(core, stage="1-2")
    policy = herta.HertaAutonomousStrategy()
    state = halo_snapshot(b, halo_option(0, "战场学者"), halo_option(1, "闭关"), gold=2)
    assert policy.decide_halo_option(state) == cw.RefreshHaloAction(1)
    assert policy.decide_halo_option(replace(state, attempt_round=9, gold=0, refresh_price=0)) == cw.RefreshHaloAction(1)
    assert policy.decide_halo_option(replace(state, attempt_round=10)) == cw.SelectHaloOptionAction(0, core)
    assert policy.decide_halo_option(replace(state, attempt_round=2, refresh_limit=2)) == cw.SelectHaloOptionAction(0, core)
    assert policy.decide_halo_option(replace(state, gold=1)) == cw.SelectHaloOptionAction(0, core)
    assert policy.decide_halo_option(replace(state, options=(state.options[0], halo_option(1, "蚁群效应")))) == (
        cw.SelectHaloOptionAction(1, core)
    )


def test_herta_forced_halo_uses_highest_score_on_core_and_protects_outputs():
    core = slot("front", 0, "大黑塔", front=True, back=False, output=True)
    blade = slot("back", 0, "千冶·刃", front=True, back=True)
    b = board(core, blade, stage="1-2")
    policy = herta.HertaAutonomousStrategy()
    zero = halo_option(1, "未来增援")
    transfer = halo_option(0, "天才医师")
    state = halo_snapshot(b, transfer, zero, refresh_remaining=0)
    assert policy.decide_halo_option(state) == cw.SelectHaloOptionAction(0, core)
    forced = replace(state, can_skip=False)
    assert policy.decide_halo_option(forced) == cw.SelectHaloOptionAction(0, core)
    assert policy.decide_halo_option(replace(forced, options=(transfer, halo_option(1, "替罪羊")))) == (
        cw.SelectHaloOptionAction(0, core)
    )
    assert policy.decide_halo_option(replace(state, candidates=(blade,))) == cw.SelectHaloOptionAction(0, blade)
    for name in ("薪火相传", "共生战衣"):
        options = (halo_option(0, name), halo_option(1, "救世主"))
        assert policy.decide_halo_option(replace(forced, options=options)) == cw.SkipHaloAction()
        support = slot("back", 1, "寒鸦", front=True, back=True)
        with_support = replace(forced, options=options, candidates=(*forced.candidates, support))
        assert policy.decide_halo_option(with_support) == cw.SelectHaloOptionAction(0, support)


# 配装、合成与消耗品

@pytest.mark.parametrize("owner", herta.FLEX_OWNERS)
def test_grenade_uses_flag_roster_and_only_one_team_recipe(policy, owner):
    parts = herta.GEAR_RECIPES[herta.GRENADE]
    state = equip_state(parts, ("白露", ()), (owner, ()))
    assert planned_equipment(policy, state) == cw.CraftEquipmentAction(parts, herta.GRENADE)
    extra = equip_state((herta.GRENADE,), ("白露", ()), (owner, ()))
    assert planned_equipment(policy, extra) == cw.EquipInventoryItemAction(extra.board.field[1], herta.GRENADE)
    worn = {owner: (herta.GRENADE,)}
    assert herta.GRENADE not in herta._supply_gear_order(worn, Counter())
    assert herta.GRENADE not in herta._supply_gear_order({}, Counter({herta.GRENADE: 1}))
    for inventory, items in [(parts, (herta.GRENADE,)), ((*parts, herta.GRENADE), ())]:
        state = equip_state(inventory, (owner, items), ("白露", ()))
        action = planned_equipment(policy, state)
        assert not isinstance(action, cw.CraftEquipmentAction)
        assert not any(item == herta.GRENADE for _, item in herta._terminal_pairs(
            state, Counter(inventory), {owner: state.board.field[0]}, {owner: items}))


@pytest.mark.parametrize("sparkle_worn", [(), ("甲", "乙"), (herta.GRENADE,)])
def test_grenade_prefers_sparkle_and_protects_sail_slot(policy, sparkle_worn):
    state = equip_state((herta.GRENADE,), ("雪衣", ()), ("花火", sparkle_worn))
    target = state.board.field[0 if sparkle_worn else 1]
    assert planned_equipment(policy, state) == cw.EquipInventoryItemAction(target, herta.GRENADE)
    stocked = equip_state((herta.ARMOR, herta.FLOWER), ("雪衣", (herta.GRENADE,)), ("花火", ()))
    assert planned_equipment(policy, stocked).result == "痛觉阻断芯片"


def test_grenade_on_bench_copy_also_stops_crafting_but_allows_extra_product(policy):
    state = equip_state(herta.GEAR_RECIPES[herta.GRENADE], ("花火", ()), ("花火", (herta.GRENADE,)))
    active, spare = state.board.field
    state = replace(state, board=board(active, replace(spare, zone="bench")))
    assert planned_equipment(policy, state) == cw.SkipEquipAction()
    extra = replace(state, inventory=(herta.GRENADE,))
    assert planned_equipment(policy, extra) == cw.EquipInventoryItemAction(active, herta.GRENADE)


def test_combo_emblems_prioritize_actual_core_then_sparkle_without_reclaiming(policy):
    item = cw.COMBO_EMBLEM
    team = (("星期日", ()), ("花火", ()), ("白露", ()))
    initial = equip_state((item, item), ("大黑塔", ()), *team)
    assert planned_equipment(policy, initial) == cw.EquipInventoryItemAction(initial.board.field[0], item)
    verified = equip_state((item,), ("大黑塔", (item,)), *team)
    assert planned_equipment(policy, verified) == cw.EquipInventoryItemAction(verified.board.field[2], item)
    policy.record_emblem_conflict("花火", item)
    assert planned_equipment(policy, verified) == cw.EquipInventoryItemAction(verified.board.field[1], item)
    policy.reset_match()
    assert planned_equipment(policy, replace(verified, worn_gear=())) == cw.SkipEquipAction()
    assert planned_equipment(policy, equip_state((item,), *team)) == cw.SkipEquipAction()
    policy.pending_core_merge = True
    assert planned_equipment(policy, verified) == cw.SkipEquipAction()


@pytest.mark.parametrize("sparkle", [("甲", "乙"), (cw.COMBO_EMBLEM,)])
def test_surplus_combo_waits_for_safe_core_swap_or_free_teammate(policy, sparkle):
    item = cw.COMBO_EMBLEM
    state = equip_state((item,), ("大黑塔", (*herta.CORE_GEAR, herta.FINISHER)),
                        ("花火", sparkle), ("白露", ()), ("星期日", ()))
    assert planned_equipment(policy, replace(state, disassembly_tool_ready=True)) == cw.SkipEquipAction()
    for deferred in state.board.field:
        ready = replace(state, disassembly_tool_ready=True, deferred_disassembly=frozenset({deferred.point}))
        expected = (cw.EquipInventoryItemAction(state.board.field[-1], item)
                    if deferred.unit.name == herta.CORE else cw.SkipEquipAction())
        assert planned_equipment(policy, ready) == expected
    assert planned_equipment(policy, state) == cw.EquipInventoryItemAction(state.board.field[-1], item)
    bench = replace(state.board.slots[-1], zone="bench")
    away = replace(state, board=replace(state.board, slots=(*state.board.slots[:-1], bench)))
    assert planned_equipment(policy, away) == cw.SkipEquipAction()
    for other in (cw.FLEET_EMBLEM, cw.FOLLOW_UP_EMBLEM):
        assert planned_equipment(policy, replace(state, inventory=(other,))) == cw.SkipEquipAction()


def planned_equipment(policy, state):
    """给只关心物品优先级的场景补齐实物格，逐项验证来源后比较原决策。"""
    cells = tuple(cw.InventoryCell((1800, 250 + i * 70), True, n) for i, n in enumerate(state.inventory))
    state = replace(state, inventory_cells=cells, furnace=(1600, 110) if state.reforge_charges else None,
                    wrench_charges=2 if state.disassembly_tool_ready else None,
                    wrench_point=(1700, 160) if state.disassembly_tool_ready else None)
    action = policy.decide_inventory_equip(state)
    by_point = {c.point: c.item for c in cells}
    if isinstance(action, cw.CraftEquipmentAction):
        assert len(set(action.source_cells)) == 2
        assert Counter(by_point[p] for p in action.source_cells) == Counter(action.ingredients)
        return replace(action, source_cells=())
    if isinstance(action, cw.EquipInventoryItemAction):
        assert by_point[action.source_cell] == action.item
        assert action.emblem == action.item.endswith("星徽")
        return cw.EquipInventoryItemAction(action.slot, action.item)
    if isinstance(action, cw.ReforgeItemAction):
        assert by_point[action.source_cell] == action.item and action.furnace == state.furnace
        return replace(action, source_cell=None, furnace=None)
    return action


def equip_state(inventory, *loadouts, **kwargs):
    fields = tuple(slot("front" if name in herta.FINAL_FRONT else "back", i, name, front=True, back=True,
                        equipment=len(worn)) for i, (name, worn) in enumerate(loadouts))
    b = board(*fields)
    return cw.InventoryEquipSnapshot(b, tuple(inventory), tuple((s.point, worn) for s, (_, worn) in zip(fields, loadouts)),
                                     **kwargs)


@pytest.mark.parametrize("name, item", herta.GEAR_ORDER)
def test_direct_equip_uses_only_the_designated_recipient(name, item, policy):
    state = equip_state((item,), (name, ()), ("瓦尔特", ()))
    target = state.board.field[0]
    assert planned_equipment(policy, state) == cw.EquipInventoryItemAction(target, item)
    assert planned_equipment(policy, equip_state((item,), ("瓦尔特", ()))) == cw.SkipEquipAction()
    assert planned_equipment(policy, replace(state, board=replace(state.board, slots=(
        replace(target, zone="bench"), state.board.field[1],
    )))) == cw.SkipEquipAction()


@pytest.mark.parametrize("saws", range(4))
def test_herta_accepts_any_mix_of_saws_and_blades_up_to_three(saws, policy):
    saw, blade = herta.CORE_GEAR
    loadout = (saw,) * saws + (blade,) * (3 - saws)
    for step, item in enumerate(loadout):
        state = equip_state((item,), ("大黑塔", loadout[:step]))
        assert planned_equipment(policy, state) == cw.EquipInventoryItemAction(state.board.field[0], item)
    assert planned_equipment(policy, equip_state((saw, blade), ("大黑塔", loadout))) == cw.SkipEquipAction()


@pytest.mark.parametrize("item", ("蓄能帆", "永动机", "痛觉阻断芯片"))
def test_limited_or_repeated_direct_wear(item, policy):
    owner = next(name for name, product in herta.GEAR_ORDER if product == item)
    state = equip_state((item,), (owner, (item,)))
    expected = (cw.EquipInventoryItemAction(state.board.field[0], item)
                if item == "痛觉阻断芯片" else cw.SkipEquipAction())
    assert planned_equipment(policy, state) == expected


def test_bailu_can_fill_last_reserved_slot_with_either_defense(policy):
    state = equip_state(("生命之环",), ("白露", ("很硬的甲", "轮滑鞋")))
    assert planned_equipment(policy, state) == cw.EquipInventoryItemAction(state.board.field[0], "生命之环")
    chip = "痛觉阻断芯片"
    assert planned_equipment(policy, replace(state, inventory=(chip,))) == (
        cw.EquipInventoryItemAction(state.board.field[0], chip))


@pytest.mark.parametrize("loadouts, inventory, result", [
    ((("大黑塔", ()),), ("折叠小刀", "幸运星", "折叠小刀"), "高周波电锯"),
    ((("大黑塔", ()),), ("折叠小刀", "折叠小刀"), "碎星斩舰刀"),
    ((("知更鸟", ()), ("花火", ())), ("光能电池", "光能电池", "和平手枪"), "永动机"),
    ((("刻律德菈", ()), ("花火", ())), ("轮滑鞋", "和平手枪", "光能电池"), "电磁弹射器"),
    ((("花火", ()),), ("光能电池", "光能电池", "和平手枪", "和平手枪"), None),
    ((("花火", ()),), ("光能电池", "光能电池", "光能电池", "和平手枪", "和平手枪"), "蓄能帆"),
    ((("白露", ()), ("花火", ())), ("生命之花", "量产型装甲", "以太钻头"), "闪光手榴弹"),
    ((("白露", ()),), ("生命之花", "量产型装甲"), None),
    ((("白露", ()),), ("生命之花", "量产型装甲", "量产型装甲"), "痛觉阻断芯片"),
    ((("白露", ("痛觉阻断芯片",)),), ("生命之花", "生命之花"), "生命之环"),
    ((("白露", ("痛觉阻断芯片",)),), ("量产型装甲", "量产型装甲", "量产型装甲"), "很硬的甲"),
    ((("知更鸟", ("永动机",)), ("花火", ("蓄能帆",)), ("刻律德菈", ("电磁弹射器",)), ("寒鸦", ())),
     ("轮滑鞋", "光能电池", "幸运星"), "星航履"),
    ((("千冶·刃", ()),), ("轮滑鞋", "轮滑鞋", "幸运星"), None),
    ((("千冶·刃", ()), ("大黑塔", ("高周波电锯",) * 3)),
     ("轮滑鞋", "轮滑鞋", "轮滑鞋", "幸运星"), "追逐星辰"),
    ((("大黑塔", ()),), ("红钻", "蓝钻", "折叠小刀", "生命之花"), cw.COMBO_EMBLEM),
])
def test_craft_respects_each_material_chain(loadouts, inventory, result, policy):
    action = planned_equipment(policy, equip_state(inventory, *loadouts))
    assert action == (cw.CraftEquipmentAction((herta.GEAR_RECIPES | herta.EMBLEM_INGREDIENTS)[result], result) if result else cw.SkipEquipAction())


def test_idle_product_satisfies_reservation_and_is_used_before_crafting(policy):
    state = equip_state(("永动机", "光能电池", "和平手枪", "和平手枪"), ("花火", ()))
    assert planned_equipment(policy, state) == cw.CraftEquipmentAction(herta.GEAR_RECIPES["蓄能帆"], "蓄能帆")
    state = equip_state(("永动机", "光能电池", "和平手枪", "和平手枪"), ("花火", ()), ("知更鸟", ()))
    assert planned_equipment(policy, state) == cw.EquipInventoryItemAction(state.board.field[1], "永动机")


def test_reforge_prioritizes_grenade_when_craftable_and_reserves_flag_material(policy):
    state = equip_state(("以太钻头", "量产型装甲"), ("花火", ()), reforge_charges=1)
    assert planned_equipment(policy, state) == cw.CraftEquipmentAction(herta.GEAR_RECIPES["闪光手榴弹"], "闪光手榴弹")
    assert planned_equipment(policy, replace(state, inventory=("以太钻头",) * 3)) == cw.SkipEquipAction()
    assert planned_equipment(policy, replace(state, inventory=("以太钻头",) * 4)) == cw.ReforgeItemAction("以太钻头")
    assert planned_equipment(policy, replace(state, inventory=("以太钻头",) * 4,
                                                reforge_charges=0)) == cw.SkipEquipAction()


@pytest.mark.parametrize("component", herta.BASIC_EQUIPMENT_ORDER)
def test_reforge_releases_each_component_only_after_reserving_its_chain(component, policy):
    assert planned_equipment(policy, equip_state((component,), reforge_charges=1)) == cw.SkipEquipAction()
    filler = ("胜利之旗", "胜利之旗")
    state = equip_state((component,), ("大黑塔", ("高周波电锯",) * 3), ("知更鸟", ("永动机", *filler)),
                        ("花火", ("蓄能帆", "闪光手榴弹", "星航履")),
                        ("刻律德菈", ("电磁弹射器", *filler)), ("寒鸦", ("星航履", *filler)),
                        ("千冶·刃", ("追逐星辰", *filler)), ("白露", ("痛觉阻断芯片", "生命之环", "很硬的甲")),
                        reforge_charges=1)
    expected = cw.SkipEquipAction() if component in ("生命之花", "量产型装甲") else cw.ReforgeItemAction(component)
    assert planned_equipment(policy, state) == expected


def test_flag_still_crafts_with_hanya_and_preserves_required_slot(policy):
    state = equip_state(("以太钻头", "以太钻头", "幸运星", "幸运星"),
                        ("大黑塔", ("高周波电锯",) * 3), ("寒鸦", ("轮滑鞋",)),
                        ("千冶·刃", ("追逐星辰", "轮滑鞋", "轮滑鞋")), ("白露", ()))
    assert planned_equipment(policy, state) == cw.CraftEquipmentAction(herta.GEAR_RECIPES["胜利之旗"], "胜利之旗")
    assert planned_equipment(policy, replace(state, inventory=("胜利之旗",))) == cw.EquipInventoryItemAction(
        state.board.field[1], "胜利之旗",
    )
    occupied = equip_state(("胜利之旗",), ("寒鸦", ("轮滑鞋", "胜利之旗")), ("白露", ()), ("缇宝", ()))
    assert planned_equipment(policy, occupied) == cw.EquipInventoryItemAction(occupied.board.field[-1], "胜利之旗")


@pytest.mark.parametrize("item", ("生命之环", "痛觉阻断芯片"))
@pytest.mark.parametrize("worn_count", (2, 3))
def test_fortune_defense_stays_in_bag_when_bailu_has_no_room(item, worn_count, policy):
    state = equip_state((item,), ("大黑塔", ()), ("花火", ("轮滑鞋", "闪光手榴弹")),
                        ("白露", ("痛觉阻断芯片",) * worn_count), ("缇宝", ()))
    expected = cw.EquipInventoryItemAction(state.board.field[2], item) if worn_count == 2 else cw.SkipEquipAction()
    assert planned_equipment(policy, state) == expected


@pytest.mark.parametrize("core_gear, stock, owner, rewards", [
    (2, (), "大黑塔", ("碎星斩舰刀", "高周波电锯", "星航履")),
    (3, (), "瓦尔特", ("永动机", "蓄能帆", "星航履")),
    (3, ("永动机", "星航履", "星航履"), "瓦尔特", ("蓄能帆",)),
    (3, ("永动机", "蓄能帆"), "刻律德菈", ("电磁弹射器", "星航履", "胜利之旗")),
    (3, ("永动机", "蓄能帆", "电磁弹射器"), "白露", ("生命之环", "痛觉阻断芯片", "胜利之旗", "流星飞翼")),
    (3, ("永动机", "蓄能帆", "电磁弹射器"), "风堇", ("生命之环", "痛觉阻断芯片", "胜利之旗", "流星飞翼")),
])
def test_fortune_target_follows_gear_gaps_in_field_and_bench(core_gear, stock, owner, rewards, policy):
    core = slot("front", 0, "大黑塔", front=True, back=False, equipment=core_gear)
    walter = slot("bench", 0, "瓦尔特", front=False, back=True)
    leader = slot("back", 0, "刻律德菈", front=False, back=True)
    sustain = slot("back", 1, "风堇" if owner == "风堇" else "白露", front=False, back=True)
    b = board(core, walter, leader, sustain, stage="1-3" if owner == "风堇" else "2-2")
    state = prep(b, inventory_items=stock, consumables=(cw.Consumable(cw.FORTUNE_TOKEN, (1700, 145), 1),))
    assert herta._consumable_plan(state, b) == cw.UseConsumableAction(
        cw.FORTUNE_TOKEN, next(s for s in b.slots if s.unit.name == owner),
    )
    assert herta._consumable_plan(replace(state, deferred_ops=frozenset((cw.FORTUNE_TOKEN,))), b) is None
    cards = tuple(cw.DialogCard(i, item) for i, item in enumerate(reversed(rewards)))
    popup = dialog(ui.FORTUNE_REWARD, *cards, board=b, inventory_items=stock)
    for target in (owner, None):
        state = replace(popup, consumable_target=target)
        for i in range(len(rewards)):
            index = len(rewards) - i - 1
            assert policy.decide_dialog(replace(state, cards=cards[:index + 1])) == cw.SelectDialogIndicesAction((index,))


@pytest.mark.parametrize("stars, reserves, charges, expected", [
    (1, (), (1, 0), None),
    (1, (), (1, 1), cw.PROJECTORS[1]),
    (1, (1,), (0, 1), cw.PROJECTORS[2]),
    (2, (2, 1), (1, 0), None),
    (2, (2, 1), (1, 1), cw.PROJECTORS[1]),
    (3, (), (9, 9), None),
])
def test_projector_thresholds_use_both_types_and_equivalent_copies(stars, reserves, charges, expected):
    core = slot("front", 0, "大黑塔", front=True, back=False, stars=stars)
    b = board(core, *(slot("bench", i, "大黑塔", front=True, back=False, stars=s)
                      for i, s in enumerate(reserves)))
    tools = tuple(cw.Consumable(name, (1610 + 45 * i, 145), count)
                  for i, (name, count) in enumerate(zip(cw.PROJECTORS[1:], charges)) if count)
    assert herta._consumable_plan(prep(b, consumables=tools), b) == (
        cw.UseConsumableAction(expected, core) if expected else None
    )


def test_intern_goes_to_benched_leader_before_noncombat_advance():
    core = slot("front", 0, "大黑塔", front=True, back=False)
    leader = slot("bench", 0, "刻律德菈", front=False, back=True)
    b = board(core, leader)
    item = cw.PROJECTORS[0]
    state = prep(b, advance_text="幕后茶歇", consumables=(cw.Consumable(item, (1600, 145), 1),))
    assert herta.HertaAutonomousStrategy().decide_prep(state) == cw.UseConsumableAction(item, leader)


@pytest.mark.parametrize("stock, worn, expected", [
    (("碎星斩舰刀·特权",), (), 0),
    ((), ("碎星斩舰刀",), 0),
    ((), (), 1),
])
def test_privilege_prefers_the_less_common_core_item_then_core_priority(stock, worn, expected, policy):
    core = slot("front", 0, "大黑塔", front=True, back=False, equipment=len(worn))
    b = board(core)
    state = dialog(cw.PRIVILEGE_CARD, cw.DialogCard(0, "高周波电锯·特权"), cw.DialogCard(1, "碎星斩舰刀·特权"),
                   board=b, inventory_items=stock, worn_gear=((core.point, worn),))
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((expected,))


def test_prep_opens_equipment_only_for_available_actions_or_mismatched_loadouts(policy):
    b = opening_team()
    deferred = frozenset(("经验", "商店"))
    assert policy.decide_prep(prep(b, inventory_items=("轮滑鞋",), deferred_ops=deferred)) == cw.AdvanceBoardAction()
    assert policy.decide_prep(prep(b, inventory_items=("高周波电锯",), deferred_ops=deferred,
                                  equip_done=True)) == cw.RunEquipAction()
    assert policy.decide_prep(prep(b, inventory_items=("高周波电锯",), deferred_ops=deferred,
                                  fast_mode=True)) == cw.AdvanceBoardAction()
    assert policy.decide_prep(prep(b, equip_sync_needed=True, deferred_ops=deferred)) == cw.RunEquipAction()


def test_prep_can_replace_a_full_incorrect_loadout_with_a_prepared_core_item():
    core = slot("front", 0, "大黑塔", front=True, back=False, equipment=3)
    b = board(core, stage="2-2")
    worn = ((core.point, ("高周波电锯", "碎星斩舰刀", "火力风暴潮")),)
    state = prep(b, disassembly_tool_ready=True, inventory_items=("折叠小刀", "折叠小刀"), worn_gear=worn)
    policy = herta.HertaAutonomousStrategy()
    assert policy.decide_prep(state) == cw.DisassembleAction(core, tool_point=(1700, 160))
    assert policy.decide_prep(replace(state, inventory_items=("折叠小刀",))) == cw.OpenShopAction()


def test_idle_boots_are_reserved_for_the_higher_priority_bench_target(policy):
    state = equip_state(("星航履",), ("花火", ("蓄能帆",)))
    crow = slot("bench", 0, "寒鸦", front=False, back=True)
    b = replace(state.board, slots=(*state.board.slots, crow))
    assert planned_equipment(policy, replace(state, board=b)) == cw.SkipEquipAction()
    equipped_crow = replace(crow, unit=replace(crow.unit, equipment=1))
    b = replace(b, slots=(*b.slots[:-1], equipped_crow))
    state = replace(state, board=b, worn_gear=(*state.worn_gear, (crow.point, ("星航履",))))
    assert planned_equipment(policy, state) == cw.EquipInventoryItemAction(b.field[0], "星航履")


# 事件、补给与武装箱

def test_encounter_selection_and_fallback(policy):
    state = dialog("遭遇节点", cw.DialogCard(0, "遭遇其三"), cw.DialogCard(1, "遭遇其二"))
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((0,))
    assert policy.decide_dialog(replace(state, refresh_remaining=1, refresh_available=True)) == (
        cw.RefreshEncounterAction(state.stage, state.cards, 1))
    first = cw.DialogCard(1, "遭遇其一")
    assert policy.decide_dialog(replace(state, cards=(state.cards[0], first))) == cw.SelectDialogIndicesAction((1,))
    assert policy.decide_dialog(dialog("遭遇节点", can_skip=True)) == cw.SkipDialogAction()


def test_dance_selects_available_partners_in_priority_order(policy):
    dancers = (cw.DialogCard(0, "花火"), cw.DialogCard(1, "星期日"), cw.DialogCard(2, "大黑塔"),
               cw.DialogCard(3, "知更鸟"))
    dance = dialog("梦境交织共舞", *dancers, page=cw.Page.DANCE, selection_count=2)
    assert policy.decide_dialog(dance) == cw.SelectDialogIndicesAction((2, 0))
    assert policy.decide_dialog(replace(dance, attempted_indices=frozenset({2}))) == cw.SelectDialogIndicesAction((0,))
    assert policy.decide_dialog(replace(dance, attempted_indices=frozenset({0}))) == cw.SelectDialogIndicesAction((2,))
    later_dance = replace(dance, cards=dancers[1:2] + dancers[3:])
    assert policy.decide_dialog(later_dance) == cw.SelectDialogIndicesAction((3, 1))


def test_dragon_choices_prefer_combo_and_the_first_affix(policy):
    assert policy.decide_dialog(
        dialog("双龙吟", cw.DialogCard(0, "治疗"), cw.DialogCard(1, "未知"), page=cw.Page.DRAGON_BOND, can_skip=False)
    ) == cw.SelectDialogIndicesAction((0,))
    assert policy.decide_dialog(dialog("双龙吟", cw.DialogCard(0, "治疗"), cw.DialogCard(1, "连击"),
                                       page=cw.Page.DRAGON_BOND)) == cw.SelectDialogIndicesAction((1,))
    assert policy.decide_dialog(dialog("苍龙濯世", cw.DialogCard(0, "词缀一"), cw.DialogCard(1, "词缀二"),
                                       page=cw.Page.DRAGON_CLEANSE)) == cw.SelectDialogIndicesAction((0,))


def test_event_choices_avoid_paid_and_risky_options(policy):
    assert policy.decide_dialog(dialog("机心巧匠改装", cw.DialogCard(0, "收费", price=2), cw.DialogCard(1, "免费", price=0),
                                       page=cw.Page.SVAROG_MODIFICATION)) == cw.SelectDialogIndicesAction((1,))
    effects = (cw.DialogCard(0, "有风险", "敌人获得额外伤害"), cw.DialogCard(1, "可用", "降低敌人属性"))
    for page in (cw.Page.GARDEN, cw.Page.HACK):
        assert policy.decide_dialog(dialog(page.value, *effects, page=page)) == cw.SelectDialogIndicesAction((1,))


def test_overflow_protects_core_when_the_only_sale_is_blocked(policy):
    junk = slot("bench", 0, "虎克", front=True, back=False)
    key = slot("bench", 1, "大黑塔", front=True, back=False)
    b = board(slot("front", 0, "星期日", front=True, back=True), junk, key, capacity=1, gold=0)
    state = cw.OverflowSnapshot(b.stage, b)
    assert policy.decide_overflow(state) == cw.OverflowSellAction(junk)
    assert isinstance(policy.decide_overflow(replace(state, blocked_points=frozenset({junk.point}))),
                      cw.OverflowAbortAction)


def test_supply_keeps_equipment_priority_for_single_pick(policy):
    supply = dialog("补给阶段",
                    cw.DialogCard(450, "白露", supply_item="痛觉阻断芯片"),
                    cw.DialogCard(950, "大黑塔", supply_item="高周波电锯"),
                    cw.DialogCard(1200, "花火", supply_item="反螺旋舞步"),
                    cw.DialogCard(1550, "星期日", supply_item="火力风暴潮"))
    assert policy.decide_dialog(supply) == cw.SelectDialogIndicesAction((950,))


def test_supply_uses_known_parts_but_blind_picks_start_left(policy):
    blank = tuple(cw.DialogCard(x) for x in ui.SUPPLY_CENTERS)
    state = dialog("补给阶段", *blank, stage="1-4")
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((250,))
    assert policy.decide_dialog(replace(state, refresh_available=True)) == cw.RefreshDialogAction()
    for name in ("", "佩佩"):
        cards = (*blank[:-1], cw.DialogCard(1670, name, supply_item="折叠小刀"))
        assert policy.decide_dialog(replace(state, cards=cards, refresh_available=True)) == (
            cw.SelectDialogIndicesAction((1670,)))
    snow = (*blank[:-1], cw.DialogCard(1670, "雪衣"))
    assert policy.decide_dialog(replace(state, stage="3-2", cards=snow,
                                        refresh_available=True)) == cw.SelectDialogIndicesAction((1670,))


@pytest.mark.parametrize("stage", ("1-8", "2-6", "3-6"))
def test_restricted_stage_never_refreshes_supply_but_allows_free_events(stage):
    policy = herta.HertaAutonomousStrategy()
    supply = dialog("补给阶段", cw.DialogCard(0, "白露", supply_item="生命之花"),
                    refresh_available=True, stage=stage)
    assert policy.decide_dialog(supply) == cw.SelectDialogIndicesAction((0,))
    assert policy.decide_dialog(replace(supply, refresh_remaining=1)) == cw.SelectDialogIndicesAction((0,))
    paid = dialog("改装", cw.DialogCard(0, "付费", price=2), cw.DialogCard(1, "未知"),
                  page=cw.Page.SVAROG_MODIFICATION, stage=stage, can_skip=True)
    assert policy.decide_dialog(paid) == cw.SkipDialogAction()
    free = replace(paid, cards=(*paid.cards, cw.DialogCard(2, "免费", price=0)))
    assert policy.decide_dialog(free) == cw.SelectDialogIndicesAction((2,))


@pytest.mark.parametrize("stage", ["1-4", "2-2"])
def test_early_supply_refresh_requires_knife_until_core_is_ready(stage, policy):
    cards = (
        cw.DialogCard(450, "白露", supply_item="光能电池"),
        cw.DialogCard(950, "知更鸟", supply_item="幸运星"),
        cw.DialogCard(1550, "昔涟", supply_item="折叠小刀"),
    )
    supply = dialog("补给阶段", *cards, stage=stage, refresh_available=True)
    assert policy.decide_dialog(supply) == cw.SelectDialogIndicesAction((1550,))
    assert policy.decide_dialog(replace(supply, inventory_items=("光能电池",) * 2)) == cw.SelectDialogIndicesAction((1550,))
    assert policy.decide_dialog(replace(supply, cards=cards[1:])) == cw.SelectDialogIndicesAction((1550,))
    supply = replace(supply, inventory_items=("永动机",))
    assert policy.decide_dialog(supply) == cw.SelectDialogIndicesAction((1550,))
    assert policy.decide_dialog(replace(supply, cards=cards[:2])) == cw.RefreshDialogAction()
    battery_only = replace(supply, cards=cards[:1])
    assert policy.decide_dialog(battery_only) == cw.RefreshDialogAction()
    assert policy.decide_dialog(replace(battery_only, refresh_available=False)) == cw.SelectDialogIndicesAction((450,))
    stocked = replace(supply, inventory_items=("折叠小刀",) * 3 + ("幸运星",) * 3)
    assert policy.decide_dialog(stocked) == cw.SelectDialogIndicesAction((450,))
    only_stars = replace(supply, cards=cards[:2], inventory_items=("幸运星",) * 3)
    assert policy.decide_dialog(only_stars) == cw.RefreshDialogAction()


@pytest.mark.parametrize("stage", ("1-4", "2-2"))
@pytest.mark.parametrize(("stock", "item", "should_refresh"), (
    ((), "轮滑鞋", True),
    ((), "高周波电锯、光能电池", True),
    ((), "折叠小刀、幸运星", False),
    ((), "高周波电锯", True),
    (("永动机",), "折叠小刀", False),
    (("永动机",), "幸运星", True),
    (("永动机",), "高周波电锯", True),
    (("永动机",), "碎星斩舰刀", True),
    (("永动机",), "轮滑鞋、折叠小刀", False),
    (("永动机",) + ("高周波电锯",) * 3, "幸运星", True),
    (("高周波电锯",) * 3, "折叠小刀", True),
    (("折叠小刀",) * 6, "幸运星", True),
    (("折叠小刀",) * 6, "光能电池", False),
))
def test_early_supply_refresh_checks_core_stock_and_priority_items(stage, stock, item, should_refresh, policy):
    state = dialog("补给阶段", cw.DialogCard(605, "白露", supply_item=item),
                   board=board(stage=stage, level=8), stage=stage, inventory_items=stock, refresh_available=True)
    picks = cw.SelectDialogIndicesAction((605,))
    assert policy.decide_dialog(state) == (cw.RefreshDialogAction() if should_refresh else picks)
    assert policy.decide_dialog(replace(state, refresh_available=False)) == picks


def test_second_plane_supply_recruits_after_perpetual_and_ignores_level_eight_snow(policy):
    names = ("缇宝", "风堇", "寒鸦", "昔涟", "千冶·刃")
    cards = tuple(cw.DialogCard(i, n) for i, n in enumerate(names)) + (
        cw.DialogCard(5, "白露", supply_item="轮滑鞋、光能电池"), cw.DialogCard(6, "千冶·刃"))
    state = dialog("补给阶段", *cards, board=board(), inventory_items=("高周波电锯",) * 3 + ("永动机",),
                   refresh_available=True)
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((4,))
    owned = board(slot("bench", 0, "千冶·刃", front=False, back=True),
                  slot("front", 0, "昔涟", front=True, back=False))
    state = replace(state, board=owned)
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((2,))
    assert policy.decide_dialog(replace(state, cards=cards[:5])) == cw.SelectDialogIndicesAction((2,))
    assert policy.decide_dialog(replace(state, inventory_items=("高周波电锯",) * 3)) == cw.SelectDialogIndicesAction((5,))
    assert policy.decide_dialog(replace(state, stage="1-4")) == cw.RefreshDialogAction()
    snow = cw.DialogCard(7, "雪衣")
    assert policy.decide_dialog(replace(state, cards=(*cards, snow))) == cw.SelectDialogIndicesAction((2,))


def test_second_plane_supply_includes_tibao_from_recruits_before_level_eight_with_combo(policy):
    core = slot("front", 0, "大黑塔", front=True, back=False, equipment=3)
    state = dialog("补给阶段", cw.DialogCard(0, "缇宝"), cw.DialogCard(1, "白露", supply_item="光能电池"),
                   board=board(core, level=7), inventory_items=("永动机",),
                   worn_gear=((core.point, (cw.COMBO_EMBLEM, *herta.CORE_GEAR)),))
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((0,))


def test_second_plane_supply_prioritizes_core(policy):
    cards = (cw.DialogCard(0, "白露", supply_item="碎星斩舰刀"),
             cw.DialogCard(1, "花火", supply_item="光能电池"), cw.DialogCard(2, "寒鸦"))
    state = dialog("补给阶段", *cards, board=board(), inventory_items=("永动机",) + ("高周波电锯",) * 2)
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((0,))


def test_global_basic_reward_order_and_generic_box_product_priority(policy):
    assert herta.BASIC_EQUIPMENT_ORDER == (
        "光能电池", "轮滑鞋", "和平手枪", "生命之花", "量产型装甲", "幸运星", "折叠小刀", "以太钻头",
    )
    for order in (herta.SUPPLY_ITEMS, herta.REWARD_ITEMS):
        assert tuple(item for item in order if item in cw.BASIC) == herta.BASIC_EQUIPMENT_ORDER
    for title in ("武装箱", "完整武装箱", "进阶武装箱", "特权武装箱", "选择装备"):
        state = dialog(title, cw.DialogCard(0, "高周波电锯"), cw.DialogCard(1, "火力风暴潮"),
                       cw.DialogCard(2, "光能电池"))
        expected = 0 if title == "进阶武装箱" else 1
        assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((expected,))


@pytest.mark.parametrize("title, stage", (("补给阶段", "1-4"), ("补给阶段", "2-2"),
                                              *((title, "3-2") for title in herta.SIMPLE_ITEM_CHOICES)))
def test_simple_equipment_rewards_use_acquisition_counts_and_global_ties(title, stage):
    names = ("以太钻头", "折叠小刀", "轮滑鞋", "和平手枪", "生命之花", "幸运星", "光能电池")
    cards = tuple(cw.DialogCard(i, "白露", supply_item=item) if title == "补给阶段" else cw.DialogCard(i, item)
                  for i, item in enumerate(names))
    acquired = (("轮滑鞋", 4), ("和平手枪", 2), ("生命之花", 2), ("幸运星", 3), ("光能电池", 9))
    policy = herta.HertaAutonomousStrategy()
    policy.record_equipment_reward(Counter(dict(acquired)).elements())
    state = dialog(title, *cards, stage=stage)
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((1,))
    state = replace(state, worn_gear=(((1, 2), ("永动机",)),))
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((1,))
    assert policy.decide_dialog(replace(state, cards=cards[2:])) == cw.SelectDialogIndicesAction((5,))
    assert policy.decide_dialog(replace(state, cards=cards[2:], inventory_items=("幸运星",) * 3)) == (
        cw.SelectDialogIndicesAction((4,))
    )
    full = replace(state, inventory_items=("碎星斩舰刀",) * 3)
    assert policy.decide_dialog(full) == cw.SelectDialogIndicesAction((4,))
    assert policy.decide_dialog(replace(full, worn_gear=())) == cw.SelectDialogIndicesAction((6,))
    assert policy.decide_dialog(replace(full, cards=cards[:4] + cards[5:])) == cw.SelectDialogIndicesAction((3,))
    assert policy.decide_dialog(replace(full, cards=cards[:2])) == cw.SelectDialogIndicesAction((1,))
    enough_parts = replace(state, inventory_items=("折叠小刀",) * 6, cards=cards[:-1])
    assert policy.decide_dialog(enough_parts) == cw.SelectDialogIndicesAction((4,))


def test_early_reward_counts_unverified_core_slots_and_falls_back_to_decomposed_stock(policy):
    core = slot("front", 0, "大黑塔", front=True, back=False, equipment=2)
    lead = slot("front", 1, "刻律德菈", front=True, back=True, equipment=1)
    state = dialog("简易武装箱", cw.DialogCard(0, "轮滑鞋"), cw.DialogCard(1, "和平手枪"),
                   cw.DialogCard(2, "折叠小刀"), board=board(core, lead),
                   worn_gear=((core.point, ("高周波电锯",)), (lead.point, ("电磁弹射器",))),
                   inventory_items=("碎星斩舰刀", "星航履"))
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((1,))
    info, _ = trace_text(policy)
    assert all(item in info for item in herta.BASIC_EQUIPMENT_ORDER)
    assert "轮滑鞋×2" in info and "和平手枪×1" in info
    policy.observe_inventory((), ())
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((0,))


def test_supply_selected_card_is_not_reranked(policy):
    state = dialog("补给阶段", cw.DialogCard(605, "白露", selected=True),
                   cw.DialogCard(960, "大黑塔"), refresh_available=True)
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction(())



@pytest.mark.parametrize("stage", ["1-4", "2-2", "3-2"])
def test_only_third_plane_still_seeks_boots_material_after_perpetual_and_sail(stage, policy):
    core = slot("front", 0, "大黑塔", front=True, back=False, equipment=3)
    robin = slot("front", 1, "知更鸟", front=True, back=False, equipment=1)
    sparkle = slot("front", 2, "花火", front=True, back=False, equipment=1)
    crow = slot("back", 0, "寒鸦", front=False, back=True, equipment=0)
    b = board(core, robin, sparkle, crow, stage=stage)
    cards = (cw.DialogCard(0, "花火", supply_item="幸运星"),
             cw.DialogCard(1, "白露", supply_item="光能电池"),
             cw.DialogCard(2, "知更鸟", supply_item="永动机"))
    state = dialog("补给阶段", *cards, board=b, stage=stage,
                   worn_gear=((core.point, ("高周波电锯",) * 3), (robin.point, ("永动机",)),
                              (sparkle.point, ("蓄能帆",))))
    expected = 1 if stage == "3-2" else 0
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((expected,))


def test_third_plane_supply_prefers_missing_recipe_ingredient_over_stock_already_allocated(policy):
    state = dialog("补给阶段",
                   cw.DialogCard(0, "刻律德菈", supply_item="轮滑鞋"),
                   cw.DialogCard(1, "花火", supply_item="和平手枪"),
                   stage="3-2", inventory_items=("高周波电锯",) * 3 + ("轮滑鞋",) * 3)
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((1,))


def test_third_plane_supply_picks_snow_then_equipment_that_is_still_needed(policy):
    core = slot("front", 0, "大黑塔", front=True, back=False, equipment=3)
    b = board(core, stage="3-2", level=9)
    cards = (
        cw.DialogCard(450, "风堇", supply_item="折叠小刀"),
        cw.DialogCard(950, "白露", supply_item="光能电池"),
        cw.DialogCard(1550, "雪衣"),
    )
    state = dialog("补给阶段", *cards, stage=b.stage, board=b, refresh_available=True,
                   worn_gear=((core.point, herta.CORE_GEAR + (herta.CORE_GEAR[0],)),))
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((1550,))
    state = replace(state, cards=cards[:2])
    assert policy.decide_dialog(state) == cw.RefreshDialogAction()
    state = replace(state, refresh_available=False)
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((950,))
    b = replace(b, slots=(replace(core, unit=replace(core.unit, equipment=0)),))
    assert policy.decide_dialog(replace(state, board=b, worn_gear=())) == cw.SelectDialogIndicesAction((450,))


# 补给刷新与回执

@pytest.mark.parametrize("scenario", ("new-cards", "quota-only", "button-gone", "debit-before-cards", "same-cards",
                                      "timeout", "late-equipment", "fifth-read", "late-node",
                                      "selected", "selection-count", "attempted", "no-button",
                                      "target-no-button", "review-timeout", "partial-timeout", "unsafe-timeout",
                                      "review-expired", "advanced-timeout", "slow-receipt", "receipt-expired",
                                      "partial-no-button", "exhausted", "unknown-layout", "unconfirmed-partial",
                                      "partial-refresh", "blank-refresh", "blank-receipt", "lost-layout"))
def test_autonomous_supply_dialog_refreshes_once_and_selects_current_cards(monkeypatch, decision_logs, scenario):
    task = CurrencyWars()
    task.autonomous_strategy = herta.HertaAutonomousStrategy()
    task.last_result_stage = "1-3"
    stage = "1-4"
    layout = ui.SUPPLY_CENTERS
    button = ui.Label("免费刷新", (125, 912))
    quota_point = (1420, 984)
    image = Image.new("RGB", (1, 1))
    original = ("轮滑鞋", "和平手枪", "生命之花", "量产型装甲", "以太钻头")
    fresh = original[:1] + ("折叠小刀",) + original[2:]
    selected = {layout[0]} if scenario == "selected" else set()
    already_selected = scenario in ("selected", "selection-count")
    now = [0.0]
    reads = []
    clicks = []

    def supply_frame(items, *, refresh=True, remaining=None, frame_stage=stage, known_layout=True):
        def supply_cards(centers, *, detailed, equipment_icons):
            assert centers == layout and detailed
            assert {"折叠小刀", "幸运星", "光能电池"} <= set(equipment_icons)
            return tuple((ui.Label("白露", (x, 566)), item, False) for x, item in zip(centers, items))

        labels = (button,) if refresh and scenario != "quota-only" else ()
        if remaining is not None:
            labels += (ui.Label(f"剩余次数：{remaining}", quota_point),)
        controls = ui.Frame(image, labels)
        return SimpleNamespace(
            page=cw.Page.CHOICE, choice="补给阶段", stage=frame_stage, gold=0, squad_health=None,
            supply_layout=layout if known_layout else None,
            supply_cards=supply_cards, choice_confirm=lambda: None, find=lambda *a, **k: None,
            supply_selected=lambda: already_selected, supply_card_selected=selected.__contains__,
            supply_refresh_button=controls.supply_refresh_button,
            supply_refresh_remaining=controls.supply_refresh_remaining,
            same_control=lambda point, older, old_point: point == old_point,
        )

    original_frame = supply_frame(original, remaining=1)
    unread_node = supply_frame(original, remaining=1, frame_stage=None)
    unknown_button = supply_frame(original, refresh=False)
    incomplete = supply_frame(original[:1] + ("",) + original[2:])
    partial_no_button = supply_frame(("", *fresh[1:]), refresh=False)
    new_frame = supply_frame(fresh, refresh=False, remaining=0, frame_stage=None)
    pre_click = {
        "late-equipment": [incomplete, supply_frame(fresh, remaining=1), supply_frame(fresh, remaining=1)],
        "fifth-read": [unknown_button, incomplete, unknown_button, original_frame, original_frame],
        "partial-timeout": [unknown_button, partial_no_button],
        "unsafe-timeout": [unknown_button, supply_frame((), refresh=False)],
    }.get(scenario, [])
    post_click = [new_frame, new_frame]
    if scenario == "button-gone":
        post_click = [unknown_button, unknown_button, *post_click]
    spent = supply_frame(original, refresh=False, remaining=0)
    if scenario == "debit-before-cards":
        post_click = [spent, spent, *post_click]
    if scenario == "same-cards":
        post_click = [spent, spent]
    if scenario == "late-node":
        pre_click = [original_frame]
    if scenario == "timeout":
        post_click = [unknown_button]
    if scenario == "unconfirmed-partial":
        post_click = [partial_no_button]
    if scenario == "blank-receipt":
        post_click = [supply_frame((), refresh=False, remaining=0)]
    if scenario == "lost-layout":
        post_click = [supply_frame((), refresh=False, known_layout=False)]
    if scenario == "slow-receipt":
        post_click = [spent, partial_no_button, partial_no_button, new_frame, new_frame]

    def observe(*, until=None):
        if clicks and scenario in ("slow-receipt", "receipt-expired"):
            assert until == 61  # 点击前读盘 1 秒，点击后另计 60 秒。
            now[0] += 10 if scenario == "slow-receipt" else 31
        else:
            now[0] += 8.65 if scenario == "no-button" else 1
        reads.append(bool(clicks))
        if not clicks and len(reads) == 3:
            if scenario in ("review-timeout", "partial-timeout", "unsafe-timeout", "advanced-timeout"):
                if scenario == "advanced-timeout":
                    task.frame = SimpleNamespace(page=cw.Page.BOARD, choice=None)
                now[0] = until
                raise runtime.CurrencyWarsReadTimeout("点击前读盘超时")
            if scenario == "review-expired":
                now[0] = until
        frames = post_click if clicks else pre_click
        if frames:
            task.frame = frames.pop(0)
        return task.frame

    def tap(frame, point, *, mark_sent=None, before_click=None, **kwargs):
        assert frame is task.frame
        clicks.append(point)
        if mark_sent is not None:
            mark_sent()
        if before_click is not None:
            before_click()

    def choose_supply(frame, received_layout, card, *, on_confirm):
        assert received_layout == layout
        if scenario in ("selected", "selection-count", "attempted"):
            assert (card.index if card else None) == (None if scenario == "selection-count" else layout[0])
        else:
            clicks.append((card.index, 566))
        on_confirm()
        return SimpleNamespace(page=cw.Page.BOARD, choice=None)

    initial = {"fifth-read": unknown_button, "no-button": unknown_button, "partial-no-button": partial_no_button,
               "partial-refresh": incomplete, "blank-refresh": supply_frame((), remaining=1),
               "target-no-button": supply_frame(fresh, refresh=False), "review-timeout": unknown_button,
               "partial-timeout": unknown_button, "unsafe-timeout": unknown_button,
               "review-expired": unknown_button, "advanced-timeout": unknown_button,
               "exhausted": supply_frame((), refresh=False), "late-node": unread_node,
               "unknown-layout": supply_frame(("", *fresh[1:]), refresh=False, known_layout=False)}
    task.frame = initial.get(scenario, original_frame)
    if scenario == "attempted":
        task.supply_pick = cw.DialogCard(layout[0], supply_item="光能电池")
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=lambda _: None))
    monkeypatch.setattr(runtime, "input_wait_limit", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(task, "_observe", observe)
    monkeypatch.setattr(task, "_tap", tap)
    monkeypatch.setattr(task, "_choose_supply", choose_supply)

    if scenario == "advanced-timeout":
        assert task._run_autonomous_dialog(task.frame).page == cw.Page.BOARD
        assert not clicks and reads == [False] * 3
        return
    if scenario in ("unknown-layout", "lost-layout"):
        for _ in range(2):
            with pytest.raises(CurrencyWarsPageBlocked):
                task._run_autonomous_dialog(task.frame)
        if scenario == "lost-layout":
            assert clicks == [button.point] and reads == [False] + [True] * 5
        else:
            assert not clicks and reads == [False] * 5
        return
    if scenario in ("exhausted", "unsafe-timeout"):
        assert task._run_autonomous_dialog(task.frame).page == cw.Page.BOARD
        assert clicks == [(layout[0], 566)]
        assert reads == [False] * (3 if scenario == "unsafe-timeout" else 5)
        return
    if scenario in ("partial-refresh", "blank-refresh"):
        assert task._run_autonomous_dialog(task.frame).page == cw.Page.BOARD
        assert clicks == [button.point, (layout[1], 566)]
        assert reads == [False] * 5 + [True] * (2 if scenario == "blank-refresh" else 5)
        if scenario == "partial-refresh":
            assert not any("补给已刷新一次" in line for line in decision_logs.info)
        return
    if scenario in ("unconfirmed-partial", "blank-receipt"):
        assert task._run_autonomous_dialog(task.frame).page == cw.Page.BOARD
        assert clicks == [button.point, (layout[0 if scenario == "blank-receipt" else 1], 566)]
        assert reads.count(True) == 5
        return
    if scenario == "receipt-expired":
        assert task._run_autonomous_dialog(task.frame).page == cw.Page.BOARD
        assert clicks == [button.point, (layout[1], 566)]
        assert reads.count(True) == 2
        assert any("刷新后识别候选超时" in line for line in decision_logs.warning)
        assert not any("补给已刷新一次" in line for line in decision_logs.info)
        return
    if scenario == "slow-receipt":
        assert task._run_autonomous_dialog(task.frame).page == cw.Page.BOARD
        assert clicks == [button.point, (layout[1], 566)]
        assert reads == [False] + [True] * 5
        receipts = [line for line in decision_logs.info if "补给刷新回执" in line]
        assert len(receipts) == 5
        assert all(part in receipts[-1] for part in ("5/5", "10.00", "余次=0", "白露/折叠小刀", "稳定=是"))
        assert "稳定=是" in receipts[2] and "未识别" in receipts[2]
        return
    if scenario == "late-node":
        current = task._run_autonomous_dialog(task.frame)
        # 节点在重读中才明确，先回流程按新节点重新作选择，禁止以旧节点刷新。
        assert current.stage == stage and not clicks
        assert task._run_autonomous_dialog(current).page == cw.Page.BOARD
        assert clicks == [button.point, (layout[1], 566)]
        return

    assert task._run_autonomous_dialog(task.frame).page == cw.Page.BOARD
    refreshed = scenario in (
        "new-cards", "quota-only", "button-gone", "debit-before-cards", "same-cards", "fifth-read", "timeout"
    )
    refresh_point = quota_point if scenario == "quota-only" else button.point
    expected_center = layout[1] if scenario in (
        "new-cards", "quota-only", "button-gone", "debit-before-cards", "fifth-read", "late-equipment",
        "partial-no-button", "target-no-button", "partial-timeout"
    ) else layout[2]
    if scenario in ("selected", "selection-count", "attempted"):
        assert not clicks
        return
    assert clicks == ([refresh_point] if refreshed else []) + [(expected_center, 566)]
    assert reads.count(False) <= 5
    if scenario == "fifth-read":
        assert reads.count(False) == 5
    if scenario == "target-no-button":
        assert reads == [False]
    if scenario in ("no-button", "partial-no-button", "review-timeout", "partial-timeout", "review-expired"):
        expected_reads = 5 if scenario in ("no-button", "partial-no-button") else 3
        assert reads == [False] * expected_reads
        assert any("跳过本节点刷新" in line for line in decision_logs.info)
        task.frame = original_frame
        assert task._run_autonomous_dialog(task.frame).page == cw.Page.BOARD
        assert reads == [False] * expected_reads
        assert len(clicks) == 2 and clicks[-1] in {(x, 566) for x in layout}
    if scenario == "timeout":
        assert any("已发出" in line and "回执" in line for line in decision_logs.warning)
        assert not any("补给已刷新一次" in line for line in decision_logs.info)
    if scenario == "same-cards":
        assert any("已核对扣次" in line for line in decision_logs.info)
    if scenario in ("new-cards", "quota-only"):
        task.frame = original_frame
        assert task._run_autonomous_dialog(task.frame).page == cw.Page.BOARD
        assert clicks == [refresh_point, (layout[1], 566), (layout[2], 566)]


@pytest.mark.parametrize("layout", (ui.SUPPLY_FOUR_CENTERS, ui.SUPPLY_CENTERS))
def test_unknown_supply_picks_leftmost_slot_and_confirms_once(monkeypatch, layout):
    task = SimCurrencyWars("normal")
    picked = []
    clicks = []
    reads = []

    def screen():
        frame = task.screen(cw.Page.CHOICE, choice="补给阶段")
        frame.supply_layout = layout
        frame.supply_cards = lambda *args, **kwargs: ()
        frame.supply_selected = lambda: bool(picked)
        frame.supply_card_selected = picked.__contains__
        frame.supply_refresh_remaining = 0
        frame.supply_refresh_button = frame.choice_confirm = lambda: None
        frame.find = lambda *args, **kwargs: None
        return frame

    def observe(*, until=None):
        reads.append(until)
        return screen()

    def tap(frame, point, *, before_click, **kwargs):
        assert task.frame is frame
        before_click()
        clicks.append(point)
        if point == (1692, 984):
            assert len(picked) == 1
            task.screen(cw.Page.BOARD)
        else:
            assert point[0] not in picked
            picked.append(point[0])
            screen()

    monkeypatch.setattr(task, "_observe", observe)
    monkeypatch.setattr(task, "_tap", tap)
    assert task._play_step(screen()).page == cw.Page.BOARD
    assert clicks == [(layout[0], 566), (1692, 984)]
    assert len(reads) >= 5 and len(set(reads[:5])) == 1
    assert task.supply_pick is None


# 模拟棋盘与完整备战流程

class SimFrame:
    """中文识别结果与回执，由模拟输入更新。"""

    def investment_selected_column(self):
        return None

    active_reward_node = False
    preparation_banner = False
    privilege_card_unlocated = False
    locked_bench_slots = black_hole_slots = frozenset()

    def __init__(self, task, page, *, offers=(), price=None, choice=None, detail_slot=None):
        self.task = task
        self.page = page
        self.offers = offers
        self.shop_refresh_price = price
        self.choice = choice
        self.stage = task.board.stage
        self.gold = task.board.gold
        self.level = task.board.level
        self.capacity = task.board.used, task.board.capacity
        self.experience = task.board.exp
        self.experience_cost = 4
        self.experience_gain = False
        self.squad_health = task.board.hp
        self.shop_open = page == cw.Page.SHOP
        self.reforge_charges = task.furnace_charges
        self.s2_consumables = task.tools if page == cw.Page.BOARD else ()
        self.detail_slot = detail_slot
        self.items = tuple((((1844, 1767, 1688, 1610, 1532)[i // 6], 248 + i % 6 * 77), name)
                           for i, name in enumerate(task.inventory))
        self.inventory_craft_prompt = ((800, 850), (1100, 850), task.recipe) if task.recipe else None
        self.inventory_craft_buttons = self.inventory_craft_prompt[:2] if self.inventory_craft_prompt else None

    @property
    def action_context(self):
        return self.page, self.stage, self.choice

    @property
    def board_advance(self):
        return ui.Label("出战", (1720, 951))

    def slots(self):
        return self.task.board.slots

    def field_slots(self):
        return tuple(s for s in self.slots() if s.zone != "bench")

    def bench_slots(self):
        return tuple(s for s in self.slots() if s.zone == "bench")

    def reward_orbs(self, *, include_large=False):
        return ()

    def opening_orbs(self):
        return ()

    def texts(self, area):
        return ()

    def halo_preview(self):
        return False

    def disassembly_tool(self):
        return self.task.wrench

    def crop(self, area):
        return np.zeros((5, 5, 3), np.uint8)

    def inventory_items(self):
        return tuple(point for point, _ in self.items)

    def inventory_equipment(self):
        return self.items

    def visible_inventory_equipment(self):
        return self.inventory_equipment()

    @property
    def smelting_furnace(self):
        return self.reforge_tool()

    def rail_entry(self):
        return None

    def wrench_charges(self, tool):
        return 2 if tool else None

    @property
    def inventory_cells(self):
        return tuple(cw.InventoryCell(point, True, name, False, False)
                     for point, name in self.visible_inventory_equipment())

    def gear_icon_marks(self, slot, count):
        return tuple((slot.point, i) for i in range(count))

    def worn_icons_match(self, slot, marks, previous):
        return marks == previous

    def card_equipment(self, slot):
        return next(s.unit.equipment for s in self.task.board.slots if s.point == slot.point)

    def card_stars(self, slot, *, separate_glow=False):
        return next(s.unit.stars for s in self.task.board.slots if s.point == slot.point and s.unit)

    def card_star_pattern_matches(self, slot, stars):
        return False  # 模拟读数本身没有提供可复核的星标图像。

    def slot_portrait_matches(self, point, portrait):
        return self.slot_occupied(point) and np.array_equal(self.slot_mark(point), portrait)

    def reforge_tool(self):
        return (1180, 930) if self.reforge_charges else None

    def equipped_names(self):
        assert self.page == cw.Page.DETAIL
        return tuple(self.task.loadouts.get(self.detail_slot.unit.name, ()))

    def equipped_slots(self):
        assert self.page == cw.Page.DETAIL
        occupied = np.array([[[0, 0, 0]], [[100, 100, 100]]], dtype=np.uint8)
        empty = np.zeros_like(occupied)
        count = len(self.task.loadouts.get(self.detail_slot.unit.name, ()))
        return (occupied,) * count + (empty,) * (3 - count)

    @property
    def sell_price(self):
        return 2 if self.page == cw.Page.DETAIL else None

    def employee_name(self, *, local=False):
        return self.detail_slot.unit.name if self.detail_slot else None

    def employee_deployment_locked(self):
        return False

    def equipment_refused(self):
        return False

    def shop_price_matches(self, offer):
        return offer in self.offers

    def shop_slot_empty(self, column):
        return not any(card.column == column for card in self.offers)

    def shop_changed(self, before, column):
        return before.shop_slot_empty(column) != self.shop_slot_empty(column)

    def shop_catalog_changed(self, before):
        return self.offers != before.offers

    @property
    def shop_auto_refreshing(self):
        return False

    def find(self, *texts, **kwargs):
        text = texts[0]
        return ui.Label(text, (1550, 890))

    def assigned_halo(self, point):
        return False

    def slot_occupied(self, point):
        return any(s.point == point and s.occupied for s in self.slots())

    def slot_mark(self, point):
        name = next((s.unit.name for s in self.slots() if s.point == point and s.unit), "")
        return np.resize(np.frombuffer(name.encode("utf-8") or b"\0", dtype=np.uint8), (12, 12, 3))


class SimCurrencyWars(CurrencyWars):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.configured_strategy = HIGH_HERTA
        self._set_strategy_for_mode(mode)
        self.board = opening_team(mode=mode)
        self.inventory = ["高周波电锯"]
        self.loadouts = {}
        self.furnace_charges = 0
        self.tools = ()
        self.wrench = None
        self.recipe = None
        self.events = []
        self.price = 0
        self.offers = ()
        self.refreshed = False
        self.pointer_parked_stage = self.board.stage
        self._inmatch_guide_pending = False
        self.frame = self.screen(cw.Page.BOARD)

    def screen(self, page, **kwargs):
        self.frame = SimFrame(self, page, **kwargs)
        return self.frame

    def _settle_board(self, frame):
        return frame

    def _read_board(self, frame, **kwargs):
        self.last_board = self.board
        return frame, self.board

    def _box_button(self, frame):
        return None

    def _open_shop(self, frame):
        self.events.append("open")
        return self.screen(cw.Page.SHOP, offers=self.offers, price=self.price)

    def _settle_shop(self, frame):
        return frame

    def _close_shop(self, frame):
        self.events.append("close")
        return self.screen(cw.Page.BOARD)

    def _action(self, frame, locate, send, after, message, **kwargs):
        args = locate(frame)
        assert args is not None, message
        send(frame, *args, mark_sent=lambda: None)
        if not after(self.frame):
            if self.frame.page == cw.Page.SHOP:
                self.screen(cw.Page.SHOP, offers=self.frame.offers, price=self.frame.shop_refresh_price)
            elif self.frame.page == cw.Page.BOARD and frame.page == cw.Page.INVENTORY_CRAFT:
                self.screen(cw.Page.BOARD)
            if not after(self.frame):
                raise runtime.CurrencyWarsReceiptTimeout(message)
        return self.frame

    def _tap(self, frame, point, *, before_click=None, **kwargs):
        if before_click:
            before_click()
        if frame.page == cw.Page.DETAIL:
            assert point == frame.find("出售").point
            victim = frame.detail_slot
            name = victim.unit.name
            self.inventory.extend(item for item in self.loadouts.pop(name, ()) if item != "翻飞之币")
            self.board = replace(
                self.board, gold=self.board.gold + frame.sell_price,
                used=self.board.used - int(victim.zone != "bench"),
                slots=tuple(herta._empty(s) if s.point == victim.point else s for s in self.board.slots),
            )
            self.events.append(("sell", name))
            self.screen(cw.Page.BOARD)
            return
        if frame.page == cw.Page.INVENTORY_CRAFT:
            recipe = self.recipe
            self.recipe = None
            if point == frame.inventory_craft_prompt[1]:
                for item in recipe.ingredients:
                    self.inventory.remove(item)
                self.inventory.append(recipe.name)
                self.events.append(("craft", recipe.name))
            self.screen(cw.Page.BOARD)
            return
        if frame.page != cw.Page.SHOP:
            raise AssertionError(f"Unsimulated tap {frame.page} {point}")
        if not self.refreshed and not self.offers:
            self.events.append("refresh")
            self.refreshed = True
            self.price = 99
            self.offers = (offer("千冶·刃", 4, back=True, front=True),)
        else:
            self.events.append("buy")
            bought = self.offers[0]
            self.offers = ()
            reserve = slot("bench", self.board.empty_bench[0].index, bought.name,
                           front=bought.front, back=bool(bought.back), stars=bought.stars)
            self.board = replace(self.board, gold=self.board.gold - bought.cost,
                                 slots=tuple(reserve if s.point == reserve.point else s for s in self.board.slots))
        self.screen(cw.Page.SHOP, offers=self.offers, price=self.price)

    def _dispatch_input(self, send, *args, mark_sent=None, before_input=None, **kwargs):
        assert args == ("f",)
        before_input()
        self.events.append("exp")
        self.board = replace(self.board, level=self.board.level + 1, capacity=self.board.capacity + 1,
                             exp=(0, 16), gold=self.board.gold - 4)
        self.screen(cw.Page.BOARD)
        return True

    def _move(self, frame, board_before, source, destination, **kwargs):
        assert kwargs["action"].source == source
        self.events.append("move")
        slots = tuple(replace(s, unit=next(r.unit for r in self.board.slots if r.point == source.point), occupied=True) if s.point == destination.point else
                      replace(s, unit=None, occupied=False) if s.point == source.point else s for s in self.board.slots)
        self.board = replace(self.board, slots=slots, used=board_before.used + (source.zone == "bench") - (destination.zone == "bench"))
        self._move_autonomous_worn(source, destination)
        return self.screen(cw.Page.BOARD)

    def _open_equipment(self, frame, slot, *, keep_full_detail=False):
        assert keep_full_detail
        self.events.append(("detail", slot.unit.name))
        return self.screen(cw.Page.DETAIL, detail_slot=slot)

    def _open_detail(self, frame, slot, *, check_portrait=False, ready=None):
        assert check_portrait and frame.slot_occupied(slot.point)
        if ready is not None:
            assert ready(frame)
        self.events.append(("sale-detail", slot.unit.name))
        detail = self.screen(cw.Page.DETAIL, detail_slot=slot)
        detail.return_page = frame.page
        return detail

    def _close_detail(self, frame):
        assert frame.page == cw.Page.DETAIL
        return self.screen(getattr(frame, "return_page", cw.Page.BOARD))

    def _drag(self, frame, start, end, *, page=cw.Page.BOARD, mark_sent, duration=0.5, end_pause=0.10, before_drag=None):
        assert mark_sent and page == cw.Page.BOARD
        if before_drag:
            before_drag()
        if start == frame.disassembly_tool():
            target = next(s for s in self.board.slots if s.point == end)
            gear = self.loadouts.pop(target.unit.name)
            self.inventory.extend(item for item in gear if item != "翻飞之币")
            if "翻飞之币" in gear:
                self.loadouts[target.unit.name] = ["翻飞之币"]
            updated = replace(target, unit=replace(target.unit, equipment=gear.count("翻飞之币")))
            self.board = replace(self.board, slots=tuple(updated if s == target else s for s in self.board.slots))
            self.events.append(("disassemble", target.unit.name))
            self.wrench = None
            self.screen(cw.Page.BOARD)
            return
        stock = dict(frame.visible_inventory_equipment())
        if start == frame.reforge_tool():
            item = stock[end]
            assert item in self.autonomous_strategy.reforgeable_items
            self.inventory.remove(item)
            converted = {"幸运星": "生命之花", cw.RED_DIAMOND: cw.BLUE_DIAMOND, cw.BLUE_DIAMOND: cw.RED_DIAMOND}
            self.inventory.append(converted.get(item, "幸运星"))
            self.furnace_charges -= 1
            self.events.append(("reforge", item))
            self.screen(cw.Page.BOARD)
            return
        end = next((p for p in stock if runtime.synthesis_drop_point(p) == end), end)
        if end in stock:
            parts = stock[start], stock[end]
            recipes = cw.S2_RECIPES | cw.S2_EMBLEM_RECIPES
            result = next(item for pair, item in recipes.items() if Counter(pair) == Counter(parts))
            self.recipe = cw.Equipment(result, parts)
            self.screen(cw.Page.INVENTORY_CRAFT)
            return
        item = stock[start]
        self.inventory.remove(item)
        target = next(s for s in self.board.slots if s.point == end)
        worn = self.loadouts.setdefault(target.unit.name, [])
        worn.append(item)
        updated = replace(target, unit=replace(target.unit, equipment=len(worn)))
        self.board = replace(self.board, slots=tuple(updated if s == target else s for s in self.board.slots))
        self.events.append(("equip", target.unit.name, item))
        self.screen(cw.Page.BOARD)

    def _advance_board(self, frame, fight):
        self.events.append("advance")
        return self.screen(cw.Page.BATTLE)

    def _watch_battle(self, frame):
        self.events.append("watch")
        return frame


class ConsumableSim(SimCurrencyWars):
    def __init__(self, item, rewards=(), *, delivers=True, title=None, received_item=None):
        super().__init__("normal")
        self.tools = (cw.Consumable(item, (1650, 153), 1),)
        self.reward_names = rewards
        self.selected_reward = None
        self.selection_point = None
        self.delivers = delivers
        self.reward_title = title or item
        self.received_item = received_item
        self.inventory = []

    def screen(self, page, **kwargs):
        frame = super().screen(page, **kwargs)
        if page == cw.Page.CHOICE:
            frame.s2_consumable_reward_cards = lambda: tuple(
                ui.Label(name, (550 + i * 175, 317)) for i, name in enumerate(self.reward_names))
            frame.matching = lambda *args: ()
            frame.choice_confirm = lambda: ui.Label("确认", (960, 877))
        return frame

    def _observe(self, **kwargs):
        return self.frame

    def _action(self, frame, locate, send, after, message, **kwargs):
        args = locate(frame)
        if args is None:
            raise CurrencyWarsActionUnready(message)
        send(frame, *args, mark_sent=lambda: None)
        if not (after(self.frame) or after(self.frame)):
            raise runtime.CurrencyWarsReceiptTimeout(message)
        return self.frame

    def _drag(self, frame, start, end, *, before_drag=None, **kwargs):
        if not self.tools or start != self.tools[0].point:
            return super()._drag(frame, start, end, before_drag=before_drag, **kwargs)
        if before_drag:
            before_drag()
        item = self.tools[0].name
        target = next(s for s in self.board.slots if s.point == end)
        self.events.append(("use", item, target.unit.name))
        if item in cw.PROJECTORS:
            self.tools = ()
            other = next(s for s in self.board.empty_bench)
            if self.delivers:
                self.board = replace(self.board, slots=tuple(
                    replace(s, unit=replace(target.unit, equipment=0), occupied=True) if s == other else s
                    for s in self.board.slots
                ))
            self.screen(cw.Page.BOARD)
        else:
            self.screen(cw.Page.CHOICE, choice=self.reward_title)

    def _tap(self, frame, point, *, before_click=None, **kwargs):
        if frame.page != cw.Page.CHOICE:
            return super()._tap(frame, point, before_click=before_click, **kwargs)
        if before_click:
            before_click()
        if point == frame.choice_confirm().point:
            self.events.append(("confirm", self.selected_reward))
            self.tools = ()
            if self.delivers:
                self.inventory.append(self.received_item or self.selected_reward)
            self.screen(cw.Page.BOARD)
        else:
            self.selected_reward = next(c.text for c in frame.s2_consumable_reward_cards() if c.point[0] == point[0])
            self.selection_point = point
            self.events.append(("select", self.selected_reward))


@pytest.mark.parametrize("item, title, rewards, gear", [
    (cw.FORTUNE_TOKEN, ui.FORTUNE_REWARD, ("星航履", "高周波电锯", "碎星斩舰刀"), "碎星斩舰刀"),
    (cw.FORTUNE_TOKEN, ui.EQUIPMENT_REWARD, ("星航履", "高周波电锯", "碎星斩舰刀"), "碎星斩舰刀"),
    (cw.PRIVILEGE_CARD, cw.PRIVILEGE_CARD, ("高周波电锯·特权", "碎星斩舰刀·特权"), "碎星斩舰刀·特权"),
    (cw.PRIVILEGE_CARD, ui.EQUIPMENT_REWARD, ("高周波电锯·特权", "碎星斩舰刀·特权"), "碎星斩舰刀·特权"),
])
def test_consumable_reward_confirms_delivery_counts_and_equips(item, title, rewards, gear, monkeypatch):
    task = ConsumableSim(item, rewards, title=title)
    owner = herta.CORE
    core = slot("front", 0, owner, front=True, back=False)
    task.board = board(core)
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False, get_value=lambda _, default: default))
    task.last_board = task.board
    state = prep(task.board, consumables=task.tools)
    action = task.autonomous_strategy.decide_prep(state)
    assert action == cw.UseConsumableAction(item, core)
    task.autonomous_equip_done.add(task.board.stage)
    frame = task._execute_autonomous_prep(task.screen(cw.Page.BOARD), task.board, action)
    assert frame.page == cw.Page.CHOICE and task.events == [("use", item, owner)]
    popup = task._autonomous_dialog_snapshot(frame)
    assert (popup.consumable_item, popup.consumable_target) == (item, owner)
    assert not task.autonomous_strategy.basic_acquired and not task.autonomous_strategy.inherited_gear
    frame = task._play_step(frame)
    assert task.events == [("use", item, owner), ("select", gear), ("confirm", gear)]
    assert task.selection_point[1] == (220 if title == ui.FORTUNE_REWARD else 317)
    assert task._consumable_reward is None and not task.autonomous_equip_done
    assert task.autonomous_strategy.basic_acquired == {"折叠小刀": 2}
    assert task._run_autonomous_inventory_equip(frame, task.board).page == cw.Page.BOARD
    assert task.loadouts[owner] == [gear]
    assert task.autonomous_strategy.basic_acquired == {"折叠小刀": 2}
    assert not task.autonomous_strategy.inherited_gear
    task._reset_match_state()
    assert not task.autonomous_strategy.basic_acquired and not task.autonomous_strategy.basic_spent


@pytest.mark.parametrize("zone", ("front", "bench"))
def test_full_core_uses_privilege_then_disassembles_and_equips_from_inventory(zone, monkeypatch):
    blade = "碎星斩舰刀·特权"
    saw = "高周波电锯"
    task = ConsumableSim(cw.PRIVILEGE_CARD, (f"{saw}·特权", blade))
    core = slot(zone, 0, herta.CORE, front=True, back=False, equipment=3)
    field = (slot("front", 0, "花火", front=True, back=True),) if zone == "bench" else ()
    task.board = task.last_board = board(core, *field)
    task.loadouts[herta.CORE] = [saw] * 3
    task._remember_autonomous_worn(core, (saw,) * 3)
    task.wrench = (1580, 155)
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False, get_value=lambda _, default: default))
    state = prep(task.board, worn_gear=((core.point, (saw,) * 3),),
                 consumables=task.tools, disassembly_tool_ready=True, wrench_point=task.wrench)
    use_card = task.autonomous_strategy.decide_prep(state)
    assert use_card == cw.UseConsumableAction(cw.PRIVILEGE_CARD, core)
    popup = task._execute_autonomous_prep(task.screen(cw.Page.BOARD), task.board, use_card)
    assert task.events == [("use", cw.PRIVILEGE_CARD, herta.CORE)]
    frame = task._play_step(popup)
    assert task.inventory == [blade] and not task.autonomous_strategy.inherited_gear
    state = replace(state, consumables=(), inventory_items=tuple(task.inventory), deferred_ops=frozenset(("部署",)))
    disassemble = task.autonomous_strategy.decide_prep(state)
    assert disassemble == cw.DisassembleAction(core, tool_point=task.wrench)
    frame = task._execute_autonomous_prep(frame, task.board, disassemble)
    deferred = replace(state, deferred_ops=task._autonomous_deferred(task.board.stage))
    assert herta._blocked_loadout(deferred, state.board, task.autonomous_strategy.inherited_gear) is None
    assert task._run_autonomous_inventory_equip(frame, task.board).page == cw.Page.BOARD
    assert task.loadouts[herta.CORE] == [blade, saw, saw]
    assert task.inventory == [saw] and not task.autonomous_strategy.inherited_gear


def test_full_privileged_core_does_not_disassemble():
    core = slot("front", 0, herta.CORE, front=True, back=False, equipment=3)
    b = board(core)
    state = prep(b, inventory_items=("碎星斩舰刀·特权",), disassembly_tool_ready=True,
                 worn_gear=((core.point, ("高周波电锯·特权", "碎星斩舰刀·特权", "星航履·特权")),))
    assert herta._blocked_loadout(state, b, {}) is None


def test_privilege_reported_as_existing_normal_variant_never_creates_inheritance(decision_logs):
    blade = "碎星斩舰刀"
    task = ConsumableSim(cw.PRIVILEGE_CARD, (f"{blade}·特权",), received_item=blade)
    task.inventory = [blade]
    core = task.board.field[0]
    popup = task._execute_autonomous_prep(task.screen(cw.Page.BOARD), task.board,
                                         cw.UseConsumableAction(cw.PRIVILEGE_CARD, core))
    assert task._play_step(popup).page == cw.Page.BOARD
    assert task.inventory == [blade, blade] and not task.autonomous_strategy.inherited_gear
    assert task.autonomous_strategy.basic_acquired == {"折叠小刀": 2}
    assert any("暂无法按特权装备重新配装" in line for line in decision_logs.warning)


@pytest.mark.parametrize("item, rewards, expected", [
    (cw.FORTUNE_TOKEN, ("高周波电锯", "碎星斩舰刀"), "碎星斩舰刀"),
    (cw.PRIVILEGE_CARD, ("高周波电锯·特权", "碎星斩舰刀·特权"), "碎星斩舰刀·特权"),
])
def test_recovers_consumable_reward_without_original_drag(item, rewards, expected):
    task = ConsumableSim(item, rewards)
    task.tools = ()
    assert task._play_step(task.screen(cw.Page.CHOICE, choice=item)).page == cw.Page.BOARD
    assert task.events == [("select", expected), ("confirm", expected)]
    assert task.inventory == [expected] and not task.autonomous_strategy.basic_acquired
    task._observe_autonomous_inventory(task.board.stage, tuple(task.inventory), ())
    assert task.autonomous_strategy.basic_acquired == {"折叠小刀": 2}
    assert task._consumable_reward is None and not task.autonomous_strategy.inherited_gear


@pytest.mark.parametrize("item, rewards, chosen", [
    (cw.FORTUNE_TOKEN, ("连击星徽", "绝对热量", "电磁弹射器", "随便骰子"), "电磁弹射器"),
    (cw.FORTUNE_TOKEN, ("天基轨道炮", "未唱名面具", "虫洞掘进钻头", "斩首行动"), "天基轨道炮"),
    (cw.FORTUNE_TOKEN, ("天基轨道炮", "天基轨道炮", "未唱名面具", "斩首行动"), "未唱名面具"),
    (cw.FORTUNE_TOKEN, ("天基轨道炮", "天基轨道炮"), "天基轨道炮"),
    (cw.PRIVILEGE_CARD, ("痛觉阻断芯片·特权", "光速螺旋桨·特权"), "痛觉阻断芯片·特权"),
])
def test_consumable_without_preferred_rewards_falls_back_and_confirms_delivery(item, rewards, chosen):
    task = ConsumableSim(item, rewards)
    core = slot("front", 0, "大黑塔", front=True, back=False, equipment=3 if item == cw.FORTUNE_TOKEN else 0)
    walter = slot("bench", 0, "瓦尔特", front=False, back=True)
    target = walter if item == cw.FORTUNE_TOKEN else core
    task.board = board(core, walter)
    task.inventory = ["星航履", "星航履"] if item == cw.FORTUNE_TOKEN else []
    state = prep(task.board, inventory_items=tuple(task.inventory), consumables=task.tools)
    action = herta._consumable_plan(state, task.board)
    assert action == cw.UseConsumableAction(item, target)

    frame = task._execute_autonomous_prep(task.screen(cw.Page.BOARD), task.board, action)
    assert frame.page == cw.Page.CHOICE and task.events == [("use", item, target.unit.name)]
    updated = task._play_step(frame)
    assert updated.page == cw.Page.BOARD
    assert task.events == [("use", item, target.unit.name), ("select", chosen), ("confirm", chosen)]
    assert task.inventory[-1] == chosen and not task.tools
    assert task.autonomous_strategy.basic_acquired == cw.basic_equipment_counts((chosen,))


def test_consumable_without_any_readable_reward_stops_at_the_popup(monkeypatch):
    task = ConsumableSim(cw.FORTUNE_TOKEN)
    target = task.board.field[0]
    action = cw.UseConsumableAction(cw.FORTUNE_TOKEN, target)
    monkeypatch.setattr(task, "_wait", lambda *args: None)
    frame = task._execute_autonomous_prep(task.screen(cw.Page.BOARD), task.board, action)
    with pytest.raises(CurrencyWarsPageBlocked, match="未稳定识别到任何可选装备"):
        task._play_step(frame)
    assert task.events == [("use", cw.FORTUNE_TOKEN, target.unit.name)]
    assert not task.autonomous_strategy.basic_acquired


def test_unconfirmed_tool_does_not_credit_and_is_deferred(monkeypatch):
    task = ConsumableSim(cw.FORTUNE_TOKEN, ("碎星斩舰刀",), delivers=False)
    core = task.board.field[0]
    action = cw.UseConsumableAction(cw.FORTUNE_TOKEN, core)
    monkeypatch.setattr(task, "_wait", lambda *args: None)
    frame = task._execute_autonomous_prep(task.screen(cw.Page.BOARD), task.board, action)
    assert task._play_step(frame).page == cw.Page.BOARD
    assert not task.autonomous_strategy.basic_acquired and not task.inventory
    assert (task.board.stage, cw.FORTUNE_TOKEN) in task.deferred_operations
    assert task.events.count(("use", cw.FORTUNE_TOKEN, "大黑塔")) == 1


@pytest.mark.parametrize("fresh_count", [8, None])
def test_unknown_projector_rechecks_twice_before_deciding(monkeypatch, decision_logs, fresh_count):
    task = ConsumableSim("员工投影仪")
    task.board = board(slot("front", 0, "大黑塔", front=True, back=False, stars=2),
                       slot("bench", 0, "大黑塔", front=True, back=False), slot("bench", 1),
                       stage="3-2", capacity=1)
    task.pointer_parked_stage = task.board.stage
    task.tools = (replace(task.tools[0], charges=None),)
    frame = task.screen(cw.Page.BOARD)
    observations = []
    actions = []

    def observe():
        observations.append(task.frame)
        assert len(observations) <= 2
        if len(observations) == 2:
            task.tools = (replace(task.tools[0], charges=fresh_count),)
        return task.screen(cw.Page.BOARD)

    def execute(current, team, action):
        actions.append(action)
        return task.screen(cw.Page.BATTLE)

    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    monkeypatch.setattr(task, "_observe", observe)
    monkeypatch.setattr(task, "_execute_autonomous_prep", execute)
    task._run_autonomous_prepare(frame)
    assert len(observations) == 2 and len(actions) == 1
    if fresh_count:
        assert actions[0] == cw.UseConsumableAction("员工投影仪", task.board.field[0])
        assert any("折合4张" in line and "还缺5张" in line for line in decision_logs.info)
    else:
        assert not isinstance(actions[0], cw.UseConsumableAction)
        assert any("次数未确认" in line for line in decision_logs.info)


def test_temporary_contract_uses_five_projectors_to_reach_three_stars(monkeypatch, decision_logs):
    task = ConsumableSim("员工投影仪")
    task.tools = (replace(task.tools[0], charges=8),)

    def team(stars):
        core = slot("front", 0, "大黑塔", front=True, back=False, stars=stars[0], equipment=3)
        copies = [slot("bench", i, "大黑塔", front=True, back=False, stars=s) for i, s in enumerate(stars[1:])]
        return board(core, *copies, *(slot("bench", i) for i in range(len(copies), 4)), stage="3-2")

    task.board = team((2, 1))
    frame = task.screen(cw.Page.BOARD)
    after_use = iter(((2, 1, 1), (2, 2), (2, 2, 1), (2, 2, 1, 1), (3,)))

    def drag(current, origin, target, **kwargs):
        tool = task.tools[0]
        assert origin == tool.point and target == task.board.field[0].point
        kwargs["before_drag"]()
        task.board = team(next(after_use))
        task.tools = (replace(tool, charges=tool.charges - 1),)
        task.screen(cw.Page.BOARD)
        return True

    monkeypatch.setattr(task, "_drag", drag)
    for count in range(8, 3, -1):
        action = herta._consumable_plan(prep(task.board, consumables=task.tools), task.board)
        assert action == cw.UseConsumableAction("员工投影仪", task.board.field[0])
        frame = task._use_autonomous_consumable(frame, task.board, action)
        assert frame.s2_consumables[0].charges == count - 1
    assert task.confirmed_copies["大黑塔"] == 9
    assert herta._consumable_plan(prep(task.board, consumables=task.tools), task.board) is None
    assert any("剩余次数 4 → 3" in line and "等价张数 8 → 9" in line for line in decision_logs.info)


@pytest.mark.parametrize("item, name", zip(cw.PROJECTORS, ("刻律德菈", "大黑塔", "大黑塔")))
def test_projector_driver_requires_a_copy_in_addition_to_tool_deduction(item, name):
    for delivers in (True, False):
        task = ConsumableSim(item, delivers=delivers)
        target = slot("bench", 0, name, front=True, back=True)
        task.board = board(target, slot("bench", 1))
        frame = task.screen(cw.Page.BOARD)
        action = cw.UseConsumableAction(item, target)
        if delivers:
            assert task._use_autonomous_consumable(frame, task.board, action).page == cw.Page.BOARD
            assert len(herta._owned(task.board, name)) == 2 and not task.tools
        else:
            with pytest.raises(runtime.CurrencyWarsReceiptTimeout, match="复制到账"):
                task._use_autonomous_consumable(frame, task.board, action)
        assert task.events == [("use", item, name)]


@pytest.mark.parametrize("outcome", ["success", "twice", "sent", "next_stage"])
def test_projector_shop_interrupt_only_replans_once_before_dispatch(monkeypatch, outcome):
    task = ConsumableSim("员工投影仪")
    item = task.tools[0]
    task.tools += (cw.Consumable("完美投影仪", (1550, 153), 1),)
    core = slot("front", 0, "大黑塔", front=True, back=False)
    task.board = board(core, slot("bench", 0), stage="2-6")
    start = task.screen(cw.Page.BOARD)
    key = task.board.stage, item.name
    task.slot_cache["front", 0] = identity = runtime.SlotIdentity(
        start.slot_mark(core.point).astype(np.int16), "大黑塔", True, start.slot_mark(core.point), 1)
    monkeypatch.setattr(task, "_stable_preparation", lambda *_: task.frame)
    original = task._drag

    def interrupted(*args, **kwargs):
        if outcome == "sent":
            kwargs["before_drag"]()
        if outcome == "next_stage":
            task.board = replace(task.board, stage="2-7")
            task.screen(cw.Page.BOARD)
        else:
            task.screen(cw.Page.SHOP)
        raise CurrencyWarsActionUnready("操作环境变化")

    def plan():
        return herta._consumable_plan(prep(task.board, consumables=task.tools,
                                          deferred_ops=task._autonomous_deferred(task.board.stage)), task.board)

    monkeypatch.setattr(task, "_drag", interrupted)
    fresh = task._execute_autonomous_prep(start, task.board, plan())
    assert fresh.page == cw.Page.BOARD and task.slot_cache["front", 0] is identity
    assert task.confirmed_copies.get("大黑塔") is None
    if outcome == "sent":
        assert key in task.deferred_operations and plan() is None
        assert not task._projector_replans
    elif outcome == "next_stage":
        assert fresh.stage == "2-7" and not task.events
        assert (fresh.stage, item.name) not in task._projector_replans
    else:
        assert task.events == ["close"] and key not in task.deferred_operations
        assert plan().item == item.name
        if outcome == "success":
            monkeypatch.setattr(task, "_drag", original)
        task._execute_autonomous_prep(fresh, task.board, plan())
        if outcome == "success":
            assert task.events == ["close", ("use", item.name, "大黑塔")]
            assert task.confirmed_copies["大黑塔"] == 2
        else:
            assert task.events == ["close", "close"]
            assert key in task.deferred_operations and plan() is None
        assert task._projector_replans == {key}
    task._reset_match_state()
    assert not task._projector_replans


@pytest.mark.parametrize("merge", [False, True])
def test_projector_keeps_portrait_cache_but_reads_new_cards_and_current_stars(monkeypatch, merge):
    task = ConsumableSim("员工投影仪")
    core = slot("front", 0, "大黑塔", front=True, back=False)
    other = slot("back", 0, "刻律德菈", front=True, back=True)
    reserve = slot("bench", 0, "大黑塔", front=True, back=False)
    empty = slot("bench", 0)
    task.board = board(core, other, reserve if merge else empty, slot("bench", 1))
    start = task.screen(cw.Page.BOARD)
    for seat in task.board.slots:
        if seat.unit:
            mark = start.slot_mark(seat.point)
            task.slot_cache[seat.zone, seat.index] = runtime.SlotIdentity(
                mark.astype(np.int16), seat.unit.name, False, mark, 1)
    if merge:
        def drag(*args, before_drag, **kwargs):
            before_drag()
            task.tools = ()
            task.board = board(replace(core, unit=replace(core.unit, stars=2)), other, empty, slot("bench", 1))
            task.screen(cw.Page.BOARD)
        monkeypatch.setattr(task, "_drag", drag)
    action = cw.UseConsumableAction("员工投影仪", core)
    fresh = task._use_autonomous_consumable(start, task.board, action)
    monkeypatch.setattr(task, "_board_layout", lambda f, **_: (f, task.board.slots))
    monkeypatch.setattr(task, "_settle_identities", lambda f, slots, **_: (f, slots))
    monkeypatch.setattr(SimFrame, "card_role", lambda *_: (True, False), raising=False)
    opened = []

    def detail(frame, seat):
        opened.append(seat.point)
        view = task.screen(cw.Page.DETAIL, detail_slot=seat)
        view.employee_output = lambda **_: True
        return view

    monkeypatch.setattr(task, "_open_detail", detail)
    _, observed = runtime.StrategyRunner._read_board(task, fresh)
    assert observed.field[0].unit.stars == (2 if merge else 1)
    assert opened == ([] if merge else [reserve.point])
    assert (("bench", 0) in task.slot_cache) is not merge
    assert task.confirmed_copies["大黑塔"] == (3 if merge else 2)


@pytest.mark.parametrize("lower, upper, gear", [
    ("赛飞儿", "千冶·刃", ("追逐星辰", "星航履")),
    ("瓦尔特", "千冶·刃", ("追逐星辰",)),
])
def test_driver_transfers_equipment_to_the_correct_successor(lower, upper, gear, monkeypatch):
    task = SimCurrencyWars("normal")
    task.mode_confirmed = True
    initial = opening_team(stage="2-2", level=7, capacity=7)
    robin = slot("front", 3, "知更鸟", front=True, back=False)
    lead = slot("back", 2, "刻律德菈", front=False, back=True)
    incoming = slot("bench", 0, upper, front=False, back=True)
    slots = [next((new for new in (robin, lead, incoming) if s.point == new.point), s) for s in initial.slots]
    if lower == "赛飞儿":
        slots = [replace(s, unit=replace(s.unit, name=lower)) if s.unit and s.unit.name == "瓦尔特" else s for s in slots]
    worn = (*gear, "翻飞之币") if lower == "赛飞儿" else gear
    task.board = replace(initial, used=7, slots=tuple(
        replace(s, unit=replace(s.unit, equipment=len(worn))) if s.unit and s.unit.name == lower else s for s in slots
    ))
    task.inventory = []
    task.loadouts = {lower: list(worn)}
    task.wrench = (1580, 155)
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))

    assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE

    checked = task.events.index(("detail", lower))
    transferred = task.events.index(("disassemble", lower))
    assert ("sale-detail", lower) not in task.events
    inherited = [event for event in task.events[transferred + 1:] if isinstance(event, tuple) and event[0] == "equip"]
    assert checked < transferred and "move" in task.events[checked + 1:]
    assert inherited == [("equip", upper, item) for item in gear]
    assert task.board.gold == initial.gold
    assert upper in herta._names(task.board.field)
    assert lower in herta._names(task.board.slots)
    assert task.loadouts[upper] == list(gear) and not task.inventory
    assert not task.autonomous_strategy.inherited_gear and not task.reserve_sales
    assert all(name != lower or lower == "赛飞儿" for _, name, _ in task.autonomous_worn_gear)


@pytest.mark.parametrize("page", (cw.Page.BOARD, cw.Page.BENCH_FULL))
@pytest.mark.parametrize("known_gear", (False, True))
def test_full_bench_forced_sale_uses_only_previously_confirmed_gear(page, known_gear, monkeypatch):
    task = SimCurrencyWars("normal")
    stage = "2-2"
    task.mode_confirmed = True
    initial = finalized_board(stage=stage, snow=True, level=9)
    blade = next(s for s in initial.field if s.unit.name == "千冶·刃")
    names = ("千冶·刃", "大黑塔", "缇宝", "花火")
    reserves = tuple(slot("bench", i, name, front=True, back=True) for i, name in enumerate(names))
    victim = replace(blade, unit=replace(blade.unit, name="赛飞儿", equipment=2 if known_gear else None))
    task.board = replace(initial, slots=(*(victim if s == blade else s for s in initial.field), *reserves))
    task.inventory = []
    task.loadouts = {"赛飞儿": ["追逐星辰", "翻飞之币"]}
    if known_gear:
        task._remember_autonomous_worn(victim, task.loadouts["赛飞儿"])
    task.autonomous_equip_done.add(stage)
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))

    empty_checks = []
    equipped_names = SimFrame.equipped_names

    def check_empty(frame):
        # 普通出售须验空装，带装交接只使用此前核实的穿戴。
        assert not known_gear and frame.detail_slot == reserves[-1]
        empty_checks.append(frame.detail_slot)
        return equipped_names(frame)

    frame = task.screen(page)
    with monkeypatch.context() as sale_only:
        sale_only.setattr(SimFrame, "equipped_names", check_empty)
        sale_only.setattr(SimFrame, "equipped_slots", lambda _: pytest.fail("不应重新识别交接装备"))
        if page == cw.Page.BOARD:
            worn = ((victim.point, tuple(task.loadouts["赛飞儿"])),) if known_gear else ()
            action = task.autonomous_strategy.decide_prep(prep(task.board, worn_gear=worn))
            if known_gear:
                assert action == cw.SellUnitAction(victim, allow_equipped=True, inherit_to="千冶·刃")
            else:
                assert action == cw.SellUnitAction(reserves[-1])
            frame = task._execute_autonomous_prep(frame, task.board, action)
        else:
            frame = task._run_autonomous_overflow(frame)

    if not known_gear:
        assert empty_checks
        assert ("sell", "花火") in task.events and ("sell", "赛飞儿") not in task.events
        assert not task.autonomous_strategy.inherited_gear
        return
    assert ("sell", "赛飞儿") in task.events and task.board.gold == initial.gold + 2
    assert task.inventory == ["追逐星辰"]
    assert task.autonomous_strategy.inherited_gear == {"千冶·刃": ["追逐星辰"]}
    assert stage not in task.autonomous_equip_done and not task.reserve_sales
    assert task._run_autonomous_prepare(frame).page == cw.Page.BATTLE
    assert task.loadouts["千冶·刃"] == ["追逐星辰"] and not task.inventory
    assert not task.autonomous_strategy.inherited_gear


def test_equipped_sale_with_a_delayed_gold_receipt_only_registers_inheritance_once(monkeypatch):
    task = SimCurrencyWars("normal")
    victim = slot("bench", 0, "瓦尔特", front=False, back=True, equipment=1)
    target = slot("back", 0, "千冶·刃", front=False, back=True)
    task.board = board(victim, target, level=7, gold=24)
    task.confirmed_copies["瓦尔特"] = 4
    task.loadouts = {"瓦尔特": ["追逐星辰"]}
    task._remember_autonomous_worn(victim, task.loadouts["瓦尔特"])
    task.inventory = []
    original_action = task._action

    def delayed(frame, locate, send, after, message, **kwargs):
        send(frame, *locate(frame), mark_sent=lambda: None)
        task.frame.gold = 24
        assert not after(task.frame)
        raise runtime.CurrencyWarsReceiptTimeout(message)

    monkeypatch.setattr(task, "_action", delayed)
    monkeypatch.setattr(task, "_recover_preparation", lambda *args, **kwargs: task.frame)
    before = task.screen(cw.Page.BOARD)
    action = cw.SellUnitAction(victim, allow_equipped=True, inherit_to="千冶·刃")
    stale = task._execute_autonomous_prep(before, task.board, action)
    assert stale.gold == 24 and task.inventory == ["追逐星辰"]
    assert not task.autonomous_strategy.inherited_gear and len(task.reserve_sales) == 1
    task._autonomous_sale_blocks(stale, task.board, allow_equipped=True)
    assert not task.autonomous_strategy.inherited_gear
    assert task._sell_reserve(stale, victim, inherit_to="千冶·刃") == (stale, False)
    assert task.confirmed_copies["瓦尔特"] == 4
    # 新一轮读盘已先确认同名主卡，稍后才看到金币到账。
    task.confirmed_copies["瓦尔特"] = 3
    fresh = task.screen(cw.Page.BOARD)
    for _ in range(2):
        task._autonomous_sale_blocks(fresh, task.board, allow_equipped=True)
        assert task.autonomous_strategy.inherited_gear == {"千冶·刃": ["追逐星辰"]}
    assert not task.reserve_sales and task.events.count(("sell", "瓦尔特")) == 1
    assert task.confirmed_copies["瓦尔特"] == 3
    monkeypatch.setattr(task, "_action", original_action)
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    task._run_autonomous_inventory_equip(fresh, task.board)
    assert task.loadouts["千冶·刃"] == ["追逐星辰"] and not task.autonomous_strategy.inherited_gear


@pytest.mark.parametrize("lower, upper, product", [
    ("瓦尔特", "千冶·刃", "追逐星辰"), ("赛飞儿", "千冶·刃", "追逐星辰"),
])
def test_gear_already_at_the_same_position_is_neither_recrafted_nor_reassigned(lower, upper, product, policy):
    state = equip_state((product, *herta.GEAR_RECIPES[product]), (upper, ()), (lower, (product,)))
    target, predecessor = state.board.field
    assert planned_equipment(policy, state) == cw.SkipEquipAction()
    assert planned_equipment(policy, replace(state, worn_gear=())) == cw.SkipEquipAction()
    inherited = replace(state, board=replace(state.board, slots=(target, herta._empty(predecessor))))
    policy.record_sale(lower, upper, (product,))
    assert planned_equipment(policy, inherited) == cw.EquipInventoryItemAction(target, product)


@pytest.mark.parametrize("stage, mode", [("1-9", "normal"), ("1-6", "overclock")])
@pytest.mark.parametrize("last_press_lands", [True, False])
def test_first_boss_driver_retries_only_one_unchanged_experience_payment(stage, mode, last_press_lands, monkeypatch):
    task = SimCurrencyWars(mode)
    task.mode_confirmed = True
    team = opening_team(stage=stage, mode=mode, level=5, capacity=5)
    task.board = replace(team, slots=tuple(herta._empty(s) if s.unit and s.unit.name == "大黑塔" else s
                                           for s in team.slots), used=5, gold=61, exp=(4, 20))
    task.inventory = []
    task.price = 2
    task.pointer_parked_stage = stage
    presses = iter((True, False, True, True, last_press_lands))
    results = []

    def dispatch(send, *keys, before_input=None, **kwargs):
        assert keys == ("f",)
        before_input()
        task.events.append("exp")
        if next(presses):
            experience = task.board.exp[0] + 4
            changes = {"exp": (experience, 20)} if experience < 20 else {
                "exp": (0, 24), "level": 6, "capacity": 6,
            }
            task.board = replace(task.board, gold=task.board.gold - 4, **changes)
            results.append((task.board.gold, task.board.exp))
            task.screen(cw.Page.BOARD)
        return True

    def action(frame, locate, send, after, message, **kwargs):
        try:
            return SimCurrencyWars._action(task, frame, locate, send, after, message, **kwargs)
        except AssertionError:
            if "购买经验后" not in message:
                raise
            raise runtime.CurrencyWarsReceiptTimeout(message)

    def tap(frame, point, *, before_click=None, **kwargs):
        if frame.page == cw.Page.BOARD:
            return dispatch(None, "f", before_input=before_click)
        if task.refreshed:
            return SimCurrencyWars._tap(task, frame, point, before_click=before_click, **kwargs)
        if before_click:
            before_click()
        task.refreshed = True
        task.events.append("refresh")
        task.price = 99
        task.offers = (offer("大黑塔", 2, front=True, back=False),)
        task.board = replace(task.board, gold=task.board.gold - 2)
        task.screen(cw.Page.SHOP, offers=task.offers, price=task.price)

    monkeypatch.setattr(task, "_dispatch_input", dispatch)
    monkeypatch.setattr(task, "_action", action)
    monkeypatch.setattr(task, "_tap", tap)
    monkeypatch.setattr(task, "_wait", lambda condition, seconds: None)
    monkeypatch.setattr(task, "_recover_preparation", lambda *args, **kwargs: task.frame)
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))

    if last_press_lands:
        assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
        assert task.events.index("refresh") < task.events.index("buy") < task.events.index("advance")
        assert herta._owned(task.board, "大黑塔")
    else:
        with pytest.raises(runtime.CurrencyWarsUnavailable, match="经验"):
            task._run_autonomous_prepare(task.screen(cw.Page.BOARD))
        assert not {"refresh", "buy"}.intersection(task.events)
    assert results[:3] == [(57, (8, 20)), (53, (12, 20)), (49, (16, 20))]
    assert task.experience_top_ups[stage] == 1
    spending = [event for event in task.events if event in ("open", "close", "exp", "refresh", "buy")]
    assert spending[:7] == ["open", "close"] + ["exp"] * 5
    assert task.board.level == (6 if last_press_lands else 5)


@pytest.mark.parametrize("mode", ["normal", "overclock"])
def test_autonomous_driver_executes_shop_exp_equip_battle_and_overflow(mode, monkeypatch, decision_logs):
    task = SimCurrencyWars(mode)
    stage = "3-5" if mode == "overclock" else "3-7"
    task.board = opening_team(stage=stage, mode=mode, level=9, capacity=9)
    task.offers = (offer("寒鸦", 4, front=False, back=True),)
    task.pointer_parked_stage = stage
    task.mode_confirmed = True
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    assert task.lineup is None
    assert task._play_step(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
    task._play_step(task.frame)
    assert [event for event in task.events if event in ("exp", "open", "refresh", "buy", "close")] == [
        "open", "buy", "close", "exp", "open", "refresh", "buy", "close",
    ]
    assert task.events.index(("equip", "大黑塔", "高周波电锯")) < task.events.index("refresh")
    assert task.events[-2:] == ["advance", "watch"]
    assert "move" in task.events
    assert task.stage_refreshes[stage] == 1
    assert task.board.level == 10
    assert task.board.gold == 12
    assert herta._owned(task.board, "寒鸦")
    assert "瓦尔特" in herta._names(task.board.slots)

    task.board = board(slot("front", 0, "大黑塔", front=True, back=False, stars=2),
                       slot("bench", 0, "虎克", front=True, back=False), stage="2-3", capacity=1, gold=0)
    assert task._play_step(task.screen(cw.Page.BENCH_FULL)).page == cw.Page.BOARD
    assert task.events[-1] == ("sell", "虎克")
    for section in ("备战", "商店", "背包配装", "备战席溢出"):
        assert any(f"连击大黑塔·{section}]" in line for line in decision_logs.info)
        assert any(f"连击大黑塔·{section}]" in line for line in decision_logs.debug)
    assert task.autonomous_strategy.consume_decision_trace() is None


def test_driver_crafts_equips_and_reforges_without_recommendations(monkeypatch, decision_logs):
    task = SimCurrencyWars("normal")
    core = replace(task.board.slots[0], unit=replace(task.board.slots[0].unit, equipment=1))
    task.board = board(core, stage=task.board.stage, level=6, capacity=6)
    task.loadouts["大黑塔"] = ["高周波电锯"]
    task.inventory = [None, "折叠小刀", "折叠小刀", "以太钻头", "以太钻头", "光能电池", "折叠小刀"]
    task.furnace_charges = 1
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    task.deferred_operations.add((task.board.stage, "商店"))
    assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
    assert task.events == [
        ("detail", "大黑塔"), ("craft", "碎星斩舰刀"), ("equip", "大黑塔", "碎星斩舰刀"),
        ("reforge", "以太钻头"), ("craft", "高周波电锯"), ("equip", "大黑塔", "高周波电锯"), "advance",
    ]
    assert task.autonomous_worn_gear[core.point, "大黑塔", 2] == ("高周波电锯", "碎星斩舰刀", "高周波电锯")
    assert task.autonomous_equip_inventory == Counter({"以太钻头": 1, "光能电池": 1})
    assert task.autonomous_strategy.basic_spent == Counter({"以太钻头": 1})
    assert task.autonomous_strategy.basic_acquired == Counter({"以太钻头": 2, "光能电池": 1, "折叠小刀": 4, "幸运星": 2})
    assert task.board.stage in task.autonomous_equip_done
    assert all("None" not in line for line in decision_logs.debug if "闲置背包" in line)
    assert any("以太钻头×2" in line and "幸运星×2" in line for line in decision_logs.info)


def test_herta_collects_an_occluded_gold_orb_before_advancing(monkeypatch):
    task = SimCurrencyWars("normal")
    task.board = finalized_board(snow=True, level=9, stage="3-7", gold=0)
    task.inventory = []
    task.pointer_parked_stage = task.board.stage
    task.deferred_operations.add((task.board.stage, "商店"))

    clear = Image.new("RGB", (1920, 1080))
    obscured = clear.copy()
    draw = ImageDraw.Draw(obscured)
    draw.ellipse((1450, 126, 1538, 214), fill=(249, 187, 43))
    draw.rectangle((1250, 105, 1640, 159), fill=(18, 18, 18))
    detected = ui.Frame(obscured, ())
    assert not detected.reward_orbs()
    point, = detected.large_gold_orbs
    assert point[1] < 202

    def collect(_frame, start, end, **kwargs):
        assert start == point
        assert end == (point[0] + 88, point[1])
        task.events.append("gold orb")
        task.screen(cw.Page.BOARD)

    clear_frame = ui.Frame(clear, ())

    def orb_frame(f):
        return clear_frame if "gold orb" in f.task.events else detected

    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    monkeypatch.setattr(SimFrame, "reward_orbs", lambda f, **kwargs: orb_frame(f).reward_orbs(**kwargs))
    monkeypatch.setattr(SimFrame, "large_gold_orbs", property(lambda f: orb_frame(f).large_gold_orbs), raising=False)
    monkeypatch.setattr(SimFrame, "has", lambda *_, **__: False, raising=False)
    monkeypatch.setattr(task, "_drag", collect)
    assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
    assert task.events == ["gold orb", "advance"]
    assert (task.board.stage, "晶矿") not in task.deferred_operations


def test_two_seven_herta_crafts_two_knives_after_detail_corrects_board_count(monkeypatch):
    task = SimCurrencyWars("normal")
    core = slot("front", 0, "大黑塔", front=True, back=False, stars=2, equipment=3)
    task.board = board(core, stage="2-7", level=7, capacity=7)
    task.inventory = ["量产型装甲", "折叠小刀", "光能电池", "折叠小刀", "生命之花"]
    task.loadouts = {"大黑塔": ["高周波电锯"]}
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    monkeypatch.setattr(task, "_observe", lambda: SimFrame(task, task.frame.page, detail_slot=task.frame.detail_slot))

    task._run_autonomous_inventory_equip(task.screen(cw.Page.BOARD), task.board)

    assert ("craft", "碎星斩舰刀") in task.events
    assert task.loadouts["大黑塔"] == ["高周波电锯", "碎星斩舰刀"]
    assert task.inventory == ["量产型装甲", "光能电池", "生命之花"]


def test_bailu_equips_second_and_third_reward_chips_and_stops_when_full(monkeypatch, policy):
    task = SimCurrencyWars("normal")
    chip = "痛觉阻断芯片"
    bailu = slot("back", 0, "白露", front=False, back=True, equipment=1)
    task.board = board(bailu, stage="3-7", level=9, capacity=9)
    task.inventory = [chip, chip, chip]
    task.loadouts = {"白露": [chip]}
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))

    task._run_autonomous_inventory_equip(task.screen(cw.Page.BOARD), task.board)

    assert [e for e in task.events if e[0] == "equip"] == [("equip", "白露", chip)] * 2
    assert task.loadouts["白露"] == [chip] * 3 and task.inventory == [chip]
    assert planned_equipment(policy, equip_state(
        ("生命之花", "量产型装甲"), ("白露", (chip,)),
    )) == cw.SkipEquipAction()


def test_benched_cipher_sells_on_one_detail_visit_and_transfers_gear_to_blade_alias(monkeypatch):
    task = SimCurrencyWars("normal")
    cipher = slot("bench", 4, "赛飞儿", front=False, back=True, equipment=2)
    blade = slot("back", 3, "千冶刃", front=False, back=True)
    complete = finalized_board(stage="3-4", snow=True, level=9)
    task.board = replace(complete, slots=(*(blade if s.unit.name == "千冶·刃" else s for s in complete.field),
                                          cipher, slot("bench", 0, "缇宝", front=True, back=True), slot("bench", 5)))
    task.inventory = []
    task.loadouts = {"赛飞儿": ["追逐星辰"]}
    task._remember_autonomous_worn(cipher, ("追逐星辰", "翻飞之币"))
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    monkeypatch.setattr(task, "_observe", lambda: SimFrame(task, task.frame.page, detail_slot=task.frame.detail_slot))
    frame = task.screen(cw.Page.BOARD)
    action = task.autonomous_strategy.decide_prep(prep(
        task.board, worn_gear=((cipher.point, ("追逐星辰", "翻飞之币")),),
    ))
    assert action == cw.SellUnitAction(cipher, allow_equipped=True, inherit_to="千冶·刃")

    updated = task._execute_autonomous_prep(frame, task.board, action)
    assert task.events == [("sale-detail", "赛飞儿"), ("sell", "赛飞儿")]
    assert updated.gold == 26 and task.autonomous_strategy.inherited_gear == {"千冶·刃": ["追逐星辰"]}
    task._run_autonomous_inventory_equip(updated, task.board)
    assert not task.inventory and task.loadouts["千冶刃"] == ["追逐星辰"]


@pytest.mark.parametrize("zone", ("front", "back"))
@pytest.mark.parametrize(("name", "product", "parts", "initial_gear"), (
    ("花火", "闪光手榴弹", ("以太钻头", "量产型装甲"), ("蓄能帆",)),
    ("刻律德菈", "电磁弹射器", ("轮滑鞋", "和平手枪"), ("很硬的甲",)),
    ("知更鸟", "永动机", ("光能电池", "光能电池"), ("很硬的甲",)),
))
def test_driver_syncs_crafts_and_equips_non_core_targets_in_either_row(monkeypatch, zone, name, product, parts, initial_gear):
    task = SimCurrencyWars("normal")
    recipient = slot(zone, 2, name, front=True, back=True, equipment=len(initial_gear))
    task.board = board(recipient, stage="2-7")
    task.inventory = list(parts)
    task.loadouts[name] = list(initial_gear)
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    options = []
    drag = task._drag_to

    def record(*args, **kwargs):
        options.append(kwargs)
        return drag(*args, **kwargs)

    monkeypatch.setattr(task, "_drag_to", record)
    assert task._run_autonomous_inventory_equip(task.screen(cw.Page.BOARD), task.board).page == cw.Page.BOARD
    assert task.events == [("detail", name), ("craft", product), ("equip", name, product)]
    assert task.loadouts[name] == [*initial_gear, product] and task.inventory == []
    assert task._autonomous_loadouts(task.board)[0] == ((recipient.point, (*initial_gear, product)),)
    for arguments, seconds in zip(options, (9, 12), strict=True):
        assert callable(arguments.pop("before_drag"))
        assert arguments == dict(track_control=False, require_same_points=True, duration=0.7, end_pause=0.35,
                                 seconds=seconds, attempts=1)
    assert task.autonomous_strategy.basic_acquired == cw.basic_equipment_counts((*initial_gear, product))


def test_basic_acquisition_high_water_survives_equipping_disassembly_and_transient_reads():
    task = SimCurrencyWars("normal")
    owner = slot("back", 0, "知更鸟", front=True, back=True, equipment=1)
    new_owner = slot("front", 2)
    task._observe_autonomous_inventory("2-7", ("光能电池", "光能电池", "以太钻头", "以太钻头"), ())
    task._observe_autonomous_inventory("2-7", ("永动机", "以太钻头", "以太钻头"), ())
    task._remember_autonomous_worn(owner, ("永动机",))
    task._move_autonomous_worn(owner, new_owner)
    positioned = replace(new_owner, occupied=True, unit=owner.unit)
    worn, _ = task._autonomous_loadouts(board(positioned))
    assert worn == ((new_owner.point, ("永动机",)),)
    task._observe_autonomous_inventory("2-7", ("以太钻头", "以太钻头"), worn)
    upgraded = replace(positioned, unit=replace(positioned.unit, stars=2))
    worn, unsynced = task._autonomous_loadouts(board(upgraded))
    assert not worn and unsynced == (upgraded,)
    task._observe_autonomous_inventory("2-7", ("以太钻头",), worn)
    assert task.autonomous_strategy.basic_acquired == Counter({"光能电池": 2, "以太钻头": 2})
    task._observe_autonomous_inventory("2-7", ("永动机", "以太钻头", "以太钻头"), ())
    assert task.autonomous_strategy.basic_acquired == Counter({"光能电池": 2, "以太钻头": 2})
    task.autonomous_strategy.record_reforge("以太钻头")
    task._observe_autonomous_inventory("2-7", ("永动机", "以太钻头", "生命之花"), ())
    assert {item: task.autonomous_strategy.basic_acquired[item] for item in cw.BASIC} == {
        item: {"光能电池": 2, "以太钻头": 2, "生命之花": 1}.get(item, 0) for item in cw.BASIC
    }
    task._reset_match_state()
    assert not task.autonomous_strategy.basic_acquired and not task.autonomous_strategy.basic_spent


@pytest.mark.parametrize("fault", (
    "six_to_five", "cross_column", "late_receipt", "already_unknown", "stock_changed", "moved_before_drag",
    "no_recipe_confirmation",
))
def test_driver_never_equips_a_uniquely_unread_craft_product(monkeypatch, fault):
    task = SimCurrencyWars("normal")
    task.board = replace(task.board, stage="1-6")
    product = "碎星斩舰刀"
    task.inventory = ["折叠小刀", "光能电池", "轮滑鞋", "量产型装甲", "随便骰子"]
    if fault == "cross_column":
        task.inventory.append("光能电池")
    if fault == "already_unknown":
        task.inventory[2] = None
    task.inventory.append("折叠小刀")
    drag, tap = task._drag, task._tap
    clicks = []

    def tap_recipe(frame, point, **kwargs):
        tap(frame, point, **kwargs)
        if fault == "stock_changed" and point == frame.inventory_craft_prompt[1]:
            task.inventory[0] = "热血沸腾拳"
            task.screen(cw.Page.BOARD)

    def drag_item(frame, start, end, **kwargs):
        clicks.append((start, end))
        if fault == "no_recipe_confirmation":
            task.inventory.remove("折叠小刀")
            task.inventory.remove("折叠小刀")
            task.inventory.append(product)
            task.screen(cw.Page.BOARD)
            return
        frame.inventory_equipment = lambda: frame.items
        drag(frame, start, end, **kwargs)
        del frame.inventory_equipment

    def action(frame, locate, send, after, message, **kwargs):
        if frame.page == cw.Page.INVENTORY_CRAFT:
            assert kwargs["attempts"] == 1
        if fault == "moved_before_drag" and product in task.inventory:
            task.inventory.reverse()
            frame = task.screen(cw.Page.BOARD)
        args = locate(frame)
        if args is None:
            raise runtime.CurrencyWarsActionUnready(message)
        send(frame, *args, mark_sent=lambda: None)
        if fault == "late_receipt" and frame.page == cw.Page.INVENTORY_CRAFT:
            raise runtime.CurrencyWarsReceiptTimeout(message)
        if not after(task.frame) and not after(task.screen(task.frame.page)):
            raise runtime.CurrencyWarsReceiptTimeout(message)
        return task.frame

    def wait_for_receipt(predicate, seconds):
        refreshed = task.screen(task.frame.page)
        return refreshed if predicate(refreshed) else None

    monkeypatch.setattr(SimFrame, "inventory_equipment", lambda frame: tuple(
        (point, None if name == product else name) for point, name in frame.items
    ))
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    monkeypatch.setattr(task, "_tap", tap_recipe)
    monkeypatch.setattr(task, "_drag", drag_item)
    monkeypatch.setattr(task, "_action", action)
    recovery = []
    monkeypatch.setattr(task, "_save_failure", lambda error: recovery.append("screenshot"))
    monkeypatch.setattr(task, "_recover_equipment_menu", lambda stage: recovery.append("recover") or task.frame)
    monkeypatch.setattr(task, "_wait", wait_for_receipt)
    task._run_autonomous_inventory_equip(task.screen(cw.Page.BOARD), task.board)

    assert not any(event[0] == "equip" for event in task.events)
    assert len(clicks) == 1
    if fault != "no_recipe_confirmation":
        assert task.events == [("craft", product)]
        assert task._recipe_attempts[task.board.stage, product].pending_receipt


def test_herta_assigns_material_cells_and_driver_corrects_expanded_columns():
    parts = ("折叠小刀", "蓝钻")
    grid = (((1844, 325), parts[0]), ((1844, 633), parts[1]), ((1766, 248), parts[0]),
            ((1766, 402), parts[1]), ((1688, 325), parts[0]))
    cells = tuple(cw.InventoryCell(p, True, name) for p, name in grid)
    assert herta._craft_cells(cells, parts) == ((1844, 325), (1844, 633))
    assert herta._craft_cells(cells[1:], parts) == ((1844, 633), (1766, 248))
    assert herta._craft_cells(cells[2:], parts) == ((1766, 248), (1766, 402))
    assert herta._craft_cells(cells[3:], parts) == ((1766, 402), (1688, 325))
    assert herta._craft_cells(cells[:1], (parts[0], parts[0])) == ()


def issue_craft(task, frame, action):
    old = task.preparation_progress
    action = replace(action, source_cells=herta._craft_cells(frame.inventory_cells, action.ingredients))
    result = task._board_pair(frame, task.board, action)
    return result, task.preparation_progress > old


@pytest.mark.parametrize("refund", ["生命之花", "量产型装甲", "无关奖励"])
def test_verified_craft_counts_only_new_product_after_confirmation(monkeypatch, refund):
    task = SimCurrencyWars("normal")
    product = "痛觉阻断芯片"
    action = cw.CraftEquipmentAction(("生命之花", "量产型装甲"), product)
    task.inventory = [*action.ingredients, product]
    tap = task._tap

    def confirm(frame, point, **kwargs):
        tap(frame, point, **kwargs)
        task.inventory.append(refund)
        task.screen(cw.Page.BOARD)

    monkeypatch.setattr(task, "_tap", confirm)
    frame = task.screen(cw.Page.BOARD)
    _, applied = issue_craft(task, frame, action)
    assert applied and task.inventory.count(product) == 2
    assert task.events == [("craft", product)]


@pytest.mark.parametrize("change", [0, 1, 2])
def test_craft_requires_two_post_confirmation_frames_at_exact_increment(monkeypatch, change):
    task = SimCurrencyWars("normal")
    product = "痛觉阻断芯片"
    action = cw.CraftEquipmentAction(("生命之花", "量产型装甲"), product)
    task.inventory = [*action.ingredients, product]

    def confirm(frame, locate, receipt, message, **kwargs):
        assert locate(frame)
        task.inventory = [product, product]
        assert not receipt(task.screen(cw.Page.BOARD))
        kwargs["before_click"]()
        task.inventory = [product] * (1 + change)
        assert not receipt(task.screen(cw.Page.BOARD))
        task.inventory.append("生命之花")
        assert receipt(task.screen(cw.Page.BOARD)) == (change == 1)
        if change != 1:
            raise runtime.CurrencyWarsReceiptTimeout(message)
        return task.frame

    monkeypatch.setattr(task, "_click_to", confirm)
    monkeypatch.setattr(task, "_save_failure", lambda reason: None)
    monkeypatch.setattr(task, "_recover_equipment_menu", lambda stage: task.frame)
    monkeypatch.setattr(task, "_wait", lambda check, seconds: task.frame if check(task.frame) else None)
    frame = task.screen(cw.Page.BOARD)
    _, applied = issue_craft(task, frame, action)
    assert applied == (change == 1)
    assert ((task.board.stage, product) in task._recipe_attempts) == (change != 1)


def test_run_log_differentiates_input_receipts_and_unreported_backend(monkeypatch, decision_logs):
    task = CurrencyWars()
    journal = task._run_log
    journal.stage_changed("2-7")
    step = journal.enter("合成预览", action=True)
    handler = SimpleNamespace(reports_dispatch=False)
    monkeypatch.setattr(runtime.io, "auto", SimpleNamespace(input_handler=handler))
    monkeypatch.setattr(task, "_check_budget", lambda: None)
    task._dispatch_input(lambda: True, description="点击确认")
    handler.reports_dispatch = True
    monkeypatch.setattr(runtime.io, "observe_input_dispatch", lambda record, deadline: nullcontext())
    task._dispatch_input(lambda: False, description="未派发动作")
    assert step.inputs == 1
    journal.leave(step, error=CurrencyWarsActionUnready("点击后未转场"))

    def observe(record, deadline):
        record(2.5)
        return nullcontext()

    step = journal.enter("调位", action=True)
    monkeypatch.setattr(runtime.io, "observe_input_dispatch", observe)
    stamps = []
    task._dispatch_input(lambda: True, mark_sent=stamps.append, description="拖动")
    journal.leave(step, SimpleNamespace(page=cw.Page.BOARD))
    assert stamps == [2.5] and step.inputs == 1
    lines = "\n".join(decision_logs.info)
    assert "未派发动作" not in lines
    assert "[操作#1] 第1次 调用输入接口 点击确认" in lines and "[操作#1] 输入后未确认" in lines
    assert "[操作#2] 第1次 已派发 拖动" in lines and "[操作#2] 收到画面回执" in lines


def test_run_log_failed_retry_keeps_first_dispatch_and_waits_for_receipt(monkeypatch, decision_logs):
    task = CurrencyWars()
    frame = SimpleNamespace(page=cw.Page.BOARD, action_context=(cw.Page.BOARD, "1-8"))
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=lambda _: None))
    monkeypatch.setattr(runtime, "input_wait_limit", lambda *_, **__: nullcontext())
    monkeypatch.setattr(task, "_check_budget", lambda: None)
    monkeypatch.setattr(task, "_wait", lambda *_: None)
    calls = []

    def capture():
        clock.now += 1
        return frame

    def send(f, point, *, mark_sent):
        calls.append(point)
        if len(calls) == 1:
            task._run_log.input("拖动", reported=True)
            mark_sent(clock.now)
        else:
            clock.now += 5
            return False

    monkeypatch.setattr(task, "_observe", capture)
    with pytest.raises(runtime.CurrencyWarsReceiptTimeout):
        task._action(frame, lambda _: ((888, 405),), send, lambda _: False, "未确认穿戴",
                     seconds=5, attempts=2, track_control=False, retry_after=1)
    assert len(calls) == 2
    assert any("第2次尝试未记录派发" in line for line in decision_logs.info)
    summary = next(line for line in decision_logs.info if "[操作#1] 输入后未确认" in line)
    assert "已派发1次" in summary and "未记录派发1次" in summary
    assert "输入后端未报告派发" not in summary


def test_run_log_clears_old_block_when_dispatch_succeeds(decision_logs):
    journal = runtime.RunLog()
    step = journal.enter("拖动", action=True)
    journal.missed_input("未找到目标")
    journal.input("拖动", reported=True)
    step.next_report = 0
    journal.capture(SimpleNamespace(capture_seconds=0.1, ocr_seconds=0.5))
    journal.leave(step, SimpleNamespace(page=cw.Page.BOARD))
    progress = next(line for line in decision_logs.info if "[处理中]" in line)
    assert "等待画面回执" in progress and "未找到目标" not in progress
    assert any("第2次 已派发 拖动" in line for line in decision_logs.info)
    assert any("收到画面回执，已派发1次" in line for line in decision_logs.info)


def test_run_log_progress_snapshots_restrictions_and_summary(monkeypatch, decision_logs):
    from tasks.weekly.currency_wars_strategies import _run_log

    now = 0
    monkeypatch.setattr(_run_log, "perf_counter", lambda: now)
    observed = SimpleNamespace(capture_seconds=0.1, ocr_seconds=0.5)
    journal = runtime.RunLog()
    journal.stage_changed("1-9")
    journal.observe("备战")
    journal.observe("备战")
    journal.restrictions_changed("1-9", {"连击星徽": "等待材料变化"})
    journal.restrictions_changed("1-9", {"连击星徽": "等待材料变化"})
    step = journal.enter("读盘")
    for now in (2, 15, 19, 31):
        journal.capture(observed)
    journal.leave(step)
    journal.board(finalized_board(stage="1-9", hp=10), {"详情": 8})
    journal.count("经验到账", 3)
    combat = journal.enter("战斗")
    for now in (55, 92):
        journal.capture(observed)
    journal.leave(combat)
    journal.stage_changed("2-1")
    journal.restrictions_changed("2-1", {})
    journal.board(finalized_board(stage="2-1", hp=14), {"沿用": 8})
    journal.finish("用户主动停止")
    journal.finish("重复结束")
    lines = "\n".join(decision_logs.info)
    assert lines.count("[页面切换]") == lines.count("[操作暂停]") == lines.count("[限制解除]") == 1
    assert lines.count("[处理中] 读盘") == 2 and lines.count("[处理中] 战斗") == 1
    assert "截图4帧/0.4秒" in lines and "整屏OCR 2.0秒" in lines
    assert lines.count("[节点汇总]") == 2 and lines.count("[对局汇总]") == 1
    assert "10 → 14，净变化+4" in lines and "用户主动停止" in lines and "重复结束" not in lines
    assert "经验到账×3" in lines and "战斗61.0秒" in lines


def test_craft_retries_same_material_layout_and_caps_rounds(monkeypatch):
    task = SimCurrencyWars("normal")
    task.inventory = ["幸运星"] * 6 + ["折叠小刀", "蓝钻"]
    action = cw.CraftEquipmentAction(("折叠小刀", "蓝钻"), cw.COMBO_EMBLEM)
    stage = task.board.stage
    drags = []

    def snap(frame, source, destination, **kwargs):
        drags.append((source, destination))
        kwargs["before_drag"]()
        task.recipe = cw.Equipment("追击星徽", ("蓝钻", "轮滑鞋"))
        task.screen(cw.Page.INVENTORY_CRAFT)

    monkeypatch.setattr(task, "_drag", snap)
    frame = task.screen(cw.Page.BOARD)
    frame, applied = issue_craft(task, frame, action)
    assert not applied and not task.events
    assert drags == [((1767, 248), runtime.synthesis_drop_point((1767, 325))),
                     ((1767, 325), runtime.synthesis_drop_point((1767, 248)))]
    assert action.key not in task._unavailable_equipment(stage, frame.items)
    issue_craft(task, frame, action)
    assert len(drags) == 4 and action.key in task._unavailable_equipment(stage, frame.items)
    assert action.key not in task._unavailable_equipment("2-3", frame.items)
    task._reset_match_state()
    assert not task._recipe_attempts


@pytest.mark.parametrize("confirmed", [True, False])
def test_interrupted_craft_separates_unsent_from_confirmed(monkeypatch, confirmed):
    task = SimCurrencyWars("normal")
    task.inventory = ["折叠小刀", "幸运星"]
    action = cw.CraftEquipmentAction(tuple(task.inventory), "高周波电锯")
    stage = task.board.stage
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    if confirmed:
        def submit(frame, point, **kwargs):
            kwargs["before_click"]()
            task.screen(cw.Page.CHOICE)
        monkeypatch.setattr(task, "_tap", submit)
    else:
        monkeypatch.setattr(task, "_drag_to", lambda *a, **k: task.screen(cw.Page.CHOICE))
    task._run_autonomous_inventory_equip(task.screen(cw.Page.BOARD), task.board)
    assert task._recipe_attempts[stage, action.result].pending_receipt == confirmed
    assert action.key not in task.autonomous_equip_failed
    if not confirmed:
        assert action.key not in task._unavailable_equipment(stage, task.frame.items)
        task._run_autonomous_inventory_equip(task.screen(cw.Page.BOARD), task.board)
        assert action.key in task._unavailable_equipment(stage, task.frame.items)


def test_emblem_replanned_once_after_two_failed_directions(monkeypatch):
    task = SimCurrencyWars("normal")
    task.board = opening_team(stage="2-7")
    task.inventory = ["光能电池", "轮滑鞋", "和平手枪", "幸运星", "幸运星", "以太钻头",
                      "折叠小刀", "折叠小刀", "生命之花", "蓝钻"]
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    drag = task._drag
    attempts = []

    def preview(frame, start, end, **kwargs):
        if len(attempts) < 2:
            attempts.append((start, end))
            kwargs["before_drag"]()
            task.recipe = cw.Equipment("追击星徽", ("蓝钻", "轮滑鞋"))
            task.screen(cw.Page.INVENTORY_CRAFT)
            return
        if len(attempts) == 2:
            attempts.append((start, end))
        drag(frame, start, end, **kwargs)

    monkeypatch.setattr(task, "_drag", preview)
    task._run_autonomous_inventory_equip(task.screen(cw.Page.BOARD), task.board)
    assert attempts == [((1767, 248), (1723, 479)), ((1767, 479), (1723, 248)), ((1767, 248), (1723, 479))]
    assert [e for e in task.events if e[0] == "craft"][:2] == [("craft", cw.COMBO_EMBLEM), ("craft", "高周波电锯")]
    assert ("equip", "大黑塔", cw.COMBO_EMBLEM) in task.events


def test_driver_reverses_cross_column_drag_only_after_cancelling_wrong_recipe(monkeypatch):
    task = SimCurrencyWars("normal")
    task.inventory = ["折叠小刀", *([None] * 5), "幸运星"]
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    task.deferred_operations.add((task.board.stage, "商店"))
    drag = task._drag
    pairs = []

    def preview(frame, start, end, **kwargs):
        pairs.append((start, end))
        if len(pairs) == 1:
            kwargs["before_drag"]()
            task.recipe = cw.Equipment("火力风暴潮", ("折叠小刀", "轮滑鞋"))
            task.screen(cw.Page.INVENTORY_CRAFT)
            return
        drag(frame, start, end, **kwargs)

    monkeypatch.setattr(task, "_drag", preview)
    assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
    assert pairs[:2] == [((1767, 248), (1844, 248)), ((1844, 248), (1723, 248))]
    assert task.events == [("craft", "高周波电锯"), ("equip", "大黑塔", "高周波电锯"), "advance"]


def test_driver_reverses_non_core_recipe_after_a_drag_without_receipt(monkeypatch):
    task = SimCurrencyWars("normal")
    lead = slot("back", 0, "刻律德菈", front=False, back=True)
    task.board = board(lead, stage="2-7")
    task.inventory = ["轮滑鞋", "和平手枪"]
    drag = task._drag
    pairs = []

    def drop(frame, start, end, **kwargs):
        pairs.append((start, end))
        if len(pairs) == 1:
            kwargs["before_drag"]()
            raise runtime.CurrencyWarsReceiptTimeout("第一次合成未确认")
        drag(frame, start, end, **kwargs)

    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    monkeypatch.setattr(task, "_drag", drop)
    monkeypatch.setattr(task, "_recover_equipment_menu", lambda _: task.frame)
    assert task._run_autonomous_inventory_equip(task.screen(cw.Page.BOARD), task.board).page == cw.Page.BOARD
    assert pairs[:2] == [((1844, 248), (1844, 325)), ((1844, 325), (1844, 248))]
    assert task.events == [("craft", "电磁弹射器"), ("equip", "刻律德菈", "电磁弹射器")]


def test_driver_confirms_back_row_equip_in_detail_when_card_count_stays_zero(monkeypatch):
    task = SimCurrencyWars("normal")
    hanya = slot("back", 4, "寒鸦", front=False, back=True)
    task.board = board(hanya, stage="3-4")
    task.inventory = ["星航履"]
    monkeypatch.setattr(SimFrame, "card_equipment", lambda *_: 0)
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    frame = task.screen(cw.Page.BOARD)
    assert task._run_autonomous_inventory_equip(frame, task.board).page == cw.Page.BOARD
    assert task.events == [("equip", "寒鸦", "星航履"), ("detail", "寒鸦")]
    assert task.autonomous_worn_gear[hanya.point, "寒鸦", 1] == ("星航履",)


def test_driver_waits_for_an_initially_unreadable_recipe_before_confirming(monkeypatch):
    task = SimCurrencyWars("normal")
    task.inventory = ["折叠小刀", "折叠小刀"]
    frame = task.screen(cw.Page.BOARD)
    action = task._action

    drag = task._drag

    def first_preview(*args, **kwargs):
        drag(*args, **kwargs)
        cancel, confirm, recipe = task.frame.inventory_craft_prompt
        task.frame.inventory_craft_prompt = cancel, confirm, cw.Equipment(None, (recipe.ingredients[0], None))

    def reveal(frame, locate, send, after, message, **kwargs):
        if frame.page == cw.Page.INVENTORY_CRAFT:
            cancel, confirm, _ = frame.inventory_craft_prompt
            assert locate(frame) is None
            frame.inventory_craft_prompt = cancel, confirm, task.recipe
        return action(frame, locate, send, after, message, **kwargs)

    monkeypatch.setattr(task, "_action", reveal)
    monkeypatch.setattr(task, "_drag", first_preview)
    _, applied = issue_craft(task, frame, cw.CraftEquipmentAction(("折叠小刀", "折叠小刀"), "碎星斩舰刀"))
    assert applied and task.events == [("craft", "碎星斩舰刀")]


@pytest.mark.parametrize("component", herta.BASIC_EQUIPMENT_ORDER)
def test_driver_reforge_counts_deducted_charge_if_new_icon_is_unreadable(component, monkeypatch):
    task = SimCurrencyWars("normal")
    task.inventory = [component]
    task.furnace_charges = 1
    result_name = "生命之花" if component == "幸运星" else "幸运星"
    inventory = SimFrame.inventory_equipment
    monkeypatch.setattr(SimFrame, "inventory_equipment", lambda f: tuple(
        (point, None if name == result_name else name) for point, name in inventory(f)
    ))
    frame = task.screen(cw.Page.BOARD)
    monkeypatch.setattr(task, "_wait", lambda *args: None)
    point, item = frame.inventory_equipment()[0]
    action = cw.ReforgeItemAction(item, source_cell=point, furnace=frame.smelting_furnace)
    result = task._board_pair(frame, task.board, action)
    applied = task.preparation_progress > 0
    assert not applied and result.reforge_charges == 0 and task.events == [("reforge", component)]
    assert (task.board.stage, "冶炼") in task.deferred_operations


@pytest.mark.parametrize(("diamond", "converted"), ((cw.RED_DIAMOND, cw.BLUE_DIAMOND),
                                                      (cw.BLUE_DIAMOND, cw.RED_DIAMOND)))
def test_driver_drags_furnace_to_diamond_and_confirms_conversion(diamond, converted):
    task = SimCurrencyWars("normal")
    task.inventory = [diamond]
    task.furnace_charges = 2
    frame = task.screen(cw.Page.BOARD)

    point, item = frame.inventory_equipment()[0]
    action = cw.ReforgeItemAction(item, source_cell=point, furnace=frame.smelting_furnace)
    result = task._board_pair(frame, task.board, action)
    applied = task.preparation_progress > 0

    assert applied and result.reforge_charges == 1
    assert tuple(item for _, item in result.inventory_equipment()) == (converted,)
    assert task.events == [("reforge", diamond)]


def test_driver_reforge_confirms_an_ordinary_equipment_box_in_a_new_bench_slot(monkeypatch):
    task = SimCurrencyWars("normal")
    new_box = slot("bench", 7)
    task.board = replace(task.board, slots=(*task.board.slots, new_box))
    task.inventory = ["以太钻头"]
    task.furnace_charges = 1
    frame = task.screen(cw.Page.BOARD)

    def drag(f, start, end, **kwargs):
        kwargs["before_drag"]()
        assert (start, end) == (f.reforge_tool(), frame.inventory_equipment()[0][0])
        task.inventory.clear()
        task.furnace_charges -= 1
        task.board = replace(task.board, slots=(*task.board.slots[:-1], replace(new_box, occupied=True)))
        box_frame = task.screen(cw.Page.BOARD)
        box_frame.texts = lambda area: (ui.Label("开启", new_box.point),) if area == ui.BENCH_BOX else ()

    monkeypatch.setattr(task, "_drag", drag)
    point, item = frame.inventory_equipment()[0]
    action = cw.ReforgeItemAction(item, source_cell=point, furnace=frame.smelting_furnace)
    result = task._board_pair(frame, task.board, action)
    applied = task.preparation_progress > 0

    assert applied and result.reforge_charges == 0 and not result.inventory_equipment()
    assert task.autonomous_strategy.basic_spent == {"以太钻头": 1}


@pytest.mark.parametrize("minimum", [1, 2])
def test_driver_uses_only_authorized_reforge_minimum_on_last_charge(monkeypatch, minimum):
    task = SimCurrencyWars("normal")
    item = "火力风暴潮"
    task.inventory = [item]
    task.furnace_charges = 1
    action = cw.ReforgeItemAction(item, min_charges=minimum, furnace=(1180, 930), source_cell=(1844, 248))
    assert action.key == cw.ReforgeItemAction(item).key == ("reforge", item)
    states = []

    def decide(state):
        states.append(state)
        return action if len(states) == 1 else cw.SkipEquipAction()

    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    monkeypatch.setattr(task.autonomous_strategy, "decide_inventory_equip", decide)
    monkeypatch.setattr(task, "_stable_preparation", lambda *a, **kw: task.frame)
    task._run_autonomous_inventory_equip(task.screen(cw.Page.BOARD), task.board)
    assert states[0].reforge_charges == 1
    if minimum == 1:
        assert states[1].reforge_charges is None and not states[1].furnace
    else:
        assert (task.board.stage, "冶炼") in task.deferred_operations
    assert task.events == ([("reforge", item)] if minimum == 1 else [])
    assert task.furnace_charges == (0 if minimum == 1 else 1)


def test_inventory_snapshot_reports_deferred_slots_without_hiding_the_wrench(monkeypatch):
    task = SimCurrencyWars("normal")
    task.inventory = [cw.COMBO_EMBLEM]
    task.wrench = (1000, 900)
    core = task.board.field[0]
    task.deferred_operations.add((task.board.stage, f"拆装:{core.point}"))
    states = []
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    monkeypatch.setattr(task.autonomous_strategy, "decide_inventory_equip",
                        lambda state: states.append(state) or cw.SkipEquipAction())
    task._run_autonomous_inventory_equip(task.screen(cw.Page.BOARD), task.board)
    assert states[0].disassembly_tool_ready
    assert states[0].deferred_disassembly == {core.point}


def test_driver_stops_using_furnace_for_the_stage_if_receipt_is_unconfirmed(monkeypatch):
    task = SimCurrencyWars("normal")
    core = task.board.field[0]
    task.board = board(core)
    task.inventory = ["以太钻头"] * 4 + ["和平手枪"] * 4
    task.furnace_charges = 2
    calls = []

    def reforge(frame, start, end, **kwargs):
        kwargs["before_drag"]()
        calls.append((start, end))
        task.screen(cw.Page.BOARD)

    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    monkeypatch.setattr(task, "_drag", reforge)
    monkeypatch.setattr(task, "_wait", lambda *args: None)
    task._run_autonomous_inventory_equip(task.screen(cw.Page.BOARD), task.board)
    assert len(calls) == 1
    assert (task.board.stage, "冶炼") in task.deferred_operations
    assert not task.autonomous_strategy.basic_spent


def test_read_board_caches_known_equipment_and_moves_it_with_the_same_unit(monkeypatch):
    task = SimCurrencyWars("normal")
    core = replace(task.board.slots[0], unit=replace(task.board.slots[0].unit, equipment=1))
    task.board = replace(task.board, slots=(core,), used=1)
    source = task.screen(cw.Page.BOARD)
    source.card_role = lambda _: (True, False)
    detail = SimpleNamespace(
        page=cw.Page.DETAIL, employee_name=lambda **_: core.unit.name, find=lambda *_, **__: None,
        employee_output=lambda **_: True, equipped_names=lambda: ("高周波电锯",),
    )
    monkeypatch.setattr(task, "_board_layout", lambda f, **_: (f, (core,)))
    monkeypatch.setattr(task, "_settle_identities", lambda f, slots, **_: (f, slots))
    monkeypatch.setattr(task, "_purchased_slot", lambda *_: None)
    monkeypatch.setattr(task, "_card_stars", lambda *_: 3)
    monkeypatch.setattr(task, "_open_detail", lambda *_: detail)
    _, b = runtime.StrategyRunner._read_board(task, source)
    assert task._autonomous_loadouts(b) == (((core.point, ("高周波电锯",)),), ())
    monkeypatch.setattr(source, "card_equipment", lambda _: 3)
    source.field_equipment = Mock(return_value=("高周波电锯", None, None))
    detail.stage = source.stage
    open_gear = Mock(return_value=detail)
    monkeypatch.setattr(task, "_open_equipment", open_gear)
    monkeypatch.setattr(task, "_wait", lambda ready, _: detail if ready(detail) else None)
    monkeypatch.setattr(task, "_card_stars", lambda *_: 2)
    _, b = runtime.StrategyRunner._read_board(task, source)
    assert b.field[0].unit.stars == 2
    assert b.field[0].unit.equipment == 1
    source.field_equipment.assert_called_once()
    open_gear.assert_called_once()
    target = slot("front", 1)
    landed_unit = replace(b.field[0].unit, stars=None)
    task._move_autonomous_worn(b.field[0], target, landed_unit=landed_unit)
    assert task.autonomous_worn_gear == {(target.point, core.unit.name, None): ("高周波电锯",)}


@pytest.mark.parametrize("observed", (2, None))
def test_herta_board_refreshes_cached_core_stars_from_the_current_frame(monkeypatch, observed):
    task = SimCurrencyWars("normal")
    b = finalized_board(snow=True, level=9, stage="3-7", gold=66)
    core = next(s for s in b.field if s.unit.name == "大黑塔")
    reserves = tuple(slot("bench", i, "大黑塔", front=True, back=False, stars=stars)
                     for i, stars in enumerate((1, 1, 2)))
    b = replace(b, slots=(*b.field, *reserves, slot("bench", 3)))
    task.board = b
    frame = task.screen(cw.Page.BOARD)
    frame.card_role = lambda _: (True, False)
    frame.card_stars = lambda s, **_: observed if s == core else s.unit.stars
    monkeypatch.setattr(task, "_observe", lambda: frame)
    for seat in (*b.field, *reserves):
        mark = frame.slot_mark(seat.point)
        stars = 3 if seat == core else seat.unit.stars
        task.slot_cache[seat.zone, seat.index] = runtime.SlotIdentity(
            mark.astype(np.int16), seat.unit.name, False, mark, stars,
        )
    monkeypatch.setattr(task, "_board_layout", lambda f, **_: (f, b.slots))
    monkeypatch.setattr(task, "_settle_identities", lambda f, slots, **_: (f, slots))

    _, observed_board = CurrencyWars._read_board(task, frame)

    assert observed_board.field[0].unit.stars == observed
    assert task.slot_cache[core.zone, core.index].stars == observed
    assert not herta.disposable_bench(observed_board, formed=True)
    card = offer("大黑塔", 2, front=True, back=False)
    if observed == 2:
        assert shop(observed_board, card) == cw.BuyShopOfferAction(card, True)
    else:
        # 主核星级未核实，不为她主动刷新，但当前商品与两张一星副本均已核实。
        assert "大黑塔" not in herta._search_targets(observed_board, True, True)[0]
        assert shop(observed_board, card) == cw.BuyShopOfferAction(card, True)


def test_herta_purchased_card_uses_the_board_star_count(monkeypatch):
    task = SimCurrencyWars("normal")
    candidate = slot("bench", 0, "大黑塔", front=True, back=False, stars=1)
    task.board = board(candidate)
    frame = task.screen(cw.Page.BOARD)
    frame.card_role = lambda _: (True, False)
    task.unit_outputs[candidate.unit.name] = True
    task.purchased_card = runtime.PurchasedCard(frame.stage, candidate.unit.name, frozenset({0}))
    monkeypatch.setattr(task, "_board_layout", lambda f, **_: (f, (candidate,)))
    monkeypatch.setattr(task, "_settle_identities", lambda f, slots, **_: (f, slots))

    _, observed_board = CurrencyWars._read_board(task, frame)

    assert observed_board.slots[0].unit == replace(candidate.unit, output=True, cost=2)
    assert task.slot_cache[candidate.zone, candidate.index].stars == 1


def test_herta_merge_receipt_keeps_equipment_without_guessing_hidden_stars(monkeypatch):
    task = SimCurrencyWars("normal")
    field = slot("front", 0, "花火", front=True, back=False, equipment=1)
    component = slot("bench", 0, "花火", front=True, back=False)
    before = board(field, component, stage="3-7", level=9, gold=66)
    task.board = replace(before, slots=(field, herta._empty(component)))
    frame = task.screen(cw.Page.BOARD)
    frame.card_stars = lambda *_, **__: None
    mark = frame.slot_mark(field.point)
    task.slot_cache[field.zone, field.index] = runtime.SlotIdentity(
        mark.astype(np.int16), field.unit.name, False, mark, 1,
    )
    task._remember_autonomous_worn(field, ("蓄能帆",))

    def verify_twice(predicate, timeout):
        assert not predicate(frame)
        assert predicate(frame)
        return frame

    monkeypatch.setattr(task, "_wait", verify_twice)
    assert task._verify_merge(before, "花火", stars=1) is frame
    assert task._card_stars(frame, field) is None
    assert task.slot_cache[field.zone, field.index].stars is None
    assert task.autonomous_worn_gear == {(field.point, "花火", None): ("蓄能帆",)}


def test_autonomous_sale_checks_empty_detail_even_for_untracked_units():
    task = SimCurrencyWars("normal")
    victim = slot("bench", 0, "瓦尔特", front=False, back=True)
    task.board = board(victim)
    task.loadouts = {"瓦尔特": ["追逐星辰"]}
    before = task.screen(cw.Page.BOARD)
    result = task._execute_autonomous_prep(before, task.board, cw.SellUnitAction(victim))
    assert result.page == cw.Page.BOARD and not task.reserve_sales
    assert task.events == [("sale-detail", "瓦尔特")]
    assert task.board.slots == (victim,) and (before.stage, victim.point) in task.default_sale_skips


def test_independent_star_review_alone_does_not_require_a_three_star_to_sell(monkeypatch):
    task = SimCurrencyWars("normal")
    # 只启用星级识别，未声明仅允许三星副本出售。
    task.three_star_spare_only = frozenset()
    victim = slot("bench", 0, task.independent_three_star, front=True, back=False)
    task.board = board(victim)
    monkeypatch.setattr(task, "_observe", lambda: pytest.fail("普通出售无需额外复核三星"))
    frame = task.screen(cw.Page.BOARD)
    after = task._execute_autonomous_prep(frame, task.board, cw.SellUnitAction(victim))
    assert after.gold == frame.gold + 2
    assert task.events == [("sale-detail", victim.unit.name), ("sell", victim.unit.name)]


def test_forced_sale_rejects_a_different_detail_identity(monkeypatch):
    task = SimCurrencyWars("normal")
    victim = slot("bench", 0, "赛飞儿", front=False, back=True, equipment=None)
    task.board = board(victim)
    before = task.screen(cw.Page.BOARD)
    monkeypatch.setattr(SimFrame, "employee_name", lambda f, **kwargs: "瓦尔特")

    with pytest.raises(CurrencyWarsActionUnready, match="未出售赛飞儿"):
        task._sell_reserve(before, victim)

    assert task.events == [("sale-detail", "赛飞儿")]
    assert not task.reserve_sales


@pytest.mark.parametrize(("name", "sellable"), (
    ("佩佩", False), ("姵姵", False), ("叽米", False),
    ("砂金·戏浪", True), ("白厄", True), ("丹恒·饮月", True), ("丹恒饮月", True),
    ("星神★阿哈", True), ("星神☆阿哈", True),
))
def test_herta_name_filter_for_overflow_and_forced_sales(name, sellable, monkeypatch):
    task = SimCurrencyWars("normal")
    victim = slot("bench", 0, name, front=False, back=True)
    complete = finalized_board()
    normal = replace(complete, slots=(*complete.field, victim, slot("bench", 1)))
    assert (victim in herta.disposable_bench(normal, formed=True)) == sellable
    task.board = replace(complete, slots=(*complete.field, victim))
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    monkeypatch.setattr(task, "_observe", lambda: SimFrame(task, task.frame.page, detail_slot=task.frame.detail_slot))

    action = task.autonomous_strategy.decide_overflow(cw.OverflowSnapshot(task.board.stage, task.board))
    assert isinstance(action, cw.OverflowSellAction if sellable else cw.OverflowAbortAction)
    if sellable:
        assert action.slot == victim

    _, sold = task._sell_reserve(task.screen(cw.Page.BOARD), victim)
    assert sold == sellable
    assert task.events == ([("sale-detail", name), ("sell", name)] if sellable else [])


def test_herta_special_sales_still_require_unlocked_slot_and_confirmed_card():
    complete = finalized_board()
    aha = slot("bench", 0, "星神★阿哈", front=False, back=True)
    for protected in (replace(aha, blocked=True), replace(aha, unit=replace(aha.unit, has_halo=True)),
                      replace(aha, unit=replace(aha.unit, stars=None)),
                      replace(aha, unit=replace(aha.unit, equipment=None))):
        for overflow in (False, True):
            team = replace(complete, slots=(*complete.field, protected, slot("bench", 1)))
            assert protected not in herta.disposable_bench(team, formed=True, overflow=overflow)


def test_herta_equips_from_the_third_inventory_column(monkeypatch):
    task = SimCurrencyWars("normal")
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    task.deferred_operations.add((task.board.stage, "商店"))
    task.inventory = [None] * 12 + ["高周波电锯"]
    monkeypatch.setattr(SimFrame, "inventory_equipment", lambda f: f.items[:12])
    monkeypatch.setattr(SimFrame, "visible_inventory_equipment", lambda f: f.items)

    assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
    assert task.loadouts["大黑塔"] == ["高周波电锯"]
    assert task.inventory == [None] * 12
    assert not task.autonomous_equip_failed


def test_unchanged_inventory_skips_and_a_new_item_immediately_reopens_equipment(monkeypatch, decision_logs):
    task = SimCurrencyWars("normal")
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    task.deferred_operations.add((task.board.stage, "商店"))
    task.inventory = ["轮滑鞋", None]
    for _ in range(2):
        assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
    assert task.events == ["advance", "advance"]
    task.autonomous_equip_done.add(task.board.stage)
    task.autonomous_equip_failed.add(("equip", "待重试"))
    task.inventory.append("高周波电锯")
    assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
    assert task.events[-2:] == [("equip", "大黑塔", "高周波电锯"), "advance"]
    assert not task.autonomous_equip_failed
    assert any("检测到新装备：高周波电锯" in line for line in decision_logs.info)


def test_failed_equipment_does_not_block_an_independent_action(monkeypatch):
    task = SimCurrencyWars("normal")
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    task.deferred_operations.add((task.board.stage, "商店"))
    task.inventory = ["高周波电锯", "蓄能帆"]
    execute = task._wear_from_cell

    def maybe_fail(frame, board, action, worn):
        if action.item == "高周波电锯":
            task.events.append("equip_failed")
            return frame, cw.EmblemResult.UNCHANGED, "原格未变"
        return execute(frame, board, action, worn)

    monkeypatch.setattr(task, "_wear_from_cell", maybe_fail)
    assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
    assert task.events == ["equip_failed", ("equip", "花火", "蓄能帆"), "equip_failed", "advance"]
    assert len(task.autonomous_equip_failed) == 1


@pytest.mark.parametrize("options", [None, load_strategy("s2_firefly_hanya").FireflyRunner.frame_options])
@pytest.mark.parametrize("text, border, local, expected", [
    (" 【大？】 ", 2, "错字", ("拼接='大？'", "局部名称='错字'", "直接识别名称='错字'", "底栏费用=2", "图鉴=未匹配")),
    ("花火？6", None, "?x", ("整屏报价=6", "局部价格='?x'", "宽框价格='?x'", "商品实际报价未核实")),
    ("花火", None, "5", ("局部价格='5'", "图鉴费用=2", "图鉴=匹配", "商品实际报价未核实")),
])
def test_shop_failure_logs_existing_ocr_only_once(options, text, border, local, expected, decision_logs):
    frame = ui.Frame.from_ocr(Image.new("RGB", (1920, 1080)), (([(960, 308)], (text, .99)),), options=options)
    frame.shop_read_context = "第2次识别，"
    frame.shop_slot_empty = lambda col: col != 2
    frame.offer_border_cost = lambda x: border if x == 905 else None
    calls = []
    frame.read_local = lambda area, **kwargs: calls.append(area) or local
    assert frame.offers == () and frame.offers == ()
    assert not any("[商店识别失败]" in line for line in decision_logs.info)
    task = CurrencyWars()
    assert task._shop_offers(frame, "3-7", 29) == ()
    assert task._shop_offers(frame, "3-7", 29) == ()
    assert len(calls) == (3 if border is not None else 2)
    if border is not None:
        assert f"原尺寸名称={local!r}" in frame.shop_read_failures[2].detail
    failures = [line for line in decision_logs.info if "[商店识别失败]" in line]
    assert len(failures) == 1
    assert all(part in failures[0] for part in ("第3栏", "第2次识别", f"整屏OCR={[text]}", *expected))


@pytest.mark.parametrize("confirmed", [True, False])
def test_herta_shop_failure_only_defers_clicked_column_until_purchase_result(monkeypatch, decision_logs, confirmed):
    task = SimCurrencyWars("normal")
    card = offer("花火", 2, front=True, back=False)
    task.offers = (card,)
    shop = task.screen(cw.Page.SHOP, offers=task.offers)
    original = task._tap

    def buy(*args, **kwargs):
        original(*args, **kwargs)
        task.frame.shop_read_failures = {0: ui.ShopReadFailure("目标空栏", blank=True), 2: ui.ShopReadFailure("藿蕾")}
        if not confirmed:
            task.frame.gold = shop.gold
            task.frame.shop_slot_empty = lambda _: False
            task.frame.shop_changed = lambda *_: True

    def purchase():
        return task._buy_shop_offer(shop, task.board, cw.BuyShopOfferAction(card), (card,), 29)

    def action(frame, locate, send, after, message, **kwargs):
        send(frame, *locate(frame), mark_sent=lambda: None)
        for _ in range(2):
            if after(task.frame):
                return task.frame
        raise runtime.CurrencyWarsReceiptTimeout(message)

    monkeypatch.setattr(task, "_tap", buy)
    monkeypatch.setattr(task, "_action", action)
    if confirmed:
        assert purchase()[2]
    else:
        with pytest.raises(runtime.CurrencyWarsUnavailable):
            purchase()
    failures = [line for line in decision_logs.info if "[商店识别失败]" in line]
    assert sum("第1栏" in line and "购买未确认" in line for line in failures) == int(not confirmed)
    assert sum("第3栏" in line and "藿蕾" in line for line in failures) == 1
    assert len(failures) == 1 + int(not confirmed)


def test_herta_two_star_purchase_charges_actual_quote_and_adds_three_copies():
    task = SimCurrencyWars("normal")
    shop = ui.Frame(Image.new("RGB", (1920, 1080)), (ui.Label("花火6", (475, 302)),))
    shop.__dict__.update(page=cw.Page.SHOP, stage=task.board.stage, gold=task.board.gold, shop_refresh_price=2)
    shop.shop_slot_empty = lambda col: col != 0
    shop.read_local = lambda *args, **kwargs: "6"
    task.offers = shop.offers
    card, = task.offers
    assert card.stars == 2 and card.cost == 6
    before = task.board
    _, _, confirmed = task._buy_shop_offer(shop, before, cw.BuyShopOfferAction(card), task.offers, 0)
    assert confirmed and task.events == ["buy", "close"]
    assert task.board.gold == before.gold - 6
    assert task.confirmed_copies["花火"] == 4


@pytest.mark.parametrize("options", [None, load_strategy("s2_firefly_hanya").FireflyRunner.frame_options])
@pytest.mark.parametrize("reading", ["blank", "price", "text", "before"])
def test_shop_failure_confirmed_purchase_only_silences_blank_after_input(options, reading, decision_logs):
    task = CurrencyWars()
    labels = (ui.Label("？", (960, 308)),) if reading == "text" else ()
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), labels, options=options)
    frame.shop_slot_empty = lambda col: col != 2
    frame.match = lambda *_: False
    frame.offer_border_cost = lambda x: 4 if reading == "price" and x == 905 else None
    frame.read_local = lambda *_, **kwargs: "藿蕾"
    with runtime.ShopReceipt(task._run_log, "3-7", 29, 2) as receipt:
        assert task._shop_offers(frame, "3-7", 29, receipt=None if reading == "before" else receipt) == ()
        receipt.confirmed = True
    failures = [line for line in decision_logs.info if "[商店识别失败]" in line]
    assert len(failures) == int(reading != "blank")
    if reading == "price":
        assert "藿蕾" in failures[0] and "底栏费用=4" in failures[0]


def test_shop_failure_logs_only_change_batch_stage_or_new_evidence(decision_logs):
    task = CurrencyWars()
    for stage, batch, detail in (("3-7", 29, "藿蕾"), ("3-7", 29, "藿蕾"), ("3-7", 29, "藿霍"),
                                 ("3-7", 30, "藿霍"), ("3-6", 30, "藿霍")):
        frame = SimpleNamespace(offers=(), shop_read_failures={2: ui.ShopReadFailure(detail)})
        task._shop_offers(frame, stage, batch)
    failures = [line for line in decision_logs.info if "[商店识别失败]" in line]
    assert len(failures) == 4 and sum("藿蕾" in line for line in failures) == 1


def test_shop_failure_logs_skip_empty_player_and_readable_columns(decision_logs):
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label("星", (400, 308)), ui.Label("花火2", (695, 308)),
    ))
    frame.shop_slot_empty = lambda col: col > 1
    frame.match = lambda *_: False
    frame.offer_border_cost = lambda _: None
    assert [item.name for item in CurrencyWars()._shop_offers(frame, "1-1", 0)] == ["花火"]
    assert not any("[商店识别失败]" in line for line in decision_logs.info)


@pytest.mark.parametrize("readable_after", [1, 2, None])
def test_incomplete_shop_catalog_retries_twice_per_batch(readable_after, monkeypatch, decision_logs):
    task = SimCurrencyWars("normal")
    b = opening_team()
    task.board, task.price = b, 0
    misses = [0]
    open_shop = task._open_shop

    def open_with_missed_column(frame):
        current = open_shop(frame)
        misses[0] += 1
        if readable_after is None or misses[0] <= readable_after:
            current.shop_slot_empty = lambda column: column != 3
            current.shop_column_name = lambda column: ""
        return current

    monkeypatch.setattr(task, "_open_shop", open_with_missed_column)
    for _ in range(1 + (2 if readable_after is None else readable_after)):
        task._run_autonomous_shop(task.screen(cw.Page.BOARD), b)
        assert (b.stage, "商店") not in task.deferred_operations
        if misses[0] < 3 and task.shop_catalog is None:
            action = task.autonomous_strategy.decide_prep(prep(b, deferred_ops=task._autonomous_deferred(b.stage)))
            assert action == cw.OpenShopAction()
    assert task.shop_catalog.unknown_columns == (frozenset({3}) if readable_after is None else frozenset())
    info = "\n".join(decision_logs.info)
    assert "3:空栏、4:未识别" in info
    assert "第 4 栏未识别，将安排第 1/2 次重试" in info
    assert ("第 4 栏未识别，将安排第 2/2 次重试" in info) == (readable_after != 1)
    assert any("第 4 栏仍未识别，已重试 2 次" in line for line in decision_logs.warning) == (readable_after is None)
    task._reset_match_state()
    assert not task.autonomous_catalog_misses


@pytest.mark.parametrize("mode, final_node", [("normal", "3-7"), ("overclock", "3-5")])
@pytest.mark.parametrize("blind", [False, True])
def test_terminal_incomplete_shop_still_levels_then_only_refreshes_readable_batches(
        mode, final_node, blind, monkeypatch):
    task = SimCurrencyWars(mode)
    b = finalized_board(level=9, snow=True, stage=final_node, final_node=final_node, gold=96, exp=(8, 84))
    task.board, task.price = b, 2
    if not blind:
        task.offers = (offer("娜塔莎", 2, front=False, back=True),)
    open_shop = task._open_shop

    def incomplete(frame):
        shop_frame = open_shop(frame)
        shop_frame.shop_slot_empty = lambda col: col not in (0, 2) if not blind else False
        shop_frame.shop_column_name = lambda _: ""
        return shop_frame

    monkeypatch.setattr(task, "_open_shop", incomplete)
    policy = task.autonomous_strategy
    # 自动弹出的自然商店和主动重读属于同一批。
    task._remember_open_shop(incomplete(task.frame))
    for _ in range(2):
        assert task.shop_catalog is None
        assert policy.decide_prep(prep(b)) == cw.OpenShopAction()
        task._run_autonomous_shop(task.screen(cw.Page.BOARD), b)
    cached = task.shop_catalog
    assert task.events.count("open") == 3
    assert cached.unknown_columns == (frozenset(range(5)) if blind else frozenset({2}))
    assert policy.decide_prep(prep(b, cached_shop=cached)) == exp_plan(19)
    ten = finalized_board(level=10, snow=True, stage=final_node, final_node=final_node, gold=20)
    assert policy.decide_prep(prep(ten, cached_shop=cached)) == (
        cw.AdvanceBoardAction() if blind else cw.OpenShopAction())
    assert shop(ten, *task.offers, policy=policy, allow_partial=True, empty_columns=frozenset()) == (
        cw.CloseShopAction() if blind else cw.RefreshShopAction())


def test_partial_shop_known_buy_and_refresh_each_have_their_own_receipts(monkeypatch):
    task = SimCurrencyWars("normal")
    b = task.board = finalized_board(level=9, snow=True, stage="3-7", gold=96, exp=(8, 84))
    card = offer("大黑塔", 2, front=True, back=False)
    task.offers, task.price = (card,), 2
    task.autonomous_catalog_misses[b.stage, 0] = 2
    monkeypatch.setattr(SimFrame, "shop_slot_empty",
                        lambda frame, col: col != 2 and all(item.column != col for item in frame.offers))
    monkeypatch.setattr(SimFrame, "shop_column_name", lambda *_: "", raising=False)
    task._run_autonomous_shop(task.screen(cw.Page.BOARD), b)
    assert task.events.count("buy") == 1
    assert task.shop_catalog.offers == () and task.shop_catalog.unknown_columns == {2}
    assert task.autonomous_catalog_misses[b.stage, 0] == 3
    assert task.autonomous_strategy.decide_prep(prep(task.board, cached_shop=task.shop_catalog)) == exp_plan(19)
    revisit = task.screen(cw.Page.SHOP)
    task._read_shop_batch(revisit, b.stage, 0)
    assert "同批复访" in revisit.shop_read_context
    assert task.autonomous_catalog_misses[b.stage, 0] == 3
    task.stage_refreshes[b.stage] = 1
    task._run_autonomous_shop(task.screen(cw.Page.BOARD), task.board)
    assert task.autonomous_catalog_misses[b.stage, 1] == 1
    assert task.shop_catalog is None and not task.deferred_operations


def test_partial_shop_never_relaxes_price_balance_or_restricted_node_checks(policy):
    b = finalized_board(level=10, snow=True, stage="3-7", gold=96)
    ignored = offer("娜塔莎", 2, front=False, back=True)
    partial = dict(allow_partial=True, empty_columns=frozenset(), policy=policy)
    assert shop(b, ignored, price=None, **partial) == cw.CloseShopAction()
    assert shop(replace(b, gold=None), ignored, **partial) == cw.CloseShopAction()
    assert shop(replace(b, stage="3-6"), ignored, price=0, **partial) == cw.CloseShopAction()
    assert shop(b, ignored, price=0, **partial) == cw.RefreshShopAction()


def test_saved_match_reuses_state_and_new_match_resets_it(monkeypatch):
    task = CurrencyWars()
    task.configured_strategy = HIGH_HERTA
    task._set_strategy_for_mode("normal")
    previous = task.autonomous_strategy
    shop(opening_team(stage="1-6"), policy=previous)
    assert previous.formation_reached and previous.opening_search_done
    menu = SimpleNamespace(page=cw.Page.MODES, menu_mode="normal",
                           find=lambda *args, **kwargs: ui.Label("继续对局", (100, 100)))

    def continue_match(frame, *args, before_click, **kwargs):
        before_click()
        return frame

    monkeypatch.setattr(task, "_click_to", continue_match)
    assert task._resume_saved_match(menu) is menu
    assert task.autonomous_strategy is previous
    assert previous.formation_reached and previous.opening_search_done

    def play(frame, *, resume_current=False):
        if not resume_current:
            task._reset_match_state()
        return frame

    monkeypatch.setattr(task, "_play", play)
    assert task._play_with_restarts(menu) is menu
    assert previous.formation_reached and previous.opening_search_done
    task._start_match_sent = True
    assert task._play_with_restarts(menu) is menu
    assert not task.autonomous_strategy.formation_reached and not task.autonomous_strategy.opening_search_done
    shop(opening_team(stage="1-6"), policy=task.autonomous_strategy)
    assert task.autonomous_strategy.formation_reached and task.autonomous_strategy.opening_search_done
    task.configured_strategy = "default"
    task._set_strategy_for_mode("normal")
    assert task.autonomous_strategy.strategy_id == "default"


def test_autonomous_star_read_separates_glow(monkeypatch):
    task = CurrencyWars()
    frame = SimpleNamespace(card_stars=lambda s, *, separate_glow=False: separate_glow)
    seat = slot("front", 0, "大黑塔", front=True, back=False)
    assert not task._card_stars(frame, seat)
    task.configured_strategy = HIGH_HERTA
    task._set_strategy_for_mode("normal")
    assert task._card_stars(frame, seat)


@pytest.mark.parametrize("interruption, dialogs", [
    (1, (cw.Page.DANCE,)),
    (2, (cw.Page.RAIL_SHOP,)),
    (2, (cw.Page.CHOICE, cw.Page.GARDEN, cw.Page.RAIL_SHOP)),
])
def test_herta_interrupted_rotation_finishes_each_drag_once(monkeypatch, interruption, dialogs):
    task = SimCurrencyWars("normal")
    robin = slot("front", 2, "知更鸟", front=True, back=False, stars=2, equipment=1)
    sunday = slot("bench", 1, "星期日", front=True, back=True)
    spare = slot("bench", 3)
    task.board = board(robin, sunday, spare, stage="1-9", level=6, capacity=1)
    task._remember_autonomous_worn(robin, ("永动机",))
    frame = task.screen(cw.Page.BOARD)
    incoming = (sunday, herta._empty(robin))
    first = cw.MoveUnitAction(robin, spare, hold_step=True, remaining=(incoming,))
    original = task._move
    pages = iter((*dialogs, cw.Page.BOARD))
    seen = []

    def move(*args, **kwargs):
        result = original(*args, **kwargs)
        if len(task.events) == interruption:
            return task.screen(next(pages))
        return result

    def handle(f):
        seen.append(f.page)
        return task.screen(next(pages))

    monkeypatch.setattr(task, "_move", move)
    monkeypatch.setattr(task, "_play_step", handle)
    frame = task._execute_autonomous_prep(frame, task.board, first)
    assert frame.page == cw.Page.BOARD and task.deployment_moves == (incoming,)
    second = runtime.next_deployment_move(task.board, task.deployment_moves)
    frame = task._execute_autonomous_prep(frame, task.board, second)
    assert frame.page == cw.Page.BOARD and tuple(seen) == dialogs
    assert not task.held_deployment and not task.deployment_moves
    assert task.events == ["move", "move"] and not task._deployment_retries
    assert task.board.slots[0].unit == sunday.unit and task.board.slots[2].unit == robin.unit
    assert task.autonomous_worn_gear[spare.point, "知更鸟", 2] == ("永动机",)


@pytest.mark.parametrize("sent", (False, True))
def test_herta_rail_shop_before_or_after_drag_counts_only_real_attempts(monkeypatch, sent):
    task = SimCurrencyWars("normal")
    source = slot("front", 2, "海瑟音", front=True, back=True)
    target = slot("back", 1)
    task.board = board(source, target, stage="1-8")
    action = cw.MoveUnitAction(source, target)
    monkeypatch.setattr(task, "_move", CurrencyWars._move.__get__(task))
    monkeypatch.setattr(task, "_rail_shop", lambda f: task.screen(cw.Page.BOARD))

    def interrupt(frame, available, moved, message, *, attempts, before_drag):
        assert attempts == 1
        if sent:
            before_drag()
        popup = task.screen(cw.Page.RAIL_SHOP)
        assert moved(popup)
        return popup

    monkeypatch.setattr(task, "_drag_to", interrupt)
    for _ in range(2):
        frame = task.screen(cw.Page.BOARD)
        frame.fixed_partner = lambda _: False
        assert task._execute_autonomous_prep(frame, task.board, action).page == cw.Page.BOARD
    assert bool(task._failed_moves(task.board)) == sent
    assert sum(task._deployment_retries.values()) == (2 if sent else 0)
    assert not task.deployment_history and not task.held_deployment


def test_herta_unsent_second_move_keeps_stash_and_resumes_once(monkeypatch):
    task = SimCurrencyWars("normal")
    original = slot("front", 2, "知更鸟", front=True, back=False, stars=2, equipment=1)
    incoming = slot("bench", 1, "星期日", front=True, back=True)
    spare = slot("bench", 3)
    task.board = board(original, incoming, spare, stage="1-9", capacity=1)
    step = (incoming, herta._empty(original))
    first = cw.MoveUnitAction(original, spare, hold_step=True, remaining=(step,))
    frame = task._execute_autonomous_prep(task.screen(cw.Page.BOARD), task.board, first)
    with monkeypatch.context() as patch:
        patch.setattr(task, "_move", lambda *a, **kw: task.screen(cw.Page.DANCE))
        patch.setattr(task, "_play_step", lambda f: task.screen(cw.Page.BOARD))
        frame = task._execute_autonomous_prep(frame, task.board, cw.MoveUnitAction(*step))
    assert task.held_deployment == (original, spare) and task.deployment_moves == (step,)
    assert not task._deployment_retries
    action = runtime.next_deployment_move(task.board, task.deployment_moves)
    task._execute_autonomous_prep(frame, task.board, action)
    assert task.events == ["move", "move"] and not task.held_deployment
    assert task.board.slots[0].unit == incoming.unit


@pytest.mark.parametrize("issue", ("equipment", "halo", "stars", "population", "duplicate"))
def test_herta_interrupted_move_requires_clear_receipt_twice_before_stopping(monkeypatch, issue):
    task = SimCurrencyWars("normal")
    source = slot("front", 0, "星期日", front=True, back=True, equipment=1, halo=True)
    dest = slot("back", 1)
    before = board(source, dest)
    landed = slot("back", 1, "星期日", front=True, back=True, equipment=int(issue != "equipment"),
                  halo=issue != "halo", stars=None if issue == "stars" else 1)
    extra = (slot("bench", 0, "星期日", front=True, back=True),) if issue == "duplicate" else ()
    task.board = board(herta._empty(source), landed, *extra)
    if issue == "population":
        task.board = replace(task.board, used=2)
    reads = []

    def reread(f):
        reads.append(f.page)
        return f, task.board

    monkeypatch.setattr(task, "_read_board", reread)
    monkeypatch.setattr(task, "_observe", lambda: task.screen(cw.Page.BOARD))
    monkeypatch.setattr(task, "_play_step", lambda f: task.screen(cw.Page.BOARD))
    with pytest.raises(runtime.CurrencyWarsUnavailable, match="停止出战并保留现场"):
        task._recover_move(task.screen(cw.Page.RAIL_SHOP), before, (source, dest))
    assert reads == [cw.Page.BOARD] * 2 and not task.events and not task.deployment_history


@pytest.mark.parametrize("page", (cw.Page.CONFIRM_FIGHT, cw.Page.END_MATCH_CONFIRM, cw.Page.DISCONNECTED))
def test_herta_interrupted_move_never_confirms_or_exits(monkeypatch, page):
    task = SimCurrencyWars("normal")
    source, spare = task.board.field[0], slot("bench", 7)
    task._hold_move(task.board, (source, spare))
    monkeypatch.setattr(task, "_play_step", lambda f: pytest.fail("不能点出战、结束对局或返回"))
    with pytest.raises(runtime.CurrencyWarsUnavailable, match="保留现场"):
        task._recover_move(task.screen(page), task.board, (source, spare))
    assert task.held_deployment and not task._move_dialog_slots


@pytest.mark.parametrize("halo", (False, True))
def test_herta_interrupted_same_name_upgrade_checks_original_halo(monkeypatch, halo):
    task = SimCurrencyWars("normal")
    active = slot("front", 1, "花火", front=True, back=True, stars=1, halo=True)
    reserve = slot("bench", 1, "花火", front=True, back=True, stars=2)
    spare = slot("bench", 3)
    task._hold_move(board(active, reserve, spare), (active, spare))
    parked = slot("bench", 3, "花火", front=True, back=True, stars=1)
    target = herta._empty(active)
    before = board(target, reserve, parked)
    arrived = slot("front", 1, "花火", front=True, back=True, stars=2, halo=halo)
    task.board = board(arrived, herta._empty(reserve), parked)
    monkeypatch.setattr(task, "_observe", lambda: task.screen(cw.Page.BOARD))
    monkeypatch.setattr(task, "_rail_shop", lambda f: task.screen(cw.Page.BOARD))
    with nullcontext() if halo else pytest.raises(runtime.CurrencyWarsUnavailable, match="保留现场"):
        task._recover_move(task.screen(cw.Page.RAIL_SHOP), before, (reserve, target))
    assert bool(task.held_deployment) != halo and not task.events


def test_herta_interrupted_rollback_rechecks_without_resending(monkeypatch):
    task = SimCurrencyWars("normal")
    source = slot("front", 0, "知更鸟", front=True, back=False, stars=2, equipment=1)
    spare = slot("bench", 0)
    initial = task.board = board(source, spare)
    task._hold_move(initial, (source, spare))
    frame = task._move(task.screen(cw.Page.BOARD), initial, source, spare, action=cw.MoveUnitAction(source, spare))
    move = task._move

    def delayed(*args, **kwargs):
        assert kwargs["restore"]
        task._mark_move_dispatched()
        move(*args, **kwargs)
        return task.screen(cw.Page.RAIL_SHOP)

    monkeypatch.setattr(task, "_move", delayed)
    monkeypatch.setattr(task, "_play_step", lambda f: task.screen(cw.Page.BOARD))
    assert task._recover_move(frame, task.board).page == cw.Page.BOARD
    assert task.events == ["move", "move"] and task.board == initial
    assert not task.held_deployment and not task.deployment_moves


@pytest.mark.parametrize("case", ("already_filled", "moved_elsewhere", "promotion"))
def test_herta_interrupted_move_replans_after_reward_changes_slots(monkeypatch, case):
    task = SimCurrencyWars("normal")
    source = slot("bench", 1, "星期日", front=True, back=True)
    target = slot("front", 2)
    before = board(source, target)
    if case == "already_filled":
        task.board = board(source, slot("front", 2, "花火", front=True, back=True))
    elif case == "promotion":
        task.board = board(replace(source, unit=replace(source.unit, stars=2)), target)
    else:
        task.board = board(herta._empty(source), target, slot("back", 2, "星期日", front=True, back=True))
    task.deployment_moves = ((source, target),)
    monkeypatch.setattr(task, "_play_step", lambda f: task.screen(cw.Page.BOARD))
    assert task._recover_move(task.screen(cw.Page.CHOICE), before, (source, target)).page == cw.Page.BOARD
    assert not task.events and not task.deployment_moves and not task.deployment_history


def test_herta_interrupted_overflow_protects_planned_slots_and_displaced_duplicates(monkeypatch):
    task = SimCurrencyWars("normal")
    outgoing = slot("front", 1, "桂乃芬", front=True, back=True)
    spare = slot("bench", 0)
    next_card = slot("bench", 1, "海瑟音", front=True, back=True)
    displaced = slot("bench", 3, "桂乃芬", front=True, back=True)
    free = slot("bench", 4, "阿兰", front=True, back=False)
    task.board = board(herta._empty(outgoing), next_card, displaced, free, capacity=1)
    task._hold_move(task.board, (outgoing, spare))
    task.deployment_moves = ((next_card, herta._empty(outgoing)),)
    seen = []

    def overflow(state):
        seen.append(state.blocked_points)
        assert all(s.blocked for s in state.board.slots if s != free)
        return cw.OverflowSellAction(free)

    monkeypatch.setattr(task.autonomous_strategy, "decide_overflow", overflow)
    monkeypatch.setattr(task, "_autonomous_sale_blocks", lambda *a, **kw: frozenset())
    monkeypatch.setattr(task, "_sell_for_space", lambda f, s, **kw: s)
    assert task._run_autonomous_overflow(task.screen(cw.Page.BENCH_FULL)) == free
    assert seen == [{outgoing.point, spare.point, next_card.point, displaced.point}]


@pytest.mark.parametrize("new_page", [cw.Page.BATTLE, cw.Page.NODE_RESULT, cw.Page.MATCH_RESULT, cw.Page.BOARD])
def test_herta_interrupted_move_drops_old_plan_on_stage_exit(monkeypatch, new_page):
    task = SimCurrencyWars("normal")
    before = task.board
    move = before.field[0], slot("bench", 7)
    task._hold_move(before, move)
    task.deployment_moves = (move,)
    overlay = task.screen(cw.Page.DANCE)
    if new_page == cw.Page.BOARD:
        task.board = replace(before, stage="2-3")
    monkeypatch.setattr(task, "_play_step", lambda f: task.screen(new_page))
    assert task._recover_move(overlay, before, move).page == new_page
    assert not task.events and not task.held_deployment and not task.deployment_moves


def test_herta_interrupted_move_limits_repeated_overlay(monkeypatch):
    task = SimCurrencyWars("normal")
    calls = []
    overlay = task.screen(cw.Page.DANCE)
    monkeypatch.setattr(task, "_play_step", lambda f: calls.append(f) or f)
    with pytest.raises(runtime.CurrencyWarsUnavailable, match="连续弹窗"):
        task._resolve_move_dialogs(overlay, task.board.stage, task.board.field)
    assert 0 < len(calls) <= 16 and not task._move_dialog_slots


def test_herta_between_moves_handles_multiple_dialogs_with_original_plan(monkeypatch):
    task = SimCurrencyWars("normal")
    original, incoming = task.board.field[:2]
    spare = slot("bench", 7)
    task._hold_move(task.board, (original, spare))
    pending = task.deployment_moves = ((incoming, herta._empty(original)),)

    def open_reward(f):
        assert {original.point, spare.point, incoming.point} <= task._protected_move_points(task.board)
        return task.screen(cw.Page.DANCE)

    monkeypatch.setattr(task, "_rail_shop", open_reward)
    monkeypatch.setattr(task, "_run_autonomous_dialog", lambda f: task.screen(cw.Page.BOARD))
    assert task._play_step(task.screen(cw.Page.RAIL_SHOP)).page == cw.Page.BOARD
    assert task.held_deployment == (original, spare) and task.deployment_moves == pending
    assert not task._move_dialog_slots


@pytest.mark.parametrize("sent", (True, False))
def test_herta_interrupted_rollback_does_not_repeat_sent_drag(monkeypatch, sent):
    task = SimCurrencyWars("normal")
    source = slot("front", 0, "知更鸟", front=True, back=False, equipment=1)
    spare = slot("bench", 0)
    initial = task.board = board(source, spare)
    task._hold_move(initial, (source, spare))
    frame = task._move(task.screen(cw.Page.BOARD), initial, source, spare, action=cw.MoveUnitAction(source, spare))
    calls = []
    move = task._move

    def interrupted(*args, **kwargs):
        calls.append(kwargs["restore"])
        if len(calls) == 1:
            if sent:
                task._mark_move_dispatched()
            return task.screen(cw.Page.RAIL_SHOP)
        return move(*args, **kwargs)

    monkeypatch.setattr(task, "_move", interrupted)
    monkeypatch.setattr(task, "_observe", lambda: task.screen(cw.Page.BOARD))
    monkeypatch.setattr(task, "_rail_shop", lambda f: task.screen(cw.Page.BOARD))
    if sent:
        with pytest.raises(runtime.CurrencyWarsUnavailable, match="停止出战并保留现场"):
            task._recover_move(frame, task.board)
        assert task.held_deployment and calls == [True]
    else:
        task._recover_move(frame, task.board)
        assert task.board == initial and not task.held_deployment and calls == [True, True]


@pytest.mark.parametrize("detached,recovery", [
    (None, None), (cw.COMBO_EMBLEM, None), ("高周波电锯·特权", None), ("不匹配", None),
    (cw.COMBO_EMBLEM, "暂存漏读"), (None, "回场未到账"), (None, "光环丢失"),
])
def test_herta_blade_reseats_only_once_and_verifies_exact_returned_gear(monkeypatch, detached, recovery):
    task = SimCurrencyWars("normal")
    core = slot("front", 0, herta.CORE, front=True, back=False, halo=True, equipment=3)
    holder = slot("back", 0, "白露", front=False, back=True, equipment=3)
    blade = slot("back", 1, "千冶·刃", front=True, back=True)
    spare = slot("bench", 0)
    team = replace(board(core, holder, blade, spare, capacity=3), lineup=herta.HERTA_LINEUP)
    task.board = team
    plan = task.autonomous_strategy.decide_battle(finalized_board(), frozenset(), can_retry=True)
    assert plan.blade == cw.BladeAuthorization(restore_returned=True, allow_unconfirmed=True)
    task.inventory = []
    gear = ["碎星斩舰刀", "碎星斩舰刀", detached or cw.COMBO_EMBLEM]
    original = tuple(gear)
    task.loadouts[herta.CORE] = gear
    task._remember_autonomous_worn(core, gear)
    monkeypatch.setattr(SimFrame, "fixed_partner", lambda self, pt: False, raising=False)
    monkeypatch.setattr(SimFrame, "duplicate_deployment", lambda self: False, raising=False)
    monkeypatch.setattr(SimFrame, "front_markers", frozenset(), raising=False)
    monkeypatch.setattr(SimFrame, "assigned_halo", lambda self, pt: pt == core.point and self.slot_occupied(pt))
    monkeypatch.setattr(SimFrame, "blade_empowered", lambda self, s: s.point == holder.point, raising=False)
    monkeypatch.setattr(SimFrame, "slot_portrait_score", lambda self, pt, face: float(self.slot_portrait_matches(pt, face)),
                        raising=False)
    monkeypatch.setattr(task, "_move", runtime.StrategyRunner._move.__get__(task))
    monkeypatch.setattr(task, "_landed_card", lambda frame, source: frame)
    waits, moves = [], []
    if recovery:
        monkeypatch.setattr(task, "_recover_preparation", lambda *a, **kw: task.frame)
        monkeypatch.setattr(task, "_observe", lambda: task.frame)
    if recovery == "暂存漏读":
        first_read = True

        def read_board(frame):
            nonlocal first_read
            if first_read:
                first_read = False
                return frame, None
            return frame, task.board

        monkeypatch.setattr(task, "_read_board", read_board)

    def wait(check, seconds):
        waits.append(seconds)
        return task.frame if check(task.frame) else None

    def drag(frame, start, end, **opts):
        if start not in (core.point, spare.point):
            return SimCurrencyWars._drag(task, frame, start, end, **opts)
        opts["before_drag"]()
        moves.append((start, end))
        slots = {s.point: s for s in task.board.slots}
        if detached and start == core.point:
            task.inventory.append(gear.pop())
            if detached == "不匹配":
                gear[0] = "高周波电锯"
        if start == spare.point:
            assert all(point != spare.point for point, *_ in task.autonomous_worn_gear)
            if recovery == "回场未到账":
                raise runtime.CurrencyWarsReceiptTimeout("回场未收到回执")
        task.board = herta._after_move(task.board, slots[start], slots[end])
        task.board = replace(task.board, slots=tuple(
            replace(s, unit=replace(s.unit, equipment=len(gear))) if s.point == end else s for s in task.board.slots))
        task.screen(cw.Page.BOARD)
        if start == spare.point and recovery == "光环丢失":
            monkeypatch.setattr(SimFrame, "assigned_halo", lambda self, pt: False)
            raise runtime.CurrencyWarsReceiptTimeout("光环未确认")

    monkeypatch.setattr(task, "_wait", wait)
    monkeypatch.setattr(task, "_drag", drag)
    frame = task.screen(cw.Page.BOARD)
    assert task._check_blade_empowerment(frame, replace(team, slots=team.slots[:-1])) is None
    assert task._check_blade_empowerment(frame, replace(team, slots=(core, holder, spare))) is None
    assert not moves
    if recovery in ("回场未到账", "光环丢失"):
        reason = "回场已派发" if recovery == "回场未到账" else "原位已占用"
        with pytest.raises(runtime.CurrencyWarsUnavailable, match=reason):
            task._check_blade_empowerment(frame, team, authorization=plan.blade)
        assert task.held_deployment and moves == [(core.point, spare.point), (spare.point, core.point)]
        return
    if detached == "不匹配":
        with pytest.raises(runtime.CurrencyWarsUnavailable, match="成装不匹配"):
            task._check_blade_empowerment(frame, team, authorization=plan.blade)
        assert not any(e[0] == "equip" for e in task.events)
        return
    result = task._check_blade_empowerment(frame, team, authorization=plan.blade)
    assert result is task.frame and waits[-1] == 4
    assert tuple(gear) == original and not task.inventory and not task.held_deployment
    assert task._check_blade_empowerment(result, team) is None
    assert moves == [(core.point, spare.point), (spare.point, core.point)]


@pytest.mark.parametrize("stars", [2, 3])
def test_blade_pink_sides_with_dimmed_stars_require_orange_base(stars):
    image = Image.new("RGB", (1920, 1080))
    draw = ImageDraw.Draw(image)
    core = cw.Slot("front", 0, (745, 405), True)
    draw.rectangle((675, 412, 679, 458), fill=(255, 100, 42))
    draw.rectangle((805, 412, 809, 458), fill=(250, 95, 175))
    for n in range(stars):
        x = 743 + 18 * n - (stars - 1) * 9
        draw.rectangle((x-4, 440, x+4, 446), fill=(165, 171, 160) if n else (193, 205, 184))
    assert not ui.Frame(image, ()).blade_empowered(core)
    draw.rectangle((720, 467, 770, 470), fill=(237, 127, 32))
    frame = ui.Frame(image, ())
    assert frame.blade_empowered(core)
    assert frame.card_stars(core, separate_glow=True) == stars
    draw.rectangle((805, 412, 809, 458), fill=(0, 0, 0))
    assert not ui.Frame(image, ()).blade_empowered(core)


@pytest.mark.parametrize("case", ["park", "return", "normal", "offer", "disagree", "wrong_total", "low", "moved_copy"])
def test_herta_blade_accepts_two_matching_frames_only_for_known_three_star_move(monkeypatch, case):
    task = SimCurrencyWars("normal")
    core = slot("front", 0, herta.CORE, front=True, back=True, stars=3, equipment=3, halo=True)
    copy = slot("bench", 0, herta.CORE, front=True, back=True)
    spare = slot("bench", 4)
    start = board(core, copy, spare, stage="3-7")
    task._hold_move(start, (core, spare))
    task._blade_board = start if case != "normal" else None
    task._return_sent = case == "return"
    task.confirmed_copies[herta.CORE] = 9 if case == "wrong_total" else 10
    task.star_review.confirmed = True
    if case == "offer":
        task.star_review.offer_stage = start.stage
    moved = start if task._return_sent else herta._after_move(start, core, spare)
    if case == "moved_copy":
        moved = replace(moved, slots=tuple(replace(s, point=(565, 912)) if s == copy else s for s in moved.slots))
    point = core.point if task._return_sent else spare.point
    task.board = replace(moved, slots=tuple(
        replace(s, unit=replace(s.unit, stars=1 if case == "low" else None)) if s.point == point else s
        for s in moved.slots))
    monkeypatch.setattr(runtime.StrategyRunner, "_read_board", lambda self, f, **kw: (f, task.board))
    monkeypatch.setattr(task, "_observe", lambda: task.screen(cw.Page.BOARD))
    reads = iter((2 if case == "disagree" else 3, 3))
    monkeypatch.setattr(task, "_card_stars", lambda f, s: next(reads) if s.point == point else 1)
    _, result = CurrencyWars._read_board(task, task.screen(cw.Page.BOARD))
    actual = next(s.unit.stars for s in result.slots if s.point == point)
    assert actual == (3 if case in ("park", "return") else None)
    assert task.star_review.confirmed == (actual == 3)


def test_driver_restores_held_move_if_second_drag_fails(monkeypatch):
    task = SimCurrencyWars("normal")
    task.board = opening_team(stage="1-9")
    blade = slot("bench", 0, "千冶·刃", front=False, back=True)
    task.board = replace(task.board, slots=tuple(blade if s.point == blade.point else s for s in task.board.slots))
    action = task.autonomous_strategy.decide_prep(prep(task.board))
    assert action.hold_step
    original = task.board
    frame = task._execute_autonomous_prep(task.screen(cw.Page.BOARD), original, action)
    assert task.held_deployment and len(task.deployment_moves) == 1
    second = runtime.next_deployment_move(task.board, task.deployment_moves)
    original_move = task._move

    def fail_second(frame, b, source, target, **kwargs):
        if source.point == blade.point:
            raise CurrencyWarsActionUnready("第二步拖动未生效")
        return original_move(frame, b, source, target, **kwargs)

    monkeypatch.setattr(task, "_move", fail_second)
    monkeypatch.setattr(task, "_recover_preparation", lambda *args, **kwargs: task.frame)
    task._execute_autonomous_prep(frame, task.board, second)
    assert task.board == original
    assert task.held_deployment is None and task.deployment_moves == ()
    assert task.events == ["move", "move"]


@pytest.mark.parametrize("starter, item", (("大黑塔", None), ("花火", None), ("大黑塔", "连击星徽"), ("花火", "蓄能帆")))
def test_driver_can_withdraw_a_starter_to_complete_dot_without_removing_the_frontline(starter, item, monkeypatch):
    task = SimCurrencyWars("normal")
    core = slot("front", 0, starter, front=True, back=False, equipment=int(bool(item)))
    if item:
        task._remember_autonomous_worn(core, (item,))
        task.loadouts[starter] = [item]
    guinaifen = slot("front", 1, "桂乃芬", front=True, back=False)
    hysilens = slot("back", 0, "海瑟音", front=False, back=True)
    natasha = slot("bench", 0, "娜塔莎", front=True, back=False)
    task.board = before = board(core, guinaifen, hysilens, natasha, slot("bench", 1),
                                stage="1-3", level=5, capacity=3)
    task.inventory.clear()
    task.shop_catalog = catalog(before)
    task.pointer_parked_stage = before.stage
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))

    assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
    assert herta._names(task.board.field) == {"桂乃芬", "海瑟音", "娜塔莎"}
    assert herta._owned(task.board, starter)[0].zone == "bench"
    assert task.board.front_count == 2 and task.events == ["move", "move", "advance"]
    assert task.autonomous_strategy.opening_search_done
    if item:
        assert task.autonomous_worn_gear[slot("bench", 1).point, starter, 1] == (item,)


def test_transition_equipped_swap_restores_badge_on_failed_second_drag(monkeypatch):
    task = SimCurrencyWars("normal")
    wearer = slot("front", 0, "桂乃芬", front=True, back=True, equipment=1)
    incoming = slot("bench", 0, "镜流", front=True, back=False)
    task.board = before = board(wearer, slot("front", 1, "景元", front=True, back=True),
                                slot("back", 0, "白露", front=False, back=True), incoming,
                                slot("bench", 1), stage="1-6", level=5, capacity=3)
    task._remember_autonomous_worn(wearer, ("群攻星徽",))
    policy = task.autonomous_strategy
    assert shop(before, policy=policy) == cw.CloseShopAction()
    first = policy.decide_prep(prep(before))
    assert first.source == wearer and first.hold_step and first.target.zone == "bench"
    frame = task._execute_autonomous_prep(task.screen(cw.Page.BOARD), before, first)
    second = runtime.next_deployment_move(task.board, task.deployment_moves)
    assert second.source == incoming
    move = task._move

    def reject_incoming(frame, b, source, target, **kwargs):
        if source == incoming:
            raise CurrencyWarsActionUnready("第二步拖动未生效")
        assert kwargs["restore"]
        return move(frame, b, source, target, **kwargs)

    monkeypatch.setattr(task, "_move", reject_incoming)
    monkeypatch.setattr(task, "_recover_preparation", lambda *args, **kwargs: task.frame)
    task._execute_autonomous_prep(frame, task.board, second)
    assert task.board == before
    assert task.autonomous_worn_gear[wearer.point, "桂乃芬", 1] == ("群攻星徽",)
    assert not task.held_deployment and not task.deployment_moves
    assert not policy.opening_search_done


@pytest.mark.parametrize("parking_zone", ("front", "bench"))
def test_driver_restores_front_one_if_the_second_drag_fails_at_full_capacity(parking_zone, monkeypatch):
    task = SimCurrencyWars("normal")
    first = slot("front", 0, "花火", front=True, back=False, equipment=int(parking_zone == "front"))
    core = slot("front", 1, "大黑塔", front=True, back=False)
    parking = slot(parking_zone, 2)
    task.board = before = board(first, core, parking, stage="1-3", level=5, capacity=2)
    policy = task.autonomous_strategy
    policy.formation_reached = True
    action = policy.decide_prep(prep(before))
    assert action == cw.MoveUnitAction(first, parking, False, True, ((core, herta._empty(first)),))
    frame = task._execute_autonomous_prep(task.screen(cw.Page.BOARD), before, action)
    second = runtime.next_deployment_move(task.board, task.deployment_moves)
    move = task._move

    def reject_core(frame, b, source, target, **kwargs):
        if source == core:
            raise CurrencyWarsActionUnready("第二步拖动未生效")
        assert kwargs["restore"]
        return move(frame, b, source, target, **kwargs)

    monkeypatch.setattr(task, "_move", reject_core)
    monkeypatch.setattr(task, "_recover_preparation", lambda *args, **kwargs: task.frame)
    task._execute_autonomous_prep(frame, task.board, second)
    assert task.board == before
    assert task.held_deployment is None and task.deployment_moves == ()
    assert task.events == ["move", "move"]


def test_driver_does_not_park_sparkle_if_the_step_limit_would_leave_her_on_bench(monkeypatch):
    task = SimCurrencyWars("normal")
    first = slot("front", 0, "花火", front=True, back=False)
    core = slot("front", 1, "大黑塔", front=True, back=False)
    task.board = before = board(first, core, slot("bench", 0), stage="1-3", level=5, capacity=2)
    task.autonomous_strategy.formation_reached = True
    task.pointer_parked_stage = before.stage
    task.autonomous_steps[before.stage] = runtime.MAX_AUTONOMOUS_STEPS - 2
    task.shop_catalog = catalog(before, price=None)
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))

    assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
    assert task.board == before and task.events == ["advance"]
    assert task.held_deployment is None


def test_driver_confirms_investment_and_catalog_halo(monkeypatch, decision_logs):
    task = SimCurrencyWars("normal")
    monkeypatch.setattr("tasks.weekly.currency_wars.cfg", SimpleNamespace(get_value=lambda key, default: default))
    monkeypatch.setattr(task, "_observe", lambda **kwargs: task.frame)
    clicks = []

    frame = task.screen(cw.Page.CHOICE, choice="投资策略")
    titles = ("超光速提拔", "群攻", "节省工位")
    descriptions = ("1费角色升星", "群攻角色获得伤害增幅", "获得额外金币")
    frame.investment_groups = ((0,), (1,), (2,))
    frame.uncollected_investment_columns = frozenset()
    frame.investment_card_point = lambda i: (460 + i * 500, 490)
    frame.investment_card_title = lambda i: ui.Label(titles[i], frame.investment_card_point(i))
    frame.investment_card_texts = lambda i: (ui.Label(descriptions[i], (460 + i * 500, 610)),)
    frame.investment_titles = lambda: titles
    frame.investment_refresh_points = ()
    frame.investment_confirm = lambda *, enabled_only: ui.Label("确认", (960, 984)) if clicks else None
    frame.choice_confirm = lambda: None

    def investment_tap(f, point, *, before_click=None, **kwargs):
        if before_click:
            before_click()
        clicks.append(point)
        if point == (960, 984):
            task.screen(cw.Page.BOARD)

    monkeypatch.setattr(task, "_tap", investment_tap)
    assert task._play_step(frame).page == cw.Page.BOARD
    assert clicks == [(460, 490), (960, 984)]

    frame = task.screen(cw.Page.HALO)
    target = task.board.slots[0]
    task.halo_candidate = runtime.HaloSelection(frame.stage, ((target, None),), board=task.board)

    def select_target(f):
        task.halo_candidate = replace(task.halo_candidate, selected_face=np.zeros((2, 2, 3), dtype=np.uint8))
        return f

    monkeypatch.setattr(task, "_select_halo_target", select_target)
    monkeypatch.setattr(task, "_wait", lambda predicate, seconds: None)
    frame.halo_gold = 8
    frame.halo_skip = lambda: None
    frame.halo_title = lambda i: ("闭关", "战技精英")[i]
    frame.halo_title_label = lambda i: ui.Label(frame.halo_title(i), ui.HALO_OPTION_POINTS[i])
    frame.halo_refresh_status = lambda: (0, 0)
    frame.halo_effect_texts = lambda: pytest.fail("无需读取光环正文")
    frame.crop = lambda _: np.zeros((2, 2, 3), dtype=np.uint8)
    frame.halo_uses_extra_capacity = lambda i: False
    frame.halo_effect_selected = lambda i: ui.HALO_OPTION_POINTS[i] in clicks
    frame.find = lambda *args, **kwargs: ui.Label("确认", (969, 954))

    def halo_tap(f, point, *, before_click=None, **kwargs):
        if before_click:
            before_click()
        clicks.append(point)
        if point == (969, 954):
            task.screen(cw.Page.BOARD)

    monkeypatch.setattr(task, "_tap", halo_tap)
    assert task._play_step(frame).page == cw.Page.BOARD
    assert clicks[-2:] == [ui.HALO_OPTION_POINTS[1], (969, 954)]
    assert task.halo_candidate is None
    assert any("投资策略]" in line and "投资分组" in line for line in decision_logs.info)
    assert any("投资策略]" in line and "组评分" in line for line in decision_logs.debug)
    assert any("光环词条]" in line and "战技精英" in line for line in decision_logs.info)
    assert any("光环词条]" in line and "图鉴效果" in line for line in decision_logs.debug)
    assert task.autonomous_strategy.consume_decision_trace() is None


def test_failed_action_is_deferred_and_current_team_can_advance(monkeypatch):
    task = SimCurrencyWars("normal")
    monkeypatch.setattr("tasks.weekly.currency_wars.cfg", SimpleNamespace(currencywars_fast_mode=False))
    task.board = opening_team(stage="2-2", level=9)
    task.inventory.clear()
    task.pointer_parked_stage = task.board.stage
    task.deferred_operations.add((task.board.stage, "部署"))

    def fail(*args, **kwargs):
        raise CurrencyWarsActionUnready("商店按钮暂未识别")

    monkeypatch.setattr(task, "_open_shop", fail)
    monkeypatch.setattr(task, "_recover_preparation", lambda *a, **kw: task.frame)
    assert task._play_step(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
    assert (task.board.stage, "商店") in task.deferred_operations
    assert task.events == ["advance"]


@pytest.mark.parametrize("error_type", [runtime.CurrencyWarsReceiptTimeout, CurrencyWarsActionUnready])
def test_formation_shop_isolates_failed_column_and_resumes_search_after_purchase(monkeypatch, error_type):
    task = SimCurrencyWars("normal")
    task.board = board(
        slot("front", 0, "桂乃芬", front=True, back=True),
        slot("front", 1, "那刻夏", front=True, back=True),
        slot("back", 0, "灵砂", front=False, back=True),
        slot("bench", 0), slot("bench", 1), stage="1-6", gold=49, level=5, capacity=3,
    )
    core = offer("大黑塔", 2, 0, front=True, back=False)
    sparkle = offer("花火", 2, 1, front=True, back=True)
    transition = offer("云璃", 2, 2, front=True, back=True)
    task.offers = core, sparkle, transition
    attempts, snapshots = [], []
    decide_shop = task.autonomous_strategy.decide_shop
    send_action = task._action

    def record_decision(state):
        snapshots.append(state.unavailable_columns)
        return decide_shop(state)

    def action(frame, locate, send, after, message, **kwargs):
        if error_type is CurrencyWarsActionUnready and not attempts and locate(frame) == (core.point,):
            attempts.append(core.name)
            task.screen(cw.Page.SHOP, offers=task.offers, price=task.price)
            raise CurrencyWarsActionUnready("输入未发出")
        return send_action(frame, locate, send, after, message, **kwargs)

    def tap(frame, point, *, before_click=None, **kwargs):
        if before_click:
            before_click()
        if point == (1550, 890):
            attempts.append("refresh")
            task.offers = core, offer("海瑟音", 2, 3, front=True, back=True)
            task.price = 2
        else:
            bought = next(card for card in task.offers if card.point == point)
            attempts.append(bought.name)
            if bought == core and not task.stage_refreshes:
                task.screen(cw.Page.SHOP, offers=task.offers, price=task.price)
                raise runtime.CurrencyWarsReceiptTimeout("购买动作未获回执")
            task.offers = tuple(card for card in task.offers if card != bought)
            target = task.board.empty_bench[0]
            unit = cw.Unit(bought.name, bought.front, bought.back, bought.stars)
            task.board = replace(task.board, gold=task.board.gold - bought.cost, slots=tuple(
                replace(s, occupied=True, unit=unit) if s == target else s for s in task.board.slots
            ))
        task.screen(cw.Page.SHOP, offers=task.offers, price=task.price)

    monkeypatch.setattr(task.autonomous_strategy, "decide_shop", record_decision)
    monkeypatch.setattr(task, "_action", action)
    monkeypatch.setattr(task, "_tap", tap)
    monkeypatch.setattr(task, "_recover_preparation", lambda *args: task.screen(cw.Page.BOARD))
    stage = task.board.stage
    opened = cw.OpenShopAction()
    assert task._execute_autonomous_prep(task.screen(cw.Page.BOARD), task.board, opened).page == cw.Page.BOARD
    assert attempts == ["大黑塔", "花火"]
    assert snapshots == [frozenset(), frozenset({core.column})]
    assert task.board.gold == 47
    assert (stage, "商店") not in task.deferred_operations
    assert task.shop_catalog.offers == (transition,)
    task.board, _ = deploy_to_stability(task.autonomous_strategy, task.board)
    assert "那刻夏" in herta._names(task.board.field)
    assert herta._owned(task.board, "花火")[0].zone == "bench"
    state = prep(task.board, cached_shop=task.shop_catalog)
    assert task.autonomous_strategy.decide_prep(state) == opened
    assert "仍允许刷新" in trace_text(task.autonomous_strategy)[0]

    assert task._execute_autonomous_prep(task.screen(cw.Page.BOARD), task.board, opened).page == cw.Page.BOARD
    assert attempts == ["大黑塔", "花火", "refresh", "大黑塔"]
    assert snapshots[-2:] == [frozenset({core.column}), frozenset()]
    assert task.stage_refreshes[stage] == 1 and task.board.gold == 45
    assert (stage, "商店") not in task.deferred_operations


@pytest.mark.parametrize("fault", ["gold_changed", "offer_gone", "not_in_shop", "stage_changed", "stage_unknown",
                                   "late_charge"])
def test_formation_shop_defers_ambiguous_purchase_without_another_input(monkeypatch, fault):
    task = SimCurrencyWars("normal")
    task.board = board(slot("bench", 0), stage="1-7", gold=45, level=5)
    core = offer("大黑塔", 2, 0, front=True, back=False)
    sparkle = offer("花火", 2, 1, front=True, back=True)
    task.offers = core, sparkle
    attempts = []

    def tap(frame, point, *, before_click=None, **kwargs):
        before_click()
        attempts.append(point)
        current = task.screen(cw.Page.BOARD if fault == "not_in_shop" else cw.Page.SHOP,
                              offers=(sparkle,) if fault == "offer_gone" else task.offers, price=0)
        if fault == "gold_changed":
            current.gold -= core.cost
        if fault in ("stage_changed", "stage_unknown"):
            current.stage = "1-8" if fault == "stage_changed" else None
        raise runtime.CurrencyWarsReceiptTimeout("购买动作未获回执")

    def settle(frame):
        if attempts and fault == "late_charge":
            frame = task.screen(cw.Page.SHOP, offers=(sparkle,), price=0)
            frame.gold -= core.cost
        return frame

    monkeypatch.setattr(task, "_tap", tap)
    monkeypatch.setattr(task, "_settle_shop", settle)
    monkeypatch.setattr(task, "_recover_preparation", lambda *args: task.screen(cw.Page.BOARD))
    stage = task.board.stage
    with pytest.raises(runtime.CurrencyWarsUnavailable, match="结果未明"):
        task._execute_autonomous_prep(task.screen(cw.Page.BOARD), task.board, cw.OpenShopAction())
    assert attempts == [core.point]
    assert task.shop_catalog is None


def test_herta_confirmed_shop_overrides_false_three_star_history(monkeypatch):
    task = SimCurrencyWars("normal")
    core = slot("front", 0, "大黑塔", front=True, back=False, stars=3)
    team = board(core, slot("bench", 0))
    card = offer("大黑塔", 2, front=True, back=False)
    task.confirmed_copies["大黑塔"] = 9
    task.star_review.conflict = True
    monkeypatch.setattr(runtime.StrategyRunner, "_buy_shop_offer", lambda *_: (task.frame, 0, True))
    task._buy_shop_offer(task.frame, team, cw.BuyShopOfferAction(card), (card,), 0)
    assert "大黑塔" not in task.confirmed_copies
    assert not task.star_review.conflict


@pytest.fixture
def copy_board(monkeypatch):
    task = SimCurrencyWars("normal")
    monkeypatch.setattr(task, "_observe", lambda: task.screen(cw.Page.BOARD))

    def read(*stars, stage="1-1", name="刻律德菈"):
        task.board = board(*(slot("bench", i, name, front=False, back=True, stars=n)
                             for i, n in enumerate(stars)), stage=stage)
        frame = task.screen(cw.Page.BOARD)
        _, result = task._verify_board_stars(frame, task.board)
        if result is None:
            return None
        return tuple(s.unit.stars for s in result.slots)

    return task, read


@pytest.mark.parametrize("stars,total", [((1, 3), 10), ((2, 3), 12), ((1, 2, 3), 13)])
def test_verified_three_star_and_extra_copies_are_reused(copy_board, monkeypatch, stars, total):
    task, read = copy_board
    name = "桂乃芬"
    checks = []
    monkeypatch.setattr(SimFrame, "card_star_pattern_matches",
                        lambda f, s, n: checks.append((s.index, n)) or True)
    assert read(*stars[:-1], name=name) == stars[:-1]
    assert read(*stars, name=name, stage="1-6") == stars
    assert task.confirmed_copies[name] == total
    assert task.events.count(("sale-detail", name)) == len(stars)
    assert checks == [(len(stars) - 1, 3)] * 2
    monkeypatch.setattr(task, "_observe", lambda: pytest.fail("相同卡位和星级不重复取帧"))
    for _ in range(49):
        assert read(*stars, name=name, stage="1-7") == stars
    assert task.events.count(("sale-detail", name)) == len(stars)


@pytest.mark.parametrize("stars", [(2, 2, 2, 1), (3, 1, 1, 1), (3, 2, 2, 2)])
def test_surplus_without_a_three_star_or_mid_merge_keeps_history(copy_board, stars):
    task, read = copy_board
    assert read(1) == (1,)
    assert read(*stars) == (None,) * len(stars)
    assert task.confirmed_copies == {"刻律德菈": 1}
    assert not task.events


@pytest.mark.parametrize("failure", ["before", "after", "unstable", "identity"])
def test_surplus_requires_three_matching_frames_identity_and_clear_stars(copy_board, monkeypatch, failure):
    task, read = copy_board
    assert read(1) == (1,)
    checks = iter([failure != "before", failure != "after"])
    monkeypatch.setattr(SimFrame, "card_star_pattern_matches", lambda *_: next(checks))
    if failure == "unstable":
        readings = iter((1, 2, 1, 3))
        monkeypatch.setattr(task, "_card_stars", lambda *_: next(readings))
    if failure == "identity":
        monkeypatch.setattr(SimFrame, "employee_name", lambda *a, **kw: "白露")
    expected = {"identity": None, "unstable": (1, None)}.get(failure, (None, None))
    assert read(1, 3) == expected
    assert task.confirmed_copies == {"刻律德菈": 1}


def test_opening_shop_recovers_unseen_starter_and_keeps_both_copies(copy_board, decision_logs):
    task, read = copy_board
    task._change_copies("刻律德菈", 1, board(stage="1-1"))
    assert read(1, 1) == (1, 1)
    assert task.confirmed_copies == {"刻律德菈": 2}
    assert not task._changed_copies
    assert read(1, 1, stage="1-8") == (1, 1)
    assert any("刻律德菈" in line and "纠正" in line for line in decision_logs.info)


def test_extra_copy_requires_stable_identity_and_cannot_undo_a_sale(copy_board, monkeypatch):
    task, read = copy_board
    assert read(1) == (1,)
    task._change_copies("刻律德菈", 1, task.board)
    actual = task._open_detail

    def wrong(*args, **kwargs):
        detail = actual(*args, **kwargs)
        detail.employee_name = lambda **_: "桂乃芬"
        return detail

    monkeypatch.setattr(task, "_open_detail", wrong)
    assert read(1, 1, 1) is None
    assert ("sale-detail", "刻律德菈") in task.events
    assert task.confirmed_copies["刻律德菈"] == 2
    monkeypatch.setattr(task, "_open_detail", actual)
    assert read(1, 1) == (1, 1)
    task._change_copies("刻律德菈", -1)
    assert read(1, 1) == (None, None)
    assert task.confirmed_copies["刻律德菈"] == 1
    assert read(1) == (1,)


def test_stable_missing_or_wrong_stars_cannot_lower_or_inflate_confirmed_total(copy_board):
    task, read = copy_board
    assert read(1, 1) == (1, 1)
    assert read(1) == (None,)
    assert read() == ()
    assert task.confirmed_copies["刻律德菈"] == 2
    assert read(1, 1) == (1, 1)
    assert read(2, 1) == (None, None)
    assert task.confirmed_copies["刻律德菈"] == 2


def test_merge_and_new_cards_reconcile_without_source_or_double_counting(copy_board):
    task, read = copy_board
    assert read(1, 1, stage="2-3") == (1, 1)
    task.board = board(slot("bench", 0, "刻律德菈", front=False, back=True, stars=2),
                       slot("bench", 1), stage="2-3")
    _, merged = task._verify_board_stars(task.screen(cw.Page.BOARD), task.board)
    assert merged.slots[0].unit.stars == 2
    assert task.confirmed_copies == {"刻律德菈": 3}
    task._record_recruits("补给阶段", ("刻律德菈",))
    task._record_recruits("1费聘用书", ("刻律德菈",))
    assert task.confirmed_copies == {"刻律德菈": 3}
    assert read(2, 1, 1) == (2, 1, 1)
    assert task.confirmed_copies == {"刻律德菈": 5}
    assert not task._pending_recruits
    task._record_recruits("员工聘用书", ("白露",))
    task._reset_match_state()
    assert not task._pending_recruits


def test_four_cost_books_account_for_prior_selections_without_faking_board():
    task = CurrencyWars()
    task.autonomous_strategy = herta.HertaAutonomousStrategy()
    task.last_board = board(slot("bench", 0))
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label("4费聘用书", (1024, 61)), ui.Label("请选择1个", (1024, 99)),
        ui.Label("千冶·刃", (530, 382)), ui.Label("寒鸦", (840, 382))))
    task._record_recruits("4费聘用书", ("千冶·刃",))
    state = task._autonomous_dialog_snapshot(frame)
    assert task.autonomous_strategy.decide_dialog(state) == cw.SelectDialogIndicesAction((1,))
    assert not task.confirmed_copies and not task.last_board.slots[0].occupied


def test_reconciled_starter_completes_both_moves_at_1_8(copy_board):
    task, read = copy_board
    task._record_purchase(board(stage="1-1"), offer("刻律德菈", 1, front=False, back=True))
    assert read(1, 1) == (1, 1)
    task.board = board(*(slot("front", i, n, front=True, back=False)
                         for i, n in enumerate(("大黑塔", "瓦尔特", "星期日", "桂乃芬"))),
                       slot("back", 1, "白露", front=False, back=True),
                       slot("bench", 0, "刻律德菈", front=False, back=True),
                       slot("bench", 1, "刻律德菈", front=False, back=True, equipment=1),
                       slot("bench", 2), stage="1-8", capacity=5, level=5)
    for name in ("桂乃芬", "刻律德菈"):
        frame, current = task._verify_board_stars(task.screen(cw.Page.BOARD), task.board)
        action = (runtime.next_deployment_move(current, task.deployment_moves) if task.deployment_moves
                  else task.autonomous_strategy.decide_prep(prep(current)))
        assert isinstance(action, cw.MoveUnitAction)
        assert action.source.unit.name == name and action.source.unit.stars == 1
        task._execute_autonomous_prep(frame, current, action)
    assert task.board.slots[3].unit.name == "刻律德菈"
    assert task.board.used == 5 and task.confirmed_copies["刻律德菈"] == 2
    assert not task.held_deployment and not task.deployment_moves


def test_no_parking_when_followup_stars_are_unknown():
    team = board(*(slot("front", i, n, front=True, back=False)
                   for i, n in enumerate(("大黑塔", "瓦尔特", "星期日", "桂乃芬"))),
                 slot("back", 1, "白露", front=False, back=True),
                 slot("bench", 0, "刻律德菈", front=False, back=True, stars=None),
                 slot("bench", 1), stage="1-8", capacity=5, level=5)
    assert not herta.deployment(team, formed=False)
    known = replace(team.slots[-2], unit=replace(team.slots[-2].unit, stars=1))
    assert len(herta.deployment(replace(team, slots=(*team.slots[:-2], known, team.slots[-1])), formed=False)) == 2


def test_opening_waits_for_two_stable_bench_layouts_and_only_once(monkeypatch):
    task = SimCurrencyWars("normal")
    task.board = board(stage="1-1")
    initial = task.screen(cw.Page.BOARD)
    observed = []

    def observe():
        size = min(len(observed), 2)
        observed.append(size)
        task.board = board(*(slot("bench", i, name, front=False, back=True)
                             for i, name in enumerate(("白露", "刻律德菈")[:size])), stage="1-1")
        return task.screen(cw.Page.BOARD)

    monkeypatch.setattr(task, "_observe", observe)
    monkeypatch.setattr(runtime.time, "sleep", lambda _: None)
    settled = runtime.StrategyRunner._settle_board(task, initial)
    assert len(settled.bench_slots()) == 2
    assert task._settle_opening_cards(settled) is settled
    assert observed == [0, 1, 2, 2]


def test_copy_correction_requires_three_identical_reads(copy_board, monkeypatch):
    task, read = copy_board
    assert read(1) == (1,)
    samples = iter((1, None, 1, 1))
    monkeypatch.setattr(task, "_card_stars", lambda *_: next(samples))
    # 原卡始终清晰，只有新出现的副本不能确认。
    assert read(1, 1) == (1, None)
    assert task.confirmed_copies == {"刻律德菈": 1} and not task.events


def test_same_node_replacement_checks_new_identity_without_effect_history(copy_board):
    task, read = copy_board
    assert read(1) == (1,)
    assert read(1, name="瓦尔特") == (1,)
    assert task.confirmed_copies == {"瓦尔特": 1}
    assert task.events == [("sale-detail", "瓦尔特")]


@pytest.mark.parametrize("remaining", [0, 1])
def test_empty_positions_must_persist_across_two_complete_boards(copy_board, remaining):
    task, read = copy_board
    assert read(1, 1) == (1, 1)
    task.board = board(*(s if i < remaining else herta._empty(s) for i, s in enumerate(task.board.slots)),
                       stage="1-1")

    def check():
        return task._verify_board_stars(task.screen(cw.Page.BOARD), task.board)[1]

    assert all(s.unit.stars is None for s in check().slots if s.unit)
    assert task.confirmed_copies == {"刻律德菈": 2}
    assert all(s.unit.stars == 1 for s in check().slots if s.unit)
    assert task.confirmed_copies == ({"刻律德菈": 1} if remaining else {})
    assert not task._pending_departures


def test_missing_card_cannot_be_written_off_during_move_or_after_purchase(copy_board):
    task, read = copy_board
    assert read(1) == (1,)
    card = task.board.slots[0]
    task.board = board(herta._empty(card), stage="1-1")
    task._hold_move(task.board, (card, slot("bench", 1)))
    for _ in range(2):
        task._verify_board_stars(task.screen(cw.Page.BOARD), task.board)
    assert not task._pending_departures
    task._release_move()
    task._change_copies("刻律德菈", 1)
    for _ in range(2):
        task._verify_board_stars(task.screen(cw.Page.BOARD), task.board)
    assert task.confirmed_copies == {"刻律德菈": 2}


def test_departure_requires_visible_unlocked_slot_and_uninterrupted_reads(copy_board):
    task, read = copy_board
    assert read(1) == (1,)
    empty = slot("bench", 0)
    for seat in (empty, replace(empty, blocked=True), empty, replace(empty, occupied=True), empty):
        task.board = board(seat, stage="1-1")
        task._verify_board_stars(task.screen(cw.Page.BOARD), task.board)
        assert task.confirmed_copies == {"刻律德菈": 1}
    assert task._pending_departures
    task._reset_match_state()
    assert not task._pending_departures


@pytest.mark.parametrize("purchase,initial,stars", [(False, 1, 2), (False, 2, 3), (True, 1, 2), (True, 0, 2)])
def test_direct_upgrade_requires_strong_star_evidence_without_source(copy_board, monkeypatch, purchase, initial, stars):
    task, read = copy_board
    if initial:
        assert read(initial) == (initial,)
    if purchase:
        task._record_purchase(task.board if initial else board(), offer("刻律德菈", 1, front=False, back=True))
    expected = (3 ** (initial - 1) if initial else 0) + int(purchase)
    assert read(stars) == (None,)
    assert task.confirmed_copies == {"刻律德菈": expected}
    monkeypatch.setattr(SimFrame, "card_star_pattern_matches", lambda f, s, n: n == stars)
    assert read(stars) == (stars,)
    assert task.confirmed_copies == {"刻律德菈": 3 ** (stars - 1)}
    assert ("sale-detail", "刻律德菈") in task.events
    assert read(1) == (None,)
    assert task.confirmed_copies == {"刻律德菈": 3 ** (stars - 1)}


def test_unverified_star_pattern_after_detail_cannot_confirm_upgrade(copy_board, monkeypatch):
    task, read = copy_board
    assert read(1) == (1,)
    checks = iter((True, False))
    monkeypatch.setattr(SimFrame, "card_star_pattern_matches", lambda *_: next(checks))
    assert read(2) == (None,)
    assert task.confirmed_copies == {"刻律德菈": 1}
    assert task.events == [("sale-detail", "刻律德菈")]


def test_new_high_star_card_keeps_requiring_evidence_until_verified(copy_board, monkeypatch):
    task, read = copy_board
    assert read(1) == (1,)
    for _ in range(2):
        assert read(2, name="白露") == (None,)
        assert "白露" not in task.confirmed_copies
    monkeypatch.setattr(SimFrame, "card_star_pattern_matches", lambda *_: True)
    assert read(2, name="白露") == (2,)
    assert task.confirmed_copies == {"白露": 3}


def test_unattributed_eighth_to_ninth_copy_can_complete_a_chain_merge(copy_board):
    task, read = copy_board
    assert read(2, 2, 1, 1, name="大黑塔") == (2, 2, 1, 1)
    task.board = board(slot("bench", 0, "大黑塔", front=True, back=False, stars=3),
                       *(slot("bench", i) for i in range(1, 4)), stage="1-1")
    _, merged = task._verify_board_stars(task.screen(cw.Page.BOARD), task.board, require_pair="大黑塔")
    assert merged.slots[0].unit.stars == 3 and task.confirmed_copies == {"大黑塔": 9}
    assert not task.star_review.confirmed


def test_recruitment_choices_do_not_authorize_an_upgrade(copy_board):
    task, read = copy_board
    assert read(1) == (1,)
    task._record_recruits("员工聘用书", ("刻律德菈", "刻律德菈"))
    assert read(2) == (None,)
    assert task.confirmed_copies == {"刻律德菈": 1}
    assert not task._pending_recruits


@pytest.mark.parametrize("centers,stars,valid", [
    ((-9, 9), 2, True), ((-17, 0, 17), 3, True),
    ((-9, 9), 3, False), ((-16, 0, 16), 2, False), ((-19, -3), 2, False),
])
def test_direct_upgrade_requires_centered_star_pattern(centers, stars, valid):
    seat = slot("bench", 0)
    x, y = seat.point
    image = Image.new("RGB", (1920, 1080))
    draw = ImageDraw.Draw(image)
    for offset in centers:
        cx, cy = x + offset, y + 40
        draw.polygon(((cx, cy-6), (cx+2, cy-2), (cx+6, cy), (cx+2, cy+2),
                      (cx, cy+6), (cx-2, cy+2), (cx-6, cy), (cx-2, cy-2)), fill=(255, 215, 110))
    frame = ui.Frame(image, ())
    assert frame.card_star_pattern_matches(seat, stars) == valid


def test_unconfirmed_herta_cannot_start_front_one_handoff():
    team = board(slot("front", 0, "花火", front=True, back=False),
                 slot("front", 1, "大黑塔", front=True, back=False, stars=None),
                 slot("bench", 0), stage="3-2", capacity=2)
    assert not herta.deployment(team, formed=True)


def test_unreadable_or_incomplete_bench_does_not_authorize_copy_correction(copy_board):
    task, read = copy_board
    assert read(1) == (1,)
    task.board = board(*task.board.slots, slot("bench", 1, "刻律德菈", front=False, back=True),
                       replace(slot("bench", 2), occupied=True), stage="1-1")
    _, current = task._verify_board_stars(task.screen(cw.Page.BOARD), task.board)
    assert task.confirmed_copies["刻律德菈"] == 1
    assert not task.events and current.slots[1].unit.stars is None


def test_incomplete_bench_supports_snow_swap_without_claiming_total(copy_board, monkeypatch):
    task, _ = copy_board
    team = finalized_board(level=9, stage="3-2")
    unknown = tuple(replace(slot("bench", i), occupied=True) for i in (3, 4))
    snow = slot("bench", 7, "雪衣", front=True, back=False)
    task._board_names = {s.unit.name for s in team.field}
    before = replace(team, slots=(*team.slots, *unknown))
    task._record_purchase(before, offer("雪衣", 5, front=True, back=False))
    task.board = replace(before, slots=(*before.slots, snow))
    frame = task.screen(cw.Page.BOARD)
    known = runtime.SlotIdentity(frame.slot_mark(snow.point), "雪衣", False)
    task.slot_cache["bench", 7] = known
    for s in unknown:
        task.slot_cache[s.zone, s.index] = runtime.SlotIdentity(frame.slot_mark(s.point), None, False)
    _, current = task._verify_board_stars(frame, task.board)
    assert ("bench", 7) in task.slot_cache and all((s.zone, s.index) not in task.slot_cache for s in unknown)
    assert "雪衣" not in task.confirmed_copies and task._copy_deltas["雪衣"] == 1
    assert current.slots[-1].unit.stars is None and current.slots[-1].unit.move_stars == 1
    first, second = herta.deployment(current, formed=True)
    assert first[0].unit.name == "缇宝" and first[1].zone == "bench"
    assert second[0].point == snow.point and second[1].point == first[0].point
    for s in unknown:
        task.slot_cache[s.zone, s.index] = runtime.SlotIdentity(frame.slot_mark(s.point), None, False)
    monkeypatch.setattr(task, "_observe", lambda: pytest.fail("相同卡位和星级不应重复取帧"))
    task.board = herta._after_move(task.board, *first)
    _, next_board = task._verify_board_stars(task.screen(cw.Page.BOARD), task.board)
    assert all((s.zone, s.index) in task.slot_cache for s in unknown)
    action = runtime.next_deployment_move(next_board, (second,))
    assert isinstance(action, cw.MoveUnitAction) and action.source.unit.name == "雪衣"
    task._change_copies("雪衣", -1)
    assert task._copy_deltas["雪衣"] == 0 and "雪衣" not in task._local_star_reads
    task._reset_match_state()
    assert not task._copy_deltas and not task._unknown_reviews and not task._local_star_reads


@pytest.mark.parametrize("case", ["mismatch", "high", "purchase", "unknown"])
def test_incomplete_bench_rejects_unreliable_local_stars(copy_board, monkeypatch, case):
    task, _ = copy_board
    task._board_names = set()
    seat = slot("bench", 7, "雪衣", front=True, back=False, stars=2 if case == "high" else 1)
    task.board = board(seat, replace(slot("bench", 3), occupied=True), stage="3-2")
    if case == "purchase":
        task._change_copies("雪衣", 3)
    if case in ("mismatch", "unknown"):
        reads = iter((2 if case == "mismatch" else None, 1))
        monkeypatch.setattr(task, "_card_stars", lambda *_: next(reads))
    _, current = task._verify_board_stars(task.screen(cw.Page.BOARD), task.board)
    assert current.slots[0].unit.move_stars is None and not task.confirmed_copies


def test_local_stars_require_fresh_evidence_and_reconcile_on_complete_board(copy_board, monkeypatch):
    task, read = copy_board
    task._board_names = set()
    task._change_copies("雪衣", 1)
    snow = slot("bench", 0, "雪衣", front=True, back=False)
    task.board = board(snow, replace(slot("bench", 1), occupied=True), stage="3-2")
    frames = []

    def observe():
        frames.append(task.screen(cw.Page.BOARD))
        return frames[-1]

    monkeypatch.setattr(task, "_observe", observe)
    frame, current = task._verify_board_stars(task.screen(cw.Page.BOARD), task.board)
    assert len(frames) == 2 and current.slots[0].unit.local_stars == 1
    monkeypatch.setattr(frame, "slot_portrait_matches", lambda *_: False)
    _, current = task._verify_board_stars(frame, task.board)
    assert len(frames) == 4 and current.slots[0].unit.local_stars == 1
    task._change_copies("雪衣", 1)
    assert read(1, name="雪衣", stage="3-2") == (None,)
    assert "雪衣" not in task.confirmed_copies
    assert read(1, 1, name="雪衣", stage="3-2") == (1, 1)
    assert task.confirmed_copies["雪衣"] == 2 and not task._local_star_reads and not task._copy_deltas


def test_same_title_recruitment_waits_for_changed_cards_and_counts_one_choice(monkeypatch):
    task = SimCurrencyWars("normal")
    task.last_board = task.board

    def book(names):
        f = task.screen(cw.Page.CHOICE, choice="4费聘用书")
        f.matching = lambda *args: ()
        f.choice_confirm = lambda: None
        f.priced_recruitment = f.choice
        f.recruitment_cards = tuple(ui.Label(n, (500 + i * 250, 382)) for i, n in enumerate(names))
        return f

    first = book(("千冶·刃", "寒鸦", "缇宝"))
    clicks = []

    def pick(f, point, *, before_click, **_):
        before_click()
        clicks.append(point)
        book(("千冶·刃", "寒鸦", "瓦尔特"))
        return True

    monkeypatch.setattr(task, "_tap", pick)
    monkeypatch.setattr(task, "_observe", lambda **kwargs: task.frame)
    second = task._run_autonomous_dialog(first)
    assert clicks == [(500, 382)] and task._pending_recruits == {"千冶·刃": 1}
    assert task.autonomous_strategy.decide_dialog(task._autonomous_dialog_snapshot(second)).indices == (1,)


def test_herta_star_recheck_batches_all_rows_and_carries_only_verified_moves(monkeypatch):
    task = SimCurrencyWars("normal")
    cards = tuple(slot(zone, index, name, front=True, back=True, stars=None) for zone, index, name in (
        ("front", 0, "花火"), ("front", 1, "景元"), ("back", 0, "星期日"),
        ("bench", 0, "赛飞儿"), ("bench", 1, "瓦尔特")))
    locked = replace(slot("bench", 2, "寒鸦", front=False, back=True, stars=None), blocked=True)
    task.board = board(*cards, locked, slot("front", 2))
    frame = task.screen(cw.Page.BOARD)
    observations = []
    monkeypatch.setattr(task, "_observe", lambda: observations.append(task.frame) or task.frame)
    monkeypatch.setattr(task, "_card_stars", lambda f, s: 2 if len(observations) == 2 else None)
    _, checked = task._verify_board_stars(frame, task.board)
    assert len(observations) == 2
    assert task.confirmed_copies == {s.unit.name: 3 for s in cards}
    assert checked.slots[5].unit.stars is None
    source, target = checked.slots[0], checked.slots[-1]
    task._record_landing(source, target)
    task.board = herta._after_move(task.board, cards[0], target)
    monkeypatch.setattr(task, "_card_stars", lambda *_: None)
    _, moved = task._verify_board_stars(frame, task.board)
    assert moved.slots[-1].unit.stars == 2
    assert len(observations) == 4
    task._change_copies("花火", 1)
    _, purchased = task._verify_board_stars(frame, task.board)
    assert purchased.slots[-1].unit.stars is None
    assert purchased.slots[1].unit.stars == 2
    assert task.confirmed_copies["花火"] == 4
    task._reset_match_state()
    assert not task.confirmed_copies and not task._star_history


def test_herta_late_jing_yuan_return_does_not_disable_new_deployments(monkeypatch):
    task = SimCurrencyWars("normal")
    jing = slot("front", 1, "景元", front=True, back=True, equipment=1)
    sparkle = slot("front", 3, "花火", front=True, back=False)
    spare = slot("bench", 0)
    task.board = initial = board(jing, sparkle, spare, slot("back", 0), stage="1-9", capacity=6, level=6)
    frame = task.screen(cw.Page.BOARD)
    pending = ((sparkle, herta._empty(jing)),)
    action = cw.MoveUnitAction(jing, spare, hold_step=True, remaining=pending)
    frame = task._execute_autonomous_prep(frame, initial, action)
    move = task._move

    def delayed(*args, **kwargs):
        assert kwargs["restore"]
        move(*args, **kwargs)
        raise runtime.CurrencyWarsReceiptTimeout("回场回执迟到")

    monkeypatch.setattr(task, "_move", delayed)
    monkeypatch.setattr(task, "_stable_preparation", lambda *_: task.frame)
    assert task._recover_move(frame, task.board) is task.frame
    assert task.events == ["move", "move"] and task.board == initial
    assert not task.held_deployment and not task.deployment_moves
    assert (initial.stage, "部署") not in task.deferred_operations
    task._reject_move(task._deployment_layout(initial), (jing, spare), "原布局再次失败")
    assert task._failed_moves(replace(initial, gold=2)) == {(jing.point, spare.point)}
    bailu = slot("bench", 0, "白露", front=False, back=True)
    changed = replace(initial, slots=(jing, sparkle, bailu, initial.slots[-1]))
    assert not task._failed_moves(changed)
    assert herta.deployment(changed, formed=False, failed_moves=task._failed_moves(changed))


def test_herta_unresolved_deployment_keeps_match_without_escape_or_restart(monkeypatch):
    task = SimCurrencyWars("normal")
    task.board = task.last_board = board(slot("front", 0), stage="1-9")
    frame = task.screen(cw.Page.BOARD)
    monkeypatch.setattr(task, "_check_budget", lambda: None)
    monkeypatch.setattr(task, "_play_step", task._advance_autonomous_board)
    monkeypatch.setattr(task, "_escape_blocked_page", lambda *_: pytest.fail("不应主动退出"))
    with pytest.raises(runtime.CurrencyWarsUnavailable, match="前台仍为空"):
        task._play_with_restarts(frame)
    assert not task.events


def test_opening_reaches_combat_after_two_undispatched_drags(monkeypatch):
    task = SimCurrencyWars("normal")
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    task.board = board(
        slot("front", 0), slot("bench", 0, "那刻夏", output=True, front=True, back=True), slot("bench", 1, "星期日", front=True, back=True),
        slot("bench", 2, "托帕&账账", front=True, back=True, equipment=1),
        stage="1-1", capacity=3, level=4,
    )
    task.pointer_parked_stage = task.board.stage
    task.deferred_operations.update((task.board.stage, op) for op in ("商店", "配装"))
    frame = task.screen(cw.Page.BOARD)
    move = task._move
    attempted = []

    def simulate_drag(current, snapshot, source, target, *, action):
        attempted.append(source.unit.name)
        if source.unit.name != "托帕&账账":
            raise CurrencyWarsActionUnready("拖动前未确认可派发输入")
        return move(current, snapshot, source, target, action=action)

    monkeypatch.setattr(task, "_move", simulate_drag)
    monkeypatch.setattr(task, "_recover_preparation", lambda *args, **kwargs: task.frame)
    assert task._play_step(frame).page == cw.Page.BATTLE
    assert attempted == ["那刻夏", "那刻夏", "星期日", "星期日", "托帕&账账"]
    assert task.events == ["move", "advance"]


def test_hard_step_limit_and_dynamic_guide_restore(monkeypatch):
    task = SimCurrencyWars("overclock")
    limit = runtime.MAX_AUTONOMOUS_STEPS
    stage = task.board.stage
    task.autonomous_steps[stage] = limit - 1
    assert task._autonomous_step(task.frame) == stage
    assert task.autonomous_steps[stage] == limit
    with pytest.raises(runtime.CurrencyWarsUnavailable, match=rf"达到 {limit} 步操作上限"):
        task._autonomous_step(task.frame)

    fresh = cw.Lineup(("花火",), ("花火", "流萤"), ("白露", "寒鸦"), (), frozenset())
    data = cw.GuideInput(fresh, "测试攻略", "", (), "局内推荐攻略第一条", True)
    module = SimpleNamespace(read_and_build_lineup=lambda *a: data)
    monkeypatch.setitem(sys.modules, "dynamic_guide", module)
    monkeypatch.setattr(task, "_observe", lambda: task.frame)
    task._apply_inmatch_guide(task.frame)
    assert task.autonomous_strategy.guide is data and task.lineup is fresh
    task._reset_match_state()
    assert task.autonomous_strategy.strategy_id == HIGH_HERTA and task.lineup is None


# 决策日志与推进、光环交互

@pytest.mark.parametrize(("members", "trigger"), [
    (("景元", "白露", "瓦尔特", "三月七"), "2开拓银轨"),
    (("娜塔莎", "黑天鹅", "卡芙卡"), "3持续伤害"),
])
def test_prep_trace_reports_overview_and_locks_opening_once(members, trigger):
    policy = herta.HertaAutonomousStrategy()
    b = board(*(slot("front", i, name, front=True, back=True) for i, name in enumerate(members)),
              stage="1-3", level=5)
    state = prep(b, deferred_ops=frozenset({"商店", "部署"}))
    assert policy.decide_prep(state) == cw.AdvanceBoardAction()
    info, debug = trace_text(policy)
    assert all(word in info for word in ("节点概览", "模式 高难", "等级 5", "经验 0/4", "金币 24", "血量 95",
                                         "人口", "连击", "群攻", "生存位", "opening_search_done 锁定", trigger, "推进出战"))
    assert "在场名单" in debug and "备战席名单" in debug and "装备 0" in debug
    assert "在场名单" not in info
    policy.decide_prep(state)
    info, _ = trace_text(policy)
    assert "opening_search_done" not in info and "节点概览" not in info


def test_prep_trace_reports_formation_experience_and_clears_on_reset():
    policy = herta.HertaAutonomousStrategy()
    b = opening_team(stage="1-9", level=5)
    assert policy.decide_prep(after_shop(b)) == exp_plan(1)
    info, _ = trace_text(policy)
    assert "开局过渡 -> 阵容成型" in info and "群攻组件 大黑塔、瓦尔特" in info
    assert "连击组件" in info and "刻律德菈" in info and "白露" in info
    assert "opening_search_done 锁定，命中 阵容成型" in info
    assert "1-9 按节点升至 6 级" in info
    policy.decide_prep(prep(b))
    policy.reset_match()
    assert policy.consume_decision_trace() is None
    policy.decide_prep(prep(b))
    assert "开局过渡 -> 阵容成型" in trace_text(policy)[0]


def test_prep_trace_reports_two_step_deployment_and_a_failed_move():
    policy = herta.HertaAutonomousStrategy()
    low = slot("front", 0, "花火", front=True, back=False)
    high = slot("bench", 0, "花火", front=True, back=False, stars=2)
    vacancy = slot("bench", 1)
    b = board(low, high, vacancy, capacity=1)
    state = prep(b, deferred_ops=frozenset({"商店"}))
    assert policy.decide_prep(state) == cw.MoveUnitAction(
        low, vacancy, True, True, ((high, replace(low, occupied=False, unit=None)),),
    )
    info, debug = trace_text(policy)
    assert "hold_step" in info and "同名高星替换" in info and "备战席1 花火 → 前台1" in info
    assert "部署基准=" in debug and "评分=" in debug and "主力首张" in debug
    assert "评分=" not in info
    assert policy.decide_prep(replace(state, failed_moves=frozenset({(low.point, vacancy.point)}))) == cw.AdvanceBoardAction()
    assert "被 failed_moves 排除" in trace_text(policy)[1]


@pytest.mark.parametrize(("stage", "level", "gold", "reason"), [
    ("1-1", 3, 8, "1-1 按节点升至 4 级"),
    ("1-2", 3, 8, "1-2 按节点升至 4 级"),
    ("2-7", 7, 58, "2-7 按节点升至 8 级"),
    ("3-7", 8, 12, "3-7 按节点升至 9 级"),
])
def test_prep_trace_experience_reasons(stage, level, gold, reason):
    policy = herta.HertaAutonomousStrategy()
    b = (eight_targets(stage=stage, level=level, gold=gold) if stage == "3-7" else
         board(stage=stage, level=level, gold=gold))
    assert policy.decide_prep(prep(b, cached_shop=catalog(b))) == exp_plan(1)
    assert reason in trace_text(policy)[0]


@pytest.mark.parametrize("label, next_page", [
    ("开启宝库", cw.Page.TREASURY), ("幕后茶歇", cw.Page.TEA), ("开始茶歇", cw.Page.TEA),
    ("前往茶歇", cw.Page.TEA), ("前往补给", cw.Page.CHOICE),
])
def test_non_combat_advance_uses_node_trace_and_bypasses_battle_checks(label, next_page, monkeypatch):
    assert label in cw.NON_COMBAT_ADVANCE and label in ui.BOARD_ADVANCE
    policy = herta.HertaAutonomousStrategy()
    b = board(slot("front", 0), stage="1-8", capacity=0, level=4)
    assert policy.decide_prep(prep(b, advance_text=label, deferred_ops=frozenset({"商店"}))) == cw.AdvanceBoardAction()
    info, _ = trace_text(policy)
    assert f"推进节点（{label}）" in info and "非战斗阶段" in info

    task = CurrencyWars()
    frame = SimpleNamespace(stage=b.stage, page=cw.Page.BOARD, board_advance=ui.Label(label, (1700, 950)))
    destination = SimpleNamespace(stage=b.stage, page=next_page)

    def click_to(before, locate, after, message, *, before_click, **kwargs):
        assert before is frame and locate(before) == frame.board_advance.point
        assert before_click is None and after(destination)
        return destination

    def reject_battle_check(*args):
        pytest.fail("非战斗按钮不应检查前台或部署人数")

    monkeypatch.setattr(task, "_click_to", click_to)
    monkeypatch.setattr(task, "_front_ready", reject_battle_check)
    monkeypatch.setattr(task, "_deployment_blocks_fight", reject_battle_check)
    assert task._advance_autonomous_board(frame) is destination


@pytest.mark.parametrize("label, action, prompt", [
    ("选择主角", cw.EnterHaloAction(), "进入主角光环"),
    ("返回主角选择", cw.EnterHaloAction(), "进入主角光环"),
    ("跳过(1/2)", cw.AdvanceBoardAction(), "推进出战（跳过(1/2)）"),
    ("未知按钮", cw.AdvanceBoardAction(), "核对推进按钮"),
])
def test_prep_preserves_halo_skip_and_unknown_button_choices(label, action, prompt):
    policy = herta.HertaAutonomousStrategy()
    b = board(stage="1-8", level=6)
    assert policy.decide_prep(prep(b, advance_text=label, deferred_ops=frozenset({"商店"}))) == action
    assert prompt in trace_text(policy)[0]


def test_autonomous_advance_still_gates_combat_and_rejects_unknown_labels(monkeypatch):
    task = CurrencyWars()
    fight = ui.Label("出战", (1700, 950))
    skip = ui.Label("跳过(1/2)", fight.point)
    frame = SimpleNamespace(stage="1-8", board_advance=fight)
    task.last_board = board(stage=frame.stage)
    frame.capacity = task.last_board.used, task.last_board.capacity
    task.autonomous_strategy = Mock()
    task.autonomous_strategy.decide_battle.return_value = cw.BattlePlan(task.lineup)
    monkeypatch.setattr(task, "_advance_board", lambda before, label: label)
    monkeypatch.setattr(task, "_front_ready", lambda before, stage: False)
    with pytest.raises(runtime.CurrencyWarsUnavailable, match="前台仍为空"):
        task._advance_autonomous_board(frame)
    monkeypatch.setattr(task, "_front_ready", lambda before, stage: True)
    monkeypatch.setattr(task, "_deployment_blocks_fight", lambda before: True)
    with pytest.raises(runtime.CurrencyWarsUnavailable, match="部署人数不符合"):
        task._advance_autonomous_board(frame)
    frame.board_advance = skip
    assert task._advance_autonomous_board(frame) == skip
    frame.board_advance = ui.Label("未知按钮", fight.point)
    with pytest.raises(CurrencyWarsPageBlocked, match="未确认可用的推进按钮"):
        task._advance_autonomous_board(frame)


@pytest.mark.parametrize("title, button, expected_page, lost", [
    ("挑战结束", "继续挑战", cw.Page.NODE_RESULT, True),
    ("挑战成功", "继续挑战", cw.Page.NODE_RESULT, False),
    ("挑战结束", "前往结算", cw.Page.NODE_RESULT, True),
    ("挑战结束", "返回货币战争", cw.Page.MATCH_RESULT, False),
])
def test_early_level_recognizes_only_failed_node_title_without_health_inference(
        title, button, expected_page, lost, monkeypatch, decision_logs):
    task = SimCurrencyWars("normal")
    task.board = finalized_board(level=9, stage="2-1", gold=4, hp=80)
    task.last_board = task.board
    task.screen(cw.Page.BOARD)
    task._mark_battle_entry()
    task._battle_entry_stage = None  # 进入战斗后公共驱动会清除此临时标记。
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label(title, (960, 233)), ui.Label(button, (960, 899)),
    ))
    assert frame.page == expected_page and frame.stage is None
    monkeypatch.setattr(task, "_result_page", lambda current: current)
    assert task._play_step(frame) is frame
    policy = task.autonomous_strategy
    for hp in (80, 67, None):
        b = replace(task.board, stage="2-2", hp=hp)
        action = policy.decide_prep(after_shop(b))
        assert action == (exp_plan(1) if lost else cw.AdvanceBoardAction())
    if expected_page == cw.Page.NODE_RESULT:
        assert any(f"确认战败={lost}" in line for line in decision_logs.info)


@pytest.mark.parametrize("shown_stage, kind, lost", [
    ("2-1", "战斗", True), ("2-1", "遭遇", True), ("2-1", "首领", True),
    ("2-1", "奖励", False), ("2-1", "补给", False), ("1-3", "战斗", False),
])
def test_node_result_uses_challenge_end_and_visible_stage(shown_stage, kind, lost, monkeypatch):
    task = SimCurrencyWars("normal")
    policy = task.autonomous_strategy
    policy.mark_battle("2-1")
    # 结算标题、小字节点号和战斗类型的位置取自实测画面。
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label("挑战结束", (960, 228)), ui.Label(shown_stage, (913, 285)), ui.Label(kind, (1010, 285)),
        ui.Label("继续挑战", (960, 895)),
    ))
    assert frame.page == cw.Page.NODE_RESULT and frame.node_result_heading == "挑战结束"
    assert frame.result_heading is None
    monkeypatch.setattr(task, "_result_page", lambda current: current)
    task._play_step(frame)
    b = finalized_board(level=9, stage="2-2", gold=4)
    assert policy._previous_battle_lost(b) is lost
    assert shop(eight_targets(stage="2-2", missing="寒鸦", gold=12), policy=policy) == (
        cw.RefreshShopAction() if lost else cw.CloseShopAction())


@pytest.mark.parametrize("stage, lost", [("1-3", True), ("1-2", False)])
def test_node_result_reads_joined_stage_and_battle_label(policy, stage, lost):
    policy.mark_battle(stage)
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label("挑战结束", (960, 228)), ui.Label("1-3X战斗", (960, 285)),
        ui.Label("Lv.4", (1150, 406)), ui.Label("继续挑战", (960, 895)),
    ))
    assert frame.page == cw.Page.NODE_RESULT and frame.stage is None
    message = policy.record_node_result(node_result(frame.stage, frame.node_result_heading, frame.node_result_labels))
    assert policy._battle_lost is lost
    assert "类型=战斗" in message and "结算节点=1-3" in message


@pytest.mark.parametrize("titles", [("挑战失败",), ("挑战成功", "挑战结束")])
def test_node_result_does_not_use_old_or_ambiguous_titles(titles):
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), (
        *(ui.Label(title, (960, 228)) for title in titles), ui.Label("继续挑战", (960, 895)),
    ))
    assert frame.node_result_heading is None


@pytest.mark.parametrize("previous_title, reward_title", [
    ("挑战结束", "挑战成功"), ("挑战结束", "挑战结束"),
    ("挑战成功", "挑战结束"),
])
def test_loss_search_reward_battle_and_confirmation_cannot_change_eligible_loss(
        previous_title, reward_title, monkeypatch, decision_logs):
    task = SimCurrencyWars("normal")
    policy = task.autonomous_strategy
    policy.mark_battle("2-5")
    policy.record_node_result(node_result("2-5", previous_title))
    task.last_result_stage = "2-6"
    task.last_board = task.board = finalized_board(stage="2-6")
    frame = task.screen(cw.Page.BOARD)
    frame.active_reward_node = True
    task._mark_battle_entry()
    task.screen(cw.Page.CONFIRM_FIGHT).stage = None
    task._mark_battle_entry()
    monkeypatch.setattr(task, "_result_page", lambda current: current)
    result = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label(reward_title, (960, 233)), ui.Label("继续挑战", (960, 899)),
    ))
    assert result.page == cw.Page.NODE_RESULT
    task._play_step(result)
    missing = eight_targets(stage="2-7", missing="寒鸦", gold=12)
    complete = finalized_board(stage="2-7", gold=4)
    lost = previous_title == "挑战结束"
    assert shop(missing, policy=policy) == (cw.RefreshShopAction() if lost else cw.CloseShopAction())
    assert policy.decide_prep(after_shop(complete)) == (exp_plan(1) if lost else cw.AdvanceBoardAction())
    assert sum("保留 2-5 战败记录" in line for line in decision_logs.info) == int(lost)
    # 下一场为首领战。没有结算证据时，也不能继续使用 2-5 的结果。
    task.last_board = task.board = complete
    task.screen(cw.Page.BOARD)
    task._mark_battle_entry()
    task._observe_battle_progress(task.screen(cw.Page.BATTLE))
    assert shop(replace(missing, stage="3-1"), policy=policy) == cw.CloseShopAction()
    policy.record_node_result(node_result(None, "挑战结束"))
    assert shop(replace(missing, stage="3-1"), policy=policy) == cw.RefreshShopAction()


@pytest.mark.parametrize("final_node, boss", [("3-7", "2-7"), ("3-5", "2-5")])
@pytest.mark.parametrize("advance", cw.NON_COMBAT_ADVANCE)
def test_loss_search_and_early_level_skip_consecutive_supply_and_reward_nodes(final_node, boss, advance, policy):
    policy.mark_battle(boss)
    policy.record_node_result(node_result(None, "挑战结束"))
    policy.mark_reward_node("3-1")
    policy.decide_dialog(dialog("补给阶段", cw.DialogCard(0, "白露", supply_item="光能电池"), stage="3-1"))
    policy.mark_reward_node("3-2")
    b = finalized_board(stage="3-2", final_node=final_node, level=9, gold=4)
    assert policy.decide_prep(after_shop(b, advance_text=advance)) == exp_plan(1)
    missing = eight_targets(stage="3-3", final_node=final_node, missing="千冶·刃", gold=12)
    ready = replace(b, stage="3-3")
    assert policy.decide_prep(after_shop(missing)) == cw.OpenShopAction()
    assert shop(missing, policy=policy) == cw.RefreshShopAction()
    assert policy.decide_prep(after_shop(ready)) == exp_plan(1)
    policy.reset_match()
    # 新局相同的首领失败不能复用上局的补给和奖励记录。
    policy.mark_battle(boss)
    policy.record_node_result(node_result(None, "挑战结束"))
    assert shop(missing, policy=policy) == cw.CloseShopAction()
    assert policy.decide_prep(after_shop(ready)) == cw.AdvanceBoardAction()


@pytest.mark.parametrize("title", ["挑战成功", "挑战结束", "挑战失败", None])
def test_loss_search_uses_latest_encounter_result_and_expires_if_missing(title, policy):
    policy.mark_battle("2-2")
    policy.record_node_result(node_result(None, "挑战结束"))
    policy.mark_reward_node("2-3")
    policy.decide_dialog(dialog("补给阶段", cw.DialogCard(0, "花火", supply_item="光能电池"), stage="2-3"))
    policy.decide_dialog(dialog("遭遇节点", cw.DialogCard(0, "遭遇其一"), stage="2-4"))
    assert shop(eight_targets(stage="2-4", missing="寒鸦", gold=12), policy=policy) == cw.RefreshShopAction()
    policy.mark_battle("2-4")
    if title:
        policy.record_node_result(node_result(None, title))
    missing = eight_targets(stage="2-5", missing="寒鸦", gold=12)
    expected = cw.RefreshShopAction() if title == "挑战结束" else cw.CloseShopAction()
    assert shop(missing, policy=policy) == expected
    assert shop(replace(missing, gold=56), policy=policy) == cw.RefreshShopAction()


def test_loss_search_keeps_result_when_supply_needs_no_selection(monkeypatch):
    task = SimCurrencyWars("normal")
    policy = task.autonomous_strategy
    policy.mark_battle("2-2")
    policy.record_node_result(node_result(None, "挑战结束"))
    task.board = finalized_board(stage="2-3")
    task.last_result_stage = "2-2"
    task.supply_stage = task.board.stage  # 本次补给已有来源，不能拿上次战斗结算替代。
    supply = task.screen(cw.Page.CHOICE, choice="补给阶段")
    supply.stage = None
    monkeypatch.setattr(task, "_run_autonomous_dialog", lambda frame: frame)
    assert task._play_step(supply) is supply
    assert shop(eight_targets(stage="2-4", missing="寒鸦", gold=12), policy=policy) == cw.RefreshShopAction()


def test_early_level_unverified_result_or_conflict_cannot_enable_discount(policy):
    b = finalized_board(level=9, stage="3-3", gold=4, hp=1)
    policy.record_node_result(node_result("3-2", "挑战结束"))  # 接管时无本局出战记录。
    assert policy.decide_prep(after_shop(b)) == cw.AdvanceBoardAction()
    policy.mark_battle("3-2")
    assert policy.decide_prep(after_shop(b)) == cw.AdvanceBoardAction()
    policy.record_node_result(node_result("3-1", "挑战结束"))
    assert policy.decide_prep(after_shop(b)) == cw.AdvanceBoardAction()
    policy.reset_match()
    policy.mark_battle("3-2")
    policy.record_node_result(node_result("3-2", "挑战结束"))
    policy.record_node_result(node_result(None, "挑战结束"))
    assert policy.decide_prep(after_shop(b)) == exp_plan(1)
    policy.record_node_result(node_result(None, "挑战成功"))
    assert policy.decide_prep(after_shop(b)) == cw.AdvanceBoardAction()
    policy.record_node_result(node_result(None, "挑战结束"))
    assert policy.decide_prep(after_shop(b)) == cw.AdvanceBoardAction()


def test_battle_entry_logs_each_field_slot_with_stars_and_known_gear(monkeypatch, decision_logs):
    task = SimCurrencyWars("normal")
    core = slot("front", 0, "大黑塔", front=True, back=False, stars=2, equipment=2)
    sparkle = slot("front", 1, "花火", front=True, back=False, equipment=0)
    healer = slot("back", 5, "风堇", front=False, back=True, stars=None, equipment=1)
    task.board = board(
        core, sparkle, slot("front", 2), slot("front", 3),
        *(slot("back", i) for i in range(5)), healer,
        slot("bench", 0, "星期日", front=True, back=True),
        stage="2-7",
    )
    task.last_board = task.board
    task._remember_autonomous_worn(core, ("碎星斩舰刀", "高周波电锯"))
    frame = task.screen(cw.Page.BOARD)

    def click_to(before, locate, after, message, *, before_click, **kwargs):
        assert locate(before) == frame.board_advance.point
        assert not decision_logs.info
        before_click()
        destination = task.screen(cw.Page.CONFIRM_FIGHT)
        assert after(destination)
        return destination

    monkeypatch.setattr(task, "_click_to", click_to)
    assert CurrencyWars._advance_board(task, frame, frame.board_advance).page == cw.Page.CONFIRM_FIGHT
    task._mark_battle_entry()

    front, back = decision_logs.info
    assert all(line.startswith("2-7 [连击大黑塔·出战阵容]") for line in (front, back))
    assert "前台1 大黑塔（2★，装备 碎星斩舰刀、高周波电锯" in front
    assert "前台2 花火（1★，装备 无" in front
    assert "前台3 空位、前台4 空位" in front
    assert "后台6 风堇（星级未识别，装备 1 件，名称未识别" in back
    assert all(f"后台{i} 空位" in back for i in range(1, 6))
    assert all("星期日" not in line for line in decision_logs.info)


@pytest.mark.parametrize("advance_text, prompt", [
    (None, "核对推进按钮"), ("出战", "推进出战"), ("幕后茶歇", "推进节点（幕后茶歇）"),
])
def test_prepare_driver_deduplicates_consecutive_prompts(advance_text, prompt, monkeypatch, decision_logs):
    task = SimCurrencyWars("normal")
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    monkeypatch.setattr(task, "_autonomous_deferred", lambda stage: frozenset({"部署", "商店", "配装"}))
    monkeypatch.setattr(task, "_execute_autonomous_prep", lambda frame, board, action: task.screen(cw.Page.BATTLE))
    task.inventory = []
    task.board = opening_team(stage="2-2")
    monkeypatch.setattr(task, "_park_pointer", lambda stage: None)
    monkeypatch.setattr(SimFrame, "board_advance", property(
        lambda frame: ui.Label(advance_text, (960, 950)) if advance_text else None,
    ))

    def prepare_once():
        task._run_autonomous_prepare(task.screen(cw.Page.BOARD))

    prepare_once()
    prepare_once()
    assert sum(prompt in line for line in decision_logs.info) == 1
    assert sum("在场名单" in line for line in decision_logs.debug) == 2
    task.board = replace(task.board, hp=80)
    prepare_once()
    assert sum(prompt in line for line in decision_logs.info) == 2
    task.board = replace(task.board, stage="2-3")
    prepare_once()
    assert sum(prompt in line for line in decision_logs.info) == 3
    assert sum("节点概览" in line for line in decision_logs.info) == 2
    task._reset_match_state()
    prepare_once()
    assert sum(prompt in line for line in decision_logs.info) == 4


def test_shop_trace_shows_every_column_and_rules_at_the_correct_level():
    policy = herta.HertaAutonomousStrategy()
    b = opening_team()
    core = offer("大黑塔", 2, 0, front=True, back=False)
    transition = offer("灵砂", 3, 1, front=True, back=True)
    special = offer("白厄", 4, 2, front=True, back=False)
    state = cw.ShopSnapshot(b, 2, (core, transition, special), empty_columns=frozenset({3}))
    assert policy.decide_shop(state) == cw.BuyShopOfferAction(core)
    info, debug = trace_text(policy)
    assert "1:大黑塔/1★/2金、2:灵砂/1★/3金、3:白厄/1★/4金、4:空栏、5:未识别" in info
    assert "刷新费 2 金，当前金币 24" in info and "大黑塔追 3★" in info
    assert all(word in debug for word in ("大黑塔追 3★", "报价异常", "SPECIAL拦截", "_search_targets", "预算阈值"))
    assert "已成型过滤纯过渡牌" not in info and "排序键" not in info

    b = eight_targets(missing="寒鸦", stage="2-3", gold=56)
    assert shop(b, policy=policy) == cw.RefreshShopAction()
    info, debug = trace_text(policy)
    assert "继续搜 寒鸦" in info and "预算阈值=56" in debug
    assert shop(replace(b, gold=55), policy=policy) == cw.CloseShopAction()
    assert "刷新后预算不足" in trace_text(policy)[0]


def test_shop_and_prep_traces_explain_full_bench_and_taking_a_merge():
    policy = herta.HertaAutonomousStrategy()
    reserve = slot("bench", 0, "虎克", front=True, back=False)
    front = slot("front", 0, "白露", front=True, back=True)
    b = board(front, reserve, stage="1-2", capacity=1)
    core = offer("大黑塔", 2, front=True, back=False)
    assert policy.decide_shop(cw.ShopSnapshot(b, 2, (core,))) == cw.CloseShopAction()
    info, debug = trace_text(policy)
    assert "返回棋盘为 大黑塔 腾位" in info and "入选" in debug
    assert policy.decide_prep(prep(b, cached_shop=catalog(b, core))) == cw.SellUnitAction(reserve)
    assert "过渡期满席" in trace_text(policy)[0]

    core_0 = slot("bench", 0, "大黑塔", front=True, back=False)
    core_1 = replace(core_0, index=1, point=(425, 725))
    b = replace(b, slots=(front, core_0, core_1))
    assert policy.decide_shop(cw.ShopSnapshot(b, 2, (core,))) == cw.BuyShopOfferAction(core, True)
    assert "可直接合成" in trace_text(policy)[0]


def test_equip_trace_reports_loadout_inventory_reservations_and_decision():
    policy = herta.HertaAutonomousStrategy()
    state = equip_state(("光能电池", "光能电池", "和平手枪", "和平手枪"), ("花火", ()))
    assert planned_equipment(policy, state) == cw.SkipEquipAction()
    info, debug = trace_text(policy)
    assert "当前没有可执行的背包配装操作" in info
    assert "已穿戴 {'花火': ()}" in debug and "闲置背包" in debug
    assert "光能电池有2，消耗1，留料2，高顺位=知更鸟/永动机" in debug
    assert "光能电池不足以合成并留料" in debug
    success = replace(state, inventory=(*state.inventory, "光能电池"))
    assert planned_equipment(policy, success).result == "蓄能帆"
    assert "材料充足且满足高顺位留料" in trace_text(policy)[0]


def test_halo_entry_collects_both_rows_and_excludes_locked_assigned_and_rejected_slots(monkeypatch):
    task = SimCurrencyWars("normal")
    core = task.board.slots[0]
    support = slot("back", 0, "刻律德菈", front=False, back=True)
    marked = slot("back", 1, "千冶·刃", front=True, back=True)
    locked = replace(slot("back", 2, "风堇", front=False, back=True), blocked=True)
    excluded = slot("back", 3, "缇宝", front=False, back=True)
    reserves = slot("bench", 0, "寒鸦", front=False, back=True)
    task.board = board(core, support, marked, locked, excluded, reserves)
    task.halo_excluded.add((task.board.stage, excluded.point))
    frame = task.screen(cw.Page.BOARD)
    frame.assigned_halo = lambda point: point == marked.point
    monkeypatch.setattr(task, "_click_to", lambda *args, **kwargs: task.screen(cw.Page.HALO))

    assert task._enter_autonomous_halo(frame, task.board).page == cw.Page.HALO
    selection = task.halo_candidate
    assert selection.target is None and selection.selected_face is None
    assert tuple(s for s, _ in selection.cards) == (core, support)
    assert selection.rear_points == ((710, 760), (797, 760), (884, 760), (970, 760))
    assert tuple(s.unit.name for s in selection.board.field if s.unit.has_halo) == ("千冶·刃",)


def test_halo_board_reads_a_backend_badge_even_with_a_cached_identity(monkeypatch):
    task = SimCurrencyWars("normal")
    support = slot("back", 0, "风堇", front=False, back=True)
    task.board = board(support)
    frame = task.screen(cw.Page.BOARD)
    frame.assigned_halo = lambda point: point == support.point
    frame.card_role = lambda _: (False, True)
    frame.card_stars = lambda *_, **__: 1
    portrait = frame.slot_mark(support.point)
    task.slot_cache["back", 0] = runtime.SlotIdentity(portrait.astype(np.int16), "风堇", False, portrait, 1)
    monkeypatch.setattr(task, "_board_layout", lambda f, **_: (f, task.board.slots))
    _, observed = CurrencyWars._read_board(task, frame)
    assert observed.field[0].unit.has_halo
    assert task._force_sell_reserve(frame, support) == (frame, False)


def setup_halo_frame(task, cards, *, price=2, remaining=5, gold=24, can_skip=False):
    frame = task.screen(cw.Page.HALO)
    frame.halo_gold = gold
    frame.halo_skip = lambda: ui.Label("跳过", (1500, 900)) if can_skip else None
    frame.halo_title = lambda i: cards[i].title
    frame.halo_title_label = lambda i: ui.Label(cards[i].title, ui.HALO_OPTION_POINTS[i])
    frame.halo_refresh_status = lambda: (price, remaining)
    frame.halo_effect_texts = lambda: tuple((card.effect_text,) for card in cards)
    frame.halo_uses_extra_capacity = lambda i: cards[i].uses_extra_capacity
    frame.find = lambda *args, **kwargs: ui.Label("确认", (969, 954))
    return frame


def halo_review_task(monkeypatch):
    task = SimCurrencyWars("normal")
    target = task.board.slots[0]
    task.halo_candidate = runtime.HaloSelection(task.board.stage, ((target, None),), board=task.board)
    clicks = []

    def select(frame):
        task.halo_candidate = replace(task.halo_candidate, selected_face=frame.crop(ui.HALO_TARGET_FACE))
        return frame

    def tap(f, point, *, before_click, **kwargs):
        before_click()
        clicks.append(point)
        if point == (969, 954):
            task.screen(cw.Page.BOARD)

    def screen(left, right, refresh=(1, 7), gold=24):
        f = setup_halo_frame(task, [cw.HaloOptionCard(i, title) for i, title in enumerate((left, right))], gold=gold)
        f.halo_refresh_status = lambda: refresh
        f.halo_effect_texts = lambda: pytest.fail("不能依赖效果描述")
        f.halo_uses_extra_capacity = lambda _: pytest.fail("不能从画面正文推断额外人口")
        f.crop = lambda _: np.zeros((2, 2, 3), dtype=np.uint8)
        f.halo_effect_selected = lambda i: ui.HALO_OPTION_POINTS[i] in clicks
        return f

    monkeypatch.setattr(task, "_select_halo_target", select)
    monkeypatch.setattr(task, "_tap", tap)
    monkeypatch.setattr(task, "_wait", lambda *_: None)
    return task, screen, clicks


@pytest.mark.parametrize("sent", [False, True])
def test_herta_verified_replacement_requires_this_confirmation_and_checks_title_on_return(monkeypatch, sent):
    task, screen, _ = halo_review_task(monkeypatch)
    core = slot("front", 0, "大黑塔", front=True, back=False, halo=True)
    task.board = board(core, stage="2-7")
    task.autonomous_strategy.core_halo = "终结火铳"
    task.halo_candidate = runtime.HaloSelection("2-7", ((core, None),), board=task.board)
    frame = screen("逐日", "天可汗", refresh=(2, 0))
    events = []

    def confirm(f, locate, advanced, message, **kwargs):
        assert f.page == cw.Page.HALO_REPLACE and kwargs["attempts"] == 1
        events.append("确认")
        return task.screen(cw.Page.BOARD)

    monkeypatch.setattr(task, "_choose_catalog_halo", lambda *args: (task.screen(cw.Page.HALO_REPLACE), sent))
    monkeypatch.setattr(task, "_click_to", confirm)
    monkeypatch.setattr(task, "_cancel_halo_replacement", lambda f: events.append("取消") or f)
    result = task._run_autonomous_halo(frame)
    assert events == (["确认"] if sent else ["取消"])
    policy = task.autonomous_strategy
    assert policy.core_halo == "终结火铳"
    assert task.pending_halo_check == (cw.HaloReview("大黑塔", "逐日") if sent else None)
    if sent:
        monkeypatch.setattr(runtime.StrategyRunner, "_read_board", lambda self, f, **kw: (f, task.board))
        monkeypatch.setattr(task, "_read_worn_halo", lambda f, *args: (f, "终结火铳"))
        with pytest.raises(runtime.CurrencyWarsUnavailable, match="替换未核实"):
            CurrencyWars._read_board(task, result)
        assert task.pending_halo_check == cw.HaloReview("大黑塔", "逐日")
        monkeypatch.setattr(task, "_read_worn_halo", lambda f, *args: (f, "逐日"))
        CurrencyWars._read_board(task, result)
        assert policy.core_halo == "逐日" and task.pending_halo_check is None


def test_herta_first_plane_never_clicks_skip_when_only_forbidden_halos_remain(monkeypatch):
    task, screen, clicks = halo_review_task(monkeypatch)
    frame = screen("命定主角", "闭关", refresh=(2, 0))
    frame.halo_skip = lambda: ui.Label("跳过", (1500, 900))
    with pytest.raises(runtime.CurrencyWarsUnavailable, match="不允许跳过"):
        task._run_autonomous_halo(frame)
    assert not clicks


@pytest.mark.parametrize("unread", ["", "花团锦蔟"])
def test_halo_partial_title_uses_only_last_screen_after_five_rereads(monkeypatch, unread):
    task, screen, clicks = halo_review_task(monkeypatch)
    reads = []

    def observe(*, until=None):
        if until is None:
            return task.frame
        reads.append(until)
        return screen(unread, "战技精英")

    monkeypatch.setattr(task, "_observe", observe)
    assert task._run_autonomous_halo(screen("逐日", unread)).page == cw.Page.BOARD
    assert len(reads) == 5 and len(set(reads)) == 1
    assert clicks == [ui.HALO_OPTION_POINTS[1], (969, 954)]


def test_herta_corrected_halo_is_scored_and_confirmed_in_original_column(monkeypatch):
    task, screen, clicks = halo_review_task(monkeypatch)
    frame = screen("飞速进场", "终结火")
    reading = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label("飞速进场", ui.HALO_OPTION_POINTS[0]), ui.Label("终结火", ui.HALO_OPTION_POINTS[1]),
    ))
    frame.halo_title = reading.halo_title
    frame.halo_title_label = reading.halo_title_label

    def observe(*, until=None):
        assert until is None, "已确认两个标题，不应再进行有时限的标题复核"
        return task.frame

    monkeypatch.setattr(task, "_observe", observe)
    assert task._run_autonomous_halo(frame).page == cw.Page.BOARD
    assert task._halo_rereads == 0
    assert clicks == [ui.HALO_OPTION_POINTS[1], (969, 954)]
    assert task.autonomous_strategy.core_halo == "终结火铳"


def test_halo_deadline_reentry_and_page_change(monkeypatch):
    task, screen, clicks = halo_review_task(monkeypatch)
    now = [1]
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: now[0]))
    reads = []

    def slow(*, until):
        reads.append(until)
        now[0] += 30
        return screen("", "")

    monkeypatch.setattr(task, "_observe", slow)
    for _ in range(2):
        with pytest.raises(runtime.CurrencyWarsUnavailable, match="保留选择界面"):
            task._run_autonomous_halo(screen("", ""))
    assert reads == [61, 61] and not clicks
    task._reset_match_state()
    stage = task.board.stage
    monkeypatch.setattr(task, "_observe", lambda **_: task.screen(cw.Page.CHOICE))
    assert task._review_halo(screen("", ""), stage, lambda _: True).page == cw.Page.CHOICE
    assert not clicks


@pytest.mark.parametrize("titles,status,gold,count", [
    (("战技精英", "逐日"), None, None, 0),
    (("闭关", "未来增援"), None, 24, 5),
    (("闭关", "未来增援"), (1, None), 24, 5),
    (("闭关", "未来增援"), (2, None), 24, 0),
    (("闭关", "未来增援"), (1, 6), None, 5),
    (("炼金术", "战技精英"), (1, 6), None, 5),
])
def test_halo_review_only_requires_relevant_prices_and_gold(monkeypatch, titles, status, gold, count):
    task, screen, clicks = halo_review_task(monkeypatch)
    reads, refreshes = [], []
    frame = screen(*titles, refresh=status, gold=gold)

    def observe(*, until=None):
        if until is not None:
            reads.append(until)
        return task.frame

    monkeypatch.setattr(task, "_observe", observe)
    monkeypatch.setattr(task, "_refresh_halo", lambda f, quote, i: refreshes.append((quote, i)) or f)
    task._run_autonomous_halo(frame)
    assert len(reads) == count
    assert refreshes == ([((2, None), 0)] if status == (2, None) else [])
    if not refreshes:
        assert clicks[-1] == (969, 954)


def test_halo_unknown_title_refreshes_first_and_never_becomes_forced_choice(monkeypatch):
    task, screen, clicks = halo_review_task(monkeypatch)
    reads, refreshes = [], []
    monkeypatch.setattr(task, "_observe", lambda **kw: reads.append(kw) or task.frame)

    def uncertain(f, price, index):
        refreshes.append(index)
        raise runtime.CurrencyWarsReceiptTimeout("未确认扣费")

    monkeypatch.setattr(task, "_refresh_halo", uncertain)
    frame = screen("闭关", "花团锦蔟")
    assert task._run_autonomous_halo(frame) is frame
    with pytest.raises(runtime.CurrencyWarsUnavailable):
        task._run_autonomous_halo(screen("坏词条", "未知卡"))
    assert len(reads) == 5 and refreshes == [1] and not clicks


@pytest.mark.parametrize("replacement_stage", (None, "drag", "confirm"))
def test_halo_driver_reads_cards_then_drags_to_center_and_reevaluates_replacement(monkeypatch, replacement_stage):
    task = SimCurrencyWars("normal")
    core = task.board.slots[0]
    blade = slot("back", 0, "千冶·刃", front=True, back=True)
    sustain = slot("back", 1, "寒鸦", front=False, back=True)
    task.board = board(core, blade, sustain, stage="2-7")
    events = []
    selected = None
    centered = None
    reads = 0
    cards = (halo_option(0, "领猎人"), halo_option(1, "未来增援"))

    def open_halo(*_, **__):
        frame = setup_halo_frame(task, cards)

        def read_title(index):
            nonlocal reads
            reads += 1
            return cards[index].title

        def scores(points, portrait):
            name = next(s.unit.name for s in task.board.field
                        if np.array_equal(portrait, frame.slot_mark(s.point)))
            return tuple(float((point == ui.HALO_TARGET and name == centered)
                               or point == source_points[name]) for point in points)

        frame.halo_title = read_title
        frame.halo_effect_texts = lambda: pytest.fail("拖动前后都仅核对标题")
        frame.halo_target_present = lambda: centered is not None
        frame.halo_portrait_scores = scores
        frame.crop = lambda _: frame.slot_mark(next(s.point for s in task.board.field if s.unit.name == centered))
        frame.halo_effect_selected = lambda i: i == selected
        return frame

    def expect(predicate, *_):
        assert predicate(task.frame)
        return task.frame

    def drag(frame, start, end, *, before_drag, **_):
        nonlocal centered
        assert reads
        assert end == ui.HALO_TARGET
        before_drag()
        name = next(name for name, point in source_points.items() if point == start)
        assert name in (blade.unit.name, sustain.unit.name)
        events.append(("drag", name, start))
        if replacement_stage == "drag" and name == blade.unit.name:
            task.screen(cw.Page.HALO_REPLACE)
        else:
            centered = name

    def tap(frame, point, *, before_click, **_):
        nonlocal selected
        before_click()
        events.append(("click", point))
        if point == ui.HALO_OPTION_POINTS[0]:
            selected = 0
        else:
            assert point == (969, 954)
            task.screen(cw.Page.HALO_REPLACE if replacement_stage == "confirm" and centered == blade.unit.name
                        else cw.Page.BOARD)

    def cancel(*_):
        nonlocal centered, selected
        centered = selected = None
        events.append(("cancel",))
        return open_halo()

    source_points = {core.unit.name: ui.HALO_FRONT[0], blade.unit.name: (710, 760), sustain.unit.name: (797, 760)}
    monkeypatch.setattr(task, "_click_to", open_halo)
    monkeypatch.setattr(task, "_expect", expect)
    monkeypatch.setattr(task, "_observe", lambda: task.frame)
    monkeypatch.setattr(task, "_drag", drag)
    monkeypatch.setattr(task, "_tap", tap)
    monkeypatch.setattr(task, "_wait", lambda *_: None)
    monkeypatch.setattr(task, "_dismiss_event_overlay", cancel)
    frame = task._enter_autonomous_halo(task.screen(cw.Page.BOARD), task.board)
    assert reads == 0 and not events

    frame = task._run_autonomous_halo(frame)
    expected = [("drag", blade.unit.name, (710, 760))]
    clicks = [("click", ui.HALO_OPTION_POINTS[0]), ("click", (969, 954))]
    if replacement_stage is not None:
        if replacement_stage == "confirm":
            expected += clicks
        expected += [("cancel",), ("drag", sustain.unit.name, (797, 760))]
        assert frame.page == cw.Page.HALO
        assert (task.board.stage, blade.point) in task.halo_excluded
        assert task.autonomous_strategy.core_halo is None
        frame = task._run_autonomous_halo(frame)
    assert frame.page == cw.Page.BOARD
    assert events == expected + clicks
    assert task.halo_candidate is None
    assert task.autonomous_strategy.core_halo is None


@pytest.mark.parametrize("remaining", (0, 1))
def test_halo_driver_third_plane_skips_or_refreshes_without_dragging(monkeypatch, remaining):
    task = SimCurrencyWars("normal")
    task.board = replace(task.board, stage="3-1")
    target = task.board.slots[0]
    task.halo_candidate = runtime.HaloSelection(task.board.stage, ((target, None),), board=task.board)
    cards = (halo_option(0, "未来增援"), halo_option(1, "闭关"))
    frame = setup_halo_frame(task, cards, gold=2, remaining=remaining, can_skip=True)
    actions = []
    monkeypatch.setattr(task, "_select_halo_target", lambda _: pytest.fail("刷新和跳过前不应拖动角色"))
    monkeypatch.setattr(task, "_refresh_halo", lambda f, price, index: actions.append((price, index)) or f)
    monkeypatch.setattr(task, "_click_to", lambda *_args, **_kwargs: actions.append("skip") or task.screen(cw.Page.BOARD))
    updated = task._run_autonomous_halo(frame)
    assert updated.page == (cw.Page.HALO if remaining else cw.Page.BOARD)
    assert actions == ([((2, 1), 1)] if remaining else ["skip"])


def test_halo_option_trace_explains_winning_card_refresh_skip_and_forced_choice():
    policy = herta.HertaAutonomousStrategy()
    b = opening_team(stage="3-1", capacity=7)
    risky = cw.HaloOptionCard(0, "怪拳", "优先施放普攻，伤害增幅提高，敌人难度提升8", True)
    preferred = halo_option(1, "邀请函")
    support = b.slots[3]
    snapshot = halo_snapshot(b, risky, preferred, gold=3, refresh_remaining=1)
    assert policy.decide_halo_option(snapshot) == cw.SelectHaloOptionAction(1, support)
    info, debug = trace_text(policy)
    assert all(word in info for word in ("怪拳（占额外人口）", "邀请函（不占额外人口）", "刷新报价 2", "余次 1",
                                       "光环金币 3", "评分最高", "刻律德菈"))
    assert "优先施放普攻" not in info
    assert risky.effect_text not in debug and "未匹配图鉴" in debug and "策略评分=3" in debug

    safe = cw.HaloOptionCard(1, "增幅", "伤害增幅提高，额外伤害")
    snapshot = replace(snapshot, options=(risky, safe))
    assert policy.decide_halo_option(snapshot) == cw.RefreshHaloAction()
    assert "两侧均不可选" in trace_text(policy)[0]
    snapshot = replace(snapshot, refresh_remaining=0)
    assert policy.decide_halo_option(snapshot) == cw.SkipHaloAction()
    assert "刷新余次为 0，没有可选词条" in trace_text(policy)[0]

    assert policy.decide_halo_option(replace(snapshot, can_skip=False)) == cw.SkipHaloAction()
    forced = policy.decide_halo_option(replace(snapshot, can_skip=False, options=(risky, halo_option(1, "未来增援"))))
    assert isinstance(forced, cw.SelectHaloOptionAction) and forced.index == 1
    info, debug = trace_text(policy)
    assert "按安全优先级兜底" in info
    assert "未匹配图鉴" in debug and "敌人难度=0" in debug


def test_investment_trace_includes_groups_scores_and_refresh_choice():
    policy = herta.HertaAutonomousStrategy()
    state = dialog("投资环境", cw.DialogCard(0, "战争边疆"), cw.DialogCard(1, "连击概念股", uncollected=True),
                   groups=((0,), (1,), (2,)), catalog_first=True, refresh_available=True)
    assert policy.decide_dialog(state) == cw.RefreshDialogAction()
    info, _ = trace_text(policy)
    assert "0:战争边疆=-1 分、1:连击概念股（未收录）=1 分、2:未完整识别" in info
    assert "当前最高分为 1 分" in info

    cards = (cw.DialogCard(0, "本金充裕＋"), cw.DialogCard(1, "全员晋升"), cw.DialogCard(2, "天降救兵"))
    for title in ui.INVESTMENT_CHOICES:
        paired = dialog(title, *cards, groups=((0,), (1, 2)), refresh_available=True)
        assert policy.decide_dialog(paired) == cw.RefreshDialogAction(((1, 2),))
        info, debug = trace_text(policy)
        assert "0:本金充裕＋=4 分、1:全员晋升=-1 分、2:天降救兵=1 分" in info
        assert "投资组 (1, 2)，组评分=-1 分" in info
        assert "保留当前最高分组 (0,)" in info
        assert "单卡评分=(-1, 1)，组评分=-1" in debug
        incomplete = replace(paired, cards=(*cards[:2], cw.DialogCard(2, "")))
        assert policy.decide_dialog(incomplete) == cw.RefreshDialogAction(((1, 2),))
        info, _ = trace_text(policy)
        assert "1:全员晋升=-1 分、2:未完整识别" in info
        assert "投资组 (1, 2)，组评分=未完整识别" in info


@pytest.mark.parametrize(("page", "title", "names", "reason"), [
    (cw.Page.CHOICE, "补给阶段", ("大黑塔", "白露"), "物资顺位"),
    (cw.Page.DANCE, "梦境交织共舞", ("大黑塔", "瓦尔特"), "共舞角色顺位"),
    (cw.Page.RANGER, "员工候选", ("大黑塔", "瓦尔特"), "阵容角色顺位"),
    (cw.Page.CHOICE, "员工招募书", ("大黑塔", "白露"), "阵容顺位"),
    (cw.Page.CHOICE, "员工聘用书", ("大黑塔", "白露"), "阵容顺位"),
    (cw.Page.CHOICE, "专家邀请函", ("大黑塔", "白露"), "阵容顺位"),
    (cw.Page.CHOICE, "星徽秘典", ("连击星徽", "群攻星徽"), "优先选择大黑塔输出星徽"),
    (cw.Page.CHOICE, "武装箱", ("高周波电锯", "火力风暴潮"), "装备优先级"),
    (cw.Page.CHOICE, "遭遇节点", ("遭遇其一", "遭遇其三"), "优先遭遇其一"),
    (cw.Page.DRAGON_BOND, "双龙吟", ("连击", "治疗"), "优先激活连击"),
    (cw.Page.DRAGON_CLEANSE, "苍龙濯世", ("词缀一", "词缀二"), "最靠前的词条"),
    (cw.Page.SVAROG_MODIFICATION, "斯瓦罗改装", ("安全改装", "收费改装"), "明确免费"),
    (cw.Page.GARDEN, "奇兽花园", ("安全奇兽", "危险奇兽"), "避开风险"),
    (cw.Page.HACK, "骇入效果", ("安全效果", "危险效果"), "避开风险"),
    (cw.Page.CHOICE, "通用弹窗", ("安全卡", "危险卡"), "正向效果得分最高"),
])
def test_event_dialog_trace_includes_candidates_and_branch_ranking(page, title, names, reason):
    policy = herta.HertaAutonomousStrategy()
    first, second = names
    safe = cw.DialogCard(0, first, "降低敌人属性", price=0, supply_item="高周波电锯" if title == "补给阶段" else "")
    risky = cw.DialogCard(1, second, "敌人获得额外伤害", price=3)
    assert policy.decide_dialog(dialog(title, safe, risky, page=page)) == cw.SelectDialogIndicesAction(
        (1,) if title == "武装箱" else (0,),
    )
    info, debug = trace_text(policy)
    assert title in info and first in info and second in info and reason in info
    assert "排序键" not in info and risky.effect_text not in info
    assert "排序键" in debug and risky.effect_text in debug and "风险正则" in debug


def test_treasury_trace_shows_the_claim_candidate():
    policy = herta.HertaAutonomousStrategy()
    point = (960, 984)
    state = dialog("珠珠鱼宝库", page=cw.Page.TREASURY, claim_point=point)
    assert policy.decide_dialog(state) == cw.ClickDialogPointAction(point, "领取珠珠鱼宝库")
    info, debug = trace_text(policy)
    assert "领取按钮 可用" in info and "已确认宝库领取按钮" in info
    assert str(point) in debug


def test_overflow_trace_reports_move_exp_sale_and_protections():
    policy = herta.HertaAutonomousStrategy()
    core = slot("front", 0, "大黑塔", front=True, back=False)
    target = slot("back", 0)
    sale = slot("bench", 0, "虎克", front=True, back=True)
    equipped = slot("bench", 1, "瓦尔特", front=False, back=True, equipment=1)
    final = slot("bench", 2, "花火", front=True, back=True)
    sunday = slot("bench", 3, "星期日", front=True, back=True)
    barred = slot("bench", 4, "桑博", front=True, back=True)
    b = board(core, target, sale, equipped, final, sunday, barred, stage="1-4", capacity=1)
    state = cw.OverflowSnapshot(b.stage, b, blocked_points=frozenset({barred.point}))
    assert policy.decide_overflow(state) == cw.OverflowSellAction(sale)
    info, debug = trace_text(policy)
    assert "空位不足" in info and "出售备战席1 虎克" in info
    assert all(word in debug for word in ("星级或穿戴明细待核实", "主力首张", "星期日", "卡位锁定", "出售排序键="))
    assert "装备保护" not in info

    assert isinstance(policy.decide_overflow(
        replace(state, blocked_points=frozenset({barred.point, sale.point}))), cw.OverflowAbortAction)
    assert "中止腾位" in trace_text(policy)[0]
    vacant = replace(state, board=replace(b, capacity=2))
    assert policy.decide_overflow(vacant) == cw.OverflowSellAction(sale)
    assert isinstance(policy.decide_overflow(replace(
        vacant, blocked_points=frozenset({barred.point, sale.point}))), cw.OverflowMoveAction)
    assert "空位补阵" in trace_text(policy)[0]
    b = replace(b, stage="2-2", level=7, gold=54)
    state = replace(state, stage=b.stage, board=b, experience_cost=4)
    assert policy.decide_overflow(state) == cw.OverflowSellAction(sale)
    blocked = replace(state, blocked_points=frozenset({sale.point, barred.point}))
    assert isinstance(policy.decide_overflow(blocked), cw.OverflowAbortAction)
    due = replace(blocked, stage="2-7", board=replace(b, stage="2-7"))
    assert isinstance(policy.decide_overflow(due), cw.OverflowAbortAction)
    assert shop(due.board, policy=policy, experience_cost=4) == cw.CloseShopAction()
    assert policy.decide_overflow(due) == cw.OverflowBuyExpAction(1, quoted_price=4, budget=4, allow_retry_once=True)
    assert "2-7 按节点升至 8 级" in trace_text(policy)[0]
    assert isinstance(policy.decide_overflow(replace(due, deferred_ops=frozenset({"商店"}))), cw.OverflowAbortAction)
    other_level = replace(due, board=replace(due.board, level=6))
    assert isinstance(policy.decide_overflow(other_level), cw.OverflowAbortAction)
    policy.reset_match()
    assert isinstance(policy.decide_overflow(due), cw.OverflowAbortAction)
    # 同样的满席弹窗在 2-2 可按留金或上一节点战败规则提前升 8。
    assert shop(blocked.board, policy=policy, experience_cost=4) == cw.CloseShopAction()
    assert policy.decide_overflow(blocked) == cw.OverflowBuyExpAction(1, quoted_price=4, budget=4, allow_retry_once=True)
    poor = replace(blocked, board=replace(blocked.board, gold=4))
    assert isinstance(policy.decide_overflow(poor), cw.OverflowAbortAction)
    policy.mark_battle("2-1")
    policy.record_node_result(node_result(None, "挑战结束"))
    assert policy.decide_overflow(poor) == cw.OverflowBuyExpAction(1, quoted_price=4, budget=4, allow_retry_once=True)


# 星徽、聘用书与局内装备记录

def test_combo_emblem_does_not_change_shop_or_sunday():
    b = finalized_board(level=8, stage="2-3", gold=60)
    core = replace(b.slots[0], unit=replace(b.slots[0].unit, equipment=1))
    b = replace(b, slots=(core, *b.slots[1:]))
    sunday = offer("星期日", 2, 0, front=True, back=True)
    tibao = offer("缇宝", 4, 1, front=True, back=True)
    for gear in ((), ((core.point, (cw.COMBO_EMBLEM,)),)):
        assert shop(b, worn_gear=gear) == cw.CloseShopAction()
        assert shop(b, tibao, sunday, worn_gear=gear) == cw.BuyShopOfferAction(tibao)
        assert shop(b, sunday, worn_gear=gear) == cw.BuyShopOfferAction(sunday)


@pytest.mark.parametrize("item", herta.CORE_EMBLEMS)
def test_core_emblems_outrank_both_standard_output_items_even_in_fast_mode(item, policy):
    state = equip_state((item, *herta.CORE_GEAR), ("花火", ()), ("大黑塔", ()), fast_mode=True)
    core = herta._owned(state.board, "大黑塔")[0]
    assert planned_equipment(policy, state) == cw.EquipInventoryItemAction(core, item)
    full = replace(core, unit=replace(core.unit, equipment=3))
    b = replace(state.board, slots=tuple(full if s == core else s for s in state.board.slots))
    worn = ((full.point, (*herta.CORE_GEAR, herta.CORE_GEAR[0])),)
    action = policy.decide_prep(prep(b, inventory_items=(item,), worn_gear=worn,
                                    disassembly_tool_ready=True, fast_mode=True))
    assert action == cw.DisassembleAction(full, tool_point=(1700, 160))


def test_dream_emblem_is_an_ordinary_badge(policy):
    assert herta.CORE_EMBLEMS == (cw.COMBO_EMBLEM, cw.FLEET_EMBLEM, cw.FOLLOW_UP_EMBLEM)
    assert herta._core_supply_needs({"大黑塔": (cw.DREAM_EMBLEM,)}, Counter([cw.DREAM_EMBLEM])) == (3, 0, 0)
    state = equip_state((cw.DREAM_EMBLEM,), ("花火", ()), ("大黑塔", ()))
    assert planned_equipment(policy, state) == cw.EquipInventoryItemAction(
        herta._owned(state.board, "花火")[0], cw.DREAM_EMBLEM)


def test_emblem_book_prefers_combo_then_fleet_then_follow_up_and_takes_other_badges_before_leaving(policy):
    cards = tuple(cw.DialogCard(i, title) for i, title in enumerate(("群攻星徽", cw.DREAM_EMBLEM, *reversed(herta.CORE_EMBLEMS))))
    state = dialog("星徽秘典", *cards, can_skip=True)
    for stock, index in ((cards, 4), (cards[:4], 3), (cards[:3], 2)):
        assert policy.decide_dialog(replace(state, cards=stock)) == cw.SelectDialogIndicesAction((index,))
    assert policy.decide_dialog(replace(state, cards=cards[:2])) == cw.SelectDialogIndicesAction((0,))
    assert policy.decide_dialog(replace(state, cards=cards[:1], can_skip=False)) == cw.SelectDialogIndicesAction((0,))


def test_follow_up_emblem_shares_blue_diamond_and_reserves_skates():
    policy = herta.HertaAutonomousStrategy()
    parts = (cw.BLUE_DIAMOND, "轮滑鞋")
    craft = cw.CraftEquipmentAction(parts, cw.FOLLOW_UP_EMBLEM)
    assert planned_equipment(policy, equip_state(parts, ("大黑塔", ()))) == cw.SkipEquipAction()
    assert planned_equipment(policy, equip_state((*parts, cw.BLUE_DIAMOND), ("大黑塔", ()))) == craft
    worn = ("大黑塔", (cw.COMBO_EMBLEM, cw.FLEET_EMBLEM))
    assert planned_equipment(policy, equip_state(parts, worn)) == craft
    assert planned_equipment(policy, equip_state((cw.RED_DIAMOND,), worn, reforge_charges=1)) == (
        cw.ReforgeItemAction(cw.RED_DIAMOND))
    assert planned_equipment(policy, equip_state((*parts, "和平手枪"), worn, ("刻律德菈", ()),
                                                    unavailable_actions=frozenset({craft.key}))) == cw.SkipEquipAction()
    assert planned_equipment(policy, equip_state((cw.RED_DIAMOND,), ("大黑塔", herta.CORE_EMBLEMS),
                                                    reforge_charges=1)) == cw.SkipEquipAction()


@pytest.mark.parametrize("title", ("补给阶段", *herta.SIMPLE_ITEM_CHOICES))
def test_emblem_material_priority_follows_available_diamonds(title):
    policy = herta.HertaAutonomousStrategy()
    items = ("轮滑鞋", "折叠小刀", "光能电池")
    cards = tuple(cw.DialogCard(i, "白露", supply_item=n) if title == "补给阶段" else cw.DialogCard(i, n)
                  for i, n in enumerate(items))
    stock = ("高周波电锯",) * 3 + (cw.BLUE_DIAMOND, cw.BLUE_DIAMOND, cw.RED_DIAMOND, "折叠小刀")
    state = dialog(title, *cards, inventory_items=stock)
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((1,))
    stock += ("永动机",)
    assert policy.decide_dialog(replace(state, inventory_items=stock)) == cw.SelectDialogIndicesAction((1,))
    assert policy.decide_dialog(replace(state, inventory_items=stock + ("折叠小刀",))) == cw.SelectDialogIndicesAction((0,))
    assert policy.decide_dialog(replace(state, inventory_items=stock + ("折叠小刀", "轮滑鞋"))) == (
        cw.SelectDialogIndicesAction((0,)))
    assert policy.decide_dialog(replace(state, inventory_items=("永动机", cw.COMBO_EMBLEM, cw.FLEET_EMBLEM,
                                                              cw.BLUE_DIAMOND))) == cw.SelectDialogIndicesAction((0,))


def test_supply_emblem_shortage_beats_recruits_on_a_dual_reward():
    state = dialog("补给阶段", cw.DialogCard(0, "千冶·刃"), cw.DialogCard(1, "白露", supply_item="光能电池"),
                   cw.DialogCard(2, "花火", supply_item="轮滑鞋、生命之花"),
                   cw.DialogCard(3, "知更鸟", supply_item="生命之花"),
                   board=board(), refresh_available=True,
                   inventory_items=("永动机", cw.COMBO_EMBLEM, cw.FLEET_EMBLEM, "碎星斩舰刀", cw.BLUE_DIAMOND))
    policy = herta.HertaAutonomousStrategy()
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((2,))
    assert policy.decide_dialog(replace(state, cards=state.cards[2:])) == cw.SelectDialogIndicesAction((2,))
    assert policy.decide_dialog(replace(state, cards=state.cards[:2])) == cw.RefreshDialogAction()


def test_emblem_reward_only_uses_confirmed_reforge_charges_in_this_match():
    policy = herta.HertaAutonomousStrategy()
    state = dialog("简易武装箱", cw.DialogCard(0, "生命之花"), cw.DialogCard(1, "轮滑鞋"),
                   inventory_items=("永动机", cw.COMBO_EMBLEM, cw.FLEET_EMBLEM, cw.RED_DIAMOND, "高周波电锯"))
    planned_equipment(policy, equip_state((cw.RED_DIAMOND,), ("大黑塔", ()), reforge_charges=1))
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((1,))
    policy.reset_match()
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((0,))


def test_four_cost_recruitment_snapshot_passes_confirmed_combo_to_policy():
    task = CurrencyWars()
    task.autonomous_strategy = herta.HertaAutonomousStrategy()
    core = slot("front", 0, "大黑塔", front=True, back=False, equipment=1)
    task.last_board = board(core, slot("bench", 0, "寒鸦", front=False, back=True))
    task.autonomous_worn_gear[(core.point, core.unit.name, core.unit.stars)] = (cw.COMBO_EMBLEM,)
    frame = ui.Frame(Image.new("RGB", (1920, 1080)), (
        ui.Label("4费聘用书", (1024, 61)), ui.Label("请选择1个", (1024, 99)),
        ui.Label("缇宝", (530, 382)), ui.Label("寒鸦", (840, 382))))
    state = task._autonomous_dialog_snapshot(frame)
    assert state.worn_gear and state.title == "4费聘用书"
    assert task.autonomous_strategy.decide_dialog(state) == cw.SelectDialogIndicesAction((0,))
    assert task.autonomous_strategy.decide_dialog(replace(state, worn_gear=())) == cw.SelectDialogIndicesAction((0,))


def test_four_cost_recruitment_prioritizes_missing_then_upgrades_then_fallback():
    policy = herta.HertaAutonomousStrategy()
    names = ("缇宝", "风堇", "寒鸦", "昔涟", "千冶·刃")
    cards = tuple(cw.DialogCard(i, n) for i, n in enumerate(names))
    members = tuple(slot("bench", i, n, front=False, back=True) for i, n in enumerate(names))
    for i in (4, 2, 0):
        state = dialog("4费聘用书", *cards, board=board(*members[i + 1:]))
        assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((i,))
    state = dialog("4费聘用书", *cards, board=board(*members))
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((4,))
    full = tuple(replace(s, unit=replace(s.unit, stars=2)) for s in members[1:])
    for capacity, expected in ((9, 1), (10, 0)):
        b = board(members[0], *full, capacity=capacity)
        assert policy.decide_dialog(replace(state, board=b)) == cw.SelectDialogIndicesAction((expected,))


@pytest.mark.parametrize(("charges", "deferred", "allowed"), [(None, False, True), (None, True, False), (0, False, False)])
def test_herta_icon_only_requires_one_authorized_use(policy, charges, deferred, allowed):
    cell = cw.InventoryCell((1810, 270), True, cw.RED_DIAMOND)
    state = equip_state((cw.RED_DIAMOND,), ("大黑塔", ()), reforge_charges=charges,
                        inventory_cells=(cell,), furnace=(1600, 110), reforge_deferred=deferred)
    action = policy.decide_inventory_equip(state)
    if allowed:
        assert action == cw.ReforgeItemAction(cw.RED_DIAMOND, source_cell=cell.point,
                                               furnace=state.furnace, allow_icon_only=True)
    else:
        assert action == cw.SkipEquipAction()
    assert herta._select_cells(state, cw.ReforgeItemAction(cw.RED_DIAMOND, min_charges=2)) == cw.SkipEquipAction()


def test_emblem_recipe_order_and_diamond_reversal(policy):
    state = equip_state((cw.BLUE_DIAMOND, cw.RED_DIAMOND, "折叠小刀", "折叠小刀", "幸运星"),
                        ("大黑塔", ()), reforge_charges=1)
    assert planned_equipment(policy, state) == cw.CraftEquipmentAction(
        (cw.BLUE_DIAMOND, "折叠小刀"), cw.COMBO_EMBLEM,
    )
    red = replace(state, inventory=(cw.RED_DIAMOND,))
    assert planned_equipment(policy, red) == cw.ReforgeItemAction(cw.RED_DIAMOND)
    blue = equip_state((cw.BLUE_DIAMOND,), ("大黑塔", (cw.COMBO_EMBLEM,)), reforge_charges=1)
    assert planned_equipment(policy, blue) == cw.ReforgeItemAction(cw.BLUE_DIAMOND)
    done = equip_state((cw.BLUE_DIAMOND, cw.RED_DIAMOND), ("大黑塔", (cw.COMBO_EMBLEM, cw.FLEET_EMBLEM)),
                       reforge_charges=1)
    assert planned_equipment(policy, done) == cw.SkipEquipAction()


@pytest.mark.parametrize("name", (*herta.CORE_EMBLEMS, cw.SUMMON_EMBLEM, "仙舟星徽"))
def test_s2_emblem_atlas_recognizes_inventory_and_worn_icon(name):
    image = Image.new("RGB", (1920, 1080))
    _, detail_icon, bag_icon = ui.equipment_art()[name]
    for (x, y), icon in (((1844, 248), bag_icon), ((1646, 817), detail_icon)):
        image.paste(Image.fromarray(cv2.resize(icon, (48, 48))), (x - 24, y - 24))
    frame = ui.Frame(image, ())
    assert frame.equipment_icon(1844, 248) == name
    assert frame.equipped_names() == (name,)


def test_shared_loadouts_follow_the_active_strategy_for_core_emblems():
    task = runtime.StrategyRunner()
    wearer = slot("front", 0, "青雀", front=True, back=False, equipment=1)
    b = board(wearer)
    task.autonomous_strategy = herta.HertaAutonomousStrategy()
    assert task._autonomous_loadouts(b, inventory=herta.CORE_EMBLEMS[1:]) == ((), ())
    assert task._autonomous_loadouts(b, inventory=(cw.COMBO_EMBLEM,)) == ((), (wearer,))
    assert task._autonomous_loadouts(b, inventory=("群攻星徽",)) == ((), (wearer,))

    task.autonomous_strategy = SimpleNamespace(
        should_read_equipment=lambda s, inventory: s == wearer and cw.COMBO_EMBLEM in inventory,
    )
    assert task._autonomous_loadouts(b, inventory=(cw.COMBO_EMBLEM,)) == ((), (wearer,))
    assert task._autonomous_loadouts(b, inventory=("群攻星徽",)) == ((), ())
    task._observe_autonomous_inventory(b.stage, (cw.COMBO_EMBLEM,), ())
    task._reset_supply()


def test_extra_supply_icons_are_specific_to_the_herta_runner():
    frame = SimpleNamespace(supply_cards=lambda layout, *, detailed, equipment_icons=(): (layout, detailed, equipment_icons))
    layout = (605, 960, 1315)
    assert runtime.StrategyRunner._autonomous_supply_cards(frame, layout) == (layout, True, ())
    assert CurrencyWars._autonomous_supply_cards(frame, layout) == (
        layout, True, ("折叠小刀", "幸运星", "光能电池", "轮滑鞋", "生命之花", "红钻", "蓝钻"))


def test_herta_equipment_history_is_private_to_each_match():
    task = SimCurrencyWars("normal")
    other = SimCurrencyWars("normal")
    policy = task.autonomous_strategy
    # 公共出售回执只传可转交实物。
    policy.record_sale("赛飞儿", "瓦尔特", ("追逐星辰",))
    policy.record_sale("瓦尔特", "千冶·刃", ("追逐星辰",))
    assert policy.inherited_gear == {"千冶·刃": ["追逐星辰", "追逐星辰"]}
    policy.record_equipped("千冶·刃", "追逐星辰")
    assert policy.inherited_gear == {"千冶·刃": ["追逐星辰"]}
    policy.record_reforge("以太钻头")
    policy.observe_inventory(("轮滑鞋",), ())
    task.supply_pick = cw.DialogCard(605, supply_item="幸运星")
    other_policy = other.autonomous_strategy
    assert not other_policy.inherited_gear and not other_policy.basic_acquired and not other_policy.basic_spent
    assert other.supply_pick is None
    policy.record_equipment_reward((task.supply_pick.supply_item,))
    task._reset_supply()
    assert policy.basic_acquired == {"以太钻头": 1, "轮滑鞋": 1, "幸运星": 1}
    assert task.supply_pick is None
    task.supply_pick = cw.DialogCard(960, supply_item="光能电池")
    task._reset_match_state()
    assert not policy.inherited_gear and not policy.basic_acquired and not policy.basic_spent
    assert task.supply_pick is None


def test_other_badges_retry_non_sustain_with_free_gear_after_conflict(policy):
    state = equip_state(("群攻星徽",), ("大黑塔", ()), ("白露", ()), ("花火", ("星航履", "很硬的甲")),
                        ("青雀", ()), ("星期日", ()))
    qingque = herta._owned(state.board, "青雀")[0]
    sunday = herta._owned(state.board, "星期日")[0]
    first = cw.EquipInventoryItemAction(qingque, "群攻星徽")
    second = cw.EquipInventoryItemAction(sunday, "群攻星徽")
    assert planned_equipment(policy, state) in (first, second)
    assert planned_equipment(policy, replace(state, unavailable_actions=frozenset({first.key}))) == second
    assert planned_equipment(policy, replace(state, unavailable_actions=frozenset({first.key, second.key}))) == cw.SkipEquipAction()


# 投资界面重读与刷新确认

def _investment_screen(task, title, titles, groups, counts, *, selected=False):
    frame = task.screen(cw.Page.CHOICE, choice=title)
    frame.find = lambda *args, **kwargs: None  # 模拟没有离开或跳过按钮的投资弹层。
    frame.same_control = lambda point, previous, old_point: point == old_point
    frame.investment_groups = groups
    frame.uncollected_investment_columns = frozenset()
    frame.investment_card_point = lambda i: (460 + i * 500, 490)
    frame.investment_card_title = lambda i: ui.Label(titles[i], frame.investment_card_point(i)) if titles[i] else None
    frame.investment_card_texts = lambda i: ()
    frame.investment_titles = lambda: titles
    frame.investment_refresh_points = tuple((390 + group[0] * 500, 850) for group in groups)
    frame.investment_refresh_count = lambda point: counts[frame.investment_refresh_points.index(point)]
    frame.environment_refresh_remaining = counts[0]
    frame.investment_confirm = lambda *, enabled_only: ui.Label("确认", (960, 984)) if selected else None
    frame.choice_confirm = lambda: None
    return frame


def _replay_opening_environment(monkeypatch, task, readings):
    screenshots = iter(readings)
    events = []
    now = 0.0

    def observe(*, until=None):
        reading = next(screenshots)
        if reading is None:
            return task.screen(cw.Page.BOARD)
        titles, quota, selected = reading
        return _investment_screen(task, "投资环境", titles, ((0,), (1,), (2,)), (quota,), selected=selected)

    def tap(frame, point, *, before_click=None, mark_sent=None, **kwargs):
        assert frame is task.frame
        if mark_sent is not None:
            mark_sent()
        if before_click is not None:
            before_click()
        events.append(point)

    def sleep(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    monkeypatch.setattr(runtime, "input_wait_limit", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(task, "_action", runtime.StrategyRunner._action.__get__(task))
    monkeypatch.setattr(task, "_observe", observe)
    monkeypatch.setattr(task, "_tap", tap)
    return observe(), events


@pytest.fixture
def opening_environment_with_high_card(monkeypatch):
    task = SimCurrencyWars("normal")
    strategy = sys.modules[type(task.autonomous_strategy).__module__]
    monkeypatch.setitem(strategy.HERTA_ENVIRONMENT_SCORES, "长线利好", 5)
    return task


@pytest.mark.parametrize("extra_misses", (0, 3))
def test_opening_environment_rereads_whole_frames_before_scoring(
    monkeypatch, decision_logs, opening_environment_with_high_card, extra_misses,
):
    task = opening_environment_with_high_card
    complete = ("战力提升", "光环采购", "长线利好")
    missing_middle = (("战力提升", None, "长线利好"), 1, False)
    frame, events = _replay_opening_environment(monkeypatch, task, (
        (("战力提升", "光环采购", None), 1, False),
        *((missing_middle,) * (1 + extra_misses)),
        (complete, 1, False),
        (complete, 1, False),
        (complete, 1, True),
        None,
    ))
    assert task._play_step(frame).page == cw.Page.BOARD
    assert events == [(1460, 490), (960, 984)]
    info = "\n".join(decision_logs.info)
    assert "首读：左=战力提升，中=光环采购，右=未识别；剩余刷新=1" in info
    assert "整屏重读 1/5：右栏未识别" in info
    assert "重读 1/5 结果：左=战力提升，中=未识别，右=长线利好" in info
    assert "整屏重读 2/5：中栏未识别" in info
    assert info.index(f"重读 {2 + extra_misses}/5 结果") < info.index("单卡评分")
    assert "免费重选投资环境" not in info


@pytest.mark.parametrize("missing_quota", (False, True))
def test_opening_environment_refresh_review_shares_rereads_and_stops_at_five(monkeypatch, decision_logs, missing_quota):
    task = SimCurrencyWars("normal")
    missing = ("战争边疆", "深井角斗场", None)
    complete = ("战争边疆", "深井角斗场", "黄金时代")
    review = (complete, None, False) if missing_quota else (missing, 1, False)
    refreshed = (("二手市场", "深井角斗场", "黄金时代"), 0, False)
    unread = "剩余刷新次数" if missing_quota else "右栏"
    frame, events = _replay_opening_environment(monkeypatch, task, (
        *(((missing, 1, False),) * 4),
        (complete, 1, False),
        review,
        review,
        *(((complete, 1, False), (complete, None, True), None) if missing_quota else
          (review, refreshed, refreshed, refreshed, (refreshed[0], 0, True), None)),
    ))
    if missing_quota:
        assert task._play_step(frame).page == cw.Page.BOARD
        assert events == [(960, 490), (960, 984)]
        assert any("跳过本节点刷新" in line for line in decision_logs.info)
    else:
        assert task._play_step(frame).page == cw.Page.BOARD
        assert events == [ui.ENVIRONMENT_REFRESH, (460, 490), (960, 984)]
    info = "\n".join(decision_logs.info)
    assert "刷新前复核：左=战争边疆，中=深井角斗场" in info
    assert info.count("整屏重读 ") == 5
    assert f"整屏重读 5/5：{unread}未识别" in info
    assert "重读 5/5 结果" in info


def test_opening_environment_without_unlocked_refresh_continues_after_five_reads(monkeypatch, decision_logs):
    task = SimCurrencyWars("normal")
    titles = ("深井角斗场", "黄金时代", "战争边疆")
    frame, events = _replay_opening_environment(monkeypatch, task, (
        *((titles, None, False),) * 7,
        (titles, None, True),
        None,
    ))
    assert task._play_step(frame).page == cw.Page.BOARD
    assert events == [(460, 490), (960, 984)]
    assert sum("投资环境整屏重读 " in line for line in decision_logs.info) == 5


def test_opening_environment_rechecks_changed_cards_after_skipping_refresh(monkeypatch, decision_logs):
    task = SimCurrencyWars("normal")
    before = ("深井角斗场", "黄金时代", "战争边疆")
    after = ("战争边疆", "深井角斗场", "黄金时代")
    frame, events = _replay_opening_environment(monkeypatch, task, (
        *((before, None, False),) * 6,
        (after, 1, False),
        (after, 1, False),
        (after, None, True),
        None,
    ))
    assert task._play_step(frame).page == cw.Page.BOARD
    assert events == [(960, 490), (960, 984)]
    assert any("牌面已变化，按新牌面重新评分" in line for line in decision_logs.info)


@pytest.mark.parametrize("missing_quota", (False, True))
def test_opening_environment_confirmation_rereads_without_selecting_twice(
    monkeypatch, decision_logs, opening_environment_with_high_card, missing_quota,
):
    task = opening_environment_with_high_card
    complete = ("战力提升", "光环采购", "长线利好")
    review = (complete, None, True) if missing_quota else (("战力提升", None, "长线利好"), 1, True)
    unread = "剩余刷新次数" if missing_quota else "中栏"
    frame, events = _replay_opening_environment(monkeypatch, task, (
        (complete, 1, False),
        (complete, 1, False),
        review,
        (complete, 1, True),
        (complete, 1, True),
        None,
    ))
    assert task._play_step(frame).page == cw.Page.BOARD
    assert events == [(1460, 490), (960, 984)]
    info = "\n".join(decision_logs.info)
    assert f"整屏重读 1/5：{unread}未识别" in info


def test_opening_environment_replans_before_click_when_complete_titles_change(
    monkeypatch, decision_logs, opening_environment_with_high_card,
):
    task = opening_environment_with_high_card
    low = ("战争边疆", "深井角斗场", "黄金时代")
    high = ("战争边疆", "深井角斗场", "长线利好")
    frame, events = _replay_opening_environment(monkeypatch, task, (
        (low, 1, False),
        (high, 1, False),
        (high, 1, False),
        (high, 1, True),
        None,
    ))
    assert task._play_step(frame).page == cw.Page.BOARD
    assert events == [(1460, 490), (960, 984)]
    info = "\n".join(decision_logs.info)
    assert "牌面已变化，按新牌面重新评分" in info
    assert "整屏重读" not in info


@pytest.mark.parametrize(("initial_quota", "extra_misses"), ((None, 0), (None, 4), (0, 0)))
def test_opening_environment_refreshes_after_quota_is_read(monkeypatch, decision_logs, initial_quota, extra_misses):
    task = SimCurrencyWars("normal")
    low = ("深井角斗场", "黄金时代", "战争边疆")
    refreshed = ("三星佩佩", "深井角斗场", "战争边疆")
    frame, events = _replay_opening_environment(monkeypatch, task, (
        (low, initial_quota, False),
        *((low, initial_quota, False),) * extra_misses,
        (low, 1, False),
        (low, 1, False),
        (refreshed, 0, False),
        (refreshed, 0, False),
        (refreshed, 0, False),
        (refreshed, 0, True),
        None,
    ))
    assert task._play_step(frame).page == cw.Page.BOARD
    assert events == [ui.ENVIRONMENT_REFRESH, (460, 490), (960, 984)]
    info = "\n".join(decision_logs.info)
    if initial_quota is None:
        assert "整屏重读 1/5：剩余刷新次数未识别" in info
        assert info.count("投资环境整屏重读 ") == 1 + extra_misses
        assert info.index(f"重读 {1 + extra_misses}/5 结果") < info.index("单卡评分")
    else:
        assert "剩余刷新次数已变化（0 → 1），重新决策" in info
        assert "整屏重读" not in info
    assert "免费刷新组 (0, 1, 2)，次数 1 → 0" in info


def test_opening_environment_selects_when_refresh_review_reads_zero(monkeypatch, decision_logs):
    task = SimCurrencyWars("normal")
    low = ("深井角斗场", "黄金时代", "战争边疆")
    frame, events = _replay_opening_environment(monkeypatch, task, (
        (low, 1, False),
        (low, 0, False),
        (low, 0, False),
        (low, 0, True),
        None,
    ))
    assert task._play_step(frame).page == cw.Page.BOARD
    assert events == [(460, 490), (960, 984)]
    info = "\n".join(decision_logs.info)
    assert "剩余刷新次数已变化（1 → 0），重新决策" in info
    assert "整屏重读" not in info


@pytest.mark.parametrize("count", (1, 2))
def test_driver_environment_rerolls_once_then_selects_even_when_more_charges_remain(monkeypatch, count):
    task = SimCurrencyWars("normal")
    groups = ((0,), (1,), (2,))
    title = "投资环境"
    low = ("战争边疆", "深井角斗场", "黄金时代")
    newer = ("三星佩佩", "深井角斗场", "战争边疆")
    frame = _investment_screen(task, title, low, groups, (count,))
    events = []

    def tap(f, point, *, before_click=None, **kwargs):
        events.append(point)
        if before_click:
            before_click()
        if point == ui.ENVIRONMENT_REFRESH:
            _investment_screen(task, title, newer, groups, (count - 1,))
        elif point == (460, 490):
            _investment_screen(task, title, newer, groups, (count - 1,), selected=True)
        else:
            assert point == (960, 984)
            task.screen(cw.Page.BOARD)

    monkeypatch.setattr(task, "_tap", tap)
    monkeypatch.setattr(task, "_observe", lambda: task.frame)
    assert task._play_step(frame).page == cw.Page.BOARD
    assert events == [ui.ENVIRONMENT_REFRESH, (460, 490), (960, 984)]
    assert (frame.stage, "投资环境免费重选") in task.deferred_operations


@pytest.mark.parametrize("title", ui.INVESTMENT_CHOICES)
@pytest.mark.parametrize(("scenario", "expected_reads", "expected_groups"), (
    ("complete", 0, [(1, 2)]),
    ("fifth-read", 5, [(1, 2)]),
    ("partial", 5, [(0,)]),
    ("quota", 1, [(1, 2)]),
    ("empty", 5, [(0,)]),
    ("advanced", 1, []),
    ("unknown", 2, [(1, 2)]),
))
def test_investment_strategy_reviews_whole_frames_before_scoring(
    monkeypatch, decision_logs, title, scenario, expected_reads, expected_groups,
):
    task = SimCurrencyWars("normal")
    names = ("本金充裕+", "全员晋升", "天降救兵")
    groups = ((0,), (1, 2))
    for name, score in zip(names, (3, 2, 2)):
        monkeypatch.setitem(herta.HERTA_INVESTMENT_SCORES, name, score)
    reads = []
    selections = []

    def screen(index):
        current = names
        if scenario == "advanced" and index:
            return task.screen(cw.Page.BOARD)
        if scenario == "unknown" and index == 1:
            return task.screen(cw.Page.UNKNOWN)
        if scenario == "empty":
            current = (None, names[1], None)
        elif scenario in ("partial", "advanced") or scenario == "fifth-read" and index < 5:
            # 相邻帧分别缺中、右栏，不能拼出一组完整的高分卡。
            current = (names[0], None, names[2]) if index % 2 else (*names[:2], None)
        counts = (0, None) if scenario in ("quota", "unknown") and not index else (0, 0)
        return _investment_screen(task, title, current, groups, counts)

    def observe(*, until):
        reads.append(until)
        assert len(reads) <= 5
        return screen(len(reads))

    def submit(frame, state, action):
        assert frame is task.frame
        selections.append(action.indices)
        return task.screen(cw.Page.BOARD)

    monkeypatch.setattr(task, "_observe", observe)
    monkeypatch.setattr(task, "_submit_autonomous_investment", submit)
    assert task._play_step(screen(0)).page == cw.Page.BOARD
    assert len(reads) == expected_reads and len(set(reads)) <= 1
    assert selections == expected_groups
    assert sum("投资策略整屏重读 " in line for line in decision_logs.info) == expected_reads


@pytest.mark.parametrize("title", ("投资环境", "投资策略"))
@pytest.mark.parametrize("budget", (15, 90))
def test_investment_initial_review_has_a_single_sixty_second_deadline(monkeypatch, title, budget):
    task = SimCurrencyWars("normal")
    now = [100.0]
    task.deadline = now[0] + budget
    frame = _investment_screen(task, title, (None, None, None), ((0,), (1,), (2,)), (0, 0, 0))
    reads = []

    def observe(*, until):
        reads.append(until)
        assert until == 100 + min(60, budget)
        if now[0] + 25 >= until:
            now[0] = until
            task._check_budget()
            raise runtime.CurrencyWarsReadTimeout("识别超时")
        now[0] += 25
        return frame

    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(runtime.io, "time", runtime.time)
    monkeypatch.setattr(task, "_observe", observe)
    def submit(f, state, action, **kwargs):
        assert action == cw.SelectDialogIndicesAction((0,))
        return task.screen(cw.Page.BOARD)

    monkeypatch.setattr(task, "_submit_autonomous_investment", submit)
    if budget == 15:
        with pytest.raises(runtime.io.CurrencyWarsBudgetExceeded):
            task._play_step(frame)
    else:
        assert task._play_step(frame).page == cw.Page.BOARD
    assert len(reads) == (1 if budget == 15 else 3)
    assert now[0] == 100 + min(60, budget)


@pytest.mark.parametrize("title", ("请选择投资策略", "投资环境"))
@pytest.mark.parametrize("timeout", (False, True))
def test_investment_refresh_checks_slow_receipts_for_sixty_seconds(monkeypatch, decision_logs, timeout, title):
    task = SimCurrencyWars("normal")
    groups = ((0,), (1,), (2,))
    environment = title == "投资环境"
    names = ("深井角斗场", "黄金时代", "战争边疆") if environment else ("延迟收益", "星级压制", "星变")
    updated = (names[0], "长线利好" if environment else "人海战术", names[2])
    clicks = []
    now = 0.0

    def sleep(seconds):
        nonlocal now
        now += seconds

    def observe(*, until=None):
        if not clicks:
            sleep(2)
            frame = _investment_screen(task, title, names, groups, (1, 1, 1))
        else:
            assert until == clicks[0][1] + 60
            if now + 12 >= until:
                sleep(until - now)
                raise runtime.CurrencyWarsReadTimeout("到达复核时限")
            sleep(12)
            elapsed = now - clicks[0][1]
            right = updated[2]
            if timeout or elapsed < 25:
                right = None if environment else "其他卡"
            quota = int(elapsed < 13)
            frame = _investment_screen(task, title, (*updated[:2], right), groups,
                                       (quota if environment else 1, quota, 1))
        frame.same_control = lambda point, previous, old_point: point == old_point
        return frame

    def tap(frame, point, *, mark_sent, before_click, **kwargs):
        clicks.append((point, now))
        mark_sent()
        before_click()
        sleep(0.5)

    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    monkeypatch.setattr(runtime, "input_wait_limit", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(task, "_action", runtime.StrategyRunner._action.__get__(task))
    monkeypatch.setattr(task, "_observe", observe)
    monkeypatch.setattr(task, "_tap", tap)
    frame = observe()
    state = cw.DialogSnapshot(frame.page, title, frame.stage, groups=groups, refreshable_groups=groups)
    action = cw.RefreshDialogAction(((1,), (2,)))
    if timeout:
        result = task._refresh_autonomous_investment(frame, state, action)
        assert result is task.frame and result is not frame
        assert now == clicks[0][1] + 60
        assert (frame.stage, "投资环境免费重选" if environment else "投资刷新(1,)") in task.deferred_operations
        assert any("按当前牌面重新决策" in line for line in decision_logs.warning)
        assert not any("免费刷新组" in line for line in decision_logs.info)
    else:
        result = task._refresh_autonomous_investment(frame, state, action)
        assert result.investment_titles() == updated
        if not environment:
            assert any("稳定 1/2" in line for line in decision_logs.info)
            assert any("稳定 2/2" in line for line in decision_logs.info)
    assert clicks == [(ui.ENVIRONMENT_REFRESH if environment else frame.investment_refresh_points[1], 4)]
    if environment:
        return
    info = "\n".join(decision_logs.info)
    assert "中栏=星级压制" in info and "目标=中栏" in info
    assert "中栏余次未核对" in info and "未刷新右栏变化（星变 → 其他卡）" in info


def test_investment_refresh_accepts_two_corrected_titles_then_scores_the_same_card(monkeypatch):
    task = SimCurrencyWars("normal")
    task.board = replace(task.board, stage="2-2")
    title = "请选择投资策略"

    def screen(right, quota):
        f = ui.Frame(Image.new("RGB", (1920, 1080)), (
            ui.Label(title, (960, 100)), ui.Label("延迟收益", (460, 490)),
            ui.Label("固定理财+", (960, 490)), ui.Label(right, (1460, 490)),
        ))
        f.__dict__.update(page=cw.Page.CHOICE, stage=task.board.stage, uncollected_investment_columns=frozenset())
        f.investment_refresh_count = lambda point: quota if point == f.investment_refresh_points[2] else 0
        f.investment_confirm = lambda **_: None
        return f

    def click(frame, available, changed, message, *, before_click, attempts, **kwargs):
        assert attempts == 1 and available(frame) == frame.investment_refresh_points[2]
        before_click()
        assert not changed(screen("李生素数", 0))
        confirmed = screen("李生素数", 0)
        assert changed(confirmed)
        return confirmed

    monkeypatch.setattr(task, "_click_to", click)
    before = screen("星变", 1)
    state = task._autonomous_dialog_snapshot(before)
    fresh = task._refresh_autonomous_investment(before, state, cw.RefreshDialogAction(((2,),)))
    assert fresh.investment_titles() == ("延迟收益", "固定理财+", "孪生素数")
    after = task._autonomous_dialog_snapshot(fresh)
    assert after.cards[2].title == "孪生素数"
    assert task.autonomous_strategy.decide_dialog(after) == cw.SelectDialogIndicesAction((2,))


def test_investment_refresh_rejects_a_stable_non_catalog_title_after_quota_drops(monkeypatch):
    task = SimCurrencyWars("normal")
    title = "投资策略"
    groups = ((0,), (1,), (2,))

    def screen(right, quota):
        return _investment_screen(task, title, ("本金充裕+", "固定理财+", right), groups, (0, 0, quota))

    def click(frame, available, changed, message, *, before_click, attempts, **kwargs):
        assert attempts == 1 and available(frame) == frame.investment_refresh_points[2]
        before_click()
        for name in ("李生素", "李生素", "孪生素数"):
            assert not changed(screen(name, 0))
        confirmed = screen("孪生素数", 0)
        assert changed(confirmed)
        return confirmed

    monkeypatch.setattr(task, "_click_to", click)
    frame = screen("星变", 1)
    state = cw.DialogSnapshot(frame.page, title, frame.stage, groups=groups, refreshable_groups=((2,),))
    fresh = task._refresh_autonomous_investment(frame, state, cw.RefreshDialogAction(((2,),)))
    assert fresh.investment_titles()[2] == "孪生素数"


def test_driver_investment_refresh_replans_after_each_stable_group_and_preserves_new_best(monkeypatch):
    task = SimCurrencyWars("normal")
    title = "请选择投资策略"
    groups = ((0,), (1, 2))
    names = ("本金充裕+", "全员晋升", "天降救兵")
    scores = {"本金充裕+": 3, "全员晋升": -1, "天降救兵": 1, "特战资金": 4, "超光速提拔": 0}
    for name, score in scores.items():
        monkeypatch.setitem(herta.HERTA_INVESTMENT_SCORES, name, score)
    frame = _investment_screen(task, title, names, groups, (2, 2))
    events = []
    unstable = []

    def tap(f, point, *, before_click=None, **kwargs):
        events.append(point)
        if before_click:
            before_click()
        before = f.investment_titles()
        if point == f.investment_refresh_points[1]:
            unstable.append(_investment_screen(task, title, (before[0], "特战资金", None), groups, (2, 1)))
            _investment_screen(task, title, (before[0], "特战资金", before[2]), groups, (2, 1))
        elif point == f.investment_refresh_points[0]:
            left = f.investment_refresh_count(point) - 1
            _investment_screen(task, title, ("超光速提拔", *before[1:]), groups, (left, 1))
        elif point == (960, 490):
            _investment_screen(task, title, before, groups, (0, 1), selected=True)
        else:
            assert point == (960, 984)
            task.screen(cw.Page.BOARD)

    def action(f, locate, send, after, message, **kwargs):
        target = locate(f)
        assert target is not None
        send(f, *target, mark_sent=lambda: None)
        for intermediate in unstable:
            assert not after(intermediate)
        unstable.clear()
        result = after(task.frame)
        if "刷新扣次" in message:
            assert not result
            assert after(task.frame)
        else:
            assert result or after(task.frame)
        return task.frame

    monkeypatch.setattr(task, "_tap", tap)
    monkeypatch.setattr(task, "_action", action)
    monkeypatch.setattr(task, "_observe", lambda: task.frame)
    assert task._play_step(frame).page == cw.Page.BOARD
    assert events == [frame.investment_refresh_points[1], frame.investment_refresh_points[0],
                      frame.investment_refresh_points[0], (960, 490), (960, 984)]


def test_investment_uncertain_receipt_locks_only_its_group_and_uses_the_latest_cards(monkeypatch):
    task = SimCurrencyWars("normal")
    title = "投资策略"
    groups = ((0,), (1,), (2,))
    names = ("天降救兵", "全员晋升", "星变")
    for name, score in zip(names, (3, -1, 1)):
        monkeypatch.setitem(herta.HERTA_INVESTMENT_SCORES, name, score)
    monkeypatch.setitem(herta.HERTA_INVESTMENT_SCORES, "本金充裕+", 5)
    first = _investment_screen(task, title, names, groups, (0, 1, 1))
    _, middle, right = first.investment_refresh_points
    events = []

    def tap(f, point, *, before_click, **kwargs):
        assert f is task.frame
        before_click()
        events.append(point)
        if point == middle:
            _investment_screen(task, title, (names[0], None, names[2]), groups, (0, 1, 1))
        elif point == right:
            _investment_screen(task, title, (names[0], None, "本金充裕+"), groups, (0, 1, 0))
        elif point == (1460, 490):
            _investment_screen(task, title, f.investment_titles(), groups, (0, 1, 0), selected=True)
        else:
            assert point == (960, 984)
            task.screen(cw.Page.BOARD)

    def action(f, locate, send, after, message, **kwargs):
        if events:
            return SimCurrencyWars._action(task, f, locate, send, after, message, **kwargs)
        send(f, *locate(f), mark_sent=lambda: None)
        assert not after(task.frame)
        _investment_screen(task, title, (names[0], None, None), groups, (0, 1, 1))
        assert not after(task.frame)
        raise runtime.CurrencyWarsReceiptTimeout(message)

    monkeypatch.setattr(task, "_observe", lambda: task.frame)
    monkeypatch.setattr(task, "_action", action)
    monkeypatch.setattr(task, "_tap", tap)
    assert task._play_step(first).page == cw.Page.BOARD
    assert events == [middle, right, (1460, 490), (960, 984)]


@pytest.mark.parametrize("title", ("投资环境", "投资策略"))
def test_empty_investment_selects_the_left_card_after_five_reads(monkeypatch, title):
    task = SimCurrencyWars("normal")
    groups = ((0,), (1,), (2,))
    events = []
    reads = []

    def screen(selected=False):
        return _investment_screen(task, title, (None, None, None), groups, (0, 0, 0), selected=selected)

    def observe(*, until=None):
        if until is not None:
            reads.append(until)
            return screen()
        return task.frame

    def tap(f, point, *, before_click, **kwargs):
        before_click()
        events.append(point)
        if point == (460, 490):
            screen(True)
        else:
            assert point == (960, 984)
            task.screen(cw.Page.BOARD)

    monkeypatch.setattr(task, "_observe", observe)
    monkeypatch.setattr(task, "_tap", tap)
    assert task._play_step(screen()).page == cw.Page.BOARD
    assert events == [(460, 490), (960, 984)]
    assert len(reads) == 5 and len(set(reads)) == 1


def test_driver_blocks_unconfirmed_environment_refresh_without_clicking_an_option(monkeypatch):
    task = SimCurrencyWars("normal")
    title = "投资环境"
    frame = _investment_screen(task, title, ("深井角斗场", "黄金时代", "战争边疆"), ((0,), (1,), (2,)), (1,))
    events = []

    def timeout(f, locate, send, after, message, **kwargs):
        point, = locate(f)
        send(f, point, mark_sent=lambda: None)
        assert not after(f)
        raise runtime.CurrencyWarsReceiptTimeout(message)

    def tap(f, point, *, before_click=None, **kwargs):
        before_click()
        events.append(point)

    monkeypatch.setattr(task, "_action", timeout)
    monkeypatch.setattr(task, "_tap", tap)
    with pytest.raises(CurrencyWarsPageBlocked, match="投资环境刷新未确认"):
        task._play_step(frame)
    assert events == [ui.ENVIRONMENT_REFRESH]
    assert (frame.stage, "投资环境免费重选") in task.deferred_operations


# 装备合成、交接与失败恢复

def test_driver_diamond_only_prep_and_inventory_snapshot_allow_conversion(monkeypatch):
    task = SimCurrencyWars("normal")
    task.inventory = [cw.RED_DIAMOND]
    task.furnace_charges = 1
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
    assert task.inventory == [cw.BLUE_DIAMOND] and task.furnace_charges == 0
    assert task.events.index(("reforge", cw.RED_DIAMOND)) < task.events.index("advance")


@pytest.mark.parametrize("extra_parts, third_item", [
    ((cw.BLUE_DIAMOND, "轮滑鞋"), cw.FOLLOW_UP_EMBLEM),
    ((), "高周波电锯"),
])
def test_driver_crafts_and_wears_available_core_emblems_before_ordinary_output(monkeypatch, extra_parts, third_item):
    task = SimCurrencyWars("normal")
    task.inventory = [cw.BLUE_DIAMOND, cw.RED_DIAMOND, "折叠小刀", "折叠小刀", *extra_parts, "折叠小刀", "幸运星"]
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
    actions = [e for e in task.events if isinstance(e, tuple) and e[0] in ("craft", "equip")]
    expected = (cw.COMBO_EMBLEM, cw.FLEET_EMBLEM, third_item)
    assert actions == [event for item in expected for event in (("craft", item), ("equip", "大黑塔", item))]


def test_driver_combo_emblem_keeps_sunday_through_nine_and_ten(monkeypatch):
    task = SimCurrencyWars("normal")
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    initial = finalized_board(stage="2-3", level=8, gold=0)
    core = replace(initial.slots[0], unit=replace(initial.slots[0].unit, equipment=1))
    reserves = (slot("bench", 0, "缇宝", front=False, back=True),
                slot("bench", 1, "雪衣", front=True, back=False), slot("bench", 2))
    task.board = replace(initial, slots=(core, *initial.slots[1:-2], *reserves))
    task.inventory = []
    task.loadouts = {"大黑塔": [cw.COMBO_EMBLEM]}
    for capacity in (8, 9, 10):
        task.board = replace(task.board, stage=f"2-{capacity - 5}", capacity=capacity)
        task.pointer_parked_stage = task.board.stage
        assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
        assert task.board.used == capacity
        assert herta._owned(task.board, "星期日")[0].zone == ("front" if capacity == 8 else "back")
        assert ("雪衣" in rows(task.board)[0]) == (capacity >= 9)
        assert ("缇宝" in rows(task.board)[1]) == (capacity == 10)


@pytest.mark.parametrize("member,gear", [("星期日", "胜利之旗"), ("知更鸟", "永动机"), ("白露", "痛觉阻断芯片")])
def test_core_supports_keep_their_gear_and_main_copy(member, gear):
    b = finalized_board(level=8, stage="2-7")
    original, = herta._owned(b, member)
    armed = replace(original, unit=replace(original.unit, equipment=1))
    b = replace(b, slots=tuple(armed if s == original else s for s in b.slots))
    state = prep(b, disassembly_tool_ready=True, worn_gear=((armed.point, (gear,)),))
    assert herta.HertaAutonomousStrategy().decide_prep(state) == cw.OpenShopAction()
    assert armed not in herta.disposable_bench(b, formed=True, include_field=True, overflow=True,
                                               worn_gear=state.worn_gear)


@pytest.mark.parametrize("boots", ("星航履", "星航履·特权"))
def test_herta_sunday_returns_only_boots_to_hanya(boots):
    policy = herta.HertaAutonomousStrategy()
    b = finalized_board(level=8, stage="2-7")
    sunday, = herta._owned(b, "星期日")
    armed = replace(sunday, unit=replace(sunday.unit, equipment=2))
    gear = ("胜利之旗", boots)
    equipped = replace(b, slots=tuple(armed if s == sunday else s for s in b.slots))
    state = prep(equipped, disassembly_tool_ready=True, worn_gear=((armed.point, gear),))
    assert policy.decide_prep(state) == cw.DisassembleAction(armed, tool_point=(1700, 160), inherit_to="寒鸦")
    policy.record_disassembly("寒鸦", gear)
    assert policy.inherited_gear == {"寒鸦": [boots], "星期日": ["胜利之旗"]}
    assert cw.basic_equipment_counts((*gear, None)) == {"以太钻头": 1, "幸运星": 1, "轮滑鞋": 1, "光能电池": 1}
    without_tool = replace(state, disassembly_tool_ready=False)
    assert herta.HertaAutonomousStrategy().decide_prep(without_tool) == cw.OpenShopAction()


@pytest.mark.parametrize("weak, strong", (("瓦尔特", "赛飞儿"), ("瓦尔特", "千冶·刃")))
def test_replaced_armed_reserve_is_disassembled_before_leaving_its_position(weak, strong):
    b = opening_team(stage="2-1")
    old = herta._owned(b, weak)[0]
    armed = replace(old, unit=replace(old.unit, equipment=1))
    bought = slot("bench", 0, strong, front=False, back=True)
    b = replace(b, slots=tuple(armed if s == old else bought if s.point == bought.point else s for s in b.slots))
    state = prep(b, disassembly_tool_ready=True, worn_gear=((armed.point, ("星航履",)),))
    policy = herta.HertaAutonomousStrategy()
    assert policy.decide_prep(state) == cw.DisassembleAction(armed, tool_point=(1700, 160), inherit_to=strong)
    no_tool = policy.decide_prep(replace(state, disassembly_tool_ready=False))
    assert isinstance(no_tool, cw.MoveUnitAction) and no_tool.source == armed


@pytest.mark.parametrize("level", (6, 8, 9))
def test_equipped_filler_can_yield_to_required_front(level):
    b = opening_team(stage="1-9") if level == 6 else finalized_board(snow=True, level=level)
    index = 1 if level == 6 else 2
    filler = "知更鸟" if level == 6 else "银狼LV.999"
    target = b.slots[index].unit.name
    slots = list(b.slots)
    slots[index] = slot("front", index, filler, front=True, back=False, equipment=1)
    slots[-1] = slot("bench", slots[-1].index, target, front=True, back=True, stars=2)
    b = replace(b, slots=tuple(slots))
    result, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), b)
    assert target in herta._names(result.field)
    assert filler not in herta._names(result.field)
    assert result.used == level


@pytest.mark.parametrize("name", ("知更鸟", "花火"))
def test_equipped_front_one_can_park_and_return(name):
    first = slot("front", 0, name, front=True, back=False, equipment=1)
    core = slot("front", 1, "大黑塔", front=True, back=False)
    b = board(first, core, slot("bench", 0), capacity=2)
    moves = herta.deployment(b, formed=True)
    assert moves == ((first, b.slots[2]), (core, herta._empty(first)))
    after, _ = deploy_to_stability(herta.HertaAutonomousStrategy(), b)
    assert after.slots[0].unit == core.unit
    assert after.slots[1].unit == first.unit


def test_spare_emblems_do_not_fill_core_slots_and_book_prefers_target_before_leaving():
    policy = herta.HertaAutonomousStrategy()
    loadouts = {"大黑塔": (cw.COMBO_EMBLEM,)}
    stock = Counter({cw.COMBO_EMBLEM: 2})
    assert herta._core_supply_needs(loadouts, stock) == (2, 0, 0)
    assert "折叠小刀" in herta._supply_gear_order(loadouts, stock)
    assert ("大黑塔", "高周波电锯") in herta._gear_missing(loadouts, stock)
    assert herta._core_supply_needs({}, stock) == (2, 0, 0)
    assert herta._core_supply_needs(loadouts, Counter({"碎星斩舰刀": 2})) == (0, 0, 0)
    cards = tuple(cw.DialogCard(i, item) for i, item in enumerate((*herta.CORE_EMBLEMS, cw.DREAM_EMBLEM, cw.SUMMON_EMBLEM)))
    state = dialog("星徽秘典", *cards, worn_gear=(((1, 2), (cw.COMBO_EMBLEM,)),),
                   inventory_items=(cw.FLEET_EMBLEM,), can_skip=True)
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((2,))
    full = replace(state, inventory_items=(cw.FLEET_EMBLEM, cw.FOLLOW_UP_EMBLEM, cw.DREAM_EMBLEM))
    assert policy.decide_dialog(full) == cw.SelectDialogIndicesAction((0,))
    assert policy.decide_dialog(replace(full, can_skip=False)) == cw.SelectDialogIndicesAction((4,))


def test_bench_core_sync_precedes_emblem_recipe():
    policy = herta.HertaAutonomousStrategy()
    core = slot("bench", 0, "大黑塔", front=True, back=False, equipment=1)
    b = board(core, stage="1-2", level=4, capacity=4)
    parts = (cw.BLUE_DIAMOND, "折叠小刀")
    state = prep(b, inventory_items=parts, deferred_ops=frozenset({"部署", "商店", "经验"}))
    assert policy.decide_prep(state) == cw.RunEquipAction(core)
    equip = cw.InventoryEquipSnapshot(b, parts, (), reforge_charges=1)
    assert planned_equipment(policy, equip) == cw.SkipEquipAction()
    known = replace(equip, worn_gear=((core.point, (cw.COMBO_EMBLEM,)),))
    assert planned_equipment(policy, known) == cw.ReforgeItemAction(cw.BLUE_DIAMOND)


@pytest.mark.parametrize("duplicate", (True, False))
def test_inherited_badge_released_to_other_wearer(duplicate):
    policy = herta.HertaAutonomousStrategy()
    badge = "群攻星徽"
    state = equip_state((badge,), ("千冶·刃", (badge,) if duplicate else ()), ("青雀", ()))
    policy.record_sale("赛飞儿", "千冶·刃", (badge,))
    if not duplicate:
        policy.record_emblem_conflict("千冶·刃", badge)
    assert planned_equipment(policy, state) == cw.EquipInventoryItemAction(state.board.field[1], badge)
    assert not policy.inherited_gear
    policy.reset_match()
    assert not policy.emblem_conflicts


@pytest.mark.parametrize("overflow", [False, True])
@pytest.mark.parametrize("changed", [None, "identity", "main", "spare", "gear", "detail", "offer"])
def test_herta_spare_sale_needs_authorization_and_fresh_evidence(monkeypatch, overflow, changed):
    task = SimCurrencyWars("normal")
    main = slot("front", 0, "大黑塔", front=True, back=False, stars=3)
    spare = slot("bench", 0, "大黑塔", front=True, back=False, stars=2)
    task.board = task.last_board = b = board(main, spare, stage="3-6", capacity=1, gold=0)
    task.star_review.confirmed = True
    task.confirmed_copies[herta.CORE] = 12
    frame = task.screen(cw.Page.BENCH_FULL if overflow else cw.Page.BOARD)
    assert task._sell_reserve(frame, spare) == (frame, False)
    assert not task.events
    policy = task.autonomous_strategy
    action = policy.decide_prep(prep(b))
    assert action == cw.SellUnitAction(spare, as_three_star_spare=True)
    assert policy.decide_overflow(cw.OverflowSnapshot(b.stage, b)) == cw.OverflowSellAction(
        spare, as_three_star_spare=True)
    fresh = SimFrame(task, frame.page)
    monkeypatch.setattr(task, "_observe", lambda: fresh)
    monkeypatch.setattr(task, "_cached_identity", lambda _, s: SimpleNamespace(
        name="花火" if changed == "identity" and s == main else s.unit.name))
    if changed == "main":
        fresh.card_stars = lambda s, **kw: 2
    elif changed == "spare":
        fresh.card_stars = lambda s, **kw: 3
    elif changed == "gear":
        fresh.card_equipment = lambda s: 1
    elif changed == "detail":
        task.loadouts[herta.CORE] = ["斩首行动"]
    elif changed == "offer":
        task.star_review.offer_stage = b.stage
    if overflow:
        result = task._run_autonomous_overflow(frame)
    else:
        result = task._execute_autonomous_prep(frame, b, action)
    # 仅另一个三星本体和普通出售详情是拦截条件。副本星级、图标及过往商品不单独拦截。
    if changed in ("identity", "main", "detail"):
        assert task.events == ([("sale-detail", herta.CORE)] if changed == "detail" else [])
        assert task.board == b and result.gold == b.gold
    else:
        assert task.events == [("sale-detail", herta.CORE), ("sell", herta.CORE)]
        assert result.gold == b.gold + 2 and task.confirmed_copies[herta.CORE] == 9
    assert not task.reserve_sales


def test_herta_three_star_check_and_sale_require_separate_live_copy(monkeypatch):
    task = SimCurrencyWars("normal")
    core = slot("front", 0, "大黑塔", front=True, back=False, stars=3)
    spare = slot("bench", 0, "大黑塔", front=True, back=False)
    b = board(core, spare, stage="3-7", level=9, capacity=9)
    task.board = b
    monkeypatch.setattr(runtime.StrategyRunner, "_read_board", lambda self, f, **kw: (f, task.board))
    monkeypatch.setattr(task, "_observe", lambda: task.screen(cw.Page.BOARD))
    monkeypatch.setattr(task, "_cached_identity", lambda *_: SimpleNamespace(name="大黑塔"))
    observed = 2
    monkeypatch.setattr(task, "_card_stars", lambda f, s: observed if s.point == core.point else 1)
    frame, uncertain = CurrencyWars._read_board(task, task.screen(cw.Page.BOARD))
    assert not task._core_sale_ready(frame, spare)
    assert not herta._needs_upgrade(uncertain, "大黑塔")
    assert not herta.disposable_bench(uncertain, formed=True)
    observed = 3
    frame, task.last_board = CurrencyWars._read_board(task, frame)
    assert task._core_sale_ready(frame, spare)
    equipped = replace(spare, unit=replace(spare.unit, equipment=2))
    task.last_board = replace(task.last_board, slots=(core, equipped))
    assert task._core_sale_ready(frame, equipped)
    task.last_board = b
    assert not task._core_sale_ready(frame, core)
    observed = 2
    assert not task._core_sale_ready(frame, spare)
    task.board = replace(b, slots=(replace(core, unit=replace(core.unit, stars=2)), spare))
    _, uncertain = CurrencyWars._read_board(task, frame)
    assert "大黑塔" not in herta._search_targets(uncertain, True, True)[0]
    task._reset_match_state()
    assert not task.star_review.confirmed


@pytest.fixture
def core_review(monkeypatch):
    task = SimCurrencyWars("normal")
    monkeypatch.setattr(runtime.StrategyRunner, "_read_board", lambda self, f, **kw: (f, task.board))
    monkeypatch.setattr(task, "_observe", lambda: task.screen(cw.Page.BOARD))

    def read(main=2, *, observed=None, index=0, stage="2-2"):
        task.board = board(slot("front", 0, "大黑塔", front=True, back=False, stars=main),
                           slot("bench", index, "大黑塔", front=True, back=False), stage=stage)
        monkeypatch.setattr(task, "_card_stars",
                            lambda f, s: (observed or main) if s.zone == "front" else 1)
        _, result = CurrencyWars._read_board(task, task.screen(cw.Page.BOARD))
        return tuple(s.unit.stars for s in result.slots)

    return task, read


def test_star_review_reports_evidence_and_only_herta_decisions_explain_response(core_review, decision_logs):
    task, read = core_review
    assert read() == (2, 1)
    for _ in range(4):
        read(3, observed=2)
    warnings = "\n".join(decision_logs.warning)
    assert all(part in warnings for part in ("原持牌4", "初读", "复核", "本节点商店出现", "已达3轮"))
    response = "暂停主动追星刷新、投影、高星替换与出售副本，商店照常购买"
    assert response not in warnings and not any(response in line for line in decision_logs.info)
    for _ in range(2):
        task.autonomous_strategy.decide_prep(prep(task.last_board, star_conflict=True))
        task._emit_autonomous_trace()
        task.autonomous_strategy.decide_overflow(cw.OverflowSnapshot(
            task.last_board.stage, task.last_board, star_conflict=True))
        task._emit_autonomous_trace()
    assert sum(response in line for line in decision_logs.info) == 1


def test_core_review_recovers_four_copies_after_two_independent_low_reads(core_review, decision_logs):
    task, read = core_review
    assert read() == (2, 1)
    assert task.confirmed_copies["大黑塔"] == 4
    assert read(3, observed=2) == (None, 1)
    assert task.star_review.conflict
    assert read(stage="2-4") == (None, None)
    assert read(stage="2-4") == (2, 1)
    assert not task.star_review.conflict and not task.star_review.confirmed
    assert task.confirmed_copies["大黑塔"] == 4
    assert any("稳定2/2" in line for line in decision_logs.info)
    before = task._run_log.node["星级复核"]
    assert read(stage="2-4") == (2, 1)
    assert task._run_log.node["星级复核"] == before


def test_core_review_move_and_stage_break_low_read_streak(core_review):
    task, read = core_review
    assert read() == (2, 1)
    assert read(3, observed=2) == (None, 1)
    assert read() == (None, None)
    assert read(index=1) == (None, None)
    assert read(stage="2-4", index=1) == (None, None)
    assert read(stage="2-4", index=1) == (2, 1)
    assert task.star_review.rounds == 0


def test_core_review_interrupted_full_board_breaks_low_read_streak(core_review):
    task, read = core_review
    assert read() == (2, 1)
    assert read(3, observed=2) == (None, 1)
    assert read() == (None, None)
    frame = task.screen(cw.Page.BOARD)
    task.board = None
    assert CurrencyWars._read_board(task, frame) == (frame, None)
    assert read() == (None, None)
    assert read() == (2, 1)


@pytest.mark.parametrize("previous", [None, 9])
def test_core_review_caps_unknown_or_mismatched_history_and_rechecks_on_change(core_review, previous):
    task, read = core_review
    if previous:
        task.confirmed_copies["大黑塔"] = previous
    task.star_review.conflict = True
    for _ in range(3):
        assert read() == (None, None)
    before = task._run_log.node["星级复核"]
    for _ in range(7):
        assert read() == (None, None)
    assert task.confirmed_copies.get("大黑塔") == previous
    assert task._run_log.node["星级复核"] == before
    assert task.star_review.conflict and not task.star_review.confirmed
    assert read(stage="2-4") == (None, None)
    assert task._run_log.node["星级复核"] > before
    task._reset_match_state()
    assert not task.star_review.conflict and not task.star_review.rounds and not task.star_review.low_streak


def test_core_review_new_three_star_evidence_overrides_paused_low_read(core_review):
    task, read = core_review
    task.star_review.conflict = True
    for _ in range(4):
        assert read() == (None, None)
    assert read(3) == (3, 1)
    assert task.star_review.confirmed and not task.star_review.conflict


def test_unconfirmed_recipe_stays_deferred_until_next_stage(monkeypatch):
    task = SimCurrencyWars("normal")
    state = equip_state(("折叠小刀", "幸运星"), ("大黑塔", ()))
    state = replace(state, inventory_cells=tuple(cw.InventoryCell((1750, i), True, item)
                                                 for i, item in enumerate(state.inventory)))
    action = task.autonomous_strategy.decide_inventory_equip(state)
    assert isinstance(action, cw.CraftEquipmentAction)
    calls = []

    def submitted(frame, board, item, craft_round):
        calls.append(item.result)
        craft_round.confirmed = True
        return frame

    def decision(stage):
        return task.autonomous_strategy.decide_inventory_equip(replace(
            state, board=replace(state.board, stage=stage), unavailable_actions=task._unavailable_equipment(stage, ())))

    monkeypatch.setattr(task, "_drag_pair", submitted)
    task._board_pair(task.frame, state.board, action)
    with pytest.raises(runtime.CurrencyWarsUnavailable, match="已暂停"):
        task._board_pair(task.frame, state.board, action)
    assert calls == [action.result]
    assert decision(state.stage) == cw.SkipEquipAction()
    assert decision("2-3") == action
    task._reset_match_state()
    assert decision(state.stage) == action


@pytest.mark.parametrize("old_toast, changed", [(False, False), (True, False), (False, True)])
def test_only_new_refusal_with_unchanged_inventory_blocks_badge(monkeypatch, old_toast, changed):
    task = SimCurrencyWars("normal")
    badge = "群攻星徽"
    task.inventory = [badge]
    target = task.board.slots[1]
    initial = task.screen(cw.Page.BOARD)
    initial.equipment_refused = lambda: old_toast

    def drag(frame, locate, receipt, *args, **kwargs):
        kwargs["before_drag"]()
        if changed:
            task.inventory.clear()
        after = task.screen(cw.Page.BOARD)
        after.equipment_refused = lambda: True
        if not receipt(after):
            raise runtime.CurrencyWarsReceiptTimeout("未确认穿戴")
        return after

    monkeypatch.setattr(task, "_drag_to", drag)
    monkeypatch.setattr(task, "_recover_equipment_menu", lambda stage: task.frame)
    action = cw.EquipInventoryItemAction(target, badge, initial.items[0][0], emblem=True)
    if not old_toast and not changed:
        task._equip_directed(initial, task.board, action, ())
    else:
        monkeypatch.setattr(task, "_inspect_slot_gear", lambda f, _: (f, None))
        with pytest.raises(runtime.CurrencyWarsUnavailable):
            task._equip_directed(initial, task.board, action, ())
    task._retry_autonomous_item_actions()
    assert task.autonomous_strategy.emblem_conflicts == (set() if old_toast or changed else {("花火", badge)})


def test_equipped_merge_checks_detail_even_when_card_shows_zero(monkeypatch):
    task = SimCurrencyWars("normal")
    core = slot("front", 0, "大黑塔", front=True, back=False, equipment=1)
    monkeypatch.setattr(runtime.StrategyRunner, "_verify_merge", lambda *args, **kwargs: task.frame)
    task._verify_merge(board(core), "大黑塔", stars=1)
    merged = task.board.slots[0]
    policy = task.autonomous_strategy
    assert policy.decide_prep(prep(task.board)) == cw.RunEquipAction(merged)
    policy.record_loadout_sync(merged)
    assert not policy.pending_core_merge


def test_transition_badge_skips_final_members():
    state = equip_state(("仙舟星徽",), ("花火", ()), ("青雀", ()))
    state = replace(state, board=replace(state.board, stage="1-2"))
    action = planned_equipment(herta.HertaAutonomousStrategy(), state)
    assert action == cw.EquipInventoryItemAction(state.board.field[1], "仙舟星徽")


# 满席腾位、追星副本与补位保护

@pytest.mark.parametrize("owned, protected", [
    ((), {"瓦尔特", "赛飞儿"}), (("缇宝",), {"赛飞儿"}), (("雪衣",), {"赛飞儿"}), (("缇宝", "雪衣"), set()),
])
def test_filler_and_token_protections_are_independent(owned, protected):
    b = board(*(slot("front", i, n, front=True, back=True)
                for i, n in enumerate(("寒鸦", "千冶·刃", "白露", *owned))),
              *(slot("bench", i, n, front=True, back=True)
                for i, n in enumerate(("瓦尔特", "赛飞儿", "星期日"))), slot("bench", 3), capacity=3 + len(owned))
    for stock, keep in [((), protected | {"瓦尔特"}), (("永动机",), protected), (("蓄能帆",), protected | {"瓦尔特"})]:
        sales = herta.disposable_bench(b, formed=True, carriers=herta._fortune_carriers(stock, ()))
        assert herta._names(sales) == {"瓦尔特", "赛飞儿"} - keep
    assert herta._fortune_carriers((), ((b.slots[0].point, ("永动机",)),)) == frozenset()
    assert herta._fortune_target(b, Counter({"永动机": 1})).unit.name == "瓦尔特"


@pytest.mark.parametrize("owned", ("雪衣", "缇宝"))
def test_cleanup_keeps_welt_when_cipher_missing_without_changing_overflow_or_purchases(owned):
    welt = slot("bench", 0, "瓦尔特", front=True, back=True)
    b = board(*(slot("front", i, n, front=True, back=True)
                for i, n in enumerate(("寒鸦", "千冶·刃", "白露", owned))), welt, slot("bench", 1), capacity=4)
    assert not herta.disposable_bench(b, formed=True, carriers=())
    assert herta.disposable_bench(b, formed=True, carriers=(), overflow=True) == (welt,)
    assert herta.disposable_bench(b, formed=True, carriers=(), fillers_released=True) == (welt,)
    assert herta._fillers({owned}, False) == ("赛飞儿",)


def test_full_bench_releases_copies_then_token_then_fillers():
    team = finalized_board(level=8).field
    def full(*names):
        return board(*team, *(slot("bench", i, n, front=True, back=True) for i, n in enumerate(names)))
    for names, expected in [
        (("花火", "瓦尔特", "赛飞儿", "大黑塔", "虎克"), "虎克"),
        (("花火", "刻律德菈", "瓦尔特", "赛飞儿", "大黑塔"), "刻律德菈"),
        (("花火", "瓦尔特", "雪衣", "赛飞儿", "大黑塔"), "花火"),
        (("瓦尔特", "雪衣", "赛飞儿", "大黑塔"), "瓦尔特"),
        (("赛飞儿", "瓦尔特", "大黑塔"), "瓦尔特"),
        (("赛飞儿", "大黑塔"), "赛飞儿"),
    ]:
        b = full(*names)
        assert herta._names(herta.disposable_bench(b, formed=True)) == {expected}
        sale = herta.HertaAutonomousStrategy().decide_overflow(cw.OverflowSnapshot(b.stage, b))
        assert isinstance(sale, cw.OverflowSellAction) and sale.slot.unit.name == expected
    assert not herta.disposable_bench(full("大黑塔", "雪衣", "缇宝"), formed=True)


def test_last_space_allows_buy_and_sale_of_new_copy():
    b = finalized_board()
    b = replace(b, slots=(*b.field, slot("bench", 0, "花火", front=True, back=True), slot("bench", 1)))
    card = offer("白露", 2, front=False, back=True)
    assert shop(b, card) == cw.BuyShopOfferAction(card)
    copy = slot("bench", 1, "白露", front=False, back=True)
    filled = replace(b, slots=(*b.slots[:-1], copy))
    assert herta.HertaAutonomousStrategy().decide_prep(prep(filled)) == cw.SellUnitAction(copy)


def test_final_nine_releases_fillers_even_after_tribbie_sale_and_resets():
    policy = herta.HertaAutonomousStrategy()
    initial = finalized_board(level=9, snow=True, stage="3-7", gold=7, exp=(0, 8))
    tibao, cipher = (slot("bench", i, name, front=False, back=True)
                     for i, name in enumerate(("缇宝", "赛飞儿")))
    b = replace(initial, slots=(*initial.slots[:-2], tibao, slot("bench", 1)))
    assert policy.decide_prep(after_shop(b)) == cw.SellUnitAction(tibao)
    after = replace(b, gold=11, slots=(*b.slots[:-2], cipher, slot("bench", 1)))
    assert policy.decide_prep(prep(after)) == cw.SellUnitAction(cipher, allow_equipped=True, inherit_to="千冶·刃")
    assert policy.decide_prep(prep(replace(initial, gold=11))) == cw.OpenShopAction()
    policy.reset_match()
    assert policy.decide_prep(after_shop(after)) == exp_plan(2)
    extra = replace(initial, capacity=10, slots=b.slots)
    assert not isinstance(policy.decide_prep(prep(extra)), cw.SellUnitAction)


def test_last_space_two_required_purchases_clear_one_copy_after_each_purchase():
    policy = herta.HertaAutonomousStrategy()
    base = finalized_board(stage="2-7", gold=56)
    locked = {"千冶·刃": "翡翠", "寒鸦": "那刻夏"}
    field = tuple(replace(s, unit=replace(s.unit, name=locked[s.unit.name], has_halo=True))
                  if s.unit.name in locked else s for s in base.field)
    copies = (slot("bench", 0, "星期日", front=True, back=True),
              slot("bench", 1, "花火", front=True, back=False))
    b = replace(base, slots=(*field, *copies, slot("bench", 2)))
    cards = tuple(offer(name, 4, i, front=False, back=True) for i, name in enumerate(locked))
    assert shop(b, policy=policy) == cw.RefreshShopAction()
    b = replace(b, gold=b.gold - 2)
    for victim in copies:
        action = shop(b, *cards, policy=policy, refreshes_used=1)
        assert isinstance(action, cw.BuyShopOfferAction) and action.offer in cards
        cards = tuple(c for c in cards if c != action.offer)
        empty, = b.empty_bench
        bought = slot("bench", empty.index, action.offer.name, front=False, back=True)
        b = replace(b, gold=b.gold - 4, slots=tuple(bought if s == empty else s for s in b.slots))
        cached = cw.ShopCatalog(b.stage, cards, 2, 1)
        assert policy.decide_prep(prep(b, cached_shop=cached, refreshes_used=1)) == cw.SellUnitAction(victim)
        b = replace(b, slots=tuple(herta._empty(s) if s == victim else s for s in b.slots))
        if cards:
            assert policy.decide_prep(prep(b, cached_shop=cached, refreshes_used=1)) == cw.OpenShopAction()
    assert b.gold == 46  # 不计两次回款
    assert herta.LEVEL_NINE_REQUIRED <= herta._names(b.slots)
    assert shop(b, policy=policy, refreshes_used=1) == cw.CloseShopAction()


def test_herta_copy_protection_follows_the_main_position_and_reserve_plan():
    for level, front_grade in ((8, 1), (9, 1)):
        b = finalized_board(level=level, snow=True)
        main, = herta._owned(b, "刻律德菈")
        assert herta._copy_protection(b, main) == front_grade
        assert herta._copy_protection(b, replace(main, zone="bench")) == front_grade
    for capacity in range(6, 11):
        sunday = slot("bench", 0, "星期日", front=True, back=True)
        assert herta._copy_protection(board(sunday, capacity=capacity), sunday) == (2 if capacity <= 8 else 1)


def test_reopened_shop_uses_same_buy_rules_after_free_refresh():
    policy = herta.HertaAutonomousStrategy()
    b = finalized_board(level=8, stage="2-7", gold=51)
    card = offer("花火", 2, front=True, back=False)
    cached = cw.ShopCatalog(b.stage, (card,), 0, 1)
    assert policy.decide_prep(prep(b, cached_shop=cached, refreshes_used=1)) == cw.OpenShopAction()
    assert shop(b, card, policy=policy, refreshes_used=1, price=0) == cw.BuyShopOfferAction(card)
    assert shop(b, card, policy=policy, price=0) == cw.BuyShopOfferAction(card)


def test_tribbie_chase_requires_front_substitution_or_ten_seats():
    card = offer("缇宝", 4, front=False, back=True)
    playing = finalized_board(level=9, stage="3-4")
    assert shop(playing, card) == cw.BuyShopOfferAction(card)
    assert shop(playing, card, refreshes_used=1) == cw.BuyShopOfferAction(card)
    snow = finalized_board(level=9, snow=True, stage="3-4")
    waiting = replace(snow, slots=(*snow.field, slot("bench", 0, "缇宝", front=False, back=True), slot("bench", 1)))
    assert shop(waiting, card) == cw.CloseShopAction()
    assert shop(replace(waiting, capacity=10), card) == cw.BuyShopOfferAction(card)
    # 终局九人已有雪衣，不收缇宝，仍可为其他未满星的主力刷新。
    final = replace(snow, stage="3-7", gold=7, exp=(0, 8))
    assert shop(final, card, experience_cost=4) == cw.RefreshShopAction()
    assert shop(final, card, price=None, experience_cost=4) == cw.CloseShopAction()


def test_full_bench_merges_before_reopening_for_missing_four_cost():
    b = board(slot("front", 0, "大黑塔", front=True, back=False),
              slot("bench", 0, "大黑塔", front=True, back=False), level=8, stage="2-7", gold=54)
    blade = offer("千冶·刃", 4, front=False, back=True)
    core = offer("大黑塔", 2, 1, front=True, back=False)
    assert shop(b, blade, core, refreshes_used=1) == cw.BuyShopOfferAction(core, merges=True)
    merged = replace(b.slots[0], unit=replace(b.slots[0].unit, stars=2))
    b = replace(b, slots=(merged, slot("bench", 0)), gold=52)
    assert shop(b, blade, refreshes_used=1) == cw.BuyShopOfferAction(blade)


def test_eight_can_spend_below_fifty_on_all_first_copies():
    b = board(slot("bench", 0), stage="2-7", level=8, gold=52)
    for name in herta.STAR_TARGETS:
        card = offer(name, herta.HERTA_COSTS[name], front=True, back=True)
        assert shop(b, card) == cw.BuyShopOfferAction(card)
        assert shop(b, card, refreshes_used=1) == cw.BuyShopOfferAction(card)


@pytest.mark.parametrize("refreshes", [0, 1])
@pytest.mark.parametrize("stage,final_node", [("1-9", "3-7"), ("1-6", "3-5")])
def test_tribbie_first_copy_beats_core_upgrade_for_both_shop_sources(stage, final_node, refreshes):
    b = board(slot("front", 0, "大黑塔", front=True, back=False), slot("bench", 0),
              level=6, capacity=6, stage=stage, final_node=final_node, gold=4)
    core = offer("大黑塔", 2, front=True, back=False)
    tribbie = offer("缇宝", 4, 1, front=True, back=True)
    assert shop(b, core, tribbie, refreshes_used=refreshes) == cw.BuyShopOfferAction(tribbie)


@pytest.mark.parametrize("refreshes", [0, 1])
def test_eight_buys_stage_aoe_first_upgrade_and_authorized_fillers(refreshes):
    b = board(slot("bench", 0), stage="2-7", level=8, gold=54)
    cipher = offer("赛飞儿", 3, 1, front=False, back=True)
    welt = offer("瓦尔特", 1, front=True, back=True)
    opts = dict(refreshes_used=refreshes, inventory_items=("永动机",))
    assert shop(b, welt, cipher, **opts) == cw.BuyShopOfferAction(cipher)
    for card in (cipher, welt):
        active = slot("bench", 1, card.name, front=card.front, back=True)
        assert shop(replace(b, slots=(*b.slots, active)), card, **opts) == cw.BuyShopOfferAction(card)
    blade = slot("bench", 1, "千冶·刃", front=True, back=True)
    gap = replace(b, slots=(*b.slots, blade))
    assert shop(gap, welt, cipher, **opts) == cw.BuyShopOfferAction(cipher)
    assert shop(gap, welt, **opts) == cw.BuyShopOfferAction(welt)
    complete = eight_targets(stage="2-7", gold=54)
    assert shop(complete, welt, cipher, **opts) == cw.CloseShopAction()


@pytest.mark.parametrize("stage", ["3-7", "3-5"])
@pytest.mark.parametrize("missing,substitute", [("白露", "风堇"), ("千冶·刃", "赛飞儿")])
def test_final_nine_keeps_tribbie_until_all_regulars_can_deploy(stage, missing, substitute, policy):
    complete = finalized_board(level=9, snow=True, stage=stage, final_node=stage, gold=7, exp=(0, 8))
    gap = replace(complete, slots=tuple(
        replace(s, unit=replace(s.unit, name=substitute)) if s.unit and s.unit.name == missing else s
        for s in complete.slots))
    card = offer("缇宝", 4, front=True, back=True)
    for refreshes in (0, 1):
        assert shop(gap, card, experience_cost=4, policy=policy, refreshes_used=refreshes) == cw.BuyShopOfferAction(card)
        assert policy._stopping_at_nine == bool(refreshes)
    assert policy._fillers_released
    tribbie = slot("bench", 0, "缇宝", front=True, back=True)
    held = replace(gap, slots=(*gap.field, tribbie, slot("bench", 1)))
    assert not isinstance(policy.decide_prep(prep(held)), cw.SellUnitAction)
    crowded = replace(held, slots=(*gap.field, tribbie))
    assert isinstance(policy.decide_overflow(cw.OverflowSnapshot(stage, crowded)), cw.OverflowAbortAction)
    assert shop(complete, card, policy=policy, experience_cost=4) == cw.RefreshShopAction()
    ready = replace(complete, slots=(*complete.field, tribbie, slot("bench", 1)))
    assert policy.decide_prep(prep(ready)) == cw.SellUnitAction(tribbie)


@pytest.mark.parametrize("title", ["补给阶段", "4费聘用书"])
def test_tribbie_rewards_follow_deployable_nine_instead_of_filler_release(title, policy):
    b = finalized_board(level=9, snow=True, stage="3-7", gold=7, exp=(0, 8))
    policy._finish_leveling(b, 4)
    cards = (cw.DialogCard(0, "缇宝", supply_item="光能电池"), cw.DialogCard(1, "风堇", supply_item="光能电池"))
    state = dialog(title, *cards, stage=b.stage, board=b)
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((1,))
    bailu = herta._owned(b, "白露")[0]
    substitute = replace(bailu, unit=replace(bailu.unit, name="风堇"))
    locked = replace(slot("bench", 0, "白露", front=False, back=True), blocked=True)
    gap = replace(b, slots=tuple(substitute if s == bailu else s for s in b.field) + (locked,))
    assert policy.decide_dialog(replace(state, board=gap)) == cw.SelectDialogIndicesAction((0,))
    ready = replace(gap, slots=(*gap.field, replace(locked, blocked=False)))
    assert policy.decide_dialog(replace(state, board=ready)) == cw.SelectDialogIndicesAction((1,))


@pytest.mark.parametrize("stage", ["3-7", "3-5"])
def test_final_full_bench_collects_before_committing_to_nine_or_buying_merge(stage, policy):
    b = finalized_board(level=9, snow=True, stage=stage, final_node=stage, gold=7, exp=(0, 8))
    copy = slot("bench", 0, "花火", front=True, back=False)
    tribbie = slot("bench", 1, "缇宝", front=True, back=True)
    b = replace(b, slots=(*b.field, copy, tribbie))
    card = offer("花火", 2, front=True, back=False)
    snapshot = prep(b, cached_shop=catalog(b, card), has_uncollected_rewards=True)
    assert policy.decide_prep(snapshot) == cw.CollectRewardsAction()
    assert not policy._stopping_at_nine
    funded = replace(snapshot, board=replace(b, gold=8), has_uncollected_rewards=False)
    assert policy.decide_prep(funded) == cw.OpenShopAction()
    assert not policy._tribbie_released(b)
    assert policy.decide_prep(replace(snapshot, has_uncollected_rewards=False)) == cw.OpenShopAction()
    assert shop(b, card, policy=policy, experience_cost=4) == cw.BuyShopOfferAction(card, merges=True)
    assert not policy._stopping_at_nine
    merged = replace(b, gold=6, slots=(*b.field, herta._empty(copy), tribbie))
    assert policy.decide_prep(after_shop(merged)) == cw.SellUnitAction(tribbie)
    assert policy._tribbie_released(b)


def test_tribbie_requires_known_level_cost_and_four_available_front_seats(policy):
    b = finalized_board(level=9, snow=True, stage="3-7", gold=7, exp=(0, 8))
    policy._finish_leveling(b, None)
    assert not policy._tribbie_released(b)
    policy._finish_leveling(b, 4)
    assert policy._tribbie_released(b)
    snow = herta._owned(b, "雪衣")[0]
    blocked = replace(herta._empty(snow), blocked=True)
    bench_snow = slot("bench", 0, "雪衣", front=True, back=False)
    limited = replace(b, used=8, slots=tuple(blocked if s == snow else s for s in b.field) + (bench_snow,))
    assert herta._lineup_targets(limited) <= herta._names(limited.slots)
    assert not policy._tribbie_released(limited)
    assert not policy._tribbie_released(replace(b, capacity=10))
    policy.reset_match()
    assert not policy._tribbie_released(b)


# 装备分配、冶炼与终局合成

def test_supply_counts_use_the_match_snapshot_without_modifying_it():
    policy = herta.HertaAutonomousStrategy()
    policy.observe_inventory(("轮滑鞋", "光能电池"), ())
    state = dialog("简易武装箱", cw.DialogCard(0, "轮滑鞋"), cw.DialogCard(1, "和平手枪"),
                   acquired_basic_counts=policy.acquired_basic_counts)
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((1,))
    assert dict(state.acquired_basic_counts) == policy.basic_acquired == {"轮滑鞋": 1, "光能电池": 1}
    policy.reset_match()
    assert policy.acquired_basic_counts == ()


def test_s2_assignment_is_complete_and_smelt_only_never_equips():
    assert len(herta.GEAR_RECIPES) == 12 and len(herta.EXTRA_GEAR) == 10 and len(herta.SMELT_ONLY) == 14
    assert set(cw.S2_RECIPES.values()) == set(herta.GEAR_RECIPES) | set(herta.EXTRA_GEAR) | herta.SMELT_ONLY
    assert not {"以牙还牙甲", "步步生花", "自适应外骨骼"} & set(herta.RECIPES)
    policy = herta.HertaAutonomousStrategy()
    for item in herta.SMELT_ONLY:
        state = equip_state((item,), ("花火", ()), reforge_charges=1)
        assert planned_equipment(policy, state) == cw.SkipEquipAction()
        assert planned_equipment(policy, replace(state, reforge_charges=2)) == cw.ReforgeItemAction(item, min_charges=2)


@pytest.mark.parametrize("item,owner", [
    ("信心注入器", "花火"), ("光能盾牌", "知更鸟"), ("反重力皮靴", "刻律德菈"), ("掩体生成枪", "千冶·刃"),
    ("武器大师", "星期日"), ("流星飞翼", "花火"), ("行星钻地弹", "千冶·刃"), ("斩首行动", "大黑塔"),
    ("绝对热量", "白露"), ("未唱名面具", "知更鸟"),
])
def test_extra_products_have_designated_wearers_but_no_normal_recipe(item, owner):
    policy = herta.HertaAutonomousStrategy()
    state = equip_state((item,), ("瓦尔特", ()), (owner, ()))
    assert planned_equipment(policy, state) == cw.EquipInventoryItemAction(state.board.field[1], item)
    assert planned_equipment(policy, replace(state, inventory=herta.RECIPES[item])) == cw.SkipEquipAction()
    assert planned_equipment(policy, equip_state((item,), (owner, (item,)))) == cw.SkipEquipAction()
    assert planned_equipment(policy, equip_state((item,), ("瓦尔特", ()), reforge_charges=3)) == cw.SkipEquipAction()


def test_defense_pairs_immediately_in_same_column_even_without_receiver(policy):
    flower, armor = "生命之花", "量产型装甲"
    state = equip_state((flower, flower, armor, armor), inventory_columns=((flower, armor), (flower, armor)))
    assert planned_equipment(policy, state) == cw.CraftEquipmentAction((flower, armor), "痛觉阻断芯片")
    assert planned_equipment(policy, equip_state((armor, armor), reforge_charges=2)) == cw.SkipEquipAction()
    for state in (equip_state((armor, armor, "闪光手榴弹")), equip_state((armor, armor), ("花火", ("闪光手榴弹",)))):
        assert planned_equipment(policy, state) == cw.CraftEquipmentAction((armor, armor), "很硬的甲")
    state = equip_state(("很硬的甲",), ("知更鸟", ("胜利之旗", "未唱名面具")), ("白露", ()))
    assert planned_equipment(policy, state) == cw.SkipEquipAction()


def test_only_worn_core_gear_switches_to_repeatable_giant_emblem():
    policy = herta.HertaAutonomousStrategy()
    stock = ("蓝钻", "红钻", "折叠小刀", "幸运星", "小小巨人星徽")
    full = equip_state(stock, ("大黑塔", ("高周波电锯",) * 3), reforge_charges=1)
    assert planned_equipment(policy, full) == cw.CraftEquipmentAction(("红钻", "幸运星"), "小小巨人星徽")
    assert planned_equipment(policy, replace(full, inventory=("蓝钻",))) == cw.ReforgeItemAction("蓝钻")
    assert planned_equipment(policy, replace(full, inventory=("蓝钻",), reforge_charges=0)) == cw.SkipEquipAction()
    state = equip_state((*stock, "碎星斩舰刀"), ("大黑塔", ("高周波电锯",) * 2))
    assert planned_equipment(policy, state) == cw.CraftEquipmentAction(("蓝钻", "折叠小刀"), cw.COMBO_EMBLEM)
    plan = herta._emblem_plan(Counter({"蓝钻": 3, "红钻": 2}), (), charges=1, full=True)
    assert herta._emblem_reserve(plan) == {"幸运星": 3}


def test_finisher_is_last_and_pending_smelt_is_sticky_until_reforge_or_reset():
    policy = herta.HertaAutonomousStrategy()
    state = equip_state(("斩首行动", "折叠小刀", "幸运星"), ("大黑塔", herta.CORE_GEAR))
    assert planned_equipment(policy, state).result == "高周波电锯"
    assert planned_equipment(policy, replace(state, inventory=("斩首行动",))).item == "斩首行动"
    full = equip_state(("斩首行动",), ("大黑塔", (*herta.CORE_GEAR, "斩首行动")), reforge_charges=1)
    assert planned_equipment(policy, full) == cw.SkipEquipAction()
    assert planned_equipment(policy, replace(state, inventory=("斩首行动",))) == cw.SkipEquipAction()
    assert planned_equipment(policy, replace(full, reforge_charges=2)) == cw.ReforgeItemAction("斩首行动", min_charges=2)
    for other in ("蓝钻", "折叠小刀"):
        assert planned_equipment(policy, replace(full, inventory=("斩首行动", other),
                                                     reforge_charges=2)) == cw.ReforgeItemAction(other)
    prep_state = prep(full.board, worn_gear=full.worn_gear, inventory_items=("高周波电锯",))
    assert herta._blocked_loadout(prep_state, full.board, {}) == full.board.field[0]
    assert herta._blocked_loadout(replace(prep_state, inventory_items=()), full.board, {}) is None
    policy.reset_match()
    assert planned_equipment(policy, replace(state, inventory=("斩首行动",))).item == "斩首行动"


@pytest.mark.parametrize("diamond", ("蓝钻", "红钻"))
def test_supply_keeps_visible_diamond_unless_emblem_shortage_is_unsatisfied(diamond):
    policy = herta.HertaAutonomousStrategy()
    cards = (cw.DialogCard(1, "雪衣", supply_item="生命之花"), cw.DialogCard(2, "花火", supply_item=diamond))
    state = dialog("补给阶段", *cards, board=board(level=9), refresh_available=True)
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((2,))
    state = replace(state, inventory_items=("蓝钻",))
    assert policy.decide_dialog(state) == cw.RefreshDialogAction()
    knife = cw.DialogCard(3, "白露", supply_item="折叠小刀、光能电池")
    assert policy.decide_dialog(replace(state, cards=(*cards, knife))) == cw.SelectDialogIndicesAction((3,))
    assert policy.decide_dialog(replace(state, stage="3-2")) == cw.SelectDialogIndicesAction((1,))


def test_supply_prioritizes_giant_stars(policy):
    full = equip_state((), ("大黑塔", ("高周波电锯",) * 3))
    cards = tuple(cw.DialogCard(i, "白露", supply_item=item)
                  for i, item in enumerate(("红钻", "光能电池", "生命之花", "幸运星")))
    state = dialog("补给阶段", *cards, board=full.board, worn_gear=full.worn_gear)
    assert policy.decide_dialog(state) == cw.SelectDialogIndicesAction((0,))
    box = dialog("简易武装箱", cw.DialogCard(0, "生命之花"), cw.DialogCard(1, "幸运星"),
                 board=full.board, worn_gear=full.worn_gear, inventory_items=("红钻", "永动机"))
    assert policy.decide_dialog(box) == cw.SelectDialogIndicesAction((1,))


@pytest.mark.parametrize("title", ("补给阶段", "进阶武装箱"))
def test_third_supply_and_advanced_box_prefer_missing_regular_then_extra(title, policy):
    def choose(*items, stock=()):
        cards = tuple(cw.DialogCard(i, "白露", supply_item=item) if title == "补给阶段" else cw.DialogCard(i, item)
                      for i, item in enumerate(items))
        return policy.decide_dialog(dialog(title, *cards, stage="3-3", inventory_items=stock)).indices
    assert choose("火力风暴潮", "光能盾牌", "很硬的甲") == (2,)
    assert choose("火力风暴潮", "光能盾牌") == (1,)
    assert choose("火力风暴潮", "斩首行动") == (1,)
    assert choose("斩首行动", "光能盾牌", stock=("高周波电锯",) * 3) == (1,)


@pytest.mark.parametrize("stage,mode,confirmed,expected", [
    ("3-6", "normal", True, False), ("3-5", "normal", True, False), ("3-5", "overclock", False, False),
    ("3-5", "overclock", True, True), ("3-7", "normal", True, True),
])
def test_terminal_pairing_requires_final_battle_and_preserves_required_slot(stage, mode, confirmed, expected):
    policy = herta.HertaAutonomousStrategy()
    state = equip_state(("量产型装甲", "生命之花"), ("白露", ("绝对热量", "胜利之旗")),
                        mode=mode, mode_confirmed=confirmed)
    state = replace(state, board=replace(state.board, stage=stage))
    assert planned_equipment(policy, state) == cw.SkipEquipAction()
    state = replace(state, before_battle=True)
    action = planned_equipment(policy, state)
    assert action == (cw.CraftEquipmentAction(("生命之花", "量产型装甲"), "痛觉阻断芯片")
                      if expected else cw.SkipEquipAction())
    assert planned_equipment(policy, replace(state, inventory=("光能电池", "生命之花"))) == cw.SkipEquipAction()
    blocked = replace(state, unavailable_actions=frozenset({("craft", "痛觉阻断芯片")}))
    assert planned_equipment(policy, blocked) == cw.SkipEquipAction()


def test_terminal_solver_prioritizes_one_regular_over_two_other_products():
    state = equip_state(("生命之花", "量产型装甲", "和平手枪", "光能电池"),
                        ("知更鸟", ()), ("白露", ()), ("千冶·刃", ()))
    # 芯片与另两件配方争花和甲，电池与手枪无法给当前阵容穿戴。
    targets = {s.unit.name: s for s in state.board.field}
    assert herta._terminal_pairs(state, Counter(state.inventory), targets, dict.fromkeys(targets, ())) == (
        ("白露", "痛觉阻断芯片"),)


@pytest.mark.parametrize("stage,mode", [("3-7", "normal"), ("3-5", "overclock")])
def test_driver_terminal_pairing_uses_all_four_parts_then_advances(monkeypatch, stage, mode):
    task = SimCurrencyWars(mode)
    task.mode_confirmed = True
    task.board = finalized_board(snow=True, level=9, stage=stage, gold=0)
    task.inventory = ["量产型装甲", "和平手枪", "和平手枪", "折叠小刀"]
    task.pointer_parked_stage = stage
    task.deferred_operations.add((stage, "商店"))
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    assert task._run_autonomous_prepare(task.screen(cw.Page.BOARD)).page == cw.Page.BATTLE
    assert not task.inventory and task.events[-1] == "advance"
    assert {e[1] for e in task.events if e[0] == "craft"} == {"未唱名面具", "武器大师"}
    assert "未唱名面具" in task.loadouts["知更鸟"]
    assert any("武器大师" in task.loadouts.get(n, ()) for n in herta.FLEX_OWNERS)


def test_driver_reforges_advanced_stock_last_and_preserves_acquisition_history(monkeypatch):
    task = SimCurrencyWars("normal")
    task.inventory = ["火力风暴潮", "杀红眼"]
    task.furnace_charges = 2
    monkeypatch.setattr(runtime, "cfg", SimpleNamespace(currencywars_fast_mode=False))
    task._run_autonomous_inventory_equip(task.screen(cw.Page.BOARD), task.board)
    assert task.furnace_charges == 1 and ("reforge", "火力风暴潮") in task.events
    assert "杀红眼" in task.inventory
    assert task.autonomous_strategy.basic_spent == Counter({"折叠小刀": 1, "轮滑鞋": 1})


def test_supply_reads_both_diamond_icons_and_combined_text():
    image = Image.new("RGB", (1920, 1080))
    patterns = dict(ui._equipment_icon_patterns()[0])
    for name, y in (("红钻", 630), ("蓝钻", 730)):
        image.paste(Image.fromarray(patterns[name][0]), (600, y))
    frame = ui.Frame(image, (ui.Label("白露", (605, 566)), ui.Label("花火", (960, 566)),
                             ui.Label("蓝钻、生命之花", (960, 695))))
    cards = frame.supply_cards((605, 960), detailed=True, equipment_icons=("红钻", "蓝钻"))
    assert [set(item.split("、")) for _, item, _ in cards] == [{"蓝钻", "红钻"}, {"蓝钻", "生命之花"}]


def test_terminal_waits_for_shop_and_uses_held_parts_before_smelting():
    policy = herta.HertaAutonomousStrategy()
    b = finalized_board(snow=True, level=9, stage="3-7", gold=0)
    state = prep(b, inventory_items=("火力风暴潮", "量产型装甲", "生命之花"), reforge_charges=2)
    assert policy.decide_prep(state) == cw.OpenShopAction()
    state = replace(state, deferred_ops=frozenset(("商店",)))
    assert policy.decide_prep(state) == cw.RunEquipAction(before_battle=True)
    equip = cw.InventoryEquipSnapshot(b, state.inventory_items, reforge_charges=2, before_battle=True)
    assert planned_equipment(policy, equip).result == "痛觉阻断芯片"
    assert planned_equipment(policy, replace(equip, inventory=("火力风暴潮",))) == cw.ReforgeItemAction(
        "火力风暴潮", min_charges=2)


def test_transfer_does_not_override_advanced_assignment_or_smelt_status():
    policy = herta.HertaAutonomousStrategy()
    policy.record_sale("赛飞儿", "千冶·刃", ("追逐星辰", "火力风暴潮", "流星飞翼"))
    assert policy.inherited_gear == {"千冶·刃": ["追逐星辰"]}
    state = equip_state(("火力风暴潮", "流星飞翼"), ("千冶·刃", ()), ("花火", ()))
    assert planned_equipment(policy, state) == cw.EquipInventoryItemAction(state.board.field[1], "流星飞翼")
