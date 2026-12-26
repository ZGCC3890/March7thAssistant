"""货币战争入画奇航的策略、画面判定与流程模拟。"""

from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import re
import zlib

import cv2
import numpy as np
from PIL import Image, ImageDraw
import pytest

from module.automation.automation import Automation
from module.automation.input_base import begin_input_dispatch
from module.screen.screen import Screen
from tasks.weekly.currency_wars_strategies import _workflow as task
from tasks.weekly.currency_wars_strategies import _facts as facts
from tasks.weekly.currency_wars_strategies import _anaxa_serval_policy as lineup_policy
from tasks.weekly.currency_wars_catalog import HIGH_HERTA
from tasks.weekly import currency_wars_catalog as registry
from tasks.weekly import currency_wars_driver as model
from tasks.weekly.currency_wars_strategies import _formation as formation
from tasks.weekly.currency_wars_strategies import _default_policy as visual_policy
from tasks.weekly.currency_wars_strategies import _shop as shop_rules
from tasks.weekly import currency_wars_ui as ui
from tasks.weekly import currency_wars_s2_card_catalog as s2_catalog
from tasks.weekly.currency_wars_ui import Frame, Label, Page
from utils.pause import RunStopRequested

def firefly_frame(image, rows):
    options = registry.load_strategy(registry.HIGH_FIREFLY).FireflyRunner.frame_options
    return ui.Frame(image, rows, options=options)


CANVAS = Image.new("RGB", (1920, 1080), (35, 30, 74))


@pytest.mark.parametrize("scale", (52, 54, 55, 56, 58, 60, 62, 64, 67, 68, 72))
def test_s2_extra_atlas_icons_stay_distinct_in_inventory_crops(scale):
    samples = ui.inventory_art()
    assert len(samples) == 19
    for name, art in samples.items():
        icon = cv2.resize(art, (scale, scale), interpolation=cv2.INTER_AREA)
        start = (scale - 48) // 2
        assert ui.equipment_name(icon[start:start + 48, start:start + 48], extended=True) == name
        image = CANVAS.copy()
        image.paste(Image.fromarray(icon), (1844 - scale // 2, 248 - scale // 2))
        for frame_type in (Frame, firefly_frame):
            frame = frame_type(image, ())
            assert frame.equipment_icon(1844, 248) == name


def test_s2_inventory_templates_keep_the_standard_equipment_atlas_distinct():
    assert len(set(ui.EQUIPMENT_NAMES)) == 120
    assert len(ui.EQUIPMENT_PRIVILEGED) == 36
    assert "财富宝钻" in ui.EQUIPMENT_NAMES
    for name in ui.EQUIPMENT_NAMES:
        tiles = ui.equipment_art()[name]
        assert len(tiles) == 3
        for tile in tiles:
            assert tile.shape == (40, 40, 3) and tile.any()
            result = ui.equipment_name(tile, extended=name == "财富宝钻", privileged=name in ui.EQUIPMENT_PRIVILEGED)
            assert result == (None if name in ui.INDISTINGUISHABLE_EMBLEMS else name)


def test_s2_aoe_emblem_from_live_inventory(monkeypatch):
    image = CANVAS.copy()
    with Image.open(Path(__file__).with_name("fixtures") / "currency_wars_aoe_emblem.png") as icon:
        image.paste(icon, (1809, 365))
    for frame_type in (Frame, firefly_frame):
        frame = frame_type(image, ())
        monkeypatch.setattr(frame, "_finished_icon", Mock(side_effect=AssertionError("实机星徽应直接命中")))
        assert frame.equipment_icon(1844, 402) == "群攻星徽"


def test_aoe_emblem_needs_its_symbol_even_when_the_frame_matches():
    name = "群攻星徽"
    icon = ui.equipment_art()[name][0].copy()
    assert ui.scaled_equipment_name(cv2.resize(icon, (48, 48)), (name,), (48,), 0.78, 0.10) == name
    icon[13:27, 13:27] = icon[12, 20]
    assert ui.equipment_name(icon, detailed_art=True) is None
    assert ui.scaled_equipment_name(cv2.resize(icon, (48, 48)), (name,), (48,), 0.78, 0.10) is None


def test_live_inventory_column_names_and_empty_backgrounds():
    image = CANVAS.copy()
    with Image.open(Path(__file__).with_name("fixtures") / "currency_wars_inventory_column.png") as strip:
        image.paste(strip, (1804, 208))
    frame = Frame(image, ())
    names = [frame.equipment_icon(1844, 248 + 77 * row) for row in range(6)]
    assert names == ["轮滑鞋", "以太钻头", "武器大师", "生命之环", None, None]


@pytest.mark.parametrize("names", (ui.EQUIPMENT_BASIC, ui.EQUIPMENT_ADVANCED, ui.EQUIPMENT_EMBLEM,
                                   ui.EQUIPMENT_PRIVILEGED, ("财富宝钻",)))
def test_catalog_equipment_in_both_strategy_frames(names):
    frames = (ui.Frame, firefly_frame)
    for name in names:
        art = ui.equipment_art()[name][0]
        point = (1844, 248)
        image = CANVAS.copy()
        image.paste(Image.fromarray(cv2.resize(art, (48, 48), interpolation=cv2.INTER_AREA)), (1820, 224))
        privileged = name in ui.EQUIPMENT_PRIVILEGED
        labels = (ui.Label("特权", point),) if privileged else ()
        for frame_type in frames:
            frame = frame_type(image, labels)
            if name in ("护盾星徽", "守护星徽"):
                assert frame.equipment_icon(*point) is None
                frame.labels = (Label(name, point),)
            assert frame.equipment_icon(*point) == name
            if privileged:
                unlabeled = frame_type(image, ())
                assert unlabeled.equipment_icon(*point) == name


@pytest.mark.parametrize("name", ("以牙还牙甲", "步步生花", "自适应外骨骼"))
def test_s2_retired_privileges_keep_only_the_ordinary_item(name):
    assert name in ui.EQUIPMENT_NAMES and name + "·特权" not in ui.OBSERVED_ITEMS
    point = (1844, 248)
    label = Label(name, point)
    assert ui.reward_equipment_label(label, "特权武装箱") == label
    frame = Frame(CANVAS, (label, Label("特权", point)))
    assert frame.equipment_icon(*point) is None
    frame.labels = (Label(name + "·特权", point),)
    assert frame.equipment_icon(*point) is None
    card = Label(name, (700, 315))
    frame.labels = (card, Label("查看详情", (700, 380)),
                    Label(name + "·特权", (960, 315)), Label("查看详情", (960, 380)))
    assert frame.item_cards() == frame.s2_consumable_reward_cards() == (card,)


@pytest.mark.parametrize(("size", "point"), ((68, (1646, 817)), (70, (1844, 248))))
def test_visible_v_confirms_privilege_at_live_slot_size(size, point):
    name = "光速螺旋桨"
    for expected in (name, name + "·特权"):
        art = ui.equipment_art()[expected][0]
        icon = Image.fromarray(cv2.resize(art, (size, size)))
        image = CANVAS.copy()
        image.paste(icon, (point[0] - size // 2, point[1] - size // 2))
        frame = Frame(image, ())
        if point[1] == 817:
            assert frame.equipped_names() == (expected,)
        else:
            assert frame.equipment_icon(*point) == expected
        frame.labels = (Label(name, point),)
        assert frame.equipment_icon(*point) == expected


def test_same_slot_equipment_text_disambiguates_identical_art_and_conflicts():
    point = (1844, 248)
    neighbor = (1844, 325)
    frame = Frame(CANVAS, (Label("守护星徽", point), Label("特权", neighbor)))
    assert frame.equipment_icon(*point) == "守护星徽"
    assert frame.equipment_icon(*neighbor) is None
    frame.labels = (Label("碎星斩舰刀", point), Label("特权", point))
    assert frame.equipment_icon(*point) == "碎星斩舰刀·特权"
    frame.labels += (Label("光能盾牌", point),)
    assert frame.equipment_icon(*point) is None


@pytest.mark.parametrize("title", ("特权武装箱", "阿哈·特权武装箱", model.PRIVILEGE_CARD, "进阶武装箱"))
def test_equipment_reward_uses_the_visible_box_type(title):
    card = Label("碎星斩舰刀", (906, 316), 0.9)
    expected = card.text if title == "进阶武装箱" else "碎星斩舰刀·特权"
    assert ui.reward_equipment_label(card, title) == replace(card, text=expected)


@pytest.mark.parametrize(("name", "filename"), (
    ("生命之环", "s2_live_life_ring.png"),
    ("掩体生成枪", "s2_live_cover_generator.png"),
    ("信心注入器", "s2_live_confidence_injector.png"),
))
def test_live_s2_equipment_crops_keep_their_names(name, filename):
    icon = ui.template(f"screen/currency_wars/{filename}")
    image = CANVAS.copy()
    image.paste(Image.fromarray(icon), (1646 - icon.shape[1] // 2, 817 - icon.shape[0] // 2))
    frame = Frame(image, ())
    assert frame.equipped_names() == (name,)


def test_inventory_icon_centers_preserve_action_points_and_tracking_shift():
    for shift in (0, 23):
        for column, cx in ((1844, 1845), (1767, 1766), (1766, 1766)):
            assert [ui._inventory_icon_center(column, 248 + shift + 77 * row) for row in range(6)] == [
                (cx, y + shift) for y in (248, 325, 402, 478, 555, 632)]
    assert ui._inventory_icon_center(1844, 163) == (1844, 163)
    assert ui._inventory_icon_center(1646, 817) == (1646, 817)
    assert ui.INVENTORY_COLUMNS[:2] == (1844, 1766)


def test_red_diamond_centered_crop_and_old_live_template_are_both_recognized():
    art = ui.template("screen/currency_wars/s2_red_diamond.png")
    centered = cv2.resize(art, (69, 69), interpolation=cv2.INTER_AREA)[10:58, 10:58]
    original = ui.template("screen/currency_wars/s2_live_red_diamond.png")
    patterns = dict(ui._equipment_icon_patterns()[0])[ui.RED_DIAMOND]
    for crop in (centered, original):
        expected = cv2.resize(crop, (40, 40), interpolation=cv2.INTER_AREA)
        assert any(np.array_equal(expected, template) for template in patterns)
        assert ui.equipment_name(crop, extended=True) == ui.RED_DIAMOND


@pytest.mark.parametrize("name, file", (
    (ui.RED_DIAMOND, "s2_live_red_diamond.png"),
    (ui.BLUE_DIAMOND, "s2_live_blue_diamond.png"),
    (ui.ROASTED_SWEET_POTATO, "s2_live_roasted_sweet_potato.png"),
))
@pytest.mark.parametrize("dx, dy", ((1, 1), (2, -1), (0, 8)))
def test_inventory_extra_icon_offsets_in_both_strategies(name, file, dx, dy):
    icon = ui.template(f"screen/currency_wars/{file}")
    image = CANVAS.copy()
    image.paste(Image.fromarray(icon), (1845 + dx - 24, 632 + dy - 24))
    for frame_type in (Frame, firefly_frame):
        frame = frame_type(image, ())
        assert frame._nearby_equipment_art(1845, 632) == name
        assert frame.equipment_icon(1844, 633) == name


def test_inventory_extra_icon_rechecks_threshold_and_competing_scores(monkeypatch):
    # 输入为归一化向量，点积就是对应模板得分。把两个近似候选放在不同位置。
    monkeypatch.setattr(ui, "_offset_icon_vectors", lambda: (
        (ui.RED_DIAMOND, np.array([[1., 0.]])), (ui.BLUE_DIAMOND, np.array([[0., 1.]]))))
    confirm = Mock(return_value=ui.RED_DIAMOND)
    monkeypatch.setattr(ui, "equipment_name", confirm)

    def check(red, blue, ordinary):
        return ui._offset_extra_icon(["left", "right"], np.array([[red, 0.], [0., blue]]), ordinary)

    assert check(.749, .1, .1) is None
    assert check(.85, .78, .1) is None
    assert check(.85, .1, .74) is None
    confirm.assert_not_called()
    assert check(.75, .1, .1) == ui.RED_DIAMOND
    confirm.assert_called_once_with("left", extended=True)
    confirm.return_value = "生命之花"
    assert check(.9, .1, .1) is None


@pytest.mark.parametrize("offset", ((-2, 0), (2, 0), (0, -2), (0, 2), (0, -8), (0, 8), (1, -1), (-1, 2)))
def test_equipment_icon_checks_pure_axis_offsets(offset):
    image = CANVAS.copy()
    x, y = 1646, 817
    dx, dy = offset
    image.paste(Image.fromarray(cv2.resize(ui.equipment_art()["流星飞翼"][0], (48, 48))),
                (x + dx - 24, y + dy - 24))
    assert Frame(image, ()).equipment_icon(x, y) == "流星飞翼"


@pytest.mark.parametrize("strategy", tuple(registry.catalog()))
def test_each_strategy_reads_both_live_worn_propellers(strategy, monkeypatch):
    image = CANVAS.copy()
    with Image.open(Path(__file__).with_name("fixtures") / "currency_wars_worn_propellers.png") as pair:
        image.paste(pair.crop((0, 0, 72, 72)), (1646 - 36, 781))
        image.paste(pair.crop((72, 0, 144, 72)), (1819 - 36, 781))
    runner = registry.load_strategy(strategy).RUNNER()
    runner.configured_strategy = strategy
    runner._set_strategy_for_mode("normal")
    observation = task.io.Observation(image, (), 0, 0)
    monkeypatch.setattr(task.io.CurrencyWarsIO, "read_screen", staticmethod(lambda: observation))
    assert runner._capture().equipped_names() == ("光速螺旋桨", "光速螺旋桨")


@pytest.mark.parametrize("lift", (0, 12))
@pytest.mark.parametrize("distance", (38, 39, 50, 51))
def test_phase2_cost_tolerance_and_raised_card(lift, distance):
    image = CANVAS.copy()
    x, y = 745, 405
    color = (44, 130 + distance, 121)
    image.paste(color, (x - 40, y + 50 - lift, x + 38, y + 52 - lift))
    card = model.Slot("front", 0, (x, y), True)
    default = Frame(image, ())
    strict = Frame(image, (), options=ui.FrameOptions(strict_card_cost=True))
    assert default.card_cost(card) == (2 if distance <= 50 else None)
    assert strict.card_cost(card) == (2 if distance <= 38 else None)


@pytest.mark.parametrize("lift", (0, 12))
@pytest.mark.parametrize("case,expected", (("gradient", 7), ("reversed", None), ("left_only", None), ("purple", 4)))
def test_aha_board_cost_reads_gradient_on_both_edges(lift, case, expected):
    image = CANVAS.copy()
    x, y = ui.BENCH_POINTS[3]
    # 权柄选择画面中间卡片底栏的三行实测值，左右分别取中位数。
    rows = [((202, 112, 228), (232, 79, 135)), ((211, 110, 234), (224, 74, 126)),
            ((213, 119, 232), (218, 85, 131))]
    for row, (left, right) in enumerate(rows, y + 51 - lift):
        if case == "reversed":
            left, right = right, left
        elif case == "purple":
            left = right = (143, 109, 248)
        image.paste(left, (x - 40, row, x - 24, row + 1))
        if case != "left_only":
            image.paste(right, (x + 23, row, x + 38, row + 1))
    frame = Frame(image, (), options=ui.FrameOptions(strict_card_cost=True))
    assert frame.card_cost(model.Slot("bench", 3, (x, y), True)) == expected


@pytest.mark.parametrize("world", [registry.HIGH_HERTA, registry.HIGH_FIREFLY], indirect=True)
def test_board_cost_reads_colors_only_for_aha(world, monkeypatch):
    runner = world.war
    runner._set_strategy_for_mode(runner.mode)
    names = ("流萤", "花火", "丹恒饮月", "星神★阿哈", "星神★阿哈", "星神☆阿哈", "新角色")
    slots = tuple(slot("bench", i, occupied=True) for i in range(len(names)))
    read = Mock(side_effect=[4, 7, None])
    frame = page(Page.BOARD, stage="2-3", gold=20, capacity=(0, 8), experience=None, level=8, squad_health=93,
                 card_role=lambda _: (True, False), card_equipment=lambda _: 0, card_cost=read)
    monkeypatch.setattr(runner, "_board_layout", lambda f, **kw: (f, slots))
    monkeypatch.setattr(runner, "_settle_identities", lambda f, cards, **kw: (f, cards))
    monkeypatch.setattr(runner, "_purchased_slot", lambda *a: None)
    monkeypatch.setattr(runner, "_cached_identity", lambda f, s: (None, names[s.index], True))
    monkeypatch.setattr(runner, "_card_stars", lambda f, s: 1)
    _, result = task.StrategyRunner._read_board(runner, frame)
    assert tuple(s.unit.cost for s in result.slots) == (2, 2, 5, 4, 7, None, None)
    assert [call.args[0] for call in read.call_args_list] == list(slots[3:6])


@pytest.mark.parametrize("case", ("single", "split", "tie"))
def test_phase2_card_cost_needs_two_shared_rows_and_a_unique_peak(case):
    image = CANVAS.copy()
    x, y = 745, 405
    green, gold = (44, 130, 121), (209, 170, 79)
    height = 1 if case == "single" else 2
    image.paste(green, (x - 40, y + 50, x - 24, y + 50 + height))
    start = y + (52 if case == "split" else 50)
    image.paste(green, (x + 23, start, x + 38, start + height))
    if case == "tie":
        image.paste(gold, (x - 40, y + 52, x + 38, y + 54))
    for options in (None, ui.FrameOptions(strict_card_cost=True)):
        assert Frame(image, (), options=options).card_cost(model.Slot("front", 0, (x, y), True)) is None


@pytest.mark.parametrize("background", (20, 210))
def test_large_gold_pickup_does_not_require_glow(monkeypatch, background):
    image = Image.new("RGB", (1920, 1080), (background,) * 3)
    ImageDraw.Draw(image).ellipse((1450, 126, 1538, 214), fill=(249, 187, 43))
    frame = Frame(image, ())
    frame._timed_gift_position = None
    crops = []
    crop = frame.crop
    monkeypatch.setattr(frame, "crop", lambda area: crops.append(area) or crop(area))
    assert not frame.reward_orbs()
    assert crops == [(1229, 156, 1670, 511)]
    pickup = ((1494, 177),)
    assert frame.reward_orbs(include_large=True) == pickup
    assert frame.opening_orbs() == ()
    assert frame.large_gold_orbs == pickup


@pytest.mark.parametrize("red_frame", (True, False))
def test_phase2_gear_overlay_requires_matching_texture_and_evidence(red_frame):
    name, height, origin = (("firefly_blade_gear.png", 64, (655, 451)) if red_frame
                            else ("firefly_sparkle_gear.png", 105, (600, 460)))
    card = model.Slot("front", 0, (745, 405), True)
    frames = []
    with Image.open(Path(__file__).parent / "fixtures" / name) as strip:
        for row in range(2):
            image = CANVAS.copy()
            image.paste(strip.crop((0, height * row, strip.width, height * (row + 1))), origin)
            frames.append(Frame(image, ()))
    before, now = (frame.gear_icon_marks(card, 3) for frame in frames)
    assert all(mark.shape == (12, 16, 3) for mark in now)
    assert not ui.same_gear_marks(now, before)
    frame = frames[1]
    if red_frame:
        frame.blade_empowered = lambda _: True
        assert frame.worn_icons_match(card, now, before)
        assert not frame.worn_icons_match(card, (now[0], now[2], now[1]), before)
    else:
        assert not frame.worn_icons_match(card, now, before)


def test_phase2_gear_thresholds_do_not_accept_featureless_occlusion():
    mark = np.full((12, 16, 3), 80, dtype=np.uint8)
    assert ui.same_gear_marks((mark,), (mark + 3,))
    assert not ui.same_gear_marks((mark,), (mark + 4,))
    assert not ui.same_gear_marks((mark,), (mark + 4,), occluded=True)
    mark[:6] = 135
    assert ui.same_gear_marks((mark,), (mark + 45,), occluded=True)
    assert not ui.same_gear_marks((mark,), (mark + 46,), occluded=True)


def test_synthesis_preview_is_always_a_separate_page():
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    for x, color in ((1600, (240, 75, 75)), (1715, (70, 190, 95))):
        draw.rectangle((x - 46, 690, x + 46, 730), fill=(240, 240, 240))
        draw.rectangle((x - 10, 702, x + 10, 718), fill=color)
    rows = labels(("备战阶段", 402, 48), ("2-7", 401, 83), ("商店", 1620, 977),
                  ("前台区域", 950, 315), ("后台区域", 950, 578))
    default = Frame(image, rows)
    assert default.page == Page.INVENTORY_CRAFT
    assert default.inventory_craft_buttons == ((1600, 710), (1715, 710))


def test_phase2_unknown_inventory_cells_keep_occupancy_and_compare_original_icon():
    x, y = ui.EXPANDED_INVENTORY_COLUMNS[0], 248

    def observed(delta, *, texture=True, present=True):
        image = CANVAS.copy()
        if texture:
            image.paste((140 + delta,) * 3, (x - 19, y - 20, x, y + 14))
            image.paste((50 + delta,) * 3, (x, y - 20, x + 16, y + 14))
        for dx in (-27, 27):
            image.paste((175, 100, 83), (x + dx - 2, y - 28, x + dx + 3, y - 23))
        frame = Frame(image, ())
        frame.inventory_items = lambda: ((x, y),) if present else ()
        frame.spare_inventory_items = lambda: ()
        frame.equipment_icon = lambda *_: None
        frame.consumable_positions, frame.smelting_furnace = {}, None
        return frame

    original = observed(0)
    assert original.inventory_cells == (model.InventoryCell((x, y), True, None, True, True),)
    assert observed(8).same_inventory_item((x, y), original)
    assert not observed(9).same_inventory_item((x, y), original)
    assert not observed(0, present=False).same_inventory_item((x, y), original)
    flat = observed(0, texture=False)
    assert flat.inventory_cells == (model.InventoryCell((x, y), True),)
    assert not flat.same_inventory_item((x, y), flat)


def test_herta_lower_craft_prompt_is_detected_without_the_stage_number():
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    for x, color in ((1600, (240, 75, 75)), (1717, (70, 190, 95))):
        draw.rectangle((x - 46, 790, x + 46, 830), fill=(240, 240, 240))
        draw.rectangle((x - 10, 802, x + 10, 818), fill=color)
    frame = Frame(image, (Label("备战阶段", (286, 72)),))
    assert frame.stage is None
    assert frame.page == Page.INVENTORY_CRAFT
    assert frame.inventory_craft_prompt[:2] == ((1600, 810), (1717, 810))


def test_herta_inventory_uses_the_visible_left_icon_when_one_frame_edge_is_occluded(monkeypatch):
    frame = page(Page.BOARD)
    right = tuple((1844, 248 + 77 * i) for i in (0, 1, 3, 4, 5))
    monkeypatch.setattr(frame, "inventory_items", lambda: right)
    monkeypatch.setattr(frame, "_inventory_cell", lambda *_: False)
    monkeypatch.setattr(frame, "_inventory_cell_edges", lambda x, y: (0, 0.8) if y == 248 else (0, 0))
    monkeypatch.setattr(frame, "equipment_icon", lambda x, y: "星航履" if x in (1766, 1767) and y == 248 else None)
    assert frame.inventory_equipment() == (*((point, None) for point in right), ((1767, 248), "星航履"))
    assert frame.visible_inventory_equipment() == (*((point, None) for point in right), ((1766, 248), "星航履"))


def labels(*entries):
    return tuple(Label(text, (x, y)) for text, x, y in entries)


def page(kind, *entries, **properties):
    frame = Frame(CANVAS, labels(*entries))
    frame.__dict__.update(page=kind, **properties)
    if "offers" in properties:
        # 直接注入货架的流程测试不含像素，模拟同一栏的独立报价。
        frame._local_shop_price = lambda col, **_: next((o.cost for o in frame.offers if o.column == col), None)
    return frame


def enable_investment_confirm(frame):
    x, y = frame.investment_confirm().point
    frame.image = frame.image.copy()
    ImageDraw.Draw(frame.image).rectangle((x - 57, y - 10, x + 57, y + 10), fill=(235, 235, 235))
    return frame


def slot(zone, index, unit=None, *, occupied=False):
    return model.Slot(zone, index, (735 + index * 140, {"front": 405, "back": 670, "bench": 910}[zone]),
                       occupied or unit is not None, unit)


def halo_selection(target):
    return task.HaloSelection("2-7", ((target, np.zeros((61, 60, 3), dtype=np.uint8)),))


def match_halo_at(monkeypatch, frames, point):
    for frame in frames:
        monkeypatch.setattr(frame, "halo_portrait_scores", lambda points, _: tuple(float(p == point) for p in points))


CORE = model.Unit("那刻夏", True, False, 2, equipment=0)
BAILU = model.Unit("白露", False, True, 1)
CER = model.Unit("刻律德菈", False, True, 1)
FILLER = model.Unit("瓦尔特", True, True, 1)
EVERNIGHT = model.Unit("长夜月", True, True, 2, output=True, equipment=0)


def board(*slots, **kwargs):
    defaults = dict(stage="1-3", gold=16, hp=75, used=2, capacity=3, level=3, exp=(0, 4), slots=slots)
    return model.Board(**(defaults | kwargs))


def test_same_stage_does_not_fill_unread_level(world, monkeypatch):
    team = board(exp=(2, 8))
    war = world.war
    war.last_board = team
    card = slot("bench", 0)
    frame = page(Page.BOARD, stage=team.stage, capacity=(0, 3), level=None, experience=(6, 8), gold=10)
    monkeypatch.setattr(war, "_board_layout", lambda f, **kw: (f, (card,)))
    monkeypatch.setattr(war, "_settle_identities", lambda f, slots, **kw: (f, slots))
    assert war._read_board(frame)[1].level is None


@pytest.mark.parametrize("exp, purchases", (
    (None, 0), ((-1, 4), 0), ((0, 0), 0), ((5, 4), 0), ((4, 4), 0),
    ((0, 8), 2), ((3, 8), 2), ((4, 8), 1), ((7, 8), 1),
))
def test_phase2_experience_purchases_reuses_board_rule(exp, purchases):
    assert facts.experience_purchases(exp) == board(exp=exp).purchases_to_level == purchases


def test_phase2_recipe_multiset_needs_both_items_and_preserves_multiplicity():
    for parts in model.S2_RECIPES:
        assert facts.recipe_matches(parts, parts[::-1])
        assert not facts.recipe_matches(parts, parts[:1])
        assert not facts.recipe_matches(parts, (*parts, parts[0]))
        assert not facts.recipe_matches(parts, (parts[0], None))
    assert not facts.recipe_matches(("轮滑鞋", "轮滑鞋"), ("轮滑鞋", "以太钻头"))


@pytest.mark.parametrize("status, expected", (
    ("有商品可购买", True), ("品可购买", True), ("×20", True), ("X1", True),
    ("×0", False), ("20", False), ("已售罄", False),
))
def test_phase2_rail_entry_requires_board_and_purchase_evidence(status, expected):
    rows = (("打开商店", 550, 282), (status, 558, 312 if status[-1].isdigit() else 352))
    assert bool(page(Page.BOARD, *rows).rail_entry()) is expected
    assert page(Page.SHOP, *rows).rail_entry() is None
    assert page(Page.BOARD, ("商店", 550, 282), rows[1]).rail_entry() is None


@pytest.mark.parametrize("balance", (0, 20, None))
def test_phase2_rail_catalog_keeps_original_column_currency_and_missing_quotes(balance):
    details = tuple(("详情", x, 442) for x in ui.RAIL_COLUMNS)
    rows = (("累计消耗解锁", 1552, 333), ("轮滑鞋", 498, 382), ("20", 634, 382),
            ("已售罄", 760, 382), ("员工投影仪", 1010, 382), ("60", 1135, 382), ("好运令牌", 1280, 382))
    if balance is not None:
        rows += ((str(balance), 637, 109),)
    assert page(Page.RAIL_SHOP, *rows).rail_catalog is None
    catalog = page(Page.RAIL_SHOP, *details, *rows).rail_catalog
    assert catalog == model.RailCatalog("开拓力", balance, (
        model.RailOffer(0, "轮滑鞋", 20, (498, 382)), model.RailOffer(2, "员工投影仪", 60, (1010, 382)),
        model.RailOffer(3, "好运令牌", None, (1280, 382)),
    ))
    assert page(Page.BOARD, *details, *rows).rail_catalog is None


def test_phase2_halo_effects_are_optional_and_do_not_filter_by_gold():
    frame = page(Page.CHOICE, ("炼金术", 420, 430), ("额外收益", 420, 555),
                 ("未知词条", 1499, 430), ("占用两个上阵位置", 1499, 555),
                 ("免费刷新还剩2次", 900, 125))
    frame.review_names = False
    frame.read_local = Mock(return_value="0")
    frame.halo_effect_texts = Mock(wraps=frame.halo_effect_texts)
    default = facts.halo_options(frame, ui.HALO_OPTION_POINTS)
    assert not any(c.effect_text or c.uses_extra_capacity for c in default)
    frame.halo_effect_texts.assert_not_called()
    full = facts.halo_options(frame, ui.HALO_OPTION_POINTS, include_effects=True)
    frame.halo_effect_texts.assert_called_once_with()
    assert full[0].title == "炼金术" and "额外收益" in full[0].effect_text
    assert full[1].uses_extra_capacity and "占用两个上阵位置" in full[1].effect_text
    frame.read_local.assert_not_called()
    assert frame.halo_gold == 0 and frame.halo_refresh_status() == (0, 2)


def test_phase2_neutral_contracts_keep_existing_positional_arguments():
    card = slot("front", 0, FILLER)
    bench = slot("bench", 1)
    team = board(card, bench)
    offer = model.Offer("瓦尔特", 2, (640, 300), 0)
    assert not model.PrepSnapshot(team, "normal", 4).is_reward_node
    shop = model.ShopSnapshot(team, 2, (offer,), 3)
    assert shop.rail_catalog is None and not shop.unknown_columns
    buy = model.BuyShopOfferAction(offer, True)
    assert buy.merges and set(vars(buy)) == {"offer", "merges"}
    exp = model.BuyExpAction(2, True)
    assert exp.probe and exp.times == 2 and exp.quoted_price is exp.budget is None
    assert not exp.allow_single_extra_gold and not exp.allow_retry_once
    move = model.MoveUnitAction(card, bench, True, False, (), True)
    assert move.allow_core_withdrawal and not move.allow_same_star_equipped and move.halo_withdrawal is None
    sale = model.SellUnitAction(card, True, 1, True, "瓦尔特", True)
    assert sale.as_three_star_spare and sale.minimum_price == 1
    assert sale.special_name_once is sale.exact_price is sale.stage is None
    assert not hasattr(model.OverflowSellAction(card), "special_name_once")
    assert not model.DisassembleAction(card, bench, "瓦尔特").same_owner_refit
    equip = model.EquipInventoryItemAction(card, "生命之花")
    assert equip.acceptance is equip.source_cell is None and not equip.same_owner_refit
    assert equip.allow_retry_once and not equip.expected_worn
    assert model.CraftEquipmentAction(("轮滑鞋", "轮滑鞋"), "反重力皮靴").key == ("craft", "反重力皮靴")
    option = model.DialogCard(1, "名称", "效果", (1, 1), 2, False, "", False, True, 5)
    assert option.price == 5 and option.title
    dialog = model.DialogSnapshot(Page.CHOICE, "遭遇节点", team.stage, team, (option,))
    assert not dialog.mentor_candidates and dialog.refresh_remaining is dialog.learner is None
    assert not model.HaloTargetSnapshot(team.stage, team, (card,)).target_first
    assert not model.SelectHaloTargetAction(card).strict_identity
    assert not model.HaloSnapshot(team.stage, team, 5, card).target_verified
    assert not model.SelectHaloOptionAction(0, card, "旧环").strict_identity
    blade = model.BladeAuthorization(True, False)
    plan = model.BattlePlan(model.Lineup(("大黑塔",), (), (), (), frozenset()), True, "", "", "", blade)
    assert plan.blade.allowed_restore_items is None and not plan.return_to_prep_once
    assert replace(blade, allowed_restore_items=frozenset()).allowed_restore_items == frozenset()


def test_phase2_receipts_and_scoped_actions_preserve_unknowns_and_evidence():
    card = slot("bench", 1, FILLER)
    stage = "2-4"
    assert not vars(model.OpenShopAction())
    assert set(vars(model.BuyShopOfferAction(model.Offer("灵砂", 1, (200, 300), 0)))) == {"offer", "merges"}
    receipt = model.ShopPurchaseReceipt(stage, received_slot=card, same_column_restock=True)
    assert receipt.same_column_restock and receipt.received_slot == card
    exp = model.ExperienceReceipt(stage, 4, 5, 1, 8, 8, 8, (4, 12))
    assert exp.actual_cost - exp.quoted_price == 1 and exp.dispatched == 1
    assert model.ExperienceReceipt().actual_cost is None
    assert {state.name for state in model.EmblemResult} == {"APPLIED", "REFUSED", "UNCHANGED", "UNKNOWN"}
    for result in model.EmblemResult:
        emblem = model.EmblemReceipt(result, card, "击破星徽", stage, ("原格",))
        assert emblem.result is result and emblem.target == card and emblem.evidence == ("原格",)
    assert model.EmblemReceipt().result is None
    health = model.BattleHealth(3, stage, "2-5", 61, None)
    assert health.battle_id == 3 and health.hp_after is None
    assert isinstance(model.OpenRailShopAction(), model.PrepAction)
    assert isinstance(model.ExchangeRailOfferAction(), model.ShopAction)
    assert isinstance(model.RefreshEncounterAction(), model.DialogAction)
    assert isinstance(model.ReselectHaloTargetAction(card), model.HaloOptionAction)


@pytest.fixture
def world(monkeypatch, request):
    key = getattr(request, "param", registry.HIGH_ANAXA)
    if key in request.fixturenames:
        key = request.getfixturevalue(key)
    now = [0.0]
    cfg = SimpleNamespace(currencywars_type="normal", currencywars_rank_difficulty="current",
                          currencywars_fast_mode=False, currencywars_bonus_enable=False,
                          currencywars_strategy=key, save_timestamp=Mock(), currencywars_timestamp=1,
                          refresh_hour=4)
    cfg.get_value = lambda key, default=None: getattr(cfg, key, default)
    fake_auto = Mock()
    fake_auto.find_element.side_effect = lambda target, *args, **kwargs: (
        tuple(round(value * scale) for value, scale in zip(target[:2], (1920, 1080)))
        if isinstance(target, tuple) else None
    )
    fake_auto.get_single_line_text.return_value = None
    monkeypatch.setattr(task, "cfg", cfg)
    monkeypatch.setattr(task.io, "auto", fake_auto)
    monkeypatch.setattr(task, "get_ui_profile", lambda _: SimpleNamespace(name="pc_1080"))
    monkeypatch.setattr(task, "pause_ctl", Mock())
    monkeypatch.setattr(task.io, "pause_ctl", task.pause_ctl)
    monkeypatch.setattr(task, "Base", Mock())
    monkeypatch.setattr(task, "save_error_screenshot", Mock())
    fake_clock = SimpleNamespace(
        monotonic=lambda: now[0], time=lambda: 1794405000, sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
    )
    monkeypatch.setattr(task, "time", fake_clock)
    from tasks.weekly import weekly_reward as weekly_reward_mod
    monkeypatch.setattr(weekly_reward_mod, "auto", fake_auto)
    monkeypatch.setattr(weekly_reward_mod, "time", fake_clock)
    monkeypatch.setattr(weekly_reward_mod, "pause_ctl", task.pause_ctl)
    monkeypatch.setattr(weekly_reward_mod, "save_error_screenshot", Mock())
    monkeypatch.setattr(task.io, "time", task.time)
    module = registry.load_strategy(key)
    war = module.RUNNER()
    war.mode = "normal"
    if key == registry.HIGH_FIREFLY:
        war.configured_strategy = key
        war._set_strategy_for_mode(war.mode)
        assert isinstance(war.autonomous_strategy, module.FireflyAutonomousStrategy)
        assert war.lineup is war.equipment_focus is None
    return SimpleNamespace(war=war, auto=fake_auto, cfg=cfg, now=now)


def advance_test_board(world, frame):
    # 这些页面流程用例跳过读盘，出战仍须有同节点的人口证据。
    team = board(slot("front", 0, CORE), stage=frame.stage, used=1, capacity=3, lineup=world.war.lineup)
    frame.__dict__["capacity"] = (team.used, team.capacity)
    world.war.last_board = team
    return world.war._advance_board(frame, frame.board_advance)


def mock_lineup_board(monkeypatch, world, team, *frames):
    """模拟读盘同样保留本节点棋盘，供公共执行器出战前交叉核对。"""
    def read(frame, **kwargs):
        current = replace(team, gold=frame.gold if frame.gold is not None else team.gold, lineup=world.war.lineup)
        world.war.last_board = current
        return frame, current

    for frame in frames:
        frame.__dict__["capacity"] = (team.used, team.capacity)
        monkeypatch.setattr(frame, "slots", lambda: team.slots)
        monkeypatch.setattr(frame, "field_slots", lambda: tuple(s for s in team.slots if s.zone != "bench"))
    monkeypatch.setattr(world.war, "_read_board", read)


def drive(monkeypatch, world, initial, on_click=None, after_capture=None):
    state = SimpleNamespace(frame=initial, clicks=[], keys=[])
    def observe(*, until=None):
        world.war._check_budget()
        if after_capture is not None:
            after_capture(state)
        world.war.frame = state.frame
        return state.frame

    def click(point, *, press_duration):
        state.clicks.append((state.frame.page, point))
        if on_click is not None:
            return on_click(state, point) is not False
        return True

    monkeypatch.setattr(world.war, "_observe", observe)
    world.auto.click_element_with_pos.side_effect = click
    world.auto.press_key.side_effect = lambda key: state.keys.append((state.frame.page, key))
    observe()
    return state


@pytest.mark.parametrize("operation", ("confirm", "recover", "cancel_when_stage_unknown", "cancel_a820"))
@pytest.mark.parametrize("world", [HIGH_HERTA], indirect=True)
def test_inventory_craft_controls_work_while_stage_and_pixels_flicker(monkeypatch, world, operation):
    confirm = operation == "confirm"
    stage = "1-9"
    source, target = (1844, 248), (1844, 325)
    cancel, accept = (1600, 560), (1717, 560)
    parts = ("以太钻头", "量产型装甲")
    item = "闪光手榴弹"
    recipe = task.cw.Equipment(item, (parts[0], None) if confirm else parts)
    prompt = cancel, accept, recipe
    controls = dict(inventory_craft_buttons=prompt[:2], inventory_craft_prompt=prompt)
    shown = page(Page.INVENTORY_CRAFT, stage=stage, **controls)
    missing = page(Page.INVENTORY_CRAFT, stage=None, **controls)
    assert shown.action_context == missing.action_context == (Page.INVENTORY_CRAFT, None, None)
    before = page(Page.BOARD, stage=stage, capacity=(4, 6),
                  inventory_equipment=lambda: tuple(zip((source, target), parts)))
    result = page(Page.BOARD, stage=stage, capacity=(4, 6), inventory_equipment=lambda: ((source, item),))
    for f in (shown, missing, before):
        monkeypatch.setattr(f, "same_control", lambda *_: False)

    first_receipt = page(Page.BOARD, stage=stage, capacity=(4, 6), inventory_equipment=lambda: ((source, item),))
    def flicker(state):
        if state.frame is first_receipt:
            state.frame = result
        elif state.frame is result and confirm and not getattr(state, "received", False):
            state.received = True
            state.frame = first_receipt
        if state.frame in (shown, missing):
            state.frame = missing if state.frame is shown else shown

    def click(state, point):
        assert point == (accept if confirm else cancel)
        if confirm or len(state.clicks) == 2:
            state.frame = result

    initial = before if confirm else shown
    state = drive(monkeypatch, world, initial, click, flicker)
    if confirm:
        def drag(*_args, **_kwargs):
            state.frame = shown
            return True

        world.auto.drag_mouse.side_effect = drag
        b = board(stage=stage, used=4, capacity=6)
        world.war.read_inventory_cells = world.war.expanded_inventory = False
        action = task.cw.CraftEquipmentAction(parts, item, (source, target))
        assert world.war._board_pair(before, b, action) is result
        assert world.war.preparation_progress == 1
        assert world.auto.drag_mouse.call_args.kwargs == dict(duration=0.7, end_pause=0.35, take_screenshot=False)
    elif operation == "recover":
        assert world.war._recover_equipment_menu(stage) is result
        world.auto.drag_mouse.assert_not_called()
    elif operation == "cancel_a820":
        world.war.configured_strategy = registry.A820_ANAXA
        world.war._set_strategy_for_mode("normal", confirmed=True)
        assert world.war._close_inventory_craft(missing) is result
        world.auto.drag_mouse.assert_not_called()
    else:
        assert world.war.frame is missing
        assert world.war._close_inventory_craft(missing) is result
        world.auto.drag_mouse.assert_not_called()
    assert state.clicks == [(Page.INVENTORY_CRAFT, accept if confirm else cancel)] * (1 if confirm else 2)


@pytest.mark.parametrize("operation", (
    "confirm", "confirm_with_bad_stage", "cancel_with_bad_stage", "cancel_slow", "cancel_unreadable_icons",
))
@pytest.mark.parametrize("world", [HIGH_HERTA], indirect=True)
def test_herta_live_perpetual_motion_prompt_dispatches_a_click(monkeypatch, world, operation):
    stage = "2-7"
    source, target = (1844, 402), (1844, 556)
    battery = "光能电池"
    stock = ((source, battery), (target, battery))
    image = CANVAS.copy()
    fixture = Path(__file__).with_name("fixtures") / "currency_wars_perpetual_motion_prompt.png"
    with Image.open(fixture) as prompt:
        image.paste(prompt, (1588, 514))

    def modal(stage_text):
        frame = Frame(image, labels(("备战阶段", 469, 45), (stage_text, 469, 77)))
        assert frame.page == Page.INVENTORY_CRAFT
        return frame

    shown = modal(stage)
    misread = modal("2-1")
    cancel, accept = shown.inventory_craft_buttons
    assert abs(cancel[0] - 1706) <= 2 and abs(accept[0] - 1821) <= 2
    assert abs(cancel[1] - 634) <= 2 and abs(accept[1] - 634) <= 2
    if operation == "cancel_unreadable_icons":
        def unreadable_icon(*_):
            pytest.fail("取消合成前不应读取装备图标")

        monkeypatch.setattr(shown, "equipment_icon", unreadable_icon)
    else:
        _, _, recipe = shown.inventory_craft_prompt
        assert recipe.ingredients == (battery, battery)
        assert recipe.name in (None, "永动机")
    confirm = operation.startswith("confirm")
    target_button = accept if confirm else cancel
    before = page(Page.BOARD, stage=stage, capacity=(7, 7), inventory_equipment=lambda: stock)
    result_stock = ((target, "永动机"),) if confirm else stock
    result = page(Page.BOARD, stage=stage, capacity=(7, 7), inventory_equipment=lambda: result_stock)

    first_receipt = page(Page.BOARD, stage=stage, capacity=(7, 7), inventory_equipment=lambda: result_stock)
    def observe(state):
        if state.frame is first_receipt:
            state.frame = result
        elif state.frame is result and confirm and not getattr(state, "received", False):
            state.received = True
            state.frame = first_receipt
        if operation == "cancel_slow" and state.frame is shown:
            world.now[0] += 15
        if operation == "confirm_with_bad_stage" and state.frame is misread:
            world.now[0] += 8

    def click(state, point):
        assert point == target_button
        state.frame = result

    initial = before if confirm else shown
    state = drive(monkeypatch, world, initial, click, observe)
    if confirm:
        def drag(*_args, **_kwargs):
            state.frame = misread if operation == "confirm_with_bad_stage" else shown
            return True

        world.auto.drag_mouse.side_effect = drag
        b = board(stage=stage, used=7, capacity=7)
        world.war.read_inventory_cells = world.war.expanded_inventory = False
        action = task.cw.CraftEquipmentAction((battery, battery), "永动机", tuple(p for p, _ in stock))
        assert world.war._board_pair(before, b, action) is result
        assert world.war.preparation_progress == 1
    elif operation == "cancel_with_bad_stage":
        state.frame = misread
        assert world.war._recover_equipment_menu(stage) is result
    else:
        assert world.war._close_inventory_craft(shown) is result

    assert state.clicks == [(Page.INVENTORY_CRAFT, target_button)]


@pytest.mark.parametrize(("zone", "name"), (("front", "火花"), ("back", "刻律德菈")))
@pytest.mark.parametrize("world", [HIGH_HERTA], indirect=True)
def test_autonomous_wear_retries_only_with_unchanged_stock_and_recipient(monkeypatch, world, zone, name):
    unit = replace(CER, name=name, equipment=0)
    recipient = slot(zone, 1, unit)
    b = board(recipient, stage="2-7", used=1, capacity=8)
    item = "电磁弹射器"
    items = (((1844, 248), item),)

    def view(stock, count):
        return page(Page.BOARD, stage=b.stage, capacity=(b.used, b.capacity),
                    inventory_cells=tuple(task.cw.InventoryCell(p, True, n) for p, n in stock),
                    card_equipment=lambda _: count, locked_bench_slots=set(), black_hole_slots=set(),
                    slot_mark=lambda _: CANVAS, slot_occupied=lambda p: p == recipient.point,
                    slot_portrait_matches=lambda p, mark: p == recipient.point and mark is CANVAS,
                    same_control=lambda *_: False)

    before, after = view(items, 0), view((), 1)
    def reread(state):
        if world.auto.drag_mouse.call_count == 1:
            state.frame = view(items, 0)
    state = drive(monkeypatch, world, before, after_capture=reread)

    def drag(*_args, **_kwargs):
        if world.auto.drag_mouse.call_count == 2:
            state.frame = after
        return True

    world.auto.drag_mouse.side_effect = drag
    world.war.autonomous_strategy = Mock()
    monkeypatch.setattr(world.war, "_card_stars", lambda *_: unit.stars)
    action = task.cw.EquipInventoryItemAction(recipient, item, items[0][0])
    assert world.war._equip_directed(before, b, action, ()) is after
    assert world.auto.drag_mouse.call_count == 2
    assert all(call.kwargs == dict(duration=0.7, end_pause=0.35, take_screenshot=False)
               for call in world.auto.drag_mouse.call_args_list)


@pytest.mark.parametrize("world", [HIGH_HERTA], indirect=True)
@pytest.mark.parametrize("same_title", (False, True))
def test_autonomous_consecutive_boxes_reserve_choices_until_inventory_receipt(monkeypatch, world, same_title):
    war = world.war
    war.configured_strategy = HIGH_HERTA
    war._set_strategy_for_mode("normal")
    stage = "2-7"
    worn = ("高周波电锯",) * 3
    core = slot("front", 0, replace(CORE, name="大黑塔", equipment=3))
    war.last_board = board(core, stage=stage, used=1)
    war._remember_autonomous_worn(core, worn)
    war._observe_autonomous_inventory(stage, ("暗月之匙",), ((core.point, worn),))
    choices = ("轮滑鞋", 590, 336), ("和平手枪", 880, 336)
    first = page(Page.CHOICE, *choices, choice="简易武装箱", stage=stage)
    second_item = "生命之花" if same_title else "和平手枪"
    second_title = "简易武装箱" if same_title else "阿哈·简易武装箱"
    second = page(Page.CHOICE, choices[0], (second_item, 880, 336), choice=second_title, stage=None)
    restored = page(Page.BOARD, stage=stage)
    war.last_result_stage = stage
    routes = {(590, 336): second, (880, 336): restored}
    state = drive(monkeypatch, world, first, lambda s, p: setattr(s, "frame", routes[p]))

    assert war._run_autonomous_dialog(first) is second
    snapshot = war._autonomous_dialog_snapshot(second)
    assert snapshot.stage == "" and snapshot.inventory_items == ("暗月之匙",)  # 上次结算不能代替当前节点
    assert snapshot.worn_gear == ((core.point, worn),)
    assert not war.autonomous_strategy.basic_acquired["轮滑鞋"]
    assert snapshot.pending_reward_items == ("轮滑鞋",)
    assert war._run_autonomous_dialog(second) is restored
    assert state.clicks == [(Page.CHOICE, (590, 336)), (Page.CHOICE, (880, 336))]
    assert not war.autonomous_strategy.basic_acquired[second_item]
    for _ in range(2):
        war._observe_autonomous_inventory(stage, ("轮滑鞋", second_item), ((core.point, worn),))
        assert war.autonomous_strategy.basic_acquired["轮滑鞋"] == 1
        assert war.autonomous_strategy.basic_acquired[second_item] == 1
        assert not war._pending_reward_items


@pytest.mark.parametrize("world", [HIGH_HERTA], indirect=True)
def test_autonomous_supply_accounts_for_single_card_with_two_items_with_missing_ocr(monkeypatch, world):
    war = world.war
    war.configured_strategy = HIGH_HERTA
    war._set_strategy_for_mode("normal")
    stage = "1-9"
    centers = (605, 960, 1315)
    options = ((Label("白露", (605, 566)), "轮滑鞋、和平手枪", True), (Label("白露", (960, 566)), "轮滑鞋", True),
               (Label("知更鸟", (1315, 566)), "和平手枪", True))

    def supply(selected):
        return page(Page.CHOICE, (f"已选择{len(selected)}/1", 1683, 924), stage=stage, choice="补给阶段",
                    supply_layout=centers, supply_card_selected=selected.__contains__,
                    supply_cards=lambda _, **kwargs: tuple(opt for opt in options if opt[0].point[0] not in selected))

    war._supply_assets = ((), ())
    initial, first = supply(set()), supply({605})
    result = page(Page.BOARD, stage=stage)
    routes = {(605, 566): first, (1692, 984): result}
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", routes[p]))
    decide = war.autonomous_strategy.decide_dialog
    snapshots = []

    def track(snapshot):
        snapshots.append(snapshot)
        return decide(snapshot)

    monkeypatch.setattr(war.autonomous_strategy, "decide_dialog", track)
    assert war._run_autonomous_dialog(initial) is result
    assert state.clicks == [(Page.CHOICE, p) for p in routes]
    assert [snapshot.refresh_available for snapshot in snapshots] == [True, False]
    assert not snapshots[-1].attempted_indices
    assert not war.autonomous_strategy.basic_acquired
    assert war._pending_reward_items == {"轮滑鞋": 1, "和平手枪": 1}
    war._observe_autonomous_inventory(stage, ("轮滑鞋", "和平手枪"), ())
    acquired = war.autonomous_strategy.basic_acquired.copy()
    assert acquired["轮滑鞋"] == acquired["和平手枪"] == 1
    war._observe_autonomous_inventory(stage, (), ())
    war._observe_autonomous_inventory(stage, ("电磁弹射器",), ())
    assert war.autonomous_strategy.basic_acquired == acquired



@pytest.fixture
def popup_runner(world):
    runner = world.war
    runner.configured_strategy = world.cfg.currencywars_strategy
    runner._set_strategy_for_mode("normal")
    return runner


@pytest.mark.parametrize("world", [HIGH_HERTA, registry.HIGH_FIREFLY], indirect=True)
class TestSharedStrategyPopups:
    def test_dance_unstable_before_first_click_is_recoverable(self, monkeypatch, world, popup_runner):
        cards = tuple((Label(name, (x, 350)), x) for name, x in (("大黑塔", 450), ("流萤", 940)))
        frame = page(Page.DANCE, stage="1-6", dance_cards=cards, dance_overlay=True,
                     employee_event_card_selected=lambda _: False, employee_event_confirm=lambda: None,
                     unlabeled_dance_confirm=None, dance_needs_pair=True)
        controls = drive(monkeypatch, world, frame)
        monkeypatch.setattr(popup_runner, "_action", Mock(side_effect=task.CurrencyWarsActionUnready("目标不稳")))
        with pytest.raises(task.CurrencyWarsPageBlocked, match="选卡派发 0 次"):
            popup_runner._play_step(frame)
        assert popup_runner._action.call_count == 2
        assert not controls.clicks and popup_runner._unconfirmed_dialog is None

    def test_dance_reread_during_move_does_not_send_another_drag(self, monkeypatch, world, popup_runner):
        war = popup_runner
        source, target = slot("bench", 0, CORE), slot("front", 0)
        team = board(source, target)
        dance = page(Page.DANCE, stage=team.stage)
        frame = page(Page.BOARD, stage=team.stage)
        def drag(*args, **kwargs):
            war._mark_move_dispatched()
            return dance
        monkeypatch.setattr(war, "_move", Mock(side_effect=drag))
        monkeypatch.setattr(war, "_settle_board", lambda f: f)
        monkeypatch.setattr(war, "_observe", Mock(return_value=dance))
        monkeypatch.setattr(war, "_play_step", Mock(side_effect=[task.CurrencyWarsPageBlocked(dance, "未输入"), frame]))
        monkeypatch.setattr(war, "_read_board", Mock(return_value=(frame, facts.after_move(team, source, target))))
        assert war._deploy_move(frame, team, (source, target), action=model.MoveUnitAction(source, target)) is frame
        assert war._move.call_count == 1 and war._play_step.call_count == 2
        assert not war._pending_move_check and not war._move_dialog_slots
        world.auto.press_key.assert_not_called()

    def test_dance_uses_policy_again_after_shift_and_lost_first_marker(self, monkeypatch, world, popup_runner):
        war = popup_runner
        confirm = Label("确认选择", (1492, 599))
        first_name = "大黑塔" if war.configured_strategy == HIGH_HERTA else "流萤"
        other = "花火" if first_name == "大黑塔" else "波提欧"

        def dance(shift, selected):
            entries = tuple((Label(n, (x + shift, 350)), x + shift) for n, x in
                            (("白露", 450), (other, 940), (first_name, 1390)))
            return page(Page.DANCE, stage="1-6", dance_cards=entries, dance_overlay=True,
                        employee_event_details=(), employee_event_card_selected=lambda x: x - shift in selected,
                        employee_event_confirm=lambda: confirm if len(selected) == 2 else None,
                        dance_needs_pair=not selected, unlabeled_dance_confirm=None, same_control=lambda *_: True)

        before, shifted = dance(0, ()), dance(9, ())
        selected, both = dance(8, (1390,)), dance(-4, (1390, 940))
        after = page(Page.BOARD, stage="1-6", dance_overlay=False)
        times = []
        def clicked(state, point):
            times.append(world.now[0])
            state.frame = (shifted, shifted, selected, both, after)[len(times) - 1]

        controls = drive(monkeypatch, world, before, clicked)
        decide = Mock(wraps=war.autonomous_strategy.decide_dialog)
        monkeypatch.setattr(war.autonomous_strategy, "decide_dialog", decide)
        assert war._play_step(before) is after
        assert [p for _, p in controls.clicks] == [(1390, 350), (1399, 350), (1399, 350), (948, 350), confirm.point]
        assert all(b - a >= 4 for a, b in zip(times, times[1:3]))
        assert decide.call_count == 2
        assert decide.call_args.args[0].attempted_indices == {1398}
        assert not war._unconfirmed_dialog

    def test_mentor_relocates_chosen_name_in_original_order(self, monkeypatch, popup_runner):
        war = popup_runner
        names = ("白露", "寒鸦")
        def screen(order, dx):
            return page(Page.HALO_MENTOR, stage="2-7", mentor_candidates=tuple(
                Label(name, (300 + i * 250 + dx, 375)) for i, name in enumerate(order)))
        first = screen(names, 0)
        war._last_learner = "雪衣"
        decide = Mock(wraps=war.autonomous_strategy.decide_dialog)
        monkeypatch.setattr(war.autonomous_strategy, "decide_dialog", decide)
        def choose(frame, option, confirm, advanced, message, **kw):
            origin = option(frame, 0)
            assert origin in frame.mentor_candidates
            assert option(screen(names[::-1], 0), 0) is None
            moved = option(screen(names, 12), 0)
            assert moved.text == origin.text and moved.point[0] == origin.point[0] + 12
            return page(Page.BOARD, stage="2-7")
        monkeypatch.setattr(war, "_choose_single", choose)
        assert war._play_step(first).page == Page.BOARD
        assert decide.call_count == 1 and decide.call_args.args[0].learner == "雪衣"

    def test_tea_dispatches_only_the_strategy_choice(self, monkeypatch, popup_runner):
        war = popup_runner
        menu = page(Page.TEA, ("聊一聊", 360, 837), ("摇一摇", 1534, 837), stage="1-3")
        chosen = menu.tea_menu_actions[1]
        decide = Mock(return_value=model.ClickDialogPointAction(chosen.point, chosen.text, allow_menu_change=False))
        monkeypatch.setattr(war.autonomous_strategy, "decide_dialog", decide)
        open_menu = Mock(return_value=page(Page.BOARD))
        monkeypatch.setattr(war, "_open_tea_dialogue", open_menu)
        war._play_step(menu)
        assert decide.call_args.args[0].page == Page.TEA
        open_menu.assert_called_once_with(menu, chosen, allow_menu_change=False)

    def test_supply_transition_alone_is_not_a_receipt(self, world, popup_runner, monkeypatch):
        war = popup_runner
        stage = "1-5"
        initial = page(Page.CHOICE, choice="补给阶段", stage=stage, supply_layout=(605, 960, 1315),
                       supply_selected=lambda: False, supply_card_selected=lambda x: False,
                       supply_refresh_remaining=0, supply_cards=lambda *a, **k: ((Label("白露", (605, 566)), "轮滑鞋", True),))
        monkeypatch.setattr(war, "_run_supply_refresh", lambda f, *a, **kw: f)
        def leave(*args, on_confirm, **kw):
            return page(Page.BOARD, stage=stage)
        monkeypatch.setattr(war, "_choose_supply", leave)
        record = Mock()
        monkeypatch.setattr(war.autonomous_strategy, "record_equipment_reward", record)
        assert war._submit_autonomous_dialog(initial).page == Page.BOARD
        assert "待核实" in war._run_log.selections[-1]
        assert not war._pending_supply and not war.confirmed_copies
        record.assert_not_called()

    def test_investment_without_confirm_does_not_activate_cheer(self, monkeypatch, popup_runner):
        war = popup_runner
        initial = page(Page.CHOICE, ("应援团", 460, 490), ("片场解散", 960, 490),
                       ("回收计划", 1460, 490), stage="3-2", choice="投资策略")
        state = war._autonomous_dialog_snapshot(initial)
        def transition(f, option, confirm, advanced, message, **kw):
            assert option(f, 0).text == "应援团"
            kw["on_select"](f, (460, 490))
            assert option(f, 1) is None
            return page(Page.BOARD, stage="3-2")
        monkeypatch.setattr(war, "_choose_single", transition)
        war._submit_autonomous_investment(initial, state, model.SelectDialogIndicesAction((0,)))
        assert "待核实" in war._run_log.selections[-1]
        assert "应援团" not in getattr(war.autonomous_strategy, "investments", ())

    def test_rewards_use_inventory_delta_once(self, popup_runner, monkeypatch):
        war = popup_runner
        record = Mock()
        monkeypatch.setattr(war.autonomous_strategy, "record_equipment_reward", record)
        state = model.DialogSnapshot(Page.CHOICE, "简易武装箱", "2-1", inventory_items=("轮滑鞋",))
        war._expect_reward_items(state, ("轮滑鞋", "幸运星", "幸运星"))
        record.assert_not_called()
        for _ in range(2):
            war._observe_autonomous_inventory("2-1", ("轮滑鞋", "幸运星"), ())
        record.assert_called_once_with(("幸运星",))
        assert not war._pending_reward_items

    def test_takeover_box_without_prior_inventory_only_reserves(self, popup_runner, monkeypatch):
        war = popup_runner
        record = Mock()
        monkeypatch.setattr(war.autonomous_strategy, "record_equipment_reward", record)
        state = model.DialogSnapshot(Page.CHOICE, "简易武装箱", "2-1")
        war._expect_reward_items(state, ("轮滑鞋",))
        other = page(Page.CHOICE, stage="2-1", choice="简易武装箱")
        assert war._autonomous_dialog_snapshot(other).pending_reward_items == ("轮滑鞋",)
        war._observe_autonomous_inventory("2-1", ("轮滑鞋",), ())
        record.assert_not_called()
        assert not war._pending_reward_items

    def test_encounter_title_fallback_and_visible_leave(self, popup_runner, world, monkeypatch):
        war = popup_runner
        def encounter(word):
            f = page(Page.CHOICE, (word, 1252, 390), stage="1-6", choice="遭遇节点")
            return f
        f = encounter("遭遇其二")
        state = war._autonomous_dialog_snapshot(f)
        assert state.cards[0].title == "遭遇其二" and state.cards[0].point == (1252, 390)
        assert war.autonomous_strategy.decide_dialog(state).indices == (state.cards[0].index,)
        leave = encounter("离开")
        after = page(Page.BOARD, stage="1-6")
        clicks = drive(monkeypatch, world, leave, lambda s, p: setattr(s, "frame", after))
        assert war._play_step(leave) is after
        assert clicks.clicks == [(Page.CHOICE, (1252, 390))]

    def test_no_escape_after_dispatch_or_on_protected_pages(self, popup_runner, monkeypatch):
        war = popup_runner
        send = Mock()
        monkeypatch.setattr(war, "_send_recovery_escape", send)
        for kind, title in [(Page.CHOICE, "投资策略"), (Page.CHOICE, "补给阶段"), (Page.CHOICE, "投资环境"),
                            (Page.DANCE, None), (Page.HALO_MENTOR, None), (Page.CHOICE, model.FORTUNE_TOKEN),
                            (Page.CHOICE, "遭遇节点")]:
            frame = page(kind, stage="2-3", choice=title)
            if title == "遭遇节点":
                war._unconfirmed_dialog = frame.action_context
            with pytest.raises(task.CurrencyWarsUnavailable):
                war._escape_blocked_page(task.CurrencyWarsPageBlocked(frame, "候选不全"), war._escaped_pages)
        send.assert_not_called()

    def test_escape_only_once_per_node_and_type(self, world, popup_runner, monkeypatch):
        war = popup_runner
        initial = page(Page.CHOICE, stage="2-3", choice="遭遇节点")
        ready = page(Page.BOARD, stage="2-3", capacity=(1, 3))
        ready.field_slots = lambda: (slot("front", 0, CORE), slot("back", 0))
        inputs = drive(monkeypatch, world, initial)
        def press(key):
            inputs.keys.append(key)
            inputs.frame = ready
            return True
        world.auto.press_key.side_effect = press
        failure = task.CurrencyWarsPageBlocked(initial, "无可读选项")
        assert war._escape_blocked_page(failure, war._escaped_pages) is ready
        with pytest.raises(task.CurrencyWarsPageBlocked):
            war._escape_blocked_page(failure, war._escaped_pages)
        assert inputs.keys == ["esc"]

    @pytest.mark.parametrize("failure", ["blocked", "unready", "read"])
    def test_six_consecutive_failures_before_escape(self, popup_runner, monkeypatch, failure):
        war = popup_runner
        popup = page(Page.CHOICE, stage="2-3", choice="遭遇节点")
        errors = {"blocked": task.CurrencyWarsPageBlocked(popup, "无可读标题"),
                  "unready": task.CurrencyWarsActionUnready("卡位不稳定"),
                  "read": task.CurrencyWarsReadTimeout("读图失败")}
        step = Mock(side_effect=errors[failure])
        escape = Mock(return_value=home())
        monkeypatch.setattr(war, "_play_step", step)
        monkeypatch.setattr(war, "_observe", lambda: popup)
        monkeypatch.setattr(war, "_escape_blocked_page", escape)
        war.slot_cache["known"] = "已确认"
        assert war._play(popup, resume_current=True).page == Page.HOME
        assert war.slot_cache["known"] == "已确认"
        assert step.call_count == 6
        escape.assert_called_once()

    @pytest.mark.parametrize("interrupted", (False, True))
    @pytest.mark.parametrize("arrived", (False, True))
    def test_late_receipt_never_resends_or_escapes(self, popup_runner, monkeypatch, interrupted, arrived):
        war = popup_runner
        popup = page(Page.CHOICE, stage="2-3", choice="补给阶段")
        next_page = page(Page.CHOICE, stage="2-3", choice="简易武装箱")
        read = next_page if arrived else popup
        error = task.CurrencyWarsReceiptInterrupted if interrupted else task.CurrencyWarsReceiptTimeout
        war._unconfirmed_dialog = popup.action_context
        step = Mock(side_effect=[error("已发送"), home()])
        escape = Mock(side_effect=AssertionError)
        wait = Mock(side_effect=lambda after, seconds: read if after(read) else None)
        monkeypatch.setattr(war, "_play_step", step)
        monkeypatch.setattr(war, "_observe", lambda: read)
        monkeypatch.setattr(war, "_wait", wait)
        monkeypatch.setattr(war, "_escape_blocked_page", escape)
        if arrived:
            assert war._play(popup, resume_current=True).page == Page.HOME
            assert step.call_args.args == (next_page,) and war._unconfirmed_dialog is None
        else:
            with pytest.raises(task.CurrencyWarsUnavailable, match="不重复操作"):
                war._play(popup, resume_current=True)
            step.assert_called_once_with(popup)
            assert war._unconfirmed_dialog == popup.action_context
        escape.assert_not_called()
        assert wait.call_count == int(not interrupted)
        if not interrupted:
            assert wait.call_args.args[1] == 10

    def test_encounter_five_reads_missing_quota_then_left(self, popup_runner, world, monkeypatch):
        war = popup_runner
        popup = page(Page.CHOICE, ("遭遇其四", 667, 390), ("遭遇其二", 1252, 390),
                     stage="1-7", choice="遭遇节点")
        after = page(Page.BOARD, stage="1-7")
        inputs = drive(monkeypatch, world, popup, lambda s, p: setattr(s, "frame", after) if p == (1083, 900) else None)
        original = war._observe
        reads = []
        def observe(**kw):
            if kw.get("until") is not None:
                reads.append(kw["until"])
            return original(**kw)
        monkeypatch.setattr(war, "_observe", observe)
        assert war._play_step(popup) is after
        assert len(reads) == 5
        assert inputs.clicks == [(Page.CHOICE, (667, 390)), (Page.CHOICE, (1083, 900))]

    @pytest.mark.parametrize("stage", ("1-8", "2-6", "3-6"))
    def test_supply_cannot_refresh_even_if_free(self, popup_runner, stage):
        state = model.DialogSnapshot(Page.CHOICE, "补给阶段", stage, refresh_available=True, refresh_remaining=1,
                                     cards=(model.DialogCard(605), model.DialogCard(960, "白露")))
        assert popup_runner.autonomous_strategy.decide_dialog(state).indices == (960,)
        blank = replace(state, cards=(model.DialogCard(1315), model.DialogCard(605)))
        assert popup_runner.autonomous_strategy.decide_dialog(blank).indices == (605,)

    @pytest.mark.parametrize("value, expected", [("剩余次数", None), ("剩余次数：0", 0), ("剩余次数：1", 1)])
    def test_environment_refresh_whole_frame_only(self, popup_runner, value, expected):
        f = page(Page.CHOICE, (value, 775, 984), ("商店刷新20次后，获得30金币", 1481, 431), choice="投资环境")
        f.read_local = f.number = Mock(side_effect=AssertionError)
        assert f.environment_refresh_remaining == expected
        f.read_local.assert_not_called()

    def test_halfwidth_and_decision_log(self, popup_runner):
        war = popup_runner
        frame = Frame.from_ocr(CANVAS, [([(400, 130)], ("装备（免费）", 1))], options=war.frame_options)
        assert frame.labels[0].text == "装备(免费)"
        cards = (model.DialogCard(0, "白露"), model.DialogCard(1, "流萤"))
        war.autonomous_strategy.decide_dialog(model.DialogSnapshot(Page.RANGER, "任命", "1-6", cards=cards))
        trace = war.autonomous_strategy.consume_decision_trace()
        assert any("候选" in line for line in trace.info)
        assert any("选择" in line and "理由" in line for line in trace.info)
        assert len([line for line in trace.debug if "排序键" in line]) >= 2


@pytest.mark.parametrize("count", (6, 7, 8, 9))
def test_back_slots_are_read_from_edges_even_with_gaps(count):
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    xs = tuple(round(960 + (i - (count - 1) / 2) * 142) for i in range(count))
    for i, x in enumerate(xs):
        draw.rectangle((x - 59, 598, x + 59, 731), outline=(78, 74, 113), width=2)
        if i in (1, count - 1):
            draw.rectangle((x - 40, 631, x + 40, 700), fill=(220, 181, 128))
            draw.rectangle((x - 10, 632, x + 40, 700), fill=(114, 21, 180))
    frame = Frame(image, ())
    assert frame.back_row() == xs
    assert [s.index for s in frame.slots() if s.zone == "back" and s.occupied] == [1, count - 1]


def test_missing_slot_geometry_is_unknown():
    assert Frame(CANVAS, ()).slots() == ()


def test_black_hole_marker_is_neither_an_employee_nor_a_safe_bench_space():
    image = CANVAS.copy()
    marker = Image.open("assets/images/screen/currency_wars/s2_black_hole_slot.png")
    x, y = ui.BENCH_POINTS[0]
    image.paste(marker, (x - 35, y - 33))
    draw = ImageDraw.Draw(image)
    x2, _ = ui.BENCH_POINTS[1]
    draw.rectangle((x2 - 30, y - 26, x2 - 3, y + 28), fill=(197, 152, 119))
    draw.rectangle((x2 + 4, y - 24, x2 + 29, y + 22), fill=(87, 32, 159))
    frame = Frame(image, ())
    blocked, employee, *empty = frame.bench_slots()
    assert not blocked.occupied and blocked.blocked
    assert employee.occupied and not employee.blocked
    assert board(*frame.bench_slots()).empty_bench == tuple(empty)
    source = slot("front", 0, FILLER)
    assert not formation.can_move(board(source, blocked), source, blocked)


def test_new_black_hole_in_a_pending_bench_destination_prevents_the_drag(monkeypatch, world):
    source = slot("front", 0, FILLER)
    destination = model.Slot("bench", 0, ui.BENCH_POINTS[0], False)
    b = board(source, destination, used=1)
    initial = page(Page.BOARD, stage=b.stage, capacity=(b.used, b.capacity))
    updated = page(Page.BOARD, stage=b.stage, capacity=(b.used, b.capacity))
    updated.image = CANVAS.copy()
    x, y = destination.point
    updated.image.paste(Image.open("assets/images/screen/currency_wars/s2_black_hole_slot.png"), (x - 35, y - 33))
    for frame in (initial, updated):
        monkeypatch.setattr(frame, "slot_occupied", lambda point: point == source.point)
    reads = 0

    def capture(state):
        nonlocal reads
        reads += 1
        if reads > 1:
            state.frame = updated

    drive(monkeypatch, world, initial, after_capture=capture)
    with pytest.raises(task.CurrencyWarsActionUnready, match="角色移动未确认"):
        world.war._move(initial, b, source, destination)
    world.auto.drag_mouse.assert_not_called()


def test_deployment_lock_badge_keeps_the_slot_occupied_and_is_read_again():
    portrait = CANVAS.copy()
    x, y = ui.BENCH_POINTS[0]
    draw = ImageDraw.Draw(portrait)
    draw.rectangle((x - 30, y - 26, x - 3, y + 28), fill=(197, 152, 119))
    draw.rectangle((x + 4, y - 24, x + 29, y + 22), fill=(87, 32, 159))
    marked = portrait.copy()
    marked.paste(Image.open("assets/images/screen/currency_wars/s2_bench_deployment_lock.png"), (x - 25, y - 98))
    assert Frame(marked, ()).bench_slots()[0].occupied
    assert Frame(marked, ()).bench_slots()[0].blocked
    assert not Frame(portrait, ()).bench_slots()[0].blocked
    assert Frame(CANVAS, labels(("19节点后", 1584, 932), ("解锁上阵", 1673, 933))).employee_deployment_locked()


def test_locked_employee_is_not_a_deployable_output_upgrade_or_bench_replacement():
    locked = replace(slot("bench", 0, CORE), blocked=True)
    low = slot("front", 0, replace(CORE, stars=1))
    damage = slot("bench", 1, model.Unit("过渡输出", True, True, 1, output=True))
    spare, front = slot("bench", 2), slot("front", 1)
    only_locked = board(low, front, locked, spare, used=1, capacity=1, gold=30)
    assert not only_locked.core_upgraded
    assert not shop_rules.should_buy_exp(only_locked, 4)
    assert formation.stronger_bench_copy(only_locked, low) is None
    assert not formation.can_move(only_locked, locked, front)
    assert shop_rules.overflow_reserves(only_locked) == ()
    needs_damage = board(front, locked, damage, spare, used=0, capacity=1)
    assert formation.deployment(needs_damage) == ((damage, front),)
    unlocked = replace(locked, blocked=False)
    after = replace(only_locked, stage="1-4", slots=(low, front, unlocked, spare))
    assert after.core_upgraded
    assert formation.deployment(after)[1][0] == unlocked


@pytest.mark.parametrize("y", (ui.FRONT_Y, ui.BACK_Y))
def test_field_occupancy_distinguishes_dance_links_from_employee_cards(y):
    x = 1030
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    draw.line((x - 56, y + 20, x + 56, y - 23), fill=(146, 54, 239), width=8)
    assert not Frame(image, ()).slot_occupied((x, y))

    # 卡面颜色集中时，右上站位标记仍可确认该格有角色。
    draw.rectangle((x + 39, y - 52, x + 49, y - 47), fill="white")
    assert Frame(image, ()).slot_occupied((x, y))


def test_reward_orb_search_excludes_round_edges_in_the_consumable_bar():
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    draw.ellipse((1580, 151, 1620, 191), fill=(201, 222, 90), outline="white", width=3)
    draw.ellipse((1390, 276, 1434, 320), fill=(45, 156, 235), outline="white", width=3)
    orbs = Frame(image, ()).reward_orbs()
    assert len(orbs) == 1
    x, y = orbs[0]
    assert abs(x - 1412) <= 5 and abs(y - 298) <= 5


def test_adjacent_card_edges_do_not_create_a_second_back_row_layout():
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    centers = tuple(960 + i * 142 for i in range(-3, 4))
    for x in centers:
        draw.rectangle((x - 65, 598, x + 65, 731), outline=(160, 205, 201), width=2)
    draw.rectangle((centers[-1] - 25, 641, centers[-1], 693), fill=(200, 160, 130))
    frame = Frame(image, ())
    assert frame.back_row() == centers
    assert [s.index for s in frame.slots() if s.zone == "back" and s.occupied] == [6]


def test_hud_prefix_and_point_ratio_have_different_parsers():
    frame = Frame(CANVAS, labels(("i0/3", 935, 258), ("7800/16000", 272, 740)))
    assert frame.capacity == (0, 3)
    assert frame.ratio(ui.WEEKLY_SCORE) == (7800, 16000)


def test_board_scan_keeps_partner_occupied_after_closing_its_detail(monkeypatch, world):
    occupied = slot("back", 6, occupied=True)
    frame = page(Page.BOARD, stage="1-1", capacity=(1, 4), gold=5)
    detail = Frame(CANVAS, labels(("备战阶段", 286, 72), ("1-1", 284, 105), ("杨叔", 1521, 521),
                                 ("后台", 1549, 561), ("大机器人是对的。越大越对。", 1535, 635)))
    assert detail.page == Page.PARTNER_DETAIL
    monkeypatch.setattr(frame, "slots", lambda: (occupied,))
    monkeypatch.setattr(frame, "slot_occupied", lambda point: point == occupied.point)
    monkeypatch.setattr(frame, "card_role", lambda _: (False, True))
    state = drive(monkeypatch, world, frame, lambda s, p: setattr(
        s, "frame", detail if p == occupied.point else frame))
    after, scanned = world.war._read_board(frame)
    assert after is frame and scanned.slots == (occupied,)
    assert world.war._read_board(frame)[1].slots == (occupied,)
    assert state.clicks == [(Page.BOARD, occupied.point), (Page.PARTNER_DETAIL, (12, 12))]


@pytest.mark.parametrize(("name_y", "role_y"), ((230, 270), (268, 308)))
def test_employee_detail_finds_the_name_above_the_role_when_the_panel_moves(name_y, role_y):
    f = Frame(CANVAS, labels(("备战阶段", 470, 45), ("1-2", 470, 76),
                             ("试用", 1469, name_y - 27), ("大丽花", 1534, name_y),
                             ("前后台", 1560, role_y), ("推荐", 1511, 856)))
    assert f.page == Page.DETAIL and f.employee_name() == "大丽花"


def test_capacity_recovers_when_the_person_icon_is_read_as_a_digit(monkeypatch):
    f = Frame(CANVAS, labels(("备战阶段", 285, 71), ("1-1", 285, 110), ("12/3", 950, 258)))
    read = Mock(return_value="2/3")
    monkeypatch.setattr(f, "read_local", read)
    assert f.capacity == (2, 3)
    read.assert_called_once_with(ui.BOARD_CAPACITY_DIGITS, recognition_only=True)


@pytest.mark.parametrize(("whole", "local", "expected"), [
    ("9", "91", 91),
    ("1", "1", 1),
    (None, "2", 2),
    (None, "100", 100),
    ("55", "S", 55),
    ("55", "551", 55),
    (None, "?", None),
])
def test_squad_health_reads_the_complete_number_before_using_the_full_frame(monkeypatch, whole, local, expected):
    values = labels((whole, 1451, 80)) if whole else ()
    frame = Frame(CANVAS, values)
    monkeypatch.setattr(frame, "read_local",
                        lambda area, *, recognition_only=False: local if area == ui.BOARD_HP and recognition_only else None)
    assert frame.squad_health == expected


def test_experience_panel_reads_level_and_slash_from_separate_lines(monkeypatch):
    f = Frame(CANVAS, labels(("购买经验", 296, 861), ("8", 324, 903), ("3672", 294, 942)))
    read = Mock(side_effect=("Lv.9", "36/72"))
    monkeypatch.setattr(f, "read_local", read)
    assert f.level == 9
    assert f.experience == (36, 72)
    assert [args.kwargs for args in read.call_args_list] == [{"recognition_only": True}] * 2


def test_experience_cost_can_be_read_without_the_detection_box(monkeypatch):
    f = page(Page.BENCH_FULL, ("购买经验", 296, 861))
    read = Mock(return_value="4")
    monkeypatch.setattr(f, "read_local", read)
    assert f.experience_cost == 4
    read.assert_called_once_with(ui.BOARD_XP_COST, recognition_only=True)


def test_coin_counter_recognizes_one_line_without_splitting_adjacent_digits(monkeypatch):
    f = Frame(CANVAS, labels(("1", 1642, 917)))
    recognize = Mock(return_value=[(None, ("11", 0.99))])
    from module.ocr import ocr

    monkeypatch.setattr(ocr, "recognize_multi_lines", recognize)
    assert f.gold == 11
    assert recognize.call_args.kwargs == {"recognition_only": True}


def test_coin_counter_tries_the_second_crop_when_the_first_is_uncertain(monkeypatch):
    f = Frame(CANVAS, ())
    read = Mock(side_effect=(None, "4"))
    monkeypatch.setattr(f, "read_local", read)
    assert f.gold == 4
    assert [args.args[0] for args in read.call_args_list] == [ui.BOARD_GOLD_DIGITS, ui.BOARD_GOLD]


def test_coin_counter_crop_keeps_the_hundreds_digit(monkeypatch):
    image = CANVAS.copy()
    ImageDraw.Draw(image).rectangle((1623, 907, 1627, 934), fill="white")
    f = page(Page.BENCH_FULL)
    f.image = image
    from module.ocr import ocr

    def recognize(crop, *, recognition_only):
        assert recognition_only
        return [(None, ("129" if crop[:, :, 0].max() > 220 else "29", 0.99))]

    monkeypatch.setattr(ocr, "recognize_multi_lines", recognize)
    assert f.gold == 129


@pytest.mark.parametrize("coin_left", (1570, 1589))
def test_coin_counter_uses_narrow_ocr_only_at_the_single_digit_icon_position(monkeypatch, coin_left):
    image = CANVAS.copy()
    ImageDraw.Draw(image).rectangle((coin_left, 900, coin_left + 41, 934), fill=(210, 170, 80))
    f = Frame(image, ())
    read = Mock(side_effect=lambda area, **kwargs: "0" if area == ui.BOARD_GOLD_SINGLE else None)
    monkeypatch.setattr(f, "read_local", read)
    assert f.gold == (0 if coin_left == 1589 else None)


def test_employee_detail_sale_quote_is_not_the_covered_balance(monkeypatch):
    f = page(Page.DETAIL, ("+3", 1648, 918), ("出售", 1770, 917))
    read = Mock(return_value="3")
    monkeypatch.setattr(f, "read_local", read)
    assert f.sell_price == 3
    assert f.gold is None
    read.assert_not_called()


def test_employee_detail_sale_quote_recognizes_a_narrow_crop_without_the_coin(monkeypatch):
    f = page(Page.DETAIL, ("出售", 1770, 917))
    read = Mock(return_value="+1")
    monkeypatch.setattr(f, "read_local", read)
    assert f.sell_price == 1
    read.assert_called_once_with(ui.DETAIL_SELL_DIGITS, recognition_only=True)


def test_season_gate_and_battle_conflict():
    labels_ = labels(("零和博弈", 152, 131), ("开始货币战争", 1600, 972))
    assert Frame(CANVAS, labels_).page == Page.UNKNOWN
    frame = Frame(CANVAS, labels(("入画奇航", 152, 131), ("开始货币战争", 1600, 972),
                                  ("我方行动中", 1734, 999)))
    assert frame.page == Page.CONFLICT


def test_final_node_challenge_end_does_not_imply_match_loss():
    f = Frame(CANVAS, labels(("挑战结束", 956, 230), ("前往结算", 960, 895)))
    assert f.page == Page.NODE_RESULT
    f = Frame(CANVAS, labels(("挑战成功", 956, 230), ("对局评价", 960, 375), ("下一步", 960, 895)))
    assert f.page == Page.MATCH_RESULT


def test_halo_and_tea_have_distinct_page_anchors():
    f = Frame(CANVAS, labels(("选择一个角色获得主角光环", 960, 90), ("返回备战界面", 1740, 62)))
    assert f.page == Page.HALO
    f = Frame(CANVAS, labels(("2-6", 906, 57), ("返回备战界面", 1740, 63),
                             ("点击空白处继续", 1562, 925)))
    assert f.page == Page.TEA


def test_tea_reward_anchors_survive_a_fused_stage_icon():
    f = Frame(CANVAS, labels(("M1-5", 896, 62), ("领取茶歇奖励", 960, 195), ("开启", 960, 982)))
    assert f.page == Page.TEA
    assert f.tea_button().text == "开启"


def test_tea_prefers_explicitly_displayed_healing_across_companions():
    controls = (("聊一聊", 386, 837), ("摇一摇", 1552, 837), ("回复20小队生命值", 1546, 770),
                ("100", 994, 82))
    assert Frame(CANVAS, labels(*controls, ("练习作画", 386, 675))).tea_button().text == "摇一摇"
    assert Frame(CANVAS, labels(*controls, ("灌洗小犬", 386, 675))).tea_button().text == "摇一摇"


def test_tea_returns_from_a_coffee_menu_with_only_health_cost_options():
    f = Frame(CANVAS, labels(("亮晶晶咖啡", 1210, 450), ("获得随机星徽，失去8生命值", 1300, 520),
                             ("螺丝钉咖啡", 1210, 613), ("获得随机进阶装备，失去4生命值", 1325, 680),
                             ("返回", 1175, 809)))
    assert f.tea_button().text == "返回"


def test_board_uses_proven_position_and_keeps_healer():
    before = board(slot("front", 0, FILLER), slot("back", 0, BAILU), slot("back", 1),
                   slot("bench", 0, CORE), slot("bench", 1))
    moves = formation.deployment(replace(before, used=3, capacity=3))
    assert moves[0] == (before.slots[0], before.slots[-1])
    assert moves[1] == (before.slots[3], slot("front", 0))
    moved = board(slot("front", 0), slot("back", 0, BAILU), slot("back", 1),
                  slot("bench", 0, CORE), slot("bench", 1, FILLER), used=1)
    assert formation.deployment(moved) == ((moved.slots[3], moved.slots[0]),)


def test_cerydra_prefers_first_back_slot_with_checked_empty_destination():
    before = board(slot("front", 0, CORE), slot("back", 0, BAILU), slot("back", 1, CER),
                   slot("back", 2), slot("bench", 0), used=3)
    assert formation.deployment(before) == ((before.slots[1], before.slots[3]),
                                        (before.slots[2], slot("back", 0)))


def test_refuse_special_object_and_uncertain_occupancy():
    before = board(slot("front", 0, model.Unit("白厄", True, False)), slot("front", 1, occupied=True),
                   slot("bench", 0, CORE), slot("bench", 1), used=2, capacity=2)
    assert formation.deployment(before) == ()


def ten_employee_board(front, back, bench, **kwargs):
    return board(
        *(slot(zone, index, unit) for zone, row in (("front", front), ("back", back), ("bench", bench))
          for index, unit in enumerate(row)),
        used=10, capacity=10, level=10, **kwargs,
    )


def apply_deployment(board_before, move, *, replacing_same_name=False):
    source, target = move
    assert formation.can_move(board_before, source, target, replacing_same_name=replacing_same_name)
    changed = tuple(
        replace(current, occupied=False, unit=None) if current == source
        else replace(current, occupied=True, unit=source.unit) if current == target
        else current for current in board_before.slots
    )
    used = board_before.used + (source.zone == "bench") - (target.zone == "bench")
    return replace(board_before, slots=changed, used=used)


def test_full_ten_person_team_makes_room_for_priority_assist():
    fronts = (CORE, FILLER, model.Unit("星期日", True, True, 2), model.Unit("知更鸟", True, False))
    backs = (CER, BAILU, *(model.Unit(f"后台角色{i}", False, True) for i in range(4)))
    sparkle = model.Unit("花火", True, False)
    full = ten_employee_board(fronts, backs, (sparkle, None), lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    plan = formation.deployment(full)
    # 星期日卡面推荐前后台都能站，高人口时攻略让她在后台：她退到后台，换下后台的过渡角色，花火补上她的前台位。
    assert [(source.unit.name, target.zone) for source, target in plan] == [
        ("后台角色0", "bench"), ("星期日", "back"), (sparkle.name, "front")]
    for move in plan:
        full = apply_deployment(full, move)
    assert full.used == 10 and full.slots[2].unit == sparkle and full.slots[6].unit == fronts[2]
    assert formation.deployment(full) == ()


def test_early_replacement_preserves_the_only_frontline_damage_dealer():
    damage = model.Unit("过渡输出", True, True, 1, output=True)
    sparkle = model.Unit("花火", True, False, 1)
    robin = model.Unit("知更鸟", True, False, 1)
    fallback = slot("front", 2, damage)
    rear = slot("back", 0)
    lead = slot("bench", 0, CER)
    before = board(slot("front", 0, sparkle), slot("front", 1, robin), fallback, rear,
                   lead, slot("bench", 1), stage="1-1", used=3, capacity=3, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    assert not formation.can_move(before, fallback, rear)
    plan = formation.deployment(before)
    assert [source.unit for source, _ in plan] == [robin, CER]
    assert plan[-1][1] == rear
    for move in plan:
        before = apply_deployment(before, move)
    assert before.front_output_count == 1
    assert fallback in before.field


@pytest.mark.parametrize("capacity", (3, 4))
def test_a_deployable_output_can_join_a_support_only_team_at_or_below_capacity(capacity):
    damage = model.Unit("另一个输出", True, True, 2, output=True)
    front = tuple(slot("front", index, unit) for index, unit in enumerate((
        model.Unit("花火", True, False), model.Unit("星期日", True, True),
        model.Unit("知更鸟", True, False), None,
    )))
    source = slot("bench", 0, damage)
    before = board(*front, slot("back", 0), source, slot("bench", 1, CER), slot("bench", 2),
                   stage="1-1", used=3, capacity=capacity)
    plan = formation.deployment(before)
    assert plan[-1] == (source, front[3])
    for move in plan:
        before = apply_deployment(before, move)
    assert before.front_output_count == 1


def test_employee_output_uses_the_function_badge_in_the_detail_panel(monkeypatch):
    damage = Frame(CANVAS, labels(("输出", 1829, 270), ("前后台", 1557, 270), ("治疗", 1535, 307)))
    support = Frame(CANVAS, labels(("辅助", 1829, 301), ("输出", 1515, 368)))
    missing = Frame(CANVAS, ())
    monkeypatch.setattr(missing, "read_local", lambda area: "输出" if area == ui.DETAIL_FUNCTION else None)
    assert damage.employee_output()
    assert not support.employee_output()
    assert missing.employee_output()


def test_empty_front_slot_can_restore_output_from_the_back_row():
    damage = model.Unit("双站位输出", True, True, 1, output=True)
    source, target = slot("back", 0, damage), slot("front", 1)
    before = board(slot("front", 0, model.Unit("花火", True, False)), target, source,
                   used=2, capacity=2)
    assert formation.deployment(before) == ((source, target),)


@pytest.mark.parametrize(("first", "other_rear", "hp"), (
    (model.Unit("符玄", True, False), BAILU, 100),
    (model.Unit("符玄", True, False), model.Unit("后台过渡", False, True), 100),
    (model.Unit("符玄", True, False), BAILU, 30),
    (model.Unit("灵砂", True, True), model.Unit("杰帕德", True, True), 100),
))
def test_core_replaces_a_front_unit_even_if_it_is_the_last_healer_or_shield(first, other_rear, hp):
    """小队掉血来自限定行动内没打完怪物，看的是阵容战斗力，治疗和护盾多一个影响不大。部署不再护着场上最后一名
    治疗或生存角色，生命值低时也不多留：核心照常换下前台第一位上场。"""
    front = (first, model.Unit("花火", True, False), model.Unit("星期日", True, True),
             model.Unit("知更鸟", True, False))
    rear = (CER, other_rear, *(model.Unit(f"后台角色{i}", False, True) for i in range(4)))
    full = ten_employee_board(front, rear, (CORE, None), hp=hp)
    moves = formation.deployment(full)
    assert moves[0][0].unit == first and moves[1][0].unit == CORE


def test_full_rear_rotation_redeploys_the_same_employee_from_the_buffer():
    front = (CORE, *(model.Unit(f"前台角色{i}", True, False) for i in range(3)))
    rear = (BAILU, CER, *(model.Unit(f"后台角色{i}", False, True) for i in range(4)))
    full = ten_employee_board(front, rear, (None,))
    moves = formation.deployment(full)
    assert [(source.unit.name, target.zone, target.index) for source, target in moves] == [
        (BAILU.name, "bench", 0), (CER.name, "back", 0), (BAILU.name, "back", 1),
    ]
    assert formation.deployment(full, overflow=True) == ()
    for move in moves:
        full = apply_deployment(full, move)
    assert full.used == 10 and full.empty_bench and full.slots[4].unit == CER and full.slots[5].unit == BAILU


def test_full_rear_rotation_uses_a_legal_front_position_for_a_flexible_employee():
    lead = replace(CER, front=True)
    front = (CORE, lead, model.Unit("前台过渡甲", True, False), model.Unit("前台过渡乙", True, False))
    rear = (BAILU, FILLER, *(model.Unit(f"后台角色{i}", False, True) for i in range(4)))
    full = ten_employee_board(front, rear, (None,))
    moves = formation.deployment(full)
    assert [source.unit.name for source, _ in moves] == [BAILU.name, lead.name, FILLER.name, BAILU.name]
    for move in moves:
        full = apply_deployment(full, move)
    assert full.used == 10 and full.slots[1].unit == FILLER and full.slots[4].unit == lead
    assert full.slots[5].unit == BAILU and full.empty_bench


def test_population_upgrade_requires_a_distinct_employee_and_an_available_legal_slot():
    b = board(slot("front", 0, CORE), slot("front", 1, FILLER), slot("front", 2, occupied=True),
              slot("front", 3, occupied=True), slot("back", 0, CER), slot("back", 1, BAILU),
              slot("back", 2), slot("bench", 0, replace(CORE, stars=1)),
              slot("bench", 1, model.Unit("前台候补", True, False)), slot("bench", 2),
              used=6, capacity=6, level=6, exp=(32, 36), gold=12)
    assert not shop_rules.should_buy_exp(b, 4)
    candidate = slot("bench", 1, model.Unit("后台候补", False, True))
    assert shop_rules.should_buy_exp(replace(b, slots=(*b.slots[:-2], candidate, b.slots[-1])), 4)


def test_shop_can_buy_an_actual_filler_when_only_the_same_name_copy_is_waiting():
    b = board(slot("front", 0, CORE), slot("back", 0), slot("bench", 0, replace(CORE, stars=1)),
              slot("bench", 1), used=1, capacity=2, gold=6, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    filler = model.Offer("娜塔莎", 1, (400, 200), 1)
    assert shop_rules.shop_purchase(b, (filler,)) == filler


def test_two_star_core_on_the_bench_does_not_mark_the_field_ready():
    b = board(slot("front", 0, FILLER), slot("front", 1), slot("bench", 0, CORE), slot("bench", 1))
    assert b.core_upgraded and not b.core_ready
    assert not shop_rules.should_refresh(b, 1, 0)
    assert shop_rules.shop_purchase(b, (model.Offer(CORE.name, 1, (100, 200), 0),)) is None


@pytest.mark.parametrize("stars", (1, 2))
def test_full_team_replaces_the_deployed_core_with_the_highest_confirmed_copy(stars):
    low = replace(CORE, stars=stars)
    high = replace(CORE, stars=3)
    front = (low, *(model.Unit(f"前台角色{i}", True, False) for i in range(3)))
    rear = (CER, BAILU, *(model.Unit(f"后台角色{i}", False, True) for i in range(4)))
    current = ten_employee_board(front, rear, (CORE, high, None))
    plan = formation.deployment(current)
    assert [(src.unit.stars, dst.zone, dst.index) for src, dst in plan] == [
        (stars, "bench", 2), (3, "front", 0),
    ]
    assert not formation.can_move(current, *plan[1])
    assert formation.deployment(current, overflow=True) == ()
    after_first = apply_deployment(current, plan[0])
    assert not after_first.core_ready and after_first.used == 9
    result = apply_deployment(after_first, plan[1])
    assert result.used == 10 and result.core_ready and result.slots[0].unit == high
    assert formation.deployment(result) == ()


@pytest.mark.parametrize(("field_stars", "bench_stars", "eligible", "empty"), (
    (1, 2, True, False), (1, 1, True, True), (1, None, True, True),
    (None, 2, True, True), (1, 2, False, True),
))
def test_same_name_core_swap_requires_a_known_upgrade_and_a_free_buffer(field_stars, bench_stars, eligible, empty):
    b = board(slot("front", 0, replace(CORE, stars=field_stars)), slot("back", 0, CER),
              slot("bench", 0, replace(CORE, stars=bench_stars, front=eligible)),
              slot("bench", 1, None if empty else FILLER),
              used=2, capacity=2, level=4, exp=(0, 4))
    assert formation.deployment(b) == ()
    assert not shop_rules.should_buy_exp(b, 4)


@pytest.mark.parametrize(("equipment", "halo", "eligible"), [
    (0, False, True), (1, False, False), (None, False, False), (0, True, True), (1, True, False),
])
def test_normal_core_replacement_requires_gear_and_allows_same_name_halo_inheritance(equipment, halo, eligible):
    active = slot("front", 0, replace(CORE, stars=1, equipment=equipment, has_halo=halo))
    incoming = slot("bench", 0, CORE)
    spare = slot("bench", 1)
    b = board(active, incoming, spare, used=1, capacity=1)
    if eligible:
        assert formation.deployment(b)[0] == (active, spare)
    else:
        assert formation.deployment(b) == ()


def test_halo_holder_is_kept_even_if_a_different_employee_has_higher_priority():
    active = slot("front", 0, replace(FILLER, has_halo=True))
    incoming = slot("bench", 0, model.Unit("花火", True, False, 2))
    spare = slot("bench", 1)
    b = board(active, incoming, spare, used=1, capacity=1, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    assert formation.deployment(b) == ()
    assert formation.deployment(replace(b, slots=(replace(active, unit=FILLER), incoming, spare)))


def test_core_swap_rechecks_the_upgrade_before_removing_the_original(world):
    low = replace(CORE, stars=1)
    active, incoming, spare = slot("front", 0, low), slot("bench", 0, CORE), slot("bench", 1)
    b = board(active, incoming, spare, used=1, capacity=1)
    assert world.war._next_deployment(b) == (active, spare)
    stale = replace(b, slots=(active, replace(incoming, unit=low), spare))
    assert world.war._next_deployment(stale) is None


def test_core_swap_replans_and_restores_the_confirmed_copy_after_a_change(world):
    low = replace(CORE, stars=1)
    active, incoming, spare = slot("front", 0, low), slot("bench", 0, CORE), slot("bench", 1)
    b = board(active, incoming, spare, used=1, capacity=1)
    intermediate = apply_deployment(b, world.war._next_deployment(b))
    assert world.war._next_deployment(intermediate) == (incoming, intermediate.slots[0])
    unreadable = replace(incoming, unit=replace(CORE, stars=None))
    changed = replace(intermediate, slots=(intermediate.slots[0], unreadable, intermediate.slots[2]))
    assert world.war._next_deployment(changed) == (intermediate.slots[2], intermediate.slots[0])


def test_rotation_reconciles_the_move_after_an_intervening_overlay(world):
    front = (CORE, *(model.Unit(f"前台角色{i}", True, False) for i in range(3)))
    rear = (BAILU, CER, *(model.Unit(f"后台角色{i}", False, True) for i in range(4)))
    current = ten_employee_board(front, rear, (None,))
    first = world.war._next_deployment(current)
    current = apply_deployment(current, first)
    second = world.war._next_deployment(current)
    assert second[0].unit == CER and (second[1].zone, second[1].index) == ("back", 0)
    current = apply_deployment(current, second)
    final = world.war._next_deployment(current)
    assert final[0].unit == BAILU and final[1].index == 1
    current = apply_deployment(current, final)
    assert world.war._next_deployment(current) is None


def test_rotation_discards_a_plan_when_the_spare_slot_is_no_longer_empty(world):
    front = (CORE, *(model.Unit(f"前台角色{i}", True, False) for i in range(3)))
    rear = (BAILU, CER, *(model.Unit(f"后台角色{i}", False, True) for i in range(4)))
    current = ten_employee_board(front, rear, (None,))
    assert world.war._next_deployment(current)[0].unit == BAILU
    occupied = slot("bench", 0, occupied=True)
    changed = replace(current, slots=(*current.slots[:-1], occupied))
    assert world.war._next_deployment(changed) is None
    assert world.war.deployment_moves == ()


def test_prepare_inspects_the_existing_shop_before_committing_experience(monkeypatch, world):
    frame = page(Page.BOARD, ("购买经验", 298, 863), stage="1-2", gold=12, experience_cost=4)
    outcome = page(Page.CHOICE)
    current = board(slot("front", 0, replace(CORE, stars=1)), slot("back", 0, CER), slot("back", 1),
                    slot("bench", 0, model.Unit("后台候补", False, True)), slot("bench", 1), slot("bench", 2),
                    stage="1-2", used=2, capacity=2, level=6, gold=12, exp=(32, 36))
    operations = []
    monkeypatch.setattr(world.war, "_settle_board", lambda f: f)
    monkeypatch.setattr(world.war, "_gather", lambda f: f)
    monkeypatch.setattr(world.war, "_read_board", lambda f: (f, current))

    def shop(f, b, refreshes, *, experience_price):
        assert b is current and experience_price == 4
        operations.append("商店")
        return f, refreshes, False

    def experience(f, b, price):
        assert b is current and price == 4
        operations.append("经验")
        return outcome

    monkeypatch.setattr(world.war, "_shop", shop)
    monkeypatch.setattr(world.war, "_buy_exp", experience)
    assert world.war._prepare(frame) is outcome
    assert operations == ["商店", "经验"]


@pytest.mark.parametrize("expand", (False, True))
def test_high_lineup_stops_cyclic_replacements_and_keeps_preparing(monkeypatch, world, expand):
    stage, fight = "3-3", (1818, 751)
    frame = page(Page.BOARD, ("出战", *fight), ("购买经验", 298, 863), stage=stage, experience_cost=4)
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 260), ("返回货币战争", 960, 899))
    lobby = home()
    # 不死途和缇宝都在阵容的后台偏好里，缇宝排在前面。
    backup = model.Unit("不死途", False, True, 2)
    tribbie = model.Unit("缇宝", False, True, 3)
    initial = board(
        slot("front", 0, CORE), slot("back", 0, BAILU), slot("back", 3, backup), slot("back", 5),
        slot("bench", 2), slot("bench", 3, tribbie), slot("bench", 4), slot("bench", 5),
        stage=stage, used=3, capacity=3, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP,
    )
    current = initial
    moves = []
    shops = []
    world.cfg.currencywars_strategy = registry.HIGH_ANAXA
    world.cfg.currencywars_type = "overclock"

    def drag(f, team, source, target, *, action):
        nonlocal current
        moves.append((source.unit.name, target.zone, target.index))
        current = apply_deployment(team, (source, target))
        if target.zone == "back":
            # 在连续调位已完成时注入两套阵容间的星级冲突。暂存中变星会触发公共层的身份保护。
            current = replace(current, slots=tuple(
                replace(s, unit=replace(tribbie, stars=3 if s.zone == "bench" else 1))
                if s.unit and s.unit.name == tribbie.name else s for s in current.slots
            ))
        return f

    def shop(f, team):
        shops.append(team)
        world.war.shop_catalog = model.ShopCatalog(team.stage, (), None, 0)
        return f

    def buy_exp(f, team, _, *, action):
        nonlocal current
        assert team == initial
        current = replace(team, capacity=4, gold=team.gold - 4)
        return f

    monkeypatch.setattr(world.war, "_settle_board", lambda f: f)
    def read_board(f):
        world.war.last_board = current
        f.capacity = (current.used, current.capacity)
        f.slots = lambda: current.slots
        f.field_slots = lambda: tuple(s for s in current.slots if s.zone != "bench")
        return f, current

    monkeypatch.setattr(world.war, "_read_board", read_board)
    monkeypatch.setattr(world.war, "_move", drag)
    monkeypatch.setattr(world.war, "_run_autonomous_shop", shop)
    monkeypatch.setattr(lineup_policy, "should_buy_exp", lambda team, _: expand and team.capacity == 3)
    monkeypatch.setattr(world.war, "_buy_exp", buy_exp)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    routes = {(frame, fight): won, (won, (960, 899)): lobby}
    state = drive(monkeypatch, world, frame, lambda s, point: setattr(s, "frame", routes[s.frame, point]))

    assert world.war.start(resume=True)
    assert shops and shops[0] == initial
    expected = [("不死途", "bench", 2), ("缇宝", "back", 5), ("缇宝", "bench", 3), ("不死途", "back", 3)]
    if expand:
        expected.append(("缇宝", "back", 5))
        assert current.used == current.capacity == 4
    assert moves == expected
    assert state.clicks == [(Page.BOARD, fight), (Page.MATCH_RESULT, (960, 899))]


def test_default_deployment_prioritizes_cost_then_stars_and_keeps_one_legal_front():
    front, back = slot("front", 0), slot("back", 0)
    strongest = slot("bench", 0, replace(BAILU, cost=5, stars=1))
    front_candidate = slot("bench", 1, replace(FILLER, cost=2, stars=2))
    weaker = slot("bench", 2, replace(FILLER, name="其他角色", cost=2, stars=1))
    current = board(front, back, weaker, front_candidate, strongest, used=0)
    assert visual_policy.default_deployment(current, {}, set()) == (front_candidate, front)
    current = apply_deployment(current, (front_candidate, front))
    assert visual_policy.default_deployment(current, {}, set()) == (strongest, back)
    assert visual_policy.default_deployment(current, {}, {(strongest.point, "back")}) == (weaker, back)


def test_default_deployment_uses_one_for_unreadable_cost_or_stars():
    target = slot("front", 0)
    missing = slot("bench", 0, replace(FILLER, stars=None))
    missing_cost = slot("bench", 1, replace(FILLER, stars=3))
    missing_stars = slot("bench", 2, replace(FILLER, cost=2, stars=None))
    current = board(target, missing, missing_cost, missing_stars, used=0)
    assert visual_policy.default_deployment(current, {}, set()) == (missing_stars, target)
    assert visual_policy.default_deployment(current, {}, {(missing_stars.point, "front")}) == (missing_cost, target)
    assert visual_policy.default_priority(missing) == (1, 1)


@pytest.mark.parametrize("zone,y", (("front", ui.FRONT_Y), ("back", ui.BACK_Y), ("bench", ui.BENCH_Y)))
@pytest.mark.parametrize("lift", (0, 12))
@pytest.mark.parametrize("brightness", (1.0, 1.1))
def test_board_card_cost_reads_both_ends_of_the_bottom_edge(zone, y, lift, brightness):
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    colors = ((128, 131, 148), (44, 130, 121), (89, 112, 226), (143, 109, 248), (209, 170, 79))
    for index, color in enumerate(colors):
        x = 500 + index * 150
        color = tuple(int(min(255, channel * brightness)) for channel in color)
        draw.rectangle((x - 41, y + 51 - lift, x + 41, y + 56 - lift), fill=color)
        draw.rectangle((x - 11, y + 41 - lift, x + 11, y + 55 - lift), fill=(255, 227, 145))
    frame = Frame(image, ())
    assert [frame.card_cost(model.Slot(zone, i, (500 + i * 150, y), True))
            for i in range(len(colors))] == [1, 2, 3, 4, 5]
    assert frame.card_cost(model.Slot(zone, 5, (1250, y), True)) is None


@pytest.mark.parametrize(("incoming_cost", "outgoing_cost", "incoming_stars", "outgoing_stars", "replaces"), (
    (3, None, 1, 1, False), (None, 2, 2, 1, False), (None, None, 2, 1, False),
    (2, 2, 2, None, False), (2, 2, None, 1, False),
    (2, 2, 2, 1, True), (3, 2, None, None, True),
))
def test_default_replacement_requires_confirmed_improvement(
        incoming_cost, outgoing_cost, incoming_stars, outgoing_stars, replaces):
    outgoing = slot("back", 3, replace(BAILU, cost=outgoing_cost, stars=outgoing_stars, equipment=0))
    incoming = slot("bench", 3, replace(FILLER, cost=incoming_cost, stars=incoming_stars, equipment=0))
    team = board(slot("front", 0, replace(CORE, equipment=1)), outgoing, incoming,
                 used=2, capacity=2)
    assert visual_policy.default_deployment(team, {}, set()) == ((incoming, outgoing) if replaces else None)


@pytest.mark.parametrize(("left", "right"), (
    ((255, 255, 255), (255, 255, 255)),
    ((116, 111, 237), (116, 111, 237)),  # 蓝、紫两档之间，不能确认费用。
    ((89, 112, 226), (143, 109, 248)),
))
def test_board_card_cost_rejects_unrelated_or_inconsistent_edges(left, right):
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    x, y = ui.BENCH_POINTS[3]
    draw.rectangle((x - 40, y + 51, x - 24, y + 56), fill=left)
    draw.rectangle((x + 23, y + 51, x + 38, y + 56), fill=right)
    assert Frame(image, ()).card_cost(model.Slot("bench", 3, (x, y), True)) is None


@pytest.mark.parametrize(("incoming_stars", "outgoing_stars", "replaces"), (
    (2, 1, True), (2, None, False), (None, 1, False),
))
def test_default_same_copy_upgrade_uses_confirmed_stars_without_requiring_cost(
        incoming_stars, outgoing_stars, replaces):
    outgoing = slot("back", 0, replace(BAILU, stars=outgoing_stars, equipment=0))
    incoming = slot("bench", 0, replace(BAILU, stars=incoming_stars, equipment=0))
    team = board(slot("front", 0, replace(CORE, equipment=1)), outgoing, incoming, used=2, capacity=2)
    assert visual_policy.default_deployment(team, {incoming: outgoing}, set()) == ((incoming, outgoing) if replaces else None)


@pytest.mark.parametrize(("incoming_cost", "outgoing_cost", "incoming_stars", "outgoing_stars", "same_copy", "surplus"), (
    (3, None, 1, 1, False, False), (None, 2, 2, 1, False, False),
    (2, 2, 2, None, False, False), (None, None, None, 1, True, False),
    (2, 3, 1, 1, False, True), (None, None, 1, 2, True, True),
))
def test_default_surplus_keeps_unconfirmed_replacements_at_full_capacity(
        incoming_cost, outgoing_cost, incoming_stars, outgoing_stars, same_copy, surplus):
    field = (*[slot("front", i, replace(CORE, equipment=1)) for i in range(4)],
             *[slot("back", i, replace(BAILU, equipment=1)) for i in range(5)])
    outgoing = slot("back", 5, replace(BAILU, cost=outgoing_cost, stars=outgoing_stars, equipment=0))
    incoming = slot("bench", 0, replace(BAILU if same_copy else FILLER,
                                        cost=incoming_cost, stars=incoming_stars, equipment=0))
    team = board(*field, outgoing, incoming, used=10, capacity=10)
    copies = {incoming: outgoing} if same_copy else {}
    assert visual_policy.default_deployment(team, copies, set()) is None
    assert visual_policy.default_surplus(team, copies) == ((incoming,) if surplus else ())
    # 真正需要腾备战位时仍沿用原来的候补降级顺序，不堵住奖励派发。
    assert visual_policy.default_surplus(team, copies, make_space=True) == (incoming,)


@pytest.mark.parametrize("used,limit", ((9, 8), (9, 9)))
def test_halo_population_can_exceed_the_number_of_visible_cards(monkeypatch, used, limit):
    image = CANVAS.copy()
    if used > limit:
        ImageDraw.Draw(image).rectangle((904, 233, 1030, 267), fill=(238, 68, 57))
    frame = Frame(image, labels((f"{used}/{limit}", 960, 260)))
    field = (slot("front", 0, CORE), *(slot("back", index, BAILU) for index in range(7)))
    monkeypatch.setattr(frame, "assigned_halo", lambda point: point == field[0].point)
    assert frame.capacity == (used, limit)
    assert frame.field_count_matches(field)
    assert not frame.field_count_matches(field[1:])


def test_halo_population_disambiguates_a_double_digit_crop(monkeypatch):
    frame = Frame(CANVAS, labels(("备战阶段", 470, 45), ("3-5", 470, 78), ("10/10", 960, 260)))
    front = slot("front", 0, CORE)
    field = (front, *(slot("back", index, BAILU) for index in range(8)))
    monkeypatch.setattr(frame, "read_local", lambda area, **_: "0/10" if area == ui.BOARD_CAPACITY_DIGITS else "10/10")
    monkeypatch.setattr(frame, "field_slots", lambda: field)
    monkeypatch.setattr(frame, "assigned_halo", lambda point: point == front.point)
    assert frame.capacity == (10, 10)
    assert frame.field_count_matches(field)


def test_extra_population_halo_can_be_excluded_from_default_selection():
    frame = page(Page.HALO, ("天才医师", 420, 436), ("该角色获得40%治疗强度。", 450, 527),
                 ("高傲巨人", 1480, 436), ("上阵该角色占用2团队规模。", 1480, 553),
                 ("敌人难度+5", 1470, 723))
    assert frame.halo_uses_extra_capacity(1)
    assert not frame.halo_uses_extra_capacity(0)
    assert frame.halo_effect(allow_support=True, allowed=(0,))[1] == 0


def test_default_replaces_lower_stars_and_preserves_equipped_and_halo_slots():
    locked_front = slot("front", 0, replace(FILLER, has_halo=True, equipment=0))
    equipped_front = slot("front", 1, replace(FILLER, name="有装备的角色", equipment=1))
    low = slot("front", 2, replace(CORE, stars=1, equipment=0))
    high = slot("bench", 0, replace(CORE, stars=3, equipment=0))
    extra = slot("bench", 1, replace(BAILU, equipment=0))
    current = board(locked_front, equipped_front, low, high, extra, used=3)
    assert visual_policy.default_deployment(current, {high: low}, set()) == (high, low)
    assert visual_policy.default_deployment(current, {high: locked_front}, set()) is None
    assert visual_policy.default_surplus(current, {high: low}) == (extra,)


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
@pytest.mark.parametrize("mascot_count", (1, 2))
def test_default_replaces_a_character_without_dragging_peppy(monkeypatch, world, mascot_count):
    world.war.configured_strategy = registry.DEFAULT_STRATEGY
    world.war._set_strategy_for_mode("normal")
    fighting = battle(True)
    monkeypatch.setattr(world.war, "_advance_autonomous_board", lambda f: fighting)
    count = 6 + mascot_count
    centers = tuple(round(960 + (i - (count - 1) / 2) * 142) for i in range(count))
    mascot_points = tuple((x, ui.BACK_Y) for x in centers[-mascot_count:])
    outgoing = (centers[-mascot_count - 1], ui.BACK_Y)
    incoming, spare = ui.BENCH_POINTS[:2]
    capacity = 2 + mascot_count
    with Image.open("assets/images/screen/currency_wars/s2_peppy.png") as mascot:
        base = CANVAS.copy()
        draw = ImageDraw.Draw(base)
        for x in centers:
            draw.rectangle((x - 60, 598, x + 60, 731), outline=(120, 170, 176), width=2)
        for x, y in mascot_points:
            base.paste(mascot, (x - 39, y - 33))

    def screenshot(weak, strong, used):
        image = base.copy()
        draw = ImageDraw.Draw(image)
        fx, fy = 745, ui.FRONT_Y
        draw.ellipse((fx - 25, fy - 24, fx + 25, fy + 24), fill=(185, 120, 210))
        for (x, y), cost in ((weak, 2), (strong, 3)):
            if cost == 2:
                draw.rectangle((x - 30, y - 24, x, y + 29), fill=(173, 93, 28))
            else:
                draw.ellipse((x - 28, y - 14, x + 29, y + 23), fill=(57, 199, 144))
            shift = 36 if y == ui.BENCH_Y else 44
            draw.rectangle((x + shift - 3, y - 43, x + shift + 3, y - 38), fill="white")
            draw.rectangle((x - 40, y + 51, x + 38, y + 56), fill=tuple(ui.CARD_COST_PALETTE[cost - 1]))
        frame = Frame(image, labels((f"{used}/{capacity}", 960, 260)))
        frame.__dict__.update(page=Page.BOARD, stage="3-4")
        return frame

    before = screenshot(outgoing, incoming, capacity)
    parked = screenshot(spare, incoming, capacity - 1)
    after = screenshot(spare, outgoing, capacity)
    _, team = world.war._read_default_board(before)
    assert team.used == len(team.field) == capacity
    assert tuple(s.point for s in team.field if s.blocked and s.unit is None) == mascot_points

    state = drive(monkeypatch, world, before)
    routes = {before: (outgoing, spare, parked), parked: (incoming, outgoing, after)}

    def drag(start, end, **_):
        source, target, updated = routes[state.frame]
        assert start == pytest.approx((source[0] / 1920, source[1] / 1080))
        assert end == pytest.approx((target[0] / 1920, target[1] / 1080))
        state.frame = updated
        return True

    world.auto.drag_mouse.side_effect = drag
    assert world.war._run_autonomous_prepare(before) is fighting and state.frame is after
    assert world.auto.drag_mouse.call_count == 2
    assert state.clicks == []


def test_default_sells_surplus_but_keeps_a_candidate_for_the_next_level():
    field = slot("front", 0, replace(CORE, stars=2))
    copy = slot("bench", 0, replace(CORE, stars=1, equipment=0))
    possible = slot("bench", 1, replace(BAILU, equipment=0))
    spare = slot("back", 0)
    current = board(field, spare, copy, possible, used=3, capacity=3)
    assert visual_policy.default_surplus(current, {copy: field}) == (copy,)
    assert visual_policy.default_surplus(current, {copy: field}, make_space=True) == (copy, possible)
    assert visual_policy.default_surplus(replace(current, used=10, capacity=10), {copy: field}) == (copy, possible)


def test_default_dual_role_leaves_the_only_front_slot_for_the_front_only_card():
    front = slot("front", 1)
    back = slot("back", 0)
    flex = slot("bench", 0, replace(FILLER, stars=3))
    fixed = slot("bench", 1, CORE)
    current = board(slot("front", 0, FILLER), front, back, flex, fixed, used=1)
    assert visual_policy.default_deployment(current, {}, set()) == (flex, back)


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_default_preparation_uses_only_visual_deployment_and_keeps_playing_on_sale_failure(monkeypatch, world):
    world.war.configured_strategy = registry.DEFAULT_STRATEGY
    world.war._set_strategy_for_mode("normal")
    first = slot("front", 0, FILLER)
    target = slot("back", 0)
    candidate = slot("bench", 0, replace(BAILU, stars=2, equipment=0))
    surplus = slot("bench", 1, replace(FILLER, equipment=0))
    current = board(first, target, candidate, surplus, used=1, stage="1-3")
    prepared = apply_deployment(current, (candidate, target))
    before = page(Page.BOARD, stage=current.stage)
    after = page(Page.BOARD, ("出战", 1818, 748), stage=current.stage)
    fighting = battle(True)
    for f, b in ((before, current), (after, prepared)):
        monkeypatch.setattr(f, "slots", lambda b=b: b.slots)
        monkeypatch.setattr(f, "deployed_copy", lambda s, _: first if s is surplus else None)
        f.__dict__["capacity"] = b.used, b.capacity
        monkeypatch.setattr(f, "slot_mark", lambda p: np.random.default_rng(p).integers(0, 255, (61, 60, 3), dtype=np.uint8))
        monkeypatch.setattr(f, "slot_portrait_matches", lambda *_: True)
    monkeypatch.setattr(world.war, "_settle_board", lambda f: f)
    monkeypatch.setattr(world.war, "_gather", lambda f: f)
    monkeypatch.setattr(world.war, "_read_default_board", lambda f, **_: (f, current if f == before else prepared))
    shop = Mock(side_effect=AssertionError("默认策略不应访问商店"))
    detail_scan = Mock(side_effect=AssertionError("部署不应逐张读取详情"))
    monkeypatch.setattr(world.war, "_shop", shop)
    monkeypatch.setattr(world.war, "_open_detail", detail_scan)
    sale = Mock(side_effect=task.CurrencyWarsActionUnready("出售前原格变化"))
    monkeypatch.setattr(world.war, "_sell_reserve", sale)
    state = drive(monkeypatch, world, before, lambda s, _: setattr(s, "frame", fighting))

    def moved(f, b, source, destination, *, action):
        assert f is before and (source.point, destination) == (candidate.point, target)
        # 默认阵容按卡位命名，移动时不能与姓名缓存比对。
        assert action.source.evidence.matches(b.stage, source) and not action.allow_core_withdrawal
        state.frame = world.war.frame = after
        return after

    monkeypatch.setattr(world.war, "_move", moved)
    monkeypatch.setattr(after, "inventory_items", lambda: ())
    assert world.war._run_autonomous_prepare(before) is fighting
    sale.assert_called_once()
    assert sale.call_args.args[1].point == surplus.point
    assert sale.call_args.kwargs["anonymous"].deployed_copy == first.point
    assert state.clicks == [(Page.BOARD, (1818, 748))]
    assert state.keys == []
    shop.assert_not_called()
    detail_scan.assert_not_called()


def _visual_slot_frames(monkeypatch, frame, team):
    units = {s.point: s.unit for s in team.slots if s.unit}
    marks = {point: np.random.default_rng((unit.cost or 0, unit.stars)).integers(0, 255, (61, 60, 3), dtype=np.uint8)
             for point, unit in units.items()}
    monkeypatch.setattr(frame, "slot_mark", lambda p: marks[p])
    monkeypatch.setattr(frame, "slot_portrait_matches", lambda p, mark: p in marks and np.array_equal(marks[p], mark))
    monkeypatch.setattr(frame, "card_cost", lambda s: units[s.point].cost)
    monkeypatch.setattr(frame, "card_equipment", lambda s: units[s.point].equipment)
    monkeypatch.setattr(frame, "card_stars", lambda s, **_: units[s.point].stars)


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_default_does_not_try_the_other_row_after_the_game_rejects_a_duplicate(monkeypatch, world):
    world.war.configured_strategy = registry.DEFAULT_STRATEGY
    world.war._set_strategy_for_mode("normal")
    front, back = slot("front", 1), slot("back", 0)
    fielded = slot("front", 0, FILLER)
    duplicate = slot("bench", 0, replace(FILLER, name="备战席第 1 格角色", stars=3))
    candidate = slot("bench", 1, replace(CORE, name="备战席第 2 格角色"))
    current = board(fielded, front, back, duplicate, candidate, used=1)
    before = page(Page.BOARD, stage=current.stage, capacity=(1, 3))
    refused = page(Page.BOARD, ("无法上阵同名角色", 960, 328), stage=current.stage, capacity=(1, 3))
    for f in (before, refused):
        _visual_slot_frames(monkeypatch, f, current)
        monkeypatch.setattr(f, "slot_occupied", lambda p: p in {s.point for s in current.slots if s.occupied})
        monkeypatch.setattr(f, "deployed_copy", lambda *_: None)
        monkeypatch.setattr(f, "card_stars", lambda s, **kw: s.unit.stars if s.unit else None)
    state = drive(monkeypatch, world, before)
    world.auto.drag_mouse.side_effect = lambda *args, **kwargs: setattr(state, "frame", refused) or True
    monkeypatch.setattr(world.war, "_read_default_board", lambda f, **kw: (f, current))
    monkeypatch.setattr(world.war, "_recover_preparation", lambda *args, **kwargs: state.frame)
    policy = world.war.autonomous_strategy
    _, team = world.war._read_board(before)
    action = policy.decide_prep(model.PrepSnapshot(team))
    assert action.source.point == duplicate.point
    assert world.war._execute_autonomous_prep(before, team, action) is refused
    world.auto.drag_mouse.assert_called_once()
    _, updated = world.war._read_board(refused)
    assert policy.decide_prep(model.PrepSnapshot(updated)).source.point == candidate.point
    assert (current.stage, duplicate.point) in policy.duplicates


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_default_deployment_keeps_a_skip_when_input_was_sent_without_receipt(monkeypatch, world):
    world.war.configured_strategy = registry.DEFAULT_STRATEGY
    world.war._set_strategy_for_mode("normal")
    source, target = slot("bench", 0, replace(CORE, name="备战席第 1 格角色")), slot("front", 0)
    team = board(source, target, stage="1-1", used=0)
    before = page(Page.BOARD, stage=team.stage, capacity=(team.used, team.capacity))
    _visual_slot_frames(monkeypatch, before, team)
    monkeypatch.setattr(before, "slot_occupied", lambda p: p == source.point)
    monkeypatch.setattr(before, "deployed_copy", lambda *_: None)
    monkeypatch.setattr(before, "card_stars", lambda s, **_: s.unit.stars if s.unit else None)
    monkeypatch.setattr(world.war, "_read_default_board", lambda f, **_: (f, team))
    drive(monkeypatch, world, before)
    world.auto.drag_mouse.return_value = True

    monkeypatch.setattr(world.war, "_recover_preparation", lambda *args, **kwargs: before)
    policy = world.war.autonomous_strategy
    _, observed = world.war._read_board(before)
    action = policy.decide_prep(model.PrepSnapshot(observed))
    assert (action.source.point, action.target.point) == (source.point, target.point)
    assert world.war._execute_autonomous_prep(before, observed, action) is before
    world.auto.drag_mouse.assert_called_once()
    assert (team.stage, source.point) in policy.duplicates
    assert not isinstance(policy.decide_prep(model.PrepSnapshot(observed)), model.MoveUnitAction)


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
@pytest.mark.parametrize(("restore_sent", "same_face"), [(False, True), (True, True), (True, False)])
def test_default_replacement_rechecks_a_parked_front_after_restore(monkeypatch, world, restore_sent, same_face):
    world.war.configured_strategy = registry.DEFAULT_STRATEGY
    world.war._set_strategy_for_mode("normal")
    outgoing = slot("front", 0, replace(FILLER, back=False, cost=1, equipment=0))
    incoming = slot("bench", 0, replace(CORE, name="备战席第 1 格角色", cost=4))
    spare = slot("bench", 1)
    original = board(outgoing, incoming, spare, stage="1-1", used=1, capacity=1)
    parked = apply_deployment(original, (outgoing, spare))
    stored = replace(spare, occupied=True, unit=outgoing.unit)
    restorable = replace(parked, slots=(replace(outgoing, occupied=False, unit=None),
                                        replace(incoming, blocked=True), stored))
    restored = apply_deployment(restorable, (stored, restorable.slots[0]))

    def frame_of(team, *, unstable=False):
        frame = Frame(CANVAS.copy(), ())
        frame.__dict__.update(page=Page.BOARD, stage=team.stage, capacity=(team.used, team.capacity), gold=0)
        _visual_slot_frames(monkeypatch, frame, team)
        monkeypatch.setattr(frame, "slot_occupied", lambda p: any(s.point == p and s.occupied for s in team.slots))
        monkeypatch.setattr(frame, "deployed_copy", lambda *_: None)
        if unstable:
            frame.card_stars = lambda s, **_: 4 if s.point == incoming.point or (
                not restore_sent and s.point == spare.point and s.unit) else outgoing.unit.stars
        return frame

    before = frame_of(original)
    middle = frame_of(parked, unstable=True)
    ready, after = frame_of(restorable), frame_of(restored)
    teams = {before: original, middle: parked, ready: restorable, after: restored}
    monkeypatch.setattr(world.war, "_read_default_board", lambda f, **_: (f, teams[f]))
    state = drive(monkeypatch, world, before)
    drags = []

    def drag(start, end, **_):
        src = tuple(round(value * scale) for value, scale in zip(start, (1920, 1080)))
        dst = tuple(round(value * scale) for value, scale in zip(end, (1920, 1080)))
        drags.append((src, dst))
        if state.frame is before:
            assert (src, dst) == (outgoing.point, spare.point)
            state.frame = middle
        else:
            assert (src, dst) == (spare.point, outgoing.point)
            if state.frame is ready:
                state.frame = after
            else:
                assert restore_sent and state.frame is middle
        return True

    world.auto.drag_mouse.side_effect = drag
    _, observed = world.war._read_board(before)
    action = world.war.autonomous_strategy.decide_prep(model.PrepSnapshot(observed))
    assert action.hold_step and action.remaining[0][0].point == incoming.point
    assert world.war._execute_autonomous_prep(before, observed, action) is middle
    assert drags == [(outgoing.point, spare.point)]

    # 接替者被锁定，回场前星级波动时可重读，回场已派发时只能等待同一笔回执。
    teams[middle] = restorable
    _, actual = world.war._read_board(middle)

    def recover(stage, operation, error, **kwargs):
        assert isinstance(error, task.CurrencyWarsReceiptTimeout if restore_sent else task.CurrencyWarsActionUnready)
        assert len(drags) == (2 if restore_sent else 1)
        state.frame = after if restore_sent else ready
        return world.war._observe()

    monkeypatch.setattr(world.war, "_recover_preparation", recover)
    if same_face:
        assert world.war._resume_deployment(middle, actual) is after
        assert world.war.held_deployment is None
    else:
        # 同费同星的新角色占了原位。不能沿用原编号，也不能再拖一次。
        other = np.random.default_rng(100).integers(0, 255, (61, 60, 3), dtype=np.uint8)
        mark = after.slot_mark
        after.slot_mark = lambda p: other if p == outgoing.point else mark(p)
        after.slot_portrait_matches = lambda p, face: np.array_equal(after.slot_mark(p), face)
        with pytest.raises(task.CurrencyWarsUnavailable, match="无法核实落点或回场"):
            world.war._resume_deployment(middle, actual)
        assert world.war.held_deployment is not None
    assert drags == [(outgoing.point, spare.point), (spare.point, outgoing.point)]


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_default_equipment_visits_each_card_once_by_cost_then_stars_across_both_rows(world):
    world.war.configured_strategy = registry.DEFAULT_STRATEGY
    world.war._set_strategy_for_mode("normal")
    policy = world.war.autonomous_strategy
    low = slot("front", 0, FILLER)
    high = slot("back", 0, replace(BAILU, cost=4, stars=1))
    mid = slot("front", 1, replace(CORE, cost=3, stars=3))
    reserve = slot("bench", 0, replace(CER, stars=4))
    full = slot("back", 1, replace(CER, stars=4, equipment=3))
    current = board(low, mid, high, reserve, full)
    state = model.PrepSnapshot(current, inventory_layout=(((1844, 240), None),))
    for chosen in (high, mid, low):
        assert policy.decide_prep(state) == model.ScanRecommendationsAction((chosen,))
    assert policy.decide_prep(state) == model.AdvanceBoardAction()
    following = replace(state, board=replace(current, stage="1-4"))
    assert policy.decide_prep(following) == model.ScanRecommendationsAction((high,))
    policy.reset_match()
    assert policy.decide_prep(state) == model.ScanRecommendationsAction((high,))


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_default_opening_waits_for_free_supplies_and_never_clicks_fight_with_an_empty_front(monkeypatch, world):
    stage = "1-1"
    message = Frame(CANVAS, labels(("提示", 960, 410), ("前台区域无角色，无法出战", 960, 525), ("确认", 977, 672)))
    initial = page(Page.BOARD, ("出战", 1818, 748), stage=stage, capacity=(0, 3), gold=3)
    orbs = page(Page.BOARD, stage=stage, capacity=(0, 3), gold=3)
    collected = page(Page.BOARD, stage=stage, capacity=(0, 3), gold=6)
    monkeypatch.setattr(initial, "opening_orbs", lambda: ())
    monkeypatch.setattr(orbs, "opening_orbs", lambda: ((1430, 481),))
    for f in (initial, orbs, collected):
        monkeypatch.setattr(f, "reward_orbs", lambda: ())
        monkeypatch.setattr(f, "bench_slots", lambda: (slot("bench", 0),))
    assert message.page == Page.EMPTY_FRONT
    state = drive(monkeypatch, world, message, lambda s, _: setattr(s, "frame", initial))
    assert world.war._play_step(message) is initial
    with pytest.raises(task.CurrencyWarsActionUnready, match="前台角色"):
        world.war._finish_preparation(initial, board(stage=stage, used=0))

    def collect(f, find, receipt, *args, **kwargs):
        assert f is orbs and find(f) == ((1344, 481), (1518, 481))
        assert receipt(collected)
        return collected

    state.frame = orbs
    monkeypatch.setattr(world.war, "_drag_to", collect)
    assert world.war._gather(initial) is collected
    assert state.clicks == [(Page.EMPTY_FRONT, (977, 672))]


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
@pytest.mark.parametrize("outcome", (
    "gift", "purchase", "full_back", "full_bench", "free_refresh", "receipt_lost", "unavailable", "stopped", "timeout",
))
def test_default_opening_fills_the_empty_front_before_fighting(monkeypatch, world, outcome):
    world.cfg.currencywars_strategy = registry.DEFAULT_STRATEGY
    world.cfg.currencywars_time_limit = 1
    stage = "1-1"
    shop_button, refresh_button, fight_button = (1624, 983), (1621, 487), (1818, 751)
    front_offer = model.Offer(FILLER.name, 1, (739, 194), 1, front=True, back=True)
    expensive_front = model.Offer("花火", 2, (1008, 194), 2, front=True)
    rear_offer = model.Offer(BAILU.name, 1, (470, 194), 0, back=True)
    starter_cards = {"gift": replace(FILLER, cost=1), "full_bench": model.Unit("娜塔莎", False, True, 1)}
    starter = slot("bench", 2, starter_cards.get(outcome))
    full_back = outcome == "full_back"
    back_cards = (CER, BAILU) if full_back else (None, None)
    bench_cards = (None, None) if full_back else (CER, BAILU)
    opening = board(slot("front", 0), *(slot("back", i, card) for i, card in enumerate(back_cards)), slot("back", 2),
                    *(slot("bench", i, card) for i, card in enumerate(bench_cards)), starter,
                    stage=stage, used=2 if full_back else 0, capacity=2 if full_back else 3, gold=3)
    boards = {}

    def board_frame(team):
        frame = page(Page.BOARD, ("商店", *shop_button), ("出战", *fight_button),
                     stage=stage, capacity=(team.used, team.capacity), gold=team.gold)
        boards[frame] = team
        frame.slots = lambda: team.slots
        frame.field_slots = lambda: tuple(s for s in team.slots if s.zone != "bench")
        frame.bench_slots = lambda: tuple(s for s in team.slots if s.zone == "bench")
        frame.slot_occupied = lambda point: any(s.point == point and s.occupied for s in team.slots)
        frame.card_stars = lambda s, **_: s.unit.stars
        frame.card_cost = lambda s: s.unit.cost
        frame.card_equipment = lambda _: 0
        frame.card_role = lambda s: ((False, False) if outcome == "gift" and s == starter
                                     else (s.unit.front, s.unit.back))
        frame.deployed_copy = lambda *_: None
        frame.reward_orbs = frame.opening_orbs = frame.inventory_items = lambda: ()
        return frame

    initial = board_frame(opening)
    # 满备战席先部署一名后台，购买落在刚腾出的备战位。
    shop_team = (apply_deployment(opening, (slot("bench", 0, CER), slot("back", 0)))
                 if outcome == "full_bench" else opening)
    purchase_slot = slot("bench", 0 if outcome == "full_bench" else 2)
    recruited = board_frame(replace(shop_team, gold=2, slots=tuple(
        replace(s, unit=replace(FILLER, cost=1), occupied=True) if s == purchase_slot else s for s in shop_team.slots
    )))
    available = page(Page.SHOP, ("收起", *shop_button), ("刷新", *refresh_button),
                     stage=stage, gold=3, offers=(rear_offer, front_offer, expensive_front), shop_refresh_price=2)
    sold = page(Page.SHOP, ("收起", *shop_button), stage=stage, gold=2, offers=(rear_offer, expensive_front))
    sold.shop_changed = lambda old, column: old is available and column == front_offer.column
    starting_shop = available
    if outcome in ("free_refresh", "unavailable"):
        free = outcome == "free_refresh"
        starting_shop = page(Page.SHOP, ("收起", *shop_button), ("免费刷新" if free else "刷新", *refresh_button),
                             stage=stage, gold=3, offers=(rear_offer, replace(expensive_front, cost=4)),
                             shop_refresh_price=0 if free else 2)
        available.shop_catalog_changed = lambda old: old is starting_shop
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 260), ("返回货币战争", 960, 899))
    lobby = home()
    moves = []

    def click(state, point):
        current = state.frame
        if current in boards and point == fight_button:
            assert boards[current].front_count == 1
            state.frame = won
            return
        if current in boards and point == shop_button:
            assert boards[current] == shop_team
            if outcome == "stopped":
                task.pause_ctl.checkpoint.side_effect = RunStopRequested()
            elif outcome == "timeout":
                world.now[0] = world.war.deadline
            state.frame = starting_shop
            return
        state.frame = {
            (starting_shop, refresh_button): available,
            (available, front_offer.point): available if outcome == "receipt_lost" else sold,
            (available if outcome == "receipt_lost" else sold, shop_button): recruited,
            (starting_shop, shop_button): initial if outcome == "unavailable" else recruited,
            (won, (960, 899)): lobby,
        }[current, point]

    state = drive(monkeypatch, world, initial, click)

    def deploy(start, end, **_):
        team = boards[state.frame]
        source = next(s for s in team.slots if s.point == (round(start[0] * 1920), round(start[1] * 1080)))
        target = next(s for s in team.slots if s.point == (round(end[0] * 1920), round(end[1] * 1080)))
        moves.append((source.unit.name, target.zone))
        state.frame = board_frame(apply_deployment(team, (source, target)))
        return True

    world.auto.drag_mouse.side_effect = deploy
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))

    if outcome == "unavailable":
        with pytest.raises(task.CurrencyWarsUnavailable, match="重开未完成.*按 ESC 后未确认"):
            world.war.start(resume=True)
        assert state.frame is initial and not moves
        assert state.clicks == [(Page.BOARD, shop_button), (Page.SHOP, shop_button)]
        assert state.keys == [(Page.BOARD, "esc")] * 2
    elif outcome in ("stopped", "timeout"):
        error = RunStopRequested if outcome == "stopped" else task.CurrencyWarsBudgetExceeded
        with pytest.raises(error):
            world.war.start(resume=True)
        assert state.frame is starting_shop and not moves
        assert state.clicks == [(Page.BOARD, shop_button)]
    else:
        assert world.war.start(resume=True)
        assert state.frame is lobby
        expected = {
            "full_back": [(CER.name, "bench"), (FILLER.name, "front")],
            "full_bench": [(CER.name, "back"), (FILLER.name, "front"), (BAILU.name, "back")],
        }.get(outcome, [(FILLER.name, "front"), (CER.name, "back"), (BAILU.name, "back")])
        assert moves == expected
        shop_clicks = [(Page.BOARD, shop_button)]
        if outcome == "free_refresh":
            shop_clicks.append((Page.SHOP, refresh_button))
        shop_clicks.extend(((Page.SHOP, front_offer.point), (Page.SHOP, shop_button)))
        assert state.clicks == [
            *([] if outcome == "gift" else shop_clicks),
            (Page.BOARD, fight_button), (Page.MATCH_RESULT, (960, 899)),
        ]


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
@pytest.mark.parametrize("outcome", (
    "single", "weekly", "loop",
    "late_front", "later_board", "abandon_returns_original", "abandon_returns_saved",
    "limit", "no_settlement", "stopped", "timeout",
))
def test_default_opening_restart_settles_once_and_plays_the_new_match(monkeypatch, world, outcome):
    world.cfg.currencywars_strategy = registry.DEFAULT_STRATEGY
    world.cfg.currencywars_unfinished_match = "resume"
    world.cfg.currencywars_time_limit = 1
    stage = "1-1"
    shop_button, fight_button = (1624, 983), (1818, 751)

    def preparation(team):
        frame = page(Page.BOARD, ("商店", *shop_button), ("出战", *fight_button),
                     stage=team.stage, capacity=(team.used, team.capacity), gold=team.gold)
        frame.slots = lambda: team.slots
        frame.field_slots = lambda: tuple(s for s in team.slots if s.zone != "bench")
        frame.deployed_copy = lambda *_: None
        return frame

    empty_team = board(slot("front", 0), slot("back", 0), slot("bench", 0, BAILU), slot("bench", 1),
                       stage="2-3" if outcome == "later_board" else stage, used=0, gold=3)
    ready_team = board(slot("front", 0, CORE), slot("back", 0), slot("bench", 0), slot("bench", 1),
                       stage=stage, used=1, gold=3)
    blocked, ready = preparation(empty_team), preparation(ready_team)
    shop = page(Page.SHOP, ("收起", *shop_button), ("刷新", 1621, 487), stage=stage, gold=3,
                shop_refresh_price=2, offers=(model.Offer(BAILU.name, 2, (470, 194), 0, back=True),))
    lobby = home()
    menu = mode(("进入标准博弈", 1692, 961))
    ranks = rank()
    saved = mode(("继续进度", 1692, 961), ("结束并结算", 1397, 961), ("标准博弈", 646, 156))
    prompt = active_match_exit_dialog()
    abandon_point = (770, 743)
    abandoned = page(Page.MATCH_RESULT, ("对局失败", 960, 233), ("返回货币战争", 960, 899))
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    state = SimpleNamespace(frame=lobby, clicks=[], keys=[], launches=[])
    routes = {
        (lobby, (1600, 972)): menu, (menu, (1692, 961)): ranks, (saved, (1692, 961)): ready,
        (blocked, shop_button): shop, (shop, shop_button): blocked,
        (prompt, abandon_point): (prompt if outcome == "no_settlement"
                                  else ready if outcome == "abandon_returns_original"
                                  else lobby if outcome == "abandon_returns_saved" else abandoned),
        (abandoned, (960, 899)): lobby,
        (ready, fight_button): won, (won, (960, 899)): lobby,
    }

    def click(point, *, press_duration):
        state.clicks.append((state.frame, point))
        if state.frame is ranks and point == (1680, 965):
            state.launches.append(world.war.deadline)
            state.frame = blocked if len(state.launches) == 1 or outcome == "limit" else ready
        elif outcome == "abandon_returns_saved" and state.frame is lobby and state.launches:
            assert point == (1600, 972)
            state.frame = saved
        else:
            state.frame = routes[state.frame, point]
        return True

    def press(key):
        assert key == "esc"
        state.keys.append(key)
        assert state.frame is blocked
        state.frame = prompt
        if outcome == "stopped":
            task.pause_ctl.checkpoint.side_effect = RunStopRequested()
        elif outcome == "timeout":
            world.now[0] = world.war.deadline
        return True

    monkeypatch.setattr(world.war, "_capture", lambda: state.frame)
    if outcome == "late_front":
        restart_match = world.war._restart_match

        def restart_with_new_front(frame, **kwargs):
            state.frame = ready
            return restart_match(frame, **kwargs)

        monkeypatch.setattr(world.war, "_restart_match", restart_with_new_front)
    monkeypatch.setattr(world.war, "_read_default_board",
                        lambda f, **_: (f, empty_team if f is blocked else ready_team))
    monkeypatch.setattr(world.war, "_gather", lambda f: f)
    monkeypatch.setattr(world.war, "_equip", lambda f, _: f)
    if outcome == "later_board":
        prepare = world.war._run_autonomous_prepare

        def stuck_preparation(f):
            if f is blocked:
                raise task.CurrencyWarsActionUnready("无法完成备战")
            return prepare(f)

        monkeypatch.setattr(world.war, "_run_autonomous_prepare", stuck_preparation)
    on_result = Mock()
    monkeypatch.setattr(world.war, "_on_match_result", on_result)
    reward_checks = []

    def rewards(f):
        reward_checks.append(world.war.result)
        return f, (18000 if world.war.result is True else 0, 18000), False

    monkeypatch.setattr(world.war, "_check_weekly_reward", rewards)
    world.auto.click_element_with_pos.side_effect = click
    world.auto.press_key.side_effect = press

    if outcome == "limit":
        with pytest.raises(task.CurrencyWarsUnavailable, match="已达开局重开上限"):
            world.war.start()
        assert state.frame is menu
        assert state.keys == ["esc"] * (task.MAX_MATCH_RESTARTS + 1)
        assert state.clicks.count((prompt, abandon_point)) == task.MAX_MATCH_RESTARTS + 1
        assert state.launches == [60] * (task.MAX_MATCH_RESTARTS + 1)
        assert not reward_checks
        on_result.assert_not_called()
    elif outcome in ("no_settlement", "stopped", "timeout"):
        error = {"no_settlement": task.CurrencyWarsUnavailable, "stopped": RunStopRequested,
                 "timeout": task.CurrencyWarsBudgetExceeded}[outcome]
        with pytest.raises(error):
            world.war.start()
        assert state.frame is prompt and state.keys == ["esc"] and state.launches == [60]
        assert state.clicks.count((prompt, abandon_point)) == (1 if outcome == "no_settlement" else 0)
        assert not reward_checks
        on_result.assert_not_called()
    else:
        assert world.war.start(weekly=outcome == "weekly", loop=outcome == "loop")
        restarted = outcome not in ("late_front", "abandon_returns_original", "abandon_returns_saved")
        escape_count = int(outcome != "late_front")
        assert state.frame is lobby
        assert state.keys == ["esc"] * escape_count and state.launches == [60] * (1 + restarted)
        assert state.clicks.count((prompt, abandon_point)) == int(outcome != "late_front")
        assert state.clicks.count((ready, fight_button)) == 1
        assert reward_checks == ([None, True] if outcome == "weekly" else [True])
        assert world.war._loop_matches == (1 if outcome == "loop" else 0)
        on_result.assert_called_once_with(won)
    assert (blocked, fight_button) not in state.clicks


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_default_sale_uses_slot_receipt_without_role_name_or_exact_refund(monkeypatch, world):
    world.war.configured_strategy = registry.DEFAULT_STRATEGY
    world.war._set_strategy_for_mode("normal")
    tile = slot("bench", 1, replace(FILLER, name="备战席第 2 格角色", equipment=0, cost=1))
    stage = "1-4"
    before = page(Page.BOARD, stage=stage, gold=None, capacity=(0, 3))
    detail = page(Page.DETAIL, ("出售", 1770, 917), stage=stage)
    after = page(Page.BOARD, stage=stage, gold=42)
    monkeypatch.setattr(before, "slot_occupied", lambda point: point == tile.point)
    state = drive(monkeypatch, world, before, lambda s, p: setattr(s, "frame", detail if p == tile.point else after))
    portrait = np.random.default_rng(3).integers(0, 255, (61, 60, 3), dtype=np.uint8)
    monkeypatch.setattr(before, "slot_mark", lambda _: portrait)
    monkeypatch.setattr(before, "slot_portrait_matches", lambda p, m: np.array_equal(m, portrait))
    monkeypatch.setattr(before, "card_cost", lambda _: 1)
    monkeypatch.setattr(before, "card_stars", lambda *_, **kw: 1)
    monkeypatch.setattr(before, "card_equipment", lambda _: 0)
    team = board(tile, stage=stage, used=0, gold=None)
    team = world.war._visual_cards.observe(before, team, bench_only=False)
    action = world.war.autonomous_strategy.decide_prep(model.PrepSnapshot(team))
    assert action.anonymous == team.slots[0].evidence
    assert world.war._execute_autonomous_prep(before, team, action) is after
    assert state.clicks == [(Page.BOARD, tile.point), (Page.DETAIL, (1770, 917))]
    assert world.war.preparation_progress == 1


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_default_exp_batches_do_not_repeat_after_an_intervening_choice(monkeypatch, world):
    world.war.configured_strategy = registry.DEFAULT_STRATEGY
    world.war._set_strategy_for_mode("normal")
    first = slot("front", 0, FILLER)
    reserve = slot("bench", 1, BAILU)
    current = board(first, reserve, slot("back", 0), used=3, level=5, gold=24, exp=(0, 16))
    before = page(Page.BOARD, ("购买经验", 298, 863), stage=current.stage, gold=24, level=5,
                  capacity=(3, 3), experience_cost=4, experience=(0, 16))
    choice = page(Page.GARDEN, stage=current.stage)
    state = drive(monkeypatch, world, before)

    def press(key):
        state.keys.append(key)
        state.frame = choice

    world.auto.press_key.side_effect = press
    action = world.war.autonomous_strategy.decide_prep(model.PrepSnapshot(current, experience_cost=4))
    assert action.times == model.experience_purchases(current.exp)
    with pytest.raises(task.CurrencyWarsUnavailable, match="经验.*待核"):
        world.war._execute_autonomous_prep(before, current, action)
    assert state.frame is choice and state.keys == ["f"]


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_default_closes_shop_opened_by_the_game_without_waiting_for_fight(monkeypatch, world):
    stage = "1-4"
    ready = page(Page.BOARD, ("出战", 1818, 748), stage=stage)
    opened = page(Page.SHOP, ("收起", 1624, 980), stage=stage)
    fielded = slot("front", 0, CORE)
    monkeypatch.setattr(ready, "slots", lambda: (fielded,))
    state = drive(monkeypatch, world, ready, after_capture=lambda s: setattr(s, "frame", opened))
    assert world.war._finish_preparation(ready, board(fielded, stage=stage)) is opened
    assert state.clicks == []


def test_shop_skips_paid_refresh_while_an_upgrade_can_add_a_legal_employee(monkeypatch, world):
    frame = page(Page.BOARD, stage="1-2")
    shop = page(Page.SHOP, ("刷新", 1620, 486), ("2", 1617, 535), stage="1-2", gold=12, offers=())
    current = board(slot("front", 0, replace(CORE, stars=1)), slot("back", 0, CER), slot("back", 1),
                    slot("bench", 0, model.Unit("后台候补", False, True)), slot("bench", 1), slot("bench", 2),
                    stage="1-2", used=2, capacity=2, level=6, gold=12, exp=(32, 36))
    state = drive(monkeypatch, world, shop)
    monkeypatch.setattr(world.war, "_open_shop", lambda _: shop)
    monkeypatch.setattr(world.war, "_close_shop", lambda _: frame)
    assert world.war._shop(frame, current, 0, experience_price=4) == (frame, 0, False)
    assert not state.clicks


def test_low_cost_card_cannot_use_fee_bar_in_place_of_a_quote(monkeypatch):
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    x = 367 + 269 * 2
    draw.rectangle((x + 152, 293, x + 169, 316), fill=(128, 131, 146))
    f = Frame(image, labels(("那刻夏", x + 55, 310)))
    fallback = Mock(return_value="4")
    monkeypatch.setattr(f, "read_local", fallback)
    assert not f.offers
    assert fallback.call_count == 2


@pytest.mark.parametrize("legacy", registry.LEGACY_STRATEGIES)
@pytest.mark.parametrize("world", [registry.A820_ANAXA], indirect=True)
def test_old_strategy_is_saved_and_used_on_start(monkeypatch, tmp_path, world, legacy):
    from module.config.config import Config

    path = tmp_path / "config.yaml"
    path.write_text(f"currencywars_strategy: {legacy}\ncurrencywars_rank_difficulty: highest\n",
                    encoding="utf-8")
    config = Config.__new__(Config)
    Config.__init__(config, "assets/config/version.txt", "assets/config/config.example.yaml", str(path))
    monkeypatch.setattr(task, "cfg", config)
    lobby = home()
    entered = page(Page.BOARD, stage="1-1")
    monkeypatch.setattr(world.war, "_observe", lambda: lobby)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000, 18000), False))

    def launch(frame, resume):
        assert frame is lobby and not resume
        assert f"currencywars_strategy: {registry.A820_ANAXA}" in path.read_text(encoding="utf-8")
        assert config.currencywars_rank_difficulty == "highest"
        world.war._start_match_callback(page(Page.RANK))()
        return entered

    def play(frame, *, resume_current=False):
        assert frame is entered
        assert world.war.binding.strategy_id == registry.A820_ANAXA
        assert world.war.lineup is registry.load_strategy(registry.A820_ANAXA).OVERCLOCK_LINEUP
        world.war.result = True
        return lobby

    monkeypatch.setattr(world.war, "_launch", launch)
    monkeypatch.setattr(world.war, "_play", play)
    assert world.war.start() is True


@pytest.mark.parametrize("world", [registry.A820_ANAXA], indirect=True)
def test_legacy_migration_write_failure_still_uses_a820_anaxa(monkeypatch, world):
    world.cfg.currencywars_strategy = "aglaea"
    world.cfg.set_value = Mock(side_effect=PermissionError("写入失败"))
    lobby = home()

    def launch(frame, resume):
        world.war._start_match_callback(page(Page.RANK))()
        return page(Page.BOARD, stage="1-1")

    monkeypatch.setattr(world.war, "_observe", lambda: lobby)
    monkeypatch.setattr(world.war, "_launch", launch)
    monkeypatch.setattr(world.war, "_play", lambda f, **_: setattr(world.war, "result", True) or f)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000, 18000), False))

    assert world.war.start() is True
    assert world.war.lineup is registry.load_strategy(registry.A820_ANAXA).LINEUP
    world.cfg.set_value.assert_called_once_with("currencywars_strategy", registry.A820_ANAXA)
    assert world.cfg.currencywars_strategy == "aglaea"


def test_unknown_strategy_never_reads_or_changes_game_and_keeps_stored_value(world):
    world.cfg.currencywars_strategy = "unknown"
    with pytest.raises(task.CurrencyWarsError, match="策略"):
        world.war.start()
    assert world.cfg.currencywars_strategy == "unknown"
    assert world.auto.mock_calls == []
    assert registry.resolve_strategy("default") == registry.DEFAULT_STRATEGY


def home():
    return page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961))


def mode(*extra):
    return page(Page.MODES, ("标准博弈", 160, 224), ("超频博弈", 160, 420), *extra)


def rank():
    return page(Page.RANK, ("标准博弈", 154, 884), ("1", 545, 963), ("开始对局", 1680, 965), lowest_rank=True)


def battle(auto_on):
    return page(Page.BATTLE, auto_off=not auto_on)


@pytest.mark.parametrize(("start_screen", "screens", "keys", "entries", "succeeds"), [
    pytest.param("apocalyptic", ("currency_wars_homepage",), ["esc", "esc"], 1, True, id="from-apocalyptic"),
    pytest.param("main", ("popup", "apocalyptic", "currency_wars_homepage"),
                 ["esc", "f", "esc", "esc", "esc"], 2, True, id="recover-to-apocalyptic"),
    ("main", ("currency_wars_homepage",), ["esc"], 1, True),
    ("main", ("interaction",), ["esc", "f"], 1, True),
    ("main", ("homepage_ocr",), ["esc", "f"], 1, True),
    ("main", ("popup", "currency_wars_homepage"), ["esc", "f", "esc"], 1, True),
    ("main", ("popup", "guide5"), ["esc", "f", "esc"], 2, True),
    ("main", ("popup", "popup", "currency_wars_homepage"), ["esc", "f", "esc", "esc"], 1, True),
    ("main", ("popup", "popup", "popup", "guide5"), ["esc", "f", "esc", "esc", "esc"], 2, True),
    ("main", ("popup", "reward_limit", "currency_wars_homepage"), ["esc", "f", "esc", "esc"], 1, True),
    ("main", ("popup", "guide5", "popup", "guide5", "popup", "currency_wars_homepage"),
     ["esc", "f", "esc", "f", "esc", "f", "esc"], 3, True),
    ("main", ("popup",), ["esc", "f", "esc", "esc", "esc"], 1, False),
    ("main", ("popup", "battle"), ["esc", "f", "esc"], 1, False),
    ("main", ("battle",), ["esc", "f"], 1, False),
    ("main", ("main",), ["esc"], 0, False),
])
def test_homepage_navigation_and_entry_recovery(monkeypatch, world, start_screen, screens, keys, entries, succeeds):
    target = "currency_wars_homepage"
    destinations = iter(screens)
    current_screen = start_screen
    attempted_entries = 0
    sent_keys = []
    unknown = page(Page.UNKNOWN)
    lobby = home()
    frames = {target: lobby, "homepage_ocr": lobby, "battle": battle(auto_on=True),
              "reward_limit": page(Page.REWARD_LIMIT)}

    def press_key(key):
        nonlocal current_screen
        sent_keys.append(key)
        if current_screen == "apocalyptic" and key == "esc":
            current_screen = "main"
        elif current_screen == "main" and key == "esc" and screens[0] != "main":
            current_screen = "menu"
        elif current_screen == "interaction" and key == "f":
            current_screen = target
        elif current_screen in ("popup", "reward_limit") and key == "esc":
            current_screen = next(destinations, current_screen)

    def click_element(label, *_args, **_kwargs):
        nonlocal current_screen, attempted_entries
        if current_screen == "menu" and label.endswith("/enter_guide5.png"):
            current_screen = "guide5"
        elif current_screen == "guide5" and label == "前往参与":
            attempted_entries += 1
            current_screen = next(destinations, target)
        return True

    def find_element(image_path, *_args, **_kwargs):
        definition = navigation.screen_map.get(current_screen)
        return definition is not None and definition["image_path"] == image_path

    def get_current_screen(*, autotry, **_kwargs):
        assert autotry is (succeeds and not attempted_entries)
        return current_screen in navigation.screen_map and navigation.check_screen(current_screen)

    navigation = object.__new__(Screen)
    navigation.__init__(config_path="assets/config/screens.json", logger=Mock())
    monkeypatch.setattr(navigation, "get_current_screen", get_current_screen)
    monkeypatch.setitem(Screen.perform_operations.__globals__, "auto", world.auto)
    monkeypatch.setitem(Screen.perform_operations.__globals__, "time", task.time)
    monkeypatch.setattr(task, "screen", navigation)
    monkeypatch.setattr(world.war, "_observe", lambda: frames.get(current_screen, unknown))
    world.auto.find_element.side_effect = find_element
    world.auto.press_key.side_effect = press_key
    world.auto.click_element.side_effect = click_element

    if succeeds:
        launch = Mock(return_value=page(Page.BOARD))

        def finish_match(_):
            world.war.result = True
            return lobby

        monkeypatch.setattr(world.war, "_launch", launch)
        monkeypatch.setattr(world.war, "_play_with_restarts", finish_match)
        monkeypatch.setattr(world.war, "_check_weekly_reward", lambda frame: (frame, (18000, 18000), False))
        assert world.war.start()
        launch.assert_called_once_with(lobby, False)
        assert navigation.current_screen == target
        navigation.logger.error.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="无法切换到指定游戏界面"):
            world.war._homepage(unknown)
    assert sent_keys == keys
    assert attempted_entries == entries


def test_mode_menu_rejects_conflicting_saved_match_titles():
    saved = mode(("超频博弈", 646, 156), ("标准博弈", 806, 156), ("继续进度", 1692, 961))
    assert saved.unfinished_match
    assert saved.menu_mode is None


@pytest.mark.parametrize("cancel_visible", (False, True))
def test_native_network_prompt_does_not_trigger_input_over_the_shop(monkeypatch, world, cancel_visible):
    shop_labels = labels(("备战阶段", 282, 72), ("1-4", 282, 109), ("收起", 1624, 982), ("刷新", 1630, 488))
    shop = Frame(CANVAS, shop_labels)
    image = CANVAS.copy()
    ImageDraw.Draw(image).rectangle((1090, 649, 1278, 693), fill="white")
    prompt_labels = labels(
        ("提示", 959, 412), ("失去网络连接，战斗结果同步失败，是否尝试重新连接？", 956, 526),
        ("确认", 1188, 672),
    )
    if cancel_visible:
        prompt_labels += labels(("取消", 770, 671))
    prompt = Frame(image, shop_labels + prompt_labels)
    assert shop.page == Page.SHOP
    ready = page(Page.BOARD, stage="1-4")
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    lobby = home()
    state = SimpleNamespace(frame=shop, captured=shop, shop_reads=0, clicks=[])

    def capture():
        if state.frame is shop:
            state.shop_reads += 1
        state.captured = prompt if state.frame is shop and 2 <= state.shop_reads <= 7 else state.frame
        return state.captured

    def click(point, *, press_duration):
        state.clicks.append((state.captured, point))
        if state.captured is shop and point == (1624, 982):
            state.frame = ready
        elif state.captured is won and point == (960, 899):
            state.frame = lobby
        return True

    def fight(frame):
        assert frame is ready
        state.frame = won
        return world.war._observe()

    monkeypatch.setattr(world.war, "_capture", capture)
    monkeypatch.setattr(world.war, "_run_autonomous_prepare", fight)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000, 18000), False))
    world.auto.click_element_with_pos.side_effect = click

    assert world.war.start(resume=True)
    assert state.clicks == [(shop, (1624, 982)), (won, (960, 899))]
    world.auto.press_key.assert_not_called()


def end_match_dialog():
    image = CANVAS.copy()
    ImageDraw.Draw(image).rounded_rectangle((779, 715, 1140, 772), radius=28, fill=(224, 224, 224))
    return Frame(image, labels(
        ("提示", 778, 341), ("选择放弃并结算将直接结算并重置进度。", 958, 412),
        ("确定结束进程吗？", 840, 440), ("放弃并结算", 980, 743),
    ))


def active_match_exit_dialog(*, abandon_enabled=True):
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    if abandon_enabled:
        draw.rounded_rectangle((571, 715, 931, 772), radius=28, fill=(224, 224, 224))
    draw.rounded_rectangle((989, 715, 1349, 772), radius=28, fill=(224, 224, 224))
    return Frame(image, labels(
        ("提示", 778, 341), ("是否中断挑战并保存当前进度？进度将保留至1-6。", 1014, 412),
        ("选择放弃挑战将放弃当前的挑战进度。", 948, 441), ("当前持有金币", 830, 587),
        ("放弃并结算", 770, 743), ("暂时离开", 1188, 744),
    ))


@pytest.mark.parametrize("abandon_enabled", (False, True))
def test_active_match_escape_uses_only_the_left_abandon_button(monkeypatch, world, abandon_enabled):
    prompt = active_match_exit_dialog(abandon_enabled=abandon_enabled)
    assert prompt.page == Page.END_MATCH_CONFIRM
    assert ui.point(prompt.end_match_confirm()) == ((770, 743) if abandon_enabled else None)
    initial = page(Page.BOARD, stage="1-6")
    menu = mode(("进入标准博弈", 1692, 961))

    def click(state, point):
        assert state.frame is prompt and point == (770, 743)
        state.frame = menu

    state = drive(monkeypatch, world, initial, click)

    def press(key):
        state.keys.append((state.frame.page, key))
        state.frame = prompt
        return True

    world.auto.press_key.side_effect = press
    if abandon_enabled:
        assert world.war._restart_match(initial, can_exit=lambda f: f is initial, start_new=False) == (menu, True)
    else:
        with pytest.raises(task.CurrencyWarsUnavailable, match="未确认旧对局已结束"):
            world.war._restart_match(initial, can_exit=lambda f: f is initial, start_new=False)
    assert state.keys == [(Page.BOARD, "esc")]
    assert state.clicks == ([(Page.END_MATCH_CONFIRM, (770, 743))] if abandon_enabled else [])


def test_takeover_cancels_an_open_in_match_exit_prompt(monkeypatch, world):
    prompt = Frame(CANVAS, labels(("提示", 778, 341), ("是否中断挑战并保存当前进度？", 1014, 412)))
    ready = page(Page.BOARD, stage="2-3")
    state = drive(monkeypatch, world, prompt)

    def press(key):
        state.keys.append(key)
        state.frame = ready

    world.auto.press_key.side_effect = press
    assert world.war._enter_with_recovery(prompt, resume=True) is ready
    assert state.keys == ["esc"] and not state.clicks


@pytest.mark.parametrize("explicit_takeover", (False, True))
def test_saved_match_resumes_in_its_own_mode_using_configured_strategy(monkeypatch, world, explicit_takeover):
    world.cfg.currencywars_unfinished_match = "restart" if explicit_takeover else "resume"
    world.cfg.currencywars_strategy = registry.HIGH_ANAXA
    ongoing = mode(("结束并结算", 1397, 961), ("继续进度", 1692, 961), ("超频博弈", 670, 155))
    ready = page(Page.BOARD, stage="3-1")
    lobby = home()
    initial = end_match_dialog() if explicit_takeover else ongoing
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", ready))

    def press(key):
        state.keys.append((state.frame.page, key))
        state.frame = ongoing

    world.auto.press_key.side_effect = press

    def play(frame, *, resume_current=False):
        assert frame is ready
        assert world.war.mode == "overclock"
        assert world.war.lineup == registry.load_strategy(registry.HIGH_ANAXA).LINEUP
        world.war.result = True
        return lobby

    monkeypatch.setattr(world.war, "_play", play)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    assert world.war.start(resume=explicit_takeover)
    assert state.clicks == [(Page.MODES, (1692, 961))]
    assert state.keys == ([(Page.END_MATCH_CONFIRM, "esc")] if explicit_takeover else [])


@pytest.mark.parametrize("start_in_battle", (False, True))
def test_takeover_plays_the_current_match_without_visiting_the_menu(monkeypatch, world, start_in_battle):
    world.cfg.currencywars_type = "overclock"
    world.cfg.currencywars_unfinished_match = "restart"
    investment_text = labels(("投资环境", 960, 100), ("经济过热", 438, 392),
                             ("仙舟舰队邀请", 960, 392), ("人身意外险", 1482, 392),
                             ("确认", 1082, 984))
    investment = Frame(CANVAS, investment_text)
    selected = enable_investment_confirm(Frame(CANVAS, investment_text))
    fighting = battle(True)
    result = page(Page.MATCH_RESULT, ("挑战成功", 960, 233), ("返回货币战争", 960, 899))
    lobby = home()
    screen = Mock()
    monkeypatch.setattr(task, "screen", screen)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000, 18000), False))

    routes = {
        (investment, (1482, 392)): selected,
        (selected, (1082, 984)): fighting,
        (result, (960, 899)): lobby,
    }
    battle_reads = 0

    def capture(state):
        nonlocal battle_reads
        if state.frame is fighting:
            battle_reads += 1
            if battle_reads >= 4:
                state.frame = result

    state = drive(monkeypatch, world, fighting if start_in_battle else investment,
                  lambda s, point: setattr(s, "frame", routes[s.frame, point]), capture)
    assert world.war.start(resume=True)
    selection = [] if start_in_battle else [(Page.CHOICE, (1482, 392)), (Page.CHOICE, (1082, 984))]
    assert state.clicks == [*selection, (Page.MATCH_RESULT, (960, 899))]
    assert not state.keys
    assert screen.mock_calls == []


@pytest.mark.parametrize("weekly", (False, True))
@pytest.mark.parametrize("active_page", (
    pytest.param(lambda: page(Page.CHOICE, choice="投资环境"), id="choice"),
    pytest.param(lambda: page(Page.BOARD, stage="1-1"), id="board"),
    pytest.param(lambda: active_match_exit_dialog(), id="native_exit_prompt"),
))
def test_start_without_takeover_does_not_continue_active_match(monkeypatch, world, weekly, active_page):
    """非中途接管运行时不检测或接管对局内画面。"""
    frame = active_page()
    state = drive(monkeypatch, world, frame)
    play = Mock()
    monkeypatch.setattr(world.war, "_play", play)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000, 18000), False))
    assert world.war.start(weekly=weekly) is False
    play.assert_not_called()
    assert not state.clicks and not state.keys


@pytest.mark.parametrize("world", [registry.A820_ANAXA], indirect=True)
def test_a820_start_without_takeover_does_not_leave_live_board(monkeypatch, world):
    """即使未完成对局设为继续进度，非中途接管也不应检测或操作对局内棋盘。"""
    world.cfg.currencywars_unfinished_match = "resume"
    frame = page(Page.BOARD, stage="1-6", capacity=(5, 5))
    state = drive(monkeypatch, world, frame)
    live_resume = Mock()
    play = Mock()
    monkeypatch.setattr(world.war, "_resume_from_live_board", live_resume)
    monkeypatch.setattr(world.war, "_play", play)

    assert world.war.start(resume=False) is False
    live_resume.assert_not_called()
    play.assert_not_called()
    assert not state.clicks and not state.keys


@pytest.mark.parametrize("kind", (Page.BATTLE, Page.NODE_RESULT))
def test_start_without_takeover_needs_currency_wars_hud_on_generic_battle_pages(monkeypatch, world, kind):
    frame = page(kind, combat_progress=False)
    state = drive(monkeypatch, world, frame)
    launch = Mock()
    monkeypatch.setattr(world.war, "_launch", launch)

    assert world.war.start() is False
    launch.assert_not_called()
    assert not state.clicks and not state.keys


@pytest.mark.parametrize("resume", (False, True))
def test_unreadable_entry_reports_unavailable_after_bounded_observations(monkeypatch, world, resume):
    state = drive(monkeypatch, world, page(Page.UNKNOWN))
    navigation = object.__new__(Screen)
    navigation.__init__(config_path="assets/config/screens.json", logger=Mock())
    identify = Mock(return_value=False)
    monkeypatch.setattr(navigation, "get_current_screen", identify)
    monkeypatch.setitem(Screen.perform_operations.__globals__, "auto", world.auto)
    monkeypatch.setattr(task, "screen", navigation)

    with pytest.raises(task.CurrencyWarsUnavailable, match="多次复核后仍无法确认货币战争入口"):
        world.war.start(resume=resume)
    assert identify.call_count == task.MAX_ENTRY_ATTEMPTS
    assert all(call.kwargs["autotry"] is (not resume) for call in identify.call_args_list)
    assert not state.clicks and not state.keys
    world.auto.click_element.assert_not_called()


def test_old_match_settles_before_weekly_run_starts_a_new_match(monkeypatch, world):
    lobby = home()
    ongoing = mode(("超频博弈", 670, 155), ("继续进度", 1692, 961),
                   ("结束并", 1364, 960), ("结算", 1427, 960))
    monkeypatch.setattr(ongoing, "read_local", lambda area: "结束并结算" if area == ui.MODE_END_BUTTON else None)
    prompt = end_match_dialog()
    assert prompt.page == Page.END_MATCH_CONFIRM
    rating = page(Page.MATCH_RESULT, ("挑战失败", 959, 233), ("下一步", 962, 897))
    details = page(Page.MATCH_RESULT, ("对局未完成", 1145, 215), ("下一页", 961, 900))
    finish = page(Page.MATCH_RESULT, ("返回货币战争", 960, 899), ("继续挑战", 1200, 899))
    fresh_menu = mode(("进入标准博弈", 1692, 961))
    difficulty = rank()
    ready = page(Page.CHOICE)
    events = []
    routes = {
        (lobby, (1600, 972)): ongoing,
        (ongoing, (1396, 960)): prompt,
        (prompt, (980, 743)): rating,
        (rating, (962, 897)): details,
        (details, (961, 900)): finish,
        (finish, (960, 899)): fresh_menu,
        (fresh_menu, (1692, 961)): difficulty,
        (difficulty, (1680, 965)): ready,
    }
    state = drive(monkeypatch, world, lobby, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    on_match_result = Mock()
    monkeypatch.setattr(world.war, "_on_match_result", on_match_result)

    def play(frame, *, resume_current=False):
        assert frame is ready and world.war.mode == "normal"
        assert world.war.result is None
        events.append("played")
        world.war.result = True
        return lobby

    def check_weekly_reward(frame):
        assert frame is lobby
        score = 18000 if events else 0
        events.append("reward")
        return frame, (score, 18000), False

    monkeypatch.setattr(world.war, "_play", play)
    monkeypatch.setattr(world.war, "_check_weekly_reward", check_weekly_reward)
    assert world.war.start(weekly=True)
    assert events == ["reward", "played", "reward"]
    assert state.clicks == [(f.page, pt) for f, pt in routes]
    assert not state.keys
    on_match_result.assert_not_called()


def test_unconfirmed_end_match_is_not_repeated_and_does_not_start_a_new_match(monkeypatch, world):
    ongoing = mode(("结束并结算", 1397, 961), ("继续进度", 1692, 961))
    prompt = end_match_dialog()

    def click(state, point):
        if point == (1397, 961):
            state.frame = prompt

    state = drive(monkeypatch, world, ongoing, click)
    world.auto.press_key.side_effect = lambda key: (
        state.keys.append(key), setattr(state, "frame", ongoing))
    with pytest.raises(task.CurrencyWarsUnavailable, match="未确认旧对局已结束"):
        world.war.start()
    assert state.clicks == [(Page.MODES, (1397, 961)), (Page.END_MATCH_CONFIRM, (980, 743))]
    assert not state.keys


@pytest.mark.parametrize("outcome", ("still_saved", "settled", "old_result", "delayed"))
def test_old_match_settlement_keeps_restart_intent(monkeypatch, world, outcome):
    ongoing = mode(("结束并结算", 1397, 961), ("继续进度", 1692, 961), ("标准博弈", 646, 156))
    prompt = end_match_dialog()
    fresh = mode(("进入标准博弈", 1638, 960))
    ranks = rank()
    ready = page(Page.BOARD, stage="1-1")
    old_result = page(Page.MATCH_RESULT, ("对局未完成", 960, 233), ("返回货币战争", 960, 899))
    result = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    lobby = home()
    confirmed_at = None
    settled = {"still_saved": ongoing, "old_result": old_result}.get(outcome, fresh)
    routes = {(ongoing, (1397, 961)): prompt, (old_result, (960, 899)): fresh, (fresh, (1638, 960)): ranks,
              (ranks, (1680, 965)): ready, (result, (960, 899)): lobby}

    def click(state, point):
        nonlocal confirmed_at
        if state.frame is prompt and point == (980, 743):
            confirmed_at = world.now[0]
            if outcome != "delayed":
                state.frame = settled
        else:
            state.frame = routes[state.frame, point]

    def capture(state):
        if (outcome == "delayed" and state.frame is prompt and confirmed_at is not None
                and world.now[0] >= confirmed_at + 30):
            state.frame = fresh

    state = drive(monkeypatch, world, ongoing, click, capture)
    monkeypatch.setattr(world.war, "_run_autonomous_prepare", lambda f: setattr(state, "frame", result) or result)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000, 18000), False))
    expected = [(Page.MODES, (1397, 961)), (Page.END_MATCH_CONFIRM, (980, 743))]
    if outcome == "old_result":
        expected.append((Page.MATCH_RESULT, (960, 899)))
    if outcome == "still_saved":
        with pytest.raises(task.CurrencyWarsUnavailable, match="旧对局结算待核对"):
            world.war.start()
        assert state.frame is ongoing
    else:
        assert world.war.start() is True
        expected.extend([(Page.MODES, (1638, 960)), (Page.RANK, (1680, 965)), (Page.MATCH_RESULT, (960, 899))])
    assert state.clicks == expected
    assert not state.keys


def test_missing_resume_button_does_not_end_or_start_a_match(monkeypatch, world):
    world.cfg.currencywars_unfinished_match = "resume"
    ongoing = mode(("结束并结算", 1397, 961), ("超频博弈", 670, 155))
    state = drive(monkeypatch, world, ongoing)
    with pytest.raises(task.CurrencyWarsReadTimeout, match="没有可确认的续局入口"):
        world.war._launch(ongoing, False)
    assert not state.clicks and not state.keys


def test_unmapped_start_does_not_override_the_restart_setting(monkeypatch, world):
    world.cfg.currencywars_unfinished_match = "restart"
    initial = rank()
    ongoing = mode(("标准博弈", 646, 156), ("继续进度", 1692, 961), ("结束并结算", 1397, 961))
    prompt = end_match_dialog()
    fresh = mode(("进入标准博弈", 1638, 960))
    ready = page(Page.BOARD, stage="1-1")
    routes = {
        (ongoing, (1397, 961)): prompt, (prompt, (980, 743)): fresh,
        (fresh, (1638, 960)): initial, (initial, (1680, 965)): ready,
        (ongoing, (1692, 961)): ready,
    }
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    map_point = world.auto.find_element.side_effect

    def mapping(*args, **kwargs):
        point = map_point(*args, **kwargs)
        if point == (1680, 965) and not state.clicks:
            state.frame = ongoing
            return None
        return point

    world.auto.find_element.side_effect = mapping
    assert world.war._enter_with_recovery(initial, resume=False) is ready
    assert state.clicks == [(frame.page, point) for frame, point in routes if point != (1692, 961)]


def test_unmapped_resume_does_not_accept_an_unrelated_battle(monkeypatch, world):
    world.war.mode = "overclock"
    world.cfg.currencywars_unfinished_match = "resume"
    ongoing = mode(("标准博弈", 646, 156), ("继续进度", 1692, 961))
    unrelated = page(Page.BATTLE, combat_progress=False)
    state = drive(monkeypatch, world, ongoing)
    world.auto.find_element.side_effect = lambda *a, **kw: setattr(state, "frame", unrelated)

    assert world.war._enter_with_recovery(ongoing, resume=False) is None
    assert not state.clicks
    assert world.war.mode == "overclock"
    assert not world.war.mode_confirmed


def test_locked_overclock_stops_without_starting_standard(monkeypatch, world):
    world.war.mode = "overclock"
    state = drive(monkeypatch, world, home(), lambda state, _: setattr(
        state, "frame", mode(("进入标准博弈", 1638, 960))))
    with pytest.raises(task.CurrencyWarsError, match="尚未解锁"):
        world.war._launch(world.war.frame, False)
    assert state.clicks == [(Page.HOME, (1600, 972))] + [(Page.MODES, (160, 420))] * 3


def test_start_click_is_retried_only_while_rank_page_is_visible(monkeypatch, world):
    ready = page(Page.CHOICE)
    counts = []
    def click(state, point):
        if state.frame.page == Page.HOME:
            state.frame = mode(("进入标准博弈", 1638, 960))
        elif state.frame.page == Page.MODES:
            state.frame = rank()
        else:
            counts.append(point)
            if len(counts) == 2:
                state.frame = ready
    state = drive(monkeypatch, world, home(), click)
    assert world.war._launch(world.war.frame, False) == ready
    assert len(counts) == 2
    assert not state.keys


def test_start_never_clicks_loading_screen(monkeypatch, world):
    def click(state, point):
        state.frame = {
            (1600, 972): mode(("进入标准博弈", 1638, 960)),
            (1638, 960): rank(),
            (1680, 965): page(Page.UNKNOWN),
        }[point]
    state = drive(monkeypatch, world, home(), click)
    with pytest.raises(task.CurrencyWarsError, match="未确认开局"):
        world.war._launch(world.war.frame, False)
    assert state.clicks.count((Page.RANK, (1680, 965))) == 1
    assert not state.keys


@pytest.mark.parametrize("read_locally", (False, True))
@pytest.mark.parametrize("raw,expected", (("72", 72), ("[72]", 72), ("[7.1]", 71), ("7.1", 71)))
def test_overclock_starts_when_ocr_reads_the_enemy_rank_with_brackets(monkeypatch, world, read_locally, raw, expected):
    world.war.mode = "overclock"
    rank_labels = labels(("入画奇航", 151, 80), ("超频博弈", 155, 884),
                         ("A8财富造物主", 168, 321), ("[4]", 674, 965), ("开始对局", 1692, 966))
    if not read_locally:
        rank_labels += labels((raw, 544, 965))
    initial = Frame(CANVAS, rank_labels)
    if read_locally:
        monkeypatch.setattr(initial, "read_local", lambda area: raw if area == ui.RANK_ENEMY else None)
    ready = page(Page.BOARD)
    state = drive(monkeypatch, world, initial, lambda s, _: setattr(s, "frame", ready))

    assert initial.page == Page.RANK
    assert (initial.rank_tier, initial.enemy_rank, initial.rank_affixes) == (8, expected, 4)
    assert initial.number(ui.RANK_ENEMY, 999) == (expected if raw.isdecimal() and not read_locally else None)
    assert world.war._launch(initial, False) is ready
    assert state.clicks == [(Page.RANK, (1692, 966))]


@pytest.mark.parametrize("raw", ("", "[]", "[7.1", "[7..1]", "71/4", "敌人71", "-71", "[100.0]"))
def test_badge_number_rejects_unrelated_text_and_out_of_range_values(monkeypatch, raw):
    frame = Frame(CANVAS, labels((raw, 544, 965)))
    monkeypatch.setattr(frame, "read_local", lambda _: raw)
    assert frame.enemy_rank is None
    assert frame.number(ui.RANK_ENEMY, 999, local=True) is None


def test_overclock_starts_on_its_rank_page_and_chooses_lowest(monkeypatch, world):
    world.cfg.currencywars_type = "overclock"
    world.cfg.currencywars_rank_difficulty = "lowest"
    mode_label = ("超频博弈", 154, 884)
    start_label = ("开始对局", 1680, 965)
    upper = page(Page.RANK, mode_label, start_label, enemy_rank=None, lowest_rank=False)
    floor = page(Page.RANK, mode_label, start_label, enemy_rank=None, lowest_rank=True)
    monkeypatch.setattr(upper, "match", lambda *args: (960, 845))
    ready = page(Page.BOARD)

    state = drive(monkeypatch, world, upper, lambda s, p: setattr(
        s, "frame", floor if p == (960, 845) else ready))
    monkeypatch.setattr(world.war, "_play", lambda f, **_: setattr(world.war, "result", f is ready) or home())
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000, 18000), False))
    assert world.war.start()
    assert state.clicks == [(Page.RANK, (960, 845))] * task.LOWEST_RANK_CLICK_BATCH + [(Page.RANK, (1680, 965))]


@pytest.mark.parametrize("ignored", (0, 4, 8))
def test_lowest_rank_batches_clicks_and_rechecks_real_progress(monkeypatch, world, ignored):
    mode_label = ("标准博弈", 154, 884)
    control = (960, 846)
    levels = tuple(page(Page.RANK, mode_label, enemy_rank=None, lowest_rank=i == 1) for i in range(1, 32))
    for frame in levels:
        monkeypatch.setattr(frame, "match", lambda *_: control)
    captures = []
    start = levels[-1]

    def click(state, point):
        assert point == control
        if len(state.clicks) > ignored:
            state.frame = levels[max(0, levels.index(state.frame) - 1)]

    state = drive(monkeypatch, world, start, click, lambda s: captures.append(len(s.clicks)))
    assert world.war._select_rank(start, "lowest") is levels[0]
    assert all(click == (Page.RANK, control) for click in state.clicks)
    assert len(state.clicks) == ((30 + ignored + task.LOWEST_RANK_CLICK_BATCH - 1)
                                 // task.LOWEST_RANK_CLICK_BATCH * task.LOWEST_RANK_CLICK_BATCH)
    assert all(n % task.LOWEST_RANK_CLICK_BATCH == 0 for n in captures)
    assert not state.keys


@pytest.mark.parametrize("recovers", (False, True))
def test_lowest_rank_retries_stalled_batches_with_a_fixed_limit(monkeypatch, world, recovers):
    mode = ("标准博弈", 154, 884)
    frame = page(Page.RANK, mode, enemy_rank=None, lowest_rank=False)
    minimum = page(Page.RANK, mode, enemy_rank=None, lowest_rank=True)
    control = (960, 846)
    monkeypatch.setattr(frame, "match", lambda *_: control)
    state = drive(monkeypatch, world, frame, lambda s, _: setattr(s, "frame", minimum)
                  if recovers and len(s.clicks) == 2 * task.LOWEST_RANK_CLICK_BATCH else None)
    if recovers:
        assert world.war._select_rank(frame, "lowest") is minimum
    else:
        with pytest.raises(task.CurrencyWarsReceiptTimeout, match="最低职级"):
            world.war._select_rank(frame, "lowest")
    assert state.clicks == [(Page.RANK, control)] * task.LOWEST_RANK_CLICK_BATCH * (2 if recovers else 16)


@pytest.mark.parametrize("selection", ("current", "highest"))
def test_rank_current_keeps_selection_and_highest_uses_its_own_control(monkeypatch, world, selection):
    back = ("返回最高职级", 1380, 960)
    mode_label = ("标准博弈", 154, 884)
    current = page(Page.RANK, mode_label, back, enemy_rank=1)
    highest = page(Page.RANK, mode_label, enemy_rank=67)
    state = drive(monkeypatch, world, current, lambda s, _: setattr(s, "frame", highest))
    target = highest if selection == "highest" else current
    assert world.war._select_rank(current, selection) is target
    assert state.clicks == ([(Page.RANK, back[1:])] if selection == "highest" else [])


def test_lowest_rank_template_confirms_one_without_ocr_and_rejects_other_badges():
    image = CANVAS.copy()
    image.paste(Image.open("assets/images/screen/currency_wars/s2_lowest_rank.png"), (505, 926))
    assert Frame(image, ()).lowest_rank
    assert not Frame(CANVAS, labels(("1", 544, 960))).lowest_rank
    ImageDraw.Draw(image).text((518, 937), "7", fill="white", font_size=38)
    assert not Frame(image, ()).lowest_rank


@pytest.mark.parametrize("mode", ("normal", "overclock"))
@pytest.mark.parametrize("selection", ("current", "highest", "lowest", registry.PROMOTION_CAP_DIFFICULTY))
def test_rank_entry_continues_when_enemy_number_is_unreadable(monkeypatch, world, mode, selection):
    world.war.mode = world.cfg.currencywars_type = mode
    world.cfg.currencywars_rank_difficulty = selection
    start = (1680, 965)
    top = (1380, 960)
    initial = page(Page.RANK, ("开始对局", *start), ("返回最高职级", *top),
                   rank_mode=mode, enemy_rank=None, lowest_rank=True)
    highest = page(Page.RANK, ("开始对局", *start), rank_mode=mode, enemy_rank=None)
    ready = page(Page.CHOICE)
    warning = Mock()
    monkeypatch.setattr(task.log, "warning", warning)
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", highest if p == top else ready))

    assert world.war._enter_with_recovery(initial, resume=False) is ready
    assert state.clicks == ([(Page.RANK, top)] if selection == "highest" else []) + [(Page.RANK, start)]
    assert warning.called
    assert not state.keys


@pytest.mark.parametrize("entry", ("single", "loop", "takeover", "full"))
def test_task_entry_keeps_running_after_unreadable_enemy_number(monkeypatch, world, entry):
    initial = page(Page.RANK, ("开始对局", 1680, 965), rank_mode="normal", enemy_rank=None)
    ready = page(Page.BOARD)
    state = drive(monkeypatch, world, ready if entry == "takeover" else initial,
                  lambda s, _: setattr(s, "frame", ready))
    monkeypatch.setattr(world.war, "_play", lambda f, **_: setattr(world.war, "result", f is ready) or home())
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (0 if f is initial else 18000, 18000), False))
    monkeypatch.setattr(world.war, "_homepage", lambda f, **kw: f)
    assert world.war.start(loop=entry == "loop", resume=entry == "takeover", weekly=entry == "full")
    assert state.clicks == ([] if entry == "takeover" else [(Page.RANK, (1680, 965))])


@pytest.mark.parametrize("fault", ("template", "unavailable", "stop", "deadline"))
def test_optional_rank_selection_preserves_stop_and_terminal_errors(monkeypatch, world, fault):
    initial = page(Page.RANK, ("开始对局", 1680, 965), rank_mode="normal", enemy_rank=None, lowest_rank=False)
    ready = page(Page.BOARD)
    state = drive(monkeypatch, world, initial, lambda s, _: setattr(s, "frame", ready))
    world.cfg.currencywars_rank_difficulty = "lowest"
    error = {"template": RuntimeError("模板识别异常"), "unavailable": task.CurrencyWarsUnavailable("持续不可用"),
             "stop": RunStopRequested(), "deadline": task.CurrencyWarsBudgetExceeded("总时限")}[fault]
    def fail(*_):
        raise error
    monkeypatch.setattr(initial, "match", fail)
    if fault == "template":
        assert world.war._launch(initial, False) is ready
        assert state.clicks == [(Page.RANK, (1680, 965))]
    else:
        with pytest.raises(type(error)):
            world.war._launch(initial, False)
        assert not state.clicks


@pytest.mark.parametrize("fault", ("stop", "deadline"))
def test_lowest_rank_batch_stops_before_further_input(monkeypatch, world, fault):
    initial = page(Page.RANK, ("开始对局", 1680, 965), rank_mode="normal", enemy_rank=None, lowest_rank=False)
    monkeypatch.setattr(initial, "match", lambda *_: (960, 845))
    world.cfg.currencywars_rank_difficulty = "lowest"
    def click(state, _):
        if len(state.clicks) == 3:
            if fault == "stop":
                task.pause_ctl.checkpoint.side_effect = RunStopRequested()
            else:
                world.war.deadline = world.now[0]
    state = drive(monkeypatch, world, initial, click)
    with pytest.raises(RunStopRequested if fault == "stop" else task.CurrencyWarsBudgetExceeded):
        world.war._launch(initial, False)
    assert state.clicks == [(Page.RANK, (960, 845))] * 3


@pytest.mark.parametrize("fault", ("missed_page", "late_receipt"))
def test_rank_entry_waits_through_missed_pages_and_late_receipts(monkeypatch, world, fault):
    initial = page(Page.RANK, ("开始对局", 1680, 965), rank_mode="normal", enemy_rank=None)
    ready, pending = page(Page.BOARD), page(Page.UNKNOWN)
    captures = [0]
    def observe(state):
        captures[0] += 1
        if state.clicks:
            state.frame = ready if world.now[0] >= 4.8 or fault == "missed_page" else pending
        else:
            state.frame = pending if fault == "missed_page" and captures[0] < 4 else initial
    state = drive(monkeypatch, world, initial, after_capture=observe)
    assert world.war._enter_with_recovery(initial, resume=False) is ready
    assert state.clicks == [(Page.RANK, (1680, 965))]


@pytest.mark.parametrize("arrow_visible", (False, True))
def test_unconfirmed_lowest_rank_warns_and_starts_at_current_selection(monkeypatch, world, arrow_visible):
    initial = page(Page.RANK, ("开始对局", 1680, 965), rank_mode="normal", enemy_rank=None, lowest_rank=False)
    monkeypatch.setattr(initial, "match", lambda *_: (960, 845) if arrow_visible else None)
    world.cfg.currencywars_rank_difficulty = "lowest"
    ready = page(Page.BOARD)
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", ready) if p == (1680, 965) else None)
    warning = Mock()
    monkeypatch.setattr(task.log, "warning", warning)
    assert world.war._enter_with_recovery(initial, resume=False) is ready
    assert state.clicks == [(Page.RANK, (960, 845))] * (96 if arrow_visible else 0) + [(Page.RANK, (1680, 965))]
    assert any("职级调整未完成" in str(call) for call in warning.call_args_list)
    assert world.now[0] < 140


@pytest.mark.parametrize("fault", ("stop", "deadline"))
def test_rank_entry_checks_stop_after_resolving_the_input_target(monkeypatch, world, fault):
    initial = page(Page.RANK, ("开始对局", 1680, 965), rank_mode="normal", enemy_rank=None)
    state = drive(monkeypatch, world, initial)
    def lookup(*_, **kw):
        if fault == "stop":
            task.pause_ctl.checkpoint.side_effect = RunStopRequested()
        else:
            world.war.deadline = world.now[0]
        return (1680, 965)
    world.auto.find_element.side_effect = lookup
    with pytest.raises(RunStopRequested if fault == "stop" else task.CurrencyWarsBudgetExceeded):
        world.war._enter_with_recovery(initial, resume=False)
    assert not state.clicks


@pytest.mark.parametrize("initial,maximum", ((1, 67), (1, 19), (19, 19), (1, 28), (35, 67), (28, 67)))
def test_promotion_preset_selects_a4_6_or_highest_unlocked_before_start(monkeypatch, world, initial, maximum):
    world.cfg.currencywars_type = "overclock"
    world.cfg.currencywars_rank_difficulty = registry.PROMOTION_CAP_DIFFICULTY
    world.war.mode = "overclock"
    start = (1692, 966)
    to_top = (1386, 966)
    # 正式服敌人难度不是每档递增 1。冰钛 5→6→7 分别为 27、28、29。
    ranks = [n for n in range(1, maximum + 1) if n not in (3, 5, 14, 32, 33, 34, 36, 39, 41, 42)]
    frames = {}
    for level in ranks:
        entries = [("超频博弈", 154, 884), ("开始对局", *start)]
        if level != maximum:
            entries.append(("返回最高职级", *to_top))
        frames[level] = page(Page.RANK, *entries, enemy_rank=level)
    arrived = page(Page.CHOICE)
    target = min(maximum, 28)

    def click(state, point):
        level = state.frame.enemy_rank
        if point == start:
            assert level == target
            state.frame = arrived
        elif point == to_top:
            state.frame = frames[maximum]
        else:
            index = ranks.index(level)
            step = 1 if point == ui.RANK_STEP_UP else -1
            assert point in (ui.RANK_STEP_UP, ui.RANK_STEP_DOWN)
            state.frame = frames[ranks[max(0, min(index + step, len(ranks) - 1))]]

    initial_frame = frames[initial]
    state = drive(monkeypatch, world, initial_frame, click)
    assert world.war._launch(initial_frame, False) is arrived
    assert state.clicks.count((Page.RANK, start)) == 1
    if maximum < 28 or initial == 28:
        assert all(point in (to_top, start) for _, point in state.clicks)
    assert not state.keys


def test_promotion_preset_recovers_a_missed_return_button(monkeypatch, world):
    world.war.mode = "overclock"
    mode_label = ("超频博弈", 154, 884)
    to_top = ("返回最高职级", 1386, 966)
    unread = page(Page.RANK, mode_label, enemy_rank=1)
    current = page(Page.RANK, mode_label, to_top, enemy_rank=1)
    unlocked = page(Page.RANK, mode_label, enemy_rank=28)
    state = drive(
        monkeypatch, world, unread, lambda s, _: setattr(s, "frame", unlocked),
        after_capture=lambda s: setattr(s, "frame", current) if s.frame is unread else None,
    )
    assert world.war._select_rank(unread, registry.PROMOTION_CAP_DIFFICULTY) is unlocked
    assert state.clicks == [(Page.RANK, to_top[1:])]


def test_moving_preview_button_is_relocated_then_retried(monkeypatch, world):
    def reveal(y):
        return Frame(CANVAS, labels(("本场对局首领", 585, 201), ("本局奇遇", 1200, 627), ("下一步", 1399, y)))

    moving, settling, stable = (reveal(y) for y in (1012, 996, 984))
    settled = page(Page.CHOICE)
    frames = iter((moving, settling, stable))

    def capture(state):
        state.frame = next(frames, state.frame)

    def click(state, _):
        if len(state.clicks) == 2:
            state.frame = settled
        return False

    state = drive(monkeypatch, world, moving, click, capture)
    frame = world.war._click_to(moving, lambda f: ui.point(f.reveal_button()),
                                lambda f: f.page == Page.CHOICE, "未确认开局预览")
    assert frame is settled
    assert state.clicks == [(Page.REVEAL, (1399, 984))] * 2


@pytest.mark.parametrize("event", (Page.CHOICE, Page.DANCE, Page.HACK))
def test_open_box_yields_to_recognized_overlays_after_held_input(monkeypatch, world, event):
    unopened = page(Page.BOARD, ("开启", 564, 953), stage="1-1")
    choice = page(event)
    state = drive(monkeypatch, world, unopened, lambda s, _: setattr(s, "frame", choice))
    result = world.war._open_box(unopened, unopened.find("开启"))
    assert result is choice
    world.auto.click_element_with_pos.assert_called_once_with((564, 953), press_duration=task.BOX_HOLD)
    assert task.BOX_HOLD > task.CLICK_HOLD


def test_open_box_only_accepts_a_verified_change_on_the_same_board(monkeypatch, world):
    unopened = page(Page.BOARD, ("开启", 564, 953), stage="1-1")
    label_hidden = page(Page.BOARD, stage="1-1")
    state = drive(monkeypatch, world, unopened, lambda s, _: setattr(s, "frame", label_hidden))
    with pytest.raises(task.CurrencyWarsError, match="未确认奖励界面或物品变化"):
        world.war._open_box(unopened, unopened.find("开启"))
    assert state.clicks == [(Page.BOARD, (564, 953))]


def test_box_from_the_last_orb_is_opened_once_it_has_landed(monkeypatch, world):
    """复现 2-5：晶矿最后一颗扫出武装箱，收集回执那一帧箱子还在落位动画中。等箱面稳定后再取基准，照常点击开启。"""
    stage, button = "2-5", (1312, 952)

    def box_screen(brightness):
        frame = page(Page.BOARD, ("开启", *button), stage=stage)
        image = np.array(frame.image)
        x, y = ui.BENCH_POINTS[7]
        image[y - 40:y + 40, x - 40:x + 40] = brightness
        frame.image = Image.fromarray(image)
        return frame

    landing, landed, choice = box_screen(230), box_screen(120), page(Page.CHOICE)
    state = drive(monkeypatch, world, landing, lambda s, _: setattr(s, "frame", choice))
    state.frame = landed
    assert world.war._open_box(landing, landing.find("开启")) is choice
    assert state.clicks == [(Page.BOARD, button)]


def test_emblem_book_reads_the_single_choice_cards_and_prefers_combo(monkeypatch, world):
    frame = Frame(CANVAS, labels(("星徽秘典", 1028, 60), ("请选择1个", 1028, 98), ("1-2", 300, 109),
                                ("仙舟舰队星徽", 594, 335), ("连击星徽", 885, 335),
                                ("查看详情", 601, 391), ("查看详情", 891, 391)))
    ready = page(Page.BOARD, stage="1-2")
    monkeypatch.setattr(frame, "inventory_items", lambda: ())
    monkeypatch.setattr(ready, "inventory_items", lambda: ((1844, 248),))
    state = drive(monkeypatch, world, frame, lambda s, _: setattr(s, "frame", ready))
    assert frame.page == Page.CHOICE
    assert world.war._choose(frame) is ready
    assert state.clicks == [(Page.CHOICE, (885, 335))]


@pytest.mark.parametrize("anaxa", (True, False))
def test_emblem_book_takes_the_dreamscape_emblem_for_anaxa(monkeypatch, world, anaxa):
    """攻略：梦境交织星徽决定能否打出长行动链，连击那刻夏遇到就拿；默认策略仍按通用顺序先拿连击星徽。"""
    frame = Frame(CANVAS, labels(("星徽秘典", 1028, 60), ("请选择1个", 1028, 98), ("1-2", 300, 109),
                                ("梦境交织星徽", 594, 335), ("连击星徽", 885, 335),
                                ("查看详情", 601, 391), ("查看详情", 891, 391)))
    ready = page(Page.BOARD, stage="1-2")
    monkeypatch.setattr(frame, "inventory_items", lambda: ())
    monkeypatch.setattr(ready, "inventory_items", lambda: ((1844, 248),))
    world.war.lineup = registry.load_strategy(registry.HIGH_ANAXA).LINEUP if anaxa else None
    world.war.frame_options = replace(world.war.frame_options, anonymous_slots=not anaxa)
    state = drive(monkeypatch, world, frame, lambda s, _: setattr(s, "frame", ready))
    assert world.war._choose(frame) is ready
    assert state.clicks == [(Page.CHOICE, (594, 335) if anaxa else (885, 335))]


def test_halo_prefers_the_named_halo_when_it_is_offered():
    """攻略首推「逐日」：出现时直接选它，没有指定时照常按增益挑选。"""
    frame = Frame(CANVAS, labels(("逐日", 420, 430), ("那刻夏每次行动后积累追光层数", 420, 520),
                                ("前台专家", 1500, 430), ("前台强度提高20%", 1500, 520)))
    assert frame.halo_effect()[1] == 1
    assert frame.halo_effect(preferred=("逐日",))[1] == 0



@pytest.mark.parametrize("read_card_name", (True, False))
@pytest.mark.parametrize("title", ("简易武装箱", "阿哈·简易武装箱"))
def test_item_box_chooses_a_reward_and_continues_after_returning_to_board(monkeypatch, world, read_card_name, title):
    header = (title, 1028, 60), ("请选择1个", 1028, 98)
    early = Frame(CANVAS, labels(*header))
    name = (("生命之花", 1465, 336),) if read_card_name else ()
    choices = (*name, ("查看详情", 1474, 392))
    ready = Frame(CANVAS, labels(*header, ("1-9", 300, 109), *choices))
    after = page(Page.BOARD, stage="1-9")

    def capture(state):
        if state.frame is early:
            state.frame = ready

    state = drive(monkeypatch, world, early, lambda s, _: setattr(s, "frame", after), capture)
    assert world.war._choose(early) is after
    assert state.clicks == [(Page.CHOICE, (1465, 336) if read_card_name else (1474, 230))]


@pytest.mark.parametrize(("title", "y"), (
    (ui.EQUIPMENT_REWARD, 40), (ui.AHA_EQUIPMENT_REWARD, 61),
    (ui.FORTUNE_REWARD, 43), (ui.PRIVILEGE_CARD, 43),
))
def test_equipment_reward_title_alone_is_not_a_choice(title, y):
    assert Frame(CANVAS, labels((title, 1028, y))).choice is None


@pytest.mark.parametrize(("title", "card_point"), (
    (ui.FORTUNE_REWARD, (700, 220)), (ui.PRIVILEGE_CARD, (700, 315)),
))
def test_non_autonomous_consumable_reward_selects_a_visible_card(monkeypatch, world, title, card_point):
    confirm = (960, 984)
    entries = labels((title, 960, 43), ("永动机", 1140, 315), ("光速螺旋桨", 700, 315), ("确认", *confirm))
    reward = Frame(CANVAS, entries)
    selected_image = CANVAS.copy()
    ImageDraw.Draw(selected_image).rectangle((900, 973, 1020, 996), fill=(235, 235, 235))
    selected = Frame(selected_image, entries)
    ready = page(Page.BOARD)

    def select(state, point):
        if point == card_point:
            state.frame = selected
        elif point == confirm and state.frame is selected:
            state.frame = ready

    state = drive(monkeypatch, world, reward, select)
    assert world.war._choose(reward) is ready
    assert state.clicks == [(Page.CHOICE, card_point), (Page.CHOICE, confirm)]


def test_non_autonomous_consumable_reward_waits_for_a_readable_card(monkeypatch, world):
    reward = Frame(CANVAS, labels((ui.PRIVILEGE_CARD, 960, 43), ("请选择一个", 960, 95),
                                  ("加载中", 960, 315), ("确认", 960, 984)))
    state = drive(monkeypatch, world, reward)
    with pytest.raises(task.CurrencyWarsActionUnready, match=ui.PRIVILEGE_CARD):
        world.war._choose(reward)
    assert state.clicks == []


@pytest.mark.parametrize(("reading", "targets"), (
    ("names", ((1174, 336),)),
    ("details", ((1474, 230),)),
    ("prompt", ((593, 230), (883, 230))),
))
def test_aha_equipment_reward_chooses_from_four_cards(monkeypatch, world, reading, targets):
    title = ui.normalized("为「阿哈」选择1件简易装备")
    words = labels((title, 1029, 61), ("备战阶段", 307, 70), ("1-2", 307, 108))
    if reading != "details":
        words += labels(("请选择1个", 1029, 100))
    if reading == "names":
        words += labels(("幸运星", 592, 336), ("折叠小刀", 882, 336), ("轮滑鞋", 1174, 336),
                        ("和平手枪", 1464, 336))
    if reading == "details":
        words += labels(("查看详情", 1474, 392))
    reward = Frame(CANVAS, words)
    ready = page(Page.BOARD, stage="1-2")

    def select(state, point):
        if point == targets[-1]:
            state.frame = ready

    state = drive(monkeypatch, world, reward, select)
    assert reward.page == Page.CHOICE
    assert world.war._play_step(reward) is ready
    assert state.clicks == [(Page.CHOICE, point) for point in targets]
    assert not state.keys


@pytest.mark.parametrize(("reward_ocr", "needs_confirm", "equipment_point"), (
    ("names", False, (1028, 315)),
    ("details", True, (747, 230)),
    ("prompt", False, (1028, 230)),
))
def test_exclusive_endorsement_equipment_reward_resumes_preparation(monkeypatch, world, reward_ocr, needs_confirm,
                                                                equipment_point):
    investment_point = (960, 490)
    confirm_point = (979, 984)
    confirm = labels(("确认", *confirm_point))
    bright = CANVAS.copy()
    ImageDraw.Draw(bright).rectangle((920, 970, 1038, 999), fill=(235, 235, 235))
    stage = labels(("备战阶段", 300, 50), ("1-3", 304, 87))
    investment_words = stage + labels(("请选择投资策略", 960, 100), ("独家代言", *investment_point),
                                      ("选择并获得1件进阶装备。", 960, 545))
    investment = Frame(CANVAS, investment_words)
    chosen = Frame(bright, investment_words + confirm)

    # 用户反馈中标题位于画面顶部。重读时也可能只剩下提示或详情按钮。
    reward_words = stage + labels(("选择装备", 1028, 36 if reward_ocr == "details" else 40),
                                  ("火力风暴潮", 969, 616))
    if reward_ocr != "details":
        reward_words += labels(("请选择1个", 1028, 78))
    if reward_ocr != "prompt":
        reward_words += labels(("查看详情", 747, 372), ("查看详情", 1037, 370), ("查看详情", 1328, 372))
    if reward_ocr == "names":
        reward_words += labels(("行星钻地弹", 738, 313), ("绝对热量", 1028, 315), ("物质分解液", 1320, 315))
    reward = Frame(CANVAS, reward_words)
    selected = Frame(bright, reward_words + confirm)
    ready = Frame(CANVAS, stage + labels(("前台区域", 960, 316), ("后台区域", 960, 576),
                                        ("出战", 1818, 752), ("商店", 1621, 982)))
    result = Frame(CANVAS, labels(("对局胜利", 960, 233), ("返回货币战争", 960, 899)))
    lobby = home()
    routes = {(investment, investment_point): chosen, (chosen, confirm_point): reward,
              (reward, equipment_point): selected if needs_confirm else ready}
    if needs_confirm:
        routes[selected, confirm_point] = ready
    routes[result, (960, 899)] = lobby
    state = drive(monkeypatch, world, investment, lambda s, p: setattr(s, "frame", routes[s.frame, p]))

    def prepare(frame):
        assert frame is ready
        state.frame = result
        return result

    monkeypatch.setattr(world.war, "_prepare", prepare)
    monkeypatch.setattr(world.war, "_run_autonomous_prepare", prepare)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    world.cfg.currencywars_time_limit = 1

    assert world.war.start(resume=True) is True
    assert state.frame is lobby
    assert state.clicks == [(frame.page, point) for frame, point in routes]
    assert state.keys == []


@pytest.mark.parametrize("confirmed", (False, True))
def test_purchase_needs_both_gold_delta_and_slot_change(monkeypatch, world, confirmed):
    offer = model.Offer("那刻夏", 1, (470, 192), 0)
    initial = page(Page.BOARD, ("商店", 1624, 983))
    shop = page(Page.SHOP, ("收起", 1624, 983), gold=7, offers=(offer,))
    bought = page(Page.SHOP, ("收起", 1624, 983), gold=6, offers=())
    monkeypatch.setattr(bought, "shop_changed", lambda old, col: confirmed)
    def click(state, point):
        state.frame = {(Page.BOARD, (1624, 983)): shop,
                       (Page.SHOP, (470, 192)): bought,
                       (Page.SHOP, (1624, 983)): initial}[state.frame.page, point]
    state = drive(monkeypatch, world, initial, click)
    before = board(slot("bench", 0), gold=7, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    if confirmed:
        assert world.war._shop(initial, before, 0) == (initial, 0, True)
        # 下次读盘时，买前空着的备战格里只多出这一张就按商店的姓名记下。
        assert world.war.purchased_card == task.PurchasedCard("1-3", "那刻夏", frozenset({0}))
    else:
        with pytest.raises(task.CurrencyWarsError, match="未确认扣费"):
            world.war._shop(initial, before, 0)
    assert state.clicks.count((Page.SHOP, (470, 192))) == 1


@pytest.mark.parametrize("price", [None, 3])
def test_shop_purchase_blocked_when_local_quote_is_unknown_or_disagrees(monkeypatch, world, price):
    offer = model.Offer("那刻夏", 1, (470, 192), 0)
    shop = page(Page.SHOP, ("收起", 1624, 983), gold=7, offers=(offer,))
    monkeypatch.setattr(shop, "_local_shop_price", lambda *a, **kw: price)
    state = drive(monkeypatch, world, shop, lambda *_: pytest.fail("未核价就发出了输入"))
    before = board(slot("bench", 0), gold=7, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    with pytest.raises(task.CurrencyWarsActionUnready):
        world.war._buy_shop_offer(shop, before, model.BuyShopOfferAction(offer), (offer,), 0)
    assert not state.clicks


@pytest.mark.parametrize("balance", [None, 5, 7])
def test_shop_sold_before_overlay_defers_unverified_balance(monkeypatch, world, balance):
    offer = model.Offer("那刻夏", 3, (470, 192), 0, stars=2)
    shop = page(Page.SHOP, gold=9, offers=(offer,))
    sold = page(Page.SHOP, gold=balance, offers=())
    overlay = page(Page.CHOICE)
    monkeypatch.setattr(sold, "shop_changed", lambda *_: True)
    monkeypatch.setattr(sold, "shop_slot_empty", lambda _: True)
    monkeypatch.setattr(world.war, "_close_shop", lambda _: overlay)
    state = drive(monkeypatch, world, shop, lambda s, p: setattr(s, "frame", sold))
    before = board(slot("bench", 0), gold=9, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    result = world.war._buy_shop_offer(shop, before, model.BuyShopOfferAction(offer), (offer,), 0)
    assert result == (overlay, 0, False)
    assert (before.stage, "商店") in world.war.deferred_operations
    assert not world.war.purchased_card
    assert state.clicks == [(Page.SHOP, offer.point)]


@pytest.mark.parametrize("credited_gold", (4, 8))
def test_sold_slot_with_unclear_balance_is_checked_on_board_without_repurchase(monkeypatch, world, credited_gold):
    offer = model.Offer("那刻夏", 1, (470, 192), 0)
    initial = page(Page.BOARD, ("商店", 1624, 983), gold=5)
    shop = page(Page.SHOP, ("收起", 1624, 983), gold=5, offers=(offer,))
    sold = page(Page.SHOP, ("收起", 1624, 983), gold=None, offers=())
    board_receipt = page(Page.BOARD, gold=credited_gold)
    monkeypatch.setattr(sold, "shop_changed", lambda old, col: True)
    monkeypatch.setattr(sold, "shop_slot_empty", lambda col: True)
    routes = {(initial, (1624, 983)): shop, (shop, (470, 192)): sold, (sold, (1624, 983)): board_receipt}
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    assert world.war._shop(initial, board(slot("bench", 0), lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP), 0) == (board_receipt, 0, True)
    assert state.clicks.count((Page.SHOP, (470, 192))) == 1


@pytest.mark.parametrize(("price", "gold_after", "catalog_changed", "accepted"), (
    (2, 10, True, True), (2, 11, True, True), (2, 17, True, True), (0, 16, True, True),
    (2, 15, False, False), (2, 9, True, False),
))
def test_shop_refresh_verifies_the_catalog_and_accepts_variable_credits(
        monkeypatch, world, price, gold_after, catalog_changed, accepted):
    stage = "1-6"
    button = (1618, 488)
    controls = (("刷新", *button), ("2", 1636, 532)) if price else (("免费刷新", *button),)
    first = page(Page.SHOP, *controls, stage=stage, gold=12, offers=())
    updated = page(Page.SHOP, *controls, stage=stage, gold=gold_after, offers=())
    returned = page(Page.BOARD, stage=stage, gold=gold_after)
    team = board(slot("front", 0, FILLER), slot("bench", 0), slot("bench", 1),
                 stage=stage, used=1, capacity=1, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    # 只核对一次刷新的回执，是否继续刷新交给策略自身的用例。
    monkeypatch.setattr(world.war.shop_rules, "should_refresh", lambda team, price, refreshes, **_: refreshes == used)
    monkeypatch.setattr(updated, "shop_changed", lambda before, column: catalog_changed and before is first)
    monkeypatch.setattr(world.war, "_open_shop", lambda _: first)
    monkeypatch.setattr(world.war, "_settle_shop", lambda frame: frame)
    monkeypatch.setattr(world.war, "_close_shop", lambda _: returned)
    state = drive(monkeypatch, world, first, lambda s, _: setattr(s, "frame", updated))
    used = 1 if price else 0
    if accepted:
        assert world.war._shop(first, team, used) == (returned, used + 1, False)
    else:
        with pytest.raises(task.CurrencyWarsError, match="已尝试 1 次"):
            world.war._shop(first, team, used)
    assert state.clicks == [(Page.SHOP, button)]
    assert world.war.stage_refreshes.get(stage) == (used + 1 if accepted else None)
    assert ((stage, "商店") in world.war.deferred_operations) is not accepted


def test_shop_refresh_checks_the_displayed_price_again_before_input(monkeypatch, world):
    stage = "1-6"
    button = ("刷新", 1618, 488)
    first = page(Page.SHOP, button, ("2", 1636, 532), stage=stage, gold=12, offers=())
    repriced = page(Page.SHOP, button, ("3", 1636, 532), stage=stage, gold=12, offers=())
    team = board(slot("front", 0, FILLER), slot("bench", 0), slot("bench", 1),
                 stage=stage, used=1, capacity=1)
    monkeypatch.setattr(world.war, "_open_shop", lambda _: first)
    monkeypatch.setattr(world.war, "_settle_shop", lambda frame: frame)
    state = drive(monkeypatch, world, first)
    state.frame = repriced
    with pytest.raises(task.CurrencyWarsActionUnready, match="已尝试 0 次"):
        world.war._shop(first, team, 0)
    assert state.clicks == []
    assert stage not in world.war.stage_refreshes


@pytest.mark.parametrize("fault", ("transient", "unavailable", "action_timeout", "stop", "reply_lost"))
def test_shop_refresh_records_only_dispatched_input(monkeypatch, world, fault):
    stage = "1-6"
    point = (1618, 488)
    before = page(Page.SHOP, ("刷新", *point), stage=stage, gold=12, shop_refresh_price=2)
    updated = page(Page.SHOP, stage=stage, gold=10, shop_catalog_changed=lambda f: f is before)
    state = drive(monkeypatch, world, before,
                  lambda s, _: False if fault == "reply_lost" else setattr(s, "frame", updated))
    reads = 0

    def mapping(*args, **kwargs):
        nonlocal reads
        reads += 1
        if fault == "stop":
            task.pause_ctl.checkpoint.side_effect = RunStopRequested()
        elif fault == "action_timeout":
            world.now[0] += 9
        if fault == "unavailable" or fault == "transient" and reads == 1:
            return None
        return point

    world.auto.find_element.side_effect = mapping
    if fault == "transient":
        assert world.war._refresh_shop(before, 2, 0, stage) == (updated, True)
    else:
        error = {
            "unavailable": task.CurrencyWarsActionUnready, "action_timeout": task.CurrencyWarsActionUnready,
            "stop": RunStopRequested, "reply_lost": task.CurrencyWarsReceiptTimeout,
        }[fault]
        with pytest.raises(error):
            world.war._refresh_shop(before, 2, 0, stage)
    sent = fault in ("transient", "reply_lost")
    assert state.clicks == ([(Page.SHOP, point)] if sent else [])
    assert world.war.stage_refreshes.get(stage, 0) == int(fault == "transient")
    assert ((stage, "商店") in world.war.deferred_operations) == (fault == "reply_lost")


@pytest.mark.parametrize("missed_stage", (False, True))
def test_shop_retry_keeps_refresh_budget_after_a_recognition_failure(monkeypatch, world, missed_stage):
    stage = "1-3"
    team = board(slot("front", 0, FILLER), slot("bench", 0), stage=stage, used=1, gold=30, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    boards, shops = [], []
    for index in range(3):
        gold = team.gold - 2 * index
        boards.append(page(Page.BOARD, ("商店", 1624, 983), ("出战", 1818, 751),
                           stage=stage, gold=gold, capacity=(1, 3)))
        shop = page(Page.SHOP, ("收起", 1624, 983), ("刷新", 1627, 511),
                    stage=None if missed_stage else stage, gold=gold, shop_refresh_price=2)
        shop.image = CANVAS.copy()
        ImageDraw.Draw(shop.image).rectangle((387, 78, 588, 185), fill=(70 * index,) * 3)
        shops.append(shop)
    failures = []
    original = shops[1].texts

    def read_row(area):
        if area == (367, 283, 609, 335) and not failures:
            failures.append(area)
            raise OSError("暂时无法读取商店栏位")
        return original(area)

    shops[0].__dict__["offers"] = ()
    monkeypatch.setattr(shops[1], "texts", read_row)
    # 是否继续刷新交给策略自身的用例，这里只核对识别失败后本节点的刷新次数不丢。
    monkeypatch.setattr(lineup_policy, "should_refresh", lambda team, price, refreshes, **_: refreshes < 2)
    monkeypatch.setattr(world.war, "_collect_preparation_rewards", lambda f: (f, True))
    mock_lineup_board(monkeypatch, world, team, *boards)
    monkeypatch.setattr(world.war, "_equip", lambda f, _: f)
    lobby = home()
    result = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (100, 18000), False))
    routes = {(result, (960, 899)): lobby, (boards[-1], (1818, 751)): result}
    routes.update(((f, (1624, 983)), s) for f, s in zip(boards, shops))
    routes.update(((s, (1624, 983)), f) for f, s in zip(boards, shops))
    routes.update(((f, (1627, 511)), s) for f, s in zip(shops, shops[1:]))
    state = drive(monkeypatch, world, boards[0], lambda s, point: setattr(s, "frame", routes[s.frame, point]))
    assert world.war.start(resume=True) is True
    assert len(failures) == 1
    assert state.clicks.count((Page.SHOP, (1627, 511))) == world.war.stage_refreshes[stage] == 2
    assert state.clicks.count((Page.BOARD, (1624, 983))) == 2
    assert set(world.war.stage_refreshes) == {stage}


def test_shop_pending_refresh_is_kept_after_stop(monkeypatch, world):
    stage = "1-6"
    button = (1618, 488)
    shop = page(Page.SHOP, ("刷新", *button), stage=stage, gold=12, shop_refresh_price=2)

    def input_refresh(_state, _point):
        task.pause_ctl.checkpoint.side_effect = RunStopRequested()

    state = drive(monkeypatch, world, shop, input_refresh)
    with pytest.raises(RunStopRequested):
        world.war._refresh_shop(shop, 2, 0, stage)
    assert stage not in world.war.stage_refreshes
    assert (stage, "商店") in world.war.deferred_operations
    assert state.clicks == [(Page.SHOP, button)]


@pytest.mark.parametrize("recognized", (False, True))
def test_movement_waits_for_source_destination_and_deployment_count(monkeypatch, world, recognized):
    a, b = slot("bench", 0, CORE), slot("front", 0)
    first = page(Page.BOARD, stage="1-1", capacity=(0, 3))
    after = page(Page.BOARD, stage="1-1", capacity=(1, 3) if recognized else (0, 3))
    monkeypatch.setattr(first, "slot_occupied", lambda p: p == a.point)
    monkeypatch.setattr(after, "slot_occupied", lambda p: p == b.point)
    state = drive(monkeypatch, world, first)
    world.auto.drag_mouse.side_effect = lambda *args, **kwargs: setattr(state, "frame", after)
    if recognized:
        assert world.war._move(first, board(a, b, stage="1-1", used=0), a, b) == after
    else:
        with pytest.raises(task.CurrencyWarsError, match="角色移动未确认"):
            world.war._move(first, board(a, b, stage="1-1", used=0), a, b)
    assert world.auto.drag_mouse.call_count == 1
    assert state.clicks == []


def test_move_waits_a_bounded_time_if_the_destination_changes_before_input(monkeypatch, world):
    source, target = slot("bench", 0, CORE), slot("front", 0)
    first = page(Page.BOARD, stage="1-1", capacity=(0, 3))
    changed = page(Page.BOARD, stage="1-1", capacity=(0, 3))
    monkeypatch.setattr(first, "slot_occupied", lambda point: point == source.point)
    monkeypatch.setattr(changed, "slot_occupied", lambda point: point in (source.point, target.point))
    drive(monkeypatch, world, first, after_capture=lambda state: setattr(state, "frame", changed))
    with pytest.raises(task.CurrencyWarsActionUnready, match="已尝试 0 次"):
        world.war._move(first, board(source, target, stage="1-1", used=0), source, target)
    world.auto.drag_mouse.assert_not_called()
    assert 8 <= world.now[0] < 9


def test_deployment_reidentifies_the_changed_portrait_before_replanning(monkeypatch, world):
    old, support = slot("bench", 0, FILLER), slot("bench", 1, BAILU)
    target = slot("front", 0)
    team = board(old, support, target, stage="1-1", used=0)
    updated = replace(old, unit=CORE)
    current = replace(team, slots=(updated, support, target))
    deployed = apply_deployment(current, (updated, target))
    image = CANVAS.copy()
    x, y = old.point
    ImageDraw.Draw(image).rectangle((x - 31, y - 31, x + 31, y + 31), fill=(95, 90, 134))

    def preparation(team):
        frame = Frame(image, ())
        frame.__dict__.update(page=Page.BOARD, stage=team.stage, capacity=(team.used, team.capacity), gold=0)
        units = {s.point: s.unit for s in team.slots if s.unit}
        monkeypatch.setattr(frame, "slots", lambda: team.slots)
        monkeypatch.setattr(frame, "slot_occupied", lambda point: point in units)
        monkeypatch.setattr(frame, "card_role", lambda slot: (units[slot.point].front, units[slot.point].back))
        monkeypatch.setattr(frame, "card_stars", lambda slot: units[slot.point].stars)
        return frame

    changed, landed = preparation(current), preparation(deployed)
    detail = page(Page.DETAIL, (CORE.name, 1610, 228), ("前台", 1575, 279), stage=team.stage)
    support_detail = page(Page.DETAIL, (BAILU.name, 1610, 228), ("后台", 1575, 279), stage=team.stage)
    monkeypatch.setattr(detail, "employee_output", lambda **_: True)
    monkeypatch.setattr(support_detail, "employee_output", lambda **_: False)
    routes = {(changed, old.point): detail, (detail, (12, 12)): changed,
              (changed, support.point): support_detail, (support_detail, (12, 12)): changed}
    state = drive(monkeypatch, world, changed, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    for candidate in (old, support):
        portrait = np.broadcast_to(CANVAS.getpixel(candidate.point), (12, 12, 3)).astype(np.int16)
        world.war.slot_cache[(candidate.zone, candidate.index)] = (portrait, candidate.unit.name, False)

    with pytest.raises(task.CurrencyWarsActionUnready, match="瓦尔特.*卡位肖像已变化") as error:
        world.war._move(changed, team, old, target)
    world.auto.drag_mouse.assert_not_called()
    assert not state.clicks

    recovered = world.war._recover_deployment(team, error.value)
    frame, board_now = world.war._read_board(recovered)
    source, destination = world.war._next_deployment(board_now)
    assert (source.unit.name, destination.point) == (CORE.name, target.point)
    world.auto.drag_mouse.side_effect = lambda *_, **__: setattr(state, "frame", landed) or True
    assert world.war._move(frame, board_now, source, destination) is landed
    assert state.clicks == [(Page.BOARD, old.point), (Page.DETAIL, (12, 12))]
    world.auto.drag_mouse.assert_called_once()


@pytest.mark.parametrize("outcome", ("swap", "stale", "no_receipt"))
def test_core_swap_rechecks_both_stars_and_never_duplicates_an_unconfirmed_move(monkeypatch, world, outcome):
    active = slot("front", 0, replace(CORE, stars=1))
    incoming, spare = slot("bench", 0, CORE), slot("bench", 1)
    b = board(active, incoming, spare, used=1, capacity=1)
    first, second = formation.deployment(b)
    middle = apply_deployment(b, first)
    final = apply_deployment(middle, second)

    def image(team):
        frame = page(Page.BOARD, stage=team.stage, capacity=(team.used, team.capacity))
        occupancy = {s.point: s.unit.stars for s in team.slots if s.unit}
        monkeypatch.setattr(frame, "slot_occupied", lambda p: p in occupancy)
        monkeypatch.setattr(frame, "card_stars", lambda s: occupancy.get(s.point))
        return frame

    before, after_first, after_second = map(image, (b, middle, final))
    changed = image(replace(b, slots=(active, replace(incoming, unit=active.unit), spare)))
    state = drive(monkeypatch, world, before)
    world.war.deployment_moves = (first, second)
    if outcome == "stale":
        state.frame = changed
        with pytest.raises(task.CurrencyWarsActionUnready, match="已尝试 0 次"):
            world.war._move(before, b, *first)
        world.auto.drag_mouse.assert_not_called()
        assert 8 <= world.now[0] < 9
        return

    world.auto.drag_mouse.side_effect = lambda *a, **kw: setattr(state, "frame", after_first) or True
    assert world.war._move(before, b, *first) is after_first
    if outcome == "swap":
        world.auto.drag_mouse.side_effect = lambda *a, **kw: setattr(state, "frame", after_second) or True
        assert world.war._move(after_first, middle, *second) is after_second
        assert world.auto.drag_mouse.call_count == 2
    else:
        world.auto.drag_mouse.side_effect = None
        with pytest.raises(task.CurrencyWarsError, match="已尝试 3 次"):
            world.war._move(after_first, middle, *second)
        assert world.auto.drag_mouse.call_count == 4 and state.frame is after_first
        assert not state.clicks


def test_same_name_move_rechecks_gear_and_halo_before_any_input(monkeypatch, world):
    active = slot("front", 0, replace(CORE, stars=1))
    incoming, spare = slot("bench", 0, CORE), slot("bench", 1)
    b = board(active, incoming, spare, used=1, capacity=1)
    frame = page(Page.BOARD, stage=b.stage, capacity=(1, 1))
    monkeypatch.setattr(frame, "slot_occupied", lambda point: point in {active.point, incoming.point})
    monkeypatch.setattr(frame, "card_stars", lambda slot: slot.unit.stars)
    state = drive(monkeypatch, world, frame)
    for halo, equipped in ((True, 0), (False, 1)):
        world.war.deployment_moves = () if halo else formation.deployment(b)
        monkeypatch.setattr(frame, "assigned_halo", lambda _: halo)
        monkeypatch.setattr(frame, "card_equipment", lambda slot: equipped if slot == active else 0)
        with pytest.raises(task.CurrencyWarsActionUnready):
            world.war._move(frame, b, active, spare)
    world.auto.drag_mouse.assert_not_called()
    assert not state.clicks


def test_same_name_replacement_confirms_halo_after_the_new_copy_lands(monkeypatch, world):
    active = slot("front", 0, replace(CORE, stars=1, has_halo=True))
    incoming, spare = slot("bench", 0, CORE), slot("bench", 1)
    b = board(active, incoming, spare, used=1, capacity=1)
    first, second = formation.deployment(b)
    world.war.deployment_moves = (first, second)
    world.war.held_deployment = first

    def frame_of(team, *, halo=False):
        frame = page(Page.BOARD, stage=team.stage, capacity=(team.used, team.capacity))
        occupants = {s.point: s.unit.stars for s in team.slots if s.unit}
        monkeypatch.setattr(frame, "slot_occupied", lambda point: point in occupants)
        monkeypatch.setattr(frame, "card_stars", lambda s: occupants.get(s.point))
        monkeypatch.setattr(frame, "assigned_halo", lambda point: halo and point == active.point)
        monkeypatch.setattr(frame, "slot_portrait_matches", lambda *_: True)
        return frame

    middle = apply_deployment(b, first, replacing_same_name=True)
    final = apply_deployment(middle, second)
    before = frame_of(b, halo=True)
    waiting = frame_of(final)
    confirmed = frame_of(final, halo=True)
    benched = frame_of(middle)

    def next_observation(state):
        if state.frame is waiting:
            state.frame = confirmed if observed_missing else waiting
            observed_missing.append(state.frame)
        return state.frame

    observed_missing = []
    state = drive(monkeypatch, world, before, after_capture=next_observation)
    world.auto.drag_mouse.side_effect = lambda *a, **k: setattr(state, "frame", benched) or True
    assert world.war._move(before, b, *first) is benched
    world.war.deployment_moves = (second,)
    world.auto.drag_mouse.side_effect = lambda *a, **k: setattr(state, "frame", waiting) or True
    assert world.war._move(benched, middle, *second) is confirmed
    assert observed_missing == [waiting, confirmed]
    assert world.auto.drag_mouse.call_count == 2


@pytest.mark.parametrize("replaced", (False, True))
@pytest.mark.parametrize("result_page", (Page.BOARD, Page.BENCH_FULL))
def test_overflow_move_verifies_source_refilled_by_waiting_employee(monkeypatch, world, replaced, result_page):
    source, destination = slot("bench", 2, FILLER), slot("back", 4)
    first = page(Page.BENCH_FULL, stage="3-3", capacity=(8, 9))
    after = page(result_page, stage="3-3", capacity=(9, 9))
    if replaced:
        after.image = Image.new("RGB", CANVAS.size, (180, 170, 160))
    monkeypatch.setattr(first, "slot_occupied", lambda p: p == source.point)
    monkeypatch.setattr(after, "slot_occupied", lambda p: p in (source.point, destination.point))
    state = drive(monkeypatch, world, first)
    world.auto.drag_mouse.side_effect = lambda *args, **kwargs: setattr(state, "frame", after)
    b = board(source, destination, stage="3-3", used=8, capacity=9)
    if replaced:
        assert world.war._move(first, b, source, destination) is after
    else:
        with pytest.raises(task.CurrencyWarsError, match="角色移动未确认"):
            world.war._move(first, b, source, destination)
    assert world.war.preparation_progress == int(replaced)
    world.auto.drag_mouse.assert_called_once()


@pytest.mark.parametrize("same_portrait", (False, True))
def test_regular_deployment_verifies_the_target_portrait_if_the_bench_slot_is_refilled(
        monkeypatch, world, same_portrait):
    source, destination = slot("bench", 0, CORE), slot("front", 0)
    a, b = source.point, destination.point
    first = page(Page.BOARD, stage="1-1", capacity=(0, 3))
    after = page(Page.BOARD, stage="1-1", capacity=(1, 3))
    first.image = CANVAS.copy()
    draw = ImageDraw.Draw(first.image)
    draw.rectangle((a[0] - 23, a[1] - 27, a[0] + 22, a[1] + 12), fill=(227, 165, 83))
    draw.ellipse((a[0] - 18, a[1] - 21, a[0] + 8, a[1] + 2), fill=(32, 189, 232))
    after.image = CANVAS.copy()
    ImageDraw.Draw(after.image).rectangle((a[0] - 32, a[1] - 33, a[0] + 32, a[1] + 32), fill=(181, 45, 198))
    if same_portrait:
        after.image.paste(first.image.crop((a[0] - 24, a[1] - 30, a[0] + 24, a[1] + 16)),
                          (b[0] - 20, b[1] - 43))
    monkeypatch.setattr(first, "slot_occupied", lambda point: point == a)
    monkeypatch.setattr(after, "slot_occupied", lambda point: point in (a, b))
    state = drive(monkeypatch, world, first)
    world.auto.drag_mouse.side_effect = lambda *args, **kwargs: setattr(state, "frame", after)
    team = board(source, destination, stage="1-1", used=0, capacity=3)
    if same_portrait:
        assert world.war._move(first, team, source, destination) is after
    else:
        with pytest.raises(task.CurrencyWarsError, match="角色移动未确认"):
            world.war._move(first, team, source, destination)
    assert world.auto.drag_mouse.call_count == 1


def test_battle_toggles_once_and_never_acts_on_transient_board(monkeypatch, world):
    off, on, false_board = battle(False), battle(True), page(Page.BOARD)
    end = page(Page.NODE_RESULT)
    frames = iter((off, on, false_board, on, on, end))
    state = drive(monkeypatch, world, off)
    def observe():
        state.frame = world.war.frame = next(frames)
        return state.frame
    monkeypatch.setattr(world.war, "_observe", observe)
    assert world.war._watch_battle(off) == end
    assert state.clicks == [(Page.BATTLE, ui.AUTO_TOGGLE)]
    assert not state.keys
    world.auto.drag_mouse.assert_not_called()


def test_recognition_frames_keep_original_pixels_without_replacing_failure_marker(isolated_layout, monkeypatch):
    from utils import paths, runs
    from tasks.weekly.currency_wars_strategies import _run_log

    messages = []
    monkeypatch.setattr(_run_log.log, "info", messages.append)
    journal = task.RunLog(match=2)
    journal.plan("配装", model.SkipEquipAction())
    marker = runs.failure_screenshot_marker()
    images = [Image.new("RGB", (32, 18), (i, 12, 24)) for i in range(6)]
    for i, image in enumerate(images):
        frame = Frame(image, ())
        frame.__dict__.update(stage="2-4", page=Page.BOARD)
        journal.capture(task.io.Observation(image, [], 0, 0))
        journal.issue("原穿戴", frame, "光速螺旋桨", attempt=i)
        journal.issue("回场复核", frame, "再次报告", attempt=i)
    assert runs.failure_screenshot_marker() == marker
    files = list(Path(paths.error_screenshots_dir()).glob("error_cw_*.png"))
    assert len(files) == 6 and journal.diagnostics["复用"] == 6
    for i in range(6):
        path = next(p for p in files if p.name.endswith(f"_1_{i}_{i+1}.png"))
        with Image.open(path) as saved:
            assert saved.tobytes() == images[i].tobytes()
        assert any(path.name in line and f"轮次{i}" in line and "局2 2-4" in line for line in messages)


def test_recognition_does_not_reuse_last_frame_or_change_result_on_write_failure(world, monkeypatch):
    from tasks.weekly.currency_wars_strategies import _run_log

    journal = world.war._run_log
    old, recovered = page(Page.BOARD), page(Page.SHOP)
    world.war.frame = old
    damaged = CANVAS.copy()
    writer = Mock(side_effect=OSError("无空间"))
    monkeypatch.setattr(_run_log, "save_recognition_frame", writer)
    ocr_error = task.CurrencyWarsReadTimeout("OCR失败")
    ocr_error.image = damaged
    take = Mock(side_effect=[RuntimeError("无截图"), ocr_error, recovered])
    monkeypatch.setattr(world.war, "_capture", take)
    assert world.war._observe() is recovered
    assert take.call_count == 3 and writer.call_count == 1 and writer.call_args.args[0] is damaged
    assert journal.diagnostics["无有效帧"] == journal.diagnostics["写入失败"] == 1
    assert not task.save_error_screenshot.called


def test_frame_reports_local_recognition_errors_from_same_capture(world, monkeypatch):
    original = CANVAS.copy()
    issue = Mock()
    monkeypatch.setattr(world.war._run_log, "issue", issue)
    monkeypatch.setattr(task.io.CurrencyWarsIO, "read_screen", lambda: task.io.Observation(original, [], 0, 0))
    monkeypatch.setattr(task.io.CurrencyWarsIO, "read_region_text", Mock(side_effect=ValueError("局部OCR中断")))
    frame = world.war._capture()
    issue.reset_mock()
    assert frame.read_local((40, 40, 100, 110)) is None
    assert issue.call_args.args[1] is frame and frame.image is original
    monkeypatch.setattr(frame, "match", Mock(side_effect=OSError("战斗模板缺失")))
    assert frame.auto_off is None
    assert issue.call_args.args[:2] == ("自动战斗", frame)


def test_result_conflict_and_timeout_save_the_observed_page_before_recovery(world, monkeypatch):
    from tasks.weekly.currency_wars_strategies import _run_log

    frame = page(Page.MATCH_RESULT, has=lambda *args, **kwargs: True)
    world.war.frame = frame
    writer = Mock(return_value="result.png")
    monkeypatch.setattr(_run_log, "save_recognition_frame", writer)
    monkeypatch.setattr(world.war, "_wait", lambda *args: None)
    world.war._record_match_result(frame)
    assert world.war.result is None and writer.call_args.args[0] is frame.image
    with pytest.raises(task.CurrencyWarsReadTimeout, match="未读到结算"):
        world.war._expect(lambda _: False, 3, "未读到结算")
    assert writer.call_count == 1 and world.war._run_log.diagnostics["复用"] == 1


def test_ocr_error_carries_the_original_image(world):
    world.auto.screenshot = CANVAS.copy()
    world.auto.perform_ocr.side_effect = ValueError("识别中断")
    with pytest.raises(task.CurrencyWarsReadTimeout) as failure:
        task.io.CurrencyWarsIO.read_screen()
    assert failure.value.image is world.auto.screenshot
    world.auto.take_screenshot.assert_called_once()


def test_dialog_review_keeps_failed_frame_even_if_next_read_succeeds(world, monkeypatch):
    from tasks.weekly.currency_wars_strategies import _run_log

    first, last = page(Page.CHOICE, stage="1-2"), page(Page.CHOICE, stage="1-2")
    first.image, last.image = CANVAS.copy(), CANVAS.copy()
    writer = Mock(return_value="diagnostic.png")
    monkeypatch.setattr(_run_log, "save_recognition_frame", writer)
    take = Mock(return_value=last)
    monkeypatch.setattr(world.war, "_observe", take)
    read = lambda f: SimpleNamespace(missing="第2栏" if f is first else "", describe=lambda: "补给")
    actual, reading, reads = world.war._read_dialog(
        first, title="补给", read=read, same_popup=lambda _: True, end=100)
    assert (actual, reading.missing, reads) == (last, "", 1)
    assert take.call_count == 1 and writer.call_count == 1
    assert writer.call_args.args[0] is first.image


def test_auto_off_uses_the_project_c_template_with_the_battle_hud():
    image = CANVAS.copy()
    with Image.open("assets/images/share/base/not_auto.png") as mark:
        image.paste(mark.convert("RGB"), (16, 913))
    frame = Frame(image, labels(("1-434%", 750, 27)))
    assert frame.auto_off and frame.page == Page.BATTLE
    assert Frame(image, ()).page == Page.UNKNOWN


@pytest.mark.parametrize("hud", (
    (("3-51%", 752, 27),),
    (("3-5", 726, 27), ("1%", 785, 28)),
    (("3-5", 726, 27), ("12％", 785, 28)),
))
def test_battle_progress_is_recognized_during_animations_without_visible_controls(hud):
    frame = Frame(CANVAS, labels(*hud))
    assert frame.combat_progress and frame.page == Page.BATTLE
    assert not frame.auto_off
    conflict = Frame(CANVAS, labels(*hud, ("出战", 1818, 751)))
    assert conflict.page == Page.CONFLICT


def test_a_stage_number_alone_or_separated_hud_text_is_not_a_battle():
    assert Frame(CANVAS, labels(("3-5", 726, 27))).page == Page.UNKNOWN
    assert Frame(CANVAS, labels(("3-5", 726, 27), ("1%", 784, 150))).page == Page.UNKNOWN


@pytest.mark.parametrize(("entries", "expected"), (
    ((("备战阶段", 469, 46), ("2-6", 468, 77), ("6/6", 959, 262),
      ("前台区域", 974, 315), ("后台区域", 976, 575),
      ("商店", 1624, 982), ("出战", 1816, 752)), Page.BOARD),
    ((("3-5", 726, 27), ("1%", 785, 28)), Page.BATTLE),
    ((("我方行动中", 1790, 999),), Page.BATTLE),
    ((("返回货币战争", 1700, 795),), Page.MATCH_RESULT),
    ((("3-5", 726, 27),), Page.UNKNOWN),
))
def test_capture_uses_confirmed_page_anchors_when_battle_templates_fail(monkeypatch, world, entries, expected):
    def unavailable(path):
        assert path in ("share/base/not_auto.png", "screen/currency_wars/s2_auto_button.png",
                        "forgottenhall/pause.png")
        raise OSError("无法读取战斗模板")

    monkeypatch.setattr(ui, "template", unavailable)
    capture = Mock(side_effect=lambda: Frame(CANVAS, labels(*entries)))
    monkeypatch.setattr(world.war, "_capture", capture)

    assert world.war._observe().page == expected
    assert capture.call_count == (task.MAX_CAPTURE_ATTEMPTS if expected == Page.UNKNOWN else 1)


def test_combat_checks_pause_template_when_the_auto_button_template_fails(monkeypatch):
    image = CANVAS.copy()
    pause = ui.template("forgottenhall/pause.png")
    image.paste(Image.fromarray(pause), ui.AUTO_CONTROLS[:2])
    template = ui.template

    def unavailable(path):
        if path == "screen/currency_wars/s2_auto_button.png":
            raise OSError("无法读取自动战斗按钮模板")
        return template(path)

    monkeypatch.setattr(ui, "template", unavailable)
    assert Frame(image, ()).page == Page.BATTLE


def test_unknown_auto_status_keeps_retry_delay_while_battle_continues(monkeypatch, world):
    def unavailable(path):
        assert path == "share/base/not_auto.png"
        raise OSError("无法读取自动战斗状态模板")

    monkeypatch.setattr(ui, "template", unavailable)
    off = battle(False)
    unreadable = [Frame(CANVAS, labels(("3-5", 726, 27), ("1%", 785, 28))) for _ in range(2)]
    result = page(Page.NODE_RESULT)
    pending = iter((off, *unreadable, off, off, result))
    monkeypatch.setattr(world.war, "_capture", lambda: next(pending))

    assert world.war._watch_battle(off) is result
    world.auto.click_element_with_pos.assert_called_once_with(ui.AUTO_TOGGLE, press_duration=task.CLICK_HOLD)
    world.auto.press_key.assert_not_called()
    world.auto.drag_mouse.assert_not_called()


def test_missing_c_frames_cannot_shorten_the_auto_retry_delay(monkeypatch, world):
    off = battle(False)
    missed = Frame(CANVAS, labels(("3-5", 726, 27), ("1%", 785, 28)))
    assert missed.page == Page.BATTLE and missed.auto_off is False
    result = page(Page.NODE_RESULT)
    clicks = []

    def capture(state):
        if len(clicks) == 2:
            state.frame = result
        else:
            state.frame = missed if 2 <= world.now[0] <= 3 else off

    state = drive(monkeypatch, world, off, lambda *_: clicks.append(world.now[0]), capture)
    assert world.war._watch_battle(off) is result
    assert clicks[1] - clicks[0] == task.AUTO_RETRY_SECONDS
    assert state.clicks == [(Page.BATTLE, ui.AUTO_TOGGLE)] * 2


def test_one_c_match_cannot_enable_auto_during_a_transition(monkeypatch, world):
    off, on = battle(False), battle(True)
    end = page(Page.NODE_RESULT)
    frames = iter((page(Page.UNKNOWN), on, end))
    state = drive(monkeypatch, world, off)
    monkeypatch.setattr(world.war, "_observe", lambda: next(frames))
    assert world.war._watch_battle(off) is end
    assert not state.keys and not state.clicks


def test_c_match_only_allows_the_auto_button_in_battle(monkeypatch, world):
    off = battle(False)
    state = drive(monkeypatch, world, off)
    with pytest.raises(task.CurrencyWarsError, match="只开启游戏自动战斗"):
        world.war._tap(off, (1700, 940), enable_auto=True)
    assert not state.clicks


def test_auto_toggle_retries_only_while_the_game_still_shows_auto_off(monkeypatch, world):
    off = battle(False)
    result = page(Page.NODE_RESULT)

    def click(state, _):
        if len(state.clicks) == 2:
            state.frame = result

    state = drive(monkeypatch, world, off, click)
    assert world.war._watch_battle(off) is result
    assert state.clicks == [(Page.BATTLE, ui.AUTO_TOGGLE)] * 2
    assert world.now[0] >= 13
    assert not state.keys


def test_auto_retry_limit_survives_the_next_battle_watch_window(monkeypatch, world):
    off = battle(False)
    state = drive(monkeypatch, world, off)
    monkeypatch.setattr(task, "BATTLE_SECONDS", 15)

    assert world.war._watch_battle(off) is off
    assert world.war._watch_battle(off) is off
    assert state.clicks == [(Page.BATTLE, ui.AUTO_TOGGLE)] * task.MAX_AUTO_ATTEMPTS

    assert world.war._watch_battle(page(Page.NODE_RESULT)).page == Page.NODE_RESULT
    assert world.war._watch_battle(off) is off
    assert state.clicks == [(Page.BATTLE, ui.AUTO_TOGGLE)] * (2 * task.MAX_AUTO_ATTEMPTS)


def test_auto_already_on_waits_until_budget_with_zero_input(monkeypatch, world):
    on = battle(True)
    state = drive(monkeypatch, world, on)
    world.war.deadline = 8
    with pytest.raises(task.CurrencyWarsError, match="总时限"):
        world.war._watch_battle(on)
    assert not state.clicks and not state.keys
    world.auto.drag_mouse.assert_not_called()


def test_stop_inside_battle_keeps_current_page(monkeypatch, world):
    on = battle(True)
    state = drive(monkeypatch, world, on)
    task.pause_ctl.checkpoint.side_effect = RunStopRequested()
    with pytest.raises(RunStopRequested):
        world.war._watch_battle(on)
    assert not state.clicks and not state.keys


def test_weekly_matches_use_one_deadline_and_stop_after_three_launches(monkeypatch, world):
    frame = home()
    drive(monkeypatch, world, frame)
    launch_deadlines = []
    monkeypatch.setattr(world.war, "_launch", lambda f, r: launch_deadlines.append(world.war.deadline) or f)
    monkeypatch.setattr(world.war, "_play", lambda f, **_: setattr(world.war, "result", True) or f)
    scores = iter((0, 6000, 12000, 18000))
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (next(scores), 18000), False))
    assert world.war.start(weekly=True)
    assert launch_deadlines == [task.TASK_SECONDS] * 3


def test_elapsed_first_weekly_match_cannot_reset_total_deadline(monkeypatch, world):
    frame = home()
    drive(monkeypatch, world, frame)
    launch = Mock(return_value=frame)
    monkeypatch.setattr(world.war, "_launch", launch)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (0, 18000), False))

    def play(f, *, resume_current=False):
        world.now[0] = task.TASK_SECONDS
        return f

    monkeypatch.setattr(world.war, "_play", play)
    with pytest.raises(task.CurrencyWarsBudgetExceeded, match="总时限"):
        world.war.start(weekly=True)
    launch.assert_called_once()


@pytest.mark.parametrize(("minutes", "expected"), [(120, 7200), (30, 1800), (0, None), (-5, None)])
def test_task_limit_minutes_map_to_seconds(minutes, expected):
    assert task.task_limit_seconds(minutes) == expected


@pytest.mark.parametrize("minutes", (None, "bad", float("inf")))
def test_task_limit_seconds_defaults_to_four_hours_for_missing_or_invalid_values(minutes):
    assert task.task_limit_seconds(minutes) == 4 * 60 * 60


def test_currency_wars_time_limit_zero_runs_without_a_deadline(monkeypatch, world):
    frame = home()
    drive(monkeypatch, world, frame)
    world.cfg.currencywars_time_limit = 0
    deadlines = []
    monkeypatch.setattr(world.war, "_launch", lambda f, r: deadlines.append(world.war.deadline) or f)
    monkeypatch.setattr(world.war, "_play", lambda f, **_: setattr(world.war, "result", True) or f)
    scores = iter((0, 18000))
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (next(scores), 18000), False))

    assert world.war.start(weekly=True) is True
    assert deadlines == [None]


def test_recognized_pages_can_continue_after_more_than_sixteen_steps(monkeypatch, world):
    frame = page(Page.CHOICE, stage="1-1")
    next_frame = home()
    drive(monkeypatch, world, frame)
    choose = Mock(side_effect=[frame] * 20 + [next_frame])
    monkeypatch.setattr(world.war, "_choose", choose)
    assert world.war._play(frame) is next_frame
    assert choose.call_count == 21


@pytest.mark.parametrize("next_page", (Page.BATTLE, Page.NODE_RESULT, Page.MATCH_RESULT))
def test_play_allows_battle_or_settlement_after_the_preparation_limit(monkeypatch, world, next_page):
    preparation = page(Page.BOARD, stage="3-5")
    next_frame = page(next_page)
    home = page(Page.HOME)
    play = Mock(side_effect=[preparation] * 15 + [next_frame, home])
    monkeypatch.setattr(world.war, "_play_step", play)
    assert world.war._play(preparation) is home
    assert play.call_count == 17


@pytest.mark.parametrize("paid", (True, False))
def test_same_node_watchdog_distinguishes_experience_credit_from_an_overlay(monkeypatch, world, paid):
    stage = "3-5"
    initial = page(Page.BENCH_FULL, ("购买经验", 298, 864), stage=stage, gold=75, level=9,
                   experience=(68, 72), experience_cost=4, capacity=(9, 9))
    after = (page(Page.BENCH_FULL, stage=stage, gold=71, level=9, experience=(70, 72), capacity=(9, 9))
             if paid else page(Page.CHOICE, stage=stage))
    team = board(stage=stage, gold=75, used=9, capacity=9, level=9, exp=(68, 72))
    home_frame = page(Page.HOME)
    state = drive(monkeypatch, world, initial)
    world.auto.press_key.side_effect = lambda key: (
        state.keys.append((state.frame.page, key)), setattr(state, "frame", after)
    )
    steps = 0

    def step(frame):
        nonlocal steps
        steps += 1
        if steps == 11:
            return world.war._buy_exp(frame, team, 4)
        return home_frame if steps == 22 else frame

    monkeypatch.setattr(world.war, "_play_step", step)
    assert world.war._play(initial) is home_frame and steps == 22
    assert state.keys == [(Page.BENCH_FULL, "f")] and not state.clicks
    assert world.war.preparation_progress == int(paid)


def test_full_bench_experience_batch_uses_f_without_ocr_between_inputs(monkeypatch, world):
    stage = "3-5"
    xp = ("购买经验", 298, 864)
    initial = page(Page.BOARD, xp, stage=stage, gold=50, level=7, experience=(64, 72), experience_cost=4,
                   capacity=(9, 9))
    first_receipt = page(Page.BOARD, xp, stage=stage, gold=46, level=None, experience=(68, 72), experience_cost=4,
                         capacity=(9, 9))
    leveled = page(Page.BOARD, stage=stage, gold=42, level=None, experience=None, capacity=(9, 10))
    team = board(slot("front", 0, CORE), slot("back", 0), slot("bench", 0, BAILU), stage=stage, gold=50,
                 used=9, capacity=9, level=7, exp=(64, 72))
    monkeypatch.setattr(world.war, "_read_board", lambda f, **kwargs: (f, team))
    observations = []

    def capture(s):
        observations.append(len(s.keys))

    state = drive(monkeypatch, world, initial, after_capture=capture)

    def press(key):
        state.keys.append((state.frame.page, key))
        state.frame = first_receipt if len(state.keys) == 1 else leveled

    world.auto.press_key.side_effect = press
    assert world.war._free_reward_slot(initial) is leveled
    assert state.keys == [(Page.BOARD, "f")] * 2 and not state.clicks
    assert 1 not in observations and observations.count(2) >= 2
    assert world.war.preparation_progress == 1
    assert (stage, "经验") not in world.war.deferred_operations


@pytest.mark.parametrize(("gold", "exp", "accepted"), (
    (46, (68, 72), False), (45, (70, 72), False), (47, (70, 72), True), (56, (70, 72), True),
))
def test_experience_receipt_checks_the_budget_and_experience_gain(monkeypatch, world, gold, exp, accepted):
    stage = "3-5"
    xp = ("购买经验", 298, 864)
    initial = page(Page.BOARD, xp, stage=stage, gold=50, level=7, experience=(68, 72), experience_cost=4,
                   capacity=(9, 9))
    receipt = page(Page.BOARD, xp, stage=stage, gold=gold, level=9, experience=exp, experience_cost=4,
                   capacity=(9, 9))
    team = board(stage=stage, gold=50, used=9, capacity=9, level=7, exp=(68, 72))
    state = drive(monkeypatch, world, initial)
    world.auto.press_key.side_effect = lambda key: (
        state.keys.append((state.frame.page, key)), setattr(state, "frame", receipt)
    )
    if accepted:
        assert world.war._buy_exp(initial, team, 4) is receipt
    else:
        with pytest.raises(task.CurrencyWarsError, match="已尝试 1 次"):
            world.war._buy_exp(initial, team, 4)
    assert state.keys == [(Page.BOARD, "f")] and not state.clicks
    assert world.war.preparation_progress == int(accepted)


@pytest.mark.parametrize("experience_after", (None, (22, 48)))
def test_unreadable_experience_uses_one_budgeted_f_probe(monkeypatch, world, experience_after):
    stage = "2-3"
    xp = ("购买经验", 298, 864)
    initial = page(Page.BOARD, xp, stage=stage, gold=40, level=7, experience=None, experience_cost=4,
                   capacity=(7, 7))
    updated = page(Page.BOARD, xp, ("获得经验4", 298, 814), stage=stage, gold=36, level=7,
                   experience=experience_after, experience_cost=4, capacity=(7, 7))
    team = board(slot("front", 0, CORE), slot("back", 0), slot("bench", 0, BAILU), stage=stage,
                 gold=40, used=7, capacity=7, level=7, exp=None)
    state = drive(monkeypatch, world, initial)
    world.auto.press_key.side_effect = lambda key: (
        state.keys.append((state.frame.page, key)), setattr(state, "frame", updated)
    )
    assert world.war._can_buy_exp(team, 4)
    assert not world.war._can_buy_exp(replace(team, gold=3), 4)
    assert world.war._buy_exp(initial, team, 4) is updated
    assert state.keys == [(Page.BOARD, "f")] and not state.clicks
    assert world.war.preparation_progress == 1
    assert not world.war._can_buy_exp(replace(team, gold=36), 4)
    if experience_after is not None:
        assert world.war._can_buy_exp(replace(team, gold=36, exp=experience_after), 4)


def test_an_experience_batch_can_stop_between_f_inputs(monkeypatch, world):
    stage = "3-5"
    frame = page(Page.BOARD, ("购买经验", 298, 864), stage=stage, gold=50, level=9,
                 experience=(64, 72), experience_cost=4, capacity=(9, 9))
    team = board(stage=stage, gold=50, used=9, capacity=9, level=9, exp=(64, 72))
    state = drive(monkeypatch, world, frame)
    original_check = world.war._check_budget

    def check():
        if state.keys:
            raise RunStopRequested()
        original_check()

    monkeypatch.setattr(world.war, "_check_budget", check)
    with pytest.raises(RunStopRequested):
        world.war._buy_exp(frame, team, 4)
    assert state.keys == [(Page.BOARD, "f")] and not state.clicks


def test_preparation_receipts_can_continue_past_the_old_transition_limit(monkeypatch, world):
    frame = page(Page.BENCH_FULL, stage="3-5")
    lobby = home()

    def step(f):
        world.war.preparation_progress += 1
        return lobby if world.war.preparation_progress == 260 else f

    monkeypatch.setattr(world.war, "_play_step", step)
    assert world.war._play(frame) is lobby
    assert world.war.preparation_progress == 260


@pytest.mark.parametrize("failure", (
    task.CurrencyWarsActionUnready, task.CurrencyWarsReceiptTimeout, task.CurrencyWarsError, ValueError,
))
def test_play_replans_from_fresh_frames_after_local_failures(monkeypatch, world, failure):
    frame = page(Page.CHOICE, stage="1-2")
    lobby = home()
    state = drive(monkeypatch, world, frame)
    step = Mock(side_effect=[failure("模拟识别或动作失败")] * 4 + [lobby])
    monkeypatch.setattr(world.war, "_play_step", step)
    assert world.war._play(frame) is lobby
    assert step.call_count == 5
    assert not state.clicks


@pytest.mark.parametrize("transition", (
    "result", "result_after_escape", "result_after_unmapped_abandon", "result_after_failed_abandon",
    "loss_after_failed_abandon", "fight_confirm", "already_open_exit",
    "failed_escape", "late_shop", "board_advanced",
))
@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_stuck_preparation_respects_late_original_match_updates(monkeypatch, world, transition):
    stage = "3-7"
    blocked = page(Page.BOARD, ("出战", 1818, 751), stage=stage, capacity=(1, 3))
    blocked.field_slots = lambda: (slot("front", 0, CORE), slot("back", 0))
    confirm_point, return_point = (963, 694), (960, 899)
    fight_confirm = page(Page.CONFIRM_FIGHT, ("确认", *confirm_point), stage=stage)
    prompt = active_match_exit_dialog()
    resumed = page(Page.BOARD, stage=stage, capacity=(1, 4))
    resumed.field_slots = blocked.field_slots
    shop = page(Page.SHOP, ("收起", 1624, 983), stage=stage)
    wins = transition != "loss_after_failed_abandon"
    result = page(Page.MATCH_RESULT, ("对局胜利" if wins else "对局失败", 960, 233),
                  ("返回货币战争", *return_point))
    lobby = home()
    menu = mode(("进入标准博弈", 1692, 961))
    routes = {
        (fight_confirm, confirm_point): resumed,
        (shop, (1624, 983)): resumed,
        (result, return_point): lobby,
        (lobby, (1600, 972)): menu,
    }
    state = SimpleNamespace(frame=blocked, clicks=[], keys=[], advances=0, receipts=[])
    def prepare(frame):
        if frame is blocked:
            world.war.stage_refreshes[stage] = 2
            world.war.deferred_operations.add((stage, "商店"))
            raise task.CurrencyWarsActionUnready("备战画面未更新")
        assert frame is resumed
        state.receipts.append((world.war.stage_refreshes.get(stage), (stage, "商店") in world.war.deferred_operations))
        state.frame = result
        return world.war._observe()

    def advance_existing_team():
        state.advances += 1
        if state.advances == task.MAX_PREPARATION_FALLBACKS:
            if transition == "result":
                state.frame = result
            elif transition == "fight_confirm":
                state.frame = fight_confirm
            elif transition == "already_open_exit":
                state.frame = prompt
            elif transition == "late_shop":
                state.frame = shop
            elif transition == "board_advanced":
                state.frame = resumed
        return blocked

    original_find = world.auto.find_element.side_effect

    def find(target, *args, **kwargs):
        point = original_find(target, *args, **kwargs)
        if transition == "result_after_unmapped_abandon" and state.frame is prompt and point == (770, 743):
            state.frame = result
            return None
        return point

    def click(point, *, press_duration):
        state.clicks.append((state.frame, point))
        if transition in ("result_after_failed_abandon", "loss_after_failed_abandon") and state.frame is prompt:
            assert point == (770, 743)
            state.frame = result
            return False
        state.frame = routes[state.frame, point]
        return True

    def press(key):
        state.keys.append((state.frame.page, key))
        if transition == "result_after_escape":
            state.frame = result
        elif (state.frame is blocked and transition in ("result_after_unmapped_abandon",
                                                        "result_after_failed_abandon", "loss_after_failed_abandon")):
            state.frame = prompt
        elif transition == "failed_escape" and state.frame is blocked:
            state.frame = prompt
            return False
        elif state.frame is prompt:
            state.frame = resumed
        return True

    on_result = Mock()
    launched = Mock(return_value=lobby)
    rewards = Mock(side_effect=lambda f: (f, (18000, 18000), False))
    monkeypatch.setattr(world.war, "_capture", lambda: state.frame)
    monkeypatch.setattr(world.war, "_run_autonomous_prepare", prepare)
    monkeypatch.setattr(world.war, "_advance_existing_team", advance_existing_team)
    monkeypatch.setattr(world.war, "_on_match_result", on_result)
    monkeypatch.setattr(world.war, "_enter_with_recovery", launched)
    monkeypatch.setattr(world.war, "_check_weekly_reward", rewards)
    world.auto.find_element.side_effect = find
    world.auto.click_element_with_pos.side_effect = click
    world.auto.press_key.side_effect = press

    assert world.war.start(resume=True) is wins
    on_result.assert_called_once_with(result)
    rewards.assert_called_once_with(lobby)
    launched.assert_not_called()
    assert state.advances == task.MAX_PREPARATION_FALLBACKS
    expected_keys = {
        "result_after_escape": [(Page.BOARD, "esc")],
        "result_after_unmapped_abandon": [(Page.BOARD, "esc")],
        "result_after_failed_abandon": [(Page.BOARD, "esc")],
        "loss_after_failed_abandon": [(Page.BOARD, "esc")],
        "already_open_exit": [(Page.END_MATCH_CONFIRM, "esc")],
        "failed_escape": [(Page.BOARD, "esc"), (Page.END_MATCH_CONFIRM, "esc")],
    }
    assert state.keys == expected_keys.get(transition, [])
    expected = {
        "fight_confirm": [(fight_confirm, confirm_point)],
        "late_shop": [(shop, (1624, 983))],
        "result_after_failed_abandon": [(prompt, (770, 743))],
        "loss_after_failed_abandon": [(prompt, (770, 743))],
    }
    assert state.clicks == [*expected.get(transition, ()), (result, return_point)]
    resumes_board = ("fight_confirm", "already_open_exit", "failed_escape", "late_shop", "board_advanced")
    assert state.receipts == ([(2, True)] if transition in resumes_board else [])


def test_preexisting_in_match_exit_prompt_is_cancelled_after_blocked_choice(monkeypatch, world):
    stage = "2-3"
    initial = page(Page.CHOICE, stage=stage, choice="遭遇节点")
    prompt = active_match_exit_dialog()
    ready = page(Page.BOARD, stage=stage)
    return_point = (960, 899)
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", *return_point))
    lobby = home()
    state = SimpleNamespace(frame=initial, clicks=[], keys=[])

    def choose(frame):
        state.frame = prompt
        raise task.CurrencyWarsPageBlocked(frame, "遭遇选择未确认")

    def press(key):
        state.keys.append((state.frame, key))
        if state.frame is prompt and key == "esc":
            state.frame = ready

    def prepare(frame):
        assert frame is ready
        state.frame = won
        return world.war._observe()

    def click(point, *, press_duration):
        state.clicks.append((state.frame, point))
        if state.frame is won and point == return_point:
            state.frame = lobby
        return True

    launched = Mock(return_value=lobby)
    rewards = Mock(side_effect=lambda f: (f, (18000, 18000), False))
    monkeypatch.setattr(world.war, "_capture", lambda: state.frame)
    monkeypatch.setattr(world.war, "_choose", choose)
    monkeypatch.setattr(world.war, "_prepare", prepare)
    monkeypatch.setattr(world.war, "_run_autonomous_prepare", prepare)
    monkeypatch.setattr(world.war, "_enter_with_recovery", launched)
    monkeypatch.setattr(world.war, "_check_weekly_reward", rewards)
    world.auto.press_key.side_effect = press
    world.auto.click_element_with_pos.side_effect = click

    assert world.war.start(resume=True)
    assert state.keys == [(prompt, "esc")]
    assert state.clicks == [(won, return_point)]
    launched.assert_not_called()
    rewards.assert_called_once_with(lobby)


@pytest.mark.parametrize("response", ("board", "quit_prompt", "unchanged", "flicker", "stop", "budget"))
def test_play_tries_one_escape_at_a_blocked_choice_page(monkeypatch, world, response):
    stage = "2-3"
    initial = page(Page.CHOICE, stage=stage, choice="遭遇节点")
    ready = page(Page.BOARD, stage=stage, capacity=(1, 3))
    ready.field_slots = lambda: (slot("front", 0, CORE), slot("back", 0))
    lobby = home()
    state = drive(monkeypatch, world, initial)
    failure = task.CurrencyWarsPageBlocked(initial, "遭遇选择未确认")
    world.war.deadline = 60

    def step(f):
        if f is initial:
            world.war.stage_refreshes[stage] = 1
            raise failure
        assert f is ready
        assert world.war.stage_refreshes[stage] == 1
        assert (stage, "晶矿") in world.war.deferred_operations
        return lobby

    def press(key):
        assert key == "esc"
        state.keys.append(key)
        if response == "board":
            state.frame = ready
        elif response == "quit_prompt":
            state.frame = active_match_exit_dialog()
        elif response == "flicker":
            state.frame = page(Page.CHOICE, choice="遭遇节点")
        elif response == "stop":
            task.pause_ctl.checkpoint.side_effect = RunStopRequested()
        elif response == "budget":
            world.now[0] = 60
        return True

    monkeypatch.setattr(world.war, "_play_step", step)
    world.auto.press_key.side_effect = press
    if response == "board":
        assert world.war._play(initial) is lobby
    else:
        expected = {"quit_prompt": task.CurrencyWarsRestartRequested, "unchanged": task.CurrencyWarsUnavailable,
                    "flicker": task.CurrencyWarsUnavailable, "stop": RunStopRequested,
                    "budget": task.CurrencyWarsBudgetExceeded}[response]
        with pytest.raises(expected) as caught:
            world.war._play(initial)
        if response in ("unchanged", "flicker"):
            assert caught.value is failure
        elif response == "quit_prompt":
            assert caught.value.frame.page == Page.END_MATCH_CONFIRM
    assert state.keys == ["esc"] and not state.clicks


@pytest.mark.parametrize("title", ("投资环境", "请选择投资策略", "补给阶段"))
def test_exhausted_mandatory_choice_keeps_the_choice_error(monkeypatch, world, title):
    initial = page(Page.CHOICE, choice=title)
    blocked = task.CurrencyWarsPageBlocked(initial, f"{title}仍无法提交")
    drive(monkeypatch, world, initial)
    monkeypatch.setattr(world.war, "_play_step", Mock(side_effect=blocked))
    with pytest.raises(task.CurrencyWarsUnavailable, match="仍无法提交"):
        world.war._play(initial)
    world.auto.press_key.assert_not_called()


def test_node_number_flicker_does_not_reset_choice_failure_limit(monkeypatch, world):
    stage = "2-3"
    visible = page(Page.CHOICE, stage=stage, choice="遭遇节点")
    missed = page(Page.CHOICE, choice="遭遇节点")
    ready = page(Page.BOARD, stage=stage, capacity=(1, 3))
    ready.field_slots = lambda: (slot("front", 0, CORE), slot("back", 0))
    lobby = home()
    state = drive(monkeypatch, world, visible)
    failures = []

    def step(frame):
        if frame is ready:
            return lobby
        failures.append(frame)
        state.frame = missed if frame is visible else visible
        if len(failures) > task.MAX_PAGE_FAILURES:
            raise RunStopRequested()
        raise task.CurrencyWarsActionUnready("遭遇选择未确认")

    def press(key):
        state.keys.append(key)
        state.frame = ready
        return True

    monkeypatch.setattr(world.war, "_play_step", step)
    world.auto.press_key.side_effect = press
    assert world.war._play(visible) is lobby
    assert len(failures) == task.MAX_PAGE_FAILURES
    assert state.keys == ["esc"]


def test_escape_recovery_preserves_terminal_disconnect_reason(monkeypatch, world):
    initial = page(Page.CHOICE, choice="遭遇节点", stage="2-3")
    state = SimpleNamespace(frame=initial)
    monkeypatch.setattr(world.war, "_capture", lambda: state.frame)
    monkeypatch.setattr(world.war, "_choose", Mock(side_effect=task.CurrencyWarsPageBlocked(initial, "遭遇选择未确认")))

    def press(key):
        assert key == "esc"
        state.frame = page(Page.DISCONNECTED)
        return True

    world.auto.press_key.side_effect = press
    with pytest.raises(task.CurrencyWarsUnavailable, match="未确认云游戏连接恢复"):
        world.war.start(resume=True)
    world.auto.press_key.assert_called_once_with("esc")
    world.auto.click_element_with_pos.assert_not_called()


@pytest.mark.parametrize("unreadable_last_frame", (False, True))
def test_native_exit_cancel_has_a_local_limit_without_task_deadline(monkeypatch, world, unreadable_last_frame):
    world.cfg.currencywars_time_limit = 0
    initial = page(Page.CHOICE, choice="遭遇节点", stage="2-3")
    prompt = active_match_exit_dialog()
    state = SimpleNamespace(frame=initial, attempts=0)
    monkeypatch.setattr(world.war, "_capture", lambda: state.frame)

    def choose(frame):
        state.frame = prompt
        raise task.CurrencyWarsPageBlocked(frame, "遭遇选择未确认")

    def press(key):
        assert key == "esc" and state.frame is prompt
        state.attempts += 1
        if state.attempts > 2:
            raise RunStopRequested()
        if state.attempts == 2 and unreadable_last_frame:
            state.frame = page(Page.UNKNOWN)
        return False

    monkeypatch.setattr(world.war, "_choose", choose)
    world.auto.press_key.side_effect = press
    with pytest.raises(task.CurrencyWarsUnavailable, match="无法取消局内退局弹窗"):
        world.war.start(resume=True)
    assert state.attempts == 2
    world.auto.click_element_with_pos.assert_not_called()


def test_preparation_failure_can_use_the_visible_fight_button(monkeypatch, world):
    frame = page(Page.BOARD, ("出战", 1817, 751), stage="1-2", capacity=(1, 2))
    monkeypatch.setattr(frame, "slots", lambda: (slot("front", 0, CORE),))
    fighting = battle(True)
    lobby = home()
    prep = Mock(side_effect=task.CurrencyWarsReadTimeout("未能核对部署人数"))
    monkeypatch.setattr(world.war, "_prepare", prep)
    monkeypatch.setattr(world.war, "_watch_battle", lambda _: lobby)
    state = drive(monkeypatch, world, frame, lambda s, _: setattr(s, "frame", fighting))
    assert world.war._play(frame) is lobby
    assert prep.call_count == 2
    assert state.clicks == [(Page.BOARD, (1817, 751))]


def test_takeover_reopens_normal_preparation_when_no_existing_employee_can_fight(monkeypatch, world):
    stage = "1-1"
    shop_point = (1624, 983)
    fight_point = (1818, 751)
    offer = model.Offer(CORE.name, 1, (470, 192), 0, front=True)
    front, rear, reserve = slot("front", 0), slot("back", 0), slot("bench", 0)

    def preparation(cells, used, gold):
        frame = page(Page.BOARD, ("商店", *shop_point), ("出战", *fight_point),
                     stage=stage, capacity=(used, 2), gold=gold)
        monkeypatch.setattr(frame, "field_slots", lambda: cells[:2])
        monkeypatch.setattr(frame, "slots", lambda: cells)
        monkeypatch.setattr(frame, "slot_occupied", lambda point: any(s.point == point and s.occupied for s in cells))
        monkeypatch.setattr(frame, "card_role", lambda _: (True, False))
        monkeypatch.setattr(frame, "card_stars", lambda *args, **kwargs: 1)
        return frame

    initial = preparation((front, rear, reserve), 0, 10)
    recruited = preparation((front, rear, replace(reserve, occupied=True)), 0, 9)
    deployed = preparation((replace(front, occupied=True), rear, reserve), 1, 9)
    shop = page(Page.SHOP, ("收起", *shop_point), stage=stage, gold=10, offers=(offer,))
    sold = page(Page.SHOP, ("收起", *shop_point), stage=stage, gold=9, offers=())
    empty_shop = page(Page.SHOP, ("收起", *shop_point), stage=stage, gold=9, offers=())
    monkeypatch.setattr(sold, "shop_changed", lambda older, column: older is shop and column == 0)
    detail = page(Page.DETAIL, (CORE.name, 1610, 228), ("前台", 1575, 279), stage=stage)
    fighting = battle(True)
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    lobby = home()
    initial_reads = 0

    def read_initial_slots():
        nonlocal initial_reads
        initial_reads += 1
        if initial_reads <= 2:
            raise task.CurrencyWarsReadTimeout("短暂未识别棋盘卡位")
        return front, rear, reserve

    monkeypatch.setattr(initial, "slots", read_initial_slots)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    world.cfg.currencywars_fast_mode = True
    monkeypatch.setattr(task, "TASK_SECONDS", 25)
    routes = {(initial, shop_point): shop, (shop, offer.point): sold, (sold, shop_point): recruited,
              (recruited, reserve.point): detail, (detail, (12, 12)): recruited,
              (deployed, shop_point): empty_shop, (empty_shop, shop_point): deployed,
              (deployed, fight_point): fighting, (won, (960, 899)): lobby}

    def capture(state):
        if state.frame is fighting and world.now[0] >= 2:
            state.frame = won

    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", routes[s.frame, p]), capture)

    def deploy(source, destination, **kwargs):
        assert state.frame is recruited
        assert source == (reserve.point[0] / 1920, reserve.point[1] / 1080)
        assert destination == (front.point[0] / 1920, front.point[1] / 1080)
        state.frame = deployed
        return True

    world.auto.drag_mouse.side_effect = deploy
    assert world.war.start(resume=True) is True
    assert initial_reads > 2
    assert state.clicks.count((Page.SHOP, offer.point)) == 1
    assert state.clicks.count((Page.BOARD, fight_point)) == 1
    assert all(page != Page.BATTLE for page, _ in state.clicks)
    world.auto.drag_mouse.assert_called_once()


@pytest.mark.parametrize("over_capacity", (False, True))
@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_takeover_bounds_unplayable_preparation_and_keeps_the_board(monkeypatch, world, over_capacity):
    stage = "1-1"
    cells = (slot("front", 0, occupied=over_capacity), slot("back", 0, occupied=over_capacity))
    used = 2 if over_capacity else 0
    initial = page(Page.BOARD, ("出战", 1818, 751), stage=stage, capacity=(used, 1), gold=0)
    monkeypatch.setattr(initial, "field_slots", lambda: cells)
    monkeypatch.setattr(initial, "slots", lambda: cells)
    monkeypatch.setattr(initial, "card_role", lambda _: (False, False))
    monkeypatch.setattr(initial, "card_stars", lambda *args, **kwargs: None)
    monkeypatch.setattr(task, "TASK_SECONDS", 25)
    state = drive(monkeypatch, world, initial)

    with pytest.raises(task.CurrencyWarsUnavailable, match="1-1.*重开未完成"):
        world.war.start(resume=True)

    assert world.now[0] < task.TASK_SECONDS
    assert state.frame is initial and not state.clicks
    assert state.keys == [(Page.BOARD, "esc")] * 2
    world.auto.drag_mouse.assert_not_called()


@pytest.mark.parametrize("recovers", (True, False))
@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_takeover_rechecks_zero_input_deployment_after_the_first_fallback(monkeypatch, world, recovers):
    stage = "1-1"
    fight = (1818, 751)
    source, target, rear = slot("bench", 0, replace(CORE, name="备战席第 1 格角色")), slot("front", 0), slot("back", 0)
    team = board(target, rear, source, stage=stage, gold=0, used=0)
    deployed = apply_deployment(team, (source, target))

    def preparation(current, flicker=False):
        image = CANVAS.copy()
        if flicker:
            x, y = target.point
            ImageDraw.Draw(image).rectangle((x - 19, y - 9, x + 19, y + 9), fill=(70, 65, 109))
        frame = Frame(image, labels(("出战", *fight)))
        frame.__dict__.update(page=Page.BOARD, stage=stage, gold=0, capacity=(current.used, current.capacity))
        monkeypatch.setattr(frame, "field_slots", lambda: current.slots[:2])
        monkeypatch.setattr(frame, "slots", lambda: current.slots)
        monkeypatch.setattr(frame, "slot_occupied", lambda p: any(s.point == p and s.occupied for s in current.slots))
        monkeypatch.setattr(frame, "deployed_copy", lambda *_: None)
        return frame

    still, flickering = preparation(team), preparation(team, flicker=True)
    ready, fighting, lobby = preparation(deployed), battle(True), home()
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    recovered = False
    misses = []
    # 明确模拟来源格在两帧之间消失，保证拖动前无法连续确认。
    monkeypatch.setattr(flickering, "slot_occupied", lambda p: False)
    recover = world.war._recover_preparation

    def recover_board(stage, operation, error, **kwargs):
        nonlocal recovered
        if operation == "部署":
            assert isinstance(error, task.CurrencyWarsActionUnready)
            world.auto.drag_mouse.assert_not_called()
            misses.append(error)
            recovered = recovers
        return recover(stage, operation, error, **kwargs)

    def read_team(frame, **_):
        world.war.last_board = deployed if frame is ready else team
        return frame, world.war.last_board

    def capture(state):
        if state.frame in (still, flickering):
            state.frame = still if recovered or state.frame is flickering else flickering
        elif state.frame is fighting:
            state.frame = won

    monkeypatch.setattr(world.war, "_read_board", read_team)
    monkeypatch.setattr(world.war, "_read_default_board", read_team)
    monkeypatch.setattr(world.war, "_collect_preparation_rewards", lambda f: (f, True))
    monkeypatch.setattr(world.war, "_equip", lambda f, _: f)
    monkeypatch.setattr(world.war, "_recover_preparation", recover_board)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    monkeypatch.setattr(task, "TASK_SECONDS", 90)
    routes = {(ready, fight): fighting, (won, (960, 899)): lobby}
    state = drive(monkeypatch, world, still, lambda s, p: setattr(s, "frame", routes[s.frame, p]), capture)

    def drag(start, end, **_):
        assert recovered and state.frame is still
        assert start == (source.point[0] / 1920, source.point[1] / 1080)
        assert end == (target.point[0] / 1920, target.point[1] / 1080)
        state.frame = ready
        return True

    world.auto.drag_mouse.side_effect = drag
    if recovers:
        assert world.war.start(resume=True) is True
        assert len(misses) == 1
        world.auto.drag_mouse.assert_called_once()
        assert state.clicks.count((Page.BOARD, fight)) == 1
    else:
        with pytest.raises(task.CurrencyWarsUnavailable, match="1-1.*重开未完成"):
            world.war.start(resume=True)
        assert misses and not state.clicks
        assert state.keys == [(Page.BOARD, "esc")] * 2
        world.auto.drag_mouse.assert_not_called()
    assert world.now[0] < task.TASK_SECONDS


def test_visible_fight_remains_usable_when_only_the_deployment_count_raises(monkeypatch, world):
    frame = page(Page.BOARD, ("出战", 1817, 751), stage="1-2")
    monkeypatch.setattr(frame, "field_slots", lambda: (slot("front", 0, CORE),))

    def unreadable(_):
        raise RuntimeError("读取部署人数失败")

    monkeypatch.setattr(Frame, "capacity", property(unreadable))
    fighting = battle(True)
    state = drive(monkeypatch, world, frame, lambda s, _: setattr(s, "frame", fighting))
    assert world.war._advance_existing_team() is fighting
    assert state.clicks == [(Page.BOARD, (1817, 751))]


@pytest.mark.parametrize("entry", ("weekly", "single", "loop", "resume", "full"))
@pytest.mark.parametrize("claimed", (True, False))
def test_red_dot_claims_weekly_reward_and_records_full_score(monkeypatch, world, entry, claimed):
    monkeypatch.setattr(task.screen, "change_to", Mock())
    zero_lobby = page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961), ("0/18000", 353, 1000))
    full_lobby = page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961), ("18000/18000", 353, 1000))
    weekly_page = page(Page.WEEKLY, ("18000/18000", 273, 740))
    result = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    ready = page(Page.BOARD, stage="3-7")
    following = []
    played = False

    def on_click(state, point):
        if state.frame is result and point == (960, 899):
            state.frame = full_lobby

    initial = zero_lobby if entry == "full" else (ready if entry == "resume" else full_lobby)
    state = drive(monkeypatch, world, initial, on_click)

    def find_el(target, *args, **kwargs):
        if target == task.RED_EXCLAMATION_MARK:
            return ((380, 950), (397, 967)) if state.frame is full_lobby else None
        if isinstance(target, tuple):
            return tuple(round(value * scale) for value, scale in zip(target[:2], (1920, 1080)))
        return None

    def click_el(target, *args, **kwargs):
        if target == "积分" and state.frame is full_lobby:
            state.frame = weekly_page
            return True
        return False

    world.auto.find_element.side_effect = find_el
    world.auto.click_element.side_effect = click_el
    world.auto.press_key.side_effect = lambda key: (
        state.keys.append((state.frame.page, key)), setattr(state, "frame", full_lobby)
    )

    def fake_claim(*, on_receipt=None, on_issue=None):
        if claimed and on_receipt is not None:
            on_receipt(weekly_page.image)
        return claimed

    claim_mock = Mock(side_effect=fake_claim)
    monkeypatch.setattr(task, "claim_weekly_reward", claim_mock)

    if entry != "weekly":
        def finish_battle(frame):
            nonlocal played
            assert frame is ready
            played = True
            state.frame = result
            return result

        monkeypatch.setattr(world.war, "_run_autonomous_prepare", finish_battle)
        if entry != "resume":
            monkeypatch.setattr(world.war, "_launch", lambda f, _r: setattr(state, "frame", ready) or ready)

    if entry == "full":
        from tasks.daily import daily
        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        monkeypatch.setattr(daily.plan, "select_steps", lambda order, cfg, actions, **kwargs: [
            ("货币战争积分奖励", actions["weekly_currencywars"]),
            ("后续任务", lambda: following.append(True)),
        ])
        assert daily.Daily.start() is True
        assert following == [True]
    else:
        assert world.war.start(weekly=entry == "weekly", loop=entry == "loop", resume=entry == "resume") is True

    claim_mock.assert_called_once()
    assert state.frame is full_lobby
    assert state.keys == [(Page.WEEKLY, "esc")]
    world.cfg.save_timestamp.assert_called_once_with("currencywars_timestamp")
    assert sum(call.args[0] == "货币战争奖励已领取"
               for call in task.Base.send_notification_with_screenshot.call_args_list) == int(claimed)


def test_no_red_dot_skips_opening_weekly_page_and_records_full_home_score(monkeypatch, world):
    lobby = page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961), ("18000/18000", 353, 1000))
    state = drive(monkeypatch, world, lobby)
    claim_mock = Mock()
    monkeypatch.setattr(task, "claim_weekly_reward", claim_mock)

    assert world.war.start(weekly=True) is True
    assert world.war.weekly_score == (18000, 18000)
    claim_mock.assert_not_called()
    assert state.clicks == state.keys == []
    world.cfg.save_timestamp.assert_called_once_with("currencywars_timestamp")


def test_issue_1568_defeat_with_full_score_and_unclaimed_cap_still_completes_without_loop(monkeypatch, world):
    """Issue #1568 回归：战败但积分已满 18000，即使领奖失败/仍有不可领档位也不锁死或阻断后续任务。"""
    lobby = page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961), ("18000/18000", 353, 1000))
    weekly_page = page(Page.WEEKLY, ("18000/18000", 273, 740))
    result = page(Page.MATCH_RESULT, ("挑战失败", 960, 233), ("返回货币战争", 960, 899))
    state = drive(monkeypatch, world, result, lambda s, p: setattr(s, "frame", lobby))

    world.auto.find_element.side_effect = lambda target, *a, **k: (
        ((380, 950), (397, 967)) if target == task.RED_EXCLAMATION_MARK
        else (tuple(round(v * s) for v, s in zip(target[:2], (1920, 1080))) if isinstance(target, tuple) else None)
    )
    world.auto.click_element.side_effect = lambda target, *a, **k: (
        setattr(state, "frame", weekly_page) or True if target == "积分" else False
    )
    world.auto.press_key.side_effect = lambda key: (
        state.keys.append((state.frame.page, key)), setattr(state, "frame", lobby)
    )
    monkeypatch.setattr(task, "claim_weekly_reward", Mock(return_value=False))

    assert world.war.start(weekly=True, resume=True) is True
    assert world.war.result is False
    assert world.war.weekly_score == (18000, 18000)
    assert state.frame is lobby
    assert state.keys == [(Page.WEEKLY, "esc")]
    world.cfg.save_timestamp.assert_called_once_with("currencywars_timestamp")


def test_weekly_start_uses_the_open_points_page_and_returns_home(monkeypatch, world):
    lobby = page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961), ("18000/18000", 353, 1000))
    weekly_page = page(Page.WEEKLY, ("18000/18000", 273, 740))
    state = drive(monkeypatch, world, weekly_page)
    world.auto.press_key.side_effect = lambda key: (
        state.keys.append((state.frame.page, key)), setattr(state, "frame", lobby)
    )
    claim_mock = Mock(return_value=True)
    monkeypatch.setattr(task, "claim_weekly_reward", claim_mock)

    assert world.war.start(weekly=True) is True
    claim_mock.assert_called_once()
    assert state.keys == [(Page.WEEKLY, "esc")]
    assert state.frame is lobby
    world.cfg.save_timestamp.assert_called_once_with("currencywars_timestamp")


def test_reward_fatal_and_stop_errors_propagate(monkeypatch, world):
    lobby = page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961), ("18000/18000", 353, 1000))
    weekly_page = page(Page.WEEKLY, ("18000/18000", 273, 740))
    state = drive(monkeypatch, world, weekly_page)
    from module.automation.background_input import GameWindowLost
    for exc in (RunStopRequested("用户停止"), GameWindowLost("窗口已退出")):
        monkeypatch.setattr(task, "claim_weekly_reward", Mock(side_effect=exc))
        with pytest.raises(type(exc)):
            world.war.start(weekly=True)
    world.cfg.save_timestamp.assert_not_called()
    assert state.frame is weekly_page


def test_flow_from_menu_to_weekly_reward_with_game_auto(monkeypatch, world):
    lobby = page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961), ("18000/18000", 353, 1000))
    weekly_page = page(Page.WEEKLY, ("18000/18000", 273, 740))
    ready = page(Page.BOARD, ("出战", 1818, 748), stage="1-1", capacity=(1, 3))
    off, on = battle(False), battle(True)
    intermediate = page(Page.NODE_RESULT, ("挑战结束", 960, 230), ("前往结算", 959, 895))
    result = page(Page.MATCH_RESULT, ("挑战成功", 959, 233), ("下一步", 960, 895))
    stats = page(Page.MATCH_RESULT, ("返回货币战争", 960, 895))
    monkeypatch.setattr(world.war, "_gather", lambda f: f)
    monkeypatch.setattr(world.war, "_equip", lambda f, _: f)
    team = board(slot("front", 0, CORE), stage="1-1", gold=0, used=1, capacity=3,
                 lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    mock_lineup_board(monkeypatch, world, team, ready)
    monkeypatch.setattr(ready, "number", lambda *a, **k: 4)
    routes = {
        (lobby, (1600, 972)): mode(("进入标准博弈", 1638, 960)),
        (ready, (1818, 748)): off, (off, ui.AUTO_TOGGLE): on,
        (intermediate, (959, 895)): result, (result, (960, 895)): stats, (stats, (960, 895)): lobby,
    }

    def click(state, point):
        if state.frame.page == Page.MODES:
            state.frame = rank()
        elif state.frame.page == Page.RANK:
            state.frame = ready
        else:
            state.frame = routes[state.frame, point]

    def capture(state):
        if state.frame == on:
            state.frame = intermediate

    state = drive(monkeypatch, world, lobby, click, capture)
    world.auto.find_element.side_effect = lambda target, *a, **k: (
        ((380, 950), (397, 967)) if target == task.RED_EXCLAMATION_MARK
        else (tuple(round(v * s) for v, s in zip(target[:2], (1920, 1080))) if isinstance(target, tuple) else None)
    )
    world.auto.click_element.side_effect = lambda target, *a, **k: (
        setattr(state, "frame", weekly_page) or True if target == "积分" else False
    )
    world.auto.press_key.side_effect = lambda key: (
        state.keys.append((state.frame.page, key)), setattr(state, "frame", lobby)
    )
    monkeypatch.setattr(task, "claim_weekly_reward", Mock(return_value=True))
    assert world.war.start()
    assert world.war.result is True
    assert [p for p in state.clicks if p[0] == Page.BATTLE] == [(Page.BATTLE, ui.AUTO_TOGGLE)]
    assert state.keys == [(Page.WEEKLY, "esc")]
    world.cfg.save_timestamp.assert_called_once_with("currencywars_timestamp")


@pytest.mark.parametrize("after_reset", [False, True])
def test_full_run_uses_existing_currency_wars_weekly_timestamp(monkeypatch, world, after_reset):
    from tasks.daily import daily

    cfg = world.cfg
    cfg.currencywars_enable = True
    cfg.asset_manager_enable = False
    cfg.weekly_divergent_enable = False
    cfg.fight_enable = False
    cfg.universe_enable = False
    for mode in ("forgottenhall", "purefiction", "apocalyptic"):
        setattr(cfg, f"{mode}_enable", False)
        setattr(cfg, f"{mode}_timestamp", 0)
    monkeypatch.setattr(daily, "cfg", cfg)
    due = Mock(return_value=after_reset)
    monkeypatch.setattr(daily.Date, "is_next_mon_x_am", due)
    monkeypatch.setattr(daily, "run_steps", lambda steps: [name for name, _ in steps])

    assert ("货币战争积分奖励" in daily.Daily.start()) is after_reset
    due.assert_called_once_with(cfg.currencywars_timestamp, cfg.refresh_hour)


def test_cross_week_reset_does_not_save_completion(monkeypatch, world):
    lobby = page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961), ("18000/18000", 353, 1000))
    drive(monkeypatch, world, lobby)
    from utils.date import Date

    monkeypatch.setattr(Date, "is_next_mon_x_am", lambda *_: True)
    frame, score, claimed = world.war.get_reward(lobby)
    assert frame is lobby and score == (18000, 18000) and claimed is False
    world.cfg.save_timestamp.assert_not_called()


OPENING_AFFIXES = ("首领强化", "战个痛快", "正当防卫", "紧急止血")


def intro_frame(*names, frame_type=Frame):
    row = [(name, x, 983) for name, x in zip(names, (382, 551, 721, 892)) if name is not None]
    return frame_type(CANVAS, labels(
        ("本场对局首领", 585, 201), ("本局奇遇", 1200, 627), ("下一步", 1398, 984),
        ("敌人难度89", 194, 982), *reversed(row),
    ))


def test_enemy_affix_catalog_and_intro_region_require_exact_titles_in_screen_order():
    assert len(s2_catalog.S2_AFFIXES) == 53
    for name, entry in s2_catalog.S2_AFFIXES.items():
        assert s2_catalog.resolve_affix(name) is entry and entry.effect.strip()
        assert intro_frame(name).intro_affixes == (name,)
    assert s2_catalog.resolve_affix("首领强化效果") is None
    for cls in (Frame, firefly_frame):
        frame = intro_frame("首领强化", "入战时紧急止血", "首领强化", "侵蚀 • 随从强化", frame_type=cls)
        noise = labels(("正当防卫", 121, 982), ("战个痛快", 434, 790), ("紧急止血", 1400, 983))
        assert cls(CANVAS, frame.labels + noise).intro_affixes == ("首领强化", "侵蚀·随从强化")
        assert cls(CANVAS, frame.labels[1:]).intro_affixes == ()


@pytest.mark.parametrize("world", (HIGH_HERTA, registry.HIGH_FIREFLY), indirect=True)
def test_enemy_affixes_follow_final_rank_wait_for_animation_and_reset(monkeypatch, world):
    war = world.war
    cls = partial(ui.Frame, options=war.frame_options)
    rank = cls(CANVAS, labels(("入画奇航", 151, 80), ("标准博弈", 155, 884), ("A8财富造物主", 168, 321),
                              ("89", 544, 964), ("[4]", 674, 965), ("开始对局", 1692, 966)))
    original = page(Page.RANK, rank_mode="normal", rank_affixes=1)
    monkeypatch.setattr(war, "_select_rank", lambda _: rank)
    first = intro_frame(frame_type=cls)
    complete = intro_frame(*OPENING_AFFIXES, frame_type=cls)
    frames = iter((first, intro_frame(*OPENING_AFFIXES[:3], frame_type=cls), complete))
    planes = cls(CANVAS, labels(("位面", 444, 345), ("点击空白处继续", 959, 960)))

    def click(state, point):
        if state.frame is rank:
            state.frame = first
        else:
            assert state.frame is complete
            assert war.enemy_affixes.opening == OPENING_AFFIXES
            state.frame = planes

    def advance(state):
        if state.frame not in (rank, planes):
            state.frame = next(frames, complete)

    state = drive(monkeypatch, world, rank, click, advance)
    assert war._launch(original, False) is first
    war._reset_match_state()
    assert war.enemy_affixes.expected == 4 and war.enemy_affixes.opening is None
    assert war._play_step(first) is planes
    assert state.clicks == [(Page.RANK, (1692, 966)), (Page.REVEAL, (1398, 984))]
    assert war.enemy_affixes.complete and war.enemy_affixes.active == OPENING_AFFIXES
    war._reset_match_state()
    assert war.enemy_affixes == task.EnemyAffixes()


@pytest.mark.parametrize("world", (HIGH_HERTA, registry.HIGH_FIREFLY), indirect=True)
@pytest.mark.parametrize("expected", (0, 4))
def test_enemy_affixes_no_reread_on_zero_or_complete_preview(monkeypatch, world, expected):
    war = world.war
    war.enemy_affixes = task.EnemyAffixes(expected)
    names = OPENING_AFFIXES[:expected]
    frame = intro_frame(*names)
    observe = Mock(side_effect=AssertionError("不应重读"))
    monkeypatch.setattr(war, "_observe", observe)
    assert war._review_intro_affixes(frame) is frame
    assert war.enemy_affixes == task.EnemyAffixes(expected, names, names)
    assert war.enemy_affixes.complete


@pytest.mark.parametrize("world", (HIGH_HERTA, registry.HIGH_FIREFLY), indirect=True)
def test_enemy_affixes_incomplete_keep_best_single_frame_and_only_one_retry_budget(monkeypatch, world):
    war = world.war
    war.enemy_affixes = task.EnemyAffixes(4)
    first = intro_frame(*OPENING_AFFIXES[:2])
    best = intro_frame(*OPENING_AFFIXES[1:])
    last = intro_frame("首领强化")
    observe = Mock(side_effect=[best, last, last, last, last])
    monkeypatch.setattr(war, "_observe", observe)
    monkeypatch.setattr(war, "_click_to", lambda frame, *args, **kwargs: frame)
    assert war._play_step(first) is last
    assert war._play_step(last) is last
    assert observe.call_count == 5 and all(c.kwargs["until"] == 60 for c in observe.call_args_list)
    assert war.enemy_affixes.opening == OPENING_AFFIXES[1:]
    assert not war.enemy_affixes.complete and war.enemy_affixes.active is None


@pytest.mark.parametrize("world", (HIGH_HERTA, registry.HIGH_FIREFLY), indirect=True)
def test_enemy_affixes_unknown_count_waits_for_stability_but_does_not_claim_completeness(monkeypatch, world):
    first = intro_frame("战个痛快")
    full = intro_frame(*OPENING_AFFIXES)
    observe = Mock(side_effect=[first, first, full, full, full])
    monkeypatch.setattr(world.war, "_observe", observe)
    assert world.war._review_intro_affixes(first) is full
    assert 2 <= world.now[0] <= 60 and observe.call_count <= 5
    assert world.war.enemy_affixes == task.EnemyAffixes(None, OPENING_AFFIXES)
    assert not world.war.enemy_affixes.complete


@pytest.mark.parametrize("world", (HIGH_HERTA, registry.HIGH_FIREFLY), indirect=True)
def test_enemy_affix_review_stops_at_deadline_and_does_not_click_after_page_change(monkeypatch, world):
    war = world.war
    first = intro_frame("正当防卫")
    war.enemy_affixes = task.EnemyAffixes(3)
    war.deadline = 120

    def timeout(*, until):
        assert until == 60
        world.now[0] = until
        raise task.CurrencyWarsReadTimeout("超时")

    monkeypatch.setattr(war, "_observe", timeout)
    assert war._review_intro_affixes(first) is first
    assert war.enemy_affixes == task.EnemyAffixes(3, ("正当防卫",))
    war._reset_match_state()
    planes = Frame(CANVAS, labels(("位面", 444, 345), ("点击空白处继续", 959, 960)))
    monkeypatch.setattr(war, "_observe", Mock(side_effect=[page(Page.UNKNOWN), planes]))
    assert war._play_step(first) is planes
    assert not world.auto.click_element_with_pos.called
    assert war.enemy_affixes == task.EnemyAffixes(None, ("正当防卫",))


def test_enemy_affixes_do_not_wait_for_other_strategies_or_other_reveals(monkeypatch, world):
    preview = intro_frame(*OPENING_AFFIXES)
    planes = Frame(CANVAS, labels(("位面", 444, 345), ("点击空白处继续", 959, 960)))
    monkeypatch.setattr(world.war, "_click_to", lambda frame, *a, **kw: frame)
    monkeypatch.setattr(world.war, "_observe", Mock(side_effect=AssertionError("不应复核")))
    assert not world.war.track_enemy_affixes
    assert world.war._play_step(preview) is preview
    world.war.track_enemy_affixes = True
    assert world.war._play_step(planes) is planes
    assert world.war.enemy_affixes == task.EnemyAffixes()


@pytest.mark.parametrize("world", (HIGH_HERTA,), indirect=True)
def test_enemy_affixes_survive_same_match_resume_and_clear_on_new_match(world):
    war = world.war
    war.configured_strategy = HIGH_HERTA
    war._set_strategy_for_mode("normal")
    war.enemy_affixes = task.EnemyAffixes(4, OPENING_AFFIXES, OPENING_AFFIXES)
    home_frame = page(Page.HOME)
    assert war._play_with_restarts(home_frame) is home_frame
    assert war.enemy_affixes.opening == OPENING_AFFIXES
    war._start_match_callback(page(Page.RANK, rank_affixes=2))()
    assert war._play_with_restarts(home_frame) is home_frame
    assert war.enemy_affixes == task.EnemyAffixes(2)


@pytest.mark.parametrize("world", (HIGH_HERTA, registry.HIGH_FIREFLY), indirect=True)
def test_enemy_affixes_obey_task_deadline_and_propagate_terminal_errors(monkeypatch, world):
    war = world.war
    war.deadline = 3

    def timeout(*, until):
        assert until == 3
        world.now[0] = until
        raise task.CurrencyWarsReadTimeout("超时")

    monkeypatch.setattr(war, "_observe", timeout)
    with pytest.raises(task.CurrencyWarsBudgetExceeded):
        war._play_step(intro_frame())
    assert not world.auto.click_element_with_pos.called


@pytest.mark.parametrize("world", (HIGH_HERTA, registry.HIGH_FIREFLY), indirect=True)
def test_enemy_affixes_preserve_opening_and_only_update_after_investment_receipt(monkeypatch, world):
    war = world.war
    names = ("正当防卫", "吸星魔王", "首领强化", "战个痛快")
    war.enemy_affixes = task.EnemyAffixes(4)
    war._review_intro_affixes(intro_frame(*names))
    assert war.enemy_affixes.active == names[1:]
    frame = page(Page.CHOICE, choice="请选择投资策略", stage="2-1", investment_groups=((0,), (1,), (2,)))
    frame.investment_titles = lambda: ("退化", "其他投资", "敌后破坏")
    frame.investment_selected_column = lambda: 0
    board = page(Page.BOARD)

    def choose(f, *args, **kwargs):
        assert war.enemy_affixes.active == names[1:]
        kwargs["on_confirm"](f)
        assert war.enemy_affixes.active == names[1:]
        return board

    monkeypatch.setattr(war, "_choose_single", choose)
    state = war._autonomous_dialog_snapshot(frame)
    assert war._submit_autonomous_investment(frame, state, model.SelectDialogIndicesAction((0,))) is board
    assert war.enemy_affixes == task.EnemyAffixes(4, names, names[1:3])
    war._record_affix_change("敌后破坏")
    assert war.enemy_affixes.opening == names and war.enemy_affixes.active is None


@pytest.mark.parametrize("world", (HIGH_HERTA, registry.HIGH_FIREFLY), indirect=True)
@pytest.mark.parametrize("preselected", (False, True))
def test_enemy_affixes_cleanse_uses_clicked_name_only_after_transition(monkeypatch, world, preselected):
    war = world.war
    war.configured_strategy = world.cfg.currencywars_strategy
    war._set_strategy_for_mode("normal")
    names = ("榜样激励", "永久创伤")
    war.enemy_affixes = task.EnemyAffixes(2, names, names)
    selected = dragon_cleanse_dialog((888, 1204), selected=True)
    initial = selected if preselected else dragon_cleanse_dialog((888, 1204))
    board = page(Page.BOARD, stage="1-9")

    def click(state, point):
        assert war.enemy_affixes.active == names
        state.frame = board if state.frame is selected else selected

    state = drive(monkeypatch, world, initial, click)
    assert war._play_step(initial) is board
    assert len(state.clicks) == (1 if preselected else 2)
    assert war.enemy_affixes.opening == names
    assert war.enemy_affixes.active == (None if preselected else names[1:])


PROFILE_DANGERS = {
    registry.DEFAULT_STRATEGY: "首领强化", registry.HIGH_FIREFLY: "随从强化", HIGH_HERTA: "开局不利",
    registry.HIGH_ANAXA: "一鼓作气", registry.A820_ANAXA: "融资危机", registry.HIGH_SERVAL: "成长的烦恼",
}
AFFIX_PROFILES = tuple(PROFILE_DANGERS)


def configure_dangerous_opening(world, *, enabled=True, profiles=None):
    war, config = world.war, world.cfg
    key = config.currencywars_strategy
    config.currencywars_avoid_dangerous_affixes = enabled
    if profiles is None:
        profiles = {k: [name] for k, name in PROFILE_DANGERS.items()}
    config.currencywars_dangerous_affixes = profiles
    war.configured_strategy = key
    war._set_strategy_for_mode("normal")
    war._begin_run_log(key, "normal", False, False, False)
    war._start_match_callback(page(Page.RANK, rank_affixes=4))()
    war._reset_match_state()
    return war


@pytest.mark.parametrize("world", AFFIX_PROFILES, indirect=True)
@pytest.mark.parametrize("scenario", ("initial", "other_strategy", "cleared"))
def test_dangerous_affixes_empty_profile_never_restarts_even_with_switch_on(world, scenario):
    key = world.cfg.currencywars_strategy
    other = next(strategy for strategy in AFFIX_PROFILES if strategy != key)
    profiles = {} if scenario == "initial" else {other: [OPENING_AFFIXES[0]]}
    if scenario == "cleared":
        profiles[key] = []
    war = configure_dangerous_opening(world, profiles=profiles)
    assert war._dangerous_affixes == ()
    assert not war._check_dangerous_opening
    war.enemy_affixes = task.EnemyAffixes(4, OPENING_AFFIXES, OPENING_AFFIXES)
    war._check_opening_affixes(page(Page.BOARD, stage="1-1"))
    assert not world.auto.press_key.called
    assert not world.auto.click_element_with_pos.called


@pytest.mark.parametrize("world", AFFIX_PROFILES, indirect=True)
@pytest.mark.parametrize("partial", (False, True))
def test_dangerous_affixes_use_current_profile_and_restart_only_on_verified_board(world, monkeypatch, partial):
    key = world.cfg.currencywars_strategy
    name = "吸星魔王" if partial else PROFILE_DANGERS[key]
    war = configure_dangerous_opening(world, profiles={key: [name]} if partial else None)
    assert war._dangerous_affixes == (name,)
    names = ("随强化", "榜激励", "笑面可惩", name) if partial else (name, *OPENING_AFFIXES[1:])
    cls = firefly_frame if key == registry.HIGH_FIREFLY else Frame
    preview = intro_frame(*names, frame_type=cls)
    board = page(Page.BOARD, stage="1-1")
    state = drive(monkeypatch, world, preview, lambda s, p: setattr(s, "frame", board))
    assert war._play_step(preview) is board
    assert war.enemy_affixes.active == ((name,) if partial else names)
    assert war.enemy_affixes.complete == (not partial)
    assert not state.keys
    assert state.clicks == [(Page.REVEAL, (1398, 984))]
    # 投资环境在预览与首次稳定备战之间生效，不能覆盖预览时已确定的命中结果。
    war._record_affix_change("敌后破坏")
    assert war.enemy_affixes.active is None
    monkeypatch.setattr(war, "_settle_board", lambda f: f)
    monkeypatch.setattr(war, "_park_pointer", lambda stage: None)
    monkeypatch.setattr(war, "_restartable_board", lambda f: f is board)
    with pytest.raises(task.DangerousOpening) as exc:
        war._play_step(board)
    assert str(exc.value) == f"命中危险词条「{name}」"
    war._check_opening_affixes(board)  # 同一个 1-1 不再触发。


@pytest.mark.parametrize("world", [HIGH_HERTA], indirect=True)
def test_dangerous_affixes_all_selected_survive_enemy_sabotage_receipt(world, monkeypatch):
    # 20261217-001455-5522：预览四项全命中，随后投资环境选中「敌后破坏」。
    war = configure_dangerous_opening(world, profiles={HIGH_HERTA: list(s2_catalog.S2_AFFIXES)})
    names = ("第一位面强化", "时间刺客", "过热保护", "忽快忽慢")
    messages = []
    monkeypatch.setattr(task.log, "info", messages.append)
    war._review_intro_affixes(intro_frame(*names))
    assert any("开局预览" in m and "命中" in m and "、".join(names) in m for m in messages)
    frame = page(Page.CHOICE, choice="投资环境", stage="1-1", investment_groups=((0,), (1,), (2,)))
    frame.investment_titles = lambda: ("战争边疆", "敌后破坏", "能量邀请")
    board = page(Page.BOARD, stage="1-1")

    def choose(f, *args, **kwargs):
        kwargs["on_confirm"](f)
        return board

    monkeypatch.setattr(war, "_choose_single", choose)
    state = model.DialogSnapshot(frame.page, frame.choice, frame.stage, groups=frame.investment_groups)
    assert war._submit_autonomous_investment(frame, state, model.SelectDialogIndicesAction((1,))) is board
    assert war.enemy_affixes.active is None
    assert not world.auto.press_key.called
    monkeypatch.setattr(war, "_restartable_board", lambda f: f is board)
    with pytest.raises(task.DangerousOpening, match="、".join(names)):
        war._check_opening_affixes(board)


@pytest.mark.parametrize("world", AFFIX_PROFILES, indirect=True)
@pytest.mark.parametrize("source", ("退化", "苍龙濯世"))
def test_dangerous_affixes_removing_only_hit_does_not_cancel_restart(world, monkeypatch, source):
    key = world.cfg.currencywars_strategy
    hit = OPENING_AFFIXES[-1]
    war = configure_dangerous_opening(world, profiles={key: [hit]})
    war._review_intro_affixes(intro_frame(*OPENING_AFFIXES))
    war._record_affix_change(source, hit if source == "苍龙濯世" else None)
    assert war.enemy_affixes.active == OPENING_AFFIXES[:-1]
    monkeypatch.setattr(war, "_restartable_board", lambda f: True)
    with pytest.raises(task.DangerousOpening, match=hit):
        war._check_opening_affixes(page(Page.BOARD, stage="1-1"))


@pytest.mark.parametrize("world", AFFIX_PROFILES, indirect=True)
def test_dangerous_affixes_no_late_decision_or_previous_match_reuse(world, monkeypatch):
    key = world.cfg.currencywars_strategy
    war = configure_dangerous_opening(world, profiles={key: ["首领强化"]})
    board = page(Page.BOARD, stage="1-1")
    monkeypatch.setattr(war, "_restartable_board", Mock(side_effect=AssertionError("不应尝试退局")))
    war._review_intro_affixes(intro_frame(*OPENING_AFFIXES))
    war._start_match_callback(page(Page.RANK, rank_affixes=4))()
    war._reset_match_state()
    war._check_opening_affixes(board)  # 新局没有预览，不继承上一局的命中。
    war._start_match_callback(page(Page.RANK, rank_affixes=4))()
    war._reset_match_state()
    war._review_intro_affixes(intro_frame("首领强化", "吸星魔王", *OPENING_AFFIXES[2:]))
    # 即使后续的生效清单含有危险词条，也不能把开局未命中改成重开。
    war.enemy_affixes = task.EnemyAffixes(4, war.enemy_affixes.opening, ("首领强化",))
    war._check_opening_affixes(board)


@pytest.mark.parametrize("world", (HIGH_HERTA, registry.HIGH_FIREFLY), indirect=True)
@pytest.mark.parametrize("names, active", (
    (("侵蚀·第一位面强化", None, "吸星魔王", "首领强化"), ("侵蚀·第一位面强化", "吸星魔王", "首领强化")),
    ((None, None, None, "吸星魔王"), ("吸星魔王",)),
    (("随强化", "榜激励", "吸星魔王", "首领强化"), ("吸星魔王", "首领强化")),
    ((None, "吸星魔王", "正当防卫", "首领强化"), ("吸星魔王", "正当防卫", "首领强化")),
))
def test_enemy_affixes_absorber_verifies_active_names_with_hidden_titles(monkeypatch, world, names, active):
    war = configure_dangerous_opening(world, profiles={world.cfg.currencywars_strategy: [active[-1]]})
    frame = intro_frame(*names)
    assert frame.intro_affix_slots(4) == tuple(name if name in active else None for name in names)
    observe = Mock(return_value=frame)
    monkeypatch.setattr(war, "_observe", observe)
    monkeypatch.setattr(war, "_restartable_board", lambda f: True)
    war._review_intro_affixes(frame)
    assert observe.call_count == 1
    assert war.enemy_affixes.active == active
    assert not war.enemy_affixes.complete
    with pytest.raises(task.DangerousOpening, match=active[-1]):
        war._check_opening_affixes(page(Page.BOARD, stage="1-1"))


def test_enemy_affixes_absorber_keeps_only_recognized_left_erosion_and_checks_danger(monkeypatch, world):
    danger = "侵蚀·随从强化"
    war = configure_dangerous_opening(world, profiles={world.cfg.currencywars_strategy: [danger]})
    preview = intro_frame(danger, "随从强化", "侵蚀·第三位面强化", "吸星魔王")
    war._review_intro_affixes(preview)
    assert war.enemy_affixes.active == (danger, "侵蚀·第三位面强化", "吸星魔王")
    assert "忽略左侧1条" in war._intro_affix_status(war.enemy_affixes.opening)
    monkeypatch.setattr(war, "_restartable_board", lambda f: True)
    with pytest.raises(task.DangerousOpening, match=danger):
        war._check_opening_affixes(page(Page.BOARD, stage="1-1"))


def test_enemy_affixes_absorber_rechecks_erosion_when_left_titles_are_hidden(monkeypatch, world):
    war = configure_dangerous_opening(world)
    first = intro_frame(None, None, "吸星魔王", "首领强化")
    second = intro_frame("侵蚀·随从强化", None, "吸星魔王", "首领强化")
    observe = Mock(side_effect=[second, second])
    monkeypatch.setattr(war, "_observe", observe)
    war._review_intro_affixes(first)
    assert observe.call_count == 2
    assert war.enemy_affixes.active == ("侵蚀·随从强化", "吸星魔王", "首领强化")


def test_enemy_affixes_absorber_ignores_left_ocr_changes_and_excludes_left_dangers(monkeypatch, world):
    key = world.cfg.currencywars_strategy
    war = configure_dangerous_opening(world, profiles={key: ["笑面可惩", "随从强化"]})
    first = intro_frame("随强化", "榜激励", "笑面可惩", "吸星魔王")
    second = intro_frame(None, None, "笑面可惩", "吸星魔王")
    assert [label.text for label, name in first.intro_affix_labels if name is None] == ["随强化", "榜激励"]
    observe = Mock(side_effect=[second])
    messages = []
    monkeypatch.setattr(war, "_observe", observe)
    monkeypatch.setattr(task.log, "info", messages.append)
    war._review_intro_affixes(first)
    assert war.enemy_affixes == task.EnemyAffixes(4, ("笑面可惩", "吸星魔王"), ("吸星魔王",))
    war._check_opening_affixes(page(Page.BOARD, stage="1-1"))
    assert any("第4位" in m and "忽略左侧3条" in m and "连续两帧一致" in m for m in messages)
    assert any("未命中" in m for m in messages)


@pytest.mark.parametrize("gap", ("位置变化", "右侧变化", "未读全", "页面未知", "页面冲突"))
def test_enemy_affixes_absorber_needs_two_consecutive_matching_frames(monkeypatch, world, gap):
    war = configure_dangerous_opening(world)
    first = intro_frame(None, None, "吸星魔王", "首领强化")
    other = {
        "位置变化": intro_frame(None, None, None, "吸星魔王"),
        "右侧变化": intro_frame(None, None, "吸星魔王", "战个痛快"),
        "未读全": intro_frame(None, None, "吸星魔王", None),
        "页面未知": page(Page.UNKNOWN),
        "页面冲突": page(Page.CONFLICT),
    }[gap]
    observe = Mock(side_effect=[other, first, first])
    monkeypatch.setattr(war, "_observe", observe)
    war._review_intro_affixes(first)
    assert observe.call_count == 3
    assert war.enemy_affixes.active == ("吸星魔王", "首领强化")


@pytest.mark.parametrize("case", (
    "中间缺字", "末尾漏读", "错位", "重复", "同格冲突", "同格多个标题", "未知数量", "最后一帧才读全右侧",
))
def test_enemy_affixes_absorber_does_not_restart_on_ambiguous_or_missing_right(monkeypatch, world, case):
    war = configure_dangerous_opening(world, profiles={world.cfg.currencywars_strategy: ["吸星魔王"]})
    frame = intro_frame(None, "吸星魔王", "随强化", "战个痛快")
    if case == "末尾漏读":
        frame = intro_frame("吸星魔王", "随从强化", "战个痛快", None)
    elif case == "错位":
        frame = Frame(CANVAS, intro_frame().labels + labels(("吸星魔王", 810, 982)))
    elif case == "重复":
        frame = intro_frame(None, None, "吸星魔王", "吸星魔王")
    elif case == "同格冲突":
        frame = Frame(CANVAS, intro_frame(None, None, None, "吸星魔王").labels + labels(("随强化", 910, 980)))
    elif case == "同格多个标题":
        frame = intro_frame("首领强化", "吸星魔王", "正当防卫", None)
        frame = Frame(CANVAS, frame.labels + labels(("紧急止血", 727, 980)))
    elif case == "未知数量":
        war.enemy_affixes = task.EnemyAffixes()
        frame = intro_frame(None, None, None, "吸星魔王")
    last = intro_frame(None, None, None, "吸星魔王") if case == "最后一帧才读全右侧" else frame
    observe = Mock(side_effect=[frame] * 4 + [last])
    monkeypatch.setattr(war, "_observe", observe)
    war._review_intro_affixes(frame)
    assert observe.call_count == (4 if case == "未知数量" else 5)
    assert all(c.kwargs["until"] == 60 for c in observe.call_args_list)
    assert war.enemy_affixes.active is None
    war._check_opening_affixes(page(Page.BOARD, stage="1-1"))
    assert not world.auto.press_key.called and not world.auto.click_element_with_pos.called


@pytest.mark.parametrize("world", AFFIX_PROFILES, indirect=True)
@pytest.mark.parametrize("scenario", ("off", "disabled", "missing", "later", "resume", "unknown"))
def test_dangerous_affixes_never_abandon_an_unverified_or_inactive_match(world, scenario, monkeypatch):
    war = configure_dangerous_opening(world, enabled=scenario != "off")
    names = (PROFILE_DANGERS[world.cfg.currencywars_strategy], *OPENING_AFFIXES[1:])
    if scenario == "unknown":
        war.enemy_affixes = task.EnemyAffixes()
    if scenario == "disabled":
        names = (*names[:3], "吸星魔王")
    preview = intro_frame(*(names[:3] if scenario == "missing" else names))
    monkeypatch.setattr(war, "_observe", Mock(return_value=preview))
    war._review_intro_affixes(preview)
    if scenario == "disabled":
        assert war.enemy_affixes.active == ("吸星魔王",)
    elif scenario == "resume":
        war._start_match_sent = False
        war._reset_match_state()
    elif scenario in ("missing", "unknown"):
        assert war.enemy_affixes.active is None
        # 未核实的预览不能在后续词条更新时补判重开。
        war.enemy_affixes = task.EnemyAffixes(4, names, names)
    war._check_opening_affixes(page(Page.BOARD, stage="1-2" if scenario == "later" else "1-1"))
    war._check_opening_affixes(page(Page.BOARD, stage="1-1"))
    assert not world.auto.press_key.called
    assert not world.auto.click_element_with_pos.called


@pytest.mark.parametrize("world", AFFIX_PROFILES, indirect=True)
def test_dangerous_affixes_reopen_twenty_times_through_owned_prompt_then_play(monkeypatch, world):
    war = configure_dangerous_opening(world)
    initial = page(Page.BOARD, stage="1-1")
    prompt = active_match_exit_dialog()
    menu = mode(("进入标准博弈", 1692, 961))
    state = drive(monkeypatch, world, initial, lambda s, point: setattr(s, "frame", menu))
    monkeypatch.setattr(war, "_restartable_board", lambda f: f is initial)

    def press(key):
        assert state.frame is initial and key == "esc"
        state.keys.append(key)
        state.frame = prompt
        return True

    def reopen(frame, *, resume):
        assert not resume and frame is menu
        state.frame = initial
        war._start_match_callback(page(Page.RANK, rank_affixes=4))()
        return initial

    def play(frame, *, resume_current=False):
        assert frame is initial
        if state.keys:
            war._reset_match_state()
        assert len(state.keys) <= 20
        name = PROFILE_DANGERS[world.cfg.currencywars_strategy] if len(state.keys) < 20 else "复仇心切"
        war._review_intro_affixes(intro_frame(name, *OPENING_AFFIXES[1:]))
        war._check_opening_affixes(frame)
        assert len(state.keys) == 20
        return frame

    world.auto.press_key.side_effect = press
    monkeypatch.setattr(war, "_enter_with_recovery", reopen)
    monkeypatch.setattr(war, "_play", play)
    assert war._play_with_restarts(initial) is initial
    assert state.keys == ["esc"] * 20
    assert state.clicks == [(Page.END_MATCH_CONFIRM, (770, 743))] * 20
    assert "危险词条重开20次，异常重开0/2" in war._run_log.entry
    assert war._loop_matches == 0 and war.result is None


def test_dangerous_affixes_do_not_spend_or_reset_abnormal_restarts(monkeypatch, world):
    war = configure_dangerous_opening(world)
    board = page(Page.BOARD, stage="1-1")
    danger = task.DangerousOpening(board, "命中危险词条")
    blocked = task.CurrencyWarsOpeningBlocked(board, "前台为空")
    stalled = task.CurrencyWarsRestartRequested(board, "无法推进")
    play = Mock(side_effect=[danger, stalled, danger, blocked, danger, danger, stalled])
    restart = Mock(return_value=(board, True))
    monkeypatch.setattr(war, "_play", play)
    monkeypatch.setattr(war, "_restart_match", restart)
    with pytest.raises(task.CurrencyWarsUnavailable, match="已达对局重开上限"):
        war._play_with_restarts(board)
    assert [call.kwargs["start_new"] for call in restart.call_args_list] == [True] * 6 + [False]
    assert "危险词条重开4次，异常重开2/2" in war._run_log.entry
    # 下一轮重新计数。退出前恢复的棋盘不占用异常次数。
    play.side_effect = [stalled, blocked, board]
    restart.side_effect = [(board, False), (board, True)]
    assert war._play_with_restarts(board) is board
    assert "危险词条重开0次，异常重开1/2" in war._run_log.entry


@pytest.mark.parametrize("stop", [False, True])
def test_dangerous_affixes_keep_original_deadline_and_manual_stop(monkeypatch, world, stop):
    war = configure_dangerous_opening(world)
    board = page(Page.BOARD, stage="1-1")
    war.deadline = 3

    def reopen(*args, **kwargs):
        world.now[0] += 1
        if stop:
            task.pause_ctl.checkpoint.side_effect = RunStopRequested()
        return board, True

    play = Mock(side_effect=[task.DangerousOpening(board, "命中危险词条") for _ in range(4)])
    monkeypatch.setattr(war, "_play", play)
    monkeypatch.setattr(war, "_restart_match", reopen)
    with pytest.raises(RunStopRequested if stop else task.CurrencyWarsBudgetExceeded):
        war._play_with_restarts(board)
    assert world.now[0] == (1 if stop else 3)
    assert war.deadline == 3 and not war.in_match


@pytest.mark.parametrize("world", AFFIX_PROFILES, indirect=True)
def test_dangerous_affixes_cancel_restart_on_changed_origin(monkeypatch, world):
    war = configure_dangerous_opening(world)
    board = page(Page.BOARD, stage="1-1")
    changed = page(Page.BOARD, stage="1-2")
    state = drive(monkeypatch, world, changed)
    monkeypatch.setattr(war, "_restartable_board", lambda f: True)
    monkeypatch.setattr(war, "_play", Mock(side_effect=task.DangerousOpening(board, "命中危险词条")))
    with pytest.raises(task.CurrencyWarsUnavailable, match="未确认安全退局"):
        war._play_with_restarts(board)
    assert not state.keys and not state.clicks


def test_s2_opening_boss_and_partner_reveal_needs_both_anchors():
    signed = (("本场对局首领", 585, 201), ("本局奇遇", 1200, 627), ("下一步", 1400, 982))
    full = Frame(CANVAS, labels(*signed))
    assert full.page == Page.REVEAL
    assert full.reveal_button().point == (1400, 982)
    assert Frame(CANVAS, labels(signed[0], signed[2])).page == Page.UNKNOWN


def test_partner_detail_uses_carried_equipment_captions_in_the_shifted_layout():
    board_words = (("备战阶段", 468, 45), ("1-1", 467, 80), ("佩佩", 1522, 409), ("日后台", 1538, 449))
    equipment = (("携带装备", 1452, 635), ("特殊角色携带的装备无法拆除", 1528, 671))
    assert Frame(CANVAS, labels(*board_words, *equipment)).page == Page.PARTNER_DETAIL
    assert Frame(CANVAS, labels(*board_words, equipment[0])).page != Page.PARTNER_DETAIL


def test_equipment_recipe_screen_and_slot_postcondition():
    visible = labels(("那刻夏", 1538, 230), ("推荐光环", 1019, 402), ("推荐装备", 1019, 588),
                     ("合成", 1169, 908))
    before = Frame(CANVAS, visible)
    assert before.page == Page.EQUIPMENT
    assert before.equipment_action().text == "合成"
    assert not before.equipment_changed(before)
    after_image = CANVAS.copy()
    draw = ImageDraw.Draw(after_image)
    draw.rectangle((1619, 789, 1673, 842), fill=(224, 207, 111))
    draw.rectangle((1621, 803, 1649, 831), fill=(153, 29, 174))
    assert Frame(after_image, visible).equipment_changed(before)


def test_equipment_panel_is_recognized_when_full_frame_ocr_omits_the_name():
    detail = (("备战阶段", 467, 55), ("3-4", 467, 82), ("后台", 1550, 270),
              ("速度", 1590, 375), ("推荐", 1512, 818))
    panel = (("推荐光环", 1020, 404), ("推荐装备", 1020, 592))
    opened = Frame(CANVAS, labels(*detail, *panel))
    assert opened.employee_name() is None
    assert opened.page == Page.EQUIPMENT
    assert Frame(CANVAS, labels(*detail, panel[0])).page == Page.DETAIL


def test_unchanged_employee_detail_can_skip_unavailable_recommendation(monkeypatch, world):
    target = slot("back", 1, BAILU)
    before = page(Page.BOARD, stage="3-4")
    detail = page(Page.DETAIL, ("白露", 1535, 231), ("推荐", 1512, 818), stage="3-4")
    after = page(Page.BOARD, stage="3-4")
    monkeypatch.setattr(before, "slot_occupied", lambda point: point == target.point)
    routes = {(before, target.point): detail, (detail, (1512, 818)): detail, (detail, (12, 12)): after}
    state = drive(monkeypatch, world, before, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    assert world.war._equip_once(before, target) == (after, False)
    assert state.clicks == [(Page.BOARD, target.point)] + [(Page.DETAIL, (1512, 818))] * 3 + [
        (Page.DETAIL, (12, 12)),
    ]


@pytest.mark.parametrize("materials_spent", (False, True))
def test_craft_without_equipping_confirms_materials_after_returning_to_board(monkeypatch, world, materials_spent):
    unit = model.Unit("万敌", True, True, 2)
    target = slot("back", 3, unit)
    before = page(Page.BOARD, stage="3-1")
    detail = page(Page.DETAIL, ("万敌", 1520, 231), ("推荐", 1512, 818), stage="3-1")
    craft = page(Page.EQUIPMENT, ("万敌", 1520, 231), ("合成", 1306, 909), stage="3-1")
    craft.image = CANVAS.copy()
    ImageDraw.Draw(craft.image).rectangle((1270, 897, 1342, 921), fill=(155, 153, 152))
    updated = page(Page.EQUIPMENT, ("万敌", 1520, 231), stage="3-1")
    after = page(Page.BOARD, stage="3-1")
    items = ((1844, 248), (1844, 325), (1844, 402))
    monkeypatch.setattr(before, "inventory_items", lambda: items)
    monkeypatch.setattr(after, "inventory_items", lambda: items[:1] if materials_spent else items)
    monkeypatch.setattr(before, "slot_occupied", lambda point: point == target.point)
    monkeypatch.setattr(after, "slot_occupied", lambda point: point == target.point)
    monkeypatch.setattr(after, "slot_portrait_matches", lambda point, _: point == target.point)
    routes = {(before, target.point): detail, (detail, (1512, 818)): craft,
              (craft, (1306, 909)): updated, (updated, (12, 12)): after}
    state = drive(monkeypatch, world, before, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    assert world.war._equip_once(before, target) == (after, materials_spent)
    assert world.war.equipment_deferred_stage == (None if materials_spent else "3-1")
    assert state.clicks == [(Page.BOARD, target.point), (Page.DETAIL, (1512, 818)),
                            (Page.EQUIPMENT, (1306, 909)), (Page.EQUIPMENT, (12, 12))]


@pytest.mark.parametrize("has_receipt", (True, False))
def test_equipment_keeps_the_same_recipe_when_ocr_misses_it_or_reorders_the_row(monkeypatch, world, has_receipt):
    target = slot("back", 0, CER)
    stage = "2-5"
    name = ("刻律德菈", 1520, 231)
    equip = ("合成", 1034, 908)
    other = ("合成", 1170, 909)
    initial = page(Page.BOARD, stage=stage)
    detail = page(Page.DETAIL, name, ("推荐", 1512, 818), stage=stage)
    menu = page(Page.EQUIPMENT, name, equip, other, stage=stage)
    unread = page(Page.EQUIPMENT, name, other, stage=stage)
    reordered = page(Page.EQUIPMENT, name, equip, ("合成", 1170, 907), stage=stage)
    worn = page(Page.EQUIPMENT, name, other, stage=stage)
    worn.image = CANVAS.copy()
    ImageDraw.Draw(worn.image).rectangle((1706, 793, 1756, 840), fill=(233, 151, 133))
    ImageDraw.Draw(worn.image).rectangle((1720, 805, 1743, 828), fill=(172, 220, 206))
    changed = page(Page.EQUIPMENT, name, equip, other, stage=stage)
    changed.image = CANVAS.copy()
    ImageDraw.Draw(changed.image).rectangle((983, 818, 1084, 885), fill=(216, 164, 113))
    after = page(Page.BOARD, stage=stage)
    assert reordered.equipment_action().point == (1170, 907)
    monkeypatch.setattr(initial, "slot_occupied", lambda point: point == target.point)
    monkeypatch.setattr(after, "slot_occupied", lambda point: point == target.point)
    monkeypatch.setattr(after, "slot_portrait_matches", lambda point, _: point == target.point)
    routes = {(initial, target.point): detail, (detail, (1512, 818)): menu,
              (reordered, equip[1:]): worn if has_receipt else changed,
              (worn, (12, 12)): after, (changed, (12, 12)): after}
    menu_scans = 0

    def capture(s):
        nonlocal menu_scans
        if s.frame is menu:
            menu_scans += 1
            if menu_scans > 1:
                s.frame = unread
        elif s.frame is unread:
            s.frame = reordered

    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", routes[s.frame, p]),
                  after_capture=capture)
    assert world.war._equip_once(initial, target) == (after, has_receipt)
    assert world.war.equipment_deferred_stage == (None if has_receipt else stage)
    assert [point for page_kind, point in state.clicks if page_kind == Page.EQUIPMENT] == [equip[1:], (12, 12)]


@pytest.mark.parametrize("same_recipe", (True, False))
def test_team_equipment_compares_recipe_pixels_and_only_recovers_before_input(monkeypatch, world, same_recipe):
    from tasks.weekly.currency_wars_driver import Equipment

    target = slot("back", 0, CER)
    stage = "1-9"
    action = ("合成", 1170, 720)
    text = (("刻律德菈", 1546, 232), action)
    board_before = page(Page.BOARD, stage=stage)
    before = page(Page.EQUIPMENT, *text, stage=stage)
    fresh = page(Page.EQUIPMENT, *text, stage=stage)
    fresh.image = CANVAS.copy()
    if not same_recipe:
        ImageDraw.Draw(fresh.image).rectangle((1105, 625, 1228, 692), fill="white")
    worn = page(Page.EQUIPMENT, ("刻律德菈", 1546, 232), stage=stage)
    after = page(Page.BOARD, stage=stage)
    recipe = Equipment("电磁弹射器", ("和平手枪", "轮滑鞋"), (1147, 656))
    monkeypatch.setattr(before, "equipment_option", lambda _: recipe)
    monkeypatch.setattr(fresh, "equipment_option", lambda _: Equipment(None, (None, "轮滑鞋"), (1147, 656)))
    monkeypatch.setattr(worn, "equipment_changed", lambda _: True)
    monkeypatch.setattr(world.war, "_open_equipment", lambda *_: before)
    monkeypatch.setattr(world.war, "_return_from_equipment", lambda f: after if f in (fresh, worn) else f)
    state = drive(monkeypatch, world, fresh, lambda s, _: setattr(s, "frame", worn))
    assert world.war._equip_once(board_before, target, preferred=recipe) == (after, same_recipe)
    assert state.clicks == ([(Page.EQUIPMENT, action[1:])] if same_recipe else [])


def test_high_equipment_summary_counts_rescans_and_confirmed_updates(monkeypatch, world, high_lineup):
    stage = "2-4"
    target = slot("front", 0, CORE)
    team = board(target, stage=stage, used=1, lineup=high_lineup)
    fight = ("出战", 1818, 750)
    employee = ("那刻夏", 1538, 230)
    recommendation = ("推荐", 1512, 818)
    action = ("穿戴", 1170, 720)
    ready = page(Page.BOARD, fight, stage=stage)
    rescanning = page(Page.BOARD, fight, stage=stage)
    detail = page(Page.DETAIL, employee, recommendation, stage=stage)
    other_detail = page(Page.DETAIL, employee, recommendation, stage=stage)
    menu = page(Page.EQUIPMENT, employee, action, stage=stage)
    equipped = page(Page.EQUIPMENT, employee, stage=stage)
    no_options = page(Page.EQUIPMENT, employee, stage=stage)
    battle = page(Page.BATTLE)
    world.war.configured_strategy = registry.HIGH_ANAXA
    world.war._set_strategy_for_mode("normal")
    team = replace(team, gold=0, slots=(replace(target, unit=replace(target.unit, equipment=0)),))
    mock_lineup_board(monkeypatch, world, team, ready, rescanning)
    for frame in (ready, rescanning):
        monkeypatch.setattr(frame, "slot_occupied", lambda point: point == target.point)
        monkeypatch.setattr(frame, "slot_portrait_matches", lambda *args: True)
        monkeypatch.setattr(frame, "card_equipment", lambda s, f=frame: int(f is rescanning))
        monkeypatch.setattr(frame, "inventory_equipment", lambda f=frame:
                            (((1844, 248), "火力风暴潮"), ((1844, 325), "电磁弹射器")) if f is ready
                            else (((1844, 248), "电磁弹射器"),))
    monkeypatch.setattr(menu, "equipment_option", lambda b: model.Equipment("火力风暴潮", cell=(1147, 656)))
    for f in (equipped, no_options):
        monkeypatch.setattr(f, "equipped_names", lambda: ("火力风暴潮",))
    monkeypatch.setattr(equipped, "equipment_changed", lambda before: before is menu)
    receipts = []
    policy = world.war.autonomous_strategy
    monkeypatch.setattr(policy, "record_recommendation", receipts.append)
    routes = {
        (ready, target.point): detail,
        (detail, recommendation[1:]): menu,
        (menu, (12, 12)): ready,
        (menu, action[1:]): equipped,
        (equipped, (12, 12)): rescanning,
        (rescanning, target.point): other_detail,
        (other_detail, recommendation[1:]): no_options,
        (no_options, (12, 12)): rescanning,
        (rescanning, fight[1:]): battle,
    }
    state = drive(monkeypatch, world, ready, lambda s, p: setattr(s, "frame", routes[s.frame, p]))

    assert world.war._run_autonomous_prepare(ready) is battle
    # 扫描后重新核对原卡位和背包，重开同一角色的具体推荐格，只派发一次。
    assert state.clicks == [
        (Page.BOARD, target.point), (Page.DETAIL, recommendation[1:]), (Page.EQUIPMENT, (12, 12)),
        (Page.BOARD, target.point), (Page.DETAIL, recommendation[1:]), (Page.EQUIPMENT, action[1:]),
        (Page.EQUIPMENT, (12, 12)), (Page.BOARD, target.point), (Page.DETAIL, recommendation[1:]),
        (Page.EQUIPMENT, (12, 12)), (Page.BOARD, fight[1:]),
    ]
    assert policy.equipment_rounds[stage] == 2
    receipt, = receipts
    assert receipt.action.expected_item == "火力风暴潮"
    assert receipt.result == "已穿戴" and receipt.worn_after == ("火力风暴潮",)

@pytest.mark.parametrize(("saved_mode", "configured_mode", "stage", "fast_mode", "scan"), [
    ("normal", "overclock", "2-7", True, True),
    ("normal", "overclock", "2-5", True, False),
    ("overclock", "normal", "2-5", True, True),
    ("overclock", "normal", "2-7", True, False),
    ("normal", "normal", "2-4", False, True),
    ("overclock", "overclock", "2-4", False, True),
    (None, "normal", "2-5", True, True),
    (None, "overclock", "2-7", True, True),
    (None, "normal", "2-4", True, False),
])
def test_high_fast_mode_only_checks_equipment_at_possible_boss_stages(
    monkeypatch, world, high_lineup, saved_mode, configured_mode, stage, fast_mode, scan,
):
    fight, recommend, resume = (1818, 750), (1512, 818), (1692, 961)
    target = slot("front", 0, CORE)
    team = board(target, stage=stage, gold=0, used=1, capacity=3, lineup=high_lineup)
    ready = page(Page.BOARD, ("出战", *fight), stage=stage, capacity=(1, 3), gold=0)
    detail = page(Page.DETAIL, (CORE.name, 1538, 230), ("推荐", *recommend), stage=stage)
    equipment = page(Page.EQUIPMENT, (CORE.name, 1538, 230), stage=stage)
    fighting, lobby = battle(True), home()
    world.cfg.currencywars_strategy = registry.HIGH_ANAXA
    world.cfg.currencywars_type = configured_mode
    world.cfg.currencywars_fast_mode = fast_mode
    monkeypatch.setattr(ready, "inventory_equipment", lambda: (((1844, 248), "生命之环"),))
    monkeypatch.setattr(ready, "slot_occupied", lambda point: point == target.point)
    ready.slots = ready.field_slots = lambda: team.slots

    def read_board(frame):
        world.war.last_board = team
        return frame, team

    monkeypatch.setattr(world.war, "_read_board", read_board)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda frame: (frame, (18000, 18000), False))

    def win_battle(frame):
        assert frame is fighting
        world.war.result = True
        return lobby

    monkeypatch.setattr(world.war, "_watch_battle", win_battle)
    routes = {(ready, target.point): detail, (detail, recommend): equipment,
              (equipment, (12, 12)): ready, (ready, fight): fighting}
    initial = ready
    expected = []
    if saved_mode:
        initial = mode(("继续进度", *resume), ("结束并结算", 1397, 961), (ui.MODE_NAMES[saved_mode], 670, 155))
        routes[initial, resume] = ready
        expected.append((Page.MODES, resume))
    if scan:
        expected.extend(((Page.BOARD, target.point), (Page.DETAIL, recommend), (Page.EQUIPMENT, (12, 12))))
    expected.append((Page.BOARD, fight))
    state = drive(monkeypatch, world, initial, lambda s, point: setattr(s, "frame", routes[s.frame, point]))

    assert world.war.start(resume=True)
    assert world.war.mode == (saved_mode or configured_mode)
    assert world.war.mode_confirmed == bool(saved_mode)
    assert state.clicks == expected
    assert not state.keys



@pytest.mark.parametrize(("same_employee", "worn"), ((True, False), (True, True), (False, False)))
def test_equipment_receipt_timeout_rechecks_the_board_without_repeating_input(monkeypatch, world, same_employee, worn):
    stage = "2-5"
    target = slot("back", 1, BAILU)
    initial = page(Page.BOARD, stage=stage, capacity=(4, 4))
    menu = page(Page.EQUIPMENT, ("白露", 1540, 231), ("穿戴", 1170, 720), stage=stage)
    after = page(Page.BOARD, stage=stage, capacity=(4, 4))
    monkeypatch.setattr(after, "slot_occupied", lambda point: point == target.point)
    monkeypatch.setattr(after, "slot_portrait_matches", lambda *_: same_employee)
    monkeypatch.setattr(initial, "card_equipment", lambda _: 0)
    monkeypatch.setattr(after, "card_equipment", lambda _: int(worn))
    monkeypatch.setattr(world.war, "_open_equipment", lambda *_: menu)
    routes = {(1170, 720): menu, (12, 12): after}
    state = drive(monkeypatch, world, menu, lambda s, p: setattr(s, "frame", routes[p]))
    if same_employee:
        assert world.war._equip_once(initial, target) == (after, worn)
        assert world.war.equipment_deferred_stage == (None if worn else stage)
    else:
        with pytest.raises(task.CurrencyWarsEquipmentReplan, match="需要重读备战"):
            world.war._equip_once(initial, target)
        assert world.war.equipment_deferred_stage == stage
    assert state.clicks == [(Page.EQUIPMENT, (1170, 720)), (Page.EQUIPMENT, (12, 12))]


def test_uncertain_equipment_does_not_retry_on_the_same_node(monkeypatch, world, high_lineup):
    before = page(Page.BOARD, stage="2-5")
    team = board(slot("front", 0, CORE), stage="2-5", lineup=high_lineup)
    world.war.equipment_deferred_stage = "2-5"
    attempt = Mock(return_value=before)
    monkeypatch.setattr(world.war, "_equip_team", attempt)
    assert world.war._equip(before, team) is before
    attempt.assert_not_called()
    assert world.war._equip(before, replace(team, stage="2-6")) is before
    attempt.assert_called_once()



@pytest.mark.parametrize("next_page", (Page.BOARD, Page.UNKNOWN))
def test_optional_equipment_recovers_from_navigation_timeout_only_on_a_known_page(monkeypatch, world,
                                                                                high_lineup, next_page):
    stage = "1-9"
    before = page(Page.BOARD, stage=stage)
    menu = page(Page.EQUIPMENT, stage=stage)
    recovered = page(next_page, stage=stage)
    team = board(slot("front", 0, CORE), stage=stage, lineup=high_lineup)
    monkeypatch.setattr(world.war, "_equip_team", Mock(side_effect=task.CurrencyWarsReceiptTimeout("推荐仍开着")))
    state = drive(monkeypatch, world, menu)
    closes = 0

    def close(frame):
        nonlocal closes
        assert frame is menu
        closes += 1
        if closes == 1:
            raise task.CurrencyWarsReceiptTimeout("正在动画")
        state.frame = recovered
        return recovered

    monkeypatch.setattr(world.war, "_return_from_equipment", close)
    if next_page == Page.BOARD:
        assert world.war._equip(before, team) is recovered
        assert world.war.equipment_deferred_stage == stage
    else:
        with pytest.raises(task.CurrencyWarsError, match="无法识别当前页面"):
            world.war._equip(before, team)
    assert closes == 2
    assert not state.clicks


def test_equipment_replan_reaches_battle_without_reusing_the_old_team(monkeypatch, world, high_lineup):
    stage = "1-9"
    current = page(Page.BOARD, ("出战", 1818, 750), stage=stage)
    team = board(slot("front", 0, CORE), stage=stage, used=1, capacity=1, gold=0, lineup=high_lineup)
    lobby = home()
    seen = []

    def equip(_, __):
        assert not seen
        seen.append("旧装备面板")
        world.war.equipment_deferred_stage = stage
        raise task.CurrencyWarsEquipmentReplan("卡位已变化")

    def play_battle(frame):
        assert frame.page == Page.BATTLE
        return lobby

    monkeypatch.setattr(world.war, "lineup", high_lineup)
    monkeypatch.setattr(world.war, "_settle_board", lambda f: f)
    monkeypatch.setattr(world.war, "_read_board", lambda f: (f, team))
    monkeypatch.setattr(world.war, "_gather", lambda f: f)
    monkeypatch.setattr(world.war, "_equip_team", equip)
    monkeypatch.setattr(world.war, "_watch_battle", play_battle)
    state = drive(monkeypatch, world, current, lambda s, _: setattr(s, "frame", page(Page.BATTLE)))
    assert world.war._play(current) is lobby
    assert state.clicks == [(Page.BOARD, (1818, 750))]
    assert seen == ["旧装备面板"]


def test_equipment_full_checks_all_three_slots_and_detects_game_refusal():
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    for x in (1646, 1731):
        draw.rectangle((x - 23, 796, x + 8, 835), fill=(234, 162, 63))
    assert not Frame(image.copy(), ()).equipment_full()
    draw.rectangle((1795, 796, 1828, 836), fill=(235, 139, 24))
    f = Frame(image, labels(("当前装备不符合穿戴条件", 960, 305)))
    assert f.equipment_full()
    assert f.equipment_refused()


def test_black_market_interrupts_a_board_read_and_closes_without_a_purchase(monkeypatch, world):
    market = Frame(CANVAS, labels(("黑市主理人", 1031, 75), ("轮换商品", 901, 159),
                                 ("招牌商品", 1305, 159), ("详情", 777, 481), ("详情", 1025, 481)))
    assert market.page == Page.BLACK_MARKET and market.stage is None
    assert Frame(CANVAS, labels(("黑市主理人", 165, 247))).page == Page.UNKNOWN
    before = page(Page.BOARD, stage="3-4", capacity=(10, 10))
    after = page(Page.BOARD, stage="3-4", capacity=(10, 10), gold=12)
    calls = 0

    def capture(state):
        nonlocal calls
        calls += 1
        if calls > 1 and state.frame is before:
            state.frame = market

    state = drive(monkeypatch, world, before, lambda s, _: setattr(s, "frame", after), after_capture=capture)
    assert world.war._read_board(before) == (market, None)
    assert world.war._play_step(market) is after
    assert state.clicks == [(Page.BLACK_MARKET, (12, 12))]


def test_late_reveal_interrupts_shop_and_returns_control_to_state_machine(monkeypatch, world):
    ready = page(Page.BOARD, ("商店", 1624, 983))
    reveal = page(Page.REVEAL, ("本局奇遇", 793, 484), ("点击空白处继续", 958, 704))
    state = drive(monkeypatch, world, ready, lambda s, _: setattr(s, "frame", reveal))
    assert world.war._shop(ready, board(slot("bench", 0)), 0) == (reveal, 0, False)
    assert state.clicks == [(Page.BOARD, (1624, 983))]
    assert not world.war.deferred_operations


def svarog_modification(stage=None, *, read_controls=True, costs=(0, 0, 0)):
    words = [("机心巧匠", 1046, 79), ("请选择1个强化效果", 1046, 141)]
    if stage:
        words.extend((("备战阶段", 287, 70), (stage, 287, 106), ("机心巧匠", 130, 331),
                      ("商店", 1624, 982), ("出战", 1818, 751)))
    if read_controls:
        words.extend((("反击模组", 516, 376), ("导弹模组", 918, 376), ("响指模组", 1308, 376)))
        words.append(("确认选择", 1492, 585))
        words.extend((str(cost), x, 375) for cost, x in zip(costs, (815, 1212, 1609)))
        words.extend(("详情", x, 426) for x in (650, 1046, 1444))
    return Frame(CANVAS, labels(*words))


def test_svarog_modification_is_identified_without_a_node():
    pending = svarog_modification()
    assert pending.page is Page.SVAROG_MODIFICATION
    assert pending.stage is None


def test_svarog_bond_in_sidebar_keeps_the_normal_preparation_page():
    normal = Frame(CANVAS, labels(("机心巧匠", 130, 331), ("备战阶段", 287, 70), ("1-2", 287, 106),
                                  ("前台区域", 974, 315), ("后台区域", 976, 575),
                                  ("商店", 1624, 982), ("出战", 1818, 751)))
    assert normal.page is Page.BOARD


@pytest.mark.parametrize("world", ["strategy"], indirect=True)
@pytest.mark.parametrize("strategy", (registry.DEFAULT_STRATEGY, registry.HIGH_ANAXA))
def test_svarog_modification_resumes_preparation_after_deployment_and_at_the_next_node(monkeypatch, world, strategy):
    world.cfg.currencywars_strategy = strategy
    world.cfg.currencywars_fast_mode = True
    clara = model.Unit("克拉拉", True, True, stars=1, output=True, cost=5)
    reserve, target = slot("bench", 0, clara), slot("front", 0)
    before = board(reserve, target, stage="1-2", used=0, gold=0)
    deployed = apply_deployment(before, (reserve, target))

    def preparation(team):
        frame = page(Page.BOARD, ("出战", 1818, 751), stage=team.stage, gold=team.gold,
                     capacity=(team.used, team.capacity), slots=lambda: team.slots)
        occupied = {s.point for s in team.slots if s.occupied}
        monkeypatch.setattr(frame, "slot_occupied", occupied.__contains__)
        return frame

    initial, ready = preparation(before), preparation(deployed)
    after_node = replace(deployed, stage="1-3")
    ready_next = preparation(after_node)
    teams = {initial: before, ready: deployed, ready_next: after_node}
    monkeypatch.setattr(world.war, "_read_default_board", lambda f, **_: (f, teams[f]))
    def read_board(f, **_):
        world.war.last_board = teams[f]
        return f, teams[f]

    monkeypatch.setattr(world.war, "_read_board", read_board)
    monkeypatch.setattr(world.war, "_card_stars", lambda *_: clara.stars)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    monkeypatch.setattr(world.war, "_notify", Mock())
    monkeypatch.setattr(task, "TASK_SECONDS", 40)

    first, following = svarog_modification("1-2"), svarog_modification("1-3")
    transient = Frame(CANVAS, ())
    node_result = Frame(CANVAS, labels(("挑战成功", 960, 233), ("继续挑战", 960, 899)))
    result = Frame(CANVAS, labels(("对局胜利", 960, 233), ("返回货币战争", 960, 899)))
    lobby = home()
    state = SimpleNamespace(frame=initial, clicks=[], unreadable=0)

    def capture():
        if state.frame is transient:
            state.unreadable += 1
            if state.unreadable == 3:
                state.frame = ready_next
        return state.frame

    def click(point, *, press_duration):
        state.clicks.append((state.frame, point))
        if state.frame in (first, following) and point[1] != 585:
            assert any(abs(point[0] - x) < 188 for x in (650, 1046, 1444)) and 177 < point[1] < 397
            return True
        state.frame = {
            (first, (1492, 585)): ready,
            (ready, (1818, 751)): node_result,
            (node_result, (960, 899)): following,
            (following, (1492, 585)): transient,
            (ready_next, (1818, 751)): result,
            (result, (960, 899)): lobby,
        }[state.frame, point]
        # 确认回执暂未返回时，游戏可能已经进入下一页。
        return state.frame is not transient

    def deploy(source, destination, **kwargs):
        assert state.frame is initial
        assert source == (reserve.point[0] / 1920, reserve.point[1] / 1080)
        assert destination == (target.point[0] / 1920, target.point[1] / 1080)
        state.frame = first
        return True

    monkeypatch.setattr(world.war, "_capture", capture)
    world.auto.click_element_with_pos.side_effect = click
    world.auto.drag_mouse.side_effect = deploy

    assert world.war.start(resume=True) is True
    assert state.frame is lobby and state.unreadable == 3
    assert [frame for frame, _ in state.clicks] == [first, first, ready, node_result, following, following,
                                                   ready_next, result]
    world.auto.drag_mouse.assert_called_once()
    world.auto.press_key.assert_not_called()
    task.save_error_screenshot.assert_not_called()


def test_svarog_modification_chooses_a_free_offer_on_the_four_card_layout(monkeypatch, world):
    current = Frame(CANVAS, labels(
        ("机心巧匠", 1046, 79), ("请选择1个强化效果", 1046, 141), ("确认选择", 1492, 585),
        ("反击强化Lv2", 528, 376), ("弹仓扩容", 809, 376), ("响指模组", 1108, 376), ("战备升级", 1405, 376),
        ("2", 714, 375), ("1", 1014, 375), ("0", 1310, 375), ("0", 1609, 375),
        *(("详情", x, 426) for x in (600, 898, 1194, 1492)),
    ))
    ready = page(Page.BOARD, stage="2-5")

    def click(state, point):
        if point == (1492, 585):
            assert len(state.clicks) == 2
            state.frame = ready
        else:
            assert 1060 < point[0] < 1625 and 177 < point[1] < 397

    state = drive(monkeypatch, world, current, click)
    assert world.war._play_step(current) is ready
    assert len(state.clicks) == 2


def test_svarog_modification_locates_four_prices_from_coin_icons_when_ocr_misses_the_columns(monkeypatch):
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    for x in (687, 984, 1281, 1578):
        draw.ellipse((x - 14, 363, x + 14, 390), fill=(224, 173, 70))
    current = Frame(image, svarog_modification(read_controls=False).labels)
    prices = {714: "0", 1014: "2", 1310: "0", 1609: "0"}

    def read_price(area, *, recognition_only):
        x1, y1, x2, y2 = area
        assert recognition_only and y1 <= 375 < y2
        return next((price for x, price in prices.items() if x1 <= x < x2), None)

    monkeypatch.setattr(current, "read_local", read_price)
    assert current.page is Page.SVAROG_MODIFICATION
    assert [(card.point[0], price) for card, price in current.svarog_offers] == [
        (600, 0), (897, 2), (1194, 0), (1491, 0),
    ]


def test_svarog_modification_uses_the_confirmed_layout_when_card_and_button_text_are_unreadable(monkeypatch, world):
    current = svarog_modification(read_controls=False)
    monkeypatch.setattr(current, "read_local", lambda *_, **__: None)
    ready = page(Page.BOARD, stage="2-5")
    routes = {(1444, 285): current, (1492, 585): ready}
    state = drive(monkeypatch, world, current, lambda s, point: setattr(s, "frame", routes[point]))

    assert world.war._play_step(current) is ready
    assert state.clicks == [(Page.SVAROG_MODIFICATION, point) for point in routes]


def test_svarog_modification_replans_if_the_clicked_card_is_later_found_to_cost_gold(monkeypatch, world):
    unclear = svarog_modification(read_controls=False)
    monkeypatch.setattr(unclear, "read_local", lambda *_, **__: None)
    prices = svarog_modification(costs=(0, 2, 2))
    ready = page(Page.BOARD)
    routes = {(unclear, (1444, 285)): prices, (prices, (650, 285)): prices, (prices, (1492, 585)): ready}
    state = drive(monkeypatch, world, unclear, lambda s, point: setattr(s, "frame", routes[s.frame, point]))

    assert world.war._play_step(unclear) is ready
    assert state.clicks == [(frame.page, point) for frame, point in routes]


def test_svarog_takeover_never_confirms_an_old_paid_selection_after_a_lost_free_card_tap(monkeypatch, world):
    catalogue = svarog_modification("2-5", costs=(0, 2, 1))

    def selected(x):
        image = CANVAS.copy()
        draw = ImageDraw.Draw(image)
        draw.line((x - 95, 396, x + 95, 396), fill="white", width=3)
        draw.rectangle((1301, 556, 1684, 614), fill="white")
        return Frame(image, catalogue.labels)

    paid, free = selected(1046), selected(650)
    result = Frame(CANVAS, labels(("对局胜利", 960, 233), ("返回货币战争", 960, 899)))
    lobby = home()
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    monkeypatch.setattr(world.war, "_notify", Mock())
    routes = {(free, (1492, 585)): result, (result, (960, 899)): lobby}

    def click(state, point):
        if state.frame is paid:
            assert point == (650, 285)
            if len(state.clicks) == 2:
                state.frame = free
            return True
        state.frame = routes[state.frame, point]
        return True

    state = drive(monkeypatch, world, paid, click)

    assert world.war.start(resume=True) is True
    assert state.frame is lobby
    assert state.clicks == [
        (Page.SVAROG_MODIFICATION, (650, 285)),
        (Page.SVAROG_MODIFICATION, (650, 285)),
        (Page.SVAROG_MODIFICATION, (1492, 585)),
        (Page.MATCH_RESULT, (960, 899)),
    ]


@pytest.mark.parametrize("fault", ("input", "prices", "stage"))
def test_svarog_modification_recovers_from_local_faults_in_the_same_run(monkeypatch, world, fault):
    current = svarog_modification("3-4")
    alternate = svarog_modification("3-3") if fault == "stage" else svarog_modification("3-4", costs=(1, 2, 3))
    result = Frame(CANVAS, labels(("对局胜利", 960, 233), ("返回货币战争", 960, 899)))
    lobby = home()
    recovered = False
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    monkeypatch.setattr(world.war, "_notify", Mock())
    monkeypatch.setattr(task, "TASK_SECONDS", 12 if fault == "stage" else 60)

    def capture(state):
        if fault == "stage" and state.frame in (current, alternate):
            state.frame = alternate if state.frame is current else current
        if fault == "prices" and state.frame is alternate and world.now[0] >= 9:
            state.frame = current

    def click(state, point):
        nonlocal recovered
        if state.frame is result:
            assert point == (960, 899)
            state.frame = lobby
        elif fault == "input" and world.now[0] < 6:
            return False
        elif point == (1492, 585):
            assert recovered
            state.frame = result
        else:
            recovered = True

    state = drive(monkeypatch, world, alternate if fault == "prices" else current, click, capture)

    assert world.war.start(resume=True) is True
    assert recovered and state.frame is lobby
    assert state.keys == []
    task.save_error_screenshot.assert_not_called()


@pytest.mark.parametrize("outcome", ("unavailable", "stopped", "timed_out"))
def test_svarog_modification_has_a_bounded_end_and_checks_for_stop_before_confirm(monkeypatch, world, outcome):
    current = svarog_modification()
    state = drive(monkeypatch, world, current)

    def checkpoint():
        if outcome == "stopped" and state.clicks:
            raise RunStopRequested

    task.pause_ctl.checkpoint.side_effect = checkpoint
    if outcome == "stopped":
        with pytest.raises(RunStopRequested):
            world.war._play_step(current)
        assert len(state.clicks) == 1 and state.clicks[0][1] != (1492, 585)
    elif outcome == "timed_out":
        world.war.deadline = 10
        with pytest.raises(task.CurrencyWarsBudgetExceeded, match="总时限"):
            world.war._play_step(current)
        assert len(state.clicks) == 6
    else:
        with pytest.raises(task.CurrencyWarsUnavailable, match="已保留当前现场"):
            world.war._play_step(current)
        assert len(state.clicks) == 12
    assert state.frame is current


@pytest.mark.parametrize("return_page", (Page.BOARD, Page.DETAIL))
def test_dreamscape_dance_confirms_two_actual_selections_before_returning(monkeypatch, world, return_page):
    common = labels(("备战阶段", 287, 70), ("1-2", 287, 106), ("梦境交织", 1044, 77),
                    ("选择2个角色进行共舞，为其增加战斗内连携效果", 1044, 136),
                    ("黑天鹅", 928, 357), ("花火", 1165, 357),
                    ("详情", 938, 412), ("详情", 1176, 412), ("确认选择", 1487, 576))
    bright = CANVAS.copy()
    ImageDraw.Draw(bright).rectangle((1310, 550, 1670, 601), fill=(235, 235, 235))
    open_ = Frame(CANVAS, common)
    first = Frame(CANVAS, common + labels(("已选择", 1118, 192)))
    both = Frame(bright, common + labels(("已选择", 1118, 192), ("已选择", 879, 192)))
    ready = page(return_page, stage="1-2")
    world.war.lineup = registry.load_strategy(registry.HIGH_ANAXA).LINEUP
    state = drive(monkeypatch, world, open_, lambda s, point: setattr(
        s, "frame", {(1165, 357): first, (928, 357): both, (1487, 576): ready}[point]))
    assert open_.page == Page.DANCE
    assert first.employee_event_selected == {"花火"}
    assert first.employee_event_confirm() is None
    assert world.war._play_step(open_) is ready
    assert state.clicks == [(Page.DANCE, p) for p in ((1165, 357), (928, 357), (1487, 576))]


def test_dreamscape_dance_pairs_anaxa_with_sparkle_first(monkeypatch, world):
    """攻略：梦境交织指定那刻夏与花火共舞，先于阵容一般顺序里排在前面的白露。"""
    common = labels(("备战阶段", 287, 70), ("1-2", 287, 106), ("梦境交织", 1044, 77),
                    ("选择2个角色进行共舞，为其增加战斗内连携效果", 1044, 136),
                    ("白露", 690, 357), ("那刻夏", 928, 357), ("花火", 1165, 357),
                    ("详情", 700, 412), ("详情", 938, 412), ("详情", 1176, 412), ("确认选择", 1487, 576))
    bright = CANVAS.copy()
    ImageDraw.Draw(bright).rectangle((1310, 550, 1670, 601), fill=(235, 235, 235))
    open_ = Frame(CANVAS, common)
    first = Frame(CANVAS, common + labels(("已选择", 879, 192)))
    both = Frame(bright, common + labels(("已选择", 879, 192), ("已选择", 1118, 192)))
    ready = page(Page.BOARD, stage="1-2")
    world.war.lineup = registry.load_strategy(registry.HIGH_ANAXA).LINEUP
    state = drive(monkeypatch, world, open_, lambda s, point: setattr(
        s, "frame", {(928, 357): first, (1165, 357): both, (1487, 576): ready}[point]))
    assert world.war._play_step(open_) is ready
    assert state.clicks == [(Page.DANCE, p) for p in ((928, 357), (1165, 357), (1487, 576))]



@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
@pytest.mark.parametrize("entry", ("single", "loop", "takeover", "daily"))
@pytest.mark.parametrize("ocr_seconds", (0.2, 2.25))
def test_dreamscape_dance_ignores_bright_employee_tab_behind_confirmation(monkeypatch, world, entry, ocr_seconds):
    stage = "2-3"
    confirm, settlement = (1487, 576), (960, 899)
    left, right = (928, 358), (1166, 359)
    common = labels(("备战阶段", 316, 70), (stage, 316, 106), ("梦境交织", 1045, 77),
                    ("选择2个角色进行共舞，为其增加战斗内连携效果", 1045, 136),
                    ("大丽花", *left), ("黑天鹅", *right), ("详情", 936, 412), ("详情", 1174, 412))
    overlaid = CANVAS.copy()
    ImageDraw.Draw(overlaid).rectangle((1404, 569, 1629, 602), fill=(205, 205, 205))
    waiting = labels(("请选择2名共舞的角色", 1492, 521), ("确订", 1460, 577), ("角色赋能", 1516, 585))
    before = Frame(overlaid, common + waiting)
    first_badge = labels(("已选择", 878, 192))
    first = Frame(overlaid, common + waiting + first_badge)
    enabled = CANVAS.copy()
    ImageDraw.Draw(enabled).rectangle((1310, 550, 1670, 601), fill=(235, 235, 235))
    both = Frame(enabled, common + first_badge + labels(("已选择", 1118, 192)))
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", *settlement))
    lobby, modes = home(), mode(("进入超频博弈", 1638, 960))
    rank_page = page(Page.RANK, ("开始对局", 1680, 965), rank_mode="overclock", enemy_rank=1, lowest_rank=True)
    routes = {(lobby, (1600, 972)): modes, (modes, (1638, 960)): rank_page, (rank_page, (1680, 965)): before,
              (before, left): first, (first, right): both, (both, confirm): won, (won, settlement): lobby}
    world.cfg.currencywars_type = "overclock"
    world.cfg.currencywars_rank_difficulty = "lowest"
    world.cfg.currencywars_strategy = "default"
    world.cfg.currencywars_time_limit = 1
    state = SimpleNamespace(frame=before if entry == "takeover" else lobby, clicks=[])

    def capture():
        if state.frame.page == Page.DANCE:
            world.now[0] += ocr_seconds
        return state.frame

    def click(point, *, press_duration):
        state.clicks.append((state.frame.page, point))
        state.frame = routes[state.frame, point]
        return True

    monkeypatch.setattr(world.war, "_capture", capture)
    world.auto.click_element_with_pos.side_effect = click
    monkeypatch.setattr(world.war, "get_reward", lambda f: (
        f, (18000 if world.war.result else 15000, 18000), False))
    assert before.page is Page.DANCE

    if entry == "daily":
        from tasks.daily import daily

        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        assert daily.Daily._run_currency_wars()
    else:
        assert world.war.start(resume=entry == "takeover", loop=entry == "loop")

    assert state.clicks[-4:] == [(Page.DANCE, left), (Page.DANCE, right), (Page.DANCE, confirm),
                                 (Page.MATCH_RESULT, settlement)]
    world.auto.press_key.assert_not_called()
    assert state.frame is lobby and world.war.result is True


def test_dreamscape_dance_uses_card_locations_when_names_and_badges_are_unreadable(monkeypatch, world):
    common = labels(("备战阶段", 287, 70), ("1-2", 287, 106), ("梦境交织", 1044, 77),
                    ("选择2个角色进行共舞", 1044, 136),
                    ("详情", 938, 412), ("详情", 1176, 412), ("确认选择", 1487, 576))
    bright = CANVAS.copy()
    ImageDraw.Draw(bright).rectangle((1310, 550, 1670, 601), fill=(235, 235, 235))
    initial = Frame(CANVAS, common)
    confirmed = Frame(bright, common)
    ready = page(Page.BOARD, stage="1-2")
    routes = {(938, 355): initial, (1176, 355): confirmed, (1487, 576): ready}
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", routes[p]))

    assert world.war._play_step(initial) is ready
    assert state.clicks == [(Page.DANCE, point) for point in routes]


@pytest.mark.parametrize("details", ((938,), ()), ids=("one-missing", "both-missing"))
def test_dreamscape_dance_uses_distinct_names_when_details_are_unreadable(monkeypatch, world, details):
    common = labels(("备战阶段", 287, 70), ("1-2", 287, 106), ("梦境交织", 1044, 77),
                    ("选择2个角色进行共舞", 1044, 136), ("黑天鹅", 928, 357), ("花火", 1165, 357),
                    *(("详情", x, 412) for x in details))
    confirm = (1487, 576)
    confirm_text = labels(("确认选择", *confirm))
    first_badge = labels(("已选择", 1118, 192))
    image = CANVAS.copy()
    ImageDraw.Draw(image).rectangle((1310, 550, 1670, 601), fill=(235, 235, 235))
    initial = Frame(CANVAS, common + confirm_text)
    first = Frame(CANVAS, common + confirm_text + first_badge)
    both = Frame(image, common + first_badge + labels(("已选择", 879, 192)))
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    state = SimpleNamespace(frame=initial, clicks=[])
    routes = {(1165, 357): first, (928, 357): both, confirm: won, (960, 899): home()}

    def click(point, *, press_duration):
        state.clicks.append(point)
        state.frame = routes[point]
        return True

    monkeypatch.setattr(world.war, "_capture", lambda: state.frame)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    monkeypatch.setattr(world.war, "_notify", Mock())
    monkeypatch.setattr(task, "TASK_SECONDS", 22)
    world.auto.click_element_with_pos.side_effect = click

    assert world.war.start(resume=True) is True
    assert state.clicks == list(routes)


def test_dreamscape_dance_does_not_treat_duplicate_labels_as_two_card_slots(monkeypatch, world):
    initial = Frame(CANVAS, labels(
        ("备战阶段", 287, 70), ("1-2", 287, 106), ("梦境交织", 1044, 77), ("选择2个角色进行共舞", 1044, 136),
        ("黑天鹅", 928, 357), ("天鹅", 962, 359), ("详情", 938, 412), ("详情", 944, 413), ("确认选择", 1487, 576),
    ))
    monkeypatch.setattr(world.war, "_capture", lambda: initial)
    monkeypatch.setattr(world.war, "_notify", Mock())
    monkeypatch.setattr(task, "TASK_SECONDS", 22)

    with pytest.raises(task.CurrencyWarsUnavailable, match="未确认两个共舞候选卡位"):
        world.war.start(resume=True)
    world.auto.click_element_with_pos.assert_not_called()


@pytest.mark.parametrize("receipt", ("complete", "missing_badge", "disabled_button"))
def test_dreamscape_dance_rechecks_selection_and_button_when_confirm_text_is_unreadable(monkeypatch, world, receipt):
    common = labels(("备战阶段", 287, 70), ("1-2", 287, 106), ("梦境交织", 1044, 77),
                    ("选择2个角色进行共舞", 1044, 136), ("黑天鹅", 928, 357), ("花火", 1165, 357),
                    ("详情", 938, 412), ("详情", 1176, 412))
    confirm = (1487, 576)
    confirm_text = labels(("确认选择", *confirm))
    first_badge = labels(("已选择", 1118, 192))
    second_badge = labels(("已选择", 879, 192))
    image = CANVAS.copy()
    if receipt != "disabled_button":
        ImageDraw.Draw(image).rectangle((1310, 550, 1670, 601), fill=(235, 235, 235))
    initial = Frame(CANVAS, common + confirm_text)
    first = Frame(CANVAS, common + confirm_text + first_badge)
    picked = Frame(image, common + first_badge + (second_badge if receipt != "missing_badge" else ()))
    ambiguous = Frame(image, common + first_badge)
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    routes = {(1165, 357): first, (928, 357): picked, confirm: won, (960, 899): home()}
    state = SimpleNamespace(frame=initial, clicks=[])
    picked_reads = 0

    def capture():
        nonlocal picked_reads
        if receipt == "complete" and state.frame is picked:
            picked_reads += 1
            if picked_reads == 2:
                return ambiguous
        return state.frame

    def click(point, *, press_duration):
        if point == confirm:
            assert picked_reads >= 4
        state.clicks.append(point)
        state.frame = routes[point]
        return True

    monkeypatch.setattr(world.war, "_capture", capture)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    monkeypatch.setattr(world.war, "_notify", Mock())
    monkeypatch.setattr(task, "TASK_SECONDS", 22)
    world.auto.click_element_with_pos.side_effect = click

    assert picked.page == Page.DANCE
    if receipt == "complete":
        assert world.war.start(resume=True) is True
        assert state.clicks == list(routes)
    else:
        with pytest.raises(task.CurrencyWarsUnavailable, match="未确认两个共舞卡位已选中及按钮可用"):
            world.war.start(resume=True)
        assert state.clicks == [(1165, 357), (928, 357)]


def replay_dreamscape_dance(monkeypatch, world, initial, on_click, *, before_capture=None, ocr_seconds=0.2,
                            refuse_input=False):
    state = SimpleNamespace(frame=initial, pending=[], clicks=[])
    world.cfg.currencywars_time_limit = 1
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    monkeypatch.setattr(world.war, "_notify", Mock())
    world.auto.input_handler.reports_dispatch = True

    def screenshot():
        world.now[0] += 0.05
        if before_capture is not None and before_capture(state) is False:
            return False
        state.capture = state.pending.pop(0) if state.pending else state.frame
        world.auto.screenshot = state.capture.image
        return True

    def ocr(*, raise_on_error):
        world.now[0] += ocr_seconds if state.capture.page == Page.DANCE else 0.2
        world.auto.ocr_result = [([label.point], (label.text, label.confidence)) for label in state.capture.labels]

    def click(point, *, press_duration):
        if refuse_input or not begin_input_dispatch(world.now[0]):
            return False
        state.clicks.append(point)
        on_click(state, point)
        return True

    world.auto.take_screenshot.side_effect = screenshot
    world.auto.perform_ocr.side_effect = ocr
    world.auto.click_element_with_pos.side_effect = click
    return state


DANCE_CARD_POINTS = ((690, 357), (928, 357), (1166, 358))
DANCE_CONFIRM_POINT = (1492, 576)


def dance_dialog(*chosen, enabled=False, stage="1-3", cards=True):
    common = labels(("备战阶段", 316, 70), (stage, 316, 106), ("梦境交织", 1045, 77),
                    ("选择2个角色进行共舞，为其增加战斗内连携效果", 1045, 136),
                    ("确认选择", *DANCE_CONFIRM_POINT), ("出战", 1790, 751))
    if cards:
        common += labels(*((name, *point) for name, point in zip(("白露", "那刻夏", "花火"), DANCE_CARD_POINTS)),
                         *(("详情", x + 9, 412) for x, _ in DANCE_CARD_POINTS))
    common += labels(*(("已选择", point[0] - 48, 194) for point in chosen))
    image = CANVAS.copy()
    if enabled:
        ImageDraw.Draw(image).rectangle((1310, 550, 1670, 601), fill=(235, 235, 235))
    elif len(chosen) < 2:
        common += labels(("请选择2名共舞的角色", 1492, 521))
    return Frame(image, common)


@pytest.mark.parametrize("entry", ("late_receipts", "takeover_one", "takeover_two"))
def test_dreamscape_dance_replays_three_candidates_and_preserves_current_selections(monkeypatch, world, entry):
    bailu, anaxa, sparkle = DANCE_CARD_POINTS
    initial = dance_dialog()
    already_one = dance_dialog(bailu)
    picked_anaxa = dance_dialog(anaxa)
    both = dance_dialog(anaxa, bailu if entry == "takeover_one" else sparkle, enabled=True)
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    # 淡出时只读到了共舞标题和确认字样，仍需要等待真实后续页面。
    fading = Frame(both.image, tuple(label for label in both.labels if label.text in ("梦境交织", "确认选择")))

    def click(state, point):
        if point == anaxa:
            state.frame = both if state.frame is already_one else picked_anaxa
            if entry == "late_receipts":
                state.pending[:] = [initial, initial]
        elif point == sparkle:
            state.frame = both
        elif point == DANCE_CONFIRM_POINT:
            state.pending[:] = [fading]
            state.frame = won
        else:
            assert point == (960, 899)
            state.frame = Frame(CANVAS, home().labels + labels(("入画奇航", 160, 110)))

    start = {"late_receipts": initial, "takeover_one": already_one, "takeover_two": both}[entry]
    state = replay_dreamscape_dance(monkeypatch, world, start, click, ocr_seconds=2.25)
    chosen = {"late_receipts": [anaxa, sparkle], "takeover_one": [anaxa], "takeover_two": []}[entry]
    assert world.war.start(resume=True)
    assert state.clicks == [*chosen, DANCE_CONFIRM_POINT, (960, 899)]
    world.auto.press_key.assert_not_called()


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
@pytest.mark.parametrize("entry", ("single", "loop", "takeover", "full_run"))
@pytest.mark.parametrize("ocr_seconds", (0.2, 2.25))
@pytest.mark.parametrize("missed_card", (1, 2))
def test_dreamscape_dance_recovers_a_card_click_that_did_not_select(monkeypatch, world, entry, ocr_seconds,
                                                                 missed_card):
    _, left, right = DANCE_CARD_POINTS
    confirm, settlement = DANCE_CONFIRM_POINT, (960, 899)

    def dialog(*chosen):
        frame = dance_dialog(*chosen, enabled=len(chosen) == 2)
        # 与 #1504 的双卡布局一致，仍经由真实的页面、卡位和选中标记识别。
        return Frame(frame.image, tuple(label for label in frame.labels
                                       if label.text != "白露" and label.point != (699, 412)))

    initial = dialog()
    lobby = Frame(CANVAS, home().labels + labels(("入画奇航", 160, 110)))
    modes = Frame(CANVAS, mode(("进入超频博弈", 1638, 960)).labels + labels(("入画奇航", 160, 110)))
    ranks = Frame(CANVAS, labels(("入画奇航", 160, 110), ("超频博弈", 154, 884), ("1", 545, 963),
                                 ("开始对局", 1680, 965)))
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", *settlement))
    chosen, missed = set(), False
    world.cfg.currencywars_type = "overclock"
    world.cfg.currencywars_rank_difficulty = "current"
    world.cfg.currencywars_strategy = "default"
    monkeypatch.setattr(task.screen, "change_to", Mock(side_effect=AssertionError("离线模拟不应导航真实游戏")))

    def click(state, point):
        nonlocal missed
        if point in (left, right):
            # 所有选卡都必须仍未选中，重复点击已选卡会取消选择。
            assert point not in chosen
            if point == (left, right)[missed_card - 1] and not missed:
                missed = True
                return
            chosen.add(point)
            state.frame = dialog(*chosen)
        elif point == confirm:
            assert chosen == {left, right}
            state.frame = won
        elif point == settlement:
            state.frame = lobby
        else:
            state.frame = {(1600, 972): modes, (1638, 960): ranks, (1680, 965): initial}[point]
            if state.frame is initial:
                chosen.clear()
                missed = False

    state = replay_dreamscape_dance(monkeypatch, world, initial if entry == "takeover" else lobby, click,
                                    ocr_seconds=ocr_seconds)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (
        f, (18000 if world.war.result else 15000, 18000), False))
    if entry == "full_run":
        from tasks.daily import daily

        world.cfg.currencywars_enable = True
        monkeypatch.setattr(daily, "cfg", world.cfg)
        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        monkeypatch.setattr(daily.Date, "is_next_mon_x_am", lambda *args: True)
        assert daily.Daily.start(only="weekly_currencywars")
    else:
        for _ in range(2 if entry == "loop" else 1):
            assert world.war.start(resume=entry == "takeover", loop=entry == "loop")

    selected = [left, left, right] if missed_card == 1 else [left, right, right]
    rounds = 2 if entry == "loop" else 1
    assert [point for point in state.clicks if point in (left, right, confirm)] == [*selected, confirm] * rounds
    assert state.frame is lobby and world.war.result is True
    world.auto.press_key.assert_not_called()


@pytest.mark.parametrize("fault", ("late_receipt", "ocr", "screenshot", "input_receipt", "marker_changed", "candidate_shift",
                                   "transition", "stop_on_retry", "task_limit_on_retry", "popup_limit_on_retry"))
def test_dreamscape_dance_rechecks_receipts_and_limits_before_retrying(monkeypatch, world, fault):
    _, anaxa, sparkle = DANCE_CARD_POINTS
    initial = dance_dialog()
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    chosen = set()
    interrupted = False
    shifted = False

    def capture(state):
        nonlocal interrupted
        if fault == "screenshot" and state.clicks and not interrupted:
            interrupted = True
            return False

    def click(state, point):
        nonlocal shifted
        point = anaxa if point == (anaxa[0] + 9, 355) else point
        if point in (anaxa, sparkle):
            assert point not in chosen
            if fault.endswith("on_retry"):
                return  # 输入已派发，但游戏未选中，随后会走到实际重试输入层。
            if fault == "candidate_shift" and not shifted:
                shifted = True
                state.frame = Frame(initial.image, tuple(label for label in initial.labels if label.text != "那刻夏"))
                return
            chosen.add(point)
            state.frame = dance_dialog(*chosen, enabled=len(chosen) == 2)
            if point == anaxa:
                if fault == "late_receipt":
                    state.pending[:] = [initial] * 3
                elif fault == "marker_changed":
                    # 已选标记暂时不满足 OCR/黄色阈值，变化的标记图像仍须阻止重选。
                    image = initial.image.copy()
                    ImageDraw.Draw(image).rectangle((anaxa[0] - 75, 184, anaxa[0] - 29, 207), fill=(150, 120, 180))
                    state.frame = Frame(image, initial.labels)
                elif fault == "input_receipt":
                    raise RuntimeError("输入回执短暂丢失")
        elif point == DANCE_CONFIRM_POINT:
            state.frame = won
            if fault == "transition":
                state.pending[:] = [page(Page.UNKNOWN)] * 2
        else:
            assert point == (960, 899)
            state.frame = Frame(CANVAS, home().labels + labels(("入画奇航", 160, 110)))

    state = replay_dreamscape_dance(monkeypatch, world, initial, click, before_capture=capture)
    if fault == "ocr":
        original_ocr = world.auto.perform_ocr.side_effect

        def ocr(**kwargs):
            nonlocal interrupted
            if state.clicks and not interrupted:
                interrupted = True
                raise RuntimeError("OCR 短暂失败")
            original_ocr(**kwargs)

        world.auto.perform_ocr.side_effect = ocr

    if fault.endswith("on_retry"):
        original_mapping = world.auto.find_element.side_effect

        def map_before_retry(*args, **kwargs):
            point = original_mapping(*args, **kwargs)
            if state.clicks:
                if fault == "stop_on_retry":
                    task.pause_ctl.checkpoint.side_effect = RunStopRequested
                elif fault == "task_limit_on_retry":
                    world.now[0] = world.war.deadline
                else:
                    world.now[0] += task.DANCE_SECONDS
            return point

        world.auto.find_element.side_effect = map_before_retry
        error = {"stop_on_retry": RunStopRequested, "task_limit_on_retry": task.CurrencyWarsBudgetExceeded,
                 "popup_limit_on_retry": task.CurrencyWarsUnavailable}[fault]
        with pytest.raises(error):
            world.war.start(resume=True)
        assert state.clicks == [anaxa]
    else:
        assert world.war.start(resume=True)
        expected = [anaxa, (anaxa[0] + 9, 355), sparkle] if fault == "candidate_shift" else [anaxa, sparkle]
        assert state.clicks == [*expected, DANCE_CONFIRM_POINT, (960, 899)]
    world.auto.press_key.assert_not_called()


@pytest.mark.parametrize(("fault", "diagnosis"), (
    ("no_candidates", "未确认两个共舞候选卡位"),
    ("wrong_stage", "选卡未派发"),
    ("slow_frame", "选卡未派发"),
    ("input_refused", "选卡未派发"),
    ("missing_receipt", "点选已派发但未确认选中"),
    ("gray_confirm", "确认键持续不可用"),
    ("confirm_refused", "确认输入未派发"),
    ("stuck_confirm", "确认已派发但未转场"),
    ("popup_limit", "点选已派发但未确认选中"),
    ("no_capture", "点选期间画面持续不可用"),
    ("task_limit", "货币战争已到达任务总时限"),
    ("stop", None),
))
def test_dreamscape_dance_reports_the_blocked_phase_and_sends_no_background_input(monkeypatch, world, fault, diagnosis):
    _, anaxa, sparkle = DANCE_CARD_POINTS
    confirm = DANCE_CONFIRM_POINT
    first = dance_dialog(anaxa)
    both = dance_dialog(anaxa, sparkle)
    selected = dance_dialog(anaxa, sparkle, enabled=True)
    initial = dance_dialog(cards=fault != "no_candidates")
    if fault in ("confirm_refused", "stuck_confirm"):
        initial = selected
    if fault == "popup_limit":
        monkeypatch.setattr(task, "DANCE_SECONDS", 1)

    def capture(state):
        if world.auto.take_screenshot.call_count > 1:
            if fault == "wrong_stage":
                state.frame = dance_dialog(stage="1-4")
            if fault == "no_capture":
                return False

    def click(state, point):
        if fault == "gray_confirm":
            state.frame = first if point == anaxa else both
        elif fault in ("task_limit", "stop"):
            state.frame = first

    ocr_seconds = {"slow_frame": 10.1, "popup_limit": 0.55}.get(fault, 0.2)
    state = replay_dreamscape_dance(monkeypatch, world, initial, click, before_capture=capture, ocr_seconds=ocr_seconds,
                                    refuse_input=fault in ("input_refused", "confirm_refused"))
    if fault in ("task_limit", "stop"):
        map_point = world.auto.find_element.side_effect

        def interrupt_after_mapping(*args, **kwargs):
            point = map_point(*args, **kwargs)
            if state.clicks:
                if fault == "task_limit":
                    world.now[0] = world.war.deadline
                else:
                    task.pause_ctl.checkpoint.side_effect = RunStopRequested
            return point

        world.auto.find_element.side_effect = interrupt_after_mapping

    error = {"task_limit": task.CurrencyWarsBudgetExceeded, "stop": RunStopRequested}.get(fault, task.CurrencyWarsUnavailable)
    with pytest.raises(error, match=diagnosis) as failure:
        world.war.start(resume=True)
    expected = {"missing_receipt": [anaxa] * 3 + [sparkle] * 3,
                "gray_confirm": [anaxa, sparkle], "stuck_confirm": [confirm],
                "popup_limit": [anaxa], "task_limit": [anaxa], "stop": [anaxa]}.get(fault, [])
    assert state.clicks == expected
    if error == task.CurrencyWarsUnavailable:
        assert failure.value.preserve_game
        assert f"选卡派发 {len([point for point in expected if point != confirm])} 次" in str(failure.value)
        assert f"确认派发 {expected.count(confirm)} 次" in str(failure.value)
    world.auto.press_key.assert_not_called()


@pytest.mark.parametrize("read_card_names", (True, False))
def test_ranger_appointment_falls_back_to_a_card_and_confirms_without_badge(monkeypatch, world, read_card_names):
    common = labels(("备战阶段", 322, 69), ("3-5", 322, 107), ("巡海游侠", 1046, 77),
                    ("任命1名角色，使其成为巡海游侠", 1045, 134),
                    ("详情", 699, 411), ("详情", 937, 411))
    if read_card_names:
        common += labels(("灵砂", 690, 358), ("花火", 928, 358))
    before = Frame(CANVAS, common)
    assert before.page == Page.RANGER
    assert Frame(CANVAS, common[:3] + common[4:]).page != Page.RANGER
    after = page(Page.BOARD, stage="3-5")

    def click(state, point):
        if point == (1492, 598):
            state.frame = after

    world.war.lineup = registry.load_strategy(registry.HIGH_ANAXA).LINEUP
    state = drive(monkeypatch, world, before, click)
    assert world.war._play_step(before) is after
    assert state.clicks == [(Page.RANGER, (928, 358) if read_card_names else (699, 355)),
                            (Page.RANGER, (1492, 598))]


RAIL_HEADER = (("备战阶段", 284, 70), ("2-4", 283, 106), ("开拓商店", 1048, 76))
RAIL_CATALOG = (("累计消耗解锁", 1552, 333), ("0/500", 1552, 408),
                ("详情", 556, 442), ("详情", 806, 442), ("详情", 1056, 442), ("详情", 1306, 442))


@pytest.mark.parametrize("offer", ("全部刷新", "三月七"))
def test_rail_shop_confirms_free_launch_then_closes_the_paid_catalog(monkeypatch, world, offer):
    initial = Frame(CANVAS, labels(*RAIL_HEADER, ("详情", 1056, 442), ("星穹列车，跃迁！", 1011, 380),
                                   ("0", 1137, 380), ("0", 637, 109)))
    catalog = Frame(CANVAS, labels(*RAIL_HEADER, *RAIL_CATALOG, (offer, 493, 382), ("0", 637, 109)))
    ready = page(Page.BOARD, stage="2-4")
    state = drive(monkeypatch, world, initial, lambda s, point: setattr(
        s, "frame", catalog if point == (1011, 380) else ready))
    assert initial.page == Page.RAIL_SHOP
    assert world.war._rail_shop(initial) is ready
    assert state.clicks == [(Page.RAIL_SHOP, (1011, 380)), (Page.RAIL_SHOP, (12, 12))]


@pytest.mark.parametrize("remainder", (RAIL_CATALOG[:2] + RAIL_CATALOG[4:],
                                       RAIL_CATALOG[2:],
                                       RAIL_CATALOG + (("星穹列车，跃迁！", 1011, 380),)))
def test_rail_catalog_requires_multiple_columns_and_the_unlock_panel(remainder):
    frame = Frame(CANVAS, labels(*RAIL_HEADER, *remainder))
    assert frame.page == Page.RAIL_SHOP
    assert not frame.rail_catalog_ready()


@pytest.mark.parametrize("price", (0, 15))
def test_rail_launch_checks_the_local_title_and_free_price(monkeypatch, price):
    frame = Frame(CANVAS, labels(*RAIL_HEADER, ("详情", 1056, 442), ("星弯列车，跃迁！", 1012, 382),
                                 (str(price), 1137, 380)))
    monkeypatch.setattr(frame, "read_local", lambda area: "星穹列车，跃迁！" if area == ui.RAIL_LAUNCH else None)
    assert ui.point(frame.rail_launch()) == ((1012, 380) if price == 0 else None)


@pytest.mark.parametrize("missed", ("累计消耗解锁", "0/500"))
def test_rail_shop_uses_the_catalog_receipt_despite_missing_numbers_or_labels(monkeypatch, world, missed):
    initial = Frame(CANVAS, labels(*RAIL_HEADER, ("详情", 1056, 442), ("星穹列车，跃迁！", 1011, 380),
                                   ("0", 1137, 380)))
    catalog = Frame(CANVAS, labels(*RAIL_HEADER, *(entry for entry in RAIL_CATALOG if entry[0] != missed)))
    ready = page(Page.BOARD, stage=initial.stage)
    routes = {(initial, (1011, 380)): catalog, (catalog, (12, 12)): ready}
    state = drive(monkeypatch, world, initial, lambda s, point: setattr(s, "frame", routes[s.frame, point]))
    assert world.war._rail_shop(initial) is ready
    assert state.clicks == [(Page.RAIL_SHOP, (1011, 380)), (Page.RAIL_SHOP, (12, 12))]
    assert (initial.stage, "开拓商店") in world.war.deferred_operations


@pytest.mark.parametrize(("entry", "fault", "launches", "closes", "keys"), (
    ("single", "lost_launch", [(1011, 380), (1046, 260)], 1, []),
    ("loop", "late_catalog", [(1011, 380)], 1, []),
    ("takeover", "board", [(1011, 380)], 0, []),
    ("daily", "lost_close", [(1011, 380)], 2, []),
    ("takeover", "escape", [(1011, 380)], 2, ["esc", "esc"]),
))
def test_rail_shop_recovers_through_the_task_entry(monkeypatch, world, entry, fault, launches, closes, keys):
    free = Frame(CANVAS, labels(*RAIL_HEADER, ("详情", 1056, 442), ("星穹列车，跃迁！", 1011, 380),
                               ("0", 1137, 380), ("0", 637, 109)))
    unknown = Frame(CANVAS, labels(("2-4", 283, 106)))
    loading = Frame(CANVAS, labels(*RAIL_HEADER, ("详情", 1056, 442)))
    monkeypatch.setattr(loading, "read_local", lambda _area: None)
    catalog = Frame(CANVAS, labels(*RAIL_HEADER, *RAIL_CATALOG, ("0", 637, 109)))
    ready = page(Page.BOARD, stage=free.stage)
    exit_prompt = active_match_exit_dialog()
    result = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    lobby, modes = home(), mode(("进入超频博弈", 1638, 960))
    rank_page = page(Page.RANK, ("开始对局", 1680, 965), rank_mode="overclock", enemy_rank=1, lowest_rank=True)
    routes = {(lobby, (1600, 972)): modes, (modes, (1638, 960)): rank_page, (rank_page, (1680, 965)): free,
              (result, (960, 899)): lobby}
    state = SimpleNamespace(frame=free if entry == "takeover" else lobby, after=None, resume_at=None)
    world.cfg.currencywars_type = "overclock"
    world.cfg.currencywars_rank_difficulty = "lowest"
    world.cfg.currencywars_time_limit = 1
    launch_points, close_points, keys_sent = [], [], []

    def capture():
        if state.resume_at is not None and world.now[0] >= state.resume_at:
            state.frame, state.resume_at = state.after, None
        return state.frame

    def click(point, *, press_duration):
        if state.frame is free:
            launch_points.append(point)
            if fault == "lost_launch" and len(launch_points) == 1:
                state.frame, state.after, state.resume_at = unknown, free, world.now[0] + 1
                return False
            if fault == "late_catalog":
                state.frame, state.after, state.resume_at = loading, catalog, world.now[0] + 12
            else:
                state.frame = ready if fault == "board" else catalog
        elif state.frame is catalog:
            close_points.append(point)
            if fault != "escape" and (fault != "lost_close" or len(close_points) > 1):
                state.frame = ready
        else:
            state.frame = routes[state.frame, point]
        return True

    def press(key):
        keys_sent.append(key)
        assert fault == "escape"
        assert state.frame in (catalog, exit_prompt)
        state.frame = exit_prompt if state.frame is catalog else ready
        return True

    def prepare(frame):
        assert frame is ready
        state.frame = result
        return result

    monkeypatch.setattr(world.war, "_capture", capture)
    monkeypatch.setattr(world.war, "_prepare", prepare)
    monkeypatch.setattr(world.war, "_run_autonomous_prepare", prepare)
    monkeypatch.setattr(world.war, "_check_weekly_reward",
                        lambda f: (f, (18000 if world.war.result else 15000, 18000), False))
    world.auto.click_element_with_pos.side_effect = click
    world.auto.press_key.side_effect = press
    if entry == "daily":
        from tasks.daily import daily

        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        assert daily.Daily._run_currency_wars()
    else:
        assert world.war.start(resume=entry == "takeover", loop=entry == "loop")
    assert world.war.result is True and state.frame is lobby
    assert launch_points == launches and close_points == [(12, 12)] * closes and keys_sent == keys


@pytest.mark.parametrize(("fault", "error", "clicks", "keys"), (
    ("free", task.CurrencyWarsUnavailable, [(1011, 380), (1046, 260)], []),
    ("priced", task.CurrencyWarsUnavailable, [], []),
    ("catalog", task.CurrencyWarsUnavailable, [(12, 12), (12, 12)], ["esc"]),
    ("budget", task.CurrencyWarsBudgetExceeded, [(1011, 380)], []),
    ("stopped", RunStopRequested, [(1011, 380)], []),
))
def test_rail_shop_stops_within_the_operation_budget(monkeypatch, world, fault, error, clicks, keys):
    price = "15" if fault == "priced" else "0"
    free = Frame(CANVAS, labels(*RAIL_HEADER, ("详情", 1056, 442), ("星穹列车，跃迁！", 1011, 380),
                               (price, 1137, 380), ("0", 637, 109)))
    catalog = Frame(CANVAS, labels(*RAIL_HEADER, *RAIL_CATALOG))
    initial = catalog if fault == "catalog" else free
    world.cfg.currencywars_time_limit = 5
    monkeypatch.setattr(world.war, "_capture", lambda: initial)
    locate = world.auto.find_element.side_effect

    def locate_then_interrupt(*args, **kwargs):
        point = locate(*args, **kwargs)
        if point == (1046, 260):
            if fault == "budget":
                world.now[0] = world.war.deadline
            if fault == "stopped":
                task.pause_ctl.checkpoint.side_effect = RunStopRequested
        return point

    world.auto.find_element.side_effect = locate_then_interrupt
    with pytest.raises(error) as raised:
        world.war.start(resume=True)
    if error == task.CurrencyWarsUnavailable:
        assert "开拓商店" in str(raised.value) and raised.value.preserve_game
        assert world.now[0] < 45
    assert [call.args[0] for call in world.auto.click_element_with_pos.call_args_list] == clicks
    assert [call.args[0] for call in world.auto.press_key.call_args_list] == keys


@pytest.mark.parametrize("preselected", (False, True))
def test_garden_picks_its_preference_despite_a_preexisting_outline(monkeypatch, world, preselected):
    words = labels(("备战阶段", 282, 72), ("2-3", 281, 108), ("奇兽花园", 1047, 78),
                   ("选择奇美拉", 1046, 135), ("咕噜鱼儿", 499, 402), ("详情", 760, 456),
                   ("我方小队初始能量提升20。", 593, 352), ("急先锋", 896, 403),
                   ("我方全体行动提前100%", 1045, 305), ("详情", 1169, 456), ("看乐子", 1303, 403),
                   ("未完美通关时，获得3次免费刷新。", 1445, 352), ("详情", 1577, 456), ("确认选择", 1492, 599))
    initial = Frame(CANVAS, words)
    if preselected:
        initial.image = CANVAS.copy()
        ImageDraw.Draw(initial.image).rectangle((852, 182, 1240, 427), outline="white", width=3)
    after = page(Page.BOARD, stage="2-3")
    assert initial.page == Page.GARDEN
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", after) if p == (1492, 599) else None)
    assert world.war._play_step(initial) is after
    assert state.clicks == [(Page.GARDEN, (499, 402)), (Page.GARDEN, (1492, 599))]


@pytest.mark.parametrize("hovered", (0, 1))
def test_garden_hover_is_not_a_selection_and_uses_confirmed_backup(monkeypatch, world, hovered):
    stage = "1-2"
    first = ("看乐子", 488, 404)
    backup = ("胶糖卷", 1304, 403)
    third = ("车厘比斯", 908, 403)
    words = labels(("备战阶段", 323, 72), (stage, 323, 109), ("奇兽花园", 1047, 77),
                   ("选择奇美拉", 1046, 136), ("确认选择", 1492, 600), first, backup, third,
                   ("获得3次免费刷新。", 627, 352), ("我方小队前/后台强度提升20%。", 1434, 351),
                   ("失去队友并回复生命值。", 1035, 352),
                   ("详情", 761, 456), ("详情", 1169, 456), ("详情", 1577, 456))

    def card(index, *, ready):
        image = CANVAS.copy()
        draw = ImageDraw.Draw(image)
        for edge in ui.GARDEN_COLUMNS[index]:
            draw.line((edge, 182, edge, 426), fill="white", width=2)
        if ready:
            draw.rectangle((1420, 588, 1571, 612), fill="white")
        else:
            draw.rectangle((1313, 525, 1659, 565), fill=(201, 97, 82))
        return Frame(image, words if ready else words + labels(("请选择奇美拉", 1492, 546)))

    initial = card(hovered, ready=False)
    selected = card(2, ready=True)
    assert initial.page == selected.page == Page.GARDEN
    after = page(Page.BOARD, stage=stage)
    routes = {
        (initial, first[1:]): initial, (initial, (1492, 600)): initial,
        (initial, backup[1:]): selected, (selected, (1492, 600)): after,
    }
    state = drive(monkeypatch, world, initial, lambda st, pt: setattr(st, "frame", routes[st.frame, pt]))
    assert world.war._choose_board_effect(initial) is after
    assert state.clicks == [
        (Page.GARDEN, first[1:]), (Page.GARDEN, (1492, 600)),
        (Page.GARDEN, backup[1:]), (Page.GARDEN, (1492, 600)),
    ]


@pytest.mark.parametrize(("event", "header", "point"), (
    (Page.GARDEN, (("奇兽花园", 1047, 78), ("选择奇美拉", 1046, 135)), (638, 399)),
    (Page.HACK, (("我来当（？）策划", 1047, 78), ("请选择一个骇入效果", 1047, 135)), (790, 399)),
))
def test_board_single_choice_uses_card_and_confirm_positions_when_ocr_misses_them(
        monkeypatch, world, event, header, point):
    initial = Frame(CANVAS, labels(*header))
    board_after = page(Page.BOARD, stage="1-2")
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", board_after)
                  if p == (1492, 599) else None)
    assert initial.page == event
    assert world.war._choose_board_effect(initial) is board_after
    assert state.clicks == [(event, point), (event, (1492, 599))]


@pytest.mark.parametrize(("effects", "choice"), (
    (("我方小队生命增幅提升10%。", "我方小队幸运一击率提升10%。"), 1),
    (("我方后台格挡率提高12%。", "消耗10金币，我方小队幸运一击率提升10%。"), 0),
    (("失去5点小队生命值。", "随机移除一名角色。"), 0),
))
def test_board_effect_prefers_a_benefit_and_can_choose_when_all_cards_have_costs(monkeypatch, world, effects, choice):
    options = labels(("第一只奇美拉", 575, 402), ("第二只奇美拉", 1018, 402))
    stage = "1-4"
    cards = tuple(zip(options, effects))
    initial = page(Page.GARDEN, stage=stage, board_effect_cards=cards)
    after = page(Page.BOARD, stage=stage)
    confirm = (1492, 599)
    option = options[choice]
    routes = {(initial, option.point): initial, (initial, confirm): after}
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    assert world.war._choose_board_effect(initial) is after
    assert state.clicks == [(Page.GARDEN, option.point), (Page.GARDEN, confirm)]


@pytest.mark.parametrize("preselected", (None, 0, 1))
def test_hack_effect_selects_a_confirmed_benefit_with_partial_labels_or_preselection(monkeypatch, world, preselected):
    stage = "1-6"
    option = ("破解芯片LV.2", 1166, 392)
    other = ("炫酷墨镜LV.2", 655, 391)
    words = labels(("备战阶段", 324, 72), (stage, 320, 110), ("我来当（？）策划", 1047, 78),
                   ("请选择一个骇入效果", 1047, 135), ("确认选择", 1492, 599),
                   option, ("弱化节点，降低敌人属性。", 1290, 354), ("详情", 1452, 449))
    if preselected == 0:
        words += labels(other, ("提高敌人难度。", 747, 354), ("详情", 941, 450))

    def selected_card(index):
        image = CANVAS.copy()
        draw = ImageDraw.Draw(image)
        for edge in ui.HACK_COLUMNS[1 if index is None else index]:
            draw.line((edge, 253, edge, 413), fill="white", width=2)
        draw.rectangle((1420, 588, 1571, 610), fill="white")
        if index is None:
            draw.rectangle((1320, 529, 1655, 560), fill=(201, 97, 82))
        return Frame(image, words)

    initial = selected_card(preselected)
    selected = selected_card(1)
    after = page(Page.BOARD, stage=stage)
    assert initial.page == selected.page == Page.HACK
    routes = {(initial, option[1:]): selected, (selected, (1492, 599)): after,
              (initial, (1492, 599)): after}
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    assert world.war._play_step(initial) is after
    assert state.clicks == [(Page.HACK, option[1:]), (Page.HACK, (1492, 599))]


@pytest.mark.parametrize(("left_effect", "right_effect", "choice"), (
    ("帮助你获得更多银狼LV.999。", "提高隐藏分挡位，获得额外强化。", 0),
    ("敌方全体获得额外强化。", "获得额外强化。", 1),
))
def test_hack_accepts_more_employees_or_reinforcement_without_an_enemy_benefit(
        monkeypatch, world, left_effect, right_effect, choice):
    choices = labels(("左边工具", 674, 402), ("右边工具", 1180, 402))
    cards = tuple(zip(choices, (left_effect, right_effect)))
    initial = page(Page.HACK, stage="1-1", board_effect_cards=cards)
    option = choices[choice]
    confirm = (1492, 599)
    after = page(Page.BOARD, stage="1-1")
    routes = {(initial, option.point): initial, (initial, confirm): after}
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    assert world.war._choose_board_effect(initial) is after
    assert state.clicks == [(Page.HACK, option.point), (Page.HACK, confirm)]


def test_plane_reveal_can_follow_boss_and_partner_reveal():
    prelude = Frame(CANVAS, labels(("本场对局首领", 585, 201), ("本局奇遇", 1200, 627), ("下一步", 1400, 982)))
    planes = Frame(CANVAS, labels(("位面", 444, 345), ("位面", 960, 372), ("点击空白处继续", 959, 960)))
    assert prelude.page == planes.page == Page.REVEAL
    assert prelude.reveal_kind != planes.reveal_kind


def test_partner_reveal_recognizes_the_continue_prompt_with_its_first_glyph_occluded():
    prompt = ("击空白处继续", 969, 704)
    frame = Frame(CANVAS, labels(("备战阶段", 285, 70), ("2-1", 284, 108),
                                 ("本局奇遇", 793, 483), ("姬奇猫", 584, 610), prompt))
    assert frame.page == Page.REVEAL
    assert frame.reveal_kind == "奇遇说明"
    assert frame.reveal_button().point == prompt[1:]
    assert Frame(CANVAS, labels(prompt)).reveal_kind is None


@pytest.mark.parametrize(("stage", "title", "narrow", "wide", "expected", "calls"), (
    ("3-1", "本局奇遇", "少点击空白处继续", None, True, 1),
    ("3-1", "本局奇遇", "白", None, True, 1),
    ("3-1", "本局奇遇", "点击空", "点击空白处继续", True, 2),
    ("3-1", "本局奇遇", "点击空", "继续", False, 2),
    ("3-1", "其它提示", "白", None, False, 0),
    ("其它", "本局奇遇", "白", None, False, 0),
))
def test_partner_reveal_uses_local_white_character_with_stage_and_title(
        monkeypatch, stage, title, narrow, wide, expected, calls):
    frame = Frame(CANVAS, labels(("备战阶段", 469, 70), (stage, 465, 110),
                                 (title, 794, 484), ("周天鸽", 620, 608), ("白处继续", 997, 736)))
    monkeypatch.setattr(frame, "capacity", (7, 7))
    read = Mock(side_effect=(narrow, wide))
    monkeypatch.setattr(frame, "read_local", read)
    assert bool(frame.reveal_button()) is expected
    if expected:
        assert frame.page == Page.REVEAL
        assert frame.reveal_kind == "奇遇说明" and frame.reveal_button().text == "点击空白处继续"
    assert read.call_count == calls
    if calls == 1:
        read.assert_called_once_with(ui.PARTNER_REVEAL_CONTINUE, recognition_only=True)
    elif calls == 2:
        read.assert_called_with(ui.PARTNER_REVEAL_CONTINUE_WIDE, all_lines=True)


def test_partner_reveal_with_partial_prompt_clicks_and_confirms_transition(monkeypatch, world):
    frame = Frame(CANVAS, labels(("备战阶段", 469, 70), ("3-1", 465, 110),
                                 ("本局奇遇", 794, 484), ("白处继续", 997, 705)))
    monkeypatch.setattr(frame, "read_local", lambda *args, **kwargs: "白")
    after = page(Page.BOARD, stage="3-1")
    state = drive(monkeypatch, world, frame, lambda s, _: setattr(s, "frame", after))

    assert world.war._play_step(frame) is after
    assert state.clicks == [(Page.REVEAL, (962, 704))]


def test_priced_recruitment_requires_a_named_card_and_confirms_bench_change(monkeypatch, world):
    words = labels(("4费聘用书", 1024, 61), ("请选择1个", 1024, 99), ("3-1", 282, 105),
                   ("黄泉", 538, 382), ("希露瓦", 818, 382), ("风堇", 1344, 382))
    first = Frame(CANVAS, words)
    after = page(Page.BOARD, stage="3-1")
    monkeypatch.setattr(after, "slot_occupied", lambda point: point == (565, 912))
    state = drive(monkeypatch, world, first, lambda s, _: setattr(s, "frame", after))
    assert Frame(CANVAS, words[:1]).choice is None
    assert first.page == Page.CHOICE
    assert world.war._choose(first) is after
    assert state.clicks == [(Page.CHOICE, (1344, 382))]


@pytest.mark.parametrize(("left_effect", "preferred"), (
    ("我方小队速度增幅提高10%。", "打通上下游·金"),
    ("消耗5金币，使我方速度增幅提高10%。", "空仓"),
))
def test_investment_scores_speed_and_does_not_treat_consumables_as_a_charge(world, left_effect, preferred):
    frame = page(Page.CHOICE, ("打通上下游·金", 460, 490), (left_effect, 470, 535), ("空仓", 960, 490),
                 ("获得1件随机的简易装备。", 955, 535), ("备战席没有装备（消耗品除外）则获得2经验值。", 955, 567),
                 ("爆晶矿·金", 1460, 490), ("30%概率获得一个战利品晶矿。", 1464, 535),
                 choice="请选择投资策略")
    assert world.war._choice_option(frame).text == preferred


@pytest.mark.parametrize("right_effect, preferred", (
    ("获得进阶装备，并提升伤害。", "人才大礼包+"),
    ("消耗5金币，获得进阶装备。", "黄金大饭店星徽套组"),
))
def test_bubble_wolf_investment_reads_the_card_row_and_scores_both_gold_cards(world, right_effect, preferred):
    frame = Frame(CANVAS, labels(
        ("请选择投资策略", 960, 100), ("选择一个", 515, 248), ("两个都带走", 1184, 248),
        ("黄金大饭店星徽套组", 514, 570), ("获得1个黄金大饭店星徽", 500, 614),
        ("人才大礼包+", 1006, 570), ("获得2金币。", 1000, 614),
        ("前段发力", 1408, 570), (right_effect, 1401, 614),
    ))

    assert frame.page == Page.CHOICE
    assert frame.investment_titles() == ("黄金大饭店星徽套组", "人才大礼包+", "前段发力")
    option = world.war._choice_option(frame)
    assert option.text == preferred
    assert option.point[1] == 570


def test_bubble_wolf_refreshes_both_gold_cards_with_the_shared_button(monkeypatch, world):
    common = (("请选择投资策略", 960, 100), ("两个都带走", 1184, 248),
              ("彩卡", 514, 570), ("消耗金币", 514, 615), ("刷新次数0", 526, 841))
    before = Frame(CANVAS, labels(*common, ("金卡甲", 1006, 570), ("扣除金币", 1000, 614),
                                  ("金卡乙", 1408, 570), ("损失生命值", 1400, 614), ("刷新次数1", 1218, 841)))
    after = Frame(CANVAS, labels(*common, ("获得装备", 1006, 570), ("获得2件简易装备", 1000, 614),
                                 ("前段发力", 1408, 570), ("后台强度提高", 1400, 614), ("刷新次数0", 1218, 841)))
    state = drive(monkeypatch, world, before, lambda s, _: setattr(s, "frame", after))

    assert world.war._refresh_unusable_investments(before) is after
    assert state.clicks == [(Page.CHOICE, (1135, 841))]


@pytest.mark.parametrize(("title", "title_y", "effect_y", "marker_x", "preferred", "preferred_effect"), (
    ("投资环境", 393, 433, 1160, "连击概念股", "开局时获得连击角色和初始简易装备"),
    ("请选择投资策略", 490, 540, 1122, "全速推进", "速度增幅提高10%，并获得额外金币"),
))
@pytest.mark.parametrize(("catalog_effect", "picks_new"), (
    ("获得一个奇遇伙伴。", True),
    ("消耗5金币，获得一个奇遇伙伴。", False),
    ("只有3个备战席位置，获得3件简易装备。", False),
    ("交换你的小队生命值和金币。", False),
    (None, False),
))
def test_investment_catalog_priority_selects_only_readable_safe_cards(
        world, title, title_y, effect_y, marker_x, preferred, preferred_effect, catalog_effect, picks_new):
    badge = Image.open("assets/images/screen/currency_wars/new.png").convert("RGB")
    image = CANVAS.copy()
    image.paste(badge, (marker_x, 221))
    text = [(preferred, 460, title_y), (preferred_effect, 460, effect_y), ("新投资", 960, title_y)]
    if catalog_effect:
        text.append((catalog_effect, 960, effect_y))
    frame = Frame(image, labels(*text))
    frame.__dict__["choice"] = title

    assert frame.uncollected_investment_columns == {1}
    assert world.war._choice_option(frame).text == preferred
    world.cfg.currencywars_investment_priority = "catalog"
    assert world.war._choice_option(frame).text == ("新投资" if picks_new else preferred)


def test_investment_catalog_falls_back_to_strategy_without_a_badge(world):
    world.cfg.currencywars_investment_priority = "catalog"
    frame = page(Page.CHOICE, ("有备无患", 460, 490), ("获得1件简易装备。", 460, 540),
                 ("全速推进", 960, 490), ("速度增幅提高10%，并获得额外金币。", 960, 540),
                 choice="请选择投资策略")
    assert world.war._choice_option(frame).text == "全速推进"


@pytest.mark.parametrize("world", ["preset"], indirect=True)
@pytest.mark.parametrize("preset", (registry.DEFAULT_STRATEGY, registry.HIGH_ANAXA))
@pytest.mark.parametrize("paired", (False, True))
def test_uncollected_all_employee_promotion_is_not_selected(world, preset, paired):
    world.war.lineup = getattr(registry.load_strategy(preset), "LINEUP", None)
    effect = "场上的所有角色会永久升级成比自身高1费的随机角色，获得3个拆装扳手。"
    if paired:
        words = (("选择一个", 515, 248), ("两个都带走", 1184, 248),
                 ("特战资金", 514, 570), ("获得6金币。", 514, 610),
                 ("马上到账", 1005, 570), ("获得额外金币。", 1005, 610),
                 ("全员晋升", 1409, 570), (effect, 1409, 610))
        uncollected = {1, 2}
    else:
        words = (("全员晋升", 460, 490), (effect, 460, 540),
                 ("特战资金", 1460, 490), ("获得6金币。", 1460, 540))
        uncollected = {0}
    frame = page(Page.CHOICE, *words, choice="请选择投资策略", uncollected_investment_columns=uncollected)
    for priority in ("strategy", "catalog"):
        world.cfg.currencywars_investment_priority = priority
        assert world.war._choice_option(frame).text == "特战资金"


def test_investment_fallback_avoids_blacklisted_position_when_other_titles_are_unreadable(monkeypatch, world):
    title = "请选择投资策略"
    frame = page(Page.CHOICE, ("全员晋升", 960, 490), choice=title)
    selected = enable_investment_confirm(page(Page.CHOICE, ("全员晋升", 960, 490), choice=title))
    after = page(Page.BOARD)
    left, middle, right, confirm = (460, 490), (960, 490), (1460, 490), (960, 984)

    def click(state, point):
        if point == right:
            state.frame = selected
        elif point == confirm:
            assert state.frame is selected
            state.frame = after

    state = drive(monkeypatch, world, frame, click)
    assert world.war._choose(frame) is after
    assert [point for _, point in state.clicks] == [left] * 4 + [right, confirm]
    assert all(point != middle for _, point in state.clicks)


def unscored_investment(*, title="请选择投资策略", paired=False, blacklisted=0):
    names = ["未收录投资", "人才大礼包++", "采购专员•金"]
    effects = ["暂无评分。", "发放26金币的角色，一定有1名5费角色！",
               "每7次刷新，商店会刷出5张费用相同的角色。"]
    if blacklisted is not None:
        names[blacklisted] = "大扩招"
        effects[blacklisted] = "扣除你的金币，每损失4金币，获得一个随机4费角色。"
    xs = ui.PAIRED_INVESTMENT_CENTERS if paired else ui.INVESTMENT_CENTERS
    y = 570 if paired else 393 if title == "投资环境" else 490
    words = [(title, 960, 100)]
    if paired:
        words.extend((("选择一个", 515, 248), ("两个都带走", 1184, 248)))
    for x, name, effect in zip(xs, names, effects):
        words.extend(((name, x, y), (effect, x, y + 45)))
    return page(Page.CHOICE, *words, choice=title, stage="3-2")


@pytest.mark.parametrize(("title", "paired", "blacklisted", "column"), (
    ("请选择投资策略", False, 0, 1),
    ("投资策略", False, 1, 0),
    ("投资环境", False, None, 1),
    ("请选择投资策略", True, 2, 0),
    ("请选择投资策略", True, 0, 1),
))
@pytest.mark.parametrize("world", [registry.A820_ANAXA], indirect=True)
def test_a820_unscored_investment_uses_available_card_and_records_only_after_confirmation(
        monkeypatch, world, title, paired, blacklisted, column):
    world.war.configured_strategy = registry.A820_ANAXA
    world.war._set_strategy_for_mode("normal", confirmed=True)
    frame = unscored_investment(title=title, paired=paired, blacklisted=blacklisted)
    selected = enable_investment_confirm(unscored_investment(title=title, paired=paired, blacklisted=blacklisted))
    after = page(Page.BOARD, stage="3-2")
    point = frame.investment_card_point(column)
    confirm = frame.investment_confirm().point
    snapshot = world.war._autonomous_dialog_snapshot(frame)
    group = next(group for group in frame.investment_groups if column in group)
    assert world.war.autonomous_strategy.decide_dialog(snapshot).indices == group

    def click(state, target):
        assert not world.war.autonomous_strategy.investments
        if target == point:
            assert state.frame is frame
            state.frame = selected
        else:
            assert target == confirm and state.frame is selected
            state.frame = after

    state = drive(monkeypatch, world, frame, click)
    assert world.war._choose(frame) is after
    expected = {frame.investment_titles()[index] for index in group} if title != "投资环境" else set()
    assert world.war.autonomous_strategy.investments == expected
    assert state.clicks == [(Page.CHOICE, point), (Page.CHOICE, confirm)]
    assert not state.keys


@pytest.mark.parametrize("entry", ("single", "loop", "takeover", "full_run"))
@pytest.mark.parametrize("fault", (
    "stable", "screenshot", "ocr", "titles", "page", "late_selection", "late_confirmation", "lost_input",
    "disabled", "deadline", "stop", "unavailable",
))
@pytest.mark.parametrize("world", [registry.A820_ANAXA], indirect=True)
def test_a820_unscored_investment_recovers_through_task_entries(monkeypatch, world, entry, fault):
    world.cfg.currencywars_unfinished_match = "resume"
    world.cfg.currencywars_time_limit = 1
    lobby = home()
    saved = mode(("继续进度", 1692, 961), ("标准博弈", 670, 155))
    frame = unscored_investment()
    selected = enable_investment_confirm(unscored_investment())
    unreadable = page(Page.CHOICE, ("大扩招", 460, 490), choice=frame.choice, stage="3-2")
    result = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    routes = {(lobby, (1600, 972)): saved, (saved, (1692, 961)): frame, (result, (960, 899)): lobby}
    state = SimpleNamespace(frame=saved if entry == "takeover" else lobby, clicks=[], pending=None, failures=0,
                            reads=0, selections=0)

    def screenshot():
        if state.pending is not None and world.now[0] >= state.pending[0]:
            _, state.frame = state.pending
            state.pending = None
        if state.frame.page == Page.CHOICE:
            if fault == "unavailable":
                return False
            if fault == "screenshot" and not state.failures:
                state.failures += 1
                return False
        return True

    def ocr(**_):
        if state.frame.page == Page.CHOICE and fault == "ocr" and not state.failures:
            state.failures += 1
            raise RuntimeError("投资卡 OCR 短暂失败")

    def parse(*_, **kwargs):
        if state.frame.page == Page.CHOICE:
            state.reads += 1
            if (fault == "page" and state.reads == 1
                    or state.pending is not None and fault == "late_confirmation"):
                return page(Page.UNKNOWN)
            if fault == "titles" and state.reads <= 3:
                return unreadable
        return state.frame

    def locate(target, *_, **__):
        point = tuple(round(value * scale) for value, scale in zip(target[:2], (1920, 1080)))
        if state.frame is frame and point == (960, 490) and fault in ("deadline", "stop"):
            if fault == "deadline":
                world.now[0] = world.war.deadline
            else:
                task.pause_ctl.checkpoint.side_effect = RunStopRequested()
        return point

    def click(point, **_):
        current = state.frame
        state.clicks.append((current.page, point))
        if current.page != Page.CHOICE:
            state.frame = routes[current, point]
        elif point == (960, 490):
            state.selections += 1
            if fault == "disabled" or fault == "lost_input" and state.selections == 1:
                return False
            if fault == "late_selection":
                state.pending = world.now[0] + 1.2, selected
            else:
                state.frame = selected
        else:
            assert point == (960, 984) and current is selected
            assert not world.war.autonomous_strategy.investments
            if fault == "late_confirmation":
                state.pending = world.now[0] + 1.2, result
            else:
                state.frame = result
        return True

    world.auto.take_screenshot.side_effect = screenshot
    world.auto.perform_ocr.side_effect = ocr
    world.auto.find_element.side_effect = locate
    world.auto.click_element_with_pos.side_effect = click
    monkeypatch.setattr(Frame, "from_ocr", parse)
    monkeypatch.setattr(world.war, "_check_weekly_reward",
                        lambda f: (f, (100 if world.war.result is True else 0, 100), False))
    if entry == "full_run":
        from tasks.daily import daily
        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        run = daily.Daily._run_currency_wars
    else:
        run = lambda: world.war.start(resume=entry == "takeover", loop=entry == "loop")

    terminal = {"disabled": task.CurrencyWarsPageBlocked, "deadline": task.CurrencyWarsBudgetExceeded,
                "stop": RunStopRequested, "unavailable": task.CurrencyWarsUnavailable}
    if fault in terminal:
        with pytest.raises(terminal[fault]):
            run()
        assert world.war.result is None and not world.war.autonomous_strategy.investments
        assert state.selections == (3 if fault == "disabled" else 0)
        assert (Page.CHOICE, (960, 984)) not in state.clicks
    else:
        assert run() and world.war.result is True and state.frame is lobby
        assert world.war.autonomous_strategy.investments == {"人才大礼包++"}
        assert state.selections == (2 if fault == "lost_input" else 1)
        assert state.clicks[-2:] == [(Page.CHOICE, (960, 984)), (Page.MATCH_RESULT, (960, 899))]
    assert world.now[0] == 60 if fault == "deadline" else world.now[0] < 60
    assert world.war.deadline is None
    assert (Page.CHOICE, (460, 490)) not in state.clicks
    world.auto.press_key.assert_not_called()
    world.auto.drag_mouse.assert_not_called()


@pytest.mark.parametrize("world", [registry.A820_ANAXA], indirect=True)
def test_a820_unscored_investment_preserves_the_scene_when_every_group_is_blacklisted(monkeypatch, world):
    world.war.configured_strategy = registry.A820_ANAXA
    world.war._set_strategy_for_mode("normal", confirmed=True)
    frame = page(Page.CHOICE, *((name, x, 490) for name, x in zip(
        ("大扩招", "全员晋升", "奋斗协议"), ui.INVESTMENT_CENTERS)), choice="请选择投资策略")
    state = drive(monkeypatch, world, frame)

    with pytest.raises(task.CurrencyWarsPageBlocked, match="未确认可选投资或提交回执"):
        world.war._choose(frame)
    assert state.frame is frame and not state.clicks and not state.keys
    assert not world.war.autonomous_strategy.investments
    assert world.now[0] < 15


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
@pytest.mark.parametrize("configured", ("strategy", "catalog"))
@pytest.mark.parametrize("title,y", (("投资环境", 393), ("请选择投资策略", 490)))
def test_default_always_selects_uncollected_investment_even_without_the_title(
        monkeypatch, world, configured, title, y):
    world.war.configured_strategy = registry.DEFAULT_STRATEGY
    world.war._set_strategy_for_mode("normal")
    world.cfg.currencywars_investment_priority = configured
    option = page(Page.CHOICE, ("连击概念股", 460, y), ("获得简易装备", 460, y + 50),
                  ("确认", 960, 984), choice=title, uncollected_investment_columns={2})
    selected = enable_investment_confirm(page(Page.CHOICE, ("确认", 960, 984), choice=title))
    after = page(Page.BOARD)
    refresh = Mock(side_effect=AssertionError("默认策略不刷新投资"))
    monkeypatch.setattr(world.war, "_refresh_unusable_investments", refresh)
    routes = {(option, (1460, y)): selected, (selected, (960, 984)): after}
    state = drive(monkeypatch, world, option, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    assert world.war._choose(option) is after
    assert state.clicks == [(Page.CHOICE, (1460, y)), (Page.CHOICE, (960, 984))]
    refresh.assert_not_called()


@pytest.mark.parametrize("preselected", (False, True))
def test_catalog_investment_environment_reselects_and_confirms_without_outline(monkeypatch, world, preselected):
    world.cfg.currencywars_investment_priority = "catalog"
    badge = Image.open("assets/images/screen/currency_wars/new.png").convert("RGB")
    image = CANVAS.copy()
    image.paste(badge, (1150, 216))
    text = labels(("投资环境", 960, 100), ("连击概念股", 460, 393), ("开局获得简易装备", 460, 433),
                  ("新环境", 960, 393), ("获得一个奇遇伙伴", 960, 433), ("确认", 979, 984))
    if preselected:
        draw = ImageDraw.Draw(image)
        for x in (460 - 234, 460 + 234):
            draw.line((x, 406, x, 755), fill="white")
    first = Frame(image, text)
    selected = enable_investment_confirm(Frame(image, text))
    after = page(Page.BOARD)
    state = drive(monkeypatch, world, first, lambda s, pt: setattr(
        s, "frame", selected if pt == (960, 393) else after))

    assert world.war._choose(state.frame) is after
    assert state.clicks == [(Page.CHOICE, (960, 393)), (Page.CHOICE, (979, 984))]


def test_investment_recognizes_team_energy_with_an_amount_between_the_words(world):
    frame = page(Page.CHOICE, ("招财狗", 462, 490), ("获得一个佩佩。战斗胜利后，", 470, 534),
                 ("若未损失小队生命值，则每有", 470, 558), ("一个佩佩就会为你提供1金币。", 470, 582),
                 ("正能量", 1460, 490), ("进入战斗时，我方小队恢复等", 1456, 534),
                 ("同于能量上限20%的能量。", 1456, 558), choice="请选择投资策略")
    assert world.war._choice_option(frame).text == "正能量"


@pytest.mark.parametrize("consumed", (False, True))
def test_investment_redraw_recovers_to_a_safe_card_when_the_quota_is_unclear(monkeypatch, world, consumed):
    common = (("未知策略二", 960, 490), ("消耗金币", 960, 535), ("刷新次数1", 977, 856),
              ("未知策略三", 1460, 490), ("损失生命值", 1460, 535), ("刷新次数1", 1477, 856))
    before = page(Page.CHOICE, *common, ("未知策略一", 460, 490), ("扣除金币", 460, 535),
                  ("刷新次数1", 477, 856), choice="请选择投资策略")
    after = page(Page.CHOICE, *common, ("正能量", 460, 490), ("我方小队恢复等同于能量上限20%的能量。", 460, 535),
                 ("刷新次数0" if consumed else "刷新次数1", 477, 856), choice="请选择投资策略")
    state = drive(monkeypatch, world, before, lambda s, _: setattr(s, "frame", after))
    assert world.war._refresh_unusable_investments(before) is after
    assert world.war._choice_option(after).text == "正能量"
    assert state.clicks == [(Page.CHOICE, (389, 856))]


def test_sparkle_variant_is_not_the_combo_support():
    variant = model.Offer("火花", 1, (100, 180), 0)
    support = model.Offer("花火", 2, (350, 180), 1)
    b = board(slot("front", 0, CORE), slot("bench", 0), slot("bench", 1), used=3, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    assert shop_rules.shop_purchase(b, (variant, support)) == support
    assert shop_rules.shop_purchase(b, (variant,)) is None


@pytest.mark.parametrize(("employee", "equipment", "selected"), (
    ("过渡角色", "常规装备", None),
    ("那刻夏", "常规装备", None),
    ("过渡角色", "常规装备", 0),
))
def test_supply_fallback_uses_a_verified_employee_equipment_column(monkeypatch, world, employee, equipment, selected):
    stage = "3-2"
    x0, x1, x2 = ui.SUPPLY_CENTERS[:3]
    words = (("补给阶段", 961, 162), ("后排角色", x0 - 70, 566), ("护盾装备", x0, 698),
             (employee, x1 - 74, 566), (equipment, x1, 698), ("少读装备的卡", x2 - 60, 566))
    image = CANVAS.copy()
    ImageDraw.Draw(image).rectangle((x1 + 97, 309, x1 + 113, 324), fill="white")

    def supply(chosen):
        view = image.copy()
        if chosen is not None:
            x = ui.SUPPLY_CENTERS[chosen]
            ImageDraw.Draw(view).line((x - 129, 778, x + 129, 778), fill="white", width=3)
        f = Frame(view, labels(*words, (f"已选择{int(chosen is not None)}/1", 1683, 924), ("确认", 1710, 984)))
        f.__dict__.update(page=Page.CHOICE, choice="补给阶段", stage=stage)
        return f

    ready, chosen, after = supply(selected), supply(1), page(Page.BOARD, stage=stage)
    assert [equipment for _, equipment, _ in ready.supply_cards()] == ["护盾装备", equipment, ""]
    routes = {(ready, (x1, 566)): chosen, (chosen, (1710, 984)): after, (ready, (1710, 984)): after}
    state = drive(monkeypatch, world, ready, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    assert world.war._choose(ready) is after
    selection = [(Page.CHOICE, (x1, 566))] if selected is None else []
    assert state.clicks == [*selection, (Page.CHOICE, (1710, 984))]


def test_supply_can_choose_and_confirm_without_count_card_text_or_confirm_ocr(monkeypatch, world):
    header = ("补给阶段", 961, 162)
    initial = Frame(CANVAS, labels(header, ("3-2", 470, 76)))
    unread = page(Page.UNKNOWN)
    selected = page(Page.CHOICE, header, enabled_button=lambda button: button)
    after = page(Page.BOARD, stage="3-3")
    observations = iter((unread, selected, selected, selected, selected, selected, selected, after))
    state = drive(monkeypatch, world, initial, after_capture=lambda s: setattr(
        s, "frame", next(observations, after)) if s.clicks else None)
    assert world.war._choose(initial) is after
    assert state.clicks == [(Page.CHOICE, (960, 566)), (Page.CHOICE, (1692, 984))]


def test_takeover_confirms_already_selected_supply_with_unreadable_count(monkeypatch, world):
    confirm = (1692, 984)
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    for x in (960,):
        draw.line((x - 129, 778, x + 129, 778), fill="white", width=3)
    draw.rectangle((confirm[0] - 57, 973, confirm[0] + 57, 996), fill="white")
    ready = Frame(image, labels(("补给阶段", 961, 162), ("确认", *confirm), ("3-2", 470, 76)))
    result = page(Page.MATCH_RESULT, ("挑战成功", 960, 233), ("返回货币战争", 960, 899))
    lobby = home()
    confirm_attempts = []

    def click(state, point):
        if state.frame is ready:
            assert point == confirm
            confirm_attempts.append(world.now[0])
            state.frame = result
        else:
            assert (state.frame, point) == (result, (960, 899))
            state.frame = lobby

    assert ready.supply_selected() is None
    assert ready.supply_card_selected(960)
    monkeypatch.setattr(task, "TASK_SECONDS", 35)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    state = drive(monkeypatch, world, ready, click)

    assert world.war.start(resume=True) is True
    assert state.clicks == [(Page.CHOICE, confirm)] + [(Page.MATCH_RESULT, (960, 899))]
    assert len(confirm_attempts) == 1


@pytest.mark.parametrize("late_layout", (False, True))
def test_four_card_supply_selects_one_card_without_card_ocr(monkeypatch, world, late_layout):
    centers = (428, 783, 1137, 1492)
    image = CANVAS.copy()
    fill = ImageDraw.Draw(image)
    for x in centers:
        fill.rectangle((x - 135, 293, x + 135, 595), fill=(16, 16, 20))

    def supply(selected=()):
        current = image.copy()
        draw = ImageDraw.Draw(current)
        for x in selected:
            draw.line((x - 129, 778, x + 129, 778), fill="white", width=3)
        return Frame(current, labels(("补给阶段", 961, 162), (f"已选择{len(selected)}/1", 1683, 924)))

    initial = supply()
    result = page(Page.BOARD)
    selected = set()

    def click(state, point):
        x, y = point
        if point == (1692, 984) and len(selected) == 1:
            state.frame = result
        elif x in centers and y == 566:
            selected.symmetric_difference_update((x,))
            state.frame = supply(selected)

    state = drive(monkeypatch, world, initial, click)
    if late_layout:
        # 首帧只有标题和计数。新画面认出四列后，按新布局选卡。
        loading = Frame(CANVAS, initial.labels)
        assert world.war._choose(loading) is initial
        assert state.clicks == []
    assert world.war._choose(initial) is result
    assert len(selected) == 1
    assert len(state.clicks) == 2
    assert state.clicks[-1] == (Page.CHOICE, (1692, 984))


@pytest.mark.parametrize("centers", ((428, 783, 1137, 1492), ui.SUPPLY_CENTERS))
def test_supply_layout_can_use_equipment_text_when_card_edges_are_unreadable(centers):
    x = centers[1]
    f = Frame(CANVAS, labels(("补给阶段", 961, 162), ("那刻夏", x - 85, 566), ("轮滑鞋", x + 10, 698)))
    assert f.supply_layout == centers
    assert [card[0].point for card in f.supply_cards()] == [(x, 566)]


@pytest.mark.parametrize("centers", (ui.SUPPLY_FOUR_CENTERS, ui.SUPPLY_CENTERS))
def test_double_supply_reads_shifted_names_and_roles_without_cost_table_match(centers):
    x, y = centers[:2]
    image = CANVAS.copy()
    image.paste("white", (x + 97, 258, x + 114, 274))
    frame = ui.Frame(image, labels(
        ("开拓银轨", x - 30, 475), ("无名氏", x - 78, 515),
        ("生命之花", x + 8, 646), ("以太钻头", x + 8, 750),
        ("三月七", y - 79, 515), ("轮滑鞋", y - 9, 646), ("光能电池", y + 5, 750),
    ))
    assert frame.supply_layout == centers
    assert [(label.text, item, front) for label, item, front in frame.supply_cards(detailed=True)] == [
        ("无名氏", "生命之花、以太钻头", True), ("三月七", "轮滑鞋、光能电池", False),
    ]


@pytest.mark.parametrize(("equipment", "expected", "scan"), (
    ((("生命之花", 698),), "生命之花", False),
    ((("生命之花", 646), ("以太钻头", 750)), "生命之花、以太钻头", False),
    ((("生命之花", 646),), "生命之花、轮滑鞋", True),
    ((("生命之花", 750),), "生命之花、轮滑鞋", True),
    ((("装备生命之花", 646),), "生命之花、轮滑鞋", True),
    ((), "轮滑鞋", True),
))
def test_supply_checks_icons_only_for_incomplete_equipment(monkeypatch, equipment, expected, scan):
    x = ui.SUPPLY_CENTERS[0]
    frame = ui.Frame(CANVAS, labels(("白露", x, 566), *((name, x, y) for name, y in equipment)))
    checks = []
    monkeypatch.setattr(frame, "_supply_equipment_icon", lambda x, name: checks.append((x, name)) or True)
    cards = frame.supply_cards((x,), detailed=True, equipment_icons=("轮滑鞋",))
    assert cards[0][1] == expected
    assert checks == ([(x, "轮滑鞋")] if scan else [])


@pytest.mark.parametrize("text", ("免费刷新", "刷新", "刷新补给", "剩余次数：1", "刷新次数9次", "剩余刷新次数1次"))
def test_supply_refresh_button_accepts_legacy_labels(text):
    control = ui.Label(text, (1420, 984))
    assert ui.Frame(CANVAS, (control,)).supply_refresh_button() == control


def test_supply_refresh_button_uses_first_match_in_panel():
    quota = ui.Label("剩余刷新次数1次", (1420, 984))
    button = ui.Label("免费刷新", (950, 975))
    assert ui.Frame(CANVAS, (quota, button)).supply_refresh_button() == quota
    assert ui.Frame(CANVAS, (button, quota)).supply_refresh_button() == button


@pytest.mark.parametrize("text", ("剩余刷新次数0次", "说明：剩余次数：0次", "剩余次数：00"))
def test_supply_refresh_button_rejects_exhausted_quota(text):
    exhausted = ui.Label(text, (1420, 984))
    button = ui.Label("免费刷新", (950, 975))
    assert ui.Frame(CANVAS, (button, exhausted)).supply_refresh_button() is None


def test_supply_refresh_button_rejects_labels_outside_panel_and_partial_matches():
    header = ui.Label("免费刷新", (950, 500))
    unrelated_text = ui.Label("下一次刷新补给", (1420, 984))
    assert ui.Frame(CANVAS, (header, unrelated_text)).supply_refresh_button() is None


@pytest.mark.parametrize("selected", (False, True))
def test_supply_does_not_retry_unacknowledged_input(monkeypatch, world, selected):
    initial = Frame(CANVAS, labels(("补给阶段", 961, 162), (f"已选择{int(selected)}/1", 1683, 924)))
    state = drive(monkeypatch, world, initial)
    with pytest.raises(task.CurrencyWarsReceiptTimeout):
        world.war._choose(initial)
    assert state.clicks == [(Page.CHOICE, (1692, 984) if selected else (960, 566))]



@pytest.mark.parametrize("next_page", (Page.BOARD, Page.BATTLE))
def test_supply_never_confirms_if_selecting_the_card_already_left_the_popup(monkeypatch, world, next_page):
    initial = Frame(CANVAS, labels(("补给阶段", 961, 162)))
    after = page(next_page, stage="3-3")
    state = drive(monkeypatch, world, initial, lambda s, _: setattr(s, "frame", after))
    assert world.war._choose(initial) is after
    assert state.clicks == [(Page.CHOICE, (960, 566))]


def test_investment_confirmation_requires_an_enabled_button():
    text = labels(("请选择投资策略", 960, 160), ("确认", 979, 984))
    before = Frame(CANVAS, text)
    assert before.choice_confirm() is None
    chosen = CANVAS.copy()
    draw = ImageDraw.Draw(chosen)
    draw.rectangle((916, 971, 1042, 1002), fill=(236, 235, 226))
    draw.rectangle((770, 270, 1150, 590), fill=(110, 135, 205))
    after = Frame(chosen, text)
    assert after.choice_confirm() is not None


@pytest.mark.parametrize("confirm_x, read_button", ((979, True), (960, False)))
def test_investment_submits_an_enabled_confirm_before_clicking_a_card(monkeypatch, world, confirm_x, read_button):
    bright = CANVAS.copy()
    ImageDraw.Draw(bright).rectangle((914, 970, 1044, 999), fill=(235, 235, 235))
    words = labels(("请选择投资策略", 960, 100), ("全速推进", 460, 490), ("获得5金币。", 460, 535))
    if read_button:
        words += labels(("确认", confirm_x, 984))
    frame = Frame(bright, words)
    ready = page(Page.BOARD, stage="2-2")
    state = drive(monkeypatch, world, frame, lambda s, _: setattr(s, "frame", ready))

    assert world.war._play_step(frame) is ready
    assert state.clicks == [(Page.CHOICE, (confirm_x, 984))]


def test_investment_replans_when_the_rest_of_the_cards_slide_in(monkeypatch, world):
    title = ("投资环境", 960, 101)
    early = page(Page.CHOICE, title, ("幻月游戏概念股", 438, 393),
                 ("开局获得装备", 440, 435), choice="投资环境")
    stable = page(Page.CHOICE, title, ("幻月游戏概念股", 438, 393),
                  ("人身意外险", 960, 393), ("人才下沉", 1477, 393), choice="投资环境")
    selected = enable_investment_confirm(page(Page.CHOICE, title, ("确认", 1082, 984), choice="投资环境"))
    after = page(Page.BOARD)
    frames = iter((early, stable))

    def capture(s):
        s.frame = next(frames, s.frame)

    state = drive(monkeypatch, world, early, lambda s, p: setattr(
        s, "frame", selected if p == (960, 393) else after), capture)
    assert world.war._choose(early) is after
    assert state.clicks == [(Page.CHOICE, (960, 393)), (Page.CHOICE, (1082, 984))]


@pytest.mark.parametrize("replaced_columns", (1, 2))
def test_investment_confirmation_recognizes_a_second_same_title_catalog(monkeypatch, world, replaced_columns):
    title = "请选择投资策略"
    card = ("立即补给", 460, 490)
    first = (card, ("获得3金币。", 460, 535), ("短线防御", 960, 490), ("提高10%防御。", 960, 535),
             ("积攒收益", 1460, 490), ("获得2金币。", 1460, 535))
    second = (card, ("获得3金币。", 460, 535), ("长期防御", 960, 490), ("提高20%防御。", 960, 535),
              ("追加资源" if replaced_columns == 2 else "积攒收益", 1460, 490), ("获得2金币。", 1460, 535))
    confirm = ("确认", 979, 984)
    before = page(Page.CHOICE, *first, choice=title)
    selected = enable_investment_confirm(page(Page.CHOICE, *first, confirm, choice=title))
    following = page(Page.CHOICE, *second, confirm, choice=title)
    following_selected = enable_investment_confirm(page(Page.CHOICE, *second, confirm, choice=title))
    after = page(Page.BOARD)
    routes = {
        (before, card[1:]): selected, (selected, confirm[1:]): following,
        (following, card[1:]): following_selected, (following_selected, confirm[1:]): after,
    }
    state = drive(monkeypatch, world, before, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    expected = [(Page.CHOICE, card[1:]), (Page.CHOICE, confirm[1:])]
    if replaced_columns == 2:
        assert world.war._choose(before) is following
        assert state.clicks == expected
    else:
        assert world.war._choose(before) is after
        assert state.clicks == expected * 2


def test_random_environment_can_replace_three_cards_with_a_single_same_title_card(monkeypatch, world):
    title = "投资环境"
    random = ("随机环境", 440, 394)
    invitation = ("星徽邀请", 960, 393)
    old_words = (random, ("开局额外获得6金币。", 440, 438), ("原中间卡", 960, 394),
                 ("进入其它环境。", 960, 435), ("原右卡", 1460, 395), ("进入其它环境。", 1460, 436))
    new_words = (invitation, ("获得一个星徽。", 962, 434))
    before, selected = (page(Page.CHOICE, *old_words, choice=title) for _ in range(2))
    following, following_selected = (page(Page.CHOICE, *new_words, choice=title) for _ in range(2))
    confirm = Label("确认", (960, 984))
    old_image = CANVAS.copy()
    for x in ui.INVESTMENT_CENTERS:
        ImageDraw.Draw(old_image).rectangle((x - 160, 180, x + 160, 382), fill=(210, 194, 211))
    for f in (before, selected):
        f.image = old_image
    enable_investment_confirm(selected)
    enable_investment_confirm(following_selected)
    after = page(Page.BOARD, stage="1-1")
    routes = {(before, random[1:]): selected, (selected, confirm.point): following,
              (following, invitation[1:]): following_selected, (following_selected, confirm.point): after}
    state = drive(monkeypatch, world, before, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    assert world.war._choose(before) is following
    assert world.war._choose(following) is after
    assert state.clicks == [(Page.CHOICE, point) for point in
                            (random[1:], confirm.point, invitation[1:], confirm.point)]


def test_timed_shop_uses_its_own_hud_and_waits_for_the_actual_return(monkeypatch, world):
    timer = ("剩余时间", 295, 76)
    shop = (("免费刷新", 1618, 490), ("收起", 1623, 982))
    timed = Frame(CANVAS, labels(timer, *shop, ("50", 294, 109)))
    assert timed.page == Page.TIMED_SHOP
    assert Frame(CANVAS, labels(timer)).page == Page.UNKNOWN
    after = page(Page.BOARD, stage="3-1")

    def capture(state):
        if world.now[0] >= 48:
            state.frame = after

    state = drive(monkeypatch, world, timed, after_capture=capture)
    assert world.war._play_step(timed) is after
    assert state.clicks == state.keys == []


def test_forced_shop_refresh_reads_as_an_open_shop_without_a_refresh_price():
    """奇遇「菇菇兔」每 4 秒强制刷新商店、共 7 次：刷新按钮换成「自动刷新」和次数，仍是打开的商店，但不能手动刷新。"""
    header = (("备战阶段", 282, 72), ("3-6", 282, 109), ("收起", 1624, 982))
    forced = Frame(CANVAS, labels(*header, ("自动刷新", 1630, 488), ("0/7", 1630, 530)))
    assert forced.page == Page.SHOP and forced.shop_auto_refreshing
    assert forced.shop_refresh_price is None
    normal = Frame(CANVAS, labels(*header, ("刷新", 1630, 488)))
    assert normal.page == Page.SHOP and not normal.shop_auto_refreshing


def test_shop_waits_out_forced_refreshes_before_reading_offers(monkeypatch, world):
    """强制刷新期间商品每 4 秒变一次：不读也不点，刷完再按常规核对商品，不走异常恢复。"""
    stage = "3-6"
    forced = page(Page.SHOP, stage=stage, gold=33, shop_auto_refreshing=True)
    after = page(Page.SHOP, stage=stage, gold=33, shop_auto_refreshing=False)

    def capture(state):
        state.frame = after if world.now[0] >= 28 else forced

    state = drive(monkeypatch, world, forced, after_capture=capture)
    debug = Mock()
    monkeypatch.setattr(task.log, "debug", debug)
    assert world.war._settle_shop(forced) is after
    assert after.shop_settled_after_auto_refresh
    assert world.now[0] >= 28
    assert state.clicks == state.keys == []
    assert any("商店正在强制刷新" in call.args[0] for call in debug.call_args_list)


def test_duplicate_employee_waits_on_bench_to_merge():
    dupe = replace(CORE, stars=1)
    f = board(slot("front", 0, dupe), slot("front", 1), slot("bench", 0, dupe),
              slot("bench", 1, FILLER), used=1, capacity=3)
    assert formation.deployment(f) == ((f.slots[3], f.slots[1]),)


def test_coffee_waits_for_dialogue_to_advance_even_with_an_unreadable_balance(monkeypatch, world):
    offer = ("圆硬币咖啡", 1213, 612)
    gain = ("获得5金币。", 1200, 683)
    initial = page(Page.TEA, offer, gain)
    unrelated_gain = page(Page.TEA, offer, gain, ("23", 1063, 77))
    result = page(Page.TEA, ("点击空白处继续", 1550, 922))

    intermediate = iter((unrelated_gain, unrelated_gain, result))
    state = drive(monkeypatch, world, initial, after_capture=lambda s: setattr(s, "frame", next(intermediate, result))
                  if s.clicks else None)
    assert world.war._tea(initial) is result
    assert state.clicks == [(Page.TEA, (1213, 612)), (Page.TEA, (1762, 684))]


def test_wangwangdan_choice_uses_the_confirm_in_its_own_row(monkeypatch, world):
    effect = ("后续敌人星级降低。", 1260, 604)
    initial = page(Page.TEA, ("使出苍龙濯世吧！！！", 1270, 532), effect, ("返回", 1190, 730))
    selected = page(Page.TEA, ("使出苍龙灌世吧！！！", 1270, 532), effect,
                    ("确认", 1762, 604), ("返回", 1190, 730))
    after = page(Page.TEA, ("点击空白处继续", 1492, 922), ("这下轻松啦！", 1260, 530))
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(
        s, "frame", selected if p == (1270, 532) else after))
    assert world.war._tea(initial) == after
    assert state.clicks == [(Page.TEA, (1270, 532)), (Page.TEA, (1762, 604))]


def dragon_cleanse_dialog(centers, *, selected=False, read_names=True, read_confirm=True):
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    draw.rectangle((380, 30, 1710, 437), fill=(31, 31, 37))
    entries = [
        ("备战阶段", 322, 71), ("1-9", 322, 108), ("苍龙濯世", 1046, 59),
        ("汪汪丹会帮你冲洗掉一个敌人词缀。", 1046, 100),
        ("请选择一个词缀", 1492, 462), ("后台区域", 981, 575),
        ("选择主角", 1808, 751), ("商店", 1624, 982),
    ]
    if read_confirm:
        entries.append(("确认选择", 1492, 516))
    for index, x in enumerate(centers):
        draw.rectangle((x - 149, 136, x + 149, 405), fill=(129, 37, 49))
        draw.rectangle((x - 149, 136, x + 149, 180), fill=(18, 17, 21))
        if selected and not index:
            draw.rectangle((x - 149, 136, x + 149, 405), outline=(235, 88, 95), width=3)
        if read_names:
            entries.append((("榜样激励", "永久创伤")[index], x, 159))
    draw.rounded_rectangle((1302, 487, 1682, 545), radius=28,
                           fill=(238, 242, 250) if selected else (61, 64, 103))
    return Frame(image, labels(*entries))


@pytest.mark.parametrize(("centers", "read_controls", "preselected", "from_tea"), (
    ((1046,), True, False, True),
    ((888, 1204), False, False, False),
    ((1046,), True, True, False),
))
def test_dragon_cleanse_removes_one_affix_and_resumes_the_same_node(
        monkeypatch, world, centers, read_controls, preselected, from_tea):
    pending = dragon_cleanse_dialog(centers, read_names=read_controls, read_confirm=read_controls)
    selected = dragon_cleanse_dialog(centers, selected=True, read_names=read_controls, read_confirm=read_controls)
    tea_option = ("使出苍龙濯世吧！！！", 1270, 532)
    tea = page(Page.TEA, tea_option, stage="1-8")
    tea_selected = page(Page.TEA, tea_option, ("确认", 1762, 604), stage="1-8")
    unreadable = Frame(CANVAS, ())
    ready = Frame(CANVAS, labels(("备战阶段", 322, 71), ("1-9", 322, 108),
                                ("前台区域", 970, 315), ("后台区域", 981, 575),
                                ("出战", 1818, 751), ("商店", 1624, 982)))
    result = Frame(CANVAS, labels(("对局胜利", 960, 233), ("返回货币战争", 960, 899)))
    lobby = home()
    assert pending.page == selected.page == Page.DRAGON_CLEANSE
    assert pending.stage == selected.stage == ready.stage == "1-9"
    assert ready.page == Page.BOARD

    initial = tea if from_tea else selected if preselected else pending
    state = SimpleNamespace(frame=initial, clicks=[], unreadable_frames=0)

    def capture():
        if state.frame is unreadable:
            state.unreadable_frames += 1
            if state.unreadable_frames > 2:
                state.frame = ready
        return state.frame

    def click(point, *, press_duration):
        frame = state.frame
        state.clicks.append((frame.page, point))
        if frame is tea:
            assert point == tea_option[1:]
            state.frame = tea_selected
        elif frame is tea_selected:
            assert point == (1762, 604)
            state.frame = pending
        elif frame is pending:
            x, y = point
            assert abs(x - centers[0]) < 100 and 136 < y < 405
            state.frame = selected
        elif frame is selected:
            assert point[0] == 1492 and abs(point[1] - 516) <= 2
            state.frame = unreadable
        elif frame is ready:
            assert point == (1818, 751)
            state.frame = result
        else:
            assert frame is result and point == (960, 899)
            state.frame = lobby
        return True

    def prepare(frame):
        assert frame is ready
        return advance_test_board(world, frame)

    monkeypatch.setattr(world.war, "_capture", capture)
    monkeypatch.setattr(world.war, "_prepare", prepare)
    monkeypatch.setattr(world.war, "_run_autonomous_prepare", prepare)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    world.auto.click_element_with_pos.side_effect = click

    assert world.war.start(resume=True) is True
    assert state.frame is lobby and state.unreadable_frames == 3
    assert [kind for kind, _ in state.clicks] == (
        [Page.TEA] * (2 if from_tea else 0)
        + [Page.DRAGON_CLEANSE] * (1 if preselected else 2)
        + [Page.BOARD, Page.MATCH_RESULT]
    )
    world.auto.press_key.assert_not_called()


@pytest.mark.parametrize("read_confirm", (True, False))
def test_dragon_cleanse_confirms_when_only_affix_is_unselectable(monkeypatch, world, read_confirm):
    template = dragon_cleanse_dialog((), selected=True, read_confirm=read_confirm)
    image = template.image.copy()
    ImageDraw.Draw(image).rectangle((897, 136, 1195, 405), fill=(68, 70, 77))
    initial = Frame(image, (*template.labels, *labels(("吸星魔王", 1046, 157), ("已禁用", 1046, 375))))
    assert initial.page == Page.DRAGON_CLEANSE
    assert not initial.dragon_affixes
    assert initial.dragon_confirm() is not None
    ready = page(Page.BOARD, stage="1-9")
    state = drive(monkeypatch, world, initial, lambda s, _: setattr(s, "frame", ready))

    assert world.war._play_step(initial) is ready
    assert state.clicks == [(Page.DRAGON_CLEANSE, (1492, 516))]
    assert not state.keys


def test_dragon_cleanse_name_outside_dialog_keeps_the_board():
    frame = Frame(CANVAS, labels(("备战阶段", 322, 71), ("1-9", 322, 108),
                                 ("苍龙濯世", 110, 210), ("前台区域", 970, 315),
                                 ("后台区域", 981, 575), ("选择主角", 1808, 751),
                                 ("商店", 1624, 982)))
    assert frame.page == Page.BOARD


@pytest.mark.parametrize(("centers", "outcome"), (((), "no_cards"), ((1046,), "no_receipt"),
                                                   ((1046,), "stopped"), ((1046,), "timed_out")))
def test_dragon_cleanse_never_confirms_an_unselected_affix(monkeypatch, world, centers, outcome):
    initial = dragon_cleanse_dialog(centers)
    world.war.deadline = 60

    def click(_, point):
        assert abs(point[0] - centers[0]) < 100 and 136 < point[1] < 405
        if outcome == "stopped":
            task.pause_ctl.checkpoint.side_effect = RunStopRequested()
        elif outcome == "timed_out":
            world.now[0] = world.war.deadline
        return False

    state = drive(monkeypatch, world, initial, click)
    error = {"stopped": RunStopRequested, "timed_out": task.CurrencyWarsBudgetExceeded}.get(
        outcome, task.CurrencyWarsUnavailable,
    )
    with pytest.raises(error):
        world.war._play_step(initial)
    if outcome == "no_cards":
        assert not state.clicks
    elif outcome == "no_receipt":
        assert 1 <= len(state.clicks) <= 3
    else:
        assert len(state.clicks) == 1
    assert state.frame is initial and not state.keys


DRAGON_BOND_CHOICES = (("召唤", 688, 352), ("治疗", 927, 352), ("连击", 1167, 352), ("反击", 1408, 352))


def dragon_bond_dialog(*, stage="3-1", selected=None, outline=False, enabled=False):
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    if outline:
        draw.rectangle((1056, 173, 1277, 375), outline=(245, 245, 222), width=3)
    if selected is not None:
        x = next(x for name, x, _ in DRAGON_BOND_CHOICES if name == selected)
        draw.rectangle((x - 100, 182, x + 100, 326), fill=(211, 185, 113))
    if enabled:
        draw.rounded_rectangle((1304, 571, 1680, 623), radius=26, fill=(229, 231, 245))
    return Frame(image, labels(
        ("备战阶段", 323, 71), (stage, 323, 109), ("双龙吟", 1046, 78), ("请选择一个羁绊加入", 1046, 135),
        *DRAGON_BOND_CHOICES, ("确认选择", 1492, 598), ("出战", 1818, 750),
    ))


def test_dragon_bond_outline_and_background_fight_do_not_count_as_selection():
    overlay = dragon_bond_dialog(outline=True)
    assert overlay.page == Page.DRAGON_BOND
    assert not overlay.dragon_bond_selected(overlay.dragon_bond_card("连击"))
    assert overlay.dragon_bond_confirm() is None
    confirmed = dragon_bond_dialog(selected="连击", enabled=True)
    assert confirmed.dragon_bond_selected(confirmed.dragon_bond_card("连击"))
    assert not confirmed.dragon_bond_selected(confirmed.dragon_bond_card("治疗"))
    assert confirmed.dragon_bond_confirm().point == (1492, 598)

    board_with_bond = Frame(CANVAS, labels(
        ("备战阶段", 323, 71), ("3-1", 323, 109), ("双龙吟", 142, 250), ("前台区域", 960, 315),
        ("后台区域", 960, 575), ("商店", 1624, 982), ("出战", 1818, 750),
    ))
    assert board_with_bond.page == Page.BOARD


@pytest.mark.parametrize(("entry", "fault", "target", "clicks", "world"), (
    ("single", "late_confirmation", "连击", [(1167, 352), (1167, 352), (1492, 598)], registry.HIGH_ANAXA),
    ("loop", "closed_on_choice", "连击", [(1167, 352)], registry.HIGH_ANAXA),
    ("takeover", "preselected", "连击", [(1492, 598)], registry.HIGH_ANAXA),
    ("daily", "partial_wrong_selection", "治疗", [(927, 352), (1492, 598)], registry.HIGH_ANAXA),
    ("single", "lost_default_choice", None, [(927, 352), (927, 352), (1492, 598)], registry.DEFAULT_STRATEGY),
    ("loop", "closed_on_choice", None, [(1167, 352)], registry.DEFAULT_STRATEGY),
    ("takeover", "unlabeled_confirm", None, [(1492, 597)], registry.DEFAULT_STRATEGY),
    ("daily", "missing_cards", None, [(686, 352), (1492, 598)], registry.DEFAULT_STRATEGY),
), indirect=["world"])
def test_dragon_bond_recovers_to_preparation_through_the_task_entry(monkeypatch, world, entry, fault, target, clicks):
    default = target is None
    stage = "3-5" if default else "3-1"
    overlay = dragon_bond_dialog(stage=stage, outline=fault == "late_confirmation",
                                 selected="连击" if fault == "partial_wrong_selection" else None,
                                 enabled=fault == "partial_wrong_selection")
    if fault == "lost_default_choice":
        overlay = Frame(overlay.image, (*overlay.labels, Label("治疗", (130, 420))))
    if fault == "missing_cards":
        overlay = Frame(overlay.image, tuple(label for label in overlay.labels if label.text not in ui.DRAGON_BOND_NAMES))
    partial = Frame(overlay.image, tuple(label for label in overlay.labels if label.text != "双龙吟"))
    assert partial.page == Page.DRAGON_BOND
    selected = dragon_bond_dialog(stage=stage, selected=target, enabled=True)
    if fault == "unlabeled_confirm":
        selected = Frame(selected.image, tuple(
            label for label in selected.labels if label.text not in (*ui.DRAGON_BOND_NAMES, "确认选择")
        ))
    awaiting_button = dragon_bond_dialog(stage=stage, selected=target)
    ready = Frame(CANVAS, labels(
        ("备战阶段", 323, 71), (stage, 323, 109), ("前台区域", 960, 315), ("后台区域", 960, 575),
        ("连击", 132, 418), ("1/2", 132, 449), ("商店", 1624, 982), ("出战", 1818, 750),
    ))
    source = slot("bench", 0, model.Unit("备战第1格", True, True))
    destination = slot("front", 0)
    team = board(source, destination, stage=stage, used=0)
    before_move = board_screen(CANVAS, (source, destination), stage=stage)
    before_move.capacity = (0, 3)
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    mode_name, mode_button = ("normal", "进入标准博弈") if default else ("overclock", "进入超频博弈")
    lobby, modes = home(), mode((mode_button, 1638, 960))
    rank_page = page(Page.RANK, ("开始对局", 1680, 965), rank_mode=mode_name, enemy_rank=1, lowest_rank=True)
    entered = {"single": before_move, "loop": overlay, "takeover": selected, "daily": partial}[entry]
    routes = {(lobby, (1600, 972)): modes, (modes, (1638, 960)): rank_page, (rank_page, (1680, 965)): entered,
              (ready, (1818, 750)): won, (won, (960, 899)): lobby}
    initial = entered if entry == "takeover" else lobby
    state = SimpleNamespace(frame=initial, clicks=[], after=None, resume_at=None)
    world.cfg.currencywars_time_limit = 1
    world.cfg.currencywars_type = mode_name
    world.cfg.currencywars_rank_difficulty = "lowest"
    if default:
        world.cfg.currencywars_strategy = registry.DEFAULT_STRATEGY
    elif target != "连击":
        lineup = replace(registry.load_strategy(registry.HIGH_ANAXA).LINEUP, dragon_bond=target)
        monkeypatch.setattr(registry.load_strategy(registry.HIGH_ANAXA), "LINEUP", lineup)

    def capture():
        if state.resume_at is not None and world.now[0] >= state.resume_at:
            state.frame, state.resume_at = state.after, None
        return state.frame

    def click(point, *, press_duration):
        if state.frame is overlay:
            state.clicks.append(point)
            if fault in ("late_confirmation", "lost_default_choice") and len(state.clicks) == 1:
                return False
            if fault == "closed_on_choice":
                state.frame = ready
            else:
                state.frame, state.after, state.resume_at = awaiting_button, selected, world.now[0] + 1
        elif state.frame is selected:
            state.clicks.append(point)
            state.after, state.resume_at = ready, world.now[0] + 9
        else:
            state.frame = routes[state.frame, point]
            if state.frame is partial:
                state.after, state.resume_at = overlay, world.now[0] + 1
        return True

    def prepare(frame):
        if frame is before_move:
            action = model.MoveUnitAction(source, destination) if default else None
            return world.war._move(frame, team, source, destination, action=action)
        assert frame is ready
        return advance_test_board(world, frame)

    monkeypatch.setattr(world.war, "_capture", capture)
    monkeypatch.setattr(world.war, "_prepare", prepare)
    monkeypatch.setattr(world.war, "_run_autonomous_prepare", prepare)
    monkeypatch.setattr(world.war, "_check_weekly_reward",
                        lambda f: (f, (18000 if world.war.result else 15000, 18000), False))
    world.auto.click_element_with_pos.side_effect = click
    world.auto.drag_mouse.side_effect = lambda *_args, **_kwargs: setattr(state, "frame", overlay) or True
    if entry == "daily":
        from tasks.daily import daily

        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        assert daily.Daily._run_currency_wars()
    else:
        assert world.war.start(resume=entry == "takeover", loop=entry == "loop")
    assert state.clicks == clicks and state.frame is lobby and world.war.result is True
    assert world.auto.drag_mouse.call_count == int(entry == "single")
    world.auto.press_key.assert_not_called()


@pytest.mark.parametrize(("fault", "error", "clicks", "world"), (
    ("double_label", task.CurrencyWarsUnavailable, [], registry.HIGH_ANAXA),
    ("low_confidence", task.CurrencyWarsUnavailable, [], registry.HIGH_ANAXA),
    ("missing_heading", task.CurrencyWarsUnavailable, [], registry.HIGH_ANAXA),
    ("no_receipt", task.CurrencyWarsUnavailable, [(1492, 598)], registry.DEFAULT_STRATEGY),
    ("wrong_node", task.CurrencyWarsUnavailable, [(1492, 598)], registry.DEFAULT_STRATEGY),
    ("lost_page", task.CurrencyWarsUnavailable, [(1492, 598)], registry.DEFAULT_STRATEGY),
    ("stopped", RunStopRequested, [(1167, 352)], registry.DEFAULT_STRATEGY),
    ("deadline", task.CurrencyWarsBudgetExceeded, [(1167, 352)], registry.DEFAULT_STRATEGY),
), indirect=["world"])
def test_dragon_bond_keeps_the_scene_when_an_operation_cannot_continue(monkeypatch, world, fault, error, clicks):
    confirmed = fault in ("no_receipt", "wrong_node", "lost_page")
    frame = dragon_bond_dialog(selected="连击" if confirmed else None, enabled=confirmed)
    if fault in ("no_receipt", "wrong_node", "lost_page", "stopped", "deadline"):
        world.cfg.currencywars_strategy = registry.DEFAULT_STRATEGY
    if fault == "double_label":
        frame = Frame(frame.image, (*frame.labels, Label("连击", (685, 352))))
    if fault == "low_confidence":
        frame = Frame(frame.image, tuple(replace(label, confidence=0.6) if label.text == "连击" else label
                                         for label in frame.labels))
    if fault == "missing_heading":
        frame = Frame(frame.image, tuple(label for label in frame.labels if label.text not in (
            "双龙吟", "请选择一个羁绊加入",
        )))
    state = SimpleNamespace(frame=frame)
    world.cfg.currencywars_time_limit = 1
    monkeypatch.setattr(world.war, "_capture", lambda: state.frame)
    monkeypatch.setattr(task, "MATCH_UNIDENTIFIED_SECONDS", 1)

    def click(point, *, press_duration):
        if fault == "wrong_node":
            state.frame = page(Page.BOARD, stage="3-2")
        if fault == "lost_page":
            state.frame = Frame(CANVAS, ())
        return True

    locate = world.auto.find_element.side_effect

    def locate_then_interrupt(*args, **kwargs):
        point = locate(*args, **kwargs)
        if world.auto.click_element_with_pos.called:
            if fault == "stopped":
                task.pause_ctl.checkpoint.side_effect = RunStopRequested
            if fault == "deadline":
                world.now[0] = world.war.deadline
        return point

    world.auto.find_element.side_effect = locate_then_interrupt
    world.auto.click_element_with_pos.side_effect = click
    with pytest.raises(error) as raised:
        world.war.start(resume=True)
    if error == task.CurrencyWarsUnavailable:
        assert raised.value.preserve_game and world.now[0] < 30
    assert [call.args[0] for call in world.auto.click_element_with_pos.call_args_list] == clicks
    world.auto.press_key.assert_not_called()
    world.auto.drag_mouse.assert_not_called()


def test_tea_meal_continues_when_ocr_misses_the_card_name_and_health(monkeypatch, world):
    label = ("美餐时间", 1200, 411)
    effect = ("回复20小队生命值", 1240, 480)
    initial = page(Page.TEA, effect, ("返回", 1175, 605))
    selected = page(Page.TEA, label, effect, ("确认", 1760, 482))
    after = page(Page.TEA, ("领取茶歇奖励", 960, 196), ("开启", 960, 981))
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(
        s, "frame", selected if p == (1200, 409) else after))
    assert world.war._tea(initial) is after
    assert state.clicks == [(Page.TEA, (1200, 409)), (Page.TEA, (1760, 482))]


@pytest.fixture
def tea_menu():
    return Frame(CANVAS, labels(("M1-8", 895, 62), ("幕后茶歇", 960, 164), ("返回备战界面", 1741, 63),
                                ("享用茶歇", 1535, 647), ("回复20小队生命值", 1535, 783),
                                ("聊一聊", 386, 837), ("摇一摇", 1534, 838)))


def test_tea_after_two_missed_shakes_opens_chat_and_continues_match(monkeypatch, world, tea_menu):
    reward = Frame(CANVAS, labels(("领取茶歇奖励", 960, 196), ("开启", 960, 981)))
    next_board = page(Page.BOARD, stage="1-9")
    routes = {(386, 837): reward, (960, 981): next_board}
    state = drive(monkeypatch, world, tea_menu,
                  lambda s, point: setattr(s, "frame", routes.get(point, tea_menu)))

    assert world.war._tea(tea_menu) is reward
    assert world.war._tea(reward) is next_board
    assert state.clicks == [(Page.TEA, point) for point in ((1534, 838), (1534, 838), (386, 837), (960, 981))]


def test_tea_waits_for_late_receipt_when_shake_temporarily_disappears_from_ocr(monkeypatch, world, tea_menu):
    missing = Frame(CANVAS, tuple(label for label in tea_menu.labels if label.text != "摇一摇"))
    dialogue = Frame(CANVAS, labels(("M1-8", 895, 62), ("返回备战界面", 1741, 63),
                                    ("点击空白处继续", 1534, 922)))

    def capture(state):
        if state.clicks:
            state.frame = dialogue if world.now[0] >= 18 else missing

    state = drive(monkeypatch, world, tea_menu, after_capture=capture)
    assert world.war._tea(tea_menu) is dialogue
    assert state.clicks == [(Page.TEA, (1534, 838))]


@pytest.mark.parametrize("unchanged", (False, True))
def test_tea_requires_visual_confirmation_to_try_chat_when_shake_ocr_is_missing(monkeypatch, world, tea_menu, unchanged):
    image = CANVAS.copy()
    if not unchanged:
        image.paste((218, 218, 218), (1515, 829, 1554, 848))
    missing = Frame(image, tuple(label for label in tea_menu.labels if label.text != "摇一摇"))
    reward = Frame(CANVAS, labels(("领取茶歇奖励", 960, 196), ("开启", 960, 981)))
    state = drive(monkeypatch, world, tea_menu, lambda s, point: setattr(
        s, "frame", missing if point == (1534, 838) else reward))
    world.war.deadline = 60

    if unchanged:
        assert world.war._tea(tea_menu) is reward
        assert state.clicks == [(Page.TEA, (1534, 838)), (Page.TEA, (386, 837))]
    else:
        with pytest.raises(task.CurrencyWarsUnavailable, match="幕后茶歇多次复核后仍无法推进"):
            world.war._tea(tea_menu)
        assert state.clicks == [(Page.TEA, (1534, 838))]


def test_tea_recognizes_the_existing_shake_fallback_without_ocr_labels(monkeypatch, world, tea_menu):
    unreadable = Frame(CANVAS, tuple(label for label in tea_menu.labels if label.text not in ("摇一摇", "聊一聊")))
    reward = Frame(CANVAS, labels(("领取茶歇奖励", 960, 196), ("开启", 960, 981)))
    state = drive(monkeypatch, world, unreadable, lambda s, point: setattr(s, "frame", reward))

    assert world.war._tea(unreadable) is reward
    assert state.clicks == [(Page.TEA, (1534, 837))]


def test_tea_opening_does_not_depend_on_the_background_stage_ocr(monkeypatch, world, tea_menu):
    misread = Frame(CANVAS, tea_menu.labels)
    corrected = Frame(CANVAS, tea_menu.labels)
    misread.__dict__["stage"] = "1-7"
    corrected.__dict__["stage"] = "1-8"
    reward = Frame(CANVAS, labels(("领取茶歇奖励", 960, 196), ("开启", 960, 981)))
    state = drive(monkeypatch, world, corrected, lambda s, point: setattr(s, "frame", reward))

    assert world.war._tea(misread) is reward
    assert state.clicks == [(Page.TEA, (1534, 838))]


def test_tea_retries_shake_when_its_control_recovers_without_any_previous_input(monkeypatch, world, tea_menu):
    shake_only = Frame(CANVAS, tuple(label for label in tea_menu.labels if label.text not in ("聊一聊", "享用茶歇")))
    unreadable = Frame(CANVAS, tuple(label for label in shake_only.labels if label.text != "摇一摇"))
    reward = Frame(CANVAS, labels(("领取茶歇奖励", 960, 196), ("开启", 960, 981)))

    def capture(state):
        if not state.clicks:
            state.frame = shake_only if world.now[0] >= 13 else unreadable

    state = drive(monkeypatch, world, shake_only, lambda s, point: setattr(s, "frame", reward), after_capture=capture)
    assert world.war._tea(shake_only) is reward
    assert state.clicks == [(Page.TEA, (1534, 838))]


def test_tea_unavailable_is_reported_when_shake_and_chat_both_leave_the_same_menu(monkeypatch, world, tea_menu):
    state = drive(monkeypatch, world, tea_menu)
    world.war.deadline = 60

    with pytest.raises(task.CurrencyWarsUnavailable, match="幕后茶歇多次复核后仍无法推进"):
        world.war._play(tea_menu)
    assert state.clicks == [(Page.TEA, point) for point in ((1534, 838), (1534, 838), (386, 837), (386, 837))]


def test_tea_does_not_reopen_the_same_chat_after_returning_from_costly_choices(monkeypatch, world, tea_menu):
    coffee_menu = Frame(CANVAS, labels(("M1-8", 895, 62), ("返回备战界面", 1741, 63),
                                     ("亮晶晶咖啡", 1210, 450), ("获得随机星徽，失去8生命值", 1300, 520),
                                     ("返回", 1175, 809)))
    routes = {(386, 837): coffee_menu, (1175, 809): tea_menu}
    state = drive(monkeypatch, world, tea_menu,
                  lambda s, point: setattr(s, "frame", routes.get(point, tea_menu)))
    world.war.deadline = 60

    with pytest.raises(task.CurrencyWarsUnavailable, match="幕后茶歇返回菜单后仍无法继续"):
        world.war._play(tea_menu)
    assert state.clicks == [(Page.TEA, point) for point in (
        (1534, 838), (1534, 838), (386, 837), (1175, 809), (1534, 838), (1534, 838),
    )]


@pytest.mark.parametrize("recovers", (False, True))
def test_tea_bounds_the_wait_for_unreadable_controls(monkeypatch, world, recovers):
    unreadable = Frame(CANVAS, labels(("M1-8", 895, 62), ("返回备战界面", 1741, 63)))
    reward = Frame(CANVAS, labels(("领取茶歇奖励", 960, 196), ("开启", 960, 981)))

    def capture(state):
        if recovers and world.now[0] >= 20:
            state.frame = reward

    state = drive(monkeypatch, world, unreadable, after_capture=capture)
    world.war.deadline = 60
    if recovers:
        assert world.war._tea(unreadable) is reward
    else:
        with pytest.raises(task.CurrencyWarsUnavailable, match="幕后茶歇持续未识别到可继续的控件"):
            world.war._play(unreadable)
    assert state.clicks == [(Page.TEA, (1534, 922))] * 2


@pytest.fixture
def treasury():
    image = CANVAS.copy()
    ImageDraw.Draw(image).rectangle((1303, 482, 1680, 540), fill="white")
    return Frame(image, labels(
        ("备战阶段", 323, 70), ("3-6", 322, 108), ("珠珠鱼宝库", 1047, 60),
        ("刷新宝库或者拿走全部奖励", 1046, 100), ("刷新", 1174, 510), ("全部拿走", 1492, 510),
        ("后台区域", 971, 576), ("开启宝库", 1816, 752), ("商店", 1624, 982),
    ))


@pytest.mark.parametrize("signals", (
    (("珠珠鱼宝库", 1047, 60),),
    (("珠珠鱼的幸运宝库！", 1047, 60),),
    (("刷新宝库或者拿走全部奖励", 1046, 100),),
    (("刷新", 1174, 510),),
))
def test_treasury_layers_take_priority_over_visible_board_controls(treasury, signals):
    background = treasury.texts((0, 542, 1920, 1080)) + treasury.texts(ui.BOARD_STAGE)
    background += labels(("前台区域", 974, 315))
    claim = labels(("全部拿走", 1492, 510))
    assert Frame(CANVAS, background).page is Page.BOARD
    assert Frame(treasury.image, background + claim + labels(*signals)).page is Page.TREASURY


def test_closing_shop_on_treasure_node_opens_and_claims_the_treasury(monkeypatch, world, treasury):
    common = labels(("备战阶段", 469, 46), ("2-6", 468, 77), ("6/6", 959, 262),
                    ("前台区域", 974, 315), ("后台区域", 976, 575), ("开启宝库", 1816, 752))
    shop = Frame(CANVAS, common + labels(("收起", 1624, 982), ("刷新", 1617, 486)))
    closed = Frame(CANVAS, common + labels(("商店", 1624, 982)))
    opened = Frame(treasury.image, tuple(
        replace(label, text="2-6") if label.text == "3-6" else label for label in treasury.labels
    ))
    next_node = Frame(CANVAS, labels(
        ("备战阶段", 469, 46), ("2-7", 468, 77), ("前台区域", 974, 315),
        ("后台区域", 976, 575), ("商店", 1624, 982), ("出战", 1816, 752),
    ))
    routes = {(shop, (1624, 982)): closed, (closed, (1816, 752)): opened, (opened, (1492, 510)): next_node}
    state = drive(monkeypatch, world, shop, lambda s, p: setattr(s, "frame", routes[s.frame, p]))

    assert shop.page == Page.SHOP
    assert closed.page == Page.BOARD
    assert world.war._play_step(shop) is closed
    assert world.war._finish_preparation(closed, board(stage="2-6", used=6, capacity=6)) is opened
    assert world.war._play_step(opened) is next_node
    assert state.clicks == [(Page.SHOP, (1624, 982)), (Page.BOARD, (1816, 752)), (Page.TREASURY, (1492, 510))]
    assert not state.keys


@pytest.mark.parametrize(("fault", "claim_attempts", "error"), (
    ("late_receipt", 1, None),
    ("lost_click", 2, None),
    ("unchanged", 2, task.CurrencyWarsUnavailable),
    ("missing_receipt", 1, task.CurrencyWarsUnavailable),
    ("deadline", 1, task.CurrencyWarsBudgetExceeded),
    ("stopped", 1, RunStopRequested),
))
def test_treasury_claim_during_takeover(monkeypatch, world, treasury, fault, claim_attempts, error):
    missing_button = Frame(treasury.image, tuple(label for label in treasury.labels if label.text != "全部拿走"))
    unknown = Frame(treasury.image, treasury.texts((0, 542, 1920, 1080)))
    result = Frame(CANVAS, labels(("对局胜利", 960, 233), ("返回货币战争", 960, 899)))
    lobby = Frame(CANVAS, labels(("入画奇航", 164, 79), ("开始货币战争", 1600, 972)))
    state = SimpleNamespace(frame=missing_button if fault == "late_receipt" else treasury, claims=0)
    claim_point = (1492, 510)
    monkeypatch.setattr(world.war, "_notify", Mock())
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    monkeypatch.setattr(task, "TASK_SECONDS", 45)

    def capture():
        if fault == "late_receipt":
            if state.frame is missing_button and world.now[0] >= 1:
                state.frame = treasury
            if state.frame is unknown and world.now[0] >= 14:
                state.frame = result
        return state.frame

    def click(point, *, press_duration):
        if state.frame is result and point == (960, 899):
            state.frame = lobby
            return True
        assert state.frame is treasury and point == claim_point
        state.claims += 1
        if fault in ("late_receipt", "missing_receipt"):
            state.frame = unknown
        if fault == "lost_click":
            if state.claims == 1:
                return False
            state.frame = result
        return True

    def locate(target, *_args, **_kwargs):
        point = tuple(round(value * scale) for value, scale in zip(target[:2], (1920, 1080)))
        if fault == "deadline" and state.claims == 1:
            world.now[0] = world.war.deadline
        return point

    def checkpoint():
        if fault == "stopped" and state.claims == 1:
            raise RunStopRequested()

    monkeypatch.setattr(world.war, "_capture", capture)
    world.auto.find_element.side_effect = locate
    world.auto.click_element_with_pos.side_effect = click
    task.pause_ctl.checkpoint.side_effect = checkpoint

    if error is None:
        assert world.war.start(resume=True)
        assert state.frame is lobby
    else:
        with pytest.raises(error) as raised:
            world.war.start(resume=True)
        if error is task.CurrencyWarsUnavailable:
            assert raised.value.preserve_game
            assert "珠珠鱼宝库" in str(raised.value)
            assert world.now[0] < task.TASK_SECONDS
        assert state.frame is (unknown if fault == "missing_receipt" else treasury)

    assert state.claims == claim_attempts
    assert [call.args[0] for call in world.auto.click_element_with_pos.call_args_list] == (
        [claim_point] * claim_attempts + ([(960, 899)] if error is None else [])
    )
    world.auto.press_key.assert_not_called()
    world.auto.drag_mouse.assert_not_called()


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
@pytest.mark.parametrize(("before_text", "consumed_text"), (
    ("跳过(2/2)", "跳过(1/2)"),
    ("跳过（2/2）", "跳过（1/2）"),
    ("跳过（2/2)", "跳过(1/2）"),
    ("跳过（ 2 ／ 2 ）", "跳过(1/2)"),
))
def test_start_advances_counted_skip_without_spending_again_when_the_count_changes(
        monkeypatch, world, before_text, consumed_text):
    stage, skip_point = "2-1", (1816, 751)
    common = (("备战阶段", 471, 46), (stage, 469, 78), ("商店", 1624, 982),
              ("前台区域", 974, 314), ("后台区域", 961, 576))
    def observed(text):
        return Frame.from_ocr(CANVAS, tuple(
            (((x - 10, y - 10), (x + 10, y - 10), (x + 10, y + 10), (x - 10, y + 10)), (caption, 0.99))
            for caption, x, y in (*common, (text, *skip_point))
        ))

    before, consumed = observed(before_text), observed(consumed_text)
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 260), ("返回货币战争", 960, 899))
    lobby = home()
    team = board(stage=stage)
    world.cfg.currencywars_strategy = "default"
    monkeypatch.setattr(world.war, "_settle_board", lambda f: f)
    monkeypatch.setattr(world.war, "_collect_preparation_rewards", lambda f: (f, True))
    monkeypatch.setattr(world.war, "_read_default_board", lambda f, **kw: (f, team))
    monkeypatch.setattr(world.war, "_equip", lambda f, _: f)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    receipt_at = None

    def click(state, point):
        nonlocal receipt_at
        if state.frame is before and point == skip_point:
            state.frame = consumed
            receipt_at = world.now[0] + 4
        else:
            assert state.frame is won and point == (960, 899)
            state.frame = lobby

    def capture(state):
        if state.frame is consumed and world.now[0] >= receipt_at:
            state.frame = won

    assert before.page is Page.BOARD and consumed.page is Page.BOARD
    state = drive(monkeypatch, world, before, click, capture)
    assert world.war.start(resume=True)
    assert state.clicks == [(Page.BOARD, skip_point), (Page.MATCH_RESULT, (960, 899))]


def test_shifted_board_during_shop_animation_is_not_ready():
    common = (("备战阶段", 472, 46), ("1-9", 472, 78), ("6/6", 960, 259),
              ("商店", 1624, 982), ("选择主角", 1817, 750), ("幕后茶歇", 1260, 92))
    shifted = Frame(CANVAS, labels(*common, ("前台区域", 975, 332), ("后台区域", 963, 584)))
    settled = Frame(CANVAS, labels(*common, ("前台区域", 975, 315), ("日后台区域", 963, 577)))
    assert shifted.page == Page.UNKNOWN
    assert settled.page == Page.BOARD


@pytest.mark.parametrize(("caption", "used", "extra", "expected"), [
    (("前台区域", 973, 316), 8, (), Page.BOARD),
    (("前台区", 961, 316), 8, (), Page.BOARD),
    (("前台区", 961, 334), 8, (), Page.UNKNOWN),
    (("前台区域", 973, 316), 7, (), Page.UNKNOWN),
    (("前台区域", 973, 316), 8, (("备战阶段", 950, 370),), Page.UNKNOWN),
    (("前台区域", 973, 316), 8, (("备战席已满，需要售卖备战区角色才可开启晶矿", 955, 299),), Page.UNKNOWN),
])
def test_board_recovers_an_obscured_row_caption_only_with_matching_layout(monkeypatch, caption, used, extra, expected):
    common = (("备战阶段", 470, 46), ("3-6", 470, 79), ("商店", 1624, 983), ("出战", 1819, 751))
    frame = Frame(CANVAS, labels(*common, caption, *extra))
    frame.__dict__["capacity"] = (used, 8)
    units = tuple(slot(zone, index, occupied=True) for zone in ("front", "back") for index in range(4))
    monkeypatch.setattr(frame, "field_slots", lambda: units)
    assert frame.page is expected


def test_deployment_accepts_the_verified_board_even_when_dance_covers_the_rear_caption(monkeypatch, world):
    common = (("备战阶段", 470, 46), ("3-6", 470, 79), ("商店", 1624, 983), ("出战", 1819, 751),
              ("前台区", 962, 316))
    source, destination = slot("bench", 3, FILLER), slot("back", 3)
    field = tuple(slot("front", i, occupied=True) for i in range(4)) + tuple(
        slot("back", i, occupied=True) for i in range(3)
    )
    after = Frame(CANVAS, labels(*common, ("后台", 934, 576)))
    after.__dict__["capacity"] = (8, 8)
    monkeypatch.setattr(after, "field_slots", lambda: (*field, replace(destination, occupied=True)))
    monkeypatch.setattr(after, "slot_occupied", lambda point: point == destination.point)
    before = page(Page.BOARD, stage="3-6", capacity=(7, 8))
    monkeypatch.setattr(before, "slot_occupied", lambda point: point == source.point)
    state = drive(monkeypatch, world, before)
    world.auto.drag_mouse.side_effect = lambda *args, **kwargs: setattr(state, "frame", after)
    team = board(*field, source, destination, stage="3-6", used=7, capacity=8)
    assert world.war._move(before, team, source, destination) is after
    world.auto.drag_mouse.assert_called_once()
    assert not state.clicks


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
@pytest.mark.parametrize("failure", ("population_ocr", "bench_template"))
def test_start_resumes_an_obscured_board_when_local_recognition_fails(monkeypatch, world, failure):
    from module.ocr import ocr

    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    for x in (605, 747, 889, 1031, 1173, 1315):
        draw.rectangle((x - 59, 598, x + 59, 731), outline=(78, 74, 113), width=2)
    draw.rectangle((715, 382, 745, 423), fill=(220, 184, 147))
    draw.rectangle((746, 382, 770, 423), fill=(93, 60, 11))
    board_texts = labels(("备战阶段", 470, 46), ("3-6", 470, 79), ("商店", 1624, 983),
                         ("出战", 1819, 751), ("前台区域", 973, 316), ("1/3", 960, 259))
    result = page(Page.MATCH_RESULT, ("挑战成功", 960, 230), ("返回货币战争", 958, 890))
    lobby = home()
    current = None
    clicks = []

    def click(point, **_):
        nonlocal current
        clicks.append(point)
        current = {(1819, 751): result, (958, 890): lobby}[point]
        return True

    template = ui.template

    def load_template(path):
        if failure == "bench_template" and path.endswith("s2_bench_deployment_lock.png"):
            raise FileNotFoundError(path)
        return template(path)

    recognizer = Mock(side_effect=RuntimeError("局部 OCR 推理失败")) if failure == "population_ocr" else Mock(
        return_value=[]
    )
    monkeypatch.setattr(ocr, "recognize_multi_lines", recognizer)
    monkeypatch.setattr(ui, "template", load_template)
    monkeypatch.setattr(world.war, "_capture", lambda: current or Frame(image, board_texts))
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (1, 2), False))
    monkeypatch.setattr(task, "TASK_SECONDS", 20)
    world.cfg.currencywars_strategy = "default"
    world.auto.click_element_with_pos.side_effect = click

    assert world.war.start(resume=True)
    assert world.war.result is True
    assert clicks == [(1819, 751), (958, 890)]
    assert world.now[0] < 20
    task.save_error_screenshot.assert_not_called()
    world.auto.drag_mouse.assert_not_called()
    if failure == "population_ocr":
        assert recognizer.call_count > 1


def test_unreadable_reward_close_template_keeps_a_possible_overlay_unconfirmed(monkeypatch):
    frame = Frame(CANVAS, labels(("获得物品", 960, 300), ("入画奇航", 145, 75),
                                 ("开始货币战争", 1600, 940)))
    monkeypatch.setattr(frame, "match", Mock(side_effect=FileNotFoundError("click_close.png")))
    assert frame.page == Page.UNKNOWN


def test_halo_avoids_basic_attack_priority_and_limits_extra_difficulty():
    f = Frame(CANVAS, labels(("乱披风拳法", 420, 435), ("普攻伤害增幅", 415, 510),
                             ("闪耀蓝星", 1490, 436), ("获得15%前/后台强度", 1496, 542),
                             ("敌人难度+3", 1499, 722)))
    assert f.halo_effect() is None
    assert f.halo_effect(max_difficulty=2) is None
    assert f.halo_effect(max_difficulty=3)[1:] == (1, f.find("闪耀蓝星"))


def test_halo_requires_the_card_title_within_its_title_band():
    title = ("毒药专家", 420, 435)
    other = (("鸟", 420, 402), ("额外受到真实伤害", 420, 546))
    f = Frame(CANVAS, labels(title, *other))
    assert f.halo_effect()[2] == f.halo_title_label(0)
    assert f.halo_effect()[2].text == title[0]
    assert Frame(CANVAS, labels(*other)).halo_effect() is None


def test_halo_refresh_uses_count_and_coins_despite_effect_description_ocr_variation(monkeypatch, world):
    controls = (("刷新", 468, 770), ("自我拷贝·过载", 421, 434), ("闭关", 1486, 434))
    before = page(Page.HALO, *controls, ("1刷新还剩6次", 958, 134), ("所需节占数", 1535, 747), halo_gold=38)
    ready = page(Page.HALO, *controls, ("1刷新还剩6次", 958, 134), ("所需共占数", 1535, 747), halo_gold=38)
    updated_counters = page(Page.HALO, *controls, ("1刷新还剩5次", 958, 134), halo_gold=37)
    after = page(Page.HALO, ("1刷新还剩5次", 958, 134), ("前台专家", 419, 433), halo_gold=37)
    updating = iter((updated_counters, after))

    def capture(s):
        if s.frame is before:
            s.frame = ready
        elif s.clicks:
            s.frame = next(updating, s.frame)

    state = drive(monkeypatch, world, before, after_capture=capture)
    assert world.war._refresh_halo(before, before.halo_refresh_status()) is after
    assert state.clicks == [(Page.HALO, (468, 770))]


@pytest.mark.parametrize(("previous_status", "old_balance"), (("1刷新还剩1次", 29), ("后续刷新费用2", 30)))
def test_halo_refresh_handles_discount_to_regular_price(monkeypatch, world, previous_status, old_balance):
    before = page(Page.HALO, ("刷新", 1552, 774), ("社交达人", 1480, 435), (previous_status, 953, 135),
                  halo_gold=old_balance)
    after = page(Page.HALO, ("如履添翼", 1480, 436), ("后续刷新费用2", 951, 135), halo_gold=28)
    state = drive(monkeypatch, world, before, lambda s, _: setattr(s, "frame", after))
    assert world.war._refresh_halo(before, before.halo_refresh_status(), 1) is after
    assert state.clicks == [(Page.HALO, (1552, 774))]


@pytest.mark.parametrize(("gold", "status", "after_status", "cost"), (
    (0, "免费刷新还剩2次", "免费刷新还剩1次", 0),
    (4, "0刷新还剩1次", "1刷新还剩6次", 0),
    (5, "1刷新还剩2次", None, 1),
    (6, "1刷新还剩2次", "1刷新还剩1次", 1),
    (6, "后续刷新费用2", None, 2),
    (7, "后续刷新费用2", "后续刷新费用2", 2),
    (4, "0刷新还剩0次", None, 0),
    (None, "0刷新还剩1次", None, 0),
))
def test_halo_applies_the_gold_reserve_only_to_confirmed_paid_refreshes(
        monkeypatch, world, gold, status, after_status, cost):
    world.war.halo_candidate = halo_selection(slot("front", 0, CORE))
    right = ("闭关", 1480, 435)
    refresh = ("刷新", 468, 770)
    before = page(Page.HALO, ("乱披风拳法", 420, 435), right, refresh, (status, 958, 134), halo_gold=gold)
    after = page(Page.BOARD)
    routes = {}
    frames = [before]
    if after_status is not None:
        effects = (("前台专家", 420, 435), ("提高前台强度", 420, 545), right, (after_status, 958, 134))
        rolled = page(Page.HALO, *effects, halo_gold=gold - cost)
        chosen = page(Page.HALO, *effects, ("确认", 960, 948), halo_gold=gold - cost)
        monkeypatch.setattr(chosen, "halo_effect_selected", lambda index: index == 0)
        frames.extend((rolled, chosen))
        routes = {(before, refresh[1:]): rolled, (rolled, (420, 435)): chosen, (chosen, (960, 948)): after}
    match_halo_at(monkeypatch, frames, ui.HALO_TARGET)
    state = drive(monkeypatch, world, before, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    if after_status is None:
        routes.update({(before, right[1:]): before, (before, (969, 954)): after})
        assert world.war._halo(before) is after
        assert state.clicks == [(Page.HALO, right[1:]), (Page.HALO, (969, 954))]
    else:
        assert world.war._halo(before) is after
        assert state.clicks == [(Page.HALO, point) for point in (refresh[1:], (420, 435), (960, 948))]


@pytest.mark.parametrize("outcome", ("exhausted", "extra_credit", "price_changed", "unexpected_charge", "no_effect"))
def test_free_halo_refresh_uses_a_verified_quota_and_never_repeats_an_uncertain_charge(monkeypatch, world, outcome):
    refresh = ("刷新", 468, 770)
    title = ("闭关", 420, 435)
    before = page(Page.HALO, refresh, title, ("免费刷新还剩1次", 958, 134), halo_gold=3)
    gold_after = {"extra_credit": 9, "unexpected_charge": 2}.get(outcome, 3)
    after = page(Page.HALO, refresh, ("前台专家", 420, 435), ("免费刷新还剩0次", 958, 134),
                 halo_gold=gold_after)
    state = drive(monkeypatch, world, before,
                  lambda s, _: setattr(s, "frame", after) if outcome != "no_effect" else None)
    if outcome == "price_changed":
        state.frame = page(Page.HALO, refresh, title, ("后续刷新费用2", 958, 134), halo_gold=3)
        with pytest.raises(task.CurrencyWarsActionUnready, match="已尝试 0 次"):
            world.war._refresh_halo(before, before.halo_refresh_status())
        assert state.clicks == []
    elif outcome == "unexpected_charge":
        with pytest.raises(task.CurrencyWarsError, match="已尝试 1 次"):
            world.war._refresh_halo(before, before.halo_refresh_status())
        assert state.clicks == [(Page.HALO, refresh[1:])]
    elif outcome == "no_effect":
        with pytest.raises(task.CurrencyWarsReceiptTimeout, match="已尝试 1 次"):
            world.war._refresh_halo(before, before.halo_refresh_status())
        assert state.clicks == [(Page.HALO, refresh[1:])]
    else:
        assert world.war._refresh_halo(before, before.halo_refresh_status()) is after
        assert state.clicks == [(Page.HALO, refresh[1:])]


def test_halo_reads_the_real_free_caption_and_rejects_conflicting_quotes():
    free = ("免费刷新还剩6次", 960, 136)
    numeric = ("0刷新还剩6次", 961, 140)
    paid = ("后续刷新费用2", 951, 132)
    assert Frame(CANVAS, labels(free)).halo_refresh_status() == (0, 6)
    assert Frame(CANVAS, labels(free, numeric)).halo_refresh_status() == (0, 6)
    assert Frame(CANVAS, labels(free, paid)).halo_refresh_status() is None
    assert Frame(CANVAS, labels(free, ("1刷新还剩6次", 957, 132))).halo_refresh_status() is None


def test_halo_accepts_observed_lucky_hit_or_safe_two_star_shop_effect():
    left = ("光环辐射", 420, 434)
    right = ("未来增援", 1490, 434)
    f = Frame(CANVAS, labels(left, ("提供20%幸运一击率", 419, 544),
                             right, ("商店内概率刷出2星的该角色", 1470, 524)))
    assert f.halo_effect()[2].text == "光环辐射"
    g = Frame(CANVAS, labels(left, ("敌人难度+5", 420, 715),
                             right, ("商店内概率刷出2星的该角色", 1470, 524)))
    assert g.halo_effect()[2].text == "未来增援"


def test_halo_uses_a_safe_support_effect_when_paid_refresh_would_spend_the_reserve(monkeypatch, world):
    world.war.halo_candidate = halo_selection(slot("front", 0, CORE))
    cards = (("守阵者", 415, 434), ("获得20%治疗强度和护盾强度，分摊伤害。", 421, 528),
             ("黑洞引力", 1491, 434), ("施放终结技后，使战斗倒计时延后10行动值。", 1501, 530),
             ("1刷新还剩6次", 958, 134), ("刷新", 401, 771))
    before = page(Page.HALO, *cards, halo_gold=4)
    selected = page(Page.HALO, *cards, halo_gold=4)
    match_halo_at(monkeypatch, (before, selected), ui.HALO_TARGET)
    after = page(Page.BOARD)
    assert before.halo_effect() is None
    assert before.halo_effect(allow_support=True)[2].text == "黑洞引力"
    routes = {(before, (1491, 434)): selected, (selected, (969, 954)): after}
    state = drive(monkeypatch, world, before, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    assert world.war._halo(before) is after
    assert state.clicks == [(Page.HALO, (1491, 434)), (Page.HALO, (969, 954))]


@pytest.mark.parametrize("size", (32, 38, 52))
def test_existing_halo_requires_cyan_marker_in_its_own_slot(size):
    image = CANVAS.copy()
    asset = Image.open("assets/images/screen/currency_wars/s2_halo_assigned.png")
    image.paste(asset.resize((size, size)), (1030 - size // 2, 317 - size // 2))
    f = Frame(image, ())
    assert f.assigned_halo((1030, 405))
    assert not f.assigned_halo((888, 405))


def test_forced_overflow_reserves_prioritize_a_deployed_duplicate_and_keep_core():
    ling = model.Unit("灵砂", True, True, 2)
    topaz = model.Unit("托帕&账账", True, True, 2)
    b = board(slot("front", 0, ling), slot("bench", 0, topaz), slot("bench", 1, ling),
              slot("bench", 2, CORE), slot("bench", 3, model.Unit("星神★阿哈", True, False, 2)))
    assert shop_rules.overflow_reserves(b) == (b.slots[2], b.slots[1])


def test_overflow_does_not_count_a_red_locked_slot_as_a_character():
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    for x in range(1144, 1202, 4):
        draw.rectangle((x, 636, x + 1, 696), fill=(121, 40, 75))
    f = Frame(image, labels(("备战席已满，请出售角色或提升等级", 960, 535)))
    assert f.bench_overflow
    assert not f.slot_occupied((1173, 667))


@pytest.mark.parametrize("known_name", (True, False))
def test_replacement_prompt_preserves_first_halo(monkeypatch, world, known_name):
    dialog = Frame(CANVAS, labels(("是否替换该角色原有光环？", 960, 506), ("取消", 763, 672),
                                 ("确认", 1192, 672)))
    assert dialog.page == Page.HALO_REPLACE
    selection = page(Page.HALO)
    target = slot("front", 0, CORE if known_name else None, occupied=True)
    world.war.halo_candidate = halo_selection(target)
    key = target.unit.name if known_name else (world.war.halo_candidate.stage, target.point)
    state = drive(monkeypatch, world, dialog, lambda s, _: setattr(s, "frame", selection))
    assert world.war._cancel_halo_replacement(dialog) == selection
    assert state.clicks == [(Page.HALO_REPLACE, (763, 672))]
    assert key in world.war.halo_excluded


@pytest.mark.parametrize(("kind", "next_kind", "close_point"), (
    (Page.BLACK_MARKET, Page.BOARD, (12, 12)),
    (Page.HALO_REPLACE, Page.HALO, (763, 672)),
))
@pytest.mark.parametrize("disappears", (True, False))
def test_event_overlay_tries_escape_once_when_safe_close_has_no_receipt(
        monkeypatch, world, kind, next_kind, close_point, disappears):
    overlay = page(kind, ("取消", 763, 672))
    after = page(next_kind, stage="3-4")
    state = drive(monkeypatch, world, overlay)

    def escape(key):
        state.keys.append((state.frame.page, key))
        if disappears:
            state.frame = after

    world.auto.press_key.side_effect = escape
    if disappears:
        assert world.war._play_step(overlay) is after
    else:
        with pytest.raises(task.CurrencyWarsUnavailable, match="已保留当前现场"):
            world.war._play_step(overlay)
    assert state.clicks == [(kind, close_point)] * 2
    assert state.keys == [(kind, "esc")]


@pytest.mark.parametrize("role", ("前台", "后台", "前后台", "日前台", "日后台", "日前后台"))
def test_halo_detail_accepts_role_with_icon_text(role):
    frame = Frame(CANVAS, labels(("刻律德菈", 876, 205), (role, 868, 243), ("角色详情", 960, 966)))
    assert frame.page == Page.HALO_DETAIL


@pytest.mark.parametrize("entries", (
    (("日后台", 868, 243),),
    (("日后台", 868, 243), ("角色详情", 147, 954)),
    (("日后台", 868, 243), ("查看角色详情", 960, 966)),
    (("辅助", 868, 243), ("角色详情", 960, 966)),
))
def test_halo_detail_requires_role_and_centered_button(entries):
    assert Frame(CANVAS, labels(*entries)).page != Page.HALO_DETAIL


@pytest.mark.parametrize("from_fallback", (False, True))
def test_halo_confirms_name_when_center_art_does_not_match(monkeypatch, world, from_fallback):
    sunday = model.Unit("星期日", True, True, 1)
    target = slot("front", 3, sunday)
    source = ui.HALO_FRONT[3]
    if not from_fallback:
        world.war.halo_candidate = halo_selection(target)
    title = ("强化激素", 1480, 436)
    effects = (title, ("获得40%伤害增幅", 1460, 529), ("全勤底薪", 420, 436),
               ("敌人难度+3", 430, 722))
    empty = page(Page.HALO, *effects)
    filled = page(Page.HALO, *effects, ("尚未选择主角光环", 954, 890), ("角色详情", 147, 954))
    settled = page(Page.HALO, *effects, ("尚未选择主角光环", 954, 890), ("角色详情", 147, 954))
    settled.image = CANVAS.copy()
    ImageDraw.Draw(settled.image).rectangle(ui.HALO_TARGET_FACE, fill=(202, 178, 108))
    detail = Frame(CANVAS, labels(("星期日", 862, 203), ("前后台", 890, 243), ("角色详情", 962, 967)))
    selected = page(Page.HALO, *effects, ("确认", 968, 953))
    selected.image = settled.image.copy()
    after = page(Page.BOARD)
    match_halo_at(monkeypatch, (empty, filled, settled, selected), source)
    monkeypatch.setattr(selected, "halo_effect_selected", lambda index: index == 1)
    routes = {
        (filled, (147, 954)): detail,
        (detail, (1863, 65)): settled,
        (settled, (1480, 436)): selected,
        (selected, (968, 953)): after,
    }
    initial = empty
    if from_fallback:
        initial = page(Page.BOARD, ("选择主角", 1818, 750), stage="2-1")
        routes[initial, (1818, 750)] = empty
        named_board = board(target, stage=initial.stage)
        unnamed = replace(target, unit=replace(target.unit, name="前台第 4 格角色"))
        detailed_read = Mock(return_value=(initial, named_board))
        monkeypatch.setattr(world.war, "_read_board", detailed_read)
        monkeypatch.setattr(world.war, "_read_default_board",
                            Mock(return_value=(initial, board(unnamed, stage=initial.stage))))
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    world.auto.drag_mouse.side_effect = lambda *a, **k: setattr(state, "frame", filled) or True
    if from_fallback:
        assert world.war._advance_existing_team() is empty
    assert world.war._halo(empty) is after
    if from_fallback:
        detailed_read.assert_called_once_with(initial, front_only=True)
    assert world.auto.drag_mouse.call_count == 1
    offset = int(from_fallback)
    assert state.clicks[offset:offset + 2] == [(Page.HALO, (147, 954)), (Page.HALO_DETAIL, (1863, 65))]


@pytest.mark.parametrize("outcome", ("selected", "unchanged", "wrong_employee", "unread_name"))
def test_halo_reselects_after_the_previous_employee_is_retained(monkeypatch, world, outcome):
    target = slot("front", 2, model.Unit("花火", True, False, 2))
    source = ui.HALO_FRONT[target.index]
    world.war.halo_candidate = halo_selection(target)
    effects = (("前台专家", 425, 437), ("获得40%伤害增幅", 411, 532),
               ("乱披风拳法", 1481, 437), ("角色详情", 147, 954), ("返回备战界面", 1772, 66))
    previous = page(Page.HALO, *effects, ("确认", 968, 953))
    current = page(Page.HALO, *effects, ("尚未选择主角光环", 954, 890))
    chosen = page(Page.HALO, *effects, ("确认", 968, 953))
    current.image = CANVAS.copy()
    ImageDraw.Draw(current.image).rectangle(ui.HALO_TARGET_FACE, fill=(186, 93, 124))
    chosen.image = current.image.copy()
    name = target.unit.name if outcome == "selected" else "星期日"
    old_detail = page(Page.HALO_DETAIL, (CORE.name, 862, 203))
    new_detail = page(Page.HALO_DETAIL) if outcome == "unread_name" else page(Page.HALO_DETAIL, (name, 862, 203))
    after = page(Page.BOARD)
    preview = page(Page.BOARD, ("返回主角选择", 1788, 66), stage="2-7")
    match_halo_at(monkeypatch, (previous, current, chosen), source)
    monkeypatch.setattr(previous, "halo_effect_selected", lambda index: index == 1)
    monkeypatch.setattr(chosen, "halo_effect_selected", lambda index: index == 0)
    routes = {
        (previous, (147, 954)): old_detail,
        (old_detail, (1863, 65)): previous,
        (current, (147, 954)): new_detail,
        (current, (1772, 66)): preview,
        (new_detail, (1863, 65)): current,
        (current, (425, 437)): chosen,
        (chosen, (968, 953)): after,
    }
    state = drive(monkeypatch, world, previous, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    if outcome != "unchanged":
        world.auto.drag_mouse.side_effect = lambda *a, **k: setattr(state, "frame", current) or True
    details = [(Page.HALO, (147, 954)), (Page.HALO_DETAIL, (1863, 65))]
    if outcome in ("selected", "unread_name"):
        assert world.war._halo(previous) is after
        assert state.clicks == details * 2 + [(Page.HALO, (425, 437)), (Page.HALO, (968, 953))]
        assert world.auto.drag_mouse.call_count == 1
    elif outcome == "unchanged":
        with pytest.raises(task.CurrencyWarsError, match="主角光环未确认放入角色"):
            world.war._halo(previous)
        assert state.clicks == details
        assert world.auto.drag_mouse.call_count == 3
    else:
        assert world.war._halo(previous) is preview
        assert state.clicks == details * 2 + [(Page.HALO, (1772, 66))]
        assert world.auto.drag_mouse.call_count == 1


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_halo_sees_the_landed_portrait_even_if_the_caption_is_unreadable(monkeypatch, world):
    world.war.halo_candidate = halo_selection(slot("front", 0, CORE))
    effects = (("前台专家", 420, 436), ("获得40%伤害增幅", 420, 532))
    empty = page(Page.HALO, *effects)
    landed = page(Page.HALO, *effects)
    landed.image = CANVAS.copy()
    ImageDraw.Draw(landed.image).rectangle((944, 421, 980, 461), fill=(210, 165, 150))
    match_halo_at(monkeypatch, (empty, landed), ui.HALO_FRONT[0])
    returned = page(Page.BOARD)

    def click(state, point):
        assert state.frame is landed
        if point == (969, 954):
            state.frame = returned

    state = drive(monkeypatch, world, empty, click)
    world.auto.drag_mouse.side_effect = lambda *a, **k: setattr(state, "frame", landed) or True
    assert world.war._halo(empty) is returned
    assert world.auto.drag_mouse.call_count == 1
    assert state.clicks == [(Page.HALO, (420, 436)), (Page.HALO, (969, 954))]


@pytest.mark.parametrize(("entry", "outcome"), (
    ("single", "resampled"), ("loop", "resampled"), ("takeover", "resampled"), ("daily", "resampled"),
    ("takeover", "fixed"), ("takeover", "unavailable"), ("takeover", "budget"), ("takeover", "stopped"),
))
def test_halo_recovers_from_an_ambiguous_portrait_in_the_same_run(monkeypatch, world, entry, outcome):
    stage = "2-7"
    front, backup = slot("front", 0, CORE), slot("front", 1, FILLER)
    team = board(front, backup, stage=stage)
    rng = np.random.default_rng(1373)
    old, fresh, alternate = rng.integers(24, 232, size=(3, 61, 60, 3), dtype=np.uint8)
    open_point, back_point, effect_point, confirm_point = (1790, 66), (1772, 66), (420, 436), (969, 954)

    def preview(portrait):
        f = page(Page.BOARD, ("返回主角选择", *open_point), stage=stage, capacity=(2, 4), gold=3)
        f.image = CANVAS.copy()
        for (x, y), card in ((front.point, portrait), (backup.point, alternate)):
            f.image.paste(Image.fromarray(card), (x - 30, y - 31))
        return f

    def halo(first, second, *, placed=None):
        captions = labels(("选择一个角色获得主角光环", 960, 90), ("返回备战界面", *back_point),
                          ("前台专家", *effect_point), ("获得40%伤害增幅", 420, 532))
        image = CANVAS.copy()
        for (x, y), portrait in zip((*ui.HALO_FRONT[:2], ui.HALO_TARGET), (first, second, placed)):
            if portrait is not None:
                tile = ui.cv2.resize(portrait.astype(np.float32), (42, 46), interpolation=ui.cv2.INTER_AREA)
                image.paste(Image.fromarray(tile.astype(np.uint8)), (x - 21, y - 23))
        return Frame(image, captions)

    before, reread = preview(old), preview(fresh)
    ambiguous, correct = halo(old, old), halo(fresh, alternate)
    landed = halo(fresh, alternate, placed=fresh if outcome == "resampled" else alternate)
    result = page(Page.MATCH_RESULT, ("对局胜利", 962, 241), ("返回货币战争", 962, 893))
    lobby, modes, ready = home(), mode(("进入标准博弈", 1638, 960)), rank()
    routes = {(lobby, (1600, 972)): modes, (modes, (1638, 960)): ready, (ready, (1680, 965)): before,
              (result, (962, 893)): lobby, (before, open_point): ambiguous,
              (reread, open_point): correct, (landed, effect_point): landed, (landed, confirm_point): result}
    visited = []
    drags = []

    def read_board(f, *, front_only):
        assert front_only
        visited.append(f)
        return f, team

    def click(state, point):
        if state.frame is ambiguous and point == back_point:
            state.frame = reread if visited and outcome == "resampled" else before
        else:
            if state.frame is landed:
                expected = backup if outcome == "fixed" else front
                assert world.war.halo_candidate.cards[0][0] == expected
            state.frame = routes[state.frame, point]

    def drag(start, end, **_):
        assert tuple(round(p * size) for p, size in zip(end, (1920, 1080))) == ui.HALO_TARGET
        drags.append(tuple(round(p * size) for p, size in zip(start, (1920, 1080))))
        if outcome == "budget":
            world.now[0] = world.war.deadline
        elif outcome == "stopped":
            task.pause_ctl.checkpoint.side_effect = RunStopRequested
        elif outcome == "resampled" or (outcome == "fixed" and len(drags) == 2):
            state.frame = landed
        return True

    state = drive(monkeypatch, world, ambiguous if entry == "takeover" else lobby, click)
    monkeypatch.setattr(world.war, "_read_board", read_board)
    monkeypatch.setattr(world.war, "get_reward",
                        lambda f: (f, (18000 if world.war.result else 0, 18000), False))
    monkeypatch.setattr(landed, "halo_effect_selected", lambda i: i == 0 and (Page.HALO, effect_point) in state.clicks)
    world.auto.drag_mouse.side_effect = drag

    if entry == "daily":
        from tasks.daily import daily

        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        assert daily.Daily._run_currency_wars()
    elif outcome in ("resampled", "fixed"):
        assert world.war.start(resume=entry == "takeover", loop=entry == "loop")
    else:
        errors = {"unavailable": task.CurrencyWarsUnavailable, "budget": task.CurrencyWarsBudgetExceeded,
                  "stopped": RunStopRequested}
        with pytest.raises(errors[outcome]):
            world.war.start(resume=True)

    back_count = (1 if outcome == "resampled" else 2) + (entry == "takeover")
    assert state.clicks.count((Page.HALO, back_point)) == back_count
    assert visited == ([before, reread] if outcome == "resampled" else [before] * 3)
    assert drags == list(ui.HALO_FRONT[:2 if outcome in ("fixed", "unavailable") else 1])
    finished = outcome in ("resampled", "fixed")
    submissions = [point for page_, point in state.clicks if page_ == Page.HALO and point != back_point]
    assert submissions == ([effect_point, confirm_point] if finished else [])
    assert state.frame is (lobby if finished else ambiguous)
    assert task.save_error_screenshot.call_count == (outcome in ("unavailable", "budget"))


def mentor_dialog(candidates, *, selected=False, read_names=True, read_confirm=True, confirm_y=493, warning=False):
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    entries = [("从师", 960, 66), ("请选择1名角色作为师父，受益于其羁绊效果", 960, 103),
               ("备战阶段", 291, 75), ("1-9", 291, 108), ("商店", 1620, 982), ("出战", 1818, 750)]
    card_shift = round((confirm_y - 493) * 0.58)
    for name, x in candidates:
        draw.rectangle((x - 78, 294 + card_shift, x + 77, 316 + card_shift), fill=(37, 151, 170))
        if read_names:
            entries.append((name, x, 331 + card_shift))
    if read_confirm:
        entries.append(("确认选择", 1492, confirm_y))
    if warning and not selected:
        entries.append(("请选择一名角色", 1492, confirm_y - 53))
    draw.rectangle((1359, confirm_y - 19, 1625, confirm_y + 19),
                   fill=(233, 227, 206) if selected else (111, 111, 111))
    if not selected:
        # 未选中时仍显示白色按钮文案，点亮与否由文字两侧的底色决定。
        draw.rectangle((1450, confirm_y - 8, 1534, confirm_y + 8), fill=(235, 235, 235))
    return Frame(image, labels(*entries))


@pytest.mark.parametrize(("names", "centers", "read_names"), (
    (("忘归人", "大丽花", "火花", "罗刹"), (605, 836, 1065, 1299), False),
    (("火花", "绯英", "星神★阿哈", "真珠", "星期日"), (383, 637, 890, 1143, 1394), True),
))
def test_halo_mentor_reads_the_visible_cards_and_the_enabled_confirm(names, centers, read_names):
    candidates = tuple(zip(names, centers))
    frame = mentor_dialog(candidates, read_names=read_names)
    assert frame.page == Page.HALO_MENTOR
    assert frame.action_context == (Page.HALO_MENTOR, None, None)
    assert tuple(card.point[0] for card in frame.mentor_candidates) == centers
    assert tuple(card.text for card in frame.mentor_candidates) == (names if read_names else ("候选角色",) * len(names))
    assert frame.mentor_confirm() is None

    selected = mentor_dialog(candidates, selected=True, read_confirm=False)
    assert selected.page == Page.HALO_MENTOR
    assert ui.point(selected.mentor_confirm()) == (1492, 493)

    effect = Frame(CANVAS, labels(("选择一个角色获得主角光环", 960, 90), ("从师", 420, 436),
                                 ("使角色受益于师父的非独立羁绊效果", 420, 536)))
    assert effect.page == Page.HALO


@pytest.mark.parametrize("confirm_y", (493, 537))
def test_halo_mentor_falls_back_on_both_layouts_without_names_or_confirm_ocr(confirm_y):
    candidates = (("流萤", 544), ("景元", 825), ("长夜月", 1105), ("爻光", 1387), ("瓦尔特", 1616))
    frame = mentor_dialog(candidates, read_names=False, read_confirm=False, confirm_y=confirm_y, warning=True)
    assert frame.page == Page.HALO_MENTOR
    assert frame.mentor_confirm() is None
    assert [(card.text, card.point[0]) for card in frame.mentor_candidates] == [
        ("候选角色", x) for _, x in candidates
    ]

    selected = mentor_dialog(candidates, selected=True, read_names=False, read_confirm=False, confirm_y=confirm_y)
    assert selected.page == Page.HALO_MENTOR
    assert ui.point(selected.mentor_confirm()) == (1492, confirm_y)
    assert [card.point[0] for card in selected.mentor_candidates] == [x for _, x in candidates]


@pytest.mark.parametrize("entry", ("single", "loop", "daily"))
def test_halo_mentor_waits_through_intermediate_board_and_recovers_missing_inputs(monkeypatch, world, entry):
    stage = "1-9"
    choose, effect, submit, fight = (1818, 750), (420, 436), (969, 954), (1818, 750)
    before = page(Page.BOARD, ("选择主角", *choose), stage=stage)
    team = board(slot("front", 0, CORE), stage=stage)
    halo = page(Page.HALO, ("从师", *effect), ("受益于其羁绊效果", 420, 537), ("乱披风拳法", 1490, 436))
    match_halo_at(monkeypatch, (halo,), ui.HALO_TARGET)
    transient = page(Page.BOARD, ("出战", *fight), stage=stage)
    names = (("火花", 383), ("绯英", 637), ("星神★阿哈", 890), ("真珠", 1143), ("星期日", 1394))
    mentor = mentor_dialog(names, read_names=False)
    selected = mentor_dialog(names, selected=True, read_confirm=False)
    ready = page(Page.BOARD, ("出战", *fight), stage=stage)
    result = page(Page.MATCH_RESULT, ("对局胜利", 962, 241), ("返回货币战争", 962, 893))
    lobby, modes, rank_page = home(), mode(("进入标准博弈", 1638, 960)), rank()
    routes = {(lobby, (1600, 972)): modes, (modes, (1638, 960)): rank_page,
              (rank_page, (1680, 965)): before, (before, choose): halo, (halo, effect): halo,
              (halo, submit): transient, (ready, fight): result, (result, (962, 893)): lobby}
    first, second = (card.point for card in mentor.mentor_candidates[:2])
    confirm = (1492, 493)
    reveal_at = None
    misses = []
    prepared = []

    def prepare(frame):
        prepared.append(frame)
        if frame is before:
            return world.war._enter_autonomous_halo(frame, team)
        assert frame is ready
        return advance_test_board(world, frame)

    def click(state, point):
        nonlocal reveal_at
        if state.frame is mentor:
            if point == first:
                misses.append(point)
                return False
            assert point == second
            state.frame = selected
        elif state.frame is selected:
            assert point == confirm
            if point not in misses:
                misses.append(point)
                return False
            state.frame = ready
        else:
            state.frame = routes[state.frame, point]
            if state.frame is transient:
                reveal_at = world.now[0] + 1.2

    def capture(state):
        if state.frame is transient and world.now[0] >= reveal_at:
            state.frame = mentor

    state = drive(monkeypatch, world, lobby, click, capture)
    monkeypatch.setattr(halo, "halo_effect_selected", lambda i: i == 0 and (Page.HALO, effect) in state.clicks)
    monkeypatch.setattr(world.war, "_run_autonomous_prepare", prepare)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (
        f, (18000 if world.war.result else 15000, 18000), False))

    if entry == "daily":
        from tasks.daily import daily

        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        assert daily.Daily._run_currency_wars()
    else:
        assert world.war.start(loop=entry == "loop")
    assert prepared == [before, ready]
    assert state.clicks[3:] == [(Page.BOARD, choose), (Page.HALO, effect), (Page.HALO, submit),
                                (Page.HALO_MENTOR, first), (Page.HALO_MENTOR, second),
                                (Page.HALO_MENTOR, confirm), (Page.HALO_MENTOR, confirm),
                                (Page.BOARD, fight), (Page.MATCH_RESULT, (962, 893))]
    assert state.frame is lobby and world.war.result is True
    assert world.war._loop_matches == (1 if entry == "loop" else 0)


@pytest.mark.parametrize("entry", ("single", "loop", "takeover", "daily"))
@pytest.mark.parametrize("portrait_matches", (True, False))
def test_second_halo_uses_occupied_front_slot_when_name_is_unreadable(monkeypatch, world, entry, portrait_matches):
    stage, choose = "2-5", (1816, 751)
    option, confirm, finish = (420, 436), (969, 954), (960, 899)
    holder = slot("front", 0, replace(CORE, has_halo=True))
    unnamed = slot("front", 1, occupied=True)
    team = board(holder, unnamed, stage=stage, used=2, capacity=2, gold=0)
    before = page(Page.BOARD, ("选择主角", *choose), stage=stage, capacity=(2, 2))
    ready = page(Page.BOARD, ("出战", *choose), stage=stage, capacity=(2, 2))
    for f in (before, ready):
        monkeypatch.setattr(f, "assigned_halo", lambda point: point == holder.point)
        monkeypatch.setattr(f, "slot_occupied", lambda point: point in (holder.point, unnamed.point))
    effect = (("前台专家", *option), ("获得40%伤害增幅", 420, 537), ("乱披风拳法", 1490, 436))
    empty = page(Page.HALO, *effect)
    placed = page(Page.HALO, *effect, ("确认", *confirm))
    placed.image = CANVAS.copy()
    x1, y1, x2, y2 = ui.HALO_TARGET_FACE
    ImageDraw.Draw(placed.image).rectangle((x1, y1, (x1 + x2) // 2, y2), fill=(186, 93, 124))
    assert not empty.halo_target_present() and placed.halo_target_present()
    match_halo_at(monkeypatch, (empty, placed), ui.HALO_FRONT[1] if portrait_matches else None)
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 260), ("返回货币战争", *finish))
    lobby, modes = home(), mode(("进入超频博弈", 1638, 960))
    rank_page = page(Page.RANK, ("开始对局", 1680, 965), rank_mode="overclock", enemy_rank=1, lowest_rank=True)
    world.cfg.currencywars_type = "overclock"
    world.cfg.currencywars_rank_difficulty = "lowest"
    routes = {(lobby, (1600, 972)): modes, (modes, (1638, 960)): rank_page,
              (rank_page, (1680, 965)): before, (before, choose): empty, (placed, option): placed,
              (placed, confirm): ready, (ready, choose): won, (won, finish): lobby}
    state = drive(monkeypatch, world, before if entry == "takeover" else lobby,
                  lambda s, point: setattr(s, "frame", routes[s.frame, point]))

    def drag(start, end, **_):
        assert (start, end) == tuple((x / 1920, y / 1080) for x, y in (ui.HALO_FRONT[1], ui.HALO_TARGET))
        state.frame = placed
        return True

    monkeypatch.setattr(placed, "halo_effect_selected", lambda i: i == 0 and (Page.HALO, option) in state.clicks)
    world.auto.drag_mouse.side_effect = drag
    monkeypatch.setattr(world.war, "_settle_board", lambda f: f)
    monkeypatch.setattr(world.war, "_collect_preparation_rewards", lambda f: (f, True))
    mock_lineup_board(monkeypatch, world, team, before, ready)
    monkeypatch.setattr(world.war, "_equip", lambda f, _: f)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (
        f, (18000 if world.war.result else 15000, 18000), False))
    if entry == "daily":
        from tasks.daily import daily

        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        assert daily.Daily._run_currency_wars()
    else:
        assert world.war.start(resume=entry == "takeover", loop=entry == "loop")
    assert state.frame is lobby and world.war.result is True
    assert world.war._loop_matches == (1 if entry == "loop" else 0)
    assert world.auto.drag_mouse.call_count == 1
    assert not state.keys
    assert state.clicks[-5:] == [(Page.BOARD, choose), (Page.HALO, option), (Page.HALO, confirm),
                                 (Page.BOARD, choose), (Page.MATCH_RESULT, finish)]


def test_halo_mentor_takeover_confirms_an_existing_selection(monkeypatch, world):
    frame = mentor_dialog((), selected=True, read_confirm=False)
    ready = page(Page.BOARD, ("出战", 1818, 750), stage="1-9")
    result = page(Page.MATCH_RESULT, ("对局胜利", 962, 241), ("返回货币战争", 962, 893))
    lobby = home()
    routes = {(frame, (1492, 493)): ready, (ready, (1818, 750)): result, (result, (962, 893)): lobby}
    state = drive(monkeypatch, world, frame, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    monkeypatch.setattr(world.war, "_run_autonomous_prepare", lambda f: advance_test_board(world, f))
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000, 18000), False))

    assert world.war.start(resume=True)
    assert state.clicks == [(Page.HALO_MENTOR, (1492, 493)), (Page.BOARD, (1818, 750)),
                            (Page.MATCH_RESULT, (962, 893))]


def test_halo_mentor_tries_fixed_card_when_name_and_color_are_missing(monkeypatch, world):
    initial = mentor_dialog((), warning=True, confirm_y=537)
    selected = mentor_dialog((), selected=True, confirm_y=537)
    ready = page(Page.BOARD, stage="1-9")
    assert initial.page == Page.HALO_MENTOR
    card = initial.mentor_candidates[0].point
    assert card[0] == 625 and initial.mentor_confirm() is None
    routes = {(initial, card): selected, (selected, (1492, 537)): ready}
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    assert world.war._halo_mentor(initial) is ready
    assert state.clicks == [(Page.HALO_MENTOR, card), (Page.HALO_MENTOR, (1492, 537))]
    assert not state.keys


@pytest.mark.parametrize(("outcome", "error"), (("unavailable", task.CurrencyWarsUnavailable),
                                                ("budget", task.CurrencyWarsBudgetExceeded),
                                                ("stopped", RunStopRequested)))
def test_halo_mentor_preserves_terminal_states(monkeypatch, world, outcome, error):
    frame = mentor_dialog((("忘归人", 605), ("大丽花", 836), ("火花", 1065), ("罗刹", 1299)))
    world.cfg.currencywars_time_limit = 1

    def click(_, point):
        assert point[0] in (605, 836, 1065)
        if outcome == "budget":
            world.now[0] = world.war.deadline
        elif outcome == "stopped":
            task.pause_ctl.checkpoint.side_effect = RunStopRequested
        return False

    state = drive(monkeypatch, world, frame, click)
    with pytest.raises(error):
        world.war.start(resume=True)
    count = 3 if outcome == "unavailable" else 1
    assert state.clicks == [(Page.HALO_MENTOR, card.point) for card in frame.mentor_candidates[:count]]
    assert state.frame is frame
    assert task.save_error_screenshot.call_count == (outcome != "stopped")


@pytest.mark.parametrize("returned_gold", (13, 17))
def test_full_bench_sale_requires_identity_price_and_empty_slot(monkeypatch, world, returned_gold):
    spare = slot("bench", 0, FILLER)
    b = board(slot("front", 0, CORE), spare, gold=12, used=1, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    initial = page(Page.BOARD, stage=b.stage, gold=12)
    detail = page(Page.DETAIL, ("瓦尔特", 1538, 231), ("出售", 1768, 915), stage=b.stage, sell_price=1)
    after = page(Page.BOARD, stage=b.stage, gold=returned_gold)
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(
        s, "frame", detail if p == spare.point else after))
    monkeypatch.setattr(initial, "slot_occupied", lambda p: p == spare.point)
    monkeypatch.setattr(world.war, "_read_board", lambda f, **kwargs: (f, b))
    assert world.war._free_reward_slot(initial) == after
    assert state.clicks == [(Page.BOARD, spare.point), (Page.DETAIL, (1768, 915))]
    assert world.war.preparation_progress == 1


def test_full_bench_waits_for_entry_and_closes_the_automatically_opened_shop(monkeypatch, world):
    stage = "3-3"
    initial = page(Page.BENCH_FULL, ("备战阶段", 958, 504), stage=stage, gold=129, capacity=(8, 8))
    shop = page(Page.BENCH_FULL, ("收起", 1623, 982), ("免费刷新", 1617, 486), stage=stage, gold=129)
    closed = page(Page.BENCH_FULL, ("商店", 1623, 982), stage=stage, gold=129, capacity=(8, 8))
    read_board = Mock()
    monkeypatch.setattr(world.war, "_read_board", read_board)

    def observe(s):
        if s.frame is initial:
            s.frame = shop

    state = drive(monkeypatch, world, initial, lambda s, _: setattr(s, "frame", closed), after_capture=observe)
    assert world.war._free_reward_slot(initial) is closed
    assert state.clicks == [(Page.BENCH_FULL, (1623, 982))]
    read_board.assert_not_called()


def test_full_bench_replans_when_shop_interrupts_a_sale_without_a_receipt(monkeypatch, world):
    spare = slot("bench", 0, FILLER)
    b = board(slot("front", 0, CORE), spare, stage="3-3", gold=12, used=1, capacity=1)
    initial = page(Page.BENCH_FULL, stage=b.stage, gold=12)
    detail = page(Page.DETAIL, ("瓦尔特", 1538, 231), ("出售", 1768, 915), stage=b.stage)
    shop = page(Page.BENCH_FULL, ("收起", 1623, 982), ("刷新", 1617, 486), stage=b.stage, gold=12)
    closed = page(Page.BENCH_FULL, ("商店", 1623, 982), stage=b.stage, gold=12)
    for f in (initial, shop):
        monkeypatch.setattr(f, "slot_occupied", lambda p: p == spare.point)
    monkeypatch.setattr(world.war, "_read_board", lambda f, **kwargs: (f, b))
    routes = {(initial, spare.point): detail, (detail, (1768, 915)): shop, (shop, (1623, 982)): closed}
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    assert world.war._free_reward_slot(initial) is closed
    assert state.clicks == [(Page.BENCH_FULL, spare.point), (Page.DETAIL, (1768, 915)), (Page.BENCH_FULL, (1623, 982))]
    assert world.war.preparation_progress == 0


def test_overflow_sale_without_receipt_continues_using_a_different_reserve(monkeypatch, world):
    stage = "3-3"
    jiaoqiu = slot("bench", 0, model.Unit("椒丘", False, True, 1, equipment=0))
    spare = slot("bench", 1, replace(FILLER, equipment=0))
    team = board(slot("front", 0, CORE), jiaoqiu, spare, stage=stage, gold=12, used=1, capacity=1)
    initial = page(Page.BENCH_FULL, stage=stage, gold=12, capacity=(1, 1))
    uncertain = page(Page.BENCH_FULL, stage=stage, gold=None, capacity=(1, 1))
    for frame in (initial, uncertain):
        monkeypatch.setattr(frame, "slots", lambda: team.slots)
        monkeypatch.setattr(frame, "slot_occupied", lambda p: p in (jiaoqiu.point, spare.point))
    first = page(Page.DETAIL, ("椒丘", 1538, 231), ("出售", 1768, 915), stage=stage)
    second = page(Page.DETAIL, ("瓦尔特", 1538, 231), ("出售", 1768, 915), stage=stage)
    prepared = page(Page.BOARD, stage=stage, gold=None)
    result = page(Page.MATCH_RESULT, ("挑战成功", 960, 233), ("返回货币战争", 960, 899))
    lobby = home()
    routes = {
        (initial, jiaoqiu.point): first,
        (first, (1768, 915)): uncertain,
        (uncertain, spare.point): second,
        (second, (1768, 915)): prepared,
        (result, (960, 899)): lobby,
    }
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    monkeypatch.setattr(world.war, "_read_board", lambda f, **kwargs: (f, replace(team, gold=f.gold)))
    monkeypatch.setattr(world.war, "_run_autonomous_prepare", lambda _: setattr(state, "frame", result) or result)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000, 18000), False))
    assert world.war.start(resume=True)
    assert state.clicks == [
        (Page.BENCH_FULL, jiaoqiu.point), (Page.DETAIL, (1768, 915)),
        (Page.BENCH_FULL, spare.point), (Page.DETAIL, (1768, 915)),
        (Page.MATCH_RESULT, (960, 899)),
    ]
    assert state.frame is lobby


@pytest.mark.parametrize("outcome", ("balance_changed", "replay_applied", "replay_not_applied"))
def test_overflow_sale_replay_requires_a_fresh_unchanged_board(monkeypatch, world, outcome):
    stage = "3-3"
    spare = slot("bench", 0, FILLER)
    team = board(slot("front", 0, CORE), spare, stage=stage, gold=12, used=1, capacity=1)
    initial = page(Page.BENCH_FULL, stage=stage, gold=12, capacity=(1, 1))
    checked = page(Page.BENCH_FULL, stage=stage, gold=13 if outcome == "balance_changed" else 12, capacity=(1, 1))
    detail = page(Page.DETAIL, ("瓦尔特", 1538, 231), ("出售", 1768, 915), stage=stage)
    prepared = page(Page.BOARD, stage=stage)
    for frame in (initial, checked):
        monkeypatch.setattr(frame, "slot_occupied", lambda p: p == spare.point)
    reads = []
    sales = 0

    def read_board(frame, **kwargs):
        reads.append(frame)
        return frame, replace(team, gold=frame.gold)

    def click(state, point):
        nonlocal sales
        if point == spare.point:
            state.frame = detail
        else:
            sales += 1
            state.frame = prepared if sales == 2 and outcome == "replay_applied" else checked

    state = drive(monkeypatch, world, initial, click)
    monkeypatch.setattr(world.war, "_read_board", read_board)
    monkeypatch.setattr(world.war, "_read_default_board", read_board)
    assert world.war._free_reward_slot(initial) is checked
    assert sales == 1
    if outcome == "replay_applied":
        assert world.war._free_reward_slot(checked) is prepared
        assert sales == 2
    else:
        if outcome == "replay_not_applied":
            assert world.war._free_reward_slot(checked) is checked
        with pytest.raises(task.CurrencyWarsBenchBlocked):
            world.war._free_reward_slot(checked)
        assert sales == (1 if outcome == "balance_changed" else 2)
    assert reads[:2] == [initial, checked]
    assert state.clicks.count((Page.DETAIL, (1768, 915))) == sales


@pytest.mark.parametrize("transition_first", (False, True))
def test_gather_yields_to_investment_even_with_the_bench_full_toast(monkeypatch, world, transition_first):
    stage = "3-1"
    toast = ("备战席已满，需要售卖备战区角色才可开启晶矿", 966, 300)
    frame = page(Page.BOARD, stage=stage, gold=55)
    transition = page(Page.UNKNOWN, toast, stage=stage)
    investment = page(Page.CHOICE, toast, choice="请选择投资策略")
    monkeypatch.setattr(frame, "reward_orbs", lambda: ((1410, 311),))
    state = drive(monkeypatch, world, frame, after_capture=lambda s: setattr(s, "frame", investment))
    drag = Mock(return_value=transition if transition_first else investment)
    free_slot = Mock()
    monkeypatch.setattr(world.war, "_drag_to", drag)
    monkeypatch.setattr(world.war, "_free_reward_slot", free_slot)
    assert world.war._gather(frame) is investment
    assert not state.clicks
    drag.assert_called_once()
    free_slot.assert_not_called()


@pytest.mark.parametrize("is_final", (False, True))
def test_optional_ore_cannot_block_a_confirmed_final_boss_with_full_deployment(monkeypatch, world, is_final):
    stage = "3-5" if is_final else "2-5"
    frame = page(Page.BOARD, ("首领", 1355, 94), ("出战", 1817, 751), stage=stage, capacity=(10, 10))
    blocked = page(Page.BOARD, ("备战席已满，需要售卖备战区角色才可开启晶矿", 966, 300), stage=stage)
    monkeypatch.setattr(frame, "reward_orbs", lambda: ((1410, 311),))
    monkeypatch.setattr(frame, "slots", lambda: (slot("front", 0, CORE),))
    state = drive(monkeypatch, world, frame)
    monkeypatch.setattr(world.war, "_drag_to", lambda *args, **kwargs: blocked)
    monkeypatch.setattr(world.war, "_free_reward_slot", Mock(side_effect=task.CurrencyWarsBenchBlocked("备战席已满")))
    if is_final:
        assert world.war._gather(frame) is frame
    else:
        with pytest.raises(task.CurrencyWarsBenchBlocked):
            world.war._gather(frame)
    assert not state.clicks


def test_shop_also_recognizes_free_refresh_button():
    f = Frame(CANVAS, labels(("备战阶段", 285, 72), ("3-1", 287, 109), ("收起", 1621, 982),
                             ("免费刷新", 1617, 487)))
    assert f.page == Page.SHOP


@pytest.fixture
def high_lineup():
    return registry.load_strategy(registry.HIGH_ANAXA).LINEUP


def test_high_strategy_buys_third_auxiliary_copy_before_population(high_lineup):
    healer = replace(BAILU, equipment=0)
    main = replace(CORE, equipment=1)
    rear = slot("back", 0, healer)
    pair = slot("bench", 0, healer)
    b = board(slot("front", 0, main), rear, slot("back", 1), pair, slot("bench", 1),
              slot("bench", 2, CER), lineup=high_lineup, stage="2-3", gold=14, used=2, capacity=2, level=5,
              exp=(0, 8), final_node="3-7")
    third = model.Offer("白露", 2, (601, 180), 0, back=True)
    unrelated = model.Offer("花火", 2, (846, 180), 1, front=True)
    assert lineup_policy.should_buy_exp(b, 4)
    assert lineup_policy.shop_purchase(b, (unrelated, third), experience_price=4) == third
    full = replace(b, slots=tuple(s for s in b.slots if s != slot("bench", 1)))
    assert lineup_policy.has_merge_pair(full)
    assert lineup_policy.shop_purchase(full, (unrelated, third), experience_price=4) == third
    assert lineup_policy.shop_purchase(full, (replace(third, cost=5),)) is None
    merged = replace(rear, unit=replace(healer, stars=2))
    updated = replace(b, slots=(b.slots[0], merged, *b.slots[2:3], slot("bench", 0), *b.slots[4:]))
    assert lineup_policy.shop_purchase(updated, (third,)) is None
    assert not lineup_policy.has_merge_pair(updated)


@pytest.mark.parametrize("stars,gear,blocked,swap", [(2, 0, False, True), (None, 0, False, False),
                                                     (2, 0, True, False), (2, 1, False, False)])
def test_high_auxiliary_replacement_is_bounded_by_position_and_gear(world, high_lineup, stars, gear, blocked, swap):
    support = slot("back", 0, replace(BAILU, equipment=gear))
    copy = replace(slot("bench", 0, replace(BAILU, stars=stars, equipment=0)), blocked=blocked)
    scratch = slot("bench", 1)
    b = board(slot("front", 0, CORE), support, copy, scratch,
              lineup=high_lineup, stage="2-2", used=2, capacity=2, final_node="3-7")
    first = world.war._next_deployment(b)
    if not swap:
        assert first is None
        return
    assert first == (support, scratch)
    moved = apply_deployment(b, first)
    assert world.war._next_deployment(moved) == (copy, replace(support, occupied=False, unit=None))
    lost = replace(copy, occupied=False, unit=None)
    moved = replace(moved, slots=(moved.slots[0], moved.slots[1], lost, moved.slots[3]))
    assert world.war._next_deployment(moved) == (moved.slots[3], moved.slots[1])


def test_high_refresh_budgets_for_incomplete_team_after_two_star_core(high_lineup):
    b = board(slot("front", 0, CORE), slot("back", 0, CER), slot("bench", 0), slot("bench", 1),
              lineup=high_lineup, stage="2-5", used=2, capacity=2, level=10, gold=11, final_node="3-7")
    assert lineup_policy.should_refresh(b, 2, 2, experience_price=4)
    assert not lineup_policy.should_refresh(b, 2, 6, experience_price=4)
    assert lineup_policy.should_refresh(replace(b, gold=0), 0, 0)
    assert not lineup_policy.should_refresh(replace(b, gold=0), 2, 0)
    assert lineup_policy.should_refresh(replace(b, gold=4, hp=35, stage="3-7"), 2, 5)
    assert not lineup_policy.should_refresh(replace(b, gold=4, hp=90, stage="2-5"), 2, 0)


def test_critical_late_team_can_search_for_an_immediate_upgrade_before_population(high_lineup):
    core = slot("front", 0, CORE)
    reserve_core = slot("bench", 0, CORE)
    healer = slot("back", 0, BAILU)
    one_star = replace(CORE, stars=1)
    b = board(core, healer, slot("back", 1), reserve_core, slot("bench", 1, one_star),
              slot("bench", 2, one_star), slot("bench", 3, CER), slot("bench", 4), slot("bench", 5),
              lineup=high_lineup, stage="3-4", final_node="3-7", used=2, capacity=2, level=8,
              exp=(66, 72), gold=10, hp=22)
    assert lineup_policy.should_buy_exp(b, 4)
    assert lineup_policy.should_refresh(b, 2, 7, experience_price=4)
    assert not lineup_policy.should_refresh(b, 2, 8, experience_price=4)
    assert not lineup_policy.should_refresh(replace(b, stage="2-4"), 2, 0, experience_price=4)


def test_high_full_bench_makes_room_for_a_pending_support_and_future_merges(high_lineup):
    core = replace(CORE, stars=3, equipment=3)
    hanya = model.Unit("寒鸦", False, True, 1, equipment=0)
    spare = replace(FILLER, equipment=0)
    front = slot("front", 0, core)
    healer = slot("back", 0, BAILU)
    guard = slot("back", 1, model.Unit("符玄", False, True, 1, equipment=0))
    support = slot("bench", 0, hanya)
    disposable = slot("bench", 1, spare)
    bench = (support, disposable, slot("bench", 2, replace(spare, name="万敌")))
    b = board(front, healer, guard, *bench, lineup=high_lineup, stage="3-4", final_node="3-7",
              used=3, capacity=3, gold=18, hp=65)
    assert lineup_policy.should_make_shop_space(b)
    assert not lineup_policy.should_make_shop_space(replace(b, gold=1))
    assert not lineup_policy.should_make_shop_space(replace(b, lineup=None))
    assert not lineup_policy.should_make_shop_space(replace(b, slots=(front, healer, guard, support)))
    freed = replace(b, slots=(front, healer, guard, support, slot("bench", 1), slot("bench", 2)))
    assert not lineup_policy.should_make_shop_space(freed)
    assert lineup_policy.deployment(freed)[0] == (guard, slot("bench", 1))


def test_high_moves_other_damage_away_from_auto_support_target(high_lineup):
    other = model.Unit("卡芙卡", True, True, 2, True)
    front = slot("front", 0, CORE), slot("front", 1, other)
    rear = slot("back", 0, CER), slot("back", 1, BAILU), slot("back", 2)
    b = board(*front, *rear, slot("bench", 0), lineup=high_lineup, stage="2-4", used=4, capacity=5,
              final_node="3-7")
    assert lineup_policy.deployment(b) == ((front[1], rear[2]),)
    # 前台空出的位置由攻略要求前期站前台的刻律德菈补上。
    assert lineup_policy.deployment(apply_deployment(b, lineup_policy.deployment(b)[0])) == (
        (rear[0], replace(front[1], occupied=False, unit=None)),)


@pytest.mark.parametrize("selected", (registry.HIGH_ANAXA,))
@pytest.mark.parametrize("rear_open", (False, True))
def test_anaxa_uses_evernight_to_fill_the_back_but_not_the_fourth_front_slot(selected, rear_open):
    # 没有花火，还没到停搜升级：要有能上场的候补才升人口，长夜月不算第四个前台候补。
    front = (slot("front", 0, CORE), slot("front", 1, model.Unit("知更鸟", True, False)),
             slot("front", 2, model.Unit("星期日", True, True)), slot("front", 3))
    rear = slot("back", 1, None if rear_open else BAILU)
    bench = slot("bench", 0, EVERNIGHT)
    used = 4 + int(not rear_open)
    b = board(*front, slot("back", 0, CER), rear, bench, slot("bench", 1),
              lineup=getattr(registry.load_strategy(selected), "LINEUP", None), used=used, capacity=used + 1, stage="1-5")
    # 前台第四格由攻略要求前期站前台的刻律德菈补上；后台有空位时先让长夜月上场。
    expected = ((bench, rear),) if rear_open else ((b.slots[4], front[3]),)
    assert lineup_policy.deployment(b) == expected
    assert lineup_policy.deployment(b, overflow=True) == (((bench, rear),) if rear_open else ())
    assert lineup_policy.should_buy_exp(replace(b, capacity=used), 4) is rear_open


@pytest.mark.parametrize("selected", (registry.HIGH_ANAXA,))
@pytest.mark.parametrize("other_output", (False, True))
def test_anaxa_moves_existing_front_evernight_back_when_another_output_is_ready(selected, other_output):
    source = slot("front", 0, EVERNIGHT)
    other = slot("front", 1, CORE if other_output else model.Unit("花火", True, False))
    target = slot("back", 1)
    b = board(source, other, slot("back", 0, BAILU), target, slot("bench", 0),
              lineup=getattr(registry.load_strategy(selected), "LINEUP", None), used=3, capacity=3)
    assert lineup_policy.deployment(b) == (((source, target),) if other_output else ())


@pytest.mark.parametrize("selected", (registry.HIGH_ANAXA,))
def test_anaxa_can_still_purchase_evernight_for_backline_healing(selected):
    b = board(slot("front", 0, CORE), slot("back", 0), slot("bench", 0),
              lineup=getattr(registry.load_strategy(selected), "LINEUP", None), used=1, capacity=3)
    offer = model.Offer(EVERNIGHT.name, 3, (601, 194), 0, front=True, back=True)
    assert lineup_policy.shop_purchase(b, (offer,)) == offer
    assert EVERNIGHT.name in b.healers


def test_default_can_still_deploy_dual_role_evernight_in_front():
    main, front, reserve = slot("front", 0, CORE), slot("front", 1), slot("bench", 0, EVERNIGHT)
    b = board(main, front, reserve, used=1, capacity=2)
    assert visual_policy.default_deployment(b, {}, set()) == (reserve, front)
    assert formation.can_move(b, reserve, front)


def test_anaxa_front_fallback_prefers_another_confirmed_dual_role_character():
    front = slot("front", 0)
    support = slot("back", 1, model.Unit("星期日", True, True))
    b = board(front, slot("back", 0, EVERNIGHT), support, used=2, capacity=2)
    assert lineup_policy.anaxa_front_fallback(b) == (support, front)


@pytest.mark.parametrize("selected", (registry.HIGH_ANAXA,))
@pytest.mark.parametrize("shop_has_core", (False, True))
def test_anaxa_checks_the_shop_before_frontline_evernight_fallback(monkeypatch, world, selected, shop_has_core):
    world.cfg.currencywars_strategy = selected
    front, rear, bench = slot("front", 0), slot("back", 0, EVERNIGHT), slot("bench", 0)
    current = board(front, rear, bench, stage="1-2", used=1, capacity=3, lineup=getattr(registry.load_strategy(selected), "LINEUP", None))
    fight = (1818, 751)
    frame = page(Page.BOARD, ("出战", *fight), stage=current.stage)
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 260), ("返回货币战争", 960, 899))
    lobby = home()
    routes = {(frame, fight): won, (won, (960, 899)): lobby}
    state = drive(monkeypatch, world, frame, lambda s, point: setattr(s, "frame", routes[s.frame, point]))
    operations = []

    def shop(f, team):
        nonlocal current
        operations.append("商店")
        offer = model.Offer(CORE.name, 1, (601, 194), 0, front=True)
        if shop_has_core and team == initial:
            assert shop_rules.shop_purchase(team, (offer,)) == offer
            current = replace(team, slots=(front, rear, slot("bench", 0, CORE)), gold=team.gold - offer.cost)
            return f
        world.war.shop_catalog = model.ShopCatalog(team.stage, (), None, 0)
        return f

    def move(f, team, source, target, *, action):
        nonlocal current
        operations.append(source.unit.name)
        current = apply_deployment(team, (source, target))
        return f

    initial = current
    monkeypatch.setattr(world.war, "_settle_board", lambda f: f)
    def read_board(f):
        world.war.last_board = current
        f.capacity = (current.used, current.capacity)
        f.slots = lambda: current.slots
        f.field_slots = lambda: tuple(s for s in current.slots if s.zone != "bench")
        return f, current

    monkeypatch.setattr(world.war, "_read_board", read_board)
    monkeypatch.setattr(world.war, "_run_autonomous_shop", shop)
    monkeypatch.setattr(world.war, "_move", move)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))

    assert world.war.start(resume=True)
    assert operations == (["商店", CORE.name, "商店"] if shop_has_core else ["商店", EVERNIGHT.name])
    assert current.slots[0].unit == (CORE if shop_has_core else EVERNIGHT)
    assert current.slots[1].unit == (EVERNIGHT if shop_has_core else None)
    assert state.frame is lobby


def test_high_places_main_damage_in_first_front_slot_without_selling():
    strategy = registry.load_strategy(registry.HIGH_FIREFLY).AUTONOMOUS_STRATEGY()
    firefly = model.Unit("流萤", True, False, 2, True)
    support = model.Unit("星期日", True, True, 2)
    b = board(slot("front", 0, support), slot("front", 1, firefly), slot("back", 0, CER),
              slot("bench", 0), stage="2-4", used=3, capacity=3, final_node="3-7")
    pending = ()
    for name in ("星期日", "流萤", "星期日"):
        action = task.next_deployment_move(b, pending) if pending else strategy.decide_prep(model.PrepSnapshot(b))
        assert isinstance(action, model.MoveUnitAction) and action.source.unit.name == name
        assert action.source in b.slots and action.target in b.slots and not action.target.occupied
        assert action.source.unit.front if action.target.zone == "front" else action.target.zone == "bench"
        b = facts.after_move(b, action.source, action.target)
        pending = action.remaining
    assert not pending
    assert b.slots[0].unit == firefly and b.slots[1].unit == support


def test_high_equipment_compares_speed_startup_and_material_conflict(high_lineup):
    from tasks.weekly.currency_wars_driver import Equipment, EquipmentOption

    core = slot("front", 0, CORE)
    support = slot("back", 0, model.Unit("寒鸦", False, True, 2))
    healer = slot("back", 1, BAILU)
    b = board(core, support, healer, lineup=high_lineup, stage="2-5", hp=95, final_node="3-7")
    main_dps = EquipmentOption(core, Equipment("火力风暴潮", ("折叠小刀", "轮滑鞋")), ("火力风暴潮",))
    boots = EquipmentOption(support, Equipment("反重力皮靴", ("轮滑鞋", "轮滑鞋")), ())
    damage_reducing = EquipmentOption(healer, Equipment("痛觉阻断芯片", ("生命之花", "量产型装甲")), ())
    assert lineup_policy.equipment_order(b, (main_dps, boots, damage_reducing))[0] == boots
    assert lineup_policy.equipment_order(replace(b, hp=37), (main_dps, boots, damage_reducing))[0] == damage_reducing
    assert lineup_policy.equipment_order(b, (main_dps, replace(boots, worn=("反重力皮靴",))))[0] == main_dps
    sail = replace(boots, action=Equipment("蓄能帆"), worn=("蓄能帆",))
    assert lineup_policy.equipment_order(b, (main_dps, sail)) == (main_dps,)


def test_current_rank_does_not_use_enemy_difficulty_to_infer_tier():
    current = Frame(CANVAS, labels(("A6投资大师", 130, 321), ("43", 546, 965), ("3", 670, 967),
                                    ("A8财富造物主", 135, 510)))
    assert (current.rank_tier, current.enemy_rank, current.rank_affixes) == (6, 43, 3)


@pytest.mark.parametrize("mode_words,expected", (
    ((("标准博弈", 159, 892), ("晋升赛难度将大幅提升", 322, 892)), "normal"),
    ((("标准博弈晋升赛难度将大幅提升", 271, 884),), "normal"),
    ((("标准博弈晋升赛难度将大幅提升", 271, 884), ("超频博弈", 155, 866)), None),
    ((("晋升赛难度将大幅提升", 266, 884),), None),
))
def test_promotion_rank_accepts_the_joined_mode_text_without_mixing_modes(mode_words, expected):
    frame = Frame(CANVAS, labels(("入画奇航", 150, 80), ("A6投资大师", 140, 322),
                                 ("通关晋升赛后可晋升至下一职级", 924, 416),
                                 ("58", 546, 964), ("3", 674, 965), ("开始对局", 1692, 966),
                                 *mode_words))
    assert frame.rank_mode == expected
    if expected:
        assert frame.page == Page.RANK and frame.rank_promotion
        assert frame.enemy_rank == 58
    else:
        assert frame.page == Page.UNKNOWN


def test_timed_gift_overlay_is_not_a_reward_orb():
    image = CANVAS.copy()
    icon = Image.open("assets/images/screen/currency_wars/s2_timed_gift.png")
    image.paste(icon, (1350, 139))
    draw = ImageDraw.Draw(image)
    draw.ellipse((1390, 212, 1430, 252), fill=(201, 152, 90), outline="white", width=3)
    draw.ellipse((1502, 331, 1546, 375), fill=(45, 156, 235), outline="white", width=3)
    orbs = Frame(image, ()).reward_orbs()
    assert len(orbs) == 1
    assert abs(orbs[0][0] - 1524) <= 5 and abs(orbs[0][1] - 353) <= 5


def test_high_deploys_the_core_without_removing_the_only_backline_healer(high_lineup):
    pearl = model.Unit("真珠", False, True, 1, equipment=0)
    wan = model.Unit("瓦尔特", True, True, 1, True, 0)
    moon = model.Unit("长夜月", True, True, 1, True, 0)
    b = board(slot("front", 0, wan), slot("front", 1, moon), slot("front", 2),
              slot("back", 0, pearl), slot("back", 1), slot("bench", 0, CORE), slot("bench", 1),
              lineup=high_lineup, stage="1-1", used=3, capacity=3, final_node="3-7")
    planned = lineup_policy.deployment(b)
    assert planned[0] == (b.slots[0], b.slots[6])
    assert planned[1] == (b.slots[5], replace(b.slots[0], occupied=False, unit=None))
    for move in planned:
        b = apply_deployment(b, move)
    assert b.slots[3].unit == pearl


def test_high_unit_can_be_both_damage_and_support():
    f = Frame(CANVAS, labels(("输出", 1775, 269), ("辅助", 1832, 269)))
    assert f.employee_output(allow_dual=True)


def test_a_confirmed_merge_wait_is_bounded_and_does_not_buy_again(monkeypatch, world, high_lineup):
    rear = slot("back", 0, BAILU)
    dupe = slot("bench", 0, BAILU)
    b = board(rear, dupe, lineup=high_lineup)
    unchanged = page(Page.BOARD, stage=b.stage)
    updated = page(Page.BOARD, stage=b.stage)
    for f in (unchanged, updated):
        monkeypatch.setattr(f, "slot_occupied", lambda p: True)
    monkeypatch.setattr(unchanged, "card_stars", lambda s: 1)
    monkeypatch.setattr(updated, "card_stars", lambda s: 2 if s == rear else 1)
    state = drive(monkeypatch, world, unchanged, after_capture=lambda s: setattr(s, "frame", updated)
                  if world.now[0] >= 0.7 else None)
    assert world.war._verify_merge(b, "白露") is updated
    assert not state.clicks and not state.keys
    state.frame = unchanged
    monkeypatch.setattr(updated, "card_stars", lambda s: 1)
    assert world.war._verify_merge(b, "白露") is updated
    assert not state.clicks and world.now[0] < 7


def test_high_investment_prefers_verified_reduction_over_restricting_the_bench(world, high_lineup):
    world.war.lineup = high_lineup
    frame = page(Page.CHOICE, ("节省工位", 465, 408), ("只有3个备战席位置，获得3件简易装备", 460, 510),
                 ("钻石商人", 962, 408), ("升到9级时，获得财富宝钻", 962, 510),
                 ("简单模式", 1458, 408), ("敌人难度降低3，最多降低至0", 1457, 515),
                 choice="请选择投资策略")
    assert world.war._choice_option(frame).text == "简单模式"


def test_high_late_investment_favors_frontline_startup_over_delayed_damage(world, high_lineup):
    world.war.lineup = high_lineup
    world.war.last_result_stage = "3-2"
    world.war.last_board = board(hp=28)
    f = page(Page.CHOICE, ("延迟收益", 459, 540),
             ("在战斗开始60行动值后，我方小队伤害增幅提高40%。", 460, 582),
             ("全队的希望", 960, 540),
             ("前台1号位的我方角色获得15%伤害增幅和15%生命增幅。", 960, 582),
             ("长期主义+", 1460, 540),
             ("进入新节点时，每次获得9金币。", 1460, 582), choice="请选择投资策略")
    assert world.war._choice_option(f).text == "全队的希望"


def defeat_pages():
    # 1-9 首领战败录像，按钮比评价标题晚出现。用实际页面分类，不能预设 page。
    title = (("挑战失败", 960, 233), ("小队生命值", 932, 296), ("0", 1036, 296), ("对局评价", 960, 376))
    return (
        Frame(CANVAS, labels(("挑战结束", 960, 228), ("1-9首领", 960, 285), ("前往结算", 960, 894))),
        Frame(CANVAS, labels(*title)),
        Frame(CANVAS, labels(*title, ("下一步", 960, 897))),
        Frame(CANVAS, labels(("对局未完成", 521, 199), ("下一页", 960, 899))),
        Frame(CANVAS, labels(("伤害统计", 1480, 267), ("返回货币战争", 960, 896))),
    )


@pytest.mark.parametrize("world", [registry.HIGH_HERTA, registry.HIGH_FIREFLY], indirect=True)
def test_loop_defeat_result_follows_video_and_waits_for_rating_button(monkeypatch, world):
    node, rating, next_step, details, stats = defeat_pages()
    assert node.page == Page.NODE_RESULT and node.node_result_heading == "挑战结束"
    assert all(f.page == Page.MATCH_RESULT for f in (rating, next_step, details, stats))
    assert rating.node_result_heading is None
    lobby, loading = home(), page(Page.UNKNOWN)
    routes = {node: loading, next_step: details, details: stats, stats: lobby}
    seen = Mock()
    monkeypatch.setattr(world.war, "_on_match_result", seen)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, None, False))

    def capture(state):
        if state.frame is loading and world.now[0] > 1:
            state.frame = rating
        elif state.frame is rating and world.now[0] > 2:
            assert world.war.result is False
            state.frame = next_step

    state = drive(monkeypatch, world, node, lambda s, _: setattr(s, "frame", routes[s.frame]), capture)
    assert world.war.start(loop=True, resume=True) is False
    assert world.war.result is False and world.war._loop_matches == 1 and state.frame is lobby
    seen.assert_called_once_with(rating)
    assert state.clicks == [(Page.NODE_RESULT, (960, 894)), (Page.MATCH_RESULT, (960, 897)),
                            (Page.MATCH_RESULT, (960, 899)), (Page.MATCH_RESULT, (960, 896))]
    task.save_error_screenshot.assert_not_called()


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY, registry.HIGH_ANAXA, registry.A820_ANAXA,
                                  registry.HIGH_SERVAL, registry.HIGH_HERTA, registry.HIGH_FIREFLY], indirect=True)
@pytest.mark.parametrize("start_page", range(4))
def test_loop_entry_finishes_previous_results_before_counting_new_game(world, monkeypatch, start_page):
    node, _, rating, details, stats = defeat_pages()
    lobby = home()
    won = Frame(CANVAS, labels(("对局胜利", 960, 233), ("返回货币战争", 960, 896)))
    pages = (node, rating, details, stats)
    routes = {node: rating, rating: details, details: stats, stats: lobby, won: lobby}
    state = drive(monkeypatch, world, pages[start_page], lambda s, _: setattr(s, "frame", routes[s.frame]))
    war = world.war
    war.confirmed_copies["大黑塔"] = 4
    seen = Mock()
    monkeypatch.setattr(war, "_on_match_result", seen)
    monkeypatch.setattr(war, "_check_weekly_reward", lambda f: (f, None, False))

    def launch(frame, resume):
        assert frame is lobby and not resume
        assert war.result is None and war.screenshot is None and war._loop_matches == 0
        assert not war.confirmed_copies
        war.mode_confirmed = war._start_match_sent = True
        state.frame = won
        return won

    monkeypatch.setattr(war, "_launch", launch)
    assert war.start(loop=True)
    seen.assert_called_once_with(won)
    assert war._loop_matches == 1 and war.result is True and state.frame is lobby
    assert len(state.clicks) == 5 - start_page and not state.keys
    task.save_error_screenshot.assert_not_called()


@pytest.mark.parametrize("world", [registry.HIGH_FIREFLY, registry.HIGH_HERTA], indirect=True)
@pytest.mark.parametrize("weekly", [False, True])
def test_previous_results_promotion_is_not_a_win_for_new_entry(monkeypatch, world, weekly):
    step = ("下一步", 960, 895)
    rating = Frame(CANVAS, labels(("挑战成功", 960, 233), ("对局评价", 960, 376), step))
    promotion = Frame(CANVAS, labels(("晋升成功", 960, 242), step))
    lobby = home()
    routes = {rating: promotion, promotion: lobby}
    state = drive(monkeypatch, world, rating, lambda s, _: setattr(s, "frame", routes[s.frame]))
    war = world.war
    seen = Mock()
    monkeypatch.setattr(war, "_on_match_result", seen)
    monkeypatch.setattr(war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    if weekly:
        assert war.start(weekly=True)
        assert war.result is None and war.screenshot is None
        seen.assert_not_called()
    else:
        lost = Frame(CANVAS, labels(("对局未完成", 521, 199), ("返回货币战争", 960, 896)))
        routes[lost] = lobby

        def launch(frame, resume):
            assert frame is lobby and war.result is None and war.screenshot is None
            war.mode_confirmed = war._start_match_sent = True
            state.frame = lost
            return lost

        monkeypatch.setattr(war, "_launch", launch)
        assert not war.start(loop=True)
        assert war.result is False and war._loop_matches == 1
        seen.assert_called_once_with(lost)
    assert state.frame is lobby and len(state.clicks) == (2 if weekly else 3)
    task.save_error_screenshot.assert_not_called()


@pytest.mark.parametrize("world", [registry.HIGH_FIREFLY, registry.HIGH_HERTA], indirect=True)
@pytest.mark.parametrize("start", ["continue", "ambiguous", "battle", "board", "shop", "investment"])
def test_loop_entry_stops_after_four_rejections_without_taking_over(world, monkeypatch, start):
    title = ("挑战结束", 960, 228)
    active = {
        "continue": Frame(CANVAS, labels(title, ("继续挑战", 960, 894))),
        "ambiguous": page(Page.NODE_RESULT, title, ("继续挑战", 980, 894), ("前往结算", 960, 894)),
        "battle": battle(True), "board": page(Page.BOARD, stage="1-1"),
        "shop": page(Page.SHOP), "investment": page(Page.CHOICE, choice="投资环境"),
    }[start]
    state = drive(monkeypatch, world, active)
    homepage = Mock(wraps=world.war._homepage)
    monkeypatch.setattr(world.war, "_homepage", homepage)
    with pytest.raises(task.CurrencyWarsUnavailable, match="连续 4 次未推进.*中途接管") as failure:
        world.war.start(loop=True)
    assert homepage.call_count == task.MAX_ENTRY_ATTEMPTS == 4
    assert not state.clicks and not state.keys and not world.war._loop_matches
    task.save_error_screenshot.assert_called_once()
    assert failure.value.screenshot is task.save_error_screenshot.return_value


@pytest.mark.parametrize("failure", ["button_changes", "no_button", "no_receipt", "pages"])
def test_previous_results_recovery_is_bounded_and_does_not_record_a_loss(world, monkeypatch, failure):
    node, rating, next_step, details, _ = defeat_pages()
    initial = {"button_changes": node, "no_button": rating}.get(failure, next_step)
    active = Frame(CANVAS, labels(("挑战结束", 960, 228), ("继续挑战", 960, 894)))

    def capture(state):
        if failure == "button_changes" and getattr(state, "started", False):
            state.frame = active
        state.started = world.war.frame is node

    def click(state, point):
        if failure == "pages":
            state.frame = details if state.frame is next_step else next_step

    state = drive(monkeypatch, world, initial, click, capture)
    launch = Mock()
    monkeypatch.setattr(world.war, "_launch", launch)
    with pytest.raises(task.CurrencyWarsUnavailable, match="上局结算"):
        world.war.start(loop=True)
    assert world.war.result is None and not world.war._loop_matches and not state.keys
    if failure == "pages":
        assert len(state.clicks) == task.MAX_SETTLEMENT_PAGES == 6
    elif failure == "no_receipt":
        assert 1 <= len(state.clicks) <= 2
    else:
        assert not state.clicks
    launch.assert_not_called()
    task.save_error_screenshot.assert_called_once()


@pytest.mark.parametrize("world", [registry.HIGH_FIREFLY, registry.HIGH_HERTA], indirect=True)
@pytest.mark.parametrize("failure", ["unknown", "error", "terminal", "stop"])
def test_loop_terminal_failure_cannot_return_as_settled_defeat(monkeypatch, world, failure):
    war = world.war
    state = drive(monkeypatch, world, page(Page.BATTLE))
    previous = task.CurrencyWarsUnavailable("已有现场")
    previous.screenshot = "existing.png"
    error = {"error": RuntimeError("异常中断"), "terminal": previous, "stop": RunStopRequested()}.get(failure)
    monkeypatch.setattr(war, "_play_with_restarts", Mock(return_value=home(), side_effect=error))
    with pytest.raises(RunStopRequested if failure == "stop" else task.CurrencyWarsUnavailable) as caught:
        war.start(resume=True, loop=True)
    assert not state.clicks and not state.keys
    if failure in ("stop", "terminal"):
        assert caught.value is error
        task.save_error_screenshot.assert_not_called()
    else:
        task.save_error_screenshot.assert_called_once()
        if failure == "unknown":
            assert "整局胜负未确认" in str(caught.value)
        else:
            assert caught.value.__cause__ is error


def test_rank_result_allows_same_next_button_on_the_promotion_page(monkeypatch, world):
    step = ("下一步", 959, 895)
    first = page(Page.MATCH_RESULT, ("对局胜利", 653, 242), step)
    promotion = page(Page.MATCH_RESULT, ("晋升成功", 959, 242), step)
    lobby = home()
    routes = {first: promotion, promotion: lobby}
    state = drive(monkeypatch, world, first, lambda s, _: setattr(s, "frame", routes[s.frame]))
    assert world.war._result_page(first) is promotion
    assert world.war._result_page(promotion) is lobby
    assert world.war.result is True and len(state.clicks) == 2


@pytest.mark.parametrize("has_next_page", (False, True))
def test_match_result_with_continue_button_returns_home_and_checks_rewards(monkeypatch, world, has_next_page):
    title = ("对局胜利", 960, 233)
    buttons = (("返回货币战争", 960, 899), ("继续挑战", 1200, 899))
    finish = Frame(CANVAS, labels(title, *buttons))
    rating = Frame(CANVAS, labels(title, *buttons, ("下一页", 840, 955)))
    lobby = page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961), ("18000/18000", 353, 1000))
    routes = {
        (rating, (840, 955)): finish,
        (finish, (960, 899)): lobby,
    }
    state = drive(monkeypatch, world, rating if has_next_page else finish,
                  lambda s, p: setattr(s, "frame", routes[s.frame, p]))

    assert world.war.start(resume=True)
    assert world.war.result is True
    assert state.clicks == [(f.page, p) for f, p in routes if has_next_page or f is not rating]
    world.cfg.save_timestamp.assert_called_once_with("currencywars_timestamp")


@pytest.mark.parametrize("return_recovers", (False, True))
def test_match_result_ignores_continue_when_return_button_is_unreadable(monkeypatch, world, return_recovers):
    title = ("对局胜利", 960, 233)
    continue_challenge = ("继续挑战", 1200, 899)
    unreadable = Frame(CANVAS, labels(title, continue_challenge))
    readable = Frame(CANVAS, labels(title, continue_challenge, ("返回货币战争", 960, 899)))
    lobby = page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961), ("18000/18000", 353, 1000))
    routes = {(readable, (960, 899)): lobby}

    def capture(state):
        if return_recovers and state.frame is unreadable and world.now[0] >= 0.6:
            state.frame = readable

    state = drive(monkeypatch, world, unreadable, lambda s, p: setattr(s, "frame", routes[s.frame, p]), capture)
    if return_recovers:
        assert world.war.start(resume=True)
        assert state.clicks == [(f.page, point) for f, point in routes]
        world.cfg.save_timestamp.assert_called_once_with("currencywars_timestamp")
    else:
        with pytest.raises(task.CurrencyWarsUnavailable, match="已确认整局胜利，未识别结算操作"):
            world.war.start(resume=True)
        assert state.frame is unreadable and not state.clicks and not state.keys
        world.cfg.save_timestamp.assert_not_called()
    assert world.war.result is True


def test_node_result_still_uses_continue_challenge(monkeypatch, world):
    node = Frame(CANVAS, labels(("挑战结束", 960, 233), ("继续挑战", 960, 899)))
    result = Frame(CANVAS, labels(("对局胜利", 960, 233), ("返回货币战争", 960, 899)))
    lobby = page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961), ("18000/18000", 353, 1000))
    routes = {(node, (960, 899)): result, (result, (960, 899)): lobby}
    state = drive(monkeypatch, world, node, lambda s, p: setattr(s, "frame", routes[s.frame, p]))

    assert node.page == Page.NODE_RESULT
    assert world.war.start(resume=True)
    assert world.war.result is True
    assert state.clicks == [(f.page, point) for f, point in routes]


def test_promotion_result_keeps_victory_when_rating_automatically_advances(monkeypatch, world):
    initial = Frame(CANVAS, labels(("挑战成功", 959, 234), ("小队生命值28", 961, 297),
                                   ("对局评价", 746, 376), ("B", 748, 555)))
    promoted = Frame(CANVAS, labels(("职级提升", 960, 191), ("资本帝王1", 960, 774),
                                    ("下一步", 961, 949)))
    final = Frame(CANVAS, labels(("返回货币战争", 960, 900)))
    assert initial.page == promoted.page == final.page == Page.MATCH_RESULT
    assert promoted.promoted_rank == 7
    matches = []
    monkeypatch.setattr(world.war, "_on_match_result", lambda frame: matches.append(frame))
    first = True

    def capture(state):
        nonlocal first
        if first:
            first = False
        elif state.frame is initial:
            state.frame = promoted

    state = drive(monkeypatch, world, initial, lambda s, _: setattr(s, "frame", final), capture)
    assert world.war._result_page(initial) is final
    assert state.clicks == [(Page.MATCH_RESULT, (961, 949))]
    assert world.war.result is True and matches == [initial]


def test_promotion_result_requires_a_rank_in_its_own_panel_and_standard_mode(world):
    naked = Frame(CANVAS, labels(("职级提升", 960, 191), ("下一步", 961, 949)))
    assert naked.page == Page.UNKNOWN
    promoted = Frame(CANVAS, labels(("职级提升", 960, 191), ("财富造物主1", 960, 774), ("下一步", 961, 949)))
    assert promoted.promoted_rank == 8
    world.war.mode = "overclock"
    world.war._record_match_result(promoted)
    assert world.war.result is None
    world.war.mode = "normal"
    world.war._record_match_result(promoted)
    assert world.war.result is True


def test_promotion_failure_detail_settles_the_loss_and_returns_home(monkeypatch, world):
    rating = Frame(CANVAS, labels(("挑战失败", 962, 289), ("对局评价", 960, 376),
                                  ("下一步", 962, 897)))
    loss = Frame(CANVAS, labels(("晋升失败", 547, 200), ("我的阵容", 822, 396),
                                ("标准博弈", 414, 480), ("下一页", 961, 900)))
    return_page = Frame(CANVAS, labels(("返回货币战争", 960, 900)))
    lobby = home()
    assert rating.page == loss.page == Page.MATCH_RESULT
    assert loss.result_heading == "晋升失败"
    pages = {rating: loss, loss: return_page, return_page: lobby}
    state = drive(monkeypatch, world, rating, lambda s, _: setattr(s, "frame", pages[s.frame]))
    assert world.war._play(rating) is lobby
    assert world.war.result is False
    assert [point for _, point in state.clicks] == [(962, 897), (961, 900), (960, 900)]


@pytest.mark.parametrize("won", (True, False))
def test_match_heading_without_buttons_preserves_outcome_after_battle(monkeypatch, world, won):
    fighting = battle(True)
    heading = Frame(CANVAS, labels(("对局胜利" if won else "对局失败", 960, 233)))
    final = Frame(CANVAS, labels(("返回货币战争", 960, 899)))
    lobby = home()
    assert heading.page is Page.MATCH_RESULT
    assert Frame(CANVAS, labels(("挑战成功" if won else "挑战失败", 960, 233))).page is Page.UNKNOWN
    reads = 0

    def capture(state):
        nonlocal reads
        reads += 1
        if reads == 3:
            state.frame = heading
        elif reads == 4:
            state.frame = final

    state = drive(monkeypatch, world, fighting, lambda s, point: setattr(s, "frame", lobby), capture)
    record = Mock()
    monkeypatch.setattr(world.war, "_on_match_result", record)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000, 18000), False))

    assert world.war.start(resume=True) is won
    assert world.war.result is won
    record.assert_called_once_with(heading)
    assert state.clicks == [(Page.MATCH_RESULT, (960, 899))]


def test_rank_can_use_the_formal_a7_name_when_the_badge_is_missed():
    frame = Frame(CANVAS, labels(("资本帝王1", 160, 322)))
    assert frame.rank_tier == 7


def test_standard_encounter_tries_the_left_card_and_confirm_when_ocr_misses_both(monkeypatch, world):
    initial = Frame(CANVAS, labels(("遭遇节点", 960, 154)))
    after = page(Page.BOARD, stage="1-7")
    state = drive(monkeypatch, world, initial, lambda s, p: setattr(s, "frame", after)
                  if p == (1083, 900) else None)
    assert world.war._choose(initial) is after
    assert state.clicks == [(Page.CHOICE, (666, 390)), (Page.CHOICE, (1083, 900))]


def test_high_budget_preserves_population_for_a_ready_key_support(high_lineup):
    sunset = model.Unit("星期日", True, True, 2)
    b = board(slot("front", 0, CORE), slot("front", 1), slot("back", 0, BAILU),
              slot("bench", 0, sunset), slot("bench", 1), slot("bench", 2),
              lineup=high_lineup, stage="1-7", gold=13, used=2, capacity=2, level=5,
              exp=(0, 8), final_node="3-7")
    assert lineup_policy.should_buy_exp(b, 4)
    assert not lineup_policy.should_refresh(b, 2, 0, experience_price=4)
    assert lineup_policy.should_refresh(b, 0, 0, experience_price=4)
    stranger = replace(b.slots[3], unit=model.Unit("托帕&账账", True, False, 1))
    no_support = replace(b, slots=(*b.slots[:3], stranger, *b.slots[4:]))
    no_support = replace(no_support, slots=(replace(no_support.slots[0], unit=replace(CORE, stars=1)),
                                          *no_support.slots[1:]))
    assert lineup_policy.should_refresh(no_support, 2, 0, experience_price=4)


@pytest.mark.parametrize(("stage", "expected"), (("1-3", False), ("1-4", True)))
def test_anaxa_buys_no_experience_before_1_4(stage, expected):
    """攻略：1-1 至 1-3 不买经验，1-4 起再按经验条升人口。"""
    b = board(slot("front", 0, CORE), slot("back", 0), slot("bench", 0, BAILU),
              lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP, stage=stage, used=1, capacity=1, level=3, exp=(0, 4), gold=20)
    assert lineup_policy.should_buy_exp(b, 4) is expected
    policy = registry.load_strategy(registry.HIGH_ANAXA).AUTONOMOUS_STRATEGY()
    action = policy.decide_prep(model.PrepSnapshot(b, experience_cost=4, deferred_ops=frozenset({"商店"})))
    assert isinstance(action, model.BuyExpAction) is expected


@pytest.mark.parametrize(("level", "hp", "bought"), ((8, 75, False), (9, 75, True), (8, 40, True)))
def test_anaxa_chases_a_three_star_core_only_from_level_9(level, hp, bought):
    """攻略：追三星排在上人口和补关键辅助之后，九级前二星那刻夏就够用；小队扛不住时照常补强。"""
    b = board(slot("front", 0, CORE), slot("bench", 0), slot("bench", 1),
              lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP, stage="2-1", used=1, capacity=1, level=level, hp=hp)
    offer = model.Offer(CORE.name, 1, (470, 194), 0, front=True)
    skipped = {}
    assert (lineup_policy.shop_purchase(b, (offer,), skipped=skipped) == offer) is bought
    policy = registry.load_strategy(registry.HIGH_ANAXA).AUTONOMOUS_STRATEGY()
    action = policy.decide_shop(model.ShopSnapshot(b, None, (offer,)))
    assert isinstance(action, model.BuyShopOfferAction) is bought
    assert (skipped.get(offer) == "已达到当前阶段星级目标") is not bought


@pytest.mark.parametrize(("bench", "hp", "refresh"), (
    ((), 100, False),
    ((CORE,), 100, False),
    ((CORE, replace(CORE, stars=1)), 100, True),
    ((), 40, True),
))
def test_anaxa_refreshes_for_a_three_star_only_two_copies_short(bench, hp, refresh):
    """九级起也只在离三星差两张以内时为三星刷新：三星要九张一星卡，后期商店很少再出一费卡，同名卡见到照买。
    小队扛不住时照常追星补强。"""
    crow = model.Unit("寒鸦", False, True, 2)
    field = (slot("front", 0, CORE), slot("front", 1, replace(SPARKLE, stars=2)), slot("back", 0, replace(CER, stars=2)),
             slot("back", 1, replace(SUNDAY, stars=2)), slot("back", 2, crow), slot("back", 3, BAILU))
    spare = tuple(slot("bench", index, unit) for index, unit in enumerate(bench))
    b = board(*field, *spare, *(slot("bench", index) for index in range(len(bench), 4)),
              lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP, stage="3-3", used=6, capacity=6, level=9, exp=(0, 72),
              gold=40, hp=hp)
    policy = registry.load_strategy(registry.HIGH_ANAXA).AUTONOMOUS_STRATEGY()
    action = policy.decide_shop(model.ShopSnapshot(b, 2, (), experience_cost=4))
    assert isinstance(action, model.RefreshShopAction) is refresh


SPARKLE = model.Unit("花火", True, False, 1)
SUNDAY = model.Unit("星期日", True, True, 1)
ROBIN = model.Unit("知更鸟", True, False, 1)
GUIDE_FIELD = (slot("front", 0, CORE), slot("front", 1, SPARKLE), slot("front", 2, ROBIN),
               slot("back", 0, CER), slot("back", 1, SUNDAY), slot("back", 2, BAILU))


@pytest.mark.parametrize(("fifth_rear", "victim"), (
    (model.Unit("寒鸦", False, True, 2), "白露"),
    # 没有寒鸦时白露是四连击的第四人，换下她会熄灭四连击，昔涟改换下不在连击里的缇宝。
    (model.Unit("缇宝", False, True, 1), "缇宝"),
))
def test_key_support_takes_the_seat_of_a_spare_combo_member(fifth_rear, victim):
    """复现 2026-11-21 难度 89 的 3-5、3-6：八人口满编，3-5 买到的昔涟在备战席坐了两场。换下白露要扣连击分，
    可那刻夏、刻律德菈、星期日、寒鸦仍点亮四连击。攻略在寒鸦、风堇到场后让白露退场，九人口前台有昔涟。"""
    field = (slot("front", 0, replace(CORE, equipment=2)), slot("front", 1, replace(SPARKLE, stars=2)),
             slot("front", 2, replace(ROBIN, stars=2)), slot("front", 3),
             slot("back", 0, replace(CER, stars=2)), slot("back", 1, BAILU), slot("back", 2, replace(SUNDAY, stars=2)),
             slot("back", 3, model.Unit("风堇", False, True, 1)), slot("back", 4, fifth_rear), slot("back", 5))
    full = board(*field, slot("bench", 0, model.Unit("昔涟", True, False, 1)), slot("bench", 1),
                 lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP, stage="3-6", used=8, capacity=8, level=8, hp=25)

    moves = formation.deployment(full)
    assert [(source.unit.name, target.zone, target.index) for source, target in moves] == [
        (victim, "bench", 1), ("昔涟", "front", 3)]
    for move in moves:
        full = apply_deployment(full, move)
    assert formation.deployment(full) == ()


@pytest.mark.parametrize(("second", "lead", "mover"), (
    (replace(SUNDAY, stars=2), CER, "星期日"),
    # 没有星期日时，攻略要求前期站前台的刻律德菈补上：排在她前面的前台角色还坐不满前台。
    (model.Unit("缇宝", False, True, 1), CER, "刻律德菈"),
    # 后台只剩卡面推荐后台的角色时照推荐站位，前台空着。
    (model.Unit("缇宝", False, True, 1), model.Unit("不死途", False, True, 1), None),
))
def test_anaxa_fills_an_empty_front_seat_from_the_back(second, lead, mover):
    """复现 2026-11-21 难度 89 第七轮 3-7：九人口满编，没有昔涟，前台只坐了那刻夏、花火、知更鸟，第四格整局空着，
    前台少一人，出战就少一人。卡面标记是游戏推荐：后台有推荐也能站前台的星期日时把她挪上去。"""
    rear = (slot("back", 0, lead), slot("back", 1, second), slot("back", 2, BAILU),
            slot("back", 3, model.Unit("千冶·刃", False, True, 1)), slot("back", 4, model.Unit("风堇", False, True, 1)),
            slot("back", 5, model.Unit("寒鸦", False, True, 1)))
    field = (slot("front", 0, replace(CORE, equipment=3)), slot("front", 1, SPARKLE), slot("front", 2, ROBIN),
             slot("front", 3), *rear)
    full = board(*field, slot("bench", 0), slot("bench", 1), lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP,
                 stage="3-7", used=9, capacity=9, level=9, hp=34)
    moves = lineup_policy.deployment(full)
    assert [(source.unit.name, target) for source, target in moves] == ([(mover, field[3])] if mover else [])
    for move in moves:
        full = apply_deployment(full, move)
    assert lineup_policy.deployment(full) == ()


def settle_deployment(current):
    """按部署方案逐步执行，直到不再有移动。"""
    for _ in range(6):
        moves = formation.deployment(current)
        if not moves:
            return current
        for move in moves:
            current = apply_deployment(current, move)
    raise AssertionError("部署没有收敛")


def zone_names(current, zone):
    return [s.unit.name for s in sorted(current.slots, key=lambda s: s.index) if s.zone == zone and s.unit]


def test_anaxa_front_follows_the_guide_from_four_to_six_members():
    """复现 2026-11-21 难度 89 第七轮 1-3～1-7：二星星期日顶掉知更鸟后进了后台，1-3 前台只剩那刻夏；之后前台一直缺一两人。
    攻略让刻律德菈前期和星期日一起站前台、开局给那刻夏挂军功，白露留后台；花火到场按五人口过渡换下知更鸟；
    六人口知更鸟回来时刻律德菈让出前台，回后台一号位。"""
    lineup = registry.load_strategy(registry.HIGH_ANAXA).LINEUP
    b = board(slot("front", 0, CORE), slot("front", 1, ROBIN), slot("front", 2), slot("front", 3),
              slot("back", 0, CER), slot("back", 1, BAILU), slot("back", 2), slot("back", 3),
              slot("bench", 0, replace(SUNDAY, stars=2)), slot("bench", 1),
              lineup=lineup, stage="1-3", used=4, capacity=4, level=4)

    # 星期日直接上前台，不先进后台再挪。
    assert [(source.unit.name, target.zone) for source, target in lineup_policy.deployment(b)] == [
        ("知更鸟", "bench"), ("星期日", "front")]
    b = settle_deployment(b)
    assert zone_names(b, "front") == ["那刻夏", "刻律德菈", "星期日"] and zone_names(b, "back") == ["白露"]
    b = settle_deployment(replace(b, capacity=5, level=5))
    assert zone_names(b, "front") == ["那刻夏", "刻律德菈", "星期日", "知更鸟"] and zone_names(b, "back") == ["白露"]
    empty_bench = next(s for s in b.slots if s.zone == "bench" and not s.occupied)
    b = settle_deployment(replace(b, slots=tuple(replace(s, occupied=True, unit=SPARKLE) if s == empty_bench else s
                                                 for s in b.slots)))
    assert zone_names(b, "front") == ["那刻夏", "刻律德菈", "星期日", "花火"] and zone_names(b, "back") == ["白露"]
    b = settle_deployment(replace(b, capacity=6, level=6))
    assert zone_names(b, "front") == ["那刻夏", "知更鸟", "星期日", "花火"]
    assert zone_names(b, "back") == ["刻律德菈", "白露"]
    assert next(s for s in b.slots if s.zone == "back" and s.index == 0).unit == CER


@pytest.mark.parametrize("stage", ("2-2", "2-4"))
def test_cerydra_yields_the_front_by_guide_order_regardless_of_stars_and_gear(stage):
    """复现 2026-11-22 难度 89 的 2-2～2-6：刻律德菈二星、穿了三件装备，按星级和装备加分算，前台优先级高过一星的知更鸟、
    星期日，一直守在前台第 4 格，星期日在后台；2-4 买到的昔涟在备战席坐到 2-6。攻略前台顺序是那刻夏、花火、知更鸟、
    昔涟、星期日，最后才是刻律德菈：排在她前面的角色坐得满前台时，她回后台一号位，不看星级和装备。"""
    front = (slot("front", 0, replace(CORE, equipment=3)), slot("front", 1, replace(SPARKLE, stars=2)),
             slot("front", 2, ROBIN), slot("front", 3, replace(CER, stars=2, equipment=3)))
    rear = [slot("back", 0, BAILU), slot("back", 1, SUNDAY), *(slot("back", index) for index in range(2, 6))]
    bench = [slot("bench", index) for index in range(9)]
    used = 6
    if stage == "2-4":
        # 2-2 升到七人口后放进后台的云璃、2-4 买到的昔涟，备战席另有等合成的星期日和花火。
        rear[2] = slot("back", 2, model.Unit("云璃", True, True, 1, output=True))
        bench[:3] = (slot("bench", 0, SUNDAY), slot("bench", 1, SPARKLE),
                     slot("bench", 2, model.Unit("昔涟", True, False, 1)))
        used = 7
    b = board(*front, *rear, *bench, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP, stage=stage,
              used=used, capacity=used, level=used, hp=100)

    b = settle_deployment(b)
    if stage == "2-2":
        assert zone_names(b, "front") == ["那刻夏", "花火", "知更鸟", "星期日"]
        assert zone_names(b, "back") == ["刻律德菈", "白露"]
    else:
        assert zone_names(b, "front") == ["那刻夏", "花火", "知更鸟", "昔涟"]
        assert zone_names(b, "back") == ["刻律德菈", "星期日", "白露"]
        assert "云璃" in zone_names(b, "bench")
    assert next(s for s in b.slots if s.zone == "back" and s.index == 0).unit.name == "刻律德菈"


def test_front_only_key_support_moves_a_flexible_filler_back():
    """九人口满编时补位的星期日坐着前台，买到只能站前台的昔涟：星期日退到后台，换下多出来的连击角色白露，
    昔涟补上前台，阵容与攻略九人口一致。"""
    front = (slot("front", 0, replace(CORE, equipment=3)), slot("front", 1, SPARKLE), slot("front", 2, ROBIN),
             slot("front", 3, replace(SUNDAY, stars=2)))
    rear = (slot("back", 0, CER), slot("back", 1, model.Unit("寒鸦", False, True, 1)),
            slot("back", 2, model.Unit("风堇", False, True, 1)), slot("back", 3, model.Unit("千冶·刃", False, True, 1)),
            slot("back", 4, BAILU), slot("back", 5))
    bench = (slot("bench", 0, model.Unit("昔涟", True, False, 1)), slot("bench", 1))
    full = board(*front, *rear, *bench, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP, stage="3-5",
                 used=9, capacity=9, level=9, hp=55)
    moves = formation.deployment(full)
    assert [(source.unit.name, target.zone, target.index) for source, target in moves] == [
        ("白露", "bench", 1), ("星期日", "back", 4), ("昔涟", "front", 3)]
    for move in moves:
        full = apply_deployment(full, move)
    assert formation.deployment(full) == ()


def test_anaxa_stops_searching_once_the_core_sparkle_and_combo_are_in_place():
    """攻略：那刻夏二星、花火、四连击都到位就停搜升级。之后只在新开人口位时为还没有的关键辅助刷新，九级起再追星；
    缺花火时照常搜，小队扛不住时照常追星补强。"""
    settled = board(*GUIDE_FIELD, *(slot("bench", index) for index in range(4)),
                    lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP, stage="2-3", used=6, capacity=6, level=6,
                    exp=(0, 36), gold=30)
    assert shop_rules.search_settled(settled)
    assert not lineup_policy.should_refresh(settled, 2, 0, experience_price=4)
    assert not lineup_policy.should_refresh(settled, 0, 0, experience_price=4)
    opened = replace(settled, capacity=7, slots=(*settled.slots, slot("back", 3)))
    assert lineup_policy.should_refresh(opened, 2, 0, experience_price=4)
    assert lineup_policy.should_refresh(replace(settled, level=9), 2, 0, experience_price=4)
    no_sparkle = replace(settled, used=5, slots=(GUIDE_FIELD[0], slot("front", 1), *settled.slots[2:]))
    assert not shop_rules.search_settled(no_sparkle)
    assert lineup_policy.should_refresh(no_sparkle, 2, 0, experience_price=4)
    assert not shop_rules.search_settled(replace(settled, hp=40))
    assert lineup_policy.should_refresh(replace(settled, hp=40), 2, 0, experience_price=4)


def test_anaxa_counts_a_one_star_core_as_settled_from_the_second_plane():
    """核心迟迟升不了二星时，第二位面起一星那刻夏在场也算停搜：不再为它反复刷新，见到同名卡照买。第一位面照常找二星。"""
    b = board(slot("front", 0, replace(CORE, stars=1)), *GUIDE_FIELD[1:], *(slot("bench", index) for index in range(4)),
              lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP, stage="2-3", used=6, capacity=6, level=6, exp=(0, 36), gold=30)
    assert shop_rules.search_settled(b)
    assert not lineup_policy.should_refresh(b, 2, 0, experience_price=4)
    copy = model.Offer(CORE.name, 1, (470, 194), 0, front=True)
    assert lineup_policy.shop_purchase(b, (copy,), experience_price=4) == copy
    early = replace(b, stage="1-5")
    assert not shop_rules.search_settled(early)
    assert lineup_policy.should_refresh(early, 2, 0, experience_price=4)


@pytest.mark.parametrize(("core", "hp", "limit"), ((None, 75, 2), (replace(CORE, stars=1), 75, 6), (None, 40, 6)))
def test_anaxa_refreshes_at_most_twice_per_node_while_the_core_is_missing(core, hp, limit):
    """一张那刻夏都没有时搜牌命中率低，每节点最多刷两次，省下的钱先升人口；已有那刻夏或小队扛不住时照常找。"""
    b = board(slot("front", 0, FILLER), slot("back", 0, CER), slot("back", 1, SUNDAY), slot("back", 2, BAILU),
              slot("bench", 0, core), slot("bench", 1), slot("bench", 2), lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP,
              stage="1-5", used=4, capacity=4, level=4, exp=(0, 16), gold=30, hp=hp)
    assert lineup_policy.should_refresh(b, 2, limit - 1, experience_price=4)
    assert not lineup_policy.should_refresh(b, 2, limit, experience_price=4)


def test_anaxa_levels_up_once_settled_even_without_a_ready_bench_card():
    """停搜升级：到位后直接升人口，新开的位置再找关键辅助补上；没到位时仍要有能上场的候补才升。"""
    settled = board(*GUIDE_FIELD, slot("bench", 0), lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP,
                    stage="2-3", used=6, capacity=6, level=6, exp=(28, 36), gold=30)
    assert lineup_policy.should_buy_exp(settled, 4)
    unsettled = replace(settled, slots=(GUIDE_FIELD[0], slot("front", 1, FILLER), *settled.slots[2:]))
    assert not lineup_policy.should_buy_exp(unsettled, 4)


def test_anaxa_buys_a_missing_key_support_on_sight_once_settled():
    """停搜后，攻略九人口的关键辅助（如昔涟）见到就买，满编、候补多也不暂缓；其他没设星级目标的角色照旧暂缓。"""
    reserves = tuple(slot("bench", index, model.Unit(name, False, True, 1))
                     for index, name in enumerate(("缇宝", "白露", "刻律德菈", "星期日", "寒鸦")))
    b = board(*GUIDE_FIELD, *reserves, slot("bench", 5), slot("bench", 6), lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP,
              stage="3-4", used=6, capacity=6, level=8, exp=(0, 60), gold=30)
    cyrene = model.Offer("昔涟", 4, (1280, 194), 3, front=True)
    deathless = model.Offer("不死途", 4, (1549, 194), 4, back=True)
    skipped = {}
    assert lineup_policy.shop_purchase(b, (deathless, cyrene), experience_price=4, skipped=skipped) == cyrene
    assert skipped[deathless] == "已满编且候补较多，暂缓未设追星目标的角色"


def test_lineup_never_buys_copies_of_off_roster_cards():
    """阵容外的卡会立即出售，场上那张也不为它买同名卡。没设星级目标的阵容角色只补能立即合成的第三张。"""
    lingsha = model.Unit("灵砂", True, True, 1)
    b = board(slot("front", 0, CORE), slot("back", 0, lingsha), slot("bench", 0), slot("bench", 1), slot("bench", 2),
              lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP, stage="1-2", used=2, capacity=3, gold=13)
    copy = model.Offer("灵砂", 1, (470, 194), 0, back=True)
    skipped = {}
    assert shop_rules.shop_purchase(b, (copy,), skipped=skipped) is None
    assert skipped[copy] == "阵容外角色不买同名卡"
    tribbie = model.Unit("缇宝", False, True, 1)
    single = replace(b, gold=20, slots=(b.slots[0], slot("back", 0, tribbie), *b.slots[2:]))
    offer = model.Offer("缇宝", 4, (470, 194), 0, back=True)
    skipped = {}
    assert shop_rules.shop_purchase(single, (offer,), skipped=skipped) is None
    assert skipped[offer] == "未设追星目标，只在能立即合成时补买"
    pair = replace(single, slots=(*single.slots[:2], slot("bench", 0, tribbie), *single.slots[3:]))
    assert shop_rules.has_merge_pair(pair)
    assert shop_rules.shop_purchase(pair, (offer,)) == offer


@pytest.mark.parametrize("core_stars", (1, 2))
def test_anaxa_fillers_skip_front_slots_the_core_guards(core_stars):
    """二星那刻夏在前台、连击辅助在场时，部署不让阵容外的输出上前台。补位只看后台空位，免得买下就卖；
    核心还没二星时前台空位照常补。"""
    field = (slot("front", 0, replace(CORE, stars=core_stars)), *GUIDE_FIELD[1:], slot("front", 3))
    b = board(*field, slot("bench", 0), slot("bench", 1), lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP,
              stage="2-1", used=6, capacity=7, level=7, gold=20, hp=100)
    herta = model.Offer("大黑塔", 2, (742, 194), 1, front=True, back=False)
    skipped = {}
    assert (lineup_policy.shop_purchase(b, (herta,), skipped=skipped) == herta) is (core_stars == 1)
    assert (skipped.get(herta) == "过渡角色没有可部署的空位") is (core_stars == 2)
    topaz = model.Offer("托帕&账账", 1, (473, 194), 0, back=True)
    skipped = {}
    assert lineup_policy.shop_purchase(replace(b, slots=(*b.slots, slot("back", 3))), (herta, topaz), skipped=skipped) == topaz
    assert (skipped[herta] == "过渡角色没有可部署的空位") is (core_stars == 2)


def test_off_roster_bench_keeps_one_filler_only_in_the_first_plane():
    """阵容外的卡立即出售。第一位面留一张最能补位的过渡卡；特殊对象、带装备或星级未读清的卡不在此出售。"""
    filler = slot("bench", 0, model.Unit("瓦尔特", True, True, 1, equipment=0))
    stronger = slot("bench", 1, model.Unit("海瑟音", True, True, 2, equipment=0))
    kept = (slot("bench", 2, replace(BAILU, equipment=0)),
            slot("bench", 3, model.Unit("星神★阿哈", True, True, 1, equipment=0)),
            slot("bench", 4, model.Unit("托帕&账账", True, False, 1, equipment=1)),
            slot("bench", 5, model.Unit("灵砂", True, True, None, equipment=0)))
    team = board(slot("front", 0, CORE), filler, stronger, *kept, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP,
                 stage="1-4", used=1, capacity=1)
    assert shop_rules.off_roster_bench(team) == (filler,)
    assert shop_rules.off_roster_bench(replace(team, stage="2-1")) == (filler, stronger)
    assert shop_rules.off_roster_bench(replace(team, lineup=None)) == ()


def test_shop_no_longer_buys_off_roster_healers_just_for_healing():
    """复现 2026-11-21 难度 89 第 10 局 1-7：5/5 满编、生命值不到 55 时，商店按「补一名生存角色」买下阵容外的治疗，
    部署不让它上场，随即卖掉，卖了再买（这个节点 7 次）。小队掉血来自限定行动内没打完怪物，治疗多一个影响不大：
    商店不再为凑治疗或生存位买阵容外角色，场上没有治疗时也不买；有空位时只当普通过渡卡补人数。"""
    healers = (model.Offer("灵砂", 1, (473, 194), 0, front=True, back=True),
               model.Offer("娜塔莎", 2, (742, 194), 1, back=True),
               model.Offer("罗刹", 3, (1011, 194), 2, back=True))
    bench = tuple(slot("bench", index) for index in range(3))
    five = (slot("front", 0, CORE), slot("front", 1, SPARKLE), slot("back", 0, CER), slot("back", 1, SUNDAY),
            slot("back", 2, BAILU))
    full = board(*five, *bench, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP, stage="2-4",
                 used=5, capacity=5, level=5, exp=(0, 20), gold=17, hp=48)
    skipped = {}
    assert shop_rules.shop_purchase(full, healers, experience_price=4, skipped=skipped) is None
    assert skipped == dict.fromkeys(healers, "本轮无需该角色补阵")
    no_healer = replace(full, slots=(*five[:4], slot("back", 2, FILLER), *bench))
    assert shop_rules.shop_purchase(no_healer, healers, experience_price=4) is None

    open_rear = replace(full, used=4, slots=(*five[:4], slot("back", 2), *bench))
    assert shop_rules.shop_purchase(open_rear, healers, experience_price=4) == healers[0]


def test_two_sustain_cards_do_not_keep_swapping_places():
    """复现 2026-11-21 难度 89 第 3 局 1-9：满编、生命值 48 时部署为凑两名生存角色，把场上的长夜月换成备战席的
    灵砂，下一轮又换回来，两次拖动都等到时限才暂缓部署。部署不再为凑生存角色换人，两张卡都留在原位。"""
    evernight = model.Unit("长夜月", True, True, 1, equipment=0)
    lingsha = model.Unit("灵砂", True, True, 1, equipment=0)
    hanya = model.Unit("寒鸦", False, True, 1)
    field = (slot("front", 0, CORE), slot("front", 1, SPARKLE), slot("back", 0, CER), slot("back", 1, SUNDAY),
             slot("back", 2, hanya))
    team = board(*field, slot("back", 3, evernight), slot("bench", 0, lingsha), slot("bench", 1),
                 lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP, stage="1-9", used=6, capacity=6, level=6, gold=5, hp=48)
    assert formation.deployment(team) == ()
    swapped = replace(team, slots=(*field, slot("back", 3, lingsha), slot("bench", 0, evernight), slot("bench", 1)))
    assert formation.deployment(swapped) == ()


def test_preparation_sells_an_off_roster_bench_card_right_away(monkeypatch, world):
    """阵容外的卡不占备战席：部署之后、商店之前，已读出姓名的阵容外角色直接出售。"""
    stage = "2-1"
    stranger = slot("bench", 0, model.Unit("海瑟音", True, True, 1, equipment=0))
    team = board(slot("front", 0, CORE), slot("back", 0, CER), stranger, slot("bench", 1),
                 lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP, stage=stage, used=2, capacity=2, gold=0)
    cleared = replace(team, slots=(*team.slots[:2], slot("bench", 0), slot("bench", 1)))
    frame = page(Page.BOARD, ("出战", 1818, 750), stage=stage, gold=0, capacity=(2, 2))
    current, sold = [team], []

    def sell(f, target, *, identified=False):
        sold.append((target.unit.name, identified))
        current[0] = cleared
        return f

    world.war.lineup = team.lineup
    monkeypatch.setattr(world.war, "_settle_board", lambda f: f)
    monkeypatch.setattr(world.war, "_collect_preparation_rewards", lambda f: (f, True))
    monkeypatch.setattr(world.war, "_read_board", lambda f, **_: (f, current[0]))
    monkeypatch.setattr(world.war, "_sell_for_space", sell)
    monkeypatch.setattr(world.war, "_shop_needs_visit", lambda *_: False)
    monkeypatch.setattr(world.war, "_finish_preparation", lambda f, b: f)
    drive(monkeypatch, world, frame)

    assert world.war._prepare(frame) is frame
    assert sold == [("海瑟音", True)]



def test_halo_reselection_tutorial_is_recognized_by_text_and_highlight(monkeypatch, world):
    markup = (("备战阶段", 469, 46), ("2-1", 471, 78), ("提示：现在你可以重选主角光", 460, 240),
              ("环。", 315, 277), ("5/6", 960, 262), ("出战", 1818, 750))
    image = CANVAS.copy()
    ImageDraw.Draw(image).line((19, 120, 231, 120), fill=(62, 248, 245), width=3)
    initial = Frame(image, labels(*markup))
    assert initial.page == Page.HALO_TIP
    assert Frame(CANVAS, labels(*markup)).page != Page.HALO_TIP
    tutorial = Frame(CANVAS, labels(("2-1主角光环与奇遇详情", 632, 64),
                                    ("前往重选会同时重选主角角色和光环。", 992, 213),
                                    ("重选主角", 836, 711)))
    detail = Frame(CANVAS, labels(("2-1", 509, 63), ("主角光环与奇遇详情", 650, 64), ("重选主角", 836, 711)))
    after = page(Page.BOARD, stage="2-1")
    routes = {(initial, (125, 170)): tutorial, (tutorial, (992, 213)): detail, (detail, (1862, 65)): after}
    state = drive(monkeypatch, world, initial, lambda s, point: setattr(s, "frame", routes[s.frame, point]))
    assert world.war._play_step(initial) is tutorial
    assert world.war._play_step(tutorial) is detail
    assert world.war._play_step(detail) is after
    assert [point for _, point in state.clicks] == [(125, 170), (992, 213), (1862, 65)]


def test_core_pair_can_use_the_last_bench_slot_when_an_ungeared_filler_can_make_space(high_lineup):
    low = replace(CORE, stars=1, equipment=2)
    filler = replace(FILLER, equipment=0)
    b = board(slot("front", 0, low), slot("back", 0, BAILU),
              slot("bench", 0, filler), slot("bench", 1),
              lineup=high_lineup, stage="1-5", gold=9, used=2, capacity=2)
    copy = model.Offer(CORE.name, 1, (500, 194), 0, True)
    assert lineup_policy.shop_purchase(b, (copy,)) == copy
    geared = replace(b, slots=(*b.slots[:2], replace(b.slots[2], unit=replace(filler, equipment=1)), b.slots[3]))
    assert lineup_policy.shop_purchase(geared, (copy,)) is None


@pytest.mark.parametrize("debug_enabled", (False, True))
def test_high_preparation_diagnoses_skipped_purchase_and_retained_bench(
    monkeypatch, world, high_lineup, debug_enabled,
):
    stage, shop_button, fight_button = "2-4", (1624, 983), (1818, 751)
    team = board(slot("front", 0, CORE), slot("back", 0, BAILU),
                 slot("bench", 0, replace(CORE, stars=1)),
                 slot("bench", 1, model.Unit("知更鸟", True, False, 2, equipment=0)),
                 slot("bench", 2), replace(slot("bench", 3, occupied=True), blocked=True),
                 slot("bench", 4, occupied=True),
                 lineup=high_lineup, stage=stage, gold=2, used=2, capacity=2, level=9)
    initial = page(Page.BOARD, ("商店", *shop_button), ("出战", *fight_button), stage=stage, gold=2)
    # 直接给策略传入异常报价，验证其独立的价格保护和跳过原因。
    offers = (model.Offer("那刻夏", 1, (470, 192), 0), model.Offer("花火", 4, (730, 192), 1),
              model.Offer("真珠", 3, (990, 192), 2, stars=2))
    shop = page(Page.SHOP, ("收起", *shop_button), offers=offers, stage=stage, gold=2, shop_refresh_price=None)
    fighting = battle(True)
    routes = {(initial, shop_button): shop, (shop, shop_button): initial, (initial, fight_button): fighting}
    world.war.lineup = high_lineup
    monkeypatch.setattr(world.war, "_read_board", lambda f: (f, team))
    monkeypatch.setattr(world.war, "_next_deployment", lambda _: None)
    monkeypatch.setattr(task.log.logger, "isEnabledFor", lambda _: debug_enabled)
    debug = Mock()
    monkeypatch.setattr(task.log, "debug", debug)

    def click(state, point):
        state.frame = routes[state.frame, point]

    state = drive(monkeypatch, world, initial, click)
    assert world.war._prepare(initial) is fighting
    assert state.clicks == [(Page.BOARD, shop_button), (Page.SHOP, shop_button), (Page.BOARD, fight_button)]
    messages = [call.args[0] for call in debug.call_args_list]
    shop_logs = [msg for msg in messages if "商店，本轮" in msg]
    bench_logs = [msg for msg in messages if "备战席商店腾位筛选" in msg]
    if debug_enabled:
        assert len(shop_logs) == 1
        assert "那刻夏（1 星，1 金）保留最后一格" in shop_logs[0]
        assert "花火（1 星，4 金）报价不符合购买规则" in shop_logs[0]
        assert "真珠（2 星，3 金）金币不足" in shop_logs[0]
        assert bench_logs and "知更鸟（常规清理仅考虑一星卡）" in bench_logs[0]
        assert "第 4 格（卡位不可用）" in bench_logs[0]
        assert "第 5 格（占用对象未确认）" in bench_logs[0]
    else:
        assert not shop_logs and not bench_logs


def test_bench_return_uses_original_portrait_or_a_unique_scaled_match():
    rng = np.random.default_rng(71)
    portrait = rng.integers(0, 256, (61, 60, 3), dtype=np.uint8)
    face = cv2.resize(portrait[2:50], None, fx=1.12, fy=1.12)
    source = model.Slot("bench", 0, (440, 912), True, CORE)
    target = model.Slot("front", 1, (888, 405), False)
    other = model.Slot("front", 0, (745, 405), True, BAILU)
    state = board(source, target, other)
    image = CANVAS.copy()
    image.paste(Image.fromarray(face), (855, 380))
    landed = Frame(image.copy(), ())
    assert not landed.slot_portrait_matches(target.point, portrait)
    runner = task.StrategyRunner()
    assert runner._return_matches(landed, source, target, portrait, state)
    image.paste(Image.fromarray(face), (712, 380))
    ambiguous = Frame(image, ())
    assert not runner._return_matches(ambiguous, source, target, portrait, state)
    original = replace(target, occupied=True, unit=CORE)
    spare = replace(source, occupied=False, unit=None)
    runner._hold_move(board(spare, original, other), (original, spare))
    runner._held_face = landed.slot_mark(target.point)
    assert runner._return_matches(ambiguous, source, target, portrait, state)


def test_high_star_count_ignores_the_glow_joining_two_stars():
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    x, y = 888, 405
    draw.rectangle((x - 16, y + 36, x + 16, y + 40), fill=(226, 177, 100))
    for dx in (-9, 9):
        draw.polygon([(x + dx, y + 31), (x + dx + 7, y + 38),
                      (x + dx, y + 45), (x + dx - 7, y + 38)], fill=(252, 212, 122))
    candidate = model.Slot("front", 1, (x, y), True)
    frame = Frame(image, ())
    assert frame.card_stars(candidate, separate_glow=True) == 2



def test_herta_star_read_does_not_treat_an_off_center_surviving_star_as_one_star():
    x, y = 888, 405
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    for position in (x - 12, x + 12):
        draw.polygon([(position, y + 32), (position + 6, y + 38),
                      (position, y + 44), (position - 6, y + 38)], fill=(150, 223, 255))
    candidate = model.Slot("front", 1, (x, y), True)
    full = Frame(image, ())
    assert full.card_stars(candidate, separate_glow=True) == 2
    covered = image.copy()
    ImageDraw.Draw(covered).rectangle((x - 25, y + 26, x, y + 50), fill=(35, 30, 74))
    frame = Frame(covered, ())
    assert frame.card_stars(candidate, separate_glow=True) is None
    frame.options = registry.load_strategy(registry.A820_ANAXA).MODE_FRAME_OPTIONS["normal"]
    assert frame.card_stars(candidate, separate_glow=True) == 1


def test_high_star_count_does_not_add_another_color_to_the_same_star_row():
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    x, y = 745, 405
    for dx, color in ((-11, (150, 223, 255)), (7, (150, 223, 255)), (24, (250, 211, 120))):
        draw.polygon([(x + dx, y + 32), (x + dx + 6, y + 38),
                      (x + dx, y + 44), (x + dx - 6, y + 38)], fill=color)
    frame = Frame(image, ())
    assert frame.card_stars(model.Slot("front", 0, (x, y), True), separate_glow=True) == 2


@pytest.mark.parametrize("identifier,core,cost", [
    (registry.HIGH_FIREFLY, "流萤", 2),
    (registry.HIGH_SERVAL, "希露瓦", 4),
])
def test_high_candidates_use_their_own_core_and_live_catalog_cost(identifier, core, cost):
    module = registry.load_strategy(identifier)
    strategy = module.AUTONOMOUS_STRATEGY() if identifier == registry.HIGH_FIREFLY else None
    b = board(slot("front", 0, CORE), slot("front", 1), slot("bench", 0), slot("bench", 1),
              lineup=None if strategy else module.LINEUP, stage="2-2", used=1, capacity=2, gold=16)
    candidate = model.Offer(core, cost, (500, 194), 0, True)
    actual = replace(b, slots=(replace(b.slots[0], unit=model.Unit(core, True, False, 2, True)), *b.slots[1:]))
    if strategy:
        assert not strategy._view(b).core_ready
        action = strategy.decide_shop(model.ShopSnapshot(b, None, (candidate,)))
        assert isinstance(action, model.BuyShopOfferAction) and action.offer == candidate
        refused = strategy.decide_shop(model.ShopSnapshot(b, None, (replace(candidate, cost=1),)))
        assert isinstance(refused, model.CloseShopAction)
        actual = strategy._view(actual)
    else:
        assert not b.core_ready
        policy = module.AUTONOMOUS_STRATEGY()
        assert policy.decide_shop(model.ShopSnapshot(b, None, (candidate,))) == model.BuyShopOfferAction(candidate)
        assert policy.decide_shop(model.ShopSnapshot(b, None, (replace(candidate, cost=1),))) == model.CloseShopAction()
    assert actual.core_ready


@pytest.mark.parametrize("caption,expected", [
    ("1刷新还剩8次", (1, 8)),
    ("免费刷新还剩10次", (0, 10)),
    ("1刷新还剩100次", None),
])
def test_halo_reads_high_rank_refresh_quota(caption, expected):
    frame = Frame(CANVAS, labels((caption, 960, 135)))
    assert frame.halo_refresh_status() == expected


def test_high_reward_space_treats_off_roster_healers_as_ordinary_reserves(high_lineup):
    b = board(slot("front", 0, CORE), slot("back", 0, BAILU),
              slot("back", 1, model.Unit("真珠", False, True, 1, equipment=1)),
              slot("bench", 0, model.Unit("娜塔莎", False, True, 1, equipment=0)),
              slot("bench", 1, model.Unit("风堇", False, True, 1, equipment=1)),
              slot("bench", 2, model.Unit("藿藿", False, True, 1, equipment=0)),
              lineup=high_lineup, stage="3-1", used=3, capacity=3)
    # 治疗多一个影响不大：阵容外的娜塔莎、藿藿不再留作生存候补，场上有几名治疗都可以腾位；风堇是阵容角色。
    assert lineup_policy.disposable_bench(b) == (b.slots[3], b.slots[5])
    without_pearl = replace(b, slots=(*b.slots[:2], *b.slots[3:]), used=2)
    assert lineup_policy.disposable_bench(without_pearl) == (without_pearl.slots[2], without_pearl.slots[4])


@pytest.mark.parametrize("a820", [False, True])
def test_shop_and_recruitment_normalize_blade_aliases_without_changing_blade(a820):
    names = ("干冶·刃", "千冶刃", "刃")
    expected = ("千冶·刃", "千冶·刃", "刃")
    recruit = Frame(CANVAS, labels(*((name, 485 + i * 269, 390) for i, name in enumerate(names))))
    recruit.options = registry.load_strategy(registry.A820_ANAXA).MODE_FRAME_OPTIONS["normal"] if a820 else ui.FrameOptions()
    assert tuple(card.text for card in recruit.recruitment_cards) == expected
    shop = Frame(CANVAS, labels(*((f"{name}4", 485 + i * 269, 310) for i, name in enumerate(names))))
    shop.options = recruit.options
    assert tuple(card.name for card in shop.offers) == expected


def test_two_star_shop_offer_uses_displayed_quote_and_considers_existing_core(monkeypatch, high_lineup):
    image = CANVAS.copy()
    f = Frame(image, labels(("那刻夏", 1244, 310)))
    monkeypatch.setattr(f, "read_local", lambda *_args, **_kwargs: "3")
    assert len(f.offers) == 1
    offer = f.offers[0]
    assert offer.cost == 3 and offer.stars == 2 and offer.column == 3
    b = board(slot("front", 0, replace(CORE, stars=1, equipment=0)), slot("back", 0, BAILU),
              slot("bench", 0), slot("bench", 1), stage="3-2", used=2, capacity=2,
              gold=7, lineup=high_lineup, final_node="3-7")
    assert lineup_policy.shop_purchase(b, (offer,)) == offer
    assert lineup_policy.shop_purchase(b, (replace(offer, cost=1),)) is None
    assert lineup_policy.shop_purchase(replace(b, gold=2), (offer,)) is None
    assert not lineup_policy.merge_purchase(b, offer)
    no_price = Frame(image, labels(("那刻夏", 1244, 310)))
    monkeypatch.setattr(no_price, "read_local", lambda *_args, **_kwargs: None)
    assert not no_price.offers


@pytest.mark.parametrize("names,expected", [
    (("遭遇其二", "遭遇其三"), "遭遇其二"),
    (("遭遇其4", "遭遇其3"), "遭遇其3"),
    (("随机事件", "未知遭遇"), None),
])
def test_encounter_picks_the_lowest_visible_difficulty(world, names, expected):
    frame = page(Page.CHOICE, (names[0], 666, 390), (names[1], 1252, 390), choice="遭遇节点")
    assert (world.war._choice_option(frame) or Label("", (0, 0))).text == (expected or "")


def test_wide_population_crop_only_overrides_when_board_matches(monkeypatch):
    markup = labels(("备战阶段", 465, 45), ("3-7", 465, 79), ("111/11", 938, 261))
    f = Frame(CANVAS, markup)
    monkeypatch.setattr(f, "read_local", lambda area, **_: "11/11" if area[0] == 860 else "1/11")
    monkeypatch.setattr(f, "field_slots", lambda: tuple(slot("back", i, occupied=True) for i in range(11)))
    assert f.capacity == (11, 11)
    bad = Frame(CANVAS, markup)
    monkeypatch.setattr(bad, "read_local", f.read_local)
    monkeypatch.setattr(bad, "field_slots", lambda: tuple(slot("back", i, occupied=True) for i in range(10)))
    assert bad.capacity != (11, 11)


def test_high_halo_can_spend_a_verified_paid_reroll_below_low_rank_reserve(monkeypatch, world, high_lineup):
    world.war.configured_strategy = registry.HIGH_ANAXA
    world.war._set_strategy_for_mode("normal")
    core = slot("front", 0, CORE)
    world.war.halo_candidate = replace(halo_selection(core), board=board(core, stage="2-7", lineup=high_lineup))
    price = ("1刷新还剩8次", 960, 135)
    refresh = ("刷新", 471, 772)
    left = ("苦战寻宝", 420, 435)
    right = ("风眼骑士", 1501, 436)
    fixed = (right, ("自伤", 1501, 478), ("敌人难度+5", 1515, 626))
    before = page(Page.HALO, price, refresh, left, *fixed, ("获得20%治疗强度", 419, 506),
                  ("敌人难度+5", 438, 626), halo_gold=4)
    new = ("前台专家", 420, 435)
    rolled = page(Page.HALO, ("1刷新还剩7次", 960, 135), refresh, new, *fixed,
                  ("前台强度提高", 419, 506), halo_gold=3)
    confirm = ("确认", 970, 954)
    selected = page(Page.HALO, new, *fixed, ("前台强度提高", 419, 506), confirm, halo_gold=3)
    after = page(Page.BOARD, stage="1-9")
    match_halo_at(monkeypatch, (before, rolled, selected), ui.HALO_TARGET)
    monkeypatch.setattr(selected, "halo_effect_selected", lambda i: i == 0)
    monkeypatch.setattr(selected, "enabled_button", lambda label: label)
    routes = {(before, refresh[1:]): rolled, (rolled, new[1:]): selected, (selected, confirm[1:]): after}
    state = drive(monkeypatch, world, before, lambda st, point: setattr(st, "frame", routes[st.frame, point]))
    assert world.war._play_step(before) is rolled
    assert world.war._play_step(rolled) is after
    assert [point for _, point in state.clicks] == [refresh[1:], new[1:], confirm[1:]]


@pytest.mark.parametrize("lift", (0, 12))
def test_front_card_star_recognizes_the_raised_position(lift):
    image = CANVAS.copy()
    card = slot("front", 0, CORE)
    x, y = card.point
    draw = ImageDraw.Draw(image)
    for dx in (-8, 8):
        center = x + dx, y + 39 - lift
        draw.polygon([(center[0], center[1] - 6), (center[0] + 6, center[1]),
                      (center[0], center[1] + 6), (center[0] - 6, center[1])], fill=(65, 224, 246))
    frame = Frame(image, ())
    assert frame.card_stars(card) == 2
    assert frame.card_stars(card, separate_glow=True) == 2


@pytest.mark.parametrize("icon", ("s2_wrench.png", "s2_precision_wrench.png"))
def test_both_disassembly_wrenches_are_recognized(icon):
    image = CANVAS.copy()
    image.paste(Image.open(f"assets/images/screen/currency_wars/{icon}"), (1818, 138))
    point = Frame(image, ()).disassembly_tool()
    assert point and 1818 < point[0] < 1880 and 138 < point[1] < 190
    assert Frame(CANVAS, ()).disassembly_tool() is None


@pytest.mark.parametrize("high", [False, True])
def test_same_name_replacement_can_recover_gear_even_with_a_halo(monkeypatch, world, high_lineup, high):
    lineup = high_lineup if high else None
    world.war.lineup = lineup
    unit = BAILU if high else replace(CORE, stars=1)
    source = slot("back" if high else "front", 0, replace(unit, equipment=1, has_halo=not high))
    target = slot("bench", 0, replace(unit, stars=2, equipment=0))
    other = slot("front", 0, CORE) if high else slot("back", 0, CER)
    b = board(other, source, target, slot("bench", 1), lineup=lineup, used=2, capacity=2)
    old = page(Page.BOARD, stage=b.stage, capacity=(2, 2))
    new = page(Page.BOARD, stage=b.stage, capacity=(2, 2))
    for frame in (old, new):
        monkeypatch.setattr(frame, "disassembly_tool", lambda: (1844, 163))
        monkeypatch.setattr(frame, "slot_occupied", lambda _: True)
        monkeypatch.setattr(frame, "assigned_halo", lambda _: not high)
        monkeypatch.setattr(frame, "slot_portrait_matches", lambda *_: True)
        monkeypatch.setattr(frame, "card_stars", lambda s, **_: s.unit.stars)
    monkeypatch.setattr(old, "inventory_items", lambda: ())
    monkeypatch.setattr(new, "inventory_items", lambda: ((1844, 248),))
    monkeypatch.setattr(old, "card_equipment", lambda s: s.unit.equipment)
    monkeypatch.setattr(new, "card_equipment", lambda _: 0)
    state = drive(monkeypatch, world, old)
    world.auto.drag_mouse.side_effect = lambda *_args, **_kwargs: setattr(state, "frame", new)
    assert world.war._disassemble_for_upgrade(old, b) is new
    world.auto.drag_mouse.assert_called_once()
    assert world.war._disassemble_for_upgrade(new, b) is None
    world.war.disassembly_attempted.clear()
    without_copy = replace(b, slots=tuple(slot for slot in b.slots if slot != target))
    assert world.war._disassemble_for_upgrade(old, without_copy) is None
    world.auto.drag_mouse.assert_called_once()


@pytest.mark.parametrize("outcome", ("retry", "delayed", "changed_tool", "partial_transfer", "locked_target"))
def test_start_recovers_disassembly_only_on_an_unchanged_board(monkeypatch, world, high_lineup, outcome):
    stage = "2-5"
    wrench = (1844, 163)
    flower = model.Unit("花火", True, True, 1, equipment=2)
    source = slot("front", 1, flower)
    target = slot("bench", 0, replace(flower, stars=2, equipment=0))
    team = board(slot("front", 0, CORE), source, target, slot("bench", 1),
                 stage=stage, gold=0, used=2, capacity=2, lineup=high_lineup)
    before = page(Page.BOARD, stage=stage, capacity=(2, 2))
    received = page(Page.BOARD, stage=stage, capacity=(2, 2))
    changed = page(Page.BOARD, stage=stage, capacity=(2, 2))
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 260), ("返回货币战争", 960, 899))
    lobby = home()
    if outcome == "changed_tool":
        changed.image = CANVAS.copy()
        ImageDraw.Draw(changed.image).rectangle((1862, 187, 1868, 194), fill="white")
    if outcome == "locked_target":
        changed.__dict__["locked_bench_slots"] = frozenset((target.point,))
    for current, gear, inventory in (
        (before, 2, ()), (received, 0, ((1844, 248), (1844, 325))),
        (changed, 1 if outcome == "partial_transfer" else 2,
         ((1844, 248),) if outcome == "partial_transfer" else ()),
    ):
        monkeypatch.setattr(current, "disassembly_tool", lambda: wrench)
        monkeypatch.setattr(current, "wrench_charges", lambda point: 1 if point == wrench else None)
        monkeypatch.setattr(current, "inventory_equipment", lambda items=inventory: tuple((p, "幸运星") for p in items))
        monkeypatch.setattr(current, "slot_occupied", lambda _: True)
        monkeypatch.setattr(current, "slot_portrait_matches", lambda *_: True)
        monkeypatch.setattr(current, "card_stars", lambda s, **_: s.unit.stars)
        monkeypatch.setattr(current, "card_equipment", lambda s, amount=gear: amount if s == source else 0)
        monkeypatch.setattr(current, "inventory_items", lambda items=inventory: items)
        # 卡面中心在动画中变化，肖像模板和格位仍然可辨认。
        monkeypatch.setattr(current, "same_control", lambda *_: False)
    world.cfg.currencywars_strategy = registry.HIGH_ANAXA
    monkeypatch.setattr(world.war, "_equipment_skip_reason", lambda *args: "本例只核对拆装回执")
    monkeypatch.setattr(task, "TASK_SECONDS", 30)
    monkeypatch.setattr(world.war, "_settle_board", lambda f: f)
    monkeypatch.setattr(world.war, "_collect_preparation_rewards", lambda f: (f, True))
    monkeypatch.setattr(world.war, "_read_board", lambda f: (f, team))
    monkeypatch.setattr(lineup_policy, "deployment", lambda b, **kw: ())
    monkeypatch.setattr(lineup_policy.AnaxaServalPolicy, "_needs_shop", lambda *args: False)
    monkeypatch.setattr(world.war, "_stable_preparation", lambda *_: world.war.frame)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    finished = []
    delayed_at = None

    def capture(state):
        if delayed_at is not None and world.now[0] >= delayed_at and state.frame is before:
            state.frame = received

    def click(state, point):
        assert state.frame is won and point == (960, 899)
        state.frame = lobby

    state = drive(monkeypatch, world, before, click, capture)

    def finish(f):
        finished.append(f)
        state.frame = won
        return won

    def drag(start, end, **_):
        nonlocal delayed_at
        assert start == (wrench[0] / 1920, wrench[1] / 1080)
        assert end == (source.point[0] / 1920, source.point[1] / 1080)
        if outcome == "retry" and world.auto.drag_mouse.call_count == 2:
            state.frame = received
        elif outcome == "delayed":
            delayed_at = world.now[0] + 1
        elif outcome in ("changed_tool", "partial_transfer", "locked_target"):
            state.frame = changed
        return True

    world.auto.drag_mouse.side_effect = drag
    monkeypatch.setattr(world.war, "_advance_autonomous_board", finish)
    if outcome in ("retry", "delayed"):
        assert world.war.start(resume=True)
        assert finished == [received]
    else:
        # 公共执行器不把扳手、卡位或部分穿戴的变化当成完整拆装回执。
        with pytest.raises(task.CurrencyWarsUnavailable, match="未核实装备回执"):
            world.war.start(resume=True)
        assert not finished
    assert world.auto.drag_mouse.call_count == (2 if outcome == "retry" else 1)


@pytest.mark.parametrize(("title", "fallback"), (
    ("投资环境", (960, 393)),
    ("请选择投资策略", (960, 490)),
))
@pytest.mark.parametrize("enabled_column", (2, None))
def test_investment_uses_layout_when_ocr_misses_cards_and_bounds_retries(
        monkeypatch, world, title, fallback, enabled_column):
    frame = page(Page.CHOICE, ("确认", 960, 984), choice=title)
    selected = enable_investment_confirm(page(Page.CHOICE, choice=title))
    after = page(Page.BOARD)

    def click(state, point):
        if state.frame is selected and point == (960, 984):
            state.frame = after
        elif enabled_column is not None and point == (ui.INVESTMENT_CENTERS[enabled_column], fallback[1]):
            state.frame = selected

    state = drive(monkeypatch, world, frame, click)
    expected = [(Page.CHOICE, fallback)] * 3 + [
        (Page.CHOICE, (x, fallback[1])) for x in ui.INVESTMENT_CENTERS
    ]
    if enabled_column is not None:
        assert world.war._choose(frame) is after
        expected.append((Page.CHOICE, (960, 984)))
    else:
        with pytest.raises(task.CurrencyWarsUnavailable, match="多次尝试后仍无法提交"):
            world.war._choose(frame)
    assert state.clicks == expected


@pytest.mark.parametrize("entry", ("single", "loop", "takeover", "daily"))
def test_investment_fixed_card_recovers_in_the_same_run_after_delayed_enable(monkeypatch, world, entry):
    texts = labels(("请选择投资策略", 960, 100), ("选择一个", 515, 248),
                   ("黄金大饭店星徽套组", 515, 570), ("获得1个星徽。", 500, 614))
    frame = Frame(CANVAS, texts)
    bright = CANVAS.copy()
    ImageDraw.Draw(bright).rectangle((904, 973, 1016, 995), fill=(235, 235, 235))
    selected = Frame(bright, texts)
    result = page(Page.MATCH_RESULT, ("对局胜利", 962, 241), ("返回货币战争", 962, 893))
    lobby = home()
    modes = mode(("进入标准博弈", 1638, 960))
    ready = rank()
    routes = {(lobby, (1600, 972)): modes, (modes, (1638, 960)): ready,
              (ready, (1680, 965)): frame, (selected, (960, 984)): result, (result, (962, 893)): lobby}
    enabled_at = None

    def click(state, point):
        nonlocal enabled_at
        if state.frame is frame:
            if point == (1409, 420):
                enabled_at = world.now[0] + 0.5
        else:
            state.frame = routes[state.frame, point]

    def capture(state):
        if enabled_at is not None and state.frame is frame and world.now[0] >= enabled_at:
            state.frame = selected

    state = drive(monkeypatch, world, frame if entry == "takeover" else lobby, click, capture)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (
        f, (18000 if world.war.result else 15000, 18000), False))

    if entry == "daily":
        from tasks.daily import daily

        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        assert daily.Daily._run_currency_wars()
    else:
        assert world.war.start(resume=entry == "takeover", loop=entry == "loop")
    expected = [(515, 570)] * 3 + [(514, 420), (1005, 420), (1409, 420), (960, 984)]
    assert [point for page_, point in state.clicks if page_ == Page.CHOICE] == expected
    assert world.war.result is True and state.frame is lobby
    assert world.war._loop_matches == (1 if entry == "loop" else 0)
    task.save_error_screenshot.assert_not_called()


@pytest.mark.parametrize("outcome, exception", (
    ("unavailable", task.CurrencyWarsUnavailable), ("budget", task.CurrencyWarsBudgetExceeded),
    ("stop", RunStopRequested),
))
def test_investment_fixed_card_recovery_preserves_terminal_states(monkeypatch, world, outcome, exception):
    frame = Frame(CANVAS, labels(("请选择投资策略", 960, 100), ("选择一个", 515, 248)))
    world.cfg.currencywars_time_limit = 1

    def click(state, point):
        if point != (514, 420):
            return
        if outcome == "budget":
            world.now[0] = world.war.deadline
        elif outcome == "stop":
            task.pause_ctl.checkpoint.side_effect = RunStopRequested

    state = drive(monkeypatch, world, frame, click)
    with pytest.raises(exception):
        world.war.start(resume=True)
    expected = [(1005, 420)] * 3 + [(514, 420)]
    if outcome == "unavailable":
        expected.extend(((1005, 420), (1409, 420)))
    assert state.clicks == [(Page.CHOICE, point) for point in expected]
    assert state.frame is frame
    assert task.save_error_screenshot.call_count == (0 if outcome == "stop" else 1)


@pytest.mark.parametrize("late_receipt", (False, True))
def test_buy_timeout_reconciles_actual_shop_and_finishes_without_a_second_purchase(monkeypatch, world, late_receipt):
    stage = "1-2"
    offer = model.Offer("那刻夏", 1, (470, 192), 0)
    units = (slot("front", 0, FILLER), slot("bench", 0))
    initial = page(Page.BOARD, ("商店", 1624, 983), ("出战", 1818, 751), stage=stage, capacity=(1, 3), gold=5)
    shop = page(Page.SHOP, ("收起", 1624, 983), stage=stage, gold=5, offers=(offer,))
    sold = page(Page.SHOP, ("收起", 1624, 983), stage=stage, gold=None, offers=())
    returned = page(Page.BOARD, *[(label.text, *label.point) for label in initial.labels],
                    stage=stage, capacity=(1, 3), gold=4 if late_receipt else 5)
    for f in (initial, returned):
        monkeypatch.setattr(f, "slots", lambda: units)
    monkeypatch.setattr(sold, "shop_changed", lambda f, col: f is shop)
    monkeypatch.setattr(sold, "shop_slot_empty", lambda col: col == 0)
    team = board(*units, stage=stage, used=1, gold=5, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    monkeypatch.setattr(world.war, "_read_board", lambda f: (f, replace(team, gold=f.gold)))
    battle_frame = battle(True)
    end = page(Page.MATCH_RESULT, ("挑战成功", 960, 230), ("返回货币战争", 958, 890))
    lobby = home()
    routes = {(initial, (1624, 983)): shop, (shop, offer.point): shop, (shop, (1624, 983)): returned,
              (sold, (1624, 983)): returned, (returned, (1818, 751)): battle_frame, (end, (958, 890)): lobby}
    sent_at = None

    def click(state, point):
        nonlocal sent_at
        if (state.frame, point) == (shop, offer.point):
            sent_at = world.now[0]
        state.frame = routes[state.frame, point]

    def capture(state):
        if late_receipt and sent_at is not None and state.frame == shop and world.now[0] - sent_at > 9:
            state.frame = sold
        if state.frame is battle_frame:
            state.frame = end

    # The receipt is checked while input is still forbidden. For the late success,
    # return immediately to the board with a shop catalogue now containing no offers.
    def opened(frame):
        if late_receipt and frame is returned:
            return sold
        return original_open(frame)

    original_open = world.war._open_shop
    monkeypatch.setattr(world.war, "_open_shop", opened)
    monkeypatch.setattr(world.war, "_settle_shop", lambda f: f)
    state = drive(monkeypatch, world, initial, click, capture)
    assert world.war._play(initial) is lobby and world.war.result is True
    assert state.clicks.count((Page.SHOP, offer.point)) == 1
    assert (Page.BOARD, (1818, 751)) in state.clicks
    assert all(page != Page.BATTLE for page, _ in state.clicks)
    assert ((stage, "商店") in world.war.deferred_operations) == (not late_receipt)


def test_shop_purchase_interrupted_by_supply_is_not_repeated_after_return(monkeypatch, world):
    stage = "1-2"
    shop_button, offer_point, supply_button, fight_button, return_button = (
        (1624, 983), (470, 192), (1692, 984), (1818, 751), (960, 899)
    )
    offer = model.Offer("那刻夏", 1, offer_point, 0)
    units = (slot("front", 0, FILLER), slot("bench", 0))
    initial = page(Page.BOARD, ("商店", *shop_button), ("出战", *fight_button), stage=stage, gold=9,
                   capacity=(1, 3))
    shop = page(Page.SHOP, ("收起", *shop_button), stage=stage, gold=9, offers=(offer,))
    supply = Frame(CANVAS, labels(("补给阶段", 961, 162), ("已选择1/1", 1683, 924), (stage, 470, 76)))
    result = page(Page.MATCH_RESULT, ("挑战成功", 960, 233), ("返回货币战争", *return_button))
    team = board(*units, stage=stage, used=1, gold=9, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    lobby = home()
    state = SimpleNamespace(frame=initial, clicks=[])
    routes = {(initial, shop_button): shop, (shop, offer_point): supply, (supply, supply_button): initial,
              (initial, fight_button): result, (result, return_button): lobby}

    def click(point, *, press_duration):
        action = state.frame, point
        state.clicks.append(action)
        state.frame = routes[action]
        return True

    monkeypatch.setattr(initial, "slots", lambda: units)
    mock_lineup_board(monkeypatch, world, team, initial)
    monkeypatch.setattr(world.war, "_capture", lambda: state.frame)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    monkeypatch.setattr(world.war, "_notify", Mock())
    monkeypatch.setattr(task, "TASK_SECONDS", 25)
    world.auto.click_element_with_pos.side_effect = click

    assert world.war.start(resume=True) is True
    assert state.clicks == list(routes)
    assert (stage, "商店") in world.war.deferred_operations


def test_uncertain_experience_is_deferred_after_actual_board_read_with_no_second_f(monkeypatch, world):
    stage = "2-1"
    units = (slot("front", 0, CORE),)
    controls = (("出战", 1818, 751), ("购买经验", 296, 866))
    initial = page(Page.BOARD, *controls, stage=stage, capacity=(1, 3), gold=17,
                   level=3, experience=(0, 4), experience_cost=4)
    deducted = page(Page.BOARD, *controls, stage=stage, capacity=(1, 3), gold=13,
                    level=3, experience=(0, 4), experience_cost=4)
    team = board(*units, stage=stage, used=1, gold=17)
    for frame in (initial, deducted):
        monkeypatch.setattr(frame, "slots", lambda: units)
    monkeypatch.setattr(world.war, "_read_board", lambda f: (f, replace(team, gold=f.gold, exp=f.experience)))
    monkeypatch.setattr(world.war, "_can_buy_exp", lambda *_: True)
    entered = battle(True)
    state = drive(monkeypatch, world, initial, lambda s, _: setattr(s, "frame", entered))
    world.auto.press_key.side_effect = lambda key: (
        state.keys.append((state.frame.page, key)), setattr(state, "frame", deducted)
    )
    assert world.war._prepare(initial) is entered
    assert state.keys == [(Page.BOARD, "f")] and state.clicks == [(Page.BOARD, (1818, 751))]
    assert (stage, "经验") in world.war.deferred_operations


@pytest.mark.parametrize("expanded", (False, True))
def test_late_partial_experience_receipt_does_not_start_another_batch(monkeypatch, world, expanded):
    stage = "2-1"
    units = (slot("front", 0, CORE),)
    controls = (("出战", 1818, 751), ("购买经验", 296, 866))
    initial = page(Page.BOARD, *controls, stage=stage, capacity=(1, 1), gold=50,
                   level=7, experience=(64, 72), experience_cost=4)
    partial = page(Page.BOARD, *controls, stage=stage, capacity=(1, 1), gold=53,
                   level=7, experience=(68, 72), experience_cost=4)
    leveled = page(Page.BOARD, *controls, stage=stage, capacity=(1, 2), gold=55,
                   level=8, experience=(0, 80), experience_cost=4)
    for frame in (initial, partial, leveled):
        monkeypatch.setattr(frame, "slots", lambda: units)
    entered = battle(True)
    receipt_at = None

    def capture(state):
        if state.frame is initial and receipt_at is not None and world.now[0] >= receipt_at:
            state.frame = leveled if expanded else partial

    state = drive(monkeypatch, world, initial, lambda s, _: setattr(s, "frame", entered), capture)
    monkeypatch.setattr(world.war, "_read_board", lambda f: (f, board(
        *units, stage=stage, used=f.capacity[0], capacity=f.capacity[1], gold=f.gold, level=f.level, exp=f.experience,
    )))
    monkeypatch.setattr(world.war, "_can_buy_exp", lambda board, _: board.used == board.capacity)

    def press(key):
        nonlocal receipt_at
        state.keys.append((state.frame.page, key))
        if len(state.keys) == 2:
            receipt_at = world.now[0] + 1
        elif len(state.keys) > 2:
            state.frame = leveled
        return True

    world.auto.press_key.side_effect = press
    assert world.war._prepare(initial) is entered
    assert state.keys == [(Page.BOARD, "f")] * 2
    assert state.clicks == [(Page.BOARD, (1818, 751))]
    assert world.war.preparation_progress == 1
    assert ((stage, "经验") in world.war.deferred_operations) is not expanded


def test_high_experience_interrupted_by_supply_is_not_repeated_after_return(monkeypatch, world):
    stage = "2-6"
    world.cfg.currencywars_strategy = registry.HIGH_ANAXA
    units = (slot("front", 0, CORE), slot("back", 0, BAILU), slot("back", 1), slot("bench", 0, CER))
    initial = page(Page.BOARD, ("购买经验", 298, 864), ("出战", 1818, 751), stage=stage, gold=60,
                   capacity=(2, 2), level=4, experience=(0, 4), experience_cost=4)
    team = board(*units, stage=stage, gold=60, used=2, capacity=2, level=4, exp=(0, 4),
                 lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    supply = Frame(CANVAS, labels(("补给阶段", 961, 162), ("已选择1/1", 1683, 924), (stage, 470, 76)))
    result = page(Page.MATCH_RESULT, ("挑战成功", 960, 233), ("返回货币战争", 960, 899))
    lobby = home()
    state = SimpleNamespace(frame=initial, keys=[], clicks=[])
    routes = {(supply, (1692, 984)): initial, (initial, (1818, 751)): result, (result, (960, 899)): lobby}

    def press(key):
        state.keys.append((state.frame, key))
        state.frame = supply
        return True

    def click(point, *, press_duration):
        action = state.frame, point
        state.clicks.append(action)
        state.frame = routes[action]
        return True

    monkeypatch.setattr(initial, "slots", lambda: units)
    mock_lineup_board(monkeypatch, world, team, initial)
    monkeypatch.setattr(world.war, "_capture", lambda: state.frame)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    monkeypatch.setattr(world.war, "_notify", Mock())
    monkeypatch.setattr(task, "TASK_SECONDS", 25)
    world.auto.press_key.side_effect = press
    world.auto.click_element_with_pos.side_effect = click

    assert world.war.start(resume=True) is True
    assert state.keys == [(initial, "f")]
    assert state.clicks == list(routes)
    assert (stage, "经验") in world.war.deferred_operations


@pytest.mark.parametrize("same_team", (True, False))
def test_unconfirmed_optional_box_degrades_only_with_a_consistent_board(monkeypatch, world, same_team):
    stage = "1-2"
    units = (slot("front", 0, CORE), slot("bench", 0))
    frame = page(Page.BOARD, ("出战", 1818, 751), ("开启", 735, 940), stage=stage,
                 capacity=(1 if same_team else 2, 3), gold=0)
    monkeypatch.setattr(frame, "slots", lambda: units)
    monkeypatch.setattr(frame, "bench_slots", lambda: units[1:])
    open_box = Mock(side_effect=task.CurrencyWarsReceiptTimeout("开启尚无回执"))
    monkeypatch.setattr(world.war, "_open_box", open_box)
    monkeypatch.setattr(world.war, "_read_board", lambda f: (f, board(*units, stage=stage, gold=0, used=1)))
    entered = battle(True)
    state = drive(monkeypatch, world, frame, lambda s, _: setattr(s, "frame", entered))
    if same_team:
        assert world.war._prepare(frame) is entered
        assert state.clicks == [(Page.BOARD, (1818, 751))]
    else:
        with pytest.raises(task.CurrencyWarsReadTimeout, match="无法核对可继续"):
            world.war._prepare(frame)
        assert not state.clicks
    open_box.assert_called_once()
    assert not state.keys


def test_incomplete_replacement_can_put_back_the_verified_held_employee(monkeypatch, world):
    stage = "2-1"
    source = slot("front", 0, replace(CORE, stars=1))
    held = slot("bench", 1, source.unit)
    target = replace(source, occupied=False, unit=None)
    initial = page(Page.BOARD, stage=stage, capacity=(0, 4))
    restored = page(Page.BOARD, stage=stage, capacity=(1, 4))
    monkeypatch.setattr(initial, "slots", lambda: (held, target))
    monkeypatch.setattr(initial, "slot_occupied", lambda p: p == held.point)
    monkeypatch.setattr(restored, "slot_occupied", lambda p: p == target.point)
    monkeypatch.setattr(restored, "slot_portrait_matches", lambda p, _: p == target.point)
    active = board(held, target, stage=stage, used=0, capacity=4)
    monkeypatch.setattr(world.war, "_read_board", lambda f: (f, active))
    world.war.held_deployment = (source, replace(held, occupied=False, unit=None))
    state = drive(monkeypatch, world, initial)
    world.auto.drag_mouse.side_effect = lambda *a, **kw: setattr(state, "frame", restored)
    assert world.war._recover_deployment(active, task.CurrencyWarsReceiptTimeout("新角色无回执")) is restored
    world.auto.drag_mouse.assert_called_once()
    assert world.war.held_deployment is None
    assert (stage, "部署") in world.war.deferred_operations


@pytest.mark.parametrize("eventual_settlement", (False, True))
@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_uncertain_transition_never_replays_and_budget_expiry_saves_evidence(monkeypatch, world, eventual_settlement):
    initial = page(Page.RANK)
    board_frame = page(Page.BOARD, stage="1-2")
    unknown = page(Page.UNKNOWN, stage="1-2")
    result = page(Page.MATCH_RESULT)
    lobby = home()
    actions = []
    original_step = world.war._play_step

    def step(frame):
        if frame.page == Page.UNKNOWN:
            return original_step(frame)
        actions.append(frame.page)
        if frame.page == Page.BOARD:
            state.frame = unknown
            raise task.CurrencyWarsReceiptTimeout("后续动画未确认")
        assert frame.page == Page.MATCH_RESULT
        world.war.result = False
        return lobby

    def capture(state):
        if eventual_settlement and state.frame is unknown and world.now[0] >= 3:
            state.frame = result

    state = drive(monkeypatch, world, initial, after_capture=capture)
    monkeypatch.setattr(world.war, "_launch", lambda f, resume: board_frame)
    monkeypatch.setattr(world.war, "_play_step", step)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000, 18000), False))
    monkeypatch.setattr(task, "TASK_SECONDS", 45)
    if eventual_settlement:
        assert world.war.start() is False
        assert actions == [Page.BOARD, Page.MATCH_RESULT] and world.war.result is False
        task.save_error_screenshot.assert_not_called()
    else:
        with pytest.raises(task.CurrencyWarsBudgetExceeded, match="总时限"):
            world.war.start()
        assert actions == [Page.BOARD] and world.war.result is None
        task.save_error_screenshot.assert_called_once()
    assert not state.clicks and not state.keys


def test_successive_standard_runs_follow_updated_rank_with_full_weekly_score(monkeypatch, world):
    world.cfg.currencywars_rank_difficulty = "highest"
    world.cfg.currencywars_strategy = registry.HIGH_ANAXA
    lobby = home()
    modes = mode(("进入标准博弈", 1638, 960))
    start_button = ("开始对局", 1680, 965)
    outcomes = ("晋升失败", "晋升成功", "挑战成功")
    difficulties = (72, 72, 67)
    ranks = tuple(page(Page.RANK, ("标准博弈", 154, 884), start_button, enemy_rank=difficulty)
                  for difficulty in difficulties)
    boards = tuple(page(Page.BOARD, stage="1-1") for _ in outcomes)
    results = tuple(page(Page.MATCH_RESULT, (heading, 962, 241), ("返回货币战争", 962, 893))
                    for heading in outcomes)
    started = []
    settled = []

    def click(state, _):
        if state.frame is lobby:
            state.frame = modes
        elif state.frame is modes:
            state.frame = ranks[len(started)]
        elif state.frame.page == Page.RANK:
            assert state.frame is ranks[len(started)]
            started.append(state.frame.enemy_rank)
            state.frame = boards[len(started) - 1]
        else:
            assert state.frame is results[len(settled) - 1]
            state.frame = lobby

    def finish_battle(frame):
        assert frame is boards[len(started) - 1]
        state.frame = results[len(started) - 1]
        return state.frame

    state = drive(monkeypatch, world, lobby, click)
    monkeypatch.setattr(world.war, "_run_autonomous_prepare", finish_battle)
    monkeypatch.setattr(world.war, "_on_match_result", lambda f: settled.append(world.war.result))
    weekly = Mock(side_effect=lambda f: (f, (18000, 18000), False))
    monkeypatch.setattr(world.war, "get_reward", weekly)

    assert [world.war.start() for _ in outcomes] == [False, True, True]
    assert started == list(difficulties)
    assert settled == [False, True, True]
    assert weekly.call_count == len(outcomes) and not state.keys


def test_repeated_weekly_reward_check_after_unclaimed_cap_never_deadlocks(monkeypatch, world):
    lobby = page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961), ("18000/18000", 353, 1000))
    weekly = page(Page.WEEKLY, ("18000/18000", 273, 740))
    state = drive(monkeypatch, world, lobby)
    world.auto.find_element.side_effect = lambda target, *a, **k: (
        ((380, 950), (397, 967)) if target == task.RED_EXCLAMATION_MARK
        else (tuple(round(v * s) for v, s in zip(target[:2], (1920, 1080))) if isinstance(target, tuple) else None)
    )
    world.auto.click_element.side_effect = lambda target, *a, **k: (
        setattr(state, "frame", weekly) or True if target == "积分" else False
    )
    world.auto.press_key.side_effect = lambda key: (
        state.keys.append((state.frame.page, key)), setattr(state, "frame", lobby)
    )
    claim_mock = Mock(return_value=False)
    monkeypatch.setattr(task, "claim_weekly_reward", claim_mock)

    assert world.war._check_weekly_reward(lobby) == (lobby, (18000, 18000), False)
    assert world.war._check_weekly_reward(lobby) == (lobby, (18000, 18000), False)
    assert claim_mock.call_count == 2
    assert state.keys == [(Page.WEEKLY, "esc")] * 2
    assert world.cfg.save_timestamp.call_count == 2


def test_halo_refresh_timeout_uses_a_confirmed_backup_without_spending_again(monkeypatch, world):
    stage = "2-5"
    world.war.last_result_stage = stage
    world.war.halo_candidate = halo_selection(slot("front", 0, CORE))
    refresh = ("刷新", 468, 770)
    common = (("闭关", 1480, 435), ("免费刷新还剩2次", 958, 134))
    initial = page(Page.HALO, ("乱披风拳法", 420, 435), refresh, *common, halo_gold=0)
    cards = (("前台专家", 420, 435), ("提高前台强度", 420, 545), *common)
    current = page(Page.HALO, *cards, halo_gold=0)
    selected = page(Page.HALO, *cards, ("确认", 960, 948), halo_gold=0)
    returned = page(Page.BOARD, stage=stage)
    match_halo_at(monkeypatch, (initial, current, selected), ui.HALO_TARGET)
    monkeypatch.setattr(selected, "halo_effect_selected", lambda i: i == 0)
    routes = {
        (initial, refresh[1:]): current, (current, (420, 435)): selected, (selected, (960, 948)): returned,
    }
    state = drive(monkeypatch, world, initial, lambda s, point: setattr(s, "frame", routes[s.frame, point]))
    assert world.war._halo(initial) is returned
    assert state.clicks == [(Page.HALO, point) for point in (refresh[1:], (420, 435), (960, 948))]
    assert (stage, "光环刷新") in world.war.deferred_operations


def test_result_without_a_button_observes_game_auto_advance(monkeypatch, world):
    first = page(Page.NODE_RESULT, ("挑战结束", 962, 236))
    result = page(Page.MATCH_RESULT, ("挑战失败", 962, 236), ("下一页", 963, 890))
    state = drive(monkeypatch, world, first, after_capture=lambda s: setattr(s, "frame", result)
                  if world.now[0] >= 1 else None)
    assert world.war._result_page(first) is result
    assert world.war.result is False
    assert not state.clicks and not state.keys


def test_drag_uses_the_verified_frame_geometry_without_an_unchecked_recapture(world):
    frame = page(Page.BOARD, stage="1-2")
    world.war.frame = frame
    automation = object.__new__(Automation)
    automation.screenshot = frame.image
    automation.screenshot_pos = (40, 50, 1920, 1080)
    automation.screenshot_scale_factor = 1
    automation.take_screenshot = Mock(side_effect=RuntimeError("验证后的棋盘已被下一帧遮挡"))
    automation.mouse_drag = Mock(return_value=True)
    world.auto.drag_mouse.side_effect = automation.drag_mouse

    assert world.war._drag(frame, (750, 405), (900, 405))
    automation.take_screenshot.assert_not_called()
    automation.mouse_drag.assert_called_once_with(790, 455, 940, 455, 0.5, 0.10)


def test_match_recognition_window_restarts_after_a_confirmed_page(monkeypatch, world):
    active = page(Page.BOARD, stage="1-2")
    unknown = page(Page.UNKNOWN)
    conflict = page(Page.CONFLICT)
    world.war.in_match = True
    world.war.frame = active
    monkeypatch.setattr(task, "MATCH_UNIDENTIFIED_SECONDS", 5)
    capture = Mock(side_effect=(unknown, active, conflict, unknown, conflict))
    monkeypatch.setattr(world.war, "_capture", capture)

    assert world.war._observe() is unknown
    world.now[0] = 4
    assert world.war._observe() is active
    world.now[0] = 5
    assert world.war._observe() is conflict
    world.now[0] = 9
    assert world.war._observe() is unknown
    world.now[0] = 10
    with pytest.raises(task.CurrencyWarsUnavailable, match="对局画面持续无法识别"):
        world.war._observe()
    world.auto.click_element_with_pos.assert_not_called()


def test_unknown_match_screen_gets_one_escape_at_the_recognition_limit(monkeypatch, world):
    initial = page(Page.CHOICE, stage="1-2", choice="补给阶段")
    unknown = page(Page.UNKNOWN)
    ready = page(Page.BOARD, stage="1-2", capacity=(1, 3))
    ready.field_slots = lambda: (slot("front", 0, CORE), slot("back", 0))
    lobby = home()
    world.war.frame = initial
    world.war.in_match = True
    world.war.deadline = 60
    current = initial
    keys = []
    monkeypatch.setattr(task, "MATCH_UNIDENTIFIED_SECONDS", 2)
    monkeypatch.setattr(world.war, "_capture", lambda: current)

    def step(f):
        nonlocal current
        if f is ready:
            return lobby
        current = unknown
        return world.war._expect(lambda frame: frame is ready, 10, "识别失败")

    def press(key):
        nonlocal current
        keys.append(key)
        current = ready

    monkeypatch.setattr(world.war, "_play_step", step)
    world.auto.press_key.side_effect = press
    assert world.war._play(initial) is lobby
    assert keys == ["esc"]


@pytest.mark.parametrize("source", ("battle", "node_result", "combat_conflict", "late_combat_conflict"))
def test_unreadable_combat_or_settlement_never_sends_escape(monkeypatch, world, source):
    unreadable = page(Page.UNKNOWN)
    combat_conflict = Frame(CANVAS, labels(("2-3", 726, 26), ("2%", 773, 28), ("出战", 1818, 750)))
    assert combat_conflict.page == Page.CONFLICT and combat_conflict.combat_buttons
    if source == "battle":
        initial = battle(True)
    elif source == "node_result":
        initial = page(Page.NODE_RESULT, ("挑战结束", 958, 232))
    else:
        initial = page(Page.CHOICE, choice="遭遇节点", stage="2-3")
        if source == "combat_conflict":
            unreadable = combat_conflict
        monkeypatch.setattr(world.war, "_choose", lambda frame: world.war._expect(
            lambda f: f.page == Page.BOARD, 10, "局内页面仍有冲突",
        ))
    recognition_limit = 2
    monkeypatch.setattr(task, "MATCH_UNIDENTIFIED_SECONDS", recognition_limit)
    captures = iter((initial,))
    limit_reached = False

    def capture():
        nonlocal limit_reached
        if frame := next(captures, None):
            return frame
        if source == "late_combat_conflict":
            if limit_reached:
                return combat_conflict
            since = world.war.unidentified_since
            limit_reached = since is not None and world.now[0] - since >= recognition_limit
        return unreadable

    monkeypatch.setattr(world.war, "_capture", capture)

    with pytest.raises(task.CurrencyWarsUnavailable, match="对局画面持续无法识别"):
        world.war.start(resume=True)
    world.auto.press_key.assert_not_called()
    world.auto.click_element_with_pos.assert_not_called()


@pytest.mark.parametrize("source", ("board", "confirm", "skip"))
def test_unreadable_first_frame_after_fight_input_never_sends_escape(monkeypatch, world, source):
    stage = "2-3"
    fight = "跳过(1/1)" if source == "skip" else "出战"
    press_point = (963, 694) if source == "confirm" else (1818, 751)
    if source == "confirm":
        initial = page(Page.CONFIRM_FIGHT, ("确认", *press_point), stage=stage)
    else:
        initial = page(Page.BOARD, (fight, *press_point), stage=stage)
        monkeypatch.setattr(world.war, "_run_autonomous_prepare", lambda f: advance_test_board(world, f))
    state = SimpleNamespace(frame=initial, clicks=[])
    monkeypatch.setattr(task, "MATCH_UNIDENTIFIED_SECONDS", 2)
    monkeypatch.setattr(world.war, "_capture", lambda: state.frame)

    def click(point, *, press_duration):
        state.clicks.append(point)
        state.frame = page(Page.UNKNOWN)
        return True

    world.auto.click_element_with_pos.side_effect = click
    with pytest.raises(task.CurrencyWarsUnavailable, match="对局画面持续无法识别"):
        world.war.start(resume=True)
    assert state.clicks == [press_point]
    world.auto.press_key.assert_not_called()


def issue_1398_board(monkeypatch, fault=None, advance="选择主角"):
    # #1398 附件裁取的棋盘原像素。固定可见的 OCR 文字，不依赖测试机安装识别模型。
    image = CANVAS.copy()
    with Image.open("tests/test_tasks/fixtures/currency_wars_1398_board.webp") as crop:
        image.paste(crop, (513, 212))
    if fault == "extra_card":
        # 模拟未收录的特殊图案：真实角色纹理被计成第七人，HUD 仍然是 6/7。
        image.paste(image.crop((824, 328, 952, 474)), (681, 328))
    elif fault == "missing_rows":
        ImageDraw.Draw(image).rectangle((375, 589, 1550, 621), fill=(39, 38, 78))
    frame = Frame(image, labels(("备战阶段", 410, 57), ("2-5", 450, 82), ("6/7", 958, 259),
                                ("前台区域", 966, 315), ("后台区域", 966, 577), ("商店", 1624, 982),
                                (advance, 1818, 751)))
    monkeypatch.setattr(frame, "read_local", lambda *_, **__: None)
    return frame


def test_issue_1398_star_is_not_a_seventh_employee_or_a_drop_target(monkeypatch):
    frame = issue_1398_board(monkeypatch)
    assert frame.page == Page.BOARD and frame.stage == "2-5" and frame.capacity == (6, 7)
    field = frame.field_slots()
    assert frame.front_markers == {(745, ui.FRONT_Y)}
    assert [(s.index, s.occupied, s.blocked) for s in field if s.zone == "front"] == [
        (0, False, True), (1, True, False), (2, True, False), (3, True, False),
    ]
    assert sum(s.occupied for s in field if s.zone == "back") == 3
    assert frame.field_count_matches(field)


def test_new_front_marker_blocks_a_pending_drag(monkeypatch, world):
    source = model.Slot("bench", 0, ui.BENCH_POINTS[0], True, CORE)
    destination = model.Slot("front", 0, (745, ui.FRONT_Y), False)
    b = board(source, destination, used=1)
    initial = page(Page.BOARD, stage=b.stage, capacity=(b.used, b.capacity))
    changed = issue_1398_board(monkeypatch)
    changed.__dict__.update(page=Page.BOARD, stage=b.stage, capacity=initial.capacity)
    for f in (initial, changed):
        monkeypatch.setattr(f, "slot_occupied", lambda p: p == source.point)
    state = drive(monkeypatch, world, initial)
    state.frame = changed
    with pytest.raises(task.CurrencyWarsActionUnready, match="已尝试 0 次"):
        world.war._move(initial, b, source, destination)
    world.auto.drag_mouse.assert_not_called()

    rear = slot("back", 0, model.Unit("灵活输出", True, True, 1, output=True))
    next_front = slot("front", 1)
    assert formation.deployment(board(replace(destination, blocked=True), next_front, rear, used=1)) == (
        (rear, next_front),)


@pytest.mark.parametrize(("fault", "advance", "outcome"), (
    ("extra_card", "选择主角", "restart"), ("missing_rows", "选择主角", "restart"),
    ("extra_card", "出战", "restart"), ("extra_card", "出战", "fight_works"),
    ("missing_rows", "选择主角", "limit"), ("extra_card", "选择主角", "late_prompt"),
))
@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_stalled_board_settles_old_match_before_entering_new_one(monkeypatch, world, fault, advance, outcome):
    blocked = issue_1398_board(monkeypatch, fault, advance)
    field = blocked.field_slots()
    assert blocked.page == Page.BOARD and blocked.capacity == (6, 7)
    assert sum(s.occupied for s in field) == (7 if fault == "extra_card" else 0)
    assert not blocked.field_count_matches(field)
    prompt = active_match_exit_dialog()
    lost = page(Page.MATCH_RESULT, ("对局失败", 960, 233), ("返回货币战争", 960, 899))
    fresh = mode(("进入超频博弈", 1638, 960))
    ranks = page(Page.RANK, ("开始对局", 1680, 965), rank_mode="overclock", enemy_rank=28)
    new = page(Page.BOARD, ("出战", 1818, 751), stage="1-1")
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    lobby = home()
    transition = page(Page.UNKNOWN)
    state = SimpleNamespace(frame=blocked, events=[], prompt_at=None)
    routes = {(prompt, (770, 743)): lost, (lost, (960, 899)): fresh, (fresh, (1638, 960)): ranks,
              (ranks, (1680, 965)): new, (new, (1818, 751)): won, (won, (960, 899)): lobby}
    prepare = world.war._run_autonomous_prepare

    def click(point, *, press_duration):
        state.events.append((state.frame, point))
        if state.frame is blocked and point == (1818, 751) and advance == "出战":
            if outcome == "fight_works":
                state.frame = won
        else:
            state.frame = routes[state.frame, point]
        return True

    def prepare_match(f):
        if f is not new:
            return prepare(f)
        if outcome == "limit":  # 已识别并进入 1-1；之后这局也卡在同一节点。
            state.frame = blocked
            return blocked
        return advance_test_board(world, f)

    def press(key):
        assert state.frame is blocked and key == "esc" and world.now[0] >= task.STALLED_LAYOUT_SECONDS
        state.events.append((state.frame, key))
        state.frame = transition if outcome == "late_prompt" else prompt
        state.prompt_at = world.now[0] + 1
        return True

    def capture():
        if state.frame is transition and world.now[0] >= state.prompt_at:
            state.frame = prompt
        return state.frame

    monkeypatch.setattr(world.war, "_capture", capture)
    monkeypatch.setattr(world.war, "_collect_preparation_rewards", lambda f: (f, True))
    monkeypatch.setattr(world.war, "_run_autonomous_prepare", prepare_match)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (18000, 18000), False))
    world.cfg.currencywars_type = "overclock"
    world.auto.click_element_with_pos.side_effect = click
    world.auto.press_key.side_effect = press
    if outcome == "limit":
        with pytest.raises(task.CurrencyWarsUnavailable, match="已达对局重开上限"):
            world.war.start(resume=True, loop=True)
        restart = [(blocked, "esc"), (prompt, (770, 743)), (lost, (960, 899)),
                   (fresh, (1638, 960)), (ranks, (1680, 965))]
        assert state.events == restart * task.MAX_MATCH_RESTARTS + restart[:3]
        assert state.frame is fresh and world.war.result is None
    else:
        assert world.war.start(resume=True, loop=True)
        if outcome == "fight_works":
            assert state.events == [(blocked, (1818, 751)), (won, (960, 899))]
        else:
            tried = [(blocked, (1818, 751))] * (2 if advance == "出战" else 0)
            assert state.events == [*tried, (blocked, "esc"), *routes.keys()]
        assert state.frame is lobby and world.war.result is True and world.war._loop_matches == 1


@pytest.mark.parametrize("when", (
    "early", "late", "before_key", "flicker_before_key", "existing_prompt", "failed_key", "foreign_after_key",
))
def test_recovered_or_unowned_board_is_never_abandoned(monkeypatch, world, when):
    blocked = issue_1398_board(monkeypatch, "extra_card")
    ready = issue_1398_board(monkeypatch)
    prompt, foreign, menu, lobby = active_match_exit_dialog(), end_match_dialog(), mode(), home()
    state = SimpleNamespace(frame=blocked, keys=[], flicker_at=None, unreadable_seen=False)
    restart = world.war._restart_match

    def capture():
        if state.flicker_at is not None:
            if not state.unreadable_seen:
                state.unreadable_seen = True
                return page(Page.UNKNOWN)
            if world.now[0] >= state.flicker_at + 3:
                state.frame = ready
        if (state.frame is blocked and when in ("early", "late")
                and world.now[0] >= (0.5 if when == "early" else 25)):
            state.frame = ready
        return state.frame

    def prepare_or_continue(f):
        if f is not ready:
            f, _ = world.war._board_layout(f)
        assert f is ready
        state.frame = lobby
        return lobby

    def before_restart(frame, **kwargs):
        if when == "before_key":
            state.frame = ready
        elif when == "flicker_before_key":
            state.flicker_at = world.now[0]
        elif when == "existing_prompt":
            state.frame = prompt
        return restart(frame, **kwargs)

    def press(key):
        state.keys.append((state.frame, key))
        if state.frame is prompt:
            state.frame = ready
            return True
        if when == "foreign_after_key":
            state.frame = {blocked: foreign, foreign: menu, menu: lobby}[state.frame]
            return True
        assert state.frame is blocked and when == "failed_key"
        state.frame = prompt  # 后端报告未送达，屏幕恰好出现退出弹窗；不得据以弃局。
        return False

    monkeypatch.setattr(world.war, "_capture", capture)
    monkeypatch.setattr(world.war, "_restart_match", before_restart)
    monkeypatch.setattr(world.war, "_prepare", prepare_or_continue)
    world.auto.press_key.side_effect = press
    assert world.war._play_with_restarts(blocked) is lobby
    if when == "failed_key":
        assert state.keys == [(blocked, "esc"), (prompt, "esc")]
    elif when == "foreign_after_key":
        assert state.keys == [(f, "esc") for f in (blocked, foreign, menu)]
    else:
        assert state.keys == ([(prompt, "esc")] if when == "existing_prompt" else [])
    world.auto.click_element_with_pos.assert_not_called()


def test_layout_recovers_after_two_unrelated_preparation_fallbacks(monkeypatch, world):
    ready = issue_1398_board(monkeypatch)
    blocked = issue_1398_board(monkeypatch, "extra_card")
    lobby = home()
    state = SimpleNamespace(frame=ready, fallbacks=0)

    def prepare(frame):
        if state.fallbacks < 3:
            raise task.CurrencyWarsActionUnready("普通备战暂未完成")
        assert frame is ready
        return lobby

    def advance():
        state.fallbacks += 1
        state.frame = blocked if state.fallbacks == 2 else ready
        return state.frame

    monkeypatch.setattr(world.war, "_capture", lambda: state.frame)
    monkeypatch.setattr(world.war, "_prepare", prepare)
    monkeypatch.setattr(world.war, "_run_autonomous_prepare", prepare)
    monkeypatch.setattr(world.war, "_advance_existing_team", advance)
    restart = Mock(side_effect=AssertionError("棋盘已经恢复，不应进入弃局流程"))
    monkeypatch.setattr(world.war, "_restart_match", restart)
    assert world.war._play_with_restarts(ready) is lobby
    assert state.fallbacks == 3
    restart.assert_not_called()


@pytest.mark.parametrize("condition", ("pending_fight", "banner", "shop", "preview", "combat",
                                       "unknown", "conflict", "result", "missing_action", "missing_capacity",
                                       "missing_shop_anchor", "unreadable_field"))
def test_partial_board_evidence_never_authorizes_conflict_restart(monkeypatch, world, condition):
    frame = issue_1398_board(monkeypatch, "extra_card")
    world.war.in_match = True
    assert world.war._conflicted_board_key(frame) == ("2-5", (6, 7), "选择主角")
    if condition == "pending_fight":
        world.war._battle_entry_stage = "2-5"
    elif condition == "preview":
        monkeypatch.setattr(frame, "halo_preview", lambda: True)
    elif condition == "result":
        world.war.result = True
    elif condition == "missing_shop_anchor":
        frame.labels = tuple(label for label in frame.labels if label.text != "商店")
    elif condition == "unreadable_field":
        monkeypatch.setattr(frame, "field_slots", Mock(side_effect=ValueError("画面不可读")))
    elif condition in ("unknown", "conflict"):
        frame.__dict__["page"] = Page.UNKNOWN if condition == "unknown" else Page.CONFLICT
    else:
        field, value = {"banner": ("preparation_banner", True), "shop": ("shop_open", True),
                        "combat": ("combat_buttons", True), "missing_action": ("board_advance", None),
                        "missing_capacity": ("capacity", None)}[condition]
        frame.__dict__[field] = value
    assert world.war._conflicted_board_key(frame) is None


@pytest.mark.parametrize("source", ("unknown", "unverified_board"))
def test_unverified_frame_escape_cannot_authorize_abandon(monkeypatch, world, source):
    initial = page(Page.UNKNOWN) if source == "unknown" else page(Page.BOARD, stage="2-3", capacity=(2, 3))
    if source == "unverified_board":
        initial.field_slots = lambda: (slot("front", 0, CORE), slot("back", 0))
        assert not world.war._restartable_board(initial)
    prompt = active_match_exit_dialog()
    state = drive(monkeypatch, world, initial)

    def press(key):
        state.keys.append(key)
        state.frame = prompt
        return True

    world.auto.press_key.side_effect = press
    failure = task.CurrencyWarsPageBlocked(initial, "对局画面持续无法识别")
    assert world.war._escape_blocked_page(failure, set()) is prompt
    assert state.keys == ["esc"] and not state.clicks


def test_capture_retries_a_transient_screenshot_timeout_without_input(monkeypatch, world):
    expected = page(Page.BOARD, stage="1-2")
    capture = Mock(side_effect=(RuntimeError("截图超时"), expected))
    monkeypatch.setattr(world.war, "_capture", capture)
    assert world.war._observe() is expected
    assert capture.call_count == 2
    world.auto.click_element_with_pos.assert_not_called()
    world.auto.press_key.assert_not_called()


@pytest.mark.parametrize("current_match", ("playing", "entry_sent", None))
def test_observation_preserves_the_first_result_only_for_the_current_match(monkeypatch, world, current_match):
    result = Frame(CANVAS, labels(("对局胜利", 960, 233)))
    detail = Frame(CANVAS, labels(("返回货币战争", 960, 899)))
    monkeypatch.setattr(world.war, "_capture", Mock(side_effect=(result, detail)))
    world.war.in_match = current_match == "playing"
    world.war.mode_confirmed = current_match == "entry_sent"

    assert world.war._observe() is result
    assert world.war._observe() is detail
    assert world.war.result is (True if current_match else None)


def test_observation_recaptures_after_screenshot_ocr_and_first_page_failures(monkeypatch, world):
    class BrokenPage:
        @property
        def page(self):
            raise ValueError("模板读取失败")

    expected = page(Page.BOARD, stage="1-2")
    world.auto.screenshot = CANVAS
    world.auto.ocr_result = ()
    world.auto.take_screenshot.side_effect = (RuntimeError("截图超时"), True, True, True, True)
    world.auto.perform_ocr.side_effect = (RuntimeError("OCR 推理失败"), None, None, None)
    parse = Mock(side_effect=(BrokenPage(), page(Page.UNKNOWN), expected))
    monkeypatch.setattr(ui.Frame, "from_ocr", parse)

    assert world.war._observe() is expected
    assert world.auto.take_screenshot.call_count == task.MAX_CAPTURE_ATTEMPTS
    assert all(call.kwargs == {"raise_on_error": True} for call in world.auto.perform_ocr.call_args_list)
    world.auto.click_element_with_pos.assert_not_called()


def test_start_reports_persistent_game_capture_failure_after_retries(monkeypatch, world):
    capture = Mock(side_effect=RuntimeError("截图超时"))
    monkeypatch.setattr(world.war, "_capture", capture)
    with pytest.raises(task.CurrencyWarsUnavailable, match="连续无法获取或识别游戏画面"):
        world.war.start()
    assert capture.call_count == 5
    task.save_error_screenshot.assert_called_once()


def test_entry_can_continue_when_launch_receipt_arrived_after_the_timeout(monkeypatch, world):
    lobby = home()
    started = page(Page.BOARD, stage="1-1")
    state = drive(monkeypatch, world, lobby)

    def launch(*_):
        world.war._start_match_sent = True
        world.war.mode_confirmed = True
        state.frame = started
        raise task.CurrencyWarsReceiptTimeout("未确认开局")

    monkeypatch.setattr(world.war, "_launch", Mock(side_effect=launch))
    assert world.war._enter_with_recovery(lobby, resume=False) is started
    world.war._launch.assert_called_once()


@pytest.mark.parametrize("won", (True, False))
def test_unreadable_reward_transition_preserves_the_verified_match_result(monkeypatch, world, won):
    result = page(Page.MATCH_RESULT, ("挑战成功" if won else "挑战失败", 960, 233), ("返回货币战争", 960, 899))
    lobby = home()
    unknown = page(Page.UNKNOWN)
    state = drive(monkeypatch, world, result, lambda s, _: setattr(s, "frame", lobby))

    def get_reward(_):
        state.frame = unknown
        raise task.CurrencyWarsReceiptTimeout("领奖未确认")

    monkeypatch.setattr(world.war, "get_reward", Mock(side_effect=get_reward))
    assert world.war.start(resume=True) is won
    assert world.war.result is won
    task.Base.send_notification_with_screenshot.assert_called_once_with(
        "货币战争已完成" if won else "货币战争未完成",
        task.NotificationLevel.ALL if won else task.NotificationLevel.ERROR, result.image,
    )
    world.war.get_reward.assert_called_once()
    world.cfg.save_timestamp.assert_not_called()


def test_reward_timeout_propagates_budget_error_after_the_match_was_decided(monkeypatch, world):
    result = page(Page.MATCH_RESULT, ("挑战成功", 960, 233), ("返回货币战争", 960, 899))
    lobby = home()
    drive(monkeypatch, world, result, lambda s, _: setattr(s, "frame", lobby))
    get_reward = Mock(side_effect=task.CurrencyWarsBudgetExceeded("总时限"))
    monkeypatch.setattr(world.war, "get_reward", get_reward)

    with pytest.raises(task.CurrencyWarsBudgetExceeded, match="总时限"):
        world.war.start(resume=True)
    assert world.war.result is True
    world.cfg.save_timestamp.assert_not_called()


def test_home_score_fallback_reads_single_line_ocr(monkeypatch, world):
    lobby = home()
    drive(monkeypatch, world, lobby)
    world.auto.get_single_line_text.return_value = "18000/18000"

    assert world.war.start(weekly=True) is True
    assert world.war.weekly_score == (18000, 18000)
    world.cfg.save_timestamp.assert_called_once_with("currencywars_timestamp")


def test_transition_wait_preserves_a_result_heading_shown_without_buttons(monkeypatch, world):
    detail = Frame(CANVAS, labels(("返回货币战争", 960, 899)))
    result = Frame(CANVAS, labels(("对局胜利", 960, 233)))
    lobby = home()
    assert result.page == detail.page == Page.MATCH_RESULT

    def capture(state):
        if state.frame is result:
            state.frame = lobby
        elif world.now[0] > 0 and state.frame is detail:
            state.frame = result

    state = drive(monkeypatch, world, detail, after_capture=capture)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000, 18000), False))
    assert world.war.start(resume=True)
    assert world.war.result is True
    assert state.clicks == [(Page.MATCH_RESULT, (960, 899))]


def test_timestamp_write_failure_keeps_the_confirmed_weekly_score_and_match_result(monkeypatch, world):
    result = page(Page.MATCH_RESULT, ("挑战成功", 960, 233), ("返回货币战争", 960, 899))
    lobby = page(Page.HOME, ("开始货币战争", 1600, 972), ("积分", 381, 961), ("18000/18000", 353, 1000))
    routes = {(result, (960, 899)): lobby}
    drive(monkeypatch, world, result, lambda s, p: setattr(s, "frame", routes[s.frame, p]))
    world.cfg.save_timestamp.side_effect = OSError("暂时无法写入配置")
    logger = Mock()
    monkeypatch.setattr(task, "log", logger)

    assert world.war.start(resume=True)
    assert world.war.result is True
    logger.warning.assert_any_call("货币战争周积分已达标，写入完成时间失败：暂时无法写入配置")
    world.cfg.save_timestamp.assert_called_once_with("currencywars_timestamp")


def portraits(*cards):
    """在卡位中心绘制可区分的纹理肖像。cards 为 (卡位, 随机种子[, 亮度偏移])。"""
    image = CANVAS.copy()
    for point, seed, *shift in cards:
        x, y = point
        patch = np.random.default_rng(seed).integers(40, 216, (61, 60, 3)).astype(np.int16)
        patch = np.clip(patch + (shift[0] if shift else 0), 0, 255).astype(np.uint8)
        image.paste(Image.fromarray(patch), (x - 30, y - 31))
    return image


def board_screen(image, slots, *extra, stage="2-5", gold=10, **properties):
    """真实卡位读取所需的棋盘帧：肖像来自图像，占用、站位标记和星级按给定卡位返回。"""
    used = sum(s.occupied for s in slots if s.zone != "bench")
    frame = Frame(image, labels(*extra))
    frame.__dict__.update(page=Page.BOARD, stage=stage, capacity=(used, used), gold=gold, **properties)
    occupied = {s.point for s in slots if s.occupied}
    frame.slots = lambda: slots
    frame.slot_occupied = lambda point: point in occupied
    frame.card_role = lambda _: (True, True)
    frame.card_stars = lambda *_, **__: 1
    frame.assigned_halo = lambda _: False
    return frame


def employee(name, role="前台", stage="2-5"):
    detail = page(Page.DETAIL, (name, 1610, 228), (role, 1575, 279), stage=stage)
    detail.employee_output = lambda **_: False
    return detail


def test_board_scan_keeps_an_unreadable_name_until_the_card_changes(monkeypatch, world):
    trailblazer = slot("bench", 2, occupied=True)
    original = board_screen(portraits((trailblazer.point, 7)), (trailblazer,))
    replaced = board_screen(portraits((trailblazer.point, 8)), (trailblazer,))
    detail = employee("星", "前后台")
    # 单字的开拓者名不符合角色名规则，读详情后仍无法得到姓名。
    detail.employee_name = lambda **_: None
    current = [original]
    state = drive(monkeypatch, world, original,
                  lambda s, p: setattr(s, "frame", detail if p == trailblazer.point else current[0]))

    for _ in range(3):
        after, scanned = world.war._read_board(state.frame)
        assert after is original and scanned.slots == (trailblazer,)
    assert state.clicks == [(Page.BOARD, trailblazer.point), (Page.DETAIL, (12, 12))]

    current[0] = state.frame = replaced
    after, scanned = world.war._read_board(replaced)
    assert after is replaced and scanned.slots == (trailblazer,)
    assert state.clicks[2:] == [(Page.BOARD, trailblazer.point), (Page.DETAIL, (12, 12))]


def test_board_scan_reuses_a_known_card_after_a_brightness_shift_without_waiting(monkeypatch, world):
    flower = slot("front", 0, occupied=True)
    clean = board_screen(portraits((flower.point, 11)), (flower,))
    brighter = board_screen(portraits((flower.point, 11, 40)), (flower,))
    detail = employee("花火")
    state = drive(monkeypatch, world, clean, lambda s, p: setattr(s, "frame", detail if p == flower.point else clean))
    assert world.war._read_board(clean)[1].slots[0].unit.name == "花火"
    clicks, started = list(state.clicks), world.now[0]

    state.frame = brighter
    after, scanned = world.war._read_board(brighter)
    assert after is brighter and scanned.slots[0].unit.name == "花火"
    assert state.clicks == clicks and world.now[0] == started


@pytest.mark.parametrize("both_new", (False, True))
def test_board_scan_names_a_just_bought_card_without_reopening_its_detail(monkeypatch, world, both_new):
    """刚买下的卡落在买前空着的备战格。只多出这一张、且本局读过这名角色时沿用商店里的姓名和站位，不再打开详情；
    多出不止一张时照常逐张读详情。"""
    flower = slot("front", 0, occupied=True)
    bench = (slot("bench", 0, occupied=both_new), slot("bench", 1, occupied=True))
    before = board_screen(portraits((flower.point, 11)), (flower, slot("bench", 0), slot("bench", 1)))
    after = board_screen(portraits((flower.point, 11), (bench[0].point, 31), (bench[1].point, 21)), (flower, *bench))
    details = {flower.point: employee("花火"), bench[0].point: employee("知更鸟"), bench[1].point: employee("花火")}
    current = [before]
    state = drive(monkeypatch, world, before, lambda s, p: setattr(s, "frame", details.get(p, current[0])))
    world.war._read_board(before)
    assert state.clicks == [(Page.BOARD, flower.point), (Page.DETAIL, (12, 12))]

    world.war.purchased_card = task.PurchasedCard("2-5", "花火", frozenset({0, 1}))
    current[0] = state.frame = after
    _, scanned = world.war._read_board(after)
    names = [(s.zone, s.index, s.unit.name) for s in scanned.slots if s.unit]
    expected = [("front", 0, "花火"), *([("bench", 0, "知更鸟")] if both_new else []), ("bench", 1, "花火")]
    assert names == expected
    reads = [(Page.BOARD, bench[0].point), (Page.DETAIL, (12, 12)), (Page.BOARD, bench[1].point), (Page.DETAIL, (12, 12))]
    assert state.clicks[2:] == (reads if both_new else [])
    assert world.war.purchased_card is None


@pytest.mark.parametrize("outcome", ("settled", "changed", "budget", "stopped"))
def test_board_scan_waits_for_a_closing_shop_before_reopening_a_known_card(monkeypatch, world, outcome):
    flower = slot("front", 0, occupied=True)
    clean = board_screen(portraits((flower.point, 11)), (flower,))
    # 收起商店时，滑走的商品卡还盖在前台卡位上。
    covered = board_screen(portraits((flower.point, 11), ((flower.point[0], flower.point[1] - 8), 99)), (flower,))
    changed = board_screen(portraits((flower.point, 12)), (flower,))
    detail = employee("花火")
    after_close = {"settled": clean, "changed": changed, "budget": clean, "stopped": clean}[outcome]
    current = [clean]
    state = drive(monkeypatch, world, clean,
                  lambda s, p: setattr(s, "frame", detail if p == flower.point else current[0]))
    world.war._read_board(clean)
    assert state.clicks == [(Page.BOARD, flower.point), (Page.DETAIL, (12, 12))]

    current[0] = state.frame = after_close
    if outcome == "budget":
        world.war.deadline = world.now[0]
        with pytest.raises(task.CurrencyWarsBudgetExceeded):
            world.war._read_board(covered)
    elif outcome == "stopped":
        task.pause_ctl.checkpoint.side_effect = RunStopRequested
        with pytest.raises(RunStopRequested):
            world.war._read_board(covered)
    else:
        after, scanned = world.war._read_board(covered)
        assert after is after_close and scanned.slots[0].unit.name == "花火"
    reopened = [(Page.BOARD, flower.point), (Page.DETAIL, (12, 12))] if outcome == "changed" else []
    assert state.clicks[2:] == reopened


def test_interrupted_stash_move_only_forgets_its_two_slots(monkeypatch, world):
    """暂存这一步被打断（如商店自动弹出）时，最多只有两端的卡变了：只作废这两格的姓名，其余卡位不整盘重认。"""
    stage = "2-4"
    source, spare = slot("front", 0, CORE), slot("bench", 1)
    frame = page(Page.BOARD, stage=stage, capacity=(1, 4))
    for key in (("front", 0), ("front", 1), ("back", 0), ("bench", 1), ("bench", 2)):
        world.war.slot_cache[key] = task.SlotIdentity(np.zeros((12, 12, 3), np.int16), "角色", False)
    world.war.held_deployment = (source, spare)
    monkeypatch.setattr(world.war, "_stable_preparation", lambda *_: frame)
    monkeypatch.setattr(world.war, "_read_board", lambda f: (f, None))
    error = task.CurrencyWarsActionUnready("暂存角色的布阵计划需要重读")
    assert world.war._recover_deployment(board(source, spare, stage=stage), error) is frame
    assert sorted(world.war.slot_cache) == [("back", 0), ("bench", 2), ("front", 1)]


@pytest.mark.parametrize(("operation", "kept"), (("武装箱", True), ("晶矿", True), ("商店", True), ("经验", True),
                                                 ("备战腾位", True), ("拆装", True), ("部署", False)))
def test_preparation_recovery_keeps_confirmed_names_unless_cards_may_have_moved(monkeypatch, world, operation, kept):
    frame = page(Page.BOARD, stage="2-3", capacity=(1, 4))
    world.war.slot_cache[("front", 0)] = task.SlotIdentity(np.zeros((12, 12, 3), np.int16), "花火", False)
    monkeypatch.setattr(world.war, "_stable_preparation", lambda *_: frame)
    assert world.war._recover_preparation("2-3", operation, task.CurrencyWarsReceiptTimeout("回执未确认")) is frame
    assert bool(world.war.slot_cache) is kept


def test_play_step_recovery_keeps_confirmed_names(monkeypatch, world):
    before = page(Page.HALO, stage="1-6")
    world.war.slot_cache[("bench", 2)] = task.SlotIdentity(np.zeros((12, 12, 3), np.int16), None, False)
    world.war.deployment_moves = ((slot("bench", 0, CORE), slot("front", 0)),)
    state = drive(monkeypatch, world, page(Page.BOARD, stage="1-6"))
    assert world.war._recover_play_step(before, task.CurrencyWarsActionUnready("光环点选后未转场")) is state.frame
    assert ("bench", 2) in world.war.slot_cache and world.war.deployment_moves == ()


def test_halo_identity_recheck_only_forgets_front_names(monkeypatch, world):
    target = slot("front", 0, CORE)
    world.war.halo_candidate = halo_selection(target)
    for key in (("front", 0), ("front", 1), ("back", 0), ("bench", 2)):
        world.war.slot_cache[key] = task.SlotIdentity(np.zeros((12, 12, 3), np.int16), "角色", False)
    halo = page(Page.HALO, stage="2-7")
    returned = page(Page.BOARD, stage="2-7")
    monkeypatch.setattr(world.war, "_return_halo_board", lambda _: returned)
    assert world.war._recover_halo_identity(halo, (0.5,), "身份未确认") is returned
    assert sorted(world.war.slot_cache) == [("back", 0), ("bench", 2)]


def stock(frame, *items, worn=None):
    """给棋盘帧的物品栏画出按名称区分的图标，并设置卡面装备数。不在图鉴里的物品（如羁绊徽章）按名称识别为 None。
    超过六件的物品和游戏一样依次排到左侧扩列。"""
    points = tuple((ui.INVENTORY_COLUMNS[index // 6], 248 + 77 * (index % 6)) for index in range(len(items)))
    image = np.array(frame.image)
    for (x, y), item in zip(points, items):
        image[y - 24:y + 24, x - 24:x + 24] = np.random.default_rng(zlib.crc32(item.encode())).integers(30, 226, (48, 48, 3))
    frame.image = Image.fromarray(image)
    frame.inventory_items = lambda: points[:6]
    frame.spare_inventory_items = lambda: points[6:]
    frame.inventory_equipment = lambda: tuple(zip(points[:6], (item if item in ui.ITEMS else None for item in items)))
    frame.card_equipment = lambda s: (worn or {}).get(s.point, 0)
    frame.slot_occupied = lambda point: True
    return frame


def scan_lineup_equipment(world, frame, team):
    runner = world.war
    runner.configured_strategy = registry.HIGH_ANAXA
    runner._set_strategy_for_mode("normal")
    observed = tuple(replace(s, unit=replace(s.unit, equipment=frame.card_equipment(s))) for s in team.slots)
    team = replace(team, slots=observed, lineup=runner.lineup)
    state = model.PrepSnapshot(team, inventory_layout=frame.inventory_equipment(),
                               deferred_ops=frozenset({"商店", "部署", "经验"}))
    action = runner.autonomous_strategy.decide_prep(state)
    if isinstance(action, model.AdvanceBoardAction):
        return frame
    assert isinstance(action, model.ScanRecommendationsAction)
    return runner._execute_autonomous_prep(frame, team, action)


def test_anaxa_equipment_reopens_only_after_new_materials_arrive(monkeypatch, world):
    stage = "2-5"
    core, support, full = slot("front", 0, CORE), slot("back", 0, CER), slot("front", 1, FILLER)
    team = board(core, support, full, stage=stage, used=3, capacity=3, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    menu = page(Page.EQUIPMENT, stage=stage)
    screens = []
    opened = []

    def screen(*items):
        frame = stock(page(Page.BOARD, stage=stage, capacity=(3, 3)), *items, worn={full.point: 3})
        screens.append(frame)
        return frame

    def open_equipment(frame, s):
        opened.append(s.unit.name)
        return menu

    monkeypatch.setattr(world.war, "_open_equipment", open_equipment)
    state = drive(monkeypatch, world, menu, lambda s, _: setattr(s, "frame", screens[-1]))
    debug = Mock()
    monkeypatch.setattr(task.log, "debug", debug)

    for items, expected in (
            (("折叠小刀", "生命之花"), ["那刻夏", "刻律德菈"]),
            (("折叠小刀", "生命之花"), []),
            (("折叠小刀",), []),
            (("折叠小刀", "生命之花", "和平手枪"), ["那刻夏", "刻律德菈"]),
    ):
        opened.clear()
        current = screen(*items)
        state.frame = current
        assert scan_lineup_equipment(world, current, team) is current
        assert opened == expected
    skips = [call.args[0] for call in debug.call_args_list if "配装跳过" in call.args[0]]
    assert skips[0] == "货币战争 标准博弈 2-5 配装跳过：瓦尔特（装备已满）"
    assert "那刻夏（物品栏没有新增装备）" in skips[1] and "刻律德菈（物品栏没有新增装备）" in skips[1]


def test_high_equipment_rescan_skips_teammates_already_without_options(monkeypatch, world, high_lineup):
    stage = "2-4"
    core, healer = slot("front", 0, CORE), slot("back", 0, BAILU)
    team = board(core, healer, stage=stage, used=2, lineup=high_lineup)
    fight, recommend, action = (1818, 750), (1512, 818), (1170, 720)
    ready = stock(page(Page.BOARD, ("出战", *fight), stage=stage), "生命之花", "轮滑鞋", "量产型装甲")
    # 合成用掉一件材料。剩余两件时仍会继续扫描，只剩一件简易材料会留给后续奖励。
    rescanning = stock(page(Page.BOARD, ("出战", *fight), stage=stage), "生命之花", "量产型装甲",
                       worn={core.point: 1})
    for frame in (ready, rescanning):
        frame.slot_occupied = lambda point: point in (core.point, healer.point)
    core_detail = page(Page.DETAIL, ("那刻夏", 1538, 230), ("推荐", *recommend), stage=stage)
    healer_detail = page(Page.DETAIL, ("白露", 1538, 230), ("推荐", *recommend), stage=stage)
    core_menu = page(Page.EQUIPMENT, ("那刻夏", 1538, 230), ("合成", *action), stage=stage)
    healer_menu = page(Page.EQUIPMENT, ("白露", 1538, 230), stage=stage)
    equipped = page(Page.EQUIPMENT, ("那刻夏", 1538, 230), stage=stage)
    core_detail_again = page(Page.DETAIL, ("那刻夏", 1538, 230), ("推荐", *recommend), stage=stage)
    no_options = page(Page.EQUIPMENT, ("那刻夏", 1538, 230), stage=stage)
    battle_page = page(Page.BATTLE)
    equipped.equipment_changed = lambda before: before is core_menu
    routes = {
        (ready, core.point): core_detail, (core_detail, recommend): core_menu, (core_menu, (12, 12)): ready,
        (ready, healer.point): healer_detail, (healer_detail, recommend): healer_menu,
        (healer_menu, (12, 12)): ready, (core_menu, action): equipped, (equipped, (12, 12)): rescanning,
        (rescanning, core.point): core_detail_again, (core_detail_again, recommend): no_options,
        (no_options, (12, 12)): rescanning, (rescanning, fight): battle_page,
    }
    state = drive(monkeypatch, world, ready, lambda s, p: setattr(s, "frame", routes[s.frame, p]))

    assert world.war._finish_preparation(ready, team) is battle_page
    assert state.clicks == [
        (Page.BOARD, core.point), (Page.DETAIL, recommend), (Page.EQUIPMENT, (12, 12)),
        (Page.BOARD, healer.point), (Page.DETAIL, recommend), (Page.EQUIPMENT, (12, 12)),
        (Page.BOARD, core.point), (Page.DETAIL, recommend), (Page.EQUIPMENT, action), (Page.EQUIPMENT, (12, 12)),
        (Page.BOARD, core.point), (Page.DETAIL, recommend), (Page.EQUIPMENT, (12, 12)),
        (Page.BOARD, fight),
    ]


def unwanted_shop(stage, *, gold, empty=(2, 3, 4)):
    offers = (model.Offer("罗刹", 3, (473, 194), 0, False, True), model.Offer("桂乃芬", 2, (742, 194), 1, True, True))
    shop = page(Page.SHOP, ("收起", 1623, 982), stage=stage, gold=gold, offers=offers, shop_refresh_price=2)
    shop.shop_slot_empty = lambda column: column in empty
    return shop


def preparation_board(stage, gold, *, bench=True):
    return board(slot("front", 0, CORE), slot("back", 0, CER), *((slot("bench", 0),) if bench else ()),
                 stage=stage, used=2, capacity=2, level=4, gold=gold, exp=(0, 20))


@pytest.mark.parametrize(("second_gold", "empty", "reopened"), (
    (10, (2, 3, 4), False),
    (10, (2, 3), True),
    (1, (2, 3, 4), False),
))
def test_prepare_does_not_reopen_a_fully_read_shop_that_would_not_act(monkeypatch, world, second_gold, empty,
                                                                       reopened):
    stage = "2-5"
    frame = page(Page.BOARD, ("出战", 1818, 750), stage=stage, gold=10, experience_cost=4)
    teams = iter((preparation_board(stage, 10), preparation_board(stage, second_gold)))
    current = [None]
    opened = []
    monkeypatch.setattr(world.war, "_settle_board", lambda f: f)
    monkeypatch.setattr(world.war, "_collect_preparation_rewards", lambda f: (f, True))

    def read(f):
        return f, current[0]

    def open_shop(f):
        opened.append(current[0].gold)
        return unwanted_shop(stage, gold=current[0].gold, empty=empty)

    monkeypatch.setattr(world.war, "_read_board", read)
    monkeypatch.setattr(world.war, "_open_shop", open_shop)
    monkeypatch.setattr(world.war, "_settle_shop", lambda f: f)
    monkeypatch.setattr(world.war, "_close_shop", lambda f: frame)
    monkeypatch.setattr(world.war, "_finish_preparation", lambda f, b: f)
    for _ in range(2):
        current[0] = next(teams)
        assert world.war._prepare(frame) is frame
    assert opened == ([10, second_gold] if reopened else [10])


def test_shop_catalog_after_a_purchase_decides_whether_to_reopen(world):
    stage = "1-5"
    sparkle = model.Offer("花火", 2, (742, 194), 1, True, True)
    rest = model.Offer("黑天鹅", 3, (473, 194), 0, False, True)
    shop = page(Page.SHOP, stage=stage, shop_refresh_price=2)
    shop.shop_slot_empty = lambda column: column > 1
    after = board(slot("front", 0, CORE), slot("back", 0, CER), slot("bench", 0, replace(FILLER, name="花火")),
                  slot("bench", 1), stage=stage, used=2, capacity=3, level=4, gold=8, exp=(0, 20), lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)

    world.war._remember_catalog(shop, stage, (rest, sparkle), 0, sold=sparkle)
    assert world.war.shop_catalog.offers == (rest,)
    assert not world.war._shop_needs_visit(after, 0, 4)
    assert world.war._shop_needs_visit(after, 1, 4)
    assert world.war._shop_needs_visit(replace(after, stage="1-6"), 0, 4)
    world.war._remember_catalog(shop, stage, (rest, sparkle), 0)
    assert world.war._shop_needs_visit(replace(after, slots=after.slots[:2] + (slot("bench", 0), slot("bench", 1))),
                                       0, 4)


@pytest.mark.parametrize("fault", ("none", "box_receipt", "card_replaced"))
def test_node_preparation_reads_each_card_once_across_the_halo_return(monkeypatch, world, fault):
    """复现 2-5：认人、收起商店、光环返回后第二遍备战。只有真正换过的卡才重开详情。"""
    stage, fight = "2-5", (1818, 750)
    flower, core = slot("front", 0, occupied=True), slot("front", 1, occupied=True)
    trailblazer, spare = slot("bench", 2, occupied=True), slot("bench", 3)
    layout = (flower, core, trailblazer, spare)
    seeds = {flower.point: 11, core.point: 12, trailblazer.point: 7}

    def screen(*overlay, replaced=False):
        cards = [(point, 8 if replaced and point == trailblazer.point else seed) for point, seed in seeds.items()]
        return board_screen(portraits(*cards, *overlay), layout, ("出战", *fight), stage=stage, experience_cost=4)

    clean = screen()
    # 收起商店的首帧：商品卡从前台卡位上滑过。
    covered = screen(((flower.point[0], flower.point[1] - 8), 99), ((core.point[0], core.point[1] - 8), 98))
    renewed = screen(replaced=True)
    details = {flower.point: employee("花火"), core.point: employee("那刻夏"), trailblazer.point: employee("星", "前后台")}
    details[trailblazer.point].employee_name = lambda **_: None
    battle_page = page(Page.BATTLE)
    shop = unwanted_shop(stage, gold=10)
    boards = [clean]
    opened_shop = []

    def click(state, point):
        if state.frame.page == Page.BOARD and point in details:
            state.frame = details[point]
        elif state.frame.page == Page.DETAIL:
            state.frame = boards[-1]
        elif point == fight:
            state.frame = battle_page
        else:
            raise AssertionError((state.frame.page, point))

    def open_shop(f):
        opened_shop.append(f.stage)
        state.frame = shop
        return shop

    def close_shop(f):
        state.frame = boards[-1]
        return covered

    state = drive(monkeypatch, world, clean, click)
    monkeypatch.setattr(world.war, "_gather", lambda f: f)
    monkeypatch.setattr(world.war, "_open_shop", open_shop)
    monkeypatch.setattr(world.war, "_settle_shop", lambda f: f)
    monkeypatch.setattr(world.war, "_close_shop", close_shop)
    assert world.war._prepare(clean) is battle_page
    first_pass = [(Page.BOARD, flower.point), (Page.DETAIL, (12, 12)), (Page.BOARD, core.point),
                  (Page.DETAIL, (12, 12)), (Page.BOARD, trailblazer.point), (Page.DETAIL, (12, 12)),
                  (Page.BOARD, fight)]
    assert state.clicks == first_pass and opened_shop == [stage]

    second = renewed if fault == "card_replaced" else clean
    boards.append(second)
    state.frame = second
    if fault == "box_receipt":
        boxes = iter((ui.Label("开启", (1188, 952)),))
        monkeypatch.setattr(world.war, "_box_button", lambda f: next(boxes, None))

        def failed_box(f, box):
            raise task.CurrencyWarsReceiptTimeout("武装箱开启后未确认奖励界面")

        monkeypatch.setattr(world.war, "_open_box", failed_box)
    assert world.war._prepare(second) is battle_page
    reread = [(Page.BOARD, trailblazer.point), (Page.DETAIL, (12, 12))] if fault == "card_replaced" else []
    assert state.clicks[len(first_pass):] == [*reread, (Page.BOARD, fight)]
    assert opened_shop == [stage]


@pytest.mark.parametrize(("entry", "fault"), (
    ("single", "none"), ("loop", "none"), ("takeover", "none"), ("daily", "none"),
    ("takeover", "step_failure"), ("loop", "step_failure"), ("takeover", "budget"), ("takeover", "stopped"),
))
def test_anaxa_node_reads_each_card_once_through_the_task_entry(monkeypatch, world, entry, fault):
    """从任务入口跑完一个节点：认人、商店收起、提示弹层返回后的第二遍备战，再到整局结算。"""
    stage, fight, settlement, tip = "2-5", (1818, 750), (960, 899), (125, 170)
    # 那刻夏已在前台首位，不需要先调位。
    core, flower = slot("front", 0, occupied=True), slot("front", 1, occupied=True)
    trailblazer, spare = slot("bench", 2, occupied=True), slot("bench", 3)
    layout = (core, flower, trailblazer, spare)
    cards = ((core.point, 12), (flower.point, 11), (trailblazer.point, 7))
    clean = board_screen(portraits(*cards), layout, ("出战", *fight), stage=stage, experience_cost=4)
    covered = board_screen(portraits(*cards, ((flower.point[0], flower.point[1] - 8), 99)), layout,
                           ("出战", *fight), stage=stage, experience_cost=4)
    details = {flower.point: employee("花火"), core.point: employee("那刻夏"), trailblazer.point: employee("星", "前后台")}
    details[trailblazer.point].employee_name = lambda **_: None
    notice = page(Page.HALO_TIP, stage=stage)
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", *settlement))
    lobby, modes = home(), mode(("进入超频博弈", 1638, 960))
    rank_page = page(Page.RANK, ("开始对局", 1680, 965), rank_mode="overclock", enemy_rank=1, lowest_rank=True)
    routes = {(lobby, (1600, 972)): modes, (modes, (1638, 960)): rank_page, (rank_page, (1680, 965)): clean,
              (notice, tip): clean, (won, settlement): lobby}
    world.cfg.currencywars_type = "overclock"
    world.cfg.currencywars_rank_difficulty = "lowest"
    world.cfg.currencywars_strategy = registry.HIGH_ANAXA
    shop = unwanted_shop(stage, gold=10)
    fights = []
    shops = []

    def click(state, point):
        current = state.frame
        if current.page == Page.BOARD and point in details:
            state.frame = details[point]
        elif current.page == Page.DETAIL:
            state.frame = clean
        elif current.page == Page.BOARD and point == fight:
            fights.append(current.stage)
            state.frame = notice if len(fights) == 1 else won
        else:
            state.frame = routes[current, point]

    def open_shop(f):
        shops.append(f.stage)
        state.frame = shop
        return shop

    def close_shop(f):
        state.frame = clean
        if fault == "budget":
            world.now[0] = world.war.deadline
        elif fault == "stopped":
            task.pause_ctl.checkpoint.side_effect = RunStopRequested
        return covered

    play_step = world.war._play_step
    failures = []

    def flaky_step(frame):
        # 提示弹层第一次处理时抛出局部故障，走通用的现场恢复。
        if fault == "step_failure" and frame.page == Page.HALO_TIP and not failures:
            failures.append(frame.page)
            raise task.CurrencyWarsActionUnready("提示弹层暂未确认")
        return play_step(frame)

    state = drive(monkeypatch, world, clean if entry == "takeover" else lobby, click)
    monkeypatch.setattr(world.war, "_gather", lambda f: f)
    monkeypatch.setattr(world.war, "_open_shop", open_shop)
    monkeypatch.setattr(world.war, "_settle_shop", lambda f: f)
    monkeypatch.setattr(world.war, "_close_shop", close_shop)
    monkeypatch.setattr(world.war, "_play_step", flaky_step)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000 if world.war.result else 15000, 18000), False))
    reads = [(Page.BOARD, core.point), (Page.DETAIL, (12, 12)), (Page.BOARD, flower.point),
             (Page.DETAIL, (12, 12)), (Page.BOARD, trailblazer.point), (Page.DETAIL, (12, 12))]

    if fault in ("budget", "stopped"):
        with pytest.raises(task.CurrencyWarsBudgetExceeded if fault == "budget" else RunStopRequested):
            world.war.start(resume=True)
        assert state.clicks == reads and shops == [stage] and not fights
        return
    if entry == "daily":
        from tasks.daily import daily

        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        assert daily.Daily._run_currency_wars()
    else:
        assert world.war.start(resume=entry == "takeover", loop=entry == "loop")
    board_clicks = [click for click in state.clicks if click[0] in (Page.BOARD, Page.DETAIL)]
    assert board_clicks == [*reads, (Page.BOARD, fight), (Page.BOARD, fight)]
    assert shops == [stage] and fights == [stage, stage]
    assert failures == ([Page.HALO_TIP] if fault == "step_failure" else [])
    assert state.frame is lobby and world.war.result is True and not state.keys


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
def test_anonymous_move_neither_checks_nor_writes_real_names(monkeypatch, world):
    """匿名棋盘按卡位命名，移动后只作废旧的姓名缓存。"""
    placeholder = model.Unit("备战席第 1 格角色", True, True, 1)
    source, target = slot("bench", 0, placeholder), slot("front", 0)
    team = board(source, target, stage="1-1", used=0, capacity=1)
    before = page(Page.BOARD, stage="1-1", capacity=(0, 1))
    after = page(Page.BOARD, stage="1-1", capacity=(1, 1))
    monkeypatch.setattr(before, "slot_occupied", lambda point: point == source.point)
    monkeypatch.setattr(after, "slot_occupied", lambda point: point == target.point)
    monkeypatch.setattr(after, "slot_portrait_matches", lambda *_: True)
    world.war.slot_cache[("bench", 0)] = task.SlotIdentity(np.zeros((12, 12, 3), np.int16), "那刻夏", True)
    world.war.slot_cache[("front", 0)] = task.SlotIdentity(np.zeros((12, 12, 3), np.int16), "花火", False)
    state = drive(monkeypatch, world, before)
    world.auto.drag_mouse.side_effect = lambda *_, **__: setattr(state, "frame", after) or True

    assert world.war._move(before, team, source, target) is after
    assert world.auto.drag_mouse.call_count == 1
    assert ("bench", 0) not in world.war.slot_cache and ("front", 0) not in world.war.slot_cache


GUINAIFEN = model.Unit("桂乃芬", True, True, 1)
# 1-1 换人场景：桂乃芬先回备战席，再让刻律德菈上后台第 1 格。
SWAP_SEEDS = {"那刻夏": 31, "桂乃芬": 32, "长夜月": 33, "刻律德菈": 34}
SWAP_ROLES = {31: (True, False), 32: (True, True), 33: (True, True), 34: (False, True)}


def swap_screen(cards, *, capacity=None, fight=(1818, 750), stage="1-1"):
    """cards 为 (卡位, 角色名[, 亮度偏移])。卡位按 slot() 的几何，占用、站位和人口按给定卡片返回。"""
    places = (("front", 0), ("front", 1), ("front", 2), ("back", 0), ("back", 1), ("bench", 0), ("bench", 1))
    taken = {(zone, index): (name, *shift) for (zone, index), name, *shift in cards}
    layout = tuple(slot(zone, index, occupied=(zone, index) in taken) for zone, index in places)
    seeds = {s.point: SWAP_SEEDS[taken[s.zone, s.index][0]] for s in layout if s.occupied}
    image = portraits(*((s.point, seeds[s.point], *taken[s.zone, s.index][1:]) for s in layout if s.occupied))
    frame = board_screen(image, layout, ("出战", *fight), stage=stage, gold=0, experience_cost=4)
    if capacity is not None:
        frame.capacity = capacity
    frame.card_role = lambda s: SWAP_ROLES[seeds[s.point]]
    return frame


def test_move_keeps_a_known_card_whose_portrait_only_brightened(monkeypatch, world):
    """拖动前的核对与读盘一致：卡面抬起或变亮只改变缩略图，仍按已认出的角色移动。"""
    source, destination = slot("front", 1, GUINAIFEN), slot("bench", 1)
    team = board(slot("front", 0, CORE), source, slot("bench", 0, CER), destination, stage="1-1", used=2, capacity=2)
    normal = swap_screen(((("front", 0), "那刻夏"), (("front", 1), "桂乃芬"), (("bench", 0), "刻律德菈")),
                         capacity=(2, 2))
    lifted = swap_screen(((("front", 0), "那刻夏"), (("front", 1), "桂乃芬", 30), (("bench", 0), "刻律德菈")),
                         capacity=(2, 2))
    moved = swap_screen(((("front", 0), "那刻夏"), (("bench", 0), "刻律德菈"), (("bench", 1), "桂乃芬")),
                        capacity=(1, 2))
    mark = normal.slot_mark(source.point)
    world.war.slot_cache[("front", 1)] = task.SlotIdentity(
        task.cv2.resize(mark, (12, 12)).astype(np.int16), "桂乃芬", False, mark.copy())
    assert world.war._cached_identity(lifted, source) is not None
    state = drive(monkeypatch, world, lifted)
    world.auto.drag_mouse.side_effect = lambda *_, **__: setattr(state, "frame", moved) or True

    assert world.war._move(lifted, team, source, destination) is moved
    assert world.auto.drag_mouse.call_count == 1
    world.auto.park_mouse.assert_called_once_with((12 / 1920, 12 / 1080))
    assert world.war.slot_cache[("bench", 1)].name == "桂乃芬" and ("front", 1) not in world.war.slot_cache


def test_confirmed_move_names_the_destination_even_when_the_card_size_changes(monkeypatch, world):
    """备战席和场上的卡面大小不同。原位已空、目标格新占用时，落下的就是拖动的那张卡，不必回头重读详情。"""
    source, destination = slot("bench", 0, CER), slot("back", 0)
    team = board(slot("front", 0, CORE), source, destination, stage="1-1", used=1, capacity=2)
    before = swap_screen(((("front", 0), "那刻夏"), (("bench", 0), "刻律德菈")), capacity=(1, 2))
    # 上场后的卡面与备战席的肖像对不上（另一组纹理和亮度）。
    after = swap_screen(((("front", 0), "那刻夏"), (("back", 0), "长夜月", 60)), capacity=(2, 2))
    state = drive(monkeypatch, world, before)
    world.auto.drag_mouse.side_effect = lambda *_, **__: setattr(state, "frame", after) or True

    assert world.war._move(before, team, source, destination) is after
    assert world.war.slot_cache[("back", 0)].name == "刻律德菈"


@pytest.mark.parametrize("origin", ("moved", "read", "earlier_stage"))
def test_card_moved_this_node_takes_its_settled_portrait_instead_of_a_reread(monkeypatch, world, origin):
    """复现 new4 1-2：花火拖到前台后，回执那帧还在落位动画中，记下的卡面之后对不上。本节点拖动过的这一格稳定后
    沿用拖动时确认的姓名并更新卡面，不重开详情；读详情得来或上一节点拖动的记录对不上时仍照常重读。"""
    stage, target = "1-2", slot("front", 1)
    landing = swap_screen(((("front", 0), "那刻夏"), (("front", 1), "长夜月")), capacity=(2, 2), stage=stage)
    rested = swap_screen(((("front", 0), "那刻夏"), (("front", 1), "桂乃芬")), capacity=(2, 2), stage=stage)
    mark = landing.slot_mark(target.point)
    entry = task.SlotIdentity(task.cv2.resize(mark, (12, 12)).astype(np.int16), "桂乃芬", False, mark.copy())
    world.war.slot_cache[("front", 1)] = entry
    if origin != "read":
        world.war.moved_identities[("front", 1)] = ("1-1" if origin == "earlier_stage" else stage), entry
    drive(monkeypatch, world, rested)
    assert world.war._cached_identity(rested, target) is None

    frame, _ = world.war._settle_identities(rested, rested.slots())

    assert frame is rested
    refreshed = world.war._cached_identity(rested, target)
    if origin == "moved":
        assert refreshed is not None and refreshed.name == "桂乃芬"
        assert ("front", 1) not in world.war.moved_identities
    else:
        assert refreshed is None


def test_confirmed_move_is_marked_for_a_settled_portrait_refresh(monkeypatch, world):
    """拖动确认后记下的卡位同时登记为本节点刚挪入，供之后卡面稳定时更新。"""
    source, destination = slot("bench", 0, CER), slot("back", 0)
    team = board(slot("front", 0, CORE), source, destination, stage="1-1", used=1, capacity=2)
    before = swap_screen(((("front", 0), "那刻夏"), (("bench", 0), "刻律德菈")), capacity=(1, 2))
    after = swap_screen(((("front", 0), "那刻夏"), (("back", 0), "刻律德菈")), capacity=(2, 2))
    state = drive(monkeypatch, world, before)
    world.auto.drag_mouse.side_effect = lambda *_, **__: setattr(state, "frame", after) or True

    assert world.war._move(before, team, source, destination) is after
    stage, entry = world.war.moved_identities[("back", 0)]
    assert stage == "1-1" and entry is world.war.slot_cache[("back", 0)]
    world.war._reset_match_state()
    assert not world.war.moved_identities


def test_card_dragged_again_in_the_same_node_waits_for_its_landing_to_finish(monkeypatch, world):
    """复现 2026-11-21 五次「部署暂缓：角色移动未确认（……已尝试 0 次）」：刚拖入一格的卡接着又要挪，读盘那帧卡面
    还在落位动画中，取作拖动基准后每帧都对不上，等满时限也没拖。先等这张卡的卡面稳定再取基准，照常拖动。"""
    stage = "1-3"
    source, destination = slot("front", 1, GUINAIFEN), slot("bench", 1)
    team = board(slot("front", 0, CORE), source, slot("bench", 0, CER), destination, stage=stage, used=2, capacity=2)
    cards = ((("front", 0), "那刻夏"), (("bench", 0), "刻律德菈"))
    landing = swap_screen((*cards, (("front", 1), "桂乃芬", 60)), capacity=(2, 2), stage=stage)
    rested = swap_screen((*cards, (("front", 1), "桂乃芬")), capacity=(2, 2), stage=stage)
    moved = swap_screen((*cards, (("bench", 1), "桂乃芬")), capacity=(1, 2), stage=stage)
    mark = landing.slot_mark(source.point)
    entry = task.SlotIdentity(task.cv2.resize(mark, (12, 12)).astype(np.int16), "桂乃芬", False, mark.copy())
    world.war.slot_cache[("front", 1)] = entry
    world.war.moved_identities[("front", 1)] = stage, entry

    def settle(state):
        if state.frame is landing:
            state.frame = rested

    state = drive(monkeypatch, world, landing, after_capture=settle)
    world.auto.drag_mouse.side_effect = lambda *_, **__: setattr(state, "frame", moved) or True

    assert world.war._move(landing, team, source, destination) is moved
    assert world.auto.drag_mouse.call_count == 1
    assert world.war.slot_cache[("bench", 1)].name == "桂乃芬"


@pytest.mark.parametrize("delivered", (True, False))
def test_drag_parks_the_pointer_only_after_a_delivered_drag(monkeypatch, world, delivered):
    frame = page(Page.BOARD, stage="1-1")
    drive(monkeypatch, world, frame)
    world.auto.drag_mouse.return_value = delivered
    assert world.war._drag(frame, (735, 910), (735, 405)) is delivered
    world.auto.drag_mouse.assert_called_once_with((735 / 1920, 910 / 1080), (735 / 1920, 405 / 1080),
                                                  duration=0.5, end_pause=0.10, take_screenshot=False)
    assert world.auto.park_mouse.call_count == int(delivered)


def test_preparation_parks_the_pointer_once_per_node_before_reading_the_board(monkeypatch, world):
    """节点结算、节点说明的按钮落在备战席卡片上。每个节点第一次备战前把指针移到左上角，等卡片落回再读棋盘。"""
    rest = (12 / 1920, 12 / 1080)
    events = []
    drive(monkeypatch, world, page(Page.BOARD, stage="1-5"))
    world.auto.park_mouse.side_effect = lambda point: events.append(("移开指针", point, world.now[0])) or True

    def settle(frame):
        events.append(("读棋盘", frame.stage, world.now[0]))
        return page(Page.SHOP, stage=frame.stage)

    monkeypatch.setattr(world.war, "_settle_board", settle)
    for stage in ("1-5", "1-5", "1-6"):
        world.war._prepare(page(Page.BOARD, stage=stage))
    world.war._reset_match_state()
    world.war._prepare(page(Page.BOARD, stage="1-6"))

    assert [event[:2] for event in events] == [
        ("移开指针", rest), ("读棋盘", "1-5"), ("读棋盘", "1-5"),
        ("移开指针", rest), ("读棋盘", "1-6"), ("移开指针", rest), ("读棋盘", "1-6"),
    ]
    assert events[1][2] - events[0][2] == pytest.approx(task.POINTER_SETTLE_SECONDS)


@pytest.mark.parametrize("failure", ("window", "stopped"))
def test_pointer_parking_failure_keeps_preparing_but_a_stop_request_ends_it(monkeypatch, world, failure):
    frame, settled = page(Page.BOARD, stage="2-1"), page(Page.SHOP, stage="2-1")
    drive(monkeypatch, world, frame)
    world.auto.park_mouse.side_effect = (RuntimeError("无法获取游戏窗口尺寸") if failure == "window"
                                         else RunStopRequested())
    monkeypatch.setattr(world.war, "_settle_board", lambda f: settled)
    if failure == "stopped":
        with pytest.raises(RunStopRequested):
            world.war._prepare(frame)
    else:
        assert world.war._prepare(frame) is settled
    assert world.war.pointer_parked_stage == "2-1"


def test_unsent_held_move_keeps_confirmed_names_and_replans_once(monkeypatch, world):
    """暂存这一步还没拖动就失败时角色仍在原位：只作废对不上的那格，本节点保留一次重新规划。"""
    stage = "1-1"
    frame = page(Page.BOARD, ("出战", 1818, 750), stage=stage, gold=0, capacity=(2, 2))
    team = board(slot("front", 0, CORE), slot("front", 1, GUINAIFEN), slot("back", 0), slot("bench", 0, CER),
                 slot("bench", 1), stage=stage, used=2, capacity=2, gold=0, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    benched = board(slot("front", 0, CORE), slot("front", 1), slot("back", 0), slot("bench", 0, CER),
                    slot("bench", 1, GUINAIFEN), stage=stage, used=1, capacity=2, gold=0, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    deployed = board(slot("front", 0, CORE), slot("front", 1), slot("back", 0, CER), slot("bench", 0),
                     slot("bench", 1, GUINAIFEN), stage=stage, used=2, capacity=2, gold=0, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    for key in (("front", 0), ("front", 1), ("bench", 0)):
        world.war.slot_cache[key] = task.SlotIdentity(np.zeros((12, 12, 3), np.int16), "那刻夏", False)
    moves = []
    current = [team]

    def move(f, b, source, destination, **_):
        moves.append((source.unit.name, destination.zone))
        if len(moves) == 1:
            world.war.slot_cache.pop((source.zone, source.index), None)
            raise task.CurrencyWarsActionUnready(f"{source.unit.name}移动前待核对的卡位肖像已变化")
        current[0] = benched if source.unit.name == "桂乃芬" else deployed
        return f

    monkeypatch.setattr(world.war, "_settle_board", lambda f: f)
    monkeypatch.setattr(world.war, "_collect_preparation_rewards", lambda f: (f, True))
    monkeypatch.setattr(world.war, "_read_board", lambda f: (f, current[0]))
    monkeypatch.setattr(world.war, "_stable_preparation", lambda *_: frame)
    monkeypatch.setattr(world.war, "_move", move)
    monkeypatch.setattr(world.war, "_finish_preparation", lambda f, b: f)
    world.war.deployment_history.clear()
    drive(monkeypatch, world, frame)

    assert world.war._prepare(frame) is frame
    assert moves[:3] == [("桂乃芬", "bench"), ("桂乃芬", "bench"), ("刻律德菈", "back")]
    assert set(world.war.slot_cache) == {("front", 0), ("bench", 0)}
    assert world.war.deployment_replan_stage == stage


def test_level_up_replans_a_deferred_deployment(monkeypatch, world):
    """部署暂缓后买经验升到更高人口，备战席上的角色按新棋盘补上。"""
    stage = "1-1"
    frame = page(Page.BOARD, ("购买经验", 297, 862), ("出战", 1818, 750), stage=stage, gold=4, experience_cost=4,
                 capacity=(3, 3))
    upgraded = page(Page.BOARD, ("购买经验", 297, 862), ("出战", 1818, 750), stage=stage, gold=0,
                    experience_cost=4, capacity=(3, 4), experience=(0, 6))
    full = board(slot("front", 0, CORE), slot("front", 1), slot("back", 0, CER), slot("back", 1, EVERNIGHT),
                 slot("bench", 1, GUINAIFEN), stage=stage, used=3, capacity=3, level=3, gold=4, exp=(0, 4))
    room = replace(full, capacity=4, level=4, gold=0, exp=(0, 6))
    boards = {frame: full, upgraded: room}
    moves = []
    world.war.deferred_operations.add((stage, "部署"))
    monkeypatch.setattr(world.war, "_settle_board", lambda f: f)
    monkeypatch.setattr(world.war, "_collect_preparation_rewards", lambda f: (f, True))
    monkeypatch.setattr(world.war, "_read_board", lambda f: (f, boards[f]))
    monkeypatch.setattr(world.war, "_can_buy_exp", lambda b, price: b is full)
    monkeypatch.setattr(world.war, "_buy_exp", lambda f, b, price: upgraded)
    monkeypatch.setattr(world.war, "_move", lambda f, b, source, destination, **_: moves.append(
        (source.unit.name, destination.zone, destination.index)) or f)
    monkeypatch.setattr(world.war, "_finish_preparation", lambda f, b: f)
    drive(monkeypatch, world, frame)

    world.war._prepare(frame)
    assert moves and moves[0] == ("桂乃芬", "front", 1)
    assert (stage, "部署") not in world.war.deferred_operations


@pytest.mark.parametrize(("core_worn", "hp", "final_node", "expected", "reason"), (
    (2, 100, None, ["刻律德菈", "那刻夏"], "那刻夏未配满"),
    (3, 100, None, ["刻律德菈"], "留到最终节点或生命值低于 80 再配"),
    # 难度 89 开局生命值就是 80，掉到 80 以下才给其余角色配装。
    (3, 80, None, ["刻律德菈"], "留到最终节点或生命值低于 80 再配"),
    (3, 79, None, ["刻律德菈", "瓦尔特"], None),
    (3, 100, "2-5", ["刻律德菈", "瓦尔特"], None),
    # 那刻夏的推荐页可能整局配不上第三件，生命值偏低或到了最终节点就不再等她穿满。
    (2, 79, None, ["刻律德菈", "瓦尔特", "那刻夏"], None),
    (2, 100, "2-5", ["刻律德菈", "瓦尔特", "那刻夏"], None),
))
def test_anaxa_equipment_holds_other_units_until_the_final_node_or_low_hp(monkeypatch, world, core_worn, hp,
                                                                          final_node, expected, reason):
    """平时只给攻略的配装优先角色（那刻夏、昔涟、刻律德菈）配装，其余上阵角色留到最终节点或小队生命值低于 80 时再配：
    物品栏每变一次就要重开全队推荐页，多数一无所获。复现 2026-11-21 难度 89：那刻夏从 1-9 起停在两件，其余角色整局
    写「那刻夏未配满」，生命值从 1-5 起就低于 80，最终节点只剩 3 时物品栏还有十一件没用。"""
    stage = "2-5"
    core, support, other = slot("front", 0, CORE), slot("back", 0, CER), slot("front", 1, FILLER)
    team = board(core, support, other, stage=stage, used=3, capacity=3, hp=hp, final_node=final_node)
    frame = stock(page(Page.BOARD, stage=stage, capacity=(3, 3)), "轮滑鞋", "生命之花", worn={core.point: core_worn})
    frame.slot_occupied = lambda point: True
    opened = []
    menu = page(Page.EQUIPMENT, stage=stage)
    monkeypatch.setattr(world.war, "_open_equipment", lambda f, s: opened.append(s.unit.name) or menu)
    monkeypatch.setattr(world.war, "_return_from_equipment", lambda f: frame)
    drive(monkeypatch, world, frame)
    assert registry.load_strategy(registry.HIGH_ANAXA).EQUIPMENT_FOCUS == {"那刻夏", "昔涟", "刻律德菈"}
    assert scan_lineup_equipment(world, frame, team) is frame
    assert sorted(opened) == expected
    observed = replace(team, slots=(replace(core, unit=replace(CORE, equipment=core_worn)), support, other))
    assert world.war.autonomous_strategy.equipment_waiting(observed, other) == reason


def test_anaxa_equipment_moves_on_to_other_units_once_the_core_fills_up(monkeypatch, world):
    """小队生命值低于 80 时，同一遍配装里先配那刻夏，后面的角色接着配，不必等下一节点。"""
    stage = "2-5"
    core, other = slot("front", 0, CORE), slot("front", 1, FILLER)
    team = board(core, other, stage=stage, used=2, capacity=2, hp=79, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    before = stock(page(Page.BOARD, stage=stage, capacity=(2, 2)), "轮滑鞋", "生命之花", worn={core.point: 2})
    filled = stock(page(Page.BOARD, stage=stage, capacity=(2, 2)), "生命之花", worn={core.point: 3})
    opened = []
    menu = page(Page.EQUIPMENT, stage=stage)
    monkeypatch.setattr(world.war, "_open_equipment", lambda f, s: opened.append(s.unit.name) or menu)
    # 扫描中不提前消耗材料，等全队比较完才允许提交。
    monkeypatch.setattr(world.war, "_return_from_equipment", lambda f: before if len(opened) == 1 else filled)
    drive(monkeypatch, world, before)
    assert scan_lineup_equipment(world, before, team) is filled
    assert opened == ["那刻夏", "瓦尔特"]


def test_equipment_memo_compares_unrecognized_items_by_image(monkeypatch, world):
    """羁绊徽章等认不出名字的物品不影响记录：物品栏只少不多时不再打开推荐页，新增物品后才重新检查。"""
    stage = "2-5"
    core = slot("front", 0, CORE)
    team = board(core, stage=stage, used=1, capacity=1, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    menu = page(Page.EQUIPMENT, stage=stage)
    screens, opened = [], []
    monkeypatch.setattr(world.war, "_open_equipment", lambda f, s: opened.append(s.unit.name) or menu)
    state = drive(monkeypatch, world, menu, lambda s, _: setattr(s, "frame", screens[-1]))

    for items, expected in ((("追击星徽", "生命之花"), 1), (("追击星徽", "生命之花"), 1), (("生命之花",), 1),
                            (("生命之花", "连击星徽"), 2)):
        screens.append(stock(page(Page.BOARD, stage=stage, capacity=(1, 1)), *items))
        state.frame = screens[-1]
        world.war._equip_board(screens[-1], team)
        assert len(opened) == expected


def test_equipment_memo_logs_why_it_reopens_the_menu(monkeypatch, world):
    """记录没沿用时写明原因：卡面件数变化、扩列区域变化，或第几件物品对不上，便于从实机日志定位。"""
    stage = "2-4"
    core = slot("front", 0, CORE)
    team = board(core, stage=stage, used=1, capacity=1, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    menu = page(Page.EQUIPMENT, stage=stage)
    screens, opened = [], []
    monkeypatch.setattr(world.war, "_open_equipment", lambda f, s: opened.append(s.unit.name) or menu)
    state = drive(monkeypatch, world, menu, lambda s, _: setattr(s, "frame", screens[-1]))
    debug = Mock()
    monkeypatch.setattr(task.log, "debug", debug)

    def equip(*items, worn=0):
        frame = stock(page(Page.BOARD, stage=stage, capacity=(1, 1)), *items, worn={core.point: worn})
        screens.append(frame)
        state.frame = frame
        world.war._equip_board(frame, team)

    equip("生命之花", "追击星徽")
    equip("生命之花", "追击星徽")
    equip("生命之花", "追击星徽", worn=1)
    equip("生命之花", "追击星徽", "以太钻头", worn=1)
    equip("以太钻头", "连击星徽", worn=1)

    rechecks = [call.args[0] for call in debug.call_args_list if "配装记录未沿用" in call.args[0]]
    assert rechecks[:2] == [
        f"{stage}那刻夏的配装记录未沿用：卡面装备从 0 件变为 1 件，重新打开推荐页",
        f"{stage}那刻夏的配装记录未沿用：物品栏第 3 件没有对应（记录里的物品已对完；记录 2 件，现在 3 件），重新打开推荐页",
    ]
    assert len(rechecks) == 3 and re.fullmatch(
        rf"{stage}那刻夏的配装记录未沿用：物品栏第 2 件没有对应（最高相似度 -?0\.\d\d；记录 3 件，现在 2 件），重新打开推荐页",
        rechecks[2])
    assert len(opened) == 4


def test_equipment_memo_follows_items_that_move_out_of_the_expansion_column(monkeypatch, world):
    """复现 new4 1-6：超过六件时第七件排在左侧扩列。别人用掉一件后它挪进右列，没有新物品，不必重开推荐页；扩列真来了新物品才重开。"""
    stage = "1-6"
    core = slot("front", 0, CORE)
    team = board(core, stage=stage, used=1, capacity=1, lineup=registry.load_strategy(registry.HIGH_ANAXA).LINEUP)
    menu = page(Page.EQUIPMENT, stage=stage)
    screens, opened = [], []
    monkeypatch.setattr(world.war, "_open_equipment", lambda f, s: opened.append(s.unit.name) or menu)
    state = drive(monkeypatch, world, menu, lambda s, _: setattr(s, "frame", screens[-1]))
    debug = Mock()
    monkeypatch.setattr(task.log, "debug", debug)
    seven = ("轮滑鞋", "折叠小刀", "生命之花", "幸运星", "光能电池", "以太钻头", "追击星徽")

    for items, expected in ((seven, 1), (seven[1:], 1), ((*seven[1:], "量产型装甲"), 2)):
        screens.append(stock(page(Page.BOARD, stage=stage, capacity=(1, 1)), *items))
        state.frame = screens[-1]
        world.war._equip_board(screens[-1], team)
        assert len(opened) == expected

    assert screens[0].spare_inventory_items() == ((1766, 248),) and screens[1].spare_inventory_items() == ()
    rechecks = [call.args[0] for call in debug.call_args_list if "配装记录未沿用" in call.args[0]]
    assert len(rechecks) == 1 and "物品栏第 7 件没有对应" in rechecks[0]


def test_orb_blocked_by_a_full_bench_waits_for_a_free_slot_instead_of_another_sweep(monkeypatch, world):
    """复现 new4 2-5：装角色的晶矿在备战席满时开不了。挡下一次后先腾位，腾位这一步没空出格子时不再重扫，
    空出格子后再收它。"""
    stage, orb = "2-5", (1481, 297)

    def screen(orbs, *, bench_free=False, toast=False):
        extra = (("备战席已满，需要售卖备战区角色才可开启晶矿", 960, 300),) if toast else ()
        frame = page(Page.BOARD, *extra, stage=stage, gold=18, capacity=(9, 9))
        frame.reward_orbs = lambda: orbs
        frame.opening_orbs = frame.inventory_items = lambda: ()
        frame.bench_slots = lambda: tuple(model.Slot("bench", i, ui.BENCH_POINTS[i], not (bench_free and i == 8))
                                          for i in range(9))
        return frame

    full, toast, freed, done = screen((orb,)), screen((orb,), toast=True), screen((orb,), bench_free=True), screen(())
    shown = []

    def toast_fades(state):
        if state.frame is toast:
            if shown:
                state.frame = full
            shown.append(True)

    state = drive(monkeypatch, world, full, after_capture=toast_fades)

    def drag(*_, **__):
        shown.clear()
        state.frame = done if world.war.frame is freed else toast
        return True

    frees = []

    def free(frame, **_):
        frees.append(world.auto.drag_mouse.call_count)
        state.frame = freed if len(frees) >= 2 else full
        return world.war._observe()

    world.auto.drag_mouse.side_effect = drag
    monkeypatch.setattr(world.war, "_free_reward_slot", free)

    assert world.war._gather(full) is done
    assert world.auto.drag_mouse.call_count == 2
    assert frees == [1, 1]
    assert world.war.blocked_orbs[stage] == []


def test_orb_hit_that_drops_a_box_is_confirmed_without_waiting(monkeypatch, world):
    """复现 2026-11-21 第 11 局 1-9：这一下扫出武装箱，奖励区的晶矿还在，金币、物品和角色都没变，等满时限后
    本节点的晶矿记为暂缓。备战席新出现的「开启」也算收集回执，接着再扫，扫空后交回开箱。"""
    stage, orb = "1-9", (1315, 286)

    def screen(orbs, *boxes):
        frame = page(Page.BOARD, *(("开启", x, 952) for x in boxes), stage=stage, gold=16, capacity=(5, 5))
        frame.reward_orbs = lambda: orbs
        frame.opening_orbs = frame.inventory_items = lambda: ()
        return frame

    full, dropped, emptied = screen((orb,)), screen((orb,), 813), screen((), 813, 1063)
    state = drive(monkeypatch, world, full)

    def drag(*_, **__):
        state.frame = dropped if state.frame is full else emptied
        return True

    world.auto.drag_mouse.side_effect = drag
    assert world.war._gather(full) is emptied
    assert world.auto.drag_mouse.call_count == 2
    assert (stage, "晶矿") not in world.war.deferred_operations


def test_spare_inventory_column_is_read_with_the_same_item_frames():
    """物品超过六件时向左扩列。扩列物品与右列一样有贯穿整格的上下边框，空格只有底纹。"""
    def board_with(spare):
        image = CANVAS.copy()
        draw = ImageDraw.Draw(image)
        for x, y in (*((1844, 248 + 77 * row) for row in range(6)), *spare):
            draw.rectangle((x - 34, y - 35, x + 34, y + 35), fill=(150, 140, 190))
        return Frame(image, ())

    main = tuple((1844, 248 + 77 * row) for row in range(6))
    assert board_with(()).inventory_items() == main and board_with(()).spare_inventory_items() == ()
    crowded = board_with(((1766, 248), (1766, 325)))
    assert crowded.inventory_items() == main
    assert crowded.spare_inventory_items() == ((1766, 248), (1766, 325))


def test_shop_reads_a_price_whose_coin_icon_is_read_as_a_question_mark():
    x = 367 + 269 * 3
    frame = page(Page.SHOP, ("飞霄", x + 90, 306), ("?3", x + 225, 306), stage="3-1")
    assert [(offer.name, offer.cost, offer.column) for offer in frame.offers] == [("飞霄", 3, 3)]


@pytest.mark.parametrize(("labels", "expected"), (
    ((("昔涟", 90), ("h", 180), ("4", 225)), ("昔涟", 4)),
    ((("千冶·刃1", 90), ("4", 225)), ("千冶·刃", 4)),
    ((("飞霄Y3", 120),), ("飞霄", 3)),
    ((("刃1", 90), ("4", 225)), ("刃", 4)),
    ((("银狼LV.999", 90), ("3", 225)), ("银狼LV.999", 3)),
))
def test_shop_drops_a_coin_icon_read_as_a_letter_or_digit_after_the_name(labels, expected):
    """复现 2026-11-21 难度 89 第七轮 3-5：报价前的金币图标读成 h 粘在名字后，「昔涟h」对不上阵容，
    这个节点没买关键辅助昔涟，还把她刷掉了。之前几局也有「寒鸦1」「刻律德菈2」「昔涟1」。"""
    x = 367 + 269 * 2
    frame = page(Page.SHOP, *((text, x + dx, 306) for text, dx in labels), stage="3-5")
    assert [(offer.name, offer.cost) for offer in frame.offers] == [expected]


def test_shop_reads_the_zone_squares_at_the_top_right_of_each_card():
    """复现 2026-11-21 第 1 局 2-2：卡面右上角上下两枚方块，实心表示能上前台、后台。旧取样框压在方块右缘和下方的
    「试用」角标上，只能上前台的椒丘读成站位不明，按后台补位买下后随即卖掉；能上前后台的卡也只读出前台。"""
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    cards = (("飞霄", 3, True, False, True), ("赛飞儿", 3, False, True, True), ("景元", 1, True, True, False),
             ("黑天鹅", 1, True, False, False), ("火花", 1, True, True, False))
    entries = []
    for index, (name, cost, front, back, trial) in enumerate(cards):
        x = 367 + 269 * index
        for filled, top in ((front, 76), (back, 94)):
            square = (x + 209, top, x + 222, top + 13)
            if filled:
                draw.rectangle(square, fill=(242, 242, 242))
            else:
                draw.rectangle(square, fill=(18, 18, 22), outline=(168, 168, 168), width=2)
        if trial:
            # 「试用」角标：红底白字，在两枚方块下方。
            draw.rectangle((x + 195, 117, x + 240, 140), fill=(214, 48, 52))
            for left in (x + 200, x + 218):
                draw.rectangle((left, 121, left + 14, 135), outline=(255, 255, 255), width=2)
        entries += [(name, x + 90, 306), (f"?{cost}", x + 225, 306)]
    frame = Frame(image, labels(*entries))
    assert [(offer.name, offer.front, offer.back) for offer in frame.offers] == [
        ("飞霄", True, False), ("赛飞儿", False, True), ("景元", True, True), ("黑天鹅", True, False),
        ("火花", True, True)]


def test_auto_opened_shop_is_remembered_before_closing(monkeypatch, world):
    """奖励节点自动展开的商店先记下稳定的商品，备战时按当前阵容复算，不需要购买就不再打开。"""
    stage = "2-5"
    shop = unwanted_shop(stage, gold=10)
    closed = page(Page.BOARD, stage=stage)
    monkeypatch.setattr(world.war, "_settle_shop", lambda f: f)
    monkeypatch.setattr(world.war, "_close_shop", lambda f: closed)
    drive(monkeypatch, world, shop)

    assert world.war._play_step(shop) is closed
    assert world.war.shop_catalog.stage == stage and [o.name for o in world.war.shop_catalog.offers] == ["罗刹", "桂乃芬"]
    assert not world.war._shop_needs_visit(preparation_board(stage, 10), 0, 4)


@pytest.mark.parametrize(("entry", "fault"), (
    ("single", "none"), ("loop", "none"), ("takeover", "none"), ("daily", "none"),
    ("takeover", "step_failure"), ("loop", "step_failure"), ("takeover", "budget"), ("takeover", "stopped"),
))
def test_anaxa_swap_survives_a_lifted_card_through_the_task_entry(monkeypatch, world, entry, fault):
    """复现 1-1：最后一张详情关闭时前台卡面变亮（指针停留等）。读盘按肖像认出同一张卡，换人计划照常执行，不清空姓名重读、不暂缓部署。"""
    stage, fight, settlement = "1-1", (1818, 750), (960, 899)
    start = ((("front", 0), "那刻夏"), (("front", 1), "桂乃芬"), (("back", 1), "长夜月"), (("bench", 0), "刻律德菈"))
    clean = swap_screen(start)
    lifted = swap_screen((*start[:1], (("front", 1), "桂乃芬", 30), *start[2:]))
    benched = swap_screen(((("front", 0), "那刻夏"), (("back", 1), "长夜月"), (("bench", 0), "刻律德菈"),
                           (("bench", 1), "桂乃芬")), capacity=(2, 3))
    # 攻略要求刻律德菈前期站前台：换下桂乃芬后她补前台空位。
    deployed = swap_screen(((("front", 0), "那刻夏"), (("front", 2), "刻律德菈"), (("back", 1), "长夜月"),
                            (("bench", 1), "桂乃芬")))
    details = {SWAP_SEEDS[name]: employee(name, role, stage)
               for name, role in (("那刻夏", "前台"), ("桂乃芬", "前后台"), ("长夜月", "前后台"), ("刻律德菈", "后台"))}
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", *settlement))
    lobby, modes = home(), mode(("进入超频博弈", 1638, 960))
    rank_page = page(Page.RANK, ("开始对局", 1680, 965), rank_mode="overclock", enemy_rank=1, lowest_rank=True)
    routes = {(lobby, (1600, 972)): modes, (modes, (1638, 960)): rank_page, (rank_page, (1680, 965)): clean,
              (won, settlement): lobby}
    world.cfg.currencywars_type = "overclock"
    world.cfg.currencywars_rank_difficulty = "lowest"
    world.cfg.currencywars_strategy = registry.HIGH_ANAXA
    reads, fights, failures = [], [], []
    boards = [clean]

    def seat(frame, point):
        return next((SWAP_SEEDS[name] for (zone, index), name, *_ in start if slot(zone, index).point == point), None)

    def click(state, point):
        current = state.frame
        if current.page == Page.BOARD and point == fight:
            fights.append(current.stage)
            state.frame = won
        elif current.page == Page.BOARD and current in (clean, lifted) and (seed := seat(current, point)):
            reads.append(point)
            state.frame = details[seed]
        elif current.page == Page.DETAIL:
            if len(reads) == 4 and boards[-1] is clean:
                # 关闭最后一张详情时前台卡面变亮。
                boards.append(lifted)
                if fault == "budget":
                    world.now[0] = world.war.deadline
                elif fault == "stopped":
                    task.pause_ctl.checkpoint.side_effect = RunStopRequested
            state.frame = boards[-1]
        else:
            state.frame = routes[current, point]

    def drag(*_, **__):
        boards.append(benched if boards[-1] is lifted else deployed)
        state.frame = boards[-1]
        return True

    play_step = world.war._play_step

    def flaky_step(frame):
        if fault == "step_failure" and frame.page == Page.BOARD and not failures:
            failures.append(frame.page)
            raise task.CurrencyWarsActionUnready("备战页暂未确认")
        return play_step(frame)

    state = drive(monkeypatch, world, clean if entry == "takeover" else lobby, click)
    world.auto.drag_mouse.side_effect = drag
    warnings = Mock()
    monkeypatch.setattr(task.log, "warning", warnings)
    monkeypatch.setattr(world.war, "_gather", lambda f: f)
    monkeypatch.setattr(world.war, "_play_step", flaky_step)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000 if world.war.result else 15000, 18000), False))
    first_reads = [slot("front", 0).point, slot("front", 1).point, slot("back", 1).point, slot("bench", 0).point]

    if fault in ("budget", "stopped"):
        with pytest.raises(task.CurrencyWarsBudgetExceeded if fault == "budget" else RunStopRequested):
            world.war.start(resume=True)
        assert reads == first_reads and world.auto.drag_mouse.call_count == 0 and not fights
        return
    if entry == "daily":
        from tasks.daily import daily

        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        assert daily.Daily._run_currency_wars()
    else:
        assert world.war.start(resume=entry == "takeover", loop=entry == "loop")
    assert reads == first_reads
    assert world.auto.drag_mouse.call_count == 2 and boards[-1] is deployed
    # 节点开始备战前移开一次指针，两次拖动后各移开一次。
    assert world.auto.park_mouse.call_count == 3
    assert fights == [stage] and failures == ([Page.BOARD] if fault == "step_failure" else [])
    assert not any("部署暂缓" in str(call.args[0]) for call in warnings.call_args_list)
    assert state.frame is lobby and world.war.result is True


def draw_card_items(image, point, count, *, badge=False):
    """按实机布局在卡片下方画装备图标：每件约 38 像素宽、带金框，按件数居中，整组随透视偏移。"""
    x, y = point
    center = x + (x - 960) * 0.04
    draw = ImageDraw.Draw(image)
    for k in range(count):
        left = round(center + (k - (count - 1) / 2) * 41.5 - 19)
        draw.rectangle((left, y + 60, left + 37, y + 95), fill=(150, 40, 60), outline=(232, 186, 70), width=2)
    if badge and count:
        # 「0」角标压住第一件的左下角和一段底边。
        left = round(center - (count - 1) / 2 * 41.5 - 19)
        draw.rectangle((left - 2, y + 80, left + 14, y + 99), fill=(20, 20, 30))
    return image


@pytest.mark.parametrize("badge", (False, True))
@pytest.mark.parametrize("count", (0, 1, 2, 3))
@pytest.mark.parametrize("point", ((745, 405), (605, 667), (1386, 667), (1065, 912)))
def test_card_equipment_counts_centered_icons_by_their_gold_frames(point, count, badge):
    """实机上 2 件被读成 3 件、1 件被读成 2 件。图标按件数居中，按卡片正下方金框的总宽度计数。"""
    x, y = point
    image = CANVAS.copy()
    # 金色卡框的底边不算装备；相邻卡位穿满三件也不能算到这张卡上。
    ImageDraw.Draw(image).rectangle((x - 60, y + 60, x + 60, y + 63), fill=(232, 186, 70))
    draw_card_items(image, (x + 142, y), 3)
    draw_card_items(image, point, count, badge=badge)
    assert Frame(image, ()).card_equipment(model.Slot("back", 0, point, True)) == count


def draw_role_squares(image, point, front, back):
    """按 2026-11-22 实机画面在卡面右上角画两个站位方块，上前台、下后台，整组随透视向画面中间偏。推荐的站位是实心方块：
    卡站在推荐区时白色，站到另一区时红色；不推荐的站位是空心框。"""
    x, y = point
    left = x + 38 - round((x - 888) * 0.015)
    tops = (y - 58, y - 47) if y == ui.BACK_Y else (y - 55, y - 43)
    draw = ImageDraw.Draw(image)
    draw.rectangle((left - 8, y - 62, left + 18, y - 26), fill=(7, 7, 7))
    for top, style in zip(tops, (front, back)):
        box = (left, top, left + 10, top + 8)
        if style == "hollow":
            draw.rectangle(box, outline=(96, 96, 96))
        else:
            draw.rectangle(box, fill={"white": (236, 236, 236), "red": (255, 98, 98)}[style])
    return image


@pytest.mark.parametrize(("point", "front", "back", "expected"), (
    # 刻律德菈站在前台第 4 格：推荐的后台方块变红，前台是空心框。
    ((1173, ui.FRONT_Y), "hollow", "red", (False, True)),
    # 只能站前台的角色放在后台：推荐的前台方块变红。
    ((747, ui.BACK_Y), "red", "hollow", (True, False)),
    # 站在推荐区的卡照旧是白色实心方块。
    ((888, ui.FRONT_Y), "white", "hollow", (True, False)),
    ((889, ui.BACK_Y), "white", "white", (True, True)),
))
def test_card_role_reads_the_red_square_of_a_card_outside_its_recommended_zone(point, front, back, expected):
    """复现 2026-11-22 难度 89 的 2-4～2-6：站在前台的刻律德菈卡面上，推荐后台的方块是红色的。原来只认白色方块，把她读成
    前后台都不能站：退不回后台，也不能给买到的昔涟让位，昔涟一直坐在备战席。"""
    image = draw_role_squares(CANVAS.copy(), point, front, back)
    zone = "back" if point[1] == ui.BACK_Y else "front"
    assert Frame(image, ()).card_role(model.Slot(zone, 0, point, True)) == expected


@pytest.mark.parametrize("outcome", ("topped_up", "late_receipt", "lost_again"))
def test_lost_experience_press_is_topped_up_once_in_the_same_node(monkeypatch, world, outcome):
    """实机 1-6：按 F 6 次只到账 5 次，没扣费的那次在本节点按现场经验补买一次；迟到的回执或再次漏按仍暂缓。"""
    stage = "1-6"
    units = (slot("front", 0, CORE),)
    controls = (("出战", 1818, 751), ("购买经验", 296, 866))
    initial = page(Page.BOARD, *controls, stage=stage, capacity=(1, 1), gold=36, level=6,
                   experience=(14, 36), experience_cost=4)
    partial = page(Page.BOARD, *controls, stage=stage, capacity=(1, 1), gold=16, level=6,
                   experience=(34, 36), experience_cost=4)
    leveled = page(Page.BOARD, *controls, stage=stage, capacity=(1, 2), gold=12, level=7,
                   experience=(2, 48), experience_cost=4)
    for frame in (initial, partial, leveled):
        monkeypatch.setattr(frame, "slots", lambda: units)
    entered = battle(True)
    late_at = None

    def capture(state):
        if state.frame is partial and late_at is not None and world.now[0] >= late_at:
            state.frame = leveled

    state = drive(monkeypatch, world, initial, lambda s, _: setattr(s, "frame", entered), capture)
    monkeypatch.setattr(world.war, "_read_board", lambda f: (f, board(
        *units, stage=stage, used=f.capacity[0], capacity=f.capacity[1], gold=f.gold, level=f.level, exp=f.experience,
    )))
    monkeypatch.setattr(world.war, "_can_buy_exp", lambda b, _: b.level == 6)

    def press(key):
        nonlocal late_at
        state.keys.append((state.frame.page, key))
        if len(state.keys) == 5:
            state.frame = partial
        elif len(state.keys) == 6 and outcome == "late_receipt":
            # 漏掉的那次在收回执后才生效：额外等待期间画面变化，不补买。
            late_at = world.now[0] + 1.2
        elif len(state.keys) == 7 and outcome == "topped_up":
            state.frame = leveled
        return True

    world.auto.press_key.side_effect = press
    assert world.war._prepare(initial) is entered
    assert state.keys == [(Page.BOARD, "f")] * (6 if outcome == "late_receipt" else 7)
    assert state.clicks == [(Page.BOARD, (1818, 751))]
    assert ((stage, "经验") in world.war.deferred_operations) is (outcome != "topped_up")


@pytest.mark.parametrize(("labels", "stored"), (
    ((("星", 90), ("?3", 225)), True),
    # 单字角色「刃」不是开拓者，没读成商品时照常重开核对。
    ((("刃", 90), ("?3", 225)), False),
    ((("3", 225),), False),
))
def test_shop_record_treats_a_single_character_name_as_the_player_trailblazer(world, labels, stored):
    """开拓者显示玩家自定的名字（这个账号是「星」）。单字名除「刃」外按开拓者处理，商店照常记录；只读到价格的栏仍要重开核对。"""
    stage = "2-5"
    x = 367 + 269 * 3
    shop = unwanted_shop(stage, gold=18, empty=(2, 4))
    shop.labels = shop.labels + tuple(Label(text, (x + offset, 306)) for text, offset in labels)
    world.war._remember_catalog(shop, stage, shop.offers, 0)
    assert (world.war.shop_catalog is not None) is stored


def test_single_character_blade_is_read_as_a_character():
    """「刃」是单字名的角色：商店按商品读出，详情页读出姓名；其他单字名仍是玩家自定的开拓者名，读不出。"""
    x = 367 + 269 * 2
    shop = page(Page.SHOP, ("刃", x + 90, 306), ("?4", x + 225, 306), stage="2-5")
    assert [(offer.name, offer.cost, offer.column) for offer in shop.offers] == [("刃", 4, 2)]
    assert page(Page.DETAIL, ("刃", 1610, 228), ("前后台", 1575, 279)).employee_name() == "刃"
    assert page(Page.DETAIL, ("星", 1610, 228), ("前后台", 1575, 279)).employee_name() is None
    assert page(Page.DETAIL, ("千冶·刃", 1610, 228), ("后台", 1575, 279)).employee_name() == "千冶·刃"


def test_sold_reserve_forgets_the_slot_name(monkeypatch, world):
    """出售后腾出的备战位可能马上放进新卡，旧姓名不再沿用。"""
    tile = slot("bench", 1, FILLER)
    stage = "2-5"
    before = page(Page.BOARD, stage=stage, gold=10)
    detail = page(Page.DETAIL, ("出售", 1770, 917), stage=stage)
    after = page(Page.BOARD, stage=stage, gold=11)
    monkeypatch.setattr(before, "slot_occupied", lambda point: point == tile.point)
    for key, name in ((("bench", 1), "瓦尔特"), (("bench", 0), "那刻夏")):
        world.war.slot_cache[key] = task.SlotIdentity(np.zeros((12, 12, 3), np.int16), name, False)
    drive(monkeypatch, world, before, lambda s, p: setattr(s, "frame", detail if p == tile.point else after))
    assert world.war._sell_reserve(before, tile) == (after, True)
    assert set(world.war.slot_cache) == {("bench", 0)}


@pytest.mark.parametrize(("item", "ingredients", "inventory"), (
    ("高周波电锯", (), ("高周波电锯",)),
    ("冷笑话引擎", (), ("冷笑话引擎",)),
    ("战场进化手册", (), ("战场进化手册",)),
    ("高周波电锯", ("幸运星", "折叠小刀"), ("幸运星", "折叠小刀")),
))
def test_a820_equipment_uses_available_backup_damage_in_final_battle(item, ingredients, inventory):
    from tasks.weekly.currency_wars_driver import Equipment, EquipmentOption
    from tasks.weekly.currency_wars_strategies._equipment import equipment_order

    carry = slot("front", 0, CORE)
    current = board(carry, stage="3-7", final_node="3-7", used=1, capacity=1,
                    lineup=registry.load_strategy(registry.A820_ANAXA).LINEUP)
    option = EquipmentOption(carry, Equipment(item, ingredients), ())

    assert equipment_order(current, (option,), inventory=inventory) == (option,)


def test_a820_equipment_uses_combo_emblem_to_complete_four_combo():
    from tasks.weekly.currency_wars_driver import Equipment, EquipmentOption
    from tasks.weekly.currency_wars_strategies._equipment import equipment_order

    support = slot("front", 1, model.Unit("花火", True, True, 2, equipment=0))
    current = board(slot("front", 0, CORE), support, slot("back", 0, CER), slot("back", 1, BAILU),
                    stage="3-7", final_node="3-7", used=4, capacity=4,
                    lineup=registry.load_strategy(registry.A820_ANAXA).LINEUP)
    option = EquipmentOption(support, Equipment("连击星徽"), ())

    assert equipment_order(current, (option,), inventory=("连击星徽",)) == (option,)


def test_a820_equipment_still_caps_guide_items_and_reserves_core_materials():
    from tasks.weekly.currency_wars_driver import Equipment, EquipmentOption
    from tasks.weekly.currency_wars_strategies._equipment import equipment_order

    carry = slot("front", 0, replace(CORE, equipment=2))
    current = board(carry, stage="3-7", final_node="3-7", used=1, capacity=1,
                    lineup=registry.load_strategy(registry.A820_ANAXA).LINEUP)
    duplicate = EquipmentOption(carry, Equipment("火力风暴潮"), ("火力风暴潮", "反螺旋舞步"))
    assert equipment_order(current, (duplicate,), inventory=("火力风暴潮",)) == ()

    current = replace(current, stage="2-1")
    backup = EquipmentOption(carry, Equipment("高周波电锯", ("幸运星", "折叠小刀")), ())
    assert equipment_order(current, (backup,), inventory=("幸运星", "折叠小刀")) == ()


def a820_full_front_board(**properties):
    return board(slot("front", 0, CORE),
                 slot("front", 1, model.Unit("花火", True, True, 2, equipment=0)),
                 slot("front", 2, model.Unit("星期日", True, True, 2, equipment=0)),
                 slot("front", 3, model.Unit("知更鸟", True, False, 2, equipment=0)),
                 slot("back", 0, BAILU), slot("back", 1), slot("bench", 0, CER), slot("bench", 1),
                 **(dict(stage="1-6", gold=100, used=5, capacity=5, level=5, exp=(0, 4),
                         lineup=registry.load_strategy(registry.A820_ANAXA).LINEUP, final_node="3-7") | properties))


@pytest.mark.parametrize("world", [registry.A820_ANAXA], indirect=True)
@pytest.mark.parametrize("stage", ("1-4", "1-6", "1-9"))
@pytest.mark.parametrize("experience", ((0, 4), None))
def test_a820_expansion_checks_seating_after_the_population_increases(world, stage, experience):
    current = a820_full_front_board(stage=stage, exp=experience)
    world.war.lineup = current.lineup

    assert world.war._can_buy_exp(current, 4)
    world.war.configured_strategy = registry.A820_ANAXA
    world.war._set_strategy_for_mode("normal", confirmed=True)
    policy = world.war.autonomous_strategy
    full = replace(current, slots=current.slots[:-1])
    state = model.OverflowSnapshot(full.stage, full, experience_cost=4)
    assert policy.decide_overflow(state) == model.OverflowBuyExpAction(
        1, experience is None, quoted_price=4, budget=4, max_gain=8)
    assert not isinstance(policy.decide_overflow(replace(state, optional=True)), model.OverflowBuyExpAction)
    expanded = replace(current, capacity=6, level=6)
    assert any(source.unit.name == "刻律德菈" and target.zone == "back"
               for source, target in formation.deployment(expanded))


@pytest.mark.parametrize("world", [registry.A820_ANAXA], indirect=True)
@pytest.mark.parametrize("condition", ("opening", "coins", "max-level", "locked", "duplicate", "blocked"))
@pytest.mark.parametrize("experience", ((0, 4), None))
def test_a820_expansion_keeps_resource_and_deployment_guards(world, condition, experience):
    current = a820_full_front_board(exp=experience)
    if condition == "opening":
        current = replace(current, stage="1-3")
    elif condition == "coins":
        current = replace(current, gold=3)
    elif condition == "max-level":
        current = replace(current, level=10)
    else:
        tiles = list(current.slots)
        if condition == "locked":
            tiles[6] = replace(tiles[6], blocked=True)
        elif condition == "duplicate":
            tiles[6] = replace(tiles[6], unit=BAILU)
        else:
            tiles[5] = replace(tiles[5], blocked=True)
        current = replace(current, slots=tuple(tiles))
    world.war.lineup = current.lineup

    assert not world.war._can_buy_exp(current, 4)


@pytest.mark.parametrize("world", [registry.A820_ANAXA], indirect=True)
@pytest.mark.parametrize("entry", ({}, {"weekly": True}, {"loop": True}))
@pytest.mark.parametrize("configured_mode", ("normal", "overclock"))
@pytest.mark.parametrize("saved_mode", (None, "normal", "overclock"))
def test_a820_strategy_follows_the_new_or_saved_match_mode(monkeypatch, world, entry, configured_mode, saved_mode):
    world.cfg.currencywars_strategy = registry.A820_ANAXA
    world.cfg.currencywars_type = configured_mode
    world.cfg.currencywars_unfinished_match = "resume"
    world.cfg.set_value = Mock()
    actual_mode = saved_mode or configured_mode
    expected_strategy = registry.A820_ANAXA if actual_mode == "normal" else registry.HIGH_ANAXA
    lobby = home()
    menu = (mode(("继续进度", 1692, 961), ("结束并结算", 1397, 961),
                 (ui.MODE_NAMES[saved_mode], 670, 155)) if saved_mode else
            mode(("进入" + ui.MODE_NAMES[configured_mode], 1692, 961)))
    ranks = page(Page.RANK, (ui.MODE_NAMES[configured_mode], 154, 884), ("开始对局", 1680, 965), enemy_rank=1)
    ready = page(Page.BOARD, stage="2-1", capacity=(5, 5))
    played = []
    routes = {(lobby, (1600, 972)): menu, (menu, (1692, 961)): ready if saved_mode else ranks,
              (ranks, (1680, 965)): ready}
    state = drive(monkeypatch, world, lobby,
                  lambda s, p: setattr(s, "frame", routes.get((s.frame, p), s.frame)))

    def play(frame, *, resume_current=False):
        assert frame is ready and world.war.mode == actual_mode
        assert world.war.lineup == registry.load_strategy(expected_strategy).LINEUP
        assert world.war.equipment_focus == getattr(registry.load_strategy(expected_strategy), "EQUIPMENT_FOCUS", None)
        assert not world.war.anonymous_slots
        captured = Frame(CANVAS, (), options=world.war.frame_options)
        world.auto.screenshot, world.auto.ocr_result = CANVAS, ()
        monkeypatch.setattr(ui.Frame, "from_ocr", Mock(return_value=captured))
        assert world.war._capture().options == world.war.frame_options
        assert bool(world.war.frame_options.local_shop_names) is (expected_strategy == registry.A820_ANAXA)
        played.append(actual_mode)
        world.war.result = True
        state.frame = lobby
        return lobby

    monkeypatch.setattr(world.war, "_play", play)
    monkeypatch.setattr(world.war, "_check_weekly_reward",
                        lambda f: (f, (100 if played else 0, 100), False))
    assert world.war.start(**entry)
    assert played == [actual_mode]
    assert state.clicks == ([(Page.HOME, (1600, 972)), (Page.MODES, (1692, 961))]
                            + ([] if saved_mode else [(Page.RANK, (1680, 965))]))
    assert not state.keys
    assert world.war._loop_matches == int(entry.get("loop", False))
    world.cfg.set_value.assert_not_called()
    assert world.cfg.currencywars_strategy == registry.A820_ANAXA


@pytest.mark.parametrize("world", [registry.A820_ANAXA], indirect=True)
def test_a820_weekly_run_restores_a820_after_finishing_an_overclock_save(monkeypatch, world):
    world.cfg.currencywars_strategy = registry.A820_ANAXA
    world.cfg.currencywars_unfinished_match = "resume"
    lobby = home()
    saved = mode(("继续进度", 1692, 961), ("结束并结算", 1397, 961), ("超频博弈", 670, 155))
    fresh = mode(("进入标准博弈", 1692, 961))
    ranks = page(Page.RANK, ("标准博弈", 154, 884), ("开始对局", 1680, 965), enemy_rank=1)
    ready = page(Page.BOARD, stage="1-1", capacity=(0, 3))
    played = []
    policies = []

    def click(state, point):
        routes = {(lobby, (1600, 972)): fresh if played else saved,
                  (saved, (1692, 961)): ready, (fresh, (1692, 961)): ranks, (ranks, (1680, 965)): ready}
        state.frame = routes.get((state.frame, point), state.frame)

    state = drive(monkeypatch, world, lobby, click)

    def play(frame, *, resume_current=False):
        expected_mode, expected_strategy = (("normal", registry.A820_ANAXA) if played else
                                            ("overclock", registry.HIGH_ANAXA))
        assert frame is ready and world.war.mode == expected_mode
        assert world.war.lineup == registry.load_strategy(expected_strategy).LINEUP
        binding = world.war.binding
        assert binding.requested_mode == "normal" and binding.confirmed and binding.actual_mode == expected_mode
        if not played:
            policies.append(world.war.autonomous_strategy)
            policies[0].space_checks["1-1"] = 1
        else:
            assert not policies[0].space_checks and not world.war.autonomous_strategy.interest_banks
        played.append(expected_mode)
        world.war.result = True
        state.frame = lobby
        return lobby

    monkeypatch.setattr(world.war, "_play", play)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (50 * len(played), 100), False))
    assert world.war.start(weekly=True)
    assert played == ["overclock", "normal"]
    assert state.clicks == [(Page.HOME, (1600, 972)), (Page.MODES, (1692, 961)),
                            (Page.HOME, (1600, 972)), (Page.MODES, (1692, 961)), (Page.RANK, (1680, 965))]


@pytest.mark.parametrize("world", [registry.A820_ANAXA], indirect=True)
@pytest.mark.parametrize("requested, actual", [("normal", "overclock"), ("overclock", "normal")])
def test_a820_live_takeover_checks_the_save_mode_before_using_the_strategy(monkeypatch, world, requested, actual):
    world.cfg.currencywars_type = requested
    world.cfg.currencywars_strategy = registry.A820_ANAXA
    current = page(Page.BOARD, stage="1-6", capacity=(5, 5))
    prompt = active_match_exit_dialog()
    saved = mode(("继续进度", 1692, 961), ("结束并结算", 1397, 961), (ui.MODE_NAMES[actual], 670, 155))
    ready = page(Page.BOARD, stage="1-6", capacity=(5, 5))
    lobby = home()
    routes = {(prompt, (1188, 744)): saved, (saved, (1692, 961)): ready}
    state = drive(monkeypatch, world, current,
                  lambda s, p: setattr(s, "frame", routes.get((s.frame, p), s.frame)))

    def press(key):
        assert key == "esc"
        state.keys.append((state.frame.page, key))
        state.frame = prompt
        return True

    def play(frame, *, resume_current=False):
        assert frame is ready and world.war.mode == actual
        assert world.war.binding.requested_mode == requested and world.war.binding.actual_mode == actual
        assert world.war.binding.confirmed and world.war.autonomous_strategy.lineup is world.war.lineup
        module = registry.load_strategy(registry.A820_ANAXA)
        assert world.war.lineup is (module.LINEUP if actual == "normal" else module.OVERCLOCK_LINEUP)
        world.war.result = True
        return lobby

    world.auto.press_key.side_effect = press
    monkeypatch.setattr(world.war, "_play", play)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (100, 100), False))
    assert world.war.start(resume=True)
    assert state.keys == [(Page.BOARD, "esc")]
    assert state.clicks == [(Page.END_MATCH_CONFIRM, (1188, 744)), (Page.MODES, (1692, 961))]


@pytest.mark.parametrize("world", ["configured_strategy"], indirect=True)
@pytest.mark.parametrize("configured_strategy", (registry.HIGH_ANAXA, registry.A820_ANAXA))
@pytest.mark.parametrize("entry", ("single", "loop", "takeover", "full_run"))
@pytest.mark.parametrize("fault", ("screenshot", "ocr", "page", "mode_read", "late", "deadline", "stop", "unavailable"))
def test_a820_overclock_fallback_keeps_existing_recovery_and_input_limits(
        monkeypatch, world, configured_strategy, entry, fault):
    world.cfg.currencywars_strategy = configured_strategy
    world.cfg.currencywars_type = "overclock"
    world.cfg.currencywars_time_limit = 1
    lobby = home()
    menu = mode(("进入超频博弈", 1692, 961))
    saved = mode(("继续进度", 1692, 961), ("超频博弈", 670, 155))
    ranks = page(Page.RANK, ("超频博弈", 154, 884), ("开始对局", 1680, 965), enemy_rank=1)
    ready = page(Page.BOARD, stage="2-1", capacity=(5, 5))
    state = SimpleNamespace(frame=saved if entry == "takeover" else lobby, clicks=[], pending=None)
    routes = {(lobby, (1600, 972)): menu, (menu, (1692, 961)): ranks,
              (ranks, (1680, 965)): ready, (saved, (1692, 961)): ready}
    screenshots = parses = mode_reads = 0
    played = []

    def checkpoint():
        if state.clicks and fault == "stop":
            raise RunStopRequested()
        if state.clicks and fault == "deadline":
            world.now[0] = 60

    def screenshot():
        nonlocal screenshots
        screenshots += 1
        if fault == "unavailable" or fault == "screenshot" and screenshots == 1:
            return False
        return True

    def parse(*_, **options):
        nonlocal parses, mode_reads
        parses += 1
        if fault == "page" and parses == 1:
            raise RuntimeError("页面解析短暂失败")
        if state.pending is not None:
            if world.now[0] < state.pending:
                return page(Page.UNKNOWN)
            state.frame, state.pending = ready, None
        if fault == "mode_read" and state.frame in (ranks, saved):
            mode_reads += 1
            if mode_reads == 1:
                return (page(Page.RANK, ("开始对局", 1680, 965), rank_mode=None, enemy_rank=1)
                        if state.frame is ranks else
                        page(Page.MODES, ("继续进度", 1692, 961), unfinished_match=True, menu_mode=None))
        return state.frame

    def click(point, **_):
        state.clicks.append((state.frame.page, point))
        target = routes[state.frame, point]
        if fault == "late" and target is ready:
            state.pending = world.now[0] + 2
            state.frame = page(Page.UNKNOWN)
        else:
            state.frame = target
        return True

    def play(frame, *, resume_current=False):
        assert frame is ready and world.war.lineup == registry.load_strategy(registry.HIGH_ANAXA).LINEUP
        assert world.war.equipment_focus == registry.load_strategy(registry.HIGH_ANAXA).EQUIPMENT_FOCUS
        played.append(True)
        world.war.result, state.frame = True, lobby
        return lobby

    task.pause_ctl.checkpoint.side_effect = checkpoint
    world.auto.screenshot, world.auto.ocr_result = CANVAS, ()
    world.auto.take_screenshot.side_effect = screenshot
    if fault == "ocr":
        world.auto.perform_ocr.side_effect = [RuntimeError("OCR 短暂失败"), *([None] * 100)]
    world.auto.click_element_with_pos.side_effect = click
    monkeypatch.setattr(ui.Frame, "from_ocr", parse)
    monkeypatch.setattr(world.war, "_play", play)
    monkeypatch.setattr(world.war, "_check_weekly_reward", lambda f: (f, (100 if played else 0, 100), False))
    if entry == "full_run":
        from tasks.daily import daily
        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        run = daily.Daily._run_currency_wars
    else:
        run = lambda: world.war.start(loop=entry == "loop", resume=entry == "takeover")

    errors = {"deadline": task.CurrencyWarsBudgetExceeded, "stop": RunStopRequested,
              "unavailable": task.CurrencyWarsUnavailable}
    if fault in errors:
        with pytest.raises(errors[fault]):
            run()
        assert not played and world.war.result is None
        assert state.clicks == ([] if fault == "unavailable" else
                                [(Page.MODES, (1692, 961))] if entry == "takeover" else
                                [(Page.HOME, (1600, 972))])
        assert screenshots <= task.MAX_CAPTURE_ATTEMPTS + 1
    else:
        assert run() and played == [True]
        assert state.clicks == ([(Page.MODES, (1692, 961))] if entry == "takeover" else
                                [(Page.HOME, (1600, 972)), (Page.MODES, (1692, 961)), (Page.RANK, (1680, 965))])
        assert world.now[0] < 60
    assert world.war.deadline is None
    world.auto.press_key.assert_not_called()
    world.auto.drag_mouse.assert_not_called()


@pytest.mark.parametrize("world", [registry.A820_ANAXA], indirect=True)
@pytest.mark.parametrize("action", ("resume", "restart"))
@pytest.mark.parametrize("requested", ["normal", "overclock"])
def test_a820_unknown_saved_mode_never_resumes_or_settles(monkeypatch, world, action, requested):
    world.cfg.currencywars_type = requested
    world.cfg.currencywars_strategy = registry.A820_ANAXA
    world.cfg.currencywars_unfinished_match = action
    unknown = page(Page.MODES, ("继续进度", 1692, 961), ("结束并结算", 1397, 961),
                   unfinished_match=True, menu_mode=None)
    state = drive(monkeypatch, world, unknown)
    play = Mock()
    monkeypatch.setattr(world.war, "_play", play)

    with pytest.raises(task.CurrencyWarsUnavailable, match="未确认未完成对局的博弈模式"):
        world.war.start()
    assert not state.clicks and not state.keys
    play.assert_not_called()


def recovered_supply_frame(centers, selected=(), *, read_count=True, read_borders=True, displayed_count=None,
                           options=None):
    image = CANVAS.copy()
    draw = ImageDraw.Draw(image)
    for x in centers:
        draw.rectangle((x - 135, 293, x + 135, 595), fill=(16, 16, 20))
    if read_borders:
        for x in selected:
            draw.line((x - 129, 778, x + 129, 778), fill="white", width=3)
    entries = (("补给阶段", 961, 162), ("2-1", 470, 76))
    if read_count:
        count = len(selected) if displayed_count is None else displayed_count
        entries += ((f"已选择{count}/1", 1683, 924),)
    return Frame(image, labels(*entries), options=options)


@pytest.mark.parametrize("centers", (ui.SUPPLY_CENTERS, ui.SUPPLY_FOUR_CENTERS))
def test_supply_takeover_confirms_only_one_card(monkeypatch, world, centers):
    initial = recovered_supply_frame(centers, {centers[-1]})
    result = page(Page.BOARD, stage="2-1")
    state = drive(monkeypatch, world, initial, lambda s, _: setattr(s, "frame", result))
    assert world.war._choose(initial) is result
    assert state.clicks == [(Page.CHOICE, (1692, 984))]



@pytest.mark.parametrize("world", [registry.A820_ANAXA], indirect=True)
@pytest.mark.parametrize("entry", ("single", "loop", "takeover", "full_run"))
@pytest.mark.parametrize("fault", ("stable", "count_late", "border_missed", "receipt_late", "stop", "deadline"))
def test_a820_supply_recovery_through_task_entries(monkeypatch, world, entry, fault):
    world.cfg.currencywars_strategy = registry.A820_ANAXA
    world.cfg.currencywars_unfinished_match = "resume"
    world.cfg.currencywars_time_limit = 1
    centers = ui.SUPPLY_CENTERS
    lobby = home()
    saved = mode(("继续进度", 1692, 961), ("标准博弈", 670, 155))
    options = registry.load_strategy(registry.A820_ANAXA).MODE_FRAME_OPTIONS["normal"]
    supply = recovered_supply_frame(centers, options=options)
    result = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", 960, 899))
    selected, cards = set(), []
    seeded = missed_border = False
    reads, pending_until, pending_count = 0, 0, 0
    step = world.war._play_step

    def recover_step(frame):
        nonlocal seeded
        if not seeded and frame.page == Page.CHOICE:
            seeded = True
        return step(frame)

    def capture(state):
        nonlocal reads, missed_border
        if not seeded or state.frame.page != Page.CHOICE:
            return
        reads += 1
        borders = not (fault == "border_missed" and len(selected) == 1 and not missed_border)
        missed_border |= not borders
        state.frame = recovered_supply_frame(
            centers, selected, read_count=not (fault == "count_late" and reads <= 3), read_borders=borders, options=options,
            displayed_count=pending_count if fault == "receipt_late" and world.now[0] < pending_until else None,
        )

    def click(state, point):
        nonlocal pending_until, pending_count
        if state.frame is lobby:
            assert point == (1600, 972)
            state.frame = saved
        elif state.frame is saved:
            assert point == (1692, 961)
            state.frame = supply
        elif state.frame is result:
            assert point == (960, 899)
            state.frame = lobby
        elif point == (1692, 984):
            assert len(selected) == 1
            state.frame = result
        else:
            x, y = point
            assert y == 566 and x in centers and x not in selected
            cards.append(x)
            pending_count, pending_until = len(selected), world.now[0] + 1.5
            selected.add(x)
            if fault == "stop":
                task.pause_ctl.checkpoint.side_effect = RunStopRequested()
            elif fault == "deadline":
                world.now[0] = 60
        return True

    state = drive(monkeypatch, world, saved if entry == "takeover" else lobby, click, capture)
    monkeypatch.setattr(world.war, "_play_step", recover_step)
    monkeypatch.setattr(world.war, "_check_weekly_reward",
                        lambda f: (f, (100 if world.war.result is True else 0, 100), False))
    if entry == "full_run":
        from tasks.daily import daily
        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        run = daily.Daily._run_currency_wars
    else:
        run = lambda: world.war.start(resume=entry == "takeover", loop=entry == "loop")

    if fault in ("stop", "deadline"):
        with pytest.raises(RunStopRequested if fault == "stop" else task.CurrencyWarsBudgetExceeded):
            run()
        assert cards == [centers[0]] and world.war.result is None
        assert (Page.CHOICE, (1692, 984)) not in state.clicks
    else:
        assert run() and world.war.result is True
        assert cards == [centers[0]]
        assert len(selected) == 1 and world.now[0] < 30
        assert state.clicks[-2:] == [(Page.CHOICE, (1692, 984)), (Page.MATCH_RESULT, (960, 899))]
    assert not state.keys
    assert world.war.deadline is None
    world.auto.drag_mouse.assert_not_called()


def default_swap_frame(cards, *, fault="none", changed=False, stage="3-5"):
    """按 #1494 的后台第 4 格、备战第 4/5 格生成棋盘，费用和肖像走实际图像识别。"""
    layout = tuple(model.Slot(zone, i, (x, y), (x, y) in cards)
                   for zone, y, xs in (("front", ui.FRONT_Y, ui.FRONT_X),
                                       ("back", ui.BACK_Y, (605, 747, 889, 1031, 1173, 1315)),
                                       ("bench", ui.BENCH_Y, tuple(x for x, _ in ui.BENCH_POINTS)))
                   for i, x in enumerate(xs))
    seeds = {"云璃": 1494, "遐蝶": 1495, "reserve": 1496, "protected": 1497, "新角色": 1498}
    image = portraits(*((s.point, seeds[cards[s.point]]) for s in layout if s.occupied))
    draw = ImageDraw.Draw(image)
    for s in layout:
        name = cards.get(s.point)
        if name not in ("云璃", "遐蝶", "新角色"):
            continue
        cost = {"云璃": 2, "遐蝶": 3, "新角色": 4}[name]
        if s.zone != "bench":
            if fault in ("missing_cost", "full_capacity") or changed and fault == "landing_cost":
                continue
            if changed and fault == "wrong_cost":
                cost = 1
        color = ui.CARD_COST_PALETTE[cost - 1]
        if fault == "brightness":
            # Issue 附件中的蓝色费用条为 (98, 122, 246)，与基准的距离为 39。
            color = (98, 122, 246) if cost == 3 else (49, 142, 131)
        x, y = s.point
        draw.rectangle((x - 40, y + 51, x + 38, y + 56), fill=tuple(int(c) for c in color))
    frame = board_screen(image, layout, ("出战", 1818, 750), stage=stage, gold=0)
    frame.capacity = frame.capacity[0], 10 if fault == "full_capacity" else 9
    frame.card_role = lambda s: (False, False) if cards.get(s.point) == "reserve" else (True, True)
    frame.card_equipment = lambda s: int(cards.get(s.point) == "protected")
    frame.cards = cards
    return frame


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
@pytest.mark.parametrize("entry", ("single", "loop", "takeover", "full_run"))
@pytest.mark.parametrize("fault", (
    "brightness", "missing_cost", "full_capacity", "landing_cost", "wrong_cost", "late", "transition",
    "screenshot", "ocr", "retry", "no_receipt", "deadline", "stop", "unavailable",
))
def test_default_swap_converges_through_task_entries(monkeypatch, world, entry, fault):
    world.cfg.currencywars_strategy = registry.DEFAULT_STRATEGY
    world.cfg.currencywars_rank_difficulty = "lowest"
    world.cfg.currencywars_time_limit = 1
    front = {(x, ui.FRONT_Y): "protected" for x in ui.FRONT_X}
    rear = {(x, ui.BACK_Y): "protected" for x in (605, 747, 889, 1173)}
    outgoing, incoming, spare = (1031, ui.BACK_Y), ui.BENCH_POINTS[3], ui.BENCH_POINTS[4]
    cards = front | rear | {outgoing: "云璃", incoming: "遐蝶"}
    if fault == "full_capacity":
        cards[1315, ui.BACK_Y] = "protected"
    cards.update({ui.BENCH_POINTS[i]: "reserve" for i in (0, 1, 2, 5)})
    before = default_swap_frame(cards, fault=fault)
    lobby, menu, ranks = home(), mode(("进入标准博弈", 1692, 961)), rank()
    settlement = (960, 899)
    won = page(Page.MATCH_RESULT, ("对局胜利", 960, 233), ("返回货币战争", *settlement))
    routes = {(lobby, (1600, 972)): menu, (menu, (1692, 961)): ranks,
              (ranks, (1680, 965)): before, (won, settlement): lobby}
    state = SimpleNamespace(frame=before if entry == "takeover" else lobby, clicks=[], drags=[],
                            pending=None, failures=0, changed=False, fought=None)

    def screenshot():
        if state.pending is not None and world.now[0] >= state.pending[0]:
            _, state.frame = state.pending
            state.pending = None
        if state.drags and fault == "unavailable":
            return False
        if state.drags and fault == "screenshot" and not state.failures:
            state.failures += 1
            return False
        return True

    def ocr(**_):
        if state.drags and fault == "ocr" and not state.failures:
            state.failures += 1
            raise RuntimeError("拖动后 OCR 暂时失败")

    def click(point, **_):
        current = state.frame
        state.clicks.append((current.page, point))
        if current.page == Page.BOARD and point == (1818, 750):
            state.fought = current
            state.frame = won
        else:
            state.frame = routes[current, point]
        return True

    def drag(start, end, **_):
        source, target = (tuple(round(v * scale) for v, scale in zip(p, (1920, 1080))) for p in (start, end))
        current = state.frame
        actor = current.cards[source]
        state.drags.append((actor, source, target))
        if fault == "no_receipt" or fault == "retry" and len(state.drags) == 1:
            return True
        updated = current.cards.copy()
        assert target not in updated
        updated[target] = updated.pop(source)
        state.changed |= source[1] == ui.BENCH_Y
        after = default_swap_frame(updated, fault=fault, changed=state.changed)
        if len(state.drags) == 1 and fault in ("late", "transition"):
            state.pending = world.now[0] + 0.7, after
            if fault == "transition":
                state.frame = page(Page.UNKNOWN)
        else:
            state.frame = after
        if len(state.drags) == 1 and fault == "deadline":
            world.now[0] = world.war.deadline
        if len(state.drags) == 1 and fault == "stop":
            task.pause_ctl.checkpoint.side_effect = RunStopRequested()
        return True

    world.auto.take_screenshot.side_effect = screenshot
    world.auto.perform_ocr.side_effect = ocr
    world.auto.click_element_with_pos.side_effect = click
    world.auto.drag_mouse.side_effect = drag
    monkeypatch.setattr(Frame, "from_ocr", lambda *_, **kw: state.frame)
    monkeypatch.setattr(world.war, "_gather", lambda f: f)
    monkeypatch.setattr(world.war, "_equip", lambda f, _: f)
    monkeypatch.setattr(world.war, "get_reward", lambda f: (f, (18000 if world.war.result else 0, 18000), False))

    if entry == "full_run":
        from tasks.daily import daily

        monkeypatch.setattr(daily, "CurrencyWars", lambda: world.war)
        run = daily.Daily._run_currency_wars
    else:
        run = lambda: world.war.start(resume=entry == "takeover", loop=entry == "loop")
    terminal = {"deadline": task.CurrencyWarsBudgetExceeded, "stop": RunStopRequested,
                "unavailable": task.CurrencyWarsUnavailable}
    if fault in terminal:
        with pytest.raises(terminal[fault]):
            run()
        assert state.drags == [("云璃", outgoing, spare)]
        assert state.fought is None and world.war.result is None
    else:
        assert run() and world.war.result is True
        expected = [] if fault in ("missing_cost", "full_capacity") else [("云璃", outgoing, spare), ("遐蝶", incoming, outgoing)]
        if fault == "retry":
            expected.insert(0, ("云璃", outgoing, spare))
        elif fault == "no_receipt":
            expected = [("云璃", outgoing, spare)] * 2
        assert state.drags == expected
        assert state.fought is not None and state.frame is lobby
        assert state.fought.cards[outgoing] == ("云璃" if fault in ("missing_cost", "full_capacity", "no_receipt") else "遐蝶")
        assert state.clicks[-2:] == [(Page.BOARD, (1818, 750)), (Page.MATCH_RESULT, settlement)]
        assert world.now[0] < 60
    assert world.war.deadline is None
    world.auto.press_key.assert_not_called()


@pytest.mark.parametrize("world", [registry.DEFAULT_STRATEGY], indirect=True)
@pytest.mark.parametrize("change", ("unchanged", "brighter", "vacancy", "new_card", "upgrade", "next_stage", "new_match"))
def test_default_swap_history_preserves_new_deployments(monkeypatch, world, change):
    world.war.configured_strategy = registry.DEFAULT_STRATEGY
    world.war._set_strategy_for_mode("normal")
    fighting = battle(True)
    monkeypatch.setattr(world.war, "_advance_autonomous_board", lambda f: fighting)
    outgoing, incoming, spare = (1031, ui.BACK_Y), ui.BENCH_POINTS[3], ui.BENCH_POINTS[4]
    cards = {(x, ui.FRONT_Y): "protected" for x in ui.FRONT_X}
    cards.update({(x, ui.BACK_Y): "protected" for x in (605, 747, 889, 1173)})
    cards.update({outgoing: "云璃", incoming: "遐蝶"})
    cards.update({ui.BENCH_POINTS[i]: "reserve" for i in (0, 1, 2, 5)})
    stage, upgraded, drags = ["3-5"], [False], []

    def screen(taken):
        frame = default_swap_frame(taken, fault="wrong_cost", changed=bool(drags), stage=stage[0])
        frame.card_stars = lambda s, **_: 2 if upgraded[0] and taken.get(s.point) == "云璃" else 1
        return frame

    before = screen(cards)
    state = drive(monkeypatch, world, before)

    def drag(start, end, **_):
        source, target = (tuple(round(v * scale) for v, scale in zip(p, (1920, 1080))) for p in (start, end))
        taken = state.frame.cards.copy()
        name = taken.pop(source)
        assert target not in taken
        taken[target] = name
        drags.append((name, source, target))
        state.frame = screen(taken)
        return True

    world.auto.drag_mouse.side_effect = drag
    world.war._run_autonomous_prepare(before)
    assert drags == [("云璃", outgoing, spare), ("遐蝶", incoming, outgoing)]
    taken = state.frame.cards.copy()
    if change == "vacancy":
        taken.pop(outgoing)
    elif change == "new_card":
        taken[spare] = "新角色"
    elif change == "upgrade":
        upgraded[0] = True
    elif change == "next_stage":
        stage[0] = "3-6"
    elif change == "new_match":
        world.war._reset_match_state()
    state.frame = screen(taken)
    if change == "brighter":
        x, y = spare
        image = state.frame.image.copy()
        mark = np.asarray(image.crop((x - 30, y - 31, x + 30, y + 30))).astype(np.int16)
        image.paste(Image.fromarray(np.clip(mark + 30, 0, 255).astype(np.uint8)), (x - 30, y - 31))
        state.frame.image = image

    world.war._run_autonomous_prepare(state.frame)
    expected_count = 2 if change in ("unchanged", "brighter") else 3 if change == "vacancy" else 4
    assert len(drags) == expected_count
    expected_name = ("遐蝶" if change in ("unchanged", "brighter") else
                     "新角色" if change == "new_card" else "云璃")
    assert state.frame.cards[outgoing] == expected_name
    assert not state.clicks and not state.keys


@pytest.mark.parametrize("world", [HIGH_HERTA], indirect=True)
class TestPhase3A:
    """通过公共执行器送入明确授权。使用现有假时钟和输入后端，不切换流萤入口。"""

    @pytest.fixture(autouse=True)
    def runner(self, world):
        from tasks.weekly.currency_wars_strategies._autonomous import AutonomousRunner

        self.original = world.war
        self.war = world.war = AutonomousRunner()
        self.war.mode = "normal"
        self.policy = self.war.autonomous_strategy = SimpleNamespace(
            should_read_equipment=lambda s, items: False, prioritize_minerals=lambda board: True,
            cores=(), mark_reward_node=Mock(return_value=None), allow_dual_output=True,
            record_shop_purchase=Mock(), record_experience=Mock(), record_sale=Mock(), observe_merge=Mock())

    @pytest.mark.parametrize("difficulty", ("current", "lowest", "highest", registry.PROMOTION_CAP_DIFFICULTY))
    def test_missing_rank_allows_start_in_selected_mode(self, world, monkeypatch, difficulty):
        world.cfg.currencywars_rank_difficulty = difficulty
        self.war.mode = "overclock" if difficulty == registry.PROMOTION_CAP_DIFFICULTY else "normal"
        missing = page(Page.RANK, ("开始对局", 1680, 965), rank_mode=self.war.mode, enemy_rank=None)
        entered = page(Page.BOARD, stage="1-1")
        state = drive(monkeypatch, world, missing, lambda s, p: setattr(s, "frame", entered))
        assert self.war._launch(missing, False) is entered
        assert state.clicks == [(Page.RANK, (1680, 965))]

    @pytest.mark.parametrize(("difficulty", "mode", "level", "target"), (
        ("current", "normal", 12, 12), ("highest", "normal", 10, 32), ("lowest", "normal", 6, 1),
        (registry.PROMOTION_CAP_DIFFICULTY, "overclock", 30, 28),
    ))
    def test_rank_controls(self, world, monkeypatch, difficulty, mode, level, target):
        self.war.mode = mode
        extra = (("返回最高职级", 1380, 960),) if difficulty == "highest" else ()
        first = page(Page.RANK, *extra, ("开始对局", 1680, 965), rank_mode=mode, enemy_rank=level,
                     lowest_rank=False, match=lambda *_: (460, 980))
        last = page(Page.RANK, ("开始对局", 1680, 965), rank_mode=mode, enemy_rank=target, lowest_rank=target == 1)
        state = drive(monkeypatch, world, first, lambda s, p: setattr(s, "frame", last))
        assert self.war._select_rank(first, difficulty).enemy_rank == target
        assert bool(state.clicks) == (level != target)

    @pytest.mark.parametrize("changed", ("mode", "rank", "return"))
    def test_recheck_before_start(self, world, monkeypatch, changed):
        world.cfg.currencywars_rank_difficulty = "highest"
        before = rank()
        now = page(Page.RANK, ("开始对局", 1680, 965), ("返回最高职级" if changed == "return" else "", 1380, 960),
                   rank_mode="overclock" if changed == "mode" else "normal", enemy_rank=2 if changed == "rank" else 1)
        entered = page(Page.BOARD, stage="1-1")
        state = drive(monkeypatch, world, now, lambda s, p: setattr(s, "frame", entered))
        monkeypatch.setattr(self.war, "_select_rank", lambda _: before)
        if changed == "mode":
            with pytest.raises(task.CurrencyWarsActionUnready):
                self.war._launch(before, False)
            assert not state.clicks
        else:
            assert self.war._launch(before, False) is entered

    def prep(self, monkeypatch, war, team):
        frame = page(Page.BOARD, stage=team.stage, active_reward_node=False, inventory_craft_buttons=None,
                     halo_preview=lambda: False, s2_consumables=(), privilege_card_unlocated=False,
                     board_advance=None, experience_cost=4, disassembly_tool=lambda: None, reward_orbs=lambda **_: ())
        war.pointer_parked_stage = team.stage
        monkeypatch.setattr(war, "_settle_board", lambda f: f)
        monkeypatch.setattr(war, "_read_board", Mock(side_effect=lambda f: (f, team)))
        monkeypatch.setattr(war, "_box_button", lambda f: None)
        monkeypatch.setattr(war, "_inventory_equipment", lambda f: ())
        monkeypatch.setattr(war, "_advance_autonomous_board", Mock(return_value=frame))
        war.autonomous_strategy = self.policy
        self.policy.decide_prep = Mock(return_value=model.OpenShopAction())
        return frame

    @pytest.mark.parametrize("nested", (False, True))
    def test_shared_step_budget_includes_nested_operations(self, monkeypatch, nested):
        war = self.war
        team = board()
        frame = self.prep(monkeypatch, war, team)
        frame.rail_entry = lambda: None
        def execute(f, b, a):
            if nested:
                war._autonomous_step(f)
            return f
        monkeypatch.setattr(war, "_execute_autonomous_prep", execute)
        assert war._run_autonomous_prepare(frame) is frame
        assert war._read_board.call_count == (64 if nested else 128)
        assert war.autonomous_steps[team.stage] == 128
        war._advance_autonomous_board.assert_called_once_with(frame)

    def test_policy_may_delay_minerals_and_reward_is_not_notified_twice(self, monkeypatch):
        team = board(stage="1-8")
        frame = self.prep(monkeypatch, self.war, team)
        frame.active_reward_node = True
        frame.rail_entry = lambda: None
        frame.reward_orbs = lambda **_: ((1300, 250),)
        self.policy.prioritize_minerals = Mock(return_value=False)
        self.policy.equipment_restrictions = dict
        self.war._advance_autonomous_board.return_value = page(Page.CHOICE)
        self.policy.decide_prep.return_value = model.AdvanceBoardAction()
        self.war._gather = Mock(side_effect=AssertionError("未授权收矿"))
        self.war._run_autonomous_prepare(frame)
        self.policy.prioritize_minerals.assert_called_once_with(team)
        self.policy.decide_prep.assert_called_once()
        self.war._notify_reward(team.stage)
        self.policy.mark_reward_node.assert_called_once_with(team.stage)

    def test_same_frame_inventory_notified_once_and_new_loadout_reopens_equipment(self):
        stage = "2-4"
        frame = page(Page.BOARD, stage=stage, inventory_cells=())
        self.policy.observe_inventory = Mock()
        for _ in range(2):
            self.war._observe_autonomous_inventory(stage, ("轮滑鞋",), (), frame=frame)
        self.policy.observe_inventory.assert_called_once_with(("轮滑鞋",), ())
        self.war.autonomous_equip_done.add(stage)
        gear = (((123, 456), ("永动机",)),)
        self.war._observe_autonomous_inventory(stage, ("轮滑鞋",), gear, frame=frame)
        assert stage not in self.war.autonomous_equip_done
        self.policy.observe_inventory.assert_called_with(("轮滑鞋",), gear)
        assert self.policy.observe_inventory.call_count == 2

    def test_missing_stage_does_not_reuse_the_last_result_for_board_plans(self, monkeypatch):
        self.war.last_result_stage = "1-1"
        frame = self.prep(monkeypatch, self.war, board(stage=None))
        with pytest.raises(task.CurrencyWarsReadTimeout, match="节点未知"):
            self.war._run_autonomous_prepare(frame)
        self.policy.decide_prep.assert_not_called()

    def test_stall_warns_once_and_continues_after_progress(self, monkeypatch):
        frame = page(Page.BOARD, stage="1-3")
        home = page(Page.HOME)
        def step(f):
            if self.war._play_step.call_count == 2:
                self.war.preparation_progress += 1
            return home if self.war._play_step.call_count == 21 else f
        monkeypatch.setattr(self.war, "_play_step", Mock(side_effect=step))
        warning = Mock()
        monkeypatch.setattr(task.log, "warning", warning)
        assert self.war._play(frame, resume_current=True) is home
        assert sum("转场较慢" in c.args[0] for c in warning.call_args_list) == 1

    def test_unknown_board_fault_rechecks_all_and_preserves_held(self, monkeypatch):
        frame = page(Page.BOARD, stage="1-3")
        held = slot("front", 0, CORE), slot("bench", 0)
        self.war.held_deployment = held
        for s in held:
            self.war.slot_cache[s.zone, s.index] = self.war.moved_identities[s.zone, s.index] = 1
        self.war.slot_cache["a"] = self.war.moved_identities["a"] = 1
        self.war.shop_catalog = self.war.purchased_card = self.war.autonomous_equip_inventory = 1
        monkeypatch.setattr(self.war, "_park_pointer", Mock())
        monkeypatch.setattr(self.war, "_stable_preparation", Mock(return_value=frame))
        assert self.war._reread_autonomous(frame, frame.stage) is frame
        assert self.war.slot_cache == self.war.moved_identities == {"a": 1}
        assert self.war.held_deployment == held
        self.war.held_deployment = None
        assert self.war._reread_autonomous(frame, frame.stage) is frame
        assert not self.war.slot_cache and not self.war.moved_identities
        assert self.war.shop_catalog is self.war.purchased_card is self.war.autonomous_equip_inventory is None

    @pytest.mark.parametrize("stage", ("1-1", "1-8", "3-6"))
    def test_crystals_before_halo_boxes_and_policy(self, monkeypatch, stage):
        frame = self.prep(monkeypatch, self.war, board(stage=stage))
        frame.active_reward_node = True
        frame.halo_preview = lambda: True
        frame.rail_entry = lambda: None
        frame.reward_orbs = Mock(return_value=((1300, 250),))
        monkeypatch.setattr(self.war, "_box_button", lambda f: (500, 300))
        exit_page = page(Page.CHOICE)
        monkeypatch.setattr(self.war, "_gather", Mock(return_value=exit_page))
        assert self.war._run_autonomous_prepare(frame) is exit_page
        self.war._gather.assert_called_once_with(frame)
        self.policy.decide_prep.assert_not_called()
        self.policy.mark_reward_node.assert_called_once_with(stage)

    def test_cancel_preview_then_strategy_decides_whether_to_enter_halo(self, monkeypatch, world):
        frame = self.prep(monkeypatch, self.war, board())
        frame.halo_preview = lambda: True
        frame.rail_entry = lambda: None
        preview = page(Page.INVENTORY_CRAFT, stage=frame.stage, inventory_craft_buttons=((500, 300), (615, 300)))
        state = drive(monkeypatch, world, preview, lambda s, p: setattr(s, "frame", frame))
        assert self.war._play_step(preview) is frame
        assert state.clicks == [(Page.INVENTORY_CRAFT, (500, 300))]
        exit_page = page(Page.SHOP)
        monkeypatch.setattr(self.war, "_run_autonomous_shop", Mock(return_value=exit_page))
        assert self.war._run_autonomous_prepare(frame) is exit_page
        assert self.policy.decide_prep.call_args.args[0].halo_preview


    @staticmethod
    def shop_frame(*offers, gold=7, price=2, occupied=(), reward=False):
        return page(Page.SHOP, ("收起", 1624, 983), ("刷新" if price else "免费刷新", 1618, 488),
                    stage="1-3", gold=gold, offers=offers, shop_refresh_price=price,
                    active_reward_node=reward, shop_auto_refreshing=False, shop_changed=lambda *_: False,
                    shop_slot_empty=lambda _: False, slot_occupied=lambda point: point in occupied,
                    slot_portrait_score=lambda *_: 1.0, shop_price_matches=lambda _: True)

    @pytest.mark.parametrize("strategy", [HIGH_HERTA, registry.HIGH_FIREFLY])
    @pytest.mark.parametrize("price", [0, 2])
    def test_shop_remains_open_after_refresh_for_new_decision(self, monkeypatch, world, price, strategy):
        self.war = world.war = registry.load_strategy(strategy).RUNNER()
        self.war.autonomous_strategy = self.policy
        team = board(slot("bench", 0))
        initial = page(Page.BOARD, ("商店", 1624, 983), stage=team.stage, active_reward_node=False, experience_cost=4)
        first = self.shop_frame(price=price)
        refreshed = self.shop_frame(price=price, gold=7-price)
        refreshed.shop_changed = lambda before, column: before is first
        first.same_control = lambda p, *_: p != (1618, 488)  # 刷新字样附近有动画
        settle = Mock(wraps=self.war._settle_shop)
        monkeypatch.setattr(self.war, "_settle_shop", settle)
        self.policy.decide_shop = Mock(side_effect=[model.RefreshShopAction(), model.CloseShopAction()])
        monkeypatch.setattr(self.war, "_shop_columns", lambda *_: (frozenset(), (), frozenset()))
        def click(s, point):
            if point == (1618, 488):
                s.frame = refreshed
            else:
                s.frame = first if s.frame is initial else initial
        state = drive(monkeypatch, world, initial, click)
        result = self.war._execute_autonomous_prep(initial, team, model.OpenShopAction())
        assert result is initial
        assert state.clicks.count((Page.SHOP, (1618, 488))) == 1
        assert [c.args[0].refreshes_used for c in self.policy.decide_shop.call_args_list] == [0, 1]
        assert self.war.shop_catalog.refreshes == self.war.stage_refreshes[team.stage] == 1
        settle.assert_called_once_with(first)
        assert f"7→{7-price}金" in self.war._run_log.last_trade

    def test_refresh_waits_for_forced_batch_without_clicking_again(self, monkeypatch, world):
        first = self.shop_frame()
        auto = self.shop_frame(gold=5)
        auto.shop_auto_refreshing = True
        final = self.shop_frame(gold=5)
        auto.shop_changed = final.shop_changed = lambda prev, column: prev is first
        def capture(s):
            if s.frame is auto and world.now[0] > 2:
                s.frame = final
        state = drive(monkeypatch, world, first, lambda s, p: setattr(s, "frame", auto), capture)
        assert self.war._refresh_shop(first, 2, 0, "1-3") == (final, True)
        assert final.shop_settled_after_auto_refresh
        assert state.clicks == [(Page.SHOP, (1618, 488))]
        assert self.war.stage_refreshes["1-3"] == 1

    @pytest.mark.parametrize("case", ["auto", "moved", "price", "catalog", "stage"])
    def test_refresh_still_needs_the_authorized_button_and_batch(self, monkeypatch, world, case):
        first = self.shop_frame()
        other = self.shop_frame(price=3 if case == "price" else 2)
        if case == "auto":
            other.shop_auto_refreshing = True
        if case == "moved":
            points = iter([(1624, 488), (1618, 488)] * 100)
            other.find = lambda *args, **kw: Label("刷新", next(points))
        if case == "catalog":
            other.shop_changed = lambda *_: True
        if case == "stage":
            other.stage = "1-4"
        state = drive(monkeypatch, world, other)
        with pytest.raises(task.CurrencyWarsActionUnready):
            self.war._refresh_shop(first, 2, 0, "1-3")
        assert not state.clicks and not self.war.stage_refreshes

    @pytest.mark.parametrize("case", ("ok", "name", "portrait", "stars", "two", "wrong_gold", "unauthorized"))
    def test_same_column_receipt(self, world, monkeypatch, case):
        a, b = slot("bench", 0), slot("bench", 1)
        team = board(a, b, gold=7)
        offer = model.Offer("灵砂", 3, (470, 192), 0)
        before = self.shop_frame(offer)
        occupied = [a.point, b.point] if case == "two" else [a.point]
        paid = self.shop_frame(offer, gold=4, occupied=occupied)
        after = page(Page.BOARD, stage=team.stage, gold=5 if case == "wrong_gold" else 4,
                     slot_occupied=lambda p: p in occupied, card_stars=lambda *_args, **kw: 2 if case == "stars" else 1)
        if case == "portrait":
            after.slot_mark = lambda p: np.full_like(paid.slot_mark(p), 255)
        detail = page(Page.DETAIL, stage=team.stage, employee_output=lambda **kw: False,
                      employee_name=lambda **kw: "白露" if case == "name" else "灵砂")
        def click(s, point):
            s.frame = {offer.point: paid, (1624, 983): after, a.point: detail, (12, 12): after}[point]
        state = drive(monkeypatch, world, before, click)
        def purchase():
            return self.war._buy_shop_offer(
                before, team, model.BuyShopOfferAction(offer), (offer,) if case != "unauthorized" else (), 0)
        if case == "ok":
            result, _, receipt = purchase()
            assert result is after and receipt.same_column_restock and receipt.actual_cost == 3
            assert receipt.received_slot.point == a.point and receipt.received_slot.unit.name == offer.name
            assert self.war.shop_catalog is self.war.purchased_card is None
            self.policy.record_shop_purchase.assert_called_once_with(receipt)
            assert state.clicks.count((Page.BOARD, a.point)) == 1
        else:
            with pytest.raises(task.CurrencyWarsUnavailable):
                purchase()
            self.policy.record_shop_purchase.assert_not_called()
        assert state.clicks.count((Page.SHOP, offer.point)) == int(case != "unauthorized")

    @pytest.mark.parametrize("case", ("paid", "pair", "gold", "offers", "seat", "portrait", "late", "rich", "disabled"))
    def test_shop_single_click_tracks_whole_wait(self, world, monkeypatch, case):
        offer = model.Offer("白露", 3, (470, 192), 0)
        merge = case in ("pair", "rich", "portrait")
        gold = 7 if case == "rich" else 5
        pair = (slot("back", 0, BAILU), slot("bench", 0, BAILU)) if merge else ()
        occupied = [s.point for s in pair]
        seat = slot("bench", 1)
        team = board(*pair, seat, gold=gold, final_node="1-3")
        before = self.shop_frame(offer, gold=gold, occupied=occupied)
        changed = self.shop_frame(offer, gold=gold, occupied=occupied)
        if case == "gold":
            changed.gold = gold-1
        if case == "offers":
            changed.offers += (replace(offer, column=1),)
        if case == "seat":
            changed.slot_occupied = lambda p: p == seat.point
        if case == "portrait":
            changed.slot_portrait_score = lambda *_: 0.1
        sold = self.shop_frame(gold=gold-3)
        sold.shop_changed = lambda before, col: before is not sold
        after = page(Page.BOARD, stage=team.stage, gold=gold-3, slot_occupied=lambda p: p in occupied,
                     card_stars=lambda *a, **kw: 1)
        monkeypatch.setattr(self.war, "_remember_catalog", Mock())
        times = []
        def click(s, point):
            if point == offer.point:
                times.append(world.now[0])
                if len(times) == 2:
                    s.frame = sold
            else:
                s.frame = after
        def capture(s):
            if len(times) == 1 and s.frame in (before, changed):
                elapsed = world.now[0] - times[0]
                s.frame = changed if 1 < elapsed < 1.5 else sold if case == "late" and elapsed > 3 else before
        drive(monkeypatch, world, before, click, capture)
        def buy():
            action = model.BuyShopOfferAction(offer, merge)
            return self.war._buy_shop_offer(before, team, action, (offer,), 0)
        if case == "late":
            assert buy()[2].actual_cost == 3
            self.policy.record_shop_purchase.assert_called_once()
        elif case in ("paid", "disabled"):
            assert buy()[2] is None
            assert self.war.autonomous_shop_unavailable[team.stage] == {offer.column}
        else:
            with pytest.raises(task.CurrencyWarsUnavailable):
                buy()
            self.policy.record_shop_purchase.assert_not_called()
        assert len(times) == 1

    @staticmethod
    def xp(gold=20, exp=(4, 12), level=8, capacity=8, price=4):
        return page(Page.BOARD, ("购买经验", 298, 864), stage="1-3", gold=gold, level=level,
                    experience=exp, experience_cost=price, capacity=(8, capacity), shop_open=False)

    @pytest.mark.parametrize("case", ("ok", "carry", "charge", "exp", "quote", "budget", "changed", "unauthorized"))
    def test_experience_actual_cost(self, world, monkeypatch, case):
        first = self.xp(exp=(10, 12) if case == "carry" else (4, 12))
        team = board(level=8, exp=first.experience, used=8, capacity=8, gold=20)
        result = self.xp(15, (2, 20), 9, 9) if case == "carry" else self.xp(
            14 if case == "charge" else 15, (7 if case == "exp" else 8, 12), price=5 if case == "changed" else 4)
        state = drive(monkeypatch, world, first)
        world.auto.press_key.side_effect = lambda k: (state.keys.append(k), setattr(state, "frame", result))
        action = model.BuyExpAction(quoted_price=3 if case == "quote" else 4, budget=4 if case == "budget" else 20,
                                    allow_single_extra_gold=case != "unauthorized")
        self.war.deferred_operations.add((team.stage, "部署"))
        self.war.enemy_affixes = replace(self.war.enemy_affixes, active=("成长的烦恼",))
        if case in ("ok", "carry"):
            assert self.war._execute_autonomous_prep(first, team, action) is result
            self.policy.record_experience.assert_called_once_with(model.ExperienceReceipt(
                team.stage, 4, 5, 1, result.level, *result.capacity, result.experience,
                before=replace(team, experience_surcharge=True), gold_after=15, gain=4, page=Page.BOARD))
            assert ((team.stage, "部署") in self.war.deferred_operations) == (case != "carry")
            assert self.war._experience_prices[team.stage, 4, True] == 5
        else:
            with pytest.raises(task.CurrencyWarsError):
                self.war._buy_exp(first, team, 4, action=action)
            self.policy.record_experience.assert_not_called()
        assert len(state.keys) == int(case not in ("quote", "budget", "unauthorized")) and not state.clicks

    @pytest.mark.parametrize("case", ("retry", "spent", "late", "button", "quote", "gold", "level", "denied", "unknown"))
    def test_xp_retry_unchanged_only(self, world, monkeypatch, case):
        first = self.xp()
        team = board(level=8, used=8, capacity=8, exp=first.experience, gold=20)
        action = model.BuyExpAction(quoted_price=4, budget=20, allow_retry_once=True)
        result = self.xp(16, (8, 12))
        changed = self.xp()
        if case == "spent":
            self.war.experience_top_ups[team.stage] = 1
        if case == "button":
            changed.labels = ()
        if case == "quote":
            changed.experience_cost = 5
        if case == "gold":
            changed.gold = 16
        if case == "level":
            changed.level = 9
        self.policy.authorize_experience_retry = lambda b, a: True
        if case == "denied":
            self.policy.authorize_experience_retry = lambda b, a: False
        def capture(s):
            if not s.clicks and s.keys:
                now = world.now[0]
                s.frame = changed if 1 < now < 1.5 else result if case == "late" and now > 14.5 else first
        def click(s, point):
            if case != "unknown":
                s.frame = result
        state = drive(monkeypatch, world, first, click, capture)
        if case in ("retry", "late"):
            assert self.war._buy_exp(first, team, 4, action=action) is result
            receipt = self.policy.record_experience.call_args.args[0]
            assert receipt.retried == (case == "retry") and receipt.dispatched == 1 + int(receipt.retried)
        else:
            with pytest.raises(task.CurrencyWarsUnavailable):
                self.war._buy_exp(first, team, 4, action=action)
            self.policy.record_experience.assert_not_called()
        assert len(state.keys) == 1
        assert len(state.clicks) == int(case in ("retry", "unknown"))


    @pytest.mark.parametrize("case", ("enough", "optional", "experience", "required", "special"))
    def test_overflow_limits(self, monkeypatch, world, case):
        locked = slot("bench", 0, replace(CORE, name="星神★阿哈", stars=1))
        team = board(locked, slot("bench", 1, None if case == "enough" else CORE))
        monkeypatch.setattr(self.war, "_box_button", lambda _: None)
        monkeypatch.setattr(self.war, "_buy_exp", Mock(side_effect=lambda f, *a, **kw: f))
        frame = page(Page.BOARD, stage=team.stage, shop_open=False, experience_cost=4)
        monkeypatch.setattr(self.war, "_read_board", lambda f, **_: (f, team))
        action = model.OverflowAbortAction("无可用卡位")
        if case == "experience":
            action = model.OverflowBuyExpAction()
        if case == "special":
            action = model.OverflowSellAction(locked)
        self.policy.decide_overflow = Mock(return_value=action)
        if case == "required":
            with pytest.raises(task.CurrencyWarsBenchBlocked, match="无可用卡位"):
                self.war._free_reward_slot(frame)
        elif case == "optional":
            with pytest.raises(task.CurrencyWarsBenchBlocked):
                self.war._free_reward_slot(frame, optional=True)
        else:
            assert self.war._free_reward_slot(frame, optional=True) is frame
        if case == "experience":
            assert self.war._buy_exp.call_args.kwargs["action"].quoted_price is None
        if case == "enough":
            self.policy.decide_overflow.assert_not_called()
        else:
            snap = self.policy.decide_overflow.call_args.args[0]
            assert snap.experience_cost == 4 and not hasattr(snap, "minimum_free")
        world.auto.press_key.assert_not_called()
        world.auto.click_element_with_pos.assert_not_called()

    @pytest.mark.parametrize("case", ("same", "no_list", "swap_back", "stars", "missing", "halo", "no_grant",
                                       "wrong_slot", "layout", "other", "core", "occupied", "locked"))
    def test_move_bound_to_first_step(self, monkeypatch, world, case):
        halo = case not in ("same", "no_list", "swap_back", "stars", "missing")
        source = slot("front", 0, replace(FILLER, equipment=int(case == "swap_back"), has_halo=halo))
        target = slot("bench", 0)
        incoming = slot("bench", 1, replace(BAILU if halo else FILLER, equipment=int(case != "swap_back"),
                                             stars=2 if case == "stars" else 1))
        team = board(source, target, incoming, used=1, capacity=1)
        if case == "core":
            self.policy.cores = (source.unit.name,)
        if case != "no_list":
            self.war.same_star_equipped_names = frozenset({source.unit.name})
        grant = model.HaloWithdrawal(team.stage, team.slots, incoming) if halo and case != "no_grant" else None
        if case == "layout":
            grant = replace(grant, layout=team.slots[:-1])
        if case == "other":
            grant = replace(grant, successor=source)
        landing = slot("front", 1 if case == "wrong_slot" else 0)
        action = model.MoveUnitAction(source, target, replacing_same_name=not halo, hold_step=True,
                                      remaining=((incoming, landing),), allow_same_star_equipped=not halo and case != "missing",
                                      halo_withdrawal=grant)
        def screen(moved):
            positions = {incoming.point, target.point if moved else source.point}
            if case == "occupied":
                positions.add(target.point)
            return page(Page.BOARD, stage=team.stage, capacity=(int(not moved), 1),
                        slot_occupied=lambda p: p in positions, fixed_partner=lambda p: False,
                        card_stars=lambda s, **_: 1, assigned_halo=lambda p: halo and p == source.point,
                        card_equipment=lambda s: int(s.point == incoming.point), black_hole_slots=set(),
                        locked_bench_slots={incoming.point} if case == "locked" else set())
        before, after = screen(False), screen(True)
        state = drive(monkeypatch, world, before)
        world.auto.drag_mouse.side_effect = lambda *_a, **_kw: setattr(state, "frame", after)
        if case in ("same", "halo"):
            assert self.war._execute_autonomous_prep(before, team, action) is after
            assert self.war.held_deployment == (source, target) and self.war.deployment_moves == action.remaining
            if halo:
                self.war._release_move()
                with pytest.raises(task.CurrencyWarsActionUnready):
                    self.war._execute_autonomous_prep(before, team, action)
            else:
                empty_copy = replace(incoming, unit=source.unit)
                with pytest.raises(task.CurrencyWarsActionUnready):
                    self.war._execute_autonomous_prep(after, team, model.MoveUnitAction(empty_copy, landing))
            assert world.auto.drag_mouse.call_count == 1
        else:
            with pytest.raises(task.CurrencyWarsActionUnready):
                self.war._move(before, team, source, target, action=action)
            world.auto.drag_mouse.assert_not_called()

    @pytest.mark.parametrize("case", ("success", "late", "cheap", "expensive", "alias", "different_stage",
                                       "missing_name", "equipped", "halo", "plain", "refund", "unmoved",
                                       "ordinary", "non_character", "fixed", "missing_price", "zero", "negative",
                                       "minimum", "other", "other_refund", "other_quote"))
    def test_single_special_sale(self, world, monkeypatch, case):
        # 非终局、未满编的二星角色也可获单次授权，成交必须按该动作的价格验收。
        other = case in ("other", "other_refund", "other_quote")
        name = "白厄" if other else {"ordinary": "白露", "non_character": "佩佩"}.get(case, "星神★阿哈")
        price = 6 if other else 4
        unit = replace(CORE, name=name, stars=2 if other else 1, equipment=int(case == "equipped"), has_halo=case == "halo")
        card = replace(slot("bench", 0, unit), fixed_partner=case == "fixed")
        team = board(card, used=2 if other else 3, final_node="3-9" if other else "1-3")
        first = page(Page.BOARD, stage=team.stage, gold=team.gold, capacity=(team.used, team.capacity), shop_open=False,
                     card_stars=lambda *_a, **_kw: unit.stars, slot_occupied=lambda p: p == card.point,
                     card_equipment=lambda s: 0, assigned_halo=lambda p: False, locked_bench_slots=set())
        detail = page(Page.DETAIL, ("出售", 1780, 915), stage=team.stage, preparation_banner=False, shop_open=False,
                      employee_name=lambda **kw: "星神☆阿哈" if case == "alias" else name,
                      sell_price={"cheap": 3, "expensive": 5, "other_quote": 4}.get(case, price),
                      employee_deployment_locked=lambda: False)
        credit = {"refund": 3, "other_refund": 4}.get(case, price)
        after = page(Page.BOARD, stage=team.stage, shop_open=False, gold=team.gold + credit,
                     slot_occupied=lambda p: case == "unmoved")
        pending = page(Page.BOARD, stage=team.stage, shop_open=False, gold=team.gold, slot_occupied=lambda p: False)
        def click(s, point):
            s.frame = detail if point == card.point else pending if case == "late" else after
        def capture(s):
            if s.frame is pending and world.now[0] > 9:
                s.frame = after
        state = drive(monkeypatch, world, first, click, capture)
        action = model.SellUnitAction(card, special_name_once=None if case == "missing_name" else name,
                                      stage="2-2" if case == "different_stage" else team.stage,
                                      minimum_price=price + 1 if case == "minimum" else None,
                                      exact_price={"missing_price": None, "zero": 0, "negative": -1}.get(case, price))
        if case == "plain":
            assert self.war._execute_autonomous_prep(first, team, model.SellUnitAction(card, minimum_price=4)) is after
            self.policy.record_sale.assert_called_once_with(name, None, ())
        elif case in ("success", "late", "other"):
            assert self.war._execute_autonomous_prep(first, team, action) is after
            self.policy.record_sale.assert_called_once_with(name, None, ())
            with pytest.raises(task.CurrencyWarsUnavailable):
                self.war._execute_autonomous_prep(first, team, action)
        else:
            with pytest.raises(task.CurrencyWarsUnavailable):
                self.war._execute_autonomous_prep(first, team, action)
            self.policy.record_sale.assert_not_called()
        dispatched = case in ("plain", "success", "late", "refund", "unmoved", "other", "other_refund")
        assert state.clicks.count((Page.DETAIL, (1780, 915))) == int(dispatched)
        if case in ("ordinary", "non_character", "fixed", "missing_price", "zero", "negative", "minimum"):
            assert not state.clicks

    @pytest.mark.parametrize("case", ("success", "inserted", "held", "stage", "disabled", "currency", "unknown",
                                       "price", "column", "balance", "dedup", "limit"))
    def test_rail_entry_and_independent_exchange(self, monkeypatch, world, case):
        self.war.enable_rail_shop = case != "disabled"
        team = board(stage="2-4")
        point = (480, 276)
        first = page(Page.BOARD, stage=team.stage, rail_entry=lambda: Label("打开商店", point))
        launch = Frame(CANVAS, labels(*RAIL_HEADER, ("详情", 1056, 442), ("星穹列车，跃迁！", 1011, 380),
                                      ("0", 1137, 380), ("0", 637, 109)))
        inserted = page(Page.CHOICE, stage=team.stage)
        offer = model.RailOffer(1, "轮滑鞋", 10, (770, 380))
        def catalog(balance):
            return page(Page.RAIL_SHOP, stage=team.stage, rail_catalog_ready=lambda: True,
                        rail_catalog=model.RailCatalog("开拓力", balance, (offer,)))
        def click(s, p):
            if p == point:
                assert (team.stage, "开拓商店查看") in self.war.deferred_operations
                s.frame = inserted if case == "inserted" else launch
            elif p == (1011, 380):
                s.frame = catalog(100)
            elif p == offer.point:
                s.frame = catalog(None if case == "unknown" else s.frame.rail_catalog.balance - 10)
            else:
                assert p == (12, 12)
                s.frame = first
        state = drive(monkeypatch, world, first, click)
        snapshots = []
        def choose(s):
            assert s.gold is None and not s.offers and s.rail_catalog.currency == "开拓力"
            snapshots.append(s.rail_catalog.balance)
            if case != "limit" and len(snapshots) > 1:
                return model.CloseShopAction()
            selected = replace(offer, price=9) if case == "price" else replace(offer, column=2) if case == "column" else offer
            return model.ExchangeRailOfferAction(team.stage, selected, "金币" if case == "currency" else "开拓力",
                                                  99 if case == "balance" else s.rail_catalog.balance)
        self.policy.decide_shop = choose
        if case == "held":
            self.war.held_deployment = (slot("front", 0, CORE), slot("bench", 0))
        if case == "dedup":
            self.war._rail_attempts.add((team.stage, offer.name, 100))
        action = model.OpenRailShopAction("2-7" if case == "stage" else team.stage, point)
        if case in ("held", "stage", "disabled"):
            with pytest.raises(task.CurrencyWarsUnavailable):
                self.war._execute_autonomous_prep(first, team, action)
            assert not state.clicks
            return
        opened = self.war._execute_autonomous_prep(first, team, action)
        with pytest.raises(task.CurrencyWarsUnavailable):
            self.war._execute_autonomous_prep(first, team, action)
        if case == "inserted":
            assert opened is inserted and not snapshots and len(state.clicks) == 1
            return
        if case in ("currency", "column", "price", "balance"):
            with pytest.raises(task.CurrencyWarsUnavailable):
                self.war._rail_shop(opened)
        else:
            assert self.war._rail_shop(opened) is first
        assert state.clicks.count((Page.RAIL_SHOP, offer.point)) == {"success": 1, "unknown": 1, "limit": 4}.get(case, 0)
        assert snapshots == {"success": [100, 90], "limit": [100, 90, 80, 70]}.get(case, [100])


    @pytest.mark.parametrize("case", ("late", "pending", "bound"))
    def test_sale_reports_known_gear_without_waiting_for_bag(self, monkeypatch, world, case):
        gear = ("翻飞之币", "光能电池") if case == "bound" else ("光能电池",)
        name = "赛飞儿" if case == "bound" else "白露"
        card = slot("bench", 0, replace(BAILU, name=name, equipment=len(gear)))
        team = board(card)
        first = page(Page.BOARD, stage=team.stage, gold=team.gold, capacity=(2, 3),
                     slot_occupied=lambda p: p == card.point, inventory_equipment=lambda: ())
        detail = page(Page.DETAIL, ("出售", 1780, 915), stage=team.stage, preparation_banner=False, shop_open=False,
                      employee_name=lambda **kw: name, sell_price=2, employee_deployment_locked=lambda: False,
                      equipped_names=lambda: gear)
        pending = page(Page.BOARD, stage=team.stage, shop_open=False, gold=18,
                       slot_occupied=lambda p: False, inventory_equipment=lambda: ())
        returned = page(Page.BOARD, stage=team.stage, shop_open=False, gold=18,
                        slot_occupied=lambda p: False, inventory_equipment=lambda: (((100, 200), "光能电池"),))
        def capture(s):
            if s.frame is pending and world.now[0] > 1.8 and case != "pending":
                s.frame = returned
        state = drive(monkeypatch, world, first,
                      lambda s, p: setattr(s, "frame", detail if p == card.point else pending), capture)
        action = model.SellUnitAction(card, allow_equipped=True, inherit_to="瓦尔特")
        self.war._remember_autonomous_worn(card, gear)
        assert self.war._execute_autonomous_prep(first, team, action) is pending
        assert not self.war.reserve_sales
        assert "16→18金" in self.war._run_log.last_trade
        self.policy.record_sale.assert_called_once_with(name, "瓦尔特", ("光能电池",))
        assert state.clicks.count((Page.DETAIL, (1780, 915))) == 1

    def test_paid_read_timeout_cannot_trigger_button_retry(self, world, monkeypatch):
        first = self.xp()
        team = board(level=8, used=8, capacity=8, exp=first.experience, gold=20)
        def capture(s):
            if s.keys and world.now[0] > 10:
                raise task.CurrencyWarsReadTimeout("截图超时")
        state = drive(monkeypatch, world, first, after_capture=capture)
        with pytest.raises(task.CurrencyWarsReceiptInterrupted, match="截图超时"):
            self.war._buy_exp(first, team, 4, action=model.BuyExpAction(quoted_price=4, allow_retry_once=True))
        assert len(state.keys) == 1 and not state.clicks
        self.policy.record_experience.assert_not_called()

    @pytest.mark.parametrize("spent", (False, True))
    def test_exp_first_payment_counted_before_second_unconfirmed(self, monkeypatch, world, spent):
        first = self.xp()
        team = board(level=8, used=8, capacity=8, exp=first.experience, gold=20)
        partial = self.xp(16, (8, 12))
        self.war.experience_top_ups[team.stage] = int(spent)
        state = drive(monkeypatch, world, first)
        world.auto.press_key.side_effect = lambda k: (state.keys.append(k), setattr(state, "frame", partial))
        self.war.shop_catalog = model.ShopCatalog(team.stage, (), 2, 0)
        with pytest.raises(task.CurrencyWarsUnavailable, match="经验"):
            self.war._buy_exp(first, team, 4, action=model.BuyExpAction(2, quoted_price=4, budget=8))
        assert len(state.keys) == 2 and not state.clicks
        assert self.war.experience_top_ups[team.stage] == int(spent)
        assert self.war.shop_catalog is None
        self.policy.record_experience.assert_called_once_with(model.ExperienceReceipt(
            team.stage, 4, 4, 1, 8, 8, 8, (8, 12), before=team, gold_after=16, gain=4, page=Page.BOARD))

    @pytest.mark.parametrize("level,per,price,active,paid,allowed", [
        (9, 5, 4, True, 5, True), (8, 5, 4, False, 5, False),
        (8, 4, 5, True, 5, True), (8, 4, 5, True, 6, False),
        (7, 4, 4, True, 5, False), (6, 4, 4, False, 4, True),
    ])
    def test_exp_per_payment_effects(self, monkeypatch, world, level, per, price, active, paid, allowed):
        self.war.enemy_affixes = replace(self.war.enemy_affixes, active=("成长的烦恼",) if active else ())
        first = self.xp(exp=(0, 24), level=level, price=price)
        team = board(level=level, exp=first.experience, used=8, capacity=8, gold=20)
        state = drive(monkeypatch, world, first)
        def press(key):
            state.keys.append(key)
            n = len(state.keys)
            state.frame = self.xp(20-n*paid, (n*per, 24), level, price=price)
        world.auto.press_key.side_effect = press
        action = model.BuyExpAction(2, quoted_price=price, budget=10, allow_single_extra_gold=True)
        if allowed:
            observed = self.war._buy_exp(first, team, price, action=action)
            assert observed.gold == 20 - paid * 2
            assert self.policy.record_experience.call_count == 2
            assert [call.args[0].exp for call in self.policy.record_experience.call_args_list] == [
                (per, 24), (per * 2, 24)]
        else:
            with pytest.raises(task.CurrencyWarsUnavailable):
                self.war._buy_exp(first, team, price, action=action)
            assert state.keys == ["f"]
            self.policy.record_experience.assert_not_called()

    def test_automatic_shop_batch_distinguishes_restock_from_replacement(self, monkeypatch):
        stage = "1-3"
        first = model.Offer("白露", 3, (470, 192), 0)
        second = model.Offer("流萤", 2, (650, 192), 1)
        self.war.autonomous_shop_unavailable[stage] = {2}
        self.war.autonomous_catalog_misses[stage, 0] = 3
        monkeypatch.setattr(self.war, "_shop_columns", lambda f, offers: (frozenset({3, 4}), (), frozenset({2})))
        for offers in ((first, second), (replace(first, name="灵砂"), second)):
            frame = self.shop_frame(*offers)
            actual = self.war._read_shop_batch(frame, stage, 0)[0]
            self.war._remember_catalog(frame, stage, actual, 0)
            assert self.war.shop_catalog.offers == offers
            assert self.war.autonomous_shop_unavailable[stage] == {2}
            assert self.war.autonomous_catalog_misses[stage, 0] == 3
        self.war.shop_catalog = None
        self.war._read_shop_batch(self.shop_frame(first, replace(second, name="花火")), stage, 0)
        assert self.war.autonomous_shop_unavailable[stage] == set()
        assert self.war.autonomous_catalog_misses[stage, 0] == 1

    def test_exp_one_authorized_press_need_not_cover_level(self, monkeypatch, world):
        first = self.xp(gold=4)
        team = board(level=8, used=8, capacity=8, exp=first.experience, gold=4)
        state = drive(monkeypatch, world, first)
        world.auto.press_key.side_effect = lambda _: setattr(state, "frame", self.xp(0, (8, 12)))
        updated = self.war._buy_exp(first, team, 4, action=model.BuyExpAction(quoted_price=4, budget=4))
        assert updated.experience == (8, 12)

    def test_pending_move_requires_actual_landing_before_decision(self, monkeypatch):
        first, target = slot("bench", 0, CORE), slot("front", 0)
        before = board(first, target)
        frame = page(Page.BOARD, stage=before.stage)
        def move(*args, **kwargs):
            self.war._mark_move_dispatched()
            raise task.CurrencyWarsReceiptTimeout("未确认落位")
        monkeypatch.setattr(self.war, "_move", Mock(side_effect=move))
        monkeypatch.setattr(self.war, "_stable_preparation", lambda *_: frame)
        actual = facts.after_move(before, first, target)
        monkeypatch.setattr(self.war, "_read_board", Mock(side_effect=[task.CurrencyWarsReadTimeout("中断"), (frame, actual)]))
        with pytest.raises(task.CurrencyWarsMoveUnconfirmed):
            self.war._execute_autonomous_prep(frame, before, model.MoveUnitAction(first, target))
        assert self.war._pending_move_check
        assert self.war._play_step(frame) is frame
        assert self.war._read_board.call_count == 2
        assert self.war._pending_move_check is None and self.war._move.call_count == 1
        assert self.war.preparation_progress == 1

    @pytest.mark.parametrize("landed", (True, False))
    def test_overflow_move_resumes_the_same_two_checks(self, monkeypatch, landed):
        source, target = slot("bench", 0, CORE), slot("front", 0)
        team = board(source, target)
        full = page(Page.BENCH_FULL, stage=team.stage, capacity=(team.used, team.capacity))
        def drag(*args, **kwargs):
            self.war._mark_move_dispatched()
            raise task.CurrencyWarsReceiptTimeout("腾位回执超时")
        monkeypatch.setattr(self.war, "_move", Mock(side_effect=drag))
        monkeypatch.setattr(self.war, "_stable_preparation", lambda *_: full)
        after = facts.after_move(team, source, target) if landed else None
        reads = [task.CurrencyWarsReadTimeout("读盘中断"), (full, after)]
        monkeypatch.setattr(self.war, "_read_board", Mock(side_effect=reads))
        with pytest.raises(task.CurrencyWarsMoveUnconfirmed):
            self.war._deploy_move(full, team, (source, target), action=model.MoveUnitAction(source, target))
        assert self.war._pending_move_check.checks == 1
        if landed:
            assert self.war._play_step(full) is full
            assert not self.war._pending_move_check and self.war.preparation_progress == 1
        else:
            with pytest.raises(task.CurrencyWarsUnavailable, match="无法核实落点"):
                self.war._play_step(full)
        assert self.war._move.call_count == 1 and self.war._read_board.call_count == 2

    def test_blocked_gold_not_swept_until_vacant(self, monkeypatch, world):
        center = (1410, 230)
        frame = page(Page.BOARD, stage="1-3", large_gold_orbs=(center,), reward_orbs=lambda **_: (center,),
                     bench_slots=lambda: (slot("bench", 0, CORE),))
        self.war.blocked_orbs[frame.stage] = [center]
        monkeypatch.setattr(self.war, "_free_reward_slot", Mock(return_value=frame))
        assert self.war._gather(frame) is frame
        self.war._free_reward_slot.assert_called_once_with(frame, optional=True)
        world.auto.drag_mouse.assert_not_called()


    @pytest.mark.parametrize(("difficulty", "mode", "rounds"), (
        (registry.PROMOTION_CAP_DIFFICULTY, "overclock", 12),
    ))
    def test_rank_adjustment_limit(self, monkeypatch, world, difficulty, mode, rounds):
        self.war.mode = mode
        def rank_frame(level):
            return page(Page.RANK, ("开始对局", 1680, 965), rank_mode=mode, enemy_rank=level)
        frame = rank_frame(60)
        drive(monkeypatch, world, frame)
        # 每一轮均有下降，但一直未到指定档，不能以有进展为由突破上限。
        lower = Mock(side_effect=lambda f, *args, **kw: rank_frame(f.enemy_rank - 1))
        monkeypatch.setattr(self.war, "_action", lower)
        with pytest.raises(task.CurrencyWarsReadTimeout, match="上限"):
            self.war._select_rank(frame, difficulty)
        assert lower.call_count == rounds

    def test_active_shop_requires_matching_board_before_any_input(self, world):
        team = board()
        frame = page(Page.BOARD, stage="1-2", active_reward_node=False)
        with pytest.raises(task.CurrencyWarsUnavailable, match="棋盘"):
            self.war._run_autonomous_shop(frame, team)
        world.auto.click_element_with_pos.assert_not_called()

    def test_special_sale_is_protected_even_at_commit(self, world):
        special = slot("bench", 0, replace(CORE, name="星神★阿哈", stars=1))
        frame = page(Page.BOARD, stage="1-3")
        assert self.war._force_sell_reserve(frame, special) == (frame, False)
        world.auto.click_element_with_pos.assert_not_called()


@pytest.mark.parametrize("world", [HIGH_HERTA], indirect=True)
class TestPhase3B:
    @pytest.fixture(autouse=True)
    def runner(self, world, monkeypatch):
        from tasks.weekly.currency_wars_strategies._autonomous import AutonomousRunner
        self.war = world.war = AutonomousRunner()
        self.war.mode = "normal"
        self.policy = self.war.autonomous_strategy = SimpleNamespace(
            record_equipment_progress=Mock(), record_emblem_receipt=Mock(),
            record_disassembly=Mock(return_value=None), record_equipped=Mock(),
            record_consumable=Mock(), record_equipment_reward=Mock(), record_battle_health=Mock(),
            record_node_result=Mock(return_value=None), mark_battle=Mock(), mark_reward_node=Mock(return_value=None),
            record_supply_board=Mock(), record_investment=Mock(),
            should_read_equipment=lambda *_: True,
            decide_inventory_equip=Mock(), decide_dialog=Mock(), decide_battle=Mock(),
            decide_halo_target=Mock(), decide_halo_option=Mock(), record_halo_selection=Mock(),
            allow_halo_replacement=Mock(return_value=True), record_halo_refresh=Mock(), record_worn_halo=Mock(),
            record_halo_replacement=Mock())
        self.owner = slot("front", 0, CORE)
        self.team = self.war.last_board = board(self.owner)
        self.a, self.b = (1766, 248), (1844, 325)
        monkeypatch.setitem(model.S2_RECIPES, ("甲", "乙"), "丙")
        self.world, self.patch = world, monkeypatch
        monkeypatch.setattr(self.war, "_emit_autonomous_trace", Mock())

    def screen(self, items=(), count=0, **kw):
        cells = tuple(model.InventoryCell(point, True, name, False, True) for point, name in items)
        props = dict(stage=self.team.stage, capacity=(2, 3), inventory_cells=cells,
                     inventory_equipment=lambda: items, card_equipment=lambda _: count,
                     slot_portrait_matches=lambda *_: True, slot_occupied=lambda _: True,
                     locked_bench_slots=set(), black_hole_slots=set(), card_stars=lambda s, **_: s.unit.stars,
                     same_inventory_item=lambda *_: True, equipment_refused=lambda: False,
                     field_equipment=lambda s: ("原装",) * count, inventory_craft_buttons=None,
                     board_advance=Label("出战", (1630, 968)), squad_health=75, active_reward_node=False,
                     disassembly_tool=lambda: None, smelting_furnace=None, reforge_charges=None,
                     same_control=lambda *_: True, s2_consumables=(), shop_open=False)
        return page(Page.BOARD, **(props | kw))

    def inputs(self, frame, *results):
        state = drive(self.patch, self.world, frame)
        self.drags = []
        queue = iter(results)

        def drag(f, start, end, *, before_drag, mark_sent, **kwargs):
            self.drags.append((start, end))
            mark_sent()
            before_drag()
            state.frame = next(queue)
            return True

        self.patch.setattr(self.war, "_drag", drag)
        return state

    def test_autonomous_runners_share_equipment_and_battle_observation(self, world):
        war = self.war
        assert all((war.track_supply, war.verify_gear_icons, war.read_inventory_cells,
                    war.decide_mentor, war.track_battle_health, war.allow_partial_shop))
        war.frame = self.screen()
        war._mark_battle_entry()
        self.policy.mark_battle.assert_not_called()
        assert war._pending_health.hp_before == 75

    @pytest.mark.parametrize("strategy", [HIGH_HERTA, registry.HIGH_FIREFLY])
    @pytest.mark.parametrize("case", ["blink", "flags", "conflict", "source", "stars", "missing", "moved"])
    def test_first_wear_checks_authorized_cell_and_owner(self, strategy, case):
        self.war = self.world.war = registry.load_strategy(strategy).RUNNER()
        self.war.autonomous_strategy = self.policy
        items = ((self.a, "甲"), (self.b, "乙"))
        initial = self.screen(items)
        latest = self.screen(items)
        a, b = latest.inventory_cells
        if case == "blink":
            b = replace(b, item=None)
        elif case == "flags":
            b = replace(b, advanced=True, comparable=False)
        elif case == "conflict":
            b = replace(b, item="丙")
        elif case == "source":
            a = replace(a, item=None)
        elif case == "moved":
            b = replace(b, point=(1844, 402))
        elif case in ("stars", "missing"):
            latest.card_stars = lambda *args, **kw: None if case == "missing" else 3
        latest.inventory_cells = (a, b)
        applied = self.screen(items[1:], 1)
        state = self.inputs(initial, applied)
        state.frame = latest
        action = model.EquipInventoryItemAction(self.owner, "甲", self.a)
        if case in ("blink", "flags"):
            assert self.war._equip_directed(initial, self.team, action, ()) is applied
            assert self.drags == [(self.a, self.owner.point)]
        else:
            with pytest.raises(task.CurrencyWarsActionUnready):
                self.war._equip_directed(initial, self.team, action, ())
            assert not self.drags

    @pytest.mark.parametrize("fault", ["unknown", "changed_owner", "budget", "all_unsent", "wrong_item", "stale"])
    def test_authorized_unsent_review_never_repeats_unknown_drag_or_changes_target(self, fault):
        initial = self.screen(((self.a, "甲"), (self.b, "乙")))
        state = self.inputs(initial)
        if fault in ("all_unsent", "wrong_item"):
            def observe():
                state.frame = self.war.frame = self.screen(((self.a, "甲"), (self.b, "乙")))
                return state.frame

            self.patch.setattr(self.war, "_observe", observe)
        action = model.EquipInventoryItemAction(self.owner, "甲", self.a, same_owner_refit=True, unsent_reviews=5)
        self.policy.decide_inventory_equip.return_value = action
        wear = Mock()
        self.patch.setattr(self.war, "_wear_from_cell", wear)
        if fault == "unknown":
            wear.return_value = (initial, model.EmblemResult.UNKNOWN, "派发后无回执")
            with pytest.raises(task.CurrencyWarsUnavailable, match="停止重复拖动"):
                self.war._run_autonomous_inventory_equip(initial, self.team)
            assert wear.call_count == 1 and not self.war._paused_wears
            return
        wear.side_effect = task.CurrencyWarsActionUnready("原穿戴未核实")
        if fault == "changed_owner":
            initial.slot_portrait_matches = lambda *_: False
        elif fault == "budget":
            self.war.autonomous_steps[self.team.stage] = task.MAX_AUTONOMOUS_STEPS - 2
        elif fault == "wrong_item":
            self.policy.decide_inventory_equip.side_effect = [action, replace(action, item="乙", source_cell=self.b)]
        assert self.war._run_autonomous_inventory_equip(initial, self.team) is self.war.frame
        assert wear.call_count == (6 if fault == "all_unsent" else 1)
        self.policy.record_equipped.assert_not_called()
        assert action.key in self.war._unavailable_equipment(self.team.stage, ())
        assert action.key not in self.war._unavailable_equipment("新节点", ())
        assert not self.drags

    def test_unsent_wear_replans_once_and_isolates_one_item(self):
        initial = self.screen(((self.a, "甲"), (self.b, "乙")))
        action = model.EquipInventoryItemAction(self.owner, "甲", self.a)
        other = model.EquipInventoryItemAction(self.owner, "乙", self.b)
        applied = self.screen(((self.a, "甲"),), 1)
        self.inputs(initial, applied)
        original = self.war._wear_from_cell
        def wear(frame, team, request, gear):
            if request.item == "甲":
                raise task.CurrencyWarsActionUnready("穿戴未派发")
            return original(frame, team, request, gear)
        self.patch.setattr(self.war, "_wear_from_cell", wear)
        self.policy.decide_inventory_equip.side_effect = [action, action, other, model.SkipEquipAction()]
        for _ in range(2):
            assert self.war._run_autonomous_inventory_equip(initial, self.team) is initial
        assert self.war._run_autonomous_inventory_equip(initial, self.team) is applied
        states = [c.args[0] for c in self.policy.decide_inventory_equip.call_args_list]
        assert [action.key in s.unavailable_actions for s in states] == [False, False, True, True]
        assert self.drags == [(self.b, self.owner.point)]
        assert (self.team.stage, "配装") not in self.war.deferred_operations

    @pytest.mark.parametrize("fault", ["none", "holder", "copies", "change", "stars"])
    def test_missing_stars_require_same_confirmed_card(self, fault):
        owner = self.owner
        name = owner.unit.name
        frame = self.screen(card_stars=lambda *args, **kw: 1 if fault == "stars" else None)
        face = frame.slot_mark(owner.point)
        self.war.slot_cache[owner.zone, owner.index] = task.SlotIdentity(
            cv2.resize(face, (12, 12)).astype(np.int16), "乙" if fault == "holder" else name,
            False, face, owner.unit.stars)
        self.war._star_history[name] = {owner.point: owner.unit.stars}
        self.war.confirmed_copies[name] = 1 if fault == "copies" else 3
        if fault == "change":
            self.war._changed_copies.add(name)
        assert self.war._same_equipment_owner(frame, self.team, owner, face, review=True) == (fault == "none")
        assert not self.war._same_equipment_owner(frame, self.team, owner, face)

    def test_unread_wrench_does_not_consume_retry_or_pause_all_equipment(self):
        owner = slot("front", 0, replace(CORE, equipment=1))
        tool = (1700, 163)
        frame = self.screen(count=1, disassembly_tool=lambda: tool, wrench_charges=lambda _: None)
        self.inputs(frame)
        action = model.DisassembleAction(owner, tool_point=tool)
        for exhausted in (False, True):
            assert self.war._execute_autonomous_prep(frame, board(owner), action) is frame
            assert ((frame.stage, f"拆装:{owner.point}") in self.war.deferred_operations) == exhausted
        assert (frame.stage, "配装") not in self.war.deferred_operations
        assert not self.drags and not self.war._pending_equipment
        self.policy.record_disassembly.assert_not_called()

    @pytest.mark.parametrize("offset, remaining, ok", [(5, 2, True), (6, 2, False), (0, None, False), (0, 1, False)])
    @pytest.mark.parametrize("strategy", [HIGH_HERTA, registry.HIGH_FIREFLY])
    def test_first_wrench_tolerates_animation_but_checks_tool(self, offset, remaining, ok, strategy):
        self.war = self.world.war = registry.load_strategy(strategy).RUNNER()
        self.war.autonomous_strategy = self.policy
        source = slot("front", 0, replace(CORE, equipment=1))
        tool = (1700, 163)
        initial = self.screen(count=1, disassembly_tool=lambda: tool, wrench_charges=lambda _: 2)
        latest = self.screen(count=1, disassembly_tool=lambda: (1700 + offset, 163),
                             wrench_charges=lambda _: remaining)
        latest.crop = lambda area: np.zeros_like(initial.crop(area))
        applied = self.screen(((self.a, "甲"),))
        state = self.inputs(initial, applied)
        state.frame = latest
        action = model.DisassembleAction(source, tool_point=tool)
        if ok:
            assert self.war._disassemble_authorized(initial, board(source), action) is applied
            assert len(self.drags) == 1
        else:
            with pytest.raises(task.CurrencyWarsActionUnready):
                self.war._disassemble_authorized(initial, board(source), action)
            assert not self.drags and not self.war._pending_equipment
            assert not self.war.deferred_operations

    def test_refit_reports_only_actual_receipts_after_an_unsent_wear(self):
        source = slot("front", 0, replace(CORE, equipment=2))
        tool = (1700, 163)
        initial = self.screen(count=2, disassembly_tool=lambda: tool, wrench_charges=lambda _: 2)
        self.war._remember_autonomous_worn(source, ("甲", "乙"))
        self.war._gear_marks[source.point] = initial.gear_icon_marks(source, 2)
        action = model.DisassembleAction(source, source, CORE.name, True, ("甲", "乙"), "refit", tool_point=tool)
        returned = self.screen(((self.a, "甲"), (self.b, "乙")))
        worn = self.screen(((self.b, "乙"),), 1)
        self.inputs(initial, returned, worn)
        assert self.war._execute_autonomous_prep(initial, board(source), action) is returned
        first = model.EquipInventoryItemAction(self.owner, "甲", self.a)
        assert self.war._equip_directed(returned, self.team, first, ()) is worn
        target = slot("front", 0, replace(CORE, equipment=1))
        second = model.EquipInventoryItemAction(target, "乙", self.b)
        self.war.last_board = board(target)
        self.war._recover_unsent_equipment(board(target), second, task.CurrencyWarsActionUnready("目标不稳"))
        lines = []
        self.patch.setattr(task.log, "info", lines.append)
        self.war._report_loadout_transfers(self.team.stage)
        assert len(self.drags) == 2 and self.policy.record_equipped.call_count == 1
        assert "核实返包('甲', '乙')" in lines[0] and "后续穿戴('甲',)" in lines[0]
        assert "穿戴1件" in lines[0] and "乙，目标不稳" in lines[0]

    def test_box_wait_for_real_return_and_reward_source(self):
        bench = slot("bench", 0, occupied=True)
        box = Label("开启", (bench.point[0], 930))
        initial = self.screen(((self.a, "甲"),), texts=lambda _: (box,), bench_slots=lambda: (bench,))
        dialog = page(Page.CHOICE, choice="武装箱", stage=None, gold=5, squad_health=None)
        self.patch.setattr(self.war, "_settled_box", lambda *_: (initial, box))
        def click(frame, locate, after, message, **kw):
            assert kw["attempts"] == 1 and kw["hold"] == task.BOX_HOLD
            kw["before_click"]()
            assert after(dialog)
            return dialog
        self.patch.setattr(self.war, "_click_to", click)
        assert self.war._open_box(initial, box) is dialog
        state = self.war._autonomous_dialog_snapshot(dialog)
        assert state.box_source == bench.point and state.inventory_items == ("甲",)
        assert self.war.preparation_progress == 0
        self.war._expect_reward_items(state, ("乙",))
        self.war._observe_autonomous_inventory(self.team.stage, ("甲", "乙"), ())
        assert not self.war._pending_reward_items

    @pytest.mark.parametrize("valid", [True, False])
    def test_icon_validation(self, valid):
        self.war.verify_gear_icons = True
        old, new = (object(),), (object(),)
        self.war._gear_marks[self.owner.point] = old
        f = self.screen(gear_icon_marks=lambda *_: new, worn_icons_match=Mock(return_value=valid))
        assert self.war._worn_matches(f, self.owner, ("甲",)) is valid
        f.worn_icons_match.assert_called_once_with(self.owner, new, old)
        self.war._forget_autonomous_worn(self.owner.point)
        assert not self.war._worn_matches(f, self.owner, ("甲",))

    @pytest.mark.parametrize("result", ["applied", "unchanged", "refused", "old", "unknown", "late", "bond"])
    def test_four_emblem_results(self, result):
        stock = ((self.a, "甲星徽"),)
        initial = self.screen(stock, equipment_refused=lambda: result == "old", active_bond_count=lambda _: 2)
        after = self.screen(stock, equipment_refused=lambda: result in ("old", "refused"))
        if result == "applied":
            after = self.screen((), 1)
        if result == "bond":
            after = self.screen((), 0, active_bond_count=lambda _: 3)
        if result == "unknown":
            after = self.screen((), 0)
        state = self.inputs(initial, after)

        def observe(**kwargs):
            if self.drags and result == "late" and self.world.now[0] >= 13:
                state.frame = self.screen((), 1)
            elif self.drags and result in ("unchanged", "old"):
                state.frame = self.screen(stock, equipment_refused=lambda: result == "old")
            self.war.frame = state.frame
            return state.frame
        self.patch.setattr(self.war, "_observe", observe)
        action = model.EquipInventoryItemAction(self.owner, "甲星徽", self.a, emblem=True,
                                                allow_retry_once=True)
        if result in ("unknown", "bond"):
            with pytest.raises(task.CurrencyWarsUnavailable, match="未知"):
                self.war._equip_directed(initial, self.team, action, ())
        else:
            self.war._equip_directed(initial, self.team, action, ())
        expected = dict(unchanged="UNCHANGED", old="UNCHANGED", refused="REFUSED", unknown="UNKNOWN", bond="UNKNOWN")
        self.policy.record_emblem_receipt.assert_called_once()
        receipt = self.policy.record_emblem_receipt.call_args.args[0]
        assert receipt.result.name == expected.get(result, "APPLIED")
        assert receipt.target == self.owner and receipt.item == action.item and receipt.stage == self.team.stage
        assert self.drags == [(self.a, self.owner.point)] * (2 if result in ("unchanged", "old") else 1)
        assert self.war.preparation_progress == int(receipt.result == model.EmblemResult.APPLIED)

    @pytest.mark.parametrize(("acceptance", "count", "after_count"), (
        ("CHIP", 3, 3), ("DICE", 0, 3), ("LAST_BASIC", 2, 3), (None, 1, 2),
    ))
    def test_equipment_acceptance(self, acceptance, count, after_count):
        mode = model.EquipAcceptance[acceptance] if acceptance else None
        name = next(iter(model.BASIC)) if acceptance == "LAST_BASIC" else {"CHIP": "破解芯片", "DICE": "随便骰子"}.get(acceptance, "甲")
        owner = replace(self.owner, unit=replace(CORE, equipment=count))
        initial = self.screen(((self.a, name or None),), count)
        after = self.screen((), after_count)
        self.inputs(initial, after)
        worn = ("原装",) * count
        action = model.EquipInventoryItemAction(owner, name, self.a, mode, worn)
        self.war._gear_marks[owner.point] = initial.gear_icon_marks(owner, count)
        assert self.war._equip_directed(initial, board(owner), action, worn) is after
        assert len(self.drags) == 1
        assert self.war.preparation_progress == 1

    @pytest.mark.parametrize("problem", ["unknown", "basic", "extra", "dice", "slot", "wrong_gear"])
    def test_directed_wear_rejects_missing_authority(self, problem):
        basic = next(iter(model.BASIC))
        mode = model.EquipAcceptance.LAST_BASIC
        owner = replace(self.owner, unit=replace(CORE, equipment=1))
        cells = ((self.a, basic),)
        if problem == "unknown":
            cells = ((self.a, None),)
            mode = None
        elif problem == "extra":
            cells += ((self.b, basic),)
        elif problem == "dice":
            cells = ((self.a, "乙"),)
            mode = model.EquipAcceptance.DICE
        elif problem == "basic":
            mode = None
        f = self.screen(cells, 1)
        if problem == "unknown":
            f.inventory_cells = (replace(f.inventory_cells[0], comparable=False),)
        action = model.EquipInventoryItemAction(owner, cells[0][1] or "", self.b if problem == "slot" else self.a,
                                                mode, ("原装",))
        with pytest.raises((task.CurrencyWarsUnavailable, task.CurrencyWarsActionUnready)):
            self.war._equip_directed(f, board(owner), action, ("不同" if problem == "wrong_gear" else "原装",))
        self.world.auto.drag_mouse.assert_not_called()

    @pytest.mark.parametrize(("remaining", "product", "confirmed", "accepted"), (
        ((), "丙", False, False), (("甲",), "丙", True, True), (("乙",), "丙", False, False),
        (("乙",), "垃圾袋", True, True), ((), "垃圾袋", False, False), (("甲", None), "替代", True, False),
        (("甲", "乙"), "丙", True, True), (("丁",), "替代", True, False), ((), "丁", True, False),
    ))
    def test_actual_product(self, remaining, product, confirmed, accepted):
        action = model.CraftEquipmentAction(("甲", "乙"), "丙")
        receipt = self.war._craft_receipt("1-3", action, task.Counter(action.ingredients),
                                          task.Counter((*remaining, product)), confirmed)
        assert bool(receipt) == accepted
        if accepted:
            assert receipt.gained == (product,) and len(receipt.consumed) == 2 - len(remaining)


    @pytest.mark.parametrize("lost_charge", [False, True])
    def test_wrench_retries_only_with_an_unchanged_tool_and_wearer(self, lost_charge):
        source = slot("front", 0, replace(CORE, equipment=1))
        tool = (1700, 163)
        action = model.DisassembleAction(source, tool_point=tool)
        initial = self.screen(count=1, disassembly_tool=lambda: tool, wrench_charges=lambda _: 2)
        waiting = self.screen(count=1, disassembly_tool=lambda: tool, wrench_charges=lambda _: 1 if lost_charge else 2)
        applied = self.screen(((self.a, "甲"),))
        self.inputs(initial, waiting, applied)
        if lost_charge:
            with pytest.raises(task.CurrencyWarsUnavailable, match="回执"):
                self.war._disassemble_authorized(initial, board(source), action)
            assert len(self.drags) == 1 and self.war._pending_equipment
            self.policy.record_equipment_progress.assert_not_called()
        else:
            assert self.war._disassemble_authorized(initial, board(source), action) is applied
            assert self.drags == [(tool, source.point)] * 2
            assert self.world.now[0] >= 4
            self.policy.record_equipment_progress.assert_called_once()

    def test_furnace_reentry_keeps_unknown_product_and_defers_only_smelting(self):
        tool = (1660, 160)
        item = "以太钻头"
        before = self.screen(((self.a, item),), smelting_furnace=tool, bench_slots=lambda: ())
        overlay = page(Page.DANCE, stage=self.team.stage)
        state = self.inputs(before, overlay)
        action = model.ReforgeItemAction(item, source_cell=self.a, furnace=tool, allow_icon_only=True)
        assert self.war._board_pair(before, self.team, action) is overlay
        assert self.war._pending_equipment
        state.frame = self.screen(((self.a, None),))
        start = self.world.now[0]
        assert self.war._settle_equipment(state.frame) is state.frame
        assert self.world.now[0] - start >= 6
        assert self.war._pending_equipment is None and self.war.preparation_progress == 0
        assert self.war.deferred_operations == {(self.team.stage, "冶炼")}
        with pytest.raises(task.CurrencyWarsActionUnready):
            self.war._board_pair(before, self.team, action)
        assert self.drags == [(tool, self.a)]
        self.policy.record_equipment_progress.assert_not_called()

    @pytest.mark.parametrize("purpose", ["upgrade", "refit", "transfer", "reclaim"])
    def test_disassemble_waits_for_all_items(self, purpose):
        source = slot("bench" if purpose == "reclaim" else "front", 0, replace(CORE, equipment=2))
        target = (source if purpose == "refit" else None if purpose == "reclaim" else
                  slot("bench", 1, replace(CORE if purpose == "upgrade" else FILLER, stars=3, equipment=0)))
        team = board(source, target) if target and target != source else board(source)
        self.war._remember_autonomous_worn(source, ("甲", "甲"))
        action = model.DisassembleAction(source, target, target.unit.name if target else None,
                                         purpose == "refit", ("甲", "甲"), purpose, tool_point=(1700, 163))
        initial = self.screen(disassembly_tool=lambda: (1700, 163), wrench_charges=lambda t: 2,
                              card_equipment=lambda s: s.unit.equipment)
        self.war._gear_marks[source.point] = initial.gear_icon_marks(source, 2)
        partial = self.screen(((self.a, "甲"),))
        complete = self.screen(((self.a, "甲"), (self.b, "甲")))
        state = self.inputs(initial, partial)
        def observe(**kw):
            if self.world.now[0] >= 1.5:
                self.policy.record_disassembly.assert_not_called()
                state.frame = complete
            self.war.frame = state.frame
            return state.frame
        self.patch.setattr(self.war, "_observe", observe)
        assert self.war._execute_autonomous_prep(initial, team, action) is (complete if target else partial)
        assert len(self.drags) == 1 and self.war.preparation_progress == 1
        assert self.war._pending_equipment is None
        if target:
            self.policy.record_disassembly.assert_called_once_with(target.unit.name, ("甲", "甲"))

    def test_wrench_reserve_and_halo_sale_block(self):
        donor = slot("bench", 0, replace(CORE, equipment=1, has_halo=True))
        target = slot("front", 0, replace(FILLER, equipment=0))
        self.war._remember_autonomous_worn(donor, ("甲",))
        action = model.DisassembleAction(donor, target, target.unit.name, expected_worn=("甲",),
                                         purpose="transfer", min_charges=2, tool_point=(1600, 168))
        f = self.screen(disassembly_tool=lambda: (1600, 168), wrench_charges=lambda t: 1)
        with pytest.raises(task.CurrencyWarsActionUnready, match="扳手"):
            self.war._disassemble_authorized(f, board(donor, target), action)
        with pytest.raises(task.CurrencyWarsUnavailable, match="供体"):
            self.war._sell_reserve(f, donor, allow_equipped=True, inherit_to=target.unit.name)
        self.world.auto.click_element_with_pos.assert_not_called()

    def test_inconsistent_craft_order_is_not_dispatched(self):
        initial = self.screen(((self.a, "甲"), (self.b, "乙")))
        self.inputs(initial)
        wrong = model.CraftEquipmentAction(("甲", "乙"), "错误成品", (self.a, self.b))
        self.war._board_pair(initial, self.team, wrong)
        assert not self.drags and self.war._pending_equipment is None

    def test_wrong_preview_cancel_reverse_once_pending_confirmation(self):
        stock = ((self.a, "甲"), (self.b, "乙"))
        action = model.CraftEquipmentAction(("甲", "乙"), "丙", (self.a, self.b))
        initial = self.screen(stock)
        buttons = ((1500, 560), (1700, 560))
        wrong = page(Page.INVENTORY_CRAFT, stage=self.team.stage, inventory_craft_buttons=buttons,
                     synthesis_materials=("乙", "乙"))
        right = page(Page.INVENTORY_CRAFT, stage=self.team.stage, inventory_craft_buttons=buttons,
                     synthesis_materials=("乙", "甲"))
        overlay = page(Page.DANCE, stage=self.team.stage)
        state = self.inputs(initial, wrong, right)
        def click(point, **kw):
            state.clicks.append(point)
            state.frame = initial if point == buttons[0] else overlay
            return True
        self.world.auto.click_element_with_pos.side_effect = click
        assert self.war._board_pair(initial, self.team, action) is overlay
        assert self.drags == [(self.a, self.b), (self.b, (1723, 248))]
        assert state.clicks == list(buttons)
        self.policy.record_equipment_progress.assert_not_called()
        with pytest.raises(task.CurrencyWarsUnavailable):
            self.war._board_pair(initial, self.team, action)
        after = self.screen(((self.b, "垃圾袋"), (self.a, "甲")))
        assert self.war._settle_equipment(after) is after
        receipt = self.policy.record_equipment_progress.call_args.args[0]
        assert receipt.consumed == ("乙",) and receipt.gained == ("垃圾袋",)

    @pytest.mark.parametrize("product", ["丙", "垃圾袋", None])
    def test_late_craft_is_counted_only_at_final_settlement(self, product):
        initial = self.screen(((self.a, "甲"), (self.b, "乙")))
        action = model.CraftEquipmentAction(("甲", "乙"), "丙", (self.a, self.b))
        prompt = page(Page.INVENTORY_CRAFT, stage=self.team.stage,
                      inventory_craft_buttons=((1500, 560), (1700, 560)), synthesis_materials=("甲", "乙"))
        state = self.inputs(initial, prompt)
        sent = []
        def click(point, **kw):
            sent.append(self.world.now[0])
            return True
        def observe(**kw):
            if sent:
                item = product if self.world.now[0] - sent[0] >= 6.5 else None
                state.frame = self.screen(((self.a, item),))
            self.war.frame = state.frame
            return state.frame
        self.world.auto.click_element_with_pos.side_effect = click
        self.patch.setattr(self.war, "_observe", observe)
        journal = self.war._run_log
        journal.stage_changed(self.team.stage)
        journal.plan("配装", action)
        self.war._board_pair(initial, self.team, action)
        assert len(sent) == len(self.drags) == 1
        assert not journal.late_crafts and not journal.pending_inputs
        assert journal.total["操作异常"] == int(product is None)
        assert journal.total["合成迟到确认"] == int(product is not None)
        assert self.policy.record_equipment_progress.call_count == int(product is not None)
        if product:
            assert self.policy.record_equipment_progress.call_args.args[0].gained == (product,)
        else:
            assert self.war._recipe_attempts[self.team.stage, "丙"].pending_receipt

    @pytest.mark.parametrize("reforge", [False, True])
    def test_changed_cell_requests_fresh_strategy_authorization_before_drag(self, reforge):
        item = "光能电池" if reforge else "光速螺旋桨"
        tool = (1660, 160)
        original = self.screen(((self.a, item),), smelting_furnace=tool)
        moved = self.screen(((self.b, item),), smelting_furnace=tool)
        self.inputs(original)
        def decide(snapshot):
            point = snapshot.inventory_cells[0].point
            if reforge:
                return model.ReforgeItemAction(item, source_cell=point, furnace=tool, allow_icon_only=True)
            return model.EquipInventoryItemAction(self.owner, item, source_cell=point)
        self.policy.decide_inventory_equip.side_effect = decide
        planned = []
        def execute(frame, team, action, *args):
            planned.append(action.source_cell)
            if frame is original:
                self.war.frame = moved
                raise task.CurrencyWarsActionUnready("原格已变化")
            return frame
        self.patch.setattr(self.war, "_board_pair" if reforge else "_equip_directed", execute)
        assert self.war._run_autonomous_inventory_equip(original, self.team) is moved
        assert planned == [self.a, self.b]
        assert self.policy.decide_inventory_equip.call_count == 2 and not self.drags

    def test_reforge_missing_charge_pauses_only_furnace_before_dispatch(self):
        item = "以太钻头"
        tool = (1660, 160)
        initial = self.screen(((self.a, item),), smelting_furnace=tool, bench_slots=lambda: ())
        self.inputs(initial)
        self.policy.decide_inventory_equip.return_value = model.ReforgeItemAction(
            item, source_cell=self.a, furnace=tool, min_charges=2)
        self.patch.setattr(self.war, "_stable_preparation", Mock(return_value=initial))
        assert self.war._run_autonomous_inventory_equip(initial, self.team) is initial
        self.war._stable_preparation.assert_called_once_with(self.team.stage, "冶炼")
        assert (self.team.stage, "冶炼") in self.war.deferred_operations
        assert (self.team.stage, "配装") not in self.war.deferred_operations
        assert self.war._equipment_facts(initial)["furnace"] == tool
        assert self.war._equipment_facts(initial)["reforge_deferred"]
        assert not self.drags and not self.war._pending_equipment
        self.policy.record_equipment_progress.assert_not_called()

    @pytest.mark.parametrize("charge_point", [(1845, 161), (1768, 161), None])
    def test_furnace_centers_may_differ_only_within_one_slot(self, charge_point):
        a, b = sorted(model.BASIC)[:2]
        tool = (1846, 157)
        initial = self.screen(((self.a, a),), smelting_furnace=tool, bench_slots=lambda: (),
                              reforge_tool=lambda: charge_point, reforge_charges=2)
        after = self.screen(((self.a, b),), reforge_charges=1)
        self.inputs(initial, after)
        action = model.ReforgeItemAction(a, source_cell=self.a, furnace=tool)
        if charge_point == (1845, 161):
            assert self.war._board_pair(initial, self.team, action) is after
            assert self.drags == [(tool, self.a)]
            assert self.policy.record_equipment_progress.call_args.args[0].gained == (b,)
        else:
            with pytest.raises(task.CurrencyWarsActionUnready, match="余次定位"):
                self.war._board_pair(initial, self.team, action)
            assert not self.drags and not self.war._pending_equipment

    @pytest.mark.parametrize("authorized", [False, True])
    def test_icon_furnace_needs_authorization(self, authorized):
        a, b = sorted(model.BASIC)[:2]
        tool = (1660, 160)
        initial = self.screen(((self.a, a),), smelting_furnace=tool, bench_slots=lambda: ())
        after = self.screen(((self.a, b),))
        self.inputs(initial, after)
        action = model.ReforgeItemAction(a, source_cell=self.a, furnace=tool, allow_icon_only=authorized)
        if not authorized:
            with pytest.raises(task.CurrencyWarsActionUnready, match="炉位"):
                self.war._board_pair(initial, self.team, action)
            assert not self.drags
        else:
            assert self.war._board_pair(initial, self.team, action) is after
            assert self.drags == [(tool, self.a)]
            assert self.policy.record_equipment_progress.call_args.args[0].gained == (b,)

    @pytest.mark.parametrize("increase", [0, 1, 3])
    def test_projector_requires_plus_one(self, increase):
        tool = model.Consumable(model.PROJECTORS[0], self.a, 1)
        action = model.UseConsumableAction(tool.name, self.owner)
        team = board(self.owner, slot("bench", 0))
        initial = self.screen(s2_consumables=(tool,), slot_occupied=lambda p: p == self.owner.point)
        after = self.screen(slot_occupied=lambda p: p == self.owner.point or bool(increase),
                            card_stars=lambda s, **kw: 2 if s.unit or increase == 3 else 1)
        self.inputs(initial, after)
        if increase != 1:
            with pytest.raises(task.CurrencyWarsReceiptTimeout):
                self.war._use_autonomous_consumable(initial, team, action)
            with pytest.raises(task.CurrencyWarsUnavailable):
                self.war._use_autonomous_consumable(initial, team, action)
            self.policy.record_consumable.assert_not_called()
        else:
            assert self.war._use_autonomous_consumable(initial, team, action) is after
            self.policy.record_consumable.assert_called_once_with(action)
        assert len(self.drags) == 1

    def test_reward_attached_to_consumable_target(self):
        tool = model.Consumable(model.FORTUNE_TOKEN, self.a, None)
        action = model.UseConsumableAction(tool.name, self.owner, self.a)
        initial = self.screen(s2_consumables=(tool,))
        dialog = page(Page.CHOICE, choice=ui.EQUIPMENT_REWARD, stage=None, squad_health=None, gold=4,
                      s2_consumable_reward_cards=lambda: (Label("甲", self.b),))
        self.inputs(initial, dialog)
        assert self.war._use_autonomous_consumable(initial, self.team, action) is dialog
        self.policy.record_consumable.assert_not_called()
        state = self.war._autonomous_dialog_snapshot(dialog)
        assert state.consumable_slot == self.owner and state.consumable_item == tool.name
        after = self.screen(((self.b, "甲"),))
        assert self.war._finish_autonomous_consumable_reward(after, "甲") is after
        self.policy.record_consumable.assert_called_once_with(action)

    @pytest.mark.parametrize("title", ["补给阶段", "投资环境", "遭遇节点", None])
    def test_hp_precedes_first_decision_once(self, title):
        self.war.track_battle_health = True
        self.war.frame = self.screen()
        self.war._mark_battle_entry()
        self.war._mark_battle_entry()
        self.policy.mark_battle.assert_not_called()
        self.war._observe_battle_progress(page(Page.BATTLE, stage=None))
        self.war._observe_battle_progress(page(Page.NODE_RESULT, stage="1-4", squad_health=70))
        self.war._observe_battle_progress(self.screen(stage="1-4", squad_health=None))
        self.policy.record_battle_health.assert_not_called()
        def decision(f):
            self.policy.record_battle_health.assert_called_once_with(model.BattleHealth(1, "1-3", "1-4", 75, 62))
            return f
        self.patch.setattr(self.war, "_run_autonomous_prepare", decision)
        self.patch.setattr(self.war, "_run_autonomous_dialog", decision)
        if title:
            self.war._play_step(page(Page.CHOICE, stage="1-4", choice=title, squad_health=62))
        self.war._play_step(self.screen(stage="1-4", squad_health=62))
        self.war._play_step(self.screen(stage="1-4", squad_health=60))
        self.policy.mark_battle.assert_called_once_with("1-3")
        self.war._reset_board_tracking()
        assert self.war._battle_sequence == 0 and self.war._pending_health is None

    @pytest.mark.parametrize("kind", ["skip", "reward", "not_sent", "no_hp", "same"])
    def test_ignore_untrusted_health(self, kind):
        self.war.track_battle_health = True
        self.war.frame = self.screen(active_reward_node=kind == "reward",
                                     squad_health=None if kind == "no_hp" else 75,
                                     board_advance=Label("跳过战斗" if kind == "skip" else "出战", self.a))
        if kind != "not_sent":
            self.war._mark_battle_entry()
        self.war._observe_battle_progress(self.screen(stage="1-3" if kind == "same" else "1-4", squad_health=60))
        self.policy.record_battle_health.assert_not_called()

    @pytest.mark.parametrize("takeover", (True, False))
    def test_fight_confirmation_also_works_on_takeover(self, takeover):
        self.war.last_result_stage = self.team.stage
        if not takeover:
            self.war.frame = self.screen()
            self.war._mark_battle_entry()
        prompt = page(Page.CONFIRM_FIGHT, ("确认", 960, 676), stage=None, same_control=lambda *_: True)
        battle = page(Page.BATTLE, stage=None)
        state = drive(self.patch, self.world, prompt, lambda s, p: setattr(s, "frame", battle))
        updated = self.war._play_step(prompt)
        self.war._observe_battle_progress(updated)
        assert updated is battle and len(state.clicks) == 1 and not state.keys
        self.policy.mark_battle.assert_called_once_with(self.team.stage)

    def test_prep_return_has_one_attempt_per_node_even_without_progress(self):
        plan = model.BattlePlan(None, return_to_prep_once=True)
        self.policy.decide_battle.return_value = plan
        f = self.screen()
        assert self.war._advance_autonomous_board(f) is f
        with pytest.raises(task.CurrencyWarsUnavailable, match="耗尽"):
            self.war._advance_autonomous_board(f)
        self.war.preparation_progress += 1
        with pytest.raises(task.CurrencyWarsUnavailable, match="耗尽"):
            self.war._advance_autonomous_board(f)
        self.world.auto.click_element_with_pos.assert_not_called()


    @pytest.mark.parametrize(("allowed", "after", "result"), (
        (None, "甲乙", "乙"), (frozenset(), "甲乙", None), (frozenset("乙"), "甲乙", "乙"),
        (frozenset("丁"), "甲乙", None), (frozenset("乙"), "乙", None),
        (frozenset("乙"), "甲乙乙", None), (frozenset("丁"), "甲丁", None),
    ))
    def test_blade_authorized_intersection(self, allowed, after, result):
        auth = model.BladeAuthorization(True, False, allowed)
        assert self.war._blade_returned_item(task.Counter("甲"), task.Counter(after), ("甲", "乙", "丙"), auth) == result

    def test_supply_direct_confirm_unknown_icon_and_first_board(self):
        self.war.track_supply = True
        self.war._supply_assets = (("乙",), ((self.owner.point, ("原装",)),))
        stage = self.team.stage
        f = page(Page.CHOICE, stage=stage, choice="补给阶段", supply_layout=(666, 1032),
                 supply_selected=lambda: True, supply_card_selected=lambda x: x == 666,
                 supply_cards=lambda *a, **k: ((Label("", (666, 566)), "甲", True),),
                 supply_refresh_remaining=0, squad_health=None, gold=4, same_control=lambda *_: True)
        after = self.screen()
        inputs = drive(self.patch, self.world, f, lambda s, _: setattr(s, "frame", after))
        assert self.war._submit_autonomous_dialog(f) is after
        assert len(inputs.clicks) == 1
        (state, chosen), = self.war._pending_supply
        assert chosen.index == 666 and chosen.title == "角色未辨认"
        assert state.inventory_items == ("乙",) and state.worn_gear == ((self.owner.point, ("原装",)),)
        assert not self.war._pending_recruits
        self.policy.decide_dialog.assert_not_called()
        self.patch.setattr(task.StrategyRunner, "_read_board", lambda *a, **kw: (after, self.team))
        self.patch.setattr(self.war, "_verify_board_stars", lambda *a, **kw: (after, self.team))
        self.war._read_board(after)
        self.war._read_board(after)
        self.policy.record_supply_board.assert_called_once_with(state, chosen, self.team)

    @pytest.mark.parametrize("problem", [None, "changed", "used", "missing", "wrong_count", "unlicensed"])
    def test_refresh_encounter_quota(self, problem):
        def encounter(numbers, count):
            titles = tuple((f"遭遇其{'一二三四'[n-1]}", x, 390) for n, x in zip(numbers, ui.ENCOUNTER_CENTERS))
            return page(Page.CHOICE, *titles, stage=self.team.stage, choice="遭遇节点", squad_health=None, gold=4,
                        encounter_refresh_count=count, same_control=lambda *_: True)
        f = encounter((2, 3) if problem != "missing" else (2,), 2)
        state = self.war._autonomous_dialog_snapshot(f)
        action = model.RefreshEncounterAction(state.stage, state.cards, 2)
        if problem == "used":
            self.war._encounter_refreshes.add((state.stage, 2))
        if problem == "unlicensed":
            state = replace(state, refresh_available=False)
        after = encounter((1, 3), 0 if problem == "wrong_count" else 1)
        inputs = drive(self.patch, self.world, f, lambda s, _: setattr(s, "frame", after))
        if problem == "changed":
            inputs.frame = encounter((3, 2), 2)
        if problem:
            with pytest.raises((task.CurrencyWarsUnavailable, task.CurrencyWarsActionUnready,
                                task.CurrencyWarsReceiptTimeout)):
                self.war._refresh_encounter(f, state, action)
            assert len(inputs.clicks) == int(problem == "wrong_count")
        else:
            assert self.war._refresh_encounter(f, state, action) is after
            assert inputs.clicks == [(Page.CHOICE, (671, 900))]
            assert self.war._autonomous_dialog_snapshot(after).refresh_remaining == 1

    def test_investment_group_and_title_confirmation(self):
        title = next(iter(ui.INVESTMENT_CHOICES))
        labels = (Label("甲", (510, 340)), Label("乙", (890, 340), raw_text="出售两名角色"), Label("丙", (1300, 340)))
        f = page(Page.CHOICE, stage=self.team.stage, choice=title, squad_health=None, gold=10,
                 paired_investment=True, uncollected_investment_columns=frozenset(),
                 investment_card_title=lambda i: labels[i], investment_card_texts=lambda i: (labels[i],),
                 investment_card_point=lambda i: labels[i].point, investment_selected_column=lambda: None,
                 investment_refresh_count=lambda _: 2,
                 investment_titles=lambda: ("甲", "乙", "丙"), investment_confirm=lambda **_: Label("确认", (972, 877)))
        state = self.war._autonomous_dialog_snapshot(f)
        assert state.cards[1].title == "乙"

        def choose(frame, option, confirm, advanced, message, **kwargs):
            frame.investment_titles = lambda: ("甲", "变更", "丙")
            assert not option(frame, 0)
            frame.investment_titles = lambda: ("甲", "乙", "丙")
            assert option(frame, 0) == labels[1]
            kwargs["on_select"](frame, labels[1].point)
            frame.investment_selected_column = lambda: 0
            assert not confirm(frame)
            frame.investment_selected_column = lambda: 1
            frame.investment_refresh_count = lambda p: 1
            frame.investment_card_texts = lambda i: (Label("内容重读", labels[i].point),)
            assert confirm(frame) == (972, 877)
            kwargs["on_confirm"](frame)
            self.policy.record_investment.assert_not_called()
            after = self.screen()
            assert advanced(after)
            return after
        self.patch.setattr(self.war, "_choose_single", choose)
        self.war._submit_autonomous_investment(f, state, model.SelectDialogIndicesAction((1, 2)))
        self.policy.record_investment.assert_called_once_with(state, (1, 2))

    def test_halo_target_first_refresh_reselect_and_no_probe_mutation(self):
        self.war.halo_target_first = True
        f = page(Page.HALO, stage=self.team.stage, halo_gold=20, halo_refresh_status=lambda: (2, None),
                 halo_title=lambda i: ("甲", "乙")[i], halo_effect_texts=lambda: (("说明",), ("效果",)),
                 halo_skip=lambda: None)
        self.war.halo_candidate = replace(halo_selection(self.owner), board=self.team, stage=self.team.stage)
        self.policy.decide_halo_target.return_value = model.SelectHaloTargetAction(self.owner, strict_identity=True)
        self.policy.decide_halo_option.side_effect = [model.RefreshHaloAction(), model.ReselectHaloTargetAction(self.owner)]
        def select(frame):
            self.policy.decide_halo_target.assert_called_once()
            self.war.halo_candidate = replace(self.war.halo_candidate, selected_face=f.crop(ui.HALO_TARGET_FACE))
            return frame
        self.patch.setattr(self.war, "_select_halo_target", select)
        self.patch.setattr(self.war, "_review_halo", lambda f, s, probe: f if probe(f) else None)
        self.patch.setattr(self.war, "_refresh_halo", lambda *_: f)
        self.patch.setattr(self.war, "_return_halo_board", lambda f: self.screen())
        assert self.war._run_autonomous_halo(f) is f
        self.policy.decide_halo_option.assert_called_once()
        state = self.policy.decide_halo_option.call_args.args[0]
        assert state.target_verified and state.strict_identity and state.target == self.owner
        assert state.options[0].effect_text == ("" if self.war.catalog_halos else "说明")
        self.policy.record_halo_refresh.assert_called_once()
        assert self.war._run_autonomous_halo(f).page == Page.BOARD
        assert self.policy.decide_halo_option.call_args.args[0].refresh_spent == 2
        assert self.war.halo_candidate is None and (self.team.stage, self.owner.point) in self.war.halo_excluded
        assert self.war.autonomous_halo_refreshes[self.team.stage] == 1

    def test_strict_halo_requires_positive_central_evidence(self):
        self.war.halo_target_first = True
        f = page(Page.HALO, stage=self.team.stage, halo_target_present=lambda: True,
                 halo_portrait_scores=lambda points, portrait: (0,) * len(points))
        self.war.halo_candidate = replace(halo_selection(self.owner), board=self.team, stage=self.team.stage)
        self.policy.decide_halo_target.return_value = model.SelectHaloTargetAction(self.owner, strict_identity=True)
        self.patch.setattr(self.war, "_expect", lambda *_: f)
        self.patch.setattr(self.war, "_inspect_halo_target", lambda *_: (f, None))
        with pytest.raises(task.CurrencyWarsUnavailable, match="严格"):
            self.war._run_autonomous_halo(f)
        self.policy.decide_halo_option.assert_not_called()
        self.world.auto.click_element_with_pos.assert_not_called()

    @pytest.mark.parametrize("enabled", [True, False])
    def test_mentor_policy_and_original_order(self, enabled):
        self.war.decide_mentor = enabled
        self.war._last_learner = "学习者"
        cards = (Label("甲", self.a), Label("乙", self.b))
        mentor = page(Page.HALO_MENTOR, stage=self.team.stage, mentor_candidates=cards)
        self.policy.decide_dialog.side_effect = (model.SelectDialogIndicesAction((1,)), model.SelectDialogIndicesAction((0,)))
        def choose(f, option, confirm, advanced, message, **kw):
            assert option(f, 0) == cards[int(enabled)]
            if enabled:
                kw["on_select"](f, self.b)
            assert option(f, 1) == cards[int(not enabled)]
            return self.screen()
        self.patch.setattr(self.war, "_choose_single", choose)
        assert self.war._halo_mentor(mentor).page == Page.BOARD
        if enabled:
            state = self.policy.decide_dialog.call_args.args[0]
            assert state.learner == "学习者" and state.attempted_indices == {1}
        else:
            self.policy.decide_dialog.assert_not_called()

    def test_no_tea_menu_substitution(self):
        self.war.allow_tea_menu_change = False
        options = (Label("聊一聊", (1200, 560)), Label("摇一摇", (1200, 660)))
        def menu(choices):
            return page(Page.TEA, stage=self.team.stage, tea_button=lambda: choices[0],
                        tea_menu_actions=choices, same_control=lambda *_: True)
        first = menu(options)
        self.policy.decide_dialog.return_value = model.ClickDialogPointAction(options[0].point, "聊一聊")
        state = drive(self.patch, self.world, first, lambda s, _: setattr(s, "frame", menu(options[1:])))
        with pytest.raises(task.CurrencyWarsUnavailable, match="未确认转场"):
            self.war._tea(first)
        assert state.clicks == [(Page.TEA, options[0].point)]
        assert self.world.now[0] <= 12.25


    @pytest.mark.parametrize(("quantity", "authorized", "drags"), [(1, True, 2), (1, False, 1), (2, True, 2)])
    def test_retry_same_cell_after_two_stable_frames(self, quantity, authorized, drags):
        stock = ((self.a, "甲"), (self.b, "甲"))[:quantity]
        initial = self.screen(stock)
        after = self.screen(stock[1:], 1)
        state = self.inputs(initial, initial, after)
        def observe(**kw):
            if len(self.drags) == 1:
                state.frame = self.screen(stock)
            self.war.frame = state.frame
            return state.frame
        self.patch.setattr(self.war, "_observe", observe)
        action = model.EquipInventoryItemAction(self.owner, "甲", self.a, allow_retry_once=authorized)
        if drags == 2:
            assert self.war._equip_directed(initial, self.team, action, ()) is after
        else:
            assert self.war._equip_directed(initial, self.team, action, ()) is state.frame
            assert action.key in self.war.autonomous_equip_failed
        assert len(self.drags) == drags

    def test_unknown_icon_drift_prevents_dispatch(self):
        initial = self.screen(((self.a, None),), same_inventory_item=lambda *_: False)
        self.inputs(initial)
        action = model.EquipInventoryItemAction(self.owner, "", self.a, None)
        with pytest.raises(task.CurrencyWarsUnavailable):
            self.war._equip_directed(initial, self.team, action, ())
        assert not self.drags

    def test_directed_action_replans_after_one_physical_change(self):
        self.war.read_inventory_cells = True
        initial = self.screen(((self.a, "甲"),))
        self.policy.decide_inventory_equip.side_effect = [
            model.EquipInventoryItemAction(self.owner, "甲", self.a), model.SkipEquipAction()]
        after = self.screen((), 1)
        self.inputs(initial, after)
        assert self.war._run_autonomous_inventory_equip(initial, self.team) is after
        states = [call.args[0] for call in self.policy.decide_inventory_equip.call_args_list]
        assert [s.inventory_cells for s in states] == [initial.inventory_cells, after.inventory_cells]
        assert states[1].board.slots[0].unit.equipment == 1
        self.policy.record_equipment_progress.assert_called_once()
        assert self.team.stage in self.war.autonomous_equip_done

    @pytest.mark.parametrize("dual_right", [True, False])
    def test_wrong_preview_forbids_second_drag_if_original_no_longer_safe(self, dual_right):
        a = (1844, 248) if dual_right else self.a
        stock = ((a, "甲"), (self.b, "乙"))
        request = model.CraftEquipmentAction(("甲", "乙"), "丙", (a, self.b), True)
        initial = self.screen(stock)
        preview = self.screen(stock, inventory_craft_buttons=((1400, 440), (1520, 440)), synthesis_materials=("丙", "甲"))
        preview.page = Page.INVENTORY_CRAFT
        state = self.inputs(initial, preview, preview)

        def cancel(frame, stage):
            state.frame = initial if dual_right else self.screen(tuple(reversed(stock)))
            return state.frame

        self.patch.setattr(self.war, "_close_inventory_craft", cancel)
        if dual_right:
            assert self.war._board_pair(initial, self.team, request) is initial
            assert self.drags == [(a, self.b), (self.b, a)]
        else:
            with pytest.raises(task.CurrencyWarsUnavailable, match="换向"):
                self.war._board_pair(initial, self.team, request)
            assert len(self.drags) == 1

    def test_dance_dispatches_two_independent_choices_and_one_confirmation(self):
        cards = ((Label("甲", (525, 350)), 525), (Label("乙", (1130, 350)), 1130))
        confirm = Label("确认选择", (1492, 599))
        def dance(selected):
            return page(Page.DANCE, stage=self.team.stage, dance_cards=cards,
                        employee_event_card_selected=lambda x: x in selected, dance_overlay=True,
                        employee_event_confirm=lambda: confirm if len(selected) == 2 else None,
                        unlabeled_dance_confirm=None, same_control=lambda *_: True)
        first = dance(())
        second = dance((1130,))
        finished = dance((525, 1130))
        after = self.screen(dance_overlay=False)
        states = iter((second, finished, after))
        state = drive(self.patch, self.world, first, lambda s, p: setattr(s, "frame", next(states)))
        choose = Mock(side_effect=(cards[1], cards[0]))
        assert self.war._dance(first, select_card=choose) is after
        assert [p for _, p in state.clicks] == [cards[1][0].point, cards[0][0].point, confirm.point]
        assert choose.call_args.args[1] == {1130}

    def test_paid_outline_blocks_free_confirmation(self):
        paid, free = Label("甲", (450, 340)), Label("乙", (1100, 340))
        f = page(Page.SVAROG_MODIFICATION, choice=None, stage=self.team.stage, squad_health=None, gold=6,
                 svarog_offers=((paid, 3), (free, 0)), svarog_card_outlined=lambda c: c == paid)
        self.policy.decide_dialog.return_value = model.SelectDialogIndicesAction((1,))
        def choose(frame, option, confirm, advanced, message, **kw):
            selected = option(frame, 0)
            assert selected == free and not kw["can_confirm"](frame, selected)
            frame.svarog_card_outlined = lambda c: c == free
            assert kw["can_confirm"](frame, selected)
            return self.screen()
        self.patch.setattr(self.war, "_choose_single", choose)
        self.war._submit_autonomous_dialog(f)

    def test_treasury_requires_both_exit_and_missing_claim_button(self):
        claim = Label("领取全部", self.a)
        f = page(Page.TREASURY, stage=self.team.stage, treasury_claim=claim)
        def click(frame, locate, after, message, **kwargs):
            assert not after(self.screen(treasury_claim=claim))
            assert not after(page(Page.TREASURY, treasury_claim=None))
            assert after(self.screen(treasury_claim=None))
            return self.screen()
        self.patch.setattr(self.war, "_click_to", click)
        self.war._claim_treasury(f)

    def test_fight_reuses_same_stage_board(self):
        first = self.screen()
        actual = self.screen()
        self.patch.setattr(self.war, "_observe", lambda: actual)
        self.patch.setattr(self.war, "_read_board", Mock(return_value=(actual, self.team)))
        self.patch.setattr(self.war, "_front_ready", lambda *_: True)
        self.patch.setattr(self.war, "_deployment_blocks_fight", lambda _: False)
        self.policy.decide_battle.return_value = model.BattlePlan(None)
        self.patch.setattr(self.war, "_advance_board", Mock(return_value=actual))
        assert self.war._advance_autonomous_board(first) is actual
        self.war._read_board.assert_not_called()

    def test_confirm_refuses_pending_move_without_escape(self):
        self.war._move_dialog_slots = (self.owner,)
        with pytest.raises(task.CurrencyWarsUnavailable, match="调位"):
            self.war._play_step(page(Page.CONFIRM_FIGHT, stage=None))
        self.world.auto.press_key.assert_not_called()
        self.world.auto.click_element_with_pos.assert_not_called()


    def test_halo_back_row_mapping_and_positive_detail(self):
        owner = slot("back", 0, replace(CORE, front=False, back=True))
        source = (804, 760)
        self.war.halo_candidate = replace(halo_selection(owner), stage=self.team.stage, target=owner,
                                          strict_identity=True, rear_points=(source,))
        initial = page(Page.HALO, stage=self.team.stage, halo_target_present=lambda: False,
                       halo_portrait_scores=lambda points, p: tuple(float(q == source) for q in points))
        placed = page(Page.HALO, stage=self.team.stage, halo_target_present=lambda: True,
                      halo_portrait_scores=lambda points, p: (0,) * len(points))
        self.inputs(initial, placed)
        self.patch.setattr(self.war, "_inspect_halo_target", Mock(return_value=(placed, True)))
        assert self.war._select_halo_target(initial) is placed
        self.war._inspect_halo_target.assert_called_once_with(placed, owner.unit.name)
        assert self.drags == [(source, ui.HALO_TARGET)]

    @pytest.mark.parametrize("correct", [True, False])
    def test_halo_replacement_only_notified_after_verified_return(self, correct):
        self.war.halo_target_first = self.war.decide_mentor = True
        owner = replace(self.owner, unit=replace(CORE, has_halo=True))
        team = board(owner)
        f = page(Page.HALO, stage=team.stage, halo_gold=5, halo_refresh_status=lambda: (2, None),
                 halo_title=lambda i: ("甲", "乙")[i], halo_effect_texts=lambda: ((), ()), halo_skip=lambda: None)
        self.war.halo_candidate = replace(halo_selection(owner), board=team, stage=team.stage, target=owner,
                                          selected_face=f.crop(ui.HALO_TARGET_FACE))
        self.war._previous_halos[team.stage, owner.point] = "原环"
        self.policy.decide_halo_option.return_value = model.SelectHaloOptionAction(0, owner, "原环")
        returned = self.screen()
        self.patch.setattr(self.war, "_review_halo", lambda f, *_: f)
        self.patch.setattr(self.war, "_apply_halo_option", Mock(return_value=(returned, True)))
        self.war._run_autonomous_halo(f)
        self.policy.record_halo_replacement.assert_not_called()
        self.policy.record_halo_selection.assert_not_called()
        self.patch.setattr(task.StrategyRunner, "_read_board", lambda *a, **kw: (returned, team))
        self.patch.setattr(self.war, "_verify_board_stars", lambda *a, **kw: (returned, team))
        self.patch.setattr(self.war, "_read_worn_halo", lambda *_: (returned, "甲" if correct else "其他"))
        if correct:
            self.war._read_board(returned)
            self.policy.record_halo_replacement.assert_called_once_with(team.stage, owner, "原环", "甲")
            self.policy.record_halo_selection.assert_called_once_with(team.stage, owner, "甲")
        else:
            with pytest.raises(task.CurrencyWarsUnavailable, match="光环替换"):
                self.war._read_board(returned)
            self.policy.record_halo_replacement.assert_not_called()

    @pytest.mark.parametrize("was_empty", [True, False])
    def test_furnace_box_only_from_vacant_seat(self, was_empty):
        material = next(iter(model.BASIC))
        tool = (1670, 150)
        before = slot("bench", 1, occupied=not was_empty)
        after = replace(before, occupied=True)
        initial = self.screen(((self.a, material),), smelting_furnace=tool, bench_slots=lambda: (before,))
        updated = self.screen(bench_slots=lambda: (after,), texts=lambda area: (Label("开启", after.point),))
        self.inputs(initial, updated)
        action = model.ReforgeItemAction(material, source_cell=self.a, furnace=tool, allow_icon_only=True)
        if was_empty:
            assert self.war._board_pair(initial, self.team, action) is updated
            assert self.policy.record_equipment_progress.call_args.args[0].new_box
        else:
            assert self.war._board_pair(initial, self.team, action) is updated
            assert (self.team.stage, "冶炼") in self.war.deferred_operations
            self.policy.record_equipment_progress.assert_not_called()
        assert len(self.drags) == 1
