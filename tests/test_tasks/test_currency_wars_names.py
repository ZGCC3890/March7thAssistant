"""大黑塔和流萤同一帧内的名称复核与卡位约束。"""

from unittest.mock import Mock, call

import pytest
from PIL import Image

from tasks.weekly import currency_wars_ui as ui
from tasks.weekly.currency_wars_catalog import load_strategy
from tasks.weekly.currency_wars_strategies import _selection

firefly = load_strategy("s2_firefly_hanya")


def test_phase2_full_and_local_text_share_per_frame_normalization(monkeypatch):
    image = Image.new("RGB", (960, 540))
    raw = "【流 萤】（测•试）／－"
    results = (([(10, 12), (20, 24)], (raw, .52)), ([(100, 80)], ("[7.1]", .96)),
               ([(300, 60)], ("无效", .519)), (None, ("无框", 1)))
    options = ui.FrameOptions(preserve_fullwidth_parentheses=True)
    default = ui.Frame.from_ocr(image, results)
    strict = ui.Frame.from_ocr(image, results, options=options)
    strategy = ui.Frame.from_ocr(image, results, options=firefly.FireflyRunner.frame_options)
    assert strategy.labels == default.labels
    assert strategy.number(ui.WHOLE, 99, badge=True) == 71
    assert strategy.number(ui.WHOLE, 70, badge=True) is None
    assert len(strict.labels) == len(default.labels) == 2
    assert strict.labels[0] == ui.Label("流萤（测·试）/-", (30, 36), .52)
    assert default.labels[0] == ui.Label("流萤(测·试)/-", (30, 36), .52)
    assert strict.labels[0].raw_text == default.labels[0].raw_text == raw
    assert strict.number(ui.WHOLE, 99, badge=True) == 71
    assert default.number(ui.WHOLE, 99, badge=True) == 71
    assert default.number(ui.WHOLE, 99) is None
    read = Mock(side_effect=(raw, raw, raw, "[7.1]", "[71]", "[71]"))
    monkeypatch.setattr(ui.CurrencyWarsIO, "read_region_text", read)
    area = (0, 0, 50, 50)
    assert strict.read_local(area) == strict.labels[0].text
    assert default.read_local(area) == default.labels[0].text
    assert strategy.read_local(area) == default.labels[0].text
    assert strict.number(area, 99, local=True, badge=True) == 71
    assert strategy.number(area, 99, local=True, badge=True) == 71
    assert strict.number(area, 70, local=True, badge=True) is None
    assert read.call_count == 6


def test_phase2_detailed_supply_keeps_icon_without_inventing_employee(monkeypatch):
    x = ui.SUPPLY_CENTERS[0]
    image = Image.new("RGB", (1920, 1080))
    art = dict(ui.scaled_equipment_templates(ui.EQUIPMENT_BASIC, (40,)))["轮滑鞋"][0]
    image.paste(Image.fromarray(art), (x - 20, 688))
    frame = ui.Frame(image, ())
    frame.review_names = False
    icon = Mock(wraps=frame._supply_equipment_icon)
    monkeypatch.setattr(frame, "_supply_equipment_icon", icon)
    assert not frame.supply_cards((x,)) and not frame.supply_cards((x,), detailed=True)
    icon.assert_not_called()
    card, = frame.supply_cards((x,), detailed=True, equipment_icons=("轮滑鞋",))
    assert card == (ui.Label("", (x, 566)), "轮滑鞋", False)
    icon.assert_called_once_with(x, "轮滑鞋")


@pytest.fixture(params=[None, firefly.FireflyRunner.frame_options], ids=["herta", "firefly"])
def frame(request):
    def make(*rows, reads=(), **properties):
        labels = tuple(ui.Label(name, (x, y)) for name, x, y in rows)
        current = ui.Frame(Image.new("RGB", (1920, 1080)), labels, options=request.param)
        current.__dict__.update(properties)
        current.read_local = Mock(side_effect=reads)
        return current

    return make


@pytest.mark.parametrize("missing", range(4))
def test_intro_uses_actual_boxes_after_a_long_title(frame, missing):
    boxes = ((303, 558), (571, 728), (741, 899), (912, 1069))
    names = ("侵蚀·第一位面强化", "忽快忽慢", "同步行动", "时间刺客")
    rows = [(name, x, 982) for i, (name, x) in enumerate(zip(names, (454, 650, 819, 992))) if i != missing]
    f = frame(*rows, reads=(names[missing],), reveal_kind="开局预览")
    f.image.paste((90, 90, 90), (0, 0, 1920, 1080))
    for left, right in boxes:
        f.image.paste((65, 65, 65), (left, 964, right, 1003))
    assert f.reviewed_intro_affixes(4) == (names, names)
    left, right = boxes[missing]
    f.read_local.assert_called_once_with((left, 959, right, 1005), original_size=True)


def test_intro_incomplete_boxes_do_not_shift_a_missing_title(frame):
    f = frame(("吸星魔王", 551, 982), reveal_kind="开局预览")
    f.image.paste((105, 105, 105), (300, 947, 1205, 959))
    assert f.reviewed_intro_affixes(4) == (("吸星魔王",), None)
    f.read_local.assert_not_called()


def test_intro_dynamic_absorber_only_rereads_the_missing_right_title(frame):
    f = frame(("侵蚀·随从强化", 434, 982), ("吸星魔王", 770, 982),
              reads=("时间刺客",), reveal_kind="开局预览")
    f.image.paste((90, 90, 90), (0, 0, 1920, 1080))
    for left, right in ((303, 509), (522, 680), (693, 851), (864, 1022)):
        f.image.paste((65, 65, 65), (left, 964, right, 1003))
    names, slots = f.reviewed_intro_affixes(4)
    assert slots == ("侵蚀·随从强化", None, "吸星魔王", "时间刺客")
    assert ui.absorber_active_affixes(slots) == names == ("侵蚀·随从强化", "吸星魔王", "时间刺客")
    f.read_local.assert_called_once_with((864, 959, 1022, 1005), original_size=True)


def test_halo_rechecks_only_clipped_title_and_never_borrows_another_frame(frame):
    f = frame(("终结", 422, 437), ("五冕之王", 1500, 434), reads=["终结", "终结火铳"])
    assert f.halo_title(1) == "五冕之王"
    f.read_local.assert_not_called()
    assert f.halo_title_label(0) == ui.Label("终结火铳", (422, 437))
    assert f.halo_title(0) == "终结火铳"
    area = (235, 409, 610, 463)
    assert f.read_local.call_args_list == [call(area, original_size=True), call(area, recognition_only=True)]
    other = frame(("终结", 422, 437), reads=[None, "终结", None])
    assert other.halo_title(0) == "终结"
    assert other.halo_title(0) == "终结" and other.read_local.call_count == 3
    assert other.read_local.call_args == call(area)


@pytest.mark.parametrize("review, a820", [(True, False), (False, False), (False, True)])
def test_title_corrections_keep_full_screen_evidence_and_need_no_extra_ocr(frame, review, a820):
    options = load_strategy("s2_anaxa_a820").MODE_FRAME_OPTIONS["normal"] if a820 else ui.FrameOptions()
    f = frame(choice="请选择投资策略", review_names=review, options=options)
    f.labels = (ui.Label("李生素数", (1460, 490), .93, "【李生素数】"), ui.Label("李生素数", (1460, 565)))
    halo = frame(review_names=review, options=options)
    halo.labels = (ui.Label("终结火", (1500, 436), .97, " 终结火 "),)
    card = f.investment_card_title(2)
    assert card == ui.Label("孪生素数", (1460, 490), .93)
    assert card.raw_text == "【李生素数】"
    assert f.investment_card_texts(2) == (card, f.labels[1])
    assert f.labels[0].text == "李生素数"
    title = halo.halo_title_label(1)
    assert title == ui.Label("终结火铳", (1500, 436), .97)
    assert title.raw_text == " 终结火 "
    assert halo.labels[0].text == "终结火"
    for current in (f, halo):
        current.read_local.assert_not_called()


@pytest.mark.parametrize("attempt", [1, 2, 3])
def test_title_corrections_cover_all_local_reads_in_paired_investments_and_halos(frame, attempt):
    x = ui.PAIRED_INVESTMENT_CENTERS[1]
    f = frame(("效果说明", x, 630), choice="投资策略", paired_investment=True,
              reads=[None] * (attempt - 1) + ["李生素数"])
    h = frame(("终结", 420, 436), reads=[None] * (attempt - 1) + ["终结火"])
    for _ in range(2):
        card = f.investment_card_title(1)
        assert (card.text, card.raw_text, card.point) == ("孪生素数", "李生素数", (x, 567))
        title = h.halo_title_label(0)
        assert (title.text, title.raw_text, title.point) == ("终结火铳", "终结火", (420, 436))
    assert f.read_local.call_count == h.read_local.call_count == attempt
    assert "李生素数" in f._name_reads.values() and "终结火" in h._name_reads.values()


def test_title_fixes_never_rewrite_other_cards_effects_or_partial_matches(frame):
    f = frame(("终结火", 460, 490), ("李生素数", 460, 604), ("李生素数+", 960, 490),
              ("描述", 960, 604), ("李生姵姵", 1460, 490), ("描述", 1460, 604),
              choice="投资策略", reads=[None] * 9)
    assert f.investment_titles() == ("终结火", "李生素数+", "李生姵姵")
    assert f.investment_card_texts(0)[1].text == "李生素数"
    other = frame(("李生素数", 460, 393), ("描述", 460, 485), choice="投资环境", reads=[None] * 3)
    assert other.investment_card_title(0).text == "李生素数"
    h = frame(("李生素数", 420, 435), ("终结火", 420, 550), ("终结火焰", 1500, 435), reads=[None] * 6)
    assert (h.halo_title(0), h.halo_title(1)) == ("李生素数", "终结火焰")
    ambiguous = frame(("终结火", 420, 435), ("五冕之王", 405, 430))
    assert ambiguous.halo_title(0) is None
    ambiguous.read_local.assert_not_called()


def test_original_size_first_and_double_size_last_are_shared_by_four_name_types(frame):
    employee = frame(("后台", 1546, 271), reads=["光", None, "爻光"])
    equipment = frame(("轮滑", 882, 332), ("查看详情", 880, 392),
                      choice="简易武装箱", reads=["轮滑", None, "轮滑鞋"])
    title = frame(("终结", 422, 437), reads=["终结", None, "终结火铳"])
    affix = frame(("吸星魔王", 551, 982), ("随强化", 721, 982), ("战个痛快", 892, 982),
                  reveal_kind="开局预览", reads=["随强化", None, "随从强化"])
    for _ in range(2):
        assert employee.employee_name(local=True) == "爻光"
        assert equipment.item_cards() == (ui.Label("轮滑鞋", (882, 332)),)
        assert title.halo_title(0) == "终结火铳"
        assert affix.reviewed_intro_affixes(4)[0] == ("吸星魔王", "随从强化", "战个痛快")
    for f in (employee, equipment, title, affix):
        area = f.read_local.call_args_list[0].args[0]
        assert f.read_local.call_args_list == [call(area, original_size=True), call(area, recognition_only=True),
                                               call(area)]


@pytest.mark.parametrize("confidence, expected", [(.55, "爻光"), (.549, None)])
def test_detail_original_crop_uses_normal_ocr_threshold(frame, monkeypatch, confidence, expected):
    from module.ocr import ocr

    f = frame(("后台", 1546, 271))
    del f.read_local
    single = Mock(side_effect=[("爻光", confidence), ("光", .99)])
    direct = Mock(return_value=[])
    monkeypatch.setattr(ocr, "recognize_single_line", single)
    monkeypatch.setattr(ocr, "recognize_multi_lines", direct)
    assert f.employee_name(local=True) == expected
    shapes = [c.args[0].shape[:2] for c in single.call_args_list]
    if expected:
        assert shapes == [(50, 326)]
        direct.assert_not_called()
    else:
        assert shapes == [(50, 326), (100, 652)]
        assert direct.call_count == 1 and direct.call_args.args[0].shape[:2] == (100, 652)


@pytest.mark.parametrize("choice, paired, wrong, corrected", [
    ("投资环境", False, "长线利", "长线利好"),
    ("请选择投资策略", False, "孪生素", "孪生素数"),
    ("投资策略", True, "本金充裕＋?", "本金充裕+"),
])
def test_investment_title_effects_and_receipt_use_the_same_reading(frame, choice, paired, wrong, corrected):
    y = 391 if choice == "投资环境" else 566 if paired else 490
    x = (ui.PAIRED_INVESTMENT_CENTERS if paired else ui.INVESTMENT_CENTERS)[1]
    f = frame((wrong, x, y), ("损失10点生命值", x, y + 55),
              reads=[wrong, corrected], choice=choice, paired_investment=paired)
    assert f.investment_card_title(1) == ui.Label(corrected, (x, y))
    assert [label.text for label in f.investment_card_texts(1)] == [corrected, "损失10点生命值"]
    area = f.read_local.call_args_list[0].args[0]
    assert area[1] <= y < area[3] < y + 55
    assert f.read_local.call_args_list == [call(area, original_size=True), call(area, recognition_only=True)]


def test_missing_title_uses_only_its_column_and_keeps_exact_variants(frame):
    f = frame(("本金充裕", 460, 490), ("本金充裕+", 1460, 490), ("效果", 960, 610),
              choice="投资策略", reads=["孪生素数"])
    assert f.investment_titles() == ("本金充裕", "孪生素数", "本金充裕+")
    f.read_local.assert_called_once_with((765, 465, 1155, 515), original_size=True)


def test_effect_line_is_not_overwritten_when_the_title_is_missing(frame):
    f = frame(("立即损失10点生命值。", 960, 534), ("进入下一节点。", 960, 575),
              choice="请选择投资策略", reads=["孪生素数"])
    assert f.investment_card_title(1).text == "孪生素数"
    assert [label.text for label in f.investment_card_texts(1)] == [
        "孪生素数", "立即损失10点生命值。", "进入下一节点。"]
    f.read_local.assert_called_once_with((765, 465, 1155, 515), original_size=True)


def test_affix_recheck_requires_a_verified_slot_and_distinct_names(frame):
    f = frame(("吸星魔王", 551, 982), ("随强化", 721, 982), ("战个痛快", 892, 982),
              reveal_kind="开局预览", reads=["随强化", "随从强化"])
    assert f.reviewed_intro_affixes(4) == (
        ("吸星魔王", "随从强化", "战个痛快"), (None, "吸星魔王", "随从强化", "战个痛快"))
    assert f.read_local.call_count == 2
    ambiguous = frame(("吸星魔王", 551, 982), ("正当防卫", 558, 982), reveal_kind="开局预览")
    assert ambiguous.reviewed_intro_affixes(4)[1] is None
    ambiguous.read_local.assert_not_called()


@pytest.mark.parametrize("stars, text, quote, border, expected", [
    (1, "月七1", None, 1, ("三月七", 1)),
    (1, "月七2", None, 2, None),
    (2, "月七3", "3", None, ("三月七·巡猎", 3)),
])
def test_parseable_shop_typo_still_needs_independent_price(frame, stars, text, quote, border, expected):
    reads = ["月七", "三月七·巡猎" if stars == 2 else "三月七"] + ([quote] if quote else [])
    if expected is None:
        reads.append("三月七")
    f = frame((text, 420, 302), reads=reads)
    f.offer_border_cost = lambda x: border if x == 367 else None
    f.shop_slot_empty = lambda i: i != 0
    assert [(offer.name, offer.cost) for offer in f.offers] == ([expected] if expected else [])
    assert f.read_local.call_count == len(reads)


@pytest.mark.parametrize("name, base", [
    ("那刻夏", 1), ("流萤", 2), ("银狼LV.999", 3), ("姬子·启行", 4), ("卡芙卡", 5),
])
@pytest.mark.parametrize("stars", [1, 2])
@pytest.mark.parametrize("separate", [False, True])
def test_shop_derives_stars_from_exact_quote_without_marker(frame, name, base, stars, separate):
    price = base if stars == 1 else base * 3
    rows = [(name, 430, 302), (str(price), 590, 302)] if separate else [(f"{name}{price}", 470, 302)]
    f = frame(*rows, reads=[str(price)] * 2)
    f.match = Mock(side_effect=AssertionError("商店判星不应读取模板"))
    f.shop_slot_empty = lambda i: i != 0
    card, = f.offers
    assert (card.name, card.cost, card.stars) == (name, price, stars)
    assert f.shop_column_name(0) == name
    assert f.shop_price_matches(card) and f.shop_price_matches(card)
    assert f.read_local.call_count == (2 if base == 5 else 1)


@pytest.mark.parametrize("label, narrow, wide", [
    ("流萤", None, None), ("流萤4", "4", "4"), ("流萤6", "2", None),
    ("卡芙卡5", "5", "15"), ("卡芙卡15", "5", "15"), ("卡芙卡", None, "5"),
    ("姬子·启行12", None, None), ("那刻夏", "3", "1"),
])
def test_shop_rejects_unknown_or_conflicting_quotes(frame, label, narrow, wide):
    f = frame((label, 430, 302), reads=[narrow, wide])
    f.shop_slot_empty = lambda i: i != 0
    assert not f.offers
    assert "商品实际报价" in f.shop_read_failures[0].detail


@pytest.mark.parametrize("name, price", [("姬子·启行", 12), ("卡芙卡", 15)])
def test_shop_joins_two_digit_quote_split_across_price_boxes(frame, name, price):
    f = frame((name, 430, 302), ("1", 580, 302), (str(price % 10), 594, 302), reads=[str(price)] * 2)
    f.shop_slot_empty = lambda i: i != 0
    card, = f.offers
    assert (card.name, card.cost, card.stars) == (name, price, 2)


def test_shop_keeps_name_digits_when_only_local_ocr_saw_the_price(frame):
    f = frame(("银狼LV.999", 430, 302), reads=["9", "9"])
    f.shop_slot_empty = lambda i: i != 0
    card, = f.offers
    assert f.shop_column_name(0) == card.name == "银狼LV.999"
    assert (card.cost, card.stars) == (9, 2)


def test_detail_rechecks_only_on_request_above_the_role(frame):
    f = frame(("前台", 1590, 287), ("黑塔", 1590, 255), reads=["大黑塔"])
    assert f.employee_name() == "黑塔"
    f.read_local.assert_not_called()
    assert f.employee_name(local=True) == "大黑塔"
    f.read_local.assert_called_once_with((ui.DETAIL_NAME[0], 226, ui.DETAIL_NAME[2], 276), original_size=True)


@pytest.mark.parametrize("choice", [*ui.RECRUIT_CHOICES, "4费聘用书"])
def test_recruitment_does_not_shift_the_missing_middle_column(frame, choice):
    f = frame(("藿藿", 590, 380), ("详情", 882, 416), ("风堇", 1174, 380),
              choice=choice, reads=[None, "千冶刃"])
    assert {card.point[0]: card.text for card in f.recruitment_cards} == {590: "藿藿", 882: "千冶·刃", 1174: "风堇"}


def test_dance_keeps_detail_column_and_name_point(frame):
    f = frame(("详情", 775, 406), ("流荧", 751, 355), ("花火", 1050, 355), reads=["流萤"])
    assert (ui.Label("流萤", (751, 355)), 775) in f.dance_cards


@pytest.mark.parametrize("choice, item", [
    ("简易武装箱", "轮滑鞋"), ("阿哈·进阶武装箱", "高周波电锯"), ("特权武装箱", "高周波电锯"),
    ("星徽秘典", "仙舟舰队星徽"), (ui.PRIVILEGE_CARD, "高周波电锯"), (ui.FORTUNE_REWARD, "光能盾牌"),
])
def test_equipment_reuses_review_for_reward_and_consumable(frame, choice, item):
    f = frame((item[:-1], 882, 332), ("查看详情", 880, 392), choice=choice, reads=[item])
    label = ui.Label(item, (882, 332))
    assert f.item_cards() == (label,)
    assert f.s2_consumable_reward_cards() == (label,)
    assert _selection.reward_labels(f, choice) == (ui.reward_equipment_label(label, choice),)
    f.read_local.assert_called_once()


def test_double_supply_checks_the_missing_row_without_rescanning_complete_rows(frame):
    x, y = ui.SUPPLY_CENTERS[:2]
    f = frame(("流荧", x - 40, 514), ("生命之花", x, 646),
              ("白露", y - 40, 514), ("轮滑鞋", y, 646), ("光能电池", y, 750),
              reads=["流萤", "以太钻", "以太钻头"])
    f._supply_equipment_icon = Mock(side_effect=AssertionError("已读全两行"))
    cards = f.supply_cards((x, y), detailed=True, equipment_icons=("红钻",))
    assert [(label.text, items) for label, items, _ in cards] == [
        ("流萤", "生命之花、以太钻头"), ("白露", "轮滑鞋、光能电池")]
    assert not f.incomplete_supply_columns
    assert f.read_local.call_count == 3
    g = frame(("流萤", x, 514), ("生命之花", x, 646), reads=[None, "以太钻", None])
    assert g.supply_cards((x,), detailed=True)[0][1] == "生命之花"
    assert g.incomplete_supply_columns == {x}
