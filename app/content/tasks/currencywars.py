from html import escape

from PySide6.QtCore import QSignalBlocker, Qt

from app.common.icon import UiIcon
from app.card.comboboxsettingcard2 import ComboBoxSettingCard2
from app.card.currency_wars_affixes import AffixSelectionDialog
from app.card.switchsettingcard1 import SwitchSettingCard1, SwitchSettingCardWithAction
from app.card.spinboxsettingcard1 import SpinBoxSettingCard1
from app.card.expandable_switch_setting_card import ExpandableComboBoxSettingCard
from module.config import cfg
from module.localization import tr
from module.search.setting_text import choice_texts
from tasks.weekly.currency_wars_affixes import selected_affixes
from tasks.weekly.currency_wars_catalog import catalog


class DangerousAffixesCard(SwitchSettingCardWithAction):
    def __init__(self, parent):
        from app.content.settings_state import config_events

        super().__init__(tr("选择词条"), UiIcon.FILTER, tr("避开危险词条"),
                         tr("开局遇到危险词条自动重开"), "currencywars_avoid_dangerous_affixes", parent)
        self.resetActionText = tr("清空")
        self.resetActionTip = tr("清空当前方案中所有策略的危险词条，并关闭避开危险词条")
        self.actionClicked.connect(self.open_editor)
        self.hBoxLayout.setStretch(2, 1)
        self.hBoxLayout.setStretch(4, 0)
        self.vBoxLayout.setAlignment(self.contentLabel, Qt.AlignmentFlag(0))
        self.contentLabel.setTextFormat(Qt.TextFormat.RichText)
        self.contentLabel.setWordWrap(True)
        config_events().changed.connect(self.refresh_description)
        self.refresh_description()

    def refresh_description(self, keys=None):
        if keys is not None and not keys.intersection({"currencywars_strategy", "currencywars_dangerous_affixes"}):
            return
        key = cfg.get_value("currencywars_strategy", "default")
        entry = catalog().get(key)
        if entry is not None:
            names = selected_affixes(cfg, key)
            detail = tr("<b>{strategy}</b>：{names}").format(
                strategy=escape(tr(entry.title)), names="、".join(names) or tr("未选择危险词条"))
        else:
            detail = tr("当前策略不可用，开关不生效")
        self.setContent(tr("开局遇到危险词条自动重开，{detail}").format(detail=detail))
        self.contentLabel.setToolTip(self.contentLabel.text())
        self._fit_description()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "actionButton"):
            self._fit_description()

    def _fit_description(self):
        width = max(90, self.width() - self.actionButton.sizeHint().width()
                    - self.switchButton.sizeHint().width() - 110)
        # 切换到较短的清单时，解除上一份清单的最小高度再测量。
        self.contentLabel.setMinimumHeight(0)
        text_height = self.contentLabel.heightForWidth(width)
        self.contentLabel.setMinimumHeight(text_height)
        height = max(86, text_height + 56)
        if self.height() != height:
            self.setFixedHeight(height)

    def open_editor(self):
        dialog = AffixSelectionDialog(self.window())
        try:
            if dialog.exec():
                self.refresh_description()
        finally:
            dialog.deleteLater()


def build(host):
    host.currencywarsTypeCard = ComboBoxSettingCard2(
        "currencywars_type",
        UiIcon.OPTIONS,
        tr('类别'),
        '',
        texts=choice_texts("currencywars_type"),
        parent=host.card_parent,
    )
    host.currencywarsBonusEnableCard = SwitchSettingCard1(
        UiIcon.DIAMOND,
        tr('自动执行位面饰品快速提取'),
        tr("在领取积分奖励后自动执行位面饰品快速提取消耗深度沉浸器"),
        "currencywars_bonus_enable",
        parent=host.card_parent,
    )
    host.currencywarsRankDifficultyCard = ComboBoxSettingCard2(
        "currencywars_rank_difficulty",
        UiIcon.GAUGE,
        tr('职级难度'),
        '',
        texts=choice_texts("currencywars_rank_difficulty"),
        parent=host.card_parent,
    )
    visible_strategies = {key: entry.title for key, entry in catalog().items() if entry.visible}
    host.currencywarsStrategySelectCard = ExpandableComboBoxSettingCard(
        "currencywars_strategy",
        UiIcon.LIST,
        tr("货币战争策略"),
        "",
        texts={tr(title): key for key, title in visible_strategies.items()},
        parent=host.card_parent,
    )
    if cfg.get_value("currencywars_strategy") not in visible_strategies:
        with QSignalBlocker(host.currencywarsStrategySelectCard.comboBox):
            host.currencywarsStrategySelectCard.comboBox.setCurrentIndex(-1)
        host.currencywarsStrategySelectCard.comboBox.setPlaceholderText(tr("实验性"))
    host.currencywarsInmatchGuideCard = SwitchSettingCard1(
        UiIcon.OPTIONS,
        tr('启用局内自动推荐攻略阵容'),
        tr('当自动读取推荐阵容失败时，会用你上面选的货币战争策略阵容'),
        "currencywars_inmatch_guide",
        parent=host.card_parent,
    )
    host.currencywarsInvestmentPriorityCard = ComboBoxSettingCard2(
        "currencywars_investment_priority",
        UiIcon.OPTIONS,
        tr("投资选项优先级"),
        "",
        texts=choice_texts("currencywars_investment_priority"),
        parent=host.card_parent,
    )
    host.currencywarsUnfinishedMatchCard = ComboBoxSettingCard2(
        "currencywars_unfinished_match",
        UiIcon.OPTIONS,
        tr("未完成对局"),
        "",
        texts=choice_texts("currencywars_unfinished_match"),
        parent=host.card_parent,
    )
    host.currencywarsFastModeCard = SwitchSettingCard1(
        UiIcon.ROCKET,
        tr('启用速通模式'),
        tr("仅在首领节点处理装备"),
        "currencywars_fast_mode",
        parent=host.card_parent,
    )
    host.currencywarsAvoidAffixesCard = DangerousAffixesCard(host.card_parent)
    host.currencywarsTimeLimitCard = SpinBoxSettingCard1(
        "currencywars_time_limit",
        UiIcon.TIMER,
        tr("总时限"),
        tr("单次运行的分钟数，0 表示不限时"),
        default=240,
        parent=host.card_parent,
    )
    return host.finish("currencywars", (
        ("currencywarsStrategySelectCard", ('currencywarsInmatchGuideCard', 'currencywarsInvestmentPriorityCard', 'currencywarsUnfinishedMatchCard')),
    ))
