"""货币战争各策略的危险词条选择。"""

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel, CaptionLabel, CheckBox, ComboBox, InfoBar, MessageBox, MessageBoxBase,
    SearchLineEdit, SimpleCardWidget, SubtitleLabel,
)

from app.common.scroll_area import PageScrollArea
from module.config import cfg
from module.localization import tr
from tasks.weekly.currency_wars_affixes import selected_affixes
from tasks.weekly.currency_wars_catalog import catalog
from tasks.weekly.currency_wars_s2_card_catalog import S2_AFFIXES


class AffixSelectionDialog(MessageBoxBase):
    def __init__(self, parent):
        super().__init__(parent)
        self.widget.setFixedWidth(min(800, parent.width() - 40))
        self.yesButton.setText(tr("保存"))
        self.cancelButton.setText(tr("取消"))

        header = QHBoxLayout()
        header.addWidget(SubtitleLabel(tr("选择危险词条"), self.widget))
        header.addStretch()
        header.addWidget(BodyLabel(tr("策略"), self.widget))
        self.strategyBox = ComboBox(self.widget)
        for key, entry in catalog().items():
            self.strategyBox.addItem(tr(entry.title), userData=key)
        self.strategyBox.setPlaceholderText(tr("选择策略"))
        self.strategyBox.setCurrentIndex(self.strategyBox.findData(cfg.get_value("currencywars_strategy", "default")))
        header.addWidget(self.strategyBox)
        self.viewLayout.addLayout(header)

        filters = QHBoxLayout()
        filters.setSpacing(16)
        self.search = SearchLineEdit(self.widget)
        self.search.setPlaceholderText(tr("搜索词条名称或效果"))
        self.onlySelected = CheckBox(tr("只看已选"), self.widget)
        self.countLabel = CaptionLabel(self.widget)
        filters.addWidget(self.search, 1)
        filters.addWidget(self.onlySelected)
        filters.addWidget(self.countLabel)
        self.viewLayout.addLayout(filters)

        self.scroll = PageScrollArea(self.widget)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFixedHeight(min(470, max(120, parent.height() - 260)))
        view = QWidget()
        self.scroll.setWidget(view)
        self.scroll.enableTransparentBackground()
        self.viewLayout.addWidget(self.scroll)
        rows = QVBoxLayout(view)
        rows.setContentsMargins(0, 0, 12, 0)
        rows.setSpacing(4)
        self.boxes = {}
        for name, entry in S2_AFFIXES.items():
            row = SimpleCardWidget(view)
            layout = QHBoxLayout(row)
            layout.setContentsMargins(12, 8, 12, 8)
            box = CheckBox(name, row)
            effect = BodyLabel(entry.effect, row)
            effect.setWordWrap(True)
            effect.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            layout.addWidget(box)
            layout.addWidget(effect, 1)
            row.clicked.connect(box.click)
            box.toggled.connect(self._refresh)
            rows.addWidget(row)
            self.boxes[name] = box
        width = max(box.sizeHint().width() for box in self.boxes.values())
        for box in self.boxes.values():
            box.setFixedWidth(width)
        self.emptyLabel = BodyLabel(tr("没有符合条件的词条"), view)
        self.emptyLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        rows.addWidget(self.emptyLabel)
        rows.addStretch()

        self._load_strategy()
        self.strategyBox.currentIndexChanged.connect(self._switch_strategy)
        self.search.textChanged.connect(self._filter_changed)
        self.onlySelected.toggled.connect(self._filter_changed)

    def _selection(self):
        return tuple(name for name, box in self.boxes.items() if box.isChecked())

    def _load_strategy(self):
        self.key = self.strategyBox.currentData()
        self.yesButton.setEnabled(self.key is not None)
        self.scroll.setEnabled(self.key is not None)
        self.original = selected_affixes(cfg, self.key)
        for name, box in self.boxes.items():
            with QSignalBlocker(box):
                box.setChecked(name in self.original)
        self.search.clear()
        self.onlySelected.setChecked(False)
        self._filter_changed()

    def _switch_strategy(self):
        if self._selection() != self.original:
            confirm = MessageBox(tr("放弃未保存的修改？"), tr("切换策略会丢失当前策略尚未保存的选择。"), self)
            confirm.yesButton.setText(tr("放弃并切换"))
            confirm.cancelButton.setText(tr("继续编辑"))
            if not confirm.exec():
                with QSignalBlocker(self.strategyBox):
                    self.strategyBox.setCurrentIndex(self.strategyBox.findData(self.key))
                return
        self._load_strategy()

    def _filter_changed(self):
        self._refresh()
        self.scroll.verticalScrollBar().setValue(0)

    def _refresh(self):
        query = self.search.text().strip().casefold()
        visible = 0
        for name, box in self.boxes.items():
            match = query in name.casefold() or query in S2_AFFIXES[name].effect.casefold()
            show = match and (box.isChecked() or not self.onlySelected.isChecked())
            box.parentWidget().setVisible(show)
            visible += show
        self.emptyLabel.setVisible(not visible)
        self.countLabel.setText(tr("已选 {count} / {total}").format(count=len(self._selection()), total=len(self.boxes)))

    def validate(self):
        if self.key is None:
            return False
        profiles = cfg.get_value("currencywars_dangerous_affixes", {})
        if not isinstance(profiles, dict):
            profiles = {}
        profiles[self.key] = list(self._selection())
        try:
            cfg.set_value("currencywars_dangerous_affixes", profiles)
            if cfg.get_value("currencywars_dangerous_affixes") != profiles:
                raise ValueError
        except (OSError, ValueError, RuntimeError):
            InfoBar.error(tr("危险词条保存失败"), tr("请检查配置是否可写，再次保存。"), parent=self)
            return False
        return True
