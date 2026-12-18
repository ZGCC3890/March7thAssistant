"""从 tasks/weekly/currency_wars_strategies 按文件名发现策略，在选中时加载。

模块以 DISPLAY_NAME 字符串声明名称，可通过 ORDER 和 VISIBLE 控制设置中的显示。
LINEUP 定义阵容，EQUIPMENT_FOCUS 可选。模块可覆盖 deployment、shop_purchase、
should_buy_exp、should_refresh、equipment_order 等棋盘决策。需要分模式运营时，
MODE_PROFILES 以模式为键，值依次为显示名称、本模块的阵容和装备关注名单。
模块通过 RUNNER 指定执行流程。独立策略可直接继承 CurrencyWarsIO，提供 start 方法，
按需要复用策略目录中的对局流程。
通过共用执行器处理快照和动作的策略可以导出 AUTONOMOUS_STRATEGY 工厂，每局保持独立状态。
"""
import ast
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import logging
import sys


DEFAULT_STRATEGY = "default"
PROMOTION_CAP_DIFFICULTY = "promotion_cap"
HIGH_ANAXA = "s2_anaxa_high"
LEGACY_STRATEGIES = ("aglaea", "seele", "s2_anaxa")
A820_ANAXA = "s2_anaxa_a820"
HIGH_FIREFLY = "s2_firefly_hanya"
HIGH_HERTA = "s2_herta_high"
HIGH_SERVAL = "s2_serval_hanya"

# 尚未迁移到自主决策接口的入口沿用原有观察范围，避免修改旧策略模块。
LEGACY_TRACKED_EMPLOYEES = ("大黑塔", "流萤")
LEGACY_OPENING_CHECKS = {HIGH_FIREFLY: True, HIGH_ANAXA: False, HIGH_SERVAL: False, A820_ANAXA: False}


def legacy_opening_check(lineup):
    if not lineup:
        return False
    if lineup.strategy_id in LEGACY_OPENING_CHECKS:
        return LEGACY_OPENING_CHECKS[lineup.strategy_id]
    # 局内推荐攻略和外部旧阵容没有能力声明，保持原有入口行为。
    return lineup.core == "流萤"


@dataclass(frozen=True)
class StrategyInfo:
    key: str
    title: str
    order: int
    visible: bool
    path: Path
    attributes: frozenset[str]


def strategy_directory():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent / "tasks" / "weekly" / "currency_wars_strategies"
    return Path(__file__).with_name("currency_wars_strategies")


def discover(directory):
    result = {}
    for path in sorted(Path(directory).glob("*.py")):
        if path.stem.startswith("_") or not path.stem.isidentifier():
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            fields = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
                      if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                      and n.targets[0].id in {"DISPLAY_NAME", "ORDER", "VISIBLE"}}
            title = fields["DISPLAY_NAME"]
            order = fields.get("ORDER", 100)
            visible = fields.get("VISIBLE", True)
            if not isinstance(title, str) or not title.strip() or type(order) is not int or type(visible) is not bool:
                raise ValueError("名称、显示顺序或可见性无效")
        except (OSError, UnicodeError, SyntaxError, KeyError, ValueError, TypeError) as error:
            logging.getLogger(__name__).warning("跳过无法读取的货币战争策略 %s：%s", path.name, error)
            continue
        attributes = frozenset(target.id for node in tree.body if isinstance(node, ast.Assign)
                               for target in node.targets if isinstance(target, ast.Name))
        result[path.stem] = StrategyInfo(path.stem, title, order, visible, path, attributes)
    return dict(sorted(result.items(), key=lambda entry: (entry[1].order, entry[0])))


@lru_cache(maxsize=1)
def catalog():
    return discover(strategy_directory())


@lru_cache(maxsize=None)
def load_strategy(key):
    info = catalog().get(key)
    if info is None:
        raise ValueError(f"无法加载货币战争策略 {key!r}，请在设置中选择可用策略")
    module_name = f"{__package__}.currency_wars_strategies.{key}"
    spec = spec_from_file_location(module_name, info.path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法打开策略文件 {info.path}")
    module = module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        if getattr(module, "LINEUP", None) is not None:
            module.LINEUP = replace(module.LINEUP, strategy_id=key)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def available_choice(preferred, current=None):
    """快捷预设和旧配置只选择仍安装且可见的策略。"""
    installed = catalog()
    for key in (preferred, current, "default"):
        if key in installed and installed[key].visible:
            return key
    return next((key for key, entry in installed.items() if entry.visible), None)


def selected_module(board):
    lineup = board.lineup
    if lineup and lineup.strategy_id:
        return load_strategy(lineup.strategy_id)
    return None


def decision(board, name):
    module = selected_module(board)
    handler = getattr(module, name, None)
    model = getattr(module, "BOARD_TYPE", None)
    if handler and model and not isinstance(board, model):
        return lambda observed, *args, **kwargs: handler(model(**vars(observed)), *args, **kwargs)
    return handler


class StrategyNames(Mapping):
    def __getitem__(self, key):
        return catalog()[key].title

    def __iter__(self):
        return iter(catalog())

    def __len__(self):
        return len(catalog())


STRATEGY_NAMES = StrategyNames()


def resolve_strategy(value: str) -> str:
    if value in LEGACY_STRATEGIES:
        migrated = available_choice(HIGH_ANAXA)
        if migrated is not None:
            return migrated
    if value in STRATEGY_NAMES:
        return value
    raise ValueError("货币战争策略配置无效。请在设置中选择一个已安装的策略。")
