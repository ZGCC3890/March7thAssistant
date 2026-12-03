"""货币战争任务入口。循环运行时，同一策略沿用自己的对局状态。"""

from module.config import cfg
from tasks.weekly.currency_wars_catalog import DEFAULT_STRATEGY, load_strategy, resolve_strategy
from tasks.weekly.currency_wars_io import CurrencyWarsError


def selected_runner():
    try:
        key = resolve_strategy(cfg.get_value("currencywars_strategy", DEFAULT_STRATEGY))
    except ValueError as exc:
        raise CurrencyWarsError(str(exc)) from exc
    return load_strategy(key).RUNNER


class CurrencyWars:
    def __init__(self):
        self.runner = None

    @staticmethod
    def game_screen_ready():
        return selected_runner().game_screen_ready()

    def start(self, *, weekly=False, resume=False, loop=False):
        runner = selected_runner()
        if type(self.runner) is not runner:
            self.runner = runner()
        return self.runner.start(weekly=weekly, resume=resume, loop=loop)
