"""No setting lets the main bot open a real position."""
from types import SimpleNamespace

import pytest

from src.trading.lighter_live_trader import LighterLiveTrader
from src.trading.live_trader import LiveTrader


@pytest.mark.parametrize("trader", [LiveTrader, LighterLiveTrader])
@pytest.mark.parametrize("bypass", [False, True])
def test_real_adapters_block_before_reading_candidate_or_contacting_venue(trader, bypass):
    # The stub intentionally has no execution, wallet or network methods.
    assert trader.execute_signal(SimpleNamespace(dry_run=False), object(), bypass_firewall=bypass) is None
