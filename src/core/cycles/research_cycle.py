"""The daily search: which wallets trade like a person and make money, and what the bot can learn from them."""
import logging

logger = logging.getLogger(__name__)


def run_discovery(container) -> None:
    """Raises if the exchange does not answer, so that the search starts again soon and not a day later."""
    if container.discovery is None:
        logger.warning("The wallet search is not available")
        return
    people = container.discovery.run_discovery_cycle()
    finder = container.identifier
    if finder:
        try:
            finder.refresh_market_context()
            finder.save_identified_strategies([found for wallet in people for found in finder.identify_strategies(wallet)])
        except Exception:
            logger.error("What the wallets do now was not stored as strategies", exc_info=True)
