"""
Position monitor: follows wallets that the copy trader's own one-minute scan does not cover.

Hyperliquid's live feed says *that* a wallet traded, not what it now holds, so a fill only
prompts a look at the wallet's positions.  Every wallet is also looked at once a minute, so a
silent or broken feed costs at most that minute.

``drain_signals`` compares the latest look with what was reported before, the way the scan does,
so a position that was opened and closed in between is not copied after the fact.
"""
import json
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

try:
    import websocket as _ws_lib
    HAS_WEBSOCKET = True
except ImportError:
    HAS_WEBSOCKET = False

from src.core import clock_provider
from src.data import hyperliquid_client as hl
from src.data import signal_log

logger = logging.getLogger(__name__)

MAX_WALLETS = 10            # Hyperliquid's limit on wallets with a live feed, per IP address
LOOK_EVERY_S = 60.0
LOOK_GAP_S = 10.0           # At most this often per wallet, however fast it trades
SETTLE_S = 1.0              # Give a fill time to show up in the exchange's position data
HEARTBEAT_S = 30.0          # The exchange closes a connection it has sent nothing on for 60 s
UNREACHABLE_AFTER_S = 180.0
RECONNECT_S = (5, 10, 20, 40, 60)


class _TransientWebSocketLibraryLogFilter(logging.Filter):
    """Suppress websocket-client library noise for expected transient closes."""

    def __init__(self, markers):
        super().__init__()
        self._markers = tuple(str(m).lower() for m in markers if m)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            text = str(record.getMessage()).lower()
        except Exception:
            return True
        return not any(marker in text for marker in self._markers)


@dataclass
class _Wallet:
    trader: Mapping[str, Any]
    reported: Optional[Dict[str, Dict]] = None    # What the last signals were based on
    positions: Optional[Dict[str, Dict]] = None   # Latest successful look; None until the first
    fill_at: Optional[float] = None               # First fill that no look has covered yet
    tried_at: float = -math.inf
    looked_at: float = -math.inf
    looked_ms: int = 0                            # The same moment by the clock
    followed_at: float = field(default_factory=lambda: time.monotonic())


def _held(positions: Mapping[str, Mapping]) -> Dict[str, tuple]:
    return {coin: (p.get("side"), p.get("size")) for coin, p in positions.items()}


class PositionMonitor:
    WS_URL = "wss://api.hyperliquid.xyz/ws"
    _TRANSIENT_CLOSE_MARKERS = (
        "inactive",
        "expired",
        "goodbye",
        "connection to remote host was lost",
        "closed connection",
        "closed normally",
        "connection reset",
        "broken pipe",
        "timed out",
        "ping/pong timed out",
        "no close frame",
        "has no attribute 'sock'",
    )

    def __init__(self, detect: Callable[..., List[Dict]]):
        """``detect(address, old, new, trader, mids)`` turns a change into signals; it is the copy trader's."""
        self._detect = detect
        self._lock = threading.Lock()
        self._wallets: Dict[str, _Wallet] = {}
        self._stopped = threading.Event()
        self._running = False
        self._ws = None
        self._socket = None
        self._connected_at: Optional[float] = None
        self._disconnected_at = time.monotonic()
        self._last_error = ""
        self._reconnects = 0
        self._fills = 0          # Messages with new fills
        self._missed = 0         # Changes that a look found but the feed had not announced
        self._unreachable = 0

    # --- used by the bot's cycles -----------------------------------------------------------

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        loops = [self._look_loop]
        if HAS_WEBSOCKET:
            log = logging.getLogger("websocket")
            if not any(isinstance(f, _TransientWebSocketLibraryLogFilter) for f in log.filters):
                log.addFilter(_TransientWebSocketLibraryLogFilter(self._TRANSIENT_CLOSE_MARKERS))
            loops += [self._feed_loop, self._heartbeat_loop]
        else:
            logger.warning("websocket-client is not installed: followed wallets are only checked once a minute")
        for loop in loops:
            threading.Thread(target=loop, daemon=True, name=f"wallets-{loop.__name__.strip('_')}").start()

    def stop(self) -> None:
        self._running = False
        self._stopped.set()
        self._close()

    def follow(self, traders: Iterable[Mapping[str, Any]]) -> None:
        """Follow exactly these wallets, the first MAX_WALLETS of them.

        Each is the copy trader's row for the wallet, optionally with ``known_positions``, the last
        ones seen elsewhere, and ``exits_only`` for a wallet that we follow just to close our copies.
        """
        wanted: Dict[str, Mapping[str, Any]] = {}
        for trader in traders:
            address = str(trader.get("address") or "").strip().lower()
            if len(wanted) < MAX_WALLETS and hl._is_valid_eth_address(address):
                wanted.setdefault(address, trader)
        with self._lock:
            dropped = [address for address in self._wallets if address not in wanted]
            added = [address for address in wanted if address not in self._wallets]
            for address in dropped:
                del self._wallets[address]
            for address in added:
                self._wallets[address] = _Wallet(wanted[address], reported=wanted[address].get("known_positions"))
            for address, trader in wanted.items():
                self._wallets[address].trader = trader
        for address in dropped:   # First, to stay within the exchange's limit.
            self._send("unsubscribe", address)
        for address in added:
            self._send("subscribe", address)

    def drain_signals(self) -> List[Dict]:
        """Copy signals for whatever changed since the last call."""
        with self._lock:
            pending = [
                (address, wallet, wallet.reported, wallet.positions, {**wallet.trader, "looked_ms": wallet.looked_ms})
                for address, wallet in self._wallets.items()
                if wallet.reported is not None and wallet.positions is not None and wallet.positions is not wallet.reported
            ]
        if not pending:
            return []
        mids = hl.get_all_mids() or {}
        signals: List[Dict] = []
        for address, wallet, before, after, trader in pending:
            try:
                found = self._detect(address, before, after, trader, mids)
            except Exception:
                logger.warning("Could not compare positions of %s; trying again next time", address[:10], exc_info=True)
                continue
            wallet.reported = after
            if trader.get("exits_only"):
                found = [s for s in found if s["type"] in ("copy_close", "copy_scale_out")]
            signals += found
        if signals:
            logger.info("Followed wallets: %d position changes", len(signals))
        return signals

    def get_stats(self) -> Dict:
        with self._lock:
            wallets = list(self._wallets.values())
        connected = self._connected_at is not None
        if not self._running:
            mode = "stopped"
        elif connected:
            mode = "websocket"
        elif not wallets:
            mode = "idle"
        else:
            mode = "reconnecting" if time.monotonic() - self._disconnected_at < 120 else "rest_only"
        return {
            "running": self._running,
            "connected": connected,
            "transport_mode": mode,
            "transport_reason": self._last_error or "not connected",
            "followed_wallets": len(wallets),
            "exits_only_wallets": sum(bool(w.trader.get("exits_only")) for w in wallets),
            "open_positions": sum(len(w.positions or {}) for w in wallets),
            "unreachable_wallets": self._unreachable,
            "reconnects": self._reconnects,
            "feed_fills": self._fills,
            "feed_missed_changes": self._missed,
        }

    def looks(self) -> Dict[str, Dict]:
        """The last look at every followed wallet: when it was, and what the wallet held."""
        with self._lock:
            return {address: {"at": wallet.looked_ms / 1000, "positions": wallet.positions or {},
                              "exits_only": bool(wallet.trader.get("exits_only"))}
                    for address, wallet in self._wallets.items()}

    # --- looking at positions ---------------------------------------------------------------

    def _look_loop(self) -> None:
        while not self._stopped.wait(1.0):
            try:
                self._look_at_due_wallets()
            except Exception:
                logger.warning("Checking followed wallets failed", exc_info=True)

    def _look_at_due_wallets(self) -> None:
        with self._lock:
            wallets = list(self._wallets.items())
        for address, wallet in wallets:
            now = time.monotonic()
            announced = wallet.fill_at is not None and now - wallet.fill_at >= SETTLE_S
            if now - wallet.tried_at >= LOOK_GAP_S and (announced or now - wallet.looked_at >= LOOK_EVERY_S):
                self._look(address, wallet)

        now = time.monotonic()
        unreachable = sum(now - max(w.looked_at, w.followed_at) > UNREACHABLE_AFTER_S for _, w in wallets)
        if unreachable > self._unreachable:
            logger.warning(
                "%d of %d followed wallet(s) could not be looked up for %.0f minutes. Their last known positions are "
                "kept, and their exits will not be noticed until lookups work again.",
                unreachable, len(wallets), UNREACHABLE_AFTER_S / 60)
        self._unreachable = unreachable

    def _look(self, address: str, wallet: _Wallet) -> None:
        wallet.tried_at = began = time.monotonic()
        looked_ms = clock_provider.unix_ms()
        fill_at, wallet.fill_at = wallet.fill_at, None   # A fill from here on needs another look.
        try:
            state = hl.get_user_state(address, force_fresh=True)
            positions = {p["coin"]: p for p in state["positions"] if p["size"] > 0} if state else None
        except Exception as exc:
            logger.debug("Position lookup failed for %s: %s", address[:10], exc)
            positions = None
        if positions is None:
            # Not knowing is not the same as being flat: keep what we knew and ask again soon.
            wallet.fill_at = fill_at or wallet.fill_at
            return
        signal_log.observe_wallet("copy_trade", address, positions, looked_ms=looked_ms)

        connected_at = self._connected_at
        if (wallet.positions is not None and _held(positions) != _held(wallet.positions) and fill_at is None
                and wallet.fill_at is None and connected_at is not None and connected_at < wallet.looked_at):
            self._missed += 1
            if self._missed == 3 and not self._fills:
                logger.warning("The live wallet feed announced none of the last 3 position changes. Followed "
                               "wallets are still checked every minute, but the feed itself seems broken.")
        with self._lock:
            if wallet.reported is None:
                # Positions it already had are not new trades.  A copy, as a new object, still lets the
                # next drain compare our own open copies with this first look.
                wallet.reported = dict(positions)
            wallet.positions, wallet.looked_at, wallet.looked_ms = positions, began, looked_ms

    # --- the live feed ------------------------------------------------------------------------

    def _feed_loop(self) -> None:
        attempt = 0
        while not self._stopped.is_set():
            if not self._wallets:
                self._stopped.wait(1.0)
                continue
            began = time.monotonic()
            try:
                self._ws = _ws_lib.WebSocketApp(
                    self.WS_URL, on_open=self._on_open, on_message=self._on_message,
                    on_error=self._on_error, on_close=self._on_close)
                self._ws.run_forever(ping_interval=30, ping_timeout=15)
            except Exception as exc:
                self._on_error(None, exc)
            self._note_disconnected()
            if self._socket is not None:
                # The library leaves its end open when the exchange closes first, and the
                # exchange allows only a few connections per IP address.
                self._socket.shutdown()
                self._socket = None
            attempt = 1 if time.monotonic() - began > 120 else attempt + 1
            self._reconnects += 1
            self._stopped.wait(RECONNECT_S[min(attempt, len(RECONNECT_S)) - 1])

    def _heartbeat_loop(self) -> None:
        while not self._stopped.wait(HEARTBEAT_S):
            self._send_json({"method": "ping"})

    def _send_json(self, message: Dict) -> None:
        ws = self._ws
        if ws is None or self._connected_at is None:
            return   # Opening a connection subscribes to every wallet.
        try:
            ws.send(json.dumps(message))
        except Exception as exc:
            logger.debug("Live wallet feed send failed: %s", exc)
            self._close()   # Reconnecting subscribes again.

    def _send(self, method: str, address: str) -> None:
        self._send_json({"method": method, "subscription": {"type": "userFills", "user": address}})

    def _close(self) -> None:
        try:
            if self._ws is not None:
                self._ws.close()
        except Exception as exc:
            logger.debug("Live wallet feed close failed: %s", exc)

    def _on_open(self, ws) -> None:
        self._socket = getattr(ws, "sock", None)
        with self._lock:
            self._connected_at = time.monotonic()
            addresses = list(self._wallets)
        logger.info("Live wallet feed connected, following %d wallet(s)", len(addresses))
        for address in addresses:
            self._send("subscribe", address)

    def _on_message(self, _ws, raw: str) -> None:
        try:
            message = json.loads(raw)
            channel, data = message.get("channel"), message.get("data")
        except (ValueError, AttributeError):
            return   # The greeting is plain text.
        if channel == "error":
            logger.warning("Live wallet feed: %s", str(data)[:200])
        if channel != "userFills" or not isinstance(data, dict) or data.get("isSnapshot") or not data.get("fills"):
            return
        with self._lock:
            wallet = self._wallets.get(str(data.get("user") or "").lower())
        if wallet is None:
            return
        if not self._fills:
            logger.info("Live wallet feed is working: first trade received")
        self._fills += 1
        if wallet.fill_at is None:
            wallet.fill_at = time.monotonic()

    def _on_error(self, _ws, error) -> None:
        self._last_error = str(error or "unknown error")[:200]
        expected = any(marker in self._last_error.lower() for marker in self._TRANSIENT_CLOSE_MARKERS)
        logger.log(logging.INFO if expected else logging.WARNING, "Live wallet feed: %s", self._last_error)

    def _on_close(self, _ws, code=None, reason=None) -> None:
        self._last_error = f"closed ({code or 'no code'} {reason or ''})".replace(" )", ")")
        self._note_disconnected()

    def _note_disconnected(self) -> None:
        if self._connected_at is not None:
            self._connected_at = None
            self._disconnected_at = time.monotonic()
