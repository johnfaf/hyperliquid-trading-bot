-- The learned forecast and its price store are no longer part of the bot
-- (docs/strategy-check.md says why).  Up to 300,000 rows a day went into
-- these tables, and nothing reads them now.  They stay, empty, so that an
-- older release can still start on this database and fill them again.
TRUNCATE TABLE features, candles, candle_sync_state, alpha_predictions, alpha_model_runs;
