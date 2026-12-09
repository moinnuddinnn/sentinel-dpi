CREATE TABLE IF NOT EXISTS cortex_outbox (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,

    model_digest TEXT NOT NULL,

    event_id TEXT NOT NULL,

    observed_ms INTEGER NOT NULL,

    payload BLOB NOT NULL,

    response BLOB,

    UNIQUE(model_digest, event_id)
);
