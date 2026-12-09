"""Durable, model-isolated CORTEX observation journal."""

import sqlite3
import threading

from pathlib import Path

from risk.cortex.runtime import cortex_shadow_pb2 as pb


MAX_JOURNAL_ROWS = 4096


class JournaledEngine:

    def __init__(self, engine, path):
        if engine.observations != 0:
            raise ValueError("Journal requires a fresh engine")

        self.engine = engine
        self.digest = engine.digest
        self.lock = threading.Lock()
        self.failed = False

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.db = sqlite3.connect(
            path,
            timeout=5,
            check_same_thread=False,
        )

        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")

        self.db.execute("""
            CREATE TABLE IF NOT EXISTS observations (
                model_digest TEXT NOT NULL,
                sequence INTEGER NOT NULL,
                event_id TEXT NOT NULL,
                payload BLOB NOT NULL,
                response BLOB NOT NULL,
                PRIMARY KEY(model_digest, sequence),
                UNIQUE(model_digest, event_id)
            )
        """)

        self.db.commit()

        self.restore()

    def restore(self):
        count, latest = self.db.execute("""
            SELECT COUNT(*), COALESCE(MAX(sequence), 0)
            FROM observations
            WHERE model_digest = ?
        """, (self.digest,)).fetchone()

        self.count = count
        self.last_sequence = latest

        if count == 0:
            return

        # Earlier memory epochs are intentionally discarded
        # under the existing bounded-memory reset policy.
        epoch = (count - 1) // self.engine.reset_after

        remaining = (
            (count - 1) % self.engine.reset_after
        ) + 1

        rows = self.db.execute("""
            SELECT sequence, event_id, payload
            FROM observations
            WHERE model_digest = ?
            ORDER BY sequence DESC
            LIMIT ?
        """, (self.digest, remaining)).fetchall()

        self.engine.memory_epoch = epoch

        for sequence, event_id, payload in reversed(rows):
            request = pb.ShadowEvent.FromString(payload)

            if (
                request.sequence != sequence
                or request.event_id != event_id
                or request.model_sha256 != self.digest
            ):
                raise ValueError("Journal replay mismatch")

            self.engine.observe(request)

    def observe(self, request):
        if not 0 < request.sequence <= (2**63 - 1):
            raise ValueError("Invalid observation sequence")

        if request.model_sha256 != self.digest:
            raise ValueError("Observation model mismatch")

        payload = request.SerializeToString(
            deterministic=True
        )

        with self.lock:
            if self.failed:
                raise RuntimeError(
                    "Journal requires service restart"
                )

            previous = self.db.execute("""
                SELECT payload, response
                FROM observations
                WHERE model_digest = ?
                  AND (
                      sequence = ?
                      OR event_id = ?
                  )
            """, (
                self.digest,
                request.sequence,
                request.event_id,
            )).fetchone()

            if previous is not None:
                original, response = previous

                if original != payload:
                    raise ValueError(
                        "Conflicting observation replay"
                    )

                return pb.ShadowAssessment.FromString(
                    response
                )

            if request.sequence <= self.last_sequence:
                raise ValueError(
                    "Observation sequence is stale"
                )

            if self.count >= MAX_JOURNAL_ROWS:
                raise RuntimeError(
                    "Journal retention limit reached"
                )

            response = self.engine.observe(request)

            response.sequence = request.sequence

            try:
                with self.db:
                    self.db.execute("""
                        INSERT INTO observations (
                            model_digest,
                            sequence,
                            event_id,
                            payload,
                            response
                        )
                        VALUES (?, ?, ?, ?, ?)
                    """, (
                        self.digest,
                        request.sequence,
                        request.event_id,
                        payload,
                        response.SerializeToString(
                            deterministic=True
                        ),
                    ))

            except sqlite3.Error:
                # In-memory state may have advanced.
                # Refuse further inference until recovery
                # from the committed journal on restart.
                self.failed = True
                raise

            self.last_sequence = request.sequence
            self.count += 1

            return response

    def close(self):
        with self.lock:
            self.db.close()
