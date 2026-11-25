-- Migration 054: Add text_fingerprint to expressions for near-duplicate detection.
--
-- A MinHash signature (128 permutations, 3-character shingles) stored as a hex string.
-- Used to identify verbatim or near-verbatim textual duplication across distinct work_ids,
-- which can produce false triadic consensus (e.g., three audio editions of the same
-- Bible passage forming a high-weight triangle).
--
-- Design decisions:
--   - NULL = not yet fingerprinted. Missing provenance means unknown, not independent.
--     The clique filter treats NULL fingerprints conservatively (does not block).
--   - Only expressions with len(content) >= 120 are fingerprinted. Boilerplate-length
--     chunks (<120 chars) have too few 3-char shingles for reliable Jaccard estimation
--     and are already excluded from meaningful clique detection.
--   - Partial index on non-NULL fingerprints only: the ~116k existing expressions that
--     are NULL do not incur index overhead until backfilled.
--
-- Consumers:
--   src/audiobench/memory/fingerprint.py    — compute_minhash(), minhash_similar()
--   src/audiobench/memory/graph_linker.py   — computed at ingest time
--   src/audiobench/memory/synthesis_retriever.py — clique filter
--   src/audiobench/community/community_service.py — bridge pair filter

ALTER TABLE expressions ADD COLUMN text_fingerprint TEXT DEFAULT NULL;

CREATE INDEX IF NOT EXISTS ix_expressions_text_fingerprint
    ON expressions (text_fingerprint)
    WHERE text_fingerprint IS NOT NULL;
