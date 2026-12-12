-- A source file that was lost and restored from a refetch can differ from the original by a few
-- bytes (SEC injects a bot-manager script that changes on every fetch). doc_id stays the hash of
-- the original bytes and the identity of the document everywhere; file_sha256 records the hash
-- of the bytes now on disk when they are not the original, so readers can still check the file.
-- NULL means the file on disk is the original, whose SHA-256 equals doc_id.
ALTER TABLE ingest_docs.documents
    ADD COLUMN IF NOT EXISTS file_sha256 TEXT;

ALTER TABLE ingest_docs.documents
    DROP CONSTRAINT IF EXISTS documents_file_sha256_format;
ALTER TABLE ingest_docs.documents
    ADD CONSTRAINT documents_file_sha256_format
    CHECK (file_sha256 IS NULL OR file_sha256 ~ '^[0-9a-f]{64}$');
