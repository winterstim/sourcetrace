-- Verified values come either from the document (cited tokens) or from trusted registry
-- metadata (for example the SEC EDGAR filing record). Metadata values carry no citation row.
ALTER TABLE extract.verified_extractions
    ADD COLUMN IF NOT EXISTS provenance TEXT NOT NULL DEFAULT 'document'
        CHECK (provenance IN ('document', 'metadata')),
    ADD COLUMN IF NOT EXISTS provenance_detail TEXT;
