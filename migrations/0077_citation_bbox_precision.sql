-- How exactly a citation box sits on its value. 'token': the box was measured on the glyphs of
-- the cited words (PDF pages, and HTML pages parsed with exact word geometry). 'line': the box
-- only marks the line (HTML parsed before word geometry was exact). Rows written before this
-- migration keep the 'line' default until their document is parsed and verified again.
ALTER TABLE extract.citations
    ADD COLUMN IF NOT EXISTS bbox_precision TEXT NOT NULL DEFAULT 'line'
    CHECK (bbox_precision IN ('token', 'line'));
