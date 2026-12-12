# SourceTrace

SourceTrace turns public financial documents into numbers you can check. It reads SEC EDGAR 10-K and 10-Q filings, UK Companies House registry data and synthetic invoices, extracts values with an LLM, and publishes a value only when its citation, scale and period all verify against the source page. Anything that does not verify goes to a review queue instead of the site.

Live proof site: https://winterstim.github.io/sourcetrace/

Every published value on the site links to the page it came from, with the value highlighted. A daily run also publishes the same data as an Excel workbook and a Google Sheet.

## What it does

1. **Collects sources.** Filings from SEC EDGAR, company records from SEC EDGAR and Companies House, and deterministic synthetic invoices.
2. **Extracts with an LLM.** The model proposes a value and the page words it read it from. Its answer is a claim, not a result.
3. **Verifies every claim.** The claim is checked against the parsed page. If it passes, the value is published with its citation. If not, it is held back with a reason code.
4. **Reconciles registry rows.** A messy ledger is cleaned, matched against the registry and loaded. Every input row is either loaded or quarantined, and the run proves the counts add up.
5. **Publishes.** A static proof site, an Excel workbook and (optionally) a Google Sheet, behind publishing gates that fail the build on a leaked secret, personal data, an empty site or a broken link.

## Verification gates

A value is published only if all of these hold. The LLM output is never trusted on its own.

- **Citation.** The words the model cites exist on the cited page, and the value matches those words after normalization (digits, currency, dates, signs).
- **Row label.** For statement-style values (revenue, operating income, cash and cash equivalents), the cited number sits in a row whose label matches the field, and the whole table cell matches rather than part of it.
- **Scale.** If the table is stated in thousands or millions, that scale word must be found in the document where the table declares it, and the value is scaled by it. A scale carried over from an earlier table on a split page is labelled as such.
- **Period.** The cited number must be in the column for the period the field asks for (for example the latest period), not a prior-year column.
- **Page quality.** Values from low-confidence OCR are not published.

A claim that fails any gate is stored with a reason code such as `TOKEN_MISMATCH`, `VALUE_MISMATCH`, `SCALE_UNVERIFIED` or `NO_CITATION`, and appears on the site only as a count in the review queue.

Some values (for example a company's name or CIK taken from the EDGAR record) come from trusted registry metadata and have no page to cite. They are labelled "from SEC EDGAR metadata" on the site and in the workbook.

## Architecture

A uv workspace of two shared packages and seven services, backed by Postgres.

| Path | Role |
| --- | --- |
| `packages/platform` | Settings, Postgres access, SQL migrations, run tracking, the `platform_cli` entry point |
| `packages/core_verify` | Document parser (PDF, OCR, HTML with deterministic page geometry), token ids and boxes, and the verification gates. No database, no LLM |
| `services/llm-adapter` | One interface over OpenAI, Anthropic, Gemini and Muse, with structured output, retries, rate pacing, a circuit breaker and a call log |
| `services/ingest-docs` | Downloads EDGAR filings and generates synthetic invoices; writes documents and a manifest |
| `services/registry-sync` | Syncs SEC EDGAR company facts and Companies House records for a watchlist |
| `services/extract` | Selects relevant pages, chunks long documents, calls the model, verifies each claim, stores verified values and review items |
| `services/clean-reconcile` | Stages, validates and loads tabular ledger data; matches rows to the registry; proves row conservation |
| `services/mcp-bench` | Benchmark harness and a local MCP server for scoring extraction against a golden set |
| `services/report` | Builds the static site, the Excel workbook and the Google Sheet, and runs the publishing gates |

The daily pipeline runs the stages in order:

```
migrate -> ingest_docs -> registry_sync -> extract -> clean_reconcile -> report
```

If extraction fails (quota, provider outage), the report still builds from the last good data in the database and the run is marked failed after the site deploys, so the failure stays visible.

## Run it locally

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker, and Tesseract for OCR of scanned PDFs.

```sh
uv sync --all-packages --locked

docker run -d --name sourcetrace-pg -p 5432:5432 \
  -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=sourcetrace_platform postgres:16

export ENV=local
export DATABASE_URL=postgres://postgres:postgres@localhost:5432/sourcetrace_platform
```

Everything below up to the report works offline and needs no API key:

```sh
uv run python -m platform_cli migrate
uv run python -m ingest_docs run --source synthetic --synthetic-count 3
uv run python -m clean_reconcile run --input fixtures/messy_ledger/sample.csv --format csv
uv run python -m extract doc-types
```

Fetching EDGAR filings and registry data needs network access and `SEC_USER_AGENT`; extraction needs a provider key. `report build` refuses to publish an empty site, so it succeeds only after `extract run` has verified at least one value:

```sh
uv run python -m ingest_docs run --source edgar --watchlist services/registry-sync/config/watchlist.yaml
uv run python -m registry_sync sync --source all
uv run python -m extract run --latest
uv run python -m report build --target all --skip-sheets
```

The site is written to `dist/site` and the workbook to `dist/portfolio_report.xlsx`. Add `--target sheets` (and the Google variables below) to update the Google Sheet.

### Tests

The test suite creates a throwaway database on the local Postgres, so start the container above first. No network or API key is needed.

```sh
EXTRACT_PROVIDER=openai EXTRACT_MODEL=gpt-4o-mini \
EXTRACT_REQUESTS_PER_MINUTE=0 EXTRACT_RETRY_MAX_TOTAL_WAIT_S=180 \
uv run pytest
```

Static checks:

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy $(find packages services -maxdepth 2 -name src -type d)
```

## Configuration

Settings are read from environment variables; copy `.env.example` to `.env` for local use. Names only:

| Variable | Used for |
| --- | --- |
| `ENV`, `DATABASE_URL`, `DATA_DIR`, `LOG_LEVEL` | Runtime environment, Postgres connection, local data directory, log level |
| `SEC_USER_AGENT` | The identifying User-Agent SEC EDGAR requires |
| `COMPANIES_HOUSE_API_KEY` | Companies House REST API |
| `EXTRACT_PROVIDER`, `EXTRACT_MODEL` | Extraction provider (`openai`, `anthropic`, `google`, `meta_muse`) and model |
| `EXTRACT_REQUESTS_PER_MINUTE`, `EXTRACT_RETRY_MAX_TOTAL_WAIT_S` | Request pacing and retry budget |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` | Provider keys |
| `MUSE_API_KEY`, `MUSE_BASE_URL`, `MUSE_MODEL` | Muse provider |
| `GOOGLE_SERVICE_ACCOUNT_JSON`, `GOOGLE_SHEET_ID` | Google Sheets export |
| `SITE_BASE_URL` | Public site address used in proof links inside the workbook |

## Daily workflow

`.github/workflows/daily-pipeline.yml` runs the pipeline above on GitHub Actions and deploys the site to GitHub Pages. It currently starts by manual dispatch from `main`; the cron schedule is documented in the file and can be switched back on.

- Secrets: `DATABASE_URL`, `SEC_USER_AGENT`, `COMPANIES_HOUSE_API_KEY`, `GEMINI_API_KEY`, `MUSE_API_KEY`, `GOOGLE_SERVICE_ACCOUNT_JSON`, `GOOGLE_SHEET_ID`
- Variables: `EXTRACT_PROVIDER`, `EXTRACT_MODEL`, `MUSE_MODEL`, `SITE_BASE_URL` (all optional; the defaults are the Gemini free tier and the repository's Pages address)

The Google Sheet is written only after the site and workbook pass every gate, and a Sheets failure is a warning that never blocks the deploy. `ci.yml` runs lint, format, type checks, a secret scan, migrations and the full test suite on every push to main and on every pull request to main.

## Providers

The default provider is the Gemini free tier, paced to stay within its request limit. OpenAI, Anthropic and Muse are supported through the same adapter; choose one with `EXTRACT_PROVIDER` and `EXTRACT_MODEL` or the `--provider` and `--model` flags of `extract run`. The provider changes who proposes a value, not what gets published: every claim goes through the same gates.

## Limits

- The statement-style row labels and period rules target US GAAP filings. They were tuned on ten filings, so expect misses (values sent to review) on filings with unusual labels. A miss is held back, not published wrongly.
- Values taken from registry metadata have no page highlight and are labelled as metadata.
- HTML filings have no fixed pages. SourceTrace lays words out on a virtual page, so highlights are exact on the number where word geometry is available and are marked "line-level" where only the line holding the value is known.
- The integration examples on the site (API request, webhook) are an illustrative sketch. There is no hosted API.

## License

MIT, see [LICENSE](LICENSE).
