---
name: docmind-quality
description: Guides testing, security checks, Git hygiene, README maintenance, error handling, and portfolio readiness reviews for DocMind AI.
---

# DocMind Quality Skill

## Purpose

Guide all quality assurance work: testing, security checks, Git hygiene, README maintenance, error handling, and portfolio readiness.

## Testing Standards

### Test Commands
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### All 69 Tests Must Pass
- `tests/test_retrieval.py` — BM25, RRF, Qdrant search
- `tests/test_ui.py` — Streamlit UI integration
- `tests/test_multi_pdf.py` — Multi-PDF filtering & deduplication
- `tests/test_multi_pdf_e2e.py` — End-to-end pipeline
- `tests/test_rag_accuracy.py` — RAG accuracy matrix

### Test Addition Rules
- Add regression tests for every new feature.
- Add regression tests for every bug fix.
- Distinguish mocked, cached, offline, and live results.
- Never claim a test passed unless it was actually executed.

## Security Checks

### Secrets
- `.env` — **never commit**. Contains GEMINI_API_KEY, QDRANT_URL, QDRANT_API_KEY.
- `.streamlit/secrets.toml` — **never commit**.
- `.gitignore` must exclude: `.env`, `*.env`, `.streamlit/secrets.toml`, `data/pdfs/*.pdf`.
- Rotate any exposed credentials immediately.

### PII Protection
- `sample.pdf` contains real personal data (name, email, phone, LinkedIn, GitHub).
- `data/processed/chunks.json` and `pages.json` contain extracted PII.
- Review `data/processed/` before any GitHub commit.
- Do not commit PDFs or processed data containing personal information.

### Error Handling
- Missing credentials: show friendly error message, not raw API errors.
- Missing chunks.json: show helpful warning, don't crash.
- Qdrant network errors: fall back to BM25 gracefully.
- Gemini API errors: catch and display user-friendly message.
- Empty/invalid PDFs: skip with clear message.

## Git Hygiene

- Do not modify existing Git history.
- Do not push to GitHub without approval.
- Do not deploy without approval.
- Do not delete indexed data or Qdrant collections without approval.
- Commit messages should be descriptive and follow conventional format.
- Run full test suite before every commit.

## README Maintenance

- Keep `README.md` accurate: features, architecture, quickstart, test commands.
- Update when dependencies change.
- Update when environment variables change.
- Update when UI or behavior changes.

## Portfolio Readiness

- Professional Dark Mode UI only.
- Working PDF upload → index → Q&A → citations flow.
- Source citations with filename and page numbers.
- Duplicate detection (SHA-256).
- Document filtering (single doc or all docs).
- Clean repository (no secrets, no PII, no build artifacts).
- Working test suite (69/69 passing).
- Documentation: README, AGENTS.md, ROADMAP.md.

## Files Involved

| File | Purpose |
|------|---------|
| `.gitignore` | Excludes secrets, PII, build artifacts |
| `AGENTS.md` | Project conventions and rules |
| `docs/ROADMAP.md` | Development phases and status |
| `README.md` | User-facing documentation |
| `tests/` | All test files |
| `app.py` | Error handling, credential checks |
| `data/processed/` | May contain PII — review before commit |

## Checklist Before Marking Any Task DONE

- [ ] All 69 tests pass
- [ ] No secrets or API keys in committed files
- [ ] No PII (sample.pdf data) in committed files
- [ ] Dark Mode Only — no light mode elements
- [ ] Custom BM25 + RRF preserved (no third-party RAG framework)
- [ ] Error handling is user-friendly (no raw API errors)
- [ ] README and ROADMAP updated