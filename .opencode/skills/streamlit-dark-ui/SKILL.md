---
name: streamlit-dark-ui
description: Guides Streamlit UI changes using a consistent professional Dark Mode design for DocMind AI.
---

# Streamlit Dark Mode UI Skill

## Purpose

Guide all Streamlit UI changes for DocMind AI using a consistent professional Dark Mode design system.

## Dark Mode Only Rule

- **The application is DARK MODE ONLY.** Never introduce Light Mode.
- `st.set_page_config` and `.streamlit/config.toml` must use `base = "dark"`.
- All custom CSS must use dark surface colors (`#0B0F19`, `#131B2E`, `#1A233A`).
- Never add a theme toggle or light-mode stylesheet.

## Design Tokens

| Token | Value | Usage |
|-------|-------|-------|
| `c_app_bg` | `#0B0F19` | App background |
| `c_surface` | `#131B2E` | Card/surface background |
| `c_surface_subtle` | `#1A233A` | Subtle surface |
| `c_border` | `#26324D` | Borders |
| `c_text_primary` | `#F8FAFC` | Primary text |
| `c_text_secondary` | `#94A3B8` | Secondary text |
| `c_text_muted` | `#64748B` | Muted text |
| `c_accent` | `#8B5CF6` | Violet accent |
| `c_accent_hover` | `#A78BFA` | Accent hover |

## UI Component Guidelines

### Sidebar
- Navigation brand box with logo and title.
- PDF file uploader with dropzone styling.
- Document status (chunk count, document list).
- Top-K slider (1–5).
- Clear Chat button.
- Credential warning (hidden visually via CSS for tests).
- Dark mode only — no theme switcher.

### Main Area
- Top navigation bar with breadcrumb and upgrade badge.
- Hero stage with orb animation (initial state).
- Suggested inquiry cards (3×2 grid).
- Chat messages with user/bot styling.
- Source citation expanders with badge pills.
- Right activity panel (document stats, indexed docs, session queries).

### Chat Messages
- User messages: violet gradient background (`#7C3AED` → `#8B5CF6`).
- Assistant messages: dark surface (`#131B2E`) with border.
- Source citations: inline badge pills with `[SOURCE X]`.
- Expander for retrieved sources below each assistant response.

## Accessibility & Contrast

- WCAG AA contrast minimum for all text/background combinations.
- Focus indicators on interactive elements.
- Readable font sizes (12px minimum for body, 13px+ for headings).
- `Plus Jakarta Sans` font family for UI text.
- `Material Symbols Rounded` for icons.

## Responsiveness

- 2-column layout: center workspace (2.4×) + right activity pane (1.0×).
- `max-width: 1440px` on main container.
- Cards stack appropriately on narrow screens.

## Visual Verification

- Never introduce nonfunctional UI elements (fake buttons, broken links).
- All buttons must have clear labels and actions.
- Streamlit Deploy button hidden (`data-testid="stDeployButton"`).
- Main menu and footer hidden.
- Toolbar mode: `viewer` (`.streamlit/config.toml`).

## Files Involved

- `app.py` — All UI code, CSS, and layout.
- `.streamlit/config.toml` — Streamlit theme and server config.

## Tests

- `tests/test_ui.py` — Streamlit AppTest integration tests (42 total).
- All UI tests must pass after any UI change.