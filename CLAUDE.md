# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Personal website/blog (https://a-morariu.github.io) built with [Quarto](https://quarto.org) and published via GitHub Pages. Content is `.qmd` files; there is no test suite or linter.

## Commands

- `quarto preview` — live-reload dev server
- `quarto render` — build the whole site into `docs/`
- `quarto render posts/<post-dir>/index.qmd` — render a single post
- `scripts/new.sh post "Title"` / `scripts/new.sh talk "Title"` — create a new post (draft) or talk from `_templates/`

Publishing checklist: `scripts/new.sh` → write → set `draft: false` → `uv run quarto render` → commit sources plus `docs/` and `_freeze/`. Use `uv run quarto render` (not plain `quarto render`) so re-executed code cells use the project env.

Python env is managed with `uv` (`pyproject.toml`, `uv.lock`, Python 3.14, constrained to `<3.15`): `uv sync`, then run Quarto with the `.venv` active so code cells use it (JAX, distrax, gemlib, etc.). `gemlib` is pinned to 0.16.3, which brings in `tfp-nightly` (the `tensorflow_probability` module) and needs `jax>=0.12`, `numpy>=2.2`.

## Architecture

- **`docs/` is the committed build output** and is what GitHub Pages serves (`output-dir: docs` in [_quarto.yml](_quarto.yml)). After changing content, re-render and commit `docs/` along with the sources. Don't hand-edit files in `docs/`.
- **`_freeze/` is also committed.** [posts/_metadata.yml](posts/_metadata.yml) sets `freeze: auto`, so posts with executed code cells are only re-executed when their source changes; otherwise cached results are reused. Commit updated `_freeze/` entries with new/edited posts.
- Top-level pages: [index.qmd](index.qmd), [about.qmd](about.qmd), [posts.qmd](posts.qmd) (a grid listing over `posts/`, with RSS feed), [talks.qmd](talks.qmd). Navbar and footer are defined in [_quarto.yml](_quarto.yml).
- **Posts** live in `posts/YYYY-MM-DD-slug/index.qmd` with images alongside. Folder-wide defaults (author, toc, banner title) come from `posts/_metadata.yml`, so don't repeat `author:` per post. Front matter used by the listing: `title`, `description`, `date` (MM-DD-YYYY), `categories`, `image`. Keep images around 1600 px wide.
- **Talks** live in `talks/<date>-<name>/`. Templates are in `_templates/` (`post.qmd`, `talk.qmd`); folders starting with `_` are ignored by Quarto.
- **Home page** "Latest" sections are Quarto listings over `posts/` and `talks/` and update automatically.
- **Publishing workflow**: `.github/workflows/publish.yml` is manual-only (`workflow_dispatch`) and assumes Pages source is set to GitHub Actions. Until then, Pages serves the committed `docs/`.
- Theming: light = `lux`, dark = `slate`, both with [styles.scss](styles.scss) (`styles.css` is also present). Font Awesome icons come from `_extensions/quarto-ext/fontawesome` (`{{< fa ... >}}` shortcode).
- `Resume_AMorariu.pdf` / `CV_AMorariu.pdf` in the root are linked from the navbar; Quarto copies them into `docs/`.
- `.backup` files (`poetry.lock.backup`, `pyroject.toml.backup`) are legacy; ignore.
