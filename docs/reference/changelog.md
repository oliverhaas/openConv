# Changelog

## 0.1.0.dev0 (unreleased)

### Packaging and tooling

- New package `openconv` in a `src/` layout. It replaces the 2020 code, which stays in the git history at commit
  0d44c57. The public API is empty until milestone M2 of the design spec.
- Python >= 3.12; `pyproject.toml` for uv; `setup.py` compiles every `.pyx` under `src/openconv`.
- pytest (tests marked `slow` are skipped by default), ruff, ty and pre-commit; GitHub Actions CI on Linux (3.12 to
  3.14t) and macOS (3.14), and a workflow started by hand for the slow tests.
- Documentation with mkdocs-material. The design documents in `docs/superpowers/` are not part of the site.
- The 2020 coefficient tables and the openAbel tables that the table tests use are in `tests/data/`.
