"""The defaults of every stage (config/iteration.yaml), read once per process.

A sample may narrow them with its own `pipeline.yaml` (iterations/<sample>/ or iterations/Custom/<sample>/), read on
top of the defaults for every command on that sample (`use_sample`, called by the CLI):
    approaches: [A, B, E]      the approaches read, shown and fine-tuned on this sample, by label; the first is the
                               main one (default: every approach of the configuration, A first); E is the mean of the
                               members named
    <section>: {key: value}    overrides of a section's keys (e.g. labels: {auto_models: [B]})
PHerc0211_Custom uses it (approaches A and B, E their mean; 2026-10-19); every other sample runs the
defaults."""
from __future__ import annotations

import functools

import yaml

from ink_iter import paths

_sample: str | None = None


@functools.lru_cache(maxsize=1)
def load() -> dict:
    return yaml.safe_load(paths.config_file().read_text(encoding="utf-8"))


def use_sample(sample: str | None) -> None:
    """Every later `section` / `approaches_only` call reads `sample`'s pipeline.yaml on top of the defaults."""
    global _sample
    _sample = sample
    sample_overrides.cache_clear()


@functools.lru_cache(maxsize=1)
def sample_overrides() -> dict:
    """The current sample's pipeline.yaml ({} when none, or no sample is set)."""
    if not _sample:
        return {}
    p = paths.iterations(_sample, "pipeline.yaml")
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.exists() else {}


def section(name: str) -> dict:
    out = dict(load()[name])
    ov = sample_overrides().get(name)
    if isinstance(ov, dict):
        out.update(ov)
    return out


def approaches_only() -> list[str] | None:
    """The labels of the approaches the current sample uses (its pipeline.yaml `approaches`), or None: all of them."""
    v = sample_overrides().get("approaches")
    return [str(x).strip().upper() for x in v] if v else None
