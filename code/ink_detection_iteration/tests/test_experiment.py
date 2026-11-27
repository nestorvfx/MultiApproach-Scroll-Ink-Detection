"""`ink-iter experiment`: an earlier iteration's labels go underneath only when --base-labels asks for them (until
2026-10-20 the current iteration's labels always did: the option's variable was the current iteration's number)."""
import pytest

from ink_iter import approaches, archive, config, experiment, iteration


class Stop(Exception):
    pass


def test_base_labels_only_when_asked(monkeypatch):
    config.use_sample(None)
    seen = {}
    monkeypatch.setattr(iteration, "load_state", lambda s: {"iteration": 3})
    monkeypatch.setattr(archive, "load", lambda s: object())
    monkeypatch.setattr(approaches, "approach", lambda key: {"label": key, "id": key})
    monkeypatch.setattr(iteration, "start_iteration", lambda st, ap, f: 0)
    monkeypatch.setattr(iteration, "model_checkpoint", lambda st, j, ap: "x.pth")
    monkeypatch.setattr(iteration, "auto_sheet_shorts", lambda st, sc, a: None)

    def compile_all(*args, **kwargs):
        seen.update(base=kwargs["base"], auto_from=kwargs["auto_from"])
        raise Stop

    monkeypatch.setattr(iteration, "compile_all", compile_all)
    with pytest.raises(Stop):
        experiment.run("S", "n", model="B", auto="none")
    assert seen["base"] is None and seen["auto_from"] == 3
    with pytest.raises(Stop):
        experiment.run("S", "n", model="B", auto="none", base=2)
    assert seen["base"] == 2
