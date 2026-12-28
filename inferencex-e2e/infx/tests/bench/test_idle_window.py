from infx.bench import idle_window


def test_unwritable_idle_window_warns_and_returns_so_the_client_still_runs(
    tmp_path, monkeypatch, capsys
):
    slept: list[int] = []
    monkeypatch.setattr(idle_window.time, "sleep", slept.append)
    (tmp_path / idle_window.FILENAME).mkdir()

    idle_window.hold(tmp_path, 60)

    assert slept == [60]
    assert (tmp_path / idle_window.FILENAME).is_dir()
    assert "WARNING: idle window not recorded" in capsys.readouterr().err
