import pytest

from video_recognition.web import launcher


@pytest.fixture
def fake_ollama(monkeypatch):
    """Ollama that is down until started; records start and stop."""
    state = {"up": False, "started": 0, "stopped": 0}

    def start():
        state["up"] = True
        state["started"] += 1

        def stop():
            state["up"] = False
            state["stopped"] += 1

        return stop

    monkeypatch.setattr(launcher, "answers", lambda url: state["up"])
    monkeypatch.setattr(launcher.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(launcher, "_start_ollama", start)
    return state


def test_ollama_is_started_and_stopped_again(fake_ollama):
    with launcher.ollama_running():
        assert fake_ollama["up"]
    assert (fake_ollama["started"], fake_ollama["stopped"]) == (1, 1)
    assert not fake_ollama["up"]


def test_a_running_ollama_is_left_alone(fake_ollama):
    fake_ollama["up"] = True
    with launcher.ollama_running():
        pass
    assert (fake_ollama["started"], fake_ollama["stopped"]) == (0, 0)
    assert fake_ollama["up"]


def test_ollama_is_stopped_even_when_the_server_fails(fake_ollama):
    with pytest.raises(RuntimeError), launcher.ollama_running():
        raise RuntimeError("server crashed")
    assert fake_ollama["stopped"] == 1


def test_without_ollama_installed_the_server_still_starts(fake_ollama, monkeypatch):
    monkeypatch.setattr(launcher.shutil, "which", lambda name: None)
    with launcher.ollama_running():
        pass
    assert fake_ollama["started"] == 0


def test_a_second_launch_just_opens_the_running_one(monkeypatch):
    opened = []
    monkeypatch.setattr(launcher, "port_in_use", lambda port: True)
    monkeypatch.setattr(launcher, "answers", lambda url: True)
    monkeypatch.setattr(launcher.webbrowser, "open", opened.append)
    assert launcher.main([]) == 0
    assert opened == ["http://127.0.0.1:8150"]


def test_a_port_taken_by_another_program_is_an_error(monkeypatch):
    monkeypatch.setattr(launcher, "port_in_use", lambda port: True)
    monkeypatch.setattr(launcher, "answers", lambda url: False)
    assert launcher.main(["--no-browser"]) == 1


def test_reload_runs_the_app_factory_by_import_string(monkeypatch):
    import uvicorn

    calls = []
    monkeypatch.setattr(launcher, "port_in_use", lambda port: False)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append((app, kw)))
    assert launcher.main(["--reload", "--no-browser", "--no-ollama"]) == 0
    app, kw = calls[0]
    assert app == "video_recognition.web.app:create_app"
    assert kw["factory"] and kw["reload"]
    assert kw["reload_dirs"][0].endswith("video_recognition")
