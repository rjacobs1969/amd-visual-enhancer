"""The command line, the worker process and the window."""

import json
import os
import subprocess
import sys
import time

import pytest
from conftest import ffmpeg

from amd_visual_enhancer import cli
from amd_visual_enhancer.pipeline import save_image
from amd_visual_enhancer.settings import Settings


@pytest.fixture
def files(tmp_path, picture):
    folder = tmp_path / "in"
    folder.mkdir()
    save_image(picture, None, {}, folder / "a.png", 95)
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=128x96:r=10:d=1", "-c:v", "libx264", folder / "b.mp4")
    (folder / "notes.txt").write_text("not a picture")
    return folder


def test_command_line_on_a_folder(gpu, files, tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    command = ["enhance", str(files), "-o", str(out), "--model", "anime", "--scale", "1", "--encoder", "cpu"]
    assert cli.main(command) == 0
    assert sorted(p.name for p in out.iterdir()) == ["a_enhanced.png", "b_enhanced.mp4"]
    target = ["enhance", str(files / "a.png"), "-o", str(out / "a_enhanced.png"), "--model", "none"]
    assert cli.main(target) == 1 and "already exists" in capsys.readouterr().err
    assert cli.main([*target, "--overwrite"]) == 0
    assert cli.main(["enhance", str(files / "notes.txt")]) == 1


def test_worker(gpu, files, tmp_path):
    settings = Settings(model="none", scale=1, codec="ffv1").to_dict()
    slow = Settings(model="photo", scale=4).to_dict()
    jobs = [
        {"id": 1, "job": "preview", "input": str(files / "b.mp4"), "seconds": 0.5, "settings": settings,
         "before": str(tmp_path / "1.bmp"), "after": str(tmp_path / "2.bmp")},
        {"id": 2, "job": "enhance", "input": str(tmp_path / "missing.png"), "settings": settings},
        {"id": 3, "job": "enhance", "input": str(files / "b.mp4"), "settings": slow},
        {"id": 4, "job": "enhance", "input": str(files / "a.png"), "folder": str(tmp_path / "new"), "settings": settings},
    ]  # fmt: skip
    worker = subprocess.Popen([sys.executable, "-m", "amd_visual_enhancer", "worker"], text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE)  # fmt: skip
    try:
        for job in jobs:
            worker.stdin.write(json.dumps(job) + "\n")
        worker.stdin.flush()
        seen, open_ids = {}, {1, 2, 3, 4}
        while open_ids:
            event = json.loads(worker.stdout.readline())
            if event["event"] == "progress" and event["id"] == 3:
                worker.stdin.write('{"cancel": 3}\n')
                worker.stdin.flush()
            if event["event"] in ("done", "error", "cancelled"):
                seen[event["id"]] = event
                open_ids.discard(event["id"])
        worker.stdin.close()
        assert worker.wait(10) == 0
    finally:
        worker.kill()
    assert [seen[i]["event"] for i in (1, 2, 3, 4)] == ["done", "error", "cancelled", "done"]
    assert (tmp_path / "2.bmp").exists() and (tmp_path / "new" / "a_enhanced.png").exists()
    assert sorted(p.name for p in files.iterdir()) == ["a.png", "b.mp4", "notes.txt"]


def test_window(gpu, files, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from amd_visual_enhancer import gui

    app = QApplication.instance() or QApplication([])
    window = gui.Window()

    def until(condition, seconds=30):
        end = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < end, window.status.text()
            app.processEvents()
            time.sleep(0.005)

    try:
        window.show()
        until(lambda: window._ready)
        window.add([files])
        assert [i.path.name for i in window._items] == ["a.png", "b.mp4"]
        panel = window.panel
        # What is shown is what is used, for every preset.
        for name in panel.preset.itemText(0), "cinematic", "dlss5":
            panel._use_preset(panel.preset.findText(name))
            assert panel.settings().to_dict() == Settings.from_dict(gui.load_preset(name)).to_dict()
            assert panel.preset.currentText() == name
        odd = Settings(target="700x500", fps=48.0, neural_size=720, denoise=0.3)
        panel.show_settings(odd)
        assert panel.settings() == odd and panel.preset.currentIndex() == -1

        panel.show_settings(Settings(model="anime", scale=2, encoder="cpu"))
        window.preview()
        until(lambda: window._job is None)
        assert window.view.after.width() == 2 * window.view.before.width() == 480
        if shot := os.environ.get("AVE_SCREENSHOT"):
            app.processEvents()
            window.grab().save(shot)

        window._folder = tmp_path / "out"
        window.start()
        until(lambda: not window._batch and window._job is None)
        assert [i.state for i in window._items] == [gui.FINISHED] * 2, [i.note for i in window._items]
        assert len(list((tmp_path / "out").iterdir())) == 2

        # A crash fails only the running job, and a new process takes over.
        panel.show_settings(Settings(model="photo", scale=4))
        window.start()
        until(lambda: window._job and window.progress.isVisible())
        window.worker.kill()
        until(lambda: window._items[0].state == gui.FAILED)
        window.stop()
        until(lambda: window._ready and window._job is None)
    finally:
        window._batch = False
        window.close()
