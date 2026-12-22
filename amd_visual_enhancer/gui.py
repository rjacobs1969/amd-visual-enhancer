"""Desktop app. All heavy work happens in worker.py, in a process of its own."""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QPointF, QProcess, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from . import media, models
from .errors import EnhancerError
from .pipeline import is_image, is_video
from .settings import Settings, load_preset, preset_names, save_preset

SIZES = [("1x (same size)", 1, ""), ("2x", 2, ""), ("3x", 3, ""), ("4x", 4, ""),
         ("1080p", 2, "1080p"), ("1440p", 2, "1440p"), ("4K", 2, "2160p"), ("8K", 2, "4320p")]  # fmt: skip
RATES = [("Keep", 1, 0.0), ("2x", 2, 0.0), ("4x", 4, 0.0), ("60 fps", 1, 60.0), ("120 fps", 1, 120.0)]
MODELS = [(m.title, m.key) for m in models.UPSCALERS.values()] + [("None (plain resize)", "none")]
CODECS = [("HEVC", "hevc"), ("AV1", "av1"), ("H.264", "h264"), ("FFV1 (lossless)", "ffv1")]
FIELDS = [
    ("Smooth, 50/60 fps", "auto"),
    ("One frame per pair, 25/30 fps", "single"),
    ("Film pictures, for recorded cine film", "film"),
    ("Leave as it is", "off"),
]
ENCODERS = [("Automatic", "auto"), ("GPU", "gpu"), ("CPU (slower, smaller files)", "cpu")]
LOOK = [("sharpen", "Sharpness", 0), ("clarity", "Clarity", -1), ("contrast", "Contrast", -1),
        ("vibrance", "Vibrance", -1), ("warmth", "Warmth", -1), ("grain", "Film grain", 0)]  # fmt: skip
WAITING, RUNNING, FINISHED, FAILED, STOPPED = "Waiting", "Working", "Done", "Failed", "Stopped"


class CompareView(QWidget):
    """The picture before and after, with a divider to drag. Wheel zooms, right button moves."""

    dropped = Signal(list)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.before = self.after = None
        self.message = "Drop images or videos here"
        self._split, self._zoom, self._center, self._grab = 0.5, 0.0, QPointF(0.5, 0.5), None

    def show_images(self, before: QImage | None, after: QImage | None, message: str = "") -> None:
        if after is None or self.after is None or after.size() != self.after.size():
            self._zoom, self._center = 0.0, QPointF(0.5, 0.5)
        self.before, self.after, self.message = before, after, message
        self.update()

    def _target(self) -> QRectF:
        size, ratio = self.after.size(), self.devicePixelRatioF()
        fit = min(self.width() / size.width(), self.height() / size.height(), 1 / ratio)
        scale = self._zoom or fit
        w, h = size.width() * scale, size.height() * scale
        x = (self.width() - w) / 2 if w <= self.width() else self.width() / 2 - self._center.x() * w
        y = (self.height() - h) / 2 if h <= self.height() else self.height() / 2 - self._center.y() * h
        return QRectF(x, y, w, h)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 24, 27))
        if self.after is None:
            painter.setPen(QColor(170, 170, 178))
            flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
            painter.drawText(self.rect().adjusted(24, 24, -24, -24), flags, self.message)
            return
        target, split = self._target(), self.width() * self._split
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom < 2)
        for image, left, right in ((self.before, 0.0, split), (self.after, split, float(self.width()))):
            painter.setClipRect(QRectF(left, 0, right - left, self.height()))
            painter.drawImage(target, image)
        painter.setClipping(False)
        painter.setPen(QPen(QColor(255, 255, 255, 210), 2))
        painter.drawLine(QPointF(split, 0), QPointF(split, self.height()))
        for text, side in (("Before", Qt.AlignmentFlag.AlignLeft), ("After", Qt.AlignmentFlag.AlignRight)):
            box = painter.fontMetrics().boundingRect(text).adjusted(-7, -4, 7, 4)
            box.moveTop(10)
            if side == Qt.AlignmentFlag.AlignLeft:
                box.moveLeft(10)
            else:
                box.moveRight(self.width() - 10)
            painter.fillRect(box, QColor(0, 0, 0, 150))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def wheelEvent(self, event) -> None:
        if self.after is None:
            return
        target, at = self._target(), event.position()
        current = target.width() / self.after.width()
        wanted = max(0.05, min(16.0, current * 1.25 ** (event.angleDelta().y() / 120)))
        point = QPointF((at.x() - target.x()) / target.width(), (at.y() - target.y()) / target.height())
        self._zoom = wanted
        w, h = self.after.width() * wanted, self.after.height() * wanted
        # Keep the spot under the pointer where it is.
        self._center = self._limit(
            point.x() - (at.x() - self.width() / 2) / w, point.y() - (at.y() - self.height() / 2) / h
        )
        self.update()

    @staticmethod
    def _limit(x: float, y: float) -> QPointF:
        return QPointF(min(1.0, max(0.0, x)), min(1.0, max(0.0, y)))

    def mousePressEvent(self, event) -> None:
        self._grab = event.position()
        self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self.after is None or self._grab is None:
            return
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._split = min(1.0, max(0.0, event.position().x() / max(1, self.width())))
        elif event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
            target, moved = self._target(), event.position() - self._grab
            self._center = self._limit(self._center.x() - moved.x() / target.width(),
                                       self._center.y() - moved.y() / target.height())  # fmt: skip
        self._grab = event.position()
        self.update()

    def mouseReleaseEvent(self, _event) -> None:
        self._grab = None

    def mouseDoubleClickEvent(self, _event) -> None:
        self._zoom, self._center = 0.0, QPointF(0.5, 0.5)
        self.update()


class Amount(QWidget):
    """A slider and a number that always agree."""

    changed = Signal()

    def __init__(self, low: float, high: float = 1.0):
        super().__init__()
        self._slider, self._box = QSlider(Qt.Orientation.Horizontal), QDoubleSpinBox()
        self._slider.setRange(round(low * 100), round(high * 100))
        self._box.setRange(low, high)
        self._box.setSingleStep(0.05)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self._slider, 1)
        row.addWidget(self._box)
        self._slider.valueChanged.connect(lambda v: self._box.setValue(v / 100))
        self._box.valueChanged.connect(self._from_box)

    def _from_box(self, value: float) -> None:
        self._slider.blockSignals(True)
        self._slider.setValue(round(value * 100))
        self._slider.blockSignals(False)
        self.changed.emit()

    def value(self) -> float:
        return round(self._box.value(), 2)

    def set(self, value: float) -> None:
        self._box.setValue(value)


class SettingsPanel(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self._base = Settings()  # keeps values that have no control here
        self._loading = False
        self.amounts: dict[str, Amount] = {}
        self.preset = QComboBox()
        self.preset.setPlaceholderText("Custom")
        self.preset.activated.connect(self._use_preset)
        save = QPushButton("Save…")
        save.clicked.connect(self._save_preset)
        top = QHBoxLayout()
        top.addWidget(self.preset, 1)
        top.addWidget(save)

        self.model, self.size, self.rate = self._combo(MODELS), self._combo(SIZES), self._combo(RATES)
        self.codec, self.encoder, self.style = self._combo(CODECS), self._combo(ENCODERS), self._combo(range(3))
        self.fields = self._combo(FIELDS)
        self.quality = QSlider(Qt.Orientation.Horizontal)
        self.quality.setRange(0, 51)
        self.quality.setInvertedAppearance(True)
        self.quality.valueChanged.connect(self._edited)
        self.quality_label = QLabel()
        self.auto_denoise, self.deband = self._check("Automatic"), self._check("Smooth colour banding")
        self.ten_bit, self.keep_colors = self._check("10-bit video"), self._check("Keep the original colours")
        self.auto_denoise.toggled.connect(lambda on: self.amounts["denoise"].setEnabled(not on))
        lut_row, self.lut = QHBoxLayout(), QPushButton("None")
        self.lut.clicked.connect(self._pick_lut)
        clear = QPushButton("Clear")
        clear.clicked.connect(lambda: self._set_lut(""))
        lut_row.addWidget(self.lut, 1)
        lut_row.addWidget(clear)
        self._lut = ""

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        detail = self._group(layout, "Detail")
        detail.addRow("Model", self.model)
        detail.addRow("Size", self.size)
        detail.addRow("Strength", self._amount("strength"))
        detail.addRow("Noise removal", self._amount("denoise"))
        detail.addRow("", self.auto_denoise)
        neural = self._group(layout, "DLSS 5 neural rendering")
        self.neural_note = QLabel("Needs nvngx_dlssnr.dll from a game you own, in the project folder.")
        self.neural_note.setWordWrap(True)
        neural.addRow(self.neural_note)
        neural.addRow("Amount", self._amount("neural"))
        neural.addRow("Style", self.style)
        neural.addRow("", self.keep_colors)
        look = self._group(layout, "Look")
        for name, title, low in LOOK:
            look.addRow(title, self._amount(name, low))
        look.addRow("LUT", lut_row)
        look.addRow("", self.deband)
        video = self._group(layout, "Video")
        video.addRow("Interlaced", self.fields)
        video.addRow("Frame rate", self.rate)
        video.addRow("Calm flicker", self._amount("deflicker"))
        video.addRow("Projector flicker", self._amount("projector_flicker"))
        video.addRow("Codec", self.codec)
        video.addRow("Encoder", self.encoder)
        video.addRow("Quality", self.quality)
        video.addRow("", self.quality_label)
        video.addRow("", self.ten_bit)
        layout.addStretch(1)
        self.neural_controls = [self.amounts["neural"], self.style, self.keep_colors]
        self.set_neural_available(False)
        self.reload_presets()
        self.show_settings(Settings())

    def set_neural_available(self, available: bool) -> None:
        for control in self.neural_controls:
            control.setEnabled(available)
        self.neural_note.setVisible(not available)

    # -- building ---------------------------------------------------------------------------

    @staticmethod
    def _group(layout, title: str) -> QFormLayout:
        box = QGroupBox(title)
        layout.addWidget(box)
        form = QFormLayout(box)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        return form

    def _combo(self, items) -> QComboBox:
        combo = QComboBox()
        for item in items:
            title, *data = item if isinstance(item, tuple) else (str(item), item)
            combo.addItem(title, data[0] if len(data) == 1 else tuple(data))
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(12)
        combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        combo.currentIndexChanged.connect(self._edited)
        return combo

    def _check(self, title: str) -> QCheckBox:
        box = QCheckBox(title)
        box.toggled.connect(self._edited)
        return box

    def _amount(self, name: str, low: float = 0) -> Amount:
        self.amounts[name] = Amount(low)
        self.amounts[name].changed.connect(self._edited)
        return self.amounts[name]

    # -- values -----------------------------------------------------------------------------

    def settings(self) -> Settings:
        scale, target = self._data(self.size, (self._base.scale, self._base.target))
        multiplier, fps = self._data(self.rate, (self._base.multiplier, self._base.fps))
        values = {name: amount.value() for name, amount in self.amounts.items()}
        if self.auto_denoise.isChecked():
            values["denoise"] = -1.0
        values |= dict(
            deinterlace=self.fields.currentData(), model=self.model.currentData(), scale=scale, target=target, multiplier=multiplier, fps=fps,
            neural_style=self.style.currentData(), neural_color=0.0 if self.keep_colors.isChecked() else 1.0,
            codec=self.codec.currentData(), encoder=self.encoder.currentData(), quality=self.quality.value(),
            ten_bit=self.ten_bit.isChecked(), deband=self.deband.isChecked(), lut=self._lut,
        )  # fmt: skip
        return self._base.with_changes(values)

    @staticmethod
    def _data(combo: QComboBox, otherwise: tuple) -> tuple:
        return otherwise if combo.currentData() is None else tuple(combo.currentData())

    @staticmethod
    def _choose(combo: QComboBox, data, custom: str = "Custom") -> None:
        """Select an entry; a value from a preset file that is not in the list shows as Custom."""
        for i in range(combo.count()):
            found = combo.itemData(i)
            if (tuple(found) if isinstance(found, (tuple, list)) else found) == data:
                combo.setCurrentIndex(i)
                return
        if combo.findText(custom) < 0:
            combo.addItem(custom, None)
        combo.setCurrentIndex(combo.findText(custom))

    def show_settings(self, s: Settings) -> None:
        self._loading, self._base = True, s
        size = (2, s.target) if s.target else (s.scale, "")
        self._choose(self.size, size)
        self._choose(self.rate, (s.multiplier, s.fps))
        for combo, value in ((self.model, s.model), (self.codec, s.codec), (self.encoder, s.encoder),
                             (self.style, s.neural_style), (self.fields, s.deinterlace)):  # fmt: skip
            self._choose(combo, value)
        for name, amount in self.amounts.items():
            amount.set(0.5 if name == "denoise" and s.denoise < 0 else getattr(s, name))
        self.auto_denoise.setChecked(s.denoise < 0)
        self.keep_colors.setChecked(s.neural_color == 0)
        self.ten_bit.setChecked(s.ten_bit)
        self.deband.setChecked(s.deband)
        self.quality.setValue(s.quality)
        self._set_lut(s.lut)
        self._loading = False
        self._edited()

    def _edited(self, *_) -> None:
        if self._loading:
            return
        value = self.quality.value()
        words = ((14, "nearly lossless, large files"), (23, "high"), (30, "medium"), (51, "low, small files"))
        self.quality_label.setText(f"{value}: {next(text for limit, text in words if value <= limit)}")
        if self.sender() is not self.preset:
            self.preset.setCurrentIndex(-1)
        self.changed.emit()

    def _set_lut(self, path: str) -> None:
        self._lut = path
        self.lut.setText(Path(path).name if path else "None")
        self._edited()

    def _pick_lut(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose a LUT", "", "LUT (*.cube)")
        if path:
            self._set_lut(path)

    def reload_presets(self) -> None:
        self.preset.clear()
        self.preset.addItems(preset_names())
        self.preset.setCurrentIndex(-1)

    def _use_preset(self, index: int) -> None:
        name = self.preset.itemText(index)
        try:
            values = load_preset(name)
            kept = self.settings()
            # Built-in presets are about the look; size, rate and codec stay as they are.
            keep = ("deinterlace", "scale", "target", "fps", "multiplier", "codec", "encoder", "quality", "ten_bit")
            self.show_settings(Settings.from_dict({k: getattr(kept, k) for k in keep} | values))
        except EnhancerError as error:
            QMessageBox.warning(self, "Preset", str(error))
        self.preset.setCurrentIndex(self.preset.findText(name))

    def _save_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "Save preset", "Name:")
        if not ok or not name.strip():
            return
        try:
            save_preset(name.strip(), self.settings())
        except EnhancerError as error:
            QMessageBox.warning(self, "Save preset", str(error))
            return
        self.reload_presets()
        self.preset.setCurrentIndex(self.preset.findText(name.strip()))


@dataclass(eq=False)
class Item:
    path: Path
    row: QListWidgetItem
    state: str = WAITING
    note: str = ""
    output: Path | None = None
    duration: float = 0.0


class Window(QMainWindow):
    def __init__(self, gpu: str = "auto"):
        super().__init__()
        self.setWindowTitle("AMD Visual Enhancer")
        self.resize(1320, 820)
        self.setAcceptDrops(True)
        self._gpu, self._closing, self._failures = gpu, False, 0
        self._items: list[Item] = []
        self._number = 0
        self._job: tuple[int, str, Item] | None = None  # number, "preview" or "enhance", item
        self._batch = False
        self._folder: Path | None = None
        self._gpu_name = ""
        self._temp = tempfile.TemporaryDirectory(prefix="ave-preview-")
        self._previewed: tuple | None = None

        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.currentItemChanged.connect(self._selected)
        self.list.itemDoubleClicked.connect(self._open_result)
        self.view, self.panel = CompareView(), SettingsPanel()
        add, remove = QPushButton("Add…"), QPushButton("Remove")
        add.clicked.connect(self._pick)
        remove.clicked.connect(self._remove)
        self.folder = QPushButton("Save beside the originals")
        self.folder.clicked.connect(self._pick_folder)
        left, buttons, side = QWidget(), QHBoxLayout(), QVBoxLayout()
        left.setLayout(side)
        buttons.addWidget(add)
        buttons.addWidget(remove)
        side.addLayout(buttons)
        side.addWidget(self.list, 1)
        side.addWidget(self.folder)

        self.position, self.time = QSlider(Qt.Orientation.Horizontal), QLabel()
        self.position.setRange(0, 1000)
        self.position.valueChanged.connect(self._show_time)
        self.preview_button = QPushButton("Preview")
        self.preview_button.clicked.connect(self.preview)
        self.auto = QCheckBox("Update automatically")
        self.auto.toggled.connect(self._maybe_preview)
        bar = QHBoxLayout()
        bar.addWidget(self.position, 3)
        bar.addWidget(self.time)
        bar.addWidget(self.auto)
        bar.addWidget(self.preview_button)
        self.preview_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.auto.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        center, middle = QWidget(), QVBoxLayout()
        center.setLayout(middle)
        middle.addWidget(self.view, 1)
        middle.addLayout(bar)

        scroll = QScrollArea()
        scroll.setWidget(self.panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(360)
        parts = QSplitter()
        for widget, stretch in ((left, 0), (center, 1), (scroll, 0)):
            parts.addWidget(widget)
            parts.setStretchFactor(parts.count() - 1, stretch)
        parts.setSizes([240, 700, 380])

        self.progress, self.status = QProgressBar(), QLabel("Starting…")
        self.progress.setVisible(False)
        self.progress.setMaximumWidth(320)
        self.start_button, self.stop_button = QPushButton("Enhance all"), QPushButton("Stop")
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        bottom = QHBoxLayout()
        bottom.addWidget(self.status, 1)
        bottom.addWidget(self.progress)
        bottom.addWidget(self.stop_button)
        bottom.addWidget(self.start_button)
        root, everything = QWidget(), QVBoxLayout()
        root.setLayout(everything)
        everything.addWidget(parts, 1)
        everything.addLayout(bottom)
        self.setCentralWidget(root)
        QShortcut(QKeySequence("F5"), self, self.preview)
        QShortcut(QKeySequence.StandardKey.Open, self, self._pick)
        QShortcut(QKeySequence.StandardKey.Delete, self.list, self._remove)

        self._delay = QTimer(self, singleShot=True, interval=400)
        self._delay.timeout.connect(self._auto_preview)
        self.panel.changed.connect(self._maybe_preview)
        self.position.valueChanged.connect(self._maybe_preview)
        self._ready = False
        self._refresh()
        self._launch()

    # -- worker process ---------------------------------------------------------------------

    def _launch(self) -> None:
        self._ready, self._text = False, b""
        self.worker = QProcess(self)
        self.worker.setProcessChannelMode(QProcess.ProcessChannelMode.ForwardedErrorChannel)
        self.worker.setWorkingDirectory(str(Path(__file__).resolve().parent.parent))
        self.worker.readyReadStandardOutput.connect(self._read)
        self.worker.finished.connect(self._worker_ended)
        self.worker.start(sys.executable, ["-m", __package__, "worker", "--gpu", self._gpu])

    def _send(self, message: dict) -> None:
        self.worker.write(json.dumps(message).encode() + b"\n")

    def _read(self) -> None:
        self._text += bytes(self.worker.readAllStandardOutput().data())
        *lines, self._text = self._text.split(b"\n")
        for line in lines:
            if line.strip():
                self._event(json.loads(line))

    def _worker_ended(self, *_) -> None:
        if self._closing:
            return
        self._ready = False
        self._failures += 1
        if self._job:
            _, kind, item = self._job
            self._job = None
            if kind == "enhance":
                self._mark(item, FAILED, "The GPU process stopped unexpectedly")
            else:
                self.view.show_images(None, None, "The GPU process stopped unexpectedly.")
        if self._failures <= 3:
            self._launch()
        else:
            self._batch = False
            self.status.setText("The GPU process keeps stopping. Run 'ave doctor' in a terminal.")
        self._refresh()

    def _event(self, event: dict) -> None:
        kind = event["event"]
        if kind == "ready":
            self._ready = True
            self.panel.set_neural_available(event["neural"])
            self._gpu_name = event["gpu"] + ("" if event["amd"] else " (not an AMD GPU)")
            self.status.setText(self._gpu_name)
            self._next()
        elif kind == "fatal":
            self._failures = 99
            QMessageBox.critical(self, "No usable GPU", event["message"])
        elif kind == "download":
            self._bar(event["done"], event["total"], f"Downloading {event['name']}")
        elif self._job and event["id"] == self._job[0]:
            self._job_event(kind, event)

    def _job_event(self, kind: str, event: dict) -> None:
        _, job, item = self._job
        if kind == "progress":
            text = f"{item.path.name}: {event['done']}/{event['total']} {event['unit']}"
            if event["unit"] == "frames" and event["rate"]:
                left = round((event["total"] - event["done"]) / event["rate"])
                text += f", {event['rate']:.1f} fps, {left // 60}:{left % 60:02d} left"
            self._bar(event["done"], event["total"], text)
            return
        self._job, self._failures = None, 0
        self.progress.setVisible(False)
        if job == "preview":
            if kind == "done" and item is self._current():
                self.view.show_images(QImage(event["before"]), QImage(event["after"]))
            elif kind == "error":
                self.view.show_images(None, None, event["message"])
            self.status.setText(self._gpu_name)
        elif kind == "done":
            item.output = Path(event["output"])
            self._mark(item, FINISHED, " ".join([f"{event['seconds']:.0f} s.", *event["warnings"]]))
            self.status.setText(f"Saved {item.output}")
        elif kind == "error":
            self._mark(item, FAILED, event["message"])
            self.status.setText(f"{item.path.name}: {event['message']}")
        else:
            self._mark(item, STOPPED)
            self.status.setText("Stopped")
        self._next()

    def _bar(self, done: int, total: int, text: str) -> None:
        self.progress.setVisible(True)
        # Files over 2 GB do not fit the bar's 32-bit range.
        self.progress.setRange(0, 1000 if total else 0)
        self.progress.setValue(int(1000 * done / total) if total else 0)
        self.status.setText(text)

    def _begin(self, kind: str, item: Item, **more) -> None:
        self._number += 1
        self._job = (self._number, kind, item)
        settings = self.panel.settings().to_dict()
        self._send({"id": self._number, "job": kind, "input": str(item.path), "settings": settings, **more})
        self._refresh()

    # -- queue ------------------------------------------------------------------------------

    def add(self, paths: list[Path]) -> None:
        known, skipped = {i.path for i in self._items}, 0
        for path in paths:
            if path.is_dir():
                inside = [p for p in sorted(path.iterdir()) if p.is_file() and (is_image(p) or is_video(p))]
                self.add(inside)
            elif path not in known and (is_image(path) or is_video(path)):
                row = QListWidgetItem()
                item = Item(path, row)
                self._items.append(item)
                self.list.addItem(row)
                self._mark(item, WAITING)
            elif path not in known:
                skipped += 1
        if skipped:
            self.status.setText(f"{skipped} file(s) skipped: not an image or video")
        if self.list.currentRow() < 0 and self._items:
            self.list.setCurrentRow(0)
        self._refresh()

    def _mark(self, item: Item, state: str, note: str = "") -> None:
        item.state, item.note = state, note
        item.row.setText(f"{item.path.name}\n{state}" + (f": {note}" if note and state == FAILED else ""))
        item.row.setToolTip(f"{item.path}\n{note}".strip())

    def _current(self) -> Item | None:
        row = self.list.currentRow()
        return self._items[row] if 0 <= row < len(self._items) else None

    def _selected(self, *_) -> None:
        item = self._current()
        if item and is_video(item.path) and not item.duration:
            try:
                item.duration = media.probe(item.path).duration or 0.0
            except EnhancerError as error:
                self._mark(item, FAILED, str(error))
        self.view.show_images(None, None, "Press Preview to compare before and after" if item
                              else "Drop images or videos here")  # fmt: skip
        self._show_time()
        self._refresh()
        self._maybe_preview()

    def _remove(self) -> None:
        chosen = {self.list.row(row) for row in self.list.selectedItems()}
        busy = self._job[2] if self._job else None
        chosen = {i for i in chosen if self._items[i] is not busy}
        for index in sorted(chosen, reverse=True):
            self._items.pop(index)
            self.list.takeItem(index)
        self._refresh()

    def _refresh(self) -> None:
        item, busy = self._current(), self._job is not None
        clip = bool(item and is_video(item.path))
        self.position.setVisible(clip)
        self.time.setVisible(clip)
        self.preview_button.setEnabled(bool(item) and self._ready and not busy)
        self.start_button.setEnabled(bool(self._items) and self._ready and not self._batch)
        self.stop_button.setEnabled(busy or self._batch)

    def start(self) -> None:
        if all(i.state == FINISHED for i in self._items):
            for item in self._items:
                self._mark(item, WAITING)
        for item in self._items:
            if item.state in (FAILED, STOPPED):
                self._mark(item, WAITING)
        self._batch = True
        self._next()

    def _next(self) -> None:
        if self._batch and self._ready and self._job is None:
            waiting = next((i for i in self._items if i.state == WAITING), None)
            if waiting:
                self._mark(waiting, RUNNING)
                self._begin("enhance", waiting, folder=str(self._folder or ""))
                return
            self._batch = False
        self._refresh()

    def stop(self) -> None:
        self._batch = False
        if self._job:
            self._send({"cancel": self._job[0]})
        self._refresh()

    def _open_result(self, row: QListWidgetItem) -> None:
        item = self._items[self.list.row(row)]
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(item.output or item.path)))

    # -- preview ----------------------------------------------------------------------------

    def _seconds(self) -> float:
        item = self._current()
        return (item.duration if item else 0.0) * self.position.value() / 1000

    def _show_time(self, *_) -> None:
        seconds = self._seconds()
        self.time.setText(f"{int(seconds) // 60}:{seconds % 60:04.1f}")

    def _maybe_preview(self, *_) -> None:
        if self.auto.isChecked():
            self._delay.start()

    def _auto_preview(self) -> None:
        if self._job or not self._ready:
            if not self._batch:
                self._delay.start()  # try again when the current one is finished
            return
        self.preview()

    def preview(self) -> None:
        item = self._current()
        if not item or self._job or not self._ready:
            return
        wanted = (item.path, self.panel.settings(), self._seconds())
        if wanted == self._previewed and self.auto.isChecked() and self.view.after is not None:
            return
        self._previewed = wanted
        self.status.setText("Making a preview…")
        folder = Path(self._temp.name)
        # Uncompressed files: written and read faster than PNG.
        self._begin("preview", item, seconds=self._seconds(), before=str(folder / "before.bmp"),
                    after=str(folder / "after.bmp"))  # fmt: skip

    # -- window -----------------------------------------------------------------------------

    def _pick(self) -> None:
        # Upper case too: DVDs and cameras write .VOB and .JPG.
        types = " ".join(f"*{t} *{t.upper()}" for t in sorted(media.IMAGE_TYPES | media.VIDEO_TYPES))
        paths, _ = QFileDialog.getOpenFileNames(self, "Add images or videos", "", f"Images and videos ({types})")
        self.add([Path(p) for p in paths])

    def _pick_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Save results in (cancel: beside the originals)")
        self._folder = Path(path) if path else None
        self.folder.setText(f"Save in {self._folder.name}" if self._folder else "Save beside the originals")

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        self.add([Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()])

    def closeEvent(self, event) -> None:
        if self._batch and self.isVisible():
            answer = QMessageBox.question(self, "Quit", "A file is still being enhanced. Stop and quit?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self._closing = True
        # Closing its input lets the worker cancel and remove its unfinished file.
        self.worker.closeWriteChannel()
        if not self.worker.waitForFinished(8000):
            self.worker.kill()
            self.worker.waitForFinished(2000)
        self._temp.cleanup()
        event.accept()


def main(gpu: str = "auto") -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("AMD Visual Enhancer")
    app.setDesktopFileName("amd-visual-enhancer")
    window = Window(gpu)
    window.show()
    return app.exec()
