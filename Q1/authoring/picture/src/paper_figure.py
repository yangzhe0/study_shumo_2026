"""Physical-size composition for preview and download; V2 inputs stay read-only."""
from dataclasses import dataclass
import re
import string

import numpy as np
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter
from PIL import Image

class DataError(ValueError):
    pass

SCHEMA = "q1-viewer-paper-figure/2.0"
WIDTHS_CM = {"double": 16.0, "single": 8.5}
COLORS = {"text": "#4C78A8", "audio": "#B58B56", "vision": "#6E9675",
          "missing": "#F0EFEC", "line": "#C3C1BD", "wave": "#666968"}
RIBBONS = ("#D7E4EC", "#E2DDEE")
CMAP = LinearSegmentedColormap.from_list("paper_deviation", ["#527899", "#F7F6F3", "#B76E64"])
CMAP.set_bad(COLORS["missing"])


@dataclass(frozen=True)
class FigureOptions:
    layout: str = "double"
    width_px: int = 2400
    dpi: int = 300

    def __post_init__(self):
        if self.layout not in WIDTHS_CM:
            raise DataError("论文版式仅支持 single（8.5 cm）或 double（16 cm）")
        if isinstance(self.width_px, bool) or not isinstance(self.width_px, int) or not 2000 <= self.width_px <= 3000:
            raise DataError("PNG 宽度须为 2000–3000 px 的整数")
        if isinstance(self.dpi, bool) or not isinstance(self.dpi, int) or not 300 <= self.dpi <= 600:
            raise DataError("最低分辨率须为 300–600 DPI 的整数")

    @property
    def width_in(self):
        return WIDTHS_CM[self.layout] / 2.54

    @property
    def pixels(self):
        return max(self.width_px, int(np.ceil(self.width_in * self.dpi)))


def display_features(sample, mode):
    """Use full-sample valid windows for display z-scores, independent of crop."""
    values = np.asarray(sample.z[mode + "_feature"], dtype=np.float64)
    valid = sample.z[mode + "_mask"].astype(bool) & sample.z["time_mask"].astype(bool)
    mean, scale = np.zeros(values.shape[1]), np.ones(values.shape[1])
    if valid.any():
        mean = values[valid].mean(axis=0)
        scale = values[valid].std(axis=0)
        scale[scale < 1e-12] = 1.0
    normalized = np.clip((values - mean) / scale, -2, 2)
    normalized[~valid] = np.nan
    return normalized, valid, {"mean": mean.tolist(), "scale": scale.tolist(),
                                "valid_window_indices": np.flatnonzero(valid).tolist()}


def _word_rows(sample, start, end, capacity):
    whole = start == 0 and abs(end - sample.duration) < 1e-7
    words = [w for w in sample.words if (not w["valid_time"] and whole)
             or (w["valid_time"] and w["start_sec"] < end and w["end_sec"] > start)]
    row_count = max(1, int(np.ceil(len(words) / capacity)))
    balanced_size = max(1, int(np.ceil(len(words) / row_count)))
    return [words[i:i + balanced_size] for i in range(0, len(words), balanced_size)] or [[]]


def _wrap_note(text, renderer, prop, width_inches):
    """Measure CJK lines while keeping English words and numeric counts intact."""
    lines, line = [], ""
    tokens = re.findall(r"\d+\s*个|[A-Za-z]+|\d+(?:\.\d+)?|.", text)
    limit = width_inches * 144
    for token in tokens:
        candidate = line + token
        if line and renderer.get_text_width_height_descent(candidate, prop, False)[0] > limit:
            lines.append(line.rstrip())
            line = token.lstrip()
        else:
            line = candidate
    if line:
        lines.append(line.rstrip())
    return lines


class Composer:
    """Rows use inches, so a single-column figure never silently shrinks fonts."""
    def __init__(self, options, rows):
        self.width = options.width_in
        self.left, self.right = .45, .12
        self.plot_width = self.width - self.left - self.right
        self.height = sum(row[1] for row in rows) + .12
        self.fig = Figure(figsize=(self.width, self.height), dpi=144)
        FigureCanvasAgg(self.fig)
        self.top, self.panel = .06, 0

    def row(self, height, title=None, bottom=.05):
        title_height = .23 if title else .02
        if title:
            label = string.ascii_lowercase[self.panel] if self.panel < 26 else str(self.panel + 1)
            self.panel += 1
            self.fig.text(self.left / self.width, 1 - self.top / self.height,
                          f"({label}) {title}", fontsize=9, va="top")
        ax = self.fig.add_axes([self.left / self.width,
                                1 - (self.top + height - bottom) / self.height,
                                self.plot_width / self.width, (height - title_height - bottom) / self.height])
        self.top += height
        return ax


def _timeline(ax, start, end, ticks, labels=False):
    ax.set_xlim(start, end)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.tick_params(axis="x", labelbottom=labels, length=2 if labels else 0, pad=2)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E5E4E1", linewidth=.4)


def _missing(ax, start, end, bottom, height):
    ax.add_patch(Rectangle((start, bottom), end - start, height,
                           facecolor=COLORS["missing"], edgecolor="#C0BDB7",
                           hatch="////", linewidth=.25))


def _heatmap(ax, sample, values, valid, start, end):
    dim = values.shape[1]
    ax.set_ylim(0, dim)
    ax.set_yticks([.5, dim - .5], labels=["1", str(dim)])
    ax.tick_params(axis="y", length=0, pad=3)
    chosen = np.flatnonzero((sample.times[:, 0] < end) & (sample.times[:, 1] > start)
                            & sample.z["time_mask"].astype(bool))
    # Only dense feature cells are raster images. Coordinates/text stay vector.
    # Per-window extents preserve gaps and partial intersections without resampling.
    for index in chosen:
        a, b = max(start, sample.times[index, 0]), min(end, sample.times[index, 1])
        if valid[index]:
            ax.imshow(values[index, :, None], origin="lower", extent=(a, b, 0, dim),
                      aspect="auto", cmap=CMAP, norm=Normalize(-2, 2), interpolation="nearest")
        else:
            _missing(ax, a, b, 0, dim)


def build_figure(sample, snapshot, start, end, options, show_legacy=False):
    groups = _word_rows(sample, start, end, 32 if options.layout == "double" else 15)
    probe = Figure(dpi=144)
    FigureCanvasAgg(probe)
    renderer, prop = probe.canvas.get_renderer(), FontProperties(size=8.5)
    label_heights = [max([renderer.get_text_width_height_descent(w["word"], prop, False)[0] / 144
                         for w in group] + [.14]) for group in groups]
    frame_height = 1.10 if options.layout == "double" else .95
    rows = [("frames", frame_height), ("wave", 1.02), ("audio", .73), ("vision", .73),
            ("text", .73), ("legend", .49)]
    if show_legacy:
        rows.append(("legacy", .42))
    rows.extend(("words", .79 + h) for h in label_heights)
    missing_words = sum(not w["valid_time"] for w in sample.words)
    note = "词边界为自动候选；斜线表示无有效观测。"
    if missing_words:
        note += f" {missing_words} 个官方词无可信时间。"
    if start != 0 or abs(end - sample.duration) >= 1e-7:
        note += " 仅展示与选区相交的窗口和定时词。"
    note_lines = _wrap_note(note, renderer, prop, options.width_in - .57)
    rows.append(("note", len(note_lines) * .16 + .08))
    composer = Composer(options, rows)
    fig = composer.fig
    ticks = MaxNLocator(nbins=7 if options.layout == "double" else 4, min_n_ticks=2).tick_values(start, end)
    ticks = ticks[(ticks >= start) & (ticks <= end)]
    provenance = {"schema": SCHEMA, "layout": options.layout, "physical_width_cm": WIDTHS_CM[options.layout],
                  "requested_width_px": options.width_px, "minimum_dpi": options.dpi,
                  "time_basis": snapshot.get("time_basis"), "feature_display": {}, "word_rows": [],
                  "normalization": "per dimension z-score over full-sample valid time/modality windows; clip [-2, 2]; constant dimensions = 0",
                  "heatmap_semantics": "window features, not importance or contribution",
                  "feature_arrays": "existing features.npz; unchanged, no recomputation of selected windows",
                  "minimum_font_pt_before_crop": 8.5}

    ax = composer.row(frame_height, "视频关键帧")
    ax.set_axis_off()
    candidates = [f for f in snapshot["frames"] if start <= f["time"] < end]
    count = min(4 if options.layout == "double" else 2, len(candidates))
    frames = [candidates[i] for i in np.linspace(0, len(candidates) - 1, count, dtype=int)] if count else []
    provenance["keyframes"] = [{k: f[k] for k in ("row", "native_index", "time")} for f in frames]
    if not frames:
        ax.text(.5, .5, "选区内无采样帧", ha="center", va="center", transform=ax.transAxes)
    for i, frame in enumerate(frames):
        inset = ax.inset_axes([i / count + .014, .30, 1 / count - .028, .70])
        with Image.open(sample.thumbnail(frame["row"])) as thumb:
            inset.imshow(np.asarray(thumb))
        inset.set_axis_off()
        ax.text((i + .5) / count, .015, f"{frame['time']:.3f} s", ha="center", va="bottom", transform=ax.transAxes)

    ax = composer.row(1.02, "波形与单词时间区间", bottom=.21)
    _timeline(ax, start, end, ticks, labels=True)
    bins = [b for b in snapshot["waveform"]["bins"] if b[0] < end and b[1] > start]
    peak = max([max(abs(b[2]), abs(b[3])) for b in bins] + [1e-5])
    for i, word in enumerate(sample.words):
        if word["valid_time"] and word["start_sec"] < end and word["end_sec"] > start:
            ax.axvspan(max(start, word["start_sec"]), min(end, word["end_sec"]), color=RIBBONS[i % 2], linewidth=0)
    if bins:
        ax.vlines([min(end, max(start, (b[0] + b[1]) / 2)) for b in bins],
                  [b[2] for b in bins], [b[3] for b in bins], color=COLORS["wave"], linewidth=.4)
    ax.set_ylim(-peak * 1.1, peak * 1.5)
    ax.set_yticks([-peak, peak], labels=[f"{-peak:.2g}", f"{peak:.2g}"])
    ax.tick_params(axis="y", length=0, pad=3)
    for frame in frames:
        ax.annotate("", xy=(frame["time"], peak * .92), xytext=(frame["time"], peak * 1.48),
                    arrowprops={"arrowstyle": "-|>", "color": COLORS["vision"], "lw": .6, "mutation_scale": 5})
    ax.text(1, 1.07, "PCM · 时间 / s", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5)

    for mode, title in (("audio", "声学窗口特征"), ("vision", "视觉窗口特征"), ("text", "文本窗口特征")):
        values, valid, params = display_features(sample, mode)
        provenance["feature_display"][mode] = {**params, "dimension": values.shape[1]}
        ax = composer.row(.73, f"{title}（{values.shape[1]} 维）")
        _timeline(ax, start, end, ticks)
        _heatmap(ax, sample, values, valid, start, end)

    ax = composer.row(.49)
    ax.set_axis_off()
    bar = ax.inset_axes([0, .61, .30, .28])
    colorbar = fig.colorbar(cm.ScalarMappable(norm=Normalize(-2, 2), cmap=CMAP),
                           cax=bar, orientation="horizontal", ticks=[-2, 0, 2])
    bar.tick_params(length=2, pad=1, labelsize=8.5)
    bar.set_xticklabels(["≤−2", "0", "≥2"])
    colorbar.outline.set_linewidth(.4)
    ax.text(.34, .71, "逐维标准分数 z", va="center", transform=ax.transAxes)
    if options.layout == "double":
        ax.text(.70, .71, "斜线：无有效观测", va="center", transform=ax.transAxes)

    if show_legacy:
        ax = composer.row(.42, "旧 CTC 时间（仅对照）")
        _timeline(ax, start, end, ticks)
        ax.set_ylim(0, 1)
        for word in sample.words:
            a, b = word.get("legacy_ctc_start"), word.get("legacy_ctc_end")
            if a is not None and b is not None and a < b and a < end and b > start:
                ax.add_patch(Rectangle((max(a, start), .1), min(b, end) - max(a, start), .8,
                                       facecolor="#B8A4AC", edgecolor="white", linewidth=.3))

    for index, (group, label_height) in enumerate(zip(groups, label_heights)):
        title = "官方词与时间对齐" + (f"（{index + 1}/{len(groups)}）" if len(groups) > 1 else "")
        ax = composer.row(.79 + label_height, title)
        _timeline(ax, start, end, ticks)
        ax.grid(False)
        h = .51 + label_height
        ax.set_ylim(0, h)
        ax.axhline(h - .035, color=COLORS["line"], linewidth=.5)
        # Same time scale above; equally spaced word slots below. Untimed words
        # get a hatched slot without a ribbon or invented timestamp.
        for t in ticks:
            ax.plot([t, t], [h - .05, h], color="#888888", linewidth=.5)
        provenance["word_rows"].append([w["index"] for w in group])
        if not group:
            ax.text(.5, .45, "选区无可信官方词时间", transform=ax.transAxes, ha="center", va="center")
        for i, word in enumerate(group):
            left = start + (end - start) * i / len(group)
            right = start + (end - start) * (i + 1) / len(group)
            if word["valid_time"]:
                a, b = max(start, word["start_sec"]), min(end, word["end_sec"])
                color = RIBBONS[word["index"] % 2]
                ax.add_patch(Polygon([(a, h - .045), (b, h - .045), (right, h - .34), (left, h - .34)],
                                     facecolor=color, edgecolor="white", linewidth=.5))
                ax.add_patch(Rectangle((left, .02), right - left, h - .36,
                                       facecolor=color, edgecolor="white", linewidth=.5))
            else:
                _missing(ax, left, right, .02, h - .36)
            ax.text((left + right) / 2, h - .38, word["word"], rotation=90,
                    ha="center", va="top", fontsize=8.5)

    ax = composer.row(rows[-1][1])
    ax.set_axis_off()
    ax.text(0, 1, "\n".join(note_lines), transform=ax.transAxes, va="top", fontsize=8.5, linespacing=1.25)
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(.04)
    provenance["content_bbox_inches"] = list(bbox.bounds)
    provenance["actual_minimum_font_pt"] = 8.5 * options.width_in / bbox.width
    return fig, bbox, provenance
