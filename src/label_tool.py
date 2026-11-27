"""ipywidgets labelling tool for the L3 audit (Colab cannot run napari).

One cell at a time: BF + outline, DAPI, FISH, DAPI+FISH overlay and a 192 px unmasked BF
context tile. One button per class (or type 1-6 in the key box), a note box, Back, and a
progress counter. Every click appends a row to the labeller's CSV on Drive immediately;
restarting resumes at the first unlabelled cell.
Never shown: FOV id, cell id, stratum, p_fish, call_dapi, model outputs or the other person's labels.
"""
from __future__ import annotations

import datetime as dt
import io as _io
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import CLASSES, latest_labels
from .crops import _window
from .segment_qc import local_masks

STAGES = ["ring", "trophozoite", "schizont", "gametocyte", "unclear"]
HELP = """<b>Classes</b> (decide within ~10 s, otherwise <i>unsure</i>)<br>
<b>1 infected</b>: a compact parasite inside the RBC outline: a DAPI spot with FISH signal next to or around it, and/or a clear parasite or haemozoin in BF.<br>
<b>2 uninfected</b>: no DAPI spot and no localised FISH above the cell's faint background glow.<br>
<b>3 wbc_or_nucleated</b>: a large or lobed DAPI nucleus filling much of the cell, or a cell clearly bigger than its neighbours.<br>
<b>4 extracellular_dna_overlap</b>: the DAPI spot sits on the outline or outside it, as if lying on top of the cell.<br>
<b>5 segmentation_error</b>: the outline covers two cells, part of a cell, or no cell.<br>
<b>6 unsure</b>: you cannot decide within about 10 seconds. Use it rather than guessing."""


# ------------------------------------------------------------------------------------------
# tiles (built once in notebook 05 section 1)
# ------------------------------------------------------------------------------------------


def contrast_limits(pixel_samples: dict[str, list[np.ndarray]]) -> dict[str, tuple[float, float]]:
    """Fixed contrast from all dev cells: BF [0.5, 99.5] pct; DAPI/FISH [0, 99.9] pct of in-mask pixels."""
    out = {}
    for k, v in pixel_samples.items():
        v = np.concatenate(v)
        out[k] = tuple(np.percentile(v, [0.5, 99.5])) if k == "bf" else (0.0, float(np.percentile(v, 99.9)))
    return out


def cell_tiles(arrays: dict, cell: pd.Series, cfg: dict, tile: int = 96, context: int = 192) -> dict[str, np.ndarray]:
    """Raw (un-normalised) tiles for one cell: bf, dapi, fish (unmasked), outline, context BF + outline."""
    cy, cx = cell.centroid_y, cell.centroid_x
    lab = _window(arrays["labels"], cy, cx, tile, 0).astype(np.int32)
    own, _, _ = local_masks(lab, int(cell.cell_id), 0)
    labc = _window(arrays["labels"], cy, cx, context, 0).astype(np.int32)
    from skimage.segmentation import find_boundaries

    return {"bf": _window(arrays["bf"], cy, cx, tile, 1.0), "dapi": _window(arrays["dapi"], cy, cx, tile, 0.0),
            "fish": _window(arrays["fish"], cy, cx, tile, 0.0), "outline": find_boundaries(own),
            "context": _window(arrays["bf"], cy, cx, context, 1.0), "context_outline": find_boundaries(labc == int(cell.cell_id))}


def _scale(v, lo, hi):
    return np.clip((v - lo) / (hi - lo + 1e-12), 0, 1)


def render(t: dict, lim: dict, scale: int = 3, show_outline: bool = True, show_context: bool = True) -> bytes:
    """PNG bytes of the 4-5 tiles side by side, each upscaled by `scale` (nearest neighbour)."""
    from PIL import Image

    bf = _scale(t["bf"], *lim["bf"])
    d = _scale(t["dapi"], *lim["dapi"])
    f = _scale(t["fish"], *lim["fish"])
    z = np.zeros_like(d)
    rgb_bf = np.dstack([bf] * 3)
    if show_outline:
        rgb_bf[t["outline"]] = [1, 1, 0]
    tiles = [rgb_bf,                        # BF + outline
             np.dstack([z, z, d]),          # DAPI (blue)
             np.dstack([f, z, z]),          # FISH (red)
             np.dstack([f, z, d])]          # DAPI + FISH overlay (magenta where both)
    if show_context:
        c = np.dstack([_scale(t["context"], *lim["bf"])] * 3)
        c[t["context_outline"]] = [1, 1, 0]
        tiles.append(c)
    side = bf.shape[0] * scale
    ims = [Image.fromarray((x * 255).astype(np.uint8)).resize((side, side), Image.NEAREST) for x in tiles]
    row = Image.new("RGB", (len(ims) * side + (len(ims) - 1) * 6, side), "white")
    for i, im in enumerate(ims):
        row.paste(im, (i * (side + 6), 0))
    img = row
    buf = _io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def save_tiles(path, uids, tiles: list[dict], lim: dict):
    np.savez_compressed(path, cell_uid=np.asarray(uids, str),
                        **{k: np.stack([t[k] for t in tiles]).astype(np.float16 if k not in ("outline", "context_outline") else bool)
                           for k in tiles[0]},
                        **{f"lim_{k}": np.asarray(v, float) for k, v in lim.items()})


def load_tiles(path):
    z = np.load(path)
    uids = list(z["cell_uid"])
    lim = {k[4:]: tuple(z[k]) for k in z.files if k.startswith("lim_")}
    keys = [k for k in z.files if k != "cell_uid" and not k.startswith("lim_")]
    data = {k: z[k] for k in keys}
    return {u: {k: data[k][i].astype(np.float32) if data[k].dtype != bool else data[k][i] for k in keys}
            for i, u in enumerate(uids)}, lim


# ------------------------------------------------------------------------------------------
# labelling tool
# ------------------------------------------------------------------------------------------


def check_round2_allowed(round1_csv: Path, force: bool = False) -> None:
    """Round 2 only if >= 24 h passed since the labeller's last round-1 label."""
    if force:
        return
    if not Path(round1_csv).exists():
        raise RuntimeError(f"No round-1 labels at {round1_csv}; finish round 1 first.")
    last = pd.to_datetime(pd.read_csv(round1_csv).timestamp_utc, utc=True).max()
    waited = dt.datetime.now(dt.timezone.utc) - last
    if waited < dt.timedelta(hours=24):
        raise RuntimeError(f"Only {waited} since your last round-1 label; round 2 needs 24 h (FORCE_ROUND2 overrides).")


class LabelTool:
    """Interactive labelling widget. Call .show() in a notebook cell."""

    def __init__(self, sample: pd.DataFrame, tiles: dict, lim: dict, labeller: str, round_: int, out_csv,
                 scale: int = 3, show_outline: bool = True, show_context: bool = True, enable_stage: bool = False):
        mine = sample[sample.assigned_to.isin([labeller, "both"])]
        if round_ == 2:
            mine = mine[mine[f"repeat_{labeller}"]]
        self.order = mine.sort_values(f"order_{labeller}").cell_uid.tolist()
        self.tiles, self.lim, self.labeller, self.round = tiles, lim, labeller, round_
        self.out_csv = Path(out_csv)
        self.scale, self.show_outline, self.show_context, self.enable_stage = scale, show_outline, show_context, enable_stage
        self.done = set()
        if self.out_csv.exists():
            self.done = set(pd.read_csv(self.out_csv).cell_uid)
        self.pos = next((i for i, u in enumerate(self.order) if u not in self.done), len(self.order))
        self.t0 = time.time()

    def _append(self, uid: str, label: str):
        row = pd.DataFrame([{"cell_uid": uid, "labeller": self.labeller, "round": self.round, "label": label,
                             "stage": self.stage.value if (self.enable_stage and label == "infected") else "",
                             "note": self.note.value, "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                             "seconds_on_cell": round(time.time() - self.t0, 2)}])
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        row.to_csv(self.out_csv, mode="a", header=not self.out_csv.exists(), index=False)
        self.done.add(uid)

    def show(self):
        import ipywidgets as w
        from IPython.display import display

        self.img = w.Image(format="png")
        self.progress = w.HTML()
        self.note = w.Text(placeholder="optional note", layout=w.Layout(width="400px"))
        self.key = w.Text(placeholder="type 1-6 here", layout=w.Layout(width="120px"))
        self.stage = w.Dropdown(options=STAGES, value="unclear", description="stage")
        buttons = []
        for i, c in enumerate(CLASSES, start=1):
            b = w.Button(description=f"{i} {c}", layout=w.Layout(width="auto"))
            b.on_click(lambda _, c=c: self._label(c))
            buttons.append(b)
        back = w.Button(description="Back", button_style="warning")
        back.on_click(lambda _: self._back())
        self.key.observe(self._on_key, names="value")
        rows = [self.progress, self.img, w.HBox(buttons), w.HBox([self.key, self.note, back])]
        if self.enable_stage:
            rows.append(self.stage)
        rows.append(w.HTML(HELP))
        display(w.VBox(rows))
        self._refresh()

    def _on_key(self, change):
        v = change["new"].strip()
        if v in {str(i) for i in range(1, len(CLASSES) + 1)}:
            self.key.value = ""
            self._label(CLASSES[int(v) - 1])

    def _label(self, c: str):
        if self.pos >= len(self.order):
            return
        self._append(self.order[self.pos], c)
        self.note.value = ""
        self.pos = next((i for i in range(self.pos + 1, len(self.order)) if self.order[i] not in self.done), len(self.order))
        self._refresh()

    def _back(self):
        self.pos = max(self.pos - 1, 0)
        self._refresh()

    def _refresh(self):
        n = len(self.order)
        if self.pos >= n:
            self.progress.value = f"<b>All {n} cells labelled. Labels saved to {self.out_csv.name}.</b>"
            return
        uid = self.order[self.pos]
        relabel = " (already labelled; a new click replaces it)" if uid in self.done else ""
        self.progress.value = f"Cell {self.pos + 1} / {n} &nbsp; labelled: {len(self.done & set(self.order))}{relabel}"
        self.img.value = render(self.tiles[uid], self.lim, self.scale, self.show_outline, self.show_context)
        self.t0 = time.time()


class ReviewTool:
    """Review mode for the consensus step: shows a disagreement cell with both labels; choose the
    consensus class and type a one-line reason. Decisions append to review_csv."""

    def __init__(self, cells: pd.DataFrame, tiles: dict, lim: dict, review_csv, labellers=("A", "B")):
        self.cells, self.tiles, self.lim, self.out = cells.reset_index(drop=True), tiles, lim, Path(review_csv)
        self.A, self.B = labellers
        done = set(pd.read_csv(self.out).cell_uid) if self.out.exists() else set()
        self.pos = next((i for i, u in enumerate(self.cells.cell_uid) if u not in done), len(self.cells))

    def show(self):
        import ipywidgets as w
        from IPython.display import display

        self.img, self.info = w.Image(format="png"), w.HTML()
        self.choice = w.Dropdown(options=CLASSES, description="consensus")
        self.reason = w.Text(placeholder="one-line reason (required)", layout=w.Layout(width="500px"))
        save = w.Button(description="Save and next", button_style="success")
        save.on_click(lambda _: self._save())
        display(w.VBox([self.info, self.img, w.HBox([self.choice, self.reason, save])]))
        self._refresh()

    def _save(self):
        if not self.reason.value.strip():
            self.info.value += "<br><b style='color:red'>Type a reason first.</b>"
            return
        r = self.cells.iloc[self.pos]
        pd.DataFrame([{"cell_uid": r.cell_uid, "consensus_label": self.choice.value, "reason": self.reason.value.strip(),
                       "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat()}]).to_csv(
            self.out, mode="a", header=not self.out.exists(), index=False)
        self.reason.value = ""
        self.pos += 1
        self._refresh()

    def _refresh(self):
        if self.pos >= len(self.cells):
            self.info.value = f"<b>All {len(self.cells)} disagreements reviewed.</b>"
            return
        r = self.cells.iloc[self.pos]
        self.info.value = (f"Disagreement {self.pos + 1} / {len(self.cells)}: "
                           f"{self.A} said <b>{r[f'label_{self.A}']}</b>, {self.B} said <b>{r[f'label_{self.B}']}</b>")
        self.img.value = render(self.tiles[r.cell_uid], self.lim)
