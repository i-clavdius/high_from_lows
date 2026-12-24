"""Window for marking an object, and optional details inside it, on a frame.

Used by ``fuse_object.py --pick``. The first rectangle dragged is the object;
any further ones are details ("patches") to be fused on their own.
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

MIN_BOX, MIN_PATCH = 40, 20  # smallest usable sides, in frame pixels
HELP = ("left/right: change frame   drag: mark   u: undo   scroll: zoom   "
        "0: reset view   Enter: run   Esc: cancel")


class Picker:
    def __init__(self, paths, index):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        self.plt, self.Rectangle = plt, Rectangle
        self.paths, self.index = paths, index
        self.box, self.patches = None, []
        self.start = self.rubber = None
        self.done = self.cancelled = False
        self.note = "Drag a rectangle around the object"
        with plt.rc_context({"toolbar": "None"}):
            self.fig = plt.figure("Mark the object", figsize=(13, 8))
        # matplotlib binds arrows and letters to its own actions; drop those.
        handler = getattr(self.fig.canvas.manager, "key_press_handler_id", None)
        if handler is not None:
            self.fig.canvas.mpl_disconnect(handler)
        self.ax = self.fig.add_axes([0, 0.03, 1, 0.91])
        self.ax.axis("off")
        self.fig.text(0.5, 0.01, HELP, ha="center", fontsize=9)
        self.title = self.fig.text(0.5, 0.96, "", ha="center", fontsize=11)
        self.artist, self.marks = None, []
        for name, fn in (("button_press_event", self.press),
                         ("motion_notify_event", self.motion),
                         ("button_release_event", self.release),
                         ("scroll_event", self.scroll),
                         ("key_press_event", self.key),
                         ("close_event", self.closed)):
            self.fig.canvas.mpl_connect(name, fn)
        self.load()

    # ---- drawing ----
    def load(self):
        im = np.asarray(Image.open(self.paths[self.index]).convert("RGB"))
        self.h, self.w = im.shape[:2]
        if self.artist is None:
            self.artist = self.ax.imshow(im)
        else:
            self.artist.set_data(im)
        self.draw()

    def draw(self):
        for m in self.marks:
            m.remove()
        self.marks = []
        if self.box:
            self.marks.append(self.outline(self.box, "yellow"))
        for b in self.patches:
            self.marks.append(self.outline(b, "cyan"))
        self.title.set_text(f"[{self.index}] "
                            f"{os.path.basename(self.paths[self.index])}  -  "
                            f"{self.note}")
        self.fig.canvas.draw_idle()

    def outline(self, b, colour):
        return self.ax.add_patch(self.Rectangle(
            (b[0] - .5, b[1] - .5), b[2] - b[0], b[3] - b[1], fill=False,
            edgecolor=colour, linewidth=1.5))

    def view(self, x0, y0, x1, y1):
        self.ax.set_xlim(x0 - .5, x1 - .5)
        self.ax.set_ylim(y1 - .5, y0 - .5)

    # ---- events ----
    def press(self, e):
        if e.button == 1 and e.inaxes is self.ax:
            self.start = (e.xdata, e.ydata)

    def motion(self, e):
        if self.start is None or e.inaxes is not self.ax:
            return
        if self.rubber is not None:
            self.rubber.remove()
        x, y = self.start
        self.rubber = self.ax.add_patch(self.Rectangle(
            (min(x, e.xdata), min(y, e.ydata)), abs(e.xdata - x),
            abs(e.ydata - y), fill=False, edgecolor="white", linestyle="--"))
        self.fig.canvas.draw_idle()

    def release(self, e):
        if self.start is None or e.button != 1:
            return
        (xa, ya), self.start = self.start, None
        if self.rubber is not None:
            self.rubber.remove()
            self.rubber = None
        # Converted by hand so a drag may end outside the picture.
        xb, yb = self.ax.transData.inverted().transform((e.x, e.y))
        lim = self.box or (0, 0, self.w, self.h)
        b = (max(lim[0], round(min(xa, xb) + .5)), max(lim[1], round(min(ya, yb) + .5)),
             min(lim[2], round(max(xa, xb) + .5)), min(lim[3], round(max(ya, yb) + .5)))
        need = MIN_PATCH if self.box else MIN_BOX
        if b[2] - b[0] < need or b[3] - b[1] < need:
            self.note = (f"Too small: needs {need} px a side"
                         + (", inside the yellow box" if self.box else ""))
        elif self.box is None:
            self.box = b
            mx, my = (b[2] - b[0]) * .3, (b[3] - b[1]) * .3
            self.view(b[0] - mx, b[1] - my, b[2] + mx, b[3] + my)
            self.note = "Drag details inside it (optional), then press Enter"
        else:
            self.patches.append(b)
            self.note = f"{len(self.patches)} detail(s) marked; Enter to run"
        self.draw()

    def scroll(self, e):
        if e.inaxes is not self.ax:
            return
        f = 0.8 if e.button == "up" else 1.25
        (x0, x1), (y1, y0) = self.ax.get_xlim(), self.ax.get_ylim()
        if f > 1 and (x1 - x0) * f > self.w * 1.5:
            return self.reset()
        self.ax.set_xlim(e.xdata + (x0 - e.xdata) * f, e.xdata + (x1 - e.xdata) * f)
        self.ax.set_ylim(e.ydata + (y1 - e.ydata) * f, e.ydata + (y0 - e.ydata) * f)
        self.fig.canvas.draw_idle()

    def reset(self):
        self.view(0, 0, self.w, self.h)
        self.draw()

    def key(self, e):
        if e.key in ("left", "right"):
            if self.box:
                self.note = "Marks belong to this frame: undo them (u) to move"
                return self.draw()
            step = 1 if e.key == "right" else -1
            self.index = min(max(self.index + step, 0), len(self.paths) - 1)
            self.load()
        elif e.key in ("u", "backspace"):
            if self.patches:
                self.patches.pop()
                self.note = "Detail removed"
            elif self.box:
                self.box = None
                self.note = "Drag a rectangle around the object"
                self.view(0, 0, self.w, self.h)
            self.draw()
        elif e.key == "0":
            self.reset()
        elif e.key in ("enter", "return"):
            if self.box:
                self.done = True
            else:
                self.note = "Mark the object first"
                self.draw()
        elif e.key == "escape":
            self.cancelled = True

    def closed(self, _):
        self.cancelled = self.cancelled or not self.done

    def run(self):
        """Block until finished; (frame, box, patches), or None if cancelled."""
        self.plt.show(block=False)
        self.plt.pause(0.2)
        if min(self.fig.bbox.size) < 100:  # e.g. a shell with no screen attached
            self.plt.close(self.fig)
            raise SystemExit("--pick could not open a usable window here; run it "
                             "from a normal terminal, or use --box")
        while not (self.done or self.cancelled):
            self.plt.pause(0.05)
        self.plt.close(self.fig)
        return None if self.cancelled else (self.index, self.box, self.patches)


def pick(paths, index):
    try:
        import matplotlib
        import matplotlib.pyplot as plt
        plt.switch_backend(matplotlib.get_backend())
        interactive = matplotlib.get_backend().lower() not in (
            "agg", "pdf", "ps", "svg", "cairo", "template")
    except ImportError:
        interactive = False
    if not interactive:
        raise SystemExit("--pick needs a desktop session; use --box instead")
    return Picker(paths, index).run()
