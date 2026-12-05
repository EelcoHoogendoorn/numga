"""The live page itself in headless Chrome on a machine with a GPU: `electron_webgpu.html` served from its folder and
opened with WebGPU on Vulkan, its own JavaScript and its own GPU work run as a reader's browser runs them, and read back
as a reader sees them.

Running `python -m examples.standard_model.fine_structure.spatial_web_browser` on a machine with Google Chrome, the
`playwright` package and a Vulkan driver opens the page and records it in stages: as it loads its first scene; as
the separation of the wells is clicked to nothing and on to the most the torus allows, and back; as the field's
cyclotron frequency is clicked to its most and back to nothing; and as v/c is clicked to its least, its most and
back, the page's setup gliding to each aim. It writes the whole run as one clip of the lines under the picture and
the level diagram,
`plots/staggered_electron/flythrough/browser_run`, and a still of the page with its picture at the end of each stage,
`browser_<stage>`; and prints what the page reports under its picture at every second, what it logs, and every
error it shows or throws.
"""

from __future__ import annotations

import base64
import functools
import io
import http.server
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from PIL import Image

from examples import PLOT_DIR
from examples.standard_model.fine_structure import spatial_scenarios as scenarios
from examples.util.animation import check_frame_duration, kept

folder = "staggered_electron/flythrough"
page_folder = Path(__file__).parent
# Chrome headless with WebGPU on the machine's Vulkan driver, as on a reader's machine with the flag that turns it on.
chrome_flags = ["--no-sandbox", "--use-angle=vulkan", "--enable-features=Vulkan", "--disable-vulkan-surface",
                "--enable-unsafe-webgpu", "--ignore-gpu-blocklist"]
# The browser's window, wide and tall enough for the picture, its lines and the level diagram; the clip's frames, at
# the page's frame time, as the browser's recording gives them.
window, frame_ms = (720, 1200), 40
# The clicks: each slider set far along its range at once, its aim, which the page's setup glides to.
scenes_separation, scenes_speed = float(scenarios.halfway_separation), float(scenarios.velocity)
farthest, most_field = float(scenarios.separation_range[1]), float(scenarios.field_range[1])
least_speed, most_speed = float(scenarios.velocity_range[0]), float(scenarios.velocity_range[1])
# The two lowest levels shown one after the other: the lowest, reached by stepping down until the line under the
# picture names it, `n_steps_down` levels at most, then the next one up, each kept as a still.
n_steps_down = 12
two_lowest = lambda name: (("lowest", f"{name}_lowest"), ("n", f"{name}_next"))
# The stages: each a slider and its clicks, as the seconds into the stage and the value set, how long the stage runs,
# and the keys pressed at its end, each with the name of the still kept after it.
stages = (("load", "field", (), 40.0, ()),
          ("separation", "separation", ((0.0, 0.0), (12.0, farthest)), 40.0, two_lowest("apart")),
          ("separation_back", "separation", ((0.0, scenes_separation),), 24.0, ()),
          ("field", "field", ((0.0, most_field),), 30.0, two_lowest("field")),
          ("field_off", "field", ((0.0, 0.0),), 16.0, ()),
          ("slowest", "velocity", ((0.0, least_speed),), 24.0, ()),
          ("fastest", "velocity", ((0.0, most_speed),), 20.0, ()),
          ("speed_back", "velocity", ((0.0, scenes_speed),), 12.0, ()))
# What the page shows around its picture, its fields row by row.
rows = ("#view_row", "#state", "#pace", "#progress_fields", "#phase_fields", "#levels_rows", "#timing", "#error_line")
# What the stills show, the page from the line above the picture to the sliders, and what the clip shows, the lines
# under the picture to the sliders: headless Chrome's own capture of the page leaves the picture's WebGPU canvas out, so
# the stills take it from the canvas itself.
shown_from, shown_to, clipped_from = "#view_row", "#sliders", "#state"


def served() -> tuple[http.server.ThreadingHTTPServer, str]:
    """The page's folder served on a free port of this machine, where the browser treats the page as secure."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(page_folder))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/electron_webgpu.html"


def region(page, first: str) -> dict:
    """The part of the page from the element `first` to the sliders."""
    top, bottom = page.locator(first).bounding_box(), page.locator(shown_to).bounding_box()
    return dict(x=0, y=int(top["y"]) - 4, width=window[0], height=int(bottom["y"] + bottom["height"] - top["y"]) + 8)


def report(page) -> str:
    """The page's lines under its picture, as one line."""
    return " | ".join(" · ".join(page.locator(selector).inner_text().split()) for selector in rows)


def clip_from(video: Path, crop: dict, name: str) -> None:
    """The browser's recording of the run as a WebP clip under `name` in the shared plots, cropped to `crop`, every
    frame as recorded, encoded by ffmpeg a frame at a time."""
    check_frame_duration(frame_ms, False)
    path = PLOT_DIR / f"{name}.webp"
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(video), "-vf",
                    f"fps={1000 // frame_ms},crop={crop['width']}:{crop['height']}:{crop['x']}:{crop['y']}",
                    "-c:v", "libwebp_anim", "-quality", "75", "-loop", "0", str(path)], check=True)
    kept(path)
    print(f"clip {path.name}: {path.stat().st_size / 1e6:.1f} MB", flush=True)


def still(page, name: str) -> None:
    """The page as a reader sees it, from the line naming the state shown to the sliders, as a still under `name`:
    the browser's capture of the page, the picture read from its canvas in the frame it is drawn and set in its
    place."""
    crop = region(page, shown_from)
    shot = Image.open(io.BytesIO(page.screenshot(clip=crop))).convert("RGB")
    data = page.evaluate("""new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() =>
        resolve(document.getElementById('view').toDataURL('image/png')))))""")
    drawn = Image.open(io.BytesIO(base64.b64decode(data.split(",", 1)[1]))).convert("RGB")
    view = page.locator("#view").bounding_box()
    shot.paste(drawn, (int(view["x"]) - crop["x"], int(view["y"]) - crop["y"]))
    path = PLOT_DIR / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    shot.save(path)
    kept(path)


def main() -> None:
    from playwright.sync_api import sync_playwright
    server, url = served()
    recordings = Path(tempfile.mkdtemp())
    errors = []
    crop, reached = None, stages[0][0]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True, args=chrome_flags)
        context = browser.new_context(viewport=dict(width=window[0], height=window[1]), record_video_dir=str(recordings),
                                      record_video_size=dict(width=window[0], height=window[1]))
        page = context.new_page()
        page.on("console", lambda message: print(f"console {message.type}: {message.text}", flush=True))
        page.on("pageerror", lambda error: (errors.append(str(error)), print(f"page error: {error}", flush=True)))
        opened = time.perf_counter()
        page.goto(url)
        # When the page first draws, when its level diagram first shows levels, and when they first stand settled.
        moments = {}
        print("adapter:", page.evaluate("navigator.gpu ? navigator.gpu.requestAdapter().then(a => a ? a.info.vendor + ' ' + a.info.architecture + ' ' + a.info.device + ' ' + a.info.description : 'none') : 'no navigator.gpu'"), flush=True)
        try:
            for stage, slider, clicks, seconds, after in stages:
                reached = stage
                began, clicked = time.perf_counter(), 0
                while time.perf_counter() - began < seconds:
                    while clicked < len(clicks) and time.perf_counter() - began >= clicks[clicked][0]:
                        page.evaluate(f"(() => {{ const input = document.getElementById('{slider}'); input.value = {clicks[clicked][1]}; "
                                      "input.dispatchEvent(new Event('input')); })()")
                        clicked += 1
                    page.wait_for_timeout(1000)
                    print(f"{stage} {time.perf_counter() - began:4.0f} s: {report(page)}", flush=True)
                    lowest, state = page.locator("#level_0").inner_text().strip(), page.locator("#levels_state").inner_text()
                    for moment, come in (("drawing", bool(page.locator("#pace_fps").inner_text().strip())), ("levels", bool(lowest)),
                                         ("settled", bool(lowest) and state == "settled")):
                        if come and moment not in moments:
                            moments[moment] = time.perf_counter() - opened
                            print(f"{moment} {moments[moment]:.0f} s after the page opened", flush=True)
                for key, kept_as in after:
                    if key == "lowest":
                        for _ in range(n_steps_down):
                            lowest_name = (page.locator("#level_0").inner_text().split() or [""])[0]
                            if lowest_name and f" {lowest_name} " in f" {page.locator('#state_name').inner_text()} ":
                                break
                            page.keyboard.press("p")
                            page.wait_for_timeout(1500)
                    else:
                        page.keyboard.press(key)
                    page.wait_for_timeout(2500)
                    print(f"{stage}, after {key}: {report(page)}", flush=True)
                    still(page, f"{folder}/browser_{kept_as}")
                crop = region(page, clipped_from)
                still(page, f"{folder}/browser_{stage}")
                errors += [text for text in [page.locator("#error_line").inner_text()] if text]
        finally:
            video = page.video.path()
            context.close()
            browser.close()
            server.shutdown()
            name = f"{folder}/browser_run" + ("" if crop and not errors else f"_crashed_in_{reached}")
            clip_from(Path(video), crop or dict(x=0, y=0, width=window[0], height=window[1]), name)
            shutil.rmtree(recordings, ignore_errors=True)
    print("errors:", errors or "none", flush=True)


if __name__ == "__main__":
    main()
