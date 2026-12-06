"""The planar page itself in headless Chrome on a machine with a GPU: `planar_electron_webgpu.html` served from its
folder and opened with WebGPU on Vulkan, its own JavaScript and its own GPU work run as a reader's browser runs them,
and read back as a reader sees them.

Running `python -m examples.standard_model.fine_structure.planar_web_browser` on a machine with Google Chrome, the
`playwright` package and a Vulkan driver opens the page and records it in stages: as it loads its first scene; as
the separation of the wells is clicked to nothing and on to the most the torus allows, the two lowest levels then
shown one after the other, and back; as the field's cyclotron frequency is clicked to its most, the two lowest levels,
the two spins of the lowest, then shown one after the other, and back to nothing; and as the ground state's v/c is
clicked to its least, its most and back, the page's setup gliding to each aim. It writes the whole run as one clip of
the rows of text under the picture and the level diagram, `plots/staggered_electron/planar_page/browser_run`, a still of
the page with its picture at the end of each stage, `browser_<stage>`, and after each level shown, `browser_apart_lowest`,
`browser_apart_next`, `browser_field_lowest`, `browser_field_next`. At the end of the load and of each click of v/c
to an end of its range it shows the lowest level afresh from the solve, by the keys N and P, prints the time step, the
beats of the lowest two levels and of one level spacing in wall seconds and the voltage of the lowest four shells
against its cap and the mass, and sets the three pictures of the lowest level side by side, the same orbital in the
same wells at the least, the scenes' and the most v/c, as `browser_velocity_orbitals`. It prints what the page
reports under its picture at every second, what it logs, every error it shows or throws, and when the diagram first
showed levels and when they first stood settled.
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

import numpy as np
from PIL import Image

from examples import PLOT_DIR
from examples.standard_model.fine_structure import planar_web as web
from examples.util.animation import check_frame_duration, kept

folder = "staggered_electron/planar_page"
page_folder = Path(__file__).parent
# Chrome headless with WebGPU on the machine's Vulkan driver, as on a reader's machine with the flag that turns it on.
chrome_flags = ["--no-sandbox", "--use-angle=vulkan", "--enable-features=Vulkan", "--disable-vulkan-surface",
                "--enable-unsafe-webgpu", "--ignore-gpu-blocklist"]
# The browser's window, wide and tall enough for the picture, its lines and the level diagram; the clip's frames, at
# the page's frame time, as the browser's recording gives them.
window, frame_ms = (720, 1000), 40
# The clicks: each slider set far along its range at once, its aim, which the page's setup glides to. The separation
# to nothing, then to the wells as far apart as the torus allows, then back to the scenes'; the field to its most and
# back to nothing; v/c to the least, then to the most, then back.
sweep_tick = 0.25
scenes_separation, scenes_speed, least_speed, most_speed = float(web.halfway_separation), float(web.velocity), 0.2, 0.5
farthest, most_field = float(web.separation_range[1]), float(web.field_range[1])
# The two lowest levels shown one after the other: the lowest, reached by stepping down until the line under the
# picture names it, `n_steps_down` levels at most, then the next one up, each kept as a still.
n_steps_down = 12
two_lowest = lambda name: (("lowest", f"{name}_lowest"), ("n", f"{name}_next"))
# The stages: each a slider and its clicks, as the seconds into the stage and the value set, how long the stage runs,
# whether it ends by showing the lowest level afresh for the side-by-side still, and the keys pressed at its end, each
# with the name of the still kept after it, if any.
stages = (("load", "field", (), 20.0, True, ()),
          ("separation", "separation", ((0.0, 0.0), (10.0, farthest)), 24.0, False, two_lowest("apart")),
          ("separation_back", "separation", ((0.0, scenes_separation),), 12.0, False, ()),
          ("field", "field", ((0.0, most_field),), 14.0, False, two_lowest("field")),
          ("field_off", "field", ((0.0, 0.0),), 8.0, False, ()),
          ("slowest", "velocity", ((0.0, least_speed),), 24.0, True, ()),
          ("fastest", "velocity", ((0.0, most_speed),), 16.0, True, ()),
          ("speed_back", "velocity", ((0.0, scenes_speed),), 8.0, False, ()))
# What the page shows under its picture, its fields row by row.
rows = ("#state", "#pace", "#progress_fields", "#levels_rows", "#solve_row", "#error_line")
# Each picture of the lowest level in the side-by-side still: the part of the canvas about the wells.
orbital_crop = (320, 160)
# What the stills show, the page from the picture to the sliders, and what the clip shows, the lines under the picture
# to the sliders: headless Chrome's own capture of the page leaves the picture's WebGPU canvas out, so the stills take
# it from the canvas itself.
shown_from, shown_to, clipped_from = "#view", "#sliders", "#state"


def served() -> tuple[http.server.ThreadingHTTPServer, str]:
    """The page's folder served on a free port of this machine, where the browser treats the page as secure."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(page_folder))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/planar_electron_webgpu.html"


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


def still(page, name: str) -> Image.Image:
    """The page as a reader sees it, from the picture to the sliders, as a still under `name`: the browser's capture of
    the page, the picture read from its canvas in the frame it is drawn and set in its place. Gives the picture."""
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
    return drawn


def side_by_side(pictures: list[tuple[str, Image.Image]], name: str) -> None:
    """The middles of `pictures`, each its label above it, side by side as a still under `name`."""
    from matplotlib import font_manager
    from PIL import ImageDraw, ImageFont
    width, height = orbital_crop
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 13)
    sheet = Image.new("RGB", (len(pictures) * width, height + 18), (11, 11, 13))
    draw = ImageDraw.Draw(sheet)
    for number, (label, picture) in enumerate(pictures):
        left, top = (picture.width - width) // 2, (picture.height - height) // 2
        sheet.paste(picture.crop((left, top, left + width, top + height)), (number * width, 18))
        draw.text((number * width + 6, 2), label, fill=(201, 201, 207), font=font)
    path = PLOT_DIR / f"{name}.png"
    sheet.save(path)
    kept(path)


def measured(page, speed: float) -> str:
    """At the speed `speed`: the leapfrog's step, the beat of the lowest level against the next, `1σg` against `1σu`,
    and the beat across one level spacing, each in wall seconds at the page's most steps a second, from the levels the
    diagram reads; and the voltage at the classical reach of the top of the lowest four shells, four level spacings,
    over the voltage's cap and over the mass, and the highest level the diagram reads over the cap."""
    mass, omega = np.sqrt(web.mass_omega) / speed, np.sqrt(web.mass_omega) * speed
    step = min(web.most_courant * web.spacing, web.stability / mass)
    values = dict((page.locator(f"#level_{index}").inner_text().split()[0], float(page.locator(f"#level_{index}").inner_text().split()[1]))
                  for index in range(4) if page.locator(f"#level_{index}").inner_text().strip())
    turn = lambda spacings: 2 * np.arcsin(0.5 * step * (mass + spacings * omega))
    beat = lambda first, second: 2 * np.pi / abs(turn(second) - turn(first)) / web.most_steps
    # The lowest level of each symmetry the diagram reads, whatever its number or spin arrow.
    lowest = {symmetry: min(value for label, value in values.items() if label.rstrip("↑↓").endswith(symmetry)) for symmetry in ("σg", "σu")}
    return (f"v/c {speed:.2f}: step {step:.3f}, σg–σu beat {beat(lowest['σg'], lowest['σu']):.1f} s, level spacing beat "
            f"{beat(lowest['σg'], lowest['σg'] + 1):.1f} s, top shell voltage {4 * omega / (web.voltage_cap * mass):.2f} of the cap and "
            f"{4 * omega / mass:.2f} of the mass, highest level read {max(values.values()) * omega / (web.voltage_cap * mass):.2f} of the cap")


def main() -> None:
    from playwright.sync_api import sync_playwright
    server, url = served()
    recordings = Path(tempfile.mkdtemp())
    errors = []
    crop, reached, finished = None, stages[0][0], False
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True, args=chrome_flags)
        context = browser.new_context(viewport=dict(width=window[0], height=window[1]), record_video_dir=str(recordings),
                                      record_video_size=dict(width=window[0], height=window[1]))
        page = context.new_page()
        page.on("console", lambda message: print(f"console {message.type}: {message.text}", flush=True))
        page.on("pageerror", lambda error: (errors.append(str(error)), print(f"page error: {error}", flush=True)))
        opened = time.perf_counter()
        page.goto(url)
        # When the level diagram first shows levels, and when its lowest four first stand settled.
        moments = {}
        print("adapter:", page.evaluate("navigator.gpu ? navigator.gpu.requestAdapter().then(a => a ? a.info.vendor + ' ' + a.info.architecture + ' ' + a.info.device + ' ' + a.info.description : 'none') : 'no navigator.gpu'"), flush=True)
        try:
            orbitals = []
            for stage, slider, clicks, seconds, lowest, after in stages:
                reached = stage
                began, said, clicked = time.perf_counter(), 0.0, 0
                while time.perf_counter() - began < seconds:
                    while clicked < len(clicks) and time.perf_counter() - began >= clicks[clicked][0]:
                        page.evaluate(f"(() => {{ const input = document.getElementById('{slider}'); input.value = {clicks[clicked][1]}; "
                                      "input.dispatchEvent(new Event('input')); })()")
                        clicked += 1
                    page.wait_for_timeout(1000 * sweep_tick)
                    if time.perf_counter() - said >= 1.0:
                        said = time.perf_counter()
                        print(f"{stage} {said - began:4.1f} s: {report(page)}", flush=True)
                    lowest_shown, state = page.locator("#level_3").inner_text().strip(), page.locator("#levels_state").inner_text()
                    for moment, come in (("levels", bool(page.locator("#level_0").inner_text().strip())), ("settled", bool(lowest_shown) and state == "settled")):
                        if come and moment not in moments:
                            moments[moment] = time.perf_counter() - opened
                            print(f"{moment} {moments[moment]:.1f} s after the page opened", flush=True)
                for key, kept_as in after:
                    if key == "lowest":
                        for _ in range(n_steps_down):
                            lowest_name = (page.locator("#level_0").inner_text().split() or [""])[0]
                            if lowest_name and f" {lowest_name} " in f" {page.locator('#state_name').inner_text()} ":
                                break
                            page.keyboard.press("p")
                            page.wait_for_timeout(900)
                    else:
                        page.keyboard.press(key)
                    page.wait_for_timeout(1800)
                    if kept_as:
                        print(f"{stage}, after {key}: {report(page)}", flush=True)
                        still(page, f"{folder}/browser_{kept_as}")
                # The lowest level shown afresh: the next level up, then the one below it.
                if lowest:
                    for key in ("n", "p"):
                        page.keyboard.press(key)
                        page.wait_for_timeout(800)
                    page.wait_for_timeout(1500)
                    print(f"{stage} shows: {report(page)}", flush=True)
                    print("measures at", measured(page, float(page.locator("#velocity_value").inner_text())), flush=True)
                crop = region(page, clipped_from)
                picture = still(page, f"{folder}/browser_{stage}")
                if lowest:
                    speed = page.locator("#velocity_value").inner_text()
                    orbitals.append((float(speed), f"v/c {speed} · {page.locator('#state_name').inner_text()}", picture))
                errors += [text for text in [page.locator("#error_line").inner_text()] if text]
            side_by_side([(label, picture) for _, label, picture in sorted(orbitals, key=lambda entry: entry[0])],
                         f"{folder}/browser_velocity_orbitals")
            finished = True
        finally:
            video = page.video.path()
            context.close()
            browser.close()
            server.shutdown()
            name = f"{folder}/browser_run" + ("" if finished and not errors else f"_crashed_in_{reached}")
            clip_from(Path(video), crop or dict(x=0, y=0, width=window[0], height=window[1]), name)
            shutil.rmtree(recordings, ignore_errors=True)
    print("moments:", {moment: round(at, 1) for moment, at in moments.items()}, flush=True)
    print("errors:", errors or "none", flush=True)


if __name__ == "__main__":
    main()
