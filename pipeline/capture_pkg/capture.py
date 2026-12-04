"""Google Images capture for the word-colour dictionary (screenshot study). Same settings as the pilot capture
(work/pilot/screenshot_keha.py): visible Chrome, incognito, en-US / gl=us, page 1920x937 at scale 1, Google dark theme,
one browser reused, random gap between words in three stages (22-67 s → 30-90 s → 45-135 s; one step slower after each block
page, never faster again; the stage survives restarts in pace_state.json, every change is logged in pace_log.csv),
capped exponential back-off after a block page. In-page waits end when the visible result images have loaded
(with a minimum and a maximum), not after fixed times.
Usage: python3 capture.py            (words.txt in this folder, output to the pictures folder — shots/ here, or the path in
                                    shots_dir.txt, e.g. a USB disk; resumes, skipping words already done;
                                    a word whose capture fails 3 times is listed in failed.txt and skipped)
       python3 capture.py --words a,b,c --out <folder>   (test run on a few words; pacing state kept in that folder)
       touch STOP                   (stops cleanly after the current word)
Each word gives <pictures>/<2 hex>/<word>.webp (viewport, lossless WebP checked pixel-for-pixel against the PNG capture;
the PNG is kept instead if the check fails) and <word>.json beside it (image file name, tile rectangles, timing, browser and OS
versions). A page in the wrong theme or size, or a blank render, is not saved and is not the word's failure: the word is retried
in a fresh browser; if it happens again there, it is handled like a block page (one pace stage slower, back-off)."""
import io, json, os, platform, random, socket, sys, time
import numpy as np
from PIL import Image
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); from paths import shots_root, word_dir, json_path
OUT = shots_root()
JS_TILES = """
const out=[]; const vw=window.innerWidth, vh=window.innerHeight, dpr=window.devicePixelRatio;
let top=0;                                                   // bottom edge of fixed/sticky header bars covering the page top
for (const el of document.querySelectorAll('body *')) {
  const cs=getComputedStyle(el); if (cs.position!=='fixed' && cs.position!=='sticky') continue;
  const r=el.getBoundingClientRect(); if (r.top<=5 && r.width>vw*0.5 && r.height<vh*0.4) top=Math.max(top,r.bottom);
}
for (const im of document.querySelectorAll('img')) {
  const r=im.getBoundingClientRect();
  if (r.width<60 || r.height<60) continue;                  // icons, chips, logo-sized items
  if (r.bottom<=top || r.top>=vh || r.right<=0 || r.left>=vw) continue;
  if (getComputedStyle(im).visibility==='hidden' || getComputedStyle(im).opacity==='0') continue;
  out.push([Math.max(0,r.left)*dpr, Math.max(top,r.top)*dpr, Math.min(vw,r.right)*dpr, Math.min(vh,r.bottom)*dpr]);
}
return {tiles: out, header_bottom: top*dpr, dpr: dpr, vw: vw, vh: vh};
"""

def make_driver():
    o = webdriver.ChromeOptions()
    # dark mode is forced at the browser level (prefers-color-scheme and the client hint both say dark); the browser's
    # own user-agent is kept (a fixed one would not match the real Chrome and looks automated); the automation
    # flags are switched off (both switches need the leading "--")
    for a in ["--no-sandbox", "--disable-dev-shm-usage", "--incognito", "--lang=en-US", "--disable-extensions",
              "--disable-plugins", "--force-color-profile=srgb", "--force-dark-mode",
              "--disable-blink-features=AutomationControlled", "--window-size=1920,1080", "--force-device-scale-factor=1"]:
        o.add_argument(a)
    o.add_experimental_option("excludeSwitches", ["enable-automation"]); o.add_experimental_option("useAutomationExtension", False)
    d = webdriver.Chrome(options=o)
    fix_view(d)
    return d

VIEW_W, VIEW_H = 1920, 937          # same viewport as the headless pilot captures; independent of the physical monitor
def fix_view(d):
    d.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {"width": VIEW_W, "height": VIEW_H, "deviceScaleFactor": 1, "mobile": False})
    d.execute_cdp_cmd("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-color-scheme", "value": "dark"}]})
    # Google follows the OS theme through this client hint; dark is pinned so every page has background 34,36,42.
    d.execute_cdp_cmd("Network.enable", {})
    d.execute_cdp_cmd("Network.setExtraHTTPHeaders", {"headers": {"Sec-CH-Prefers-Color-Scheme": "dark"}})

# Pacing:
# - between words: Scrapy's RANDOMIZE_DOWNLOAD_DELAY rule, uniform 0.5x-1.5x a base delay. Stages: STAGES below.
#   Each block page moves one stage slower, for good.
# - after a block page: close the browser, capped exponential backoff with "equal jitter" (AWS Architecture Blog,
#   Brooker 2015): d = min(CAP, BASE * 2**(n-1)); wait = d/2 + uniform(0, d/2). Counter resets after a success.
STAGES = [45, 60, 90]                   # base delays; gap = uniform(0.5, 1.5) x base. Stage 0 keeps the pilot's rate (pilot:
                                        # about 27 s of fixed page waits + 30 s mean gap = about 57 s per word, 0 blocks in 280
                                        # words); page waits end when the images have loaded (about 10 s), so 45 s base
                                        # gives the same rate. A 10 s base drew 21 block pages in 10 hours.
BACKOFF_BASE, BACKOFF_CAP = 600, 7200   # 10 min, doubling, capped at 2 h
MAX_BLOCKS = 6                          # consecutive block pages before stopping

class Blocked(Exception): pass
class PageGlitch(Exception): pass       # wrong theme / viewport / blank render: Google's or the browser's state, not the word's
class StorageError(Exception): pass     # pictures folder missing / not writable / full: not the word's fault, never a strike

def online():
    try:
        socket.create_connection(("www.google.com", 443), timeout=5).close(); return True
    except OSError:
        return False

JS_LOADED = """
const vh=window.innerHeight; let n=0, ok=0;
for (const im of document.querySelectorAll('img')) {
  const r=im.getBoundingClientRect(); if (r.width<60 || r.height<60 || r.bottom<=0 || r.top>=vh) continue;
  n++; if (im.complete && im.naturalWidth>0) ok++;
}
return [n, ok];
"""
def wait_loaded(d, least, most):
    """wait at least `least` s, then until every visible result image (≥ 60 px) has decoded (at least 10 of them), at
    most `most` s. Returns seconds waited."""
    t = time.time(); time.sleep(least)
    while time.time() - t < most:
        n, ok = d.execute_script(JS_LOADED)
        if n >= 10 and ok == n: break
        time.sleep(0.5)
    return round(time.time() - t, 1)

def shoot(word, d):
    t0 = time.time(); waits = {}
    if True:
        fix_view(d)
        d.get("https://www.google.com/imghp?hl=en&gl=us")
        box = d.find_element(By.NAME, "q"); box.send_keys(word.replace("_", " ")); box.send_keys(Keys.RETURN)
        time.sleep(2)
        if "/sorry/" in d.current_url: raise Blocked(word)
        waits["results"] = wait_loaded(d, 2, 20)
        if "/sorry/" in d.current_url: raise Blocked(word)
        d.execute_script("window.scrollTo(0, document.body.scrollHeight * 0.05);")
        waits["after_scroll"] = wait_loaded(d, 2, 30)
        fix_view(d); time.sleep(2)
        png = d.get_screenshot_as_png()
        if "/sorry/" in d.current_url: raise Blocked(word)
        info = d.execute_script(JS_TILES); info["url"] = d.current_url
        if not info["tiles"]: raise ValueError("no image tiles on the page")
        info["dark_bg"] = d.execute_script("return getComputedStyle(document.body).backgroundColor")
        arr = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))                # a blank render (all page background
        tile_px = np.concatenate([arr[int(y0):int(y1), int(x0):int(x1)].reshape(-1, 3) for x0, y0, x1, y1 in info["tiles"]])   # inside every tile) is not a capture
        if not (tile_px != np.array([34, 36, 42])).any(axis=1).any(): raise PageGlitch("blank screenshot (tiles show only the page background)")
        if info["dark_bg"] != "rgb(34, 36, 42)": print(f"  WARNING page theme {info['dark_bg']}", flush=True); raise PageGlitch(f"page theme {info['dark_bg']}")
        if (info["vw"], info["vh"], info["dpr"]) != (VIEW_W, VIEW_H, 1):
            print(f"  WARNING viewport {info['vw']}x{info['vh']} dpr {info['dpr']}", flush=True); raise PageGlitch("viewport")
    info["word"] = word; info["seconds"] = round(time.time() - t0, 1); info["waits"] = waits
    info["captured_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z"); info["chrome"] = d.capabilities.get("browserVersion")
    info["os"] = platform.platform(); info["timezone"] = time.strftime("%Z")
    info["machine"] = socket.gethostname(); info["order"] = "reverse" if REVERSE else "forward"
    info["python"] = platform.python_version(); info["selenium"] = webdriver.__version__ if hasattr(webdriver, "__version__") else __import__("selenium").__version__
    img, data = to_lossless_webp(png)                                         # image first, json last: a word counts
    if not OUT.is_dir(): raise StorageError(f"pictures folder missing: {OUT}")
    if not (OUT / ".wc_shots").exists(): raise StorageError(f"{OUT} has no .wc_shots marker (not the folder setup.sh made — e.g. another disk with the same name)")
    import shutil
    if shutil.disk_usage(OUT).free < 8e9: raise StorageError(f"less than 8 GB free on {OUT} — stopping before the disk fills")
    try:
        d_ = word_dir(OUT, word); d_.mkdir(parents=True, exist_ok=True)
        info["image"] = f"{word}.{img}"; write_atomic(d_ / info["image"], data)  # as done only when its json exists
        write_atomic(json_path(OUT, word), json.dumps(info).encode())
    except OSError as e:
        raise StorageError(str(e))
    return info

def to_lossless_webp(png):
    """lossless WebP, kept only if it decodes to exactly the same pixels as the PNG; otherwise the PNG is kept."""
    src = Image.open(io.BytesIO(png)).convert("RGB"); buf = io.BytesIO(); src.save(buf, "WEBP", lossless=True, method=6)
    same = np.array_equal(np.asarray(src), np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")))
    return ("webp", buf.getvalue()) if same else ("png", png)

def write_atomic(path, data):
    """write to a temporary file, flush it to the disk, then rename, so a power cut never leaves a half-written file
    under the final name."""
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "wb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)

def load_stage():
    s = OUT / "pace_state.json"
    return json.loads(s.read_text())["stage"] if s.exists() else 0
def set_stage(stage, why):
    write_atomic(OUT / "pace_state.json", json.dumps({"stage": stage}).encode())
    new = not (OUT / "pace_log.csv").exists()
    with open(OUT / "pace_log.csv", "a") as f:
        if new: f.write("time,stage,base_delay_s,reason\n")
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')},{stage},{STAGES[stage]},{why}\n")

REVERSE = "--reverse" in sys.argv or (HERE / "REVERSE").exists()   # file REVERSE in this folder = this machine goes backwards
if __name__ == "__main__":
    if "--out" in sys.argv:                                                     # test runs: a folder of their own, marked here
        OUT = Path(sys.argv[sys.argv.index("--out") + 1]); OUT.mkdir(parents=True, exist_ok=True); (OUT / ".wc_shots").touch()
    OUT.mkdir(parents=True, exist_ok=True)
    if "--words" in sys.argv: words = [w.strip().replace(" ", "_") for w in sys.argv[sys.argv.index("--words") + 1].split(",") if w.strip()]
    else: words = [w.strip().replace(" ", "_") for w in open(HERE / "words.txt") if w.strip()]
    if REVERSE: words = words[::-1]                                             # a second machine starts from the end of the list
    stage = load_stage()
    if not (OUT / "pace_log.csv").exists(): set_stage(stage, "start")
    print(f"pace stage {stage}: gap {0.5 * STAGES[stage]:.0f}-{1.5 * STAGES[stage]:.0f} s", flush=True)
    FAILED = (OUT if "--out" in sys.argv else HERE) / "failed.txt"
    tries = {}
    if FAILED.exists():
        for w in FAILED.read_text().split():
            tries[w] = tries.get(w, 0) + 1
    MAX_TRIES = 3                                                               # a word that fails 3 times is left out
    todo = [w for w in words if not json_path(OUT, w).exists() and tries.get(w, 0) < MAX_TRIES]
    print(f"{len(words) - len(todo)} done, {len(todo)} to go", flush=True)
    d, blocks, fails, glitch = make_driver(), 0, 0, 0
    while todo:
        if (HERE / "STOP").exists(): print("STOP file found, stopping", flush=True); break
        w = todo[0]
        try:
            i = shoot(w, d); print(f"{time.strftime('%m-%d %H:%M')} {w}: tiles={len(i['tiles'])} {i['seconds']}s (stage {stage})", flush=True); todo.pop(0); blocks = 0; fails = 0; glitch = 0
        except (Blocked, PageGlitch) as e:
            if isinstance(e, PageGlitch) and glitch == 0:                       # first time: a fresh browser, same word, no strike
                glitch = 1; print(f"{time.strftime('%m-%d %H:%M')} {w}: PAGE GLITCH ({e}) — fresh browser, same word, no strike", flush=True)
                d.quit(); d = make_driver(); continue
            # a block page, or a glitch that persists in a fresh browser (Google serving a different page): handled as a block
            glitch = 0; blocks += 1
            print(f"{w}: BLOCK PAGE ({blocks}/{MAX_BLOCKS}) at {time.strftime('%m-%d %H:%M')}" + (f" — persistent page glitch: {e}" if isinstance(e, PageGlitch) else ""), flush=True); d.quit()
            if stage < len(STAGES) - 1:
                stage += 1; set_stage(stage, f"block page at word {w}"); print(f"  pace now stage {stage}: gap {0.5 * STAGES[stage]:.0f}-{1.5 * STAGES[stage]:.0f} s", flush=True)
            if blocks >= MAX_BLOCKS: print("stopping: too many block pages", flush=True); break
            cap = min(BACKOFF_CAP, BACKOFF_BASE * 2 ** (blocks - 1)); w8 = cap / 2 + random.uniform(0, cap / 2)
            print(f"  next try in {w8/60:.0f} min", flush=True); time.sleep(w8); d = make_driver(); continue
        except StorageError as e:
            print(f"{time.strftime('%m-%d %H:%M')} STORAGE PROBLEM: {e} — stopping, no strike for {w}", flush=True); break
        except Exception as e:
            if not online():                                                    # network down: wait, no strike for the word
                print(f"{time.strftime('%m-%d %H:%M')} {w}: network down — waiting 60 s, no strike", flush=True)
                d.quit(); time.sleep(60); d = make_driver(); continue
            fails += 1; print(f"{time.strftime('%m-%d %H:%M')} {w}: FAILED {type(e).__name__}: {e}", flush=True); todo.pop(0)
            with open(FAILED, "a") as f: f.write(w + "\n")
            if fails >= 20: print("stopping: 20 failures in a row — check the browser", flush=True); break
            d.quit(); d = make_driver()
        if todo: time.sleep(random.uniform(0.5 * STAGES[stage], 1.5 * STAGES[stage]))
    d.quit()
