"""The Word | Text screen, served from this computer only (127.0.0.1). The page reads the dictionary files and the
human data you downloaded through this local server; words and texts you type stay on this computer. The only
connections to the outside are the downloads you start in the Setup panel."""
import base64, json, threading, webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np, pandas as pd
from . import data as D
from .core import COLOURS as C, GROUPS
from .spelling import rules_for_page

WEB = Path(__file__).resolve().parent / "web"
def _dumps(o, **k): return json.dumps(o, allow_nan=False, **k)                      # browsers reject NaN in JSON
def _f32(a): return base64.b64encode(np.ascontiguousarray(np.nan_to_num(np.asarray(a, float)), dtype="<f4").tobytes()).decode()
def _u8(a): return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()
def _shares(x):
    x = np.nan_to_num(np.asarray(x, float)); s = x.sum(-1, keepdims=True); return np.divide(x, s, out=np.zeros_like(x), where=s > 0)
def _num(v, nd): return [None if pd.isna(x) else round(float(x), nd) for x in v]

@lru_cache(None)
def core_json():
    a, r = D.values("assoc"), D.values("ref"); idx = {w: i for i, w in enumerate(a.index)}
    def pack(df): return {"m": _f32(df[[f"m_{c}" for c in C]]), "g": {g: _f32(_shares(df[[f"g_{g}_{c}" for c in C]])) for g in GROUPS},
                          "U": _num(df.U, 4), "S": _num(df.S, 3), "z": {g: _num(df[f"z_{g}"], 3) for g in GROUPS}}
    ref = pack(r); ref["rows"] = [idx[w] for w in r.index]; ref["basis"] = r["basis"].tolist()
    return _dumps({"colours": C, "words": a.index.tolist(), "assoc": pack(a), "ref": ref, "version": D.meta()["data_version"], "spelling": rules_for_page()}, separators=(",", ":")).encode()

@lru_cache(None)
def methods_json(mode):
    R = D.method_values(mode); meta = D.meta()["modes"][mode]["methods"]
    st = [m for g in GROUPS for m in sorted(meta) if meta[m] == g]
    X = np.stack([R[[f"r_{m}_{c}" for c in C]].to_numpy(float) for m in st], 1)            # words × methods × 11
    has = np.isfinite(X).all(2) & (np.nan_to_num(X).sum(2) > 0)
    return _dumps({"studies": st, "group": [meta[m] for m in st], "has": _u8(has), "q": _f32(_shares(X))}, separators=(",", ":")).encode()

@lru_cache(None)
def text_json():
    from .text import _strength_table
    from .core import methods
    out = {m: _num(_strength_table(m, frozenset(methods(m))).sum(axis=1), 5) for m in ("assoc", "ref")}; out["stop"] = sorted(D.stopwords())
    return _dumps(out, separators=(",", ":")).encode()

def human_json(bundled_only=False):
    """the human data found in the human-data folder, in the page's format (built on each request: the folder may change).
    dist: distributions · top: top colours only (NRC split by its words with one sense and with several) · rating: Binder
    et al.'s colour rating (0–6)."""
    from . import human as H
    out = {"dist": {}, "top": {}, "rating": {}, "errors": {}, "why_top_only": H.WHY_TOP_ONLY, "why_rating": H.WHY_RATING}
    for k in H.SETS:
        s = H.SETS[k]
        if k not in H.available() or (bundled_only and s["get"] != "bundled"): continue
        try: T = H.load(k)
        except Exception as e: out["errors"][k] = str(e); continue
        if s["kind"] == "dist":
            out["dist"][k] = {"label": s["label"], "mode": s["mode"], "asked": s["asked"], "bundled": s["get"] == "bundled", "words": T.index.tolist(),
                              "n": [None if pd.isna(x) else int(x) for x in T["n"]], "q": _f32(_shares(T[C]))}
        elif s["kind"] == "top":
            parts = [(k + "_one", T[T.senses == "one"], " — words with one sense"), (k + "_multi", T[T.senses == "several"], " — words with several senses")] \
                if "senses" in T else [(k, T, "")]
            for key, t, part in parts:
                out["top"][key] = {"label": H.short(k) + part, "source": s["label"], "asked": s["asked"], "mode": s["mode"], "bundled": s["get"] == "bundled",
                                   "words": t.index.tolist(), "top": [[C.index(c) for c in str(x).split("|") if c in C] for x in t.top]}
        else:
            out["rating"][k] = {"label": H.short(k), "source": s["label"], "asked": s["asked"], "mode": s["mode"], "bundled": s["get"] == "bundled",
                                "words": T.index.tolist(), "v": _num(T["rating"], 3)}
    return _dumps(out, separators=(",", ":")).encode()

def status_json():
    from . import human as H, norms as N, text as T
    import importlib.util
    importlib.invalidate_caches(); spacy_ok = D.file_state(D.stopwords_file().parent, D.stopwords_file().name, D.STOPWORDS_SHA256) == "present" and importlib.util.find_spec("spacy") is not None and importlib.util.find_spec(T.SPACY_MODEL) is not None
    return _dumps({"version": D.meta()["data_version"], "data_dir": str(D.data_dir()), "human_dir": str(D.human_dir()),
                       "human": H.human_status(check_hash=True).to_dict("records"), "norms": N.norms_status().to_dict("records"),
                       "text_backend": {"ok": spacy_ok, "model": T.SPACY_MODEL, "how": "press “Download and install” in Setup, or run  wordcolor setup"},
                       "extra_tier": {"ok": False, "note": "see /api/extra"},
                       "why_top_only": H.WHY_TOP_ONLY}).encode()

def tokens_json(text, mode):
    """sentences with their tokens: [start, end, kind, word]; kind: p plain · o outside the dictionary (word = its base form) · w word · x word not counted in this mode."""
    from . import text as T
    tok = T.classify(text, mode); out = []
    u16 = [0]                                              # the page counts positions as JavaScript does (UTF-16 units)
    for ch in text: u16.append(u16[-1] + (2 if ord(ch) > 0xFFFF else 1))
    for _, g in tok.groupby("sentence"):
        a = u16[int(g.start.min())]; b = u16[int(g.end.max())]; toks = []
        for t in g.itertuples(index=False):
            kind = {"content": "w", "out_of_dictionary": "o", "not_a_noun": "x", "no_referent_value": "w"}.get(t.status, "p")
            toks.append([u16[int(t.start)], u16[int(t.end)], kind, t.word if isinstance(t.word, str) else (str(t.lemma).lower() if kind == "o" else None), t.status in ("stop_word", "number", "name")])
        out.append({"start": a, "end": b, "toks": toks})
    return _dumps({"sentences": out}).encode()

class _H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, body, ctype="application/json", code=200):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
    def _local(self):
        """Only requests addressed to this computer by its own name are answered. A page on another site that has its
        domain point at 127.0.0.1 sends that domain as Host, and is refused here."""
        port = self.server.server_address[1]
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"): return True
        self._send(b'{"error":"this server answers only to 127.0.0.1 or localhost"}', code=403); return False
    def _body(self, limit):
        """The JSON body of a request that comes from the screen itself: same origin, JSON, within the size limit."""
        port = self.server.server_address[1]
        if self.headers.get("Origin") not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
            self._send(b'{"error":"cross-origin"}', code=403); return None
        if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
            self._send(b'{"error":"send JSON"}', code=415); return None
        try: n = int(self.headers.get("Content-Length", 0))
        except ValueError: n = -1
        if n < 0 or n > limit: self._send(b'{"error":"request too long"}', code=413); return None
        try: req = json.loads(self.rfile.read(n) or b"{}")
        except ValueError: self._send(b'{"error":"not JSON"}', code=400); return None
        if not isinstance(req, dict): self._send(b'{"error":"not a JSON object"}', code=400); return None
        return req
    def do_GET(self):
        if not self._local(): return
        p = self.path.split("?")[0].split("#")[0]
        try:
            if p in ("/", "/index.html"): return self._send((WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
            if p == "/core.json": return self._send(core_json())
            if p in ("/methods_assoc.json", "/methods_ref.json"): return self._send(methods_json(p[9:-5]))
            if p == "/text.json": return self._send(text_json())
            if p == "/human.json": return self._send(human_json())
            if p.startswith("/fonts/"):
                f = WEB / "fonts" / p[7:]
                if f.parent == WEB / "fonts" and f.is_file(): return self._send(f.read_bytes(), "font/woff2" if f.suffix == ".woff2" else "text/plain; charset=utf-8")
                return self._send(b'{"error":"not found"}', code=404)
            if p in ("/ATTRIBUTION.md", "/LICENSE-DATA"):                                  # they come with the dictionary files
                f = next((d / p[1:] for d in (D.data_dir(), WEB.parent.parent) if (d / p[1:]).is_file()), None)
                return self._send(f.read_bytes(), "text/plain; charset=utf-8") if f else self._send(b'{"error":"not found"}', code=404)
            if p == "/api/status": return self._send(status_json())
            if p == "/api/setup":
                from . import setup as S
                return self._send(_dumps({"plan": S.plan(), "job": S.JOB.snapshot()}).encode())
            if p == "/api/extra":
                from . import extra as X
                return self._send(_dumps({"capabilities": X.capabilities()}).encode())
            if p == "/api/senses":
                from . import extra as X; from urllib.parse import parse_qs, urlsplit
                word = (parse_qs(urlsplit(self.path).query).get("word") or [""])[0][:80]; out = []
                for c in (X.senses(word) if word else []):
                    v = X.sense_value(word, c["number"])
                    out.append(dict(c, value=None if v is None else {k: v.get(k) for k in ("status", "dist", "top", "S", "S_pct", "U", "n_groups", "groups", "message", "where", "computed_on")}))
                return self._send(_dumps({"senses": out, "job": X.JOB.snapshot()}).encode())
            if p == "/api/compute":
                from . import extra as X; from urllib.parse import parse_qs, urlsplit
                q = parse_qs(urlsplit(self.path).query); word = (q.get("word") or [""])[0]; mode = (q.get("mode") or ["assoc"])[0]
                return self._send(_dumps({"job": X.JOB.snapshot(), "value": X.computed(word, mode) if word else None}).encode())
            self._send(b'{"error":"not found"}', code=404)
        except Exception as e: self._send(_dumps({"error": str(e)}).encode(), code=500)
    def do_POST(self):
        if not self._local(): return
        if self.path not in ("/api/tokens", "/api/setup", "/api/open", "/api/compute", "/api/computed"): return self._send(b'{"error":"not found"}', code=404)
        req = self._body(1_000_000 if self.path == "/api/tokens" else 65_536)
        if req is None: return
        if self.path == "/api/compute":
            from . import extra as X
            ws = req.get("words") if isinstance(req.get("words"), list) else [req.get("word", "")]
            ws = [w for w in (" ".join(str(x).split())[:80] for x in ws[:2000]) if w]; mode = req.get("mode", "assoc")
            if not ws or mode not in ("assoc", "ref"): return self._send(b'{"error":"word and mode"}', code=400)
            sense = req.get("sense") if isinstance(req.get("sense"), int) else None
            if sense is not None and mode != "assoc": return self._send(b'{"error":"senses are computed in association mode"}', code=400)
            context = " ".join(str(req.get("context") or "").split())[:600] or None
            if context is not None and (sense is not None or mode != "assoc"): return self._send(b'{"error":"a context chooses the sense in association mode; give no sense with it"}', code=400)
            one = sense is not None or context is not None
            return self._send(_dumps({"started": X.JOB.start(ws[:1] if one else ws, mode, sense, context)}).encode())
        if self.path == "/api/computed":
            from . import extra as X
            ws = req.get("words") if isinstance(req.get("words"), list) else []; mode = req.get("mode", "assoc")
            if mode not in ("assoc", "ref"): return self._send(b'{"error":"mode"}', code=400)
            return self._send(_dumps({"values": X.computed_many([str(x)[:80] for x in ws[:5000]], mode)}).encode())
        if self.path == "/api/open":
            from . import setup as S
            try: return self._send(_dumps({"opened": S.open_folder(str(req.get("key")))}).encode())
            except Exception as e: return self._send(_dumps({"error": str(e)}).encode(), code=400)
        if self.path == "/api/setup":
            from . import setup as S
            try:
                keys = req.get("keys")
                if keys is not None and not isinstance(keys, list): return self._send(b'{"error":"keys: a list"}', code=400)
                return self._send(_dumps({"started": S.run(set(map(str, keys)) if keys else None, wait=False)}).encode())
            except Exception as e: return self._send(_dumps({"error": str(e)}).encode(), code=500)
        try: self._send(tokens_json(str(req.get("text", "")), req.get("mode", "assoc")))
        except Exception as e:
            from .text import TextBackendMissing
            self._send(_dumps({"error": str(e), "backend_missing": isinstance(e, TextBackendMissing)}).encode(), code=501 if isinstance(e, TextBackendMissing) else 500)

def serve(port=8765, open_browser=True, block=True):
    """Open the Word | Text screen. The server listens on 127.0.0.1 only. block=False returns the server (call .shutdown())."""
    D.check(); srv = None
    for p in range(port, port + 20):
        try: srv = ThreadingHTTPServer(("127.0.0.1", p), _H); break
        except OSError: continue
    if srv is None: raise OSError(f"no free port between {port} and {port + 19}")
    url = f"http://127.0.0.1:{srv.server_address[1]}/"; print(f"Word Colour Profile: {url}   (Ctrl-C to stop)")
    if open_browser: threading.Timer(0.4, webbrowser.open, [url]).start()
    if not block: threading.Thread(target=srv.serve_forever, daemon=True).start(); srv.url = url; return srv
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    finally: srv.server_close()
