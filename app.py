"""
Voice Studio - a small ElevenLabs-style text-to-speech tool.

Run:
    pip install flask edge-tts
    python app.py
Then open http://localhost:5000

Voices: free Microsoft neural voices via edge-tts (includes Telugu: Mohan, Shruti,
plus Hindi, Tamil, English-India, and 100+ other languages). Needs internet.

Optional: set ELEVENLABS_API_KEY to also list/use your own ElevenLabs voices.
    Windows (cmd):   set ELEVENLABS_API_KEY=your_key
    Mac/Linux:       export ELEVENLABS_API_KEY=your_key
"""
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import gzip
import http.client
import io
import json
import os
import re
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave

from flask import Flask, Response, jsonify, request

app = Flask(__name__)
ON_VERCEL = bool(os.environ.get("VERCEL"))
EL_KEY = os.environ.get("ELEVENLABS_API_KEY", "").strip()
APP_PASSWORD = os.environ.get("APP_PASSWORD", "").strip()
_kraw = ",".join(os.environ.get(n, "") for n in ("GEMINI_API_KEY", "GEMINI_API_KEYS", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3", "GEMINI_API_KEY_4", "GOOGLE_API_KEY"))
GEMINI_KEYS = []
for _k in re.split(r"[,\s;]+", _kraw):
    if _k.strip() and _k.strip() not in GEMINI_KEYS:
        GEMINI_KEYS.append(_k.strip())
GEMINI_KEY = GEMINI_KEYS[0] if GEMINI_KEYS else ""  # first key; extra keys are used automatically when one runs out
_gk_idx = [0]
GEMINI_MODEL = os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
GEMINI_FALLBACK = os.environ.get("GEMINI_TTS_FALLBACK", "gemini-3.1-flash-tts-preview")
GEMINI_TTS_EXTRA = os.environ.get("GEMINI_TTS_EXTRA", "gemini-2.5-flash-preview-tts")
_cache = {}
_cache_ts = {}
_cache_lock = threading.Lock()

# ---------- persistent HTTP keep-alive pool ----------
_tls = threading.local()
_ssl_ctx = ssl.create_default_context()
_HAS_PROXY = bool(os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
                  or os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy"))


def _get_conn(scheme, host, port, timeout):
    conns = getattr(_tls, "conns", None)
    if conns is None:
        conns = _tls.conns = {}
    key = (scheme, host, port)
    c = conns.get(key)
    if c is None:
        if scheme == "https":
            c = http.client.HTTPSConnection(host, port, timeout=timeout, context=_ssl_ctx)
        else:
            c = http.client.HTTPConnection(host, port, timeout=timeout)
        conns[key] = c
    else:
        c.timeout = timeout
        if c.sock is not None:
            try:
                c.sock.settimeout(timeout)
            except OSError:
                pass
    return c, key


def _drop_conn(key):
    conns = getattr(_tls, "conns", None)
    if conns and key in conns:
        try:
            conns.pop(key).close()
        except Exception:
            pass


def http_request(method, url, body=None, headers=None, timeout=170):
    """HTTP request with persistent keep-alive connections and transparent gzip decompression.
    Returns (status_code, response_bytes).
    """
    hdrs = {"Accept-Encoding": "gzip"}
    if headers:
        hdrs.update(headers)
    if _HAS_PROXY:
        req = urllib.request.Request(url, data=body, method=method, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                return r.status, raw
        except urllib.error.HTTPError as e:
            raw = e.read()
            if e.headers and e.headers.get("Content-Encoding", "").lower() == "gzip":
                try:
                    raw = gzip.decompress(raw)
                except Exception:
                    pass
            return e.code, raw

    u = urllib.parse.urlsplit(url)
    scheme = u.scheme.lower()
    host = u.hostname
    port = u.port or (443 if scheme == "https" else 80)
    path = u.path + ("?" + u.query if u.query else "")
    if body is not None:
        hdrs.setdefault("Content-Length", str(len(body)))
    hdrs.setdefault("Connection", "keep-alive")

    for attempt in range(2):
        c, key = _get_conn(scheme, host, port, timeout)
        try:
            c.request(method, path, body=body, headers=hdrs)
            resp = c.getresponse()
            raw = resp.read()
            status = resp.status
            enc = (resp.getheader("Content-Encoding") or "").lower()
            conn_hdr = (resp.getheader("Connection") or "").lower()
            if conn_hdr == "close":
                _drop_conn(key)
            if enc == "gzip" and raw:
                try:
                    raw = gzip.decompress(raw)
                except Exception:
                    pass
            return status, raw
        except (http.client.RemoteDisconnected, http.client.BadStatusLine,
                http.client.CannotSendRequest, ConnectionResetError, BrokenPipeError, OSError):
            _drop_conn(key)
            if attempt == 1:
                raise


# ---------- persistent background asyncio loop + lazy edge_tts ----------
_edge_mod = None
_edge_lock = threading.Lock()
_loop = None
_loop_lock = threading.Lock()


def _edge_tts():
    global _edge_mod
    if _edge_mod is None:
        with _edge_lock:
            if _edge_mod is None:
                import edge_tts as _m
                _edge_mod = _m
    return _edge_mod


def _get_loop():
    global _loop
    if _loop is None:
        with _loop_lock:
            if _loop is None:
                lp = asyncio.new_event_loop()
                threading.Thread(target=lp.run_forever, daemon=True, name="edge-loop").start()
                _loop = lp
    return _loop


def run(coro):
    return asyncio.run_coroutine_threadsafe(coro, _get_loop()).result()


# ---------- auth & response compression ----------
@app.before_request
def _gate():
    """If APP_PASSWORD is set, the whole site asks for it (any username)."""
    if not APP_PASSWORD or request.path == "/healthz":
        return None
    a = request.authorization
    if a and a.password == APP_PASSWORD:
        return None
    return Response("Password required", 401,
                    {"WWW-Authenticate": 'Basic realm="Voice Studio"'})


@app.after_request
def _compress(resp):
    """Gzip JSON/HTML/text responses to cut transfer size 4x-6x on Render."""
    if (resp.status_code < 200 or resp.status_code >= 300 or resp.direct_passthrough
            or "Content-Encoding" in resp.headers
            or "gzip" not in request.headers.get("Accept-Encoding", "").lower()):
        return resp
    mt = (resp.mimetype or "").lower()
    if not (mt.startswith("text/") or mt in ("application/json", "application/javascript")):
        return resp
    data = resp.get_data()
    if len(data) < 512:
        return resp
    gz = gzip.compress(data, compresslevel=5)
    resp.set_data(gz)
    resp.headers["Content-Encoding"] = "gzip"
    resp.headers["Content-Length"] = str(len(gz))
    vary = resp.headers.get("Vary", "")
    if "accept-encoding" not in vary.lower():
        resp.headers["Vary"] = (vary + ", Accept-Encoding").strip(", ")
    return resp


@app.get("/healthz")
def healthz():
    return "ok"


# ---------- voices ----------
def edge_voices():
    if "edge" not in _cache:
        with _cache_lock:
            if "edge" not in _cache:
                out = []
                for v in run(_edge_tts().list_voices()):
                    short = v["ShortName"]
                    out.append({
                        "provider": "edge",
                        "id": short,
                        "name": short.split("-", 2)[2].replace("Neural", ""),
                        "locale": v["Locale"],
                        "gender": v["Gender"],
                        "tags": v.get("VoiceTag", {}).get("VoicePersonalities", []),
                    })
                _cache["edge"] = out
    return _cache["edge"]


def _el_get(path):
    status, raw = http_request("GET", "https://api.elevenlabs.io" + path,
                               headers={"xi-api-key": EL_KEY}, timeout=25)
    if status >= 400:
        raise RuntimeError(f"ElevenLabs API {status}: {raw.decode('utf8', 'replace')[:300]}")
    return json.loads(raw) if raw else {}


def eleven_voices():
    """Every voice in the user's ElevenLabs account (premade, cloned, saved from the library)."""
    if not EL_KEY:
        return []
    if "eleven" not in _cache:
        with _cache_lock:
            if "eleven" not in _cache:
                raw, token = [], None
                try:  # v2 with paging, 100 per page
                    for _ in range(50):
                        path = "/v2/voices?page_size=100&include_total_count=false"
                        if token:
                            path += "&next_page_token=" + urllib.parse.quote(token)
                        data = _el_get(path)
                        raw += data.get("voices", [])
                        token = data.get("next_page_token")
                        if not data.get("has_more") or not token:
                            break
                except Exception:
                    raw = _el_get("/v1/voices").get("voices", [])  # legacy fallback
                out = []
                for v in raw:
                    labels = v.get("labels", {}) or {}
                    cat = v.get("category") or ""
                    out.append({
                        "provider": "eleven",
                        "id": v["voice_id"],
                        "name": v["name"],
                        "locale": "multi",
                        "gender": (labels.get("gender") or "").capitalize(),
                        "tags": [x for x in [cat.capitalize() if cat else None, labels.get("language"),
                                             labels.get("accent"), labels.get("descriptive"),
                                             labels.get("use_case")] if x],
                        "preview": v.get("preview_url"),
                        "featured": cat in ("cloned", "professional", "generated"),
                    })
                _cache["eleven"] = out
    return _cache["eleven"]


# name, descriptor, gender, featured
GEMINI_VOICES = [
    ("Charon", "Informative", "Male", True), ("Kore", "Firm", "Female", True),
    ("Puck", "Upbeat", "Male", True), ("Sulafat", "Warm", "Female", True),
    ("Algenib", "Gravelly", "Male", True), ("Leda", "Youthful", "Female", True),
    ("Fenrir", "Excitable", "Male", True), ("Achernar", "Soft", "Female", True),
    ("Sadaltager", "Knowledgeable", "Male", True),
    ("Zephyr", "Bright", "Female", False), ("Orus", "Firm", "Male", False),
    ("Aoede", "Breezy", "Female", False), ("Callirrhoe", "Easy-going", "Female", False),
    ("Autonoe", "Bright", "Female", False), ("Enceladus", "Breathy", "Male", False),
    ("Iapetus", "Clear", "Male", False), ("Umbriel", "Easy-going", "Male", False),
    ("Algieba", "Smooth", "Male", False), ("Despina", "Smooth", "Female", False),
    ("Erinome", "Clear", "Female", False), ("Rasalgethi", "Informative", "Male", False),
    ("Laomedeia", "Upbeat", "Female", False), ("Alnilam", "Firm", "Male", False),
    ("Schedar", "Even", "Male", False), ("Gacrux", "Mature", "Female", False),
    ("Pulcherrima", "Forward", "Female", False), ("Achird", "Friendly", "Male", False),
    ("Zubenelgenubi", "Casual", "Male", False), ("Vindemiatrix", "Gentle", "Female", False),
    ("Sadachbia", "Lively", "Male", False),
]


def _api(method, path, body=None, timeout=170):
    data = json.dumps(body).encode() if body is not None else None
    status, raw = http_request(
        method, "https://generativelanguage.googleapis.com/v1beta/" + path,
        body=data,
        headers={"x-goog-api-key": GEMINI_KEY, "Content-Type": "application/json"},
        timeout=timeout,
    )
    if status >= 400:
        raise RuntimeError(f"Gemini API {status}: {raw.decode('utf8', 'replace')[:500]}")
    return json.loads(raw) if raw else {}


def custom_voices():
    """Voices the user replicated (their own voice), stored in their Google project."""
    now = time.time()
    if "custom" in _cache and now < _cache_ts.get("custom", 0):
        return _cache["custom"]
    with _cache_lock:
        if "custom" in _cache and time.time() < _cache_ts.get("custom", 0):
            return _cache["custom"]
        try:
            data = _api("GET", "voices?type=replicated", timeout=12)
        except Exception:
            # Cache empty result briefly so every page load doesn't re-hit an unavailable endpoint
            _cache["custom"] = []
            _cache_ts["custom"] = time.time() + 300
            return []
        out = []
        for v in (data.get("voices") or []):
            vid = v.get("id") or str(v.get("name", "")).split("/")[-1]
            if not str(vid).startswith("voice_"):
                continue
            out.append({"provider": "gemini", "id": vid, "locale": "multi", "gender": "",
                        "name": v.get("display_name") or v.get("displayName") or "My voice",
                        "tags": ["My voice", "Cloned"], "featured": True, "custom": True})
        _cache["custom"] = out
        _cache_ts["custom"] = time.time() + 3600
        return out


def gemini_voices():
    return [{
        "provider": "gemini", "id": n, "name": n, "locale": "multi", "gender": g,
        "tags": (["Top pick"] if f else []) + [d, "Natural"], "featured": f,
    } for n, d, g, f in GEMINI_VOICES]


@app.get("/api/voices")
def api_voices():
    voices, errors = [], []
    # Fetch all voice providers concurrently instead of sequentially
    with ThreadPoolExecutor(max_workers=3) as ex:
        f_custom = ex.submit(custom_voices) if GEMINI_KEY else None
        f_edge = ex.submit(edge_voices)
        f_eleven = ex.submit(eleven_voices) if EL_KEY else None

        if GEMINI_KEY:
            try:
                voices += f_custom.result()
            except Exception:
                pass
            voices += gemini_voices()
        try:
            voices += f_edge.result()
        except Exception as e:  # network down etc.
            errors.append(f"Free voices unavailable: {e}")
        if f_eleven is not None:
            try:
                voices += f_eleven.result()
            except Exception as e:
                errors.append(f"ElevenLabs voices unavailable: {e}")

    resp = jsonify({"voices": voices, "errors": errors, "eleven": bool(EL_KEY),
                    "gemini": bool(GEMINI_KEY)})
    resp.headers["Cache-Control"] = "private, max-age=120"
    return resp


# ---------- synthesis ----------
async def edge_synth(text, voice, rate, pitch, volume):
    comm = _edge_tts().Communicate(text, voice, rate=f"{rate:+d}%",
                                   pitch=f"{pitch:+d}Hz", volume=f"{volume:+d}%")
    buf = bytearray()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buf += chunk["data"]
    return bytes(buf)


def eleven_synth(text, voice, model, stability, similarity):
    body = json.dumps({
        "text": text,
        "model_id": model,
        "voice_settings": {"stability": stability, "similarity_boost": similarity},
    }).encode()
    status, raw = http_request(
        "POST",
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice}?output_format=mp3_44100_128",
        body=body,
        headers={"xi-api-key": EL_KEY, "Content-Type": "application/json"},
        timeout=120,
    )
    if status >= 400:
        raise RuntimeError(f"ElevenLabs API {status}: {raw.decode('utf8', 'replace')[:400]}")
    return raw


# ---------- Gemini (natural voices, lossless WAV) ----------
def _post_json(url, body, timeout=120):
    keys = GEMINI_KEYS or ([GEMINI_KEY] if GEMINI_KEY else [""])
    n = len(keys)
    payload = json.dumps(body).encode()
    err = None
    for ki in range(n):
        idx = (_gk_idx[0] + ki) % n
        status, raw = http_request(
            "POST", url,
            body=payload,
            headers={"x-goog-api-key": keys[idx], "Content-Type": "application/json"},
            timeout=timeout,
        )
        if status < 400:
            _gk_idx[0] = idx
            return json.loads(raw) if raw else {}
        err = RuntimeError(f"Gemini API {status}: {raw.decode('utf8', 'replace')[:400]}")
        if status == 429 and ki < n - 1:
            continue
        raise err
    raise err or RuntimeError("Gemini request failed")


def _find_audio(obj):
    """Find base64 audio anywhere in the response (works for both API shapes)."""
    found = []

    def walk(x):
        if isinstance(x, dict):
            mt = str(x.get("mimeType") or x.get("mime_type") or "")
            if isinstance(x.get("data"), str) and (x.get("type") == "audio" or mt.startswith("audio")):
                found.append((x["data"], mt))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(obj)
    if not found:
        return None
    return base64.b64decode(found[-1][0])


def pcm_to_wav(pcm, rate=24000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def to_wav(data):
    return data if data[:4] == b"RIFF" else pcm_to_wav(data)


def merge_wavs(blobs):
    if len(blobs) == 1:
        return blobs[0]
    frames, params = [], None
    for b in blobs:
        with wave.open(io.BytesIO(b)) as w:
            params = params or w.getparams()
            frames.append(w.readframes(w.getnframes()))
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams(params)
        w.writeframes(b"".join(frames))
    return out.getvalue()


def split_text(text, limit=1200):
    parts = re.findall(r"[^.!?\u0964\n]+[.!?\u0964\n]*", text) or [text]
    chunks, cur = [], ""
    for p in parts:
        if cur and len(cur) + len(p) > limit:
            chunks.append(cur.strip())
            cur = ""
        cur += p
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def _gemini_tts_routes():
    routes = [("interactions", GEMINI_MODEL), ("generateContent", GEMINI_FALLBACK)]
    if GEMINI_TTS_EXTRA and GEMINI_TTS_EXTRA not in (GEMINI_MODEL, GEMINI_FALLBACK):
        routes.append(("generateContent", GEMINI_TTS_EXTRA))
    good = _cache.get("tts_route")
    if good and good in routes:
        routes.remove(good)
        routes.insert(0, good)
    return routes


def gemini_one(text, voice, style):
    errs = []
    for kind, model in _gemini_tts_routes():
        try:
            if kind == "interactions":
                part = {"type": "text", "text": text}
                if style:
                    part["annotations"] = [{"type": "speech_metadata", "style": style}]
                data = _post_json("https://generativelanguage.googleapis.com/v1beta/interactions", {
                    "model": model,
                    "input": [{"type": "user_input", "content": [part]}],
                    "response_format": {"type": "audio"},
                    "generation_config": {"speech_config": [{"voice": voice}]},
                })
            else:
                prompt = f"Say in a {style} way: {text}" if style else text
                data = _post_json(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", {
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {
                            "responseModalities": ["AUDIO"],
                            "speechConfig": {"voiceConfig": (
                                {"voice": voice} if voice.startswith("voice_")
                                else {"prebuiltVoiceConfig": {"voiceName": voice}})},
                        },
                    })
            audio = _find_audio(data)
            if audio:
                _cache["tts_route"] = (kind, model)
                return to_wav(audio)
            errs.append(f"{kind}/{model}: no audio in response")
        except Exception as e:
            s = str(e)
            errs.append(s)
            if any(c in s for c in ("API 401", "API 403", "API 429")):
                break
    raise RuntimeError(" | ".join(errs))


def gemini_synth(text, voice, style):
    chunks = split_text(text)
    if len(chunks) == 1:
        return gemini_one(chunks[0], voice, style)
    # Warm route on first chunk if not cached yet, then parallelize remaining chunks
    if "tts_route" not in _cache:
        first = gemini_one(chunks[0], voice, style)
        with ThreadPoolExecutor(max_workers=3) as ex:
            rest = list(ex.map(lambda c: gemini_one(c, voice, style), chunks[1:]))
        return merge_wavs([first] + rest)
    with ThreadPoolExecutor(max_workers=3) as ex:
        blobs = list(ex.map(lambda c: gemini_one(c, voice, style), chunks))
    return merge_wavs(blobs)


@app.post("/api/replicate")
def api_replicate():
    """Create a replicated voice from the user's reference clip + spoken consent clip."""
    if not GEMINI_KEY:
        return jsonify({"error": "GEMINI_API_KEY is not set on the server."}), 400
    d = request.get_json(force=True)
    if not d.get("source") or not d.get("consent"):
        return jsonify({"error": "Both the reference and the consent recording are required."}), 400
    name = (d.get("name") or "My voice").strip()[:60] or "My voice"
    try:
        res = _api("POST", "voices", {"store": True, "voice": {
            "model": GEMINI_MODEL, "type": "replicated", "display_name": name,
            "replicated": {
                "source_audio": {"mime_type": "audio/wav", "data": d["source"]},
                "consent_audio": {"mime_type": "audio/wav", "data": d["consent"]},
            }}})
    except Exception as e:
        m = str(e)
        if "403" in m and ("Paid Quota" in m or "PERMISSION_DENIED" in m):
            m = ("Google only allows voice cloning on a paid Gemini plan (Paid Tier 1 or higher), and this key is on the free plan. "
                 "Use 'Clone with ElevenLabs' below instead, or upgrade the Gemini project's billing.")
        return jsonify({"error": m}), 500
    _cache.pop("custom", None)
    _cache_ts.pop("custom", None)
    return jsonify({"id": res.get("id") or str(res.get("name", "")).split("/")[-1], "name": name})


def _multipart(fields, files):
    import uuid as _u
    bd = "----vs" + _u.uuid4().hex
    out = []
    for k, v in fields.items():
        out.append(f'--{bd}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for k, fn, ct, data in files:
        out.append(f'--{bd}\r\nContent-Disposition: form-data; name="{k}"; filename="{fn}"\r\nContent-Type: {ct}\r\n\r\n'.encode() + data + b"\r\n")
    out.append(f"--{bd}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={bd}"


@app.post("/api/eleven/clone")
def api_eleven_clone():
    """Instant voice clone in the user's own ElevenLabs account (needs a plan that includes cloning)."""
    if not EL_KEY:
        return jsonify({"error": "ELEVENLABS_API_KEY is not set on the server."}), 400
    if request.form.get("permission") != "yes":
        return jsonify({"error": "Please confirm that the person agreed to this."}), 400
    name = (request.form.get("name") or "My voice").strip()[:60] or "My voice"
    files = []
    for f in request.files.getlist("files")[:5]:
        if not (f.filename or "").lower().endswith(".mp3"):
            return jsonify({"error": "Only MP3 files are accepted."}), 400
        files.append(("files", re.sub(r"[^A-Za-z0-9._-]", "_", f.filename), "audio/mpeg", f.read()))
    if not files:
        return jsonify({"error": "Choose at least one MP3 recording."}), 400
    body, ctype = _multipart({"name": name, "remove_background_noise": "false",
                              "description": "Cloned in Voice Studio with the speaker's permission"}, files)
    try:
        status, raw = http_request(
            "POST", "https://api.elevenlabs.io/v1/voices/add",
            body=body, headers={"xi-api-key": EL_KEY, "Content-Type": ctype}, timeout=120,
        )
        if status >= 400:
            msg = raw.decode("utf8", "replace")[:400]
            if status == 401:
                msg = "ElevenLabs rejected the API key (401). Replace ELEVENLABS_API_KEY on Render with a working key. " + msg
            elif status in (402, 403) or "can_not_use_instant_voice_cloning" in msg:
                msg = "Your ElevenLabs plan does not include instant voice cloning. " + msg
            return jsonify({"error": msg}), 500
        res = json.loads(raw)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    _cache.pop("eleven", None)
    return jsonify({"id": res.get("voice_id"), "name": name})


@app.delete("/api/eleven/voice/<vid>")
def api_eleven_delete(vid):
    if not EL_KEY or not re.fullmatch(r"[A-Za-z0-9]{10,40}", vid):
        return jsonify({"error": "Invalid voice."}), 400
    try:
        status, raw = http_request("DELETE", "https://api.elevenlabs.io/v1/voices/" + vid,
                                   headers={"xi-api-key": EL_KEY}, timeout=40)
        if status >= 400:
            return jsonify({"error": raw.decode("utf8", "replace")[:300]}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    _cache.pop("eleven", None)
    return jsonify({"ok": True})


@app.delete("/api/replicate/<vid>")
def api_replicate_delete(vid):
    if not GEMINI_KEY or not re.fullmatch(r"voice_[A-Za-z0-9_-]+", vid):
        return jsonify({"error": "Invalid voice."}), 400
    try:
        _api("DELETE", "voices/" + vid)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    _cache.pop("custom", None)
    _cache_ts.pop("custom", None)
    return jsonify({"ok": True})


def synth_any(d):
    """Text -> speech with any engine. Returns (audio_bytes, mimetype)."""
    text = (d.get("text") or "").strip()
    if not text:
        raise ValueError("Please enter some text.")
    prov = d.get("provider")
    if prov == "gemini":
        if not GEMINI_KEY:
            raise ValueError("GEMINI_API_KEY is not set on the server.")
        return gemini_synth(text, d["voice"], (d.get("style") or "").strip()), "audio/wav"
    if prov == "eleven":
        if not EL_KEY:
            raise ValueError("ELEVENLABS_API_KEY is not set.")
        audio = eleven_synth(text, d["voice"], d.get("model") or "eleven_v3",
                             float(d.get("stability", 0.5)), float(d.get("similarity", 0.75)))
    else:
        audio = run(edge_synth(text, d["voice"], int(d.get("rate", 0)),
                               int(d.get("pitch", 0)), int(d.get("volume", 0))))
    if not audio:
        raise RuntimeError("No audio returned. Check the voice and text language.")
    return audio, "audio/mpeg"


@app.post("/api/tts")
def api_tts():
    d = request.get_json(force=True)
    try:
        audio, mt = synth_any(d)
        # Skip ffmpeg WAV->MP3 conversion for quick previews (browsers play WAV natively)
        if mt == "audio/wav" and not d.get("preview"):
            try:
                ff = video.ffmpeg_exe()
                if ff:
                    r = subprocess.run(
                        [ff, "-v", "error", "-f", "wav", "-i", "pipe:0",
                         "-c:a", "libmp3lame", "-b:a", "128k", "-compression_level", "9",
                         "-f", "mp3", "pipe:1"],
                        input=audio, capture_output=True, timeout=120)
                    if r.returncode == 0 and r.stdout:
                        audio, mt = r.stdout, "audio/mpeg"
            except Exception:
                pass
        return Response(audio, mimetype=mt)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------- cached & pre-gzipped index.html ----------
_INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
_index_cache = {"mtime": None, "raw": b"", "gz": b"", "etag": ""}


def _load_index():
    st = os.stat(_INDEX_PATH)
    if _index_cache["mtime"] != st.st_mtime:
        raw = open(_INDEX_PATH, "rb").read()
        _index_cache.update(
            mtime=st.st_mtime,
            raw=raw,
            gz=gzip.compress(raw, compresslevel=6),
            etag=f'"{int(st.st_mtime)}-{st.st_size}"',
        )
    return _index_cache


@app.get("/")
def index():
    c = _load_index()
    if request.headers.get("If-None-Match") == c["etag"]:
        return Response(status=304, headers={"ETag": c["etag"], "Cache-Control": "no-cache"})
    hdrs = {"ETag": c["etag"], "Cache-Control": "no-cache", "Vary": "Accept-Encoding"}
    if "gzip" in request.headers.get("Accept-Encoding", "").lower():
        hdrs["Content-Encoding"] = "gzip"
        return Response(c["gz"], mimetype="text/html; charset=utf-8", headers=hdrs)
    return Response(c["raw"], mimetype="text/html; charset=utf-8", headers=hdrs)


import sys  # noqa: E402
import video  # noqa: E402
import tools  # noqa: E402

video.init(app, sys.modules[__name__])
tools.init(app, sys.modules[__name__])


def _warmup():
    """Pre-warm caches in the background after boot so the first user click is instant."""
    try:
        video.ffmpeg_exe()
    except Exception:
        pass
    try:
        edge_voices()
    except Exception:
        pass
    if GEMINI_KEY:
        try:
            custom_voices()
        except Exception:
            pass
        try:
            tools.discover_models()
        except Exception:
            pass


if not ON_VERCEL and not os.environ.get("VS_NO_WARMUP"):
    threading.Thread(target=_warmup, daemon=True, name="warmup").start()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Voice Studio running at http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
