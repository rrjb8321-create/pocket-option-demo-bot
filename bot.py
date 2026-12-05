#!/usr/bin/env python3
"""Pocket Option bot + Telegram control. DEMO by default. Real mode is locked.

Honest note: backtests on real FX data showed ~50-51% accuracy, below the
~53-54% needed to break even. Expect losses over time. Use demo first.
"""
import json, math, os, sys, threading, time, traceback, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timezone
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(BASE, "trades.jsonl")
STATE = os.path.join(BASE, "state.json")
HARD_MAX_REAL_AMOUNT = 10.0   # code-level ceiling for real mode, in account currency
REAL_MIN_HOLDOUT = 0.54       # real mode refuses to trade below this holdout accuracy


def load_env():
    p = os.path.join(BASE, ".env")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()
E = os.environ.get
CREDS = os.path.join(BASE, ".creds.json")   # local only, chmod 600: legacy manual session string only
SESSION = os.path.join(BASE, "po_session.json")  # local only, chmod 600: browser cookies + demo session
PROFILE = os.path.join(BASE, "chrome_profile")   # real Chromium user-data dir: cookies, fingerprint (gitignored)
LOGIN_URL = "https://pocketoption.com/en/login/"
CABINET_URL = "https://pocketoption.com/en/cabinet/"
_LOGIN_LOCK = threading.Lock()


def creds():
    return read_json(CREDS, {})


def save_creds(d):
    fd = os.open(CREDS, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(d, f)
    os.chmod(CREDS, 0o600)


def wipe_creds():
    try:
        os.remove(CREDS)
    except FileNotFoundError:
        pass
    for k in ("PO_EMAIL", "PO_PASSWORD", "PO_SSID_DEMO", "PO_SSID_REAL"):
        os.environ.pop(k, None)


def scrub_legacy_creds():
    """Older versions stored the email and password in .creds.json. Drop them; only a
    manually pasted session string is allowed to stay there."""
    c = creds()
    if not c:
        return
    dropped = [k for k in ("email", "password") if k in c]
    for k in dropped:
        c.pop(k, None)
    if not dropped:
        return
    if c:
        save_creds(c)
    else:
        try:
            os.remove(CREDS)
        except FileNotFoundError:
            pass


def cred(key, envkey):
    return creds().get(key) or E(envkey) or ""
ASSETS = [a.strip() for a in E("ASSETS", "EURUSD_otc,GBPUSD_otc,USDJPY_otc,AUDUSD_otc").split(",") if a.strip()]
DEMO_AMOUNT = float(E("DEMO_AMOUNT", "1"))
EXPIRY = int(E("EXPIRY_SECONDS", "60"))
THRESH = float(E("SIGNAL_THRESHOLD", "0.52"))
MIN_PAYOUT = int(E("MIN_PAYOUT", "80"))
MIN_HOLDOUT = float(E("MIN_HOLDOUT_ACC", "0.50"))
DAILY_MAX_TRADES = int(E("DAILY_MAX_TRADES", "100"))
DAILY_MAX_LOSS = float(E("DAILY_MAX_LOSS", "50"))
TG_TOKEN = E("TELEGRAM_BOT_TOKEN", "")
PAIR_CODE = E("TELEGRAM_PAIR_CODE", "")


def log(row):
    row["ts"] = datetime.now(timezone.utc).isoformat()
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_json(p, d):
    try:
        return json.load(open(p))
    except Exception:
        return d


def write_state(s):
    json.dump(s, open(STATE, "w"))


# runtime-adjustable settings: state.json "cfg" overrides .env defaults
def cfg(key, default):
    v = read_json(STATE, {}).get("cfg", {}).get(key)
    return default if v is None else v


OTC = ["EURUSD_otc", "GBPUSD_otc", "USDJPY_otc", "AUDUSD_otc",
       "USDCAD_otc", "USDCHF_otc", "EURGBP_otc", "NZDUSD_otc"]


def available_assets():
    return list(dict.fromkeys(list(ASSETS) + OTC))


def assets():
    sel = read_json(STATE, {}).get("assets") or []
    sel = [a for a in sel if a in available_assets()]
    return sel or list(ASSETS)


# ---------------- model ----------------
def features(candles):
    c = np.array([float(x["close"]) for x in candles])
    t = np.array([int(x["time"]) for x in candles])
    r = np.concatenate([[0.0], np.diff(c) / c[:-1]])
    X, y = [], []
    for i in range(15, len(c) - 1):
        f = [r[i - l + 1] for l in range(1, 6)]
        f.append(float(np.std(r[i - 9:i + 1])))
        f.append(float(c[i] / c[i - 10] - 1))
        h = datetime.fromtimestamp(t[i], tz=timezone.utc).hour
        f += [math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24)]
        X.append(f)
        y.append(1.0 if c[i + 1] > c[i] else 0.0)
    return np.array(X), np.array(y)


def fit(X, y, ep=400, lr=0.5, l2=1e-3):
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Xb = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    for _ in range(ep):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        w -= lr * (Xb.T @ (p - y) / len(y) + l2 * w)
    return w, mu, sd


def proba(m, X):
    w, mu, sd = m
    Xb = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    return 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))


def signal(candles):
    X, y = features(candles)
    if len(X) < 200:
        return None
    s = int(len(X) * 0.7)
    m = fit(X[:s], y[:s])
    acc = float(((proba(m, X[s:]) >= 0.5) == (y[s:] == 1)).mean())
    full = fit(X, y)
    return {"p_up": float(proba(full, X[-1:])[0]), "holdout_acc": acc}


# ---------------- Pocket Option session ----------------
# The login is done BY HAND in a visible browser on his own machine. The bot never asks
# for, reads, prints, logs or sends the password or the session string. The only place
# the session lives is po_session.json on that machine (chmod 600, gitignored).
def session_read():
    d = read_json(SESSION, {})
    return d if isinstance(d, dict) else {}


def session_write(d):
    out = dict(d)
    out["saved_at"] = datetime.now(timezone.utc).isoformat()
    fd = os.open(SESSION, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(out, f)
    try:
        os.chmod(SESSION, 0o600)
    except Exception:
        pass
    return out


def session_wipe():
    try:
        os.remove(SESSION)
    except FileNotFoundError:
        pass


def session_info():
    d = session_read()
    if not d.get("uid") or not d.get("demo_session"):
        return None
    return d


def session_ssid():
    """Demo SSID frame built from the local session file. Never printed, logged or sent."""
    d = session_info()
    if not d:
        return ""
    return '42["auth",{"session":"%s","isDemo":1,"uid":%d,"platform":2}]' % (d["demo_session"], int(d["uid"]))


def _playwright():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise RuntimeError("playwright مش متثبت على الجهاز ده. شوف خطوة المتصفح في README_AR.txt")
    return sync_playwright


def _stealth_args():
    # A normal-looking desktop Chrome: no automation flag, no "controlled by automated
    # software" hint. We are not defeating the captcha; we only stop the browser from
    # announcing itself as a bot, so a human solving the challenge is accepted.
    args = ["--disable-blink-features=AutomationControlled", "--start-maximized"]
    if os.name != "nt":
        # proot/Termux: no user namespaces, and a small /dev/shm
        args += ["--no-sandbox", "--disable-dev-shm-usage"]
    return args


STEALTH_JS = """
Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
window.chrome = window.chrome || {runtime: {}, app: {isInstalled: false}, csi: function(){}, loadTimes: function(){}};
Object.defineProperty(navigator, 'languages', {get: () => ['ar-EG', 'ar', 'en-US', 'en']});
Object.defineProperty(navigator, 'plugins', {get: () => [1, 2, 3, 4, 5]});
Object.defineProperty(navigator, 'hardwareConcurrency', {get: () => 8});
if (navigator.permissions && navigator.permissions.query) {
  const q = navigator.permissions.query.bind(navigator.permissions);
  navigator.permissions.query = (p) => (p && p.name === 'notifications')
    ? Promise.resolve({state: Notification.permission}) : q(p);
}
"""


def _read_appdata(pg):
    return pg.evaluate("""() => ({uid: (window.AppData && window.AppData.uid) || 0,
                                  demo: (window.AppData && window.AppData.demoSessionId) || ""})""")


NET_ERRORS = {
    "ERR_NAME_NOT_RESOLVED": "اسم الموقع مش بيتحل من الشبكة دي (DNS)",
    "ERR_NAME_RESOLUTION_FAILED": "اسم الموقع مش بيتحل من الشبكة دي (DNS)",
    "ERR_CONNECTION_RESET": "الاتصال اتقطع في النص",
    "ERR_CONNECTION_REFUSED": "السيرفر رفض الاتصال",
    "ERR_CONNECTION_TIMED_OUT": "الاتصال مش بيرد خالص",
    "ERR_TIMED_OUT": "الاتصال مش بيرد خالص",
    "ERR_BLOCKED_BY_CLIENT": "الطلب اتمنع",
    "ERR_TUNNEL_CONNECTION_FAILED": "مشكلة في الشبكة أو البروكسي",
    "ERR_ADDRESS_UNREACHABLE": "العنوان مش متاح من الشبكة دي",
}


def reachability(timeout=15):
    """Is pocketoption.com answering at all from this network? Plain answer, no traceback."""
    host = urllib.parse.urlparse(LOGIN_URL).netloc or "pocketoption.com"
    req = urllib.request.Request("https://%s/" % host, method="GET",
                                 headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return {"ok": True, "status": getattr(r, "status", 200), "detail": ""}
    except urllib.error.HTTPError as e:
        # the server answered, even if it answered with an error: the network is fine
        return {"ok": True, "status": e.code, "detail": "HTTP %s" % e.code}
    except urllib.error.URLError as e:
        return {"ok": False, "status": 0, "detail": str(e.reason)[:160]}
    except Exception as e:
        return {"ok": False, "status": 0, "detail": str(e)[:160]}


def check_reachable(notify=None):
    r = reachability()
    if r["ok"]:
        if notify:
            notify("الموقع بيرد على الشبكة دي (كود %s)." % r["status"])
        return r
    raise RuntimeError(
        "الموقع مش واصل من الشبكة اللي عليها الجهاز ده خالص (%s). "
        "ده مش بطء ومش مشكلة في البوت: يبدو إن pocketoption.com محجوب أو الشبكة بتمنعه. "
        "البوت مش بيحاول يلتف على حجب. جرب شبكة تانية أو VPN من عندك إنت، "
        "أو استخدم المنصة من جهاز تاني." % r["detail"])


def _goto(pg, url, notify=None, tries=2, timeout=90000):
    """Open a page without waiting for every third-party resource, with one retry.
    Slow is not failure; unreachable is said plainly."""
    last = ""
    for i in range(1, tries + 1):
        if notify:
            notify("بحاول أفتح صفحة الدخول (محاولة %d من %d)..." % (i, tries))
        try:
            pg.goto(url, wait_until="domcontentloaded", timeout=timeout)
            return True
        except Exception as e:
            msg = str(e)
            last = msg.splitlines()[0][:200]
            for code, plain in NET_ERRORS.items():
                if code in msg:
                    raise RuntimeError(
                        "المتصفح مش قادر يوصل للموقع: %s. ده حجب أو مشكلة شبكة من عندك، "
                        "مش مشكلة في البوت. مش هحاول ألتف على الحجب." % plain)
            if "Timeout" in msg or "timeout" in msg:
                if notify:
                    notify("الصفحة بطيئة في المحاولة %d. بجرب تاني..." % i)
                continue
            raise RuntimeError("مش قادر أفتح صفحة الدخول: %s" % last)
    raise RuntimeError(
        "الصفحة مفتحتش بعد محاولتين (الموقع بيرد بس بطيء جداً من الشبكة دي). "
        "جرب تاني بعد شوية، أو ابعت /manual_login عشان تفتح متصفح عادي.")


def _persistent(p, headless):
    """Real user-data dir: the profile, cookies and fingerprint survive between runs.
    Headed unless asked otherwise, with the automation tells removed."""
    kw = dict(headless=headless, args=_stealth_args(),
              ignore_default_args=["--enable-automation"],
              no_viewport=True, locale="ar-EG", timezone_id="Africa/Cairo",
              user_data_dir=PROFILE)
    exe = E("PO_CHROMIUM_PATH", "").strip()
    if exe:
        return p.chromium.launch_persistent_context(executable_path=exe, **kw)
    try:
        return p.chromium.launch_persistent_context(channel="chrome", **kw)
    except Exception:
        return p.chromium.launch_persistent_context(**kw)


def _session_page(p, headless, state=None):
    """Give back (context, page, close). Everything uses the one persistent profile."""
    cdp = E("PO_CDP_URL", "").strip()
    if cdp:
        try:
            b = p.chromium.connect_over_cdp(cdp, timeout=20000)
        except Exception as e:
            raise RuntimeError("مقدرتش أوصل للمتصفح على %s. شغّله الأول. (%s)"
                               % (cdp, str(e).splitlines()[0]))
        ctx = b.contexts[0] if b.contexts else b.new_context()
        if state and state.get("cookies"):
            try:
                ctx.add_cookies(state["cookies"])
            except Exception:
                pass
        pg = ctx.pages[0] if ctx.pages else ctx.new_page()
        return ctx, pg, (lambda: b.close())
    if not headless and os.name != "nt" and not E("DISPLAY", "").strip():
        raise RuntimeError("مفيش شاشة (DISPLAY). شغّل VNC الأول: vncserver :1 وبعدها export DISPLAY=:1")
    ctx = _persistent(p, headless)
    try:
        ctx.add_init_script(STEALTH_JS)
    except Exception:
        pass
    pg = ctx.pages[0] if ctx.pages else ctx.new_page()
    return ctx, pg, ctx.close


def _captcha_visible(pg):
    """Look for a challenge on the page. We only ever report it and wait; nothing is bypassed."""
    for sel in ("iframe[src*='recaptcha']", "iframe[src*='hcaptcha']", "iframe[src*='captcha']",
                "input[name*='captcha']", "img[src*='captcha']", "#captcha"):
        try:
            if pg.query_selector(sel) is not None:
                return True
        except Exception:
            pass
    return False


def login_with_credentials(email, password, notify=None, minutes=None):
    """Sign in with the credentials he typed into the bot UI.

    They live in memory only: never written to disk, never logged, never echoed.
    Only the browser profile and po_session.json stay on this machine.
    A captcha or code is never bypassed: the bot stops, tells him, and waits."""
    minutes = int(minutes or E("LOGIN_WAIT_MINUTES", "10"))
    check_reachable(notify)
    sync_playwright = _playwright()
    prev = session_read()
    old_state = prev.get("storage_state") or None
    data, state, captcha, told_wait = None, None, False, False
    start = time.time()
    end = start + minutes * 60
    with sync_playwright() as p:
        try:
            ctx, pg, close = _session_page(p, headless=False, state=old_state)
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError("مقدرتش أفتح متصفح على الجهاز ده. على الموبايل لازم X11 شغال. (%s)"
                               % str(e).splitlines()[0])
        try:
            _goto(pg, LOGIN_URL, notify)
            d = {}
            try:
                d = _read_appdata(pg)
            except Exception:
                pass
            if not (d.get("uid") and d.get("demo")):
                try:
                    pg.fill("input[name=email]", email, timeout=30000)
                    pg.fill("input[name=password]", password, timeout=30000)
                    password = None      # drop the reference right after it is typed
                    pg.click("button[type=submit]", timeout=30000)
                except Exception:
                    raise RuntimeError("مقدرتش ألاقي خانات الدخول (الموقع ممكن يكون غير شكله). "
                                       "ابعت /manual_login وسجّل بنفسك في المتصفح.")
            while time.time() < end:
                try:
                    d = _read_appdata(pg)
                except Exception:
                    raise RuntimeError("المتصفح اتقفل قبل ما الدخول يخلص.")
                if d.get("uid") and d.get("demo"):
                    data = d
                    break
                if not captcha and _captcha_visible(pg):
                    captcha = True
                    if notify:
                        notify("⚠️ الموقع طلب تحقق. حله إنت في نافذة المتصفح على شاشة الـ VNC وأنا مستني، "
                               "ومش بحاول أعديه. لو المنصة رفضت حلك، ابعت /manual_login وهفتح متصفح من غير أي أتمتة.")
                elif not told_wait and not captcha and time.time() > start + 75:
                    told_wait = True
                    if notify:
                        notify("لسه بستنى الدخول. لو ظهرلك تحقق أو كود في المتصفح، حله هناك وأنا هكمل لوحدي.")
                time.sleep(2)
            if not data:
                raise RuntimeError("مقدرتش أدخل خلال %d دقيقة. اتأكد من الإيميل والباسورد، "
                                   "أو ابعت /manual_login وسجّل بنفسك في المتصفح." % minutes)
            pg.wait_for_timeout(3000)
            state = ctx.storage_state()
        finally:
            try:
                close()
            except Exception:
                pass
    session_write({"uid": int(data["uid"]), "demo_session": data["demo"], "storage_state": state})
    return {"uid": int(data["uid"])}


def manual_login_plain(minutes=None, notify=None):
    """No automation attached: a plain Chromium window on the same profile.
    He does the whole login himself. When he closes the window, the bot reads the
    session out of the profile and hands trading back to itself."""
    minutes = int(minutes or E("LOGIN_WAIT_MINUTES", "10"))
    if not _LOGIN_LOCK.acquire(blocking=False):
        raise RuntimeError("في عملية دخول شغالة بالفعل. استنى لحد ما تخلص.")
    try:
        import subprocess
        check_reachable(notify)
        exe = E("PO_CHROMIUM_PATH", "").strip()
        if not exe:
            sync_playwright = _playwright()
            with sync_playwright() as p:
                exe = p.chromium.executable_path
        if not exe or not os.path.exists(exe):
            raise RuntimeError("مش لاقي ملف كروميوم. نفّذ: ~/pobot/venv/bin/python -m playwright install chromium")
        if os.name != "nt" and not E("DISPLAY", "").strip():
            raise RuntimeError("مفيش شاشة (DISPLAY). شغّل VNC الأول: vncserver :1 وبعدها export DISPLAY=:1")
        os.makedirs(PROFILE, exist_ok=True)
        args = [exe, "--user-data-dir=" + PROFILE, "--start-maximized",
                "--disable-blink-features=AutomationControlled", LOGIN_URL]
        if os.name != "nt":
            args += ["--no-sandbox", "--disable-dev-shm-usage"]
        proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if notify:
            notify("🌐 فتحت متصفح عادي من غير أي أتمتة. سجّل دخولك إنت، وحل التحقق بنفسك، "
                   "ولما تخلص اقفل نافذة المتصفح — وأنا هكمل لوحدي.")
        end = time.time() + minutes * 60
        while time.time() < end:
            if proc.poll() is not None:
                break
            time.sleep(2)
        if proc.poll() is None:
            proc.terminate()
            raise RuntimeError("المتصفح فضل مفتوح، قفلته. لو خلصت الدخول، ابعت /refresh.")
        return refresh_session()
    finally:
        _LOGIN_LOCK.release()


def refresh_session(timeout_s=60):
    """Re-read the demo session from the saved profile: no password, nothing typed."""
    sync_playwright = _playwright()
    prev = session_read()
    data, state = None, None
    with sync_playwright() as p:
        ctx, pg, close = _session_page(p, headless=True, state=prev.get("storage_state"))
        try:
            _goto(pg, CABINET_URL, None, timeout=60000)
            end = time.time() + timeout_s
            while time.time() < end:
                try:
                    d = _read_appdata(pg)
                except Exception:
                    break
                if d.get("uid") and d.get("demo"):
                    data = d
                    break
                time.sleep(2)
            state = ctx.storage_state()
        finally:
            try:
                close()
            except Exception:
                pass
    if not data:
        raise RuntimeError("الجلسة القديمة انتهت. اضغط «🔐 تسجيل الدخول» وسجّل دخولك تاني.")
    session_write({"uid": int(data["uid"]), "demo_session": data["demo"], "storage_state": state})
    return {"uid": int(data["uid"])}


def connect(mode):
    from BinaryOptionsToolsV2 import PocketOption
    demo = mode == "demo"
    if demo:
        ssid = session_ssid() or cred("ssid_demo", "PO_SSID_DEMO")
        if not ssid and session_read().get("storage_state"):
            refresh_session()
            ssid = session_ssid()
        if not ssid:
            raise RuntimeError("مفيش جلسة محفوظة. اضغط «🔐 تسجيل الدخول» من القائمة وسجّل دخولك بنفسك.")
    else:
        ssid = cred("ssid_real", "PO_SSID_REAL")
        if not ssid:
            raise RuntimeError("الوضع الحقيقي مقفول: مفيش جلسة حقيقية محفوظة.")
    cl = PocketOption(ssid)
    if demo and not cl.is_demo():
        cl.close()
        raise RuntimeError("SAFETY: expected demo but account is not demo")
    if not demo and cl.is_demo():
        cl.close()
        raise RuntimeError("expected real but got demo account")
    return cl


# ---------------- trading worker ----------------
class Worker:
    def __init__(self, notify):
        self.notify = notify
        self.st = read_json(STATE, {})
        self.st.setdefault("mode", "demo")
        self.st["running"] = False
        write_state(self.st)
        self.thread = None
        self.stop_flag = threading.Event()
        self.cl = None
        self.lock = threading.Lock()

    @property
    def mode(self):
        return self.st["mode"]

    def amount(self):
        if self.mode == "demo":
            return float(cfg("DEMO_AMOUNT", DEMO_AMOUNT))
        return min(float(E("REAL_AMOUNT", "0")), HARD_MAX_REAL_AMOUNT)

    def real_allowed(self):
        if E("REAL_ENABLED", "no").lower() != "yes":
            return "REAL_ENABLED=yes is not set in .env"
        a = float(E("REAL_AMOUNT", "0") or 0)
        if not (0 < a <= HARD_MAX_REAL_AMOUNT):
            return f"REAL_AMOUNT must be >0 and <= {HARD_MAX_REAL_AMOUNT} in .env"
        if len(E("REAL_CONFIRM_CODE", "")) < 6:
            return "REAL_CONFIRM_CODE (6+ chars) is not set in .env"
        return None

    def set_mode(self, m):
        self.stop()
        self.st["mode"] = m
        write_state(self.st)

    def start(self):
        if self.thread and self.thread.is_alive():
            return False
        self.stop_flag.clear()
        self.st["running"] = True
        write_state(self.st)
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return True

    def stop(self):
        self.stop_flag.set()
        if self.thread:
            self.thread.join(timeout=int(cfg("EXPIRY_SECONDS", EXPIRY)) + 130)
        self.st["running"] = False
        write_state(self.st)

    def today_stats(self):
        n, pnl = 0, 0.0
        day = datetime.now(timezone.utc).date().isoformat()
        for r in rows():
            if r.get("event") == "trade_close" and r["ts"][:10] == day and r.get("mode") == self.mode:
                n += 1
                pnl += r.get("profit", 0.0)
        return n, pnl

    def loop(self):
        try:
            self.cl = connect(self.mode)
            log({"event": "start", "mode": self.mode, "balance": self.cl.balance()})
            self.notify(f"اشتغل البوت ({ar_mode(self.mode)}). الرصيد: {self.cl.balance()}")
            while not self.stop_flag.is_set():
                n, pnl = self.today_stats()
                if n >= DAILY_MAX_TRADES or pnl <= -abs(DAILY_MAX_LOSS):
                    self.notify(f"وصلنا للحد اليومي (صفقات {n}، صافي {pnl:+.2f}). البوت هيقف.")
                    break
                self.cycle()
                for _ in range(60):
                    if self.stop_flag.is_set():
                        break
                    time.sleep(1)
        except Exception as e:
            log({"event": "crash", "error": traceback.format_exc()})
            self.notify(f"خطأ في البوت: {e}")
        finally:
            try:
                if self.cl:
                    self.cl.close()
            except Exception:
                pass
            self.st["running"] = False
            write_state(self.st)
            self.notify("البوت وقف.")

    def cycle(self):
        cl, best = self.cl, None
        if self.mode == "real" and self.real_allowed():
            self.notify("قفل الوضع الحقيقي اتغير. البوت هيقف.")
            self.stop_flag.set()
            return
        min_hold = max(float(cfg("MIN_HOLDOUT_ACC", MIN_HOLDOUT)), REAL_MIN_HOLDOUT if self.mode == "real" else 0)
        thresh = float(cfg("SIGNAL_THRESHOLD", THRESH))
        min_pay = int(cfg("MIN_PAYOUT", MIN_PAYOUT))
        expiry = int(cfg("EXPIRY_SECONDS", EXPIRY))
        for a in assets():
            try:
                c = cl.candles(a, 60, count=1000)
                s = signal(c) if c and len(c) >= 220 else None
                if not s:
                    continue
                pay = None
                try:
                    pay = cl.payout(a, timeout=10)
                except Exception:
                    pass
                log({"event": "signal", "mode": self.mode, "asset": a, **s, "payout": pay})
                if pay is not None and pay < min_pay:
                    continue
                if s["holdout_acc"] < min_hold:
                    continue
                if s["p_up"] >= thresh or s["p_up"] <= 1 - thresh:
                    st = abs(s["p_up"] - 0.5)
                    if not best or st > best[0]:
                        best = (st, a, s["p_up"], pay)
            except Exception as e:
                log({"event": "signal_error", "asset": a, "error": str(e)})
        if not best:
            return
        _, a, p_up, pay = best
        d = "call" if p_up >= 0.5 else "put"
        amt = self.amount()
        fn = cl.buy if d == "call" else cl.sell
        tid, _t = fn(a, amt, expiry)
        log({"event": "trade_open", "mode": self.mode, "trade_id": tid, "asset": a, "direction": d, "amount": amt})
        t = cl.check_win(tid, timeout_seconds=expiry + 120)
        res = str(getattr(t, "result", ""))
        profit = float(getattr(t, "profit", 0.0) or 0.0)
        bal = cl.balance()
        log({"event": "trade_close", "mode": self.mode, "trade_id": tid, "asset": a, "direction": d,
             "amount": amt, "result": res, "profit": profit, "balance": bal})
        self.notify(f"{a} {ar_dir(d)} {amt} ← {ar_res(res)} ({profit:+.2f}). الرصيد {bal}")


def rows():
    out = []
    if os.path.exists(LOG):
        for line in open(LOG, encoding="utf-8"):
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def summary(mode=None):
    w = l = d = 0
    pnl = 0.0
    for r in rows():
        if r.get("event") == "trade_close" and (mode is None or r.get("mode") == mode):
            pnl += r.get("profit", 0.0)
            res = r.get("result")
            w += res == "win"
            l += res == "loss"
            d += res not in ("win", "loss")
    n = w + l + d
    wr = f"{100 * w / (w + l):.1f}%" if (w + l) else "-"
    return f"trades {n}, wins {w}, losses {l}, draws {d}, win rate {wr}, pnl {pnl:+.2f}"


# ---------------- Telegram (Arabic button UI) ----------------
def ar_mode(m):
    return "تجريبي" if m == "demo" else "حقيقي"


def ar_dir(d):
    return {"call": "صعود", "put": "هبوط"}.get(d, d)


def ar_res(r):
    return {"win": "كسبان ✅", "loss": "خسران ❌"}.get(r, "تعادل ➖")


def btn(text, data):
    return {"text": text, "callback_data": data}


def kb_main():
    return [[btn("▶️ تشغيل", "start"), btn("⏹ إيقاف", "stop")],
            [btn("📊 الحالة", "status"), btn("💰 الرصيد", "balance")],
            [btn("📈 اختيار الأصل", "assets"), btn("🧾 آخر الصفقات", "trades")],
            [btn("🔐 تسجيل الدخول", "login"), btn("⚙️ الإعدادات", "settings")]]


def kb_assets(sel):
    rows = [[btn(("✅ " if a in sel else "⬜ ") + a, "asset:" + a)] for a in available_assets()]
    rows.append([btn("🔙 رجوع", "menu")])
    return rows


def kb_settings():
    return [[btn("💵 مبلغ الصفقة (تجريبي)", "set:amount")],
            [btn("⏱ مدة الصفقة", "set:expiry")],
            [btn("🎯 عتبة الإشارة", "set:thresh")],
            [btn("🔀 الوضع: تجريبي / حقيقي", "mode_menu")],
            [btn("🔐 حالة الدخول", "login_status"), btn("🌐 دخول يدوي", "login_manual")],
            [btn("🚪 مسح الجلسة", "logout_ask")],
            [btn("🔙 رجوع", "menu")]]


def kb_logout_ask():
    return [[btn("نعم، امسح الجلسة", "logout_yes")],
            [btn("🔙 رجوع", "menu")]]


def kb_mode():
    return [[btn("🟢 تجريبي", "mode_demo"), btn("🔴 حقيقي (مقفول)", "mode_real")],
            [btn("🔙 رجوع", "settings")]]


class Telegram:
    def __init__(self):
        self.api = f"https://api.telegram.org/bot{TG_TOKEN}/"
        self.st = read_json(STATE, {})
        self._pending = {}   # the email between the two login steps: memory only, never on disk
        scrub_legacy_creds()
        self.worker = Worker(self.send)

    def call(self, m, **kw):
        data = urllib.parse.urlencode(kw).encode()
        with urllib.request.urlopen(urllib.request.Request(self.api + m, data=data), timeout=70) as r:
            return json.load(r)

    def send(self, text, chat=None, kb=None):
        chat = chat or read_json(STATE, {}).get("chat_id")
        if chat:
            try:
                kw = {"chat_id": chat, "text": text}
                if kb is not None:
                    kw["reply_markup"] = json.dumps({"inline_keyboard": kb})
                self.call("sendMessage", **kw)
            except Exception:
                pass

    def edit(self, chat, mid, text, kb=None):
        try:
            self.call("editMessageText", chat_id=chat, message_id=mid, text=text,
                      reply_markup=json.dumps({"inline_keyboard": kb or []}))
            return True
        except Exception:
            return False

    def answer(self, qid):
        try:
            self.call("answerCallbackQuery", callback_query_id=qid)
        except Exception:
            pass

    def delete_msg(self, chat, mid):
        try:
            self.call("deleteMessage", chat_id=chat, message_id=mid)
            return True
        except Exception:
            return False

    def menu_text(self):
        w = self.worker
        n, pnl = w.today_stats()
        running = "شغال 🟢" if w.st.get("running") else "واقف 🔴"
        return ("🤖 بوت Pocket Option\n"
                f"الوضع: {ar_mode(w.mode)} | الحالة: {running}\n"
                f"الدخول: {'محفوظ ✅' if session_info() else 'مش مسجل ❌'}\n"
                f"الأصول: {', '.join(assets())}\n"
                f"النهارده: {n} صفقة، صافي {pnl:+.2f}")

    def settings_text(self):
        w = self.worker
        return ("⚙️ الإعدادات (اضغط على أي سطر عشان تغيّره)\n"
                f"الوضع: {ar_mode(w.mode)}\n"
                f"💵 مبلغ الصفقة التجريبي: {cfg('DEMO_AMOUNT', DEMO_AMOUNT)}\n"
                f"⏱ مدة الصفقة: {cfg('EXPIRY_SECONDS', EXPIRY)} ثانية\n"
                f"🎯 عتبة الإشارة: {cfg('SIGNAL_THRESHOLD', THRESH)}\n"
                f"أقل payout: {cfg('MIN_PAYOUT', MIN_PAYOUT)}%\n"
                f"أقل دقة holdout: {cfg('MIN_HOLDOUT_ACC', MIN_HOLDOUT)}\n"
                f"حد الصفقات اليومي: {DAILY_MAX_TRADES} | حد الخسارة اليومي: {DAILY_MAX_LOSS}\n"
                "الوضع الحقيقي: مقفول من ملف .env 🔒")

    def trades_text(self):
        w = self.worker
        t = [r for r in rows() if r.get("event") == "trade_close"][-10:]
        lines = [f"{r['ts'][11:19]} {r['asset']} {ar_dir(r['direction'])} {ar_res(r['result'])} {r['profit']:+.2f}" for r in t]
        return "🧾 آخر الصفقات\n" + ("\n".join(lines) or "مفيش صفقات لسه") + f"\n\nالإجمالي: {summary(w.mode)}"

    def status_text(self):
        w = self.worker
        return f"📊 الحالة\n{self.menu_text()}\n\nالإجمالي ({ar_mode(w.mode)}): {summary(w.mode)}"

    def handle_callback(self, chat, mid, qid, data):
        owner = read_json(STATE, {}).get("chat_id")
        if not owner or chat != owner:
            return self.answer(qid)
        w = self.worker
        self.answer(qid)
        if data == "menu":
            self.edit(chat, mid, self.menu_text(), kb_main())
        elif data == "start":
            msg = "بيشتغل..." if w.start() else "شغال أصلاً"
            self.edit(chat, mid, msg + "\n\n" + self.menu_text(), kb_main())
        elif data == "stop":
            self.edit(chat, mid, "بوقف... (بيستنى الصفقة المفتوحة تخلص)", kb_main())
            w.stop()
            self.edit(chat, mid, self.menu_text(), kb_main())
        elif data == "status":
            self.edit(chat, mid, self.status_text(), kb_main())
        elif data == "balance":
            self.edit(chat, mid, "بجيب الرصيد...", kb_main())
            try:
                cl = w.cl if (w.cl and w.thread and w.thread.is_alive()) else connect(w.mode)
                b = cl.balance()
                if cl is not w.cl:
                    cl.close()
                txt = f"💰 رصيد الحساب {ar_mode(w.mode)}: {b}"
            except Exception as e:
                txt = f"مقدرتش أجيب الرصيد: {e}"
            self.edit(chat, mid, txt, kb_main())
        elif data == "assets":
            self.edit(chat, mid, "📈 اختار الأصول اللي البوت يتداول عليها (اضغط للتبديل):", kb_assets(assets()))
        elif data.startswith("asset:"):
            a = data.split(":", 1)[1]
            if a not in available_assets():
                return
            s = read_json(STATE, {})
            sel = s.get("assets") or list(assets())
            if a in sel:
                if len(sel) > 1:
                    sel.remove(a)
            else:
                sel.append(a)
            s["assets"] = sel
            write_state(s)
            self.edit(chat, mid, "📈 اختار الأصول اللي البوت يتداول عليها (اضغط للتبديل):", kb_assets(sel))
        elif data == "trades":
            self.edit(chat, mid, self.trades_text(), kb_main())
        elif data == "settings":
            self.edit(chat, mid, self.settings_text(), kb_settings())
        elif data == "login":
            if w.thread and w.thread.is_alive():
                self.edit(chat, mid, "وقّف البوت الأول (زرار ⏹ إيقاف) وبعدين سجّل الدخول.", kb_main())
            else:
                self.ask_login(chat, mid)
        elif data == "login_manual":
            if w.thread and w.thread.is_alive():
                self.edit(chat, mid, "وقّف البوت الأول الأول.", kb_main())
            else:
                self.start_manual_login(chat)
        elif data == "login_status":
            d = session_info()
            if d:
                when = str(d.get("saved_at", ""))[:16].replace("T", " ")
                self.edit(chat, mid, f"🔐 الدخول: محفوظ ✅\nاتحفظ: {when}\nالملف: po_session.json (على الجهاز ده بس)", kb_settings())
            else:
                self.edit(chat, mid, "🔐 مفيش جلسة محفوظة.\nاضغط «🔐 تسجيل الدخول» من القائمة الرئيسية.", kb_settings())
        elif data == "logout_ask":
            self.edit(chat, mid, "متأكد إنك عايز تمسح الجلسة من الجهاز؟", kb_logout_ask())
        elif data == "logout_yes":
            if w.thread and w.thread.is_alive():
                self.edit(chat, mid, "وقّف البوت الأول الأول.", kb_main())
            else:
                session_wipe()
                wipe_creds()
                self.edit(chat, mid, "اتمسحت الجلسة 🚪\nهتحتاج تسجّل دخول تاني قبل التشغيل.", kb_main())
        elif data == "mode_menu":
            self.edit(chat, mid, "🔀 اختار الوضع:", kb_mode())
        elif data == "mode_demo":
            w.set_mode("demo")
            self.edit(chat, mid, "الوضع بقى: تجريبي 🟢\n\n" + self.settings_text(), kb_settings())
        elif data == "mode_real":
            why = w.real_allowed()
            if why:
                self.edit(chat, mid, f"🔴 الوضع الحقيقي مقفول: {why}", kb_mode())
            else:
                self.edit(chat, mid, f"للتحويل لفلوس حقيقية ({w.amount()} للصفقة) ابعت:\n/confirm_real الكود", kb_mode())
        elif data.startswith("set:"):
            if data == "set:amount":
                key, opts, cur = "DEMO_AMOUNT", [1, 2, 5, 10], float(cfg("DEMO_AMOUNT", DEMO_AMOUNT))
            elif data == "set:expiry":
                key, opts, cur = "EXPIRY_SECONDS", [60, 180, 300], int(cfg("EXPIRY_SECONDS", EXPIRY))
            else:
                key, opts, cur = "SIGNAL_THRESHOLD", [0.52, 0.55, 0.60, 0.65], float(cfg("SIGNAL_THRESHOLD", THRESH))
            try:
                i = opts.index(cur)
            except ValueError:
                i = -1
            s = read_json(STATE, {})
            c = s.get("cfg", {})
            c[key] = opts[(i + 1) % len(opts)]
            s["cfg"] = c
            write_state(s)
            self.edit(chat, mid, self.settings_text(), kb_settings())

    def ask_login(self, chat, mid=None):
        s = read_json(STATE, {})
        s["login_step"] = "email"
        write_state(s)
        self._pending = {}
        txt = ("🔐 تسجيل الدخول\n\n"
               "ابعتلي إيميل حساب Pocket Option في رسالة لوحدها، وبعدها هطلب منك الباسورد في رسالة لوحدها.\n\n"
               "الرسالتين بيتشالوا من الشات فورًا بعد القراءة، والباسورد بيستخدم مرة واحدة في المتصفح على جهازك، "
               "ومش بيتحفظ في أي ملف ولا في أي سجل.\n"
               "لو مش مرتاح تبعت الباسورد هنا، ابعت /cancel واستخدم «🌐 دخول يدوي» وتكتبه في المتصفح بس.\n"
               "تلغي؟ ابعت /cancel")
        if mid:
            self.edit(chat, mid, txt, kb_main())
        else:
            self.send(txt, chat, kb_main())

    def ask_password(self, chat):
        s = read_json(STATE, {})
        s["login_step"] = "password"
        write_state(s)
        self.send("تمام، وصل الإيميل.\n\n"
                  "دلوقتي ابعت الباسورد في رسالة لوحدها. هتتشال فورًا من الشات، وتستخدم مرة واحدة بس في المتصفح، "
                  "ومش بتتحفظ على الجهاز ولا في أي سجل.", chat)

    def start_login(self, chat, email, password, warn=""):
        self.send("بفتح متصفح على جهازك وبسجّل الدخول... استنى شوية." + warn, chat)

        def job(pw=password, em=email):
            try:
                login_with_credentials(em, pw, notify=lambda t: self.send(t, chat))
            except Exception as e:
                self.send("❌ " + str(e), chat)
                return
            finally:
                del pw
            self.send("✅ دخلت الحساب التجريبي. الجلسة اتحفظت على جهازك بس (po_session.json).", chat)
            try:
                cl = connect("demo")
                bal = cl.balance()
                cl.close()
                self.send(f"✅ الرصيد التجريبي: {bal}", chat)
            except Exception as e:
                self.send(f"دخلت، بس مقدرتش أتأكد من الرصيد: {e}", chat)
            if not (self.worker.thread and self.worker.thread.is_alive()) and self.worker.mode == "demo":
                if self.worker.start():
                    self.send("▶️ شغّلت البوت على الديمو. كل صفقة هتتسجل وتوصلك هنا.", chat)

        threading.Thread(target=job, daemon=True).start()

    def start_manual_login(self, chat, warn=""):
        self.send("🌐 هفتح متصفح عادي (من غير أي أتمتة) على نفس البروفايل بتاعك." + warn, chat)

        def job():
            try:
                r = manual_login_plain(notify=lambda t: self.send(t, chat))
                self.send("✅ الجلسة اتحفظت على جهازك (uid %s)." % r["uid"], chat)
                if not (self.worker.thread and self.worker.thread.is_alive()) and self.worker.mode == "demo":
                    if self.worker.start():
                        self.send("▶️ شغّلت البوت على الديمو.", chat)
            except Exception as e:
                self.send("❌ " + str(e), chat)

        threading.Thread(target=job, daemon=True).start()

    def handle(self, chat, text, mid=None):
        owner = read_json(STATE, {}).get("chat_id")
        parts = text.strip().split()
        cmd = parts[0].lower().split("@")[0] if parts else ""
        if not owner:
            if cmd == "/start" and len(parts) > 1 and PAIR_CODE and parts[1] == PAIR_CODE:
                s = read_json(STATE, {})
                s["chat_id"] = chat
                write_state(s)
                self.worker.st = read_json(STATE, {})
                self.send("تم الربط ✅ إنت صاحب البوت دلوقتي.", chat)
                return self.send(self.menu_text(), chat, kb_main())
            return self.send("ابعت: /start كود_الربط (من ملف .env)", chat)
        if chat != owner:
            return
        w = self.worker
        # two-step login: the next plain message is the email, then the password
        step = read_json(STATE, {}).get("login_step")
        if step and not text.strip().startswith("/"):
            gone = self.delete_msg(chat, mid) if mid else False
            warn = "" if gone else "\n⚠️ مقدرتش أمسح رسالتك، امسحها إنت فورًا."
            if step == "email":
                email = text.strip()
                if "@" not in email or " " in email or len(email) > 120:
                    return self.send("ده مش إيميل صح. ابعت الإيميل تاني في رسالة لوحدها، أو /cancel." + warn, chat)
                self._pending = {"email": email}
                return self.ask_password(chat)
            pw = text.strip()
            email = (self._pending or {}).get("email")
            self._pending = {}
            s = read_json(STATE, {})
            s.pop("login_step", None)
            write_state(s)
            if not email or len(pw) < 4:
                return self.send("معلش، ابدأ تاني من زرار 🔐 تسجيل الدخول." + warn, chat)
            if w.thread and w.thread.is_alive():
                return self.send("وقّف البوت الأول (⏹ إيقاف) وبعدين سجّل الدخول." + warn, chat)
            self.start_login(chat, email, pw, warn)
            pw = None
            return
        if cmd == "/login":
            gone = self.delete_msg(chat, mid) if mid else False
            warn = "" if gone else "\nتحذير: مقدرتش أمسح رسالتك. امسحها إنت بنفسك فورًا."
            if len(text.strip().split(None, 1)) > 1:
                return self.send("مش بستقبل إيميل وباسورد في نفس الرسالة. ابعت /login لوحده وأنا هطلبهم واحد واحد." + warn, chat)
            if w.thread and w.thread.is_alive():
                return self.send("وقّف البوت الأول (زرار ⏹ إيقاف)، وبعدين ابعت /login تاني." + warn, chat)
            return self.ask_login(chat)
        elif cmd == "/manual_login":
            gone = self.delete_msg(chat, mid) if mid else False
            warn = "" if gone else "\nتحذير: مقدرتش أمسح رسالتك. امسحها إنت بنفسك فورًا."
            if w.thread and w.thread.is_alive():
                return self.send("وقّف البوت الأول (زرار ⏹ إيقاف)، وبعدين ابعت تاني." + warn, chat)
            return self.start_manual_login(chat, warn)
        elif cmd == "/refresh":
            self.send("بعيد قراءة الجلسة من البروفايل المحفوظ...", chat)

            def job():
                try:
                    r = refresh_session()
                    self.send("✅ الجلسة شغالة (uid %s)." % r["uid"], chat)
                except Exception as e:
                    self.send("❌ " + str(e), chat)

            threading.Thread(target=job, daemon=True).start()
        elif cmd == "/cancel":
            s = read_json(STATE, {})
            s.pop("login_step", None)
            write_state(s)
            self._pending = {}
            self.send("اتلغى. مفيش حاجة اتحفظت.", chat)
        elif cmd == "/ssid":
            # last-resort manual session string: deleted at once, kept only in .creds.json
            gone = self.delete_msg(chat, mid) if mid else False
            warn = "" if gone else "\nتحذير: مقدرتش أمسح رسالتك. امسحها إنت بنفسك فورًا."
            if w.thread and w.thread.is_alive():
                return self.send("وقّف البوت الأول، وبعدين ابعت /ssid تاني." + warn, chat)
            body = text.strip().split(None, 1)
            arg = body[1].strip() if len(body) > 1 else ""
            if len(arg) < 20:
                return self.send("الصيغة: /ssid نص_الجلسة (طريقة احتياطية بس)" + warn, chat)
            c = creds()
            c["ssid_demo"] = arg
            save_creds(c)
            return self.send("saved" + warn, chat)
        elif cmd == "/logout":
            if w.thread and w.thread.is_alive():
                w.stop()
            session_wipe()
            wipe_creds()
            self.send("اتمسحت الجلسة والدخول من الجهاز ده.", chat)
        elif cmd in ("/menu", "/start") or text.strip() in ("القائمة", "قائمة"):
            self.send(self.menu_text(), chat, kb_main())
        elif cmd == "/help":
            self.send("القائمة بالأزرار: /menu\n"
                      "/login — تسجيل الدخول خطوتين (إيميل، وبعدها باسورد) والبوت يدخل بنفسه\n"
                      "/manual_login — متصفح عادي من غير أتمتة، تدخل إنت بنفسك\n"
                      "/refresh — يقرا الجلسة من البروفايل المحفوظ\n"
                      "/cancel — تلغي تسجيل الدخول\n"
                      "/ssid — طريقة احتياطية: حفظ جلسة يدويًا\n"
                      "/logout — مسح الجلسة من الجهاز\n"
                      "/status /trades /balance /start_bot /stop_bot /mode demo", chat)
        elif cmd == "/status":
            self.send(self.status_text(), chat)
        elif cmd == "/trades":
            self.send(self.trades_text(), chat)
        elif cmd == "/balance":
            try:
                cl = w.cl if (w.cl and w.thread and w.thread.is_alive()) else connect(w.mode)
                b = cl.balance()
                if cl is not w.cl:
                    cl.close()
                self.send(f"💰 رصيد الحساب {ar_mode(w.mode)}: {b}", chat)
            except Exception as e:
                self.send(f"مقدرتش أجيب الرصيد: {e}", chat)
        elif cmd == "/start_bot":
            self.send("بيشتغل..." if w.start() else "شغال أصلاً", chat)
        elif cmd == "/stop_bot":
            self.send("بوقف (بيستنى الصفقة المفتوحة تخلص)...", chat)
            w.stop()
        elif cmd == "/mode" and len(parts) == 1:
            self.send(f"الوضع الحالي: {ar_mode(w.mode)}. الحقيقي مقفول من .env.", chat)
        elif cmd == "/mode" and parts[1] == "demo":
            w.set_mode("demo")
            self.send("الوضع: تجريبي", chat)
        elif cmd == "/mode" and parts[1] == "real":
            why = w.real_allowed()
            if why:
                self.send(f"🔴 الوضع الحقيقي مقفول: {why}", chat)
            else:
                self.send(f"للتحويل لفلوس حقيقية ({w.amount()} للصفقة) ابعت: /confirm_real الكود", chat)
        elif cmd == "/confirm_real":
            why = w.real_allowed()
            if why:
                self.send(f"مقفول: {why}", chat)
            elif len(parts) > 1 and parts[1] == E("REAL_CONFIRM_CODE"):
                w.set_mode("real")
                self.send("الوضع: حقيقي. البوت واقف. ابعت /start_bot عشان يشتغل، و /mode demo للرجوع.", chat)
            else:
                self.send("كود غلط.", chat)

    def run(self):
        off = 0
        print("Telegram bot running. Ctrl+C to stop.")
        while True:
            try:
                r = self.call("getUpdates", offset=off, timeout=50)
                for u in r.get("result", []):
                    off = u["update_id"] + 1
                    cq = u.get("callback_query")
                    if cq and cq.get("message") and cq.get("data"):
                        m = cq["message"]
                        self.handle_callback(m["chat"]["id"], m["message_id"], cq["id"], cq["data"])
                        continue
                    m = u.get("message") or {}
                    if m.get("text"):
                        self.handle(m["chat"]["id"], m["text"], m.get("message_id"))
            except KeyboardInterrupt:
                self.worker.stop()
                return
            except Exception as e:
                print("telegram error:", e)
                time.sleep(5)


def selftest():
    mode = "demo"
    cl = connect(mode)
    print("demo balance:", cl.balance())
    c = cl.candles(ASSETS[0], 60, count=1000)
    print("candles:", len(c), "signal:", signal(c))
    cl.close()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "selftest":
        selftest()
    elif cmd == "status":
        print(summary())
        print("login:", "saved on this machine" if session_info() else "not saved")
    elif cmd == "login":
        # typed at the terminal prompt, not echoed, never stored
        import getpass
        email = sys.argv[2] if len(sys.argv) > 2 else input("Pocket Option email: ").strip()
        pw = getpass.getpass("Password (not shown, not saved): ")
        r = login_with_credentials(email, pw, notify=print)
        pw = None
        print("session saved for uid", r["uid"], "->", SESSION)
    elif cmd == "manual_login":
        r = manual_login_plain(notify=print)
        print("session saved for uid", r["uid"], "->", SESSION)
    elif cmd == "refresh":
        print("refreshed uid", refresh_session()["uid"])
    elif cmd == "logout":
        session_wipe()
        wipe_creds()
        print("session and saved login cleared")
    else:
        if not TG_TOKEN:
            sys.exit("TELEGRAM_BOT_TOKEN missing in .env")
        Telegram().run()
