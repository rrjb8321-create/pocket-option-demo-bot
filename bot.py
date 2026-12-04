#!/usr/bin/env python3
"""Pocket Option bot + Telegram control. DEMO by default. Real mode is locked.

Honest note: backtests on real FX data showed ~50-51% accuracy, below the
~53-54% needed to break even. Expect losses over time. Use demo first.
"""
import json, math, os, sys, threading, time, traceback, urllib.parse, urllib.request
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
CREDS = os.path.join(BASE, ".creds.json")   # local only, chmod 600, written by /login and /ssid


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
def browser_login(demo):
    """Log in with a real browser and return the SSID frame. Reads .env only."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise RuntimeError("playwright is not installed. Use /ssid instead (see README_AR.txt)")
    email, pw = cred("email", "PO_EMAIL"), cred("password", "PO_PASSWORD")
    if not email or not pw:
        raise RuntimeError("No login saved. Send /login EMAIL PASSWORD (or /ssid SESSION) to the bot")
    with sync_playwright() as p:
        try:
            b = p.chromium.launch(headless=True)
        except Exception:
            raise RuntimeError("Chromium is not available on this machine. Use /ssid instead (see README_AR.txt)")
        ctx = b.new_context(viewport={"width": 1280, "height": 800})
        pg = ctx.new_page()
        pg.goto("https://pocketoption.com/en/login/", timeout=60000)
        pg.fill("input[name=email]", email)
        pg.fill("input[name=password]", pw)
        pg.click("button[type=submit]")
        pg.wait_for_url("**/cabinet/**", timeout=90000)
        pg.wait_for_timeout(8000)
        data = pg.evaluate("""() => ({uid: window.AppData && window.AppData.uid,
                                       demo: window.AppData && window.AppData.demoSessionId})""")
        cookies = {c["name"]: c["value"] for c in ctx.cookies()}
        b.close()
    uid = int(data.get("uid") or 0)
    if demo:
        sess = data.get("demo")
    else:
        sess = cookies.get("po_session") or cookies.get("ci_session")
    if not sess or not uid:
        raise RuntimeError("could not read session from the site (layout may have changed)")
    return '42["auth",{"session":"%s","isDemo":%d,"uid":%d,"platform":2}]' % (sess, 1 if demo else 0, uid)


def connect(mode):
    from BinaryOptionsToolsV2 import PocketOption
    demo = mode == "demo"
    ssid = cred("ssid_demo", "PO_SSID_DEMO") if demo else cred("ssid_real", "PO_SSID_REAL")
    if not ssid:
        ssid = browser_login(demo)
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
            [btn("⚙️ الإعدادات", "settings")]]


def kb_assets(sel):
    rows = [[btn(("✅ " if a in sel else "⬜ ") + a, "asset:" + a)] for a in available_assets()]
    rows.append([btn("🔙 رجوع", "menu")])
    return rows


def kb_settings():
    return [[btn("💵 مبلغ الصفقة (تجريبي)", "set:amount")],
            [btn("⏱ مدة الصفقة", "set:expiry")],
            [btn("🎯 عتبة الإشارة", "set:thresh")],
            [btn("🔀 الوضع: تجريبي / حقيقي", "mode_menu")],
            [btn("🔙 رجوع", "menu")]]


def kb_mode():
    return [[btn("🟢 تجريبي", "mode_demo"), btn("🔴 حقيقي (مقفول)", "mode_real")],
            [btn("🔙 رجوع", "settings")]]


class Telegram:
    def __init__(self):
        self.api = f"https://api.telegram.org/bot{TG_TOKEN}/"
        self.st = read_json(STATE, {})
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
        if cmd in ("/login", "/ssid"):
            # delete the message first, never log or echo the values
            gone = self.delete_msg(chat, mid) if mid else False
            warn = "" if gone else "\nتحذير: مقدرتش أمسح رسالتك. امسحها إنت بنفسك فورًا."
            if w.thread and w.thread.is_alive():
                return self.send("وقّف البوت الأول (زرار ⏹ إيقاف)، وبعدين ابعت تاني." + warn, chat)
            body = text.strip().split(None, 1)
            arg = body[1].strip() if len(body) > 1 else ""
            c = creds()
            if cmd == "/login":
                ps = arg.split(None, 1)
                if len(ps) != 2 or "@" not in ps[0]:
                    return self.send("الصيغة: /login EMAIL PASSWORD" + warn, chat)
                c["email"], c["password"] = ps[0], ps[1].strip()
                c.pop("ssid_demo", None)
            else:
                if len(arg) < 20:
                    return self.send("الصيغة: /ssid SESSION_STRING" + warn, chat)
                c["ssid_demo"] = arg
            save_creds(c)
            return self.send("saved" + warn, chat)
        elif cmd == "/logout":
            if w.thread and w.thread.is_alive():
                w.stop()
            wipe_creds()
            self.send("اتمسح الدخول من الجهاز ده.", chat)
        elif cmd in ("/menu", "/start") or text.strip() in ("القائمة", "قائمة"):
            self.send(self.menu_text(), chat, kb_main())
        elif cmd == "/help":
            self.send("القائمة بالأزرار: /menu\n"
                      "/login EMAIL PASSWORD — حفظ الإيميل والباسورد (الرسالة بتتمسح فورًا)\n"
                      "/ssid SESSION — حفظ الجلسة يدويًا\n"
                      "/logout — مسح الدخول\n"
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
    else:
        if not TG_TOKEN:
            sys.exit("TELEGRAM_BOT_TOKEN missing in .env")
        Telegram().run()
