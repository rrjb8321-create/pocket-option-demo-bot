"""Offline tests: Telegram UI, the two-step login, and the promise that nothing
sensitive is ever echoed or stored. Run: python3 test_ui.py"""
import json, os, sys, tempfile, threading, importlib.util

tmp = tempfile.mkdtemp()
os.chdir(tmp)
spec = importlib.util.spec_from_file_location("bot", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot.py"))
bot = importlib.util.module_from_spec(spec)

os.environ["TELEGRAM_BOT_TOKEN"] = "tok"
os.environ["TELEGRAM_PAIR_CODE"] = "PAIR123"
os.environ["ASSETS"] = "EURUSD_otc,GBPUSD_otc"
spec.loader.exec_module(bot)

# start from a clean slate in the pack directory
for p in (bot.STATE, bot.LOG, bot.CREDS, bot.SESSION):
    if os.path.exists(p):
        os.remove(p)

calls = []
sent_bodies = []


class FakeTG(bot.Telegram):
    def call(self, m, **kw):
        calls.append((m, kw))
        if "text" in kw:
            sent_bodies.append(kw["text"])
        if m == "getUpdates":
            return {"result": []}
        return {"ok": True}


tg = FakeTG()


def texts():
    return [kw.get("text", "") for m, kw in calls if m in ("sendMessage", "editMessageText")]


def methods():
    return [m for m, kw in calls]


def last_kb():
    for m, kw in reversed(calls):
        if "reply_markup" in kw:
            return json.loads(kw["reply_markup"])["inline_keyboard"]
    return []


# 1. pairing
tg.handle(111, "/start wrongcode", 1)
assert "كود_الربط" in texts()[-1]
tg.handle(111, "/start PAIR123", 2)
assert any("تم الربط" in t for t in texts())
labels = [b["text"] for row in last_kb() for b in row]
assert "▶️ تشغيل" in labels and "⚙️ الإعدادات" in labels, labels
assert "🔐 تسجيل الدخول" in labels, labels

# 2. non-owner ignored
calls.clear()
tg.handle(999, "/status", 3)
tg.handle_callback(999, 50, "q1", "start")
assert texts() == [], texts()

# 3. normal callbacks
tg.handle_callback(111, 60, "q2", "status")
assert any("الحالة" in t for t in texts())
tg.handle_callback(111, 61, "q3", "trades")
assert any("آخر الصفقات" in t for t in texts())
tg.handle_callback(111, 62, "q4", "settings")
assert any("الإعدادات" in t for t in texts())
settings_labels = [b["text"] for row in last_kb() for b in row]
assert "🔐 حالة الدخول" in settings_labels and "🌐 دخول يدوي" in settings_labels
assert "🚪 مسح الجلسة" in settings_labels
tg.handle_callback(111, 62, "q5", "set:expiry")
assert json.load(open(bot.STATE))["cfg"]["EXPIRY_SECONDS"] == 180

# 4. assets toggle
tg.handle_callback(111, 63, "q8", "assets")
tg.handle_callback(111, 63, "q9", "asset:USDJPY_otc")
assert "USDJPY_otc" in json.load(open(bot.STATE))["assets"]

# 5. real mode stays locked
calls.clear()
tg.handle_callback(111, 64, "q13", "mode_real")
assert any("مقفول" in t for t in texts()), texts()
assert tg.worker.mode == "demo"

# 6. the two-step login: email, then password, deleted at once, never echoed, never stored
calls.clear()
tg.handle_callback(111, 65, "q20", "login")
assert json.load(open(bot.STATE))["login_step"] == "email"
assert any("إيميل" in t for t in texts())

EMAIL, PASSWORD = "fares@example.com", "Sup3rSecret!pw"
done = threading.Event()
seen = {}


def fake_login(email, password, notify=None, minutes=None):
    seen["email"], seen["pw"] = email, password
    if notify:
        notify("⚠️ تحقق")
    bot.session_write({"uid": 12345, "demo_session": "FAKE-DEMO-SESSION-XYZ",
                       "storage_state": {"cookies": [], "origins": []}})
    done.set()
    return {"uid": 12345}


bot.login_with_credentials = fake_login


class FakeClient:
    def balance(self):
        return 1234.5

    def close(self):
        pass


bot.connect = lambda mode: FakeClient()
tg.worker.start = lambda: (calls.append(("worker_started", {})), True)[1]

calls.clear()
tg.handle(111, EMAIL, 70)
assert methods()[0] == "deleteMessage", methods()
assert json.load(open(bot.STATE))["login_step"] == "password"
assert any("الباسورد" in t for t in texts())

calls.clear()
tg.handle(111, PASSWORD, 71)
assert methods()[0] == "deleteMessage", methods()
assert done.wait(5), "login thread did not run"
assert seen["email"] == EMAIL and seen["pw"] == PASSWORD
assert not any("login_step" in json.load(open(bot.STATE)) for _ in [0])

# nothing sensitive reached the chat, the state file or the log
assert not any(PASSWORD in t or EMAIL in t for t in sent_bodies), sent_bodies
assert not any("FAKE-DEMO-SESSION-XYZ" in t for t in sent_bodies), sent_bodies
raw_state = open(bot.STATE).read()
assert PASSWORD not in raw_state and EMAIL not in raw_state
assert "FAKE-DEMO-SESSION-XYZ" not in raw_state
assert not os.path.exists(bot.LOG) or PASSWORD not in open(bot.LOG).read()
for _ in range(60):
    if ("worker_started", {}) in calls:
        break
    threading.Event().wait(0.05)
assert ("worker_started", {}) in calls, "demo trading did not auto-start after login"
assert any("1234.5" in t for t in texts()), texts()

# session file: chmod 600, holds the demo session, and builds the SSID frame
assert oct(os.stat(bot.SESSION).st_mode)[-3:] == "600"
assert "FAKE-DEMO-SESSION-XYZ" in open(bot.SESSION).read()
frame = bot.session_ssid()
assert '"isDemo":1' in frame and "12345" in frame
assert not any("FAKE-DEMO-SESSION-XYZ" in t for t in sent_bodies)

# 7. /login with arguments is refused (no credentials in one message)
calls.clear()
tg.handle(111, "/login a@b.com somepass", 72)
assert methods()[0] == "deleteMessage"
assert any("مش بستقبل" in t for t in texts()), texts()
assert "login_step" not in json.load(open(bot.STATE))

# 8. /cancel clears a half-finished login
tg.handle(111, "/login", 73)
assert json.load(open(bot.STATE))["login_step"] == "email"
tg.handle(111, "/cancel", 74)
assert "login_step" not in json.load(open(bot.STATE))

# 9. login status shows saved, then wipe removes it
calls.clear()
tg.handle_callback(111, 66, "q21", "login_status")
assert any("محفوظ" in t for t in texts())
tg.handle_callback(111, 67, "q22", "logout_ask")
tg.handle_callback(111, 67, "q23", "logout_yes")
assert not os.path.exists(bot.SESSION)
calls.clear()
tg.handle_callback(111, 68, "q24", "login_status")
assert any("مفيش جلسة" in t for t in texts())

# 10. legacy .creds.json password is scrubbed on startup, a manual ssid may stay
bot.save_creds({"email": "old@x.com", "password": "oldpass", "ssid_demo": "x" * 30})
bot.scrub_legacy_creds()
c = json.load(open(bot.CREDS))
assert "password" not in c and "email" not in c and c.get("ssid_demo") == "x" * 30, c

# 11. /ssid still works as the last-resort route and is deleted at once
calls.clear()
tg.handle(111, "/ssid " + "S" * 40, 80)
assert methods()[0] == "deleteMessage"
assert texts()[-1] == "saved"

# 12. /logout clears everything
tg.handle(111, "/logout", 81)
assert not os.path.exists(bot.CREDS)

# 13. worker settings still read cfg overrides
bot.write_state({"chat_id": 111, "assets": ["EURUSD_otc"], "mode": "demo", "cfg": {"DEMO_AMOUNT": 2}})
tg.worker.st = bot.read_json(bot.STATE, {})
assert tg.worker.amount() == 2.0
assert bot.assets() == ["EURUSD_otc"]

# 14. captcha detection helper does not blow up on a fake page
class FakePage:
    def query_selector(self, sel):
        return object() if "recaptcha" in sel else None


assert bot._captcha_visible(FakePage()) is True

# 15. the browser no longer announces itself as automated
assert "--disable-blink-features=AutomationControlled" in bot._stealth_args()
assert "navigator, 'webdriver'" in bot.STEALTH_JS
assert bot.PROFILE.endswith("chrome_profile")

# 16. navigation: slow is retried, unreachable is said plainly, no traceback
class TimeoutPage:
    def __init__(self):
        self.calls = 0

    def goto(self, url, **kw):
        self.calls += 1
        assert kw.get("wait_until") == "domcontentloaded", kw
        raise Exception("Page.goto: Timeout 90000ms exceeded.")


p1 = TimeoutPage()
lines = []
try:
    bot._goto(p1, "https://x/", notify=lines.append, tries=2)
    raise AssertionError("should have failed")
except RuntimeError as e:
    assert "بطيء" in str(e), str(e)
assert p1.calls == 2 and len(lines) == 4, (p1.calls, lines)


class BlockedPage:
    def goto(self, url, **kw):
        raise Exception("net::ERR_NAME_NOT_RESOLVED at https://pocketoption.com/")


try:
    bot._goto(BlockedPage(), "https://x/")
    raise AssertionError("should have failed")
except RuntimeError as e:
    assert "حجب" in str(e), str(e)


class OkPage:
    def goto(self, url, **kw):
        return None


assert bot._goto(OkPage(), "https://x/") is True

# a dead host answers the reachability check with a plain "not reachable"
_real = bot.LOGIN_URL
bot.LOGIN_URL = "https://127.0.0.1:9/"
try:
    r = bot.reachability(timeout=3)
    assert r["ok"] is False and r["detail"], r
    try:
        bot.check_reachable()
        raise AssertionError("should have failed")
    except RuntimeError as e:
        assert "محجوب" in str(e) or "مش واصل" in str(e), str(e)
finally:
    bot.LOGIN_URL = _real

print("ALL TESTS PASSED")
