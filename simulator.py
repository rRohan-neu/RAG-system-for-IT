"""Simulated service desk calls and early-warning detection, running inside the server.

Every real second the simulator advances `speed` simulated minutes. Detection results are
refreshed every 2 simulated minutes (the dashboard cadence). Calls also arrive from the
agent screen (submitted tickets) and the employee chat ("Talk to an agent").
"""
import math
import random
import threading
import time
from collections import deque
from datetime import datetime, timedelta

STATUS_MIN = 2          # detection snapshot cadence, in simulated minutes
SUGGEST_MIN = 15        # employee-chat suggestions cadence, in simulated minutes
WINDOW = 15             # detection window, in minutes
OUTAGE_RATE = 3.0       # extra calls per simulated minute during a simulated outage
OUTAGE_BURST = 10       # calls that arrive the moment an outage starts, so the demo reacts at once

REGIONS = {"Toronto": 1.3, "Vancouver": 0.8, "Montreal": 0.9, "Calgary": 0.55, "Ottawa": 0.6, "Halifax": 0.35}

# Categories, their share of normal calls, and how callers describe them (aligned to the KB articles).
CATS = {
    "Account lockout": (.12, ["Account keeps locking every few minutes", "Locked out after changing my password", "Account locked again this morning"]),
    "VPN": (.10, ["VPN drops right after I approve the Okta push", "GlobalProtect disconnects after login", "VPN tunnel terminated after authentication"]),
    "Email": (.10, ["Outlook says disconnected", "Outlook not getting new email", "Outlook stuck, last synced never"]),
    "SSO and MFA": (.08, ["Okta keeps asking for MFA in a loop", "MFA prompt loop on Salesforce", "Stuck in an MFA loop, can't get into Workday"]),
    "Shared drive": (.08, ["Access is denied on the shared drive", "Can't open the team folder, access denied", "Mapped drive keeps asking for my password"]),
    "Password reset": (.07, ["Password reset link says expired", "Reset email link doesn't work", "Can't reset my password from the portal"]),
    "Laptop performance": (.07, ["Laptop super slow after login", "Disk almost full and everything is slow", "High CPU right after login"]),
    "Device compliance": (.06, ["Company Portal says my laptop is not compliant", "Blocked from Outlook, device noncompliant", "Intune says noncompliant"]),
    "Printing": (.06, ["Printer says driver unavailable", "Print jobs stuck in the queue", "Floor printer offline"]),
    "Software install": (.06, ["Software Center install blocked by Endpoint Protection", "App not showing in Software Center", "Can't install an approved app"]),
    "Wi-Fi": (.06, ["Corporate Wi-Fi says authentication failed", "Can't connect to office Wi-Fi", "Wi-Fi certificate error"]),
    "Mobile email": (.05, ["Outlook on my phone stopped syncing", "Phone mail says device not compliant", "Mobile Outlook won't sync after the iOS update"]),
    "Internal sites": (.04, ["Internal site shows a certificate error", "NET::ERR_CERT_DATE_INVALID on the intranet", "Browser says internal site is not secure"]),
    "DNS": (.03, ["Internal app name not found", "Site loads for others but not for me", "NXDOMAIN for an internal site"]),
    "BitLocker": (.02, ["BitLocker not enabled, laptop noncompliant", "TPM not initialized error", "Recovery key missing for my laptop"]),
    "Integration": (0.0, []),
    "Other": (0.0, []),
}

# Which category each KB article belongs to (used to classify typed tickets and chat contacts).
KB_CATEGORY = {
    "KB00001": "Integration", "KB00002": "Integration", "KB00003": "Account lockout", "KB00004": "Password reset",
    "KB00005": "Internal sites", "KB00006": "Device compliance", "KB00007": "Device compliance", "KB00008": "DNS",
    "KB00009": "DNS", "KB00010": "BitLocker", "KB00011": "BitLocker", "KB00012": "Laptop performance",
    "KB00013": "Laptop performance", "KB00014": "Email", "KB00015": "Mobile email", "KB00016": "Printing",
    "KB00017": "Shared drive", "KB00018": "Shared drive", "KB00019": "Software install", "KB00020": "Software install",
    "KB00021": "SSO and MFA", "KB00022": "SSO and MFA", "KB00023": "VPN", "KB00024": "Wi-Fi", "KB00025": "Wi-Fi",
}

FIRST = ["Aisha", "Ben", "Chloé", "Dev", "Elena", "Farid", "Grace", "Hiro", "Isabel", "Jonah", "Kiran", "Léa", "Marcus",
         "Nadia", "Omar", "Priya", "Quinn", "Rosa", "Sam", "Tariq", "Uma", "Victor", "Wen", "Yusuf", "Zoe"]
LAST = ["Ahmed", "Bouchard", "Chen", "Dubois", "Evans", "Fraser", "Gill", "Harper", "Ito", "Joshi", "Khan", "Lam",
        "MacLeod", "Nguyen", "Okafor", "Patel", "Roy", "Singh", "Tremblay", "Wong"]


def poisson(lam):
    if lam <= 0:
        return 0
    l, k, p = math.exp(-lam), 0, 1.0
    while True:
        k += 1
        p *= random.random()
        if p <= l:
            return k - 1


# Alert rule: how likely is this many calls in 15 minutes if nothing is wrong? (Poisson tail probability)
# The old z-score rule fired several times a day on small counts; this keeps the same call minimums
# and outage detection time but alerts far less on normal days (see testing/TEST_RESULTS_SUMMARY.md).
WATCH_P = 1e-4          # Watch: fewer than 1 in 10,000 normal 15-minute windows look like this
LIKELY_P = 1e-6         # Likely incident: fewer than 1 in 1,000,000


def chance(obs, exp):
    """Probability of seeing obs or more calls when exp are expected (Poisson upper tail)."""
    lam = max(exp, 0.5)                      # categories with no normal volume still need some evidence
    if obs <= 0:
        return 1.0
    below, term = 0.0, math.exp(-lam)
    for k in range(obs):
        below += term
        term *= lam / (k + 1)
    return max(0.0, 1.0 - below)


def cat_level(obs, p, rare):
    if obs >= 8 and (p < LIKELY_P or (p < WATCH_P and rare >= 4)):
        return 2
    if obs >= 6 and p < WATCH_P:
        return 1
    return 0


class Simulator:
    def __init__(self):
        rng = random.Random(42)
        hist = lambda: rng.choice([0] * 45 + [1] * 25 + [2, 3] * 7 + [5] * 10 + [15] * 5)
        self.users = {r: [{"name": f"{rng.choice(FIRST)} {rng.choice(LAST)}", "hist": hist()} for _ in range(250)]
                      for r in REGIONS}
        self.lock = threading.RLock()
        self.speed = 4
        self.running = True
        self.reset()

    # ---------------------------------------------------------------- state
    def reset(self):
        with self.lock:
            self.minute = 0
            now = datetime.now()
            self.start = now.replace(hour=7, minute=0, second=0, microsecond=0)
            self.series = {r: deque(maxlen=120) for r in REGIONS}
            self.calls = deque(maxlen=3000)
            self.outage = None
            self.levels = {r: 0 for r in REGIONS}
            self.alerts = deque(maxlen=60)
            self.rare_alerted = {}
            self.banners = {}             # kept for compatibility; notices are automatic in the demo
            self.incidents = {}           # region -> simulated outage: category, ongoing/resolved, times
            self.suggest_cache = {}
            self.snap = None
            self.stats = {"calls": 0, "watch": 0, "likely": 0, "outages": 0, "caught": 0, "last_detect": None}
            self._warm = True
            for _ in range(60):
                self.tick()
            self._warm = False
            self.snapshot()

    def clock(self, minute=None):
        return (self.start + timedelta(minutes=self.minute if minute is None else minute)).strftime("%H:%M")

    def _pick_user(self, region, outage):
        us = self.users[region]
        if outage:                                   # everyone is affected, including people who rarely call
            return random.choice(us)
        return random.choices(us, [u["hist"] + 0.3 for u in us])[0]

    def add_call(self, region, category, text, outage=False, user=None, source="simulated"):
        with self.lock:
            u = self._pick_user(region, outage) if user is None else {"name": user, "hist": None}
            rare = u["hist"] is not None and u["hist"] <= 1     # unknown history (typed tickets) never counts as rare
            if not getattr(self, "_warm", True):
                self.stats["calls"] += 1
            self.calls.append({"t": self.minute, "region": region, "cat": category, "text": text,
                               "user": u["name"], "hist": u["hist"], "rare": rare, "source": source})
            if self.series[region]:
                rec = self.series[region][-1]
                rec["by"][category] = rec["by"].get(category, 0) + 1
                rec["total"] += 1

    def tick(self):
        with self.lock:
            self.minute += 1
            for r, rate in REGIONS.items():
                self.series[r].append({"total": 0, "by": {}})
                for c, (share, phr) in CATS.items():
                    n = poisson(rate * share)
                    extra = 0
                    if self.outage and self.outage["region"] == r and self.outage["cat"] == c:
                        extra = poisson(OUTAGE_RATE)
                    for _ in range(n):
                        self.add_call(r, c, random.choice(phr))
                    for _ in range(extra):
                        p = phr or [c]
                        self.add_call(r, c, random.choices(p, [5, 3] + [1] * (len(p) - 2))[0] if len(p) > 1 else p[0], outage=True)
            if self.snap is None or self.minute - self.snap["at"] >= STATUS_MIN:
                self.snapshot()

    # ---------------------------------------------------------------- detection
    def region_stats(self, r):
        win = list(self.series[r])[-WINDOW:]
        n = len(win) or 1
        rate = REGIONS[r]
        cats = []
        for c, (share, _) in CATS.items():
            obs = sum(m["by"].get(c, 0) for m in win)
            exp = rate * share * n
            cats.append({"c": c, "obs": obs, "exp": round(exp, 2), "z": round((obs - exp) / math.sqrt(max(exp, 2)), 2),
                         "p": chance(obs, exp), "rare": 0, "level": 0})
        idx = {x["c"]: x for x in cats}
        for cl in self.calls:
            if cl["region"] == r and cl["t"] > self.minute - WINDOW and cl["rare"] and cl["cat"] in idx:
                idx[cl["cat"]]["rare"] += 1
        for x in cats:
            x["level"] = cat_level(x["obs"], x["p"], x["rare"])
        cats.sort(key=lambda x: (x["level"], -x["p"], x["z"]), reverse=True)
        s60 = list(self.series[r])[-60:]
        trend = [sum(m["total"] for m in s60[i:i + 5]) for i in range(0, len(s60), 5)]
        # Live chart: calls in the 15-minute window ending at each of the last 60 minutes (what alerts look at)
        allm = [m["total"] for m in self.series[r]]
        roll = [sum(allm[max(0, i - WINDOW + 1):i + 1]) for i in range(max(0, len(allm) - 60), len(allm))]
        roll_t = [self.clock(self.minute - len(roll) + 1 + i) for i in range(len(roll))]
        per_min = allm[-60:]
        lead = cats[0]
        return {"region": r, "level": lead["level"], "total": sum(x["obs"] for x in cats), "exp": round(rate * n, 1),
                "lead": lead["c"], "cats": [x for x in cats if x["obs"] or x["exp"] >= 0.3], "trend": trend,
                "trendExp": round(rate * 5, 2), "roll": roll, "rollT": roll_t, "perMin": per_min, "perMinExp": round(rate, 2), "rollExp": round(rate * WINDOW, 1), "banner": r in self.banners, "incident": self.incidents.get(r)}

    def _alert(self, kind, title, body, region):
        self.alerts.appendleft({"kind": kind, "title": title, "body": body, "region": region, "time": self.clock()})

    def snapshot(self):
        with self.lock:
            regions = {}
            for r in REGIONS:
                st = regions[r] = self.region_stats(r)
                prev = self.levels[r]
                self.levels[r] = st["level"]
                if self._warm:
                    continue
                lead = next((x for x in st["cats"] if x["c"] == st["lead"]), None)
                o = self.outage
                if o and o["region"] == r and st["level"] >= 2 and o.get("detected") is None:
                    o["detected"] = self.minute - o["start"]           # minutes from outage start to Likely incident
                    self.stats["caught"] += 1
                    self.stats["last_detect"] = o["detected"]
                if lead and st["level"] > prev:
                    self.stats["likely" if st["level"] == 2 else "watch"] += 1
                    exp = "under 1" if lead["exp"] < 1 else str(round(lead["exp"]))
                    rare = f" {lead['rare']} from people who rarely call." if lead["rare"] else ""
                    self._alert("lvl2" if st["level"] == 2 else "lvl1",
                                f"Likely major incident: {lead['c']} in {r}" if st["level"] == 2 else f"Watch: {lead['c']} calls rising in {r}",
                                f"{lead['obs']} calls in 15 minutes, usually {exp}.{rare}", r)
                elif st["level"] == 0 and prev > 0:
                    self._alert("ok", f"{r} back to normal", "Call volume is back within the usual range."
                                + (" Consider withdrawing the chat banner." if r in self.banners else ""), r)
                for x in st["cats"]:
                    key = f"{r}|{x['c']}"
                    if x["rare"] >= 4 and x["obs"] and x["rare"] / x["obs"] >= 0.5 and \
                            (key not in self.rare_alerted or self.minute - self.rare_alerted[key] > 30):
                        self.rare_alerted[key] = self.minute
                        self._alert("rare", f"Unusual callers: {x['c']} in {r}",
                                    f"{x['rare']} of {x['obs']} recent {x['c']} calls came from people who call once a year or less.", r)
            self.snap = {"at": self.minute, "asOf": self.clock(), "next": self.clock(self.minute + STATUS_MIN), "regions": regions}

    # ---------------------------------------------------------------- views
    def state(self):
        with self.lock:
            return {"clock": self.clock(), "running": self.running, "speed": self.speed, "stats": self.stats,
                    "outage": self.outage, "snapshot": self.snap, "alerts": list(self.alerts),
                    "regions": list(REGIONS), "categories": [c for c, (s, _) in CATS.items() if s > 0]}

    def recent_calls(self, region, n=8):
        with self.lock:
            out = [c for c in self.calls if c["region"] == region][-n:]
            return [{**c, "time": self.clock(c["t"])} for c in reversed(out)]

    def top_questions(self, region, focus=None, n=3):
        with self.lock:
            counts = {}
            for c in self.calls:
                if c["region"] == region and c["t"] > self.minute - WINDOW:
                    e = counts.setdefault(c["text"], {"text": c["text"], "cat": c["cat"], "n": 0})
                    e["n"] += 1
        ranked = sorted(counts.values(), key=lambda e: ((e["cat"] == focus) if focus else 0, e["n"]), reverse=True)
        return ranked[:n]

    # ---------------------------------------------------------------- controls
    def control(self, action, region=None, category=None, speed=None):
        with self.lock:
            if action == "start_outage" and region in REGIONS and category in CATS:
                if self.outage:                                   # only one simulated outage at a time
                    self._end_outage()
                self.outage = {"region": region, "cat": category, "start": self.minute, "detected": None}
                self.stats["outages"] += 1
                self.incidents[region] = {"cat": category, "status": "ongoing", "started": self.clock(), "ended": None}
                phr = CATS[category][1] or [category]
                for i in range(OUTAGE_BURST):                     # the first wave of calls hits at once
                    self.add_call(region, category, phr[min(i % 3, len(phr) - 1)], outage=True)
                self.suggest_cache.pop(region, None)
                self._alert("lvl1", f"Outage simulation started: {category} in {region}",
                            "Calls from this office are rising. Employees there see a known-issue notice once you publish the chat banner.", region)
                self.snapshot()
            elif action == "stop_outage":
                self._end_outage()
            elif action == "pause":
                self.running = False
            elif action == "resume":
                self.running = True
            elif action == "speed" and speed:
                self.speed = max(1, min(20, int(speed)))
            elif action == "reset":
                self.reset()
            elif action == "approve_banner" and region in REGIONS:
                lead = self.snap["regions"][region]["lead"] if self.snap else (category or "")
                self.banners[region] = category or lead
                self.suggest_cache.pop(region, None)
                if self.snap:
                    self.snap["regions"][region]["banner"] = True
                self._alert("ok", f"Chat banner published for {region}", "Approved by the incident manager.", region)
            elif action == "withdraw_banner" and region in REGIONS:
                self.banners.pop(region, None)
                self.suggest_cache.pop(region, None)
                if self.snap:
                    self.snap["regions"][region]["banner"] = False

    def _end_outage(self):
        if not self.outage:
            return
        r, c = self.outage["region"], self.outage["cat"]
        self.outage = None
        if r in self.incidents:
            self.incidents[r].update(status="resolved", ended=self.clock())
        self.suggest_cache.pop(r, None)
        self._alert("ok", f"Outage ended: {c} in {r}",
                    "Marked resolved. If the chat banner was published, employees there now see a resolved notice until it is withdrawn. "
                    "Call volume returns to normal over the next 15 minutes.", r)
        self.snapshot()

    # ---------------------------------------------------------------- background loop
    def run_forever(self):
        while True:
            time.sleep(1)
            if self.running:
                for _ in range(self.speed):
                    self.tick()


sim = Simulator()
