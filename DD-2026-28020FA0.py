"""SkyFleet controller for Decode the Storm, team DD-2026-28020FA0.

Layers: parameters, geometry, world model, navigator, safety shield,
mission planner, dispatcher, draft. Everything is deterministic: no randomness,
and every choice ends in an explicit tie-breaker.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from skyfleet.helpers import DRONE_SPECS, segment_intersects_circle


@dataclass(frozen=True)
class Params:
    """Every tunable number."""

    reserve: float = 16.0            # battery kept in hand by the mission planner
    shield_reserve: float = 2.5     # battery the safety shield insists on
    tick_power: float = 1.0         # rank = gain / ticks ** tick_power
    tick_bias: float = 2.0          # added to mission ticks
    energy_weight: float = 0.3     # ticks charged per battery unit spent
    return_weight: float = 0.5      # share of the trip back to a hub that counts
    deadline_margin: int = 1        # safety ticks before a deadline counts as met
    late_value: float = 225.0       # points weight of a late delivery
    ontime_value: float = 700.0
    early_value: float = 30.0
    keep_bonus: float = 1.15        # hysteresis for an already chosen target
    seeds: int = 8                  # seed orders tried per hub
    batch_pool: int = 14            # orders considered for batching
    max_batch: int = 6
    nfz_margin: float = 7.0
    storm_margin: float = 8.0
    storm_detour: float = 0.9       # detour if extra length < this * chord
    nfz_lead: int = 3               # ticks ahead a warned zone counts as closed
    scan_value: float = 0.6         # fraction of hidden value expected from a scan
    hidden_value: float = 260.0     # assumed reward*priority of one hidden order
    top_up: float = 0.97            # idle drones charge to this fraction
    stage_weight: float = 1.0       # idle drones move toward demand
    pair_bonus: float = 0.2         # preference for heavy cargo on HEAVY drones
    heavies: int = -1               # draft override for the lab (-1 = rule)
    scouts: int = -1
    heavy_share: float = 0.2       # share of budget spent on HEAVY
    scout_share: float = 0.1       # share of the remainder spent on SCOUT


PARAMS = Params()

HUB_STOP = 23.0
DROP_STOP = 18.5
CHARGE_RATE = 9.0
DRIFT = 0.35
PRIORITY = {"CRITICAL": 4.0, "URGENT": 2.0, "STANDARD": 1.0}


def dist(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(bx - ax, by - ay)


def clamp(v: float) -> float:
    return 0.0 if v < 0.0 else (1000.0 if v > 1000.0 else v)


def chord(ax: float, ay: float, bx: float, by: float, cx: float, cy: float, r: float) -> float:
    """Length of segment a->b that lies inside the circle."""
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return 0.0
    ux, uy = dx / length, dy / length
    along = (cx - ax) * ux + (cy - ay) * uy
    perp = abs((cx - ax) * uy - (cy - ay) * ux)
    if perp >= r:
        return 0.0
    half = math.sqrt(r * r - perp * perp)
    return max(0.0, min(length, along + half) - max(0.0, along - half))


class World:
    """Snapshot of one tick plus short-range hazard predictions."""

    def __init__(self, state: dict, hubs: dict) -> None:
        self.tick = int(state["tick"])
        self.max_ticks = int(state.get("max_ticks", 240))
        self.hubs = {h["id"]: h for h in state["hubs"]} or hubs
        wind = state["wind"]
        self.winds = [(self.tick, float(wind["vx"]), float(wind["vy"]))]
        for w in sorted(state.get("wind_forecast", []), key=lambda e: e["tick"]):
            self.winds.append((int(w["tick"]), float(w["vx"]), float(w["vy"])))
        self.zones = list(state.get("no_fly_zones", []))
        self.storm_tracks = []
        for s in state.get("storms", []):
            r = float(s["radius"])
            future_r = r
            if s.get("surge_status") in ("WARNING", "SURGE"):
                future_r = max(r, float(s.get("target_radius", r)))
            track = [(float(s["x"]), float(s["y"]))]
            x, y, vx, vy = float(s["x"]), float(s["y"]), float(s["vx"]), float(s["vy"])
            for k in range(1, 61):
                _, wx, wy = self.wind_entry(self.tick + k - 1)
                x += vx + 0.15 * wx
                y += vy + 0.15 * wy
                if x < 0.0:
                    x, vx = -x, abs(vx)
                elif x > 1000.0:
                    x, vx = 2000.0 - x, -abs(vx)
                if y < 0.0:
                    y, vy = -y, abs(vy)
                elif y > 1000.0:
                    y, vy = 2000.0 - y, -abs(vy)
                track.append((x, y))
            self.storm_tracks.append((track, r, future_r))

    def wind_entry(self, tick: int) -> tuple:
        chosen = self.winds[0]
        for entry in self.winds:
            if entry[0] <= tick:
                chosen = entry
        return chosen

    def drift(self, tick: int) -> tuple:
        entry = self.wind_entry(tick)
        return DRIFT * entry[1], DRIFT * entry[2]

    def storms_at(self, k: int) -> list:
        """Circles (x, y, r) expected k ticks from now."""
        i = 0 if k < 0 else (60 if k > 60 else k)
        return [(tr[i][0], tr[i][1], (r if i == 0 else fr)) for tr, r, fr in self.storm_tracks]

    def zones_blocking(self, first: int, last: int) -> list:
        """NFZs active at any action tick in [first, last]."""
        return [z for z in self.zones if z["start_tick"] <= last and z["end_tick"] >= first]

    def point_in_zone(self, x: float, y: float, tick: int, margin: float = 0.05):
        for z in self.zones:
            if z["start_tick"] <= tick <= z["end_tick"] and dist(x, y, z["x"], z["y"]) <= z["radius"] + margin:
                return z
        return None

    def in_outage(self, hub_id: str, tick: int) -> bool:
        h = self.hubs[hub_id]
        status, end = h.get("power_status"), h.get("blackout_end")
        if status == "OUTAGE":
            return tick <= (end if end is not None else tick)
        if status == "WARNING":
            return self.tick + h["blackout_in"] <= tick <= end
        return False

    def power_delay(self, hub_id: str, tick: int) -> int:
        """Ticks to wait at a hub from `tick` until it has power."""
        if not self.in_outage(hub_id, tick):
            return 0
        return max(0, int(self.hubs[hub_id]["blackout_end"]) + 1 - tick)


class Navigator:
    """Wind-compensated steering with NFZ and storm avoidance."""

    def __init__(self, world: World, p: Params) -> None:
        self.w = world
        self.p = p

    def simulate(self, x: float, y: float, payload: float, spec: dict, tx: float, ty: float, k: int = 0):
        """Replica of the engine MOVE: (end_x, end_y, drain, nfz_hit)."""
        w, tick = self.w, self.w.tick + k
        storms = w.storms_at(k)
        zones = w.zones_blocking(tick, tick)
        speed = spec["max_speed"]
        for sx, sy, r in storms:
            if dist(x, y, sx, sy) <= r:
                speed *= 0.55
                break
        for z in zones:
            if dist(x, y, z["x"], z["y"]) <= z["radius"]:
                speed *= 0.50
                break
        dx, dy = tx - x, ty - y
        d = math.hypot(dx, dy)
        wx, wy = w.drift(tick)
        if d > 1e-6:
            step = min(d, speed)
            wx += dx / d * step
            wy += dy / d * step
        nx, ny = clamp(x + wx), clamp(y + wy)
        drain = spec["base_drain"] + 0.035 * dist(x, y, nx, ny) + 0.12 * payload
        if any(segment_intersects_circle(x, y, nx, ny, sx, sy, r + 0.05) for sx, sy, r in storms):
            drain *= 2.4
        hit = any(segment_intersects_circle(x, y, nx, ny, z["x"], z["y"], z["radius"] + 0.05) for z in zones)
        if hit:
            drain += 6.0
        return nx, ny, drain, hit

    def waypoint(self, x: float, y: float, gx: float, gy: float, speed: float, k: int = 0) -> tuple:
        """Intermediate goal that bends around closed zones and costly storms."""
        w, p = self.w, self.p
        tick = w.tick + k
        eta = int(dist(x, y, gx, gy) / speed) + 1
        obstacles = []
        for z in w.zones_blocking(tick, tick + max(p.nfz_lead, min(eta, 14))):
            if dist(gx, gy, z["x"], z["y"]) > z["radius"]:
                obstacles.append((z["x"], z["y"], z["radius"] + p.nfz_margin, True))
        for sx, sy, r in w.storms_at(k + min(eta // 2, 4)):
            rr = r + p.storm_margin
            if dist(gx, gy, sx, sy) > rr and dist(x, y, sx, sy) > r:
                obstacles.append((sx, sy, rr, False))
        best, best_entry = (gx, gy), None
        for cx, cy, r, hard in obstacles:
            c = chord(x, y, gx, gy, cx, cy, r)
            if c <= 0.0:
                continue
            dc = dist(x, y, cx, cy)
            entry = dc - r
            if best_entry is not None and entry >= best_entry:
                continue
            theta = math.atan2(cy - y, cx - x)
            sides = []
            for sign in (1.0, -1.0):
                if dc > r + 2.0:
                    a = theta + sign * math.asin(min(1.0, (r + 2.0) / dc))
                    length = math.sqrt(max(0.0, dc * dc - r * r)) + 0.35 * r
                else:
                    a = theta + sign * math.radians(105.0)
                    length = speed
                px, py = x + length * math.cos(a), y + length * math.sin(a)
                if 0.0 <= px <= 1000.0 and 0.0 <= py <= 1000.0:
                    sides.append((dist(x, y, px, py) + dist(px, py, gx, gy), sign, px, py))
            if not sides:
                continue
            total, _, px, py = min(sides)
            if not hard and total - dist(x, y, gx, gy) > p.storm_detour * c:
                continue
            best, best_entry = (px, py), entry
        return best

    def aim(self, x: float, y: float, gx: float, gy: float, stop: float, spec: dict, k: int = 0) -> tuple:
        """MOVE target that brings the drone to within `stop` of the goal."""
        wx, wy = self.w.drift(self.w.tick + k)
        speed = spec["max_speed"]
        for sx, sy, r in self.w.storms_at(k):
            if dist(x, y, sx, sy) <= r:
                speed *= 0.55
                break
        px, py = self.waypoint(x, y, gx, gy, speed, k)
        d = dist(x, y, px, py)
        if d < 1e-6:
            return clamp(px - wx), clamp(py - wy)
        ux, uy = (px - x) / d, (py - y) / d
        final = px == gx and py == gy
        reach = max(0.0, d - stop) if final else d
        ex, ey = x + ux * reach, y + uy * reach
        if dist(x, y, ex - wx, ey - wy) <= speed:
            return clamp(ex - wx), clamp(ey - wy)
        along = wx * ux + wy * uy
        cross = wx * uy - wy * ux
        progress = along + math.sqrt(max(0.0, speed * speed - cross * cross))
        return clamp(x + progress * ux - wx), clamp(y + progress * uy - wy)

    def rollout(self, x: float, y: float, payload: float, spec: dict, gx: float, gy: float,
                stop: float, k: int = 0, limit: int = 70):
        """Fly to a goal in simulation: (ticks, battery) or None."""
        used, n = 0.0, 0
        while dist(x, y, gx, gy) > stop + 1.0:
            if n >= limit:
                return None
            tx, ty = self.aim(x, y, gx, gy, stop, spec, k + n)
            nx, ny, drain, hit = self.simulate(x, y, payload, spec, tx, ty, k + n)
            if hit:
                drain += 6.0
            used += drain
            x, y, n = nx, ny, n + 1
        return n, used

    def home_cost(self, x: float, y: float, payload: float, spec: dict, k: int) -> float:
        """Battery needed to reach the cheapest hub from a point."""
        order = sorted(self.w.hubs.values(), key=lambda h: (dist(x, y, h["x"], h["y"]), h["id"]))
        best = 1e9
        for h in order[:3]:
            if dist(x, y, h["x"], h["y"]) <= HUB_STOP + 1.0:
                return 0.0
            closed = self.w.point_in_zone(h["x"], h["y"], self.w.tick + k)
            res = self.rollout(x, y, payload, spec, h["x"], h["y"], HUB_STOP, k)
            if res is not None:
                best = min(best, res[1] + (20.0 if closed else 0.0))
        return best

    def safe_move(self, drone: dict, spec: dict, tx: float, ty: float):
        """Shield for one step: a target that neither hits a zone nor strands the drone."""
        x, y, payload = drone["x"], drone["y"], drone["payload_weight"]
        battery = drone["battery"]
        nx, ny, drain, hit = self.simulate(x, y, payload, spec, tx, ty)
        escape_later = self.w.point_in_zone(nx, ny, self.w.tick + 1)
        if not hit and escape_later is None:
            if drain <= battery - 0.05 and battery - drain >= self.home_cost(nx, ny, payload, spec, 1) + self.p.shield_reserve:
                return tx, ty
            return None
        options = []
        for i in range(48):
            a = math.tau * i / 48.0
            for frac in (1.0, 0.6, 0.3):
                cx = clamp(x + math.cos(a) * spec["max_speed"] * frac)
                cy = clamp(y + math.sin(a) * spec["max_speed"] * frac)
                ex, ey, cost, bad = self.simulate(x, y, payload, spec, cx, cy)
                if cost > battery - 0.05:
                    continue
                penalty = 0.0
                if bad:
                    penalty += 5000.0
                z = self.w.point_in_zone(ex, ey, self.w.tick + 1)
                if z is not None:
                    penalty += 2000.0 + 5.0 * (z["radius"] - dist(ex, ey, z["x"], z["y"]))
                options.append((penalty + dist(ex, ey, nx, ny) + 0.5 * cost, i, frac, cx, cy, ex, ey, cost, bad))
        options.sort()
        for opt in options[:10]:
            _, _, _, cx, cy, ex, ey, cost, bad = opt
            if battery - cost >= self.home_cost(ex, ey, payload, spec, 1) + self.p.shield_reserve:
                if bad and self.w.point_in_zone(x, y, self.w.tick) is None:
                    return None
                return cx, cy
        return None


class SkyFleetController:
    """Value-rate dispatcher behind a simulation-checked safety shield."""

    def __init__(self, config: dict) -> None:
        self.p = PARAMS
        self.hubs = {h["id"]: dict(h) for h in config["hubs"]}
        self.specs = {k: dict(v) for k, v in config.get("drone_specs", DRONE_SPECS).items()}
        self.zones_info = {z["id"]: dict(z) for z in config.get("initial_recon_zones", [])}
        self.plans: dict = {}
        self.recharge: dict = {}
        self.demand = {hid: 0.0 for hid in self.hubs}
        self.seen: dict = {}
        self.fallbacks = 0

    # ------------------------------------------------------------------ draft
    def select_fleet(self, config: dict) -> list:
        """Heavy share for payload coverage, a few Scouts for reach, Runners for the rest."""
        p = PARAMS
        budget = int(config["fleet_budget"])
        size = int(config["max_fleet_size"])
        cost = {k: int(v["cost"]) for k, v in self.specs.items()}
        heavy = p.heavies if p.heavies >= 0 else max(1, int(budget * p.heavy_share / cost["HEAVY"] + 0.5))
        heavy = min(heavy, budget // cost["HEAVY"], size)
        rest = budget - heavy * cost["HEAVY"]
        scouts = p.scouts if p.scouts >= 0 else int(rest * p.scout_share / cost["SCOUT"] + 0.5)
        best = None
        for s in range(0, min(rest // cost["SCOUT"], size - heavy) + 1):
            r = min((rest - s * cost["SCOUT"]) // cost["RUNNER"], size - heavy - s)
            waste = rest - s * cost["SCOUT"] - r * cost["RUNNER"]
            key = (abs(s - scouts) * 45 + waste, s)
            if best is None or key < best[0]:
                best = (key, s, r)
        classes = ["HEAVY"] * heavy
        if best is not None:
            classes += ["RUNNER"] * best[2] + ["SCOUT"] * best[1]
        if not classes:
            classes = ["SCOUT"]

        def centrality(h: dict) -> float:
            return sum(dist(h["x"], h["y"], o["x"], o["y"]) for o in self.hubs.values())

        ranked = sorted(self.hubs.values(), key=lambda h: (-h["charge_pads"], centrality(h), h["id"]))
        slots = []
        for level in range(14):
            for h in ranked:
                if level < h["charge_pads"]:
                    slots.append(h["id"])
        while len(slots) < len(classes):
            slots.append(ranked[len(slots) % len(ranked)]["id"])
        return [{"drone_class": c, "home_hub": slots[i]} for i, c in enumerate(classes)]

    # ----------------------------------------------------------------- planner
    def leg(self, x: float, y: float, gx: float, gy: float, stop: float, spec: dict,
            payload: float, start: int) -> tuple:
        """Analytic (ticks, battery) estimate of a leg starting `start` ticks from now."""
        w = self.world
        d = dist(x, y, gx, gy)
        if d <= stop:
            return 0, 0.0
        ux, uy = (gx - x) / d, (gy - y) / d
        travel = d - stop
        wx, wy = w.drift(w.tick + start + int(travel / spec["max_speed"] / 2))
        along, cross = wx * ux + wy * uy, wx * uy - wy * ux
        speed = spec["max_speed"]
        progress = max(4.0, along + math.sqrt(max(0.0, speed * speed - cross * cross)))
        ex, ey = x + ux * travel, y + uy * travel
        per_tick = spec["base_drain"] + 0.12 * payload
        ticks = travel / progress
        battery = math.ceil(ticks - 0.02) * per_tick + 0.035 * travel
        mid = start + int(ticks / 2)
        for sx, sy, r in w.storms_at(mid):
            c = chord(x, y, ex, ey, sx, sy, r)
            if c > 0.0:
                around = 2.0 * r * math.asin(min(1.0, c / (2.0 * r))) - c
                if dist(gx, gy, sx, sy) > r and around + 12.0 < self.p.storm_detour * c:
                    ticks += (around + 12.0) / progress
                    battery += (around + 12.0) * (per_tick / progress + 0.035)
                else:
                    crawl = 0.55 * speed
                    slow_progress = max(3.0, along + math.sqrt(max(0.0, crawl * crawl - cross * cross)))
                    slow = c / slow_progress
                    ticks += slow - c / progress
                    battery += 2.4 * (slow + 1.0) * (per_tick + 0.035 * slow_progress) - (c / progress) * per_tick - 0.035 * c
        for z in w.zones_blocking(w.tick + start, w.tick + start + int(ticks) + 1):
            r = z["radius"] + self.p.nfz_margin
            c = chord(x, y, ex, ey, z["x"], z["y"], r)
            if c > 0.0:
                around = 2.0 * r * math.asin(min(1.0, c / (2.0 * r))) - c + 15.0
                ticks += around / progress
                battery += around * (per_tick / progress + 0.035)
        return int(math.ceil(ticks - 0.02)), battery

    def drop_wait(self, o: dict, arrive: int) -> int:
        """Ticks lost because the drop point sits in a closed zone."""
        z = self.world.point_in_zone(o["x"], o["y"], arrive, margin=-DROP_STOP + 1.0)
        return 0 if z is None else int(z["end_tick"]) + 1 - arrive

    def order_gain(self, o: dict, deliver: int, loaded: int) -> float:
        if deliver > o["expire_tick"] or deliver >= self.world.max_ticks:
            return 0.0
        value = o["base_reward"] * PRIORITY.get(o["priority"], 1.0)
        first = o["first_loaded_tick"] if o.get("first_loaded_tick") is not None else loaded
        fresh = 1.0
        if o.get("perishable"):
            fresh = max(0.35, 1.0 - o.get("decay_rate", 0.0) * (deliver - first))
        p = self.p
        deadline = o["deadline_tick"]
        if deliver <= deadline - p.deadline_margin:
            gain = p.ontime_value
            if o["priority"] != "STANDARD":
                span = max(1, deadline - o["spawn_tick"])
                gain += p.early_value * max(0.0, (deadline - deliver) / span)
        elif deliver <= deadline:
            gain = 0.5 * (p.ontime_value + p.late_value)
        else:
            gain = p.late_value
        return gain * value * fresh

    def run_stops(self, x: float, y: float, spec: dict, stops: list, start: int, loaded: int) -> tuple:
        """Deliver `stops` in order: (gain, ticks, battery, last_x, last_y, on_count)."""
        payload = sum(o["weight"] for o in stops)
        t, used, gain, count = start, 0.0, 0.0, 0
        for o in stops:
            n, b = self.leg(x, y, o["x"], o["y"], DROP_STOP, spec, payload, t)
            if n:
                d = dist(x, y, o["x"], o["y"])
                x = o["x"] - (o["x"] - x) / d * DROP_STOP
                y = o["y"] - (o["y"] - y) / d * DROP_STOP
            t += n
            t += self.drop_wait(o, self.world.tick + t)
            g = self.order_gain(o, self.world.tick + t, loaded)
            gain += g
            count += 1 if g > 0 else 0
            used += b + 0.3
            payload -= o["weight"]
            t += 1
        return gain, t, used, x, y, count

    def return_leg(self, x: float, y: float, spec: dict, start: int) -> tuple:
        """(ticks, battery) from the last drop to the most convenient hub."""
        best = None
        for hid in sorted(self.world.hubs):
            h = self.world.hubs[hid]
            n, b = self.leg(x, y, h["x"], h["y"], HUB_STOP, spec, 0.0, start)
            if self.world.point_in_zone(h["x"], h["y"], self.world.tick + start + n):
                n, b = n + 20, b + 20.0
            if best is None or (b, n) < (best[1], best[0]):
                best = (n, b)
        return best

    def rate(self, gain: float, ticks: float, battery: float) -> float:
        p = self.p
        return gain / (max(1.0, ticks + p.energy_weight * battery) + p.tick_bias) ** p.tick_power

    def best_mission(self, drone: dict, spec: dict, pool: dict, pads: dict):
        """Best (rate, hub, orders, needed battery) for an empty drone."""
        w, p = self.world, self.p
        x, y, battery = drone["x"], drone["y"], drone["battery"]
        did = drone["id"]
        plan = self.plans.get(did)
        best = None
        for hid in sorted(pool):
            orders = [o for o in pool[hid] if o["weight"] <= spec["max_payload"] + 1e-9]
            if not orders:
                continue
            h = w.hubs[hid]
            to_n, to_b = self.leg(x, y, h["x"], h["y"], HUB_STOP, spec, 0.0, 0)
            if to_b + p.shield_reserve + 1.0 > battery and to_b > 0:
                continue
            if to_n and w.point_in_zone(h["x"], h["y"], w.tick + to_n):
                continue
            at_hub_battery = battery - to_b
            hx, hy = x, y
            if to_n:
                d = dist(x, y, h["x"], h["y"])
                hx, hy = h["x"] - (h["x"] - x) / d * HUB_STOP, h["y"] - (h["y"] - y) / d * HUB_STOP
            if w.point_in_zone(hx, hy, w.tick + to_n + 1) or w.point_in_zone(hx, hy, w.tick + to_n + 2):
                continue

            def singles(o: dict) -> float:
                leg_d = dist(hx, hy, o["x"], o["y"])
                return self.order_gain(o, w.tick + to_n + 1 + int(leg_d / spec["max_speed"]) + 1, w.tick + to_n) / (leg_d / spec["max_speed"] + 3.0)

            scored = sorted(((-singles(o), o["id"], o) for o in orders))
            candidates = [o for s, _, o in scored[: p.batch_pool] if s < 0]

            def evaluate(stops: list):
                need_est = None
                charge = 0
                for _ in range(2):
                    start = to_n + charge + 1
                    gain, end_t, used, lx, ly, count = self.run_stops(hx, hy, spec, stops, start, w.tick + to_n + charge)
                    rn, rb = self.return_leg(lx, ly, spec, end_t)
                    need = used + rb + p.reserve
                    if need > spec["max_battery"]:
                        return None
                    short = need - at_hub_battery
                    want = 0
                    if short > 0:
                        want = int(math.ceil(short / CHARGE_RATE)) + w.power_delay(hid, w.tick + to_n)
                        if pads.get(hid, 0) >= h["charge_pads"]:
                            want += 4
                    need_est = need
                    if want == charge:
                        break
                    charge = want
                if count < len(stops):
                    return None
                ticks = end_t + p.return_weight * rn
                bonus = 1.0
                if spec["max_payload"] > 10.0 and any(o["weight"] > 7.5 for o in stops):
                    bonus += p.pair_bonus
                return self.rate(gain, ticks, used + to_b + p.return_weight * rb) * bonus, need_est

            tried: dict = {}
            for seed in candidates[: p.seeds]:
                stops = [seed]
                res = evaluate(stops)
                if res is None:
                    continue
                load = seed["weight"]
                improved = True
                while improved and len(stops) < p.max_batch:
                    improved = False
                    choice = None
                    for o in candidates:
                        if o in stops or load + o["weight"] > spec["max_payload"] + 1e-9:
                            continue
                        trial = None
                        extra_best = None
                        for i in range(len(stops) + 1):
                            a = (hx, hy) if i == 0 else (stops[i - 1]["x"], stops[i - 1]["y"])
                            extra = dist(a[0], a[1], o["x"], o["y"])
                            if i < len(stops):
                                extra += dist(o["x"], o["y"], stops[i]["x"], stops[i]["y"]) - dist(a[0], a[1], stops[i]["x"], stops[i]["y"])
                            if extra_best is None or extra < extra_best:
                                extra_best, trial = extra, stops[:i] + [o] + stops[i:]
                        if extra_best > 330.0:
                            continue
                        key = tuple(s["id"] for s in trial)
                        if key not in tried:
                            tried[key] = evaluate(trial)
                        r2 = tried[key]
                        if r2 is not None and r2[0] > res[0] and (choice is None or r2[0] > choice[0][0]):
                            choice = (r2, trial, o["weight"])
                    if choice is not None:
                        res, stops = choice[0], choice[1]
                        load += choice[2]
                        improved = True
                rank = res[0]
                if plan and plan[0] == "haul" and plan[1] == hid and plan[2] in [s["id"] for s in stops]:
                    rank *= p.keep_bonus
                if best is None or rank > best[0]:
                    best = (rank, hid, stops, res[1], seed["id"])
        return best

    def scan_mission(self, drone: dict, spec: dict, zone: dict):
        """Value rate of flying close enough to a recon centre to scan it."""
        w, p = self.world, self.p
        sensor = drone["sensor_radius"]
        n, b = self.leg(drone["x"], drone["y"], zone["x"], zone["y"], sensor * 0.9, spec, drone["payload_weight"], 0)
        if w.tick + n > zone["expire_tick"] or w.tick + n > w.max_ticks - 35:
            return None
        rn, rb = self.return_leg(zone["x"], zone["y"], spec, n)
        if b + 0.6 * rb + p.reserve > drone["battery"]:
            return None
        gain = zone.get("hidden_order_count", 0) * p.hidden_value * p.ontime_value * p.scan_value
        return self.rate(gain, n + 1.0, b)

    # -------------------------------------------------------------- execution
    def move(self, drone: dict, spec: dict, gx: float, gy: float, stop: float, label: str) -> dict:
        nav = self.nav
        tx, ty = nav.aim(drone["x"], drone["y"], gx, gy, stop, spec)
        safe = nav.safe_move(drone, spec, tx, ty)
        if safe is not None:
            x, y = drone["x"], drone["y"]
            if nav.waypoint(x, y, gx, gy, spec["max_speed"]) != (gx, gy):
                zones = self.world.zones_blocking(self.world.tick, self.world.tick + 14)
                nfz = any(chord(x, y, gx, gy, z["x"], z["y"], z["radius"] + self.p.nfz_margin) > 0 for z in zones)
                label = "dodge_nfz" if nfz else "dodge_storm"
            return {"type": "MOVE", "drone_id": drone["id"], "x": safe[0], "y": safe[1], "debug_label": label}
        return self.retreat(drone, spec, "shield")

    def retreat(self, drone: dict, spec: dict, why: str) -> dict:
        """Cheapest way to a hub, preferring powered hubs that are not closed."""
        w, nav = self.world, self.nav
        did = drone["id"]
        here = self.docked(drone)
        if here is not None:
            return self.charge(drone, here, why)
        options = []
        for hid in sorted(w.hubs):
            h = w.hubs[hid]
            res = nav.rollout(drone["x"], drone["y"], drone["payload_weight"], spec, h["x"], h["y"], HUB_STOP)
            if res is None:
                continue
            n, b = res
            bad = 0
            if b + 0.5 > drone["battery"]:
                bad = 3
            elif w.point_in_zone(h["x"], h["y"], w.tick + n):
                bad = 2
            elif w.in_outage(hid, w.tick + n):
                bad = 1
            options.append((bad, b, hid, h))
        self.recharge[did] = True
        if not options:
            h = min(w.hubs.values(), key=lambda o: (dist(drone["x"], drone["y"], o["x"], o["y"]), o["id"]))
        else:
            h = min(options, key=lambda o: o[:3])[3]
        tx, ty = nav.aim(drone["x"], drone["y"], h["x"], h["y"], HUB_STOP, spec)
        safe = nav.safe_move(drone, spec, tx, ty)
        if safe is None:
            _, _, drain, hit = nav.simulate(drone["x"], drone["y"], drone["payload_weight"], spec, tx, ty)
            if drain + 0.05 > drone["battery"] or (hit and w.point_in_zone(drone["x"], drone["y"], w.tick) is None):
                return {"type": "IDLE", "drone_id": did, "debug_label": "hold"}
            safe = (tx, ty)
        return {"type": "MOVE", "drone_id": did, "x": safe[0], "y": safe[1], "debug_label": why}

    def docked(self, drone: dict):
        for hid in sorted(self.world.hubs):
            h = self.world.hubs[hid]
            if dist(drone["x"], drone["y"], h["x"], h["y"]) <= 24.9:
                return h
        return None

    def charge(self, drone: dict, hub: dict, label: str) -> dict:
        did = drone["id"]
        if drone["battery"] >= drone["max_battery"] - 0.01 or self.world.in_outage(hub["id"], self.world.tick):
            return {"type": "IDLE", "drone_id": did, "debug_label": "wait_" + label[:20]}
        return {"type": "CHARGE", "drone_id": did, "hub_id": hub["id"], "debug_label": label}

    def carry(self, drone: dict, spec: dict, orders: dict) -> dict:
        """Act for a drone with cargo: deliver, or recharge on the way."""
        w, p = self.world, self.p
        did = drone["id"]
        x, y = drone["x"], drone["y"]
        remaining = [orders[i] for i in drone["cargo"] if i in orders]
        stops: list = []
        px, py = x, y
        while remaining:
            best = None
            for o in remaining:
                trial_stops = stops + [o]
                trial_stops += sorted((r for r in remaining if r is not o), key=lambda r: (dist(o["x"], o["y"], r["x"], r["y"]), r["id"]))
                gain, end_t, _, _, _, _ = self.run_stops(x, y, spec, trial_stops, 0, w.tick)
                key = (-self.rate(gain, end_t, 0.0), dist(px, py, o["x"], o["y"]), o["id"])
                if best is None or key < best[0]:
                    best = (key, o)
            stops.append(best[1])
            remaining.remove(best[1])
            px, py = best[1]["x"], best[1]["y"]
        if not stops:
            return self.retreat(drone, spec, "no_stops")

        here = self.docked(drone)
        shut = here is not None and (w.point_in_zone(x, y, w.tick) or w.point_in_zone(x, y, w.tick + 1))
        for o in stops:
            if dist(x, y, o["x"], o["y"]) <= 19.9 and w.point_in_zone(o["x"] if here else x, o["y"] if here else y, w.tick) is None:
                cost = 0.0 if here else 0.3 * (2.4 if any(dist(x, y, sx, sy) <= r + 0.05 for sx, sy, r in w.storms_at(0)) else 1.0)
                if cost <= drone["battery"] - 0.05 and (here or drone["battery"] - cost >= self.nav.home_cost(x, y, drone["payload_weight"] - o["weight"], spec, 1) + 0.5):
                    return {"type": "DELIVER", "drone_id": did, "order_id": o["id"], "debug_label": "deliver"}

        if shut:
            return self.charge(drone, here, "nfz_shelter")
        target = stops[0]
        n, b = self.leg(x, y, target["x"], target["y"], DROP_STOP, spec, drone["payload_weight"], 0)
        _, rb = self.return_leg(target["x"], target["y"], spec, n + 1)
        need = b + rb + p.shield_reserve + 1.0
        flight = self.nav.rollout(x, y, drone["payload_weight"], spec, target["x"], target["y"], DROP_STOP)
        if flight is not None:
            home = self.nav.home_cost(target["x"], target["y"], drone["payload_weight"] - target["weight"], spec, flight[0] + 1)
            need = max(need, flight[1] + min(home, spec["max_battery"]) + p.shield_reserve + 1.0)
        if here is not None and need > drone["max_battery"]:
            return self.charge(drone, here, "storm_wait")
        if here is not None and drone["battery"] < min(need + 6.0, drone["max_battery"] - 0.5):
            return self.charge(drone, here, "carry_charge")
        if drone["battery"] < need and here is None:
            return self.retreat(drone, spec, "carry_refuel")

        wait = self.drop_wait(target, w.tick + n)
        if wait > 0:
            if here is not None:
                return self.charge(drone, here, "nfz_wait")
            z = w.point_in_zone(target["x"], target["y"], w.tick + n, margin=-DROP_STOP + 1.0)
            if z is not None and dist(x, y, z["x"], z["y"]) <= z["radius"] + 2.0 * spec["max_speed"]:
                return self.retreat(drone, spec, "nfz_wait")
        return self.move(drone, spec, target["x"], target["y"], DROP_STOP, "to_drop")

    def stage(self, drone: dict, spec: dict, pads: dict) -> dict:
        """No mission: top up at a hub near expected demand."""
        w, p = self.world, self.p
        here = self.docked(drone)
        if here is not None and drone["battery"] < p.top_up * drone["max_battery"]:
            if not w.in_outage(here["id"], w.tick) and pads.get(here["id"], 0) < here["charge_pads"]:
                pads[here["id"]] = pads.get(here["id"], 0) + 1
                return self.charge(drone, here, "top_up")
        total = sum(self.demand.values()) or 1.0
        options = []
        for hid in sorted(w.hubs):
            h = w.hubs[hid]
            n, b = self.leg(drone["x"], drone["y"], h["x"], h["y"], HUB_STOP, spec, 0.0, 0)
            if b + p.reserve > drone["battery"] and b > 0:
                continue
            if n and w.point_in_zone(h["x"], h["y"], w.tick + n):
                continue
            score = (0.3 + p.stage_weight * self.demand[hid] / total) / (4.0 + n)
            if w.point_in_zone(h["x"], h["y"], w.tick + n) or w.in_outage(hid, w.tick + n):
                score *= 0.2
            if pads.get(hid, 0) >= h["charge_pads"]:
                score *= 0.6
            options.append((-score, hid, h))
        if not options:
            return self.retreat(drone, spec, "low")
        h = min(options, key=lambda o: o[:2])[2]
        if here is not None and h["id"] == here["id"]:
            return {"type": "IDLE", "drone_id": drone["id"], "debug_label": "standby"}
        if here is not None and (w.point_in_zone(drone["x"], drone["y"], w.tick) or w.point_in_zone(drone["x"], drone["y"], w.tick + 1)):
            return {"type": "IDLE", "drone_id": drone["id"], "debug_label": "nfz_shelter"}
        return self.move(drone, spec, h["x"], h["y"], HUB_STOP, "stage")

    # ----------------------------------------------------------------- decide
    def decide(self, state: dict) -> list:
        self.world = w = World(state, self.hubs)
        self.nav = Navigator(w, self.p)
        orders = {o["id"]: o for o in state["orders"]}
        for oid in sorted(orders):
            if oid not in self.seen:
                o = orders[oid]
                self.seen[oid] = True
                self.demand[o["origin_hub_id"]] += o["base_reward"] * PRIORITY.get(o["priority"], 1.0)
        for hid in self.demand:
            self.demand[hid] *= 0.97

        drones = [d for d in state["drones"] if not d["crashed"]]
        actions: dict = {}
        pads: dict = {}
        free = []
        for d in drones:
            spec = self.specs[d["drone_class"]]
            here = self.docked(d)
            if self.recharge.get(d["id"]) and here is not None:
                if d["battery"] >= 0.75 * d["max_battery"]:
                    self.recharge[d["id"]] = False
            if d["cargo"]:
                self.plans.pop(d["id"], None)
                try:
                    actions[d["id"]] = self.carry(d, spec, orders)
                except Exception:
                    actions[d["id"]] = self.fallback(d, spec)
                if actions[d["id"]]["type"] == "CHARGE":
                    pads[here["id"]] = pads.get(here["id"], 0) + 1
            else:
                free.append(d)

        pool: dict = {}
        for oid in sorted(orders):
            o = orders[oid]
            if o["status"] == "AVAILABLE" and o["hub_id"] in w.hubs:
                pool.setdefault(o["hub_id"], []).append(o)
        zones = {z["id"]: z for z in state.get("recon_zones", [])}
        try:
            self.dispatch(free, pool, zones, pads, actions)
        except Exception:
            self.fallbacks += 1
        for d in free:
            if d["id"] not in actions:
                spec = self.specs[d["drone_class"]]
                try:
                    actions[d["id"]] = self.stage(d, spec, pads)
                except Exception:
                    actions[d["id"]] = self.fallback(d, spec)
        return [actions[d["id"]] for d in drones]

    def fallback(self, drone: dict, spec: dict) -> dict:
        self.fallbacks += 1
        try:
            return self.retreat(drone, spec, "fallback%d" % self.fallbacks)
        except Exception:
            return {"type": "IDLE", "drone_id": drone["id"], "debug_label": "fallback_idle"}

    def dispatch(self, free: list, pool: dict, zones: dict, pads: dict, actions: dict) -> None:
        """Greedy joint assignment: repeatedly commit the best (drone, mission) pair."""
        waiting = [d for d in free if not self.recharge.get(d["id"])]
        cache: dict = {}
        open_zones = dict(zones)
        while waiting:
            best = None
            for d in waiting:
                spec = self.specs[d["drone_class"]]
                did = d["id"]
                if did not in cache:
                    cache[did] = self.best_mission(d, spec, pool, pads)
                m = cache[did]
                if m is not None:
                    if best is None or m[0] > best[0]:
                        best = (m[0], did, d, "haul", m)
                for zid in sorted(open_zones):
                    r = self.scan_mission(d, spec, open_zones[zid])
                    if r is not None and (best is None or r > best[0]):
                        best = (r, did, d, "scan", open_zones[zid])
            if best is None:
                break
            _, did, d, kind, m = best
            spec = self.specs[d["drone_class"]]
            waiting.remove(d)
            if kind == "scan":
                open_zones.pop(m["id"])
                self.plans[did] = ("scan", m["id"], None)
                actions[did] = self.move(d, spec, m["x"], m["y"], d["sensor_radius"] * 0.9, "rz_scan")
                continue
            _, hid, stops, need, seed_id = m
            self.plans[did] = ("haul", hid, seed_id)
            hub = self.world.hubs[hid]
            taken = [s["id"] for s in stops]
            pool[hid] = [o for o in pool[hid] if o["id"] not in taken]
            for other in waiting:
                c = cache.get(other["id"])
                if c is not None and any(s["id"] in taken for s in c[2]):
                    del cache[other["id"]]
            here = self.docked(d)
            if here is not None and here["id"] == hid:
                short = need - d["battery"]
                if short > 0.01 and not self.world.in_outage(hid, self.world.tick):
                    pads[hid] = pads.get(hid, 0) + 1
                    actions[did] = self.charge(d, here, "charge_for_run")
                elif short > 0.01:
                    actions[did] = {"type": "IDLE", "drone_id": did, "debug_label": "blackout_wait"}
                else:
                    label = "load_x%d" % len(stops)
                    if any(s["priority"] == "CRITICAL" for s in stops):
                        label = "load_critical_x%d" % len(stops)
                    actions[did] = {"type": "LOAD", "drone_id": did, "hub_id": hid, "order_ids": taken, "debug_label": label}
            elif here is not None and (self.world.point_in_zone(d["x"], d["y"], self.world.tick) or self.world.point_in_zone(d["x"], d["y"], self.world.tick + 1)):
                actions[did] = {"type": "IDLE", "drone_id": did, "debug_label": "nfz_shelter"}
            else:
                actions[did] = self.move(d, spec, hub["x"], hub["y"], HUB_STOP, "to_hub")
        for d in free:
            did = d["id"]
            if did in actions:
                continue
            if self.recharge.get(did):
                actions[did] = self.retreat(d, self.specs[d["drone_class"]], "recharge")
            else:
                self.plans.pop(did, None)
