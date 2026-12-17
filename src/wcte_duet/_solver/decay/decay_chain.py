"""Complete visible track alternatives, without relying on an existing corner.

For each possible ending muon range, two-body kinematics restrict the pion
rapidity at the common point. Fit the slowing upstream and downstream arms
with the same measured exposure and diffusion model. Include the probability
of not hitting a PMT. No generated beam spectrum, labels or tag decisions.
"""

from ..tracks.natural_jump import Trajectory, basis, initial, water, N, H, PORT, GAIN, DSP, np
from .two_body_flight import PION, MU, lookup, theta
from scipy.special import logsumexp
from functools import lru_cache


@lru_cache(4)
def material(m):
    r, k, s = lookup(m)
    return r, k, theta(m, k), np.r_[0.0, np.cumsum(np.diff(r) * 0.5 * (s[1:] + s[:-1]))]


def decay(mr, u):
    # y_pi is confined to y_mu +/- log(m_pi / m_mu). cos(angle)
    # follows directly from (P_pi - P_mu)^2 = 0.
    r, k, *_ = material(MU)
    b = np.arccosh(1.0 + np.interp(mr, r, k) / MU)
    a = b + u * np.log(PION / MU)
    E = PION * np.cosh(a)
    D = MU * np.cosh(b)
    c = (E * D - 0.5 * (PION**2 + MU**2)) / (PION * MU * np.sinh(a) * np.sinh(b))
    return E - PION, D - MU, np.arccos(np.clip(c, -1.0, 1.0))


def law(M, j, mode, param):
    L = M.knots[j]
    right = M.R - L
    pi, pk, po, pv = material(PION)
    if mode == "decay":
        child = MU
        ki, ko, turn = decay(right, param)
    else:
        child = PION
        ko = np.interp(right, pi, pk)
        ki = ko + param
        turn = 0.0
    if ki < pk[0]:
        return
    rem = np.interp(ki, pk, pi)
    r, k, o, v = material(child)
    z = M.ds * (np.arange(M.k) + 0.5) - L
    opening = np.where(z < 0.0, np.interp(rem - z, pi, po), np.interp(right - z, r, o))
    edge = M.R / M.d * np.arange(M.d + 1) - L
    total = np.interp(rem - np.minimum(0.0, edge), pi, pv) - np.interp(rem, pi, pv)
    total += np.interp(right - np.maximum(0.0, edge), r, v)
    power = np.maximum(-np.diff(total), 1.0e-10)
    return dict(
        ki=ki,
        ko=ko,
        turn=turn,
        j=int(j),
        depth=L,
        after=right,
        param=param,
        mode=mode,
        incoming=theta(PION, ki),
        outgoing=theta(child, ko),
        opening=opening,
        power=power,
    )


def offsets(tangent, ang, phi):
    # Direction in the orthonormal tangent frame. The physical kink, not
    # its lab x-y projection, is fixed by four-momentum conservation.
    x, y = tangent
    a = np.array([x, y, 1.0])
    a /= np.linalg.norm(a)
    b = np.array([1.0, 0.0, -x])
    b /= np.linalg.norm(b)
    u = a * np.cos(ang) + np.sin(ang) * (np.cos(phi) * b + np.sin(phi) * np.cross(a, b))
    if u[2] <= 0.05:
        return np.array([20.0, 20.0])
    return u[:2] / u[2] - tangent


class Path(Trajectory):
    def setup(self, desc, phi):
        j = desc["j"]
        power = desc["power"]
        self.opening = desc["opening"]
        self.sig = np.r_[np.repeat(np.r_[3.0, 0.03, np.sqrt(power)], 2), 0.008]
        self.w2 = (
            0.020**2
            + 0.25
            * power[
                np.minimum(self.d - 1, ((np.arange(self.k) + 0.5) * self.d / self.k).astype(int))
            ]
        )
        self.j = j
        self.decay = desc["mode"] == "decay"
        if self.decay:
            self.phi = phi
            self.turn = desc["turn"]
        else:
            a = 4 + 2 * j
            self.sig[a : a + 2] = np.hypot(self.sig[a : a + 2], 0.12)

    def frame(self, b):
        if self.decay:
            b = b.copy()
            i = self.j + 2
            b[i] += offsets(b[1:i].sum(0), self.turn, self.phi)
        return super().frame(b)

    def jac(self, field):
        J = super().jac(field)
        if self.decay:
            j = self.j
            a = 4 + 2 * j
            u = field[-1][self.cut[j] - 1]
            t = u[:2] / u[2]
            d = 1.0e-5 * np.eye(2)
            G = np.stack(
                [
                    (offsets(t + h, self.turn, self.phi) - offsets(t - h, self.turn, self.phi))
                    / (2.0e-5)
                    for h in d
                ],
                axis=1,
            )
            J[:, 2:a] += np.tile(J[:, a : a + 2] @ G, j + 1)
        return J


def linearize(M, root, y):
    # Fisher profile on the full vector of layer opening angles, plus
    # the measured x,y kicks. Their joint quadratic form is small.
    state = root["data"]
    H = root["mat"]
    idx, pm, g, rate, iv, r, c, xyz, direction = state
    J = M.jac(state) * M.sig
    amp = root["amp"]
    v = root["v"]
    U = np.zeros((len(y), M.k))
    U[pm, idx] = amp * rate * (g * iv + 1.0 / np.tan(M.opening[idx]))
    A = np.column_stack([J * amp, root["signal"] / amp, basis("pion", y)])
    B = (A.T / (DSP * v)) @ U
    inv = np.linalg.inv(H)
    W = inv @ B
    V = (U.T / (DSP * v)) @ U - B.T @ W
    # Profile nuisance variables in a local normal approximation. Keep
    # both angular modes even for a knot with a nearly zero impulse.
    G = U.T @ (y / v - 1.0) / DSP
    return inv, W, V, G


def rank(M, root, y):
    C, W, V, G = linearize(M, root, y)
    w = root["w"]
    m = len(M.sig)
    phases = np.arange(16) * (2.0 * np.pi / 16)
    unit = np.column_stack((np.cos(phases), np.sin(phases)))
    for j in range(M.d):
        k = 4 + 2 * j
        ix = slice(k, k + 2)
        sig = M.sig[ix]
        A = np.eye(2) - C[ix, ix]
        for mode, grid in [
            ("decay", [-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9]),
            ("scatter", [0.0, 7.5, 15.0, 30.0, 60.0, 120.0]),
        ]:
            for p in grid:
                d = law(M, j, mode, p)
                if d is None:
                    continue
                change = d["opening"] - M.opening
                z = w - W @ change
                score = (G - 0.5 * V @ change) @ change
                if mode == "decay":
                    rot = unit * np.tan(d["turn"]) / sig
                    likelihood = (rot * z[ix]).sum(1) - 0.5 * ((rot @ A) * rot).sum(1)
                    b = int(np.argmax(likelihood))
                    mu = rot[b]
                    phi = phases[b]
                    score += logsumexp(likelihood) - np.log(len(phases))
                    add = mu
                else:
                    B = 0.12 / sig
                    T = np.eye(2) + A * np.outer(B, B)
                    h = z[ix] * B
                    v = np.linalg.solve(T, h)
                    score += 0.5 * (h @ v - np.linalg.slogdet(T)[1])
                    mu = B * v
                    phi = None
                    add = 0.0
                x = z + C[:, ix] @ mu
                x[ix] -= add
                x[:m] *= M.sig
                if (
                    np.linalg.norm(x[2:4]) > 0.14
                    or abs(x[m - 1]) > 0.035
                    or np.max(abs(x[4 : m - 1])) > 0.48
                ):
                    x = root["point"].copy()
                    if mode == "decay":
                        x[ix] -= mu * sig
                x[-3:] = np.clip(x[-3:], [0.8, 0.008, 0.0], [1.2, 1.0, 1.5])
                yield score, d, phi, x


def optimize(M, root, y, X, choices, mode, count):
    trials = sorted([a for a in choices if a[1]["mode"] == mode], key=lambda z: -z[0])
    if not trials:
        return
    taken = set()
    todo = []
    for a in trials:
        j = a[1]["j"]
        if j in taken:
            continue
        taken.add(j)
        todo.append(a)
        if len(todo) == count:
            break
    for a in trials[1:]:
        if all(
            t[1]["j"] != a[1]["j"]
            or abs(t[1]["param"] - a[1]["param"]) >= (0.45 if mode == "decay" else 15.0)
            for t in todo
        ):
            todo.append(a)
            break
    best = None

    def trial(z):
        linear, d, phi, x = z
        M.setup(d, phi)
        v = M.optimize(y, X, M.sig, x, steps=8)
        return v["score"], v, z

    best = max(map(trial, todo), key=lambda h: h[0])
    if mode == "decay":
        _, v, (linear, d, phi, x) = best
        # Refit on either side of the best azimuth. Integrate the likelihood
        # in this direction using the local curvature at the sampled peak.
        a = np.pi / 8
        extra = [trial((linear, d, phi + p, v["point"])) for p in (-a / 2.0, a / 2.0)]
        width = max(0.0, 2 * best[0] - sum(t[0] for t in extra)) / (a / 2.0) ** 2
        best = max([best] + extra, key=lambda h: h[0])
        phase_cost = 0.5 * np.log1p(2.0 * np.pi * width)
    else:
        phase_cost = 0.0
    score, v, (linear, d, phi, x) = best
    choice = {k: t for k, t in d.items() if k not in ("opening", "power")}
    choice.update(
        phi=phi,
        linear=linear,
        phase_cost=phase_cost,
        trials=len(todo),
        score=score,
        peak=v["peak"],
        evidence=score - phase_cost - np.log(len(trials)),
        gain=score - root["score"],
        cost=v["cost"],
    )
    return choice, v, d


def summarize(M, y, fit, ref, ids):
    choice, v, d = fit
    idx, pm, g, rate, iv, r, c, xyz, direction = v["data"]
    n = len(y)
    j = choice["j"]
    ii = M.cut[j]
    before = idx < ii

    def prob(mask):
        return v["amp"] * np.bincount(pm[mask], weights=rate[mask], minlength=n) / v["v"]

    eligible = d["opening"][idx] >= theta(PION, material(PION)[1][0] + 30.0)
    if d["mode"] == "decay":
        eligible = np.where(
            before, eligible, d["opening"][idx] >= theta(MU, material(MU)[1][0] + 30.0)
        )
    P = np.column_stack(
        [prob(t) for t in (before, ~before, before & eligible, (~before) & eligible)]
    )
    assert np.allclose(P[:, :2].sum(1), v["signal"] / v["v"])
    q = y @ P
    support = np.minimum(y[:, None] * P, 1.0).sum(0)
    x = direction[ii - 1]
    z = direction[ii]
    turn = np.arccos(np.clip(x @ z, -1.0, 1.0))
    vertex = xyz[ii] + PORT - 0.5 * M.ds * z
    invalid = np.max((xyz + PORT) @ N.T - H)
    modules = np.empty(n, int)
    keys = np.flatnonzero(M.rev >= 0)
    modules[M.rev[keys]] = keys // 100

    def held(base):
        t = v["v"]
        a = base["v"]
        dl = (y * np.log(t / a) + a - t) / DSP
        major = np.bincount(modules, weights=dl).max()
        return float(dl.sum() - major), float(major)

    left, major = held(ref)
    choice.update(
        effective=support.tolist(),
        charge=q.tolist(),
        angle=np.degrees(turn),
        vertex=vertex.tolist(),
        amp=v["amp"],
        adj_in=np.degrees(d["incoming"] + v["point"][-4]),
        adj_out=np.degrees(d["outgoing"] + v["point"][-4]),
        shift=np.degrees(v["point"][-4]),
        primary=x.tolist(),
        secondary=z.tolist(),
        outside=invalid,
        coverage=q[:2].sum() / y.sum(),
        held=left,
        major=major,
    )
    return choice, P[M.rev[ids]]


def examine(R, y, ids, count=3):
    X = basis("pion", y)
    M = Trajectory("pion", R)
    root = M.optimize(y, X, M.sig)
    choices = list(rank(M, root, y))
    Z = Path("pion", R)
    fits = {mode: optimize(Z, root, y, X, choices, mode, count) for mode in ["decay", "scatter"]}
    if not all(fits.values()):
        return
    note = dict(
        length=R,
        score=root["score"],
        peak=root["peak"],
        cost=root["cost"],
        n=M.d,
        smooth_coverage=(root["signal"] / root["v"]) @ y / y.sum(),
        observed=y.sum(),
    )
    columns = []
    for mode, other in [("decay", "scatter"), ("scatter", "decay")]:
        v, F = summarize(M, y, fits[mode], root, ids)
        opponent = fits[other][1]
        a = fits[mode][1]["v"]
        b = opponent["v"]
        gain = (y * np.log(a / b) + b - a) / DSP
        mod = np.empty(len(y), int)
        keys = np.flatnonzero(M.rev >= 0)
        mod[M.rev[keys]] = keys // 100
        v["over_other"] = gain.sum() - np.bincount(mod, weights=gain).max()
        note[mode] = v
        columns.append(F)
    note["delta"] = note["scatter"]["evidence"] - note["decay"]["evidence"]
    return note, np.column_stack(columns)


def measure(Z, beam, times):
    if beam != "pion":
        return
    v = initial(Z, beam, times)
    if not v:
        return
    a, _ = v
    s = a["full"]
    R = s["rg"]
    if R > s["length"] + 0.01 or R < 12.0 or s["score"] < a["ambient"]["score"] + np.log(19.0):
        return
    if s["equiv"] < 0.25 * a["observed"] or a["delta"] > 30.0:
        return
    g = Z["groups"]
    ids = g["pmt_ids"]
    p, n, rev, *_ = water(beam)
    y = np.bincount(rev[ids], weights=g["charges"] / GAIN, minlength=len(p))
    z = examine(R, y, ids)
    if not z:
        return
    record, Y = z
    record.update(
        cut=a["delta"],
        ambient=a["ambient"]["score"],
        natural=s["score"],
        endpoint=a["cut"]["length"],
        candidate=bool(Z["candidate"]),
    )
    return record, Y
