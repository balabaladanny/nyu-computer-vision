"""Map matching: slide the clip's heading-vs-distance profile along every reference map."""
import numpy as np

DS = 2.0  # metres between profile samples


def profile(xy, ds=DS):
    """Path [n,2] in metres -> (unwrapped heading sampled every `ds` metres of arc length, total length)."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    g = np.arange(0, s[-1], ds)
    x, y = np.interp(g, s, xy[:, 0]), np.interp(g, s, xy[:, 1])
    return np.unwrap(np.arctan2(np.gradient(y), np.gradient(x))), s[-1]


class Matcher:
    def __init__(self, maps, ds=DS):
        """Concatenate the heading profiles of all maps so one correlation covers every track."""
        self.maps, self.ds, self.names = maps, ds, list(maps)
        prof = [profile(m['xy'], ds)[0] for m in maps.values()]
        self.h = np.concatenate(prof)
        self.tid = np.repeat(np.arange(len(prof)), [len(p) for p in prof])
        self.off = np.r_[0, np.cumsum([len(p) for p in prof])]
        self.c1, self.c2 = np.r_[0, np.cumsum(self.h)], np.r_[0, np.cumsum(self.h ** 2)]

    def cost(self, c):
        """Per track: min over start of var(clip heading - map heading), and its start index.
        The mean difference is removed, so the clip's unknown initial rotation does not matter."""
        n = len(c)
        sm, sm2 = self.c1[n:] - self.c1[:-n], self.c2[n:] - self.c2[:-n]
        v = (sm2 - 2 * np.correlate(self.h, c, 'valid') + (c ** 2).sum()) / n - ((sm - c.sum()) / n) ** 2
        v[self.tid[:len(v)] != self.tid[n - 1:]] = np.inf      # a clip never crosses the start/finish line
        segs = [v[a:b] for a, b in zip(self.off[:-1], self.off[1:])]
        return np.array([x.min() for x in segs]), np.array([x.argmin() for x in segs])

    def locate(self, xy, prior=None):
        """-> track, fraction_start, fraction_end, per-track cost (rad^2). `prior` [n_tracks] is added to the cost."""
        c, dist = profile(xy, self.ds)
        cost, idx = self.cost(c)
        k = int(np.argmin(cost if prior is None else cost + prior))
        m, s0 = self.maps[self.names[k]], idx[k] * self.ds
        f = np.interp([s0, min(s0 + dist, m['L'])], m['s'], np.linspace(0, 1, len(m['s'])))
        return self.names[k], f[0], f[1], cost
