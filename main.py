"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} per .out file
in MAKEFUN_OUTPUT_DIR, using the same stem. Python 3.13 stdlib only.

Method (all analysis in log10 space, where level shifts are multiplicative):
  1. Drop low inactive ("floor") readings: the largest qualifying gap in the
     sorted log-values (gap >= 0.15 dex, lower cluster max <= 0.22 raw, upper
     median at least 2x above the lower cluster).
  2. Flag isolated single-reading glitches (high vs both neighbours).
  3. Rules A/B on active readings: < 15 readings, or span < 14 days.
  4. Robust smoothed level: rolling median over +-7 day windows at anchors.
  5. Changepoint scan (upward splits, several window widths) with anchor
     persistence plus raw-reading verification (a real step keeps most
     readings above the midpoint for weeks; a real spike is a contiguous
     elevated block; a recurring operating level is neither).
  6. Onset: walk back from the split on a 3-reading median to the first
     sustained departure from the pre-change level; onset is the midpoint
     between the last baseline reading and the first departed reading.
     For slow rises, extrapolate the fitted post-onset trend back to the
     old level.
  7. Rule C: a tail-only departure of 2-5 elevated readings, recent
     (< 7 days by the rule's midpoint formula), with no earlier confirmed
     change, is insufficient_data.
Deterministic: no randomness, no network, no wall-clock use.
"""

import json
import math
import os
import sys
from bisect import bisect_left, bisect_right


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def classify(ts, vs):
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    y = [math.log10(v) if v > 0 else -30.0 for v in vs]

    # ---- 1. floor (inactive) readings -------------------------------------
    ys = sorted(y)
    floor_thr = None
    best_gap = 0.0
    for k in range(2, n - 1):
        if k < 2 or n - k < 2:
            continue
        gap = ys[k] - ys[k - 1]
        if gap < 0.15:
            continue
        if (10.0 ** ys[k - 1]) > 0.22:
            continue
        # upper side's typical level must sit well above the lower cluster,
        # so a genuine low baseline is not mistaken for floor readings
        if median(ys[k:]) - ys[k - 1] < math.log10(2.0):
            continue
        if gap > best_gap:
            best_gap = gap
            floor_thr = ys[k - 1]
    act = [i for i in range(n) if floor_thr is None or y[i] > floor_thr]

    # ---- rules A / B --------------------------------------------------------
    if len(act) < 15:
        return "insufficient_data", None
    ta_all = [ts[i] for i in act]
    if ta_all[-1] - ta_all[0] < 14.0:
        return "insufficient_data", None

    ya_all = [y[i] for i in act]
    m = len(act)

    # ---- 2. isolated glitches (high vs both neighbours) -------------------
    glitch = [False] * m
    for i in range(m):
        prev = ya_all[max(0, i - 2):i]
        nxt = ya_all[i + 1:i + 3]
        if prev and nxt:
            if (ya_all[i] > median(prev) + 0.45
                    and ya_all[i] > median(nxt) + 0.45):
                glitch[i] = True

    # clean (non-glitch) active series
    ct = [ta_all[i] for i in range(m) if not glitch[i]]
    cy = [ya_all[i] for i in range(m) if not glitch[i]]
    nc = len(ct)
    if nc < 15:
        return "insufficient_data", None
    span = ct[-1] - ct[0]

    # ---- 3. smoothed level at anchors --------------------------------------
    if nc <= 300:
        anch = list(range(nc))
    else:
        step = nc / 300.0
        anch = sorted(set(int(k * step) for k in range(300)))
    sa = []
    for i in anch:
        t0 = ct[i]
        lo = bisect_left(ct, t0 - 7.0)
        hi = bisect_right(ct, t0 + 7.0)
        if hi - lo >= 5:
            cnt = hi - lo
            if cnt > 31:
                vals = [cy[lo + int(k * cnt / 31.0)] for k in range(31)]
            else:
                vals = cy[lo:hi]
            sa.append(median(vals))
        else:
            lo2 = max(0, i - 4)
            hi2 = min(nc, i + 5)
            sa.append(median(cy[lo2:hi2]))
    at = [ct[i] for i in anch]
    ma = len(anch)

    # noise of the smoothed level (scale for "significant" shifts)
    diffs = [sa[i + 1] - sa[i] for i in range(ma - 1)]
    med_d = median(diffs)
    sigma = 1.4826 * median([abs(d - med_d) for d in diffs]) / math.sqrt(2.0)
    sigma = min(max(sigma, 0.015), 0.20)
    # point noise of individual readings vs the smoothed level (departure
    # threshold for onset walk-back, so cycle peaks / noise just above the
    # baseline do not drag the onset backwards)
    res = [cy[anch[i]] - sa[i] for i in range(ma)]
    med_r = median(res)
    sigma_pt = 1.4826 * median([abs(r - med_r) for r in res])
    sigma_pt = min(max(sigma_pt, 0.02), 0.25)

    # ---- 4. changepoint scan (upward splits) --------------------------------
    def window_median(arr, j, w, side):
        if side < 0:
            return median(arr[max(0, j - w):j])
        return median(arr[j:min(len(arr), j + w)])

    cands = []
    for w in (10, 20, 40):
        for j in range(6, ma - 6):
            if at[j] - at[0] < 10.0 or at[-1] - at[j] < 7.0:
                continue
            lb = window_median(sa, j, w, -1)
            la = window_median(sa, j, w, 1)
            d = la - lb
            if d <= 0:
                continue
            nb = min(w, j)
            na = min(w, ma - j)
            se = sigma * math.sqrt(1.0 / nb + 1.0 / na)
            if d > max(0.06, 6.0 * se):
                cands.append((d, j, lb, la))
    cands.sort(key=lambda c: -c[0])

    def raw_block_ok(j, mid):
        """A contiguous run of clean readings above mid starting near the
        split: >= 3 readings spanning >= 2 days (a spike or a step front).
        One isolated dip is tolerated."""
        k = bisect_left(ct, at[j])
        if k >= nc:
            return False
        first = None
        last = None
        cnt = 0
        dips = 0
        i = k
        while i < nc and ct[i] <= at[j] + 14.0:
            if cy[i] > mid:
                if first is None:
                    first = ct[i]
                last = ct[i]
                cnt += 1
                dips = 0
            else:
                dips += 1
                if dips >= 2 and first is not None:
                    break
            i += 1
        return first is not None and cnt >= 3 and last - first >= 2.0

    best = None
    for d, j, lb, la in cands[:25]:
        pre = sa[max(0, j - 12):j]
        post = sa[j:min(ma, j + 12)]
        if not pre or not post:
            continue
        # asymmetric thresholds: pre readings must sit clearly below the
        # NEW level, post readings clearly above the OLD level. A recurring
        # operating level below the new plateau then does not veto a real
        # step, while one that IS the new level still fails the pre check.
        mid = lb + 0.5 * d
        hi_pre = lb + 0.75 * d
        lo_post = lb + 0.25 * d
        fp = sum(1 for v in post if v > lo_post) / len(post)
        fq = sum(1 for v in pre if v < hi_pre) / len(pre)
        if fq < 0.75:
            continue
        if fp < 0.75 and not raw_block_ok(j, mid):
            continue
        # raw readings must agree: a real step keeps most readings above
        # the old level for weeks; a real spike is a contiguous elevated
        # block; a recurring operating level is neither (it interleaves).
        post30 = [cy[i] for i in range(nc)
                  if at[j] < ct[i] <= at[j] + 30.0]
        pre30 = [cy[i] for i in range(nc)
                 if at[j] - 30.0 <= ct[i] < at[j]]
        if len(post30) >= 4 and len(pre30) >= 4:
            frac_post = sum(1 for v in post30 if v > lo_post) / len(post30)
            frac_pre = sum(1 for v in pre30 if v < hi_pre) / len(pre30)
            if frac_pre < 0.75:
                continue
            if frac_post < 0.6 and not raw_block_ok(j, mid):
                continue
        best = (d, j, lb, la)
        break

    # pre-change level: earliest stable level (robust to gradual rises)
    first15 = [sa[i] for i in range(ma) if at[i] <= at[0] + 0.15 * span]
    l_early = median(first15) if first15 else sa[0]

    def refine_onset(j, l0):
        """Walk back from anchor j to the first sustained departure above
        l0 + thr; return midpoint between last baseline and first departed
        clean reading, or None when no sustained departure exists."""
        thr = max(0.06, 2.5 * sigma_pt)
        # lightly smoothed level (median of 3 neighbours): tracks a gradual
        # rise sooner than raw readings, without the +-7 day window leakage
        s3 = []
        for i in range(nc):
            s3.append(median(cy[max(0, i - 1):min(nc, i + 2)]))
        dep = [1 if v > l0 + thr else 0 for v in s3]
        r = bisect_left(ct, at[j])
        if r >= nc:
            r = nc - 1
        # move r to a departed reading at or after the split
        while r < nc and dep[r] == 0:
            r += 1
        if r >= nc:
            return None
        i = r
        dips = 1
        while i > 0:
            if dep[i - 1] == 1:
                i -= 1
                dips = 1
            elif dips > 0:
                i -= 1
                dips -= 1
            else:
                break
        # first departed reading at or after i
        f = i
        while f < nc and dep[f] == 0:
            f += 1
        if f >= nc:
            return None
        if f == 0:
            return ct[0]
        return 0.5 * (ct[f - 1] + ct[f])

    def _fit_line(pts):
        """Least squares line + quadratic curvature for [(t, v)] points.
        Returns (a, b, rms, c2, w) or None."""
        n_p = len(pts)
        if n_p < 4:
            return None
        mt = sum(p[0] for p in pts) / n_p
        my = sum(p[1] for p in pts) / n_p
        sxx = sum((p[0] - mt) ** 2 for p in pts)
        if sxx <= 0:
            return None
        b = sum((p[0] - mt) * (p[1] - my) for p in pts) / sxx
        a = my - b * mt
        rms = math.sqrt(sum((p[1] - (a + b * p[0])) ** 2
                            for p in pts) / n_p)
        tm = (pts[0][0] + pts[-1][0]) / 2.0
        w = pts[-1][0] - pts[0][0]
        if w <= 0:
            return (a, b, rms, 0.0, w)
        u = [p[0] - tm for p in pts]
        yy = [p[1] for p in pts]
        s0 = float(n_p)
        s1 = sum(u)
        s2 = sum(v * v for v in u)
        s3 = sum(v ** 3 for v in u)
        s4 = sum(v ** 4 for v in u)
        t0 = sum(yy)
        t1 = sum(uu * yv for uu, yv in zip(u, yy))
        t2 = sum(uu * uu * yv for uu, yv in zip(u, yy))
        mat = [[s0, s1, s2, t0], [s1, s2, s3, t1], [s2, s3, s4, t2]]
        for col in range(3):
            piv = max(range(col, 3), key=lambda r: abs(mat[r][col]))
            if abs(mat[piv][col]) < 1e-12:
                return (a, b, rms, 0.0, w)
            mat[col], mat[piv] = mat[piv], mat[col]
            for r in range(col + 1, 3):
                f = mat[r][col] / mat[col][col]
                for cc in range(col, 4):
                    mat[r][cc] -= f * mat[col][cc]
        c2 = mat[2][3] / mat[2][2]
        return (a, b, rms, c2, w)

    def extrapolate_onset(onset, l0):
        """For a slow rise the level crosses the departure threshold days
        after the true onset. Fit the smoothed levels just after the
        walk-back onset and step back to where the fit meets the old level.
        Log-space when the rise is near log-linear; value-space when the
        log curve is concave (a value-linear rise). Either fit must be
        near-linear, or no extrapolation happens."""
        pts = [(at[i], sa[i]) for i in range(ma)
               if onset <= at[i] <= onset + 15.0]
        if len(pts) < 4:
            return onset
        fit = _fit_line(pts)
        if fit is None:
            return onset
        a, b, rms, c2, w = fit
        if b > 0.002 and rms < 0.02 and abs(c2) * w < 0.5 * b:
            delta = (a + b * onset - l0) / b
            if 2.5 < delta <= 25.0:
                return max(ts[0], onset - delta)
        if c2 < 0:
            # value-linear rise: fit in value space over a longer window
            # (25 days): the median staircase compresses the slope over a
            # short window, and a longer window recovers the true slope.
            vpts = [(at[i], 10.0 ** sa[i]) for i in range(ma)
                    if onset <= at[i] <= onset + 25.0]
            vfit = _fit_line(vpts) if len(vpts) >= 4 else None
            if vfit is not None:
                av, bv, rmsv, c2v, wv = vfit
                vrange = vpts[-1][1] - vpts[0][1]
                if (bv > 0 and vrange > 0 and rmsv / vrange < 0.15
                        and abs(c2v) * wv < 0.5 * bv):
                    delta = (av + bv * onset - 10.0 ** l0) / bv
                    if 2.5 < delta <= 25.0:
                        return max(ts[0], onset - delta)
        return onset

    def post_stats(onset):
        """(count, span) of active readings at/after onset (incl. glitches)."""
        k = bisect_left(ta_all, onset)
        cnt = m - k
        sp = (ta_all[-1] - ta_all[k]) if cnt > 0 else 0.0
        return cnt, sp

    def rule_c():
        """Tail-only departure of 2-5 elevated readings, recent."""
        for mm in (5, 4, 3, 2):
            if nc < mm + 6:
                continue
            tail = cy[-mm:]
            pre = cy[-mm - 20:-mm]
            if len(pre) < 6:
                continue
            base = median(pre)
            if median(tail) - base <= max(0.15, 5.0 * sigma):
                continue
            need = max(0.10, 3.0 * sigma)
            # every tail reading must be elevated: a lone glitch at the
            # very end does not trigger rule C
            if sum(1 for v in tail if v > base + need) < mm:
                continue
            if cy[-mm - 1] > base + need:
                continue
            t_first = ct[-mm]
            # last active timestamp (incl. glitches) before the tail
            k = bisect_left(ta_all, t_first) - 1
            if k < 0:
                continue
            t_pre = ta_all[k]
            if t_first - t_pre > 10.0:
                continue  # restart transient after a long gap
            t_last = ta_all[-1]
            if t_last - 0.5 * (t_pre + t_first) >= 7.0:
                continue
            # return to an earlier high regime? compare with earlier levels
            tail_med = median(tail)
            earlier_high = False
            for a in range(ma):
                if at[a] < t_first and sa[a] > tail_med - 0.12:
                    earlier_high = True
                    break
            if earlier_high:
                continue
            return True
        return False

    if best is not None:
        d, j, lb, la = best
        l0 = min(lb, l_early)
        onset = refine_onset(j, l0)
        if onset is None:
            if rule_c():
                return "insufficient_data", None
            return "no_change", None
        cnt_post, span_post = post_stats(onset)
        # confirmed change? need >= 7 at/after onset spanning >= 14 days
        if cnt_post >= 7 and span_post >= 14.0:
            # profile of the post-change part
            post_sa = sa[j:]
            post_at = at[j:]
            l1 = median([cy[i] for i in range(nc)
                         if ct[i] >= at[0] + 0.85 * span])
            # spike: sustained peak (raw 5-reading rolling medians, so a
            # short spike is not diluted by wide smoothing windows), then
            # recovery toward l0
            peak5 = None
            peak5_i = 0
            for i in range(nc - 4):
                v = median(cy[i:i + 5])
                if peak5 is None or v > peak5:
                    peak5 = v
                    peak5_i = i
            peak_thr = l0 + 0.5 * (peak5 - l0)
            lo_i = peak5_i
            while lo_i > 0 and cy[lo_i - 1] > peak_thr:
                lo_i -= 1
            hi_i = peak5_i + 4
            while hi_i + 1 < nc and cy[hi_i + 1] > peak_thr:
                hi_i += 1
            sustained = (hi_i - lo_i + 1 >= 3
                         and ct[hi_i] - ct[lo_i] >= 2.0)
            # the peak must stand above the series' usual high level outside
            # the spike (else it is just a recurring operating level)
            outside = [cy[i] for i in range(nc)
                       if ct[i] < ct[lo_i] - 3.0 or ct[i] > ct[hi_i] + 3.0]
            ref = sorted(outside)[int(0.9 * (len(outside) - 1))] \
                if outside else l0
            if (sustained and peak5 - l1 > max(0.12, 4.0 * sigma)
                    and (peak5 - l1) >= 0.5 * (peak5 - l0)
                    and peak5 > ref + 0.05):
                return "spike_recovery", round(onset, 4)
            # still rising at the end? compare the level part-way through
            # the post-onset period with the level at the end (windows from
            # the onset, not the split: the split can land late in a rise)
            post_span = at[-1] - onset if post_at else 0.0
            if post_span >= 7.0:
                early_post = [cy[i] for i in range(nc)
                              if onset + 0.25 * post_span <= ct[i]
                              <= onset + 0.45 * post_span]
                late_post = [cy[i] for i in range(nc)
                             if ct[i] >= onset + 0.8 * post_span]
                if len(early_post) >= 3 and len(late_post) >= 3:
                    if median(late_post) - median(early_post) \
                            > max(0.09, 3.0 * sigma):
                        onset = extrapolate_onset(onset, l0)
                        return "sustained_rise", round(onset, 4)
            # a step must hold: most raw readings in the last 30 days stay
            # above the midpoint between the old and new levels
            mid_lv = l0 + 0.5 * (la - l0)
            post_raw = [cy[i] for i in range(nc)
                        if ct[i] >= max(onset, at[-1] - 30.0)]
            if post_raw:
                frac_up = sum(1 for v in post_raw if v > mid_lv) \
                    / len(post_raw)
                if frac_up < 0.75:
                    return "no_change", None
            return "step_stable", round(onset, 4)
        # not a confirmed change: maybe rule C, else only a clearly
        # elevated post level counts as a change at all
        if cnt_post <= 5 and rule_c():
            return "insufficient_data", None
        post_raw = [cy[i] for i in range(nc) if ct[i] >= onset]
        if cnt_post >= 6 and post_raw and \
                median(post_raw) - l0 > max(0.12, 4.0 * sigma):
            l1 = median([cy[i] for i in range(nc)
                         if ct[i] >= at[0] + 0.85 * span])
            peak5 = max(median(cy[i:i + 5]) for i in range(nc - 4))
            if peak5 - l1 > max(0.12, 4.0 * sigma) and \
                    (peak5 - l1) >= 0.5 * (peak5 - l0):
                return "spike_recovery", round(onset, 4)
            return "step_stable", round(onset, 4)
        return "no_change", None

    # ---- no changepoint ------------------------------------------------------
    if rule_c():
        return "insufficient_data", None
    l0e = median([sa[i] for i in range(ma) if at[i] <= at[0] + 0.15 * span])
    l1e = median([sa[i] for i in range(ma) if at[i] >= at[0] + 0.85 * span])
    if l1e - l0e > max(0.15, 5.0 * sigma):
        # slow drift upward: sustained rise, but only if the raw readings
        # agree (a recurring operating level can fake a drift in medians)
        mid_d = l0e + 0.5 * (l1e - l0e)
        first30 = [cy[i] for i in range(nc)
                   if ct[i] <= at[0] + 0.3 * span]
        last30 = [cy[i] for i in range(nc)
                  if ct[i] >= at[0] + 0.7 * span]
        if first30 and last30:
            f_lo = sum(1 for v in first30 if v < mid_d) / len(first30)
            f_hi = sum(1 for v in last30 if v > mid_d) / len(last30)
            if f_lo >= 0.7 and f_hi >= 0.7:
                thr = l0e + 0.25 * (l1e - l0e)
                start = None
                for i in range(ma):
                    if sa[i] > thr and \
                            median(sa[i:min(ma, i + 4)]) > thr:
                        start = at[i]
                        break
                if start is None:
                    return "no_change", None
                onset = extrapolate_onset(start, l0e)
                return "sustained_rise", round(onset, 4)
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    if not names:
        sys.stderr.write("no .in files in %s\n" % in_dir)
        return 1
    for fn in names:
        stem = fn[:-3]
        with open(os.path.join(in_dir, fn), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
