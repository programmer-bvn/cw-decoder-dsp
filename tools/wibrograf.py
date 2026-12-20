"""Wibrograf tempa (20.12, pomysł operatora): przebieg tempa z P, przyrostowo.

Próbka jednostki z pary element + następna przerwa (gdy przerwa 1 u lub 3 u):
(d_el + d_prz) / (k_el + k_prz) — stałe DELTA (wydłużenie elementów kosztem
przerw) się znosi. Klasy k z bieżącej jednostki. Śledzenie w log: krok ALFA,
odstające (> ODST) odrzucane, chyba że N_SKOK pod rząd w tę samą stronę — wtedy
skok (zmiana tempa, nie zakłócenie). Obraz: kropki = próbki, linia = śledzenie,
szare odcinki = jednostka programu w oknach 20 s, litery programu u dołu.

    python -m tools.wibrograf  (nagrania z kamery; obrazy do out/)
"""
import sys, glob
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import os
os.chdir(REPO)
S = REPO / "out"
ALFA = 0.3
ODST = np.log(1.35)
N_SKOK = 3
ZOOM = {"RG6G": [(150, 180), (220, 250)], "LZ1Z": [(0, 30)]}


def biegi(p):
    b = np.asarray(p) > 0.5
    zm = np.r_[0, np.flatnonzero(np.diff(b.astype(np.int8))) + 1, b.size]
    return [(bool(b[a]), a, e) for a, e in zip(zm[:-1], zm[1:])]


def sledz(p, u0, dt):
    bg = biegi(p)
    lu = np.log(u0)
    probki, slad = [], []
    pod = []                      # odstające pod rząd (znak, log próbki)
    for i in range(1, len(bg) - 2):
        zn, a, e = bg[i]
        if not zn:
            continue
        _, a2, e2 = bg[i + 1]
        de, dp = (e - a) * dt, (e2 - a2) * dt
        u = np.exp(lu)
        ke = 1 if de < 2 * u else 3
        if dp >= 5 * u:           # przerwa słowna / cisza: bez próbki
            continue
        kp = 1 if dp < 2 * u else 3
        s = np.log((de + dp) / (ke + kp))
        t = a * dt
        probki.append((t, np.exp(s)))
        r = s - lu
        if abs(r) <= ODST:
            lu += ALFA * r; pod = []
        else:
            pod.append((np.sign(r), s))
            if len(pod) >= N_SKOK and len({z for z, _ in pod}) == 1:
                lu = float(np.median([x for _, x in pod])); pod = []
        slad.append((t, np.exp(lu)))
    return np.array(probki), np.array(slad)


def rysuj(nazwa, p, dt, probki, slad, okna, litery, png, od=0.0, do=None):
    from PySide6.QtGui import QImage, QPainter, QColor, QPen, QFont
    from PySide6.QtCore import Qt, QPointF
    from PySide6.QtGui import QGuiApplication
    global _APP
    _APP = QGuiApplication.instance() or QGuiApplication(["x"])
    W, H, L, R, G, D = 1800, 520, 60, 20, 30, 70
    T = (do or p.size * dt) - od
    probki = probki[(probki[:, 0] >= od) & (probki[:, 0] <= od + T)]
    slad = slad[(slad[:, 0] >= od) & (slad[:, 0] <= od + T)]
    okna = [(max(a, od), min(b, od + T), u) for a, b, u in okna if b > od and a < od + T]
    litery = [(z, a, b) for z, a, b in litery if od <= a <= od + T]
    img = QImage(W, H, QImage.Format_RGB32); img.fill(QColor("white"))
    q = QPainter(img); q.setRenderHint(QPainter.Antialiasing)
    wpm_lo, wpm_hi = 10, 80
    x = lambda t: L + (W - L - R) * (t - od) / T
    y = lambda u: G + (H - G - D) * (np.log(wpm_hi) - np.log(1.2 / u)) / (np.log(wpm_hi) - np.log(wpm_lo))
    q.setFont(QFont("Arial", 9))
    for w in (10, 15, 20, 25, 30, 40, 50, 60, 80):
        yy = y(1.2 / w); q.setPen(QColor("#ddd")); q.drawLine(L, yy, W - R, yy)
        q.setPen(QColor("#555")); q.drawText(5, yy + 4, f"{w} WPM")
    for t in range(int(od), int(od + T) + 1, 1 if T < 60 else 5):
        q.setPen(QColor("#eee")); q.drawLine(x(t), G, x(t), H - D)
        q.setPen(QColor("#555")); q.drawText(x(t) - 8, H - D + 14, f"{t}s")
    q.setPen(QPen(QColor("#999"), 6))
    for t0, t1, u in okna:
        q.drawLine(QPointF(x(t0), y(u)), QPointF(x(t1), y(u)))
    q.setPen(Qt.NoPen); q.setBrush(QColor(200, 60, 40, 150))
    for t, u in probki:
        q.drawEllipse(QPointF(x(t), y(u)), 2.5, 2.5)
    q.setPen(QPen(QColor("#1f5fa8"), 2.2))
    for (t0, u0), (t1, u1) in zip(slad[:-1], slad[1:]):
        q.drawLine(QPointF(x(t0), y(u0)), QPointF(x(t1), y(u1)))
    q.setPen(QColor("#222")); q.setFont(QFont("Consolas", 8))
    for z, a, b in litery:
        q.drawText(QPointF(x(a), H - D + 34 + (12 if int(a * 4) % 2 else 0)), z)
    q.setFont(QFont("Arial", 11, QFont.Bold)); q.drawText(L, 20, nazwa)
    q.end(); img.save(str(png))


def main():
    from collections import Counter
    from dsp import frontend, zbocza as Z, viterbi as V
    from dsp.siec_numpy import SiecNumpy
    from tools import odczyt, pomiar_standardowy as PS
    from tools.gui import analiza as A
    from tools.radio import civ
    m = SiecNumpy(REPO / "runs/zbocza_5/siec.npz")
    for f in sorted(glob.glob("probki/ic7300_usb_*_20261219_*.wav") + glob.glob("probki/ic7300_usb_*_20261220_*.wav")):
        f = Path(f)
        c = S / (f.stem + ".npy")
        if c.exists():
            p = np.load(c)
        else:
            a, _ = odczyt.przygotuj(frontend.load_audio(f), ton_cw=civ.ton_z_opisu(f.with_suffix(".txt")))
            p = A.bramka_taktu(Z.przebieg_sieci(a, m).astype(np.float32)); np.save(c, p)
        okna, litery = [], []
        for s in range(0, p.size, PS.OKNO):
            q = p[s:s + PS.OKNO]
            kand, ko = [V.jednostka_cepstrum(q)[0], odczyt.jednostka_grzebienia(q)], odczyt.jednostka_okresu(q)
            r = PS._najlepszy(q, kand, ko)
            if r is None:
                continue
            okna.append((s * V.DT, (s + q.size) * V.DT, r[0]))
            litery += [(z, a + s * V.DT, b + s * V.DT) for z, a, b in PS._znaki(r[1]) if z != " "]
        u0 = float(np.median([u for _, _, u in okna])) if okna else 0.06
        probki, slad = sledz(p, u0, V.DT)
        png = S / (f.stem[:60] + ".png")
        rysuj(f.stem, p, V.DT, probki, slad, okna, litery, png)
        for od, do in ZOOM.get(f.stem[11:15], []):
            rysuj(f"{f.stem}  {od}-{do} s", p, V.DT, probki, slad, okna, litery, S / f"{f.stem[11:15]}_{od}.png", od, do)
        wpm = 1.2 / slad[:, 1]
        print(f"{f.stem[:50]}: próbek {len(probki)}, tempo śledzone {np.percentile(wpm, 5):.0f}-{np.percentile(wpm, 95):.0f} WPM"
              f" (mediana {np.median(wpm):.0f}), okna programu {[round(1.2 / u) for _, _, u in okna]} -> {png.name}", flush=True)


if __name__ == "__main__":
    main()
