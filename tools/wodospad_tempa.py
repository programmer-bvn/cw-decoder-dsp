"""WODOSPAD TEMPA (21.12, kolejka pkt 12, pomysł operatora): falka Morleta na
obwiedni pasma ±100 Hz wokół tonu. Oś: WPM = 2,4 * f (kropka + przerwa = 2u,
u = 1,2/WPM). Kolumny unormowane do 1 (kolor = udział, nie moc).

    python -m tools.wodospad_tempa          test (jedna stacja, pile-up z prawdą) + obrazy do out/

Wynik 21.12 (HISTORIA): pile-up dwóch stacji — oba tempa w profilu 51/54;
dudnienie stacji df Hz daje pas 2,4*df WPM. Jako wskaźnik dla operatora,
nie dla dekodera (jednostka narzucona z wodospadu nie czyta drugiej stacji).
"""
import sys, os
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO)); os.chdir(REPO)
from dsp import config as C, morse, frontend
HOP = 40                          # 5 ms
FS = C.SR / HOP
WPM = np.exp(np.linspace(np.log(10), np.log(60), 72))
W0 = 10.0                         # cykli Morleta (rozdzielczość tempa ok. 10 %)


def obwiednia(x, ton, pas=100.0):
    n = 256
    w = np.hanning(n)
    f = np.fft.rfftfreq(n, 1 / C.SR); sel = np.abs(f - ton) <= pas
    xp = np.pad(x.astype(np.float64), (n // 2, n // 2))
    k = np.arange(0, x.size, HOP)
    fr = np.stack([xp[i:i + n] * w for i in k])
    e = np.sqrt((np.abs(np.fft.rfft(fr, axis=1))[:, sel] ** 2).sum(1))
    return e


def cwt(e):
    e = e - np.convolve(e, np.ones(int(FS)) / FS, "same")     # bez stałej i wolnego QSB
    n = e.size; E = np.fft.fft(e, 2 * n)
    fr = np.fft.fftfreq(2 * n, 1 / FS)
    out = np.empty((WPM.size, n))
    for i, w in enumerate(WPM):
        f0 = w / 2.4; s = W0 / (2 * np.pi * f0)
        G = np.exp(-0.5 * ((fr - f0) * 2 * np.pi * s) ** 2) * (fr > 0)
        out[i] = np.abs(np.fft.ifft(E * G)[:n])
    # wygładzenie 1 s po czasie, normalizacja kolumn
    k = np.ones(int(FS)) / FS
    out = np.stack([np.convolve(r, k, "same") for r in out])
    return out / (out.max(0, keepdims=True) + 1e-12)


def szczyty(kol, prog=0.5):
    i = np.flatnonzero((kol[1:-1] > kol[:-2]) & (kol[1:-1] >= kol[2:]) & (kol[1:-1] > prog)) + 1
    return WPM[i]


TEKST = "CQ TEST {z} {z} 5NN 001 TU {z} R 599 QRZ? DE {z} K GL TU 73 CQ {z}"


def stacja(rng, znak, wpm, ton, dur):
    t = " ".join([TEKST.format(z=znak)] * 6)
    w = morse.synth_cw(t, wpm=wpm, tone=ton, amp=0.3, sr=C.SR, rng=rng, fist=0.03)
    off = int(rng.integers(0, C.SR))
    out = np.zeros(int(dur * C.SR), np.float32); m = min(out.size - off, w.size)
    out[off:off + m] = w[:m]
    return out


def proba_pileup():
    rng = np.random.default_rng(5)
    dur = 40
    bank = sorted(Path("probki/szum/calosc").glob("*.wav"))
    wyn = []
    for para in [(18, 30), (22, 28), (25, 35), (20, 24), (30, 40), (16, 32)]:
        for df in (0, 20, 60):
            for proba in range(3):
                a = stacja(rng, "SP2ABC", para[0], 750.0, dur)
                b = stacja(rng, "DL1XYZ", para[1], 750.0 + df, dur) * 10 ** (rng.uniform(-3, 3) / 20)
                sz = frontend.load_audio(bank[int(rng.integers(len(bank)))]).astype(np.float64)
                sz = np.resize(sz, a.size); sz = sz / sz.std() * 0.03
                x = a + b + sz
                e = obwiednia(x, 750.0 + df / 2)
                W = cwt(e)
                prof = W[:, int(2 * FS):-int(2 * FS)].mean(1)
                pk = szczyty(prof / prof.max(), 0.35)
                traf = [any(abs(np.log(p / t)) < np.log(1.08) for p in pk) for t in para]
                # czas: w ilu kolumnach oba tempa są szczytem (> 0,5)
                cz = np.mean([all(any(abs(np.log(p / t)) < np.log(1.08) for p in szczyty(W[:, j], 0.4)) for t in para)
                              for j in range(int(2 * FS), W.shape[1] - int(2 * FS), 20)])
                wyn.append((para, df, traf, cz, np.round(pk).astype(int).tolist()))
    for para, df in sorted({(w[0], w[1]) for w in wyn}):
        r = [w for w in wyn if w[0] == para and w[1] == df]
        print(f"pile-up {para[0]}/{para[1]} WPM df {df:2d} Hz: oba tempa w profilu {sum(all(w[2]) for w in r)}/{len(r)}, "
              f"oba naraz w czasie {np.mean([w[3] for w in r]) * 100:3.0f} %, szczyty {[w[4] for w in r]}", flush=True)
    return wyn


def pojedyncza():
    rng = np.random.default_rng(1)
    bank = sorted(Path("probki/szum/calosc").glob("*.wav"))
    for wpm in (15, 20, 25, 30, 35, 45):
        a = stacja(rng, "SP2ABC", wpm, 750.0, 30)
        sz = frontend.load_audio(bank[0]).astype(np.float64); sz = np.resize(sz, a.size) / sz.std() * 0.03
        W = cwt(obwiednia(a + sz, 750.0)); prof = W[:, 400:-400].mean(1)
        print(f"jedna stacja {wpm} WPM: szczyt profilu {WPM[np.argmax(prof)]:.1f} WPM, szczyty {np.round(szczyty(prof / prof.max(), 0.35)).astype(int).tolist()}")




def obrazy():
    from tools.radio import civ
    from PySide6.QtGui import QGuiApplication, QImage, QPainter, QColor, QPen, QFont
    app = QGuiApplication(["x"])
    OUT = REPO / "out"


    def rysuj(tytul, W, png, krok=10):
        W = W[:, ::krok]                          # 50 ms na piksel
        h, w = W.shape; sy = 4; lm, tm = 50, 24
        img = QImage(w + lm + 10, h * sy + tm + 24, QImage.Format_RGB32); img.fill(QColor(255, 255, 255))
        g = QPainter(img); g.setFont(QFont("Segoe UI", 9))
        for i in range(h):
            for j in range(w):
                v = float(W[h - 1 - i, j]); v = v ** 1.5
                c = QColor.fromHsvF(0.66 * (1 - v), 0.9, 0.25 + 0.75 * v)
                g.fillRect(lm + j, tm + i * sy, 1, sy, c)
        g.setPen(QPen(QColor(0, 0, 0)))
        g.drawText(lm, 16, tytul)
        for t in (10, 15, 20, 25, 30, 35, 40, 50, 60):
            i = h - 1 - int(np.argmin(abs(WPM - t)))
            g.drawText(4, tm + i * sy + 8, f"{t} WPM")
        for s in range(0, int(w * krok / FS) + 1, 10):
            g.drawText(lm + int(s * FS / krok), tm + h * sy + 16, f"{s} s")
        g.end(); img.save(str(png)); print(png)


    for f in ["probki/ic7300_usb_LZ1ZF_14014kHz_FIL3_20261220_1114.wav", "probki/ic7300_usb_RG6G_7037kHz_FIL3_20261219_2347.wav"]:
        f = REPO / f
        ton = civ.ton_z_opisu(f.with_suffix(".txt")) or 750.0
        x = frontend.load_audio(f)
        rysuj(f"{f.stem[11:16]}  wodospad tempa (falka Morleta na obwiedni pasma ±100 Hz wokół {ton:.0f} Hz)", cwt(obwiednia(x, ton)), OUT / f"wodospad_{f.stem[11:16]}.png")

    rng = np.random.default_rng(3)
    a = stacja(rng, "SP2ABC", 18, 750.0, 40); b = stacja(rng, "DL1XYZ", 30, 770.0, 40)
    sz = frontend.load_audio(sorted(Path(REPO / "probki/szum/calosc").glob("*.wav"))[0]).astype(np.float64)
    x = a + b + np.resize(sz, a.size) / sz.std() * 0.03
    rysuj("pile-up syntetyczny: 18 WPM na 750 Hz + 30 WPM na 770 Hz (dudnienie 20 Hz = pas 48 WPM)", cwt(obwiednia(x, 760.0)), OUT / "wodospad_pileup.png")


if __name__ == "__main__":
    pojedyncza()
    proba_pileup()
    obrazy()
