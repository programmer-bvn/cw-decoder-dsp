"""PRZEGLĄDARKA PRÓBEK biblioteki (10.12) — oko i ucho na etykietach.

Pomysł operatora 10.12: przy jednym formacie dla syntetyków i nagrań da się
obejrzeć każdą próbkę i wyłapać wątpliwe, zanim pójdą do treningu albo do
statystyki Viterbiego. Widmo pasma 300–1200 Hz, pod nim przebieg klucza
z biblioteki (zielony), znaki w swoich granicach i — na żądanie — P(klucz)
z sieci zboczy (czerwony): gdzie sieć i etykieta się rozjeżdżają, tam patrzeć.

    python -m tools.przegladarka KATALOG [--od N] [--siec runs/zbocza_5/siec.npz]

Klawisze: → / ← następna / poprzednia, spacja — odsłuch, s — sieć,
w — oznacz jako wątpliwą (dopisuje do <paczka>/oznaczenia.jsonl), q — wyjście.
Tylko tkinter i numpy (Python na Windows nie ma matplotlib).
"""

from __future__ import annotations

import argparse
import json
import sys
import tkinter as tk
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from dsp import biblioteka as B, config as C, melref, zbocza as Z  # noqa: E402

SZER, WYS_WIDMA, WYS_PASKA = 1400, 220, 70
F_OD, F_DO = 300.0, 1200.0


def widmo_rgb(a: np.ndarray, szer: int, wys: int) -> np.ndarray:
    p = melref.stft_power(a.astype(np.float32), 256, Z.HOP_ZBOCZA)     # [ramki, prążki]
    f = np.fft.rfftfreq(256, 1 / C.SR)
    m = (f >= F_OD) & (f <= F_DO)
    db = 10 * np.log10(p[:, m] + 1e-12)
    lo, hi = np.percentile(db, 5), np.percentile(db, 99.9)
    x = np.clip((db - lo) / max(hi - lo, 1e-6), 0, 1)
    ix = np.minimum((np.arange(szer) * x.shape[0] / szer).astype(int), x.shape[0] - 1)
    iy = np.minimum(((wys - 1 - np.arange(wys)) * x.shape[1] / wys).astype(int), x.shape[1] - 1)
    g = (x[ix][:, iy].T * 255).astype(np.uint8)                          # [wys, szer]
    return np.stack([g, g, g], -1)


def ppm(rgb: np.ndarray) -> bytes:
    h, w, _ = rgb.shape
    return f"P6 {w} {h} 255\n".encode() + rgb.tobytes()


class Okno:
    def __init__(self, probki: list, od: int, siec: Path):
        self.pr, self.i, self.siec_p, self.siec = probki, od, siec, None
        self.p_sieci: dict[str, np.ndarray] = {}
        self.r = tk.Tk()
        self.r.title("Przeglądarka próbek")
        self.info = tk.Label(self.r, anchor="w", justify="left", font=("Consolas", 10))
        self.info.pack(fill="x")
        self.c = tk.Canvas(self.r, width=SZER, height=WYS_WIDMA + 2 * WYS_PASKA, bg="black")
        self.c.pack()
        tk.Label(self.r, anchor="w", text="→/← następna/poprzednia   spacja odsłuch   s sieć   w wątpliwa   q wyjście").pack(fill="x")
        for k, f in (("<Right>", lambda e: self.idz(1)), ("<Left>", lambda e: self.idz(-1)),
                     ("<space>", lambda e: self.graj()), ("s", lambda e: self.licz_siec()),
                     ("w", lambda e: self.watpliwa()), ("q", lambda e: self.r.destroy())):
            self.r.bind(k, f)
        self.rysuj()

    @property
    def p(self):
        return self.pr[self.i][1]

    def idz(self, d: int) -> None:
        self.i = (self.i + d) % len(self.pr)
        self.rysuj()

    def graj(self) -> None:
        import sounddevice as sd
        sd.stop()
        a = self.p.audio
        sd.play(a / max(float(np.max(np.abs(a))), 1e-6) * 0.5, C.SR)

    def licz_siec(self) -> None:
        if self.siec is None:
            from dsp.siec_numpy import SiecNumpy
            self.siec = SiecNumpy(self.siec_p)
        if self.p.id not in self.p_sieci:
            self.p_sieci[self.p.id] = Z.przebieg_sieci(self.p.audio, self.siec)
        self.rysuj()

    def watpliwa(self) -> None:
        kat = self.pr[self.i][0]
        with open(kat / "oznaczenia.jsonl", "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"id": self.p.id, "ocena": "watpliwa",
                                "kiedy": f"{datetime.now():%Y-%m-%d %H:%M}"}, ensure_ascii=False) + "\n")
        self.info.config(text=self.info.cget("text") + "   [OZNACZONA: wątpliwa]")

    def rysuj(self) -> None:
        p = self.p
        dl = p.audio.size / C.SR
        o = p.opis
        snr = o.get("snr_db")
        self.info.config(text=(
            f"[{self.i + 1}/{len(self.pr)}] {p.id}   pewność: {p.pewnosc}   {dl:.1f} s   "
            f"{o.get('wpm') or 0:.1f} WPM   ton {o.get('ton') or 0:.0f} Hz   "
            f"SNR {snr if snr is None else round(float(snr), 1)} dB   "
            f"{o.get('zrodlo', '')} {o.get('czas_utc') or ''}\n„{p.tekst}”"))
        self.c.delete("all")
        self.img = tk.PhotoImage(data=ppm(widmo_rgb(p.audio, SZER, WYS_WIDMA)), format="PPM")
        self.c.create_image(0, 0, image=self.img, anchor="nw")
        x = lambda t: t / dl * SZER                                          # noqa: E731
        y0 = WYS_WIDMA
        self.c.create_rectangle(0, y0, SZER, y0 + 2 * WYS_PASKA, fill="#111", outline="")
        for a, b in p.klucz:                                                 # etykieta
            self.c.create_rectangle(x(a), y0 + 8, x(b), y0 + WYS_PASKA - 8, fill="#2c2", outline="")
        for z, a, b in p.znaki:                                              # znaki
            self.c.create_line(x(a), y0 + WYS_PASKA, x(a), y0 + 2 * WYS_PASKA, fill="#555")
            self.c.create_text((x(a) + x(b)) / 2, y0 + 1.5 * WYS_PASKA, text=z, fill="white",
                               font=("Consolas", 14, "bold"))
        q = self.p_sieci.get(p.id)                                           # sieć zboczy
        if q is not None:
            t = np.arange(q.size) * Z.HOP_ZBOCZA / C.SR
            pts = []
            for tt, v in zip(t, q):
                pts += [x(tt), y0 + WYS_PASKA - 8 - float(v) * (WYS_PASKA - 16)]
            if len(pts) >= 4:
                self.c.create_line(*pts, fill="#f44", width=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("katalog", type=Path)
    ap.add_argument("--od", type=int, default=0)
    ap.add_argument("--siec", type=Path, default=REPO / "runs" / "zbocza_5" / "siec.npz")
    a = ap.parse_args()
    kat = [a.katalog] if (a.katalog / "probki.jsonl").exists() else \
        sorted(x.parent for x in a.katalog.rglob("probki.jsonl"))
    pr = [(k, p) for k in kat for p in B.czytaj(k)]
    if not pr:
        raise SystemExit(f"{a.katalog}: brak próbek (probki.jsonl)")
    Okno(pr, min(a.od, len(pr) - 1), a.siec).r.mainloop()


if __name__ == "__main__":
    main()
