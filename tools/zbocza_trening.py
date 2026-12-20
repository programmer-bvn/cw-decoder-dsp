"""SIEĆ ZBOCZY: zbiór -> trening -> porównanie z metodą klasyczną (17.10).

    python -m tools.zbocza_trening generuj  out/zbocza/czesc_0.npz 100000 --seed 1
    python -m tools.zbocza_trening trenuj   out/zbocza runs/zbocza_1 --epoki 20
    python -m tools.zbocza_trening ocen     runs/zbocza_1/best.keras
    python -m tools.zbocza_trening z_biblioteki out/zbocza/bib/okna.npz W:/cw_probki/rzeczywiste
    python -m tools.zbocza_trening trenuj   out/zbocza/z5 runs/zbocza_5b --dolacz out/zbocza/bib
    (13.12: prawdziwe nagrania z biblioteki próbek obok syntetyków)
    python -m tools.zbocza_trening generuj  out/zbocza/z5/czesc_0.npz 100000 --seed 1 --wersja 5
    (zboczy_5, 20.10: drugie wejście — obraz drobny 7,8 Hz wokół 750 Hz, tłok)
    python -m tools.zbocza_trening generuj  out/zbocza/z6/czesc_0.npz 100000 --seed 1 --wersja 6
    (zboczy_6, 06.11: jak 5 + negatywy — mowa, śpiew, gwizd, muzyka, pokój; dsp/negatywy)
    python -m tools.zbocza_trening generuj  out/zbocza/z7/czesc_0.npz 80000 --seed 1 --wersja 7
    python -m tools.zbocza_trening generuj  out/zbocza/z8/czesc_0.npz 80000 --seed 1 --wersja 8
    python -m tools.zbocza_trening generuj  out/zbocza/z9/czesc_0.npz 80000 --seed 1 --wersja 9
    (03.12: jak 7 + negatyw „stała nośna na tonie” i klipy z rozmytą fazą)
    python -m tools.zbocza_trening trenuj   out/zbocza/z7 runs/zbocza_7 [--bez-iq]
    (konstelacja, 02.12: jak 6 + kanał fazy, klip 6 s ze słowami, trzecie
    wejście — ramki I/Q względem nośnej stacji, dsp/konstelacja; --bez-iq:
    ta sama sieć zboczy_5 na tych samych danych, do porównania)

Pierwszy etap dwuetapowego dekodera (dsp/zbocza.py): widmo co 5 ms ->
P(klucz wciśnięty) co 5 ms. Etykieta to PRAWDZIWY przebieg klucza z generatora
(radio.receive z_kluczem), zanim tor go zniekształcił.

ODNIESIENIE (17.10, 400 klipów na przedział): próg Otsu na przekroju przy
tonie — tak, jak robi to grzebień — poszerza znak SYMETRYCZNIE: narastające
zbocze wcześniej, opadające później, o 2 ms przy S/N 0 dB i 10 ms przy 25 dB
(okno 32 ms rozlewa energię, silniejszy sygnał wcześniej przekracza próg).
To „kość" operatora w liczbach. Sieć widzi poziom, więc może to oddać.

Architektura DPU-bezpieczna: same Conv2D/BN/ReLU/MaxPooling. Pasma zwijane
pulowaniem (1,2), potem sploty po czasie z dylatacją (zasięg ~1,3 s).
Wyjście to LOGIT — sigmoid dla 512 liczb liczy już procesor ARM.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

if len(sys.argv) > 1 and sys.argv[1] == "generuj":
    # jak w train_rtx generate: jeden wątek BLAS na proces (16.10: 355 -> 65 s)
    for _zm in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_zm, "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dsp import config as C, konstelacja as KO, sn, tempo, zbocza as Z

POLA = ("snr_db", "wpm", "tone", "waga", "ramp_ms", "tlo_db")
# zboczy_6: rodzaj negatywu w klipie (indeks w tej liście; "" = bez negatywu)
NAZWY_NEG = ("", "bank", "mowa", "spiew", "gwizd", "muzyka", "nosna")
PRZEDZIALY_SN = ((-3, 3), (3, 10), (10, 20), (20, 31), (31, 46))


# --------------------------------------------------------------------------
# generowanie
# --------------------------------------------------------------------------
# Tempo szybkich wstawek względem zwykłego (20.12, zmierzone na obwiedni):
# RG6G 0,6, LZ1ZF 0,75, R5DC ok. 0,8.
SZYBKIE_CZYNNIK = (0.55, 0.8)


def _kawalek(arg):
    i, n, seed, wersja, rytm, szybkie = arg
    rng = np.random.default_rng([seed, i])
    X = np.zeros((n, Z.RAMKI_ZBOCZA, C.N_MELS), np.uint8)
    X2 = np.zeros((n, Z.RAMKI_ZBOCZA, Z.DROBNY_PRAZKI), np.uint8) if wersja >= 5 else None
    X3 = np.zeros((n, Z.RAMKI_ZBOCZA, len(KO.KANALY_IQ)), np.float16) if wersja >= 7 else None
    K = np.zeros((n, Z.RAMKI_ZBOCZA), np.uint8)
    NEG = np.zeros(n, np.uint8)
    M = {k: np.full(n, np.nan, np.float32) for k in POLA}
    for j in range(n):
        if wersja >= 7:
            img, drob, iq, kl, m = KO.klip_konst(
                rng, zakresy={8: KO.ZAKRESY_KONST_8, 9: KO.ZAKRESY_KONST_9}.get(wersja))
            NEG[j] = NAZWY_NEG.index(m.get("negatyw", ""))
            X2[j] = np.round(np.clip(drob, 0, 1) * 255)
            X3[j] = KO.wejscie_iq(iq)
        elif wersja >= 5:
            zak = Z.ZAKRESY_ZBOCZY_6 if wersja == 6 else Z.ZAKRESY_ZBOCZY_5
            if rytm > 0:            # 11.12: rytm przerw z pasma w części klipów
                zak = {**zak, "RYTM_PASMA": rytm}
            if szybkie > 0:         # 20.12: szybkie wstawki (5NN, TU, TEST w zawodach)
                zak = {**zak, "SZYBKIE_WSTAWKI": (szybkie, SZYBKIE_CZYNNIK)}
            img, drob, kl, m = Z.klip_zboczy_5(rng, zakresy=zak)
            NEG[j] = NAZWY_NEG.index(m.get("negatyw", ""))
            X2[j] = np.round(np.clip(drob, 0, 1) * 255)
        else:
            img, kl, m = Z.klip_zboczy(rng)
        X[j] = np.round(np.clip(img, 0, 1) * 255)
        K[j] = np.round(np.clip(kl, 0, 1) * 255)
        for k in POLA:
            if m.get(k) is not None and m.get("text", "") != "":
                M[k][j] = m[k]
    return X, X2, X3, K, M, NEG


def generuj(wyj: Path, n: int, seed: int, procesy: int | None, wersja: int = 3,
            rytm: float = 0.0, szybkie: float = 0.0) -> None:
    import concurrent.futures as cf
    procesy = procesy or max(1, (os.cpu_count() or 4) - 1)
    per = 250
    kaw = [(i, min(per, n - i * per), seed, wersja, rytm, szybkie) for i in range((n + per - 1) // per)]
    Xs, X2s, X3s, Ks, Ms, NEGs = [], [], [], [], [], []
    t0 = time.time()
    with cf.ProcessPoolExecutor(max_workers=procesy) as ex:
        for X, X2, X3, K, M, NEG in ex.map(_kawalek, kaw):
            Xs.append(X); X2s.append(X2); X3s.append(X3); Ks.append(K); Ms.append(M); NEGs.append(NEG)
            g = sum(len(x) for x in Xs)
            el = time.time() - t0
            print(f"\r  {g}/{n}  {el:.0f}s  pozostało ~{el / g * (n - g):.0f}s ",
                  end="", flush=True)
    print()
    wyj.parent.mkdir(parents=True, exist_ok=True)
    tymczasowy = wyj.with_name(wyj.name + ".part")
    with open(tymczasowy, "wb") as f:
        dodatkowe = {"X2": np.concatenate(X2s)} if wersja >= 5 else {}
        if wersja >= 6:
            dodatkowe["NEG"] = np.concatenate(NEGs)
        if wersja >= 7:
            dodatkowe["X3"] = np.concatenate(X3s)
        np.savez(f, X=np.concatenate(Xs), K=np.concatenate(Ks), **dodatkowe,
                 **{k: np.concatenate([m[k] for m in Ms]) for k in POLA},
                 meta=f"n={n};seed={seed};hop={Z.HOP_ZBOCZA};nfft={Z.N_FFT_ZBOCZA};wersja={wersja};rytm={rytm};szybkie={szybkie}")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tymczasowy, wyj)
    print(f"zapisano {wyj} ({wyj.stat().st_size / 2**20:.0f} MB, {time.time() - t0:.0f} s)")


def z_biblioteki(wyj: Path, katalogi: list[Path], krok: int = 64,
                 odczyt_tylko_znane: bool = True) -> None:
    """Część zbioru (format wersji 5) z paczek biblioteki próbek (13.12).

    Po biegu 5r75 (HISTORIA 11.12): sam rytm przerw w syntetykach nie poprawił
    odczytu, więc do treningu idą prawdziwe nagrania — z kształtem zboczy,
    zanikami i zakłóceniami, których generator nie zna. Klucz z wyrównania
    (dsp/wyrownanie, mediana błędu 2,5 ms na syntetyku).

    Okna co `krok` ramek (64 = 0,32 s) — próbek jest ~2 tys., a okno 2,56 s.
    Próbki krótsze od okna POMIJANE: dopełnienie dałoby obraz z zerami,
    którego w syntetykach nie ma (13.12: 195 z 2133 próbek).
    pewnosc=odczyt (zgłoszenia — treść z odczytu samego programu): tylko
    próbki z wszystkimi słowami ze słownika, żeby nie uczyć sieci jej własnych
    pomyłek (13.12: 698 z 857)."""
    from dsp import biblioteka as B
    Xs, X2s, Ks, Ms = [], [], [], {k: [] for k in POLA}
    licz = {}
    for kat in katalogi:
        for p in B.czytaj(kat):
            nazwa = Path(kat).name
            l = licz.setdefault(nazwa, {"probki": 0, "krotkie": 0, "nieznane": 0, "okna": 0})
            l["probki"] += 1
            if p.pewnosc == "odczyt" and odczyt_tylko_znane and not p.opis.get("wszystkie_znane"):
                l["nieznane"] += 1
                continue
            if p.audio.size // Z.HOP_ZBOCZA + 1 < Z.RAMKI_ZBOCZA:
                l["krotkie"] += 1
                continue
            for o, d, k in B.tensory_sieci(p, krok=krok):
                Xs.append(np.round(np.clip(o, 0, 1) * 255).astype(np.uint8))
                X2s.append(np.round(np.clip(d, 0, 1) * 255).astype(np.uint8))
                Ks.append(np.round(np.clip(k, 0, 1) * 255).astype(np.uint8))
                for pole, klucz in (("snr_db", "snr_db"), ("wpm", "wpm"), ("tone", "ton")):
                    v = p.opis.get(klucz)
                    Ms[pole].append(np.nan if v is None else float(v))
                for pole in ("waga", "ramp_ms", "tlo_db"):
                    Ms[pole].append(np.nan)
                l["okna"] += 1
    for nazwa, l in licz.items():
        print(f"  {nazwa}: próbek {l['probki']}, pominięte krótsze od okna {l['krotkie']}, "
              f"z nieznanymi słowami {l['nieznane']}; okien {l['okna']}")
    if not Xs:
        raise SystemExit("BŁĄD: z biblioteki nie wyszło ani jedno okno")
    wyj.parent.mkdir(parents=True, exist_ok=True)
    tymczasowy = wyj.with_name(wyj.name + ".part")
    with open(tymczasowy, "wb") as f:
        np.savez(f, X=np.stack(Xs), X2=np.stack(X2s), K=np.stack(Ks),
                 **{k: np.array(v, np.float32) for k, v in Ms.items()},
                 meta=f"biblioteka={','.join(str(k) for k in katalogi)};krok={krok};"
                      f"odczyt_tylko_znane={int(odczyt_tylko_znane)};hop={Z.HOP_ZBOCZA};wersja=5")
    os.replace(tymczasowy, wyj)
    print(f"zapisano {wyj}: {len(Xs)} okien ({wyj.stat().st_size / 2**20:.0f} MB)")


def wczytaj(sciezka: Path, dolacz: list[Path] | None = None):
    """Części zbioru do jednej tablicy. Bieg 6b (06.11, 3 x 80 tys. klipów,
    8 GB): concatenate trzymało naraz części i wynik, a from_tensor_slices
    robiło trzecią kopię — 18,6 GB, OOM w WSL (24 GB). Teraz tablice
    rezerwowane raz i wypełniane część po części.
    dolacz (13.12): dodatkowe katalogi/pliki — np. okna z biblioteki próbek
    obok syntetyków, bez ruszania katalogu zbioru odniesienia."""
    pliki = []
    for s in [sciezka] + list(dolacz or []):
        pliki += sorted(s.glob("*.npz")) if s.is_dir() else [s]
    if not pliki:
        raise SystemExit(f"brak części zbioru zboczy w {sciezka}")
    dl, wejscia = [], set()
    for p in pliki:
        with np.load(p) as z:
            dl.append(z["K"].shape[0])
            wejscia.add(("X2" in z.files, "X3" in z.files))
    if len(wejscia) > 1:
        raise SystemExit(f"BŁĄD: części zbioru mają różne wejścia (X2, X3): {sorted(wejscia)} — "
                         f"okna z biblioteki pasują tylko do zbiorów wersji 5-6")
    ma_x2, ma_x3 = wejscia.pop()
    print(f"części zbioru: " + ", ".join(f"{p.parent.name}/{p.name} ({n})" for p, n in zip(pliki, dl)))
    n, X = sum(dl), None
    for i, p in enumerate(pliki):
        a = sum(dl[:i])
        with np.load(p) as z:
            if X is None:
                X = np.empty((n,) + z["X"].shape[1:], np.uint8)
                X2 = np.empty((n,) + z["X2"].shape[1:], np.uint8) if ma_x2 else None
                X3 = np.empty((n,) + z["X3"].shape[1:], np.float16) if ma_x3 else None
                K = np.empty((n,) + z["K"].shape[1:], np.uint8)
                M = {k: np.empty(n, np.float32) for k in POLA}
            X[a:a + dl[i]] = z["X"]
            K[a:a + dl[i]] = z["K"]
            if ma_x2:
                X2[a:a + dl[i]] = z["X2"]
            if ma_x3:
                X3[a:a + dl[i]] = z["X3"]
            for k in POLA:
                M[k][a:a + dl[i]] = z[k]
    return X, X2, X3, K, M


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def model_zboczy():
    from tensorflow import keras
    L = keras.layers
    wej = keras.Input((Z.RAMKI_ZBOCZA, C.N_MELS, 1), name="widmo_5ms")
    x = wej
    # pasma: 32 -> 16 -> 8 -> 4 -> 2 -> 1, czas bez zmian (co 5 ms)
    for f in (32, 48, 64, 96, 128):
        x = L.Conv2D(f, (5, 3), padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        x = L.MaxPooling2D((1, 2))(x)
    # czas: dylatacje 1..32 -> zasięg ~ +/-130 ramek (0,65 s w każdą stronę)
    for d in (1, 2, 4, 8, 16, 32):
        y = L.Conv2D(128, (5, 1), dilation_rate=(d, 1), padding="same",
                     use_bias=False)(x)
        y = L.BatchNormalization()(y)
        y = L.ReLU()(y)
        x = L.Add()([x, y])
    x = L.Conv2D(1, (1, 1), name="logit")(x)
    wyj = L.Reshape((Z.RAMKI_ZBOCZA,))(x)
    return keras.Model(wej, wyj, name="siec_zboczy")


def model_zboczy_5():
    """Dwa wejścia (20.10): mel [512, 32] jak zboczy_3 i obraz drobny
    [512, 32] (625-867 Hz co 7,8 Hz, nasza stacja na prążku 16). Każde
    zwijane po częstotliwości osobno do 1, kanały łączone (Concatenate —
    DPU je wykonuje), potem te same sploty po czasie co zboczy_3."""
    from tensorflow import keras
    L = keras.layers
    wej = keras.Input((Z.RAMKI_ZBOCZA, C.N_MELS, 1), name="widmo_5ms")
    wej2 = keras.Input((Z.RAMKI_ZBOCZA, Z.DROBNY_PRAZKI, 1), name="drobny_5ms")

    def galaz(x, filtry):
        for f in filtry:
            x = L.Conv2D(f, (5, 3), padding="same", use_bias=False)(x)
            x = L.BatchNormalization()(x)
            x = L.ReLU()(x)
            x = L.MaxPooling2D((1, 2))(x)
        return x

    a = galaz(wej, (32, 48, 64, 96, 128))          # 32 -> 1 pasmo
    b = galaz(wej2, (32, 48, 64, 64, 64))          # 32 -> 1 prążek
    x = L.Concatenate(axis=-1)([a, b])
    x = L.Conv2D(128, (1, 1), use_bias=False)(x)
    x = L.BatchNormalization()(x)
    x = L.ReLU()(x)
    for d in (1, 2, 4, 8, 16, 32):
        y = L.Conv2D(128, (5, 1), dilation_rate=(d, 1), padding="same",
                     use_bias=False)(x)
        y = L.BatchNormalization()(y)
        y = L.ReLU()(y)
        x = L.Add()([x, y])
    x = L.Conv2D(1, (1, 1), name="logit")(x)
    wyj = L.Reshape((Z.RAMKI_ZBOCZA,))(x)
    return keras.Model([wej, wej2], wyj, name="siec_zboczy_5")


def model_konst():
    """Konstelacja (02.12): zboczy_5 + trzecie wejście — ramki I/Q
    [512, 1, 5] (I, Q, M, C, R; dsp/konstelacja.ramki_iq). Kanały ramki jak
    kanały obrazu, sploty tylko po czasie (5, 1) — DPU: Conv2D/BN/ReLU,
    łączenie Concatenate jak w zboczy_5. Gałąź krótka (zasięg ±6 ramek):
    uśrednianie po elemencie i kontekst dają sploty z dylatacją za
    połączeniem, wspólne z energią."""
    from tensorflow import keras
    L = keras.layers
    wej = keras.Input((Z.RAMKI_ZBOCZA, C.N_MELS, 1), name="widmo_5ms")
    wej2 = keras.Input((Z.RAMKI_ZBOCZA, Z.DROBNY_PRAZKI, 1), name="drobny_5ms")
    wej3 = keras.Input((Z.RAMKI_ZBOCZA, 1, len(KO.KANALY_IQ)), name="iq_5ms")

    def galaz(x, filtry):
        for f in filtry:
            x = L.Conv2D(f, (5, 3), padding="same", use_bias=False)(x)
            x = L.BatchNormalization()(x)
            x = L.ReLU()(x)
            x = L.MaxPooling2D((1, 2))(x)
        return x

    a = galaz(wej, (32, 48, 64, 96, 128))
    b = galaz(wej2, (32, 48, 64, 64, 64))
    c = wej3
    for f in (32, 64, 64):
        c = L.Conv2D(f, (5, 1), padding="same", use_bias=False)(c)
        c = L.BatchNormalization()(c)
        c = L.ReLU()(c)
    x = L.Concatenate(axis=-1)([a, b, c])
    x = L.Conv2D(128, (1, 1), use_bias=False)(x)
    x = L.BatchNormalization()(x)
    x = L.ReLU()(x)
    for d in (1, 2, 4, 8, 16, 32):
        y = L.Conv2D(128, (5, 1), dilation_rate=(d, 1), padding="same",
                     use_bias=False)(x)
        y = L.BatchNormalization()(y)
        y = L.ReLU()(y)
        x = L.Add()([x, y])
    x = L.Conv2D(1, (1, 1), name="logit")(x)
    wyj = L.Reshape((Z.RAMKI_ZBOCZA,))(x)
    return keras.Model([wej, wej2, wej3], wyj, name="siec_konstelacji")


def trenuj(zbior: Path, katalog: Path, epoki: int, batch: int, bez_iq: bool = False,
           ziarno: int | None = None, dolacz: list[Path] | None = None) -> None:
    import tensorflow as tf
    from tensorflow import keras
    if ziarno is not None:
        # Powtórka z7/7b (06.12): ten sam zbiór i ta sama walidacja (rng(0)
        # niżej), inny start wag i kolejność wsadów — czy zysk z I/Q
        # przetrwa inny trening. Bez ziarna start losowy jak dotąd.
        keras.utils.set_random_seed(ziarno)
        print(f"ziarno treningu {ziarno}")
    X, X2, X3, K, M = wczytaj(zbior, dolacz)
    if bez_iq:
        X3 = None
    n = len(X)
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    nv = max(1000, n // 20)
    tr, va = idx[nv:], idx[:nv]
    print(f"zbiór {n} klipów: trening {len(tr)}, walidacja {nv}")

    def ds(ii, mieszaj):
        # Same INDEKSY w tf.data, wsad wyjmowany z numpy (bieg 6b, 06.11:
        # from_tensor_slices kopiował cały zbiór — OOM przy 240 tys. klipów).
        # CPU: inaczej from_tensor_slices ładuje dane do pamięci KARTY.
        with tf.device("/cpu:0"):
            d = tf.data.Dataset.from_tensor_slices(ii.astype(np.int64))
        if mieszaj:
            d = d.shuffle(len(ii), reshuffle_each_iteration=True)

        def wsad(j):
            j = np.sort(j)
            return (X[j], X2[j] if X2 is not None else X[j][:, :, :1],
                    X3[j] if X3 is not None else np.zeros((len(j), 1, 1), np.float16), K[j])

        obraz = lambda x: tf.cast(x, tf.float32)[..., None] / 255.0

        def na_tensory(j):
            x, x2, x3, k = tf.numpy_function(wsad, [j], [tf.uint8, tf.uint8, tf.float16, tf.uint8])
            x.set_shape((None,) + X.shape[1:]); k.set_shape((None,) + K.shape[1:])
            if X2 is not None:
                x2.set_shape((None,) + X2.shape[1:])
            wej = (obraz(x), obraz(x2)) if X2 is not None else obraz(x)
            if X3 is not None:
                x3.set_shape((None,) + X3.shape[1:])
                wej = wej + (tf.cast(x3, tf.float32)[:, :, None, :],)
            return wej, tf.cast(k, tf.float32) / 255.0

        d = d.batch(batch).map(na_tensory, num_parallel_calls=4)
        return d.prefetch(4)

    m = (model_konst() if X3 is not None else
         model_zboczy_5() if X2 is not None else model_zboczy())
    m.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss=keras.losses.BinaryCrossentropy(from_logits=True))
    print(f"sieć zboczy: {m.count_params()} parametrów")
    katalog.mkdir(parents=True, exist_ok=True)
    m.fit(ds(tr, True), validation_data=ds(va, False), epochs=epoki, verbose=2,
          callbacks=[
              keras.callbacks.ModelCheckpoint(str(katalog / "best.keras"),
                                              save_best_only=True),
              keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2),
              keras.callbacks.EarlyStopping(patience=5,
                                            restore_best_weights=True),
              keras.callbacks.CSVLogger(str(katalog / "log.csv"))])


# --------------------------------------------------------------------------
# ocena: sieć vs próg klasyczny, te same klipy
# --------------------------------------------------------------------------
def klasyczna(img: np.ndarray, ton: float) -> np.ndarray:
    """Przekrój przy tonie, moc, wygładzenie 15 ms, próg Otsu — jak grzebień."""
    db = C.DB_MIN + img * (C.DB_MAX - C.DB_MIN)
    p = (10 ** (db[:, sn.pasma_przy_tonie(ton)] / 10)).mean(axis=1)
    p = np.convolve(p, np.ones(3) / 3, mode="same")
    d = 10 * np.log10(p + 1e-12)
    return (d > tempo._prog_otsu(d)).astype(np.float32)


def _ze_znakiem(pp, tp, tol):
    out = []
    for x in tp:
        if pp.size:
            j = int(np.argmin(np.abs(pp - x)))
            if abs(pp[j] - x) < tol:
                out.append(float(pp[j] - x))
    return out


def ocen(sciezka_modelu: Path, n_na_przedzial: int, seed: int, konst: bool = False) -> None:
    """konst: klipy konstelacji (zbiór 7) także dla modelu bez I/Q."""
    from tensorflow import keras
    import tensorflow as tf
    m = keras.models.load_model(sciezka_modelu)
    rng = np.random.default_rng([seed, 99])
    print(f"model {sciezka_modelu}, {n_na_przedzial} klipów na przedział S/N "
          f"(błąd zbocza: |mediana| i 90%, przesunięcie narast./opad. ze znakiem)")
    for lo, hi in PRZEDZIALY_SN:
        imgs, drobs, kls, ms = [], [], [], []
        dwa = len(m.inputs) >= 2
        iqs = []
        while len(imgs) < n_na_przedzial:
            if konst or len(m.inputs) == 3:
                img, drob, iq, kl, mm = KO.klip_konst(rng)
            elif dwa:
                img, drob, kl, mm = Z.klip_zboczy_5(rng)
            else:
                (img, kl, mm), drob = Z.klip_zboczy(rng), None
            if mm.get("text") and lo <= mm["snr_db"] < hi:
                imgs.append(img); drobs.append(drob); kls.append(kl); ms.append(mm)
                if konst or len(m.inputs) == 3:
                    iqs.append(KO.wejscie_iq(iq))
        wej = ([np.array(imgs)[..., None], np.array(drobs)[..., None]] if dwa
               else np.array(imgs)[..., None])
        if len(m.inputs) == 3:
            wej.append(np.array(iqs)[:, :, None, :])
        p = tf.sigmoid(m.predict(wej, verbose=0, batch_size=64)).numpy()
        for nazwa, wyj in (("klasyczna", [klasyczna(i, mm["tone"]) for i, mm in zip(imgs, ms)]),
                           ("sieć", list(p))):
            b, pom, fal, pr, nar, opa = [], 0, 0, 0, [], []
            for w, kl, mm in zip(wyj, kls, ms):
                u = 1.2 / mm["wpm"] / 0.005
                r = Z.blad_zboczy(w, kl, tol_ramek=0.5 * u)
                b += r["bledy"]; pom += r["pominiete"]; fal += r["falszywe"]
                pr += r["prawdziwych"]
                (tn, to), (pn, po) = Z.zbocza(kl), Z.zbocza(w)
                nar += _ze_znakiem(pn, tn, 0.5 * u); opa += _ze_znakiem(po, to, 0.5 * u)
            b = np.abs(np.array(b)) * 5.0
            print(f"S/N {lo:3d}..{hi:3d} dB {nazwa:9s}: mediana {np.median(b):5.1f} ms, "
                  f"90% {np.percentile(b, 90):5.1f} ms; pominięte {100 * pom / pr:4.1f}%, "
                  f"fałszywe {100 * fal / pr:5.1f}%; przesunięcie "
                  f"{5 * np.median(nar):+5.1f}/{5 * np.median(opa):+5.1f} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generuj")
    g.add_argument("wyj", type=Path); g.add_argument("n", type=int)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--procesy", type=int, default=None)
    g.add_argument("--wersja", type=int, default=3, choices=[3, 5, 6, 7, 8, 9])
    g.add_argument("--rytm", type=float, default=0.0,
                   help="udział klipów z rytmem przerw z pasma (11.12; wersje 5-6)")
    g.add_argument("--szybkie", type=float, default=0.0,
                   help="udział klipów z szybką wstawką (20.12; wersje 5-6)")
    t = sub.add_parser("trenuj")
    t.add_argument("zbior", type=Path); t.add_argument("katalog", type=Path)
    t.add_argument("--epoki", type=int, default=20)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--bez-iq", action="store_true", help="zbiór 7 bez wejścia I/Q (kontrola)")
    t.add_argument("--ziarno", type=int, default=None, help="ziarno wag i mieszania (powtórka)")
    t.add_argument("--dolacz", type=Path, nargs="*", default=None,
                   help="dodatkowe katalogi/pliki części (np. okna z biblioteki, 13.12)")
    b = sub.add_parser("z_biblioteki", help="okna sieci z paczek biblioteki próbek (13.12)")
    b.add_argument("wyj", type=Path); b.add_argument("katalogi", type=Path, nargs="+")
    b.add_argument("--krok", type=int, default=64, help="krok okien w ramkach 5 ms")
    b.add_argument("--z-nieznanymi", action="store_true",
                   help="też próbki z odczytu ze słowami spoza słownika")
    o = sub.add_parser("ocen")
    o.add_argument("model", type=Path)
    o.add_argument("--n", type=int, default=150)
    o.add_argument("--seed", type=int, default=7)
    o.add_argument("--konst", action="store_true", help="klipy konstelacji (zbiór 7)")
    a = ap.parse_args()
    if a.cmd == "generuj":
        generuj(a.wyj, a.n, a.seed, a.procesy, a.wersja, a.rytm, a.szybkie)
    elif a.cmd == "trenuj":
        trenuj(a.zbior, a.katalog, a.epoki, a.batch, a.bez_iq, a.ziarno, a.dolacz)
    elif a.cmd == "z_biblioteki":
        z_biblioteki(a.wyj, a.katalogi, a.krok, not a.z_nieznanymi)
    else:
        ocen(a.model, a.n, a.seed, a.konst)


if __name__ == "__main__":
    main()
