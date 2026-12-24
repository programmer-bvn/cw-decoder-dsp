CW DECODER SQ2BVN — live Morse code reading (neural network + Viterbi)
Trial version. Recordings the program could not read help a lot!
The illustrated manual (Instrukcja.pdf) is in Polish; this file is the
English summary. The program window is in English — choose "English" in
Settings (it switches after a restart).

INSTALLATION
Run DekoderCW_setup_<version>.exe. Windows may say "Windows protected your
PC" (the program is not signed) — click "More info", then "Run anyway".
No administrator rights needed. Each version installs NEXT TO the previous
ones (separate shortcut with the version number) so you can compare how the
old and the new one read the same signal. Settings and recordings are
shared; version 0.10 takes over the settings of 0.9. Remove old versions in
"Add or remove programs". A plain microphone next to the radio speaker
works too.

FIRST START
The window has three tabs: Receive, Source, Settings.
- Source: click the input that carries the audio from the radio (usually
  "USB Audio … WASAPI" for a radio with USB, or the line input). The last
  item of the list plays a saved recording as if from the radio.
- Settings: your callsign, language, CW pitch:
  - Icom radio with a CI-V/USB cable: tick "CI-V (Icom)" and choose the COM
    port (the program ONLY reads frequency, mode, CW pitch and S-meter — it
    never changes settings and never keys the radio),
  - other radios: enter the CW pitch in Hz, e.g. 600,
  - empty field: the program looks for the strongest keyed station.
  With the pitch known (from the radio or entered) the program reads only a
  station within 60 Hz of it — tune to the station.
  Keep "Suppress false characters", "Suppress clicks" and "Save sessions" on.
Then the Receive tab and "Listen". Everything is saved at once.

RECEIVE TAB
- Black text: confirmed reading. Grey: preliminary (may still change).
  Green: a word from the ham radio dictionary, a callsign or an RST report —
  spaces around them are corrected. Letters are NEVER corrected: what you
  see is what the decoder decoded.
- Hover over a callsign: a tooltip shows the country (from the prefix, works
  offline). Ctrl + click opens the station's qrz.com page in your browser.
- A+/A− text size, "Clear" clears the screen only (the session recording
  and report stay complete), "Copy" to the clipboard, "Save…" to an HTML
  or text file.
- Signal strips, newest on the right: input (audio from the radio),
  processed (station moved to 750 Hz), network's view, P(key), regenerated
  (dots and dashes rebuilt from the letters). Mouse wheel — zoom, left
  button — scroll, right button — measure time in ms, double click — back
  to live.
- "Tone above noise" and the "squelch" slider: between transmissions noise
  may produce single E/I/T. The slider blocks reading below the level;
  0 = off. Strong station: about 15-20 dB; weak station: keep it low.
- "Report": suggested RST (R from decoder confidence, S from the S-meter
  via CI-V, T from transmitter supply ripple) — a hint; the operator gives
  the report.

OPEN FILE
"Open file…" reads a whole saved file (e.g. sesje\*.wav) in a few seconds
and shows it on the strips for measurement: edges, rhythm comb, A/B cursors.

REPORT A PROBLEM
When the program misreads a station that sounds fine, click "Report a
problem" during reception or right after it. All fields are optional
(callsign, radio, what was sent, remarks). "Create report" prepares the
file (last 15 min of audio + decoded text), then "Send by e-mail", or —
with web mail — copy the address and subject and drag the file into the
message. Session recording must be on (it is by default).
Reports go to: programmer.bvn@gmail.com (subject: [CW-DECODER] RAPORT ...).

NEW VERSION
When GitHub has a newer version, a red bar with a "Download the new
version" button appears above the tabs.

FILES (Documents\DekoderCW)
- sesje — audio and text of each session,
- raporty — prepared reports,
- slownik_osobisty.txt — your own words (name, QTH, friends) shown in green,
- ustawienia.ini — program settings,
- dziennik.txt — program log (useful when something goes wrong).

The program only RECEIVES. Closing the window ends and saves the session.
Prefix list: Jim Reisert AD1C, www.country-files.com
Source code (GPL-3.0): https://github.com/programmer-bvn/cw-decoder-dsp
