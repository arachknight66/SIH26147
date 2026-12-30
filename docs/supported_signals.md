# Supported signals

One signal at a time, with 2.6 or more samples per symbol. The levels are signal energy per
symbol over noise density (Es/N0), measured on generated signals with clock error, drift, echoes
and converter faults.

| Signal | Bits recovered from about | Notes |
|---|---|---|
| BPSK, DBPSK | 7 dB | |
| QPSK, DQPSK, OQPSK | 10 dB | a long OQPSK recording can slip near this level |
| 8PSK | 15 dB | |
| 16-QAM | 17 dB | |
| 64-QAM | 23 dB | |
| 256-QAM | 29 dB | needs a clean receiver and a few thousand symbols |
| MSK, GMSK, GFSK | 8 to 9 dB | two levels; Gaussian filter of BT 0.3 or wider |
| 2-FSK, 4-FSK, 8-FSK | 11 dB | 4-FSK and 8-FSK without pulse shaping |

"From about" means that fewer than 1 bit in 100 is wrong. Uncoded frames need 2 to 4 dB more.

| Coding | Status |
|---|---|
| None, with marker and checksum | supported |
| CCSDS Reed-Solomon (255,223) and (255,239), depth 1 to 5 and 8, shortened, scrambled | supported |
| K=7 convolutional code at 1/2, 2/3, 3/4, 5/6, 7/8, alone or inside CCSDS Reed-Solomon | supported |
| LDPC | only one block at a time, with your own matrix |
| Turbo codes, DVB-S2, LTE, polar codes | not supported |

Not supported: OFDM, spread spectrum, LoRa, analog voice, several signals in one recording,
frames whose length is written in their header (declare one profile for each length), and
symbols shaped so tightly that fewer than 2.6 samples remain for each.
