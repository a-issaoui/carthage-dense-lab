# Stage 7 prediction, written 2026-11-19 11:30 before row 1 [estimate]
Basis: kat_off (llama.cpp, 26/32, 3,802 s) decomposed [measured from its record]: timeouts 750 s (2 x 375),
TTFT sum 951 s (median 4.11 s), decode 2,081 s at median 18.26 tok/s, other ~20 s.
Native per turn [measured, preflight drynegate + G621 dry rows]: decode 27.5-34.5 tok/s, warm TTFT 2.6-3.1 s.
- decode: 2,081 x 18.26 / 29 = 1,310 s
- TTFT: ~0.75 x 951 = 710 s (+-30%: the 512-row reuse grid replays up to 511 rows per turn)
- timeouts: 2-4 x 375 = 750-1,500 s
- row wall: 2,800-3,550 s, central 3,150 s
- solved: another draw of the same model at a different quantisation and numerics: 23.6 +- 1.6 (G477) -> 20 to 27
- tasks/h: central 23.6 / 0.875 h = 27 (range 21 to 33)
