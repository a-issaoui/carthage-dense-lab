A20 first check (2026-11-08), predictions written before the run [calc from the bandwidth sweep + d19blk]:
- 3B down 2048x11008: the engine's choice nc2 (32 tiles, 2.29 blocks/SM) 75.2 us; nc1 (64 tiles: one full wave of 56 + a tail of 8) ~+5% worse; pf1 (64 tiles at 3 blocks/SM = 42 slots: 1 wave of 42 + 22) faster than nc2 by ~3-5%.
- shapes already at >= 3.4 blocks/SM per wave or many waves (the heads): the engine's choice within 1% of the best.
