Predictions before the sweep (2026-11-08) [calc / estimate from the 45 captures' achieved GB/s, E89 / D19]:
1. W4, grid >= ~2,000 (heads' shape): 183-185.5 GB/s [measured analogue: heads 182.6-185.4].
2. W4, grid 280-344, ~55 KB per block (gate/up shape): 175-177 GB/s.
3. W4, single wave (grid <= 56 at 4 blocks/SM), K >= 8,960 (down shape): 165-169 GB/s.
4. At fixed K the GB/s is monotone non-decreasing in N (more waves: a smaller drain share) [hypothesis under test].
5. Toy vs capture at the same shape after E88's control normalisation: within 3.5%.
tail: excess over the bytes curve tracks ceil(g/14)/(g/14): largest at 16 / 21-32 tiles, ~0 at 14 / 28 / 42 / 56 [hypothesis]
