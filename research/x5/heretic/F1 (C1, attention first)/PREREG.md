# F1 probe - interpretation fixed BEFORE any compile/count (2026-10-31)
Thresholds: as given in the task (static <=168 us/layer, conservative <=269, 0 spills at 4x4, code_edit B >= 5.0x;
KILL static >269, spills unavoidable, conservative replay code_edit B < 4.5x).
Ambiguities resolved now:
1. "prefill flash kernel (kernels/carthage_prefill_flash.cu, measured 11.2-14.8%)": the file is PA2; the 11.2-14.8%
   figure in c1_ceiling.py belongs to PA1 (prefill_attention_kv1_kernel, the kernel the 1.5B profile actually ran,
   because PA2 refuses G=6). Decision rule uses the literal kernel FILE: max(d) over {decode_attention_kv1_kernel R16
   L2048, PA2 measured}. The derate including PA1 is reported as a sensitivity only.
2. Replay kmax: c1_attonly at kmax 15 and 63 (the two kmax values the existing plan used); verdict uses the LOWER of
   the two code_edit set-B speedups (conservative).
3. Clock 1.5 GHz, 56 SMSPs, FFMA 2 cycles/warp-instr/SMSP, MUFU 8 cycles/warp-instr/SMSP, issue 1/clk/SMSP,
   shared memory 128 B/clk/SM (LDS cycles counted as wavefronts; broadcast analysis stated per kernel).
