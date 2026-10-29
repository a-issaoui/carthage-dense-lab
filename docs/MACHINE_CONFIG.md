# Machine configuration (HP laptop, i7-10750H + GTX 1650 4 GB)

What is set on the measuring machine, why, how to check it and how to undo it. Adapted 2026-10-28 from the historical
repository's `docs/MACHINE_CONFIG.md` (last changed there 2026-10-16); every setting below was re-checked on this
machine on 2026-10-28 with the commands in "Check". `tools/measuring_lock.py` prints this state when it takes the GPU
lock and warns when the CPU energy preference is not `performance`.

## Hardware

- GPU: GTX 1650, sm_75, 4 GB GDDR6 on a 128-bit bus (6,001 MHz reported memory clock: 192 GB/s theoretical). Measured
  VRAM bandwidth: `build/membw` (`reports/performance/membw.jsonl`); 188.1 GB/s read in the historical hardware bench
  (`reports/imported/gpu-deea3db/hwbench_2026-09-28.txt`).
- CPU: Intel i7-10750H, 6 cores / 12 threads.
- RAM: one 32 GiB DDR4 DIMM (Bottom-Slot 2) at 2,933 MT/s, single channel: 18.7-21.2 GB/s measured with EPP
  `performance` (the CPU-side limit for GPU + CPU models, ROADMAP Track L).
- GPU / driver: stock (no overclock, no clock locks, GSP firmware as shipped; user decision 2026-10-16).

## Power: tuned profiles (driven by GNOME's Power Mode through tuned-ppd)

| GNOME Power Mode | tuned profile | CPU energy preference (EPP) | when |
| --- | --- | --- | --- |
| Balanced (default at boot) | m3-balanced | **performance**, energy_perf_bias performance | on AC |
| Balanced, on battery | m3-balanced-battery | balance_power, energy_perf_bias normal | on battery |
| Performance | m3-performance | performance | optional |
| Power Saver | powersave | power-saving | optional |

**Why `performance`:** under `balance_performance`, Intel's HWP down-clocked cores that wait on memory to ~2.3-2.5 GHz,
cutting DRAM read bandwidth from ~20 to ~16 GB/s (-20-25%), the CPU side of every GPU + CPU model.

**Heat is bounded by thermalctl** (`/usr/local/lib/thermalctl`, never modified by Carthage work): CPU capped at
4.2 GHz / RAPL 35-45 W when only the CPU works, **3.0-3.4 GHz / 30-35 W while the GPU is busy** (seen 2026-10-28:
`mode=gpu-active cap=3400MHz rapl=30/35W`). Consequences measured in the historical repository: CPU-heavy runs slow as
the package heats (the 7B's CPU residual grew from ~76 to 104-166 ms per pass at 71-82 °C), a short-run gain can vanish
in a 5-minute run, and pinning the memory-controller clock made the 7B slower by taking power from the cores
(`gpu:docs/BPTS_NATIVE.md`). Larger dense models also hold a lower GPU clock in 10-minute runs (1,710-1,755 MHz for
1B / 1.5B / 3B vs 1,785 MHz for the 0.6B, `gpu:results/step5/PREREG_E1.md`). Speed claims for CPU-heavy configurations
therefore come from sustained runs.

## Check (no sudo)

```
tuned-adm active                                                         # expect: m3-balanced (on AC)
cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference   # expect: performance on AC
cat /run/thermalctl.status                                               # thermalctl alive: mode / cap / temps
systemctl --user is-active vram-watchdog                                 # expect: active
```

## Undo (restore the original profiles)

```
sudo cp /etc/tuned/m3-balanced.tuned.conf.bak-20261016 /etc/tuned/profiles/m3-balanced/tuned.conf
sudo cp /etc/tuned/m3-balanced-battery.tuned.conf.bak-20261016 /etc/tuned/profiles/m3-balanced-battery/tuned.conf
```

then switch GNOME Power Mode away and back to Balanced (tuned re-applies the profile).

## Other settings

- VRAM watchdog (`~/.local/bin/vram-watchdog.sh`, user service `vram-watchdog`): kills non-Carthage GPU programs above
  3,600 MiB total. The baseline harness applies its own stricter cap, 3,400 MiB (`VRAM_KILL_MB=3400`), to every row.
  A configuration sized to exactly the cap failed to allocate when another process held a few MiB; keep a margin
  (the historical repository required 20 MiB, `gpu:docs/FOUND_ISSUES.md`).
- EC reset (if the firmware ever caps power after overheating): power off, unplug the charger, hold the power button
  15-30 s, plug back in, power on.
