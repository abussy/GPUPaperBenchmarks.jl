# Single-core vs best parallel CPU timings (10 SCF steps + forces)

Single CPU = 1 MPI rank × 1 thread. Best parallel = fastest of all benchmarked rank × thread configurations, speedup against the single-core run in parentheses. Times in seconds.

| System | Single CPU (s) | Best parallel (s) | MPI ranks × threads |
|:-------|---------------:|------------------:|:--------------------|
| Al_primitive | 2.0 | 0.4 (5.0×) | 32 × 1 |
| Al_supercell | 3413.9 | 2331.7 (1.5×) | 1 × 12 |
| CoPt_primitive | 179.3 | 9.3 (19.2×) | 16 × 12 |
| CoPt_supercell | 360.3 | 77.1 (4.7×) | 1 × 12 |
| GaAs_110_slab | 14658.7 | 597.2 (24.5×) | 4 × 12 |
| Au_111_slab | 1299.6 | 112.0 (11.6×) | 2 × 12 |
| hBN_primitive | 22.7 | 6.0 (3.8×) | 4 × 8 |
| hBN_supercell | 903.4 | 201.0 (4.5×) | 2 × 12 |
| Fe_primitive | 12.7 | 2.4 (5.4×) | 8 × 4 |
| Fe_supercell | 8038.0 | 2780.9 (2.9×) | 1 × 12 |
| MgO_primitive | 11.4 | 1.0 (11.4×) | 32 × 2 |
| MgO_supercell | 1020.7 | 294.8 (3.5×) | 2 × 12 |
| MoS$_2$_primitive | 119.1 | 15.7 (7.6×) | 16 × 12 |
| MoS$_2$_supercell | 9889.7 | 1012.4 (9.8×) | 2 × 12 |
| Si_primitive | 4.1 | 0.8 (5.2×) | 16 × 2 |
| Si_supercell | 605.5 | 298.2 (2.0×) | 2 × 12 |
| ZrO$_2$_primitive | 40.3 | 5.6 (7.2×) | 4 × 8 |
| ZrO$_2$_supercell | 5851.1 | 1169.4 (5.0×) | 2 × 12 |
