# Oracle sanity report (source: real)

- table: 170 queries x 141 memories, seed 7
- utility min / median / max: -28.1535 / 0.0000 / 45.1553
- share of pairs useful (u > 0.02): 0.356
- share of pairs harmful (u < -0.02): 0.109
- queries with no useful memory: 0.518
- mean utility, same regime: 0.4690
- mean utility, other regime: 0.2993

| context | mean latent error | median latent error |
|---|---|---|
| no memory | 4.5717 | 0.4932 |
| random 5 | 4.1593 | 0.1912 |
| oracle top 5 | 3.5029 | 0.1340 |
| oracle bottom 5 | 5.4819 | 0.8324 |
