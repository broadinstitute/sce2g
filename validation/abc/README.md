# Legacy validation

Pinned environment (`pixi.toml`) and scripts that run the legacy ABC pipeline (commit `92ac503`).
Outputs go to `/scratch/$USER/abc-model` (`ABC_WORK` changes it).

| Script | Produces |
|---|---|
| `make_goldens.sbatch` | chr22 golden outputs for configurations a–h (`golden/92ac503`) |
| `make_scatac.sh` | synthetic fragments, per-group tagAlign files and their legacy outputs |
| `make_mini.sh` | the small inputs and legacy outputs in `tests/data/mini` |
| `bench_genome.sh` | genome-wide K562 run of both pipelines, with timings |
| `conventions.py` | effect of changing method conventions on the genome-wide K562 predictions |

```bash
cd validation
sbatch make_goldens.sbatch
```
