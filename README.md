<img src="banner.svg" width="100%" alt="Railweave quest card">

# railweave

Single-file deterministic railway network designer (`entry.py`) for the [Beat the slime mould](https://github.com/LordSecretive/beat-the-slime-mould) benchmark. Given only a 60x60 km population grid and up to 50 density peaks, it outputs a 2-edge-connected track graph that beats real urban rail systems on coverage, directness, and cut-off resilience using less total track.

## Method

1. **Adaptive density targets.** From the input grid alone (`p2k`, `p500`, 15 km radial share `in15`, and top-500 cell share `t500`), it sets continuous detour and coverage targets without city names or stored networks.
2. **Exact MILP 2-ECSS backbones.** It solves minimum 2-edge-connected spanning subgraphs over all 50 peaks via SciPy HiGHS (`scipy.optimize.milp`) under both Euclidean and density-weighted costs, then runs edge-pair pinching, zero-cost crossing planarization, targeted 1-swaps, and Fermat Steiner Y-junctions to reach the detour budget with zero peak bridges (`cut_off_share = 0.000`).
3. **Density-guided bending and 3-row corridor growth.** Backbone edges bend into nearby dense cells within the detour slack. Remaining coverage grows via pre-scored sub-interval horizontal corridors aligned to the 0.927 km raster rows (covering three rows with one line), vertical corridors, and disk-boundary stubs.
4. **Multi-pass shrink-wrap pruning.** Post-coverage passes planarize crossings, reverse-delete redundant links, polar shrink-wrap leaves, re-attach spurs, absorb T-junction spurs into V-bends, merge non-core Fermat Y-junctions, and relax interior junctions with Weiszfeld updates and coordinate descent.

## Practice results

Measured with the kit scorer (`python score.py`, Python 3.12, Linux):

| City | Score | Track (km) | Real (km) | People near | Detour | Cut off | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Berlin | 38.1 | 351.0 | 922.2 | 0.703 (real 0.642) | 1.454 (real 1.498) | 0.000 (real 0.035) | 61 |
| Madrid | 60.4 | 429.0 | 710.4 | 0.810 (real 0.734) | 1.404 (real 1.454) | 0.000 (real 0.128) | 54 |
| Seoul | 54.6 | 600.5 | 1100.8 | 0.786 (real 0.725) | 1.397 (real 1.422) | 0.000 (real 0.048) | 93 |
| Vienna | 61.9 | 376.9 | 608.6 | 0.711 (real 0.680) | 1.456 (real 1.596) | 0.000 (real 0.271) | 35 |
| Warsaw | 95.2 | 400.9 | 421.1 | 0.677 (real 0.509) | 1.406 (real 1.586) | 0.000 (real 0.385) | 46 |
| **Average** | **62.0** | **5 / 5 beaten** | | | | | |

On an additional out-of-sample test set of 30 cities across six continents built with the kit `city.py` generator, `entry.py` beat the real railway on all three metrics in **30 of 30** cities (average score **87.6**, and **83.6** across the 22 cities in the 3-13M population band). Repeated runs across different `PYTHONHASHSEED` values produce byte-identical JSON outputs.

## Usage

Requires Python 3.12 and the kit dependencies (`numpy`, `scipy`, `networkx`):

```bash
python entry.py city.json network.json
```

To score inside a checkout of `beat-the-slime-mould`:

```bash
cp entry.py /path/to/beat-the-slime-mould/entry.py
cd /path/to/beat-the-slime-mould
python score.py
```

## Credits

| Source | Use | License |
|---|---|---|
| [LordSecretive/beat-the-slime-mould](https://github.com/LordSecretive/beat-the-slime-mould) | Benchmark interface, scorer, poster script, and practice cities | No SPDX license listed in upstream repo |
| [WorldPop 2020](https://www.worldpop.org/) | 1 km UN-adjusted population grids used by the kit | CC BY 4.0 |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) | Reference railway networks used by the kit | ODbL |
| [NumPy](https://numpy.org/) / [SciPy](https://scipy.org/) / [NetworkX](https://networkx.org/) | Array math, HiGHS MILP, sparse shortest paths, graph utilities | BSD-3-Clause (HiGHS: MIT) |
| Tero et al., *Science* 327 (2010) | Slime mould baseline concept referenced by the kit | Academic paper |
