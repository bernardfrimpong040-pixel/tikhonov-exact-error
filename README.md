# The exact worst-case error of a Tikhonov solution computed from a few matrix–vector products

Python code for the paper of the same name by Bernard Frimpong (Akron, Ohio, USA; [ORCID 0009-0006-2214-252X](https://orcid.org/0009-0006-2214-252X)).

A matrix `A` is known only through a few products `Y = A X`. The paper gives the smallest ball that contains the Tikhonov solutions of all matrices with the same products. The scripts test its statements on random problems and draw Figures 1 and 2. Such tests do not replace the proofs in the paper.

## Run everything

```
python -m pip install -r requirements.txt
python scripts/run_all.py
```

This takes less than a minute on most computers. It saves what the scripts print in `my_output/` and compares it with `expected_output/`. It ends with `ALL SCRIPTS PASSED`. The last printed digits can differ slightly between computers.

## What each script does

| Script | What it tests |
|---|---|
| `scripts/check_1_theorems.py` | Theorems 1, 2 and 3, the corollaries, Proposition 1 |
| `scripts/check_2_errors_and_links.py` | Products with errors, links to older Krylov formulas, Proposition 2 |
| `scripts/check_3_comparison.py` | Proposition 2: the comparison with the best deterministic method |
| `scripts/check_4_small_examples.py` | Two small examples |
| `scripts/figure_1.py` | The small example of the introduction and Figure 1 (writes to `images/` and `data/`) |
| `scripts/figure_2.py` | The heat conduction example and Figure 2 (writes to `images/` and `data/`) |
| `scripts/run_all.py` | Runs all of the above |

Every line of code has its explanation in a comment above it. The random numbers have fixed seeds.
The code was written with the help of Claude (Anthropic).

## Contact

bernardfrimpong040@gmail.com
