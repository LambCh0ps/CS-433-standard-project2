# _Overfit.exe: a math & code LLM under 3e18 FLOPs_

# Abstract

In this project, we train a small language model **from scratch** with a fixed compute budget of
3e18 FLOPs and try to score as high as possible on a hidden suite of grade-school math and basic Python problems.

Every FLOP spent on one stage is a FLOP lost for another, so the question is: **how should a fixed budget be
spent?**

First, we choose the model size with an iso-FLOP sweep and a Chinchilla-style scaling fit [[1]](#references) [[2]](#references).
Second, we compare data recipes for math and for code in pretraining and in SFT.
Third, we measure how much RL is worth buying.
Finally, we combine the best choices into one recipe, let a script split the budget between the stages, and rebuild
the model from scratch with a single runner.

Our submission, a d14 model (164M parameters), scores **36.93** on the validation suite (packaged submission:
37.06) at **100.21% of B** (within the 5% tolerance).

| Stage | Setting | FLOPs | Share of B |
|---|---|---|---|
| Pretraining | d14, `fineweb:0.65,finemath:0.35`, 4813 steps × 512 × 1024 tokens | 2.876e18 | 95.85% |
| SFT | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1`, 40 steps × 512 | 2.390e16 | 0.80% |
| RL | 4e7 math + 2e7 code tokens | 1.069e17 | 3.56% |

Subsets scoring: mbpp_easy 2.2, python_math 41.0, arithmetic 78.0, gsm8k_easy 26.5.

# Data

We only use datasets from the course registry, built with `scripts/prepare_data.py`
against the validation suite: FineWeb [[3]](#references) and FineMath [[4]](#references) for pretraining; GSM8K [[5]](#references), MBPP [[6]](#references), TinyGSM [[7]](#references) and SmolTalk [[4]](#references)
for SFT and GSM8K, MBPP, TinyGsm for RL. The details of each source are
in the data card, [`configs/data_card.json`](configs/data_card.json).

# Research Questions

We aim to answer the following research questions:

- Which model size makes the best use of the budget?
- How should the budget be split between pretraining, SFT and RL?
- How much RL is worth buying?
- Does code in the pretraining data help the code tasks or is SFT enough?

# Methods

We used the following methods to help us answer our research questions:

- For the model size we ran an iso-FLOP sweep (12 models, 3 budgets) and fitted the minima and a parametric
  loss L(N, D) = E + A/N^α + B/D^β (approaches 2 and 3 of [[1]](#references)) with a bootstrap over the depths.
- For the split between stages we wrote a budget allocator, which charges SFT and RL with what the recipe asks for and
  gives the rest of the budget to pretraining.
- For the amount of RL we trained the same SFT checkpoint with 1e7 to 8e7 math tokens and later with math + code.
- For the data recipes we ran full-budget ablations (code in pretraining vs. M BPP in SFT, math vs. code focus).

### Reproducing our submission

**Requirements.** The runner installs [uv](https://docs.astral.sh/uv/) if
needed and the dependencies with `uv sync --extra gpu` ([`requirements.txt`](requirements.txt)
for pip).

**Check the plan first** This prints the compute of each stage before anything is trained:

```bash
python -m scripts.allocate_budget --config configs/recipes/final.json
```

**Run it.** From the repository root:

```bash
NPROC=4 bash runs/experiment.sh          # NPROC = number of GPUs on the machine
```

[`runs/experiment.sh`](runs/experiment.sh) runs, in order:

1. **Data:** builds the pretraining and SFT data of [`configs/data/final.json`](configs/data/final.json) and the RL problems with the course pipeline.
2. **Tokenizer:** trains the fixed course tokenizer.
3. **Pretraining:** d14 on `fineweb:0.65,finemath:0.35`, for the number of steps the allocator leaves (4813 from our run).
4. **SFT:** 40 steps on `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1`, then an evaluation (`results/d14_final_sft.json`).
5. **RL:** 4e7 math and 2e7 code tokens with the course RL stage.
6. **Evaluation** on the validation suite, with the budget report (`results/d14_final_rl.json`).
7. **Packaging:** `submission/` with the checkpoint, tokenizer, data card and a copy of the runner.

| Variable | Default | Meaning |
|---|---|---|
| `NPROC` | 1 | number of GPUs (`torchrun` when > 1) |
| `NANOCHAT_BASE_DIR` | `~/.cache/nanochat` | where data, tokenizer and checkpoints go; use an empty one to rebuild from scratch |
| `TAG` | `d14_final` | name of the checkpoints |

**Check the result.** The evaluation must end with `status: OK, within budget`. To evaluate the packaged submission
exactly as the graders do:

```bash
python -m scripts.evaluate --submission submission/
```

Expect a final score around 37% and 100.2% of budget, RL sampling makes the score vary by a few points between runs.

### Reproducing our experiments

Each job lists in its header the command that launches it. The SLURM headers are set for Kuma (`--account=cs-433`,
partition `l40s`); change them for another cluster/logins. The results of our runs are in [`artifacts/`](artifacts/).

| Experiment | Job | Needs first | Results |
|---|---|---|---|
| Iso-FLOP sweep (12 points) | `sbatch runs/sweep_isoflop.sbatch` | – | `sweeps/isoflop_v1/` |
| Scaling fit and plot | `python -m scripts.fit_scaling --config configs/sweeps/isoflop_v1.json` | the sweep | `sweeps/isoflop_v1/scaling_fit.*` |
| d16 at full budget | `sbatch runs/d16_full.sbatch` | – | `sweeps/full_runs/` |
| Amount of RL (6 runs) | `sbatch runs/rl_scaling.sbatch` | Felix's d14_math SFT checkpoint | `sweeps/rl_scaling/` |
| Code in pretraining vs. MBPP in SFT | `sbatch runs/d14_code.sbatch` | Felix's d14_math base checkpoint | `sweeps/d14_code/` |
| RL on the code-focused model | `sbatch runs/noe_rl.sbatch` | Noé's SFT checkpoint | `sweeps/noe_rl/` |
| Code error analysis | `evaluate --submission submission/ --families code --save-outputs results/final_code_outputs.jsonl`, then `python -m scripts.code_errors --outputs results/final_code_outputs.jsonl` | the submission | printed |

The recipe lives in [`configs/recipes/final.json`](configs/recipes/final.json); the runner reads the pretraining steps
from [`scripts/allocate_budget.py`](scripts/allocate_budget.py), so a change of recipe stays on budget.
Python dependencies: `uv sync --extra gpu` (or [`requirements.txt`](requirements.txt)).
The files the course gives are unchanged.
The starter code and its documentation are in the course repository,
[epfml/CS433-project-build-your-own-llm](https://github.com/epfml/CS433-project-build-your-own-llm).

# Contributions

Felix Alfred Constantin: math data mixtures (FineMath [[4]](#references), GSM8K [[5]](#references), TinyGSM [[7]](#references)), the pretrained base of our recipe, math
error analysis, report introduction and math section

Noé Staeheli: code data mixtures (CodeParrot [[8]](#references) with quality filter, MBPP [[6]](#references), Magicoder [[9]](#references)), code-focused model, code error
analysis, report code section and conclusion

Alan Liesenborghs: model size and scaling study, budget allocator, RL scaling, final experiment runner, report
budget and scaling section

# Project structure

```text

.
├── README.md                               # Project overview, methods and results
├── requirements.txt                        # Pinned dependencies (uv.lock is the reference)

├── runs/
│   ├── experiment.sh                       # Final runner: rebuilds the submitted model from scratch
│   ├── experiment.sbatch                   # The same as a SLURM job (4 GPUs)
│   ├── sweep_isoflop.sbatch                # Iso-FLOP sweep
│   ├── d16_full.sbatch                     # d16 against d14 at full budget
│   ├── rl_scaling.sbatch                   # Amount of RL on one SFT checkpoint
│   ├── d14_code.sbatch                     # Code in pretraining vs. MBPP in SFT
│   ├── noe_rl.sbatch                       # RL on the code-focused SFT model
│   ├── collect_artifacts.sh                # Copies the results of the runs into artifacts/
│   └── baseline.sh, smoke_cpu.sh           # Course baseline and smoke test

├── configs/
│   ├── recipes/final.json                  # Our recipe (model, mixtures, steps, RL tokens)
│   ├── data/final.json                     # Data of our submission
│   ├── data_card.json                      # Data card given to make_submission
│   └── sweeps/                             # Iso-FLOP sweep configs

├── scripts/
│   ├── allocate_budget.py                  # Pretraining steps = budget left after SFT and RL
│   ├── sweep_isoflop.py                    # Runs and collects the iso-FLOP sweep
│   ├── fit_scaling.py                      # Iso-FLOP minima, L(N, D) fit, bootstrap, plot
│   ├── code_errors.py                      # Failed code answers sorted by kind of failure
│   └── ...                                 # Course scripts: data, tokenizer, training, evaluation, packaging

├── artifacts/
│   ├── isoflop_v1/                         # One json per sweep point, summary.csv, scaling fit and plot
│   ├── rl_scaling/, d14_code/, noe_rl/     # Evaluations of the ablations
│   ├── full_runs/                          # d16 evaluations
│   └── final/                              # Final run: evaluations, data card, manifests, log

├── nanochat/, tasks/, solvers/, data/val/  # Course code, a fork of nanochat [10] (unchanged)
```

# References

1. J. Hoffmann et al. *Training compute-optimal large language models* (Chinchilla). NeurIPS, 2022. [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
2. J. Kaplan et al. *Scaling laws for neural language models*. 2020. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361)
3. G. Penedo et al. *The FineWeb datasets: Decanting the web for the finest text data at scale*. NeurIPS Datasets and Benchmarks, 2024. [arXiv:2406.17557](https://arxiv.org/abs/2406.17557)
4. L. Ben Allal et al. *SmolLM2: When smol goes big, data-centric training of a small language model* (FineMath, SmolTalk). 2025. [arXiv:2502.02737](https://arxiv.org/abs/2502.02737)
5. K. Cobbe et al. *Training verifiers to solve math word problems* (GSM8K). 2021. [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)
6. J. Austin et al. *Program synthesis with large language models* (MBPP). 2021. [arXiv:2108.07732](https://arxiv.org/abs/2108.07732)
7. B. Liu et al. *TinyGSM: achieving >80% on GSM8k with small language models*. 2023. [arXiv:2312.09241](https://arxiv.org/abs/2312.09241)
8. CodeParrot-clean, deduplicated Python files from GitHub. [huggingface.co/datasets/codeparrot/codeparrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean)
9. Y. Wei et al. *Magicoder: Empowering code generation with OSS-Instruct*. ICML, 2024. [arXiv:2312.02120](https://arxiv.org/abs/2312.02120)
10. A. Karpathy. *nanochat: The best ChatGPT that $100 can buy*. 2025. [github.com/karpathy/nanochat](https://github.com/karpathy/nanochat)
