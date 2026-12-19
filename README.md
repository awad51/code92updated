# CAXAI: Causally Aligned Explainable Malware Detection (synthetic-data implementation)

This is a reference implementation of the paper *"Causally Aligned Explainable Deep Learning for
Adversarially Robust Malware Detection and Trust-Calibrated Classifications"*. It includes:

* a **synthetic malware dataset generator**: Windows-PE-like (EMBER-style) and Android-like (Drebin-style)
  programs, each made of an opcode sequence, a top-300 API-call vector and a control-flow graph,
* the full **five-stage pipeline**: SIMRL, EC-ASG, CACN, EG-DCN and REPO-XAI (Eqs. 1-13),
* **five baselines** that match the comparison rows of Tables 2-10,
* the complete **evaluation protocol** for Tables 2-10, Figs. 4-7 and the REPO-XAI Pareto front,
* a **desktop GUI** (Tkinter + matplotlib) and a command-line runner.

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```
You need Python 3.10 or newer. Tkinter comes with the python.org installers on Windows and macOS.
On Ubuntu, install it with `sudo apt install python3-tk`.

## Run the GUI

```bash
python gui.py
```
1. **Dataset**: choose a size preset (or edit the values) and click *Generate dataset*. You can also browse random programs here.
2. **Train & evaluate**: choose a preset and the baselines, then click *Run full experiment*. Training curves and a log update live, and *Stop* is available at any time.
3. **Results tables**: Tables 2-10 recomputed on your run. *Export all results...* writes CSV/Markdown/JSON files and PNG figures.
4. **Figures**: Figs. 4-7, the REPO-XAI Pareto front and the training curves.
5. **Inspect sample**: pick any test program, optionally obfuscate it or attack it (PGD-Exp / adaptive). It shows every model's
   prediction, the EG-DCN calibrated confidence, the coherence score, an attribution chart (ground-truth causal features in blue)
   and the causal intervention effects.
6. **About**: the method in one page.

You can save the whole session (data, models and results) with *Save session...* and reload it later.
`results_example/session.pt` is a finished run, so you can open the GUI and press *Load session...*
to see everything without training.

## Run from the command line

```bash
python run_experiment.py --preset fast --out results --save results/session.pt
```
The presets are `fast` (about 11 min on a 4-core CPU), `balanced` (about 30-40 min) and `paper` (the paper's hyper-parameters:
sequence length 2000, 500 CFG nodes, lr 1e-4, 80 epochs, 10 EC-ASG steps; this one needs a long run or a GPU-class machine).

## How the paper maps to the code

| Paper | Code |
|---|---|
| Eq. 1: φ1 opcode (128-d), φ2 API (96-d), φ3 CFG (128-d), Φ fusion (256-d) | `models.py` `OpcodeEncoder`, `ApiEncoder`, `CFGEncoder`, `MultiModalDetector.fusion` |
| Eq. 2-3: SIMRL invariance and classification losses | `train.py` `train_simrl`, `sim_loss` |
| T(x): dead code 5-15 %, reordering windows 3-7, benign API padding, packing | `synthetic.py` `obfuscate` |
| Eq. 4-5: EC-ASG, explanation divergence with drift < 0.12, up to 10 steps | `attacks.py` `ec_asg` |
| Eq. 6: explanation robustness loss | `train.py` `proposed_losses` (`l_exp`) |
| Eq. 7: CACN causal loss with do(x_i) interventions | `explain.py` `intervention_effects`, `l_causal` |
| Eq. 8: attribution stability loss, heavier below 65 % overlap | `l_stab` |
| Eq. 9-10: EG-DCN calibrated confidence and MSE loss (weight 0.2) | `models.py` `EGDCN`, `train.py` `fit_calibrator` |
| Eq. 11-12: global objective and REPO-XAI Pareto optimisation | `train.py` `proposed_losses` (J), `repo_xai` |
| Eq. 13: output (ŷ, p̂, A*) | GUI *Inspect sample* |
| Loss weights 1 / 0.3 / 0.25 / 0.15 / 0.2, batch 64, Adam, lr x0.5 after epoch 50 | `TrainConfig` |
| Tables 2-10, Figs. 4-7 | `metrics.py`, `plots.py` |

## The synthetic data

There are five classes (benign, trojan, ransomware, spyware, loader) on two platforms. Family-specific opcode motifs and API calls
are the **causal** features, and the generator knows them. That means causal-alignment claims can be checked against
ground truth (Table 6, second column). Packer and anti-debug APIs are **correlated** with malware but not causal. This
is the shortcut that produces false positives on obfuscated benign installers. The test contexts are EMBER-like PE, Drebin-like
Android, heavily obfuscated benign programs, and polymorphic malware (instruction substitution, reordering and junk code).

## Threat model used by the attacks

The attacker only modifies malicious programs (evasion). They can add up to 10 distinct API calls, which is up to +1.5 in log-count.
Opcode embeddings can move inside an L∞ ball of 0.05 × the embedding std, and CFG block features inside an L∞ ball of 0.2.
FGSM-Exp is one step, PGD-Exp is 10 steps, and the adaptive XAI attack is 20 steps × 2 restarts with a loud objective and a
stealthy (explanation-preserving) objective. All of these can be changed in `TrainConfig`.

## Where this implementation has to make choices the paper leaves open

* The baselines are simplified stand-ins that share one interface (see `models.py`). They are not the original authors' code.
* Eq. 3 and Eq. 12 are not well defined as printed. Eq. 3 is implemented as cross-entropy. Eq. 12 is implemented as an explicit Pareto search over ω,
  and the deployment point is the candidate with the best worst-case normalised objective.
* Eq. 9 uses σ(α·logit p + β·(s−0.5) + γ) instead of σ(αp + βs). This keeps it monotone and lets α act as a temperature.
* EC-ASG adds a cross-entropy term (μ = 1) to the explanation divergence of Eq. 5. Without it, adversarial training gave no robustness.
  Set `mu=0` in `ec_asg` for the pure form.
* Eq. 2 is computed on direction-normalised embeddings. The raw squared norm with weight 0.3 collapsed the representation.

## About the numbers

The numbers are produced by your run on synthetic data. They are **not** the values printed in the paper, which came
from EMBER and Drebin. See `results_example/tables.md` for one fast-preset run (seed 7, 4-core CPU).
