# LLVM IR Pass Cost Model

Predicts, from cheap static features of a function's LLVM IR, **how much an optimization pass will change its
instruction count**, so a compiler could pick passes without running all of them. Trained on 987 functions from
280 C programs, evaluated with splits by source file so near-duplicate functions never leak across train/test.

## Results

Out-of-fold R² per pass (0 = no better than predicting the average):

| Pass | Mean baseline | Ridge | Random forest | Grad. boosting |
|---|---|---|---|---|
| `instcombine` | -0.00 | 0.12 | 0.40 | 0.36 |
| `simplifycfg` | -0.00 | 0.49 | 0.69 | 0.70 |
| `early-cse` | -0.00 | 0.31 | 0.59 | 0.61 |
| `gvn` | -0.00 | 0.24 | 0.54 | 0.54 |
| `jump-threading` | -0.00 | 0.52 | 0.64 | 0.64 |
| `sccp` | -0.00 | -0.02 | 0.01 | 0.07 |
| `rotate+licm` | -0.00 | 0.16 | 0.57 | 0.55 |
| `rotate+indvars` | -0.00 | 0.09 | 0.45 | 0.42 |
| `unroll-full` | -0.00 | 0.02 | 0.24 | 0.28 |
| `O1` | -0.00 | 0.07 | 0.31 | 0.29 |
| `O3` | -0.00 | 0.06 | 0.24 | 0.26 |

Does the pass shrink the function by ≥5%? (random forest, thresholded regression):

| Pass | Shrinks ≥5% of the time | Always-guess-majority | Random forest |
|---|---|---|---|
| `instcombine` | 49% | 51% | **76%** |
| `simplifycfg` | 49% | 51% | **86%** |
| `early-cse` | 62% | 62% | **86%** |
| `gvn` | 78% | 78% | **89%** |
| `jump-threading` | 42% | 58% | **83%** |
| `rotate+indvars` | 6% | 94% | **94%** |
| `O1` | 66% | 66% | **72%** |
| `O3` | 63% | 63% | **68%** |

**Pass selection.** Choosing one pass per function from the 9 individual passes (excluding O1/O3):

| Strategy | Mean reduction |
|---|---|
| oracle (best pass, hindsight) | 15.6% |
| random-forest picks argmax | 14.4% |
| ridge picks argmax | 14.0% |
| grad-boosting picks argmax | 13.6% |
| always gvn (best fixed pass) | 12.8% |
| random pass | 2.2% |

Relative to the best fixed pass (`gvn`, 12.8%), the oracle gains 2.8 points; the random forest recovers about 57% of that gap
(1.6 points) and ridge about 43%. That is a real but modest improvement, so the honest claim is "the features carry signal",
not "this beats a compiler's hand-tuned pipeline".

![R² by pass](results/r2_by_pass.png)
![Predicted vs actual](results/pred_vs_actual.png)

## How it works

1. `clang -O0 -Xclang -disable-O0-optnone -emit-llvm` compiles each C file to unoptimized IR.
2. `llvm-extract` splits it into single-function modules; `opt -passes=mem2reg` produces a clean SSA starting point.
3. `scripts/features.py` parses the `.ll` text into 21 features: instruction mix (loads, stores, GEPs, calls, phis, arithmetic),
   basic-block count, conditional/unconditional branches, back-edge count (loop proxy), and ratios such as branch density.
4. Each of 11 pass pipelines is run with `opt`; the label is `(before - after) / before` instruction count.
5. `scripts/train.py` trains mean-baseline, ridge, random forest and gradient boosting with 5-fold `GroupKFold` by source file.

**Validation of the parser:** instruction and basic-block counts match `llvmlite`'s parser exactly on 223 sampled functions, and
my back-edge count equals LLVM's loop-analysis count on 221 of 222.

## Run it

    brew install llvm            # macOS;  Ubuntu: sudo apt install clang llvm
    export LLVM_BIN=/opt/homebrew/opt/llvm/bin   # macOS only
    pip install -r requirements.txt
    ./run_all.sh

To retrain without LLVM installed: `python3 scripts/train.py data/dataset.csv results/`. The dataset in `data/` was built with
LLVM 18 on x86-64 Linux; rebuilding on another platform or LLVM version will shift the numbers slightly.

## Limitations

- **Instruction count is a proxy, not runtime.** Fewer instructions usually helps, but not always. Loop passes such as
  `loop-rotate` grow code on purpose (they duplicate the loop header to enable later optimizations), so negative labels there are expected.
- Each pass is measured **alone** on the prepared IR, not in a sequence, so this does not model pass interactions or ordering.
- Functions are optimized in isolation, so the inliner never sees callee bodies and `O1`/`O3` effects are understated.
- The corpus is small, textbook-style C (987 functions). Results may not transfer to large real-world code.
- No register-spill prediction yet (needs the backend, `llc`).

## Next steps

- Predict spills or machine-code size via `llc`, and measure runtime on a few kernels.
- Greedy multi-pass sequencing guided by the model, compared against `-O3`.
- Bigger corpus (PolyBench, LLVM test-suite) and loop-nest-depth / trip-count features.
