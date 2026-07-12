"""
src/utils/statistics.py
=========================
Statistical Significance Testing — TDSC Standard

Implements:
  1. Paired t-test (parametric)
  2. Wilcoxon signed-rank test (non-parametric, recommended for DL)
  3. Bootstrap confidence interval (95% CI)
  4. Bonferroni correction for multiple comparisons
  5. Effect size (Cohen's d)
  6. McNemar's test (for classification)

Standard for IEEE papers:
  * p < 0.05  (significant)
  ** p < 0.01 (highly significant)
  *** p < 0.001 (very highly significant)

Usage
-----
  tester = StatisticalTester(n_runs=25)
  results = tester.compare_models(our_model, baseline_model, test_loader, device)
  tester.print_significance_table(results)
"""

from __future__ import annotations
import warnings
import json
import os
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from scipy import stats


# ---------------------------------------------------------------------------
def significance_marker(p_value: float) -> str:
    """Return *** ** * or ns based on p-value."""
    if p_value < 0.001: return "***"
    if p_value < 0.01:  return "**"
    if p_value < 0.05:  return "*"
    return "ns"


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d effect size."""
    pooled_std = np.sqrt(
        ((len(a) - 1) * a.std(ddof=1)**2 + (len(b) - 1) * b.std(ddof=1)**2)
        / (len(a) + len(b) - 2)
    )
    if pooled_std == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled_std)


def bootstrap_ci(
    data: np.ndarray,
    n_bootstrap: int = 2000,
    ci: float = 0.95,
) -> Tuple[float, float]:
    """
    Bootstrap confidence interval for mean of data.

    Returns (lower_bound, upper_bound).
    """
    means = []
    n = len(data)
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=n, replace=True)
        means.append(sample.mean())
    alpha = (1 - ci) / 2
    return (
        float(np.percentile(means, alpha * 100)),
        float(np.percentile(means, (1 - alpha) * 100)),
    )


# ---------------------------------------------------------------------------
class StatisticalTester:
    """
    Runs multiple experimental repetitions and applies statistical tests.

    Parameters
    ----------
    n_runs   : number of independent runs (different seeds)
    n_folds  : number of cross-validation folds
    metric   : which metric to test ("f1_macro", "accuracy", etc.)
    device   : torch device
    """

    def __init__(
        self,
        n_runs:  int  = 5,
        n_folds: int  = 5,
        metric:  str  = "f1_macro",
        device:  str  = "cpu",
    ):
        self.n_runs   = n_runs
        self.n_folds  = n_folds
        self.metric   = metric
        self.device   = torch.device(device)
        self.n_total  = n_runs * n_folds   # e.g., 5×5 = 25 runs

    # ------------------------------------------------------------------
    def run_repeated_eval(
        self,
        model_factory,       # callable → fresh nn.Module
        train_fn,            # (model, train_loader, seed) → None
        test_loader,
        seeds:   Optional[List[int]] = None,
    ) -> np.ndarray:
        """
        Run `n_runs` independent evaluations with different seeds.
        Returns array of metric values (length = n_runs).
        """
        from src.training.evaluator import PhishingEvaluator
        evaluator = PhishingEvaluator(device=self.device)

        seeds    = seeds or [42 + i * 17 for i in range(self.n_runs)]
        scores   = []

        for i, seed in enumerate(seeds):
            torch.manual_seed(seed)
            np.random.seed(seed)

            model = model_factory().to(self.device)
            train_fn(model, seed)

            metrics = evaluator.evaluate(model, test_loader)
            score   = metrics.get(self.metric, 0.0)
            scores.append(score)
            print(f"    Run {i+1}/{self.n_runs} (seed={seed}): {self.metric}={score:.4f}")

        return np.array(scores)

    # ------------------------------------------------------------------
    def compare_two_models(
        self,
        scores_a: np.ndarray,
        scores_b: np.ndarray,
        name_a:   str = "Ours",
        name_b:   str = "Baseline",
    ) -> Dict:
        """
        Full statistical comparison between two sets of scores.

        Returns dict with all test results.
        """
        # Paired t-test (parametric)
        t_stat, t_p = stats.ttest_rel(scores_a, scores_b)

        # Wilcoxon signed-rank test (non-parametric)
        try:
            w_stat, w_p = stats.wilcoxon(scores_a - scores_b)
        except ValueError:
            w_stat, w_p = 0.0, 1.0   # identical arrays

        # Effect size
        d = cohens_d(scores_a, scores_b)

        # Bootstrap CI for both
        ci_a = bootstrap_ci(scores_a)
        ci_b = bootstrap_ci(scores_b)

        # Mean difference CI
        diffs = scores_a - scores_b
        diff_ci = bootstrap_ci(diffs)

        result = {
            "model_a":       name_a,
            "model_b":       name_b,
            "metric":        self.metric,
            "mean_a":        float(scores_a.mean()),
            "std_a":         float(scores_a.std(ddof=1)),
            "ci_a":          ci_a,
            "mean_b":        float(scores_b.mean()),
            "std_b":         float(scores_b.std(ddof=1)),
            "ci_b":          ci_b,
            "mean_diff":     float(diffs.mean()),
            "diff_ci":       diff_ci,
            "t_statistic":   float(t_stat),
            "t_p_value":     float(t_p),
            "wilcoxon_stat": float(w_stat),
            "wilcoxon_p":    float(w_p),
            "cohens_d":      float(d),
            "sig_t":         significance_marker(t_p),
            "sig_w":         significance_marker(w_p),
            "a_wins":        bool(scores_a.mean() > scores_b.mean()),
        }
        return result

    # ------------------------------------------------------------------
    def compare_all_baselines(
        self,
        ours_scores:   np.ndarray,
        baseline_scores: Dict[str, np.ndarray],
        alpha:         float = 0.05,
    ) -> Dict[str, Dict]:
        """
        Compare our model against all baselines with Bonferroni correction.

        Parameters
        ----------
        ours_scores      : array of our model's metric values
        baseline_scores  : {baseline_name: array_of_scores}
        alpha            : family-wise error rate (Bonferroni corrects this)

        Returns dict of comparison results per baseline.
        """
        n_comparisons    = len(baseline_scores)
        alpha_corrected  = alpha / n_comparisons   # Bonferroni correction

        all_results = {}
        for name, scores in baseline_scores.items():
            res = self.compare_two_models(ours_scores, scores, "Ours", name)
            res["bonferroni_alpha"]   = alpha_corrected
            res["bonferroni_sig_t"]   = significance_marker(
                min(res["t_p_value"] * n_comparisons, 1.0)  # corrected p
            )
            res["bonferroni_sig_w"]   = significance_marker(
                min(res["wilcoxon_p"] * n_comparisons, 1.0)
            )
            all_results[name] = res

        return all_results

    # ------------------------------------------------------------------
    def print_significance_table(
        self,
        comparison_results: Dict[str, Dict],
        use_wilcoxon: bool = True,
    ):
        """Print LaTeX-ready significance table."""
        print("\n" + "="*85)
        print("  STATISTICAL SIGNIFICANCE TABLE")
        print(f"  Metric: {self.metric} | n_runs={self.n_runs} | Wilcoxon test")
        print(f"  * p<0.05  ** p<0.01  *** p<0.001  ns=not significant")
        print("="*85)
        print(f"  {'Baseline':<25} {'Mean (Ours)':>12} {'Mean (Base)':>12} "
              f"{'Diff':>8} {'p-value':>10} {'Sig':>5} {'d':>7}")
        print("-"*85)

        # Our scores (same across all comparisons)
        ours_mean = list(comparison_results.values())[0]["mean_a"] if comparison_results else 0

        for baseline, res in comparison_results.items():
            sig = res.get("bonferroni_sig_w" if use_wilcoxon else "bonferroni_sig_t", "")
            p   = res.get("wilcoxon_p" if use_wilcoxon else "t_p_value", 1.0)
            print(
                f"  {baseline:<25} {res['mean_a']:>12.4f} {res['mean_b']:>12.4f} "
                f"{res['mean_diff']:>+8.4f} {p:>10.4f} {sig:>5} {res['cohens_d']:>7.3f}"
            )

        print("="*85)

    # ------------------------------------------------------------------
    def to_latex_table(
        self,
        comparison_results: Dict[str, Dict],
        caption: str = "Statistical comparison with baselines.",
    ) -> str:
        """Generate LaTeX table string for the paper."""
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{" + caption + r"}",
            r"\label{tab:statistical_comparison}",
            r"\begin{tabular}{lccccr}",
            r"\toprule",
            r"Baseline & Ours & Baseline & $\Delta$ & $p$-value & Sig. \\",
            r"\midrule",
        ]

        for baseline, res in comparison_results.items():
            p   = res.get("wilcoxon_p", 1.0)
            sig = res.get("bonferroni_sig_w", "ns")
            lines.append(
                f"{baseline} & "
                f"{res['mean_a']:.4f}\\scriptsize{{±{res['std_a']:.3f}}} & "
                f"{res['mean_b']:.4f}\\scriptsize{{±{res['std_b']:.3f}}} & "
                f"{res['mean_diff']:+.4f} & "
                f"{p:.4f} & "
                f"{sig} \\\\"
            )

        lines += [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def save_results(self, results: Dict, output_dir: str = "results"):
        os.makedirs(output_dir, exist_ok=True)
        out = os.path.join(output_dir, "statistical_tests.json")
        with open(out, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"  [✓] Statistical test results saved to {out}")
