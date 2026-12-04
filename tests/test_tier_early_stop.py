"""Exercise the actual OFS control flow using deterministic mocked RF metrics.
Run from the package root: python tests/test_tier_early_stop.py
This checks which subsets are fitted, not scientific RF performance.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stress_threshold_pipeline as p


class TierEarlyStop(unittest.TestCase):
    def run_case(self, scores, expected, chosen, nfeatures=10, exhaustive=False):
        features = [f'f{i:02d}' for i in range(nfeatures)]
        data = pd.DataFrame({f: np.arange(12, dtype=float) for f in features})
        data['Year'] = range(2000, 2012)
        data['Yield'] = np.arange(12, dtype=float)
        data['Detrended_Yield'] = data['Yield']
        imp = np.arange(nfeatures, 0, -1, dtype=float)
        ranking = pd.DataFrame({'Feature': features, 'SHAP_Rank': range(1, nfeatures+1),
                                'Importance': imp, 'Mean_Abs_SHAP': imp,
                                'SHAP_CI_Lower': imp-.1, 'SHAP_CI_Upper': imp+.1})
        fitted = []

        def fake_fit(x, y, **kwargs):
            fitted.append(x.shape[1])
            return x.shape[1], {}, .1

        def fake_metrics(model, *_):
            r2 = scores[model]
            return {'OOB_R2': r2, 'OOB_RMSE': 2-r2,
                    'OOB_MAE': 1., 'OOB_Bias': 0.}

        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            stack.enter_context(patch.object(p.cfg, 'FIT_ALL_SUBSET_KS_FOR_REPORTING', exhaustive))
            stack.enter_context(patch.object(p, 'fit_tuned_rf', side_effect=fake_fit))
            stack.enter_context(patch.object(p, 'shap_ranking', return_value=ranking))
            stack.enter_context(patch.object(p, 'true_oob_metrics', side_effect=fake_metrics))
            for name in ('_plot_paper3_rmse_r2_selection','plot_shap_selection_diagnostic','plot_manual_shap_bar'):
                stack.enter_context(patch.object(p, name))
            result = p.run_paper3_rmse_r2_feature_selection('Test', data, data, None, features, Path(temp))
            self.assertEqual(fitted, [nfeatures]+expected)  # initial ranking fit is separate
            self.assertEqual(result['selected_k'], chosen)
            table = pd.read_excel(Path(temp)/'Test_subset_results.xlsx').set_index('Num_Features')
            self.assertEqual(set(table.index[table['Tested']]), set(expected))
            for k in range(2, 10):
                if k not in expected:
                    self.assertTrue(pd.isna(table.loc[k, 'OOB RMSE']))
                    self.assertEqual(table.loc[k, 'Selection_Status'],
                                     'NOT_TESTED_AFTER_OFS_SELECTION' if k <= nfeatures else
                                     'NOT_AVAILABLE_INSUFFICIENT_POST_SPEARMAN_FEATURES')

    def test_default_is_early_stop(self):
        self.assertFalse(p.cfg.FIT_ALL_SUBSET_KS_FOR_REPORTING)

    def test_odd_tier(self):
        self.run_case({5: .1, 7: .3, 9: .2}, [5,7,9], 7)

    def test_even_fallback(self):
        self.run_case({5:-.1,7:-.2,9:-.3,4:.1,6:.3,8:.2}, [5,7,9,4,6,8], 6)

    def test_small_fallback(self):
        self.run_case({5:-.1,7:-.2,9:-.3,4:-.1,6:-.3,8:-.2,2:.3,3:.1}, [5,7,9,4,6,8,2,3], 2)

    def test_shortlist(self):
        self.run_case({5:.2}, [5], 5, nfeatures=6)

    def test_optional_full_audit(self):
        self.run_case({5:.1,7:.3,9:.2,2:.5,3:.6,4:.7,6:.8,8:.9}, [5,7,9,2,3,4,6,8], 7, exhaustive=True)

if __name__ == '__main__':
    unittest.main()
