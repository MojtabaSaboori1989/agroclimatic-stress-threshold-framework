"""Preflight and engine integration smoke checks; no full model/LOYO fit.
Run from the package root: python tests/test_custom_inputs.py
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import custom_study as custom


class CustomInputs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = ROOT / 'examples'
        self.spec = json.loads((self.base / 'example_auto.json').read_text())

    def engine(self, workspace, code):
        env = os.environ.copy()
        env['PAPER2_CUSTOM_WORKSPACE'] = str(workspace)
        env.pop('PAPER2_COUNTRY', None)
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env, check=True)

    def test_auto_and_quantiles(self):
        workspace = self.root / 'mixed'
        spec = {**self.spec, 'quantiles': [.12, .88]}
        p = custom.prepare(spec, self.base, workspace)
        self.assertEqual(p['cases']['ExampleA']['units'], 2)
        self.assertEqual(p['cases']['ExampleB']['units'], 1)
        self.assertEqual(p['cases']['ExampleB']['start'], 1995)
        self.engine(workspace, """
import config as c
from check_inputs import validate_inputs
validate_inputs()
import stress_threshold_pipeline as p
m=p.discover_masters(c.MASTER_DIR)
a,_,_=p.read_master_workbook(m['ExampleA'])
b,_,_=p.read_master_workbook(m['ExampleB'])
assert len(a)==48 and len(b)==24
assert (c.LOWER_YIELD_QUANTILE,c.UPPER_YIELD_QUANTILE)==(.12,.88)
g=a[a.Year==1980]
assert abs(p.weighted_mean(g,'Yield')-sum(g.Yield*g.Harvested_Area)/sum(g.Harvested_Area))<1e-10
assert p.detect_feature_cols(a)==c.FEATURE_COLUMNS
""")

    def test_single_and_aggregate(self):
        spec = json.loads((self.base / 'example_independent_and_aggregate.json').read_text())
        workspace = self.root / 'single'
        p = custom.prepare(spec, self.base, workspace)
        self.assertEqual(p['cases']['ExampleA']['rows'],48)
        self.engine(workspace, """
import config as c
import stress_threshold_pipeline as p
m=p.assemble_aggregate_masters(p.discover_masters(c.MASTER_DIR),c.ROOT/'generated_aggregate_masters')
d,_,_=p.read_master_workbook(m['ExampleA'])
assert len(d)==48 and d.Province.nunique()==2
""")

    def test_single_without_area(self):
        frame=pd.read_csv(self.base/'example_mixed_master.csv')
        frame=frame.loc[frame.Province=='B1'].drop(columns=['Harvested_Area'])
        file=self.root/'single.csv'; frame.to_csv(file,index=False)
        spec={**self.spec,'input':str(file),'layout':'single','split_by':None,'case_name':'Single'}
        workspace=self.root/'noarea'
        plan=custom.prepare(spec,self.base,workspace)
        self.assertEqual(plan['cases']['Single']['harvested_area'],'not provided / not used')
        self.assertNotIn('Harvested_Area',pd.read_excel(workspace/'master_datasets/Single_province_year_master.xlsx').columns)
        self.engine(workspace, """
import numpy as np,pandas as pd
import config as c
import stress_threshold_pipeline as p
from loyo_exceedance_severity import regional_from_masters
m=p.discover_masters(c.MASTER_DIR)
d,u,_=p.read_master_workbook(m['Single'])
assert d.Harvested_Area.isna().all()
assert u['Harvested_Area']=='not available / not used'
# Isolate data-layer plumbing from the unavailable pyts dependency.
# This is not a scientific SSA validation.
p.ssa_trend=lambda x: np.full(len(x),np.mean(x))
f=c.FEATURE_COLUMNS
b=p.build_regional_dataset(d,f)
a=p.detrend_by_province(d,f)
std,_=p.standardize_dataset_a(a,f)
assert len(std)==len(d) and std[f+['Detrended_Yield']].notna().all().all()
assert b.Total_Harvested_Area.isna().all()
np.testing.assert_allclose(b.Weighted_Yield,d.sort_values('Year').Yield)
np.testing.assert_allclose(b[f],d.sort_values('Year')[f])
weighted=d.assign(Harvested_Area=np.linspace(100,300,len(d)))
bw=p.build_regional_dataset(weighted,f)
pd.testing.assert_frame_equal(b.drop(columns=['Total_Harvested_Area']),bw.drop(columns=['Total_Harvested_Area']),check_exact=False,rtol=1e-12,atol=1e-12)
h=int(d.Year.iloc[5]); d2=p._master_without_heldout_yield(d,h)
assert d2.Harvested_Area.isna().all()
assert len(p.build_regional_dataset(d2,f))==len(d)
r=regional_from_masters('Single',[c.MASTER_DIR])
np.testing.assert_allclose(r[f],b[f])
""")

    def test_area_required_for_pooling_or_aggregates(self):
        frame=pd.read_csv(self.base/'example_mixed_master.csv').drop(columns=['Harvested_Area'])
        file=self.root/'mixed.csv'; frame.to_csv(file,index=False)
        with self.assertRaisesRegex(ValueError,'Harvested_Area'):
            custom.build_plan({**self.spec,'input':str(file)},self.base)
        independent={**self.spec,'input':str(file),'layout':'single','split_by':'Province'}
        plan,_=custom.build_plan(independent,self.base)
        self.assertTrue(all(c['harvested_area']=='not provided / not used' for c in plan['cases'].values()))
        with self.assertRaisesRegex(ValueError,'Harvested_Area'):
            custom.build_plan({**independent,'aggregate_groups':{'All':['A1','A2']}},self.base)

    def test_invalid_inputs(self):
        for overrides in ({'layout':'pooled'}, {'layout':'single'}, {'confirm_units':False},
                          {'aggregate_groups':{'AB':['ExampleA','ExampleB']}},
                          {'feature_columns':['Country','CDD_7']}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                custom.build_plan({**self.spec,**overrides},self.base)
        frame=pd.read_csv(self.base/'example_mixed_master.csv')
        for label, bad in [('duplicate',pd.concat([frame,frame.iloc[:1]])),
                           ('missing',frame.assign(CDD_7=frame.CDD_7.mask(frame.index==0)))]:
            file=self.root/f'{label}.csv'; bad.to_csv(file,index=False)
            with self.subTest(label=label), self.assertRaises(ValueError):
                custom.build_plan({**self.spec,'input':str(file)},self.base)

    def test_changed_snapshot(self):
        workspace=self.root/'snapshot'
        custom.prepare(self.spec,self.base,workspace)
        file=next((workspace/'master_datasets').glob('*.xlsx'))
        file.write_bytes(file.read_bytes()+b'x')
        with self.assertRaises(ValueError): custom.verify_workspace(workspace)

    def test_short_single_unit_cv(self):
        workspace=self.root/'cv'
        custom.prepare(self.spec,self.base,workspace)
        self.engine(workspace, """
import numpy as np,pandas as pd
import config as cfg
import stress_threshold_pipeline as p
# Tiny grid for the smoke test only, not a manuscript analysis.
cfg.RF_PARAM_GRID={'n_estimators':[50],'max_depth':[3],'min_samples_leaf':[1]}
X=pd.DataFrame({'a':np.arange(12),'b':np.sin(np.arange(12))})
y=pd.Series(np.arange(12)*.5+np.sin(np.arange(12)))
_,_,score=p.fit_tuned_rf(X,y,n_jobs=1,groups=pd.Series(np.arange(12)))
assert np.isfinite(score),score
""")


if __name__ == '__main__':
    unittest.main()
