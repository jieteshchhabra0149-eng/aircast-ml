"""Fast local tests; synthetic fixture only, no download."""
import unittest
import numpy as np
import pandas as pd
from aircast.data import BOUNDARIES,COLUMNS,HORIZONS,prepare
from aircast.benchmark import conformal_width,metrics,tabular_features

class TestForecastProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dates=pd.date_range("2013-03-01","2017-02-28 23:00",freq="h")
        hours=np.arange(len(dates))
        data={c: (10+i+2*np.sin(hours/24+i)).astype(np.float32) for i,c in enumerate(COLUMNS)}
        raw=pd.DataFrame(data,index=dates)
        raw.loc["2016-09-02 00:00","PM2.5"]=np.nan
        cls.original=raw
        cls.dataset=prepare({"test-site":raw},stride=6)

    def test_chronological_split_and_observed_targets(self):
        d=self.dataset
        for name,s in d.samples.items():
            start,end=map(pd.Timestamp,BOUNDARIES[name])
            self.assertTrue((d.timestamps[s.origins]>=start).all())
            self.assertTrue((d.timestamps[s.origins+max(HORIZONS)]<end).all())
            exact=self.original["PM2.5"].to_numpy()[s.origins[:,None]+np.asarray(HORIZONS)]
            self.assertTrue(np.isfinite(exact).all())
            np.testing.assert_allclose(s.y,exact)

    def test_future_mutation_cannot_change_past_inputs_or_scaler(self):
        changed=self.original.copy()
        changed.loc["2016-10-01":,:]*=100
        other=prepare({"test-site":changed},stride=6)
        before=self.dataset.timestamps < pd.Timestamp("2016-10-01")
        np.testing.assert_allclose(self.dataset.x[:,before,:],other.x[:,before,:])
        np.testing.assert_allclose(self.dataset.target_mean,other.target_mean)
        np.testing.assert_allclose(self.dataset.target_std,other.target_std)

    def test_windows_end_at_origin(self):
        d=self.dataset; samples=d.samples["test"]; sample=np.array([0,1])
        win=d.windows(samples,sample)
        self.assertEqual(win.shape[1],48)
        for j,i in enumerate(sample):
            np.testing.assert_array_equal(win[j,-1],d.x[samples.stations[i],samples.origins[i]])
            np.testing.assert_array_equal(win[j,0],d.x[samples.stations[i],samples.origins[i]-47])
        self.assertTrue(np.isfinite(tabular_features(d,samples)).all())

    def test_target_transform_round_trip(self):
        d=self.dataset; y=d.samples["test"].y[:12]
        np.testing.assert_allclose(d.inverse_target(d.transform_target(y)),y,rtol=1e-5)

    def test_conformal_rank_and_metrics(self):
        y=np.column_stack([np.arange(1,11),np.arange(1,11)*2.0])
        p=np.zeros_like(y)
        np.testing.assert_array_equal(conformal_width(y,p,.8),[9,18])
        result=metrics(y,y)
        self.assertEqual(result[0]["mae"],0.0)
        self.assertEqual(result[1]["rmse"],0.0)
        self.assertEqual(result[0]["r2"],1.0)

if __name__=="__main__":
    unittest.main()
