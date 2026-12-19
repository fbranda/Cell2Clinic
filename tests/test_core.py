import sys, unittest, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'inference'))
import cell2clinic as c
import cell2clinic_checkpoint as ck
sys.path.insert(0,str(ROOT/'Cell2Clinic_final_benchmark'))
import benchmark as b
class TestCore(unittest.TestCase):
    def test_normalization(self):
        np.testing.assert_allclose(c.unit([3,4]),[.6,.8]);self.assertRaises(ValueError,c.unit,[0,0])
    def test_serialization(self):
        got=c.serialize([2,3,7,9],['A','A','B','X'],{'A','B'})
        self.assertIn('Expressed genes: 2.',got);self.assertNotIn('X',got);self.assertRaises(ValueError,c.serialize,[1.5],['A'],{'A'})
    def test_equal_type_weighting(self):
        z=np.array([[1.,0.],[1.,0.],[0.,1.]])
        m=pd.DataFrame({'donor_id':['d']*3,'sample_id':['s']*3,'severe':[0]*3,'cell_type':['a','a','b']})
        _,e,_=c.aggregate(z,m);np.testing.assert_allclose(e,[[2**-.5,2**-.5]],rtol=1e-6)
    def test_auc_orientation(self):
        a=c.evaluate([0,0,1,1],[0.,1.,2.,3.],n_boot=10,n_perm=10);self.assertEqual(a['auroc'],1.)
    def test_training_filter(self):
        # Third gene has no source expression and cannot be selected.
        self.assertNotIn(2,b.select(np.array([[1,2,0],[2,1,0],[3,4,0]]),1000))
    def test_cached_batch(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); a=ck.unit(np.ones((2,768),np.float32))
            v,cached=ck.checkpoint_batch(p,0,2,lambda:a);self.assertFalse(cached)
            v,cached=ck.checkpoint_batch(p,0,2,lambda:(_ for _ in ()).throw(RuntimeError('should not execute')));self.assertTrue(cached);np.testing.assert_array_equal(v,a)
if __name__=='__main__':unittest.main()
