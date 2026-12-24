import unittest
import numpy as np
from model import NeutralAtomModel, X, Y, Z
from agpsr import derivative, PSEUDO_GAPS
from problem import analytic_solution, BOUNDARY, COLLOCATION, rhs, analytic_minimum
from experiment import grid_train,train_extended,extremize,losses,model_function

class TestPipeline(unittest.TestCase):
    def test_physical_model(self):
        self.assertTrue(np.allclose(X@Y-Y@X,2j*Z))
        model=NeutralAtomModel()
        self.assertTrue(np.allclose(model.hamiltonian(),model.hamiltonian().conj().T))
        psi,_,_=model.state_and_derivative(COLLOCATION,2.79)
        self.assertTrue(np.allclose(np.sum(abs(psi)**2,axis=0),1))
        self.assertTrue(np.all(abs(model.expectation(COLLOCATION,2.79))<=2+1e-10))
    def test_agpsr_exact_on_pseudo_frequencies(self):
        x=np.linspace(3,7,21)
        f=lambda z: np.cos(PSEUDO_GAPS[0]*z/2)+.35*np.sin(PSEUDO_GAPS[1]*z/2)
        d=lambda z: -PSEUDO_GAPS[0]/2*np.sin(PSEUDO_GAPS[0]*z/2)+.35*PSEUDO_GAPS[1]/2*np.cos(PSEUDO_GAPS[1]*z/2)
        np.testing.assert_allclose(derivative(f,x),d(x),atol=1e-10)
    def test_analytic_ground_truth(self):
        self.assertAlmostEqual(float(analytic_solution(BOUNDARY)),0.,places=9)
        x=COLLOCATION
        h=1e-4
        np.testing.assert_allclose((analytic_solution(x+h)-analytic_solution(x-h))/(2*h),rhs(x),atol=1e-6)
        self.assertAlmostEqual(analytic_minimum(),5.14,places=2)
    def test_pipeline(self):
        model=NeutralAtomModel()
        p,rows=grid_train(model)
        self.assertEqual(len(rows),9)
        self.assertAlmostEqual(p.theta,rows[np.argmin(rows[:,3]),0])
        p2,info=train_extended(model,12)
        ld,lb=losses(model,p2)
        self.assertLess(ld,.02)
        self.assertLess(lb,1e-10)
        q,_,_=extremize(model,p2)
        self.assertLess(abs(q["x_opt"]-analytic_minimum()),.4)
        xs=np.linspace(2,8,101)
        self.assertLess(np.sqrt(np.mean((model_function(model,p2)(xs)-analytic_solution(xs))**2)),.15)

if __name__=="__main__":
    unittest.main()
