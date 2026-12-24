"""DQC learning and QEL extremization, separate from the quantum model."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import differential_evolution
from agpsr import derivative
from problem import COLLOCATION, THETA_GRID, BOUNDARY, QEL_POINTS, rhs, DOMAIN

@dataclass(frozen=True)
class Parameters:
    theta: float
    duration_us: float = .200
    scale: float = 1.
    bias: float = 0.

def model_function(model, p):
    return lambda x: p.scale*model.expectation(x,p.theta,p.duration_us)+p.bias

def model_derivative(model, p, x):
    return derivative(model_function(model,p), x)

def losses(model, p):
    f = model_function(model,p)
    ld = float(np.mean((derivative(f,COLLOCATION)-rhs(COLLOCATION))**2))
    lb = float(abs(f(BOUNDARY)))
    return ld, lb

def grid_train(model, duration_us=.200):
    """Paper-like nine-phase grid search with unscaled magnetization.
    Convention chosen for selection: L_total = sqrt(mean squared DE residual)
    + absolute boundary error. The original raw data/optimizer are unavailable.
    """
    rows = []
    for theta in THETA_GRID:
        p = Parameters(float(theta),duration_us)
        ld,lb = losses(model,p)
        rows.append((float(theta),ld,lb,np.sqrt(ld)+lb))
    idx = np.argmin([r[3] for r in rows])
    return Parameters(rows[idx][0],duration_us), np.array(rows)

def train_extended(model, seed=12):
    """Our extension: train theta and duration; affine classical readout a*m+b.

    For fixed theta and duration, solve for a from the differential residual.
    Set b=-a*m(x_b), exactly enforcing the boundary. Only the 8 DE samples
    and boundary are used. The analytical solution is NEVER a training target.
    """
    def params(v):
        theta,t = map(float,v)
        m = lambda x: model.expectation(x,theta,t)
        d = derivative(m,COLLOCATION)
        a = float(d @ rhs(COLLOCATION)/(d @ d + 1e-12))
        b = -a*float(m(BOUNDARY))
        return Parameters(theta,t,a,b)
    def objective(v):
        p=params(v)
        return losses(model,p)[0]
    fit=differential_evolution(objective,[(0,2*np.pi),(.05,.45)],
                               seed=seed,popsize=10,maxiter=90,tol=1e-8,
                               polish=True)
    return params(fit.x), {"optimizer_success":bool(fit.success),
                           "optimizer_message":str(fit.message),
                           "iterations":int(fit.nit),
                           "objective_evaluations":int(fit.nfev)}

def extremize(model, p):
    """QEL: freeze trained parameters, estimate df/dx on 13 points,
    interpolate zero-crossings, and compare the learned f at candidates.
    Boundary candidates are evaluated too (closed-domain approximation).
    """
    x=QEL_POINTS.copy()
    d=model_derivative(model,p,x)
    roots=[]
    for a,b,da,db in zip(x[:-1],x[1:],d[:-1],d[1:]):
        if da == 0:
            roots.append(float(a))
        elif da*db < 0:
            roots.append(float(a-(b-a)*da/(db-da)))
    if d[-1]==0: roots.append(float(x[-1]))
    candidates=np.unique(np.r_[DOMAIN,roots])
    f=model_function(model,p)
    values=f(candidates)
    i=int(np.argmin(values))
    discrete=float(x[np.argmin(f(x))])
    return {"x_opt":float(candidates[i]),"f_opt":float(values[i]),
            "x_best_sample":discrete,"candidates":candidates.tolist(),
            "candidate_values":values.tolist()}, x, d
