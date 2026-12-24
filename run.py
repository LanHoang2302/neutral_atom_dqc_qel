#!/usr/bin/env python3
"""Run both a paper-like baseline and an improved simulation (default)."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from model import NeutralAtomModel
from agpsr import SHIFTS, PSEUDO_GAPS, shift_weights
from experiment import (grid_train,train_extended,model_function,
                        model_derivative,losses,extremize)
from problem import (DOMAIN,BOUNDARY,COLLOCATION,QEL_POINTS,rhs,
                     analytic_solution,analytic_minimum)

def write_table(path,header,values):
    with path.open("w",newline="",encoding="utf-8") as file:
        w=csv.writer(file)
        w.writerow(header)
        w.writerows(values)

def compare(model,p,name,out):
    x=np.linspace(*DOMAIN,601)
    f=model_function(model,p)
    y=f(x)
    # For plotted derivative check x>=2.47, ensuring both shifted pulse lengths >=0.
    xd=np.linspace(max(DOMAIN[0],max(SHIFTS)),DOMAIN[1],501)
    ad=model_derivative(model,p,xd)
    exact_d=p.scale*model.exact_derivative(xd,p.theta,p.duration_us)
    q,xq,dq=extremize(model,p)
    d_exact_q=p.scale*model.exact_derivative(xq,p.theta,p.duration_us)
    ld,lb=losses(model,p)
    xa=analytic_minimum()
    metrics={
        "parameters":asdict(p), "differential_mse_training":ld,
        "differential_rmse_training":float(np.sqrt(ld)), "boundary_abs_error":lb,
        "solution_rmse_on_601_points":float(np.sqrt(np.mean((y-analytic_solution(x))**2))),
        "agpsr_derivative_rmse_vs_exact_emulator":float(np.sqrt(np.mean((ad-exact_d)**2))),
        "agpsr_derivative_domain":[float(xd[0]),float(xd[-1])],
        "analytic_minimum_x":xa, "analytic_minimum_f":float(analytic_solution(xa)),
        "qel":q, "qel_x_abs_error":abs(q["x_opt"]-xa)
    }
    write_table(out/(name+"_solution.csv"),["x","f_analytic","f_learned"],
                zip(x,analytic_solution(x),y))
    write_table(out/(name+"_derivatives.csv"),["x","exact_model_derivative","agpsr","ode_rhs"],
                zip(xd,exact_d,ad,rhs(xd)))
    write_table(out/(name+"_qel_samples.csv"),["x","learned_f","agpsr_df_dx","exact_model_df_dx"],
                zip(xq,f(xq),dq,d_exact_q))
    fig,ax=plt.subplots(2,1,figsize=(8.5,7.1),sharex=True,layout="constrained")
    ax[0].plot(x,analytic_solution(x),color="#26806a",lw=2.3,label="Analytical ODE solution")
    ax[0].plot(x,y,color="#315b9c",lw=2,label="Learned solution (simulation)")
    ax[0].scatter(xq,f(xq),s=20,color="#315b9c",label="13 QEL samples")
    ax[0].scatter([q["x_opt"]],[q["f_opt"]],marker="X",color="#be315b",s=85,
                  zorder=5,label=f'QEL x = {q["x_opt"]:.3f}')
    ax[0].axvline(xa,color="#26806a",ls="--",alpha=.7,label=f"Exact x = {xa:.3f}")
    ax[0].scatter([BOUNDARY],[0],marker="s",color="#777777",s=25,label="Boundary")
    ax[0].set_ylabel("f(x)"); ax[0].legend(fontsize=8,ncol=2)
    ax[0].set_title("Paper-like baseline" if name=="paper_like" else "Extended DQC/QEL simulation")
    ax[1].plot(xd,rhs(xd),color="#26806a",lw=2,label="ODE derivative")
    ax[1].plot(xd,exact_d,color="#315b9c",lw=1.6,label="Exact emulator derivative")
    ax[1].scatter(xq,dq,color="#d17f29",s=25,label="aGPSR (4 evaluations)")
    ax[1].axhline(0,color="#88929c",lw=.8); ax[1].set_xlabel("Input x")
    ax[1].set_ylabel("df/dx"); ax[1].legend(fontsize=8)
    for a in ax: a.grid(alpha=.17)
    fig.savefig(out/(name+".png"),dpi=170); plt.close(fig)
    return metrics

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode",choices=["both","paper","extended"],default="both")
    ap.add_argument("--output",type=Path,default=Path("results"))
    ap.add_argument("--seed",type=int,default=12)
    args=ap.parse_args()
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    model=NeutralAtomModel()
    summary={"simulation_only":True,"model":asdict(model),
             "interaction_rad_per_us":model.interaction,
             "generator_spectral_gaps":model.gap_spectrum.tolist(),
             "shifts":SHIFTS.tolist(),"pseudo_gaps":PSEUDO_GAPS.tolist(),
             "agpsr_weights":shift_weights().tolist(),"modes":{}}
    if args.mode in ("both","paper"):
        p,rows=grid_train(model)
        write_table(out/"paper_like_theta_grid.csv",
                    ["theta","L_d_mse","L_b_abs","sqrt_Ld_plus_Lb"],rows)
        fig,ax=plt.subplots(figsize=(7.5,4.2),layout="constrained")
        ax.plot(rows[:,0],np.sqrt(rows[:,1]),"o-",label="Differential RMSE")
        ax.plot(rows[:,0],rows[:,2],"s-",label="Boundary absolute error")
        ax.plot(rows[:,0],rows[:,3],"^-",label="Selection score")
        ax.axvline(p.theta,color="#777777",ls=":",label=f"Selected theta={p.theta:.2f}")
        ax.set(xlabel="Theta (rad)",ylabel="Loss",title="DQC: nine candidate phases (simulation)")
        ax.legend(); ax.grid(alpha=.2)
        fig.savefig(out/"paper_like_losses.png",dpi=170); plt.close(fig)
        summary["modes"]["paper_like"]=compare(model,p,"paper_like",out)
    if args.mode in ("both","extended"):
        p,info=train_extended(model,args.seed)
        summary["modes"]["extended"]=compare(model,p,"extended",out)
        summary["modes"]["extended"]["optimizer"]=info
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    for name,s in summary["modes"].items():
        print(f"{name}: theta={s['parameters']['theta']:.6f}, "
              f"solution RMSE={s['solution_rmse_on_601_points']:.6f}, "
              f"QEL x={s['qel']['x_opt']:.6f}, exact x={s['analytic_minimum_x']:.6f}")
    print(f"Saved plots and tables to {out.resolve()}")

if __name__=="__main__":
    main()
