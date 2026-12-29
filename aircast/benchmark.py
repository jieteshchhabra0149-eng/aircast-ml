"""Train and evaluate five families with one leakage-safe experimental protocol."""
from __future__ import annotations
import argparse
import copy
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import sklearn
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from .output import reserve_run_directory
from .data import Dataset, Samples, HORIZONS, get_archive, read_stations, prepare
from .gru_model import GRUForecaster
from .transformer_model import TransformerForecaster


def tabular_features(dataset: Dataset, samples: Samples) -> np.ndarray:
    """Handcrafted summaries of historical windows only; tree/linear models see same history."""
    pieces = []
    for start in range(0, len(samples), 2048):
        win=dataset.windows(samples,np.arange(start,min(start+2048,len(samples))))
        blocks=[win[:,-1-lag,:] for lag in (0,1,3,6,12,24,47)]
        blocks += [v for size in (6,24,48) for v in
                   (win[:,-size:,:22].mean(1),win[:,-size:,:22].std(1))]
        pieces.append(np.concatenate(blocks,axis=1))
    return np.concatenate(pieces).astype(np.float32)


def metrics(y:np.ndarray,pred:np.ndarray) -> list[dict]:
    result=[]
    for i,h in enumerate(HORIZONS):
        high=y[:,i]>=150
        error=np.abs(y[:,i]-pred[:,i])
        result.append({"horizon_hours":h,"mae":float(mean_absolute_error(y[:,i],pred[:,i])),
                       "rmse":float(np.sqrt(mean_squared_error(y[:,i],pred[:,i]))),
                       "r2":float(r2_score(y[:,i],pred[:,i])),
                       "high_pm25_count":int(high.sum()),
                       "high_pm25_mae":float(error[high].mean()) if high.any() else None})
    return result


def conformal_width(y: np.ndarray, pred: np.ndarray, coverage:float=.9) -> np.ndarray:
    """Finite-sample split-conformal rank; serial dependence limits formal guarantees."""
    residual=np.sort(np.abs(y-pred),axis=0)
    n=len(residual)
    rank=min(n,int(np.ceil((n+1)*coverage)))-1
    return residual[rank]


def batches(n:int,batch_size:int,order=None):
    order=np.arange(n) if order is None else order
    for j in range(0,n,batch_size):
        yield order[j:j+batch_size]


def predict_nn(net,d,s,batch_size:int) -> np.ndarray:
    net.eval()
    all_predictions=[]
    with torch.no_grad():
        for ix in batches(len(s),batch_size):
            all_predictions.append(net(torch.from_numpy(d.windows(s,ix))).cpu().numpy())
    return d.inverse_target(np.concatenate(all_predictions))


def train_nn(factory,d,epochs,seed,batch_size):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=factory(d.x.shape[-1],d.lookback,len(HORIZONS))
    opt=torch.optim.AdamW(net.parameters(),lr=1.5e-3,weight_decay=1e-4)
    loss_fn=nn.SmoothL1Loss(beta=.5)
    train=d.samples["train"]; valid=d.samples["validation"]
    ty=d.transform_target(train.y)
    best=float("inf"); best_state=None; history=[]
    for ep in range(epochs):
        net.train(); running=0.0
        for ix in batches(len(train),batch_size,rng.permutation(len(train))):
            x=torch.from_numpy(d.windows(train,ix)); y=torch.from_numpy(ty[ix])
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(net(x),y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.0)
            opt.step()
            running+=float(loss.detach())*len(ix)
        pred=predict_nn(net,d,valid,batch_size)
        score=float(np.mean(np.abs(valid.y-pred)))
        history.append({"epoch":ep+1,"train_huber":running/len(train),"validation_mean_mae":score})
        print(factory.__name__,history[-1],flush=True)
        if score<best:
            best=score; best_state=copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    preds={k:predict_nn(net,d,d.samples[k],batch_size) for k in ("validation","calibration","test")}
    return preds,history, sum(p.numel() for p in net.parameters() if p.requires_grad)


def run(args):
    # Never overwrite a recorded or previous run, even if fitting fails.
    out = reserve_run_directory(args.out)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    with threadpool_limits(limits=args.threads):
        return _run(args, out)


def _run(args, out):
    d=prepare(read_stations(get_archive(Path(args.archive))),stride=args.stride)
    print("sample counts:",d.audit["sample_counts"],flush=True)
    pred={}; meta={}; curves={}
    test_keys=("validation","calibration","test")
    # Causal baselines use raw-scale, forward-filled observations.
    pred["persistence"]={k:np.repeat(d.pm25[d.samples[k].stations,d.samples[k].origins,None],len(HORIZONS),axis=1)
                        for k in test_keys}
    pred["seasonal_24h"]={k:d.pm25[d.samples[k].stations[:,None],d.samples[k].origins[:,None]+np.asarray(HORIZONS)-24]
                         for k in test_keys}
    for name in pred: meta[name]={"train_seconds":0.0,"trainable_parameters":None}
    x={k:tabular_features(d,s) for k,s in d.samples.items()}
    train_y=d.transform_target(d.samples["train"].y)
    start=time.perf_counter()
    scaler=StandardScaler().fit(x["train"])
    ridge=Ridge(alpha=10.0).fit(scaler.transform(x["train"]),train_y)
    pred["ridge"]={k:d.inverse_target(ridge.predict(scaler.transform(x[k]))) for k in test_keys}
    meta["ridge"]={"train_seconds":time.perf_counter()-start,"trainable_parameters":int(ridge.coef_.size+ridge.intercept_.size)}
    print("ridge done",flush=True)
    start=time.perf_counter()
    trees=[HistGradientBoostingRegressor(max_iter=args.tree_iters,learning_rate=.08,
                max_leaf_nodes=31,min_samples_leaf=30,l2_regularization=1.,early_stopping=False,
                random_state=args.seed).fit(x["train"],train_y[:,i]) for i in range(len(HORIZONS))]
    pred["hist_gradient_boosting"]={k:d.inverse_target(np.column_stack([m.predict(x[k]) for m in trees])) for k in test_keys}
    meta["hist_gradient_boosting"]={"train_seconds":time.perf_counter()-start,"trainable_parameters":None,
                                    "trees_total":sum(m.n_iter_ for m in trees)}
    print("gradient boosting done",flush=True)
    del x
    for name,factory in [("causal_gru_attention",GRUForecaster),("patch_transformer",TransformerForecaster)]:
        start=time.perf_counter()
        pred[name],curves[name],params=train_nn(factory,d,args.epochs,args.seed,args.batch_size)
        meta[name]={"train_seconds":time.perf_counter()-start,"trainable_parameters":params}
    # Model selection is exclusively on the validation set. Calibration never trains or selects models.
    best_by_horizon=[]
    learned=("ridge","hist_gradient_boosting","causal_gru_attention","patch_transformer")
    for j,h in enumerate(HORIZONS):
        best_by_horizon.append(min(learned,key=lambda name: np.mean(np.abs(d.samples["validation"].y[:,j]-pred[name]["validation"][:,j]))))
    pred["validation_selected"]={k:np.column_stack([pred[name][k][:,j] for j,name in enumerate(best_by_horizon)])
                                 for k in test_keys}
    meta["validation_selected"]={"train_seconds":None,"trainable_parameters":None,"selected_models":best_by_horizon}
    report={"data":d.audit,"archive_sha256":__import__("hashlib").sha256(Path(args.archive).read_bytes()).hexdigest(),
            "environment":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
                           "pandas":pd.__version__,"sklearn":sklearn.__version__,"device":"CPU","threads":args.threads},
            "config":{"seed":args.seed,"epochs":args.epochs,"batch_size":args.batch_size,"tree_iterations":args.tree_iters},
            "models":{},"interval_nominal_coverage":.9,"selection_rule":"minimum validation MAE per horizon among learned models"}
    rows=[]; station_rows=[]
    for name,p in pred.items():
        yy=d.samples["test"].y
        width=conformal_width(d.samples["calibration"].y,p["calibration"])
        lo=np.maximum(p["test"]-width,0.); hi=p["test"]+width
        test=metrics(yy,p["test"]); val=metrics(d.samples["validation"].y,p["validation"])
        for j,row in enumerate(test):
            row.update({"nominal_interval_coverage":.9,"empirical_interval_coverage":float(np.mean((yy[:,j]>=lo[:,j])&(yy[:,j]<=hi[:,j]))),
                        "mean_interval_width":float(np.mean(hi[:,j]-lo[:,j])),
                        "calibration_half_width":float(width[j])})
            rows.append({"model":name,**row})
        report["models"][name]={"validation":val,"test":test,**meta[name]}
        for st,site in enumerate(d.stations):
            mask=d.samples["test"].stations==st
            for row in metrics(yy[mask],p["test"][mask]):
                station_rows.append({"model":name,"station":site,**row})
    results=pd.DataFrame(rows)
    results.to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(station_rows).to_csv(out/"station_metrics.csv",index=False)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    (out/"training_history.json").write_text(json.dumps(curves,indent=2)+"\n")
    # Visualization: held-out test errors, interval calibration, and actual station segment.
    plt.style.use("seaborn-v0_8-whitegrid")
    models=list(pred)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for ax,h in zip(axes,HORIZONS):
        part=results[results.horizon_hours==h].set_index("model").loc[models]
        ax.barh(part.index,part.mae,color=["#94a3b8","#94a3b8","#9ab5bd","#0f766e","#2563eb","#7c3aed","#e59a29"])
        ax.invert_yaxis(); ax.set_title(f"{h}h ahead · held-out MAE"); ax.set_xlabel("PM₂.₅ (µg/m³)")
        ax.bar_label(ax.containers[0],fmt="%.1f",padding=3,fontsize=8)
        ax.set_xlim(0,max(part.mae)*1.22)
    fig.savefig(out/"model_comparison.png",dpi=135); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.5),layout="constrained")
    for n,history in curves.items():
        ax.plot([r["epoch"] for r in history],[r["validation_mean_mae"] for r in history],"o-",label=n)
    ax.set(xlabel="Epoch",ylabel="Mean validation MAE (µg/m³)",title="Neural models · validation only"); ax.legend()
    fig.savefig(out/"learning_curves.png",dpi=135); plt.close(fig)
    s=d.samples["test"]; chosen=pred["validation_selected"]["test"]
    width=conformal_width(d.samples["calibration"].y,pred["validation_selected"]["calibration"])
    sample=np.where(s.stations==0)[0][:60]; hidx=0
    labels=d.timestamps[s.origins[sample]+HORIZONS[hidx]]
    fig,ax=plt.subplots(figsize=(12,4.6),layout="constrained")
    ax.plot(labels,s.y[sample,hidx],label="Observed",color="#111827",lw=1.5)
    ax.plot(labels,chosen[sample,hidx],label="Validation-selected forecast",color="#2563eb",lw=1.4)
    ax.fill_between(labels,np.maximum(chosen[sample,hidx]-width[hidx],0),chosen[sample,hidx]+width[hidx],alpha=.18,color="#2563eb",label="90% nominal calibration interval")
    ax.set(ylabel="PM₂.₅ (µg/m³)",title=f"{d.stations[0]}: first 60 held-out 6h forecasts")
    ax.legend(fontsize=8); fig.autofmt_xdate()
    fig.savefig(out/"forecast_example.png",dpi=135); plt.close(fig)
    print(results[["model","horizon_hours","mae","rmse","r2","empirical_interval_coverage"]].to_string(index=False),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",default="data/uci501.zip")
    p.add_argument("--out",default="runs/benchmark")
    p.add_argument("--stride",type=int,default=6)
    p.add_argument("--epochs",type=int,default=6)
    p.add_argument("--tree-iters",type=int,default=100)
    p.add_argument("--batch-size",type=int,default=256)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    if min(args.epochs,args.tree_iters,args.batch_size,args.threads,args.stride)<1: p.error("positive settings required")
    run(args)


if __name__=="__main__":
    main()
