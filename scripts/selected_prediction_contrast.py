"""Compare held-out repeat predictions from separately tuned CORAL and parcel readouts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAIR = ["dataset", "target_id", "map_key"]
COMPONENTS = ["lost_input_covariance", "prediction_variance_change", "squared_bias_change"]
MEASURES = ["parcel_repeat_r2", "coral_repeat_r2", *COMPONENTS, "total_loss", "coral_recall_advantage"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--choices",type=Path,default=ROOT/"results/alignment-penalty-selection/choices.csv")
    parser.add_argument("--moments",type=Path,default=ROOT/"results/prediction-moments/participant_map_delay.csv.gz")
    parser.add_argument("--output",type=Path,default=ROOT/"results/prediction-moments")
    args = parser.parse_args()
    choices=pd.read_csv(args.choices,dtype={"target_id":str})
    choices=choices[choices.rule.eq("validation_mapwise") & choices.method.isin(["coral","parcel"])]
    key=[*PAIR,"method"]
    assert len(choices)==2140 and not choices.duplicated(key).any()
    cols=[*key,"alpha","delay","input_mean","input_variance","input_repeat_covariance",
          "repeat_prediction_variance","repeat_prediction_mean","repeat_r2"]
    records=pd.read_csv(args.moments,usecols=cols,dtype={"target_id":str})
    records=records.merge(choices[key+["alpha","repeat_r2"]],on=[*key,"alpha"],
                          suffixes=("","_policy"),validate="many_to_one")
    assert len(records)==21400 and records.groupby(key).size().eq(10).all()
    np.testing.assert_allclose(records.groupby(key).repeat_r2.mean(),
                               records.groupby(key).repeat_r2_policy.first(),rtol=0,atol=1e-11)
    index=[*PAIR,"delay"]
    paired=records[records.method.eq("coral")].merge(records[records.method.eq("parcel")],on=index,
                suffixes=("_coral","_parcel"),validate="one_to_one")
    np.testing.assert_array_equal(paired.input_variance_coral,paired.input_variance_parcel)
    np.testing.assert_array_equal(paired.input_mean_coral,paired.input_mean_parcel)
    v=paired.input_variance_coral
    y=paired.input_mean_coral
    # Direct target-CORAL minus target-parcel MSE: each fit may use a different
    # source penalty and source prediction. Only the observed input is common.
    paired["lost_input_covariance"]=2*(paired.input_repeat_covariance_parcel-paired.input_repeat_covariance_coral)/v
    paired["prediction_variance_change"]=(paired.repeat_prediction_variance_coral-paired.repeat_prediction_variance_parcel)/v
    paired["squared_bias_change"]=((paired.repeat_prediction_mean_coral-y)**2-(paired.repeat_prediction_mean_parcel-y)**2)/v
    paired["parcel_repeat_r2"]=paired.repeat_r2_parcel
    paired["coral_repeat_r2"]=paired.repeat_r2_coral
    paired["total_loss"]=paired.repeat_r2_parcel-paired.repeat_r2_coral
    paired["coral_recall_advantage"]=-paired.total_loss
    error=float((paired[COMPONENTS].sum(axis=1)-paired.total_loss).abs().max())
    if error>1e-11:
        raise ValueError(f"Target moment identity discrepancy {error}")
    assert paired.groupby(PAIR).size().eq(10).all()
    maps=paired.groupby(PAIR)[MEASURES].mean().join(paired.groupby(PAIR)[["alpha_coral","alpha_parcel"]].first()).reset_index()
    people=maps.groupby(["dataset","target_id"],as_index=False)[MEASURES].mean()
    summary=people.groupby("dataset")[MEASURES].mean()
    summary.insert(0,"n_people",people.groupby("dataset").size())
    args.output.mkdir(parents=True,exist_ok=True)
    for suffix,data in (("participant_map",maps),("participant",people),("summary",summary.reset_index())):
        data.to_csv(args.output/("selected_contrast_"+suffix+".csv"),index=False)
    checks=dict(selection_rule="validation_mapwise",target_comparison="CORAL minus parcel squared error / input variance",
                scored_delays=len(paired),scored_pairs=len(maps),max_abs_delay_closure=error)
    (args.output/"selected_contrast_validation.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
