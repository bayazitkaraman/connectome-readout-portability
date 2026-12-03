"""Participant bootstrap intervals for repeat-prediction contrasts after two-penalty tuning."""
from pathlib import Path

from alignment_penalty_selection import choose, DRAWS, SEED
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["parcel", "coral"]
METRICS = ["lost_input_covariance", "prediction_variance_change", "squared_bias_change", "total_loss"]


def main():
    directory = ROOT/"results/prediction-moments"
    selection = ROOT/"results/alignment-penalty-selection"
    validation = pd.read_csv(selection/"validation_scores.csv", dtype={"target_id": str})
    measurements = pd.read_csv(directory/"participant_map_delay.csv.gz", dtype={"target_id": str})
    records = measurements.loc[measurements.method.isin(METHODS)].copy()
    v = records.input_variance
    records["lost_input_covariance"] = -2 * records.input_repeat_covariance / v
    records["prediction_variance_change"] = records.repeat_prediction_variance / v
    records["squared_bias_change"] = (records.repeat_prediction_mean - records.input_mean)**2 / v
    records["total_loss"] = -records.repeat_r2
    keys = ["dataset", "target_id", "map_key", "method", "alpha"]
    frame = records.groupby(keys)[METRICS].mean().reset_index().merge(validation[keys+["validation_mse"]], on=keys, validate="one_to_one")
    reference = pd.read_csv(directory/"selected_contrast_summary.csv").set_index("dataset")
    intervals = []
    for dataset, block in frame.groupby("dataset"):
        ids = sorted(block.target_id.unique())
        maps = sorted(block.map_key.unique())
        n = len(ids)
        index = pd.MultiIndex.from_product([ids, maps, METHODS, [1, 10]], names=keys[1:])
        grid = block.set_index(keys[1:]).reindex(index)
        assert grid[METRICS+["validation_mse"]].notna().all().all()
        shape = (n, len(maps), 2, 2)
        values = grid[METRICS].to_numpy().reshape(*shape, len(METRICS))
        errors = grid.validation_mse.to_numpy().reshape(shape)
        delta = errors[:,:,:,0] - errors[:,:,:,1]
        selected = choose(np.ones((1,n), dtype=int), delta, False)
        def contrasts(choice):
            component = np.where(choice[...,None], values[None,:,:,:,1,:], values[None,:,:,:,0,:])
            return (component[:,:,:,1,:] - component[:,:,:,0,:]).mean(axis=2)
        observed = contrasts(selected)[0]
        point = observed.mean(axis=0)
        np.testing.assert_allclose(point, reference.loc[dataset, METRICS].to_numpy(float), atol=8e-15)
        draws = np.random.default_rng(SEED).integers(n, size=(DRAWS,n))
        counts = np.zeros((DRAWS,n), dtype=int)
        np.add.at(counts, (np.arange(DRAWS)[:,None],draws),1)
        conditional = counts@observed/n
        refitted = []
        for batch in np.array_split(counts, 100):
            per_person = contrasts(choose(batch,delta,False))
            refitted.append(np.einsum("bp,bpk->bk",batch,per_person)/n)
        bootstrap = np.concatenate(refitted)
        np.testing.assert_allclose(bootstrap[:,:3].sum(axis=1), bootstrap[:,3], atol=2e-14)
        lo, hi = np.quantile(bootstrap, [.025,.975], axis=0)
        clo, chi = np.quantile(conditional, [.025,.975], axis=0)
        for i,metric in enumerate(METRICS):
            intervals.append(dict(dataset=dataset,metric=metric,mean=point[i],lower=lo[i],upper=hi[i],
                                  conditional_lower=clo[i],conditional_upper=chi[i],n_people=n))
    pd.DataFrame(intervals).to_csv(directory/"selected_contrast_intervals.csv",index=False)


if __name__=="__main__":
    main()
