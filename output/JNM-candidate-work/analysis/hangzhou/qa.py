"""Independently verify HNU hashes, wiring, selections and participant resampling."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree

for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
import pandas as pd


def verify_sources(folder, online):
    manifest=pd.read_csv(folder/"manifest.csv",dtype={"person":str}).sort_values(["visit","person"])
    people=sorted(manifest.person.unique())
    assert len(people)==30
    assert len(manifest)==len(manifest.drop_duplicates(["person","visit"]))==60
    assert sorted(manifest.visit.unique())==[1,2]
    assert manifest.sha256.nunique()==60
    provider={}
    if online:
        from urllib.parse import urlsplit
        first=urlsplit(manifest.url.iloc[0])
        prefix=first.path[1:].rsplit("/",1)[0]+"/"
        url=f"{first.scheme}://{first.netloc}/?"+urlencode({"list-type":"2","prefix":prefix})
        with urlopen(url,timeout=45) as response:
            listing=ElementTree.fromstring(response.read())
        assert listing.findtext("{*}IsTruncated")=="false"
        for row in listing.findall("{*}Contents"):
            key=row.findtext("{*}Key")
            provider[first.scheme+"://"+first.netloc+"/"+key]=(int(row.findtext("{*}Size")),row.findtext("{*}ETag").strip('"'))
    mats=np.empty((2,len(people),83,83))
    for row in manifest.itertuples(index=False):
        path=folder/"raw"/row.filename
        payload=path.read_bytes()
        assert len(payload)==row.bytes and hashlib.sha256(payload).hexdigest()==row.sha256
        assert hashlib.md5(payload).hexdigest()==row.md5
        if online:
            assert provider[row.url]==(row.bytes,row.md5)
        assert row.filename==f"sub-{row.person}_ses-{row.visit}_connectome.csv"
        ed=pd.read_csv(path,sep=r"\s+",header=None,names=["left","right","weight"])
        assert (ed.left<ed.right).all() and ed.left.min()>=1 and ed.right.max()<=83
        assert np.isfinite(ed.weight).all() and (ed.weight>0).all() and (ed.weight%1==0).all()
        assert len(ed.drop_duplicates(["left","right"]))==len(ed)
        dense=np.zeros((83,83))
        dense[ed.left-1,ed.right-1]=ed.weight
        mats[row.visit-1,people.index(row.person)]=dense+dense.T
    return mats,people


def wiring(a):
    ii,jj=np.triu_indices(83,k=1)
    vectors=a[:,:,ii,jj]
    n=vectors.shape[1]
    # np.corrcoef independently centers rows and uses complete upper triangles including zeros.
    all_corr=np.corrcoef(np.concatenate([vectors[0],vectors[1]],axis=0))
    cross=all_corr[n:,:n]
    own=cross.diagonal().copy()
    np.fill_diagonal(cross,-np.inf)
    nearest=cross.max(axis=1)
    ties=np.isclose(nearest,own,rtol=0,atol=1e-12)
    return own,nearest,dict(n=n,own_mean=float(own.mean()),own_closest=int((own>nearest).sum()),
                            ties_at_1e_12=int(ties.sum()))


def verify_scores(folder):
    frame=pd.read_csv(folder/"fixed_participant_scores.csv.gz",dtype={"target_id":str})
    alphas=[.1,.3,1.,3.,10.,30.]
    maps=sorted(frame.map_key.unique())
    methods=["unaligned","parcel","coral"]
    people=sorted(frame.target_id.unique())
    n,m=len(people),len(maps)
    idx=pd.MultiIndex.from_product([people,maps,methods,alphas],names=["target_id","map_key","method","alpha"])
    assert len(frame)==len(idx)==5400
    f=frame.set_index(idx.names).reindex(idx)
    assert f.notna().all().all()
    v=f.validation_mse.to_numpy().reshape(n,m,3,6)
    y=f.repeat_r2.to_numpy().reshape(n,m,3,6)
    exact=2*f.input_covariance-f.prediction_variance-f.squared_bias
    np.testing.assert_allclose(f.repeat_r2,exact,atol=1e-10)
    saved=pd.read_csv(folder/"choices.csv",dtype={"target_id":str}).set_index(idx.names[:-1]).sort_index()
    stats=pd.read_csv(folder/"performance.csv").set_index("method")
    diff=pd.read_csv(folder/"contrasts.csv").iloc[0]
    perf=[]
    for i,p in enumerate(people):
        donor=np.delete(v,i,axis=0).mean(axis=0)
        chosen=np.argmin(donor,axis=-1)
        vals=np.take_along_axis(y[i],chosen[:,:,None],axis=2)[:,:,0]
        perf.append(vals.mean(axis=0))
        assert np.all(np.diff(np.sort(donor,axis=-1),axis=-1)[:,:,0]>0)
        for j,method in enumerate(methods):
            compare=saved.xs((p,method),level=("target_id","method")).sort_index()
            np.testing.assert_array_equal(compare.alpha,np.asarray(alphas)[chosen[:,j]])
            np.testing.assert_allclose(compare.repeat_r2,vals[:,j],atol=2e-13)
    perf=np.array(perf).mean(axis=0)
    # Explicitly remove each identity from the donor multiplicities, including duplicates.
    draws=np.random.default_rng(20261129).integers(n,size=(10000,n))
    counts=np.array([np.bincount(a,minlength=n) for a in draws])
    boot=np.zeros((len(draws),len(methods)))
    for i in range(n):
        other=counts.copy()
        other[:,i]=0
        assert (other.sum(axis=1)>0).all()
        validation=(other@v.reshape(n,-1)).reshape(len(draws),m,3,6)
        picks=validation.argmin(axis=-1)
        predicted=y[i][np.arange(m)[None,:,None],np.arange(3)[None,None,:],picks].mean(axis=1)
        boot+=counts[:,i,None]*predicted/n
    bounds=np.quantile(boot,[.025,.975],axis=0)
    source=stats.loc[methods,["mean","lower","upper"]].to_numpy().T
    max_error=float(np.max(np.abs(source-np.vstack([perf,bounds]))))
    full=np.r_[perf[2]-perf[1],np.quantile(boot[:,2]-boot[:,1],[.025,.975])]
    max_error=max(max_error,float(np.max(np.abs(full-diff[["mean","lower","upper"]].to_numpy(float)))))
    assert max_error<1.e-12
    diag=pd.read_csv(folder/"diagnostic.csv.gz")
    ids=diag[["overall","regional","joint","cross"]].sum(axis=1)
    loss_error=max(float(np.max(abs(ids-diag.total))),float(np.max(abs(diag.total-diag.source_r2+diag.repeat_r2))))
    assert loss_error<1.e-10
    return dict(fixed_cases=len(frame),matched_penalty_cases=len(diag),selections=len(saved),
                selection_ties=0,bootstrap_draws=len(boot),max_bootstrap_error=max_error,
                max_diagnostic_error=loss_error,coral_minus_parcel=full.tolist())


def main(folder,project,online):
    hnu,people=verify_sources(folder,online)
    own,other,hnu_summary=wiring(hnu)
    saved=pd.read_csv(folder/"wiring.csv",dtype={"participant":str}).set_index("participant").loc[people]
    np.testing.assert_allclose(own,saved.own,atol=1.e-12)
    np.testing.assert_allclose(other,saved.nearest_other,atol=1.e-12)
    np.testing.assert_array_equal(own>other,saved.own_closest)
    with np.load(project/"data/nki/nki_reference.npz") as z:
        nki=z["weights"][np.flatnonzero(z["halves"].astype(str)=="odd")[0]]
    with np.load(project/"data/replication_candidates/corr/bnu1_dkt_retest.npz") as z:
        bnu=z["weights"]
    cohorts={"HNU1":hnu_summary,"NKI deterministic":wiring(nki)[2],"Beijing":wiring(bnu)[2]}
    assert abs(cohorts["NKI deterministic"]["own_mean"]-.52209)<1.e-5
    assert abs(cohorts["Beijing"]["own_mean"]-.84604)<1.e-5
    report=dict(hashes_verified=60,live_s3_etags_verified=60 if online else 0,
                wiring_same_upper_triangle_definition=cohorts,**verify_scores(folder))
    (folder/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    out=Path(__file__).resolve().parent
    p.add_argument("--output",type=Path,default=out)
    p.add_argument("--project",type=Path,default=out.parents[3])
    p.add_argument("--online",action="store_true",help="Also compare sizes and MD5s to current provider listing")
    args=p.parse_args()
    main(args.output,args.project,args.online)
