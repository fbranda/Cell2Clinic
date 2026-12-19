#!/usr/bin/env python3
"""Cell2Clinic: export donor-level pseudobulk from the original H5AD.
COMBAT2022 only: matched and full selected samples, stratified by native cell type. No model inference.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
import anndata as ad

def aggregate(matrix, rows, groups, n_groups, n_genes, batch=256):
    out = np.zeros((n_groups, n_genes), dtype=np.int64)
    nums = np.bincount(groups, minlength=n_groups)
    order = np.argsort(rows)
    rows, groups = rows[order], groups[order]
    for start in range(0, len(rows), batch):
        r = rows[start:start+batch]
        g = groups[start:start+batch]
        x = matrix[r, :]
        if not sparse.issparse(x):
            x = sparse.csr_matrix(x)
        else:
            x = x.tocsr()
        if (not np.isfinite(x.data).all() or np.any(x.data<0)
                or np.any(x.data != np.rint(x.data))):
            raise ValueError("Non-integer or negative raw counts")
        x = x.astype(np.int64)
        indicator = sparse.csr_matrix(
            (np.ones(len(r), dtype=np.int64), (g, np.arange(len(r)))),
            shape=(n_groups,len(r)))
        summed = indicator @ x
        coo = summed.tocoo()
        np.add.at(out,(coo.row,coo.col),coo.data)
    return out, nums

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5ad", required=True)
    p.add_argument("--pilot", required=True, type=Path)
    p.add_argument("--metadata", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    patient = pd.read_csv(args.pilot/"patient_scores.csv",dtype={"donor_id":str,"sample_id":str})
    sampled = pd.read_csv(args.pilot/"sampled_cells.csv",dtype={"donor_id":str,"sample_id":str,"cell_type":str})
    md = pd.read_csv(args.metadata,dtype={"donor_id":str,"sample_id":str})
    keys=["donor_id","sample_id","severe"]
    assert len(patient)==35 and patient.donor_id.is_unique
    assert len(sampled)==4530 and sampled.row.is_unique
    assert len(md)==35 and md.donor_id.is_unique
    assert len(patient[keys].merge(md[keys],on=keys,validate="one_to_one"))==35
    assert len(sampled.merge(patient[keys],on=keys,validate="many_to_one"))==4530
    args.out.mkdir(parents=True,exist_ok=False)
    a = ad.read_h5ad(args.h5ad, backed="r")
    try:
        if a.raw is None: raise ValueError("Missing raw counts")
        raw=a.raw.X
        var=a.raw.var
        genes=var["feature_name"].astype(str).to_numpy(dtype=str)
        gene_ids=var.index.to_numpy(dtype=str)
        obs=a.obs[["donor_id","scRNASeq_sample_ID","cell_type"]].copy()
        obs=obs.rename(columns={"scRNASeq_sample_ID":"sample_id"})
        obs["row"]=np.arange(a.n_obs)
        for c in ["donor_id","sample_id","cell_type"]:
            obs[c]=obs[c].astype(str)
        r=sampled.row.to_numpy(dtype=np.int64)
        if np.any(r<0) or np.any(r>=a.n_obs): raise ValueError("Row indices invalid")
        for c in ["donor_id","sample_id","cell_type"]:
            if not np.array_equal(obs[c].to_numpy()[r],sampled[c].to_numpy()):
                raise ValueError("H5AD row identity mismatch: "+c)
        full=obs.merge(patient[keys],on=["donor_id","sample_id"],how="inner",validate="many_to_one")
        if full.cell_type.isin(["nan","None",""]).any(): raise ValueError("Missing cell type")
        donors=patient.donor_id.to_numpy(dtype=str)
        types=np.array(sorted(full.cell_type.unique()),dtype=str)
        di={d:i for i,d in enumerate(donors)}
        ti={t:i for i,t in enumerate(types)}
        def calc(df):
            g=df.donor_id.map(di).to_numpy(dtype=np.int64)*len(types)+df.cell_type.map(ti).to_numpy(dtype=np.int64)
            arr,n=aggregate(raw,df.row.to_numpy(dtype=np.int64),g,len(donors)*len(types),len(genes))
            return arr.reshape(len(donors),len(types),len(genes)),n.reshape(len(donors),len(types))
        print("Aggregating matched 4,530 cells...",flush=True)
        matched,mn=calc(sampled)
        print(f"Aggregating all {len(full):,} cells from the 35 selected samples...",flush=True)
        allcounts,an=calc(full)
        assert mn.sum()==4530 and an.sum()==len(full)==203170
        assert (an>=mn).all() and (allcounts>=matched).all()
        np.savez_compressed(args.out/"pseudobulk.npz", donor_ids=donors,
            cell_types=types,gene_ids=gene_ids,gene_symbols=genes,
            matched_counts=matched,full_counts=allcounts,
            matched_n_cells=mn,full_n_cells=an)
        meta=patient[keys].merge(md,on=keys,validate="one_to_one")
        meta.to_csv(args.out/"metadata.csv",index=False)
        audit={"donors":len(donors),"genes":len(genes),"cell_types":len(types),
               "matched_cells":int(mn.sum()),"full_cells":int(an.sum()),
               "raw_counts":"checked nonnegative integer for all exported cells",
               "sampled_cells_sha256":hashlib.sha256((args.pilot/"sampled_cells.csv").read_bytes()).hexdigest()}
        (args.out/"audit.json").write_text(json.dumps(audit,indent=2))
        print(json.dumps(audit,indent=2))
    finally:
        a.file.close()

if __name__=="__main__":
    main()
