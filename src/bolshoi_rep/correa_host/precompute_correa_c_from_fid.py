"""
Correa+15 z=0 HOST concentrations for the Bolshoi-Rep S13.2 sample (1517
trees), both versions, from the host main-branch MAH stored in fid.h5:

  logc_correaA  analytic C15 (EPS-mean MAH): c depends on (Mvir, z) only
  logc_correaB  C15 density relation per halo, z_-2 from the tree's OWN
                main branch (Mvir -> M200c with the tree's Zhao host c at
                each snapshot), as in Correa+15b's calibration of A
  logc_correaB_noconv  same, z_-2 located on the raw Bryan & Norman
                Mvir branch (no M200c conversion)

Writes MassSpec/data/bolshoi_rep/correa_host/correa_c_from_fid_z0.csv, row per
tree_index (matches fid_z0.csv / ludlow_host_z0.csv). A = 880 (Planck).

Run from anywhere:  python precompute_correa_c_from_fid.py
Requires SatGen/src/config.py with the BolshoiP cosmology block active.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import h5py

HERE = Path(__file__).resolve().parent
MASSSPEC = HERE.parents[2]
sys.path.insert(0, str(MASSSPEC.parent / "SatGen" / "src"))
import config as cfg
import correa15 as cr

A = 880.
H5 = MASSSPEC / "data" / "bolshoi_rep" / "fid.h5"
OUT = MASSSPEC / "data" / "bolshoi_rep" / "correa_host" / "correa_c_from_fid_z0.csv"

def main():
    if len(cfg.zsample) != 359:
        sys.exit("activate the BolshoiP cosmology block in SatGen config.py")
    rows = []
    with h5py.File(H5, "r") as f:
        keys = sorted(f.keys(), key=int)
        for i, k in enumerate(keys, 1):
            g = f[k]
            M = g["MAH"][:]
            c = g["host_c"][:].astype(float)
            cA, _, _, zA = cr.cvir_Correa15(M[0], cfg.zsample[0], cfg.Dvsample[0], A)
            cB, c2B, zB = cr.cvir_Correa15_MAH(M, cfg.zsample, cfg.Dvsample, c, A=A)
            cBn, _, zBn = cr.cvir_Correa15_MAH(M, cfg.zsample, cfg.Dvsample, c, A=A,
                                              convert_200c=False)
            rows.append(dict(tree_index=int(k), logMvir=np.log10(M[0]),
                             log1pz50=np.log10(1. + g["host_z50"][()]),
                             logc_zhao=np.log10(c[0]),
                             logc_correaA=np.log10(cA), z_m2_A=zA,
                             logc_correaB=np.log10(cB), z_m2_B=zB,
                             logc_correaB_noconv=np.log10(cBn), z_m2_B_noconv=zBn))
            if i % 100 == 0 or i == len(keys):
                print(f"  {i}/{len(keys)}", flush=True)
    df = pd.DataFrame(rows).sort_values("tree_index")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT}  ({df.logc_correaB.isna().sum()} failed B solves)")

if __name__ == "__main__":
    main()
