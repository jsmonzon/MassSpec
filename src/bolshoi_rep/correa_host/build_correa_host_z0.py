"""
build_correa_host_z0.py

Builds data/bolshoi_rep/correa_host/correa_host_z0.csv: one row per tree
(1517, S13.2 Bolshoi-Rep sample) with the z=0 summary of BOTH arms of the
Correa-vs-Zhao host-concentration test, side by side:

    tree_index, logMvir, log1pz50          host-only, identical in both arms
    {logc, Nsub, logNsub, fsub, logfsub, MMs, logMMs}_{zhao, correa}

Zhao arm: the existing data/bolshoi_rep/fid_z0.csv (the fiducial run, built
from data/bolshoi_rep/fid.h5 with ProcessH5(conctype=None)), used as is.
Correa arm: data/bolshoi_rep/correa_host/correa.h5 through
jsm_processh5.ProcessH5(conctype=None) with the same defaults
(regime="artificial", Nsub over all orders, fsub from k1), so logc =
log10 of the Correa+15 (own-MAH) host c the trees were evolved with.

It also reads off each file's subhalo mass cut (the smallest surviving
subhalo mass in its artificial z=0 SHMF sits just above mass_threshold) and
writes it into the CSV as mass_cut_{zhao,correa}, so the notebook can refuse
to compare abundances measured at different cuts.

Re-run whenever correa.h5 (or fid_z0.csv) changes:
    python build_correa_host_z0.py
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MASSSPEC_ROOT = HERE.parents[2]          # correa_host -> bolshoi_rep -> src -> MassSpec
RESEARCH_ROOT = MASSSPEC_ROOT.parent

sys.path.insert(0, str(RESEARCH_ROOT / "SatGen" / "mcmc" / "src"))
from jsm_processh5 import ProcessH5      # noqa: E402

BR_DIR = MASSSPEC_ROOT / "data" / "bolshoi_rep"
DATADIR = BR_DIR / "correa_host"
FID_CSV = BR_DIR / "fid_z0.csv"        # zhao arm, existing
FID_H5 = BR_DIR / "fid.h5"             # only read for its mass cut
CORREA_H5 = DATADIR / "correa.h5"
OUTPATH = DATADIR / "correa_host_z0.csv"

HOST_COLS = ["logMvir", "log1pz50"]
ARM_COLS = ["logc", "Nsub", "logNsub", "fsub", "logfsub", "MMs", "logMMs"]


def detect_mass_cut(h5path, n=300):
    """Smallest surviving (artificial-regime) z=0 subhalo mass over n trees."""
    with h5py.File(h5path, "r") as f:
        mins = []
        for k in list(f.keys())[:n]:
            m = f[k]["shmf_artificial_all"][()]
            if np.isfinite(m).any():
                mins.append(np.nanmin(m))
    return float(np.min(mins))


def main():
    tables, cuts = {}, {}
    print(f"zhao arm: reading {FID_CSV}")
    tables["zhao"] = pd.read_csv(FID_CSV).set_index("tree_index").sort_index()
    cuts["zhao"] = detect_mass_cut(FID_H5)
    print(f"  {len(tables['zhao'])} trees, detected mass cut ~ {cuts['zhao']:.3e}")

    print(f"correa arm: processing {CORREA_H5} with ProcessH5(conctype=None) ...")
    proc = ProcessH5(str(DATADIR), files=[str(CORREA_H5)], conctype=None, verbose=False)
    tables["correa"] = proc.build_z0_table().set_index("tree_index").sort_index()
    cuts["correa"] = detect_mass_cut(CORREA_H5)
    print(f"  {len(tables['correa'])} trees, detected mass cut ~ {cuts['correa']:.3e}")

    for arm in tables:  # ProcessH5 returns tree_index as str, the CSV as int
        tables[arm].index = tables[arm].index.astype(int)
        tables[arm] = tables[arm].sort_index()
    z, l = tables["zhao"], tables["correa"]
    assert z.index.equals(l.index), "the two files don't hold the same tree_index set"
    for c in HOST_COLS:
        assert np.allclose(z[c], l[c], equal_nan=True), f"host column {c} differs between arms"

    master = z[HOST_COLS].copy()
    for arm, t in tables.items():
        for c in ARM_COLS:
            master[f"{c}_{arm}"] = t[c]
        master[f"mass_cut_{arm}"] = cuts[arm]
    master = master.reset_index()

    master.to_csv(OUTPATH, index=False)
    print(f"wrote {OUTPATH} ({master.shape[0]} rows, {master.shape[1]} columns)")
    if not np.isclose(cuts["zhao"], cuts["correa"], rtol=0.01):
        print(f"WARNING: mass cuts differ (zhao {cuts['zhao']:.3e}, correa {cuts['correa']:.3e}) -- "
              "Nsub/fsub/MMs are NOT comparable until correa.h5 is rebuilt at the same cut.")


if __name__ == "__main__":
    main()
