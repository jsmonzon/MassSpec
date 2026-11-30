"""
Correa-vs-Zhao HOST concentration test on the Bolshoi-Rep S13.2 sample
(1517 trees, host logMvir in [13.1, 13.3]). Same design as ../ludlow_host.

The existing fiducial run (bolshoi_rep/fid/, -> fid.h5) is the "zhao" arm.
This directory produces the "correa" arm: the SAME unevolved trees, with only
the host row of the concentration array replaced on the fly by the
Correa+15 c(z) applied halo by halo ("Option B": the C15 density relation
<rho>(<r_-2) = A rhoc(z_-2), with z_-2 read off the host's OWN main branch,
converted to M200c with the tree's Zhao host c; A = 880; SatGen
correa15.concentration_history_Correa15_tree), evolved with SatGen's own
jsm_SubEvo.evolve_tree at its fiducial settings. Subhalo concentrations stay
Zhao. No modified unevolved trees are written to disk.

Steps (run in order by this script):
  1. run_evolve_correa.py  unevolved tree -> Correa host c(z) -> evolve ->
                           <out_dir>/tree_<logM>_<i>_evo.npz
                           (+ a small c(z)/z_-2 sidecar per tree in
                           <out_dir>/correa_c_history/)
                           Resumable: trees whose _evo.npz already exists are
                           skipped, so just re-run master.py after a crash.
  2. run_correa.py         evolved trees -> Tree_Reader + compute_concentration
                           + write_out_abundance -> <save_name>.h5, same layout
                           and per-tree measurement as the fid.h5 / ludlow.h5
                           runs, so the h5 holds both the assigned Correa host
                           c (host_c) and the c measured in the presence of
                           substructure (c_measured_fixed_COM).

Then, locally: build_correa_host_z0.py -> data/bolshoi_rep/correa_host/
correa_host_z0.csv (zhao and correa arms side by side).

SatGen/src/config.py must have the BolshoiP cosmology block active (these
trees have 359 snapshots); step 1 refuses to start otherwise.

Usage (on the server, from this directory):
    python master.py
"""
import subprocess
import json

# Define your global variables here
config = {
    "location": "server",
    "N_cpus": 16,
    "mass_cut": 7.75e10,    # same as fid.h5 / ludlow.h5 (smallest surviving subhalo in its SHMF = 7.75e10)
    "evo_seed": 42,         # np.random seed for SubEvo (per tree: evo_seed + tree index), same as ludlow
    "rng_seed": 42,         # compute_concentration rng (fixed-seed convention)
    "c_true": "zhao",       # compute_concentration: "zhao" = the tree's OWN host c, i.e. Correa here
    "A_C15": 880.,          # Correa+15 Planck normalization (BolshoiP ~ Planck13)
    "convert_200c": True,   # locate z_-2 on the M200c main branch (Correa's mass definition)
}

if config["location"] == "server":
    config.update({
        "satgen_dir": "/home/jsm99/SatGen",
        "unevo_dir": "/netb/vdbosch/jsm99/data/bolshoi_rep/",
        "fid_dir": "/netb/vdbosch/jsm99/data/bolshoi_rep/fid/",
        "out_dir": "/netb/vdbosch/jsm99/data/bolshoi_rep/correa/",
        "save_name": "/home/jsm99/data/mass_spec_zhao/bolshoi_rep/correa",
    })

# Write the configuration to a JSON file
with open("config.json", "w") as f:
    json.dump(config, f, indent=1)

scripts = ["run_evolve_correa.py", "run_correa.py"]

for script in scripts:

    print("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%")
    print(f"running {script}")
    print("%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%", flush=True)

    result = subprocess.run(["python", script])
    if result.returncode != 0:
        print(f"{script} failed (exit code {result.returncode}) -- stopping here.")
        break
