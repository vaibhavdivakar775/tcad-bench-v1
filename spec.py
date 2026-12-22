"""
What the benchmark contains: the parameter space, as data rather than code.

Keeping the specification separate from the generator matters for a dataset
that other people are meant to use. The spec is what goes in the paper and
in the datasheet; the generator is an implementation detail that can be
rewritten without changing what the dataset IS.

Every sample is one solved device: a point in parameter space, the mesh it
was solved on, the converged fields, and the terminal current. Sampling is
seeded, so the whole dataset is reproducible from this file plus a seed.
"""
import numpy as np

SCHEMA_VERSION = 3

# --------------------------------------------------------------------------
# Parameter axes. "log" means the axis is sampled uniformly in log10, which
# is how doping and lifetime actually vary; sampling them linearly would put
# almost every sample in the top decade.
# --------------------------------------------------------------------------
AXES = {
    "log10_Na":   dict(lo=16.0, hi=19.0, kind="log",  unit="log10(cm^-3)",
                       about="acceptor doping"),
    "log10_Nd":   dict(lo=16.0, hi=19.0, kind="log",  unit="log10(cm^-3)",
                       about="donor doping"),
    "V":          dict(lo=0.0,  hi=1.0,  kind="lin",  unit="V",
                       about="applied bias, scaled to the material's gap"),
    "T":          dict(lo=250., hi=400., kind="lin",  unit="K",
                       about="temperature"),
    "phi_b":      dict(lo=0.0,  hi=0.5,  kind="lin",  unit="eV",
                       about="Schottky barrier; 0 means an ohmic contact"),
    "n_layers":   dict(lo=1,    hi=6,    kind="int",  unit="layers",
                       about="MoS2 layer count; ignored for bulk materials"),
    # INACTIVE until the physics behind it exists. Trapping needs a gated
    # MOS structure (gate, oxide, semiconductor interface), which is a
    # bigger build than a junction. The axis is defined here so the schema
    # is forward-compatible, but it is NOT sampled: shipping a parameter
    # that is recorded and has no effect on the answer is worse than not
    # having it, because a model would learn to ignore a column that will
    # later matter.
    "log10_Nt":   dict(lo=10.0, hi=13.0, kind="log",  unit="log10(cm^-2)",
                       active=False,
                       about="interface trap density. The MoS2 reliability "
                             "literature is unanimous that trapping, not "
                             "transport, sets hysteresis and threshold "
                             "drift, so a 2-D-material benchmark without it "
                             "is missing the dominant effect"),
    "log10_tsweep": dict(lo=-9.0, hi=-5.0, kind="log", unit="log10(s)",
                       active=True,
                       about="duration of the transient step; the transient "
                             "family only. Hysteresis exists only at a "
                             "finite sweep rate, so this axis is what makes "
                             "rate-dependent behaviour expressible at all"),
}

MATERIALS = ["Silicon", "Germanium", "GaAs", "GaN", "4H-SiC",
             "MoS2", "WS2"]

# Device families. These are separate structures, not one structure with a
# switch, because a Schottky barrier belongs on an n-type channel and not on
# the p-side contact of a junction. A pilot run that ignored this put an
# electron barrier on p-type material and lost every one of those devices:
# all 26 failures in a 48-device pilot were that single modelling error, and
# none of them were solver trouble. Keeping the families explicit makes the
# invalid combination unrepresentable rather than merely unlikely.
FAMILIES = {
    "pn_diode_1d":      dict(dim=1, geometry=True, transient=False,
                             about="abrupt p-n junction on a line, ohmic"),
    "schottky_channel": dict(dim=1, geometry=True, transient=False,
                             about="n-type channel with a Schottky contact"),
    "pn_diode_2d":      dict(dim=2, geometry=True, transient=False,
                             about="2-D junction, parametric mesh, current "
                                   "crowding through a partial contact"),
    "pn_diode_3d":      dict(dim=3, geometry=True, transient=False,
                             about="3-D tetrahedral junction, mesh generated per device"),
    "transient_1d":     dict(dim=1, geometry=True, transient=True,
                             about="step response in time, circuit-coupled"),
}

# Geometry is the axis that breaks reduced models, because changing it
# changes the mesh. It is in the benchmark on purpose: a method that only
# works at fixed geometry should be visibly limited by it.
# Geometry is sampled from DISCRETE LEVELS, not continuously, and the
# reason is a benchmark design requirement rather than a convenience.
#
# With continuous geometry every device gets a unique mesh. Measured on a
# 30 device pilot: 30 devices, 30 distinct meshes. A fixed-mesh method like
# POD then has coverage of exactly zero, not because it is bad but because
# it is undefined, and "POD scores 0%" would be an artefact of the sampler
# rather than a property of the method.
#
# A useful benchmark needs both halves: enough devices per geometry that
# fixed-mesh methods can be fitted and compared on their own ground, and
# unseen geometries where they provably cannot follow. Discrete levels give
# both. With 10 lengths and 100,000 devices there are thousands of devices
# per geometry, and the held-out levels are a genuine test of transfer.
GEOMETRY = {
    "length":       dict(lo=0.25e-4, hi=4.0e-4, kind="log", unit="cm",
                         levels=10,
                         about="device length, 10 log-spaced levels"),
    "junction":     dict(lo=0.3,     hi=0.7,    kind="lin", unit="fraction",
                         levels=5,
                         about="junction position as a fraction of length"),
    "width":        dict(lo=0.5e-5,  hi=4.0e-5, kind="log", unit="cm",
                         levels=6,
                         about="transverse width; 2-D families only"),
    "contact_frac": dict(lo=0.2,     hi=1.0,    kind="lin", unit="fraction",
                         levels=4,
                         about="fraction of the edge covered by metal. Below "
                               "1 the current must spread sideways to reach "
                               "it, which is current crowding: a genuinely "
                               "2-D effect with no 1-D counterpart, so a "
                               "model trained on 1-D data cannot have "
                               "learned it"),
}

# What is recorded about HOW HARD each device was, not just what it solved
# to. This is what lets the benchmark ask whether a model knew a sample was
# difficult, which is the whole reliability question. All of it falls out of
# the solve for free.
DIFFICULTY_FIELDS = ("n_bias", "n_bias_requested", "bias_fraction",
                     "vmax_reached", "mesh_retries", "newton_total",
                     "newton_max_step", "n_backoffs", "wall_seconds")

SPLITS = {
    # held out by PARAMETER: interpolation inside the trained envelope
    "test_interp": "random 10% of samples, same geometry family",
    # held out by GEOMETRY: the hard split, and the one that separates
    # fixed-mesh methods from mesh-independent ones
    "test_geom":   "all samples at geometries never seen in training",
    # held out by MATERIAL: can a model trained on silicon do MoS2?
    "test_mat":    "all samples of one material never seen in training",
    # the hard one: samples the solver itself struggled with. A surrogate
    # that is confident here is a surrogate that will mislead someone.
    "test_hard":   "the decile of samples that needed the most solver work",
}


def sample(n, seed=0, axes=None, materials=None, geometry=True,
           families=None):
    """Draw n parameter points. Returns a structured array.

    Latin-hypercube-like stratification per axis rather than plain uniform
    draws: with a few thousand samples in six dimensions, plain uniform
    leaves visible gaps, and a benchmark with gaps in it teaches models to
    interpolate across holes that are an artefact of the sampler.
    """
    rng = np.random.default_rng(seed)
    if axes is None:
        axes = {k: v for k, v in AXES.items() if v.get("active", True)}
    materials = MATERIALS if materials is None else materials
    cols = {}
    for name, a in axes.items():
        # stratify: one sample per equal-probability bin, then shuffle
        u = (np.arange(n) + rng.random(n)) / n
        rng.shuffle(u)
        if a["kind"] == "int":
            cols[name] = np.floor(a["lo"] + u * (a["hi"] - a["lo"] + 1)).astype(int)
            cols[name] = np.clip(cols[name], a["lo"], a["hi"])
        else:
            cols[name] = a["lo"] + u * (a["hi"] - a["lo"])
    if geometry:
        for name, a in GEOMETRY.items():
            k = int(a["levels"])
            if a["kind"] == "log":
                grid = np.logspace(np.log10(a["lo"]), np.log10(a["hi"]), k)
            else:
                grid = np.linspace(a["lo"], a["hi"], k)
            # round so that two devices meant to share a geometry really do:
            # floating point drift of one part in 1e16 is enough to make two
            # meshes compare unequal and silently split a group in two
            grid = np.round(grid, 12)
            idx = np.arange(n) % k
            rng.shuffle(idx)
            cols[name] = grid[idx]
            GEOMETRY[name]["grid"] = grid.tolist()
    cols["material"] = rng.choice(materials, size=n)
    fam = list(FAMILIES) if families is None else list(families)
    cols["family"] = rng.choice(fam, size=n)
    # a barrier only means something on the Schottky family; zero it
    # elsewhere so the parameter is never silently ignored
    if "phi_b" in cols:
        cols["phi_b"] = np.where(cols["family"] == "schottky_channel",
                                 cols["phi_b"], 0.0)
    return cols


def describe():
    L = [f"TCAD benchmark specification, schema v{SCHEMA_VERSION}", ""]
    L.append("parameter axes:")
    for k, a in AXES.items():
        flag = "" if a.get("active", True) else "   [INACTIVE, not sampled]"
        L.append(f"  {k:<14s} {a['lo']:>7g} .. {a['hi']:<7g} "
                 f"{a['unit']:<14s}{flag}")
    L.append("")
    L.append("geometry axes (these change the mesh):")
    for k, a in GEOMETRY.items():
        L.append(f"  {k:<13s} {a['lo']:>8g} .. {a['hi']:<8g} "
                 f"{a['levels']:2d} levels   {a['about']}")
    L.append("")
    L.append("device families:")
    for k, v in FAMILIES.items():
        L.append(f"  {k:<18s} {v['about']}")
    L.append("")
    L.append(f"materials: {', '.join(MATERIALS)}")
    L.append("")
    L.append("evaluation splits:")
    for k, v in SPLITS.items():
        L.append(f"  {k:<12s} {v}")
    return "\n".join(L)


if __name__ == "__main__":
    print(describe())
    s = sample(6, seed=1)
    print("\nsix example points:")
    for i in range(6):
        print("  " + "  ".join(
            f"{k}={s[k][i]:.4g}" if not isinstance(s[k][i], (str, np.str_))
            else f"{k}={s[k][i]}" for k in s))
