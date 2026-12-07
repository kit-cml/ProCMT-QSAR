"""
utils/mechanistic_utils.py
--------------------------
Helper functions for the post hoc mechanistic analysis (Notebook 08):
mapping of a priori structural determinants to molecular initiating events (MIEs)
and adverse outcome pathways (AOPs).

Contents
--------
DETERMINANTS           : 12 a priori structural determinants (SMARTS), two per endpoint
AOP_MAP                : endpoint -> MIE -> AOP links curated from the literature / AOP-Wiki
determinant_matrix     : presence/absence of each determinant per compound
odds_ratio_ci          : odds ratio (Haldane-Anscombe) with Woolf 95% CI
concordance_table      : 2x2 tables, Fisher exact test, Benjamini-Hochberg correction
random_bit_null        : null distribution from random ECFP4 bits
multi_target_profile   : number of endpoints predicted active per compound
select_representatives : one representative compound per endpoint (rule fixed in advance)
make_demo_predictions  : SYNTHETIC input table so the notebook runs without the real model outputs

All determinants and AOP links are assigned from the literature. They are NOT outputs of the
model, and for the receptor endpoints the direction of modulation is not resolved by the IC50
labels, so the AOP links are context at the MIE level only.
"""

import numpy as np
import pandas as pd
from scipy import stats
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

# --------------------------------------------------------------------------- #
# Endpoint names
# --------------------------------------------------------------------------- #
TASK_TO_SHORT = {
    "AR_IC50": "AR",
    "CYP19A1_IC50": "CYP19A1",
    "ESR1_alpha_IC50": "ESR1",
    "ESR2_beta_IC50": "ESR2",
    "HSD11B1_IC50": "HSD11B1",
    "PPARG_IC50": "PPARG",
}
SHORTS = list(TASK_TO_SHORT.values())
PRETTY = {"AR": "AR", "CYP19A1": "CYP19A1", "ESR1": "ESR1α",
          "ESR2": "ESR2β", "HSD11B1": "HSD11B1", "PPARG": "PPARγ"}

# --------------------------------------------------------------------------- #
# A priori structural determinants (Table S7)
# --------------------------------------------------------------------------- #
DETERMINANTS = {
    "AR": [
        dict(name="Anilide", smarts="[CX3](=O)[NX3H]c1ccccc1",
             rationale="Secondary anilide linker shared by bicalutamide- and flutamide-type non-steroidal AR ligands",
             ref="PDB 1Z95; Bohl et al., PNAS 2005, doi:10.1073/pnas.0500381102"),
        dict(name="Aryl nitrile", smarts="N#Cc1ccccc1",
             rationale="Cyano group of R-bicalutamide occupies the position of the 3-keto group of DHT",
             ref="PDB 1Z95; Bohl et al., PNAS 2005, doi:10.1073/pnas.0500381102"),
    ],
    "CYP19A1": [
        dict(name="Azole nitrogen",
             smarts="[$([nX2]1cn(-[#6])cc1),$([nX2]1cn(-[#6])nc1)]",
             rationale="N-substituted imidazole or 1,2,4-triazole whose sp2 nitrogen coordinates the heme iron",
             ref="PDB 3EQM; Ghosh et al., Nature 2009, PMID 19129847"),
        dict(name="Steroid scaffold",
             smarts="[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2",
             rationale="Substrate-like gonane core; hydrophobic contacts drive potency of steroidal aromatase inhibitors",
             ref="PDB 3EQM; Ghosh et al., Nature 2009, PMID 19129847"),
    ],
    "ESR1": [
        dict(name="Phenolic OH", smarts="[OX2H]c1ccccc1",
             rationale="Mimics the estradiol A-ring 3-OH that hydrogen-bonds Glu353/Arg394 in the ERα pocket",
             ref="PDB 1ERE; Brzozowski et al., Nature 1997, doi:10.1038/39645"),
        dict(name="Second hydroxyl", smarts="[OX2H]c.[OX2H]",
             rationale="A second OH in addition to a phenol mimics the 17β-OH that hydrogen-bonds His524",
             ref="PDB 1A52; Tanenbaum et al., PNAS 1998, doi:10.1073/pnas.95.11.5998"),
    ],
    "ESR2": [
        dict(name="Phenolic OH", smarts="[OX2H]c1ccccc1",
             rationale="Same A-ring hydroxyl anchor; the ERβ pocket closely resembles that of ERα",
             ref="PDB 1QKM/1QKN; Pike et al., EMBO J 1999, doi:10.1093/emboj/18.17.4608"),
        dict(name="Second hydroxyl", smarts="[OX2H]c.[OX2H]",
             rationale="A second OH mimics the 17β-OH (phyto-oestrogens such as genistein carry several OH groups)",
             ref="PDB 1QKM; Pike et al., EMBO J 1999, doi:10.1093/emboj/18.17.4608"),
    ],
    "HSD11B1": [
        dict(name="Amide", smarts="[CX3](=O)[NX3]",
             rationale="Amide carbonyl/NH contacts the catalytic site of the SDR fold (Tyr183, Lys187)",
             ref="PDB 2BEL, 1XU9; Bioorg Med Chem Lett 2007, doi:10.1016/j.bmcl.2007.02.057"),
        dict(name="Adamantyl", smarts="C1C2CC3CC1CC(C2)C3",
             rationale="Rigid lipophilic cage that fills the steroid-binding pocket of adamantyl amide inhibitors",
             ref="Bioorg Med Chem Lett 2007, doi:10.1016/j.bmcl.2007.02.057"),
    ],
    "PPARG": [
        dict(name="Acidic head group",
             smarts="[$(O=C1NC(=O)CS1),$([CX3](=O)[OX2H1,OX1-])]",
             rationale="Thiazolidinedione or carboxylic acid head group hydrogen-bonds Tyr473, His449 and His323",
             ref="PDB 1PRG/2PRG; Nolte et al., Nature 1998, doi:10.1038/25931"),
        dict(name="Aryl ether linker", smarts="c1ccccc1OCC",
             rationale="Aryl-oxy-ethyl linker of rosiglitazone/pioglitazone that positions the tail in the pocket",
             ref="PDB 4EMA; Nolte et al., Nature 1998, doi:10.1038/25931"),
    ],
}

# --------------------------------------------------------------------------- #
# Endpoint -> MIE -> AOP (AOP-Wiki, https://aopwiki.org). Context only (MIE level).
# --------------------------------------------------------------------------- #
AOP_MAP = pd.DataFrame([
    dict(endpoint="AR",      mie="MIE 26",   mie_name="Antagonism, androgen receptor",
         aop="AOP 306",  aop_title="AR antagonism leading to short anogenital distance in male offspring",
         direction_in_labels="unresolved (binding and functional assays)"),
    dict(endpoint="CYP19A1", mie="MIE 36",   mie_name="Inhibition, aromatase",
         aop="AOP 25",   aop_title="Aromatase inhibition leading to reproductive dysfunction",
         direction_in_labels="inhibition"),
    dict(endpoint="ESR1",    mie="MIE 111",  mie_name="Agonism, estrogen receptor",
         aop="AOP 29",   aop_title="Estrogen receptor agonism leading to reproductive dysfunction",
         direction_in_labels="unresolved (binding and functional assays)"),
    dict(endpoint="ESR2",    mie="MIE 111",  mie_name="Agonism, estrogen receptor",
         aop="AOP 29",   aop_title="Estrogen receptor agonism leading to reproductive dysfunction",
         direction_in_labels="unresolved (binding and functional assays)"),
    dict(endpoint="HSD11B1", mie="MIE 2469", mie_name="Decrease, 11β-HSD type 1 reductase activity",
         aop="AOP 628",  aop_title="Decreased 11β-HSD1 reductase activity leading to increased liver fibrosis",
         direction_in_labels="inhibition"),
    dict(endpoint="PPARG",   mie="MIE 1028", mie_name="PPAR-gamma activation",
         aop="AOP 163",  aop_title="PPAR-gamma activation leading to sarcomas in rats, mice and hamsters",
         direction_in_labels="unresolved (binding and functional assays)"),
])


# --------------------------------------------------------------------------- #
# Substructure presence
# --------------------------------------------------------------------------- #
def parse_smiles(smiles):
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    bad = [s for s, m in zip(smiles, mols) if m is None]
    if bad:
        raise ValueError(f"{len(bad)} SMILES could not be parsed, e.g. {bad[:3]}")
    return mols


def determinant_matrix(mols, determinants=DETERMINANTS):
    """Return a DataFrame (n_compounds x 12) of 0/1 determinant presence."""
    cols = {}
    for tgt, items in determinants.items():
        for d in items:
            patt = Chem.MolFromSmarts(d["smarts"])
            if patt is None:
                raise ValueError(f"Invalid SMARTS for {tgt} / {d['name']}")
            cols[f"{tgt}|{d['name']}"] = np.array([m.HasSubstructMatch(patt) for m in mols], dtype=int)
    return pd.DataFrame(cols)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def odds_ratio_ci(a, b, c, d, conf=0.95):
    """Odds ratio with Haldane-Anscombe correction (+0.5 if any cell is zero) and Woolf CI.

    Table layout: a = carrier & active, b = carrier & non-active,
                  c = non-carrier & active, d = non-carrier & non-active.
    """
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    or_ = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    z = stats.norm.ppf(1 - (1 - conf) / 2)
    return or_, np.exp(np.log(or_) - z * se), np.exp(np.log(or_) + z * se)


def benjamini_hochberg(p):
    """Benjamini-Hochberg adjusted p values (q values)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, idx in enumerate(order[::-1], start=0):
        i = n - rank
        prev = min(prev, p[idx] * n / i)
        q[idx] = prev
    return q


def concordance_table(det, active, mask=None, min_carriers=10, alpha=0.05):
    """2x2 association of each determinant with predicted activity of its own endpoint.

    det    : DataFrame from determinant_matrix (columns 'ENDPOINT|determinant')
    active : DataFrame of 0/1 predicted activity, one column per short endpoint name
    mask   : optional boolean array restricting the compounds (e.g. applicability domain);
             default = all test compounds
    """
    rows = []
    for key in det.columns:
        tgt, name = key.split("|", 1)
        keep = np.ones(len(det), dtype=bool) if mask is None else np.asarray(mask[tgt], dtype=bool)
        x = det[key].values[keep].astype(bool)
        y = active[tgt].values[keep].astype(bool)
        a, b = int((x & y).sum()), int((x & ~y).sum())
        c, d = int((~x & y).sum()), int((~x & ~y).sum())
        or_, lo, hi = odds_ratio_ci(a, b, c, d)
        _, p = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
        rows.append(dict(endpoint=tgt, determinant=name, n_carriers=a + b,
                         carriers_active=a, carriers_nonactive=b,
                         noncarriers_active=c, noncarriers_nonactive=d,
                         OR=or_, CI_low=lo, CI_high=hi, p_fisher=p))
    df = pd.DataFrame(rows)
    df["q_BH"] = benjamini_hochberg(df["p_fisher"].values)

    def classify(r):
        if r["n_carriers"] < min_carriers or r["q_BH"] >= alpha:
            return "not sufficiently characterized"
        return "consistent" if r["OR"] > 1 else "inconsistent"

    df["classification"] = df.apply(classify, axis=1)
    return df


def ecfp4_matrix(mols, n_bits=2048, radius=2):
    X = np.zeros((len(mols), n_bits), dtype=np.uint8)
    for i, m in enumerate(mols):
        fp = AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        X[i] = arr
    return X


def random_bit_null(mols, det, active, table, n_perm=10000, tol=0.05, min_carriers=10, seed=42):
    """Null distribution of the fraction of 'consistent' determinants using random ECFP4 bits.

    For each determinant, a random ECFP4 bit is drawn whose prevalence differs from that of the
    determinant by at most `tol`. A random bit counts as consistent when OR > 1, the uncorrected
    Fisher exact p < 0.05 and at least `min_carriers` carriers are present.
    Returns (observed_fraction, null_fractions, p_value).
    """
    rng = np.random.default_rng(seed)
    X = ecfp4_matrix(mols)
    prev_bits = X.mean(axis=0)
    pools = []
    for key in det.columns:
        tgt = key.split("|", 1)[0]
        prev = det[key].mean()
        y = active[tgt].values.astype(bool)
        cand = np.where(np.abs(prev_bits - prev) <= tol)[0]
        ok = []
        for j in cand:
            x = X[:, j].astype(bool)
            a, b = int((x & y).sum()), int((x & ~y).sum())
            c, d = int((~x & y).sum()), int((~x & ~y).sum())
            if a + b < min_carriers:
                ok.append(False)
                continue
            or_, _, _ = odds_ratio_ci(a, b, c, d)
            _, p = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
            ok.append(bool(or_ > 1 and p < 0.05))
        pools.append(np.array(ok, dtype=bool))
    if any(len(p) == 0 for p in pools):
        raise ValueError("No random bit with comparable prevalence for at least one determinant")
    draws = np.stack([rng.integers(0, len(p), size=n_perm) for p in pools], axis=1)
    hits = np.stack([pools[k][draws[:, k]] for k in range(len(pools))], axis=1)
    null = hits.mean(axis=1)
    observed = float((table["classification"] == "consistent").mean())
    p_val = (1 + int((null >= observed).sum())) / (1 + n_perm)
    return observed, null, p_val


# --------------------------------------------------------------------------- #
# Multi-target profile and representative compounds
# --------------------------------------------------------------------------- #
def multi_target_profile(active):
    """Number of endpoints predicted active per compound, and counts of compounds."""
    n_active = active[SHORTS].sum(axis=1)
    return n_active, int((n_active >= 2).sum())


def select_representatives(pred, active, det, table, consensus_ad=None):
    """One representative test compound per endpoint (rule fixed before looking at results):
    highest predicted probability among compounds that (i) lie within the consensus applicability
    domain, (ii) have an experimental active label, and (iii) carry a determinant classified as
    consistent for that endpoint.
    """
    out = []
    for tgt in SHORTS:
        good = table[(table.endpoint == tgt) & (table.classification == "consistent")]
        keys = [f"{tgt}|{n}" for n in good.determinant]
        if not keys:
            out.append(dict(endpoint=tgt, Smiles=None, note="no consistent determinant"))
            continue
        ok = det[keys].sum(axis=1).values > 0
        ok &= (pred[f"label_{tgt}"].values == 1)
        if consensus_ad is not None:
            ok &= np.asarray(consensus_ad[tgt], dtype=bool)
        if not ok.any():
            out.append(dict(endpoint=tgt, Smiles=None, note="no eligible compound"))
            continue
        idx = np.where(ok)[0][np.argmax(pred.loc[ok, f"p_{tgt}"].values)]
        out.append(dict(endpoint=tgt, Smiles=pred.loc[idx, "Smiles"],
                        probability=float(pred.loc[idx, f"p_{tgt}"]),
                        determinants=", ".join(n for n in good.determinant
                                               if det.loc[idx, f"{tgt}|{n}"] == 1)))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# Synthetic demo data (NOT real predictions)
# --------------------------------------------------------------------------- #
_DEMO_SEEDS = [
    "CC(C)(O)C(=O)Nc1ccc(C#N)c(C(F)(F)F)c1", "CC(=O)Nc1ccc(cc1)C#N", "N#Cc1ccc(NC(=O)C(C)(C)O)cc1",
    "Cn1cncc1Cc1ccc(cc1)C#N", "Cn1ncnc1C(c1ccc(C#N)cc1)c1ccc(C#N)cc1", "c1ccc(cc1)C(n1ccnc1)c1ccccc1",
    "CC12CCC3C(CCc4cc(O)ccc34)C1CCC2O", "Oc1ccc(cc1)C1=COc2cc(O)cc(O)c2C1=O", "Oc1ccc(cc1)C(=C(CC)c1ccccc1)CC",
    "Oc1ccc(cc1)-c1ccc(O)cc1", "OC(=O)CCCc1ccc(OCC)cc1", "O=C1NC(=O)C(S1)Cc1ccc(OCCN(C)c2ccccn2)cc1",
    "O=C1NC(=O)C(S1)Cc1ccc(OCCc2ccc(CC)nc2)cc1", "OC(=O)C(Cc1ccc(OCCc2nc(oc2C)-c2ccccc2)cc1)OC",
    "O=C(NC12CC3CC(CC(C3)C1)C2)c1ccccc1", "C1C2CC3CC1CC(C2)(C3)NC(=O)CC", "CC(C)NC(=O)c1ccc(cc1)C12CC3CC(CC(C3)C1)C2",
    "CCCCn1c(C)nnc1C12CC3CC(CC(C3)C1)C2", "CC(=O)Nc1ccccc1", "CCOC(=O)c1ccccc1", "c1ccc2ccccc2c1", "CCCCCC",
    "CC(C)Cc1ccc(cc1)C(C)C(O)=O", "COc1ccc(cc1)C(=O)NC", "O=C(O)c1ccccc1OC(C)=O", "Cc1ccc(cc1)S(N)(=O)=O",
    "CN1CCC(CC1)c1ccccc1", "Clc1ccc(cc1)C(c1ccc(Cl)cc1)C(Cl)(Cl)Cl", "OC(=O)c1ccc(cc1)C(F)(F)F",
    "c1ccc(Oc2ccccc2)cc1", "CC1=CC(=O)c2ccccc2C1=O", "Nc1ccc(cc1)S(=O)(=O)N",
]


def make_demo_predictions(n=400, seed=42):
    """Build a SYNTHETIC prediction table to exercise the notebook end to end.

    Compounds are random variants of a few reference chemotypes and probabilities are simulated
    from the determinants plus noise. The resulting statistics have NO scientific meaning.
    """
    rng = np.random.default_rng(seed)
    base = [Chem.MolFromSmiles(s) for s in _DEMO_SEEDS]
    smiles = set()
    tails = ["", "C", "CC", "O", "F", "Cl", "OC", "N", "C(F)(F)F"]
    while len(smiles) < n:
        m = base[rng.integers(len(base))]
        s = Chem.MolToSmiles(m)
        t = tails[rng.integers(len(tails))]
        cand = s + t if rng.random() < 0.5 else t + s
        mm = Chem.MolFromSmiles(cand)
        smiles.add(Chem.MolToSmiles(mm) if mm is not None else s)
        if len(smiles) < n and rng.random() < 0.2:
            smiles.add(Chem.MolToSmiles(m))
    smiles = sorted(smiles)[:n]
    mols = parse_smiles(smiles)
    det = determinant_matrix(mols)
    df = pd.DataFrame({"Smiles": smiles})
    for tgt in SHORTS:
        keys = [k for k in det.columns if k.startswith(tgt + "|")]
        signal = det[keys].sum(axis=1).values
        logit = -1.0 + 1.4 * signal + rng.normal(0, 1.0, size=len(df))
        p = 1 / (1 + np.exp(-logit))
        df[f"p_{tgt}"] = p
        df[f"label_{tgt}"] = (rng.random(len(df)) < p).astype(int)
        df[f"ad_cons_{tgt}"] = (rng.random(len(df)) < 0.65).astype(int)
    return df
