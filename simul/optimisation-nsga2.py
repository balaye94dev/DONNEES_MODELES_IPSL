"""
Optimisation multi-objectif NSGA-II (carbone incorporé / heures de surchauffe) pour six villes.
Dépend de model.py. Sorties dans simul/optimisation_runs/optimisation/.
Lancer :  python optimisation_nsga2.py
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # pas de fenêtre, sauvegarde directe des figures
import matplotlib.pyplot as plt
import seaborn as sns

from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from model import (
    PARAM_NAMES, CLIMATES, COMPARE_DIR, OUT_OPT, QUICK_TEST, scenario_dir,
    check_model, check_climates, evaluate_many, evaluate_series_many, valid_mask, start_executor, stop_executor,
    compute_oh, epw_dry_bulb, epw_monthly, fixed_vector,
    expand, parse_selection_args, selection_bounds, selection_labels, describe_selection, save_configuration,
)

# ==============================================================
# CONFIGURATION DE L'OPTIMISATION
# ==============================================================

POP_SIZE = 20
N_GEN = 20
SEEDS = list(range(1, 11))     # 10 répétitions indépendantes
RUN_PEARSON = False            # Pearson en option (biaisé sur des points échantillonnés par NSGA-II)

if QUICK_TEST:
    POP_SIZE, N_GEN, SEEDS = 4, 2, [1]

# ---- Variables optimisées ----
# Mettez un # devant celles que vous NE voulez PAS optimiser : elles sont alors figées.
# La ligne de commande peut remplacer cette liste :  --variables Nom1 Nom2 ...   (voir --list)
VARIABLES = [
    "VentilationDay",
    "VentilationNight",
    "WallThickness",
    "WallAbsorptance",
    "RoofAbsorptance",
    "WallDensity",
    "RoofDensity",
    "WindowToWallRatio",
    "OverhangDepth",
    "GlazingSHGC",
    "CementRatio",
    "RoofInsulation",
]

# Valeur des variables figées (sinon : FIXED_VALUES de commun.py, sinon milieu des bornes).
# Exemple : {"OverhangDepth": 0.0, "RoofInsulation": 0.0}   ou en ligne de commande : --fix OverhangDepth=0
FIXED = {}

# Renseignés par configure() au démarrage, d'après la sélection ci-dessus.
OPT_NAMES, OPT_BOUNDS, OPT_LABELS, FIXED_VEC = [], [], [], None

# Dossier de sortie du climat en cours (défini dans main()).
OUT_DIR = OUT_OPT


def configure(names, fixed_vec):
    global OPT_NAMES, OPT_BOUNDS, OPT_LABELS, FIXED_VEC
    OPT_NAMES = list(names)
    OPT_BOUNDS = selection_bounds(names)
    OPT_LABELS = selection_labels(names)
    FIXED_VEC = fixed_vec

# ==============================================================
# PROBLEME D'OPTIMISATION
# ==============================================================

class CityProblem(Problem):

    def __init__(self, weather):
        super().__init__(
            n_var=len(OPT_NAMES),
            n_obj=2,
            xl=np.array([b[0] for b in OPT_BOUNDS]),
            xu=np.array([b[1] for b in OPT_BOUNDS]),
        )
        self.weather = weather

    def _evaluate(self, X, out, *args, **kwargs):
        # X ne contient que les variables optimisées : on le complète avec les valeurs figées
        out["F"] = evaluate_many(self.weather, expand(X, OPT_NAMES, FIXED_VEC))

# ==============================================================
# OUTILS
# ==============================================================

def summarize_run(res):
    """Réduit un résultat pymoo (lourd) à ce qui sert aux analyses."""
    X_list, F_list, gen_opt, best_oh = [], [], [], []

    for algo in res.history:
        for pop in (algo.pop, algo.off):
            if pop is not None and len(pop) > 0:
                X_list.append(pop.get("X"))
                F_list.append(pop.get("F"))

        Fo = algo.opt.get("F")
        gen_opt.append(Fo[valid_mask(Fo)])

        Fp = algo.pop.get("F")
        Fp = Fp[valid_mask(Fp)]
        best_oh.append(Fp[:, 1].min() if len(Fp) else np.nan)

    X, F = np.vstack(X_list), np.vstack(F_list)
    m = valid_mask(F)

    Xp, Fp = np.atleast_2d(res.X), np.atleast_2d(res.F)
    mp = valid_mask(Fp)

    return {
        "X": X[m], "F": F[m],
        "Xp": Xp[mp], "Fp": Fp[mp],
        "gen_opt": gen_opt,
        "best_oh": np.array(best_oh),
    }


def merge_runs(runs):
    """Fusionne les seeds : solutions explorées uniques et front de Pareto global."""
    X = np.vstack([r["X"] for r in runs])
    F = np.vstack([r["F"] for r in runs])
    XF = np.unique(np.hstack([X, F]), axis=0)
    n = len(OPT_NAMES)
    X, F = XF[:, :n], XF[:, n:]

    Xp = np.vstack([r["Xp"] for r in runs])
    Fp = np.vstack([r["Fp"] for r in runs])
    XFp = np.unique(np.hstack([Xp, Fp]), axis=0)
    Xp, Fp = XFp[:, :n], XFp[:, n:]

    if len(Fp) > 0:
        nd = NonDominatedSorting().do(Fp, only_non_dominated_front=True)
        Xp, Fp = Xp[nd], Fp[nd]

    return X, F, Xp, Fp


def hypervolume_curves(runs, F_ref):
    """Hypervolume par génération et par seed.
    Normalisation par ideal/nadir calculés sur toutes les solutions explorées de la ville
    (les valeurs ne sont comparables qu'au sein d'une même ville)."""
    ideal, nadir = F_ref.min(axis=0), F_ref.max(axis=0)
    span = np.where(nadir - ideal > 0, nadir - ideal, 1.0)
    hv = HV(ref_point=np.array([1.1, 1.1]))

    curves = []
    for r in runs:
        c = [hv((Fg - ideal) / span) if len(Fg) else 0.0 for Fg in r["gen_opt"]]
        curves.append(c)
    return np.array(curves)

# ==============================================================
# FIGURES
# ==============================================================

def plot_pareto(city, runs, F_all, F_front):
    plt.figure(figsize=(8, 6))
    plt.scatter(F_all[:, 0], F_all[:, 1], color="lightgrey", s=40, label="Explored (all seeds)")

    cmap = plt.cm.tab10
    for i, r in enumerate(runs):
        plt.scatter(r["Fp"][:, 0], r["Fp"][:, 1], s=25, color=cmap(i % 10), alpha=0.8,
                    label=f"Seed {SEEDS[i]}" if i < 3 else None)

    plt.scatter(F_front[:, 0], F_front[:, 1], color="red", s=90, edgecolor="k",
                label="Merged Pareto front")

    plt.xlabel("Embodied Carbon (kgCO₂e/m²)")
    plt.ylabel("Overheating Hours (hrs)")
    plt.title(f"Pareto Front for {city}", fontsize=18, fontweight="bold")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"pareto_{city}.png"), dpi=300)
    plt.close()


def plot_convergence(city, hv_curves, best_oh_curves):
    gens = np.arange(1, hv_curves.shape[1] + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, data, ylabel, title in [
        (axes[0], hv_curves, "Normalised hypervolume", "Hypervolume"),
        (axes[1], best_oh_curves, "Best overheating hours (hrs)", "Best OH"),
    ]:
        mean, std = np.nanmean(data, axis=0), np.nanstd(data, axis=0)
        ax.plot(gens, mean, marker="o", label=f"Mean ({data.shape[0]} seeds)")
        ax.fill_between(gens, mean - std, mean + std, alpha=0.25, label="± 1 std")
        ax.set_xlabel("Generations")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(f"Algorithm Convergence for {city}", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"convergence_{city}.png"), dpi=300)
    plt.close()


def plot_exploratory_scatter(city, X, F):
    """Nuages de points exploratoires (échantillonnage biaisé par NSGA-II : ne pas interpréter
    comme une sensibilité globale, voir les indices de Sobol)."""
    OH = F[:, 1]
    n_cols = 4
    n_rows = int(np.ceil(len(OPT_NAMES) / n_cols))

    plt.figure(figsize=(4 * min(n_cols, len(OPT_NAMES)), 3.5 * n_rows))
    for k in range(len(OPT_NAMES)):
        plt.subplot(n_rows, min(n_cols, len(OPT_NAMES)), k + 1)
        plt.scatter(X[:, k], OH, alpha=0.5)
        plt.xlabel(OPT_LABELS[k])
        if k % n_cols == 0:
            plt.ylabel("Overheating Hours (hrs)")
    plt.suptitle(f"Exploratory scatter for {city}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"exploratory_{city}.png"), dpi=300)
    plt.close()


def pearson_analysis(all_X, all_F):
    rows = []
    for city in all_X:
        X, F = all_X[city], all_F[city]
        data = pd.DataFrame({
            **{name: X[:, i] for i, name in enumerate(OPT_NAMES)},
            "OH": F[:, 1], "Carbon": F[:, 0],
        })
        corr = data.corr(method="pearson")

        for obj in ["OH", "Carbon"]:
            rows.append([city, obj] + [corr.loc[obj, p] for p in OPT_NAMES])

        table = corr.loc[["OH", "Carbon"], OPT_NAMES].copy()
        table.columns = [l.replace(" (", "\n(") for l in OPT_LABELS]
        table.index = ["OH\n(h)", "Carbon\n(kgCO₂e/m²)"]

        plt.figure(figsize=(max(6, 1.3 * len(OPT_NAMES)), 3))
        sns.heatmap(table, annot=True, cmap="coolwarm", vmin=-1, vmax=1, center=0, fmt=".2f", linewidths=0.5)
        plt.title(f"Pearson Correlation Coefficients for {city}", fontsize=12, fontweight="bold", pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"Pearson_Heatmap_{city}.png"), dpi=300, bbox_inches="tight")
        plt.close()

    pd.DataFrame(rows, columns=["City", "Objective"] + OPT_NAMES).to_csv(
        os.path.join(OUT_DIR, "Pearson_All_Cities.csv"), index=False
    )

# ==============================================================
# COMPARAISON DES CLIMATS (présent / futur)
# ==============================================================
# Exécutée automatiquement à la fin quand les fronts des deux climats existent (voir main()).
# Sorties dans simul/optimisation_runs/comparaison/ :
#   fronts_pareto_comparaison.png    fronts de Pareto des deux climats superposés
#   reevaluation_conceptions.png     conceptions optimales du climat de référence re-simulées en climat futur
#   conceptions_reference.png        OH de conceptions types (référence, carbone min, compromis, OH min)
#   conceptions_variation_OH.png     carte de chaleur de la variation de OH (futur - présent)
#   climat_mensuel_<ville>.png       moyennes mensuelles de la température, du DNI, de l'humidité et du vent
#                                    des deux fichiers météo (une figure par ville)
#   + CSV : reevaluation, conceptions_reference, indicateurs_climatiques_mensuels, hypervolume_commun

COMPARE = True               # False : aucune comparaison automatique
COMPARE_REF = None           # climat de référence (None : le premier de CLIMATES)
COMPARE_FUT = None           # climat futur (None : le dernier de CLIMATES)
MAX_SOLUTIONS = 30           # nombre maximal de solutions du front re-simulées par ville

# Options de ligne de commande propres à ce script
COMPARE_ARGS = [
    (("--sans-comparaison",), dict(action="store_true", help="ne compare pas les climats")),
    (("--comparaison-seule",), dict(action="store_true",
                                    help="compare à partir des résultats existants, sans relancer l'optimisation")),
    (("--ref",), dict(help="climat de référence de la comparaison")),
    (("--fut",), dict(help="climat futur de la comparaison")),
    (("--max-solutions",), dict(type=int, help="solutions du front re-simulées par ville")),
]

C_REF, C_FUT, C_FIX = "#edc7a2", "#d62728", "#ff7f0e"
X_LABEL = "Embodied Carbon (kgCO₂e/m²)"
Y_LABEL = "Overheating Hours (hrs)"
COL_CARBON, COL_OH = "Carbon_kgCO2e_m2", "OH"


def _front_path(scenario):
    return os.path.join(scenario_dir(OUT_OPT, scenario), "solutions_optimales.csv")


def _load_front(scenario):
    path = _front_path(scenario)
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    return df if len(df) else None


def _grid(n, cols=3, w=5.5, h=4.5):
    cols = min(cols, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(w * cols, h * rows), squeeze=False)
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.axis("off")
    return fig, flat[:n]


def _save(fig, name):
    path = os.path.join(COMPARE_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("  ->", path)


def _knee_point(F):
    """Indice du point du front (trié par carbone croissant) le plus éloigné de la droite reliant ses extrémités."""
    if len(F) < 3:
        return 0
    span = np.ptp(F, axis=0)
    G = (F - F.min(axis=0)) / np.where(span > 0, span, 1.0)
    a, b = G[0], G[-1]
    ab = b - a
    norm = np.linalg.norm(ab)
    if norm == 0:
        return 0
    dist = np.abs(ab[0] * (G[:, 1] - a[1]) - ab[1] * (G[:, 0] - a[0])) / norm
    return int(np.argmax(dist))


def _select_designs(d, n_max):
    """Front d'une ville trié par carbone, sous-échantillonné à n_max points en gardant les conceptions types.
    Retourne (front trié, indices à simuler, {nom de conception: indice})."""
    d = d.sort_values(COL_CARBON).reset_index(drop=True)
    F = d[[COL_CARBON, COL_OH]].values
    named = {"Min carbon": 0, "Compromise": _knee_point(F), "Min OH": int(np.argmin(F[:, 1]))}
    idx = set(np.unique(np.linspace(0, len(d) - 1, min(n_max, len(d))).round().astype(int)).tolist())
    idx |= set(named.values())
    return d, sorted(idx), named


def _reevaluate(city, d, idx, ref_path, fut_path):
    """Re-simule en climat futur les conceptions d[idx] (optimales en climat de référence) et calcule OH avec
    le critère adaptatif du climat futur, puis avec la limite de confort du climat de référence."""
    results = evaluate_series_many(fut_path, d.loc[idx, PARAM_NAMES].values)
    T_limit = epw_dry_bulb(ref_path)
    rows = []
    for i, res in zip(idx, results):
        if isinstance(res, str):
            continue
        _, T_int, T_ext, weekday = res
        limit = T_limit if len(T_limit) == len(T_ext) else None
        rows.append({
            "City": city, "row": i, "Carbon": d.loc[i, COL_CARBON], "OH_ref": d.loc[i, COL_OH],
            "OH_fut": compute_oh(T_int, T_ext, weekday=weekday),
            "OH_fut_limite_ref": compute_oh(T_int, T_ext, T_ext_limit=limit, weekday=weekday),
            **{p: d.loc[i, p] for p in PARAM_NAMES},
        })
    return pd.DataFrame(rows)


def _fig_fronts(cities, front_ref, front_fut, ref, fut):
    fig, axes = _grid(len(cities))
    for ax, city in zip(axes, cities):
        for front, color, label in ((front_ref, C_REF, ref), (front_fut, C_FUT, fut)):
            d = front[front.City == city].sort_values(COL_CARBON)
            ax.plot(d[COL_CARBON], d[COL_OH], "-o", color=color, ms=5, lw=1.2, label=label)
        ax.set_title(city, fontweight="bold")
        ax.set_xlabel(X_LABEL)
        ax.set_ylabel(Y_LABEL)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle(f"Pareto fronts: {ref} vs {fut}", fontsize=15, fontweight="bold")
    _save(fig, "fronts_pareto_comparaison.png")


def _fig_reeval(reeval, cities, ref, fut):
    fig, axes = _grid(len(cities))
    for ax, city in zip(axes, cities):
        d = reeval[reeval.City == city].sort_values("Carbon")
        for _, r in d.iterrows():
            ax.annotate("", xy=(r.Carbon, r.OH_fut), xytext=(r.Carbon, r.OH_ref),
                        arrowprops=dict(arrowstyle="->", color="grey", lw=0.8))
        ax.scatter(d.Carbon, d.OH_ref, color=C_REF, s=30, label=f"{ref} (optimised)")
        ax.scatter(d.Carbon, d.OH_fut, color=C_FUT, s=30, label=f"same designs in {fut}")
        ax.scatter(d.Carbon, d.OH_fut_limite_ref, color=C_FIX, marker="^", facecolors="none", s=35,
                   label=f"{fut}, comfort limit of {ref}")
        ax.set_title(city, fontweight="bold")
        ax.set_xlabel(X_LABEL)
        ax.set_ylabel(Y_LABEL)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Do the {ref} optimal designs hold in {fut}?", fontsize=15, fontweight="bold")
    _save(fig, "reevaluation_conceptions.png")


def _fig_designs(design_df, ref, fut):
    order = ["Reference", "Min carbon", "Compromise", "Min OH"]
    cities = list(design_df.City.unique())
    fig, axes = _grid(len(cities))
    for ax, city in zip(axes, cities):
        d = design_df[design_df.City == city].set_index("Design").reindex(order)
        x = np.arange(len(order))
        ax.bar(x - 0.2, d.OH_ref, 0.4, color=C_REF, label=ref)
        ax.bar(x + 0.2, d.OH_fut, 0.4, color=C_FUT, label=fut)
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=20)
        ax.set_ylabel(Y_LABEL)
        ax.set_title(city, fontweight="bold")
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend()
    fig.suptitle("Overheating hours of reference designs", fontsize=15, fontweight="bold")
    _save(fig, "conceptions_reference.png")

    pivot = design_df.pivot(index="City", columns="Design", values="dOH").reindex(columns=order)
    fig, ax = plt.subplots(figsize=(7, 0.7 * len(pivot) + 2))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="Reds", linewidths=0.5, ax=ax,
                cbar_kws={"label": "Change in overheating hours"})
    ax.set_title(f"Overheating hours: {fut} minus {ref}", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    _save(fig, "conceptions_variation_OH.png")


def _climate_indicators(cities, ref, fut):
    """Moyennes mensuelles de la température, de l'éclairement normal direct (DNI), de l'humidité relative et
    de la vitesse du vent des deux fichiers météo : une figure par ville et un tableau CSV."""
    variables = [("T", "Dry-bulb temperature (°C)"), ("DNI", "Direct normal irradiance (W/m²)"),
                 ("RH", "Relative humidity (%)"), ("Wind", "Wind speed (m/s)")]
    months = np.arange(1, 13)
    labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    rows = []
    for city in cities:
        m = {sc: epw_monthly(CLIMATES[sc][city]) for sc in (ref, fut)}
        for sc in (ref, fut):
            rows.append(m[sc].reset_index().assign(City=city, Scenario=sc))

        fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
        for ax, (key, ylabel) in zip(axes.ravel(), variables):
            ax.bar(months - 0.2, m[ref][key], 0.4, color=C_REF, label=ref)
            ax.bar(months + 0.2, m[fut][key], 0.4, color=C_FUT, label=fut)
            ax.set_xticks(months)
            ax.set_xticklabels(labels)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3, axis="y")
        axes[0, 0].legend()
        fig.suptitle(f"Monthly climate: {city}", fontsize=15, fontweight="bold")
        _save(fig, f"climat_mensuel_{city}.png")

    df = pd.concat(rows, ignore_index=True)[["City", "Scenario", "Month", "T", "DNI", "RH", "Wind"]]
    df.to_csv(os.path.join(COMPARE_DIR, "indicateurs_climatiques_mensuels.csv"), index=False)


def _hypervolume_commun(cities, front_ref, front_fut, ref, fut):
    """Hypervolume des deux fronts avec UNE normalisation commune (idéal et nadir de l'union des deux fronts
    de la ville), seule façon de comparer les valeurs entre climats."""
    rows = []
    hv = HV(ref_point=np.array([1.1, 1.1]))
    for city in cities:
        fr = front_ref[front_ref.City == city][[COL_CARBON, COL_OH]].values
        ff = front_fut[front_fut.City == city][[COL_CARBON, COL_OH]].values
        F_all = np.vstack([p[valid_mask(p)] for p in (fr, ff) if len(p)])
        ideal, nadir = F_all.min(axis=0), F_all.max(axis=0)
        span = np.where(nadir - ideal > 0, nadir - ideal, 1.0)
        rows.append({"City": city, f"HV {ref}": float(hv((fr - ideal) / span)),
                     f"HV {fut}": float(hv((ff - ideal) / span))})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(COMPARE_DIR, "hypervolume_commun.csv"), index=False)
    print("  Hypervolume des fronts (normalisation commune aux deux climats) :")
    print(df.to_string(index=False))


def compare_climates(ref, fut, max_solutions):
    front_ref, front_fut = _load_front(ref), _load_front(fut)
    cities = [c for c in CLIMATES[ref] if c in CLIMATES[fut]
              and c in set(front_ref.City) and c in set(front_fut.City)]
    if not cities:
        print("Comparaison ignorée : aucune ville commune aux deux fronts.")
        return
    print(f"\n################ Comparaison {ref} / {fut} : {', '.join(cities)} ################")

    print("\n[1] Indicateurs climatiques")
    _climate_indicators(cities, ref, fut)
    print("\n[2] Fronts de Pareto superposés")
    _fig_fronts(cities, front_ref, front_fut, ref, fut)
    print("\n[3] Hypervolume commun")
    _hypervolume_commun(cities, front_ref, front_fut, ref, fut)

    print(f"\n[4] Ré-évaluation des conceptions optimales de {ref} en climat {fut} (EnergyPlus)")
    reeval_rows, design_rows = [], []
    for city in cities:
        print(f"  {city}")
        d, idx, named = _select_designs(front_ref[front_ref.City == city], max_solutions)
        re = _reevaluate(city, d, idx, CLIMATES[ref][city], CLIMATES[fut][city])
        if re.empty:
            print(f"  [ATTENTION] {city} : aucune ré-évaluation réussie.")
            continue
        reeval_rows.append(re)
        for name, i in named.items():
            r = re[re.row == i]
            if len(r):
                design_rows.append({"City": city, "Design": name, "Carbon": float(r.Carbon.iloc[0]),
                                    "OH_ref": float(r.OH_ref.iloc[0]), "OH_fut": float(r.OH_fut.iloc[0])})

        # conception de référence : toutes les variables au milieu de leurs bornes (ou FIXED_VALUES)
        x0 = fixed_vector()
        F_ref = evaluate_many(CLIMATES[ref][city], x0)
        F_fut = evaluate_many(CLIMATES[fut][city], x0)
        if valid_mask(F_ref)[0] and valid_mask(F_fut)[0]:
            design_rows.append({"City": city, "Design": "Reference", "Carbon": float(F_ref[0, 0]),
                                "OH_ref": float(F_ref[0, 1]), "OH_fut": float(F_fut[0, 1])})

    if not reeval_rows:
        return
    reeval = pd.concat(reeval_rows, ignore_index=True)
    reeval.to_csv(os.path.join(COMPARE_DIR, "reevaluation.csv"), index=False)
    _fig_reeval(reeval, [c for c in cities if c in set(reeval.City)], ref, fut)

    designs = pd.DataFrame(design_rows)
    designs["dOH"] = designs.OH_fut - designs.OH_ref
    designs.to_csv(os.path.join(COMPARE_DIR, "conceptions_reference.csv"), index=False)
    _fig_designs(designs, ref, fut)

    change = reeval.assign(d=reeval.OH_fut - reeval.OH_ref).groupby("City").d.mean().round(1)
    print(f"\nVariation moyenne de OH des conceptions optimales ({fut} - {ref}), en heures :")
    print(change.to_string())


def run_comparison(ref, fut, max_solutions):
    for sc in (ref, fut):
        if sc not in CLIMATES:
            raise ValueError(f"Climat inconnu : {sc}. Climats valides : {list(CLIMATES)}")
    if ref == fut:
        print("Comparaison ignorée : un seul climat défini.")
        return
    missing = [sc for sc in (ref, fut) if _load_front(sc) is None]
    if missing:
        print(f"\nComparaison ignorée : pas de front de Pareto pour {', '.join(missing)}. "
              f"Lancez  python optimisation_nsga2.py --climats {' '.join(missing)}")
        return
    compare_climates(ref, fut, max_solutions)


# ==============================================================
# ÉTUDE COMPLÈTE
# ==============================================================

def run_study(sites):

    all_X, all_F = {}, {}
    hv_rows, solution_rows = [], []

    for city, weather in sites.items():
        print(f"\n===== {city} =====")

        # ---- Répétitions avec plusieurs seeds ----
        runs = []
        for seed in SEEDS:
            print(f"[{city}] NSGA-II, seed {seed}")
            res = minimize(
                CityProblem(weather),
                NSGA2(pop_size=POP_SIZE),
                termination=("n_gen", N_GEN),
                seed=seed,
                save_history=True,
                verbose=False,
            )
            runs.append(summarize_run(res))

        X_all, F_all, Xp_front, Fp_front = merge_runs(runs)
        all_X[city], all_F[city] = X_all, F_all

        if len(F_all) == 0:
            print(f"[{city}] aucune solution valide, ville ignorée.")
            continue

        # ---- Hypervolume ----
        hv_curves = hypervolume_curves(runs, F_all)
        best_oh_curves = np.array([r["best_oh"] for r in runs])

        for s, seed in enumerate(SEEDS):
            hv_rows.append({"City": city, "Seed": seed, "HV_final": hv_curves[s, -1],
                            "BestOH_final": best_oh_curves[s, -1]})

        # ---- Figures ----
        plot_pareto(city, runs, F_all, Fp_front)
        plot_convergence(city, hv_curves, best_oh_curves)
        plot_exploratory_scatter(city, X_all, F_all)

        # solutions complètes : variables optimisées + variables figées
        for x, f in zip(expand(Xp_front, OPT_NAMES, FIXED_VEC), Fp_front):
            solution_rows.append({
                "City": city,
                **{name: x[i] for i, name in enumerate(PARAM_NAMES)},
                "Carbon_kgCO2e_m2": f[0], "OH": f[1],
            })

    # ---- Sauvegardes globales ----
    pd.DataFrame(solution_rows).to_csv(os.path.join(OUT_DIR, "solutions_optimales.csv"), index=False)

    hv_df = pd.DataFrame(hv_rows)
    hv_df.to_csv(os.path.join(OUT_DIR, "hypervolume_par_seed.csv"), index=False)
    if not hv_df.empty:
        summary = hv_df.groupby("City")[["HV_final", "BestOH_final"]].agg(["mean", "std", "min", "max"])
        summary.to_csv(os.path.join(OUT_DIR, "hypervolume_resume.csv"))
        print("\nHypervolume final (moyenne et écart-type sur les seeds) :")
        print(summary)

    # Comparaison globale entre villes
    plt.figure(figsize=(9, 6))
    for city, F in all_F.items():
        if len(F):
            plt.scatter(F[:, 0], F[:, 1], s=25, alpha=0.8, label=city)
    if any(len(F) for F in all_F.values()):
        plt.legend()
    plt.xlabel("Embodied Carbon (kgCO₂e/m²)")
    plt.ylabel("Overheating Hours (hrs)")
    plt.title("Comparison of Explored Solutions Across Cities", fontsize=16, fontweight="bold")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "pareto_all_cities.png"), dpi=300)
    plt.close()

    if RUN_PEARSON:
        pearson_analysis({c: all_X[c] for c in all_X if len(all_F[c])},
                         {c: all_F[c] for c in all_F if len(all_F[c])})


def main():
    global OUT_DIR
    names, fixed_vec, scenarios, args = parse_selection_args(
        VARIABLES, FIXED, min_vars=1, description="Optimisation NSGA-II (carbone / surchauffe)",
        extra=COMPARE_ARGS)
    configure(names, fixed_vec)
    describe_selection(OPT_NAMES, FIXED_VEC)
    check_climates(scenarios)
    check_model()
    start_executor()
    try:
        if not args.comparaison_seule:
            for scenario in scenarios:
                print(f"\n################ Climat : {scenario} ################")
                OUT_DIR = scenario_dir(OUT_OPT, scenario)      # un sous-dossier de sortie par climat
                save_configuration(os.path.join(OUT_DIR, "configuration_variables.json"), OPT_NAMES, FIXED_VEC,
                                   extra={"climat": scenario, "fichiers_meteo": CLIMATES[scenario],
                                          "POP_SIZE": POP_SIZE, "N_GEN": N_GEN, "SEEDS": SEEDS})
                run_study(CLIMATES[scenario])

        if COMPARE and not args.sans_comparaison:
            run_comparison(args.ref or COMPARE_REF or list(CLIMATES)[0],
                           args.fut or COMPARE_FUT or list(CLIMATES)[-1],
                           args.max_solutions or MAX_SOLUTIONS)
    finally:
        stop_executor()


if __name__ == "__main__":
    main()