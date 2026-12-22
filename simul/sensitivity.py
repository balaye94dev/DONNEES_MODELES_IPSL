"""
Analyse de sensibilité globale de Sobol (indices S1 et ST) du carbone incorporé et des heures de
surchauffe, pour six villes. Dépend de commun.py. Sorties dans simul/optimisation_runs/sensibilite/.
Lancer :  python sensibilite_sobol.py
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # pas de fenêtre, sauvegarde directe des figures
import matplotlib.pyplot as plt

from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze

from model import (
    CLIMATES, COMPARE_DIR, OUT_SENS, OCC_ONLY, QUICK_TEST, scenario_dir,
    check_model, check_climates, evaluate_many, valid_mask, start_executor, stop_executor,
    expand, parse_selection_args, selection_bounds, selection_labels, describe_selection, save_configuration,
)

# ==============================================================
# CONFIGURATION DE L'ANALYSE
# ==============================================================

# N doit être une puissance de 2. Coût par ville : N x (n_var + 2) simulations
# (128 x 14 = 1792 avec 12 variables ; 128 x 8 = 1024 avec 6 variables).
N_SOBOL = 128
SOBOL_SEED = 1

if QUICK_TEST:
    N_SOBOL = 4

# ---- Variables analysées ----
# Mettez un # devant celles que vous NE voulez PAS analyser : elles sont alors figées.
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
FIXED = {}

# Renseignés par configure() au démarrage, d'après la sélection ci-dessus.
SEL_NAMES, SEL_LABELS, FIXED_VEC, SOBOL_PROBLEM = [], [], None, None

# Dossier de sortie et nom du climat en cours (définis dans main()).
OUT_DIR = OUT_SENS
SCENARIO = ""


def configure(names, fixed_vec):
    global SEL_NAMES, SEL_LABELS, FIXED_VEC, SOBOL_PROBLEM
    SEL_NAMES = list(names)
    SEL_LABELS = selection_labels(names)
    FIXED_VEC = fixed_vec
    SOBOL_PROBLEM = {"num_vars": len(names), "names": SEL_NAMES, "bounds": selection_bounds(names)}

# ==============================================================
# SENSIBILITÉ GLOBALE DE SOBOL
# ==============================================================

OBJ_NAMES = ["Carbon", "OH"]


def sobol_analysis(city, weather):
    X = sobol_sample.sample(SOBOL_PROBLEM, N_SOBOL, calc_second_order=False, seed=SOBOL_SEED)
    F = evaluate_many(weather, expand(X, SEL_NAMES, FIXED_VEC))

    bad = ~valid_mask(F)
    if bad.all():
        print(f"[Sobol] {city} : toutes les simulations ont échoué, analyse ignorée.")
        return None

    # nuages de points exploratoires (simulations réussies uniquement, avant remplacement des échecs)
    plot_scatter_oh(city, X[~bad], F[~bad, 1])
    plot_scatter_carbon_once(X[~bad], F[~bad, 0])

    if bad.any():
        print(f"[Sobol] {city} : {bad.sum()} échec(s) remplacé(s) par la médiane (précision réduite).")
        for j in range(2):
            F[bad, j] = np.median(F[~bad, j])

    rows = []
    for j, obj in enumerate(OBJ_NAMES):
        Si = sobol_analyze.analyze(
            SOBOL_PROBLEM, F[:, j],
            calc_second_order=False, print_to_console=False, seed=SOBOL_SEED,
        )
        for i, p in enumerate(SEL_NAMES):
            rows.append({
                "City": city, "Objective": obj, "Parameter": p,
                "S1": Si["S1"][i], "S1_conf": Si["S1_conf"][i],
                "ST": Si["ST"][i], "ST_conf": Si["ST_conf"][i],
            })
    return pd.DataFrame(rows)


SOBOL_COLORS = {"S1": "#1f77b4", "ST": "#ff7f0e"}


def _sobol_bars(ax, d, ylabel=True):
    """Barres S1 et ST (avec intervalles de confiance) pour les variables du tableau d."""
    x = np.arange(len(d))
    ax.bar(x - 0.2, d["S1"], 0.4, yerr=d["S1_conf"], capsize=3, color=SOBOL_COLORS["S1"], label="S1 (first order)")
    ax.bar(x + 0.2, d["ST"], 0.4, yerr=d["ST_conf"], capsize=3, color=SOBOL_COLORS["ST"], label="ST (total)")
    ax.set_xticks(x)
    ax.set_xticklabels(d["Parameter"], rotation=35, ha="right")
    if ylabel:
        ax.set_ylabel("Sobol index")
    ax.grid(alpha=0.3, axis="y")


def plot_sobol_oh(df):
    """Indices S1 et ST sur les heures de surchauffe : une sous-figure par ville, sur une seule figure."""
    cities = list(df["City"].unique())
    cols = min(3, len(cities))
    rows = int(np.ceil(len(cities) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 5 * rows), sharey=True, squeeze=False)
    flat = axes.ravel()
    for ax in flat[len(cities):]:
        ax.axis("off")
    for ax, city in zip(flat, cities):
        _sobol_bars(ax, df[(df["City"] == city) & (df["Objective"] == "OH")],
                    ylabel=ax.get_subplotspec().is_first_col())
        ax.set_title(city, fontweight="bold")
    flat[0].legend()
    what = "overheating hours (occupied)" if OCC_ONLY else "overheating hours"
    fig.suptitle(f"Sobol indices on {what} - {SCENARIO}", fontsize=15, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "sobol_OH.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("  ->", path)


def plot_sobol_carbon(df):
    """Indices S1 et ST sur le carbone : une seule figure, car le carbone est un calcul géométrique qui ne dépend
    ni de la ville ni du climat. Les indices de la première ville sont tracés ; l'écart avec les autres villes
    est contrôlé. La figure est écrite à la racine du dossier de sensibilité."""
    c = df[df["Objective"] == "Carbon"]
    cities = list(c["City"].unique())
    d = c[c["City"] == cities[0]]
    ref = d.set_index("Parameter")[["S1", "ST"]]
    for city in cities[1:]:
        other = c[c["City"] == city].set_index("Parameter")[["S1", "ST"]]
        gap = float(np.nanmax((other - ref).abs().to_numpy()))
        if gap > 0.05:
            print(f"  [ATTENTION] indices du carbone différents entre {cities[0]} et {city} (écart max {gap:.2f}) : "
                  f"probablement des simulations en échec remplacées par la médiane.")

    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(d) + 3), 5.5))
    _sobol_bars(ax, d)
    ax.legend()
    ax.set_title("Sobol indices on embodied carbon (kgCO₂e/m²)\n(independent of city and climate)",
                 fontweight="bold")
    fig.tight_layout()
    path = os.path.join(OUT_SENS, "sobol_carbone.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("  ->", path)


SCATTER_COLOR, TREND_COLOR = "#1f77b4", "#d62728"
_CARBON_SCATTER_DONE = False


def _scatter_grid(X, y, ylabel, suptitle, path):
    """Nuage de points de y en fonction de chaque variable de l'échantillon de Sobol (échantillonnage uniforme,
    donc sans le biais d'un algorithme d'optimisation). La courbe rouge est la moyenne par dixième de la plage de
    la variable ; ρ est la corrélation de rang de Spearman, qui capte aussi les relations non linéaires monotones."""
    n = len(SEL_NAMES)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.7 * rows), sharey=True, squeeze=False)
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.axis("off")
    for k, ax in enumerate(flat[:n]):
        x = X[:, k]
        ax.scatter(x, y, s=8, alpha=0.35, color=SCATTER_COLOR)
        edges = np.linspace(x.min(), x.max(), 11)
        which = np.clip(np.digitize(x, edges) - 1, 0, 9)
        centers = (edges[:-1] + edges[1:]) / 2
        means = np.array([y[which == b].mean() if np.any(which == b) else np.nan for b in range(10)])
        ax.plot(centers, means, "-o", color=TREND_COLOR, ms=3, lw=1.5)
        rho = pd.Series(x).corr(pd.Series(y), method="spearman")
        ax.set_title(f"{SEL_LABELS[k]}\nSpearman ρ = {'n/a' if np.isnan(rho) else f'{rho:+.2f}'}", fontsize=9)
        ax.grid(alpha=0.3)
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel(ylabel)
    fig.suptitle(suptitle, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("  ->", path)


def plot_scatter_oh(city, X, oh):
    """Nuage de points de OH en fonction de chaque variable, une figure par ville."""
    what = "overheating hours (occupied)" if OCC_ONLY else "overheating hours"
    _scatter_grid(X, oh, "Overheating Hours (hrs)", f"Exploratory scatter on {what} - {city} - {SCENARIO}",
                  os.path.join(OUT_DIR, f"sobol_nuage_OH_{city}.png"))


def plot_scatter_carbon_once(X, carbon):
    """Nuage de points du carbone : une seule figure (le carbone ne dépend ni de la ville ni du climat), écrite à la
    racine du dossier de sensibilité à partir de la première ville traitée."""
    global _CARBON_SCATTER_DONE
    if _CARBON_SCATTER_DONE:
        return
    _scatter_grid(X, carbon, "Embodied carbon (kgCO₂e/m²)",
                  "Exploratory scatter on embodied carbon (independent of city and climate)",
                  os.path.join(OUT_SENS, "sobol_nuage_carbone.png"))
    _CARBON_SCATTER_DONE = True


# ==============================================================
# COMPARAISON DES CLIMATS (présent / futur)
# ==============================================================
# Exécutée automatiquement à la fin quand les indices de Sobol des deux climats existent.
# Sortie : simul/optimisation_runs/comparaison/sobol_comparaison.png

COMPARE = True               # False : aucune comparaison automatique
COMPARE_REF = None           # climat de référence (None : le premier de CLIMATES)
COMPARE_FUT = None           # climat futur (None : le dernier de CLIMATES)

# Options de ligne de commande propres à ce script
COMPARE_ARGS = [
    (("--sans-comparaison",), dict(action="store_true", help="ne compare pas les climats")),
    (("--comparaison-seule",), dict(action="store_true",
                                    help="compare à partir des résultats existants, sans relancer Sobol")),
    (("--ref",), dict(help="climat de référence de la comparaison")),
    (("--fut",), dict(help="climat futur de la comparaison")),
]


def compare_sobol(ref, fut):
    for sc in (ref, fut):
        if sc not in CLIMATES:
            raise ValueError(f"Climat inconnu : {sc}. Climats valides : {list(CLIMATES)}")
    paths = {sc: os.path.join(scenario_dir(OUT_SENS, sc), "Sobol_All_Cities.csv") for sc in (ref, fut)}
    missing = [sc for sc, p in paths.items() if not os.path.exists(p)]
    if ref == fut or missing:
        if missing:
            print(f"\nComparaison de Sobol ignorée : résultats absents pour {', '.join(missing)}. "
                  f"Lancez  python sensibilite_sobol.py --climats {' '.join(missing)}")
        return

    s_ref, s_fut = (pd.read_csv(paths[sc]) for sc in (ref, fut))
    cities = [c for c in s_ref.City.unique() if c in set(s_fut.City)]
    cols = min(2, len(cities))
    rows = int(np.ceil(len(cities) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(9 * cols, 4.5 * rows), squeeze=False)
    flat = axes.ravel()
    for ax in flat[len(cities):]:
        ax.axis("off")
    for ax, city in zip(flat, cities):
        a = s_ref[(s_ref.City == city) & (s_ref.Objective == "OH")].reset_index(drop=True)
        b = (s_fut[(s_fut.City == city) & (s_fut.Objective == "OH")]
             .set_index("Parameter").reindex(a.Parameter).reset_index())
        x = np.arange(len(a))
        ax.bar(x - 0.2, a.ST, 0.4, yerr=a.ST_conf, capsize=3, color="#1f77b4", label=ref)
        ax.bar(x + 0.2, b.ST, 0.4, yerr=b.ST_conf, capsize=3, color="#d62728", label=fut)
        ax.set_xticks(x)
        ax.set_xticklabels(a.Parameter, rotation=35, ha="right")
        ax.set_ylabel("Total Sobol index (ST) on OH")
        ax.set_title(city, fontweight="bold")
        ax.grid(alpha=0.3, axis="y")
    flat[0].legend()
    fig.suptitle("Variable importance for overheating hours", fontsize=15, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(COMPARE_DIR, "sobol_comparaison.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"\n################ Comparaison de Sobol {ref} / {fut} ################\n  ->", path)


# ==============================================================
# ÉTUDE COMPLÈTE
# ==============================================================

def run_study(sites):
    global _CARBON_SCATTER_DONE
    _CARBON_SCATTER_DONE = False
    tables = []

    for city, weather in sites.items():
        print(f"\n===== {city} =====")
        print(f"[{city}] Analyse de Sobol ({N_SOBOL * (len(SEL_NAMES) + 2)} simulations)")
        sob = sobol_analysis(city, weather)
        if sob is not None:
            tables.append(sob)

    if tables:
        sobol_df = pd.concat(tables, ignore_index=True)
        sobol_df.to_csv(os.path.join(OUT_DIR, "Sobol_All_Cities.csv"), index=False)
        plot_sobol_oh(sobol_df)
        plot_sobol_carbon(sobol_df)
        print("\nIndices de Sobol :")
        print(sobol_df)


def main():
    global OUT_DIR, SCENARIO
    names, fixed_vec, scenarios, args = parse_selection_args(
        VARIABLES, FIXED, min_vars=2, description="Analyse de sensibilité de Sobol (carbone / surchauffe)",
        extra=COMPARE_ARGS)
    configure(names, fixed_vec)
    describe_selection(SEL_NAMES, FIXED_VEC)
    check_climates(scenarios)
    check_model()
    start_executor()
    try:
        if not args.comparaison_seule:
            for scenario in scenarios:
                print(f"\n################ Climat : {scenario} ################")
                SCENARIO = scenario
                OUT_DIR = scenario_dir(OUT_SENS, scenario)     # un sous-dossier de sortie par climat
                save_configuration(os.path.join(OUT_DIR, "configuration_variables.json"), SEL_NAMES, FIXED_VEC,
                                   extra={"climat": scenario, "fichiers_meteo": CLIMATES[scenario],
                                          "N_SOBOL": N_SOBOL, "SOBOL_SEED": SOBOL_SEED})
                run_study(CLIMATES[scenario])

        if COMPARE and not args.sans_comparaison:
            compare_sobol(args.ref or COMPARE_REF or list(CLIMATES)[0],
                          args.fut or COMPARE_FUT or list(CLIMATES)[-1])
    finally:
        stop_executor()


if __name__ == "__main__":
    main()