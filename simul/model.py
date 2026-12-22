"""
Noyau commun à l'optimisation et à l'analyse de sensibilité :
configuration, simulation EnergyPlus (parallélisable), objectifs (carbone incorporé, heures de
surchauffe adaptatives), géométrie des fenêtres et cache.

Ce fichier ne se lance pas seul : il est importé par optimisation_nsga2.py et sensibilite_sobol.py.
"""

import os
import sys
import json
import shutil
import hashlib
import sqlite3
import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from eppy.modeleditor import IDF

# ==============================================================
# CONFIGURATION
# ==============================================================

IDD = "C:\\EnergyPlusV24-2-0\\Energy+.idd"
IDF_PATH = "simul/model_bureau.idf"
BASE_OUTPUT = "simul/optimisation_runs"
OUT_OPT = os.path.join(BASE_OUTPUT, "optimisation")     # sorties de optimisation_nsga2.py
OUT_SENS = os.path.join(BASE_OUTPUT, "sensibilite")     # sorties de sensibilite_sobol.py
COMPARE_DIR = os.path.join(BASE_OUTPUT, "comparaison")  # figures de comparaison des climats (écrites par les deux scripts)
RUNS_DIR = os.path.join(BASE_OUTPUT, "runs")            # dossiers temporaires des simulations

# --- Occupation du bureau ---
OCC_ONLY = True                # True : OH compté uniquement pendant les heures d'occupation
OCC_START = 8                  # début d'occupation (heure, incluse)
OCC_END = 18                   # fin d'occupation (heure, exclue)
OCC_WEEKDAYS_ONLY = True       # True : lundi à vendredi uniquement
# Le calendrier réel (jours de semaine et jours fériés du fichier météo) est lu dans les résultats
# d'EnergyPlus (table Time, colonne DayType). YEAR_START (2021-01-01 = vendredi) ne sert que de repli si
# cette information est absente ; il n'est pas toujours aligné avec le RunPeriod de l'IDF.
YEAR_START = "2021-01-01"

# --- Moyenne glissante du modèle de confort adaptatif ---
# "7days"   : moyenne des 7 jours précédents (moyennes journalières de T_ext)
# "rolling" : moyenne mobile 720 h
# "ashrae"  : moyenne mobile exponentielle (alpha = 0.9)
RM_METHOD = "7days"
RM_WINDOW_DAYS = 7

# --- Carbone incorporé des matériaux (objectif 1, en kg CO2e par m² de plancher) ---
# FACTEURS D'ÉMISSION : valeurs de DÉPART (ordres de grandeur) à REMPLACER par des valeurs sourcées
# (base ICE, INIES / EPD EN 15804, OpenLCA avec BAFU ou ecoinvent...), périmètre A1-A3.
EF_EARTH_KG = 0.01         # kg CO2e par kg de terre (extraction, malaxage, compactage)
EF_CEMENT_KG = 0.80        # kg CO2e par kg de ciment (stabilisation de la BTC)
EF_ROOF_KG = 0.15          # kg CO2e par kg de béton (dalle de toiture et débords)
EF_GLAZING_M2 = 35.0       # kg CO2e par m² de vitrage
EF_INS_KG = 3.3            # kg CO2e par kg d'isolant (polystyrène expansé)
# Facteur d'émission du mur : EF_EARTH_KG + taux de ciment x EF_CEMENT_KG

# --- Ventilation jour / nuit (plannings créés dans l'IDF) ---
# "Jour" = de VENT_DAY_START à VENT_DAY_END (heures entières, 0 <= début < fin <= 24), tous les jours
# de la semaine ; "nuit" = le reste. Ces heures sont INDÉPENDANTES des heures d'occupation : changer
# OCC_START / OCC_END ne modifie pas la fenêtre de ventilation. Il faut que la nuit dure plusieurs heures
# (par exemple 7 -> 19 donne une nuit de 12 h).
VENT_DAY_START = 8
VENT_DAY_END = 18

# --- Débords de fenêtres (objets SHADING:OVERHANG créés pour chaque fenêtre) ---
OVERHANG_SIDE_EXT = 0.30       # m, prolongement du débord de chaque côté de la fenêtre
OVERHANG_THICKNESS = 0.10      # m, épaisseur supposée du débord (béton) pour le carbone

# --- Vitrage ---
# Si le vitrage de l'IDF n'est pas un WindowMaterial:SimpleGlazingSystem, il est remplacé par un
# vitrage simple de coefficient U fixe (simple vitrage clair ~5.8 W/m².K) et de SHGC variable.
GLAZING_U_DEFAULT = 5.8

# --- Conductivité thermique déduite de la densité : lambda = LAMBDA_A * exp(LAMBDA_B * rho) ---
# lambda en W/m.K, rho en kg/m³. La conductivité n'est donc pas une variable : elle suit la densité.
LAMBDA_A = 0.0437
LAMBDA_B = 0.0016
LAMBDA_FROM_DENSITY_WALL = True    # applique la relation au matériau Mur_BTC
LAMBDA_FROM_DENSITY_ROOF = True    # applique la relation au matériau Toiture (False : conductivité de l'IDF conservée)

# --- Chaleur massique déduite de la densité : Cp = CP_A * rho + CP_B  [J/kg.K], rho en kg/m³ ---
CP_A = -0.4907
CP_B = 1995.2
CP_FROM_DENSITY_WALL = True        # applique la relation au matériau Mur_BTC
CP_FROM_DENSITY_ROOF = True        # applique la relation au matériau Toiture

# --- Isolation de la toiture (couche extérieure ajoutée à la construction contenant "Toiture") ---
INS_K = 0.04                   # W/m.K
INS_RHO = 30.0                 # kg/m³
INS_CP = 1400.0                # J/kg.K
INS_MIN_THICKNESS = 0.005      # m ; en dessous, aucune couche d'isolant n'est ajoutée

# --- Simulations ---
TIMEOUT_S = 120
PENALTY = 1e6                  # valeur attribuée aux simulations en échec
KEEP_RUNS = False              # False : supprime chaque dossier de run après lecture
KEEP_FAILED_RUNS = True        # True : conserve le dossier des simulations en échec (lire eplusout.err)
N_WORKERS = max(1, (os.cpu_count() or 2) - 1)   # 1 = exécution séquentielle

# Test rapide : une seule ville et budget minimal dans les deux scripts. False pour l'étude complète.
QUICK_TEST = False

# Variables de sortie EnergyPlus lues dans eplusout.sql (noms exacts, fréquence horaire)
VAR_OPERATIVE = "Zone Operative Temperature"
VAR_OUTDOOR = "Site Outdoor Air Drybulb Temperature"

# Variables de décision : (nom, borne min, borne max, libellé pour les figures)
# ATTENTION : les bornes de densité sont des valeurs de DÉPART.
# Adaptez-les aux matériaux réels de votre modèle (Mur_BTC et Toiture) et à la littérature.
PARAMS = [
    ("VentilationDay",   0.5,    5.0,    "Day Ventilation (ACH)"),
    ("VentilationNight", 0.0,    10.0,   "Night Ventilation (ACH)"),
    ("WallThickness",    0.2,    0.6,    "Wall Thickness (m)"),
    ("WallAbsorptance",  0.4,    0.9,    "Wall Solar Absorptance (-)"),
    ("RoofAbsorptance",  0.2,    0.9,    "Roof Solar Absorptance (-)"),
    ("WallDensity",      1700.0, 2200.0, "Wall Density (kg/m³)"),
    ("RoofDensity",      2000.0, 2400.0, "Roof Density (kg/m³)"),      # béton
    ("WindowToWallRatio", 0.10,  0.40,   "Window-to-Wall Ratio (-)"),
    ("OverhangDepth",    0.0,    1.2,    "Overhang Depth (m)"),
    ("GlazingSHGC",      0.25,   0.70,   "Glazing SHGC (-)"),
    ("CementRatio",      0.04,   0.10,   "Cement Ratio (mass fraction)"),
    ("RoofInsulation",   0.0,    0.10,   "Roof Insulation Thickness (m)"),
]
PARAM_NAMES = [p[0] for p in PARAMS]
BOUNDS = [[p[1], p[2]] for p in PARAMS]
PARAM_LABELS = [p[3] for p in PARAMS]
N_VAR = len(PARAMS)

# Valeur des variables NON sélectionnées (ni optimisées ni analysées). Par défaut : milieu de leurs bornes.
# Exemple : {"OverhangDepth": 0.0, "RoofInsulation": 0.0}  = pas de débord, pas d'isolant.
# Peut aussi être donnée par script (FIXED) ou en ligne de commande (--fix Nom=valeur).
FIXED_VALUES = {}

IDF.setiddname(IDD)

# Climats : un dictionnaire ville -> fichier météo (EPW) par scénario. Les scénarios et les villes sont
# libres, mais les deux scénarios doivent contenir les mêmes villes pour la comparaison.
CLIMATES = {
    "Présent": {
        "Dakar":       "simul/weather_files/SEN_Dakar.616410_IWEC.epw",
        "Matam":       "simul/weather_files/SEN_MT_Matam.616300_TMYx.epw",
        "Saint-Louis": "simul/weather_files/SEN_SL_Saint.Louis.AP.616000_TMYx.epw",
        "Tambacounda": "simul/weather_files/SEN_TC_Tambacounda.AP.616870_TMYx.epw",
        "Kolda":       "simul/weather_files/SEN_KD_Kolda.616980_TMYx.epw",
        "Ziguinchor":  "simul/weather_files/SEN_ZG_Ziguinchor.AP.616950_TMYx.epw",
    },
    "SSP5-8.5-2050": {
        "Dakar":       "simul/weather_files/SEN_-_DAKAR_Ensemble_rcp85_2050.epw",
        "Matam":       "simul/weather_files/SEN_MT_Matam_Ensemble_rcp85_2050.epw",
        "Saint-Louis": "simul/weather_files/SEN_SL_Saint.Louis.AP_Ensemble_rcp85_2050.epw",
        "Tambacounda": "simul/weather_files/SEN_TC_Tambacounda.AP_Ensemble_rcp85_2050.epw",
        "Kolda":       "simul/weather_files/SEN_KD_Kolda_Ensemble_rcp85_2050.epw",
        "Ziguinchor":  "simul/weather_files/SEN_ZG_Ziguinchor.AP_Ensemble_rcp85_2050.epw",
    },
}
if QUICK_TEST:
    CLIMATES = {sc: dict(list(sites.items())[:1]) for sc, sites in CLIMATES.items()}

for _d in (OUT_OPT, OUT_SENS, COMPARE_DIR, RUNS_DIR):
    os.makedirs(_d, exist_ok=True)

CACHE = {}        # clé -> (carbone, OH) ou None ; on ne stocke que les objectifs (léger)
EXECUTOR = None   # ProcessPoolExecutor, géré par start_executor() / stop_executor()


def start_executor():
    """Démarre le pool de processus (si N_WORKERS > 1). À appeler depuis le script principal."""
    global EXECUTOR
    if N_WORKERS > 1 and EXECUTOR is None:
        EXECUTOR = ProcessPoolExecutor(max_workers=N_WORKERS)


def stop_executor():
    global EXECUTOR
    if EXECUTOR is not None:
        EXECUTOR.shutdown()
        EXECUTOR = None


# ==============================================================
# CACHE
# ==============================================================

def hash_params(params, weather):
    key = str(np.round(np.asarray(params, dtype=float), 6).tolist()) + weather
    return hashlib.md5(key.encode()).hexdigest()

# ==============================================================
# LECTURE SQL
# ==============================================================

def read_sql(sql_path):
    """Retourne (T_int, T_ext, jour_ouvré) horaires sur la période de simulation (hors warm-up et design days).
    Si le modèle a plusieurs zones, T_int est la moyenne des zones à chaque heure. jour_ouvré est vrai pour
    les heures d'un jour de lundi à vendredi non férié, d'après le calendrier réel utilisé par EnergyPlus."""

    conn = sqlite3.connect(sql_path)
    try:
        env = pd.read_sql(
            "SELECT EnvironmentPeriodIndex FROM EnvironmentPeriods WHERE EnvironmentType = 3",
            conn,
        )

        query = """
        SELECT t.TimeIndex AS TimeIndex, t.DayType AS DayType, d.Name AS VariableName, r.Value AS Value
        FROM ReportData r
        JOIN ReportDataDictionary d ON r.ReportDataDictionaryIndex = d.ReportDataDictionaryIndex
        JOIN Time t ON r.TimeIndex = t.TimeIndex
        WHERE d.ReportingFrequency = 'Hourly'
          AND d.Name IN (?, ?)
          AND (t.WarmupFlag IS NULL OR t.WarmupFlag = 0)
        """
        params = [VAR_OPERATIVE, VAR_OUTDOOR]
        if len(env) > 0:
            query += " AND t.EnvironmentPeriodIndex = ?"
            params.append(int(env["EnvironmentPeriodIndex"].iloc[-1]))

        df = pd.read_sql(query, conn, params=params)
    finally:
        conn.close()

    if df.empty:
        raise ValueError("Aucune donnée horaire trouvée (vérifier les Output:Variable du modèle).")

    piv = (
        df.groupby(["TimeIndex", "VariableName"])["Value"].mean()
        .unstack("VariableName")
        .sort_index()
    )

    if VAR_OPERATIVE not in piv or VAR_OUTDOOR not in piv:
        raise ValueError("Variable de sortie manquante dans eplusout.sql.")

    piv = piv.dropna()
    if len(piv) < 8000:
        raise ValueError(f"Série trop courte ({len(piv)} h) : simulation annuelle attendue.")

    day_type = df.drop_duplicates("TimeIndex").set_index("TimeIndex")["DayType"].reindex(piv.index)
    weekday = day_type.isin(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]).values

    return piv[VAR_OPERATIVE].values, piv[VAR_OUTDOOR].values, weekday

# ==============================================================
# OBJECTIFS
# ==============================================================

def running_mean_temperature(T_ext):
    T_ext = pd.Series(T_ext)

    if RM_METHOD in ("7days", "ashrae"):
        n_days = len(T_ext) // 24
        daily = pd.Series(T_ext.iloc[: n_days * 24].values.reshape(n_days, 24).mean(axis=1))

        if RM_METHOD == "7days":
            # moyenne des jours PRÉCÉDENTS (jour courant exclu) ; 1er jour : sa propre moyenne
            rm = daily.rolling(RM_WINDOW_DAYS, min_periods=1).mean().shift(1)
            rm.iloc[0] = daily.iloc[0]
            rm = rm.values
        else:
            alpha = 0.9
            rm = np.empty(n_days)
            rm[0] = daily.iloc[0]
            for d in range(1, n_days):
                rm[d] = alpha * rm[d - 1] + (1 - alpha) * daily.iloc[d - 1]

        return pd.Series(np.repeat(rm, 24))

    return T_ext.rolling(720, min_periods=1).mean()


def occupancy_mask(n, weekday=None):
    """Masque booléen des heures d'occupation (index horaire 0 = 1er janvier à 00:00).
    `weekday` : tableau booléen des heures de jours ouvrés issu du calendrier d'EnergyPlus (voir read_sql) ;
    à défaut, calendrier calculé à partir de YEAR_START.
    Le décalage d'une heure lié à la convention 'heure de fin' d'EnergyPlus est ignoré."""
    idx = pd.date_range(start=YEAR_START, periods=n, freq="h")
    mask = (idx.hour >= OCC_START) & (idx.hour < OCC_END)
    if OCC_WEEKDAYS_ONLY:
        if weekday is not None and len(weekday) >= n:
            mask &= np.asarray(weekday)[:n]
        else:
            mask &= idx.dayofweek < 5
    return np.asarray(mask)


def compute_oh(T_int, T_ext, T_ext_limit=None, weekday=None):
    """Nombre d'heures où T_int dépasse la limite haute du modèle adaptatif (80 % d'acceptabilité)."""
    # T_ext_limit : température extérieure servant à calculer la limite de confort (par défaut T_ext).
    # Elle permet de garder la limite du climat présent pour évaluer une conception en climat futur.
    T_rm = running_mean_temperature(T_ext if T_ext_limit is None else T_ext_limit)
    n = len(T_rm)
    T_int = np.asarray(T_int)[:n]

    T_lim = 0.31 * T_rm.values + 17.8 + 3.5
    exceed = T_int > T_lim

    if OCC_ONLY:
        exceed &= occupancy_mask(n, weekday)

    return int(exceed.sum())


# ==============================================================
# GÉOMÉTRIE : TAUX D'OUVERTURE DES FENÊTRES (WWR = surface vitrée / surface du mur)
# ==============================================================
# Hypothèses : fenêtres décrites par des objets FENESTRATIONSURFACE:DETAILED (Surface_Type = Window),
# portées par des murs BUILDINGSURFACE:DETAILED. Le même WWR est appliqué à tous les murs
# qui comportent déjà des fenêtres. Chaque fenêtre est mise à l'échelle autour de son centre ;
# l'échelle est plafonnée pour que la fenêtre reste à l'intérieur du mur.

def _get_vertices(obj):
    pts, i = [], 1
    while True:
        try:
            x = getattr(obj, f"Vertex_{i}_Xcoordinate")
            y = getattr(obj, f"Vertex_{i}_Ycoordinate")
            z = getattr(obj, f"Vertex_{i}_Zcoordinate")
        except AttributeError:
            break
        if x in ("", None) or y in ("", None) or z in ("", None):
            break
        pts.append([float(x), float(y), float(z)])
        i += 1
    return np.array(pts)


def _set_vertices(obj, V):
    for i, (x, y, z) in enumerate(V, start=1):
        setattr(obj, f"Vertex_{i}_Xcoordinate", float(x))
        setattr(obj, f"Vertex_{i}_Ycoordinate", float(y))
        setattr(obj, f"Vertex_{i}_Zcoordinate", float(z))


def _newell_normal(V):
    n = np.zeros(3)
    for i in range(len(V)):
        n += np.cross(V[i], V[(i + 1) % len(V)])
    return n


def _polygon_area(V):
    return 0.5 * np.linalg.norm(_newell_normal(V))


def _max_scale(Vw, Vwin, margin=0.98):
    """Facteur d'échelle maximal pour que la fenêtre reste dans le rectangle englobant du mur."""
    n = _newell_normal(Vw)
    n = n / np.linalg.norm(n)
    u = Vw[1] - Vw[0]
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)

    def proj(P):
        d = P - Vw[0]
        return np.column_stack([d @ u, d @ v])

    W, S = proj(Vw), proj(Vwin)
    lo, hi = W.min(axis=0), W.max(axis=0)
    c = S.mean(axis=0)
    ext = S - c

    s = np.inf
    for k in range(2):
        s = min(s, (hi[k] - c[k]) / max(ext[:, k].max(), 1e-9),
                   (c[k] - lo[k]) / max(-ext[:, k].min(), 1e-9))
    return margin * s


def _window_groups(idf):
    """{nom du mur: (sommets du mur, [(objet fenêtre, sommets, multiplicateur), ...])}"""
    walls = {w.Name: w for w in idf.idfobjects["BUILDINGSURFACE:DETAILED"]}
    groups = {}
    for win in idf.idfobjects["FENESTRATIONSURFACE:DETAILED"]:
        if str(win.Surface_Type).upper() != "WINDOW":
            continue
        parent = walls.get(win.Building_Surface_Name)
        if parent is None:
            continue
        try:
            mult = float(win.Multiplier) if win.Multiplier not in ("", None) else 1.0
        except AttributeError:
            mult = 1.0
        entry = groups.setdefault(parent.Name, (_get_vertices(parent), []))
        entry[1].append((win, _get_vertices(win), mult))
    return groups


def apply_wwr(idf, wwr):
    for Vw, wins in _window_groups(idf).values():
        A_wall = _polygon_area(Vw)
        A_win = sum(_polygon_area(V) * m for _, V, m in wins)
        if A_wall <= 0 or A_win <= 0:
            continue
        s = np.sqrt(wwr * A_wall / A_win)
        for win, V, _ in wins:
            s_i = min(s, _max_scale(Vw, V))
            c = V.mean(axis=0)
            _set_vertices(win, c + s_i * (V - c))


def _multiplier(obj):
    try:
        return float(obj.Multiplier) if obj.Multiplier not in ("", None) else 1.0
    except (AttributeError, ValueError):
        return 1.0


def _material_area(idf, material_name):
    """Surface (m²) des parois dont la construction contient le matériau, fenêtres et portes déduites.
    Une paroi intérieure apparaît deux fois (une par zone) : chaque côté est compté pour moitié."""
    mat = material_name.upper()
    cons = {c.Name.upper(): c for c in idf.idfobjects["CONSTRUCTION"]}

    sub_area = {}
    for sub in idf.idfobjects["FENESTRATIONSURFACE:DETAILED"]:
        key = str(sub.Building_Surface_Name).upper()
        sub_area[key] = sub_area.get(key, 0.0) + _polygon_area(_get_vertices(sub)) * _multiplier(sub)

    total = 0.0
    for srf in idf.idfobjects["BUILDINGSURFACE:DETAILED"]:
        c = cons.get(str(srf.Construction_Name).upper())
        if c is None:
            continue
        n_layers = sum(1 for v in c.fieldvalues[2:] if str(v).upper() == mat)
        if n_layers == 0:
            continue
        area = _polygon_area(_get_vertices(srf)) - sub_area.get(str(srf.Name).upper(), 0.0)
        if str(srf.Outside_Boundary_Condition).upper() == "SURFACE":
            area *= 0.5
        total += max(area, 0.0) * n_layers
    return total


def _glazing_area(idf):
    return sum(
        _polygon_area(_get_vertices(w)) * _multiplier(w)
        for w in idf.idfobjects["FENESTRATIONSURFACE:DETAILED"]
        if str(w.Surface_Type).upper() in ("WINDOW", "GLASSDOOR")
    )


def _floor_area(idf):
    """Surface de plancher = somme des parois de type Floor (bâtiment supposé à un seul niveau)."""
    return sum(
        _polygon_area(_get_vertices(s))
        for s in idf.idfobjects["BUILDINGSURFACE:DETAILED"]
        if str(s.Surface_Type).upper() == "FLOOR"
    )


# ==============================================================
# ACCÈS AUX CHAMPS ET APPLICATION DES PARAMÈTRES À L'IDF
# ==============================================================
# Les noms de champs eppy varient légèrement selon les versions de l'IDD ("Window/Door" devient
# "WindowDoor", etc.) : les champs sont donc retrouvés par un début de nom normalisé.

def _norm(s):
    return str(s).lower().replace("_", "").replace("-", "").replace("/", "").replace(" ", "")


def _field(obj, key):
    """Nom du champ eppy : égalité exacte avec la clé normalisée, sinon début de nom, sinon inclusion."""
    k = _norm(key)
    names = [f for f in obj.fieldnames if f != "key"]
    for test in (lambda n: n == k, lambda n: n.startswith(k), lambda n: k in n):
        for f in names:
            if test(_norm(f)):
                return f
    raise KeyError(f"Champ '{key}' introuvable dans {obj.key}")


def _get_kw(obj, key):
    return getattr(obj, _field(obj, key))


def _set_kw(obj, key, value):
    setattr(obj, _field(obj, key), value)


def _fraction_limits(idf):
    if "FRACTION" not in [str(t.Name).upper() for t in idf.idfobjects["SCHEDULETYPELIMITS"]]:
        t = idf.newidfobject("SCHEDULETYPELIMITS", Name="Fraction")
        _set_kw(t, "lowerlimit", 0)
        _set_kw(t, "upperlimit", 1)
        _set_kw(t, "numerictype", "Continuous")
    return "Fraction"


def _day_night_schedule(idf, name, inside, outside, limits):
    """Planning identique tous les jours : valeur `inside` entre VENT_DAY_START et VENT_DAY_END,
    `outside` le reste du temps."""
    start, end = VENT_DAY_START, VENT_DAY_END
    if not (0 <= start < end <= 24) or end - start >= 24:
        raise ValueError(f"Fenêtre de ventilation invalide : VENT_DAY_START={start}, VENT_DAY_END={end} "
                         f"(il faut 0 <= début < fin <= 24, avec au moins une heure de nuit).")
    sch = idf.newidfobject("SCHEDULE:COMPACT", Name=name)
    _set_kw(sch, "scheduletypelimitsname", limits)
    values = ["Through: 12/31", "For: AllDays"]
    if start > 0:                      # EnergyPlus n'accepte pas "Until: 00:00"
        values += [f"Until: {start:02d}:00", outside]
    values += [f"Until: {end:02d}:00", inside]
    if end < 24:
        values += ["Until: 24:00", outside]
    # fieldnames = ['key', 'Name', 'Schedule_Type_Limits_Name', 'Field_1', ...] : les valeurs commencent à Field_1
    for fname, val in zip(sch.fieldnames[3:], values):
        setattr(sch, fname, val)


def apply_ventilation(idf, vent_day, vent_night):
    """Chaque objet ZONEVENTILATION:DESIGNFLOWRATE existant devient la ventilation de jour ; une copie
    est créée pour la nuit. Les plannings de ventilation existants sont remplacés."""
    limits = _fraction_limits(idf)
    _day_night_schedule(idf, "VENT_JOUR", inside=1, outside=0, limits=limits)
    _day_night_schedule(idf, "VENT_NUIT", inside=0, outside=1, limits=limits)

    for v in list(idf.idfobjects["ZONEVENTILATION:DESIGNFLOWRATE"]):
        _set_kw(v, "calculationmethod", "AirChanges/Hour")
        _set_kw(v, "airchanges", vent_day)
        _set_kw(v, "schedulename", "VENT_JOUR")
        if vent_night > 0.01:
            n = idf.copyidfobject(v)
            n.Name = f"{v.Name}_NUIT"
            _set_kw(n, "airchanges", vent_night)
            _set_kw(n, "schedulename", "VENT_NUIT")


def apply_overhangs(idf, depth):
    """Un débord horizontal de profondeur `depth` (m) au-dessus de chaque fenêtre.
    Les objets SHADING:OVERHANG existants sont supprimés (sinon ils s'ajouteraient aux nouveaux)."""
    for o in list(idf.idfobjects["SHADING:OVERHANG"]):
        idf.removeidfobject(o)
    if depth < 0.01:
        return
    # Avec MinimalShadowing, EnergyPlus ignore les débords : on passe à FullExterior.
    bld = idf.idfobjects["BUILDING"]
    if bld and str(_get_kw(bld[0], "solardistribution")).upper() == "MINIMALSHADOWING":
        _set_kw(bld[0], "solardistribution", "FullExterior")
    for w in idf.idfobjects["FENESTRATIONSURFACE:DETAILED"]:
        if str(w.Surface_Type).upper() != "WINDOW":
            continue
        o = idf.newidfobject("SHADING:OVERHANG", Name=f"OVH_{w.Name}")
        _set_kw(o, "windowordoor", w.Name)
        _set_kw(o, "heightabove", 0.0)
        _set_kw(o, "tilt", 90.0)
        _set_kw(o, "left", OVERHANG_SIDE_EXT)
        _set_kw(o, "right", OVERHANG_SIDE_EXT)
        _set_kw(o, "depth", depth)


def _windows(idf):
    return [w for w in idf.idfobjects["FENESTRATIONSURFACE:DETAILED"]
            if str(w.Surface_Type).upper() == "WINDOW"]


def _simple_glazing_in_use(idf):
    """Matériaux WindowMaterial:SimpleGlazingSystem utilisés par les fenêtres."""
    simple = {str(m.Name).upper(): m for m in idf.idfobjects["WINDOWMATERIAL:SIMPLEGLAZINGSYSTEM"]}
    cons = {str(c.Name).upper(): c for c in idf.idfobjects["CONSTRUCTION"]}
    used = {}
    for w in _windows(idf):
        c = cons.get(str(w.Construction_Name).upper())
        if c is None:
            continue
        for layer in c.fieldvalues[2:]:
            if str(layer).upper() in simple:
                used[str(layer).upper()] = simple[str(layer).upper()]
    return list(used.values())


def apply_shgc(idf, shgc):
    """Facteur solaire du vitrage. Si les fenêtres utilisent déjà un vitrage simple, son SHGC est modifié
    (le coefficient U est conservé). Sinon le vitrage est remplacé par un vitrage simple (U = GLAZING_U_DEFAULT)."""
    used = _simple_glazing_in_use(idf)
    if used:
        for m in used:
            _set_kw(m, "solarheatgain", shgc)
        return

    mat = idf.newidfobject("WINDOWMATERIAL:SIMPLEGLAZINGSYSTEM", Name="WIN_SIMPLE_GLZ")
    _set_kw(mat, "ufactor", GLAZING_U_DEFAULT)
    _set_kw(mat, "solarheatgain", shgc)
    idf.newidfobject("CONSTRUCTION", Name="WIN_SIMPLE", Outside_Layer="WIN_SIMPLE_GLZ")
    for w in _windows(idf):
        w.Construction_Name = "WIN_SIMPLE"


def apply_roof_insulation(idf, thickness, roof_abs):
    """Couche d'isolant ajoutée à l'EXTÉRIEUR de la dalle (la masse reste côté intérieur). Elle prend
    l'absorptance solaire de la toiture, pour que la variable RoofAbsorptance reste celle de la face extérieure."""
    if thickness < INS_MIN_THICKNESS:
        return
    idf.newidfobject(
        "MATERIAL", Name="Roof_Insulation", Roughness="MediumRough", Thickness=thickness,
        Conductivity=INS_K, Density=INS_RHO, Specific_Heat=INS_CP,
        Thermal_Absorptance=0.9, Solar_Absorptance=roof_abs, Visible_Absorptance=roof_abs,
    )
    for c in idf.idfobjects["CONSTRUCTION"]:
        layers = [str(v) for v in c.fieldvalues[2:] if str(v).strip() != ""]
        upper = [l.upper() for l in layers]
        if "TOITURE" not in upper:
            continue
        layers.insert(upper.index("TOITURE"), "Roof_Insulation")
        names = c.fieldnames[2:]
        if len(layers) > len(names):
            raise ValueError(f"Construction {c.Name} : trop de couches pour ajouter l'isolant.")
        for fname, layer in zip(names, layers):
            setattr(c, fname, layer)


def conductivity_from_density(rho):
    """lambda = 0.0437 * exp(0.0016 * rho)  [W/m.K], rho en kg/m³."""
    return float(LAMBDA_A * np.exp(LAMBDA_B * rho))


def specific_heat_from_density(rho):
    """Cp = -0.4907 * rho + 1995.2  [J/kg.K], rho en kg/m³."""
    return float(CP_A * rho + CP_B)


def apply_parameters(idf, params):
    """Applique les 12 variables de décision à l'IDF. Retourne le dictionnaire {nom: valeur}."""
    p = np.clip(np.asarray(params, dtype=float), [b[0] for b in BOUNDS], [b[1] for b in BOUNDS])
    P = {name: float(v) for name, v in zip(PARAM_NAMES, p)}

    apply_ventilation(idf, P["VentilationDay"], P["VentilationNight"])

    wall = idf.getobject("MATERIAL", "Mur_BTC")
    wall.Thickness = P["WallThickness"]
    wall.Density = P["WallDensity"]
    wall.Solar_Absorptance = P["WallAbsorptance"]
    if LAMBDA_FROM_DENSITY_WALL:
        P["WallConductivity"] = conductivity_from_density(P["WallDensity"])
        wall.Conductivity = P["WallConductivity"]
    if CP_FROM_DENSITY_WALL:
        P["WallSpecificHeat"] = specific_heat_from_density(P["WallDensity"])
        wall.Specific_Heat = P["WallSpecificHeat"]

    roof = idf.getobject("MATERIAL", "Toiture")
    roof.Density = P["RoofDensity"]
    roof.Solar_Absorptance = P["RoofAbsorptance"]
    if LAMBDA_FROM_DENSITY_ROOF:
        P["RoofConductivity"] = conductivity_from_density(P["RoofDensity"])
        roof.Conductivity = P["RoofConductivity"]
    if CP_FROM_DENSITY_ROOF:
        P["RoofSpecificHeat"] = specific_heat_from_density(P["RoofDensity"])
        roof.Specific_Heat = P["RoofSpecificHeat"]

    apply_wwr(idf, P["WindowToWallRatio"])        # d'abord : les débords suivent la taille des fenêtres
    apply_overhangs(idf, P["OverhangDepth"])
    apply_shgc(idf, P["GlazingSHGC"])
    apply_roof_insulation(idf, P["RoofInsulation"], P["RoofAbsorptance"])
    return P


def _window_width(V):
    """Largeur horizontale d'une fenêtre (m), mesurée dans le plan de la fenêtre."""
    n = _newell_normal(V)
    n = n / np.linalg.norm(n)
    u = np.cross([0.0, 0.0, 1.0], n)
    if np.linalg.norm(u) < 1e-9:      # fenêtre horizontale
        return 0.0
    u = u / np.linalg.norm(u)
    return float(np.ptp(V @ u))


def _overhang_area(idf):
    """Surface totale des débords (m²) : (largeur de fenêtre + prolongements) x profondeur."""
    wins = {str(w.Name).upper(): w for w in idf.idfobjects["FENESTRATIONSURFACE:DETAILED"]}
    total = 0.0
    for o in idf.idfobjects["SHADING:OVERHANG"]:
        w = wins.get(str(_get_kw(o, "windowordoor")).upper())
        if w is None:
            continue
        width = _window_width(_get_vertices(w))
        total += (width + float(_get_kw(o, "left")) + float(_get_kw(o, "right"))) * float(_get_kw(o, "depth"))
    return total


def carbon_breakdown(idf, cement_ratio):
    """Carbone incorporé (kg CO2e) par composant et par m² de plancher, d'après l'état courant de l'IDF
    (épaisseurs, densités, surfaces vitrées, débords et isolant déjà mis à jour).
    Le taux de ciment n'est pas dans l'IDF : il est passé en argument."""
    wall = idf.getobject("MATERIAL", "Mur_BTC")
    roof = idf.getobject("MATERIAL", "Toiture")
    ins = idf.getobject("MATERIAL", "Roof_Insulation")

    A_wall = _material_area(idf, "Mur_BTC")
    A_roof = _material_area(idf, "Toiture")
    A_glass = _glazing_area(idf)
    A_floor = _floor_area(idf)
    A_ovh = _overhang_area(idf)
    if A_floor <= 0:
        raise ValueError("Surface de plancher nulle (aucune paroi de type Floor).")

    ef_wall = EF_EARTH_KG + cement_ratio * EF_CEMENT_KG
    kg_wall = A_wall * float(wall.Thickness) * float(wall.Density) * ef_wall
    kg_roof = A_roof * float(roof.Thickness) * float(roof.Density) * EF_ROOF_KG
    kg_glass = A_glass * EF_GLAZING_M2
    kg_ovh = A_ovh * OVERHANG_THICKNESS * float(roof.Density) * EF_ROOF_KG
    kg_ins = 0.0
    if ins is not None:
        kg_ins = _material_area(idf, "Roof_Insulation") * float(ins.Thickness) * float(ins.Density) * EF_INS_KG

    return {
        "A_wall": A_wall, "A_roof": A_roof, "A_glass": A_glass, "A_floor": A_floor, "A_overhang": A_ovh,
        "kg_wall": kg_wall, "kg_roof": kg_roof, "kg_glass": kg_glass,
        "kg_overhang": kg_ovh, "kg_insulation": kg_ins,
        "total_per_m2": (kg_wall + kg_roof + kg_glass + kg_ovh + kg_ins) / A_floor,
    }


def compute_embodied_carbon(idf, cement_ratio):
    return float(carbon_breakdown(idf, cement_ratio)["total_per_m2"])


def check_model():
    """Vérifie l'IDF avant de lancer l'étude : objets nécessaires, bilan carbone de base, WWR atteignables,
    et essai d'application des 12 variables (valeurs médianes) sur une copie pour détecter tôt toute
    incompatibilité de champs ou d'objets."""
    idf = IDF(IDF_PATH)
    problems = []

    if not idf.idfobjects["ZONEVENTILATION:DESIGNFLOWRATE"]:
        problems.append("aucun objet ZONEVENTILATION:DESIGNFLOWRATE")
    for mat in ("Mur_BTC", "Toiture"):
        if idf.getobject("MATERIAL", mat) is None:
            problems.append(f"matériau {mat} introuvable")

    groups = _window_groups(idf)
    if not groups:
        problems.append("aucune fenêtre FENESTRATIONSURFACE:DETAILED (Surface_Type = Window) rattachée "
                        "à un BUILDINGSURFACE:DETAILED")

    if problems:
        raise RuntimeError("Modèle incompatible avec le script : " + " ; ".join(problems))

    mid = [(b[0] + b[1]) / 2 for b in BOUNDS]
    P_mid = dict(zip(PARAM_NAMES, mid))

    cb = carbon_breakdown(idf, P_mid["CementRatio"])
    if cb["A_wall"] <= 0 or cb["A_roof"] <= 0:
        raise RuntimeError("Aucune paroi n'utilise Mur_BTC ou Toiture : vérifier les constructions de l'IDF.")
    print("Bilan carbone de l'IDF d'origine, taux de ciment médian (kg CO2e) :")
    print(f"  Mur_BTC : {cb['A_wall']:.1f} m² -> {cb['kg_wall']:.0f} | Toiture : {cb['A_roof']:.1f} m² -> "
          f"{cb['kg_roof']:.0f} | Vitrage : {cb['A_glass']:.1f} m² -> {cb['kg_glass']:.0f}")
    print(f"  Plancher : {cb['A_floor']:.1f} m² -> {cb['total_per_m2']:.1f} kg CO2e/m²")

    # --- Éléments de l'IDF d'origine qui seront remplacés ou modifiés ---
    n_ovh = len(idf.idfobjects["SHADING:OVERHANG"])
    if n_ovh:
        print(f"[ATTENTION] {n_ovh} objet(s) SHADING:OVERHANG existant(s) seront SUPPRIMÉS et remplacés "
              f"par des débords de profondeur variable.")
    bld = idf.idfobjects["BUILDING"]
    if bld and str(_get_kw(bld[0], "solardistribution")).upper() == "MINIMALSHADOWING":
        print("[ATTENTION] Solar Distribution = MinimalShadowing : elle sera changée en FullExterior, "
              "sinon EnergyPlus ignore les débords.")
    n_vent = len(idf.idfobjects["ZONEVENTILATION:DESIGNFLOWRATE"])
    night_h = 24 - (VENT_DAY_END - VENT_DAY_START)
    print(f"[INFO] {n_vent} objet(s) de ventilation : leurs plannings seront remplacés par un planning jour "
          f"({VENT_DAY_START} h - {VENT_DAY_END} h) ; une copie nocturne ({night_h} h par jour) est créée pour chacun.")
    if night_h < 4 or VENT_DAY_END - VENT_DAY_START < 4:
        print(f"[ATTENTION] Fenêtre de ventilation très déséquilibrée (jour : {VENT_DAY_END - VENT_DAY_START} h, "
              f"nuit : {night_h} h) : l'effet de la ventilation de nuit ou de jour sera quasi nul. "
              f"Réglez VENT_DAY_START et VENT_DAY_END dans commun.py.")
    if _simple_glazing_in_use(idf):
        print("[INFO] Vitrage simple détecté : seul son SHGC varie, son coefficient U est conservé.")
    else:
        print(f"[ATTENTION] Vitrage non 'simple' : il sera REMPLACÉ par un vitrage simple de U = "
              f"{GLAZING_U_DEFAULT} W/m².K et de SHGC variable. Adaptez GLAZING_U_DEFAULT si besoin.")

    # --- Essai d'application des variables sur une copie fraîche ---
    test = IDF(IDF_PATH)
    try:
        P = apply_parameters(test, mid)
        cb_mid = carbon_breakdown(test, P["CementRatio"])
    except Exception as e:
        raise RuntimeError(f"Impossible d'appliquer les variables à l'IDF : {e}")
    print(f"Essai avec les valeurs médianes des bornes : {cb_mid['total_per_m2']:.1f} kg CO2e/m² "
          f"(mur {cb_mid['kg_wall']:.0f}, toiture {cb_mid['kg_roof']:.0f}, vitrage {cb_mid['kg_glass']:.0f}, "
          f"débords {cb_mid['kg_overhang']:.0f}, isolant {cb_mid['kg_insulation']:.0f})")

    for label, name, flag in (("du mur", "WallDensity", LAMBDA_FROM_DENSITY_WALL),
                              ("de la toiture", "RoofDensity", LAMBDA_FROM_DENSITY_ROOF)):
        if flag:
            lo, hi = BOUNDS[PARAM_NAMES.index(name)]
            print(f"Conductivité {label} déduite de la densité : {conductivity_from_density(lo):.2f} W/m.K "
                  f"({lo:.0f} kg/m³) -> {conductivity_from_density(hi):.2f} W/m.K ({hi:.0f} kg/m³)")

    for label, name, flag in (("du mur", "WallDensity", CP_FROM_DENSITY_WALL),
                              ("de la toiture", "RoofDensity", CP_FROM_DENSITY_ROOF)):
        if flag:
            lo, hi = BOUNDS[PARAM_NAMES.index(name)]
            print(f"Chaleur massique {label} déduite de la densité : {specific_heat_from_density(lo):.0f} J/kg.K "
                  f"({lo:.0f} kg/m³) -> {specific_heat_from_density(hi):.0f} J/kg.K ({hi:.0f} kg/m³)")
    print("WWR par mur (de base -> maximum atteignable sans sortir du mur) :")
    wwr_max_all = []
    for name, (Vw, wins) in groups.items():
        A_wall = _polygon_area(Vw)
        A_win = sum(_polygon_area(V) * m for _, V, m in wins)
        s_cap = min(_max_scale(Vw, V) for _, V, _ in wins)
        base, mx = A_win / A_wall, A_win * s_cap ** 2 / A_wall
        wwr_max_all.append(mx)
        print(f"  {name}: {base:.2f} -> {mx:.2f}")

    hi = BOUNDS[PARAM_NAMES.index("WindowToWallRatio")][1]
    if hi > min(wwr_max_all):
        print(f"[ATTENTION] Borne haute du WWR ({hi}) supérieure au maximum atteignable sur certains murs "
              f"({min(wwr_max_all):.2f}) : les fenêtres y seront plafonnées.")


# ==============================================================
# SIMULATION (exécutable dans un processus séparé)
# ==============================================================

def _energyplus_errors(run_dir, n=4):
    """Premières lignes Severe / Fatal du fichier eplusout.err d'une simulation."""
    err = os.path.join(run_dir, "eplusout.err")
    if not os.path.exists(err):
        log = os.path.join(run_dir, "energyplus.log")
        if os.path.exists(log):
            with open(log, encoding="utf-8", errors="replace") as f:
                tail = [l.strip() for l in f if l.strip()][-3:]
            if tail:
                return "eplusout.err absent ; sortie d'EnergyPlus : " + " / ".join(tail)
        return "eplusout.err absent (la commande 'energyplus' est-elle dans le PATH ?)"
    with open(err, encoding="utf-8", errors="replace") as f:
        lines = [l.strip() for l in f if "** Severe" in l or "**  Fatal" in l]
    return " / ".join(lines[:n]) if lines else "aucune ligne Severe/Fatal dans eplusout.err"


def _simulate(weather, params, series=False):
    """Lance EnergyPlus pour un jeu de paramètres. Retourne (carbone, OH), ou un TEXTE décrivant l'échec.
    Fonction de niveau module : nécessaire pour le multiprocessing sous Windows."""

    key = hash_params(params, weather)
    run_dir = os.path.join(RUNS_DIR, key)

    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir)

    failed = True
    try:
        idf = IDF(IDF_PATH, weather)

        P = apply_parameters(idf, params)

        co2 = compute_embodied_carbon(idf, P["CementRatio"])   # kg CO2e / m² de plancher

        if len(idf.idfobjects["OUTPUT:SQLITE"]) == 0:
            idf.newidfobject("OUTPUT:SQLITE", Option_Type="SimpleAndTabular")

        idf_path = os.path.join(run_dir, "in.idf")
        idf.saveas(idf_path)

        with open(os.path.join(run_dir, "energyplus.log"), "w", encoding="utf-8") as log:
            proc = subprocess.run(
                ["energyplus", "-w", weather, "-d", run_dir, idf_path],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=TIMEOUT_S,
            )

        sql_path = os.path.join(run_dir, "eplusout.sql")
        if proc.returncode != 0 or not os.path.exists(sql_path):
            return (f"EnergyPlus a échoué (code {proc.returncode}) : {_energyplus_errors(run_dir)}"
                    f" | dossier : {run_dir}")

        T_int, T_ext, weekday = read_sql(sql_path)
        result = (co2, T_int, T_ext, weekday) if series else (co2, compute_oh(T_int, T_ext, weekday=weekday))
        failed = False
        return result

    except Exception as e:
        return f"{type(e).__name__} : {e} | dossier : {run_dir}"

    finally:
        if not KEEP_RUNS and os.path.exists(run_dir) and not (failed and KEEP_FAILED_RUNS):
            shutil.rmtree(run_dir, ignore_errors=True)


def simulate_objectives(weather, params):
    """(carbone, OH) ou texte d'erreur. Fonction de niveau module (multiprocessing sous Windows)."""
    return _simulate(weather, params, False)


def simulate_series(weather, params):
    """(carbone, T_int horaire, T_ext horaire, jours ouvrés) ou texte d'erreur."""
    return _simulate(weather, params, True)


def epw_dry_bulb(path):
    """Température sèche horaire (°C) d'un fichier EPW."""
    return pd.read_csv(path, skiprows=8, header=None, encoding="latin-1")[6].astype(float).values


def epw_stats(path):
    """Statistiques annuelles d'un fichier EPW : température, jours chauds, rayonnement, empreinte du fichier."""
    with open(path, encoding="latin-1") as f:
        header = [next(f).strip() for _ in range(8)]
    df = pd.read_csv(path, skiprows=8, header=None, encoding="latin-1")
    T = df[6].astype(float)
    T = T[T < 90]                                   # 99.9 = donnée manquante
    G = df[13].astype(float)
    G = G[G < 9990]
    monthly = df.assign(T=df[6].astype(float)).query("T < 90").groupby(1)["T"].mean()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {
        "Lieu": ", ".join(x.strip() for x in header[0].split(",")[1:4]),
        "T_mean": round(float(T.mean()), 2), "T_max": round(float(T.max()), 1),
        "T_hottest_month": round(float(monthly.max()), 2),
        "Hours_above_35C": int((T > 35).sum()), "GHI_kWh_m2": round(float(G.sum() / 1000), 0),
        "hash": h.hexdigest(),
    }


def epw_monthly(path):
    """Moyennes mensuelles (sur toutes les heures) d'un fichier EPW : température sèche (°C), éclairement normal
    direct (W/m²), humidité relative (%) et vitesse du vent (m/s). Index : mois 1 à 12 ; valeurs manquantes
    (codes 99.9, 9999 et 999 de l'EPW) ignorées."""
    df = pd.read_csv(path, skiprows=8, header=None, encoding="latin-1")
    cols = {"T": (6, 90), "DNI": (14, 9990), "RH": (8, 990), "Wind": (21, 990)}   # (colonne EPW, seuil "manquant")
    out = {}
    for name, (col, limit) in cols.items():
        v = df[col].astype(float)
        v = v.where(v < limit)                        # codes "manquant" -> NaN
        out[name] = v.groupby(df[1]).mean()
    res = pd.DataFrame(out).reindex(range(1, 13))
    res.index.name = "Month"
    return res


def check_climates(scenarios):
    """Contrôle rapide des fichiers météo quand au moins deux climats sont traités : signale les fichiers
    identiques ou un écart de température moyenne anormalement faible entre le premier et le dernier climat."""
    if len(scenarios) < 2:
        return
    ref, fut = scenarios[0], scenarios[-1]
    print(f"Contrôle des fichiers météo : {ref} -> {fut}")
    for city in CLIMATES[ref]:
        if city not in CLIMATES[fut]:
            continue
        try:
            a, b = epw_stats(CLIMATES[ref][city]), epw_stats(CLIMATES[fut][city])
        except Exception as e:
            print(f"  [ATTENTION] {city} : lecture impossible ({e})")
            continue
        d = b["T_mean"] - a["T_mean"]
        flag = ""
        if a["hash"] == b["hash"]:
            flag = "   [ALERTE] fichiers STRICTEMENT IDENTIQUES"
        elif abs(d) < 0.3:
            flag = "   [ATTENTION] écart très faible pour un scénario futur"
        elif d < 0:
            flag = "   [ATTENTION] le futur est plus froid que le présent"
        print(f"  {city:12s} T moy {a['T_mean']:.2f} -> {b['T_mean']:.2f} °C ({d:+.2f}) ; "
              f"heures > 35 °C {a['Hours_above_35C']} -> {b['Hours_above_35C']}{flag}")


def evaluate_series_many(weather, X):
    """Simule un tableau de jeux de paramètres (pas de cache) et renvoie la liste des résultats de
    simulate_series (tuple ou texte d'erreur), en parallèle si le pool est démarré."""
    X = np.atleast_2d(X)
    if EXECUTOR is not None and len(X) > 1:
        results = list(EXECUTOR.map(simulate_series, [weather] * len(X), list(X)))
    else:
        results = [simulate_series(weather, x) for x in X]
    errors = [r for r in results if isinstance(r, str)]
    if errors:
        print(f"  {len(errors)} simulation(s) en échec sur {len(results)} ; exemple : {errors[0]}")
    return results


def evaluate_many(weather, X):
    """Évalue un tableau de jeux de paramètres (cache + déduplication + parallélisation).
    Retourne un tableau (n, 2) [carbone, OH] ; les échecs valent PENALTY."""

    X = np.atleast_2d(X)
    keys = [hash_params(x, weather) for x in X]

    todo = {}
    for k, x in zip(keys, X):
        if k not in CACHE and k not in todo:
            todo[k] = x

    if todo:
        args = list(todo.values())
        if EXECUTOR is not None and len(args) > 1:
            results = list(EXECUTOR.map(simulate_objectives, [weather] * len(args), args))
        else:
            results = [simulate_objectives(weather, a) for a in args]

        for k, r in zip(todo, results):
            CACHE[k] = None if isinstance(r, str) else r

        errors = [r for r in results if isinstance(r, str)]
        if errors:
            print(f"  {len(errors)} simulation(s) en échec sur {len(results)}")
            seen = {}
            for msg in errors:                       # un exemple par cause distincte
                seen.setdefault(msg.split(" | dossier")[0], msg)
            for msg in list(seen.values())[:3]:
                print("   ->", msg)

    return np.array(
        [CACHE[k] if CACHE[k] is not None else (PENALTY, PENALTY) for k in keys],
        dtype=float,
    )

# ==============================================================
# OUTILS
# ==============================================================

def valid_mask(F):
    """Exclut NaN et solutions pénalisées."""
    F = np.atleast_2d(F)
    return ~np.isnan(F).any(axis=1) & (F < PENALTY).all(axis=1)


# ==============================================================
# SÉLECTION DES VARIABLES (optimisation et sensibilité)
# ==============================================================
# Les variables non retenues sont FIGÉES (valeur fixe) : le modèle EnergyPlus utilise toujours les
# 12 variables, mais seules les variables sélectionnées sont explorées.

def print_variables():
    print("Variables disponibles (nom, bornes, libellé) :")
    for name, lo, hi, label in PARAMS:
        print(f"  {name:18s} [{lo:g} ; {hi:g}]   {label}")
    print("Climats disponibles : " + ", ".join(CLIMATES))


def resolve_variables(selected=None, min_vars=1):
    """Noms des variables retenues, dans l'ordre de PARAMS. None = toutes."""
    wanted = list(PARAM_NAMES) if selected is None else list(selected)
    unknown = [n for n in wanted if n not in PARAM_NAMES]
    if unknown:
        raise ValueError(f"Variable(s) inconnue(s) : {unknown}. Variables valides : {PARAM_NAMES}")
    names = [n for n in PARAM_NAMES if n in wanted]
    if len(names) < min_vars:
        raise ValueError(f"Il faut au moins {min_vars} variable(s) ; sélection reçue : {names}")
    return names


def fixed_vector(fix=None):
    """Valeurs des 12 variables quand elles ne sont pas variées : `fix`, sinon FIXED_VALUES,
    sinon milieu des bornes."""
    fix = {**FIXED_VALUES, **(fix or {})}
    unknown = [n for n in fix if n not in PARAM_NAMES]
    if unknown:
        raise ValueError(f"Variable(s) inconnue(s) dans les valeurs fixes : {unknown}")
    values = []
    for name, lo, hi, _ in PARAMS:
        v = float(fix.get(name, (lo + hi) / 2))
        if not lo <= v <= hi:
            print(f"[ATTENTION] Valeur fixe de {name} ({v:g}) hors bornes [{lo:g} ; {hi:g}] : elle sera bornée.")
        values.append(v)
    return np.array(values)


def selection_bounds(names):
    return [BOUNDS[PARAM_NAMES.index(n)] for n in names]


def selection_labels(names):
    return [PARAM_LABELS[PARAM_NAMES.index(n)] for n in names]


def expand(X_sel, names, fixed):
    """Complète des jeux de paramètres partiels (variables retenues) en jeux complets (toutes les variables)."""
    X_sel = np.atleast_2d(X_sel)
    full = np.tile(np.asarray(fixed, dtype=float), (len(X_sel), 1))
    full[:, [PARAM_NAMES.index(n) for n in names]] = X_sel
    return full


def describe_selection(names, fixed):
    print(f"Variables variées ({len(names)}) : {', '.join(names)}")
    others = [n for n in PARAM_NAMES if n not in names]
    if others:
        print("Variables figées : " + ", ".join(f"{n} = {fixed[PARAM_NAMES.index(n)]:g}" for n in others))
    else:
        print("Variables figées : aucune")


def save_configuration(path, names, fixed, extra=None):
    """Enregistre la sélection (variables variées et bornes, variables figées et valeurs) pour la traçabilité."""
    data = {
        "variables_variees": {n: {"min": b[0], "max": b[1]} for n, b in zip(names, selection_bounds(names))},
        "variables_figees": {n: float(fixed[PARAM_NAMES.index(n)]) for n in PARAM_NAMES if n not in names},
    }
    data.update(extra or {})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def parse_selection_args(default_selected, default_fix=None, min_vars=1, description="", extra=None):
    """Sélection par défaut = celle du script ; la ligne de commande peut la remplacer :
         --variables Nom1 Nom2 ...      variables à faire varier
         --fix Nom=valeur ...           valeur des variables figées
         --climats Nom1 Nom2 ...        climats à traiter (par défaut : tous ceux de CLIMATES)
         --list                         affiche les variables et les climats disponibles puis quitte
    Retourne (noms des variables variées, vecteur des valeurs de toutes les variables, climats, args)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--variables", nargs="+", metavar="NOM", help="variables à faire varier")
    parser.add_argument("--fix", nargs="+", metavar="NOM=VALEUR", help="valeur des variables figées")
    parser.add_argument("--climats", nargs="+", metavar="NOM", help="climats à traiter (par défaut : tous)")
    parser.add_argument("--list", action="store_true", help="liste les variables disponibles puis quitte")
    for flags, kwargs in (extra or []):             # options propres à chaque script
        parser.add_argument(*flags, **kwargs)
    args, _ = parser.parse_known_args()   # tolère les arguments inconnus (IDE, notebooks)

    if args.list:
        print_variables()
        sys.exit(0)

    fix = dict(default_fix or {})
    for item in args.fix or []:
        if "=" not in item:
            raise ValueError(f"--fix attend Nom=valeur, reçu : {item}")
        k, v = item.split("=", 1)
        fix[k.strip()] = float(v)

    names = resolve_variables(args.variables if args.variables else default_selected, min_vars)
    return names, fixed_vector(fix), resolve_scenarios(args.climats), args


# ==============================================================
# CLIMATS (scénarios météo)
# ==============================================================

def scenario_slug(name):
    """Nom de dossier ASCII sans espace pour un scénario (par exemple « RCP8.5-2050 » -> rcp8_5_2050)."""
    import re
    import unicodedata
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", ascii_name.lower()).strip("_")


def scenario_dir(base, scenario):
    """Sous-dossier d'un scénario dans `base` (créé si nécessaire)."""
    path = os.path.join(base, scenario_slug(scenario))
    os.makedirs(path, exist_ok=True)
    return path


def resolve_scenarios(selected=None):
    """Noms des scénarios retenus (dans l'ordre de CLIMATES). None = tous."""
    wanted = list(CLIMATES) if selected is None else list(selected)
    unknown = [n for n in wanted if n not in CLIMATES]
    if unknown:
        raise ValueError(f"Climat(s) inconnu(s) : {unknown}. Climats valides : {list(CLIMATES)}")
    return [n for n in CLIMATES if n in wanted]