# Prétraitement d'Élargissement Minimal des Bornes Hydroélectriques ($V_{\min}/V_{\max}$) par Optimisation Linéaire

## 1. Contexte et Problématique

Dans le cadre des simulations de Unit Commitment (UC) européen long terme (`my_little_europe_lt_uc.py`), l'activation des contraintes de stocks hydrauliques cibles (issues de `data/ERAA_2023-2/hydro/PECD-hydro-weekly-reservoir-min-max-levels.csv`) conduisait systématiquement le solveur d'optimisation (HiGHS) à un statut d'**infaisabilité stricte** (`infeasible`).

### Causes Racines Identifiées :

1. **Incompatibilité physique au démarrage ($SoC_{\text{init}}$) :**
   - Par défaut, les réservoirs sont initialisés à $80\%$ de leur capacité ($SoC_{\text{init}} = 0.80 \times S^{\max}$).
   - Or, en semaine 1, les données cibles imposent une borne supérieure plus basse : $V_{\max} = 79.0\%$ pour la France et $V_{\max} = 72.5\%$ pour la péninsule Ibérique.
   - Comme la contrainte s'applique dès l'heure 0 ($t=0$), le réservoir ne peut physiquement pas évacuer $1\%$ à $7.5\%$ de sa capacité énergétique en une seule heure (la puissance maximale de turbinage horaire représente moins de $0.09\%$ de la capacité pour la France).

2. **Anomalie d'échelle sur les données de Scandinavie et quinzaines en début d'été :**
   - Dans le fichier ERAA, les profils de Scandinavie oscillent entre $0.25$ et $4.79$ (échelle sur $\approx 5$ au lieu d'un per-unit $[0, 1]$ standard).
   - Lors de la normalisation par $5.0$, si l'ensemble du vecteur horaire était divisé, la valeur de repli non-contrainte par défaut ($V_{\max} = 1.0$ sur les 167 heures intermédiaires de chaque semaine) était ramenée à $0.20$ ($20\%$).
   - Toutes les heures de la simulation devenaient alors des heures cibles imposant $SoC \le 20\%$. Comme le réservoir scandinave démarre à $80\%$ de sa capacité ($109\,136\text{ GWh}$), cela forçait le modèle à turbiner à puissance maximale ($44\,482\text{ MW}$) en continu pour tenter de descendre à $20\%$.
   - En début d'été (faible demande, forte production solaire et apports hydrauliques importants), les capacités de consommation locale et d'exportation vers le reste de l'Europe étaient saturées, rendant le problème de flot de puissance européen strictement infaisable.
   - **Correction :** La normalisation d'échelle ne s'applique désormais qu'aux instants cibles effectifs (où les données brutes s'écartent du couloir non contraint $[0, 1]$). Les heures intermédiaires restent libres à $[0.0, 1.0]$, garantissant la faisabilité du dispatch sur les quinzaines estivales.

3. **Infaisabilité inter-périodes :**
   - La vitesse de variation du volume d'eau entre deux périodes est physiquement bornée par les apports naturels entrants $I_w$ (remplissage maximal sans production) et la capacité maximale de turbinage $P_{\text{nom}} \times 168\text{ h}$ (vidange maximale à pleine puissance).
   - Si les cibles imposent des pentes plus raides que ces limites physiques, le problème devient mathématiquement sans solution.

---

## 2. Principe de la Solution : Micro-LP de Relaxation Minimale

Pour résoudre ces infaisabilités tout en restant le plus fidèle possible aux profils de gestion saisonnière ERAA, un **prétraitement par optimisation linéaire auxiliaire (micro-LP)** a été développé.

Avant l'optimisation UC globale, un petit problème linéaire est résolu de manière indépendante pour chaque réservoir hydraulique sur l'horizon de simulation.

### Formulation Mathématique du Micro-LP :

Pour un réservoir $u$, sur un horizon de $N$ snapshots ($t = 0, \dots, N-1$) avec $\mathcal{T}_{\text{target}}$ l'ensemble des instants contraints par les données hebdomadaires :

#### Variables de décision :
- $S_t \in [0, S^{\max}]$ : niveau de stock à l'heure $t$ (MWh)
- $p_t \in [0, P_{\text{nom}}]$ : puissance turbinée à l'heure $t$ (MW)
- $\text{spill}_t \in [0, I_t]$ : déversement éventuel (limité aux apports entrants naturels)
- $\delta^{\min}_k \ge 0$ : abaissement de la borne inférieure pour le $k$-ième instant cible
- $\delta^{\max}_k \ge 0$ : élévation de la borne supérieure pour le $k$-ième instant cible

#### Fonction Objectif :
$$\min \sum_{k \in \mathcal{T}_{\text{target}}} \left( \delta^{\min}_k + \delta^{\max}_k \right) + 10^{-5} \sum_{t=0}^{N-1} \text{spill}_t$$

- La norme $L_1$ garantit d'élargir les bornes **juste ce qu'il faut** pour qu'au moins une trajectoire physiquement réalisable existe.
- Si le couloir d'origine est déjà réalisable, $\delta^{\min}_k = \delta^{\max}_k = 0$, et les bornes cibles restent strictement intactes.
- La pénalité infinitésimale sur le déversement empêche de vider inutilement de l'eau.

#### Contraintes Physiques :
1. **Équilibre massique hydraulique horaire :**
   $$S_0 + \frac{1}{\eta} p_0 + \text{spill}_0 = SoC_{\text{init}} + I_0$$
   $$S_t - S_{t-1} + \frac{1}{\eta} p_t + \text{spill}_t = I_t \quad \forall t \in \{1, \dots, N-1\}$$
2. **Encadrement assoupli aux instants cibles :**
   $$S_{t_k} \ge V^{\min}_{t_k} - \delta^{\min}_k \iff -S_{t_k} - \delta^{\min}_k \le -V^{\min}_{t_k}$$
   $$S_{t_k} \le V^{\max}_{t_k} + \delta^{\max}_k \iff S_{t_k} - \delta^{\max}_k \le V^{\max}_{t_k}$$
3. **Bornes de relaxation :**
   $$0 \le \delta^{\min}_k \le V^{\min}_{t_k}, \quad 0 \le \delta^{\max}_k \le S^{\max} - V^{\max}_{t_k}$$

#### Sortie et Bande Passante Minimale :
Les nouvelles bornes relâchées sont calculées par :
$$\widetilde{V}^{\min}_{t_k} = \max\left(0, V^{\min}_{t_k} - \delta^{\min*}_k\right)$$
$$\widetilde{V}^{\max}_{t_k} = \min\left(S^{\max}, V^{\max}_{t_k} + \delta^{\max*}_k\right)$$

Pour garantir que le solveur UC principal conserve de la souplesse pour arbitrer la production au meilleur coût économique, une **bande passante minimale** ($\Delta_{\min} = 5\% \times S^{\max}$) est systématiquement maintenue entre $\widetilde{V}^{\min}$ et $\widetilde{V}^{\max}$.

---

## 3. Architecture Logicielle et Fichiers Modifiés

```
ElectricSystemPlanning/
├── Makefile                                    # [CRÉÉ] Cibles d'automatisation (test-hydro, run-europe, test)
├── src/
│   ├── common/
│   │   └── long_term_uc_io.py                  # [MODIFIÉ] get_preprocessed_hydro_levels_file
│   └── include/
│       ├── hydro_bounds_preprocessor.py        # [MODIFIÉ] Module de relaxation LP, formatage DF et export CSV
│       └── dataset_builder.py                  # [MODIFIÉ] Mémorisation bornes pré-traitées et méthode d'export
├── my_little_europe_lt_uc.py                   # [MODIFIÉ] Export automatique dans save_data_and_fig_results
├── tests/
│   └── long_term_uc/
│       └── test_hydro_bounds_slack.py          # [MODIFIÉ] 6 tests unitaires (dont format DataFrame et export CSV)
└── doc/
    └── long_term_uc/
        └── hydro_bounds_preprocessing.md       # [MODIFIÉ] Présente documentation
```

### Détail des composants :
- **`src/include/hydro_bounds_preprocessor.py` :**
  - `relax_single_hydro_reservoir_bounds_lp` : Résolution du micro-LP pour une unité hydroélectrique avec SciPy (`method='highs'`) et matrices creuses CSR.
  - `preprocess_all_hydro_soc_bounds` : Itérateur sur l'ensemble des réservoirs du réseau PyPSA, extrayant automatiquement les puissances, stocks initiaux et séries temporelles d'apports.
  - `build_preprocessed_hydro_bounds_df` : Extraction des bornes hebdomadaires pré-traitées sous forme de DataFrame `zone;week;min_value;max_value` pour l'horizon simulé.
  - `export_preprocessed_hydro_bounds_to_csv` : Sauvegarde physique au format d'entrée (`sep=';'`, arrondi à 3 décimales).
- **`src/include/dataset_builder.py` :**
  - Dans `add_hydro_extreme_levels_constraint`, les bornes pré-traitées sont mémorisées sur `PypsaModel` et disponibles via `save_preprocessed_hydro_bounds_to_csv`.
- **`my_little_europe_lt_uc.py` :**
  - Dans `save_data_and_fig_results`, export du fichier `PECD-hydro-weekly-reservoir-min-max-levels_preprocessed_<annee>_cy<annee>_<date>.csv` dans le dossier de résultats (`output/long_term_uc/data/`), conditionné par le paramètre d'usage `"export_preprocessed_hydro_bounds"` (`src/functional_params/usage_params.json`, activé à `true` par défaut).

---

## 4. Résultats et Validation

### 1. Tests Unitaires (`make test-hydro`)
Sept scénarios de validation ont été testés et validés :
1. `test_hydro_bounds_slack_initial_soc_conflict` : Rehaussement exact de $V_{\max}$ à $t=0$ de $70\%$ à $\ge 79\%$ pour rendre réalisable un $SoC_{\text{init}} = 80\%$ avec une capacité de turbinage horaire de $1\%$.
2. `test_hydro_bounds_slack_out_of_scale_scandinavia` : Normalisation automatique d'une série $[0.25, 4.79]$ ramenée dans $[0, 1]$, et vérification que les heures intermédiaires restent non contraintes à $1.0$.
3. `test_hydro_bounds_slack_early_summer_scandinavia` : Normalisation et maintien de la faisabilité en début d'été (semaines 24-25) sans forçage parasite de décharge.
4. `test_hydro_bounds_slack_already_feasible_unchanged` : Conservation stricte des bornes déjà réalisables ($\delta = 0$).
5. `test_hydro_bounds_slack_bandwidth_enforcement` : Élargissement symétrique pour garantir $\Delta_{\min} \ge 5\%$.
6. `test_build_preprocessed_hydro_bounds_df` : Conformité des colonnes `zone;week;min_value;max_value`, correspondance avec les zones et semaines ISO.
7. `test_export_preprocessed_hydro_bounds_to_csv` : Écriture et relecture du fichier CSV avec séparateur `;` et valeurs formatées.

### 2. Validation sur la Simulation Européenne Complète (`make run-europe`)
Lors de l'exécution de `my_little_europe_lt_uc.py` :
- **Ajustements automatiques observés :**
  - France (`fra_hydro_reservoir`) : relaxation de $V_{\max}$ de $+90.4\text{ GWh}$ au démarrage.
  - Espagne (`ibe_hydro_reservoir`) : relaxation de $V_{\max}$ de $+1\,189.7\text{ GWh}$ pour respecter la pente de vidange.
  - Scandinavie (`sca_hydro_reservoir`) : détection de l'échelle hors-norme ($4.397 > 1.0$) et normalisation par $5.0$.
- **Fichier CSV exporté :**
  - `output/long_term_uc/data_{output_tag}/PECD-hydro-weekly-reservoir-min-max-levels_preprocessed.csv` généré avec les valeurs pré-traitées prêtes pour inspection ou réutilisation directe.
- **Convergence de l'optimisation :**
  - Solveur HiGHS : statut `Optimal` obtenu en **17.88 secondes** (76 608 variables, 281 794 contraintes).
  - Génération complète des résultats dans `output/long_term_uc/data_preliminar_9/` (décisions de dispatch, flux d'interconnexion, métriques UC `uc-summary_europe_*.json`).

### 3. Suite Globale de Tests (`make test`)
- `tests/long_term_uc/test_hydro_bounds_slack.py` : **7 passed**
- `tests/long_term_uc/test_europe_lt_uc.py` : **1 passed**

---

## 5. Gestion des Zones sans Données Historiques ERAA (Cas du Réservoir Benelux)

Dans le jeu de données ERAA 2023, certaines zones (notamment le **Benelux**) ont une capacité nulle en réservoirs hydroélectriques (`power_capacity = 0`, `energy_capacity = 0`). En conséquence :
- Le fichier d'apports naturels (`inflows`) ne contient aucun historique pour ces zones.
- Le fichier de bornes saisonnières min/max (`PECD-hydro-weekly-reservoir-min-max-levels.csv`) ne définit aucun profil de niveau pour ces zones.

### Comportement en cas de surcharge étudiante :
Lorsqu'un groupe d'étudiants attribue une capacité non nulle à l'hydro réservoir dans son pays (ex. `capacities_tb_overwritten: {"benelux": {"hydro_reservoir": 500}}`) :

1. **Génération d'une durée de stockage (`max_hours`) par défaut :**
   Si `energy_capacity` n'est pas définie dans l'ERAA, une valeur par défaut de référence ($100\text{ h}$, standard européen pour les réservoirs saisonniers) est automatiquement affectée pour calculer $S^{\max} = P_{\text{nom}} \times \text{max\_hours}$ et éviter toute exception `NoneType`.
2. **Neutralisation gracieuse des apports (`inflows`) :**
   Les apports d'eau naturels ($I_t$) sont initialisés à $0\text{ MWh/h}$. Un avertissement pédagogique (`logging.warning`) est émis pour signaler que le réservoir fonctionne en cycle de stockage pur.
3. **Neutralisation des contraintes de bornes hebdomadaires ($V_{\min}, V_{\max}$) :**
   En l'absence de profil saisonnier imposé dans l'ERAA, aucune contrainte Linopy de couloir de stock artificiel n'est ajoutée. Le réservoir est encadré par ses seules limites physiques naturelles :
   $$0 \le S_t \le S^{\max} \quad \forall t$$
   Ce comportement élimine tout risque d'infaisabilité solveur ou de plantage Python et permet aux étudiants d'explorer l'ajout de flexibilité sans blocage technique.

