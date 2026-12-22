# Feuille de Route & Planification des Phases Suivantes (TODOs)

Ce document consigne la planification globale issue du fichier `TODO.md` pour le projet **ElectricSystemPlanning**, suite aux arbitrages pédagogiques et techniques.
La priorité immédiate est la **Phase 1** (Hotfixes de la section DEBUG, robustesse aux saisies étudiantes, fiabilisation du Runner et déterminisme des logs).

---

## 1. Vue d'Ensemble des Phases

```
┌────────────────────────────────────────────────────────────────────────┐
│ Phase 1 : Hotfixes (DEBUG), Fiabilité Runner & Déterminisme des Logs   │
│ [EN COURS D'IMPLÉMENTATION]                                            │
│  - Résolution du crash hydro réservoir Benelux (NoneType / données 0) │
│  - Prise en charge robuste de l'option selected_prod_types: "all"      │
│  - Prise en charge de team: "europe" sans rejet de validation          │
│  - Validation de l'ajout automatique de l'actif défaillance           │
│  - Vérification du paramétrage des stocks PyPSA (p_nom / turb / pomp)  │
│  - Arrêt net et propre sur infaisabilité dans le Runner                │
│  - Tri alphabétique des logs & distinction nette surcharges / ERAA    │
│  - Nettoyage documentation et formatage Markdown                      │
└────────────────────────────────────┬───────────────────────────────────┘
                                     │
┌────────────────────────────────────▼───────────────────────────────────┐
│ Phase 2 : CAPEX & Restitution Synthétique (SORTIES & PYPSA)            │
│  - Intégration du calcul automatique des coûts fixes (CAPEX Camille)   │
│  - Nettoyage des exports de flux transfrontaliers (2 colonnes nettes)  │
│  - Tracé des empilements EOD par pays en énergie sur la période        │
│  - Prise en compte et affichage des coûts variables des fatals         │
│  - Dashboard HTML dynamique & CSV récapitulatif allégé pour les élèves │
└────────────────────────────────────┬───────────────────────────────────┘
                                     │
┌────────────────────────────────────▼───────────────────────────────────┐
│ Phase 3 : Modélisation Avancée & Contraintes UC (CONTRAINTES)          │
│  - Synchronisation de la contrainte CO2 au 1er jour de la période      │
│  - Contrainte de part minimale bas-carbone (% de la demande)           │
│  - Contraintes sur les coûts (par sous-période / groupe d'actifs)      │
│  - Mise en option activable des actifs de flexibilité DSR              │
│  - Export configurable des chroniques de prétraitement hydro           │
└────────────────────────────────────┬───────────────────────────────────┘
                                     │
┌────────────────────────────────────▼───────────────────────────────────┐
│ Phase 4 : Évolutions de Fond, Données & Socle (DATA, QUALITÉ, INFRA)   │
│  - Migration vers ERAA 2024 & projections climatiques                  │
│  - Vérification et pérennisation des stress tests                      │
│  - Refactoring du chargement des données : séparation check / process  │
│  - Harmonisation des vocabulaires (DSR, biofuel / biomasse)            │
│  - Montée de version Python (3.12+) & fiabilisation Codespaces         │
└────────────────────────────────────────────────────────────────────────┘

[MIS DE CÔTÉ TEMPORAIREMENT À LA DEMANDE DE L'ENSEIGNANT] :
  - Section AMÉLIORATIONS (gestion gracieuse des types hors ERAA,
    neutralisation des surcharges orphelines, suppression du mode solo,
    multi-périodes représentatives, script d'initialisation pays)
  - Section EXTENSIONS : Shapley simplifié avec coalitions N-1
```

---

## 2. Spécification Détaillée des Phases Suivantes

### Phase 2 : CAPEX, Bilan Énergétique & Restitution Synthétique
1. **Intégration du calcul des coûts fixes / CAPEX :**
   - Point d'ancrage : Fichier de coûts technologiques fourni par Camille (`data/fuel_sources/technology_datacrunch.json` et tableau Excel de référence).
   - Formule : Calcul du coût d'investissement annualisé ($\text{CAPEX}_{\text{annuel}} = \text{CAPEX} \times \frac{r}{1 - (1+r)^{-n}} + \text{FOM}$) proratisé sur la durée de simulation (ex. 2 semaines, 1 an).
   - Interface : Ajout d'une option booléenne pour les étudiants afin d'afficher ou masquer ces métriques de CAPEX dans le rapport final.
2. **Nettoyage des sorties de flux transfrontaliers :**
   - Problème actuel : 4 colonnes sont produites pour 1 liaison (sens direct et reverse dédoublés).
   - Solution : Produire 2 colonnes nettes unifiées ou une colonne de flux algébrique net orienté `zone_A -> zone_B`.
3. **Graphiques empilés de production EOD par pays :**
   - En abscisse : les pays européens simulés.
   - En ordonnée : empilements de la production cumulée en énergie (MWh ou TWh) par filière sur la période.
   - Rigueur méthodologique : tracer la production effective injectée (après écrêtement / curtailment des énergies renouvelables).
4. **Coûts variables des actifs fatals :**
   - S'assurer que le coût d'opportunité / coût variable des actifs fatals est pris en compte de manière homogène dans le dispatch et l'afficher dans les bilans économiques post-processing.
5. **Dashboard HTML interactif & Export CSV allégé :**
   - Produire un tableau de bord HTML dynamique (Plotly) léger et visuel.
   - Fournir un export CSV condensé (`Pays | OPEX | CAPEX | ENS | Capacité`) pour éviter que les élèves ne soient submergés par des milliers de lignes de logs texte.

### Phase 3 : Modélisation Avancée & Contraintes UC
1. **Contrainte CO2 synchronisée :**
   - Définir le début de la première semaine d'application exactement au premier jour de la période de simulation (au lieu d'un recalage arbitraire sur le calendrier annuel).
2. **Contrainte de production bas-carbone minimale :**
   - Contrainte globale Linopy imposant :
     $$\sum_{t \in \mathcal{T}} \sum_{g \in \mathcal{G}_{\text{low-carbon}}} P_{g,t} \ge \alpha \times \sum_{t \in \mathcal{T}} \text{Demande}_t$$
   - Avec $\alpha \in [0, 1]$ paramétrable sous forme de pourcentage dans le fichier JSON.
3. **Contraintes sur les coûts :**
   - Possibilité d'encadrer les dépenses d'exploitation ou les subventions sur des sous-périodes ou par type d'actif.
4. **Mise en option des actifs DSR :**
   - Alignement avec la méthodologie de l'ERAA : rendre l'activation des capacités DSR optionnelle via un flag de configuration.
5. **Export configurable des chroniques de prétraitement hydro :**
   - Permettre de sauvegarder et partager facilement avec les étudiants les chroniques de bornes hydro ajustées par le micro-LP.

### Phase 4 : Évolutions de Fond, Données & Socle Technique
1. **Migration vers l'ERAA 2024 :**
   - Intégration des nouvelles chroniques climatiques et des mix de capacités réactualisés.
2. **Pérennisation des stress-tests :**
   - Vérification et consolidation de la suite de stress-tests de résilience du réseau.
3. **Qualité et architecture du code :**
   - Séparation stricte de la validation des données d'entrée (`check`) et de l'ingestion (`process`).
   - Unification des vocabulaires (`biofuel` vs `biomass`, `dsr response` vs `dsr capacity`).
4. **Maintenance d'infrastructure :**
   - Montée de version de l'environnement Python vers Python 3.12+.
   - Stabilisation des environnements GitHub Codespaces (résolution définitive des conflits de bibliothèques partagées HiGHS au démarrage).
