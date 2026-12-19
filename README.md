# Détection d'intrusions réseau par apprentissage automatique

Projet de module (IA) réalisé par ZAGHDOUDI Abdelbari, OTMANI Zohir, BRAKCHI Moussaab
et HERIZI Rafik, encadré par Mme BELKALEM Mahdia.

L'application classe des **flux réseau** (format CICFlowMeter / CIC-IDS2017) en trafic
normal ou en 6 familles d'attaques : DoS, DDoS, PortScan, BruteForce, WebAttack, Bot.
Quatre modèles sont disponibles : Random Forest, XGBoost (modèle retenu, avec un seuil
de 0,95), SVM et réseau de neurones.

## Pour tester

1. Page **Analyse** : laisser « Fichier de démonstration », choisir `demo_flux.csv`,
   puis cliquer sur **Lancer l'analyse**.
2. Essayer `demo_invalide.csv` : l'application explique quelles colonnes manquent.
3. Pages **Simulation temps réel**, **Historique** et **Comparaison des modèles**.

On peut aussi envoyer son propre CSV au format CIC-IDS2017 (version MachineLearningCSV).

## À savoir

- L'application analyse des flux déjà extraits ; elle ne capture pas le trafic en direct.
- Les scores viennent d'un seul dataset, capturé sur un réseau simulé.
- L'historique des alertes est commun à tous les visiteurs et s'efface quand le Space redémarre.
