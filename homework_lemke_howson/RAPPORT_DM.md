# Devoir Maison : Algorithme de Lemke-Howson

**Module :** Théorie des Jeux (THJ)  
**Niveau :** Master 2 Informatique Visuelle  

---

## 1. Objectif

Implémentation en Python (uniquement avec `numpy`) de l'algorithme de **Lemke-Howson (1964)** pour le calcul d'un équilibre de Nash en stratégies mixtes dans un jeu bimatriciel fini à deux joueurs.

### Lemke-Howson vs Énumération des supports

- **Énumération des supports :** énumère les paires de supports $(I, J)$ et résout un système linéaire pour chacune, avec une complexité exponentielle dans le pire cas.
- **Lemke-Howson :** transforme le jeu en un Problème de Complémentarité Linéaire (LCP) et parcourt par pivotage complémentaire les sommets de deux polytopes étiquetés jusqu'à obtenir un sommet complètement étiqueté.

---

## 2. Formulation mathématique

Soit un jeu bimatriciel $(A, B)$ avec $A, B \in \mathbb{R}^{m \times n}$ :

- **Stratégies mixtes :** $x \in \mathbb{R}^m$ ($x \ge 0, \sum_{i=1}^m x_i = 1$) et $y \in \mathbb{R}^n$ ($y \ge 0, \sum_{j=1}^n y_j = 1$).
- **Espérances de gain :** $u_1(x, y) = x^T A y$ et $u_2(x, y) = x^T B y$.
- **Conditions d'équilibre de Nash :**
  - $\forall i \in \{1, \dots, m\} : x_i > 0 \implies (Ay)_i = \max_k (Ay)_k = u$, et $x_i = 0 \implies (Ay)_i \le u$.
  - $\forall j \in \{1, \dots, n\} : y_j > 0 \implies (B^T x)_j = \max_l (B^T x)_l = v$, et $y_j = 0 \implies (B^T x)_j \le v$.

Pour garantir $u > 0$ et $v > 0$, les matrices de gains sont translatées si nécessaire :

$$A' = A + c_A \cdot \mathbf{1}_{m \times n}, \quad B' = B + c_B \cdot \mathbf{1}_{m \times n}$$

avec $c_A = \max(0, 1 - \min(A))$ et $c_B = \max(0, 1 - \min(B))$. Les équilibres de Nash sont invariants par translation affine positive des gains.

En posant $z = x / v \ge 0$ et $w = y / u \ge 0$ et en introduisant les variables d'écart $s \in \mathbb{R}^n$ et $r \in \mathbb{R}^m$ :

- $P_1 : B'^T z + s = \mathbf{1}_n, \quad z \ge 0, s \ge 0$
- $P_2 : A' w + r = \mathbf{1}_m, \quad w \ge 0, r \ge 0$

Tout point non nul $(z, w) \neq (0, 0)$ complètement étiqueté sur $\{1, \dots, m+n\}$ donne l'équilibre :

$$x = \frac{z}{\sum_{i=1}^m z_i}, \quad y = \frac{w}{\sum_{j=1}^n w_j}$$

---

## 3. Structure du dossier

```text
homework_lemke_howson/
├── dm_lemke_howson.py          # Script autonome (algorithme + tests)
├── RAPPORT_DM.md               # Présentation du modèle et des résultats
└── version_modulaire/
    ├── lemke_howson.py         # Solveur Lemke-Howson et pivot lexicographique
    ├── verifier.py             # Vérification des conditions d'équilibre de Nash
    ├── test_suite.py           # Jeux de test (2x2, 3x3, rectangulaires)
    └── main.py                 # Point d'entrée d'exécution
```

Le bris d'égalité lexicographique (`lexicographic_pivot_row`) est utilisé lors du test du ratio minimum pour éviter le cyclage en cas de dégénérescence.

---

## 4. Jeux de test validés

| # | Nom du jeu | Taille | Caractéristiques | Pivots | Statut |
|---|---|---|---|---|---|
| 01 | Matching Pennies | $2 \times 2$ | Somme nulle, gains négatifs, équilibre mixte $(1/2, 1/2)$ | 4 | Réussi |
| 02 | Bataille du couple | $2 \times 2$ | Jeu de coordination (2 équilibres purs, 1 mixte) | 2 | Réussi |
| 03 | Dilemme du Prisonnier | $2 \times 2$ | Gains négatifs $[-10, 0]$, équilibre pur dominant | 3 | Réussi |
| 04 | Jeu de l'Inspection | $2 \times 2$ | Gains négatifs dans $B$, équilibre mixte $(2/3, 1/3)$ | 4 | Réussi |
| 05 | Jeu du Carrefour | $2 \times 2$ | Deux équilibres purs et un mixte | 2 | Réussi |
| 06 | Pierre-Feuille-Ciseaux | $3 \times 3$ | Somme nulle, équilibre uniforme $(1/3, 1/3, 1/3)$ | 6 | Réussi |
| 07 | Exemple 3.3 | $3 \times 3$ | Matrice générale | 2 | Réussi |
| 08 | Exemple 1 (Slide 111) | $2 \times 3$ | Jeu rectangulaire | 2 | Réussi |
| 09 | Variante Bataille | $2 \times 3$ | Rectangulaire à équilibres multiples | 2 | Réussi |
| 10 | Rectangulaire asymétrique | $3 \times 4$ | Gains mixtes $[-4, 5]$, support partiel | 4 | Réussi |
| 11 | Rectangulaire grande dimension | $4 \times 5$ | Gains $[-3, 5]$, équilibres pur et mixte | 2 & 8 | Réussi |

---

## 5. Exécution

```bash
# Version autonome
python dm_lemke_howson.py

# Version modulaire
cd version_modulaire
python main.py
python main.py --verbose
```
