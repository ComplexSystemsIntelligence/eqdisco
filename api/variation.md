> Variation operators on expressions. Classical operators (Koza, 1992; Poli, Langdon and McPhee, 2008): subtree_crossover() – swap random subtrees of two parents;

Source: https://complexsystemsintelligence.github.io/eqdisco/api/variation.html

# Variation operators

Variation operators on expressions.

Classical operators (Koza, 1992; Poli, Langdon and McPhee, 2008):

- [`subtree_crossover()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.subtree_crossover.html#eqdisco.variation.subtree_crossover) – swap random subtrees of two parents; internal nodes are chosen with probability 0.9 (Koza’s bias against leaf crossover);

- [`subtree_mutation()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.subtree_mutation.html#eqdisco.variation.subtree_mutation) – replace a random subtree by a new random tree;

- [`point_mutation()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.point_mutation.html#eqdisco.variation.point_mutation) – replace nodes by others of the same arity;

- [`hoist_mutation()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.hoist_mutation.html#eqdisco.variation.hoist_mutation) – replace the tree by one of its subtrees (Kinnear, 1994), a strong bloat-reducing move; [`shrink_mutation()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.shrink_mutation.html#eqdisco.variation.shrink_mutation) replaces a subtree by a terminal;

- [`insert_mutation()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.insert_mutation.html#eqdisco.variation.insert_mutation) – insert a new function above a subtree;

- [`constant_mutation()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.constant_mutation.html#eqdisco.variation.constant_mutation) – Gaussian perturbation of the parameters.

Semantic operator: [`semantic_crossover()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.semantic_crossover.html#eqdisco.variation.semantic_crossover) is the semantic similarity-based crossover of Uy et al. (2011): the swapped subtrees must behave similarly, but not identically, on the training samples.

Every operator returns a new expression and leaves its parents unchanged; size and depth limits are checked by the caller ([`within_limits()`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.within_limits.html#eqdisco.variation.within_limits)).

Crossover and mutation operators on expression trees.

## Functions

| [`choose_node`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.choose_node.html#eqdisco.variation.choose_node)(expr, rng[, p_internal]) | Index of a random node; an internal node with probability `p_internal`. |
|---|---|
| [`within_limits`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.within_limits.html#eqdisco.variation.within_limits)(expr[, max_depth, max_size]) | True if the expression respects the depth and size limits. |
| [`subtree_crossover`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.subtree_crossover.html#eqdisco.variation.subtree_crossover)(p1, p2, rng[, p_internal]) | Child of `p1` with a random subtree replaced by a random subtree of `p2`. |
| [`subtree_mutation`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.subtree_mutation.html#eqdisco.variation.subtree_mutation)(p, pset, rng[, max_depth]) | Replace a random subtree by a grown tree of depth at most `max_depth`. |
| [`point_mutation`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.point_mutation.html#eqdisco.variation.point_mutation)(p, pset, rng[, rate]) | Replace every node with probability `rate` (default `1/size`, at least one node). |
| [`hoist_mutation`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.hoist_mutation.html#eqdisco.variation.hoist_mutation)(p, rng) | Replace a random subtree by one of its own subtrees (Kinnear's hoist). |
| [`shrink_mutation`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.shrink_mutation.html#eqdisco.variation.shrink_mutation)(p, pset, rng) | Replace a random internal subtree by a terminal. |
| [`insert_mutation`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.insert_mutation.html#eqdisco.variation.insert_mutation)(p, pset, rng) | Insert a random function above a random subtree (the subtree becomes one argument). |
| [`constant_mutation`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.constant_mutation.html#eqdisco.variation.constant_mutation)(p, rng[, sigma, rate]) | Multiply parameters by $1+\sigma\epsilon$ and add $\sigma\epsilon'$, $\epsilon,\epsilon'\sim N(0,1)$. |
| [`semantic_crossover`](https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.variation.semantic_crossover.html#eqdisco.variation.semantic_crossover)(p1, p2, X, rng[, lower, ...]) | Semantic similarity-based crossover (SSC) of Uy et al. (2011). |
