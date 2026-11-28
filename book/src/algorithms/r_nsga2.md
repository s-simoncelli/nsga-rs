# R-NSGA2

The reference-point based NSGA-II, implemented from:

> Kalyanmoy Deb and J. Sundar, "Reference point based multi-objective optimization using
> evolutionary algorithms," in Proceedings of the 8th annual conference on Genetic and
> evolutionary computation (GECCO '06), pp. 635-642, 2006.
> <https://doi.org/10.1145/1143997.1144112>

Instead of the whole Pareto front, R-NSGA2 finds a set of Pareto-optimal solutions close to one or
more reference (aspiration) points supplied by the decision-maker. A reference point can be
feasible or infeasible.

The algorithm is [NSGA2](nsga2.md) with the crowding distance replaced by a preference distance,
calculated on each front:

1. for each reference point, the solutions are ranked by their weighted and normalised Euclidean
   distance to the point (rank 1 is the closest);
2. the preference distance of a solution is its minimum rank across all reference points;
3. solutions whose sum of normalised objective differences is `epsilon` or less are grouped; one
   random solution per group is kept and the others get the largest distance.

The objectives are normalised with the minimum and maximum objective values in the population.
Parents are selected with a binary tournament that prefers a lower rank or, with equal rank, a
smaller preference distance (`PreferenceComparison`). The distance of each individual is stored
in its data under the `PREFERENCE_DIST_KEY` key.

## Arguments

`RNSGA2Arg` has these specific fields plus the [common arguments](index.md#common-arguments):

| Field                   | Description                                                                                                                                                                                       |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `number_of_individuals` | Population size. Must be a multiple of 2.                                                                                                                                                         |
| `reference_points`      | One or more points, each with one coordinate per objective, in the problem's units and directions.                                                                                                |
| `epsilon`               | Controls the spread of the solutions around each reference point: a larger value gives a wider spread. The paper uses values between `0.0001` and `0.01`.                                         |
| `weights`               | `Option<Vec<f64>>` with the weight of each objective in the distance; `None` weights all objectives equally (`1/M`). A larger weight moves the solutions towards a lower value of that objective. |

## Examples

The examples below reproduce the figures in Deb and Sundar (2006). Each one runs for 500
generations with 100 individuals and plots the solutions against the true Pareto front.

### ZDT1: effect of epsilon

This example uses two reference points, `(0.2, 0.4)` and `(0.8, 0.4)`, and runs once for each of
four `epsilon` values (Figure 2 of the paper). A larger `epsilon` spreads the solutions further
around each point.

```rust,ignore
{{#include ../../../examples/r_nsga2_zdt1.rs:args}}
```

![ZDT1 effect of epsilon](../images/ZDT1_2obj_RNSGA2_epsilon_effect.png)

Source: [`examples/r_nsga2_zdt1.rs`](https://github.com/s-simoncelli/nsga_rs/blob/main/examples/r_nsga2_zdt1.rs).

```sh
cargo run --example r_nsga2_zdt1 --release
```

### ZDT1: five reference points

This example uses five reference points and `epsilon = 0.001` (Figure 3 of the paper). The points
`(0.1, 0.6)`, `(0.45, 0.2)` and `(0.9, 0.0)` are infeasible (below the front), while `(0.3, 0.6)`
and `(0.7, 0.2)` are feasible. The algorithm finds a cluster of solutions near each of them.

```rust,ignore
{{#include ../../../examples/r_nsga2_zdt1_five_points.rs:args}}
```

![ZDT1 five reference points](../images/ZDT1_2obj_RNSGA2_five_reference_points.png)

Source: [`examples/r_nsga2_zdt1_five_points.rs`](https://github.com/s-simoncelli/nsga_rs/blob/main/examples/r_nsga2_zdt1_five_points.rs).

```sh
cargo run --example r_nsga2_zdt1_five_points --release
```

### ZDT1: effect of the weights

This example uses one reference point, `(0.3, 0.3)`, and runs once for each set of weights:
`(0.5, 0.5)`, `(0.2, 0.8)` and `(0.8, 0.2)` (Figure 4 of the paper). A larger weight on an
objective moves the solutions towards a lower value of that objective.

```rust,ignore
{{#include ../../../examples/r_nsga2_zdt1_weights.rs:args}}
```

![ZDT1 effect of the weights](../images/ZDT1_2obj_RNSGA2_weights.png)

Source: [`examples/r_nsga2_zdt1_weights.rs`](https://github.com/s-simoncelli/nsga_rs/blob/main/examples/r_nsga2_zdt1_weights.rs).

```sh
cargo run --example r_nsga2_zdt1_weights --release
```

### DTLZ2: three objectives

This example solves the 3-objective DTLZ2 problem with 11 variables and two reference points
(Figure 7 of the paper). The point `(0.2, 0.2, 0.6)` is inside the spherical Pareto front and
`(0.8, 0.6, 1.0)` is outside it.

```rust,ignore
{{#include ../../../examples/r_nsga2_dtlz2.rs:args}}
```

![DTLZ2 two reference points](../images/DTLZ2_3obj_RNSGA2_gen500.png)

Source: [`examples/r_nsga2_dtlz2.rs`](https://github.com/s-simoncelli/nsga_rs/blob/main/examples/r_nsga2_dtlz2.rs).

```sh
cargo run --example r_nsga2_dtlz2 --release
```
