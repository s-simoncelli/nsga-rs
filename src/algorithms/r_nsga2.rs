use log::{debug, info};
use nsga_rs_macros::{algorithm, algorithm_args, algorithm_trait_items};
use rand::seq::SliceRandom;
use rand::RngCore;
use rayon::ThreadPool;
use std::fmt::{Display, Formatter};
use std::ops::Rem;
use std::path::PathBuf;

#[cfg(feature = "python")]
use crate::algorithms::PyStoppingConditionMap;
use crate::algorithms::{
    algorithm_options_as_str, ensure_numeric_variables, Algorithm, EvolveStatus, NumThreads,
};
use crate::core::utils::get_rng;
use crate::core::{DataValue, Individual, Individuals, OError};
use crate::operators::{
    Crossover, Mutation, PolynomialMutation, PolynomialMutationArgs, PreferenceComparison,
    Selector, SimulatedBinaryCrossover, SimulatedBinaryCrossoverArgs, TournamentSelector,
};
use crate::utils::{argsort, fast_non_dominated_sort, Sort};

#[cfg(feature = "python")]
use pyo3::prelude::*;

/// The data key where the preference distance is stored for each [`Individual`].
pub const PREFERENCE_DIST_KEY: &str = "preference_distance";

/// Input arguments for the R-NSGA2 algorithm.
#[algorithm_args]
pub struct RNSGA2Arg {
    /// The number of individuals to use in the population. This must be a multiple of `2`.
    pub number_of_individuals: usize,
    /// The reference (or aspiration) points. Each point must have one coordinate per objective,
    /// in the same order as the problem's objectives.
    pub reference_points: Vec<Vec<f64>>,
    /// Solutions whose sum of normalised objective differences is equal to or below this value
    /// are grouped and only one per group is kept in the race. A larger value gives a wider spread
    /// of solutions around each reference point (the paper uses values between `0.0001` and
    /// `0.01`).
    pub epsilon: f64,
    /// The weight of each objective used in the weighted Euclidean distance to the reference
    /// points. This defaults to `1/M` for all objectives, where `M` is the number of objectives.
    /// You can favour solutions towards on or more objectives by increasing their weights.
    /// The sum of all weights must equal `1`.
    pub weights: Option<Vec<f64>>,
}

#[cfg(feature = "python")]
#[pymethods]
impl RNSGA2Arg {
    #[new]
    #[pyo3(signature = (number_of_individuals, reference_points, epsilon, stopping_condition, weights=None, crossover_operator_options=None, mutation_operator_options=None, resume_from_file=None, threads=None, export_history=None, seed=None))]
    fn py_new(
        number_of_individuals: usize,
        reference_points: Vec<Vec<f64>>,
        epsilon: f64,
        stopping_condition: PyStoppingConditionMap,
        weights: Option<Vec<f64>>,
        crossover_operator_options: Option<SimulatedBinaryCrossoverArgs>,
        mutation_operator_options: Option<PolynomialMutationArgs>,
        resume_from_file: Option<PathBuf>,
        threads: Option<NumThreads>,
        export_history: Option<ExportHistory>,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        Ok(RNSGA2Arg {
            number_of_individuals,
            reference_points,
            epsilon,
            weights,
            crossover_operator_options,
            mutation_operator_options,
            resume_from_file,
            seed,
            stopping_condition: stopping_condition.into(),
            threads: threads.unwrap_or_default(),
            export_history,
        })
    }

    pub fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "RNSGA2Arg(number_of_individuals={}, reference_points={:?}, epsilon={}, weights={:?}, stopping_condition={}",
            self.number_of_individuals,
            self.reference_points,
            self.epsilon,
            self.weights,
            self.stopping_condition,
        ))
    }

    fn __str__(&self) -> String {
        self.__repr__().unwrap()
    }
}

/// The reference-point based Non-dominated Sorting Genetic Algorithm (R-NSGA2). Instead of the
/// whole Pareto front, this finds a set of Pareto-optimal solutions close to one or more
/// reference points supplied by the user.
///
/// This is [`crate::algorithms::NSGA2`] where the crowding distance is replaced by a preference
/// distance:
/// 1. for each reference point, the solutions of a front are ranked by their weighted and
///    normalised Euclidean distance to the point (rank `1` is the closest);
/// 2. the preference distance of a solution is its minimum rank across all reference points;
/// 3. solutions whose sum of normalised objective differences is `epsilon` or less are grouped,
///    one random solution per group is kept and the others get the largest distance.
///
/// Solutions with a lower rank or, with the same rank, a smaller preference distance are
/// preferred.
///
/// Implemented based on:
/// > Kalyanmoy Deb and J. Sundar. 2006. Reference point based multi-objective optimization using
/// > evolutionary algorithms. In Proceedings of the 8th annual conference on Genetic and
/// > evolutionary computation (GECCO '06). 635–642. <https://doi.org/10.1145/1143997.1144112>.
///
/// # Example
/// ## Solve the ZDT1 problem with two reference points
/// ```rust
#[doc = include_str!("../../examples/r_nsga2_zdt1.rs")]
/// ```
#[algorithm(RNSGA2Arg)]
pub struct RNSGA2 {
    /// Binary tournament selector with the [`PreferenceComparison`] operator.
    selector_operator: TournamentSelector<PreferenceComparison>,
    /// The SBX operator.
    crossover_operator: SimulatedBinaryCrossover,
    /// The PM operator.
    mutation_operator: PolynomialMutation,
    /// The reference points with the sign of maximised objectives inverted, like the objective
    /// values stored in each [`Individual`].
    reference_points: Vec<Vec<f64>>,
    /// The weights of each objective.
    weights: Vec<f64>,
    /// The random number generator.
    rng: Box<dyn RngCore>,
}

impl RNSGA2 {
    /// Initialise the R-NSGA2 algorithm.
    ///
    /// # Arguments
    ///
    /// * `problem`: The problem being solved.
    /// * `options`: The [`RNSGA2Arg`] arguments to customise the algorithm behaviour.
    ///
    /// returns: `Result<RNSGA2, OError>`.
    pub fn new(problem: Arc<Problem>, options: RNSGA2Arg) -> Result<Self, OError> {
        let name = "RNSGA2".to_string();
        let err = |msg: String| Err(OError::AlgorithmInit(name.clone(), msg));
        ensure_numeric_variables(&problem, &name)?;
        if options.number_of_individuals < 3 {
            return err("The population size must have at least 3 individuals".to_string());
        }
        if options.number_of_individuals.rem(2) != 0 {
            return err("The population size must be a multiple of 2".to_string());
        }

        let n_obj = problem.number_of_objectives();
        if options.reference_points.is_empty() {
            return err("At least one reference point must be provided".to_string());
        }
        if let Some(p) = options.reference_points.iter().find(|p| p.len() != n_obj) {
            return err(format!(
                "The reference point {p:?} must have {n_obj} coordinates, one per objective"
            ));
        }
        if options.epsilon.is_nan() || options.epsilon < 0.0 {
            return err("The epsilon must be a positive number".to_string());
        }
        let weights = options
            .weights
            .clone()
            .unwrap_or(vec![1.0 / n_obj as f64; n_obj]);
        if weights.len() != n_obj || weights.iter().any(|w| w.is_nan() || *w <= 0.0) {
            return err(format!(
                "The weights must be {n_obj} positive numbers, one per objective"
            ));
        }
        if weights.iter().sum::<f64>() != 1.0 {
            return err(format!("The sum of the weights must be equal 1"));
        }

        // store the points like the objectives, negative when maximised
        let signs: Vec<f64> = problem.objective_signs()?;
        let reference_points = options
            .reference_points
            .iter()
            .map(|p| p.iter().zip(&signs).map(|(v, s)| v * s).collect())
            .collect();

        let args = options.clone();
        let mut rng = get_rng(options.seed);
        let population = if let Some(init_file) = options.resume_from_file {
            info!("Loading initial population from {:?}", init_file);
            RNSGA2::seed_population_from_file(
                problem.clone(),
                &name,
                options.number_of_individuals,
                &init_file,
            )?
        } else {
            info!("Created initial random population");
            Population::init(problem.clone(), options.number_of_individuals, &mut rng)?
        };

        let mutation_options = match options.mutation_operator_options {
            Some(o) => o,
            None => PolynomialMutationArgs::default(problem.clone().as_ref()),
        };
        let mutation_operator = PolynomialMutation::new(mutation_options.clone())?;
        let crossover_options = options.crossover_operator_options.unwrap_or_default();
        let crossover_operator = SimulatedBinaryCrossover::new(crossover_options.clone())?;
        info!(
            "{}",
            algorithm_options_as_str(&problem, &crossover_options, &mutation_options)
        );

        Ok(Self {
            number_of_individuals: options.number_of_individuals,
            problem,
            population,
            selector_operator: TournamentSelector::<PreferenceComparison>::new(2),
            crossover_operator,
            mutation_operator,
            reference_points,
            weights,
            generation: 0,
            nfe: 0,
            stopping_condition: options.stopping_condition,
            start_time: Instant::now(),
            thread_pool: Self::build_thread_pool(options.threads)?,
            export_history: options.export_history,
            rng,
            args,
        })
    }

    /// Set the preference distance (Steps 1-3 in Section 4 of Deb and Sundar (2006)) on the
    /// individuals of a non-dominated front. The distance is stored in the individual's data
    /// with the [`PREFERENCE_DIST_KEY`] key. This functions set the distance to max in
    /// [`PREFERENCE_DIST_KEY`] to keep one point around a cluster.
    ///
    /// # Arguments
    ///
    /// * `front`: The individuals in a non-dominated front.
    /// * `reference_points`: The reference points (with sign inverted for maximised objectives).
    /// * `weights`: The objective weights.
    /// * `f_min`: The minimum of each objective in the population.
    /// * `f_max`: The maximum of each objective in the population.
    /// * `epsilon`: The epsilon used to group close solutions.
    /// * `rng`: The random number generator used to pick a solution in each group.
    ///
    /// returns: `Result<(), OError>`
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_preference_distance(
        front: &mut [Individual],
        reference_points: &[Vec<f64>],
        weights: &[f64],
        f_min: &[f64],
        f_max: &[f64],
        epsilon: f64,
        rng: &mut dyn RngCore,
    ) -> Result<(), OError> {
        let objectives: Vec<Vec<f64>> = front
            .iter()
            .map(|i| i.get_objective_values())
            .collect::<Result<_, OError>>()?;
        // a flat objective cannot tell individuals apart and its normalised difference
        // is set to 0
        let normalised_delta = |k: usize, a: f64, b: f64| {
            let range = f_max[k] - f_min[k];
            if range.abs() < f64::EPSILON {
                0.0
            } else {
                (a - b) / range
            }
        };

        // Step 1 and 2: rank by distance to each reference point and keep the minimum rank
        let mut distance = vec![f64::MAX; front.len()];
        for z in reference_points {
            // Eq. 3
            let dist_to_z: Vec<f64> = objectives
                .iter()
                .map(|f| {
                    (0..f.len())
                        .map(|k| weights[k] * normalised_delta(k, f[k], z[k]).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .collect();
            for (rank, ind_idx) in argsort(&dist_to_z, Sort::Ascending).into_iter().enumerate() {
                distance[ind_idx] = distance[ind_idx].min((rank + 1) as f64);
            }
        }

        // Step 3: keep one random solution in each epsilon-group
        let mut order: Vec<usize> = (0..front.len()).collect();
        order.shuffle(rng);
        let mut cleared = vec![false; front.len()];
        for (pos, &i) in order.iter().enumerate() {
            if cleared[i] {
                continue;
            }
            for &j in &order[pos + 1..] {
                if cleared[j] {
                    continue;
                }
                // this gives the total relative distance in all objectives with
                // direction removed
                let sum: f64 = (0..objectives[i].len())
                    .map(|k| normalised_delta(k, objectives[i][k], objectives[j][k]).abs())
                    .sum();
                if sum <= epsilon {
                    cleared[j] = true;
                    distance[j] = f64::MAX;
                }
            }
        }
        // update the distances to disregard points in the same eps-cluster
        for (ind, d) in front.iter_mut().zip(distance) {
            ind.set_data(PREFERENCE_DIST_KEY, DataValue::Real(d));
        }
        Ok(())
    }

    /// Sort the population into fronts, set the preference distance on each front and keep
    /// the best `number_of_individuals` individuals. The last front that does not fit is
    /// truncated by keeping the individuals with the smallest preference distance.
    fn survival(&mut self, number_of_individuals: usize) -> Result<(), OError> {
        let f_min = self.population.individuals().get_min_objectives()?;
        let f_max = self.population.individuals().get_max_objectives()?;
        let fronts =
            fast_non_dominated_sort(self.population.individuals_as_mut(), false, None)?.fronts;
        debug!("Collected {} fronts", fronts.len());

        let mut new_population = Population::new();
        for mut front in fronts {
            let missing = number_of_individuals - new_population.len();
            if missing == 0 {
                break;
            }
            RNSGA2::set_preference_distance(
                &mut front,
                &self.reference_points,
                &self.weights,
                &f_min,
                &f_max,
                self.args.epsilon,
                &mut self.rng,
            )?;
            if front.len() > missing {
                front.sort_by(|a, b| {
                    let d = |i: &Individual| {
                        i.get_data(PREFERENCE_DIST_KEY).unwrap().as_real().unwrap()
                    };
                    d(a).total_cmp(&d(b))
                });
                front.truncate(missing);
            }
            new_population.add_new_individuals(front);
        }
        self.population = new_population;
        Ok(())
    }
}

#[algorithm_trait_items(RNSGA2Arg)]
impl Algorithm<RNSGA2Arg> for RNSGA2 {
    fn initialise(&mut self) -> Result<(), OError> {
        info!("Evaluating initial population");
        RNSGA2::do_evaluation(
            self.population.individuals_as_mut(),
            &mut self.nfe,
            &self.thread_pool,
        )?;
        self.survival(self.number_of_individuals)?;
        info!("Initial evaluation completed");
        self.generation += 1;
        Ok(())
    }

    fn evolve(&mut self) -> Result<EvolveStatus, OError> {
        debug!("Generating new population (selection + crossover + mutation)");
        let mut offsprings: Vec<Individual> = Vec::new();
        for _ in 0..self.number_of_individuals / 2 {
            let parents =
                self.selector_operator
                    .select(self.population.individuals(), 2, &mut self.rng)?;
            let children = self.crossover_operator.generate_offsprings(
                &parents[0],
                &parents[1],
                &mut self.rng,
            )?;
            offsprings.push(
                self.mutation_operator
                    .mutate_offspring(&children.child1, &mut self.rng)?,
            );
            offsprings.push(
                self.mutation_operator
                    .mutate_offspring(&children.child2, &mut self.rng)?,
            );
        }
        self.population.add_new_individuals(offsprings);

        debug!("Evaluating population");
        RNSGA2::do_evaluation(
            self.population.individuals_as_mut(),
            &mut self.nfe,
            &self.thread_pool,
        )?;

        debug!("Selecting best individuals");
        self.survival(self.number_of_individuals)?;
        self.generation += 1;
        Ok(EvolveStatus::Continue)
    }
}

// Export data reader `RNSGA2Data` for Python support
#[cfg(feature = "python")]
crate::algorithms::create_py_reader_interface!(RNSGA2Data, RNSGA2, RNSGA2Arg);

#[cfg(test)]
mod test_preference_distance {
    use std::sync::Arc;

    use rand::rngs::StdRng;
    use rand::SeedableRng;

    use crate::algorithms::{
        NumThreads, RNSGA2Arg, StoppingCondition, PREFERENCE_DIST_KEY, RNSGA2,
    };
    use crate::core::builtin_problems::ZTD1Problem;
    use crate::core::test_utils::individuals_from_obj_values_dummy;
    use crate::core::{Individual, Individuals, ObjectiveDirection};

    /// Get the preference distances as vector.
    fn distances(front: &[Individual]) -> Vec<f64> {
        front
            .iter()
            .map(|i| i.get_data(PREFERENCE_DIST_KEY).unwrap().as_real().unwrap())
            .collect()
    }

    /// Set the the preference distances for the individuals.
    fn set(front: &mut [Individual], ref_points: &[Vec<f64>], weights: &[f64], eps: f64) {
        let f_min = front.get_min_objectives().unwrap();
        let f_max = front.get_max_objectives().unwrap();
        let mut rng = StdRng::seed_from_u64(1);
        RNSGA2::set_preference_distance(front, ref_points, weights, &f_min, &f_max, eps, &mut rng)
            .unwrap();
    }

    #[test]
    /// The distance is the minimum rank across reference points.
    fn test_min_rank() {
        let mut front = individuals_from_obj_values_dummy(
            &[
                vec![0.0, 1.0],
                vec![0.25, 0.75],
                vec![0.5, 0.5],
                vec![0.75, 0.25],
                vec![1.0, 0.0],
            ],
            &[ObjectiveDirection::Minimise; 2],
            None,
        );
        set(
            &mut front,
            &[vec![0.0, 1.0], vec![1.0, 0.0]],
            &[0.5, 0.5],
            0.0,
        );
        // ranks to point 1: 1,2,3,4,5; to point 2: 5,4,3,2,1
        assert_eq!(distances(&front), vec![1.0, 2.0, 3.0, 2.0, 1.0]);
    }

    #[test]
    /// Only one solution in an epsilon-group is kept, the others get the largest distance.
    fn test_epsilon_clearing() {
        let mut front = individuals_from_obj_values_dummy(
            &[
                vec![0.0, 1.0],
                vec![0.001, 0.999],
                vec![0.002, 0.998],
                vec![1.0, 0.0],
            ],
            &[ObjectiveDirection::Minimise; 2],
            None,
        );
        set(&mut front, &[vec![0.0, 1.0]], &[0.5, 0.5], 0.01);
        let d = distances(&front);
        // the first three are within ε of each other (normalised sum ≤ 0.004). One of
        // them, picked at random from the shuffled order, keeps its rank. The other
        // two get f64::MAX, so count is 2.
        assert_eq!(d[..3].iter().filter(|v| **v == f64::MAX).count(), 2);
        // [1,0] is far from the first three points so it keeps its rank of 4
        assert_eq!(d[3], 4.0);
    }

    #[test]
    /// The weights bias the ranking towards the solution closest in the most weighted objective.
    fn test_weights() {
        let mut front = individuals_from_obj_values_dummy(
            &[vec![0.55, 0.9], vec![0.9, 0.55]],
            &[ObjectiveDirection::Minimise; 2],
            None,
        );
        // the first solution is close in f1, the second in f2
        set(&mut front, &[vec![0.5, 0.5]], &[0.99, 0.01], 0.0);
        assert_eq!(distances(&front), vec![1.0, 2.0]);
        set(&mut front, &[vec![0.5, 0.5]], &[0.01, 0.99], 0.0);
        assert_eq!(distances(&front), vec![2.0, 1.0]);
    }

    #[test]
    /// The reference point of a maximised objective is compared with the stored
    /// (negated) value.
    fn test_maximised_objective() {
        // stored values are -2 and -10 for objective values 2 and 10
        let mut front = individuals_from_obj_values_dummy(
            &[vec![2.0], vec![10.0]],
            &[ObjectiveDirection::Maximise],
            None,
        );
        set(&mut front, &[vec![-9.0]], &[1.0], 0.0);
        assert_eq!(distances(&front), vec![2.0, 1.0]);
    }

    /// Helper to build [`RNSGA2Arg`].
    fn args(reference_points: Vec<Vec<f64>>, epsilon: f64, weights: Option<Vec<f64>>) -> RNSGA2Arg {
        RNSGA2Arg {
            number_of_individuals: 10,
            reference_points,
            epsilon,
            weights,
            stopping_condition: StoppingCondition::MaxGeneration(10),
            crossover_operator_options: None,
            mutation_operator_options: None,
            threads: NumThreads::Off,
            export_history: None,
            resume_from_file: None,
            seed: Some(1),
        }
    }

    #[test]
    /// Test when the algorithm options are not valid.
    fn test_invalid_args() {
        let p = || Arc::new(ZTD1Problem::create(3).unwrap());
        assert!(RNSGA2::new(p(), args(vec![], 0.01, None)).is_err());
        assert!(RNSGA2::new(p(), args(vec![vec![0.1]], 0.01, None)).is_err());
        assert!(RNSGA2::new(p(), args(vec![vec![0.1, 0.1]], -0.01, None)).is_err());
        assert!(RNSGA2::new(p(), args(vec![vec![0.1, 0.1]], 0.01, Some(vec![1.0]))).is_err());
        assert!(RNSGA2::new(p(), args(vec![vec![0.1, 0.1]], 0.01, Some(vec![1.0, 0.0]))).is_err());
        assert!(RNSGA2::new(p(), args(vec![vec![0.1, 0.1]], 0.01, None)).is_ok());
    }
}

/// The test problems from Section 5 of Deb and Sundar (2006), with the paper's settings.
#[cfg(test)]
mod test_problems {
    use std::sync::Arc;

    use crate::algorithms::{Algorithm, NumThreads, RNSGA2Arg, StoppingCondition, RNSGA2};
    use crate::core::builtin_problems::{DTLZ2Problem, ZTD1Problem, ZTD2Problem, ZTD3Problem};
    use crate::core::test_utils::{
        assert_optimal_variables, check_exact_value, check_value_in_range,
    };
    use crate::core::{Individual, Problem};
    use crate::operators::{PolynomialMutationArgs, SimulatedBinaryCrossoverArgs};
    use crate::utils::{get_pareto_constrained_dominance, PreferredSolution};

    /// Run R-NSGA2 with the paper's settings and return the final individuals.
    fn run(
        problem: Problem,
        reference_points: Vec<Vec<f64>>,
        epsilon: f64,
        weights: Option<Vec<f64>>,
    ) -> Vec<Individual> {
        let args = RNSGA2Arg {
            number_of_individuals: 100,
            reference_points,
            epsilon,
            weights,
            stopping_condition: StoppingCondition::MaxGeneration(500),
            crossover_operator_options: Some(SimulatedBinaryCrossoverArgs {
                distribution_index: 10.0,
                ..SimulatedBinaryCrossoverArgs::default()
            }),
            mutation_operator_options: Some(PolynomialMutationArgs::default(&problem)),
            threads: NumThreads::Off,
            export_history: None,
            resume_from_file: None,
            seed: Some(1),
        };
        let mut algo = RNSGA2::new(Arc::new(problem), args).unwrap();
        algo.run().unwrap();
        algo.get_results().individuals
    }

    const BOUND_TOL: f64 = 1.0 / 1000.0;
    const LOOSE_BOUND_TOL: f64 = 0.1;

    /// Check a variable is in the 0-1 range
    fn check_in_0_1_range(var_name: &str, individuals: &[Individual]) {
        let x_bounds = 0.0 - BOUND_TOL..1.0 + BOUND_TOL;
        let var_values: Vec<f64> = individuals
            .iter()
            .map(|i| i.get_variable_value(var_name).unwrap().as_real().unwrap())
            .collect();
        let invalid_values = check_value_in_range(&var_values, &x_bounds);
        if !invalid_values.is_empty() {
            panic!(
                "Some X{var_name} variables are outside the bounds: {:?}",
                invalid_values
            );
        }
    }

    /// Check that the objectives of each solution are within `tol` (Euclidean distance) of the
    /// point on the DTLZ2 front (the unit sphere) closest to one of the `ref_points`, which is
    /// `z / |z|`, and that every reference point has at least one solution.
    fn assert_dtlz2_near_ref_points(individuals: &[Individual], ref_points: &[Vec<f64>], tol: f64) {
        let targets: Vec<Vec<f64>> = ref_points
            .iter()
            .map(|z| {
                let norm = z.iter().map(|v| v * v).sum::<f64>().sqrt();
                z.iter().map(|v| v / norm).collect()
            })
            .collect();
        let mut count = vec![0; targets.len()];
        for ind in individuals {
            let f = ind.get_objective_values().unwrap();
            let (ti, d) = targets
                .iter()
                .map(|t| {
                    t.iter()
                        .zip(&f)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            assert!(
                d <= tol,
                "Solution {f:?} is {d} away from {:?}, the closest front point to {:?}",
                targets[ti],
                ref_points[ti]
            );
            count[ti] += 1;
        }
        for (z, c) in ref_points.iter().zip(count) {
            assert!(c > 0, "No solution found near the reference point {z:?}");
        }
    }

    #[test]
    /// Section 5.1.1, Figure 2: ZDT1 with two reference points and different epsilon. The
    /// spread of the solutions increases with epsilon.
    fn test_zdt1_epsilon() {
        let ref_points = vec![vec![0.2, 0.4], vec![0.8, 0.4]];
        let num_vars = 30;
        for eps in [0.0001, 0.001, 0.005, 0.01] {
            let individuals = run(
                ZTD1Problem::create(num_vars).unwrap(),
                ref_points.clone(),
                eps,
                None,
            );
            // x1 in [0, 1] and x2 to x30 = 0
            check_in_0_1_range("x1", &individuals);
            assert_optimal_variables(
                &individuals,
                2..=num_vars,
                0.0,
                (BOUND_TOL, LOOSE_BOUND_TOL),
                4,
            );
        }
    }

    #[test]
    /// Section 5.1.1, Figure 3: ZDT1 with five reference points.
    fn test_zdt1_reference_points() {
        let ref_points = vec![
            vec![0.1, 0.6],
            vec![0.3, 0.6],
            vec![0.45, 0.2],
            vec![0.7, 0.2],
            vec![0.9, 0.0],
        ];
        let num_vars = 30;
        let individuals = run(
            ZTD1Problem::create(num_vars).unwrap(),
            ref_points.clone(),
            0.001,
            None,
        );
        // x1 in [0, 1] and x2 to x30 = 0
        check_in_0_1_range("x1", &individuals);
        assert_optimal_variables(
            &individuals,
            2..=num_vars,
            0.0,
            (BOUND_TOL, LOOSE_BOUND_TOL),
            1,
        );
    }

    #[test]
    /// Section 5.1.1, Figure 4: ZDT1 with one reference point and different weights. More
    /// weight on f2 moves the solutions to lower f2 (higher f1).
    fn test_zdt1_weights() {
        let ref_point = vec![0.3, 0.3];
        let num_vars = 30;
        for w in [[0.8, 0.2], [0.5, 0.5], [0.2, 0.8]] {
            let individuals = run(
                ZTD1Problem::create(num_vars).unwrap(),
                vec![ref_point.clone()],
                0.001,
                Some(w.to_vec()),
            );
            // x1 in [0, 1] and x2 to x30 = 0
            check_in_0_1_range("x1", &individuals);
            assert_optimal_variables(
                &individuals,
                2..=num_vars,
                0.0,
                (BOUND_TOL, LOOSE_BOUND_TOL),
                2,
            );
        }
    }

    #[test]
    /// Section 5.1.2, Figure 5: ZDT2 (non-convex front) with three reference points.
    fn test_zdt2() {
        let ref_points = vec![vec![0.1, 0.8], vec![0.6, 1.0], vec![0.8, 0.2]];
        let num_vars = 30;
        let individuals = run(
            ZTD2Problem::create(num_vars).unwrap(),
            ref_points,
            0.001,
            None,
        );
        // x1 in [0, 1] and x2 to x30 = 0
        check_in_0_1_range("x1", &individuals);
        assert_optimal_variables(
            &individuals,
            2..=num_vars,
            0.0,
            (BOUND_TOL, LOOSE_BOUND_TOL),
            0,
        );
    }

    #[test]
    /// Section 5.1.3, Figure 6: ZDT3 (disconnected front) with three reference points. Some
    /// non Pareto-optimal solutions may be found (like solution A in the paper).
    fn test_zdt3() {
        let ref_points = vec![vec![0.1, 0.6], vec![0.4, -0.2], vec![0.7, -0.2]];
        let num_vars = 30;

        let individuals = run(
            ZTD3Problem::create(num_vars).unwrap(),
            ref_points.clone(),
            0.001,
            None,
        );
        // x1 in [0, 1] and x2 to x30 = 0
        check_in_0_1_range("x1", &individuals);
        assert_optimal_variables(
            &individuals,
            2..=num_vars,
            0.0,
            (BOUND_TOL, LOOSE_BOUND_TOL),
            1,
        );
        // check non-domination
        for a in &individuals {
            for b in &individuals {
                assert_eq!(
                    get_pareto_constrained_dominance(a, b, None).unwrap(),
                    PreferredSolution::MutuallyPreferred,
                    "{:?} dominates or is dominated by{:?}",
                    a.get_objective_values(),
                    b.get_objective_values()
                );
            }
        }
    }

    #[test]
    /// Section 5.2, Figure 7: 3-objective DTLZ2 with two reference points.
    fn test_dtlz2_3obj() {
        let ref_points = vec![vec![0.2, 0.2, 0.6], vec![0.8, 0.6, 0.8]];
        let num_vars = 11;
        let individuals = run(
            DTLZ2Problem::create(num_vars, 3).unwrap(),
            ref_points.clone(),
            0.01,
            None,
        );
        // the objectives are near the point on the sphere closest to each reference point
        assert_dtlz2_near_ref_points(&individuals, &ref_points, 0.12);
        // X3 to X11 (x_M) are 0.5 to get the Pareto front (i.e. the unit sphere)
        assert_optimal_variables(&individuals, 3..=num_vars, 0.5, (0.05, 0.12), 52);
    }

    #[test]
    /// Section 5.3, Figure 8: 5-objective DTLZ2 with two reference points.
    fn test_dtlz2_5obj() {
        let ref_points = vec![vec![0.5; 5], vec![0.2, 0.2, 0.2, 0.2, 0.8]];
        let num_vars = 14;
        let individuals = run(
            DTLZ2Problem::create(num_vars, 5).unwrap(),
            ref_points.clone(),
            0.01,
            None,
        );
        assert_dtlz2_near_ref_points(&individuals, &ref_points, 0.12);
        // check sum of objectives
        let front_sum: Vec<f64> = individuals
            .iter()
            .map(|individual| {
                individual
                    .get_objective_values()
                    .unwrap()
                    .iter()
                    .map(|o| o * o)
                    .sum()
            })
            .collect();
        // The paper finds sum f_i^2 up to 1.044, so the solutions do not fully converge,
        // here we use 1.07 as solutions depend on seed
        let allowed_range = 1.000..1.07;
        let not_used_range = 0.9..1.1;
        let (outside, range, b_type) =
            check_exact_value(&front_sum, &allowed_range, &not_used_range, 0);
        assert!(
            outside.is_empty(),
            "Found {} front sum values ({outside:?}) outside the {b_type} bounds {range:?}",
            outside.len()
        );
    }
}
