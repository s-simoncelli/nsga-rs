use rand::prelude::IndexedRandom;
use rand::{Rng, RngCore};
use rand_distr::{Distribution, Normal};

use nalgebra::{DMatrix, DVector};

use serde::{Deserialize, Serialize};

#[cfg(feature = "python")]
use pyo3::prelude::*;

use crate::core::{Individual, OError, VariableType, VariableValue};

/// Struct containing the offsprings from the crossover operation.
#[derive(Debug)]
pub struct CrossoverChildren {
    /// The first generated child.
    pub child1: Individual,
    /// The second generated child.
    pub child2: Individual,
}

/// Trait to define a crossover operator to generate a new child by recombining the genetic
/// material of two parents.
pub trait Crossover {
    /// Generate two children from their parents.
    ///
    /// # Arguments
    ///
    /// * `parents`: The parents to use for mating. Each operator requires a specific number of
    ///    parents and returns an error if a different number is given.
    /// * `rng`: The random number generator.
    ///
    /// returns: `Result<CrossoverChildren, OError>`.
    fn generate_offsprings(
        &self,
        parents: &[Individual],
        rng: &mut dyn RngCore,
    ) -> Result<CrossoverChildren, OError>;

    /// Return an error if the number of parents given to a crossover operator is not the expected one.
    ///
    /// # Arguments
    ///
    /// * `operator`: The operator name to use in the error.
    /// * `parents`: The parents.
    /// * `expected`: The number of parents the operator requires.
    ///
    /// returns: `Result<(), OError>`
    fn check_number_of_parents(
        operator: &str,
        parents: &[Individual],
        expected: usize,
    ) -> Result<(), OError> {
        if parents.len() != expected {
            return Err(OError::CrossoverOperator(
                operator.to_string(),
                format!(
                    "The operator requires {expected} parents, but {} were given",
                    parents.len()
                ),
            ));
        }
        Ok(())
    }
}

/// Truncation procedure for integers (Deep et al., 2009): a value with a fractional part
/// becomes its floor or ceiling with a probability of 0.5; a whole number is kept as is.
///
/// # Arguments
///
/// * `value`: The real value from the crossover.
/// * `rng`: The random number generator reference.
///
/// returns: `i64`
fn truncate_integer(value: f64, rng: &mut dyn RngCore) -> i64 {
    let floor = value.floor();
    if value > floor && rng.random_range(0.0..=1.0) < 0.5 {
        floor as i64 + 1
    } else {
        floor as i64
    }
}

/// Input arguments for [`SimulatedBinaryCrossover`].
#[cfg_attr(feature = "python", pyclass(get_all, from_py_object))]
#[derive(Serialize, Deserialize, Clone)]
pub struct SimulatedBinaryCrossoverArgs {
    /// The distribution index for crossover (this is the eta_c in the paper). This directly
    /// control the spread of children. If a large value is selected, the resulting children will
    /// have a higher probability of being close to their parents; a small value generates distant
    /// offsprings.
    pub distribution_index: f64,
    /// The probability that the parents participate in the crossover. If 1.0, the parents always
    /// participate in the crossover.
    pub crossover_probability: f64,
    /// The probability that a variable belonging to both parents is used in the crossover. The
    /// paper uses 0.5, meaning that  each variable in a solution has a 50% chance of changing its
    /// value.
    pub variable_probability: f64,
}

impl Default for SimulatedBinaryCrossoverArgs {
    /// Default parameters for the Simulated Binary Crossover (SBX) with a distribution index of
    /// 15, crossover probability of `1` and variable probability of `0.5`.
    fn default() -> Self {
        Self {
            distribution_index: 15.0,
            crossover_probability: 1.0,
            variable_probability: 0.5,
        }
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl SimulatedBinaryCrossoverArgs {
    #[new]
    #[pyo3(signature = (distribution_index=None, crossover_probability=None, variable_probability=None))]
    fn new(
        distribution_index: Option<f64>,
        crossover_probability: Option<f64>,
        variable_probability: Option<f64>,
    ) -> Self {
        let defaults = SimulatedBinaryCrossoverArgs::default();
        SimulatedBinaryCrossoverArgs {
            distribution_index: distribution_index.unwrap_or(defaults.distribution_index),
            crossover_probability: crossover_probability.unwrap_or(defaults.crossover_probability),
            variable_probability: variable_probability.unwrap_or(defaults.variable_probability),
        }
    }

    pub fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "SimulatedBinaryCrossoverArgs(distribution_index={}, crossover_probability={}, variable_probability={})",
            self.distribution_index, self.crossover_probability, self.variable_probability
        ))
    }

    fn __str__(&self) -> String {
        self.__repr__().unwrap()
    }
}

/// Simulated Binary Crossover (SBX) operator for bounded real or integer variables.
///
/// Implemented based on:
/// > Kalyanmoy Deb, Karthik Sindhya, and Tatsuya Okabe. 2007. Self-adaptive
/// > simulated binary crossover for real-parameter optimization. In Proceedings of the 9th annual
/// > conference on Genetic and evolutionary computation (GECCO '07). Association for Computing
/// > Machinery, New York, NY, USA, 1187–1194. <https://doi.org/10.1145/1276958.1277190>
///
/// and
/// > the C implementation available at <https://gist.github.com/Tiagoperes/1779d5f1c89bae0cfdb87b1960bba36d>
/// > to account for bounded variables.
///
/// See: <https://doi.org/10.1145/1276958.1277190>,
/// full text available at <https://content.wolfram.com/sites/13/2018/02/09-2-2.pdf>. An alternative
/// shorter description of the algorithm is available in [Deb et al. (2007)](https://www.researchgate.net/publication/220742263_Self-adaptive_simulated_binary_crossover_for_real-parameter_optimization).
///
/// # Integer support
/// Since the original method does not provide support for integer variables, this has been added by
/// using the approach proposed in:
/// > Deep, Kusum & Singh, Krishna & Kansal, M. & Mohan, Chander. (2009). A real coded genetic
/// > algorithm for solving integer and mixed integer optimization problems. Applied Mathematics
/// > and Computation. 212. 505-518. 10.1016/j.amc.2009.02.044.
///
/// See the truncation procedure in section 2.4 in the [full text](https://www.researchgate.net/publication/220557819_A_real_coded_genetic_algorithm_for_solving_integer_and_mixed_integer_optimization_problems),
/// where a probability of `0.5` is applied to ensure randomness in the integer crossover.
///
/// # Example
///
/// ```
/// use std::error::Error;
/// use nsga_rs::core::{BoundedNumber, Individual, Problem, VariableType, VariableValue,
/// Objective, Constraint, ObjectiveDirection, RelationalOperator, EvaluationResult, Evaluator};
/// use nsga_rs::operators::{Crossover, SimulatedBinaryCrossover, SimulatedBinaryCrossoverArgs};
/// use std::sync::Arc;
/// use rand_chacha::ChaCha8Rng;
/// use rand::SeedableRng;
///
/// fn main() -> Result<(), Box<dyn Error>> {
///     // create a new one-variable problem
///     let objectives = vec![Objective::new("obj1", ObjectiveDirection::Minimise)];
///     let variables = vec![VariableType::Real(BoundedNumber::new("var1", 0.0, 1000.0)?)];
///     let constraints = vec![Constraint::new("c1", RelationalOperator::EqualTo, 1.0)];
///
///     // dummy evaluator function
///     #[derive(Debug)]
///     struct UserEvaluator;
///     impl Evaluator for UserEvaluator {
///         fn evaluate(&self, _: &Individual) -> Result<EvaluationResult, Box<dyn Error>> {
///             Ok(EvaluationResult {
///                 constraints: Default::default(),
///                 objectives: Default::default(),
///             })
///         }
///     }
///     let problem = Arc::new(Problem::new(objectives, variables, Some(constraints), Box::new(UserEvaluator))?);
///
///     // add new individuals
///     let mut a = Individual::new(problem.clone());
///     a.update_variable("var1", VariableValue::Real(0.2))?;
///     let mut b = Individual::new(problem.clone());
///     b.update_variable("var1", VariableValue::Real(0.8))?;
///
///     // crossover
///     let parameters = SimulatedBinaryCrossoverArgs {
///         distribution_index: 1.0,
///         crossover_probability:1.0,
///         variable_probability:0.5
///     };
///     let sbx = SimulatedBinaryCrossover::new(parameters)?;
///     let mut rng = ChaCha8Rng::from_seed(Default::default());
///     let out = sbx.generate_offsprings(&[a, b], &mut rng)?;
///     println!("{} - {}", out.child1, out.child2);
///     Ok(())
/// }
/// ```
pub struct SimulatedBinaryCrossover {
    /// The distribution index for crossover. This is the eta_c in the paper.
    distribution_index: f64,
    /// The probability that the parents participate in the crossover. If 1.0, the parents always
    /// participate in the crossover.
    crossover_probability: f64,
    /// The probability that a variable belonging to both parents is used in the crossover.
    variable_probability: f64,
}

impl SimulatedBinaryCrossover {
    /// Initialise the Simulated Binary Crossover (SBX) operator for bounded real and integer
    /// variables.
    ///
    /// # Arguments
    ///
    /// * `args.`: The operator input parameters. See [`SimulatedBinaryCrossoverArgs`] for a detail
    ///    explanation of the parameters.
    ///
    /// returns: `Result<SBX, OError>`
    pub fn new(args: SimulatedBinaryCrossoverArgs) -> Result<Self, OError> {
        if args.distribution_index < 0.0 {
            return Err(OError::CrossoverOperator(
                "SBX".to_string(),
                format!(
                    "The distribution index {} must be a positive number",
                    args.distribution_index
                ),
            ));
        }
        if !(0.0..=1.0).contains(&args.crossover_probability) {
            return Err(OError::CrossoverOperator(
                "SBX".to_string(),
                format!(
                    "The crossover probability {} must be a number between 0 and 1",
                    args.crossover_probability
                ),
            ));
        }
        if !(0.0..=1.0).contains(&args.variable_probability) {
            return Err(OError::CrossoverOperator(
                "SBX".to_string(),
                format!(
                    "The variable probability {} must be a number between 0 and 1",
                    args.variable_probability
                ),
            ));
        }

        Ok(Self {
            distribution_index: args.distribution_index,
            variable_probability: args.variable_probability,
            crossover_probability: args.crossover_probability,
        })
    }

    /// Perform the crossover for two real variables from two parents.
    ///
    /// # Arguments
    ///
    /// * `v1`: The real variable value from the first parent.
    /// * `v2`: The real variable value from the first parent.
    /// * `y_lower`: The variable lower bound.
    /// * `y_upper`: The variable lower bound.
    /// * `rng`: The random number generator reference.
    ///
    /// returns: `Option<(f64, f64)>`. This return two value pairs to assign to the children being
    /// created during the crossover. If the difference between the two parent's value is too small
    /// `None` is returned and no crossover is performed.
    fn crossover_variables(
        &self,
        v1: f64,
        v2: f64,
        y_lower: f64,
        y_upper: f64,
        rng: &mut dyn RngCore,
    ) -> Option<(f64, f64)> {
        // do not perform crossover if variables have the same value
        if f64::abs(v1 - v2) < f64::EPSILON {
            return None;
        }

        // get the lowest value between the two parent
        let (y1, y2) = if v1 < v2 { (v1, v2) } else { (v2, v1) };
        let delta_y = y2 - y1;
        let prob = rng.random_range(0.0..=1.0);

        // first child
        let beta = 1.0 + (2.0 * (y1 - y_lower) / delta_y);
        let alpha = 2.0 - f64::powf(beta, -(self.distribution_index + 1.0));
        let mut new_v1 = 0.5 * ((y1 + y2) - self.betaq(prob, alpha) * delta_y);
        // make sure value is within bounds
        new_v1 = f64::min(f64::max(new_v1, y_lower), y_upper);

        // second child
        let beta = 1.0 + (2.0 * (y_upper - y2) / delta_y);
        let alpha = 2.0 - f64::powf(beta, -(self.distribution_index + 1.0));
        let mut new_v2 = 0.5 * ((y1 + y2) + self.betaq(prob, alpha) * delta_y);
        // make sure value is within bounds
        new_v2 = f64::min(f64::max(new_v2, y_lower), y_upper);

        // randomly swap the values
        if matches!([0, 1].choose(rng).unwrap(), 0) {
            (new_v1, new_v2) = (new_v2, new_v1);
        }
        Some((new_v1, new_v2))
    }

    /// Calculate the betaq coefficient.
    ///
    /// # Arguments
    ///
    /// * `prob`: The probability.
    /// * `alpha`: The alpha coefficient.
    ///
    /// returns: `f64`
    fn betaq(&self, prob: f64, alpha: f64) -> f64 {
        if prob <= (1.0 / alpha) {
            f64::powf(prob * alpha, 1.0 / (self.distribution_index + 1.0))
        } else {
            f64::powf(
                1.0 / (2.0 - prob * alpha),
                1.0 / (self.distribution_index + 1.0),
            )
        }
    }
}

impl Crossover for SimulatedBinaryCrossover {
    fn generate_offsprings(
        &self,
        parents: &[Individual],
        rng: &mut dyn RngCore,
    ) -> Result<CrossoverChildren, OError> {
        Self::check_number_of_parents("SBX", parents, 2)?;
        let (parent1, parent2) = (&parents[0], &parents[1]);
        let mut child1 = parent1.clone_variables();
        let mut child2 = parent2.clone_variables();
        let problem = parent1.problem();

        // return error if variable is not a number
        if !problem
            .variables()
            .iter()
            .all(|(_, v)| v.is_real() | v.is_integer())
        {
            return Err(OError::CrossoverOperator(
                "SBX".to_string(),
                "The SBX operator only works with real or integer variables".to_string(),
            ));
        }

        // do not apply crossover if probability is not reached
        if rng.random_range(0.0..=1.0) <= self.crossover_probability {
            for (var_name, var_type) in problem.variables() {
                // each variable in a solution has a `self.variable_probability` chance of changing
                // its value
                if rng.random_range(0.0..=1.0) > self.variable_probability {
                    continue;
                }

                // do not process non-number variables
                let v1 = parent1.get_variable_value(&var_name)?;
                let v2 = parent2.get_variable_value(&var_name)?;
                if let (VariableValue::Real(v1), VariableValue::Real(v2), VariableType::Real(vt)) =
                    (v1, v2, &var_type)
                {
                    let (y_lower, y_upper) = vt.bounds();
                    match self.crossover_variables(*v1, *v2, y_lower, y_upper, rng) {
                        None => continue,
                        Some((new_v1, new_v2)) => {
                            // update the children
                            child1.update_variable(&var_name, VariableValue::Real(new_v1))?;
                            child2.update_variable(&var_name, VariableValue::Real(new_v2))?;
                        }
                    };
                } else if let (
                    VariableValue::Integer(v1),
                    VariableValue::Integer(v2),
                    VariableType::Integer(vt),
                ) = (v1, v2, var_type)
                {
                    let (y_lower, y_upper) = vt.bounds();
                    match self.crossover_variables(
                        *v1 as f64,
                        *v2 as f64,
                        y_lower as f64,
                        y_upper as f64,
                        rng,
                    ) {
                        None => continue,
                        Some((new_v1, new_v2)) => {
                            let new_v1 = truncate_integer(new_v1, rng);
                            let new_v2 = truncate_integer(new_v2, rng);

                            // update the children
                            child1.update_variable(&var_name, VariableValue::Integer(new_v1))?;
                            child2.update_variable(&var_name, VariableValue::Integer(new_v2))?;
                        }
                    };
                }
            }
        }

        Ok(CrossoverChildren { child1, child2 })
    }
}

/// Unimodal Normal Distribution Crossover (UNDX) operator to generate children from the
/// three parents with a multivariate normal distribution. Implemented based on:
///
/// > Kita, I. Ono, S. Kobayashi: “Theoretical Analysis of the Unimodal Normal
/// > Distribution Crossover for Real- coded Genetic Algorithms,” SICE System/Information.
/// > Vol. E-2 No.1 (2002)
///
/// See: <https://www.sice.jp/e-trans/papers/E2-21.pdf>
///
/// # Bounded and integer variables
/// The paper assumes an unbounded real search space (Sec. 2.1, p.188) and leaves discrete search
/// spaces to future work (Sec. 5, p.193). This implementation adds:
///  - scaling of each variable to [0, 1] using its bounds before applying the crossover, because
///    the distribution of the children is sensitive to the scaling of the coordinate system
///    (Sec. 4, p.193);
///  - clamping of the children to the variable bounds;
///  - the integer truncation procedure used by [`SimulatedBinaryCrossover`].
///
/// The operator requires three parents and generates two children with two independent draws
/// of Eq. (4).
pub struct UnimodalNormalDistributionCrossover {
    /// The number of problem variables (`n` in Eq. 6 of the paper).
    number_of_variables: usize,
    /// The variance of the normal distribution (sigma-squared xi) for the `xi` random number in
    /// Eq. 4 of the paper.
    sigma_xi: f64,
    /// The variance of the normal distribution (sigma-squared eta) for the `n-1` `eta` random
    /// numbers in Eq. 4 of the paper.
    sigma_eta: f64,
}

impl UnimodalNormalDistributionCrossover {
    /// Build the UNDX operator.
    ///
    /// # Arguments:
    ///
    /// * `number_of_variables`: The number of problem variables (n in Eq. 6 of the paper).
    /// * `sigma_xi`: The variance of the normal distribution (sigma-squared xi) for the xi random
    ///   number in Eq. 4 of the paper. Defaults to `1/4` (Eq. 5, p.188).
    /// * `sigma_eta`: The variance of the normal distribution (sigma-squared eta) for the n-1 eta
    ///   random numbers in Eq. 4 of the paper. Defaults to `0.35^2/n` (Eq. 6, p.188).
    ///
    /// returns: `Result<Self, OError>`
    pub fn new(
        number_of_variables: usize,
        sigma_xi: Option<f64>,
        sigma_eta: Option<f64>,
    ) -> Result<Self, OError> {
        if number_of_variables == 0 {
            return Err(OError::CrossoverOperator(
                "UNDX".to_string(),
                "The number of variables must be at least 1".to_string(),
            ));
        }
        // recommended values by Ono et al. (Eq. 5 and 6, p.188), where n is the dimension of
        // the search space
        let sigma_xi = sigma_xi.unwrap_or(1.0 / 4.0);
        let sigma_eta = sigma_eta.unwrap_or(0.35_f64.powi(2) / (number_of_variables as f64));
        for (name, value) in [("sigma_xi", sigma_xi), ("sigma_eta", sigma_eta)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(OError::CrossoverOperator(
                    "UNDX".to_string(),
                    format!("The variance {name} ({value}) must be a positive number"),
                ));
            }
        }

        Ok(Self {
            number_of_variables,
            sigma_xi,
            sigma_eta,
        })
    }

    /// Build the normalised orthogonal bases e_i (i = 1, ..., n-1) that span the secondary
    /// search space, the subspace orthogonal to the primary search direction (Sec. 2.1, p.188).
    /// The bases are obtained from the QR decomposition of the identity matrix whose first column
    /// is replaced by the unit vector of the primary search direction.
    ///
    /// # Arguments
    ///
    /// * `u`: The unit vector of the primary search direction (d/|d|).
    ///
    /// returns: `Vec<DVector<f64>>`
    fn secondary_search_space_basis(u: &DVector<f64>) -> Vec<DVector<f64>> {
        let n = u.len();
        let mut a = DMatrix::<f64>::identity(n, n);
        a.set_column(0, u);
        let q = a.qr().q();
        q.columns(1, n - 1)
            .column_iter()
            .map(|c| c.into_owned())
            .collect()
    }

    /// Generate a child with Eq. 4 (p.188):
    /// `x_c = x_p + xi * d + sum_{i=1}^{n-1} eta_i * e_i * D`.
    ///
    /// # Arguments
    ///
    /// * `x_p`: The midpoint of parents 1 and 2 (Eq. 1).
    /// * `d`: The difference vector of parents 1 and 2 or primary search direction (Eq. 2).
    /// * `big_d`: The distance between parent 3 and the line connecting parents 1 and 2 (Eq. 3).
    /// * `basis`: The orthogonal bases e_i of the secondary search space.
    /// * `rng`: The random number generator reference.
    ///
    /// returns: `Result<DVector<f64>, OError>`
    fn sample_child(
        &self,
        x_p: &DVector<f64>,
        d: &DVector<f64>,
        big_d: f64,
        basis: &[DVector<f64>],
        rng: &mut dyn RngCore,
    ) -> Result<DVector<f64>, OError> {
        let to_error = |e: rand_distr::NormalError| {
            OError::CrossoverOperator("UNDX".to_string(), e.to_string())
        };
        // xi follows N(0, sigma_xi^2) and the eta_i follow N(0, sigma_eta^2) (p.188). The
        // struct fields are the variances, while `Normal` wants the standard deviations.
        let xi = Normal::new(0.0, self.sigma_xi.sqrt()).map_err(to_error)?;
        let eta = Normal::new(0.0, self.sigma_eta.sqrt()).map_err(to_error)?;

        // parallel component
        let mut x_c = x_p + d * xi.sample(rng);
        // normal components
        for e in basis {
            x_c += e * (eta.sample(rng) * big_d);
        }
        Ok(x_c)
    }
}

impl Crossover for UnimodalNormalDistributionCrossover {
    fn generate_offsprings(
        &self,
        parents: &[Individual],
        rng: &mut dyn RngCore,
    ) -> Result<CrossoverChildren, OError> {
        Self::check_number_of_parents("UNDX", parents, 3)?;
        let problem = parents[0].problem();
        let variables = problem.variables();
        if variables.len() != self.number_of_variables {
            return Err(OError::CrossoverOperator(
                "UNDX".to_string(),
                format!(
                    "The operator was built for {} variables, but the problem has {}",
                    self.number_of_variables,
                    variables.len()
                ),
            ));
        }

        // Real and integer variables are always bounded. The scaling below never divides
        // by zero as `BoundedNumber` ensures the upper bound is always greater then the
        // lower one
        let bounds = variables
            .iter()
            .map(|(_, var_type)| match var_type {
                VariableType::Real(vt) => Ok(vt.bounds()),
                VariableType::Integer(vt) => {
                    let (lower, upper) = vt.bounds();
                    // cast to f64 as the operator works with f64 only
                    Ok((lower as f64, upper as f64))
                }
                _ => Err(OError::CrossoverOperator(
                    "UNDX".to_string(),
                    "The UNDX operator only works with real or integer variables".to_string(),
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Scale each variable to [0, 1] using its bounds, because the distribution of the
        // children is sensitive to the scaling of the coordinate system (Sec. 4, p.193).
        let scaled_parents = parents
            .iter()
            .map(|parent| {
                let values = variables
                    .iter()
                    .zip(&bounds)
                    .map(|((var_name, _), (lower, upper))| {
                        let value = match parent.get_variable_value(var_name)? {
                            VariableValue::Integer(v) => *v as f64,
                            v => v.as_real()?,
                        };
                        Ok((value - lower) / (upper - lower))
                    })
                    .collect::<Result<Vec<f64>, OError>>()?;
                Ok(DVector::from_vec(values))
            })
            .collect::<Result<Vec<_>, OError>>()?;
        let (x_1, x_2, x_3) = (&scaled_parents[0], &scaled_parents[1], &scaled_parents[2]);

        // midpoint (Eq. 1) and difference vector (Eq. 2) of parents 1 and 2 (p.188)
        let x_p = (x_1 + x_2) * 0.5;
        let d = x_2 - x_1;

        // the primary search direction is undefined when parents 1 and 2 are the same
        let d_norm = d.norm();
        if d_norm < f64::EPSILON {
            return Ok(CrossoverChildren {
                child1: parents[0].clone_variables(),
                child2: parents[1].clone_variables(),
            });
        }
        let u = &d / d_norm;

        // Eq. 3 (Sec. 2.1, p.188) for distance D between parent 3 and the line
        // connecting parents 1 and 2
        let x3_x1 = x_3 - x_1;
        let x2_x1 = x_2 - x_1;
        let x3_x1_norm = x3_x1.norm();
        let big_d = if x3_x1.norm() == 0.0 {
            // if x3 = x1, x3_x1_norm is 0 and D is then NaN
            0.0
        } else {
            let cos = x3_x1.dot(&x2_x1) / (x3_x1_norm * x2_x1.norm());
            // in case D is small or cos rounds to > 1, sqrt would return NaN for negative difference
            x3_x1_norm * (1.0 - cos.powi(2)).max(0.0).sqrt()
        };

        let basis = Self::secondary_search_space_basis(&u);

        let make_child = |rng: &mut dyn RngCore| -> Result<Individual, OError> {
            let x_c = self.sample_child(&x_p, &d, big_d, &basis, rng)?;

            // Scale the child back to the variable bounds. The paper does not handle bounds
            // (Sec. 2.1, p.188), so values outside the bounds are clamped. Integers are
            // rounded with the same truncation procedure used in SBX.
            let mut child = parents[0].clone_variables();
            for (((var_name, var_type), (lower, upper)), x) in
                variables.iter().zip(&bounds).zip(x_c.iter())
            {
                let value = (lower + x * (upper - lower)).clamp(*lower, *upper);
                let value = match var_type {
                    VariableType::Integer(_) => {
                        VariableValue::Integer(truncate_integer(value, rng))
                    }
                    _ => VariableValue::Real(value),
                };
                child.update_variable(var_name, value)?;
            }
            Ok(child)
        };

        // return the two children from two independent draws of Eq. 4
        Ok(CrossoverChildren {
            child1: make_child(rng)?,
            child2: make_child(rng)?,
        })
    }
}

#[cfg(test)]
mod test {
    use std::sync::Arc;

    use crate::core::utils::{dummy_evaluator, get_rng};
    use crate::core::{
        BoundedNumber, Individual, Objective, ObjectiveDirection, Problem, VariableType,
        VariableValue,
    };
    use crate::utils::{mean, std};
    use nalgebra::DVector;

    use super::truncate_integer;
    use crate::operators::{
        Crossover, SimulatedBinaryCrossover, SimulatedBinaryCrossoverArgs,
        UnimodalNormalDistributionCrossover,
    };

    /// Problem with one real and one integer variable with different scales.
    fn mixed_problem() -> Arc<Problem> {
        let objectives = vec![Objective::new("obj1", ObjectiveDirection::Minimise)];
        let variables = vec![
            VariableType::Real(BoundedNumber::new("var1", 0.0, 1000.0).unwrap()),
            VariableType::Integer(BoundedNumber::new("var2", -10, 20).unwrap()),
        ];
        Arc::new(Problem::new(objectives, variables, None, dummy_evaluator()).unwrap())
    }

    /// Create an individual for [`mixed_problem`].
    fn mixed_individual(problem: &Arc<Problem>, var1: f64, var2: i64) -> Individual {
        let mut i = Individual::new(problem.clone());
        i.update_variable("var1", VariableValue::Real(var1))
            .unwrap();
        i.update_variable("var2", VariableValue::Integer(var2))
            .unwrap();
        i
    }

    #[test]
    /// Check that the input arguments to SBX operator are valid.
    fn test_new_sbx_panic() {
        assert!(SimulatedBinaryCrossover::new(SimulatedBinaryCrossoverArgs {
            distribution_index: -2.0,
            crossover_probability: 1.0,
            variable_probability: 0.5,
        })
        .is_err());
        assert!(SimulatedBinaryCrossover::new(SimulatedBinaryCrossoverArgs {
            distribution_index: 1.0,
            crossover_probability: 2.0,
            variable_probability: 0.5,
        })
        .is_err());
        assert!(SimulatedBinaryCrossover::new(SimulatedBinaryCrossoverArgs {
            distribution_index: 1.0,
            crossover_probability: 1.0,
            variable_probability: -0.5,
        })
        .is_err());
    }

    #[test]
    /// Check the integer truncation with negative, fractional and whole numbers.
    fn test_sbx_truncate_integer() {
        let mut rng = get_rng(Some(1));
        for _ in 0..100 {
            let v = truncate_integer(-2.3, &mut rng);
            assert!(v == -3 || v == -2, "got {v}");
            let v = truncate_integer(4.7, &mut rng);
            assert!(v == 4 || v == 5, "got {v}");
            assert_eq!(truncate_integer(5.0, &mut rng), 5);
            assert_eq!(truncate_integer(-10.0, &mut rng), -10);
        }
    }

    #[test]
    /// Test that the SBX operator generates variables
    fn test_sbx_crossover() {
        let objectives = vec![Objective::new("obj1", ObjectiveDirection::Minimise)];

        let variables = vec![
            VariableType::Real(BoundedNumber::new("var1", 0.0, 1000.0).unwrap()),
            VariableType::Integer(BoundedNumber::new("var2", -10, 20).unwrap()),
        ];

        let problem =
            Arc::new(Problem::new(objectives, variables, None, dummy_evaluator()).unwrap());

        // add new individuals
        let mut a = Individual::new(problem.clone());
        a.update_variable("var1", VariableValue::Real(0.2)).unwrap();
        a.update_variable("var2", VariableValue::Integer(0))
            .unwrap();
        let mut b = Individual::new(problem.clone());
        b.update_variable("var1", VariableValue::Real(0.8)).unwrap();
        b.update_variable("var2", VariableValue::Integer(3))
            .unwrap();

        // crossover
        let parameters = SimulatedBinaryCrossoverArgs {
            // ensure different variable value (with integers)
            distribution_index: 1.0,
            crossover_probability: 1.0,
            // always force crossover
            variable_probability: 1.0,
        };
        let sbx = SimulatedBinaryCrossover::new(parameters).unwrap();
        // seed to try reproducing test results
        let mut rng = get_rng(Some(20000));
        // SBX requires exactly two parents
        assert!(sbx
            .generate_offsprings(&[a.clone(), b.clone(), a.clone()], &mut rng)
            .is_err());
        let out = sbx.generate_offsprings(&[a, b], &mut rng).unwrap();

        // Crossover always performed because variable_probability is 1
        assert_ne!(
            *out.child1.get_variable_value("var1").unwrap(),
            VariableValue::Real(0.2)
        );
        assert_ne!(
            *out.child1.get_variable_value("var2").unwrap(),
            VariableValue::Integer(0)
        );
        assert_ne!(
            *out.child2.get_variable_value("var1").unwrap(),
            VariableValue::Real(0.8)
        );
        assert_ne!(
            *out.child2.get_variable_value("var2").unwrap(),
            VariableValue::Integer(3)
        );
    }

    #[test]
    /// Check the UNDX input arguments and the default variances (Eq. 5 and 6).
    fn test_new_undx() {
        let undx = UnimodalNormalDistributionCrossover::new(5, None, None).unwrap();
        assert_eq!(undx.sigma_xi, 0.25);
        assert_eq!(undx.sigma_eta, 0.35_f64.powi(2) / 5.0);

        assert!(UnimodalNormalDistributionCrossover::new(0, None, None).is_err());
        assert!(UnimodalNormalDistributionCrossover::new(2, Some(0.0), None).is_err());
        assert!(UnimodalNormalDistributionCrossover::new(2, None, Some(-1.0)).is_err());
        assert!(UnimodalNormalDistributionCrossover::new(2, Some(f64::NAN), None).is_err());
    }

    #[test]
    /// Check that the secondary search space basis is orthonormal and orthogonal to `d`.
    fn test_undx_secondary_search_space_basis() {
        for d in [
            vec![1.0, 2.0],
            vec![0.0, 0.0, 3.0],
            vec![1.0, -2.0, 0.5, 4.0, 0.1],
        ] {
            let d = DVector::from_vec(d);
            let u = &d / d.norm();
            let basis = UnimodalNormalDistributionCrossover::secondary_search_space_basis(&u);
            assert_eq!(basis.len(), d.len() - 1);
            for (i, e_i) in basis.iter().enumerate() {
                // |e_i| has length 1 so it is normalised
                assert!((e_i.norm() - 1.0).abs() < 1e-12);
                // e_i is perpendicular to u
                assert!(e_i.dot(&u).abs() < 1e-12);
                // any other component is perpendicular
                for e_j in basis.iter().skip(i + 1) {
                    assert!(e_i.dot(e_j).abs() < 1e-12);
                }
            }
        }
        // no secondary search space with one variable
        let u = DVector::from_vec(vec![1.0]);
        assert!(UnimodalNormalDistributionCrossover::secondary_search_space_basis(&u).is_empty());
    }

    #[test]
    /// Check the number of parents and that the children of a mixed-integer problem are within
    /// the bounds and reproducible.
    fn test_undx_crossover() {
        let problem = mixed_problem();
        let parents = [
            // parents have variables close to their bounds
            mixed_individual(&problem, 10.0, -8),
            mixed_individual(&problem, 900.0, 15),
            mixed_individual(&problem, 400.0, 19),
        ];
        let undx = UnimodalNormalDistributionCrossover::new(2, None, None).unwrap();

        let mut rng = get_rng(Some(1));
        assert!(undx.generate_offsprings(&parents[0..2], &mut rng).is_err());

        // operator built for a different number of variables
        let wrong_undx = UnimodalNormalDistributionCrossover::new(3, None, None).unwrap();
        assert!(wrong_undx.generate_offsprings(&parents, &mut rng).is_err());

        let generate_offspring_vars = |seed: u64| {
            let mut rng = get_rng(Some(seed));
            (0..20)
                .flat_map(|_| {
                    let out = undx.generate_offsprings(&parents, &mut rng).unwrap();
                    [out.child1, out.child2]
                })
                .map(|c| {
                    (
                        c.get_variable_value("var1").unwrap().as_real().unwrap(),
                        c.get_variable_value("var2").unwrap().as_integer().unwrap(),
                    )
                })
                .collect::<Vec<_>>()
        };

        // check child's variables stay inside the variable range [0, 1000] and [-10, 20]
        let children = generate_offspring_vars(10);
        for (var1, var2) in &children {
            assert!((0.0..=1000.0).contains(var1), "var1 = {var1}");
            assert!((-10..=20).contains(var2), "var2 = {var2}");
        }

        // children differ from each other and the same seed gives the same children
        assert!(children.windows(2).any(|w| w[0] != w[1]));
        assert_eq!(children, generate_offspring_vars(10));

        // identical parents 1 and 2 are returned unchanged
        let same = [parents[0].clone(), parents[0].clone(), parents[2].clone()];
        let out = undx.generate_offsprings(&same, &mut rng).unwrap();
        assert_eq!(
            out.child1.get_variable_values().unwrap(),
            parents[0].get_variable_values().unwrap()
        );
    }

    #[test]
    /// Check the statistics of the children with fixed parents (Sec. 2.2).
    fn test_undx_children_statistics() {
        // d = (0.2, 0, 0) and D = 0.1
        let parent_vars = [[0.4, 0.5, 0.5], [0.6, 0.5, 0.5], [0.5, 0.6, 0.5]];

        // define the problem
        let objectives = vec![Objective::new("obj1", ObjectiveDirection::Minimise)];
        let variables = (0..3)
            .map(|i| VariableType::Real(BoundedNumber::new(&format!("x{i}"), 0.0, 1.0).unwrap()))
            .collect();
        let problem =
            Arc::new(Problem::new(objectives, variables, None, dummy_evaluator()).unwrap());
        let individual = |x: [f64; 3]| {
            let mut i = Individual::new(problem.clone());
            for (k, v) in x.iter().enumerate() {
                i.update_variable(&format!("x{k}"), VariableValue::Real(*v))
                    .unwrap();
            }
            i
        };
        let parent_individuals = parent_vars.map(|p| individual(p));

        // generate the children
        let undx = UnimodalNormalDistributionCrossover::new(3, None, None).unwrap();
        let mut rng = get_rng(Some(3));
        let mut samples: Vec<Vec<f64>> = vec![Vec::new(); 3];
        for _ in 0..10000 {
            let out = undx
                .generate_offsprings(&parent_individuals, &mut rng)
                .unwrap();
            for child in [out.child1, out.child2] {
                for (k, s) in samples.iter_mut().enumerate() {
                    s.push(
                        child
                            .get_variable_value(&format!("x{k}"))
                            .unwrap()
                            .as_real()
                            .unwrap(),
                    );
                }
            }
        }

        // check offspring stats
        // variance of eq. 4 for each variable
        let expected_std = [
            (1.0_f64 / 4.0).sqrt() * 0.2,          // sigma_psi * d Eq. 5
            (0.35_f64.powi(2) / 3.0).sqrt() * 0.1, // sigma_eta  * D Eq. 6
            (0.35_f64.powi(2) / 3.0).sqrt() * 0.1, // sigma_eta  * D Eq. 6
        ];
        for k in 0..3 {
            // Eq.9 from the paper with E[x_c] = x_p - the offspring variable equals the
            // parents' mean.
            let found_mean = mean(&samples[k]);
            // x_p is the midpoint of parents 1 and 2 only (Eq. 1); parent 3 sets D only
            let expected_mean = mean(&[parent_vars[0][k], parent_vars[1][k]]);
            assert!(
                (found_mean - expected_mean).abs() < 0.0001,
                "mean x{k} {found_mean} but {expected_mean} was expected"
            );
            // standard deviation matches values from normal distribution scaled by distance
            let rel_err = (std(&samples[k]) - expected_std[k]).abs() / expected_std[k];
            assert!(rel_err < 0.03, "std x{k}: relative error {rel_err}");
        }
    }
}
