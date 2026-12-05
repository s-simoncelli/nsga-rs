use rand::prelude::IndexedRandom;
use rand::{Rng, RngCore};
use rand_distr::{Distribution, Normal};

use nalgebra::DVector;

use serde::{Deserialize, Serialize};

#[cfg(feature = "python")]
use pyo3::prelude::*;

use crate::core::{Individual, OError, VariableType, VariableValue};
use crate::utils::{centroid, orthogonal_component, orthonormal_basis};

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

/// The variable bounds and the parents' variables scaled to `[0, 1]` for [`ParentCentricCrossover`]
/// and [`UnimodalNormalDistributionCrossover`]. Used bu [`normalise_parents_vars`].
type ScaledParents = (Vec<(f64, f64)>, Vec<DVector<f64>>);

/// Take the parents' variables and normalise them to the `[0, 1]` range. This is used by the
/// [`ParentCentricCrossover`] and [`UnimodalNormalDistributionCrossover`] operators as the
/// distribution of the generated children is sensitive to the scaling of the coordinate
/// system (Kita et al., 2002, Sec. 4, p.193).
///
/// # Arguments
///
/// * `operator`: The operator name to use in the error.
/// * `parents`: The parents.
///
/// returns: `Result<ScaledParents, OError>`
fn normalise_parents_vars(operator: &str, parents: &[Individual]) -> Result<ScaledParents, OError> {
    let variables = parents[0].problem().variables();

    // Get the real and integer variable bounds.
    let bounds = variables
        .iter()
        .map(|(_, var_type)| match var_type {
            VariableType::Real(vt) => Ok(vt.bounds()),
            VariableType::Integer(vt) => {
                let (lower, upper) = vt.bounds();
                // cast to f64 as the operators work with f64 only
                Ok((lower as f64, upper as f64))
            }
            _ => Err(OError::CrossoverOperator(
                operator.to_string(),
                format!("The {operator} operator only works with real or integer variables"),
            )),
        })
        .collect::<Result<Vec<_>, _>>()?;

    // Normalise. The scaling never divides by zero as `BoundedNumber` ensures the upper
    // bound is always greater than the lower one.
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

    Ok((bounds, scaled_parents))
}

/// From a child with its variables bounded to `[0, 1]`, scale the variables back to the
/// original variable bounds. This also clamps any values outside the bounds as the papers
/// do not handle variable constraints. Integers are rounded with the same truncation
/// procedure used in [`SimulatedBinaryCrossover`]. This function updates the variables
/// stored in the `child` reference.
///
/// # Arguments
///
/// * `child`: The child whose variable need to be unscaled.
/// * `x`: The child's scaled variables.
/// * `bounds`: The variable bounds from [`normalise_parents_vars`].
/// * `rng`: The random number generator reference. This is used by [`truncate_integer`].
///
/// returns: `Result<Individual, OError>`
fn unnormalise_child(
    child: &Individual,
    x: &DVector<f64>,
    bounds: &[(f64, f64)],
    rng: &mut dyn RngCore,
) -> Result<Individual, OError> {
    let mut child = child.clone_variables();
    for (((var_name, var_type), (lower, upper)), x) in
        child.problem().variables().iter().zip(bounds).zip(x.iter())
    {
        let value = (lower + x * (upper - lower)).clamp(*lower, *upper);
        let value = match var_type {
            VariableType::Integer(_) => VariableValue::Integer(truncate_integer(value, rng)),
            _ => VariableValue::Real(value),
        };
        child.update_variable(var_name, value)?;
    }
    Ok(child)
}

/// Check the number of parents of [`ParentCentricCrossover`] and
/// [`UnimodalNormalDistributionCrossover`] operators.
fn check_operator_parents(
    operator: &str,
    number_of_parents: usize,
    max: usize,
) -> Result<(), OError> {
    if !(3..=max).contains(&number_of_parents) {
        return Err(OError::CrossoverOperator(
            operator.to_string(),
            format!("The number of parents ({number_of_parents}) must be between 3 and {max}"),
        ));
    }
    Ok(())
}

/// The normal distributions of the random weights shared by UNDX and PCX. Deb et al. (2002)
/// write both operators as
/// $ x_c = c + \sum_i w_{\zeta,i} d_i + \sum_j w_{\eta,j} D e_j $,
/// where $c$ is the centre, $d_i$ are the search directions defined by the parents (the parallel
/// components), $e_j$ the orthonormal bases of the subspace orthogonal to them and $D$ the
/// distance of the parents from the search directions.
struct NormalComponents {
    /// $ w_\zeta \sim N(0, \sigma_\zeta^2) $.
    parallel: Normal<f64>,
    /// $ w_\eta \sim N(0, \sigma_\eta^2) $.
    normal: Normal<f64>,
}

impl NormalComponents {
    /// Create the normal components.
    ///
    /// # Arguments
    ///
    /// * `operator`: The operator name to use in the error.
    /// * `parallel_variance`: The variance of the weights of the parallel components.
    /// * `normal_variance`: The variance of the weights of the normal components.
    ///
    /// returns: `Result<Self, OError>`
    fn new(operator: &str, parallel_variance: f64, normal_variance: f64) -> Result<Self, OError> {
        let distribution = |component: &str, variance: f64| {
            if !(variance.is_finite() && variance > 0.0) {
                return Err(OError::CrossoverOperator(
                    operator.to_string(),
                    format!(
                        "The variance of the {component} component ({variance}) must be a positive number"
                    ),
                ));
            }
            // `Normal` wants the standard deviation, so that the sqrt
            Normal::new(0.0, variance.sqrt())
                .map_err(|e| OError::CrossoverOperator(operator.to_string(), e.to_string()))
        };
        Ok(Self {
            parallel: distribution("parallel", parallel_variance)?,
            normal: distribution("normal", normal_variance)?,
        })
    }

    /// Generate a child's scaled variables.
    ///
    /// # Arguments
    ///
    /// * `centre`: The centre of the distribution.
    /// * `directions`: The search directions $d_i$.
    /// * `span`: The orthonormal basis of the subspace spanned by the search directions.
    /// * `distance`: The distance $D$.
    /// * `rng`: The random number generator reference.
    ///
    /// returns: `DVector<f64>`
    fn sample(
        &self,
        centre: &DVector<f64>,
        directions: &[DVector<f64>],
        span: &[DVector<f64>],
        distance: f64,
        rng: &mut dyn RngCore,
    ) -> DVector<f64> {
        let mut x_c = centre.clone();
        for d in directions {
            x_c += d * self.parallel.sample(rng);
        }
        let z = DVector::from_fn(centre.len(), |_, _| self.normal.sample(rng));
        x_c + orthogonal_component(&z, span) * distance
    }
}

/// Unimodal Normal Distribution Crossover (UNDX) operator to generate children from $\mu$
/// parents with a multivariate normal distribution centred on the parents' mean. Implemented
/// based on the multi-parent version in Eq. 1 of:
///
/// > Deb, K., Joshi, D., Anand, A. (2002). Real-coded evolutionary algorithms with
/// > parent-centric recombination. Proceedings of the 2002 Congress on Evolutionary Computation.
/// > CEC'02, vol. 1, pp. 61-66. <https://doi.org/10.1109/CEC.2002.1006210>
///
/// and on the 3-parent version in:
///
/// > Kita, I. Ono, S. Kobayashi: “Theoretical Analysis of the Unimodal Normal
/// > Distribution Crossover for Real- coded Genetic Algorithms,” SICE System/Information.
/// > Vol. E-2 No.1 (2002)
///
/// See: <https://www.sice.jp/e-trans/papers/E2-21.pdf>
///
/// A child is generate using:
///
/// $ x_c = g + \sum_{i=1}^{\mu-1} w_i d_i + \sum_j v_j D e_j $
///
/// where the first $\mu-1$ parents give the mean $g$ and the directions $d_i = x_i - g$.
/// The last parent gives $D$.
/// $e_j$ are the orthonormal bases of the subspace orthogonal to
/// $d_i$, $ w_i \sim N(0, \sigma_\xi^2) $ and $ v_j \sim N(0, \sigma_\eta^2) $.
/// With $\mu = 3$ this is Eq. 4 of Kita et al. (2002).
///
/// # Default variances
/// This follows Kita et al. (2002):
/// - $ \sigma_\xi^2 = 1/(\mu-1) $: with this value, the children keep the mean and the
///   variance-covariance matrix to $\mu$ parents based on Theorem 2 of Kita et
///   al. (2002). This gives $1/4$ on $x_2 - x_1$ (Eq. 5) when $\mu = 3$.
/// - $ \sigma_\eta^2 = 0.35^2/n $ (Eq. 6 of Kita et al., 2002) for any $\mu$.
///
/// Deb et al. (2002) quote $ \sigma_\zeta = 1/\sqrt{\mu-2} $ and
/// $ \sigma_\eta = 0.35/\sqrt{n-\mu-2} $. These are not used: the
/// first widens the children's covariance for any $\mu$ (1.5 times at $\mu = 3$) and the second
/// is undefined for $ n \le \mu+2 $, as $n-\mu-2$ (this appears to be a typo for $n-\mu+2$).
///
/// # Bounded and integer variables
/// The papers assume an unbounded real search space (Sec. 2.1, p.188) and leave discrete search
/// spaces to future work (Sec. 5, p.193). This implementation adds:
///  - scaling of each variable to [0, 1] using its bounds before applying the crossover, because
///    the distribution of the children is sensitive to the scaling of the coordinate system
///    (Sec. 4, p.193);
///  - clamping of the children to the variable bounds;
///  - the integer truncation procedure used by [`SimulatedBinaryCrossover`].
///
/// The operator generates two children with two independent draws.
pub struct UnimodalNormalDistributionCrossover {
    /// The number of problem variables ($n$ in Eq. 6 of Kita et al.).
    number_of_variables: usize,
    /// The number of parents ($\mu$).
    number_of_parents: usize,
    /// The distributions of $w_i$ (variance $\sigma_\xi^2$) and $v_j$ (variance $\sigma_\eta^2$).
    components: NormalComponents,
}

impl UnimodalNormalDistributionCrossover {
    /// Build the UNDX operator.
    ///
    /// # Arguments:
    ///
    /// * `number_of_variables`: The number of problem variables ($n$ in Eq. 6 of Kita et al.).
    /// * `number_of_parents`: The number of parents $\mu$, between `3` and $n+1$. Defaults to `3`.
    /// * `sigma_xi`: The variance $\sigma_\xi^2$ of the normal distribution of the weights of the
    ///   parallel components. Defaults to $1/(\mu-1)$.
    /// * `sigma_eta`: The variance $\sigma_\eta^2$ of the normal distribution of the weights of the
    ///   normal components. Defaults to $0.35^2/n$.
    ///
    /// returns: `Result<Self, OError>`
    pub fn new(
        number_of_variables: usize,
        number_of_parents: Option<usize>,
        sigma_xi: Option<f64>,
        sigma_eta: Option<f64>,
    ) -> Result<Self, OError> {
        if number_of_variables == 0 {
            return Err(OError::CrossoverOperator(
                "UNDX".to_string(),
                "The number of variables must be at least 1".to_string(),
            ));
        }
        let number_of_parents = number_of_parents.unwrap_or(3);
        check_operator_parents("UNDX", number_of_parents, number_of_variables + 1)?;

        let sigma_xi = sigma_xi.unwrap_or(1.0 / (number_of_parents - 1) as f64);
        let sigma_eta = sigma_eta.unwrap_or(0.35_f64.powi(2) / (number_of_variables as f64));
        Ok(Self {
            number_of_variables,
            number_of_parents,
            components: NormalComponents::new("UNDX", sigma_xi, sigma_eta)?,
        })
    }
}

impl Crossover for UnimodalNormalDistributionCrossover {
    fn generate_offsprings(
        &self,
        parents: &[Individual],
        rng: &mut dyn RngCore,
    ) -> Result<CrossoverChildren, OError> {
        Self::check_number_of_parents("UNDX", parents, self.number_of_parents)?;
        let number_of_variables = parents[0].problem().number_of_variables();
        if number_of_variables != self.number_of_variables {
            return Err(OError::CrossoverOperator(
                "UNDX".to_string(),
                format!(
                    "The operator was built for {} variables, but the problem has {number_of_variables}",
                    self.number_of_variables,
                ),
            ));
        }

        let (bounds, x) = normalise_parents_vars("UNDX", parents)?;
        let (primary, last) = x.split_at(self.number_of_parents - 1);

        // mean and directions of the first μ-1 parents
        let g = centroid(primary);
        let d: Vec<DVector<f64>> = primary.iter().map(|x_i| x_i - &g).collect();
        let span = orthonormal_basis(&d);

        // the search directions are undefined when the first μ-1 parents are the same,
        // so return the original parents
        if span.is_empty() {
            return Ok(CrossoverChildren {
                child1: parents[0].clone_variables(),
                child2: parents[1].clone_variables(),
            });
        }

        // length of x_μ - g orthogonal to all d_i
        let big_d = orthogonal_component(&(&last[0] - &g), &span).norm();

        let make_child = |rng: &mut dyn RngCore| {
            let x_c = self.components.sample(&g, &d, &span, big_d, rng);
            unnormalise_child(&parents[0], &x_c, &bounds, rng)
        };
        Ok(CrossoverChildren {
            child1: make_child(rng)?,
            child2: make_child(rng)?,
        })
    }
}

/// Parent-Centric Crossover (PCX) operator to generate children from $\mu$ parents with a
/// multivariate normal distribution centred on one of the parents. Implemented based on Eq. 2 of:
///
/// > Deb, K., Joshi, D., Anand, A. (2002). Real-coded evolutionary algorithms with
/// > parent-centric recombination. Proceedings of the 2002 Congress on Evolutionary Computation.
/// > CEC'02, vol. 1, pp. 61-66. <https://doi.org/10.1109/CEC.2002.1006210>
///
/// A child is defined as:
/// $ x_c = x_p + w_\zeta d_p + \sum_j w_{\eta,j} D e_j $
///
/// Where:
/// - $x_p$ is a parent chosen with equal probability.
/// - $d_p = x_p - g$ the direction from the mean $g$ of all parents.
/// - $D$ is the mean of the perpendicular distances of the other $\mu-1$ parents from the line along $d_p$.
/// - $ w_\zeta \sim N(0, \sigma_\zeta^2) $
/// - $ w_{\eta,j} \sim N(0, \sigma_\eta^2) $
///
/// With this, the children are more likely to be near the parents than near their mean, unlike
/// [`UnimodalNormalDistributionCrossover`].
///
/// # Bounded and integer variables
/// Variables are scaled, clamped and truncated as in [`UnimodalNormalDistributionCrossover`].
///
/// # Example
///
/// ```
/// use std::error::Error;
/// use nsga_rs::core::{BoundedNumber, Individual, Problem, VariableType, VariableValue,
/// Objective, ObjectiveDirection, EvaluationResult, Evaluator};
/// use nsga_rs::operators::{Crossover, ParentCentricCrossover};
/// use std::sync::Arc;
/// use rand_chacha::ChaCha8Rng;
/// use rand::SeedableRng;
///
/// fn main() -> Result<(), Box<dyn Error>> {
///     // create a new two-variable problem
///     let objectives = vec![Objective::new("obj1", ObjectiveDirection::Minimise)];
///     let variables = vec![
///         VariableType::Real(BoundedNumber::new("var1", 0.0, 10.0)?),
///         VariableType::Real(BoundedNumber::new("var2", 0.0, 10.0)?),
///     ];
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
///     let problem = Arc::new(Problem::new(objectives, variables, None, Box::new(UserEvaluator))?);
///
///     // add three parents
///     let mut parents = Vec::new();
///     for (v1, v2) in [(2.0, 3.0), (5.0, 1.0), (7.0, 8.0)] {
///         let mut p = Individual::new(problem.clone());
///         p.update_variable("var1", VariableValue::Real(v1))?;
///         p.update_variable("var2", VariableValue::Real(v2))?;
///         parents.push(p);
///     }
///
///     // crossover with the default parameters
///     let pcx = ParentCentricCrossover::new(None, None, None)?;
///     let mut rng = ChaCha8Rng::from_seed(Default::default());
///     let out = pcx.generate_offsprings(&parents, &mut rng)?;
///     println!("{} - {}", out.child1, out.child2);
///     Ok(())
/// }
/// ```
pub struct ParentCentricCrossover {
    /// The number of parents ($\mu$).
    number_of_parents: usize,
    /// The distributions of $w_\zeta$ and $w_\eta$.
    components: NormalComponents,
}

impl ParentCentricCrossover {
    /// Build the PCX operator.
    ///
    /// # Arguments:
    ///
    /// * `number_of_parents`: The number of parents $\mu$ (at least $3$). Defaults to $3$, the value
    ///   used in the paper.
    /// * `sigma_zeta`: The variance $\sigma_\zeta^2$ of the normal distribution of $w_\zeta$,
    ///   the normal distribution controlling the spread of solutions in the direction of the
    ///   selected $x_p$ parent. Default to $0.1^2$, the value used in Section 3.2.1 of
    ///   the paper.
    /// * `sigma_eta`: The variance $\sigma_\eta^2$ of the normal distribution of $w_\eta$,
    ///   the normal distribution controlling the spread of solutions in the directions
    ///   of the remaining parents (from $i$ to $\mu$). Default to $0.1^2$, the value used
    ///   in Section 3.2.1 of the paper.
    ///
    /// returns: `Result<Self, OError>`
    ///
    /// # Errors
    ///
    /// Returns an error if the number of parents is out of range or a variance is not a
    /// positive number.
    pub fn new(
        number_of_parents: Option<usize>,
        sigma_zeta: Option<f64>,
        sigma_eta: Option<f64>,
    ) -> Result<Self, OError> {
        let number_of_parents = number_of_parents.unwrap_or(3);
        check_operator_parents("PCX", number_of_parents, usize::MAX)?;
        Ok(Self {
            number_of_parents,
            components: NormalComponents::new(
                "PCX",
                sigma_zeta.unwrap_or(0.01),
                sigma_eta.unwrap_or(0.01),
            )?,
        })
    }

    /// Generate the scaled variables of a child around a parent (Eq. 2).
    ///
    /// # Arguments
    ///
    /// * `x`: The scaled parents.
    /// * `g`: The mean of the parents.
    /// * `p`: The index of the parent to centre the child on.
    /// * `rng`: The random number generator reference.
    ///
    /// returns: `Option<DVector<f64>>`. `None` when the parent is the mean of the parents
    /// (when the direction $d_p$ is undefined).
    fn generate_child(
        &self,
        x: &[DVector<f64>],
        g: &DVector<f64>,
        p: usize,
        rng: &mut dyn RngCore,
    ) -> Option<DVector<f64>> {
        let d_p = &x[p] - g;
        let span = orthonormal_basis(std::slice::from_ref(&d_p));
        if span.is_empty() {
            return None;
        }

        // mean perpendicular distance of the other parents from the line along d_p
        let big_d = x
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != p)
            .map(|(_, x_i)| orthogonal_component(&(x_i - g), &span).norm())
            .sum::<f64>()
            / (x.len() - 1) as f64;

        Some(self.components.sample(&x[p], &[d_p], &span, big_d, rng))
    }
}

impl Crossover for ParentCentricCrossover {
    fn generate_offsprings(
        &self,
        parents: &[Individual],
        rng: &mut dyn RngCore,
    ) -> Result<CrossoverChildren, OError> {
        Self::check_number_of_parents("PCX", parents, self.number_of_parents)?;
        let (bounds, x) = normalise_parents_vars("PCX", parents)?;
        let g = centroid(&x);

        let make_child = |rng: &mut dyn RngCore| {
            let p = rng.random_range(0..self.number_of_parents);
            match self.generate_child(&x, &g, p, rng) {
                Some(x_c) => unnormalise_child(&parents[p], &x_c, &bounds, rng),
                None => Ok(parents[p].clone_variables()),
            }
        };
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

    use super::{
        centroid, normalise_parents_vars, orthogonal_component, orthonormal_basis, truncate_integer,
    };
    use crate::operators::{
        Crossover, ParentCentricCrossover, SimulatedBinaryCrossover, SimulatedBinaryCrossoverArgs,
        UnimodalNormalDistributionCrossover,
    };
    use rand_distr::Normal;

    /// The variance of a distribution.
    fn variance(distribution: &Normal<f64>) -> f64 {
        distribution.std_dev().powi(2)
    }

    /// Problem with `n` real variables in `[0, 1]`, named `x0`, `x1`, ...
    fn real_problem(n: usize) -> Arc<Problem> {
        let objectives = vec![Objective::new("obj1", ObjectiveDirection::Minimise)];
        let variables = (0..n)
            .map(|i| VariableType::Real(BoundedNumber::new(&format!("x{i}"), 0.0, 1.0).unwrap()))
            .collect();
        Arc::new(Problem::new(objectives, variables, None, dummy_evaluator()).unwrap())
    }

    /// Create an individual for [`real_problem`].
    fn real_individual(problem: &Arc<Problem>, x: &[f64]) -> Individual {
        let mut i = Individual::new(problem.clone());
        for (k, v) in x.iter().enumerate() {
            i.update_variable(&format!("x{k}"), VariableValue::Real(*v))
                .unwrap();
        }
        i
    }

    /// The variables of the children of [`real_problem`] as one sample vector per variable.
    fn children_samples(children: impl Iterator<Item = Individual>, n: usize) -> Vec<Vec<f64>> {
        let mut samples = vec![Vec::new(); n];
        for child in children {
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
        samples
    }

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
        let problem = mixed_problem();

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

    /// Check that the sample mean is within 2% of `expected`, which is an acceptable tolerance.
    fn assert_mean(samples: &[f64], expected: f64, label: &str) {
        let rel_err = (mean(samples) - expected).abs() / expected;
        assert!(rel_err < 0.02, "mean {label}: relative error {rel_err}");
    }

    /// Check that the sample standard deviation is within 2% of `expected`.
    fn assert_std(samples: &[f64], expected: f64, label: &str) {
        let rel_err = (std(samples) - expected).abs() / expected;
        assert!(rel_err < 0.02, "std {label}: relative error {rel_err}");
    }

    #[test]
    /// Check the UNDX input arguments and the default variances.
    fn test_new_undx() {
        let undx = UnimodalNormalDistributionCrossover::new(5, None, None, None).unwrap();
        assert_eq!(undx.number_of_parents, 3);
        // 1/(μ-1) on each direction, which is Ono's 1/4 on x2 - x1 (Eq. 5) when μ = 3
        assert!((variance(&undx.components.parallel) - 0.5).abs() < 1e-15);
        assert!((variance(&undx.components.normal) - 0.35_f64.powi(2) / 5.0).abs() < 1e-15);

        let undx = UnimodalNormalDistributionCrossover::new(5, Some(6), None, None).unwrap();
        assert!((variance(&undx.components.parallel) - 0.2).abs() < 1e-15);
        assert!((variance(&undx.components.normal) - 0.35_f64.powi(2) / 5.0).abs() < 1e-15);

        assert!(UnimodalNormalDistributionCrossover::new(0, None, None, None).is_err());
        // μ must be between 3 and n+1
        assert!(UnimodalNormalDistributionCrossover::new(5, Some(2), None, None).is_err());
        assert!(UnimodalNormalDistributionCrossover::new(5, Some(7), None, None).is_err());
        assert!(UnimodalNormalDistributionCrossover::new(1, None, None, None).is_err());
        assert!(UnimodalNormalDistributionCrossover::new(2, None, Some(0.0), None).is_err());
        assert!(UnimodalNormalDistributionCrossover::new(2, None, None, Some(-1.0)).is_err());
        assert!(UnimodalNormalDistributionCrossover::new(2, None, Some(f64::NAN), None).is_err());
    }

    #[test]
    /// Check the PCX input arguments and the default variances.
    fn test_new_pcx() {
        let pcx = ParentCentricCrossover::new(None, None, None).unwrap();
        assert_eq!(pcx.number_of_parents, 3);
        assert!((variance(&pcx.components.parallel) - 0.01).abs() < 1e-15);
        assert!((variance(&pcx.components.normal) - 0.01).abs() < 1e-15);

        assert!(ParentCentricCrossover::new(Some(10), None, None).is_ok());
        assert!(ParentCentricCrossover::new(Some(2), None, None).is_err());
        assert!(ParentCentricCrossover::new(None, Some(0.0), None).is_err());
        assert!(ParentCentricCrossover::new(None, None, Some(f64::INFINITY)).is_err());
    }

    #[test]
    /// Check that the basis is orthonormal, that it spans the vectors and that linearly
    /// dependent vectors are skipped.
    fn test_orthonormal_basis() {
        for (vectors, rank) in [
            (vec![vec![1.0, 2.0]], 1),
            (vec![vec![1.0, -2.0, 0.5, 4.0, 0.1]], 1),
            // the UNDX directions from two parents sum to zero
            (vec![vec![1.0, 0.0, 0.0], vec![-1.0, 0.0, 0.0]], 1),
            (
                vec![
                    vec![1.0, 1.0, 0.0],
                    vec![2.0, 2.0, 0.0],
                    vec![0.0, 0.0, 3.0],
                ],
                2,
            ),
            // short but independent direction
            (vec![vec![1e-9, 0.0], vec![0.0, 1.0]], 2),
            (vec![vec![0.0, 0.0]], 0),
        ] {
            let vectors: Vec<_> = vectors.into_iter().map(DVector::from_vec).collect();
            let basis = orthonormal_basis(&vectors);
            assert_eq!(basis.len(), rank, "{vectors:?}");
            for (i, e_i) in basis.iter().enumerate() {
                assert!((e_i.norm() - 1.0).abs() < 1e-12);
                for e_j in basis.iter().skip(i + 1) {
                    assert!(e_i.dot(e_j).abs() < 1e-12);
                }
            }
            for v in &vectors {
                assert!(orthogonal_component(v, &basis).norm() < 1e-12);
            }
        }
    }

    /// Check the number of parents and that the children of a mixed-integer problem are within
    /// the bounds.
    fn check_mixed_integer_children<C: Crossover>(operator: &C) {
        let problem = mixed_problem();
        let parents = [
            // parents have variables close to their bounds
            mixed_individual(&problem, 10.0, -8),
            mixed_individual(&problem, 900.0, 15),
            mixed_individual(&problem, 400.0, 19),
        ];

        let mut rng = get_rng(Some(1));
        assert!(operator
            .generate_offsprings(&parents[0..2], &mut rng)
            .is_err());

        let generate_offspring_vars = |seed: u64| {
            let mut rng = get_rng(Some(seed));
            (0..20)
                .flat_map(|_| {
                    let out = operator.generate_offsprings(&parents, &mut rng).unwrap();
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
    }

    #[test]
    /// Check UNDX with a mixed-integer problem and with identical parents.
    fn test_undx_crossover() {
        let undx = UnimodalNormalDistributionCrossover::new(2, None, None, None).unwrap();
        check_mixed_integer_children(&undx);

        let problem = mixed_problem();
        let parents = [
            mixed_individual(&problem, 10.0, -8),
            mixed_individual(&problem, 400.0, 19),
        ];
        let mut rng = get_rng(Some(1));

        // operator built for a different number of variables
        let wrong_undx = UnimodalNormalDistributionCrossover::new(3, None, None, None).unwrap();
        let three_parents = [parents[0].clone(), parents[1].clone(), parents[0].clone()];
        assert!(wrong_undx
            .generate_offsprings(&three_parents, &mut rng)
            .is_err());

        // identical parents 1 and 2 are returned unchanged
        let same = [parents[0].clone(), parents[0].clone(), parents[1].clone()];
        let out = undx.generate_offsprings(&same, &mut rng).unwrap();
        assert_eq!(
            out.child1.get_variable_values().unwrap(),
            parents[0].get_variable_values().unwrap()
        );
    }

    #[test]
    /// Check PCX with a mixed-integer problem.
    fn test_pcx_crossover() {
        let pcx = ParentCentricCrossover::new(None, None, None).unwrap();
        check_mixed_integer_children(&pcx);
    }

    #[test]
    /// Check the statistics of the children with fixed parents (Sec. 2.2 of Kita et al.).
    fn test_undx_children_statistics() {
        // d = (0.2, 0, 0) and D = 0.1
        let parent_vars = [[0.4, 0.5, 0.5], [0.6, 0.5, 0.5], [0.5, 0.6, 0.5]];
        let problem = real_problem(3);
        let parents = parent_vars.map(|p| real_individual(&problem, &p));

        // generate the children
        let undx = UnimodalNormalDistributionCrossover::new(3, None, None, None).unwrap();
        let mut rng = get_rng(Some(3));
        let children = (0..10000).flat_map(|_| {
            let out = undx.generate_offsprings(&parents, &mut rng).unwrap();
            [out.child1, out.child2]
        });
        let samples = children_samples(children, 3);

        // standard deviation of Eq. 4 for each variable
        let expected_std = [
            (1.0_f64 / 4.0).sqrt() * 0.2,          // sigma_xi * d Eq. 5
            (0.35_f64.powi(2) / 3.0).sqrt() * 0.1, // sigma_eta  * D Eq. 6
            (0.35_f64.powi(2) / 3.0).sqrt() * 0.1, // sigma_eta  * D Eq. 6
        ];
        for k in 0..3 {
            // Eq. 9: the mean is the midpoint of parents 1 and 2 (Eq. 1); parent 3 sets D only
            let expected_mean = mean(&[parent_vars[0][k], parent_vars[1][k]]);
            assert_mean(&samples[k], expected_mean, &format!("x{k}"));
            assert_std(&samples[k], expected_std[k], &format!("x{k}"));
        }
    }

    #[test]
    /// Check the statistics of the children of UNDX with four parents (Eq. 1 of Deb et al.).
    fn test_undx_multi_parent_statistics() {
        // the first three parents span the x0-x1 plane; the last one is 0.1 away from it (D)
        let parent_vars = [
            [0.4, 0.5, 0.5],
            [0.6, 0.5, 0.5],
            [0.5, 0.6, 0.5],
            [0.5, 0.5, 0.6],
        ];
        let problem = real_problem(3);
        let parents = parent_vars.map(|p| real_individual(&problem, &p));

        let undx = UnimodalNormalDistributionCrossover::new(3, Some(4), None, None).unwrap();
        let mut rng = get_rng(Some(4));
        let children = (0..10000).flat_map(|_| {
            let out = undx.generate_offsprings(&parents, &mut rng).unwrap();
            [out.child1, out.child2]
        });
        let samples = children_samples(children, 3);

        // g and d_i of the first three parents
        let primary: Vec<_> = parent_vars[0..3]
            .iter()
            .map(|p| DVector::from_row_slice(p))
            .collect();
        let g = centroid(&primary);
        let sigma_xi = 1.0 / 3.0;
        for k in 0..2 {
            // sum_i w_i d_i has variance sigma_xi * sum_i d_ik^2
            let sum_d2: f64 = primary.iter().map(|x_i| (x_i[k] - g[k]).powi(2)).sum();
            assert_mean(&samples[k], g[k], &format!("x{k}"));
            assert_std(&samples[k], (sigma_xi * sum_d2).sqrt(), &format!("x{k}"));
        }
        // one normal component along x2
        assert_mean(&samples[2], g[2], "x2");
        assert_std(&samples[2], (0.35_f64.powi(2) / 3.0).sqrt() * 0.1, "x2");
    }

    #[test]
    /// Check the statistics of the children of PCX around a parent and over all parents (Eq. 2).
    fn test_pcx_children_statistics() {
        // g = (0.5, 0.5, 0.5), d_p = (0.2, 0, 0) for the first parent, and the other two parents
        // are 0.1 away from the line along d_p
        let parent_vars = [[0.7, 0.5, 0.5], [0.4, 0.6, 0.5], [0.4, 0.4, 0.5]];
        let problem = real_problem(3);
        let parents = parent_vars.map(|p| real_individual(&problem, &p));
        let pcx = ParentCentricCrossover::new(None, None, None).unwrap();

        // children around the first parent
        let (_, x) = normalise_parents_vars("PCX", &parents).unwrap();
        let g = centroid(&x);
        let mut rng = get_rng(Some(5));
        let mut samples = vec![Vec::new(); 3];
        for _ in 0..20000 {
            let x_c = pcx.generate_child(&x, &g, 0, &mut rng).unwrap();
            for (k, s) in samples.iter_mut().enumerate() {
                s.push(x_c[k]);
            }
        }
        let expected_std = [0.1 * 0.2, 0.1 * 0.1, 0.1 * 0.1];
        for k in 0..3 {
            assert_mean(&samples[k], parent_vars[0][k], &format!("x{k}"));
            assert_std(&samples[k], expected_std[k], &format!("x{k}"));
        }

        // the parent is chosen with equal probability, so the children's mean is g
        let children = (0..10000).flat_map(|_| {
            let out = pcx.generate_offsprings(&parents, &mut rng).unwrap();
            [out.child1, out.child2]
        });
        for (k, s) in children_samples(children, 3).iter().enumerate() {
            assert_mean(s, g[k], &format!("x{k}"));
        }

        // a parent at the mean of the parents has no direction, so generate_child returns `None`
        let x: Vec<_> = [[0.2, 0.2], [0.6, 0.6], [0.4, 0.4]]
            .iter()
            .map(|p| DVector::from_row_slice(p))
            .collect();
        assert!(pcx.generate_child(&x, &centroid(&x), 2, &mut rng).is_none());
    }
}
