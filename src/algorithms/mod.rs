pub use a_nsga3::AdaptiveNSGA3;
pub(crate) use algorithm::ensure_numeric_variables;
pub use algorithm::{
    algorithm_options_as_str, Algorithm, AlgorithmExport, AlgorithmSerialisedExport, EvolveStatus,
    ExportHistory, ExportVecGroupBy, NumThreads,
};
pub use eps_nsga2::{
    EpsNSGA2, EpsNSGA2Arg, InterRunStoppingCondition, IntraRunStoppingCondition,
    DISTANCE_FROM_BOX_CORNER, IDENTIFICATION_ARRAY_KEY, SCALED_OBJECTIVE_KEY,
};
pub use nsga2::{NSGA2Arg, CROWDING_DIST_KEY, NSGA2};
pub use nsga3::{NSGA3Arg, Nsga3NumberOfIndividuals, NSGA3};
pub use r_nsga2::{RNSGA2Arg, PREFERENCE_DIST_KEY, RNSGA2};
pub use stopping_condition::{HyperVolumeChange, StoppingCondition};

#[cfg(feature = "python")]
use algorithm::create_py_reader_interface;
#[cfg(feature = "python")]
pub use algorithm::py::PyNumThreads;
#[cfg(feature = "python")]
pub use algorithm::PyAlgorithm;
#[cfg(feature = "python")]
pub use nsga2::NSGA2Data;
#[cfg(feature = "python")]
pub use nsga3::NSGA3Data;
#[cfg(feature = "python")]
pub use r_nsga2::RNSGA2Data;
#[cfg(feature = "python")]
pub use stopping_condition::py::{PyStoppingConditionMap, PyStoppingConditionValue};

mod a_nsga3;
mod algorithm;
mod eps_nsga2;
mod nsga2;
mod nsga3;
mod r_nsga2;
mod stopping_condition;
