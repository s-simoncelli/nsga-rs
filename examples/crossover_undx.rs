use std::collections::HashMap;
use std::env;
use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;

use gnuplot::PlotOption::{Caption, Color, PointSize, PointSymbol};
use gnuplot::{AutoOption, AxesCommon};
use nsga_rs::core::{
    BoundedNumber, EvaluationResult, Evaluator, Individual, Objective, ObjectiveDirection, Problem,
    VariableType, VariableValue,
};
use nsga_rs::operators::{Crossover, UnimodalNormalDistributionCrossover};
use nsga_rs::utils::plot::{themed_figure, ACCENT, PRIMARY};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Plot the offspring distribution of the Unimodal Normal Distribution Crossover (UNDX)
/// for three parents in a two-variable problem.
fn main() -> Result<(), Box<dyn Error>> {
    #[derive(Debug)]
    struct UserEvaluator;
    impl Evaluator for UserEvaluator {
        fn evaluate(&self, _: &Individual) -> Result<EvaluationResult, Box<dyn Error>> {
            Ok(EvaluationResult {
                constraints: None,
                objectives: HashMap::new(),
            })
        }
    }
    let problem = Arc::new(Problem::new(
        vec![Objective::new("obj1", ObjectiveDirection::Minimise)],
        vec![
            VariableType::Real(BoundedNumber::new("x1", 0.0, 10.0)?),
            VariableType::Real(BoundedNumber::new("x2", 0.0, 10.0)?),
        ],
        None,
        Box::new(UserEvaluator),
    )?);

    let parent_coords = [(3.0, 3.0), (7.0, 4.0), (5.0, 7.0)];
    let mut parents = Vec::new();
    for (x1, x2) in parent_coords {
        let mut p = Individual::new(problem.clone());
        p.update_variable("x1", VariableValue::Real(x1))?;
        p.update_variable("x2", VariableValue::Real(x2))?;
        parents.push(p);
    }

    let undx = UnimodalNormalDistributionCrossover::new(2, None, None, None)?;
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let (mut x1, mut x2) = (vec![], vec![]);
    for _ in 0..2500 {
        // shuffle so every parent takes each role like in the PCX paper (Fig. 1)
        parents.shuffle(&mut rng);
        let out = undx.generate_offsprings(&parents, &mut rng)?;
        for child in [out.child1, out.child2] {
            x1.push(child.get_real_value("x1")?);
            x2.push(child.get_real_value("x2")?);
        }
    }

    let out_path = PathBuf::from(&env::current_dir()?)
        .join("examples")
        .join("results")
        .join("crossover_undx.png");
    let mut fg = themed_figure();
    fg.axes2d()
        .points(
            &x1,
            &x2,
            &[
                Caption("Offspring"),
                PointSymbol('.'),
                PointSize(1.0),
                Color(PRIMARY.into()),
            ],
        )
        .points(
            parent_coords.map(|p| p.0),
            parent_coords.map(|p| p.1),
            &[
                Caption("Parents"),
                PointSymbol('O'),
                PointSize(2.0),
                Color(ACCENT.into()),
            ],
        )
        .set_title("UNDX (3 parents, default variances)", &[])
        .set_x_label("x1", &[])
        .set_y_label("x2", &[])
        .set_x_range(AutoOption::Fix(0.0), AutoOption::Fix(10.0))
        .set_y_range(AutoOption::Fix(0.0), AutoOption::Fix(10.0));
    fg.save_to_png(&out_path, 800, 800)?;

    Ok(())
}
