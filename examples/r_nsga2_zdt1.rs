use std::env;
use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;

use gnuplot::PlotOption::{Caption, Color, PointSymbol};
use gnuplot::{AutoOption, AxesCommon};
use log::LevelFilter;
use nsga_rs::utils::plot::*;

use nsga_rs::algorithms::{Algorithm, NumThreads, RNSGA2Arg, StoppingCondition, RNSGA2};
use nsga_rs::core::builtin_problems::ZTD1Problem;

/// Solve the ZDT1 problem (see `nsga2_zdt1.rs`) with R-NSGA2 to find only the solutions on the
/// Pareto front that are close to two reference points: `(0.2, 0.4)` and `(0.8, 0.4)`. This
/// reproduces Figure 2 of Deb and Sundar (2006) by running the algorithm with four epsilon values
/// and plotting each run in its own panel in `ZDT1_2obj_RNSGA2_epsilon_effect.png`.
///
/// Make sure to compile this in release mode to speed up the calculation:
///
/// `cargo run --example r_nsga2_zdt1 -p nsga_rs --release`
fn main() -> Result<(), Box<dyn Error>> {
    // Add log
    env_logger::builder().filter_level(LevelFilter::Info).init();

    let out_path = PathBuf::from(&env::current_dir().unwrap())
        .join("examples")
        .join("results");
    let reference_points = vec![vec![0.2, 0.4], vec![0.8, 0.4]];

    let mut fg = themed_figure();
    fg.set_multiplot_layout(2, 2)
        .set_title("Effect of ε on ZDT1 (Deb and Sundar, 2006, Figure 2)");
    let front_f1: Vec<f64> = (0..=100).map(|i| i as f64 / 100.0).collect();
    for epsilon in [0.0001, 0.001, 0.005, 0.01] {
        // Setup and run the R-NSGA2 algorithm
        // ANCHOR: args
        let args = RNSGA2Arg {
            number_of_individuals: 100,
            // one coordinate per objective
            reference_points: reference_points.clone(),
            // a larger value spreads the solutions around each reference point
            epsilon,
            // weight all objectives equally
            weights: None,
            stopping_condition: StoppingCondition::MaxGeneration(500),
            // use default options for the SBX and PM operators
            crossover_operator_options: None,
            mutation_operator_options: None,
            // no need to evaluate the objective in parallel
            threads: NumThreads::Off,
            // do not export intermediate solutions
            resume_from_file: None,
            export_history: None,
            // to reproduce results
            seed: Some(1),
        };
        let mut algo = RNSGA2::new(Arc::new(ZTD1Problem::create(30)?), args)?;
        algo.run()?;
        // ANCHOR_END: args

        let individuals = algo.get_results().individuals;
        let f1: Vec<f64> = individuals
            .iter()
            .map(|i| i.get_objective_value("f1"))
            .collect::<Result<_, _>>()?;
        let f2: Vec<f64> = individuals
            .iter()
            .map(|i| i.get_objective_value("f2"))
            .collect::<Result<_, _>>()?;
        fg.axes2d()
            .lines(
                &front_f1,
                front_f1.iter().map(|f| 1.0 - f.sqrt()),
                &[Caption("Pareto front"), Color(MUTED.into())],
            )
            .points(
                f1,
                f2,
                &[
                    Caption("Solutions"),
                    PointSymbol('O'),
                    Color(PRIMARY.into()),
                ],
            )
            .points(
                reference_points.iter().map(|p| p[0]),
                reference_points.iter().map(|p| p[1]),
                &[
                    Caption("Reference points"),
                    PointSymbol('D'),
                    Color(ACCENT.into()),
                ],
            )
            .set_x_label("f1", &[])
            .set_y_label("f2", &[])
            .set_x_range(AutoOption::Fix(0.0), AutoOption::Fix(1.0))
            .set_y_range(AutoOption::Fix(0.0), AutoOption::Fix(1.0))
            .set_title(&format!("ε = {epsilon}"), &[]);
    }
    fg.save_to_png(
        out_path.join("ZDT1_2obj_RNSGA2_epsilon_effect.png"),
        1000,
        800,
    )?;

    Ok(())
}
