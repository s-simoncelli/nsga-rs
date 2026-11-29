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

/// Solve the ZDT1 problem with R-NSGA2 and one reference point `(0.3, 0.3)` using three
/// different objective weights. A larger weight on an objective moves the solutions towards
/// lower values of that objective. This reproduces Figure 4 of Deb and Sundar (2006) and plots
/// each run in its own panel in `ZDT1_2obj_RNSGA2_weights.png`.
///
/// Make sure to compile this in release mode to speed up the calculation:
///
/// `cargo run --example r_nsga2_zdt1_weights -p nsga_rs --release`
fn main() -> Result<(), Box<dyn Error>> {
    // Add log
    env_logger::builder().filter_level(LevelFilter::Info).init();

    let out_path = PathBuf::from(&env::current_dir().unwrap())
        .join("examples")
        .join("results");
    let reference_point = vec![0.3, 0.3];

    // Each weight set gets its own panel
    let mut fg = themed_figure();
    fg.set_multiplot_layout(1, 3)
        .set_title("Effect of the weights on ZDT1 (Deb and Sundar, 2006, Figure 4)");
    let front_f1: Vec<f64> = (0..=100).map(|i| i as f64 / 100.0).collect();
    for weights in [[0.5, 0.5], [0.2, 0.8], [0.8, 0.2]] {
        // Setup and run the R-NSGA2 algorithm
        // ANCHOR: args
        let args = RNSGA2Arg {
            number_of_individuals: 100,
            reference_points: vec![reference_point.clone()],
            epsilon: 0.001,
            // one weight per objective
            weights: Some(weights.to_vec()),
            stopping_condition: StoppingCondition::MaxGeneration(500),
            // use default options for the SBX and PM operators
            crossover_operator_options: None,
            mutation_operator_options: None,
            threads: NumThreads::Off,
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
                [reference_point[0]],
                [reference_point[1]],
                &[
                    Caption("Reference point"),
                    PointSymbol('D'),
                    Color(ACCENT.into()),
                ],
            )
            .set_x_label("f1", &[])
            .set_y_label("f2", &[])
            .set_x_range(AutoOption::Fix(0.0), AutoOption::Fix(1.0))
            .set_y_range(AutoOption::Fix(0.0), AutoOption::Fix(1.0))
            .set_title(&format!("w = ({}, {})", weights[0], weights[1]), &[]);
    }
    fg.save_to_png(out_path.join("ZDT1_2obj_RNSGA2_weights.png"), 1500, 500)?;

    Ok(())
}
