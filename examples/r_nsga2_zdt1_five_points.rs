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

/// Solve the ZDT1 problem with R-NSGA2 and five reference points: two are infeasible (below the
/// Pareto front) and three are feasible (above it). This reproduces Figure 3 of Deb and Sundar
/// (2006) and plots the solutions in `ZDT1_2obj_RNSGA2_five_reference_points.png`. The paper only
/// shows the points in a figure, so their coordinates are read off it.
///
/// Make sure to compile this in release mode to speed up the calculation:
///
/// `cargo run --example r_nsga2_zdt1_five_points -p nsga_rs --release`
fn main() -> Result<(), Box<dyn Error>> {
    // Add log
    env_logger::builder().filter_level(LevelFilter::Info).init();

    let out_path = PathBuf::from(&env::current_dir().unwrap())
        .join("examples")
        .join("results");
    let reference_points = vec![
        vec![0.1, 0.6],
        vec![0.3, 0.6],
        vec![0.45, 0.2],
        vec![0.7, 0.2],
        vec![0.9, 0.0],
    ];

    // Setup and run the R-NSGA2 algorithm
    // ANCHOR: args
    let args = RNSGA2Arg {
        number_of_individuals: 100,
        reference_points: reference_points.clone(),
        epsilon: 0.001,
        // weight all objectives equally
        weights: None,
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

    // Plot the solutions, the Pareto front and the reference points
    let individuals = algo.get_results().individuals;
    let f1: Vec<f64> = individuals
        .iter()
        .map(|i| i.get_objective_value("f1"))
        .collect::<Result<_, _>>()?;
    let f2: Vec<f64> = individuals
        .iter()
        .map(|i| i.get_objective_value("f2"))
        .collect::<Result<_, _>>()?;
    let front_f1: Vec<f64> = (0..=100).map(|i| i as f64 / 100.0).collect();

    let mut fg = themed_figure();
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
        .set_title(
            "ZDT1 with five reference points (Deb and Sundar, 2006, Figure 3)",
            &[],
        );
    fg.save_to_png(
        out_path.join("ZDT1_2obj_RNSGA2_five_reference_points.png"),
        800,
        600,
    )?;

    Ok(())
}
