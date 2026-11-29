use std::env;
use std::error::Error;
use std::f64::consts::FRAC_PI_2;
use std::path::PathBuf;
use std::sync::Arc;

use gnuplot::PlotOption::{Caption, Color, PointSymbol};
use gnuplot::{AutoOption, AxesCommon};
use log::LevelFilter;
use nsga_rs::utils::plot::*;

use nsga_rs::algorithms::{Algorithm, NumThreads, RNSGA2Arg, StoppingCondition, RNSGA2};
use nsga_rs::core::builtin_problems::DTLZ2Problem;

/// Solve the 3-objective DTLZ2 problem with R-NSGA2 and two reference points: `(0.2, 0.2, 0.6)`
/// is inside the spherical Pareto front and `(0.8, 0.6, 1.0)` is outside it. This reproduces
/// Figure 7 of Deb and Sundar (2006) and plots the solutions in
/// `DTLZ2_3obj_RNSGA2_gen500.png`.
///
/// Make sure to compile this in release mode to speed up the calculation:
///
/// `cargo run --example r_nsga2_dtlz2 -p nsga_rs --release`
fn main() -> Result<(), Box<dyn Error>> {
    // Add log
    env_logger::builder().filter_level(LevelFilter::Info).init();

    let out_path = PathBuf::from(&env::current_dir().unwrap())
        .join("examples")
        .join("results");
    let reference_points = vec![vec![0.2, 0.2, 0.6], vec![0.8, 0.6, 1.0]];

    // Setup and run the R-NSGA2 algorithm. With 3 objectives, the problem has 3 + 9 - 1 = 11
    // variables, as in the paper.
    // ANCHOR: args
    let args = RNSGA2Arg {
        number_of_individuals: 100,
        reference_points: reference_points.clone(),
        epsilon: 0.01,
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
    let mut algo = RNSGA2::new(Arc::new(DTLZ2Problem::create(11, 3)?), args)?;
    algo.run()?;
    // ANCHOR_END: args

    // Plot the solutions, the Pareto front (a unit sphere in the positive octant) and the
    // reference points
    let individuals = algo.get_results().individuals;
    let objective = |name: &str| -> Result<Vec<f64>, _> {
        individuals
            .iter()
            .map(|i| i.get_objective_value(name))
            .collect()
    };
    let (f1, f2, f3) = (objective("f1")?, objective("f2")?, objective("f3")?);

    let mut fg = themed_figure_3d();
    // draw the base of the 3D plot at f3 = 0
    let ax = fg.axes3d();
    let angles: Vec<f64> = (0..=50).map(|i| i as f64 / 50.0 * FRAC_PI_2).collect();
    for k in 0..=6 {
        let fixed = k as f64 / 6.0 * FRAC_PI_2;
        // parallel at polar angle `fixed`
        ax.lines(
            angles.iter().map(|a| fixed.sin() * a.cos()),
            angles.iter().map(|a| fixed.sin() * a.sin()),
            angles.iter().map(|_| fixed.cos()),
            &[Color(MUTED.into())],
        );
        // meridian at azimuth `fixed`
        ax.lines(
            angles.iter().map(|a| a.sin() * fixed.cos()),
            angles.iter().map(|a| a.sin() * fixed.sin()),
            angles.iter().map(|a| a.cos()),
            &[Color(MUTED.into())],
        );
    }
    ax.points(
        f1,
        f2,
        f3,
        &[
            Caption("Solutions"),
            PointSymbol('O'),
            Color(PRIMARY.into()),
        ],
    )
    .points(
        reference_points.iter().map(|p| p[0]),
        reference_points.iter().map(|p| p[1]),
        reference_points.iter().map(|p| p[2]),
        &[
            Caption("Reference points"),
            PointSymbol('D'),
            Color(ACCENT.into()),
        ],
    )
    .set_x_label("f1", &[])
    .set_y_label("f2", &[])
    .set_z_label("f3", &[])
    .set_x_range(AutoOption::Fix(0.0), AutoOption::Fix(1.0))
    .set_y_range(AutoOption::Fix(0.0), AutoOption::Fix(1.0))
    .set_z_range(AutoOption::Fix(0.0), AutoOption::Fix(1.0))
    .set_view(60.0, 60.0)
    .set_title(
        "DTLZ2 with two reference points (Deb and Sundar, 2006, Figure 7)",
        &[],
    );
    fg.save_to_png(out_path.join("DTLZ2_3obj_RNSGA2_gen500.png"), 800, 600)?;

    Ok(())
}
