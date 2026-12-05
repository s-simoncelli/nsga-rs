/// A shared theme for the gnuplot charts
use gnuplot::Figure;

/// The main series colour (solutions, fronts, metric lines).
pub const PRIMARY: &str = "#1f4e79";
/// The highlight colour (reference points, targets).
pub const ACCENT: &str = "#c0392b";
/// A second series colour, distinct from [`PRIMARY`] and [`ACCENT`].
pub const SECONDARY: &str = "#d4892a";
/// The colour for context data drawn behind the results (e.g. the true Pareto front).
pub const MUTED: &str = "#a8b3bf";

/// The gnuplot commands that set the theme. Prepend this to any custom pre-commands.
pub const THEME: &str = r##"set terminal pngcairo font "Helvetica,11" enhanced
set border 3 lw 1 lc rgb "#4a4a4a"
set tics nomirror out scale 0.5 textcolor rgb "#4a4a4a"
set xlabel textcolor rgb "#333333"
set ylabel textcolor rgb "#333333"
set zlabel textcolor rgb "#333333"
set title textcolor rgb "#1a1a1a" font ",12"
set grid xtics ytics back lt 1 lw 1 lc rgb "#dcdcdc"
set key nobox opaque samplen 1 spacing 1.2 textcolor rgb "#333333"
"##;

/// Create a new [`Figure`] with the theme applied.
pub fn themed_figure() -> Figure {
    let mut fg = Figure::new();
    fg.set_pre_commands(THEME);
    fg
}

/// The extra commands for 3D charts to draw the base plane box at z=0.
pub const THEME_3D: &str = "set border 15\nset xyplane at 0\nset grid xtics ytics ztics vertical\n";

/// Create a new [`Figure`] with the theme for 3D charts.
pub fn themed_figure_3d() -> Figure {
    let mut fg = Figure::new();
    fg.set_pre_commands(&format!("{THEME}{THEME_3D}"));
    fg
}
