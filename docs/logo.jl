# Generate the ForecastBaselines.jl hex logo.
#
# Run from the package root:
#     julia docs/logo.jl
#
# It writes docs/src/assets/logo.svg and, in the same design with a dark
# palette, docs/src/assets/logo-dark.svg, which Documenter shows in dark mode.
#
# The graphic is the three baseline families, all leaving the same last
# observation: persistence holds the level, drift carries the trend, and
# seasonal repeats last season's shape. Each carries an interval that opens
# with the horizon. The three colours are Julia's. The design is shared with
# the hex logo of forecastbaselines, the R interface to this package.

using Printf

# --- canvas -----------------------------------------------------------------

const width = 1732
const height = 2000
const hex = "$(width ÷ 2),0 $width,500 $width,1500 $(width ÷ 2),$height 0,1500 0,500"

# --- palettes ---------------------------------------------------------------

# persist_col, drift_col and season_col are Julia's three dots, one per baseline
const light = (
    bg = "#FFFFFF",
    bg_foot = "#EEF3F8",
    border = "#3D4E63",
    ink = "#16212A",
    axis_col = "#CBD6E2",
    persist_col = "#CB3C33",
    drift_col = "#389826",
    season_col = "#9558B2",
)

# the same roles on a dark ground: lighter marks, darker rules
const dark = (
    bg = "#141B24",
    bg_foot = "#1B2532",
    border = "#A9B8C9",
    ink = "#E8EDF2",
    axis_col = "#3A4757",
    persist_col = "#F06B62",
    drift_col = "#5FC24C",
    season_col = "#BC86DA",
)

# --- geometry ---------------------------------------------------------------

const x_start = 215
const x_split = 880
const x_end = 1470
const ybase = 1190

flip(y) = ybase - y
pt(x, y) = @sprintf("%.1f,%.1f", x, flip(y))

# the series: a rising level with a clear season riding on it
level(u) = 250 + 235 * u
season(u) = 140 * sin(2π * 2.25 * u)

const u_hist = range(0, 1; length = 150)
const hist_x = x_start .+ u_hist .* (x_split - x_start)
const hist_y = level.(u_hist) .+ season.(u_hist)

const last_y = level(1) + season(1)
const slope = 235 / (x_split - x_start)

const u_fc = range(0, 1; length = 90)
const fc_x = x_split .+ u_fc .* (x_end - x_split)

# persistence holds the last value; drift carries the trend on without the
# season; seasonal repeats last season's shape from the same level
const persistence = fill(last_y, length(u_fc))
const drift = last_y .+ slope .* (fc_x .- x_split)
const seasonal = last_y .+ (season.(1 .+ u_fc .* 0.62) .- season(1))

# every baseline is probabilistic: the interval opens with the horizon
cone(scale) = 18 .+ scale .* sqrt.(u_fc)

# --- drawing ----------------------------------------------------------------

points(x, y) = join(pt.(x, y), " ")

function line(x, y, col, w)
    return "<polyline points=\"$(points(x, y))\" fill=\"none\" stroke=\"$col\" " *
        "stroke-width=\"$w\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>"
end

function band(x, mid, half, col)
    upper = join(pt.(x, mid .- half), " L ")
    lower = join(reverse(pt.(x, mid .+ half)), " L ")
    return "<path d=\"M $upper L $lower Z\" fill=\"$col\" fill-opacity=\"0.18\"/>"
end

function rule(x1, y1, x2, y2, dash, col)
    return "<line x1=\"$x1\" y1=\"$(flip(y1))\" x2=\"$x2\" y2=\"$(flip(y2))\" " *
        "stroke=\"$col\" stroke-width=\"8\" stroke-dasharray=\"$dash\" " *
        "stroke-linecap=\"round\"/>"
end

function make_logo(p)
    return join(
        [
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"$width\" height=\"$height\" " *
                "viewBox=\"0 0 $width $height\">",
            "<defs>",
            "<linearGradient id=\"g\" x1=\"0\" y1=\"0\" x2=\"0\" y2=\"1\">",
            "<stop offset=\"0\" stop-color=\"$(p.bg)\"/>",
            "<stop offset=\"1\" stop-color=\"$(p.bg_foot)\"/>",
            "</linearGradient>",
            "<clipPath id=\"clip\"><polygon points=\"$hex\"/></clipPath>",
            "</defs>",
            "<polygon points=\"$hex\" fill=\"url(#g)\"/>",
            # clipped so an interval can never bleed past the border
            "<g clip-path=\"url(#clip)\">",
            rule(x_start - 16, 40, x_end + 16, 40, "none", p.axis_col),
            rule(x_split, 870, x_split, 60, "24 26", p.axis_col),
            # the intervals, widest first so the narrower ones stay readable
            band(fc_x, seasonal, cone(132), p.season_col),
            band(fc_x, drift, cone(150), p.drift_col),
            band(fc_x, persistence, cone(118), p.persist_col),
            line(fc_x, seasonal, p.season_col, 26),
            line(fc_x, drift, p.drift_col, 26),
            line(fc_x, persistence, p.persist_col, 26),
            # observed history, on top
            line(hist_x, hist_y, p.ink, 30),
            # where all three leave from
            @sprintf(
                "<circle cx=\"%.0f\" cy=\"%.0f\" r=\"30\" fill=\"%s\"/>",
                x_split, flip(last_y), p.ink
            ),
            "</g>",
            "<text x=\"$(width ÷ 2)\" y=\"1600\" text-anchor=\"middle\" " *
                "font-family=\"Fira Sans, DejaVu Sans, Helvetica, Arial, sans-serif\" " *
                "font-size=\"112\" font-weight=\"600\" letter-spacing=\"1\" fill=\"$(p.ink)\">" *
                "Forecast<tspan fill=\"$(p.season_col)\">Baselines</tspan>.jl</text>",
            "<polygon points=\"$hex\" fill=\"none\" stroke=\"$(p.border)\" " *
                "stroke-width=\"44\" stroke-linejoin=\"round\"/>",
            "</svg>",
        ], "\n"
    ) * "\n"
end

assets = joinpath(@__DIR__, "src", "assets")
mkpath(assets)
write(joinpath(assets, "logo.svg"), make_logo(light))
write(joinpath(assets, "logo-dark.svg"), make_logo(dark))
