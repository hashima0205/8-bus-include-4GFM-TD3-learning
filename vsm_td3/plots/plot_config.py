"""Publication style, panel geometry in millimetres, and figure selections."""
DPI = 600
FONT = "TakaoPGothic"
FONT_SIZE = 8.8
SMALL_FONT = 7.4
AXIS_WIDTH = .60
PDF_CELL_EDGE_WIDTH = .36
TICK_WIDTH = .60
TICK_LENGTH = 2.7
COLORMAP = "viridis"
MISSING_COLOR = "#d8d8d8"
PROBABILITY_LIMITS = (0, 1)
X_TICKS = [.5,.6,.7,.8,.9,1.]
Y_TICKS = [2.580,2.585,2.590,2.595,2.600,2.605]
X_LABEL = r"有効電力指令値 $P_{\mathrm{set},1}$ [p.u.]"
Y_LABEL = r"負荷コンダクタンス $G_{\mathrm{load}}$ [p.u.]"
P_LABEL = "安全確率"
HAZARDS = ("加速脱調", "減速脱調")
SUFFIXES = ("acceleration","deceleration")
METHODS = {
    "fixed_horizon": ("固定ホライゾン", "#0072B2", "-", "o"),
    "scheduled_horizon": ("スケジューリング", "#D55E00", "--", "s"),
    "fine_scheduled_horizon": ("スケジューリング（細分化）", "#009E73", "-.", "^"),
    "randomized_horizon": ("ランダム化", "#8D5190", ":", "D"),
}
INDIVIDUAL_SIZE = (88, 68)
INDIVIDUAL_AXES = (18.5, 12.0, 48.0, 51.0)
INDIVIDUAL_COLORBAR = (70.0, 12.0, 2.6, 51.0)
PAIR_SIZE = (166, 74)
PAIR_AXES = ((18, 13, 55, 52), (90, 13, 55, 52))
PAIR_COLORBAR = (150, 13, 2.6, 52)
WIDE_SIZE = (178, 77)
A4_SIZE = (166, 161)

