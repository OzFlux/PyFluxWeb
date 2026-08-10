import numpy as np
import plotly.graph_objects as go
from nicegui import ui, app

# =====================================================================
# 1. SHARED CORE DATA ENGINE (Used by both ports)
# =====================================================================
print("Generating 500,000 baseline rows of synthetic instrument data...")
np.random.seed(42)
n_points = 500_000

start_dt = np.datetime64("1998-01-01T00:00:00")
delta_30min = np.timedelta64(1800, "s")
MASTER_TIME = start_dt + np.arange(n_points) * delta_30min

noise = np.random.normal(0, 0.2, n_points)
sine_wave = np.sin(np.linspace(0, 500, n_points)) * 5.0
MASTER_VALUE = sine_wave + noise

spike_indices = np.random.choice(np.arange(n_points), size=10, replace=False)
for idx in spike_indices:
    MASTER_VALUE[idx] += np.random.choice([-15.0, 15.0])

# Global shared state pointers
CURRENT_X_MIN = MASTER_TIME[0]
CURRENT_X_MAX = MASTER_TIME[-1]
CURRENT_TOOLBAR_MODE = "zoom"

def min_max_thinning(time_arr, value_arr, x_min, x_max, target_points=6000):
    view_mask = (time_arr >= x_min) & (time_arr <= x_max)
    sliced_time = time_arr[view_mask]
    sliced_value = value_arr[view_mask]
    n_sliced = len(sliced_value)

    if n_sliced <= target_points:
        return sliced_time, sliced_value

    bin_size = n_sliced // (target_points // 2)
    if bin_size < 1:
        return sliced_time, sliced_value

    n_bins = n_sliced // bin_size
    trimmed_len = n_bins * bin_size

    working_time = sliced_time[:trimmed_len]
    working_value = sliced_value[:trimmed_len]

    values_matrix = working_value.reshape(n_bins, bin_size)
    mins_local = np.nanargmin(values_matrix, axis=1)
    maxs_local = np.nanargmax(values_matrix, axis=1)

    row_offsets = np.arange(n_bins) * bin_size
    final_indices = np.unique(np.concatenate([row_offsets + mins_local, row_offsets + maxs_local]))
    final_indices.sort()

    return working_time[final_indices], working_value[final_indices]

# =====================================================================
# 2. THE UNIFIED APPLICATION CONTROLLER
# =====================================================================
class ResampleApp:
    def __init__(self, use_webgl=True):
        self.use_webgl = use_webgl
        self.plotly_chart = None
        # SVG gets a slightly relaxed 150ms debounce to prevent event storms; WebGL stays at 50ms
        delay = 50 if use_webgl else 150
        self.timer_id = None
        self.delay_ms = delay

    def trigger_debounce(self):
        if self.timer_id:
            ui.timer.cancel(self.timer_id)
        self.timer_id = ui.timer(
            interval=self.delay_ms / 1000.0,
            callback=self.process_zoom_recalculation,
            once=True
        )

    def build_layout(self):
        with ui.column().classes('w-full items-center p-4 gap-4'):
            engine_title = "WebGL GPU Accelerated (Port 8050)" if self.use_webgl else "Standard SVG Fallback (Port 8060)"
            ui.label(f'NiceGUI Dynamic Resampling - {engine_title}').classes('text-lg font-bold')

            with ui.row().classes('w-full justify-center gap-4'):
                ui.button('Reset View Axes', on_click=self.hard_reset_axes).classes('bg-slate-700 text-white')

            self.chart_container = ui.column().classes('w-full h-[600px] border')
            self.render_chart()

    def render_chart(self):
        global CURRENT_X_MIN, CURRENT_X_MAX, CURRENT_TOOLBAR_MODE

        if not hasattr(self, 'chart_initialized'):
            self.chart_initialized = False

        if self.use_webgl:
            self.chart_container.clear()

        # 1. Run the rapid NumPy down-sampling math locally in Python
        thinned_time, thinned_value = min_max_thinning(MASTER_TIME, MASTER_VALUE, CURRENT_X_MIN, CURRENT_X_MAX)

        # Cast the NumPy datetime64 array to integer milliseconds for universal WebGL/SVG rendering compatibility
        serialized_time = (thinned_time.astype('datetime64[ms]').astype(np.int64)).tolist()

        # 2. Dynamically assign the correct trace constructor based on the port flag
        trace_constructor = go.Scattergl if self.use_webgl else go.Scatter

        # 3. Build a fresh Plotly figure configuration layout
        fig = go.Figure()
        fig.add_trace(trace_constructor(
            x=serialized_time,
            y=thinned_value,
            mode='lines+markers',
            line=dict(color='blue', width=1.5),
            marker=dict(color='red', size=4, symbol='circle'),
            name='Sensor Trace'
        ))

        # Convert the boundary limits to millisecond integers to match the axis type
        x_min_ms = int(CURRENT_X_MIN.astype('datetime64[ms]').astype(np.int64))
        x_max_ms = int(CURRENT_X_MAX.astype('datetime64[ms]').astype(np.int64))

        fig.update_layout(
            template='plotly_white',
            dragmode=CURRENT_TOOLBAR_MODE,
            # Explicitly force the axis to recognize incoming numbers as a Date timeline
            xaxis=dict(range=[x_min_ms, x_max_ms], type='date', autorange=False),
            yaxis=dict(title='Value', autorange=True),
            margin=dict(l=40, r=40, t=20, b=40)
        )

        if self.use_webgl:
            with self.chart_container:
                self.plotly_chart = ui.plotly(fig).classes('w-full h-full')
                self.plotly_chart.on('plotly_relayout', self.handle_chart_relayout)
                self.plotly_chart.on('plotly_click', self.handle_point_click)
        else:
            # SVG Setup: Uses an explicit class attribute flag instead of framework internals
            if not self.chart_initialized:
                self.chart_container.clear()
                with self.chart_container:
                    self.plotly_chart = ui.plotly(fig).classes('w-full h-full')
                    self.plotly_chart.on('plotly_relayout', self.handle_chart_relayout)
                    self.plotly_chart.on('plotly_click', self.handle_point_click)
                self.chart_initialized = True
            else:
                self.plotly_chart.figure = fig
                ui.update(self.plotly_chart)

    def handle_chart_relayout(self, e):
        global CURRENT_X_MIN, CURRENT_X_MAX, CURRENT_TOOLBAR_MODE
        args = e.args

        if 'dragmode' in args:
            CURRENT_TOOLBAR_MODE = args['dragmode']
            return

        if 'xaxis.range[0]' in args and 'xaxis.range[1]' in args:
            try:
                clean_x0 = str(args['xaxis.range[0]']).split('.')[0].replace(' ', 'T')
                clean_x1 = str(args['xaxis.range[1]']).split('.')[0].replace(' ', 'T')
                if len(clean_x0) == 10: clean_x0 += 'T00:00:00'
                if len(clean_x1) == 10: clean_x1 += 'T00:00:00'

                CURRENT_X_MIN = np.datetime64(clean_x0)
                CURRENT_X_MAX = np.datetime64(clean_x1)
                self.trigger_debounce()
            except Exception as err:
                print(f"Date conversion skipped: {err}")

        elif 'xaxis.autorange' in args or len(args) == 0:
            self.hard_reset_axes()

    def process_zoom_recalculation(self):
        self.render_chart()

    def hard_reset_axes(self):
        global CURRENT_X_MIN, CURRENT_X_MAX
        CURRENT_X_MIN = MASTER_TIME[0]
        CURRENT_X_MAX = MASTER_TIME[-1]
        ui.notify("Axis Bounds Reset", color='info')
        self.render_chart()

    def handle_point_click(self, e):
        """Processes single point selections, handling both numeric epochs (SVG) and date strings (WebGL)."""
        args = e.args
        if 'points' in args and len(args['points']) > 0:
            clicked_point = args['points'][0]
            raw_x = clicked_point.get('x')

            if raw_x is not None:
                try:
                    # Detect and handle raw integer millisecond epochs (SVG) vs standard string datetimes (WebGL)
                    if isinstance(raw_x, (int, float)) or (isinstance(raw_x, str) and raw_x.isdigit()):
                        clicked_dt = np.datetime64(int(raw_x), 'ms')
                    else:
                        clean_ts = str(raw_x).split('.')[0].replace(' ', 'T')
                        if len(clean_ts) == 10: clean_ts += 'T00:00:00'
                        clicked_dt = np.datetime64(clean_ts)

                    # Locate the closest absolute matching point index inside the master time array
                    time_deltas = np.abs(MASTER_TIME - clicked_dt)
                    closest_index = np.argmin(time_deltas)

                    # Mask out the point inside the master array permanently
                    MASTER_VALUE[closest_index] = np.nan
                    ui.notify(f"Excluded Point index {closest_index} at {clicked_dt}", color='positive')

                    # If using SVG, wipe out the old elements to ensure a clean re-draw of vector segments
                    if not self.use_webgl:
                        self.chart_container.clear()
                        self.chart_initialized = False

                    self.render_chart()
                except Exception as err:
                    print(f"Click parsing error: {err}")

# =====================================================================
# 3. MULTI-PORT MULTIPLEXER RUNTIME
# =====================================================================
if __name__ in {"__main__", "__mp_main__", "nicegui"}:
    import sys

    # Check command line arguments to decide which port engine instance to launch
    # Usage: python3 poc_resample.py --svg  OR  python3 poc_resample.py --webgl
    run_svg = "--svg" in sys.argv

    if run_svg:
        app_instance = ResampleApp(use_webgl=False)
        @ui.page('/')
        def index(): app_instance.build_layout()
        ui.run(title='SVG Debug Port', port=8060)
    else:
        app_instance = ResampleApp(use_webgl=True)
        @ui.page('/')
        def index(): app_instance.build_layout()
        ui.run(title='WebGL Production Port', port=8050)