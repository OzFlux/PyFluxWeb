import numpy as np
import plotly.graph_objects as go
from nicegui import ui, app

# =====================================================================
# 1. SYNTHETIC DATA GENERATION ENGINE (Pure NumPy)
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

CURRENT_X_MIN = MASTER_TIME[0]
CURRENT_X_MAX = MASTER_TIME[-1]

# Global state flag for WebGL support
HAS_WEBGL = False

# =====================================================================
# 2. THE MIN-MAX DOWN-SAMPLING ENGINE (Pure NumPy Matrix)
# =====================================================================
def min_max_thinning(time_arr, value_arr, x_min, x_max, target_points=6000):
    """Slices view boundaries and thins them using vectorized NumPy matrices."""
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
# 3. DEBOUNCED ROUTING HANDLER (The Principle C Clutch)
# =====================================================================
class DebouncedZoomHandler:
    def __init__(self, callback_func, delay_ms=50):
        self.callback = callback_func
        self.delay_ms = delay_ms
        self.timer_id = None

    def call(self, *args, **kwargs):
        if self.timer_id:
            ui.timer.cancel(self.timer_id)
        self.timer_id = ui.timer(
            interval=self.delay_ms / 1000.0,
            callback=lambda: self._execute(*args, **kwargs),
            once=True
        )

    def _execute(self, *args, **kwargs):
        self.timer_id = None
        self.callback(*args, **kwargs)

# =====================================================================
# 4. INTERACTIVE PLOT CONTROLLER
# =====================================================================
class MinimalResampleApp:
    def __init__(self):
        self.plotly_chart = None
        self.zoom_debouncer = DebouncedZoomHandler(self.process_zoom_recalculation, delay_ms=50)

    async def detect_webgl_capability(self):
        """FIXED: Injects client-side JS to check browser hardware acceleration."""
        global HAS_WEBGL
        try:
            # Native JS canvas probing
            js_query = """
            (function() {
                try {
                    var canvas = document.createElement('canvas');
                    return !!(window.WebGLRenderingContext &&
                        (canvas.getContext('webgl') || canvas.getContext('experimental-webgl')));
                } catch(e) {
                    return false;
                }
            })()
            """
            result = await ui.run_javascript(js_query, timeout=3.0)
            HAS_WEBGL = bool(result)

            if HAS_WEBGL:
                ui.notify("WebGL Hardware Acceleration Detected! Using high-performance Scattergl.", color='positive')
            else:
                ui.notify("WebGL not supported. Falling back to standard SVG Scatter graph.", color='warning')
        except Exception as e:
            print(f"WebGL check timed out or failed: {e}")
            HAS_WEBGL = False

    async def build_layout(self):
        with ui.column().classes('w-full items-center p-4 gap-4'):
            ui.label('NiceGUI Dynamic Resampling - WebGL Diagnostic Edition').classes('text-lg font-bold')

            # Label container to dynamically output current active graphics rendering engine
            self.engine_status = ui.label("Detecting graphics capabilities...").classes('text-sm font-mono text-slate-500')

            self.chart_container = ui.column().classes('w-full h-[600px] border')

            # Critical Step: Await WebGL diagnosis BEFORE doing the initial render pass
            await self.detect_webgl_capability()

            # Show the selected engine explicitly in the text status bar
            self.engine_status.set_text(f"Active Renderer: {'go.Scattergl (GPU Accelerated)' if HAS_WEBGL else 'go.Scatter (Standard SVG)'}")

            self.render_chart()

    def render_chart(self):
        """Constructs the INITIAL chart frame once.
        We do NOT call clear() or rebuild the object in subsequent loops."""
        global CURRENT_X_MIN, CURRENT_X_MAX, HAS_WEBGL

        self.chart_container.clear()

        # Generate the initial thinned dataset
        thinned_time, thinned_value = min_max_thinning(MASTER_TIME, MASTER_VALUE, CURRENT_X_MIN, CURRENT_X_MAX)
        serialized_time = thinned_time.astype(str)

        # Explicitly choose rendering engine based on your configuration preference
        trace_constructor = go.Scattergl if HAS_WEBGL else go.Scatter

        fig = go.Figure()
        fig.add_trace(trace_constructor(
                x=serialized_time,
                y=thinned_value,
                mode='lines+markers',
                line=dict(color='blue', width=1.5),
                marker=dict(color='red', size=4, symbol='circle'),
                name='Sensor Trace'
            ))

        fig.update_layout(
                template='plotly_white',
                uirevision='viewport_lock', # Keeps toolbar states and axes locked
                xaxis=dict(range=[str(CURRENT_X_MIN), str(CURRENT_X_MAX)], type='date'),
                yaxis=dict(title='Value'),
                margin=dict(l=40, r=40, t=20, b=40)
            )

        with self.chart_container:
            # Store the chart object permanently as an instance variable
            self.plotly_chart = ui.plotly(fig).classes('w-full h-full')
            self.plotly_chart.on('plotly_relayout', self.handle_chart_relayout)
            self.plotly_chart.on('plotly_click', self.handle_point_click)

    #def render_chart(self):
        #"""Constructs the interactive Plotly display using the diagnosed rendering engine."""
        #global CURRENT_X_MIN, CURRENT_X_MAX, HAS_WEBGL

        #self.chart_container.clear()

        #thinned_time, thinned_value = min_max_thinning(MASTER_TIME, MASTER_VALUE, CURRENT_X_MIN, CURRENT_X_MAX)
        #serialized_time = thinned_time.astype(str)

        ## FIXED: Choose plot trace constructor object dynamically based on WebGL flag status
        #trace_constructor = go.Scattergl if HAS_WEBGL else go.Scatter

        #fig = go.Figure()
        #fig.add_trace(trace_constructor(
            #x=serialized_time,
            #y=thinned_value,
            #mode='lines+markers',
            #line=dict(color='blue', width=1.5),
            #marker=dict(color='red', size=4, symbol='circle'),
            #name='Sensor Trace'
        #))

        #fig.update_layout(
            #template='plotly_white',
            #uirevision='viewport_lock',
            #xaxis=dict(range=[str(CURRENT_X_MIN), str(CURRENT_X_MAX)], type='date'),
            #yaxis=dict(title='Value'),
            #margin=dict(l=40, r=40, t=20, b=40)
        #)

        #with self.chart_container:
            #self.plotly_chart = ui.plotly(fig).classes('w-full h-full')
            #self.plotly_chart.on('plotly_relayout', self.handle_chart_relayout)
            #self.plotly_chart.on('plotly_click', self.handle_point_click)

    def handle_chart_relayout(self, e):
        global CURRENT_X_MIN, CURRENT_X_MAX
        args = e.args

        if 'xaxis.range[0]' in args and 'xaxis.range[1]' in args:
            x0 = args['xaxis.range[0]']
            x1 = args['xaxis.range[1]']

            try:
                clean_x0 = str(x0).split('.')[0].replace(' ', 'T')
                clean_x1 = str(x1).split('.')[0].replace(' ', 'T')

                if len(clean_x0) == 10: clean_x0 += 'T00:00:00'
                if len(clean_x1) == 10: clean_x1 += 'T00:00:00'

                CURRENT_X_MIN = np.datetime64(clean_x0)
                CURRENT_X_MAX = np.datetime64(clean_x1)
                self.zoom_debouncer.call()
            except Exception as err:
                print(f"Date conversion bypassed: {err}")

        elif 'xaxis.autorange' in args:
            CURRENT_X_MIN = MASTER_TIME[0]
            CURRENT_X_MAX = MASTER_TIME[-1]
            self.zoom_debouncer.call()

    def process_zoom_recalculation(self):
        """FIXED: Uses global ui.update() to push in-place layout and data updates."""
        global CURRENT_X_MIN, CURRENT_X_MAX, HAS_WEBGL

        # 1. Run the rapid NumPy down-sampling math locally in Python
        thinned_time, thinned_value = min_max_thinning(MASTER_TIME, MASTER_VALUE, CURRENT_X_MIN, CURRENT_X_MAX)
        serialized_time = thinned_time.astype(str)

        # 2. Re-instantiate the correct Plotly trace type matching your engine selection
        trace_constructor = go.Scattergl if HAS_WEBGL else go.Scatter

        # 3. Create a fresh figure layout containing the updated data points
        new_fig = go.Figure()
        new_fig.add_trace(trace_constructor(
                x=serialized_time,
                y=thinned_value,
                mode='lines+markers',
                line=dict(color='blue', width=1.5),
                marker=dict(color='red', size=4, symbol='circle'),
                name='Sensor Trace'
            ))

        new_fig.update_layout(
                template='plotly_white',
                uirevision='viewport_lock', # Vital: Locks your active zoom/pan toolbar states
                xaxis=dict(range=[str(CURRENT_X_MIN), str(CURRENT_X_MAX)], type='date'),
                yaxis=dict(title='Value'),
                margin=dict(l=40, r=40, t=20, b=40)
            )

        # 4. Overwrite the internal figure property
        self.plotly_chart.figure = new_fig

        # 5. FIXED: Call global ui.update() and pass the target object container
        ui.update(self.plotly_chart)

    #def process_zoom_recalculation(self):
        #self.render_chart()

    def handle_point_click(self, e):
        args = e.args
        if 'points' in args and len(args['points']) > 0:
            point_info = args['points'][0]
            clicked_timestamp_str = point_info.get('x')

            if clicked_timestamp_str:
                try:
                    clean_ts = str(clicked_timestamp_str).split('.')[0].replace(' ', 'T')
                    if len(clean_ts) == 10:
                        clean_ts += 'T00:00:00'

                    clicked_dt = np.datetime64(clean_ts)
                    time_deltas = np.abs(MASTER_TIME - clicked_dt)
                    closest_index = np.argmin(time_deltas)

                    if time_deltas[closest_index] <= np.timedelta64(15, 'm'):
                        MASTER_VALUE[closest_index] = np.nan
                        ui.notify(f"Excluded Single Spike Point at {clicked_timestamp_str}", color='positive')
                        self.render_chart()
                except Exception as err:
                    print(f"Point click skipped: {err}")

# =====================================================================
# 5. RUNTIME INITIALIZER
# =====================================================================
if __name__ in {"__main__", "__mp_main__", "nicegui"}:
    app_instance = MinimalResampleApp()

    @ui.page('/')
    async def index():
        # Await the layout creation since it runs asynchronous JS calls inside it
        await app_instance.build_layout()

    ui.run(host='127.0.0.1',
           port=8050,
           storage_secret='POC_KEY_2026',
           reload=False,
           title='WebGL Diagnostic Resampling Engine',
           tailwind=True,
           reconnect_timeout=30.0)
    #ui.run(
            #title='WebGL Diagnostic Resampling Engine',
            #storage_secret='POC_KEY_2026',
            #host='127.0.0.1', # Keep local to communicate cleanly with Nginx
            #port=8080,
            #ws_max_size=20_971_520
        #)