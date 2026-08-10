import os
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pathlib import Path
import platform
import json
import hashlib

import xarray as xr
import pandas
import numpy
from configobj import ConfigObj
from nicegui import app, events, ui
from plotly.subplots import make_subplots
import plotly.graph_objects as go

# =====================================================================
# GLOBAL PATH DEFINITIONS (Separating App Settings from Site Data)
# =====================================================================
BASE_SETTINGS_DIR = "/mnt/data/auto/settings"
BASE_SITES_DIR = "/mnt/data/auto/sites"

# Explicit path to the secured user access configuration file
USER_CONFIG_PATH = os.path.join(BASE_SETTINGS_DIR, "user_access.json")


def load_user_database():
    """
    Reads the restricted user access mapping file dynamically from disk.
    Called on-demand during login attempts to ensure real-time credential updates.
    """
    if not os.path.exists(USER_CONFIG_PATH):
        print(f"Critical Security Error: Configuration file missing at {USER_CONFIG_PATH}")
        return {}

    try:
        with open(USER_CONFIG_PATH, 'r') as f:
            return json.load(f)
    except PermissionError:
        print(f"Security Exception: PyFluxWeb lacks operating system permission to read {USER_CONFIG_PATH}")
        return {}
    except Exception as e:
        print(f"Error loading user database: {e}")
        return {}

# --- 1. Data State Container ---

@dataclass
class DataState:
    """Holds the application state for a single user session."""
    config: Optional[ConfigObj] = None
    config_path: str = ""

    # Generalized datasets for L1/L2 or L3 workflows
    ds_in: Optional[xr.Dataset] = None
    ds_out: Optional[xr.Dataset] = None
    mode: str = "L2"  # "L2" (Standard) or "L3" (Audit)

    current_variable: Optional[str] = None
    current_group: Optional[str] = None
    is_loading: bool = False
    site_name: str = "No File Loaded"

    # Stores live, cross-variable covariate lists in memory before "APPLY" is clicked
    # Key: dependent_variable_name -> Value: list of covariate strings
    pending_dependencies: Dict[str, List[str]] = field(default_factory=dict)

    def apply_range_mask(self, var_name: str, lower: Optional[float], upper: Optional[float]):
        """Applies a range mask using ds_in as source and updates ds_out."""
        if self.ds_in is None or self.ds_out is None:
            return

        data_source = self.ds_in[var_name].values.copy()
        flag_name = f"{var_name}_QCFlag"

        if flag_name not in self.ds_out:
            self.ds_out[flag_name] = self.ds_out[var_name].copy(deep=True)
            self.ds_out[flag_name].values[:] = 0

        flags = self.ds_out[flag_name].values
        mask = numpy.full(data_source.shape, False)
        if lower is not None: mask |= (data_source < lower)
        if upper is not None: mask |= (data_source > upper)

        data_source[mask] = numpy.nan
        flags[mask] = 2

        self.ds_out[var_name].values = data_source
        self.ds_out[flag_name].values = flags

    def load_config(self, path: str):
        """Standard L1/L2 loading with PyFluxPro compatible ConfigObj settings."""
        self.mode = "L2"
        self.config_path = path

        # Load existing config while enforcing specific formatting
        self.config = ConfigObj(
                path,
                indent_type="    ",
                list_values=False,
                write_empty_values=True
            )

        files_sec = self.config.get('Files', {})
        base_path = files_sec.get('file_path', '')
        l1_path = os.path.join(base_path, files_sec.get('in_filename', ''))
        l2_path = os.path.join(base_path, files_sec.get('out_filename', ''))

        self.ds_in = xr.open_dataset(l1_path)
        self.ds_out = xr.open_dataset(l2_path)
        self.site_name = self.ds_in.attrs.get('site_name', 'Unknown Site')

        # Initialize the transient memory with whatever is already in the file
        self.pending_dependencies.clear()
        if self.config and 'Variables' in self.config:
            for v_name in self.config['Variables']:
                v_sec = self.config['Variables'][v_name]
                if 'DependencyCheck' in v_sec:
                    raw_deps = v_sec['DependencyCheck'].get('source', '')
                    if raw_deps:
                        self.pending_dependencies[v_name] = [d.strip() for d in str(raw_deps).split(',') if d.strip()]

    def load_nc_direct(self, path: str):
        """L3 Audit loading workflow with PyFluxPro compatible ConfigObj settings."""
        self.mode = "L3"
        self.config_path = path
        self.ds_in = xr.open_dataset(path)
        self.ds_out = xr.open_dataset(path)

        # Initialize ConfigObj with specific PyFluxPro requirements
        self.config = ConfigObj(
                indent_type="    ",
                list_values=False,
                write_empty_values=True
            )
        self.config['Variables'] = {}
        self.site_name = self.ds_in.attrs.get('site_name', 'L3 Audit Mode')

    def get_cleaned_data(self, var_name: str, source: str = "in"):
        """Slices the xarray and handles missing values."""
        ds = self.ds_in if source == "in" else self.ds_out
        if ds is None or var_name not in ds:
            return None, None
        raw_data = ds[var_name].values[:, 0, 0]
        cleaned_data = numpy.where(raw_data == -9999, numpy.nan, raw_data)
        return ds['time'].values, cleaned_data

    def get_fingerprint_data(self, var_name: str, source: str = "in"):
        """Reshapes 1D time series into 2D for Heatmaps."""
        time_data, cleaned_data = self.get_cleaned_data(var_name, source)
        if cleaned_data is None:
            return None, None, None
        time_objs = pandas.to_datetime(time_data)
        time_diff = time_objs[1] - time_objs[0]
        samples_per_day = int(pandas.Timedelta(days=1) / time_diff)
        first_time = time_objs[0]
        pad_start = int((first_time.hour * 60 + first_time.minute) / (time_diff.seconds / 60))
        last_time = time_objs[-1]
        pad_end = samples_per_day - 1 - int((last_time.hour * 60 + last_time.minute) / (time_diff.seconds / 60))
        padded_data = numpy.pad(cleaned_data, (pad_start, pad_end), mode='constant', constant_values=numpy.nan)
        num_days = len(padded_data) // samples_per_day
        z_data = padded_data.reshape((num_days, samples_per_day))
        y_axis = [first_time.date() + pandas.Timedelta(days=i) for i in range(num_days)]
        x_axis = numpy.arange(samples_per_day) * (24.0 / samples_per_day)
        return x_axis, y_axis, z_data

    def get_var_config(self, var_name: str) -> dict:
        if not self.config or 'Variables' not in self.config: return {}
        return self.config['Variables'].get(var_name, {})

    def get_range_limits(self, var_name: str) -> tuple[Optional[float], Optional[float]]:
        rc = self.get_var_config(var_name).get('RangeCheck', {})
        def to_float(val):
            try: return float(val) if val is not None else None
            except: return None
        return to_float(rc.get('lower')), to_float(rc.get('upper'))

    def get_min_max_thinned(self, ldt, data, target_points=10000):
        """
        Reduces data size for UI rendering while preserving extreme
        outliers (spikes) across long time series.
        """
        n = len(data)
        if n <= target_points:
            return ldt, data

        bin_size = n // (target_points // 2)
        if bin_size < 1: return ldt, data

        n_bins = n // bin_size
        trimmed_len = n_bins * bin_size

        data_reshaped = data[:trimmed_len].reshape(n_bins, bin_size)

        try:
            mins_idx = numpy.nanargmin(data_reshaped, axis=1)
            maxs_idx = numpy.nanargmax(data_reshaped, axis=1)
        except ValueError:
            return ldt[::bin_size], data[::bin_size]

        row_offsets = numpy.arange(n_bins) * bin_size
        final_indices = numpy.unique(numpy.concatenate([
                row_offsets + mins_idx,
                row_offsets + maxs_idx
            ]))

        final_indices.sort()
        return ldt[final_indices], data[final_indices]


# --- 2. Authentication Logic & Access Gateway ---

def verify_login(username_input, password_input):
    """Checks user credentials against our external dynamic JSON config file."""
    username = username_input.value.strip()
    password = password_input.value

    user_db = load_user_database()

    if username in user_db:
        input_hash = hashlib.sha256(password.encode()).hexdigest()
        if input_hash == user_db[username]['password_hash']:
            app.storage.user['authenticated'] = True
            app.storage.user['username'] = username
            app.storage.user['allowed_sites'] = user_db[username]['allowed_sites']

            ui.notify(f"Welcome back, {username}!", color='positive')
            ui.navigate.to('/')
            return

    ui.notify("Invalid username or password.", color='negative')


def execute_logout():
    """Clears user authentication cache and redirects back to the secure login gate."""
    app.storage.user.clear()
    ui.navigate.to('/')


# --- 3. Main Application Class ---

class QCApp:
    def __init__(self):
        self.state = DataState()
        self.group_view_mode = "in"  # Default to "Before" (ds_in)
        self.group_definitions = {
                    "L2": {
                        "Radiation": {"patterns": ["Fsd", "Fsu", "Fld", "Flu", "Fn"],
                                      "matches": []},
                        "Covariances": {"patterns": ["UxA", "UxC", "UxT", "UyA", "UyC", "UyT", "UzA", "UzC", "UzT"],
                                        "matches": []},
                        "Fluxes": {"patterns": ["Fa", "Fco2", "Fe", "Fh", "Fm", "ustar"],
                                   "matches": []},
                        "Meteorology": {"patterns": ["AH", "CO2", "H2O", "Precip", "RH", "SH", "Ta", "VP", "Wd", "Ws", "ps"],
                                        "matches": []},
                        "Soil temperature": {"patterns": ["Ts"],
                                             "matches": []},
                        "Soil moisture": {"patterns": ["Sws"],
                                          "matches": []},
                        "Soil heat flux": {"patterns": ["Fg"],
                                           "matches": []},
                    },
                    "L3": {
                        "Radiation": {"patterns": ["Fsd", "Fsu", "Fld", "Flu", "Fn"],
                                      "matches": []},
                        "Fluxes": {"patterns": ["Fa", "Fco2", "Fe", "Fh", "Fm", "ustar"],
                                   "matches": []},
                        "Meteorology": {"patterns": ["AH", "CO2", "H2O", "Precip", "RH", "SH", "Ta", "VP", "Wd", "Ws", "ps"],
                                        "matches": []},
                        "Soil": {"patterns": ["Ts", "Sws", "Fg", "Precip"],
                                 "matches": []},
                        "GERI": {"patterns": ["Precip", "Sws", "Ta", "Ts"],
                                 "matches": []},
                        }
                    }

    def build_ui(self):
        current_user = app.storage.user.get('username', 'Unknown')

        with ui.row().classes('w-full items-center pb-4'):
                    ui.button('Choose File', icon='folder', on_click=self.pick_file)
                    ui.button('Save', icon='save', on_click=self.save_all).props('color=primary')
                    ui.button('Logout', icon='logout', on_click=execute_logout).props('outline')

                    if current_user == 'admin':
                        ui.button('Shutdown', icon='power_settings_new', on_click=self.confirm_shutdown).props('color=negative')

                    with ui.row().classes('ml-auto items-center gap-4'):
                        ui.label(f'User: {current_user}').classes('text-xs text-slate-500 font-medium')
                        ui.label().bind_text_from(self.state, 'site_name').classes('font-bold')

        with ui.row().classes('w-full no-wrap'):
            with ui.column().style('width: 250px; height: 800px; border-right: 1px solid #ccc'):
                with ui.scroll_area().classes('flex-grow w-full border'):
                    self.tree = ui.tree([
                        {'id': 'groups_root', 'label': 'Groups', 'children': []},
                        {'id': 'variables_root', 'label': 'Variables', 'children': []}
                    ], label_key='label', node_key='id', on_select=self.handle_tree_selection)

            with ui.column().style('width: 1000px; height: 800px'):
                self.plot_container = ui.column().classes('w-full h-full border p-2')
                with self.plot_container:
                    ui.label('Select a variable or group to begin.').classes('absolute-center text-grey')

    async def pick_file(self):
        """Triggered by 'Choose File' button."""
        # FIXED: Set the opening folder to BASE_SITES_DIR for all users.
        # The update_grid method will automatically restrict the displayed site folders.
        default_picker_root = BASE_SITES_DIR

        result = await local_file_picker(default_picker_root)
        if result:
            self.plot_container.clear()
            with self.plot_container:
                ui.label('Select a variable or group to begin.').classes('absolute-center text-grey')

            path = result[0]
            if path.lower().endswith('.nc'):
                self.state.load_nc_direct(path)
            else:
                self.state.load_config(path)

            self.update_tree()
            ui.notify(f"Loaded in {self.state.mode} mode")

    #async def pick_file(self):
        #"""Triggered by 'Choose File' button."""
        #allowed_sites = app.storage.user.get('allowed_sites', [])
        #default_picker_root = BASE_SITES_DIR if 'all' in allowed_sites else os.path.join(BASE_SITES_DIR, allowed_sites[0])

        #result = await local_file_picker(default_picker_root)
        #if result:
            #self.plot_container.clear()
            #with self.plot_container:
                #ui.label('Select a variable or group to begin.').classes('absolute-center text-grey')

            #path = result[0]
            #if path.lower().endswith('.nc'):
                #self.state.load_nc_direct(path)
            #else:
                #self.state.load_config(path)

            #self.update_tree()
            #ui.notify(f"Loaded in {self.state.mode} mode")

    def update_tree(self):
        source_ds = self.state.ds_out
        if source_ds is None: return

        mode = str(self.state.mode).upper().strip() if self.state.mode else "L2"
        all_nc_vars = [v for v in source_ds.data_vars.keys() if not v.endswith("_QCFlag")]

        group_nodes = []
        active_definitions = self.group_definitions.get(mode, self.group_definitions["L2"])
        vetted_vars_l3 = set()

        for group_name, info in active_definitions.items():
            patterns = info["patterns"]
            if mode == "L3":
                match_list = [v for v in all_nc_vars if v in patterns]
                vetted_vars_l3.update(match_list)

                if group_name == "Soil":
                    order_map = {"Precip": 0, "Sws": 1, "Ts": 2, "Fg": 3}
                    match_list.sort(key=lambda v: order_map.get(v, 99))
                else:
                    match_list.sort()
            else:
                match_list = sorted([v for v in all_nc_vars if v.split("_")[0] in patterns])

            info["matches"] = match_list

            if match_list:
                children = [{'id': f'group_var:{group_name}:{v}', 'label': v} for v in match_list]
                group_nodes.append({'id': f'group:{group_name}', 'label': group_name, 'children': children})

        display_vars = sorted(list(vetted_vars_l3)) if mode == "L3" else sorted(all_nc_vars)
        variable_nodes = [{'id': f'var:{v}', 'label': v} for v in display_vars]

        self.tree.props['nodes'] = [
                {'id': 'groups_root', 'label': 'Groups', 'children': group_nodes},
                {'id': 'variables_root', 'label': 'Variables', 'children': variable_nodes},
            ]
        self.tree.update()
        try:
            self.tree.expand(['groups_root', 'variables_root'])
        except:
            pass

    def handle_plot_selection(self, e):
        """Captures mouse drag, rounds to full days, and adds to pending exclusions."""
        selection_range = e.args.get('range', {}).get('x')

        if selection_range and len(selection_range) == 2:
            start_dt = pandas.to_datetime(selection_range[0])
            end_dt = pandas.to_datetime(selection_range[1])

            formatted_start = start_dt.strftime('%Y-%m-%d')
            formatted_end = (end_dt + pandas.Timedelta(days=1)).strftime('%Y-%m-%d')

            self.exclude_start.value = formatted_start
            self.exclude_end.value = formatted_end

            self.add_exclusion_to_list()

    def handle_tree_selection(self, e):
        mode = self.state.mode
        node_id = e.value
        if not node_id or ':' not in node_id: return
        node_type, name = node_id.split(':', 1)
        self.plot_container.clear()
        with self.plot_container:
            if node_type == 'group':
                matches = self.group_definitions[mode][name]["matches"]
                self.render_group_area(name, matches)
            elif node_type == 'var' or node_type == 'group_var':
                self.render_single_plot(name)

    def remove_covariate_from_list(self):
        """Moves the selected variable from active covariates back and updates cache instantly."""
        selected = self.covariate_list.value
        var_name = self.state.current_variable
        if not selected or not var_name:
            ui.notify('Select an active covariate to remove.', color='warning')
            return

        available = list(self.covariate_select.options)
        active = list(self.covariate_list.options)

        active.remove(selected)
        available.append(selected)

        self.covariate_select.options = sorted(available)
        self.covariate_list.options = sorted(active)

        self.state.pending_dependencies[var_name] = sorted(active)

        self.covariate_list.value = None
        self.covariate_select.value = selected

        self.covariate_select.update()
        self.covariate_list.update()
        ui.notify(f'Removed {selected} from pending covariates (Staged).')

    def render_group_area(self, group_name, var_list):
        """Sets up the plot area with Before/After toggles."""
        with ui.row().classes('w-full items-center justify-between pb-2'):
            with ui.row():
                self.btn_before = ui.button('Before', on_click=lambda: self.set_group_data('in')) \
                        .props('color=primary')
                self.btn_after = ui.button('After', on_click=lambda: self.set_group_data('out')) \
                        .props('color=grey')

            with ui.row():
                ui.button('Time Series', on_click=lambda: self.display_group_plot(var_list, 'ts'))
                ui.button('Fingerprints', on_click=lambda: self.display_group_plot(var_list, 'fp'))

        self.current_group_vars = var_list
        self.current_plot_type = 'ts'
        self.group_plot_display = ui.column().classes('w-full h-full')
        self.display_group_plot(var_list, 'ts')

    def display_group_plot(self, var_list, plot_type):
        """Unified cross-platform SVG display for group charts."""
        self.current_plot_type = plot_type
        self.group_plot_display.clear()
        source_key = self.group_view_mode

        available_vars = [v for v in var_list if v in self.state.ds_in and not v.endswith("_QCFlag")]
        if not available_vars: return
        n_vars = len(available_vars)

        trace_type = go.Scatter
        style_group = dict(
                mode='lines',
                line=dict(color='blue', width=1.5),
                showlegend=False
            )

        if plot_type == 'ts':
            fig = make_subplots(rows=n_vars, cols=1, shared_xaxes=True, vertical_spacing=0.02)

            for i, var in enumerate(available_vars):
                ldt, data = self.state.get_cleaned_data(var, source_key)

                fig.add_trace(
                        trace_type(x=ldt, y=data, name=var, **style_group),
                        row=i+1, col=1
                    )

                fig.update_yaxes(title_text=var, row=i+1, col=1)
        else:
            fig = make_subplots(rows=1, cols=n_vars, shared_yaxes=True, horizontal_spacing=0.02)
            for i, var in enumerate(available_vars):
                x, y, z = self.state.get_fingerprint_data(var, source_key)
                if z is not None:
                    fig.add_trace(go.Heatmap(z=z, x=x, y=y, colorscale="Jet", showscale=False), row=1, col=i+1)

        fig.update_layout(
                height=max(700, 200 * n_vars),
                margin=dict(l=80, r=20, t=40, b=40),
                template='plotly_white',
                showlegend=False
            )

        with self.group_plot_display:
            ui.plotly(fig).classes('w-full h-full')

    def render_single_plot(self, var_name):
        self.state.current_variable = var_name
        lower, upper = self.state.get_range_limits(var_name)
        self.single_plot_display = ui.column().classes('w-full h-[85%]')

        with ui.column().classes('w-full border-t bg-slate-50'):
            with ui.row().classes('w-full items-center justify-between pr-4'):
                with ui.tabs(on_change=lambda e: self.toggle_button_visibility(e.value)).props('align=left').classes('flex-grow') as self.tabs:
                    self.t1 = ui.tab('Range Check')
                    self.t2 = ui.tab('Exclude Dates')
                    self.t3 = ui.tab('Depends On')
                    self.t4 = ui.tab('Filters')
                    self.t5 = ui.tab('Stats')

                ui.button('APPLY', icon='check', on_click=self.apply_qc_settings).props('color=positive dense outline')

                with ui.tab_panels(self.tabs, value=self.t1).classes('w-full bg-transparent'):
                    with ui.tab_panel(self.t1):
                        with ui.row().classes('items-center gap-4'):
                            self.range_max = ui.number('Upper', value=upper).classes('w-32').props('outlined dense')
                            self.range_min = ui.number('Lower', value=lower).classes('w-32').props('outlined dense')

                    with ui.tab_panel(self.t2):
                        with ui.row().classes('items-center gap-4 w-full'):
                            self.exclude_start = ui.input('Start (YYYY-MM-DD HH:MM)').classes('w-44').props('outlined dense')
                            self.exclude_end = ui.input('End (YYYY-MM-DD HH:MM)').classes('w-44').props('outlined dense')
                            ui.button(icon='add', on_click=self.add_exclusion_to_list).props('flat dense')
                            self.exclude_list_display = ui.select(options=[], label='Pending Exclusions') \
                                    .classes('flex-grow').props('outlined dense')
                            ui.button(icon='delete', on_click=self.delete_selected_exclusion) \
                                    .props('flat dense color=negative')

                    with ui.tab_panel(self.t3):
                        available_covariates = self._get_permissible_covariates(var_name)

                        if var_name not in self.state.pending_dependencies:
                            self.state.pending_dependencies[var_name] = []
                        existing_dependencies = self.state.pending_dependencies[var_name]

                        for dep in existing_dependencies:
                            if dep in available_covariates:
                                available_covariates.remove(dep)

                        with ui.row().classes('items-center gap-4 w-full'):
                            self.covariate_select = ui.select(
                                    options=sorted(available_covariates),
                                    label='Available Covariates'
                                    ).classes('w-64').props('outlined dense')

                            self.btn_add_covariate = ui.button(
                                    icon='add',
                                    on_click=self.add_covariate_to_list
                                    ).props('flat dense')

                            self.covariate_list = ui.select(
                                    options=sorted(existing_dependencies),
                                    label='Active Covariates for this Variable'
                                    ).classes('flex-grow').props('outlined dense')

                            self.btn_remove_covariate = ui.button(
                                    icon='delete',
                                    on_click=self.remove_covariate_from_list
                                    ).props('flat dense color=negative')

                    with ui.tab_panel(self.t4):
                        var_sec = {}
                        if self.state.config and 'Variables' in self.state.config:
                            var_sec = self.state.config['Variables'].get(var_name, {})

                        init_diurnal = 'DiurnalCheck' in var_sec
                        init_mad = 'MADCheck' in var_sec

                        existing_num_std = var_sec.get('DiurnalCheck', {}).get('num_std', 3.0)
                        existing_zfc = var_sec.get('MADCheck', {}).get('zfc', 5.5)

                        def handle_diurnal_change(e):
                            if e.value: self.chk_mad.value = False

                        def handle_mad_change(e):
                            if e.value: self.chk_diurnal.value = False

                        with ui.row().classes('items-center gap-6 w-full h-8 p-0 m-0'):
                            with ui.row().classes('items-center gap-2'):
                                self.chk_diurnal = ui.checkbox(value=init_diurnal, on_change=handle_diurnal_change).props('dense')
                                ui.label('DIURNAL').classes('text-xs font-bold text-slate-700')
                                self.filter_num_std = ui.number(
                                                        value=float(existing_num_std),
                                                        format='%.1f'
                                                        ).classes('w-16').props('outlined dense')
                                ui.label('Std Dev').classes('text-xs font-medium text-slate-500')

                            ui.label('|').classes('text-slate-300 font-light hidden sm:block')

                            with ui.row().classes('items-center gap-2'):
                                self.chk_mad = ui.checkbox(value=init_mad, on_change=handle_mad_change).props('dense')
                                ui.label('ONEFLUX MAD').classes('text-xs font-bold text-slate-700')
                                self.filter_zfc = ui.number(
                                                        value=float(existing_zfc),
                                                        format='%.1f'
                                                        ).classes('w-16').props('outlined dense')
                                ui.label('Z-Score').classes('text-xs font-medium text-slate-500')

                    with ui.tab_panel(self.t5):
                        with ui.row().classes('w-full items-start justify-between text-xs font-semibold text-slate-700 p-0 m-0').style('line-height: 1.2;'):
                            with ui.column().classes('gap-1').style('min-width: 220px;'):
                                with ui.row().classes('w-full justify-between gap-4'):
                                    ui.label('Range check')
                                    self.stat_range = ui.label('-')
                                with ui.row().classes('w-full justify-between gap-4'):
                                    ui.label('Exclude dates')
                                    self.stat_dates = ui.label('-')

                            with ui.column().classes('gap-1').style('min-width: 220px;'):
                                with ui.row().classes('w-full justify-between gap-4'):
                                    ui.label('Dependency')
                                    self.stat_depend = ui.label('-')
                                with ui.row().classes('w-full justify-between gap-4'):
                                    ui.label('Filter')
                                    self.stat_filter = ui.label('-')

                            with ui.column().classes('gap-1 font-bold text-slate-900').style('min-width: 220px; border-left: 1px solid #e2e8f0; padding-left: 16px;'):
                                with ui.row().classes('w-full justify-between gap-4'):
                                    ui.label('Cleaned')
                                    self.stat_cleaned = ui.label('-')

        self.update_single_plot()

    def update_single_plot(self):
        """Dynamic styling, live statistics, and unified SVG line rendering."""
        self.single_plot_display.clear()
        var_name = self.state.current_variable

        time_in, data_in = self.state.get_cleaned_data(var_name, "in")
        time_out, data_out = self.state.get_cleaned_data(var_name, "out")

        # --- ARRAYS PROFILING MATH FOR THE STATS PANEL ---
        flag_name = f"{var_name}_QCFlag"
        if flag_name in self.state.ds_out:
            flags = self.state.ds_out[flag_name].values.flatten()
            total_points = len(flags)
            denom = total_points if total_points > 0 else 1

            cnt_range = numpy.count_nonzero(flags == 2)
            cnt_dates = numpy.count_nonzero(flags == 6)
            cnt_depend = numpy.count_nonzero(flags == 23)
            cnt_filter = numpy.count_nonzero((flags == 4) | (flags == 24))
            cnt_cleaned = numpy.count_nonzero(flags == 0)

            self.stat_range.text = f"{cnt_range:,} ({100.0 * cnt_range / denom:.1f}%)"
            self.stat_dates.text = f"{cnt_dates:,} ({100.0 * cnt_dates / denom:.1f}%)"
            self.stat_depend.text = f"{cnt_depend:,} ({100.0 * cnt_depend / denom:.1f}%)"
            self.stat_filter.text = f"{cnt_filter:,} ({100.0 * cnt_filter / denom:.1f}%)"
            self.stat_cleaned.text = f"{cnt_cleaned:,} ({100.0 * cnt_cleaned / denom:.1f}%)"
        # ---------------------------------------------------------

        if not hasattr(self, 'current_dragmode'):
            self.current_dragmode = 'zoom'

        trace_type = go.Scatter
        style_out = dict(mode='lines', line=dict(color='blue', width=1.5))
        style_in = dict(line=dict(color='red', width=1))

        with self.single_plot_display:
            with ui.row().classes('absolute z-10 m-2'):
                self.mode_btn = ui.button(
                        icon='search' if self.current_dragmode == 'select' else 'crop_free',
                        on_click=self.toggle_drag_mode
                        ).props('round color=primary elevated')
                self.mode_btn.set_visibility(self.tabs.value == self.t2)

            fig = go.Figure()

            if self.state.mode == "L2":
                fig.add_trace(trace_type(
                        x=time_in, y=data_in, name="L1",
                        yaxis="y1",
                        **style_in
                    ))

            fig.add_trace(trace_type(
                    x=time_out, y=data_out, name=self.state.mode,
                    yaxis="y2",
                    connectgaps=False,
                    **style_out
                ))

            fig.update_layout(
                    dragmode=self.current_dragmode,
                    template='plotly_white',
                    showlegend=False,
                    margin=dict(l=60, r=60, t=10, b=40),
                    yaxis=dict(title=f"{var_name} (Source)"),
                    yaxis2=dict(overlaying="y", side="right", title=f"{var_name} (Current)"),
                    uirevision='constant'
                )

            self.plotly_chart = ui.plotly(fig) \
                    .on('plotly_selected', self.handle_plot_selection) \
                    .classes('w-full h-full')

    def set_group_data(self, mode):
        """Toggles between ds_in and ds_out and refreshes the group plot."""
        self.group_view_mode = mode
        self.btn_before.props(f'color={"primary" if mode == "in" else "grey"}')
        self.btn_after.props(f'color={"primary" if mode == "out" else "grey"}')
        self.display_group_plot(self.current_group_vars, self.current_plot_type)

    def toggle_button_visibility(self, tab_name):
        """Updates visibility when switching tabs."""
        if hasattr(self, 'mode_btn'):
            is_exclude_tab = (tab_name == 'Exclude Dates' or tab_name == self.t2)
            self.mode_btn.set_visibility(is_exclude_tab)

            if not is_exclude_tab and self.current_dragmode == 'select':
                self.toggle_drag_mode()

    def toggle_drag_mode(self):
        """Instantly toggles dragmode via JavaScript to preserve plot zoom level."""
        self.current_dragmode = 'select' if self.current_dragmode == 'zoom' else 'zoom'
        self.mode_btn.props(f'icon={"search" if self.current_dragmode == "select" else "crop_free"}')

        ui.run_javascript(f'''
                              const gd = document.getElementById("c{self.plotly_chart.id}");
                              if (gd) {{
                              Plotly.relayout(gd, {{dragmode: "{self.current_dragmode}"}});
                              }}
                              ''')
        ui.notify(f"Mode: {self.current_dragmode.upper()}", duration=1)

    def apply_qc_settings(self):
            active_var = self.state.current_variable
            if not active_var: return

            def sync_variable_config(v_name, current_exclusions, range_min_val, range_max_val):
                if 'Variables' not in self.state.config:
                    self.state.config['Variables'] = {}
                if v_name not in self.state.config['Variables']:
                    self.state.config['Variables'][v_name] = {}

                v_sec = self.state.config['Variables'][v_name]

                v_sec['RangeCheck'] = {
                    'lower': str(range_min_val) if range_min_val is not None else "",
                    'upper': str(range_max_val) if range_max_val is not None else ""
                }

                exclude_dict = {str(i): entry for i, entry in enumerate(current_exclusions)}
                v_sec['ExcludeDates'] = exclude_dict

                covariates = self.state.pending_dependencies.get(v_name, [])
                if covariates:
                    v_sec['DependencyCheck'] = {'source': ", ".join(covariates)}
                else:
                    if 'DependencyCheck' in v_sec:
                        v_sec.pop('DependencyCheck')

                if self.chk_diurnal.value:
                    v_sec['DiurnalCheck'] = {'num_std': str(self.filter_num_std.value)}
                else:
                    if 'DiurnalCheck' in v_sec: v_sec.pop('DiurnalCheck')

                if self.chk_mad.value:
                    v_sec['MADCheck'] = {'zfc': str(self.filter_zfc.value)}
                else:
                    if 'MADCheck' in v_sec: v_sec.pop('MADCheck')

            def recalculate_variable_data(v_name, current_exclusions, range_min_val, range_max_val):
                self.state.ds_out[v_name].values = self.state.ds_in[v_name].values.copy()
                flag_name = f"{v_name}_QCFlag"
                if flag_name in self.state.ds_out:
                    self.state.ds_out[flag_name].values[:] = 0

                self._mask_range(v_name, range_min_val, range_max_val)
                self._mask_dates(v_name, current_exclusions)

                covariates = self.state.pending_dependencies.get(v_name, [])
                self._mask_dependencies(v_name, covariates)

                if self.chk_diurnal.value:
                    self._mask_diurnal(v_name, self.filter_num_std.value)
                elif self.chk_mad.value:
                    self._mask_mad(v_name, self.filter_zfc.value)

            local_exclusions = self.get_active_exclusions()
            local_min = self.range_min.value
            local_max = self.range_max.value

            sync_variable_config(active_var, local_exclusions, local_min, local_max)
            recalculate_variable_data(active_var, local_exclusions, local_min, local_max)

            for downstream_var in self.state.ds_out.data_vars.keys():
                if downstream_var.endswith("_QCFlag") or downstream_var == active_var:
                    continue

                upstream_covariates = self.state.pending_dependencies.get(downstream_var, [])
                if active_var in upstream_covariates:
                    print(f"Global Cascade: Re-calculating dependent variable '{downstream_var}' because covariate '{active_var}' updated.")

                    d_min, d_max = self.state.get_range_limits(downstream_var)

                    d_exclusions = []
                    if self.state.config and 'Variables' in self.state.config:
                        v_sec = self.state.config['Variables'].get(downstream_var, {})
                        d_exclusions = [v_sec['ExcludeDates'][k] for k in v_sec.get('ExcludeDates', {})]

                    sync_variable_config(downstream_var, d_exclusions, d_min, d_max)
                    recalculate_variable_data(downstream_var, d_exclusions, d_min, d_max)

            ui.notify(f"QC settings applied globally. Filters calculated.")
            self.update_single_plot()

    def _mask_dependencies(self, var_name, exclusions):
        """Applies PyFluxPro style cascading dependency checks (Flag 23)."""
        if not exclusions:
            return

        dependent_data = self.state.ds_out[var_name].values
        dependent_flag_name = f"{var_name}_QCFlag"
        dependent_flags = self.state.ds_out[dependent_flag_name].values

        for covariate in exclusions:
            if covariate not in self.state.ds_out:
                continue

            covariate_flag_name = f"{covariate}_QCFlag"
            if covariate_flag_name not in self.state.ds_out:
                continue

            covariate_flags = self.state.ds_out[covariate_flag_name].values
            mask = (covariate_flags % 10) != 0

            dependent_data[mask] = numpy.nan
            dependent_flags[mask] = 23

        self.state.ds_out[var_name].values = dependent_data
        self.state.ds_out[dependent_flag_name].values = dependent_flags

    def _mask_diurnal(self, var_name, num_std_val):
        """Applies a sequential month-by-month diurnal threshold envelope (Flag 4)."""
        if num_std_val is None:
            return

        dependent_data = self.state.ds_out[var_name].values
        flag_name = f"{var_name}_QCFlag"
        dependent_flags = self.state.ds_out[flag_name].values
        time_values = self.state.ds_in['time'].values

        dti = pandas.DatetimeIndex(time_values)
        years = dti.year
        months = dti.month
        time_of_day = dti.time

        unique_years = numpy.unique(years)
        unique_months = numpy.unique(months)
        unique_slots = numpy.unique(time_of_day)

        for y in unique_years:
            for m in unique_months:
                month_year_mask = (years == y) & (months == m)
                if not numpy.any(month_year_mask):
                    continue

                for slot in unique_slots:
                    slot_mask_1d = month_year_mask & (time_of_day == slot)
                    slot_mask_3d = slot_mask_1d.reshape(-1, 1, 1)

                    if not numpy.any(slot_mask_3d):
                        continue

                    pool = dependent_data[slot_mask_3d]

                    if pool.size == 0 or numpy.all(numpy.isnan(pool)):
                        continue

                    try:
                        mu = numpy.nanmean(pool)
                        sigma = numpy.nanstd(pool)
                    except ValueError:
                        continue

                    if numpy.isnan(mu) or numpy.isnan(sigma):
                        continue

                    lwr_bound = mu - (num_std_val * sigma)
                    upr_bound = mu + (num_std_val * sigma)

                    outlier_mask = slot_mask_3d & ((dependent_data < lwr_bound) | (dependent_data > upr_bound))

                    dependent_data[outlier_mask] = numpy.nan
                    dependent_flags[outlier_mask] = 4

        self.state.ds_out[var_name].values = dependent_data
        self.state.ds_out[flag_name].values = dependent_flags

    def _mask_mad(self, var_name, zfc_val):
        """Applies the ONEFlux Median Absolute Deviation (MAD) double-differential filter (Flag 24)."""
        if zfc_val is None:
            return

        dependent_data = self.state.ds_out[var_name].values.flatten()
        flag_name = f"{var_name}_QCFlag"
        dependent_flags = self.state.ds_out[flag_name].values.flatten()
        nrecs = len(dependent_data)

        fsd_threshold = 12.0
        window_size = 13

        valid_data = dependent_data[~numpy.isnan(dependent_data)]
        if len(valid_data) > 0:
            edge_threshold = abs(numpy.percentile(valid_data, 80) - numpy.percentile(valid_data, 20))
        else:
            edge_threshold = 20.0

        if "Fsd" in self.state.ds_out:
            fsd_data = self.state.ds_out["Fsd"].values.flatten()
        else:
            fsd_data = numpy.full(nrecs, fsd_threshold + 10.0)

        time_values = self.state.ds_in['time'].values
        dti = pandas.DatetimeIndex(time_values)
        time_diff = dti[1] - dti[0]
        nperday = int(pandas.Timedelta(days=1) / time_diff)

        window_nrecs = window_size * nperday
        n_windows = int(nrecs / window_nrecs)
        if n_windows == 0: n_windows = 1
        addons = int((nrecs - (window_nrecs * n_windows)) / n_windows)
        window_nrecs += addons
        last_window_nrecs = window_nrecs + (nrecs - n_windows * window_nrecs)

        ones = numpy.ones(nrecs, dtype=int)
        zeros = numpy.zeros(nrecs, dtype=int)

        is_day = numpy.where(fsd_data > fsd_threshold, ones, zeros)
        is_night = numpy.where(fsd_data <= fsd_threshold, ones, zeros)

        day_extended = is_day + numpy.roll(is_day, 1) + numpy.roll(is_day, -1)
        day_extended = numpy.where(day_extended > 0, ones, zeros)

        night_extended = is_night + numpy.roll(is_night, 1) + numpy.roll(is_night, -1)
        night_extended = numpy.where(night_extended > 0, ones, zeros)

        cidx = numpy.zeros(nrecs, dtype=int)

        for item, mask_ext in [("night", night_extended), ("day", day_extended)]:
            vzi_data = numpy.where(mask_ext == 1, dependent_data, numpy.nan)

            differences = numpy.full(nrecs, numpy.nan)
            dm1 = vzi_data[1:nrecs-1] - vzi_data[0:nrecs-2]
            dp1 = vzi_data[2:] - vzi_data[1:nrecs-1]
            differences[1:nrecs-1] = dm1 - dp1

            for i in range(n_windows):
                si = i * window_nrecs
                ei = si + (last_window_nrecs if i == n_windows-1 else window_nrecs)

                win_diff = differences[si:ei]
                valid_win = win_diff[~numpy.isnan(win_diff)]

                if len(valid_win) == 0:
                    continue

                median = numpy.median(valid_win)
                median_abs = numpy.median(numpy.abs(valid_win - median))

                if numpy.isnan(median) or numpy.isnan(median_abs) or median_abs == 0:
                    continue

                upr = median + (zfc_val * median_abs / 0.6745)
                lwr = median - (zfc_val * median_abs / 0.6745)
                upr, lwr = max([upr, lwr]), min([upr, lwr])

                win_diff_raw = differences[si:ei]

                fail_idx = numpy.where((win_diff_raw > upr) | (win_diff_raw < lwr))[0]
                cidx[si:ei][fail_idx] = 2

                pass_idx = numpy.where((win_diff_raw >= lwr) & (win_diff_raw <= upr))[0]
                cidx[si:ei][pass_idx] = 3

        eidx = numpy.where(cidx == 0)[0]
        idx = numpy.where((eidx > 0) & (eidx < nrecs-1))[0]
        eidx = eidx[idx]

        if len(eidx) > 0:
            emidx = eidx - 1
            epidx = eidx + 1

            mdiff = numpy.abs(dependent_data[eidx] - dependent_data[emidx])
            mdiff_fidx = numpy.where(mdiff > edge_threshold)[0]
            cidx[eidx[mdiff_fidx]] = 2
            mdiff_pidx = numpy.where(mdiff <= edge_threshold)[0]
            cidx[eidx[mdiff_pidx]] = 3

            pdiff = numpy.abs(dependent_data[epidx] - dependent_data[eidx])
            pdiff_fidx = numpy.where(pdiff > edge_threshold)[0]
            cidx[eidx[pdiff_fidx]] = 2
            pdiff_pidx = numpy.where(pdiff <= edge_threshold)[0]
            cidx[eidx[pdiff_pidx]] = 3

        outlier_mask = (cidx != 3) & (cidx != 0)
        dependent_data[outlier_mask] = numpy.nan
        dependent_flags = numpy.where(outlier_mask, 24, dependent_flags)

        self.state.ds_out[var_name].values = dependent_data.reshape(-1, 1, 1)
        self.state.ds_out[flag_name].values = dependent_flags.reshape(-1, 1, 1)

    def _mask_range(self, var_name, lower, upper):
        """Applies numeric limits and updates ds_out (Flag 2)."""
        data = self.state.ds_out[var_name].values
        flag_name = f"{var_name}_QCFlag"
        flags = self.state.ds_out[flag_name].values

        mask = numpy.full(data.shape, False)
        if lower is not None: mask |= (data < lower)
        if upper is not None: mask |= (data > upper)

        data[mask] = numpy.nan
        flags[mask] = 2

        self.state.ds_out[var_name].values = data
        self.state.ds_out[flag_name].values = flags

    def _mask_dates(self, var_name, exclusions):
        """Applies date ranges and updates ds_out (Flag 6)."""
        if not exclusions:
            return

        data = self.state.ds_out[var_name].values
        time_work = self.state.ds_in['time'].values
        flag_name = f"{var_name}_QCFlag"
        flags = self.state.ds_out[flag_name].values

        time_mask_1d = numpy.full(time_work.shape, False)
        for entry in exclusions:
            try:
                start_str, end_str = entry.split(',')
                start_ts = numpy.datetime64(start_str.strip())
                end_ts = numpy.datetime64(end_str.strip())
                time_mask_1d |= (time_work >= start_ts) & (time_work < end_ts)
            except Exception as e:
                print(f"Skipping malformed exclusion {entry}: {e}")

        mask_3d = time_mask_1d.reshape(-1, 1, 1)

        data[mask_3d] = numpy.nan
        flags[mask_3d] = 6

        self.state.ds_out[var_name].values = data
        self.state.ds_out[flag_name].values = flags

    def add_covariate_to_list(self):
        """Moves the selected variable from available covariates to active covariates and caches it instantly."""
        selected = self.covariate_select.value
        var_name = self.state.current_variable
        if not selected or not var_name:
            ui.notify('Please select a covariate from the available list first.', color='warning')
            return

        available = list(self.covariate_select.options)
        active = list(self.covariate_list.options)

        available.remove(selected)
        active.append(selected)

        self.covariate_select.options = sorted(available)
        self.covariate_list.options = sorted(active)

        self.state.pending_dependencies[var_name] = sorted(active)

        self.covariate_select.value = None
        self.covariate_list.value = selected

        self.covariate_select.update()
        self.covariate_list.update()
        ui.notify(f'Added {selected} to pending covariates (Staged).')

    def add_exclusion_to_list(self):
        """Adds current input values to the list and notifies the user."""
        start = self.exclude_start.value
        end = self.exclude_end.value
        if not start or not end:
            return

        current_options = list(self.exclude_list_display.options)
        new_entry = f"{start} , {end}"
        if new_entry not in current_options:
            current_options.append(new_entry)
            self.exclude_list_display.options = current_options
            self.exclude_list_display.value = new_entry
            ui.notify(f"Added exclusion range: {new_entry}")

    def delete_selected_exclusion(self):
        """Removes the selected exclusion, clears inputs, and refreshes the plot."""
        selected = self.exclude_list_display.value
        if not selected:
            ui.notify("Select an exclusion in the list to delete", color='warning')
            return

        current_options = list(self.exclude_list_display.options)
        if selected in current_options:
            current_options.remove(selected)
            self.exclude_list_display.options = current_options
            self.exclude_list_display.value = None

            self.exclude_start.value = ''
            self.exclude_end.value = ''

            self.apply_qc_settings()
            ui.notify(f"Deleted exclusion and cleared inputs: {selected}")

    def get_active_exclusions(self) -> list:
        """Returns the list of exclusion strings from the UI select box."""
        return list(self.exclude_list_display.options)

    def _get_permissible_covariates(self, dependent_var: str) -> list[str]:
        """Filters out the dependent variable itself and any active variables."""
        source_ds = self.state.ds_out
        if source_ds is None:
            return []

        all_vars = [v for v in source_ds.data_vars.keys() if not v.endswith("_QCFlag")]

        configured_dependent_vars = []
        if self.state.config and 'Variables' in self.state.config:
            for v_name in self.state.config['Variables']:
                v_sec = self.state.config['Variables'][v_name]
                if any(k in v_sec for k in ['ExcludeDates', 'RangeCheck', 'DependencyCheck', 'DiurnalCheck', 'MADCheck']):
                    configured_dependent_vars.append(v_name)

        permissible = [
                v for v in all_vars
                if v != dependent_var and v not in configured_dependent_vars
            ]

        return sorted(permissible)

    def confirm_shutdown(self):
        with ui.dialog() as dialog, ui.card():
            ui.label('Shut down PyFluxWeb?')
            with ui.row():
                ui.button('Yes', on_click=lambda: app.shutdown()).props('color=negative')
                ui.button('No', on_click=dialog.close)
        dialog.open()

    def save_all(self):
        """Unified save function for both Config and NetCDF files."""
        if not self.state.config_path:
            ui.notify("No file loaded to save.", color='negative')
            return

        if self.state.ds_out is None:
            ui.notify("No dataset found to save.", color='warning')
            return

        base_path = Path(self.state.config_path)
        config_out = base_path.with_suffix('.txt')
        nc_out = base_path.parent / (base_path.stem + "_QC.nc")

        try:
            if 'Files' not in self.state.config:
                self.state.config['Files'] = {}

            self.state.config['Files']['file_path'] = str(base_path.parent)
            self.state.config['Files']['in_filename'] = base_path.name
            self.state.config['Files']['out_filename'] = nc_out.name

            self.state.config.filename = str(config_out)
            self.state.config.write()

            self.state.ds_out.to_netcdf(nc_out, format='NETCDF4')

            ui.notify(f"Successfully saved Config and NetCDF to {base_path.parent.name}", color='positive')

        except Exception as e:
            ui.notify(f"Save failed: {str(e)}", color='negative')
            print(f"Detailed Save Error: {e}")


# --- 4. Local File Picker Layer ---

class local_file_picker(ui.dialog):
    def __init__(self, directory: str, *,
                 upper_limit: Optional[str] = None, multiple: bool = False,
                 show_hidden_files: bool = False) -> None:
        super().__init__()

        self.path = Path(directory).expanduser()

        # FIXED: Enforce BASE_SITES_DIR as the maximum allowed security upper limit boundary ceiling
        # for ALL standard research users so they can climb back up out of folder [0] to select alternative folders
        self.upper_limit = Path(BASE_SITES_DIR).expanduser()
        self.show_hidden_files = show_hidden_files

        with self, ui.card():
            if platform.system() == 'Linux':
                with ui.row():
                    ui.button('Sites Root', on_click=lambda: self.go_to_path(BASE_SITES_DIR)).props('small outline')
            self.grid = ui.aggrid({
                'columnDefs': [{'field': 'name', 'headerName': 'File'}],
                'rowSelection': 'multiple' if multiple else 'single',
            }, html_columns=[0]).classes('w-96').on('cellDoubleClicked', self.handle_double_click)
            with ui.row().classes('w-full justify-end'):
                ui.button('Cancel', on_click=self.close).props('outline')
                ui.button('Ok', on_click=self._handle_ok)
        self.update_grid()

    def go_to_path(self, target: str):
        allowed_sites = app.storage.user.get('allowed_sites', [])
        target_expanded = str(Path(target).expanduser())

        # Prevent manual traversal text entry exploits outside their assigned profiles
        if 'all' in allowed_sites or target_expanded == BASE_SITES_DIR or any(target_expanded.startswith(os.path.join(BASE_SITES_DIR, s)) for s in allowed_sites):
            self.path = Path(target_expanded)
            self.update_grid()
        else:
            ui.notify("Access Denied: Path sits outside your authorized repository profile scope.", color='negative')

    def update_grid(self) -> None:
        allowed_sites = app.storage.user.get('allowed_sites', [])

        # Guard against arbitrary path injection tracking
        if 'all' not in allowed_sites:
            target_str = str(self.path)
            if target_str != BASE_SITES_DIR and not any(target_str.startswith(os.path.join(BASE_SITES_DIR, s)) for s in allowed_sites):
                self.path = Path(os.path.join(BASE_SITES_DIR, allowed_sites[0]))

        paths = list(self.path.glob('*'))
        if not self.show_hidden_files:
            paths = [p for p in paths if not p.name.startswith('.')]

        # FIXED: If a non-admin user is looking at the sites root, dynamically filter the folders
        # to display ONLY the specific items matching their authorized array list
        if str(self.path) == BASE_SITES_DIR and 'all' not in allowed_sites:
            paths = [p for p in paths if p.name in allowed_sites]

        paths.sort(key=lambda p: p.name.lower())
        paths.sort(key=lambda p: not p.is_dir())

        self.grid.options['rowData'] = [
            {
                'name': f'📁 <strong>{p.name}</strong>' if p.is_dir() else p.name,
                'path': str(p),
            }
            for p in paths
        ]

        # Inject parent option if they haven't run into the shared repository ceiling row yet
        if str(self.path) != str(self.upper_limit) and self.path != self.path.parent:
            self.grid.options['rowData'].insert(0, {
                'name': '📁 <strong>..</strong>',
                'path': str(self.path.parent),
            })
        self.grid.update()

    def handle_double_click(self, e: events.GenericEventArguments) -> None:
        self.path = Path(e.args['data']['path'])
        if self.path.is_dir():
            self.update_grid()
        else:
            self.submit([str(self.path)])

    async def _handle_ok(self):
        rows = await self.grid.get_selected_rows()
        self.submit([r['path'] for r in rows])


# --- 5. Application Orchestration Page Routing Gateways ---

@ui.page('/')
async def index():
    """Protects workspace with an active user session authentication checkpoint gate."""
    if not app.storage.user.get('authenticated', False):
        return ui.navigate.to('/login')

    QCApp().build_ui()


@ui.page('/login')
def login_screen():
    """Generates a secure login gateway screen context container card."""
    if app.storage.user.get('authenticated', False):
        return ui.navigate.to('/')

    with ui.card().classes('absolute-center w-80 p-6 shadow-lg bg-white rounded-lg gap-4'):
        ui.label('PyFluxWeb Login').classes('text-lg font-bold text-slate-800 text-center w-full')

        username_field = ui.input('Username').classes('w-full').props('outlined dense')
        password_field = ui.input('Password').props('type=password outlined dense').classes('w-full')

        password_field.on('keydown.enter', lambda: verify_login(username_field, password_field))
        ui.button('Login', on_click=lambda: verify_login(username_field, password_field)).classes('w-full mt-2')


# --- 6. Execution Runtime ---
if __name__ in {"__main__", "nicegui"}:
    ui.run(host='127.0.0.1',
           port=8050,
           storage_secret='TERN_COMPLEX_SECRET_COOKIE_KEY_2026', # Cryptographic vault token
           reload=False,
           title='PyFluxWeb - TERN QC',
           tailwind=True,
           reconnect_timeout=30.0)