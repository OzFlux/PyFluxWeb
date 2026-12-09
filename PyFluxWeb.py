import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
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
BASE_SETTINGS_DIR = Path.home() / ".config" / "pyfluxweb"
CONTROL_FILES_DIR = "/home/pisaac/controlfiles"
DATA_FILES_DIR = "/opt/data/sites"
# Explicit path to the secured user access configuration file
USER_CONFIG_PATH = BASE_SETTINGS_DIR / "user_access.json"
# In-memory registry of active NiceGUI client connections (keyed by client.id)
ACTIVE_SESSIONS: Dict[str, dict] = {}

def load_user_database():
    """
    Reads the restricted user access mapping file dynamically from disk.
    Called on-demand during login attempts to ensure real-time credential updates.
    """
    if not USER_CONFIG_PATH.exists():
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
    mode: str = "qc"  # "qc" (Standard) or "view" (Audit)
    level: str = ""    # "L1", "L2", "L3", etc.

    current_variable: Optional[str] = None
    current_group: Optional[str] = None
    is_loading: bool = False
    site_name: str = "No File Loaded"
    is_dirty: bool = False  # Track unsaved edits in memory
    date_window: str = "all"  # "all", "1Y", "1M", "1W"
    site_tz_name: str = ""

    # Stores live, cross-variable covariate lists in memory before "APPLY" is clicked
    # Key: dependent_variable_name -> Value: list of covariate strings
    pending_dependencies: Dict[str, List[str]] = field(default_factory=dict)

    def apply_range_mask(self, var_name: str, lower: Optional[float], upper: Optional[float]):
        """Applies a range mask using ds_in as source and updates ds_out."""
        if self.ds_in is None or self.ds_out is None:
            return

        #data_source = self.ds_in[var_name].values.copy()
        aligned_in = self.ds_in[var_name].sel(time=self.ds_out['time'], method='nearest')
        data_source = aligned_in.values.copy()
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
        """Loads the configuration and the associated netCDF files."""
        self.mode = "qc"
        self.pending_dependencies.clear()
        self.config_path = path
        self.config = ConfigObj(
                path,
                indent_type='    ',
                list_values=False,
                write_empty_values=True,
            )
        self.level = str(self.config.get("level", ""))
        # Build file paths from config
        files_sec = self.config.get('Files', {})
        base_path = files_sec.get('file_path', '')
        in_name = files_sec.get('in_filename', '')
        out_name = files_sec.get('out_filename', '')

        l1_path = os.path.join(base_path, in_name)
        l2_path = os.path.join(base_path, out_name)

        # L1 is strictly required as the raw source
        if not os.path.isfile(l1_path):
            ui.notify(
                f"Required L1 NetCDF file not found:\n{l1_path}",
                type='negative',
                position='top',
                timeout=0,
                close_button='Close',
                multi_line=True,
                classes='whitespace-pre-line',
            )
            return False

        # Open L1 dataset
        try:
            ds_candidate = xr.open_dataset(l1_path)
            if not self._validate_and_set_timezone(ds_candidate):
                ds_candidate.close()
                return False
            self.ds_in = ds_candidate
            self.site_name = self.ds_in.attrs.get('site_name', 'Unknown Site')
        except Exception as e:
            ui.notify(f"Error opening L1 NetCDF file: {e}", type='negative', position='top', timeout=0, close_button=True)
            return False

        # Handle L2 dataset: load existing or synthesize in-memory
        if os.path.isfile(l2_path):
            try:
                self.ds_out = xr.open_dataset(l2_path)
                self.l2_synthesized = False

                # Check timestamp relative to control file
                cfg_mtime = os.path.getmtime(path)
                l2_mtime = os.path.getmtime(l2_path)
                self.config_newer_than_l2 = cfg_mtime > l2_mtime
            except Exception as e:
                ui.notify(f"Error opening existing L2 NetCDF file: {e}", type='negative', position='top', timeout=0, close_button=True)
                return False
        else:
            # Self-healing synthesis: Clone ds_in directly
            # This retains all original data values and _QCFlag values (0 for present, 1 for missing)
            self.ds_out = self.ds_in.copy(deep=True)
            self.l2_synthesized = True
            self.config_newer_than_l2 = False

        return True

    def load_nc_direct(self, path: str) -> bool:
        """Load nc file for viewing."""
        try:
            ds_candidate = xr.open_dataset(path)
        except Exception as e:
            ui.notify(f"Error opening NetCDF file: {e}", type='negative', position='top', timeout=0, close_button=True)
            return False

        if not self._validate_and_set_timezone(ds_candidate):
            ds_candidate.close()
            return False

        self.mode = "view"
        self.pending_dependencies.clear()
        self.config_path = path
        self.ds_in = ds_candidate
        self.ds_out = xr.open_dataset(path)
        self.level = str(self.ds_in.attrs.get('processing_level', "L1"))
        # Initialize ConfigObj with specific PyFluxPro requirements
        self.config = ConfigObj(
                indent_type="    ",
                    list_values=False,
                    write_empty_values=True
            )
        self.config['Variables'] = {}
        self.site_name = self.ds_in.attrs.get('site_name', 'nc viewing mode')
        return True

    def get_cleaned_data(self, var_name: str, source: str = "in"):
            """Slices the xarray, applies the active display date window, and handles missing values."""
            ds = self.ds_in if source == "in" else self.ds_out
            if ds is None or var_name not in ds:
                return None, None

            time_vals = ds['time'].values
            raw_data = ds[var_name].values[:, 0, 0]

            start_ts, end_ts = self.get_window_bounds()
            if start_ts is not None and end_ts is not None:
                mask = (time_vals >= numpy.datetime64(start_ts)) & (time_vals <= numpy.datetime64(end_ts))
                time_vals = time_vals[mask]
                raw_data = raw_data[mask]

            cleaned_data = numpy.where(raw_data == -9999, numpy.nan, raw_data)
            return time_vals, cleaned_data

    def get_window_bounds(self) -> tuple[Optional[pandas.Timestamp], Optional[pandas.Timestamp]]:
        """Returns naive (start_ts, end_ts) in the site's local standard time (no DST shift)."""
        if self.date_window == "all" or not self.site_tz_name:
            return None, None

        tz = ZoneInfo(self.site_tz_name)
        # Taking the minimum of Jan 1 and Jul 1 offsets yields standard time in both hemispheres
        std_offset = min(tz.utcoffset(datetime(2026, 1, 1)), tz.utcoffset(datetime(2026, 7, 1)))
        site_now = (datetime.now(timezone.utc) + std_offset).replace(tzinfo=None)
        now_ts = pandas.Timestamp(site_now).floor('min')

        offsets = {
                "1Y": pandas.DateOffset(years=1),
                "1M": pandas.DateOffset(months=1),
                "1W": pandas.DateOffset(weeks=1),
            }
        offset = offsets.get(self.date_window)
        if offset is None:
            return None, None
        return now_ts - offset, now_ts

    def get_fingerprint_data(self, var_name: str, source: str = "in"):
            """Reshapes 1D time series into 2D for Heatmaps with clean midnight alignment."""
            time_data, cleaned_data = self.get_cleaned_data(var_name, source)
            if cleaned_data is None or len(cleaned_data) == 0:
                return None, None, None

            s = pandas.Series(cleaned_data, index=pandas.to_datetime(time_data))
            time_diff = s.index[1] - s.index[0]
            samples_per_day = int(pandas.Timedelta(days=1) / time_diff)

            # Create an exact grid from midnight of the first day through 23:30 of the last day
            start_date = s.index[0].floor('D')
            end_date = s.index[-1].ceil('D') - time_diff
            full_index = pandas.date_range(start=start_date, end=end_date, freq=time_diff)

            # Reindex pads any missing start/end or internal records with NaN
            s_aligned = s.reindex(full_index, fill_value=numpy.nan)

            num_days = len(s_aligned) // samples_per_day
            z_data = s_aligned.values.reshape((num_days, samples_per_day))

            y_axis = [start_date.date() + pandas.Timedelta(days=i) for i in range(num_days)]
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

    def get_time_range_str(self) -> str:
        """Returns the active display time span formatted as 'YYYY-mm-dd HH:MM to YYYY-mm-dd HH:MM'."""
        start_ts, end_ts = self.get_window_bounds()
        if start_ts is not None and end_ts is not None:
            return f"{start_ts.strftime('%Y-%m-%d %H:%M')} to {end_ts.strftime('%Y-%m-%d %H:%M')} ({self.date_window})"

        ds = self.ds_in if self.ds_in is not None else self.ds_out
        if ds is None or 'time' not in ds or len(ds['time']) == 0:
            return ""
        start_dt = pandas.to_datetime(ds['time'].values[0])
        end_dt = pandas.to_datetime(ds['time'].values[-1])
        return f"{start_dt.strftime('%Y-%m-%d %H:%M')} to {end_dt.strftime('%Y-%m-%d %H:%M')}"

    def get_dependencies(self, var_name: str) -> list[str]:
        dc = self.get_var_config(var_name).get('DependencyCheck', {})
        if "source" in dc and dc["source"]:
            return [c.strip() for c in dc["source"].split(",") if c.strip()]
        return []

    def get_exclusions(self, var_name: str) -> list[str]:
        ex_sec = self.get_var_config(var_name).get('ExcludeDates', {})
        exclusions = []
        for k in ex_sec:
            entry = str(ex_sec[k]).strip()
            if ',' in entry:
                start_str, end_str = entry.split(',', 1)
                exclusions.append(f"{start_str.strip()},{end_str.strip()}")
            elif entry:
                exclusions.append(entry)
        return exclusions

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

    def _validate_and_set_timezone(self, ds: xr.Dataset) -> bool:
        """Validates the mandatory global 'time_zone' attribute on ds_in."""
        tz_raw = str(ds.attrs.get('time_zone', '')).strip()
        if not tz_raw:
            ui.notify(
                    "Dataset rejected: mandatory global attribute 'time_zone' is missing or empty.",
                    type='negative',
                    position='top',
                    timeout=0,
                    close_button='Close',
                )
            return False

        try:
            ZoneInfo(tz_raw)
        except ZoneInfoNotFoundError:
            ui.notify(
                    f"Dataset rejected: unrecognized 'time_zone' attribute '{tz_raw}'.",
                    type='negative',
                    position='top',
                    timeout=0,
                    close_button='Close',
                )
            return False

        self.site_tz_name = tz_raw
        return True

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

            ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            print(f"[{ts}] LOGIN: user='{username}'", flush=True)

            ui.notify(f"Welcome back, {username}!", color='positive')
            ui.navigate.to('/')
            return

    ui.notify("Invalid username or password.", color='negative')

def execute_logout():
    """Clears user authentication cache and redirects back to the secure login gate."""
    username = app.storage.user.get('username', 'Unknown')
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{ts}] LOGOUT: user='{username}'", flush=True)

    app.storage.user.clear()
    ui.navigate.to('/')

# --- 3. Main Application Class ---

class QCApp:
    def __init__(self):
        self.state = DataState()
        self.group_view_mode = "in"  # Default to "Before" (ds_in)
        self.group_definitions = {
                    "L1": {
                        "Radiation": {"patterns": ["Fsd", "Fsu", "Fld", "Flu", "Fn"],
                                      "matches": []},
                        "Covariances (SONIC)": {"patterns": ["UxUy", "UxUz", "UyUz",
                                                             "Ux", "Uy", "Uz"],
                                        "matches": []},
                        "Covariances (IRGA&SONIC)": {"patterns": ["UxA", "UxC", "UxT",
                                                                  "UyA", "UyC", "UyT",
                                                                  "UzA", "UzC", "UzT"],
                                        "matches": []},
                        "Fluxes": {"patterns": ["Fch4", "Fco2", "Fe", "Fh", "Fm", "ustar"],
                                   "matches": []},
                        "Diagnostics": {"patterns": ["Diag", "RSSI", "Signal"],
                                   "matches": []},
                        "Meteorology": {"patterns": ["AH", "CH4", "CO2", "H2O", "Precip",
                                                     "RH", "SH", "Ta", "VP", "Wd", "Ws", "ps"],
                                        "matches": []},
                        "Soil temperature": {"patterns": ["Ts"],
                                             "matches": []},
                        "Soil moisture": {"patterns": ["Sws"],
                                          "matches": []},
                        "Soil heat flux": {"patterns": ["Fg"],
                                           "matches": []},
                    },
                    "L2": {
                        "Radiation": {"patterns": ["Fsd", "Fsu", "Fld", "Flu", "Fn"],
                                      "matches": []},
                        "Covariances (SONIC)": {"patterns": ["UxUy", "UxUz", "UyUz",
                                                             "Ux", "Uy", "Uz"],
                                        "matches": []},
                        "Covariances (IRGA&SONIC)": {"patterns": ["UxA", "UxC", "UxT",
                                                                  "UyA", "UyC", "UyT",
                                                                  "UzA", "UzC", "UzT"],
                                        "matches": []},
                        "Fluxes": {"patterns": ["Fch4", "Fco2", "Fe", "Fh", "Fm", "ustar"],
                                   "matches": []},
                        "Diagnostics": {"patterns": ["Diag", "RSSI", "Signal", "Vbat"],
                                   "matches": []},
                        "Meteorology": {"patterns": ["AH", "CH4", "CO2", "H2O", "Precip",
                                                     "RH", "SH", "Ta", "VP", "Wd", "Ws", "ps"],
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
                        "Fluxes": {"patterns": ["Fch4", "Fco2", "Fe", "Fh", "Fm", "ustar"],
                                   "matches": []},
                        "Meteorology": {"patterns": ["AH", "CH4", "CO2", "H2O", "Precip",
                                                     "RH", "SH", "Ta", "VP", "Wd", "Ws", "ps"],
                                        "matches": []},
                        "Soil": {"patterns": ["Ts", "Sws", "Fg", "Precip"],
                                 "matches": []},
                        "GERI": {"patterns": ["Precip", "Sws", "Ta", "Ts"],
                                 "matches": []},
                        }
                    }
        self.dont_show_suffix = ["QCFlag", "Num", "Samples"]

    def build_ui(self):
        current_user = app.storage.user.get('username', 'Unknown')

        # Track this browser tab/session until it disconnects
        client = ui.context.client
        ACTIVE_SESSIONS[client.id] = {
                'username': current_user,
                'connected_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'state': self.state,
            }
        client.on_disconnect(lambda: ACTIVE_SESSIONS.pop(client.id, None))

        # Register the browser tab close / refresh interceptor
        ui.add_head_html('''
            <script>
            window.pyfluxweb_is_dirty = false;
            window.addEventListener("beforeunload", function (e) {
                if (window.pyfluxweb_is_dirty) {
                    e.preventDefault();
                    e.returnValue = "";
                    return "";
                }
            });
            </script>
            ''')

        with ui.row().classes('w-full items-center pb-4'):
            ui.button('Choose File', icon='folder', on_click=self.pick_file)
            self.btn_save = ui.button('Save', icon='save', on_click=self.save_all).props('color=primary')
            ui.button('Logout', icon='logout', on_click=execute_logout).props('outline')

            if current_user == 'admin':
                ui.button('Sessions', icon='people', on_click=self.show_active_sessions).props('outline')
                ui.button('Shutdown', icon='power_settings_new', on_click=self.confirm_shutdown).props('color=negative')

            ui.separator().props('vertical').classes('mx-2')
            self.window_toggle = ui.toggle(
                {'all': 'All', '1Y': '1 Year', '1M': '1 Month', '1W': '1 Week'},
                value='all',
                on_change=self.on_date_window_change
            ).props('dense no-caps outline')

            with ui.row().classes('ml-auto items-center gap-3 text-sm'):
                ui.label(f'User: {current_user}').classes('text-slate-600 font-medium')
                ui.label().bind_text_from(
                    self.state, 'site_name',
                    backward=lambda v: f"Site: {v}"
                ).classes('text-slate-600 font-medium')
                ui.label().bind_text_from(
                    self.state, 'mode',
                    backward=lambda v: f"Mode: {v}" if v else "Mode: -"
                ).classes('text-slate-600 font-medium')
                ui.label().bind_text_from(
                    self.state, 'level',
                    backward=lambda v: f"Level: {v}" if v else "Level: -"
                ).classes('text-slate-600 font-medium')

        with ui.row().classes('w-full no-wrap'):
            with ui.column().style('width: 250px; height: 800px; border-right: 1px solid #ccc'):
                with ui.scroll_area().classes('flex-grow w-full border'):
                    self.tree = ui.tree([
                                            {'id': 'groups_root', 'label': 'Groups', 'children': []},
                                            {'id': 'variables_root', 'label': 'Variables', 'children': []}
                                        ], label_key='label', node_key='id', on_select=self.handle_tree_selection)
                    self.tree.add_slot('default-header', '''
                                            <div class="row items-center">
                                                <span>{{ props.node.label }}</span>
                                                <q-tooltip
                                                    v-if="props.node.tooltip"
                                                    class="text-sm bg-slate-800 text-white px-2.5 py-1.5"
                                                    anchor="center right"
                                                    self="center left"
                                                    :offset="[8, 0]"
                                                    :delay="300"
                                                >
                                                    {{ props.node.tooltip }}
                                                </q-tooltip>
                                            </div>
                                        ''')

            with ui.column().style('width: 1000px; height: 800px'):
                self.plot_container = ui.column().classes('w-full h-full border p-2')
                with self.plot_container:
                    ui.label('Select a variable or group to begin.').classes('absolute-center text-grey')

        # Register the listener for the JavaScript emitEvent from toggle_drag_mode
        ui.on('plotly_box_selected', self.handle_plot_selection)

    def on_date_window_change(self, e):
        """Updates the global display window and refreshes whichever view is active."""
        self.state.date_window = e.value
        if self.state.current_variable and hasattr(self, 'plotly_chart') and not self.plotly_chart.is_deleted:
            if hasattr(self, 'single_date_label') and not self.single_date_label.is_deleted:
                self.single_date_label.text = self.state.get_time_range_str()
            self.update_single_plot()
        elif hasattr(self, 'current_group_vars') and hasattr(self, 'group_plot_display') and not self.group_plot_display.is_deleted:
            if hasattr(self, 'group_date_label') and not self.group_date_label.is_deleted:
                self.group_date_label.text = self.state.get_time_range_str()
            self.display_group_plot(self.current_group_vars, self.current_plot_type)

    async def pick_file(self):
        """Triggered by 'Choose File' button."""
        # The update_grid method will automatically restrict the displayed site folders.
        default_picker_root = CONTROL_FILES_DIR

        result = await local_file_picker(default_picker_root)
        if result:
            self.plot_container.clear()
            self.state.current_variable = None
            with self.plot_container:
                ui.label('Select a variable or group to begin.').classes('absolute-center text-grey')

            path = result[0]
            if path.lower().endswith('.nc'):
                if not self.state.load_nc_direct(path):
                    return
            else:
                success = self.state.load_config(path)
                if not success:
                    ui.notify(
                                f"Failed to load control file: {os.path.basename(path)}",
                                type='negative',
                                position='top',
                                timeout=0,
                                close_button=True
                            )
                    return

            self.state.date_window = "all"
            if hasattr(self, 'window_toggle') and not self.window_toggle.is_deleted:
                self.window_toggle.value = "all"

            # If L2 was synthesized, recalculate data in memory FIRST
            if getattr(self.state, 'l2_synthesized', False):
                self.recalculate_all_from_config()
                self.set_dirty(True)
                ui.notify(
                            "Notice: L2 NetCDF file was missing.\n"
                            "PyFluxWeb generated an in-memory L2 dataset from L1 and the control file.\n"
                            "Click 'SAVE' when ready to write the L2 file to disk.",
                            type='info',
                            position='top',
                            timeout=0,
                            close_button='Dismiss',
                            multi_line=True,
                            classes='whitespace-pre-line',
                        )
            elif getattr(self.state, 'config_newer_than_l2', False):
                ui.notify(
                            "Notice: Control file was modified more recently than the L2 NetCDF dataset.\n"
                            "Click 'SAVE' if you wish to apply the latest control file rules.",
                            type='warning',
                            position='top',
                            timeout=0,
                            close_button='Dismiss',
                            multi_line=True,
                            classes='whitespace-pre-line',
                        )
            else:
                self.set_dirty(False)

            # disable "Save" and "Run" buttons in "view" mode
            is_qc = (self.state.mode == "qc")
            self.btn_save.set_visibility(is_qc)
            # 3. Update tree and notify loaded mode
            self.update_tree()
            ui.notify(f"Loaded in {self.state.mode} mode")

    def update_tree(self):
        source_ds = self.state.ds_in
        if source_ds is None: return

        mode = str(self.state.mode)
        level = str(source_ds.attrs["processing_level"])
        #all_nc_vars = [v for v in source_ds.data_vars.keys() if not v.endswith("_QCFlag")]
        all_nc_vars = [v for v in source_ds.data_vars.keys()
                       if v.split("_")[-1] not in self.dont_show_suffix]
        all_cfg_vars = sorted(list(self.state.config["Variables"].keys()))
        group_nodes = []
        active_definitions = self.group_definitions.get(level, self.group_definitions["L1"])
        vetted_vars = set()

        for group_name, info in active_definitions.items():
            patterns = info["patterns"]
            if mode == "qc":
                match_list = [v for v in all_cfg_vars if v.split("_")[0] in patterns]
                vetted_vars.update(match_list)
                if group_name == "Soil":
                    order_map = {"Precip": 0, "Sws": 1, "Ts": 2, "Fg": 3}
                    match_list.sort(key=lambda v: order_map.get(v, 99))
                else:
                    match_list.sort()
            elif mode == "view":
                match_list = [v for v in all_nc_vars if v.split("_")[0] in patterns]
                vetted_vars.update(match_list)
                match_list.sort()
            else:
                print(f"Unexpected mode {mode}")
                return

            #if match_list:
                #children = [{'id': f'group_var:{group_name}:{v}', 'label': v} for v in match_list]
                #group_nodes.append({'id': f'group:{group_name}', 'label': group_name, 'children': children})

            if match_list:
                group_nodes.append({'id': f'group:{group_name}', 'label': group_name})

        display_vars = sorted(all_nc_vars) if mode == "view" else sorted(vetted_vars)
        variable_nodes = [self._build_var_node(f'var:{v}', v, source_ds) for v in display_vars]

        self.tree.props['nodes'] = [
                {'id': 'groups_root', 'label': 'Groups', 'children': group_nodes},
                {'id': 'variables_root', 'label': 'Variables', 'children': variable_nodes},
            ]
        self.tree.update()
        try:
            self.tree.expand(['groups_root', 'variables_root'])
        except:
            pass

    def handle_logout_request(self):
        """Intercepts logout if there are unsaved changes."""
        if not getattr(self.state, 'is_dirty', False):
            execute_logout()
            return

        with ui.dialog() as dialog, ui.card().classes('p-6 gap-4 min-w-[380px]'):
            ui.label('Unsaved Changes').classes('text-base font-bold text-slate-800')
            ui.label(
                    'You have unsaved changes to the control file and NetCDF dataset.\n'
                    'Would you like to save before logging out?'
                    ).classes('text-sm text-slate-600 whitespace-pre-line')

            with ui.row().classes('w-full justify-end gap-2 mt-2'):
                ui.button('Cancel', on_click=dialog.close).props('flat')

                def discard_and_exit():
                    self.set_dirty(False)
                    dialog.close()
                    execute_logout()

                def save_and_exit():
                    self.save_all()
                    self.set_dirty(False)
                    dialog.close()
                    execute_logout()

                ui.button('Discard & Logout', on_click=discard_and_exit).props('color=negative outline')
                ui.button('Save & Logout', on_click=save_and_exit).props('color=primary')

        dialog.open()

    def handle_plot_selection(self, e):
        """Captures mouse drag, rounds to full days or exact timestamps, and adds to pending exclusions."""
        selection_range = e.args

        if selection_range and len(selection_range) == 2 and selection_range[0] is not None:
            start_dt = pandas.to_datetime(selection_range[0])
            end_dt = pandas.to_datetime(selection_range[1])

            # Include HH:MM format expected by PyFluxPro
            formatted_start = start_dt.strftime('%Y-%m-%d %H:%M')
            formatted_end = end_dt.strftime('%Y-%m-%d %H:%M')

            self.exclude_start.value = formatted_start
            self.exclude_end.value = formatted_end

            self.add_exclusion_to_list()

    def handle_tree_selection(self, e):
        node_id = e.value
        if not node_id or ':' not in node_id: return
        node_type, name = node_id.split(':', 1)
        self.plot_container.clear()
        with self.plot_container:
            if node_type == 'group':
                self.render_group_area(name)
            #elif node_type == 'var' or node_type == 'group_var':
            elif node_type == 'var':
                self.render_single_plot(name)

    def recalculate_all_from_config(self):
        """Re-applies all QC rules from self.state.config to ds_out from scratch."""
        if not self.state.config or 'Variables' not in self.state.config:
            ui.notify("No variable rules found in control file.", color='warning')
            return

        if self.state.ds_in is None or self.state.ds_out is None:
            ui.notify("No active datasets loaded.", color='warning')
            return

        var_configs = self.state.config['Variables']
        count = 0

        for v_name in var_configs:
            if v_name not in self.state.ds_out.data_vars:
                continue

            v_sec = var_configs[v_name]

            # 1. Parse RangeCheck
            rc = v_sec.get('RangeCheck', {})
            def to_float(val):
                try: return float(val) if val not in (None, "") else None
                except: return None
            lower = to_float(rc.get('lower'))
            upper = to_float(rc.get('upper'))

            # 2. Parse ExcludeDates
            ex_sec = v_sec.get('ExcludeDates', {})
            exclusions = [ex_sec[k] for k in ex_sec]

            # 3. Parse Dependencies
            dep_sec = v_sec.get('DependencyCheck', {})
            cov_str = dep_sec.get('source', '')
            covariates = [c.strip() for c in cov_str.split(',') if c.strip()]

            # 4. Parse Filters
            diurnal_std = None
            if 'DiurnalCheck' in v_sec:
                diurnal_std = to_float(v_sec['DiurnalCheck'].get('num_std', 3.0))

            mad_zfc = None
            if 'MADCheck' in v_sec:
                mad_zfc = to_float(v_sec['MADCheck'].get('zfc', 5.5))

            # Reset ds_out variable to raw L1 aligned data
            aligned_in = self.state.ds_in[v_name].sel(time=self.state.ds_out['time'], method='nearest')
            self.state.ds_out[v_name].values = aligned_in.values.copy()

            flag_name = f"{v_name}_QCFlag"
            if flag_name in self.state.ds_in and flag_name in self.state.ds_out:
                aligned_in_flags = self.state.ds_in[flag_name].sel(time=self.state.ds_out['time'], method='nearest')
                self.state.ds_out[flag_name].values = aligned_in_flags.values.copy()

            # Sequentially apply masks
            self._mask_range(v_name, lower, upper)
            self._mask_dates(v_name, exclusions)
            self._mask_dependencies(v_name, covariates)

            if diurnal_std is not None:
                self._mask_diurnal(v_name, diurnal_std)
            elif mad_zfc is not None:
                self._mask_mad(v_name, mad_zfc)

            count += 1

        self.state.config_newer_than_l2 = False
        self.set_dirty(True)
        ui.notify(f"Recalculated {count} variables from control file.", color='positive')

        # Refresh active single plot if one is open
        if self.state.current_variable:
            self.update_single_plot()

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
        self._update_dependency_indicator(var_name)

        self.covariate_list.value = None
        self.covariate_select.value = selected

        self.covariate_select.update()
        self.covariate_list.update()
        ui.notify(f'Removed {selected} from pending covariates (Staged).')

    def render_group_area(self, group_name):
        """Sets up the plot area with Before/After toggles."""
        level = self.state.level
        ds_in_labels = list(self.state.ds_in)
        var_list = []
        patterns = self.group_definitions[level][group_name]["patterns"]
        if level in ["L1", "L2"]:
            for pattern in patterns:
                vl = [l for l in ds_in_labels
                      if l.split("_")[0] == pattern
                      and not l.endswith("_Num")
                      and not l.endswith("_Samples")]
                var_list += vl
        elif level == "L3":
            var_list += patterns
        else:
            msg = f"Level {level} not implemented yet"
            ui.notify(msg)
            return

        with ui.row().classes('w-full items-center justify-between pb-2'):
            with ui.row() as before_after_row:
                self.btn_before = ui.button('Before', on_click=lambda: self.set_group_data('in')) \
                        .props('color=primary')
                self.btn_after = ui.button('After', on_click=lambda: self.set_group_data('out')) \
                        .props('color=grey')
            before_after_row.set_visibility(self.state.mode == "qc")

            self.group_date_label = ui.label(self.state.get_time_range_str()).classes('text-xs font-semibold text-slate-600')

            with ui.row():
                ui.button('Time Series', on_click=lambda: self.display_group_plot(var_list, 'ts'))
                ui.button('Fingerprints', on_click=lambda: self.display_group_plot(var_list, 'fp'))

        self.current_group_vars = var_list
        self.current_plot_type = 'ts'
        self.group_plot_display = ui.element('div').classes('w-full flex-grow relative overflow-y-auto')
        self.display_group_plot(var_list, 'ts')

    def display_group_plot(self, var_list, plot_type):
        self.group_plot_display.clear()
        self.current_plot_type = plot_type
        source_key = "in" if self.group_view_mode == "in" else "out"
        ds = self.state.ds_in if source_key == "in" else self.state.ds_out

        if ds is None:
            return

        # Filter var_list to variables present in dataset, excluding QC flag variables
        valid_vars = [
                v for v in var_list
                if v in ds and not v.endswith('_QC') and not v.endswith('_QCFlag')
            ]
        if not valid_vars:
            with self.group_plot_display:
                ui.label("No matching variables found in dataset").classes("text-grey-7 italic p-4")
            return
        with self.group_plot_display:
            if plot_type == 'ts':
                num_vars = len(valid_vars)
                # Allocate ~140px per subplot, with a 500px floor
                fig_height = max(500, num_vars * 140)

                fig = make_subplots(
                    rows=num_vars,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.01
                )

                for i, v in enumerate(valid_vars):
                    time_data, cleaned_data = self.state.get_cleaned_data(v, source_key)
                    if cleaned_data is not None:
                        fig.add_trace(
                            go.Scattergl(
                                x=time_data,
                                y=cleaned_data,
                                name=v,
                                mode='lines+markers',
                                marker=dict(color='#1f77b4', size=4),
                                line=dict(color='#d62728', width=1, dash='dash'),
                                connectgaps=False
                            ),
                            row=i + 1,
                            col=1
                        )

                        # Badge inside the upper-left corner
                        ax_suffix = "" if i == 0 else str(i + 1)
                        fig.add_annotation(
                            xref=f"x{ax_suffix} domain",
                            yref=f"y{ax_suffix} domain",
                            x=0.015,
                            y=0.92,
                            text=f"<b>{v}</b>",
                            showarrow=False,
                            font=dict(size=11, color="#2c3e50"),
                            bgcolor="rgba(255, 255, 255, 0.75)",
                            bordercolor="rgba(200, 200, 200, 0.6)",
                            borderwidth=1,
                            borderpad=2
                        )

                        fig.update_yaxes(
                            title_text="",
                            tickfont=dict(size=9),
                            ticks="outside",
                            ticklen=3,
                            row=i + 1,
                            col=1
                        )

                start_ts, end_ts = self.state.get_window_bounds()
                xaxis_kwargs = dict(
                                tickfont=dict(size=10),
                                ticks="outside",
                                ticklen=3,
                                row=num_vars,
                                col=1
                            )
                if start_ts is not None and end_ts is not None:
                    xaxis_kwargs['range'] = [start_ts.to_pydatetime(), end_ts.to_pydatetime()]
                fig.update_xaxes(**xaxis_kwargs)

                fig.update_layout(
                                template='plotly_white',
                                showlegend=False,
                                height=fig_height,
                                margin=dict(l=45, r=25, t=15, b=35),
                                uirevision=self.state.date_window
                            )
                ui.plotly(fig).classes('w-full')

            elif plot_type == 'fp':
                num_cols = len(valid_vars)
                h_spacing = 0.035  # Tighter panel spacing to maximize width

                fig = make_subplots(
                    rows=1,
                    cols=num_cols,
                    shared_yaxes=True,
                    horizontal_spacing=h_spacing,
                    subplot_titles=valid_vars
                )

                col_width = (1.0 - (num_cols - 1) * h_spacing) / num_cols
                cbar_len = col_width * 0.92

                has_any_fp = False
                for i, v in enumerate(valid_vars):
                    x_axis, y_axis, z_data = self.state.get_fingerprint_data(v, source_key)
                    if z_data is not None:
                        has_any_fp = True
                        cbar_x = i * (col_width + h_spacing) + (col_width / 2.0)

                        fig.add_trace(
                            go.Heatmap(
                                z=z_data,
                                x=x_axis,
                                y=y_axis,
                                colorscale='Viridis',
                                showscale=True,
                                colorbar=dict(
                                    orientation='h',
                                    len=cbar_len,
                                    thickness=8,        # Compact height
                                    x=cbar_x,
                                    xanchor='center',
                                    y=-0.08,            # Tightly hugs the X axis
                                    yanchor='top',
                                    tickfont=dict(size=8)
                                ),
                                name=v
                            ),
                            row=1,
                            col=i + 1
                        )

                        # Drop X-axis slightly and keep Hour title tight
                        fig.update_xaxes(
                            title=dict(text="Hour", font=dict(size=10), standoff=2),
                            tickvals=[0, 6, 12, 18, 23],
                            tickfont=dict(size=9),
                            ticks="outside",
                            ticklen=3,
                            row=1,
                            col=i + 1
                        )

                if not has_any_fp:
                    ui.label("No data available in the selected date window.").classes("text-grey-7 italic p-4")
                    return

                # Shared Y-axis: Year-only major labels (%Y) with 3-month minor ticks
                fig.update_yaxes(
                    title_text="",                      # Omit "Date" to save left margin space
                    tickformat="%Y",                    # Display only year (e.g. 2024, 2025)
                    dtick="M12",                        # Major tick every 12 months (1 year)
                    minor=dict(
                        dtick="M3",                     # Minor tick every 3 months (quarterly)
                        ticks="outside",
                        ticklen=3,
                        showgrid=False                  # Keeps heatmaps uncluttered
                    ),
                    tickfont=dict(size=10),
                    ticks="outside",
                    ticklen=4,
                    row=1,
                    col=1
                )

                fig.update_layout(
                    template='plotly_white',
                    # Maximized vertical height: small top/bottom/left padding
                    margin=dict(l=45, r=25, t=25, b=48),
                    uirevision=self.state.date_window
                )

                ui.plotly(fig).classes('w-full h-full')

    def render_single_plot(self, var_name):
        self.state.current_variable = var_name
        self.current_dragmode = 'zoom'  # Reset dragmode cleanly for the new variable

        is_qc_mode = (self.state.mode == "qc")
        plot_height_class = 'h-[85%]' if is_qc_mode else 'h-full'

        # 1. Build the plot display container ONCE
        # Date range header above the plot
        date_span = self.state.get_time_range_str()
        self.single_date_label = ui.label(date_span).classes('w-full text-center text-xs font-semibold text-slate-600 pb-1')
        self.single_date_label.set_visibility(bool(date_span))
        #if date_span:
            #ui.label(date_span).classes('w-full text-center text-xs font-semibold text-slate-600 pb-1')

        # 1. Build the plot display container ONCE
        plot_height_class = 'h-[82%]' if self.state.mode == "qc" else 'h-[95%]'
        self.single_plot_display = ui.column().classes(f'w-full {plot_height_class} relative')
        with self.single_plot_display:
            with ui.row().classes('absolute z-10 m-2'):
                self.mode_btn = ui.button(
                        icon='crop_free',
                            on_click=self.toggle_drag_mode
                            ).props('round color=primary elevated')
                self.mode_btn.set_visibility(False)

            # Placeholder empty figure that gets updated in update_single_plot
            self.plotly_chart = ui.plotly(go.Figure()).classes('w-full h-full')

        # 2. Build the control tabs below the plot ONLY in QC mode
        if is_qc_mode:
            lower, upper = self.state.get_range_limits(var_name)
            dependencies = self.state.get_dependencies(var_name)
            exclusions = self.state.get_exclusions(var_name)

            with ui.column().classes('w-full border-t bg-slate-50'):
                with ui.row().classes('w-full items-center justify-between pr-4'):
                    with ui.tabs(on_change=lambda e: self.toggle_button_visibility(e.value)).props('align=left').classes('flex-grow') as self.tabs:
                        self.t1 = ui.tab('Range Check')
                        with ui.tab('Exclude Dates') as self.t2:
                            self.exclude_badge = ui.badge('', color='primary').props('floating')
                            self.exclude_badge.set_visibility(False)
                        with ui.tab('Depends On') as self.t3:
                            self.dep_badge = ui.badge('', color='primary').props('floating')
                            self.dep_badge.set_visibility(False)
                        self.t4 = ui.tab('Filters')
                        self.t5 = ui.tab('Stats')

                    ui.button('APPLY', icon='check', on_click=self.apply_qc_settings).props('color=positive dense outline')

                    with ui.tab_panels(self.tabs, value=self.t1).classes('w-full bg-transparent'):
                        with ui.tab_panel(self.t1):
                            with ui.row().classes('items-center gap-4'):
                                self.range_max = ui.number('Upper', value=upper).classes('w-32').props('outlined dense')
                                self.range_min = ui.number('Lower', value=lower).classes('w-32').props('outlined dense')

                        with ui.tab_panel(self.t2):
                            ex_label = (
                                    f"Pending Exclusions ({len(exclusions)})"
                                    if exclusions else "Pending Exclusions"
                                )

                            with ui.row().classes('items-center gap-4 w-full'):
                                self.exclude_start = ui.input('Start (YYYY-MM-DD HH:MM)').classes('w-44').props('outlined dense')
                                self.exclude_end = ui.input('End (YYYY-MM-DD HH:MM)').classes('w-44').props('outlined dense')
                                ui.button(icon='add', on_click=self.add_exclusion_to_list).props('flat dense')
                                self.exclude_list_display = ui.select(
                                        options=exclusions,
                                        value=exclusions[0] if exclusions else None,
                                        label=ex_label
                                        ).classes('flex-grow').props('outlined dense')
                                ui.button(icon='delete', on_click=self.delete_selected_exclusion) \
                                        .props('flat dense color=negative')

                            self._update_exclusion_indicator()

                        with ui.tab_panel(self.t3):
                            available_covariates = self._get_permissible_covariates(var_name)

                            if var_name not in self.state.pending_dependencies:
                                self.state.pending_dependencies[var_name] = list(dependencies)
                            existing_dependencies = self.state.pending_dependencies[var_name]

                            for dep in existing_dependencies:
                                if dep in available_covariates:
                                    available_covariates.remove(dep)

                            sorted_deps = sorted(existing_dependencies)
                            dep_label = (
                                    f"Active Covariates ({len(sorted_deps)})"
                                    if sorted_deps else "Active Covariates for this Variable"
                                )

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
                                        options=sorted_deps,
                                        value=sorted_deps[0] if sorted_deps else None,
                                        label=dep_label
                                        ).classes('flex-grow').props('outlined dense')

                                self.btn_remove_covariate = ui.button(
                                        icon='delete',
                                        on_click=self.remove_covariate_from_list
                                        ).props('flat dense color=negative')

                            self._update_dependency_indicator(var_name)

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
        """Dynamic styling, live statistics, and unified WebGL rendering."""
        var_name = self.state.current_variable
        if not var_name or not hasattr(self, 'plotly_chart'):
            return

        time_in, data_in = self.state.get_cleaned_data(var_name, "in")
        time_out, data_out = self.state.get_cleaned_data(var_name, "out")

        # --- STATS PANEL CALCULATIONS ---
        flag_name = f"{var_name}_QCFlag"
        if self.state.mode == "qc" and flag_name in self.state.ds_out and hasattr(self, 'stat_range'):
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

        trace_type = go.Scattergl

        style_out = dict(
                mode='lines+markers',
                marker=dict(color='#1f77b4', size=4),
                line=dict(color='#d62728', width=1, dash='dash')
            )

        style_in = dict(
                mode='lines',
                line=dict(color='#7f7f7f', width=0.8)
            )

        fig = go.Figure()

        if self.state.mode == "qc":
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

        start_ts, end_ts = self.state.get_window_bounds()
        xaxis_cfg = (
                dict(range=[start_ts.to_pydatetime(), end_ts.to_pydatetime()])
                if (start_ts is not None and end_ts is not None)
                else dict()
            )

        fig.update_layout(
                dragmode=self.current_dragmode,
                template='plotly_white',
                showlegend=False,
                margin=dict(l=60, r=60, t=10, b=40),
                uirevision=self.state.date_window,
                xaxis=xaxis_cfg,
                yaxis=dict(
                    title=dict(text=f"{var_name} (Source / L1)", font=dict(color="#d62728")),
                    tickfont=dict(color="#d62728"),
                    linecolor="#d62728",
                    ticks="outside",
                    tickcolor="#d62728"
                    ),
                yaxis2=dict(
                    overlaying="y",
                    side="right",
                    title=dict(text=f"{var_name} (Current / {self.state.mode})", font=dict(color="#1f77b4")),
                    tickfont=dict(color="#1f77b4"),
                    linecolor="#1f77b4",
                    ticks="outside",
                    tickcolor="#1f77b4"
                )
            )

        # Update the figure in place without recreating the component
        self.plotly_chart.update_figure(fig)

    def set_dirty(self, dirty: bool):
        """Updates internal dirty state and syncs with the browser beforeunload flag."""
        self.state.is_dirty = dirty
        js_val = "true" if dirty else "false"
        ui.run_javascript(f"window.pyfluxweb_is_dirty = {js_val};")

    def set_group_data(self, mode):
        """Toggles between ds_in and ds_out and refreshes the group plot."""
        self.group_view_mode = mode
        self.btn_before.props(f'color={"primary" if mode == "in" else "grey"}')
        self.btn_after.props(f'color={"primary" if mode == "out" else "grey"}')
        self.display_group_plot(self.current_group_vars, self.current_plot_type)

    def show_active_sessions(self):
        """Displays currently connected browser sessions, loaded sites, and dirty flags."""
        with ui.dialog() as dialog, ui.card().classes('p-5 min-w-[520px] gap-3'):
            ui.label(f'Active Browser Sessions ({len(ACTIVE_SESSIONS)})').classes('text-base font-bold text-slate-800')

            if not ACTIVE_SESSIONS:
                ui.label('No active sessions recorded.').classes('text-sm text-slate-500 italic')
            else:
                with ui.column().classes('w-full gap-2 divide-y divide-slate-200'):
                    for cid, info in list(ACTIVE_SESSIONS.items()):
                        st = info['state']
                        status_color = 'text-amber-700 font-semibold' if st.is_dirty else 'text-slate-600'
                        dirty_label = 'UNSAVED EDITS' if st.is_dirty else 'Clean'
                        with ui.row().classes('w-full items-center justify-between pt-2 text-sm'):
                            with ui.column().classes('gap-0'):
                                ui.label(f"{info['username']}  •  Site: {st.site_name}").classes('font-medium text-slate-800')
                                ui.label(f"Mode: {st.mode} ({st.level or '-'})  •  Connected: {info['connected_at']}").classes('text-xs text-slate-500')
                            ui.label(dirty_label).classes(f'text-xs {status_color}')

            with ui.row().classes('w-full justify-end mt-2'):
                ui.button('Close', on_click=dialog.close).props('flat')

        dialog.open()

    def toggle_button_visibility(self, tab_name):
        """Updates visibility when switching tabs."""
        if hasattr(self, 'mode_btn') and not self.mode_btn.is_deleted:
            is_exclude_tab = (tab_name == 'Exclude Dates' or tab_name == getattr(self, 't2', None))
            self.mode_btn.set_visibility(is_exclude_tab)

            if not is_exclude_tab and self.current_dragmode == 'select':
                self.toggle_drag_mode()

    def toggle_drag_mode(self):
        """Instantly toggles dragmode via JavaScript to preserve plot zoom level."""
        if not hasattr(self, 'mode_btn') or self.mode_btn.is_deleted:
            return

        self.current_dragmode = 'select' if self.current_dragmode == 'zoom' else 'zoom'
        self.mode_btn.props(f'icon={"search" if self.current_dragmode == "select" else "crop_free"}')

        if hasattr(self, 'plotly_chart') and not self.plotly_chart.is_deleted:
            ui.run_javascript(f'''
                                  const gd = document.getElementById("c{self.plotly_chart.id}");
                                  if (gd) {{
                                  Plotly.relayout(gd, {{dragmode: "{self.current_dragmode}"}});

                                  if (!gd._hasSelectListener) {{
                                  gd.on('plotly_selected', function(eventData) {{
                                  if (eventData && eventData.range && eventData.range.x) {{
                                  emitEvent('plotly_box_selected', eventData.range.x);
                                  }}
                                  }});
                                  gd._hasSelectListener = true;
                                  }}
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

            # Only write ExcludeDates if there are active exclusions
            if current_exclusions:
                exclude_dict = {str(i): str(entry).strip() for i, entry in enumerate(current_exclusions)}
                v_sec['ExcludeDates'] = exclude_dict
            else:
                if 'ExcludeDates' in v_sec:
                    v_sec.pop('ExcludeDates')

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
            # Coordinate-align ds_in to ds_out's exact time axis before copying
            aligned_in = self.state.ds_in[v_name].sel(time=self.state.ds_out['time'], method='nearest')
            self.state.ds_out[v_name].values = aligned_in.values.copy()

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

        self.set_dirty(True)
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
        #time_values = self.state.ds_in['time'].values
        time_values = self.state.ds_out['time'].values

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

        #time_values = self.state.ds_in['time'].values
        time_values = self.state.ds_out['time'].values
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
        #time_work = self.state.ds_in['time'].values
        time_work = self.state.ds_out['time'].values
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

    def _update_dependency_indicator(self, var_name: str):
        """Syncs the Depends On tab badge and Active Covariates select label/value."""
        deps = sorted(self.state.pending_dependencies.get(var_name, []))
        count = len(deps)

        if hasattr(self, 'dep_badge') and not self.dep_badge.is_deleted:
            self.dep_badge.text = str(count)
            self.dep_badge.set_visibility(count > 0)

        if hasattr(self, 'covariate_list') and not self.covariate_list.is_deleted:
            self.covariate_list.label = (
                    f"Active Covariates ({count})"
                    if count > 0 else "Active Covariates for this Variable"
                )
            if self.covariate_list.value not in deps:
                self.covariate_list.value = deps[0] if deps else None
            self.covariate_list.update()

    def _update_exclusion_indicator(self):
        """Syncs the Exclude Dates tab badge and Pending Exclusions select label/value."""
        if not hasattr(self, 'exclude_list_display') or self.exclude_list_display.is_deleted:
            return

        exclusions = list(self.exclude_list_display.options or [])
        count = len(exclusions)

        if hasattr(self, 'exclude_badge') and not self.exclude_badge.is_deleted:
            self.exclude_badge.text = str(count)
            self.exclude_badge.set_visibility(count > 0)

        self.exclude_list_display.label = (
                f"Pending Exclusions ({count})"
                if count > 0 else "Pending Exclusions"
            )
        if self.exclude_list_display.value not in exclusions:
            self.exclude_list_display.value = exclusions[0] if exclusions else None
        self.exclude_list_display.update()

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
        self._update_dependency_indicator(var_name)

        self.covariate_select.value = None
        self.covariate_list.value = selected

        self.covariate_select.update()
        self.covariate_list.update()
        ui.notify(f'Added {selected} to pending covariates (Staged).')

    def add_exclusion_to_list(self):
        """Adds current input values to the list, normalized to YYYY-MM-DD HH:MM."""
        start = self.exclude_start.value.strip() if self.exclude_start.value else ""
        end = self.exclude_end.value.strip() if self.exclude_end.value else ""
        if not start or not end:
            return

        try:
            # Parse through pandas to standardize whatever format was entered
            start_dt = pandas.to_datetime(start)
            end_dt = pandas.to_datetime(end)

            start_str = start_dt.strftime('%Y-%m-%d %H:%M')
            end_str = end_dt.strftime('%Y-%m-%d %H:%M')
            new_entry = f"{start_str},{end_str}"

            current_options = list(self.exclude_list_display.options)
            if new_entry not in current_options:
                current_options.append(new_entry)
                self.exclude_list_display.options = current_options
                self.exclude_list_display.value = new_entry
                self._update_exclusion_indicator()
                ui.notify(f"Added exclusion range: {new_entry}")
        except Exception as e:
            ui.notify(f"Invalid date format: {e}", color='negative')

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
            self._update_exclusion_indicator()

            self.apply_qc_settings()
            ui.notify(f"Deleted exclusion and cleared inputs: {selected}")

    def get_active_exclusions(self) -> list:
        """Returns the list of exclusion strings from the UI select box."""
        return list(self.exclude_list_display.options)

    def _build_var_node(self, node_id: str, var_name: str, ds: xr.Dataset) -> dict:
        attrs = ds[var_name].attrs if var_name in ds else {}
        long_name = str(attrs.get('long_name', '')).strip()
        units = str(attrs.get('units', '')).strip()

        if long_name and units:
            tip = f"{long_name} ({units})"
        elif long_name:
            tip = long_name
        else:
            tip = var_name

        return {'id': node_id, 'label': var_name, 'tooltip': tip}

    def _get_permissible_covariates(self, dependent_var: str) -> list[str]:
        """
        Returns all valid time-series variables that can be used as covariates
        for dependent_var without creating circular dependencies.
        """
        source_ds = self.state.ds_in if self.state.ds_in is not None else self.state.ds_out
        if source_ds is None:
            return []

        # 1. Filter out QC flags, scalars, coordinates, and non-time-series metadata
        candidate_vars = [
                v for v in source_ds.data_vars.keys()
                if not v.endswith("_QCFlag")
                and not v.endswith("_QC")
                and 'time' in source_ds[v].dims
                and v not in ('crs', 'station_name', 'latitude', 'longitude', 'elevation')
            ]

        # 2. Build the unified dependency graph (combining config and live pending stage)
        dep_graph: dict[str, set[str]] = {}

        # From loaded control file
        if self.state.config and 'Variables' in self.state.config:
            for v_name, v_sec in self.state.config['Variables'].items():
                cov_str = v_sec.get('DependencyCheck', {}).get('source', '')
                if cov_str:
                    dep_graph[v_name] = {c.strip() for c in cov_str.split(',') if c.strip()}

        # Overlay staged pending dependencies in memory
        for v_name, cov_list in self.state.pending_dependencies.items():
            if cov_list:
                dep_graph[v_name] = set(cov_list)
            elif v_name in dep_graph:
                del dep_graph[v_name]

        # 3. Helper to detect if 'target' eventually reaches 'dependent_var'
        def would_cause_cycle(candidate: str) -> bool:
            # If candidate is the dependent_var itself, it's circular
            if candidate == dependent_var:
                return True

            # Traverse upstream from candidate to see if dependent_var is an ancestor
            visited = set()
            stack = [candidate]
            while stack:
                curr = stack.pop()
                if curr == dependent_var:
                    return True
                if curr not in visited:
                    visited.add(curr)
                    stack.extend(dep_graph.get(curr, []))
            return False

        # 4. A candidate is permissible if choosing it does NOT form a cycle
        permissible = [
                v for v in candidate_vars
                if not would_cause_cycle(v)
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
        """Syncs active UI settings, saves control file, recalculates all QC, and writes NetCDF."""
        if not self.state.config_path:
            ui.notify("No file loaded to save.", color='negative')
            return

        if self.state.ds_out is None:
            ui.notify("No dataset found to save.", color='warning')
            return

        try:
            # 0. Flush any pending UI edits for the currently selected variable into self.state.config
            if self.state.mode == "qc" and self.state.current_variable and hasattr(self, 'range_min'):
                self.apply_qc_settings()

            # 1. Save the control file back to its source path
            self.state.config.list_values = False
            self.state.config.filename = str(self.state.config_path)
            self.state.config.write()

            # 2. Run full QC pass from L1 using the updated control file
            self.recalculate_all_from_config()

            # 3. Resolve output NetCDF path from [Files] section
            files_sec = self.state.config.get('Files', {})
            data_dir = Path(files_sec.get('file_path', ''))
            out_nc_name = files_sec.get('out_filename', '')

            if not data_dir or not data_dir.exists():
                data_dir = Path(self.state.config_path).parent

            nc_out = (data_dir / out_nc_name) if out_nc_name else (data_dir / (Path(self.state.config_path).stem + "_QC.nc"))

            # Atomic save for NetCDF to prevent HDF5 file-lock conflicts
            temp_nc_out = nc_out.with_suffix('.tmp.nc')
            self.state.ds_out.to_netcdf(temp_nc_out, format='NETCDF4')
            temp_nc_out.replace(nc_out)

            self.set_dirty(False)
            ui.notify(f"Saved control file, ran QC, and wrote {nc_out.name}", color='positive')

        except Exception as e:
            ui.notify(f"Save failed: {str(e)}", color='negative')
            print(f"Detailed Save Error: {e}")

# --- 4. Local File Picker Layer ---

class local_file_picker(ui.dialog):
    def __init__(self, directory: str, *,
                 multiple: bool = False,
                 show_hidden_files: bool = False) -> None:
        super().__init__()

        self.roots = {
            'control': str(Path(CONTROL_FILES_DIR).expanduser()),
            'data': str(Path(DATA_FILES_DIR).expanduser()),
        }

        initial_dir = str(Path(directory).expanduser())
        if initial_dir.startswith(self.roots['data']):
            self.active_root_key = 'data'
        else:
            self.active_root_key = 'control'

        self.current_root = self.roots[self.active_root_key]
        self.upper_limit = Path(self.current_root)
        self.path = Path(initial_dir)
        self.show_hidden_files = show_hidden_files

        with self, ui.card():
            with ui.row().classes('w-full gap-2'):
                self.btn_control = ui.button(
                    'Control Files',
                    icon='tune',
                    on_click=lambda: self.switch_root('control')
                ).props('small')

                self.btn_data = ui.button(
                    'Data Files',
                    icon='storage',
                    on_click=lambda: self.switch_root('data')
                ).props('small')

            self.grid = ui.aggrid({
                'columnDefs': [{'field': 'name', 'headerName': 'File'}],
                'rowSelection': 'multiple' if multiple else 'single',
            }, html_columns=[0]).classes('w-96').on('cellDoubleClicked', self.handle_double_click)

            with ui.row().classes('w-full justify-end'):
                ui.button('Cancel', on_click=self.close).props('outline')
                ui.button('Ok', on_click=self._handle_ok)

        self._update_root_buttons()
        self.update_grid()

    def _update_root_buttons(self):
        if self.active_root_key == 'control':
            self.btn_control.props('color=primary remove=outline')
            self.btn_data.props('outline remove=color')
        else:
            self.btn_data.props('color=primary remove=outline')
            self.btn_control.props('outline remove=color')

    def switch_root(self, root_key: str):
        """Switches between Control Files (/home/pisaac/Sites) and Data Files (/opt/data/sites)."""
        old_root = Path(self.current_root)
        new_root = Path(self.roots[root_key])

        self.active_root_key = root_key
        self.current_root = str(new_root)
        self.upper_limit = new_root
        self._update_root_buttons()

        # Convenience: if currently inside a site subfolder, jump to the same site in the other root if it exists
        try:
            rel_path = self.path.relative_to(old_root)
            site_name = rel_path.parts[0] if rel_path.parts else None
            if site_name and (new_root / site_name).is_dir():
                self.path = new_root / site_name
                self.update_grid()
                return
        except ValueError:
            pass

        self.path = new_root
        self.update_grid()

    def _is_path_allowed(self, target_str: str, allowed_sites: list) -> bool:
        if 'all' in allowed_sites:
            return True
        if target_str == self.current_root:
            return True
        return any(target_str.startswith(os.path.join(self.current_root, s)) for s in allowed_sites)

    def go_to_path(self, target: str):
        allowed_sites = app.storage.user.get('allowed_sites', [])
        target_expanded = str(Path(target).expanduser())

        if self._is_path_allowed(target_expanded, allowed_sites):
            self.path = Path(target_expanded)
            self.update_grid()
        else:
            ui.notify("Access Denied: Path sits outside your authorized repository profile scope.", color='negative')

    def update_grid(self) -> None:
        allowed_sites = app.storage.user.get('allowed_sites', [])

        if not self._is_path_allowed(str(self.path), allowed_sites):
            self.path = Path(os.path.join(self.current_root, allowed_sites[0]))

        if not self.path.exists():
            ui.notify(f"Directory not found: {self.path}", color='warning')
            self.grid.options['rowData'] = []
            self.grid.update()
            return

        paths = list(self.path.glob('*'))
        if not self.show_hidden_files:
            paths = [p for p in paths if not p.name.startswith('.')]

        if str(self.path) == self.current_root and 'all' not in allowed_sites:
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
    port = int(os.getenv("PFW_PORT", "8080"))
    storage_secret = os.getenv("PFW_STORAGE_SECRET")
    if not storage_secret:
        raise RuntimeError("PFW_STORAGE_SECRET environment variable must be set.")

    ui.run(
        host="127.0.0.1",
        port=port,
        storage_secret=storage_secret,
        reload=False,
        title="PyFluxWeb",
        tailwind=True,
        reconnect_timeout=3600.0,
    )