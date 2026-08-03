from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import pandas as pd

from mj_etc import ETC


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'mj_etc'
DEFAULT_PLOT_PATH = BASE_DIR / 'figs' / 'snr_for_time_gui.png'
FIXED_PLOT_LIMIT_S = 10000.0


def load_options():
	bandtab = pd.read_csv(DATA_DIR / 'bandpass_params.csv')
	camtab = pd.read_csv(DATA_DIR / 'camera_params.csv')
	teltab = pd.read_csv(DATA_DIR / 'telescope_params.csv')
	bandpasses_by_detector = {}
	for detector_name in camtab.name:
		qe_column = detector_name + '_qe'
		bandpasses_by_detector[detector_name] = list(bandtab.loc[bandtab[qe_column] > 0, 'name'])
	return {
		'bandpasses': list(bandtab.name),
		'bandpasses_by_detector': bandpasses_by_detector,
		'detectors': list(camtab.name),
		'telescopes': list(teltab.name),
		'moon_phases': ['bright', 'grey', 'dark'],
	}


class ETCGui:
	def __init__(self, root):
		self.root = root
		self.root.title('Mt John Exposure Time Calculator')
		self.options = load_options()
		self.plot_path = DEFAULT_PLOT_PATH
		self.status_var = tk.StringVar(value='Ready')
		self.warning_var = tk.StringVar(value='')
		self.legend_var = tk.StringVar(value='')
		self.plot_subheading_var = tk.StringVar(value='Telescope / camera selection')

		self.detector_var = tk.StringVar(value='MOA')
		self.telescope_var = tk.StringVar(value='1.8m')
		self.bandpass_var = tk.StringVar(value='moaR')
		self.moon_phase_var = tk.StringVar(value='bright')
		self.magnitude_var = tk.StringVar(value='')
		self.target_snr_var = tk.StringVar(value='')
		self.exposure_time_var = tk.StringVar(value='')

		self.snr_result_var = tk.StringVar(value='-')
		self.requested_snr_result_var = tk.StringVar(value='-')
		self.solve_time_var = tk.StringVar(value='-')
		self.solve_time_label = None
		self.solve_time_value_label = None
		self.exposure_result_label = None
		self.exposure_result_value_label = None
		self.solve_status_var = tk.StringVar(value='-')
		self.plot_file_var = tk.StringVar(value=str(self.plot_path.relative_to(BASE_DIR)))

		self.current_etc = None
		self.current_curve = None
		self.bandpass_widget = None
		self.left_panel = None
		self.status_label = None
		self.warning_label = None
		self.legend_label = None
		self.exposure_result_var = tk.StringVar(value='-')

		self._build_layout()
		self._sync_bandpass_options()
		self.status_var.set('Select the setup, enter magnitude, and provide either required SNR or required exposure time.')
		self.warning_var.set('')
		self.legend_var.set(self._build_plot_legend_message())
		self._clear_plot()
		self.root.after_idle(self._update_text_wraplengths)

	def _build_layout(self):
		self.root.columnconfigure(0, weight=0)
		self.root.columnconfigure(1, weight=1)
		self.root.rowconfigure(0, weight=1)

		self.left_panel = ttk.Frame(self.root, padding=16)
		self.left_panel.grid(row=0, column=0, sticky='nsw')

		right_panel = ttk.Frame(self.root, padding=16)
		right_panel.grid(row=0, column=1, sticky='nsew')
		right_panel.columnconfigure(0, weight=1)
		right_panel.rowconfigure(0, weight=1)

		self._build_inputs(self.left_panel)
		self._build_plots(right_panel)
		self.left_panel.bind('<Configure>', self._update_text_wraplengths)

	def _build_inputs(self, parent):
		selectors = ttk.LabelFrame(parent, text='Inputs', padding=12)
		selectors.grid(row=0, column=0, sticky='new')
		selectors.columnconfigure(1, weight=1)

		self._add_combobox(selectors, 'Telescope', self.telescope_var, self.options['telescopes'], 0)
		self._add_combobox(selectors, 'Instrument', self.detector_var, self.options['detectors'], 1, on_change=self._on_detector_change)
		self.bandpass_widget = self._add_combobox(selectors, 'Passband', self.bandpass_var, self.options['bandpasses'], 2)
		self._add_combobox(selectors, 'Moon phase', self.moon_phase_var, self.options['moon_phases'], 3)
		self._add_entry(selectors, 'Magnitude (AB)', self.magnitude_var, 4)
		self._add_entry(selectors, 'Required SNR', self.target_snr_var, 5)
		self._add_entry(selectors, 'Required exposure time (s)', self.exposure_time_var, 6)

		results_frame = ttk.LabelFrame(parent, text='Results', padding=12)
		results_frame.grid(row=1, column=0, sticky='new', pady=(12, 0))
		results_frame.columnconfigure(1, weight=1)

		self._add_result(results_frame, 'Requested SNR', self.requested_snr_result_var, 0)
		self.solve_time_label = ttk.Label(results_frame, text='Exposure time for required SNR (s)')
		self.solve_time_label.grid(row=1, column=0, sticky='w', padx=(0, 12), pady=4)
		self.solve_time_value_label = tk.Label(results_frame, textvariable=self.solve_time_var, anchor='w')
		self.solve_time_value_label.grid(row=1, column=1, sticky='w', pady=4)
		self._add_result(results_frame, 'SNR for exposure time', self.snr_result_var, 2)
		self.exposure_result_label = ttk.Label(results_frame, text='Solved exposure input (s)')
		self.exposure_result_label.grid(row=3, column=0, sticky='w', padx=(0, 12), pady=4)
		self.exposure_result_value_label = tk.Label(results_frame, textvariable=self.exposure_result_var, anchor='w')
		self.exposure_result_value_label.grid(row=3, column=1, sticky='w', pady=4)
		self._add_result(results_frame, 'Time solve status', self.solve_status_var, 4)
		ttk.Button(results_frame, text='Save Plot...', command=self._save_plot).grid(row=5, column=0, columnspan=2, sticky='ew', pady=(8, 0))

		status_frame = ttk.LabelFrame(parent, text='Status', padding=12)
		status_frame.grid(row=2, column=0, sticky='new', pady=(12, 0))
		status_frame.columnconfigure(0, weight=1)
		self.status_label = ttk.Label(status_frame, textvariable=self.status_var, justify='left')
		self.status_label.grid(row=0, column=0, sticky='ew')

		warning_frame = ttk.LabelFrame(parent, text='Warning', padding=12)
		warning_frame.grid(row=3, column=0, sticky='new', pady=(12, 0))
		warning_frame.columnconfigure(0, weight=1)
		self.warning_label = ttk.Label(warning_frame, textvariable=self.warning_var, justify='left')
		self.warning_label.grid(row=0, column=0, sticky='ew')

		legend_frame = ttk.LabelFrame(parent, text='Plot legend', padding=12)
		legend_frame.grid(row=4, column=0, sticky='new', pady=(12, 0))
		legend_frame.columnconfigure(0, weight=1)
		self.legend_label = ttk.Label(legend_frame, textvariable=self.legend_var, justify='left')
		self.legend_label.grid(row=0, column=0, sticky='ew')

	def _update_text_wraplengths(self, _event=None):
		if self.left_panel is None:
			return
		left_width = self.left_panel.winfo_width()
		if left_width <= 1:
			return
		wraplength = max(260, left_width - 70)
		for label in (self.status_label, self.warning_label, self.legend_label):
			if label is not None:
				label.configure(wraplength=wraplength)

	def _build_plots(self, parent):
		plot_frame = ttk.LabelFrame(parent, text='Plots', padding=12)
		plot_frame.grid(row=0, column=0, sticky='nsew')
		plot_frame.columnconfigure(0, weight=1)
		plot_frame.columnconfigure(1, weight=1)
		plot_frame.rowconfigure(1, weight=1)

		ttk.Label(plot_frame, textvariable=self.plot_subheading_var, justify='left').grid(row=0, column=0, columnspan=2, sticky='w', pady=(0, 8))

		self.figure, self.axes = plt.subplots(1, 2, figsize=(11, 5), dpi=100)
		self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
		self.canvas.get_tk_widget().grid(row=1, column=0, columnspan=2, sticky='nsew')

	def _add_combobox(self, parent, label, variable, values, row, on_change=None):
		ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', padx=(0, 8), pady=4)
		widget = ttk.Combobox(parent, textvariable=variable, values=values, state='readonly')
		widget.grid(row=row, column=1, sticky='ew', pady=4)
		if on_change is None:
			widget.bind('<<ComboboxSelected>>', lambda _event: self._refresh_results())
		else:
			widget.bind('<<ComboboxSelected>>', on_change)
		return widget

	def _add_entry(self, parent, label, variable, row):
		ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', padx=(0, 8), pady=4)
		entry = ttk.Entry(parent, textvariable=variable)
		entry.grid(row=row, column=1, sticky='ew', pady=4)
		entry.bind('<Return>', lambda _event: self._refresh_results())

	def _add_result(self, parent, label, variable, row):
		ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', padx=(0, 12), pady=4)
		ttk.Label(parent, textvariable=variable).grid(row=row, column=1, sticky='w', pady=4)

	def _parse_optional_float(self, raw_value, field_name):
		stripped = raw_value.strip()
		if stripped == '':
			return None
		return float(stripped)

	def _parse_inputs(self):
		source_mag_ab = self._parse_optional_float(self.magnitude_var.get(), 'Magnitude (AB)')
		if source_mag_ab is None:
			raise ValueError('Magnitude (AB) is required.')

		target_snr = self._parse_optional_float(self.target_snr_var.get(), 'Required SNR')
		exposure_time_s = self._parse_optional_float(self.exposure_time_var.get(), 'Required exposure time (s)')
		provided_count = int(target_snr is not None) + int(exposure_time_s is not None)
		if provided_count != 1:
			raise ValueError('Provide exactly one of Required SNR or Required exposure time (s).')

		return {
			'detector_name': self.detector_var.get(),
			'telescope_name': self.telescope_var.get(),
			'bandpass_name': self.bandpass_var.get(),
			'moon_phase': self.moon_phase_var.get(),
			'source_mag_ab': source_mag_ab,
			'target_snr': target_snr,
			'exposure_time_s': exposure_time_s,
		}

	def _build_etc(self, inputs):
		return ETC(
			inputs['bandpass_name'],
			inputs['detector_name'],
			inputs['telescope_name'],
			moon_phase=inputs['moon_phase'],
		)

	def _sync_bandpass_options(self):
		detector_name = self.detector_var.get()
		valid_bandpasses = self.options['bandpasses_by_detector'][detector_name]
		if self.bandpass_widget is not None:
			self.bandpass_widget.configure(values=valid_bandpasses)
		if self.bandpass_var.get() not in valid_bandpasses:
			self.bandpass_var.set(valid_bandpasses[0])

	def _on_detector_change(self, _event=None):
		self._sync_bandpass_options()
		self._refresh_results()

	def _compute_plot_curve(self, etc, exposure_time_s, solve_time_s):
		solved_or_requested_max_s = max(exposure_time_s if exposure_time_s is not None else 0.0, solve_time_s if solve_time_s is not None else 0.0)
		solver_grid_stop_s = 0.0
		if etc.last_time_solve is not None and etc.last_time_solve.get('status') == 'above_max_time_grid':
			solver_grid_stop_s = float(etc.last_time_solve.get('time_stop_s', 0.0))
		recommended_max_exposure_s = float(etc.exposure_constraints['recommended_max_exposure_s'])
		max_time_s = max(solved_or_requested_max_s, solver_grid_stop_s)
		max_time_s = max(max_time_s, etc.exposure_constraints['min_exposure_s'])
		warning_exposure_s = etc.exposure_constraints['warning_exposure_s']
		if np.isfinite(warning_exposure_s):
			max_time_s = max(max_time_s, float(warning_exposure_s))
		if max_time_s >= recommended_max_exposure_s:
			plot_stop_s = FIXED_PLOT_LIMIT_S
		else:
			plot_stop_s = max(1.2 * max_time_s, max_time_s + 1.0)
		time_grid_s = np.linspace(0.1, plot_stop_s, 300)
		snr_grid = np.zeros_like(time_grid_s)
		for index, time_s in enumerate(time_grid_s):
			snr_grid[index] = etc._snr_value_for_time_seconds(float(time_s))
		if exposure_time_s is not None:
			etc.exp_time = etc._coerce_exposure_time(exposure_time_s)
			etc.calculate_SNR()
		return time_grid_s, snr_grid

	def _plot_text_sizes(self):
		widget = self.canvas.get_tk_widget()
		width_px = widget.winfo_width()
		height_px = widget.winfo_height()
		if width_px <= 1 or height_px <= 1:
			width_px = int(self.figure.get_figwidth() * self.figure.dpi)
			height_px = int(self.figure.get_figheight() * self.figure.dpi)

		# Keep plot text compact and scale it with available canvas size.
		scale = min(width_px / 1100.0, height_px / 500.0)
		scale = float(np.clip(scale, 0.7, 1.0))
		return {
			'title': 10.0 * scale,
			'label': 9.0 * scale,
			'tick': 8.0 * scale,
			'legend': 7.5 * scale,
			'placeholder': 10.0 * scale,
		}

	def _build_status_message(self, inputs, etc):
		message = 'Results updated for {} / {} / {}.'.format(inputs['telescope_name'], inputs['detector_name'], inputs['bandpass_name'])
		adjustment = etc.last_exposure_adjustment
		if adjustment is not None and adjustment['was_clamped']:
			message += ' Requested exposure below minimum; using {:.6g} s.'.format(adjustment['min_exposure_s'])
		elif etc.last_time_solve is not None and etc.last_time_solve.get('status') == 'below_min_exposure_limit':
			message += ' Required SNR is reached below the minimum exposure; returning {:.6g} s.'.format(etc.last_time_solve['returned_time_s'])
		elif etc.last_time_solve is not None and etc.last_time_solve.get('status') == 'above_max_time_grid':
			message += ' Required SNR is not reached by {:.6g} s.'.format(etc.last_time_solve['time_stop_s'])
		elif adjustment is not None and adjustment['in_warning_region']:
			message += ' Exposure is in the shutter-travel warning region below {:.6g} s.'.format(adjustment['warning_exposure_s'])
		return message

	def _build_warning_message(self, etc, solve_time_s=None):
		adjustment = etc.exposure_constraints
		lines = [
			'minimum exposure = {:.6g} s'.format(adjustment['min_exposure_s']),
		]
		if np.isfinite(adjustment['warning_exposure_s']):
			lines.append('shutter-travel affected below {:.6g} s'.format(adjustment['warning_exposure_s']))
		lines.append('recommended maximum exposure = {:.6g} s'.format(adjustment['recommended_max_exposure_s']))
		if solve_time_s is not None and solve_time_s >= adjustment['recommended_max_exposure_s']:
			lines.append(
				'Exposure time at SNR == {:.6g} s. This exceeds the recommended limit of {:.6g} s.'.format(
					solve_time_s,
					adjustment['recommended_max_exposure_s'],
				)
			)
		notes = adjustment.get('notes')
		if notes:
			for note in notes.split(';'):
				note = note.strip()
				if note:
					lines.append(note)
		return '\n'.join(lines)

	def _build_plot_legend_message(self, curve=None):
		lines = [
			'Blue: SNR vs time',
			'Purple: time vs SNR',
		]
		if curve is None:
			lines.extend([
				'Orange: below minimum time',
				'Khaki: shutter-travel region (if used)',
				'Gray dashed: recommended max time',
				'Green: exposure input and SNR result',
				'Red: required SNR and solved time',
			])
			return '\n'.join(lines)

		min_exposure_s = float(curve['min_exposure_s'])
		lines.append('Orange: t < {:.6g} s (minimum)'.format(min_exposure_s))
		warning_exposure_s = curve['warning_exposure_s']
		if np.isfinite(warning_exposure_s) and warning_exposure_s > min_exposure_s:
			lines.append('Khaki: {:.6g} to {:.6g} s (shutter travel)'.format(min_exposure_s, float(warning_exposure_s)))
		lines.append('Gray dashed: t = {:.6g} s (recommended max)'.format(float(curve['recommended_max_exposure_s'])))

		if curve['exposure_time_s'] is not None:
			lines.append('Green: input exposure and SNR')
		if curve['target_snr'] is not None:
			lines.append('Red dashed: required SNR')
		if curve['solve_time_s'] is not None and curve['target_snr'] is not None:
			lines.append('Red marker: solved time at required SNR')
		return '\n'.join(lines)

	def _refresh_results(self):
		try:
			inputs = self._parse_inputs()
			etc = self._build_etc(inputs)

			target_snr = inputs['target_snr']
			exposure_time_s = inputs['exposure_time_s']
			snr_value = None
			solve_time_s = None

			if exposure_time_s is not None:
				snr = etc.snr_for_time(exposure_time_s, mag=inputs['source_mag_ab'])
				snr_value = float(snr.value)
				etc.last_time_solve = {
					'status': 'forward_only',
				}
			else:
				solve_time = etc.time_for_snr(
					target_snr,
					mag=inputs['source_mag_ab'],
					verbose=False,
					time_stop=FIXED_PLOT_LIMIT_S,
				)
				solve_time_s = None if solve_time is None else float(solve_time.value)
				if solve_time_s is not None:
					snr = etc.snr_for_time(solve_time_s, mag=inputs['source_mag_ab'])
					snr_value = float(snr.value)

			time_grid_s, snr_grid = self._compute_plot_curve(etc, exposure_time_s, solve_time_s)

			self.current_etc = etc
			self.current_curve = {
				'time_grid_s': time_grid_s,
				'snr_grid': snr_grid,
				'exposure_time_s': exposure_time_s,
				'exposure_snr': snr_value,
				'target_snr': target_snr,
				'solve_time_s': solve_time_s,
				'min_exposure_s': etc.exposure_constraints['min_exposure_s'],
				'warning_exposure_s': etc.exposure_constraints['warning_exposure_s'],
				'recommended_max_exposure_s': etc.exposure_constraints['recommended_max_exposure_s'],
				'warning_text': etc._build_exposure_warning_text(),
			}

			self.snr_result_var.set('-' if snr_value is None else '{:.6g}'.format(snr_value))
			self.requested_snr_result_var.set('-' if target_snr is None else '{:.6g}'.format(target_snr))
			limit_reached = solve_time_s is not None and solve_time_s >= etc.exposure_constraints['recommended_max_exposure_s']
			if solve_time_s is None:
				if etc.last_time_solve is not None and etc.last_time_solve.get('status') == 'above_max_time_grid':
					limit_time_s = float(etc.last_time_solve.get('time_stop_s', FIXED_PLOT_LIMIT_S))
					self.solve_time_var.set('{:.6g}  limit reached'.format(limit_time_s))
					self.solve_time_value_label.configure(foreground='red')
				elif etc.last_time_solve is not None and etc.last_time_solve.get('status') in {'below_min_exposure_limit', 'below_min_time_grid'}:
					limit_time_s = float(etc.last_time_solve.get('returned_time_s', etc.exposure_constraints['min_exposure_s']))
					self.solve_time_var.set('{:.6g}  limit reached'.format(limit_time_s))
					self.solve_time_value_label.configure(foreground='red')
				else:
					self.solve_time_var.set('-')
					self.solve_time_value_label.configure(foreground='black')
			elif limit_reached:
				self.solve_time_var.set('{:.6g}  limit reached'.format(solve_time_s))
				self.solve_time_value_label.configure(foreground='red')
			else:
				solve_adjustment = etc.last_exposure_adjustment or {}
				min_exposure_s = float(etc.exposure_constraints['min_exposure_s'])
				warning_exposure_s = etc.exposure_constraints['warning_exposure_s']
				solve_time_limit_reached = bool(solve_adjustment.get('was_clamped')) or bool(solve_adjustment.get('in_warning_region'))
				if solve_time_s <= min_exposure_s or (np.isfinite(warning_exposure_s) and solve_time_s <= float(warning_exposure_s)):
					solve_time_limit_reached = True
				if solve_time_limit_reached:
					self.solve_time_var.set('{:.6g}  limit reached'.format(solve_time_s))
					self.solve_time_value_label.configure(foreground='red')
				else:
					self.solve_time_var.set('{:.6g}'.format(solve_time_s))
					self.solve_time_value_label.configure(foreground='black')
			exposure_adjustment = etc.last_exposure_adjustment or {}
			exposure_limit_reached = False
			if exposure_time_s is not None:
				min_exposure_s = float(etc.exposure_constraints['min_exposure_s'])
				warning_exposure_s = etc.exposure_constraints['warning_exposure_s']
				recommended_max_exposure_s = float(etc.exposure_constraints['recommended_max_exposure_s'])
				exposure_limit_reached = (
					exposure_time_s <= min_exposure_s
					or (np.isfinite(warning_exposure_s) and exposure_time_s <= float(warning_exposure_s))
					or exposure_time_s >= recommended_max_exposure_s
					or bool(exposure_adjustment.get('was_clamped'))
					or bool(exposure_adjustment.get('in_warning_region'))
				)
			if exposure_time_s is None:
				self.exposure_result_var.set('-')
				self.exposure_result_value_label.configure(foreground='black')
			elif exposure_limit_reached:
				self.exposure_result_var.set('{:.6g}  limit reached'.format(exposure_time_s))
				self.exposure_result_value_label.configure(foreground='red')
			else:
				self.exposure_result_var.set('{:.6g}'.format(exposure_time_s))
				self.exposure_result_value_label.configure(foreground='black')
			self.solve_status_var.set(etc.last_time_solve.get('status') if etc.last_time_solve else '-')
			self.status_var.set(self._build_status_message(inputs, etc))
			self.warning_var.set(self._build_warning_message(etc, solve_time_s=solve_time_s))
			self.legend_var.set(self._build_plot_legend_message(self.current_curve))
			self.plot_subheading_var.set('Telescope: {}    Camera: {}    Passband: {}'.format(inputs['telescope_name'], inputs['detector_name'], inputs['bandpass_name']))
			self._render_plot()
		except Exception as exc:
			self.status_var.set('Input or configuration error: {}'.format(exc))
			self.warning_var.set('')
			self.legend_var.set(self._build_plot_legend_message())
			self.snr_result_var.set('-')
			self.requested_snr_result_var.set('-')
			self.solve_time_var.set('-')
			if self.solve_time_value_label is not None:
				self.solve_time_value_label.configure(foreground='black')
			self.exposure_result_var.set('-')
			if self.exposure_result_value_label is not None:
				self.exposure_result_value_label.configure(foreground='black')
			self.solve_status_var.set('-')
			self.plot_subheading_var.set('Telescope / camera selection')
			self.current_curve = None
			self._clear_plot()

	def _render_plot(self):
		if self.current_curve is None:
			self._clear_plot()
			return

		curve = self.current_curve
		sizes = self._plot_text_sizes()
		time_axis = self.axes[0]
		snr_axis = self.axes[1]

		time_axis.clear()
		time_axis.plot(curve['time_grid_s'], curve['snr_grid'], color='tab:blue', linewidth=2)
		time_axis.axvspan(0, curve['min_exposure_s'], color='tab:orange', alpha=0.15, label='Below minimum exposure')
		time_axis.axvline(curve['min_exposure_s'], color='tab:orange', linestyle='-.')
		if np.isfinite(curve['warning_exposure_s']) and curve['warning_exposure_s'] > curve['min_exposure_s']:
			time_axis.axvspan(curve['min_exposure_s'], curve['warning_exposure_s'], color='khaki', alpha=0.18, label='Shutter-travel region')
		if curve['time_grid_s'][-1] >= curve['recommended_max_exposure_s']:
			time_axis.axvline(curve['recommended_max_exposure_s'], color='tab:gray', linestyle='--', label='Recommended maximum exposure')
		if curve['exposure_time_s'] is not None and curve['exposure_snr'] is not None:
			time_axis.scatter([curve['exposure_time_s']], [curve['exposure_snr']], color='tab:green', label='SNR for exposure time', zorder=3)
			time_axis.axvline(curve['exposure_time_s'], color='tab:green', linestyle=':')
			time_axis.axhline(curve['exposure_snr'], color='tab:green', linestyle='--', label='Resulting SNR')
		if curve['target_snr'] is not None:
			time_axis.axhline(curve['target_snr'], color='tab:red', linestyle='--', label='Required SNR')
		if curve['solve_time_s'] is not None and curve['target_snr'] is not None:
			time_axis.scatter([curve['solve_time_s']], [curve['target_snr']], color='tab:red', label='Exposure time for required SNR', zorder=3)
			time_axis.axvline(curve['solve_time_s'], color='tab:red', linestyle=':')
		time_axis.set_xlabel('Exposure time [s]', fontsize=sizes['label'])
		time_axis.set_ylabel('Signal-to-noise ratio', fontsize=sizes['label'])
		time_axis.set_title('SNR vs Exposure Time', fontsize=sizes['title'])
		time_axis.tick_params(axis='both', labelsize=sizes['tick'])
		time_axis.grid(alpha=0.3)

		snr_axis.clear()
		snr_axis.plot(curve['snr_grid'], curve['time_grid_s'], color='tab:purple', linewidth=2)
		snr_axis.axhspan(0, curve['min_exposure_s'], color='tab:orange', alpha=0.15, label='Below minimum exposure')
		snr_axis.axhline(curve['min_exposure_s'], color='tab:orange', linestyle='-.')
		if np.isfinite(curve['warning_exposure_s']) and curve['warning_exposure_s'] > curve['min_exposure_s']:
			snr_axis.axhspan(curve['min_exposure_s'], curve['warning_exposure_s'], color='khaki', alpha=0.18, label='Shutter-travel region')
		if curve['time_grid_s'][-1] >= curve['recommended_max_exposure_s']:
			snr_axis.axhline(curve['recommended_max_exposure_s'], color='tab:gray', linestyle='--', label='Recommended maximum exposure')
		if curve['exposure_time_s'] is not None and curve['exposure_snr'] is not None:
			snr_axis.scatter([curve['exposure_snr']], [curve['exposure_time_s']], color='tab:green', label='Exposure input', zorder=3)
			snr_axis.axhline(curve['exposure_time_s'], color='tab:green', linestyle=':')
			snr_axis.axvline(curve['exposure_snr'], color='tab:green', linestyle='--', label='Resulting SNR')
		if curve['target_snr'] is not None:
			snr_axis.axvline(curve['target_snr'], color='tab:red', linestyle='--', label='Required SNR')
		if curve['solve_time_s'] is not None and curve['target_snr'] is not None:
			snr_axis.scatter([curve['target_snr']], [curve['solve_time_s']], color='tab:red', label='Solved exposure time', zorder=3)
			snr_axis.axhline(curve['solve_time_s'], color='tab:red', linestyle=':')
		snr_axis.set_xlabel('Signal-to-noise ratio', fontsize=sizes['label'])
		snr_axis.set_ylabel('Exposure time [s]', fontsize=sizes['label'])
		snr_axis.set_title('Exposure Time vs SNR', fontsize=sizes['title'])
		snr_axis.tick_params(axis='both', labelsize=sizes['tick'])
		snr_axis.grid(alpha=0.3)

		self.figure.tight_layout()
		self.canvas.draw_idle()

	def _clear_plot(self):
		sizes = self._plot_text_sizes()
		for axis, title in zip(self.axes, ['SNR vs Exposure Time', 'Exposure Time vs SNR']):
			axis.clear()
			axis.set_title(title, fontsize=sizes['title'])
			axis.text(
				0.5,
				0.5,
				'Awaiting valid input',
				ha='center',
				va='center',
				transform=axis.transAxes,
				fontsize=sizes['placeholder'],
			)
			axis.tick_params(axis='both', labelsize=sizes['tick'])
		self.canvas.draw_idle()

	def _save_plot(self):
		if self.current_curve is None:
			self.status_var.set('No plot available to save.')
			return
		selected_path = filedialog.asksaveasfilename(
			title='Save plot image',
			initialdir=str(self.plot_path.parent),
			initialfile=self.plot_path.name,
			defaultextension='.png',
			filetypes=[('PNG image', '*.png'), ('All files', '*.*')],
		)
		if not selected_path:
			self.status_var.set('Save plot cancelled.')
			return

		save_path = Path(selected_path)
		save_path.parent.mkdir(parents=True, exist_ok=True)
		self.figure.savefig(save_path, dpi=150, bbox_inches='tight')
		self.plot_path = save_path

		try:
			display_path = str(save_path.relative_to(BASE_DIR))
		except ValueError:
			display_path = str(save_path)
		self.plot_file_var.set(display_path)
		self.status_var.set('Saved plot to {}.'.format(display_path))


def main():
	root = tk.Tk()
	style = ttk.Style(root)
	if 'clam' in style.theme_names():
		style.theme_use('clam')
	screen_width = root.winfo_screenwidth()
	screen_height = root.winfo_screenheight()
	window_width = max(980, int(screen_width * 0.8))
	window_height = max(640, int(screen_height * 0.8))
	window_width = min(window_width, screen_width)
	window_height = min(window_height, screen_height)
	x_offset = max(0, (screen_width - window_width) // 2)
	y_offset = max(0, (screen_height - window_height) // 2)
	root.geometry(f'{window_width}x{window_height}+{x_offset}+{y_offset}')
	app = ETCGui(root)
	root.minsize(980, 640)
	root.mainloop()
	return app


if __name__ == '__main__':
	main()
	