import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
import astropy.constants as const
import pandas as pd

import os 

package_directory = os.path.dirname(os.path.abspath(__file__)) + '/'

def mag2flux(mag):
	"""
	Convert magnitude to flux
	
	Input:
		mag: magnitude

	Output:
		flux: flux in erg/s/cm^2/A
	"""
	flux = 10**(-(mag+48.6)/2.5)
	flux = flux * u.erg / u.s / u.cm**2 / u.Hz
	return flux

class ETC():

	def __init__(self,bandpass,detector,telescope,source_mag=np.nan,moon_phase='dark',seeing=2):
		"""
		Class to calculate the signal to noise ratio of a source in a given bandpass for telescopes and detectors at Mt John.

		Input:
			bandpass: name of the bandpass
			detector: name of the detector
			telescope: name of the telescope
			source_mag: magnitude of the source
			moon_phase: phase of the moon (dark, grey, or bright)
			seeing: seeing of the telescope

		"""
		self.detector = self._set_detector(detector,bandpass)
		self.telescope = self._set_telescope(telescope)
		self.source_mag = source_mag
		self.seeing = seeing
		self.aper = self.aperture_size()
		self.aper_pix = self.aperture_size_pix()
		self.sky = Sky(moon_phase, self.aper, self.detector, self.telescope)
		self.source = Source(source_mag, self.detector, self.telescope)
		self.exp_time = np.nan
		# calculated
		self.noise = np.nan
		self.signal = np.nan
		self.snr = np.nan
		self.last_time_solve = None
		self.last_exposure_adjustment = None
		self.exposure_constraints = self._get_exposure_constraints()


	def _get_detector_params(self,name):
		"""
		Get the detector parameters from the detectors.csv file.
		
		Input:
			name: name of the detector
		"""
		table = pd.read_csv(package_directory + 'camera_params.csv')
		name_upper = str(name).upper()
		matches = table[table['name'].astype(str).str.upper() == name_upper]
		if matches.empty:
			m = 'Detector {} does not exist'.format(name)
			raise ValueError(m)
		params = matches.iloc[0].copy()
		if name_upper == 'HERCULES':
			fallback_values = {
				'dark_current': 0.2,
				'read_noise': 3.0,
				'gain': 1.0,
				'pixel_size': 13.5,
			}
			for key, value in fallback_values.items():
				if pd.isna(params.get(key, np.nan)):
					params[key] = value
		return params

	def _get_bandpass(self,bandpass):
		"""
		Set the bandpass object.
		
		Input:
			bandpass: name of the bandpass
		"""
		b = Bandpass(bandpass)
		return b

	def _get_exposure_constraints(self):
		"""
		Get exposure-time limits for the detector/telescope combination.
		"""
		table = pd.read_csv(package_directory + 'exposure_constraints.csv')
		detector_name = str(self.detector.name).strip().upper()
		telescope_name = str(self.telescope.name).strip().upper()
		telescope_aliases = {
			telescope_name,
			str(self.telescope.diameter.to_value(u.m)).strip(),
			f"{self.telescope.diameter.to_value(u.m):g}m",
		}
		detector_aliases = {
			detector_name,
			detector_name.replace('CAM', ''),
			detector_name.replace('CAMERA', ''),
		}
		normalized_aliases = {
			str(alias).strip().upper().replace(' ', '')
			for alias in telescope_aliases
			if str(alias).strip()
		}
		normalized_detector_aliases = {
			str(alias).strip().upper().replace(' ', '')
			for alias in detector_aliases
			if str(alias).strip()
		}

		def normalize_alias(value):
			return str(value).strip().upper().replace(' ', '')

		matches = []
		for _, row in table.iterrows():
			row_detector = normalize_alias(row['detector'])
			if row_detector not in normalized_detector_aliases:
				continue
			row_telescope = normalize_alias(row['telescope'])
			if row_telescope in normalized_aliases:
				matches.append(row)

		if len(matches) == 0:
			return {
				'min_exposure_s': 0.1,
				'warning_exposure_s': np.nan,
				'recommended_max_exposure_s': 10000.0,
				'notes': '',
			}
		row = matches[0]
		warning_exposure_s = row['warning_exposure_s'] if pd.notna(row['warning_exposure_s']) else np.nan
		recommended_max_exposure_s = row['recommended_max_exposure_s'] if pd.notna(row['recommended_max_exposure_s']) else 10000.0
		return {
			'min_exposure_s': float(row['min_exposure_s']),
			'warning_exposure_s': float(warning_exposure_s) if pd.notna(warning_exposure_s) else np.nan,
			'recommended_max_exposure_s': float(recommended_max_exposure_s),
			'notes': row['notes'] if pd.notna(row['notes']) else '',
		}

	def _set_detector(self,name,bandpass):
		"""
		Set the detector object.

		Input:
			name: name of the detector
			bandpass: name of the bandpass
		"""
		p = self._get_detector_params(name)
		b =  self._get_bandpass(bandpass)
		d = Detector(name = p['name'], dark_current = p['dark_current'] / u.s, 
					 read_noise = p['read_noise'] , gain = p['gain'],
					 pixel_size = p['pixel_size'] * u.um, bandpass = b)
		return d

	def _get_telescope_params(self,name):
		"""
		Get the telescope parameters from the telescopes.csv file.

		Input:
			name: name of the telescope
		"""
		table = pd.read_csv(package_directory + 'telescope_params.csv')
		name_upper = str(name).upper()
		matches = table[table['name'].astype(str).str.upper() == name_upper]
		if matches.empty:
			raise ValueError('Telescope {} does not exist'.format(name))
		params = matches.iloc[0]
		return params
	
	def _set_telescope(self,name):
		"""
		Set the telescope object.
		"""
		p = self._get_telescope_params(name)
		t = Telescope(name = p['name'], diameter = p['diameter'], 
					  throughput = p['throughput'], f_num = p['f_num'])
		return t

	def print_status(self):
		"""
		Print the status of the ETC object.
		"""
		print('ETC status:')
		print('  detector_name: {}'.format(self.detector.name))
		print('  bandpass_name: {}'.format(self.detector.bandpass.name))
		print('  detector_qe_fraction: {:.6g}'.format(float(self.detector.qe)))
		print('  telescope_name: {}'.format(self.telescope.name))
		print('  telescope_diameter_m: {:.6g}'.format(self.telescope.diameter.to_value(u.m)))
		print('  telescope_throughput_fraction: {:.6g}'.format(float(self.telescope.throughput)))
		print('  source_mag_ab: {:.6g}'.format(float(self.source.mag)))
		print('  photometric_aperture_area_arcsec2_model: {:.6g}'.format(float(self.aper)))
		print('  photometric_aperture_area_pix2: {:.6g}'.format(float(self.aper_pix)))
		print('  sky_brightness_mag_ab_per_arcsec2: {:.6g}'.format(float(self.sky.sky_brightness)))
		print('  sky_photon_rate_per_s: {:.6g}'.format(self.sky.photons.to_value(1 / u.s)))
		print('  source_photon_rate_per_s: {:.6g}'.format(self.source.photons.to_value(1 / u.s)))
		print('  min_exposure_time_s: {:.6g}'.format(self.exposure_constraints['min_exposure_s']))
		if np.isfinite(self.exposure_constraints['warning_exposure_s']):
			print('  shutter_warning_exposure_s: {:.6g}'.format(self.exposure_constraints['warning_exposure_s']))
		print('  recommended_max_exposure_time_s: {:.6g}'.format(self.exposure_constraints['recommended_max_exposure_s']))
		if isinstance(self.exp_time, u.Quantity):
			if self.exp_time.shape == ():
				print('  exposure_time_s: {:.6g}'.format(self.exp_time.to_value(u.s)))
		if isinstance(self.signal, u.Quantity) and np.isfinite(np.asarray(self.signal.value)).all():
			if np.asarray(self.signal.value).shape == ():
				print('  signal_counts_model: {:.6g}'.format(float(self.signal.value)))
		if isinstance(self.noise, u.Quantity) and np.isfinite(np.asarray(self.noise.value)).all():
			if np.asarray(self.noise.value).shape == ():
				print('  noise_counts_rms_model: {:.6g}'.format(float(self.noise.value)))
		if isinstance(self.snr, u.Quantity) and np.isfinite(np.asarray(self.snr.value)).all():
			if np.asarray(self.snr.value).shape == ():
				print('  snr_dimless: {:.6g}'.format(float(self.snr.value)))
		print('')

	def _apply_exposure_constraints(self, exptime):
		"""
		Clamp exposure times to the configured minimum exposure limit.
		"""
		exptime_seconds = np.asarray(exptime.to_value(u.s), dtype=float)
		min_exposure_s = float(self.exposure_constraints['min_exposure_s'])
		warning_exposure_s = self.exposure_constraints['warning_exposure_s']
		clamped_seconds = np.maximum(exptime_seconds, min_exposure_s)
		clamped_mask = exptime_seconds < min_exposure_s
		warning_mask = np.zeros_like(exptime_seconds, dtype=bool)
		if np.isfinite(warning_exposure_s):
			warning_mask = exptime_seconds < float(warning_exposure_s)
		self.last_exposure_adjustment = {
			'requested_exposure_s': exptime_seconds.item() if exptime_seconds.shape == () else exptime_seconds.copy(),
			'effective_exposure_s': clamped_seconds.item() if clamped_seconds.shape == () else clamped_seconds.copy(),
			'min_exposure_s': min_exposure_s,
			'warning_exposure_s': float(warning_exposure_s) if np.isfinite(warning_exposure_s) else np.nan,
			'recommended_max_exposure_s': float(self.exposure_constraints['recommended_max_exposure_s']),
			'was_clamped': bool(np.any(clamped_mask)),
			'in_warning_region': bool(np.any(warning_mask)),
			'notes': self.exposure_constraints['notes'],
		}
		return clamped_seconds * u.s

	def _build_exposure_warning_text(self):
		"""
		Return plot/status text for the configured exposure limits.
		"""
		min_exposure_s = self.exposure_constraints['min_exposure_s']
		warning_exposure_s = self.exposure_constraints['warning_exposure_s']
		recommended_max_exposure_s = self.exposure_constraints['recommended_max_exposure_s']
		parts = ['minimum exposure = {:.6g} s'.format(min_exposure_s)]
		if np.isfinite(warning_exposure_s):
			parts.append('shutter-travel affected below {:.6g} s'.format(warning_exposure_s))
		parts.append('recommended maximum exposure = {:.6g} s'.format(recommended_max_exposure_s))
		return '; '.join(parts)

	def _emit_solve_message(self, status, target_snr, time_start_s, time_stop_s, time_step_s, detail):
		"""
		Emit standardized solver status messages with explicit units.
		"""
		print(
			'Solve status: {} | target_snr_dimless={} | time_grid_s=[{:.6g}, {:.6g}] step_s={:.6g} | {}'.format(
				status,
				target_snr,
				time_start_s,
				time_stop_s,
				time_step_s,
				detail,
			)
		)


	def calc_sky_photons(self):
		"""
		Calculate the expected number of photons from the sky.
		"""
		self.sky.sky_signal()

	def calc_source_photons(self):
		"""
		Calculate the expected number of photons from the input source.
		"""
		self.source.source_signal()

	def aperture_size_pix(self):
		"""
		Calculate the aperture size of the telescope in the given bandpass, telescope & detector setup.
		"""
		ps = self.telescope.platescale * self.detector.pix_size.to(u.mm).value
		pix2 = self.aper / ps**2
		return pix2

	def aperture_size(self):
		"""
		Calculate the aperture size of the telescope in the given bandpass, telescope & detector setup.

		Output:
			pix2: aperture size in pixels^2
		"""
		pix2 = np.pi*(self.seeing * 1.5)**2
		return pix2

	def calculate_noise(self):
		"""
		Calculate the noise of the source in the given bandpass, telescope & detector setup.
		"""

		self.sky.sky_signal()
		self.source.source_signal()
		self._dc_noise = np.sqrt(self.detector.dark_current * self.exp_time * self.aper_pix
			 					 * self.detector.gain)
		self._sky_noise = np.sqrt(self.sky.photons * self.telescope.throughput 
								  * self.exp_time * self.detector.qe * self.detector.gain)
		self._source_noise = np.sqrt(self.source.photons * self.telescope.throughput 
				 			    	 * self.exp_time * self.detector.qe * self.detector.gain)
		self._read_noise = self.detector.read_noise * np.sqrt(self.aper_pix)
		noise = np.sqrt(self._dc_noise**2 + self._sky_noise**2 + self._source_noise**2 + self._read_noise**2)
		self.noise = noise


	def calculate_signal(self):
		"""
		Calculate the expected signal from the input source.
		"""
		self.source.source_signal()
		source = (self.source.photons * self.telescope.throughput 
				  * self.exp_time * self.detector.qe)
		self.signal = source

	def calculate_SNR(self):
		"""
		Calculate the signal to noise ratio of the source in the given bandpass, telescope & detector setup.
		"""
		self.calculate_noise()
		self.calculate_signal()
		self.snr = self.signal / self.noise

	def _coerce_exposure_time(self, time):
		"""
		Convert scalar or array exposure time input to seconds as an astropy quantity.
		"""
		if isinstance(time, u.Quantity):
			exptime = time.to(u.s)
		else:
			exptime = np.asarray(time) * u.s
		if np.any(exptime <= 0 * u.s):
			raise ValueError('Exposure time must be positive')
		return self._apply_exposure_constraints(exptime)

	def _snr_value_for_time_seconds(self, time_seconds):
		"""
		Evaluate SNR at a scalar exposure time in seconds.
		"""
		self.exp_time = self._coerce_exposure_time(time_seconds)
		self.calculate_SNR()
		return float(self.snr.value)


	def time_for_snr(self,snr,mag=None,plot=False,time_start=0.1,time_stop=1e4,time_step=1.0,verbose=True,refine_iters=8,show_plot=True,plot_save_path=None):
		"""
		Calculate the time needed to observe a given SNR.

		Inputs:
			snr: SNR to observe
			mag: magnitude of the source
			plot: if True, plot the time vs. SNR
			show_plot: if True, display the plot window
			plot_save_path: optional path to save plot image
			verbose: if True, print warnings when no solution is found in the sampled range
			refine_iters: number of bisection refinement iterations after bracketing
		
		Outputs:
			time: time needed to observe the given SNR

		"""
		if mag is not None:
			self.source = Source(mag, self.detector, self.telescope)

		time = np.arange(time_start, time_stop + time_step, time_step) * u.s
		self.exp_time = self._coerce_exposure_time(time)
		self.calculate_SNR()
		snr_series = self.snr

		target_snr = float(snr)
		snr_values = np.asarray(snr_series.value, dtype=float)
		time_values = np.asarray(self.exp_time.value, dtype=float)
		is_monotonic = np.all(np.diff(snr_values) >= 0)
		nearest_ind = int(np.argmin(np.abs(snr_values - target_snr)))
		min_exposure_s = float(self.exposure_constraints['min_exposure_s'])

		self.last_time_solve = {
			'target_snr': target_snr,
			'min_snr': float(np.nanmin(snr_values)),
			'max_snr': float(np.nanmax(snr_values)),
			'time_start_s': float(time_values[0]),
			'time_stop_s': float(time_values[-1]),
			'time_step_s': float(time_step),
			'nearest_index': nearest_ind,
			'nearest_time_s': float(time_values[nearest_ind]),
			'nearest_snr': float(snr_values[nearest_ind]),
			'is_monotonic': bool(is_monotonic),
			'min_exposure_s': min_exposure_s,
			'warning_exposure_s': self.last_exposure_adjustment['warning_exposure_s'] if self.last_exposure_adjustment is not None else np.nan,
			'status': 'unknown',
		}

		if not np.all(np.isfinite(snr_values)):
			self.last_time_solve['status'] = 'non_finite_snr'
			if verbose:
				self._emit_solve_message(
					'non_finite_snr',
					target_snr,
					time_start,
					time_stop,
					time_step,
					'non-finite SNR encountered during solve',
				)
			return None

		if target_snr <= snr_values[0]:
			if time_start < min_exposure_s:
				self.last_time_solve['status'] = 'below_min_exposure_limit'
				self.last_time_solve['returned_time_s'] = min_exposure_s
				returned_time = min_exposure_s * u.s
			else:
				self.last_time_solve['status'] = 'below_min_time_grid'
				self.last_time_solve['returned_time_s'] = float(time_values[0])
				returned_time = time[0]
			if plot:
				plot_limit = max(returned_time.to_value(u.s), min_exposure_s)
				t = time <= 1.2 * plot_limit * u.s
				self.snr_plot(time, target_snr, t, 0, snr_series=snr_series, show_plot=show_plot, plot_save_path=plot_save_path)
			return returned_time

		if target_snr > snr_values[-1]:
			self.last_time_solve['status'] = 'above_max_time_grid'
			if verbose:
				self._emit_solve_message(
					'above_max_time_grid',
					target_snr,
					time_start,
					time_stop,
					time_step,
					'target SNR not reached by maximum sampled exposure time',
				)
			return None

		if is_monotonic:
			high_ind = int(np.searchsorted(snr_values, target_snr, side='left'))
			low_ind = max(high_ind - 1, 0)
			t_low = time_values[low_ind]
			t_high = time_values[high_ind]
			s_low = snr_values[low_ind]
			s_high = snr_values[high_ind]

			if s_high == s_low:
				time_est_s = t_high
			else:
				frac = (target_snr - s_low) / (s_high - s_low)
				time_est_s = t_low + frac * (t_high - t_low)

			if refine_iters > 0 and s_high > s_low:
				left_t = float(t_low)
				right_t = float(t_high)
				for _ in range(int(refine_iters)):
					mid_t = 0.5 * (left_t + right_t)
					mid_snr = self._snr_value_for_time_seconds(mid_t)
					if mid_snr >= target_snr:
						right_t = mid_t
					else:
						left_t = mid_t
				time_est_s = 0.5 * (left_t + right_t)

			time_est = time_est_s * u.s
			self.last_time_solve['status'] = 'solved_interpolated'
			self.last_time_solve['returned_time_s'] = float(time_est_s)
			if plot:
				plot_limit = max(time_est_s, min_exposure_s)
				t = time <= 1.2 * plot_limit * u.s
				plot_ind = int(np.argmin(np.abs(time_values - time_est_s)))
				self.snr_plot(time, target_snr, t, plot_ind, snr_series=snr_series, show_plot=show_plot, plot_save_path=plot_save_path)
			return time_est

		# Fallback for non-monotonic traces: return nearest sampled point.
		self.last_time_solve['status'] = 'nearest_non_monotonic'
		self.last_time_solve['returned_time_s'] = float(time_values[nearest_ind])
		if plot:
			t = time <= 1.2 * time[nearest_ind]
			self.snr_plot(time, target_snr, t, nearest_ind, snr_series=snr_series, show_plot=show_plot, plot_save_path=plot_save_path)
		return time[nearest_ind]

	def snr_plot(self,time,snr,t,ind,snr_series=None,show_plot=True,plot_save_path=None):
		"""
		Plot the SNR vs time
		
		Inputs:
			time: time array in seconds
			snr: SNR array
			t: boolean array for time array
			ind: index of the time array where the SNR is closest to the desired SNR
			snr_series: optional SNR series to plot (defaults to self.snr)
			show_plot: if True, display the plot window
			plot_save_path: optional path to save the plot image
		"""
		if snr_series is None:
			snr_series = self.snr
		plt.figure()
		plt.plot(time[t],snr_series[t])
		plt.axvline(time[ind].value,color='k',linestyle=':')
		plt.text(0.3,0.2,'Time to SNR = {}'.format(time[ind]),transform=plt.gca().transAxes,fontsize=12)
		plt.axhline(snr,ls='--',color='r',label='$SNR={}$'.format(snr))
		min_exposure_s = self.exposure_constraints['min_exposure_s']
		warning_exposure_s = self.exposure_constraints['warning_exposure_s']
		plt.axvspan(0, min_exposure_s, color='tab:orange', alpha=0.15, label='Below minimum exposure')
		plt.axvline(min_exposure_s, color='tab:orange', linestyle='-.')
		if np.isfinite(warning_exposure_s) and warning_exposure_s > min_exposure_s:
			plt.axvspan(min_exposure_s, warning_exposure_s, color='tab:yellow', alpha=0.12, label='Shutter-travel region')
		plt.text(0.03, 0.97, self._build_exposure_warning_text(), transform=plt.gca().transAxes, va='top', fontsize=10)
		plt.ylabel('Signal-to-noise ratio',fontsize=15)
		plt.xlabel('Exposure time [s]',fontsize=15)
		plt.legend(loc='best')
		plt.tight_layout()
		if plot_save_path is not None:
			plt.savefig(plot_save_path, dpi=150, bbox_inches='tight')
			print('Saved plot image: {}'.format(plot_save_path))
		if show_plot:
			plt.show()
		else:
			plt.close()

	def snr_for_time(self,time,mag=None,plot=False,show_plot=True,plot_save_path=None):
		"""
		Calculate the SNR for a given time.
		
		Input:
			time: time in seconds
			mag: source magnitude
			plot: if True, plot SNR as a function of exposure time
			show_plot: if True, display the plot window
			plot_save_path: optional path to save plot image
		"""
		if mag is not None:
			self.source = Source(mag, self.detector, self.telescope)
		self.exp_time = self._coerce_exposure_time(time)
		self.calculate_SNR()

		if plot:
			time_values = np.atleast_1d(self.exp_time.to_value(u.s))
			if time_values.size > 1:
				plot_time = time_values * u.s
				plot_snr = np.atleast_1d(self.snr.value)
				ind = int(np.argmax(time_values))
				mask = np.ones(time_values.shape, dtype=bool)
				self.snr_plot(plot_time, float(plot_snr[ind]), mask, ind, snr_series=plot_snr, show_plot=show_plot, plot_save_path=plot_save_path)
			else:
				target_time_s = float(time_values[0])
				stop_s = max(1.2 * target_time_s, target_time_s + 1.0)
				time_grid = np.linspace(0.1, stop_s, 300)
				snr_grid = np.zeros_like(time_grid)
				for i, t_s in enumerate(time_grid):
					snr_grid[i] = self._snr_value_for_time_seconds(float(t_s))
				target_snr = self._snr_value_for_time_seconds(target_time_s)
				ind = int(np.argmin(np.abs(time_grid - target_time_s)))
				self.snr_plot(time_grid * u.s, target_snr, np.ones(time_grid.shape, dtype=bool), ind, snr_series=snr_grid, show_plot=show_plot, plot_save_path=plot_save_path)
				self.exp_time = self._coerce_exposure_time(time)
				self.calculate_SNR()

		return self.snr




class Telescope():
	def __init__(self,name,diameter,throughput,f_num):
		"""
		Class for telescope parameters.

		Inputs:
			name: string
			diameter: float
			throughput: float
			f_num: float
		"""
		self.name = name
		self.f_num = f_num
		self.diameter = diameter * u.m
		self.throughput = throughput
		self.area = np.pi*(self.diameter/2)**2
		self.platescale = self.calculate_plate_scale()

	def calculate_plate_scale(self):
		"""
		Calculate the plate scale of the telescope.
		"""
		p = 206265 / (self.f_num * self.diameter.to(u.mm).value) # 
		return p


class Sky():
	def __init__(self,moon_phase,aper,detector,telescope):
		"""
		Class for the sky background.

		Inputs:
			moon_phase: Moon phase in 'bright', 'grey', 'dark'
			aper: Aperture for photometry
			detector: Detector object
			telescope: Telescope object
		"""
		self.detector = detector
		self.telescope = telescope
		self.aper = aper
		self.moon_phase = moon_phase
		self.sky_brightness = self._get_sky()
		self.sky_signal()


	def _get_band_brightness(self):
		"""
		Table values taken from: 
		https://www.mso.anu.edu.au/~pfrancis/reference/reference/node4.html
		"""
		tab = pd.read_csv(package_directory + 'sky_brightness.csv')
		if self.detector.bandpass._tab_ind >= len(tab):
			raise ValueError('No sky-brightness row for bandpass {}!'.format(self.detector.bandpass.name))
		t = tab.iloc[self.detector.bandpass._tab_ind]
		return t

	def _get_sky(self):
		"""
		Calculate the sky brightness in the given bandpass.
		"""
		tab = self._get_band_brightness()
		sky = tab[self.moon_phase]
		return sky

	def sky_signal(self):
		"""
		Calculate the sky signal in the given bandpass in photons per second.
		"""
		#ps = self.telescope.platescale * self.detector.pix_size.to(u.mm).value
		# multiply by plate scale
		sky = self.sky_brightness  # this needs to be 
		# convert to mag
		flux = mag2flux(sky) * self.aper
		#convert to SI units 
		flux = flux.to(u.J/u.s/u.Hz/u.m**2)
		# convert to Lambda [J/s/m/m^2/pix]
		flux_lam = flux * const.c / (self.detector.bandpass.wavelength.to(u.m)**2)
		#flux_lam = flux_lam.to(u.J/ u.s/ u.m /u.m**2)
		# multiply by bandwidth [J/s/m^2/pix]
		flux_lam = flux_lam * self.detector.bandpass.bandwidth.to(u.m)
		# multiply by size of telescope [J/s/pix]
		flux_lam = flux_lam * self.telescope.area
		# divide by average energy of a photon 
		sky_photons = flux_lam / ((const.h * const.c)/self.detector.bandpass.wavelength.to(u.m))
		sky_photons = sky_photons.to(1/u.s)
		self.photons = sky_photons



class Source():
	def __init__(self,mag,detector,telescope):
		"""
		Class to calculate the source signal for a given magnitude.

		Inputs:
			mag: magnitude of the source
			detector: detector object
			telescope: telescope object
		"""
		# defined
		self.mag = mag 
		self.detector = detector
		self.telescope = telescope
		# calculated
		self.photons = np.nan

	def source_signal(self):
		"""
		Calculate the source signal in the given bandpass in photons per second.
		"""
		source = mag2flux(self.mag)
		#convert to SI units 
		flux = source.to(u.J/u.s/u.Hz/u.m**2)
		# convert to Lambda [J/s/m/m^2]
		flux_lam = flux * const.c / (self.detector.bandpass.wavelength.to(u.m)**2)
		# multiply by bandwidth [J/s/m^2]
		flux_lam = flux_lam * self.detector.bandpass.bandwidth.to(u.m)
		# multiply by size of pixel [J/s]
		flux_lam = flux_lam * self.telescope.area
		photons = flux_lam / ((const.h * const.c)/self.detector.bandpass.wavelength.to(u.m))
		photons = photons.to(1/u.s)
		self.photons = photons






class Detector():
	def __init__(self,name,dark_current,read_noise,gain,pixel_size,bandpass):
		'''
		Class defining the detector properties.

		Inputs:
			name: name of the detector
			dark_current: dark current in e-/pixel
			read_noise: read noise in e-/pixel
			gain: gain in e-/ADU
			pixel_size: pixel size in m
			bandpass: bandpass object
		'''
		self.name = name
		self.bandpass = bandpass
		self.dark_current = dark_current
		self.read_noise = read_noise
		self.qe = self._get_qe()
		self.gain = gain
		self.pix_size = pixel_size

		self.check_inputs()

	
	def check_inputs(self):
		"""
		Check the inputs to the detector class.
		"""
		if type(self.dark_current) is not type(1/u.s):
			m = 'dark_current must be a float or integer'
			raise ValueError(m)
		#if (type(self.read_noise) is not type(np.int64)) | (type(self.read_noise) is not int):
		#	m = 'read_noise must be a float or integer'
		#	raise ValueError(m)
		if type(self.pix_size) is not type(1*u.um):
			m = 'pixel_size must have an astropy unit'
			raise ValueError(m)
		#if type(self.bandpass) is not type(Bandpass):
		#	m = 'bandpass must be the Bandpass class'
		#	raise ValueError(m)


	def integrated_dark_current(self,time):
		"""
		Calculate the integrated dark current in the given bandpass.

		Inputs:
			time: time in seconds

		Outputs:
			dark_current: dark current in e-
		"""
		dc = self.dark_current * time 
		return dc 

	def _get_qe(self):
		"""
		Calculate the quantum efficiency of the detector.

		Outputs:
			qe: quantum efficiency
		"""
		tab = self.bandpass._table.iloc[self.bandpass._tab_ind]
		candidate_names = [self.name + '_qe']
		legacy_name = self.name.replace('Cam', '')
		if legacy_name != self.name:
			candidate_names.append(legacy_name + '_qe')
		for column_name in candidate_names:
			if column_name in tab.index:
				qe = tab[column_name]
				if qe == 0:
					raise ValueError('!!! Filter is not available for this detector !!!')
				return qe
		raise ValueError('Detector {} does not have a QE entry in the bandpass table'.format(self.name))



class Bandpass():
	def __init__(self,name):
		"""
		Class defining the bandpass properties.

		Inputs:
			name: name of the bandpass
		"""
		self.name = name
		self._table = self._load_table()
		self._tab_ind = self._get_index()

		self.bandwidth = self._get_bandwidth()
		self.wavelength = self._get_wavelength()

	def _load_table(self):
		"""
		Load the bandpass table.

		Outputs:
			table: pandas dataframe
		"""
		tab = pd.read_csv(package_directory + 'bandpass_params.csv')
		return tab

	def _get_index(self):
		"""
		Get the index of the bandpass in the table.

		Outputs:
			tab_ind: index of the bandpass in the table
		"""
		try:
			ind = np.where(self.name == self._table['name'].values)[0][0]
		except:
			raise ValueError('No such filter!')
		return ind

	def _get_bandwidth(self):
		"""
		Get the bandwidth of the bandpass.
		
		Outputs:
			bandwidth: bandwidth in nm
		"""
		bw = self._table.iloc[self._tab_ind]['bandwidth'] * u.nm
		return bw 

	def _get_wavelength(self):
		"""
		Get the wavelength of the bandpass.

		Outputs:
			wavelength: wavelength in nm
		"""
		wav = self._table.iloc[self._tab_ind]['wavelength'] * u.nm
		return wav
