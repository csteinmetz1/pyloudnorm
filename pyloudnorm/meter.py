import warnings
import numpy as np
from . import util
from .iirfilter import IIRfilter

# Limit the input to each filter call to 2 MiB of float64 samples per
# channel, unless a single integration block is longer.
_CHUNK_SAMPLES = 2**18


class Meter(object):
    """ Meter object which defines how the meter operates

    Defaults to the algorithm defined in ITU-R BS.1770-4.

    Parameters
    ----------
    rate : float
        Sampling rate in Hz.
    filter_class : str
        Class of weighting filter used.
        - 'K-weighting'
        - 'Fenton/Lee 1'
        - 'Fenton/Lee 2'
        - 'Dash et al.'
        - 'DeMan'
    block_size : float
        Gating block size in seconds.
    """

    def __init__(self, rate, filter_class="K-weighting", block_size=0.400, overlap=0.75):
        self.rate = rate
        self.filter_class = filter_class
        self.block_size = block_size
        self.overlap = overlap
        self.blockwise_loudness = []

    def integrated_loudness(self, data):
        """ Measure the integrated gated loudness of a signal.

        Uses the weighting filters and block size defined by the meter
        the integrated loudness is measured based upon the gating algorithm
        defined in the ITU-R BS.1770-4 specification.

        Input data must have shape (samples, ch) or (samples,) for mono audio.
        Supports up to 5 channels and follows the channel ordering:
        [Left, Right, Center, Left surround, Right surround]

        Params
        -------
        data : ndarray
            Input multichannel audio data.

        Returns
        -------
        LUFS : float
            Integrated gated loudness of the input measured in dB LUFS.
        """
        util.valid_audio(data, self.rate, self.block_size)
        input_data = data

        if input_data.ndim == 1:
            input_data = np.reshape(input_data, (input_data.shape[0], 1))

        numChannels = input_data.shape[1]
        numSamples  = input_data.shape[0]

        G = [1.0, 1.0, 1.0, 1.41, 1.41] # channel gains
        T_g = self.block_size # 400 ms gating block standard
        Gamma_a = -70.0 # -70 LKFS = absolute loudness threshold
        overlap = self.overlap # overlap of 75% of the block duration
        step = 1.0 - overlap # step size by percentage

        T = numSamples / self.rate # length of the input in seconds
        numBlocks = int(np.round(((T - T_g) / (T_g * step)))+1) # total number of gated blocks (see end of eq. 3)
        j_range = np.arange(0, numBlocks) # indexed list of total blocks
        z = np.zeros(shape=(numChannels,numBlocks)) # instantiate array - trasponse of input

        for i in range(numChannels):
            self._block_energy(input_data[:, i], step, z[i])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            # loudness for each jth block (see eq. 4)
            l = [-0.691 + 10.0 * np.log10(np.sum([G[i] * z[i,j] for i in range(numChannels)])) for j in j_range]
        self.blockwise_loudness = l

        # find gating block indices above absolute threshold
        J_g = [j for j,l_j in enumerate(l) if l_j >= Gamma_a]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            # calculate the average of z[i,j] as show in eq. 5
            z_avg_gated = [np.mean([z[i,j] for j in J_g]) for i in range(numChannels)]
        # calculate the relative threshold value (see eq. 6)
        Gamma_r = -0.691 + 10.0 * np.log10(np.sum([G[i] * z_avg_gated[i] for i in range(numChannels)])) - 10.0

        # find gating block indices above relative and absolute thresholds  (end of eq. 7)
        J_g = [j for j,l_j in enumerate(l) if (l_j > Gamma_r and l_j > Gamma_a)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            # calculate the average of z[i,j] as show in eq. 7 with blocks above both thresholds
            z_avg_gated = np.nan_to_num(np.array([np.mean([z[i,j] for j in J_g]) for i in range(numChannels)]))

        # calculate final loudness gated loudness (see eq. 7)
        with np.errstate(divide='ignore'):
            LUFS = -0.691 + 10.0 * np.log10(np.sum([G[i] * z_avg_gated[i] for i in range(numChannels)]))

        return LUFS

    def _block_energy(self, channel, step, energy):
        """Filter one channel and integrate overlapping blocks without copying the track."""
        block_samples = self.block_size * self.rate
        chunk_size = max(_CHUNK_SAMPLES, int(np.ceil(block_samples)))
        stages = list(self._filters.values())
        # User-defined filters may not support carrying state between chunks.
        if any(type(stage) is not IIRfilter for stage in stages):
            chunk_size = len(channel)

        states = [None] * len(stages)
        tail = np.empty(0, dtype=channel.dtype)
        # Match np.arange's index type in window arithmetic, including when
        # the caller supplied a single-precision overlap or block size.
        j = np.intp(0)
        for start in range(0, len(channel), chunk_size):
            chunk = channel[start:start + chunk_size].copy()
            for index, stage in enumerate(stages):
                if chunk_size >= len(channel):
                    chunk[:] = stage.apply_filter(chunk)
                else:
                    filtered, states[index] = stage._filter_chunk(chunk, states[index])
                    chunk[:] = filtered

            # Reuse the filtered overlap, never feed it through the filters twice.
            offset = start - len(tail)
            stop = start + len(chunk)
            if tail.size:
                chunk = np.concatenate((tail, chunk))
            while j < len(energy):
                lower = int(self.block_size * (j * step) * self.rate)
                upper = int(self.block_size * (j * step + 1) * self.rate)
                if upper > stop and stop < len(channel):
                    tail = chunk[lower - offset:]
                    break
                samples = chunk[lower - offset:upper - offset]
                energy[j] = (1.0 / block_samples) * np.sum(np.square(samples))
                j += 1

    def loudness_range(self, data):
        """ Measure the loudness range of a signal.

        An implementation based on the MATLAB example of TECH 3342 -
        LOUDNESS RANGE: A MEASURE TO SUPPLEMENT EBU R 128 LOUDNESS NORMALIZATION

        Input data must have shape (samples, ch) or (samples,) for mono audio.
        Supports up to 5 channels and follows the channel ordering:
        [Left, Right, Center, Left surround, Right surround]

        Params
        -------
        data : ndarray
            Input multichannel audio data.

        Returns
        -------
        LRA : float
            Loudness Range measure in LU.
            Returns NaN if the signal is too quiet to compute LRA.
        """
        # Save original meter settings to restore after LRA calculation
        original_block_size = self.block_size
        original_overlap = self.overlap

        try:
            # Recommended block size = 3s with a rate at 10Hz (i.e. overlap ~2.9s)
            self.block_size = 3.0
            self.overlap = 0.97
            # the signal should be followed by at least 1.5 s of silence
            data = self._append_silence(data, silence_duration_sec=1.5)
            self.integrated_loudness(data)
            # Input to the rest of the script should be short_term_loudness (before gating)
            if not self.blockwise_loudness:
                raise ValueError("No blockwise loudness found")
            # Constants
            ABS_THRES = -70  # LUFS
            REL_THRES = -20  # LU
            PRC_LOW = 10  # lower percentile
            PRC_HIGH = 95  # upper percentile

            # Apply the absolute-threshold gating
            stl_absgated_vec = [x for x in self.blockwise_loudness if x >= ABS_THRES]

            # Handle edge case: no blocks above absolute threshold
            if len(stl_absgated_vec) == 0:
                return np.nan

            # Apply the relative-threshold gating
            n = len(stl_absgated_vec)
            stl_power = np.sum(np.power(10, np.divide(stl_absgated_vec, 10))) / n
            stl_integrated = 10 * np.log10(stl_power)
            stl_relgated_vec = [x for x in stl_absgated_vec if x >= stl_integrated + REL_THRES]

            # Handle edge case: no blocks above relative threshold
            if len(stl_relgated_vec) == 0:
                return np.nan

            # Compute the high and low percentiles of the distribution of values in stl_relgated_vec
            stl_perc_low = np.percentile(stl_relgated_vec, PRC_LOW)
            stl_perc_high = np.percentile(stl_relgated_vec, PRC_HIGH)
            LRA = stl_perc_high - stl_perc_low
            return LRA
        finally:
            # Restore original meter settings
            self.block_size = original_block_size
            self.overlap = original_overlap

    def _append_silence(self, data, silence_duration_sec):
        num_silence_samples = int(silence_duration_sec * self.rate)
        silence = np.zeros(num_silence_samples)

        # Check the shape of audio_data and append silence accordingly
        if len(data.shape) == 1:
            # Mono audio
            new_audio_data = np.concatenate((data, silence))
        elif len(data.shape) == 2:
            # Stereo or multi-channel audio
            num_channels = data.shape[1]
            silence = np.zeros((num_silence_samples, num_channels))
            new_audio_data = np.concatenate((data, silence), axis=0)
        else:
            raise ValueError("Invalid shape for audio data")
        return new_audio_data

    @property
    def filter_class(self):
        return self._filter_class

    @filter_class.setter
    def filter_class(self, value):
        self._filters = {} # reset (clear) filters
        self._filter_class = value
        if   self._filter_class == "K-weighting":
            self._filters['high_shelf'] = IIRfilter(4.0, 1/np.sqrt(2), 1500.0, self.rate, 'high_shelf')
            self._filters['high_pass'] = IIRfilter(0.0, 0.5, 38.0, self.rate, 'high_pass')
        elif self._filter_class == "Fenton/Lee 1":
            self._filters['high_shelf'] = IIRfilter(5.0, 1/np.sqrt(2), 1500.0, self.rate, 'high_shelf')
            self._filters['high_pass'] = IIRfilter(0.0, 0.5, 130.0, self.rate, 'high_pass')
            self._filters['peaking'] = IIRfilter(0.0, 1/np.sqrt(2), 500.0, self.rate, 'peaking')
        elif self._filter_class == "Fenton/Lee 2": # not yet implemented
            self._filters['high_self'] = IIRfilter(4.0, 1/np.sqrt(2), 1500.0, self.rate, 'high_shelf')
            self._filters['high_pass'] = IIRfilter(0.0, 0.5, 38.0, self.rate, 'high_pass')
        elif self._filter_class == "Dash et al.":
            self._filters['high_pass'] = IIRfilter(0.0, 0.375, 149.0, self.rate, 'high_pass')
            self._filters['peaking'] = IIRfilter(-2.93820927, 1.68878655, 1000.0, self.rate, 'peaking')
        elif self._filter_class == "DeMan":
            self._filters['high_shelf_DeMan'] = IIRfilter(3.99984385397, 0.7071752369554193, 1681.9744509555319, self.rate, 'high_shelf_DeMan')
            self._filters['high_pass_DeMan'] = IIRfilter(0.0, 0.5003270373253953, 38.13547087613982, self.rate, 'high_pass_DeMan')
        elif self._filter_class == "custom":
            pass
        else:
            raise ValueError("Invalid filter class:", self._filter_class)
