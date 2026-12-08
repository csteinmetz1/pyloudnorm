import collections
import warnings
import numpy as np
from . import util
from .iirfilter import IIRfilter

CHANNEL_GAINS = np.array([1.0, 1.0, 1.0, 1.41, 1.41]) # [Left, Right, Center, Left surround, Right surround]
ABSOLUTE_THRESHOLD = -70.0 # -70 LKFS = absolute loudness threshold
SHORT_TERM_WINDOW = 3.0 # short-term loudness window in seconds (EBU Tech 3341)


def block_loudness(z):
    """ Loudness of gating blocks from their mean square energies (see eq. 4 of ITU-R BS.1770-4).

    Params
    -------
    z : ndarray
        Mean square of the frequency weighted signal per channel and block, shape (channels, blocks).

    Returns
    -------
    loudness : ndarray
        Loudness of each block in dB LUFS, shape (blocks,).
    """
    with np.errstate(divide='ignore'):
        return -0.691 + 10.0 * np.log10(np.sum(CHANNEL_GAINS[:z.shape[0], None] * z, axis=0))


def gated_loudness(z):
    """ Gated loudness of a set of blocks, as defined in ITU-R BS.1770-4 (see eq. 5-7).

    Params
    -------
    z : ndarray
        Mean square of the frequency weighted signal per channel and block, shape (channels, blocks).

    Returns
    -------
    LUFS : float
        Gated loudness in dB LUFS, -inf when no block passes both thresholds.
    relative_threshold : float
        Relative threshold in dB LUFS, NaN when no block passes the absolute threshold.
    """
    loudness = block_loudness(z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        # calculate the average of z[i,j] as show in eq. 5 over blocks above the absolute threshold,
        # then the relative threshold value (see eq. 6)
        J_g = loudness >= ABSOLUTE_THRESHOLD
        z_avg_gated = np.array([[np.mean(z_i[J_g])] for z_i in z])
        relative_threshold = block_loudness(z_avg_gated)[0] - 10.0
        # calculate the average of z[i,j] as show in eq. 7 with blocks above both thresholds
        J_g = (loudness > relative_threshold) & (loudness > ABSOLUTE_THRESHOLD)
        z_avg_gated = np.nan_to_num(np.array([[np.mean(z_i[J_g])] for z_i in z]))
    # calculate final loudness gated loudness (see eq. 7)
    return block_loudness(z_avg_gated)[0], relative_threshold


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
        input_data = data.copy()
        util.valid_audio(input_data, self.rate, self.block_size)

        if input_data.ndim == 1:
            input_data = np.reshape(input_data, (input_data.shape[0], 1))

        numChannels = input_data.shape[1]
        numSamples  = input_data.shape[0]

        # Apply frequency weighting filters - account for the acoustic response of the head and auditory system
        for (filter_class, filter_stage) in self._filters.items():
            for ch in range(numChannels):
                input_data[:,ch] = filter_stage.apply_filter(input_data[:,ch])

        T_g = self.block_size # 400 ms gating block standard
        overlap = self.overlap # overlap of 75% of the block duration
        step = 1.0 - overlap # step size by percentage

        T = numSamples / self.rate # length of the input in seconds
        numBlocks = int(np.round(((T - T_g) / (T_g * step)))+1) # total number of gated blocks (see end of eq. 3)
        j_range = np.arange(0, numBlocks) # indexed list of total blocks
        z = np.zeros(shape=(numChannels,numBlocks)) # instantiate array - trasponse of input

        for i in range(numChannels): # iterate over input channels
            for j in j_range: # iterate over total frames
                l = int(T_g * (j * step    ) * self.rate) # lower bound of integration (in samples)
                u = int(T_g * (j * step + 1) * self.rate) # upper bound of integration (in samples)
                # caluate mean square of the filtered for each block (see eq. 1)
                z[i,j] = (1.0 / (T_g * self.rate)) * np.sum(np.square(input_data[l:u,i]))

        self.blockwise_loudness = list(block_loudness(z))
        LUFS, _ = gated_loudness(z)
        return LUFS

    def stream(self, channels=1):
        """ Start measuring the loudness of a signal that arrives in chunks.

        Uses the meter's weighting filters, block size and overlap. The step
        between blocks must be a whole number of samples that divides the
        block size and the 3 s short-term window, as the defaults do at
        sampling rates that are multiples of 10 Hz.

        Params
        -------
        channels : int
            Number of channels of the signal, up to 5.

        Returns
        -------
        stream : LoudnessStream
            Stateful meter; call push() with each chunk and read its loudness properties.
        """
        return LoudnessStream(self, channels)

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


class LoudnessStream(object):
    """ Loudness of a signal that arrives in chunks, created by Meter.stream().

    The readings follow EBU Tech 3341. momentary and short_term cover the
    last block_size (400 ms by default) and the last 3 s of the signal up to
    its last pushed sample, counting the time before the first push as
    silence. integrated and relative_threshold gate the complete blocks
    pushed so far, which are the blocks integrated_loudness() measures on
    the whole signal.

    Weighting filters keep their state between pushes, so any chunking gives
    the same filtered signal. The stream keeps the sum of squares of each
    step (100 ms by default) between overlapping blocks: a block is the sum
    of its steps, and the integrated loudness keeps one value per step and
    channel.
    """

    def __init__(self, meter, channels):
        step = meter.block_size * (1.0 - meter.overlap)
        counts = np.array([meter.rate * step, meter.block_size / step, SHORT_TERM_WINDOW / step])
        if not np.allclose(counts, np.round(counts)):
            raise ValueError("Streaming needs a step between blocks that is a whole number of samples "
                             "and divides the block size and the 3 s short-term window.")
        self._step_samples, self._block_steps, self._short_term_steps = np.round(counts).astype(int).tolist()
        self._filters = list(meter._filters.values())
        self._zi = np.zeros((len(self._filters), channels, 2))
        self._channels = channels
        # squared filtered samples of the incomplete step, and of the last complete steps
        self._partial = np.zeros((0, channels))
        self._recent = collections.deque(maxlen=max(self._block_steps, self._short_term_steps))
        # sum of squares per complete step and channel
        self._step_energy = np.zeros((0, channels))

    def push(self, chunk):
        """ Measure the next chunk of the signal.

        Params
        -------
        chunk : ndarray
            Audio data of any length, shape (samples, ch) or (samples,) for mono audio.
        """
        data = np.reshape(chunk, (len(chunk), -1))
        if data.shape[1] != self._channels:
            raise ValueError(f"Expected {self._channels} channels, got {data.shape[1]}.")
        filtered = np.empty(data.shape)
        for ch in range(self._channels):
            x = data[:, ch]
            for k, filter_stage in enumerate(self._filters):
                x, self._zi[k, ch] = filter_stage.apply_filter(x, zi=self._zi[k, ch])
            filtered[:, ch] = x
        squares = np.concatenate([self._partial, np.square(filtered)])
        num_steps = len(squares) // self._step_samples
        complete = squares[:num_steps * self._step_samples].reshape(num_steps, self._step_samples, self._channels)
        self._partial = squares[num_steps * self._step_samples:]
        if num_steps:
            self._recent.extend(complete)
            self._step_energy = np.concatenate([self._step_energy, complete.sum(axis=1)])

    @property
    def momentary(self):
        """ Loudness in dB LUFS over the last block_size seconds (400 ms by default). """
        return self._window_loudness(self._block_steps)

    @property
    def short_term(self):
        """ Loudness in dB LUFS over the last 3 s. """
        return self._window_loudness(self._short_term_steps)

    @property
    def integrated(self):
        """ Gated loudness in dB LUFS of the signal pushed so far, -inf before any block passes the gates. """
        return gated_loudness(self._block_energies())[0]

    @property
    def relative_threshold(self):
        """ Relative gating threshold in dB LUFS, NaN before any block passes the absolute threshold. """
        return gated_loudness(self._block_energies())[1]

    def _window_loudness(self, steps):
        """ Loudness of the last `steps` steps of samples, ending at the last pushed sample.

        The window holds the incomplete step, the last steps - 1 complete
        steps and the end of the complete step before them.
        """
        num_partial = len(self._partial)
        total = self._partial.sum(axis=0) + self._step_energy[max(0, len(self._step_energy) - (steps - 1)):].sum(axis=0)
        if len(self._recent) >= steps:
            total = total + self._recent[-steps][num_partial:].sum(axis=0)
        return block_loudness((total / (steps * self._step_samples))[:, None])[0]

    def _block_energies(self):
        """ Mean square per channel of each complete block, shape (channels, blocks). """
        if len(self._step_energy) < self._block_steps:
            return np.zeros((self._channels, 0))
        num_blocks = len(self._step_energy) - self._block_steps + 1
        z = sum(self._step_energy[k:k + num_blocks] for k in range(self._block_steps))
        return z.T / (self._block_steps * self._step_samples)
