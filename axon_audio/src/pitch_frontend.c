#include "pitch_frontend.h"

#include <arm_math.h>
#include <errno.h>
#include <math.h>
#include <string.h>

#define WINDOW_SAMPLES 512
#define FFT_SAMPLES 2048

static arm_rfft_fast_instance_f32 fft;
static float samples[WINDOW_SAMPLES];
static float hann[WINDOW_SAMPLES];
static float fft_input[FFT_SAMPLES];
static float fft_output[FFT_SAMPLES];
static float power[FFT_SAMPLES / 2 + 1];
static float bands[PITCH_HISTORY][PITCH_BANDS];
static float energy[PITCH_HISTORY];
static unsigned int lower_bin[PITCH_BANDS];
static float fraction[PITCH_BANDS];
#define HSUM_MIDI_LO 40
#define HSUM_MIDI_HI 76
#define HSUM_NOTES   (HSUM_MIDI_HI - HSUM_MIDI_LO + 1)
#define HSUM_HARMS   5
static int8_t hsum_bins[HSUM_NOTES][HSUM_HARMS];
static unsigned int write_at;
static unsigned int hop_samples;
static uint32_t frames;

int pitch_frontend_init(void)
{
	if (arm_rfft_fast_init_f32(&fft, FFT_SAMPLES) != ARM_MATH_SUCCESS) {
		return -EINVAL;
	}
	for (unsigned int sample = 0; sample < WINDOW_SAMPLES; sample++) {
		hann[sample] = 0.5f * (1.0f - cosf(2.0f * PI * sample / (WINDOW_SAMPLES - 1)));
	}
	for (unsigned int band = 0; band < PITCH_BANDS; band++) {
		float position = 55.0f * powf(7000.0f / 55.0f, (float)band / (PITCH_BANDS - 1)) *
				 FFT_SAMPLES / 16000.0f;

		lower_bin[band] = (unsigned int)position;
		fraction[band] = position - lower_bin[band];
	}
	/* Precompute log-band indices for MIDI 40..76 harmonics 1..5 (used by 40 ms Pass 0). */
	float log_span = logf(7000.0f / 55.0f);

	for (unsigned int m = 0; m < HSUM_NOTES; m++) {
		float f0 = 440.0f * powf(2.0f, ((float)(HSUM_MIDI_LO + (int)m) - 69.0f) / 12.0f);

		for (unsigned int h = 0; h < HSUM_HARMS; h++) {
			float fh = f0 * (float)(h + 1);

			if (fh < 55.0f || fh >= 7000.0f) {
				hsum_bins[m][h] = -1;
			} else {
				int b = (int)nearbyintf((PITCH_BANDS - 1) * logf(fh / 55.0f) / log_span);

				hsum_bins[m][h] = (int8_t)(b < 0 ? 0 : b >= PITCH_BANDS ? PITCH_BANDS - 1 : b);
			}
		}
	}
	memset(samples, 0, sizeof(samples));
	memset(bands, 0, sizeof(bands));
	memset(energy, 0, sizeof(energy));
	write_at = 0;
	hop_samples = 0;
	frames = 0;
	return 0;
}

bool pitch_frontend_push(int16_t sample)
{
	samples[write_at] = (float)sample / 32768.0f;
	write_at = (write_at + 1) % WINDOW_SAMPLES;
	if (++hop_samples != PITCH_HOP) {
		return false;
	}
	hop_samples = 0;
	float sum_sq = 0.0f;

	for (unsigned int index = 0; index < WINDOW_SAMPLES; index++) {
		float s = samples[(write_at + index) % WINDOW_SAMPLES];

		sum_sq += s * s;
		fft_input[index] = s * hann[index];
	}
	float rms = sqrtf(sum_sq / (float)WINDOW_SAMPLES);

	energy[frames % PITCH_HISTORY] =
		fminf(1.0f, fmaxf(0.0f, (20.0f * log10f(rms + 1e-12f) + 100.0f) / 100.0f));
	memset(fft_input + WINDOW_SAMPLES, 0, (FFT_SAMPLES - WINDOW_SAMPLES) * sizeof(float));
	arm_rfft_fast_f32(&fft, fft_input, fft_output, 0);
	power[0] = fft_output[0] * fft_output[0] / (WINDOW_SAMPLES * WINDOW_SAMPLES);
	power[FFT_SAMPLES / 2] = fft_output[1] * fft_output[1] /
			       (WINDOW_SAMPLES * WINDOW_SAMPLES);
	for (unsigned int bin = 1; bin < FFT_SAMPLES / 2; bin++) {
		float real = fft_output[2 * bin];
		float imaginary = fft_output[2 * bin + 1];

		power[bin] = (real * real + imaginary * imaginary) / (WINDOW_SAMPLES * WINDOW_SAMPLES);
	}
	float *output = bands[frames % PITCH_HISTORY];

	for (unsigned int band = 0; band < PITCH_BANDS; band++) {
		unsigned int bin = lower_bin[band];
		float value = power[bin] * (1.0f - fraction[band]) + power[bin + 1] * fraction[band];

		output[band] = 10.0f * log10f(value + 1e-20f);
	}
	frames++;
	return true;
}

uint32_t pitch_frontend_frames(void)
{
	return frames;
}

const float *pitch_frontend_latest(void)
{
	return frames ? bands[(frames - 1) % PITCH_HISTORY] : NULL;
}

int pitch_frontend_window_causal(uint32_t center_frame, unsigned int rows,
				 float output[PITCH_ROWS][PITCH_BANDS])
{
	unsigned int group = (24 + PITCH_POST_FRAMES) / PITCH_ROWS;

	if (rows < 8 || rows > PITCH_ROWS || center_frame < 24) {
		return -EINVAL;
	}
	uint32_t post_needed = (rows - 8) * group;

	if (center_frame > UINT32_MAX - post_needed) {
		return -EINVAL;
	}
	uint32_t first = center_frame - 24;
	uint32_t end = center_frame + post_needed;

	if (end > frames) {
		return -EAGAIN;
	}
	if (frames - first > PITCH_HISTORY) {
		return -ENODATA;
	}
	for (unsigned int row = 0; row < rows; row++) {
		for (unsigned int band = 0; band < PITCH_BANDS; band++) {
			float sum = 0.0f;

			for (unsigned int part = 0; part < group; part++) {
				sum += bands[(first + row * group + part) % PITCH_HISTORY][band];
			}
			output[row][band] = sum / (float)group;
		}
	}
	return 0;
}

int pitch_frontend_window(uint32_t center_frame, float output[PITCH_ROWS][PITCH_BANDS])
{
	return pitch_frontend_window_causal(center_frame, PITCH_ROWS, output);
}

void pitch_frontend_quantize_causal(const float input[PITCH_ROWS][PITCH_BANDS], unsigned int rows,
				    float scale, int zero, int8_t output[PITCH_ROWS][PITCH_BANDS])
{
	float peak = -INFINITY;
	float mean = 0.0f;

	for (unsigned int row = 0; row < rows; row++) {
		for (unsigned int band = 0; band < PITCH_BANDS; band++) {
			peak = fmaxf(peak, input[row][band]);
		}
	}
	for (unsigned int row = 0; row < rows; row++) {
		for (unsigned int band = 0; band < PITCH_BANDS; band++) {
			mean += fmaxf(input[row][band], peak - 80.0f);
		}
	}
	mean /= (float)(rows * PITCH_BANDS);
	for (unsigned int row = 0; row < rows; row++) {
		for (unsigned int band = 0; band < PITCH_BANDS; band++) {
			float normalized = (fmaxf(input[row][band], peak - 80.0f) - mean) / 20.0f;
			int value = (int)nearbyintf(normalized / scale + zero);

			output[row][band] = (int8_t)(value < -128 ? -128 : value > 127 ? 127 : value);
		}
	}
	if (rows < PITCH_ROWS) {
		int mval = (int)nearbyintf(-4.0f / scale + zero);
		int8_t mask_q = (int8_t)(mval < -128 ? -128 : mval > 127 ? 127 : mval);

		memset(&output[rows][0], (uint8_t)mask_q, (PITCH_ROWS - rows) * PITCH_BANDS);
	}
}

void pitch_frontend_quantize(const float input[PITCH_ROWS][PITCH_BANDS], float scale,
			     int zero, int8_t output[PITCH_ROWS][PITCH_BANDS])
{
	pitch_frontend_quantize_causal(input, PITCH_ROWS, scale, zero, output);
}

static inline float onset_level(uint32_t frame_idx, unsigned int col)
{
	uint32_t slot = frame_idx % PITCH_HISTORY;

	if (col < PITCH_BANDS) {
		return fminf(1.0f, fmaxf(0.0f, (bands[slot][col] + 100.0f) / 100.0f));
	}
	return energy[slot];
}

static inline int8_t quantize_i8(float v, float scale, int zero)
{
	int q = (int)nearbyintf(v / scale + (float)zero);

	return (int8_t)(q < -128 ? -128 : q > 127 ? 127 : q);
}

int pitch_frontend_onset_input(uint32_t center_frame, float scale, int zero,
			       int8_t output[ONSET_CHANNELS][ONSET_ROWS][ONSET_COLS])
{
	/* Matches streaming_event_features(): 49 frames [center_frame - 25 .. center_frame + 23]. */
	if (center_frame < 25 || center_frame > UINT32_MAX - 24) {
		return -EINVAL;
	}
	uint32_t first = center_frame - 25;
	uint32_t end = center_frame + 24;

	if (end > frames) {
		return -EAGAIN;
	}
	if (frames - first > PITCH_HISTORY) {
		return -ENODATA;
	}

	float baseline[ONSET_COLS];

	for (unsigned int col = 0; col < ONSET_COLS; col++) {
		float sum = 0.0f;

		/* relative <= -0.012 s corresponds to frames i = 0..21 (22 frames). */
		for (unsigned int i = 0; i < 22; i++) {
			sum += onset_level(first + i, col);
		}
		baseline[col] = sum / 22.0f;
	}

	for (unsigned int row = 0; row < ONSET_ROWS; row++) {
		unsigned int i0 = 2U * row;
		unsigned int i1 = (i0 + 1U < 49U) ? (i0 + 1U) : 48U;
		float m0 = (i0 >= 24U) ? 1.0f : 0.0f;
		float m1 = (i1 >= 24U) ? 1.0f : 0.0f;
		int8_t mq = quantize_i8(0.5f * (m0 + m1), scale, zero);

		for (unsigned int col = 0; col < ONSET_COLS; col++) {
			float l0 = onset_level(first + i0, col);
			float l1 = onset_level(first + i1, col);
			float d0 = fminf(1.0f, fmaxf(0.0f, 0.5f + (l0 - baseline[col])));
			float d1 = fminf(1.0f, fmaxf(0.0f, 0.5f + (l1 - baseline[col])));

			output[0][row][col] = quantize_i8(0.5f * (l0 + l1), scale, zero);
			output[1][row][col] = quantize_i8(0.5f * (d0 + d1), scale, zero);
			output[2][row][col] = mq;
		}
	}
	return 0;
}

int pitch_frontend_hsum(uint32_t center_frame, int *best_pc, float *ratio)
{
	/* Frame center+10 is a 32 ms Hann window covering [+8 ms, +40 ms] after onset. */
	if (center_frame < 6 || center_frame + 10 >= frames) {
		return -EAGAIN;
	}
	if (frames - (center_frame - 6) > PITCH_HISTORY) {
		return -ENODATA;
	}
	const float *post = bands[(center_frame + 10) % PITCH_HISTORY];
	const float *pre = bands[(center_frame - 4) % PITCH_HISTORY];
	float mag[PITCH_BANDS];
	float peak_db = -120.0f;

	for (unsigned int b = 0; b < PITCH_BANDS; b++) {
		if (post[b] > peak_db) {
			peak_db = post[b];
		}
		float p_post = powf(10.0f, post[b] / 20.0f);
		float p_pre = powf(10.0f, pre[b] / 20.0f);
		float d = p_post - 0.9f * p_pre;

		mag[b] = d > 0.0f ? d : 0.0f;
	}
	if (peak_db < -50.0f) {
		*best_pc = -1;
		*ratio = 0.0f;
		return 0;
	}
	float scores[HSUM_NOTES];
	int best_idx = 0;
	float best_score = -1.0f;
	static const float hweights[HSUM_HARMS] = {1.0f, 0.85f, 0.7225f, 0.614125f, 0.522006f};

	for (unsigned int m = 0; m < HSUM_NOTES; m++) {
		float s = 0.0f;

		for (unsigned int h = 0; h < HSUM_HARMS; h++) {
			int b = hsum_bins[m][h];

			if (b < 0) {
				break;
			}
			float v = mag[b];

			if (b > 0 && mag[b - 1] > v) {
				v = mag[b - 1];
			}
			if (b + 1 < PITCH_BANDS && mag[b + 1] > v) {
				v = mag[b + 1];
			}
			s += v * hweights[h];
		}
		scores[m] = s;
		if (s > best_score) {
			best_score = s;
			best_idx = (int)m;
		}
	}
	/* Median of non-octave, non-fifth candidate scores for prominence gating. */
	float others[HSUM_NOTES];
	unsigned int n_other = 0;
	int best_midi = HSUM_MIDI_LO + best_idx;

	for (unsigned int m = 0; m < HSUM_NOTES; m++) {
		int diff = ((HSUM_MIDI_LO + (int)m) - best_midi) % 12;

		if (diff < 0) {
			diff += 12;
		}
		if (diff != 0 && diff != 7) {
			others[n_other++] = scores[m];
		}
	}
	for (unsigned int i = 1; i < n_other; i++) {
		float v = others[i];
		unsigned int j = i;

		while (j && others[j - 1] > v) {
			others[j] = others[j - 1];
			j--;
		}
		others[j] = v;
	}
	float med = n_other ? others[n_other / 2] : 0.0f;

	*best_pc = best_midi % 12;
	*ratio = best_score / (med + 1e-9f);
	return 0;
}