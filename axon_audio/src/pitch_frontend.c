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
static unsigned int lower_bin[PITCH_BANDS];
static float fraction[PITCH_BANDS];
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
	memset(samples, 0, sizeof(samples));
	memset(bands, 0, sizeof(bands));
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
	for (unsigned int index = 0; index < WINDOW_SAMPLES; index++) {
		fft_input[index] = samples[(write_at + index) % WINDOW_SAMPLES] * hann[index];
	}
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

int pitch_frontend_window(uint32_t center_frame, float output[PITCH_ROWS][PITCH_BANDS])
{
	if (center_frame < 24 || center_frame > UINT32_MAX - 48) {
		return -EINVAL;
	}
	uint32_t first = center_frame - 24;
	uint32_t end = center_frame + 48;

	if (end > frames) {
		return -EAGAIN;
	}
	if (frames - first > PITCH_HISTORY) {
		return -ENODATA;
	}
	for (unsigned int row = 0; row < PITCH_ROWS; row++) {
		for (unsigned int band = 0; band < PITCH_BANDS; band++) {
			float sum = 0.0f;

			for (unsigned int part = 0; part < 3; part++) {
				sum += bands[(first + row * 3 + part) % PITCH_HISTORY][band];
			}
			output[row][band] = sum / 3.0f;
		}
	}
	return 0;
}

void pitch_frontend_quantize(const float input[PITCH_ROWS][PITCH_BANDS], float scale,
			     int zero, int8_t output[PITCH_ROWS][PITCH_BANDS])
{
	float peak = -INFINITY;
	float mean = 0.0f;

	for (unsigned int row = 0; row < PITCH_ROWS; row++) {
		for (unsigned int band = 0; band < PITCH_BANDS; band++) {
			peak = fmaxf(peak, input[row][band]);
		}
	}
	for (unsigned int row = 0; row < PITCH_ROWS; row++) {
		for (unsigned int band = 0; band < PITCH_BANDS; band++) {
			mean += fmaxf(input[row][band], peak - 80.0f);
		}
	}
	mean /= PITCH_ROWS * PITCH_BANDS;
	for (unsigned int row = 0; row < PITCH_ROWS; row++) {
		for (unsigned int band = 0; band < PITCH_BANDS; band++) {
			float normalized = (fmaxf(input[row][band], peak - 80.0f) - mean) / 20.0f;
			int value = (int)nearbyintf(normalized / scale + zero);

			output[row][band] = (int8_t)(value < -128 ? -128 : value > 127 ? 127 : value);
		}
	}
}