#include <axon/nrf_axon_platform.h>
#include <drivers/axon/nrf_axon_nn_infer.h>
#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
#include <zephyr/sys/atomic.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "i2s_audio.h"
#include "pitch_frontend.h"
#include "generated/nrf_axon_model_guitar_pitch_cnn_.h"
#include "generated/nrf_axon_model_guitar_pitch_cnn_test_vectors_.h"
#include "generated/pitch_frontend_vectors.h"

LOG_MODULE_REGISTER(event_pitch, LOG_LEVEL_INF);

#define AUDIO_BLOCK_SAMPLES 160
#define PROPOSAL_CAPACITY 32
#define FLUX_HISTORY 50

struct audio_block {
	int16_t samples[AUDIO_BLOCK_SAMPLES];
};

struct proposal {
	uint32_t center_frame;
	uint32_t proposed_frame;
};

K_MSGQ_DEFINE(audio_queue, sizeof(struct audio_block), 32, 4);
K_THREAD_STACK_DEFINE(capture_stack, 2048);
static struct k_thread capture_thread;
static atomic_t capture_error;
static float window_levels[PITCH_ROWS][PITCH_BANDS];
static int8_t model_input[PITCH_ROWS][PITCH_BANDS];
static struct proposal pending[PROPOSAL_CAPACITY];
static unsigned int pending_count;
static uint32_t last_proposal;
static uint32_t last_accepted_onset;
static bool accepted_any;
static uint32_t event_sequence;
static float previous_bands[PITCH_BANDS];
static float flux_history[FLUX_HISTORY];
static unsigned int flux_count;
static float previous_score;
static float before_previous_score;
static bool previous_audible;
static const char *const note_names[] = {
	"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
};

static int frontend_self_test(void)
{
	for (unsigned int test = 0; test < ARRAY_SIZE(pitch_test_pcm); test++) {
		int err = pitch_frontend_init();

		if (err) {
			return err;
		}
		for (unsigned int sample = 0; sample < PITCH_TEST_SAMPLE_COUNT; sample++) {
			pitch_frontend_push(pitch_test_pcm[test][sample]);
		}
		err = pitch_frontend_window(PITCH_TEST_CENTER_FRAME, window_levels);
		if (err) {
			return err;
		}
		pitch_frontend_quantize(window_levels, PITCH_INPUT_SCALE, PITCH_INPUT_ZERO, model_input);
		unsigned int maximum = 0;
		unsigned int changed = 0;

		for (unsigned int index = 0; index < sizeof(model_input); index++) {
			int difference = abs(((int8_t *)model_input)[index] - pitch_test_expected[test][index]);

			maximum = MAX(maximum, difference);
			changed += difference != 0;
		}
		LOG_INF("frontend vector=%u max_int8_diff=%u changed=%u/2304", test, maximum, changed);
		if (maximum > 1 || changed > 32) {
			return -EILSEQ;
		}
	}
	return pitch_frontend_init();
}

static int model_self_test(void)
{
	int result = nrf_axon_nn_model_validate(&model_guitar_pitch_cnn);

	if (result != NRF_AXON_RESULT_SUCCESS) {
		return -EIO;
	}
	for (unsigned int vector = 0; vector < ARRAY_SIZE(guitar_pitch_cnn_input_test_vectors); vector++) {
		int32_t output[12];

		result = nrf_axon_nn_model_infer_sync(&model_guitar_pitch_cnn,
			(const int8_t *)guitar_pitch_cnn_input_test_vectors[vector], (int8_t *)output);
		if (result != NRF_AXON_RESULT_SUCCESS ||
		    memcmp(output, guitar_pitch_cnn_expected_output_vectors[vector], sizeof(output))) {
			LOG_ERR("Model self-test failed vector=%u result=%d", vector, result);
			return -EILSEQ;
		}
	}
	LOG_INF("model self-test: %u vectors bit-exact", ARRAY_SIZE(guitar_pitch_cnn_input_test_vectors));
	return 0;
}

static void capture(void *unused1, void *unused2, void *unused3)
{
	ARG_UNUSED(unused1);
	ARG_UNUSED(unused2);
	ARG_UNUSED(unused3);

	for (;;) {
		void *buffer;
		size_t bytes;
		struct audio_block block;
		int err = i2s_audio_read(&buffer, &bytes, 1000);

		if (err) {
			atomic_set(&capture_error, err);
			return;
		}
		if (bytes != sizeof(block.samples)) {
			free_i2s_audio_buffer(buffer);
			atomic_set(&capture_error, -EMSGSIZE);
			return;
		}
		memcpy(block.samples, buffer, bytes);
		free_i2s_audio_buffer(buffer);
		err = k_msgq_put(&audio_queue, &block, K_NO_WAIT);
		if (err) {
			atomic_set(&capture_error, -ENOBUFS);
			return;
		}
	}
}

static float median(float values[], unsigned int count)
{
	for (unsigned int index = 1; index < count; index++) {
		float value = values[index];
		unsigned int position = index;

		while (position > 0 && values[position - 1] > value) {
			values[position] = values[position - 1];
			position--;
		}
		values[position] = value;
	}
	return count % 2 ? values[count / 2] : (values[count / 2 - 1] + values[count / 2]) * 0.5f;
}

static int propose(uint32_t frame)
{
	const float *bands = pitch_frontend_latest();
	float flux = 0.0f;
	float peak = -200.0f;
	float scratch[FLUX_HISTORY];

	for (unsigned int band = 0; band < PITCH_BANDS; band++) {
		float level = fminf(1.0f, fmaxf(0.0f, (bands[band] + 100.0f) / 100.0f));

		flux += fmaxf(0.0f, level - previous_bands[band]);
		previous_bands[band] = level;
		peak = fmaxf(peak, bands[band]);
	}
	flux /= PITCH_BANDS;
	unsigned int count = MIN(flux_count, FLUX_HISTORY);
	float score = 0.0f;

	if (count) {
		memcpy(scratch, flux_history, count * sizeof(float));
		float baseline = median(scratch, count);

		for (unsigned int index = 0; index < count; index++) {
			scratch[index] = fabsf(flux_history[index] - baseline);
		}
		score = (flux - baseline) / fmaxf(1.4826f * median(scratch, count), 0.002f);
	}
	flux_history[flux_count++ % FLUX_HISTORY] = frame == 1 ? 0.0f : flux;
	if (frame >= 28 && previous_score >= CONFIG_GUITAR_ONSET_THRESHOLD_TENTHS / 10.0f &&
	    previous_score > before_previous_score && previous_score >= score && previous_audible &&
	    frame - last_proposal >= 4) {
		uint32_t onset = frame - 4;

		last_proposal = frame;
		if (accepted_any && (onset - last_accepted_onset) * 4 <= CONFIG_GUITAR_ONSET_MERGE_MS) {
			LOG_INF("proposal onset_ms=%u proposed_ms=%u merged_into_ms=%u", onset * 4,
				frame * 4, last_accepted_onset * 4);
		} else {
			if (pending_count == PROPOSAL_CAPACITY) {
				return -ENOBUFS;
			}
			pending[pending_count++] = (struct proposal){onset, frame};
			last_accepted_onset = onset;
			accepted_any = true;
			LOG_INF("proposal onset_ms=%u proposed_ms=%u source=dsp_only", onset * 4, frame * 4);
		}
	}
	before_previous_score = previous_score;
	previous_score = score;
	previous_audible = peak > -70.0f;
	return 0;
}

static int classify(uint32_t frame, int64_t started_ms)
{
	while (pending_count && frame >= pending[0].center_frame + 48) {
		struct proposal event = pending[0];
		int err = pitch_frontend_window(event.center_frame, window_levels);

		if (err) {
			return err;
		}
		pitch_frontend_quantize(window_levels, PITCH_INPUT_SCALE, PITCH_INPUT_ZERO, model_input);
		int32_t logits[12];
		uint32_t start = k_cycle_get_32();

		err = nrf_axon_nn_model_infer_sync(&model_guitar_pitch_cnn,
			(const int8_t *)model_input, (int8_t *)logits);
		uint32_t elapsed_us = k_cyc_to_us_floor32(k_cycle_get_32() - start);

		if (err != NRF_AXON_RESULT_SUCCESS) {
			return -EIO;
		}
		int32_t threshold = (int32_t)ceilf(ldexpf(PITCH_LOGIT_THRESHOLD,
					 model_guitar_pitch_cnn.output_dequant_round));
		char notes[48] = {0};
		size_t used = 0;
		uint32_t mask = 0;

		for (unsigned int note = 0; note < 12; note++) {
			if (logits[note] >= threshold) {
				mask |= BIT(note);
				used += snprintk(notes + used, sizeof(notes) - used, "%s%s",
						 used ? " " : "", note_names[note]);
			}
		}
		/* Sample positions are at 16 kHz since capture start. */
		printk("EVT %u %u %u %03x\n", event_sequence++, event.center_frame * PITCH_HOP,
		       frame * PITCH_HOP, mask);
		LOG_INF("pitch onset_ms=%u ready_ms=%u wall_ms=%lld infer_us=%u notes=[%s] gate=dsp_only",
			event.center_frame * 4, frame * 4, (long long)(k_uptime_get() - started_ms),
			elapsed_us, used ? notes : "none");
		pending_count--;
		memmove(pending, pending + 1, pending_count * sizeof(pending[0]));
	}
	return 0;
}

int main(void)
{
	int err = nrf_axon_platform_init();

	if (err != NRF_AXON_RESULT_SUCCESS) {
		LOG_ERR("Axon init failed: %d", err);
		return -EIO;
	}
	err = nrf_axon_nn_model_init_vars(&model_guitar_pitch_cnn);
	if (!err) {
		err = model_self_test();
	}
	if (!err) {
		err = frontend_self_test();
	}
	if (err) {
		LOG_ERR("Boot parity check failed: %d; live capture disabled", err);
		return err;
	}
	err = i2s_audio_init();
	if (err) {
		LOG_ERR("I2S init failed: %d", err);
		return err;
	}
	int64_t started_ms = k_uptime_get();

	k_thread_create(&capture_thread, capture_stack, K_THREAD_STACK_SIZEOF(capture_stack),
			capture, NULL, NULL, NULL, 4, 0, K_NO_WAIT);
	LOG_INF("Live event pitch: threshold=0.75 post_ms=192; DSP-only gate onset=%d/10 merge_ms=%d; EVT lines on",
		CONFIG_GUITAR_ONSET_THRESHOLD_TENTHS, CONFIG_GUITAR_ONSET_MERGE_MS);
	uint32_t max_frame_us = 0;
	uint32_t next_report = 250;
	uint64_t square_sum = 0;
	uint32_t peak = 0;
	uint32_t level_samples = 0;

	for (;;) {
		struct audio_block block;

		err = k_msgq_get(&audio_queue, &block, K_MSEC(1000));
		if (err || atomic_get(&capture_error)) {
			LOG_ERR("Audio discontinuity: read=%d capture=%ld; stopping", err,
				(long)atomic_get(&capture_error));
			return -EIO;
		}
		for (unsigned int sample = 0; sample < AUDIO_BLOCK_SAMPLES; sample++) {
			int32_t value = block.samples[sample];

			square_sum += (int64_t)value * value;
			peak = MAX(peak, abs(value));
			level_samples++;
			uint32_t start = k_cycle_get_32();

			if (!pitch_frontend_push(block.samples[sample])) {
				continue;
			}
			max_frame_us = MAX(max_frame_us, k_cyc_to_us_floor32(k_cycle_get_32() - start));
			uint32_t frame = pitch_frontend_frames();

			err = propose(frame);
			if (!err) {
				err = classify(frame, started_ms);
			}
			if (err) {
				LOG_ERR("Event processing failed: %d", err);
				return err;
			}
			if (frame >= next_report) {
				LOG_INF("audio sample_ms=%u wall_ms=%lld queue=%u max_fft_us=%u pending=%u",
					frame * 4, (long long)(k_uptime_get() - started_ms),
					k_msgq_num_used_get(&audio_queue), max_frame_us, pending_count);
				LOG_INF("input rms=%u peak=%u full_scale=32768",
					(uint32_t)sqrtf((float)square_sum / level_samples), peak);
				square_sum = 0;
				peak = 0;
				level_samples = 0;
				next_report += 250;
			}
		}
	}
}