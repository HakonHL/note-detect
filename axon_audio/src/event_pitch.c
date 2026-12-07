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
#ifdef CONFIG_GUITAR_USB_MIDI
#include "usb_midi.h"
#endif
#ifdef CONFIG_GUITAR_USB_AUDIO
#include "usb_audio.h"
#endif
#include "generated/nrf_axon_model_guitar_pitch_cnn_.h"
#include "generated/nrf_axon_model_guitar_pitch_cnn_test_vectors_.h"
#include "generated/pitch_frontend_vectors.h"
#ifdef CONFIG_GUITAR_ONSET_CNN
#include "generated/nrf_axon_model_guitar_onset_cnn_.h"
#include "generated/nrf_axon_model_guitar_onset_cnn_test_vectors_.h"
#endif

LOG_MODULE_REGISTER(event_pitch, LOG_LEVEL_INF);

#define AUDIO_BLOCK_SAMPLES 160
#define PROPOSAL_CAPACITY 32
#define FLUX_HISTORY 50
#define RISE_HOP 32
#define RISE_RING 64

struct audio_block {
	int16_t samples[AUDIO_BLOCK_SAMPLES];
};

struct proposal {
	uint32_t center_frame;
	uint32_t proposed_frame;
	uint8_t step;
	uint32_t emitted_mask;
	bool bass_emitted;
};

#ifdef CONFIG_GUITAR_ONSET_CNN
enum onset_route {
	ROUTE_FLUX3 = 0,
	ROUTE_RISE10 = 1,
	ROUTE_HIGH10 = 2,
};

struct candidate {
	uint32_t center_frame;
	uint32_t rise_reached;
	uint8_t route;
};

struct rise_state {
	float level[RISE_RING];
	float slope[RISE_RING];
	float win_sq[5];
	float pow2[RISE_RING];
	float peak;
	uint32_t last_peak;
};
#endif

K_MSGQ_DEFINE(audio_queue, sizeof(struct audio_block), 64, 4);
K_THREAD_STACK_DEFINE(capture_stack, 2048);
static struct k_thread capture_thread;
static atomic_t capture_error;
static atomic_t dropped_blocks;
static float window_levels[PITCH_ROWS][PITCH_BANDS];
static int8_t model_input[PITCH_ROWS][PITCH_BANDS];
#ifdef CONFIG_GUITAR_ONSET_CNN
static int8_t onset_input[ONSET_CHANNELS][ONSET_ROWS][ONSET_COLS];
static struct candidate candidates[PROPOSAL_CAPACITY];
static unsigned int candidate_count;
static struct rise_state full_rise;
static struct rise_state high_rise;
static float hp_z[2][2];
static float full_hop_sq;
static float high_hop_sq;
static unsigned int rise_hop_pos;
static uint32_t rise_frames;
#endif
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
static float peak_history[8];
static unsigned int peak_count;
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
#ifdef CONFIG_GUITAR_ONSET_CNN
	result = nrf_axon_nn_model_validate(&model_guitar_onset_cnn);
	if (result != NRF_AXON_RESULT_SUCCESS) {
		return -EIO;
	}
	for (unsigned int vector = 0; vector < ARRAY_SIZE(guitar_onset_cnn_input_test_vectors); vector++) {
		int32_t output = 0;

		result = nrf_axon_nn_model_infer_sync(&model_guitar_onset_cnn,
			(const int8_t *)guitar_onset_cnn_input_test_vectors[vector], (int8_t *)&output);
		if (result != NRF_AXON_RESULT_SUCCESS ||
		    memcmp(&output, guitar_onset_cnn_expected_output_vectors[vector], sizeof(output))) {
			LOG_ERR("Onset model self-test failed vector=%u result=%d got=%d",
				vector, result, output);
			return -EILSEQ;
		}
	}
	LOG_INF("onset model self-test: %u vectors bit-exact",
		ARRAY_SIZE(guitar_onset_cnn_input_test_vectors));
#endif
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
#ifdef CONFIG_GUITAR_USB_AUDIO
		usb_audio_push(block.samples, AUDIO_BLOCK_SAMPLES);
#endif
		err = k_msgq_put(&audio_queue, &block, K_NO_WAIT);
		if (err) {
			/* Never halt on transient NPU load: drop oldest block and keep streaming. */
			struct audio_block discard;

			(void)k_msgq_get(&audio_queue, &discard, K_NO_WAIT);
			(void)k_msgq_put(&audio_queue, &block, K_NO_WAIT);
			atomic_inc(&dropped_blocks);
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

#ifdef CONFIG_GUITAR_ONSET_CNN
static const char *route_name(uint8_t route)
{
	switch (route) {
	case ROUTE_FLUX3:
		return "flux3";
	case ROUTE_RISE10:
		return "rise10";
	case ROUTE_HIGH10:
		return "high10";
	default:
		return "?";
	}
}

static void add_candidate(uint32_t center_frame, uint32_t rise_reached, uint8_t route)
{
	if (center_frame < 25) {
		return;
	}
	for (unsigned int i = 0; i < candidate_count; i++) {
		uint32_t diff = center_frame >= candidates[i].center_frame
					? center_frame - candidates[i].center_frame
					: candidates[i].center_frame - center_frame;

		if (diff <= 2U) {
			if (route == ROUTE_RISE10 && candidates[i].route != ROUTE_RISE10) {
				candidates[i].center_frame = center_frame;
				candidates[i].rise_reached = rise_reached;
				candidates[i].route = route;
			}
			return;
		}
	}
	if (candidate_count == PROPOSAL_CAPACITY) {
		memmove(&candidates[0], &candidates[1],
			(PROPOSAL_CAPACITY - 1) * sizeof(candidates[0]));
		candidate_count--;
	}
	candidates[candidate_count++] = (struct candidate){center_frame, rise_reached, route};
}

static void rise_init(void)
{
	memset(&full_rise, 0, sizeof(full_rise));
	memset(&high_rise, 0, sizeof(high_rise));
	memset(hp_z, 0, sizeof(hp_z));
	for (unsigned int i = 0; i < RISE_RING; i++) {
		full_rise.level[i] = -140.0f;
		high_rise.level[i] = -140.0f;
	}
	full_rise.peak = -140.0f;
	high_rise.peak = -140.0f;
	full_hop_sq = 0.0f;
	high_hop_sq = 0.0f;
	rise_hop_pos = 0;
	rise_frames = 0;
}

static void check_rise_route(struct rise_state *st, uint32_t cur, float min_rise, float slow_rise,
			     float floor_db, float abs_floor, uint8_t route)
{
	/* Lookahead = 15 frames (30 ms), valley back = 15 frames (30 ms), span = 5 frames (10 ms). */
	if (cur < 40U) {
		return;
	}
	uint32_t idx = cur - 15U;
	float s_idx = st->slope[idx % RISE_RING];
	float s_prev = st->slope[(idx - 1U) % RISE_RING];
	float s_next = st->slope[(idx + 1U) % RISE_RING];

	if (s_idx < 3.0f || s_idx < s_prev || s_idx <= s_next || idx - st->last_peak < 5U) {
		return;
	}
	st->last_peak = idx;

	uint32_t valley_idx = idx - 20U;
	float valley = st->level[valley_idx % RISE_RING];

	for (uint32_t j = idx - 19U; j <= idx; j++) {
		float v = st->level[j % RISE_RING];

		if (v < valley) {
			valley = v;
			valley_idx = j;
		}
	}
	float top = st->level[idx % RISE_RING];

	for (uint32_t j = idx + 1U; j <= idx + 5U; j++) {
		top = fmaxf(top, st->level[j % RISE_RING]);
	}
	float rise = top - valley;
	float held_buf[11];

	for (unsigned int k = 0; k < 11U; k++) {
		held_buf[k] = st->level[(idx + 5U + k) % RISE_RING];
	}
	float sustained = median(held_buf, 11U) - valley;
	float req_rise = (s_idx >= 6.0f) ? min_rise : slow_rise;

	if (top < fmaxf(abs_floor, st->peak + floor_db) || rise < req_rise ||
	    sustained < min_rise) {
		return;
	}
	uint32_t reached = valley_idx;
	float target = valley + 0.2f * rise;

	for (uint32_t j = valley_idx; j <= idx + 5U; j++) {
		if (st->level[j % RISE_RING] >= target) {
			reached = j;
			break;
		}
	}
	/* onset_sample = reached * 32 - 80; convert to 4 ms frame (64 samples/frame). */
	int32_t onset_sample = (int32_t)(reached * RISE_HOP) - 80;

	if (onset_sample < 0) {
		return;
	}
	uint32_t center_frame = (uint32_t)((onset_sample + 32) / PITCH_HOP);

	add_candidate(center_frame, reached, route);
}

static void rise_push_sample(int16_t sample)
{
	/* Exact 4th-order 3000 Hz Butterworth high-pass SOS at 16 kHz (Direct Form II Transposed). */
	static const float sos[2][5] = {
		{0.1905044108f, -0.3810088217f, 0.1905044108f, -0.4129187045f, 0.0790085736f},
		{1.0000000000f, -2.0000000000f, 1.0000000000f, -0.5654500739f, 0.4775922501f},
	};
	float x = (float)sample / 32768.0f;
	float y = x;

	for (unsigned int s = 0; s < 2U; s++) {
		float out = sos[s][0] * y + hp_z[s][0];

		hp_z[s][0] = sos[s][1] * y - sos[s][3] * out + hp_z[s][1];
		hp_z[s][1] = sos[s][2] * y - sos[s][4] * out;
		y = out;
	}
	full_hop_sq += x * x;
	high_hop_sq += y * y;
	if (++rise_hop_pos < RISE_HOP) {
		return;
	}
	rise_hop_pos = 0;
	rise_frames++;
	uint32_t cur = rise_frames;
	unsigned int wslot = cur % 5U;
	unsigned int rslot = cur % RISE_RING;

	full_rise.win_sq[wslot] = full_hop_sq;
	high_rise.win_sq[wslot] = high_hop_sq;
	full_rise.pow2[rslot] = full_hop_sq / (float)RISE_HOP;
	high_rise.pow2[rslot] = high_hop_sq / (float)RISE_HOP;
	full_hop_sq = 0.0f;
	high_hop_sq = 0.0f;

	float fsum = 0.0f;
	float hsum = 0.0f;

	for (unsigned int k = 0; k < 5U; k++) {
		fsum += full_rise.win_sq[k];
		hsum += high_rise.win_sq[k];
	}
	float flvl = 10.0f * log10f(fmaxf(fsum / 160.0f, 1e-14f));
	float hlvl = 10.0f * log10f(fmaxf(hsum / 160.0f, 1e-14f));

	full_rise.level[rslot] = flvl;
	high_rise.level[rslot] = hlvl;
	full_rise.peak = fmaxf(flvl, full_rise.peak - 0.02f);
	high_rise.peak = fmaxf(hlvl, high_rise.peak - 0.02f);
	full_rise.slope[rslot] = (cur >= 5U) ? (flvl - full_rise.level[(cur - 5U) % RISE_RING]) : 0.0f;
	high_rise.slope[rslot] = (cur >= 5U) ? (hlvl - high_rise.level[(cur - 5U) % RISE_RING]) : 0.0f;

	check_rise_route(&full_rise, cur, 6.0f, 9.0f, -30.0f, -50.0f, ROUTE_RISE10);
	check_rise_route(&high_rise, cur, 9.0f, 9.0f, -13.0f, -75.0f, ROUTE_HIGH10);
}

static bool high_is_bright(uint32_t center_frame)
{
	/* bright(): 30 ms mean power of high vs full over [onset + 20 ms, onset + 50 ms] = 15 hops. */
	uint32_t start_r = center_frame * 2U + 10U;
	uint32_t end_r = start_r + 15U;

	if (end_r > rise_frames || rise_frames - start_r >= RISE_RING) {
		return false;
	}
	float fsum = 0.0f;
	float hsum = 0.0f;

	for (uint32_t r = start_r; r < end_r; r++) {
		fsum += full_rise.pow2[r % RISE_RING];
		hsum += high_rise.pow2[r % RISE_RING];
	}
	float diff_db = 10.0f * log10f(fmaxf(hsum / 15.0f, 1e-14f)) -
			10.0f * log10f(fmaxf(fsum / 15.0f, 1e-14f));

	return diff_db >= -22.0f;
}

static int gate_candidates(uint32_t frame)
{
	int32_t onset_thr = (int32_t)ceilf(ldexpf(ONSET_LOGIT_THRESHOLD,
						  model_guitar_onset_cnn.output_dequant_round));
	unsigned int idx = 0;

	while (idx < candidate_count) {
		struct candidate *c = &candidates[idx];

		if (frame < c->center_frame + 24U) {
			idx++;
			continue;
		}
		bool accept = false;

		if (c->route == ROUTE_HIGH10 && !high_is_bright(c->center_frame)) {
			goto drop;
		}
		if (accepted_any && c->center_frame >= last_accepted_onset &&
		    (c->center_frame - last_accepted_onset) * 4U <= CONFIG_GUITAR_ONSET_MERGE_MS) {
			goto drop;
		}
		if (k_msgq_num_used_get(&audio_queue) > 20) {
			goto drop;
		}
		int err = pitch_frontend_onset_input(c->center_frame, ONSET_INPUT_SCALE,
						     ONSET_INPUT_ZERO, onset_input);

		if (err == -ENODATA || err == -EINVAL) {
			goto drop;
		}
		if (err) {
			return err;
		}
		int32_t logit = 0;
		uint32_t start = k_cycle_get_32();

		err = nrf_axon_nn_model_infer_sync(&model_guitar_onset_cnn,
			(const int8_t *)onset_input, (int8_t *)&logit);
		uint32_t elapsed_us = k_cyc_to_us_floor32(k_cycle_get_32() - start);

		if (err != NRF_AXON_RESULT_SUCCESS) {
			return -EIO;
		}
		if (logit >= onset_thr) {
			accept = true;
			last_accepted_onset = c->center_frame;
			accepted_any = true;
			if (pending_count == PROPOSAL_CAPACITY) {
				memmove(&pending[0], &pending[1],
					(PROPOSAL_CAPACITY - 1) * sizeof(pending[0]));
				pending_count--;
			}
			pending[pending_count++] =
				(struct proposal){c->center_frame, frame, 0, 0, false};
			LOG_INF("onset_gate ACCEPT route=%s onset_ms=%u logit=%.2f infer_us=%u",
				route_name(c->route), c->center_frame * 4,
				(double)ldexpf((float)logit,
					       -model_guitar_onset_cnn.output_dequant_round),
				elapsed_us);
		}
drop:
		ARG_UNUSED(accept);
		candidate_count--;
		memmove(&candidates[idx], &candidates[idx + 1],
			(candidate_count - idx) * sizeof(candidates[0]));
	}
	return 0;
}
#endif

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
	bool flux_hit = frame >= 28 && previous_score >= CONFIG_GUITAR_ONSET_THRESHOLD_TENTHS / 10.0f &&
			previous_score > before_previous_score && previous_score >= score && previous_audible;
#ifdef CONFIG_GUITAR_ONSET_CNN
	if (flux_hit && frame - last_proposal >= 4) {
		uint32_t onset = frame - 4;

		last_proposal = frame;
		add_candidate(onset, onset * 2U, ROUTE_FLUX3);
	}
#else
	/* Causal broadband rise route: >=12 dB jump above the 12-24 ms pre-attack floor, >=-42 dBFS. */
	bool rise_hit = false;

	if (peak_count >= 6 && peak >= -42.0f) {
		float floor_db = peak_history[(peak_count - 3) % 8];

		for (unsigned int k = 4; k <= 6; k++) {
			floor_db = fminf(floor_db, peak_history[(peak_count - k) % 8]);
		}
		rise_hit = (peak - floor_db) >= 12.0f;
	}
	peak_history[peak_count++ % 8] = peak;
	if ((flux_hit || rise_hit) && frame >= 28 && frame - last_proposal >= 4) {
		uint32_t onset = flux_hit ? frame - 4 : frame - 2;

		last_proposal = frame;
		if (accepted_any && (onset - last_accepted_onset) * 4 <= CONFIG_GUITAR_ONSET_MERGE_MS) {
			LOG_INF("proposal onset_ms=%u proposed_ms=%u merged_into_ms=%u", onset * 4,
				frame * 4, last_accepted_onset * 4);
		} else {
			if (pending_count == PROPOSAL_CAPACITY) {
				return -ENOBUFS;
			}
			pending[pending_count++] = (struct proposal){onset, frame, 0, 0, false};
			last_accepted_onset = onset;
			accepted_any = true;
			LOG_INF("proposal onset_ms=%u proposed_ms=%u source=%s peak=%.1fdB",
				onset * 4, frame * 4, flux_hit ? "flux" : "rise", (double)peak);
		}
	}
#endif
	before_previous_score = previous_score;
	previous_score = score;
	previous_audible = peak > -70.0f;
	return 0;
}

static int classify(uint32_t frame, int64_t started_ms)
{
#ifdef CONFIG_GUITAR_ANYTIME
#ifdef CONFIG_GUITAR_ONSET_CNN
	/* Onset CNN gates at 96 ms -> strum immediately at 84/120/156/192 ms (1 note/step, early-stop). */
	static const uint8_t step_rows[] = {15, 18, 21, 24};
#else
	/* Progressive strum: 48/84/120/156 ms, at most 1 new note (highest logit) per stage;
	 * stop immediately as soon as a stage finds no new note. */
	static const uint8_t step_rows[] = {12, 15, 18, 21};
#endif
	static const uint8_t step_vel[] = {96, 90, 84, 78};
	unsigned int idx = 0;

	while (idx < pending_count) {
		struct proposal *ev = &pending[idx];
		unsigned int rows = step_rows[ev->step];
		uint32_t needed = (rows - 8U) * 3U;

		if (frame < ev->center_frame + needed) {
			idx++;
			continue;
		}
		/* Under heavy load, drop remaining strum stages to keep audio streaming real-time. */
		if (ev->step > 0 && k_msgq_num_used_get(&audio_queue) > 12) {
			pending_count--;
			memmove(&pending[idx], &pending[idx + 1],
				(pending_count - idx) * sizeof(pending[0]));
			continue;
		}
		int err = pitch_frontend_window_causal(ev->center_frame, rows, window_levels);

		if (err == -ENODATA) {
			pending_count--;
			memmove(&pending[idx], &pending[idx + 1],
				(pending_count - idx) * sizeof(pending[0]));
			continue;
		}
		if (err) {
			return err;
		}
		pitch_frontend_quantize_causal(window_levels, rows, PITCH_INPUT_SCALE,
					       PITCH_INPUT_ZERO, model_input);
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
		int best_note = -1;
		int32_t best_logit = threshold - 1;

		for (unsigned int note = 0; note < 12; note++) {
			if ((ev->emitted_mask & BIT(note)) == 0 && logits[note] >= threshold &&
			    logits[note] > best_logit) {
				best_logit = logits[note];
				best_note = (int)note;
			}
		}
		if (best_note >= 0) {
			uint32_t fresh = BIT(best_note);

			printk("EVT %u %u %u %03x\n", event_sequence++, ev->center_frame * PITCH_HOP,
			       frame * PITCH_HOP, fresh);
#ifdef CONFIG_GUITAR_USB_MIDI
			usb_midi_send_ch(ev->step, 48, fresh, step_vel[ev->step]);
#endif
			LOG_INF("strum step=%u (%ums) ch=%u onset_ms=%u ready_ms=%u infer_us=%u +note=%s",
				ev->step, needed * 4, ev->step + 1, ev->center_frame * 4, frame * 4,
				elapsed_us, note_names[best_note]);
			ev->emitted_mask |= fresh;
			ev->step++;
		} else {
			/* No new note at this stage -> end of strum. */
			ev->step = ARRAY_SIZE(step_rows);
		}
		if (ev->step >= ARRAY_SIZE(step_rows)) {
			pending_count--;
			memmove(&pending[idx], &pending[idx + 1],
				(pending_count - idx) * sizeof(pending[0]));
		} else {
			idx++;
		}
	}
#else
	while (pending_count && frame >= pending[0].center_frame + PITCH_POST_FRAMES) {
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
#ifdef CONFIG_GUITAR_USB_MIDI
		usb_midi_send_event(mask, 96);
#endif
		LOG_INF("pitch onset_ms=%u ready_ms=%u wall_ms=%lld infer_us=%u notes=[%s] gate=dsp_only",
			event.center_frame * 4, frame * 4, (long long)(k_uptime_get() - started_ms),
			elapsed_us, used ? notes : "none");
		pending_count--;
		memmove(pending, pending + 1, pending_count * sizeof(pending[0]));
	}
#endif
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
#ifdef CONFIG_GUITAR_ONSET_CNN
	if (!err) {
		err = nrf_axon_nn_model_init_vars(&model_guitar_onset_cnn);
	}
#endif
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
#ifdef CONFIG_GUITAR_USB_MIDI
	err = usb_midi_init();
	if (err) {
		LOG_ERR("USB MIDI init failed: %d", err);
		return err;
	}
#endif
	err = i2s_audio_init();
	if (err) {
		LOG_ERR("I2S init failed: %d", err);
		return err;
	}
	int64_t started_ms = k_uptime_get();

#ifdef CONFIG_GUITAR_ONSET_CNN
	rise_init();
#endif
	k_thread_create(&capture_thread, capture_stack, K_THREAD_STACK_SIZEOF(capture_stack),
			capture, NULL, NULL, NULL, 4, 0, K_NO_WAIT);
#ifdef CONFIG_GUITAR_ANYTIME
#ifdef CONFIG_GUITAR_ONSET_CNN
	LOG_INF("Live event pitch: pitch=anytime_s43@0.75 strum=84/120/156/192ms Ch1-4; onset=flux(%d/10)+rise10+high10 -> onset_cnn@0.95 merge_ms=%d",
		CONFIG_GUITAR_ONSET_THRESHOLD_TENTHS, CONFIG_GUITAR_ONSET_MERGE_MS);
#else
	LOG_INF("Live event pitch: model=lph64_m15_f3_3_anytime_s43 threshold=0.75 strum=48/84/120/156ms (1 note/step, early-stop) Ch1-4+LED0; onset=flux(%d/10)+rise merge_ms=%d",
		CONFIG_GUITAR_ONSET_THRESHOLD_TENTHS, CONFIG_GUITAR_ONSET_MERGE_MS);
#endif
#else
	LOG_INF("Live event pitch: model=lph64_m15_f3_3_96ms_s44 threshold=0.55 post_ms=%d; DSP-only gate onset=%d/10 merge_ms=%d; EVT lines on",
		PITCH_POST_FRAMES * 4, CONFIG_GUITAR_ONSET_THRESHOLD_TENTHS, CONFIG_GUITAR_ONSET_MERGE_MS);
#endif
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
#ifdef CONFIG_GUITAR_ONSET_CNN
			rise_push_sample(block.samples[sample]);
#endif
			uint32_t start = k_cycle_get_32();

			if (!pitch_frontend_push(block.samples[sample])) {
				continue;
			}
			max_frame_us = MAX(max_frame_us, k_cyc_to_us_floor32(k_cycle_get_32() - start));
			uint32_t frame = pitch_frontend_frames();

			err = propose(frame);
#ifdef CONFIG_GUITAR_ONSET_CNN
			if (!err) {
				err = gate_candidates(frame);
			}
#endif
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