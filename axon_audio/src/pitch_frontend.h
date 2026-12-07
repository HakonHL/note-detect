#ifndef PITCH_FRONTEND_H_
#define PITCH_FRONTEND_H_

#include <stdbool.h>
#include <stdint.h>

#define PITCH_BANDS 96
#define PITCH_ROWS 24
#define PITCH_HOP 64
#define PITCH_HISTORY 96
#define ONSET_CHANNELS 3
#define ONSET_ROWS 25
#define ONSET_COLS 97
#define ONSET_INPUT_SCALE 0.003921568859368563f
#define ONSET_INPUT_ZERO (-128)
#define ONSET_LOGIT_THRESHOLD 2.944438979f
#ifndef PITCH_POST_FRAMES
#ifdef CONFIG_GUITAR_POST_MS
#define PITCH_POST_FRAMES (CONFIG_GUITAR_POST_MS / 4)
#else
#define PITCH_POST_FRAMES 48
#endif
#endif

int pitch_frontend_init(void);
bool pitch_frontend_push(int16_t sample);
uint32_t pitch_frontend_frames(void);
const float *pitch_frontend_latest(void);
int pitch_frontend_window(uint32_t center_frame, float output[PITCH_ROWS][PITCH_BANDS]);
int pitch_frontend_window_causal(uint32_t center_frame, unsigned int rows,
				 float output[PITCH_ROWS][PITCH_BANDS]);
void pitch_frontend_quantize(const float input[PITCH_ROWS][PITCH_BANDS], float scale,
			     int zero, int8_t output[PITCH_ROWS][PITCH_BANDS]);
void pitch_frontend_quantize_causal(const float input[PITCH_ROWS][PITCH_BANDS], unsigned int rows,
				    float scale, int zero, int8_t output[PITCH_ROWS][PITCH_BANDS]);
int pitch_frontend_onset_input(uint32_t center_frame, float scale, int zero,
			       int8_t output[ONSET_CHANNELS][ONSET_ROWS][ONSET_COLS]);
int pitch_frontend_hsum(uint32_t center_frame, int *best_pc, float *ratio);

#endif