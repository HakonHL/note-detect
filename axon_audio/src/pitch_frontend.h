#ifndef PITCH_FRONTEND_H_
#define PITCH_FRONTEND_H_

#include <stdbool.h>
#include <stdint.h>

#define PITCH_BANDS 96
#define PITCH_ROWS 24
#define PITCH_HOP 64
#define PITCH_HISTORY 80

int pitch_frontend_init(void);
bool pitch_frontend_push(int16_t sample);
uint32_t pitch_frontend_frames(void);
const float *pitch_frontend_latest(void);
int pitch_frontend_window(uint32_t center_frame, float output[PITCH_ROWS][PITCH_BANDS]);
void pitch_frontend_quantize(const float input[PITCH_ROWS][PITCH_BANDS], float scale,
			     int zero, int8_t output[PITCH_ROWS][PITCH_BANDS]);

#endif