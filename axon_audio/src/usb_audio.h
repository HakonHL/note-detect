#ifndef AXON_AUDIO_USB_AUDIO_H_
#define AXON_AUDIO_USB_AUDIO_H_

#include <stddef.h>
#include <stdint.h>

int usb_audio_init(void);
void usb_audio_push(const int16_t *samples, size_t count);
void usb_audio_trigger_beep(uint16_t freq_hz, uint16_t duration_ms);

#endif
