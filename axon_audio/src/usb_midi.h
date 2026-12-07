#ifndef AXON_AUDIO_USB_MIDI_H_
#define AXON_AUDIO_USB_MIDI_H_

#include <stdint.h>

int usb_midi_init(void);
void usb_midi_send_event(uint32_t pitch_mask, uint8_t velocity);
void usb_midi_send_ch(uint8_t channel, uint8_t base_note, uint32_t pitch_mask, uint8_t velocity);

#endif
