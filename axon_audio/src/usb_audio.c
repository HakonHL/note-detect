#include "usb_audio.h"

#include <string.h>
#include <zephyr/device.h>
#include <zephyr/drivers/usb/udc_buf.h>
#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
#include <zephyr/sys/atomic.h>
#include <zephyr/sys/ring_buffer.h>
#include <zephyr/usb/class/usbd_uac2.h>
#include <zephyr/usb/usbd.h>

LOG_MODULE_REGISTER(guitar_usb_audio, LOG_LEVEL_INF);

#define UAC2_DT_NODE         DT_NODELABEL(uac2_mic)
#define MIC_IN_TERMINAL_ID   UAC2_ENTITY_ID(DT_NODELABEL(in_terminal))
#define FS_SAMPLES_PER_SOF   16
#define HS_SAMPLES_PER_SOF   2
#define MAX_PACKET_BYTES     ((FS_SAMPLES_PER_SOF + 1) * sizeof(int16_t))
#define AUDIO_RING_BYTES     2048 /* 1024 samples = 64 ms at 16 kHz */
#define TARGET_LOW_SAMPLES   48
#define TARGET_HIGH_SAMPLES  192
#define START_FILL_SAMPLES   96

static const struct device *const uac2_dev = DEVICE_DT_GET(UAC2_DT_NODE);
static atomic_t mic_enabled = ATOMIC_INIT(0);
static atomic_t use_microframes = ATOMIC_INIT(0);
static atomic_t stream_primed = ATOMIC_INIT(0);
static atomic_t beep_samples_left = ATOMIC_INIT(0);
static atomic_t beep_freq_hz = ATOMIC_INIT(440);
static float beep_phase;

RING_BUF_DECLARE(audio_rb, AUDIO_RING_BYTES);
K_MEM_SLAB_DEFINE_STATIC(uac2_tx_slab, ROUND_UP(MAX_PACKET_BYTES, UDC_BUF_GRANULARITY),
			 16, UDC_BUF_ALIGN);

static void uac2_terminal_update_cb(const struct device *dev, uint8_t terminal,
				    bool enabled, bool microframes, void *user_data)
{
	ARG_UNUSED(dev);
	ARG_UNUSED(user_data);

	if (terminal != MIC_IN_TERMINAL_ID) {
		return;
	}
	atomic_set(&use_microframes, microframes ? 1 : 0);
	atomic_set(&stream_primed, 0);
	if (!enabled) {
		atomic_set(&mic_enabled, 0);
		ring_buf_reset(&audio_rb);
	} else {
		ring_buf_reset(&audio_rb);
		atomic_set(&mic_enabled, 1);
	}
	LOG_INF("USB Audio IN %s (%s)", enabled ? "enabled" : "disabled",
		microframes ? "HS" : "FS");
}

static void uac2_buf_release_cb(const struct device *dev, uint8_t terminal,
				void *buf, void *user_data)
{
	ARG_UNUSED(dev);
	ARG_UNUSED(terminal);
	ARG_UNUSED(user_data);

	k_mem_slab_free(&uac2_tx_slab, buf);
}

static void uac2_sof_cb(const struct device *dev, void *user_data)
{
	ARG_UNUSED(user_data);

	if (!atomic_get(&mic_enabled)) {
		return;
	}

	uint32_t avail_samples = ring_buf_size_get(&audio_rb) / sizeof(int16_t);

	if (!atomic_get(&stream_primed)) {
		if (avail_samples < START_FILL_SAMPLES) {
			return;
		}
		atomic_set(&stream_primed, 1);
	}

	int nominal = atomic_get(&use_microframes) ? HS_SAMPLES_PER_SOF : FS_SAMPLES_PER_SOF;
	int send_samples = nominal;

	/* Gently adjust +/-1 sample to match PCM1808 I2S clock to USB SOF clock. */
	if (avail_samples > TARGET_HIGH_SAMPLES) {
		send_samples = nominal + 1;
	} else if (avail_samples < TARGET_LOW_SAMPLES && nominal > 1) {
		send_samples = nominal - 1;
	}

	void *buf = NULL;

	if (k_mem_slab_alloc(&uac2_tx_slab, &buf, K_NO_WAIT) != 0) {
		return;
	}

	uint16_t want_bytes = (uint16_t)(send_samples * sizeof(int16_t));
	uint32_t got = ring_buf_get(&audio_rb, buf, want_bytes);

	if (got < want_bytes) {
		memset((uint8_t *)buf + got, 0, want_bytes - got);
	}

	if (usbd_uac2_send(dev, MIC_IN_TERMINAL_ID, buf, want_bytes) != 0) {
		k_mem_slab_free(&uac2_tx_slab, buf);
	}
}

static const struct uac2_ops uac2_callbacks = {
	.sof_cb = uac2_sof_cb,
	.terminal_update_cb = uac2_terminal_update_cb,
	.buf_release_cb = uac2_buf_release_cb,
};

int usb_audio_init(void)
{
	if (!device_is_ready(uac2_dev)) {
		LOG_ERR("USB Audio device not ready");
		return -ENODEV;
	}
	usbd_uac2_set_ops(uac2_dev, &uac2_callbacks, NULL);
	LOG_INF("USB Audio IN initialized (16 kHz 16-bit mono)");
	return 0;
}

void usb_audio_trigger_beep(uint16_t freq_hz, uint16_t duration_ms)
{
	atomic_set(&beep_freq_hz, freq_hz);
	atomic_set(&beep_samples_left, (atomic_val_t)((uint32_t)duration_ms * 16U));
}

void usb_audio_push(const int16_t *samples, size_t count)
{
	if (!atomic_get(&mic_enabled)) {
		return;
	}
	int16_t mix_buf[160];
	const int16_t *src = samples;
	atomic_val_t left = atomic_get(&beep_samples_left);

	if (left > 0 && count <= ARRAY_SIZE(mix_buf)) {
		float inc = (float)atomic_get(&beep_freq_hz) / 16000.0f;

		for (size_t i = 0; i < count; i++) {
			int32_t val = samples[i];

			if (left > 0) {
				float saw = 2.0f * beep_phase - 1.0f;

				beep_phase += inc;
				if (beep_phase >= 1.0f) {
					beep_phase -= 1.0f;
				}
				val += (int32_t)(saw * 8000.0f);
				left--;
			}
			if (val > 32767) {
				val = 32767;
			} else if (val < -32768) {
				val = -32768;
			}
			mix_buf[i] = (int16_t)val;
		}
		atomic_set(&beep_samples_left, left);
		src = mix_buf;
	}

	uint32_t bytes = (uint32_t)(count * sizeof(int16_t));

	if (ring_buf_space_get(&audio_rb) < bytes) {
		/* Drop oldest samples if host temporarily stalled to stay low-latency. */
		ring_buf_get(&audio_rb, NULL, bytes - ring_buf_space_get(&audio_rb));
	}
	ring_buf_put(&audio_rb, (const uint8_t *)src, bytes);
}
