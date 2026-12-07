#include "usb_midi.h"
#ifdef CONFIG_GUITAR_USB_AUDIO
#include "usb_audio.h"
#endif

#include <zephyr/device.h>
#include <zephyr/drivers/gpio.h>
#include <zephyr/input/input.h>
#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
#include <zephyr/sys/atomic.h>
#include <zephyr/sys/sys_io.h>
#include <zephyr/usb/class/usbd_midi2.h>
#include <zephyr/usb/usbd.h>
#include <ump_stream_responder.h>

LOG_MODULE_REGISTER(guitar_usb_midi, LOG_LEVEL_INF);

#define USB_MIDI_DT_NODE DT_NODELABEL(usb_midi)
#define MIDI_BASE_NOTE   48  /* C3-B3 representative octave */
#define MIDI_CHANNELS    4   /* Ch 1-4 = strum stages 0..3 */
#define NOTE_DURATION_MS 400
#define LED_BLINK_MS     200

static const struct device *const midi_dev = DEVICE_DT_GET(USB_MIDI_DT_NODE);
static struct gpio_dt_spec midi_led = GPIO_DT_SPEC_GET_OR(DT_ALIAS(led0), gpios, {0});
static struct k_work_delayable led_off_work;
static atomic_t midi_ready = ATOMIC_INIT(0);

static const struct ump_endpoint_dt_spec ump_ep_dt =
	UMP_ENDPOINT_DT_SPEC_GET(USB_MIDI_DT_NODE);

static const struct ump_stream_responder_cfg responder_cfg =
	UMP_STREAM_RESPONDER(midi_dev, usbd_midi_send, &ump_ep_dt);

struct note_timer {
	struct k_work_delayable work;
	uint8_t channel;
	uint8_t note;
	bool active;
};

static struct note_timer note_timers[MIDI_CHANNELS][12];
static struct k_mutex note_lock;

static void send_midi1(uint8_t channel, uint8_t cmd, uint8_t note, uint8_t velocity)
{
	if (!atomic_get(&midi_ready)) {
		return;
	}
	struct midi_ump ump = UMP_MIDI1_CHANNEL_VOICE(0, cmd, channel, note, velocity);

	(void)usbd_midi_send(midi_dev, ump);
}

static void led_off_handler(struct k_work *work)
{
	ARG_UNUSED(work);

	if (midi_led.port) {
		gpio_pin_set_dt(&midi_led, 0);
	}
}

static void note_off_handler(struct k_work *work)
{
	struct k_work_delayable *dwork = k_work_delayable_from_work(work);
	struct note_timer *nt = CONTAINER_OF(dwork, struct note_timer, work);

	k_mutex_lock(&note_lock, K_FOREVER);
	if (nt->active) {
		send_midi1(nt->channel, UMP_MIDI_NOTE_OFF, nt->note, 0);
		nt->active = false;
	}
	k_mutex_unlock(&note_lock);
}

static void on_midi_packet(const struct device *dev, const struct midi_ump ump)
{
	ARG_UNUSED(dev);

	if (UMP_MT(ump) == UMP_MT_UMP_STREAM) {
		ump_stream_respond(&responder_cfg, ump);
	}
}

static void on_device_ready(const struct device *dev, const bool ready)
{
	ARG_UNUSED(dev);

	atomic_set(&midi_ready, ready ? 1 : 0);
	LOG_INF("USB MIDI %s", ready ? "ready" : "not ready");
}

static const struct usbd_midi_ops midi_ops = {
	.rx_packet_cb = on_midi_packet,
	.ready_cb = on_device_ready,
};

#ifdef CONFIG_INPUT
static void on_button_press(struct input_event *evt, void *user_data)
{
	ARG_UNUSED(user_data);

	if (evt->type != INPUT_EV_KEY) {
		return;
	}
	/* Map DK buttons 0..3 to C3, E3, G3, C4 + audible sawtooth beep on UAC2. */
	static const uint8_t btn_notes[] = {48, 52, 55, 60};
	static const uint16_t btn_freqs[] = {262, 330, 392, 523};
	int idx = -1;

	if (evt->code == INPUT_KEY_0) {
		idx = 0;
	} else if (evt->code == INPUT_KEY_1) {
		idx = 1;
	} else if (evt->code == INPUT_KEY_2) {
		idx = 2;
	} else if (evt->code == INPUT_KEY_3) {
		idx = 3;
	}
	if (idx < 0) {
		return;
	}
	if (evt->value) {
		send_midi1(0, UMP_MIDI_NOTE_ON, btn_notes[idx], 100);
		if (midi_led.port) {
			gpio_pin_set_dt(&midi_led, 1);
			k_work_reschedule(&led_off_work, K_MSEC(LED_BLINK_MS));
		}
#ifdef CONFIG_GUITAR_USB_AUDIO
		usb_audio_trigger_beep(btn_freqs[idx], 200);
#endif
		LOG_INF("button %d pressed -> MIDI note %u + 200ms %u Hz saw", idx,
			btn_notes[idx], btn_freqs[idx]);
	} else {
		send_midi1(0, UMP_MIDI_NOTE_OFF, btn_notes[idx], 0);
	}
}
INPUT_CALLBACK_DEFINE(NULL, on_button_press, NULL);
#endif

#ifdef CONFIG_GUITAR_USB_AUDIO
static void preset_ep1_txfifo(const char *tag)
{
	/* Pre-size DWC2 DIEPTXF1 (EP 0x81, UAC2 alt 1) so EP 0x82 (MIDI alt 0) fits during SET_CONFIG. */
	mem_addr_t base = DT_REG_ADDR_BY_NAME(DT_NODELABEL(zephyr_udc0), core);
	uint32_t grxfsiz = sys_read32(base + 0x024U);
	uint32_t gnptxfsiz = sys_read32(base + 0x028U);
	uint32_t old_txf1 = sys_read32(base + 0x104U);
	uint32_t ep1_start = (gnptxfsiz & 0xFFFFU) + (gnptxfsiz >> 16);
	uint32_t new_txf1 = (16U << 16) | ep1_start;

	sys_write32(new_txf1, base + 0x104U);
	LOG_INF("dwc2 txf1 (%s): rx=0x%x ep0=0x%x txf1 0x%x->0x%x",
		tag, grxfsiz, gnptxfsiz, old_txf1, new_txf1);
}

static void usbd_msg_cb(struct usbd_context *const ctx, const struct usbd_msg *const msg)
{
	ARG_UNUSED(ctx);

	/* Only touch DWC2 core registers on USB RESET (after UDC has powered & clocked USBHS). */
	if (msg->type == USBD_MSG_RESET) {
		preset_ep1_txfifo("reset");
	}
}
#endif

USBD_DEVICE_DEFINE(guitar_usbd,
		   DEVICE_DT_GET(DT_NODELABEL(zephyr_udc0)),
		   0x2fe3, 0x0013);

USBD_DESC_LANG_DEFINE(guitar_lang);
USBD_DESC_MANUFACTURER_DEFINE(guitar_mfr, "NordicSemiconductor");
USBD_DESC_PRODUCT_DEFINE(guitar_product, "Axon Guitar Audio+MIDI");
IF_ENABLED(CONFIG_HWINFO, (USBD_DESC_SERIAL_NUMBER_DEFINE(guitar_sn)));

USBD_DESC_CONFIG_DEFINE(guitar_fs_cfg_desc, "FS Configuration");
USBD_DESC_CONFIG_DEFINE(guitar_hs_cfg_desc, "HS Configuration");

USBD_CONFIGURATION_DEFINE(guitar_fs_config, 0, 125, &guitar_fs_cfg_desc);
USBD_CONFIGURATION_DEFINE(guitar_hs_config, 0, 125, &guitar_hs_cfg_desc);

int usb_midi_init(void)
{
	int err;

	if (!device_is_ready(midi_dev)) {
		LOG_ERR("USB MIDI device not ready");
		return -ENODEV;
	}

	k_mutex_init(&note_lock);
	k_work_init_delayable(&led_off_work, led_off_handler);
	if (midi_led.port) {
		if (gpio_pin_configure_dt(&midi_led, GPIO_OUTPUT_INACTIVE) != 0) {
			midi_led.port = NULL;
		}
	}
	for (uint8_t ch = 0; ch < MIDI_CHANNELS; ch++) {
		for (uint8_t pc = 0; pc < 12; pc++) {
			note_timers[ch][pc].channel = ch;
			note_timers[ch][pc].note = MIDI_BASE_NOTE + pc;
			note_timers[ch][pc].active = false;
			k_work_init_delayable(&note_timers[ch][pc].work, note_off_handler);
		}
	}

	usbd_midi_set_ops(midi_dev, &midi_ops);
#ifdef CONFIG_GUITAR_USB_AUDIO
	err = usb_audio_init();
	if (err) {
		return err;
	}
#endif

	err = usbd_add_descriptor(&guitar_usbd, &guitar_lang);
	if (!err) {
		err = usbd_add_descriptor(&guitar_usbd, &guitar_mfr);
	}
	if (!err) {
		err = usbd_add_descriptor(&guitar_usbd, &guitar_product);
	}
	IF_ENABLED(CONFIG_HWINFO, (
		if (!err) {
			err = usbd_add_descriptor(&guitar_usbd, &guitar_sn);
		}
	))
	if (err) {
		LOG_ERR("USB descriptor setup failed: %d", err);
		return err;
	}

	if (USBD_SUPPORTS_HIGH_SPEED && usbd_caps_speed(&guitar_usbd) == USBD_SPEED_HS) {
		err = usbd_add_configuration(&guitar_usbd, USBD_SPEED_HS, &guitar_hs_config);
#ifdef CONFIG_GUITAR_USB_AUDIO
		if (!err) {
			err = usbd_register_class(&guitar_usbd, "uac2_0", USBD_SPEED_HS, 1);
		}
#else
		if (!err) {
			err = usbd_register_class(&guitar_usbd, "midi_0", USBD_SPEED_HS, 1);
		}
#endif
		if (!err) {
			usbd_device_set_code_triple(&guitar_usbd, USBD_SPEED_HS,
						    USB_BCC_MISCELLANEOUS, 0x02, 0x01);
		}
	}
	if (!err) {
		err = usbd_add_configuration(&guitar_usbd, USBD_SPEED_FS, &guitar_fs_config);
	}
#ifdef CONFIG_GUITAR_USB_AUDIO
	/* Register UAC2 first so Linux snd-usb-audio binds UAC2's AudioControl, then MIDI. */
	if (!err) {
		err = usbd_register_class(&guitar_usbd, "uac2_0", USBD_SPEED_FS, 1);
	}
	if (!err) {
		err = usbd_msg_register_cb(&guitar_usbd, usbd_msg_cb);
	}
#endif
	if (!err) {
		err = usbd_register_class(&guitar_usbd, "midi_0", USBD_SPEED_FS, 1);
	}
	if (!err) {
		usbd_device_set_code_triple(&guitar_usbd, USBD_SPEED_FS,
					    USB_BCC_MISCELLANEOUS, 0x02, 0x01);
		err = usbd_init(&guitar_usbd);
	}
	if (!err) {
		err = usbd_enable(&guitar_usbd);
	}
	if (err) {
		LOG_ERR("USB MIDI enable failed: %d", err);
		return err;
	}

	LOG_INF("USB MIDI enabled (Axon Guitar Audio+MIDI)");
	return 0;
}

void usb_midi_send_ch(uint8_t channel, uint8_t base_note, uint32_t pitch_mask, uint8_t velocity)
{
	if (!pitch_mask || channel >= MIDI_CHANNELS || !atomic_get(&midi_ready)) {
		return;
	}

	k_mutex_lock(&note_lock, K_FOREVER);
	for (uint8_t pc = 0; pc < 12; pc++) {
		if (!(pitch_mask & BIT(pc))) {
			continue;
		}
		struct note_timer *nt = &note_timers[channel][pc];

		if (nt->active) {
			send_midi1(channel, UMP_MIDI_NOTE_OFF, nt->note, 0);
		}
		nt->note = base_note + pc;
		send_midi1(channel, UMP_MIDI_NOTE_ON, nt->note, velocity);
		nt->active = true;
		k_work_reschedule(&nt->work, K_MSEC(NOTE_DURATION_MS));
	}
	if (midi_led.port) {
		gpio_pin_set_dt(&midi_led, 1);
		k_work_reschedule(&led_off_work, K_MSEC(LED_BLINK_MS));
	}
	k_mutex_unlock(&note_lock);
}

void usb_midi_send_event(uint32_t pitch_mask, uint8_t velocity)
{
	usb_midi_send_ch(0, MIDI_BASE_NOTE, pitch_mask, velocity);
}
