#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

cmake_minimum_required(VERSION 3.20.0)

# Zephyr CMake project
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(hello_axon)

set(KWS_AUDIO_DIR "${ZEPHYR_BASE}/../edge-ai/applications/ww_kws/src")

# Source files
target_sources(app PRIVATE
    ${KWS_AUDIO_DIR}/i2s_audio.c
)
if(CONFIG_GUITAR_EVENT_PITCH)
    target_sources(app PRIVATE src/event_pitch.c src/pitch_frontend.c)
    target_sources_ifdef(CONFIG_GUITAR_USB_MIDI app PRIVATE src/usb_midi.c)
    target_sources_ifdef(CONFIG_GUITAR_USB_AUDIO app PRIVATE src/usb_audio.c)
    target_include_directories(app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
else()
    target_sources(app PRIVATE src/main.c src/fft_chroma.c)
endif()
target_include_directories(app PRIVATE ${KWS_AUDIO_DIR})
target_compile_definitions(app PRIVATE CONFIG_APP_AUDIO_I2S_CHANNEL=0)
