#pragma once
#include <cstdint>
#include <cstddef>

// COBS (Consistent Overhead Byte Stuffing), as used on this wire.
//
// Wire contract:
//   * The encoded frame does NOT include the trailing 0x00 delimiter.
//     The caller appends the delimiter when transmitting.
//   * A 0x00 byte must never appear inside an encoded frame. That is the
//     whole point: the receiver can split the stream on 0x00 alone.
//   * Feeding a frame that contains 0x00 to the decoder is an error.
//
// Examples (payload -> frame body, delimiter shown separately):
//   {}          -> {01}        + 00
//   {00}        -> {01,01}     + 00
//   {'A'}       -> {02,41}     + 00
//   {'A',00,'B'}> {02,41,02,42}+ 00
class CobsEncoder {
public:
    // Encodes `len` payload bytes from src into dst (delimiter excluded).
    // Returns number of bytes written, or 0 if dst_cap is insufficient.
    static size_t encode(const uint8_t* src, size_t len,
                         uint8_t* dst, size_t dst_cap);

    // Upper bound on encoded size for a payload of `len` bytes.
    static size_t max_encoded_size(size_t len);
};

class CobsDecoder {
public:
    // Decodes a frame body of `len` bytes (delimiter already stripped).
    // Returns true on success and sets out_len; false on malformed input
    // (embedded 0x00, truncated run, or output would exceed dst_cap).
    static bool decode(const uint8_t* src, size_t len,
                       uint8_t* dst, size_t dst_cap, size_t& out_len);
};