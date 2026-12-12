#include "cobs.h"

size_t CobsEncoder::encode(const uint8_t* src, size_t len,
                           uint8_t* dst, size_t dst_cap) {
    if (dst_cap < max_encoded_size(len)) return 0;

    uint8_t* encode = dst;          // current write position
    uint8_t* codep  = encode++;     // position of the pending code byte
    uint8_t  code   = 1;

    for (size_t i = 0; i < len; ++i) {
        const uint8_t b = src[i];
        if (b != 0) {
            *encode++ = b;
            ++code;
        }
        if (b == 0 || code == 0xFF) {
            *codep = code;
            code = 1;
            codep = encode;
            if (b == 0 || i + 1 < len) ++encode;
        }
    }
    *codep = code;
    return static_cast<size_t>(encode - dst);
}

size_t CobsEncoder::max_encoded_size(size_t len) {
    return len + (len / 254) + 1;
}

bool CobsDecoder::decode(const uint8_t* src, size_t len,
                         uint8_t* dst, size_t dst_cap, size_t& out_len) {
    size_t r = 0, w = 0;
    while (r < len) {
        const uint8_t code = src[r++];
        if (code == 0) return false;            // embedded zero: not a valid frame
        const size_t run = static_cast<size_t>(code) - 1;
        if (r + run > len) return false;        // truncated run
        if (w + run > dst_cap) return false;    // output overflow
        for (size_t i = 0; i < run; ++i) dst[w++] = src[r++];
        if (code < 0xFF && r < len) {
            if (w >= dst_cap) return false;
            dst[w++] = 0;
        }
    }
    out_len = w;
    return true;
}