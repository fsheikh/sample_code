#include "serial.h"

void MockSerialPort::push_byte(uint8_t b) { rx_.push_back(b); }

void MockSerialPort::push_bytes(const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) rx_.push_back(data[i]);
}

void MockSerialPort::push_bytes(const std::vector<uint8_t>& v) {
    push_bytes(v.data(), v.size());
}

int MockSerialPort::read_byte() {
    if (rx_.empty()) {
        ++starvations_;
        return -1;
    }
    int b = rx_.front();
    rx_.pop_front();
    return b;
}