#pragma once
#include <cstdint>
#include <cstddef>
#include <deque>
#include <vector>

class SerialPort {
public:
    virtual ~SerialPort() = default;
    // Returns -1 if no byte is currently available,
    // otherwise returns the next byte in range [0, 255].
    virtual int read_byte() = 0;
};

// Host-side mock used by unit tests. Not part of firmware build.
class MockSerialPort : public SerialPort {
public:
    void push_bytes(const uint8_t* data, size_t len);
    void push_bytes(const std::vector<uint8_t>& v);
    void push_byte(uint8_t b);

    int read_byte() override;

    size_t bytes_remaining() const { return rx_.size(); }
    // Number of read_byte() calls that returned -1 so far.
    size_t starvation_count() const { return starvations_; }

private:
    std::deque<uint8_t> rx_;
    size_t starvations_ = 0;
};