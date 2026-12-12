#pragma once
#include <cstdint>
#include <cstddef>
#include <functional>
#include <vector>
#include "serial.h"

// Owns framing for the receive path: pulls bytes from SerialPort, splits
// the stream on the 0x00 delimiter, COBS-decodes each frame, and hands
// the decoded payload to the application callback.
class PacketReceiver {
public:
    using PacketCallback = std::function<void(const uint8_t* data, size_t len)>;

    PacketReceiver(SerialPort& port, PacketCallback callback);

    // Drain all currently available bytes, assemble every complete frame
    // present in the stream, and invoke the callback once per valid frame.
    // Must return when the port is empty.
    void poll();

private:
    SerialPort&    port_;
    PacketCallback callback_;
    // TODO: add whatever state you need (receive buffer, length, flags, ...).
    std::vector<uint8_t> m_frame;
    std::vector<uint8_t> m_payload;
    bool m_resyncing {false};
    bool m_inPoll {false};
};
