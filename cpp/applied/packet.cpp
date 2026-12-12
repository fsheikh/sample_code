#include "cobs.h"
#include "packet.h"
#include <iostream>

static constexpr size_t MAX_FRAME_SIZE {1024};

PacketReceiver::PacketReceiver(SerialPort& port, PacketCallback callback)
    : port_(port), callback_(std::move(callback)) { m_frame.reserve(MAX_FRAME_SIZE); }

void PacketReceiver::poll() {
    if (m_inPoll) { return; }
    int b;
    CobsDecoder decoder;
    size_t decodedLen;
    while ((b = port_.read_byte()) != -1) {
        std::cout << "Inside polling loop..." << std::endl;
        m_inPoll = true;
        if (b == 0x00) {
            m_resyncing = false;
            m_frame.resize(m_payload.size());
            bool dResult = decoder.decode(m_payload.data(), m_payload.size(), m_frame.data(), m_payload.size(), decodedLen);
            if (dResult) {
                std::cout << "Calling callback..." << std::endl;
                callback_(m_frame.data(), decodedLen);
                m_frame.clear();
                m_payload.clear();
            } else {
                std::cout << "Decoding failed!" << std::endl;
                m_payload.clear();
            }
        } else if (m_payload.size() == CobsEncoder::max_encoded_size(MAX_FRAME_SIZE)) {
            m_payload.clear();
            m_resyncing = true;
        } else {
            if (not m_resyncing) {
                m_payload.push_back(b);
            } else {
                std::cout << "Continuing..."<< std::endl;
                continue;
            }
        }
    }
    m_inPoll = false;
}