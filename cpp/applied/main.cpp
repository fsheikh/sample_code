#include "serial.h"
#include "cobs.h"
#include "packet.h"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>

using namespace std;

void test_func(const vector<uint8_t>& input){
    MockSerialPort serial;
    CobsEncoder encoder;
    CobsDecoder decoder;
    serial.push_bytes(input);
    size_t count = 0;
    while (serial.bytes_remaining()) {
        int byteRead = serial.read_byte();
        if (byteRead != -1) {
            cout << "Byte " << count << " from Serial port=" << byteRead << endl;
        } else {
            cerr << "Failed to read byte from serial port" << endl;
        }
        count++;
    }
    assert(count == input.size());

    vector<uint8_t> out(CobsEncoder::max_encoded_size(input.size()));
    vector<uint8_t> back(input.size() == 0 ? 1 : input.size());
    size_t encodedBytes = encoder.encode(input.data(), input.size(), out.data(), out.size());
    assert(encodedBytes);
    assert(none_of(out.begin(), out.end(), [](uint8_t elem) { return elem == 0x00;}));
    cout << "Encoded Bytes = " << encodedBytes << endl;
    if (encodedBytes >= 1) {
        cout << "First encoded byte=" << static_cast<int>(out[0]) << endl;
    }
    size_t decLen;
    assert(decoder.decode(out.data(), out.size(), back.data(), back.size(), decLen));
    cout << "decoded length=" << decLen << "input size=" << input.size() << "back size=" << back.size() << endl;
    if (decLen > 0) {
        cout << "First decoded byte=" << static_cast<int>(back[0]) << endl;
    }
    if (input.empty()) {
        assert(decLen == 0);
    } else {
        assert(input == back);
    }
}

void test_pkt(const vector<uint8_t>& input, size_t expectedPkts) {
    MockSerialPort port;
    CobsEncoder encoder;
    vector<uint8_t> encodedIn(CobsEncoder::max_encoded_size(input.size()));
    size_t encodedBytes = encoder.encode(input.data(), input.size(), encodedIn.data(), encodedIn.size());
    assert(encodedBytes >= input.size());
    encodedIn.push_back(0x00);
    port.push_bytes(encodedIn);
    size_t numPackets = 0;
    vector<uint8_t> outPkts;
    auto callback = [&numPackets, &outPkts](const uint8_t* data, size_t len) {
        cout << "Inside callback..."<< endl;
        for (size_t index = 0; index < len; index++) {
            outPkts.push_back(data[index]);
        }
        numPackets++;
    };
    PacketReceiver pktRcv(port, callback);
    pktRcv.poll();
    cout << "Num Packets=" << numPackets << endl; 
    assert(numPackets == expectedPkts);
    assert(input == outPkts);
}

int main() {
    cout << "Starting COBS testing" << endl;
    vector<uint8_t> f1 = {'f', 'o', 'o', 'b', 'a', 'r'};
    vector<uint8_t> f2 {};
    vector<uint8_t> f3 {0x00};
    vector<uint8_t> f4(255, 255);
    vector<uint8_t> f5 {'Z', 'E', 'R', 0x00, 'O'};
    test_pkt(f1, 1);
    cout << endl;
    test_pkt(f2, 1);
    cout << endl;
    test_pkt(f3, 1);
    cout << endl;
    test_pkt(f4, 1);
    cout << endl;
    test_pkt(f5, 1);
    cout << endl;
#if 0
    //test_func(f1);
    cout << endl;
    test_func(f2);
    cout << endl;
    test_func(f3);
    cout << endl;
    //test_func(f4);
    cout << endl;
    //test_func(f5);
    cout << endl;
    cout << "Ending COBS test" << endl;
#endif
    ofstream outFile;
    outFile.open("somefile.txt", ios::binary | ios::out);
    assert(outFile.good());
    outFile.write(reinterpret_cast<char*>(f1.data()), f1.size() * sizeof(uint8_t));
    return 0;
}

/* Followup write a packet parser to retrieve a file name spanning over multiple packets
Each packet is 32 bits long
Bits 30-31: ID
Bits 29-27: Number of packets
Bits 26-24: Sequence Num
Bits 23:20: Permissions (Read:0, ReadWrite:1)
Bits 19-4: File name segment
Bits 3-0: Error
*/