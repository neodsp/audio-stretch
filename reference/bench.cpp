// Matching C++ benchmark for benches/stretch.rs.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "signalsmith-stretch/signalsmith-stretch.h"

static constexpr int sampleRate = 48000;
static constexpr int channels = 2;
static constexpr int warmups = 1;
static constexpr int iterations = 5;

struct Scenario {
    const char *name;
    int inputFrames;
    int outputFrames;
    bool exact;
};

static const Scenario scenarios[] = {
    {"identity", sampleRate*10, sampleRate*10, false},
    {"pitch_shift", sampleRate*10, sampleRate*10, false},
    {"formants", sampleRate*10, sampleRate*10, false},
    {"time_stretch_1.25x", sampleRate*8, sampleRate*10, false},
    {"split_computation", sampleRate*10, sampleRate*10, false},
    {"cheap_preset", sampleRate*10, sampleRate*10, false},
    {"exact_time_stretch", sampleRate*8, sampleRate*10, true},
};

using Stretch = signalsmith::stretch::SignalsmithStretch<float>;

static std::vector<std::vector<float>> makeInput(int channels, int frames) {
    std::vector<std::vector<float>> input(channels, std::vector<float>(frames));
    for (int c = 0; c < channels; ++c) {
        uint32_t state = 0x12345678u ^ (uint32_t(c)*0x9E3779B9u);
        for (int i = 0; i < frames; ++i) {
            state = state*1664525u + 1013904223u;
            float noise = float(state >> 8)*(1.0f/8388608.0f) - 1.0f;
            uint32_t phase = (uint32_t(i) + uint32_t(c)*1000u) % 480u;
            float tone = phase < 240 ? 1.0f : -1.0f;
            input[c][i] = noise*0.5f + tone*0.25f;
        }
    }
    return input;
}

static void configure(Stretch &stretch, const char *name) {
    std::string scenario = name;
    if (scenario == "identity") {
        stretch.presetDefault(channels, 48000, false);
    } else if (scenario == "pitch_shift") {
        stretch.presetDefault(channels, 48000, false);
        stretch.setTransposeSemitones(7, 8000/48000.0);
    } else if (scenario == "formants") {
        stretch.presetDefault(channels, 48000, false);
        stretch.setTransposeSemitones(3);
        stretch.setFormantSemitones(5, true);
        stretch.setFormantBase(200/48000.0);
    } else if (scenario == "time_stretch_1.25x" || scenario == "exact_time_stretch") {
        stretch.presetDefault(channels, 48000, false);
    } else if (scenario == "split_computation") {
        stretch.presetDefault(channels, 48000, true);
        stretch.setTransposeSemitones(2);
    } else if (scenario == "cheap_preset") {
        stretch.presetCheaper(channels, 48000, false);
        stretch.setTransposeFactor(1.25, 0.1);
    }
}

static double checksum(const std::vector<std::vector<float>> &output) {
    double sum = 0;
    for (size_t c = 0; c < output.size(); ++c) {
        for (size_t i = 0; i < output[c].size(); ++i) {
            sum += double(output[c][i])*(1.0 + double((i%997) + c*31));
        }
    }
    return sum;
}

int main() {
    std::printf("scenario,implementation,median_ms,realtime_x,checksum\n");
    for (const auto &scenario : scenarios) {
        auto input = makeInput(channels, scenario.inputFrames);
        std::vector<std::vector<float>> output(
            channels, std::vector<float>(scenario.outputFrames, 0.0f));
        // Fresh stretcher state per run keeps the timed call identical between
        // iterations. Construction and configuration are outside the timed region.
        for (int w = 0; w < warmups; ++w) {
            Stretch stretch(1234);
            configure(stretch, scenario.name);
            if (scenario.exact) {
                stretch.exact(input, scenario.inputFrames, output, scenario.outputFrames);
            } else {
                stretch.process(input, scenario.inputFrames, output, scenario.outputFrames);
            }
        }

        std::vector<double> timings;
        for (int iteration = 0; iteration < iterations; ++iteration) {
            Stretch stretch(1234);
            configure(stretch, scenario.name);
            auto start = std::chrono::steady_clock::now();
            if (scenario.exact) {
                stretch.exact(input, scenario.inputFrames, output, scenario.outputFrames);
            } else {
                stretch.process(input, scenario.inputFrames, output, scenario.outputFrames);
            }
            auto end = std::chrono::steady_clock::now();
            timings.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        }
        std::sort(timings.begin(), timings.end());
        double median = timings[timings.size()/2];
        double audioSeconds = double(scenario.outputFrames)/sampleRate;
        std::printf("%s,cpp,%.3f,%.2f,%.9e\n", scenario.name, median,
                    audioSeconds/(median/1000), checksum(output));
    }
}
