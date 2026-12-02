// Deterministic differential-test driver for the original C++ implementation.
// Reads planar little-endian input and writes planar little-endian output.
//
// Usage:
//   compare SCENARIO CHANNELS INPUT_SAMPLES OUTPUT_SAMPLES INPUT OUTPUT [f32|f64]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "signalsmith-stretch/signalsmith-stretch.h"

template<typename Sample>
struct OffsetInput {
    const std::vector<std::vector<Sample>> &data;
    int offset;
    struct Channel {
        const std::vector<Sample> &data;
        int offset;
        Sample operator[](int i) const { return data[i + offset]; }
    };
    Channel operator[](int c) const { return {data[c], offset}; }
};

template<typename Sample>
struct OffsetOutput {
    std::vector<std::vector<Sample>> &data;
    int offset;
    struct Channel {
        std::vector<Sample> &data;
        int offset;
        Sample &operator[](int i) const { return data[i + offset]; }
    };
    Channel operator[](int c) const { return {data[c], offset}; }
};

template<typename Sample>
static std::vector<Sample> readRaw(const char *path, size_t samples) {
    std::vector<Sample> data(samples);
    FILE *f = std::fopen(path, "rb");
    if (!f) std::exit(2);
    if (std::fread(data.data(), sizeof(Sample), samples, f) != samples) std::exit(3);
    std::fclose(f);
    return data;
}

template<typename Sample>
static void writeRaw(const char *path, const std::vector<std::vector<Sample>> &data) {
    FILE *f = std::fopen(path, "wb");
    if (!f) std::exit(4);
    for (const auto &channel : data) {
        if (std::fwrite(channel.data(), sizeof(Sample), channel.size(), f) != channel.size()) std::exit(5);
    }
    std::fclose(f);
}

template<typename Sample>
static int run(const std::string &scenario, int channels, int inputSamples,
               int outputSamples, const char *inputPath, const char *outputPath) {
    auto flat = readRaw<Sample>(inputPath, size_t(channels) * inputSamples);
    std::vector<std::vector<Sample>> input(channels, std::vector<Sample>(inputSamples));
    std::vector<std::vector<Sample>> output(channels, std::vector<Sample>(outputSamples, Sample(0)));
    for (int c = 0; c < channels; ++c) {
        std::memcpy(input[c].data(), flat.data() + size_t(c) * inputSamples,
                    sizeof(Sample) * inputSamples);
    }

    signalsmith::stretch::SignalsmithStretch<Sample> stretch(1234);
    const Sample rate = Sample(48000);
    bool standard = scenario == "identity" || scenario == "pitch"
        || scenario == "pitch_down" || scenario == "formant"
        || scenario == "formant_auto" || scenario == "custom"
        || scenario == "split" || scenario == "process_stretch"
        || scenario == "seek" || scenario == "exact"
        || scenario == "high_stretch" || scenario == "silence"
        || scenario == "flush" || scenario == "output_seek_flush"
        || scenario == "exact_steps" || scenario == "streaming";

    if (scenario == "custom_config") {
        stretch.configure(channels, 1001, 250, false);
        stretch.setTransposeSemitones(Sample(3));
        stretch.process(input, inputSamples, output, outputSamples);
    } else if (standard) {
        stretch.presetDefault(channels, rate, scenario == "split");
        if (scenario == "pitch") stretch.setTransposeSemitones(Sample(4), Sample(8000) / rate);
        if (scenario == "pitch_down") stretch.setTransposeSemitones(Sample(-7));
        if (scenario == "formant") {
            stretch.setTransposeSemitones(Sample(3));
            stretch.setFormantSemitones(Sample(5), true);
            stretch.setFormantBase(Sample(200) / rate);
        }
        if (scenario == "formant_auto") {
            stretch.setTransposeSemitones(Sample(-2), Sample(0.1));
            stretch.setFormantSemitones(Sample(-4), true);
            stretch.setFormantBase(Sample(0));
        }
        if (scenario == "custom") {
            stretch.setFreqMap([](Sample f) { return f * Sample(1.5); });
        }
        if (scenario == "split") stretch.setTransposeSemitones(Sample(2));

        if (scenario == "seek") {
            int seekLength = stretch.seekLength();
            stretch.seek(input, seekLength, 0.8);
            OffsetInput<Sample> offset{input, seekLength};
            stretch.process(offset, inputSamples - seekLength, output, outputSamples);
        } else if (scenario == "exact") {
            if (!stretch.exact(input, inputSamples, output, outputSamples)) return 6;
        } else if (scenario == "exact_steps") {
            Sample playbackRate = Sample(inputSamples) / Sample(outputSamples);
            int seekLength = stretch.outputSeekLength(playbackRate);
            stretch.outputSeek(input, seekLength);
            int outputIndex = int(outputSamples - seekLength / playbackRate);
            OffsetInput<Sample> offsetInput{input, seekLength};
            stretch.process(offsetInput, inputSamples - seekLength, output, outputIndex);
            OffsetOutput<Sample> offsetOutput{output, outputIndex};
            stretch.flush(offsetOutput, outputSamples - outputIndex, playbackRate);
        } else if (scenario == "output_seek_flush") {
            Sample playbackRate = Sample(inputSamples) / Sample(outputSamples);
            int seekLength = stretch.outputSeekLength(playbackRate);
            stretch.outputSeek(input, seekLength);
            stretch.flush(output, outputSamples, playbackRate);
        } else if (scenario == "streaming") {
            stretch.setTransposeSemitones(Sample(7), Sample(8000)/rate);
            int chunk = 1000;
            for (int offset = 0; offset < inputSamples; offset += chunk) {
                int length = std::min(chunk, inputSamples - offset);
                OffsetInput<Sample> chunkInput{input, offset};
                OffsetOutput<Sample> chunkOutput{output, offset};
                stretch.process(chunkInput, length, chunkOutput, length);
            }
        } else if (scenario == "flush") {
            int tail = 2000;
            int processOut = outputSamples - tail;
            OffsetOutput<Sample> processOutput{output, 0};
            stretch.process(input, inputSamples, processOutput, processOut);
            OffsetOutput<Sample> tailOutput{output, processOut};
            stretch.flush(tailOutput, tail, Sample(1));
        } else {
            stretch.process(input, inputSamples, output, outputSamples);
        }
    } else if (scenario == "cheap") {
        stretch.presetCheaper(channels, rate, false);
        stretch.setTransposeFactor(Sample(1.25), Sample(0.1));
        stretch.process(input, inputSamples, output, outputSamples);
    } else {
        std::fprintf(stderr, "unknown scenario %s\n", scenario.c_str());
        return 7;
    }
    writeRaw(outputPath, output);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 7) {
        std::fprintf(stderr,
                     "usage: compare SCENARIO CHANNELS INPUT_SAMPLES OUTPUT_SAMPLES IN OUT [f32|f64]\n");
        return 1;
    }
    std::string scenario = argv[1];
    int channels = std::atoi(argv[2]);
    int inputSamples = std::atoi(argv[3]);
    int outputSamples = std::atoi(argv[4]);
    std::string type = argc > 7 ? argv[7] : "f32";
    if (type == "f64") {
        return run<double>(scenario, channels, inputSamples, outputSamples, argv[5], argv[6]);
    }
    return run<float>(scenario, channels, inputSamples, outputSamples, argv[5], argv[6]);
}