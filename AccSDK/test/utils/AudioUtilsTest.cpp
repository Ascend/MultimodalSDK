/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * MultimodalSDK is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 * -------------------------------------------------------------------------
 * Description: audio utils api test file.
 * Author: ACC SDK
 * Create: 2026
 * History: NA
 */
#include <gtest/gtest.h>
#include <sys/stat.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "acc/ErrorCode.h"
#include "acc/audio/Audio.h"
#include "acc/utils/AudioUtils.h"

using namespace Acc;
using namespace std;

namespace {

void WriteU16(std::ofstream& out, uint16_t value) { out.write(reinterpret_cast<const char*>(&value), sizeof(value)); }

void WriteU32(std::ofstream& out, uint32_t value) { out.write(reinterpret_cast<const char*>(&value), sizeof(value)); }

void WriteWav(const char* path, uint16_t channels, uint32_t sampleRate, uint16_t bitsPerSample, uint32_t dataBytes) {
    const uint16_t blockAlign = static_cast<uint16_t>(channels * bitsPerSample / 8);
    const uint32_t byteRate = sampleRate * blockAlign;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write("RIFF", 4);
    WriteU32(out, 36 + dataBytes);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    WriteU32(out, 16);
    WriteU16(out, 1);  // PCM
    WriteU16(out, channels);
    WriteU32(out, sampleRate);
    WriteU32(out, byteRate);
    WriteU16(out, blockAlign);
    WriteU16(out, bitsPerSample);
    out.write("data", 4);
    WriteU32(out, dataBytes);
    std::vector<char> data(dataBytes, 0);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    out.close();
    chmod(path, 0640);
}

class AudioUtilsTest : public testing::Test {
public:
    const char* _validAudioPath = "../../data/audios/audio_test.wav";
    const char* _invalidSuffixAudioPath = "../../data/audios/audio_test.mp3";
    const char* _nonexistentAudioPath = "../../data/audios/nonexistent.wav";
    const char* _emptyAudioPath = "../../data/audios/audio_empty.wav";
    const char* _zeroChannelPath = "zero_channel.wav";
    const char* _zeroSampleRatePath = "zero_sample_rate.wav";
    const char* _tinyRatePath = "tiny_rate.wav";
    const int _sampleRate = 16000;

protected:
    void SetUp() override {
        chmod(_validAudioPath, 0440);
        chmod(_invalidSuffixAudioPath, 0440);
        chmod(_emptyAudioPath, 0440);
    }

    void TearDown() override {
        std::remove(_zeroChannelPath);
        std::remove(_zeroSampleRatePath);
        std::remove(_tinyRatePath);
    }
};

TEST_F(AudioUtilsTest, CheckSingleAudioInputs_ShouldReturnSuccess_WhenAllChecksPass) {
    ErrorCode ret = CheckSingleAudioInputs(_validAudioPath, _sampleRate);
    EXPECT_EQ(ret, SUCCESS);
}

TEST_F(AudioUtilsTest, CheckSingleAudioInputs_ShouldReturnErr_WhenSampleRateIsNonPositive) {
    int sr = 0;
    EXPECT_EQ(CheckSingleAudioInputs(_validAudioPath, sr), ERR_INVALID_PARAM);

    sr = -16000;
    EXPECT_EQ(CheckSingleAudioInputs(_validAudioPath, sr), ERR_INVALID_PARAM);
}

TEST_F(AudioUtilsTest, CheckSingleAudioInputs_ShouldReturnErr_WhenSampleRateExceedsMax) {
    int sr = 64001;
    EXPECT_EQ(CheckSingleAudioInputs(_validAudioPath, sr), ERR_INVALID_PARAM);
}

TEST_F(AudioUtilsTest, CheckSingleAudioInputs_ShouldReturnErr_WhenPathIsNull) {
    EXPECT_EQ(CheckSingleAudioInputs(nullptr, _sampleRate), ERR_INVALID_POINTER);
}

TEST_F(AudioUtilsTest, CheckSingleAudioInputs_ShouldReturnErr_WhenFileExtensionIsNotWav) {
    EXPECT_EQ(CheckSingleAudioInputs(_invalidSuffixAudioPath, _sampleRate), ERR_INVALID_PARAM);
}

TEST_F(AudioUtilsTest, CheckSingleAudioInputs_ShouldReturnErr_WhenFileDoesNotExist) {
    EXPECT_EQ(CheckSingleAudioInputs(_nonexistentAudioPath, _sampleRate), ERR_INVALID_PARAM);
}

TEST_F(AudioUtilsTest, CheckSingleAudioInputs_ShouldReturnErr_WhenFileIsEmpty) {
    EXPECT_EQ(CheckSingleAudioInputs(_emptyAudioPath, _sampleRate), ERR_INVALID_FILE_SIZE);
}

TEST_F(AudioUtilsTest, CheckSingleAudioInputs_ShouldSucceed_WhenSrIsNullopt) {
    EXPECT_EQ(CheckSingleAudioInputs(_validAudioPath), SUCCESS);
}

TEST_F(AudioUtilsTest, AudioDecode_ShouldRejectZeroChannels) {
    WriteWav(_zeroChannelPath, 0, 8000, 16, 64);
    AudioData data;
    EXPECT_EQ(AudioDecode(_zeroChannelPath, data), ERR_INVALID_PARAM);
}

TEST_F(AudioUtilsTest, AudioDecode_ShouldRejectZeroSampleRate) {
    WriteWav(_zeroSampleRatePath, 1, 0, 16, 64);
    AudioData data;
    EXPECT_EQ(AudioDecode(_zeroSampleRatePath, data), ERR_INVALID_PARAM);
}

TEST_F(AudioUtilsTest, LoadAudioSingle_ShouldRejectExcessiveResampleOutput) {
    WriteWav(_tinyRatePath, 1, 1, 16, 8 * 1024 * 1024);
    Tensor result;
    int originalSr = 0;
    EXPECT_NE(LoadAudioSingle(_tinyRatePath, result, originalSr, 64000), SUCCESS);
}

TEST_F(AudioUtilsTest, LoadAudioBatch_ShouldRejectExcessiveResampleOutput) {
    WriteWav(_tinyRatePath, 1, 1, 16, 8 * 1024 * 1024);
    std::vector<std::string> files = {_tinyRatePath, _tinyRatePath};
    std::vector<Tensor> results;
    std::vector<int> originalSrs;
    EXPECT_NE(LoadAudioBatch(files, results, originalSrs, 64000), SUCCESS);
    EXPECT_TRUE(results.empty());
}

TEST_F(AudioUtilsTest, LoadAudioBatch_ShouldApplyPerFileBudget) {
    // 2100 source frames at 1 Hz -> about 134.4M output samples at 64 kHz.
    // For a 4-file batch the per-file budget is 128M, so the batch must reject it.
    WriteWav(_tinyRatePath, 1, 1, 16, 4200);
    std::vector<std::string> files(4, _tinyRatePath);
    std::vector<Tensor> results;
    std::vector<int> originalSrs;
    EXPECT_NE(LoadAudioBatch(files, results, originalSrs, 64000), SUCCESS);
    EXPECT_TRUE(results.empty());
}

}  // namespace

int main(int argc, char* argv[]) {
    testing::InitGoogleTest(&argc, argv);
    int ret = RUN_ALL_TESTS();
    return ret;
}
