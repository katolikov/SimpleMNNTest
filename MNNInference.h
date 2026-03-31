#pragma once

#include <string>
#include <vector>
#include <chrono>

// MNN headers
#include <MNN/Interpreter.hpp>
#include <MNN/MNNDefine.h>
#include <MNN/Tensor.hpp>

// ENN headers (third-party)
// TODO: Replace with actual ENN header path when available
// #include "enn/enn_api.h"

/// Placeholder for the external ENN library call.
/// Link against libENN.so at build time.
extern "C" int ENNexecuteModel();

/// High-resolution clock alias for profiling.
using Clock = std::chrono::high_resolution_clock;
using Ms    = std::chrono::duration<double, std::milli>;

/**
 * MNNInference
 *
 * Standalone inference runner that loads an MNN model, configures an
 * OpenCL-backed session, fills inputs with random data, runs warm-up
 * + multi-frame inference, calls into the ENN library after each MNN
 * run, and finally prints a formatted timing report.
 */
class MNNInference {
public:
    MNNInference() = default;
    ~MNNInference();

    // ── Lifecycle ──────────────────────────────────────────────────

    /// Load model from \p modelPath and create the MNN session.
    /// Returns false on failure.
    bool init(const std::string& modelPath);

    /// Execute warm-up + \p numFrames inference iterations.
    void run(int numFrames);

    /// Release all MNN resources.
    void deinit();

    // ── Reporting ──────────────────────────────────────────────────

    /// Print the ASCII timing table to stdout.
    void printReport() const;

private:
    // ── Helpers ────────────────────────────────────────────────────

    /// Fill every input tensor of the current session with uniform
    /// random floats in [0, 1).
    void fillInputTensors();

    /// Run a single inference pass (runSession + ENNexecuteModel).
    /// Returns {mnn_ms, enn_ms}.
    std::pair<double, double> infer();

    // ── MNN handles ────────────────────────────────────────────────

    MNN::Interpreter*          interpreter_ = nullptr;
    MNN::Session*              session_     = nullptr;
    MNN::ScheduleConfig        scheduleConfig_{};
    MNN::BackendConfig         backendConfig_{};

    // ── Profiling accumulators (milliseconds) ──────────────────────

    double initTime_           = 0.0;
    double warmupTime_         = 0.0;
    double warmupFillTime_     = 0.0;
    double totalRunTime_       = 0.0;
    double deinitTime_         = 0.0;

    std::vector<double> mnnInferenceTimes_;
    std::vector<double> ennTimes_;
    std::vector<double> fillTimes_;

    int frameCount_ = 0;
};
