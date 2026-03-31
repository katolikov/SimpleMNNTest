#include "MNNInference.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>

// ── Weak stub for ENNexecuteModel ──────────────────────────────────
// If libENN.so is not linked the stub is used so the binary still runs.
extern "C" __attribute__((weak)) int ENNexecuteModel() {
    // No-op placeholder – replace with real ENN library.
    return 0;
}

// ═══════════════════════════════════════════════════════════════════
// Destructor
// ═══════════════════════════════════════════════════════════════════

MNNInference::~MNNInference() {
    if (interpreter_) {
        deinit();
    }
}

// ═══════════════════════════════════════════════════════════════════
// init
// ═══════════════════════════════════════════════════════════════════

bool MNNInference::init(const std::string& modelPath) {
    auto t0 = Clock::now();

    // ── Create interpreter from .mnn model ─────────────────────────
    interpreter_ = MNN::Interpreter::createFromFile(modelPath.c_str());
    if (!interpreter_) {
        std::cerr << "[ERROR] Failed to load model: " << modelPath << "\n";
        return false;
    }

    // ── Backend configuration (hardcoded) ──────────────────────────
    backendConfig_.precision = MNN::BackendConfig::Precision_Low;
    backendConfig_.memory    = MNN::BackendConfig::Memory_High;
    backendConfig_.power     = MNN::BackendConfig::Power_High;

    // ── Schedule configuration ─────────────────────────────────────
    scheduleConfig_.type      = MNN_FORWARD_OPENCL;
    scheduleConfig_.backupType = MNN_FORWARD_CPU;
    scheduleConfig_.backendConfig = &backendConfig_;

    // GPU tuning mode: TUNING_HEAVY | MEMORY_BUFFER
    // MNN encodes GPU modes as bit-flags in numThread for GPU backends.
    // Bit definitions (from MNN source):
    //   TUNING_HEAVY = 1 << 3  (8)
    //   MEMORY_BUFFER = 1 << 2 (4)
    scheduleConfig_.numThread = (1 << 3) | (1 << 2); // 12

    // ── Create session ─────────────────────────────────────────────
    session_ = interpreter_->createSession(scheduleConfig_);
    if (!session_) {
        std::cerr << "[ERROR] Failed to create MNN session.\n";
        return false;
    }

    auto t1 = Clock::now();
    initTime_ = std::chrono::duration_cast<Ms>(t1 - t0).count();

    std::cout << "[INFO] Model loaded and session created ("
              << initTime_ << " ms)\n";
    return true;
}

// ═══════════════════════════════════════════════════════════════════
// fillInputTensors
// ═══════════════════════════════════════════════════════════════════

void MNNInference::fillInputTensors() {
    auto inputs = interpreter_->getSessionInputAll(session_);

    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    for (auto& [name, tensor] : inputs) {
        // Create a host tensor with the same shape to stage data.
        MNN::Tensor hostTensor(tensor, MNN::Tensor::CAFFE);
        auto* data = hostTensor.host<float>();
        const int count = hostTensor.elementSize();

        for (int i = 0; i < count; ++i) {
            data[i] = dist(rng);
        }

        tensor->copyFromHostTensor(&hostTensor);
    }
}

// ═══════════════════════════════════════════════════════════════════
// infer  (single pass)
// ═══════════════════════════════════════════════════════════════════

std::pair<double, double> MNNInference::infer() {
    // ── MNN inference ──────────────────────────────────────────────
    auto t0 = Clock::now();
    interpreter_->runSession(session_);

    // Wait for async GPU execution (OpenCL) to finish before timing.
    auto outputs = interpreter_->getSessionOutputAll(session_);
    for (auto& [name, tensor] : outputs) {
        tensor->wait(MNN::Tensor::MAP_TENSOR_READ, true);
    }
    auto t1 = Clock::now();

    // ── ENN inference (immediately after MNN) ──────────────────────
    auto t2 = Clock::now();
    ENNexecuteModel();
    auto t3 = Clock::now();

    double mnnMs = std::chrono::duration_cast<Ms>(t1 - t0).count();
    double ennMs = std::chrono::duration_cast<Ms>(t3 - t2).count();
    return {mnnMs, ennMs};
}

// ═══════════════════════════════════════════════════════════════════
// run
// ═══════════════════════════════════════════════════════════════════

void MNNInference::run(int numFrames) {
    if (!interpreter_ || !session_) {
        std::cerr << "[ERROR] Call init() before run().\n";
        return;
    }

    frameCount_ = numFrames;

    // ── Warm-up ────────────────────────────────────────────────────
    {
        std::cout << "[INFO] Running warm-up inference …\n";
        auto tw0 = Clock::now();

        auto tf0 = Clock::now();
        fillInputTensors();
        auto tf1 = Clock::now();
        warmupFillTime_ = std::chrono::duration_cast<Ms>(tf1 - tf0).count();

        infer(); // discard timings – warm-up only

        auto tw1 = Clock::now();
        warmupTime_ = std::chrono::duration_cast<Ms>(tw1 - tw0).count();
        std::cout << "[INFO] Warm-up done (" << warmupTime_ << " ms)\n";
    }

    // ── Multi-frame loop ───────────────────────────────────────────
    {
        std::cout << "[INFO] Running " << numFrames << " frame(s) …\n";
        auto tr0 = Clock::now();

        mnnInferenceTimes_.reserve(numFrames);
        ennTimes_.reserve(numFrames);
        fillTimes_.reserve(numFrames);

        for (int i = 0; i < numFrames; ++i) {
            // Fill inputs
            auto tf0 = Clock::now();
            fillInputTensors();
            auto tf1 = Clock::now();
            fillTimes_.push_back(
                std::chrono::duration_cast<Ms>(tf1 - tf0).count());

            // Inference
            auto [mnnMs, ennMs] = infer();
            mnnInferenceTimes_.push_back(mnnMs);
            ennTimes_.push_back(ennMs);
        }

        auto tr1 = Clock::now();
        totalRunTime_ = std::chrono::duration_cast<Ms>(tr1 - tr0).count();
        std::cout << "[INFO] Multi-frame run done ("
                  << totalRunTime_ << " ms)\n";
    }
}

// ═══════════════════════════════════════════════════════════════════
// deinit
// ═══════════════════════════════════════════════════════════════════

void MNNInference::deinit() {
    auto t0 = Clock::now();

    if (interpreter_ && session_) {
        interpreter_->releaseSession(session_);
        session_ = nullptr;
    }
    if (interpreter_) {
        delete interpreter_;
        interpreter_ = nullptr;
    }

    auto t1 = Clock::now();
    deinitTime_ = std::chrono::duration_cast<Ms>(t1 - t0).count();
    std::cout << "[INFO] Resources released (" << deinitTime_ << " ms)\n";
}

// ═══════════════════════════════════════════════════════════════════
// printReport
// ═══════════════════════════════════════════════════════════════════

void MNNInference::printReport() const {
    // Helper: compute average of a vector.
    auto avg = [](const std::vector<double>& v) -> double {
        if (v.empty()) return 0.0;
        return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    };

    double avgMnn  = avg(mnnInferenceTimes_);
    double avgEnn  = avg(ennTimes_);
    double avgFill = avg(fillTimes_);

    // ── Build table ────────────────────────────────────────────────
    const int kLabelW = 36;
    const int kValueW = 14;
    const int kTotal  = kLabelW + kValueW + 5; // "| " + " | " + " |"

    auto sep = [&]() {
        std::cout << "+" << std::string(kLabelW + 2, '-')
                  << "+" << std::string(kValueW + 2, '-') << "+\n";
    };

    auto row = [&](const std::string& label, double ms) {
        std::ostringstream val;
        val << std::fixed << std::setprecision(3) << ms << " ms";
        std::cout << "| " << std::left  << std::setw(kLabelW) << label
                  << " | " << std::right << std::setw(kValueW) << val.str()
                  << " |\n";
    };

    std::cout << "\n";
    sep();
    std::cout << "| " << std::left << std::setw(kLabelW)
              << "TIMING REPORT"
              << " | " << std::right << std::setw(kValueW)
              << "(ms)" << " |\n";
    sep();

    row("Total Init Time",              initTime_);
    row("Warm-up Time (total)",         warmupTime_);
    row("Warm-up Fill Time",            warmupFillTime_);
    sep();
    row("Avg Input Fill Time",          avgFill);
    row("Avg MNN Inference Time",       avgMnn);
    row("Avg ENN Inference Time",       avgEnn);
    row("Total Multi-frame Run Time",   totalRunTime_);
    row("Number of Frames",            static_cast<double>(frameCount_));
    sep();
    row("Deinit Time",                  deinitTime_);
    sep();
    std::cout << std::endl;
}

// ═══════════════════════════════════════════════════════════════════
// main
// ═══════════════════════════════════════════════════════════════════

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <model.mnn> [num_frames=10]\n";
        return 1;
    }

    const std::string modelPath = argv[1];
    const int numFrames = (argc >= 3) ? std::atoi(argv[2]) : 10;

    MNNInference engine;

    if (!engine.init(modelPath)) {
        return 1;
    }

    engine.run(numFrames);
    engine.deinit();
    engine.printReport();

    return 0;
}
