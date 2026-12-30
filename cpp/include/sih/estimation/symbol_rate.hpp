#pragma once

#include <complex>
#include <vector>

#include "sih/estimation/analysis.hpp"

namespace sih::estimation {

// A line this many times above the local median magnitude is accepted as a
// symbol-rate line. For Rayleigh noise one bin exceeds it with probability
// 2^-(5.5^2), about 1e-9.
inline constexpr double rate_detection_threshold = 5.5;

// Rank symbol-rate candidates by spectral-line significance: line magnitude
// over the local median magnitude. The first entry is the selected rate; the
// list is empty when no line clears rate_detection_threshold.
[[nodiscard]] std::vector<RateCandidate> estimate_symbol_rates(
    const std::vector<std::complex<double>>& samples, const AnalysisConfig& config);

}  // namespace sih::estimation
