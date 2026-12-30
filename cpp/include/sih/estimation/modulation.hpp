#pragma once

#include <complex>
#include <vector>

#include "sih/estimation/analysis.hpp"

namespace sih::estimation {

// Rank modulation candidates for a complex signal with a known symbol rate in
// symbols per sample. Scores are relative evidence between 0 and 1. The list is
// empty when no supported type explains the signal.
[[nodiscard]] std::vector<ModulationCandidate> classify_modulation(
    const std::vector<std::complex<double>>& samples, double symbol_rate);

}  // namespace sih::estimation
