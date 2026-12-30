// Symbol recovery that follows a drifting clock and carrier over a whole window.
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace sih::receiver::detail {

struct TrackedSymbols {
    bool found{false};
    std::vector<std::complex<double>> symbols;  // unit mean power of the constellation
    std::vector<double> offsets;                // symbol centers, in input samples
    double carrier{0.0};                        // mean, in cycles per sample
    double error{1.0};                          // mean squared distance to the nearest point
};

// `order` is the rotational symmetry of the constellation. With `staggered`, the
// imaginary part is taken half a symbol after the real part. `reference` is a known
// carrier in cycles per sample; it settles which of the possible carriers is meant.
[[nodiscard]] TrackedSymbols track_linear(
    const std::vector<std::complex<double>>& samples, double samples_per_symbol,
    const std::vector<std::complex<double>>& points, unsigned order, bool staggered,
    std::optional<double> reference = std::nullopt);

struct TrackedTones {
    bool found{false};
    std::vector<unsigned> decisions;     // 0 is the lowest tone
    std::vector<double> frequencies;     // cycles per sample, always nearest to the decided tone
    std::vector<std::vector<double>> magnitudes;  // correlation with each tone
    std::vector<double> centers;         // tone frequencies, in cycles per sample
    std::vector<double> offsets;         // symbol starts, in input samples
    double error{0.0};                   // mean squared frequency error
    double reliability{0.0};             // 1 without noise: margin of the best tone over the next
    double noise{1.0};
};

[[nodiscard]] TrackedTones track_tones(
    const std::vector<std::complex<double>>& samples, double samples_per_symbol, unsigned states);

struct TrackedPhase {
    bool found{false};
    std::vector<std::uint8_t> decisions;  // 1 raises the phase
    std::vector<double> llrs;             // positive for a 1
    std::vector<double> offsets;          // symbol starts, in input samples
    double index{0.0};                    // phase gained by one symbol, in half turns
    double carrier{0.0};                  // mean, in cycles per sample
    double coherence{0.0};                // 1 without noise: how well the decided waveform explains the samples
    double snr{0.0};                      // energy per symbol over noise density
};

// Two-level frequency modulation with any smooth pulse. Neighboring symbols overlap, so the
// decision is made on the whole phase path instead of one symbol at a time. `first` gives
// the timing and a first set of decisions, from which the pulse is measured.
[[nodiscard]] TrackedPhase track_phase_path(
    const std::vector<std::complex<double>>& samples, double samples_per_symbol, const TrackedTones& first);

}  // namespace sih::receiver::detail
