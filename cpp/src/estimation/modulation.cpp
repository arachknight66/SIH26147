// Modulation decision from statistics that do not need a locked carrier.
//
// The decision asks four questions in turn:
//  1. Does the envelope depend on where in the symbol it is sampled? Shaped PSK
//     and QAM say yes; frequency modulation and offset QPSK say no.
//  2. Is the symbol sequence unpredictable, as data must be? A sum of tones or a
//     repeated block is not.
//  3. For PSK and QAM: which rings do the symbol amplitudes lie on, and which
//     power of the symbols produces a carrier line?
//  4. Otherwise: does the phase advance per symbol fall on equally spaced levels?
#include "sih/estimation/modulation.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <utility>

#include "symbol_sampler.hpp"

namespace sih::estimation {
namespace {

using detail::Complex;
using detail::Fft;
using detail::pi;
using detail::fit_levels;
using detail::kurtosis;
using detail::LevelFit;
using detail::longest_burst;
using detail::minimum_symbols;
using detail::phase_track;
using detail::SymbolSampler;
using detail::timing_steps;

constexpr std::size_t carrier_block = 256U;

// Additive noise shrinks (2 - kurtosis) by one common factor at every timing
// phase, so the ratio of its smallest to its largest value is free of noise.
constexpr double steady_envelope_ratio = 0.75;
// The envelope alone settles the question outside these limits. Unshaped PSK also
// has a nearly steady envelope, so between them the phase decides: PSK stands
// still in the middle of a symbol, FSK keeps turning.
constexpr double clearly_varying_envelope = 0.62;
constexpr double clearly_steady_envelope = 0.90;
constexpr double still_phase = 0.38;
constexpr double turning_phase = 0.62;
// Complex Gaussian noise has kurtosis 2; no usable signal comes this close.
constexpr double gaussian_kurtosis = 1.6;
constexpr double predictable_symbols = 0.8;
constexpr double predictable_frequency = 0.65;
constexpr double symbol_carrier_line = 0.6;
// Heavy noise smears one ring until many rings describe it slightly better. True
// QAM beats a single ring by more than this many nats per symbol even at 5 dB.
constexpr double qam_advantage = 0.10;
// Below this fitted level the 256-QAM rings are indistinguishable from blurred
// 16-QAM or 64-QAM, so the order stays open.
constexpr double qam_order_snr_db = 18.0;

// exp(-x) I0(x), from Abramowitz and Stegun 9.8.1 and 9.8.2.
double scaled_bessel(const double x) {
    if (x < 3.75) {
        const double t = (x / 3.75) * (x / 3.75);
        return std::exp(-x) * (1.0 + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 +
               t * (0.2659732 + t * (0.0360768 + t * 0.0045813))))));
    }
    const double t = 3.75 / x;
    return (0.39894228 + t * (0.01328592 + t * (0.00225319 + t * (-0.00157565 + t * (0.00916281 +
           t * (-0.02057706 + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377)))))))) / std::sqrt(x);
}

// Intersymbol interference and noise both push symbols towards a Gaussian, so
// the receive filter and timing that suit the signal give the lowest kurtosis.
// Mean height of the strongest line in the given power of the symbols, over
// short blocks so that a drifting carrier does not smear it. 1 is a pure line.
double carrier_line(const std::vector<Complex>& symbols, const unsigned power,
                    const std::size_t longest = carrier_block) {
    const std::size_t block = std::min(longest, std::bit_floor(symbols.size()));
    const std::size_t blocks = symbols.size() / block;
    const Fft fft(4U * block);
    double total = 0.0;
    std::vector<Complex> values(4U * block);
    for (std::size_t index = 0; index < blocks; ++index) {
        std::fill(values.begin(), values.end(), Complex{0.0, 0.0});
        for (std::size_t offset = 0; offset < block; ++offset) {
            const auto symbol = symbols[index * block + offset];
            if (std::norm(symbol) > 0.0) values[offset] = std::polar(1.0, std::arg(symbol) * power);
        }
        fft.forward(values);
        double peak = 0.0;
        for (const auto value : values) peak = std::max(peak, std::norm(value));
        total += std::sqrt(peak) / static_cast<double>(block);
    }
    return total / static_cast<double>(blocks);
}

// Largest normalized autocorrelation away from zero lag.
double predictability(const std::vector<Complex>& values) {
    const std::size_t count = values.size();
    const auto mean = std::accumulate(values.begin(), values.end(), Complex{0.0, 0.0}) / static_cast<double>(count);
    std::vector<Complex> work(std::bit_ceil(2U * count), {0.0, 0.0});
    for (std::size_t index = 0; index < count; ++index) work[index] = values[index] - mean;
    const Fft fft(work.size());
    fft.forward(work);
    for (auto& value : work) value = std::norm(value);
    fft.forward(work);
    const double zero = std::abs(work[0]) / static_cast<double>(count);
    double peak = 0.0;
    for (std::size_t lag = 1; lag < count / 2U; ++lag) {
        peak = std::max(peak, std::abs(work[lag]) / static_cast<double>(count - lag));
    }
    return zero > 0.0 ? peak / zero : 0.0;
}

// Mean log-likelihood of the symbol amplitudes for a square constellation with
// the given side (side 1 is PSK), at its best-fitting noise level. Amplitudes
// around a ring follow a Rice distribution whatever the carrier phase does.
// Tones and repeated blocks carry no symbols: they predict themselves.
bool deterministic(const std::vector<Complex>& symbols) {
    return predictability(symbols) > predictable_symbols || carrier_line(symbols, 1U) > symbol_carrier_line;
}

struct PowerLine {
    bool present{false};
    double excess{0.0};  // height above what random phases give, as a share of a pure line
};

// Long blocks find a weak line, short ones survive a drifting carrier. Random
// phases give 0.165 on 256 symbols and 0.294 +- 0.031 / sqrt(blocks) on 64.
PowerLine power_line(const std::vector<Complex>& symbols, const unsigned power, const double long_threshold) {
    const double steady = carrier_line(symbols, power);
    const double drifting = carrier_line(symbols, power, 64U);
    const double blocks = std::max(1.0, std::floor(static_cast<double>(symbols.size()) / 64.0));
    return {(symbols.size() >= carrier_block && steady > long_threshold) || drifting > 0.294 + 0.155 / std::sqrt(blocks),
            std::max((steady - 0.165) / 0.835, (drifting - 0.294) / 0.706)};
}

struct RingFit {
    double likelihood{-std::numeric_limits<double>::infinity()};
    double snr_db{0.0};
};

RingFit ring_fit(const std::vector<Complex>& symbols, const unsigned side) {
    std::vector<std::pair<double, double>> rings;
    double power = 0.0;
    for (unsigned row = 0; row < side; ++row) {
        for (unsigned column = 0; column < side; ++column) {
            const double x = 2.0 * column - side + 1.0;
            const double y = 2.0 * row - side + 1.0;
            const double radius = side == 1U ? 1.0 : std::hypot(x, y);
            power += radius * radius;
            const auto same = std::find_if(rings.begin(), rings.end(), [&](const auto& ring) { return std::abs(ring.first - radius) < 1e-6; });
            if (same == rings.end()) rings.emplace_back(radius, 1.0); else same->second += 1.0;
        }
    }
    const double points = static_cast<double>(side) * side;
    for (auto& ring : rings) { ring.first /= std::sqrt(power / points); ring.second /= points; }

    double mean_power = 0.0;
    for (const auto symbol : symbols) mean_power += std::norm(symbol);
    mean_power /= static_cast<double>(symbols.size());
    const std::size_t used = std::min<std::size_t>(1000U, symbols.size());
    RingFit best;
    for (double snr_db = 4.0; snr_db < 34.0; snr_db += 2.0) {
        const double noise = std::pow(10.0, -snr_db / 10.0);
        const double scale = std::sqrt((1.0 + noise) / mean_power);
        double total = 0.0;
        for (std::size_t index = 0; index < used; ++index) {
            const double radius = scale * std::abs(symbols[index * symbols.size() / used]);
            double likelihood = 0.0;
            for (const auto& [ring, weight] : rings) {
                const double distance = (radius - ring) * (radius - ring) / noise;
                if (distance < 40.0) likelihood += weight * std::exp(-distance) * scaled_bessel(2.0 * radius * ring / noise);
            }
            total += std::log(likelihood * 2.0 * radius / noise + 1e-6);
        }
        const double likelihood = total / static_cast<double>(used);
        if (likelihood > best.likelihood) best = {likelihood, snr_db};
    }
    return best;
}

double softened(const double margin) { return 1.0 / (1.0 + std::exp(-margin)); }

std::vector<Complex> clearest_symbols(const SymbolSampler& sampler) {
    std::vector<Complex> best;
    double lowest = std::numeric_limits<double>::infinity();
    for (const auto& filter : detail::receive_filters()) {
        const auto signal = sampler.shape(filter);
        for (std::size_t step = 0; step < timing_steps; ++step) {
            auto symbols = sampler.at(signal, static_cast<double>(step) / timing_steps);
            const double value = kurtosis(symbols);
            if (value < lowest) { lowest = value; best = std::move(symbols); }
        }
    }
    return best;
}

ModulationCandidate candidate(std::string label, std::string family, const double score, const double error,
                              std::vector<std::string> evidence) {
    return {std::move(label), std::move(family), std::clamp(score, 0.0, 1.0), InferenceStatus::candidate,
            error, 0.0, std::move(evidence), {}};
}

std::vector<ModulationCandidate> linear_candidates(const std::vector<Complex>& symbols, const double kurtosis_value) {
    if (deterministic(symbols)) return {};
    constexpr std::array<unsigned, 4> sides{1U, 4U, 8U, 16U};
    std::array<double, 4> weight{};
    std::array<double, 4> level{};
    for (std::size_t index = 0; index < sides.size(); ++index) {
        const auto fit = ring_fit(symbols, sides[index]);
        weight[index] = fit.likelihood;
        level[index] = fit.snr_db;
    }
    const auto second = power_line(symbols, 2U, 0.25);
    const auto fourth = power_line(symbols, 4U, 0.24);
    const auto eighth = power_line(symbols, 8U, 0.21);
    const double advantage = *std::max_element(weight.begin() + 1, weight.end()) - weight[0];
    if (advantage > 0.0 && advantage < qam_advantage) {
        // The rings alone cannot tell; a carrier line in a power of the symbols can.
        if (!second.present && !fourth.present && !eighth.present) return {};
        weight[0] += 2.0 * qam_advantage;
    }
    const double best = *std::max_element(weight.begin(), weight.end());
    // Residual interference makes the model approximate, so each symbol counts for
    // a tenth of its nominal evidence.
    const double evidence_scale = 0.1 * static_cast<double>(std::min<std::size_t>(1000U, symbols.size()));
    double total = 0.0;
    for (auto& value : weight) { value = std::exp(evidence_scale * (value - best)); total += value; }
    for (auto& value : weight) value /= total;
    if (weight[3] >= std::max(weight[1], weight[2]) && level[3] < qam_order_snr_db)
        weight[2] = std::max(weight[2], 0.96 * weight[3]);

    const std::vector<std::string> evidence{"amplitude rings at the symbol instants", "carrier line in powers of the symbols"};
    // Squaring true BPSK gives the strongest line. A weaker one next to a stronger
    // fourth-power line is QPSK with a BPSK preamble.
    std::array<double, 3> order{0.1, 0.97, 1.0};
    if (second.present && second.excess >= 0.9 * fourth.excess) order = {1.0, 0.1, 0.05};
    else if (fourth.present) order = {0.05, 1.0, 0.1};
    else if (eighth.present) order = {0.02, 0.1, 1.0};
    // The QAM order can stay open while the family is certain, so an order is scored
    // by the weight of the whole family times its share of the best order.
    const double qam_total = weight[1] + weight[2] + weight[3];
    const double qam_best = std::max({weight[1], weight[2], weight[3], 1e-30});
    std::vector<ModulationCandidate> result;
    constexpr std::array<const char*, 3> psk{"BPSK", "QPSK", "8PSK"};
    constexpr std::array<const char*, 3> qam{"16-QAM", "64-QAM", "256-QAM"};
    for (std::size_t index = 0; index < 3U; ++index) {
        result.push_back(candidate(psk[index], "PSK", weight[0] * order[index], kurtosis_value - 1.0, evidence));
        result.push_back(candidate(qam[index], "QAM", qam_total * weight[index + 1U] / qam_best, kurtosis_value - 1.0, evidence));
    }
    return result;
}

// Mean phase change over half a symbol at the stillest timing, relative to the
// liveliest. Near 0 for PSK with square pulses, one half or more for FSK.
double phase_motion(const SymbolSampler& sampler, const std::vector<Complex>& signal) {
    const auto phase = phase_track(signal);
    double stillest = std::numeric_limits<double>::infinity();
    double liveliest = 0.0;
    std::vector<double> turn(sampler.symbols());
    const auto phase_at = [&](const double symbol) {
        const double position = (symbol + 3.0) * sampler.step();
        const auto left = static_cast<std::size_t>(position);
        const double fraction = position - static_cast<double>(left);
        return phase[left] * (1.0 - fraction) + phase[left + 1U] * fraction;
    };
    for (std::size_t step = 0; step < timing_steps; ++step) {
        const double timing = static_cast<double>(step) / timing_steps;
        for (std::size_t symbol = 0; symbol < turn.size(); ++symbol)
            turn[symbol] = phase_at(static_cast<double>(symbol) + timing + 0.25) - phase_at(static_cast<double>(symbol) + timing - 0.25);
        const double carrier = detail::median(turn);
        double total = 0.0;
        for (const double value : turn) total += std::min(std::abs(value - carrier), 0.5);
        stillest = std::min(stillest, total);
        liveliest = std::max(liveliest, total);
    }
    return liveliest > 0.0 ? stillest / liveliest : 0.0;
}

std::vector<ModulationCandidate> steady_candidates(
    const SymbolSampler& sampler, const std::vector<Complex>& signal, const std::vector<Complex>& symbols) {
    const auto phase = phase_track(signal);
    constexpr std::array<unsigned, 3> sizes{2U, 4U, 8U};
    std::array<LevelFit, 3> fits;
    std::vector<double> advance(sampler.symbols());
    for (std::size_t step = 0; step < timing_steps; ++step) {
        const auto phase_at = [&](const std::size_t symbol) {
            const double position = (static_cast<double>(symbol) + 3.0 + static_cast<double>(step) / timing_steps) * sampler.step();
            const auto left = static_cast<std::size_t>(position);
            const double fraction = position - static_cast<double>(left);
            return phase[left] * (1.0 - fraction) + phase[left + 1U] * fraction;
        };
        for (std::size_t symbol = 0; symbol < advance.size(); ++symbol) advance[symbol] = phase_at(symbol + 1U) - phase_at(symbol);
        for (std::size_t index = 0; index < sizes.size(); ++index) {
            auto fit = fit_levels(advance, sizes[index]);
            if (fit.likelihood > fits[index].likelihood) fits[index] = std::move(fit);
        }
    }
    const auto& closest = *std::min_element(fits.begin(), fits.end(),
        [](const auto& left, const auto& right) { return left.relative_error < right.relative_error; });
    const double repeat = predictability({closest.advance.begin(), closest.advance.end()});
    if (repeat > predictable_frequency) return {};

    const double width = sampler.width();
    const std::vector<std::string> evidence{"steady envelope across the symbol", "phase advance on equally spaced levels"};
    std::vector<ModulationCandidate> result;
    const auto fsk = [&](const char* label, const double limit, const double error) {
        // 0.95 for sharp levels, falling to 0.6 at the acceptance limit.
        result.push_back(candidate(label, "FSK", 0.6 + 0.35 * std::min(1.0, 2.0 * (1.0 - error / limit)), error, evidence));
    };
    const auto& two = fits[0];
    if (two.relative_error < 0.25) {
        // With a modulation index of one half, 2-FSK and MSK are the same waveform.
        // A Gaussian filter shows as a narrower band.
        const char* label = two.spacing > 0.3 && two.spacing < 0.7 ? (width < 1.09 ? "GMSK" : "MSK")
            : (width < std::min(two.spacing + 1.0, 1.95) ? "GFSK" : "2-FSK");
        fsk(label, 0.25, two.relative_error);
    } else if (fits[1].relative_error < 0.17) {
        fsk("4-FSK", 0.17, fits[1].relative_error);
    } else if (fits[2].relative_error < 0.22) {
        fsk("8-FSK", 0.22, fits[2].relative_error);
    } else if (width < 1.08 && repeat > 0.15) {
        // Strong Gaussian filtering blurs the two levels and correlates neighbors.
        fsk("GMSK", 0.35, two.relative_error);
    } else if (const double fourth = carrier_line(symbols, 4U); width < 4.0 && fourth > 0.25) {
        result.push_back(candidate("OQPSK", "PSK", 0.6 + 0.35 * softened(20.0 * (fourth - 0.32)), kurtosis(symbols) - 1.0,
            {"steady envelope across the symbol", "fourth-power carrier line", "no frequency levels"}));
    }
    return result;
}

}  // namespace

std::vector<ModulationCandidate> classify_modulation(const std::vector<Complex>& samples, const double symbol_rate) {
    if (!(symbol_rate > 0.0) || !(symbol_rate <= 1.0)) return {};
    // A few thousand symbols settle the question; more would only cost time.
    const auto limit = std::clamp(static_cast<std::size_t>(2048.0 / symbol_rate), std::size_t{8192U}, std::size_t{32768U});
    std::vector<Complex> window(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(std::min(samples.size(), limit)));
    if (window.size() < 256U) return {};
    const auto mean = std::accumulate(window.begin(), window.end(), Complex{0.0, 0.0}) / static_cast<double>(window.size());
    for (auto& value : window) value -= mean;
    const auto [begin, end] = longest_burst(window, symbol_rate);
    window = {window.begin() + static_cast<std::ptrdiff_t>(begin), window.begin() + static_cast<std::ptrdiff_t>(end)};
    const SymbolSampler sampler(window, symbol_rate);
    if (sampler.symbols() < minimum_symbols) return {};

    const double edge = std::max(sampler.width(), 0.02 / symbol_rate) * 1.15;
    const auto whole = sampler.shape([edge](const double f) { return std::clamp((0.55 * edge - f) / (0.05 * edge), 0.0, 1.0); });
    double lowest = std::numeric_limits<double>::infinity();
    double highest = 0.0;
    for (std::size_t step = 0; step < timing_steps; ++step) {
        const double value = kurtosis(sampler.at(whole, static_cast<double>(step) / timing_steps));
        lowest = std::min(lowest, value);
        highest = std::max(highest, value);
    }
    if (lowest > gaussian_kurtosis) return {};
    const auto symbols = clearest_symbols(sampler);
    const double envelope = (2.0 - highest) / (2.0 - lowest);
    bool steady = envelope >= steady_envelope_ratio;
    if (envelope > clearly_varying_envelope && envelope < clearly_steady_envelope) {
        const double motion = phase_motion(sampler, whole);
        // Beating tones also turn, so an unsteady envelope needs symbols to count as FSK.
        steady = (motion > turning_phase && (steady || !deterministic(symbols))) || (steady && motion > still_phase);
    }
    auto result = steady ? steady_candidates(sampler, whole, symbols) : linear_candidates(symbols, kurtosis(symbols));
    std::sort(result.begin(), result.end(), [](const auto& left, const auto& right) { return left.score > right.score; });
    return result;
}

}  // namespace sih::estimation
