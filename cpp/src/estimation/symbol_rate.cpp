// Symbol-rate estimation from cyclostationary spectral lines.
//
// A digital signal looks random, but its statistics repeat once per symbol. A
// nonlinear function of the signal therefore holds a spectral line at the
// symbol rate. Over N samples that line is about 1/N wide, so the search must be
// at least that fine. An FFT of the whole window gives such a grid at low cost;
// a fixed grid steps over the line once the window is long.
#include "sih/estimation/symbol_rate.hpp"

#include "spectral_tools.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numeric>
#include <utility>

namespace sih::estimation {
namespace {

using detail::Complex;
using detail::Fft;
using detail::hann;
using detail::median;
using detail::pi;
using Band = detail::Band;

// Weaker lines are accepted only at exact fractions of an accepted line.
constexpr double subharmonic_threshold = 4.5;
constexpr double subharmonic_ratio = 0.2;
// |y|^2 of a signal of bandwidth B has no content above B. The filtered band is
// 10% wider than the measured one, hence the small margins on either side.
constexpr double square_support = 0.95;
constexpr double fourth_support = 1.8;
constexpr double beyond_band = 1.12;
constexpr double staggered_pair = 0.8;

// Isolate the occupied band at zero frequency and double the sample rate, so
// that squared and fourth-power terms do not alias.
std::vector<Complex> isolate(const std::vector<Complex>& samples, const Band& band) {
    const std::size_t size = std::bit_ceil(samples.size());
    std::vector<Complex> spectrum(samples);
    spectrum.resize(size, {0.0, 0.0});
    Fft(size).forward(spectrum);
    const auto shift = static_cast<std::ptrdiff_t>(std::llround(band.center * static_cast<double>(size)));
    std::vector<Complex> wide(2U * size, {0.0, 0.0});
    const auto half = static_cast<std::ptrdiff_t>(size / 2U);
    for (std::ptrdiff_t bin = -half; bin < half; ++bin) {
        const double distance = std::abs(static_cast<double>(bin)) / static_cast<double>(size);
        const double gain = std::clamp((0.55 * band.width - distance) / (0.05 * band.width), 0.0, 1.0);
        if (gain <= 0.0) continue;
        const auto source = static_cast<std::size_t>(bin + shift + 2 * static_cast<std::ptrdiff_t>(size)) % size;
        // Conjugating before a forward transform yields the conjugate inverse.
        wide[static_cast<std::size_t>(bin + 2 * static_cast<std::ptrdiff_t>(size)) % (2U * size)] =
            std::conj(spectrum[source]) * gain;
    }
    Fft(2U * size).forward(wide);
    wide.resize(2U * samples.size());
    double power = 0.0;
    for (auto& value : wide) { value = std::conj(value); power += std::norm(value); }
    const double scale = power > 0.0 ? 1.0 / std::sqrt(power / static_cast<double>(wide.size())) : 0.0;
    for (auto& value : wide) value *= scale;
    return wide;
}

// Divide by the local noise level, interpolated between block medians.
void whiten(std::vector<double>& magnitude, const std::size_t blocks) {
    const std::size_t length = magnitude.size() / blocks;
    if (length == 0U) return;
    std::vector<double> level(blocks);
    for (std::size_t block = 0; block < blocks; ++block) {
        const auto begin = magnitude.begin() + static_cast<std::ptrdiff_t>(block * length);
        level[block] = median({begin, begin + static_cast<std::ptrdiff_t>(length)});
    }
    for (std::size_t index = 0; index < magnitude.size(); ++index) {
        const double position = std::clamp(static_cast<double>(index) / static_cast<double>(length) - 0.5,
                                           0.0, static_cast<double>(blocks - 1U));
        const auto left = std::min(static_cast<std::size_t>(position), blocks - 2U);
        const double fraction = position - static_cast<double>(left);
        magnitude[index] /= std::max(level[left] * (1.0 - fraction) + level[left + 1U] * fraction, 1e-30);
    }
}

class LineSearch {
public:
    LineSearch(const std::vector<Complex>& samples, const Band& band, const double lowest)
        : signal_(isolate(samples, band)), size_(2U * std::bit_ceil(signal_.size())), fft_(size_),
          first_(static_cast<std::size_t>(0.95 * lowest * static_cast<double>(size_) / 2.0)),
          combined_(size_ / 2U - first_, 0.0) {
        std::vector<double> envelope(signal_.size());
        std::vector<double> fourth(signal_.size());
        for (std::size_t index = 0; index < signal_.size(); ++index) {
            envelope[index] = std::norm(signal_[index]);
            fourth[index] = envelope[index] * envelope[index];
        }
        add_pair(envelope, square_support * band.width, fourth, fourth_support * band.width, true);
        auto short_lag = frequency_change(2U);
        auto middle_lag = frequency_change(4U);
        add_pair(short_lag, 1.0, middle_lag, 1.0, false);
        auto long_lag = frequency_change(8U);
        std::vector<double> step(signal_.size(), 0.0);
        for (std::size_t index = 2; index < signal_.size(); ++index) step[index] = std::norm(signal_[index] - signal_[index - 2U]);
        // The squared step is quadratic too, so it has the same support as |y|^2.
        add_pair(long_lag, 1.0, step, square_support * band.width, false);
    }

    struct Line { double frequency{0.0}; double significance{0.0}; };

    [[nodiscard]] double frequency(const std::size_t index) const {
        return 2.0 * static_cast<double>(first_ + index) / static_cast<double>(size_);
    }

    [[nodiscard]] const std::vector<double>& spectrum() const { return combined_; }

    [[nodiscard]] Line strongest(const std::vector<double>& values, const double low, const double high) const {
        std::size_t best = 0;
        double peak = 0.0;
        for (std::size_t index = 0; index < values.size(); ++index) {
            const double at = frequency(index);
            if (at >= low && at <= high && values[index] > peak) { peak = values[index]; best = index; }
        }
        double offset = 0.0;
        if (best > 0U && best + 1U < values.size()) {
            const double curvature = values[best - 1U] - 2.0 * values[best] + values[best + 1U];
            if (curvature < 0.0) offset = std::clamp(0.5 * (values[best - 1U] - values[best + 1U]) / curvature, -0.5, 0.5);
        }
        return {frequency(best) + 2.0 * offset / static_cast<double>(size_), peak};
    }

    [[nodiscard]] Line fourth_power(const double low) const { return strongest(fourth_, low, 1.0); }

    // MSK-like and staggered signals show two lines in y^2, separated by a
    // multiple of the symbol rate. The smaller of the two decides.
    [[nodiscard]] Line conjugate_pair() const {
        std::vector<Complex> values(size_, {0.0, 0.0});
        Complex mean{0.0, 0.0};
        for (const auto value : signal_) mean += value * value;
        mean /= static_cast<double>(signal_.size());
        for (std::size_t index = 0; index < signal_.size(); ++index) {
            values[index] = (signal_[index] * signal_[index] - mean) * hann(index, signal_.size());
        }
        fft_.forward(values);
        std::vector<double> magnitude(size_);
        for (std::size_t index = 0; index < size_; ++index) magnitude[(index + size_ / 2U) % size_] = std::abs(values[index]);
        whiten(magnitude, 96U);
        const auto one = static_cast<std::size_t>(std::max_element(magnitude.begin(), magnitude.end()) - magnitude.begin());
        const double first_peak = magnitude[one];
        const std::size_t begin = one > 8U ? one - 8U : 0U;
        for (std::size_t index = begin; index < std::min(size_, one + 9U); ++index) magnitude[index] = 0.0;
        const auto two = static_cast<std::size_t>(std::max_element(magnitude.begin(), magnitude.end()) - magnitude.begin());
        const double separation = std::abs(static_cast<double>(one) - static_cast<double>(two));
        return {2.0 * separation / static_cast<double>(size_), std::min(first_peak, magnitude[two])};
    }

private:
    // Squared change of instantaneous frequency across two adjacent lags.
    [[nodiscard]] std::vector<double> frequency_change(const std::size_t lag) const {
        std::vector<double> result(signal_.size(), 0.0);
        for (std::size_t index = 2U * lag; index < signal_.size(); ++index) {
            const auto late = signal_[index] * std::conj(signal_[index - lag]);
            const auto early = signal_[index - lag] * std::conj(signal_[index - 2U * lag]);
            const double change = std::arg(late * std::conj(early));
            result[index] = change * change;
        }
        return result;
    }

    // Two real features share one complex transform.
    void add_pair(const std::vector<double>& left, const double left_limit,
                  const std::vector<double>& right, const double right_limit, const bool keep_right) {
        const double count = static_cast<double>(left.size());
        const double left_mean = std::accumulate(left.begin(), left.end(), 0.0) / count;
        const double right_mean = std::accumulate(right.begin(), right.end(), 0.0) / count;
        std::vector<Complex> values(size_, {0.0, 0.0});
        for (std::size_t index = 0; index < left.size(); ++index) {
            values[index] = Complex{left[index] - left_mean, right[index] - right_mean} * hann(index, left.size());
        }
        fft_.forward(values);
        std::array<std::vector<double>, 2> magnitude{std::vector<double>(combined_.size()), std::vector<double>(combined_.size())};
        for (std::size_t index = 0; index < combined_.size(); ++index) {
            const auto positive = values[first_ + index];
            const auto negative = std::conj(values[(size_ - first_ - index) % size_]);
            magnitude[0][index] = std::abs(positive + negative) / 2.0;
            magnitude[1][index] = std::abs(positive - negative) / 2.0;
        }
        const std::array<double, 2> limits{left_limit, right_limit};
        for (std::size_t part = 0; part < 2U; ++part) {
            whiten(magnitude[part], 48U);
            for (std::size_t index = 0; index < combined_.size(); ++index) {
                if (frequency(index) > limits[part]) magnitude[part][index] = 0.0;
                combined_[index] = std::max(combined_[index], magnitude[part][index]);
            }
        }
        if (keep_right) fourth_ = std::move(magnitude[1]);
    }

    std::vector<Complex> signal_;
    std::size_t size_;
    Fft fft_;
    std::size_t first_;
    std::vector<double> combined_;
    std::vector<double> fourth_;
};

}  // namespace

std::vector<RateCandidate> estimate_symbol_rates(
    const std::vector<Complex>& samples, const AnalysisConfig& config) {
    if (samples.size() < 256U || !(config.minimum_samples_per_symbol > 0.0) ||
        config.maximum_samples_per_symbol < config.minimum_samples_per_symbol) return {};
    const double lowest = 0.98 / config.maximum_samples_per_symbol;
    const double highest = std::min(1.0, 1.02 / config.minimum_samples_per_symbol);
    Band band = detail::occupied_band(samples, config.complex_input);
    band.width = std::min(1.0, 1.15 * std::max(band.width, 0.02));
    const LineSearch search(samples, band, lowest);
    const double tolerance = 1.0 / static_cast<double>(samples.size());
    const auto within = [&](const double value) { return value >= lowest && value <= highest; };

    const auto line = search.strongest(search.spectrum(), lowest, std::min(highest, 1.9 * band.width));
    LineSearch::Line selected{};
    if (line.significance >= rate_detection_threshold) {
        selected = line;
        // Harmonics can be stronger than the line at the symbol rate itself.
        for (unsigned divisor = 2U; line.frequency / divisor >= lowest; ++divisor) {
            const double expected = line.frequency / divisor;
            const auto lower = search.strongest(search.spectrum(), expected - tolerance, expected + tolerance);
            if (lower.significance >= std::max(subharmonic_threshold, subharmonic_ratio * line.significance)) {
                selected = {expected, lower.significance};
            }
        }
    }
    // Half-offset rails cancel the line at the symbol rate and leave one at twice
    // the rate, above the occupied band, where no unstaggered signal has any.
    if (selected.frequency == 0.0 || selected.frequency > beyond_band * band.width) {
        const auto fourth = search.fourth_power(beyond_band * band.width);
        if (fourth.significance >= rate_detection_threshold) selected = {fourth.frequency / 2.0, fourth.significance};
    }
    if (selected.frequency == 0.0) {
        const auto pair = search.conjugate_pair();
        if (pair.significance >= rate_detection_threshold) {
            const bool staggered = band.width < staggered_pair * pair.frequency;
            selected = {staggered ? pair.frequency / 2.0 : pair.frequency, pair.significance};
        }
    }
    if (!within(selected.frequency)) return {};

    std::vector<RateCandidate> result;
    const auto add = [&](const LineSearch::Line& entry) {
        result.push_back({entry.frequency, 1.0 / entry.frequency, entry.significance});
    };
    add(selected);
    std::vector<double> remaining = search.spectrum();
    while (result.size() < 5U) {
        for (std::size_t index = 0; index < remaining.size(); ++index) {
            if (std::abs(1.0 / search.frequency(index) - result.back().samples_per_symbol) < 0.35) remaining[index] = 0.0;
        }
        const auto next = search.strongest(remaining, lowest, highest);
        if (next.significance < rate_detection_threshold) break;
        add(next);
    }
    return result;
}

}  // namespace sih::estimation
