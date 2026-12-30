// Symbol-spaced views of a signal, shared by the modulation decision and the receiver.
#pragma once

#include "spectral_tools.hpp"

#include <bit>
#include <functional>
#include <limits>
#include <memory>
#include <optional>

namespace sih::estimation::detail {

inline constexpr std::size_t timing_steps = 16U;
inline constexpr std::size_t minimum_symbols = 64U;

inline double kurtosis(const std::vector<Complex>& values) {
    double second = 0.0;
    double fourth = 0.0;
    for (const auto value : values) { const double power = std::norm(value); second += power; fourth += power * power; }
    return second > 0.0 ? fourth * static_cast<double>(values.size()) / (second * second) : 2.0;
}

inline double root_raised_cosine(const double frequency, const double rolloff) {
    if (frequency <= (1.0 - rolloff) / 2.0) return 1.0;
    if (frequency > (1.0 + rolloff) / 2.0) return 0.0;
    return std::cos(pi / (2.0 * rolloff) * (frequency - (1.0 - rolloff) / 2.0));
}

// The occupied band at zero frequency, ready to be filtered and interpolated.
class SymbolSampler {
public:
    SymbolSampler(const std::vector<Complex>& samples, const double rate,
                  const std::optional<double> center = std::nullopt, const std::size_t minimum_up = 1U)
        : rate_(rate), size_(std::bit_ceil(samples.size())), up_(minimum_up), spectrum_(samples) {
        const auto band = occupied_band(samples, true);
        const double middle = center.value_or(band.center);
        width_ = band.width / rate;
        spectrum_.resize(size_, {0.0, 0.0});
        Fft(size_).forward(spectrum_);
        shift_ = static_cast<std::ptrdiff_t>(std::llround(middle * static_cast<double>(size_)));
        while (static_cast<double>(up_) / rate < 8.0) up_ *= 2U;
        inverse_ = std::make_unique<Fft>(size_ * up_);
        const double available = static_cast<double>(samples.size()) * rate - 6.0;
        symbols_ = available > 0.0 ? static_cast<std::size_t>(available) : 0U;
    }

    [[nodiscard]] std::size_t symbols() const { return symbols_; }
    // Frequency that was moved to zero, in cycles per sample.
    [[nodiscard]] double center() const { return static_cast<double>(shift_) / static_cast<double>(size_); }
    [[nodiscard]] std::size_t up() const { return up_; }
    [[nodiscard]] double width() const { return width_; }
    [[nodiscard]] double step() const { return static_cast<double>(up_) / rate_; }

    // Apply a real frequency response, given in units of the symbol rate.
    [[nodiscard]] std::vector<Complex> shape(const std::function<double(double)>& response) const {
        std::vector<Complex> wide(size_ * up_, {0.0, 0.0});
        const auto half = static_cast<std::ptrdiff_t>(size_ / 2U);
        const auto size = static_cast<std::ptrdiff_t>(size_);
        const auto total = static_cast<std::ptrdiff_t>(size_ * up_);
        for (std::ptrdiff_t bin = -half; bin < half; ++bin) {
            const double gain = response(std::abs(static_cast<double>(bin)) / static_cast<double>(size_) / rate_);
            if (gain == 0.0) continue;
            wide[static_cast<std::size_t>((bin + total) % total)] =
                std::conj(spectrum_[static_cast<std::size_t>((bin + shift_ + 2 * size) % size)]) * gain;
        }
        inverse_->forward(wide);
        for (auto& value : wide) value = std::conj(value) / static_cast<double>(size_);
        return wide;
    }

    // One value per symbol. The first three symbols are skipped as filter edge.
    [[nodiscard]] std::vector<Complex> at(const std::vector<Complex>& signal, const double timing) const {
        std::vector<Complex> result(symbols_);
        for (std::size_t symbol = 0; symbol < symbols_; ++symbol) {
            const double position = (static_cast<double>(symbol) + 3.0 + timing) * step();
            const auto left = static_cast<std::size_t>(position);
            const double fraction = position - static_cast<double>(left);
            result[symbol] = signal[left] * (1.0 - fraction) + signal[left + 1U] * fraction;
        }
        return result;
    }

private:
    double rate_;
    std::size_t size_;
    std::size_t up_;
    std::vector<Complex> spectrum_;
    std::unique_ptr<Fft> inverse_;
    std::ptrdiff_t shift_{0};
    std::size_t symbols_{0};
    double width_{0.0};
};

inline std::vector<std::function<double(double)>> receive_filters() {
    std::vector<std::function<double(double)>> filters;
    for (const double rolloff : {0.2, 0.275, 0.35, 0.425, 0.5}) {
        filters.emplace_back([rolloff](const double f) { return root_raised_cosine(f, rolloff); });
    }
    filters.emplace_back([](const double f) { return f < 1e-9 ? 1.0 : std::sin(pi * f) / (pi * f); });
    for (const double rolloff : {0.2, 0.5}) {
        filters.emplace_back([rolloff](const double f) {
            return std::clamp((0.5 * (1.0 + rolloff) - f) / 0.05 + 1.0, 0.0, 1.0);
        });
    }
    return filters;
}

// Unwrapped phase in cycles.
inline std::vector<double> phase_track(const std::vector<Complex>& signal) {
    std::vector<double> phase(signal.size(), 0.0);
    for (std::size_t index = 1; index < signal.size(); ++index) {
        phase[index] = phase[index - 1U] + std::arg(signal[index] * std::conj(signal[index - 1U])) / (2.0 * pi);
    }
    return phase;
}

struct LevelFit {
    double likelihood{-std::numeric_limits<double>::infinity()};
    double spacing{0.0};        // cycles per symbol between levels: the modulation index
    double relative_error{1.0};  // spread around a level, in units of the spacing
    double center{0.0};          // cycles per symbol
    std::vector<double> advance;
};

inline LevelFit fit_levels(const std::vector<double>& advance, const unsigned levels) {
    const double count = static_cast<double>(advance.size());
    const double mean = std::accumulate(advance.begin(), advance.end(), 0.0) / count;
    const auto spread = [&](const double center, const double limit) {
        double first = 0.0, second = 0.0;
        for (const auto value : advance) {
            const double kept = std::clamp(value, center - limit, center + limit);
            first += kept; second += kept * kept;
        }
        return std::sqrt(std::max(0.0, second / count - first * first / (count * count)));
    };
    const double raw = spread(mean, std::numeric_limits<double>::max() / 4.0);
    const double half = (static_cast<double>(levels) - 1.0) / 2.0;
    double center = mean;
    double spacing = std::max(1e-3, spread(median(advance), 3.0 * raw) /
        std::sqrt((static_cast<double>(levels) * levels - 1.0) / 12.0));
    const auto nearest = [&](const double value) {
        return std::clamp(std::round((value - center) / spacing + half), 0.0, 2.0 * half) - half;
    };
    for (unsigned iteration = 0; iteration < 6U; ++iteration) {
        double sum_level = 0.0, sum_square = 0.0, sum_value = 0.0, sum_product = 0.0;
        for (const auto value : advance) {
            const double level = nearest(value);
            sum_level += level; sum_square += level * level; sum_value += value; sum_product += level * value;
        }
        const double determinant = count * sum_square - sum_level * sum_level;
        if (determinant < 1e-9) break;
        center = (sum_square * sum_value - sum_level * sum_product) / determinant;
        spacing = std::max(1e-3, std::abs((count * sum_product - sum_level * sum_value) / determinant));
    }
    double variance = 0.0;
    for (const auto value : advance) variance += std::pow(value - center - spacing * nearest(value), 2.0);
    variance = std::max(variance / count, 1e-5);
    double likelihood = 0.0;
    for (unsigned iteration = 0; iteration < 4U; ++iteration) {
        double weighted = 0.0;
        likelihood = 0.0;
        for (const auto value : advance) {
            double total = 0.0, squares = 0.0;
            for (unsigned level = 0; level < levels; ++level) {
                const double distance = std::pow(value - center - spacing * (level - half), 2.0);
                const double weight = std::exp(-distance / (2.0 * variance));
                total += weight; squares += weight * distance;
            }
            if (total > 1e-30) weighted += squares / total;
            likelihood += std::log(total / levels / std::sqrt(2.0 * pi * variance) + 1e-6);
        }
        if (iteration < 3U) variance = std::max(weighted / count, 1e-5);
    }
    return {likelihood / count, spacing, std::sqrt(variance) / spacing, center, advance};
}

// Longest stretch in which the transmitter is on. Gaps between bursts mix noise
// into the amplitudes, and a single ring then looks like many. A continuous
// signal averaged over sixteen symbols varies far less than the limit used here.
inline std::pair<std::size_t, std::size_t> longest_burst(const std::vector<Complex>& samples, const double symbol_rate) {
    const std::pair<std::size_t, std::size_t> everything{0U, samples.size()};
    const auto block = static_cast<std::size_t>(std::ceil(16.0 / symbol_rate));
    std::vector<double> level(samples.size() / block, 0.0);
    if (level.size() < 8U) return everything;
    for (std::size_t index = 0; index < level.size(); ++index)
        for (std::size_t offset = 0; offset < block; ++offset) level[index] += std::norm(samples[index * block + offset]);
    auto sorted = level;
    std::sort(sorted.begin(), sorted.end());
    const double high = sorted[sorted.size() * 9U / 10U];
    // A tenth of the time in a gap is enough to matter, and the lowest block alone is not.
    const double low = sorted[sorted.size() / 20U];
    if (low > 0.4 * high) return everything;
    const double threshold = std::max(std::sqrt(low * high), 0.25 * high);
    std::size_t begin = 0U;
    std::size_t length = 0U;
    for (std::size_t index = 0, start = 0; index <= level.size(); ++index) {
        if (index < level.size() && level[index] > threshold) continue;
        if (index - start > length) { begin = start; length = index - start; }
        start = index + 1U;
    }
    // The first and last blocks can be partly off.
    if (length < 3U || static_cast<double>((length - 2U) * block) * symbol_rate < static_cast<double>(minimum_symbols)) return everything;
    return {(begin + 1U) * block, (begin + length - 1U) * block};
}

}  // namespace sih::estimation::detail
