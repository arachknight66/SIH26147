// Transforms and band detection shared by the symbol-rate and modulation estimators.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <numeric>
#include <utility>
#include <vector>

namespace sih::estimation::detail {

using Complex = std::complex<double>;
inline constexpr double pi = std::numbers::pi;

class Fft {
public:
    explicit Fft(const std::size_t size) : size_(size), twiddle_(size / 2U) {
        for (std::size_t index = 0; index < twiddle_.size(); ++index) {
            twiddle_[index] = std::polar(1.0, -2.0 * pi * static_cast<double>(index) / static_cast<double>(size));
        }
    }

    void forward(std::vector<Complex>& values) const {
        for (std::size_t index = 1, reversed = 0; index < size_; ++index) {
            std::size_t bit = size_ >> 1U;
            while ((reversed & bit) != 0U) { reversed ^= bit; bit >>= 1U; }
            reversed ^= bit;
            if (index < reversed) std::swap(values[index], values[reversed]);
        }
        for (std::size_t length = 2; length <= size_; length <<= 1U) {
            const std::size_t half = length / 2U;
            const std::size_t stride = size_ / length;
            for (std::size_t offset = 0; offset < size_; offset += length) {
                for (std::size_t index = 0; index < half; ++index) {
                    const auto w = twiddle_[index * stride];
                    const auto b = values[offset + index + half];
                    const Complex odd{b.real() * w.real() - b.imag() * w.imag(),
                                      b.real() * w.imag() + b.imag() * w.real()};
                    const auto even = values[offset + index];
                    values[offset + index] = even + odd;
                    values[offset + index + half] = even - odd;
                }
            }
        }
    }

private:
    std::size_t size_;
    std::vector<Complex> twiddle_;
};

inline double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2U);
    std::nth_element(values.begin(), middle, values.end());
    if (values.size() % 2U != 0U) return *middle;
    return (*middle + *std::max_element(values.begin(), middle)) / 2.0;
}

inline double hann(const std::size_t index, const std::size_t size) {
    return 0.5 - 0.5 * std::cos(2.0 * pi * static_cast<double>(index) / static_cast<double>(size - 1U));
}

struct Band { double center; double width; };

// Level of a flat noise plateau, or 0 if there is none. A recorder's own filter makes the noise fall
// off at the edges of the recording, so the quietest part of the spectrum is then not the noise level.
// The plateau must lie on both sides of something stronger, and only the outer edges may be below it.
inline double noise_plateau(const std::vector<double>& smooth, const std::vector<double>& sorted) {
    const std::size_t bins = smooth.size();
    const std::size_t share = (3U * bins) / 10U;
    double level = 0.0;
    double ratio = 1.4;
    for (std::size_t index = 0; index + share < bins; ++index) {
        if (sorted[index] <= 0.0 || sorted[index + share] >= ratio * sorted[index]) continue;
        ratio = sorted[index + share] / sorted[index];
        level = sorted[index + share / 2U];
    }
    if (level <= 0.0) return 0.0;
    std::size_t low = 0;
    std::size_t high = bins - 1U;
    while (low < bins && smooth[low] < 0.8 * level) ++low;
    while (high > low && smooth[high] < 0.8 * level) --high;
    std::size_t first = bins;
    std::size_t last = 0;
    for (std::size_t index = low; index <= high; ++index) {
        if (smooth[index] < 0.7 * level) return 0.0;
        if (smooth[index] > 2.0 * level) { first = std::min(first, index); last = index; }
    }
    const std::size_t side = bins / 12U;
    return first < bins && first >= low + side && last + side <= high ? level : 0.0;
}

// 99% occupied band above the noise: a plateau if there is one, else the quietest tenth of the spectrum.
inline Band occupied_band(const std::vector<Complex>& samples, const bool complex_input) {
    const std::size_t size = samples.size() >= 512U ? 512U : 256U;
    const Fft fft(size);
    std::vector<double> power(size, 0.0);
    std::size_t segments = 0;
    std::vector<Complex> frame(size);
    for (std::size_t start = 0; start + size <= samples.size(); start += size / 2U, ++segments) {
        for (std::size_t index = 0; index < size; ++index) frame[index] = samples[start + index] * hann(index, size);
        fft.forward(frame);
        for (std::size_t index = 0; index < size; ++index) power[(index + size / 2U) % size] += std::norm(frame[index]);
    }
    // A real recording mirrors its spectrum, so only positive frequencies count.
    const std::size_t first = complex_input ? 0U : size / 2U;
    const std::size_t bins = size - first;
    std::vector<double> smooth(bins);
    for (std::size_t index = 0; index < bins; ++index) {
        smooth[index] = (power[first + (index + bins - 1U) % bins] + power[first + index] +
                         power[first + (index + 1U) % bins]) / 3.0;
    }
    auto sorted = smooth;
    std::sort(sorted.begin(), sorted.end());
    const auto quiet = std::max<std::size_t>(1U, bins / 10U);
    const double quietest = std::accumulate(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(quiet), 0.0) /
                         static_cast<double>(quiet);
    // Where the noise reaches the edges, the quietest tenth is the noise, and measures it more finely.
    double plateau = complex_input ? noise_plateau(smooth, sorted) : 0.0;
    if (quietest > 0.6 * plateau) plateau = 0.0;
    const double spread = 5.0 / std::sqrt(3.0 * static_cast<double>(segments));
    const double threshold = plateau > 0.0 ? plateau * (1.0 + std::max(0.15, spread)) : quietest * (1.0 + spread);
    double total = 0.0;
    for (const auto value : smooth) total += std::max(0.0, value - threshold);
    double cumulative = 0.0;
    std::size_t low = 0;
    std::size_t high = bins - 1U;
    bool low_found = false;
    for (std::size_t index = 0; index < bins && total > 0.0; ++index) {
        cumulative += std::max(0.0, smooth[index] - threshold);
        if (!low_found && cumulative >= 0.005 * total) { low = index; low_found = true; }
        if (cumulative >= 0.995 * total) { high = index; break; }
    }
    const double left = (static_cast<double>(first + low) - static_cast<double>(size / 2U)) / static_cast<double>(size);
    const double right = (static_cast<double>(first + high + 1U) - static_cast<double>(size / 2U)) / static_cast<double>(size);
    return {(left + right) / 2.0, right - left};
}

}  // namespace sih::estimation::detail
