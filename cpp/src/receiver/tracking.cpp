#include "tracking.hpp"

#include "../estimation/symbol_sampler.hpp"

#include <algorithm>
#include <array>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <numeric>

namespace sih::receiver::detail {
namespace {

using estimation::detail::Complex;
using estimation::detail::Fft;
using estimation::detail::pi;
using estimation::detail::SymbolSampler;
using estimation::detail::timing_steps;

constexpr std::size_t timing_block = 64U;
// Decision error, as a share of what random symbols give, above which the
// decisions are too unreliable to set the gain of a dense constellation.
constexpr double unreliable_decisions = 0.65;

Complex turn(const double cycles) { return std::polar(1.0, 2.0 * pi * cycles); }

// Four-point interpolation; the signal wraps because it came out of a transform.
Complex interpolate(const std::vector<Complex>& signal, const double position) {
    const double lower = std::floor(position);
    const double f = position - lower;
    const auto size = static_cast<std::ptrdiff_t>(signal.size());
    const auto at = [&](const std::ptrdiff_t offset) {
        return signal[static_cast<std::size_t>(((static_cast<std::ptrdiff_t>(lower) + offset) % size + size) % size)];
    };
    return at(-1) * (-f * (f - 1.0) * (f - 2.0) / 6.0) + at(0) * ((f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0) +
           at(1) * (-(f + 1.0) * f * (f - 2.0) / 2.0) + at(2) * ((f + 1.0) * f * (f - 1.0) / 6.0);
}

double at_symbol(const std::vector<double>& blocks, const double symbol) {
    const double place = std::clamp(symbol / timing_block - 0.5, 0.0, static_cast<double>(blocks.size() - 1U));
    const auto left = std::min(static_cast<std::size_t>(place), blocks.size() - 1U);
    const auto right = std::min(left + 1U, blocks.size() - 1U);
    const double fraction = place - static_cast<double>(left);
    return blocks[left] * (1.0 - fraction) + blocks[right] * fraction;
}

// Turn one timing phasor per block into a smooth track in symbols. A straight
// line removes the clock error first, so that the smoothing can be long.
std::vector<double> timing_track(const std::vector<Complex>& phasors, const double period) {
    const double count = static_cast<double>(phasors.size());
    double slope = 0.0;
    double best = -1.0;
    for (double total = -3.0; total <= 3.0001; total += 0.05) {
        Complex sum{0.0, 0.0};
        for (std::size_t block = 0; block < phasors.size(); ++block)
            sum += phasors[block] * turn(total * static_cast<double>(block) / count / period);
        // A tie goes to the smaller clock error.
        const double value = std::norm(sum) * (1.0 - 1e-3 * std::abs(total));
        if (value > best) { best = value; slope = total / count; }
    }
    std::vector<Complex> level(phasors.size());
    Complex mean{0.0, 0.0};
    for (std::size_t block = 0; block < phasors.size(); ++block) {
        level[block] = phasors[block] * turn(slope * static_cast<double>(block) / period);
        mean += level[block];
    }
    const double origin = std::arg(mean);
    std::vector<double> result(phasors.size());
    constexpr std::ptrdiff_t reach = 8;
    for (std::size_t block = 0; block < phasors.size(); ++block) {
        Complex sum{0.0, 0.0};
        for (std::ptrdiff_t offset = -reach; offset <= reach; ++offset) {
            const auto other = static_cast<std::ptrdiff_t>(block) + offset;
            if (other < 0 || other >= static_cast<std::ptrdiff_t>(phasors.size())) continue;
            sum += level[static_cast<std::size_t>(other)] * static_cast<double>(reach + 1 - std::abs(offset));
        }
        const double phase = origin + std::arg(sum * std::polar(1.0, -origin));
        result[block] = -phase * period / (2.0 * pi) + slope * static_cast<double>(block);
    }
    // Keep the first symbol inside the recording.
    const double shift = std::floor(result.front() / period) * period;
    for (auto& value : result) value -= shift;
    return result;
}

// Carrier frequency per block, in cycles per symbol, from the lines that `spectrum`
// returns for a block after a trial drift has been removed.
struct CarrierTrack {
    std::vector<double> phase;  // accumulated cycles at every symbol
    double middle{0.0};         // frequency at the middle of the window
};

// `lines(offset, drift)` fills the power per bin for the block starting at a symbol.
template <typename Lines>
CarrierTrack carrier_track(const std::size_t symbols, const std::size_t block, const std::size_t bins,
                           const double power, const Lines& lines) {
    const std::size_t hop = std::max<std::size_t>(block / 2U, symbols / 1024U);
    std::vector<std::size_t> starts;
    for (std::size_t start = 0; start + block <= symbols; start += hop) starts.push_back(start);
    const double count = static_cast<double>(symbols);
    // Trials cover a total change of 1.5% of the symbol rate either way.
    const int trials = static_cast<int>(std::ceil(0.015 * power * static_cast<double>(block)));
    double best = -1.0;
    double drift = 0.0;
    std::size_t peak = 0U;
    std::vector<std::vector<double>> spectra(starts.size());
    std::vector<std::vector<double>> kept;
    for (int trial = -trials; trial <= trials; ++trial) {
        const double change = trials ? 0.015 * power * trial / trials : 0.0;
        std::vector<double> total(bins, 0.0);
        for (std::size_t index = 0; index < starts.size(); ++index) {
            lines(starts[index], change / count, spectra[index]);
            for (std::size_t bin = 0; bin < bins; ++bin) total[bin] += spectra[index][bin];
        }
        const auto top = static_cast<std::size_t>(std::max_element(total.begin(), total.end()) - total.begin());
        if (total[top] > best) { best = total[top]; drift = change / count; peak = top; kept = spectra; }
    }
    // A real oscillator need not drift in a straight line: let the line wander if
    // that gathers clearly more power than the straight track.
    constexpr int reach = 16;
    constexpr int width = 2 * reach + 1;
    std::vector<double> wander(starts.size(), 0.0);
    if (starts.size() > 2U) {
        std::vector<std::array<double, width>> score(starts.size());
        std::vector<std::array<int, width>> from(starts.size());
        double straight = 0.0;
        for (std::size_t index = 0; index < starts.size(); ++index) {
            const double mean = std::accumulate(kept[index].begin(), kept[index].end(), 0.0) / static_cast<double>(bins) + 1e-30;
            for (int state = 0; state < width; ++state) {
                const auto bin = (peak + bins + static_cast<std::size_t>(state) - reach) % bins;
                double previous = 0.0;
                from[index][static_cast<std::size_t>(state)] = state;
                if (index) {
                    previous = -1e30;
                    for (int step = -2; step <= 2; ++step) {
                        if (state + step < 0 || state + step >= width) continue;
                        const double value = score[index - 1U][static_cast<std::size_t>(state + step)] - 2.0 * std::abs(step);
                        if (value > previous) { previous = value; from[index][static_cast<std::size_t>(state)] = state + step; }
                    }
                }
                score[index][static_cast<std::size_t>(state)] = previous + kept[index][bin] / mean;
                if (state == reach) straight += kept[index][bin] / mean;
            }
        }
        auto state = static_cast<int>(std::max_element(score.back().begin(), score.back().end()) - score.back().begin());
        if (score.back()[static_cast<std::size_t>(state)] > 1.15 * straight + 20.0) {
            std::vector<double> raw(starts.size());
            for (std::size_t index = starts.size(); index-- > 0U;) {
                raw[index] = state - reach;
                state = from[index][static_cast<std::size_t>(state)];
            }
            for (std::size_t index = 0; index < raw.size(); ++index) {
                double sum = 0.0;
                double weight = 0.0;
                for (std::size_t other = index > 2U ? index - 2U : 0U; other < std::min(raw.size(), index + 3U); ++other) { sum += raw[other]; ++weight; }
                wander[index] = sum / weight;
            }
        }
    }
    const double signed_peak = peak < bins / 2U ? static_cast<double>(peak) : static_cast<double>(peak) - static_cast<double>(bins);
    const double resolution = lines.span / static_cast<double>(bins);
    CarrierTrack track;
    track.phase.resize(symbols);
    double phase = 0.0;
    for (std::size_t symbol = 0; symbol < symbols; ++symbol) {
        const double place = std::clamp((static_cast<double>(symbol) - 0.5 * static_cast<double>(block)) / static_cast<double>(hop),
                                        0.0, static_cast<double>(starts.size() - 1U));
        const auto left = static_cast<std::size_t>(place);
        const auto right = std::min(left + 1U, starts.size() - 1U);
        const double extra = wander[left] + (place - static_cast<double>(left)) * (wander[right] - wander[left]);
        const double frequency = ((signed_peak + extra) * resolution + drift * (static_cast<double>(symbol) - 0.5 * count)) / power;
        track.phase[symbol] = phase;
        phase += frequency;
        if (symbol == symbols / 2U) track.middle = frequency;
    }
    return track;
}

struct PowerLines {
    const std::vector<Complex>& values;  // one per symbol
    std::size_t block;
    Fft fft;
    double span{1.0};
    void operator()(const std::size_t start, const double drift, std::vector<double>& power) const {
        std::vector<Complex> frame(4U * block, {0.0, 0.0});
        const double middle = 0.5 * static_cast<double>(values.size());
        for (std::size_t index = 0; index < block; ++index) {
            const double time = static_cast<double>(start + index) - middle;
            frame[index] = values[start + index] * turn(-0.5 * drift * time * time);
        }
        fft.forward(frame);
        power.resize(frame.size());
        for (std::size_t bin = 0; bin < frame.size(); ++bin) power[bin] = std::norm(frame[bin]);
    }
};

// Squaring a staggered signal gives two lines, one symbol rate either side of
// twice the carrier. Their shared center is the carrier line.
struct PairedLines {
    const std::vector<Complex>& values;  // four per symbol
    std::size_t block;
    Fft fft;
    double span{4.0};
    void operator()(const std::size_t start, const double drift, std::vector<double>& power) const {
        std::vector<Complex> frame(16U * block, {0.0, 0.0});
        const double middle = 0.125 * static_cast<double>(values.size());
        for (std::size_t index = 0; index < 4U * block; ++index) {
            const double time = static_cast<double>(4U * start + index) / 4.0 - middle;
            frame[index] = values[4U * start + index] * turn(-0.5 * drift * time * time);
        }
        fft.forward(frame);
        const std::size_t bins = frame.size();
        const std::size_t rate = bins / 4U;
        power.assign(bins, 0.0);
        // Twice the carrier stays within half a symbol rate of the band center.
        for (std::size_t bin = 0; bin < bins; ++bin) {
            if (std::min(bin, bins - bin) > rate / 2U) continue;
            power[bin] = std::sqrt(std::norm(frame[(bin + rate) % bins]) * std::norm(frame[(bin + bins - rate) % bins]));
        }
    }
};

// Real parts are decided from `early`, imaginary parts from `late`. They are the
// same samples unless the signal is staggered.
struct Rails { std::vector<Complex> early; std::vector<Complex> late; };

class Slicer {
public:
    explicit Slicer(const std::vector<Complex>& points) : points_(points), side_(0U) {
        if (points.size() >= 16U) {
            side_ = static_cast<unsigned>(std::lround(std::sqrt(static_cast<double>(points.size()))));
            unit_ = 1.0 / std::sqrt(2.0 * (static_cast<double>(points.size()) - 1.0) / 3.0);
        }
    }
    [[nodiscard]] Complex operator()(const Complex value) const {
        if (side_) {
            const auto rail = [&](const double part) {
                const double limit = side_ - 1.0;
                return std::clamp(2.0 * std::floor(part / (2.0 * unit_)) + 1.0, -limit, limit) * unit_;
            };
            return {rail(value.real()), rail(value.imag())};
        }
        Complex best;
        double nearest = std::numeric_limits<double>::infinity();
        for (const auto point : points_) {
            const double distance = std::norm(value - point);
            if (distance < nearest) { nearest = distance; best = point; }
        }
        return best;
    }

private:
    const std::vector<Complex>& points_;
    unsigned side_;
    double unit_{1.0};
};

double decision_error(const Rails& rails, const std::vector<double>& phase, const Slicer& slice,
                      const std::size_t begin, const std::size_t end) {
    double error = 0.0;
    for (std::size_t index = begin; index < end; ++index) {
        const auto rotation = std::polar(1.0, -phase[index]);
        const Complex value{(rails.early[index] * rotation).real(), (rails.late[index] * rotation).imag()};
        error += std::norm(value - slice(value));
    }
    return error / static_cast<double>(std::max<std::size_t>(1U, end - begin));
}

// Decision-directed phase, run both ways over the window and averaged. The loop
// gain is the one that predicts the next symbol best.
std::vector<double> follow_phase(const Rails& rails, const Slicer& slice, const std::size_t seed, const double seed_phase) {
    const auto count = static_cast<std::ptrdiff_t>(rails.early.size());
    std::vector<double> best;
    double lowest = std::numeric_limits<double>::infinity();
    for (const double gain : {0.01, 0.03, 0.08, 0.2, 0.4}) {
        const double rate_gain = 0.25 * gain * gain;
        double phase = seed_phase;
        double rate = 0.0;
        double innovation = 0.0;
        const auto step = [&](const std::ptrdiff_t index, std::vector<double>* store) {
            const auto rotation = std::polar(1.0, -phase);
            const auto early = rails.early[static_cast<std::size_t>(index)] * rotation;
            const auto late = rails.late[static_cast<std::size_t>(index)] * rotation;
            const auto point = slice({early.real(), late.imag()});
            const double error = std::clamp(point.real() * early.imag() - point.imag() * late.real(), -1.0, 1.0);
            innovation += error * error;
            phase += gain * error;
            rate += rate_gain * error;
            if (store) (*store)[static_cast<std::size_t>(index)] = phase;
            phase += rate;
        };
        for (auto index = static_cast<std::ptrdiff_t>(seed); index < count; ++index) step(index, nullptr);
        std::vector<double> backward(rails.early.size());
        std::vector<double> forward(rails.early.size());
        rate = -rate;
        innovation = 0.0;
        for (std::ptrdiff_t index = count - 1; index >= 0; --index) step(index, &backward);
        rate = -rate;
        for (std::ptrdiff_t index = 0; index < count; ++index) step(index, &forward);
        if (innovation < lowest) {
            lowest = innovation;
            best.resize(rails.early.size());
            for (std::size_t index = 0; index < best.size(); ++index) best[index] = 0.5 * (forward[index] + backward[index]);
        }
    }
    return best;
}

// Dense constellations need the phase before any decision is right. Test a full
// set of phases on short blocks and keep the path that lands closest to the
// points without turning faster than an oscillator does.
std::vector<double> search_phase(const Rails& rails, const Slicer& slice, const double chance) {
    constexpr std::size_t trials = 64U;
    constexpr std::size_t block = 8U;
    constexpr int reach = 8;
    const double range = 0.5 * pi;
    const std::size_t count = rails.early.size();
    const std::size_t blocks = (count + block - 1U) / block;
    std::vector<std::array<double, trials>> cost(blocks);
    for (std::size_t trial = 0; trial < trials; ++trial) {
        const auto rotation = std::polar(1.0, -range * static_cast<double>(trial) / trials);
        for (std::size_t index = 0; index < count; ++index) {
            const Complex value{(rails.early[index] * rotation).real(), (rails.late[index] * rotation).imag()};
            if (index % block == 0U) cost[index / block][trial] = 0.0;
            cost[index / block][trial] += std::norm(value - slice(value));
        }
    }
    const double weight = 1.0 / (0.5 * chance);
    std::vector<double> chosen;
    double lowest = std::numeric_limits<double>::infinity();
    // How restless the oscillator is: keep the assumption under which the
    // neighbors of a block predict it best.
    for (const double restless : {0.002, 0.007, 0.02}) {
    const double spread = range / trials / restless;
    std::array<double, trials> score = cost.front();
    for (auto& value : score) value *= weight;
    std::vector<std::array<std::int8_t, trials>> from(blocks);
    for (std::size_t index = 1; index < blocks; ++index) {
        std::array<double, trials> next{};
        for (std::size_t trial = 0; trial < trials; ++trial) {
            double best = std::numeric_limits<double>::infinity();
            for (int change = -reach; change <= reach; ++change) {
                const auto other = (trial + trials + static_cast<std::size_t>(change + static_cast<int>(trials))) % trials;
                const double value = score[other] + 0.5 * change * change * spread * spread / block;
                if (value < best) { best = value; from[index][trial] = static_cast<std::int8_t>(change); }
            }
            next[trial] = best + weight * cost[index][trial];
        }
        score = next;
    }
    auto state = static_cast<int>(std::min_element(score.begin(), score.end()) - score.begin());
    std::vector<double> path(blocks);
    double position = state;
    for (std::size_t index = blocks; index-- > 0U;) {
        path[index] = position * range / trials;
        const int change = from[index][static_cast<std::size_t>(state)];
        state = (state + change + static_cast<int>(2U * trials)) % static_cast<int>(trials);
        position += change;
    }
    double predicted = 0.0;
    for (std::size_t index = 1; index + 1U < blocks; ++index) {
        const double guess = 0.5 * (path[index - 1U] + path[index + 1U]) * trials / range;
        const auto low = static_cast<long>(std::floor(guess));
        const double part = guess - static_cast<double>(low);
        const auto wrap = [](const long value) { return static_cast<std::size_t>((value % 64L + 64L) % 64L); };
        predicted += cost[index][wrap(low)] * (1.0 - part) + cost[index][wrap(low + 1L)] * part;
    }
    if (predicted >= lowest) continue;
    lowest = predicted;
    // Triangular average over neighboring blocks, longer for a calmer oscillator.
    const double reach_blocks = restless < 0.005 ? 12.0 : restless < 0.01 ? 5.0 : 2.0;
    chosen.assign(count, 0.0);
    for (std::size_t index = 0; index < count; ++index) {
        double sum = 0.0;
        double total = 0.0;
        const double place = (static_cast<double>(index) + 0.5) / block - 0.5;
        const auto first = static_cast<std::ptrdiff_t>(std::ceil(place - reach_blocks));
        const auto last = static_cast<std::ptrdiff_t>(std::floor(place + reach_blocks));
        for (std::ptrdiff_t other = std::max<std::ptrdiff_t>(first, 0); other <= std::min<std::ptrdiff_t>(last, static_cast<std::ptrdiff_t>(blocks) - 1); ++other) {
            const double share = reach_blocks - std::abs(place - static_cast<double>(other));
            sum += share * path[static_cast<std::size_t>(other)];
            total += share;
        }
        chosen[index] = total > 0.0 ? sum / total : path[std::min(index / block, blocks - 1U)];
    }
    }
    return chosen;
}

// Solve a small symmetric positive system in place.
bool solve(std::vector<double>& matrix, std::vector<double>& right) {
    const std::size_t size = right.size();
    for (std::size_t column = 0; column < size; ++column) {
        double pivot = matrix[column * size + column];
        for (std::size_t inner = 0; inner < column; ++inner) pivot -= matrix[column * size + inner] * matrix[column * size + inner];
        if (!(pivot > 0.0)) return false;
        pivot = std::sqrt(pivot);
        matrix[column * size + column] = pivot;
        for (std::size_t row = column + 1U; row < size; ++row) {
            double value = matrix[row * size + column];
            for (std::size_t inner = 0; inner < column; ++inner) value -= matrix[row * size + inner] * matrix[column * size + inner];
            matrix[row * size + column] = value / pivot;
        }
    }
    for (std::size_t row = 0; row < size; ++row) {
        for (std::size_t inner = 0; inner < row; ++inner) right[row] -= matrix[row * size + inner] * right[inner];
        right[row] /= matrix[row * size + row];
    }
    for (std::size_t row = size; row-- > 0U;) {
        for (std::size_t inner = row + 1U; inner < size; ++inner) right[row] -= matrix[inner * size + row] * right[inner];
        right[row] /= matrix[row * size + row];
    }
    return true;
}

// Remove echoes without knowing the phase or any symbol. Echoes push the output
// towards Gaussian statistics, so the filter whose output is least Gaussian
// (lowest kurtosis) undoes them. Fixed-point search with whitened inputs.
std::vector<Complex> blind_equalizer(const std::vector<Complex>& fine, const std::ptrdiff_t first,
                                     const std::size_t count, const std::ptrdiff_t taps) {
    const auto size = static_cast<std::size_t>(2 * taps + 1);
    const std::size_t used = std::min<std::size_t>(count, 16384U);
    const auto input = [&](const std::size_t pick, const std::size_t tap) {
        return fine[static_cast<std::size_t>(first + 2 * static_cast<std::ptrdiff_t>(pick * count / used) + static_cast<std::ptrdiff_t>(tap) - taps)];
    };
    std::vector<Complex> covariance(size * size, {0.0, 0.0});
    for (std::size_t pick = 0; pick < used; ++pick)
        for (std::size_t row = 0; row < size; ++row)
            for (std::size_t column = 0; column < size; ++column)
                covariance[row * size + column] += std::conj(input(pick, row)) * input(pick, column) / static_cast<double>(used);
    double trace = 0.0;
    for (std::size_t row = 0; row < size; ++row) trace += covariance[row * size + row].real();
    std::vector<Complex> weights(size, {0.0, 0.0});
    weights[static_cast<std::size_t>(taps)] = 1.0;
    std::vector<Complex> output(used);
    const auto run = [&] {
        double power = 0.0;
        for (std::size_t pick = 0; pick < used; ++pick) {
            Complex sum{0.0, 0.0};
            for (std::size_t tap = 0; tap < size; ++tap) sum += weights[tap] * input(pick, tap);
            output[pick] = sum;
            power += std::norm(sum);
        }
        const double scale = std::sqrt(static_cast<double>(used) / std::max(power, 1e-30));
        for (auto& value : weights) value *= scale;
        for (auto& value : output) value *= scale;
        return estimation::detail::kurtosis(output);
    };
    double lowest = run();
    auto best = weights;
    for (unsigned iteration = 0; iteration < 12U; ++iteration) {
        std::vector<double> matrix(4U * size * size, 0.0);
        std::vector<double> right(2U * size, 0.0);
        for (std::size_t row = 0; row < size; ++row) {
            Complex sum{0.0, 0.0};
            for (std::size_t pick = 0; pick < used; ++pick) sum += std::conj(input(pick, row)) * output[pick] * std::norm(output[pick]);
            right[row] = sum.real() / static_cast<double>(used);
            right[row + size] = sum.imag() / static_cast<double>(used);
            for (std::size_t column = 0; column < size; ++column) {
                auto value = covariance[row * size + column];
                if (row == column) value += 1e-3 * trace / static_cast<double>(size);
                matrix[row * 2U * size + column] = value.real();
                matrix[(row + size) * 2U * size + column + size] = value.real();
                matrix[row * 2U * size + column + size] = -value.imag();
                matrix[(row + size) * 2U * size + column] = value.imag();
            }
        }
        if (!solve(matrix, right)) break;
        for (std::size_t tap = 0; tap < size; ++tap) weights[tap] = 2.0 * weights[tap] - Complex{right[tap], right[tap + size]};
        const double value = run();
        if (value < lowest) { best = weights; if (lowest - value < 1e-5) break; lowest = value; }
    }
    return best;
}

}  // namespace

TrackedSymbols track_linear(
    const std::vector<Complex>& samples, const double samples_per_symbol,
    const std::vector<Complex>& points, const unsigned order, const bool staggered,
    const std::optional<double> reference) {
    TrackedSymbols result;
    const double rate = 1.0 / samples_per_symbol;
    const double band = static_cast<double>(samples.size()) * rate;
    if (band < static_cast<double>(2U * timing_block)) return result;
    const Slicer slice(points);

    // The filter that makes the symbols sharpest on the first part of the window.
    const auto filters = estimation::detail::receive_filters();
    std::size_t chosen = 2U;
    if (!staggered) {
        const std::vector<Complex> start(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(
            std::min(samples.size(), std::max<std::size_t>(8192U, static_cast<std::size_t>(1024.0 * samples_per_symbol)))));
        const SymbolSampler probe(start, rate);
        double lowest = std::numeric_limits<double>::infinity();
        for (std::size_t index = 0; index < filters.size(); ++index) {
            const auto signal = probe.shape(filters[index]);
            for (std::size_t step = 0; step < timing_steps; ++step) {
                const double value = estimation::detail::kurtosis(probe.at(signal, static_cast<double>(step) / timing_steps));
                if (value < lowest) { lowest = value; chosen = index; }
            }
        }
    }

    std::optional<double> center = reference;
    std::vector<Complex> signal;
    std::vector<double> timing;
    CarrierTrack carrier;
    std::size_t count = 0U;
    double step = 0.0;
    double zero = 0.0;
    std::size_t up = 1U;
    const auto place = [&](const double symbol) { return (symbol + at_symbol(timing, symbol)) * step; };
    // The second pass filters around the carrier that the first pass found.
    for (unsigned pass = 0; pass < 5U; ++pass) {
        const SymbolSampler sampler(samples, rate, center);
        signal = sampler.shape(filters[chosen]);
        step = sampler.step();
        zero = sampler.center();
        up = sampler.up();
        const auto whole = static_cast<std::size_t>(band);
        const std::size_t blocks = whole / timing_block;
        if (!staggered) {
            std::vector<Complex> phasors(blocks, {0.0, 0.0});
            for (std::size_t symbol = 0; symbol < blocks * timing_block; ++symbol)
                for (unsigned part = 0; part < 8U; ++part)
                    phasors[symbol / timing_block] += std::norm(interpolate(signal, (static_cast<double>(symbol) + part / 8.0) * step)) * turn(-static_cast<double>(part) / 8.0);
            timing = timing_track(phasors, 1.0);
            // Every symbol whose center lies at least half a symbol before the end.
            count = static_cast<std::size_t>(std::max(1.0, std::floor(band - at_symbol(timing, band) + 0.5)));
            std::vector<Complex> powers(count);
            for (std::size_t symbol = 0; symbol < count; ++symbol) {
                const auto value = interpolate(signal, place(static_cast<double>(symbol)));
                // PSK keeps only the phase. In QAM the outer corners carry the line.
                powers[symbol] = points.size() >= 16U ? value * value * value * value
                    : std::polar(1.0, std::arg(value) * order);
            }
            const std::size_t block = std::min<std::size_t>(128U, std::bit_floor(count));
            carrier = carrier_track(count, block, 4U * block, order, PowerLines{powers, block, Fft(4U * block)});
        } else {
            std::vector<Complex> squares(4U * whole);
            for (std::size_t index = 0; index < squares.size(); ++index) {
                const auto value = interpolate(signal, static_cast<double>(index) / 4.0 * step);
                squares[index] = value * value;
            }
            const std::size_t block = std::min<std::size_t>(128U, std::bit_floor(whole));
            carrier = carrier_track(whole, block, 16U * block, 2.0, PairedLines{squares, block, Fft(16U * block)});
            std::vector<Complex> phasors(blocks);
            for (std::size_t index = 0; index < blocks; ++index) {
                Complex upper{0.0, 0.0};
                Complex lower{0.0, 0.0};
                for (std::size_t part = 4U * index * timing_block; part < 4U * (index + 1U) * timing_block; ++part) {
                    const double time = static_cast<double>(part) / 4.0;
                    const auto left = static_cast<std::size_t>(time);
                    const double phase = carrier.phase[left] + (left + 1U < whole ? (time - static_cast<double>(left)) * (carrier.phase[left + 1U] - carrier.phase[left]) : 0.0);
                    const auto value = squares[part] * turn(-2.0 * phase);
                    upper += value * turn(-time);
                    lower += value * turn(time);
                }
                phasors[index] = upper * std::conj(lower);
            }
            timing = timing_track(phasors, 0.5);
            count = whole - 1U;
        }
        if (pass == 0U) {
            double shift = carrier.middle;
            if (!staggered) {
                // Powers of the symbols leave the carrier open by multiples of 1/order.
                // The two band edges, one symbol rate apart, carry the same data only
                // around the true carrier. Echoes tilt the band but cannot fake that.
                double most = -1.0;
                shift -= std::round(shift * order) / order;
                const double nearest = shift;
                const std::vector<Complex> start(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(
                    std::min(samples.size(), std::max<std::size_t>(16384U, static_cast<std::size_t>(1024.0 * samples_per_symbol)))));
                for (int alias = -static_cast<int>(order); alias <= static_cast<int>(order) && !reference; ++alias) {
                    const double trial = nearest + static_cast<double>(alias) / order;
                    if (std::abs(trial) > 0.5) continue;
                    const SymbolSampler edges(start, rate, zero + trial * rate);
                    const auto pair = edges.shape([](const double f) { return std::clamp((0.12 - std::abs(f - 0.5)) / 0.04, 0.0, 1.0); });
                    Complex line{0.0, 0.0};
                    for (std::size_t symbol = 0; symbol < edges.symbols(); ++symbol)
                        for (unsigned part = 0; part < 4U; ++part)
                            line += std::norm(interpolate(pair, (static_cast<double>(symbol) + part / 4.0) * edges.step())) * turn(-static_cast<double>(part) / 4.0);
                    if (std::abs(line) > most) { most = std::abs(line); shift = trial; }
                }
            }
            center = zero + shift * rate;
        }
    }

    // Two samples per symbol with the carrier track removed.
    constexpr std::ptrdiff_t reach = 6;
    const auto half_count = static_cast<std::ptrdiff_t>(2U * count);
    std::vector<Complex> fine(static_cast<std::size_t>(half_count + 2 * reach + 2));
    double power = 0.0;
    const double refer = carrier.phase[count / 2U];
    // After recentering, a line near an alias would mean the first choice was off.
    for (std::ptrdiff_t index = -reach; index < half_count + reach + 2; ++index) {
        const double symbol = 0.5 * static_cast<double>(index);
        const auto left = static_cast<std::size_t>(std::clamp(symbol, 0.0, static_cast<double>(count - 1U)));
        const auto right = std::min(left + 1U, count - 1U);
        const double phase = carrier.phase[left] + (symbol - static_cast<double>(left)) *
            (right > left ? carrier.phase[right] - carrier.phase[left] : 0.0) - refer;
        const auto value = interpolate(signal, place(symbol)) * turn(-phase);
        fine[static_cast<std::size_t>(index + reach)] = value;
        if (index >= 0 && index < half_count && index % 2 == 0)
            power += staggered ? 0.0 : std::norm(value);
    }
    const auto half = [&](const std::size_t symbol, const std::ptrdiff_t offset) {
        return fine[static_cast<std::size_t>(2 * static_cast<std::ptrdiff_t>(symbol) + offset + reach)];
    };
    Rails rails{std::vector<Complex>(count), std::vector<Complex>(count)};
    for (std::size_t symbol = 0; symbol < count; ++symbol) {
        rails.early[symbol] = half(symbol, 0);
        rails.late[symbol] = half(symbol, staggered ? 1 : 0);
    }
    if (staggered) {
        // The phase of the squared lines gives the rails directly, up to a sign.
        for (std::size_t symbol = 0; symbol < count; ++symbol) power += 0.5 * (std::norm(rails.early[symbol]) + std::norm(rails.late[symbol]));
    }
    double scale = std::sqrt(static_cast<double>(count) / std::max(power, 1e-30));
    // Between the decision instants of one rail the other adds its own energy.
    if (staggered) scale *= 1.1;
    for (auto& value : rails.early) value *= scale;
    for (auto& value : rails.late) value *= scale;

    // Start where some constant phase fits best.
    const double range = 2.0 * pi / (staggered ? 4U : order);
    const std::size_t length = std::min<std::size_t>(64U, count);
    std::size_t seed = 0U;
    double seed_phase = 0.0;
    double seed_error = std::numeric_limits<double>::infinity();
    for (std::size_t start = 0; start + length <= count; start += std::max<std::size_t>(length, count / 24U)) {
        for (unsigned trial = 0; trial < 32U; ++trial) {
            const double phase = range * trial / 32.0;
            const double error = decision_error(rails, std::vector<double>(count, phase), slice, start, start + length);
            if (error < seed_error) { seed_error = error; seed = start; seed_phase = phase; }
        }
    }
    const bool dense = points.size() >= 16U;
    const double chance = 1.0 / std::max(1.0, static_cast<double>(points.size()) - 1.0);
    double reached = std::numeric_limits<double>::infinity();
    std::vector<double> final_phase;
    const auto finish = [&](const Rails& source, const std::vector<double>& track) {
        std::vector<Complex> symbols(count);
        double gain = 0.0;
        double energy = 0.0;
        for (std::size_t symbol = 0; symbol < count; ++symbol) {
            const auto rotation = std::polar(1.0, -track[symbol]);
            symbols[symbol] = {(source.early[symbol] * rotation).real(), (source.late[symbol] * rotation).imag()};
            const auto point = slice(symbols[symbol]);
            gain += symbols[symbol].real() * point.real() + symbols[symbol].imag() * point.imag();
            energy += std::norm(point);
        }
        gain = gain > 0.0 ? energy / gain : 1.0;
        const auto spread = [&](const double factor) {
            double sum = 0.0;
            for (const auto value : symbols) sum += std::norm(factor * value - slice(factor * value));
            return sum / static_cast<double>(count);
        };
        double error = spread(gain);
        if (dense) {
            // Wrong decisions pull the gain along. The second and fourth moments give
            // the signal power without decisions, so lean on them while errors abound.
            double second = 0.0;
            double fourth = 0.0;
            double shape = 0.0;
            for (const auto value : symbols) { const double level = std::norm(value); second += level; fourth += level * level; }
            for (const auto point : points) shape += std::norm(point) * std::norm(point) / static_cast<double>(points.size());
            second /= static_cast<double>(count);
            fourth /= static_cast<double>(count);
            const double strength = std::sqrt(std::max(0.0, 2.0 * second * second - fourth) / (2.0 - shape));
            const double share = std::clamp((error / chance - unreliable_decisions) / 0.2, 0.0, 1.0);
            if (strength > 0.5 * second) gain = share / std::sqrt(strength) + (1.0 - share) * gain;
            error = spread(gain);
        }
        for (auto& value : symbols) value *= gain;
        reached = std::min(reached, error);
        if (!result.found || error < result.error) { result.symbols = std::move(symbols); result.error = error; result.found = true; final_phase = track; }
        return gain;
    };
    const Rails plain = rails;
    // Dense constellations get two starts: as received, and with echoes removed
    // blindly. The second wins when there are echoes, the first when there are few symbols.
    for (unsigned start = 0; start < (dense ? 2U : 1U); ++start) {
    rails = plain;
    reached = std::numeric_limits<double>::infinity();
    if (start == 1U) {
        const auto weights = blind_equalizer(fine, reach, count, count < 600U ? 3 : 5);
        const auto taps = static_cast<std::ptrdiff_t>(weights.size() / 2U);
        double energy = 0.0;
        for (std::size_t symbol = 0; symbol < count; ++symbol) {
            Complex sum{0.0, 0.0};
            for (std::ptrdiff_t tap = -taps; tap <= taps; ++tap) sum += weights[static_cast<std::size_t>(tap + taps)] * half(symbol, tap);
            rails.early[symbol] = sum;
            energy += std::norm(sum);
        }
        const double unit = std::sqrt(static_cast<double>(count) / std::max(energy, 1e-30));
        for (auto& value : rails.early) value *= unit;
        rails.late = rails.early;
    }
    auto phase = dense ? search_phase(rails, slice, chance) : follow_phase(rails, slice, seed, seed_phase);

    double gain = finish(rails, phase);
    for (auto& value : rails.early) value *= gain;
    for (auto& value : rails.late) value *= gain;

    // Least-squares equalizer at half-symbol spacing, trained on its own decisions.
    // It learns the matched filter and removes echoes in one step.
    const std::ptrdiff_t taps = count < 300U ? 3 : 5;
    const auto unknowns = static_cast<std::size_t>(2 * (2 * taps + 1));
    for (unsigned iteration = 0; iteration < 20U; ++iteration) {
        std::vector<double> matrix(unknowns * unknowns, 0.0);
        std::vector<double> right(unknowns, 0.0);
        std::vector<double> row(unknowns);
        const auto accumulate = [&](const double target) {
            for (std::size_t first = 0; first < unknowns; ++first) {
                right[first] += row[first] * target;
                for (std::size_t second = 0; second <= first; ++second) matrix[first * unknowns + second] += row[first] * row[second];
            }
        };
        const std::size_t used = std::min<std::size_t>(count, 8192U);
        for (std::size_t pick = 0; pick < used; ++pick) {
            const std::size_t symbol = pick * count / used;
            const auto rotation = std::polar(1.0, -phase[symbol]);
            const auto point = slice({(rails.early[symbol] * rotation).real(), (rails.late[symbol] * rotation).imag()});
            for (std::ptrdiff_t tap = -taps; tap <= taps; ++tap) {
                const auto value = half(symbol, tap) * rotation * scale;
                row[static_cast<std::size_t>(2 * (tap + taps))] = value.real();
                row[static_cast<std::size_t>(2 * (tap + taps) + 1)] = -value.imag();
            }
            accumulate(point.real());
            for (std::ptrdiff_t tap = -taps; tap <= taps; ++tap) {
                const auto value = half(symbol, tap + (staggered ? 1 : 0)) * rotation * scale;
                row[static_cast<std::size_t>(2 * (tap + taps))] = value.imag();
                row[static_cast<std::size_t>(2 * (tap + taps) + 1)] = value.real();
            }
            accumulate(point.imag());
        }
        double trace = 0.0;
        for (std::size_t index = 0; index < unknowns; ++index) trace += matrix[index * unknowns + index];
        for (std::size_t index = 0; index < unknowns; ++index) matrix[index * unknowns + index] += 1e-4 * trace / static_cast<double>(unknowns);
        if (!solve(matrix, right)) break;
        for (std::size_t symbol = 0; symbol < count; ++symbol) {
            Complex early{0.0, 0.0};
            Complex late{0.0, 0.0};
            for (std::ptrdiff_t tap = -taps; tap <= taps; ++tap) {
                const Complex weight{right[static_cast<std::size_t>(2 * (tap + taps))], right[static_cast<std::size_t>(2 * (tap + taps) + 1)]};
                early += weight * half(symbol, tap) * scale;
                late += weight * half(symbol, tap + (staggered ? 1 : 0)) * scale;
            }
            rails.early[symbol] = early;
            rails.late[symbol] = late;
        }
        gain = finish(rails, phase);
        for (auto& value : rails.early) value *= gain;
        for (auto& value : rails.late) value *= gain;
        const double before = reached;
        if (dense) {
            phase = search_phase(rails, slice, chance);
            finish(rails, phase);
        } else {
            phase = follow_phase(rails, slice, seed, phase[seed]);
            finish(rails, phase);
        }
        if (iteration > 3U && reached > 0.9995 * before) break;
    }

    }
    result.offsets.resize(count);
    for (std::size_t symbol = 0; symbol < count; ++symbol) result.offsets[symbol] = place(static_cast<double>(symbol)) / static_cast<double>(up);
    while (!result.offsets.empty() && result.offsets.back() > static_cast<double>(samples.size())) { result.offsets.pop_back(); result.symbols.pop_back(); }
    result.carrier = zero + (carrier.phase[count - 1U] - carrier.phase.front() + (final_phase.back() - final_phase.front()) / (2.0 * pi)) /
        static_cast<double>(count - 1U) * rate;
    return result;
}

TrackedTones track_tones(const std::vector<Complex>& samples, const double samples_per_symbol, const unsigned states) {
    TrackedTones result;
    const double rate = 1.0 / samples_per_symbol;
    if (static_cast<double>(samples.size()) * rate < 40.0) return result;
    const SymbolSampler sampler(samples, rate, std::nullopt, 2U);
    const double edge = std::max(sampler.width(), 0.02 * samples_per_symbol) * 1.15;
    const auto signal = sampler.shape([edge](const double f) { return std::clamp((0.55 * edge - f) / (0.05 * edge), 0.0, 1.0); });
    const double step = sampler.step();
    const auto count = static_cast<std::size_t>(static_cast<double>(samples.size()) * rate) - 1U;
    const auto phase = estimation::detail::phase_track(signal);
    const auto phase_at = [&](const double symbol) {
        const double position = std::clamp(symbol * step, 0.0, static_cast<double>(phase.size()) - 2.0);
        const auto left = static_cast<std::size_t>(position);
        const double fraction = position - static_cast<double>(left);
        return phase[left] * (1.0 - fraction) + phase[left + 1U] * fraction;
    };
    // Tone spacing and center from the phase gained per symbol at the start.
    estimation::detail::LevelFit fit;
    std::vector<double> advance(std::min<std::size_t>(count - 2U, 1024U));
    for (std::size_t trial = 0; trial < timing_steps; ++trial) {
        const double timing = 1.0 + static_cast<double>(trial) / timing_steps;
        for (std::size_t symbol = 0; symbol < advance.size(); ++symbol)
            advance[symbol] = phase_at(static_cast<double>(symbol) + timing + 1.0) - phase_at(static_cast<double>(symbol) + timing);
        auto next = estimation::detail::fit_levels(advance, states);
        if (next.likelihood > fit.likelihood) fit = std::move(next);
    }
    const double lowest = fit.center - 0.5 * fit.spacing * (states - 1.0);
    const auto points = static_cast<unsigned>(std::clamp(std::ceil(4.0 * edge), 16.0, 64.0));
    std::vector<Complex> tones(static_cast<std::size_t>(states) * points);
    for (unsigned tone = 0; tone < states; ++tone)
        for (unsigned point = 0; point < points; ++point)
            tones[tone * points + point] = turn(-(lowest + fit.spacing * tone) * (point + 0.5) / points) / static_cast<double>(points);
    std::vector<Complex> cut(points);
    const auto correlate = [&](const double start, std::vector<double>& magnitude) {
        double energy = 0.0;
        for (unsigned point = 0; point < points; ++point) {
            cut[point] = interpolate(signal, (start + (point + 0.5) / points) * step);
            energy += std::norm(cut[point]);
        }
        for (unsigned tone = 0; tone < states; ++tone) {
            Complex sum{0.0, 0.0};
            for (unsigned point = 0; point < points; ++point) sum += cut[point] * tones[tone * points + point];
            magnitude[tone] = std::abs(sum);
        }
        return energy / points;
    };
    // Timing: the best tone matches best when the cut lies on the symbol.
    const std::size_t blocks = std::max<std::size_t>(1U, count / timing_block);
    std::vector<Complex> phasors(blocks, {0.0, 0.0});
    std::vector<double> magnitude(states);
    for (std::size_t symbol = 0; symbol < std::min(count, blocks * timing_block); ++symbol) {
        for (unsigned part = 0; part < 8U; ++part) {
            correlate(static_cast<double>(symbol) + part / 8.0, magnitude);
            const double top = *std::max_element(magnitude.begin(), magnitude.end());
            phasors[symbol / timing_block] += top * top * turn(-static_cast<double>(part) / 8.0);
        }
    }
    const auto timing = timing_track(phasors, 1.0);
    const double expected_margin = 1.0 - std::abs(std::sin(pi * fit.spacing) / (pi * fit.spacing + 1e-12));
    double margin = 0.0;
    double total = 0.0;
    double noise = 0.0;
    for (std::size_t symbol = 0; symbol < count; ++symbol) {
        const double start = static_cast<double>(symbol) + at_symbol(timing, static_cast<double>(symbol));
        if ((start + 1.0) * step > static_cast<double>(samples.size() * sampler.up())) break;
        const double energy = correlate(start, magnitude);
        const auto top = static_cast<unsigned>(std::max_element(magnitude.begin(), magnitude.end()) - magnitude.begin());
        double next = 0.0;
        for (unsigned tone = 0; tone < states; ++tone) if (tone != top) next = std::max(next, magnitude[tone]);
        margin += magnitude[top] - next;
        total += magnitude[top];
        noise += std::max(0.0, energy - magnitude[top] * magnitude[top]);
        const double level = lowest + fit.spacing * top;
        const double error = std::clamp(phase_at(start + 1.0) - phase_at(start) - level, -0.45 * fit.spacing, 0.45 * fit.spacing);
        result.error += error * error * rate * rate;
        result.decisions.push_back(top);
        result.frequencies.push_back((level + error) * rate + sampler.center());
        result.magnitudes.push_back(magnitude);
        result.offsets.push_back(start * step / static_cast<double>(sampler.up()));
    }
    if (result.decisions.empty()) return result;
    const double used = static_cast<double>(result.decisions.size());
    result.error /= used;
    result.reliability = total > 0.0 && expected_margin > 1e-6 ? margin / total / expected_margin : 0.0;
    result.noise = std::max(noise / used / std::max(edge, 1.0), 1e-12);
    // Scale the correlations so that the noise above is relative to a unit tone.
    const double unit = total / used;
    for (auto& values : result.magnitudes) for (auto& value : values) value /= unit;
    result.noise /= unit * unit;
    for (unsigned tone = 0; tone < states; ++tone) result.centers.push_back((lowest + fit.spacing * tone) * rate + sampler.center());
    result.found = true;
    return result;
}

namespace {

constexpr unsigned path_points = 8U;   // samples per symbol on the phase path
constexpr int path_reach = 2;          // symbols on either side whose pulse is still felt
constexpr unsigned path_context = 2U * path_reach + 1U;
constexpr unsigned path_states = 1U << (path_context - 1U);

// Frequency at each point of a symbol: a constant and one weight for each symbol around it,
// in cycles per symbol. Least squares over all symbols, so noise averages out.
struct PathPulse {
    std::array<std::array<double, path_context + 1U>, path_points> weights{};

    [[nodiscard]] double frequency(const unsigned point, const unsigned bits) const {
        double value = weights[point][path_context];
        for (unsigned near = 0; near < path_context; ++near)
            value += ((bits >> (path_context - 1U - near)) & 1U ? 1.0 : -1.0) * weights[point][near];
        return value;
    }
    [[nodiscard]] double index() const {
        double sum = 0.0;
        for (const auto& row : weights) for (unsigned near = 0; near < path_context; ++near) sum += row[near];
        return 2.0 * sum / path_points;
    }
    [[nodiscard]] double carrier() const {
        double sum = 0.0;
        for (const auto& row : weights) sum += row[path_context];
        return sum / path_points;
    }
};

PathPulse measure_pulse(const std::vector<double>& turns, const std::vector<std::uint8_t>& decisions) {
    constexpr unsigned unknowns = path_context + 1U;
    std::array<std::array<double, unknowns>, unknowns> normal{};
    std::array<std::array<double, unknowns>, path_points> right{};
    std::array<double, unknowns> row{};
    row[path_context] = 1.0;
    for (std::size_t symbol = path_reach; symbol + path_reach < decisions.size(); ++symbol) {
        for (unsigned near = 0; near < path_context; ++near) row[near] = decisions[symbol + near - path_reach] ? 1.0 : -1.0;
        for (unsigned a = 0; a < unknowns; ++a) {
            for (unsigned b = 0; b < unknowns; ++b) normal[a][b] += row[a] * row[b];
            for (unsigned point = 0; point < path_points; ++point)
                right[point][a] += row[a] * turns[symbol * path_points + point] * path_points;
        }
    }
    for (unsigned a = 0; a < unknowns; ++a) normal[a][a] += 1e-3 * (normal[a][a] + 1.0);
    // Gauss-Jordan: the matrix is symmetric and positive definite.
    for (unsigned pivot = 0; pivot < unknowns; ++pivot) {
        const double scale = 1.0 / normal[pivot][pivot];
        for (auto& value : normal[pivot]) value *= scale;
        for (auto& values : right) values[pivot] *= scale;
        for (unsigned other = 0; other < unknowns; ++other) {
            if (other == pivot) continue;
            const double factor = normal[other][pivot];
            for (unsigned column = 0; column < unknowns; ++column) normal[other][column] -= factor * normal[pivot][column];
            for (auto& values : right) values[other] -= factor * values[pivot];
        }
    }
    PathPulse pulse;
    // A pulse is symmetric in time, which halves the noise of the measurement.
    for (unsigned point = 0; point < path_points; ++point) {
        for (unsigned near = 0; near < path_context; ++near)
            pulse.weights[point][near] = 0.5 * (right[point][near] + right[path_points - 1U - point][path_context - 1U - near]);
        pulse.weights[point][path_context] = right[point][path_context];
    }
    return pulse;
}

struct PathResult {
    std::vector<std::uint8_t> decisions;
    std::vector<double> margins;  // metric lost by the best path with the other decision
    double match{0.0};
};

// Viterbi search over phase paths. Each survivor carries its own estimate of the carrier phase
// and frequency, so a drifting carrier needs no separate loop and no known start.
PathResult best_path(const std::vector<Complex>& cut, const PathPulse& pulse) {
    constexpr unsigned branches = 2U * path_states;
    std::array<std::array<Complex, path_points>, branches> expected{};
    std::array<double, branches> gain{};
    for (unsigned branch = 0; branch < branches; ++branch) {
        double phase = 0.0;
        for (unsigned point = 0; point < path_points; ++point) {
            const double step = pulse.frequency(point, branch) / path_points;
            expected[branch][point] = turn(-(phase + 0.5 * step)) / static_cast<double>(path_points);
            phase += step;
        }
        gain[branch] = phase;
    }
    struct Survivor { double metric{0.0}, phase{0.0}, drift{0.0}; };
    std::array<Survivor, path_states> now{};
    std::array<Survivor, path_states> next{};
    const std::size_t count = cut.size() / path_points;
    std::vector<std::uint8_t> from(count * path_states);  // the bit that left the context
    std::vector<float> lead(count * path_states);
    constexpr double phase_gain = 0.12;
    constexpr double drift_gain = 0.004;
    double level = 0.0;
    for (const auto value : cut) level += std::abs(value);
    level = std::max(level / static_cast<double>(std::max<std::size_t>(cut.size(), 1U)), 1e-30);
    for (std::size_t symbol = 0; symbol < count; ++symbol) {
        for (unsigned state = 0; state < path_states; ++state) {
            std::array<Survivor, 2> options{};
            for (unsigned oldest = 0; oldest < 2U; ++oldest) {
                // The branch holds all bits around this symbol, oldest first.
                const unsigned branch = (oldest << (path_context - 1U)) | state;
                const Survivor& before = now[branch >> 1U];
                Complex sum{0.0, 0.0};
                for (unsigned point = 0; point < path_points; ++point)
                    sum += cut[symbol * path_points + point] * expected[branch][point];
                sum /= level;
                double phase = before.phase;
                if (symbol == 0U) phase = std::arg(sum) / (2.0 * pi);
                sum *= turn(-phase);
                const double error = std::clamp(sum.imag(), -1.0, 1.0) / (2.0 * pi);
                auto& option = options[oldest];
                option.metric = before.metric + sum.real();
                option.drift = before.drift + drift_gain * error;
                option.phase = phase + gain[branch] + phase_gain * error + option.drift;
                option.phase -= std::floor(option.phase);
            }
            const unsigned best = options[1].metric > options[0].metric ? 1U : 0U;
            next[state] = options[best];
            from[symbol * path_states + state] = static_cast<std::uint8_t>(best);
            lead[symbol * path_states + state] = static_cast<float>(options[best].metric - options[1U - best].metric);
        }
        now = next;
    }
    PathResult result;
    if (count == 0U) return result;
    unsigned state = 0U;
    for (unsigned other = 1; other < path_states; ++other) if (now[other].metric > now[state].metric) state = other;
    result.match = now[state].metric / static_cast<double>(count);
    std::vector<unsigned> path(count);
    for (std::size_t symbol = count; symbol-- > 0U;) {
        path[symbol] = state;
        state = ((static_cast<unsigned>(from[symbol * path_states + state]) << (path_context - 1U)) | state) >> 1U;
    }
    const auto decided = [](const unsigned value) { return static_cast<std::uint8_t>((value >> path_reach) & 1U); };
    result.decisions.resize(count);
    result.margins.assign(count, 1e6);
    for (std::size_t symbol = 0; symbol < count; ++symbol) result.decisions[symbol] = decided(path[symbol]);
    // Where a rival path joined the best one, its lead bounds every decision on which they differ.
    for (std::size_t symbol = 1; symbol < count; ++symbol) {
        const double margin = lead[symbol * path_states + path[symbol]];
        unsigned rival = ((static_cast<unsigned>(1U - from[symbol * path_states + path[symbol]]) << (path_context - 1U)) | path[symbol]) >> 1U;
        std::size_t at = symbol - 1U;
        for (unsigned depth = 0; depth < 24U && rival != path[at]; ++depth) {
            if (decided(rival) != result.decisions[at]) result.margins[at] = std::min(result.margins[at], margin);
            if (at == 0U) break;
            rival = ((static_cast<unsigned>(from[at * path_states + rival]) << (path_context - 1U)) | rival) >> 1U;
            --at;
        }
    }
    return result;
}

}  // namespace

TrackedPhase track_phase_path(const std::vector<Complex>& samples, const double samples_per_symbol, const TrackedTones& first) {
    TrackedPhase result;
    const std::size_t count = first.decisions.size();
    if (!first.found || count < 40U) return result;
    const double rate = 1.0 / samples_per_symbol;
    const SymbolSampler sampler(samples, rate, std::nullopt, 2U);
    const double edge = std::max(sampler.width(), 0.02 * samples_per_symbol) * 1.15;
    const auto signal = sampler.shape([edge](const double f) { return std::clamp((0.55 * edge - f) / (0.05 * edge), 0.0, 1.0); });
    const auto phase = estimation::detail::phase_track(signal);
    const double up = static_cast<double>(sampler.up());
    std::vector<Complex> cut(count * path_points);
    std::vector<double> turns(count * path_points);
    const auto phase_at = [&](const double position) {
        const double inside = std::clamp(position, 0.0, static_cast<double>(phase.size()) - 2.0);
        const auto left = static_cast<std::size_t>(inside);
        const double fraction = inside - static_cast<double>(left);
        return phase[left] * (1.0 - fraction) + phase[left + 1U] * fraction;
    };
    double energy = 0.0;
    for (std::size_t symbol = 0; symbol < count; ++symbol) {
        const double start = first.offsets[symbol] * up;
        const double length = (symbol + 1U < count ? first.offsets[symbol + 1U] * up - start : sampler.step()) / path_points;
        for (unsigned point = 0; point < path_points; ++point) {
            const std::size_t at = symbol * path_points + point;
            cut[at] = interpolate(signal, start + (point + 0.5) * length);
            energy += std::norm(cut[at]);
            turns[at] = phase_at(start + (point + 1.0) * length) - phase_at(start + point * length);
        }
    }
    result.decisions.assign(first.decisions.begin(), first.decisions.end());
    PathPulse pulse;
    PathResult path;
    for (unsigned pass = 0; pass < 5U; ++pass) {
        pulse = measure_pulse(turns, result.decisions);
        path = best_path(cut, pulse);
        result.decisions = path.decisions;
    }
    double level = 0.0;
    for (const auto value : cut) level += std::abs(value);
    level /= static_cast<double>(cut.size());
    energy /= static_cast<double>(cut.size()) * level * level;
    const double match = std::clamp(path.match, 0.0, std::sqrt(energy));
    result.coherence = match / std::sqrt(energy);
    result.snr = match * match * std::max(edge, 1.0) / std::max(energy - match * match, 1e-4);
    result.llrs.resize(count);
    for (std::size_t symbol = 0; symbol < count; ++symbol) {
        const double value = 2.0 * result.snr * std::min(path.margins[symbol], 4.0) / std::max(match, 1e-3);
        result.llrs[symbol] = result.decisions[symbol] ? value : -value;
    }
    result.offsets = first.offsets;
    result.index = pulse.index();
    result.carrier = pulse.carrier() * rate + sampler.center();
    result.found = true;
    return result;
}

}  // namespace sih::receiver::detail
