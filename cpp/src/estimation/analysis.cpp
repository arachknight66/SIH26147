#include "sih/estimation/analysis.hpp"

#include "sih/dsp/spectral.hpp"
#include "sih/estimation/modulation.hpp"
#include "sih/estimation/symbol_rate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace sih::estimation {
namespace {

constexpr double pi = 3.14159265358979323846;

double clamp01(const double value) { return std::clamp(value, 0.0, 1.0); }

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2U);
    std::nth_element(values.begin(), middle, values.end());
    double result = *middle;
    if (values.size() % 2U == 0U) {
        const auto lower = std::max_element(values.begin(), middle);
        result = (result + *lower) / 2.0;
    }
    return result;
}

std::vector<std::complex<double>> normalize(std::span<const std::complex<float>> input) {
    std::complex<double> mean{0.0, 0.0};
    for (const auto value : input) mean += static_cast<std::complex<double>>(value);
    mean /= static_cast<double>(input.size());
    double power = 0.0;
    for (const auto value : input) power += std::norm(static_cast<std::complex<double>>(value) - mean);
    power /= static_cast<double>(input.size());
    const double scale = std::sqrt(power);
    std::vector<std::complex<double>> output;
    output.reserve(input.size());
    for (const auto value : input) output.push_back((static_cast<std::complex<double>>(value) - mean) / scale);
    return output;
}

double power_cfo(const std::vector<std::complex<double>>& samples, const unsigned order) {
    std::complex<double> correlation{0.0, 0.0};
    auto previous = std::pow(samples.front(), order);
    for (std::size_t index = 1; index < samples.size(); ++index) {
        const auto current = std::pow(samples[index], order);
        correlation += current * std::conj(previous);
        previous = current;
    }
    const double coarse = std::arg(correlation) / (2.0 * pi * static_cast<double>(order));
    std::vector<double> estimates{coarse};
    for (const std::size_t lag : {16U, 64U, 256U}) {
        if (samples.size() <= lag * 4U) continue;
        std::complex<double> delayed{0.0, 0.0};
        for (std::size_t index = 0; index + lag < samples.size(); ++index) {
            delayed += std::pow(samples[index + lag], order) *
                       std::conj(std::pow(samples[index], order));
        }
        const double wrapped = std::arg(delayed) /
            (2.0 * pi * static_cast<double>(order) * static_cast<double>(lag));
        const double spacing = 1.0 / (static_cast<double>(order) * static_cast<double>(lag));
        estimates.push_back(wrapped + std::round((coarse - wrapped) / spacing) * spacing);
    }
    return median(estimates);
}

double delayed_correlation_peak(const std::vector<std::complex<double>>& samples) {
    double best = 0.0;
    const auto maximum_lag = std::min<std::size_t>(512U, samples.size() / 4U);
    for (std::size_t lag = 16U; lag <= maximum_lag; ++lag) {
        std::complex<double> correlation{0.0, 0.0};
        double left_power = 0.0;
        double right_power = 0.0;
        for (std::size_t index = 0; index + lag < samples.size(); ++index) {
            correlation += samples[index + lag] * std::conj(samples[index]);
            left_power += std::norm(samples[index]);
            right_power += std::norm(samples[index + lag]);
        }
        best = std::max(best, std::abs(correlation) /
            std::sqrt(std::max(left_power * right_power, 1e-30)));
    }
    return best;
}

void spectral_estimates(
    std::span<const std::complex<float>> samples, const AnalysisConfig& config,
    Estimate& snr, Estimate& bandwidth) {
    dsp::SpectralConfig spectral;
    spectral.fft_size = 1024U;
    while (spectral.fft_size > samples.size() && spectral.fft_size > 64U) spectral.fft_size /= 2U;
    spectral.hop_size = spectral.fft_size / 2U;
    spectral.sample_rate_hz = config.sample_rate_hz;
    spectral.max_stft_frames = 0U;
    dsp::SpectralAnalyzer analyzer(spectral);
    analyzer.update(samples); analyzer.finish();
    const auto result = analyzer.result();
    std::vector<double> powers(result.psd->begin(), result.psd->end());
    const double floor = std::max(median(powers), 1e-20);
    std::vector<double> excess(powers.size());
    std::transform(powers.begin(), powers.end(), excess.begin(), [&](double p) { return std::max(0.0, p - floor); });
    const double signal_power = std::accumulate(excess.begin(), excess.end(), 0.0);
    if (signal_power <= floor * static_cast<double>(powers.size()) * 0.05) {
        snr = {std::nullopt, std::nullopt, "dB", Validity::unavailable, "no resolvable signal above PSD floor"};
        bandwidth = {std::nullopt, std::nullopt, result.frequency_unit, Validity::unavailable, "occupied power unavailable"};
        return;
    }
    std::vector<std::size_t> order(powers.size());
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) { return (*result.frequencies)[a] < (*result.frequencies)[b]; });
    const double tail = signal_power * 0.005;
    double cumulative = 0.0; std::size_t low = 0;
    while (low + 1U < order.size() && cumulative + excess[order[low]] < tail) cumulative += excess[order[low++]];
    cumulative = 0.0; std::size_t high = order.size() - 1U;
    while (high > low && cumulative + excess[order[high]] < tail) cumulative += excess[order[high--]];
    const double bin_width = std::abs((*result.frequencies)[1] - (*result.frequencies)[0]);
    const double occupied = (*result.frequencies)[order[high]] - (*result.frequencies)[order[low]] + bin_width;
    const double noise_power = floor * static_cast<double>(high - low + 1U);
    snr = {10.0 * std::log10(std::max(signal_power / std::max(noise_power, 1e-20), 1e-12)),
           3.0, "dB", Validity::unreliable, "Welch excess power over median PSD floor"};
    bandwidth = {occupied, 2.0 * bin_width, result.frequency_unit, Validity::valid,
                 "99% occupied excess power interval"};
}

}  // namespace

AnalysisResult analyze_window(
    const std::span<const std::complex<float>> input, const AnalysisConfig& config) {
    if (config.schema_version != 1U) throw std::invalid_argument("unsupported analysis schema version");
    if (input.size() < 256U) {
        AnalysisResult short_result;
        short_result.processed_samples = input.size();
        short_result.status = InferenceStatus::unknown;
        short_result.diagnostics.push_back("INSUFFICIENT_SAMPLES");
        return short_result;
    }
    for (const auto value : input) if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) throw std::invalid_argument("analysis input contains NaN or infinity");
    double power = 0.0; for (const auto value : input) power += std::norm(value); power /= input.size();
    if (!(power > 1e-16)) {
        AnalysisResult silent_result;
        silent_result.processed_samples = input.size();
        silent_result.status = InferenceStatus::unknown;
        silent_result.diagnostics.push_back("NO_MEASURABLE_POWER");
        return silent_result;
    }

    AnalysisResult result; result.processed_samples = input.size();
    spectral_estimates(input, config, result.snr, result.occupied_bandwidth);
    const auto samples = normalize(input);
    if (!config.complex_input) {
        result.carrier_offset = {std::nullopt, std::nullopt, config.sample_rate_hz ? "Hz" : "cycles/sample",
            Validity::unavailable, "carrier offset is not identifiable from an unselected real passband"};
        result.rate_candidates = estimate_symbol_rates(samples, config);
        if (!result.rate_candidates.empty()) {
            const auto best_rate = result.rate_candidates.front();
            const double scale = config.sample_rate_hz.value_or(1.0);
            result.symbol_rate = {best_rate.symbol_rate * scale, scale / static_cast<double>(samples.size()),
                config.sample_rate_hz ? "Hz" : "symbols/sample", Validity::unreliable,
                "real-signal symbol-rate line; modulation inference unavailable"};
        }
        result.status = InferenceStatus::unknown;
        result.diagnostics.push_back("COMPLEX_IQ_REQUIRED_FOR_MODULATION_INFERENCE");
        return result;
    }
    const std::array<double, 3> cfos{power_cfo(samples, 2), power_cfo(samples, 4), power_cfo(samples, 8)};
    const double cfo = median({cfos[0], cfos[1], cfos[2]});
    const double scale = config.sample_rate_hz.value_or(1.0);
    result.carrier_offset = {cfo * scale, std::abs(cfos[2] - cfos[1]) * scale,
        config.sample_rate_hz ? "Hz" : "cycles/sample", Validity::unreliable,
        "median of second-, fourth-, and eighth-power carrier candidates"};
    result.rate_candidates = estimate_symbol_rates(samples, config);
    if (result.rate_candidates.empty()) {
        result.symbol_rate = {std::nullopt, std::nullopt,
            config.sample_rate_hz ? "Hz" : "symbols/sample", Validity::unavailable,
            "no symbol-rate line above the noise"};
        result.status = InferenceStatus::unknown;
        result.diagnostics.push_back("SYMBOL_RATE_UNRESOLVED");
        return result;
    }
    const auto best_rate = result.rate_candidates.front();
    result.symbol_rate = {best_rate.symbol_rate * scale, scale / static_cast<double>(samples.size()),
        config.sample_rate_hz ? "Hz" : "symbols/sample",
        best_rate.score >= 2.0 * rate_detection_threshold ? Validity::valid : Validity::unreliable,
        "symbol-rate spectral line above local noise"};
    result.modulation_candidates = classify_modulation(samples, best_rate.symbol_rate);
    const double cp_score = delayed_correlation_peak(samples);
    double crest_factor = 0.0;
    for (const auto value : samples) crest_factor = std::max(crest_factor, std::abs(value));
    const double bandwidth_scale = config.sample_rate_hz.value_or(1.0);
    const double normalized_bandwidth = result.occupied_bandwidth.value.value_or(0.0) / bandwidth_scale;
    const bool multicarrier_like = cp_score > 0.12 && normalized_bandwidth > 0.20 && crest_factor > 3.0;
    if (multicarrier_like) {
        result.modulation_candidates.push_back({
            "OFDM/multicarrier", "UNSUPPORTED", clamp01(cp_score / 0.22),
            InferenceStatus::unsupported, 0.0, 0.0,
            {"wide occupied bandwidth", "delayed-correlation peak consistent with cyclic prefix"},
            {"outside configured single-carrier modulation set"}});
    }
    std::sort(result.modulation_candidates.begin(), result.modulation_candidates.end(),
        [](const auto& left, const auto& right) { return left.score > right.score; });

    if (!result.modulation_candidates.empty() && config.temporal_windows > 1U &&
        samples.size() / config.temporal_windows >= 256U) {
        const auto global_family = result.modulation_candidates.front().family;
        std::size_t matches = 0U;
        std::size_t checked = 0U;
        for (std::size_t window = 0; window < config.temporal_windows; ++window) {
            const auto begin = window * samples.size() / config.temporal_windows;
            const auto end = (window + 1U) * samples.size() / config.temporal_windows;
            // A shorter window cannot settle the type, so it says nothing about consistency.
            if (static_cast<double>(end - begin) * best_rate.symbol_rate < 256.0) continue;
            ++checked;
            std::vector<std::complex<double>> portion(samples.begin() + static_cast<std::ptrdiff_t>(begin),
                                                       samples.begin() + static_cast<std::ptrdiff_t>(end));
            const auto local = classify_modulation(portion, best_rate.symbol_rate);
            if (!local.empty() && local.front().family == global_family) ++matches;
        }
        result.temporal_consistency = checked == 0U ? 1.0
            : static_cast<double>(matches) / static_cast<double>(checked);
    } else {
        result.temporal_consistency = 1.0;
    }
    for (auto& candidate : result.modulation_candidates) {
        candidate.temporal_consistency = result.temporal_consistency;
        candidate.score *= 0.8 + 0.2 * result.temporal_consistency;
    }
    std::sort(result.modulation_candidates.begin(), result.modulation_candidates.end(),
        [](const auto& left, const auto& right) { return left.score > right.score; });
    if (result.modulation_candidates.size() > config.maximum_candidates) result.modulation_candidates.resize(config.maximum_candidates);
    const double top = result.modulation_candidates.empty() ? 0.0 : result.modulation_candidates[0].score;
    const double second = result.modulation_candidates.size() < 2U ? 0.0 : result.modulation_candidates[1].score;
    if (multicarrier_like && !result.modulation_candidates.empty() &&
        result.modulation_candidates.front().family == "UNSUPPORTED") result.status = InferenceStatus::unsupported;
    else if (top < config.unknown_threshold) result.status = InferenceStatus::unknown;
    else if (top - second < config.ambiguity_margin) result.status = InferenceStatus::ambiguous;
    else result.status = InferenceStatus::candidate;
    if (result.modulation_candidates.empty()) result.diagnostics.push_back("MODULATION_UNRESOLVED");
    for (auto& candidate : result.modulation_candidates) candidate.status = result.status;
    return result;
}

}  // namespace sih::estimation
