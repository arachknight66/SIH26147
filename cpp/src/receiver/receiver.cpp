#include "sih/receiver/receiver.hpp"

#include "tracking.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace sih::receiver {
namespace {

constexpr double pi = 3.14159265358979323846;

struct Constellation {
    std::vector<std::complex<double>> points;
    std::vector<std::vector<std::uint8_t>> bits;
    std::size_t bits_per_symbol{0};
    unsigned rotational_order{1};
};

unsigned gray(const unsigned value) { return value ^ (value >> 1U); }

std::vector<std::uint8_t> integer_bits(const unsigned value, const unsigned width) {
    std::vector<std::uint8_t> result(width);
    for (unsigned bit = 0; bit < width; ++bit) {
        result[bit] = static_cast<std::uint8_t>((value >> (width - bit - 1U)) & 1U);
    }
    return result;
}

Constellation make_constellation(const std::string& modulation) {
    if (modulation == "BPSK") {
        return {{{-1.0, 0.0}, {1.0, 0.0}}, {{0}, {1}}, 1U, 2U};
    }
    if (modulation == "QPSK" || modulation == "OQPSK") {
        const double scale = 1.0 / std::sqrt(2.0);
        return {{{scale, scale}, {-scale, scale}, {-scale, -scale}, {scale, -scale}},
                {{1, 1}, {0, 1}, {0, 0}, {1, 0}}, 2U, 4U};
    }
    if (modulation == "8PSK") {
        Constellation result; result.bits_per_symbol = 3U; result.rotational_order = 8U;
        for (unsigned index = 0; index < 8U; ++index) {
            result.points.push_back(std::polar(1.0, 2.0 * pi * index / 8.0));
            result.bits.push_back(integer_bits(gray(index), 3U));
        }
        return result;
    }
    unsigned side = 0U;
    if (modulation == "16-QAM") side = 4U;
    if (modulation == "64-QAM") side = 8U;
    if (modulation == "256-QAM") side = 16U;
    if (!side) return {};
    const unsigned axis_bits = static_cast<unsigned>(std::log2(side));
    Constellation result; result.bits_per_symbol = 2U * axis_bits; result.rotational_order = 4U;
    double power = 0.0;
    for (unsigned q_row = 0; q_row < side; ++q_row) {
        for (unsigned i_column = 0; i_column < side; ++i_column) {
            const double i_value = 2.0 * i_column - side + 1.0;
            const double q_value = side - 1.0 - 2.0 * q_row;
            result.points.emplace_back(i_value, q_value);
            power += i_value * i_value + q_value * q_value;
            const auto q_bits = integer_bits(gray(q_row), axis_bits);
            const auto i_bits = integer_bits(gray(i_column), axis_bits);
            std::vector<std::uint8_t> label;
            label.reserve(2U * axis_bits);
            for (unsigned bit = 0; bit < axis_bits; ++bit) {
                label.push_back(q_bits[bit]);
                label.push_back(i_bits[bit]);
            }
            result.bits.push_back(std::move(label));
        }
    }
    const double rms = std::sqrt(power / result.points.size());
    for (auto& point : result.points) point /= rms;
    return result;
}

std::vector<double> rrc_taps(const double sps, const double alpha) {
    const auto half = static_cast<int>(std::ceil(6.0 * sps));
    std::vector<double> taps;
    taps.reserve(2U * half + 1U);
    for (int index = -half; index <= half; ++index) {
        const double t = static_cast<double>(index) / sps;
        double value = 0.0;
        if (std::abs(t) < 1e-12) {
            value = 1.0 - alpha + 4.0 * alpha / pi;
        } else if (std::abs(std::abs(4.0 * alpha * t) - 1.0) < 1e-9) {
            value = alpha / std::sqrt(2.0) * ((1.0 + 2.0 / pi) * std::sin(pi / (4.0 * alpha)) +
                    (1.0 - 2.0 / pi) * std::cos(pi / (4.0 * alpha)));
        } else {
            value = (std::sin(pi * t * (1.0 - alpha)) + 4.0 * alpha * t *
                    std::cos(pi * t * (1.0 + alpha))) /
                    (pi * t * (1.0 - std::pow(4.0 * alpha * t, 2.0)));
        }
        taps.push_back(value);
    }
    const double energy = std::inner_product(taps.begin(), taps.end(), taps.begin(), 0.0);
    for (auto& tap : taps) tap /= std::sqrt(energy);
    return taps;
}

std::vector<std::complex<double>> filter(
    const std::vector<std::complex<double>>& samples, const std::vector<double>& taps) {
    std::vector<std::complex<double>> result(samples.size(), {0.0, 0.0});
    const auto half = taps.size() / 2U;
    for (std::size_t index = 0; index < samples.size(); ++index) {
        for (std::size_t tap = 0; tap < taps.size(); ++tap) {
            const auto source = static_cast<std::ptrdiff_t>(index) + static_cast<std::ptrdiff_t>(tap) -
                                static_cast<std::ptrdiff_t>(half);
            if (source >= 0 && source < static_cast<std::ptrdiff_t>(samples.size())) {
                result[index] += samples[static_cast<std::size_t>(source)] * taps[tap];
            }
        }
    }
    return result;
}

std::complex<double> interpolate(const std::vector<std::complex<double>>& samples, const double position) {
    if (position <= 0.0) return samples.front();
    const auto lower = static_cast<std::size_t>(position);
    if (lower + 1U >= samples.size()) return samples.back();
    const double fraction = position - static_cast<double>(lower);
    return samples[lower] * (1.0 - fraction) + samples[lower + 1U] * fraction;
}

struct Fit {
    double error{std::numeric_limits<double>::infinity()};
    double timing{0.0};
    double phase{0.0};
    double scale{1.0};
    std::vector<std::complex<double>> symbols;
    std::vector<double> offsets;
};

Fit fit_signal(
    const std::vector<std::complex<double>>& samples, const Constellation& constellation,
    const ReceiverConfig& config, const double cfo) {
    Fit best;
    const double timing_step = 0.125;
    const double phase_span = 2.0 * pi / constellation.rotational_order;
    const unsigned phase_steps = config.phase_reference_radians ? 1U : 48U;
    for (double timing = 0.0; timing < config.samples_per_symbol; timing += timing_step) {
        std::vector<std::complex<double>> symbols;
        std::vector<double> offsets;
        for (double position = timing; position < samples.size(); position += config.samples_per_symbol) {
            symbols.push_back(interpolate(samples, position) * std::polar(1.0, -2.0 * pi * cfo * position));
            offsets.push_back(position);
        }
        if (symbols.size() < 32U) continue;
        double power = 0.0; for (const auto value : symbols) power += std::norm(value);
        const double scale = std::sqrt(power / symbols.size());
        for (unsigned phase_step = 0; phase_step < phase_steps; ++phase_step) {
            const double phase = config.phase_reference_radians.value_or(phase_span * phase_step / phase_steps);
            const auto rotation = std::polar(1.0, -phase);
            double error = 0.0;
            const std::size_t stride = std::max<std::size_t>(1U, symbols.size() / 2048U);
            std::size_t used = 0U;
            for (std::size_t index = config.acquisition_symbols; index < symbols.size(); index += stride) {
                const auto value = symbols[index] * rotation / scale;
                double nearest = std::numeric_limits<double>::infinity();
                for (const auto point : constellation.points) nearest = std::min(nearest, std::norm(value - point));
                error += nearest; ++used;
            }
            error /= std::max<std::size_t>(used, 1U);
            if (error < best.error) best = {error, timing, phase, scale, symbols, offsets};
        }
    }
    return best;
}

// Lock needs a decision error below this share of what random symbols give.
constexpr double lock_share = 0.55;

// Mean squared distance to the nearest point for symbols with no phase lock.
double chance_error(const Constellation& constellation) {
    const double count = static_cast<double>(constellation.points.size());
    if (constellation.points.size() >= 16U) return 1.0 / (count - 1.0);
    return 2.0 - 2.0 * std::sin(pi / count) * count / pi;
}

ReceiverResult demodulate_linear(
    const std::vector<std::complex<double>>& raw, const ReceiverConfig& config,
    const Constellation& constellation) {
    ReceiverResult result;
    result.symbols = std::make_shared<std::vector<std::complex<float>>>();
    result.hard_bits = std::make_shared<std::vector<std::uint8_t>>();
    result.soft_llrs = std::make_shared<std::vector<float>>();
    result.sample_offsets = std::make_shared<std::vector<double>>();
    result.modulation = config.modulation;
    result.bits_per_symbol = constellation.bits_per_symbol;
    // A caller that declares the carrier and its phase wants exactly that reference.
    // Otherwise the clock and the carrier are followed through the window.
    const bool declared = config.carrier_reference_cycles_per_sample && config.phase_reference_radians;
    const bool staggered = config.modulation == "OQPSK";
    Fit fit;
    double cfo = 0.0;
    if (declared && !staggered) {
        cfo = *config.carrier_reference_cycles_per_sample;
        fit = fit_signal(raw, constellation, config, cfo);
        if (config.pulse_shape == "rrc" || config.pulse_shape == "auto") {
            const auto filtered = filter(raw, rrc_taps(config.samples_per_symbol, config.rrc_rolloff));
            auto filtered_fit = fit_signal(filtered, constellation, config, cfo);
            if (config.pulse_shape == "rrc" || filtered_fit.error < fit.error) fit = std::move(filtered_fit);
        }
    } else {
        auto tracked = detail::track_linear(raw, config.samples_per_symbol, constellation.points,
                                            constellation.rotational_order, staggered,
                                            config.carrier_reference_cycles_per_sample);
        if (staggered) {
            // Staggered rails change twice per symbol, so a measured rate can be twice
            // the true one. Only the true rate makes the symbols fall on the points.
            auto slower = detail::track_linear(raw, 2.0 * config.samples_per_symbol, constellation.points,
                                               constellation.rotational_order, staggered,
                                               config.carrier_reference_cycles_per_sample);
            if (slower.found && (!tracked.found || slower.error < tracked.error) &&
                slower.error < lock_share * chance_error(constellation)) {
                tracked = std::move(slower);
                result.diagnostics.push_back({core::Severity::warning, "OQPSK_RATE_HALVED",
                    "The symbols fit only at half of the configured symbol rate.", ""});
            }
        }
        if (tracked.found) {
            cfo = tracked.carrier;
            fit.error = tracked.error;
            fit.timing = tracked.offsets.empty() ? 0.0 : tracked.offsets.front();
            fit.symbols = std::move(tracked.symbols);
            fit.offsets = std::move(tracked.offsets);
        }
    }
    if (!std::isfinite(fit.error) || fit.symbols.size() <= config.acquisition_symbols) {
        result.acquisition_status = AcquisitionStatus::insufficient_data;
        result.diagnostics.push_back({core::Severity::warning, "RECEIVER_INSUFFICIENT_DATA",
            "Not enough symbols remained after acquisition.", ""});
        return result;
    }
    result.carrier_offset = cfo * config.sample_rate_hz.value_or(1.0);
    result.carrier_offset_unit = config.sample_rate_hz ? "Hz" : "cycles/sample";
    result.timing_offset_samples = fit.timing;
    result.timing_error = fit.error;
    result.carrier_error = fit.error;
    result.evm_percent = 100.0 * std::sqrt(fit.error);
    result.noise_variance = config.noise_variance.value_or(std::max(fit.error, 1e-8));
    const auto rotation = std::polar(1.0, -fit.phase);
    for (std::size_t symbol_index = config.acquisition_symbols; symbol_index < fit.symbols.size(); ++symbol_index) {
        const auto value = fit.symbols[symbol_index] * rotation / fit.scale;
        std::size_t nearest_index = 0U;
        double nearest = std::numeric_limits<double>::infinity();
        for (std::size_t point = 0; point < constellation.points.size(); ++point) {
            const double distance = std::norm(value - constellation.points[point]);
            if (distance < nearest) { nearest = distance; nearest_index = point; }
        }
        result.symbols->emplace_back(value);
        result.sample_offsets->push_back(fit.offsets[symbol_index]);
        result.hard_bits->insert(result.hard_bits->end(), constellation.bits[nearest_index].begin(),
                                 constellation.bits[nearest_index].end());
        for (std::size_t bit = 0; bit < constellation.bits_per_symbol; ++bit) {
            double distance_zero = std::numeric_limits<double>::infinity();
            double distance_one = std::numeric_limits<double>::infinity();
            for (std::size_t point = 0; point < constellation.points.size(); ++point) {
                auto& target = constellation.bits[point][bit] ? distance_one : distance_zero;
                target = std::min(target, std::norm(value - constellation.points[point]));
            }
            result.soft_llrs->push_back(static_cast<float>((distance_zero - distance_one) / result.noise_variance));
        }
    }
    // Without lock the symbols fall anywhere, and the nearest point is still close
    // by. Lock means clearly closer than such chance agreement.
    result.acquisition_status = fit.error < lock_share * chance_error(constellation) ? AcquisitionStatus::locked : AcquisitionStatus::unlocked;
    result.mapping_status = declared && !staggered ? core::EvidenceStatus::verified : core::EvidenceStatus::unverified;
    if (!declared || staggered) {
        for (unsigned rotation_index = 0; rotation_index < constellation.rotational_order; ++rotation_index) {
            result.unresolved_phase_rotations.push_back(2.0 * pi * rotation_index / constellation.rotational_order);
        }
        result.diagnostics.push_back({core::Severity::info, "PHASE_AMBIGUITY_UNRESOLVED",
            "Carrier lock does not determine the absolute symbol mapping.",
            std::to_string(constellation.rotational_order) + " rotational mappings remain."});
    }
    if (!config.carrier_reference_cycles_per_sample) {
        const double spacing = 1.0 / static_cast<double>(constellation.rotational_order);
        for (int alias = -4; alias <= 4; ++alias) {
            const double candidate = cfo + alias * spacing;
            if (candidate >= -0.5 && candidate < 0.5) result.unresolved_carrier_offsets.push_back(
                candidate * config.sample_rate_hz.value_or(1.0));
        }
        if (result.unresolved_carrier_offsets.size() > 1U) result.diagnostics.push_back({
            core::Severity::info, "CARRIER_ALIAS_UNRESOLVED",
            "Nonlinear carrier acquisition leaves frequency aliases without external band evidence.",
            std::to_string(result.unresolved_carrier_offsets.size()) + " aliases remain."});
    }
    return result;
}

ReceiverResult unsupported_result(const ReceiverConfig& config) {
    ReceiverResult result;
    result.symbols = std::make_shared<std::vector<std::complex<float>>>();
    result.hard_bits = std::make_shared<std::vector<std::uint8_t>>();
    result.soft_llrs = std::make_shared<std::vector<float>>();
    result.sample_offsets = std::make_shared<std::vector<double>>();
    result.modulation = config.modulation;
    result.acquisition_status = AcquisitionStatus::unsupported;
    result.diagnostics.push_back({core::Severity::warning, "RECEIVER_PROFILE_UNSUPPORTED",
        "The requested receiver profile is not implemented in the native core.", config.modulation});
    return result;
}

ReceiverResult demodulate_fsk(const std::vector<std::complex<double>>& samples, const ReceiverConfig& config) {
    unsigned states = 0U;
    if (config.modulation == "2-FSK") states = 2U;
    if (config.modulation == "4-FSK") states = 4U;
    if (config.modulation == "8-FSK") states = 8U;
    if (config.modulation == "MSK") states = 2U;
    if (!states) return unsupported_result(config);
    ReceiverResult result;
    result.symbols = std::make_shared<std::vector<std::complex<float>>>();
    result.hard_bits = std::make_shared<std::vector<std::uint8_t>>();
    result.soft_llrs = std::make_shared<std::vector<float>>();
    result.sample_offsets = std::make_shared<std::vector<double>>();
    result.modulation = config.modulation;
    result.bits_per_symbol = static_cast<std::size_t>(std::log2(states));
    const auto tones = detail::track_tones(samples, config.samples_per_symbol, states);
    if (!tones.found || tones.decisions.size() <= config.acquisition_symbols) {
        result.acquisition_status = AcquisitionStatus::insufficient_data;
        result.diagnostics.push_back({core::Severity::warning, "RECEIVER_INSUFFICIENT_DATA",
            "Not enough symbols remained after acquisition.", ""});
        return result;
    }
    const double noise = config.noise_variance.value_or(tones.noise);
    std::vector<std::vector<std::uint8_t>> labels;
    for (unsigned state = 0; state < states; ++state)
        labels.push_back(integer_bits(gray(state), static_cast<unsigned>(result.bits_per_symbol)));
    for (std::size_t index = config.acquisition_symbols; index < tones.decisions.size(); ++index) {
        const auto& bits = labels[tones.decisions[index]];
        result.hard_bits->insert(result.hard_bits->end(), bits.begin(), bits.end());
        result.symbols->emplace_back(static_cast<float>(tones.frequencies[index]), 0.0F);
        result.sample_offsets->push_back(tones.offsets[index]);
        for (std::size_t bit = 0; bit < result.bits_per_symbol; ++bit) {
            double zero = 0.0;
            double one = 0.0;
            for (unsigned state = 0; state < states; ++state) {
                auto& target = labels[state][bit] ? one : zero;
                target = std::max(target, tones.magnitudes[index][state]);
            }
            result.soft_llrs->push_back(static_cast<float>(2.0 * (one - zero) / noise));
        }
    }
    result.timing_offset_samples = tones.offsets.front();
    result.timing_error = tones.error;
    result.carrier_error = tones.error;
    result.evm_percent = 100.0 * std::sqrt(tones.error) /
        std::max(tones.centers.back() - tones.centers.front(), 1e-8);
    result.noise_variance = noise;
    result.carrier_offset = 0.5 * (tones.centers.front() + tones.centers.back()) * config.sample_rate_hz.value_or(1.0);
    result.carrier_offset_unit = config.sample_rate_hz ? "Hz" : "cycles/sample";
    result.acquisition_status = tones.reliability > 0.6 ? AcquisitionStatus::locked : AcquisitionStatus::unlocked;
    result.mapping_status = core::EvidenceStatus::unverified;
    result.diagnostics.push_back({core::Severity::info, "FSK_TONE_MAPPING_UNVERIFIED",
        "Tone order was mapped to ascending Gray-coded symbols but lacks frame-level confirmation.", ""});
    return result;
}

// Gaussian-shaped two-level frequency modulation. The pulses overlap, so the bits come from the phase path.
ReceiverResult demodulate_gaussian(const std::vector<std::complex<double>>& samples, const ReceiverConfig& config) {
    ReceiverConfig plain = config;
    plain.modulation = "2-FSK";
    auto result = demodulate_fsk(samples, plain);
    result.modulation = config.modulation;
    if (result.hard_bits->empty()) return result;
    const auto path = detail::track_phase_path(samples, config.samples_per_symbol, detail::track_tones(samples, config.samples_per_symbol, 2U));
    if (!path.found) return result;
    for (std::size_t index = 0; index < result.hard_bits->size(); ++index) {
        (*result.hard_bits)[index] = path.decisions[index + config.acquisition_symbols];
        (*result.soft_llrs)[index] = static_cast<float>(path.llrs[index + config.acquisition_symbols]);
    }
    result.carrier_offset = path.carrier * config.sample_rate_hz.value_or(1.0);
    result.evm_percent = 100.0 * std::sqrt(std::max(0.0, 1.0 / std::max(path.coherence * path.coherence, 1e-6) - 1.0));
    result.noise_variance = 1.0 / std::max(path.snr, 1e-6);
    result.acquisition_status = path.coherence > 0.85 ? AcquisitionStatus::locked : AcquisitionStatus::unlocked;
    return result;
}

ReceiverResult demodulate_differential(
    const std::vector<std::complex<double>>& samples, const ReceiverConfig& config) {
    const bool binary = config.modulation == "DBPSK";
    ReceiverConfig base = config;
    base.modulation = binary ? "BPSK" : "QPSK";
    if (base.acquisition_symbols > 0U) --base.acquisition_symbols;
    auto absolute = demodulate_linear(samples, base, make_constellation(base.modulation));
    absolute.modulation = config.modulation;
    absolute.bits_per_symbol = binary ? 1U : 2U;
    auto differential_bits = std::make_shared<std::vector<std::uint8_t>>();
    auto differential_llrs = std::make_shared<std::vector<float>>();
    auto differential_symbols = std::make_shared<std::vector<std::complex<float>>>();
    auto differential_offsets = std::make_shared<std::vector<double>>();
    if (absolute.symbols->size() >= 2U) {
        for (std::size_t index = 1; index < absolute.symbols->size(); ++index) {
            const auto now = static_cast<std::complex<double>>((*absolute.symbols)[index]);
            const auto before = static_cast<std::complex<double>>((*absolute.symbols)[index - 1U]);
            auto value = now * std::conj(before);
            value /= std::max(std::abs(value), 1e-12);
            differential_symbols->emplace_back(value);
            differential_offsets->push_back((*absolute.sample_offsets)[index]);
            // Decide each symbol first. The product of two noisy symbols would lose sensitivity.
            const auto quadrant = [binary](const std::complex<double> symbol) {
                return binary ? (symbol.real() < 0.0 ? 1U : 0U)
                    : (symbol.imag() < 0.0 ? (symbol.real() < 0.0 ? 2U : 3U) : (symbol.real() < 0.0 ? 1U : 0U));
            };
            const auto distance = [binary](const std::complex<double> symbol) {
                return binary ? std::abs(symbol.real()) : std::sqrt(2.0) * std::min(std::abs(symbol.real()), std::abs(symbol.imag()));
            };
            const unsigned order = binary ? 2U : 4U;
            const auto bits = integer_bits(gray((quadrant(now) + order - quadrant(before)) % order), binary ? 1U : 2U);
            const double strength = 2.0 * std::min(distance(now), distance(before)) / std::max(absolute.noise_variance, 1e-8);
            for (const auto bit : bits) {
                differential_bits->push_back(bit);
                differential_llrs->push_back(static_cast<float>(bit ? strength : -strength));
            }
        }
    }
    absolute.symbols = std::move(differential_symbols);
    absolute.sample_offsets = std::move(differential_offsets);
    absolute.hard_bits = std::move(differential_bits);
    absolute.soft_llrs = std::move(differential_llrs);
    absolute.unresolved_phase_rotations.clear();
    absolute.diagnostics.push_back({core::Severity::info, "DIFFERENTIAL_PHASE_RESOLVED",
        "Differential decoding removed constant carrier-phase ambiguity.", ""});
    return absolute;
}

}  // namespace

ReceiverResult demodulate(
    const std::span<const std::complex<float>> input, const ReceiverConfig& config) {
    if (config.schema_version != 1U) throw std::invalid_argument("unsupported receiver schema version");
    if (!(config.samples_per_symbol >= 2.0) || !std::isfinite(config.samples_per_symbol)) throw std::invalid_argument("samples_per_symbol must be finite and at least two");
    std::vector<std::complex<double>> samples; samples.reserve(input.size());
    std::complex<double> mean{0.0, 0.0};
    for (const auto value : input) {
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) throw std::invalid_argument("receiver input contains NaN or infinity");
        mean += static_cast<std::complex<double>>(value);
    }
    if (!input.empty()) mean /= static_cast<double>(input.size());
    double power = 0.0;
    for (const auto value : input) { const auto centered = static_cast<std::complex<double>>(value) - mean; samples.push_back(centered); power += std::norm(centered); }
    if (input.size() < 64U || power <= 1e-16) {
        auto result = unsupported_result(config);
        result.acquisition_status = AcquisitionStatus::insufficient_data;
        result.diagnostics.front().code = "RECEIVER_INSUFFICIENT_DATA";
        result.diagnostics.front().message = "At least 64 non-silent samples are required.";
        return result;
    }
    if (config.modulation == "DBPSK" || config.modulation == "DQPSK") {
        return demodulate_differential(samples, config);
    }
    const auto constellation = make_constellation(config.modulation);
    if (!constellation.points.empty()) return demodulate_linear(samples, config, constellation);
    if (config.modulation == "GMSK" || config.modulation == "GFSK" || config.modulation == "MSK") return demodulate_gaussian(samples, config);
    if (config.modulation.find("FSK") != std::string::npos || config.modulation == "MSK") {
        return demodulate_fsk(samples, config);
    }
    return unsupported_result(config);
}

ReceiverSession::ReceiverSession(ReceiverConfig config) : config_(std::move(config)) {}

std::size_t ReceiverSession::process(const std::span<const std::complex<float>> samples) {
    if (flushed_) throw std::logic_error("receiver session has already been flushed");
    if (samples_.size() + samples.size() > config_.maximum_buffered_samples) throw std::length_error("receiver acquisition buffer limit exceeded");
    samples_.insert(samples_.end(), samples.begin(), samples.end());
    return samples.size();
}

ReceiverResult ReceiverSession::flush() {
    if (flushed_) throw std::logic_error("receiver session has already been flushed");
    flushed_ = true;
    return demodulate(samples_, config_);
}

void ReceiverSession::reset() { samples_.clear(); flushed_ = false; }
std::size_t ReceiverSession::buffered_samples() const noexcept { return samples_.size(); }

ConstellationMap constellation_map(const std::string& modulation) {
    auto constellation = make_constellation(modulation);
    return {std::move(constellation.points), std::move(constellation.bits)};
}

}  // namespace sih::receiver
