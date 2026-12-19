#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

namespace {
constexpr double tol = 1e-8;
constexpr double material = 0.05;

struct RankedLosses {
    std::vector<int> dates;
    std::vector<double> losses;
    std::vector<double> prefix;
    std::vector<double> excess;
    std::vector<double> dual;
    std::vector<int> affected;
    std::vector<double> affected_sum;
    std::vector<double> breakpoints;

    explicit RankedLosses(int n, int cap)
        : dates(cap), losses(cap), prefix(cap + 1), excess(n + 1), dual(n + 1),
          affected(cap + 1), affected_sum(cap + 1) {
        breakpoints.reserve(cap);
    }

    void mark(int left, int right, double mass_zero, double mass_slope) {
        breakpoints.clear();
        for (int i = 0; i < static_cast<int>(dates.size()); ++i) {
            const bool inside = left <= dates[i] && dates[i] < right;
            affected[i + 1] = affected[i] + inside;
            affected_sum[i + 1] = affected_sum[i] + (inside ? losses[i] : 0.0);
            const double slope = affected[i + 1] - mass_slope;
            if (slope != 0.0) {
                const double eta = (mass_zero - (i + 1 - affected[i + 1])) / slope;
                if (eta > 0.0 && eta < 1.0) breakpoints.push_back(eta);
            }
        }
    }

    int boundary(double eta, double mass) const {
        int lo = 1;
        int hi = static_cast<int>(dates.size());
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (mid - (1 - eta) * affected[mid] >= mass) hi = mid;
            else lo = mid + 1;
        }
        return lo - 1;
    }

    double score(double eta, double mass) const {
        const int k = boundary(eta, mass);
        const double weight = k - (1 - eta) * affected[k];
        const double sum = prefix[k] - (1 - eta) * affected_sum[k];
        return (sum + (mass - weight) * losses[k]) / mass;
    }
};

enum Summary {
    episodes, portfolio_scores, pairs, breakpoints,
    strict_exact, strict_delete, strict_grid,
    material_exact, material_delete, material_grid,
    bound_positive, error_positive, error_sum, rank_bound_sum, exact_bound_sum,
    fraction_exact_bound_sum, fraction_rank_bound_sum, maximum_error,
    signs_certified, episodes_certified, all_positive_episode_certificates, bound_violations,
    roundtrip_maximum, best_exact, best_delete, best_grid,
    material_interior_only, material_off_grid_only, strict_interior_only, strict_off_grid_only,
    directional_bound_sum, directional_signs_certified, directional_episodes_certified,
    directional_all_positive_certificates, directional_ratio_sum, summary_size
};
}

extern "C" int continuous_summary_size() {
    return summary_size;
}

extern "C" void continuous_audit(const double* losses, int days, int horizon, int candidates,
                                 int budget, double alpha, int winner, const double* exact,
                                 double* result) {
    const int n = days - horizon + 1;
    const int base_rank = static_cast<int>(std::ceil(alpha * n));
    const int cap = std::min(n, base_rank + budget + horizon - 1);
    std::vector<RankedLosses> ranked;
    ranked.reserve(candidates);
    std::vector<int> ord(n);
    for (int j = 0; j < candidates; ++j) {
        ranked.emplace_back(n, cap);
        auto& current = ranked.back();
        std::iota(ord.begin(), ord.end(), 0);
        const auto value = [&](int t) { return losses[t * candidates + j]; };
        std::partial_sort(ord.begin(), ord.begin() + cap, ord.end(),
                          [&](int a, int b) { return value(a) > value(b); });
        for (int k = 0; k < cap; ++k) {
            current.dates[k] = ord[k];
            current.losses[k] = value(ord[k]);
            current.prefix[k + 1] = current.prefix[k] + current.losses[k];
        }
        const double q = current.losses[base_rank - 1];
        int above = 0;
        int ties = 0;
        for (int t = 0; t < n; ++t) {
            above += value(t) > q;
            ties += value(t) == q;
        }
        const double tie_share = (alpha * n - above) / ties;
        for (int t = 0; t < n; ++t) {
            current.excess[t + 1] = current.excess[t] + std::max(value(t) - q, 0.0);
            const double dual_weight = value(t) > q ? 1.0 : (value(t) == q ? tie_share : 0.0);
            current.dual[t + 1] = current.dual[t] + dual_weight;
        }
    }

    const std::array<double, 5> weights{0., .25, .50, .75, 1.};
    std::vector<std::array<double, 5>> coarse(candidates);
    std::vector<double> frozen(candidates), bound(candidates), direction(candidates);
    std::fill(result, result + summary_size, 0.0);
    for (int length = 1; length <= budget; ++length) {
        for (int start = 0; start <= days - length; ++start) {
            const int left = std::max(0, start - horizon + 1);
            const int right = std::min(n, start + length);
            const int d = right - left;
            const double mass_zero = alpha * (n - d);
            const double mass_slope = alpha * d;
            const double factor = d * std::max(alpha, 1.0 - alpha) / mass_zero;
            const int index = ((length - 1) * days + start) * candidates;
            ++result[episodes];
            result[portfolio_scores] += candidates;
            result[pairs] += candidates - 1;
            for (int j = 0; j < candidates; ++j) {
                auto& row = ranked[j];
                row.mark(left, right, mass_zero, mass_slope);
                result[breakpoints] += row.breakpoints.size();
                for (std::size_t k = 0; k < weights.size(); ++k) {
                    const double eta = weights[k];
                    coarse[j][k] = row.score(eta, mass_zero + eta * mass_slope);
                }
                result[roundtrip_maximum] = std::max(result[roundtrip_maximum],
                                                    std::abs(coarse[j][0] - exact[index + j]));
                const double q0 = row.losses[base_rank - 1];
                const int kd = static_cast<int>(std::ceil(mass_zero));
                // Select a surviving boundary rank. If the cumulative mass
                // reaches an integer just before a deleted rank, boundary()
                // returns the last surviving observation that carries mass.
                const double qd = row.losses[row.boundary(0., mass_zero)];
                const double down = std::max(0., q0 - row.losses[kd + d - 1]);
                const double up = std::max(0., row.losses[kd - 1] - q0);
                bound[j] = factor * std::max(down, up);
                const double gradient = (row.dual[right] - row.dual[left] - mass_slope) / mass_zero;
                direction[j] = std::abs(gradient) * (gradient >= 0.0 ? down : up);
                result[directional_bound_sum] += direction[j];
                const double known_q_bound = factor * std::abs(q0 - qd);
                frozen[j] = q0 + (row.excess[n] - (row.excess[right] - row.excess[left])) / mass_zero;
                const double raw_error = frozen[j] - exact[index + j];
                const double error = std::max(0., raw_error);
                result[bound_positive] += bound[j] > tol;
                result[rank_bound_sum] += bound[j];
                result[exact_bound_sum] += known_q_bound;
                result[maximum_error] = std::max(result[maximum_error], error);
                result[bound_violations] += (raw_error < -tol || raw_error > known_q_bound + tol ||
                                             known_q_bound > bound[j] + tol || raw_error > direction[j] + tol ||
                                             direction[j] > bound[j] + tol);
                if (error > tol) {
                    ++result[error_positive];
                    result[error_sum] += error;
                    result[fraction_exact_bound_sum] += error / known_q_bound;
                    result[fraction_rank_bound_sum] += error / bound[j];
                    result[directional_ratio_sum] += error / direction[j];
                }
            }

            double best = 0.;
            double grid = 0.;
            double deletion = 0.;
            bool every_sign = true;
            bool every_nonnegative = true;
            bool every_directional_sign = true;
            bool every_directional_positive = true;
            for (int j = 0; j < candidates; ++j) {
                if (j == winner) continue;
                deletion = std::max(deletion, coarse[winner][0] - coarse[j][0]);
                for (std::size_t k = 0; k < weights.size(); ++k) {
                    grid = std::max(grid, coarse[winner][k] - coarse[j][k]);
                }
                const auto& home = ranked[winner];
                const auto& away = ranked[j];
                const auto compare = [&](double eta) {
                    const double mass = mass_zero + eta * mass_slope;
                    best = std::max(best, home.score(eta, mass) - away.score(eta, mass));
                };
                for (double eta : home.breakpoints) compare(eta);
                for (double eta : away.breakpoints) compare(eta);
                const double delta = frozen[j] - frozen[winner];
                const bool positive = delta - bound[j] >= tol;
                const bool negative = delta + bound[winner] <= -tol;
                const double target = exact[index + j] - exact[index + winner];
                result[bound_violations] += (positive && target < 0) || (negative && target > 0);
                const bool dir_positive = delta - direction[j] >= tol;
                const bool dir_negative = delta + direction[winner] <= -tol;
                result[bound_violations] += (dir_positive && target < 0) || (dir_negative && target > 0);
                result[directional_signs_certified] += dir_positive || dir_negative;
                every_directional_sign = every_directional_sign && (dir_positive || dir_negative);
                every_directional_positive = every_directional_positive && dir_positive;
                result[signs_certified] += positive || negative;
                every_sign = every_sign && (positive || negative);
                every_nonnegative = every_nonnegative && positive;
            }
            best = std::max(best, deletion);
            result[bound_violations] += best < grid - tol;
            result[directional_episodes_certified] += every_directional_sign;
            result[directional_all_positive_certificates] += every_directional_positive;
            result[episodes_certified] += every_sign;
            result[all_positive_episode_certificates] += every_nonnegative;
            result[best_exact] = std::max(result[best_exact], best);
            result[best_grid] = std::max(result[best_grid], grid);
            result[best_delete] = std::max(result[best_delete], deletion);
            result[strict_exact] += best > tol;
            result[strict_delete] += deletion > tol;
            result[strict_grid] += grid > tol;
            result[material_exact] += best >= material - tol;
            result[material_delete] += deletion >= material - tol;
            result[material_grid] += grid >= material - tol;
            result[material_interior_only] += best >= material - tol && deletion < material - tol;
            result[material_off_grid_only] += best >= material - tol && grid < material - tol;
            result[strict_interior_only] += best > tol && deletion <= tol;
            result[strict_off_grid_only] += best > tol && grid <= tol;
        }
    }
}

extern "C" void direct_scan(const double* losses, int days, int horizon, int candidates,
                           int budget, double alpha, double* output, int selection) {
    const int n = days - horizon + 1;
    std::vector<double> kept(n);
    for (int length = 1; length <= budget; ++length) {
        for (int start = 0; start <= days - length; ++start) {
            const int left = std::max(0, start - horizon + 1);
            const int right = std::min(n, start + length);
            const int count = n - (right - left);
            const double mass = alpha * count;
            const int whole = static_cast<int>(std::floor(mass));
            for (int j = 0; j < candidates; ++j) {
                int k = 0;
                for (int t = 0; t < left; ++t) kept[k++] = losses[t * candidates + j];
                for (int t = right; t < n; ++t) kept[k++] = losses[t * candidates + j];
                const auto desc = [](double a, double b) { return a > b; };
                if (selection) std::nth_element(kept.begin(), kept.begin() + whole, kept.begin() + count, desc);
                else std::sort(kept.begin(), kept.begin() + count, desc);
                const double sum = std::accumulate(kept.begin(), kept.begin() + whole, 0.0);
                output[((length - 1) * days + start) * candidates + j] =
                    (sum + (mass - whole) * kept[whole]) / mass;
            }
        }
    }
}
