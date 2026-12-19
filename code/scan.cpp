#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace {
class OrderStatistics {
public:
    explicit OrderStatistics(int size) : counts(size + 1), sums(size + 1) {
        step = 1;
        while (step <= size / 2) step *= 2;
    }

    void update(int rank, int direction, double loss) {
        for (int i = rank + 1; i < static_cast<int>(counts.size()); i += i & -i) {
            counts[i] += direction;
            sums[i] += direction * loss;
        }
    }

    double expected_shortfall(double mass, const std::vector<double>& sorted) const {
        int remaining = static_cast<int>(std::floor(mass));
        int index = 0;
        double sum = 0.0;
        for (int jump = step; jump > 0; jump /= 2) {
            const int next = index + jump;
            if (next < static_cast<int>(counts.size()) && counts[next] <= remaining) {
                remaining -= counts[next];
                sum += sums[next];
                index = next;
            }
        }
        const double boundary_mass = remaining + (mass - std::floor(mass));
        if (boundary_mass > 0.0) sum += boundary_mass * sorted[index];
        return sum / mass;
    }

private:
    std::vector<int> counts;
    std::vector<double> sums;
    int step;
};
}

extern "C" void scan_episodes(const double* losses, int days, int horizon, int portfolios,
                               double alpha, const int* lengths, int budgets,
                               double* exact, double* frozen, int baseline_weight,
                               int affected_weight) {
    const int n = days - horizon + 1;
    const int weight_change = baseline_weight - affected_weight;
    const int max_deletion = *std::max_element(lengths, lengths + budgets) + horizon - 1;
    const int capacity = std::min(n, static_cast<int>(std::ceil(alpha * n)) + max_deletion);
    for (int portfolio = 0; portfolio < portfolios; ++portfolio) {
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        const auto loss = [&](int t) { return losses[t * portfolios + portfolio]; };
        std::partial_sort(order.begin(), order.begin() + capacity, order.end(),
                          [&](int a, int b) { return loss(a) > loss(b); });
        std::vector<int> ranks(n, capacity);
        std::vector<double> sorted(capacity);
        for (int i = 0; i < capacity; ++i) {
            ranks[order[i]] = i;
            sorted[i] = loss(order[i]);
        }
        const double q = sorted[static_cast<int>(std::ceil(alpha * n)) - 1];
        std::vector<double> excess;
        if (frozen) {
            excess.resize(n + 1);
            for (int t = 0; t < n; ++t) {
                excess[t + 1] = excess[t] + std::max(loss(t) - q, 0.0);
            }
        }

        for (int b = 0; b < budgets; ++b) {
            const int length = lengths[b];
            OrderStatistics tree(capacity);
            for (int i = 0; i < capacity; ++i) {
                const int weight = order[i] >= length ? baseline_weight : affected_weight;
                if (weight > 0) tree.update(i, weight, sorted[i]);
            }
            int left = 0;
            int right = length;  // Exclusive boundary on scenario start dates.
            int removed = right;
            double retained_mass = alpha * (baseline_weight * n - weight_change * removed);
            double es = tree.expected_shortfall(retained_mass, sorted);
            for (int start = 0; start <= days - length; ++start) {
                const int offset = (b * days + start) * portfolios + portfolio;
                exact[offset] = es;
                if (frozen) {
                    const double retained_excess = baseline_weight * excess[n]
                        - weight_change * (excess[right] - excess[left]);
                    frozen[offset] = q + retained_excess / retained_mass;
                }
                const int next_left = std::max(0, start - horizon + 2);
                const int next_right = std::min(n, start + length + 1);
                bool changed = false;
                if (next_left > left && ranks[left] < capacity) {
                    tree.update(ranks[left], weight_change, sorted[ranks[left]]);
                    changed = true;
                }
                if (next_right > right && ranks[right] < capacity) {
                    tree.update(ranks[right], -weight_change, sorted[ranks[right]]);
                    changed = true;
                }
                left = next_left;
                right = next_right;
                if (right - left != removed || changed) {
                    removed = right - left;
                    retained_mass = alpha * (baseline_weight * n - weight_change * removed);
                    es = tree.expected_shortfall(retained_mass, sorted);
                }
            }
        }
    }
}
