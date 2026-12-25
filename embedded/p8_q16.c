#include "p8_reference.h"

#include <limits.h>
#include <math.h>
#include <string.h>

static int32_t sat(P8Q16State *s, int64_t value) {
    if (value > INT32_MAX || value < INT32_MIN) ++s->saturations;
    if (value > INT32_MAX) return INT32_MAX;
    if (value < INT32_MIN) return INT32_MIN;
    return (int32_t)value;
}

static int64_t i64_add(P8Q16State *s, int64_t a, int64_t b) {
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) {
        ++s->int64_overflows;
        return b > 0 ? INT64_MAX : INT64_MIN;
    }
    return a + b;
}

static int64_t i64_mul(P8Q16State *s, int64_t a, int64_t b) {
    if (a != 0 && (b == -1 && a == INT64_MIN)) {
        ++s->int64_overflows;
        return INT64_MAX;
    }
    if (a > 0) {
        if ((b > 0 && a > INT64_MAX / b) || (b < 0 && b < INT64_MIN / a)) goto overflow;
    } else if (a < 0) {
        if ((b > 0 && a < INT64_MIN / b) || (b < 0 && a < INT64_MAX / b)) goto overflow;
    }
    return a * b;
overflow:
    ++s->int64_overflows;
    return (a < 0) != (b < 0) ? INT64_MIN : INT64_MAX;
}

static int32_t quantize(P8Q16State *s, double value) {
    double scaled = value * P8_Q_ONE;
    int64_t rounded = scaled >= 0 ? (int64_t)floor(scaled + 0.5) : (int64_t)ceil(scaled - 0.5);
    return sat(s, rounded);
}

static int64_t shift_round(int64_t value) {
    if (value >= 0) return (value + 32768) >> 16;
    if (value == INT64_MIN) return INT64_MIN >> 16;
    return -((-value + 32768) >> 16);
}

static int32_t mul(P8Q16State *s, int32_t a, int32_t b) {
    return sat(s, shift_round(i64_mul(s, a, b)));
}

static int32_t add(P8Q16State *s, int32_t a, int32_t b) {
    return sat(s, i64_add(s, a, b));
}

static int32_t subtract(P8Q16State *s, int32_t a, int32_t b) {
    return sat(s, i64_add(s, a, -(int64_t)b));
}

static int32_t divide_q(P8Q16State *s, int32_t numerator, int32_t denominator) {
    int64_t scaled, divisor, quotient, remainder;
    int negative;
    if (!denominator) {
        ++s->int64_overflows;
        return numerator >= 0 ? INT32_MAX : INT32_MIN;
    }
    scaled = i64_mul(s, numerator, P8_Q_ONE);
    divisor = denominator;
    negative = (scaled < 0) != (divisor < 0);
    quotient = (scaled < 0 ? -scaled : scaled) / (divisor < 0 ? -divisor : divisor);
    remainder = (scaled < 0 ? -scaled : scaled) % (divisor < 0 ? -divisor : divisor);
    if (2 * remainder >= (divisor < 0 ? -divisor : divisor)) ++quotient;
    return sat(s, negative ? -quotient : quotient);
}

static int32_t isqrt_q(P8Q16State *s, int64_t value) {
    uint64_t root;
    if (value <= 0) return 0;
    root = (uint64_t)sqrt((double)value);
    while ((root + 1) <= UINT64_MAX / (root + 1) && (root + 1) * (root + 1) <= (uint64_t)value) ++root;
    while (root && root <= UINT64_MAX / root && root * root > (uint64_t)value) --root;
    (void)s;
    return (int32_t)root;
}

void p8q_init(P8Q16State *s) {
    memset(s, 0, sizeof(*s));
    s->physical_weight = P8_Q_ONE / 4;
}

void p8q_from_double(P8Q16State *q, const P8State *s) {
    int i, c;
    p8q_init(q);
    for (i = 0; i < P8_FEATURES; ++i) for (c = 0; c < 2; ++c) {
        q->weights[i][c] = quantize(q, s->weights[i][c]);
        q->shared_weights[i][c] = quantize(q, s->shared_weights[i][c]);
    }
    for (c = 0; c < 2; ++c) {
        q->variance[c] = quantize(q, s->variance[c]);
        q->monitor_scale[c] = quantize(q, s->monitor_scale[c]);
        q->interval_quantile[c] = quantize(q, s->interval_quantile[c]);
    }
    q->threshold = quantize(q, s->threshold);
    q->physical_weight = quantize(q, s->physical_weight);
}

void p8q_observe(P8Q16State *s, const double observed_d[2], const double action_d[2],
                 const double health_d[2], int learn, P8Step *step) {
    int32_t observed[2], action[2], health[2], features[P8_FEATURES], predicted[2];
    int32_t residual[2], weighted[2], variance[2], auxiliary[2], auxiliary_residual[2];
    int32_t interval_scale[2], filled[2], z;
    int c, i, healthy_count = 0;
    double surprise = 0.0, sum;
    memset(step, 0, sizeof(*step));
    for (c = 0; c < 2; ++c) {
        observed[c] = quantize(s, observed_d[c]);
        action[c] = quantize(s, action_d[c]);
        health[c] = quantize(s, health_d[c]);
        if (health[c] > 0) ++healthy_count;
    }
    if (!s->initialized) {
        for (c = 0; c < 2; ++c) {
            step->physical[c] = observed[c] / (double)P8_Q_ONE;
            step->auxiliary[c] = step->physical[c];
            s->fast[c] = s->medium[c] = s->slow[c] = s->previous[c] = observed[c];
            s->dropout[c] = health[c] <= 0;
        }
        s->initialized = 1;
        step->warmup = 1;
    } else {
        features[0] = P8_Q_ONE;
        for (c = 0; c < 2; ++c) {
            int64_t dropout = s->dropout[c] + (health[c] <= 0);
            features[1 + c] = s->fast[c];
            features[3 + c] = s->medium[c];
            features[5 + c] = s->slow[c];
            features[7 + c] = quantize(s, tanh(s->fast[c] / (double)P8_Q_ONE));
            features[9 + c] = s->actions[0][c];
            features[11 + c] = s->actions[1][c];
            features[13 + c] = s->actions[2][c];
            variance[c] = mul(s, s->variance[c], P8_Q_ONE + quantize(s, 0.25 * dropout));
            if (variance[c] < quantize(s, 1e-4)) variance[c] = quantize(s, 1e-4);
            interval_scale[c] = add(s, s->monitor_scale[c], mul(s, s->monitor_scale[c], quantize(s, 0.25 * dropout)));
        }
        for (c = 0; c < 2; ++c) {
            int64_t accumulator = 0;
            for (i = 0; i < P8_FEATURES; ++i) accumulator = i64_add(s, accumulator, i64_mul(s, features[i], s->weights[i][c]));
            predicted[c] = sat(s, shift_round(accumulator));
            step->physical[c] = predicted[c] / (double)P8_Q_ONE;
            residual[c] = subtract(s, observed[c], predicted[c]);
            weighted[c] = mul(s, residual[c], health[c]);
            auxiliary[c] = add(s, mul(s, s->physical_weight, predicted[c]), mul(s, P8_Q_ONE - s->physical_weight, s->previous[c]));
            step->auxiliary[c] = auxiliary[c] / (double)P8_Q_ONE;
            auxiliary_residual[c] = mul(s, subtract(s, observed[c], auxiliary[c]), health[c]);
        }
        if (healthy_count) {
            sum = 0.0;
            for (c = 0; c < 2; ++c) if (health[c] > 0) {
                z = divide_q(s, weighted[c], quantize(s, sqrt(variance[c] / (double)P8_Q_ONE)));
                sum += (z / (double)P8_Q_ONE) * (z / (double)P8_Q_ONE);
            }
            surprise = sqrt(sum / healthy_count);
            sum = 0.0;
            for (c = 0; c < 2; ++c) if (health[c] > 0) {
                z = divide_q(s, auxiliary_residual[c], interval_scale[c]);
                sum += (z / (double)P8_Q_ONE) * (z / (double)P8_Q_ONE);
            }
            step->evidence = sqrt(sum / healthy_count);
        }
        step->alarm = healthy_count && step->evidence > s->threshold / (double)P8_Q_ONE;
        step->learning_authorized = learn && healthy_count && !step->alarm;
        if (step->learning_authorized) for (c = 0; c < 2; ++c) {
            int32_t rate = mul(s, quantize(s, 0.03), health[c]);
            int32_t squared = mul(s, residual[c], residual[c]);
            if (squared < quantize(s, 1e-4)) squared = quantize(s, 1e-4);
            s->variance[c] = add(s, mul(s, P8_Q_ONE - rate, s->variance[c]), mul(s, rate, squared));
            if (s->variance[c] < quantize(s, 1e-4)) s->variance[c] = quantize(s, 1e-4);
        }
        step->update_applied = step->learning_authorized && (surprise > 1.0 || s->learning_updates < 8);
        if (step->update_applied) {
            int32_t denominator = quantize(s, 1e-4);
            for (i = 0; i < P8_FEATURES; ++i) denominator = add(s, denominator, mul(s, features[i], features[i]));
            for (i = 0; i < P8_FEATURES; ++i) for (c = 0; c < 2; ++c) {
                int32_t adapter_weight = subtract(s, s->weights[i][c], s->shared_weights[i][c]);
                int32_t leaked = mul(s, adapter_weight, quantize(s, 1.0 - 1e-5));
                int32_t scaled_feature = mul(s, quantize(s, 0.2), features[i]);
                int32_t delta = divide_q(s, mul(s, scaled_feature, weighted[c]), denominator);
                s->weights[i][c] = add(s, leaked, delta);
            }
            for (c = 0; c < 2; ++c) {
                int64_t squared = 0;
                int32_t norm, scale;
                for (i = 0; i < P8_FEATURES; ++i) squared = i64_add(s, squared, i64_mul(s, s->weights[i][c], s->weights[i][c]));
                norm = isqrt_q(s, squared);
                scale = sat(s, shift_round(i64_mul(s, norm, quantize(s, 1.0 / 25.0))));
                if (scale < P8_Q_ONE) scale = P8_Q_ONE;
                for (i = 0; i < P8_FEATURES; ++i) s->weights[i][c] = add(s, s->shared_weights[i][c], divide_q(s, s->weights[i][c], scale));
            }
            ++s->learning_updates;
        }
        for (c = 0; c < 2; ++c) {
            filled[c] = add(s, mul(s, health[c], observed[c]), mul(s, P8_Q_ONE - health[c], predicted[c]));
            s->fast[c] = add(s, mul(s, quantize(s, 0.35), filled[c]), mul(s, quantize(s, 0.65), s->fast[c]));
            s->medium[c] = add(s, mul(s, quantize(s, 0.08), filled[c]), mul(s, quantize(s, 0.92), s->medium[c]));
            s->slow[c] = add(s, mul(s, quantize(s, 0.01), filled[c]), mul(s, quantize(s, 0.99), s->slow[c]));
            s->previous[c] = add(s, mul(s, health[c], observed[c]), mul(s, P8_Q_ONE - health[c], auxiliary[c]));
            s->dropout[c] = health[c] > 0 ? 0 : s->dropout[c] + 1;
        }
    }
    for (i = 2; i > 0; --i) for (c = 0; c < 2; ++c) s->actions[i][c] = s->actions[i - 1][c];
    for (c = 0; c < 2; ++c) s->actions[0][c] = action[c];
}
