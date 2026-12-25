#include "p8_reference.h"

#include <math.h>
#include <string.h>

void p8_init(P8State *s) {
    memset(s, 0, sizeof(*s));
    s->physical_weight = 0.25;
}

void p8_observe(P8State *s, const double observed[2], const double action[2],
                const double health[2], int learn, P8Step *step) {
    int c, i, healthy_count = 0;
    double features[P8_FEATURES], residual[2], weighted[2], variance[2];
    double auxiliary_residual[2], interval_scale[2], current_dropout[2];
    double persistence[2], filled[2], surprise = 0.0, z;
    memset(step, 0, sizeof(*step));
    for (c = 0; c < 2; ++c) if (health[c] > 0.0) ++healthy_count;
    if (!s->initialized) {
        for (c = 0; c < 2; ++c) {
            step->physical[c] = observed[c];
            step->auxiliary[c] = observed[c];
            s->fast[c] = observed[c];
            s->medium[c] = observed[c];
            s->slow[c] = observed[c];
            s->previous[c] = observed[c];
            s->dropout[c] = health[c] <= 0.0;
        }
        s->initialized = 1;
        step->warmup = 1;
    } else {
        features[0] = 1.0;
        for (c = 0; c < 2; ++c) {
            features[1 + c] = s->fast[c];
            features[3 + c] = s->medium[c];
            features[5 + c] = s->slow[c];
            features[7 + c] = tanh(s->fast[c]);
            features[9 + c] = s->actions[0][c];
            features[11 + c] = s->actions[1][c];
            features[13 + c] = s->actions[2][c];
        }
        for (c = 0; c < 2; ++c) {
            double accumulator = 0.0;
            for (i = 0; i < P8_FEATURES; ++i) accumulator += features[i] * s->weights[i][c];
            step->physical[c] = accumulator;
            current_dropout[c] = (double)(s->dropout[c] + (health[c] <= 0.0));
            variance[c] = fmax(s->variance[c] * (1.0 + 0.25 * current_dropout[c]), 1e-4);
            residual[c] = observed[c] - step->physical[c];
            weighted[c] = residual[c] * health[c];
            persistence[c] = s->previous[c];
            step->auxiliary[c] = s->physical_weight * step->physical[c]
                               + (1.0 - s->physical_weight) * persistence[c];
            interval_scale[c] = s->monitor_scale[c] * (1.0 + 0.25 * current_dropout[c]);
            auxiliary_residual[c] = (observed[c] - step->auxiliary[c]) * health[c];
        }
        if (healthy_count) {
            double sum = 0.0, auxiliary_sum = 0.0;
            for (c = 0; c < 2; ++c) if (health[c] > 0.0) {
                z = weighted[c] / sqrt(variance[c]);
                sum += z * z;
                z = auxiliary_residual[c] / interval_scale[c];
                auxiliary_sum += z * z;
            }
            surprise = sqrt(sum / healthy_count);
            step->evidence = sqrt(auxiliary_sum / healthy_count);
        }
        step->alarm = healthy_count && step->evidence > s->threshold;
        step->learning_authorized = learn && healthy_count && !step->alarm;
        if (step->learning_authorized) {
            for (c = 0; c < 2; ++c) {
                double rate = 0.03 * health[c];
                s->variance[c] = fmax((1.0 - rate) * s->variance[c]
                                    + rate * fmax(residual[c] * residual[c], 1e-4), 1e-4);
            }
        }
        step->update_applied = step->learning_authorized
                            && (surprise > 1.0 || s->learning_updates < 8);
        if (step->update_applied) {
            double denominator = 1e-4;
            for (i = 0; i < P8_FEATURES; ++i) denominator += features[i] * features[i];
            for (i = 0; i < P8_FEATURES; ++i) for (c = 0; c < 2; ++c) {
                double adapter_weight = s->weights[i][c] - s->shared_weights[i][c];
                s->weights[i][c] = adapter_weight * (1.0 - 1e-5)
                                 + 0.2 * features[i] * weighted[c] / denominator;
            }
            for (c = 0; c < 2; ++c) {
                double squared = 0.0, norm, scale;
                for (i = 0; i < P8_FEATURES; ++i) squared += s->weights[i][c] * s->weights[i][c];
                norm = sqrt(squared);
                scale = fmax(1.0, norm / 25.0);
                for (i = 0; i < P8_FEATURES; ++i) s->weights[i][c] = s->shared_weights[i][c] + s->weights[i][c] / scale;
            }
            ++s->learning_updates;
        }
        for (c = 0; c < 2; ++c) {
            filled[c] = health[c] * observed[c] + (1.0 - health[c]) * step->physical[c];
            s->fast[c] = 0.35 * filled[c] + 0.65 * s->fast[c];
            s->medium[c] = 0.08 * filled[c] + 0.92 * s->medium[c];
            s->slow[c] = 0.01 * filled[c] + 0.99 * s->slow[c];
            s->previous[c] = health[c] * observed[c] + (1.0 - health[c]) * step->auxiliary[c];
            s->dropout[c] = health[c] > 0.0 ? 0 : s->dropout[c] + 1;
        }
    }
    for (i = 2; i > 0; --i) for (c = 0; c < 2; ++c) s->actions[i][c] = s->actions[i - 1][c];
    for (c = 0; c < 2; ++c) s->actions[0][c] = action[c];
}
