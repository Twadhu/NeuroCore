#ifndef NEUROCORE_P8_REFERENCE_H
#define NEUROCORE_P8_REFERENCE_H

#include <stdint.h>

#define P8_DIMENSIONS 2
#define P8_ACTIONS 2
#define P8_TAPS 3
#define P8_FEATURES 15
#define P8_Q_ONE 65536

typedef struct {
    double physical[2];
    double auxiliary[2];
    double evidence;
    int alarm;
    int learning_authorized;
    int update_applied;
    int warmup;
} P8Step;

typedef struct {
    double weights[P8_FEATURES][2];
    double shared_weights[P8_FEATURES][2];
    double variance[2];
    double monitor_scale[2];
    double interval_quantile[2];
    double threshold;
    double physical_weight;
    double fast[2], medium[2], slow[2], actions[3][2], previous[2];
    int64_t dropout[2];
    int initialized;
    int learning_updates;
} P8State;

typedef struct {
    int32_t weights[P8_FEATURES][2];
    int32_t shared_weights[P8_FEATURES][2];
    int32_t variance[2];
    int32_t monitor_scale[2];
    int32_t interval_quantile[2];
    int32_t threshold;
    int32_t physical_weight;
    int32_t fast[2], medium[2], slow[2], actions[3][2], previous[2];
    int64_t dropout[2];
    int initialized;
    int learning_updates;
    uint64_t saturations;
    uint64_t int64_overflows;
} P8Q16State;

void p8_init(P8State *state);
void p8_observe(P8State *state, const double observed[2], const double action[2],
                const double health[2], int learn, P8Step *step);
void p8q_init(P8Q16State *state);
void p8q_from_double(P8Q16State *state, const P8State *source);
void p8q_observe(P8Q16State *state, const double observed[2], const double action[2],
                 const double health[2], int learn, P8Step *step);

#endif
