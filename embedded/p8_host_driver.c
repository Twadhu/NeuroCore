#if defined(_MSC_VER)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "p8_reference.h"

#include <stdio.h>
#include <stdlib.h>

static int read_array(FILE *file, double *values, int count) {
    int index;
    for (index = 0; index < count; ++index) {
        if (fscanf(file, "%lf", &values[index]) != 1) return 0;
        if (index + 1 < count && fscanf(file, " ,") != 0) return 0;
    }
    return 1;
}

static void write_step(FILE *file, const P8Step *step) {
    fprintf(file, "%.17g,%.17g,%.17g,%.17g,%.17g,%d,%d,%d\n",
            step->physical[0], step->physical[1], step->auxiliary[0], step->auxiliary[1],
            step->evidence, step->alarm, step->learning_authorized, step->update_applied);
}

int main(int argc, char **argv) {
    FILE *init, *probes, *double_output, *q_output, *summary;
    P8State state;
    P8Q16State q_state;
    P8Step step;
    double values[7];
    int rows = 0;
    if (argc != 6) {
        fprintf(stderr, "usage: p8_host_driver init.csv probes.csv double.csv q16.csv summary.txt\n");
        return 2;
    }
    init = fopen(argv[1], "r");
    probes = fopen(argv[2], "r");
    double_output = fopen(argv[3], "w");
    q_output = fopen(argv[4], "w");
    summary = fopen(argv[5], "w");
    if (!init || !probes || !double_output || !q_output || !summary) return 3;
    p8_init(&state);
    if (!read_array(init, &state.weights[0][0], 30)
        || !read_array(init, &state.shared_weights[0][0], 30)
        || !read_array(init, state.variance, 2)
        || !read_array(init, state.monitor_scale, 2)
        || !read_array(init, state.interval_quantile, 2)
        || !read_array(init, &state.threshold, 1)
        || !read_array(init, &state.physical_weight, 1)) return 4;
    p8q_from_double(&q_state, &state);
    while (read_array(probes, values, 7)) {
        int learn = values[6] != 0.0;
        p8_observe(&state, values, values + 2, values + 4, learn, &step);
        write_step(double_output, &step);
        p8q_observe(&q_state, values, values + 2, values + 4, learn, &step);
        write_step(q_output, &step);
        ++rows;
    }
    fprintf(summary, "steps=%d\nq16_saturations=%llu\nq16_int64_overflows=%llu\ndouble_state_bytes=%zu\nq16_state_bytes=%zu\n",
            rows, (unsigned long long)q_state.saturations,
            (unsigned long long)q_state.int64_overflows, sizeof(P8State), sizeof(P8Q16State));
    fclose(init);
    fclose(probes);
    fclose(double_output);
    fclose(q_output);
    fclose(summary);
    return 0;
}
