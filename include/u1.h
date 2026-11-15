#ifndef U1_H
#define U1_H

#include <stdint.h>

#include "sizes.h"

typedef struct {
    double *U;   // gauge links
    double *phi; // pseudofermions
    double beta; // 1/e^2
    int32_t L, T;
    int32_t volume;
    int32_t step[D];
    // int32_t D;
} lattice_t;

lattice_t init_lattice(int32_t L, int32_t T, double beta);
void unit_configuration(lattice_t *lat);
void random_configuration(lattice_t *lat);
void destroy_lattice(lattice_t *lat);
void plaquette(double *plaq, lattice_t *lat, int32_t n, int32_t mu, int32_t nu);
double plaquette_sum(lattice_t *lat);
double gauge_action(lattice_t *lat);
// void staple_sum(double *A, lattice_t *lat, int32_t n, int32_t mu);
double local_gauge_action(lattice_t *lat, double *link, int32_t n, int32_t mu);
double delta_action(const lattice_t *lat, const double *link, const int32_t n, const int32_t mu);

#endif // !U1_H
