#ifndef U1_H
#define U1_H

#include <stdint.h>

#include "sizes.h"

typedef struct {
    double beta; // 1/e^2
    int32_t dim[D], step[D];
    int32_t volume;
    double mass;
    double *U;   // gauge links
    // TODO: implement mass, study how to handle non-degenerate masses

    // TODO: think about doing it this way?
    // size_t len;
    // double U[];   // gauge links
} lattice_t;

lattice_t *init_lattice(int32_t dim[D], double beta, double mass);
void unit_configuration(lattice_t *lat);
void random_configuration(lattice_t *lat);
void destroy_lattice(lattice_t *lat);
void plaquette(double *plaq, lattice_t *lat, int32_t n, int32_t mu, int32_t nu);
double plaquette_sum(lattice_t *lat);
double gauge_action(lattice_t *lat);
void staple_neighbors(int32_t nbs[10], const lattice_t *lat, const int32_t n, const int32_t mu);
void staple_sum(double *A, const lattice_t *lat, const int32_t n, const int32_t mu, const int32_t nbs[10]);
double local_gauge_action(lattice_t *lat, double *link, int32_t n, int32_t mu);
double delta_action_local(const lattice_t *lat, const double *link, const int32_t n, const int32_t mu);

void tester();

#endif // !U1_H
