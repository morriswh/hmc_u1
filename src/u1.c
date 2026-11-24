#include "u1.h"

#include <stdlib.h>
#include <stdio.h>
#include <math.h>

// lattice_t lat;

// inline int32_t ipow(int32_t base, int32_t exp) {
//     // borrowed this from a stackexchange post
//     int32_t result = 1;
//     for (;;)
//     {
//         if (exp & 1)
//             result *= base;
//         exp >>= 1;
//         if (!exp)
//             break;
//         base *= base;
//     }
//
//     return result;
// }

static inline double rand_double(void) {
    return 2*(double)rand()/RAND_MAX - 1.0;
}

static inline int32_t shift(const lattice_t *lat, int64_t i, const int32_t c[D], int32_t mu, int32_t dir) {
    // site index one step from i in direction mu (dir = +1 or -1), periodic
    // static const int64_t step[4] = {1, L, L*L, L*L*L};
    // const int32_t ext = (mu == 3 ? lat->T : lat->L);
    const int32_t n = c[mu] + dir;
    // const int32_t wrap = (n < 0) ? ext : (n >= ext ? -ext : 0);
    const int32_t wrap = (n < 0) ? lat->dim[mu] : (n >= lat->dim[mu] ? -lat->dim[mu] : 0);
    return i + (dir + wrap)*lat->step[mu];
}

static inline void site_coords(const lattice_t *lat, int32_t i, int32_t c[D]) {
    c[0] = (i / lat->step[0]) % lat->dim[0];
    c[1] = (i / lat->step[1]) % lat->dim[1];
    c[2] = (i / lat->step[2]) % lat->dim[2];
    c[3] = (i / lat->step[3]); // % lat->dim[3]
}

void destroy_lattice(lattice_t *lat) {
    free(lat->U);
    free(lat);
}

lattice_t *init_lattice(int32_t dim[D], double beta, double mass) {
    lattice_t *lat = calloc(1,sizeof(lattice_t));
    if (lat == NULL) goto bad_malloc;

    lat->step[0] = 1; lat->step[1] = 1; lat->step[2] = 1; lat->step[3] = 1;
    lat->volume  = 1;

    for (int32_t mu = 0; mu < D; mu++) {
        lat->dim[mu] = dim[mu];
        for (int32_t nu = 0; nu < mu; nu++) {
            lat->step[mu] *= dim[nu];
        }
        lat->volume *= dim[mu];
    }

    lat->beta = beta;
    lat->mass = mass;

    lat->U   = malloc((size_t)lat->volume*D*2*sizeof(double));
    if (lat->U == NULL) goto bad_malloc;

    return lat;

bad_malloc:
    destroy_lattice(lat);
    fprintf(stderr, "NULL pointer in init_lattice()!\n");
    return NULL;
}

void unit_configuration(lattice_t *lat) {
    for (int32_t n = 0; n < lat->volume; n++) {
        for (int32_t mu = 0; mu < D; mu++) {
            lat->U[2*(D*n+mu)]    = 1.0;
            lat->U[2*(D*n+mu)+1]  = 0.0;
        }
    }
}

void random_configuration(lattice_t *lat) {
    for (int32_t n = 0; n < lat->volume; n++) {
        for (int32_t mu = 0; mu < D; mu++) {
            double theta = 2*PI*rand_double();
            double x = cos(theta);
            double y = sin(theta);
            // double norm = sqrt(x*x + y*y);
            lat->U[2*(D*n+mu)]    = x;
            lat->U[2*(D*n+mu)+1]  = y;
        }
    }
}

static inline void cmul_nn(double z[2], const double x[2], const double y[2]) {
    z[0] = x[0]*y[0] - x[1]*y[1];
    z[1] = x[0]*y[1] + x[1]*y[0];
}

static inline void cmul_aa(double z[2], const double x[2], const double y[2]) {
    z[0] = x[0]*y[0] - x[1]*y[1];
    z[1] = -x[0]*y[1] - x[1]*y[0];
}

static inline void cmul_an(double z[2], const double x[2], const double y[2]) {
    z[0] = x[0]*y[0] + x[1]*y[1];
    z[1] = x[0]*y[1] - x[1]*y[0];
}

static inline void cmul_na(double z[2], const double x[2], const double y[2]) {
    z[0] = x[0]*y[0] + x[1]*y[1];
    z[1] = -x[0]*y[1] + x[1]*y[0];
}

static inline void csub_nn(double z[2], const double x[2], const double y[2]) {
    z[0] = x[0]-y[0]; z[1] = x[1]-y[1];
}

void plaquette(double *plaq, lattice_t *lat, int32_t n, int32_t mu, int32_t nu) {
    int32_t c[4]; site_coords(lat, n, c);

    double *link[4];
    link[0] = &lat->U[2*(D*n+mu)];
    link[1] = &lat->U[2*(D*shift(lat,n,c,mu,+1)+nu)];
    link[2] = &lat->U[2*(D*shift(lat,n,c,nu,+1)+mu)];
    link[3] = &lat->U[2*(D*n+nu)];

    double temp[2];
    cmul_nn(plaq,link[1],link[0]);
    cmul_an(temp,link[2],plaq);
    cmul_an(plaq,link[3],temp);
}

double plaquette_sum(lattice_t *lat) {
    double plaq[2];
    double sum = 0.0;

#pragma omp parallel for reduction(+:sum)
    for (int32_t n = 0; n < lat->volume; n++) {
        for (int32_t mu = 0; mu < D; mu++) {
            for (int32_t nu = mu+1; nu < D; nu++) {
                plaquette(plaq, lat, n, mu, nu);
                sum += plaq[0];
            }
        }
    }

    return sum;
}

double gauge_action(lattice_t *lat) {
    return -lat->beta*plaquette_sum(lat);  // ignoring a constant
}

void staple_neighbors(int32_t nbs[10], const lattice_t *lat, const int32_t n, const int32_t mu) {
    // we want to make an array of all neighbors for a given site
    // this should be a member of the hmc_t struct
    // where should the staple_sum function go then? in hmc.c?

    int32_t c[4]; site_coords(lat, n,c);

    // first entry is the shift in the direction of the link
    int32_t ni = 0;
    nbs[ni++] = shift(lat, n, c, mu, +1);
    int32_t cn[4]; site_coords(lat, nbs[0], cn);

    for (int32_t nu = 0; nu < D; nu++) {
        if (nu == mu) continue;
        nbs[ni++] = shift(lat, n, c, nu, +1);
        nbs[ni++] = shift(lat, n, c, nu, -1);
        nbs[ni++] = shift(lat, nbs[0], cn, nu, -1);
    }
}

void staple_sum(double *A, const lattice_t *lat, const int32_t n, const int32_t mu, const int32_t nbs[10]) {
    for (int32_t i = 0; i < 2; i++) A[i] = 0.0;

    int32_t i = 1; // we skip zero since nbs[0] holds the one step in mu site, which is always the same
    for (int32_t nu = 0; nu < D; nu++) {
        if (nu == mu) continue;

        double temp[2], staple[2];

        cmul_aa(temp, &lat->U[2*(D*nbs[i] + mu)], &lat->U[2*(D*n + nu)]);
        cmul_nn(staple, &lat->U[2*(D*nbs[0] + nu)], temp);

        for (int32_t j = 0; j < 2; j++) A[j] += staple[j];

        cmul_an(temp, &lat->U[2*(D*nbs[i+1] + mu)], &lat->U[2*(D*nbs[i+1] + nu)]);
        cmul_an(staple, &lat->U[2*(D*nbs[i+2] + nu)], temp);

        for (int32_t j = 0; j < 2; j++) A[j] += staple[j];

        i += 3; // so the second iteration starts on i=4,5,6, then 7,8,9
    }
}

double local_gauge_action(lattice_t *lat, double *link, int32_t n, int32_t mu) {
    double A[2];
    double loc[2];
    int32_t nbs[10];
    staple_neighbors(nbs, lat, n, mu);
    staple_sum(A, lat, n, mu, nbs);
    cmul_nn(loc, link, A);

    return -lat->beta*loc[0];
}

double delta_action_local(const lattice_t *lat, const double *link, const int32_t n, const int32_t mu) {
    double A[2]; double del[2]; double tmp[2];
    int32_t nbs[10];
    staple_neighbors(nbs, lat, n, mu);
    staple_sum(A, lat, n, mu, nbs);
    csub_nn(tmp,link,&lat->U[2*(D*n+mu)]);
    cmul_nn(del, tmp, A);

    return -lat->beta*del[0];
}

