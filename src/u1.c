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
    const int64_t ext = (mu == 3 ? lat->T : lat->L);
    const int64_t n = c[mu] + dir;
    const int64_t wrap = (n < 0) ? ext : (n >= ext ? -ext : 0);
    return i + (dir + wrap)*lat->step[mu];
}

static inline void site_coords(const lattice_t *lat, int32_t i, int32_t c[D]) {
    c[0] = (i / lat->step[0]) % lat->L;
    c[1] = (i / lat->step[1]) % lat->L;
    c[2] = (i / lat->step[2]) % lat->L;
    c[3] = (i / lat->step[3]);
}

lattice_t init_lattice(int32_t L, int32_t T, double beta) {
    lattice_t lat;
    lat.L = L;
    lat.T = T;
    lat.step[0] = 1;
    lat.step[1] = L;
    lat.step[2] = L*L;
    lat.step[3] = L*L*L;
    lat.volume  = L*L*L*T;

    lat.beta = beta;

    lat.U   = malloc(lat.volume*D*2*sizeof(double));
    lat.phi = malloc(lat.volume*2*sizeof(double));

    return lat;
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
            double x = rand_double();
            double y = rand_double();
            double norm = sqrt(x*x + y*y);
            lat->U[2*(D*n+mu)]    = x/norm;
            lat->U[2*(D*n+mu)+1]  = y/norm;
        }
    }
}

void destroy_lattice(lattice_t *lat) {
    free(lat->U); free(lat->phi);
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

inline void plaquette(double *plaq, lattice_t *lat, int32_t n, int32_t mu, int32_t nu) {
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

inline double plaquette_sum(lattice_t *lat) {
    double plaq[2];
    double sum = 0.0;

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

static inline void staple_sum(double *A, const lattice_t *lat, const int32_t n, const int32_t mu) {
    for (int32_t i = 0; i < 2; i++) A[i] = 0.0;

    for (int32_t nu = 0; nu < D; nu++) {
        if (nu == mu) continue;

        double temp[2], staple_l[2], staple_r[2];

        // TODO: derive this properly
        // U_nu(n+mu) U_mu(n+nu)^dag U_nu(n)^dag
        // U_nu(n+mu-nu)^dag U_mu(n-nu)^dag U_nu(n-nu)

        // first staple
        int32_t c[4]; site_coords(lat, n,c);
        cmul_aa(temp, &lat->U[2*(D*shift(lat, n, c, nu, +1) + mu)], &lat->U[2*(D*n+nu)]);
        cmul_nn(staple_r, &lat->U[2*(D*shift(lat, n, c, mu, +1) + nu)], temp);

        // second staple
        int32_t ns = shift(lat, n, c, nu, -1);
        int32_t cn[4]; site_coords(lat, ns, cn);
        cmul_an(temp, &lat->U[2*(D*ns + mu)], &lat->U[2*(D*ns + nu)]);
        cmul_an(staple_l, &lat->U[2*(D*shift(lat, ns, cn, mu, +1) + nu)], temp);

        for (int32_t i = 0; i < 2; i++) A[i] += staple_l[i] + staple_r[i];
    }
}

double local_gauge_action(lattice_t *lat, double *link, int32_t n, int32_t mu) {
    double A[2];
    double loc[2];
    staple_sum(A, lat, n, mu);
    cmul_nn(loc, link, A);

    return -lat->beta*loc[0];
}

double delta_action(const lattice_t *lat, const double *link, const int32_t n, const int32_t mu) {
    double A[2]; double del[2]; double tmp[2];
    staple_sum(A, lat, n, mu);
    csub_nn(tmp,link,&lat->U[2*(D*n+mu)]);
    cmul_nn(del, tmp, A);

    return -lat->beta*del[0];
}

double local_fermion_action(lattice_t *lat)
