#include "fermion.h"

#include <omp.h>

#include "sizes.h"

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

static inline void cmul_nn(double z[2], const double x[2], const double y[2]) {
    z[0] = x[0]*y[0] - x[1]*y[1];
    z[1] = x[0]*y[1] + x[1]*y[0];
}

static inline void cmul_na(double z[2], const double x[2], const double y[2]) {
    z[0] = x[0]*y[0] + x[1]*y[1];
    z[1] = -x[0]*y[1] + x[1]*y[0];
}

static inline void cmul_an(double z[2], const double x[2], const double y[2]) {
    z[0] = x[0]*y[0] + x[1]*y[1];
    z[1] = x[0]*y[1] - x[1]*y[0];
}

static inline void gamma_m(double *u, const double *v, const int32_t mu) {
    switch (mu) {
        case 0:
            u[0] =  v[7]; u[1] = -v[6];
            u[2] =  v[5]; u[3] = -v[4];
            u[4] = -v[3]; u[5] =  v[2];
            u[6] = -v[1]; u[7] =  v[0];
            break;
        case 1:
            u[0] = -v[6]; u[1] = -v[7];
            u[2] =  v[4]; u[3] =  v[5];
            u[4] =  v[2]; u[5] =  v[3];
            u[6] = -v[0]; u[7] = -v[1];
            break;
        case 2:
            u[0] =  v[5]; u[1] = -v[4];
            u[2] = -v[7]; u[3] =  v[6];
            u[4] = -v[1]; u[5] =  v[0];
            u[6] =  v[3]; u[7] = -v[2];
            break;
        case 3:
            u[0] = v[4]; u[1] = v[5];
            u[2] = v[6]; u[3] = v[7];
            u[4] = v[0]; u[5] = v[1];
            u[6] = v[2]; u[7] = v[3];
            break;
        case 4: // gamma_5
            u[0] =  v[0]; u[1] =  v[1];
            u[2] =  v[2]; u[3] =  v[3];
            u[4] = -v[4]; u[5] = -v[5];
            u[6] = -v[6]; u[7] = -v[7];
            break;
    }
}

void compute_neighbors(int32_t nbfs[8], const lattice_t *lat, const int32_t n) {
    int32_t c[4]; site_coords(lat, n,c);
    for (int32_t nu = 0; nu < D; nu++) {
        nbfs[2*nu] = shift(lat, n, c, nu, -1);
        nbfs[2*nu+1] = shift(lat, n, c, nu, +1);
    }
}

void dirac_op(double *b, const double *x, const int32_t n, const lattice_t *lat, const int32_t nbfs[8]) {
    // local Dirac operator,
    for (int32_t a = 0; a < 4; a++) {
        b[2*(4*n+a)]   = (lat->mass+4)*x[2*(4*n+a)];
        b[2*(4*n+a)+1] = (lat->mass+4)*x[2*(4*n+a)+1];
    }

    for (int32_t mu = 0; mu < D; mu++) { // loop through all neighbors
        // nbfs[i] is an element of the neighbors array
        // the neighbors array should be constructed elsewhere
        // possibly just expand the existing neighbors array
        const double *xb = &x[2*4*(nbfs[2*mu]/*n-mu*/)];
        const double *xf = &x[2*4*(nbfs[2*mu+1]/*n+mu*/)];
        // TODO: make gamma_m inlining work, or do it different
        double gb[8]; gamma_m(gb, xb, mu);
        double gf[8]; gamma_m(gf, xf, mu);
        for (int32_t a = 0; a < 4; a++) {
            gb[2*a]   = xb[2*a]   + gb[2*a];
            gb[2*a+1] = xb[2*a+1] + gb[2*a+1];
            gf[2*a]   = xf[2*a]   - gf[2*a];
            gf[2*a+1] = xf[2*a+1] - gf[2*a+1];

            double sf[2], sb[2];

            cmul_nn(sf,&lat->U[2*(D*n+mu)],&gf[2*a]);
            cmul_an(sb,&lat->U[2*(D*(nbfs[2*mu]/*n-mu*/)+mu)],&gb[2*a]);

            b[2*(4*n+a)]   -= 0.5*(sf[0] + sb[0]);
            b[2*(4*n+a)+1] -= 0.5*(sf[1] + sb[1]);
        }
    }
}

void dirac_dag_op(double *b, const double *x, const int32_t n, const lattice_t *lat, const int32_t nbfs[8]) {
    // local Dirac operator,
    for (int32_t a = 0; a < 4; a++) {
        b[2*(4*n+a)]   = (lat->mass+4)*x[2*(4*n+a)];
        b[2*(4*n+a)+1] = (lat->mass+4)*x[2*(4*n+a)+1];
    }

    for (int32_t mu = 0; mu < D; mu++) { // loop through all neighbors
        // nbfs[i] is an element of the neighbors array
        // the neighbors array should be constructed elsewhere
        // possibly just expand the existing neighbors array
        const double *xb = &x[2*4*(nbfs[2*mu]/*n-mu*/)];
        const double *xf = &x[2*4*(nbfs[2*mu+1]/*n+mu*/)];
        // TODO: make gamma_m inlining work, or do it different
        double gb[8]; gamma_m(gb, xb, mu);
        double gf[8]; gamma_m(gf, xf, mu);
        for (int32_t a = 0; a < 4; a++) {
            gb[2*a]   = xb[2*a]   - gb[2*a];
            gb[2*a+1] = xb[2*a+1] - gb[2*a+1];
            gf[2*a]   = xf[2*a]   + gf[2*a];
            gf[2*a+1] = xf[2*a+1] + gf[2*a+1];

            double sf[2], sb[2];

            cmul_nn(sf,&lat->U[2*(D*n+mu)],&gf[2*a]);
            cmul_an(sb,&lat->U[2*(D*(nbfs[2*mu]/*n-mu*/)+mu)],&gb[2*a]);

            b[2*(4*n+a)]   -= 0.5*(sf[0] + sb[0]);
            b[2*(4*n+a)+1] -= 0.5*(sf[1] + sb[1]);
        }
    }
}
