#include "hmc.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <omp.h>

#include "sizes.h"

static inline int32_t shift(const lattice_t *lat, int64_t i, const int32_t c[D], int32_t mu, int32_t dir) {
    const int32_t n = c[mu] + dir;
    const int32_t wrap = (n < 0) ? lat->dim[mu] : (n >= lat->dim[mu] ? -lat->dim[mu] : 0);
    return i + (dir + wrap)*lat->step[mu];
}

static inline void site_coords(const lattice_t *lat, int32_t i, int32_t c[D]) {
    c[0] = (i / lat->step[0]) % lat->dim[0];
    c[1] = (i / lat->step[1]) % lat->dim[1];
    c[2] = (i / lat->step[2]) % lat->dim[2];
    c[3] = (i / lat->step[3]); // % lat->dim[3]
}

static inline double rand_num(gsl_rng *rng) {
    // return (double)rand()/RAND_MAX;
    return (double)gsl_rng_get(rng)/gsl_rng_max(rng);
}

static inline void gaussian_pair(double *z0, double *z1, gsl_rng *rng) {
    const double two_pi = 2*PI;

    double u1, u2;
    do {
        u1 = rand_num(rng);
    } while (u1 == 0);
    u2 = rand_num(rng);

    double mag = sqrt(-2.0 * log(u1));
    *z0 = mag * cos(two_pi * u2);
    *z1 = mag * sin(two_pi * u2);
}

static int setup_trajectory(hmc_t *hmc) {
    lattice_t *lat = hmc->lat;
    dirac_ctx_t *ctx = hmc->ctx;
    // we want to store the previous config at hmc.U, and the copy back if rejected (or do pointer swap)
    memcpy(hmc->U, lat->U, lat->volume*D*2*sizeof(double));
    for (int32_t i = 0; i < lat->volume*D/2; i++) {
        gaussian_pair(&hmc->P[2*i], &hmc->P[2*i+1], hmc->rng);
    }
    for (int32_t n = 0; n < lat->volume; n++) {
        for (int32_t a = 0; a < D; a++) {
            // use tphi to get Gaussian numbers
            gaussian_pair(&hmc->tphi[2*(4*n+a)], &hmc->tphi[2*(4*n+a)+1], hmc->rng);
            hmc->tphi[2*(4*n+a)] /= SQRT2; hmc->tphi[2*(4*n+a)+1] /= SQRT2;
        }
    }
    for (int32_t n = 0; n < lat->volume; n++) {
        // void dirac_op(double *b, const double *x, const int32_t n, const lattice_t *lat) {
        const int32_t *nbfs = &ctx->nbf[8*n];
        dirac_op(hmc->phi, hmc->tphi, n, lat, nbfs);
    }
    if ( cg_solve(hmc->cg, 1E-14, 2*4*lat->volume) < 0 ) {
        return -1;
    }
    return 0;
}

static inline double rand_eps(void) {
    // replace this with a better rng
    // also 0.8 is arbitrary, what is the best thing to choose (-eps, eps) eps = 0.8
    return 1.25*(2*(double)rand()/RAND_MAX - 1.0);
}

static inline void cmul_nn(double z[2], const double x[2], const double y[2]) {
    z[0] = x[0]*y[0] - x[1]*y[1];
    z[1] = x[0]*y[1] + x[1]*y[0];
}

static inline void cmul_an(double z[2], const double x[2], const double y[2]) {
    z[0] = x[0]*y[0] + x[1]*y[1];
    z[1] = x[0]*y[1] - x[1]*y[0];
}

static inline void select_link(double *Uc, const double *restrict U) {
    double phi = rand_eps();
    double invnorm = 1.0/sqrt(1+phi*phi);
    double X[] = {invnorm, phi*invnorm};
    cmul_nn(Uc,X,U);
}

static inline bool accept(const double delS, gsl_rng *rng) {
    double r = rand_num(rng);
    return delS <= 0.0 || -log(r) > delS;
}

static inline void normalize(double *z) {
    double norm = sqrt(z[0]*z[0] + z[1]*z[1]);
    z[0] /= norm; z[1] /= norm;
}

static inline void write_data_to_file(double m, char *data_path) {
    // TODO: make a fileIO maybe?
    FILE *data_file;
    data_file = fopen(data_path, "ab");
    fwrite(&m, sizeof(double), 1, data_file);
    fclose(data_file);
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

static inline double imvecvec(const double *u, const double *v, const int32_t size) {
    // returns imaginary part of inner product, this is correct behavior for conjugate gradient
    double sum = 0;
    // u is conjugate transpose
    for (int32_t i = 0; i < size; i++) {
        double reu = u[2*i], imu = u[2*i+1];
        double rev = v[2*i], imv = v[2*i+1];
        sum += reu*imv - imu*rev;
    }
    return sum;
}

static inline double fermion_action(const double *phi, const double *tphi, const lattice_t *lat) {
    double sum[2] = {0};
    for (int32_t n = 0; n < lat->volume; n++) {
        for (int32_t a = 0; a < 4; a++) {
            double z[2];
            const double *x = &phi[2*(4*n+a)];
            const double *y = &tphi[2*(4*n+a)];
            cmul_an(z, x, y);
            sum[0] += z[0]; 
            // sum[1] += z[1];
        }
    }
    return sum[0];
}

static inline void fermion_force(double *force, const lattice_t *lat, const double *tphi, const int32_t k, const int32_t mu) {
    int32_t c[4]; site_coords(lat, k, c);
    int32_t km = shift(lat, k, c, mu, +1);
    int32_t cm[4]; site_coords(lat, km, cm);

    const double *xk  = &tphi[2*4*k];
    const double *xku = &tphi[2*4*km];

    double ux[8], uxm[8];
    for (int32_t a = 0; a < 4; a++) {
        cmul_nn(&uxm[2*a],&lat->U[2*(D*k+mu)], &xku[2*a]);
        cmul_an(&ux[2*a], &lat->U[2*(D*k+mu)], &xk[2*a]);
    }
    *force = -2*(lat->mass+4)*imvecvec(xk, uxm, 4);

    double gxm[8]; gamma_m(gxm, uxm, mu);
    double gx[8];  gamma_m(gx,  ux,  mu);

    for (int32_t a = 0; a < 4; a++) {
        gxm[2*a]   = uxm[2*a]   + gxm[2*a];
        gxm[2*a+1] = uxm[2*a+1] + gxm[2*a+1];
        gx[2*a]    = ux[2*a]    - gx[2*a];
        gx[2*a+1]  = ux[2*a+1]  - gx[2*a+1];
    }

    for (int32_t nu = 0; nu < D; nu++) {
        int32_t kvp = shift(lat,k,c,nu,+1);
        int32_t kvm = shift(lat,k,c,nu,-1);
        int32_t kmvp = shift(lat,km,cm,nu,+1);
        int32_t kmvm = shift(lat,km,cm,nu,-1);

        // for left multiplication
        const double *xkp  = &tphi[2*4*kvp];
        const double *xkm  = &tphi[2*4*kvm];
        const double *xkmp = &tphi[2*4*kmvp];
        const double *xkmm = &tphi[2*4*kmvm];

        double ukv[8], uk[8], ukvu[8], uku[8];
        for (int32_t a = 0; a < 4; a++) {
            cmul_nn(&ukv[2*a],  &lat->U[2*(D*kvm+nu)],  &gxm[2*a]);
            cmul_an(&uk[2*a],   &lat->U[2*(D*k+nu)],   &gxm[2*a]);
            cmul_nn(&ukvu[2*a], &lat->U[2*(D*kmvm+nu)], &gx[2*a]);
            cmul_an(&uku[2*a],  &lat->U[2*(D*km+nu)],  &gx[2*a]);
        }

        double gukv[8];  gamma_m(gukv,  ukv,  nu);
        double guk[8];   gamma_m(guk,   uk,   nu);
        double gukvu[8]; gamma_m(gukvu, ukvu, nu);
        double guku[8];  gamma_m(guku,  uku,  nu);

        for (int32_t a = 0; a < 4; a++) {
            gukv[2*a]   = ukv[2*a]   - gukv[2*a];
            gukv[2*a+1] = ukv[2*a+1] - gukv[2*a+1];

            guk[2*a]   = uk[2*a]   + guk[2*a];
            guk[2*a+1] = uk[2*a+1] + guk[2*a+1];

            gukvu[2*a]   = ukvu[2*a]   - gukvu[2*a];
            gukvu[2*a+1] = ukvu[2*a+1] - gukvu[2*a+1];

            guku[2*a] =   uku[2*a]   + guku[2*a];
            guku[2*a+1] = uku[2*a+1] + guku[2*a+1];
        }
        *force += 0.5*( imvecvec(xkm, gukv, 4) + imvecvec(xkp, guk, 4) - imvecvec(xkmm, gukvu, 4) - imvecvec(xkmp, guku, 4) );
    }
}

static inline void compute_force(double *force, lattice_t *lat, double *tphi, int32_t n, int32_t mu, int32_t nbs[10]) {
    fermion_force(force, lat, tphi, n, mu);
    double A[2]; double loc[2];
    staple_sum(A, lat, n, mu, nbs);
    cmul_nn(loc, &lat->U[2*(D*n+mu)], A);

    *force += lat->beta*loc[1];  // we want the imaginary part
}

static inline void update_P(hmc_t *hmc, double eps) {
    lattice_t *lat = hmc->lat;
#pragma omp parallel for
    for (int32_t n = 0; n < lat->volume; n++) {
        for (int32_t mu = 0; mu < D; mu++) {
            double force;
            compute_force(&force, lat, hmc->tphi, n, mu, &hmc->nbs[10*(D*n+mu)]);
            hmc->P[D*n+mu] -= eps * force;
        }
    }
}

static inline void update_U(hmc_t *hmc, double eps) {
    lattice_t *lat = hmc->lat;
#pragma omp parallel for
    for (int32_t n = 0; n < lat->volume; n++) {
        for (int32_t mu = 0; mu < D; mu++) {
            double eP = eps * hmc->P[D*n+mu];
            // Cayley form
            double h = 0.5*eP;
            double d = 1.0/(1.0 + h*h);
            double exp_ieP[] = {(1.0 - h*h)*d, eP*d };
            double out[2];
            cmul_nn(out, exp_ieP, &lat->U[2*(D*n+mu)]);
            for (int32_t i = 0; i < 2; i++) lat->U[2*(D*n+mu) + i] = out[i];
        }
    }
}

static inline void swap_ptr(double **U, double **V) {
    double *W;
    W = *V; *V = *U; *U = W;
}

static void hmc_destroy(hmc_t *hmc) {
    if (hmc == NULL) return;
    free(hmc->U); free(hmc->P); free(hmc->phi); free(hmc->tphi); 
    free(hmc->nbs);
    cg_destroy(hmc->cg);
    dirac_ctx_destroy(hmc->ctx);
    gsl_rng_free(hmc->rng);
    free(hmc);
}

static hmc_t *hmc_init(lattice_t *lat, int32_t leapfrog_steps, double epsilon) {
    hmc_t *hmc = calloc(1,sizeof(hmc_t));
    if (hmc == NULL) goto bad_malloc;

    hmc->U   = malloc((size_t)lat->volume*D*2*sizeof(double));
    if (hmc->U == NULL) goto bad_malloc;
    hmc->P   = malloc((size_t)lat->volume*D*sizeof(double));
    if (hmc->P == NULL) goto bad_malloc;
    hmc->phi = malloc((size_t)lat->volume*4*2*sizeof(double)); // in U(1), we have Dirac indices (4)
    if (hmc->phi == NULL) goto bad_malloc;                    // we have two mass degenerate fermions
    hmc->tphi = malloc((size_t)lat->volume*4*2*sizeof(double));
    if (hmc->tphi == NULL) goto bad_malloc;

    hmc->nbs  = malloc((size_t)10*lat->volume*D*sizeof(int32_t));
    if (hmc->nbs == NULL) goto bad_malloc;

    hmc->leapfrog_steps = leapfrog_steps;
    hmc->epsilon = epsilon;

    for (int32_t n = 0; n < lat->volume; n++) {
        for (int32_t mu = 0; mu < D; mu++) {
            staple_neighbors(&hmc->nbs[10*(D*n+mu)], lat, n, mu);
        }
    }

    hmc->lat = lat;

    hmc->ctx = dirac_ctx_init(lat);
    if (hmc->ctx == NULL) goto bad_malloc;

    hmc->cg = cg_init(hmc->tphi, d5d5_op, hmc->ctx, hmc->phi, 4*lat->volume);
    if (hmc->cg == NULL) goto bad_malloc;

    // set up RNG

    hmc->rng = gsl_rng_alloc(gsl_rng_ranlxs2);
    uint64_t seed = 123123;
    gsl_rng_set(hmc->rng,seed);

    return hmc;

bad_malloc:
    hmc_destroy(hmc);
    fprintf(stderr, "NULL pointer in hmc_init()!\n");
    return NULL;
}

int hmc_run(lattice_t *lat, int32_t trajectories, int32_t leapfrog_steps, double epsilon) {
    hmc_t *hmc = hmc_init(lat, leapfrog_steps, epsilon);
    if (hmc == NULL) return -1;

    int64_t accept_count = 0;
    for (int32_t t = 0; t < trajectories; t++) {
        printf("Trajectory: %d\n", t);
        if ( setup_trajectory(hmc) < 0 ) return -1;

        double P2 = 0.0;
        for (int32_t i = 0; i < lat->volume*D; i++) P2 -= hmc->P[i]*hmc->P[i];
        double SG = -gauge_action(hmc->lat)-fermion_action(hmc->phi, hmc->tphi, hmc->lat);

        update_P(hmc, hmc->epsilon/2.0);
        for (int32_t i = 0; i < leapfrog_steps-1; i++) {
            update_U(hmc, hmc->epsilon);
            cg_solve(hmc->cg, 1E-14, 2*4*lat->volume);
            update_P(hmc, hmc->epsilon);
        }
        update_U(hmc, hmc->epsilon);
        cg_solve(hmc->cg, 1E-14, 2*4*lat->volume);
        update_P(hmc, hmc->epsilon/2.0);

        // do accept reject
        // need to compute entire action and also tr P^2 for new P
        // old P^2 should have been saved at beginning of trajectory

        for (int32_t i = 0; i < lat->volume*D; i++) P2 += hmc->P[i]*hmc->P[i];
        SG += gauge_action(lat)+fermion_action(hmc->phi, hmc->tphi, hmc->lat);
        double delS = P2/2.0 + SG;
        bool acc = accept(delS, hmc->rng);
        accept_count += (int32_t)acc;
        if(!acc) swap_ptr(&hmc->lat->U, &hmc->U); 
        if (t%100 == 0) {
            for (int32_t i = 0; i < lat->volume*D; i++) normalize(&hmc->lat->U[2*i]);
        }

        // write out plaquette sum to binary file
        // quick and dirty for now
        if (t%10 == 0) {
            char data_path[500];
            // sprintf(data_path, "/home/work/projects/hmc_u1/data/plaquette_sum_%.3lf_%.3lf.bin", lat->beta, lat->mass);
            // double psum = plaquette_sum(lat)/(3*lat->volume);
            // write_data_to_file(psum, data_path);

            // char data_path[500];
            sprintf(data_path, "/home/work/projects/hmc_u1/data/chiral_cond_%.3lf_%.3lf.bin", lat->beta, lat->mass);
            double trace;
            if (chiral_condensate(&trace, lat, hmc->ctx) < 0) {
                hmc_destroy(hmc);
                return -1;
            }
            printf("Per config <ψψ> = %lf\n", trace);
            write_data_to_file(trace, data_path);
        }
    }


    printf("Acceptance rate: %f\n", (double)accept_count/trajectories);

    hmc_destroy(hmc);
    return 0;
}

// void run_metropolis(lattice_t *lat, int32_t sweeps, int32_t hits) {
//     // I'm going to just go through each lattice site and direction in order for now
//     // I can think about more creative things later
//
//     // TODO: staple_sum should be outside of hit loop
//
//     int64_t accept_count = 0;
//     for (int32_t s = 0; s < sweeps; s++) {
//         for (int32_t n = 0; n < lat->volume; n++) {
//             for (int32_t mu = 0; mu < D; mu++) {
//                 for (int32_t h = 0; h < hits; h++) {
//                     double Uc[2];
//                     select_link(Uc, &lat->U[2*(D*n+mu)]);
//                     double delS = delta_action_local(lat, Uc, n, mu);
//                     bool acc = accept(delS);
//                     accept_count += (int64_t)acc;
//                     if(acc) {
//                         for (int32_t i = 0; i < 2; i++) lat->U[2*(D*n+mu)+i] = Uc[i];
//                     }
//                 }
//                 if (s%100 == 0) normalize(&lat->U[2*(D*n+mu)]);
//             }
//         }
//         // char data_path[] = "./plaquette_sum.dat";
//         // double psum = plaquette_sum(lat)/(6*lat->volume);
//         // write_data_to_file(psum, data_path);
//     }
//     int64_t total_ar = (int64_t)sweeps*lat->volume*D*hits;
//     printf("Acceptance rate: %f\n", (double)accept_count/total_ar);
//
//     // Choose a candidate configuration according to some selection probability T_0(U'|U)
//     // Accept the candidate configuration with acceptance probability
//     //        T_A(U'|U) = min(1, exp(-delta S)), delta S = S[U'] - S[U] <-- this form assumes T_0(U'|U) = T_0(U|U')
//     //        also do the thing with r in [0,1)
//     // Repeat from the beginning
//
//     // If we only change one gauge link at a time, we only need to check the local contribution to the action
//     //        S[U']_loc = (beta/N) Re tr [6 - U' A] <-- N = 1 for U(1)
//     //        A = sum of staples
// }

// static inline void first_step(hmc_t *hmc) {
//     lattice_t *lat = hmc->lat;
// #pragma omp parallel for
//     for (int32_t n = 0; n < lat->volume; n++) {
//         for (int32_t mu = 0; mu < D; mu++) {
//             double force;
//             compute_force(&force, lat, hmc->tphi, n, mu, &hmc->nbs[10*(D*n+mu)]);
//             hmc->P[D*n+mu] -= (hmc->epsilon/2.0) * force;
//         }
//     }
// }
//
// static inline int inter_steps(hmc_t *hmc) {
//     // update U
//     lattice_t *lat = hmc->lat;
// #pragma omp parallel for
//     for (int32_t n = 0; n < lat->volume; n++) {
//         for (int32_t mu = 0; mu < D; mu++) {
//             double eP = hmc->epsilon * hmc->P[D*n+mu];
//             // Cayley form
//             double h = 0.5*eP;
//             double d = 1.0/(1.0 + h*h);
//             double exp_ieP[] = {(1.0 - h*h)*d, eP*d };
//             double out[2];
//             cmul_nn(out, exp_ieP, &lat->U[2*(D*n+mu)]);
//             for (int32_t i = 0; i < 2; i++) lat->U[2*(D*n+mu) + i] = out[i];
//         }
//     }
//     // we must update entire lattice before updating P
//
//     // run conjugate gradient after updating gauge fields
//     if ( cg_solve(hmc->cg, 1E-14, 2*4*lat->volume) < 0 ) {
//         return -1;
//     }
//
//     // update P
// #pragma omp parallel for
//     for (int32_t n = 0; n < lat->volume; n++) {
//         for (int32_t mu = 0; mu < D; mu++) {
//             double force;
//             compute_force(&force, lat, hmc->tphi, n, mu, &hmc->nbs[10*(D*n+mu)]);
//             hmc->P[D*n+mu] -= hmc->epsilon * force;
//         }
//     }
//     return 0;
// }
//
// static inline int last_step(hmc_t *hmc) {
//     // update U
//     lattice_t *lat = hmc->lat;
// #pragma omp parallel for
//     for (int32_t n = 0; n < lat->volume; n++) {
//         for (int32_t mu = 0; mu < D; mu++) {
//             double eP = hmc->epsilon * hmc->P[D*n+mu];
//             // Cayley form
//             double h = 0.5*eP;
//             double d = 1.0/(1.0 + h*h);
//             double exp_ieP[] = {(1.0 - h*h)*d, eP*d };
//             double out[2];
//             cmul_nn(out, exp_ieP, &lat->U[2*(D*n+mu)]);
//             for (int32_t i = 0; i < 2; i++) lat->U[2*(D*n+mu) + i] = out[i];
//         }
//     }
//
//     // update tphi
//     if ( cg_solve(hmc->cg, 1E-14, 2*4*lat->volume) < 0 ) {
//         return -1;
//     }
//
// #pragma omp parallel for
//     for (int32_t n = 0; n < lat->volume; n++) {
//         for (int32_t mu = 0; mu < D; mu++) {
//             double force;
//             compute_force(&force, lat, hmc->tphi, n, mu, &hmc->nbs[10*(D*n+mu)]);
//             hmc->P[D*n+mu] -= (hmc->epsilon/2.0) * force;
//         }
//     }
//     return 0;
// }

