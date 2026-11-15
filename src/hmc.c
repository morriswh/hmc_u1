#include "hmc.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>

#include "u1.h"

static inline double rand_eps(void) {
    // replace this with a better rng
    // also 0.8 is arbitrary, what is the best thing to choose (-eps, eps) eps = 0.8
    return 1.25*(2*(double)rand()/RAND_MAX - 1.0);
}

static inline void cmul_nn(double z[2], const double x[2], const double y[2]) {
    z[0] = x[0]*y[0] - x[1]*y[1];
    z[1] = x[0]*y[1] + x[1]*y[0];
}

static inline void select_link(double *Uc, const double *restrict U) {
    double phi = rand_eps();
    double invnorm = 1.0/sqrt(1+phi*phi);
    double X[] = {invnorm, phi*invnorm};
    cmul_nn(Uc,X,U);
}

static inline double rand_num_r(void) {
    // replace this with a better rng
    return (double)rand()/RAND_MAX;
}

static inline bool accept(const double delS) {
    double r = rand_num_r();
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

void run_hmc(lattice_t *lat, int32_t sweeps, int32_t hits) {
    // I'm going to just go through each lattice site and direction in order for now
    // I can think about more creative things later

    int64_t accept_count = 0;
    for (int32_t s = 0; s < sweeps; s++) {
        for (int32_t n = 0; n < lat->volume; n++) {
            for (int32_t mu = 0; mu < D; mu++) {
                for (int32_t h = 0; h < hits; h++) {
                    double Uc[2];
                    select_link(Uc, &lat->U[2*(D*n+mu)]);
                    double delS = delta_action(lat, Uc, n, mu);
                    bool acc = accept(delS);
                    accept_count += (int64_t)acc;
                    if(acc) {
                        for (int32_t i = 0; i < 2; i++) lat->U[2*(D*n+mu)+i] = Uc[i];
                    }
                }
                if (s%100 == 0) normalize(&lat->U[2*(D*n+mu)]);
            }
        }
        // char data_path[] = "./plaquette_sum.dat";
        // double psum = plaquette_sum(lat)/(6*lat->volume);
        // write_data_to_file(psum, data_path);
    }
    int64_t total_ar = (int64_t)sweeps*lat->volume*D*hits;
    printf("Acceptance rate: %f\n", (double)accept_count/total_ar);

    // Choose a candidate configuration according to some selection probability T_0(U'|U)
    // Accept the candidate configuration with acceptance probability
    //        T_A(U'|U) = min(1, exp(-delta S)), delta S = S[U'] - S[U] <-- this form assumes T_0(U'|U) = T_0(U|U')
    //        also do the thing with r in [0,1)
    // Repeat from the beginning

    // If we only change one gauge link at a time, we only need to check the local contribution to the action
    //        S[U']_loc = (beta/N) Re tr [6 - U' A] <-- N = 1 for U(1)
    //        A = sum of staples
}
