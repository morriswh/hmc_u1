#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <omp.h>

#include "u1.h"
#include "hmc.h"

int main(int argc, char *argv[]) {
    if (argc != 3) {
        printf("wrong\n");
        return 1;
    }
    double t; 
    t = omp_get_wtime();

    // omp_set_num_threads(1);

    // clock_t t;
    // t = clock();

    int32_t dim[] = {4,4,4,8}; double beta = atof(argv[1]); double mass = atof(argv[2]);
    printf("Doing run for beta = %.3lf and mass = %.3lf\n", beta, mass);
    // int32_t dim[] = {16,16,16,32}; double beta = 6.0; double mass = 1.0;
    lattice_t *lat = init_lattice(dim,beta,mass);
    unit_configuration(lat);

    if ( hmc_run(lat, 10000, 100, 0.01) < 0 ) return EXIT_FAILURE;

    destroy_lattice(lat);

    t = omp_get_wtime() - t;
    // printf("Elapsed time: %lf\n", time_spent);

    // t = (float)(clock() - t)/CLOCKS_PER_SEC;
    printf("Elapsed time: %f(s)\n", t);

    return EXIT_SUCCESS;
}
