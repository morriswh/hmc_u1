#include <stdlib.h>
#include <stdio.h>
#include <time.h>

#include "u1.h"
#include "hmc.h"

// int main(int argc, char *argv[]) {
int main() {
    clock_t t;
    t = clock();

    lattice_t lattice = init_lattice(4,8,1.5);

    // random_configuration(&lattice);
    unit_configuration(&lattice);
    run_hmc(&lattice, 10000, 10);
    destroy_lattice(&lattice);

    t = clock() - t;
    printf("Elapsed time: %fs\n", (float)t/CLOCKS_PER_SEC);

    return EXIT_SUCCESS;
}
