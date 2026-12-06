#ifndef HMC_H
#define HMC_H

#include <gsl/gsl_rng.h>

#include "u1.h"
#include "fermion.h"
#include "cg.h"

typedef struct {
    double *U;   // store original links here, and copy back if rejection
    double *P;   // conjugate momenta
    double *phi, *tphi; // pseudofermions
    cg_t *cg;
    lattice_t *lat;
    dirac_ctx_t *ctx; // context or d5d5 operator
    // eventually we want to move nbs somewhere else I think
    int32_t *nbs; // points used for staple, should be 10*(lattice volume)*(num dimensions)
    int32_t leapfrog_steps;
    double epsilon;
    gsl_rng *rng;
} hmc_t;

int hmc_run(lattice_t *lat, int32_t trajectories, int32_t leapfrog_steps, double epsilon);
void run_metropolis(lattice_t *lat, int32_t sweeps, int32_t hits);

#endif // !HMC_H
