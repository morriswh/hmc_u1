#ifndef FERMION_H
#define FERMION_H

#include <stdint.h>
#include "u1.h"

// TODO: add an tolerance/stochastic error for the stochastic trace, SE^2 = sum_k |q_k - |q||^2/(N*(N-1))

typedef struct {
    const lattice_t *lat;
    // TODO: allow for variable number of buffers to be allocated at initialization depending on use case
    double *buf;
    int32_t *nbf;
} dirac_ctx_t;

// compute site neighbors for use in dirac operator
// nbfs: n(eigh)b(or) f(ermion) s(ites)
// lat: the lattice
// n: lattice site index
void compute_neighbors(int32_t nbfs[8], const lattice_t *lat, const int32_t n);

// this is the Dirac operator at a site 'n'
// b: output array
// x: input array
// n:  lattice site index
// lat: the lattice
// nbfs: n(eigh)b(or) f(ermion) s(ites)
void dirac_op(double *b, const double *x, const int32_t n, const lattice_t *lat, const int32_t nbfs[8]);
// this is the Hermitian conjugate to dirac_op 
// the only diferenc is the signs on the gamma matrices
// due to gamma 5 Hermiticity
void dirac_dag_op(double *b, const double *x, const int32_t n, const lattice_t *lat, const int32_t nbfs[8]);

void dirac_ctx_destroy(dirac_ctx_t *ctx);
dirac_ctx_t *dirac_ctx_init(lattice_t *lat);
void d5d5_op(double *b, const double *x, void *ctx);
void d_op(double *b, const double *x, void *ctx);

// compute the chiral condensate, i.e. trace of inverse of dirac operator
int chiral_condensate(double *trace, const lattice_t *lat, dirac_ctx_t *ctx);

#endif // !FERMION_H
